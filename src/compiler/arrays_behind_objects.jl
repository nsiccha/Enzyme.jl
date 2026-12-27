# Arrays that an argument reaches through another object, such as those in a vector of arrays, a `Dict` or a
# `Ref` in a tuple.
#
# The type of the argument does not tell where such an array is. So `overwritten_reads.jl` takes all that
# one can reach from the reference to the other object for one array, and the derivative walks there to
# see whether an array that the function reads through a `Const` argument shares memory with one that it
# writes through a `Duplicated` one. This file has that walk. It only follows the references that the function
# reads (`ConstReadNode`), and from a `Duplicated` argument it only compares what the function writes.

# Types without arrays of numbers, although some of them hold references.
const TYPES_WITHOUT_NUMBERS = Union{
    AbstractString, Symbol, Module, Type, Method, Core.MethodInstance, Core.MethodTable, Core.TypeName, Core.CodeInfo,
    Core.SimpleVector, Task, Ptr,
}

# Whether a value of type `T`, stored inline, may hold a number with a derivative.
function may_hold_float(@nospecialize(T))::Bool
    isa(T, Union) && return may_hold_float(T.a) || may_hold_float(T.b)
    (isa(T, DataType) && isconcretetype(T)) || return true
    isprimitivetype(T) && return !(T <: Union{Integer, Char, Enum, Ptr})
    return any(may_hold_float, fieldtypes(T))
end

"""
    leads_to_numbers(T, seen = Any[])::Bool

Whether one may reach an array of numbers with a derivative from an object of type `T`.
"""
function leads_to_numbers(@nospecialize(T), seen::Vector{Any} = Any[])::Bool
    isa(T, Union) && return leads_to_numbers(T.a, seen) || leads_to_numbers(T.b, seen)
    T <: TYPES_WITHOUT_NUMBERS && return false
    (isa(T, DataType) && isconcretetype(T)) || return true
    (isbitstype(T) || T in seen) && return false
    push!(seen, T)
    if T <: Array || T.name.name === :GenericMemory || T.name.name === :GenericMemoryRef
        E = eltype(T)
        return isbitstype(E) ? sizeof(E) != 0 && may_hold_float(E) : leads_to_numbers(E, seen)
    end
    for S in fieldtypes(T)
        leads_to_numbers(S, seen) && return true
    end
    return false
end

## The plan of the walk, as words of the code

const PLAN_READS_ALL = 1
const PLAN_ANY_ADDRESS = 2
const PLAN_HAS_ELEMENTS = 4
const PLAN_IS_WRITTEN = 8
const PLAN_MAY_GROW = 16

# Loading a pointer reads its slot, but need not access anything through it. For
# example, on Julia 1.10 an array store loads the owner for the GC write barrier.
# Keeping that empty branch in a writer's plan makes the array walk see an
# unfamiliar header offset and count every array reachable from the elements.
function add_plan_words!(words::Vector{Int}, n::BuildReadNode, writes::Bool)::Nothing
    n.all && (push!(words, PLAN_READS_ALL); return nothing)
    elements = n.elements
    if writes && elements !== nothing && read_plan_empty(elements)
        elements = nothing
    end
    offsets = Int[]
    for (at, child) in n.children
        writes && read_plan_empty(child) && continue
        push!(offsets, at)
    end
    flags = (n.any_ptrint ? PLAN_ANY_ADDRESS : 0) | (elements === nothing ? 0 : PLAN_HAS_ELEMENTS) |
        (n.written ? PLAN_IS_WRITTEN : 0)
    push!(words, flags, length(n.ptrints), length(offsets))
    append!(words, sort!(collect(Int, n.ptrints)))
    for at in sort!(offsets)
        push!(words, at)
        add_plan_words!(words, n.children[at], writes)
    end
    elements === nothing || add_plan_words!(words, elements, writes)
    return nothing
end

# The plan at word `at`, and the word after it.
function read_plan_words(words::Ptr{Int}, at::Int)::Tuple{BuildReadNode, Int}
    n = BuildReadNode()
    n.used = true
    flags = unsafe_load(words, at)
    flags & PLAN_READS_ALL == 0 || (n.all = true; return n, at + 1)
    n.any_ptrint = flags & PLAN_ANY_ADDRESS != 0
    n.written = flags & PLAN_IS_WRITTEN != 0
    addresses, children = unsafe_load(words, at + 1), unsafe_load(words, at + 2)
    at += 3
    for _ in 1:addresses
        push!(n.ptrints, unsafe_load(words, at))
        at += 1
    end
    for _ in 1:children
        offset = unsafe_load(words, at)
        n.children[offset], at = read_plan_words(words, at + 1)
    end
    if flags & PLAN_HAS_ELEMENTS != 0
        n.elements, at = read_plan_words(words, at)
    end
    return n, at
end

# Whether the plan has a place that the code writes.
writes_somewhere(n::BuildReadNode)::Bool = n.all || n.written || any(writes_somewhere, values(n.children)) ||
    (n.elements !== nothing && writes_somewhere(n.elements))

"""
    plan_behind(root, at, writes)::BuildReadNode

The part of a parameter's or global's plan for the object at byte `at`, or for the whole object
if `at` is negative. With `writes`, the search for late reads found a store through that object.
"""
function plan_behind(root::BuildReadNode, at::Int, writes::Bool)::BuildReadNode
    behind = root
    if at >= 0
        behind = BuildReadNode()
        child = get(root.children, at, nothing)
        child === nothing || read_plan_merge_build!(behind, child, 0)
        root.elements === nothing || read_plan_merge_build!(behind, root.elements, 0)
        # The search for late reads found some, so the plan has lost them.
        (root.all || (child === nothing && root.elements === nothing)) && read_plan_give_up!(behind)
    end
    # Do not widen the shared plan for reads when the plan missed a store.
    if writes && !writes_somewhere(behind)
        behind = BuildReadNode()
        read_plan_give_up!(behind)
    end
    return behind
end

# The same for what one can reach from an object that the functions have from a global.
function object_plan(array::GlobalArray, planner::ReadPlanner)::BuildReadNode
    behind = BuildReadNode()
    for (fn, objects) in array.objects
        # What such a function moves counts where another one stores or reads it.
        only_moves(fn) && continue
        for object in objects
            read_plan_follow!(planner, object, behind, 0, 0)
        end
    end
    # Nothing tells from where these are.
    isempty(array.behind) || read_plan_give_up!(behind)
    return behind
end

# Whether the function may read references from the memory to which `copy`, a `memcpy`, copies.
function reads_copied_references(copy::LLVM.CallInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    n = BuildReadNode()
    read_plan_call!(ReadPlanner(copy.parent.parent.parent, enzyme_ctx), copy, copy.arguments[2], n, 0, 0)
    return n.all || !isempty(n.children) || n.elements !== nothing
end

## The walk

# The words that `overwrites_behind` gets for each array, before its sizes: where the elements begin and end, the
# address of the array object, what `late_reads` found, and how many sizes follow.
const KNOWN_ARRAY_WORDS = 5

"""
    overwrites_behind(walks, object)::Bool

Whether an array that one can reach from `object` along the `plan` of the question in `walks`
(`add_plan_words!`) shares memory with one of the `count` arrays that `known` describes, in a way that loses a
derivative. The function writes the first and reads the others if `writes` is set, else the other way round.
"""
overwrites_behind(walks::DisjointWalks, @nospecialize(object))::Bool = walk_overwrites(walks, object)
overwrites_behind(walks::DisjointWalks, array::Array{T}) where {T} =
    isbitstype(T) ? overwrites_array(array, walks.question.known, walks.question.count) : walk_overwrites(walks, array)

function walk_overwrites(walks::DisjointWalks, @nospecialize(object))::Bool
    question = walks.question
    ranges = reset!(walks.others, nothing, typemax(Int)).ranges
    at = 1
    for _ in 1:question.count
        start, stop = unsafe_load(question.known, at), unsafe_load(question.known, at + 1)
        start == stop || push!(ranges, (start, stop))
        at += KNOWN_ARRAY_WORDS + Int(unsafe_load(question.known, at + 4))
    end
    isempty(ranges) && return false
    sort_ranges!(ranges, walks.scratch)
    walk = reset!(walks.consts, ranges, typemax(Int), true, question.writes)
    walk_planned!(walk, object, decoded_plan(walks, question.plan))
    # A walk that ends early, at objects nested too deep, may have missed an array.
    return walk.overlap || walk.oversize
end

# Whether the function may make the vector `writer`, which is empty now, longer and read that from `reader`. The
# compiler found a possible read after a store, but there is no range of elements to compare yet. `written` is
# the plan of what the function writes there.
grows_from_empty(@nospecialize(reader), @nospecialize(writer), written::Ptr{Int})::Bool =
    reader === writer && reader isa Vector && isempty(reader) && unsafe_load(written) & PLAN_MAY_GROW != 0

"""
    overwrites_between(walks, reader, writer)::Bool

Whether an array that the function reads from the object `reader` along the `plan` of the question in `walks`
shares memory with one that it writes from the object `writer` along `written`.
"""
function overwrites_between(walks::DisjointWalks, @nospecialize(reader), @nospecialize(writer))::Bool
    question = walks.question
    # A single plan begins with nonnegative flags. For a group, the two pointers
    # describe the pairs and the objects respectively (see `object_tables!`).
    if unsafe_load(question.plan) < 0
        lost = first_object_overlap!(walks, reader, writer, question.plan, question.written)
        unsafe_store!(question.written, lost)
        return lost != 0
    end
    grows_from_empty(reader, writer, question.written) && return true
    written = reset!(walks.others, nothing, typemax(Int), true, true)
    walk_planned!(written, writer, decoded_plan(walks, question.written))
    written.oversize && return true
    isempty(written.ranges) && return false
    sort_ranges!(written.ranges, walks.scratch)
    walk = reset!(walks.consts, written.ranges, typemax(Int), true)
    walk_planned!(walk, reader, decoded_plan(walks, question.plan))
    return walk.overlap || walk.oversize
end

# A writer contributes (start, stop, j), a reader (stop, start, -i). At the same
# address process reads first: ranges are half open.
object_boundary(entry::Tuple{UInt, UInt, Int}) = (entry[1], entry[3])

function first_reader(pairs::Ptr{Int}, readers::Int, writer::Int)::Int
    for i in 1:readers
        for at in unsafe_load(pairs, i + 2):2:(unsafe_load(pairs, i + 3) - 1)
            unsafe_load(pairs, at) <= writer <= unsafe_load(pairs, at + 1) && return i
        end
    end
    error("Unpaired writer in the check for overwritten arrays")
end

# Sweep by address. At a reader's end, all writers starting before it are in
# the tree. Each leaf holds one writer's greatest end, each parent the greater
# of its children's. Thus even a reader paired with a long run of writers takes
# only a logarithmic number of comparisons for that run.
function overlapping_reader!(objects::DisjointCheck.ObjectRanges, pairs::Ptr{Int}, writers::Int)::Int
    entries, ends = objects.entries, objects.ends
    sort!(entries; by = object_boundary, scratch = objects.scratch)
    fill!(resize!(ends, 2 * writers), 0)
    found = 0
    for (_, limit, index) in entries
        if index > 0
            k = writers + index - 1
            while k > 0 && ends[k] < limit
                ends[k] = limit
                k >>= 1
            end
        elseif ends[1] > limit
            i = -index
            0 < found <= i && continue
            for at in unsafe_load(pairs, i + 2):2:(unsafe_load(pairs, i + 3) - 1)
                lo = writers + unsafe_load(pairs, at) - 1
                hi = writers + unsafe_load(pairs, at + 1) - 1
                while lo <= hi
                    if (isodd(lo) && ends[lo] > limit) || (iseven(hi) && ends[hi] > limit)
                        found = i
                        break
                    end
                    lo = (lo + 1) >> 1
                    hi = (hi - 1) >> 1
                end
                found == i && break
            end
            found == 1 && return found
        end
    end
    return found
end

# The object in row `row` of `table` (`object_tables!`). The first one of each side is passed directly.
group_object(@nospecialize(first_one), table::Ptr{Int}, row::Int, i::Int) =
    i == 1 ? first_one : Base.unsafe_pointer_to_objref(Ptr{Cvoid}(unsafe_load(table, 2 * row - 1)))

# The first reader of a group that is a vector for which `grows_from_empty` holds with one of its writers, or 0.
function first_growing_reader(
        @nospecialize(reader), @nospecialize(writer), pairs::Ptr{Int}, table::Ptr{Int}, readers::Int, writers::Int,
    )::Int
    for i in 1:readers
        list = group_object(reader, table, writers + i, i)
        (list isa Vector && isempty(list)) || continue
        for at in unsafe_load(pairs, i + 2):2:(unsafe_load(pairs, i + 3) - 1)
            for j in unsafe_load(pairs, at):unsafe_load(pairs, at + 1)
                grows_from_empty(list, group_object(writer, table, j, j), Ptr{Int}(unsafe_load(table, 2 * j))) && return i
            end
        end
    end
    return 0
end

# The first of two readers of a group, of which 0 is none.
first_of_readers(a::Int, b::Int)::Int = a == 0 || b == 0 ? max(a, b) : min(a, b)

# Walk each root separately: plan node numbers and the set of visited objects are
# local to that walk. Only the ranges survive it. No Julia object is kept in scratch.
function first_object_overlap!(
        walks::DisjointWalks, @nospecialize(reader), @nospecialize(writer), pairs::Ptr{Int}, table::Ptr{Int},
    )::Int
    readers, writers = -unsafe_load(pairs), unsafe_load(pairs, 2)
    growing = first_growing_reader(reader, writer, pairs, table, readers, writers)
    growing == 1 && return growing
    entries = empty!(walks.objects.entries)
    for row in 1:(writers + readers)
        writes = row <= writers
        i = writes ? row : row - writers
        object = group_object(writes ? writer : reader, table, row, i)
        plan = Ptr{Int}(unsafe_load(table, 2 * row))
        walk = reset!(walks.others, nothing, typemax(Int), true, writes)
        walk_planned!(walk, object, decoded_plan(walks, plan))
        if walk.oversize
            # A writer that stopped early always fails its first pair. A reader
            # fails only where its writer actually found something to compare.
            writes && return first_of_readers(first_reader(pairs, readers, i), growing)
            push!(entries, (typemax(UInt), UInt(0), -i))
        else
            for (start, stop) in walk.ranges
                push!(entries, writes ? (start, stop, i) : (stop, start, -i))
            end
        end
        row == writers && isempty(entries) && return growing
    end
    return first_of_readers(overlapping_reader!(walks.objects, pairs, writers), growing)
end

# The plan at `words`, decoded once per task.
function decoded_plan(walks::DisjointWalks, words::Ptr{Int})::ConstReadNode
    node = get(walks.plans, UInt(words), nothing)
    node === nothing || return node
    node = compile_read_node(first(read_plan_words(words, 1)), Ref(UInt32(0)))
    walks.plans[UInt(words)] = node
    return node
end

# The same if the object is the array itself, as in a field of type `Any`. Then the order of the reads and
# writes counts, as for an array whose place the type tells (`arrays_overlap!`).
function overwrites_array(array::Array, known::Ptr{UInt}, count::Int)::Bool
    start = UInt(pointer(array))
    stop = start + UInt(sizeof(array))
    at = 1
    for _ in 1:count
        other, other_stop, object = unsafe_load(known, at), unsafe_load(known, at + 1), unsafe_load(known, at + 2)
        kind, dims = unsafe_load(known, at + 3), Int(unsafe_load(known, at + 4))
        if start < other_stop && other < stop
            same = if kind == READS_FIRST_IN_ONE
                object == UInt(pointer_from_objref(array))
            else
                kind == READS_FIRST && start == other && stop == other_stop && has_sizes(array, known, at + KNOWN_ARRAY_WORDS, dims)
            end
            same || return true
        end
        at += KNOWN_ARRAY_WORDS + dims
    end
    return false
end

function has_sizes(array::Array, sizes::Ptr{UInt}, at::Int, dims::Int)::Bool
    ndims(array) == dims || return false
    for d in 1:dims
        size(array, d) == unsafe_load(sizes, at + d - 1) || return false
    end
    return true
end

## The entry points of the walk

# A derivative calls the two walks by these names, which are defined in Enzyme's JIT when Enzyme loads
# (`JIT.__init__`). So a walk is compiled once, not into every derivative, and a derivative that is type stable
# looks up no method when it runs. Its code holds no address: a derivative in a package image finds the walk in a
# later session. The numbers go into the task's own `DisjointWalks`, as the walk looks up the method for the type of
# each object, and such a call allocates for each number that it gets.
const OVERWRITES_BEHIND = "enzyme_overwrites_behind"
const OVERWRITES_BETWEEN = "enzyme_overwrites_between"

function enter_overwrites_behind(
        @nospecialize(object), plan::Ptr{Int}, writes::Int, known::Ptr{UInt}, count::Int,
    )::Int
    walks = ask!(WalkQuestion(plan, plan, writes != 0, known, count))
    lost = overwrites_behind(walks, object)
    walks.busy = false
    return Int(lost)
end

function enter_overwrites_between(
        @nospecialize(reader), reader_plan::Ptr{Int}, @nospecialize(writer), writer_plan::Ptr{Int},
    )::Int
    walks = ask!(WalkQuestion(reader_plan, writer_plan, true, Ptr{UInt}(C_NULL), 0))
    lost = overwrites_between(walks, reader, writer)
    walks.busy = false
    return Int(lost)
end

# The task's walks, for one question. Nothing else takes them while `busy` is set.
function ask!(question::WalkQuestion)::DisjointWalks
    walks = disjoint_walks()
    walks.busy = true
    walks.question = question
    return walks
end
