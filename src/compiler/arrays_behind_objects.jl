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

function add_plan_words!(words::Vector{Int}, n::BuildReadNode)::Nothing
    n.all && (push!(words, PLAN_READS_ALL); return nothing)
    flags = (n.any_ptrint ? PLAN_ANY_ADDRESS : 0) | (n.elements === nothing ? 0 : PLAN_HAS_ELEMENTS) |
        (n.written ? PLAN_IS_WRITTEN : 0)
    push!(words, flags, length(n.ptrints), length(n.children))
    append!(words, sort!(collect(Int, n.ptrints)))
    for at in sort!(collect(Int, keys(n.children)))
        push!(words, at)
        add_plan_words!(words, n.children[at])
    end
    elements = n.elements
    elements === nothing || add_plan_words!(words, elements)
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
    plan_behind(param, at, writes, enzyme_ctx)::BuildReadNode

What the function reads through the reference at byte `at` of its parameter `param`, or with a negative `at`
through `param`. With `writes`, it writes there, and the plan says where.
"""
function plan_behind(param::LLVM.Argument, at::Int, writes::Bool, enzyme_ctx::Union{EnzymeContext, Nothing})::BuildReadNode
    root = BuildReadNode()
    read_plan_follow!(ReadPlanner(param.parent.parent, enzyme_ctx), param, root, 0, 0)
    behind = root
    if at >= 0
        behind = BuildReadNode()
        child = get(root.children, at, nothing)
        child === nothing || read_plan_merge_build!(behind, child, 0)
        root.elements === nothing || read_plan_merge_build!(behind, root.elements, 0)
        # The search for late reads found some, so the plan has lost them.
        (root.all || (child === nothing && root.elements === nothing)) && read_plan_give_up!(behind)
    end
    # The same for the stores.
    writes && !writes_somewhere(behind) && read_plan_give_up!(behind)
    return behind
end

# The same for what one can reach from an object that the functions have from a global.
function plan_behind(array::GlobalArray, mod::LLVM.Module, writes::Bool, enzyme_ctx::Union{EnzymeContext, Nothing})::BuildReadNode
    behind = BuildReadNode()
    planner = ReadPlanner(mod, enzyme_ctx)
    for objects in values(array.objects), object in objects
        read_plan_follow!(planner, object, behind, 0, 0)
    end
    # Nothing tells from where these are.
    isempty(array.behind) || read_plan_give_up!(behind)
    writes && !writes_somewhere(behind) && read_plan_give_up!(behind)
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

"""
    overwrites_between(walks, reader, writer)::Bool

Whether an array that the function reads from the object `reader` along the `plan` of the question in `walks`
shares memory with one that it writes from the object `writer` along `written`.
"""
function overwrites_between(walks::DisjointWalks, @nospecialize(reader), @nospecialize(writer))::Bool
    # The compiler found a possible read after a store. An empty vector has no element range
    # to compare on entry, but a push! can create that range before the read.
    question = walks.question
    if reader === writer && reader isa Vector && isempty(reader)
        unsafe_load(question.written) & PLAN_MAY_GROW != 0 && return true
    end
    written = reset!(walks.others, nothing, typemax(Int), true, true)
    walk_planned!(written, writer, decoded_plan(walks, question.written))
    written.oversize && return true
    isempty(written.ranges) && return false
    sort_ranges!(written.ranges, walks.scratch)
    walk = reset!(walks.consts, written.ranges, typemax(Int), true)
    walk_planned!(walk, reader, decoded_plan(walks, question.plan))
    return walk.overlap || walk.oversize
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

# What the derivative calls. The walk is compiled once, not into every derivative, so these calls go through
# run-time dispatch. Such a call allocates for each number that it gets, so the numbers go into the task's own
# `DisjointWalks`. These functions take it as an object of any type: Julia 1.12 generates invalid LLVM code for a
# check of the type that such a call returns.
function call_overwrites_behind(object, plan::Ptr{Int}, writes::Bool, known::Ptr{UInt}, count::Int)::Bool
    walks = Base.inferencebarrier(walks_to_ask)()
    GC.@preserve walks begin
        ask!(walks, WalkQuestion(plan, plan, writes, known, count))
        Base.inferencebarrier(answer_overwrites_behind)(walks, object)
    end
    return unsafe_load(known) != 0
end
function answer_overwrites_behind(walks::DisjointWalks, object)::Nothing
    answer!(walks, overwrites_behind(walks, object))
    return nothing
end

function call_overwrites_between(
        reader, reader_plan::Ptr{Int}, writer, writer_plan::Ptr{Int}, answer::Ptr{UInt},
    )::Bool
    walks = Base.inferencebarrier(walks_to_ask)()
    GC.@preserve walks begin
        ask!(walks, WalkQuestion(reader_plan, writer_plan, true, answer, 0))
        Base.inferencebarrier(answer_overwrites_between)(walks, reader, writer)
    end
    return unsafe_load(answer) != 0
end
function answer_overwrites_between(walks::DisjointWalks, @nospecialize(reader), @nospecialize(writer))::Nothing
    answer!(walks, overwrites_between(walks, reader, writer))
    return nothing
end

# The task's walks, for one question. Nothing else takes them until `answer!`.
function walks_to_ask()::DisjointWalks
    walks = disjoint_walks()
    walks.busy = true
    return walks
end

const QUESTION_OFFSET = fieldoffset(DisjointWalks, Base.fieldindex(DisjointWalks, :question))

@inline function ask!(walks, question::WalkQuestion)::Nothing
    address = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), walks)
    unsafe_store!(Ptr{WalkQuestion}(address + QUESTION_OFFSET), question)
    return nothing
end

function answer!(walks::DisjointWalks, answer::Bool)::Nothing
    unsafe_store!(walks.question.known, UInt(answer))
    walks.busy = false
    return nothing
end

# A derivative of the derivative that makes these calls.
EnzymeRules.inactive(::typeof(call_overwrites_behind), args...) = true
EnzymeRules.inactive(::typeof(call_overwrites_between), args...) = true
