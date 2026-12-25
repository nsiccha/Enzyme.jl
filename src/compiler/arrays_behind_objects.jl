# Arrays that a `Const` argument reaches through another object, such as those in a vector of
# arrays, a `Dict` or a `Ref` in a tuple.
#
# The type of the argument does not tell where such an array is. So `overwritten_reads.jl` takes all that
# one can reach from the reference to the other object for one array, and the derivative walks there to
# see whether one of the arrays shares memory with one that the function writes. This file has that walk.
# It only follows the references that the function reads (`ConstReadNode`).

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

function add_plan_words!(words::Vector{Int}, n::BuildReadNode)::Nothing
    n.all && (push!(words, PLAN_READS_ALL); return nothing)
    push!(
        words, (n.any_ptrint ? PLAN_ANY_ADDRESS : 0) | (n.elements === nothing ? 0 : PLAN_HAS_ELEMENTS),
        length(n.ptrints), length(n.children),
    )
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

"""
    plan_behind(param, at, enzyme_ctx)::BuildReadNode

What the function reads through the reference at byte `at` of its parameter `param`, or with a negative `at`
through `param`.
"""
function plan_behind(param::LLVM.Argument, at::Int, enzyme_ctx::Union{EnzymeContext, Nothing})::BuildReadNode
    root = BuildReadNode()
    read_plan_follow!(ReadPlanner(param.parent.parent, enzyme_ctx), param, root, 0, 0)
    at < 0 && return root
    behind = BuildReadNode()
    child = get(root.children, at, nothing)
    child === nothing || read_plan_merge_build!(behind, child, 0)
    root.elements === nothing || read_plan_merge_build!(behind, root.elements, 0)
    # The search for late reads found some, so the plan has lost them.
    (root.all || (child === nothing && root.elements === nothing)) && read_plan_give_up!(behind)
    return behind
end

# Whether the function may read references from the memory to which `copy`, a `memcpy`, copies.
function reads_copied_references(copy::LLVM.CallInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    n = BuildReadNode()
    read_plan_call!(ReadPlanner(copy.parent.parent.parent, enzyme_ctx), copy, copy.arguments[2], n, 0, 0)
    return n.all || !isempty(n.children) || n.elements !== nothing
end

## The walk

# The words that `overwrites_behind` gets for each array that the function writes, before its sizes: where the
# elements begin and end, the address of the array object, what `late_reads` found, and how many sizes follow.
const WRITTEN_ARRAY_WORDS = 5

"""
    overwrites_behind(object, plan, written, count)::Bool

Whether an array that one can reach from `object` along `plan` (`add_plan_words!`) shares memory with one of the
`count` arrays that `written` describes, in a way that loses a derivative.
"""
overwrites_behind(@nospecialize(object), plan::Ptr{Int}, written::Ptr{UInt}, count::Int)::Bool =
    walk_overwrites(object, plan, written, count)
overwrites_behind(array::Array{T}, plan::Ptr{Int}, written::Ptr{UInt}, count::Int) where {T} =
    isbitstype(T) ? overwrites_array(array, written, count) : walk_overwrites(array, plan, written, count)

function walk_overwrites(@nospecialize(object), plan::Ptr{Int}, written::Ptr{UInt}, count::Int)::Bool
    walks = disjoint_walks()
    ranges = reset!(walks.others, nothing, typemax(Int)).ranges
    at = 1
    for _ in 1:count
        start, stop = unsafe_load(written, at), unsafe_load(written, at + 1)
        start == stop || push!(ranges, (start, stop))
        at += WRITTEN_ARRAY_WORDS + Int(unsafe_load(written, at + 4))
    end
    isempty(ranges) && return false
    walks.busy = true
    node = get(walks.plans, UInt(plan), nothing)
    if node === nothing
        node = compile_read_node(first(read_plan_words(plan, 1)), Ref(UInt32(0)))
        walks.plans[UInt(plan)] = node
    end
    sort_ranges!(ranges, walks.scratch)
    walk = reset!(walks.consts, ranges, typemax(Int), true)
    walk_planned!(walk, object, node)
    walks.busy = false
    return walk.overlap
end

# The same if the object is the array itself, as in a field of type `Any`. Then the order of the reads and
# writes counts, as for an array whose place the type tells (`arrays_overlap!`).
function overwrites_array(array::Array, written::Ptr{UInt}, count::Int)::Bool
    start = UInt(pointer(array))
    stop = start + UInt(sizeof(array))
    at = 1
    for _ in 1:count
        other, other_stop, object = unsafe_load(written, at), unsafe_load(written, at + 1), unsafe_load(written, at + 2)
        kind, dims = unsafe_load(written, at + 3), Int(unsafe_load(written, at + 4))
        if start < other_stop && other < stop
            same = if kind == READS_FIRST_IN_ONE
                object == UInt(pointer_from_objref(array))
            else
                kind == READS_FIRST && start == other && stop == other_stop && has_sizes(array, written, at + WRITTEN_ARRAY_WORDS, dims)
            end
            same || return true
        end
        at += WRITTEN_ARRAY_WORDS + dims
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

# What the derivative calls. The walk is compiled once, not into every derivative, so this call goes through
# run-time dispatch. The answer replaces the first word of `written`: Julia 1.12 generates invalid LLVM code
# for a check of the type that such a call returns.
function call_overwrites_behind(object, plan::Ptr{Int}, written::Ptr{UInt}, count::Int)::Bool
    Base.inferencebarrier(store_overwrites_behind)(object, plan, written, count)
    return unsafe_load(written) != 0
end

function store_overwrites_behind(object, plan::Ptr{Int}, written::Ptr{UInt}, count::Int)::Nothing
    unsafe_store!(written, UInt(overwrites_behind(object, plan, written, count)))
    return nothing
end

# A derivative of the derivative that makes this call.
EnzymeRules.inactive(::typeof(call_overwrites_behind), args...) = true
