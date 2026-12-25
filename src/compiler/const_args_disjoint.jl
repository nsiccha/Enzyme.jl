# Calls whose `Const` arguments share no memory with the other arguments (repair
# `const_origin_writes`).
#
# When a function reads memory and later writes, the derivative keeps a copy of what it read
# for the reverse pass, unless it can tell that the write cannot reach it. A BLAS product the
# caller does not inline, `mul!(y, X, u)` with `Const(X)`, followed by a write of differentiable
# data into another existing array makes the product's rule copy all of `X` on every gradient:
# nothing in the code tells `X`'s data from the written array's.
#
# A differentiable value is stored through a differentiable pointer, which comes from an
# argument other than a `Const` one or from memory the function creates. So when no memory
# reachable from the `Const` arguments is reachable from the other arguments, such a write
# cannot reach what the function read through a `Const` argument, and libEnzyme need not copy
# it. That holds for one call and not for another of the same derivative: a `Const` argument
# may hold a reference to the very buffer another argument passes as `Duplicated`
# (test/broadcast_ragged_cache.jl, test/const_origin_writes.jl). So `autodiff` checks it before
# each call with `const_args_disjoint`, and runs a derivative compiled with `ConstArgsDisjoint`
# (module flag `enzyme_const_args_disjoint`) only when it holds; otherwise the ordinary one.
#
# libEnzyme marks a derivative whose caching relied on it (module flag
# `enzyme_const_origin_relied`). One that did not is the ordinary derivative, and its calls
# need no check: `_link` records its address with `no_disjoint_check!`.
#
# The check costs a visit per object it reaches, and a `Const` argument may reach far more than
# the derivative reads: ReactiveKernels' non-allocating kernel carries each branch's lowering
# metadata, about 31,500 objects, about 0.9 ms a check, three times the gradient. So `enzyme!`
# derives a compile-time read plan (`plan_const_args`) from the primal LLVM IR — the byte
# offsets at which the compiled code reads pointers (or raw pointers) through each `Const`
# argument, falling back to a full walk (`all = true`) for any use it cannot follow — and
# `_link` records that plan under `adjoint_ptr` (`DISJOINT_CHECKS`). `disjoint_derivative_applies`
# compares small sets of planned array ranges directly, otherwise walks `Const` arguments
# along that plan, and gives up on costly walks (see `const_walk_answer` and
# `DISJOINT_CHECK_MAX_VISITS`) for the rest of that derivative's calls too. A derivative with no
# recorded plan (such as one linked from a package image) keeps the bounded full walk.

"""
    const_args_disjoint(f::Annotation, args::Annotation...)

Whether no byte of memory reachable from the value of a `Const` annotation among `f` and `args`
is reachable from the value of any other annotation among them. The shadows are not looked at.

Memory is reachable through the fields of a value, the elements of an array, and the
backing memory of an array; the data of an array counts as the bytes it spans, so arrays that
share data (`vec`, `reshape`, views and `unsafe_wrap` of the same memory) overlap. A non-null
raw pointer, a `Task`, or a value nested more than `DISJOINT_WALK_MAX_DEPTH` levels deep makes
the answer `false`, as does any overlap.
"""
const_args_disjoint(f::Annotation, args::Vararg{Annotation, N}) where {N} =
    const_args_disjoint(f, args)

# `autodiff` calls this method, inlined. For arguments that `plain_annotations` accepts it reads
# them field by field; a call that took `args` whole would make the caller build the tuple on the
# heap on every call. `args` is passed on whole only to the walk (a call that splats more than 32
# values is not inferred).
@inline function const_args_disjoint(f::Annotation, args::Tuple{Vararg{Annotation}})
    plain_annotations(f, args) && return plain_args_disjoint(f, args)
    return walk_args_disjoint(f, args)
end

walk_args_disjoint(f::Annotation, args::Tuple{Vararg{Annotation}}) =
    walk_args_disjointness(f, args, typemax(Int)) == WALK_DISJOINT

# The answers of a walk: the arguments share memory (or the walk cannot see through what they
# hold), they do not, or the check exceeded its budget.
const WALK_SHARED = 0x00
const WALK_DISJOINT = 0x01
const WALK_TOO_LARGE = 0x02

@noinline function walk_args_disjointness(
        f::Annotation, args::Tuple{Vararg{Annotation}}, budget::Int, ::Val{OthersOnly} = Val(false),
    )::UInt8 where {OthersOnly}
    walks = disjoint_walks()
    others = reset!(walks.others, nothing, budget)
    walks.busy = true
    walk_others!(others, f)
    walk_others!(others, args)
    answer = walk_answer(others)
    if !OthersOnly && answer == WALK_DISJOINT && !isempty(others.ranges)
        sort_ranges!(others.ranges, walks.scratch)
        consts = reset!(walks.consts, others.ranges, budget)
        walk_consts!(consts, f)
        walk_consts!(consts, args)
        answer = const_walk_answer(consts)
    end
    walks.busy = false
    return answer
end

EnzymeRules.inactive(::typeof(const_args_disjoint), args...) = true

walk_others!(w, a::Const) = nothing
walk_others!(w, a::Annotation) = walk!(w, a.val)
walk_others!(w, ::Tuple{}) = nothing
walk_others!(w, args::Tuple) = (walk_others!(w, first(args)); walk_others!(w, Base.tail(args)))

walk_consts!(w, a::Const) = walk!(w, a.val)
walk_consts!(w, a::Annotation) = nothing
walk_consts!(w, ::Tuple{}) = nothing
walk_consts!(w, args::Tuple) = (walk_consts!(w, first(args)); walk_consts!(w, Base.tail(args)))

const DISJOINT_WALK_MAX_DEPTH = 1000

# The most objects (mutable objects, arrays, values that hold references) that the check before
# a call reaches on one side before `autodiff` gives up on it (`disjoint_derivative_applies`).
const DISJOINT_CHECK_MAX_VISITS = 1024

# A long walk through small objects can cost more than the copies it avoids.
# Allow a short walk regardless of size, then require an average of two cache
# lines of Const storage per visit. This estimates possible savings, not aliasing.
const DISJOINT_CHECK_SHORT_WALK = 64
const DISJOINT_CHECK_BYTES_PER_VISIT = 128

# The memory reachable from some values: half-open byte ranges, one per array's data and per
# mutable object. With `against` set (the sorted ranges of the other side, see `sort_ranges!`)
# a range is not kept but checked, and an overlap sets `unknown`, which ends the walk. So does
# reaching more than `budget` objects, or nesting deeper than `DISJOINT_WALK_MAX_DEPTH`, which
# also sets `oversize`. An overlap sets `overlap`, too. With `only_overlap`, memory that a walk cannot see
# through does not end it: the question is then whether an overlap is found, not whether there is none. With
# `only_written`, a walk along a read plan looks only at the memory that the code writes (`is_written`).
# `seen` holds the addresses of the objects reached that may lead back to themselves (mutable
# objects, arrays of references): a set by open addressing (0 marks a free slot; its length is a
# power of two), whose slots in use are listed in `used`, so that `reset!` clears only those.
mutable struct DisjointWalk
    ranges::Vector{Tuple{UInt, UInt}}
    against::Union{Nothing, Vector{Tuple{UInt, UInt}}}
    seen::Vector{UInt}
    used::Vector{Int}
    planned_addrs::Vector{UInt}
    planned_ids::Vector{UInt32}
    planned_used::Vector{Int}
    depth::Int
    visits::Int
    checked_bytes::UInt
    budget::Int
    unknown::Bool
    oversize::Bool
    overlap::Bool
    only_overlap::Bool
    only_written::Bool
end
DisjointWalk() = DisjointWalk(
    Tuple{UInt, UInt}[], nothing, zeros(UInt, 64), Int[],
    zeros(UInt, 64), zeros(UInt32, 64), Int[],
    0, 0, UInt(0), typemax(Int), false, false, false, false, false,
)

# The walk reached memory that it cannot see through.
not_seen_through!(w::DisjointWalk)::Nothing = (w.only_overlap || (w.unknown = true); nothing)

function reset!(
        w::DisjointWalk, against::Union{Nothing, Vector{Tuple{UInt, UInt}}}, budget::Int, only_overlap::Bool = false,
        only_written::Bool = false,
    )
    empty!(w.ranges)
    w.against = against
    seen = w.seen
    for i in w.used
        @inbounds seen[i] = UInt(0)
    end
    empty!(w.used)
    paddrs = w.planned_addrs
    for i in w.planned_used
        @inbounds paddrs[i] = UInt(0)
    end
    empty!(w.planned_used)
    w.depth = 0
    w.visits = 0
    w.checked_bytes = 0
    w.budget = budget
    w.unknown = false
    w.oversize = false
    w.overlap = false
    w.only_overlap = only_overlap
    w.only_written = only_written
    return w
end

# Counts a visit; past the budget, ends the walk.
@inline function visit!(w::DisjointWalk)::Bool
    w.visits += 1
    w.visits > w.budget || return true
    w.unknown = true
    w.oversize = true
    return false
end

walk_answer(w::DisjointWalk) = w.oversize ? WALK_TOO_LARGE : w.unknown ? WALK_SHARED : WALK_DISJOINT

# Only decide after a successful check. A large array can come last, and a
# shared range rules out the checked derivative for this call alone. The
# unbounded const_args_disjoint predicate must still give the exact answer.
function const_walk_answer(w::DisjointWalk)
    answer = walk_answer(w)
    if answer == WALK_DISJOINT && w.budget != typemax(Int) &&
            w.visits > DISJOINT_CHECK_SHORT_WALK &&
            w.checked_bytes < w.visits * DISJOINT_CHECK_BYTES_PER_VISIT
        return WALK_TOO_LARGE
    end
    return answer
end

# What a derivative reads through one reference of a `Const` argument (see the read plan below).
struct ConstReadNode
    id::UInt32
    all::Bool
    has_non_zero_child::Bool
    has_non_ptr_child::Bool
    has_non_0_ptr_child::Bool
    any_ptrint::Bool
    ptrints::Vector{Int}
    children::Vector{Pair{Int, ConstReadNode}}
    elements::Union{Nothing, ConstReadNode}
    merged::Union{Nothing, ConstReadNode}
    written::Bool
end

# Whether the code may store something with a derivative in the memory that `node` describes.
is_written(node::ConstReadNode)::Bool = node.all || node.written
is_written(::Nothing)::Bool = false

# The two walks of a check and the scratch space of its sort, kept per task and reused: a check
# allocates only when it reaches more memory than every earlier check of its task. `busy` is
# set during a check; a check that starts while it is set (in a finalizer that runs during one)
# takes new ones.
mutable struct DisjointWalks
    others::DisjointWalk
    consts::DisjointWalk
    scratch::Vector{Tuple{UInt, UInt}}
    busy::Bool
    # The plans that `overwrites_behind` decoded, by the address of their words.
    plans::Dict{UInt, ConstReadNode}
end
DisjointWalks() = DisjointWalks(DisjointWalk(), DisjointWalk(), Tuple{UInt, UInt}[], false, Dict{UInt, ConstReadNode}())

const DISJOINT_WALKS_KEY = :enzyme_const_args_disjoint_walks

function disjoint_walks()::DisjointWalks
    storage = task_local_storage()
    walks = get(storage, DISJOINT_WALKS_KEY, nothing)
    if walks === nothing
        walks = DisjointWalks()
        storage[DISJOINT_WALKS_KEY] = walks
    end
    walks = walks::DisjointWalks
    walks.busy && return DisjointWalks()
    return walks
end

@inline seen_slot(address::UInt, mask::Int) = Int(hash(address) & (mask % UInt)) + 1

# Whether the object `x` was reached before in this walk; records it if not.
function seen!(w::DisjointWalk, @nospecialize(x))::Bool
    address = UInt(pointer_from_objref(x))
    2 * (length(w.used) + 1) > length(w.seen) && grow_seen!(w)
    seen = w.seen
    mask = length(seen) - 1
    i = seen_slot(address, mask)
    while (s = @inbounds seen[i]) != UInt(0)
        s == address && return true
        i = (i & mask) + 1
    end
    @inbounds seen[i] = address
    push!(w.used, i)
    return false
end

function grow_seen!(w::DisjointWalk)
    old = w.seen
    seen = zeros(UInt, 2 * length(old))
    mask = length(seen) - 1
    used = w.used
    for k in eachindex(used)
        address = @inbounds old[used[k]]
        i = seen_slot(address, mask)
        while @inbounds(seen[i]) != UInt(0)
            i = (i & mask) + 1
        end
        @inbounds seen[i] = address
        @inbounds used[k] = i
    end
    w.seen = seen
    return nothing
end

@inline planned_seen_slot(address::UInt, id::UInt32, mask::Int) =
    Int(hash(address, UInt(id)) & (mask % UInt)) + 1

# Whether `(x, id)` was already walked under this plan node in this walk; records it if not.
# Kept apart from `w.seen` so walking `x` under one partial plan never marks all of `x` walked
# for another node or for a full `walk!`.
function planned_seen!(w::DisjointWalk, @nospecialize(x), id::UInt32)::Bool
    address = UInt(pointer_from_objref(x))
    2 * (length(w.planned_used) + 1) > length(w.planned_addrs) && grow_planned_seen!(w)
    addrs = w.planned_addrs
    ids = w.planned_ids
    mask = length(addrs) - 1
    i = planned_seen_slot(address, id, mask)
    while (a = @inbounds addrs[i]) != UInt(0)
        a == address && @inbounds(ids[i]) == id && return true
        i = (i & mask) + 1
    end
    @inbounds addrs[i] = address
    @inbounds ids[i] = id
    push!(w.planned_used, i)
    return false
end

function grow_planned_seen!(w::DisjointWalk)
    old_addrs = w.planned_addrs
    old_ids = w.planned_ids
    n = 2 * length(old_addrs)
    addrs = zeros(UInt, n)
    ids = zeros(UInt32, n)
    mask = n - 1
    used = w.planned_used
    for k in eachindex(used)
        old_i = @inbounds used[k]
        address = @inbounds old_addrs[old_i]
        id = @inbounds old_ids[old_i]
        i = planned_seen_slot(address, id, mask)
        while @inbounds(addrs[i]) != UInt(0)
            i = (i & mask) + 1
        end
        @inbounds addrs[i] = address
        @inbounds ids[i] = id
        @inbounds used[k] = i
    end
    w.planned_addrs = addrs
    w.planned_ids = ids
    return nothing
end

function add_range!(w::DisjointWalk, start::UInt, stop::UInt)
    against = w.against
    if against === nothing
        push!(w.ranges, (start, stop))
    else
        w.checked_bytes += stop - start
        overlaps(against, start, stop) && (w.unknown = w.overlap = true)
    end
    return nothing
end

# The same for memory that a walk along a read plan reached, which the code writes or does not.
@inline add_planned_range!(w::DisjointWalk, start::UInt, stop::UInt, written::Bool) =
    w.only_written && !written ? nothing : add_range!(w, start, stop)

# Sorts ranges by start, then replaces each end by the largest end so far, so that one binary
# search answers whether a range overlaps any of them (`overlaps`).
function sort_ranges!(ranges::Vector{Tuple{UInt, UInt}}, scratch::Vector{Tuple{UInt, UInt}})
    sort!(ranges; by = first, scratch)
    stop = UInt(0)
    for i in eachindex(ranges)
        start, e = ranges[i]
        stop = max(stop, e)
        ranges[i] = (start, stop)
    end
    return ranges
end

function overlaps(sorted::Vector{Tuple{UInt, UInt}}, start::UInt, stop::UInt)
    # The last range that starts before `stop`; its end is the largest of all those ranges.
    k = searchsortedlast(sorted, (stop - UInt(1), typemax(UInt)); by = first)
    return k > 0 && @inbounds(sorted[k][2]) > start
end

# Whether a value of type `T` may hold a reference, a raw pointer, or a primitive value that is
# not a number (such as a device pointer).
@generated function holds_refs(::Type{T}) where {T}
    T <: Ptr && return true
    if isprimitivetype(T)
        return !(T <: Union{Number, Char, Enum})
    end
    isbitstype(T) || return true
    for i in 1:fieldcount(T)
        holds_refs(fieldtype(T, i)) && return true
    end
    return false
end

# Whether a value of type `T` may hold memory. Defined before the generator of
# `const_args_disjoint_candidate`, which calls it: a generator runs in the world of its own
# definition and sees no method defined after it.
holds_memory(@nospecialize(T)) = !isbitstype(T) || holds_refs(T)

# Arguments whose memory is the data of arrays of plain values (no references), reached through
# immutable values only: tuples, named tuples, views, reshapes, closures. Which arrays a value of
# such a type reaches is known from its type, so the check compares their byte ranges pairwise in
# code generated for the argument types, without allocating (`plain_args_disjoint`). Anything
# else (a mutable object, an array of references, an abstract field) takes the walk below.

@static if VERSION >= v"1.11"
    plain_array_type(@nospecialize(T)) = T <: Union{Array, Memory}
else
    plain_array_type(@nospecialize(T)) = T <: Array
end

# Whether all memory reachable from a value of type `T` is plain-array data, as above.
function plain_memory(@nospecialize(T))
    isconcretetype(T) || return false
    isbitstype(T) && return !holds_refs(T)
    if plain_array_type(T)
        E = eltype(T)
        return isbitstype(E) && !holds_refs(E)
    end
    ismutabletype(T) && return false
    for i in 1:fieldcount(T)
        plain_memory(fieldtype(T, i)) || return false
    end
    return true
end

# Push onto `leaves` one expression per array reachable from `ex`, a value of type `T` for which
# `plain_memory` holds; each evaluates to the byte range of that array's data (`plain_range`).
# A field that holds a reference may be undefined in an immutable value: its arrays then count
# as empty.
function plain_leaves!(leaves::Vector{Any}, ex, @nospecialize(T))
    if plain_array_type(T)
        push!(leaves, :(plain_range($ex)))
    elseif !isbitstype(T)
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            isbitstype(FT) && continue
            nested = Any[]
            plain_leaves!(nested, :(getfield($ex, $i)), FT)
            for leaf in nested
                push!(leaves, :(isdefined($ex, $i) ? $leaf : (UInt(0), UInt(0))))
            end
        end
    end
    return leaves
end

# The leaves of the `Const` annotations among `types` and of the others, as `plain_leaves!`
# builds them for `values` (expressions of the annotations).
function plain_annotation_leaves(values, types)
    consts = Any[]
    others = Any[]
    for (v, A) in zip(values, types)
        plain_leaves!(A <: Const ? consts : others, :($v.val), eltype(A))
    end
    return consts, others
end

# More comparisons than this generate too much code; such calls take the walk.
const PLAIN_DISJOINT_MAX_PAIRS = 4096
# Up to this many comparisons, the comparison is inlined into its caller.
const PLAIN_DISJOINT_INLINE_PAIRS = 256

@generated function plain_annotations(f::Annotation, args::Tuple)
    types = (f, args.parameters...)
    all(A -> plain_memory(eltype(A)), types) || return false
    values = (:f, (:(getfield(args, $i)) for i in eachindex(args.parameters))...)
    consts, others = plain_annotation_leaves(values, types)
    return length(consts) * length(others) <= PLAIN_DISJOINT_MAX_PAIRS
end

@static if VERSION >= v"1.11"
    @inline function plain_range(m::Memory)
        d = UInt(pointer(m))
        return isempty(m) ? (d, d) : (d, d + UInt(sizeof(m)))
    end
    # The whole memory the array uses, not only the part its elements span.
    @inline plain_range(a::Array) = plain_range(a.ref.mem)
else
    @inline function plain_range(a::Array)
        d = UInt(pointer(a))
        return isempty(a) ? (d, d) : (d, d + UInt(length(a) * Base.elsize(a)))
    end
end

@inline ranges_overlap(a::Tuple{UInt, UInt}, b::Tuple{UInt, UInt}) =
    a[1] < a[2] && b[1] < b[2] && a[1] < b[2] && b[1] < a[2]

function compare_plain_ranges(consts, others, mask = nothing)
    body = Expr(:block)
    # Inlined into `autodiff` unless the comparisons are many (see `const_args_disjoint`).
    length(consts) * length(others) <= PLAIN_DISJOINT_INLINE_PAIRS && push!(body.args, Expr(:meta, :inline))
    names = Symbol[]
    for leaf in others
        name = gensym(:other)
        push!(names, name)
        push!(body.args, :($name = $leaf))
    end
    group = body
    for (j, leaf) in enumerate(consts)
        # Skip whole bytes of an otherwise sparse mask, including gaps
        # before a late read. Inside each byte skip the load and all the
        # comparisons for each unread range.
        checks = group
        if mask !== nothing
            bit = UInt64(1) << (j - 1)
            if length(consts) > 8 && (j - 1) % 8 == 0
                group = Expr(:block)
                push!(body.args, Expr(:if, :(($mask & $(bit * 0xff)) != 0), group))
            end
            checks = Expr(:block)
            push!(group.args, Expr(:if, :(($mask & $bit) != 0), checks))
        end
        name = gensym(:const)
        push!(checks.args, :($name = $leaf))
        for other in names
            push!(checks.args, :(ranges_overlap($name, $other) && return false))
        end
    end
    push!(body.args, :(return true))
    return body
end

# `const_args_disjoint` for arguments that `plain_annotations` accepts.
@generated function plain_args_disjoint(f::Annotation, args::Tuple)
    values = (:f, (:(getfield(args, $i)) for i in eachindex(args.parameters))...)
    return compare_plain_ranges(plain_annotation_leaves(values, (f, args.parameters...))...)
end

@inline walk!(w::DisjointWalk, x) = (w.unknown || walk_value!(w, x); nothing)

# The same for a value stored inline in a field or an element, such as a pointer or a tuple.
#
# The walk of a value calls the walk of its fields. When the type of a field does not occur in
# the type of the value, as for a pointer in a struct without parameters, inference takes that
# for a recursion that may not end, and leaves the call to be dispatched at run time. Such a
# call takes its argument on the heap, so the walk allocated for a value stored inline, on each
# call and for each element of an array. Inference follows this function and those it calls
# without that limit (`FOLLOWED_WALKS`), and still ends: a type cannot hold itself inline, and a
# value that is on the heap already goes through `walk!`, which keeps the limit.
@inline walk_inline!(w::DisjointWalk, x) = (w.unknown || walk_value!(w, x); nothing)

# Values that hold no memory a derivative writes.
walk_value!(w::DisjointWalk, ::Union{Symbol, String, Module, Type, Method, Core.MethodInstance, Core.MethodTable, Core.TypeName, Core.CodeInfo, Core.SimpleVector}) = nothing
walk_value!(w::DisjointWalk, x::Ptr) = (x == C_NULL || not_seen_through!(w); nothing)
walk_value!(w::DisjointWalk, ::Task) = not_seen_through!(w)

function walk_value!(w::DisjointWalk, x::T) where {T}
    if isprimitivetype(T)
        holds_refs(T) && not_seen_through!(w)
        return nothing
    end
    holds_refs(T) || ismutabletype(T) || return nothing
    if ismutabletype(T)
        seen!(w, x) && return nothing
        p = UInt(pointer_from_objref(x))
        add_range!(w, p, p + UInt(max(sizeof(T), 1)))
    end
    visit!(w) || return nothing
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
        w.oversize = true
    else
        walk_fields!(w, x)
    end
    w.depth -= 1
    return nothing
end

@generated function walk_fields!(w::DisjointWalk, x::T) where {T}
    body = Expr(:block)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        (holds_refs(FT) || ismutabletype(FT) || !isconcretetype(FT)) || continue
        if isbitstype(FT)
            push!(body.args, :(walk_inline!(w, getfield(x, $i))))
        elseif Base.isbitsunion(FT)
            # Inference limits a call that it splits over a union in any case.
            for U in Base.uniontypes(FT)
                holds_refs(U) && push!(body.args, :(getfield(x, $i) isa $U && walk_inline!(w, getfield(x, $i)::$U)))
            end
        elseif Base.allocatedinline(FT)
            push!(body.args, :(isdefined(x, $i) && walk_inline!(w, getfield(x, $i))))
        else
            push!(body.args, :(isdefined(x, $i) && walk!(w, getfield(x, $i))))
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# The bytes the data of `n` elements of type `T` spans, `datasize` for an inline element type;
# an array of an isbits union also keeps one type tag per element.
@inline data_bytes(::Type{T}, n::Int, datasize::Int) where {T} =
    Base.isbitsunion(T) ? n * (Base.aligned_sizeof(T) + 1) : datasize

@static if VERSION >= v"1.11"
    function walk_value!(w::DisjointWalk, m::Memory{T}) where {T}
        if holds_refs(T)
            seen!(w, m) && return nothing
        end
        visit!(w) || return nothing
        n = length(m)
        n == 0 && return nothing
        d = UInt(pointer(m))
        add_range!(w, d, d + UInt(max(data_bytes(T, n, sizeof(m)), 1)))
        holds_refs(T) && walk_elements!(w, m)
        return nothing
    end
    # The whole memory the array uses, not only the part its elements span.
    function walk_value!(w::DisjointWalk, a::Array{T}) where {T}
        if holds_refs(T)
            seen!(w, a) && return nothing
        end
        walk!(w, a.ref.mem)
        return nothing
    end
else
    function walk_value!(w::DisjointWalk, a::Array{T}) where {T}
        if holds_refs(T)
            seen!(w, a) && return nothing
        end
        visit!(w) || return nothing
        n = length(a)
        n == 0 && return nothing
        d = UInt(pointer(a))
        add_range!(w, d, d + UInt(max(data_bytes(T, n, n * Base.elsize(a)), 1)))
        holds_refs(T) && walk_elements!(w, a)
        return nothing
    end
end

function walk_elements!(w::DisjointWalk, a)
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
        w.oversize = true
    elseif isbitstype(eltype(a))
        for x in a
            walk_inline!(w, x)
            w.unknown && break
        end
    elseif Base.allocatedinline(eltype(a))
        for i in eachindex(a)
            isassigned(a, i) || continue
            walk_inline!(w, @inbounds a[i])
            w.unknown && break
        end
    else
        for i in eachindex(a)
            isassigned(a, i) || continue
            walk!(w, @inbounds a[i])
            w.unknown && break
        end
    end
    w.depth -= 1
    return nothing
end

"""
    const_args_disjoint_candidate(FA, TT, Val(RuntimeActivity), ABI)

Whether a combined Reverse derivative of these annotation types can be compiled with
`ConstArgsDisjoint`: under static activity and the FFI ABI, when some `Const` annotation has a
value that may hold memory. Otherwise libEnzyme has nothing of constant origin to take a write
not to overwrite, and the ordinary derivative needs no check. When no other annotation may hold
memory, as in `autodiff(Reverse, f, Active, Const(x), Active(m))`, the check before each call
holds without looking at the `Const` values.
"""
@generated function const_args_disjoint_candidate(::Type{FA}, ::Type{TT}, ::Val{RuntimeActivity}, ::Type{ABI}) where {FA, TT, RuntimeActivity, ABI}
    (RuntimeActivity || !(ABI <: FFIABI)) && return false
    for A in (FA, TT.parameters...)
        A <: Const && holds_memory(eltype(A)) && return true
    end
    return false
end

# ---- Compile-time read plan for `Const` arguments ----
#
# Each `ConstReadNode` describes the pointers (and pointer-width integers that may hold raw
# `Ptr`s) the compiled primal and its callees may load from one object. `all = true` falls back
# to the full `walk!` for that object and everything reachable from it. `merged` is the
# precomputed union of `children` and `elements` so walking elements of an array or `Memory`
# allocates nothing at run time.

const READ_PLAN_PTR_SIZE = sizeof(Ptr{Cvoid})
const READ_PLAN_UNKNOWN_OFFSET = typemin(Int)
const READ_PLAN_MAX_DEPTH = 16
const READ_PLAN_MAX_NODES = 2048
const READ_PLAN_MAX_STEPS = 65536

# Per-annotation read plan for one derivative: `nodes[1]` is for `f`, `nodes[i + 1]` for
# `args[i]`. `nothing` means the annotation is not `Const` or the compiled code reads no memory
# through it. Keep the plan boxed in the table: on Julia 1.10 reading an inline
# plan as Union{Nothing, ConstReadPlan} otherwise boxes it afresh on each call.
mutable struct ConstReadPlan
    const nodes::Vector{Union{Nothing, ConstReadNode}}
    const inline_signature::Union{Nothing, DataType}
    const read_mask::UInt64
end
ConstReadPlan(nodes) = ConstReadPlan(nodes, nothing, 0)

# One entry per derivative compiled with ConstArgsDisjoint. A plan describes what to
# check on each call. A Bool is a decision for all calls: true if caching did not rely
# on disjointness, false if a walk exceeded the budget. A missing entry (e.g. a package
# image) still requires a check. The JIT never frees code in this session.
#
# Use the full address as a UInt: hashing a Ptr calls jl_object_id on Julia 1.10.
# Readers take a single snapshot without locking. Publish a new Dict on each change.
# Keep the Dict directly in the atomic field: Julia 1.10.12 can miss the GC write
# barrier for an inline immutable wrapper around it.
const DisjointCheckTable = Dict{UInt, Union{Bool, ConstReadPlan}}
mutable struct DisjointChecks
    @atomic entries::DisjointCheckTable
    const lock::ReentrantLock
end
const DISJOINT_CHECKS = DisjointChecks(DisjointCheckTable(), ReentrantLock())

@inline disjoint_checks() = @atomic :acquire DISJOINT_CHECKS.entries
@inline disjoint_check(ptr::Ptr{Cvoid}) = get(disjoint_checks(), UInt(ptr), nothing)

function record_disjoint_check!(ptr::Ptr{Cvoid}, check::Union{Bool, ConstReadPlan})
    @lock DISJOINT_CHECKS.lock begin
        entries = copy(disjoint_checks())
        entries[UInt(ptr)] = check
        @atomic :release DISJOINT_CHECKS.entries = entries
    end
    return nothing
end

function clear_disjoint_checks!()
    @lock DISJOINT_CHECKS.lock begin
        @atomic :release DISJOINT_CHECKS.entries = DisjointCheckTable()
    end
    return nothing
end

record_const_read_plan!(ptr::Ptr{Cvoid}, plan::ConstReadPlan) = record_disjoint_check!(ptr, plan)
record_disjoint_answer!(ptr::Ptr{Cvoid}, runs::Bool) = record_disjoint_check!(ptr, runs)
no_disjoint_check!(ptr::Ptr{Cvoid}) = record_disjoint_answer!(ptr, true)

"""
    needs_disjoint_check(ptr)

Whether a call of the derivative at `ptr`, compiled with `ConstArgsDisjoint`, is right only
when [`const_args_disjoint`](@ref) holds for its arguments, and no answer is recorded for it:
libEnzyme reported that its caching did not rely on it, or a check of one of its calls reached
too much. A derivative linked from a package image is checked.
"""
@inline needs_disjoint_check(ptr::Ptr{Cvoid}) = !(disjoint_check(ptr) isa Bool)

EnzymeRules.inactive(::typeof(needs_disjoint_check), args...) = true

"""
    disjoint_derivative_applies(ptr, f, args)

Whether `autodiff` may run the derivative at `ptr`, compiled with `ConstArgsDisjoint`, for this
call: when its caching did not rely on the premise, or [`const_args_disjoint`](@ref) holds for
`f` and `args`. A check that reaches more than `DISJOINT_CHECK_MAX_VISITS` objects on one side,
nests deeper than `DISJOINT_WALK_MAX_DEPTH`, or visits too many objects for the amount of
`Const` storage it checks (see `const_walk_answer`), is given up: this call and every later one of
the derivative run the ordinary derivative, which is right for any arguments, without a check.
"""
@inline function disjoint_derivative_applies(ptr::Ptr{Cvoid}, f::Annotation, args::Tuple{Vararg{Annotation}})
    plan = disjoint_check(ptr)
    plan isa Bool && return plan
    plain_annotations(f, args) && return plain_args_disjoint(f, args)
    # An overlap in the preliminary check might be in an unread field.
    inline_planned_disjoint(f, args, nothing) && return true
    if plan !== nothing && plan.inline_signature === Tuple{typeof(f), typeof(args)}
        return inline_planned_disjoint(f, args, plan.read_mask)
    end
    return walked_derivative_applies(ptr, f, args, plan)
end

@noinline function walked_derivative_applies(ptr::Ptr{Cvoid}, f::Annotation, args::Tuple{Vararg{Annotation}}, plan)
    answer = if plan === nothing
        walk_args_disjointness(f, args, DISJOINT_CHECK_MAX_VISITS)
    else
        walk_args_disjointness(f, args, DISJOINT_CHECK_MAX_VISITS, plan)
    end
    answer == WALK_TOO_LARGE && record_disjoint_answer!(ptr, false)
    return answer == WALK_DISJOINT
end

EnzymeRules.inactive(::typeof(disjoint_derivative_applies), args...) = true

@inline function child_at(node::ConstReadNode, offset::Int)::Union{Nothing, ConstReadNode}
    ch = node.children
    lo = 1
    hi = length(ch)
    while lo <= hi
        mid = (lo + hi) >>> 1
        k = @inbounds ch[mid].first
        if k == offset
            return @inbounds ch[mid].second
        elseif k < offset
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return nothing
end

@static if VERSION >= v"1.11"
    inline_struct_field(@nospecialize(FT)) =
        isconcretetype(FT) && !ismutabletype(FT) && !isprimitivetype(FT) &&
        Base.allocatedinline(FT) && !(FT <: Core.GenericMemoryRef)
else
    inline_struct_field(@nospecialize(FT)) =
        isconcretetype(FT) && !ismutabletype(FT) && !isprimitivetype(FT) &&
        Base.allocatedinline(FT)
end

function isbitsunion_holds_refs(@nospecialize(U))::Bool
    Base.isbitsunion(U) || return false
    for M in Base.uniontypes(U)
        holds_refs(M) && return true
    end
    return false
end

# Whether a value of type `T` contains any inline bits-level pointer or opaque primitive
# (`Ptr`, `Core.LLVMPtr`, or an inline bits union holding one) that LLVM may load as an
# integer rather than a pointer. False for ordinary structs of arrays, numbers and GC refs,
# letting the runtime walk skip integer-load offsets at zero cost.
@generated function has_bits_refs(::Type{T}) where {T}
    if T <: Ptr
        return true
    elseif isprimitivetype(T)
        return !(T <: Union{Number, Char, Enum})
    elseif !isconcretetype(T)
        return isbitsunion_holds_refs(T)
    end
    isstructtype(T) || return false
    @static if VERSION >= v"1.11"
        T <: Core.GenericMemoryRef && return false
    end
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        if inline_struct_field(FT)
            has_bits_refs(FT) && return true
        elseif isprimitivetype(FT)
            holds_refs(FT) && return true
        elseif !isconcretetype(FT) && isbitsunion_holds_refs(FT)
            return true
        end
    end
    return false
end

# A read plan is known when compiling the derivative, but the code that calls it is
# specialized only on the annotation types. Give both the same bounded list of ranges.
# Each bit selects a Const range to compare on this call. The plan never stores an
# address from a previous call.
#
# An argument that must be covered in full may take this many visits to its fields, and all
# such arguments of a call share them.
const INLINE_READ_MAX_FIELDS = 64
# A `Const` argument compared under a plan has visits of its own, and running out of them only
# ends its list: a field that is not listed costs a call nothing, and the plan is refused if it
# reads there. A prepared kernel holds the arrays it reads beside the record of how it was
# built, which has many times more fields than `INLINE_READ_MAX_FIELDS`.
const INLINE_READ_MAX_PLANNED_FIELDS = 4096
# One bit of the mask per `Const` range.
const INLINE_READ_MAX_RANGES = 8 * sizeof(UInt64)

# The bytes of a mutable object itself, as `walk_value!` adds them, even where its fields are unset.
@inline function object_range(x)
    start = UInt(pointer_from_objref(x))
    return start, start + UInt(max(sizeof(typeof(x)), 1))
end

# A mutable struct that the walk takes as its own bytes and its fields, such as a `Ref` or a
# scratch record. The walk has rules of its own for arrays, `Memory` and `Task`s, which are also
# mutable types with fields on some Julia versions.
@static if VERSION >= v"1.11"
    inline_read_record(@nospecialize(T)) =
        isconcretetype(T) && ismutabletype(T) && fieldcount(T) > 0 &&
        !(T <: Union{Array, Core.GenericMemory, Task})
else
    inline_read_record(@nospecialize(T)) =
        isconcretetype(T) && ismutabletype(T) && fieldcount(T) > 0 && !(T <: Union{Array, Task})
end

function fields_hold_memory(@nospecialize(T))
    for i in 1:fieldcount(T)
        holds_memory(fieldtype(T, i)) && return true
    end
    return false
end

# A byte range the inline check compares, and the byte offset in its argument at which the plan
# finds the pointer to it. `record` is the type of a mutable object of a `Const` argument whose
# range covers only its own bytes, not the memory its fields lead to, and `nothing` for a range
# that covers all memory behind the pointer.
struct InlineReadLeaf
    offset::Int
    range::Expr
    record::Union{Nothing, DataType}
end

# For an inline immutable, the planner's offsets are relative to the enclosing object. Record
# plain arrays and mutable objects at those offsets. With `planned` (a `Const` argument compared
# under a read plan), anything else is safe to omit, because the plan is refused if it reads
# there (`inline_read_mask`), and `records` says whether to list mutable objects whose fields
# hold memory. Without `planned` the argument must be covered in full: a mutable object counts
# with its own bytes and what its fields hold now, since a scratch slot can be rebound between
# calls, and the offsets are not used.
function inline_read_leaves!(leaves, ex, @nospecialize(T), offset, budget, planned, records)
    (budget[] -= 1) < 0 && return planned
    if plain_array_type(T) && plain_memory(T)
        push!(leaves, InlineReadLeaf(offset, :(plain_range($ex)), nothing))
    elseif planned && inline_read_record(T)
        record = fields_hold_memory(T) ? T : nothing
        if record === nothing || records
            push!(leaves, InlineReadLeaf(offset, :(object_range($ex)), record))
        end
    elseif isbitstype(T) && !holds_refs(T)
        return true
    elseif inline_struct_field(T) || inline_read_record(T)
        ismutabletype(T) && push!(leaves, InlineReadLeaf(offset, :(object_range($ex)), nothing))
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            (isghostty(FT) || Core.Compiler.isconstType(FT)) && continue
            start = length(leaves) + 1
            inline_read_leaves!(
                leaves, :(getfield($ex, $i)), FT, offset + Int(fieldoffset(T, i)), budget, planned, records,
            ) || return false
            for j in start:length(leaves)
                leaf = leaves[j]
                range = :(isdefined($ex, $i) ? $(leaf.range) : (UInt(0), UInt(0)))
                leaves[j] = InlineReadLeaf(leaf.offset, range, leaf.record)
            end
        end
    else
        return planned
    end
    return true
end

# The ranges to compare for arguments of these annotation types, or `nothing` if the walk has to
# decide. They depend on the types alone, so the code generated for a call and the mask computed
# for a plan agree on which bit selects which `Const` range. Under a plan the `Const` ranges
# past the limit are cut off, in field order, and `spans` may reach past those that are left.
function inline_read_layout(@nospecialize(types), all_fields, records)
    consts = InlineReadLeaf[]
    others = InlineReadLeaf[]
    spans = UnitRange{Int}[]
    budget = Ref(INLINE_READ_MAX_FIELDS)
    for (i, A) in enumerate(types)
        ex = i == 1 ? :(f.val) : :(getfield(args, $(i - 1)).val)
        leaves = A <: Const ? consts : others
        start = length(leaves) + 1
        planned = !all_fields && A <: Const
        visits = planned ? Ref(INLINE_READ_MAX_PLANNED_FIELDS) : budget
        inline_read_leaves!(leaves, ex, eltype(A), 0, visits, planned, records) || return nothing
        push!(spans, start:length(leaves))
    end
    if all_fields
        # The preliminary check duplicates comparisons in the overlap case.
        length(consts) * length(others) <= 8 || return nothing
    else
        room = min(INLINE_READ_MAX_RANGES, PLAIN_DISJOINT_INLINE_PAIRS ÷ max(length(others), 1))
        if length(consts) > room
            records && return nothing
            resize!(consts, room)
        end
    end
    return (; consts, others, spans)
end

# Mutable objects of a `Const` argument that the plan may not read at all must not take the
# place of its arrays: leave them out past the limit, and walk if the plan does read one.
function inline_read_layout(@nospecialize(types), all_fields)
    layout = inline_read_layout(types, all_fields, true)
    (layout === nothing && !all_fields) || return layout
    return inline_read_layout(types, all_fields, false)
end

# If even the non-Const arguments exceed the walk budget, a derivative that relies on
# disjointness cannot run. Find that out before compiling it. Never count the Const arguments
# here: the plan built during compilation can omit arbitrarily much of their memory.
mutable struct DisjointTrial
    @atomic answer::Union{Nothing, Bool}
end

@noinline function first_disjoint_trial!(trial::DisjointTrial, f, args)
    answer = walk_args_disjointness(f, args, DISJOINT_CHECK_MAX_VISITS, Val(true)) != WALK_TOO_LARGE
    previous = @atomicreplace :acquire_release :acquire trial.answer nothing => answer
    return previous.success ? answer : previous.old::Bool
end

# Remember only whether to try compiling the checked variant for this specialization.
# A positive answer still requires disjoint_derivative_applies on every call. Plain comparisons
# and either inline layout can bypass the walk, so leave those paths alone.
@generated function try_disjoint_derivative(f::Annotation, args::Tuple)
    others = Any[]
    for A in (f, args.parameters...)
        A <: Const || push!(others, A)
    end
    inline_read_layout(others, true) === nothing || return true
    trial = DisjointTrial(nothing)
    return quote
        $(Expr(:meta, :inline))
        plain_annotations(f, args) && return true
        answer = @atomic :acquire $trial.answer
        return answer === nothing ? first_disjoint_trial!($trial, f, args) : answer
    end
end

EnzymeRules.inactive(::typeof(try_disjoint_derivative), args...) = true

# Whether the range of `leaf` covers all that a plan reads through the pointer to it. For a
# record with fields that hold memory it does when the plan loads no pointer from the record,
# where `walk_planned!` adds the record's own bytes and follows nothing.
function inline_read_covers(leaf::InlineReadLeaf, node::ConstReadNode)
    record = leaf.record
    record === nothing && return true
    (node.all || node.elements !== nothing || !isempty(node.children)) && return false
    return !(has_bits_refs(record) && (node.any_ptrint || !isempty(node.ptrints)))
end

function inline_read_leaf_at(leaves, span, offset::Int)
    for j in span
        j <= length(leaves) || break
        leaves[j].offset == offset && return j
    end
    return nothing
end

# The `Const` ranges of `layout` that a plan reads, one bit each, or `nothing` if the plan reads
# something they do not cover: through a raw pointer or an abstract field, through the fields of
# a mutable object, or through a field past the limits above.
function inline_read_mask(@nospecialize(types), nodes, layout)
    mask = UInt64(0)
    for (i, A) in enumerate(types)
        A <: Const || continue
        node = nodes[i]
        node === nothing && continue
        T = eltype(A)
        span = layout.spans[i]
        if inline_struct_field(T)
            (node.all || node.elements !== nothing || has_bits_refs(T)) && return nothing
            for (k, child) in node.children
                j = inline_read_leaf_at(layout.consts, span, k)
                j === nothing && return nothing
                inline_read_covers(layout.consts[j], child) || return nothing
                mask |= UInt64(1) << (j - 1)
            end
        else
            length(span) == 1 && only(span) <= length(layout.consts) || return nothing
            inline_read_covers(layout.consts[only(span)], node) || return nothing
            mask |= UInt64(1) << (only(span) - 1)
        end
    end
    return mask
end

@generated function inline_planned_disjoint(f::Annotation, args::Tuple, mask::Union{Nothing, UInt64})
    all_fields = mask === Nothing
    layout = inline_read_layout((f, args.parameters...), all_fields)
    layout === nothing && return false
    return compare_plain_ranges(
        Any[leaf.range for leaf in layout.consts],
        Any[leaf.range for leaf in layout.others],
        all_fields ? nothing : :mask,
    )
end

function ConstReadPlan(nodes, @nospecialize(TT::Type))
    layout = inline_read_layout(TT.parameters, false)
    layout === nothing && return ConstReadPlan(nodes)
    mask = inline_read_mask(TT.parameters, nodes, layout)
    mask === nothing && return ConstReadPlan(nodes)
    signature = Tuple{TT.parameters[1], Tuple{TT.parameters[2:end]...}}
    return ConstReadPlan(nodes, signature, mask)
end

@noinline function walk_args_disjointness(
        f::Annotation, args::Tuple{Vararg{Annotation}}, budget::Int, plan::ConstReadPlan,
    )::UInt8
    length(plan.nodes) == 1 + length(args) || return walk_args_disjointness(f, args, budget)
    walks = disjoint_walks()
    others = reset!(walks.others, nothing, budget)
    walks.busy = true
    walk_others!(others, f)
    walk_others!(others, args)
    answer = walk_answer(others)
    if answer == WALK_DISJOINT && !isempty(others.ranges)
        sort_ranges!(others.ranges, walks.scratch)
        consts = reset!(walks.consts, others.ranges, budget)
        walk_planned_consts!(consts, f, plan.nodes, 1)
        walk_planned_consts!(consts, args, plan.nodes, 2)
        answer = const_walk_answer(consts)
    end
    walks.busy = false
    return answer
end

@inline function walk_planned_consts!(
        w::DisjointWalk, a::Const, nodes::Vector{Union{Nothing, ConstReadNode}}, idx::Int,
    )
    node = @inbounds nodes[idx]
    node === nothing || walk_planned!(w, a.val, node)
    return nothing
end
@inline walk_planned_consts!(::DisjointWalk, ::Annotation, ::Vector{Union{Nothing, ConstReadNode}}, ::Int) = nothing
@inline walk_planned_consts!(::DisjointWalk, ::Tuple{}, ::Vector{Union{Nothing, ConstReadNode}}, ::Int) = nothing
@inline function walk_planned_consts!(
        w::DisjointWalk, args::Tuple, nodes::Vector{Union{Nothing, ConstReadNode}}, idx::Int,
    )
    walk_planned_consts!(w, first(args), nodes, idx)
    walk_planned_consts!(w, Base.tail(args), nodes, idx + 1)
    return nothing
end

# Walk the field of `x` at byte offset `k` (descending through inline immutable structs without
# boxing them) according to `child`.
@generated function visit_planned_field_at!(w::DisjointWalk, x::T, k::Int, child::ConstReadNode) where {T}
    isprimitivetype(T) && return :(nothing)
    isstructtype(T) || return :(nothing)
    nf = fieldcount(T)
    nf == 0 && return :(nothing)
    # Homogeneous large tuple: constant-time indexed access stays type-stable and compact.
    if T <: Tuple && nf > 32 && all(==(fieldtype(T, 1)), T.parameters)
        FT = fieldtype(T, 1)
        holds_memory(FT) || return :(nothing)
        stride = Int(fieldoffset(T, 2))
        stride > 0 || return :(nothing)
        if inline_struct_field(FT)
            return quote
                0 <= k || return nothing
                idx = div(k, $stride) + 1
                idx <= $nf || return nothing
                return visit_planned_field_at!(w, getfield(x, idx), k - (idx - 1) * $stride, child)
            end
        elseif VERSION >= v"1.11" && isconcretetype(FT) && FT <: Core.GenericMemoryRef
            sz = sizeof(FT)
            return quote
                0 <= k || return nothing
                idx = div(k, $stride) + 1
                idx <= $nf || return nothing
                rem = k - (idx - 1) * $stride
                rem < $sz && walk_planned_memref_at!(w, getfield(x, idx), rem, child)
                return nothing
            end
        elseif !isconcretetype(FT) && Base.isbitsunion(FT)
            return quote
                0 <= k || return nothing
                idx = div(k, $stride) + 1
                idx <= $nf || return nothing
                walk!(w, getfield(x, idx))
                return nothing
            end
        elseif isbitstype(FT)
            return quote
                0 <= k || return nothing
                idx = div(k, $stride) + 1
                idx <= $nf || return nothing
                (idx - 1) * $stride == k && walk_planned!(w, getfield(x, idx), child)
                return nothing
            end
        else
            return quote
                0 <= k || return nothing
                idx = div(k, $stride) + 1
                idx <= $nf || return nothing
                (idx - 1) * $stride == k && isdefined(x, idx) && walk_planned!(w, getfield(x, idx), child)
                return nothing
            end
        end
    end

    entries = Tuple{Int, Int, Int, Any}[]
    for i in 1:nf
        FT = fieldtype(T, i)
        (isghostty(FT) || Core.Compiler.isconstType(FT)) && continue
        holds_memory(FT) || continue
        fo = Int(fieldoffset(T, i))
        stop = if inline_struct_field(FT)
            fo + sizeof(FT)
        elseif VERSION >= v"1.11" && isconcretetype(FT) && FT <: Core.GenericMemoryRef
            fo + sizeof(FT)
        elseif !isconcretetype(FT) && Base.isbitsunion(FT)
            fo + Base.aligned_sizeof(FT)
        else
            fo + 1
        end
        push!(entries, (fo, stop, i, FT))
    end
    isempty(entries) && return :(nothing)
    sort!(entries; by = first)

    function emit_leaf(fo, stop, i, FT)
        if inline_struct_field(FT)
            return :(if $fo <= k < $stop; visit_planned_field_at!(w, getfield(x, $i), k - $fo, child); end)
        elseif VERSION >= v"1.11" && isconcretetype(FT) && FT <: Core.GenericMemoryRef
            return :(if $fo <= k < $stop; walk_planned_memref_at!(w, getfield(x, $i), k - $fo, child); end)
        elseif !isconcretetype(FT) && Base.isbitsunion(FT)
            return :(if $fo <= k < $stop; walk!(w, getfield(x, $i)); end)
        elseif isbitstype(FT)
            return :(if k == $fo; walk_planned!(w, getfield(x, $i), child); end)
        else
            return :(if k == $fo && isdefined(x, $i); walk_planned!(w, getfield(x, $i), child); end)
        end
    end

    # Group any entries sharing a start offset so a binary split never hides a sibling.
    grouped = Vector{Tuple{Int, Vector{Tuple{Int, Int, Int, Any}}}}()
    for e in entries
        if !isempty(grouped) && grouped[end][1] == e[1]
            push!(grouped[end][2], e)
        else
            push!(grouped, (e[1], [e]))
        end
    end

    function emit_group(g)
        length(g) == 1 && return emit_leaf(g[1]...)
        blk = Expr(:block)
        for e in g
            push!(blk.args, emit_leaf(e...))
            push!(blk.args, :(w.unknown && return nothing))
        end
        return blk
    end

    function emit_tree(lo, hi)
        lo == hi && return emit_group(grouped[lo][2])
        mid = (lo + hi) >>> 1
        mid_fo = grouped[mid + 1][1]
        return :(if k < $mid_fo; $(emit_tree(lo, mid)); else; $(emit_tree(mid + 1, hi)); end)
    end

    return quote
        $(emit_tree(1, length(grouped)))
        return nothing
    end
end

# Walk every memory-holding leaf field of `x` (descending into inline structs) according to `child`.
@generated function walk_planned_all_fields!(w::DisjointWalk, x::T, child::ConstReadNode) where {T}
    isprimitivetype(T) && return :(nothing)
    isstructtype(T) || return :(nothing)
    body = Expr(:block)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        (isghostty(FT) || Core.Compiler.isconstType(FT)) && continue
        holds_memory(FT) || continue
        if inline_struct_field(FT)
            push!(body.args, :(walk_planned_all_fields!(w, getfield(x, $i), child)))
        elseif VERSION >= v"1.11" && isconcretetype(FT) && FT <: Core.GenericMemoryRef
            push!(body.args, :(walk_planned!(w, getfield(x, $i), child)))
        elseif !isconcretetype(FT) && Base.isbitsunion(FT)
            push!(body.args, :(walk!(w, getfield(x, $i))))
        elseif isbitstype(FT)
            push!(body.args, :(walk_planned!(w, getfield(x, $i), child)))
        else
            push!(body.args, :(isdefined(x, $i) && walk_planned!(w, getfield(x, $i), child)))
        end
        push!(body.args, :(w.unknown && return nothing))
    end
    push!(body.args, :(return nothing))
    return body
end

# Check the inline raw-pointer / bits-ref field at byte offset `k` of `x` (called only when
# `has_bits_refs(T)` is true).
@generated function visit_bits_ref_at!(w::DisjointWalk, x::T, k::Int) where {T}
    isprimitivetype(T) && return :(holds_refs(T) && walk!(w, x); nothing)
    isstructtype(T) || return :(nothing)
    body = Expr(:block)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        fo = Int(fieldoffset(T, i))
        if inline_struct_field(FT) && has_bits_refs(FT)
            stop = fo + sizeof(FT)
            push!(body.args, :(if $fo <= k < $stop; visit_bits_ref_at!(w, getfield(x, $i), k - $fo); end))
        elseif isprimitivetype(FT) && holds_refs(FT)
            push!(body.args, :(if k == $fo; walk!(w, getfield(x, $i)); end))
        elseif !isconcretetype(FT) && isbitsunion_holds_refs(FT)
            stop = fo + Base.aligned_sizeof(FT)
            push!(body.args, :(if $fo <= k < $stop; walk!(w, getfield(x, $i)); end))
        end
        push!(body.args, :(w.unknown && return nothing))
    end
    push!(body.args, :(return nothing))
    return body
end

# Check every inline raw-pointer / bits-ref field of `x` (called only when `has_bits_refs(T)`).
@generated function walk_bits_refs!(w::DisjointWalk, x::T) where {T}
    isprimitivetype(T) && return :(holds_refs(T) && walk!(w, x); nothing)
    isstructtype(T) || return :(nothing)
    body = Expr(:block)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        if inline_struct_field(FT) && has_bits_refs(FT)
            push!(body.args, :(walk_bits_refs!(w, getfield(x, $i))))
        elseif isprimitivetype(FT) && holds_refs(FT)
            push!(body.args, :(walk!(w, getfield(x, $i))))
        elseif !isconcretetype(FT) && isbitsunion_holds_refs(FT)
            push!(body.args, :(walk!(w, getfield(x, $i))))
        end
        push!(body.args, :(w.unknown && return nothing))
    end
    push!(body.args, :(return nothing))
    return body
end

# Walk the elements of an `Array` or `Memory` whose data pointer was read according to `nd`.
function walk_planned_array_elements!(w::DisjointWalk, a, nd::ConstReadNode)
    E = eltype(a)
    nd.all && return walk_elements!(w, a)
    if isbitstype(E) || Base.isbitsunion(E)
        if nd.merged !== nothing || nd.any_ptrint || !isempty(nd.ptrints)
            return walk_elements!(w, a)
        end
        return nothing
    end
    if has_bits_refs(E) && (nd.any_ptrint || !isempty(nd.ptrints))
        return walk_elements!(w, a)
    end
    u = nd.merged
    u === nothing && return nothing
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
        w.oversize = true
    else
        is_inline = inline_struct_field(E)
        for i in eachindex(a)
            isassigned(a, i) || continue
            e = @inbounds a[i]
            if is_inline
                walk_planned_all_fields!(w, e, u)
            else
                walk_planned!(w, e, u)
            end
            w.unknown && break
        end
    end
    w.depth -= 1
    return nothing
end

@inline walk_planned!(w::DisjointWalk, ::Union{Symbol, String, Module, Type, Method, Core.MethodInstance, Core.MethodTable, Core.TypeName, Core.CodeInfo, Core.SimpleVector}, ::ConstReadNode) = nothing
@inline walk_planned!(w::DisjointWalk, x::Ptr, ::ConstReadNode) = (w.unknown || walk_value!(w, x); nothing)
@inline walk_planned!(w::DisjointWalk, ::Task, ::ConstReadNode) = not_seen_through!(w)

@static if VERSION >= v"1.11"
    function walk_planned!(w::DisjointWalk, m::Memory{E}, node::ConstReadNode) where {E}
        w.unknown && return nothing
        node.all && return walk!(w, m)
        if node.elements !== nothing || node.has_non_ptr_child
            return walk!(w, m)
        end
        if holds_refs(E)
            planned_seen!(w, m, node.id) && return nothing
        end
        visit!(w) || return nothing
        n = length(m)
        n == 0 && return nothing
        d = UInt(pointer(m))
        nd = child_at(node, READ_PLAN_PTR_SIZE)
        add_planned_range!(w, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), is_written(nd))
        w.unknown && return nothing
        holds_refs(E) || return nothing
        nd === nothing && return nothing
        return walk_planned_array_elements!(w, m, nd)
    end

    function walk_planned_memref!(w::DisjointWalk, m::Memory{E}, node::ConstReadNode) where {E}
        n_ptr = child_at(node, 0)
        n_mem = child_at(node, READ_PLAN_PTR_SIZE)
        if n_mem !== nothing && (n_mem.all || n_mem.elements !== nothing || n_mem.has_non_ptr_child)
            return walk!(w, m)
        end
        n_mem_ptr = n_mem === nothing ? nothing : child_at(n_mem, READ_PLAN_PTR_SIZE)
        if holds_refs(E)
            if node.any_ptrint || (0 in node.ptrints)
                return walk!(w, m)
            end
            planned_seen!(w, m, node.id) && return nothing
        end
        visit!(w) || return nothing
        n = length(m)
        n == 0 && return nothing
        d = UInt(pointer(m))
        written = is_written(n_ptr) || is_written(n_mem_ptr)
        add_planned_range!(w, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), written)
        w.unknown && return nothing
        holds_refs(E) || return nothing
        if n_ptr !== nothing
            walk_planned_array_elements!(w, m, n_ptr)
            w.unknown && return nothing
        end
        if n_mem_ptr !== nothing
            walk_planned_array_elements!(w, m, n_mem_ptr)
        end
        return nothing
    end

    # An inline `MemoryRef` field accessed at sub-offset `rem` (`0` = `ptr_or_offset`,
    # `READ_PLAN_PTR_SIZE` = `mem`).
    function walk_planned_memref_at!(w::DisjointWalk, r::MemoryRef{E}, rem::Int, child::ConstReadNode) where {E}
        m = r.mem
        if rem == READ_PLAN_PTR_SIZE
            return walk_planned!(w, m, child)
        elseif rem == 0
            if holds_refs(E)
                planned_seen!(w, m, child.id) && return nothing
            end
            visit!(w) || return nothing
            n = length(m)
            n == 0 && return nothing
            d = UInt(pointer(m))
            add_planned_range!(w, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), is_written(child))
            w.unknown && return nothing
            holds_refs(E) || return nothing
            return walk_planned_array_elements!(w, m, child)
        else
            return walk!(w, m)
        end
    end

    function walk_planned_memref_at!(w::DisjointWalk, r::Core.GenericMemoryRef, ::Int, ::ConstReadNode)
        return not_seen_through!(w)
    end

    function walk_planned!(w::DisjointWalk, a::Array{E}, node::ConstReadNode) where {E}
        w.unknown && return nothing
        node.all && return walk!(w, a)
        if node.elements !== nothing || node.has_non_0_ptr_child
            return walk!(w, a)
        end
        return walk_planned_memref!(w, a.ref.mem, node)
    end

    function walk_planned!(w::DisjointWalk, r::MemoryRef{E}, node::ConstReadNode) where {E}
        w.unknown && return nothing
        node.all && return walk!(w, r.mem)
        if node.elements !== nothing || node.has_non_0_ptr_child
            return walk!(w, r.mem)
        end
        return walk_planned_memref!(w, r.mem, node)
    end

    function walk_planned!(w::DisjointWalk, ::Core.GenericMemory, ::ConstReadNode)
        return not_seen_through!(w)
    end

    function walk_planned!(w::DisjointWalk, ::Core.GenericMemoryRef, ::ConstReadNode)
        return not_seen_through!(w)
    end
else
    function walk_planned!(w::DisjointWalk, a::Array{E}, node::ConstReadNode) where {E}
        w.unknown && return nothing
        node.all && return walk!(w, a)
        if node.elements !== nothing || node.has_non_zero_child
            return walk!(w, a)
        end
        if holds_refs(E)
            planned_seen!(w, a, node.id) && return nothing
        end
        visit!(w) || return nothing
        n = length(a)
        n == 0 && return nothing
        d = UInt(pointer(a))
        n0 = child_at(node, 0)
        add_planned_range!(w, d, d + UInt(max(data_bytes(E, n, n * Base.elsize(a)), 1)), is_written(n0))
        w.unknown && return nothing
        holds_refs(E) || return nothing
        n0 === nothing && return nothing
        return walk_planned_array_elements!(w, a, n0)
    end
end

function walk_planned!(w::DisjointWalk, x::T, node::ConstReadNode) where {T}
    w.unknown && return nothing
    node.all && return walk!(w, x)
    if isprimitivetype(T)
        holds_refs(T) && not_seen_through!(w)
        return nothing
    end
    holds_refs(T) || ismutabletype(T) || return nothing
    if ismutabletype(T)
        planned_seen!(w, x, node.id) && return nothing
        p = UInt(pointer_from_objref(x))
        add_planned_range!(w, p, p + UInt(max(sizeof(T), 1)), is_written(node))
        w.unknown && return nothing
    end
    visit!(w) || return nothing
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
        w.oversize = true
    else
        for (k, c) in node.children
            visit_planned_field_at!(w, x, k, c)
            w.unknown && break
        end
        if !w.unknown && node.elements !== nothing
            walk_planned_all_fields!(w, x, node.elements)
        end
        if !w.unknown && has_bits_refs(T)
            if node.any_ptrint
                walk_bits_refs!(w, x)
            else
                for k in node.ptrints
                    visit_bits_ref_at!(w, x, k)
                    w.unknown && break
                end
            end
        end
    end
    w.depth -= 1
    return nothing
end

# The functions that take a value stored inline and may call themselves for a part of it (see
# `walk_inline!`). `walk!`, `walk_planned!` and the functions for elements are not among them:
# a chain of ever deeper types leads through one of those. This follows the last method of each.
const FOLLOWED_WALKS = (
    walk_inline!, walk_value!, walk_fields!, visit_planned_field_at!, walk_planned_all_fields!,
    visit_bits_ref_at!, walk_bits_refs!,
)
for f in FOLLOWED_WALKS, m in methods(f)
    m.recursion_relation = Returns(true)
end

# The premise above, that a differentiable pointer cannot reach memory of constant origin, holds
# only where activity analysis decides alone. A mixed-activity site that the handler in
# `julia_error` resolves instead of raising, such as `flag ? h.b : z` merging a vector a `Const`
# argument holds with a `Duplicated` one (`constant_argument_data`), is an active value that may
# be the inactive operand at run time: active data written through it lands in the `Const`
# argument's memory, behind any read libEnzyme took the write not to overwrite. The check before
# the call cannot see that, since the arguments are disjoint. So the handler marks the module
# (`record_mixed_activity!`), and `_thunk` compiles the ordinary derivative in place of one
# whose caching relied on the premise in a marked module (`relied_beside_mixed_activity`).
#
# A site needs the mark only where the active value can be memory that existed when the function
# was called and something writes through it (`exposes_written_memory`). Most sites the handler
# resolves are not, as a non-allocating model's kernel shows, whose 103 sites all were not:
# - a store into a field whose every load is inactive (`CONSTANT_FIELD_STORE`), or of a tape
#   member nothing reads: the handler gives these the primal before it marks anything;
# - an inactive operand that holds no pointer, or is an array the function allocated whose
#   elements hold no references, such as `zeros(n)` merged with an active vector: that memory did
#   not exist at the call, and libEnzyme never takes it for memory of constant origin;
# - a merge whose result is only read, such as `cond ? computed : h.b` summed in a loop, or a store
#   of the inactive value into a stack slot whose every load is only read, as `copyto!(dest, src)`
#   builds the `SubArray` it passes to `copyto_unaliased!`: nothing at all is written through it.
function record_mixed_activity!(
        B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(data2::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )
    mod = LLVM.parent(LLVM.parent(LLVM.insert_block(B)))
    flags = LLVM.flags(mod)
    haskey(flags, "enzyme_const_args_disjoint") || return nothing
    haskey(flags, "enzyme_mixed_activity") && return nothing
    exposes_written_memory(val, data2, enzyme_ctx) || return nothing
    flags["enzyme_mixed_activity", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
end

# How many uses `only_read` and `slot_loads!` follow for one site before they answer that the
# site may expose written memory.
const MIXED_SITE_USE_BUDGET = 4096

# The state of the walk from one mixed-activity site: how many more uses it may follow, the
# module and the context that gives Julia types (`abs_typeof`), and, for each function in
# which it meets a call that never returns, whether the module may catch what that call
# throws (`exception_may_be_caught`).
mutable struct MixedSiteWalk
    budget::Int
    const mod::LLVM.Module
    const enzyme_ctx::Union{EnzymeContext, Nothing}
    const caught::Dict{LLVM.Function, Bool}
end
MixedSiteWalk(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing} = nothing) =
    MixedSiteWalk(MIXED_SITE_USE_BUDGET, mod, enzyme_ctx, Dict{LLVM.Function, Bool}())

# Whether `call` ends the run of the function: it never returns, and nothing in the module
# catches what it throws and goes on. What it is passed, such as what a bounds check boxes
# into the error it throws, then reaches no code that runs later, and a derivative that
# completes never took that path.
function ends_primal(call::LLVM.CallInst, walk::MixedSiteWalk)::Bool
    never_returns(call) || return false
    fn = LLVM.parent(LLVM.parent(call))
    caught = get(walk.caught, fn, nothing)
    if caught === nothing
        caught = exception_may_be_caught(fn, walk.mod)
        walk.caught[fn] = caught
    end
    return !caught
end

# Whether an exception raised in `fn` may be caught by a handler that then goes on
# (`resumes_after_exception`) in `fn` or in a function that calls it, directly or through
# others: only those are on the stack when it is raised. libEnzyme's copy of a function it
# differentiates, `preprocess_<name>`, stands for `<name>` and has its callers. A function
# whose address is taken may be called from anywhere, so then any handler of the module counts.
function exception_may_be_caught(fn::LLVM.Function, mod::LLVM.Module)::Bool
    seen = Set{LLVM.Function}()
    todo = LLVM.Function[fn]
    while !isempty(todo)
        f = pop!(todo)
        f in seen && continue
        push!(seen, f)
        resumes_after_exception(f) && return true
        push_callers!(todo, f) || return module_resumes_after_exception(mod)
        name = LLVM.name(f)
        if startswith(name, "preprocess_")
            original = chop(name; head = length("preprocess_"), tail = 0)
            fns = LLVM.functions(mod)
            haskey(fns, original) && push!(todo, fns[original])
        end
    end
    return false
end

# Push onto `todo` the functions that call `f`, directly or through a cast of it; false if `f`
# is used otherwise.
function push_callers!(todo::Vector{LLVM.Function}, @nospecialize(f::LLVM.Value))::Bool
    for u in LLVM.uses(f)
        user = LLVM.user(u)
        if isa(user, LLVM.CallInst) && LLVM.called_operand(user) == f
            any(Base.Fix1(==, f), LLVM.arguments(user)) && return false
            push!(todo, LLVM.parent(LLVM.parent(user)))
        elseif isa(user, LLVM.ConstantExpr) &&
                LLVM.API.LLVMGetConstOpcode(user) in (LLVM.API.LLVMBitCast, LLVM.API.LLVMAddrSpaceCast)
            push_callers!(todo, user) || return false
        else
            return false
        end
    end
    return true
end

function module_resumes_after_exception(mod::LLVM.Module)::Bool
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        resumes_after_exception(fn) && return true
    end
    return false
end

const EXCEPTION_HANDLER_PUSHES = ("jl_enter_handler", "ijl_enter_handler")
const EXCEPTION_HANDLER_ENTRIES = (
    "julia.except_enter", "jl_setjmp", "ijl_setjmp", "__sigsetjmp", "sigsetjmp", "_setjmp", "setjmp",
)

# Whether `fn` enters an exception handler from which it may go on as if nothing had been
# thrown: the code that runs when the entry (`julia.except_enter`, a `setjmp`, or another
# `returns_twice` call) returns nonzero can reach a `ret`. A handler whose catch block only
# cleans up and rethrows, as Julia's `try ... finally` does, stops no exception. An entry
# whose catch block is not found counts as one that goes on, as does a handler pushed
# without an entry (`catches_exceptions` names the calls).
function resumes_after_exception(fn::LLVM.Function)::Bool
    entries = 0
    pushes = 0
    for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        isa(inst, LLVM.CallInst) || continue
        callee = LLVM.called_operand(inst)
        isa(callee, LLVM.Function) || continue
        nm = LLVM.name(callee)
        if nm in EXCEPTION_HANDLER_PUSHES
            pushes += 1
        elseif nm in EXCEPTION_HANDLER_ENTRIES || haskey(callee.function_attributes, :returns_twice)
            entries += 1
            catch_block_resumes(inst) && return true
        end
    end
    return pushes > 0 && entries == 0
end

# Whether the code that runs when the handler entry `entry` returns nonzero, which a
# comparison with zero sends to a block of its own, can reach a `ret`.
function catch_block_resumes(entry::LLVM.CallInst)::Bool
    found = false
    for u in LLVM.uses(entry)
        cmp = LLVM.user(u)
        isa(cmp, LLVM.ICmpInst) || return true
        pred = LLVM.predicate(cmp)
        (pred == LLVM.API.LLVMIntEQ || pred == LLVM.API.LLVMIntNE) || return true
        ops = LLVM.operands(cmp)
        zero = ops[1] == entry ? ops[2] : ops[1]
        (isa(zero, LLVM.ConstantInt) && convert(Int, zero) == 0) || return true
        for cu in LLVM.uses(cmp)
            br = LLVM.user(cu)
            (isa(br, LLVM.BrInst) && LLVM.isconditional(br)) || return true
            succs = LLVM.successors(br)
            # A nonzero entry makes `eq` false and `ne` true.
            reaches_return(pred == LLVM.API.LLVMIntEQ ? succs[2] : succs[1]) && return true
            found = true
        end
    end
    return !found
end

function reaches_return(bb::LLVM.BasicBlock)::Bool
    seen = Set{LLVM.BasicBlock}()
    todo = LLVM.BasicBlock[bb]
    while !isempty(todo)
        b = pop!(todo)
        b in seen && continue
        push!(seen, b)
        term = LLVM.terminator(b)
        isa(term, LLVM.RetInst) && return true
        for succ in LLVM.successors(term)
            push!(todo, succ)
        end
    end
    return false
end

# Whether the mixed-activity site `val` (a phi, select or store of the original function) can
# make an active value point to memory that existed at the call and that something writes
# through, when its inactive operand `data2` is that value at run time.
function exposes_written_memory(
        @nospecialize(val::LLVM.Value), @nospecialize(data2::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Bool
    holds_pointer(data2.value_type) || return false
    fresh_reference_free_array(data2, enzyme_ctx, Set{LLVM.Value}()) && return false
    seen = Set{LLVM.Value}()
    walk = MixedSiteWalk(LLVM.parent(LLVM.parent(LLVM.parent(val))), enzyme_ctx)
    if isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        return !only_read(val, seen, walk)
    elseif isa(val, LLVM.StoreInst) && val.operands[1] == data2
        return !slot_only_read(val.operands[2], seen, walk)
    end
    return true
end

holds_pointer(@nospecialize(ty::LLVM.LLVMType))::Bool = false
holds_pointer(::LLVM.PointerType)::Bool = true
holds_pointer(ty::LLVM.ArrayType)::Bool = holds_pointer(read_plan_array_eltype(ty))
holds_pointer(ty::LLVM.VectorType)::Bool = holds_pointer(ty.element_type)
function holds_pointer(ty::LLVM.StructType)::Bool
    for el in LLVM.elements(ty)
        holds_pointer(el) && return true
    end
    return false
end

# Whether `v` is, through casts, phis and selects, an array the function allocated with its own
# element storage (`fresh_array_allocation`), whose elements hold no references: no memory it
# reaches existed when the function was called.
function fresh_reference_free_array(
        @nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, seen::Set{LLVM.Value}
    )::Bool
    while isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst)
        v = v.operands[1]
    end
    v in seen && return true
    push!(seen, v)
    if isa(v, LLVM.PHIInst)
        for (x, _) in v.incoming
            fresh_reference_free_array(x, enzyme_ctx, seen) || return false
        end
        return true
    elseif isa(v, LLVM.SelectInst)
        return fresh_reference_free_array(v.operands[2], enzyme_ctx, seen) &&
            fresh_reference_free_array(v.operands[3], enzyme_ctx, seen)
    end
    legal, TT, _ = abs_typeof(v, enzyme_ctx, true)
    (legal && is_array_type(TT) && isbitstype(eltype(TT))) || return false
    return fresh_array_allocation(v, TT, enzyme_ctx) !== nothing
end

# Whether nothing writes through `v`, a value that holds a pointer, through a pointer derived
# from it, or through a pointer read from memory it reaches: every use reads, compares, or passes
# it to code that does only that. A use that cannot be followed answers no.
function only_read(@nospecialize(v::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    v in seen && return true
    push!(seen, v)
    for u in v.uses
        (walk.budget -= 1) < 0 && return false
        user = u.user
        isa(user, LLVM.Instruction) || return false
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) ||
                isa(user, LLVM.SelectInst) || isa(user, LLVM.ExtractValueInst) ||
                isa(user, LLVM.InsertValueInst)
            only_read(user, seen, walk)
        elseif isa(user, LLVM.LoadInst)
            !holds_pointer(user.value_type) || only_read(user, seen, walk)
        elseif isa(user, LLVM.StoreInst)
            # A store through `v` writes; one of `v` must go to a stack slot that is only read.
            user.operands[2] != v && slot_only_read(user.operands[2], seen, walk)
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}())
        elseif isa(user, LLVM.CallInst)
            call_only_reads(user, v, seen, walk)
        else
            false
        end
        ok || return false
    end
    return true
end

function call_only_reads(
        call::LLVM.CallInst, @nospecialize(v::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk
    )::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && callee != v) || return false
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return true
    end
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        args = call.arguments
        if args[2] == v && args[1] != v && args[3] != v &&
                walk.enzyme_ctx !== nothing && is_pointerfree_copy(call, walk.enzyme_ctx)
            return true
        end
        return false
    end
    nm = callee.name
    (nm == "llvm.enzyme.lifetime_start" || nm == "llvm.enzyme.lifetime_end") && return true
    (nm == "julia.write_barrier" || nm == "llvm.julia.gc_preserve_begin" || nm == "llvm.julia.gc_preserve_end") && return true
    nm in OBJECT_ID_FUNCTIONS && return true
    # The same object, or the address of its data.
    (nm == "julia.gc_loaded" || nm == "julia.pointer_from_objref") && return only_read(call, seen, walk)
    # libEnzyme never takes a write in a call it does not differentiate to leave memory of
    # constant origin alone, and the pointer does not outlive the call.
    inactive_call_arguments(call, v) && return true
    blas_read_arguments(call, v) && return true
    ends_primal(call, walk) && return true
    # A runtime call that writes nothing its arguments refer to, such as `copy`'s
    # `jl_array_copy`. A copy of elements that hold no references shares no memory with
    # `v`; otherwise what it returns may point where `v` does, and is followed.
    if is_nonwriting_runtime_call(call)
        walk.enzyme_ctx !== nothing && is_pointerfree_runtime_copy(call, v, walk.enzyme_ctx) && return true
        return only_read(call, seen, walk)
    end
    (isempty(callee.blocks) || LLVM.isvararg(LLVM.function_type(callee))) && return false
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == v || continue
        only_read(params[i], seen, walk) || return false
    end
    return true
end

# Collect every direct call to `fn` (and, for libEnzyme's `preprocess_<name>` clone, to `<name>`),
# returning `false` if any use takes the function's address or passes it as an argument.
function direct_call_sites!(calls::Vector{LLVM.CallInst}, fn::LLVM.Function, mod::LLVM.Module)::Bool
    function collect_uses!(@nospecialize(v::LLVM.Value))::Bool
        for u in LLVM.uses(v)
            user = LLVM.user(u)
            if isa(user, LLVM.CallInst) && LLVM.called_operand(user) == v
                any(Base.Fix1(==, v), LLVM.arguments(user)) && return false
                push!(calls, user)
            elseif isa(user, LLVM.ConstantExpr) &&
                    LLVM.API.LLVMGetConstOpcode(user) in (LLVM.API.LLVMBitCast, LLVM.API.LLVMAddrSpaceCast)
                collect_uses!(user) || return false
            else
                return false
            end
        end
        return true
    end
    collect_uses!(fn) || return false
    name = LLVM.name(fn)
    if startswith(name, "preprocess_")
        original = chop(name; head = length("preprocess_"), tail = 0)
        fns = LLVM.functions(mod)
        if haskey(fns, original)
            orig = fns[original]
            length(orig.parameters) == length(fn.parameters) || return false
            collect_uses!(orig) || return false
        end
    end
    return !isempty(calls)
end

# Whether every load that can read the slot field `ptr` points to is `only_read`: a constant
# offset into an `alloca`, into an object the function allocates (Enzyme.jl moves a stack
# slot that holds references to the heap, `julia.gc_alloc_obj`), or into an `sret`/`return_roots`
# slot parameter passed by every direct caller, followed into internal callees.
function slot_only_read(@nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    return slot_only_read_at(ptr, 0, seen, Set{Tuple{LLVM.Value, Int}}(), walk)
end

function slot_only_read_at(
        @nospecialize(ptr::LLVM.Value), extra_off::Int, seen::Set{LLVM.Value},
        slot_seen::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk,
    )::Bool
    base, off = constant_field_pointer(ptr)
    field = off + extra_off
    (base, field) in slot_seen && return true
    push!(slot_seen, (base, field))
    if isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS
        dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(base))))
        loads = Tuple{LLVM.LoadInst, Int}[]
        slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), walk, dl) || return false
        for (ld, _) in loads
            only_read(ld, seen, walk) || return false
        end
        return true
    elseif isa(base, LLVM.Argument)
        fn = LLVM.parent(base)
        dl = LLVM.datalayout(LLVM.parent(fn))
        loads = Tuple{LLVM.LoadInst, Int}[]
        slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), walk, dl) || return false
        for (ld, _) in loads
            only_read(ld, seen, walk) || return false
        end
        arg_idx = 0
        for (i, prm) in enumerate(fn.parameters)
            if prm == base
                arg_idx = i
                break
            end
        end
        arg_idx == 0 && return false
        calls = LLVM.CallInst[]
        direct_call_sites!(calls, fn, walk.mod) || return false
        for call in calls
            arg_idx <= length(call.arguments) || return false
            slot_only_read_at(call.arguments[arg_idx], field, seen, slot_seen, walk) || return false
        end
        return true
    end
    return false
end

# Collect into `loads` every `(load, offset)` through `ptr`, which points `offset` bytes into a
# stack slot, that overlaps `[field, field + sz)`. False if the slot's memory can be read
# otherwise: its address stored, or passed where it cannot be followed.
function slot_loads!(
        loads::Vector{Tuple{LLVM.LoadInst, Int}}, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int,
        visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk, dl::LLVM.DataLayout;
        sz::Int = sizeof(Ptr{Cvoid}), stop_on_custom::Bool = false,
    )::Bool
    (ptr, offset) in visited && return true
    push!(visited, (ptr, offset))
    for u in ptr.uses
        (walk.budget -= 1) < 0 && return false
        user = u.user
        isa(user, LLVM.Instruction) || return false
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            slot_loads!(loads, user, field, offset, visited, walk, dl; sz, stop_on_custom)
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            off !== nothing && slot_loads!(loads, user, field, offset + off, visited, walk, dl; sz, stop_on_custom)
        elseif isa(user, LLVM.LoadInst)
            lsz = Int(LLVM.storage_size(dl, user.value_type))
            offset < field + sz && field < offset + lsz && push!(loads, (user, offset))
            true
        elseif isa(user, LLVM.StoreInst)
            # A write into the slot is fine; its address stored anywhere is not.
            user.operands[1] != ptr
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.CallInst)
            slot_call_loads!(loads, user, ptr, field, offset, visited, walk, dl; sz, stop_on_custom)
        else
            false
        end
        ok || return false
    end
    return true
end

function slot_call_loads!(
        loads::Vector{Tuple{LLVM.LoadInst, Int}}, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value),
        field::Int, offset::Int, visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk,
        dl::LLVM.DataLayout; sz::Int = sizeof(Ptr{Cvoid}), stop_on_custom::Bool = false,
    )::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && callee != ptr) || return false
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return true
    end
    # Julia 1.12 zeroes the roots array of a by-reference argument first.
    if intr == LLVM.Intrinsic("llvm.memset").id
        args = call.arguments
        return args[1] == ptr && args[2] != ptr && args[3] != ptr
    end
    # Julia's `throw_boundserror` copies the index tuple it is passed out of the slot.
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        return slot_transfer_skips_range(call.arguments, ptr, field, sz, offset)
    end
    nm = callee.name
    nm in OBJECT_ID_FUNCTIONS && return true
    # What libEnzyme makes of a slot before differentiating (as `constant_slot_load` reads
    # it): renamed lifetime markers, and for a slot it moves to the heap a write barrier per
    # pointer stored into it and a call that zeroes it (`enzyme_zerostack`), none of which
    # reads a field.
    (nm == "llvm.enzyme.lifetime_start" || nm == "llvm.enzyme.lifetime_end") && return true
    if nm == "julia.write_barrier"
        # The slot as the parent of a store; as a stored child it escapes.
        args = call.arguments
        return args[1] == ptr && !any(Base.Fix1(==, ptr), @view args[2:end])
    end
    if haskey(call.metadata, "enzyme_zerostack")
        args = call.arguments
        return args[1] == ptr && args[2] != ptr && args[3] != ptr
    end
    ends_primal(call, walk) && return true
    stop_on_custom && custom_rule_callee(callee) && return false
    (isempty(callee.blocks) || LLVM.isvararg(LLVM.function_type(callee))) && return false
    # The callee reads the slot through the parameter that receives it, `offset` bytes in.
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        slot_loads!(loads, params[i], field, offset, visited, walk, dl; sz, stop_on_custom) || return false
    end
    return true
end

# Whether a memcpy or memmove with arguments `args` (destination, source, length) leaves the
# range `[field, field + sz)` unread, where `ptr` points `offset` bytes into the slot: a copy
# into the slot writes it, as a store does; a copy out of it must have a constant length and
# copy no byte of the range, so what the range holds goes nowhere else.
function slot_transfer_skips_range(
        args::LLVM.CallArgumentSet, @nospecialize(ptr::LLVM.Value), field::Int, sz::Int, offset::Int,
    )::Bool
    dst, src, len = args[1], args[2], args[3]
    len == ptr && return false
    src == ptr || return dst == ptr
    dst == ptr && return false
    isa(len, LLVM.ConstantInt) || return false
    n = convert(Int, len)
    return !(offset < field + sz && field < offset + n)
end

slot_transfer_skips_field(
    args::LLVM.CallArgumentSet, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int,
)::Bool = slot_transfer_skips_range(args, ptr, field, sizeof(Ptr{Cvoid}), offset)

relied_beside_mixed_activity(mod::LLVM.Module) =
    haskey(LLVM.flags(mod), "enzyme_const_origin_relied") &&
    haskey(LLVM.flags(mod), "enzyme_mixed_activity")

# Marks `mod`'s derivative as right only for calls whose `Const` arguments share no memory
# with the other arguments (module flag `enzyme_const_origin_relied`), as libEnzyme does when
# a caching decision of its own relies on that: `_link` then keeps the check `autodiff` makes
# before each call.
function record_const_origin_reliance!(mod::LLVM.Module)
    haskey(LLVM.flags(mod), "enzyme_const_origin_relied") && return nothing
    LLVM.flags(mod)["enzyme_const_origin_relied", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
end

# `job` without `ConstArgsDisjoint`: the ordinary derivative.
function without_const_args_disjoint(@nospecialize(job::CompilerJob))
    p = job.config.params
    params = EnzymeCompilerParams(
        p.params, p.TT, p.mode, p.width, p.rt, p.run_enzyme, p.abiwrap, p.modifiedBetween,
        p.returnPrimal, p.shadowInit, p.expectedTapeType, p.ABI, p.err_if_func_written,
        p.runtimeActivity, p.strongZero, p.atomicAdd, false, p.byPointerArguments,
    )
    return CompilerJob(job.source, CompilerConfig(job.config; params), job.world)
end

# ---- Compile-time read planner ----

mutable struct BuildReadNode
    all::Bool
    used::Bool
    any_ptrint::Bool
    ptrints::Set{Int}
    children::Dict{Int, BuildReadNode}
    elements::Union{Nothing, BuildReadNode}
    written::Bool
end
BuildReadNode() = BuildReadNode(false, false, false, Set{Int}(), Dict{Int, BuildReadNode}(), nothing, false)

mutable struct ReadPlanner
    const dl::LLVM.DataLayout
    const walk::MixedSiteWalk
    const summaries::Dict{Tuple{LLVM.Function, Int}, BuildReadNode}
    const active::Set{Tuple{LLVM.Function, Int}}
    const seen::Set{Tuple{LLVM.Value, BuildReadNode, Int}}
    budget::Int
    nodes::Int
end

# A planner for one question.
ReadPlanner(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing}) = ReadPlanner(
    mod.datalayout, MixedSiteWalk(READ_PLAN_MAX_STEPS, mod, enzyme_ctx, Dict{LLVM.Function, Bool}()),
    Dict{Tuple{LLVM.Function, Int}, BuildReadNode}(), Set{Tuple{LLVM.Function, Int}}(),
    Set{Tuple{LLVM.Value, BuildReadNode, Int}}(), READ_PLAN_MAX_STEPS, 1,
)

@inline read_plan_shift(off::Int, k::Int) =
    off == READ_PLAN_UNKNOWN_OFFSET ? READ_PLAN_UNKNOWN_OFFSET : off + k

# Whether a store of `val` may store something with a derivative: a number or a reference to numbers. Any
# integer may be a number, too: a function can store its bits, also after it computed with them.
function may_store_derivative(@nospecialize(val::LLVM.Value))::Bool
    isa(val, LLVM.Constant) && return false
    ty = val.value_type
    return !(holds_float(ty) || holds_pointer(ty)) || may_be_active(nothing, val)
end

function read_plan_give_up!(n::BuildReadNode)
    n.all = true
    n.used = true
    return nothing
end

function read_plan_record_ptrint!(n::BuildReadNode, off::Int)
    n.used = true
    if off == READ_PLAN_UNKNOWN_OFFSET || off < 0
        n.any_ptrint = true
    else
        push!(n.ptrints, off)
    end
    return nothing
end

function read_plan_child!(p::ReadPlanner, n::BuildReadNode, off::Int)::Union{Nothing, BuildReadNode}
    c = get(n.children, off, nothing)
    c === nothing || return c
    if p.nodes >= READ_PLAN_MAX_NODES
        read_plan_give_up!(n)
        return nothing
    end
    p.nodes += 1
    c = BuildReadNode()
    n.children[off] = c
    return c
end

function read_plan_elements!(p::ReadPlanner, n::BuildReadNode)::Union{Nothing, BuildReadNode}
    n.elements === nothing || return n.elements
    if p.nodes >= READ_PLAN_MAX_NODES
        read_plan_give_up!(n)
        return nothing
    end
    p.nodes += 1
    c = BuildReadNode()
    n.elements = c
    return c
end

function read_plan_target!(p::ReadPlanner, n::BuildReadNode, off::Int)::Union{Nothing, BuildReadNode}
    if off == READ_PLAN_UNKNOWN_OFFSET
        return read_plan_elements!(p, n)
    elseif off < 0
        read_plan_give_up!(n)
        return nothing
    else
        return read_plan_child!(p, n, off)
    end
end

read_plan_array_eltype(ty::LLVM.ArrayType) = LLVM.LLVMType(LLVM.API.LLVMGetElementType(ty))
read_plan_is_aggregate(@nospecialize(ty)) = ty isa LLVM.StructType || ty isa LLVM.ArrayType

function read_plan_is_ptrint(@nospecialize(ty::LLVM.LLVMType))::Bool
    return ty isa LLVM.IntegerType && LLVM.width(ty) >= 8 * READ_PLAN_PTR_SIZE
end

function read_plan_holds_pointer_or_ptrint(@nospecialize(ty::LLVM.LLVMType))::Bool
    ty isa LLVM.PointerType && return true
    read_plan_is_ptrint(ty) && return true
    if ty isa LLVM.VectorType
        return read_plan_holds_pointer_or_ptrint(ty.element_type)
    elseif ty isa LLVM.ArrayType
        return read_plan_holds_pointer_or_ptrint(read_plan_array_eltype(ty))
    elseif ty isa LLVM.StructType
        for el in LLVM.elements(ty)
            read_plan_holds_pointer_or_ptrint(el) && return true
        end
    end
    return false
end

function read_plan_extract_indices(inst::LLVM.ExtractValueInst)::Vector{Int}
    n = LLVM.API.LLVMGetNumIndices(inst)
    ptr = LLVM.API.LLVMGetIndices(inst)
    return Int[Int(unsafe_load(ptr, j)) for j in 1:n]
end

function read_plan_aggregate_offset(dl::LLVM.DataLayout, @nospecialize(ty::LLVM.LLVMType), idx::Vector{Int})
    off = 0
    for i in idx
        if ty isa LLVM.StructType
            off += Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i))
            ty = LLVM.elements(ty)[i + 1]
        else
            ty = read_plan_array_eltype(ty)
            off += i * Int(LLVM.abi_size(dl, ty))
        end
    end
    return off, ty
end

function read_plan_merge_node!(p::ReadPlanner, a::BuildReadNode, b::BuildReadNode, depth::Int)
    a === b && return nothing
    a.used |= b.used
    a.written |= b.written
    if b.all || depth > READ_PLAN_MAX_DEPTH
        return read_plan_give_up!(a)
    end
    a.any_ptrint |= b.any_ptrint
    for k in b.ptrints
        push!(a.ptrints, k)
    end
    for (k, c) in b.children
        dst = read_plan_child!(p, a, k)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, c, depth + 1)
        a.all && return nothing
    end
    if b.elements !== nothing
        dst = read_plan_elements!(p, a)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, b.elements, depth + 1)
    end
    return nothing
end

function read_plan_merge_summary!(p::ReadPlanner, n::BuildReadNode, off::Int, s::BuildReadNode, depth::Int)
    n.used |= s.used
    n.written |= s.written
    s.all && return read_plan_give_up!(n)
    if s.any_ptrint
        n.any_ptrint = true
    end
    for k in s.ptrints
        read_plan_record_ptrint!(n, read_plan_shift(off, k))
    end
    for (k, c) in s.children
        dst = read_plan_target!(p, n, read_plan_shift(off, k))
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, c, depth + 1)
        n.all && return nothing
    end
    if s.elements !== nothing
        dst = read_plan_elements!(p, n)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, s.elements, depth + 1)
    end
    return nothing
end

function read_plan_summary!(p::ReadPlanner, f::LLVM.Function, i::Int)::BuildReadNode
    key = (f, i)
    s = get(p.summaries, key, nothing)
    s === nothing || return s
    if key in p.active
        s = BuildReadNode()
        read_plan_give_up!(s)
        return s
    end
    push!(p.active, key)
    s = BuildReadNode()
    read_plan_follow!(p, LLVM.parameters(f)[i], s, 0, 0)
    delete!(p.active, key)
    p.summaries[key] = s
    return s
end

# Follow every use of `v`, which either points `off` bytes into the object of `n` (pointer) or
# holds that object's bytes starting at `off` (aggregate).
function read_plan_follow!(p::ReadPlanner, @nospecialize(v::LLVM.Value), n::BuildReadNode, off::Int, depth::Int)
    n.all && return nothing
    if (p.budget -= 1) < 0 || depth > READ_PLAN_MAX_DEPTH
        return read_plan_give_up!(n)
    end
    key = (v, n, off)
    key in p.seen && return nothing
    push!(p.seen, key)
    for u in LLVM.uses(v)
        n.all && return nothing
        user = LLVM.user(u)
        if !isa(user, LLVM.Instruction)
            read_plan_give_up!(n)
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                isa(user, LLVM.PHIInst) || isa(user, LLVM.FreezeInst)
            read_plan_follow!(p, user, n, off, depth)
        elseif isa(user, LLVM.SelectInst)
            ops = LLVM.operands(user)
            (ops[2] == v || ops[3] == v) && read_plan_follow!(p, user, n, off, depth)
        elseif isa(user, LLVM.GetElementPtrInst)
            if LLVM.operands(user)[1] == v
                k = constant_gep_offset(user)
                read_plan_follow!(p, user, n, k === nothing ? READ_PLAN_UNKNOWN_OFFSET : read_plan_shift(off, k), depth)
            else
                read_plan_give_up!(n)
            end
        elseif isa(user, LLVM.LoadInst)
            n.used = true
            ty = LLVM.value_type(user)
            if ty isa LLVM.PointerType
                c = read_plan_target!(p, n, off)
                c === nothing || read_plan_follow!(p, user, c, 0, depth + 1)
            elseif read_plan_is_aggregate(ty)
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_follow!(p, user, n, off, depth)
            elseif ty isa LLVM.VectorType
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_give_up!(n)
            elseif read_plan_is_ptrint(ty)
                read_plan_record_ptrint!(n, off)
            end
        elseif isa(user, LLVM.ExtractValueInst)
            n.used = true
            k, ty = read_plan_aggregate_offset(p.dl, LLVM.value_type(v), read_plan_extract_indices(user))
            o = read_plan_shift(off, k)
            if ty isa LLVM.PointerType
                c = read_plan_target!(p, n, o)
                c === nothing || read_plan_follow!(p, user, c, 0, depth + 1)
            elseif read_plan_is_aggregate(ty)
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_follow!(p, user, n, o, depth)
            elseif ty isa LLVM.VectorType
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_give_up!(n)
            elseif read_plan_is_ptrint(ty)
                read_plan_record_ptrint!(n, o)
            end
        elseif isa(user, LLVM.InsertValueInst)
            if LLVM.operands(user)[2] == v
                read_plan_give_up!(n)
            else
                read_plan_follow!(p, user, n, off, depth)
            end
        elseif isa(user, LLVM.StoreInst)
            if LLVM.operands(user)[1] == v
                read_plan_stored!(p, user, n, off, depth)
            else
                n.used = true
                n.written |= may_store_derivative(LLVM.operands(user)[1])
            end
        elseif isa(user, LLVM.ICmpInst)
            nothing
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}()) || read_plan_give_up!(n)
        elseif isa(user, LLVM.CallInst)
            read_plan_call!(p, user, v, n, off, depth)
        else
            read_plan_give_up!(n)
        end
    end
    return nothing
end

# Follow every load of the byte range `[field, field + sz)` stored into stack/heap slot `base`.
function read_plan_follow_slot_range!(
        p::ReadPlanner, @nospecialize(base::LLVM.Value), field::Int, sz::Int,
        n::BuildReadNode, off::Int, depth::Int, is_agg::Bool,
    )
    loads = Tuple{LLVM.LoadInst, Int}[]
    p.walk.budget = min(p.walk.budget, p.budget)
    ok = slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), p.walk, p.dl; sz, stop_on_custom = true)
    p.budget = p.walk.budget
    ok || return read_plan_give_up!(n)
    for (ld, loff) in loads
        n.all && return nothing
        lty = LLVM.value_type(ld)
        if !is_agg
            if lty isa LLVM.PointerType && loff == field
                read_plan_follow!(p, ld, n, off, depth)
            else
                read_plan_give_up!(n)
            end
        else
            lsz = Int(LLVM.storage_size(p.dl, lty))
            inside = loff >= field && loff + lsz <= field + sz
            if lty isa LLVM.PointerType && inside
                c = read_plan_target!(p, n, read_plan_shift(off, loff - field))
                c === nothing || read_plan_follow!(p, ld, c, 0, depth + 1)
            elseif read_plan_is_aggregate(lty) && inside
                read_plan_holds_pointer_or_ptrint(lty) &&
                    read_plan_follow!(p, ld, n, read_plan_shift(off, loff - field), depth)
            elseif read_plan_is_ptrint(lty) && inside
                read_plan_record_ptrint!(n, read_plan_shift(off, loff - field))
            elseif !read_plan_holds_pointer_or_ptrint(lty)
                n.used = true
            else
                read_plan_give_up!(n)
            end
        end
    end
    return nothing
end

function read_plan_stored!(p::ReadPlanner, st::LLVM.StoreInst, n::BuildReadNode, off::Int, depth::Int)
    v = LLVM.operands(st)[1]
    base, field = constant_field_pointer(LLVM.operands(st)[2])
    if !(isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS)
        return read_plan_give_up!(n)
    end
    vty = LLVM.value_type(v)
    if read_plan_is_aggregate(vty)
        if field == 0
            return read_plan_follow!(p, base, n, off, depth)
        end
        sz = Int(LLVM.storage_size(p.dl, vty))
        return read_plan_follow_slot_range!(p, base, field, sz, n, off, depth, true)
    end
    return read_plan_follow_slot_range!(p, base, field, READ_PLAN_PTR_SIZE, n, off, depth, false)
end

# The runtime functions that return an element of an array, or of its memory from Julia 1.11 on, where Enzyme cannot
# tell how the elements are stored.
const ELEMENT_CALLS = VERSION < v"1.11-" ? ("jl_arrayref",) : ("jl_genericmemoryref",)

function read_plan_call!(p::ReadPlanner, call::LLVM.CallInst, @nospecialize(v::LLVM.Value), n::BuildReadNode, off::Int, depth::Int)
    callee = LLVM.called_operand(call)
    isa(callee, LLVM.Function) || return read_plan_give_up!(n)
    callee == v && return read_plan_give_up!(n)
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return nothing
    end
    if intr == LLVM.Intrinsic("llvm.memset").id
        args = LLVM.arguments(call)
        (args[1] == v && args[2] != v && args[3] != v) || return read_plan_give_up!(n)
        n.used = true
        return nothing
    end
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        args = LLVM.arguments(call)
        args[3] == v && return read_plan_give_up!(n)
        args[2] == v || (n.used = n.written = true; return nothing)
        n.used = true
        if p.walk.enzyme_ctx !== nothing && is_pointerfree_copy(call, p.walk.enzyme_ctx)
            return nothing
        end
        base, field = constant_field_pointer(args[1])
        (isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS) ||
            return read_plan_give_up!(n)
        if field == 0
            return read_plan_follow!(p, base, n, off, depth)
        end
        isa(args[3], LLVM.ConstantInt) || return read_plan_give_up!(n)
        sz = convert(Int, args[3])
        return read_plan_follow_slot_range!(p, base, field, sz, n, off, depth, true)
    end
    nm = LLVM.name(callee)
    (nm == "llvm.enzyme.lifetime_start" || nm == "llvm.enzyme.lifetime_end") && return nothing
    nm in (CONSTANT_STORAGE_CHECK, OVERWRITTEN_READ_CHECK) && return nothing
    (nm == "julia.write_barrier" || nm == "llvm.julia.gc_preserve_begin" || nm == "llvm.julia.gc_preserve_end") && return nothing
    nm in OBJECT_ID_FUNCTIONS && return nothing
    if nm == "julia.pointer_from_objref"
        return read_plan_follow!(p, call, n, off, depth)
    end
    if nm == "julia.gc_loaded"
        args = LLVM.arguments(call)
        if length(args) >= 2 && args[2] == v
            return read_plan_follow!(p, call, n, off, depth)
        end
        # `args[1]` is the GC owner (on Julia 1.11+, a `Memory` whose data pointer sits at
        # offset `READ_PLAN_PTR_SIZE`). Follow the derived data pointer there.
        @static if VERSION >= v"1.11"
            if p.walk.enzyme_ctx !== nothing
                legal, jTy, _ = abs_typeof(v, p.walk.enzyme_ctx)
                if legal && isa(jTy, DataType) && jTy <: GenericMemory
                    c = read_plan_target!(p, n, READ_PLAN_PTR_SIZE)
                    c === nothing || read_plan_follow!(p, call, c, READ_PLAN_UNKNOWN_OFFSET, depth + 1)
                    return nothing
                end
            end
        end
        return read_plan_follow!(p, call, n, READ_PLAN_UNKNOWN_OFFSET, depth)
    end
    if public_runtime_name(nm) in ELEMENT_CALLS && first(LLVM.arguments(call)) == v
        n.used = true
        data = read_plan_target!(p, n, read_plan_shift(off, ELEMENT_POINTER_OFFSET))
        element = data === nothing ? nothing : read_plan_elements!(p, data)
        element === nothing || read_plan_follow!(p, call, element, 0, depth + 2)
        return nothing
    end
    if blas_read_arguments(call, v)
        n.used = true
        return nothing
    end
    ends_primal(call, p.walk) && return nothing
    if p.walk.enzyme_ctx !== nothing && is_pointerfree_runtime_copy(call, v, p.walk.enzyme_ctx)
        n.used = true
        return nothing
    end
    if nm == "jl_array_copy" || nm == "ijl_array_copy"
        n.used = true
        return read_plan_follow!(p, call, n, off, depth)
    end
    # A custom rule may read anything reachable from its `Const` argument, in its reverse pass
    # too, whatever the primal code of `callee` reads (`custom_rule_callee`).
    custom_rule_callee(callee) && return read_plan_give_up!(n)
    if isempty(LLVM.blocks(callee)) || LLVM.isvararg(LLVM.function_type(callee))
        return read_plan_give_up!(n)
    end
    for (i, arg) in enumerate(LLVM.arguments(call))
        arg == v || continue
        read_plan_merge_summary!(p, n, off, read_plan_summary!(p, callee, i), depth)
    end
    return nothing
end

function build_merged_node(n::BuildReadNode)::Union{Nothing, BuildReadNode}
    isempty(n.children) && n.elements === nothing && return nothing
    u = BuildReadNode()
    for c in values(n.children)
        u.used |= c.used
        u.written |= c.written
        if c.all
            u.all = true
            break
        end
        read_plan_merge_build!(u, c, 0)
    end
    if !u.all && n.elements !== nothing
        read_plan_merge_build!(u, n.elements, 0)
    end
    return u
end

function read_plan_merge_build!(a::BuildReadNode, b::BuildReadNode, depth::Int)
    a.used |= b.used
    a.written |= b.written
    if b.all || depth > READ_PLAN_MAX_DEPTH
        a.all = true
        return nothing
    end
    a.any_ptrint |= b.any_ptrint
    for k in b.ptrints
        push!(a.ptrints, k)
    end
    for (k, c) in b.children
        dst = get!(BuildReadNode, a.children, k)
        read_plan_merge_build!(dst, c, depth + 1)
        a.all && return nothing
    end
    if b.elements !== nothing
        a.elements === nothing && (a.elements = BuildReadNode())
        read_plan_merge_build!(a.elements::BuildReadNode, b.elements, depth + 1)
    end
    return nothing
end

function next_read_node_id!(counter::Base.RefValue{UInt32})::UInt32
    id = counter[] + UInt32(1)
    counter[] = id
    return id
end

function const_read_all(counter::Base.RefValue{UInt32})::ConstReadNode
    return ConstReadNode(
        next_read_node_id!(counter), true, false, false, false, false,
        Int[], Pair{Int, ConstReadNode}[], nothing, nothing, true,
    )
end

function compile_read_node(n::BuildReadNode, counter::Base.RefValue{UInt32})::ConstReadNode
    n.all && return const_read_all(counter)
    id = next_read_node_id!(counter)
    ch = Pair{Int, ConstReadNode}[k => compile_read_node(c, counter) for (k, c) in n.children]
    sort!(ch; by = first)
    has_non_zero = any(p -> p.first != 0, ch)
    has_non_ptr = any(p -> p.first != READ_PLAN_PTR_SIZE, ch)
    has_non_0_ptr = any(p -> p.first != 0 && p.first != READ_PLAN_PTR_SIZE, ch)
    el = n.elements === nothing ? nothing : compile_read_node(n.elements, counter)
    mbuild = build_merged_node(n)
    merged = mbuild === nothing ? nothing : compile_read_node(mbuild, counter)
    pts = sort!(collect(n.ptrints))
    return ConstReadNode(id, false, has_non_zero, has_non_ptr, has_non_0_ptr, n.any_ptrint, pts, ch, el, merged, n.written)
end

function param_layout_matches(
        dl::LLVM.DataLayout, primalf::LLVM.Function, param_idx::Int,
        @nospecialize(source_typ::Type), isboxed::Bool,
    )::Bool
    prm_ty = LLVM.value_type(LLVM.parameters(primalf)[param_idx])
    _, byref = enzyme_extract_parm_type(primalf, param_idx, false)
    if isboxed || byref == GPUCompiler.MUT_REF || byref == GPUCompiler.BITS_REF
        return prm_ty isa LLVM.PointerType
    end
    if read_plan_is_aggregate(prm_ty)
        return isconcretetype(source_typ) && !ismutabletype(source_typ) &&
            Int(LLVM.abi_size(dl, prm_ty)) == sizeof(source_typ)
    end
    if prm_ty isa LLVM.PointerType
        return ismutabletype(source_typ) || !isconcretetype(source_typ)
    end
    return false
end

# Build the compile-time read plan for all `Const` annotations of `primalf` (before AD alters
# its IR). `TT.parameters` aligns with `(f, args...)` at run time; parameter mapping mirrors
# `enzyme!`'s `args_activity` loop.
function plan_const_args(
        primalf::LLVM.Function, @nospecialize(TT::Type), boxedArgs::Set{Int},
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::ConstReadPlan
    mod = LLVM.parent(primalf)
    dl = LLVM.datalayout(mod)
    params = collect(LLVM.parameters(primalf))
    param_idx = has_swiftself(primalf) ? 1 : 0
    seen_roots = 0
    nodes = Union{Nothing, ConstReadNode}[nothing for _ in 1:length(TT.parameters)]
    counter = Ref(UInt32(0))
    walk = MixedSiteWalk(READ_PLAN_MAX_STEPS, mod, enzyme_ctx, Dict{LLVM.Function, Bool}())
    summaries = Dict{Tuple{LLVM.Function, Int}, BuildReadNode}()
    for (i, A) in enumerate(TT.parameters)
        source_typ = eltype(A)
        if isghostty(source_typ) || Core.Compiler.isconstType(source_typ)
            continue
        end
        param_idx += 1
        isboxed = (i + seen_roots) in boxedArgs
        if inline_roots_type(source_typ) != 0
            seen_roots += 1
        end
        A <: Const || continue
        holds_memory(source_typ) || continue
        prm = params[param_idx]
        isempty(LLVM.uses(prm)) && continue
        if !param_layout_matches(dl, primalf, param_idx, source_typ, isboxed)
            nodes[i] = const_read_all(counter)
            continue
        end
        walk.budget = READ_PLAN_MAX_STEPS
        p = ReadPlanner(
            dl, walk, summaries, Set{Tuple{LLVM.Function, Int}}(),
            Set{Tuple{LLVM.Value, BuildReadNode, Int}}(), READ_PLAN_MAX_STEPS, 1,
        )
        root = BuildReadNode()
        read_plan_follow!(p, prm, root, 0, 0)
        if !root.all && !root.used && isempty(root.children) && root.elements === nothing &&
                !root.any_ptrint && isempty(root.ptrints)
            continue
        end
        nodes[i] = compile_read_node(root, counter)
    end
    return ConstReadPlan(nodes, TT)
end

