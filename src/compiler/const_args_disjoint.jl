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
# compares small sets of planned array ranges directly, and short lists of objects that hold
# arrays (`follow_apart`). Otherwise it walks `Const` arguments along that plan, and gives up on
# costly walks (see `const_walk_answer` and `DISJOINT_CHECK_MAX_VISITS`) for the rest of that
# derivative's calls too. A derivative with no recorded plan (such as one linked from a package
# image) keeps the bounded full walk.

# What a call runs before its derivative has a module of its own for its optimization level. Julia
# takes the level from the module that defines a method, and `Compiler` is at a low one while a
# derivative is compiled, which another thread may be doing when Julia compiles this code
# (`lower_compiler_optlevel!`). Level 3 stands for the level of the process: a module can only
# lower that.
module DisjointCheck

Base.Experimental.@compiler_options optimize = 3

import ..Enzyme: Annotation, Const, EnzymeRules, FFIABI
import ..Compiler: isghostty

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

# What a derivative asks `overwrites_behind` or `overwrites_between`: the arguments of these that are not objects.
struct WalkQuestion
    plan::Ptr{Int}
    # Where `plan` is for what the function reads, this is for what it writes.
    written::Ptr{Int}
    writes::Bool
    known::Ptr{UInt}
    count::Int
end

# Scratch for a check of several pairs of objects. Each entry describes one range and
# the reader or writer whose walk reached it (see `first_object_overlap!`).
struct ObjectRanges
    entries::Vector{Tuple{UInt, UInt, Int}}
    scratch::Vector{Tuple{UInt, UInt, Int}}
    ends::Vector{UInt}
end
ObjectRanges() = ObjectRanges(Tuple{UInt, UInt, Int}[], Tuple{UInt, UInt, Int}[], UInt[])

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
    question::WalkQuestion
    objects::ObjectRanges
end
DisjointWalks() = DisjointWalks(
    DisjointWalk(), DisjointWalk(), Tuple{UInt, UInt}[], false, Dict{UInt, ConstReadNode}(),
    WalkQuestion(C_NULL, C_NULL, false, C_NULL, 0), ObjectRanges(),
)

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

# Whether a slot of type `T` can hold a number with a derivative or a numeric
# array (as when appending to a global list). For a record, look only at fields
# stored inline. The walk visits the targets of references separately.
function may_hold_float(@nospecialize(T))::Bool
    T === Union{} && return false
    isa(T, Union) && return may_hold_float(T.a) || may_hold_float(T.b)
    (isa(T, DataType) && isconcretetype(T)) || return true
    T <: Array && return may_hold_float(eltype(T))
    isprimitivetype(T) && return !(T <: Union{Integer, Char, Enum, Ptr})
    for S in fieldtypes(T)
        Base.allocatedinline(S) && may_hold_float(S) && return true
    end
    return false
end

# Two arrays can share bookkeeping, such as a stream, without sharing numbers.
# The proof for ConstArgsDisjoint still needs every byte of both arguments.
@generated stores_numbers(::Type{T}) where {T} = may_hold_float(T)

@inline function add_range!(w::DisjointWalk, ::Type{T}, start::UInt, stop::UInt) where {T}
    w.only_overlap && !stores_numbers(T) && return nothing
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
@inline add_planned_range!(w::DisjointWalk, ::Type{T}, start::UInt, stop::UInt, written::Bool) where {T} =
    w.only_written && !written ? nothing : add_range!(w, T, start, stop)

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
# not a number (such as a device pointer). `holds_refs` is the same, known when compiling.
function type_holds_refs(@nospecialize(T))::Bool
    T <: Ptr && return true
    if isprimitivetype(T)
        return !(T <: Union{Number, Char, Enum})
    end
    isbitstype(T) || return true
    for i in 1:fieldcount(T)
        type_holds_refs(fieldtype(T, i)) && return true
    end
    return false
end
@generated holds_refs(::Type{T}) where {T} = type_holds_refs(T)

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

# More comparisons than this are left to the walk.
const PLAIN_DISJOINT_MAX_PAIRS = 4096
# Up to this many comparisons, each has code of its own, inlined into the caller. More take a loop.
const PLAIN_DISJOINT_INLINE_PAIRS = 256
# Up to this many comparisons, they take less time than finding the recorded answer in
# `DISJOINT_CHECKS`, and run before it (see `disjoint_derivative_applies`).
const PLAIN_DISJOINT_FIRST_PAIRS = 8

# How many comparisons `plain_args_disjoint` makes for arguments of these types, or `nothing` if
# they reach other memory than arrays of plain values.
function plain_comparison_count(@nospecialize(f), @nospecialize(args))::Union{Nothing, Int}
    types = (f, args.parameters...)
    all(A -> plain_memory(eltype(A)), types) || return nothing
    values = (:f, (:(getfield(args, $i)) for i in eachindex(args.parameters))...)
    consts, others = plain_annotation_leaves(values, types)
    return length(consts) * length(others)
end

@generated function plain_annotations(f::Annotation, args::Tuple)
    pairs = plain_comparison_count(f, args)
    return pairs !== nothing && pairs <= PLAIN_DISJOINT_MAX_PAIRS
end

@generated function few_plain_annotations(f::Annotation, args::Tuple)
    pairs = plain_comparison_count(f, args)
    return pairs !== nothing && pairs <= PLAIN_DISJOINT_FIRST_PAIRS
end

@static if VERSION >= v"1.11"
    @inline function plain_range(m::Memory)
        d = UInt(pointer(m))
        # The size is never negative, so the conversion needs no check.
        return (d, d + sizeof(m) % UInt)
    end
    # The whole memory the array uses, not only the part its elements span.
    @inline plain_range(a::Array) = plain_range(a.ref.mem)
else
    @inline function plain_range(a::Array)
        d = UInt(pointer(a))
        # The size is never negative, so the conversion needs no check.
        return (d, d + (length(a) * Base.elsize(a)) % UInt)
    end
end

@inline ranges_overlap(a::Tuple{UInt, UInt}, b::Tuple{UInt, UInt}) =
    a[1] < a[2] && b[1] < b[2] && a[1] < b[2] && b[1] < a[2]

# The ranges of the arguments that are not `Const`, and the smallest range that holds all of them.
# A `Const` range outside that one needs no comparison with each of the others.
struct OtherRanges{N}
    span::Tuple{UInt, UInt}
    ranges::NTuple{N, Tuple{UInt, UInt}}
end
@inline function OtherRanges(ranges::Vararg{Tuple{UInt, UInt}, N}) where {N}
    start, stop = typemax(UInt), UInt(0)
    for range in ranges
        # An empty range overlaps nothing, wherever it is.
        holds = range[1] < range[2]
        start = ifelse(holds, min(start, range[1]), start)
        stop = ifelse(holds, max(stop, range[2]), stop)
    end
    return OtherRanges{N}((start, stop), ranges)
end

@inline function overlaps_any(range::Tuple{UInt, UInt}, others::OtherRanges{N}) where {N}
    ranges_overlap(range, others.span) || return false
    if N < 16
        for other in others.ranges
            ranges_overlap(range, other) && return true
        end
        return false
    end
    # Without a branch for each of them, LLVM compares several at once. For fewer, its code is slower
    # than the loop above.
    found = false
    for other in others.ranges
        found |= (other[1] < other[2]) & (range[1] < other[2]) & (other[1] < range[2])
    end
    return found
end

function compare_plain_ranges(consts, others, mask = nothing)
    body = Expr(:block)
    # Each pair has code of its own, inlined into `autodiff`, unless the pairs are many (see
    # `const_args_disjoint`). Then a loop compares them, and the code grows with the ranges only.
    paired = length(consts) * length(others) <= PLAIN_DISJOINT_INLINE_PAIRS
    names = Symbol[]
    if paired
        push!(body.args, Expr(:meta, :inline))
        for leaf in others
            name = gensym(:other)
            push!(names, name)
            push!(body.args, :($name = $leaf))
        end
    else
        push!(body.args, :(others = OtherRanges($(others...))))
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
        paired || push!(checks.args, :(overlaps_any($name, others) && return false))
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
const NoStorage = Union{
    Symbol, String, Module, Type, Method, Core.MethodInstance, Core.MethodTable, Core.TypeName, Core.CodeInfo, Core.SimpleVector,
}
walk_value!(w::DisjointWalk, ::NoStorage) = nothing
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
        add_range!(w, T, p, p + UInt(max(sizeof(T), 1)))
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
        add_range!(w, T, d, d + UInt(max(data_bytes(T, n, sizeof(m)), 1)))
        holds_refs(T) && walk_elements!(w, m)
        return nothing
    end
    # Memory of another kind, such as `AtomicMemory`. Its elements can carry a lock, so the size
    # of the element type is not the distance between them, and they are read atomically. The
    # walk does not read it: the answer is that the arguments may share storage, and the call
    # runs the ordinary derivative. Without this method it is a mutable struct to the walk,
    # whose size `sizeof` does not know ("Type GenericMemory does not have a definite size").
    walk_value!(w::DisjointWalk, ::Core.GenericMemory) = (w.unknown = true; nothing)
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
        add_range!(w, T, d, d + UInt(max(data_bytes(T, n, n * Base.elsize(a)), 1)))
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
    # What `inline_read_mask` returns, and the argument types it is for.
    const inline_signature::Union{Nothing, DataType}
    const read_mask::UInt64
    const follow_mask::UInt64
end
ConstReadPlan(nodes::Vector{Union{Nothing, ConstReadNode}}) = ConstReadPlan(nodes, nothing, 0, 0)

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
    # Finding the recorded answer hashes the address and keeps the table alive in a GC frame of
    # the caller. On a warm call that takes longer than a few comparisons, and longer than the
    # derivative of a small function. The checked derivative is right for any arguments that share
    # no memory, and only a walk, which plain arguments never take, records `false`, so an
    # overlap alone needs the answer.
    if few_plain_annotations(f, args)
        return plain_args_disjoint(f, args) || recorded_disjoint_answer(ptr)
    end
    plan = disjoint_check(ptr)
    plan isa Bool && return plan
    plain_annotations(f, args) && return plain_args_disjoint(f, args)
    # An overlap in the preliminary check might be in an unread field.
    inline_planned_disjoint(f, args, nothing) && return true
    if plan !== nothing && plan.inline_signature === Tuple{typeof(f), typeof(args)}
        apart = inline_planned_disjoint(f, args, plan.read_mask)
        (apart && plan.follow_mask != 0) || return apart
        # The walk decides if this does not: it knows more of what the derivative reads.
        followed_apart(f, args, plan.follow_mask) && return true
    end
    return walked_derivative_applies(ptr, f, args, plan)
end

# Whether the derivative at `ptr` is recorded as right for any arguments. Out of line, so that a
# caller that does not get here needs no GC frame for the table.
@noinline recorded_disjoint_answer(ptr::Ptr{Cvoid})::Bool = disjoint_check(ptr) === true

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

# The least number of visits (see `follow_apart`) it takes to reach all memory behind a value of
# type `T`, with each array counted as one, or `nothing` if the type does not tell which memory
# that is: behind an abstract field, a raw pointer or a `Task`, or past `INLINE_READ_MAX_FIELDS`
# parts that hold memory, more than `follow_apart` may visit. `seen` holds the counts of the
# types met before, 0 for those that lead back to themselves.
function known_visits(@nospecialize(T), budget = Ref(INLINE_READ_MAX_FIELDS), seen = IdDict{Any, Int}())::Union{Nothing, Int}
    T <: NoStorage && return 0
    isconcretetype(T) || return nothing
    isbitstype(T) && return holds_refs(T) ? nothing : 0
    (budget[] -= 1) < 0 && return nothing
    haskey(seen, T) && return seen[T]
    if plain_array_type(T)
        seen[T] = 1
        return known_visits(eltype(T), budget, seen) === nothing ? nothing : 1
    end
    ismutabletype(T) && !inline_read_record(T) && return nothing
    seen[T] = 0
    visits = takes_visit(T) ? 1 : 0
    for i in 1:fieldcount(T)
        more = known_visits(fieldtype(T, i), budget, seen)
        more === nothing && return nothing
        visits += more
    end
    seen[T] = visits
    return visits
end

# An object of its own. The parts of a value that is stored inline are all known from its type.
takes_visit(@nospecialize(T)) = ismutabletype(T) || !Base.allocatedinline(T)

# A byte range the inline check compares, and the byte offset in its argument at which the plan
# finds the pointer to it. `holder` is the type of an object of a `Const` argument, a mutable
# object or an array of references, whose range covers only its own bytes, not the memory it leads
# to, and `nothing` for a range that covers all memory behind the pointer. `follow` compares that
# memory too (see `follow_apart`), or is `nothing` where the type of the holder does not tell what
# it leads to.
struct InlineReadLeaf
    offset::Int
    range::Expr
    holder::Union{Nothing, DataType}
    follow::Union{Nothing, Expr}
end
InlineReadLeaf(offset::Int, range::Expr) = InlineReadLeaf(offset, range, nothing, nothing)

follow_leaf(ex, @nospecialize(T)) = known_visits(T) === nothing ? nothing : :(follow_apart($ex, others, left))

# Which holders of a `Const` argument to list beside the ranges that cover all memory behind them:
# none, the mutable objects, or also the arrays of references whose type tells what they lead to
# and, for a read at an offset that is not listed, the argument as a whole.
const LIST_NO_HOLDERS = 0
const LIST_RECORDS = 1
const LIST_ALL_HOLDERS = 2

# For an inline immutable, the planner's offsets are relative to the enclosing object. Record
# plain arrays and mutable objects at those offsets. With `planned` (a `Const` argument compared
# under a read plan), anything else is safe to omit, because the plan is refused if it reads
# there (`inline_read_mask`), and `holders` says which objects that lead to other memory to list.
# Without `planned` the argument must be covered in full: a mutable object counts
# with its own bytes and what its fields hold now, since a scratch slot can be rebound between
# calls, and the offsets are not used.
function inline_read_leaves!(leaves, ex, @nospecialize(T), offset, budget, planned, holders)
    (budget[] -= 1) < 0 && return planned
    if plain_array_type(T) && plain_memory(T)
        push!(leaves, InlineReadLeaf(offset, :(plain_range($ex))))
    elseif planned && inline_read_record(T)
        if !fields_hold_memory(T)
            push!(leaves, InlineReadLeaf(offset, :(object_range($ex))))
        elseif holders >= LIST_RECORDS
            push!(leaves, InlineReadLeaf(offset, :(object_range($ex)), T, follow_leaf(ex, T)))
        end
    elseif planned && plain_array_type(T)
        follow = holders >= LIST_ALL_HOLDERS ? follow_leaf(ex, T) : nothing
        follow === nothing || push!(leaves, InlineReadLeaf(offset, :(plain_range($ex)), T, follow))
    elseif isbitstype(T) && !holds_refs(T)
        return true
    elseif inline_struct_field(T) || inline_read_record(T)
        ismutabletype(T) && push!(leaves, InlineReadLeaf(offset, :(object_range($ex))))
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            (isghostty(FT) || Core.Compiler.isconstType(FT)) && continue
            start = length(leaves) + 1
            inline_read_leaves!(
                leaves, :(getfield($ex, $i)), FT, offset + Int(fieldoffset(T, i)), budget, planned, holders,
            ) || return false
            for j in start:length(leaves)
                leaf = leaves[j]
                range = :(isdefined($ex, $i) ? $(leaf.range) : (UInt(0), UInt(0)))
                follow = leaf.follow === nothing ? nothing : :(isdefined($ex, $i) ? $(leaf.follow) : left)
                leaves[j] = InlineReadLeaf(leaf.offset, range, leaf.holder, follow)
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
function inline_read_layout(types::Core.SimpleVector, all_fields, holders)
    consts = InlineReadLeaf[]
    others = InlineReadLeaf[]
    spans = UnitRange{Int}[]
    budget = Ref(INLINE_READ_MAX_FIELDS)
    for (i, A) in enumerate(types)
        ex = i == 1 ? :(f.val) : :(getfield(args, $(i - 1)).val)
        T = eltype(A)
        leaves = A <: Const ? consts : others
        start = length(leaves) + 1
        planned = !all_fields && A <: Const
        visits = planned ? Ref(INLINE_READ_MAX_PLANNED_FIELDS) : budget
        inline_read_leaves!(leaves, ex, T, 0, visits, planned, holders) || return nothing
        if planned && holders >= LIST_ALL_HOLDERS && inline_struct_field(T) && holds_memory(T)
            # No bytes of its own can be written: the argument is a value.
            follow = follow_leaf(ex, T)
            follow === nothing ||
                push!(leaves, InlineReadLeaf(READ_PLAN_UNKNOWN_OFFSET, :((UInt(0), UInt(0))), T, follow))
        end
        push!(spans, start:length(leaves))
    end
    if all_fields
        # The preliminary check duplicates comparisons in the overlap case.
        length(consts) * length(others) <= 8 || return nothing
    else
        # The others are at most `INLINE_READ_MAX_FIELDS`, so a call compares at most 64 times 64 pairs.
        if length(consts) > INLINE_READ_MAX_RANGES
            holders == LIST_NO_HOLDERS || return nothing
            resize!(consts, INLINE_READ_MAX_RANGES)
        end
    end
    return (; consts, others, spans)
end

# Objects of a `Const` argument that the plan may not read at all must not take the
# place of its arrays: leave them out past the limit, and walk if the plan does read one.
function inline_read_layout(types::Core.SimpleVector, all_fields)
    for holders in (LIST_ALL_HOLDERS, LIST_RECORDS)
        layout = inline_read_layout(types, all_fields, holders)
        (layout === nothing && !all_fields) || return layout
    end
    return inline_read_layout(types, all_fields, LIST_NO_HOLDERS)
end

# If even the non-Const arguments exceed the walk budget, a derivative that relies on
# disjointness cannot run. Find that out before compiling it. Never count the Const arguments
# here: the plan built during compilation can omit arbitrarily much of their memory.
mutable struct DisjointTrial
    @atomic answer::Union{Nothing, Bool}
end

# This runs once for the argument types of a call. The walk above is compiled for each type it
# reaches: seconds for the caches of a non-allocating kernel, for a walk of microseconds. So one
# function, compiled with Enzyme, reads the types of the values as it goes. It visits what
# `walk!` visits, in the same order, and looks at no address: with nothing to compare against,
# only the number of visits matters. Elements are read by functions of the runtime, as
# `getindex` would be compiled for each type.
@static if VERSION >= v"1.11"
    const new_memoryref = isdefined(Core, :memoryrefnew) ? Core.memoryrefnew : Core.memoryref
    const ElementMemory = Memory
    element_type(@nospecialize(x)) = typeof(x).parameters[2]
    element_count(@nospecialize(x)) = getfield(x, :length)::Int
    element_ref(@nospecialize(x), i::Int) = new_memoryref(new_memoryref(x), i, false)
    has_element(@nospecialize(x), i::Int) = Core.memoryref_isassigned(element_ref(x, i), :not_atomic, false)::Bool
    get_element(@nospecialize(x), i::Int) = Core.memoryrefget(element_ref(x, i), :not_atomic, false)
    # Memory that `walk_value!` does not read, such as `AtomicMemory`.
    other_memory(@nospecialize(x)) = x isa Core.GenericMemory
else
    const ElementMemory = Array
    element_type(@nospecialize(x)) = typeof(x).parameters[1]
    element_count(@nospecialize(x)) = Base.arraylen(x)
    has_element(@nospecialize(x), i::Int) = ccall(:jl_array_isassigned, Cint, (Any, Csize_t), x, i - 1) != 0
    get_element(@nospecialize(x), i::Int) = ccall(:jl_arrayref, Any, (Any, Csize_t), x, i - 1)
    other_memory(@nospecialize(x)) = false
end

function count_visits!(w::DisjointWalk, @nospecialize(x))::Nothing
    w.unknown && return nothing
    x isa NoStorage && return nothing
    T = typeof(x)
    if x isa Ptr
        ccall(:jl_unbox_voidpointer, Ptr{Cvoid}, (Any,), x) == C_NULL || (w.unknown = true)
    elseif x isa Task
        w.unknown = true
    elseif isprimitivetype(T)
        type_holds_refs(T) && (w.unknown = true)
    elseif x isa ElementMemory
        refs = type_holds_refs(element_type(x))
        refs && seen!(w, x) && return nothing
        visit!(w) && refs && count_parts!(w, x)
    elseif other_memory(x)
        w.unknown = true
    elseif x isa Array
        type_holds_refs(T.parameters[1]) && seen!(w, x) && return nothing
        count_visits!(w, getfield(getfield(x, :ref), :mem))
    elseif type_holds_refs(T) || ismutabletype(T)
        ismutabletype(T) && seen!(w, x) && return nothing
        visit!(w) && count_parts!(w, x)
    end
    return nothing
end

# The elements of an array or the fields of another value.
function count_parts!(w::DisjointWalk, @nospecialize(x))::Nothing
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
        w.oversize = true
    elseif x isa ElementMemory
        for i in 1:element_count(x)
            has_element(x, i) && count_visits!(w, get_element(x, i))
            w.unknown && break
        end
    else
        for i in 1:Core.nfields(x)
            FT = fieldtype(typeof(x), i)
            (type_holds_refs(FT) || ismutabletype(FT) || !isconcretetype(FT)) || continue
            isdefined(x, i) && count_visits!(w, getfield(x, i))
        end
    end
    w.depth -= 1
    return nothing
end

function others_within_budget(@nospecialize(f), @nospecialize(args))::Bool
    walks = disjoint_walks()
    w = reset!(walks.others, nothing, DISJOINT_CHECK_MAX_VISITS)
    walks.busy = true
    f isa Const || count_visits!(w, getfield(f, :val))
    for i in 1:Core.nfields(args)
        a = getfield(args, i)
        a isa Const || count_visits!(w, getfield(a, :val))
    end
    walks.busy = false
    return walk_answer(w) != WALK_TOO_LARGE
end

Base.@nospecializeinfer @noinline function first_disjoint_trial!(trial::DisjointTrial, @nospecialize(f), @nospecialize(args))
    answer = others_within_budget(f, args)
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
    inline_read_layout(Core.svec(others...), true) === nothing || return true
    trial = DisjointTrial(nothing)
    return quote
        $(Expr(:meta, :inline))
        plain_annotations(f, args) && return true
        answer = @atomic :acquire $trial.answer
        return answer === nothing ? first_disjoint_trial!($trial, f, args) : answer
    end
end

EnzymeRules.inactive(::typeof(try_disjoint_derivative), args...) = true

# Whether a plan reads no pointer through this one.
reads_no_pointer(node::ConstReadNode) =
    !node.all && node.elements === nothing && isempty(node.children) && !node.any_ptrint && isempty(node.ptrints)

# Whether a plan reads no pointer from the elements of an array of references: only pointers to
# its data, as `walk_planned!` for arrays tells them apart.
@static if VERSION >= v"1.11"
    function reads_own_data(@nospecialize(T), node::ConstReadNode)
        (node.all || node.elements !== nothing || node.any_ptrint) && return false
        for (k, child) in node.children
            # The first field of a `MemoryRef` is that pointer, the second the `Memory`.
            memory = T <: Array ? k == READ_PLAN_PTR_SIZE : false
            data = T <: Array ? k == 0 : k == READ_PLAN_PTR_SIZE
            (data && reads_no_pointer(child)) || (memory && reads_own_data(Memory, child)) || return false
        end
        return !(T <: Array && 0 in node.ptrints)
    end
else
    reads_own_data(@nospecialize(T), node::ConstReadNode) =
        !node.all && node.elements === nothing && !node.has_non_zero_child &&
        (isempty(node.children) || reads_no_pointer(only(node.children).second))
end

# Whether the range of `leaf` covers all that a plan reads through the pointer to it. For a
# holder it does when the plan loads no pointer from it, where `walk_planned!` adds
# the holder's own bytes and follows nothing.
function inline_read_covers(leaf::InlineReadLeaf, node::ConstReadNode)
    holder = leaf.holder
    holder === nothing && return true
    plain_array_type(holder) && return reads_own_data(holder, node)
    (node.all || node.elements !== nothing || !isempty(node.children)) && return false
    return !(has_bits_refs(holder) && (node.any_ptrint || !isempty(node.ptrints)))
end

# The bits of leaf `j` in the two masks of `inline_read_mask`, or `nothing` if it does not answer
# for what the plan reads through it. All memory behind a leaf that is followed counts, so it
# answers for any plan.
function inline_leaf_bits(leaves, j::Int, node::ConstReadNode)
    bit = UInt64(1) << (j - 1)
    inline_read_covers(leaves[j], node) && return (bit, UInt64(0))
    return leaves[j].follow === nothing ? nothing : (bit, bit)
end

function inline_read_leaf_at(leaves, span, offset::Int)
    for j in span
        j <= length(leaves) || break
        leaves[j].offset == offset && return j
    end
    return nothing
end

# The same for all that a plan reads of one argument of type `T`.
function inline_argument_bits(@nospecialize(T), node::ConstReadNode, leaves, span)
    if !inline_struct_field(T)
        j = inline_read_leaf_at(leaves, span, 0)
        return j === nothing ? nothing : inline_leaf_bits(leaves, j, node)
    end
    j = inline_read_leaf_at(leaves, span, READ_PLAN_UNKNOWN_OFFSET)
    whole = j === nothing ? nothing : (UInt64(0), UInt64(1) << (j - 1))
    (node.all || node.elements !== nothing || has_bits_refs(T)) && return whole
    read = follow = UInt64(0)
    for (k, child) in node.children
        j = inline_read_leaf_at(leaves, span, k)
        j === nothing && return whole
        bits = inline_leaf_bits(leaves, j, child)
        bits === nothing && return whole
        read |= bits[1]
        follow |= bits[2]
    end
    return (read, follow)
end

# The `Const` ranges of `layout` that a plan reads, one bit each, and those of them to follow, or
# `nothing` if the plan reads something neither covers: through a raw pointer or an abstract
# field, or through a field past the limits above.
function inline_read_mask(types::Core.SimpleVector, nodes, layout)
    read = follow = UInt64(0)
    for (i, A) in enumerate(types)
        A <: Const || continue
        node = nodes[i]
        node === nothing && continue
        bits = inline_argument_bits(eltype(A), node, layout.consts, layout.spans[i])
        bits === nothing && return nothing
        read |= bits[1]
        follow |= bits[2]
    end
    return (read, follow)
end

@generated function inline_planned_disjoint(f::Annotation, args::Tuple, mask::Union{Nothing, UInt64})
    all_fields = mask === Nothing
    layout = inline_read_layout(Core.svec(f, args.parameters...), all_fields)
    layout === nothing && return false
    return compare_plain_ranges(
        Any[leaf.range for leaf in layout.consts],
        Any[leaf.range for leaf in layout.others],
        all_fields ? nothing : :mask,
    )
end

# Compares all memory behind `x`, whose type `known_visits` accepts, with the ranges `others`. An
# array and an object of its own take a visit each. Returns how many of `left` visits remain, or
# -1 if there is an overlap or `left` do not suffice. It keeps no record of what it visited, so
# it needs none of the walk's state, and a cycle uses up the visits.
@generated function follow_apart(x::T, others::OtherRanges, left::Int)::Int where {T}
    T <: NoStorage && return :(left)
    body = Expr(:block)
    takes_visit(T) && push!(body.args, :((left -= 1) < 0 && return -1))
    ismutabletype(T) && push!(body.args, :(overlaps_any(object_range(x), others) && return -1))
    for i in 1:fieldcount(T)
        known_visits(fieldtype(T, i)) === 0 && continue
        push!(body.args, :(isdefined(x, $i) && (left = follow_apart(getfield(x, $i), others, left))))
        push!(body.args, :(left < 0 && return -1))
    end
    push!(body.args, :(return left))
    return body
end

@generated element_visits(::Type{T}) where {T} = something(known_visits(T), typemax(Int))

function follow_apart(a::ElementMemory{T}, others::OtherRanges, left::Int, n::Int = length(a))::Int where {T}
    (left -= 1) < 0 && return -1
    overlaps_any(plain_range(a), others) && return -1
    visits = element_visits(T)
    visits == 0 && return left
    # Do not start on a list that is too long. It may have more slots than elements.
    (length(a) <= DISJOINT_CHECK_SHORT_WALK && n * visits <= left) || return -1
    for i in eachindex(a)
        isassigned(a, i) || continue
        left = follow_apart(@inbounds(a[i]), others, left)
        left < 0 && return -1
    end
    return left
end
@static if VERSION >= v"1.11"
    # The walk also takes the whole memory of the array.
    follow_apart(a::Array, others::OtherRanges, left::Int)::Int =
        follow_apart(a.ref.mem, others, left, length(a))
end

# Whether all memory behind the `Const` objects that `mask` selects is known to be apart from what
# the other arguments hold now. It may take as many visits as a walk that no answer is held
# against (`const_walk_answer`). `false` leaves the question to the walk.
@generated function followed_apart(f::Annotation, args::Tuple, mask::UInt64)
    layout = inline_read_layout(Core.svec(f, args.parameters...), false)
    layout === nothing && return false
    isempty(layout.others) && return true
    body = quote
        $(Expr(:meta, :noinline))
        others = OtherRanges($((leaf.range for leaf in layout.others)...))
        left = DISJOINT_CHECK_SHORT_WALK
    end
    for (j, leaf) in enumerate(layout.consts)
        leaf.follow === nothing && continue
        push!(body.args, :((mask & $(UInt64(1) << (j - 1))) != 0 && (left = $(leaf.follow))))
        push!(body.args, :(left < 0 && return false))
    end
    push!(body.args, :(return true))
    return body
end

function ConstReadPlan(nodes::Vector{Union{Nothing, ConstReadNode}}, @nospecialize(TT::Type))
    params = TT.parameters::Core.SimpleVector
    layout = inline_read_layout(params, false)
    layout === nothing && return ConstReadPlan(nodes)
    masks = inline_read_mask(params, nodes, layout)
    masks === nothing && return ConstReadPlan(nodes)
    signature = Tuple{params[1], Tuple{params[2:end]...}}
    return ConstReadPlan(nodes, signature, masks...)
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

@inline walk_planned!(w::DisjointWalk, ::NoStorage, ::ConstReadNode) = nothing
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
        add_planned_range!(w, E, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), is_written(nd))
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
        add_planned_range!(w, E, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), written)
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
            add_planned_range!(w, E, d, d + UInt(max(data_bytes(E, n, sizeof(m)), 1)), is_written(child))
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
        add_planned_range!(w, E, d, d + UInt(max(data_bytes(E, n, n * Base.elsize(a)), 1)), is_written(n0))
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
        add_planned_range!(w, T, p, p + UInt(max(sizeof(T), 1)), is_written(node))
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
# `follow_apart` takes only types for which `known_visits` has reached the end of the types behind them.
for m in methods(follow_apart)
    m.recursion_relation = Returns(true)
end

end # module DisjointCheck
