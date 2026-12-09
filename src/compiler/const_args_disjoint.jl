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
# metadata, about 31,500 objects, about 0.9 ms a check, three times the gradient. So `autodiff`
# gives up on a check that reaches more than `DISJOINT_CHECK_MAX_VISITS` objects on one side, runs
# the ordinary derivative, and records that it will for every later call of that derivative too
# (`disjoint_derivative_applies`).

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
# hold), they do not, or one side reached more than `budget` objects.
const WALK_SHARED = 0x00
const WALK_DISJOINT = 0x01
const WALK_TOO_LARGE = 0x02

@noinline function walk_args_disjointness(f::Annotation, args::Tuple{Vararg{Annotation}}, budget::Int)::UInt8
    walks = disjoint_walks()
    others = reset!(walks.others, nothing, budget)
    walks.busy = true
    walk_others!(others, f)
    walk_others!(others, args)
    answer = walk_answer(others)
    if answer == WALK_DISJOINT && !isempty(others.ranges)
        sort_ranges!(others.ranges, walks.scratch)
        consts = reset!(walks.consts, others.ranges, budget)
        walk_consts!(consts, f)
        walk_consts!(consts, args)
        answer = walk_answer(consts)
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

# The memory reachable from some values: half-open byte ranges, one per array's data and per
# mutable object. With `against` set (the sorted ranges of the other side, see `sort_ranges!`)
# a range is not kept but checked, and an overlap sets `unknown`, which ends the walk. So does
# reaching more than `budget` objects, or nesting deeper than `DISJOINT_WALK_MAX_DEPTH`, which
# also sets `oversize`.
# `seen` holds the addresses of the objects reached that may lead back to themselves (mutable
# objects, arrays of references): a set by open addressing (0 marks a free slot; its length is a
# power of two), whose slots in use are listed in `used`, so that `reset!` clears only those.
mutable struct DisjointWalk
    ranges::Vector{Tuple{UInt, UInt}}
    against::Union{Nothing, Vector{Tuple{UInt, UInt}}}
    seen::Vector{UInt}
    used::Vector{Int}
    depth::Int
    visits::Int
    budget::Int
    unknown::Bool
    oversize::Bool
end
DisjointWalk() = DisjointWalk(Tuple{UInt, UInt}[], nothing, zeros(UInt, 64), Int[], 0, 0, typemax(Int), false, false)

function reset!(w::DisjointWalk, against::Union{Nothing, Vector{Tuple{UInt, UInt}}}, budget::Int)
    empty!(w.ranges)
    w.against = against
    seen = w.seen
    for i in w.used
        @inbounds seen[i] = UInt(0)
    end
    empty!(w.used)
    w.depth = 0
    w.visits = 0
    w.budget = budget
    w.unknown = false
    w.oversize = false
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

# The two walks of a check and the scratch space of its sort, kept per task and reused: a check
# allocates only when it reaches more memory than every earlier check of its task. `busy` is
# set during a check; a check that starts while it is set (in a finalizer that runs during one)
# takes new ones.
mutable struct DisjointWalks
    others::DisjointWalk
    consts::DisjointWalk
    scratch::Vector{Tuple{UInt, UInt}}
    busy::Bool
end
DisjointWalks() = DisjointWalks(DisjointWalk(), DisjointWalk(), Tuple{UInt, UInt}[], false)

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

function add_range!(w::DisjointWalk, start::UInt, stop::UInt)
    against = w.against
    if against === nothing
        push!(w.ranges, (start, stop))
    elseif overlaps(against, start, stop)
        w.unknown = true
    end
    return nothing
end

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

# `const_args_disjoint` for arguments that `plain_annotations` accepts.
@generated function plain_args_disjoint(f::Annotation, args::Tuple)
    values = (:f, (:(getfield(args, $i)) for i in eachindex(args.parameters))...)
    consts, others = plain_annotation_leaves(values, (f, args.parameters...))
    body = Expr(:block)
    # Inlined into `autodiff` unless the comparisons are many (see `const_args_disjoint`).
    length(consts) * length(others) <= PLAIN_DISJOINT_INLINE_PAIRS && push!(body.args, Expr(:meta, :inline))
    names = Symbol[]
    for leaf in others
        name = gensym(:other)
        push!(names, name)
        push!(body.args, :($name = $leaf))
    end
    for leaf in consts
        name = gensym(:const)
        push!(body.args, :($name = $leaf))
        for other in names
            push!(body.args, :(ranges_overlap($name, $other) && return false))
        end
    end
    push!(body.args, :(return true))
    return body
end

@inline walk!(w::DisjointWalk, x) = (w.unknown || walk_value!(w, x); nothing)

# Values that hold no memory a derivative writes.
walk_value!(w::DisjointWalk, ::Union{Symbol, String, Module, Type, Method, Core.MethodInstance, Core.MethodTable, Core.TypeName, Core.CodeInfo, Core.SimpleVector}) = nothing
walk_value!(w::DisjointWalk, x::Ptr) = (x == C_NULL || (w.unknown = true); nothing)
walk_value!(w::DisjointWalk, ::Task) = (w.unknown = true; nothing)

function walk_value!(w::DisjointWalk, x::T) where {T}
    if isprimitivetype(T)
        holds_refs(T) && (w.unknown = true)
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
            push!(body.args, :(walk!(w, getfield(x, $i))))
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
            walk!(w, x)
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

# Addresses of derivatives compiled with `ConstArgsDisjoint` whose calls need no check: `true` for
# one whose caching did not rely on it, which every call runs, and `false` for one whose check
# reached too much (`disjoint_derivative_applies`), which no later call runs.
# The table is replaced on each addition and never changed in place, so a call reads it without
# a lock. Enzyme's JIT never frees code, so an address names one derivative for the session.
# The field holds a `Dict`, not a `Set`: Julia 1.10.12 stores an immutable that holds a
# reference (`Set` wraps its `Dict`) inline in an `@atomic` field without the GC write barrier
# (fixed in 1.10.13), so the collector freed the table while this field still pointed at it.
mutable struct NoDisjointCheck
    @atomic ptrs::Dict{Ptr{Cvoid}, Bool}
    const lock::ReentrantLock
end
const NO_DISJOINT_CHECK = NoDisjointCheck(Dict{Ptr{Cvoid}, Bool}(), ReentrantLock())

function record_disjoint_answer!(ptr::Ptr{Cvoid}, runs::Bool)
    @lock NO_DISJOINT_CHECK.lock begin
        ptrs = copy(@atomic :acquire NO_DISJOINT_CHECK.ptrs)
        ptrs[ptr] = runs
        @atomic :release NO_DISJOINT_CHECK.ptrs = ptrs
    end
    return nothing
end

no_disjoint_check!(ptr::Ptr{Cvoid}) = record_disjoint_answer!(ptr, true)

"""
    needs_disjoint_check(ptr)

Whether a call of the derivative at `ptr`, compiled with `ConstArgsDisjoint`, is right only
when [`const_args_disjoint`](@ref) holds for its arguments, and no answer is recorded for it:
libEnzyme reported that its caching did not rely on it, or a check of one of its calls reached
too much. A derivative linked from a package image is checked.
"""
@inline needs_disjoint_check(ptr::Ptr{Cvoid}) = !haskey((@atomic :acquire NO_DISJOINT_CHECK.ptrs), ptr)

EnzymeRules.inactive(::typeof(needs_disjoint_check), args...) = true

"""
    disjoint_derivative_applies(ptr, f, args)

Whether `autodiff` may run the derivative at `ptr`, compiled with `ConstArgsDisjoint`, for this
call: when its caching did not rely on the premise, or [`const_args_disjoint`](@ref) holds for
`f` and `args`. A check that reaches more than `DISJOINT_CHECK_MAX_VISITS` objects on one side,
or nests deeper than `DISJOINT_WALK_MAX_DEPTH`, is given up: this call and every later one of
the derivative run the ordinary derivative, which is right for any arguments, without a check.
"""
@inline function disjoint_derivative_applies(ptr::Ptr{Cvoid}, f::Annotation, args::Tuple{Vararg{Annotation}})
    known = get((@atomic :acquire NO_DISJOINT_CHECK.ptrs), ptr, nothing)
    known === nothing || return known
    plain_annotations(f, args) && return plain_args_disjoint(f, args)
    return walked_derivative_applies(ptr, f, args)
end

@noinline function walked_derivative_applies(ptr::Ptr{Cvoid}, f::Annotation, args::Tuple{Vararg{Annotation}})
    answer = walk_args_disjointness(f, args, DISJOINT_CHECK_MAX_VISITS)
    answer == WALK_TOO_LARGE && record_disjoint_answer!(ptr, false)
    return answer == WALK_DISJOINT
end

EnzymeRules.inactive(::typeof(disjoint_derivative_applies), args...) = true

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
holds_pointer(ty::Union{LLVM.ArrayType, LLVM.VectorType})::Bool = holds_pointer(eltype(ty))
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
    nm = callee.name
    (nm == "llvm.enzyme.lifetime_start" || nm == "llvm.enzyme.lifetime_end") && return true
    (nm == "julia.write_barrier" || nm == "llvm.julia.gc_preserve_begin") && return true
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

# Whether every load that can read the slot field `ptr` points to is `only_read`: a constant
# offset into an `alloca`, or into an object the function allocates (Enzyme.jl moves a stack
# slot that holds references to the heap, `julia.gc_alloc_obj`), followed into the internal
# functions the slot is passed to.
function slot_only_read(@nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    base, field = constant_field_pointer(ptr)
    (isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS) || return false
    dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(base))))
    loads = LLVM.LoadInst[]
    slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), walk, dl) || return false
    for ld in loads
        only_read(ld, seen, walk) || return false
    end
    return true
end

# Collect into `loads` every load through `ptr`, which points `offset` bytes into a stack slot,
# that overlaps the pointer-sized field at `field`. False if the slot's memory can be read
# otherwise: its address stored, or passed where it cannot be followed.
function slot_loads!(
        loads::Vector{LLVM.LoadInst}, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int,
        visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk, dl::LLVM.DataLayout,
    )::Bool
    (ptr, offset) in visited && return true
    push!(visited, (ptr, offset))
    for u in ptr.uses
        (walk.budget -= 1) < 0 && return false
        user = u.user
        isa(user, LLVM.Instruction) || return false
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            slot_loads!(loads, user, field, offset, visited, walk, dl)
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            off !== nothing && slot_loads!(loads, user, field, offset + off, visited, walk, dl)
        elseif isa(user, LLVM.LoadInst)
            sz = Int(LLVM.storage_size(dl, user.value_type))
            offset < field + sizeof(Ptr{Cvoid}) && field < offset + sz && push!(loads, user)
            true
        elseif isa(user, LLVM.StoreInst)
            # A write into the slot is fine; its address stored anywhere is not.
            user.operands[1] != ptr
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.CallInst)
            slot_call_loads!(loads, user, ptr, field, offset, visited, walk, dl)
        else
            false
        end
        ok || return false
    end
    return true
end

function slot_call_loads!(
        loads::Vector{LLVM.LoadInst}, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), field::Int,
        offset::Int, visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk, dl::LLVM.DataLayout,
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
        return slot_transfer_skips_field(call.arguments, ptr, field, offset)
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
    (isempty(callee.blocks) || LLVM.isvararg(LLVM.function_type(callee))) && return false
    # The callee reads the slot through the parameter that receives it, `offset` bytes in.
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        slot_loads!(loads, params[i], field, offset, visited, walk, dl) || return false
    end
    return true
end

# Whether a memcpy or memmove with arguments `args` (destination, source, length) leaves the
# field at `field` unread, where `ptr` points `offset` bytes into the slot: a copy into the slot
# writes it, as a store does; a copy out of it must have a constant length and copy no byte of
# the field, so the pointer the field holds goes nowhere else.
function slot_transfer_skips_field(
        args::LLVM.CallArgumentSet, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int
    )::Bool
    dst, src, len = args[1], args[2], args[3]
    len == ptr && return false
    src == ptr || return dst == ptr
    dst == ptr && return false
    isa(len, LLVM.ConstantInt) || return false
    n = convert(Int, len)
    return !(offset < field + sizeof(Ptr{Cvoid}) && field < offset + n)
end

relied_beside_mixed_activity(mod::LLVM.Module) =
    haskey(LLVM.flags(mod), "enzyme_const_origin_relied") &&
    haskey(LLVM.flags(mod), "enzyme_mixed_activity")

# `job` without `ConstArgsDisjoint`: the ordinary derivative.
function without_const_args_disjoint(@nospecialize(job::CompilerJob))
    p = job.config.params
    params = EnzymeCompilerParams(
        p.params, p.TT, p.mode, p.width, p.rt, p.run_enzyme, p.abiwrap, p.modifiedBetween,
        p.returnPrimal, p.shadowInit, p.expectedTapeType, p.ABI, p.err_if_func_written,
        p.runtimeActivity, p.strongZero, p.atomicAdd, false,
    )
    return CompilerJob(job.source, CompilerConfig(job.config; params), job.world)
end
