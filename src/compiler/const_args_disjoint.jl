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

@noinline function walk_args_disjoint(f::Annotation, args::Tuple{Vararg{Annotation}})
    walks = disjoint_walks()
    others = reset!(walks.others, nothing)
    walks.busy = true
    walk_others!(others, f)
    walk_others!(others, args)
    disjoint = !others.unknown
    if disjoint && !isempty(others.ranges)
        sort_ranges!(others.ranges, walks.scratch)
        consts = reset!(walks.consts, others.ranges)
        walk_consts!(consts, f)
        walk_consts!(consts, args)
        disjoint = !consts.unknown
    end
    walks.busy = false
    return disjoint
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

# The memory reachable from some values: half-open byte ranges, one per array's data and per
# mutable object. With `against` set (the sorted ranges of the other side, see `sort_ranges!`)
# a range is not kept but checked, and an overlap sets `unknown`, which ends the walk.
# `seen` holds the addresses of the objects reached that may lead back to themselves (mutable
# objects, arrays of references): a set by open addressing (0 marks a free slot; its length is a
# power of two), whose slots in use are listed in `used`, so that `reset!` clears only those.
mutable struct DisjointWalk
    ranges::Vector{Tuple{UInt, UInt}}
    against::Union{Nothing, Vector{Tuple{UInt, UInt}}}
    seen::Vector{UInt}
    used::Vector{Int}
    depth::Int
    unknown::Bool
end
DisjointWalk() = DisjointWalk(Tuple{UInt, UInt}[], nothing, zeros(UInt, 64), Int[], 0, false)

function reset!(w::DisjointWalk, against::Union{Nothing, Vector{Tuple{UInt, UInt}}})
    empty!(w.ranges)
    w.against = against
    seen = w.seen
    for i in w.used
        @inbounds seen[i] = UInt(0)
    end
    empty!(w.used)
    w.depth = 0
    w.unknown = false
    return w
end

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
    w.depth += 1
    if w.depth > DISJOINT_WALK_MAX_DEPTH
        w.unknown = true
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

# Addresses of derivatives compiled with `ConstArgsDisjoint` whose caching did not rely on it.
# The table is replaced on each addition and never changed in place, so a call reads it without
# a lock. Enzyme's JIT never frees code, so an address names one derivative for the session.
# The field holds a `Dict`, not a `Set`: Julia 1.10.12 stores an immutable that holds a
# reference (`Set` wraps its `Dict`) inline in an `@atomic` field without the GC write barrier
# (fixed in 1.10.13), so the collector freed the table while this field still pointed at it.
mutable struct NoDisjointCheck
    @atomic ptrs::Dict{Ptr{Cvoid}, Nothing}
    const lock::ReentrantLock
end
const NO_DISJOINT_CHECK = NoDisjointCheck(Dict{Ptr{Cvoid}, Nothing}(), ReentrantLock())

function no_disjoint_check!(ptr::Ptr{Cvoid})
    @lock NO_DISJOINT_CHECK.lock begin
        ptrs = copy(@atomic :acquire NO_DISJOINT_CHECK.ptrs)
        ptrs[ptr] = nothing
        @atomic :release NO_DISJOINT_CHECK.ptrs = ptrs
    end
    return nothing
end

"""
    needs_disjoint_check(ptr)

Whether a call of the derivative at `ptr`, compiled with `ConstArgsDisjoint`, is right only
when [`const_args_disjoint`](@ref) holds for its arguments: unless libEnzyme reported that its
caching did not rely on it. A derivative linked from a package image is checked.
"""
@inline needs_disjoint_check(ptr::Ptr{Cvoid}) = !haskey((@atomic :acquire NO_DISJOINT_CHECK.ptrs), ptr)

EnzymeRules.inactive(::typeof(needs_disjoint_check), args...) = true

# The premise above, that a differentiable pointer cannot reach memory of constant origin, holds
# only where activity analysis decides alone. A mixed-activity site that the handler in
# `julia_error` resolves instead of raising, such as `flag ? h.b : z` merging a vector a `Const`
# argument holds with a `Duplicated` one (`constant_argument_data`), is an active value that may
# be the inactive operand at run time: active data written through it lands in the `Const`
# argument's memory, behind any read libEnzyme took the write not to overwrite. The check before
# the call cannot see that, since the arguments are disjoint. So the handler marks the module
# (`record_mixed_activity!`), and `_thunk` compiles the ordinary derivative in place of one
# whose caching relied on the premise in a marked module (`relied_beside_mixed_activity`).
function record_mixed_activity!(B::LLVM.IRBuilder)
    mod = LLVM.parent(LLVM.parent(LLVM.insert_block(B)))
    flags = LLVM.flags(mod)
    haskey(flags, "enzyme_const_args_disjoint") || return nothing
    haskey(flags, "enzyme_mixed_activity") && return nothing
    flags["enzyme_mixed_activity", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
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
