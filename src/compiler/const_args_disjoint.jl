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
function const_args_disjoint(f::Annotation, args::Vararg{Annotation, N}) where {N}
    others = DisjointWalk()
    walk_others!(others, f)
    walk_others!(others, args)
    others.unknown && return false
    isempty(others.ranges) && return true
    sort_ranges!(others.ranges)
    consts = DisjointWalk(others.ranges)
    walk_consts!(consts, f)
    walk_consts!(consts, args)
    return !consts.unknown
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
mutable struct DisjointWalk
    ranges::Vector{Tuple{UInt, UInt}}
    against::Union{Nothing, Vector{Tuple{UInt, UInt}}}
    seen::IdDict{Any, Nothing}
    depth::Int
    unknown::Bool
end
DisjointWalk(against = nothing) = DisjointWalk(Tuple{UInt, UInt}[], against, IdDict{Any, Nothing}(), 0, false)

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
function sort_ranges!(ranges::Vector{Tuple{UInt, UInt}})
    sort!(ranges; by = first)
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
        haskey(w.seen, x) && return nothing
        w.seen[x] = nothing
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
            haskey(w.seen, m) && return nothing
            w.seen[m] = nothing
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
            haskey(w.seen, a) && return nothing
            w.seen[a] = nothing
        end
        walk!(w, a.ref.mem)
        return nothing
    end
else
    function walk_value!(w::DisjointWalk, a::Array{T}) where {T}
        if holds_refs(T)
            haskey(w.seen, a) && return nothing
            w.seen[a] = nothing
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
`ConstArgsDisjoint`: under static activity and the FFI ABI, when some `Const` annotation and
some other annotation have values that may hold memory. Otherwise no write of differentiable
data can reach memory of constant origin through another argument, or libEnzyme would not use
the flag, and the ordinary derivative needs no check.
"""
@generated function const_args_disjoint_candidate(::Type{FA}, ::Type{TT}, ::Val{RuntimeActivity}, ::Type{ABI}) where {FA, TT, RuntimeActivity, ABI}
    (RuntimeActivity || !(ABI <: FFIABI)) && return false
    consts = false
    others = false
    for A in (FA, TT.parameters...)
        holds_memory(eltype(A)) || continue
        if A <: Const
            consts = true
        else
            others = true
        end
    end
    return consts && others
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
