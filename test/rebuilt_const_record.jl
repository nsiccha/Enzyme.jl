using Enzyme, Test

# A function stores the fields of a Const record into a new record, with two of them
# swapped, and passes the new record to a call that is not inlined, beside the active
# vector. The record holds callables that refer to a mutable object. With Enzyme_jll
# 0.0.314 (Enzyme 0.13.222) static Reverse raised EnzymeRuntimeActivityError at a
# store of that object's reference into a stack slot. On Julia 1.10 this hit the
# reduced case and the inverse pair objective (the slot of the rebuilt record). On
# Julia 1.13 it hit the forward pair objective, which passes the record on unchanged
# (the root slot of the call's by-value argument). Enzyme_jll 0.0.313 differentiates
# both cases below, and so does Enzyme_jll 0.0.314 with this line's Julia code.

mutable struct RebuiltRecordHolder
    v::Vector{Float64}
    k::Vector{Int}
end
struct RebuiltRecordRead <: Function
    h::RebuiltRecordHolder
    i::Int
end
(r::RebuiltRecordRead)(x) = x[r.h.k[r.i]] * r.h.v[r.i]
struct RebuiltRecordPair{A}
    a::Float64
    b::Float64
    f::A
end
rebuilt_record_swap(p::RebuiltRecordPair) = RebuiltRecordPair(p.b, p.a, p.f)
@noinline rebuilt_record_apply(p::RebuiltRecordPair, xi, x) = (p.a * (p.f[1](x) + p.f[2](x)), xi * p.b)
rebuilt_record_objective(p, x) = ((u, v) = rebuilt_record_apply(rebuilt_record_swap(p), x[1], x); u + v)

# The pair objectives of a reparametrization of a correlated block: each callable reads
# the block's layout from one mutable state, and the inverse objective rebuilds the
# record with its target and source swapped.
struct CorrelatedBlock
    effects::Matrix{Int}
    cholesky_free::Vector{Int}
    log_scales::Vector{Int}
end
mutable struct CorrelatedBlockState{N}
    block::CorrelatedBlock
    terms::Vector{Int}
    groups::Vector{Int}
    lookup::Matrix{Int}
    sources::Vector{Float64}
end
struct CorrelatedBlockArg{KIND, N} <: Function
    state::CorrelatedBlockState{N}
    pair::Int
end
struct CenteringPoint
    c::Float64
end
struct CorrelatedReparam{A}
    target::CenteringPoint
    source::CenteringPoint
    args::A
end

correlated_tau(x, b, i) = exp(x[b.log_scales[i]])
correlated_cpc(x, b, p) = tanh(x[b.cholesky_free[p]])
function correlated_cholesky_entry(x, b, i, j)
    tau = correlated_tau(x, b, i)
    stick = one(eltype(x))
    offset = (i - 1) * (i - 2) ÷ 2
    for l in 1:(i - 1)
        z = correlated_cpc(x, b, offset + l)
        l == j && return tau * (stick * z)
        stick *= sqrt(one(eltype(x)) - z * z)
    end
    j == i || throw(BoundsError((i, j)))
    return tau * stick
end
function correlated_location(x, state::CorrelatedBlockState{N}, p) where {N}
    k, g = state.terms[p], state.groups[p]
    T = eltype(x)
    k == 1 && return zero(T)
    block = state.block
    innovations = ntuple(Returns(zero(T)), Val(N))
    m = zero(T)
    for i in 1:k
        m = zero(T)
        tau = correlated_tau(x, block, i)
        stick = one(T)
        offset = (i - 1) * (i - 2) ÷ 2
        for l in 1:(i - 1)
            z = correlated_cpc(x, block, offset + l)
            m += (tau * (stick * z)) * innovations[l]
            stick *= sqrt(one(T) - z * z)
        end
        if i < k
            c = state.sources[state.lookup[i, g]]
            s = tau * stick
            innovations = Base.setindex(innovations, (x[block.effects[i, g]] - c * m) / s^c, i)
        end
    end
    return m
end
(a::CorrelatedBlockArg{:location})(x) = correlated_location(x, a.state, a.pair)
function (a::CorrelatedBlockArg{:log_scale})(x)
    s = a.state
    k = s.terms[a.pair]
    return log(correlated_cholesky_entry(x, s.block, k, k))
end

@inline function correlated_reparam(target::CenteringPoint, source::CenteringPoint, x::Real, loc::Real, log_scale::Real)
    logjac = log_scale * (target.c - source.c)
    return logjac, target.c * loc + (x - source.c * loc) * exp(logjac)
end
@inline correlated_find(a, x, ::Tuple{}, ::Tuple{}) = a(x)
@inline correlated_find(a, x, ref::Tuple, frames::Tuple) =
    a === first(ref) ? first(frames) : correlated_find(a, x, Base.tail(ref), Base.tail(frames))
@inline correlated_collect(::Tuple{}, x, ref::Tuple, frames::Tuple) = ()
@inline function correlated_collect(args::Tuple, x, ref::Tuple, frames::Tuple)
    a = first(args)
    frame = correlated_find(a, x, ref, frames)
    return (frame, correlated_collect(Base.tail(args), x, (a, ref...), (frame, frames...))...)
end
correlated_rargs(r, xi, x) = (r.source, xi, correlated_collect(r.args, x, (), ())...)
correlated_reparam(r::CorrelatedReparam, xi, x) = correlated_reparam(r.target, correlated_rargs(r, xi, x)...)
correlated_inverse((; target, source, args)::CorrelatedReparam) = CorrelatedReparam(source, target, args)
function correlated_forward_objective(value, idx, seed, x)
    ljac, out = correlated_reparam(value, x[idx], x)
    return ljac + seed * out
end
function correlated_inverse_objective(value, idx, seed, x)
    ljac, out = correlated_reparam(correlated_inverse(value), x[idx], x)
    return ljac + seed * out
end

# Central differences of `objective(value, idx, seed, x)` in `x`.
function rebuilt_record_differences(objective, value, idx, seed, x; h = 1.0e-6)
    fd = zero(x)
    for i in eachindex(x)
        e = zero(x)
        e[i] = h
        fd[i] = (objective(value, idx, seed, x .+ e) - objective(value, idx, seed, x .- e)) / 2h
    end
    return fd
end

@testset "Const record rebuilt with swapped fields before a call" begin
    @testset "swapped scalars beside callables reading a mutable object" begin
        h = RebuiltRecordHolder([0.5, 1.5], [2, 3])
        p = RebuiltRecordPair(1.3, 0.4, (RebuiltRecordRead(h, 1), RebuiltRecordRead(h, 2)))
        x = [0.2, -0.7, 1.1, 0.3]
        dx = zero(x)
        autodiff(Reverse, rebuilt_record_objective, Active, Const(p), Duplicated(x, dx))
        @test dx ≈ [1.3, 0.2, 0.6, 0.0]
        @test h.v == [0.5, 1.5]
        @test h.k == [2, 3]
    end

    @testset "pair objectives of a correlated block" begin
        K, G = 4, 3
        ncpc = K * (K - 1) ÷ 2
        block = CorrelatedBlock(reshape(collect(1:(K * G)), K, G), collect(K * G + K .+ (1:ncpc)), collect(K * G .+ (1:K)))
        terms = [k for g in 1:G for k in 1:K]
        groups = [g for g in 1:G for k in 1:K]
        sources = [0.1 + 0.8 * p / (K * G) for p in 1:(K * G)]
        state = CorrelatedBlockState{K - 1}(block, terms, groups, reshape(collect(1:(K * G)), K, G), copy(sources))
        n = K * G + K + ncpc
        x = [0.3 * sin(1.7i) for i in 1:n]
        p = 4
        value = CorrelatedReparam(
            CenteringPoint(1.0), CenteringPoint(state.sources[p]),
            (CorrelatedBlockArg{:location, K - 1}(state, p), CorrelatedBlockArg{:log_scale, K - 1}(state, p)),
        )
        for objective in (correlated_forward_objective, correlated_inverse_objective)
            for mode in (Reverse, ReverseWithPrimal)
                dx = zero(x)
                autodiff(mode, objective, Active, Const(value), Const(p), Const(0.7), Duplicated(x, dx))
                fd = rebuilt_record_differences(objective, value, p, 0.7, x)
                @test isapprox(dx, fd; atol = 1.0e-7)
            end
        end
        @test state.sources == sources
    end
end
