using Enzyme, Test

# A lazy array over a broadcast, whose `getindex` computes one entry of the broadcast,
# nested inside another such array. Inferring the outer `getindex` reaches the inner one: a
# call of the same method with a nested argument type. On Julia 1.10, Enzyme's inference
# limits that recursion and leaves the inner calls without code, so the primal reaches them
# through `jl_invoke`, with each argument boxed for the call.
struct NestedBroadcastWrapper{T, N, B} <: AbstractArray{T, N}
    broadcast::B
end
NestedBroadcastWrapper{T}(bc) where {T} = NestedBroadcastWrapper{T, ndims(bc), typeof(bc)}(bc)
Base.axes(a::NestedBroadcastWrapper) = axes(a.broadcast)
Base.size(a::NestedBroadcastWrapper) = map(length, axes(a))
@inline function Base.getindex(a::NestedBroadcastWrapper{T, N}, I::Vararg{Int, M}) where {T, N, M}
    @boundscheck checkbounds(a, I...)
    return convert(T, nested_wrapper_entry(a.broadcast, CartesianIndex(I)))
end
@inline Base.getindex(a::NestedBroadcastWrapper, I::CartesianIndex) = getindex(a, Tuple(I)...)
@inline nested_wrapper_entry(bc, index) = bc[index]

function nested_wrapper_sum(p, z)
    BC = Base.Broadcast
    a, b = p[1], p[2]
    inner = NestedBroadcastWrapper{Float64}(BC.instantiate(BC.broadcasted(exp, BC.broadcasted(+, a, BC.broadcasted(*, b, z)))))
    outer = NestedBroadcastWrapper{Float64}(BC.instantiate(BC.broadcasted(*, 2, inner)))
    s = 0.0
    @inbounds for i in eachindex(z)
        s += outer[i]
    end
    return s
end

# The same with the data held by the differentiated callable.
struct NestedWrapperKernel{V}
    z::V
end
(k::NestedWrapperKernel)(p) = nested_wrapper_sum(p, k.z)

const NESTED_WRAPPER_DATA = [0.3, -1.2, 0.7, 2.0, -0.4]

function nested_wrapper_gradient(p, z)
    e = exp.(p[1] .+ p[2] .* z)
    return [sum(2 .* e), sum(2 .* z .* e)]
end

@testset "Nested lazy broadcast wrappers over Const data" begin
    # Enzyme 0.13.221 raised EnzymeRuntimeActivityError here on Julia 1.10: the Const
    # vector is stored into the box of a call made through jl_invoke.
    @testset "Const argument" begin
        z = copy(NESTED_WRAPPER_DATA)
        p = [0.1, 0.2]
        dp = zero(p)
        autodiff(Reverse, nested_wrapper_sum, Active, Duplicated(p, dp), Const(z))
        @test dp ≈ nested_wrapper_gradient(p, z)
        @test z == NESTED_WRAPPER_DATA
    end

    # Enzyme 0.13.221 raised EnzymeMutabilityException here, on Julia 1.10 and 1.13: the
    # readonly check took the store of the callable into the by-value copy made for such a
    # call for a write to the callable.
    @testset "data held by the callable" begin
        z = copy(NESTED_WRAPPER_DATA)
        p = [0.1, 0.2]
        dp = zero(p)
        autodiff(Reverse, NestedWrapperKernel(z), Active, Duplicated(p, dp))
        @test dp ≈ nested_wrapper_gradient(p, z)
        @test z == NESTED_WRAPPER_DATA
    end
end
