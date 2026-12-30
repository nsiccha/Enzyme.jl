using Enzyme, LinearAlgebra, StaticArrays, Test
using Base.Broadcast: Broadcasted, DefaultArrayStyle, broadcasted, instantiate, materialize

# Enzyme computes a dotted expression such as `f.(u)` with a loop of its own. A package can give `f.` another meaning with a
# method for one of the functions that Julia calls for it, for example to hand the arrays to a library. Here each such method
# returns something else than the loop, so both the value and the derivative tell which one ran.

const OneArray{Style, F} = Broadcasted{Style, <:Any, F, Tuple{Vector{Float64}}}
const Dotted{F} = OneArray{DefaultArrayStyle{1}, F}

plain(x::Float64) = x * x
filled(x::Float64) = x * x
tripled(x::Float64) = x * x
flattened(x::Float64) = x * x
copied(x::Float64) = x * x
stored(x::Float64) = x * x
sized(x::Float64) = x * x
prepared(x::Float64) = x * x
materialized(x::Float64) = x * x
inner(x::Float64) = x * x
added_copyto(x::Float64) = x * x
added_flat_copyto(x::Float64) = x * x
added_copy(x::Float64) = x * x
ruled(x::Float64) = x * x

function triple!(d, x)
    for i in eachindex(d, x)
        d[i] = 3x[i]
    end
    return d
end

Base.copyto!(d::Vector{Float64}, ::Dotted{typeof(filled)}) = fill!(d, 77.0)
Base.copyto!(d::Vector{Float64}, bc::Dotted{typeof(tripled)}) = triple!(d, bc.args[1])
Base.copyto!(d::Vector{Float64}, bc::OneArray{Nothing, typeof(flattened)}) = triple!(d, bc.args[1])
Base.copy(bc::Dotted{typeof(copied)}) = triple!(zeros(2), bc.args[1])
Base.Broadcast.instantiate(bc::Dotted{typeof(prepared)}) = instantiate(broadcasted(*, bc.args[1], 3.0))
Base.Broadcast.materialize(bc::Dotted{typeof(materialized)}) = triple!(zeros(2), bc.args[1])
# The outer call of a fused expression decides, here `inner.(u) .+ 1.0`.
Base.copyto!(
    d::Vector{Float64},
    bc::Broadcasted{DefaultArrayStyle{1}, <:Any, typeof(+), <:Tuple{Dotted{typeof(inner)}, Float64}},
) = triple!(d, bc.args[1].args[1])

# A result that changes what is stored in it
struct Tripling <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(a::Tripling) = size(a.values)
Base.getindex(a::Tripling, i::Int) = a.values[i]
Base.setindex!(a::Tripling, x, i::Int) = (a.values[i] = 3x)
Base.similar(bc::Dotted{typeof(stored)}, ::Type{Float64}) = Tripling(zeros(length(bc)))
Base.similar(::Dotted{typeof(sized)}, ::Type{Float64}, dims) = Tripling(zeros(length(dims[1])))

struct Dot{F}
    f::F
end
(d::Dot)(u) = d.f.(u)
struct Ready{F}
    f::F
end
(r::Ready)(u) = materialize(instantiate(broadcasted(r.f, u)))
struct InPlace{F}
    f::F
end
(p::InPlace)(u) = (y = zeros(2); y .= p.f.(u); y)
fused(u) = inner.(u) .+ 1.0

function score(u, f)
    y = f(u)
    return y[1] + 5y[2]
end

function check(f, value, slope)
    u = [2.0, 3.0]
    @test score(u, f) == value
    du = zero(u)
    @test autodiff(ReverseWithPrimal, Const(score), Active, Duplicated(u, du), Const(f))[2] == value
    @test du == slope
    @test autodiff(ForwardWithPrimal, Const(score), Duplicated(u, [1.0, 1.0]), Const(f)) == (sum(slope), value)
    @test u == [2.0, 3.0]
    return nothing
end

@testset "A dotted expression without a method of its own" begin
    for form in (Dot, Ready, InPlace)
        check(form(plain), 49.0, [4.0, 30.0])
    end
end

@testset "A copyto! method for a dotted expression" begin
    for form in (Dot, Ready, InPlace)
        check(form(filled), 462.0, [0.0, 0.0])
        check(form(tripled), 51.0, [3.0, 15.0])
        check(form(flattened), 51.0, [3.0, 15.0])
    end
    check(fused, 51.0, [3.0, 15.0])
end

@testset "A method for another step of a dotted expression" begin
    check(Dot(copied), 51.0, [3.0, 15.0])
    check(Ready(copied), 51.0, [3.0, 15.0])
    check(Dot(prepared), 51.0, [3.0, 15.0])
    check(Dot(materialized), 51.0, [3.0, 15.0])
    check(Dot(stored), 147.0, [12.0, 90.0])
    check(Dot(sized), 147.0, [12.0, 90.0])
end

@testset "Before the methods are added" begin
    for f in (added_copyto, added_flat_copyto, added_copy)
        check(Dot(f), 49.0, [4.0, 30.0])
    end
    check(InPlace(added_flat_copyto), 49.0, [4.0, 30.0])
end

Base.copyto!(d::Vector{Float64}, bc::Dotted{typeof(added_copyto)}) = triple!(d, bc.args[1])
Base.copyto!(d::Vector{Float64}, bc::OneArray{Nothing, typeof(added_flat_copyto)}) = triple!(d, bc.args[1])
Base.copy(bc::Dotted{typeof(added_copy)}) = triple!(zeros(2), bc.args[1])

@testset "After the methods are added" begin
    for f in (added_copyto, added_flat_copyto, added_copy)
        check(Dot(f), 51.0, [3.0, 15.0])
    end
    check(InPlace(added_flat_copyto), 51.0, [3.0, 15.0])
    check(Dot(plain), 49.0, [4.0, 30.0])
end

function Enzyme.EnzymeRules.forward(
        ::Enzyme.EnzymeRules.FwdConfig, ::Const{typeof(copy)}, ::Type{<:Duplicated},
        bc::Annotation{<:Dotted{typeof(ruled)}},
    )
    return Duplicated(copy(bc.val), fill(100.0, 2))
end

@testset "A rule for the copy of a dotted expression" begin
    u = [2.0, 3.0]
    @test autodiff(ForwardWithPrimal, Const(score), Duplicated(u, [1.0, 1.0]), Const(Dot(ruled))) == (600.0, 49.0)
end

# An array whose first index is zero in each dimension
struct FromZeroRange <: AbstractUnitRange{Int}
    length::Int
end
Base.first(::FromZeroRange) = 0
Base.last(r::FromZeroRange) = r.length - 1
Base.length(r::FromZeroRange) = r.length
Base.axes(r::FromZeroRange) = (r,)
Base.axes1(r::FromZeroRange) = r
Base.getindex(::FromZeroRange, i::Int) = i
struct FromZero{N} <: AbstractArray{Float64, N}
    values::Array{Float64, N}
end
Base.size(a::FromZero) = size(a.values)
Base.axes(a::FromZero) = map(FromZeroRange, size(a.values))
Base.@propagate_inbounds function Base.getindex(a::FromZero{N}, i::Vararg{Int, N}) where {N}
    @boundscheck checkbounds(a, i...)
    return a.values[(i .+ 1)...]
end
Base.@propagate_inbounds function Base.setindex!(a::FromZero{N}, x, i::Vararg{Int, N}) where {N}
    @boundscheck checkbounds(a, i...)
    return a.values[(i .+ 1)...] = x
end
Base.similar(::Type{<:Array{Float64}}, axes::Tuple{FromZeroRange, Vararg{FromZeroRange}}) =
    FromZero(zeros(map(length, axes)))

const WEIGHTS = FromZero([2.0, 0.5])
const WEIGHTS_MATRIX = FromZero([2.0 1.0; 0.5 4.0])
from_zero(u) = plain.(FromZero(u)).values
weighted_from_zero(u) = (WEIGHTS .* FromZero(u)).values
matrix_from_zero(u) = plain.(FromZero(reshape(u, 1, 2))).values
rows_from_zero(u) = (WEIGHTS_MATRIX .* FromZero(u)).values[:, 2]
function identity_of_range(u)
    y = identity.(1.0:2.0)
    y[1] = u[1]
    return y
end
function identity_of_symmetric(u)
    y = identity.(Symmetric([1.0 0.0; 0.0 1.0]))
    y[1, 2] = u[1]
    y[2, 1] = u[2]
    return vec(y[1:1, 2:2]) .+ [0.0, 1.0] .* y[2, 1]
end
identity_of_view(u) = identity.(view(u, 1:2))
# The view has a static size, so the result is an array of StaticArrays.
weighted_static_view(u) = WEIGHTS.values .* view(u, SVector(1, 2))

@testset "Operands for which Julia returns another array" begin
    check(from_zero, 49.0, [4.0, 30.0])
    check(weighted_from_zero, 11.5, [2.0, 2.5])
    check(matrix_from_zero, 49.0, [4.0, 30.0])
    check(rows_from_zero, 62.0, [1.0, 20.0])
    # These arrays can store any element, unlike the range and the symmetric matrix.
    check(identity_of_range, 12.0, [1.0, 0.0])
    check(identity_of_symmetric, 27.0, [6.0, 5.0])
    check(identity_of_view, 17.0, [1.0, 5.0])
    check(weighted_static_view, 11.5, [2.0, 2.5])
end
