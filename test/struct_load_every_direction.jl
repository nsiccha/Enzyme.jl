# Reverse in several directions through a loop that reads whole structs. Each struct holds
# a number beside an array, an integer, a `Float32` or a `Union{Nothing, Float64}`. libEnzyme
# cleared the derivative of a struct it had read in the first direction only, so that the
# other directions gave each element also the derivatives of the elements behind it.
using Enzyme, Test

struct sed_Maybe
    w::Union{Nothing, Float64}
    v::Vector{Float64}
end
struct sed_Narrow
    v::Vector{Float64}
    a::Float32
    w::Float64
end
struct sed_Counted
    v::Vector{Float64}
    a::Int
    w::Float64
end
struct sed_Wide
    v::Vector{Float64}
    a::Float64
    w::Float64
end

const sed_V = [2.0]
sed_value(p::sed_Maybe) = (w = p.w; w === nothing ? 0.0 : w)
sed_value(p) = p.w * p.a
sed_make(::Type{sed_Maybe}, s) = sed_Maybe(s, sed_V)
sed_make(::Type{sed_Narrow}, s) = sed_Narrow(sed_V, Float32(s), s)
sed_make(::Type{sed_Counted}, s) = sed_Counted(sed_V, 2, s)
sed_make(::Type{sed_Wide}, s) = sed_Wide(sed_V, s, s)

@noinline function sed_total(b)
    s = 0.0
    for i in eachindex(b)
        s += i * sed_value(b[i])
    end
    return s
end
@noinline function sed_filled(::Type{T}, x) where {T}
    b = Vector{T}(undef, 3)
    for k in 1:3
        b[k] = sed_make(T, k * x[1])
    end
    return b
end
sed_read(::Type{T}, x) where {T} = sed_total(sed_filled(T, x))
sed_reversed(::Type{T}, x) where {T} = sed_total(reverse(sed_filled(T, x)))
function sed_exchanged(::Type{T}, x) where {T}
    b = sed_filled(T, x)
    t = b[1]
    b[1] = b[3]
    b[3] = t
    return sed_total(b)
end

# Direction i of y differentiates i * f(x).
function sed_into!(y, f::F, ::Type{T}, x) where {F, T}
    s = f(T, x)
    for i in eachindex(y)
        y[i] = i * s
    end
    return nothing
end
function sed_gradients(f, ::Type{T}, x, n) where {T}
    dx = ntuple(_ -> [0.0], n)
    dy = ntuple(i -> [Float64(i == j) for j in 1:n], n)
    autodiff(Reverse, sed_into!, Const, BatchDuplicated(zeros(n), dy), Const(f), Const(T), BatchDuplicated([x], dx))
    return ntuple(i -> dx[i][1] / i, n)
end

# The numbers of the elements are x, 2x and 3x, and the weights 1, 2 and 3, or 3, 2 and 1.
sed_slope(::Type{sed_Maybe}, x, weights) = sum(weights .* (1, 2, 3))
sed_slope(::Type{sed_Counted}, x, weights) = 2 * sum(weights .* (1, 2, 3))
sed_slope(::Type, x, weights) = 2 * x * sum(weights .* (1, 4, 9))

@testset "a loop that reads structs, in every direction" begin
    @testset "$T" for T in (sed_Maybe, sed_Narrow, sed_Counted, sed_Wide)
        @testset "$f" for (f, weights) in ((sed_read, (1, 2, 3)), (sed_reversed, (3, 2, 1)), (sed_exchanged, (3, 2, 1)))
            want = sed_slope(T, 0.5, weights)
            dx = [0.0]
            autodiff(Reverse, f, Active, Const(T), Duplicated([0.5], dx))
            @test dx[1] ≈ want
            @testset "$n directions" for n in (2, 3)
                @test all(isapprox(want), sed_gradients(f, T, 0.5, n))
            end
        end
    end
end
