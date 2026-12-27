# Reverse in a loop that takes whole structs from an array and leaves one of their fields
# unused. Enzyme.jl loads such a struct field by field. On Julia 1.10 the load of the unused
# field had no type, and Reverse raised `EnzymeNoTypeError`.
using Enzyme, Test

struct urf_Inner
    w::Float64
    v::Vector{Float64}
end
struct urf_Item{K, M}
    p::urf_Inner
    k::K
    m::M
end
struct urf_Last{K, M}
    m::M
    k::K
    p::urf_Inner
end
struct urf_Pair
    a::Int32
    b::Bool
end

const urf_Maybe = Union{Nothing, Float64}
urf_number(p) = (m = p.m; m === nothing ? 0.0 : m)
urf_make(::Type{urf_Item{K, M}}, k, w, v) where {K, M} = urf_Item{K, M}(urf_Inner(w, v), k, w)
urf_make(::Type{urf_Last{K, M}}, k, w, v) where {K, M} = urf_Last{K, M}(w, k, urf_Inner(w, v))

# `p.p.v` is read twice, so that Julia keeps the whole struct through the loop.
@noinline function urf_total(b)
    s = 0.0
    for p in b
        s += urf_number(p) * p.p.v[1] * p.p.v[2]
    end
    return s
end
urf_program(::Type{T}, k, x) where {T} = urf_total([urf_make(T, k, i * x[1], [x[2], i * x[1]]) for i in 1:3])

# The sum of i^2 * x1^2 * x2 over i = 1, 2, 3.
urf_gradient(x) = [28 * x[1] * x[2], 14 * x[1]^2]

@testset "a loop over structs with an unused field" begin
    x = [0.6, 1.3]
    @testset "$S with $K and $M" for S in (urf_Item, urf_Last), M in (urf_Maybe, Float64),
            (K, k) in ((Int, 3), (Int32, Int32(3)), (Char, 'c'), (urf_Pair, urf_Pair(1, true)), (String, "s"))

        T = S{K, M}
        dx = zero(x)
        _, primal = autodiff(ReverseWithPrimal, urf_program, Active, Const(T), Const(k), Duplicated(copy(x), dx))
        @test primal ≈ 14 * x[1]^2 * x[2]
        @test dx ≈ urf_gradient(x)
        @test autodiff(Forward, urf_program, Const(T), Const(k), Duplicated(copy(x), [1.0, 0.0]))[1] ≈ urf_gradient(x)[1]
    end
end
