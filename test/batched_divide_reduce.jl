using Enzyme, Test

# A loop that only divides a running value, `s /= y[i]`, has a fast Reverse rule in
# libEnzyme: the adjoint of the value before the loop is the adjoint after it divided
# by the product of the divisors. With `BatchDuplicated` that division took the
# batched adjoint as one operand and the scalar product as the other, and compiling
# the derivative aborted the process in LLVM's verifier ("Both operands to a binary
# operator are not of the same type!", `fdiv [2 x double] ..., double ...`). Each
# direction is now divided on its own (dogfood repair `batched_divide_reduce`).

# s = v[1] / prod(1.5 .+ v): both the start and every divisor are active.
function bdr_divide!(c, v)
    h = convert(eltype(v), 1.5)
    s = v[1]
    for i in eachindex(v)
        s /= h + @inbounds v[i]
    end
    c[1] = s
    return nothing
end

# s = x[1] / prod(d): an active start and constant divisors.
function bdr_divide_const!(c, x, d)
    s = x[1]
    for i in eachindex(d)
        s /= @inbounds d[i]
    end
    c[1] = s
    return nothing
end

# The exact gradient of bdr_divide! seeded with dc on c[1].
function bdr_divide_gradient(v, dc)
    s = v[1] / prod(1.5 .+ v)
    g = -dc * s ./ (1.5 .+ v)
    g[1] += dc * s / v[1]
    return g
end

@testset "Batched Reverse through a dividing loop ($T, width $W)" for T in (Float64, Float32), W in (2, 3)
    n = 40
    v = T[0.2 * sin(i) for i in 1:n]
    seeds = ntuple(k -> T(k == 2 ? -2 : k), W)

    # One direction at a time, against the exact gradient: the fast rule replaces the
    # ordinary adjoint of the division, so the batch matching it alone would not show
    # that both are right.
    singles = map(seeds) do dc
        c = zeros(T, 1)
        dv = zero(v)
        autodiff(Reverse, Const(bdr_divide!), Const, Duplicated(c, T[dc]), Duplicated(copy(v), dv))
        @test c[1] ≈ v[1] / prod(1.5 .+ v)
        @test dv ≈ bdr_divide_gradient(Float64.(v), Float64(dc)) rtol = (T == Float32 ? 1.0f-4 : 1.0e-12)
        dv
    end

    c = zeros(T, 1)
    dcs = map(dc -> T[dc], seeds)
    dvs = ntuple(_ -> zero(v), W)
    autodiff(Reverse, Const(bdr_divide!), Const, BatchDuplicated(c, dcs), BatchDuplicated(copy(v), dvs))
    @test c[1] ≈ v[1] / prod(1.5 .+ v)
    for k in 1:W
        # Each direction runs the same scalar operations as its single derivative.
        @test dvs[k] == singles[k]
        # The pass consumes every seed.
        @test iszero(dcs[k][1])
    end

    # Constant divisors: only the start has a derivative, 1 / prod(d) per seed.
    d = T[1.5 + 0.2 * cos(i) for i in 1:n]
    c = zeros(T, 1)
    x = T[0.75, 4]
    dxs = ntuple(_ -> zero(x), W)
    autodiff(
        Reverse, Const(bdr_divide_const!), Const, BatchDuplicated(c, map(dc -> T[dc], seeds)),
        BatchDuplicated(x, dxs), Const(d)
    )
    @test c[1] ≈ x[1] / prod(d)
    for k in 1:W
        @test dxs[k][1] ≈ seeds[k] / prod(d)
        @test iszero(dxs[k][2])
    end
end
