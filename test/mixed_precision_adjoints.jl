using Enzyme, Test

function small_addend(q, y, sigma)
    s = 0.0
    for t in 1:length(y)
        s += q[1] / sigma * (y[t] + 1.0e-60)
    end
    return s
end

scaled_quotient(x, sigma, w) = x / sigma * w
strict_quotient(x, sigma, w) = scaled_quotient(x, sigma, w)
selected_quotient(x, sigma, w, take) = Float64(ifelse(take, x / sigma, -x)) * w

# The two paths share z. The sine rule receives a Float32 derivative.
# Visit the uses in both orders so neither can decide the slot's type.
function shared_quotient(x, sigma, w, a, v)
    z = x / sigma
    return Float64(z * a - z) * w + Float64(sin(z)) * v
end

function shared_quotient_swapped(x, sigma, w, a, v)
    z = x / sigma
    return Float64(sin(z)) * v + Float64(z * a - z) * w
end

function divide_to_double!(out, x, divisors)
    z = x[1]
    for d in divisors
        z /= d
    end
    out[1] = -Float64(z)
    return nothing
end

@testset "Reverse through a Float32 quotient promoted to Float64" begin
    q = Float32[2]
    for (y, sigma) in (
            (zeros(3), 1.0f-30),
            (fill(1.0e-45, 3), 1.0f-30),
            (fill(1.0e60, 3), 1.0f30),
            (fill(2.0, 3), 4.0f0),
        )
        # Round after the division. The old rule rounded the sum to Float32
        # first, producing zero, a coarsely rounded subnormal, or Inf.
        want = Float32(sum(y .+ 1.0e-60) / Float64(sigma))
        value = small_addend(q, y, sigma)
        dq = zero(q)
        args = (Duplicated(q, dq), Const(y), Const(sigma))
        autodiff(Reverse, Const(small_addend), Active, args...)
        @test dq == Float32[want]
        dq[1] = want
        _, primal = autodiff(ReverseWithPrimal, Const(small_addend), Active, args...)
        @test primal === value
        @test dq == Float32[want + want]
        @test q == Float32[2]

        fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(small_addend)}, Active, map(typeof, args)...)
        dq[1] = 0.0f0
        tape, primal, _ = fwd(Const(small_addend), args...)
        @test primal === value
        rev(Const(small_addend), args..., -2.0, tape)
        @test dq == Float32[-2 * want]
    end
end

@testset "Local reverse arithmetic and typed boundaries" begin
    sigma = 1.0f-30
    w = 1.0e-60
    dx, ds = only(autodiff(Reverse, scaled_quotient, Active, Active(2.0f0), Active(sigma), Const(w)))
    @test dx === Float32(w / sigma)
    @test ds === Float32(-(w / sigma) * (2.0 / sigma))
    for f in (shared_quotient, shared_quotient_swapped)
        weight = 3.0e-46
        v = Float64(nextfloat(0.0f0))
        dx = autodiff(Reverse, f, Active, Active(0.0f0), Const(sigma), Const(weight), Const(3.0f0), Const(v))[1][1]
        @test dx === Float32((2weight + v) / sigma)
    end
    strong = Enzyme.set_strong_zero(Reverse)
    @test autodiff(strong, selected_quotient, Active, Active(2.0f0), Const(sigma), Const(w), Const(true))[1][1] === Float32(w / sigma)
    @test autodiff(strong, selected_quotient, Active, Active(2.0f0), Const(0.0f0), Const(2.0), Const(false))[1][1] === -2.0f0

    # Each lane of the batch has its own double seed and float output slot.
    divisors = Float32[1.0f-10, 1.0f-20]
    out = zeros(1)
    seeds = ([w], [-2w])
    dxs = (zeros(Float32, 1), zeros(Float32, 1))
    autodiff(
        Reverse, Const(divide_to_double!), Const, BatchDuplicated(out, seeds),
        BatchDuplicated(Float32[1], dxs), Const(divisors)
    )
    @test out[1] === -Float64((1.0f0 / divisors[1]) / divisors[2])
    @test dxs[1][1] === Float32(-w / prod(Float64.(divisors)))
    @test dxs[2][1] === Float32(2w / prod(Float64.(divisors)))
    @test all(iszero, seeds)

    for T in (Float32, Float64)
        dx = autodiff(Reverse, scaled_quotient, Active, Active(T(2)), Const(T(7)), Const(T(3)))[1][1]
        @test dx === T(3) / T(7)
    end
    try
        Enzyme.API.fast_math_flags!()
        dx = autodiff(Reverse, strict_quotient, Active, Active(2.0f0), Const(sigma), Const(w))[1][1]
        @test dx === Float32(w / sigma)
    finally
        Enzyme.API.fast_math_flags!(nsz = true, contract = true)
    end
end
