using Enzyme
using EnzymeTestUtils
import FiniteDifferences
import Random
using Test

@testset "hypot rules" begin
    @testset "forward" begin
        @testset for RT in (Const, DuplicatedNoNeed, Duplicated),
                Tx in (Const, Duplicated),
                Ty in (Const, Duplicated),
                Tz in (Const, Duplicated),
                Txs in (Const, Duplicated)

            x, y, z, xs = 2.0, 3.0, 5.0, 17.0
            test_forward(hypot, RT, (x, Tx), (y, Ty))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            x, y, z, xs = 2.0 + 7.0im, 3.0 + 11.0im, 5.0 + 13.0im, 17.0 + 19.0im
            test_forward(hypot, RT, (x, Tx), (y, Ty))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            test_forward(hypot, RT, (1.0f0, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
            test_forward(hypot, RT, (1.0f0 + 2.0f0im, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
        end
    end
    @testset "reverse" begin
        @testset for RT in (Const, Active),
                Tx in (Const, Active),
                Ty in (Const, Active),
                Tz in (Const, Active),
                Txs in (Const, Active)

            x, y, z, xs = 2.0, 3.0, 5.0, 17.0
            test_reverse(hypot, RT, (x, Tx), (y, Ty))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            x, y, z, xs = 2.0 + 7.0im, 3.0 + 11.0im, 5.0 + 13.0im, 17.0 + 19.0im
            test_reverse(hypot, RT, (x, Tx), (y, Ty))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            test_reverse(hypot, RT, (1.0f0, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
            test_reverse(hypot, RT, (1.0f0 + 2.0f0im, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
        end
    end
end

function hypot_store!(out, args...)
    out[] = hypot(args...)
    return nothing
end
hypot_dx(x, y) = autodiff(Reverse, hypot, Active(x), Active(y))[1][1]
hypot_dy(x, y) = autodiff(Reverse, hypot, Active(x), Active(y))[1][2]
hypot_forward_y(x, y) = autodiff(Forward, hypot, Const(x), Duplicated(y, one(y)))[1]

hypot_guard(x) = 0.1 <= 0.35hypot(x + 2, 3) ? x^2 : x
hypot_guard_reverse(x) = autodiff(Reverse, hypot_guard, Active(x))[1][1]
hypot_branch(x, xs...) = hypot(x, xs...) > 1 ? x^2 : x
function hypot_branch_store!(out, x, xs...)
    out[] = hypot_branch(x, xs...)
    return nothing
end

@testset "hypot in inactive branch predicates" begin
    @test autodiff(ReverseWithPrimal, hypot_guard, Active(2.0)) == ((4.0,), 4.0)
    @test autodiff(Forward, hypot_guard_reverse, Duplicated(2.0, 1.0))[1] == 2.0
    for T in (Float32, Float64), n in 1:2, x in (zero(T), T(0.25), T(2))
        args = ntuple(Returns(T(0.25)), n)
        expected = x > 1 ? 2x : one(x)
        @test autodiff(Reverse, hypot_branch, Active(x), map(Const, args)...)[1] == (expected, ntuple(Returns(nothing), n)...)
        out = BatchDuplicated(Ref(zero(T)), (Ref(one(T)), Ref(T(-2))))
        derivatives = autodiff(Reverse, hypot_branch_store!, out, Active(x), map(Const, args)...)[1]
        @test out.val[] == hypot_branch(x, args...)
        @test derivatives == (nothing, (expected, -2expected), ntuple(Returns(nothing), n)...)
    end
end

@testset "hypot analytic derivatives" begin
    @testset "scales and signs" begin
        for (x, y) in (
                (3.0, 4.0), (1.0e8, 1.0), (1.0e155, 1.0),
                (3.0e200, 4.0e200), (3.0e-200, 4.0e-200), (0.0, 4.0),
                (3.0f0, 4.0f0), (1.0f8, 1.0f0), (3.0f30, 4.0f30),
                (3.0f-30, 4.0f-30), (Float16(3000), Float16(4000)),
            )
            for (a, b) in ((x, y), (y, x), (-x, y), (x, -y))
                h = hypot(a, b)
                expected = (a / h, b / h)
                for mode in (Forward, Reverse)
                    actual = Enzyme.gradient(mode, Const(hypot), a, b)
                    @test all(isapprox.(actual, expected; rtol = 4eps(typeof(h)), atol = 0))
                end
                @test autodiff(Forward, hypot, Duplicated(a, one(a)), Const(b))[1] ≈ expected[1]
                @test autodiff(Reverse, hypot, Const(a), Active(b))[1][2] ≈ expected[2]
            end
        end
    end
    @testset "seed scaling and batching" begin
        for args in (
                (3.0e200, 4.0e200), (3.0e-200, 4.0e-200),
                (3.0e200, 4.0e200, 12.0e200), (3.0e-200, 4.0e-200, 12.0e-200),
            )
            h = hypot(args...)
            seeds = map(x -> Duplicated(x, x), args)
            @test autodiff(Forward, hypot, seeds...)[1] ≈ h
            batch = map(x -> BatchDuplicated(x, (x, -x)), args)
            actual, primal = autodiff(ForwardWithPrimal, hypot, batch...)
            @test primal == h
            @test actual[1] ≈ h
            @test actual[2] ≈ -h
            out = BatchDuplicated(Ref(0.0), (Ref(h), Ref(-h)))
            reverse = autodiff(Reverse, hypot_store!, out, map(Active, args)...)[1]
            @test out.val[] == h
            for (dx, x) in zip(Base.tail(reverse), args)
                @test dx[1] ≈ x
                @test dx[2] ≈ -x
            end
        end
        x, y = 1.0e155, 1.0
        @test Tuple(autodiff(Forward, hypot, Const(x), BatchDuplicated(y, (1.0, 2.0)))[1]) == (1.0e-155, 2.0e-155)
        @test Tuple(autodiff(Forward, hypot, BatchDuplicated(x, (1.0, 2.0)), Const(y))[1]) == (1.0, 2.0)
        # The partial itself underflows, but its product with the seed does not.
        for args in ((1.0e300, 1.0e-300), (1.0e300, 1.0e-300, 0.0))
            annotations = (Const(args[1]), Duplicated(args[2], 1.0e300), map(Const, args[3:end])...)
            @test autodiff(Forward, hypot, annotations...)[1] ≈ 1.0e-300
            out = BatchDuplicated(Ref(0.0), (Ref(1.0e300), Ref(-1.0e300)))
            reverse = autodiff(Reverse, hypot_store!, out, map(Active, args)...)[1]
            @test reverse[3][1] ≈ 1.0e-300
            @test reverse[3][2] ≈ -1.0e-300
        end
    end
    @testset "mixed precision and zero" begin
        @test autodiff(Reverse, hypot, Active(3.0f0), Active(4.0))[1] === (0.6f0, 0.8)
        @test autodiff(Forward, hypot, Duplicated(3.0f0, 1.0f0), Const(4.0))[1] ≈ 0.6
        for mode in (Forward, Reverse)
            @test Enzyme.gradient(mode, Const(hypot), 0.0, 0.0) == (0.0, 0.0)
        end
    end
    @testset "nested modes" begin
        for (x, y) in ((3.0, 4.0), (1.0e8, 1.0))
            h = hypot(x, y)
            @test autodiff(Forward, hypot_dx, Const(x), Duplicated(y, 1.0))[1] ≈ -(x / h) * (y / h) / h
            @test autodiff(Forward, hypot_dy, Const(x), Duplicated(y, 1.0))[1] ≈ (x / h)^2 / h
            @test autodiff(Reverse, hypot_forward_y, Const(x), Active(y))[1][2] ≈ (x / h)^2 / h
        end
    end
end

# x^y with a floating-point exponent: the rules take both partials from the one
# power they evaluate.
pow_native_dbase(x, y) = y * x^(y - one(y))
pow_native_dexp(x, y) = iszero(x) ? zero(x) : x^y * (x < 0 ? oftype(x, NaN) : log(x))
# x^0 is one for every x, so a zero exponent's partial in the base is zero where the
# native formula gives 0 * Inf or 0 * NaN.
pow_dbase(x, y) = iszero(y) ? zero(x) : pow_native_dbase(x, y)

function pow_sum(lambda, x)
    s = zero(lambda)
    @inbounds for i in eachindex(x)
        s += lambda^x[i]
    end
    return s
end
function pow_sum_explog(lambda, x)
    l = log(lambda)
    s = zero(lambda)
    @inbounds for i in eachindex(x)
        s += exp(x[i] * l)
    end
    return s
end
# The power's value is needed again in the reverse pass.
function pow_lsq(p, x, y)
    alpha, beta, lambda = p[1], p[2], p[3]
    s = 0.0
    @inbounds for i in eachindex(x)
        s += (y[i] - (alpha - beta * lambda^x[i]))^2
    end
    return s
end
function pow_lsq_explog(p, x, y)
    alpha, beta, l = p[1], p[2], log(p[3])
    s = 0.0
    @inbounds for i in eachindex(x)
        s += (y[i] - (alpha - beta * exp(x[i] * l)))^2
    end
    return s
end
pow_scaled(x, y) = 0.0 * x^y
# Survival weights (1 - a)^lag over lags 0, 1, 2, ...: at a = 1 the base is zero
# and the first lag is a zero exponent.
pow_lags(a, lags) = sum((1 - a) .^ lags)
function pow_lags_loop(a, lags)
    s = zero(a)
    @inbounds for i in eachindex(lags)
        s += (1 - a)^lags[i]
    end
    return s
end
function pow_batch!(out, p)
    out[1] = p[1]^p[2]
    return nothing
end

@testset "x^y with a floating-point exponent" begin
    @testset "rules for $T" for T in (Float32, Float64)
        @test EnzymeRules.has_frule_from_sig(Tuple{typeof(^), T, T})
        @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(^), T, T})
    end
    @testset "against finite differences" begin
        for (x, y) in ((0.86, 3.5), (2.0, 0.3), (1.7, -2.25), (-1.5, 3.0), (0.5, 1.0))
            # The partial in the exponent is NaN at a negative base, where a
            # finite difference in the exponent throws.
            @testset for Tx in (Const, Duplicated), Ty in (Const, Duplicated), RT in (Const, Duplicated, DuplicatedNoNeed)
                x < 0 && Ty === Duplicated && continue
                test_forward(^, RT, (x, Tx), (y, Ty))
            end
            @testset for Tx in (Const, Active), Ty in (Const, Active), RT in (Const, Active)
                x < 0 && Ty === Active && continue
                test_reverse(^, RT, (x, Tx), (y, Ty))
            end
        end
        # Float32 finite differences take large steps, and the forward check moves the
        # base by the step times a random tangent of up to 9, out of the power's domain.
        # Bound the step and give small tangents, so the base stays above 2.25.
        fdm = FiniteDifferences.central_fdm(5, 1; max_range = 0.5)
        test_reverse(^, Active, (2.5f0, Active), (1.5f0, Active); fdm, atol = 1.0e-3, rtol = 1.0e-3)
        test_forward(
            ^, Duplicated, Duplicated(2.5f0, 0.5f0), Duplicated(1.5f0, 0.5f0);
            fdm, atol = 1.0e-3, rtol = 1.0e-3,
        )
    end
    @testset "the base's partial reuses the power" begin
        for T in (Float32, Float64), (x, y) in ((0.86, 3.5), (2.0, 0.3), (1.7, -2.25), (-1.5, 3.0), (3.0, 1.0), (1.0e10, 2.5))
            x, y = T(x), T(y)
            z = x^y
            @test Enzyme._pow_dbase(x, y, z) === y * (z / x)
            @test autodiff(Reverse, ^, Active(x), Const(y))[1][1] === y * (z / x)
            @test autodiff(Forward, ^, Duplicated(x, one(T)), Const(y))[1] === y * (z / x)
            @test isapprox(y * (z / x), pow_native_dbase(big(x), big(y)); rtol = 4 * eps(T))
            @test autodiff(Reverse, ^, Const(x), Active(y))[1][2] === z * log(abs(x)) || x < 0
        end
        # A subnormal base whose power and quotient are normal.
        x, y = 1.0e-310, 0.5
        z = x^y
        @test autodiff(Reverse, ^, Active(x), Const(y))[1][1] === y * (z / x)
        @test isapprox(y * (z / x), pow_native_dbase(big(x), big(y)); rtol = 4 * eps())
    end
    @testset "the native partial where the power or the quotient is not normal" begin
        # zero, subnormal, overflowing, infinite and NaN powers and quotients
        edges = (
            (0.0, 0.5), (0.0, 1.0), (0.0, 2.0), (0.0, 0.0), (-0.0, 3.0), (1.0e-300, 1.5),
            (1.0e200, 1.6), (Inf, 2.0), (Inf, 0.0), (NaN, 2.0), (NaN, 0.0), (2.0, NaN),
            (2.0, 1100.0), (2.0, -1100.0), (1.0e-308, -1.0001),
        )
        for (x, y) in edges
            @test isequal(autodiff(Reverse, ^, Active(x), Const(y))[1][1], pow_dbase(x, y))
            @test isequal(autodiff(Forward, ^, Duplicated(x, 1.0), Const(y))[1], pow_dbase(x, y))
            @test isequal(autodiff(Reverse, ^, Const(x), Active(y))[1][2], pow_native_dexp(x, y))
            @test isequal(autodiff(Forward, ^, Const(x), Duplicated(y, 1.0))[1], pow_native_dexp(x, y))
        end
    end
    @testset "a zero exponent has a zero partial in the base" begin
        for T in (Float32, Float64), x in (0.0, -0.0, 2.0, -2.0, Inf, -Inf, NaN), y in (0.0, -0.0)
            x, y = T(x), T(y)
            @test autodiff(Reverse, ^, Active(x), Const(y))[1][1] === zero(T)
            @test autodiff(Forward, ^, Duplicated(x, one(T)), Const(y))[1] === zero(T)
            dx, dy = autodiff(Reverse, ^, Active(x), Active(y))[1]
            @test dx === zero(T)
            @test isequal(dy, pow_native_dexp(x, y))
        end
        # The integer power's rule already gives zero here.
        @test autodiff(Reverse, ^, Active(0.0), Const(0))[1][1] == 0
        for T in (Float32, Float64)
            lags = T[0, 1, 2, 3]
            a = one(T)
            # d/da of 1 + (1 - a) + (1 - a)^2 + (1 - a)^3 at a = 1
            @test autodiff(Reverse, pow_lags, Active, Active(a), Const(lags))[1][1] == -1
            @test autodiff(Reverse, pow_lags_loop, Active, Active(a), Const(lags))[1][1] == -1
            @test autodiff(Forward, pow_lags, Duplicated(a, one(T)), Const(lags))[1] == -1
            @test autodiff(Forward, pow_lags_loop, Duplicated(a, one(T)), Const(lags))[1] == -1
        end
        # Away from the zero base the gradient is unchanged.
        lags = [0.0, 1.0, 2.0, 3.0]
        a = 0.75
        exact = -sum(l * (1 - a)^(l - 1) for l in lags[2:end])
        @test autodiff(Reverse, pow_lags, Active, Active(a), Const(lags))[1][1] ≈ exact
        @test autodiff(Forward, pow_lags, Duplicated(a, 1.0), Const(lags))[1] ≈ exact
    end
    @testset "strong zero" begin
        @test isnan(autodiff(Reverse, pow_scaled, Active(0.0), Const(0.5))[1][1])
        @test autodiff(Enzyme.set_strong_zero(Reverse), pow_scaled, Active(0.0), Const(0.5))[1][1] === 0.0
        @test isnan(autodiff(Forward, ^, Duplicated(0.0, 0.0), Const(0.5))[1])
        @test autodiff(Enzyme.set_strong_zero(Forward), ^, Duplicated(0.0, 0.0), Const(0.5))[1] === 0.0
    end
    @testset "a negative base with a non-integer exponent still throws" begin
        @test_throws DomainError autodiff(Reverse, ^, Active(-2.0), Const(0.5))
        @test_throws DomainError autodiff(Forward, ^, Duplicated(-2.0, 1.0), Const(0.5))
        @test_throws DomainError autodiff(Reverse, ^, Const(-2.0), Active(0.5))
    end
    @testset "batches" begin
        p = [0.86, 3.5]
        dz = pow_native_dbase(p[1], p[2])
        dy = pow_native_dexp(p[1], p[2])
        res = autodiff(Forward, ^, BatchDuplicated(p[1], (1.0, 2.0)), BatchDuplicated(p[2], (0.0, 1.0)))[1]
        @test res[1] ≈ dz
        @test res[2] ≈ 2dz + dy
        out = [0.0]
        dps = ([0.0, 0.0], [0.0, 0.0])
        autodiff(Reverse, pow_batch!, Const, BatchDuplicated(out, ([1.0], [3.0])), BatchDuplicated(p, dps))
        @test dps[1] ≈ [dz, dy]
        @test dps[2] ≈ [3dz, 3dy]
    end
    @testset "in a loop" begin
        x = collect(range(1.0, 31.5; length = 20))
        lambda = 0.86
        exact = Float64(sum(big(xi) * big(lambda)^(big(xi) - 1) for xi in x))
        g = autodiff(Reverse, pow_sum, Active, Active(lambda), Const(x))[1][1]
        @test isapprox(g, exact; rtol = 8 * eps())
        @test isapprox(g, autodiff(Reverse, pow_sum_explog, Active, Active(lambda), Const(x))[1][1]; rtol = 8 * eps())
        @test isapprox(autodiff(Forward, pow_sum, Duplicated(lambda, 1.0), Const(x))[1], exact; rtol = 8 * eps())
        res = autodiff(ReverseWithPrimal, pow_sum, Active, Active(lambda), Const(x))
        @test res[2] == pow_sum(lambda, x)

        y = 2.6 .- 0.97 .* lambda .^ x .+ 0.01 .* sin.(x)
        p = [2.65, 0.97, lambda]
        g, gexp = zero(p), zero(p)
        autodiff(Reverse, pow_lsq, Active, Duplicated(p, g), Const(x), Const(y))
        autodiff(Reverse, pow_lsq_explog, Active, Duplicated(p, gexp), Const(x), Const(y))
        @test isapprox(g, gexp; rtol = 1.0e-12)
    end
end

@testset "complex sinpi, cospi, sincospi" begin
    for z in (1.0 + 0.7im, -2.0 + 0.7im, 1.5 + 0.7im, -1.5 + 0.7im, 0.3 + 0.7im, -1.25 + 0.7im)
        for fn in (sinpi, cospi, sincospi, tanpi)
            @testset "$fn($z)" begin
                for RT in (Const, DuplicatedNoNeed, Duplicated, BatchDuplicatedNoNeed, BatchDuplicated),
                        Tz in (Const, Duplicated, BatchDuplicated)
                    if (RT <: Union{BatchDuplicated, BatchDuplicatedNoNeed}) != (Tz <: BatchDuplicated)
                        Tz <: Const || continue
                    end
                    test_forward(fn, RT, (z, Tz))
                end
                for RT in (Const, Active), Tz in (Const, Active)
                    test_reverse(fn, RT, (z, Tz))
                end
            end
        end
    end

    # ComplexF32 precision preservation
    for z in (1.5f0 + 0.7f0im, -1.5f0 + 0.7f0im, 1.0f0 + 0.7f0im)
        df_sin = autodiff(Forward, sinpi, Duplicated(z, one(z)))[1]
        @test df_sin isa ComplexF32
        @test df_sin ≈ Float32(π) * cospi(z) rtol = 1.0e-5
        df_cos = autodiff(Forward, cospi, Duplicated(z, one(z)))[1]
        @test df_cos isa ComplexF32
        @test df_cos ≈ -Float32(π) * sinpi(z) rtol = 1.0e-5
        df_sc = autodiff(Forward, sincospi, Duplicated(z, one(z)))[1]
        @test df_sc isa Tuple{ComplexF32, ComplexF32}
        @test df_sc[1] ≈ Float32(π) * cospi(z) rtol = 1.0e-5
        @test df_sc[2] ≈ -Float32(π) * sinpi(z) rtol = 1.0e-5
    end
end
