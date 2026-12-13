module LogBetaTests

using Enzyme
using SpecialFunctions
using Test
using FiniteDifferences

logabsbeta_value(a, b) = first(logabsbeta(a, b))
logabsbeta_sign(a, b) = last(logabsbeta(a, b))
reverse_a(f, a, b) = autodiff(Reverse, f, Active, Active(a), Active(b))[1][1]
forward_a(f, a, b) = autodiff(Forward, f, Duplicated(a, one(a)), Const(b))[1]

function beta_sum(x, y)
    s = zero(eltype(x))
    for i in eachindex(x, y)
        s += logbeta(x[i], y[i])
    end
    return s
end

function beta_sum_gradient!(dx, x, y)
    fill!(dx, zero(eltype(dx)))
    autodiff(Reverse, beta_sum, Active, Duplicated(x, dx), Const(y))
    return nothing
end

@testset "log beta derivatives" begin
    for T in (Float32, Float64), (a0, b0) in (
                (0.3, 0.7), (2.3, 0.7), (0.7, 2.3), (2.5, 8.0),
                (8.0, 2.5), (2.5, 100.0), (100.0, 2.5), (1.0e16, 1.0), (1.0, 1.0e16),
                (-0.5, 1.25), (-2.5, 0.7), (-0.5, -0.25),
            )
        a, b = T(a0), T(b0)
        da = T(digamma(BigFloat(a)) - digamma(BigFloat(a) + BigFloat(b)))
        db = T(digamma(BigFloat(b)) - digamma(BigFloat(a) + BigFloat(b)))
        rtol = T === Float32 ? 2.0f-5 : 2.0e-12
        for f in (logbeta, logabsbeta_value)
            if f === logbeta && last(logabsbeta(a, b)) < 0
                @test_throws DomainError autodiff(Reverse, f, Active, Active(a), Active(b))
                @test_throws DomainError autodiff(Forward, f, Duplicated(a, one(a)), Const(b))
                continue
            end
            rev = autodiff(ReverseWithPrimal, f, Active, Active(a), Active(b))
            @test rev[2] == f(a, b)
            @test isapprox(rev[1][1], da; rtol)
            @test isapprox(rev[1][2], db; rtol)
            @test isapprox(autodiff(Reverse, f, Active, Active(a), Const(b))[1][1], da; rtol)
            @test isapprox(autodiff(Reverse, f, Active, Const(a), Active(b))[1][2], db; rtol)
            fwd = autodiff(ForwardWithPrimal, f, Duplicated(a, T(2)), Duplicated(b, T(-3)))
            @test fwd[2] == f(a, b)
            @test isapprox(fwd[1], 2da - 3db; rtol)
            batch = autodiff(Forward, f, BatchDuplicated(a, (one(a), zero(a))), BatchDuplicated(b, (zero(b), one(b))))[1]
            @test isapprox(batch[1], da; rtol)
            @test isapprox(batch[2], db; rtol)
        end
        @test autodiff(Forward, logabsbeta_sign, Duplicated(a, one(a)), Const(b)) == ()
    end

    for f in (logbeta, logabsbeta_value), (a, b) in ((2.3, 0.7), (100.0, 2.5))
        da, db = FiniteDifferences.grad(central_fdm(5, 1), f, a, b)
        actual = autodiff(Reverse, f, Active, Active(a), Active(b))[1]
        @test actual[1] ≈ da
        @test actual[2] ≈ db
        aa = trigamma(a) - trigamma(a + b)
        ab = -trigamma(a + b)
        for df in (reverse_a, forward_a)
            @test autodiff(Forward, df, Const(f), Duplicated(a, 1.0), Const(b))[1] ≈ aa
            @test autodiff(Forward, df, Const(f), Const(a), Duplicated(b, 1.0))[1] ≈ ab
        end
        second = autodiff(Reverse, forward_a, Active, Const(f), Active(a), Active(b))[1]
        @test second[2] ≈ aa
        @test second[3] ≈ ab
    end

    # SpecialFunctions continues the value at these coincident gamma poles
    # through logbeta(1-a-b, b). Preserve the derivatives of that branch.
    for (a, b, da, db) in ((-2.0, 1.0, 0.5, -1.0), (-3.0, 2.0, 5 / 6, 0.0))
        for (x, y, dx, dy) in ((a, b, da, db), (b, a, db, da))
            actual = autodiff(Reverse, logabsbeta_value, Active, Active(x), Active(y))[1]
            @test actual[1] ≈ dx
            @test actual[2] ≈ dy
            @test autodiff(Forward, logabsbeta_value, Duplicated(x, 1.0), Const(y))[1] ≈ dx
        end
    end

    # Mixed precision and constant integer arguments retain normal promotion.
    for (a, b) in ((0.5f0, 100.0), (100.0, 0.5f0), (1, 1.0e16), (1.0e16, 1))
        actual = autodiff(Forward, logbeta, Const(a), Duplicated(float(b), one(float(b))))[1]
        expected = Float64(digamma(BigFloat(b)) - digamma(BigFloat(a) + BigFloat(b)))
        @test isapprox(actual, expected; rtol = 2.0e-5)
    end

    for f in (logbeta, logabsbeta_value)
        fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Active{Float64}, Active{Float64})
        tape, primal, _ = fwd(Const(f), Active(2.3), Active(0.7))
        @test primal == f(2.3, 0.7)
        actual = rev(Const(f), Active(2.3), Active(0.7), 2.0, tape)[1]
        @test actual[1] ≈ 2 * (digamma(2.3) - digamma(3.0))
        @test actual[2] ≈ 2 * (digamma(0.7) - digamma(3.0))
    end
end

@testset "log beta reverse allocations" begin
    for n in (8, 256)
        x = [0.5 + mod(i, 17) / 4 for i in 1:n]
        y = [1.5 + mod(i, 23) / 2 for i in 1:n]
        dx = zero(x)
        beta_sum_gradient!(dx, x, y)
        expected = digamma.(x) .- digamma.(x .+ y)
        @test dx ≈ expected
        @test (@allocated beta_sum_gradient!(dx, x, y)) <= 256
        dx1, dx2 = zero(x), zero(x)
        autodiff(Reverse, beta_sum, Active, BatchDuplicated(x, (dx1, dx2)), Const(y))
        @test dx1 ≈ expected
        @test dx2 ≈ expected
    end
end

# An integer argument is constant. The partials are computed at the type
# SpecialFunctions promotes both arguments to, so they have one concrete type
# whichever argument is larger. Forward over Reverse differentiates the rule's
# reverse pass, and a union of the two orderings' partial types raised
# IllegalTypeAnalysisException there.
logbeta_reverse_x(x, n) = autodiff(Reverse, logbeta, Active, Active(x), Const(n))[1][1]
logbeta_reverse_y(n, y) = autodiff(Reverse, logbeta, Active, Const(n), Active(y))[1][2]
logbeta_count(x) = logbeta(exp(x[1]), 5)
logbeta_count_gradient(x) = gradient(Reverse, Const(logbeta_count), x)[1]

@testset "log beta with an integer or mixed-precision argument" begin
    ext = Base.get_extension(Enzyme, :EnzymeSpecialFunctionsExt)
    for (a, b) in (
            (2.0, 5), (7.0, 5), (5, 2.0), (2.0, 20), (20, 2.0), (2.5f0, 5), (5, 2.5f0),
            (0.5f0, 100.0), (100.0, 0.5f0), (3, 4), (-2, 1.0), (1.0, -2),
        )
        T = float(promote_type(typeof(a), typeof(b)))
        @test (@inferred ext._logabsbeta_partials(a, b)) isa NTuple{2, T}
    end

    for T in (Float32, Float64), n in (1, 5, 20), x0 in (0.3, 2.0, 7.5, 30.0)
        x = T(x0)
        d1 = T(digamma(BigFloat(x)) - digamma(BigFloat(x) + n))
        d2 = T(trigamma(Float64(x)) - trigamma(Float64(x) + n))
        rtol = T === Float32 ? 2.0f-5 : 2.0e-12
        rtol2 = T === Float32 ? 2.0f-4 : 1.0e-10
        @test logbeta_reverse_x(x, n) isa T
        @test isapprox(logbeta_reverse_x(x, n), d1; rtol)
        @test isapprox(logbeta_reverse_y(n, x), d1; rtol)
        @test isapprox(autodiff(Forward, logbeta, Duplicated(x, one(x)), Const(n))[1], d1; rtol)
        @test isapprox(autodiff(Forward, logbeta, Const(n), Duplicated(x, one(x)))[1], d1; rtol)
        # Forward over Reverse, as a Hessian of a count likelihood takes it
        @test isapprox(autodiff(Forward, logbeta_reverse_x, Duplicated(x, one(x)), Const(n))[1], d2; rtol = rtol2)
        @test isapprox(autodiff(Forward, logbeta_reverse_y, Const(n), Duplicated(x, one(x)))[1], d2; rtol = rtol2)
    end

    r = exp(0.7)
    expected = r * (digamma(r) - digamma(r + 5)) + r^2 * (trigamma(r) - trigamma(r + 5))
    @test isapprox(only(Enzyme.jacobian(Forward, logbeta_count_gradient, [0.7])[1]), expected; rtol = 1.0e-10)

    # The coincident-pole branch with a constant integer argument
    @test autodiff(Reverse, logabsbeta_value, Active, Const(-2), Active(1.0))[1][2] ≈ -1.0
    @test autodiff(Reverse, logabsbeta_value, Active, Active(1.0), Const(-2))[1][1] ≈ -1.0
end

# For b > 8 the rule's partials come from a nested Forward derivative of loggammadiv. Two calls
# of logbeta with different activities emit two rule bodies that call that one derivative, as
# a beta-binomial log density does with logbeta(k + a, n - k + b) - logbeta(a, b). The
# derivative failed to link with `Symbols not found: [ fwddiffe2julia_loggammadiv_...wrap_... ]`
# (repair `imported_thunk_linkage`).
logbeta_two_activities(x) = logbeta(x[1], 20.0) + logbeta(x[2], x[3] + 10)

@testset "log beta in two activities in one derivative" begin
    x = [1.5, 2.0, 3.0]
    expected = [
        digamma(x[1]) - digamma(x[1] + 20),
        digamma(x[2]) - digamma(x[2] + x[3] + 10),
        digamma(x[3] + 10) - digamma(x[2] + x[3] + 10),
    ]
    @test Enzyme.gradient(Reverse, logbeta_two_activities, x)[1] ≈ expected rtol = 1.0e-12
    for i in 1:3
        dx = zeros(3)
        dx[i] = 1.0
        @test autodiff(Forward, logbeta_two_activities, Duplicated(x, dx))[1] ≈ expected[i] rtol = 1.0e-12
    end
end

end
