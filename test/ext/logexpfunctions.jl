using Enzyme, Test, LogExpFunctions

xlogydiff(x) = xlogy(x[1], 23.0)

scaled(f, x, y, c) = c * f(x, y)

function sum_products(f, x, y)
    s = 0.0
    for i in eachindex(x, y)
        s += f(x[i], y[i])
    end
    return s
end

# The log density of Beta(a, b) at p, without its normalizing constant.
beta_kernel(a, b, p) = xlogy(a - 1, p) + xlog1py(b - 1, -p)

@testset "LogExpFunctions" begin

    x = [0.0]

    grad_forward = Enzyme.gradient(Enzyme.Forward, xlogydiff, x)
    grad_reverse = Enzyme.gradient(Enzyme.Reverse, xlogydiff, x)

    @test grad_forward[1] ≈ [log(23.0)]
    @test grad_reverse[1] ≈ [log(23.0)]

    # Each function with its slopes by x and y, for finite slopes.
    products = (
        (xlogy, (x, y) -> log(y), (x, y) -> x / y),
        (xlog1py, (x, y) -> log1p(y), (x, y) -> x / (1 + y)),
        (xexpy, (x, y) -> exp(y), (x, y) -> x * exp(y)),
    )

    @testset "$f(::$X, ::$Y) at x = $x0" for (f, slope_x, slope_y) in products,
            (X, Y) in (
                (Float64, Float64), (Float32, Float32), (Float16, Float16),
                (Float64, Float32), (Float32, Float64),
            ),
            x0 in (0.0, 0.5, -1.5)

        x, y = X(x0), Y(0.25)
        dx, dy = slope_x(x, y), slope_y(x, y)
        # Mixed types round to the shorter one at different steps.
        rtol = max(Base.rtoldefault(X), Base.rtoldefault(Y))

        (rx, ry), value = autodiff(ReverseWithPrimal, f, Active, Active(x), Active(y))
        @test value === f(x, y)
        @test rx isa X
        @test rx ≈ X(dx) rtol = rtol
        @test ry isa Y
        @test ry ≈ Y(dy) rtol = rtol
        @test autodiff(Reverse, f, Active, Active(x), Const(y))[1][1] ≈ X(dx) rtol = rtol
        @test autodiff(Reverse, f, Active, Const(x), Active(y))[1][2] ≈ Y(dy) rtol = rtol

        @test autodiff(Forward, f, Duplicated(x, one(X)), Const(y))[1] ≈ dx rtol = rtol
        @test autodiff(Forward, f, Const(x), Duplicated(y, one(Y)))[1] ≈ dy rtol = rtol
        @test autodiff(Forward, f, Duplicated(x, X(2)), Duplicated(y, Y(3)))[1] ≈ 2 * dx + 3 * dy rtol = rtol
        batch = autodiff(
            Forward, f, BatchDuplicated(x, (one(X), zero(X))), BatchDuplicated(y, (zero(Y), one(Y))),
        )[1]
        @test batch[1] ≈ dx rtol = rtol
        @test batch[2] ≈ dy rtol = rtol
    end

    @testset "$f with an integer y" for (f, slope_x, _) in products, x in (0.0, 0.5)
        @test autodiff(Reverse, f, Active, Active(x), Const(3))[1][1] ≈ slope_x(x, 3)
        @test autodiff(Forward, f, Duplicated(x, 1.0), Const(3))[1] ≈ slope_x(x, 3)
    end

    @testset "Where the other factor is infinite" begin
        slopes(mode, f, x, y) = autodiff(mode, f, Active, Active(x), Active(y))[1]
        @test slopes(Reverse, xlogy, 0.0, 0.0) == (-Inf, 0.0)
        @test slopes(Reverse, xlog1py, 0.0, -1.0) == (-Inf, 0.0)
        @test slopes(Reverse, xexpy, 0.0, 800.0) == (Inf, 0.0)
        @test slopes(Reverse, xexpy, 0.0, -Inf) == (0.0, 0.0)
        @test slopes(Reverse, xexpy, 1.0, -Inf) == (0.0, 0.0)

        # A result that is not used has no slope.
        for mode in (Reverse, Enzyme.set_strong_zero(Reverse)),
                (f, x, y) in (
                    (xlogy, 0.0, 0.0), (xlogy, 1.0, 0.0), (xlog1py, 0.0, -1.0),
                    (xlog1py, 1.0, -1.0), (xexpy, 1.0, Inf),
                )

            unused = autodiff(mode, scaled, Active, Const(f), Active(x), Active(y), Const(0.0))[1]
            @test unused[2:3] == (0.0, 0.0)
        end
    end

    @testset "xlogx" begin
        for x in (0.5, 2.0f0, Float16(0.25))
            @test autodiff(Reverse, xlogx, Active, Active(x))[1][1] ≈ log(x) + 1
            @test autodiff(Forward, xlogx, Duplicated(x, one(x)))[1] ≈ log(x) + 1
        end
        @test autodiff(Reverse, xlogx, Active, Active(0.0))[1][1] == -Inf
        @test autodiff(Forward, xlogx, Duplicated(0.0, 1.0))[1] == -Inf
        @test autodiff(Forward, xlogx, Duplicated(0.0, 0.0))[1] == 0.0
    end

    @testset "Sums over arrays with $f" for (f, slope_x, slope_y) in products
        x = [0.0, 0.5, 0.0, 2.0, -1.0]
        y = [0.25, 0.5, 0.75, 1.0, 1.25]
        dx, dy = zero(x), zero(y)
        autodiff(Reverse, sum_products, Active, Const(f), Duplicated(x, dx), Duplicated(y, dy))
        @test dx ≈ slope_x.(x, y)
        @test dy ≈ slope_y.(x, y)
    end

    @testset "Beta log density at shapes of 1" begin
        for a in (1.0, 2.0), b in (1.0, 0.5), p in (0.25, 0.9)
            da, db, dp = autodiff(Reverse, beta_kernel, Active, Active(a), Active(b), Active(p))[1]
            @test da ≈ log(p)
            @test db ≈ log1p(-p)
            @test dp ≈ (a - 1) / p - (b - 1) / (1 - p)
        end
    end
end
