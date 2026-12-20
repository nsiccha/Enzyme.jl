using Enzyme, Test

# A product read by several uses, each behind its own guard. The uses' common
# dominator runs on every path, but an infinite factor skips all of them. Its
# zero adjoint must not multiply that factor in ordinary Reverse.
@noinline upper_tail(t) = exp(-t)
@noinline lower_tail(t) = log1p(t)
@noinline zero_weight(t) = 0.0 * t

function two_guards(x, b, left)
    z = x * b
    s = if left
        b < 1.0e300 ? upper_tail(z) : 0.0
    else
        b != Inf ? lower_tail(z) : 0.0
    end
    return s + x
end

# The arms of a truncated log density summed over observations. With an
# infinite upper bound no iteration reads `hi`, which two arms can read.
function truncated_sum(mu, lower, upper, y)
    rate = 1 / mu
    total = 0.0
    for v in y
        hi = upper * rate
        lo = lower * rate
        mass = if lower == -Inf
            upper == Inf ? 0.0 : log1p(-upper_tail(hi))
        elseif upper == Inf
            -lo
        else
            log(upper_tail(lo) - upper_tail(hi))
        end
        total += log(v * rate * rate) - v * rate - mass
    end
    return total
end

# Both arms read the product, so every path uses it: an ordinary zero adjoint
# still follows IEEE arithmetic, as without any guard.
both_read(x, b, left) = left ? zero_weight(x * b) : upper_tail(x * b)

central(f, x; h = 1.0e-6) = (f(x + h) - f(x - h)) / 2h

@testset "One path bypasses several guarded uses" begin
    for left in (true, false)
        @test autodiff(Reverse, two_guards, Active, Active(1.0), Const(Inf), Const(left))[1][1] == 1.0
        for b in (0.5, 2.0)
            dx = autodiff(Reverse, two_guards, Active, Active(0.3), Const(b), Const(left))[1][1]
            @test dx ≈ autodiff(Forward, two_guards, Duplicated(0.3, 1.0), Const(b), Const(left))[1]
        end
    end

    y = [0.3, 1.2, 4.1, 0.8]
    @testset "bounds ($lower, $upper)" for (lower, upper) in ((0.1, Inf), (-Inf, Inf), (0.1, 5.0), (-Inf, 5.0))
        dmu = autodiff(Reverse, truncated_sum, Active, Active(1.3), Const(lower), Const(upper), Const(y))[1][1]
        @test isfinite(dmu)
        @test dmu ≈ autodiff(Forward, truncated_sum, Duplicated(1.3, 1.0), Const(lower), Const(upper), Const(y))[1]
        @test dmu ≈ central(mu -> truncated_sum(mu, lower, upper, y), 1.3) rtol = 1.0e-7
    end

    @test isnan(autodiff(Reverse, both_read, Active, Active(1.0), Const(Inf), Const(true))[1][1])
    strong = Enzyme.set_strong_zero(Reverse)
    @test autodiff(strong, both_read, Active, Active(1.0), Const(Inf), Const(true))[1][1] == 0.0
    @test autodiff(Reverse, both_read, Active, Active(0.5), Const(2.0), Const(false))[1][1] ≈ -2 * exp(-1.0)
end
