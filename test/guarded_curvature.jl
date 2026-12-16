using Enzyme, Test

# On the taken path the two contributions to the adjoint of r cancel
# at r = 1. Its tangent is still nonzero.
function guarded_poisson(x)
    r = exp(x)
    return r > 0 ? log(r) - r : -Inf
end

function reversed_guard(x)
    r = exp(x)
    return r < 0 ? -Inf : log(r) - r
end

function selected_poisson(x)
    r = exp(x)
    return ifelse(r > 0, log(r) - r, -Inf)
end

function guarded_square(x)
    r = exp(x)
    return r > 0 ? -0.5 * (r - 1)^2 : -Inf
end

# Exercise the quotient in the log rule with a zero numerator at x = 1.
guarded_log_square(x) = x > 0 ? log(x)^2 : 0.0

score(f::F, x) where {F} = autodiff(Reverse, f, Active, Active(x))[1][1]
curvature(f::F, x) where {F} = only(autodiff(Forward, score, Const(f), Duplicated(x, one(x))))

@testset "Zero adjoint on a smooth guarded path" begin
    for f in (guarded_poisson, reversed_guard, selected_poisson, guarded_square)
        @test score(f, 0.0) == 0.0
        @test curvature(f, 0.0) == -1.0
    end
    for f in (guarded_poisson, reversed_guard, selected_poisson)
        x = 0.01
        @test score(f, x) ≈ 1 - exp(x)
        @test curvature(f, x) ≈ -exp(x)
    end
    @test score(guarded_log_square, 1.0) == 0.0
    @test curvature(guarded_log_square, 1.0) == 2.0
end

@testset "Discarded log at zero" begin
    for (f, x) in ((guarded_poisson, -1000.0), (selected_poisson, -1000.0), (guarded_log_square, 0.0))
        @test score(f, x) == 0.0
        @test curvature(f, x) == 0.0
    end
end
