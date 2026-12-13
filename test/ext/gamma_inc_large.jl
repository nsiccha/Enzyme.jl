using Test
using Enzyme
using SpecialFunctions

gamma_large_p(a, x) = first(gamma_inc(a, x))
gamma_large_q(a, x) = last(gamma_inc(a, x))
gamma_large_p_ind(a, x, ind) = first(gamma_inc(a, x, ind))

# Independent convergent lower series, accumulated at 256-bit precision. Unlike
# a finite difference, it resolves derivatives in the tiny upper tail as well.
function gamma_large_reference(a, x)
    a, x = BigFloat(a), BigFloat(x)
    term = one(a)
    dterm = zero(a)
    total = one(a)
    dtotal = zero(a)
    for n in 1:1_000_000
        w = inv(a + n)
        ratio = x * w
        dterm = (dterm - term * w) * ratio
        term *= ratio
        total += term
        dtotal += dterm
        if abs(term) <= eps(a) * abs(total) && abs(dterm) <= eps(a) * abs(dtotal)
            factor = exp(a * log(x) - x - loggamma(a + 1))
            da = factor * total * (log(x) - digamma(a + 1) + dtotal / total)
            dx = exp((a - 1) * log(x) - x - loggamma(a))
            return Float64(da), Float64(dx)
        end
    end
    error("incomplete gamma reference series did not converge")
end

@testset "Incomplete gamma at large finite shapes" begin
    ext = Base.get_extension(Enzyme, :EnzymeSpecialFunctionsExt)
    @test ext !== nothing

    @testset "Independent reference, ordinary Reverse and Forward" begin
        for a in (2.0, 1000.0, 1.0e5, prevfloat(1.0e6), 1.0e6, 1.0e8)
            for z in (-10.0, -3.0, 0.0, 3.0, 10.0)
                x = a + z * sqrt(a)
                x > 0 || continue
                da, dx = setprecision(BigFloat, 256) do
                    gamma_large_reference(a, x)
                end
                partials = ext._gamma_inc_grad(a, x, gamma_inc(a, x)...)
                # The older series/continued-fraction path remains in use below
                # the asymptotic switch. Its shape error grows near that switch.
                shape_rtol = a < 1.0e6 ? 5.0e-10 : 2.0e-12
                @test isapprox(partials[1], da; rtol = shape_rtol, atol = 0)
                @test partials[2] == -partials[1]
                @test isapprox(partials[3], dx; rtol = 2.0e-12, atol = 0)
                rev = autodiff(Reverse, gamma_large_p, Active, Active(a), Active(x))[1]
                @test isapprox(rev[1], da; rtol = shape_rtol, atol = 0)
                @test isapprox(rev[2], dx; rtol = 2.0e-12, atol = 0)
                revq = autodiff(Reverse, gamma_large_q, Active, Active(a), Active(x))[1]
                @test revq[1] == -rev[1]
                @test revq[2] == -rev[2]
                fwd = autodiff(Forward, gamma_large_p, Duplicated(a, 1.0), Duplicated(x, 0.0))[1]
                @test isapprox(fwd, da; rtol = shape_rtol, atol = 0)
            end
        end
    end

    @testset "Huge shapes and representable neighboring inputs" begin
        # At a=x the shape and density expansions start with opposite 1/(12a)
        # corrections. Beyond 1e20 both corrections are below Float64 precision.
        for a in (1.0e12, 1.0e20, 1.0e100, 1.0e300, floatmax(Float64))
            leading = inv(sqrt(2 * pi)) / sqrt(a)
            da = -leading * (1 + inv(12 * a))
            dx = leading * (1 - inv(12 * a))
            # Supply finite primal values to isolate the rule from the primal's
            # separate DomainError at shapes above about 1e29.
            partials = ext._gamma_inc_grad(a, a, 0.5, 0.5)
            @test all(isfinite, partials)
            @test isapprox(partials[1], da; rtol = 8 * eps(), atol = 0)
            @test partials[2] == -partials[1]
            @test isapprox(partials[3], dx; rtol = 8 * eps(), atol = 0)
        end
        for a in (1.0e100, 1.0e300), x in (prevfloat(a), nextfloat(a), a / 2, 1.5 * a)
            @test ext._gamma_inc_grad(a, x, 0.0, 1.0) == (0.0, 0.0, 0.0)
        end
        for a in (2.0, 1.0e6, floatmax(Float64))
            @test ext._gamma_inc_grad(a, Inf, 1.0, 0.0) == (0.0, 0.0, 0.0)
        end
        for T in (Float32, Float64), a in (T(1.0e12), T(1.0e20))
            expected = inv(sqrt(2 * pi)) / sqrt(Float64(a))
            partials = ext._gamma_inc_grad(a, a, T(0.5), T(0.5))
            @test all(isfinite, partials)
            @test isapprox(partials[1], -expected * (1 + inv(12 * Float64(a))); rtol = 8 * eps(T), atol = 0)
            @test isapprox(partials[3], expected * (1 - inv(12 * Float64(a))); rtol = 8 * eps(T), atol = 0)
        end
        for a in (1.0e12, 1.0e20), ind in 0:2
            expected = -inv(sqrt(2 * pi)) / sqrt(a) * (1 + inv(12 * a))
            result = autodiff(Reverse, gamma_large_p_ind, Active, Active(a), Const(a), Const(ind))[1][1]
            @test isapprox(result, expected; rtol = 8 * eps(), atol = 0)
        end
    end
end
