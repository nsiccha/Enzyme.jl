using Enzyme, Test

complex_reciprocal(z) = 1 / z
complex_inverse_derivative(z) = -inv(z)^2
complex_sqrt_derivative(z) = inv(2 * sqrt(z))
complex_math_scaled(x, f, z) = f(z * x)
complex_math_real_scaled(x, f, z) = real(f(z * x))
complex_math_component(x, y, f, component) = component(f(complex(x, y)))

# Keep the inverse in a runtime branch, as in Base._cpow, without calling ^ or
# _cpow: a custom rule for complex powers must not hide this native lowering.
function complex_inverse_branch(h, n)
    z = cis(h)
    w = n < 0 ? Base.power_by_squaring(inv(z), -n) : Base.power_by_squaring(z, n)
    return imag(w)
end

@testset "Complex math calling conventions" begin
    for T in (Float32, Float64)
        z = Complex{T}(0.7, -0.4)
        x = T(1.3)
        for (f, df) in ((inv, complex_inverse_derivative), (complex_reciprocal, complex_inverse_derivative), (sqrt, complex_sqrt_derivative))
            @testset "$T $f" begin
                # Direct complex input, including the primal returned by AD.
                fwd = autodiff(ForwardWithPrimal, f, Duplicated, Duplicated(z, one(z)))
                @test fwd[1] ≈ df(z)
                @test fwd[2] ≈ f(z)
                rev = autodiff(ReverseHolomorphicWithPrimal, f, Active, Active(z))
                @test rev[1][1] ≈ df(z)
                @test rev[2] ≈ f(z)

                # Two independent real directions through the same lowering.
                batched = autodiff(Forward, f, BatchDuplicated(z, (one(z), complex(zero(T), one(T)))))
                @test batched[1][1] ≈ df(z)
                @test batched[1][2] ≈ im * df(z)

                # The complex argument is constructed within differentiated code.
                scaled = autodiff(Forward, complex_math_scaled, Duplicated(x, one(x)), Const(f), Const(z))
                @test scaled[1] ≈ df(z * x) * z
                scaled_re = autodiff(Reverse, complex_math_real_scaled, Active, Active(x), Const(f), Const(z))
                @test scaled_re[1][1] ≈ real(df(z * x) * z)

                for component in (real, imag)
                    a, b = T(1.5), T(0.5)
                    dz = df(complex(a, b))
                    fwd_re = autodiff(ForwardWithPrimal, complex_math_component, Duplicated(a, one(a)), Const(b), Const(f), Const(component))
                    fwd_im = autodiff(Forward, complex_math_component, Const(a), Duplicated(b, one(b)), Const(f), Const(component))
                    rev_components = autodiff(ReverseWithPrimal, complex_math_component, Active, Active(a), Active(b), Const(f), Const(component))
                    @test fwd_re[1] ≈ component(dz)
                    @test fwd_re[2] ≈ component(f(complex(a, b)))
                    @test fwd_im[1] ≈ component(im * dz)
                    @test rev_components[1][1] ≈ component(dz)
                    @test rev_components[1][2] ≈ component(im * dz)
                    @test rev_components[2] ≈ component(f(complex(a, b)))
                end
            end
        end
    end
end

@testset "Forward through a conditional complex inverse" begin
    for T in (Float32, Float64), n in (-3, -1, 0, 2, 3)
        h = T(0.1)
        expected = n * cos(n * h)
        fwd = autodiff(ForwardWithPrimal, complex_inverse_branch, Duplicated(h, one(h)), Const(n))
        rev = autodiff(ReverseWithPrimal, complex_inverse_branch, Active, Active(h), Const(n))
        @test fwd[1] ≈ expected
        @test fwd[2] ≈ complex_inverse_branch(h, n)
        @test rev[1][1] ≈ expected
        @test rev[2] ≈ complex_inverse_branch(h, n)
    end
end
