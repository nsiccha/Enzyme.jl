using Enzyme, Test

# `exp10(::Float32)` reaches libEnzyme as the libm call `exp10f`. Before LLVM 18 (Julia
# 1.10) there is no `llvm.exp10` intrinsic, and the `exp10` call pattern named only the
# `double` function, so `exp10f` had no derivative rule: Enzyme differentiated Base's
# implementation instead, which builds 2^N by shifting an integer into the exponent bits
# of a float, and compilation failed with `IllegalTypeAnalysisException`.
# `exp10(::ComplexF32)` calls the real method, so it failed the same way.

exp10_re(x, y) = real(exp10(complex(x, y)))
exp10_im(x, y) = imag(exp10(complex(x, y)))

@testset "exp10 in $T" for T in (Float32, Float64)
    # The points include a subnormal Float32 result (Base scales it in two steps) and
    # one near the top of the range whose derivative is still finite.
    @testset "x = $x" for x in T.((0.7, -1.3, 0.0, 2.0, -40.0, 38.0))
        d = log(T(10)) * exp10(x)
        dx = autodiff(Forward, exp10, Duplicated(x, one(T)))[1]
        @test dx isa T
        @test dx ≈ d
        dy, y = autodiff(ForwardWithPrimal, exp10, Duplicated(x, T(3)))
        @test y == exp10(x)
        @test dy ≈ 3 * d
        rx = autodiff(Reverse, exp10, Active, Active(x))[1][1]
        @test rx isa T
        @test rx ≈ d
    end

    @testset "z = $z" for z in Complex{T}.((0.7 + 0.6im, 0.0 + 0.6im, 1.5 + 0.0im, -0.5 - 1.2im))
        d = log(T(10)) * exp10(z)
        dz = autodiff(Forward, exp10, Duplicated(z, one(z)))[1]
        @test dz isa Complex{T}
        @test dz ≈ d
        @test autodiff(Forward, exp10, Duplicated(z, im * one(z)))[1] ≈ im * d
        # d real(f) / d(x, y) = (real(f'), -imag(f')); d imag(f) / d(x, y) = (imag(f'), real(f'))
        x, y = reim(z)
        rre = autodiff(Reverse, exp10_re, Active, Active(x), Active(y))[1]
        rim = autodiff(Reverse, exp10_im, Active, Active(x), Active(y))[1]
        @test rre[1] isa T
        @test complex(rre[1], -rre[2]) ≈ d
        @test complex(rim[2], rim[1]) ≈ d
    end
end
