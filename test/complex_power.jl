using Enzyme, Test

struct PhasePower{T}
    exponent::T
end
(f::PhasePower)(h) = imag(cis(h)^f.exponent)
complex_power_real(z, p) = real(z^p)
complex_power_imag(z, p) = imag(z^p)
complex_power_project(x::Real, d) = oftype(x, real(d))
complex_power_project(x::Complex, d) = oftype(x, d)
function complex_power_store!(out, z, p)
    out[] = z^p
    return nothing
end

@testset "complex power" begin
    @testset "zero phase" begin
        for T in (Float32, Float64), k in (0, 1, 2, 3, 0.5, 4.5, -1, -2.5)
            p = T(k)
            for h in (zero(T), -zero(T), T(0.1), T(-0.1))
                f = PhasePower(p)
                @test only(Enzyme.gradient(Reverse, f, h)) ≈ p * cos(p * h)
                @test only(autodiff(Forward, f, Duplicated(h, one(T)))) ≈ p * cos(p * h)
            end
        end
    end
    @testset "base and exponent partials" begin
        for T in (Float32, Float64)
            C = Complex{T}
            for (z, p) in (
                    (C(2, 0), T(3)), (C(0.5, -0.0), T(0.5)),
                    (C(1.5, 0.7), T(2)), (C(1.5, -0.7), T(-1.5)),
                    (C(2, 0), C(3, 0)), (C(0.5, -0.0), C(0.5, -0.0)),
                    (C(1.5, 0.7), C(2, 0)), (C(-1.5, 0.7), C(0.3, -0.2)),
                    (T(2), C(3, 0)), (T(0.5), C(0.5, 0)), (T(2), C(1.2, 0.7)),
                )
                value = z^p
                px = p * exp((p - one(p)) * log(complex(z)))
                py = value * log(complex(z))
                for (f, seed) in ((complex_power_real, one(C)), (complex_power_imag, C(0, 1)))
                    expected_x = complex_power_project(z, seed * conj(px))
                    expected_y = complex_power_project(p, seed * conj(py))
                    gx, gy = autodiff(Reverse, f, Active(z), Active(p))[1]
                    @test gx ≈ expected_x
                    @test gy ≈ expected_y
                    @test autodiff(Reverse, f, Active(z), Const(p))[1][1] ≈ expected_x
                    @test autodiff(Reverse, f, Const(z), Active(p))[1][2] ≈ expected_y
                end
                dz = complex_power_project(z, C(0.3, -0.4))
                dp = complex_power_project(p, C(-0.2, 0.6))
                tangent, primal = autodiff(ForwardWithPrimal, ^, Duplicated(z, dz), Duplicated(p, dp))
                @test tangent ≈ px * dz + py * dp
                @test isequal(primal, value)
                tangents = only(autodiff(Forward, ^, BatchDuplicated(z, (dz, zero(z))), BatchDuplicated(p, (zero(p), dp))))
                @test tangents[1] ≈ px * dz
                @test tangents[2] ≈ py * dp
                out = BatchDuplicated(Ref(zero(C)), (Ref(one(C)), Ref(C(0, 1))))
                gx, gy = autodiff(Reverse, complex_power_store!, out, Active(z), Active(p))[1][2:3]
                @test gx[1] ≈ complex_power_project(z, conj(px))
                @test gx[2] ≈ complex_power_project(z, C(0, 1) * conj(px))
                @test gy[1] ≈ complex_power_project(p, conj(py))
                @test gy[2] ≈ complex_power_project(p, C(0, 1) * conj(py))
                @test isequal(out.val[], value)
            end
        end
    end
end

complex_power_zero_loss(z, p) = 0.0 * real(z^p)
complex_power_guard(z, p) = iszero(imag(z^p)) ? real(z) : real(z) + 1

@testset "complex power edge cases" begin
    @testset "zero base and constant integer powers" begin
        for T in (Float32, Float64), k in (0, 1, 2, 3)
            z, p = complex(zero(T)), T(k)
            px = k == 1 ? one(z) : zero(z)
            @test only(autodiff(Forward, ^, Duplicated(z, one(z)), Const(p))) == px
            @test only(autodiff(Forward, ^, Duplicated(z, complex(zero(T), one(T))), Const(p))) == im * px
            @test autodiff(Reverse, complex_power_real, Active(z), Const(p))[1][1] == px
            @test autodiff(Reverse, complex_power_imag, Active(z), Const(p))[1][1] == im * px
            if k > 0
                @test autodiff(Reverse, complex_power_real, Const(z), Active(p))[1][2] == 0
                @test only(autodiff(Forward, ^, Const(z), Duplicated(p, one(p)))) == 0
            end
        end
    end
    @testset "zero exponent still has an exponent derivative" begin
        for z in (2.0 + 0im, 2.0 - 0im, 1.3 + 0.7im), p in (0.0, 0.0 + 0im)
            value = z^p
            @test autodiff(Reverse, complex_power_real, Active(z), Const(p))[1][1] == 0
            @test autodiff(Reverse, complex_power_imag, Active(z), Const(p))[1][1] == 0
            @test autodiff(Reverse, complex_power_real, Const(z), Active(p))[1][2] ≈ complex_power_project(p, conj(log(z)))
            dy, primal = autodiff(ForwardWithPrimal, ^, Const(z), Duplicated(p, one(p)))
            @test dy ≈ log(z)
            @test isequal(primal, value)
        end
    end
    @testset "negative real base and signed branch values" begin
        for z in (complex(-2.0, 0.0), complex(-2.0, -0.0)), p in (0.5, 2.0, 3.0, -2.0, 2.0 + 0.0im)
            px = p * z^(p - one(p)); py = z^p * log(z)
            for (f, seed) in ((complex_power_real, 1.0 + 0im), (complex_power_imag, 1.0im))
                gx, gy = autodiff(Reverse, f, Active(z), Active(p))[1]
                @test gx ≈ seed * conj(px)
                @test gy ≈ complex_power_project(p, seed * conj(py))
            end
            dz, primal = autodiff(ForwardWithPrimal, ^, Duplicated(z, 1.0 + 0im), Const(p))
            @test dz ≈ px
            @test isequal(primal, z^p)
        end
    end
    @testset "mixed precision promotion" begin
        for (z, p) in ((ComplexF32(1.3, 0.7), 2.0), (1.3f0, 2.0 + 0im), (1.3 + 0.7im, 2.0f0))
            zx, py = promote(z, p)
            px = py * zx^(py - one(py)); pp = zx^py * log(zx)
            gx, gy = autodiff(Reverse, complex_power_real, Active(z), Active(p))[1]
            @test gx ≈ complex_power_project(z, conj(px))
            @test gy ≈ complex_power_project(p, conj(pp))
            @test typeof(gx) === typeof(z)
            @test typeof(gy) === typeof(p)
        end
    end
    @testset "strong zero and inactive result" begin
        @test only(autodiff(Enzyme.set_strong_zero(Forward), ^, Duplicated(0.0 + 0im, 0.0 + 0im), Const(0.5))) == 0
        @test autodiff(Enzyme.set_strong_zero(Reverse), complex_power_zero_loss, Active(0.0 + 0im), Const(0.5))[1][1] == 0
        @test autodiff(Reverse, complex_power_guard, Active(2.0 + 0im), Const(3.0))[1][1] == 1
    end
end
