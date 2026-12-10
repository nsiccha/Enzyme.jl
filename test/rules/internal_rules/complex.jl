using Enzyme
using Test

complex_unary_real(f::F, z) where {F} = real(f(z))
complex_unary_imag(f::F, z) where {F} = imag(f(z))
function complex_unary_store!(out, f::F, z) where {F}
    out[] = f(z)
    return nothing
end
complex_unary_branch(f::F, z, x) where {F} = real(f(z)) > 0 ? x * x : -x
complex_sincos_sin(z) = first(sincos(z))
complex_sincos_cos(z) = last(sincos(z))
complex_sincospi_sin(z) = first(sincospi(z))
complex_sincospi_cos(z) = last(sincospi(z))
function complex_sincospi_weighted(z)
    s, c = sincospi(z)
    return s + 2im * c
end

complex_dcos(z) = -sin(z)
complex_dtan(z) = inv(cos(z))^2
complex_dtanh(z) = inv(cosh(z))^2
complex_dsinpi(z) = pi * cospi(z)
complex_dcospi(z) = -pi * sinpi(z)
complex_dsincospi_weighted(z) = pi * (cospi(z) - 2im * sinpi(z))
# These inverse-function identities provide an independent oracle for the
# factored square roots used by the rules, including either side of a cut.
complex_dasin(z) = inv(cos(asin(z)))
complex_dacos(z) = -inv(sin(acos(z)))
complex_dasinh(z) = inv(cosh(asinh(z)))
complex_dacosh(z) = inv(sinh(acosh(z)))
complex_datan(z) = inv(1 + z * z)
complex_datanh(z) = inv(1 - z * z)
complex_dsec(z) = sec(z) * tan(z)
complex_dcsc(z) = -csc(z) * cot(z)
complex_dcot(z) = -csc(z)^2
complex_dsech(z) = -sech(z) * tanh(z)
complex_dcsch(z) = -csch(z) * coth(z)
complex_dcoth(z) = -csch(z)^2
complex_dsinc(z) = iszero(z) ? zero(z) : (cospi(z) - sinc(z)) / z

const COMPLEX_UNARY_CASES = (
    (exp, exp), (expm1, exp), (sin, cos), (cos, complex_dcos),
    (sinh, cosh), (cosh, sinh), (sinpi, complex_dsinpi), (cospi, complex_dcospi),
    (asin, complex_dasin), (acos, complex_dacos), (asinh, complex_dasinh),
    (acosh, complex_dacosh), (atan, complex_datan), (atanh, complex_datanh),
    (tan, complex_dtan), (tanh, complex_dtanh),
    (sec, complex_dsec), (csc, complex_dcsc), (cot, complex_dcot),
    (sech, complex_dsech), (csch, complex_dcsch), (coth, complex_dcoth),
    (sinc, complex_dsinc), (complex_sincos_sin, cos), (complex_sincos_cos, complex_dcos),
    (complex_sincospi_sin, complex_dsinpi), (complex_sincospi_cos, complex_dcospi),
    (complex_sincospi_weighted, complex_dsincospi_weighted),
)

@testset "complex elementary functions on the axes" begin
    for T in (Float32, Float64), (f, df) in COMPLEX_UNARY_CASES
        C = Complex{T}
        rtol, atol = T === Float32 ? (3.0e-5, 3.0e-6) : (1.0e-12, 1.0e-12)
        @testset "$T $f" begin
            for z in (
                    C(0.7, 0.0), C(0.7, -0.0), C(0.0, 0.6), C(-0.0, 0.6),
                    C(0.0, -0.6), C(-0.0, -0.6), C(2.0, 0.0), C(2.0, -0.0),
                    C(-2.0, 0.0), C(-2.0, -0.0), C(0.5, 0.6), C(1.5, -0.6),
                    C(0.7, 0.6), C(-0.7, -0.6),
                )
                d = df(z)
                tangent, primal = autodiff(ForwardWithPrimal, f, BatchDuplicated(z, (one(z), C(0, 1))))
                @test isequal(primal, f(z))
                @test isapprox(tangent[1], d; rtol, atol)
                @test isapprox(tangent[2], im * d; rtol, atol)
                dr = autodiff(Reverse, complex_unary_real, Active, Const(f), Active(z))[1][2]
                di = autodiff(Reverse, complex_unary_imag, Active, Const(f), Active(z))[1][2]
                @test isapprox(dr, conj(d); rtol, atol)
                @test isapprox(di, im * conj(d); rtol, atol)
            end
        end
    end
end

@testset "complex unary seeds and inactive returns" begin
    for T in (Float32, Float64), (f, df) in COMPLEX_UNARY_CASES
        C = Complex{T}
        z, seed = C(0.7, 0.6), C(0.3, -0.8)
        rtol, atol = T === Float32 ? (3.0e-5, 3.0e-6) : (1.0e-12, 1.0e-12)
        d = df(z)
        @test isapprox(autodiff(Forward, f, Duplicated(z, seed))[1], d * seed; rtol, atol)
        out = BatchDuplicated(Ref(zero(C)), (Ref(seed), Ref(-2seed)))
        result = autodiff(Reverse, complex_unary_store!, Const, out, Const(f), Active(z))[1][3]
        @test isequal(out.val[], f(z))
        @test isapprox(result[1], conj(d) * seed; rtol, atol)
        @test isapprox(result[2], conj(d) * (-2seed); rtol, atol)
        dz, dx = autodiff(Reverse, complex_unary_branch, Active, Const(f), Active(z), Active(T(2)))[1][2:3]
        @test iszero(dz)
        @test dx == (real(f(z)) > 0 ? T(4) : -one(T))
    end
end

@testset "Base primal values and signed zeros" begin
    for T in (Float32, Float64)
        C = Complex{T}
        for f in (exp, expm1, sin, cos, sinh, cosh, sinpi, cospi, asin, acos, asinh, acosh, atan, atanh, sincos, sincospi)
            for x in (T(0), -T(0), T(0.5), T(1), T(2), T(Inf), T(NaN)), y in (T(0), -T(0))
                for z in (C(x, y), C(y, x))
                    tangent, primal = autodiff(ForwardWithPrimal, f, Duplicated(z, one(z)))
                    @test isequal(primal, f(z))
                end
            end
        end
        # acos has a separate constant-valued branch at the origin.
        for z in (C(0, 0), C(-0.0, 0), C(0, -0.0), C(-0.0, -0.0))
            @test autodiff(Forward, acos, Duplicated(z, one(z)))[1] ≈ -one(z)
            @test autodiff(Reverse, complex_unary_real, Active, Const(acos), Active(z))[1][2] ≈ -one(z)
        end
    end
end
