# Backend-only acceptance probe for the FFT provider loaded by FourierTools.
# No RK functions, activity annotations, custom rules, or finite differences.
# Run in an environment containing FFTW and matching Enzyme/EnzymeCore dogfood.
using FFTW, Enzyme, Test

println("Julia ", VERSION, " commit ", Base.GIT_VERSION_INFO.commit_short)
println("Enzyme source: ", pathof(Enzyme))
println("Enzyme native build: ", Enzyme.dogfood_libenzyme())

norm_loss(x) = sum(abs2, x)
fft_loss(x) = sum(abs2, fft(x))

@testset "ordinary reverse through the FFTW provider" begin
    for x in ([0.2, -0.5, 1.2], ComplexF64[0.2 + 0.1im, -0.5 + 0.7im, 1.2 - 0.1im])
        # A non-FFT positive control validates the AD API and conventions.
        @test only(Enzyme.gradient(Enzyme.Reverse, norm_loss, x)) ≈ 2 .* x
        println("selected FFT plan: ", typeof(plan_fft(x)))
        # Parseval gives an independent value and gradient reference.
        @test fft_loss(x) ≈ length(x) * norm_loss(x)
        @test only(Enzyme.gradient(Enzyme.Reverse, fft_loss, x)) ≈ 2length(x) .* x
        p = plan_fft(x)
        planned_loss = y -> sum(abs2, p * y)
        @test planned_loss(x) ≈ length(x) * norm_loss(x)
        @test only(Enzyme.gradient(Enzyme.Reverse, planned_loss, x)) ≈ 2length(x) .* x
    end
end

using FFTW, Enzyme, Test, LinearAlgebra

struct FFTLoss{F, D, W}
    transform::F
    dims::D
    weights::W
end
(f::FFTLoss)(x) = real(dot(f.weights, f.transform(x, f.dims)))
struct FFTPlanLoss{P, W}
    plan::P
    weights::W
end
(f::FFTPlanLoss)(x) = real(dot(f.weights, f.plan * x))
struct FFTInplaceLoss{F, D, W}
    transform::F
    dims::D
    weights::W
end
function (f::FFTInplaceLoss)(x)
    y = copy(x)
    f.transform(y, f.dims)
    return real(dot(f.weights, y)) + sum(abs2, x)
end
struct FFTMulLoss{P, W}
    plan::P
    weights::W
end
function (f::FFTMulLoss)(x)
    y = similar(x)
    mul!(y, f.plan, x)
    return real(dot(f.weights, y)) + sum(abs2, x)
end
@testset "FFTW complex DFT reverse and forward" begin
    for T in (Float32, Float64), (shape, dims) in (((5,), (1,)), ((6,), (1,)), ((1,), (1,)), ((3, 4), (1,)), ((3, 4), (2,)), ((3, 4), (1, 2)))
        x = reshape(Complex{T}.(sin.(1:prod(shape)), cos.(1:prod(shape))), shape)
        w = reverse(x)
        direction = x .* T(0.3)
        for (f, pf, fi, adj) in ((fft, plan_fft, fft!, bfft), (bfft, plan_bfft, bfft!, fft), (ifft, plan_ifft, ifft!, fft))
            expected = adj(w, dims)
            if f === ifft
                expected ./= prod(size(x, d) for d in dims)
            end
            loss = FFTLoss(f, dims, w)
            @test only(Enzyme.gradient(Reverse, loss, x)) ≈ expected
            @test only(Enzyme.autodiff(Forward, loss, Duplicated(x, direction))) ≈ real(dot(expected, direction))
            p = pf(x, dims)
            @test only(Enzyme.gradient(Reverse, FFTPlanLoss(p, w), x)) ≈ expected
            @test only(Enzyme.gradient(Reverse, FFTInplaceLoss(fi, dims, w), x)) ≈ expected + 2x
            @test only(Enzyme.gradient(Reverse, FFTMulLoss(p, w), x)) ≈ expected + 2x
        end
    end
end

@testset "FFTW mutation, strides and batched seeds" begin
    for T in (Float32, Float64)
        x = Complex{T}[0.2 + 0.1im, -0.5 + 0.7im, 1.2 - 0.1im, 0.3 - 0.2im, -0.6 - 0.1im]
        w = reverse(x)
        expected = bfft(w)
        # Batch modes must process every independent shadow.
        loss = FFTLoss(fft, 1, w)
        directions = (copy(x), 2x)
        tangent = Enzyme.autodiff(Forward, Const(loss), BatchDuplicated(x, directions))[1]
        @test tangent[1] ≈ real(dot(expected, x))
        @test tangent[2] ≈ 2real(dot(expected, x))
        dx1 = zero(x)
        dx2 = zero(x)
        arg = BatchDuplicated(copy(x), (dx1, dx2))
        mode = ReverseSplitWidth(ReverseSplitWithPrimal, Val(2))
        fwd, rev = autodiff_thunk(mode, Const{typeof(loss)}, Active, typeof(arg))
        tape, value, _ = fwd(Const(loss), arg)
        rev(Const(loss), arg, (one(T), T(2)), tape)
        @test dx1 ≈ expected
        @test dx2 ≈ 2expected
        # Strided primal and shadow arrays keep unused parent elements unchanged.
        parent = repeat(x; inner = 2)
        vx = view(parent, 1:2:length(parent))
        dp = zeros(Complex{T}, length(parent))
        vdx = view(dp, 1:2:length(parent))
        plan = plan_fft(vx; flags = FFTW.ESTIMATE | FFTW.UNALIGNED)
        planned = FFTPlanLoss(plan, w)
        autodiff(Reverse, Const(planned), Active, Duplicated(vx, vdx))
        @test vdx ≈ expected
        @test parent == repeat(x; inner = 2)
        @test all(iszero, dp[2:2:end])
        # Empty and singleton transform regions, and real-input conversion.
        for dims in ((), (1,)), f in (fft, bfft, ifft)
            isempty(dims) && f === ifft && continue
            v = real.(x)
            target = dims == () ? w : (f === fft ? bfft(w) : f === bfft ? fft(w) : fft(w) / length(w))
            @test only(Enzyme.gradient(Reverse, FFTLoss(f, dims, w), v)) ≈ real.(target)
        end
    end
end
