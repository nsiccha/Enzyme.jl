module FFTAIntegrationTests

using Enzyme, AbstractFFTs, FFTA, LinearAlgebra, Test

transform(f, x, n) = f(x, n)
loss(f, x, w, n) = real(dot(w, transform(f, x, n)))
function fft_gradient(f, x, w, n; seed = zero(x))
    dx = copy(seed)
    autodiff(Reverse, Const(loss), Active, Const(f), Duplicated(x, dx), Const(w), Const(n))
    return dx
end

function reference_gradient(w, n)
    result = Vector{ComplexF64}(undef, n ÷ 2 + 1)
    for j in 0:(n ÷ 2)
        value = 0.0 + 0.0im
        for k in 0:(n - 1)
            angle = 2 * k * j / n
            value += Float64(w[k + 1]) * complex(cospi(angle), -sinpi(angle))
        end
        factor = j == 0 || (iseven(n) && j == n ÷ 2) ? 1 : 2
        result[j + 1] = (factor / n) * value
    end
    return result
end

println("Julia ", VERSION, " native=", Enzyme.dogfood_libenzyme())
@testset "Ordinary irfft reverse, reported sizes and precisions" begin
    for T in (Float32, Float64), n in (1, 2, 7, 8, 17, 64, 97, 250)
        x = Complex{T}[complex(T(sin(i)), T(cos(2i))) for i in 1:(n ÷ 2 + 1)]
        original = copy(x)
        w = T[cos(i) for i in 1:n]
        expected = reference_gradient(w, n)
        dx = fft_gradient(irfft, x, w, n)
        @test dx ≈ expected rtol = 500eps(T) atol = 500eps(T)
        @test dx ≈ fft_gradient(brfft, x, w, n) ./ T(n) rtol = 50eps(T) atol = 50eps(T)
        direction = x ./ T(3)
        @test real(dot(dx, direction)) ≈ loss(irfft, direction, w, n) rtol = 100eps(T) atol = 100eps(T)
        seed = fill(Complex{T}(T(0.25), T(-0.5)), length(x))
        @test fft_gradient(irfft, x, w, n; seed) ≈ seed .+ dx rtol = 50eps(T) atol = 50eps(T)
        @test x == original
        println("IRFFT_CASE_PASSED T=", T, " n=", n)
    end
end
println("IRFFT_MATRIX_PASSED")

end
