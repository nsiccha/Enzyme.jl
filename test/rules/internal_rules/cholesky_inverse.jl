using Enzyme
using EnzymeTestUtils
using LinearAlgebra
using Random
using Test

# LAPACK's potri inverts a Hermitian positive-definite matrix from its Cholesky factor:
# `inv` and `inv!` of a dense `Cholesky` call it. Enzyme had no derivative for it in either
# mode, so every gradient through such an inverse raised `EnzymeNoDerivativeError`, also
# when the matrix was constant.

potri_out(uplo, F) = LAPACK.potri!(uplo, copy(F))

# A matrix whose uplo triangle holds the Cholesky factor of a random positive-definite
# matrix, and whose other triangle holds values of its own, which potri! leaves unchanged.
function potri_factor(T, n, uplo, rng)
    B = randn(rng, T, n, n)
    L = Matrix(cholesky(Hermitian(B * B' + n * I, :L)).L)
    F = randn(rng, T, n, n)
    for j in 1:n, i in 1:n
        if uplo == 'L' && i >= j
            F[i, j] = L[i, j]
        elseif uplo == 'U' && i <= j
            F[i, j] = conj(L[j, i])
        end
    end
    return F
end

const ACTIVITIES = (Const, Duplicated, BatchDuplicated)

@testset "potri! rules ($T, uplo=$uplo)" for T in (Float32, Float64), uplo in ('L', 'U')
    F = potri_factor(T, 4, uplo, Xoshiro(1))
    tol = T === Float32 ? (atol = 1.0e-3, rtol = 1.0e-3) : (atol = 1.0e-8, rtol = 1.0e-8)
    @testset "$Tret, F $TF" for Tret in ACTIVITIES, TF in ACTIVITIES
        are_activities_compatible(Tret, TF) || continue
        test_forward(potri_out, Tret, (uplo, Const), (F, TF); tol...)
        test_reverse(potri_out, Tret, (uplo, Const), (F, TF); tol...)
    end
end

# For a complex factor the rules differentiate (F Fᴴ)⁻¹ with a real diagonal, which a
# Cholesky factor has. LAPACK's zpotri also responds to an imaginary part of that
# diagonal, so the finite differences below perturb every real coordinate but that one.
potri_loss(uplo, F, seed) = real(dot(seed, LAPACK.potri!(uplo, copy(F))))

# Central differences of potri_loss and potri_out in the coordinate `direction` of entry i.
function potri_central(uplo, F, i, direction, h)
    plus = copy(F)
    plus[i] += h * direction
    minus = copy(F)
    minus[i] -= h * direction
    return (potri_out(uplo, plus) - potri_out(uplo, minus)) / (2h)
end

@testset "Complex potri! ($T, uplo=$uplo)" for T in (ComplexF32, ComplexF64), uplo in ('L', 'U')
    rng = Xoshiro(2)
    n = 4
    F = potri_factor(T, n, uplo, rng)
    h = T === ComplexF32 ? 1.0f-2 : 1.0e-6
    atol = T === ComplexF32 ? 2.0e-3 : 1.0e-8
    imaginary_diagonal(i, direction) = direction == im && i in diagind(F)
    seed = randn(rng, T, n, n)

    # Reverse, and a batch of two lanes, which get the same gradient.
    dF = zero(F)
    autodiff(Reverse, potri_loss, Active, Const(uplo), Duplicated(copy(F), dF), Const(seed))
    for i in eachindex(F), direction in (1, im)
        imaginary_diagonal(i, direction) && continue
        expected = real(dot(seed, potri_central(uplo, F, i, direction, h)))
        @test isapprox(real(conj(dF[i]) * direction), expected; atol)
    end
    @test all(iszero ∘ imag, dF[diagind(F)])
    batch = (zero(F), zero(F))
    autodiff(Reverse, potri_loss, Active, Const(uplo), BatchDuplicated(copy(F), batch), Const(seed))
    @test batch[1] ≈ dF
    @test batch[2] ≈ dF

    # Forward, one tangent and a batch of two, each with a real diagonal.
    tangents = (randn(rng, T, n, n), randn(rng, T, n, n))
    for t in tangents, j in 1:n
        t[j, j] = real(t[j, j])
    end
    for t in tangents
        expected = zero(F)
        for i in eachindex(F), direction in (1, im)
            imaginary_diagonal(i, direction) && continue
            expected .+= potri_central(uplo, F, i, direction, h) .* real(conj(direction) * t[i])
        end
        got = autodiff(Forward, potri_out, Const(uplo), Duplicated(copy(F), copy(t)))[1]
        @test isapprox(got, expected; atol = 10atol)
    end
    got = autodiff(Forward, potri_out, Const(uplo), BatchDuplicated(copy(F), map(copy, tangents)))[1]
    single = map(t -> autodiff(Forward, potri_out, Const(uplo), Duplicated(copy(F), copy(t)))[1], tangents)
    @test all(map(≈, Tuple(got), single))
end

# The reported failure: the log density of a normal distribution with an active mean and a
# constant dense covariance, whose precision matrix comes from an inverse through the
# Cholesky factor. FastCholesky's `cholinv`, which ExponentialFamily's
# `MvNormalMeanCovariance` uses, copies the covariance, factors the copy in Julia and calls
# `LinearAlgebra.inv!`.
function loop_cholesky!(A)
    n = size(A, 1)
    @inbounds for col in 1:n
        for k in 1:(col - 1)
            A[col, col] -= A[col, k]^2
        end
        A[col, col] = sqrt(A[col, col])
        for row in (col + 1):n
            for k in 1:(col - 1)
                A[row, col] -= A[row, k] * A[col, k]
            end
            A[row, col] /= A[col, col]
        end
    end
    return Cholesky(A, 'L', convert(LinearAlgebra.BlasInt, 0))
end

function copied_cholinv(Σ)
    A = zeros(eltype(Σ), size(Σ))
    copyto!(A, Σ)
    C = loop_cholesky!(A)
    LinearAlgebra.inv!(C)
    return C.factors
end

normal_quadratic_inv!(m, Σ, q) = -dot(q - m, copied_cholinv(Σ), q - m) / 2
normal_quadratic_inv(m, Σ, q) = -dot(q - m, inv(cholesky(Σ)), q - m) / 2

const DENSE_COVARIANCE = [2.0 0.3; 0.3 1.0]
global_normal_quadratic(m) = normal_quadratic_inv!(m, DENSE_COVARIANCE, [0.3, -0.4])

@testset "Normal log density with a constant dense covariance" begin
    Σ = DENSE_COVARIANCE
    q = [0.3, -0.4]
    m = [0.1, -0.2]
    expected = Σ \ (q - m)
    for f in (normal_quadratic_inv!, normal_quadratic_inv)
        dm = zero(m)
        autodiff(Reverse, f, Active, Duplicated(copy(m), dm), Const(Σ), Const(q))
        @test dm ≈ expected
        @test autodiff(Forward, f, Duplicated(copy(m), [1.0, 0.0]), Const(Σ), Const(q))[1] ≈ expected[1]
    end
    dm = zero(m)
    autodiff(Reverse, global_normal_quadratic, Active, Duplicated(copy(m), dm))
    @test dm ≈ expected
end

# Symmetric(S, :U) factors into the upper triangle, Symmetric(S, :L) into the lower;
# copied_cholinv always into the lower.
weighted_cholesky_inverse(S, W, uplo) = sum(W .* inv(cholesky(Symmetric(S, uplo))))
weighted_copied_cholinv(S, W, uplo) = sum(W .* copied_cholinv(S))

@testset "Inverse of an active matrix through its Cholesky factor" begin
    rng = Xoshiro(3)
    n = 4
    B = randn(rng, n, n)
    S = B * B' + n * I
    W = randn(rng, n, n)
    D = randn(rng, n, n)
    D = D + D'
    h = 1.0e-6
    for (f, uplo) in ((weighted_cholesky_inverse, :U), (weighted_cholesky_inverse, :L), (weighted_copied_cholinv, :L))
        expected = (f(S + h * D, W, uplo) - f(S - h * D, W, uplo)) / (2h)
        dS = zero(S)
        autodiff(Reverse, f, Active, Duplicated(copy(S), dS), Const(W), Const(uplo))
        @test isapprox(dot(dS, D), expected; rtol = 1.0e-6)
        tangent = autodiff(Forward, f, Duplicated(copy(S), copy(D)), Const(W), Const(uplo))[1]
        @test isapprox(tangent, expected; rtol = 1.0e-6)
    end
end

# The Reverse rule reads the inverse from A unless a later write overwrites it.
function potri_then_overwrite(F, W)
    X = LAPACK.potri!('L', copy(F))
    s = sum(W .* Symmetric(X, :L))
    fill!(X, 0)
    return s
end

@testset "potri! output overwritten after the call" begin
    rng = Xoshiro(4)
    F = potri_factor(Float64, 4, 'L', rng)
    W = randn(rng, 4, 4)
    D = tril(randn(rng, 4, 4))
    h = 1.0e-6
    expected = (potri_then_overwrite(F + h * D, W) - potri_then_overwrite(F - h * D, W)) / (2h)
    dF = zero(F)
    autodiff(Reverse, potri_then_overwrite, Active, Duplicated(copy(F), dF), Const(W))
    @test isapprox(dot(dF, D), expected; rtol = 1.0e-6)
end

# Julia 1.12 passes a forward rule DuplicatedNoNeed when the routine's own result is not
# used; EnzymeTestUtils always asks for it.
@testset "Forward returning the inverse" begin
    F = potri_factor(Float64, 3, 'L', Xoshiro(5))
    dF = tril(randn(Xoshiro(6), 3, 3))
    got = autodiff(Forward, potri_out, Duplicated, Const('L'), Duplicated(copy(F), copy(dF)))[1]
    expected = (potri_out('L', F + 1.0e-6 * dF) - potri_out('L', F - 1.0e-6 * dF)) / 2.0e-6
    @test isapprox(got, expected; rtol = 1.0e-6)
end

# Forward over Reverse reaches the Forward rule from the Reverse pass's primal call and
# differentiates the BLAS calls of the Reverse rule.
potri_weighted(F, W) = sum(W .* Symmetric(potri_out('L', F), :L))
potri_quadratic(m, F) = -dot(m, Symmetric(potri_out('L', F), :L), m) / 2

function potri_gradient_F(F, W)
    dF = zero(F)
    autodiff(Reverse, potri_weighted, Active, Duplicated(F, dF), Const(W))
    return dF
end

function potri_gradient_m(m, F)
    dm = zero(m)
    autodiff(Reverse, potri_quadratic, Active, Duplicated(m, dm), Const(F))
    return dm
end

@testset "Forward over Reverse through potri!" begin
    rng = Xoshiro(7)
    F = potri_factor(Float64, 3, 'L', rng)
    W = randn(rng, 3, 3)
    D = tril(randn(rng, 3, 3))
    hvp = autodiff(Forward, potri_gradient_F, Duplicated(copy(F), copy(D)), Const(W))[1]
    h = 1.0e-5
    expected = (potri_gradient_F(F + h * D, W) - potri_gradient_F(F - h * D, W)) / (2h)
    @test isapprox(hvp, expected; rtol = 1.0e-5, atol = 1.0e-8)

    Lf = tril(F)
    precision = inv(Lf * Lf')
    v = [1.0, 0.5, -0.25]
    hvp = autodiff(Forward, potri_gradient_m, Duplicated([0.1, -0.2, 0.3], v), Const(F))[1]
    @test hvp ≈ -(precision * v)
end
