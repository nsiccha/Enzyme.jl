using Enzyme, LinearAlgebra, Random, Test

# Reverse through LAPACK's Cholesky factorization potrf!, which `cholesky` calls. libEnzyme has
# the rule for real matrices. The one for complex matrices, in src/internal_rules/linalg.jl,
# reverses the factorization in blocks of 16 columns. It used the closed form
# L⁻ᴴ Φ(Lᴴ dL) L⁻¹, with n×n scratch matrices and triangular solves that ignore that L⁻¹ is
# triangular, which took up to 9 times as long as the function it differentiates.

# No columns, less than one block, and both sides of the edges between blocks.
const PBR_SIZES = (0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 49, 70)

# The factor stays in A.
function pbr_weighted!(uplo, A, W)
    F, _ = LAPACK.potrf!(uplo, A)
    s = zero(real(eltype(A)))
    @inbounds for i in eachindex(F)
        s += real(conj(W[i]) * F[i])
    end
    return s
end

# The factor is overwritten, so that the reverse pass works on a copy of it.
function pbr_overwritten!(uplo, A, W)
    F, _ = LAPACK.potrf!(uplo, A)
    s = zero(real(eltype(A)))
    @inbounds for i in eachindex(F)
        s += real(conj(W[i]) * F[i] * F[i])
        F[i] = 0
    end
    return s
end

# A positive definite matrix of which potrf! reads the uplo triangle, with other values in
# the other one, which potrf! passes through.
function pbr_matrix(rng, ::Type{T}, n, uplo) where {T}
    X = randn(rng, T, n, n)
    S = Matrix(Hermitian(X * X' + real(T)(1 + n / 8) * I))
    other = randn(rng, T, n, n)
    return uplo == 'L' ? tril(S) + triu(other, 1) : triu(S) + tril(other, -1)
end

function pbr_gradient(f, uplo, A, W)
    dA = zero(A)
    autodiff(Reverse, f, Active, Const(uplo), Duplicated(copy(A), dA), Const(W))
    return dA
end

pbr_difference(f, uplo, A, W, D, h = 1.0e-5) =
    (f(uplo, A + h * D, W) - f(uplo, A - h * D, W)) / 2h

@testset "Reverse through potrf!: $T, $uplo, $f" for T in (Float64, ComplexF64),
        uplo in ('L', 'U'), f in (pbr_weighted!, pbr_overwritten!)

    rng = Xoshiro(1)
    for n in PBR_SIZES
        A, W, D = pbr_matrix(rng, T, n, uplo), randn(rng, T, n, n), randn(rng, T, n, n)
        dA = pbr_gradient(f, uplo, A, W)
        @test real(dot(dA, D)) ≈ pbr_difference(f, uplo, A, W, D) rtol = 1.0e-6 atol = 1.0e-7
        # Single precision runs the same rule on other BLAS routines.
        T32 = T <: Real ? Float32 : ComplexF32
        @test pbr_gradient(f, uplo, T32.(A), T32.(W)) ≈ dA rtol = 1.0e-3
        if f === pbr_weighted!
            other = uplo == 'L' ? triu(trues(n, n), 1) : tril(trues(n, n), -1)
            @test dA[other] == W[other]
        end
    end
end

# A matrix inside a larger array has a leading dimension above its size.
function pbr_view!(uplo, A, W)
    n = size(W, 1)
    F, _ = LAPACK.potrf!(uplo, view(A, 2:(n + 1), 3:(n + 2)))
    return dot(F, W)
end

@testset "Reverse through potrf! of a view" begin
    rng = Xoshiro(2)
    for uplo in ('L', 'U'), n in (5, 16, 37)
        S, W = pbr_matrix(rng, Float64, n, uplo), randn(rng, n, n)
        A = randn(rng, n + 4, n + 3)
        A[2:(n + 1), 3:(n + 2)] = S
        dA = pbr_gradient(pbr_view!, uplo, A, W)
        inner = dA[2:(n + 1), 3:(n + 2)]
        @test inner ≈ pbr_gradient(pbr_weighted!, uplo, S, W) rtol = 1.0e-12
        dA[2:(n + 1), 3:(n + 2)] .= 0
        @test iszero(dA)
    end
end

pbr_weighted_ref!(uplo, A, W, out) = (out[] = pbr_weighted!(uplo, A, W); nothing)

@testset "Batched Reverse through potrf!" begin
    rng = Xoshiro(3)
    for T in (Float64, ComplexF64), uplo in ('L', 'U'), n in (3, 40)
        A, W = pbr_matrix(rng, T, n, uplo), randn(rng, T, n, n)
        dA = (zero(A), zero(A))
        autodiff(
            Reverse, pbr_weighted_ref!, Const, Const(uplo), BatchDuplicated(copy(A), dA), Const(W),
            BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(-2.0))),
        )
        expected = pbr_gradient(pbr_weighted!, uplo, A, W)
        @test dA[1] ≈ expected rtol = 1.0e-12
        @test dA[2] ≈ -2 * expected rtol = 1.0e-12
    end
end

pbr_logdet(A) = logdet(cholesky(Symmetric(A, :L)))

@testset "Gradient of a log-determinant" begin
    rng = Xoshiro(4)
    for n in (1, 16, 17, 70)
        A = pbr_matrix(rng, Float64, n, 'L')
        dA = only(gradient(Reverse, pbr_logdet, A))
        P = inv(Symmetric(A, :L))
        @test dA ≈ 2 * tril(P) - Diagonal(P) rtol = 1.0e-10
    end
end

# Differentiating the rule itself, in forward mode.
function pbr_gradient!(dA, f, uplo, A, W)
    autodiff_deferred(Reverse, Const(f), Active, Const(uplo), Duplicated(A, dA), Const(W))
    return nothing
end

@testset "Forward over Reverse through potrf!: $T, $uplo" for T in (Float64, ComplexF64), uplo in ('L', 'U')
    rng = Xoshiro(5)
    for n in (2, 16, 20, 37)
        A, W, D = pbr_matrix(rng, T, n, uplo), randn(rng, T, n, n), randn(rng, T, n, n)
        dA, ddA = zero(A), zero(A)
        autodiff(Forward, pbr_gradient!, Const, Duplicated(dA, ddA), Const(pbr_weighted!), Const(uplo), Duplicated(copy(A), copy(D)), Const(W))
        h = 1.0e-5
        difference = (pbr_gradient(pbr_weighted!, uplo, A + h * D, W) - pbr_gradient(pbr_weighted!, uplo, A - h * D, W)) / 2h
        @test dA ≈ pbr_gradient(pbr_weighted!, uplo, A, W) rtol = 1.0e-12
        @test ddA ≈ difference rtol = 1.0e-5
    end
end

# Zero at A when W is what potrf! returns for A, and so is the adjoint of the factor, but not
# the derivative of that adjoint.
function pbr_misfit!(uplo, A, W)
    F, _ = LAPACK.potrf!(uplo, A)
    s = zero(real(eltype(A)))
    @inbounds for i in eachindex(F)
        s += abs2(F[i] - W[i]) / 2
    end
    return s
end

@testset "Forward over Reverse through potrf! at a zero adjoint: $T, $uplo" for T in (Float64, ComplexF64), uplo in ('L', 'U')
    rng = Xoshiro(8)
    for n in (1, 3, 20, 70)
        A, D = pbr_matrix(rng, T, n, uplo), randn(rng, T, n, n)
        W, _ = LAPACK.potrf!(uplo, copy(A))
        dA, ddA = zero(A), zero(A)
        autodiff(Forward, pbr_gradient!, Const, Duplicated(dA, ddA), Const(pbr_misfit!), Const(uplo), Duplicated(copy(A), copy(D)), Const(W))
        h = 1.0e-5
        difference = (pbr_gradient(pbr_misfit!, uplo, A + h * D, W) - pbr_gradient(pbr_misfit!, uplo, A - h * D, W)) / 2h
        @test iszero(dA)
        @test ddA ≈ difference rtol = 1.0e-5
    end
end

# A factorization that fails leaves a pivot that is zero, negative or NaN. A function that then
# returns something else gives the factor a zero adjoint, which used to come back as NaN.
function pbr_fallback(uplo, A)
    F = copy(A)
    _, info = LAPACK.potrf!(uplo, F)
    ok = info == 0 && all(i -> real(F[i, i]) > 0, axes(F, 1))
    return ok ? real(F[end, end]) : 3 * real(A[1, 1])
end

pbr_fallback_ref!(uplo, A, out) = (out[] = pbr_fallback(uplo, A); nothing)

@testset "Reverse through a failed potrf! whose factor is not used: $T, $uplo" for T in (Float32, Float64, ComplexF64), uplo in ('L', 'U')
    rng = Xoshiro(9)
    for n in (1, 2, 5, 20, 70), k in unique((1, cld(n, 2), n)), pivot in (0, -1, NaN)
        A = pbr_matrix(rng, T, n, uplo)
        # Without the entries beside it, the pivot is what the diagonal holds.
        A[k, :] .= 0
        A[:, k] .= 0
        A[k, k] = pivot
        expected = zero(A)
        expected[1, 1] = 3
        dA = zero(A)
        autodiff(Reverse, pbr_fallback, Active, Const(uplo), Duplicated(copy(A), dA))
        @test dA == expected
        dAs = (zero(A), zero(A))
        R = real(T)
        autodiff(
            Reverse, pbr_fallback_ref!, Const, Const(uplo), BatchDuplicated(copy(A), dAs),
            BatchDuplicated(Ref(zero(R)), (Ref(one(R)), Ref(R(-2)))),
        )
        @test dAs == (expected, -2 * expected)
    end
end

# The closed form worked on new n×n matrices: 640 kB each for n = 200. The blocked rule needs
# two buffers of 16×16 elements, 8 kB together.
pullback_bytes(lower, F, dA) = @allocated Enzyme._potrf_pullback!(lower, F, dA)

@testset "The reverse of a complex potrf! allocates no n×n matrix" begin
    for uplo in ('L', 'U')
        F, _ = LAPACK.potrf!(uplo, pbr_matrix(Xoshiro(6), ComplexF64, 200, uplo))
        dA = randn(Xoshiro(7), ComplexF64, 200, 200)
        pullback_bytes(uplo == 'L', F, copy(dA))
        @test pullback_bytes(uplo == 'L', F, dA) < 20_000
    end
end
