using Enzyme, LinearAlgebra, Random, Test

function trtrs_inplace!(uplo, trans, diag, A, B)
    LAPACK.trtrs!(uplo, trans, diag, A, B)
    return nothing
end

trtrs_op(trans, M) = trans == 'N' ? M : trans == 'T' ? transpose(M) : adjoint(M)

# The diagonal blocks, a short last block, and rectangles at successive doublings.
@testset "Forward of trtrs! ($T, right-hand sides: $rhs)" for T in (Float64, ComplexF64, Float32, ComplexF32),
        rhs in ((), (0,), (1,), (5,))
    rng = Xoshiro(1)
    for n in (0, 1, 15, 16, 17, 31, 32, 33, 65, 83), uplo in ('L', 'U'),
            trans in ('N', 'T', 'C'), diag in ('N', 'U')
        A = randn(rng, T, n, n) ./ T(n + 1)
        A[diagind(A)] .+= 2
        B, dB = randn(rng, T, n, rhs...), randn(rng, T, n, rhs...)
        dA = randn(rng, T, n, n)
        used = [uplo == 'L' ? i >= j : i <= j for i in 1:n, j in 1:n]
        M = ifelse.(used, A, zero(T))
        if diag == 'U'
            M[diagind(M)] .= 1
            used[diagind(used)] .= false
        end
        dM = ifelse.(used, dA, zero(T))
        dA[.!used] .= T(NaN)
        saved = copy(dA)
        # Check op(A) dX + op(dA) X = dB independently of the triangular solve.
        X, dX = copy(B), copy(dB)
        autodiff(
            Forward, trtrs_inplace!, Const, Const(uplo), Const(trans), Const(diag),
            Duplicated(A, dA), Duplicated(X, dX)
        )
        @test trtrs_op(trans, M) * X ≈ B
        @test trtrs_op(trans, M) * dX + trtrs_op(trans, dM) * X ≈ dB
        @test isequal(dA, saved)
    end
end

@testset "Forward of trtrs! through views in two directions" begin
    rng = Xoshiro(2)
    n = 37
    A = view(randn(rng, ComplexF64, n + 4, n + 3), 2:(n + 1), 3:(n + 2))
    A[diagind(A)] .+= n
    dA = view(randn(rng, ComplexF64, size(parent(A))), parentindices(A)...)
    eA = view(randn(rng, ComplexF64, size(parent(A))), parentindices(A)...)
    B = view(randn(rng, ComplexF64, n + 2, 8), 3:(n + 2), 2:6)
    dB = view(randn(rng, ComplexF64, size(parent(B))), parentindices(B)...)
    eB = view(randn(rng, ComplexF64, size(parent(B))), parentindices(B)...)
    M = UpperTriangular(A)'
    X = M \ B
    dX, eX = M \ (dB - UpperTriangular(dA)' * X), M \ (eB - UpperTriangular(eA)' * X)
    autodiff(
        Forward, trtrs_inplace!, Const, Const('U'), Const('C'), Const('N'),
        BatchDuplicated(A, (dA, eA)), BatchDuplicated(B, (dB, eB))
    )
    @test B ≈ X
    @test dB ≈ dX
    @test eB ≈ eX
end

# Give the solve its own output so the measurement includes only the differentiated call.
function trtrs_copy_solve!(w, L, x)
    w .= x
    LAPACK.trtrs!('L', 'N', 'N', L, w)
    return nothing
end

function trtrs_forward!(w, dw, L, dL, x, dx)
    autodiff(Forward, Const(trtrs_copy_solve!), Const, Duplicated(w, dw), Duplicated(L, dL), Duplicated(x, dx))
    return nothing
end

function trtrs_forward_bytes(n, rhs::Vararg{Int, N}) where {N}
    rng = Xoshiro(3)
    L, x = randn(rng, n, n), randn(rng, n, rhs...)
    L[diagind(L)] .+= n
    args = (zero(x), zero(x), L, copy(L), x, copy(x))
    trtrs_forward!(args...)
    return @allocated trtrs_forward!(args...)
end

@testset "Forward of trtrs! makes no n×n copy" begin
    for n in (3, 30, 300)
        @test trtrs_forward_bytes(n) == 0
    end
    bytes = trtrs_forward_bytes(300, 4)
    @test bytes < 4_000
    @test bytes == trtrs_forward_bytes(30, 4) == trtrs_forward_bytes(3, 4)
end
