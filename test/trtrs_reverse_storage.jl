using Enzyme, FiniteDifferences, LinearAlgebra, Random, Test

# Reverse through LAPACK's triangular solve trtrs!, which `ldiv!` and `\` call, for a matrix
# with a shadow. The adjoint of the matrix is a product of two vectors or matrices, of which
# only the triangle that trtrs! reads is used. The rule in src/internal_rules/linalg.jl
# formed the whole n×n product on every call. It now subtracts from the shadow directly for a
# vector, and in blocks of 16 rows and columns for a matrix of right-hand sides.

# No rows, less than one block, both sides of the edges between blocks, and numbers of blocks
# that are not a power of two.
const TRS_SIZES = (0, 1, 2, 15, 16, 17, 33, 50, 83)

trs_op(trans, M) = trans == 'N' ? M : transpose(M)
trs_used(uplo, diag, M) = uplo == 'L' ? tril(M, diag == 'U' ? -1 : 0) : triu(M, diag == 'U' ? 1 : 0)

function trs_matrix(rng, ::Type{T}, n) where {T}
    A = randn(rng, T, n, n) ./ T(n + 1)
    A[diagind(A)] .+= 2
    return A
end

function trs_loss(uplo, trans, diag, A, B, W)
    X = LAPACK.trtrs!(uplo, trans, diag, A, copy(B))
    s = zero(eltype(X))
    @inbounds for i in eachindex(W, X)
        s += W[i] * X[i]
    end
    return s
end

function trs_loss!(out, args...)
    out[] = trs_loss(args...)
    return nothing
end

# The adjoints of A and B by hand, for the adjoint W of the solution.
function trs_expected(uplo, trans, diag, A, B, W)
    M = trs_used(uplo, diag, A)
    diag == 'U' && (M += I)
    X = trs_op(trans, M) \ B
    Z = transpose(trs_op(trans, M)) \ W
    G = trans == 'N' ? Z * transpose(X) : X * transpose(Z)
    return -trs_used(uplo, diag, G), Z
end

@testset "Reverse of trtrs! ($T, right-hand sides: $rhs)" for T in (Float64, Float32),
        rhs in ((), (1,), (3,), (40,))
    rng = Xoshiro(1)
    for n in TRS_SIZES, uplo in ('L', 'U'), trans in ('N', 'T', 'C'), diag in ('N', 'U')
        A, B, W = trs_matrix(rng, T, n), randn(rng, T, n, rhs...), randn(rng, T, n, rhs...)
        # The adjoint is added to what the shadows hold, and the triangle that trtrs! does not
        # read stays as it is.
        A0, B0 = randn(rng, T, n, n), randn(rng, T, n, rhs...)
        dA, dB = copy(A0), copy(B0)
        autodiff(
            Reverse, trs_loss, Active, Const(uplo), Const(trans), Const(diag),
            Duplicated(A, dA), Duplicated(B, dB), Const(W)
        )
        GA, GB = trs_expected(uplo, trans, diag, A, B, W)
        @test dA ≈ A0 + GA
        @test dB ≈ B0 + GB
        unused = trs_used(uplo, diag, ones(n, n)) .== 0
        @test dA[unused] == A0[unused]
    end
end

@testset "Reverse of trtrs! through views and in two directions" begin
    rng = Xoshiro(2)
    n = 37
    for rhs in ((), (5,)), uplo in ('L', 'U'), trans in ('N', 'T')
        inner(M) = view(M, 3:(n + 2), 2:(n + 1))
        columns(M) = rhs == () ? view(M, 4:(n + 3), 2) : view(M, 4:(n + 3), 2:6)
        A, B = zeros(n + 5, n + 5), randn(rng, n + 5, 8)
        inner(A) .= trs_matrix(rng, Float64, n)
        W = randn(rng, n, rhs...)
        GA, GB = trs_expected(uplo, trans, 'N', Matrix(inner(A)), Array(columns(B)), W)

        dA, dB = zero(A), zero(B)
        autodiff(
            Reverse, trs_loss, Active, Const(uplo), Const(trans), Const('N'),
            Duplicated(inner(A), inner(dA)), Duplicated(columns(B), columns(dB)), Const(W)
        )
        @test inner(dA) ≈ GA
        @test columns(dB) ≈ GB
        inner(dA) .= 0
        @test iszero(dA)

        dAs, dBs = (zero(A), zero(A)), (zero(B), zero(B))
        autodiff(
            Reverse, trs_loss!, Const, BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(-3.0))),
            Const(uplo), Const(trans), Const('N'),
            BatchDuplicated(inner(A), map(inner, dAs)), BatchDuplicated(columns(B), map(columns, dBs)), Const(W)
        )
        @test inner(dAs[1]) ≈ GA
        @test inner(dAs[2]) ≈ -3 * GA
        @test columns(dBs[1]) ≈ GB
        @test columns(dBs[2]) ≈ -3 * GB
    end
end

# The solution stays in w, so that the rule keeps no copy of it.
function trs_solve!(w, L, x)
    copyto!(w, x)
    LAPACK.trtrs!('L', 'N', 'N', L, w)
    return sum(abs2, w)
end

function trs_gradient!(w, dw, L, dL, x, dx)
    fill!(dw, 0)
    fill!(dL, 0)
    fill!(dx, 0)
    autodiff(Reverse, Const(trs_solve!), Active, Duplicated(w, dw), Duplicated(L, dL), Duplicated(x, dx))
    return nothing
end

function trs_gradient_bytes(n, rhs...)
    rng = Xoshiro(3)
    L, x = trs_matrix(rng, Float64, n), randn(rng, n, rhs...)
    args = (zero(x), zero(x), L, zero(L), x, zero(x))
    trs_gradient!(args...)
    return @allocated trs_gradient!(args...)
end

@testset "Reverse of trtrs! makes no n×n matrix" begin
    for n in (3, 30, 300)
        @test trs_gradient_bytes(n) == 0
    end
    # One buffer of 16×16 elements, where the whole product takes 720 kB.
    @test trs_gradient_bytes(300, 4) < 4_000
    @test trs_gradient_bytes(300, 4) == trs_gradient_bytes(100, 4)
end

# Forward over Reverse differentiates the rule itself. Several right-hand sides and more than
# one block, which test/rules/internal_rules/triangular_solve.jl does not reach.
trs_norm(L, x) = sum(abs2, LAPACK.trtrs!('L', 'N', 'N', L, copy(x))) / 2

function trs_norm_gradient!(dL, dx, L, x)
    fill!(dL, 0)
    fill!(dx, 0)
    autodiff_deferred(Reverse, Const(trs_norm), Active, Duplicated(L, dL), Duplicated(x, dx))
    return nothing
end

@testset "Forward over Reverse through trtrs!, right-hand sides: $rhs" for rhs in ((), (3,))
    rng = Xoshiro(4)
    n = 37
    L, x = trs_matrix(rng, Float64, n), randn(rng, n, rhs...)
    vL, vx = randn(rng, n, n), randn(rng, n, rhs...)
    function gradient_along(t)
        dL, dx = zero(L), zero(x)
        trs_norm_gradient!(dL, dx, L + t * vL, x + t * vx)
        return vcat(vec(dL), vec(dx))
    end
    expected = central_fdm(5, 1; max_range = 1.0e-2)(gradient_along, 0.0)
    for mode in (Forward, set_runtime_activity(Forward))
        dL, dx, hL, hx = zero(L), zero(x), zero(L), zero(x)
        autodiff(
            mode, Const(trs_norm_gradient!), Const,
            Duplicated(dL, hL), Duplicated(dx, hx), Duplicated(L, vL), Duplicated(x, vx)
        )
        @test vcat(vec(dL), vec(dx)) ≈ gradient_along(0.0)
        @test vcat(vec(hL), vec(hx)) ≈ expected rtol = 1.0e-6
    end
end
