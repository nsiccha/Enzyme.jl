using Enzyme, LinearAlgebra, Test

# `symv` reads only the `uplo` triangle of `A`. A stored off-diagonal entry
# `A[i, j]` stands for both `A[i, j]` and `A[j, i]`, so the adjoint of
# `y := alpha * A * x + beta * y` with respect to it is
# `alpha * (x[i] * dy[j] + dy[i] * x[j])`; a diagonal entry's adjoint is
# `alpha * x[i] * dy[i]`, and the other triangle's entries have none.
# libEnzyme's reverse rule added `syr2(alpha, x, dy)` to the stored triangle and
# then restored the diagonal it had saved, so the diagonal of the shadow of `A`
# never received its adjoint (Enzyme.jl issue 3586, `Symmetric(A) * x` loses
# diagonal adjoints). The rule now keeps half of `syr2`'s addition on the
# diagonal, as the rule of `symm` does.

sd_weighted(y, w) = sum(w .* y)
sd_symv(uplo, alpha, A, x, beta, y, w) = (BLAS.symv!(uplo, alpha, A, x, beta, y); sd_weighted(y, w))
sd_mul(uplo, A, x, y, w) = (mul!(y, Symmetric(A, uplo == 'U' ? :U : :L), x); sd_weighted(y, w))

# The full symmetric matrix `symv` multiplies by.
function sd_full(uplo, A)
    n = size(A, 1)
    return [(uplo == 'U') == (i <= j) ? A[i, j] : A[j, i] for i in 1:n, j in 1:n]
end

# The adjoints of `sd_symv`, in closed form.
function sd_adjoints(uplo, alpha, A, x, beta, y, w)
    n = size(A, 1)
    S = sd_full(uplo, A)
    dA = zeros(eltype(A), n, n)
    for j in 1:n, i in 1:n
        stored = uplo == 'U' ? i <= j : i >= j
        stored || continue
        dA[i, j] = i == j ? alpha * x[i] * w[i] : alpha * (x[i] * w[j] + w[i] * x[j])
    end
    return (; A = dA, x = alpha * S * w, y = beta * w, beta = sum(w .* y))
end

function sd_central(f, v::AbstractArray; h = 1.0e-6)
    g = zeros(size(v))
    for i in eachindex(v)
        vp = copy(v)
        vp[i] += h
        vm = copy(v)
        vm[i] -= h
        g[i] = (f(vp) - f(vm)) / (2h)
    end
    return g
end
sd_central(f, v::Number; h = 1.0e-6) = (f(v + h) - f(v - h)) / (2h)

sd_inputs(T, n) = (
    A = T[0.3 + 0.1i + 0.07j^2 + 0.05i * j for i in 1:n, j in 1:n],
    x = T[0.4 + 0.35i for i in 1:n],
    y = T[-0.2 + 0.3i for i in 1:n],
    w = T[0.9 + 0.25i for i in 1:n],
)

@testset "Reverse symv: adjoint of the diagonal of A" begin
    @testset "BLAS.symv!, Float64, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 2, 3)
        (; A, x, y, w) = sd_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        dA, dx, dy = zero(A), zero(x), zero(y)
        res = autodiff(
            Reverse, sd_symv, Const(uplo), Const(alpha), Duplicated(copy(A), dA),
            Duplicated(copy(x), dx), Active(beta), Duplicated(copy(y), dy), Const(w)
        )
        dbeta = res[1][5]
        fdA = sd_central(a -> sd_symv(uplo, alpha, a, copy(x), beta, copy(y), w), A)
        fdx = sd_central(v -> sd_symv(uplo, alpha, copy(A), v, beta, copy(y), w), x)
        fdy = sd_central(v -> sd_symv(uplo, alpha, copy(A), copy(x), beta, v, w), y)
        fdbeta = sd_central(b -> sd_symv(uplo, alpha, copy(A), copy(x), b, copy(y), w), beta)
        @test diag(dA) ≈ diag(fdA) rtol = 1.0e-6
        @test all(!iszero, diag(dA))
        @test dA ≈ fdA rtol = 1.0e-6 atol = 1.0e-9
        @test dx ≈ fdx rtol = 1.0e-6
        @test dy ≈ fdy rtol = 1.0e-6
        @test dbeta ≈ fdbeta rtol = 1.0e-6
        ref = sd_adjoints(uplo, alpha, A, x, beta, y, w)
        @test dA ≈ ref.A
        @test dx ≈ ref.x
        @test dy ≈ ref.y
        @test dbeta ≈ ref.beta
    end

    @testset "mul!(y, Symmetric(A, $uplo), x), n = $n" for uplo in ('L', 'U'), n in (1, 2, 3)
        (; A, x, y, w) = sd_inputs(Float64, n)
        dA, dx, dy = zero(A), zero(x), zero(y)
        autodiff(
            Reverse, sd_mul, Const(uplo), Duplicated(copy(A), dA),
            Duplicated(copy(x), dx), Duplicated(copy(y), dy), Const(w)
        )
        fdA = sd_central(a -> sd_mul(uplo, a, copy(x), copy(y), w), A)
        fdx = sd_central(v -> sd_mul(uplo, copy(A), v, copy(y), w), x)
        @test diag(dA) ≈ diag(fdA) rtol = 1.0e-6
        @test dA ≈ fdA rtol = 1.0e-6 atol = 1.0e-9
        @test dx ≈ fdx rtol = 1.0e-6
        @test dy == zero(y)  # beta == 0: y's earlier value has no adjoint
        @test dA ≈ sd_adjoints(uplo, 1.0, A, x, 0.0, y, w).A
    end

    @testset "BLAS.symv!, Float32, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sd_inputs(Float32, n)
        alpha, beta = 1.3f0, 0.7f0
        dA, dx, dy = zero(A), zero(x), zero(y)
        autodiff(
            Reverse, sd_symv, Const(uplo), Const(alpha), Duplicated(copy(A), dA),
            Duplicated(copy(x), dx), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        ref = sd_adjoints(uplo, Float64(alpha), Float64.(A), Float64.(x), Float64(beta), Float64.(y), Float64.(w))
        @test diag(dA) ≈ diag(ref.A) rtol = 1.0e-5
        @test dA ≈ ref.A rtol = 1.0e-5
        @test dx ≈ ref.x rtol = 1.0e-5
    end

    # The diagonal of a column-major matrix with leading dimension lda is every
    # (lda + 1)-th element: A is an n x n view of a 5 x 5 matrix here. The shadow
    # starts nonzero, so the adjoint must be added to what it held, and the
    # parent's entries outside the view must keep theirs.
    @testset "strided A and an accumulating shadow, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sd_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        P = fill(9.0, 5, 5)
        P[1:n, 1:n] .= A
        dP0 = [0.01 * (i + 5j) for i in 1:5, j in 1:5]
        dP = copy(dP0)
        dx, dy = zero(x), zero(y)
        autodiff(
            Reverse, sd_symv, Const(uplo), Const(alpha),
            Duplicated(view(P, 1:n, 1:n), view(dP, 1:n, 1:n)),
            Duplicated(copy(x), dx), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        ref = sd_adjoints(uplo, alpha, A, x, beta, y, w)
        @test dP[1:n, 1:n] - dP0[1:n, 1:n] ≈ ref.A
        @test dP[(n + 1):5, :] == dP0[(n + 1):5, :]
        @test dP[:, (n + 1):5] == dP0[:, (n + 1):5]
        @test dx ≈ ref.x
    end
end
