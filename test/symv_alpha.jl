using Enzyme, LinearAlgebra, Test

# The adjoint of `y := alpha * A * x + beta * y` with respect to `alpha` is
# `dot(dy, S * x)`, where `S` is the symmetric matrix that the `uplo` triangle
# of `A` stores. libEnzyme's reverse rule computes `S * x` with a second `symv`
# call, which left out `uplo`: every argument from `n` on moved one place to the
# left. Through the Fortran ABI that Julia calls (`dsymv_64_`), the rule then
# took the type of the hidden length of `uplo` from the parameter it had
# reached, `incy`, a pointer, and built an integer constant of that pointer
# type, which is invalid. Compiling the derivative of `BLAS.symv!` with an
# active `alpha` then crashed on Julia 1.10, where the constant read an
# uninitialized slot of LLVM's constant table (a segmentation fault), and on
# Julia 1.12 and 1.13 threw `LLVM error: Bitwidth for integer type out of
# range`. The call now passes `uplo` first.
#
# `A` is not symmetric in these tests, so a product that read the other
# triangle, or all of `A`, would give a different `dalpha`.

sa_weighted(y, w) = sum(w .* y)
sa_symv(uplo, alpha, A, x, beta, y, w) = (BLAS.symv!(uplo, alpha, A, x, beta, y); sa_weighted(y, w))
sa_mul(uplo, alpha, A, x, beta, y, w) = (mul!(y, Symmetric(A, uplo == 'U' ? :U : :L), x, alpha, beta); sa_weighted(y, w))

# Writes `A` and `x` after the product, so the reverse pass reads its saved
# copies of them.
function sa_symv_overwrite(uplo, alpha, A, x, beta, y, w)
    BLAS.symv!(uplo, alpha, A, x, beta, y)
    s = sa_weighted(y, w)
    fill!(A, 0)
    fill!(x, 0)
    return s
end

# The full symmetric matrix `symv` multiplies by.
function sa_full(uplo, A)
    n = size(A, 1)
    return [(uplo == 'U') == (i <= j) ? A[i, j] : A[j, i] for i in 1:n, j in 1:n]
end

# The adjoint of `alpha` in closed form.
sa_dalpha(uplo, A, x, w) = dot(w, sa_full(uplo, A) * x)

sa_central(f, v::Number; h = 1.0e-6) = (f(v + h) - f(v - h)) / (2h)

sa_inputs(T, n) = (
    A = T[0.3 + 0.1i + 0.07j^2 + 0.05i * j for i in 1:n, j in 1:n],
    x = T[0.4 + 0.35i for i in 1:n],
    y = T[-0.2 + 0.3i for i in 1:n],
    w = T[0.9 + 0.25i for i in 1:n],
)

@testset "Reverse symv with an active alpha" begin
    @testset "BLAS.symv!, Float64, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 2, 3)
        (; A, x, y, w) = sa_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        dy = zero(y)
        res = autodiff(
            Reverse, sa_symv, Const(uplo), Active(alpha), Const(copy(A)),
            Const(copy(x)), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        dalpha = res[1][2]
        fd = sa_central(a -> sa_symv(uplo, a, copy(A), copy(x), beta, copy(y), w), alpha)
        @test dalpha ≈ fd rtol = 1.0e-6
        @test dalpha ≈ sa_dalpha(uplo, A, x, w)
        @test dy ≈ beta * w
    end

    # alpha and every other argument active at once.
    @testset "BLAS.symv!, all active, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sa_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        dA, dx, dy = zero(A), zero(x), zero(y)
        res = autodiff(
            Reverse, sa_symv, Const(uplo), Active(alpha), Duplicated(copy(A), dA),
            Duplicated(copy(x), dx), Active(beta), Duplicated(copy(y), dy), Const(w)
        )
        dalpha, dbeta = res[1][2], res[1][5]
        fdalpha = sa_central(a -> sa_symv(uplo, a, copy(A), copy(x), beta, copy(y), w), alpha)
        fdbeta = sa_central(b -> sa_symv(uplo, alpha, copy(A), copy(x), b, copy(y), w), beta)
        @test dalpha ≈ fdalpha rtol = 1.0e-6
        @test dalpha ≈ sa_dalpha(uplo, A, x, w)
        @test dbeta ≈ fdbeta rtol = 1.0e-6
        @test dx ≈ alpha * sa_full(uplo, A) * w
        @test dy ≈ beta * w
    end

    @testset "mul!(y, Symmetric(A, $uplo), x, alpha, beta), n = $n" for uplo in ('L', 'U'), n in (1, 2, 3)
        (; A, x, y, w) = sa_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        dx, dy = zero(x), zero(y)
        res = autodiff(
            Reverse, sa_mul, Const(uplo), Active(alpha), Const(copy(A)),
            Duplicated(copy(x), dx), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        dalpha = res[1][2]
        fd = sa_central(a -> sa_mul(uplo, a, copy(A), copy(x), beta, copy(y), w), alpha)
        @test dalpha ≈ fd rtol = 1.0e-6
        @test dalpha ≈ sa_dalpha(uplo, A, x, w)
        @test dx ≈ alpha * sa_full(uplo, A) * w
    end

    @testset "BLAS.symv!, Float32, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sa_inputs(Float32, n)
        alpha, beta = 1.3f0, 0.7f0
        dy = zero(y)
        res = autodiff(
            Reverse, sa_symv, Const(uplo), Active(alpha), Const(copy(A)),
            Const(copy(x)), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        @test res[1][2] isa Float32
        @test res[1][2] ≈ sa_dalpha(uplo, Float64.(A), Float64.(x), Float64.(w)) rtol = 1.0e-5
    end

    # A is an n x n view of a 5 x 5 matrix, so its leading dimension is larger
    # than n; the entries around the view must not reach the product.
    @testset "strided A, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sa_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        P = fill(9.0, 5, 5)
        P[1:n, 1:n] .= A
        dy = zero(y)
        res = autodiff(
            Reverse, sa_symv, Const(uplo), Active(alpha), Const(view(P, 1:n, 1:n)),
            Const(copy(x)), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        @test res[1][2] ≈ sa_dalpha(uplo, A, x, w)
    end

    # A and x are written after the product, so the reverse pass multiplies by
    # its saved copies: the copy of A holds only the uplo triangle.
    @testset "A and x overwritten after the product, uplo $uplo, n = $n" for uplo in ('L', 'U'), n in (1, 3)
        (; A, x, y, w) = sa_inputs(Float64, n)
        alpha, beta = 1.3, 0.7
        dA, dx, dy = zero(A), zero(x), zero(y)
        res = autodiff(
            Reverse, sa_symv_overwrite, Const(uplo), Active(alpha), Duplicated(copy(A), dA),
            Duplicated(copy(x), dx), Const(beta), Duplicated(copy(y), dy), Const(w)
        )
        @test res[1][2] ≈ sa_dalpha(uplo, A, x, w)
        @test dx ≈ alpha * sa_full(uplo, A) * w
    end
end
