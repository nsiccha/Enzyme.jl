using Enzyme, LinearAlgebra, Test

# Reverse passes through BLAS and LAPACK calls with an empty dimension. libEnzyme's
# reverse rules had three defects there:
#
# - Some rules work on a buffer they allocate themselves: a scratch matrix (the
#   `potrf` rule's triangle, the `potrs` rule's product), or the copy of a matrix
#   argument the call overwrites (the factor of `potrf`, `B` of `trmm`). Such a
#   buffer is dense, and the rules passed its row count as its leading dimension.
#   For an empty matrix that is 0, but BLAS and LAPACK refuse a leading dimension
#   below 1 even then: OpenBLAS's `xerbla` printed "On entry to <routine>
#   parameter number <k> had an illegal value" for every such call, four lines per
#   reverse pass through `cholesky` of a 0×0 matrix. The rules now pass
#   max(1, rows), as Julia's own wrappers do.
# - The rules of `trmv` and `trmm` with a unit lower triangle loop over n - 1
#   columns. At n = 0 that count is -1, and the loop did not stop: `trmv`'s crashed
#   the process, and `trmm`'s called `gemv` with an illegal size on every pass, each
#   call printing an OpenBLAS error, until the process was killed. A loop of a rule
#   now runs no iteration for a count below 1.
# - `gemv` returns at once when m or n is 0, so y keeps its value and beta does not
#   scale it. The reverse rule still scaled dy by beta and read alpha's derivative
#   from a scratch vector gemv had not written. It now leaves dy as it is and adds
#   nothing to dalpha and dbeta then.
# - The rule for alpha of `gemm` multiplies the copies it keeps of A and B. It read
#   B's copy with the leading dimension n where B has k rows (k where it has n, for
#   B transposed). When n ≠ k, dalpha was wrong: silently for a leading dimension
#   above the row count, and with an OpenBLAS error printed for one below it.

# The first `limit` bytes read from `io` until it closes; the rest is read and dropped.
function bl_read_capped(io, limit)
    kept = IOBuffer()
    while !eof(io)
        chunk = readavailable(io)
        room = limit - position(kept)
        room > 0 && write(kept, view(chunk, 1:min(room, length(chunk))))
    end
    return String(take!(kept))
end

# What the C library prints to stdout or stderr while `f` runs, at most `limit` bytes
# of it. The output goes through a pipe, never a file: without the repair, the trmm
# case below loops without end and OpenBLAS prints a line on each pass, which filled
# a disk once. Once the pipe is full, the library's further writes fail and are
# dropped.
function c_output(f; limit = 1 << 16)
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async = true, writer_supports_async = true)
    reader = @async bl_read_capped(pipe.out, limit)
    try
        redirect_stdio(stdout = pipe.in, stderr = pipe.in) do
            f()
            Base.Libc.flush_cstdio()
        end
    finally
        close(pipe.in)
    end
    return fetch(reader)
end

# A symmetric positive-definite n×n matrix whose entries all differ.
function bl_spd(n)
    M = [1.0 / (i + 2j) for i in 1:n, j in 1:n]
    return M' * M + n * I
end

bl_mat(m, n; s = 0.0) = [1.0 / (i + 2j + s) + (i == j ? 1.0 : 0.0) for i in 1:m, j in 1:n]
bl_weights(n...) = reshape([sin(1.0 + 0.7i) for i in 1:prod(n; init = 1)], n...)

bl_chol_logdet(A) = logdet(cholesky(Symmetric(A)))

# The factor is overwritten after the call, so the derivative keeps a copy of it.
function bl_chol_logdet_overwritten(A)
    F = cholesky!(Symmetric(copy(A)))
    l = logdet(F)
    fill!(F.factors, 0.0)
    return l
end

bl_chol_solve(A, b) = sum(cholesky(Symmetric(A)) \ b)

# Both operands are overwritten after the product, so the derivative keeps copies.
# With an empty dimension a copy had leading dimension 0. The OpenBLAS Julia ships
# checks `lda < nrowa` in gemm, not `lda < max(1, nrowa)`, so it does not report
# that; reference BLAS does. This checks the gradients at empty sizes; the lit
# tests check the leading dimension itself.
function bl_gemm_overwritten(A, B)
    C = zeros(size(A, 1), size(B, 2))
    BLAS.gemm!('N', 'N', 1.0, A, B, 0.0, C)
    s = sum(abs2, C)
    fill!(A, 0.0)
    fill!(B, 0.0)
    return s
end

# alpha is active, and B is overwritten after the product, so the derivative keeps a
# copy of B for alpha's rule.
function bl_gemm_alpha(tB, A, B, ab)
    C = zeros(size(A, 1), tB == 'N' ? size(B, 2) : size(B, 1))
    BLAS.gemm!('N', tB, ab[1], A, B, 0.0, C)
    s = sum(bl_weights(size(C)...) .* C)
    fill!(B, 0.0)
    return s
end

bl_trmv(A, x) = (BLAS.trmv!('L', 'N', 'U', A, x); sum(bl_weights(length(x)) .* x))
bl_trmm(side, A, B) = (BLAS.trmm!(side, 'L', 'N', 'U', 1.3, A, B); sum(bl_weights(size(B)...) .* B))
bl_gemv(A, x, y, ab) = (BLAS.gemv!('N', ab[1], A, x, ab[2], y); sum(bl_weights(length(y)) .* y))

# The C library's output and the shadows of `args` after a reverse pass through
# f(consts..., args...).
function bl_gradient(f, args::Tuple; consts = ())
    shadows = map(zero, args)
    out = c_output() do
        autodiff(Reverse, f, Active, map(Const, consts)..., map(Duplicated, map(copy, args), shadows)...)
    end
    return out, shadows
end

# Central differences of f(consts..., args...) with respect to every entry of args[k].
function bl_central(f, args, k; consts = (), h = 1.0e-6)
    x = args[k]
    g = similar(x)
    for i in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        ap = Base.setindex(args, xp, k)
        am = Base.setindex(args, xm, k)
        g[i] = (f(consts..., map(copy, ap)...) - f(consts..., map(copy, am)...)) / (2h)
    end
    return g
end

@testset "Reverse BLAS rules at empty sizes" begin
    @testset "cholesky logdet, n = $n" for n in (0, 1, 3)
        A = bl_spd(n)
        out, (dA,) = bl_gradient(bl_chol_logdet, (A,))
        @test out == ""
        @test dA ≈ bl_central(bl_chol_logdet, (A,), 1) atol = 1.0e-6
    end
    @testset "cholesky! logdet with its factor overwritten, n = $n" for n in (0, 1, 3)
        A = bl_spd(n)
        out, (dA,) = bl_gradient(bl_chol_logdet_overwritten, (A,))
        @test out == ""
        @test dA ≈ bl_central(bl_chol_logdet_overwritten, (A,), 1) atol = 1.0e-6
    end
    @testset "cholesky solve, n = $n" for n in (0, 1, 3)
        A = bl_spd(n)
        b = collect(1.0:n)
        out, (dA, db) = bl_gradient(bl_chol_solve, (A, b))
        @test out == ""
        @test dA ≈ bl_central(bl_chol_solve, (A, b), 1) atol = 1.0e-6
        @test db ≈ bl_central(bl_chol_solve, (A, b), 2) atol = 1.0e-6
    end
    @testset "gemm! with overwritten operands, ($m, $k, $n)" for (m, k, n) in
        ((0, 2, 3), (2, 0, 3), (2, 3, 0), (2, 3, 4))
        A = [1.0 + i + 2j for i in 1:m, j in 1:k]
        B = [0.5 - i + j for i in 1:k, j in 1:n]
        out, (dA, dB) = bl_gradient(bl_gemm_overwritten, (A, B))
        @test out == ""
        @test dA ≈ 2 * (A * B) * B'
        @test dB ≈ 2 * A' * (A * B)
    end
    @testset "gemm! with alpha active and B overwritten, B '$tB', ($m, $k, $n)" for tB in "NT",
            (m, k, n) in ((2, 3, 4), (2, 4, 3), (2, 3, 0), (2, 0, 3))
        A = bl_mat(m, k)
        B = tB == 'N' ? bl_mat(k, n; s = 1) : bl_mat(n, k; s = 1)
        ab = [1.3]
        out, shadows = bl_gradient(bl_gemm_alpha, (A, B, ab); consts = (tB,))
        @test out == ""
        @testset "argument $i" for i in 1:3
            @test shadows[i] ≈ bl_central(bl_gemm_alpha, (A, B, ab), i; consts = (tB,)) atol = 1.0e-6
        end
    end
    # Before the repair, n = 0 crashed the process in this rule's loop.
    @testset "trmv! with a unit lower triangle, n = $n" for n in (0, 1, 3)
        A = bl_mat(n, n)
        x = collect(1.0:n)
        out, (dA, dx) = bl_gradient(bl_trmv, (A, x))
        @test out == ""
        @test dA ≈ bl_central(bl_trmv, (A, x), 1) atol = 1.0e-6
        @test dx ≈ bl_central(bl_trmv, (A, x), 2) atol = 1.0e-6
    end
    # Before the repair, an empty triangle (side 'L' with m = 0, side 'R' with n = 0)
    # looped in this rule without end.
    @testset "trmm! with a unit lower triangle, side $side, ($m, $n)" for side in "LR",
            (m, n) in ((0, 0), (0, 2), (2, 0), (2, 3))
        A = bl_mat(side == 'L' ? m : n, side == 'L' ? m : n)
        B = bl_mat(m, n; s = 1)
        out, (dA, dB) = bl_gradient(bl_trmm, (A, B); consts = (side,))
        @test out == ""
        @test dA ≈ bl_central(bl_trmm, (A, B), 1; consts = (side,)) atol = 1.0e-6
        @test dB ≈ bl_central(bl_trmm, (A, B), 2; consts = (side,)) atol = 1.0e-6
    end
    # With m or n = 0, gemv leaves y as it was: dy stays, dalpha and dbeta get nothing.
    @testset "gemv! with alpha and beta active, ($m, $n)" for (m, n) in ((2, 0), (0, 2), (2, 3))
        A = bl_mat(m, n)
        x = collect(1.0:n)
        y = [0.5 + i for i in 1:m]
        ab = [1.3, 0.7]
        out, shadows = bl_gradient(bl_gemv, (A, x, y, ab))
        @test out == ""
        @testset "argument $k" for k in 1:4
            @test shadows[k] ≈ bl_central(bl_gemv, (A, x, y, ab), k) atol = 1.0e-6
        end
    end
end
