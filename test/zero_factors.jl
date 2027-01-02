using Enzyme, LinearAlgebra, SparseArrays, Test

# Loops of LinearAlgebra and SparseArrays that leave out a term whose factor is zero. The sum does not
# need the term, but its derivative with respect to the factor does (src/compiler/zero_factors.jl).

# `A` with gaps between its rows, so that `A * B` does not reach BLAS.
gapped(A) = view(repeat(A; inner = (2, 1)), 1:2:(2 * size(A, 1)), :)

weighted(C) = sum(reshape(1.0:length(C), size(C)) .* C)
product(A, B) = weighted(A * B)

function scaled_product(A, B)
    C = ones(size(A, 1), size(B, 2))
    mul!(C, A, B, 2.0, 3.0)
    return weighted(C)
end

# The derivative of `loss(A, B)` with respect to `B`, one entry at a time in Forward.
function forward_gradient(loss, A, B)
    grad = zero(B)
    for i in eachindex(B)
        dB = zero(B)
        dB[i] = 1
        grad[i] = autodiff(Forward, loss, Const(A), Duplicated(copy(B), dB))[1]
    end
    return grad
end

function reverse_gradient(loss, A, B)
    dB = zero(B)
    value = autodiff(ReverseWithPrimal, loss, Active, Const(A), Duplicated(copy(B), dB))[2]
    @test value == loss(A, B)
    return dB
end

const FACTORS = [1.0 2.0 3.0; 4.0 5.0 6.5; 7.0 8.0 9.0]

@testset "Matrix products" begin
    integers = round.(Int, FACTORS)
    factors = Any[FACTORS, gapped(FACTORS), integers, Float32.(FACTORS), Symmetric(integers)]
    # Julia 1.10 to 1.12 have no product with this one: "matrix does not have contiguous columns".
    VERSION >= v"1.13-" && push!(factors, Symmetric(gapped(FACTORS)))
    for A in factors
        for B in ([1.0 2.0; 3.0 4.0; 5.0 6.0], [0.0 2.0; 3.0 -0.0; 0.0 6.0], zeros(3, 2))
            slope = transpose(Matrix(A)) * reshape(1.0:6.0, 3, 2)
            for (loss, scale) in ((product, 1), (scaled_product, 2))
                @test reverse_gradient(loss, A, B) ≈ scale * slope
                @test forward_gradient(loss, A, B) ≈ scale * slope
            end
        end
    end
end

# At these scales LinearAlgebra leaves out the scale itself as well (repair `scale_slopes`).
@testset "An active scale of $scale" for scale in (1.0, 0.0, 2.0)
    function scaled(A, B, α)
        C = zeros(size(A, 1), size(B, 2))
        mul!(C, A, B, α, false)
        return weighted(C)
    end
    for A in (gapped(FACTORS), round.(Int, FACTORS))
        B = [0.0 2.0; 3.0 0.0; 0.0 6.0]
        dB = zero(B)
        dα = autodiff(Reverse, scaled, Active, Const(A), Duplicated(B, dB), Active(scale))[1][3]
        @test dα ≈ product(A, B)
        @test dB ≈ scale * transpose(Matrix(A)) * reshape(1.0:6.0, 3, 2)
    end
end

@testset "Both matrices active, zeros in both" begin
    A = gapped([0.0 2.0; 3.0 0.0; 5.0 6.0])
    B = [0.0 2.0; 3.0 0.0]
    dA = view(zeros(6, 2), 1:2:6, :)
    dB = zero(B)
    autodiff(Reverse, product, Active, Duplicated(A, dA), Duplicated(B, dB))
    dC = reshape(1.0:6.0, 3, 2)
    @test dA == dC * transpose(B)
    @test dB == transpose(A) * dC
end

@testset "Batches" begin
    A = gapped(FACTORS)
    B = [0.0 2.0; 3.0 0.0; 0.0 6.0]
    slope = transpose(FACTORS) * reshape(1.0:6.0, 3, 2)
    dBs = (zero(B), zero(B))
    autodiff(Reverse, product, Active, Const(A), BatchDuplicated(B, dBs))
    @test dBs[1] ≈ slope
    @test dBs[2] ≈ slope
    tangents = (ones(3, 2), [1.0 0.0; 0.0 0.0; 0.0 0.0])
    grads = autodiff(Forward, product, Const(A), BatchDuplicated(B, tangents))[1]
    @test grads[1] ≈ sum(slope)
    @test grads[2] ≈ slope[1]
end

@testset "Complex numbers" begin
    A = gapped(complex.(FACTORS, 1.0))
    slope = conj.(repeat(sum(A; dims = 1)[:], 1, 2))
    loss(A, B) = real(sum(A * B))
    for B in ([0.0im 2.0 + 1.0im; 3.0 + 0.0im 0.0im; 0.0im 1.0im], zeros(ComplexF64, 3, 2))
        dB = zero(B)
        autodiff(Reverse, loss, Active, Const(A), Duplicated(copy(B), dB))
        @test dB ≈ slope
        for i in eachindex(B), unit in (1.0 + 0.0im, 1.0im)
            tangent = zero(B)
            tangent[i] = unit
            derivative = autodiff(Forward, loss, Const(A), Duplicated(copy(B), tangent))[1]
            @test derivative ≈ real(conj(slope[i]) * unit)
        end
    end
    # Only one part of the zero has a derivative.
    real_part(A, x) = loss(A, complex.(reshape(x, 3, 1), 0.0))
    imaginary_part(A, x) = loss(A, complex.(0.0, reshape(x, 3, 1)))
    @test reverse_gradient(real_part, A, [0.0, 1.0, 0.0]) ≈ real.(slope[:, 1])
    @test reverse_gradient(imaginary_part, A, [0.0, 1.0, 0.0]) ≈ imag.(slope[:, 1])
end

@testset "A real matrix and a complex scale" begin
    # Since Julia 1.12 the scaled entry of `B` is a real or a complex number, and these go to the loop.
    function complex_scale(A, B)
        C = zeros(ComplexF64, size(A, 1), size(B, 2))
        mul!(C, A, B, 2.0 + 1.0im, false)
        return real(sum(C))
    end
    for A in (FACTORS, complex.(FACTORS, 1.0), gapped(FACTORS))
        slope = repeat(real.((2.0 + 1.0im) .* vec(sum(A; dims = 1))), 1, 2)
        for B in ([1.0 2.0; 3.0 4.0; 5.0 6.0], [0.0 2.0; 3.0 0.0; 0.0 6.0])
            @test reverse_gradient(complex_scale, A, B) ≈ slope
            @test forward_gradient(complex_scale, A, B) ≈ slope
        end
    end
end

# The calls of a derivative that Enzyme differentiates only when they run.
function calls_at_run_time(run)
    found = String[]
    for derivative in Enzyme.derivative_report(run).derivatives
        for finding in something(derivative.findings, ())
            finding.kind === :enzyme_runtime_fallback && push!(found, finding.callee)
        end
    end
    return found
end

# LinearAlgebra has functions of its own for a matrix times its transpose or adjoint. It tests whether
# both are one matrix when the product runs, so the code for two views of one type has these calls too.
@testset "A matrix times its own transpose" begin
    weights = reshape(1.0:16.0, 4, 4)
    own(A) = real(sum(weights .* (transpose(A) * A)))
    own_adjoint(A) = real(sum(weights .* (A' * A)))
    own_reversed(A) = real(sum(weights .* (A * transpose(A))))
    other(A, B) = real(sum(weights .* (transpose(A) * B)))
    W = weights + transpose(weights)
    rows = [sin(i + 2j) for i in 1:5, j in 1:4]
    rows[1, 2] = rows[5, 3] = 0
    complex_rows = complex.(rows, cos.(rows))
    complex_rows[2, 2] = 0
    shadow(A) = view(zeros(eltype(A), 2 * size(A, 1), size(A, 2)), 1:2:(2 * size(A, 1)), :)
    for (loss, M, slope) in (
            (own, rows, rows * W), (own_adjoint, rows, rows * W),
            (own_reversed, permutedims(rows), W * permutedims(rows)),
            (own, complex_rows, conj.(complex_rows) * W),
            (own_adjoint, complex_rows, complex_rows * W),
        )
        for (A, dA) in ((gapped(M), shadow(M)), (M, zero(M)))
            found = calls_at_run_time(() -> autodiff(Reverse, loss, Active, Duplicated(A, dA)))
            @test isempty(found)
            @test dA ≈ slope
        end
    end
    A, B = gapped(rows), gapped(rows .+ 1)
    dA, dB = shadow(rows), shadow(rows)
    found = calls_at_run_time(() -> autodiff(Reverse, other, Active, Duplicated(A, dA), Duplicated(B, dB)))
    @test isempty(found)
    @test dA ≈ B * transpose(weights)
    @test dB ≈ A * weights
end

form(A, y) = dot([1.0, 2.0, 3.0], A, y)

@testset "dot(x, A, y) with $(nameof(typeof(A)))" for A in (
        FACTORS, UpperTriangular(FACTORS), UnitUpperTriangular(FACTORS), LowerTriangular(FACTORS),
        UnitLowerTriangular(FACTORS), UpperHessenberg(FACTORS), sparse(FACTORS),
    )
    slope = transpose(Matrix(A)) * [1.0, 2.0, 3.0]
    for y in ([1.0, 2.0, 3.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0])
        @test reverse_gradient(form, A, y) ≈ slope
        @test forward_gradient(form, A, y) ≈ slope
        # The method itself, without a caller.
        dy = zero(y)
        autodiff(Reverse, dot, Active, Const([1.0, 2.0, 3.0]), Const(A), Duplicated(copy(y), dy))
        @test dy ≈ slope
    end
end

# On Julia 1.11 the value itself is wrong: a column is left out if only one of both entries is zero.
if !(v"1.11-" <= VERSION < v"1.12-")
    @testset "dot(x, A, y) with a symmetric sparse matrix" begin
        S = [1.0 2.0 3.0; 2.0 5.0 6.0; 3.0 6.0 9.0]
        quadratic(A, x) = dot(x, A, x)
        column(A, y) = dot([0.0, 1.0, 0.0], A, y)
        for A in (Symmetric(sparse(S)), Symmetric(sparse(S), :L), Hermitian(sparse(S)))
            for x in ([1.0, 2.0, 3.0], [0.0, 2.0, 0.0])
                @test reverse_gradient(quadratic, A, x) ≈ 2 * S * x
                @test forward_gradient(quadratic, A, x) ≈ 2 * S * x
                @test reverse_gradient(column, A, x) ≈ S[:, 2]
                @test forward_gradient(column, A, x) ≈ S[:, 2]
            end
        end
        # The column with the `Inf` stays out of the value.
        S[1, 3] = Inf
        @test quadratic(Symmetric(sparse(S)), [0.0, 2.0, 0.0]) == 20
        @test reverse_gradient(quadratic, Symmetric(sparse(S)), [0.0, 2.0, 0.0]) ≈ [8.0, 20.0, 24.0]
    end
end

sparse_product(A, x) = weighted(A * SparseVector(3, [1, 2, 3], x))

@testset "Stored zeros of a sparse vector" for A in (FACTORS, sparse(FACTORS))
    slope = transpose(FACTORS) * [1.0, 2.0, 3.0]
    for x in ([1.0, 2.0, 3.0], [0.0, 2.0, 0.0])
        @test reverse_gradient(sparse_product, A, x) ≈ slope
        @test forward_gradient(sparse_product, A, x) ≈ slope
    end
end

function scaled_identity(c, s)
    C = [1.0 2.0; 3.0 4.0]
    mul!(C, c, UniformScaling(s), 1.0, 2.0)
    return weighted(C)
end

@testset "A multiple of the identity" for s in (0.0, 1.5)
    @test autodiff(Reverse, scaled_identity, Active, Const(3.0), Active(s))[1][2] == 15.0
    @test autodiff(Forward, scaled_identity, Const(3.0), Duplicated(s, 1.0))[1] == 15.0
end

@testset "Values are Julia's own beside Inf and NaN" begin
    # Since Julia 1.11 the product leaves out `Inf * 0`, and the value has to do so here too.
    A = gapped([1.0 Inf; 2.0 NaN; 3.0 4.0])
    B = [1.0 2.0; 0.0 0.0]
    dB = zero(B)
    value = autodiff(ReverseWithPrimal, product, Active, Const(A), Duplicated(B, dB))[2]
    @test isequal(value, product(A, B))
    dy = zeros(2)
    y = [2.0, 0.0]
    square = [1.0 Inf; 2.0 4.0]
    entries(A, y) = dot([1.0, 2.0], A, y)
    value = autodiff(ReverseWithPrimal, entries, Active, Const(square), Duplicated(y, dy))[2]
    @test isequal(value, entries(square, y))
    isfinite(value) && @test dy[1] == 5.0
    rational = gapped(Rational{Int}[1 1 // 0; 2 3; 4 5])
    dB2 = zero(B)
    value = autodiff(ReverseWithPrimal, product, Active, Const(rational), Duplicated(B, dB2))[2]
    @test isequal(value, product(rational, B))
    @static if VERSION >= v"1.11-"
        @test isfinite(product(A, B))
        # The finite rows count, and the terms that stay out of the value have no slope.
        @test dB == [14.0 32.0; 12.0 24.0]
    end
end

@static if VERSION >= v"1.11-"
    @testset "A constant zero factor is still left out" begin
        # The slope of `log` at 0 is infinite, and `Inf * 0` would be NaN. Three rows, since Julia has a
        # formula of its own for two matrices of size 2 x 2, which leaves nothing out.
        A = gapped([1.0 2.0; 3.0 4.0; 5.0 6.0])
        dA = view(zeros(6, 2), 1:2:6, :)
        logs(A, B) = sum(log, A * B)
        autodiff(Reverse, logs, Active, Duplicated(A, dA), Const([1.0 0.0; 0.0 0.0]))
        @test dA ≈ [1.0 0.0; 1 / 3 0.0; 1 / 5 0.0]
        # Dense matrices, but BLAS has no product of `Float32` matrices with a `Float64` scale.
        function scaled_logs(A, B)
            C = zeros(Float32, 3, 2)
            mul!(C, A, B, 2.0, false)
            return sum(log, C)
        end
        A = Float32[1 2; 3 4; 5 6]
        dA = zero(A)
        autodiff(Reverse, scaled_logs, Active, Duplicated(A, dA), Const(Float32[1 0; 0 0]))
        @test dA ≈ Float32[1 0; 1 / 3 0; 1 / 5 0]
    end
end
