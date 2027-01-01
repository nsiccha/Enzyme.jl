using Enzyme, LinearAlgebra, Test

# `mul!(C, A', A, α, β)` computes one triangle and copies it over the other if `C` happens to be symmetric.
# The value is right, but the derivative with respect to `C` has to be that of the product, in which every
# entry of `C` counts once (src/compiler/symmetric_outputs.jl).

const SO_F = [sin(i + 2j) for i in 1:10, j in 1:4]
so_weights(n) = reshape(collect(1.0:(n * n)), n, n)
# The same matrix with gaps between its rows.
so_gapped(A) = view(repeat(A; inner = (2, 1)), 1:2:(2 * size(A, 1)), :)

# `NaN` if the value is not exactly symmetric, which Julia's own is: `cholesky` tests for it.
so_loss(C, symmetric) = symmetric && !issymmetric(C) ? NaN : sum(so_weights(size(C, 1)) .* C)
function so_inner(C, A, α, β, symmetric)
    mul!(C, transpose(A), A, α, β)
    return so_loss(C, symmetric)
end
function so_outer(C, A, α, β, symmetric)
    mul!(C, A, transpose(A), α, β)
    return so_loss(C, symmetric)
end
function so_adjoint(C, A, α, β, symmetric)
    mul!(C, A', A, α, β)
    return so_loss(C, symmetric)
end

so_outputs(n) = (zeros(n, n), Matrix(2.0I, n, n), [1.0 / (i + j) for i in 1:n, j in 1:n])
so_product(::typeof(so_outer), A) = A * transpose(A)
so_product(f, A) = transpose(A) * A
# The derivative of the loss with respect to `A`.
so_slope(::typeof(so_outer), A, α) = (W = so_weights(size(A, 1)); α * (W + W') * A)
so_slope(f, A, α) = (W = so_weights(size(A, 2)); α * A * (W + W'))

function so_check(f, A, C, α, β; symmetric = true, batches = true)
    n = size(C, 1)
    W, P = so_weights(n), so_product(f, A)
    value = sum(W .* (α .* P .+ β .* C))

    # Reverse, with every argument active.
    dC, dA = zeros(n, n), zero(Matrix(A))
    shadow = A isa SubArray ? so_gapped(zero(Matrix(A))) : dA
    grads, primal = autodiff(
        ReverseWithPrimal, f, Active, Duplicated(copy(C), dC), Duplicated(copy_like(A), shadow), Active(α), Active(β), Const(symmetric),
    )
    @test primal ≈ value
    @test dC ≈ β * W
    @test Matrix(shadow) ≈ so_slope(f, Matrix(A), α)
    @test grads[3] ≈ sum(W .* P)
    @test grads[4] ≈ sum(W .* C)

    # Reverse, with only `C` active.
    dC = zeros(n, n)
    autodiff(Reverse, f, Active, Duplicated(copy(C), dC), Const(A), Const(α), Const(β), Const(symmetric))
    @test dC ≈ β * W

    # Forward along a tangent that is not symmetric.
    T, S = [Float64(i - 2j) for i in 1:n, j in 1:n], Matrix(1.0I, n, n)
    tangent, primal = autodiff(ForwardWithPrimal, f, Duplicated(copy(C), copy(T)), Const(A), Const(α), Const(β), Const(symmetric))
    @test primal ≈ value
    @test tangent ≈ β * sum(W .* T)
    batches || return nothing

    # Batches in both modes.
    tangents = autodiff(Forward, f, BatchDuplicated(copy(C), (copy(T), copy(S))), Const(A), Const(α), Const(β), Const(symmetric))[1]
    @test collect(tangents) ≈ [β * sum(W .* T), β * sum(W .* S)]
    dCs = (zeros(n, n), zeros(n, n))
    autodiff(Reverse, f, Active, BatchDuplicated(copy(C), dCs), Const(A), Const(α), Const(β), Const(symmetric))
    @test dCs[1] ≈ β * W
    @test dCs[2] ≈ β * W
    return nothing
end
copy_like(A::Matrix) = copy(A)
copy_like(A::SubArray) = so_gapped(Matrix(A))

@testset "Output that is symmetric at the call" begin
    @testset "$f, $(size(A))" for (f, A) in (
            (so_inner, SO_F), (so_outer, Matrix(SO_F')), (so_adjoint, SO_F),
            (so_inner, SO_F[1:2, 1:2]), (so_inner, SO_F[1:3, 1:3]), (so_inner, SO_F[:, 1:1]),
        )
        n = f === so_outer ? size(A, 1) : size(A, 2)
        for C in so_outputs(n), (α, β) in ((1.0, 1.0), (1.5, 0.5))
            so_check(f, A, C, α, β; batches = f === so_inner)
        end
    end
    @testset "A with gaps" begin
        for C in so_outputs(4)
            so_check(so_inner, so_gapped(SO_F), C, 1.5, 0.5; symmetric = false, batches = false)
        end
    end
end

@testset "Output that is not symmetric, or is not read" begin
    C = [Float64(i + 3j) for i in 1:4, j in 1:4]
    for (α, β) in ((1.0, 1.0), (1.5, 0.5))
        so_check(so_inner, SO_F, C, α, β; symmetric = false)
    end
    for C in (C, zeros(4, 4)), β in (0.0, false)
        dC, dA = zeros(4, 4), zero(SO_F)
        autodiff(Reverse, so_inner, Active, Duplicated(copy(C), dC), Duplicated(copy(SO_F), dA), Const(1.5), Const(β), Const(true))
        @test iszero(dC)
        @test dA ≈ so_slope(so_inner, SO_F, 1.5)
    end
    # A scale of 0 with a derivative: its slope reads every entry of `C`.
    dC = zeros(4, 4)
    grads = autodiff(Reverse, so_inner, Active, Duplicated(copy(C), dC), Const(SO_F), Const(1.5), Active(0.0), Const(true))[1]
    @test iszero(dC)
    @test grads[4] ≈ sum(so_weights(4) .* C)
end

function so_view(C, A)
    mul!(view(C, 2:5, 1:4), transpose(A), A, 1.5, 0.5)
    return sum(reshape(1.0:25.0, 5, 5) .* C)
end
@testset "Other outputs" begin
    for mode in (Reverse, set_runtime_activity(Reverse))
        dC = zeros(4, 4)
        autodiff(mode, so_inner, Active, Duplicated(zeros(4, 4), dC), Const(SO_F), Const(1.5), Const(0.5), Const(true))
        @test dC ≈ 0.5 * so_weights(4)
    end
    dC = zeros(Float32, 4, 4)
    autodiff(Reverse, so_inner, Active, Duplicated(zeros(Float32, 4, 4), dC), Const(Float32.(SO_F)), Const(1.5f0), Const(0.5f0), Const(true))
    @test dC ≈ 0.5 * so_weights(4)
    dC, right = zeros(5, 5), collect(reshape(1.0:25.0, 5, 5))
    right[2:5, 1:4] .*= 0.5
    autodiff(Reverse, so_view, Active, Duplicated(zeros(5, 5), dC), Const(SO_F))
    @test dC ≈ right
end

# A product that rounds its two triangles in different ways, as the BLAS of some processors does.
function so_uneven!(C, tA::AbstractChar, tB::AbstractChar, A, B, α, β)
    product = tA == 'C' ? A' * B : transpose(A) * B
    for j in axes(C, 2), i in axes(C, 1)
        C[i, j] = (α * product[i, j] + β * C[i, j]) * (i > j ? 1 + 4eps() : 1.0)
    end
    return C
end
function so_even(C, A, α)
    Enzyme.Compiler.Interpreter.SymmetricProduct{false}(so_uneven!)(C, 'T', 'N', A, A, α, 0.5)
    return so_loss(C, true)
end
@testset "The value stays exactly symmetric" begin
    product!(hermitian) = Enzyme.Compiler.Interpreter.SymmetricProduct{hermitian}(so_uneven!)
    Z = SO_F .+ im .* cos.(SO_F)
    @test !issymmetric(so_uneven!(zeros(4, 4), 'T', 'N', SO_F, SO_F, 1.5, 0.5))
    @test issymmetric(product!(false)(zeros(4, 4), 'T', 'N', SO_F, SO_F, 1.5, 0.5))
    @test issymmetric(product!(false)(Matrix{ComplexF64}(I, 4, 4), 'T', 'N', Z, Z, 1.5im, 0.5))
    C = product!(true)(Matrix{ComplexF64}(I, 4, 4), 'C', 'N', Z, Z, 1.5, 0.5)
    @test ishermitian(C)
    @test C ≈ 1.5 * Z' * Z + 0.5I
    # These two results are not symmetric.
    C = product!(true)(Matrix{ComplexF64}(I, 4, 4), 'C', 'N', Z, Z, 1.5im, 0.5)
    @test C ≈ 1.5im * Z' * Z + 0.5I
    C = [Float64(i + 3j) for i in 1:4, j in 1:4]
    @test product!(false)(copy(C), 'T', 'N', SO_F, SO_F, 1.5, 0.5) ≈ 1.5 * SO_F' * SO_F + 0.5C

    dC = zeros(4, 4)
    autodiff(Reverse, so_even, Active, Duplicated(zeros(4, 4), dC), Const(SO_F), Const(1.5))
    @test dC ≈ 0.5 * so_weights(4)
    T = [Float64(i - 2j) for i in 1:4, j in 1:4]
    @test autodiff(Forward, so_even, Duplicated(zeros(4, 4), copy(T)), Const(SO_F), Const(1.5))[1] ≈ 0.5 * sum(so_weights(4) .* T)
end

# One entry of `C` at a time, which makes Julia compute both triangles.
@testset "Finite differences" begin
    C, h = Matrix(2.0I, 4, 4), 0.5
    dC = zeros(4, 4)
    autodiff(Reverse, so_inner, Active, Duplicated(copy(C), dC), Const(SO_F), Const(1.5), Const(0.5), Const(false))
    for i in eachindex(C)
        up, down = copy(C), copy(C)
        up[i] += h
        down[i] -= h
        @test dC[i] ≈ so_inner(up, SO_F, 1.5, 0.5, false) - so_inner(down, SO_F, 1.5, 0.5, false)
    end
end

# A later factorization needs a matrix that is exactly symmetric.
function so_logdet(C, A)
    mul!(C, transpose(A), A, 1.0, 1.0)
    return logdet(cholesky(C))
end
@testset "Cholesky factorization of the output" begin
    C, dC = Matrix(1.0I, 4, 4), zeros(4, 4)
    autodiff(Reverse, so_logdet, Active, Duplicated(copy(C), dC), Const(SO_F))
    right = inv(C + SO_F' * SO_F)
    @test dC + dC' ≈ 2right
end

# The library function on its own, and an output with a constant derivative.
@testset "mul! as the differentiated function" begin
    W = so_weights(4)
    C, dC = zeros(4, 4), copy(W)
    autodiff(Reverse, mul!, Const, Duplicated(C, dC), Const(transpose(SO_F)), Const(SO_F), Const(1.0), Const(0.5))
    @test dC ≈ 0.5W
    C, dC = zeros(4, 4), copy(W)
    autodiff(Forward, mul!, Const, Duplicated(C, dC), Const(transpose(SO_F)), Const(SO_F), Const(1.0), Const(0.5))
    @test C ≈ SO_F' * SO_F
    @test dC ≈ 0.5W
end

const SO_Z = SO_F .+ im .* cos.(SO_F)
so_real_loss(C) = (W = so_weights(size(C, 1)); sum(W .* real.(C)) + sum(W' .* imag.(C)))
function so_hermitian(C, A)
    mul!(C, A', A, 1.0, 1.0)
    return so_real_loss(C)
end
function so_complex_symmetric(C, A)
    mul!(C, transpose(A), A, 1.0, 1.0)
    return so_real_loss(C)
end
@testset "Complex, $f" for f in (so_hermitian, so_complex_symmetric)
    T, W = [complex(i - 2.0j, 3.0i + j) for i in 1:4, j in 1:4], so_weights(4)
    for C in (zeros(ComplexF64, 4, 4), Matrix{ComplexF64}(2.0I, 4, 4))
        @test autodiff(Forward, f, Duplicated(copy(C), copy(T)), Const(SO_Z))[1] ≈ so_real_loss(T)
        dC = zero(C)
        autodiff(Reverse, f, Active, Duplicated(copy(C), dC), Const(SO_Z))
        @test dC ≈ complex.(W, W')
    end
end
