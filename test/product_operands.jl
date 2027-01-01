# The derivative of `mul!(C, A, B, α, β)` when `A` and `B` share memory, and when one of them is a number.
using Enzyme, LinearAlgebra, Test

const M = [1.0 2.0 5.0; 3.0 4.0 1.0; 5.0 6.0 2.0]
const V = [2.0, 1.0, 3.0]

function weighted(C, A, B, α, β)
    D = copy(C)
    mul!(D, A, B, α, β)
    return sum(i * d for (i, d) in enumerate(D))
end

# The sum is linear in each scale.
slopes(C, A, B, α, β) = (
    weighted(C, A, B, α + 0.5, β) - weighted(C, A, B, α - 0.5, β),
    weighted(C, A, B, α, β + 0.5) - weighted(C, A, B, α, β - 0.5),
)

function check_slopes(C, A, B)
    for (α, β) in ((1.5, 2.5), (1.5, 0.0), (0.0, 1.0))
        right = slopes(C, A, B, α, β)
        grads = autodiff(Reverse, weighted, Active, Const(C), Const(A), Const(B), Active(α), Active(β))[1]
        @test grads[4] ≈ right[1]
        @test grads[5] ≈ right[2]
        @test autodiff(Forward, weighted, Const(C), Const(A), Const(B), Duplicated(α, 1.0), Const(β))[1] ≈ right[1]
        @test autodiff(Forward, weighted, Const(C), Const(A), Const(B), Const(α), Duplicated(β, 1.0))[1] ≈ right[2]
        # One scale has no derivative, and its value is known only at run time.
        @test autodiff(Reverse, weighted, Active, Const(C), Const(A), Const(B), Active(α), Const(β))[1][4] ≈ right[1]
        @test autodiff(Reverse, weighted, Active, Const(C), Const(A), Const(B), Const(α), Active(β))[1][5] ≈ right[2]
    end
    return
end

@testset "A matrix times itself" begin
    check_slopes(ones(3, 3), M', M)
    check_slopes(ones(3, 3), M, M)
    check_slopes(ones(3, 3), M, transpose(M))
end

@testset "A structured matrix that shares a vector" begin
    check_slopes(ones(3), Diagonal(V), V)
    check_slopes(ones(3, 3), Diagonal(V), Diagonal(V))
    check_slopes(ones(3), Bidiagonal(V, V[1:2], :U), V)
    check_slopes(ones(3), SymTridiagonal(V, V[1:2]), V)
end

@testset "A number" begin
    check_slopes(ones(3, 3), 3.0, M)
    check_slopes(ones(3, 3), M, 3.0)
    check_slopes(ones(3, 3), 2.0I, M)
    check_slopes(ones(3), 3.0, V)
end

# The lanes get a shadow of the number each.
@testset "A number in a batch" begin
    C = ones(3, 3)
    right = slopes(C, 3.0, M, 1.5, 2.5)
    lanes = autodiff(
        Forward, weighted, Const(C), Const(3.0), Const(M),
        BatchDuplicated(1.5, (1.0, 0.0)), BatchDuplicated(2.5, (0.0, 1.0)),
    )[1]
    @test collect(lanes) ≈ collect(right)
end

# A store through one argument that the other reads is still an error.
function through_both(x, a, b)
    a[1] = x
    return b[1] * x
end

@testset "A real loss is still an error" begin
    a = [1.0]
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, through_both, Active, Active(2.0), Const(a), Const(a))
end
