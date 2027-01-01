using Enzyme, LinearAlgebra, SparseArrays, Test

# LinearAlgebra leaves a scale of 0 or 1 out of the computation in `mul!(C, A, B, α, β)`, `axpy!` and
# `axpby!`. The value does not need it there, but its derivative does (src/compiler/scale_slopes.jl).

# `A` with gaps between its rows, so that a product with it does not reach BLAS.
gapped(A) = view(repeat(A; inner = (2, 1)), 1:2:(2 * size(A, 1)), :)
counted(dims...) = reshape(collect(1.0:prod(dims)), dims)

weighted(C) = sum(i * real(c) + 0.5i * imag(c) for (i, c) in enumerate(C))

function product(scales, C, A, B)
    D = copy(C)
    mul!(D, A, B, scales[1], scales[2])
    return weighted(D)
end

function vector_sum(scales, x, y)
    z = copy(y)
    axpy!(scales[1], x, z)
    return weighted(z)
end

function range_sum(scales, x, y)
    z = copy(y)
    axpy!(scales[1], x, 1:2, z, 2:3)
    return weighted(z)
end

function scaled_sum(scales, x, y)
    z = copy(y)
    axpby!(scales[1], x, scales[2], z)
    return weighted(z)
end

# Compare both modes with a central difference, which is exact up to rounding, as `f` is linear in each
# scale. The value has to be the one that Julia computes.
function check_scales(f, scales, args...)
    right = map(eachindex(scales)) do i
        h = [j == i ? 0.5 : 0.0 for j in eachindex(scales)]
        f(scales + h, args...) - f(scales - h, args...)
    end
    for mode in (ReverseWithPrimal, ForwardWithPrimal)
        result = Enzyme.gradient(mode, f, scales, map(Const, args)...)
        @test isequal(result.val, f(scales, args...))
        @test collect(result.derivs[1]) ≈ right atol = 1.0e-10
    end
    return nothing
end

const TALL = [1.0 2.0 5.0; 3.0 4.0 1.0; 5.0 6.0 2.0; 7.0 8.0 3.0]
const LEFT = [1.0 2.0 5.0; 3.0 4.0 1.0; 5.0 6.0 2.0]
const RIGHT = [2.0 1.0 3.0; 1.0 5.0 2.0; 4.0 1.0 1.0]
const ENTRIES = [1.0, 2.0, 3.0]
const SCALES = ((0.0, 1.0), (0.0, 2.0), (0.0, 0.0), (-0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (-1.0, 1.0), (1.5, 0.0), (1.5, 1.0), (1.5, 2.5))

function check_product(C, A, B)
    for scales in SCALES
        check_scales(product, collect(scales), C, A, B)
    end
    return nothing
end

@testset "Products of dense matrices" begin
    check_product(counted(4, 3), TALL, RIGHT)
    check_product(counted(4, 3), gapped(TALL), RIGHT)
    check_product(counted(2, 2), LEFT[1:2, 1:2], RIGHT[1:2, 1:2])
    check_product(complex.(counted(4, 3)), complex.(TALL, 1.0), complex.(RIGHT, 2.0))
    check_product(counted(4), gapped(TALL), ENTRIES)
end

@testset "Products with structured matrices" begin
    check_product(counted(3, 3), UpperTriangular(LEFT), RIGHT)
    check_product(counted(3, 3), Diagonal(ENTRIES), RIGHT)
    check_product(counted(3, 3), RIGHT, Diagonal(ENTRIES))
    check_product(counted(3, 3), Bidiagonal(ENTRIES, [4.0, 5.0], :U), RIGHT)
end

@testset "Products with a sparse matrix" begin
    check_product(counted(4), sparse(TALL), ENTRIES)
    check_product(counted(4, 3), TALL, sparse(RIGHT))
end

@testset "axpy! and axpby! with $(typeof(x))" for x in ([1, 2, 3, 4], view(TALL', 1, :), sparse([1.0, 0.0, 4.0]))
    y = counted(size(x)...)
    for α in (0.0, -0.0, 1.0, -1.0, 1.5)
        check_scales(vector_sum, [α], x, y)
    end
    for scales in SCALES
        check_scales(scaled_sum, collect(scales), x, y)
    end
end

@testset "axpy! with ranges" for α in (0.0, 1.5)
    check_scales(range_sum, [α], [1, 2], counted(4))
end

# Every argument has a derivative, and both scales are left out. A diagonal matrix compiles fast.
@testset "All arguments active" for (α, β) in SCALES
    A, B, C, x = Diagonal(copy(ENTRIES)), copy(RIGHT), counted(3, 3), [α, β]
    dA, dB, dC, dx = Diagonal(zeros(3)), zero(B), zero(C), zero(x)
    seed = counted(3, 3)
    autodiff(Reverse, product, Active, Duplicated(x, dx), Duplicated(C, dC), Duplicated(A, dA), Duplicated(B, dB))
    @test dA.diag ≈ α * diag(seed * B')
    @test dB ≈ α * A' * seed
    @test dC ≈ β * seed
    @test dx ≈ [dot(seed, A * B), dot(seed, C)]
    tA, tB, tC = Diagonal(ones(3)), ones(3, 3), ones(3, 3)
    tangent = autodiff(Forward, product, Duplicated(x, [2.0, 3.0]), Duplicated(C, tC), Duplicated(A, tA), Duplicated(B, tB))[1]
    @test tangent ≈ dot(seed, β * tC + α * (tA * B + A * tB) + 2 * A * B + 3 * C)
end

@testset "Batches in Forward" begin
    A, C = Diagonal(ENTRIES), counted(3, 3)
    x = BatchDuplicated([0.0, 1.0], ([1.0, 0.0], [-2.0, 1.0]))
    tangents = autodiff(Forward, product, x, Const(C), Const(A), Const(RIGHT))[1]
    @test collect(tangents) ≈ [dot(C, A * RIGHT), dot(C, C) - 2 * dot(C, A * RIGHT)]
end

# The product is written into an array of the caller, whose derivative is given.
function product_into!(C, A, B, x)
    mul!(C, A, B, x[1], x[2])
    return nothing
end

@testset "Batches in Reverse" begin
    C, x = counted(4, 3), [0.0, 1.0]
    seeds = (counted(4, 3), ones(4, 3))
    dxs = (zeros(2), zeros(2))
    autodiff(Reverse, product_into!, Const, BatchDuplicated(copy(C), copy.(seeds)), Const(round.(Int, TALL)), Const(RIGHT), BatchDuplicated(x, dxs))
    for (seed, dx) in zip(seeds, dxs)
        @test dx ≈ [dot(seed, TALL * RIGHT), dot(seed, C)]
    end
end

# The arrays change after the call, and in the next round of the loop.
function repeated(A, x)
    C, B = ones(size(A)), ones(3, 3)
    for k in 1:3
        mul!(C, A, B, x[k], x[3 + k])
        B .= k
    end
    return weighted(C)
end

@testset "A loop that overwrites its operands" begin
    x = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    for A in (TALL, Diagonal(ENTRIES))
        right = map(eachindex(x)) do i
            h = [j == i ? 0.5 : 0.0 for j in eachindex(x)]
            repeated(A, x + h) - repeated(A, x - h)
        end
        @test Enzyme.gradient(Reverse, repeated, Const(A), x)[2] ≈ right
        @test collect(Enzyme.gradient(Forward, repeated, Const(A), x)[2]) ≈ right
    end
end

# Without a caller whose call could be replaced: `mul!` itself, and a method found only at run time.
@testset "The library function itself" for A in (TALL, Diagonal(ENTRIES)), (α, β) in SCALES
    C, seed = counted(size(A)...), ones(size(A))
    grads = autodiff(Reverse, mul!, Const, Duplicated(copy(C), copy(seed)), Const(A), Const(RIGHT), Active(α), Active(β))[1]
    @test grads[4] ≈ sum(A * RIGHT)
    @test grads[5] ≈ sum(C)
    dC = zeros(size(A))
    autodiff(Forward, mul!, Const, Duplicated(copy(C), dC), Const(A), Const(RIGHT), Duplicated(α, 1.0), Duplicated(β, 2.0))
    @test dC ≈ A * RIGHT + 2 * C
end

function untyped_product(x, operands)
    C = counted(4, 3)
    mul!(C, operands[1], operands[2], x[1], x[2])
    return weighted(C)
end

@testset "A method found at run time" for x in ([0.0, 1.0], [1.0, 0.0])
    operands = Any[gapped(TALL), RIGHT]
    right = [weighted(TALL * RIGHT), weighted(counted(4, 3))]
    @test Enzyme.gradient(Reverse, untyped_product, x, Const(operands))[1] ≈ right
    @test collect(Enzyme.gradient(Forward, untyped_product, x, Const(operands))[1]) ≈ right
end

@testset "A complex scale" begin
    loss(A, B, α) = real(sum(mul!(ones(ComplexF64, 4, 3), A, B, α, 1.0)))
    A, B = complex.(TALL, 1.0), complex.(RIGHT, 2.0)
    for α in (0.0im, 1.0 + 0.0im, 0.5 + 2.0im)
        @test autodiff(Reverse, loss, Active, Const(A), Const(B), Active(α))[1][3] ≈ conj(sum(A * B))
    end
end

@testset "Values are Julia's own beside Inf and NaN" begin
    # At `α == 0` the product stays out of the value, so `0 * Inf` does not make it NaN.
    A, B = gapped([1.0 Inf; 2.0 NaN; 3.0 4.0]), [1.0 2.0; 0.0 3.0]
    C = [1.0 -0.0; 0.0 2.0; 3.0 4.0]
    for (α, β) in SCALES
        result = mul!(copy(C), A, B, α, β)
        for scales in ((Active(α), Const(β)), (Const(α), Active(β)))
            D = copy(C)
            into(D, A, B, α, β) = (mul!(D, A, B, α, β); nothing)
            autodiff(Reverse, into, Const, Duplicated(D, zero(D)), Const(A), Const(B), scales...)
            @test isequal(D, result)
        end
    end
    @test all(isfinite, mul!(copy(C), A, B, 0.0, 2.0))
    @test isequal(axpy!(0.0, [Inf, 1.0], [-0.0, 2.0]), [-0.0, 2.0])
end

@testset "A constant zero scale still returns early" begin
    # The slope of `log` at 0 is infinite, so reading the product would give NaN.
    A = gapped([1.0 2.0; 3.0 4.0])
    dA = view(zeros(4, 2), 1:2:4, :)
    logs(A, B, α, β) = sum(log, mul!([1.0 1.0; 1.0 1.0], A, B, α, β))
    autodiff(Reverse, logs, Active, Duplicated(A, dA), Const([Inf 0.0; 0.0 0.0]), Const(0.0), Const(2.0))
    @test dA == zeros(2, 2)
end
