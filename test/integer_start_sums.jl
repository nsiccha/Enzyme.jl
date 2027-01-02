using Enzyme, Test

# A sum that starts with `s = 0` is the integer 0 for an empty array and a float otherwise, so Julia
# returns `Union{Int64, Float64}`, both through one slot. LLVM writes that slot in several ways, and
# each stopped Forward and Reverse with an `IllegalTypeAnalysisException`. Repair `integer_start_sums`.

# Julia 1.12 and 1.13: one store of a PHI of the integer and the float, reached from conditional branches.
@noinline iss_sum(x) = (
    s = 0; for i in eachindex(x)
        s += x[i]^2
    end; s
)
@noinline iss_sum_inbounds(x) = (
    s = 0; @inbounds for i in eachindex(x)
        s += x[i]^2
    end; s
)
@noinline iss_sum_values(x) = (
    s = 0; for v in x
        s += v^2
    end; s
)
iss_plain(x) = iss_sum(x) + 0.0
iss_convert(x) = Float64(iss_sum(x))
iss_inbounds(x) = iss_sum_inbounds(x) + 0.0
iss_values(x) = iss_sum_values(x) + 0.0
# The union is used twice, and beside another number.
iss_square(x) = (s = iss_sum(x); s * s + 0.0)
iss_scaled(x) = 3 * iss_sum(x) + sum(x)
# The same loop without a call.
@inline iss_sum_inline(x) = (
    s = 0; for i in eachindex(x)
        s += x[i]^2
    end; s
)
iss_inline(x) = iss_sum_inline(x) + 0.0

# The integer 1 has the bits of a tiny `Float64`, which LLVM 18 and later store for it.
@noinline iss_prod(x) = (
    s = 1; for i in eachindex(x)
        s *= x[i]
    end; s
)
iss_product(x) = iss_prod(x) + 0.0

# The function writes to an array too. On Julia 1.10 the loop then carries the sum as an integer
# beside a test of what it is, and in Forward the function has a second return.
@noinline iss_sum_writes(y, x) = (
    s = 0; for i in eachindex(x)
        y[i] = 2 * x[i]; s += x[i]^2
    end; s
)
iss_writes(x) = (y = zeros(length(x)); s = iss_sum_writes(y, x); s + sum(y))

# The integer is a constant in a box and the float is in the slot.
@noinline iss_first(x) = (isempty(x) && return 0; x[1]^2)
iss_early(x) = iss_first(x) + 0.0
@noinline iss_up_to_two(x) = (length(x) == 0 && return 0; length(x) == 1 && return x[1]; x[1] * x[2])
iss_three(x) = iss_up_to_two(x) + 0.0

# A `Float32` beside an `Int64`: LLVM stores the integer 0 in two halves.
iss_narrow(x) = iss_sum_values(x) + 0.0f0

function iss_forward(f, x)
    grad = zero(x)
    for i in eachindex(x)
        dx = zero(x)
        dx[i] = 1
        grad[i] = autodiff(Forward, f, Duplicated(copy(x), dx))[1]
    end
    return grad
end

function iss_reverse(f, x)
    dx = zero(x)
    _, value = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx))
    return value, dx
end

@testset "$name" for (name, f, value, grad) in (
        ("A sum", iss_plain, x -> sum(abs2, x), x -> 2 .* x),
        ("A sum that is converted", iss_convert, x -> sum(abs2, x), x -> 2 .* x),
        ("A sum with @inbounds", iss_inbounds, x -> sum(abs2, x), x -> 2 .* x),
        ("A sum over the values", iss_values, x -> sum(abs2, x), x -> 2 .* x),
        ("A sum that is squared", iss_square, x -> sum(abs2, x)^2, x -> 4 * sum(abs2, x) .* x),
        ("A sum beside another number", iss_scaled, x -> 3 * sum(abs2, x) + sum(x), x -> 6 .* x .+ 1),
        ("A sum without a call", iss_inline, x -> sum(abs2, x), x -> 2 .* x),
        ("A product", iss_product, prod, x -> [prod(x[[1:(i - 1); (i + 1):end]]) for i in eachindex(x)]),
        ("A sum in a function that writes", iss_writes, x -> sum(abs2, x) + 2 * sum(x), x -> 2 .* x .+ 2),
        ("An early return", iss_early, x -> isempty(x) ? 0.0 : x[1]^2, x -> [i == 1 ? 2 * x[1] : 0.0 for i in eachindex(x)]),
        (
            "Two early returns", iss_three, x -> isempty(x) ? 0.0 : prod(x[1:min(end, 2)]),
            x -> [length(x) == 1 ? 1.0 : i <= 2 ? x[3 - i] : 0.0 for i in eachindex(x)],
        ),
    )
    for x in (Float64[], [1.5], [2.0, -3.0], [1.0, 2.0, 0.5, 3.0])
        @test iss_forward(f, x) ≈ grad(x)
        primal, dx = iss_reverse(f, x)
        @test primal ≈ value(x)
        @test dx ≈ grad(x)
    end
    # An empty array has no direction to ask for, but Forward must still run.
    @test autodiff(Forward, f, Duplicated(Float64[], Float64[]))[1] == 0
end

@testset "A Float32 sum" begin
    for x in (Float32[], Float32[1.5], Float32[1, 2, 3])
        @test iss_forward(iss_narrow, x) ≈ 2 .* x
        primal, dx = iss_reverse(iss_narrow, x)
        @test primal === sum(abs2, x; init = 0.0f0)
        @test dx ≈ 2 .* x
    end
end

@testset "Several directions at once" begin
    x = [1.0, 2.0, 3.0]
    ds = ([1.0, 0.0, 0.0], [0.0, 1.0, 1.0])
    @test collect(autodiff(Forward, iss_plain, BatchDuplicated(x, ds))[1]) ≈ [2.0, 10.0]
    @test collect(autodiff(Forward, iss_early, BatchDuplicated(x, ds))[1]) ≈ [2.0, 0.0]
end
