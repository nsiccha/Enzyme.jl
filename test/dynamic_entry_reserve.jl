using Enzyme, Test

# A loop whose trip count is only known when it exits (a counted loop that can
# also return early, a loop with a break) grows its reverse caches while it
# runs: a cache of its own from two elements, reallocated as the iteration
# count passes 1, 3, 5, 9, 17, ..., and a packed dynamic chunk from sixteen.
# With the repair `dynamic_entry_reserve` the caches are reserved where the
# loop is entered for the iterations its exits with a computable bound allow,
# at most 256 bytes per buffer, and grow only past that. The reservation is
# small because every entry of a loop keeps its buffers until the reverse pass.
# Every case compares the derivative with the same code compiled with the
# option off, exactly, for a combined and a split derivative.

const RESERVE = Enzyme.has_dogfood_repair(:dynamic_entry_reserve)

function without_reservation(f)
    Enzyme.API.EnzymeSetCLBool(:EnzymeReserveDynamicCaches, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymeReserveDynamicCaches, true)
    end
end

function split_gradient(f, x, consts...)
    args = (Duplicated(copy(x), zero(x)), map(Const, consts)...)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, value, _ = fwd(Const(f), args...)
    rev(Const(f), args..., one(value), tape)
    return value, args[1].dval
end

function combined_gradient(f, x, consts...)
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), map(Const, consts)...)
    return result[2], dx
end

# Counted, with an early return: each value read is overwritten, so cached.
for name in (:early_rows, :early_rows_off)
    @eval function $name(x, n, limit)
        total = zero(eltype(x))
        @inbounds for i in 1:n
            v = x[i]
            v > limit && return total
            sq = v * v
            x[i] = sq
            total += sq * sin(v)
        end
        return total
    end
end

# A loop with a break, over the whole array.
for name in (:until_large, :until_large_off)
    @eval function $name(x, stop)
        total = zero(eltype(x))
        @inbounds for i in eachindex(x)
            v = x[i]
            sq = v * v
            x[i] = sq
            total += sq * cos(v)
            sq > stop && break
        end
        return total
    end
end

# A nest whose outer loop is counted but can return from the inner one: the
# packed caches of the nest have a dynamic root.
for name in (:checked_rows, :checked_rows_off)
    @eval function $name(x, lengths, limit)
        total = zero(eltype(x))
        @inbounds for i in eachindex(lengths)
            s = x[1]
            for j in 1:lengths[i]
                v = x[j]
                v > limit && return total
                x[j] = v * s
                total += v * v
            end
        end
        return total
    end
end

@testset "Dynamic loops reserve their caches where they are entered" begin
    for T in (Float64, Float32)
        x = T[0.9, 1.1, 0.7, 1.3, 0.8, 1.2]
        for (n, limit) in ((6, T(10)), (6, T(1.2)), (1, T(10)), (0, T(10))), gradient in (combined_gradient, split_gradient)
            value, g = gradient(early_rows, x, n, limit)
            @test value == early_rows(copy(x), n, limit)
            if RESERVE
                @test (value, g) == without_reservation(() -> gradient(early_rows_off, x, n, limit))
            end
        end
        for stop in (T(100), T(1.0), T(0.5)), gradient in (combined_gradient, split_gradient)
            value, g = gradient(until_large, x, stop)
            @test value == until_large(copy(x), stop)
            if RESERVE
                @test (value, g) == without_reservation(() -> gradient(until_large_off, x, stop))
            end
        end
        for lengths in ([3, 0, 1, 4, 2, 5], Int[], [6, 6]), limit in (T(10), T(1.2)), gradient in (combined_gradient, split_gradient)
            value, g = gradient(checked_rows, x, lengths, limit)
            @test value ≈ checked_rows(copy(x), lengths, limit)
            if RESERVE
                @test (value, g) == without_reservation(() -> gradient(checked_rows_off, x, lengths, limit))
            end
        end
    end
    # At and past the reservation: 256 bytes hold 32 iterations of one cached
    # value, so 32 iterations fill it, 33 grow the cache once and 20000 ten
    # times. An early exit with a large bound reserves 256 bytes, not the bound.
    x = collect(range(0.5, 1.5; length = 20000))
    for (n, limit) in ((20000, 10.0), (20000, 0.6), (32, 10.0), (33, 10.0)), gradient in (combined_gradient, split_gradient)
        value, g = gradient(early_rows, x, n, limit)
        if RESERVE
            @test (value, g) == without_reservation(() -> gradient(early_rows_off, x, n, limit))
        end
        # d/dv of v^2 sin(v) for the elements processed before an early exit.
        k = something(findfirst(>(limit), view(x, 1:n)), n + 1) - 1
        expected = zeros(length(x))
        for i in 1:k
            expected[i] = 2x[i] * sin(x[i]) + x[i]^2 * cos(x[i])
        end
        @test g ≈ expected
    end
    # A loop with a break past its reservation, leaving at the end of the array
    # and from its middle.
    for stop in (100.0, 2.0), gradient in (combined_gradient, split_gradient)
        value, g = gradient(until_large, x, stop)
        @test value == until_large(copy(x), stop)
        if RESERVE
            @test (value, g) == without_reservation(() -> gradient(until_large_off, x, stop))
        end
        k = something(findfirst(v -> v * v > stop, x), length(x))
        expected = zeros(length(x))
        for i in 1:k
            expected[i] = 2x[i] * cos(x[i]) - x[i]^2 * sin(x[i])
        end
        @test g ≈ expected
    end
    # A nest at and past what its buffers reserve. Rows of 20000 and of 3000
    # cached values outgrow the 256 bytes reserved where a row is entered while
    # the row runs; six rows of 20 fit what a row reserves, so the buffer grows
    # only where a later row is entered. A split derivative's tape must still
    # find the buffers after they moved. Row i scales x[j] by x[1] and squares
    # x[1], so r rows return the sum over i of x[1]^(2^i) + x[1]^(2^i - 2) * S
    # with S the sum of the squares of x[2:end]. At x[1] == 1 its derivative is
    # 2r x[j] at j > 1 and (2^(r + 1) - 2) + (2^(r + 1) - 2 - 2r) S at 1. A row
    # that returns at its first element above the limit leaves 2 x[j] for the
    # elements before it.
    for (len, rows) in ((20000, 2), (3000, 6), (20, 6))
        x = collect(range(1.0, 1.01; length = len))
        lengths = fill(len, rows)
        for limit in (10.0, 1.005), gradient in (combined_gradient, split_gradient)
            value, g = gradient(checked_rows, x, lengths, limit)
            @test value ≈ checked_rows(copy(x), lengths, limit)
            if RESERVE
                @test (value, g) == without_reservation(() -> gradient(checked_rows_off, x, lengths, limit))
            end
            if limit == 10.0
                @test g[2:end] ≈ (2 * rows) .* x[2:end]
                @test g[1] ≈ (2^(rows + 1) - 2) + (2^(rows + 1) - 2 - 2 * rows) * sum(abs2, view(x, 2:len))
            else
                k = findfirst(>(limit), x) - 1
                @test g[1:k] ≈ 2 .* x[1:k]
                @test all(iszero, view(g, (k + 1):len))
            end
        end
    end
    # Central differences through both exits.
    x = [0.9, 1.1, 0.7, 1.3, 0.8, 1.2]
    direction = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
    h = 1.0e-6
    for limit in (10.0, 1.2)
        _, g = combined_gradient(early_rows, x, 6, limit)
        fd = (early_rows(x .+ h .* direction, 6, limit) - early_rows(x .- h .* direction, 6, limit)) / 2h
        @test sum(g .* direction) ≈ fd rtol = 1.0e-6 atol = 1.0e-8
    end
end

# The derivative of a lone counted loop with an early return allocates its
# cache before the loop when the reservation is on.
@testset "Dynamic loops: the reservation is an allocation before the loop" begin
    if RESERVE && isdefined(Enzyme, :derivative_report)
        outside(report, F) = count(
            f -> f.kind === :native_allocation && !f.in_loop,
            reduce(vcat, [something(d.findings, Enzyme.DerivativeFinding[]) for d in report.derivatives if d.func <: F]; init = Enzyme.DerivativeFinding[]),
        )
        x = [0.9, 1.1, 0.7]
        on = Enzyme.derivative_report(() -> combined_gradient(early_rows, x, 3, 10.0))
        off = without_reservation(() -> Enzyme.derivative_report(() -> combined_gradient(early_rows_off, x, 3, 10.0)))
        @test outside(on, typeof(early_rows)) > outside(off, typeof(early_rows_off))
    end
end

# The reserved caches differentiated again (Forward over Reverse).
function early_gradient(x, n, limit)
    dx = zero(x)
    autodiff(Reverse, early_rows, Active, Duplicated(copy(x), dx), Const(n), Const(limit))
    return dx
end
function early_gradient_off(x, n, limit)
    dx = zero(x)
    autodiff(Reverse, early_rows_off, Active, Duplicated(copy(x), dx), Const(n), Const(limit))
    return dx
end

@testset "Dynamic loops: Forward over Reverse" begin
    x = [0.9, 1.1, 0.7, 1.3, 0.8, 1.2]
    direction = [0.5, -0.25, 1.0, 0.3, -0.1, 0.2]
    for limit in (10.0, 1.2)
        hvp = only(autodiff(Forward, early_gradient, Duplicated(x, direction), Const(6), Const(limit)))
        if RESERVE
            @test hvp == without_reservation(() -> only(autodiff(Forward, early_gradient_off, Duplicated(x, direction), Const(6), Const(limit))))
        end
        h = 1.0e-5
        fd = (early_gradient(x .+ h .* direction, 6, limit) .- early_gradient(x .- h .* direction, 6, limit)) ./ 2h
        @test hvp ≈ fd rtol = 1.0e-5 atol = 1.0e-6
    end
    # Past the reservation, where the reverse pass's cache has grown. The second
    # derivative of v^2 sin(v) is (2 - v^2) sin(v) + 4 v cos(v), for the
    # elements processed before an early exit.
    x = collect(range(0.5, 1.5; length = 9000))
    direction = cos.(1:9000)
    for limit in (10.0, 1.45)
        hvp = only(autodiff(Forward, early_gradient, Duplicated(x, direction), Const(9000), Const(limit)))
        if RESERVE
            @test hvp == without_reservation(() -> only(autodiff(Forward, early_gradient_off, Duplicated(x, direction), Const(9000), Const(limit))))
        end
        k = something(findfirst(>(limit), x), 9001) - 1
        expected = zeros(9000)
        for i in 1:k
            expected[i] = ((2 - x[i]^2) * sin(x[i]) + 4x[i] * cos(x[i])) * direction[i]
        end
        @test hvp ≈ expected
    end
end
