using Enzyme, Test

# A loop whose trip count is only known when it exits (a `while`, a `for` with a
# `break`) used to grow a buffer of its own for each cached value on every entry
# of the loop. Inside another loop that is one `realloc` chain per cached value
# and per outer iteration. With the repair `packed_dynamic_caches` such a loop
# appends its values to one growing buffer for the whole nest and records where
# each entry starts. Every case compares the packed derivative with the same
# code compiled with the option off, with exact values or central differences,
# and with a split derivative, which carries the caches on its tape.

const PACKED = Enzyme.has_dogfood_repair(:packed_dynamic_caches)

function with_unpacked(f)
    Enzyme.API.EnzymeSetCLBool(:EnzymePackDynamicCaches, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymePackDynamicCaches, true)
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

# Counted rows around a loop that also leaves when a square is large. The
# elements are overwritten, so each one read is cached.
for name in (:scan_rows, :scan_rows_unpacked)
    @eval function $name(x, lengths, stop)
        total = zero(eltype(x))
        @inbounds for i in eachindex(lengths)
            j = 1
            while j <= lengths[i]
                v = x[j]
                sq = v * v
                x[j] = sq
                total += sq
                sq > stop && break
                j += 1
            end
        end
        return total
    end
end

# A loop over rows that stops at a row of length zero, around a counted loop.
for name in (:rows_until, :rows_until_unpacked)
    @eval function $name(x, lengths)
        total = zero(eltype(x))
        i = 1
        @inbounds while lengths[i] != 0
            for j in 1:lengths[i]
                v = x[j]
                sq = v * v
                x[j] = sq
                total += sq
            end
            i += 1
        end
        return total
    end
end

@testset "Packed dynamic caches: exact gradients" begin
    for T in (Float64, Float32)
        # Rows of 3, 1, 4 and 2 cells; a row ends once a square exceeds 3.
        # x[1] is squared in every row: x^2 + x^4 + x^8 + x^16 has the
        # derivative 30 at 1. x[2] = 2 ends three rows at their second cell:
        # x^2 + x^4 + x^8 has the derivative 4 + 32 + 1024 at 2.
        x = T[1, 2, 1, 1]
        lengths = [3, 1, 4, 2]
        for gradient in (combined_gradient, split_gradient)
            value, g = gradient(scan_rows, x, lengths, T(3))
            @test value == 280
            @test g == T[30, 1060, 0, 0]
            if PACKED
                u = with_unpacked(() -> gradient(scan_rows_unpacked, x, lengths, T(3)))
                @test (value, g) == u
            end
        end
        # An element squared in k rows contributes 2 + 4 + ... + 2^k.
        ones5 = ones(T, 5)
        for (rows, expected) in (
                ([3, 1, 4, 2, 0, 5], T[30, 14, 6, 2, 0]),
                ([0, 7], zeros(T, 5)),
                ([5, 5, 5, 0], T[14, 14, 14, 14, 14]),
            )
            for gradient in (combined_gradient, split_gradient)
                value, g = gradient(rows_until, ones5, rows)
                @test g == expected
                if PACKED
                    u = with_unpacked(() -> gradient(rows_until_unpacked, ones5, rows))
                    @test (value, g) == u
                end
            end
        end
    end
end

# Three levels, each left through a test on computed values: groups while a
# budget lasts, rows while the running product stays large, a fixed number of
# terms per row whose count is read inside the group. Several values are cached
# per iteration, among them a tuple and a branch decision.
for name in (:budget_walk, :budget_walk_unpacked)
    @eval function $name(x::AbstractVector{T}, counts, budget) where {T}
        total = zero(T)
        spent = zero(T)
        g = 1
        while g <= length(counts) && spent < budget
            terms = counts[g]
            p = one(T)
            r = 1
            while true
                state = (sin(x[1] * T(r)), cos(x[2] + T(g)))
                acc = zero(T)
                for k in 1:terms
                    a = exp(x[3] * state[1] / T(k))
                    b = a > one(T) ? a * state[2] : a - state[2]
                    acc += b * b + log1p(a * a)
                end
                p *= T(0.5) + abs(state[2]) * T(0.4)
                total += acc * p
                spent += abs(acc) * T(0.01)
                (p < T(0.05) || r >= 6) && break
                r += 1
            end
            g += 1
        end
        return total
    end
end

@testset "Packed dynamic caches: three dynamic levels" begin
    direction = [0.3, -0.7, 0.5]
    for T in (Float64, Float32), counts in (Int[], [2], [3, 0, 5, 1], [4, 4, 4, 4, 4, 4, 4, 4]), budget in (0.0, 0.2, 100.0)
        x = T[0.3, -0.2, 0.7]
        value, g = combined_gradient(budget_walk, x, counts, T(budget))
        @test value == budget_walk(x, counts, T(budget))
        if PACKED
            u = with_unpacked(() -> combined_gradient(budget_walk_unpacked, x, counts, T(budget)))
            @test value == u[1]
            @test g ≈ u[2] rtol = (T === Float32 ? 1.0e-5 : 1.0e-12) atol = (T === Float32 ? 1.0e-5 : 1.0e-12)
        end
        split_value, split = split_gradient(budget_walk, x, counts, T(budget))
        @test split_value ≈ value rtol = 1.0e-6
        @test split ≈ g rtol = (T === Float32 ? 1.0e-5 : 1.0e-12) atol = (T === Float32 ? 1.0e-5 : 1.0e-12)
        if T === Float64
            h = 1.0e-6
            fd = (budget_walk(x .+ h .* direction, counts, budget) - budget_walk(x .- h .* direction, counts, budget)) / 2h
            @test sum(g .* direction) ≈ fd rtol = 1.0e-5 atol = 1.0e-7
        end
    end
end

# The buffers and their growth are differentiated again.
function walk_gradient(x, counts, budget)
    dx = zero(x)
    autodiff(Reverse, budget_walk, Active, Duplicated(x, dx), Const(counts), Const(budget))
    return dx
end
function walk_gradient_unpacked(x, counts, budget)
    dx = zero(x)
    autodiff(Reverse, budget_walk_unpacked, Active, Duplicated(x, dx), Const(counts), Const(budget))
    return dx
end
walk_gradient_sum(x, counts, budget) = sum(walk_gradient(x, counts, budget))

# Counted rows around a loop that stops once the running product is small.
# Every cached value is a float.
function threshold_products(x, rows, n, threshold)
    total = zero(eltype(x))
    @inbounds for r in 1:rows
        p = one(eltype(x))
        i = 1
        while i <= n
            p *= x[(r - 1) * n + i]
            p < threshold && break
            i += 1
        end
        total += p
    end
    return total
end
function products_gradient(x, rows, n, threshold)
    dx = zero(x)
    autodiff(Reverse, threshold_products, Active, Duplicated(x, dx), Const(rows), Const(n), Const(threshold))
    return dx
end
products_gradient_sum(x, rows, n, threshold) = sum(products_gradient(x, rows, n, threshold))

@testset "Packed dynamic caches: higher derivatives" begin
    direction = [0.5, -0.25, 1.0]
    h = 1.0e-5
    for counts in ([3, 0, 5, 1], Int[], [1, 33, 0, 2]), budget in (0.2, 100.0)
        x = [0.3, -0.2, 0.7]
        hvp = only(autodiff(Forward, walk_gradient, Duplicated(x, direction), Const(counts), Const(budget)))
        if PACKED
            hvp_u = with_unpacked(
                () -> only(autodiff(Forward, walk_gradient_unpacked, Duplicated(x, direction), Const(counts), Const(budget)))
            )
            @test hvp ≈ hvp_u rtol = 1.0e-12 atol = 1.0e-12
        end
        fd = (walk_gradient(x .+ h .* direction, counts, budget) .- walk_gradient(x .- h .* direction, counts, budget)) ./ 2h
        @test hvp ≈ fd rtol = 1.0e-5 atol = 1.0e-6
    end
    if PACKED
        # Reverse over Reverse. Without the repair this aborts Julia 1.10 with a
        # segmentation fault: the realloc of the inner derivative's caches
        # frees storage the outer derivative still reads. No comparison with
        # the option off for that reason.
        rows, n, threshold = 5, 6, 0.05
        x = [0.5 + 0.07 * ((7k) % 11) for k in 1:(rows * n)]
        rr = zero(x)
        autodiff(Reverse, products_gradient_sum, Active, Duplicated(copy(x), rr), Const(rows), Const(n), Const(threshold))
        fd_sum = map(eachindex(x)) do k
            e = eachindex(x) .== k
            (products_gradient_sum(x .+ h .* e, rows, n, threshold) - products_gradient_sum(x .- h .* e, rows, n, threshold)) / 2h
        end
        @test rr ≈ fd_sum rtol = 1.0e-5 atol = 1.0e-6
        # Reverse over Reverse of the three-level walk still fails: its inner
        # derivative caches integers, and the copy that grows their buffer
        # carries no type for the outer derivative (EnzymeNoTypeError; without
        # the repair, a segmentation fault).
        x3 = [0.3, -0.2, 0.7]
        @test_broken begin
            rr3 = zero(x3)
            autodiff(Reverse, walk_gradient_sum, Active, Duplicated(copy(x3), rr3), Const([3, 0, 5, 1]), Const(0.2))
            all(isfinite, rr3)
        end
    end
end

function growth_sites(f, argtypes)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(io, f, Active, argtypes; raw = true, dump_module = true, debuginfo = :none)
    ir = String(take!(io))
    return count(r"call[^\n]*@(__enzyme_exponentialallocation|realloc)", ir)
end

if PACKED
    @testset "Packed dynamic caches: no buffer grown per entry of an inner loop" begin
        argtypes = Tuple{Duplicated{Vector{Float64}}, Const{Vector{Int}}, Const{Float64}}
        packed = growth_sites(budget_walk, argtypes)
        unpacked = with_unpacked(() -> growth_sites(budget_walk_unpacked, argtypes))
        # What stays is what the outermost loop itself grows once per call
        # (the trip counts of the loops inside it, for one).
        @test packed < unpacked
        argtypes = Tuple{Duplicated{Vector{Float64}}, Const{Vector{Int}}, Const{Float64}}
        @test growth_sites(scan_rows, argtypes) < with_unpacked(() -> growth_sites(scan_rows_unpacked, argtypes))
    end
end
