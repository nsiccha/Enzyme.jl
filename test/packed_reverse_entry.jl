using Enzyme, Test

# A packed reverse cache (repairs packed_ragged_cache, packed_cache_groups,
# ragged_cache_levels, packed_dynamic_caches) keeps a table that records where
# each entry of the innermost loops starts in one growing buffer. The reverse
# pass used to read that position, and the buffer's address, from the table at
# every use: several loads per cached value and iteration, which LLVM cannot
# hoist because the adjoint's stores may alias the table. With the repair
# `packed_reverse_entry` it reads them once where the reverse of the loop is
# entered, which every exit of the loop does. Every case compares the
# derivative with the same code compiled with the option off, exactly, for a
# combined and a split derivative.

const ENTRY = Enzyme.has_dogfood_repair(:packed_reverse_entry)

function with_table_reads(f)
    Enzyme.API.EnzymeSetCLBool(:EnzymePackedReverseEntry, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymePackedReverseEntry, true)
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

# Ragged rows whose cells are overwritten, so each value read is cached. A cell
# above the limit leaves both loops at once, through a second exit.
for name in (:ragged_rows, :ragged_rows_table)
    @eval function $name(x, lengths, limit)
        total = zero(eltype(x))
        @inbounds for i in eachindex(lengths)
            for j in 1:lengths[i]
                v = x[j]
                v > limit && return total
                sq = v * v
                x[j] = sq
                total += sq * sin(v)
            end
        end
        return total
    end
end

# Counted rows around a loop that also leaves when a square is large.
for name in (:scan_rows, :scan_rows_table)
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

# Three levels: groups of rows of cells, all ragged. Each level caches values.
for name in (:groups, :groups_table)
    @eval function $name(x::AbstractVector{T}, shape) where {T}
        total = zero(T)
        @inbounds for g in eachindex(shape)
            scale = cos(x[1] * T(g))
            for r in eachindex(shape[g])
                p = one(T)
                for c in 1:shape[g][r]
                    v = x[c]
                    x[c] = v * scale
                    p *= v + T(0.5)
                end
                total += p * scale
            end
        end
        return total
    end
end

# Each row reads its own window of x, which is overwritten only after the loops:
# the reads may be cached as one copy of each row's window, taken where the
# inner loop is entered.
for name in (:windows, :windows_table)
    @eval function $name(x, sizes)
        total = zero(eltype(x))
        @inbounds for i in eachindex(sizes)
            acc = zero(eltype(x))
            for j in 0:(sizes[i] - 1)
                v = x[i + j]
                acc += v * v
            end
            total += acc * i
        end
        x[1] = zero(eltype(x))
        return total
    end
end

@testset "Packed reverse caches read their position once per loop entry" begin
    for T in (Float64, Float32)
        x = T[0.9, 1.1, 0.7, 1.3, 0.8]
        for lengths in ([3, 0, 1, 4, 2, 5], Int[], [5, 5]), limit in (T(10), T(1.2))
            for gradient in (combined_gradient, split_gradient)
                value, g = gradient(ragged_rows, x, lengths, limit)
                @test value == ragged_rows(copy(x), lengths, limit)
                if ENTRY
                    @test (value, g) == with_table_reads(() -> gradient(ragged_rows_table, x, lengths, limit))
                end
            end
        end
        x = T[1, 2, 1, 1]
        for lengths in ([3, 1, 4, 2], [4, 4, 4]), gradient in (combined_gradient, split_gradient)
            value, g = gradient(scan_rows, x, lengths, T(3))
            if ENTRY
                @test (value, g) == with_table_reads(() -> gradient(scan_rows_table, x, lengths, T(3)))
            end
        end
        x = T[0.9, 1.1, 0.7, 1.3]
        for shape in ([[2, 0, 3], [1], Int[], [4, 4]], [[1]], Vector{Int}[]), gradient in (combined_gradient, split_gradient)
            value, g = gradient(groups, x, shape)
            @test value ≈ groups(copy(x), shape)
            if ENTRY
                @test (value, g) == with_table_reads(() -> gradient(groups_table, x, shape))
            end
        end
    end
    for T in (Float64, Float32), sizes in ([2, 3, 1, 4], [4, 0, 2], Int[])
        x = T[1, 2, 3, 4, 5, 6, 7]
        for gradient in (combined_gradient, split_gradient)
            value, g = gradient(windows, x, sizes)
            # Cell m is read by every row i <= m < i + sizes[i], with weight i.
            expected = zeros(T, length(x))
            for i in eachindex(sizes), j in 0:(sizes[i] - 1)
                expected[i + j] += 2 * i * x[i + j]
            end
            @test g == expected
            if ENTRY
                @test (value, g) == with_table_reads(() -> gradient(windows_table, x, sizes))
            end
        end
    end
    # Central differences for the ragged rows, through both exits.
    x = [0.9, 1.1, 0.7, 1.3, 0.8]
    direction = [0.3, -0.2, 0.5, 0.1, -0.4]
    h = 1.0e-6
    for limit in (10.0, 1.2)
        _, g = combined_gradient(ragged_rows, x, [3, 0, 1, 4, 2, 5], limit)
        fd = (ragged_rows(x .+ h .* direction, [3, 0, 1, 4, 2, 5], limit) - ragged_rows(x .- h .* direction, [3, 0, 1, 4, 2, 5], limit)) / 2h
        @test sum(g .* direction) ≈ fd rtol = 1.0e-6 atol = 1.0e-8
    end
end

# The reverse of the packed caches differentiated again (Forward over Reverse).
function groups_gradient(x, shape)
    dx = zero(x)
    autodiff(Reverse, groups, Active, Duplicated(copy(x), dx), Const(shape))
    return dx
end
function groups_gradient_table(x, shape)
    dx = zero(x)
    autodiff(Reverse, groups_table, Active, Duplicated(copy(x), dx), Const(shape))
    return dx
end

@testset "Packed reverse caches: Forward over Reverse" begin
    x = [0.9, 1.1, 0.7, 1.3]
    direction = [0.5, -0.25, 1.0, 0.3]
    shape = [[2, 0, 3], [1], Int[], [4, 4]]
    hvp = only(autodiff(Forward, groups_gradient, Duplicated(x, direction), Const(shape)))
    if ENTRY
        @test hvp == with_table_reads(() -> only(autodiff(Forward, groups_gradient_table, Duplicated(x, direction), Const(shape))))
    end
    h = 1.0e-5
    fd = (groups_gradient(x .+ h .* direction, shape) .- groups_gradient(x .- h .* direction, shape)) ./ 2h
    @test hvp ≈ fd rtol = 1.0e-5 atol = 1.0e-6
end
