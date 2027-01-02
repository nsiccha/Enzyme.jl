# Derivatives of a number that a test picks from an integer and a float of the same size. Julia 1.12 and later
# read both through one load from a selected address, and use its bits as an integer and as a float
# (`split_conditioned_select_loads!` in src/compiler/conditioned_selects.jl).
using Enzyme, Test

struct IntegerFirst
    a::Int64
    b::Float64
end
struct FloatFirst
    a::Float64
    b::Int64
end

@inline picked(x::NTuple{2, Any}, c) = c == 1 ? x[1] : x[2]
@inline picked(x::NTuple{3, Any}, c) = c == 1 ? x[1] : c == 2 ? x[2] : x[3]
@inline picked(x::NTuple{4, Any}, c) = c == 1 ? x[1] : c == 2 ? x[2] : c == 3 ? x[3] : x[4]
@inline picked(x, c) = c == 1 ? x.a : x.b

# The sum of (x_c - offsets[c])^2 over the columns c.
@noinline function picked_squares(x, columns, offsets)
    total = 0.0
    for c in columns
        total += (picked(x, c) - offsets[c])^2
    end
    return total
end
picked_total(x, columns, offsets) = picked_squares(x, columns, offsets)

# One side does more than read, so the addresses meet behind a branch.
@noinline function counted_squares(x, columns, offsets, seen)
    total = 0.0
    for c in columns
        value = if c == 1
            push!(seen, c)
            x[1]
        else
            x[2]
        end
        total += (value - offsets[c])^2
    end
    return total
end
counted_total(x, columns, offsets) = counted_squares(x, columns, offsets, Int[])

# Every side does more than read, and two of them read the same type. The reverse pass has to know which field it was.
@noinline function counted_four_squares(x, columns, offsets, seen)
    total = 0.0
    for c in columns
        value = if c <= 2
            if c == 1
                push!(seen, c)
                x[1]
            else
                push!(seen, 2c)
                x[2]
            end
        elseif c == 3
            push!(seen, 3c)
            x[3]
        else
            push!(seen, 4c)
            x[4]
        end
        total += (value - offsets[c])^2
    end
    return total
end
counted_four_total(x, columns, offsets) = counted_four_squares(x, columns, offsets, Int[])

# The same for several rows in an array.
@noinline function row_squares(xs, columns, offsets)
    total = 0.0
    for x in xs, c in columns
        total += (picked(x, c) - offsets[c])^2
    end
    return total
end
row_total(xs, columns, offsets) = row_squares(xs, columns, offsets)

@noinline picked_once(x, c, offset) = (picked(x, c) - offset)^2
once_total(x, c, offset) = picked_once(x, c, offset)

const PICKED_OFFSETS = [0.5, 1.0, -0.75, 2.0]
const PICKED_COLUMNS = ([1, 2, 2, 1, 2], [1, 2, 3, 2, 1, 3], [1, 2, 3, 4, 2, 1, 4, 3])

members(x::Tuple) = Any[x...]
members(x) = Any[x.a, x.b]

# The derivative with respect to column `c`, which the sum reads `count(==(c), columns)` times.
slope(x, columns, offsets, c) = 2 * count(==(c), columns) * (Float64(members(x)[c]) - offsets[c])

# Julia 1.10 loads the numbers on every side of this choice within a choice and merges them, not their addresses.
const MERGED_NUMBERS = (counted_four_total, (-2, 3.25, 4, 0.5))

@testset "Reverse, $(typeof(x))" for (f, x) in (
        (picked_total, (-2, 3.25)), (picked_total, (3.25, -2)), (picked_total, (UInt64(2), 3.25)),
        (picked_total, (Int32(-2), 3.25f0)), (picked_total, IntegerFirst(-2, 3.25)), (picked_total, FloatFirst(3.25, -2)),
        (picked_total, (-2, 3.25, 1.5)), (picked_total, (-2, 3.25, 4)), (picked_total, (1.5, -2, 3.25)),
        (picked_total, (-2, 3.25, 4, 0.5)), (counted_total, (-2, 3.25)),
        (counted_four_total, (-2, 7, 3.25, 0.5)), (VERSION < v"1.11-" ? () : (MERGED_NUMBERS,))...,
    )
    n = length(members(x))
    columns, offsets = PICKED_COLUMNS[n - 1], PICKED_OFFSETS[1:n]
    doffsets = zeros(n)
    (dx, _, _), value = autodiff(ReverseWithPrimal, f, Active, Active(x), Const(columns), Duplicated(offsets, doffsets))
    @test value ≈ sum((Float64(members(x)[c]) - offsets[c])^2 for c in columns)
    @test doffsets ≈ [-slope(x, columns, offsets, c) for c in 1:n]
    for c in 1:n
        members(x)[c] isa Integer || @test members(dx)[c] ≈ slope(x, columns, offsets, c)
    end
end

if VERSION < v"1.11-"
    @testset "Merged numbers" begin
        f, x = MERGED_NUMBERS
        @test_broken autodiff(Reverse, f, Active, Active(x), Const(PICKED_COLUMNS[3]), Duplicated(copy(PICKED_OFFSETS), zeros(4))) isa Tuple
    end
end

@testset "Reverse of one read" begin
    for (c, expected) in ((1, (0.0, 6.0)), (2, (4.5, -4.5)))
        (dx, _, doffset), = autodiff(Reverse, once_total, Active, Active((-2, 3.25)), Const(c), Active(1.0))
        @test dx[2] ≈ expected[1]
        @test doffset ≈ expected[2]
    end
end

@testset "Rows of an array" begin
    xs, columns, offsets = [(-2, 3.25), (4, -1.5)], PICKED_COLUMNS[1], PICKED_OFFSETS[1:2]
    wanted = [slope(x, columns, offsets, 2) for x in xs]
    dxs, doffsets = [(0, 0.0), (0, 0.0)], zeros(2)
    autodiff(Reverse, row_total, Active, Duplicated(xs, dxs), Const(columns), Duplicated(offsets, doffsets))
    @test last.(dxs) ≈ wanted
    @test doffsets ≈ [-sum(slope(x, columns, offsets, c) for x in xs) for c in 1:2]

    seeds = ([(0, 1.0), (0, 0.0)], [(0, 0.0), (0, 1.0)])
    for i in 1:2
        @test only(autodiff(Forward, row_total, Duplicated(xs, seeds[i]), Const(columns), Const(offsets))) ≈ wanted[i]
    end
    both = only(autodiff(Forward, row_total, BatchDuplicated(xs, seeds), Const(columns), Const(offsets)))
    @test collect(both) ≈ wanted
end

@testset "Forward, $f" for f in (picked_total, counted_total)
    x, columns, offsets = (-2, 3.25), PICKED_COLUMNS[1], PICKED_OFFSETS[1:2]
    @test only(autodiff(Forward, f, Duplicated(x, (0, 1.0)), Const(columns), Const(offsets))) ≈ slope(x, columns, offsets, 2)
    @test only(autodiff(Forward, f, Const(x), Const(columns), Duplicated(offsets, [1.0, 0.0]))) ≈ -slope(x, columns, offsets, 1)
end
