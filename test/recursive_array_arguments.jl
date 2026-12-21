using Enzyme, Test

# The loop overwrites its view descriptor as well as the data in the buffer.
# The parent, offset and length are fixed for the duration of a recursive sum.
function prefix_squares(a, rows, buf)
    z = 0.0
    for row in rows
        n = length(row)
        @inbounds for i in 1:n
            buf[i] = a * row[i]
        end
        z += sum(view(buf, 1:n))^2
    end
    return z
end

function prefix_step(rows, buf, dbuf)
    fill!(dbuf, 0.0)
    # Exact products keep rounding in the SIMD leaves out of the grouping check.
    return autodiff(ReverseWithPrimal, prefix_squares, Active, Active(0.75), Const(rows), Duplicated(buf, dbuf))
end

function check_prefix(rows)
    buf = zeros(length(first(rows)))
    dbuf = zero(buf)
    ((da, _, _), y) = prefix_step(rows, buf, dbuf)
    expected = zero(buf)
    @test y == prefix_squares(0.75, rows, expected)
    @test da == 1.5 * sum(abs2 ∘ sum, rows)
    @test buf == expected
    @test all(iszero, dbuf)
    @test (@allocated prefix_step(rows, buf, dbuf)) == 0
    @test (@allocations prefix_step(rows, buf, dbuf)) == 0
    return nothing
end

@testset "Repeated pairwise sums of a buffer prefix" begin
    for n in (1024, 1025, 2000, 4097)
        check_prefix([ones(n), ones(3), ones(7)])
    end
    # Each half sums separately. A sequential fold would leave a trailing 1.
    row = zeros(2048)
    row[1] = 2.0^60
    row[1025] = -row[1]
    row[end] = 1.0
    check_prefix([row, ones(3), ones(7)])
end

# Exercise an independent recursive function and varying offsets. abs2 needs
# the old contents of the array even though the view itself is passed by value.
@noinline function recursive_read(f, x, lo, hi)
    if hi - lo < 8
        s = 0.0
        for i in lo:hi
            @inbounds s += f(x[i])
        end
        return s
    end
    mid = (lo + hi) >>> 1
    return recursive_read(f, x, lo, mid) + recursive_read(f, x, mid + 1, hi)
end

function read_windows(f, a, ranges, buf)
    s = 0.0
    for r in ranges
        for i in r
            @inbounds buf[i] = (i + first(r)) * a
        end
        x = view(buf, r)
        s += recursive_read(f, x, 1, length(x))
    end
    return s
end

function window_step(f::F, ranges, buf, dbuf) where {F}
    fill!(dbuf, 0.0)
    return autodiff(ReverseWithPrimal, read_windows, Active, Const(f), Active(0.5), Const(ranges), Duplicated(buf, dbuf))
end

@testset "Recursive reads with a different offset each iteration" begin
    ranges = [4:48, 1:32, 13:15, 2:64]
    for f in (identity, abs2)
        buf = zeros(64)
        dbuf = zero(buf)
        ((_, da, _, _), y) = window_step(f, ranges, buf, dbuf)
        @test y == sum(f(0.5 * (i + first(r))) for r in ranges for i in r)
        @test da == sum(f(i + first(r)) for r in ranges for i in r)
        @test all(iszero, dbuf)
    end
end
