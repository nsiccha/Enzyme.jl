using Enzyme, Test

# A copy between two arrays is often guarded by a check whether they overlap, such as
# `dst - src + offset < 32`. Computed as `(offset - src) + dst`, its first part holds an
# address with its sign reversed. That part is not a pointer, and not an integer either:
# adding the address `dst` to it gives an integer. Type analysis took both terms of an
# integer sum for integers, and aborted the process where one was known to be an address
# (`TypeTree::orIn`, Assertion `LegalOr' failed).

oca_address(a) = UInt(pointer(a))

# Each check picks the factor of `x[1]^2`, so that the derivative tells which way it went.
function oca_hoisted(x, y, offset)
    GC.@preserve x y begin
        near = (offset - oca_address(x)) + oca_address(y) < UInt(32)
        return (near ? 2.0 : 1.0) * x[1]^2
    end
end

function oca_swapped(x, y, offset)
    GC.@preserve x y begin
        near = oca_address(y) + (offset - oca_address(x)) < UInt(32)
        return (near ? 2.0 : 1.0) * x[1]^2
    end
end

# `~src` is `-1 - src`.
function oca_complement(x, y, offset)
    GC.@preserve x y begin
        near = (~oca_address(x) + (offset + UInt(1))) + oca_address(y) < UInt(32)
        return (near ? 2.0 : 1.0) * x[1]^2
    end
end

# LLVM turns this into the first form before Enzyme runs.
function oca_difference(x, y, offset)
    GC.@preserve x y begin
        near = oca_address(y) - (oca_address(x) - offset) < UInt(32)
        return (near ? 2.0 : 1.0) * x[1]^2
    end
end

# The form that always worked, for the distance minus `offset`.
function oca_minus(x, y, offset)
    GC.@preserve x y begin
        near = oca_address(y) - (oca_address(x) + offset) < UInt(32)
        return (near ? 2.0 : 1.0) * x[1]^2
    end
end

# The array's address moved by the distance to another array, and used as a pointer.
function oca_rebased(x, y, offset)
    GC.@preserve x y begin
        p = Ptr{Float64}((oca_address(y) - oca_address(x)) + oca_address(x) + offset)
        return unsafe_load(p) * x[1]
    end
end

# The part `offset - src` is computed outside of the loop over the blocks of `y`.
function oca_loop(x, y, offset)
    GC.@preserve x y begin
        reversed = offset - oca_address(x)
        s = 0.0
        for j in 0:2
            near = reversed + (oca_address(y) + 16 * UInt(j)) < UInt(32)
            s += (near ? 2.0 : 1.0) * x[j + 1]^2
        end
        return s
    end
end

@testset "overlap check with a reversed address" begin
    x = [3.0, 4.0, 5.0]
    y = zeros(8)
    # `apart` leaves the distance as it is; `close` makes it 8.
    apart = UInt(0)
    close = UInt(8) - (UInt(pointer(y)) - UInt(pointer(x)))
    GC.@preserve x y begin
        for check in (oca_hoisted, oca_swapped, oca_complement, oca_difference, oca_minus)
            for (added, factor) in ((apart, 1.0), (close, 2.0))
                offset = check === oca_minus ? -added : added
                @test check(x, y, offset) == factor * 9.0
                dx = zero(x)
                Enzyme.autodiff(Reverse, check, Active, Duplicated(x, dx), Const(y), Const(offset))
                @test dx == [factor * 6.0, 0.0, 0.0]
                tangent = [1.0, 0.0, 0.0]
                @test Enzyme.autodiff(
                    Forward, check, Duplicated(x, tangent), Const(y), Const(offset)
                ) == (factor * 6.0,)
            end
        end
        # The distance is 8, 24 and 40: the first two blocks are near.
        dx = zero(x)
        Enzyme.autodiff(Reverse, oca_loop, Active, Duplicated(x, dx), Const(y), Const(close))
        @test dx == [12.0, 16.0, 10.0]
    end
    y .= 1:8
    dx, dy = zero(x), zero(y)
    Enzyme.autodiff(
        Reverse, oca_rebased, Active, Duplicated(x, dx), Duplicated(y, dy), Const(UInt(8))
    )
    @test dx == [2.0, 0.0, 0.0]
    @test dy == [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
end
