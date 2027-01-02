using Enzyme, Test

# To size the cache of a loop, Reverse computes how often the loop runs. libEnzyme used to
# search for a way from each exit of the loop back to its start, and queued a block once per
# path that leads to it. Each branch with two sides of the same length doubles the number of
# paths: 28 of them after the exit needed 2^28 queue entries, 2 GiB, for one search.

@noinline count_odd!(counter) = (counter[] += 1; nothing)
@noinline count_even!(counter) = (counter[] += 100; nothing)

for (name, branches) in ((:sum_beside_2_branches, 2), (:sum_beside_28_branches, 28))
    @eval function $name(x, counter, bits, n)
        total = zero(x)
        i = 0
        while true
            # A branch before the exit, so that LLVM does not move the exit to the loop's end.
            isodd(bits + i) ? count_odd!(counter) : count_even!(counter)
            i += 1
            total += x * x
            i >= n && break
            # The conditions change in each iteration. Otherwise LLVM moves the branches out of the loop.
            flags = bits + i
            Base.Cartesian.@nexprs $branches k -> (isodd(flags >>> k) ? count_odd!(counter) : count_even!(counter))
        end
        return total
    end
end

function gradient_beside_branches(f)
    counter = Ref(0)
    (dx, _, _, _), value = autodiff(
        ReverseWithPrimal, f, Active, Active(3.0), Const(counter), Const(11), Const(5)
    )
    return dx, value, counter[]
end

@testset "Memory to compile a loop with many branches" begin
    for f in (sum_beside_2_branches, sum_beside_28_branches)
        counter = Ref(0)
        @test f(3.0, counter, 11, 5) == 45.0
        # The first gradient also compiles Enzyme's own code, which needs memory of its own.
        before = Sys.maxrss()
        @test gradient_beside_branches(f) == (30.0, 45.0, counter[])
        f === sum_beside_28_branches && @test Sys.maxrss() - before < 2^30
    end
end
