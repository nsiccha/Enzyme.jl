using Enzyme, Test

# The store into originals needs a shadow for the Const argument itself.
# A second occurrence of the same array must reuse its mutable copy.
function copy_once(x, originals, copies)
    for i in eachindex(originals)
        originals[i] === x && return copies[i]
    end
    y = copy(x)
    push!(originals, x)
    push!(copies, y)
    return y
end

function copy_pair(x, y)
    originals = Vector{Float64}[]
    copies = Vector{Float64}[]
    return copy_once(x, originals, copies), copy_once(y, originals, copies)
end

function read_after_write(x, y)
    x[1] > 1.5 && (x[1] += 1)
    return sum(y)
end

function copied_pair_sum(x, y, c)
    a, b = copy_pair(x, y)
    return read_after_write(a, b) * sum(abs2, c)
end

function guarded_pair_sum(x, y, c)
    x === y && return copied_pair_sum(x, y, c)
    return read_after_write(copy(x), y) * sum(abs2, c)
end

function mixed_pair_sum(x, y, c)
    a, b = copy_pair(x, y .* c)
    a[1] += 1
    return sum(b)
end

@testset "Const array arguments stored in a fresh list" begin
    for f in (copied_pair_sum, guarded_pair_sum)
        # A write to the first copy changes the sum of the second only
        # when both arguments refer to the same array.
        for (x1, shared, total) in ((1.0, true, 7.0), (2.0, true, 9.0), (2.0, false, 8.0))
            x = [x1, 2.0, 4.0]
            y = shared ? x : copy(x)
            c = [1.0, 1.5, 2.0]
            dc = zero(c)
            _, value = autodiff(ReverseWithPrimal, f, Active, Const(x), Const(y), Duplicated(c, dc))
            @test x == y == [x1, 2.0, 4.0]
            @test c == [1.0, 1.5, 2.0]
            @test value == total * sum(abs2, c)
            @test dc == 2 * total * c
        end
    end

    # The second entry now depends on c, so its derivative must survive
    # the store alongside the constant array.
    x = [1.0, 2.0, 4.0]
    c = [1.0, 1.5, 2.0]
    dc = zero(c)
    _, value = autodiff(ReverseWithPrimal, mixed_pair_sum, Active, Const(x), Const(x), Duplicated(c, dc))
    @test x == [1.0, 2.0, 4.0]
    @test c == [1.0, 1.5, 2.0]
    @test value == 12.0
    @test dc == x
end
