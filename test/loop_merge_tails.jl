using Enzyme, Test

# To split a merge of constant data, `tail_duplicate_block!` replaces the block that merges by one copy for each
# block before it. If the block leads back to the head of a loop, that head gets new phis. The copies still named
# the old ones for a use after the loop, and Enzyme read freed memory: Julia crashed while it compiled the derivative.
mutable struct LoopMergeBox
    v::Vector{Float64}
end

function loop_merge(x, w, c)
    @inbounds begin
        a = [3x, 0.2]
        b = [x, 2x, 0.5]
        k = LoopMergeBox([x, 0.7])
        s = 0.0
        p = x
        for _ in 1:c
            s += w[((c + 3) & 1) + 1] * 2x
            if c > 1
                k = LoopMergeBox([2x, 2x])
                p = a[((c + 2) & 1) + 1]
            else
                b[3] = x * w[1] * 0.7
                p = b[3]
            end
        end
        if isempty(w)
            s += p * x
        else
            s += k.v[(c & 1) + 1] * x
            b[2] = x * 0.7
        end
        return s + p + k.v[2]
    end
end

@testset "a small object that a loop replaces is read after the loop: $c rounds" for (c, slope, dw) in (
        (1, 5.29, [1.89, 0.0]), (2, 9.4, [0.0, 2.8]), (3, 15.0, [4.2, 0.0]),
    )
    w = [1.7, 0.4]
    g = [0.0, 0.0]
    (dx, _, _), value = autodiff(ReverseWithPrimal, loop_merge, Active, Active(0.7), Duplicated(w, g), Const(c))
    @test value ≈ loop_merge(0.7, w, c)
    @test dx ≈ slope
    @test g ≈ dw
    @test autodiff(Forward, loop_merge, Duplicated(0.7, 1.0), Duplicated(w, [0.0, 0.0]), Const(c))[1] ≈ slope
end

# The same crash, on Julia 1.12, when a `catch` in the loop assigns a new array. `k = 1` means that nothing throws.
@noinline loop_catch_fail(k) = k > 1 ? error("k") : nothing
@noinline loop_catch_add!(w, s, k) = (w[1] += s; loop_catch_fail(k); s)
function loop_catch(x, k)
    s = 0.3x
    t = 0.0
    for i in 1:9
        w = [x, i * x]
        try
            loop_catch_add!(w, s, i % 7 == 0 ? k : 1)
        catch
            w = [x, x]
            s += 2x
        end
        t += w[2]
    end
    return s + t
end

@testset "a catch in a loop assigns a new array" begin
    @test autodiff(Reverse, loop_catch, Active, Active(0.7), Const(1))[1][1] ≈ 45.3
end

# A `select` between constant and differentiated memory becomes a branch, which also gives the head of the loop new
# phis. The new merge still took the array of the round before from an old one: Reverse gave 18.0 without an error.
function loop_select(base, rows, w)
    old, prev = rows[2], rows[1]
    s = 0.0
    @inbounds for i in eachindex(rows)
        u = w[i] > 0.5 ? prev : base
        s += u[1] * u[2] * old[2]
        old = prev
        prev = rows[i]
    end
    return s
end

@testset "a constant array or the array of the round before" begin
    rows = [[1.0, 2.0], [0.5, 3.0], [1.5, 0.7], [0.2, 0.9]]
    base, w = [0.3, 1.1], [1.0, 0.0, 1.0, 1.0]
    # By hand: s = r1[1] * r1[2] * r2[2] + b[1] * b[2] * r1[2] + r2[1] * r2[2] * r1[2] + r3[1] * r3[2] * r2[2]
    slopes = [[6.0, 4.83], [6.0, 4.05], [2.1, 4.5], [0.0, 0.0]]
    d = zero.(rows)
    value = autodiff(ReverseWithPrimal, loop_select, Active, Const(base), Duplicated(rows, d), Const(w))[2]
    @test value ≈ loop_select(base, rows, w)
    @test d ≈ slopes
end
