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
