using Enzyme, Test

function oaa_loop(x)
    w = [2 .* x, 3 .* x]
    total = 0.0
    for k in 1:3
        v = isodd(k) ? w[1] : x
        w[1] = k .* x
        total += v[1] * v[2]
    end
    return total
end

oaa_into!(out, x) = (out[] = oaa_loop(x); nothing)

@testset "Reverse keeps the old array address for both directions" begin
    # The three products use 2x, x and 2x. Reloading w[1] in reverse
    # reads the array written after the product's inputs were chosen.
    x = [0.6, 1.3]
    want = 9 .* reverse(x)
    for mode in (Reverse, set_runtime_activity(Reverse))
        dx = zero(x)
        autodiff(mode, oaa_loop, Active, Duplicated(copy(x), dx))
        @test dx ≈ want
        pair = (zero(x), zero(x))
        out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(3.0)))
        autodiff(mode, oaa_into!, Const, out, BatchDuplicated(copy(x), pair))
        @test pair[1] ≈ want
        @test pair[2] ≈ 3 .* want
    end
end
