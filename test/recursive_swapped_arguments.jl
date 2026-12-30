using Enzyme, Test

@noinline pick_swapped(a, b, n) = n == 0 ? a : pick_swapped(b, a, n - 1)

function product_swapped(u, v, n)
    w = pick_swapped(u, v, n)
    return w[1] * w[2]
end

@testset "Recursive call swaps its array arguments" begin
    for n in 0:3
        du, dv = zeros(2), zeros(2)
        _, y = autodiff(
            ReverseWithPrimal, product_swapped, Active,
            Duplicated([2.0, 3.0], du), Duplicated([5.0, 7.0], dv), Const(n),
        )
        @test y == (iseven(n) ? 6.0 : 35.0)
        @test du == (iseven(n) ? [3.0, 2.0] : zeros(2))
        @test dv == (iseven(n) ? zeros(2) : [7.0, 5.0])

        fill!(du, 0)
        fill!(dv, 0)
        autodiff(
            Reverse, product_swapped, Active,
            Duplicated([2.0, 3.0], du), Duplicated([5.0, 7.0], dv), Const(n),
        )
        @test du == (iseven(n) ? [3.0, 2.0] : zeros(2))
        @test dv == (iseven(n) ? zeros(2) : [7.0, 5.0])
    end
end
