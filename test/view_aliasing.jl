using Enzyme, Test

module ViewAliasing

    # Julia copies the pair of views into the stack tuple `args`. The two addresses
    # passed to mightalias are distinct even when the views overlap.
    @noinline function collected(args::Vararg{Any, N}) where {N}
        pair = getfield(args, 1)
        return Base.mightalias(pair[2], pair[1]) ? 1.0 : 100.0
    end

    @noinline positional(pair) = Base.mightalias(pair[2], pair[1]) ? 1.0 : 100.0

    function weighted_sum(check::F, x, indices) where {F}
        y = 1.0 .* x
        pair = (view(y, indices), view(y, 1:2))
        return check(pair) * sum(y)
    end

end

@testset "Overlapping and disjoint views in a tuple" begin
    for check in (ViewAliasing.collected, ViewAliasing.positional)
        for (indices, scale) in ((1:3, 1.0), (3:4, 100.0))
            # At a zero sum only the derivative distinguishes the two branches.
            for x in ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, -1.0, -2.0])
                f = ViewAliasing.weighted_sum
                expected = f(check, x, indices)
                @test expected == scale * sum(x)
                dx = zero(x)
                _, value = autodiff(
                    ReverseWithPrimal, f, Active, Const(check), Duplicated(x, dx), Const(indices),
                )
                @test value == expected
                @test dx == fill(scale, length(x))
                direction = [1.0, -2.0, 3.0, 4.0]
                tangent, primal = autodiff(
                    ForwardWithPrimal, f, Const(check), Duplicated(x, direction), Const(indices),
                )
                @test primal == expected
                @test tangent == scale * sum(direction)
            end
        end
    end
end
