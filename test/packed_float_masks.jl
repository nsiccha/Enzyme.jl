using Enzyme, Test

# An integer load holds two floats. Selecting a whole lane copies that float
# and replaces the other with +0.0, so the map is linear and self-adjoint.
Base.@noinline function mask_float_pairs!(out, input, ::Val{M}) where {M}
    words = reinterpret(typeof(M), input)
    masked = reinterpret(typeof(M), out)
    for i in eachindex(words, masked)
        masked[i] = words[i] & M
    end
    return nothing
end

function selected_float_lanes(input, keep_low)
    expected = zero(input)
    for i in eachindex(input)
        if isodd(i) == keep_low
            expected[i] = input[i]
        end
    end
    return expected
end

@testset "Masks of whole packed float lanes" begin
    for (T, U) in ((Float32, UInt64), (Float64, UInt128)), keep_low in (true, false)
        low = (one(U) << (8 * sizeof(T))) - one(U)
        mask = Val(keep_low ? low : ~low)
        x = T[2, -3, -4, 5]
        dx = T[-7, 11, 13, -17]
        dx2 = T[19, -23, -29, 31]
        expected = selected_float_lanes(x, keep_low)

        y, dy = zero(x), zero(x)
        autodiff(Forward, mask_float_pairs!, Const, Duplicated(y, dy), Duplicated(copy(x), copy(dx)), Const(mask))
        @test y == expected
        @test dy == selected_float_lanes(dx, keep_low)

        y, dys = zero(x), (zero(x), zero(x))
        autodiff(
            Forward, mask_float_pairs!, Const, BatchDuplicated(y, dys),
            BatchDuplicated(copy(x), (copy(dx), copy(dx2))), Const(mask)
        )
        @test y == expected
        @test dys[1] == selected_float_lanes(dx, keep_low)
        @test dys[2] == selected_float_lanes(dx2, keep_low)

        y, seed, gx = zero(x), copy(dx), copy(dx2)
        autodiff(Reverse, mask_float_pairs!, Const, Duplicated(y, seed), Duplicated(copy(x), gx), Const(mask))
        @test y == expected
        @test gx == dx2 + selected_float_lanes(dx, keep_low)
        @test iszero(seed)
    end
end
