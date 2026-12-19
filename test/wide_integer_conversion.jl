using Enzyme, Test

scale_first_integer(coefficient, values) = coefficient * values[1]

function scale_integer_sum(coefficient, values)
    total = 0.0
    @inbounds @simd for index in eachindex(values)
        total += coefficient * values[index]
    end
    return total
end

@testset "Float64 conversion of Int128 data" begin
    boundary = Int128(1) << 104
    for value in (typemin(Int128), Int128(-3), boundary - 1, boundary, typemax(Int128))
        values = [value]
        expected = Float64(value)
        gradient, primal = autodiff(ReverseWithPrimal, scale_first_integer, Active, Active(1.5), Const(values))
        @test primal == 1.5 * expected
        @test gradient == (expected, nothing)
        tangent = autodiff(Forward, scale_first_integer, Duplicated(1.5, 1.0), Const(values))
        @test only(tangent) == expected
    end

    for values in (Int128[typemax(Int128), 0, 3], Int128[-5, 0, 3])
        gradient = autodiff(Reverse, scale_integer_sum, Active, Active(1.5), Const(values))
        @test only(gradient) == (sum(Float64, values), nothing)
    end
end