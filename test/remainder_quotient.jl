using Enzyme, Test

# rem(x, y) = x - n * y for a whole number n, so its derivative with respect to y is -n.
# x / y can round up to the next whole number when x is just below a multiple of y:
# 1 / 0.1 == 10, but rem(1, 0.1) == 1 - 9 * 0.1.

remainder_toward_zero(x, y) = rem(x, y)
remainder_floored(x, y) = mod(x, y)
remainder_of_pair(x, y) = divrem(x, y)[2]
remainder_nearest(x, y) = rem(x, y, RoundNearest)
remainder_fast(x, y) = @fastmath rem(x, y)
# Julia 1.10 knows the address of a C function, and glibc has two names for the one of fmod.
remainder_in_c(x::Float64, y::Float64) = ccall(:fmod, Float64, (Float64, Float64), x, y)
remainder_in_c(x::Float32, y::Float32) = ccall(:fmodf, Float32, (Float32, Float32), x, y)
remainder_nearest_in_c(x::Float64, y::Float64) = ccall(:remainder, Float64, (Float64, Float64), x, y)
remainder_nearest_in_c(x::Float32, y::Float32) = ccall(:remainderf, Float32, (Float32, Float32), x, y)

const NEAREST = Union{typeof(remainder_nearest), typeof(remainder_nearest_in_c)}

whole_quotient(_, q) = trunc(BigInt, q)
whole_quotient(::typeof(remainder_floored), q) = floor(BigInt, q)
whole_quotient(::NEAREST, q) = round(BigInt, q)

exact_quotient(x, y) = Rational{BigInt}(x) / Rational{BigInt}(y)

const REMAINDERS = (
    remainder_toward_zero, remainder_floored, remainder_of_pair, remainder_nearest, remainder_fast, remainder_in_c, remainder_nearest_in_c,
)

# The remainder jumps where the quotient is whole, or for the nearest one where it is a half.
smooth_at(f, q) = !isinteger(q) && (!(f isa NEAREST) || !isinteger(2q))

function count_wrong_slopes(f, points)
    wrong = 0
    checked = 0
    for (x, y) in points
        q = exact_quotient(x, y)
        smooth_at(f, q) || continue
        slope = -oftype(y, whole_quotient(f, q))
        (dx, dy), value = autodiff(ReverseWithPrimal, f, Active, Active(x), Active(y))
        forward = only(autodiff(Forward, f, Duplicated(x, zero(x)), Duplicated(y, one(y))))
        checked += 1
        wrong += !(value == f(x, y) && dx == 1 && dy == slope && forward == slope)
    end
    return wrong, checked
end

function sum_remainders(f, xs, y)
    total = zero(y)
    for x in xs
        total += f(x, y)
    end
    return total
end

@testset "Derivative of a remainder where the quotient rounds to a whole number" begin
    for T in (Float32, Float64)
        @test T(1) / T(0.1) == 10
        @test trunc(exact_quotient(T(1), T(0.1))) == 9
        for f in REMAINDERS
            signs = [(sx * T(1), sy * T(0.1)) for sx in (1, -1) for sy in (1, -1)]
            @test count_wrong_slopes(f, signs) == (0, 4)
            controls = [(T(0.25), T(2)), (T(-3.25), T(2)), (T(3.25), T(-2)), (prevfloat(T(2)), T(2)), (nextfloat(T(2)), T(2))]
            @test count_wrong_slopes(f, controls) == (0, 5)
            multiples = [(k * y, y) for k in 1:60 for y in T[0.1, 0.3, 0.7, 1.1]]
            wrong, checked = count_wrong_slopes(f, multiples)
            @test wrong == 0
            @test checked > 60
            halves = [((k + T(0.5)) * y, y) for k in 1:60 for y in T[0.1, 0.3, 0.7, 1.1]]
            wrong, checked = count_wrong_slopes(f, halves)
            @test wrong == 0
            @test checked > 60
        end

        # A whole number of about a quarter of the precision's range is still exact.
        y = T(0.1)
        large = [(k * y, y) for k in T(2)^(precision(T) - 4) .+ (0:20)]
        for f in (remainder_toward_zero, remainder_floored, remainder_fast, remainder_in_c)
            @test count_wrong_slopes(f, large)[1] == 0
        end

        xs = T[1, 0.25, 0.35, 0.7, 3]
        slope = -sum(trunc(BigInt, exact_quotient(x, y)) for x in xs)
        for f in (remainder_toward_zero, remainder_of_pair, remainder_fast, remainder_in_c)
            dxs = zero(xs)
            @test only(autodiff(Reverse, sum_remainders, Active, Const(f), Duplicated(xs, dxs), Active(y)))[3] == slope
            @test dxs == ones(T, 5)
            batch = only(autodiff(Forward, sum_remainders, Const(f), Const(xs), BatchDuplicated(y, (T(1), T(2)))))
            @test values(batch) == (T(slope), T(2slope))
        end
    end
end
