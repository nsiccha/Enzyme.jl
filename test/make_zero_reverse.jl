using Enzyme, Test

zero_scalar(a) = a^2 + make_zero(a)
zero_noinline(a) = a^2 + (@noinline make_zero(a))
# Even a noinline call can disappear when Julia infers a constant result.
zero_dispatched(a) = a^2 + (Base.inferencebarrier(make_zero)(a)::Float64)
zero_product(x) = x[1] * x[2] + make_zero(x[1] * 3.0)
zero_tuple(x) = x[1] * x[2] + sum(make_zero((x[1], x[2])))
zero_vector(x) = x[1] * x[2] + sum(make_zero(x))
function zero_mixed(x)
    a, v = make_zero((x[1], x))
    return x[1] * x[2] + a + sum(v)
end

@testset "Reverse through make_zero" begin
    @test Enzyme.has_dogfood_repair(:make_zero_reverse)
    @test autodiff(Reverse, Const(make_zero), Active, Active(1.5)) === ((0.0,),)
    for f in (zero_scalar, zero_noinline, zero_dispatched)
        @test autodiff(Reverse, Const(f), Active, Active(1.5)) === ((3.0,),)
    end
    for f in (zero_product, zero_tuple, zero_vector, zero_mixed)
        x = [1.5, -2.0]
        dx = [1.0, 2.0]
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
        @test dx == [-1.0, 3.5]
        batch = (zero(x), [1.0, 2.0])
        autodiff(Reverse, Const(f), Active, BatchDuplicated(x, batch))
        @test batch == ([-2.0, 1.5], [-1.0, 3.5])
        @test x == [1.5, -2.0]
    end
end

# Exercise the rule even when the compiler folds make_zero to a constant.
@testset "make_zero discards the return seed in every lane" begin
    f = Const(make_zero)
    for width in (1, 2)
        config = EnzymeRules.RevConfig{false, false, width, (false, false), false, false}()
        seed = width == 1 ? Active(3.0f0) : (Active(3.0f0), Active(-2.0f0))
        expected = width == 1 ? 0.0f0 : (0.0f0, 0.0f0)
        @test EnzymeRules.reverse(config, f, seed, nothing, Active(1.5f0)) === (expected,)
        @test EnzymeRules.reverse(config, f, Const{Float32}, nothing, Active(1.5f0)) === (expected,)

        # A duplicated argument already has a shadow. Nothing should be added
        # to it, including the number held beside the vector in a mixed value.
        config = EnzymeRules.RevConfig{false, true, width, (false, false), false, false}()
        x = [1.5, -2.0]
        dx = ([3.0, 4.0], [5.0, 6.0])
        arg = width == 1 ? Duplicated(x, dx[1]) : BatchDuplicated(x, dx)
        @test EnzymeRules.reverse(config, f, typeof(arg), nothing, arg) === (nothing,)
        value = (1.5, x)
        shadows = (Ref((7.0, dx[1])), Ref((8.0, dx[2])))
        mixed = width == 1 ? MixedDuplicated(value, shadows[1]) : BatchMixedDuplicated(value, shadows)
        seeds = (Active((2.0, [1.0, 2.0])), Active((-3.0, [-1.0, -2.0])))
        @test EnzymeRules.reverse(config, f, width == 1 ? seeds[1] : seeds, nothing, mixed) === (nothing,)
        @test shadows[1][] == (7.0, [3.0, 4.0])
        @test shadows[2][] == (8.0, [5.0, 6.0])
    end
end
