using Enzyme, Test

# A float that flows into a dynamic call is boxed. Julia boxes a `Float32` by calling
# `jl_box_float32`, which Enzyme differentiates with its own rule; Julia 1.10 inlines
# `Float64` boxing as an allocation and a store instead. In a batched Reverse pass the
# rule gives each lane a fresh zeroed box as its shadow, but it built the batched
# shadow as an array of floats rather than of boxes, so compiling the derivative raised
# `ArgumentError` ("Cannot insert a value of type {} addrspace(10)* into an element of
# type float") or aborted in libEnzyme's shadow-type assertion (dogfood repair
# `batched_box_float_shadow`). Width 1 and the `Float64` lines were already right.

@noinline bbf_square(x) = x * x
@noinline bbf_mul(x, y) = x * y

# The active float reaches `bbf_square` only through a box.
function bbf_store!(out, x)
    v = Base.inferencebarrier(x)
    out[] = bbf_square(v)::typeof(x)
    return nothing
end

# Two boxed floats, one active and one constant, in one dynamic call.
function bbf_store_mul!(out, x, c)
    v = Base.inferencebarrier(x)
    w = Base.inferencebarrier(c)
    out[] = bbf_mul(v, w)::typeof(x)
    return nothing
end

bbf_value(x) = bbf_square(Base.inferencebarrier(x))::typeof(x)

# The shape first seen: four-operand `hypot` with batched seeds (its rules no longer
# box, so this one also passes without the repair).
function bbf_hypot_store!(out, x, ys...)
    out[] = hypot(x, ys...)
    return nothing
end

@testset "Batched Reverse through a boxed $T" for T in (Float32, Float64)
    x = T(3)
    # d(x^2)/dx = 6 at x = 3, scaled by each lane's seed.
    out1 = Duplicated(Ref(zero(T)), Ref(one(T)))
    @test autodiff(Reverse, bbf_store!, out1, Active(x)) == ((nothing, T(6)),)
    @test out1.val[] == T(9)

    for seeds in ((T(1), T(-2)), (T(1), T(-2), T(0.5)))
        out = BatchDuplicated(Ref(zero(T)), map(Ref, seeds))
        res = autodiff(Reverse, bbf_store!, out, Active(x))
        @test res == ((nothing, map(s -> T(6) * s, seeds)),)
        @test res[1][2] isa NTuple{length(seeds), T}
        @test out.val[] == T(9)
        # The pass consumes every seed.
        @test all(iszero, map(getindex, out.dval))
    end

    # d(x * c)/dx = c = 1.5; the constant box keeps no derivative.
    out = BatchDuplicated(Ref(zero(T)), (Ref(one(T)), Ref(T(-2))))
    res = autodiff(Reverse, bbf_store_mul!, out, Active(x), Const(T(1.5)))
    @test res == ((nothing, (T(1.5), T(-3)), nothing),)
    @test out.val[] == T(4.5)

    # hypot(1/4, 1/4, 1/4, 1/4) = 1/2, so d/dx = (1/4) / (1/2) = 1/2.
    q = T(0.25)
    out = BatchDuplicated(Ref(zero(T)), (Ref(one(T)), Ref(T(-2))))
    res = autodiff(Reverse, bbf_hypot_store!, out, Active(q), Const(q), Const(q), Const(q))
    @test res == ((nothing, (T(0.5), T(-1)), nothing, nothing, nothing),)
    @test out.val[] == T(0.5)
end

@testset "Batched Forward through a boxed $T" for T in (Float32, Float64)
    res = autodiff(Forward, bbf_value, BatchDuplicated(T(3), (T(1), T(2))))
    @test Tuple(values(only(res))) == (T(6), T(12))
end
