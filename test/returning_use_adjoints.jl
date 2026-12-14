using Enzyme, Test

# Under --check-bounds=yes the product can precede a branch to a bounds
# error. Every returning path still stores it, even if we read another slot.
@inline function checked_store!(v, x, b, i)
    product = x * b
    @boundscheck checkbounds(v, i)
    return @inbounds v[i] = product
end

@inline function expanded_store!(v, x, b, i)
    product = x * b
    @boundscheck if !(1 <= i <= length(v))
        throw(BoundsError(v, i))
    end
    return @inbounds v[i] = product
end

function store_and_read!(store!, v, x, b, i, j, weight)
    @inbounds store!(v, x, b, i)
    return @inbounds weight * v[j] - x
end

function store_gradient(mode, store!, b, j)
    v = [0.0, 1.0]
    grads, value = autodiff(
        mode, store_and_read!, Active, Const(store!), Duplicated(v, zero(v)),
        Active(1.0), Const(b), Const(1), Const(j), Const(1.0),
    )
    return v, value, grads[3]
end

@testset "A bounds error cannot skip a use on a returning path" begin
    for store! in (checked_store!, expanded_store!)
        v, value, dx = store_gradient(ReverseWithPrimal, store!, Inf, 2)
        @test v == [Inf, 1.0]
        @test value == 0.0
        @test isnan(dx)

        strong = Enzyme.set_strong_zero(ReverseWithPrimal)
        @test store_gradient(strong, store!, Inf, 2)[3] == -1.0
        @test store_gradient(ReverseWithPrimal, store!, 3.0, 1)[3] == 2.0
        @test store_gradient(ReverseWithPrimal, store!, 3.0, 2)[3] == -1.0
    end
end
