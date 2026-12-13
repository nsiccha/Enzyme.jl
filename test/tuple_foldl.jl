using Enzyme, Test

mixed_terms(x, ::Val{N}) where {N} = ntuple(i -> i == 2 || i == 6 ? false : i * x[1], Val(N))
mixed_sum(x, n) = sum(mixed_terms(x, n))

weighted_term(seed, x) = seed * x
weighted_term(seed, ::Nothing) = false
function mapped_sum(x, seed)
    values = ntuple(i -> i == 2 || i == 6 ? nothing : i * x[1], Val(length(seed)))
    return sum(map(weighted_term, seed, values))
end

@testset "Reverse through long mixed tuple sums" begin
    x = [0.2]
    for n in (31, 32, 33, 42)
        dx = zero(x)
        autodiff(Reverse, mixed_sum, Active, Duplicated(x, dx), Const(Val(n)))
        @test dx == [sum(1:n) - 8]
    end
    dx = zero(x)
    seed = ntuple(Returns(1.0), 42)
    autodiff(Reverse, mapped_sum, Active, Duplicated(x, dx), Const(seed))
    @test dx == [895.0]
end

# Exercise order and an explicit initial value. Both the first and last
# fields have a different type from the middle fields.
const FOLD_KEYS = ntuple(i -> Symbol(:v, i), 34)
subtract_accumulator(acc, x) = x - acc
function named_fold(x)
    values = (true, ntuple(i -> i * x[1], Val(32))..., false)
    record = NamedTuple{FOLD_KEYS}(values)
    return foldl(subtract_accumulator, record; init = 2x[1])
end

@testset "Ordered fold over a NamedTuple" begin
    x = [0.25]
    dx = zero(x)
    primal = autodiff(ReverseWithPrimal, named_fold, Active, Duplicated(x, dx))[2]
    @test primal === named_fold(x)
    # 2 + 1 - 2 + 3 - 4 + ... + 31 - 32
    @test dx == [-14.0]
end

struct CustomFold end
(::CustomFold)(a, b) = a + b
custom_fold(x) = Base._foldl_impl(CustomFold(), x[1], mixed_terms(x, Val(33)))

@testset "Tuple fold before a new method" begin
    @test autodiff(Forward, custom_fold, Duplicated([0.25], [1.0]))[1] == 554.0
end

Base._foldl_impl(::CustomFold, init, itr::Tuple) = 2init

@testset "Tuple fold respects a more specific method added after compilation" begin
    @test autodiff(Forward, custom_fold, Duplicated([0.25], [1.0]))[1] == 2.0
end
