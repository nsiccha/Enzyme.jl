using Enzyme, Test

# A function that is not inlined reads a field of an object whose type it does not know. Its reverse
# adds to the shadow of the object, but if it ran apart from the call in the forward pass, the caller
# passed `nothing` instead of that shadow, which raised a `BoundsError`.
struct FieldPair
    a::Vector{Float64}
    b::Float64
end
mutable struct FieldBox
    a::Vector{Float64}
    b::Float64
end

# With `@nospecialize`, as for `getindex(t::Tuple, i::Int)` in Base, Julia compiles these functions for any tuple or
# object, and calls that directly where it does not know the type.
@noinline fr_element(@nospecialize(t::Tuple), i::Int) = t[i]
@noinline fr_through(@nospecialize(t::Tuple), i::Int) = fr_element(t, i)
@noinline fr_named(@nospecialize(t), s::Symbol) = getfield(t, s)
@noinline fr_numbered(@nospecialize(t), i::Int) = getfield(t, i)

# The same object, but the compiler only knows that it is a tuple, or nothing about it.
fr_some_tuple(t) = Base.inferencebarrier(t)::Tuple
fr_some_object(t) = Base.inferencebarrier(t)

# The loop stores what it computes, so the reverse of the read before it cannot run together with that read.
function fr_squares!(y, x)
    for k in eachindex(y, x)
        @inbounds y[k] = x[k]^2
    end
    return nothing
end
fr_product!(y, x) = (fr_squares!(y, x); y[1] * y[2])

fr_arrays(y, t, i) = fr_product!(y, fr_element(fr_some_tuple(t), i)::Vector{Float64})
fr_arrays_through(y, t, i) = fr_product!(y, fr_through(fr_some_tuple(t), i)::Vector{Float64})
fr_arrays_base(y, t, i) = fr_product!(y, (@noinline getindex(fr_some_tuple(t), i))::Vector{Float64})
fr_symbol(y, t, s) = fr_product!(y, fr_named(fr_some_object(t), s)::Vector{Float64})
fr_number(y, t, i) = (y[1] = (fr_numbered(fr_some_object(t), i)::Float64)^2; y[1] * sum(t.a))
fr_new_tuple(y, x, i) = fr_product!(y, fr_element(fr_some_tuple((x, 2 .* x)), i)::Vector{Float64})
fr_mixed_tuple(y, x, z, i) = fr_product!(y, fr_element(fr_some_tuple((x, z)), i)::Vector{Float64})
fr_new_numbers(y, x, i) = (y[1] = (fr_element(fr_some_tuple((x, 2x)), i)::Float64)^2; y[1] * x)
fr_weighted(y, x, t, i) = (y .= x .* (fr_element(fr_some_tuple(t), i)::Vector{Float64}); y[1] * y[2])
function fr_loop(y, t, n)
    s = 0.0
    for i in 1:n
        fr_squares!(y, fr_element(fr_some_tuple(t), i)::Vector{Float64})
        s += i * y[1] * y[2]
    end
    return s
end

fr_work() = Duplicated(zeros(2), zeros(2))
# The gradient of `x[1]^2 * x[2]^2`
fr_product_gradient(x) = 2 * x[1] * x[2] .* [x[2], x[1]]

const FR_X = [1.0, 2.0]
const FR_Y = [3.0, 4.0]

@testset "Element of a tuple of arrays: $f" for f in (fr_arrays, fr_arrays_through, fr_arrays_base)
    t = (copy(FR_X), copy(FR_Y))
    d = (zero(FR_X), zero(FR_Y))
    autodiff(Reverse, f, Active, fr_work(), Duplicated(t, d), Const(2))
    @test d == (zero(FR_X), fr_product_gradient(FR_Y))
    @test t == (FR_X, FR_Y)
    autodiff(set_runtime_activity(Reverse), f, Active, fr_work(), Duplicated(t, d), Const(1))
    @test d == (fr_product_gradient(FR_X), fr_product_gradient(FR_Y))
    ds = ((zero(FR_X), zero(FR_Y)), (zero(FR_X), zero(FR_Y)))
    autodiff(Reverse, f, Active, BatchDuplicated(zeros(2), (zeros(2), zeros(2))), BatchDuplicated(t, ds), Const(2))
    @test all(==((zero(FR_X), fr_product_gradient(FR_Y))), ds)
    @test only(autodiff(Forward, f, fr_work(), Duplicated(t, (ones(2), ones(2))), Const(2))) == sum(fr_product_gradient(FR_Y))

    d = (zero(FR_X), zero(FR_Y))
    y, dt = fr_work(), Duplicated(t, d)
    forward, reverse = autodiff_thunk(
        ReverseSplitNoPrimal, Const{typeof(f)}, Active, typeof(y), typeof(dt), Const{Int},
    )
    tape, _, _ = forward(Const(f), y, dt, Const(2))
    reverse(Const(f), y, dt, Const(2), 1.0, tape)
    @test d == (zero(FR_X), fr_product_gradient(FR_Y))
end

@testset "In a loop" begin
    t = (copy(FR_X), copy(FR_Y), copy(FR_X))
    d = map(zero, t)
    autodiff(Reverse, fr_loop, Active, fr_work(), Duplicated(t, d), Const(3))
    @test d == (fr_product_gradient(FR_X), 2 .* fr_product_gradient(FR_Y), 3 .* fr_product_gradient(FR_X))
end

@testset "Field by name or number" begin
    d = FieldBox(zero(FR_X), 0.0)
    autodiff(Reverse, fr_symbol, Active, fr_work(), Duplicated(FieldBox(FR_X, 1.5), d), Const(:a))
    @test d.a == fr_product_gradient(FR_X) && d.b == 0.0

    # The value is `b^2 * (a[1] + a[2])`.
    d = FieldBox(zero(FR_X), 0.0)
    autodiff(Reverse, fr_number, Active, fr_work(), Duplicated(FieldBox(FR_X, 1.5), d), Const(2))
    @test d.a == [2.25, 2.25] && d.b == 9.0

    d = Ref(FieldPair(zero(FR_X), 0.0))
    autodiff(Reverse, fr_number, Active, fr_work(), MixedDuplicated(FieldPair(FR_X, 1.5), d), Const(2))
    @test d[].a == [2.25, 2.25] && d[].b == 9.0
end

@testset "Tuple made by the function" begin
    d = zero(FR_X)
    autodiff(Reverse, fr_new_tuple, Active, fr_work(), Duplicated(copy(FR_X), d), Const(2))
    @test d == 16 .* fr_product_gradient(FR_X)
    # A boxed tuple that also contains a constant array still needs a shadow.
    c = copy(FR_X)
    d = zero(FR_Y)
    autodiff(Reverse, fr_mixed_tuple, Active, fr_work(), Const(c), Duplicated(copy(FR_Y), d), Const(2))
    @test d == fr_product_gradient(FR_Y)
    @test c == FR_X
    @test autodiff(Reverse, fr_new_numbers, Active, fr_work(), Active(1.5), Const(2))[1][2] == 12 * 1.5^2
    @test autodiff(Reverse, fr_new_numbers, Active, fr_work(), Active(1.5), Const(1))[1][2] == 3 * 1.5^2
end

@testset "Constant tuple" begin
    t = (copy(FR_X), copy(FR_Y))
    # The function puts the constant tuple where the compiler does not know its type.
    for mode in (Reverse, set_runtime_activity(Reverse))
        d = zero(FR_X)
        autodiff(mode, fr_weighted, Active, fr_work(), Duplicated(copy(FR_X), d), Const(t), Const(2))
        @test d == 12 .* [FR_X[2], FR_X[1]]
        @test t == (FR_X, FR_Y)
    end
    forward = autodiff(
        set_runtime_activity(Forward), fr_weighted, fr_work(), Duplicated(copy(FR_X), ones(2)), Const(t), Const(2),
    )
    @test only(forward) == 36.0
end

# What a function reads by a rule that calls it inactive stays inactive.
@noinline fr_inactive(@nospecialize(t::Tuple), i::Int) = t[i]
EnzymeRules.inactive(::typeof(fr_inactive), args...) = nothing
fr_with_inactive(x, i) = x * (fr_inactive(fr_some_tuple((x, 2x)), i)::Float64)

@testset "Inactive function" begin
    @test autodiff(Reverse, fr_with_inactive, Active, Active(1.5), Const(2))[1][1] == 3.0
end
