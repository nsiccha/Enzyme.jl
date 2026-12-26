using Enzyme, Test

# A function that is not inlined reads a field of an object whose type it does not know. Its reverse
# adds to the shadow of the object, but the caller passed `nothing` instead of that shadow.
struct FieldPair
    a::Vector{Float64}
    b::Float64
end
mutable struct FieldBox
    a::Vector{Float64}
    b::Float64
end

@noinline fr_element(@nospecialize(t::Tuple), i::Int) = t[i]
@noinline fr_through(@nospecialize(t::Tuple), i::Int) = fr_element(t, i)
@noinline fr_named(@nospecialize(t), s::Symbol) = getfield(t, s)
@noinline fr_numbered(@nospecialize(t), i::Int) = getfield(t, i)

fr_arrays(t, i) = sum(abs2, fr_element(t, i)::Vector{Float64})
fr_arrays_through(t, i) = sum(abs2, fr_through(t, i)::Vector{Float64})
fr_symbol(t, s) = sum(abs2, fr_named(t, s)::Vector{Float64})
fr_number(t, i) = (fr_numbered(t, i)::Float64)^2 + sum(t.a)
fr_symbol_number(t, s) = (fr_named(t, s)::Float64)^2 + sum(t.a)
fr_new_tuple(x, i) = sum(abs2, fr_element((x, 2 .* x), i)::Vector{Float64})
fr_new_numbers(x, i) = (fr_element((x, 2x), i)::Float64)^2
fr_weighted(x, t, i) = sum(x .* (fr_element(t, i)::Vector{Float64}))
function fr_loop(t, n)
    s = 0.0
    for i in 1:n
        s += i * sum(abs2, fr_element(t, i)::Vector{Float64})
    end
    return s
end

const FR_X = [1.0, 2.0]
const FR_Y = [3.0, 4.0]

@testset "Element of a tuple of arrays: $f" for f in (fr_arrays, fr_arrays_through)
    t = (copy(FR_X), copy(FR_Y))
    d = (zero(FR_X), zero(FR_Y))
    autodiff(Reverse, f, Active, Duplicated(t, d), Const(2))
    @test d == ([0.0, 0.0], [6.0, 8.0])
    @test t == (FR_X, FR_Y)
    autodiff(set_runtime_activity(Reverse), f, Active, Duplicated(t, d), Const(1))
    @test d == ([2.0, 4.0], [6.0, 8.0])
    ds = ntuple(Returns((zero(FR_X), zero(FR_Y))), 2)
    ds = map(deepcopy, ds)
    autodiff(Reverse, f, Active, BatchDuplicated(t, ds), Const(2))
    @test all(==(([0.0, 0.0], [6.0, 8.0])), ds)
    @test only(autodiff(Forward, f, Duplicated(t, (ones(2), ones(2))), Const(2))) == 14.0

    d = (zero(FR_X), zero(FR_Y))
    forward, reverse = autodiff_thunk(
        ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{typeof(t)}, Const{Int},
    )
    tape, _, _ = forward(Const(f), Duplicated(t, d), Const(2))
    reverse(Const(f), Duplicated(t, d), Const(2), 1.0, tape)
    @test d == ([0.0, 0.0], [6.0, 8.0])
end

@testset "In a loop" begin
    t = (copy(FR_X), copy(FR_Y), copy(FR_X))
    d = map(zero, t)
    autodiff(Reverse, fr_loop, Active, Duplicated(t, d), Const(3))
    @test d == (2 .* FR_X, 4 .* FR_Y, 6 .* FR_X)
end

@testset "Field by name or number" begin
    d = FieldBox(zero(FR_X), 0.0)
    autodiff(Reverse, fr_symbol, Active, Duplicated(FieldBox(FR_X, 1.5), d), Const(:a))
    @test d.a == [2.0, 4.0] && d.b == 0.0

    d = FieldBox(zero(FR_X), 0.0)
    autodiff(Reverse, fr_number, Active, Duplicated(FieldBox(FR_X, 1.5), d), Const(2))
    @test d.a == [1.0, 1.0] && d.b == 3.0

    d = FieldBox(zero(FR_X), 0.0)
    autodiff(Reverse, fr_symbol_number, Active, Duplicated(FieldBox(FR_X, 1.5), d), Const(:b))
    @test d.a == [1.0, 1.0] && d.b == 3.0

    d = Ref(FieldPair(zero(FR_X), 0.0))
    autodiff(Reverse, fr_number, Active, MixedDuplicated(FieldPair(FR_X, 1.5), d), Const(2))
    @test d[].a == [1.0, 1.0] && d[].b == 3.0
end

@testset "Tuple made by the function" begin
    d = zero(FR_X)
    autodiff(Reverse, fr_new_tuple, Active, Duplicated(copy(FR_X), d), Const(2))
    @test d == 8 .* FR_X
    @test autodiff(Reverse, fr_new_numbers, Active, Active(1.5), Const(2))[1][1] == 12.0
    @test autodiff(Reverse, fr_new_numbers, Active, Active(1.5), Const(1))[1][1] == 3.0
end

@testset "Constant tuple" begin
    d = zero(FR_X)
    t = (copy(FR_X), copy(FR_Y))
    autodiff(Reverse, fr_weighted, Active, Duplicated(copy(FR_X), d), Const(t), Const(2))
    @test d == FR_Y
    @test t == (FR_X, FR_Y)
    @test only(autodiff(Forward, fr_weighted, Duplicated(copy(FR_X), ones(2)), Const(t), Const(2))) == 7.0
end

# What a function reads by a rule that calls it inactive stays inactive.
@noinline fr_inactive(@nospecialize(t::Tuple), i::Int) = t[i]
EnzymeRules.inactive(::typeof(fr_inactive), args...) = nothing
fr_with_inactive(x, i) = x * (fr_inactive((x, 2x), i)::Float64)

@testset "Inactive function" begin
    @test autodiff(Reverse, fr_with_inactive, Active, Active(1.5), Const(2))[1][1] == 3.0
end
