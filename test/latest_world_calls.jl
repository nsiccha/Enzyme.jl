using Enzyme, Test

# `Base.invokelatest(f, x)` calls the method that `f` has in the newest world, and
# `Base.invoke_in_world(world, f, x)` the one it has in `world`. The world of the caller does not
# matter to either, so it must not matter to the derivative.

latest(f::F, x) where {F} = Base.invokelatest(f, x)::Float64
in_world(world, f::F, x) where {F} = Base.invoke_in_world(world, f, x)::Float64

const SQUARE = :(x[1]^2 + x[2])
const CUBE = :(x[1]^3 + x[2])

new_function(body) = Core.eval(Module(gensym(:Fresh)), :(f(x) = $body))
redefine(f, body) = Core.eval(parentmodule(f), :(f(x) = $body))
EnzymeRules.inactive(::typeof(redefine), args...) = nothing

function reverse_of(call, constants...)
    x, dx = [3.0, 5.0], zeros(2)
    _, value = autodiff(ReverseWithPrimal, call, Active, map(Const, constants)..., Duplicated(x, dx))
    return value, dx
end

function reverse_batch_of(call, constants...)
    x, dxs = [3.0, 5.0], (zeros(2), zeros(2))
    _, value = autodiff(ReverseWithPrimal, call, Active, map(Const, constants)..., BatchDuplicated(x, dxs))
    return value, dxs
end

function forward_of(call, constants...)
    slope, value = autodiff(ForwardWithPrimal, call, map(Const, constants)..., Duplicated([3.0, 5.0], [1.0, 0.0]))
    return value, slope
end

function forward_batch_of(call, constants...)
    slopes, value = autodiff(
        ForwardWithPrimal, call, map(Const, constants)..., BatchDuplicated([3.0, 5.0], ([1.0, 0.0], [0.0, 1.0])),
    )
    return value, Tuple(slopes)
end

function check(value, slopes, call, constants...)
    @test call(constants..., [3.0, 5.0]) == value
    @test reverse_of(call, constants...) == (value, slopes)
    @test reverse_batch_of(call, constants...) == (value, (slopes, slopes))
    @test forward_of(call, constants...) == (value, slopes[1])
    @test forward_batch_of(call, constants...) == (value, Tuple(slopes))
    return nothing
end

# The code of a function runs in the world in which the function was called, so what one of these
# functions defines is newer than the world that it differentiates in.
function check_latest(call)
    f = new_function(SQUARE)
    check(14.0, [6.0, 1.0], call, f)
    redefine(f, CUBE)
    check(32.0, [27.0, 1.0], call, f)
    Base.invokelatest(check, 32.0, [27.0, 1.0], call, f)
    return nothing
end

@testset "invokelatest from an older world" begin
    check_latest(latest)
end

function check_world()
    f = new_function(SQUARE)
    square = Base.get_world_counter()
    redefine(f, CUBE)
    cube = Base.get_world_counter()
    check(14.0, [6.0, 1.0], in_world, square, f)
    check(32.0, [27.0, 1.0], in_world, cube, f)
    check(32.0, [27.0, 1.0], in_world, typemax(UInt), f)
    Base.invokelatest(check, 14.0, [6.0, 1.0], in_world, square, f)
    Base.invokelatest(check, 32.0, [27.0, 1.0], in_world, cube, f)
    return nothing
end

@testset "invoke_in_world" begin
    check_world()

    # Enzyme's own methods do not exist in this world.
    before = Enzyme.Compiler.LOADED_WORLD[] - 1
    @test_throws Enzyme.Compiler.EnzymeWorldAgeError(before, before + 1) reverse_of(in_world, before, sum)
    @test_throws Enzyme.Compiler.EnzymeWorldAgeError(before, before + 1) forward_of(in_world, before, sum)
    message = sprint(showerror, Enzyme.Compiler.EnzymeWorldAgeError(before, before + 1))
    @test occursin("in world $before,", message) && occursin("load Enzyme before", message)
end

# The method that a call reaches changes between two calls, and between the two passes.
function before_and_after(f, x)
    before = latest(f, x)
    redefine(f, CUBE)
    return before + latest(f, x)
end

function scaled_sum(f, x)
    s = 0.0
    for i in 1:4
        i == 3 && redefine(f, CUBE)
        s += i * latest(f, x)
    end
    return s
end

function check_split(call, constants...)
    f = last(constants)
    x, dx = [3.0, 5.0], zeros(2)
    forward, pullback = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(call)}, Active, map(c -> Const{typeof(c)}, constants)...,
        Duplicated{typeof(x)},
    )
    tape, value, _ = forward(Const(call), map(Const, constants)..., Duplicated(x, dx))
    redefine(f, CUBE)
    pullback(Const(call), map(Const, constants)..., Duplicated(x, dx), 1.0, tape)
    @test (value, dx) == (14.0, [6.0, 1.0])
    return nothing
end

@testset "A redefinition while the derivative runs" begin
    @test reverse_of(before_and_after, new_function(SQUARE)) == (46.0, [33.0, 2.0])
    @test forward_of(before_and_after, new_function(SQUARE)) == (46.0, 33.0)
    @test reverse_of(scaled_sum, new_function(SQUARE)) == (266.0, [207.0, 10.0])
    @test forward_of(scaled_sum, new_function(SQUARE)) == (266.0, 207.0)
    check_split(latest, new_function(SQUARE))
    check_split(in_world, typemax(UInt), new_function(SQUARE))
end

# The function that is called latest calls another new one, which Julia looks up as it runs.
function check_nested()
    inner = new_function(SQUARE)
    outer = new_function(:($(Ref{Any}(inner))[](x)::Float64 * x[2]))
    check(70.0, [30.0, 19.0], latest, outer)
    redefine(inner, CUBE)
    check(160.0, [135.0, 37.0], latest, outer)
    return nothing
end

latest_keyword(f, x) = Base.invokelatest(f, x; power = 3)::Float64

# Julia boxes `power`, an integer or a float, in branches right before the call.
function latest_boxed(f, x)
    power = x[2] > 0 ? 3 : 0.5
    return Base.invokelatest(f, x, power)::Float64
end
in_world_boxed(world, f, x) = Base.invoke_in_world(world, f, x, x[2] > 0 ? 3 : 0.5)::Float64

function check_arguments()
    keyword = Core.eval(Module(gensym(:Fresh)), :(f(x; power = 2) = x[1]^power + x[2]))
    check(32.0, [27.0, 1.0], latest_keyword, keyword)
    power = Core.eval(Module(gensym(:Fresh)), :(f(x, power) = x[1]^power + x[2]))
    check(32.0, [27.0, 1.0], latest_boxed, power)
    check(32.0, [27.0, 1.0], in_world_boxed, Base.get_world_counter(), power)
    square = Core.eval(Module(gensym(:Fresh)), :(f(x) = x * x))
    @test autodiff(ReverseWithPrimal, latest, Active, Const(square), Active(3.0)) == ((nothing, 6.0), 9.0)
    closure = Base.invokelatest(Core.eval(Module(gensym(:Fresh)), :(s -> x -> s[1] * x[1] + x[2])), [2.0])
    dclosure = Enzyme.make_zero(closure)
    x, dx = [3.0, 5.0], zeros(2)
    autodiff(Reverse, latest, Active, Duplicated(closure, dclosure), Duplicated(x, dx))
    @test (dx, dclosure.s) == ([2.0, 1.0], [3.0])
    return nothing
end

@testset "What a new function is given and calls" begin
    check_nested()
    check_arguments()
end

@testset "The derivative report names the rule" begin
    f = new_function(SQUARE)
    report = Enzyme.derivative_report(() -> reverse_of(latest, f))
    @test report.value == (14.0, [6.0, 1.0])
    callees = Set(
        finding.callee for derivative in report.derivatives for finding in derivative.findings
            if finding.kind === :enzyme_runtime_fallback
    )
    @test callees == Set(["runtime_generic_augfwd", "runtime_generic_rev"])
end
