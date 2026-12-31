using Enzyme, Test

# A derivative of a call that has no method raises the `MethodError` that Julia raises for the
# call. That error must not outlive its reason: once a method exists, or in a world that has one,
# the same call has a derivative.

const HIDDEN = Ref{Any}(nothing)
hidden(x) = HIDDEN[](x)::Float64
direct(f::F, x) where {F} = f(x)

const SQUARE = :(x[1]^2 + x[2])
new_function(body = SQUARE) = Core.eval(Module(gensym(:Fresh)), :(f(x) = $body))
define(f, signature, body) = Core.eval(parentmodule(f), :($(nameof(f))($signature) = $body))

outcome(g, args...) = try
    g(args...)
catch err
    err isa MethodError || rethrow()
    MethodError
end

function reverse_of(call, constants...)
    x, dx = [3.0, 5.0], zeros(2)
    autodiff(Reverse, call, Active, map(Const, constants)..., Duplicated(x, dx))
    return dx
end
forward_of(call, constants...) = only(autodiff(Forward, call, map(Const, constants)..., Duplicated([3.0, 5.0], [1.0, 0.0])))

# With a concrete annotation the thunk is the first to look the method up.
function split_of(f)
    x, dx = [3.0, 5.0], zeros(2)
    forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active{Float64}, Duplicated{Vector{Float64}})
    tape, _, _ = forward(Const(f), Duplicated(x, dx))
    reverse(Const(f), Duplicated(x, dx), 1.0, tape)
    return dx
end
function deferred_of(f)
    x, dx = [3.0, 5.0], zeros(2)
    autodiff_deferred(Reverse, Const(f), Active{Float64}, Duplicated(x, dx))
    return dx
end
instance_of(f) = Enzyme.my_methodinstance(Reverse, typeof(f), Tuple{Vector{Float64}}).def.name
return_type_of(f) = Enzyme.Compiler.primal_return_type(Reverse, typeof(f), Tuple{Vector{Float64}})

const SLOPES = [6.0, 1.0]
const LOOKUPS = (
    (split_of, SLOPES), (deferred_of, SLOPES), (instance_of, :f), (return_type_of, Float64),
    (reverse_of ∘ Returns(hidden), SLOPES), (forward_of ∘ Returns(hidden), 6.0),
)

# The code of a function runs in the world in which the function was called, so what one of these
# functions defines is newer than the world that it differentiates in.
function fails_then_works(g, right)
    f = HIDDEN[] = new_function()
    old = Enzyme.Compiler.GPUCompiler.tls_world_age()
    @test outcome(g, f) === MethodError
    @test outcome(g, f) === MethodError
    @test Base.invokelatest(outcome, g, f) == right
    # The answer for the old world stays the right one there.
    @test Base.invoke_in_world(old, outcome, g, f) === MethodError
    @test Base.invokelatest(outcome, g, f) == right
    return nothing
end

@testset "A function that was too new for the first attempt" begin
    @testset "$g" for (g, right) in LOOKUPS
        fails_then_works(g, right)
    end
    f = new_function()
    @test Base.invokelatest(outcome, reverse_of, direct, f) == SLOPES
    @test Base.invokelatest(outcome, forward_of, direct, f) == 6.0
end

@testset "A method that is defined after the first attempt" begin
    @testset "$g" for (g, right) in LOOKUPS
        f = HIDDEN[] = Core.eval(Module(gensym(:Fresh)), :(f(x::Int) = x))
        @test Base.invokelatest(outcome, g, f) === MethodError
        define(f, :(x::String), :(1.0))
        @test Base.invokelatest(outcome, g, f) === MethodError
        before = Base.get_world_counter()
        define(f, :(x::Vector{Float64}), SQUARE)
        @test Base.invokelatest(outcome, g, f) == right
        @test Base.invoke_in_world(before, outcome, g, f) === MethodError
        @test Base.invokelatest(outcome, g, f) == right
    end
end

@testset "An ambiguous call that a later method decides" begin
    @testset "$g" for (g, right) in LOOKUPS
        f = HIDDEN[] = Core.eval(Module(gensym(:Fresh)), :(f(x::Union{Vector{Float64}, Int}) = 1.0))
        define(f, :(x::Union{Vector{Float64}, String}), :(2.0))
        @test Base.invokelatest(outcome, g, f) === MethodError
        define(f, :(x::Vector{Float64}), SQUARE)
        @test Base.invokelatest(outcome, g, f) == right
    end
end

# A deferred derivative whose return type cannot carry a derivative raises an error of its own.
function deferred_id(f)
    API = Enzyme.API
    return Enzyme.Compiler.deferred_id_codegen(
        Const{typeof(f)}, Duplicated, Tuple{Duplicated{Vector{Float64}}}, Val(API.DEM_ForwardMode), Val(1),
        Val((false, false)), Val(false), Val(false), UnionAll, Val(false), Val(false), Val(false), Val(false),
    )
end

@testset "A return type that a later method changes" begin
    f = new_function(1)
    @test_throws "guaranteed to be constant" Base.invokelatest(deferred_id, f)
    define(f, :x, SQUARE)
    @test Base.invokelatest(deferred_id, f) isa UInt
end

# Inference asks for a derivative also when it does not know the function. No method can take
# every such call, so nothing has to be watched, and an edge would list thousands of methods.
@testset "A function that inference does not know: $F" for F in (Any, Function, Union{typeof(sin), typeof(cos)}, DataType)
    query = Enzyme.Compiler.primal_return_type
    for mode in (typeof(Reverse), typeof(Forward))
        # On Julia 1.10, a malformed edge makes this throw.
        @test Base.return_types(query, Tuple{mode, Type{F}, Type{Tuple{Vector{Float64}}}}) == Any[Union{}]
        source = @static VERSION >= v"1.12-" ? only(methods(query)) : LineNumberNode(@__LINE__, @__FILE__)
        code = Enzyme.Compiler.primal_return_type_generator(
            Base.get_world_counter(), source, typeof(query), mode, Type{F}, Type{Tuple{Vector{Float64}}},
        )
        @test length(something(code.edges, Any[])) < 10
    end
end
