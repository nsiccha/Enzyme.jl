using Enzyme, Test

# The outer method is the same in both worlds. Only inference of its body
# sees that the method called through the field has changed.
struct WorldLoss{F}
    f::F
end
(l::WorldLoss)(x) = l.f(x[1])

function world_gradient(l, x)
    dx = zero(x)
    _, value = autodiff(ReverseWithPrimal, l, Active, Duplicated(x, dx))
    return value, dx
end

world_tangent(l, x) = only(autodiff(Forward, l, Duplicated(x, ones(length(x)))))

function world_entry(l, x)
    if Enzyme.Compiler.GPUCompiler.tls_world_age() == Base.get_world_counter()
        return world_gradient(l, x)
    end
    return Base.invokelatest(world_gradient, l, x)
end

function fresh_gradient(latest_first)
    old = Enzyme.Compiler.GPUCompiler.tls_world_age()
    square = Core.eval(Module(gensym(:Fresh)), :(square(x) = x * x))
    l = WorldLoss(square)
    x = [3.0]
    @test old < Base.get_world_counter()
    if latest_first
        @test Base.invokelatest(world_entry, l, x) == (9.0, [6.0])
    end
    # Inferring the untaken direct branch in the old world used to leave a
    # PrimalErrorThunk for the call through invokelatest, which then trapped.
    @test world_entry(l, x) == (9.0, [6.0])
    rt = Enzyme.Compiler.primal_return_type
    @test Base.invoke_in_world(old, rt, Reverse, typeof(l), Tuple{typeof(x)}) === Union{}
    @test Base.invokelatest(rt, Reverse, typeof(l), Tuple{typeof(x)}) === Float64
    return nothing
end

@testset "A newly defined callee is visible through invokelatest" begin
    fresh_gradient(true)
    fresh_gradient(false)
end

old_first(x) = x * x
new_first(x) = x * x
const BEFORE_CUBES = Base.get_world_counter()
old_first(x::Float64) = x * x * x
new_first(x::Float64) = x * x * x

@testset "Changing a callee without changing its return type" begin
    x = [3.0]
    for (f, latest_first) in ((old_first, false), (new_first, true))
        l = WorldLoss(f)
        if latest_first
            @test Base.invokelatest(world_gradient, l, x) == (27.0, [27.0])
            @test Base.invokelatest(world_tangent, l, x) == 27.0
        end
        @test Base.invoke_in_world(BEFORE_CUBES, world_gradient, l, x) == (9.0, [6.0])
        @test Base.invoke_in_world(BEFORE_CUBES, world_tangent, l, x) == 6.0
        @test Base.invokelatest(world_gradient, l, x) == (27.0, [27.0])
        @test Base.invokelatest(world_tangent, l, x) == 27.0
        @test Base.invoke_in_world(BEFORE_CUBES, world_gradient, l, x) == (9.0, [6.0])
        @test Base.invoke_in_world(BEFORE_CUBES, world_tangent, l, x) == 6.0
    end

    # An unrelated definition must not force another latest-world compilation.
    n = length(Enzyme.Compiler.cache)
    @eval unrelated_to_loss(x) = x
    @test Base.invokelatest(world_gradient, WorldLoss(old_first), x) == (27.0, [27.0])
    @test length(Enzyme.Compiler.cache) == n
end

# GPUCompiler 2.30 caps the code in its Julia 1.10 cache just below `typemax(UInt)`. Inference
# in the generators of `thunk` and `primal_return_type` took such callees for replaced ones and
# stored no backedges for them, so redefining one left the derivative of its old code in use.
@noinline later_changed(x) = x * x
calls_later_changed(x) = later_changed(x[1])
@noinline later_retyped(x) = x * x
calls_later_retyped(x) = later_retyped(x[1])

# More methods than inference looks through for an unknown `Val`: only the constant argument
# of `by_constant` tells which one is called.
for n in 1:5
    @eval @noinline later_scaled(x, ::Val{$n}) = $n * x
    @eval @noinline later_interpreted(x, ::Val{$n}) = $n * x
end
@noinline by_constant(x, n) = later_scaled(x, Val(n))
calls_by_constant(x) = by_constant(x[1], 2)
# Julia interprets the optimized code of this one with the constant, instead of inferring it
# again, and stores the edges found that way separately. The callee's code has to be in the
# cache already, here from the derivative of `calls_interpreted_directly`.
# Only tested on Julia 1.10: on 1.12 and 1.13, where GPUCompiler has no such cache, the
# derivative of `calls_by_interpretation` still does not follow the redefinition.
Base.@constprop :aggressive Base.@assume_effects :foldable by_interpretation(x, n) = later_interpreted(x, Val(n))
calls_by_interpretation(x) = by_interpretation(x[1], 2)
calls_interpreted_directly(x) = later_interpreted(x[1], Val(2))

@testset "A callee redefined after its caller was differentiated" begin
    rt = Enzyme.Compiler.primal_return_type
    x = [3.0]
    @test world_gradient(calls_later_changed, x) == (9.0, [6.0])
    @test world_tangent(calls_later_changed, x) == 6.0
    @eval @noinline later_changed(x) = x * x * x
    @test Base.invokelatest(world_gradient, calls_later_changed, x) == (27.0, [27.0])
    @test Base.invokelatest(world_tangent, calls_later_changed, x) == 27.0

    for mode in (Forward, Reverse)
        @test rt(mode, typeof(calls_later_retyped), Tuple{Vector{Float64}}) === Float64
    end
    @eval @noinline later_retyped(x) = Float32(x)
    for mode in (Forward, Reverse)
        @test Base.invokelatest(rt, mode, typeof(calls_later_retyped), Tuple{Vector{Float64}}) === Float32
    end

    retyped = VERSION < v"1.11-" ? (calls_interpreted_directly, calls_by_interpretation) : (calls_interpreted_directly,)
    fs = (retyped..., calls_by_constant)
    for f in fs
        @test world_gradient(f, x) == (6.0, [2.0])
        @test world_tangent(f, x) == 2.0
    end
    for f in retyped, mode in (Forward, Reverse)
        @test rt(mode, typeof(f), Tuple{Vector{Float64}}) === Float64
    end
    @eval @noinline later_scaled(x, ::Val{2}) = Float32(20 * x)
    @eval @noinline later_interpreted(x, ::Val{2}) = Float32(20 * x)
    for f in fs
        @test Base.invokelatest(world_gradient, f, x) == (60.0, [20.0])
        @test Base.invokelatest(world_tangent, f, x) == 20.0
    end
    for f in retyped, mode in (Forward, Reverse)
        @test Base.invokelatest(rt, mode, typeof(f), Tuple{Vector{Float64}}) === Float32
    end
end
