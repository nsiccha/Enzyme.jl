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
