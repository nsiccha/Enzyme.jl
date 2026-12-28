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

# Compile both derivatives before adding methods. If the methods already exist when
# inference first runs, the old lookup has an upper bound and needs no invalidation.
@noinline specialize_old_first(x) = x * x
@noinline specialize_new_first(x) = x * x

function check_world_return(world, f, value, slope; checked_first = false)
    l = WorldLoss(f)
    x = [3.0]
    types = Tuple{typeof(l), typeof(x)}
    checked = checked_first ? only(Base.return_types(world_gradient, types; world)) : nothing
    for mode in (Reverse, Forward)
        rt = Base.invoke_in_world(world, Enzyme.Compiler.primal_return_type, mode, typeof(l), Tuple{typeof(x)})
        @test rt === typeof(value)
    end
    if !checked_first
        checked = only(Base.return_types(world_gradient, types; world))
    end
    @test checked === Tuple{typeof(value), typeof(x)}
    @test Base.invoke_in_world(world, world_gradient, l, x) == (value, [slope])
    return @test Base.invoke_in_world(world, world_tangent, l, x) == slope
end

@testset "A more specific callee changes the inferred return type" begin
    old = Base.get_world_counter()
    check_world_return(old, specialize_old_first, 9.0, 6.0)
    check_world_return(old, specialize_new_first, 9.0, 6.0; checked_first = true)
    n = length(Enzyme.Compiler.cache)
    @eval specialize_old_first(x::String) = x
    check_world_return(Base.get_world_counter(), specialize_old_first, 9.0, 6.0)
    @test length(Enzyme.Compiler.cache) == n

    @eval @noinline specialize_old_first(x::Float64) = Float32(x * x * x)
    @eval @noinline specialize_new_first(x::Float64) = Float32(x * x * x)
    new = Base.get_world_counter()
    check_world_return(old, specialize_old_first, 9.0, 6.0)
    check_world_return(new, specialize_old_first, 27.0f0, 27.0)
    check_world_return(new, specialize_new_first, 27.0f0, 27.0; checked_first = true)
    check_world_return(old, specialize_new_first, 9.0, 6.0; checked_first = true)
end

# The result type can stay the same even when the inferred constant changes.
@noinline area_at_radius(r) = 1.0
twice_area(x) = 2.0 * area_at_radius(x[1])

@testset "A more specific callee no longer returns a constant" begin
    x = [3.0]
    @test world_gradient(twice_area, x) == (2.0, [0.0])
    @test world_tangent(twice_area, x) == 0.0
    @eval @noinline area_at_radius(r::Float64) = r * r
    @test Base.invokelatest(world_gradient, twice_area, x) == (18.0, [12.0])
    @test Base.invokelatest(world_tangent, twice_area, x) == 12.0
end

# The return type stays Float64. Invalidation must reach the differentiated
# function through each helper even when the helper is not inlined.
one_leaf(x::Number) = 2.0 * x
@noinline one_inner(x) = one_leaf(x)
one_outer(x) = one_inner(x) + x

two_leaf(x::Number) = 2.0 * x
@noinline two_inner(x) = two_leaf(x)
@noinline two_middle(x) = two_inner(x)
two_outer(x) = two_middle(x) + x

world_scalar_gradient(f) = only(Enzyme.gradient(Reverse, Const(f), 1.0))

@testset "A more specific method behind one or two helpers" begin
    for f in (one_outer, two_outer)
        @test Base.invokelatest(f, 1.0) === 3.0
        @test Base.invokelatest(world_scalar_gradient, f) === 3.0
    end
    @eval one_leaf(x::Float64) = 3.0 * x
    @eval two_leaf(x::Float64) = 3.0 * x
    for f in (one_outer, two_outer)
        @test Base.invokelatest(f, 1.0) === 4.0
        @test Base.invokelatest(world_scalar_gradient, f) === 4.0
    end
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

# Code whose generator bounds it at the world it ran in, and names what it depends on. Julia
# follows those edges and keeps the code in every later world. Inference in the generators of
# `thunk` and `primal_return_type` took such code, and all that calls it, for code that had
# already been replaced, and followed none of the edges of the callers.
bounded_dependency(x) = x
function bounded_generator(world::UInt, source, self, x)
    match = only(Base._methods_by_ftype(Tuple{typeof(bounded_dependency), Float64}, -1, world))
    general = match.method.sig === Tuple{typeof(bounded_dependency), Any}
    lowered = Expr(
        :lambda, Any[Symbol("#self#"), :x],
        Expr(Symbol("scope-block"), Expr(:block, Expr(:return, general))),
    )
    ci = Meta.lower(@__MODULE__, lowered)
    ci.min_world = world
    ci.max_world = world
    ci.edges = Any[Core.Compiler.specialize_method(match)]
    return ci
end
@eval function bounded(x)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, bounded_generator))
end

# Never called before the redefinition: native code of the primal has backedges of its own,
# which hid the fault.
for name in (:reverse, :forward, :split, :returned, :specialized)
    callee, primal = Symbol(:bounded_callee_, name), Symbol(:beside_bounded_, name)
    @eval @noinline $callee(x) = x * x
    @eval $primal(x) = bounded(x[1]) ? $callee(x[1]) : zero(x[1])
end

function split_world_gradient(f, x)
    dx = zero(x)
    forward, pullback = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(x)})
    tape, value, _ = forward(Const(f), Duplicated(x, dx))
    pullback(Const(f), Duplicated(x, dx), 1.0, tape)
    return value, dx
end

@testset "A callee redefined beside generated code bounded at the present world" begin
    rt = Enzyme.Compiler.primal_return_type
    x = [3.0]
    @test world_gradient(beside_bounded_reverse, x) == (9.0, [6.0])
    @test world_tangent(beside_bounded_forward, x) == 6.0
    @test split_world_gradient(beside_bounded_split, x) == (9.0, [6.0])
    @test world_gradient(beside_bounded_specialized, x) == (9.0, [6.0])
    for mode in (Forward, Reverse)
        @test rt(mode, typeof(beside_bounded_returned), Tuple{Vector{Float64}}) === Float64
    end

    @eval @noinline bounded_callee_reverse(x) = x * x * x
    @eval @noinline bounded_callee_forward(x) = x * x * x
    @eval @noinline bounded_callee_split(x) = x * x * x
    @eval @noinline bounded_callee_specialized(x::Float64) = x * x * x
    @eval @noinline bounded_callee_returned(x) = Float32(x)

    @test Base.invokelatest(world_gradient, beside_bounded_reverse, x) == (27.0, [27.0])
    @test Base.invokelatest(world_tangent, beside_bounded_forward, x) == 27.0
    @test Base.invokelatest(split_world_gradient, beside_bounded_split, x) == (27.0, [27.0])
    @test Base.invokelatest(world_gradient, beside_bounded_specialized, x) == (27.0, [27.0])
    for mode in (Forward, Reverse)
        @test Base.invokelatest(rt, mode, typeof(beside_bounded_returned), Tuple{Vector{Float64}}) === Float32
    end

    # Even on the same method table, an unrelated definition compiles nothing again.
    n = length(Enzyme.Compiler.cache)
    @eval unrelated_to_bounded(x) = x
    @eval bounded_dependency(x::String) = x
    @test Base.invokelatest(world_gradient, beside_bounded_reverse, x) == (27.0, [27.0])
    @test Base.invokelatest(world_tangent, beside_bounded_forward, x) == 27.0
    @test length(Enzyme.Compiler.cache) == n

    # Only the generator looked this method up. In Julia 1.10, adding a more specific
    # method and removing it notify the inference cache through different callbacks.
    @eval bounded_dependency(x::Float64) = x
    @test Base.invokelatest(world_gradient, beside_bounded_reverse, x) == (0.0, [0.0])
    @test Base.invokelatest(world_tangent, beside_bounded_forward, x) == 0.0
    Base.delete_method(Base.invokelatest(which, bounded_dependency, Tuple{Float64}))
    @test Base.invokelatest(world_gradient, beside_bounded_reverse, x) == (27.0, [27.0])
    @test Base.invokelatest(world_tangent, beside_bounded_forward, x) == 27.0
end
