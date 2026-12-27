using Enzyme, Test

# `Base.Experimental.@opaque` builds a `Core.OpaqueClosure`, and Julia's codegen calls a
# closure of known type through its `specptr` field. It builds the closure either by calling
# `jl_new_opaque_closure_jlcall` or, once the closure's method has inferred code (always on
# Julia 1.12), in place. Each set of functions below is made twice: the `_rt` copies are
# differentiated before they ever run, the `_inline` copies after a plain call.

@noinline oc_apply2(g) = g(1) + g(2)
@noinline oc_apply2y(g, y) = g(y) + g(2y)

for suffix in (:_rt, :_inline)
    scalar = Symbol(:oc_scalar, suffix)
    generator = Symbol(:oc_generator, suffix)
    collected = Symbol(:oc_collected, suffix)
    vector = Symbol(:oc_vector, suffix)
    mixed = Symbol(:oc_mixed, suffix)
    typed = Symbol(:oc_typed, suffix)
    nocapture = Symbol(:oc_nocapture, suffix)
    dynamic = Symbol(:oc_dynamic, suffix)
    nested = Symbol(:oc_nested, suffix)
    @eval begin
        $scalar(x) = oc_apply2(Base.Experimental.@opaque i -> x * i)
        $generator(x) = sum(Base.Generator(Base.Experimental.@opaque(i -> x * i), 1:2))
        $collected(a, x) = sum(collect(Base.Generator(Base.Experimental.@opaque(i -> a + 2.0 * x[i]), eachindex(x))))
        $vector(v) = oc_apply2(Base.Experimental.@opaque i -> v[1] * i)
        $mixed(x, v) = oc_apply2(Base.Experimental.@opaque i -> x * v[1] * i)
        $typed(x, y) = oc_apply2y(Base.Experimental.@opaque((i::Float64) -> x * i * i), y)
        $nocapture(y) = oc_apply2y(Base.Experimental.@opaque((i::Float64) -> 2.0 * i), y)
        $dynamic(x) = Base.inferencebarrier(Base.Experimental.@opaque((i::Float64) -> x * i))(2.0)
        function $nested(x)
            inner = Base.Experimental.@opaque (j::Float64) -> x * j
            return oc_apply2(Base.Experimental.@opaque i -> inner(Float64(i)))
        end
    end
end

function test_opaque_closures(scalar, generator, collected, vector, mixed, typed, nocapture, dynamic, nested)
    @test autodiff(Reverse, scalar, Active, Active(3.0)) == ((3.0,),)
    @test autodiff(Forward, scalar, Duplicated(3.0, 1.0))[1] == 3.0
    @test autodiff(set_runtime_activity(Reverse), scalar, Active, Active(3.0)) == ((3.0,),)
    @test collect(autodiff(Forward, scalar, BatchDuplicated(3.0, (1.0, 2.0)))[1]) == [3.0, 6.0]

    @test autodiff(Reverse, generator, Active, Active(3.0)) == ((3.0,),)
    @test autodiff(Forward, generator, Duplicated(3.0, 1.0))[1] == 3.0

    dx = zeros(3)
    @test autodiff(Reverse, collected, Active, Active(0.1), Duplicated([0.1, 0.2, 0.3], dx)) == ((3.0, nothing),)
    @test dx == [2.0, 2.0, 2.0]

    dv = [0.0]
    autodiff(Reverse, vector, Active, Duplicated([3.0], dv))
    @test dv == [3.0]
    @test autodiff(Forward, vector, Duplicated([3.0], [1.0]))[1] == 3.0
    d1, d2 = [0.0], [0.0]
    autodiff(Reverse, vector, Active, BatchDuplicated([3.0], (d1, d2)))
    @test d1 == [3.0] && d2 == [3.0]

    dv = [0.0]
    @test autodiff(Reverse, mixed, Active, Active(2.0), Duplicated([3.0], dv)) == ((9.0, nothing),)
    @test dv == [6.0]

    @test autodiff(Reverse, typed, Active, Active(2.0), Active(1.0)) == ((5.0, 20.0),)
    @test autodiff(Forward, typed, Duplicated(2.0, 1.0), Const(1.0))[1] == 5.0

    @test autodiff(Reverse, nocapture, Active, Active(1.0)) == ((6.0,),)

    @test autodiff(Reverse, dynamic, Active, Active(3.0)) == ((2.0,),)
    @test autodiff(Forward, dynamic, Duplicated(3.0, 1.0))[1] == 2.0

    @test autodiff(Reverse, nested, Active, Active(3.0)) == ((3.0,),)
    @test autodiff(Forward, nested, Duplicated(3.0, 1.0))[1] == 3.0
    return nothing
end

@noinline oc_shadow_apply(g) = g(1) + g(2)

oc_make(x) = Base.Experimental.@opaque((i::Float64) -> x * i)

# Two closures of one type with different methods, each called by dynamic dispatch twice: the
# derivative Enzyme keeps for the method of one must not serve the other.
@noinline oc_dispatch(g, y) = Base.inferencebarrier(g)(y)::Float64
oc_pair(x) = (Base.Experimental.@opaque((i::Float64) -> x * i), Base.Experimental.@opaque((i::Float64) -> x * x * i))
function oc_two_methods(x)
    f, g = oc_pair(x)
    return oc_dispatch(f, 1.0) + oc_dispatch(g, 1.0) + oc_dispatch(f, 2.0) + oc_dispatch(g, 2.0)
end

# A closure called once per element through a run-time rule (snag reverse-opaque-c-5be81750).
oc_mapped(x) = sum(map(Base.Experimental.@opaque((i::Int) -> exp(x[i])), eachindex(x)))
oc_rule_target(x) = x

# What the closure calls is redefined below, with another derivative and return type.
@noinline oc_callee(y) = 2.0 * y
oc_mapped_callee(x) = sum(map(Base.Experimental.@opaque((i::Int) -> oc_callee(x[i])), eachindex(x)))

if Enzyme.Compiler.OPAQUE_CLOSURES_DIFFERENTIATED
    @testset "Opaque closures built by the runtime" begin
        test_opaque_closures(oc_scalar_rt, oc_generator_rt, oc_collected_rt, oc_vector_rt, oc_mixed_rt, oc_typed_rt, oc_nocapture_rt, oc_dynamic_rt, oc_nested_rt)
    end

    @testset "Opaque closures built in place" begin
        @test oc_scalar_inline(3.0) == 9.0
        @test oc_generator_inline(3.0) == 9.0
        @test oc_collected_inline(0.1, [0.1, 0.2, 0.3]) ≈ 1.5
        @test oc_vector_inline([3.0]) == 9.0
        @test oc_mixed_inline(2.0, [3.0]) == 18.0
        @test oc_typed_inline(2.0, 1.0) == 10.0
        @test oc_nocapture_inline(1.0) == 6.0
        @test oc_dynamic_inline(3.0) == 6.0
        @test oc_nested_inline(3.0) == 9.0
        test_opaque_closures(oc_scalar_inline, oc_generator_inline, oc_collected_inline, oc_vector_inline, oc_mixed_inline, oc_typed_inline, oc_nocapture_inline, oc_dynamic_inline, oc_nested_inline)
    end

    @testset "Opaque closure passed in with a shadow" begin
        v = [3.0]
        oc = Base.Experimental.@opaque i -> v[1] * i
        doc = make_zero(oc)
        @test autodiff(Reverse, oc_shadow_apply, Active, Duplicated(oc, doc)) == ((nothing,),)
        @test doc.captures[1] == [3.0]
    end

    @testset "Shadow of a returned opaque closure" begin
        # Inferred as a `UnionAll`: the closure's return type is unbound.
        shadow = autodiff(Forward, oc_make, Duplicated, Duplicated(2.0, 1.0))[1]
        @test shadow isa Core.OpaqueClosure
        @test shadow.captures == (1.0,)
        @test shadow(3.0) == 3.0
        shadow, primal = autodiff(ForwardWithPrimal, oc_make, Duplicated, Duplicated(2.0, 1.0))
        @test shadow.captures == (1.0,)
        @test primal(3.0) == 6.0
    end

    @testset "Two closures of one type with different methods" begin
        f, g = oc_pair(3.0)
        @test typeof(f) === typeof(g) && f.source !== g.source
        # d/dx (x + x^2 + 2x + 2x^2) = 3 + 6x
        for _ in 1:2
            @test autodiff(Reverse, oc_two_methods, Active, Active(3.0)) == ((21.0,),)
            @test autodiff(Forward, oc_two_methods, Duplicated(3.0, 1.0))[1] == 21.0
        end
    end

    @testset "Derivative of a closure's method kept across calls" begin
        x = collect(range(-1.0, 1.0; length = 50))
        dx = zero(x)
        autodiff(Reverse, oc_mapped, Active, Duplicated(x, dx))
        @test dx ≈ exp.(x)
        kept = length(Enzyme.Compiler.OPAQUE_CLOSURE_THUNKS)
        types = length(Enzyme.Compiler.OPAQUE_CLOSURE_RETURN_TYPES)
        @test kept > 0 && types > 0
        fill!(dx, 0.0)
        autodiff(Reverse, oc_mapped, Active, Duplicated(x, dx))
        @test dx ≈ exp.(x)
        @test length(Enzyme.Compiler.OPAQUE_CLOSURE_THUNKS) == kept
        @test length(Enzyme.Compiler.OPAQUE_CLOSURE_RETURN_TYPES) == types
        # Defining a rule drops what was kept: the derivative is compiled again.
        @eval Enzyme.EnzymeRules.inactive(::typeof(oc_rule_target), ::Any) = nothing
        @test !any(values(Enzyme.Compiler.OPAQUE_CLOSURE_THUNKS)) do cached
            Enzyme.Compiler.opaque_closure_result_valid(cached, cached.world)
        end
        fill!(dx, 0.0)
        autodiff(Reverse, oc_mapped, Active, Duplicated(x, dx))
        @test dx ≈ exp.(x)
    end

    @testset "Redefining what a closure's method calls" begin
        x = [1.0, 2.0]
        dx = zero(x)
        for _ in 1:2
            fill!(dx, 0.0)
            autodiff(Reverse, oc_mapped_callee, Active, Duplicated(x, dx))
            @test dx == [2.0, 2.0]
            @test autodiff(Forward, oc_mapped_callee, Duplicated(x, [1.0, 0.0]))[1] === 2.0
        end
        @eval @noinline oc_callee(y) = 3.0f0 * Float32(y)
        for _ in 1:2
            fill!(dx, 0.0)
            Base.invokelatest(autodiff, Reverse, oc_mapped_callee, Active, Duplicated(x, dx))
            @test dx == [3.0, 3.0]
            @test Base.invokelatest(autodiff, Forward, oc_mapped_callee, Duplicated(x, [1.0, 0.0]))[1] === 3.0f0
        end
    end
else
    oc_call(x, f) = f(x)
    oc_call_weighted(x, w, f) = f(x, w)
    const oc_square = Base.Experimental.@opaque (x::Float64) -> x * x
    oc_call_global(x) = oc_square(x)
    oc_carry(x, f) = x * x
    oc_maybe_call(x, use_f, f) = use_f ? f(x) : x * x
    function oc_call_local(x)
        f = Base.Experimental.@opaque (y::Float64) -> y * y
        return f(x)
    end

    # A call through the closure's specptr could crash Julia in either mode.
    # Check the reason too: calls with untyped arguments already threw unrelated errors.
    function test_unsupported_opaque_call(oc, f, args...)
        for mode in (Reverse, Forward)
            err = try
                if mode === Reverse
                    autodiff(Reverse, Const(f), Active, Active(2.0), args...)
                else
                    autodiff(Forward, Const(f), Duplicated(2.0, 1.0), args...)
                end
                nothing
            catch e
                e isa Enzyme.Compiler.EnzymeNoDerivativeError || rethrow()
                e
            end
            @test err isa Enzyme.Compiler.EnzymeNoDerivativeError
            if err !== nothing
                msg = sprint(showerror, err)
                @test occursin(string(typeof(oc)), msg)
                @test occursin("Julia 1.10 only", msg)
                @test occursin("ordinary function or closure", msg)
            end
        end
        return nothing
    end

    @testset "Unsupported indirect calls to opaque closures" begin
        w = [3.0]
        captured = Base.Experimental.@opaque (x::Float64) -> x * w[1]
        weighted = Base.Experimental.@opaque (x::Float64, w::Vector{Float64}) -> x * w[1]
        untyped = Base.Experimental.@opaque (x, w) -> x * w[1]
        test_unsupported_opaque_call(oc_square, oc_call, Const(oc_square))
        test_unsupported_opaque_call(captured, oc_call, Const(captured))
        test_unsupported_opaque_call(weighted, oc_call_weighted, Const(w), Const(weighted))
        test_unsupported_opaque_call(weighted, oc_call_weighted, Duplicated(w, zero(w)), Const(weighted))
        test_unsupported_opaque_call(untyped, oc_call_weighted, Const(w), Const(untyped))
        test_unsupported_opaque_call(oc_square, oc_call_global)
        test_unsupported_opaque_call(oc_square, oc_maybe_call, Const(true), Const(oc_square))

        # Passing a closure, skipping its call, or inlining its body must still work.
        @test autodiff(Reverse, oc_carry, Active, Active(2.0), Const(oc_square)) == ((4.0, nothing),)
        @test autodiff(Forward, oc_carry, Duplicated(2.0, 1.0), Const(oc_square)) == (4.0,)
        @test autodiff(Reverse, oc_maybe_call, Active, Active(2.0), Const(false), Const(oc_square)) == ((4.0, nothing, nothing),)
        @test autodiff(Forward, oc_maybe_call, Duplicated(2.0, 1.0), Const(false), Const(oc_square)) == (4.0,)
        @test autodiff(Reverse, oc_call_local, Active, Active(2.0)) == ((4.0,),)
        @test autodiff(Forward, oc_call_local, Duplicated(2.0, 1.0)) == (4.0,)
    end

    # Julia 1.11+: Enzyme does not differentiate opaque closures there (see
    # `Enzyme.Compiler.OPAQUE_CLOSURES_DIFFERENTIATED`). Whatever it does instead, it must
    # not return a wrong derivative: each case gives the right one or throws.
    function correct_or_refused(f, expected)
        result = try
            f()
        catch
            return true
        end
        return result == expected
    end

    @testset "Opaque closures: a right derivative or an error, $suffix" for suffix in (:_rt, :_inline)
        fn(name) = getfield(@__MODULE__, Symbol(name, suffix))
        if suffix === :_inline
            fn(:oc_scalar)(3.0)
            fn(:oc_generator)(3.0)
            fn(:oc_collected)(0.1, [0.1, 0.2, 0.3])
            fn(:oc_vector)([3.0])
            fn(:oc_dynamic)(3.0)
            fn(:oc_nested)(3.0)
        end
        @test correct_or_refused(() -> autodiff(Reverse, fn(:oc_scalar), Active, Active(3.0)), ((3.0,),))
        @test correct_or_refused(() -> autodiff(Forward, fn(:oc_scalar), Duplicated(3.0, 1.0))[1], 3.0)
        @test correct_or_refused(() -> autodiff(set_runtime_activity(Reverse), fn(:oc_scalar), Active, Active(3.0)), ((3.0,),))
        @test correct_or_refused(() -> autodiff(Reverse, fn(:oc_generator), Active, Active(3.0)), ((3.0,),))
        @test correct_or_refused(((3.0, nothing), [2.0, 2.0, 2.0])) do
            dx = zeros(3)
            (autodiff(Reverse, fn(:oc_collected), Active, Active(0.1), Duplicated([0.1, 0.2, 0.3], dx)), dx)
        end
        @test correct_or_refused([3.0]) do
            dv = [0.0]
            autodiff(Reverse, fn(:oc_vector), Active, Duplicated([3.0], dv))
            dv
        end
        # On Julia 1.12, Reverse of `oc_dynamic_inline` aborts the process in libEnzyme
        # (`CreateAugmentedPrimal`: a tape value without a mapped instruction), as it did
        # before Enzyme handled opaque closures at all; it is left out here.
        if suffix === :_rt
            @test correct_or_refused(() -> autodiff(Reverse, fn(:oc_dynamic), Active, Active(3.0)), ((2.0,),))
        end
        @test correct_or_refused(() -> autodiff(Reverse, fn(:oc_nested), Active, Active(3.0)), ((3.0,),))
    end

    @testset "Opaque closures passed in or returned: a right derivative or an error" begin
        @test correct_or_refused([3.0]) do
            v = [3.0]
            oc = Base.Experimental.@opaque i -> v[1] * i
            doc = make_zero(oc)
            autodiff(Reverse, oc_shadow_apply, Active, Duplicated(oc, doc))
            doc.captures[1]
        end
        @test correct_or_refused(() -> autodiff(Forward, oc_make, Duplicated, Duplicated(2.0, 1.0))[1].captures, (1.0,))
    end
end
