using Enzyme, Test, Libdl

deferred_reverse(f, x) = autodiff_deferred(Reverse, Const(f), Active, Active(x))[1][1]
typed_reverse(f, x) = autodiff_deferred(Reverse, Const(f), Active{Float64}, Active(x))[1][1]
deferred_forward(f, x) = only(autodiff_deferred(Forward, Const(f), Duplicated, Duplicated(x, 1.0)))
ordinary_reverse(f, x) = autodiff(Reverse, Const(f), Active, Active(x))[1][1]
ordinary_forward(f, x) = only(autodiff(Forward, Const(f), Duplicated, Duplicated(x, 1.0)))

# Keep the callers separate. In particular, inferring the ordinary derivative first
# can put the primal into Enzyme's cache before the deferred job is generated.
function check_slopes(f, x, first, second, a, b)
    for slope in (deferred_reverse, deferred_forward, typed_reverse, ordinary_reverse, ordinary_forward)
        @test Base.invoke_in_world(first, slope, f, x) == a
        @test Base.invoke_in_world(second, slope, f, x) == b
        @test Base.invoke_in_world(first, slope, f, x) == a
    end
    return nothing
end

square_old(x) = x * x
square_new(x) = x * x
square_typed(x) = x * x
outer_old(x) = square_old(x)
outer_new(x) = square_new(x)
outer_typed(x) = square_typed(x)

@testset "Deferred first call after a callee changed" begin
    old = Base.get_world_counter()
    @eval square_old(x::Float64) = x * x * x
    @eval square_new(x::Float64) = x * x * x
    @eval square_typed(x::Float64) = x * x * x
    new = Base.get_world_counter()
    check_slopes(outer_old, 3.0, old, new, 6.0, 27.0)
    check_slopes(outer_new, 3.0, new, old, 27.0, 6.0)
    # A concrete annotation bypasses even the caller's return inference.
    @test Base.invoke_in_world(old, typed_reverse, outer_typed, 3.0) == 6.0
    @test Base.invoke_in_world(new, typed_reverse, outer_typed, 3.0) == 27.0
    @test Base.invoke_in_world(old, typed_reverse, outer_typed, 3.0) == 6.0
end

warm_inner(x) = x * x
warm_outer(x) = warm_inner(x)

@testset "Deferred jobs follow later changes and survive unrelated ones" begin
    old = Base.get_world_counter()
    @test Base.invoke_in_world(old, deferred_reverse, warm_outer, 3.0) == 6.0
    @test Base.invoke_in_world(old, deferred_forward, warm_outer, 3.0) == 6.0
    n = length(Enzyme.Compiler.deferred_codegen_jobs)
    @eval warm_inner(x::String) = x
    unrelated = Base.get_world_counter()
    @test Base.invoke_in_world(unrelated, deferred_reverse, warm_outer, 3.0) == 6.0
    @test Base.invoke_in_world(unrelated, deferred_forward, warm_outer, 3.0) == 6.0
    @test length(Enzyme.Compiler.deferred_codegen_jobs) == n
    @eval warm_inner(x::Float64) = x * x * x
    check_slopes(warm_outer, 3.0, Base.get_world_counter(), old, 27.0, 6.0)
end

# Julia 1.12 introduced world ages for global bindings. Both libraries export
# the same symbol, so the slope identifies the binding the derivative used.
module DeferredProviders end
@static if VERSION >= v"1.12-"
    weight_old(x) = x * ccall((:multiplier, DeferredProviders.lib), Cint, ())
    weight_new(x) = x * ccall((:multiplier, DeferredProviders.lib), Cint, ())

    @testset "Deferred first call after a ccall library changed" begin
        cc = Sys.which("cc")
        if Sys.isunix() && cc !== nothing
            mktempdir() do dir
                source = joinpath(dir, "multiplier.c")
                write(source, "int multiplier(void) { return FACTOR; }\n")
                first = joinpath(dir, "first." * Libdl.dlext)
                second = joinpath(dir, "second." * Libdl.dlext)
                run(`$cc -shared -fPIC -DFACTOR=2 -o $first $source`)
                run(`$cc -shared -fPIC -DFACTOR=3 -o $second $source`)
                @eval DeferredProviders const lib = $first
                old = Base.get_world_counter()
                @eval DeferredProviders const lib = $second
                new = Base.get_world_counter()
                check_slopes(weight_old, 0.3, old, new, 2.0, 3.0)
                check_slopes(weight_new, 0.3, new, old, 3.0, 2.0)
                @test Base.invoke_in_world(old, weight_old, 1.0) == 2.0
                @test Base.invoke_in_world(new, weight_old, 1.0) == 3.0
            end
        else
            @test_skip false
        end
    end
end
