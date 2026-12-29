using Enzyme, Test

module LibraryWorld
    const lib = Base.libm_name
end

cos_in_world(x) = ccall((:cos, LibraryWorld.lib), Float64, (Float64,), x)
cos_tangent(x) = only(autodiff(Forward, cos_in_world, Duplicated(x, 1.0)))
cos_gradient(x) = autodiff(Reverse, cos_in_world, Active, Active(x))[1][1]

@testset "A ccall library defined after Enzyme loaded" begin
    # Compile inside the stderr capture. On Julia 1.12, --depwarn=error alone
    # can miss the warning because isdefined then rejects the early read.
    world = Base.get_world_counter()
    for derivative in (cos_tangent, cos_gradient)
        result = @test_nowarn Base.invoke_in_world(world, derivative, 0.3)
        @test result ≈ -sin(0.3)
    end
end

@static if isdefined(Base, :lookup_binding_partition)
    @testset "A ccall binding in the requested world" begin
        fixture = Module(:LibraryBindings)
        lib = GlobalRef(fixture, :lib)
        variable = GlobalRef(fixture, :variable)
        lookup = Enzyme.Compiler.ccall_global_value
        before = Enzyme.EnzymeContext(Base.get_world_counter())
        Core.eval(fixture, :(const lib = "first"))
        Core.eval(fixture, :(variable = "mutable"))
        first = Enzyme.EnzymeContext(Base.get_world_counter())
        @test lookup(before, lib, true) === nothing
        @test isempty(before.edges)
        @test lookup(first, variable, false) === nothing
        @test isempty(first.edges)
        @test something(lookup(first, lib, false)) == "first"
        validity = Enzyme.Compiler.track_validity(first.edges)
        @test validity.max_world == typemax(UInt)

        Core.eval(fixture, :(const lib = "second"))
        second = Enzyme.EnzymeContext(Base.get_world_counter())
        @test validity.max_world < second.world
        @test something(lookup(first, lib, false)) == "first"
        @test something(lookup(second, lib, false)) == "second"
        @test something(lookup(second, variable, true)) == "mutable"
    end
end
