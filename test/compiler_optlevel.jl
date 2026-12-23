using Enzyme, Test

# Julia compiles `Enzyme.Compiler` at optimization level 1 while it compiles a derivative, and at
# the level of the process otherwise, so that what a derivative calls each time it runs is
# optimized (see `Enzyme.Compiler.lower_compiler_optlevel!`).

const OptC = Enzyme.Compiler
module_optlevel(m::Module) = Int(ccall(:jl_get_module_optlevel, Cint, (Any,), m))

# Enzyme asks this rule while it compiles a derivative, which is where it records the level.
const LEVELS_SEEN = Int[]
struct RecordsLevel
    x::Float64
end
function Enzyme.EnzymeRules.inactive_type(::Type{RecordsLevel})
    push!(LEVELS_SEEN, module_optlevel(OptC))
    return true
end
@noinline scaled(r::RecordsLevel, x) = r.x * sin(x)
records_level(x) = scaled(RecordsLevel(2.0), x)

@testset "level while a derivative is compiled" begin
    @test module_optlevel(OptC) == -1
    empty!(LEVELS_SEEN)
    @test autodiff(Reverse, records_level, Active(0.5))[1][1] ≈ 2cos(0.5)
    @test 1 in LEVELS_SEEN
    @test module_optlevel(OptC) == -1
    @test OptC.OPTLEVEL_COMPILES[] == 0
end

@testset "a compile that ends inside another" begin
    OptC.lower_compiler_optlevel!()
    OptC.lower_compiler_optlevel!()
    OptC.restore_compiler_optlevel!()
    @test module_optlevel(OptC) == 1
    OptC.restore_compiler_optlevel!()
    @test module_optlevel(OptC) == -1
end

@testset "a compile that throws" begin
    # A job of no derivative: `_thunk` throws before it reaches libEnzyme.
    @test_throws Exception OptC._thunk(nothing)
    @test module_optlevel(OptC) == -1
end

@testset "the check before each call has its own level" begin
    @test module_optlevel(OptC.DisjointCheck) == 3
    for f in (OptC.disjoint_derivative_applies, OptC.try_disjoint_derivative, OptC.walk!, OptC.walk_value!)
        @test all(m -> m.module === OptC.DisjointCheck, methods(f))
    end
end
