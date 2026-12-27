using Enzyme, Test
using Enzyme.EnzymeRules

# Give a constant function a derivative of two. Both functions can use the
# constant calling convention in Julia, even with @noinline.
@noinline crr_one(x) = one(x)
@noinline crr_plain(x) = one(x)
crr_loss(x) = crr_one(x[1]) * x[2]
crr_control(x) = crr_plain(x[1]) * x[2]

crr_twice(d::Active) = 2 * d.val
crr_twice(d::Real) = 2 * d
crr_twice(d::Tuple) = map(crr_twice, d)

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(crr_one)}, ::Type, x::Active)
    primal = EnzymeRules.needs_primal(config) ? crr_one(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
EnzymeRules.reverse(::RevConfig, ::Const{typeof(crr_one)}, dret, ::Nothing, ::Active) = (crr_twice(dret),)

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(crr_one)}, ::Type, x::Annotation)
    primal = EnzymeRules.needs_primal(config) ? crr_one(x.val) : nothing
    EnzymeRules.needs_shadow(config) || return primal
    shadow = crr_twice(x.dval)
    EnzymeRules.needs_primal(config) || return shadow
    return EnzymeRules.width(config) == 1 ? Duplicated(primal, shadow) : BatchDuplicated(primal, shadow)
end

crr_call(f, x) = f(x)
function crr_retains_call(f, forward, reverse)
    cache = @static if VERSION >= v"1.11.0-DEV.1552"
        gensym(:constant_result_rules)
    else
        Enzyme.Compiler.GPUCompiler.CodeCache()
    end
    interp = Enzyme.Compiler.Interpreter.EnzymeInterpreter(
        cache, nothing, Base.get_world_counter(), forward, reverse, true,
    )
    src = first(only(Base.code_typed(crr_call, (typeof(f), Float64); interp)))
    for stmt in src.code
        Meta.isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        Meta.isexpr(stmt, :invoke) || continue
        target = stmt.args[1]
        mi = (target isa Core.MethodInstance ? target : target.def)::Core.MethodInstance
        fieldtype(mi.specTypes, 1) === typeof(f) && return true
    end
    return false
end

@testset "Constant results with a derivative rule" begin
    for (forward, reverse) in ((true, false), (false, true), (false, false))
        @test crr_retains_call(crr_one, forward, reverse) == (forward || reverse)
        @test !crr_retains_call(crr_plain, forward, reverse)
    end

    for T in (Float32, Float64), (f, expected) in ((crr_loss, T[3, 1]), (crr_control, T[0, 1]))
        x = T[0.5, 1.5]
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx))
        @test dx == expected
        batch = (zero(x), zero(x))
        autodiff(Reverse, f, Active, BatchDuplicated(x, batch))
        @test batch == (expected, expected)
        seeds = (T[1, 0], T[0, 1])
        for i in eachindex(seeds)
            @test only(autodiff(Forward, f, Duplicated(x, seeds[i]))) == expected[i]
        end
        @test collect(only(autodiff(Forward, f, BatchDuplicated(x, seeds)))) == expected
    end
end
