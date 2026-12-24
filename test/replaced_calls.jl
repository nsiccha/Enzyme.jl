using Enzyme, Test

# Enzyme infers some calls, such as `Base.materialize` and `vcat`, as calls of functions of
# its own. The statement must then name that function too: where the inliner leaves a call,
# the `:invoke` passes the callee, and where it splits a union, the split tests its type.
# Julia 1.13 refuses an `:invoke` whose callee has another type than its target expects
# ("Argument type mismatch in Expr(:invoke)"). Earlier versions run it without a complaint.

const FIXED = [0.3, -0.5, 1.2]

noinline_materialize(u) = sum(Base.@noinline Base.materialize(Base.broadcasted(*, u, FIXED)))
function noinline_copyto(u)
    # Enzyme replaces the method for this style, which Base's other `copyto!` methods call.
    bc = convert(Base.Broadcast.Broadcasted{Nothing}, Base.broadcasted(*, u, FIXED))
    return sum(abs2, Base.@noinline copyto!(similar(u), bc))
end
noinline_vcat(u) = sum(abs2, Base.@noinline vcat(u, u))
noinline_splat(u) = sum(abs2, Base.@noinline vcat((u, u)...))
noinline_scalars(u) = sum(abs2, Base.@noinline vcat(u[1], u[2], u[3]))
# An active array beside a constant one, which Base's own bodies join in one variable.
noinline_vcat_const(u) = sum(abs2, Base.@noinline vcat(u, FIXED))
noinline_hcat_const(u) = sum(abs2, Base.@noinline hcat(u, FIXED))
noinline_stack_const(u) = sum(abs2, Base.@noinline stack((u, FIXED)))
noinline_mapreduce(u) = Base.@noinline Base._mapreduce(abs2, +, IndexLinear(), u)

# No `@noinline`: Julia's cost model leaves the call of this replacement.
fold_step(acc, x) = x isa Bool ? acc : sin(acc) * exp(x) + cos(x) * log1p(acc^2) + tanh(acc * x)
long_fold(u) = foldl(fold_step, ntuple(i -> i == 2 ? true : u[1] / i, Val(40)); init = u[2])

# No `@noinline` either: the inliner splits the union of the two array types. It once compared
# the type of the original callee with that of the replacement, which never matches. Julia 1.13
# then ran the branch of the other array type and crashed, and Julia 1.10 raised "fatal error
# in type inference".
split_mapreduce(u, vector) = Base._mapreduce(abs2, +, IndexLinear(), vector ? u : reshape(u, 2, 2))

const NOINLINE_CALLS = (
    noinline_materialize, noinline_copyto, noinline_vcat, noinline_splat, noinline_scalars,
    noinline_vcat_const, noinline_hcat_const, noinline_stack_const, noinline_mapreduce,
)

function central_difference(f, u, args...)
    step = 1.0e-6
    return map(eachindex(u)) do i
        up, down = copy(u), copy(u)
        up[i] += step
        down[i] -= step
        (f(up, args...) - f(down, args...)) / 2step
    end
end

function reverse_gradient(f, u, args...)
    du = zero(u)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(u), du), map(Const, args)...)
    return du
end

forward_gradient(f, u, args...) = map(eachindex(u)) do i
    du = zero(u)
    du[i] = 1
    only(autodiff(Forward, Const(f), Duplicated(copy(u), du), map(Const, args)...))
end

function replaced_calls_interp()
    cache = @static if VERSION >= v"1.11.0-DEV.1552"
        gensym(:replaced_calls)
    else
        Enzyme.Compiler.GPUCompiler.CodeCache()
    end
    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(
        cache, nothing, Base.get_world_counter(), false, false, false,
    )
end

operand_type(src, x::Core.SSAValue) = Core.Compiler.widenconst(src.ssavaluetypes[x.id])
operand_type(src, x::GlobalRef) = Core.Typeof(getglobal(x.mod, x.name))
operand_type(src, x::QuoteNode) = Core.Typeof(x.value)
operand_type(src, x) = Core.Typeof(x)

# The callee's type in each `:invoke` of `f`, with the type its target expects.
function invoke_callees(f, types)
    src = first(only(Base.code_typed(f, types; interp = replaced_calls_interp())))
    pairs = Tuple{Any, Any}[]
    for stmt in src.code
        Meta.isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        Meta.isexpr(stmt, :invoke) || continue
        target = stmt.args[1]
        mi = (target isa Core.MethodInstance ? target : target.def)::Core.MethodInstance
        push!(pairs, (operand_type(src, stmt.args[2]), fieldtype(mi.specTypes, 1)))
    end
    return pairs
end

own_function(F) = parentmodule(F) === Enzyme.Compiler.Interpreter

@testset "A call that is not inlined names the function Enzyme inferred" begin
    for f in NOINLINE_CALLS
        @testset "$f" begin
            pairs = invoke_callees(f, (Vector{Float64},))
            @test any(own_function(target) for (_, target) in pairs)
            @test all(callee <: target for (callee, target) in pairs)
        end
    end
    @test all(callee <: target for (callee, target) in invoke_callees(long_fold, (Vector{Float64},)))
end

@testset "Derivatives through a replaced call that is not inlined" begin
    u = [1.0, 2.0, 3.0]
    for f in (NOINLINE_CALLS..., long_fold)
        @testset "$f" begin
            expected = central_difference(f, u)
            @test reverse_gradient(f, u) ≈ expected rtol = 1.0e-6
            @test forward_gradient(f, u) ≈ expected rtol = 1.0e-6
        end
    end
end

@testset "A union split of a replaced call takes the right branch" begin
    u = [1.0, 2.0, 3.0, 4.0]
    for vector in (true, false)
        primal = autodiff(ReverseWithPrimal, split_mapreduce, Active, Duplicated(u, zero(u)), Const(vector))[2]
        @test primal == 30.0
        @test reverse_gradient(split_mapreduce, u, vector) == 2 .* u
        @test forward_gradient(split_mapreduce, u, vector) == 2 .* u
    end
end
