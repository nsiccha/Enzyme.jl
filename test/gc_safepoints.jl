using Enzyme, Test

const LLVM = Enzyme.Compiler.LLVM

@noinline function tanh_work(x, k)
    w = Vector{Float64}(undef, k)
    s = 0.0
    for i in 1:k
        z = tanh(x[i])
        s += z * sqrt(1 + s^2)
        w[i] = s
    end
    return w[k] * s
end

function tanh_work_sum(x)
    s = 0.0
    for k in 1:length(x)
        s += tanh_work(x, k)
    end
    return s
end

function calls_julia_safepoint(f)
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        if callee isa LLVM.Function && callee.name == "julia.safepoint"
            return true
        end
    end
    return false
end

function functions_with_safepoint(mod)
    fs = LLVM.Function[]
    for f in mod.functions
        isempty(f.blocks) && continue
        calls_julia_safepoint(f) && push!(fs, f)
    end
    return fs
end

@testset "Calls of functions with a GC safepoint stay GC safepoints" begin
    # Enzyme marks math functions such as `tanh` readnone, but their Julia bodies
    # hold a GC safepoint. GC lowering must not take calls to them as calls that
    # cannot collect, or a value live across the call (here the shadow of `w`) is
    # left unrooted and freed by a collection that another thread starts.
    Enzyme.Compiler.JuliaContext() do ctx
        _, mod = Enzyme.Compiler.reflect(tanh_work_sum, Active, Tuple{Duplicated{Vector{Float64}}}; second_stage = false)
        marked_pure = 0
        for f in functions_with_safepoint(mod)
            if haskey(f.function_attributes, "enzyme_math") &&
                    Enzyme.Compiler.excludes_safepoint(collect(f.function_attributes))
                marked_pure += 1
            end
        end
        @test marked_pure > 0

        # Everything up to, but not including, GC lowering.
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm(), false)
        with_safepoint = functions_with_safepoint(mod)
        @test !isempty(with_safepoint)
        for f in with_safepoint
            @test !Enzyme.Compiler.excludes_safepoint(collect(f.function_attributes))
            for call in Enzyme.Compiler.calls_of(f)
                @test !Enzyme.Compiler.excludes_safepoint(Enzyme.Compiler.callsite_function_attributes(call))
            end
        end
    end
    x = [0.1 * sin(i) for i in 1:6]
    dx = zero(x)
    autodiff(Reverse, tanh_work_sum, Active, Duplicated(x, dx))
    h = 1.0e-6
    for i in eachindex(x)
        xp = copy(x)
        xp[i] += h
        xm = copy(x)
        xm[i] -= h
        @test dx[i] ≈ (tanh_work_sum(xp) - tanh_work_sum(xm)) / 2h rtol = 1.0e-6 atol = 1.0e-8
    end
end

# A field read whose name is known only at run time calls `jl_f_getfield`, which
# boxes a `Float64` field and so can start a collection. Enzyme marks the runtime
# function read-only, so GC lowering took its calls as points where nothing is
# collected and left unrooted the `Ref` shadow that the derivative of the previous
# field read had just returned. A collection then freed it, and the dispatch of the
# next dynamic call read freed memory (WarmupHMC's chain objective, Julia 1.10).
struct FieldReader
    name::Symbol
end

@noinline field_frame(x) = (offset = x[1], coefficient = x[2], log_scale = x)

read_field(r::FieldReader, nt) = getfield(nt, r.name)

@noinline combine_fields(v, x) = v[1] * x[3] + v[2] * v[3][2] + v[1] * v[2]

function dynamic_field_objective(r1, r2, r3, x)
    nt = field_frame(x)
    v = (read_field(r1, nt), read_field(r2, nt), read_field(r3, nt))
    return combine_fields(v, x)::Float64
end

function allocating_runtime_calls(mod)
    calls = LLVM.CallBase[]
    funcs = LLVM.functions(mod)
    for name in Enzyme.Compiler.ALLOCATING_READONLY_RUNTIME
        haskey(funcs, name) || continue
        f = funcs[name]
        append!(calls, Enzyme.Compiler.calls_of(f))
        append!(calls, Enzyme.Compiler.jlcall_sites_of(f))
    end
    return calls
end

# What GC lowering reads to decide that `call` cannot reach a safepoint: the
# attributes of the call and those of the function it calls (`julia.call` itself
# for a call through Julia's generic calling convention).
function marked_without_safepoint(call)
    Enzyme.Compiler.excludes_safepoint(Enzyme.Compiler.callsite_function_attributes(call)) &&
        return true
    callee = call.called_operand
    return callee isa LLVM.Function &&
        Enzyme.Compiler.excludes_safepoint(collect(callee.function_attributes))
end

@testset "Calls of runtime functions that allocate stay GC safepoints" begin
    Enzyme.Compiler.JuliaContext() do ctx
        _, mod = Enzyme.Compiler.reflect(
            dynamic_field_objective, Active,
            Tuple{Const{FieldReader}, Const{FieldReader}, Const{FieldReader}, Duplicated{Vector{Float64}}};
            second_stage = false
        )
        @test any(marked_without_safepoint, allocating_runtime_calls(mod))

        # Everything up to, but not including, GC lowering.
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm(), false)
        calls = allocating_runtime_calls(mod)
        @test !isempty(calls)
        for call in calls
            @test !marked_without_safepoint(call)
        end
    end
    r1, r2, r3 = FieldReader(:coefficient), FieldReader(:offset), FieldReader(:log_scale)
    x = [0.3, -0.7, 1.1, 0.4]
    dx = zero(x)
    autodiff(Reverse, dynamic_field_objective, Active, Const(r1), Const(r2), Const(r3), Duplicated(x, dx))
    @test dx ≈ [2x[2], x[3] + 2x[1], x[2], 0.0]
end

# The tape of a call's derivative is a Julia object whose pointer fields are filled
# with `nothing` before the shadows allocated next are stored into them. Dead store
# elimination used to drop a `nothing` store that such a shadow later overwrote, so
# a collection triggered by allocating the shadow scanned an uninitialized field.
# Runtime activity through Base's `copyto!` from a view (`unalias`) crashed this way
# on Julia 1.12 and 1.13 within a few hundred thousand calls.
function tape_view_copy(x, s, idx)
    w = convert(Vector{Float64}, view(x, idx))
    t = 0.0
    @inbounds for i in eachindex(w)
        t += w[i] * log(s)
    end
    return t
end

function repeat_call(g, reps)
    acc = 0.0
    for _ in 1:reps
        acc += g()
    end
    return acc
end

@testset "Tape pointer fields are initialized before the next allocation" begin
    reps = 150_000
    for (n, m) in ((7, 4), (1000, 500), (1000, 4))
        x = collect(range(0.1, 2.0; length = n))
        idx = collect(1:(n ÷ m):n)[1:m]
        g = () -> autodiff(
            set_runtime_activity(Reverse), tape_view_copy, Active, Const(x), Active(2.5), Const(idx)
        )[1][2]
        @test repeat_call(g, reps) / reps ≈ sum(x[idx]) / 2.5
    end
end
