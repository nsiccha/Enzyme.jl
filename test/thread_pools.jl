using Enzyme
using Test

# Julia 1.12 and later, started without thread flags, have one thread in the default pool and
# one in the interactive pool. The main task runs on the second and a spawned task on the
# first, so they run at the same time although `Threads.nthreads()`, which counts the default
# pool, is 1. Reverse took that for a single thread and accumulated plainly.
#
# A lost update depends on timing and shows in a few percent of the gradients, so most checks
# here read which additions a derivative holds. Each session is a child process: the process
# that runs the tests has thread flags or `JULIA_NUM_THREADS`.
const THREAD_POOLS_CHECK = raw"""
using Enzyme

function sumsq(x)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
# Adds to the shadow of `x` itself while the reverse pass of its task does.
function beside_task(x)
    task = Threads.@spawn sumsq(x)
    return sumsq(x) + fetch(task)::Float64
end
function mapped_body(i, out, x)
    @inbounds out[i] = sumsq(x)
    return nothing
end
# The reverse pass of the loop runs beside that of the task.
function beside_pmap(x)
    out = zeros(2)
    task = Threads.@spawn sumsq(x)
    Enzyme.pmap(mapped_body, 2, out, x)
    return sum(out) + fetch(task)::Float64
end

function atomics(f, setting)
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(
            io, f, Active, Tuple{Duplicated{Vector{Float64}}}; dump_module = true, AtomicAdd = setting,
        )
    end
    return count("atomicrmw", ir)
end

# The settings with which the rules of `Enzyme.pmap` asked for the derivative of its body.
function pmap_settings()
    settings = Set{Any}()
    for m in methods(Enzyme.pmap_augmented), mi in Base.specializations(m)
        mi isa Core.MethodInstance || continue
        mode = Base.unwrap_unionall(mi.specTypes).parameters[2]
        push!(settings, Enzyme.atomic_add(mode))
    end
    return settings
end

x = collect(1.0:64.0)
gradient_with(mode, f) = (dx = zero(x); autodiff(mode, Const(f), Active, Duplicated(x, dx)); dx)
always = set_atomic_add(Reverse, true)
exact = all(1:50) do _
    gradient_with(Reverse, beside_task) == 4 .* x && gradient_with(always, beside_task) == 4 .* x &&
        gradient_with(Reverse, beside_pmap) == 6 .* x
end
print(
    join(
        (
            Threads.nthreads(:default), Threads.nthreads(:interactive),
            fetch(Threads.@spawn Threads.threadid()) != Threads.threadid(),
            atomics(sumsq, nothing), atomics(sumsq, true), atomics(sumsq, false),
            atomics(beside_task, nothing) == atomics(beside_task, true),
            pmap_settings() == Set{Any}([true]), exact,
        ), " ",
    ),
)
"""

function thread_pools_session(flags)
    cmd = `$(Base.julia_cmd()) $flags --project=$(Base.active_project()) --startup-file=no -e $THREAD_POOLS_CHECK`
    # The package of the test runner sets `JULIA_NUM_THREADS` for its workers.
    cmd = addenv(cmd, "JULIA_NUM_THREADS" => nothing)
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
    fields = split(String(take!(out)))
    @test length(fields) == 9
    length(fields) == 9 || return nothing
    number(i) = parse(Int, fields[i])
    flag(i) = parse(Bool, fields[i])
    return (
        default = number(1), interactive = number(2), tasks_beside = flag(3), serial = number(4),
        serial_true = number(5), serial_false = number(6), caller_atomic = flag(7),
        pmap_atomic = flag(8), exact = flag(9),
    )
end

@testset "Atomic accumulation and Julia's thread pools" begin
    sessions = [
        # As a user starts Julia. Before Julia 1.12 that is one thread.
        (``, VERSION >= v"1.12-" ? (1, 1) : (1, 0)),
        (`--threads=1,1`, (1, 1)),
        (`--threads=1`, (1, 0)),
    ]
    @testset "flags $flags" for (flags, pools) in sessions
        r = thread_pools_session(flags)
        r === nothing && continue
        @test (r.default, r.interactive) == pools
        several = sum(pools) > 1
        @test r.tasks_beside == several
        # A function without tasks of its own too: another `autodiff` may share its shadow. The
        # derivative of a task is compiled with the same setting.
        @test (r.serial > 0) == several
        @test r.caller_atomic == several
        @test r.pmap_atomic == several
        @test r.serial_true > 0
        @test r.serial_false == 0
        @test r.exact
    end
end
