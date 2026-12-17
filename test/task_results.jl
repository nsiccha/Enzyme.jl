using Enzyme
using Test

# Derivatives of functions that use the result of a task (`fetch`), next to functions that
# only use what a task writes.

# The gradient by the modes that reach the task rules in different ways.
function tr_reverse(f, x; mode = Reverse)
    dx = zero(x)
    autodiff(mode, Const(f), Active, Duplicated(copy(x), dx))
    return dx
end

function tr_forward(f, x; mode = Forward)
    dx = zero(x)
    for i in eachindex(x)
        seed = zero(x)
        seed[i] = 1
        dx[i] = only(autodiff(mode, Const(f), Duplicated(copy(x), seed)))
    end
    return dx
end

function tr_returned(x)
    t = Threads.@spawn x[1]^2
    return x[2]^2 + fetch(t)::Float64
end

function tr_written(x)
    y = [0.0]
    t = Threads.@spawn (y[1] = x[1]^2; nothing)
    wait(t)
    return x[2]^2 + y[1]
end

# The type of the result is not asserted, so its use is a dynamic call.
function tr_untyped(x)
    t = Threads.@spawn x[1]^2
    return (x[2]^2 + fetch(t))::Float64
end

function tr_captured_scalar(x)
    a = x[1]
    t = Threads.@spawn a^2
    return x[2]^2 + fetch(t)::Float64
end

# Numbers the task holds by value, beside an array
function tr_captured_struct(x)
    captured = (x[1], x, x[2])
    t = Threads.@spawn captured[1]^2 + captured[2][2] * captured[3]
    return fetch(t)::Float64
end

function tr_array(x)
    t = Threads.@spawn x .^ 2
    y = fetch(t)::Vector{Float64}
    return y[1] + 3 * y[2]
end

function tr_tuple(x)
    t = Threads.@spawn (x[1]^2, x[2])
    r = fetch(t)::Tuple{Float64, Float64}
    return r[1] * r[2]
end

# A number stored by value next to an array
function tr_mixed(x)
    t = Threads.@spawn (x[1]^2, x .^ 2)
    r = fetch(t)::Tuple{Float64, Vector{Float64}}
    return r[1] + 3 * r[2][2]
end

# Nothing the task runs depends on `x`, but its result holds what does.
function tr_fresh_array(x)
    t = Threads.@spawn zeros(2)
    y = fetch(t)::Vector{Float64}
    y[1] = x[1]^2
    return y[1] + x[2]^2
end

function tr_integer(x)
    t = Threads.@spawn length(x)
    return x[1]^2 * fetch(t)::Int + x[2]^2
end

function tr_fetch_twice(x)
    t = Threads.@spawn x[1]^2
    a = fetch(t)::Float64
    return a + x[2] * fetch(t)::Float64
end

function tr_wait_fetch(x)
    t = Threads.@spawn x[1]^2
    wait(t)
    return x[2]^2 + fetch(t)::Float64
end

function tr_wait_twice(x)
    y = [0.0]
    t = Threads.@spawn (y[1] = x[1]^2; nothing)
    wait(t)
    a = y[1]
    wait(t)
    return x[2]^2 + a
end

function tr_chained(x)
    t = Threads.@spawn x[1]^2
    u = Threads.@spawn fetch(t)::Float64 * x[2]
    return fetch(u)::Float64
end

# The reverse passes of two tasks both add to the adjoint of the result of a third one.
function tr_two_consumers(x)
    t = Threads.@spawn x[1]^2
    u = Threads.@spawn 2 * fetch(t)::Float64
    v = Threads.@spawn x[2] * fetch(t)::Float64
    return fetch(u)::Float64 + fetch(v)::Float64
end

@noinline tr_take(t) = 3 * fetch(t)::Float64
function tr_fetched_elsewhere(x)
    t = Threads.@spawn x[1]^2
    return x[2] + tr_take(t)
end

function tr_many(x)
    tasks = [Threads.@spawn(x[i]^2) for i in eachindex(x)]
    s = 0.0
    for t in tasks
        s += fetch(t)::Float64
    end
    return s
end

const TR_X = [0.3, -1.2]
const TR_CASES = (
    (tr_returned, [0.6, -2.4]),
    (tr_written, [0.6, -2.4]),
    (tr_untyped, [0.6, -2.4]),
    (tr_captured_scalar, [0.6, -2.4]),
    (tr_captured_struct, [0.6, -2.4]),
    (tr_array, [0.6, -7.2]),
    (tr_tuple, [-0.72, 0.09]),
    (tr_mixed, [0.6, -7.2]),
    (tr_fresh_array, [0.6, -2.4]),
    (tr_integer, [1.2, -2.4]),
    (tr_fetch_twice, [-0.12, 0.09]),
    (tr_wait_fetch, [0.6, -2.4]),
    (tr_wait_twice, [0.6, -2.4]),
    (tr_chained, [-0.72, 0.09]),
    (tr_two_consumers, [0.48, 0.09]),
    (tr_fetched_elsewhere, [1.8, 1.0]),
    (tr_many, [0.6, -2.4]),
)

@testset "Using the result of a task: $f $(Threads.nthreads())" for (f, gradient) in TR_CASES
    @test tr_reverse(f, TR_X) ≈ gradient
    # Again, with the derivative compiled
    @test tr_reverse(f, TR_X) ≈ gradient
    @test tr_reverse(f, TR_X; mode = set_runtime_activity(Reverse)) ≈ gradient
    @test tr_forward(f, TR_X) ≈ gradient
    @test tr_forward(f, TR_X; mode = set_runtime_activity(Forward)) ≈ gradient
end

@testset "A task that fails $(Threads.nthreads())" begin
    function failing(x)
        t = Threads.@spawn (x[1] > 0 && throw(ArgumentError("task failed")); x[1])
        return x[2] + fetch(t)::Float64
    end
    for mode in (Reverse, Forward)
        derivative = mode === Reverse ? tr_reverse : tr_forward
        err = try
            derivative(failing, TR_X)
            nothing
        catch e
            e
        end
        @test err isa TaskFailedException
        # The exception of the body, under the failed task of the derivative
        @test err isa TaskFailedException && err.task.result isa ArgumentError
    end
end

@testset "Constructing a derivative through a task does not warn" begin
    quiet(x) = (t = Threads.@spawn x[1]^3; x[2] + fetch(t)::Float64)
    @test (@test_logs tr_reverse(quiet, TR_X)) ≈ [3 * 0.3^2, 1.0]
end

struct TrSquare
    x::Vector{Float64}
end
function (f::TrSquare)()
    f.x[2] = f.x[1]^2
    return f.x[1]^3
end

# A function that returns a task it has not started
tr_unstarted(x) = Task(TrSquare(x))

@testset "A task started outside of the derivative $(Threads.nthreads())" begin
    function tasks()
        x = [2.0, 0.0]
        dx = [1.0, 0.0]
        shadow, task = autodiff(ForwardWithPrimal, tr_unstarted, Duplicated, Duplicated(x, dx))
        return task, shadow, x, dx
    end

    @testset "The task" begin
        task, shadow, x, dx = tasks()
        @test fetch(schedule(task)) == 8.0
        @test shadow.result == 12.0
        @test x == [2.0, 4.0]
        @test dx == [1.0, 4.0]
        # The body has run
        @test_throws TaskFailedException fetch(schedule(shadow))
        @test x == [2.0, 4.0]
    end

    @testset "Its shadow" begin
        task, shadow, x, dx = tasks()
        @test fetch(schedule(shadow)) == 12.0
        @test x == [2.0, 4.0]
        @test dx == [1.0, 4.0]
        @test_throws TaskFailedException fetch(schedule(task))
    end
end
