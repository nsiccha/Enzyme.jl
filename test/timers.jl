# A `Timer` that the function makes, waits for and closes itself has no derivative, so the derivative goes
# past it. `Timer(f, seconds)` calls `f` in a task that Julia's event loop starts: its derivative must not
# get lost without an error.
using Enzyme, Test

module Timers
    waited(x) = (y = x * x; wait(Timer(0.001)); y * x)
    closed(x) = (y = x * x; t = Timer(0.001); close(t); y * x)
    # The seconds depend on the argument.
    seconds(x) = (wait(Timer(x / 1000)); x * x)
    function repeated(x)
        t = Timer(0.001; interval = 0.001)
        s = zero(x)
        for i in 1:3
            wait(t)
            s += x^i
        end
        close(t)
        return s
    end
    # Julia's `timedwait` makes a timer and calls its function again after each wait.
    function polled(x)
        r, n = Ref(0.0), Ref(0)
        timedwait(() -> (r[] += x * x; (n[] += 1) == 3), 60; pollint = 0.001)
        return r[]
    end
    # Waiting for a closed timer and a negative time are errors of `wait` and `Timer` themselves.
    function caught(x, sec, close_first)
        s, w = 0.3x, [x, x]
        try
            w[2] *= x
            t = Timer(sec)
            close_first && close(t)
            wait(t)
            s *= x
        catch
            s += 2x
        end
        return s + w[2]
    end
    # Only the run shows the type of the seconds, or of the timer.
    unknown_seconds(x, r) = (t = Timer(r[]); wait(t); close(t); x * x)
    unknown_timer(x, r) = (v = Any[Timer(r[])]; wait(v[1]); close(v[1]); x * x)
    function in_tasks!(y, x)
        @sync for i in eachindex(y, x)
            Threads.@spawn begin
                wait(Timer(0.001))
                y[i] = x[i]^2
            end
        end
        return nothing
    end

    # The mark is for a `Timer` alone: a `wait` for a task keeps the derivative of the task, also if only the run
    # shows what the function waits for.
    function mixed(x, for_task)
        r = Ref(0.0)
        t = Threads.@spawn (r[] = x * x; nothing)
        waiter = for_task ? t : Timer(0.001)
        wait(waiter)
        for_task || wait(t)
        return r[] * x
    end
    function any_waiter(x)
        r = Ref(0.0)
        waiters = Any[Threads.@spawn (r[] = x * x; nothing)]
        wait(waiters[1])
        return r[] * x
    end

    # The function of the timer stores a number with a derivative. `kind` picks how it is called.
    function callback(x, ::Val{kind}) where {kind}
        r = Ref(0.0)
        done = Base.Event()
        f = _ -> (r[] = x * x; notify(done); nothing)
        if kind === :plain
            Timer(f, 0.001)
        elseif kind === :interval
            t = Timer(f, 0.001; interval = 10)
        elseif kind === :unknown
            Timer(Any[f][1], 0.001)
        else
            try
                Timer(f, 0.001)
            catch
                r[] = 5x
                notify(done)
            end
        end
        wait(done)
        kind === :interval && close(t)
        return r[]
    end
    function callback!(y, x)
        done = Base.Event()
        Timer(0.001) do _
            y[1] = x[1]^2
            notify(done)
        end
        wait(done)
        return nothing
    end
    # What the error advises.
    function advice(x)
        r = Ref(0.0)
        t = Threads.@spawn (sleep(0.001); r[] = x * x; nothing)
        wait(t)
        return r[]
    end
    # This function has no data with a derivative, so the timer may call it.
    const calls = Threads.Atomic{Int}(0)
    count_call(_) = (Threads.atomic_add!(calls, 1); nothing)
    function counted(x)
        before = calls[]
        t = Timer(count_call, x / 1000; interval = 0.001)
        while calls[] == before
            sleep(0.001)
        end
        close(t)
        return x * x
    end
end

const modes = (("static", Reverse, Forward), ("runtime activity", set_runtime_activity(Reverse), set_runtime_activity(Forward)))

@testset "$(nameof(f)), $name" for (name, reverse, forward) in modes, (f, want) in (
            (Timers.waited, 27.0), (Timers.closed, 27.0), (Timers.seconds, 6.0), (Timers.repeated, 34.0),
            (Timers.polled, 18.0), (Timers.any_waiter, 27.0), (Timers.advice, 6.0), (Timers.counted, 6.0),
        )
    # Julia uses its timers again after the first call.
    for _ in 1:2
        @test autodiff(reverse, f, Active, Active(3.0))[1][1] ≈ want
        @test autodiff(forward, f, Duplicated(3.0, 1.0))[1] ≈ want
    end
    @test all(values(autodiff(forward, f, BatchDuplicated(3.0, (1.0, 2.0)))[1]) .≈ (want, 2want))
end

@testset "an error of Timer or wait, $name" for (name, reverse, forward) in modes
    for (sec, close_first, want) in ((0.001, false, 7.8), (-1.0, false, 8.3), (5.0, true, 8.3))
        @test autodiff(reverse, Timers.caught, Active, Active(3.0), Const(sec), Const(close_first))[1][1] ≈ want
        @test autodiff(forward, Timers.caught, Duplicated(3.0, 1.0), Const(sec), Const(close_first))[1] ≈ want
    end
end

@testset "unknown types, $name" for (name, reverse, forward) in modes
    r = Ref{Any}(0.001)
    @test autodiff(reverse, Timers.unknown_seconds, Active, Active(3.0), Const(r))[1][1] ≈ 6.0
    @test autodiff(forward, Timers.unknown_seconds, Duplicated(3.0, 1.0), Const(r))[1] ≈ 6.0
    if name == "static"
        # Enzyme cannot tell that the vector holds nothing with a derivative, and says so.
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(reverse, Timers.unknown_timer, Active, Active(3.0), Const(r))
    else
        @test autodiff(reverse, Timers.unknown_timer, Active, Active(3.0), Const(r))[1][1] ≈ 6.0
        @test autodiff(forward, Timers.unknown_timer, Duplicated(3.0, 1.0), Const(r))[1] ≈ 6.0
    end
    for for_task in (true, false)
        @test autodiff(reverse, Timers.mixed, Active, Active(3.0), Const(for_task))[1][1] ≈ 27.0
        @test autodiff(forward, Timers.mixed, Duplicated(3.0, 1.0), Const(for_task))[1] ≈ 27.0
    end
end

@testset "in tasks, $name" for (name, reverse, forward) in modes
    x, dx, y, dy = [2.0, 5.0], zeros(2), zeros(2), [1.0, 10.0]
    autodiff(reverse, Timers.in_tasks!, Const, Duplicated(y, dy), Duplicated(x, dx))
    @test y == [4.0, 25.0] && dx ≈ [4.0, 100.0]
    dy = zeros(2)
    autodiff(forward, Timers.in_tasks!, Const, Duplicated(y, dy), Duplicated(x, [1.0, 2.0]))
    @test dy ≈ [4.0, 20.0]
end

reverse_slope(x) = autodiff_deferred(Reverse, Const(Timers.waited), Active, Active(x))[1][1]
@testset "second derivative" begin
    @test autodiff(Forward, reverse_slope, Duplicated(3.0, 1.0))[1] ≈ 18.0
end

@testset "it still waits" begin
    slow(x) = (wait(Timer(0.05)); 3x)
    autodiff(Reverse, slow, Active, Active(3.0))
    @test (@elapsed autodiff(Reverse, slow, Active, Active(3.0))) ≥ 0.05
end

@testset "a function that the timer calls, $name" for (name, reverse, forward) in modes
    CallbackError = Enzyme.Compiler.EnzymeTimerCallbackError
    for kind in (:plain, :interval, :unknown, :caught)
        @test Timers.callback(3.0, Val(kind)) == 9.0
        @test_throws CallbackError autodiff(reverse, Timers.callback, Active, Active(3.0), Const(Val(kind)))
        @test_throws CallbackError autodiff(forward, Timers.callback, Duplicated(3.0, 1.0), Const(Val(kind)))
    end
    @test_throws CallbackError autodiff(reverse, Timers.callback!, Const, Duplicated([0.0], [1.0]), Duplicated([3.0], [0.0]))
    @test_throws CallbackError autodiff(forward, Timers.callback!, Const, Duplicated([0.0], [0.0]), Duplicated([3.0], [1.0]))
    @test occursin("wait(t)", sprint(showerror, CallbackError()))
end
