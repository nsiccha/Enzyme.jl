# `sleep` only waits. It has no derivative, so the derivative goes past the call.
using Enzyme, Test

module Sleeps
    direct(x) = (sleep(0.001); 3x)
    between(x) = (y = x * x; sleep(0.001); y * x)
    whole(x) = (sleep(0); x * x)
    # The seconds depend on the argument.
    seconds(x) = (sleep(x / 1000); x * x)
    function looped(x)
        s = zero(x)
        for i in 1:3
            s += x^i
            sleep(0.001)
        end
        return s
    end
    function in_try(x)
        s, w = 0.3x, [x, x]
        try
            w[2] *= x
            sleep(0.001)
            s *= x
        catch
            s += 2x
        end
        return s + w[2]
    end
    # A negative time is an error of `sleep` itself.
    function refused(x, sec)
        s = x
        try
            sleep(sec)
            s *= x
        catch
            s += 2x
        end
        return s
    end
    # Only the run shows the type of the seconds.
    unknown(x, r) = (sleep(r[]); x * (r[]::Float64))
    function in_tasks!(y, x)
        @sync for i in eachindex(y, x)
            Threads.@spawn begin
                sleep(0.001)
                y[i] = x[i]^2
            end
        end
        return nothing
    end
end

const modes = (("static", Reverse, Forward), ("runtime activity", set_runtime_activity(Reverse), set_runtime_activity(Forward)))

@testset "$(nameof(f)), $name" for (name, reverse, forward) in modes, (f, x, want) in (
            (Sleeps.direct, 3.0, 3.0), (Sleeps.between, 3.0, 27.0), (Sleeps.whole, 3.0, 6.0), (Sleeps.seconds, 3.0, 6.0),
            (Sleeps.looped, 3.0, 34.0), (Sleeps.in_try, 3.0, 7.8),
        )
    # Julia uses its timers again after the first call.
    for _ in 1:2
        @test autodiff(reverse, f, Active, Active(x))[1][1] ≈ want
        @test autodiff(forward, f, Duplicated(x, 1.0))[1] ≈ want
    end
    @test all(values(autodiff(forward, f, BatchDuplicated(x, (1.0, 2.0)))[1]) .≈ (want, 2want))
end

@testset "an error of sleep, $name" for (name, reverse, forward) in modes
    for (sec, want) in ((0.001, 6.0), (-1.0, 3.0))
        @test autodiff(reverse, Sleeps.refused, Active, Active(3.0), Const(sec))[1][1] ≈ want
        @test autodiff(forward, Sleeps.refused, Duplicated(3.0, 1.0), Const(sec))[1] ≈ want
    end
end

@testset "seconds of unknown type, $name" for (name, reverse, forward) in modes
    # `Ref{Any}(0.0)` would keep the derivative for the next round on Julia 1.10: there, the constant is one shared object.
    r = Ref{Any}(0.001)
    dr = make_zero(r)
    @test autodiff(reverse, Sleeps.unknown, Active, Active(3.0), Const(r))[1][1] ≈ 0.001
    @test autodiff(reverse, Sleeps.unknown, Active, Active(3.0), Duplicated(r, dr))[1][1] ≈ 0.001
    @test dr[] ≈ 3.0
    @test autodiff(forward, Sleeps.unknown, Duplicated(3.0, 1.0), Duplicated(r, Ref{Any}(1.0)))[1] ≈ 3.001
end

@testset "in tasks, $name" for (name, reverse, forward) in modes
    x, dx, y, dy = [2.0, 5.0], zeros(2), zeros(2), [1.0, 10.0]
    autodiff(reverse, Sleeps.in_tasks!, Const, Duplicated(y, dy), Duplicated(x, dx))
    @test y == [4.0, 25.0] && dx ≈ [4.0, 100.0]
    dy = zeros(2)
    autodiff(forward, Sleeps.in_tasks!, Const, Duplicated(y, dy), Duplicated(x, [1.0, 2.0]))
    @test dy ≈ [4.0, 20.0]
end

reverse_slope(x) = autodiff_deferred(Reverse, Const(Sleeps.between), Active, Active(x))[1][1]
@testset "second derivative" begin
    @test autodiff(Forward, reverse_slope, Duplicated(3.0, 1.0))[1] ≈ 18.0
end

@testset "it still waits" begin
    slow(x) = (sleep(0.05); 3x)
    autodiff(Reverse, slow, Active, Active(3.0))
    @test (@elapsed autodiff(Reverse, slow, Active, Active(3.0))) ≥ 0.05
end
