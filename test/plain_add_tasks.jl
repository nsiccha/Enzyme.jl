using Enzyme
using Test

# Tasks that one dynamically dispatched callee starts and another waits for. The reverse of the
# wait starts the reverse pass of the task, and the caller goes on before it reaches the
# reverse of the spawn, which waits for that pass. A caller that accumulates plainly
# (`set_atomic_add(mode, false)`) may not go on while the pass still runs, or updates are lost.
#
# Whether one is lost depends on timing. So the tasks and the caller go through functions with
# a rule, whose reverse passes say what ran when: that of `pt_task` takes a while, and that of
# `pt_caller` notes how many of those have ended when the caller goes on. Both negate: where a
# function returns its argument, the optimizer uses the argument and leaves the result unused.
struct PlainTaskLog
    running::Threads.Atomic{Int}
    most::Threads.Atomic{Int}
    ended::Threads.Atomic{Int}
    seen::Vector{Int}
end
PlainTaskLog() = PlainTaskLog(Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Int[])
EnzymeRules.inactive_type(::Type{PlainTaskLog}) = true

pt_task(y, log) = -y
pt_caller(y, log) = -y
for f in (:pt_task, :pt_caller)
    @eval function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof($f)}, ::Type{<:Active}, y::Active, log::Annotation)
        return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? -y.val : nothing, nothing, nothing)
    end
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(pt_task)}, dret::Active, tape, y::Active, log::Annotation)
    Threads.atomic_max!(log.val.most, Threads.atomic_add!(log.val.running, 1) + 1)
    sleep(0.05)
    Threads.atomic_sub!(log.val.running, 1)
    Threads.atomic_add!(log.val.ended, 1)
    return (-dret.val, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(pt_caller)}, dret::Active, tape, y::Active, log::Annotation)
    push!(log.val.seen, log.val.ended[])
    return (-dret.val, nothing)
end

function pt_sumsq(x)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
pt_square(x, log) = -pt_task(pt_sumsq(x), log)
pt_spawn(x, log) = Threads.@spawn pt_square(x, log)
pt_spawn_several(x, log) = [Threads.@spawn(pt_square(x, log)) for _ in 1:3]
pt_fetch(t) = fetch(t)::Float64
# The caller's own use of `x`, between the spawn and the wait
pt_own(x, log) = -pt_caller(pt_sumsq(x), log)

function pt_split(x, log)
    t = Base.invokelatest(pt_spawn, x, log)
    own = pt_own(x, log)
    return own + Base.invokelatest(pt_fetch, t)::Float64
end
# The callees are `fetch` itself and one reached from another callee
pt_middle(t) = Base.invokelatest(fetch, t)::Float64
function pt_middle_split(x, log)
    t = Base.invokelatest(pt_spawn, x, log)
    own = pt_own(x, log)
    return own + Base.invokelatest(pt_middle, t)::Float64
end
# The task waited for waits for another one, so its reverse pass starts that of the other one
pt_chain(x, t, log) = Threads.@spawn pt_square(x, log) + fetch(t)::Float64
function pt_nested(x, log)
    t = Base.invokelatest(pt_spawn, x, log)
    u = Base.invokelatest(pt_chain, x, t, log)
    own = pt_own(x, log)
    return own + Base.invokelatest(pt_fetch, u)::Float64
end
# That one is spawned and waited for in one callee, which returns while the other runs
function pt_chain_fetch(x, t, log)
    u = Threads.@spawn pt_square(x, log) + fetch(t)::Float64
    return fetch(u)::Float64
end
function pt_nested_inside(x, log)
    t = Base.invokelatest(pt_spawn, x, log)
    own = pt_own(x, log)
    return own + Base.invokelatest(pt_chain_fetch, x, t, log)::Float64
end
# Three tasks and the caller wait for one task. The first wait to be reversed is the caller's
# last one, and the reverse pass of that task starts with the last wait to be reversed
function pt_shared(x, log)
    t = Base.invokelatest(pt_spawn, x, log)
    us = Any[Base.invokelatest(pt_chain, x, t, log) for _ in 1:3]
    total = pt_own(x, log) + Base.invokelatest(pt_fetch, t)::Float64
    for u in us
        total += Base.invokelatest(pt_fetch, u)::Float64
    end
    return -pt_caller(total, log)
end
# One callee starts several tasks, another waits for them, also from a threaded loop
pt_fetch_several(ts) = (
    total = 0.0; for t in ts
        total += fetch(t)::Float64
    end; total
)
function pt_fetch_threads(ts)
    out = zeros(length(ts))
    Threads.@threads for i in eachindex(ts)
        @inbounds out[i] = fetch(ts[i])::Float64
    end
    return sum(out)
end
pt_pmap_body(i, out, ts) = (out[i] = fetch(ts[i])::Float64; nothing)
function pt_fetch_pmap(ts)
    out = zeros(length(ts))
    Enzyme.pmap(pt_pmap_body, length(ts), out, ts)
    return sum(out)
end
function pt_several(x, log, wait_for)
    ts = Base.invokelatest(pt_spawn_several, x, log)
    own = pt_own(x, log)
    return own + Base.invokelatest(wait_for, ts)::Float64
end

# The caller gets hold of the task `inner` while the task that spawned it still runs, and waits
# for it first. So the reverse pass of `outer` starts first and has to wait for that of
# `inner`, which the caller starts only later: the caller has to go on before `outer` has ended
mutable struct PlainTaskSlot
    @atomic ready::Bool
    task::Task
    PlainTaskSlot() = new(false)
end
pt_ready(slot) = (
    while !(@atomic slot.ready)
        yield()
    end; nothing
)
EnzymeRules.inactive(::typeof(pt_ready), args...) = nothing
function pt_publish(x, slot, log)
    slot.task = Threads.@spawn pt_square(x, log)
    @atomic slot.ready = true
    return nothing
end
pt_outer(x, slot, log) = (pt_publish(x, slot, log); pt_square(x, log))
function pt_outer_threads(x, slot, log)
    out = zeros(2)
    Threads.@threads for i in 1:2
        i == 1 && pt_publish(x, slot, log)
        @inbounds out[i] = pt_sumsq(x)
    end
    return -pt_task(sum(out), log)
end
pt_spawn_outer(x, slot, log, outer) = Threads.@spawn outer(x, slot, log)
pt_fetch_slot(slot) = (pt_ready(slot); fetch(slot.task)::Float64)
function pt_published(x, log, outer)
    slot = PlainTaskSlot()
    t = Base.invokelatest(pt_spawn_outer, x, slot, log, outer)
    inner = Base.invokelatest(pt_fetch_slot, slot)::Float64
    own = pt_own(x, log)
    return own + inner + Base.invokelatest(pt_fetch, t)::Float64
end

# A rule that takes a plain derivative of its own while it runs in the reverse pass of a task
pt_ruled(x, log) = pt_split(x, log)
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(pt_ruled)}, ::Type{<:Active}, x::Duplicated, log::Annotation)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? pt_ruled(x.val, log.val) : nothing, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(pt_ruled)}, dret::Active, tape, x::Duplicated, log::Annotation)
    dx = zero(x.val)
    autodiff(set_atomic_add(Reverse, false), Const(pt_split), Active, Duplicated(x.val, dx), Const(log.val))
    x.dval .+= dret.val .* dx
    return (nothing, nothing)
end
pt_spawn_ruled(x, log) = Threads.@spawn pt_ruled(x, log)
function pt_rule_in_task(x, log)
    t = Base.invokelatest(pt_spawn_ruled, x, log)
    return Base.invokelatest(pt_fetch, t)::Float64
end

pt_fail(x) = x[1] > 0 ? pt_failed(x[1]) : x[1]
pt_failed(y) = -y
EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(pt_failed)}, ::Type{<:Active}, y::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? -y.val : nothing, nothing, nothing)
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(pt_failed)}, dret::Active, tape, y::Active) = throw(ArgumentError("reverse failed"))
pt_spawn_fail(x) = Threads.@spawn pt_fail(x)
function pt_failing(x, log)
    t = Base.invokelatest(pt_spawn_fail, x)
    own = pt_own(x, log)
    return own + Base.invokelatest(pt_fetch, t)::Float64
end

@testset "Tasks that cross dynamically dispatched callees $(Threads.nthreads())" begin
    x = collect(1.0:10.0)
    # The gradient, and the log. A caller that waits for a pass only it can start would hang
    function gradient_log(setting, f, args...)
        dx = zero(x)
        log = PlainTaskLog()
        task = Threads.@spawn autodiff(set_atomic_add(Reverse, setting), Const(f), Active, Duplicated(x, dx), Const(log), map(Const, args)...)
        if timedwait(() -> istaskdone(task), 600.0) !== :ok
            error("the gradient of $f hangs under $setting")
        end
        fetch(task)
        return dx, log
    end

    # The number of squares each adds up, and how many reverse passes of tasks have ended each
    # time a plain caller goes on
    for (f, args, squares, seen) in (
            (pt_split, (), 2, [1]),
            (pt_middle_split, (), 2, [1]),
            (pt_nested, (), 3, [2]),
            (pt_nested_inside, (), 3, [2]),
            (pt_shared, (), 8, [0, 4]),
            (pt_several, (pt_fetch_several,), 4, [3]),
            (pt_several, (pt_fetch_threads,), 4, [3]),
            (pt_several, (pt_fetch_pmap,), 4, [3]),
            (pt_published, (pt_outer,), 3, [1]),
            (pt_published, (pt_outer_threads,), 4, [1]),
            (pt_rule_in_task, (), 2, [1]),
        )
        for setting in (nothing, true, false)
            dx, log = gradient_log(setting, f, args...)
            @test dx == 2squares .* x
            setting === false && @test log.seen == seen
            # The passes that one callee starts run beside each other
            args === (pt_fetch_several,) && @test log.most[] == 3
        end
    end

    # The reverse pass of a task that fails does not keep the caller, or the next gradient
    @test_throws TaskFailedException gradient_log(false, pt_failing)
    dx, log = gradient_log(false, pt_split)
    @test dx == 4 .* x
    @test log.seen == [1]
    # No pass is left over
    @test iszero(Enzyme.Compiler.TEAM_REVERSES[])
end
