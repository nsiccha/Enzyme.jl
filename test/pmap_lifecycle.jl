using Enzyme, Test

pmap_record(i, values) = (values[i] = i)
pmap_fail(i) = error("pmap body failed")

function pmap_empty_parallel()
    Enzyme.@parallel for i in 1:0
        error("an empty parallel loop must not run its body")
    end
    return nothing
end

function pmap_gated_body(i, started, release, completed, fail)
    put!(started, (i, current_task()))
    take!(release[i])
    completed[i] = true
    fail[i] && error("pmap body $i failed")
    return nothing
end

# Observe the completion wait under its lock, so the test releases a sibling
# only after pmap joins it or incorrectly returns. No sleep or timing race is
# needed to keep the surviving task active at the failure boundary.
function pmap_wait_for_join_or_return(caller, sibling)
    notification = sibling.donenotify
    while !istaskdone(caller)
        lock(notification)
        joining = try
            caller in notification.waitq
        finally
            unlock(notification)
        end
        joining && return true
        yield()
    end
    return false
end

struct PmapSetupFailureCount <: Integer end
Base.:(==)(::PmapSetupFailureCount, n::Int) = n == 2
Base.min(n::Int, ::PmapSetupFailureCount) = min(n, 2)
Base.:+(::PmapSetupFailureCount, n::Int) = 2 + n
function Base.min(::PmapSetupFailureCount, n::Int)
    n == 1 && return 1
    error("pmap setup failed")
end

@testset "pmap joins surviving tasks" begin
    if Threads.nthreads() >= 2
        for fail in ([true, false], [true, true])
            before = ccall(:jl_in_threaded_region, Cint, ())
            started = Channel{Tuple{Int, Task}}(2)
            release = [Channel{Nothing}(1), Channel{Nothing}(1)]
            completed = [false, false]
            result = Ref{Any}(nothing)
            caller = @async try
                Enzyme.pmap(pmap_gated_body, 2, started, release, completed, fail)
            catch err
                result[] = err
            end
            tasks = Dict([take!(started), take!(started)])
            put!(release[1], nothing)
            Base._wait(tasks[1])
            joining = pmap_wait_for_join_or_return(caller, tasks[2])
            in_region = ccall(:jl_in_threaded_region, Cint, ())
            put!(release[2], nothing)
            Base._wait(tasks[2])
            wait(caller)
            @test joining
            @test in_region != 0
            @test all(completed)
            @test all(istaskdone, values(tasks))
            @test result[] isa TaskFailedException
            @test result[].task === tasks[1]
            @test ccall(:jl_in_threaded_region, Cint, ()) == before
        end

        for fail_first in (false, true)
            before = ccall(:jl_in_threaded_region, Cint, ())
            started = Channel{Tuple{Int, Task}}(1)
            release = [Channel{Nothing}(1)]
            completed = [false]
            result = Ref{Any}(nothing)
            caller = @async try
                Enzyme.pmap(pmap_gated_body, PmapSetupFailureCount(), started, release, completed, [fail_first])
            catch err
                result[] = err
            end
            _, sibling = take!(started)
            joining = pmap_wait_for_join_or_return(caller, sibling)
            in_region = ccall(:jl_in_threaded_region, Cint, ())
            put!(release[1], nothing)
            Base._wait(sibling)
            wait(caller)
            @test joining
            @test in_region != 0
            @test only(completed)
            @test istaskdone(sibling)
            @test result[] isa ErrorException
            @test result[].msg == "pmap setup failed"
            @test ccall(:jl_in_threaded_region, Cint, ()) == before
        end
    else
        @test_skip Threads.nthreads() >= 2
    end
end

@testset "pmap balances threaded regions" begin
    before = ccall(:jl_in_threaded_region, Cint, ())
    @test Enzyme.pmap(pmap_fail, 0) === nothing
    @test pmap_empty_parallel() === nothing
    @test ccall(:jl_in_threaded_region, Cint, ()) == before

    values = zeros(Int, 5)
    @test Enzyme.pmap(pmap_record, length(values), values) === nothing
    @test values == collect(1:5)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before

    @test_throws ArgumentError Enzyme.pmap(pmap_fail, -1)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before
    @test_throws TaskFailedException Enzyme.pmap(pmap_fail, 1)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before
end
