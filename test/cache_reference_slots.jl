using Enzyme, Test

# libEnzyme caches a value of a loop nest per iteration. Where an inner loop's trip
# count changes from one iteration of the outer loop to the next, the cache has a level
# for each: the outer level holds the inner loop's caches, one written in each outer
# iteration. When the outer loop's trip count is known only when it exits, libEnzyme
# reserves the outer level for the iterations it expects where the loop is entered, and
# asks for zeroed memory only for the innermost level: for the iterations its exits
# bound (a counted loop that can return early), and since libEnzyme `710a638b` for
# sixteen iterations of a loop whose exits have no computable bound. A cache whose
# elements are Julia references, such as the tapes of dynamically dispatched calls, is a
# Julia object at every level, so the outer level held whatever the allocator left in
# the slots of the iterations that had not run yet, and the first collection in the
# forward pass followed them: a segmentation fault in `gc_mark_obj8`, or "GC error
# (probable corruption)". Enzyme now initializes every reference slot of a cache it
# allocates as a Julia object (repair `cache_reference_slots_init`).
#
# The defect shows as a crash, so the gradients run in a child process. It fills freed
# cells of many sizes with words that are not addresses, so that a slot that was never
# written fails at the first collection, not only in some runs.
const COLLECTING_CHILD = raw"""
using Enzyme

# A collection on the first call of each outer iteration.
@noinline function weigh(v, w)
    v == w && GC.gc(true)
    return v * w
end

# The exit depends on values loaded from x: no computable bound.
function unbounded_ragged(x, stop)
    total = 0.0
    k = 1
    @inbounds while x[k] < stop
        for j in 1:k
            total += Base.inferencebarrier(weigh)(x[j], x[k])::Float64
        end
        k += 1
    end
    return total
end

# A counted loop that returns early: its trip count is known only when it exits, and its
# exits bound it by length(x) where it is entered.
function early_ragged(x, stop)
    total = 0.0
    @inbounds for k in eachindex(x)
        x[k] < stop || return total
        for j in 1:k
            total += Base.inferencebarrier(weigh)(x[j], x[k])::Float64
        end
    end
    return total
end

function expected(x, stop)
    n = findfirst(>=(stop), x) - 1
    g = zero(x)
    for m in 1:n
        g[m] = sum(view(x, m:n)) + sum(view(x, 1:m))
    end
    return g
end

const JUNK = 0x0f0f0f0f0f0f0f01
dirt(::Val{N}) where {N} = Base.RefValue(ntuple(Returns(JUNK), Val(N)))
# Freed cells of many sizes keep words that are not addresses.
function dirty!(keep::Vector{Any})
    for i in eachindex(keep)
        keep[i] = dirt(Val(1 + i % 64))
    end
    fill!(keep, nothing)
    GC.gc(true)
    return nothing
end

function gradient_of(f::F, x, stop) where {F}
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(x), dx), Const(stop))
    return dx
end
function split_gradient_of(f::F, x, stop) where {F}
    arg = Duplicated(copy(x), zero(x))
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{F}, Active, typeof(arg), Const{typeof(stop)})
    tape, _, _ = fwd(Const(f), arg, Const(stop))
    rev(Const(f), arg, Const(stop), 1.0, tape)
    return arg.dval
end

const keep = Vector{Any}(undef, 64_000)
const x = collect(0.05:0.05:2.0)
for (fname, f) in (("unbounded", unbounded_ragged), ("early", early_ragged)),
        (gname, g) in (("combined", gradient_of), ("split", split_gradient_of)),
        n in (3, 18)
    stop = x[n + 1] - 0.01
    ok = true
    for round in 1:4
        dirty!(keep)
        ok &= g(f, x, stop) ≈ expected(x, stop)
        GC.gc(true)
    end
    println("DONE ", fname, " ", gname, " ", n, " ", ok)
end
"""

@testset "a collection in a loop nest finds the outer cache level initialised" begin
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $COLLECTING_CHILD`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
    timer = Timer(900) do _
        kill(proc, Base.SIGKILL)
    end
    wait(proc)
    close(timer)
    output = String(take!(out))
    done = filter(startswith("DONE "), split(output, '\n'))
    @test success(proc)
    @test length(done) == 8
    @test all(endswith(" true"), done)
    if !success(proc) || length(done) != 8
        println(stderr, "Child output:\n", first(output, 6000))
    end
end
