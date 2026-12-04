using Enzyme, Test

# A Reverse cache of Julia references is a Julia object with one slot per iteration. Where a
# combined Reverse derivative reads it for the last time, the derivative gives it back, emptied,
# to a pool, and the next derivative that needs a cache of that type takes it instead of
# allocating one (repair `tracked_tape_pool`).

const TTP = Enzyme.Compiler
const TTP_TAG = NTuple{200, TTP.AnonymousStruct(Tuple{Any})}

# A cache is handled here only as an untyped object, as the derivative handles it: compiled Julia
# code may copy a value it knows to be an `NTuple`, and so load the empty slots, and takes
# `isdefined` of a tuple's field to be true.

# Whether no slot of `cache` holds a reference.
function ttp_empty(@nospecialize(cache))
    words = Core.sizeof(cache) ÷ sizeof(UInt)
    return GC.@preserve cache all(i -> unsafe_load(Ptr{UInt}(TTP.tracked_tape_address(cache)), i) == 0, 1:words)
end

# A reference to a new vector that only a cache given back to the pool held, and whether the
# cache was emptied. The cache is new, so the store needs no write barrier.
@noinline function ttp_give_filled()
    x = [1.0, 2.0]
    held = WeakRef(x)
    cache = TTP.tracked_tape_take(TTP_TAG)
    GC.@preserve cache x begin
        unsafe_store!(Ptr{Ptr{Cvoid}}(TTP.tracked_tape_address(cache)), pointer_from_objref(x))
    end
    filled = !ttp_empty(cache)
    TTP.tracked_tape_give(cache)
    return held, filled && ttp_empty(cache)
end

@testset "The pool of Reverse caches of Julia references" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        @test previous > 0
        @test TTP.tracked_tape_pool_stats() == (; caches = 0, bytes = 0, limit = 0)
        TTP.tracked_tape_pool_limit!(1 << 20)
        a = TTP.tracked_tape_take(TTP_TAG)
        @test typeof(a) === TTP_TAG
        @test ttp_empty(a)
        TTP.tracked_tape_give(a)
        @test TTP.tracked_tape_pool_stats() == (; caches = 1, bytes = sizeof(TTP_TAG), limit = 1 << 20)
        # A cache given back twice is pooled once.
        TTP.tracked_tape_give(a)
        @test TTP.tracked_tape_pool_stats().caches == 1
        # The next cache of that type is the pooled one.
        b = TTP.tracked_tape_take(TTP_TAG)
        @test TTP.tracked_tape_address(b) == TTP.tracked_tape_address(a)
        @test TTP.tracked_tape_pool_stats().caches == 0
        # Nothing a derivative made no cache for, and no other object, goes to the pool.
        TTP.tracked_tape_give(nothing)
        TTP.tracked_tape_give((1.0, 2.0))
        TTP.tracked_tape_give(([1.0], [2.0]))
        @test TTP.tracked_tape_pool_stats().caches == 0

        # A cache given back is emptied: the pool keeps nothing it held alive.
        TTP.tracked_tape_give(b)
        TTP.tracked_tape_pool_limit!(0)
        TTP.tracked_tape_pool_limit!(1 << 20)
        held, emptied = ttp_give_filled()
        @test emptied
        @test TTP.tracked_tape_pool_stats().caches == 1
        GC.gc(true)
        @test held.value === nothing
        @test ttp_empty(TTP.tracked_tape_take(TTP_TAG))

        # The limit holds, and lowering it empties the pool.
        TTP.tracked_tape_pool_limit!(2 * sizeof(TTP_TAG))
        caches = Any[TTP.tracked_tape_take(TTP_TAG) for _ in 1:3]
        foreach(TTP.tracked_tape_give, caches)
        @test TTP.tracked_tape_pool_stats().caches == 2
        TTP.tracked_tape_pool_limit!(sizeof(TTP_TAG))
        @test TTP.tracked_tape_pool_stats().caches == 0
        @test_throws ArgumentError TTP.tracked_tape_pool_limit!(-1)
        # A type a Reverse cache cannot have.
        @test_throws ErrorException TTP.tracked_tape_take(NTuple{2, Any})
        @test_throws ErrorException TTP.tracked_tape_take(Vector{Float64})
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

mutable struct TTPBuffers
    scratch::Vector{Float64}
    out::Vector{Vector{Float64}}
end

# Fills and reuses one vector per row; the reverse sweep reads per-row caches of references.
# With `stop > 0` it throws at that row.
function ttp_nested!(cache, u, rows, stop = 0)
    for i in CartesianIndices(axes(rows))
        i[1] == stop && throw(ArgumentError("row $stop"))
        row = Base.Broadcast._broadcast_getindex(rows, i)
        bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(sin, Base.Broadcast.broadcasted(*, u[1], row)))
        value = axes(cache.scratch) == axes(bc) ? Base.Broadcast.materialize!(cache.scratch, bc) : Base.Broadcast.materialize(bc)
        cache.scratch = value
        result = cache.out
        if isassigned(result, i) && axes(result[i]) == axes(value)
            copyto!(result[i], value)
        else
            result[i] = copy(value)
        end
    end
    total = 0.0
    for row in cache.out, x in row
        total += x
    end
    return total
end

function ttp_gradient!(cache, dcache, u, du, rows, stop = 0)
    fill!(du, 0)
    Enzyme.autodiff(ReverseWithPrimal, ttp_nested!, Active, Duplicated(cache, dcache), Duplicated(u, du), Const(rows), Const(stop))
    return nothing
end

ttp_expected(u, rows) = isempty(rows) ? 0.0 : sum(sum(x * cos(u[1] * x) for x in row) for row in rows)

ttp_rows(lengths) = [collect(range(0.2; step = 0.1, length = n)) for n in lengths]

function ttp_buffers(rows)
    cache = TTPBuffers(zeros(3), map(zero, rows))
    return cache, Enzyme.make_zero(cache)
end

# The bytes a gradient allocates once it has run twice.
function ttp_bytes(rows)
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_buffers(rows)
    ttp_gradient!(cache, dcache, u, du, rows)
    ttp_gradient!(cache, dcache, u, du, rows)
    bytes = @allocated ttp_gradient!(cache, dcache, u, du, rows)
    return bytes, du[1] ≈ ttp_expected(u, rows)
end

@testset "A gradient over reused buffers takes its caches from the pool" begin
    for lengths in ([3, 3, 3, 3], [2, 3, 2, 3], [3], Int[], fill(5, 100), fill(3, 1000))
        rows = ttp_rows(lengths)
        u = [0.7]
        du = zero(u)
        for gc in (false, true)
            cache, dcache = ttp_buffers(rows)
            ttp_gradient!(cache, dcache, u, du, rows)
            gc && GC.gc()
            ttp_gradient!(cache, dcache, u, du, rows)
            @test du[1] ≈ ttp_expected(u, rows)
        end
    end
    @test TTP.tracked_tape_pool_stats().caches > 0

    # Every cache comes from the pool once the gradient has run, also those with more slots
    # than a type tag is built from on the stack (`NTUPLE_TYPE_STACK_SIZE`).
    for n in (4, 128, 1000)
        bytes, right = ttp_bytes(ttp_rows(fill(3, n)))
        @test right
        @test bytes == 0
    end

    # Without the pool the caches are allocated, and the gradient is the same.
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        bytes, right = ttp_bytes(ttp_rows(fill(3, 128)))
        @test right
        @test bytes >= 128 * sizeof(Ptr{Cvoid})
        @test TTP.tracked_tape_pool_stats().caches == 0
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

@testset "A gradient that throws leaves the pool usable" begin
    rows = ttp_rows(fill(3, 64))
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_buffers(rows)
    for stop in (1, 2, 40)
        @test_throws ArgumentError ttp_gradient!(cache, dcache, u, du, rows, stop)
        cache, dcache = ttp_buffers(rows)
        ttp_gradient!(cache, dcache, u, du, rows)
        @test du[1] ≈ ttp_expected(u, rows)
    end
end

@testset "Gradients on several threads share the pool" begin
    rows = ttp_rows(fill(3, 200))
    expected = [ttp_expected([0.1k], rows) for k in 1:8]
    results = zeros(8, 20)
    @sync for k in 1:8
        Threads.@spawn begin
            u = [0.1k]
            du = zero(u)
            cache, dcache = ttp_buffers(rows)
            for j in 1:20
                ttp_gradient!(cache, dcache, u, du, rows)
                results[k, j] = du[1]
                j % 5 == 0 && GC.gc(false)
            end
        end
    end
    for k in 1:8
        @test all(≈(expected[k]), results[k, :])
    end
end

@testset "A split derivative keeps its caches" begin
    rows = ttp_rows(fill(3, 100))
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_buffers(rows)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(ttp_nested!)}, Active,
        Duplicated{TTPBuffers}, Duplicated{Vector{Float64}}, Const{Vector{Vector{Float64}}}, Const{Int},
    )
    previous = TTP.tracked_tape_pool_limit!(0)
    TTP.tracked_tape_pool_limit!(previous)
    for _ in 1:3
        fill!(du, 0)
        tape, primal, _ = forward(Const(ttp_nested!), Duplicated(cache, dcache), Duplicated(u, du), Const(rows), Const(0))
        GC.gc()
        reverse(Const(ttp_nested!), Duplicated(cache, dcache), Duplicated(u, du), Const(rows), Const(0), 1.0, tape)
        @test primal ≈ sum(sum(sin(u[1] * x) for x in row) for row in rows)
        @test du[1] ≈ ttp_expected(u, rows)
    end
    @test TTP.tracked_tape_pool_stats().caches == 0
end

@testset "Forward over Reverse differentiates a derivative without the pool" begin
    rows = ttp_rows(fill(3, 100))
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_buffers(rows)
    # The derivative alone takes its caches from the pool, and gives them back.
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        TTP.tracked_tape_pool_limit!(previous)
        ttp_gradient!(cache, dcache, u, du, rows)
        @test du[1] ≈ ttp_expected(u, rows)
        @test TTP.tracked_tape_pool_stats().caches > 0
        # The same derivative, differentiated again, keeps its caches.
        TTP.tracked_tape_pool_limit!(0)
        TTP.tracked_tape_pool_limit!(previous)
        ddu = zero(u)
        autodiff(
            Forward, Const(ttp_gradient!), Const, Duplicated(cache, Enzyme.make_zero(cache)),
            Duplicated(dcache, Enzyme.make_zero(dcache)), Duplicated(u, [1.0]), Duplicated(du, ddu),
            Const(rows), Const(0),
        )
        @test TTP.tracked_tape_pool_stats().caches == 0
        @test du[1] ≈ ttp_expected(u, rows)
        @test ddu[1] ≈ -sum(sum(x^2 * sin(u[1] * x) for x in row) for row in rows)
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

@testset "A derivative's report names a pooled cache as an allocation" begin
    rows = ttp_rows(fill(3, 128))
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_buffers(rows)
    report = Enzyme.derivative_report() do
        ttp_gradient!(cache, dcache, u, du, rows)
    end
    findings = [f for d in report.derivatives if d.findings !== nothing for f in d.findings]
    @test any(f -> f.kind === :gc_allocation && f.callee == TTP.TRACKED_TAPE_TAKE, findings)
    @test !any(f -> f.callee == "julia.enzyme.tracked_tape_free", findings)
end
