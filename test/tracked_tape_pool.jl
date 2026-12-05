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
        # Each cache is passed to a call outside `@test`: since Julia 1.13 `@test f(cache)`
        # copies its arguments into a tuple, where a cache whose first slot is empty reads as
        # undefined.
        a = TTP.tracked_tape_take(TTP_TAG)
        @test typeof(a) === TTP_TAG
        no_slot_held = ttp_empty(a)
        @test no_slot_held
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
        no_slot_held = ttp_empty(TTP.tracked_tape_take(TTP_TAG))
        @test no_slot_held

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

# A cache that holds the tape of a call per iteration: Enzyme stores each tape whole and gives
# the write barrier each reference in it. `barrier` lists what the barrier after the store
# names, `parent` its parent, and `guards` the instructions before it that compute what it names.
const TTP_TYPED_POINTERS = TTP.LLVM.version() < v"17"
ttp_pointer(pointee, space = 0) =
    (TTP_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (TTP_TYPED_POINTERS ? "*" : "")
const TTP_OBJECT = ttp_pointer("{}", 10)
const TTP_ROW = "{ $TTP_OBJECT, i64, $TTP_OBJECT }"

function ttp_row_module(; value = "%value = call $TTP_ROW @callee()", barrier = ["%a", "%b"], parent = "%tape", guards = "")
    task = ttp_pointer(ttp_pointer("{}"))
    slots = TTP_TYPED_POINTERS ? "%slots = bitcast $TTP_OBJECT %tape to $(ttp_pointer(TTP_ROW, 10))" :
        "%slots = getelementptr i8, $TTP_OBJECT %tape, i64 0"
    names = join(("$TTP_OBJECT $name" for name in barrier), ", ")
    return """
    declare $TTP_OBJECT @julia.gc_alloc_obj($task, i64, $TTP_OBJECT)
    declare void @julia.write_barrier($TTP_OBJECT, ...)
    declare $TTP_ROW @callee()
    declare $TTP_OBJECT @object()
    @nothing = external addrspace(10) global {}

    define void @sweep($task %task, i64 %n, $TTP_OBJECT %tag, $TTP_OBJECT %other) {
    entry:
      %bytes = mul i64 %n, 24
      %tape = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($task %task, i64 %bytes, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      $slots
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %next, %loop ]
      %x = call $TTP_OBJECT @object()
      $value
      %slot = getelementptr inbounds $TTP_ROW, $(ttp_pointer(TTP_ROW, 10)) %slots, i64 %i
      store $TTP_ROW %value, $(ttp_pointer(TTP_ROW, 10)) %slot
      %a = extractvalue $TTP_ROW %value, 0
      %b = extractvalue $TTP_ROW %value, 2
      $guards
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT $parent$(isempty(barrier) ? "" : ", ")$names)
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %exit, label %loop
    exit:
      ret void
    }
    !0 = distinct !{}
    """
end

# Whether the pool may give the derivative the cache of `ir`.
function ttp_row_poolable(ir::String)
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.LLVM.verify(mod)
            f = mod.functions["sweep"]
            tape = collect(TTP.LLVM.instructions(first(TTP.LLVM.blocks(f))))[2]
            return TTP.poolable_tape(tape) && TTP.pooled_tape_uses(tape, Set{TTP.LLVM.Value}())
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

@testset "A cache of whole tapes is pooled only with a barrier for each reference" begin
    @test ttp_row_poolable(ttp_row_module())
    # A reference without a barrier, or a barrier for another object.
    @test !ttp_row_poolable(ttp_row_module(barrier = ["%a"]))
    @test !ttp_row_poolable(ttp_row_module(barrier = ["%b"]))
    @test !ttp_row_poolable(ttp_row_module(parent = "%other"))
    # A tape built member by member: each reference stored is named, or is a constant.
    built = "%v0 = insertvalue $TTP_ROW undef, $TTP_OBJECT %x, 0\n  %value = insertvalue $TTP_ROW %v0, i64 %i, 1"
    @test ttp_row_poolable(ttp_row_module(value = built, barrier = ["%x"]))
    @test !ttp_row_poolable(ttp_row_module(value = built, barrier = String[]))
    built = "%v0 = insertvalue $TTP_ROW undef, $TTP_OBJECT %x, 0\n  %value = insertvalue $TTP_ROW %v0, $TTP_OBJECT %x, 2"
    @test ttp_row_poolable(ttp_row_module(value = built, barrier = ["%x"]))
    built = "%value = insertvalue $TTP_ROW zeroinitializer, i64 %i, 1"
    @test ttp_row_poolable(ttp_row_module(value = built, barrier = String[]))
end

# The guard `null_safe_barrier_child!` puts before a barrier: `%g<name>` is `nothing` where
# `%<ref>` is NULL, else `%<ref>`, tested for NULL with `pred`.
function ttp_guard(name, ref; pred = "eq")
    arms = pred == "eq" ? "$TTP_OBJECT @nothing, $TTP_OBJECT %$ref" : "$TTP_OBJECT %$ref, $TTP_OBJECT @nothing"
    return "%n$name = icmp $pred $TTP_OBJECT %$ref, null\n  %g$name = select i1 %n$name, $arms"
end

@testset "A barrier names a reference that may be NULL through its guard" begin
    for pred in ("eq", "ne")
        guards = ttp_guard("a", "a"; pred) * "\n  " * ttp_guard("b", "b"; pred)
        @test ttp_row_poolable(ttp_row_module(; guards, barrier = ["%ga", "%gb"]))
    end
    # A guard of another reference names that one.
    guards = ttp_guard("a", "b") * "\n  " * ttp_guard("b", "b")
    @test !ttp_row_poolable(ttp_row_module(; guards, barrier = ["%ga", "%gb"]))
    # A select between two references names neither.
    guards = "%ga = select i1 true, $TTP_OBJECT %a, $TTP_OBJECT %b"
    @test !ttp_row_poolable(ttp_row_module(; guards, barrier = ["%ga", "%b"]))
end

mutable struct TTPBuffers
    scratch::Vector{Float64}
    out::Vector{Vector{Float64}}
end

# Two collections, which leave the caches a forward sweep has allocated so far old and marked.
@noinline ttp_collect() = (GC.gc(false); GC.gc(false); nothing)
Enzyme.EnzymeRules.inactive(::typeof(ttp_collect)) = nothing

# Fills and reuses one vector per row; the reverse sweep reads per-row caches of references.
# With `stop > 0` it throws at that row, and with `collect` it collects at the first row.
function ttp_nested!(cache, u, rows, stop = 0, collect = false)
    for i in CartesianIndices(axes(rows))
        i[1] == stop && throw(ArgumentError("row $stop"))
        collect && i[1] == 1 && ttp_collect()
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

# Buffers whose result array holds no vector yet: every slot is `#undef`.
ttp_undef_buffers(n) =
    (TTPBuffers(zeros(3), Vector{Vector{Float64}}(undef, n)), TTPBuffers(zeros(3), Vector{Vector{Float64}}(undef, n)))

@testset "A cache that holds #undef slots is safe once it is old" begin
    # The forward sweep reads each `#undef` slot (`isassigned`), and its caches keep the NULL it
    # read. The write barrier after each store into an old and marked cache reads the tag of
    # what it names, which must not be NULL. A cache from the pool is old and marked after two
    # collections (snag `tracked-tape-poo-df6ade14`, where this crashed).
    for n in (4, 128)
        rows = ttp_rows(fill(3, n))
        u = [0.7]
        du = zero(u)
        for _ in 1:3
            cache, dcache = ttp_undef_buffers(n)
            ttp_gradient!(cache, dcache, u, du, rows)
            @test du[1] ≈ ttp_expected(u, rows)
            GC.gc(false)
            GC.gc(false)
        end
    end
    @test TTP.tracked_tape_pool_stats().caches > 0

    # So is a new cache after two collections in its forward sweep, without the pool.
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        for n in (4, 128)
            rows = ttp_rows(fill(3, n))
            u = [0.7]
            du = zero(u)
            cache, dcache = ttp_undef_buffers(n)
            Enzyme.autodiff(ReverseWithPrimal, ttp_nested!, Active, Duplicated(cache, dcache), Duplicated(u, du), Const(rows), Const(0), Const(true))
            @test du[1] ≈ ttp_expected(u, rows)
        end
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
