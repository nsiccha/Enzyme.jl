using Enzyme, Test

# A Reverse cache of Julia references is a Julia object with one slot per iteration. Where a
# combined Reverse derivative reads it for the last time, the derivative gives it back, emptied,
# to a pool, and the next derivative that needs a cache of that type takes it instead of
# allocating one (repair `tracked_tape_pool`). The pool is the workspace that the gradient call
# borrowed (repair `tape_workspaces`).

const TTP = Enzyme.Compiler
const TTP_TAG = NTuple{200, TTP.AnonymousStruct(Tuple{Any})}

# The running task keeps a workspace, as it does after the first call of a split derivative, so
# that the pool's entry points act here as they do inside a derivative.
ttp_keep() = TTP.tape_scope_enter(Ptr{UInt}(C_NULL))

# The running task gives the workspace up, as its next derivative with an extent would.
function ttp_give_up()
    ws = TTP.tape_workspace()
    ws === nothing || @atomic ws.owner = nothing
    return nothing
end

# A cache is handled here only as an untyped object, as the derivative handles it: compiled Julia
# code may copy a value it knows to be an `NTuple`, and so load the empty slots, and takes
# `isdefined` of a tuple's field to be true.

# Whether no slot of `cache` holds a reference.
function ttp_empty(@nospecialize(cache))
    words = Core.sizeof(cache) ÷ sizeof(UInt)
    return GC.@preserve cache all(i -> unsafe_load(Ptr{UInt}(TTP.tracked_tape_address(cache)), i) == 0, 1:words)
end

# Whether `cache`, which is in the pool, holds nothing but the mark of a pooled cache, its first
# word.
function ttp_pooled_empty(@nospecialize(cache))
    words = Core.sizeof(cache) ÷ sizeof(UInt)
    mark = TTP.tracked_tape_address(TTP.TRACKED_TAPE_POOLED)
    return GC.@preserve cache begin
        address = Ptr{UInt}(TTP.tracked_tape_address(cache))
        unsafe_load(address) == mark && all(i -> unsafe_load(address, i) == 0, 2:words)
    end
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
    return held, filled && ttp_pooled_empty(cache)
end

# The bytes a cache that the pool does not have costs, beyond the new cache itself.
function ttp_miss_bytes(tag)
    TTP.tracked_tape_take(tag)
    return (@allocated TTP.tracked_tape_take(tag)) - (@allocated ccall(:jl_new_struct_uninit, Any, (Any,), tag))
end

@testset "The pool of Reverse caches of Julia references" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        @test previous > 0
        @test TTP.tracked_tape_pool_stats() == (; caches = 0, bytes = 0, limit = 0)
        TTP.tracked_tape_pool_limit!(1 << 20)
        # A task in no derivative has no workspace: what it gives back is left to the GC.
        ttp_give_up()
        TTP.tracked_tape_give(TTP.tracked_tape_take(TTP_TAG))
        @test TTP.tracked_tape_pool_stats().caches == 0
        ttp_keep()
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
        # A cache the pool does not have costs no more than a new one, also of a type whose
        # size is boxed (more than 512 bytes).
        TTP.tracked_tape_pool_limit!(0)
        @test sizeof(TTP_TAG) > 512
        @test ttp_miss_bytes(TTP_TAG) == 0
        # A type a Reverse cache cannot have.
        @test_throws ErrorException TTP.tracked_tape_take(NTuple{2, Any})
        @test_throws ErrorException TTP.tracked_tape_take(Vector{Float64})
    finally
        TTP.tracked_tape_pool_limit!(previous)
        ttp_give_up()
    end
end

# A plate whose body runs once keeps each reference of its body in a cache of its own, so one
# gradient can take and give back a hundred caches of a few types (repair `cheap_tracked_tape_pool`).
struct TTPSlot{I}
    x::Any
end

# Where each of `caches` lives. A comprehension over the caches would call code compiled for
# their types, which may load the empty slots.
function ttp_addresses(caches::Vector{Any})
    addresses = zeros(UInt, length(caches))
    for i in eachindex(caches)
        addresses[i] = TTP.tracked_tape_address(caches[i])
    end
    return addresses
end

function ttp_all_empty(caches::Vector{Any})
    for i in eachindex(caches)
        ttp_empty(caches[i]) || return false
    end
    return true
end

@testset "The pool tells many types and many caches apart" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        TTP.tracked_tape_pool_limit!(1 << 20)
        ttp_keep()
        # More types than the pool's table has room for at first.
        tags = Any[NTuple{n, TTPSlot{i}} for i in 1:100 for n in 1:2]
        caches = Any[TTP.tracked_tape_take(tag) for tag in tags]
        @test all(typeof(caches[i]) === tags[i] for i in eachindex(tags))
        foreach(TTP.tracked_tape_give, caches)
        @test TTP.tracked_tape_pool_stats().caches == length(tags)
        @test TTP.tracked_tape_pool_stats().bytes == sum(sizeof, tags)
        addresses = ttp_addresses(caches)
        again = Any[TTP.tracked_tape_take(tag) for tag in tags]
        @test ttp_addresses(again) == addresses
        @test TTP.tracked_tape_pool_stats().caches == 0

        # Many caches of one type at once: each is handed out to one taker.
        TTP.tracked_tape_pool_limit!(0)
        TTP.tracked_tape_pool_limit!(1 << 20)
        tag = NTuple{1, TTPSlot{0}}
        caches = Any[TTP.tracked_tape_take(tag) for _ in 1:79]
        addresses = sort!(ttp_addresses(caches))
        @test allunique(addresses)
        foreach(TTP.tracked_tape_give, caches)
        foreach(TTP.tracked_tape_give, caches)
        @test TTP.tracked_tape_pool_stats().caches == 79
        again = Any[TTP.tracked_tape_take(tag) for _ in 1:79]
        @test sort!(ttp_addresses(again)) == addresses
        @test ttp_all_empty(again)
    finally
        TTP.tracked_tape_pool_limit!(previous)
        ttp_give_up()
    end
end

# Take `n` caches, write `id` into each, and count those that hold something else afterwards.
# The caches hold addresses no GC may follow, so they are emptied before anything can run it.
function ttp_exclusive(tag, id::UInt, rounds::Int)
    shared = 0
    caches = Vector{Any}(nothing, 8)
    for _ in 1:rounds
        for i in eachindex(caches)
            caches[i] = TTP.tracked_tape_take(tag)
        end
        for cache in caches
            GC.@preserve cache begin
                slot = Ptr{UInt}(TTP.tracked_tape_address(cache)) + sizeof(UInt)
                shared += unsafe_load(slot) != 0
                unsafe_store!(slot, id)
            end
        end
        for cache in caches
            GC.@preserve cache begin
                slot = Ptr{UInt}(TTP.tracked_tape_address(cache)) + sizeof(UInt)
                shared += unsafe_load(slot) != id
                unsafe_store!(slot, UInt(0))
            end
        end
        foreach(TTP.tracked_tape_give, caches)
    end
    return shared
end

# As `ttp_exclusive` for each of `tags`, on a task that keeps a workspace meanwhile.
function ttp_exclusive_task(tags, id::UInt, rounds::Int)
    ttp_keep()
    shared = 0
    for tag in tags
        shared += ttp_exclusive(tag, id, rounds)
    end
    ttp_give_up()
    return shared
end

@testset "Derivatives on several tasks share no cache" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        TTP.tracked_tape_pool_limit!(1 << 20)
        tags = Any[NTuple{n, TTPSlot{-1}} for n in 2:4]
        shared = zeros(Int, 4)
        GC.gc()
        enabled = GC.enable(false)
        try
            @sync for id in eachindex(shared)
                Threads.@spawn shared[id] = ttp_exclusive_task(tags, UInt(id), 2000)
            end
        finally
            GC.enable(enabled)
        end
        @test shared == zeros(Int, 4)
        @test 8 * length(tags) <= TTP.tracked_tape_pool_stats().caches
        @test TTP.tracked_tape_pool_stats().bytes <= 1 << 20
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

ttp_take(tag, n) = Any[TTP.tracked_tape_take(tag) for _ in 1:n]
ttp_give(caches) = foreach(TTP.tracked_tape_give, caches)

# `f()` on another task of this thread, which keeps a workspace meanwhile.
function ttp_on_task(f)
    task = @async begin
        ttp_keep()
        try
            f()
        finally
            ttp_give_up()
        end
    end
    return fetch(task)
end

# What a task finds in the workspace `expected`, which the thread used last: whether it gets
# that one, and whether 8 caches it takes are those at `addresses` and all the pool held.
function ttp_found(expected, addresses)
    TTP.tape_workspace() === expected || return false
    again = ttp_take(TTP_TAG, 8)
    same = sort!(ttp_addresses(again)) == addresses && TTP.tracked_tape_pool_stats().caches == 0
    ttp_give(again)
    return same
end

function ttp_give_new(n)
    ttp_give(Any[ccall(:jl_new_struct_uninit, Any, (Any,), TTP_TAG) for _ in 1:n])
    return TTP.tape_workspace()
end

# Each gradient call borrows a workspace, which keeps the caches given back to it, so that
# gradients on several tasks share nothing they would wait for. The next call on the thread
# borrows the workspace the last one gave up, and the limit is one for all of them.
@testset "The workspaces of the pool share one limit" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        limit = 8 * sizeof(TTP_TAG)
        TTP.tracked_tape_pool_limit!(limit)
        ttp_give_up()
        ttp_keep()
        mine = TTP.tape_workspace()
        caches = ttp_take(TTP_TAG, 8)
        addresses = sort!(ttp_addresses(caches))
        ttp_give(caches)
        @test TTP.tracked_tape_pool_stats() == (; caches = 8, bytes = limit, limit)
        # The next tasks to borrow the workspace find what the last one gave back.
        ttp_give_up()
        for _ in 1:3
            @test ttp_on_task(() -> ttp_found(mine, addresses))
            @test TTP.tracked_tape_pool_stats().caches == 8
        end
        # A task that runs beside its owner has another workspace, for which the pool is full
        # too. (A workspace is compared outside `@test`, which would print it with its caches.)
        ttp_keep()
        same = TTP.tape_workspace() === mine
        @test same
        theirs = ttp_on_task(() -> ttp_give_new(1))
        other = theirs !== mine
        @test other
        @test TTP.tracked_tape_pool_stats().caches == 8
        # What a workspace set aside and no longer holds, another may keep once its owner has
        # given it up. The thread looks first at the workspace it used last: that of the other
        # task, as long as this one does not look its own up.
        held = ttp_take(TTP_TAG, 4)
        same = ttp_on_task(() -> ttp_give_new(4)) === theirs
        @test same
        @test TTP.tracked_tape_pool_stats().caches == 4
        @atomic mine.owner = nothing
        same = ttp_on_task(() -> ttp_give_new(4)) === theirs
        @test same
        @test TTP.tracked_tape_pool_stats() == (; caches = 8, bytes = limit, limit)
        @test length(held) == 4
        # Lowering the limit empties every workspace.
        TTP.tracked_tape_pool_limit!(sizeof(TTP_TAG))
        @test TTP.tracked_tape_pool_stats().caches == 0
    finally
        TTP.tracked_tape_pool_limit!(previous)
        ttp_give_up()
    end
end

# The same as "A block given back to a nearly full pool is kept or freed" in test/tape_pool.jl.
@testset "A cache given back to a nearly full pool is kept or dropped" begin
    pool = TTP.tracked_tape_pool
    # Empties every workspace, so that the one here holds everything the pool has set aside.
    previous = TTP.tracked_tape_pool_limit!(0)
    cache = only(ttp_take(TTP_TAG, 1))
    kind = TTP.tracked_tape_kind((@atomic pool.table), TTP.tracked_tape_address(TTP_TAG))
    size = kind.size
    ws = TTP.TapeWorkspace()
    try
        outcomes = map(Iterators.product(0:8:(size - 1), 0:8:(2size))) do (unused, left)
            ws.tape_quota = unused
            @atomic pool.reserved = unused
            @atomic pool.limit = unused + left
            outcome = nothing
            for _ in 1:1000
                TTP.push_tracked_tape!(ws, kind, cache) && (outcome = true; break)
                TTP.make_tracked_tape_room!(pool, ws, kind) || (outcome = false; break)
            end
            books = (@atomic pool.reserved) == ws.tape_quota <= (@atomic pool.limit)
            TTP.release_tracked_tapes!(pool, ws)
            return books && outcome === (size <= unused + left) && (@atomic pool.reserved) == 0
        end
        @test all(outcomes)
    finally
        @atomic pool.limit = 0
        TTP.tracked_tape_pool_limit!(previous)
    end
end

# A workspace has no lock, so a finalizer waits for none (the lock of a thread's part once held
# off finalizers, and repair `cheap_tape_shard_lock` made it one that need not). A finalizer
# runs on the task that allocated and uses the workspace of that task, also in the middle of
# making room in it: what an allocation there is for is looked up again after it. A finalizer
# may take a gradient, and so use the pool.
mutable struct TTPFinalized
    given::Base.RefValue{Int}
end
function ttp_finalize(x::TTPFinalized)
    TTP.tracked_tape_give(TTP.tracked_tape_take(TTP_TAG))
    x.given[] += 1
    return nothing
end
@noinline function ttp_finalizers(given, rounds)
    for _ in 1:rounds
        finalizer(ttp_finalize, TTPFinalized(given))
        held = ttp_take(TTP_TAG, 4)
        foreach(TTP.tracked_tape_give, held)
    end
    return nothing
end

@testset "A finalizer may use the pool" begin
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        # Room for two of the four caches, so that each round allocates.
        TTP.tracked_tape_pool_limit!(2 * sizeof(TTP_TAG))
        ttp_keep()
        given = Ref(0)
        for _ in 1:20
            ttp_finalizers(given, 500)
            GC.gc(false)
        end
        GC.gc()
        @test given[] > 0
        @test TTP.tracked_tape_pool_stats().caches <= 2
    finally
        TTP.tracked_tape_pool_limit!(previous)
        ttp_give_up()
    end
end

const TTP_TAKE = Ref{Ptr{Cvoid}}(C_NULL)
const TTP_GIVE = Ref{Ptr{Cvoid}}(C_NULL)
@noinline function ttp_pair(@nospecialize(tag))
    cache = ccall(TTP_TAKE[], Any, (Any,), tag)
    ccall(TTP_GIVE[], Cvoid, (Any,), cache)
    return nothing
end
ttp_pair_bytes(@nospecialize(tag)) = (ttp_pair(tag); ttp_pair(tag); @allocated ttp_pair(tag))

# The shared library that holds the code at `address`, or "" for code compiled in this session.
struct TTPDlInfo
    fname::Ptr{UInt8}
    fbase::Ptr{Cvoid}
    sname::Ptr{UInt8}
    saddr::Ptr{Cvoid}
end
function ttp_library(address::Ptr{Cvoid})
    info = Ref(TTPDlInfo(C_NULL, C_NULL, C_NULL, C_NULL))
    found = ccall(:dladdr, Cint, (Ptr{Cvoid}, Ref{TTPDlInfo}), address, info)
    return found == 0 || info[].fname == C_NULL ? "" : unsafe_string(info[].fname)
end

@testset "The pool's entry points in the JIT" begin
    TTP_TAKE[] = pointer(TTP.JIT.lookup(TTP.TRACKED_TAPE_TAKE))
    TTP_GIVE[] = pointer(TTP.JIT.lookup(TTP.TRACKED_TAPE_GIVE))
    previous = TTP.tracked_tape_pool_limit!(0)
    TTP.tracked_tape_pool_limit!(1 << 20)
    try
        ttp_keep()
        @test ttp_pair_bytes(TTP_TAG) == 0
        @test TTP.tracked_tape_pool_stats().caches == 1
    finally
        TTP.tracked_tape_pool_limit!(previous)
        ttp_give_up()
    end
    # A derivative whose only pooled caches are of this kind borrows its workspace by this name.
    @test pointer(TTP.JIT.lookup(TTP.TAPE_SCOPE_ENTER)) != C_NULL
    # Before Julia 1.12 an entry point that a package image holds calls the pool through
    # `jl_apply_generic`, so these are compiled as Enzyme loads.
    if VERSION < v"1.12-" && Sys.isunix()
        @test ttp_library(TTP_TAKE[]) == ""
        @test ttp_library(TTP_GIVE[]) == ""
        # The same question of a function that a library does hold.
        @test occursin("julia", ttp_library(cglobal(:jl_apply_generic)))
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
            return TTP.poolable_tape(tape) && TTP.pooled_tape_uses(tape)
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

# A cache slot that holds the tape of a call with `n` references, stored whole: the callee's, or
# one built member by member. The barrier after the store names each of them but number `skip`.
function ttp_wide_module(n; built = false, skip = 0)
    row = "{ " * join(fill(TTP_OBJECT, n), ", ") * " }"
    lines = String[]
    if built
        for i in 1:n
            push!(lines, "%x$i = call $TTP_OBJECT @object()")
            push!(lines, "%v$i = insertvalue $row $(i == 1 ? "undef" : "%v$(i - 1)"), $TTP_OBJECT %x$i, $(i - 1)")
        end
    else
        push!(lines, "%v$n = call $row @callee()")
        for i in 1:n
            push!(lines, "%x$i = extractvalue $row %v$n, $(i - 1)")
        end
    end
    names = join(", $TTP_OBJECT %x$i" for i in 1:n if i != skip)
    slot = TTP_TYPED_POINTERS ? "bitcast $TTP_OBJECT %tape to $(ttp_pointer(row, 10))" :
        "getelementptr i8, $TTP_OBJECT %tape, i64 0"
    return """
    declare void @julia.write_barrier($TTP_OBJECT, ...)
    declare $row @callee()
    declare $TTP_OBJECT @object()

    define void @sweep($TTP_OBJECT %tape) {
      $(join(lines, "\n  "))
      %slot = $slot
      store $row %v$n, $(ttp_pointer(row, 10)) %slot
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %tape$names)
      ret void
    }
    """
end

# What `stored_with_barrier` says of the store in `ir`.
function ttp_wide_stored(ir::String)
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.LLVM.verify(mod)
            insts = TTP.LLVM.instructions(first(TTP.LLVM.blocks(mod.functions["sweep"])))
            return TTP.stored_with_barrier(only(i for i in insts if i isa TTP.LLVM.StoreInst))
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

@testset "The tape of a call may hold hundreds of references" begin
    for built in (false, true), n in (64, 65, 139, 500)
        @test ttp_wide_stored(ttp_wide_module(n; built))
        # One reference without a barrier is found wherever it is.
        for skip in (1, n ÷ 2, n)
            @test !ttp_wide_stored(ttp_wide_module(n; built, skip))
        end
    end
    # Too many to check at compile time: the cache stays out of the pool.
    @test !ttp_wide_stored(ttp_wide_module(TTP.TRACKED_TAPE_STORE_REFERENCES + 1))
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

# Caches that pass between loops and functions of a derivative (snag
# `nested-plate-rev-141f5397`). In each module `@sweep` is the derivative.
const TTP_TASK = ttp_pointer(ttp_pointer("{}"))
const TTP_PAIR = "{ $TTP_OBJECT, $TTP_OBJECT }"
const TTP_DECLARATIONS = """
declare $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK, i64, $TTP_OBJECT)
declare void @julia.write_barrier($TTP_OBJECT, ...)
declare void @julia.enzyme.tracked_tape_free($TTP_OBJECT)
declare $TTP_OBJECT @object()
"""

# `%<name>p`, the object `%<name>` as a pointer of type `T` (`ttp_ref`): with typed pointers a
# cast, with opaque pointers the object itself.
ttp_cast(name, T) = TTP_TYPED_POINTERS ? "%$(name)p = bitcast $TTP_OBJECT %$name to $T" : ""
ttp_ref(name) = TTP_TYPED_POINTERS ? "%$(name)p" : "%$name"

# A cache that the outer loop makes on each iteration for its inner loop, and keeps in a cache of
# its own: the reverse sweep releases each inner cache where it loads it from that slot. The
# outer loop stores `%<content>` into its cache, and with `escape` a pointer into that cache
# also goes elsewhere. With typed pointers the outer cache holds the inner one as a pointer to
# its slots, and the barrier names it as an object.
function ttp_nest_module(; content = "inner", escape = false)
    slots = ttp_pointer(TTP_OBJECT, 10)
    slotsp = ttp_pointer(slots, 10)
    return """
    $TTP_DECLARATIONS
    declare void @keep($slotsp)

    define void @sweep($TTP_TASK %task, i64 %n, i64 %m, $TTP_OBJECT %tag, $TTP_OBJECT %innertag) {
    entry:
      %bytes = mul i64 %n, 8
      %outer = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %bytes, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      $(ttp_cast("outer", slotsp))
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %next, %loop ]
      %innerbytes = mul i64 %m, 8
      %inner = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %innerbytes, $TTP_OBJECT %innertag), !enzyme_cache_alloc !0
      $(ttp_cast("inner", slots))
      %x = call $TTP_OBJECT @object()
      store $TTP_OBJECT %x, $slots $(ttp_ref("inner"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %inner, $TTP_OBJECT %x)
      %other = call $TTP_OBJECT @object()
      $(ttp_cast("other", slots))
      %slot = getelementptr inbounds $slots, $slotsp $(ttp_ref("outer")), i64 %i
      store $slots $(ttp_ref(content)), $slotsp %slot
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %outer, $TTP_OBJECT %$content)
      $(escape ? "call void @keep($slotsp %slot)" : "")
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %reverse, label %loop
    reverse:
      %j = phi i64 [ %n, %loop ], [ %prev, %reverse ]
      %prev = sub i64 %j, 1
      %rslot = getelementptr inbounds $slots, $slotsp $(ttp_ref("outer")), i64 %prev
      %held = load $slots, $slotsp %rslot
      %read = load $TTP_OBJECT, $slots %held
      $(TTP_TYPED_POINTERS ? "%heldobj = bitcast $slots %held to $TTP_OBJECT" : "")
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT $(TTP_TYPED_POINTERS ? "%heldobj" : "%held"))
      %first = icmp eq i64 %prev, 0
      br i1 %first, label %exit, label %reverse
    exit:
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %outer)
      ret void
    }
    !0 = distinct !{}
    """
end

# As `ttp_nest_module`, with a slot of the outer cache that holds the inner cache in its first
# field and another object in its second. The reverse sweep releases what it loads from field
# `field`.
function ttp_pair_module(; field = 0)
    pairs = ttp_pointer(TTP_PAIR, 10)
    slot = ttp_pointer(TTP_OBJECT, 10)
    return """
    $TTP_DECLARATIONS

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag, $TTP_OBJECT %innertag) {
    entry:
      %bytes = mul i64 %n, 16
      %outer = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %bytes, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      $(ttp_cast("outer", pairs))
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %next, %loop ]
      %inner = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %innertag), !enzyme_cache_alloc !0
      %x = call $TTP_OBJECT @object()
      %held0 = getelementptr inbounds $TTP_PAIR, $pairs $(ttp_ref("outer")), i64 %i, i32 0
      store $TTP_OBJECT %inner, $slot %held0
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %outer, $TTP_OBJECT %inner)
      %held1 = getelementptr inbounds $TTP_PAIR, $pairs $(ttp_ref("outer")), i64 %i, i32 1
      store $TTP_OBJECT %x, $slot %held1
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %outer, $TTP_OBJECT %x)
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %reverse, label %loop
    reverse:
      %j = phi i64 [ %n, %loop ], [ %prev, %reverse ]
      %prev = sub i64 %j, 1
      %rslot = getelementptr inbounds $TTP_PAIR, $pairs $(ttp_ref("outer")), i64 %prev, i32 $field
      %held = load $TTP_OBJECT, $slot %rslot
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %held)
      %first = icmp eq i64 %prev, 0
      br i1 %first, label %exit, label %reverse
    exit:
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %outer)
      ret void
    }
    !0 = distinct !{}
    """
end

# A cache allocated on either of two paths and written through a phi of both, with the barrier
# after the store on another phi, which takes `right` from the right path.
function ttp_phis_module(; right = "%tb")
    slot = ttp_pointer(TTP_OBJECT, 10)
    return """
    $TTP_DECLARATIONS

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag, i1 %c) {
    entry:
      br i1 %c, label %left, label %right
    left:
      %ta = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      br label %join
    right:
      %tb = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      br label %join
    join:
      %tape = phi $TTP_OBJECT [ %ta, %left ], [ %tb, %right ]
      %parent = phi $TTP_OBJECT [ %ta, %left ], [ $right, %right ]
      %x = call $TTP_OBJECT @object()
      $(ttp_cast("tape", slot))
      store $TTP_OBJECT %x, $slot $(ttp_ref("tape"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %parent, $TTP_OBJECT %x)
      %read = load $TTP_OBJECT, $slot $(ttp_ref("tape"))
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %tape)
      ret void
    }
    !0 = distinct !{}
    """
end

# The attributes of the `role` pass of a shared derivative (`is_defined_shared_callee`).
function ttp_shared_attribute(shared, role)
    shared || return ""
    attrs = "\"$(TTP.SHARED_CALLEE_DEFINED_ATTR)\"=\"$role\""
    # The entire return value of @augmented is the tape read by @reverse.
    if role == "augmented"
        attrs *= " \"$(TTP.SHARED_CALLEE_TAPE_ATTR)\"=\"-1 reverse\""
    end
    return attrs
end

# A derivative that calls the augmented forward pass and the reverse pass of a callee: the
# augmented pass returns two caches in its tape, of which the reverse pass reads and releases the
# first, and never reads the second. `linkage` is that of both passes, `shared` whether they are a
# shared derivative, `taken` whether the derivative also passes the address of the reverse pass
# on, and `release` whether the reverse pass releases the cache it reads. With `frozen` the reverse
# pass reads its tape through a `freeze`. The first member of the tape is `kept`.
function ttp_callee_module(;
        linkage = "private", shared = false, taken = false, release = true, frozen = false,
        kept = "%read",
    )
    slot = ttp_pointer(TTP_OBJECT, 10)
    reverse_type = ttp_pointer("void ($TTP_PAIR)")
    return """
    $TTP_DECLARATIONS
    declare void @keep($reverse_type)

    define $linkage $TTP_PAIR @augmented($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag) $(ttp_shared_attribute(shared, "augmented")) {
    entry:
      %read = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      %unread = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      %x = call $TTP_OBJECT @object()
      $(ttp_cast("read", slot))
      store $TTP_OBJECT %x, $slot $(ttp_ref("read"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %read, $TTP_OBJECT %x)
      %t0 = insertvalue $TTP_PAIR undef, $TTP_OBJECT $kept, 0
      %t1 = insertvalue $TTP_PAIR %t0, $TTP_OBJECT %unread, 1
      ret $TTP_PAIR %t1
    }

    define $linkage void @reverse($TTP_PAIR %tape) $(ttp_shared_attribute(shared, "gradient")) {
    entry:
      $(frozen ? "%frozen = freeze $TTP_PAIR %tape" : "")
      %member = extractvalue $TTP_PAIR $(frozen ? "%frozen" : "%tape"), 0
      $(ttp_cast("member", slot))
      %x = load $TTP_OBJECT, $slot $(ttp_ref("member"))
      $(release ? "call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %member)" : "")
      ret void
    }

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag) {
    entry:
      %tape = call $TTP_PAIR @augmented($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag)
      call void @reverse($TTP_PAIR %tape)
      $(taken ? "call void @keep($reverse_type @reverse)" : "")
      ret void
    }
    !0 = distinct !{}
    """
end

# The allocation of the cache named `name` in `mod`.
function ttp_tape(mod, name)
    for f in TTP.LLVM.functions(mod), bb in TTP.LLVM.blocks(f), inst in TTP.LLVM.instructions(bb)
        TTP.tape_allocation(inst) && TTP.LLVM.name(inst) == name && return inst
    end
    return error("no cache $name")
end

# The number of calls in `mod` of the function named `name`.
function ttp_calls(mod, name)
    n = 0
    for f in TTP.LLVM.functions(mod), bb in TTP.LLVM.blocks(f), inst in TTP.LLVM.instructions(bb)
        inst isa TTP.LLVM.CallInst || continue
        fn = inst.called_operand
        fn isa TTP.LLVM.Function && TTP.LLVM.name(fn) == name && (n += 1)
    end
    return n
end

# The names of the caches the first release in the function `fn` of `ir` may give back, or
# `nothing`, and whether the pool may take each cache named in `poolable`.
function ttp_released(ir::String; fn = "sweep", poolable = String[])
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.LLVM.verify(mod)
            release = nothing
            for bb in TTP.LLVM.blocks(mod.functions[fn]), inst in TTP.LLVM.instructions(bb)
                if release === nothing && inst isa TTP.LLVM.CallInst && TTP.is_tracked_tape_free(inst)
                    release = inst
                end
            end
            tapes = TTP.released_tapes(release.arguments[1])
            names = tapes === nothing ? nothing : sort!([TTP.LLVM.name(t) for t in tapes])
            return names, [TTP.pooled_tape_uses(ttp_tape(mod, name)) for name in poolable]
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

# How many caches of `ir` the pool takes, and how many releases give one back
# (`use_tracked_tape_pool!`).
function ttp_pool_calls(ir::String)
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.mark_tracked_tape_pool!(mod, "enzyme_tracked_tape_pool")
            TTP.use_tracked_tape_pool!(mod)
            TTP.LLVM.verify(mod)
            return ttp_calls(mod, TTP.TRACKED_TAPE_TAKE), ttp_calls(mod, TTP.TRACKED_TAPE_GIVE)
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

# A release of an object of unknown origin, loaded from what `@slots` returns, which reaches the
# release through a phi of two edges. With `cast`, one edge passes the object itself and the
# other a pointer into it, so erasing that pointer queues the object a second time; without, both
# edges pass the object itself.
function ttp_lookup_module(; cast = false)
    slot = ttp_pointer(TTP_OBJECT)
    into = cast ? "%into = getelementptr i8, $TTP_OBJECT %held, i64 0" : ""
    other = cast ? "%into" : "%held"
    if cast && TTP_TYPED_POINTERS
        into = "%into = bitcast $TTP_OBJECT %held to $(ttp_pointer("i8", 10))\n  " *
            "%intoobj = bitcast $(ttp_pointer("i8", 10)) %into to $TTP_OBJECT"
        other = "%intoobj"
    end
    return """
    $TTP_DECLARATIONS
    declare $slot @slots()

    define void @sweep(i1 %c) {
    entry:
      %slots = call $slot @slots()
      %held = load $TTP_OBJECT, $slot %slots
      $into
      br i1 %c, label %left, label %right
    left:
      br label %join
    right:
      br label %join
    join:
      %either = phi $TTP_OBJECT [ %held, %left ], [ $other, %right ]
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %either)
      ret void
    }
    """
end

# The instructions of `@sweep` in `ir` left after `keep_unpooled_tapes!`.
function ttp_kept_lookups(ir::String)
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.LLVM.verify(mod)
            f = mod.functions["sweep"]
            TTP.keep_unpooled_tapes!(f)
            TTP.LLVM.verify(mod)
            return [
                TTP.LLVM.opcode(inst) for bb in TTP.LLVM.blocks(f)
                    for inst in TTP.LLVM.instructions(bb)
            ]
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

@testset "A release the pool does not take goes with each lookup only it used" begin
    # snag `rkppl-suite-juli-b723d9d5`: the object reached the list of lookups to erase twice,
    # and the second visit read the operands of an instruction already erased.
    for cast in (false, true)
        kept = ttp_kept_lookups(ttp_lookup_module(; cast))
        # What is left: the call that gave the slot, which may have effects, and the branches.
        @test kept == [
            TTP.LLVM.API.LLVMCall, TTP.LLVM.API.LLVMBr, TTP.LLVM.API.LLVMBr,
            TTP.LLVM.API.LLVMBr, TTP.LLVM.API.LLVMRet,
        ]
    end
end

@testset "The cache of an inner loop, kept in a cache of the outer loop, is pooled" begin
    @test ttp_released(ttp_nest_module(); poolable = ["inner", "outer"]) == (["inner"], [true, true])
    @test ttp_pool_calls(ttp_nest_module()) == (2, 2)
    # The outer cache holds another object too, which the reverse sweep may load.
    @test ttp_released(ttp_nest_module(content = "other"))[1] === nothing
    @test ttp_pool_calls(ttp_nest_module(content = "other")) == (1, 1)
    # A pointer into the outer cache goes elsewhere, and may be written through.
    @test ttp_released(ttp_nest_module(escape = true))[1] === nothing
    @test ttp_pool_calls(ttp_nest_module(escape = true)) == (0, 0)
end

@testset "A load from one field of a slot is what was stored into that field" begin
    @test ttp_released(ttp_pair_module(field = 0); poolable = ["inner"]) == (["inner"], [true])
    @test ttp_pool_calls(ttp_pair_module(field = 0)) == (2, 2)
    @test ttp_released(ttp_pair_module(field = 1))[1] === nothing
    @test ttp_pool_calls(ttp_pair_module(field = 1)) == (1, 1)
end

@testset "A barrier on a phi of the caches a store writes through another phi" begin
    @test ttp_released(ttp_phis_module(); poolable = ["ta", "tb"]) == (["ta", "tb"], [true, true])
    @test ttp_pool_calls(ttp_phis_module()) == (2, 1)
    # On the right path the barrier names another object.
    @test ttp_released(ttp_phis_module(right = "%tag"); poolable = ["ta", "tb"])[2] == [false, false]
    @test ttp_pool_calls(ttp_phis_module(right = "%tag")) == (0, 0)
end

# LLVM can move a barrier's NULL guard to each predecessor of the store. Its child and
# the stored reference then meet in separate phis, possibly with different operand orders.
function ttp_guarded_module(; right = "y", swapped = false, guarded_parent = false)
    slot = ttp_pointer(TTP_OBJECT, 10)
    stored, child = swapped ? ("%guarded", "%raw") : ("%raw", "%guarded")
    parent = guarded_parent ? "%gparent" : "%tape"
    return """
    $TTP_DECLARATIONS
    @nothing = external addrspace(10) global {}

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag, i1 %c) {
    entry:
      %tape = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      $(ttp_cast("tape", slot))
      $(ttp_guard("parent", "tape"))
      br i1 %c, label %left, label %right
    left:
      %x = call $TTP_OBJECT @object()
      $(ttp_guard("left", "x"))
      br label %join
    right:
      %y = call $TTP_OBJECT @object()
      $(ttp_guard("right", right; pred = "ne"))
      br label %join
    join:
      %raw = phi $TTP_OBJECT [ %x, %left ], [ %y, %right ]
      %guarded = phi $TTP_OBJECT [ %gright, %right ], [ %gleft, %left ]
      store $TTP_OBJECT $stored, $slot $(ttp_ref("tape"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT $parent, $TTP_OBJECT $child)
      %read = load $TTP_OBJECT, $slot $(ttp_ref("tape"))
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %tape)
      ret void
    }
    !0 = distinct !{}
    """
end

@testset "A barrier guards each incoming reference of a phi" begin
    @test ttp_pool_calls(ttp_guarded_module()) == (1, 1)
    @test ttp_pool_calls(ttp_guarded_module(right = "tag")) == (0, 0)
    # Only the barrier child may substitute a constant for NULL.
    @test ttp_pool_calls(ttp_guarded_module(swapped = true)) == (0, 0)
    @test ttp_pool_calls(ttp_guarded_module(guarded_parent = true)) == (0, 0)
end

# A record and its guarded members leave a loop through separate phis. Each phi forwards
# one value unless the right edge supplies another record or a different barrier child.
function ttp_forwarded_row(; right = "row", second = "gb")
    slots = ttp_pointer(TTP_ROW, 10)
    return """
    $TTP_DECLARATIONS
    declare $TTP_ROW @record()
    @nothing = external addrspace(10) global {}

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag, i1 %c) {
    entry:
      %tape = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      $(ttp_cast("tape", slots))
      %row = call $TTP_ROW @record()
      %other = call $TTP_ROW @record()
      %a = extractvalue $TTP_ROW %row, 0
      %b = extractvalue $TTP_ROW %row, 2
      $(ttp_guard("a", "a"))
      $(ttp_guard("b", "b"))
      br i1 %c, label %left, label %right
    left:
      br label %join
    right:
      br label %join
    join:
      %stored = phi $TTP_ROW [ %row, %left ], [ %$right, %right ]
      %first = phi $TTP_OBJECT [ %ga, %left ], [ %ga, %right ]
      %second = phi $TTP_OBJECT [ %$second, %right ], [ %gb, %left ]
      store $TTP_ROW %stored, $slots $(ttp_ref("tape"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %tape, $TTP_OBJECT %first, $TTP_OBJECT %second)
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %tape)
      ret void
    }
    !0 = distinct !{}
    """
end

@testset "A barrier names each reference of a forwarded record" begin
    @test ttp_pool_calls(ttp_forwarded_row()) == (1, 1)
    @test ttp_pool_calls(ttp_forwarded_row(right = "other")) == (0, 0)
    @test ttp_pool_calls(ttp_forwarded_row(second = "ga")) == (0, 0)
end

@testset "The caches a callee's tape holds are pooled when the derivative alone calls it" begin
    for (linkage, shared) in (("private", false), ("internal", false), ("", true))
        ir = ttp_callee_module(; linkage, shared)
        @test ttp_released(ir; fn = "reverse", poolable = ["read", "unread"]) == (["read"], [true, true])
        # The reverse pass releases the cache it never reads where it begins.
        @test ttp_pool_calls(ir) == (2, 2)
    end
    # Another module may call both passes.
    ir = ttp_callee_module(; linkage = "")
    @test ttp_released(ir; fn = "reverse", poolable = ["read"]) == (nothing, [false])
    @test ttp_pool_calls(ir) == (0, 0)
    # The reverse pass may be called through its address.
    ir = ttp_callee_module(; taken = true)
    @test ttp_released(ir; fn = "reverse")[1] === nothing
    @test ttp_pool_calls(ir) == (0, 0)
    # A function that releases no member of its tape argument is no reverse pass to release
    # them in.
    @test ttp_pool_calls(ttp_callee_module(; release = false)) == (0, 0)
end

# Repair `frozen_tapes` (snag `tracked-tape-poo-3791042b`).
@testset "The caches of a tape that LLVM froze are pooled" begin
    ir = ttp_callee_module(; frozen = true)
    @test ttp_released(ir; fn = "reverse", poolable = ["read", "unread"]) == (["read"], [true, true])
    # The cache it never reads is released too.
    @test ttp_pool_calls(ir) == (2, 2)
    # A member that is undefined is no cache, frozen or not.
    for frozen in (false, true)
        ir = ttp_callee_module(; frozen, kept = "undef")
        @test ttp_released(ir; fn = "reverse")[1] === nothing
    end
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

# Fills reused rows, and tests on each row it does not skip a condition that `ttp_total!` changes
# after the call: the tape holds the condition beside the caches of the loop. Loop unswitching
# takes the condition out of the reverse loop and freezes it, as the loop may skip each row, and
# LLVM then freezes the whole tape.
@noinline function ttp_fill_rows!(rows, u, w, doubled)
    twice = doubled[1]
    for i in eachindex(rows)
        row = rows[i]
        u[i] < -2 && continue
        if twice
            for l in eachindex(w)
                row[l] = 2 * u[i] * w[l]
            end
        else
            for l in eachindex(w)
                row[l] = u[i] * w[l]
            end
        end
    end
    return rows
end

function ttp_total!(rows, u, w, doubled)
    filled = ttp_fill_rows!(rows, u, w, doubled)
    doubled[1] = !doubled[1]
    total = 0.0
    for row in filled, v in row
        total += v * v
    end
    return total
end

function ttp_total_gradient!(rows, drows, u, du, w, doubled)
    fill!(du, 0)
    Enzyme.autodiff(Reverse, Const(ttp_total!), Active, Duplicated(rows, drows), Duplicated(u, du), Const(w), Const(doubled))
    return nothing
end

# The bytes a gradient over `n` rows allocates once it has run twice, and whether each was right.
function ttp_total_bytes(n)
    u = sin.(1:n)
    w = [0.5, 1.0, 1.5]
    du = zero(u)
    rows = [zeros(3) for _ in 1:n]
    drows = [zeros(3) for _ in 1:n]
    doubled = [true]
    right = true
    for scale in (4, 1)
        ttp_total_gradient!(rows, drows, u, du, w, doubled)
        right &= du ≈ 2 * scale * sum(abs2, w) .* u
    end
    bytes = @allocated ttp_total_gradient!(rows, drows, u, du, w, doubled)
    right &= du ≈ 2 * 4 * sum(abs2, w) .* u
    return bytes, right
end

@testset "A callee whose tape LLVM froze gives its caches back" begin
    for n in (4, 40)
        @test ttp_total_bytes(n) == (0, true)
    end
end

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

mutable struct TTPGroups
    groups::Vector{TTPBuffers}
end

# A group of rows, filled in the loop over groups, or by a call that is not inlined: the
# derivative of that call returns the caches of its loop over rows in its tape.
ttp_group_inline!(cache, u, rows) = @inline ttp_nested!(cache, u, rows, 0, false)
@noinline ttp_group_call!(cache, u, rows) = @inline ttp_nested!(cache, u, rows, 0, false)

# A loop over groups of rows that each keep their own buffers (snag `nested-plate-rev-141f5397`):
# the derivative keeps the caches of each group's loop over rows in caches of the loop over
# groups.
function ttp_groups!(cache, u, groups, group!::F) where {F}
    total = 0.0
    for j in eachindex(groups)
        total += group!(cache.groups[j], u, groups[j])
    end
    return total
end

function ttp_groups_gradient!(cache, dcache, u, du, groups, group!::F) where {F}
    fill!(du, 0)
    Enzyme.autodiff(ReverseWithPrimal, ttp_groups!, Active, Duplicated(cache, dcache), Duplicated(u, du), Const(groups), Const(group!))
    return nothing
end

function ttp_groups_buffers(groups)
    cache = TTPGroups([TTPBuffers(zeros(3), map(zero, rows)) for rows in groups])
    return cache, Enzyme.make_zero(cache)
end

ttp_groups_expected(u, groups) = sum((ttp_expected(u, rows) for rows in groups); init = 0.0)

# The bytes a gradient over `groups` allocates once it has run twice.
function ttp_groups_bytes(groups, group!::F) where {F}
    u = [0.7]
    du = zero(u)
    cache, dcache = ttp_groups_buffers(groups)
    ttp_groups_gradient!(cache, dcache, u, du, groups, group!)
    ttp_groups_gradient!(cache, dcache, u, du, groups, group!)
    bytes = @allocated ttp_groups_gradient!(cache, dcache, u, du, groups, group!)
    return bytes, du[1] ≈ ttp_groups_expected(u, groups)
end

@testset "A loop over groups of reused buffers takes each group's caches from the pool" begin
    # The rows of a group have one length: the scratch buffer of a group is reused.
    shapes = (
        [[3, 3] for _ in 1:4], [[3, 3] for _ in 1:32], [fill(3, 8) for _ in 1:4],
        [[2, 2], [4], Int[], [1, 1, 1], [3, 3]], [Int[]], Vector{Int}[],
    )
    for group! in (ttp_group_inline!, ttp_group_call!)
        for lengths in shapes
            bytes, right = ttp_groups_bytes([ttp_rows(l) for l in lengths], group!)
            @test right
            # Since Julia 1.12 each group is a call. The arrays of GC roots of its arguments stay
            # on the stack (`unread_call_records`).
            @test bytes == 0
        end
        # Rows of several lengths in one group, for which the function allocates new scratch.
        _, right = ttp_groups_bytes([ttp_rows(l) for l in ([2, 3], [4], [1, 5, 2])], group!)
        @test right
    end
    # Collections between gradients.
    groups = [ttp_rows([3, 3]) for _ in 1:8]
    u = [0.7]
    du = zero(u)
    for group! in (ttp_group_inline!, ttp_group_call!)
        cache, dcache = ttp_groups_buffers(groups)
        for _ in 1:3
            ttp_groups_gradient!(cache, dcache, u, du, groups, group!)
            @test du[1] ≈ ttp_groups_expected(u, groups)
            GC.gc(false)
            GC.gc(false)
        end
    end
    # Without the pool each group's caches are allocated on every gradient.
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        for group! in (ttp_group_inline!, ttp_group_call!)
            bytes, right = ttp_groups_bytes([ttp_rows([3, 3]) for _ in 1:32], group!)
            @test right
            @test bytes >= 32 * sizeof(Ptr{Cvoid})
        end
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

# A loop over calls that are not inlined, each of which needs the shadows of `N` arrays of its
# group again in the reverse pass: the cache of the loop holds a tape of `N` references per
# call. The tape also holds `up`, whose padding keeps LLVM from splitting the store of the tape
# into one store per member.
mutable struct TTPWide
    rows::Vector{Vector{Float64}}
    total::Float64
end

@generated function ttp_wide_body!(wide, u, ::Val{N}) where {N}
    return quote
        total = 0.0
        up = wide.total >= 0
        Base.Cartesian.@nexprs $N k -> (row_k = wide.rows[k]; row_k[1] = up ? sin(u[1] * k) : 0.0)
        Base.Cartesian.@nexprs $N k -> (total += row_k[1]^2)
        wide.total = total
        return total
    end
end

@noinline ttp_wide_call!(wide, u, n) = ttp_wide_body!(wide, u, n)

function ttp_wide_groups!(wides, u, n)
    total = 0.0
    for j in eachindex(wides)
        total += ttp_wide_call!(wides[j], u, n)
    end
    return total
end

function ttp_wide_gradient!(wides, dwides, u, du, n)
    fill!(du, 0)
    Enzyme.autodiff(ReverseWithPrimal, ttp_wide_groups!, Active, Duplicated(wides, dwides), Duplicated(u, du), Const(n))
    return nothing
end

# The bytes a gradient over `groups` calls of `N` arrays each allocates once it has run.
function ttp_wide_bytes(groups, n::Val{N}) where {N}
    wides = [TTPWide([zeros(1) for _ in 1:N], 0.0) for _ in 1:groups]
    dwides = Enzyme.make_zero(wides)
    u = [0.7]
    du = zero(u)
    for _ in 1:3
        ttp_wide_gradient!(wides, dwides, u, du, n)
        GC.gc(false)
    end
    bytes = @allocated ttp_wide_gradient!(wides, dwides, u, du, n)
    return bytes, du[1] ≈ groups * sum(k * sin(2 * u[1] * k) for k in 1:N)
end

@testset "A loop over calls whose tapes hold many references takes its cache from the pool" begin
    for groups in (1, 4), n in (Val(4), Val(72))
        bytes, right = ttp_wide_bytes(groups, n)
        @test right
        @test bytes == 0
    end
end

# A cache whose allocation LLVM copied for each path into it and merged again: jump threading
# copies a block that allocates a cache for each of its predecessors, and SimplifyCFG hoists
# the copies back into one allocation. LLVM keeps only the metadata kinds it knows on what it
# merges, so libEnzyme's `!enzyme_cache_alloc` tag goes, and with it the cache's pooling: a
# warm gradient of a nested plate allocated the cache on every call (snag
# `nested-plate-rev-0d06e4bd`).
function ttp_copied_module()
    task = ttp_pointer(ttp_pointer("{}"))
    alloc = "call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($task %task, i64 %bytes, $TTP_OBJECT %tag), !enzyme_cache_alloc !0"
    return """
    declare $TTP_OBJECT @julia.gc_alloc_obj($task, i64, $TTP_OBJECT)
    declare void @julia.enzyme.tracked_tape_free($TTP_OBJECT)

    define void @sweep($task %task, i64 %bytes, $TTP_OBJECT %tag, i1 %c) {
    entry:
      br i1 %c, label %left, label %right
    left:
      %l = $alloc
      br label %join
    right:
      %r = $alloc
      br label %join
    join:
      %tape = phi $TTP_OBJECT [ %l, %left ], [ %r, %right ]
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %tape)
      ret void
    }
    !llvm.module.flags = !{!2}
    !0 = !{!1}
    !1 = distinct !{i1 false}
    !2 = !{i32 2, !"enzyme_tracked_tape_pool", i32 1}
    """
end

# After `mark_tape_allocations!` (with `mark`) and Julia's last SimplifyCFG: whether each
# allocation of `ttp_copied_module` still has its tag and is still a cache, and the functions
# `@sweep` calls once `use_tracked_tape_pool!` has run.
function ttp_copied(; mark::Bool)
    L = TTP.LLVM
    return L.Context() do _
        mod = parse(L.Module, ttp_copied_module())
        try
            L.verify(mod)
            mark && TTP.mark_tape_allocations!(mod)
            L.run!(L.SimplifyCFGPass(; TTP.aggressiveSimplifyCFGOptions...), mod)
            L.verify(mod)
            f = mod.functions["sweep"]
            allocs = [
                inst for bb in L.blocks(f) for inst in L.instructions(bb)
                    if inst isa L.CallInst && L.name(inst.called_operand) == "julia.gc_alloc_obj"
            ]
            tagged = [haskey(L.metadata(inst), "enzyme_cache_alloc") for inst in allocs]
            caches = [TTP.tape_allocation(inst) for inst in allocs]
            TTP.use_tracked_tape_pool!(mod)
            L.verify(mod)
            called = sort!(
                [
                    L.name(inst.called_operand) for bb in L.blocks(f) for inst in L.instructions(bb)
                        if inst isa L.CallInst
                ]
            )
            return (; tagged, caches, called)
        finally
            L.dispose(mod)
        end
    end
end

@testset "A cache whose copies LLVM merges again is still taken from the pool" begin
    # The two allocations become one, which has lost libEnzyme's tag: without the mark it is
    # no cache, its release goes, and it is allocated on every call.
    unmarked = ttp_copied(; mark = false)
    @test unmarked.tagged == [false]
    @test unmarked.caches == [false]
    @test unmarked.called == ["julia.gc_alloc_obj"]
    # The mark stays on the one allocation, which the pool then gives and takes back.
    marked = ttp_copied(; mark = true)
    @test marked.tagged == [false]
    @test marked.caches == [true]
    @test marked.called == [TTP.TRACKED_TAPE_GIVE, TTP.TRACKED_TAPE_TAKE]
end

# A loop whose trip count is known only once it ends keeps its references in a cache that grows:
# when it is full, the derivative copies it into one of twice the size and releases it (repair
# `growing_tracked_tapes`, snag `dogfood-5296a321-a69366f2`).

# The word in slot `i` of `cache`.
ttp_word(@nospecialize(cache), i) =
    GC.@preserve cache unsafe_load(Ptr{UInt}(TTP.tracked_tape_address(cache)), i)

# Copy a new cache of type `tag` into `old`. Returns a weak reference to a new vector that only
# the two caches hold, and whether `old` holds it.
@noinline function ttp_copy_into_old(tag, @nospecialize(old))
    x = [1.0, 2.0]
    from = TTP.tracked_tape_take(tag)
    GC.@preserve from x unsafe_store!(Ptr{UInt}(TTP.tracked_tape_address(from)), UInt(pointer_from_objref(x)))
    TTP.tracked_tape_copy(old, from, Csize_t(sizeof(tag)))
    return WeakRef(x), ttp_word(old, 1) == UInt(pointer_from_objref(x))
end

@testset "A cache copied into an old one keeps what it holds alive" begin
    tag = NTuple{4, TTPSlot{-2}}
    larger = NTuple{8, TTPSlot{-2}}
    old = TTP.tracked_tape_take(larger)
    GC.gc()
    GC.gc()
    held, copied = ttp_copy_into_old(tag, old)
    @test copied
    # These collections look into an old object only if it was queued for them.
    GC.gc(false)
    GC.gc(false)
    @test held.value == [1.0, 2.0]
    word = ttp_word(old, 1)
    @test word == UInt(pointer_from_objref(held.value))
    # The other slots are as they were.
    for i in 2:8
        word = ttp_word(old, i)
        @test word == 0
    end
    # There may be no cache to copy yet.
    empty = TTP.tracked_tape_take(larger)
    TTP.tracked_tape_copy(empty, nothing, Csize_t(0))
    untouched = ttp_empty(empty)
    @test untouched
end

const TTP_COPY = Ref{Ptr{Cvoid}}(C_NULL)
@noinline function ttp_copy_entry(@nospecialize(cache), @nospecialize(from), bytes)
    ccall(TTP_COPY[], Cvoid, (Any, Any, Csize_t), cache, from, bytes)
    return nothing
end
function ttp_copy_bytes(tag)
    cache, from = Ref{Any}(TTP.tracked_tape_take(tag)), Ref{Any}(TTP.tracked_tape_take(tag))
    bytes = Csize_t(sizeof(tag))
    ttp_copy_entry(cache[], from[], bytes)
    return @allocated ttp_copy_entry(cache[], from[], bytes)
end

@testset "The entry point that copies a cache" begin
    TTP_COPY[] = pointer(TTP.JIT.lookup(TTP.TRACKED_TAPE_COPY))
    @test ttp_copy_bytes(TTP_TAG) == 0
    VERSION < v"1.12-" && Sys.isunix() && @test ttp_library(TTP_COPY[]) == ""
end

const TTP_BYTES = ttp_pointer("i8", 10)
const TTP_MEMCPY = TTP_TYPED_POINTERS ? "llvm.memcpy.p10i8.p10i8.i64" : "llvm.memcpy.p10.p10.i64"

# A cache that grows as libEnzyme's does: the loop starts with `%first`, of two slots and with the
# value `kind` of the attribute `julia_allocator` gives each cache. Each iteration keeps a cache of
# its own, `%inner`, in a slot, which the reverse sweep releases where it loads it. `%larger` takes
# a copy of `%<from>`, `skip` bytes into it.
function ttp_grow_module(; kind = TTP.TRACKED_TAPE_TUPLE, from = "held", skip = 0, barrier = true, content = "inner")
    slots = ttp_pointer(TTP_OBJECT, 10)
    start = TTP_TYPED_POINTERS ? "bitcast $TTP_OBJECT %larger to $TTP_BYTES" : "getelementptr i8, $TTP_OBJECT %larger, i64 0"
    target = skip != 0 ? "%into" : TTP_TYPED_POINTERS ? "%start" : "%larger"
    source = TTP_TYPED_POINTERS ? "%source" : "%$from"
    return """
    $TTP_DECLARATIONS
    declare void @$TTP_MEMCPY($TTP_BYTES, $TTP_BYTES, i64, i1)

    define void @sweep($TTP_TASK %task, i64 %n, i64 %m, $TTP_OBJECT %tag, $TTP_OBJECT %largertag, $TTP_OBJECT %innertag) {
    entry:
      %other = call $TTP_OBJECT @object()
      %first = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 16, $TTP_OBJECT %tag) #0
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %next, %kept ]
      %size = phi i64 [ 16, %entry ], [ %newsize, %kept ]
      %held = phi $TTP_OBJECT [ %first, %entry ], [ %tape, %kept ]
      %inner = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %m, $TTP_OBJECT %innertag) #1
      %used = mul i64 %i, 8
      %full = icmp eq i64 %used, %size
      br i1 %full, label %grow, label %kept
    grow:
      %twice = mul i64 %size, 2
      %larger = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %twice, $TTP_OBJECT %largertag) #1
      %start = $start
      %into = getelementptr i8, $TTP_BYTES %start, i64 $skip
      $(TTP_TYPED_POINTERS ? "%source = bitcast $TTP_OBJECT %$from to $TTP_BYTES" : "")
      call void @$TTP_MEMCPY($TTP_BYTES $target, $TTP_BYTES $source, i64 %size, i1 false)
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %held)
      br label %kept
    kept:
      %tape = phi $TTP_OBJECT [ %held, %loop ], [ %larger, %grow ]
      %newsize = phi i64 [ %size, %loop ], [ %twice, %grow ]
      $(ttp_cast("tape", slots))
      %slot = getelementptr inbounds $TTP_OBJECT, $slots $(ttp_ref("tape")), i64 %i
      store $TTP_OBJECT %$content, $slots %slot
      $(barrier ? "call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %tape, $TTP_OBJECT %$content)" : "")
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %reverse, label %loop
    reverse:
      %j = phi i64 [ %n, %kept ], [ %prev, %reverse ]
      %prev = sub i64 %j, 1
      %rslot = getelementptr inbounds $TTP_OBJECT, $slots $(ttp_ref("tape")), i64 %prev
      %read = load $TTP_OBJECT, $slots %rslot
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %read)
      %last = icmp eq i64 %prev, 0
      br i1 %last, label %exit, label %reverse
    exit:
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %tape)
      ret void
    }
    attributes #0 = { "$(TTP.TRACKED_TAPE_ATTR)"="$kind" }
    attributes #1 = { "$(TTP.TRACKED_TAPE_ATTR)"="$(TTP.TRACKED_TAPE_TUPLE)" }
    """
end

# A function whose tape is returned through memory (`fixup_callconv!`): it stores a cache into the
# slot its caller gives it, as member `into`, and the caller loads member `at` and gives it to the
# reverse pass. The slot holds a struct of two references, or with `array` an array of them. With
# `whole` both sides store and load the slot as one value. `escape` also gives the slot to a
# function of another module.
function ttp_frame_module(; into = 1, at = 1, array = false, whole = false, escape = false)
    slot = ttp_pointer(TTP_OBJECT, 10)
    T = array ? "[2 x $TTP_OBJECT]" : TTP_PAIR
    frame = ttp_pointer(T)
    member = ttp_pointer(TTP_OBJECT)
    store = whole ? """
        %t0 = insertvalue $T undef, $TTP_OBJECT %tape, $into
        %t1 = insertvalue $T %t0, $TTP_OBJECT %x, $(1 - into)
        store $T %t1, $frame %ret""" : """
        %into = getelementptr inbounds $T, $frame %ret, i32 0, i32 $into
        store $TTP_OBJECT %tape, $member %into
        %rest = getelementptr inbounds $T, $frame %ret, i32 0, i32 $(1 - into)
        store $TTP_OBJECT %x, $member %rest"""
    load = whole ? """
        %value = load $T, $frame %frame
        %member = extractvalue $T %value, $at""" : """
        %at = getelementptr inbounds $T, $frame %frame, i32 0, i32 $at
        %member = load $TTP_OBJECT, $member %at"""
    return """
    $TTP_DECLARATIONS
    declare void @keep($frame)

    define private void @augmented($frame %ret, $TTP_TASK %task, i64 %n, $TTP_OBJECT %tag) {
    entry:
      %tape = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag), !enzyme_cache_alloc !0
      %x = call $TTP_OBJECT @object()
      $(ttp_cast("tape", slot))
      store $TTP_OBJECT %x, $slot $(ttp_ref("tape"))
      call void ($TTP_OBJECT, ...) @julia.write_barrier($TTP_OBJECT %tape, $TTP_OBJECT %x)
    $store
      ret void
    }

    define private void @reverse($TTP_OBJECT %member) {
    entry:
      $(ttp_cast("member", slot))
      %x = load $TTP_OBJECT, $slot $(ttp_ref("member"))
      call void @julia.enzyme.tracked_tape_free($TTP_OBJECT %member)
      ret void
    }

    define void @sweep($TTP_TASK %task, i64 %n, $TTP_OBJECT %tag) {
    entry:
      %frame = alloca $T, align 8
      call void @augmented($frame %frame, $TTP_TASK %task, i64 %n, $TTP_OBJECT %tag)
      $(escape ? "call void @keep($frame %frame)" : "")
    $load
      call void @reverse($TTP_OBJECT %member)
      ret void
    }
    !0 = distinct !{}
    """
end

# What the pool does with the caches of `ir`, in the state the derivative's optimizations get it:
# the names of the caches each release may give back (`nothing` if unknown), and how often the
# lowered module takes a cache, gives one back, copies one, and copies with `memcpy`. Also
# count the write barriers and check whether they cover the stores after replacement.
function ttp_lowered(ir::String; enabled = true)
    return TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.mark_tracked_tape_pool!(mod, "enzyme_tracked_tape_pool")
            TTP.mark_tape_allocations!(mod)
            TTP.LLVM.verify(mod)
            released = Any[]
            for f in TTP.LLVM.functions(mod), bb in TTP.LLVM.blocks(f), inst in TTP.LLVM.instructions(bb)
                inst isa TTP.LLVM.CallInst && TTP.is_tracked_tape_free(inst) || continue
                tapes = TTP.released_tapes(inst.arguments[1])
                push!(released, tapes === nothing ? nothing : sort!([TTP.LLVM.name(t) for t in tapes]))
            end
            # The pool is used only where the host runs the code.
            enabled || (TTP.LLVM.triple!(mod, "nvptx64-nvidia-cuda"))
            TTP.use_tracked_tape_pool!(mod)
            TTP.LLVM.verify(mod)
            names = (TTP.TRACKED_TAPE_TAKE, TTP.TRACKED_TAPE_GIVE, TTP.TRACKED_TAPE_COPY, TTP_MEMCPY)
            calls = map(Base.Fix1(ttp_calls, mod), names)
            barriers = 0
            covered = true
            for bb in TTP.LLVM.blocks(mod.functions["sweep"]), inst in TTP.LLVM.instructions(bb)
                inst isa TTP.LLVM.StoreInst && (covered &= TTP.stored_with_barrier(inst))
                inst isa TTP.LLVM.CallInst || continue
                fn = inst.called_operand
                fn isa TTP.LLVM.Function && TTP.is_object_write_barrier(fn.name) && (barriers += 1)
            end
            return released, calls, haskey(mod.functions, TTP.TRACKED_TAPE_COPY_MARK), (barriers, covered)
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

@testset "Initializing a growing cache with an inner cache needs one barrier" begin
    for barrier in (true, false)
        _, calls, _, coverage = ttp_lowered(ttp_grow_module(; barrier))
        @test calls == (3, 3, 1, 0)
        @test coverage == (1, true)
    end
    # Never assume that another reference is a fresh cache, or add a barrier if pooling
    # failed on another use or is disabled for this target.
    # The derivative then allocates the larger cache, so the copy into it is a `memcpy` (repair
    # `grown_tape_slots`).
    for ir in (ttp_grow_module(barrier = false, content = "other"), ttp_grow_module(barrier = false, skip = 8))
        _, calls, _, coverage = ttp_lowered(ir)
        @test calls == (0, 0, 0, 1)
        @test coverage == (0, false)
    end
    _, calls, _, coverage = ttp_lowered(ttp_grow_module(barrier = false); enabled = false)
    @test calls == (0, 0, 0, 1)
    @test coverage == (0, false)
end

@testset "A cache that grows comes from the pool, with each smaller one" begin
    released, calls, marked = ttp_lowered(ttp_grow_module())
    # The release where it grows, the one of what it holds, and the last one.
    @test released == [["first", "larger"], ["inner"], ["first", "larger"]]
    @test calls == (3, 3, 1, 0)
    @test !marked
    # The pool does not know the type of a cache of one slot. It is allocated, and ignored when
    # it is given back.
    released, calls, _ = ttp_lowered(ttp_grow_module(kind = TTP.TRACKED_TAPE_SLOT))
    @test released == [["first", "larger"], ["inner"], ["first", "larger"]]
    @test calls == (2, 3, 1, 0)
    # What is copied from elsewhere may be anything, and so is what the cache then holds.
    released, calls, _ = ttp_lowered(ttp_grow_module(from = "other"))
    @test released == [["first", "larger"], nothing, ["first", "larger"]]
    @test calls == (2, 2, 1, 0)
    # A copy to another place of the cache has no write barrier: it stays a new object.
    released, calls, _ = ttp_lowered(ttp_grow_module(skip = 8))
    @test released[2] === nothing
    @test calls == (0, 0, 0, 1)
    # Without the pool, each cache is a new object, and the copy is what it was.
    _, calls, marked = ttp_lowered(ttp_grow_module(); enabled = false)
    @test calls == (0, 0, 0, 1)
    @test !marked
end

# The first and the last release of `ttp_grow_module` both give back `%first` and `%larger`, so
# the last one meets caches the first one has already taken from the pool and erased. The lowering
# looked at such a cache again before it asked whether it had taken it, and so read freed memory:
# an `UndefRefError` while compiling a gradient on macOS, which clears what is freed, and nothing
# to see on Linux, where glibc leaves most of it as it was. This child lowers the module with glibc
# filling what is freed (it does so only for memory its per-thread cache does not keep), so that
# such a read fails on Linux too. Other systems ignore both variables.
const TTP_LOWER_CHILD = raw"""
using Enzyme
const TTP = Enzyme.Compiler
function pool_calls(mod, name)
    haskey(mod.functions, name) || return 0
    n = 0
    for u in TTP.LLVM.uses(mod.functions[name])
        TTP.LLVM.user(u) isa TTP.LLVM.CallInst && (n += 1)
    end
    return n
end
ir = read(stdin, String)
for round in 1:20
    TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, ir)
        try
            TTP.mark_tracked_tape_pool!(mod, "enzyme_tracked_tape_pool")
            TTP.mark_tape_allocations!(mod)
            TTP.use_tracked_tape_pool!(mod)
            TTP.LLVM.verify(mod)
            round == 1 && println("CALLS ", pool_calls(mod, TTP.TRACKED_TAPE_TAKE), " ", pool_calls(mod, TTP.TRACKED_TAPE_GIVE))
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end
println("DONE")
"""

@testset "A cache that several releases give back is not looked at once it is taken" begin
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $TTP_LOWER_CHILD`
    cmd = addenv(cmd, "GLIBC_TUNABLES" => "glibc.malloc.tcache_count=0", "MALLOC_PERTURB_" => "165")
    for (kind, calls) in ((TTP.TRACKED_TAPE_TUPLE, "CALLS 3 3"), (TTP.TRACKED_TAPE_SLOT, "CALLS 2 3"))
        out = IOBuffer()
        proc = run(pipeline(ignorestatus(cmd); stdin = IOBuffer(ttp_grow_module(; kind)), stdout = out, stderr = out))
        output = String(take!(out))
        @test success(proc)
        @test occursin(calls, output)
        @test occursin("DONE", output)
        success(proc) && occursin("DONE", output) || println(stderr, "Child output:\n", first(output, 6000))
    end
end

@testset "A cache returned through memory is followed to its release" begin
    for array in (false, true), whole in (false, true)
        for member in (0, 1)
            released, calls, _ = ttp_lowered(ttp_frame_module(; into = member, at = member, array, whole))
            @test released == [["tape"]]
            @test calls == (1, 1, 0, 0)
        end
        # The caller releases the other reference in the slot, which is no cache.
        released, calls, _ = ttp_lowered(ttp_frame_module(; into = 0, at = 1, array, whole))
        @test released == [nothing]
        @test calls == (0, 0, 0, 0)
        # Another function may read or write the slot.
        released, calls, _ = ttp_lowered(ttp_frame_module(; escape = true, array, whole))
        @test released == [nothing]
        @test calls == (0, 0, 0, 0)
    end
end

mutable struct TTPCell
    rows::Vector{Vector{Float64}}
    total::Float64
end

# The tape of each call holds references to the rows of its cell.
@noinline function ttp_cell!(cell, u)
    total = 0.0
    for k in eachindex(cell.rows)
        cell.rows[k][1] = sin(u[1] * k)
    end
    for k in eachindex(cell.rows)
        total += cell.rows[k][1]^2
    end
    cell.total = total
    return total
end

# The loops end where the running total says, so the tapes of the calls go to caches that grow.
# With `collect` there is a collection in the forward sweep of every third cell.
function ttp_walk!(cells, u, stop, collect)
    total = 0.0
    i = 1
    while i <= length(cells) && total < stop
        collect && i % 3 == 0 && ttp_collect()
        total += ttp_cell!(cells[i], u)
        i += 1
    end
    return total
end

# The same in a callee with a tape of its own, between two reads of what it changes.
@noinline ttp_walk_callee!(cells, u, stop, collect) = ttp_walk!(cells, u, stop, collect)
function ttp_walk_twice!(cells, u, stop, collect)
    first = ttp_walk_callee!(cells, u, stop, collect)
    return first + ttp_walk_callee!(cells, u, stop, collect)
end

ttp_cells(n, rows) = [TTPCell([zeros(1) for _ in 1:rows], 0.0) for _ in 1:n]

function ttp_walk_gradient!(walk!::F, cells, dcells, u, du, collect = false) where {F}
    fill!(du, 0)
    Enzyme.autodiff(ReverseWithPrimal, walk!, Active, Duplicated(cells, dcells), Duplicated(u, du), Const(Inf), Const(collect))
    return nothing
end

# The bytes a gradient allocates once it has run twice, and whether each gradient was right.
function ttp_walk_bytes(walk!::F, times, n, rows) where {F}
    cells = ttp_cells(n, rows)
    dcells = Enzyme.make_zero(cells)
    u = [0.7]
    du = zero(u)
    expected = times * n * sum(k * sin(2 * u[1] * k) for k in 1:rows)
    right = true
    for _ in 1:2
        ttp_walk_gradient!(walk!, cells, dcells, u, du)
        right &= du[1] ≈ expected
    end
    bytes = @allocated ttp_walk_gradient!(walk!, cells, dcells, u, du)
    right &= du[1] ≈ expected
    # Pooled caches that are old when the forward sweep writes and copies into them.
    for _ in 1:3
        ttp_collect()
        ttp_walk_gradient!(walk!, cells, dcells, u, du, true)
        right &= du[1] ≈ expected
    end
    return bytes, right
end

@testset "A loop of unknown trip count takes its caches from the pool" begin
    for (walk!, times) in ((ttp_walk!, 1), (ttp_walk_twice!, 2)), rows in (1, 4), n in (1, 2, 3, 100)
        bytes, right = ttp_walk_bytes(walk!, times, n, rows)
        @test right
        @test bytes == 0
    end
    # Without the pool the caches are allocated, and the gradient is the same.
    previous = TTP.tracked_tape_pool_limit!(0)
    try
        bytes, right = ttp_walk_bytes(ttp_walk!, 1, 100, 4)
        @test right
        @test bytes > 100 * sizeof(Ptr{Cvoid})
    finally
        TTP.tracked_tape_pool_limit!(previous)
    end
end

# libEnzyme initializes only the slots of a larger cache that the copy of the smaller one does not
# write. A derivative that allocates the larger cache itself called the pool's entry point for the
# copy, which is compiled Julia code and starts with a GC safepoint. A collection that another
# thread started then found the other slots as the allocator left them: a segmentation fault in
# `gc_mark_obj8` or `gc_mark_obj16`, or `GC error (probable corruption)` (repair
# `grown_tape_slots`, snag `brm-learned-orde-66bcd8a1`).

# A copy into a cache that is from the pool or a new object, as an optimization may merge two.
const TTP_MERGED_COPY = """
$TTP_DECLARATIONS
declare $TTP_OBJECT @$(TTP.TRACKED_TAPE_TAKE)($TTP_OBJECT)
declare void @$(TTP.TRACKED_TAPE_COPY_MARK)($TTP_OBJECT, $TTP_OBJECT, i64)

define void @sweep($TTP_TASK %task, i64 %size, $TTP_OBJECT %tag, $TTP_OBJECT %held, i1 %own) {
entry:
  br i1 %own, label %new, label %pooled
new:
  %allocated = call noalias nonnull $TTP_OBJECT @julia.gc_alloc_obj($TTP_TASK %task, i64 %size, $TTP_OBJECT %tag)
  br label %copy
pooled:
  %taken = call $TTP_OBJECT @$(TTP.TRACKED_TAPE_TAKE)($TTP_OBJECT %tag)
  br label %copy
copy:
  %larger = phi $TTP_OBJECT [ %allocated, %new ], [ %taken, %pooled ]
  call void @$(TTP.TRACKED_TAPE_COPY_MARK)($TTP_OBJECT %larger, $TTP_OBJECT %held, i64 %size)
  ret void
}
"""

@testset "A cache that may be new is cleared before the pool copies into it" begin
    TTP.LLVM.Context() do _
        mod = parse(TTP.LLVM.Module, TTP_MERGED_COPY)
        try
            TTP.mark_tracked_tape_pool!(mod, "enzyme_tracked_tape_pool")
            @test TTP.use_tracked_tape_pool!(mod)
            TTP.LLVM.verify(mod)
            calls = String[]
            for inst in TTP.LLVM.instructions(last(collect(TTP.LLVM.blocks(mod.functions["sweep"]))))
                inst isa TTP.LLVM.CallInst && push!(calls, TTP.LLVM.name(inst.called_operand))
            end
            @test length(calls) == 2
            @test startswith(first(calls), "llvm.memset.")
            @test last(calls) == TTP.TRACKED_TAPE_COPY
        finally
            TTP.LLVM.dispose(mod)
        end
    end
end

const TTP_GROW_CHILD = raw"""
using Enzyme
const TTP = Enzyme.Compiler

# The tape of each call refers to an array it allocates and to one it overwrites.
@noinline function term(row, u, k)
    w = zeros(k)
    for j in 1:k
        w[j] = row[1] * u[1] * j
    end
    s = sum(abs2, w)
    row[1] = s
    return s * w[k]
end

# The loop ends where the running total says, so the tapes of the calls go to caches that grow.
@noinline function walk!(y, rows, u, stop)
    total = 0.0
    i = 1
    while i <= length(rows) && total < stop
        total += term(rows[i], u, 1 + i % 3)
        i += 1
    end
    y[1] = total
    return total, y
end

# The caller hands on the address of what `walk!` returns, which is in one stack slot with its
# tape. The pool does not follow the caches to their release then, so the derivative allocates
# them.
@noinline pair_value(r) = r[1] * r[2][1]
walk_value(rows, u, stop) = pair_value(walk!(zeros(1), rows, u, stop))

# How many caches the derivative allocates and copies a smaller one into.
function own_copies()
    return TTP.JuliaContext() do ctx
        _, mod = TTP.reflect(
            walk_value, Active, Tuple{Duplicated{Vector{Vector{Float64}}}, Duplicated{Vector{Float64}}, Const{Float64}};
            second_stage = false,
        )
        TTP.post_optimize!(mod, TTP.JIT.get_tm(), false)
        n = 0
        for f in TTP.LLVM.functions(mod), bb in TTP.LLVM.blocks(f), inst in TTP.LLVM.instructions(bb)
            inst isa TTP.LLVM.CallInst || continue
            fn = inst.called_operand
            fn isa TTP.LLVM.Function && startswith(TTP.LLVM.name(fn), "llvm.memcpy.") || continue
            n += TTP.tape_maker(inst.arguments[1]) == "julia.gc_alloc_obj"
        end
        return n
    end
end

function gradient!(du, rows, drows, u)
    for i in eachindex(rows)
        rows[i][1] = 1 / i
        drows[i][1] = 0
    end
    fill!(du, 0)
    autodiff(Reverse, walk_value, Active, Duplicated(rows, drows), Duplicated(u, du), Const(Inf))
    return du[1]
end

# Freed memory of the sizes a growing cache takes keeps words that are not addresses.
const JUNK = 0x0f0f0f0f0f0f0f01
@noinline function dirty!(keep)
    for i in eachindex(keep)
        keep[i] = fill(JUNK, 64 << (i % 6))
    end
    fill!(keep, nothing)
    return nothing
end

# Whether every gradient was right, and how many there were.
function gradients(n, seconds)
    rows = [zeros(1) for _ in 1:n]
    drows = Enzyme.make_zero(rows)
    u = [0.7]
    du = zero(u)
    # `walk!` is a sum of cubes of `u[1]`, and `pair_value` squares it.
    expected = 6 * walk_value([[1 / i] for i in 1:n], u, Inf) / u[1]
    keep = Vector{Any}(nothing, 512)
    right, done = true, 0
    start = time()
    while done == 0 || time() - start < seconds
        done % 64 == 0 && dirty!(keep)
        right &= gradient!(du, rows, drows, u) ≈ expected
        done += 1
    end
    return right, done
end

# Collect until `work`, on the other thread, is done: each collection stops it at the safepoint
# it reaches next.
function collect_during(work)
    n = 0
    while !istaskdone(work)
        GC.gc(false)
        n += 1
        pause = time_ns() + 1000 * (n % 64)
        while time_ns() < pause
        end
    end
    return n
end

println("OWN ", own_copies())
gradients(40, 0.0)
GC.gc()
flush(stdout)
work = Threads.@spawn gradients(40, 3.0)
collections = collect_during(work)
right, done = fetch(work)
println("DONE ", right, " ", done > 100 && collections > 100)
"""

@testset "A collection during the copy into a new cache finds its slots written" begin
    cmd = `$(Base.julia_cmd()) --threads=2 --startup-file=no --project=$(Base.active_project()) -e $TTP_GROW_CHILD`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
    timer = Timer(600) do _
        kill(proc, Base.SIGKILL)
    end
    wait(proc)
    close(timer)
    output = String(take!(out))
    @test success(proc)
    # The derivative has such caches.
    own = match(r"^OWN (\d+)$"m, output)
    @test own !== nothing && parse(Int, own.captures[1]) > 0
    @test occursin("DONE true true", output)
    success(proc) && occursin("DONE true true", output) || println(stderr, "Child output:\n", first(output, 6000))
end

# The derivative of the gradient of `ttp_walk!`. The inner derivative uses no pool, and its
# caches grow with the `memcpy` that the outer one differentiates.
function ttp_walk_derivative(cells, u)
    du = zero(u)
    ttp_walk_gradient!(ttp_walk!, cells, Enzyme.make_zero(cells), u, du)
    return du[1]
end

@testset "Forward over Reverse differentiates a cache that grows without the pool" begin
    for rows in (1, 4), n in (1, 3, 20)
        cells = ttp_cells(n, rows)
        second = Enzyme.autodiff(Forward, ttp_walk_derivative, Duplicated(cells, Enzyme.make_zero(cells)), Duplicated([0.7], [1.0]))[1]
        @test second ≈ n * sum(2 * k^2 * cos(2 * 0.7 * k) for k in 1:rows)
    end
end
