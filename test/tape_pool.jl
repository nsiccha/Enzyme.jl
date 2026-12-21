using Enzyme, InteractiveUtils, LinearAlgebra, Libdl, Random, Test
using Enzyme: EnzymeRules

# Every block a Reverse derivative frees goes to a pool, and the next derivative that needs a
# cache of a fitting size takes it back instead of calling `malloc`. A block of at least 8 MiB
# goes to a part all threads share (repair `tape_pool`): here the copy a BLAS rule makes of a
# matrix that an integer store after the product may overwrite. A smaller block goes to the
# running thread's part, in a list for its size class (repair `thread_tape_pool`): here the
# buffers of a triangular loop nest, which double while the forward sweep fills them.

const TP = Enzyme.Compiler

@testset "The pool of Reverse caches in native memory" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        @test previous > 0
        @test TP.tape_pool_stats().blocks == 0
        # Turned off, the pool keeps nothing.
        TP.tape_pool_free(TP.tape_pool_malloc(UInt(4096)))
        @test TP.tape_pool_stats() == (; blocks = 0, bytes = 0, limit = 0)
        TP.tape_pool_limit!(64 << 20)
        big = UInt(20 << 20)
        p = TP.tape_pool_malloc(big)
        @test p != C_NULL
        TP.tape_pool_free(p)
        @test TP.tape_pool_stats().blocks == 1
        # A fitting request takes the shared block back.
        q = TP.tape_pool_malloc(big - 4096)
        @test q == p
        @test TP.tape_pool_stats().blocks == 0
        # A request much smaller than any shared block does not take it.
        TP.tape_pool_free(q)
        r = TP.tape_pool_malloc(UInt(9 << 20))
        @test r != q
        @test TP.tape_pool_stats().blocks == 1
        TP.tape_pool_free(r)
        @test TP.tape_pool_stats().blocks == 2
        # A smaller block goes to this thread's part, at the size of its class, and a request of
        # that class takes it back.
        s = TP.tape_pool_malloc(UInt(4000))
        @test TP.tape_block_size(s) >= 4096
        TP.tape_pool_free(s)
        @test TP.tape_pool_stats().blocks == 3
        @test TP.tape_pool_malloc(UInt(3900)) == s
        TP.tape_pool_free(s)
        # A request takes a block of up to four classes above its own (twice its size), not more.
        @test TP.tape_pool_malloc(UInt(2048)) == s
        TP.tape_pool_free(s)
        t = TP.tape_pool_malloc(UInt(1024))
        @test t != s
        TP.tape_pool_free(t)
        @test TP.tape_pool_stats().blocks == 4
        # A block that the pool did not lend goes back to the C library.
        TP.tape_pool_free(Libc.malloc(UInt(4000)))
        @test TP.tape_pool_stats().blocks == 4
        # The limit holds the shared blocks, the oldest going to make room.
        blocks = [TP.tape_pool_malloc(UInt(20 << 20)) for _ in 1:4]
        foreach(TP.tape_pool_free, blocks)
        stats = TP.tape_pool_stats()
        @test stats.bytes <= 64 << 20
        @test stats.blocks <= 5
        # A block larger than the limit is freed.
        TP.tape_pool_free(TP.tape_pool_malloc(UInt(80 << 20)))
        @test TP.tape_pool_stats().bytes <= 64 << 20
        # The limit holds the threads' parts as well: what does not fit goes back to the C library.
        TP.tape_pool_limit!(1 << 20)
        @test TP.tape_pool_stats().bytes <= 1 << 20
        blocks = [TP.tape_pool_malloc(UInt(64 << 10)) for _ in 1:32]
        foreach(TP.tape_pool_free, blocks)
        stats = TP.tape_pool_stats()
        @test stats.bytes <= 1 << 20
        @test stats.blocks >= 8
        TP.tape_pool_free(C_NULL)
        TP.tape_pool_limit!(0)
        @test TP.tape_pool_stats() == (; blocks = 0, bytes = 0, limit = 0)
        TP.tape_pool_limit!(previous)
        @test_throws ArgumentError TP.tape_pool_limit!(-1)
    end
end

# A thread takes and releases the lock of its own part for every cache, nearly always without
# waiting, so that must cost little: one atomic swap, no second one to release it, and no calls
# that hold off finalizers (repair `cheap_tape_shard_lock`).
function tpl_sync(f, types)
    ir = sprint(io -> code_llvm(io, f, types; debuginfo = :none))
    return (; swaps = count("atomicrmw xchg", ir), finalizers = count("finalizers", ir))
end

mutable struct TPLCounter
    n::Int
end
# Add to `counter` in a load and a store, which lose updates unless the lock keeps others out.
function tpl_count!(counter, l, rounds)
    for _ in 1:rounds
        lock(l)
        n = counter.n
        ccall(:jl_cpu_pause, Cvoid, ())
        counter.n = n + 1
        unlock(l)
    end
    return nothing
end

@testset "The lock of a thread's part" begin
    for (f, types) in (
            (TP.pop_tape_block!, (TP.TapeShard, Int)),
            (TP.push_tape_block!, (TP.TapeShard, Int, Ptr{Cvoid})),
            (TP.pop_tracked_tape!, (TP.TrackedTapeShard, TP.TrackedTapeKind)),
            (TP.push_tracked_tape!, (TP.TrackedTapeShard, TP.TrackedTapeKind, Any)),
        )
        @test tpl_sync(f, types) == (; swaps = 1, finalizers = 0)
    end
    counter, l = TPLCounter(0), TP.TapeShardLock()
    @sync for _ in 1:4
        Threads.@spawn tpl_count!(counter, l, 100_000)
    end
    @test counter.n == 400_000
    @test l.held == 0
end

# Its size classes: a request takes a class at least its size, a freed block goes to a class at
# most its size, and a block of a class's size from this C library returns to that class.
@testset "The size classes of the threads' parts" begin
    sizes = [TP.tape_class_size(c) for c in 1:TP.TAPE_POOL_CLASSES]
    @test sizes[1] == 16
    @test sizes[end] < TP.TAPE_POOL_SHARED_BYTES <= 2 * sizes[end]
    @test all(>=(16), diff(Int.(sizes)))
    requests = UInt[0:5000; sizes; sizes .- 1; sizes .+ 1; [UInt(k) << 16 + 7 for k in 1:100]]
    @test all(requests) do n
        n > sizes[end] && return true
        c = TP.tape_class_above(n)
        return TP.tape_class_size(c) >= n && (c == 1 || TP.tape_class_size(c - 1) < n)
    end
    @test all([UInt(16):UInt(5000); sizes; sizes .+ 1; [UInt(k) << 16 + 7 for k in 1:100]]) do n
        n >= TP.TAPE_POOL_SHARED_BYTES && return true
        c = TP.tape_class_below(n)
        return TP.tape_class_size(c) <= n && (c == TP.TAPE_POOL_CLASSES || TP.tape_class_size(c + 1) > n)
    end
    if TP.tape_pool_supported()
        returns = map(1:TP.TAPE_POOL_CLASSES) do c
            p = Libc.malloc(TP.tape_class_size(c))
            back = TP.tape_class_below(TP.tape_block_size(p))
            Libc.free(p)
            return c <= back <= c + TP.TAPE_POOL_CLASS_REACH
        end
        @test all(returns)
    end
end

# The rounds of the loop in `tape_pool_free` for a block of class `c` that `shard` lent: whether
# the block was kept, or `nothing` if the loop is still at it after many.
function tpq_give(pool, shard, c)
    ptr = Libc.malloc(TP.tape_class_size(c))
    TP.record_tape_loan!(shard, ptr)
    for _ in 1:1000
        TP.push_tape_block!(shard, c, ptr) == TP.TAPE_BLOCK_KEPT && return true
        TP.make_tape_room!(pool, shard, c) || (Libc.free(ptr); return false)
    end
    Libc.free(ptr)
    return nothing
end

# A part that asks for room while the pool is near its limit has the quotas of the others
# trimmed. Trimmed itself, it got only what it had lacked before that, the block did not fit, and
# the next round did the same: the gradient never returned.
@testset "A block given back to a nearly full pool is kept or freed" begin
    c = TP.tape_class_above(UInt(4096))
    size = Int(TP.tape_class_size(c))
    outcomes = map(Iterators.product(0:2, 0:(size >> 3):(size - 1), 0:(size >> 3):(2size), 0:(size >> 1):size)) do (held, unused, left, others)
        shard, other = TP.TapeShard(), TP.TapeShard()
        shard.quota = held * size
        kept = all(_ -> tpq_give(nothing, shard, c) === true, 1:held)
        shard.quota += unused
        other.quota = others
        reserved = shard.quota + other.quota
        pool = TP.TapePool(Threads.SpinLock(), Ptr{Cvoid}[], UInt[], 0, 0, TP.TapeShard[shard, other], reserved, reserved + left)
        outcome = tpq_give(pool, shard, c)
        books = pool.reserved == shard.quota + other.quota <= pool.limit && shard.bytes <= shard.quota
        # It fits where the limit has room for it beside what the parts hold.
        fits = (held + 1) * size <= pool.limit
        TP.empty_tape_shards!(pool)
        return kept && books && outcome === fits
    end
    @test all(outcomes)
end

# A pool that kept every block it was given, freeing a block of the largest other class to make
# room, filled with small blocks that no gradient took back; a large block given back freed
# small blocks one at a time until it fitted, and the C library could not reuse the memory
# between those it kept (repair `lent_tape_blocks`). Now a part keeps a block only if it lent
# it, and a full pool frees the block it is given.
function tpf_lend(sizes)
    blocks = [TP.tape_pool_malloc(UInt(n)) for n in sizes]
    foreach(TP.tape_pool_free, blocks)
    return blocks
end

@testset "A full pool keeps what it holds" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        try
            for (held, given) in ((64 << 10, 4096), (4096, 64 << 10))
                TP.tape_pool_limit!(0)
                TP.tape_pool_limit!(1 << 20)
                tpf_lend(fill(held, (2 << 20) ÷ held))
                full = TP.tape_pool_stats()
                @test full.bytes > (1 << 20) - 2 * held
                # Another class, given back to the full pool, is freed; nothing it holds is.
                tpf_lend(fill(given, 4))
                @test TP.tape_pool_stats() == full
                # What it holds, the next gradient takes back and gives back again.
                tpf_lend(fill(held, full.blocks))
                @test TP.tape_pool_stats() == full
            end
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

@testset "A block goes back to the part that lent it" begin
    c = TP.tape_class_above(UInt(100))
    lender, other = TP.TapeShard(), TP.TapeShard()
    pool = TP.TapePool(Threads.SpinLock(), Ptr{Cvoid}[], UInt[], 0, 0, TP.TapeShard[lender, other], 0, 1 << 20)
    lent = map(1:100) do _
        @test TP.pop_tape_block!(lender, c) == C_NULL
        ptr = Libc.malloc(TP.tape_class_size(c))
        TP.record_tape_loan!(lender, ptr)
        return ptr
    end
    @test lender.lending == 100
    # A block of the same class that the other part lent does not make it keep these.
    own = Libc.malloc(TP.tape_class_size(c))
    TP.record_tape_loan!(other, own)
    # Freed on another thread.
    for ptr in lent
        @test TP.return_tape_block!(pool, other, c, ptr) == TP.TAPE_BLOCK_NOT_LENT
        @test TP.return_tape_block_elsewhere!(pool, other, c, ptr)
    end
    @test TP.return_tape_block!(pool, other, c, own) == TP.TAPE_BLOCK_KEPT
    @test (lender.count, other.count, lender.lending, other.lending) == (100, 1, 0, 0)
    # The lender takes them again.
    @test all(_ -> TP.pop_tape_block!(lender, c) in lent, 1:100)
    @test TP.pop_tape_block!(other, c) == own
    # A block that no part lent is not kept, although both parts lent blocks of its class.
    stray = Libc.malloc(TP.tape_class_size(c))
    @test TP.return_tape_block!(pool, other, c, stray) == TP.TAPE_BLOCK_NOT_LENT
    @test !TP.return_tape_block_elsewhere!(pool, other, c, stray)
    Libc.free(stray)
    foreach(Libc.free, lent)
    Libc.free(own)
    # A large block a part has none of it takes from another part.
    big = TP.tape_class_above(TP.TAPE_POOL_ELSEWHERE_BYTES)
    ptr = Libc.malloc(TP.tape_class_size(big))
    TP.record_tape_loan!(other, ptr)
    @test TP.return_tape_block!(pool, other, big, ptr) == TP.TAPE_BLOCK_KEPT
    @test TP.pop_tape_block!(lender, big) == C_NULL
    @test TP.take_tape_block_elsewhere!(pool, lender, big) == ptr
    @test other.count == 0
    Libc.free(ptr)
end

# A part's table of the blocks it lent against a `Set`, over many loans that come back in any
# order: every loan is found while it is out, and none after.
@testset "The loans of a thread's part" begin
    rng = Random.MersenneTwister(1)
    for (addresses, most) in ((40, 30), (5000, 1000))
        shard, model = TP.TapeShard(), Set{Ptr{Cvoid}}()
        found = map(1:20_000) do _
            ptr = Ptr{Cvoid}(UInt(16) * rand(rng, 1:addresses))
            if length(model) < most && rand(rng, Bool)
                # Again where the C library freed the block and `malloc` gave it out once more.
                TP.lend_tape_block!(shard, ptr)
                push!(model, ptr)
            else
                loan = TP.find_tape_loan((@atomic shard.loans), ptr)
                (loan != 0) == (ptr in model) || return false
                loan == 0 || TP.end_tape_loan!(shard, loan)
                delete!(model, ptr)
            end
            return shard.lending == length(model)
        end
        @test all(found)
        @test all(ptr -> TP.find_tape_loan((@atomic shard.loans), ptr) != 0, model)
    end
    # A concurrent reader may have fetched the old table just before a resize. It must
    # still be readable after the writer publishes the new one.
    shard = TP.TapeShard()
    GC.@preserve shard begin
        original = @atomic shard.loans
        capacity = 3 * TP.TAPE_LOANS_MOST ÷ 4
        for i in 1:capacity
            TP.lend_tape_block!(shard, Ptr{Cvoid}(UInt(16) * i))
        end
        @test shard.lending == capacity
        @test original != (@atomic shard.loans)
        @test TP.find_tape_loan(original, Ptr{Cvoid}(UInt(16))) != 0
        # At the limit the next loan replaces the old records. No block is freed here.
        ptr = Ptr{Cvoid}(UInt(16) * (capacity + 1))
        TP.lend_tape_block!(shard, ptr)
        @test shard.lending == 1
        @test TP.find_tape_loan((@atomic shard.loans), ptr) != 0
        @test TP.find_tape_loan((@atomic shard.loans), Ptr{Cvoid}(UInt(16))) == 0
    end
end

# Several workers return different blocks to one lender. Force collisions across the
# end of the table so every deletion can shift entries that another worker is reading.
function tpl_concurrent_returns()
    shard = TP.TapeShard()
    mask = UInt(TP.TAPE_LOANS_FIRST - 1)
    blocks = Ptr{Cvoid}[]
    for address in UInt(16):UInt(16):UInt(1 << 20)
        TP.tape_loan_slot(address, mask) == mask || continue
        push!(blocks, Ptr{Cvoid}(address))
        length(blocks) == 40 && break
    end
    length(blocks) == 40 || return false
    found = Vector{Bool}(undef, length(blocks))
    GC.@preserve shard begin
        loans = @atomic shard.loans
        for _ in 1:500
            for ptr in blocks
                TP.lend_tape_block!(shard, ptr)
            end
            Threads.@threads :static for i in eachindex(blocks)
                ptr = blocks[i]
                found[i] = TP.find_tape_loan(loans, ptr, true) != 0
                TP.forget_tape_loan!(shard, ptr)
            end
            all(found) && shard.lending == 0 || return false
        end
    end
    return true
end

@testset "Concurrent returns to one part" begin
    @test tpl_concurrent_returns()
end

# The 64-byte cache lines that hold what a part's thread writes for every cache.
function tpl_lines(part::T) where {T}
    address = UInt(pointer_from_objref(part))
    first, last = address + fieldoffset(T, 2), address + fieldoffset(T, fieldcount(T)) - 1
    lines = Set((first ÷ 64):(last ÷ 64))
    push!(lines, (UInt(pointer_from_objref(part.lock)) + fieldoffset(TP.TapeShardLock, 2)) ÷ 64)
    if hasfield(T, :loans)
        loans = @atomic part.loans
        bytes = sizeof(UInt) * (unsafe_load(loans) + TP.TAPE_LOANS_START)
        union!(lines, (UInt(loans) ÷ 64):((UInt(loans) + bytes - 1) ÷ 64))
    end
    return lines
end

# The parts are made one after another when Enzyme loads. A part's counts shared a cache line
# with the next part's fields, so that two threads that each took their own caches slowed each
# other down (repair `padded_tape_shards`).
@testset "The parts of two threads share no cache line" begin
    for T in (TP.TapeShard, TP.TrackedTapeShard)
        parts = [T() for _ in 1:32]
        lines = map(tpl_lines, parts)
        @test length(union(lines...)) == sum(length, lines)
    end
end

# A gradient whose tasks take caches on one thread and free them on another.
@testset "Blocks freed on another thread do not pile up" begin
    if TP.tape_pool_supported() && Threads.nthreads() >= 2
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            sizes = [UInt(16 + 16 * (i % 8)) for i in 1:200]
            push!(sizes, UInt(256 << 10), UInt(1 << 20))
            blocks = Ptr{Cvoid}[]
            for _ in 1:100
                Threads.@threads :static for i in 1:2
                    i == 1 && append!(blocks, TP.tape_pool_malloc.(sizes))
                end
                Threads.@threads :static for i in 1:2
                    i == 2 && foreach(TP.tape_pool_free, blocks)
                end
                empty!(blocks)
            end
            @test TP.tape_pool_stats().blocks <= length(sizes)
            # Taken on the other thread, the large ones come from the first thread's part.
            before = TP.tape_pool_stats()
            Threads.@threads :static for i in 1:2
                i == 2 && append!(blocks, TP.tape_pool_malloc.(sizes[(end - 1):end]))
            end
            @test TP.tape_pool_stats().blocks == before.blocks - 2
            foreach(TP.tape_pool_free, blocks)
            @test TP.tape_pool_stats() == before
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# The caches of one call of a gradient whose sizes differ from call to call.
tpd_sizes(call) = [UInt(8 * (5 + (37 * (call % 8) + 11 * i) % 400)) for i in 1:60]

# A call in which the C library frees one cache of the pool, and the pool is given one block that
# the C library allocated, as when Julia's runtime grows an array whose buffer came from `malloc`.
function tpd_foreign(call)
    sizes = tpd_sizes(call)
    blocks = map(sizes) do n
        ptr = TP.tape_pool_malloc(n)
        return n % 3 == 0 ? TP.tape_pool_realloc(ptr, 4n) : ptr
    end
    TP.tape_pool_free(Libc.malloc(first(sizes)))
    Libc.free(pop!(blocks))
    foreach(TP.tape_pool_free, blocks)
    return TP.tape_pool_stats().blocks
end

# A part that counted what it lent by class kept blocks of others in place of its own, and
# never freed the blocks that piled up in the classes the next call took none from (repair
# `exact_tape_loans`).
@testset "Blocks that others lent or freed do not pile up" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            blocks = map(tpd_foreign, 1:2000)
            @test maximum(blocks[201:end]) <= maximum(blocks[1:200])
            # Two tasks that each take their own caches, and in every third call free the
            # other's, as when both moved to the other thread.
            if Threads.nthreads() >= 2
                TP.tape_pool_limit!(0)
                TP.tape_pool_limit!(64 << 20)
                held = [Ptr{Cvoid}[], Ptr{Cvoid}[]]
                blocks = map(1:400) do call
                    Threads.@threads :static for i in 1:2
                        append!(held[i], TP.tape_pool_malloc.(tpd_sizes(call + 3i)))
                    end
                    Threads.@threads :static for i in 1:2
                        taken = held[call % 3 == 0 ? 3 - i : i]
                        foreach(TP.tape_pool_free, taken)
                        empty!(taken)
                    end
                    return TP.tape_pool_stats().blocks
                end
                @test maximum(blocks[101:end]) <= maximum(blocks[1:100])
            end
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# Derivatives call the pool through C entry points that Enzyme's JIT defines at load. Before
# Julia 1.12, a `@cfunction` compiled into Enzyme's package image boxed the size and both
# pointers on every call (48 bytes per malloc/free pair).
const TPE_MALLOC = Ref(C_NULL)
const TPE_FREE = Ref(C_NULL)
const TPE_REALLOC = Ref(C_NULL)

tpe_pair(n::Csize_t) = ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), ccall(TPE_MALLOC[], Ptr{Cvoid}, (Csize_t,), n))

# A block of `n` bytes that `realloc` grows to `2n`, then frees.
function tpe_grown(n::Csize_t)
    p = ccall(TPE_MALLOC[], Ptr{Cvoid}, (Csize_t,), n)
    p = ccall(TPE_REALLOC[], Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t), p, 2n)
    return ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), p)
end

function tpe_pair_bytes(n::Csize_t, pair::F = tpe_pair) where {F}
    for _ in 1:3
        pair(n)
    end
    return @allocated pair(n)
end

@testset "The pool's entry points in the JIT allocate nothing" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        TPE_MALLOC[] = pointer(TP.JIT.lookup("enzyme_tape_pool_malloc"))
        TPE_FREE[] = pointer(TP.JIT.lookup("enzyme_tape_pool_free"))
        TPE_REALLOC[] = pointer(TP.JIT.lookup("enzyme_tape_pool_realloc"))
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            # A size above the values that `jl_box_uint64` caches, so boxing would show.
            @test tpe_pair_bytes(Csize_t(20 << 20)) == 0
            @test TP.tape_pool_stats().blocks == 1
            @test tpe_pair_bytes(Csize_t(4096)) == 0
            @test TP.tape_pool_stats().blocks == 2
            # The grown block and the one it grew from both come back.
            @test tpe_pair_bytes(Csize_t(4096), tpe_grown) == 0
            @test TP.tape_pool_stats().blocks == 3
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# A cache of a loop whose trip count is known only once it ends grows with `realloc` (repair
# `tape_pool_realloc`): the larger block comes from the pool, and the smaller one goes back.
tpa_fill!(p::Ptr{Cvoid}, n) = (foreach(i -> unsafe_store!(Ptr{UInt8}(p), i % UInt8, i), 1:n); p)
tpa_holds(p::Ptr{Cvoid}, n) = all(i -> unsafe_load(Ptr{UInt8}(p), i) == i % UInt8, 1:n)

@testset "realloc takes a larger block from the pool and gives the smaller one back" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            # From no block, a new one, as `malloc` would give.
            p = TP.tape_pool_realloc(C_NULL, Csize_t(100))
            held = Int(TP.tape_block_size(p))
            @test held >= 100
            tpa_fill!(p, held)
            # A block that holds the size already stays.
            @test TP.tape_pool_realloc(p, Csize_t(held)) == p
            @test TP.tape_pool_stats().blocks == 0
            # A larger one holds what the block held, and the block goes to the pool.
            q = TP.tape_pool_realloc(p, Csize_t(5000))
            @test q != p
            @test tpa_holds(q, held)
            @test TP.tape_pool_stats().blocks == 1
            TP.tape_pool_free(q)
            @test TP.tape_pool_stats().blocks == 2
            # The next cache starts with the small block, and grows into the larger one.
            @test TP.tape_pool_malloc(Csize_t(100)) == p
            @test TP.tape_pool_realloc(p, Csize_t(5000)) == q
            @test TP.tape_pool_stats().blocks == 1
            # Into a shared block and back to the pool.
            tpa_fill!(q, 5000)
            r = TP.tape_pool_realloc(q, Csize_t(20 << 20))
            @test tpa_holds(r, 5000)
            TP.tape_pool_free(r)
            @test TP.tape_pool_stats().blocks == 3
            # Turned off, the C library's `realloc`.
            TP.tape_pool_limit!(0)
            s = TP.tape_pool_realloc(tpa_fill!(TP.tape_pool_malloc(Csize_t(64)), 64), Csize_t(1 << 16))
            @test tpa_holds(s, 64)
            TP.tape_pool_free(s)
            @test TP.tape_pool_stats() == (; blocks = 0, bytes = 0, limit = 0)
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# A 36 MB matrix: above glibc's largest mmap threshold (32 MiB), which serves a
# smaller block from its heap once a block that large was freed.
const TPD_N, TPD_D = 45_000, 100

struct TPDMallInfo
    arena::Csize_t
    ordblks::Csize_t
    smblks::Csize_t
    hblks::Csize_t
    hblkhd::Csize_t
    usmblks::Csize_t
    fsmblks::Csize_t
    uordblks::Csize_t
    fordblks::Csize_t
    keepcost::Csize_t
end

const TPD_MALLINFO2 = Ref{Ptr{Cvoid}}(C_NULL)
# The native bytes in use (glibc's uordblks + hblkhd), read in the reverse pass:
# a copy of the matrix that is not pooled is new memory there, while a pooled
# block was in use before the gradient began.
const TPD_LIVE_IN_REVERSE = Ref(0)
tpd_live() = (info = ccall(TPD_MALLINFO2[], TPDMallInfo, ()); Int(info.uordblks + info.hblkhd))

@noinline tpd_probe(x::Float64) = x + 0.0

function EnzymeRules.augmented_primal(config, ::Const{typeof(tpd_probe)}, ::Type{RT}, x::Active) where {RT}
    primal = EnzymeRules.needs_primal(config) ? x.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
function EnzymeRules.reverse(config, ::Const{typeof(tpd_probe)}, dret::Active, tape, x::Active)
    TPD_MALLINFO2[] != C_NULL && (TPD_LIVE_IN_REVERSE[] = tpd_live())
    return (dret.val,)
end

# An integer store after the product: the matrix is copied.
function tpd_counter(u, X, y, count)
    mul!(y, X, u)
    count[] += 1
    return tpd_probe(sum(abs2, y))
end

function tpd_gradient(X, u)
    du = zero(u)
    y, dy = zeros(TPD_N), zeros(TPD_N)
    GC.gc()
    before = TPD_MALLINFO2[] == C_NULL ? 0 : tpd_live()
    autodiff(Reverse, tpd_counter, Active, Duplicated(u, du), Const(X), Duplicated(y, dy), Const(Ref(0)))
    return du, TPD_LIVE_IN_REVERSE[] - before
end

function tpd_gradient!(du, u, X)
    fill!(du, 0.0)
    autodiff(Reverse, tpd_counter, Active, Duplicated(u, du), Const(X), Duplicated(zeros(TPD_N), zeros(TPD_N)), Const(Ref(0)))
    return nothing
end

@testset "A large copy of a matrix comes from the pool" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    TPD_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    X = [sin(0.37i + 1.3j) / 8 for i in 1:TPD_N, j in 1:TPD_D]
    u = [0.1 * sin(k) for k in 1:TPD_D]
    expected = 2 .* (X' * (X * u))
    matrix_bytes = sizeof(X)

    previous = TP.tape_pool_limit!(0)
    try
        du, _ = tpd_gradient(X, u)
        @test du ≈ expected rtol = 1.0e-12
        if TP.tape_pool_supported() && TPD_MALLINFO2[] != C_NULL
            # Without the pool every gradient allocates the copy anew.
            _, live = tpd_gradient(X, u)
            @test live >= matrix_bytes
            TP.tape_pool_limit!(1 << 30)
            tpd_gradient(X, u)
            @test TP.tape_pool_stats().blocks >= 1
            # With it the copy reuses the block the last gradient freed.
            du, live = tpd_gradient(X, u)
            @test du ≈ expected rtol = 1.0e-12
            @test live < matrix_bytes ÷ 2
            @test TP.tape_pool_stats().blocks >= 1
        end

        # Forward over Reverse: the inner derivative may be differentiated
        # again, so it does not use the pool, and the product is right.
        TP.tape_pool_limit!(1 << 30)
        v = [cos(0.3k) for k in eachindex(u)]
        du, ddu = zero(u), zero(u)
        autodiff(Forward, Const(tpd_gradient!), Const, Duplicated(du, ddu), Duplicated(u, v), Const(X))
        @test du ≈ expected rtol = 1.0e-12
        @test ddu ≈ 2 .* (X' * (X * v)) rtol = 1.0e-12
    finally
        TP.tape_pool_limit!(previous)
    end
end

@testset "A derivative's report names a pooled cache as malloc" begin
    X = [sin(0.37i + 1.3j) / 8 for i in 1:TPD_N, j in 1:TPD_D]
    u = [0.1 * sin(k) for k in 1:TPD_D]
    report = Enzyme.derivative_report() do
        tpd_gradient(X, u)
    end
    findings = [f for d in report.derivatives if d.findings !== nothing for f in d.findings]
    @test !isempty(findings)
    @test any(f -> f.kind === :native_allocation && f.callee == "malloc", findings)
    @test !any(f -> occursin("enzyme_tape", f.callee), findings)
end

# A triangular loop nest, as in a Cholesky factorization: its inner loops run for a number of
# iterations that changes with the outer one, so their caches are packed ragged caches, which
# double while the forward sweep fills them, each below 8 MiB. `P` and `L` belong to the
# caller, so the gradient allocates nothing else.
function tpr_chol!(L, P, H, K)
    for h in 1:H
        o = (h - 1) * K * K
        for j in 1:K
            s = P[o + (j - 1) * K + j]
            for k in 1:(j - 1)
                s -= L[o + (k - 1) * K + j] * L[o + (k - 1) * K + j]
            end
            d = sqrt(s)
            L[o + (j - 1) * K + j] = d
            for i in (j + 1):K
                t = P[o + (j - 1) * K + i]
                for k in 1:(j - 1)
                    t -= L[o + (k - 1) * K + i] * L[o + (k - 1) * K + j]
                end
                L[o + (j - 1) * K + i] = t / d
            end
        end
    end
    return L
end

function tpr_logdet(P, L, H, K)
    tpr_chol!(L, P, H, K)
    s = 0.0
    for h in 1:H, j in 1:K
        s += log(L[(h - 1) * K * K + (j - 1) * K + j])
    end
    return s
end

const TPR_H, TPR_K = 6, 23

function tpr_matrices()
    P = zeros(TPR_H * TPR_K * TPR_K)
    for h in 1:TPR_H, j in 1:TPR_K, i in 1:TPR_K
        P[(h - 1) * TPR_K * TPR_K + (j - 1) * TPR_K + i] = i == j ? TPR_K + 1.0 + h / 7 : 0.3 / (1 + abs(i - j) + h)
    end
    return P
end

function tpr_gradient!(dP, dL, P, L)
    fill!(dP, 0.0)
    fill!(dL, 0.0)
    autodiff(Reverse, tpr_logdet, Active, Duplicated(P, dP), Duplicated(L, dL), Const(TPR_H), Const(TPR_K))
    return dP
end

@testset "A repeated gradient takes its growing caches from the pool" begin
    P = tpr_matrices()
    L, dP, dL = zero(P), zero(P), zero(P)
    previous = TP.tape_pool_limit!(0)
    try
        expected = copy(tpr_gradient!(dP, dL, P, L))
        TP.tape_pool_limit!(previous)
        if TP.tape_pool_supported()
            tpr_gradient!(dP, dL, P, L)
            tpr_gradient!(dP, dL, P, L)
            before = TP.tape_pool_stats()
            @test before.blocks > 0
            # Every block the gradient frees comes back, and a block it took from `malloc`
            # would be one more: the pool holds the same after the gradient, so it took every
            # cache from the pool.
            @test reinterpret(UInt64, tpr_gradient!(dP, dL, P, L)) == reinterpret(UInt64, expected)
            @test TP.tape_pool_stats() == before
        end
        # On every thread the same gradient, each taking its caches from its own part.
        n = Threads.nthreads()
        results = [zero(P) for _ in 1:n]
        Threads.@threads :static for i in 1:n
            for _ in 1:3
                tpr_gradient!(results[i], zero(P), P, zero(P))
            end
        end
        @test all(r -> reinterpret(UInt64, r) == reinterpret(UInt64, expected), results)
        if TP.tape_pool_supported() && n > 1
            held = [shard.count for shard in TP.tape_pool.shards]
            @test count(>(0), held) >= min(n, length(held))
        end
    finally
        TP.tape_pool_limit!(previous)
    end
end

# A loop that stops at a value it reads: its trip count is known only once it ends, so the
# cache of `s`, which the reverse sweep needs from every iteration, grows with `realloc` while
# it runs (repair `tape_pool_realloc`). Before the repair, its first block was gone and the
# grown one came back to the pool at a size that no request asks for: one block more on every
# gradient, until the pool held its limit (snag `tape-pool-keeps-3730f09f`).
function tpg_grow(x)
    s = 0.0
    i = 1
    @inbounds while i <= length(x) && x[i] > -1.0e300
        s = sin(s) + x[i]
        i += 1
    end
    return s
end

function tpg_gradient!(dx, x)
    fill!(dx, 0.0)
    autodiff(Reverse, tpg_grow, Active, Duplicated(x, dx))
    return dx
end

@testset "A cache that grows with realloc goes back to the pool" begin
    x = collect(range(0.1, 1.0; length = 30_000))
    dx = zero(x)
    previous = TP.tape_pool_limit!(0)
    try
        expected = copy(tpg_gradient!(dx, x))
        if TP.tape_pool_supported()
            TP.tape_pool_limit!(1 << 30)
            tpg_gradient!(dx, x)
            before = TP.tape_pool_stats()
            @test before.blocks > 0
            for _ in 1:5
                @test reinterpret(UInt64, tpg_gradient!(dx, x)) == reinterpret(UInt64, expected)
            end
            @test TP.tape_pool_stats() == before
            # The report names the pooled call as the `realloc` it replaces.
            report = Enzyme.derivative_report() do
                tpg_gradient!(dx, x)
            end
            callees = [f.callee for d in report.derivatives if d.findings !== nothing for f in d.findings]
            @test "realloc" in callees
            @test !any(c -> occursin("enzyme_tape", c), callees)
        end
    finally
        TP.tape_pool_limit!(previous)
    end
end
