# Reuse of the Reverse caches in native memory (repairs `tape_pool` and `thread_tape_pool`).
#
# A numeric cache of a Reverse derivative is native memory: `julia_allocator` emits a `malloc`
# and `julia_deallocator` a `free`. A cache that grows while a loop runs, such as a packed
# ragged cache, moves to a block twice as large each time it fills, again with `malloc` and
# `free`. A repeated gradient makes every one of these blocks again. glibc serves a block above
# its mmap threshold (at most 32 MiB) with fresh pages from the kernel and returns them on
# `free`, so a cache that large, such as the copy a BLAS rule makes of a matrix the function may
# overwrite later, costs a page fault per 4 KiB on every gradient: many times the copy itself
# (with one BLAS thread on strato2, a 173 MB matrix took 136 ms to copy into new memory and 9 ms
# into memory that already held it). Where smaller blocks go back to the kernel as well, as they
# do with `MALLOC_MMAP_THRESHOLD_=131072`, the same holds for every growing cache: a blocked
# Cholesky factorization that allocated 47 caches below 8 MiB per gradient took 3,223 page
# faults per gradient there, and none with those caches in this pool.
#
# Every block a derivative frees goes to a pool instead, and the next derivative that allocates
# a cache of a fitting size takes it back:
#
# - A block of at least `TAPE_POOL_SHARED_BYTES` goes to the part that all threads share
#   (repair `tape_pool`). It keeps at most `TAPE_POOL_SLOTS` blocks, frees the oldest to make
#   room, and hands out the smallest block that holds a request and is at most a quarter larger.
# - A smaller block goes to a thread's part (repair `thread_tape_pool`), into the list of its
#   size class (`tape_class_size`). A gradient takes the blocks its last call on that thread
#   freed, without waiting for gradients on other threads. A block of at least
#   `TAPE_POOL_ELSEWHERE_BYTES` it takes from another thread's part when its own has none: a
#   task may have moved since.
#
# A thread's part keeps a smaller block only if it handed out that very block, from its lists or
# from `malloc`, and the block has not come back (its loans, `TapeShard.loans`; repairs
# `lent_tape_blocks` and `exact_tape_loans`). A block goes to the running thread's part if that
# part lent it, and otherwise to the part of the thread that did: a task that took blocks on one
# thread and freed them after it moved to another gives them back to the part that takes them
# again. A block whose address no part recorded is freed. A full pool frees the block it is
# given rather than other blocks it holds. A pool that kept every block it was given, freeing
# blocks of other classes to make room, filled with tens of millions of small blocks that no
# gradient took back, and glibc, which could not reuse the memory between them, kept growing
# its heap.
#
# A part used to count its loans by class and keep any block of a class it had lent, in place of
# the one it lent. A block that a task took on one thread and freed on another whose part had
# lent a block of that class stayed there, and the block that part had lent went to the first
# part when it came back. Each loan was repaid, but blocks drifted between the parts, a part
# that had given its blocks away took new ones from `malloc` while the others held them, and
# nothing was ever freed: with four threads whose tasks moved, the pool grew by tens of
# thousands of blocks a second. A block from the C library that a derivative freed (one that
# Julia's runtime grew, say) repaid a loan too, and the block that loan was for stayed out of
# the pool for good, so one thread's pool grew in the same way.
#
# A cache of a loop whose trip count is known only once it ends grows with `realloc` instead
# (libEnzyme's dynamic loop caches): its first block comes from `malloc`, and `realloc` moves it
# to a larger block as the loop runs. Such a `realloc` goes to the pool as well (repair
# `tape_pool_realloc`): it takes the larger block from the pool and gives the smaller one back,
# so the pool keeps one block of each size the cache passes through and the next gradient takes
# each of them back. Through the C library's `realloc`, the first block was gone and the grown
# one came back to the pool at a size that no request asks for, since the next gradient starts
# its cache small again: one block more on every gradient, until the pool held its limit.
#
# All parts together keep at most `tape_pool_limit!` bytes. Each thread's part sets aside some
# of the limit for itself (its quota), as the parts of the pool of caches of Julia references
# do (`tracked_tape_pool`), so that a gradient seldom touches what the threads share. A pooled
# block is a block `malloc` allocated: `free` can release it wherever it is, a block may move
# from one thread's part to another's when a gradient that needs a large block finds it there.
#
# The derivative reaches the pool by name: `enzyme_tape_pool_malloc`, `enzyme_tape_pool_free`
# and `enzyme_tape_pool_realloc` are defined in Enzyme's JIT when Enzyme loads (`JIT.__init__`),
# so the code holds no address and a derivative kept in a package image links them in a later
# session.
# A derivative that another derivative may differentiate again does not use the pool, as it
# does not use libEnzyme's tape arena: an outer derivative cannot differentiate the pool's calls.

const TAPE_POOL_SHARED_BYTES = UInt(8) << 20
const TAPE_POOL_SLOTS = 32

# The size classes of the threads' parts: 16, 32, 48 and 64 bytes, then four per power of two
# (80, 96, 112, 128, 160, …) up to 7 MiB, the largest below `TAPE_POOL_SHARED_BYTES`. A class is
# at least 16 bytes larger than the one below it, more than glibc (8) or macOS (none) adds to a
# request of a class's size, so a block of a class's size returns to its class when it is freed.
# Where an allocator adds more, as macOS does above 1008 bytes, the block returns to a class
# above, and a request looks there too (`TAPE_POOL_CLASS_REACH`).
const TAPE_POOL_CLASSES = 71
# A request takes a block of its class or of the next four: at most twice its class's size.
const TAPE_POOL_CLASS_REACH = 4
# A request from a class at least this large that the running thread's part has no block for
# takes one from another thread's part (`take_tape_block_elsewhere!`). That looks into every
# other part, which costs more than `malloc` for a smaller block, but less than the page faults
# that a new block this large may cost.
const TAPE_POOL_ELSEWHERE_BYTES = UInt(64) << 10

@inline tape_class_size(c::Int)::UInt =
    c <= 4 ? UInt(16 * c) : UInt(4 + ((c - 4) & 3)) << (4 + ((c - 4) >> 2))

# The smallest class whose size is at least `n`, for `n` up to the largest class's size.
@inline function tape_class_above(n::UInt)::Int
    n <= 64 && return max(1, Int(cld(n, UInt(16))))
    b = 8 * sizeof(UInt) - 1 - leading_zeros(n - UInt(1))
    return 4 * (b - 5) + Int(cld(n, UInt(1) << (b - 2))) - 4
end

# The largest class whose size is at most `n`, for `n` from 16 to below `TAPE_POOL_SHARED_BYTES`.
@inline function tape_class_below(n::UInt)::Int
    n < 80 && return Int(n >> 4)
    b = 8 * sizeof(UInt) - 1 - leading_zeros(n)
    return 4 * (b - 5) + Int(n >> (b - 2)) - 4
end

# The lock of one thread's part of a pool (`TapeShard` here, `TrackedTapeShard` in
# `tracked_tape_pool`). A thread takes the lock of its own part for every cache, and hardly ever
# waits for it, so what matters is what it costs then: a `Threads.SpinLock` was half or more of
# the time of taking a cache and giving it back (repair `cheap_tape_shard_lock`). Two things make
# a `SpinLock` dearer than this one:
#
# - It is released with an atomic swap, which checks that it was held. A store releases it too.
# - It keeps finalizers from running while it is held, because one that waited for the lock its
#   own thread holds would wait forever. They run where a thread allocates, or at the end of a
#   garbage collection, and a thread that holds this lock does neither: nothing may throw,
#   allocate Julia memory or reach a safepoint before it is released.
#
# It is no `AbstractLock`: on Julia 1.10 a `lock` method for one more of those invalidates the
# compiled code of `print`.
#
# Each thread writes its lock and the counts of its part for every cache, and nothing that
# another thread writes may share a cache line with them (repair `padded_tape_shards`): a line
# that two cores write in turn moves between them on every write. The parts of all threads are
# made one after another when Enzyme loads, so the counts of one part shared a line with the
# fields of the next, which that part's thread reads for every cache. With four threads that
# each took and gave back their own caches, a take and give-back cost 40 to 50 ns on the threads
# whose part shared a line with another's, and 15 to 17 ns alone or where it shared none.
# A Julia object starts at a multiple of 16 bytes, so a 64-byte cache line that holds a field
# reaches at most 56 bytes past either side of it: the fields of a lock or of a part, between
# two paddings of 56 bytes (`CacheLinePad`), share their lines with nothing but the object's own
# padding and type tag.
const CacheLinePad = NTuple{7, UInt64}
cache_line_pad() = ntuple(Returns(UInt64(0)), Val(7))

mutable struct TapeShardLock
    const before::CacheLinePad
    @atomic held::Int
    const after::CacheLinePad
end
TapeShardLock() = TapeShardLock(cache_line_pad(), 0, cache_line_pad())

@inline function Base.lock(l::TapeShardLock)
    while (@atomic :monotonic l.held) != 0 || (@atomicswap :acquire l.held = 1) != 0
        ccall(:jl_cpu_pause, Cvoid, ())
        # A garbage collection need not wait until this thread has the lock.
        ccall(:jl_gc_safepoint, Cvoid, ())
    end
    return nothing
end

@inline function Base.unlock(l::TapeShardLock)
    @atomic :release l.held = 0
    return nothing
end

# One thread's part of the pool. No exceptions, Julia allocations or safepoints while the
# lock is held. Taking or keeping a block must also allocate no Julia memory outside the
# lock. The derivative calls `tape_pool_free` where it used to call `free`.
mutable struct TapeShard
    const before::CacheLinePad
    const lock::TapeShardLock
    # The first block of each class, or `C_NULL`. A block the pool keeps holds the next block of
    # its class in its first word (every class is at least 16 bytes).
    const heads::Vector{Ptr{Cvoid}}
    # The addresses of the blocks this part handed out (from its lists or from `malloc`) that
    # have not come back to the pool, as far as it knows. A block given back to the pool is kept
    # only by the part that lent it. Other threads read this field, which seldom changes, so it
    # shares no cache line with the fields after `between`, which change for every block.
    @atomic loans::Ptr{UInt}
    const between::CacheLinePad
    # How many blocks `loans` holds.
    lending::Int
    # Where in the pool's parts the thread of this part last found the part that lent a block it
    # freed: a task that moved to this thread frees all its blocks here, most from one part.
    # Threads added after initialization can share this part and update the hint concurrently.
    @atomic lender::Int
    # How many blocks the lists hold and their bytes, each block counted at its class's size, at
    # most a quarter below the size `malloc` gave it; and how many bytes the lists may hold.
    count::Int
    bytes::Int
    quota::Int
    const after::CacheLinePad
end
function TapeShard()
    loans = new_tape_loans(TAPE_LOANS_FIRST)
    loans == C_NULL && throw(OutOfMemoryError())
    shard = TapeShard(
        cache_line_pad(), TapeShardLock(), fill(C_NULL, TAPE_POOL_CLASSES), loans, cache_line_pad(),
        0, 1, 0, 0, 0, cache_line_pad(),
    )
    return finalizer(free_tape_loans!, shard)
end

# A part records addresses in an open-addressed table. Word 1 holds the mask (number of
# slots minus one), word 2 points to the previous table, and slots start at TAPE_LOANS_START
# (zero means empty). Writers hold the part's lock. Other threads can probe without that
# lock and recheck a hit under the lock. Keep old tables alive for those readers until the
# part itself is collected. The tables double up to a fixed bound, so together they use
# less than twice the maximum number of slots, plus headers and padding.
#
# A block freed outside the pool leaves a stale entry. If malloc reuses its address, the
# entry can match the new block. It is only a hint about which part should keep the block:
# we never dereference a stored address and always check the returned block's actual size.
const TAPE_LOANS_PAD = 64 ÷ sizeof(UInt)
const TAPE_LOANS_START = TAPE_LOANS_PAD + 1
const TAPE_LOANS_FIRST = 64
const TAPE_LOANS_MOST = 1 << 16

function new_tape_loans(slots::Int, previous::Ptr{UInt} = Ptr{UInt}(C_NULL))::Ptr{UInt}
    # Keep the header off the slots' cache lines and both away from adjacent allocations.
    raw = ccall(:calloc, Ptr{Cvoid}, (Csize_t, Csize_t), slots + 3 * TAPE_LOANS_PAD, sizeof(UInt))
    raw == C_NULL && return Ptr{UInt}(C_NULL)
    loans = Ptr{UInt}(raw) + 64
    unsafe_store!(loans, UInt(slots - 1))
    unsafe_store!(loans, UInt(previous), 2)
    return loans
end

function free_tape_loans!(shard::TapeShard)
    # At process exit Julia runs finalizers even on live objects. Other finalizers can
    # still use the global pool then.
    shard in tape_pool.shards && return nothing
    loans = @atomic :acquire shard.loans
    while loans != C_NULL
        previous = Ptr{UInt}(unsafe_load(loans, 2))
        Libc.free(loans - 64)
        loans = previous
    end
    return nothing
end

# The slot, counted from 0, where a table whose mask is `mask` looks for `ptr` first.
@inline tape_loan_slot(ptr::UInt, mask::UInt) = UInt(((ptr >> 4) * 0x9e3779b97f4a7c15) >> 40) & mask

# The word in `loans` that holds `ptr`, or 0. A remote search is only a membership test.
# If it races with a deletion, an entry can move back into a slot we already passed.
# On a miss retrace the probe in reverse. Entries only move towards their home slot in
# this table, and the writer publishes each move before overwriting the old slot.
@inline function find_tape_loan(loans::Ptr{UInt}, ptr::Ptr{Cvoid}, remote::Bool = false)::Int
    mask = unsafe_load(loans, 1, :monotonic)
    i = tape_loan_slot(UInt(ptr), mask)
    probed = 0
    for _ in 0:mask
        held = unsafe_load(loans, i + TAPE_LOANS_START, remote ? :acquire : :monotonic)
        held == UInt(ptr) && return Int(i) + TAPE_LOANS_START
        held == 0 && break
        i = (i + 1) & mask
        probed += 1
    end
    if remote
        for _ in 1:probed
            i = (i - 1) & mask
            unsafe_load(loans, i + TAPE_LOANS_START, :acquire) == UInt(ptr) && return Int(i) + TAPE_LOANS_START
        end
    end
    return 0
end

# Record that `shard`, whose lock is held, lent the block at `ptr`. A block that the C library
# freed instead of the pool is still recorded when `malloc` gives its address out again.
@inline function lend_tape_block!(shard::TapeShard, ptr::Ptr{Cvoid})
    loans = @atomic :monotonic shard.loans
    mask = unsafe_load(loans, 1)
    if 4 * (shard.lending + 1) > 3 * (mask + 1)
        loans = grow_tape_loans!(shard)
        mask = unsafe_load(loans, 1)
    end
    i = tape_loan_slot(UInt(ptr), mask)
    while true
        held = unsafe_load(loans, i + TAPE_LOANS_START)
        held == 0 && break
        held == UInt(ptr) && return nothing
        i = (i + 1) & mask
    end
    unsafe_store!(loans, UInt(ptr), i + TAPE_LOANS_START, :release)
    shard.lending += 1
    return nothing
end

# The table of `shard`, whose lock is held, with room for one more loan: twice as large, or
# emptied once it is as large as it gets or no larger one can be had.
@noinline function grow_tape_loans!(shard::TapeShard)::Ptr{UInt}
    loans = @atomic :monotonic shard.loans
    slots = Int(unsafe_load(loans, 1)) + 1
    larger = slots < TAPE_LOANS_MOST ? new_tape_loans(2slots, loans) : Ptr{UInt}(C_NULL)
    if larger == C_NULL
        forget_tape_loans!(shard)
        return loans
    end
    mask = unsafe_load(larger, 1)
    for k in TAPE_LOANS_START:(TAPE_LOANS_START + slots - 1)
        held = unsafe_load(loans, k)
        held == 0 && continue
        i = tape_loan_slot(held, mask)
        while unsafe_load(larger, i + TAPE_LOANS_START) != 0
            i = (i + 1) & mask
        end
        unsafe_store!(larger, held, i + TAPE_LOANS_START)
    end
    @atomic :release shard.loans = larger
    return larger
end

# Forget every block that `shard`, whose lock is held, lent.
function forget_tape_loans!(shard::TapeShard)
    loans = @atomic :monotonic shard.loans
    for k in TAPE_LOANS_START:(TAPE_LOANS_START + Int(unsafe_load(loans, 1)))
        unsafe_store!(loans, UInt(0), k, :monotonic)
    end
    shard.lending = 0
    return nothing
end

# Record that the block in word `k` of the table of `shard`, whose lock is held, came back. The
# loans after it move up to fill the slot, so that a search stops at no empty slot before them.
@inline function end_tape_loan!(shard::TapeShard, k::Int)
    loans = @atomic :monotonic shard.loans
    mask = unsafe_load(loans, 1)
    hole = UInt(k - TAPE_LOANS_START)
    i = hole
    while true
        i = (i + 1) & mask
        held = unsafe_load(loans, i + TAPE_LOANS_START)
        held == 0 && break
        # A loan stays where it is if its first slot lies after the hole, up to where it is.
        first = tape_loan_slot(held, mask)
        ((i - first) & mask) < ((i - hole) & mask) && continue
        unsafe_store!(loans, held, hole + TAPE_LOANS_START, :release)
        hole = i
    end
    unsafe_store!(loans, UInt(0), hole + TAPE_LOANS_START, :release)
    shard.lending -= 1
    return nothing
end

mutable struct TapePool
    lock::Threads.SpinLock
    # The shared blocks from `malloc`, oldest first, and their usable sizes.
    ptrs::Vector{Ptr{Cvoid}}
    sizes::Vector{UInt}
    count::Int
    bytes::Int
    # Each thread's part, by thread id. Their number is a power of two.
    shards::Vector{TapeShard}
    # The bytes of the shared blocks and the quotas of the threads' parts, within the limit.
    @atomic reserved::Int
    @atomic limit::Int
end

const tape_pool = TapePool(
    Threads.SpinLock(), fill(C_NULL, TAPE_POOL_SLOTS), zeros(UInt, TAPE_POOL_SLOTS), 0, 0,
    TapeShard[TapeShard()], 0, 1 << 30,
)

# Whether this host's C library tells the size of a block (`malloc_usable_size` in glibc and
# musl, `malloc_size` on macOS), which the pool needs to take back a block it did not hand out.
# On Windows `_msize` would, but only for a block of the C runtime Julia's `malloc` resolves to,
# which no test here has checked.
tape_pool_supported() = Sys.islinux() || Sys.isapple()

# The size `malloc` gave the block at `ptr`.
@inline function tape_block_size(ptr::Ptr{Cvoid})::UInt
    @static if Sys.isapple()
        return ccall(:malloc_size, Csize_t, (Ptr{Cvoid},), ptr)
    else
        return ccall(:malloc_usable_size, Csize_t, (Ptr{Cvoid},), ptr)
    end
end

# The parts of the threads of a pool (`tape_pool` or `tracked_tape_pool`) each keep a quota of
# its limit, so that a thread seldom changes what the threads share.

# Give back what the quotas of the threads leave unused, except for that of `asking`.
function trim_pool_quotas!(pool, asking = nothing)
    for shard in pool.shards
        shard === asking && continue
        lock(shard.lock)
        unused = shard.quota - shard.bytes
        shard.quota = shard.bytes
        unlock(shard.lock)
        @atomic pool.reserved -= unused
    end
    return nothing
end

# Set aside at least `bytes` of the pool's limit for the thread whose part is `shard`, and return
# how many, or 0 if that many are not left. `bytes` is what the part lacks beyond its quota, so
# the part keeps what its quota leaves unused: without that it would lack as much again, and the
# block it asks for would never fit.
function reserve_pool_bytes!(pool, shard, bytes::Int)::Int
    trimmed = false
    while true
        limit = @atomic pool.limit
        bytes <= limit || return 0
        reserved = @atomic pool.reserved
        # More than it needs now, so that a thread seldom asks. A limit near `typemax(Int)`
        # leaves no room for a sum.
        room = max(bytes, limit ÷ (4 * length(pool.shards)))
        room <= limit - reserved || (room = bytes)
        if room <= limit - reserved
            (@atomicreplace pool.reserved reserved => reserved + room).success && return room
        elseif trimmed
            return 0
        else
            trim_pool_quotas!(pool, shard)
            trimmed = true
        end
    end
    return 0
end

# The running thread's part of the pool. Threads added since Enzyme loaded share those of others.
@inline function tape_shard(pool::TapePool)::TapeShard
    shards = pool.shards
    return @inbounds shards[((Threads.threadid() - 1) & (length(shards) - 1)) + 1]
end

# Take the first block of class `k` out of `shard`, whose lock is held, or return `C_NULL`.
@inline function unlink_tape_block!(shard::TapeShard, k::Int)::Ptr{Cvoid}
    ptr = @inbounds shard.heads[k]
    ptr == C_NULL && return ptr
    @inbounds shard.heads[k] = unsafe_load(Ptr{Ptr{Cvoid}}(ptr))
    shard.count -= 1
    shard.bytes -= Int(tape_class_size(k))
    return ptr
end

# Take a block of class `c` or of one of the next classes out of `shard` and record it as lent,
# or return `C_NULL`: the caller records the block it gets instead with `record_tape_loan!`.
@inline function pop_tape_block!(shard::TapeShard, c::Int)::Ptr{Cvoid}
    ptr = C_NULL
    lock(shard.lock)
    for k in c:min(c + TAPE_POOL_CLASS_REACH, TAPE_POOL_CLASSES)
        ptr = unlink_tape_block!(shard, k)
        ptr == C_NULL || break
    end
    ptr == C_NULL || lend_tape_block!(shard, ptr)
    unlock(shard.lock)
    return ptr
end

# Record that `shard` lent the block at `ptr`, which another part held or `malloc` gave.
@inline function record_tape_loan!(shard::TapeShard, ptr::Ptr{Cvoid})
    ptr == C_NULL && return nothing
    lock(shard.lock)
    lend_tape_block!(shard, ptr)
    unlock(shard.lock)
    return nothing
end

# Take a block of class `c` or of one of the next classes out of the part of another thread than
# that of `shard`, which has none, or return `C_NULL`. The caller records it as lent.
@noinline function take_tape_block_elsewhere!(pool::TapePool, shard::TapeShard, c::Int)::Ptr{Cvoid}
    for other in pool.shards
        other === shard && continue
        ptr = C_NULL
        lock(other.lock)
        for k in c:min(c + TAPE_POOL_CLASS_REACH, TAPE_POOL_CLASSES)
            ptr = unlink_tape_block!(other, k)
            ptr == C_NULL || break
        end
        unlock(other.lock)
        ptr == C_NULL || return ptr
    end
    return C_NULL
end

# What `push_tape_block!` did with a block.
const TAPE_BLOCK_KEPT = 0
const TAPE_BLOCK_NO_ROOM = 1
const TAPE_BLOCK_NOT_LENT = 2

# Put `ptr`, a block of class `c` that `shard` lent, back into `shard`, and return
# `TAPE_BLOCK_KEPT`; or return `TAPE_BLOCK_NOT_LENT` if `shard` did not lend it, or
# `TAPE_BLOCK_NO_ROOM` if it has no room.
@inline function push_tape_block!(shard::TapeShard, c::Int, ptr::Ptr{Cvoid})::Int
    size = Int(tape_class_size(c))
    lock(shard.lock)
    loan = find_tape_loan((@atomic :monotonic shard.loans), ptr)
    status = loan == 0 ? TAPE_BLOCK_NOT_LENT :
        shard.bytes + size <= shard.quota ? TAPE_BLOCK_KEPT : TAPE_BLOCK_NO_ROOM
    if status == TAPE_BLOCK_KEPT
        end_tape_loan!(shard, loan)
        unsafe_store!(Ptr{Ptr{Cvoid}}(ptr), @inbounds shard.heads[c])
        @inbounds shard.heads[c] = ptr
        shard.count += 1
        shard.bytes += size
    end
    unlock(shard.lock)
    return status
end

# Record that the block at `ptr`, which `shard` lent, came back, without keeping it.
function forget_tape_loan!(shard::TapeShard, ptr::Ptr{Cvoid})
    lock(shard.lock)
    loan = find_tape_loan((@atomic :monotonic shard.loans), ptr)
    loan == 0 || end_tape_loan!(shard, loan)
    unlock(shard.lock)
    return nothing
end

# Make room in `shard` for one more block of class `c`, or return `false` if the pool has none.
@noinline function make_tape_room!(pool::TapePool, shard::TapeShard, c::Int)::Bool
    size = Int(tape_class_size(c))
    size <= (@atomic pool.limit) || return false
    lock(shard.lock)
    lacking = shard.bytes + size - shard.quota
    unlock(shard.lock)
    lacking > 0 || return true
    room = reserve_pool_bytes!(pool, shard, lacking)
    # A full pool keeps what it holds. Freeing other blocks to keep this one would only move
    # which blocks stay allocated in the C library's heap; freeing this one is what no pool
    # would do.
    room == 0 && return false
    lock(shard.lock)
    shard.quota += room
    unlock(shard.lock)
    return true
end

# Give `ptr`, a block of class `c`, back to `shard`, making room for it, and return what
# `push_tape_block!` did. A block that finds no room counts as come back: the caller frees it.
@inline function return_tape_block!(pool::TapePool, shard::TapeShard, c::Int, ptr::Ptr{Cvoid})::Int
    status = push_tape_block!(shard, c, ptr)
    while status == TAPE_BLOCK_NO_ROOM
        if !make_tape_room!(pool, shard, c)
            forget_tape_loan!(shard, ptr)
            break
        end
        status = push_tape_block!(shard, c, ptr)
    end
    return status
end

# Give `ptr`, a block of class `c` that `shard` did not lend, to the part of another thread that
# lent it, and return whether it was kept. A task that moved to another thread frees its blocks
# there. Only the lock of the part that lent the block is taken: the others' loans are read
# without their locks, since a block from the C library, which none lent, would take them all,
# and a search that takes the locks of busy threads slows those threads down as well.
@noinline function return_tape_block_elsewhere!(pool::TapePool, shard::TapeShard, c::Int, ptr::Ptr{Cvoid})::Bool
    shards = pool.shards
    i = @atomic :monotonic shard.lender
    for _ in eachindex(shards)
        other = @inbounds shards[i]
        if other !== shard && GC.@preserve(other, find_tape_loan((@atomic :acquire other.loans), ptr, true) != 0)
            status = return_tape_block!(pool, other, c, ptr)
            if status != TAPE_BLOCK_NOT_LENT
                @atomic :monotonic shard.lender = i
                return status == TAPE_BLOCK_KEPT
            end
        end
        i = i == length(shards) ? 1 : i + 1
    end
    return false
end

# Remove the shared block at `i`, which the lock holds.
function tape_pool_remove!(pool::TapePool, i::Int)
    for j in i:(pool.count - 1)
        pool.ptrs[j] = pool.ptrs[j + 1]
        pool.sizes[j] = pool.sizes[j + 1]
    end
    pool.ptrs[pool.count] = C_NULL
    pool.sizes[pool.count] = 0
    pool.count -= 1
    return nothing
end

# Remove the oldest shared block, which the lock holds, and return it.
function take_oldest_tape_block!(pool::TapePool)::Ptr{Cvoid}
    old = pool.ptrs[1]
    size = Int(pool.sizes[1])
    pool.bytes -= size
    @atomic pool.reserved -= size
    tape_pool_remove!(pool, 1)
    return old
end

# The smallest shared block that holds `size` bytes and is at most a quarter larger, or `C_NULL`.
function take_shared_tape_block!(pool::TapePool, size::UInt)::Ptr{Cvoid}
    found = C_NULL
    lock(pool.lock)
    try
        best = 0
        for i in 1:pool.count
            s = pool.sizes[i]
            if s >= size && s - size <= size >> 2 && (best == 0 || s < pool.sizes[best])
                best = i
            end
        end
        if best != 0
            found = pool.ptrs[best]
            pool.bytes -= Int(pool.sizes[best])
            @atomic pool.reserved -= Int(pool.sizes[best])
            tape_pool_remove!(pool, best)
        end
    finally
        unlock(pool.lock)
    end
    return found
end

# Keep `ptr`, a block of `size` bytes, among the shared blocks, freeing the oldest to make room,
# or return `false` if it does not fit within the limit.
function give_shared_tape_block!(pool::TapePool, ptr::Ptr{Cvoid}, size::UInt)::Bool
    size <= (@atomic pool.limit) || return false
    evict = C_NULL
    kept = false
    trimmed = false
    lock(pool.lock)
    try
        while true
            limit = @atomic pool.limit
            reserved = @atomic pool.reserved
            if pool.count < TAPE_POOL_SLOTS && Int(size) <= limit - reserved
                (@atomicreplace pool.reserved reserved => reserved + Int(size)).success || continue
                pool.count += 1
                pool.ptrs[pool.count] = ptr
                pool.sizes[pool.count] = size
                pool.bytes += Int(size)
                kept = true
                break
            elseif pool.count < TAPE_POOL_SLOTS && !trimmed
                # What the threads' quotas leave unused goes before any block. The threads'
                # parts lock after this one, never before it.
                trim_pool_quotas!(pool)
                trimmed = true
            elseif pool.count > 0
                # Free one block per call outside the lock; the others go now, as the lock only
                # guards the table.
                old = take_oldest_tape_block!(pool)
                if evict == C_NULL
                    evict = old
                else
                    ccall(:free, Cvoid, (Ptr{Cvoid},), old)
                end
            else
                break
            end
        end
    finally
        unlock(pool.lock)
    end
    evict == C_NULL || ccall(:free, Cvoid, (Ptr{Cvoid},), evict)
    return kept
end

"""
    tape_pool_malloc(size)

A block of at least `size` bytes for a Reverse cache: a block the pool keeps, or a new one from
`malloc`. Below `TAPE_POOL_SHARED_BYTES`, a block of the size class of `size` or of one of the
next four classes, from the running thread's part of the pool, which records it as lent; from
`size` up, the smallest shared block that holds it and is at most a quarter larger.
"""
function tape_pool_malloc(size::Csize_t)::Ptr{Cvoid}
    pool = tape_pool
    (@atomic :monotonic pool.limit) == 0 && return ccall(:malloc, Ptr{Cvoid}, (Csize_t,), size)
    if size <= tape_class_size(TAPE_POOL_CLASSES)
        c = tape_class_above(size)
        shard = tape_shard(pool)
        ptr = pop_tape_block!(shard, c)
        ptr == C_NULL || return ptr
        # One that a task gave back on another thread.
        if tape_class_size(c) >= TAPE_POOL_ELSEWHERE_BYTES
            ptr = take_tape_block_elsewhere!(pool, shard, c)
        end
        # A block of the class's size returns to the class when it is freed.
        ptr == C_NULL && (ptr = ccall(:malloc, Ptr{Cvoid}, (Csize_t,), tape_class_size(c)))
        record_tape_loan!(shard, ptr)
        return ptr
    end
    ptr = take_shared_tape_block!(pool, size)
    ptr == C_NULL || return ptr
    # A block below `TAPE_POOL_SHARED_BYTES` would return to a class, where no request this size
    # looks.
    return ccall(:malloc, Ptr{Cvoid}, (Csize_t,), max(size, TAPE_POOL_SHARED_BYTES))
end

"""
    tape_pool_free(ptr)

Keep the block at `ptr`, which `malloc` allocated, in the pool if it has room; otherwise free it.
A block of at least `TAPE_POOL_SHARED_BYTES` goes to the shared blocks, freeing the oldest to
make room. A smaller one goes to the part of the thread that lent it, looking in the running
thread's first; a block that no thread's part lent is freed.
"""
function tape_pool_free(ptr::Ptr{Cvoid})::Cvoid
    ptr == C_NULL && return nothing
    pool = tape_pool
    if (@atomic :monotonic pool.limit) != 0
        size = tape_block_size(ptr)
        if size >= TAPE_POOL_SHARED_BYTES
            give_shared_tape_block!(pool, ptr, size) && return nothing
        elseif size >= 16
            c = tape_class_below(size)
            shard = tape_shard(pool)
            status = return_tape_block!(pool, shard, c, ptr)
            status == TAPE_BLOCK_KEPT && return nothing
            status == TAPE_BLOCK_NOT_LENT && return_tape_block_elsewhere!(pool, shard, c, ptr) && return nothing
        end
    end
    ccall(:free, Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

"""
    tape_pool_realloc(ptr, size)

`realloc` for a Reverse cache that grows while a loop runs: a block of at least `size` bytes
that holds what the block at `ptr` held, which `malloc` allocated. The block at `ptr` itself
when it holds `size` bytes already. Otherwise a block from [`tape_pool_malloc`](@ref), into which
the contents are copied, and the block at `ptr` goes back to the pool as with
[`tape_pool_free`](@ref). As with `realloc`, `C_NULL` for `ptr` asks for a new block, and a
failed allocation returns `C_NULL` and leaves the block at `ptr` as it was.
"""
function tape_pool_realloc(ptr::Ptr{Cvoid}, size::Csize_t)::Ptr{Cvoid}
    ptr == C_NULL && return tape_pool_malloc(size)
    # Turned off, and for a size of 0, which C libraries treat differently, the C library's own.
    if (@atomic :monotonic tape_pool.limit) == 0 || size == 0
        return ccall(:realloc, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t), ptr, size)
    end
    held = tape_block_size(ptr)
    size <= held && return ptr
    grown = tape_pool_malloc(size)
    grown == C_NULL && return grown
    ccall(:memcpy, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), grown, ptr, held)
    tape_pool_free(ptr)
    return grown
end

# Free every block of the threads' parts, and with `loans`, forget the blocks they lent too.
function empty_tape_shards!(pool::TapePool, loans::Bool = false)
    for shard in pool.shards
        lock(shard.lock)
        for k in 1:TAPE_POOL_CLASSES
            while true
                ptr = unlink_tape_block!(shard, k)
                ptr == C_NULL && break
                ccall(:free, Cvoid, (Ptr{Cvoid},), ptr)
            end
        end
        loans && forget_tape_loans!(shard)
        unlock(shard.lock)
    end
    return nothing
end

"""
    tape_pool_limit!(bytes)

Set how many bytes the pool of Reverse caches in native memory keeps after derivatives return
(0 turns the pool off), free pooled blocks beyond it, and return the previous limit.
"""
function tape_pool_limit!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("the pool limit must not be negative, got $bytes"))
    # Statistics and the returned previous limit use Int. Check before changing the pool.
    limit = Int(bytes)
    pool = tape_pool
    previous = @atomicswap pool.limit = limit
    # Turned off, the pool frees what derivatives give back, so it forgets what it lent.
    (limit == 0 || tape_pool_stats().bytes > limit) && empty_tape_shards!(pool, limit == 0)
    lock(pool.lock)
    try
        while pool.count > 0 && pool.bytes > limit
            ccall(:free, Cvoid, (Ptr{Cvoid},), take_oldest_tape_block!(pool))
        end
    finally
        unlock(pool.lock)
    end
    trim_pool_quotas!(pool)
    return previous
end

"""
    tape_pool_stats()

The number of blocks and bytes the pool of Reverse caches in native memory holds now, and its
limit. A block of a thread's part counts at the size of its class.
"""
function tape_pool_stats()
    pool = tape_pool
    lock(pool.lock)
    blocks = pool.count
    bytes = pool.bytes
    unlock(pool.lock)
    for shard in pool.shards
        lock(shard.lock)
        blocks += shard.count
        bytes += shard.bytes
        unlock(shard.lock)
    end
    return (; blocks, bytes, limit = @atomic pool.limit)
end

"""
    reset_tape_pool!()

Forget every block the pool holds, without freeing it, and give each thread a part of it. Enzyme
runs this as it loads: a pool that a gradient filled while Enzyme's package image was written
holds blocks of that process.
"""
function reset_tape_pool!()
    pool = tape_pool
    lock(pool.lock)
    fill!(pool.ptrs, C_NULL)
    fill!(pool.sizes, 0)
    pool.count = 0
    pool.bytes = 0
    unlock(pool.lock)
    shards = Vector{TapeShard}(undef, nextpow(2, Threads.maxthreadid()))
    for i in eachindex(shards)
        shards[i] = TapeShard()
    end
    pool.shards = shards
    @atomic pool.reserved = 0
    return nothing
end

# Whether the derivative compiled into `mod` may take its caches from the pool: on a host whose
# C library supports it, for code that runs on the host, and only where no outer derivative may
# differentiate the derivative again (see `enzyme_no_tape_arena` in `compile_unhooked_impl`).
# `_link` and the retention of a derivative in a package image mark the module they run
# (`mark_tape_pool!`) after keeping the copy an outer derivative imports.
function tape_pool_enabled(mod::LLVM.Module)
    tape_pool_supported() || return false
    haskey(LLVM.flags(mod), "enzyme_tape_pool") || return false
    haskey(LLVM.flags(mod), "enzyme_no_tape_arena") && return false
    occursin(r"nvptx|amdgcn|spir|air|wasm", LLVM.triple(mod)) && return false
    return true
end

function mark_tape_pool!(mod::LLVM.Module)
    if !haskey(LLVM.flags(mod), "enzyme_tape_pool")
        LLVM.flags(mod)["enzyme_tape_pool", LLVM.API.LLVMModuleFlagBehaviorWarning] =
            LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    return nothing
end

# The calls of `fn`, a declaration of `malloc`, `free` or `realloc` that takes `nargs` arguments.
function tape_pool_calls(mod::LLVM.Module, name::String, nargs::Int = 1)
    calls = LLVM.CallInst[]
    haskey(mod.functions, name) || return calls
    fn = mod.functions[name]
    length(LLVM.parameters(fn)) == nargs || return calls
    for u in fn.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand == fn || continue
        push!(calls, call)
    end
    return calls
end

# `name`, a new internal function of `mod` with the type of `like` (`malloc`, `free` or
# `realloc`), which calls `target`, the pool's entry point of that type.
function tape_pool_function!(mod::LLVM.Module, name::String, like::LLVM.Function, target::String)
    haskey(mod.functions, name) && return mod.functions[name]
    fty = LLVM.function_type(like)
    callee, callee_ty = get_function!(mod, target, fty)
    fn = LLVM.Function(mod, name, fty)
    fn.linkage = LLVM.Linkage.Internal
    entry = LLVM.BasicBlock(fn, "entry")
    @dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(entry))
        result = LLVM.call!(builder, callee_ty, callee, collect(LLVM.parameters(fn)))
        if LLVM.return_type(fty) isa LLVM.VoidType
            LLVM.ret!(builder)
        else
            LLVM.ret!(builder, result)
        end
    end
    return fn
end

"""
    use_tape_pool!(mod)::Bool

Take the caches of the derivative in `mod` from the pool of Reverse caches in native memory
(repairs `tape_pool`, `thread_tape_pool` and `tape_pool_realloc`): every `malloc` calls
`enzyme_tape_alloc`, which takes a pooled block, every `free` calls `enzyme_tape_free`, which
gives the block back, and every `realloc` calls `enzyme_tape_realloc`, which does both. A pooled
block is a block `malloc` allocated, so each may get a block the others did not hand out. Runs
where [`tape_pool_enabled`](@ref), after the optimizations and before GC lowering: the calls it
adds are safepoints.
"""
function use_tape_pool!(mod::LLVM.Module)::Bool
    tape_pool_enabled(mod) || return false
    changed = false
    calls = tape_pool_calls(mod, "malloc")
    if !isempty(calls)
        alloc = tape_pool_function!(mod, "enzyme_tape_alloc", mod.functions["malloc"], "enzyme_tape_pool_malloc")
        for call in calls
            call.called_operand = alloc
        end
        changed = true
    end
    calls = tape_pool_calls(mod, "free")
    if !isempty(calls)
        release = tape_pool_function!(mod, "enzyme_tape_free", mod.functions["free"], "enzyme_tape_pool_free")
        for call in calls
            call.called_operand = release
        end
        changed = true
    end
    calls = tape_pool_calls(mod, "realloc", 2)
    if !isempty(calls)
        grow = tape_pool_function!(mod, "enzyme_tape_realloc", mod.functions["realloc"], "enzyme_tape_pool_realloc")
        for call in calls
            call.called_operand = grow
        end
        changed = true
    end
    return changed
end

TapePoolPass() = ModulePass("enzyme_tape_pool", use_tape_pool!)

# The functions `use_tape_pool!` defines, by the C function each replaces (see
# `called_function` in the derivative report).
const TAPE_POOL_FUNCTIONS = Dict{String, String}(
    "enzyme_tape_alloc" => "malloc", "enzyme_tape_free" => "free", "enzyme_tape_realloc" => "realloc",
)
