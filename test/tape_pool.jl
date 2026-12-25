using Enzyme, InteractiveUtils, LinearAlgebra, Libdl, Test
using Enzyme: EnzymeRules

# Every block a Reverse derivative frees goes to a pool, and the next derivative that needs a
# cache of a fitting size takes it back instead of calling `malloc`. A block of at least 8 MiB
# goes to a part all tasks share (repair `tape_pool`): here the copy a BLAS rule makes of a
# matrix that an integer store after the product may overwrite. A smaller block goes to the
# workspace that the gradient call borrowed, in a list for its size class (repairs
# `thread_tape_pool` and `tape_workspaces`): here the buffers of a triangular loop nest, which
# double while the forward sweep fills them.

const TP = Enzyme.Compiler

# The running task keeps a workspace, as it does after the first call of a split derivative, so
# that the pool's entry points act here as they do inside a derivative.
tpw_keep() = TP.tape_scope_enter(Ptr{UInt}(C_NULL))

# The workspace the running task keeps.
function tpw_kept()
    tpw_keep()
    return TP.tape_workspace()::TP.TapeWorkspace
end

# The running task gives the workspace up, as its next derivative with an extent would.
function tpw_give_up()
    ws = TP.tape_workspace()
    ws === nothing || @atomic ws.owner = nothing
    return nothing
end

# A block from the C library that comes back to class `k`. The C library decides how large a
# block is: one it made larger than asked for is set aside until a fitting one comes.
function tpw_block(k::Int)
    aside = Ptr{Cvoid}[]
    block = C_NULL
    while block == C_NULL && length(aside) < 1000
        p = Libc.malloc(TP.tape_class_size(k))
        if TP.tape_class_below(TP.tape_block_size(p)) == k
            block = p
        else
            push!(aside, p)
        end
    end
    foreach(Libc.free, aside)
    block == C_NULL && error("the C library made no block of class $k")
    return block
end

tpw_workspaces() = @atomic TP.tape_workspaces.all
tpw_idle() = all(ws -> (@atomic ws.owner) === nothing, tpw_workspaces())

@testset "The pool of Reverse caches in native memory" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        @test previous > 0
        @test TP.tape_pool_stats().blocks == 0
        tpw_keep()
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
        # A smaller block goes to the task's workspace, at the size of its class, and a request
        # of that class takes it back.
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
        # A block that the workspace did not lend goes back to the C library.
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
        # The limit holds the workspaces as well: what does not fit goes back to the C library.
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
        # A task that owns no workspace gets its block from the C library, and frees it.
        tpw_give_up()
        s = TP.tape_pool_malloc(UInt(4000))
        TP.tape_pool_free(s)
        @test TP.tape_pool_stats().blocks == 0
    end
end

# Only the task that borrowed a workspace touches it, so a cache takes no lock and no atomic
# operation, and calls nothing that holds off finalizers (repair `cheap_tape_shard_lock`, whose
# lock went with the threads' parts).
function tpl_sync(f, types)
    ir = sprint(io -> code_llvm(io, f, types; debuginfo = :none))
    return (; atomics = count("atomicrmw", ir) + count("cmpxchg", ir), finalizers = count("finalizers", ir))
end

@testset "A cache takes no lock" begin
    for (f, types) in (
            (TP.pop_tape_block!, (TP.TapeWorkspace, Int)),
            (TP.push_tape_block!, (TP.TapePool, TP.TapeWorkspace, Int, Ptr{Cvoid})),
            (TP.pop_tracked_tape!, (TP.TapeWorkspace, TP.TrackedTapeKind)),
            (TP.push_tracked_tape!, (TP.TapeWorkspace, TP.TrackedTapeKind, Any)),
            (TP.tape_workspace, ()),
            (TP.tape_pool_malloc, (Csize_t,)),
            (TP.tape_pool_free, (Ptr{Cvoid},)),
        )
        @test tpl_sync(f, types) == (; atomics = 0, finalizers = 0)
    end
    # Borrowing one is one atomic exchange; giving it up is a store in the derivative's code.
    @test tpl_sync(TP.tape_scope_enter, (Ptr{UInt},)).atomics == 1
end

# Its size classes: a request takes a class at least its size, a freed block goes to a class at
# most its size, and a block of a class's size from this C library returns to that class.
@testset "The size classes of a workspace" begin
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

# A block of class `c` that `ws` lent comes back: whether `ws` kept it.
function tpq_give(pool, ws, c)
    ptr = Libc.malloc(TP.tape_class_size(c))
    ws.lent[c + TP.TAPE_WORKSPACE_PAD] += 1
    ws.lending += 1
    TP.push_tape_block!(pool, ws, c, ptr) && return true
    Libc.free(ptr)
    return false
end

# A workspace that asks for room while the pool is near its limit has the quotas of the others
# trimmed. It asks for what it lacks beyond its own quota, so the block fits where the limit has
# room for it beside what the workspaces hold, and the books stay right either way. (With the
# threads' parts, a part that was trimmed itself asked again for what it had lacked before, and
# the gradient never returned.)
@testset "A block given back to a nearly full pool is kept or freed" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        pool = TP.tape_pool
        # Empties every workspace, so that the two here hold everything the pool has set aside.
        previous = TP.tape_pool_limit!(0)
        tpw_give_up()
        ws = tpw_kept()
        other = TP.TapeWorkspace()
        @atomic TP.tape_workspaces.all = push!(copy(tpw_workspaces()), other)
        c = TP.tape_class_above(UInt(4096))
        size = Int(TP.tape_class_size(c))
        try
            outcomes = map(Iterators.product(0:2, 0:(size >> 3):(size - 1), 0:(size >> 3):(2size), 0:(size >> 1):size)) do (held, unused, left, others)
                @atomic pool.limit = typemax(Int) >> 1
                @atomic pool.reserved = held * size
                ws.quota = held * size
                kept = all(_ -> tpq_give(pool, ws, c), 1:held)
                ws.quota += unused
                other.quota = others
                reserved = ws.quota + other.quota
                @atomic pool.reserved = reserved
                @atomic pool.limit = reserved + left
                outcome = tpq_give(pool, ws, c)
                books = (@atomic pool.reserved) == ws.quota + other.quota <= (@atomic pool.limit) && ws.bytes <= ws.quota
                fits = (held + 1) * size <= reserved + left
                TP.release_tape_blocks!(pool, ws)
                @atomic pool.reserved -= other.quota
                other.quota = 0
                return kept && books && outcome === fits && (@atomic pool.reserved) == 0
            end
            @test all(outcomes)
        finally
            @atomic pool.limit = 0
            TP.tape_pool_limit!(previous)
            tpw_give_up()
        end
    end
end

# A pool that kept every block it was given, freeing a block of the largest other class to make
# room, filled with small blocks that no gradient took back; a large block given back freed
# small blocks one at a time until it fitted, and the C library could not reuse the memory
# between those it kept (repair `lent_tape_blocks`). Now a workspace keeps a block only in place
# of one it lent, and a full pool frees the block it is given.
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
        tpw_keep()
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
            tpw_give_up()
        end
    end
end

@testset "A workspace keeps a block only in place of one it lent" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        ws = tpw_kept()
        c = TP.tape_class_above(UInt(100))
        try
            lent = [TP.tape_pool_malloc(UInt(100)) for _ in 1:100]
            # Each is lent in the class it comes back to, which the C library decides block by
            # block: in a heap with holes it makes some blocks larger than asked for.
            classes = [TP.tape_class_below(TP.tape_block_size(p)) for p in lent]
            @test all(k -> ws.lent[k + TP.TAPE_WORKSPACE_PAD] == count(==(k), classes), unique(classes))
            @test ws.lending == 100 && minimum(classes) >= c
            # Freed by a task that owns no workspace, and by one whose workspace lent none:
            # freed, kept nowhere.
            fetch(Threads.@spawn foreach(TP.tape_pool_free, lent[1:50]))
            fetch(Threads.@spawn (tpw_keep(); foreach(TP.tape_pool_free, lent[51:100])))
            @test TP.tape_pool_stats().blocks == 0
            @test ws.lending == 100
            # A block of another class from elsewhere comes back in place of none of them, as
            # close as the classes are.
            TP.tape_pool_free(tpw_block(maximum(classes) + 1))
            TP.tape_pool_free(tpw_block(minimum(classes) - 1))
            @test TP.tape_pool_stats().blocks == 0 && ws.lending == 100
            # One of a class of theirs comes back in place of one of them.
            k = minimum(classes)
            TP.tape_pool_free(tpw_block(k))
            @test TP.tape_pool_stats().blocks == 1 && ws.lending == 99
            # What did not come back by the time the derivative returned never will: the next
            # derivative starts its count again.
            tpw_give_up()
            frame = zeros(UInt, 2)
            TP.tape_scope_enter(pointer(frame))
            @test TP.tape_workspace() === ws && ws.lending == 0
            TP.tape_pool_free(tpw_block(k))
            @test TP.tape_pool_stats().blocks == 1
            # What it holds, it lends again.
            p = TP.tape_pool_malloc(UInt(100))
            @test TP.tape_pool_stats().blocks == 0 && ws.lending == 1
            TP.tape_pool_free(p)
            @test TP.tape_pool_stats().blocks == 1 && ws.lending == 0
            # The derivative's own store gives the workspace up.
            GC.@preserve frame unsafe_store!(Ptr{UInt}(frame[2]), frame[1])
            @test (@atomic ws.owner) === nothing
        finally
            TP.tape_pool_limit!(previous)
            tpw_give_up()
        end
    end
end

# The caches of one call of a gradient whose sizes differ from call to call.
tpd_sizes(call) = [UInt(8 * (5 + (37 * (call % 8) + 11 * i) % 400)) for i in 1:60]

# A gradient call in which the C library frees one cache of the pool, and the pool is given one
# block that the C library allocated, as when Julia's runtime grows an array whose buffer came
# from `malloc`. Returns how many blocks the pool holds after it.
function tpd_foreign(call)
    frame = zeros(UInt, 2)
    GC.@preserve frame begin
        TP.tape_scope_enter(pointer(frame))
        sizes = tpd_sizes(call)
        blocks = map(sizes) do n
            ptr = TP.tape_pool_malloc(n)
            return n % 3 == 0 ? TP.tape_pool_realloc(ptr, 4n) : ptr
        end
        TP.tape_pool_free(Libc.malloc(first(sizes)))
        Libc.free(pop!(blocks))
        foreach(TP.tape_pool_free, blocks)
        # The derivative's own store gives the workspace up.
        unsafe_store!(Ptr{UInt}(frame[2]), frame[1])
    end
    return TP.tape_pool_stats().blocks
end

# One of two gradient calls that run at once, each on its own task: it takes its caches, waits
# for the other to have taken its own, and gives back its own or, in every third call, the
# other's.
function tpd_crossing(call, i, held, took, give)
    frame = zeros(UInt, 2)
    GC.@preserve frame begin
        TP.tape_scope_enter(pointer(frame))
        append!(held[i], TP.tape_pool_malloc.(tpd_sizes(call + 3i)))
        put!(took, nothing)
        take!(give)
        foreach(TP.tape_pool_free, held[call % 3 == 0 ? 3 - i : i])
        unsafe_store!(Ptr{UInt}(frame[2]), frame[1])
    end
    return nothing
end

# Both calls on tasks of this thread, which borrow the same workspaces in every run. Returns
# how many blocks the pool holds after them.
function tpd_crossed(call)
    held = [Ptr{Cvoid}[], Ptr{Cvoid}[]]
    took, give = Channel{Nothing}(2), Channel{Nothing}(2)
    tasks = [@async(tpd_crossing(call, i, held, took, give)) for i in 1:2]
    take!(took)
    take!(took)
    put!(give, nothing)
    put!(give, nothing)
    foreach(wait, tasks)
    return TP.tape_pool_stats().blocks
end

# A part of a thread that counted what it lent by class kept blocks of others in place of its
# own, and never freed the blocks that piled up in the classes the next call took none from
# (repair `exact_tape_loans`, which made a part know each block it lent). A workspace counts by
# class again, but only what its own gradient call took, and starts again with the next call.
@testset "Blocks that the C library allocated or freed do not pile up" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        tpw_give_up()
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            blocks = map(tpd_foreign, 1:2000)
            @test minimum(blocks[201:end]) > 0
            @test maximum(blocks[201:end]) <= maximum(blocks[1:200])
            @test tpw_idle()
            # Two gradient calls at once that in every third call free each other's caches.
            TP.tape_pool_limit!(0)
            TP.tape_pool_limit!(64 << 20)
            blocks = map(tpd_crossed, 1:400)
            @test minimum(blocks[201:end]) > 0
            @test maximum(blocks[201:end]) <= maximum(blocks[1:200])
            @test tpw_idle()
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# The 64-byte cache lines that hold what a workspace's task writes for every cache: its counts,
# and the first block and the loans of every class.
function tpd_lines(ws::TP.TapeWorkspace)
    T = TP.TapeWorkspace
    address = UInt(pointer_from_objref(ws))
    first, last = address + fieldoffset(T, 2), address + fieldoffset(T, fieldcount(T)) - 1
    lines = Set((first ÷ 64):(last ÷ 64))
    for list in (ws.heads, ws.lent)
        from = UInt(pointer(list, TP.TAPE_WORKSPACE_PAD + 1))
        to = UInt(pointer(list, TP.TAPE_WORKSPACE_PAD + TP.TAPE_POOL_CLASSES)) + sizeof(UInt) - 1
        union!(lines, (from ÷ 64):(to ÷ 64))
    end
    return lines
end

# The parts of the threads were made one after another when Enzyme loaded. A part's counts
# shared a cache line with the next part's fields, so that two threads that each took their own
# caches slowed each other down (repair `padded_tape_shards`). Workspaces are made one after
# another too, and keep words they do not use around what they write.
@testset "Two workspaces share no cache line" begin
    spaces = [TP.TapeWorkspace() for _ in 1:32]
    lines = GC.@preserve spaces map(tpd_lines, spaces)
    @test length(union(lines...)) == sum(length, lines)
end

# A task that waits may go on on another thread. The thread only says which workspace to look at
# first: the task finds its own again, and no block changes hands.
@testset "A task that changes thread finds its workspace" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            ws = tpw_kept()
            other = TP.TapeWorkspace()
            sizes = [UInt(16 + 16 * (i % 8)) for i in 1:200]
            push!(sizes, UInt(256 << 10), UInt(1 << 20))
            tpf_lend(sizes)
            held = TP.tape_pool_stats()
            @test held.blocks == length(sizes) == ws.count
            memo = TP.tape_workspaces.memo
            unowned = TP.tape_unowned.count
            for _ in 1:100
                blocks = [TP.tape_pool_malloc(n) for n in sizes]
                @test ws.count == 0
                # As on a thread that last ran another task's gradient.
                memo[TP.tape_workspace_slot(memo)] = other
                foreach(TP.tape_pool_free, blocks)
            end
            @test TP.tape_pool_stats() == held
            @test TP.tape_unowned.count == unowned
            @test other.count == 0
        finally
            TP.tape_pool_limit!(previous)
            tpw_give_up()
        end
    end
end

# Derivatives call the pool through C entry points that Enzyme's JIT defines at load. Before
# Julia 1.12, a `@cfunction` compiled into Enzyme's package image boxed the size and both
# pointers on every call (48 bytes per malloc/free pair).
const TPE_MALLOC = Ref(C_NULL)
const TPE_FREE = Ref(C_NULL)
const TPE_REALLOC = Ref(C_NULL)
const TPE_ENTER = Ref(C_NULL)
const TPE_SCOPE_MALLOC = Ref(C_NULL)
const TPE_FRAME = zeros(UInt, 2)

tpe_pair(n::Csize_t) = ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), ccall(TPE_MALLOC[], Ptr{Cvoid}, (Csize_t,), n))

# A block of `n` bytes that `realloc` grows to `2n`, then frees.
function tpe_grown(n::Csize_t)
    p = ccall(TPE_MALLOC[], Ptr{Cvoid}, (Csize_t,), n)
    p = ccall(TPE_REALLOC[], Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t), p, 2n)
    return ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), p)
end

# What a derivative does around its caches. Until it has entered, its frame holds a store that
# changes only the frame; the store before it returns gives the workspace up.
function tpe_entered(n::Csize_t)
    frame = TPE_FRAME
    GC.@preserve frame begin
        ccall(TPE_ENTER[], Cvoid, (Ptr{UInt},), frame)
        tpe_pair(n)
        unsafe_store!(Ptr{UInt}(frame[2]), frame[1])
    end
    return nothing
end

# The same for a derivative whose first cache enters.
function tpe_entered_by_cache(n::Csize_t)
    frame = TPE_FRAME
    GC.@preserve frame begin
        frame[1] = 0
        frame[2] = UInt(pointer(frame))
        p = ccall(TPE_SCOPE_MALLOC[], Ptr{Cvoid}, (Csize_t, Ptr{UInt}), n, frame)
        ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), p)
        unsafe_store!(Ptr{UInt}(frame[2]), frame[1])
    end
    return nothing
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
        TPE_ENTER[] = pointer(TP.JIT.lookup(TP.TAPE_SCOPE_ENTER))
        TPE_SCOPE_MALLOC[] = pointer(TP.JIT.lookup(TP.TAPE_SCOPE_MALLOC))
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            # The task's own workspace, borrowed and given up as a derivative does it.
            tpw_give_up()
            @test tpe_pair_bytes(Csize_t(256), tpe_entered) == 0
            @test TP.tape_pool_stats().blocks == 1 && tpw_idle()
            @test tpe_pair_bytes(Csize_t(256), tpe_entered_by_cache) == 0
            @test TP.tape_pool_stats().blocks == 1 && tpw_idle()
            tpw_keep()
            # A size above the values that `jl_box_uint64` caches, so boxing would show.
            @test tpe_pair_bytes(Csize_t(20 << 20)) == 0
            @test TP.tape_pool_stats().blocks == 2
            @test tpe_pair_bytes(Csize_t(4096)) == 0
            @test TP.tape_pool_stats().blocks == 3
            # The grown block and the one it grew from both come back.
            @test tpe_pair_bytes(Csize_t(4096), tpe_grown) == 0
            @test TP.tape_pool_stats().blocks == 4
        finally
            TP.tape_pool_limit!(previous)
            tpw_give_up()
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
        tpw_keep()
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
            tpw_give_up()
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
        # On every thread the same gradient, each taking its caches from the workspace it
        # borrows, and each giving it up.
        n = Threads.nthreads()
        results = [zero(P) for _ in 1:n]
        Threads.@threads :static for i in 1:n
            for _ in 1:3
                tpr_gradient!(results[i], zero(P), P, zero(P))
            end
        end
        @test all(r -> reinterpret(UInt64, r) == reinterpret(UInt64, expected), results)
        @test tpw_idle()
        if TP.tape_pool_supported()
            @test any(ws -> ws.count > 0, tpw_workspaces())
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

# A gradient call borrows a workspace for its caches and gives it up before it returns (repair
# `tape_workspaces`): its caches are those the workspace keeps, whichever task and thread it
# runs on, and no other gradient can wait for it. Here a loop that keeps one value per
# iteration, which libEnzyme cuts out of a chunk the pool gives it.
function tps_recurrence(x)
    y = 1.0
    for i in eachindex(x)
        y = sin(y * x[i]) + x[i]
    end
    return y
end

function tps_expected(x)
    ys = ones(length(x) + 1)
    for i in eachindex(x)
        ys[i + 1] = sin(ys[i] * x[i]) + x[i]
    end
    g = zero(x)
    bar = 1.0
    for i in reverse(eachindex(x))
        c = cos(ys[i] * x[i])
        g[i] = bar * (c * ys[i] + 1)
        bar *= c * x[i]
    end
    return g
end

function tps_gradient!(dx, x)
    fill!(dx, 0.0)
    autodiff(Reverse, tps_recurrence, Active, Duplicated(x, dx))
    return dx
end

@testset "A gradient borrows a workspace for its caches and gives it up" begin
    x = collect(range(0.1, 0.9; length = 64))
    dx = zero(x)
    tpw_give_up()
    @test tps_gradient!(dx, x) ≈ tps_expected(x)
    @test tpw_idle()
    if TP.tape_pool_supported()
        tps_gradient!(dx, x)
        before = TP.tape_pool_stats()
        unowned = TP.tape_unowned.count
        @test before.blocks > 0
        # The pool holds the same after a gradient, which took no cache outside a workspace.
        @test tps_gradient!(dx, x) ≈ tps_expected(x)
        @test TP.tape_pool_stats() == before
        @test TP.tape_unowned.count == unowned
        @test tpw_idle()
        @test (@allocated tps_gradient!(dx, x)) == 0
        # It borrows with the first cache it takes, so a call that takes none borrows nothing:
        # a workspace the task keeps stays with it, which a call that borrows would end.
        none = Float64[]
        tps_gradient!(similar(none), none)
        tpw_keep()
        tps_gradient!(similar(none), none)
        @test !tpw_idle()
        tps_gradient!(dx, x)
        @test tpw_idle()
    end
end

# A callee takes the first cache on one arm. The other arm must leave a workspace
# held from an earlier split call alone, even though both arms return together.
@noinline tps_helper(x) = tps_recurrence(x)
tps_conditional(x, work) = work ? tps_helper(x) : x[1]

function tps_conditional_gradient!(dx, x, work)
    fill!(dx, 0.0)
    autodiff(Reverse, tps_conditional, Active, Duplicated(x, dx), Const(work))
    return dx
end

@testset "A path around the first borrowing helper leaves the workspace alone" begin
    if TP.tape_pool_supported()
        x = collect(range(0.1, 0.9; length = 64))
        dx = zero(x)
        tps_conditional_gradient!(dx, x, true)
        tpw_give_up()
        try
            ws = tpw_kept()
            tps_conditional_gradient!(dx, x, false)
            @test dx[1] == 1 && count(!iszero, dx) == 1
            kept = TP.tape_workspace() === ws
            @test kept
            unowned = TP.tape_unowned.count
            @test tps_conditional_gradient!(dx, x, true) ≈ tps_expected(x)
            @test TP.tape_unowned.count == unowned
            @test tpw_idle()
        finally
            tpw_give_up()
        end
    end
end

# A derivative that throws does not give its workspace up: the task keeps it, and its next
# derivative that starts at the same place on the stack, or above, starts over in it.
function tps_throwing(x, fail)
    y = tps_recurrence(x)
    fail && throw(ArgumentError("after the caches of the forward sweep"))
    return y
end

@noinline function tps_throwing_gradient!(dx, x, fail)
    autodiff(Reverse, tps_throwing, Active, Duplicated(x, dx), Const(fail))
    return nothing
end

# Both gradients from one frame, so that the second starts where the first did.
function tps_throw_then_return!(dx, x)
    threw = try
        tps_throwing_gradient!(dx, x, true)
        false
    catch e
        e isa ArgumentError
    end
    kept = !tpw_idle()
    fill!(dx, 0.0)
    tps_throwing_gradient!(dx, x, false)
    return (; threw, kept, idle = tpw_idle())
end

@testset "A gradient that throws leaves its workspace usable" begin
    x = collect(range(0.1, 0.9; length = 64))
    dx = zero(x)
    tpw_give_up()
    for _ in 1:3
        outcome = tps_throw_then_return!(dx, x)
        @test outcome.threw && outcome.idle
        TP.tape_pool_supported() && @test outcome.kept
        @test dx ≈ tps_expected(x)
    end
end

# The first call of a split derivative takes the caches and the second gives them back, so the
# task keeps the workspace between them, and after: its next derivative that gives one up takes
# it over.
@testset "A split derivative keeps a workspace for its caches" begin
    x = collect(range(0.1, 0.9; length = 64))
    dx = zero(x)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(tps_recurrence)}, Active, Duplicated{Vector{Float64}})
    tpw_give_up()
    for _ in 1:3
        fill!(dx, 0.0)
        tape, primal, _ = forward(Const(tps_recurrence), Duplicated(x, dx))
        TP.tape_pool_supported() && @test !tpw_idle()
        reverse(Const(tps_recurrence), Duplicated(x, dx), 1.0, tape)
        @test primal ≈ tps_recurrence(x)
        @test dx ≈ tps_expected(x)
    end
    TP.tape_pool_supported() && @test !tpw_idle()
    @test tps_gradient!(dx, x) ≈ tps_expected(x)
    @test tpw_idle()
end

@testset "Gradients on several tasks borrow a workspace each" begin
    x = collect(range(0.1, 0.9; length = 64))
    expected = tps_expected(x)
    tpw_give_up()
    results = [zero(x) for _ in 1:8]
    exact = fill(false, 8)
    @sync for k in eachindex(results)
        Threads.@spawn begin
            same = true
            for _ in 1:200
                same &= tps_gradient!(results[k], x) ≈ expected
                yield()
            end
            exact[k] = same
        end
    end
    @test all(exact)
    @test tpw_idle()
    stats = TP.tape_pool_stats()
    @test stats.bytes <= stats.limit
end

# A rule that takes a gradient while the derivative that called it runs: the inner derivative
# uses the workspace of the outer one, and leaves it with the task.
tps_ruled(x::Vector{Float64}) = tps_recurrence(x)
const TPS_OWNED = Tuple{Bool, Bool}[]

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, func::Const{typeof(tps_ruled)}, ::Type{<:Active}, x::Duplicated{Vector{Float64}},
    )
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, func::Const{typeof(tps_ruled)}, dret::Active, tape, x::Duplicated{Vector{Float64}},
    )
    before = TP.tape_workspace()
    inner = zero(x.val)
    autodiff(Reverse, tps_recurrence, Active, Duplicated(x.val, inner))
    push!(TPS_OWNED, (before !== nothing, TP.tape_workspace() === before))
    x.dval .+= dret.val .* inner
    return (nothing,)
end

tps_outer(x) = tps_recurrence(x) * tps_ruled(x)

@testset "A derivative inside another one uses its workspace" begin
    x = collect(range(0.1, 0.9; length = 64))
    dx = zero(x)
    expected = 2 .* tps_recurrence(x) .* tps_expected(x)
    tpw_give_up()
    empty!(TPS_OWNED)
    for _ in 1:3
        fill!(dx, 0.0)
        autodiff(Reverse, tps_outer, Active, Duplicated(x, dx))
        @test dx ≈ expected
        @test tpw_idle()
    end
    @test length(TPS_OWNED) == 3
    # The outer derivative took its caches before the rule ran, and still owns the workspace
    # after the inner one returned.
    TP.tape_pool_supported() && @test all(==((true, true)), TPS_OWNED)

    # The same with the two words a derivative keeps in its frame: the store of the inner one
    # changes only its own frame, which says that it has entered.
    f1, f2 = zeros(UInt, 2), zeros(UInt, 2)
    GC.@preserve f1 f2 begin
        outer, inner = pointer(f1) > pointer(f2) ? (f1, f2) : (f2, f1)
        TP.tape_scope_enter(pointer(outer))
        ws = TP.tape_workspace()::TP.TapeWorkspace
        @test outer[1] == UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), nothing))
        @test outer[2] == UInt(pointer_from_objref(ws)) + TP.TAPE_WORKSPACE_OWNER
        TP.tape_scope_enter(pointer(inner))
        @test inner[1] == 0 && inner[2] == UInt(pointer(inner)) + sizeof(UInt)
        unsafe_store!(Ptr{UInt}(inner[2]), inner[1])
        # Compared outside `@test`, which would print a workspace with its caches.
        kept = TP.tape_workspace() === ws
        @test kept
        unsafe_store!(Ptr{UInt}(outer[2]), outer[1])
        given_up = TP.tape_workspace() === nothing
        @test given_up
        @test tpw_idle()
    end
end

# What `add_tape_scope!` makes of a derivative, in LLVM IR as the passes before it leave it.
const TPI_TYPED_POINTERS = TP.LLVM.version() < v"17"
tpi_ir(ir::String) = TPI_TYPED_POINTERS ? ir : replace(ir, r"i(8|64)\*" => "ptr")

const TPI_HEAD = """
declare i8* @enzyme_tape_pool_malloc(i64)
declare void @enzyme_tape_pool_free(i8*)
declare void @other(i8*)
define internal i8* @enzyme_tape_alloc(i64 %n) {
entry:
  %p = call i8* @enzyme_tape_pool_malloc(i64 %n)
  ret i8* %p
}
define internal void @enzyme_tape_free(i8* %p) {
entry:
  call void @enzyme_tape_pool_free(i8* %p)
  ret void
}
define internal void @inner(i64 %n) {
entry:
  %p = call i8* @enzyme_tape_alloc(i64 %n)
  call void @enzyme_tape_free(i8* %p)
  ret void
}
"""

# libEnzyme's functions for small caches, as a derivative uses them.
const TPI_ARENA = """
define private i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 %n) noinline {
entry:
  %c = icmp ugt i64 %n, 4096
  br i1 %c, label %large, label %grow
large:
  %p = call i8* @enzyme_tape_alloc(i64 %n)
  ret i8* %p
grow:
  %q = call i8* @enzyme_tape_alloc(i64 4096)
  store i64 %n, i64* %arena
  ret i8* %q
}
define private void @__enzyme_caller_tape_release(i64* %arena) noinline {
entry:
  ret void
}
"""

# A function of the derivative's module that uses them as well.
const TPI_CALLEE = """
define internal void @callee(i64* %arena, i64 %n) {
entry:
  %p = call i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 %n)
  ret void
}
"""

# The functions each function of the module calls and the number of its stores, after the
# pass, and whether a function is still marked.
function tpi_scope(ir::String)
    return TP.LLVM.Context() do _
        mod = parse(TP.LLVM.Module, tpi_ir(ir))
        try
            changed = TP.add_tape_scope!(mod)
            TP.LLVM.verify(mod)
            called = Dict{String, Vector{String}}()
            stores = Dict{String, Int}()
            guards = String[]
            marked = false
            for f in TP.LLVM.functions(mod)
                isempty(TP.LLVM.blocks(f)) && continue
                marked |= TP.tape_scope_attribute(f) !== nothing
                names = String[]
                n = 0
                for bb in TP.LLVM.blocks(f), inst in TP.LLVM.instructions(bb)
                    inst isa TP.LLVM.StoreInst && (n += 1)
                    inst isa TP.LLVM.CallInst || continue
                    name = TP.LLVM.name(TP.LLVM.called_operand(inst))
                    push!(names, name)
                    if name == TP.TAPE_SCOPE_ENTER && bb != first(TP.LLVM.blocks(f))
                        pred = only(TP.LLVM.predecessors(bb))
                        branch = TP.LLVM.terminator(pred)
                        @test TP.LLVM.isconditional(branch)
                        @test first(TP.LLVM.successors(branch)) == bb
                        push!(guards, TP.LLVM.name(pred))
                    end
                end
                called[TP.LLVM.name(f)] = names
                stores[TP.LLVM.name(f)] = n
            end
            return (; changed, called, stores, marked, guards)
        finally
            TP.LLVM.dispose(mod)
        end
    end
end

@testset "A derivative borrows its workspace with its first cache" begin
    # One cache in a branch: it gets the frame, which starts as two words that the store before
    # each return leaves in the frame.
    first = tpi_scope(
        TPI_HEAD * """
            define double @d(double %x, i64 %n) "enzyme_tape_scope"="extent" {
            entry:
              %slot = alloca double
              %c = icmp eq i64 %n, 0
              br i1 %c, label %out, label %work
            work:
              %p = call i8* @enzyme_tape_alloc(i64 %n)
              call void @other(i8* %p)
              call void @inner(i64 %n)
              call void @enzyme_tape_free(i8* %p)
              ret double %x
            out:
              ret double 0.0
            }
            """
    )
    @test first.changed && !first.marked
    @test first.called["d"] == ["enzyme_tape_scope_alloc", "other", "inner", "enzyme_tape_free"]
    @test first.called["enzyme_tape_scope_alloc"] == [TP.TAPE_SCOPE_MALLOC]
    @test first.stores["d"] == 2 + 2

    # Two caches in two branches: either may be the first.
    branches = tpi_scope(
        TPI_HEAD * """
            define double @d(double %x, i64 %n) "enzyme_tape_scope"="extent" {
            entry:
              %c = icmp eq i64 %n, 0
              br i1 %c, label %a, label %b
            a:
              %p = call i8* @enzyme_tape_alloc(i64 8)
              call void @enzyme_tape_free(i8* %p)
              br label %out
            b:
              %q = call i8* @enzyme_tape_alloc(i64 %n)
              call void @enzyme_tape_free(i8* %q)
              br label %out
            out:
              ret double %x
            }
            """
    )
    @test branches.called["d"] == ["enzyme_tape_scope_alloc", "enzyme_tape_free", "enzyme_tape_scope_alloc", "enzyme_tape_free"]
    @test branches.stores["d"] == 2 + 1

    # Small caches come out of chunks: the function that takes a chunk gets the frame in a
    # copy, and a function of the module that has no frame to pass keeps the one without.
    reserve = """
    define double @d(double %x, i64 %n) "enzyme_tape_scope"="extent" {
    entry:
      %arena = alloca i64
      %c = icmp eq i64 %n, 0
      br i1 %c, label %out, label %work
    work:
      %p = call i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 %n)
      %q = call i8* @enzyme_tape_alloc(i64 %n)
      call void @callee(i64* %arena, i64 %n)
      %r = call i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 16)
      call void @enzyme_tape_free(i8* %q)
      br label %out
    out:
      call void @__enzyme_caller_tape_release(i64* %arena)
      ret double %x
    }
    """
    chunks = tpi_scope(TPI_HEAD * TPI_ARENA * TPI_CALLEE * reserve)
    @test chunks.called["d"] == [
        TP.TAPE_SCOPE_RESERVE, "enzyme_tape_scope_alloc", "callee", TP.TAPE_SCOPE_RESERVE,
        "enzyme_tape_free", TP.TAPE_ARENA_RELEASE,
    ]
    @test chunks.called[TP.TAPE_SCOPE_RESERVE] == ["enzyme_tape_scope_alloc", "enzyme_tape_scope_alloc"]
    @test chunks.called["callee"] == [TP.TAPE_ARENA_RESERVE]
    @test chunks.called[TP.TAPE_ARENA_RESERVE] == ["enzyme_tape_alloc", "enzyme_tape_alloc"]
    @test chunks.stores["d"] == 2 + 1
    # Where only the derivative used that function, its copy replaces it.
    only_d = tpi_scope(TPI_HEAD * TPI_ARENA * replace(reserve, "  call void @callee(i64* %arena, i64 %n)\n" => ""))
    @test only_d.called["d"][1] == TP.TAPE_SCOPE_RESERVE
    @test !haskey(only_d.called, TP.TAPE_ARENA_RESERVE)

    # An arena that starts empty takes a chunk for its first small cache. One that starts with a
    # chunk in the frame may not (repair `tape_frame_chunk`), so what may take a cache after it
    # may still be the first to borrow.
    after_small(arena, more) = tpi_scope(
        TPI_HEAD * TPI_ARENA * """
            define double @d(double %x, i64 %n) "enzyme_tape_scope"="extent" {
            entry:
              %arena = alloca $arena
              %state = bitcast $arena* %arena to i64*
              %p = call i8* @__enzyme_caller_tape_reserve(i64* %state, i64 %n)
              %c = icmp eq i64 %n, 0
            $more
            out:
              call void @__enzyme_caller_tape_release(i64* %state)
              ret double %x
            }
            """
    )
    empty, in_frame = "[3 x i64]", "[38 x i64]"
    branch = "  br i1 %c, label %out, label %work\nwork:\n"
    helper = "  call void @inner(i64 %n)\n  br label %out"
    direct = "  %q = call i8* @enzyme_tape_alloc(i64 %n)\n  call void @enzyme_tape_free(i8* %q)\n  br label %out"
    @test after_small(empty, branch * helper).called["d"] == [TP.TAPE_SCOPE_RESERVE, "inner", TP.TAPE_ARENA_RELEASE]
    maybe = after_small(in_frame, branch * helper)
    @test maybe.called["d"] == [TP.TAPE_SCOPE_RESERVE, TP.TAPE_SCOPE_ENTER, "inner", TP.TAPE_ARENA_RELEASE]
    @test maybe.guards == ["work"]
    # Where the other always runs, the derivative borrows first of all, as below.
    @test after_small(empty, helper).called["d"][1] == TP.TAPE_SCOPE_RESERVE
    @test after_small(in_frame, helper).called["d"] == [TP.TAPE_SCOPE_ENTER, TP.TAPE_ARENA_RESERVE, "inner", TP.TAPE_ARENA_RELEASE]
    # A cache that gets the frame borrows by itself if it is the first.
    for arena in (empty, in_frame)
        @test after_small(arena, branch * direct).called["d"] ==
            [TP.TAPE_SCOPE_RESERVE, "enzyme_tape_scope_alloc", "enzyme_tape_free", TP.TAPE_ARENA_RELEASE]
    end

    # A function that may take a cache runs where no cache of the derivative ran before: the
    # derivative borrows with a call of its own, first of all.
    for body in (
            """
            entry:
              %arena = alloca i64
              call void @inner(i64 %n)
              %p = call i8* @enzyme_tape_alloc(i64 %n)
              call void @enzyme_tape_free(i8* %p)
              ret double %x
            """,
            """
            entry:
              %arena = alloca i64
              %c = icmp eq i64 %n, 0
              br i1 %c, label %a, label %b
            a:
              %p = call i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 %n)
              br label %out
            b:
              call void @callee(i64* %arena, i64 %n)
              br label %out
            out:
              call void @__enzyme_caller_tape_release(i64* %arena)
              ret double %x
            """,
        )
        own = tpi_scope(TPI_HEAD * TPI_ARENA * TPI_CALLEE * "define double @d(double %x, i64 %n) \"enzyme_tape_scope\"=\"extent\" {\n" * body * "}\n")
        @test own.called["d"][1] == TP.TAPE_SCOPE_ENTER
        @test !("enzyme_tape_scope_alloc" in own.called["d"]) && !haskey(own.called, TP.TAPE_SCOPE_RESERVE)
        @test own.stores["d"] == 1
    end

    # A function of the module that takes no cache may run before the first cache, whatever
    # else it calls: one that only throws or gives a cache back. One that reaches a cache
    # through another function may not.
    quiet = """
    define internal void @quiet(i8* %p) {
    entry:
      call void @other(i8* %p)
      call void @enzyme_tape_free(i8* %p)
      ret void
    }
    define internal void @outer(i64 %n) {
    entry:
      call void @quiet(i8* null)
      call void @inner(i64 %n)
      ret void
    }
    define double @d(double %x, i64 %n) "enzyme_tape_scope"="extent" {
    entry:
      call void @quiet(i8* null)
      %p = call i8* @enzyme_tape_alloc(i64 %n)
      call void @enzyme_tape_free(i8* %p)
      ret double %x
    }
    """
    harmless = tpi_scope(TPI_HEAD * quiet)
    @test harmless.called["d"] == ["quiet", "enzyme_tape_scope_alloc", "enzyme_tape_free"]
    reaches = tpi_scope(TPI_HEAD * replace(quiet, "entry:\n  call void @quiet(i8* null)\n  %p" => "entry:\n  call void @outer(i64 %n)\n  %p"))
    @test reaches.called["d"] == [TP.TAPE_SCOPE_ENTER, "outer", "enzyme_tape_alloc", "enzyme_tape_free"]

    # A helper can be first, follow a reserve, or run again. The release on the
    # bypass is not a borrower. Entry must be guarded at the loop, never at entry.
    mixed = tpi_scope(
        TPI_HEAD * TPI_ARENA * TPI_CALLEE * """
            define void @d(i64 %n, i1 %skip, i1 %direct) "enzyme_tape_scope"="extent" {
            entry:
              %arena = alloca i64
              br i1 %skip, label %out, label %work
            work:
              br i1 %direct, label %chunk, label %loop
            chunk:
              %p = call i8* @__enzyme_caller_tape_reserve(i64* %arena, i64 %n)
              br label %loop
            loop:
              %i = phi i64 [0, %work], [0, %chunk], [%next, %loop]
              call void @callee(i64* %arena, i64 %n)
              %next = add i64 %i, 1
              %again = icmp ult i64 %next, %n
              br i1 %again, label %loop, label %out
            out:
              call void @__enzyme_caller_tape_release(i64* %arena)
              ret void
            }
            """
    )
    @test mixed.guards == ["loop"]
    @test mixed.called["d"] == [TP.TAPE_SCOPE_RESERVE, TP.TAPE_SCOPE_ENTER, "callee", TP.TAPE_ARENA_RELEASE]
    @test mixed.stores["d"] == 2 + 1

    # A tracked cache can be the only cache in the module.
    tracked = tpi_scope(
        """
        declare i8* @enzyme_tracked_tape_take(i8*)
        define void @d(i1 %skip) "enzyme_tape_scope"="extent" {
        entry:
          br i1 %skip, label %out, label %work
        work:
          %p = call i8* @enzyme_tracked_tape_take(i8* null)
          br label %out
        out:
          ret void
        }
        """
    )
    @test tracked.guards == ["work"]
    @test tracked.called["d"] == [TP.TAPE_SCOPE_ENTER, TP.TRACKED_TAPE_TAKE]

    # A borrower whose address escapes could be called on either arm.
    ptr = TPI_TYPED_POINTERS ? "void (i64)*" : "ptr"
    escaped = tpi_scope(TPI_HEAD * "@callback = global $ptr @inner\n" * quiet)
    @test escaped.called["d"] == [TP.TAPE_SCOPE_ENTER, "quiet", "enzyme_tape_alloc", "enzyme_tape_free"]
    @test isempty(escaped.guards)

    # The first call of a split derivative keeps the workspace, and stores nothing.
    keep = tpi_scope(
        TPI_HEAD * """
            define i8* @aug(double %x, i64 %n) "enzyme_tape_scope"="keep" {
            entry:
              %p = call i8* @enzyme_tape_alloc(i64 %n)
              ret i8* %p
            }
            """
    )
    @test keep.called["aug"] == [TP.TAPE_SCOPE_ENTER, "enzyme_tape_alloc"] && keep.stores["aug"] == 0

    # A derivative without pooled caches loses its mark, and nothing else.
    none = tpi_scope(
        """
        define double @d(double %x) "enzyme_tape_scope"="extent" {
        entry:
          %y = fmul double %x, %x
          ret double %y
        }
        """
    )
    @test none.changed && !none.marked && isempty(none.called["d"]) && none.stores["d"] == 0
end
