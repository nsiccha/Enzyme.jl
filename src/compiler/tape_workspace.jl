# Workspaces for the Reverse caches: a gradient call borrows one for as long as it runs, and
# takes its pooled caches from it (repair `tape_workspaces`).
#
# The pools of Reverse caches (`tape_pool`, `tracked_tape_pool`) keep what derivatives give back
# so that the next derivative takes it instead of allocating. They kept it in one part per
# thread, chosen by `Threads.threadid()` and guarded by a lock: a task may give a cache back on
# another thread than the one it took it on, so a part saw other threads, and a block that came
# back elsewhere had to find the part that lent it. A workspace instead belongs to one task
# from the first possible use in a top-level derivative to its return:
#
# - The derivative marks its own extent. Where a derivative has pooled caches, the function
#   that Julia calls for it (`add_tape_scope!`) keeps two words in its frame and enters with
#   the first cache it takes: each `malloc` of a cache that may be the first gets the frame
#   (`enzyme_tape_scope_malloc`), which costs no call more. Where something else may take a
#   cache first, it calls `enzyme_tape_scope_enter` before that use. Until then the store
#   before a return changes only the frame. A derivative without pooled caches needs neither.
# - Entering (`tape_scope_enter`) gives the running task a workspace that no task owns, and the
#   store gives it up: it writes `nothing` into `TapeWorkspace.owner`. In between, only that
#   task touches the workspace, so nothing is locked and nothing passes between threads: a task
#   that continues on another thread finds its workspace again.
# - A cache site (`tape_pool_malloc`, `tape_pool_free`, `tracked_tape_take`,
#   `tracked_tape_give`) looks at the workspace last used on the running thread and takes it if
#   `owner` is the running task. The thread id only says where to look first.
# - A task that owns no workspace gets a new cache and frees what it gives back. That is always
#   correct: a pooled block is a block from `malloc`, and a pooled cache of references a Julia
#   object. Derivatives that another derivative calls (the bodies of threaded loops and of
#   tasks, nested ones) take no pooled caches at all (see `tape_pool_enabled`).
#
# An exception that leaves a derivative skips the store, so the workspace stays with its task.
# The task's next derivative uses it: `tape_scope_enter` cannot tell a derivative that another
# one called on the same task from one that follows a derivative that threw, except by where its
# frame is. A frame that is not below the frame the workspace was borrowed in comes after it,
# and starts over. Otherwise the workspace stays with the task until that happens or the task
# ends; a workspace whose task has ended is free to take.
#
# A split derivative takes its caches in one call and gives them back in another, so it has no
# extent of its own. Its first call makes the running task keep a workspace
# (`tape_scope_enter` without a frame), which the task gives up with the next derivative that
# has an extent, or when it ends.
#
# A workspace counts, by class, the blocks of native memory it handed out that have not come
# back, and keeps a block only in place of one of these of the same class (repair
# `lent_tape_blocks`). A block the C library allocated can so take the place of one the
# workspace lent, but the number of blocks of a class does not grow with it (repair
# `exact_tape_loans`). Whatever did not come back when the derivative returned never will, so
# the counts start again with the next derivative.
#
# Each workspace sets aside some of the limit of either pool for itself (its quota), so that a
# derivative seldom changes what the threads share. A change of a limit reaches the workspaces
# that no derivative holds at once, and one that a derivative holds when a derivative next
# takes it (`TAPE_POOL_EPOCH`).

# How far apart two threads' entries in `TapeWorkspaces.memo` are, in words: two cache lines.
const TAPE_WORKSPACE_STRIDE = 16
# The words before and after the lists of a workspace that keep them out of the cache lines of
# whatever the allocator put next to them.
const TAPE_WORKSPACE_PAD = 8

# Pooled caches of Julia references of one type: the first `count` of `caches`.
mutable struct TrackedTapeList
    caches::Vector{Any}
    count::Int
end

# Stands for the caches of a type that a workspace has kept none of. It has room for none, so it
# stays empty.
const NO_TRACKED_TAPES = TrackedTapeList(Any[], 0)

mutable struct TapeWorkspace
    const before::NTuple{8, Int}
    # The task that is inside a derivative that took this in `tape_scope_enter`, or `nothing`.
    # The derivative itself stores `nothing` here before it returns.
    @atomic owner::Union{Nothing, Task}
    # The address `tape_scope_enter` got from that derivative, inside its frame.
    frame::UInt
    # The value of `TAPE_POOL_EPOCH` this has taken into account.
    epoch::Int
    # Native memory (`tape_pool`). The first block of each class, or `C_NULL`, at
    # `TAPE_WORKSPACE_PAD` plus the class: a block the pool keeps holds the next block of its
    # class in its first word (every class is at least 16 bytes).
    const heads::Vector{Ptr{Cvoid}}
    # By class, how many blocks this handed out (from its lists or from `malloc`) since its
    # derivative began that have not come back, and their sum.
    const lent::Vector{Int}
    lending::Int
    # How many blocks the lists hold and their bytes, each block counted at its class's size, at
    # most a quarter below the size `malloc` gave it; and how many bytes the lists may hold.
    count::Int
    bytes::Int
    quota::Int
    # Caches of Julia references (`tracked_tape_pool`), by `TrackedTapeKind.index`, and as above.
    tapes::Vector{TrackedTapeList}
    tape_count::Int
    tape_bytes::Int
    tape_quota::Int
    const after::NTuple{8, Int}
end

const TAPE_WORKSPACE_GAP = ntuple(Returns(0), Val(8))

# Where `owner` is in a workspace, which the GC does not move.
const TAPE_WORKSPACE_OWNER = fieldoffset(TapeWorkspace, Base.fieldindex(TapeWorkspace, :owner))

# Counts the changes of the limits of the pools.
const TAPE_POOL_EPOCH = Threads.Atomic{Int}(0)

TapeWorkspace() = TapeWorkspace(
    TAPE_WORKSPACE_GAP, nothing, UInt(0), TAPE_POOL_EPOCH[],
    fill(C_NULL, TAPE_POOL_CLASSES + 2 * TAPE_WORKSPACE_PAD), zeros(Int, TAPE_POOL_CLASSES + 2 * TAPE_WORKSPACE_PAD),
    0, 0, 0, 0, TrackedTapeList[], 0, 0, 0, TAPE_WORKSPACE_GAP,
)

mutable struct TapeWorkspaces
    # Every workspace. Replaced by a longer one, never changed.
    @atomic all::Vector{TapeWorkspace}
    # The workspace last used on each thread, `TAPE_WORKSPACE_STRIDE` apart, by thread id. Their
    # number is a power of two.
    memo::Vector{TapeWorkspace}
end

const tape_workspaces = TapeWorkspaces(TapeWorkspace[], TapeWorkspace[])

# How often a cache site ran on a task that owned no workspace (not exact: threads race), in
# cache lines of its own.
mutable struct TapeUnowned
    const before::NTuple{8, Int}
    count::Int
    const after::NTuple{8, Int}
end

const tape_unowned = TapeUnowned(TAPE_WORKSPACE_GAP, 0, TAPE_WORKSPACE_GAP)

# Where `memo` holds the running thread's workspace. Threads added since Enzyme loaded share
# those of others.
@inline tape_workspace_slot(memo::Vector{TapeWorkspace})::Int =
    (((Threads.threadid() - 1) & ((length(memo) ÷ TAPE_WORKSPACE_STRIDE) - 2)) + 1) * TAPE_WORKSPACE_STRIDE

# The workspace that `ct` owns, noted as the one last used on the running thread, or `nothing`.
@noinline function find_tape_workspace(spaces::TapeWorkspaces, ct::Task, i::Int)::Union{Nothing, TapeWorkspace}
    all = @atomic :acquire spaces.all
    for ws in all
        if (@atomic :monotonic ws.owner) === ct
            @inbounds spaces.memo[i] = ws
            return ws
        end
    end
    tape_unowned.count += 1
    return nothing
end

# The workspace the running task owns, or `nothing`.
@inline function tape_workspace()::Union{Nothing, TapeWorkspace}
    ct = current_task()
    spaces = tape_workspaces
    memo = spaces.memo
    i = tape_workspace_slot(memo)
    ws = @inbounds memo[i]
    (@atomic :monotonic ws.owner) === ct && return ws
    return find_tape_workspace(spaces, ct, i)
end

# Take `ws`, which no running task owns, for `ct`, and return whether that worked.
@inline function claim_tape_workspace!(ws::TapeWorkspace, ct::Task)::Bool
    owner = @atomic :monotonic ws.owner
    (owner === nothing || istaskdone(owner)) || return false
    return (@atomicreplace :acquire_release :monotonic ws.owner owner => ct).success
end

# Give back what the quotas of the workspaces that no task owns leave unused of `pool`'s limit,
# and with `own` also what the quota of the workspace of the running task leaves unused. Not
# while that workspace asks for room: it asks for what it lacks beyond its quota.
function trim_workspace_quotas!(pool::TapePool, own::Bool = false)
    ct = current_task()
    for ws in @atomic :acquire tape_workspaces.all
        mine = own && (@atomic :monotonic ws.owner) === ct
        (mine || claim_tape_workspace!(ws, ct)) || continue
        unused = ws.quota - ws.bytes
        ws.quota = ws.bytes
        mine || @atomic :release ws.owner = nothing
        @atomic pool.reserved -= unused
    end
    return nothing
end

# Set aside at least `bytes` of the limit of `pool` (`tape_pool` or `tracked_tape_pool`) for a
# workspace, and return how many, or 0 if that many are not left. `bytes` is what the workspace
# lacks beyond its quota, so it keeps what its quota leaves unused: without that it would lack
# as much again, and what it asks for would never fit.
@noinline function reserve_workspace_bytes!(pool, bytes::Int)::Int
    trimmed = false
    while true
        limit = @atomic pool.limit
        bytes <= limit || return 0
        reserved = @atomic pool.reserved
        # More than it needs now, so that a workspace seldom asks. A limit near `typemax(Int)`
        # leaves no room for a sum.
        room = max(bytes, limit ÷ (4 * max(1, length(@atomic :acquire tape_workspaces.all))))
        room <= limit - reserved || (room = bytes)
        if room <= limit - reserved
            (@atomicreplace pool.reserved reserved => reserved + room).success && return room
        elseif trimmed
            return 0
        else
            trim_workspace_quotas!(pool)
            trimmed = true
        end
    end
    return 0
end

# Take the first block of class `k` out of `ws`, or return `C_NULL`.
@inline function unlink_tape_block!(ws::TapeWorkspace, k::Int)::Ptr{Cvoid}
    ptr = @inbounds ws.heads[k + TAPE_WORKSPACE_PAD]
    ptr == C_NULL && return ptr
    @inbounds ws.heads[k + TAPE_WORKSPACE_PAD] = unsafe_load(Ptr{Ptr{Cvoid}}(ptr))
    ws.count -= 1
    ws.bytes -= Int(tape_class_size(k))
    return ptr
end

# Count a block of class `k` as lent by `ws`: the class it comes back to.
@inline function lend_tape_block!(ws::TapeWorkspace, k::Int)
    @inbounds ws.lent[k + TAPE_WORKSPACE_PAD] += 1
    ws.lending += 1
    return nothing
end

# Take a block of class `c` or of one of the next classes out of `ws` and count it as lent in
# its own class, or return `C_NULL`.
@inline function pop_tape_block!(ws::TapeWorkspace, c::Int)::Ptr{Cvoid}
    for k in c:min(c + TAPE_POOL_CLASS_REACH, TAPE_POOL_CLASSES)
        ptr = unlink_tape_block!(ws, k)
        if ptr != C_NULL
            lend_tape_block!(ws, k)
            return ptr
        end
    end
    return C_NULL
end

# Put `ptr`, a block of class `c`, into `ws` in place of a block of that class it lent, and
# return whether it was kept. In place of one of another class it is not: a block from
# elsewhere would then stay in a class whose blocks all came back, in place of a block of a
# class the next derivative allocates anew, and the pool would grow with every derivative. A
# block that finds no room counts as come back: a full pool keeps what it holds. Freeing other
# blocks to keep this one would only move which blocks stay allocated in the C library's heap.
@inline function push_tape_block!(pool::TapePool, ws::TapeWorkspace, c::Int, ptr::Ptr{Cvoid})::Bool
    (@inbounds ws.lent[c + TAPE_WORKSPACE_PAD]) > 0 || return false
    @inbounds ws.lent[c + TAPE_WORKSPACE_PAD] -= 1
    ws.lending -= 1
    size = Int(tape_class_size(c))
    if ws.bytes + size > ws.quota
        room = reserve_workspace_bytes!(pool, ws.bytes + size - ws.quota)
        room == 0 && return false
        ws.quota += room
    end
    unsafe_store!(Ptr{Ptr{Cvoid}}(ptr), @inbounds ws.heads[c + TAPE_WORKSPACE_PAD])
    @inbounds ws.heads[c + TAPE_WORKSPACE_PAD] = ptr
    ws.count += 1
    ws.bytes += size
    return true
end

# Forget the blocks `ws` lent that did not come back.
@noinline function forget_tape_loans!(ws::TapeWorkspace)
    fill!(ws.lent, 0)
    ws.lending = 0
    return nothing
end

# Free every block of native memory of `ws`, which the running task owns, and give up its quota.
function release_tape_blocks!(pool::TapePool, ws::TapeWorkspace)
    for k in 1:TAPE_POOL_CLASSES
        while true
            ptr = unlink_tape_block!(ws, k)
            ptr == C_NULL && break
            ccall(:free, Cvoid, (Ptr{Cvoid},), ptr)
        end
    end
    unused = ws.quota
    ws.quota = 0
    @atomic pool.reserved -= unused
    return nothing
end

# Do what `release!` does (`release_tape_blocks!` or `release_tracked_tapes!`) to every
# workspace of `pool` that no other running task owns.
function release_workspaces!(release!::F, pool) where {F}
    ct = current_task()
    for ws in @atomic :acquire tape_workspaces.all
        if (@atomic :monotonic ws.owner) === ct
            # Inside a derivative of this task.
            release!(pool, ws)
        elseif claim_tape_workspace!(ws, ct)
            release!(pool, ws)
            @atomic :release ws.owner = nothing
        end
    end
    return nothing
end

"""
    tape_pool_malloc(size)

A block of at least `size` bytes for a Reverse cache: a block the pool keeps, or a new one from
`malloc`. Below `TAPE_POOL_SHARED_BYTES`, a block of the size class of `size` or of one of the
next four classes, from the workspace of the running task, which counts it as lent in the
class it returns to; from `size` up, the smallest shared block that holds it and is at most a
quarter larger.
"""
function tape_pool_malloc(size::Csize_t)::Ptr{Cvoid}
    pool = tape_pool
    (@atomic :monotonic pool.limit) == 0 && return ccall(:malloc, Ptr{Cvoid}, (Csize_t,), size)
    if size <= tape_class_size(TAPE_POOL_CLASSES)
        c = tape_class_above(size)
        ws = tape_workspace()
        if ws !== nothing
            ptr = pop_tape_block!(ws, c)
            ptr == C_NULL || return ptr
        end
        # A block of the class's size returns to the class when it is freed, or to one of the
        # next classes, where the C library gave more: it is lent in the class it returns to.
        ptr = ccall(:malloc, Ptr{Cvoid}, (Csize_t,), tape_class_size(c))
        (ws === nothing || ptr == C_NULL) || lend_tape_block!(ws, min(tape_class_below(tape_block_size(ptr)), TAPE_POOL_CLASSES))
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
make room. A smaller one goes to the workspace of the running task in place of a block of its
class that the workspace lent; a block in place of none, or of a task that owns no workspace,
is freed.
"""
function tape_pool_free(ptr::Ptr{Cvoid})::Cvoid
    ptr == C_NULL && return nothing
    pool = tape_pool
    if (@atomic :monotonic pool.limit) != 0
        size = tape_block_size(ptr)
        if size >= TAPE_POOL_SHARED_BYTES
            give_shared_tape_block!(pool, ptr, size) && return nothing
        elseif size >= 16
            ws = tape_workspace()
            ws !== nothing && push_tape_block!(pool, ws, tape_class_below(size), ptr) && return nothing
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

# Take into account the changes of the pools' limits since `ws`, which the running task owns,
# last did: where a pool is turned off or holds more than its limit, `ws` gives up what it
# holds of it.
@noinline function settle_tape_workspace!(ws::TapeWorkspace)
    # A change after this is read counts again.
    ws.epoch = TAPE_POOL_EPOCH[]
    pool = tape_pool
    limit = @atomic pool.limit
    ws.quota != 0 && (limit == 0 || (@atomic pool.reserved) > limit) && release_tape_blocks!(pool, ws)
    tracked = tracked_tape_pool
    limit = @atomic tracked.limit
    ws.tape_quota != 0 && (limit == 0 || (@atomic tracked.reserved) > limit) && release_tracked_tapes!(tracked, ws)
    return nothing
end

# `ws` belongs to the running task from now on, for the derivative whose frame holds `frame`.
@inline function begin_tape_scope!(ws::TapeWorkspace, frame::UInt)
    ws.frame = frame
    ws.lending == 0 || forget_tape_loans!(ws)
    ws.epoch == TAPE_POOL_EPOCH[] || settle_tape_workspace!(ws)
    return nothing
end

# The running task, which owns `ws`, enters a derivative whose frame holds `frame`. Whether that
# derivative is the one that gives `ws` up: not if it runs inside the one that took `ws`.
@inline function reenter_tape_scope!(ws::TapeWorkspace, frame::UInt)::Bool
    # A frame below that of the derivative that took `ws` is inside it, or follows one that threw
    # from higher up the stack, which the task's stack does not tell apart. A split derivative
    # (no frame) takes its caches in addition to those the task holds.
    if frame != 0 && frame >= ws.frame
        begin_tape_scope!(ws, frame)
        return true
    end
    # The workspace may stay with its task for long, so a limit that another task changed
    # meanwhile counts now. What `ws` holds, no derivative uses.
    ws.epoch == TAPE_POOL_EPOCH[] || settle_tape_workspace!(ws)
    return false
end

# A workspace for `ct`, which owns none that the running thread used last: the one it owns, one
# that no running task owns, or a new one. `nothing` if `ct` is inside the derivative that took
# the one it owns.
@noinline function enter_tape_scope_elsewhere!(spaces::TapeWorkspaces, ct::Task, i::Int, frame::UInt)::Union{Nothing, TapeWorkspace}
    all = @atomic :acquire spaces.all
    for ws in all
        if (@atomic :monotonic ws.owner) === ct
            @inbounds spaces.memo[i] = ws
            return reenter_tape_scope!(ws, frame) ? ws : nothing
        end
    end
    for ws in all
        if claim_tape_workspace!(ws, ct)
            @inbounds spaces.memo[i] = ws
            begin_tape_scope!(ws, frame)
            return ws
        end
    end
    ws = TapeWorkspace()
    @atomic :release ws.owner = ct
    begin_tape_scope!(ws, frame)
    while true
        longer = push!(copy(all), ws)
        (@atomicreplace :acquire_release :acquire spaces.all all => longer).success && break
        all = @atomic :acquire spaces.all
    end
    @inbounds spaces.memo[i] = ws
    return ws
end

"""
    tape_scope_enter(frame)

What a derivative with pooled caches calls before it takes one, with the address `frame` of two
words in its frame: the running task takes a workspace for the caches of this derivative. The
first word gets what the derivative stores before it returns, and the second the address it
stores it at. That gives the workspace up: it is `nothing`, into the `owner` of the workspace.
A derivative that runs inside another one of its task uses the workspace of that one, and its
store changes only its own frame.

The first call of a split derivative passes `C_NULL` and stores nothing: the task keeps the
workspace.
"""
function tape_scope_enter(frame::Ptr{UInt})::Cvoid
    ct = current_task()
    spaces = tape_workspaces
    memo = spaces.memo
    i = tape_workspace_slot(memo)
    ws = @inbounds memo[i]
    owner = @atomic :monotonic ws.owner
    entered = if owner === ct
        reenter_tape_scope!(ws, UInt(frame))
    elseif owner === nothing && (@atomicreplace :acquire_release :monotonic ws.owner nothing => ct).success
        begin_tape_scope!(ws, UInt(frame))
        true
    else
        elsewhere = enter_tape_scope_elsewhere!(spaces, ct, i, UInt(frame))
        elsewhere === nothing || (ws = elsewhere)
        elsewhere !== nothing
    end
    frame == C_NULL && return nothing
    if entered
        unsafe_store!(frame, UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), nothing)), 1)
        unsafe_store!(frame, UInt(pointer_from_objref(ws)) + TAPE_WORKSPACE_OWNER, 2)
    else
        # The store changes the second word, which no longer says that the derivative has
        # yet to enter (`tape_scope_malloc`).
        unsafe_store!(frame, UInt(0), 1)
        unsafe_store!(frame, UInt(frame) + sizeof(UInt), 2)
    end
    return nothing
end

"""
    tape_scope_malloc(size, frame)

[`tape_pool_malloc`](@ref) for a derivative that enters with the first cache it takes: this is
[`tape_scope_enter`](@ref) as well if its frame still holds its own address as the one to store
at, which is how the derivative starts.
"""
function tape_scope_malloc(size::Csize_t, frame::Ptr{UInt})::Ptr{Cvoid}
    unsafe_load(frame, 2) == UInt(frame) && @inline tape_scope_enter(frame)
    return @inline tape_pool_malloc(size)
end

"""
    reset_tape_workspaces!()

Forget every workspace, without freeing what it holds, and give each thread one to look at
first. Enzyme runs this as it loads ([`reset_tape_pool!`](@ref)).
"""
function reset_tape_workspaces!()
    spaces = tape_workspaces
    n = nextpow(2, Threads.maxthreadid())
    all = Vector{TapeWorkspace}(undef, n)
    for i in eachindex(all)
        all[i] = TapeWorkspace()
    end
    memo = Vector{TapeWorkspace}(undef, (n + 1) * TAPE_WORKSPACE_STRIDE)
    for i in eachindex(memo)
        memo[i] = all[((i - 1) ÷ TAPE_WORKSPACE_STRIDE) % n + 1]
    end
    spaces.memo = memo
    @atomic :release spaces.all = all
    tape_unowned.count = 0
    return nothing
end

# The extent of a derivative, in its own code.

const TAPE_SCOPE_ATTRIBUTE = "enzyme_tape_scope"
const TAPE_SCOPE_ENTER = "enzyme_tape_scope_enter"
const TAPE_SCOPE_MALLOC = "enzyme_tape_scope_malloc"
# libEnzyme's functions for the small caches of a derivative, which it cuts out of chunks: the
# first takes a chunk with `malloc` when the last one is used up, the second frees the chunks.
const TAPE_ARENA_RESERVE = "__enzyme_caller_tape_reserve"
const TAPE_ARENA_RELEASE = "__enzyme_caller_tape_release"
# The first of them with the frame of a derivative as one more argument.
const TAPE_SCOPE_RESERVE = "__enzyme_caller_tape_scope_reserve"

# Mark `adjointf`, the function Julia calls for a derivative, as the extent of its caches: every
# cache it takes it gives back before it returns. In split mode `augmented_primalf` takes the
# caches and `adjointf` gives them back in another call, so the first is marked as keeping a
# workspace.
function mark_tape_scope!(adjointf::LLVM.Function, augmented_primalf)
    if augmented_primalf === nothing
        push!(LLVM.function_attributes(adjointf), LLVM.StringAttribute(TAPE_SCOPE_ATTRIBUTE, "extent"))
    else
        push!(LLVM.function_attributes(augmented_primalf), LLVM.StringAttribute(TAPE_SCOPE_ATTRIBUTE, "keep"))
    end
    return nothing
end

function tape_scope_attribute(f::LLVM.Function)
    for attr in collect(LLVM.function_attributes(f))
        attr isa LLVM.StringAttribute && LLVM.kind(attr) == TAPE_SCOPE_ATTRIBUTE && return attr
    end
    return nothing
end

# Whether `mod` calls the function `name`.
function calls_tape_function(mod::LLVM.Module, name::String)::Bool
    return haskey(mod.functions, name) && !isempty(LLVM.uses(mod.functions[name]))
end

# Whether the derivative in `mod` takes a cache from a pool or gives one back.
function has_pooled_tapes(mod::LLVM.Module)::Bool
    for name in keys(TAPE_POOL_FUNCTIONS)
        calls_tape_function(mod, name) && return true
    end
    return calls_tape_function(mod, TRACKED_TAPE_TAKE) || calls_tape_function(mod, TRACKED_TAPE_GIVE)
end

# Whether `inst` is the call that gets the task's GC stack, which stays first in its function.
function is_pgcstack_call(inst::LLVM.Instruction)::Bool
    inst isa LLVM.CallInst || return false
    callee = LLVM.called_operand(inst)
    return callee isa LLVM.Function && occursin("get_pgcstack", LLVM.name(callee))
end

# The first instruction of `f` that is neither one of its `alloca`s nor that call.
function first_tape_scope_instruction(f::LLVM.Function)::LLVM.Instruction
    for inst in LLVM.instructions(first(LLVM.blocks(f)))
        (inst isa LLVM.AllocaInst || is_pgcstack_call(inst)) && continue
        return inst
    end
    error("Enzyme: the derivative $(LLVM.name(f)) has an entry block without a terminator")
end

# Whether `f` itself calls `callee`.
function calls_tape_function(f::LLVM.Function, callee::LLVM.Function)::Bool
    for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
        inst isa LLVM.CallInst && LLVM.called_operand(inst) == callee && return true
    end
    return false
end

# Whether the call `inst` takes a cache with a `malloc` that can say for which derivative: it
# calls `alloc` (`enzyme_tape_alloc`) or `reserve`, the function that cuts small caches out of
# chunks it takes with `alloc`, if `mod` has such a one.
function takes_scoped_tape(inst::LLVM.CallInst, alloc::LLVM.Function, reserve::Union{Nothing, LLVM.Function})::Bool
    callee = LLVM.called_operand(inst)
    return callee == alloc || (reserve !== nothing && callee == reserve)
end

# Whether the call `inst` itself takes a cache from a pool without saying for which derivative:
# it calls an entry point of a pool that hands a cache out, or the shared derivative of a
# callee, which another module holds.
function takes_tape_directly(inst::LLVM.CallBase)::Bool
    callee = strip_constant_casts(LLVM.called_operand(inst))
    callee isa LLVM.Function || return called_shared_callee(inst) !== nothing
    isempty(LLVM.blocks(callee)) || return false
    name = LLVM.name(callee)
    (name == "enzyme_tape_pool_malloc" || name == "enzyme_tape_pool_realloc" || name == TAPE_SCOPE_MALLOC) && return true
    (name == TRACKED_TAPE_TAKE || name == TRACKED_TAPE_COPY) && return true
    return haskey(LLVM.function_attributes(callee), SHARED_CALLEE_DECL_ATTR)
end

# The functions `mod` defines that may take a cache from a pool: those with a call that does
# ([`takes_tape_directly`](@ref)) and those that call one of them. A function that only throws,
# or only gives caches back, is none. If a borrower's address escapes, an indirect
# call could reach it. Keep the unconditional entry in that case.
function tape_taking_functions(mod::LLVM.Module)::Union{Nothing, Set{LLVM.Function}}
    taking = Set{LLVM.Function}()
    work = LLVM.Function[]
    for f in LLVM.functions(mod)
        isempty(LLVM.blocks(f)) && continue
        for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
            inst isa LLVM.CallBase || continue
            if takes_tape_directly(inst)
                push!(work, f)
                break
            end
        end
    end
    while !isempty(work)
        f = pop!(work)
        f in taking && continue
        push!(taking, f)
        push_callers!(work, f) || return nothing
    end
    return taking
end

# Whether the call `inst` may take a cache from a pool without saying for which derivative: it
# does so itself, or it calls one of `taking`, the functions of its module that may.
function may_take_tape(inst::LLVM.CallBase, taking::Set{LLVM.Function})::Bool
    callee = strip_constant_casts(LLVM.called_operand(inst))
    callee isa LLVM.Function && !isempty(LLVM.blocks(callee)) && return callee in taking
    return takes_tape_directly(inst)
end

# Pass the frame to direct allocations as usual. To find the helpers that need a separate
# entry, walk only paths on which the derivative has yet to borrow. Stop at the first
# possible borrower on each path, but not at a small cache that may fit in the frame
# (`may_reserve_in_frame`): the derivative borrows nothing for that. This visits each block
# once, even when different calls in different branches precede the same helper.
function scoped_tape_takers(mod::LLVM.Module, f::LLVM.Function, taking::Set{LLVM.Function})
    takers = LLVM.CallInst[]
    helpers = LLVM.CallBase[]
    alloc = haskey(mod.functions, "enzyme_tape_alloc") ? mod.functions["enzyme_tape_alloc"] : nothing
    reserve = haskey(mod.functions, TAPE_ARENA_RESERVE) ? mod.functions[TAPE_ARENA_RESERVE] : nothing
    # A copy of a function with debug information would share its subprogram.
    if alloc !== nothing && reserve !== nothing && (LLVM.subprogram(reserve) !== nothing || !calls_tape_function(reserve, alloc))
        reserve = nothing
    end
    # A block with a borrower ends the search. Record nothing if the first borrower
    # can enter by itself, otherwise record the call that needs the entry.
    stops = Dict{LLVM.BasicBlock, Union{Nothing, LLVM.CallBase}}()
    layout = LLVM.datalayout(mod)
    for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
        inst isa LLVM.CallBase || continue
        if inst isa LLVM.CallInst && alloc !== nothing && takes_scoped_tape(inst, alloc, reserve)
            push!(takers, inst)
            LLVM.called_operand(inst) != alloc && may_reserve_in_frame(inst, layout) && continue
            get!(stops, bb, nothing)
        elseif !haskey(stops, bb) && may_take_tape(inst, taking)
            stops[bb] = inst
        end
    end
    bypass = false
    work = LLVM.BasicBlock[first(LLVM.blocks(f))]
    seen = Set{LLVM.BasicBlock}()
    while !isempty(work)
        bb = pop!(work)
        bb in seen && continue
        push!(seen, bb)
        if haskey(stops, bb)
            helper = stops[bb]
            helper === nothing || push!(helpers, helper)
            continue
        end
        term = LLVM.terminator(bb)
        bypass |= term isa LLVM.RetInst
        append!(work, LLVM.successors(term))
    end
    # If every normal path needs a workspace and a helper can be first, keep the single
    # entry call. A direct allocation alone can enter at no extra call cost.
    !bypass && !isempty(helpers) && return nothing
    return (; takers, helpers, alloc)
end

# `enzyme_tape_scope_alloc`, a new internal function of `mod` that takes what `alloc`
# (`enzyme_tape_alloc`) takes and the frame of a derivative, and calls
# `enzyme_tape_scope_malloc`.
function tape_scope_alloc_function!(mod::LLVM.Module, alloc::LLVM.Function, T_slot::LLVM.LLVMType)
    name = "enzyme_tape_scope_alloc"
    haskey(mod.functions, name) && return mod.functions[name]
    like = LLVM.function_type(alloc)
    fty = LLVM.FunctionType(LLVM.return_type(like), LLVM.LLVMType[LLVM.parameters(like)..., T_slot])
    callee, callee_ty = get_function!(mod, TAPE_SCOPE_MALLOC, fty)
    fn = LLVM.Function(mod, name, fty)
    fn.linkage = LLVM.Linkage.Internal
    entry = LLVM.BasicBlock(fn, "entry")
    @dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(entry))
        LLVM.ret!(builder, LLVM.call!(builder, callee_ty, callee, collect(LLVM.parameters(fn))))
    end
    return fn
end

# Replace the call `taker` by a call of `scoped`, which takes one more argument: `frame`.
function pass_tape_frame!(builder::LLVM.IRBuilder, taker::LLVM.CallInst, scoped::LLVM.Function, frame::LLVM.Value)
    LLVM.position!(builder, LLVM.before(taker))
    call = LLVM.call!(builder, LLVM.function_type(scoped), scoped, LLVM.Value[LLVM.arguments(taker)..., frame])
    LLVM.replace_uses!(taker, call)
    LLVM.erase!(taker)
    return call
end

# `TAPE_SCOPE_RESERVE`, a copy of `reserve` (`TAPE_ARENA_RESERVE`) in `mod` that takes the frame
# of a derivative as one more argument and passes it to its `malloc`s of a chunk, which are
# calls of `alloc`.
function tape_scope_reserve_function!(
        mod::LLVM.Module, builder::LLVM.IRBuilder, reserve::LLVM.Function, alloc::LLVM.Function, T_slot::LLVM.LLVMType,
    )
    haskey(mod.functions, TAPE_SCOPE_RESERVE) && return mod.functions[TAPE_SCOPE_RESERVE]
    like = LLVM.function_type(reserve)
    fty = LLVM.FunctionType(LLVM.return_type(like), LLVM.LLVMType[LLVM.parameters(like)..., T_slot])
    fn = LLVM.Function(mod, TAPE_SCOPE_RESERVE, fty)
    value_map = Dict{LLVM.Value, LLVM.Value}()
    for (old, new) in zip(LLVM.parameters(reserve), LLVM.parameters(fn))
        value_map[old] = new
    end
    LLVM.clone_into!(fn, reserve; value_map)
    fn.linkage = reserve.linkage
    frame = last(LLVM.parameters(fn))
    scoped = tape_scope_alloc_function!(mod, alloc, T_slot)
    chunks = LLVM.CallInst[]
    for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        inst isa LLVM.CallInst && LLVM.called_operand(inst) == alloc && push!(chunks, inst)
    end
    for chunk in chunks
        pass_tape_frame!(builder, chunk, scoped, frame)
    end
    return fn
end

"""
    add_tape_scope!(mod)::Bool

Make each function of `mod` that [`mark_tape_scope!`](@ref) marked enter before it takes a
cache from a pool of Reverse caches, and before it returns store the first of two words in its
frame at the address in the second, which entering set (`tape_scope_enter`). Between entering
and the store the caches come from the workspace of the running task (`tape_workspace.jl`).

On paths that can skip the workspace, each possible first `malloc` gets the frame
(`tape_scope_malloc`) and each other possible first borrower gets a guarded call to
`enzyme_tape_scope_enter` ([`scoped_tape_takers`](@ref)). A path that throws does not store,
and neither does the first call of a split derivative. Runs after [`use_tape_pool!`](@ref) and
[`use_tracked_tape_pool!`](@ref) and, like them, before GC lowering: the calls it adds are
safepoints.
"""
function add_tape_scope!(mod::LLVM.Module)::Bool
    marked = LLVM.Function[]
    for f in LLVM.functions(mod)
        isempty(LLVM.blocks(f)) && continue
        tape_scope_attribute(f) === nothing || push!(marked, f)
    end
    isempty(marked) && return false
    extents = Bool[]
    for f in marked
        attr = tape_scope_attribute(f)
        push!(extents, LLVM.value(attr) == "extent")
        delete!(LLVM.function_attributes(f), attr)
    end
    has_pooled_tapes(mod) || return true
    T_word = LLVM.IntType(8 * sizeof(UInt))
    T_slot = LLVM.PointerType(T_word)
    enter_ty = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_slot])
    taking = any(extents) ? tape_taking_functions(mod) : nothing
    @dispose builder = LLVM.IRBuilder() begin
        for (f, extent) in zip(marked, extents)
            if !extent
                LLVM.position!(builder, LLVM.before(first_tape_scope_instruction(f)))
                enter, _ = get_function!(mod, TAPE_SCOPE_ENTER, enter_ty)
                LLVM.call!(builder, enter_ty, enter, LLVM.Value[LLVM.PointerNull(T_slot)])
                continue
            end
            sites = taking === nothing ? nothing : scoped_tape_takers(mod, f, taking)
            sites !== nothing && isempty(sites.takers) && isempty(sites.helpers) && continue
            LLVM.position!(builder, LLVM.before(first_tape_scope_instruction(f)))
            frame = LLVM.array_alloca!(builder, T_word, LLVM.ConstantInt(T_word, 2), "enzyme_tape_scope")
            LLVM.alignment!(frame, sizeof(UInt))
            target = LLVM.inbounds_gep!(builder, T_word, frame, LLVM.Value[LLVM.ConstantInt(T_word, 1)])
            if sites === nothing
                enter, _ = get_function!(mod, TAPE_SCOPE_ENTER, enter_ty)
                LLVM.call!(builder, enter_ty, enter, LLVM.Value[frame])
            else
                # Until it has entered, the store before the return changes only the frame.
                LLVM.alignment!(LLVM.store!(builder, LLVM.ConstantInt(T_word, 0), frame), sizeof(UInt))
                marker = LLVM.ptrtoint!(builder, frame, T_word)
                LLVM.alignment!(LLVM.store!(builder, marker, target), sizeof(UInt))
                # A join or a backedge can reach a first borrower after another cache.
                # Re-entering would reset the loans that are still outstanding.
                for helper in sites.helpers
                    LLVM.position!(builder, LLVM.before(helper))
                    address = LLVM.load!(builder, T_word, target)
                    pending = LLVM.icmp!(builder, LLVM.IntPredicate.EQ, address, marker)
                    branch = LLVM.split_block_and_insert_if_then!(pending, helper)
                    LLVM.position!(builder, LLVM.before(branch))
                    enter, _ = get_function!(mod, TAPE_SCOPE_ENTER, enter_ty)
                    LLVM.call!(builder, enter_ty, enter, LLVM.Value[frame])
                end
                for taker in sites.takers
                    alloc = sites.alloc::LLVM.Function
                    callee = LLVM.called_operand(taker)
                    scoped = if callee == alloc
                        tape_scope_alloc_function!(mod, alloc, T_slot)
                    else
                        tape_scope_reserve_function!(mod, builder, callee, alloc, T_slot)
                    end
                    pass_tape_frame!(builder, taker, scoped, frame)
                end
            end
            for bb in LLVM.blocks(f)
                term = LLVM.terminator(bb)
                term isa LLVM.RetInst || continue
                LLVM.position!(builder, LLVM.before(term))
                word = LLVM.load!(builder, T_word, frame)
                LLVM.alignment!(word, sizeof(UInt))
                address = LLVM.load!(builder, T_word, target)
                LLVM.alignment!(address, sizeof(UInt))
                release = LLVM.store!(builder, word, LLVM.inttoptr!(builder, address, T_slot))
                LLVM.ordering!(release, LLVM.API.LLVMAtomicOrderingRelease)
                LLVM.alignment!(release, sizeof(UInt))
            end
        end
    end
    # What only the derivatives called, that now call its copy.
    if haskey(mod.functions, TAPE_SCOPE_RESERVE)
        reserve = mod.functions[TAPE_ARENA_RESERVE]
        isempty(LLVM.uses(reserve)) && LLVM.erase!(reserve)
    end
    return true
end

TapeScopePass() = ModulePass("enzyme_tape_scope", add_tape_scope!)
