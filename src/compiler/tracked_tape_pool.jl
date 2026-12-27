# Reuse of the Reverse caches that hold Julia references (repair `tracked_tape_pool`).
#
# A Reverse cache whose elements hold Julia references is a Julia object (`julia_allocator`): an
# `NTuple` with one slot per iteration, allocated anew on every call. In a loop over buffers that
# the function reuses, these caches are the only allocations of a gradient. libEnzyme releases
# each cache where the reverse sweep has read it for the last time (`julia_deallocator`), which
# emitted nothing for such a cache. There a derivative now gives the cache back, emptied, to a
# bounded process-wide pool, and the next derivative that needs a cache of that type takes it
# instead of allocating one. The pool holds Julia objects, so the GC sees every reference a cache
# holds while a gradient runs; emptying a cache as it returns keeps nothing alive.
#
# A cache may pass between the functions of a derivative: the augmented forward pass of a callee
# returns the caches its reverse pass reads in its tape, and the reverse pass releases them. The
# pool takes such a cache where the augmented pass allocates it, when every caller of the reverse
# pass gives it that tape (`tape_callers`): its callers are in the module, or it is a shared
# derivative (repair `shared_callee_derivatives`), which libEnzyme calls from any derivative as
# from this one. A cache that a loop makes on each iteration and keeps in a cache of its own is
# released where the reverse sweep loads it from there (`tape_sources`).
#
# Only a combined Reverse derivative that runs on the host, and that no outer derivative
# differentiates again, does this (`tracked_tape_pool_allowed`): the tape of a split derivative
# leaves it, and an outer derivative cannot differentiate the pool's calls. A module that gave a
# cache back counts as using the tape arena (`uses_tape_arena`), so a compilation that imports
# it gets a variant compiled without both. A cache of constant size keeps its allocation, which
# Julia's `AllocOpt` can move to the stack: a call that gives it back would make it escape.
#
# A loop whose trip count is known only once it ends, such as a `while` loop, keeps its
# references in a cache that grows: when it is full, the derivative allocates one of twice the
# size, copies the old one into it and releases the old one (libEnzyme's exponential allocator).
# The pool takes each of them (repair `growing_tracked_tapes`), and the first one, which has a
# constant size: it flows into the same phi as the others, so it is on the heap anyway.
#
# The derivative reaches the pool by name, as it does the pool of large caches (`tape_pool`).

# The call `julia_deallocator` emits where libEnzyme releases a cache of Julia references, until
# `use_tracked_tape_pool!` turns it into a call that gives the cache back to the pool, or
# removes it.
const TRACKED_TAPE_FREE = "julia.enzyme.tracked_tape_free"

# The entry points of the pool, by which a derivative takes a cache and gives it back
# (`JIT.__init__`).
const TRACKED_TAPE_TAKE = "enzyme_tracked_tape_take"
const TRACKED_TAPE_GIVE = "enzyme_tracked_tape_give"

# The call that stands for the copy of a cache into the larger one that takes its place, from
# `mark_tape_allocations!` until `lower_tape_copies!`, and the entry point that then does it for a
# cache from the pool. A copy writes references without a write barrier, which is right only into
# a new object, and a pooled cache may be old. It has a name of its own before the optimizations,
# as LLVM may rewrite a `memcpy` of a few bytes to a load and a store of an integer, which hides
# that it writes references.
const TRACKED_TAPE_COPY_MARK = "julia.enzyme.tracked_tape_copy"
const TRACKED_TAPE_COPY = "enzyme_tracked_tape_copy"

# How many caches each workspace keeps at most.
const TRACKED_TAPE_POOL_CACHES = 4096

# A gradient takes and gives back a cache for each reference its loops keep, many of them small,
# so a call must cost little beside the derivative's arithmetic. It finds the type of the cache
# by its address, without a lock (`tracked_tape_kind`), and learns from the cache itself whether
# it is pooled (`TRACKED_TAPE_POOLED`). The caches a gradient gives back stay in the workspace
# that the gradient call borrowed for as long as it runs (`tape_workspace.jl`; repair
# `tape_workspaces`), which no other task touches meanwhile: gradients on several threads do not
# wait for each other, and nothing is locked.

# A type of cache the pool knows.
mutable struct TrackedTapeKind
    # The type, which this keeps alive and so at its address, and its size.
    const tag::Any
    const address::UInt
    const size::Int
    # Its place among the types, at which each workspace keeps the caches of this type.
    const index::Int
end

# The types by their address: an open addressing table whose length is a power of two, at most
# half full, so that a search ends. It is never changed once it is in the pool: a new type makes
# a new table, so that a search needs no lock.
const TrackedTapeTable = Vector{Union{Nothing, TrackedTapeKind}}

mutable struct TrackedTapePool
    @atomic table::TrackedTapeTable
    # The sum of the quotas of the workspaces, which stays within the limit.
    @atomic reserved::Int
    @atomic limit::Int
end

empty_tracked_tape_table() = fill!(TrackedTapeTable(undef, 64), nothing)

const tracked_tape_pool = TrackedTapePool(empty_tracked_tape_table(), 0, 256 << 20)

# An object whose address is the first word of a pooled cache, so that a cache given back twice
# is pooled once. A cache holds a reference or plain data there; this is a reference the GC may
# follow, to an object that is never freed.
mutable struct TrackedTapePooled end
const TRACKED_TAPE_POOLED = TrackedTapePooled()

# Where `cache` lives: the GC does not move it.
@inline tracked_tape_address(@nospecialize(cache))::UInt = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), cache))

# The place in `table` where a search for the type at `address` starts. Types are 16-byte aligned.
@inline tracked_tape_slot(table::TrackedTapeTable, address::UInt)::Int =
    (((address >> 4) * 0x9e3779b97f4a7c15 % UInt) >> (4 * sizeof(UInt))) % Int & (length(table) - 1) + 1

# The type at `address`, or `nothing` if the pool made no cache of it.
@inline function tracked_tape_kind(table::TrackedTapeTable, address::UInt)::Union{Nothing, TrackedTapeKind}
    i = tracked_tape_slot(table, address)
    while true
        kind = @inbounds table[i]
        (kind === nothing || kind.address == address) && return kind
        i = i & (length(table) - 1) + 1
    end
    return
end

function insert_tracked_tape_kind!(table::TrackedTapeTable, kind::TrackedTapeKind)
    i = tracked_tape_slot(table, kind.address)
    while table[i] !== nothing
        i = i & (length(table) - 1) + 1
    end
    table[i] = kind
    return nothing
end

# Add the type `tag`, unless another thread just did.
function add_tracked_tape_kind!(pool::TrackedTapePool, @nospecialize(tag))
    while true
        old = @atomic :acquire pool.table
        tracked_tape_kind(old, tracked_tape_address(tag)) === nothing || return nothing
        index = 1
        for other in old
            other === nothing || (index += 1)
        end
        table = fill!(TrackedTapeTable(undef, 2 * index > length(old) ? 2 * length(old) : length(old)), nothing)
        for other in old
            other === nothing || insert_tracked_tape_kind!(table, other)
        end
        insert_tracked_tape_kind!(table, TrackedTapeKind(tag, tracked_tape_address(tag), sizeof(tag), index))
        (@atomicreplace :acquire_release :acquire pool.table old => table).success && return nothing
    end
    return
end

# A new cache of type `tag`, which the pool does not know yet.
@noinline function first_tracked_tape(pool::TrackedTapePool, @nospecialize(tag))::Any
    if !(tag isa DataType && tag <: Tuple && isconcretetype(tag))
        error("Enzyme: a Reverse cache cannot have the type $tag (repair `tracked_tape_pool`)")
    end
    # A cache of no size is its type's only instance, and needs no pool.
    sizeof(tag) == 0 || add_tracked_tape_kind!(pool, tag)
    return ccall(:jl_new_struct_uninit, Any, (Any,), tag)
end

# Take a cache out of `ws`, which the running task owns, or return `nothing` if it has none of
# this type.
@inline function pop_tracked_tape!(ws::TapeWorkspace, kind::TrackedTapeKind)::Any
    lists = ws.tapes
    list = kind.index <= length(lists) ? (@inbounds lists[kind.index]) : NO_TRACKED_TAPES
    n = list.count
    n == 0 && return nothing
    caches = list.caches
    cache = @inbounds caches[n]
    # If a gradient throws, the pool does not keep what its caches hold.
    @inbounds caches[n] = nothing
    list.count = n - 1
    ws.tape_count -= 1
    ws.tape_bytes -= kind.size
    return cache
end

"""
    tracked_tape_take(tag)

A Reverse cache of type `tag`, an `NTuple` of Julia references: one that the workspace of the
running task keeps, or a new one. Every slot of either holds no reference. It takes no size:
`tag` determines it.
"""
function tracked_tape_take(@nospecialize(tag))::Any
    pool = tracked_tape_pool
    kind = tracked_tape_kind((@atomic :acquire pool.table), tracked_tape_address(tag))
    kind === nothing && return first_tracked_tape(pool, tag)
    ws = tape_workspace()
    if ws !== nothing
        cache = pop_tracked_tape!(ws, kind)
        if cache !== nothing
            GC.@preserve cache unsafe_store!(Ptr{UInt}(tracked_tape_address(cache)), UInt(0))
            return cache
        end
    end
    return ccall(:jl_new_struct_uninit, Any, (Any,), tag)
end

# Put `cache` into `ws`, which the running task owns, or return `false` if it has no room.
@inline function push_tracked_tape!(ws::TapeWorkspace, kind::TrackedTapeKind, @nospecialize(cache))::Bool
    lists = ws.tapes
    list = kind.index <= length(lists) ? (@inbounds lists[kind.index]) : NO_TRACKED_TAPES
    n = list.count + 1
    caches = list.caches
    room = n <= length(caches) && ws.tape_count < TRACKED_TAPE_POOL_CACHES && ws.tape_bytes + kind.size <= ws.tape_quota
    if room
        @inbounds caches[n] = cache
        list.count = n
        ws.tape_count += 1
        ws.tape_bytes += kind.size
    end
    return room
end

# Make room in `ws`, which the running task owns, for one more cache, or return `false` if the
# pool is full. Where this allocates, a finalizer may run a derivative of this task, which uses
# `ws` too: what an allocation is for is looked up again after it.
@noinline function make_tracked_tape_room!(pool::TrackedTapePool, ws::TapeWorkspace, kind::TrackedTapeKind)::Bool
    ws.tape_count >= TRACKED_TAPE_POOL_CACHES && return false
    lacking = ws.tape_bytes + kind.size - ws.tape_quota
    if lacking > 0
        room = reserve_workspace_bytes!(pool, lacking)
        room == 0 && return false
        ws.tape_quota += room
    end
    if kind.index > length(ws.tapes)
        longer = fill(NO_TRACKED_TAPES, max(8, 2 * kind.index))
        lists = ws.tapes
        if kind.index > length(lists)
            for i in eachindex(lists)
                @inbounds longer[i] = lists[i]
            end
            ws.tapes = longer
        end
    end
    list = @inbounds ws.tapes[kind.index]
    if list.count >= length(list.caches)
        larger = TrackedTapeList(Vector{Any}(nothing, max(4, 2 * length(list.caches))), 0)
        lists = ws.tapes
        list = @inbounds lists[kind.index]
        if list.count >= length(list.caches) && length(larger.caches) > length(list.caches)
            for i in 1:list.count
                @inbounds larger.caches[i] = list.caches[i]
            end
            larger.count = list.count
            @inbounds lists[kind.index] = larger
        end
    end
    return true
end

"""
    tracked_tape_give(cache)

Empty `cache`, a Reverse cache the derivative no longer reads, and keep it in the pool if the
pool has room. `nothing` stands for a path on which the derivative made no such cache.
"""
function tracked_tape_give(@nospecialize(cache))::Cvoid
    cache isa Tuple || return nothing
    pool = tracked_tape_pool
    kind = tracked_tape_kind((@atomic :acquire pool.table), tracked_tape_address(typeof(cache)))
    # A cache of no size, or not from `tracked_tape_take`.
    kind === nothing && return nothing
    size = kind.size
    GC.@preserve cache begin
        address = tracked_tape_address(cache)
        mark = tracked_tape_address(TRACKED_TAPE_POOLED)
        unsafe_load(Ptr{UInt}(address)) == mark && return nothing
        if size <= 64
            # A call of `memset` costs more.
            for offset in 0:sizeof(UInt):(size - 1)
                unsafe_store!(Ptr{UInt}(address + offset % UInt), UInt(0))
            end
        else
            ccall(:memset, Ptr{Cvoid}, (UInt, Cint, Csize_t), address, 0, size)
        end
        unsafe_store!(Ptr{UInt}(address), mark)
    end
    ws = tape_workspace()
    # A task that owns no workspace leaves the cache to the GC.
    ws === nothing && return nothing
    while !push_tracked_tape!(ws, kind, cache)
        make_tracked_tape_room!(pool, ws, kind) || return nothing
    end
    return nothing
end

"""
    tracked_tape_copy(cache, from, bytes)

Copy the first `bytes` bytes of `from`, a Reverse cache of Julia references, into `cache`, the
larger one that takes its place. `from` is `nothing` if there was none, and `bytes` then 0.
"""
function tracked_tape_copy(@nospecialize(cache), @nospecialize(from), bytes::Csize_t)::Cvoid
    bytes == 0 && return nothing
    GC.@preserve cache from begin
        address = tracked_tape_address(cache)
        ccall(:memcpy, Ptr{Cvoid}, (UInt, UInt, Csize_t), address, tracked_tape_address(from), bytes)
        # A pooled cache may be old and marked, and what it now holds young: queue it to be
        # marked again (`jl_gc_wb_back`).
        tag = unsafe_load(Ptr{UInt}(address - sizeof(UInt) % UInt))
        tag & 0x03 == 0x03 && ccall(:jl_gc_queue_root, Cvoid, (Any,), cache)
    end
    return nothing
end

# Drop every cache of Julia references of `ws`, which the running task owns, and give up its
# quota.
function release_tracked_tapes!(pool::TrackedTapePool, ws::TapeWorkspace)
    for list in ws.tapes
        # Not `NO_TRACKED_TAPES`, which every workspace shares.
        list.count == 0 && continue
        for i in 1:list.count
            @inbounds list.caches[i] = nothing
        end
        list.count = 0
    end
    ws.tape_count = 0
    ws.tape_bytes = 0
    unused = ws.tape_quota
    ws.tape_quota = 0
    @atomic pool.reserved -= unused
    return nothing
end

# As `trim_workspace_quotas!` of the pool of native memory.
function trim_workspace_quotas!(pool::TrackedTapePool, own::Bool = false)
    ct = current_task()
    for ws in @atomic :acquire tape_workspaces.all
        mine = own && (@atomic :monotonic ws.owner) === ct
        (mine || claim_tape_workspace!(ws, ct)) || continue
        unused = ws.tape_quota - ws.tape_bytes
        ws.tape_quota = ws.tape_bytes
        mine || @atomic :release ws.owner = nothing
        @atomic pool.reserved -= unused
    end
    return nothing
end

"""
    reset_tracked_tape_pool!()

Forget every type the pool knows. Enzyme runs this as it loads, after
[`reset_tape_pool!`](@ref), which forgets the workspaces and so every cache: the pool finds a
type by its address, and a pool that a gradient filled while Enzyme's package image was written
holds the addresses of that process.
"""
function reset_tracked_tape_pool!()
    pool = tracked_tape_pool
    @atomic pool.reserved = 0
    @atomic :release pool.table = empty_tracked_tape_table()
    return nothing
end

"""
    tracked_tape_pool_limit!(bytes)

Set how many bytes of Reverse caches of Julia references the pool keeps after derivatives
return (0 turns it off), drop every pooled cache if it holds more, and return the previous limit.
A workspace that a derivative of another task holds meanwhile drops its caches when a
derivative next takes it.
"""
function tracked_tape_pool_limit!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("the pool limit must not be negative, got $bytes"))
    limit = Int(bytes)
    pool = tracked_tape_pool
    previous = @atomicswap pool.limit = limit
    Threads.atomic_add!(TAPE_POOL_EPOCH, 1)
    tracked_tape_pool_stats().bytes > limit && release_workspaces!(release_tracked_tapes!, pool)
    # Also what the caller's own workspace set aside under the previous limit.
    trim_workspace_quotas!(pool, true)
    return previous
end

"""
    tracked_tape_pool_stats()

The number of caches and bytes the pool of Reverse caches of Julia references holds now, and
its limit. Not exact while derivatives run.
"""
function tracked_tape_pool_stats()
    pool = tracked_tape_pool
    caches = 0
    bytes = 0
    for ws in @atomic :acquire tape_workspaces.all
        caches += ws.tape_count
        bytes += ws.tape_bytes
    end
    return (; caches, bytes, limit = @atomic pool.limit)
end

# Whether the caches of the derivative `enzyme!` compiles into `mod` may come from the pool: a
# combined Reverse derivative that runs on the host and that no outer derivative may
# differentiate again (`enzyme_no_tape_arena`). Only the FFI and non-generated ABIs run
# `post_optimize!`, which removes the calls this adds or gives them their meaning.
function tracked_tape_pool_allowed(@nospecialize(job), mode, mod::LLVM.Module)
    mode == API.DEM_ReverseModeCombined || return false
    haskey(LLVM.flags(mod), "enzyme_no_tape_arena") && return false
    target = job.config.target
    target isa EnzymeTarget && (target = target.target)
    target isa GPUCompiler.NativeCompilerTarget || return false
    ABI = job.config.params.ABI
    return ABI <: FFIABI || ABI <: NonGenABI
end

function mark_tracked_tape_pool!(mod::LLVM.Module, flag::String)
    if !haskey(LLVM.flags(mod), flag)
        LLVM.flags(mod)[flag, LLVM.API.LLVMModuleFlagBehaviorWarning] =
            LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    return nothing
end

"""
    tracked_tape_free!(B, cache)::Union{Nothing, LLVM.CallInst}

Where libEnzyme releases `cache`, a Reverse cache of Julia references, mark that the derivative
no longer reads it (see `use_tracked_tape_pool!`), if its caches may come from the pool.
"""
function tracked_tape_free!(B::LLVM.IRBuilder, @nospecialize(cache::LLVM.Value))
    mod = LLVM.parent(LLVM.parent(B.insert_block))
    haskey(LLVM.flags(mod), "enzyme_tracked_tape_pool") || return nothing
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    fn, fty = get_function!(
        mod, TRACKED_TAPE_FREE, LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]),
        LLVM.Attribute[EnumAttribute(:nounwind)];
        # It empties the cache: no read of it may move past.
        memory_effects = LLVM.MemoryEffects(:none; argmem = :readwrite),
    )
    call = call!(B, fty, fn, LLVM.Value[pointercast!(B, cache, T_prjlvalue)])
    # The module gives caches back (see `uses_tape_arena`).
    mark_tracked_tape_pool!(mod, "enzyme_tracked_tape_frees")
    return call
end

is_tracked_tape_free(call::LLVM.CallInst) =
    (fn = call.called_operand; fn isa LLVM.Function && LLVM.name(fn) == TRACKED_TAPE_FREE)

# The call-site attribute by which `mark_tape_allocations!` keeps libEnzyme's tag of an
# allocation of a Reverse cache of Julia references, its `!enzyme_cache_alloc` metadata, through
# the optimizations. Where LLVM merges two copies of one allocation, it keeps only the metadata
# kinds it knows (`combineMetadataForCSE`): jump threading copies a block that allocates a cache
# for each of its predecessors, and SimplifyCFG hoists the copies back into one, which lost the
# tag, and with it the cache's pooling (snag `nested-plate-rev-0d06e4bd`). LLVM merges calls only
# if their attributes are equal, and keeps them.
#
# libEnzyme tags only the allocation of a cache that it makes at its full size. `julia_allocator`,
# which makes each cache, gives its allocation the attribute itself, so the first allocation of a
# cache that grows and the larger ones have it too. Its value is then the kind of type the
# cache has: `TRACKED_TAPE_TUPLE`, which the pool knows, or `TRACKED_TAPE_SLOT`, the type of the
# one slot of a cache that has no other.
const TRACKED_TAPE_ATTR = "enzymejl_tracked_tape"
const TRACKED_TAPE_TUPLE = "tuple"
const TRACKED_TAPE_SLOT = "slot"

# The value of the attribute `TRACKED_TAPE_ATTR` of `call`, or `nothing` if it has none.
function tape_attribute(call::LLVM.CallInst)::Union{Nothing, String}
    attr = LLVM.API.LLVMGetCallSiteStringAttribute(
        call, FUNCTION_ATTRIBUTE_INDEX, TRACKED_TAPE_ATTR, length(TRACKED_TAPE_ATTR),
    )
    return attr == C_NULL ? nothing : LLVM.StringAttribute(attr).value
end

"""
    mark_tape!(call::LLVM.CallInst, kind::String = "")

Give `call`, which allocates a Reverse cache of Julia references, the attribute
`TRACKED_TAPE_ATTR` with the value `kind`.
"""
function mark_tape!(call::LLVM.CallInst, kind::String = "")
    LLVM.API.LLVMAddCallSiteAttribute(call, FUNCTION_ATTRIBUTE_INDEX, StringAttribute(TRACKED_TAPE_ATTR, kind))
    return nothing
end

# Whether `call` is a `memcpy` of one Julia object into another, the new allocation `to`.
function copies_into_tape(call::LLVM.CallInst, to::LLVM.Value)::Bool
    fn = call.called_operand
    fn isa LLVM.Function && startswith(LLVM.name(fn), "llvm.memcpy.") || return false
    dest, from, _, volatile = call.arguments
    return dest == to && from != to && LLVM.addrspace(LLVM.value_type(from)) == Tracked &&
        volatile isa LLVM.ConstantInt && iszero(convert(Int, volatile))
end

# Replace each `memcpy` into the cache `tape` by a call of `TRACKED_TAPE_COPY_MARK`.
function mark_tape_copies!(mod::LLVM.Module, tape::LLVM.CallInst)
    copies = LLVM.CallInst[]
    todo = LLVM.Value[tape]
    while !isempty(todo)
        to = pop!(todo)
        for u in LLVM.uses(to)
            user = LLVM.user(u)
            if user isa LLVM.BitCastInst
                push!(todo, user)
            elseif user isa LLVM.CallInst && copies_into_tape(user, to)
                push!(copies, user)
            end
        end
    end
    isempty(copies) && return nothing
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    T_size = LLVM.IntType(8 * sizeof(Csize_t))
    fn, fty = get_function!(
        mod, TRACKED_TAPE_COPY_MARK, LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, T_prjlvalue, T_size]),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn)];
        memory_effects = LLVM.MemoryEffects(:none; argmem = :readwrite),
    )
    @dispose B = LLVM.IRBuilder() begin
        for call in copies
            LLVM.position!(B, LLVM.before(call))
            dest, from, bytes, _ = call.arguments
            LLVM.value_type(bytes) == T_size || (bytes = LLVM.zext!(B, bytes, T_size))
            new = call!(B, fty, fn, LLVM.Value[pointercast!(B, dest, T_prjlvalue), pointercast!(B, from, T_prjlvalue), bytes])
            new.debug_location = call.debug_location
            LLVM.erase!(call)
        end
    end
    return nothing
end

is_tape_copy(call::LLVM.CallInst) =
    (fn = call.called_operand; fn isa LLVM.Function && LLVM.name(fn) == TRACKED_TAPE_COPY_MARK)

"""
    mark_tape_allocations!(mod::LLVM.Module)::Bool

Give each allocation that libEnzyme tagged as one of a Reverse cache of Julia references the
call-site attribute `TRACKED_TAPE_ATTR`, in a module whose caches may come from the pool, and
name the copy of each cache into a larger one (`TRACKED_TAPE_COPY_MARK`). Runs on the derivative
as libEnzyme made it, before any optimization merges two copies of a cache.
"""
function mark_tape_allocations!(mod::LLVM.Module)::Bool
    haskey(LLVM.flags(mod), "enzyme_tracked_tape_pool") || return false
    haskey(mod.functions, "julia.gc_alloc_obj") || return false
    alloc = mod.functions["julia.gc_alloc_obj"]
    tapes = LLVM.CallInst[]
    for u in LLVM.uses(alloc)
        call = LLVM.user(u)
        call isa LLVM.CallInst && call.called_operand == alloc && tape_allocation(call) && push!(tapes, call)
    end
    for tape in tapes
        # Unless `julia_allocator` did.
        tape_attribute(tape) === nothing && mark_tape!(tape)
        mark_tape_copies!(mod, tape)
    end
    return !isempty(tapes)
end

# Whether `call` allocates a Reverse cache of Julia references: libEnzyme tagged it, and the tag
# is still there, or `mark_tape_allocations!` kept it, or `julia_allocator` made it.
function tape_allocation(@nospecialize(call::LLVM.Value))
    call isa LLVM.CallInst || return false
    fn = call.called_operand
    fn isa LLVM.Function && LLVM.name(fn) == "julia.gc_alloc_obj" || return false
    return haskey(LLVM.metadata(call), "enzyme_cache_alloc") || tape_attribute(call) !== nothing
end

# Whether `call` allocates a Reverse cache of Julia references whose size is not a constant.
poolable_tape(@nospecialize(call::LLVM.Value)) =
    tape_allocation(call) && !(call.arguments[2] isa LLVM.ConstantInt)

# Whether `call`, a release's cache (`released_tapes`), comes from the pool. The first cache of
# a loop that outgrows it has a constant size, and may have one slot and so the type of that
# slot, which the pool does not know: it ignores such a cache given back.
tape_from_pool(call::LLVM.CallInst) = poolable_tape(call) || tape_attribute(call) == TRACKED_TAPE_TUPLE

# How many caches deep `tape_sources` looks for the cache a loaded value is: a loop nest that
# deep keeps the caches of its innermost loop in caches of caches.
const TRACKED_TAPE_NESTING = 8

# `nothing`, which a path that made no cache passes to the release.
function no_tape(@nospecialize(val::LLVM.Value))
    val isa LLVM.PointerNull && return true
    while val isa LLVM.ConstantExpr && val.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
        val = LLVM.operands(val)[1]
    end
    return val isa LLVM.GlobalVariable && LLVM.name(val) == "ejl_jl_nothing"
end

# The function `call` calls, if the module has its code.
function defined_callee(call::LLVM.CallInst)::Union{Nothing, LLVM.Function}
    fn = call.called_operand
    return fn isa LLVM.Function && !LLVM.isdeclaration(fn) ? fn : nothing
end

"""
    tape_callers(f)::Union{Nothing, Vector{LLVM.CallInst}}

The calls of `f`, a function of the module, if they are all that may call it: a cache that `f`
returns in its tape goes to each of them, and one that `f` takes in its tape argument comes
from each of them. `nothing` if `f` may be called otherwise: its address is taken, or another
module may call it. Another module calls a shared derivative (`is_defined_shared_callee`) as
this one does, though: libEnzyme gives its reverse pass the tape of its augmented forward
pass, made with it in this module.
"""
function tape_callers(f::LLVM.Function)::Union{Nothing, Vector{LLVM.CallInst}}
    linkage = LLVM.linkage(f)
    linkage == LLVM.API.LLVMInternalLinkage || linkage == LLVM.API.LLVMPrivateLinkage ||
        is_defined_shared_callee(f) || return nothing
    calls = LLVM.CallInst[]
    for u in LLVM.uses(f)
        call = LLVM.user(u)
        call isa LLVM.CallInst && call.called_operand == f || return nothing
        for arg in call.arguments
            arg == f && return nothing
        end
        push!(calls, call)
    end
    return calls
end

# Where a function returns a value through memory (`fixup_callconv!`), its caller gives it a stack
# slot (`sret`), and a second one for the Julia references in the value (`enzymejl_returnRoots`).
# The functions below follow a cache through such a slot: a slot of the derivative's own frames
# each access of which is a load or a store at a constant offset, in the function that has the
# slot or in one it gives the slot to.

# The slot or argument that `ptr` points into, and at how many bytes, through casts and address
# computations with constant offsets. `nothing` if it is neither, or not on the stack.
function frame_address(dl::LLVM.DataLayout, @nospecialize(ptr::LLVM.Value))::Union{Nothing, Tuple{LLVM.Value, Int}}
    offset = 0
    while true
        if ptr isa LLVM.BitCastInst
            ptr = LLVM.operands(ptr)[1]
        elseif ptr isa LLVM.GetElementPtrInst
            step = gep_offset(dl, ptr)
            step === nothing && return nothing
            step[2] == 0 || return nothing
            offset += step[1]
            ptr = LLVM.operands(ptr)[1]
        else
            break
        end
    end
    ptr isa LLVM.AllocaInst || ptr isa LLVM.Argument || return nothing
    T = LLVM.value_type(ptr)
    T isa LLVM.PointerType && T.addrspace == 0 || return nothing
    return (ptr, offset)
end

frame_layout(inst::LLVM.Instruction) = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(inst))))

# Whether `load` reads a stack slot of its function at a constant offset.
function reads_frame(load::LLVM.LoadInst)::Bool
    address = frame_address(frame_layout(load), LLVM.operands(load)[1])
    return address !== nothing && address[1] isa LLVM.AllocaInst
end

# Whether `store` writes a stack slot, of its function or given to it, at a constant offset.
writes_frame(store::LLVM.StoreInst)::Bool =
    !store.volatile && frame_address(frame_layout(store), LLVM.operands(store)[2]) !== nothing

# Whether `call` neither reads nor writes a cache in the slot `ptr` points into: it marks the
# slot's lifetime or fills it with zeros.
function ignores_frame(call::LLVM.CallInst, ptr::LLVM.Value)::Bool
    fn = call.called_operand
    fn isa LLVM.Function || return false
    startswith(LLVM.name(fn), "llvm.lifetime.") && return true
    return startswith(LLVM.name(fn), "llvm.memset.") && fills_tape_with_zeros(call, ptr)
end

"""
    frame_accesses(slot; across = true)::Union{Nothing, Vector{Tuple{LLVM.Instruction, Int}}}

Each load and store of the stack slot `slot`, with its offset in bytes, also in the functions of
the module that a call gives the slot, unless `across` is `false`. `nothing` if anything else
may read or write the slot.
"""
function frame_accesses(slot::LLVM.Value; across::Bool = true)::Union{Nothing, Vector{Tuple{LLVM.Instruction, Int}}}
    accesses = Tuple{LLVM.Instruction, Int}[]
    seen = Set{Tuple{LLVM.Value, Int}}()
    todo = Tuple{LLVM.Value, Int}[(slot, 0)]
    while !isempty(todo)
        item = pop!(todo)
        item in seen && continue
        push!(seen, item)
        ptr, offset = item
        for u in LLVM.uses(ptr)
            user = LLVM.user(u)
            if user isa LLVM.BitCastInst
                push!(todo, (user, offset))
            elseif user isa LLVM.GetElementPtrInst && LLVM.operands(user)[1] == ptr
                step = gep_offset(frame_layout(user), user)
                step === nothing && return nothing
                step[2] == 0 || return nothing
                push!(todo, (user, offset + step[1]))
            elseif user isa LLVM.LoadInst && !user.volatile
                push!(accesses, (user, offset))
            elseif user isa LLVM.StoreInst && !user.volatile && LLVM.operands(user)[1] != ptr
                push!(accesses, (user, offset))
            elseif user isa LLVM.CallInst && defined_callee(user) !== nothing
                across || continue
                params = collect(LLVM.parameters(defined_callee(user)))
                given = false
                for (i, arg) in enumerate(collect(user.arguments))
                    arg == ptr || continue
                    i <= length(params) || return nothing
                    push!(todo, (params[i], offset))
                    given = true
                end
                # In an operand bundle.
                given || return nothing
            elseif !(user isa LLVM.CallInst && ignores_frame(user, ptr))
                return nothing
            end
        end
    end
    return accesses
end

# The byte offset and the type of the member at index path `path` of a value of type `T`.
function member_offset(dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType), path::Vector{Cuint})::Tuple{Int, LLVM.LLVMType}
    offset = 0
    for index in path
        if T isa LLVM.StructType
            offset += Int(LLVM.API.LLVMOffsetOfElement(dl, T, index))
            T = collect(LLVM.elements(T))[index + 1]
        else
            T = T.element_type
            offset += Int(index) * Int(LLVM.API.LLVMABISizeOfType(dl, T))
        end
    end
    return (offset, T)
end

# The index path of the Julia reference `offset` bytes into a value of type `T`, or `nothing` if
# there is none.
function reference_path(dl::LLVM.DataLayout, T::LLVM.LLVMType, offset::Int)::Union{Nothing, Vector{Cuint}}
    path = Cuint[]
    while true
        if T isa LLVM.PointerType
            return offset == 0 && T.addrspace == Tracked ? path : nothing
        elseif T isa LLVM.StructType && !isempty(LLVM.elements(T))
            index = Int(LLVM.API.LLVMElementAtOffset(dl, T, offset))
            offset -= Int(LLVM.API.LLVMOffsetOfElement(dl, T, index))
            T = collect(LLVM.elements(T))[index + 1]
        elseif T isa LLVM.ArrayType
            size = Int(LLVM.API.LLVMABISizeOfType(dl, T.element_type))
            size == 0 && return nothing
            index = offset ÷ size
            index < T.length || return nothing
            offset -= index * size
            T = T.element_type
        else
            return nothing
        end
        push!(path, Cuint(index))
    end
    return
end

# The loads (or with `stores`, the stores) among `accesses` that may read (write) the Julia
# reference `at` bytes into their slot, each with the index path of that reference in its value.
# `nothing` if one reads or writes part of it, or something else there.
function reference_accesses(
        accesses::Vector{Tuple{LLVM.Instruction, Int}}, at::Int, stores::Bool,
    )::Union{Nothing, Vector{Tuple{LLVM.Instruction, Vector{Cuint}}}}
    found = Tuple{LLVM.Instruction, Vector{Cuint}}[]
    for (inst, offset) in accesses
        (inst isa LLVM.StoreInst) == stores || continue
        dl = frame_layout(inst)
        T = LLVM.value_type(stores ? LLVM.operands(inst)[1] : inst)
        offset < at + sizeof(Ptr{Cvoid}) && at < offset + Int(LLVM.storage_size(dl, T)) || continue
        at < offset && return nothing
        path = reference_path(dl, T, at - offset)
        path === nothing && return nothing
        push!(found, (inst, path))
    end
    return found
end

# The values, each with the index path of a member, that the member at `path` of `load`, which
# reads a stack slot (`reads_frame`), may be. `nothing` if it may be anything else.
function frame_values(load::LLVM.LoadInst, path::Vector{Cuint}; across::Bool)::Union{Nothing, Vector{Tuple{LLVM.Value, Vector{Cuint}}}}
    dl = frame_layout(load)
    slot, offset = frame_address(dl, LLVM.operands(load)[1])
    accesses = frame_accesses(slot; across)
    accesses === nothing && return nothing
    step, T = member_offset(dl, LLVM.value_type(load), path)
    T isa LLVM.PointerType && T.addrspace == Tracked || return nothing
    stores = reference_accesses(accesses, offset + step, true)
    stores === nothing && return nothing
    values = Tuple{LLVM.Value, Vector{Cuint}}[]
    for (store, member) in stores
        push!(values, (LLVM.operands(store)[1], member))
    end
    return values
end

# The loads, each with the index path of a member, that may read the member at `path` of the value
# that `store` writes to a stack slot (`writes_frame`). `nothing` if anything else may. A slot
# given to the function is one of each caller (`tape_callers`).
function frame_loads(store::LLVM.StoreInst, path::Vector{Cuint}; across::Bool)::Union{Nothing, Vector{Tuple{LLVM.Value, Vector{Cuint}}}}
    dl = frame_layout(store)
    value, ptr = LLVM.operands(store)
    step, _ = member_offset(dl, LLVM.value_type(value), path)
    slot, offset = frame_address(dl, ptr)
    loads = Tuple{LLVM.Value, Vector{Cuint}}[]
    seen = Set{Tuple{LLVM.Value, Int}}()
    todo = Tuple{LLVM.Value, Int}[(slot, offset + step)]
    while !isempty(todo)
        item = pop!(todo)
        item in seen && continue
        push!(seen, item)
        slot, at = item
        if across && slot isa LLVM.Argument
            f = LLVM.parent(slot)
            callers = tape_callers(f)
            callers === nothing && return nothing
            i = findfirst(==(slot), collect(LLVM.parameters(f)))
            for call in callers
                address = frame_address(dl, call.arguments[i])
                address === nothing && return nothing
                push!(todo, (address[1], address[2] + at))
            end
            continue
        end
        accesses = frame_accesses(slot; across)
        accesses === nothing && return nothing
        found = reference_accesses(accesses, at, false)
        found === nothing && return nothing
        append!(loads, found)
    end
    return loads
end

# Whether the index path `path` starts with `prefix`.
starts_with_path(path::Vector{Cuint}, prefix::Vector{Cuint}) =
    length(prefix) <= length(path) && view(path, 1:length(prefix)) == prefix

"""
    tape_sources(val; into = false, depth = 0, across = true, path = [])::Union{Nothing, Vector{LLVM.CallInst}}

The allocations of the Reverse caches of Julia references that `val` may be, or with `into` may
point into: casts, phis, selects and freezes are looked through, with `into` address computations
too. A `freeze` changes only an undefined value, which is no cache. LLVM may freeze a whole tape to
test one member of it, such as a condition that loop unswitching takes out of a loop, and then
reads every cache from the frozen tape.
A value loaded from a slot of such a cache may be any value stored into that cache. That is how
a derivative releases the cache of an inner loop, which it makes on each iteration of the outer
loop and keeps in a cache of the outer loop (`tape_contents`). A member of a tape may be what
the function that made the tape put there: a member of the value of a call is that member of
what the callee returns, and a member of an argument that member of what each caller gives
(`tape_callers`). That is how a callee's reverse pass releases the caches of its augmented
forward pass. A tape too large for registers is returned through memory of the caller, where
a load may read what the callee stored there (`frame_values`). With `path`, the sources of that
member of `val`. Without `across`, a member that comes from another function is taken to be
none. `nothing` if `val` may be anything else, or if that takes loads `TRACKED_TAPE_NESTING`
levels deep (`depth` is the level).
"""
function tape_sources(
        @nospecialize(val::LLVM.Value); into::Bool = false, depth::Int = 0, across::Bool = true,
        path::Vector{Cuint} = Cuint[],
    )::Union{Nothing, Vector{LLVM.CallInst}}
    depth > TRACKED_TAPE_NESTING && return nothing
    tapes = LLVM.CallInst[]
    seen = Set{Tuple{LLVM.Value, Vector{Cuint}}}()
    # Each value with the index path of the member that may be the cache.
    todo = Tuple{LLVM.Value, Vector{Cuint}}[(val, path)]
    while !isempty(todo)
        item = pop!(todo)
        item in seen && continue
        push!(seen, item)
        v, path = item
        if v isa LLVM.PHIInst
            for (incoming, _) in LLVM.incoming(v)
                push!(todo, (incoming, path))
            end
        elseif v isa LLVM.SelectInst
            push!(todo, (LLVM.operands(v)[2], path), (LLVM.operands(v)[3], path))
        elseif v isa LLVM.FreezeInst
            push!(todo, (LLVM.operands(v)[1], path))
        elseif v isa LLVM.ExtractValueInst || v isa LLVM.InsertValueInst || !isempty(path) && v isa LLVM.ConstantAggregate
            member = value_member(v, path)
            # Part of the member is what an `insertvalue` changed.
            member == item && return nothing
            push!(todo, member)
        elseif v isa LLVM.Argument
            across || continue
            f = LLVM.parent(v)
            callers = tape_callers(f)
            callers === nothing && return nothing
            i = findfirst(==(v), collect(LLVM.parameters(f)))
            for call in callers
                push!(todo, (call.arguments[i], path))
            end
        elseif v isa LLVM.CallInst && !tape_allocation(v)
            callee = defined_callee(v)
            callee === nothing && return nothing
            across || continue
            for bb in LLVM.blocks(callee)
                term = LLVM.terminator(bb)
                term isa LLVM.RetInst && push!(todo, (LLVM.operands(term)[1], path))
            end
        elseif v isa LLVM.LoadInst && !v.volatile && reads_frame(v)
            values = frame_values(v, path; across)
            values === nothing && return nothing
            append!(todo, values)
        elseif !isempty(path)
            return nothing
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst || into && v isa LLVM.GetElementPtrInst
            push!(todo, (LLVM.operands(v)[1], path))
        elseif no_tape(v)
            continue
        elseif tape_allocation(v)
            v in tapes || push!(tapes, v)
        elseif v isa LLVM.LoadInst && !v.volatile
            outers = tape_sources(LLVM.operands(v)[1]; into = true, depth = depth + 1, across)
            outers === nothing && return nothing
            for outer in outers
                dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(outer))))
                at = tape_offset(dl, LLVM.operands(v)[1], outer)
                stored = tape_contents(outer, LLVM.value_type(v), depth + 1; across, at = at isa Tuple ? at : nothing)
                stored === nothing && return nothing
                for value in stored
                    push!(todo, (value, Cuint[]))
                end
            end
        else
            return nothing
        end
    end
    return tapes
end

"""
    tape_uses(check, tape; across = true, path = [])::Bool

Whether `check` accepts each use of `tape`, the allocation of a Reverse cache, and of each
value the derivative may reach the cache as (`tape_use`). Those values are followed here:
casts, address computations, phis, selects and freezes of it; an aggregate that holds it, and the
member taken out of one (`extractvalue`); the value of each call of a function that returns it
(`tape_callers`), also through memory of the caller (`frame_loads`), and the argument of a
function of the module that a call gives it, or for a shared derivative its reverse pass
(`shared_tape_reader`). Only the
cache itself, not a pointer into it, may be held in an aggregate, returned or passed (`whole`).
The function that fills a cache (`zero_fill_function!`) is not followed: where a cache grows it
takes a pointer into the new one, the start of the part to fill, and `check` knows the call.
A value loaded from another cache that holds it is not followed: the derivative only reads its
caches. Without `across`, what another function does with the cache is taken to be fine. With
`path`, the cache is that member of `tape`.
"""
function tape_uses(check, @nospecialize(tape::LLVM.Value); across::Bool = true, path::Vector{Cuint} = Cuint[])::Bool
    seen = Set{Tuple{LLVM.Value, Vector{Cuint}, Bool}}()
    # Each value with the index path of its member that is the cache, and whether it is the
    # whole cache.
    todo = Tuple{LLVM.Value, Vector{Cuint}, Bool}[(tape, path, true)]
    while !isempty(todo)
        item = pop!(todo)
        item in seen && continue
        push!(seen, item)
        val, path, whole = item
        for u in LLVM.uses(val)
            user = LLVM.user(u)
            if user isa LLVM.PHIInst || user isa LLVM.FreezeInst ||
                    user isa LLVM.SelectInst && LLVM.operands(user)[1] != val
                push!(todo, (user, path, whole))
            elseif isempty(path) && (user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst)
                push!(todo, (user, path, whole))
            elseif isempty(path) && user isa LLVM.GetElementPtrInst && LLVM.operands(user)[1] == val
                push!(todo, (user, path, false))
            elseif user isa LLVM.InsertValueInst
                aggregate, member = LLVM.operands(user)
                indices = value_indices(user)
                # Unless the cache's place is what changes.
                aggregate == val && !starts_with_path(path, indices) && push!(todo, (user, path, whole))
                if member == val
                    whole || return false
                    push!(todo, (user, vcat(indices, path), whole))
                end
            elseif user isa LLVM.ExtractValueInst
                indices = value_indices(user)
                # Or another member.
                starts_with_path(path, indices) && push!(todo, (user, path[(length(indices) + 1):end], whole))
            elseif user isa LLVM.RetInst
                whole || return false
                across || continue
                f = LLVM.parent(LLVM.parent(user))
                callers = tape_callers(f)
                callers === nothing && return false
                for call in callers
                    push!(todo, (call, path, whole))
                end
                if is_defined_shared_callee(f)
                    # What it returns beside its tape goes to callers in other modules.
                    reader = shared_tape_reader(f)
                    reader !== nothing && starts_with_path(path, reader[1]) || return false
                    push!(todo, (reader[2], path[(length(reader[1]) + 1):end], whole))
                end
            elseif user isa LLVM.CallInst && defined_callee(user) !== nothing && !only_writes_tape(user, val)
                whole || return false
                across || continue
                params = collect(LLVM.parameters(defined_callee(user)))
                passed = false
                for (i, arg) in enumerate(collect(user.arguments))
                    arg == val || continue
                    i <= length(params) || return false
                    push!(todo, (params[i], path, whole))
                    passed = true
                end
                # In an operand bundle.
                passed || return false
            elseif user isa LLVM.StoreInst && LLVM.operands(user)[1] == val && writes_frame(user)
                whole || return false
                loads = frame_loads(user, path; across)
                loads === nothing && return false
                for (load, member) in loads
                    push!(todo, (load, member, whole))
                end
            elseif isempty(path)
                tape_use(check, user, val, whole) || return false
            else
                tape_member_use(check, user, val, path) || return false
            end
        end
    end
    return true
end

# Whether `check` accepts `user`, which stores the aggregate `val` that holds the cache at `path`,
# other than into a stack slot, or gives it to a declaration.
tape_member_use(check, user::LLVM.Value, val::LLVM.Value, path::Vector{Cuint})::Bool = false

# `idx`, an index of an address computation, as `(c, s)`: `c` plus a multiple of `s` (0 for a
# constant), through additions, multiplications and shifts by constants and extensions.
function index_multiple(@nospecialize(idx::LLVM.Value))::Tuple{Int, Int}
    idx isa LLVM.ConstantInt && return (convert(Int, idx), 0)
    if idx isa LLVM.SExtInst || idx isa LLVM.ZExtInst
        return index_multiple(LLVM.operands(idx)[1])
    elseif idx isa LLVM.AddInst
        ca, sa = index_multiple(LLVM.operands(idx)[1])
        cb, sb = index_multiple(LLVM.operands(idx)[2])
        return (ca + cb, gcd(sa, sb))
    elseif (idx isa LLVM.MulInst || idx isa LLVM.ShlInst) && LLVM.operands(idx)[2] isa LLVM.ConstantInt
        k = convert(Int, LLVM.operands(idx)[2])
        idx isa LLVM.ShlInst && (k = 0 <= k < 62 ? 1 << k : 0)
        k == 0 && return (0, 1)
        ca, sa = index_multiple(LLVM.operands(idx)[1])
        return (ca * k, sa * k)
    end
    return (0, 1)
end

# What the address computation `gep` adds to its pointer, as `(c, s)`: `c` bytes plus a
# multiple of `s` (0 for a constant offset). `nothing` for an index into a type it cannot size.
function gep_offset(dl::LLVM.DataLayout, gep::LLVM.GetElementPtrInst)::Union{Nothing, Tuple{Int, Int}}
    T = LLVM.source_element_type(gep)
    indices = collect(LLVM.operands(gep))[2:end]
    c = 0
    s = 0
    for (i, idx) in enumerate(indices)
        if i == 1
            size = Int(LLVM.API.LLVMABISizeOfType(dl, T))
        elseif T isa LLVM.StructType
            idx isa LLVM.ConstantInt || return nothing
            field = convert(Int, idx)
            c += Int(LLVM.API.LLVMOffsetOfElement(dl, T, field))
            T = collect(LLVM.elements(T))[field + 1]
            continue
        elseif T isa LLVM.ArrayType || T isa LLVM.VectorType
            T = T.element_type
            size = Int(LLVM.API.LLVMABISizeOfType(dl, T))
        else
            return nothing
        end
        ci, si = index_multiple(idx)
        c += ci * size
        s = gcd(s, si * size)
    end
    return (c, s)
end

# The offsets `(c, s)` and `(d, t)` from `tape_offset` merged: either of them.
function merge_offsets(a::Tuple{Int, Int}, b::Tuple{Int, Int})::Tuple{Int, Int}
    s = gcd(gcd(a[2], b[2]), abs(a[1] - b[1]))
    return (s == 0 ? a[1] : mod(a[1], s), s)
end

"""
    tape_offset(dl, ptr, tape)

Where `ptr` points into the cache `tape`: `(c, s)` for `c` bytes from its start plus a multiple
of `s` (0 if exact), through casts, address computations, phis and selects. `:none` if `ptr`
cannot point into `tape` (another cache, `nothing`), `nothing` if it is not known.
"""
function tape_offset(dl::LLVM.DataLayout, @nospecialize(ptr::LLVM.Value), tape::LLVM.Value)
    # The values `ptr` is computed from, each with what it is computed from, down to allocations.
    inputs = Dict{LLVM.Value, Vector{LLVM.Value}}()
    steps = Dict{LLVM.Value, Tuple{Int, Int}}()
    offsets = Dict{LLVM.Value, Union{Symbol, Tuple{Int, Int}}}()
    order = LLVM.Value[]
    todo = LLVM.Value[ptr]
    while !isempty(todo)
        v = pop!(todo)
        haskey(inputs, v) && continue
        from = LLVM.Value[]
        offsets[v] = :none
        if v == tape
            offsets[v] = (0, 0)
        elseif tape_allocation(v) || no_tape(v) || v isa LLVM.UndefValue
            # Another cache, or none.
        elseif v isa LLVM.Argument || v isa LLVM.ExtractValueInst || v isa LLVM.CallInst || v isa LLVM.LoadInst
            # `tape` itself, if it is that cache: no pointer into a cache is passed, returned or
            # stored (`tape_uses`).
            offsets[v] = (0, 0)
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst || v isa LLVM.FreezeInst
            push!(from, LLVM.operands(v)[1])
        elseif v isa LLVM.GetElementPtrInst
            step = gep_offset(dl, v)
            step === nothing && return nothing
            steps[v] = step
            push!(from, LLVM.operands(v)[1])
        elseif v isa LLVM.PHIInst
            for (incoming, _) in LLVM.incoming(v)
                push!(from, incoming)
            end
        elseif v isa LLVM.SelectInst
            push!(from, LLVM.operands(v)[2], LLVM.operands(v)[3])
        else
            return nothing
        end
        inputs[v] = from
        push!(order, v)
        append!(todo, from)
    end
    # The phis of a loop may take each other, as those of a cache that grows do. Starting from
    # no offset, each round only merges more offsets in, so this ends.
    changed = true
    while changed
        changed = false
        for v in Iterators.reverse(order)
            isempty(inputs[v]) && continue
            merged = :none
            for input in inputs[v]
                offset = offsets[input]
                offset === :none && continue
                merged = merged === :none ? offset : merge_offsets(merged, offset)
            end
            if merged isa Tuple && haskey(steps, v)
                c, s = steps[v]
                s = gcd(merged[2], s)
                merged = (s == 0 ? merged[1] + c : mod(merged[1] + c, s), s)
            end
            merged == offsets[v] && continue
            offsets[v] = merged
            changed = true
        end
    end
    return offsets[ptr]
end

# Whether `n` bytes at `a` and `m` bytes at `b`, offsets `(c, s)` into one cache
# (`tape_offset`), may overlap.
function may_overlap(a::Tuple{Int, Int}, n::Int, b::Tuple{Int, Int}, m::Int)::Bool
    g = gcd(a[2], b[2])
    g == 0 && return -m < b[1] - a[1] < n
    r = mod(b[1] - a[1], g)
    return r < n || g - r < m
end

# The values stored into the cache `tape` where a load of type `T` from it may read them, as
# `tape_use` finds them. `at` is where the load reads (`tape_offset`), if known: a store
# elsewhere writes another member of a slot. `depth` is how many caches deep the load is
# (`tape_sources`).
struct LoadableStores
    T::LLVM.LLVMType
    depth::Int
    across::Bool
    tape::LLVM.Value
    at::Union{Nothing, Tuple{Int, Int}}
    dl::Union{Nothing, LLVM.DataLayout}
    stored::Vector{LLVM.Value}
    # The smaller caches whose contents are copied into this one.
    copied::Vector{LLVM.Value}
end

function tape_use(check::LoadableStores, @nospecialize(user::LLVM.Value), @nospecialize(val::LLVM.Value), whole::Bool)::Bool
    (user isa LLVM.LoadInst || user isa LLVM.ICmpInst) && return true
    if user isa LLVM.StoreInst
        value, ptr = LLVM.operands(user)
        # The cache itself, kept in another cache.
        value == val && return whole && tape_sources(ptr; into = true, check.depth, check.across) !== nothing
        user.volatile && return false
        # No cache, as `zero_allocation` fills a slot once inlined.
        no_tape(value) && return true
        T = LLVM.value_type(value)
        if check.at !== nothing
            offset = tape_offset(check.dl, ptr, check.tape)
            offset === :none && return true
            offset isa Tuple && !may_overlap(
                check.at, Int(LLVM.storage_size(check.dl, check.T)), offset, Int(LLVM.storage_size(check.dl, T)),
            ) && return true
        end
        # A load of a Julia reference reads a slot that holds one, which the GC scans: no slot
        # where the derivative stores anything else.
        T == check.T || return any_jltypes(check.T) && !any_jltypes(T)
        push!(check.stored, value)
        return true
    elseif user isa LLVM.CallInst
        fn = user.called_operand
        fn isa LLVM.Function || return false
        is_tracked_tape_free(user) && return true
        if is_tape_copy(user)
            # Into a larger cache, or of a smaller one.
            user.arguments[1] == val || return true
            push!(check.copied, user.arguments[2])
            return whole
        end
        # A barrier writes nothing, whichever reference it names.
        is_object_write_barrier(LLVM.name(fn)) && return true
        return fills_tape_with_zeros(user, val)
    end
    return false
end

"""
    tape_contents(tape, T, depth = 0; across = true, at = nothing)::Union{Nothing, Vector{LLVM.Value}}

The values that the derivative stores into `tape`, the allocation of a Reverse cache of Julia
references, where a load of type `T` from it may read them (`tape_uses`); at `at`, if that is
known (`tape_offset`), as a slot holds members of a tape, of their own types. `nothing` if
anything else may write it there: a store of another type, or a call other than a write
barrier, a release, a copy of a smaller cache, whose contents then count too, or a fill with
zeros (which leaves no cache in a slot). A pointer into `tape` stored anywhere may be written
through, so it is `nothing` too; `tape` itself stored into another cache is not.
"""
function tape_contents(
        tape::LLVM.CallInst, @nospecialize(T::LLVM.LLVMType), depth::Int = 0;
        across::Bool = true, at::Union{Nothing, Tuple{Int, Int}} = nothing,
    )::Union{Nothing, Vector{LLVM.Value}}
    dl = at === nothing ? nothing : LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(tape))))
    stored = LLVM.Value[]
    seen = Set{LLVM.CallInst}()
    todo = LLVM.CallInst[tape]
    while !isempty(todo)
        source = pop!(todo)
        source in seen && continue
        push!(seen, source)
        check = LoadableStores(T, depth, across, source, at, dl, stored, LLVM.Value[])
        tape_uses(check, source; across) || return nothing
        for from in check.copied
            smaller = tape_sources(from; depth, across)
            smaller === nothing && return nothing
            append!(todo, smaller)
        end
    end
    return stored
end

# Whether `call`, which takes `val`, a pointer into a cache, only fills it with zeros: `memset`
# to zero or `zero_allocation`.
function fills_tape_with_zeros(call::LLVM.CallInst, val::LLVM.Value)
    only_writes_tape(call, val) || return false
    fn = call.called_operand
    is_object_write_barrier(LLVM.name(fn)) && return false
    startswith(LLVM.name(fn), "llvm.memset.") || return true
    byte = call.arguments[2]
    return byte isa LLVM.ConstantInt && iszero(convert(Int, byte))
end

# The caches `val`, the operand of a release, may be (`tape_sources`), if the pool may take
# each of them; `nothing` if it may be anything else. A cache of constant size that
# `julia_allocator` made may be among them, but not alone: the first cache of a loop that may
# outgrow it.
function released_tapes(
        @nospecialize(val::LLVM.Value); across::Bool = true, path::Vector{Cuint} = Cuint[],
    )::Union{Nothing, Vector{LLVM.CallInst}}
    tapes = tape_sources(val; across, path)
    tapes === nothing && return nothing
    isempty(tapes) && return tapes
    any(poolable_tape, tapes) || return nothing
    for tape in tapes
        poolable_tape(tape) || something(tape_attribute(tape), "") != "" || return nothing
    end
    return tapes
end

# Whether `val`, the operand of a release, may be NULL: anything but an allocation or
# `nothing`, such as a cache loaded from a slot the forward sweep did not fill.
function maybe_null_tape(@nospecialize(val::LLVM.Value))
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[val]
    while !isempty(todo)
        v = pop!(todo)
        v in seen && continue
        push!(seen, v)
        if v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst || v isa LLVM.FreezeInst
            push!(todo, LLVM.operands(v)[1])
        elseif v isa LLVM.PHIInst
            for (incoming, _) in LLVM.incoming(v)
                push!(todo, incoming)
            end
        elseif v isa LLVM.SelectInst
            push!(todo, LLVM.operands(v)[2], LLVM.operands(v)[3])
        elseif !tape_allocation(v) && !(no_tape(v) && !(v isa LLVM.PointerNull))
            return true
        end
    end
    return false
end

"""
    keep_unpooled_tapes!(f::LLVM.Function)::Bool

Remove each release of a cache in `f` that may be one the pool does not take, of constant size
or of unknown origin, before Julia's `AllocOpt` decides whether a cache escapes. A cache that
`f` takes from another function's tape escapes anyway, and stays for `use_tracked_tape_pool!`.
"""
function keep_unpooled_tapes!(f::LLVM.Function)::Bool
    releases = LLVM.CallInst[]
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst && is_tracked_tape_free(inst) && push!(releases, inst)
    end
    changed = false
    for call in releases
        # A cache from another function is left to `use_tracked_tape_pool!`, which sees the
        # whole module.
        released_tapes(call.arguments[1]; across = false) === nothing || continue
        operand = call.arguments[1]
        LLVM.erase!(call)
        erase_unused_tape_lookup!(operand)
        changed = true
    end
    return changed
end

# Erase `val`, which looked up a cache for a release that is gone, if nothing else uses it, and
# then what it looked the cache up from: so that an outer cache it was loaded from counts as
# unread (`remove_unread_tracked_tapes!`).
#
# One value can be queued twice: a phi that takes it on two edges, or a cast of it queued beside
# it, which queues it again when it goes. A value already erased is skipped before anything reads
# it: its memory is freed, and reading its uses or operands is what crashed a Julia 1.13.1
# compile in `LLVMGetOperand` (snag `rkppl-suite-juli-b723d9d5`).
function erase_unused_tape_lookup!(@nospecialize(val::LLVM.Value))
    todo = LLVM.Value[val]
    erased = Set{LLVM.Value}()
    while !isempty(todo)
        v = pop!(todo)
        v in erased && continue
        v isa LLVM.Instruction && isempty(v.uses) || continue
        if v isa LLVM.LoadInst
            v.volatile && continue
        elseif !(
                v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst || v isa LLVM.FreezeInst ||
                    v isa LLVM.GetElementPtrInst || v isa LLVM.PHIInst || v isa LLVM.SelectInst
            )
            continue
        end
        operands = collect(LLVM.operands(v))
        push!(erased, v)
        LLVM.erase!(v)
        for op in operands
            op isa LLVM.Instruction && !(op in erased) && push!(todo, op)
        end
    end
    return nothing
end

KeepUnpooledTapesPass() = FunctionPass("keep_unpooled_tapes", keep_unpooled_tapes!)

# The most references one stored aggregate may hold for `stored_with_barrier` to check them. The
# tape of a call holds each reference its reverse pass needs, which may be hundreds; an array in
# an aggregate may have any length.
const TRACKED_TAPE_STORE_REFERENCES = 1024

# Push onto `paths` the index path of each Julia reference in a value of type `T`, below
# `path`: an empty path for a reference itself. `false` if there are too many to check.
function tracked_paths!(paths::Vector{Vector{Cuint}}, T::LLVM.LLVMType, path::Vector{Cuint})::Bool
    any_jltypes(T) || return true
    if T isa LLVM.PointerType
        push!(paths, copy(path))
        return length(paths) <= TRACKED_TAPE_STORE_REFERENCES
    elseif T isa LLVM.StructType
        elements = collect(T.elements)
    elseif T isa LLVM.ArrayType && T.length <= TRACKED_TAPE_STORE_REFERENCES
        elements = fill(T.element_type, T.length)
    else
        return false
    end
    for (i, E) in enumerate(elements)
        push!(path, Cuint(i - 1))
        ok = tracked_paths!(paths, E, path)
        pop!(path)
        ok || return false
    end
    return true
end

value_indices(val::Union{LLVM.ExtractValueInst, LLVM.InsertValueInst}) =
    copy(unsafe_wrap(Array, LLVM.API.LLVMGetIndices(val), Int(LLVM.API.LLVMGetNumIndices(val))))

"""
    value_member(val, path)::Tuple{LLVM.Value, Vector{Cuint}}

The member at index path `path` of `val`, as the value it is taken from and the index path
there: through each `insertvalue` that built `val`, each `extractvalue` that took it from a
larger aggregate, each `freeze` and each constant aggregate. A member with no value of its own
(part of what an `insertvalue` changed) stays a member of that `insertvalue`.
"""
function value_member(@nospecialize(val::LLVM.Value), path::Vector{Cuint})
    path = copy(path)
    while true
        if val isa LLVM.ExtractValueInst
            path = vcat(value_indices(val), path)
            val = LLVM.operands(val)[1]
        elseif val isa LLVM.FreezeInst
            val = LLVM.operands(val)[1]
        elseif val isa LLVM.InsertValueInst && !isempty(path)
            indices = value_indices(val)
            common = min(length(indices), length(path))
            if indices[1:common] != path[1:common]
                val = LLVM.operands(val)[1]
            elseif length(indices) <= length(path)
                val = LLVM.operands(val)[2]
                path = path[(length(indices) + 1):end]
            else
                return (val, path)
            end
        elseif val isa LLVM.ConstantAggregate && !isempty(path)
            val = LLVM.operands(val)[popfirst!(path) + 1]
        else
            return (val, path)
        end
    end
    return
end

# At a loop exit LLVM can forward an aggregate and the guarded references the barrier names
# through separate phis. Look through one such phi only when every edge carries the same value.
function forwarded_tape_value(@nospecialize(val::LLVM.Value))::LLVM.Value
    val isa LLVM.PHIInst || return val
    values = LLVM.operands(val)
    isempty(values) && return val
    first = values[1]
    for value in values
        value == first || return val
    end
    return first
end

# The member `value_member` gives, of a whole reference through its casts: a barrier names the
# reference cast to the type of an object, a store writes it as the type of its slot.
function reference_member(@nospecialize(val::LLVM.Value), path::Vector{Cuint})
    while true
        val, path = value_member(val, path)
        isempty(path) && (val isa LLVM.BitCastInst || val isa LLVM.AddrSpaceCastInst) || return (val, path)
        val = LLVM.operands(val)[1]
    end
    return
end

# Whether the member `(val, path)` of `value_member` is a constant reference or none at all: a
# constant object is rooted for good, so storing it needs no write barrier.
constant_member(@nospecialize(val::LLVM.Value), path::Vector{Cuint}) =
    val isa LLVM.Constant && (isempty(path) || val isa LLVM.ConstantAggregateZero || val isa LLVM.UndefValue || val isa LLVM.PoisonValue)

# The value `val` is, with casts and address computations taken off.
function tape_base(@nospecialize(val::LLVM.Value))
    while val isa LLVM.BitCastInst || val isa LLVM.AddrSpaceCastInst || val isa LLVM.GetElementPtrInst
        val = LLVM.operands(val)[1]
    end
    return val
end

"""
    same_object(a, b, assumed = Set(); child = false)::Bool

Whether `a` and `b` are pointers to the same object wherever both are defined: the same value
through casts, or phis of one block that take the same object from each predecessor, or selects
on one condition between the same objects. A loop's phis may take each other back: a pair met
again is assumed (`assumed`), as on the first iteration it holds.

With `child`, `a` is a barrier child and `b` the stored reference. Only the child may
substitute a constant for NULL. LLVM can move that guard to the incoming edges of a phi,
so check it at each step, matching the two phis by predecessor.
"""
function same_object(
        @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value),
        assumed::Set{Tuple{LLVM.Value, LLVM.Value}} = Set{Tuple{LLVM.Value, LLVM.Value}}();
        child::Bool = false,
    )::Bool
    a = pointer_cast_source(a)
    b = pointer_cast_source(b)
    a == b && return true
    if child
        a = pointer_cast_source(barrier_child(a))
        a == b && return true
    end
    (a, b) in assumed && return true
    if a isa LLVM.PHIInst && b isa LLVM.PHIInst && LLVM.parent(a) == LLVM.parent(b)
        push!(assumed, (a, b))
        from = Dict{LLVM.BasicBlock, LLVM.Value}()
        for (incoming, block) in LLVM.incoming(b)
            from[block] = incoming
        end
        for (incoming, block) in LLVM.incoming(a)
            other = get(from, block, nothing)
            other === nothing && return false
            same_object(incoming, other, assumed; child) || return false
        end
        return true
    elseif a isa LLVM.SelectInst && b isa LLVM.SelectInst && LLVM.operands(a)[1] == LLVM.operands(b)[1]
        push!(assumed, (a, b))
        return same_object(LLVM.operands(a)[2], LLVM.operands(b)[2], assumed; child) &&
            same_object(LLVM.operands(a)[3], LLVM.operands(b)[3], assumed; child)
    end
    return false
end

"""
    stored_with_barrier(store)::Bool

Whether each Julia reference that `store` writes into a cache is a constant, or is named by a
write barrier with that cache as its parent after `store` in its block: the stored reference
itself, or each member of a stored aggregate that is one (Enzyme stores the tape of a call
whole, or member by member, and gives the barrier each of its references). The parent is the
object `store` writes into (`same_object`): where a cache is allocated on two paths, a phi of
the cache may feed the store and another phi the barrier.
"""
function stored_with_barrier(store::LLVM.StoreInst)
    val, ptr = LLVM.operands(store)
    tape = tape_base(ptr)
    paths = Vector{Cuint}[]
    tracked_paths!(paths, LLVM.value_type(val), Cuint[]) || return false
    # The references no barrier has named yet. A barrier names each of them as it was stored,
    # which is looked up, or through other phis, which takes a comparison with each child.
    members = Set{Tuple{LLVM.Value, Vector{Cuint}}}()
    for path in paths
        member = reference_member(val, path)
        constant_member(member...) || push!(members, member)
    end
    children = LLVM.Value[]
    forwarded = Set{Tuple{LLVM.BasicBlock, LLVM.Value, Vector{Cuint}}}()
    after = false
    for I in LLVM.instructions(LLVM.parent(store))
        isempty(members) && return true
        if !after
            after = I == store
            continue
        end
        I isa LLVM.CallInst || continue
        fn = I.called_operand
        fn isa LLVM.Function && is_object_write_barrier(LLVM.name(fn)) || continue
        args = collect(I.arguments)
        (isempty(args) || !same_object(tape_base(args[1]), tape)) && continue
        for i in 2:length(args)
            child, path = reference_member(barrier_child(args[i]), Cuint[])
            delete!(members, (child, path))
            isempty(path) && push!(children, child)
            # Index the members before the exit phis too. A wide record can have hundreds
            # of children, so look up each member once just as for an ordinary store.
            if child isa LLVM.PHIInst && isempty(path)
                incoming = forwarded_tape_value(child)
                incoming == child && continue
                member = reference_member(barrier_child(incoming), Cuint[])
                push!(forwarded, (LLVM.parent(child), member...))
            end
        end
    end
    for (stored, path) in members
        if isempty(path)
            is_any_object(children, stored) || return false
        else
            stored isa LLVM.PHIInst || return false
            member = reference_member(forwarded_tape_value(stored), path)
            (LLVM.parent(stored), member...) in forwarded || return false
        end
    end
    return true
end

# Whether one of `children`, what write barriers name, is the stored reference `stored`.
function is_any_object(children::Vector{LLVM.Value}, stored::LLVM.Value)::Bool
    for child in children
        same_object(child, stored; child = true) && return true
    end
    return false
end

# What the pool needs of each use of a cache (`tape_uses`): that the derivative only reads,
# writes and releases it, and stores each reference into it with a write barrier, as a pooled
# cache may be old. It may also keep the cache itself in another cache, as a loop keeps the
# cache of an inner loop.
struct PooledUses
    # Stores of freshly allocated inner caches that need a barrier if we reuse the outer one.
    barriers::Union{Nothing, Vector{LLVM.StoreInst}}
end

function tape_use(check::PooledUses, @nospecialize(user::LLVM.Value), @nospecialize(val::LLVM.Value), whole::Bool)::Bool
    (user isa LLVM.LoadInst || user isa LLVM.ICmpInst) && return true
    if user isa LLVM.StoreInst
        stored, ptr = LLVM.operands(user)
        stored == val && return whole && tape_sources(ptr; into = true) !== nothing
        (!any_jltypes(LLVM.value_type(stored)) || stored_with_barrier(user)) && return true
        # A nested loop can initialize a slot with an allocation before the store of its
        # final cache. The latter has a barrier, but the initializer may have none. We can
        # supply it when the child is the allocation itself (never NULL) and the parent
        # is a whole cache, even where a loop carries the previous cache or a larger one.
        check.barriers === nothing && return false
        tape_allocation(stored) || return false
        parent = tape_base(ptr)
        LLVM.value_type(parent) == LLVM.value_type(stored) || return false
        parents = tape_sources(parent)
        (parents === nothing || isempty(parents) || stored in parents) && return false
        push!(check.barriers, user)
        return true
    elseif user isa LLVM.CallInst
        is_tracked_tape_free(user) && return true
        # `tracked_tape_copy` makes the write barrier the cache it writes may need.
        is_tape_copy(user) && return whole || user.arguments[1] != val
        # A write barrier that names the cache as the reference stored into another one.
        fn = user.called_operand
        fn isa LLVM.Function && is_object_write_barrier(LLVM.name(fn)) &&
            LLVM.operands(user)[1] != val && return true
        # A write barrier with the cache as its parent, `memset` or `zero_allocation`.
        return only_writes_tape(user, val)
    end
    return false
end

# Whether the pool may take the cache `tape` allocates, and have it back where the derivative
# releases it (`tape_uses`). With `barriers`, collect the stores needing a barrier if it does.
pooled_tape_uses(tape::LLVM.Value, barriers = nothing) = tape_uses(PooledUses(barriers), tape)

# Whether the pool is used where the code runs: on the host.
tracked_tape_pool_enabled(mod::LLVM.Module) =
    haskey(LLVM.flags(mod), "enzyme_tracked_tape_pool") &&
    !occursin(r"nvptx|amdgcn|spir|air|wasm", LLVM.triple(mod))

# Whether `f` releases a member of its argument `arg` (`free` is `TRACKED_TAPE_FREE`): the
# reverse pass that the tape `arg` is for, where libEnzyme releases the caches it holds.
function releases_member_of(f::LLVM.Function, arg::LLVM.Argument, free::LLVM.Function)::Bool
    for u in LLVM.uses(free)
        call = LLVM.user(u)
        call isa LLVM.CallInst && LLVM.parent(LLVM.parent(call)) == f || continue
        base, _ = value_member(pointer_cast_source(call.arguments[1]), Cuint[])
        base == arg && return true
    end
    return false
end

"""
    release_unread_tape_members!(mod)

Release, where it begins, each cache that a reverse pass in `mod` takes in its tape and never
reads (`mod` has releases, `TRACKED_TAPE_FREE`). libEnzyme releases a cache where the reverse
pass reads it for the last time, and the reverse pass of a callee need not read every cache its
augmented forward pass returns: one it does not read it never releases, and the augmented
forward pass allocates it anew on every call. A reverse pass is a function that releases
another member of the same argument. Such a release is decided as any other
(`use_tracked_tape_pool!`): it stays only if the member may only be caches that the pool may
take, through the callers of the function (`tape_callers`). Nothing reads the cache once the
augmented forward pass returned it: its callers only pass it on to the reverse pass.
"""
function release_unread_tape_members!(mod::LLVM.Module)
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    free = mod.functions[TRACKED_TAPE_FREE]
    @dispose builder = LLVM.IRBuilder() begin
        for f in LLVM.functions(mod)
            LLVM.isdeclaration(f) && continue
            for arg in LLVM.parameters(f)
                T = LLVM.value_type(arg)
                T isa LLVM.StructType || continue
                paths = Vector{Cuint}[]
                tracked_paths!(paths, T, Cuint[]) || continue
                # The members the function reads, also from a frozen copy: all that it does with
                # its tape.
                read = Vector{Cuint}[]
                todo = LLVM.Value[arg]
                while !isempty(todo)
                    for u in LLVM.uses(pop!(todo))
                        user = LLVM.user(u)
                        if user isa LLVM.ExtractValueInst
                            push!(read, value_indices(user))
                        elseif user isa LLVM.FreezeInst
                            push!(todo, user)
                        else
                            empty!(paths)
                        end
                    end
                end
                isempty(paths) || releases_member_of(f, arg, free) || continue
                for path in paths
                    unread = true
                    for indices in read
                        starts_with_path(path, indices) && (unread = false)
                    end
                    unread || continue
                    tapes = released_tapes(arg; path)
                    (tapes === nothing || isempty(tapes)) && continue
                    LLVM.position!(builder, LLVM.before(LLVM.terminator(first(LLVM.blocks(f)))))
                    member = arg
                    for index in path
                        member = LLVM.extract_value!(builder, member, index)
                    end
                    LLVM.call!(
                        builder, LLVM.function_type(free), free,
                        LLVM.Value[pointercast!(builder, member, T_prjlvalue)],
                    )
                end
            end
        end
    end
    return nothing
end

# The function whose call made `cache`, or "" if that is not known.
function tape_maker(@nospecialize(cache::LLVM.Value))::String
    while cache isa LLVM.BitCastInst
        cache = cache.operands[1]
    end
    cache isa LLVM.CallInst || return ""
    fn = cache.called_operand
    return fn isa LLVM.Function ? LLVM.name(fn) : ""
end

"""
    lower_tape_copies!(mod)::Bool

Give each copy of a Reverse cache of Julia references into a larger one
(`TRACKED_TAPE_COPY_MARK`) its meaning: a call of `enzyme_tracked_tape_copy` if the larger one is
from the pool, and the `memcpy` it was if the derivative allocates it.

libEnzyme initializes only the slots of a larger cache that the copy does not write. The pool's
caches have no slot that was never written, but a new object holds there what the allocator left,
so no collection may see it before the copy (repair `grown_tape_slots`). The entry point is
compiled Julia code and starts with a GC safepoint. A `memcpy` has none, and a new object needs no
write barrier. Where an optimization merged two copies, the larger cache may be either, so that
part of it is cleared before the call.
"""
function lower_tape_copies!(mod::LLVM.Module)::Bool
    haskey(mod.functions, TRACKED_TAPE_COPY_MARK) || return false
    mark = mod.functions[TRACKED_TAPE_COPY_MARK]
    copies = LLVM.CallInst[]
    for u in mark.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand == mark && push!(copies, call)
    end
    if !isempty(copies)
        enabled = tracked_tape_pool_enabled(mod)
        T_pint8 = LLVM.PointerType(LLVM.Int8Type(), Tracked)
        @dispose builder = LLVM.IRBuilder() begin
            for call in copies
                LLVM.position!(builder, LLVM.before(call))
                cache, from, bytes = call.arguments
                maker = tape_maker(cache)
                if enabled && maker != "julia.gc_alloc_obj"
                    if maker != TRACKED_TAPE_TAKE
                        cleared = LLVM.memset!(
                            builder, pointercast!(builder, cache, T_pint8), LLVM.ConstantInt(LLVM.Int8Type(), 0), bytes, 0,
                        )
                        cleared.debug_location = call.debug_location
                    end
                    maybe_null_tape(from) && (from = nothing_for_null!(builder, from))
                    copy, copy_ty = get_function!(mod, TRACKED_TAPE_COPY, LLVM.function_type(mark))
                    new = LLVM.call!(builder, copy_ty, copy, LLVM.Value[cache, from, bytes])
                else
                    new = LLVM.memcpy!(
                        builder, pointercast!(builder, cache, T_pint8), 0, pointercast!(builder, from, T_pint8), 0, bytes,
                    )
                end
                new.debug_location = call.debug_location
                LLVM.erase!(call)
            end
        end
    end
    isempty(mark.uses) && LLVM.erase!(mark)
    return !isempty(copies)
end

# `cache`, or `nothing` where it is NULL: what the pool takes for a slot that holds no cache.
function nothing_for_null!(B::LLVM.IRBuilder, @nospecialize(cache::LLVM.Value))::LLVM.Value
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    cache = pointercast!(B, cache, T_prjlvalue)
    isnull = LLVM.icmp!(B, LLVM.IntPredicate.EQ, cache, LLVM.PointerNull(T_prjlvalue))
    return LLVM.select!(B, isnull, unsafe_nothing_to_llvm(LLVM.parent(LLVM.parent(B.insert_block))), cache)
end

"""
    use_tracked_tape_pool!(mod)::Bool

Take the Reverse caches of Julia references of the derivative in `mod` from the pool (repair
`tracked_tape_pool`): each cache that a release names, of a size that is not a constant or the
first one of a loop that may outgrow it, comes from `enzyme_tracked_tape_take`, and each such
release calls `enzyme_tracked_tape_give`. A release that may name another cache is removed, and
so is every release where the pool is not used. Runs after the optimizations and before GC
lowering: the calls it adds are safepoints.
"""
function use_tracked_tape_pool!(mod::LLVM.Module)::Bool
    # The copies of caches tell what a cache holds, so they are lowered last.
    changed = use_tracked_tapes!(mod)
    return lower_tape_copies!(mod) || changed
end

function use_tracked_tapes!(mod::LLVM.Module)::Bool
    haskey(mod.functions, TRACKED_TAPE_FREE) || return false
    tracked_tape_pool_enabled(mod) && release_unread_tape_members!(mod)
    freeF = mod.functions[TRACKED_TAPE_FREE]
    releases = LLVM.CallInst[]
    for u in freeF.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand == freeF && push!(releases, call)
    end
    enabled = tracked_tape_pool_enabled(mod)
    # For each cache, the stores needing a barrier, or nothing if it cannot be pooled.
    pooled = Dict{LLVM.CallInst, Union{Nothing, Vector{LLVM.StoreInst}}}()
    barriers = Set{LLVM.StoreInst}()
    # Each release that gives its cache back, the caches it may give, and whether it may give
    # NULL, before any of them is taken from the pool.
    lowered = Tuple{LLVM.CallInst, Vector{LLVM.CallInst}, Bool}[]
    for call in releases
        tapes = enabled ? released_tapes(call.arguments[1]) : nothing
        keep = tapes !== nothing && !isempty(tapes)
        if keep
            for tape in tapes
                if !haskey(pooled, tape)
                    stores = LLVM.StoreInst[]
                    pooled[tape] = pooled_tape_uses(tape, stores) ? stores : nothing
                end
                keep &= pooled[tape] !== nothing
            end
        end
        if keep
            for tape in tapes
                tape_from_pool(tape) && union!(barriers, pooled[tape])
            end
            push!(lowered, (call, tapes, maybe_null_tape(call.arguments[1])))
        else
            LLVM.erase!(call)
        end
    end
    if !isempty(lowered)
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        take, take_ty = get_function!(
            mod, TRACKED_TAPE_TAKE, LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]),
        )
        give, give_ty = get_function!(
            mod, TRACKED_TAPE_GIVE, LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]),
        )
        taken = Set{LLVM.CallInst}()
        @dispose builder = LLVM.IRBuilder() begin
            # One store may reach several caches and releases. Emit its barrier once, while
            # both allocations are still in the module, so replacement updates it too.
            for store in barriers
                child, ptr = LLVM.operands(store)
                LLVM.position!(builder, LLVM.after(store))
                barrier = emit_writebarrier!(builder, LLVM.Value[tape_base(ptr), child])
                barrier.debug_location = store.debug_location
            end
            for (call, tapes, maybe_null) in lowered
                for tape in tapes
                    # A cache that several releases give back, such as the first cache of a loop
                    # that grows it, is taken at the first of them and erased below: ask
                    # `taken` before looking at the cache, which is freed memory once taken.
                    !(tape in taken) && tape_from_pool(tape) || continue
                    push!(taken, tape)
                    LLVM.position!(builder, LLVM.before(tape))
                    new = LLVM.call!(builder, take_ty, take, LLVM.Value[tape.arguments[3]])
                    for attr in collect(tape.return_attributes)
                        push!(new.return_attributes, attr)
                    end
                    new.debug_location = tape.debug_location
                    LLVM.replace_uses!(tape, new)
                    LLVM.erase!(tape)
                end
                LLVM.position!(builder, LLVM.before(call))
                operand = call.arguments[1]
                maybe_null && (operand = nothing_for_null!(builder, operand))
                released = LLVM.call!(builder, give_ty, give, LLVM.Value[operand])
                released.debug_location = call.debug_location
                LLVM.erase!(call)
            end
        end
    end
    isempty(freeF.uses) && LLVM.erase!(freeF)
    return !isempty(releases)
end

TrackedTapePoolPass() = ModulePass("enzyme_tracked_tape_pool", use_tracked_tape_pool!)
