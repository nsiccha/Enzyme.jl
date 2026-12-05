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
# Only a combined Reverse derivative that runs on the host, and that no outer derivative
# differentiates again, does this (`tracked_tape_pool_allowed`): the tape of a split derivative
# leaves it, and an outer derivative cannot differentiate the pool's calls. A module that gave a
# cache back counts as using the tape arena (`uses_tape_arena`), so a compilation that imports
# it gets a variant compiled without both. A cache of constant size keeps its allocation, which
# Julia's `AllocOpt` can move to the stack: a call that gives it back would make it escape.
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

const TRACKED_TAPE_POOL_CACHES = 4096

mutable struct TrackedTapePool
    lock::Threads.SpinLock
    # The pooled caches by their type.
    caches::IdDict{Any, Vector{Any}}
    # The size of each type of cache `tracked_tape_take` made, which `tracked_tape_give` empties
    # without asking a cache of unknown type for its size.
    sizes::IdDict{Any, Int}
    # The address of every pooled cache, so that a cache given back twice is pooled once. A cache
    # is an immutable `NTuple`: `===` compares what it holds, and emptied caches are equal.
    pooled::Set{UInt}
    count::Int
    bytes::Int
    limit::Int
end

const tracked_tape_pool = TrackedTapePool(
    Threads.SpinLock(), IdDict{Any, Vector{Any}}(), IdDict{Any, Int}(), Set{UInt}(), 0, 0, 256 << 20,
)

# Where `cache` lives: the GC does not move it.
tracked_tape_address(@nospecialize(cache))::UInt = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), cache))

"""
    tracked_tape_take(tag)

A Reverse cache of type `tag`, an `NTuple` of Julia references: a pooled one, or a new one.
Every slot of either holds no reference. It takes no size: `tag` determines it, and on Julia
1.10 an entry point that a package image holds boxes each argument that is not a Julia object.
"""
function tracked_tape_take(@nospecialize(tag))::Any
    pool = tracked_tape_pool
    found = nothing
    lock(pool.lock)
    try
        caches = get(pool.caches, tag, nothing)
        if caches !== nothing && !isempty(caches)
            found = pop!(caches)
            delete!(pool.pooled, tracked_tape_address(found))
            pool.count -= 1
            pool.bytes -= get(pool.sizes, tag, 0)
        end
    finally
        unlock(pool.lock)
    end
    found === nothing || return found
    if !(tag isa DataType && tag <: Tuple && isconcretetype(tag))
        error("Enzyme: a Reverse cache cannot have the type $tag (repair `tracked_tape_pool`)")
    end
    size = sizeof(tag)
    lock(pool.lock)
    try
        pool.sizes[tag] = size
    finally
        unlock(pool.lock)
    end
    return ccall(:jl_new_struct_uninit, Any, (Any,), tag)
end

"""
    tracked_tape_give(cache)

Empty `cache`, a Reverse cache the derivative no longer reads, and keep it in the pool if the
pool has room. `nothing` stands for a path on which the derivative made no such cache.
"""
function tracked_tape_give(@nospecialize(cache))::Cvoid
    cache isa Tuple || return nothing
    pool = tracked_tape_pool
    T = typeof(cache)
    lock(pool.lock)
    size = try
        get(pool.sizes, T, 0)
    finally
        unlock(pool.lock)
    end
    # A cache of no size, or not from `tracked_tape_take`.
    size == 0 && return nothing
    address = tracked_tape_address(cache)
    ccall(:memset, Ptr{Cvoid}, (UInt, Cint, Csize_t), address, 0, size)
    lock(pool.lock)
    try
        if !(address in pool.pooled) && pool.count < TRACKED_TAPE_POOL_CACHES && pool.bytes + size <= pool.limit
            push!(get!(Vector{Any}, pool.caches, T), cache)
            push!(pool.pooled, address)
            pool.count += 1
            pool.bytes += size
        end
    finally
        unlock(pool.lock)
    end
    return nothing
end

"""
    tracked_tape_pool_limit!(bytes)

Set how many bytes of Reverse caches of Julia references the pool keeps after derivatives
return (0 turns it off), drop every pooled cache when it shrinks, and return the previous limit.
"""
function tracked_tape_pool_limit!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("the pool limit must not be negative, got $bytes"))
    limit = Int(bytes)
    pool = tracked_tape_pool
    lock(pool.lock)
    previous = pool.limit
    try
        pool.limit = limit
        if pool.bytes > limit
            empty!(pool.caches)
            empty!(pool.pooled)
            pool.count = 0
            pool.bytes = 0
        end
    finally
        unlock(pool.lock)
    end
    return previous
end

"""
    tracked_tape_pool_stats()

The number of caches and bytes the pool of Reverse caches of Julia references holds now, and
its limit.
"""
function tracked_tape_pool_stats()
    pool = tracked_tape_pool
    lock(pool.lock)
    try
        return (; caches = pool.count, bytes = pool.bytes, limit = pool.limit)
    finally
        unlock(pool.lock)
    end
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

# Whether `call` allocates a Reverse cache of Julia references whose size is not a constant.
function poolable_tape(@nospecialize(call::LLVM.Value))
    call isa LLVM.CallInst || return false
    fn = call.called_operand
    fn isa LLVM.Function && LLVM.name(fn) == "julia.gc_alloc_obj" || return false
    haskey(LLVM.metadata(call), "enzyme_cache_alloc") || return false
    return !(call.arguments[2] isa LLVM.ConstantInt)
end

# `nothing`, which a path that made no cache passes to the release.
function no_tape(@nospecialize(val::LLVM.Value))
    val isa LLVM.PointerNull && return true
    while val isa LLVM.ConstantExpr && val.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
        val = LLVM.operands(val)[1]
    end
    return val isa LLVM.GlobalVariable && LLVM.name(val) == "ejl_jl_nothing"
end

# The caches `val`, the operand of a release, may be: casts, phis and selects are looked
# through. `nothing` if it may be anything else.
function released_tapes(@nospecialize(val::LLVM.Value))::Union{Nothing, Vector{LLVM.CallInst}}
    tapes = LLVM.CallInst[]
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[val]
    while !isempty(todo)
        v = pop!(todo)
        v in seen && continue
        push!(seen, v)
        if v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            push!(todo, LLVM.operands(v)[1])
        elseif v isa LLVM.PHIInst
            for (incoming, _) in LLVM.incoming(v)
                push!(todo, incoming)
            end
        elseif v isa LLVM.SelectInst
            push!(todo, LLVM.operands(v)[2], LLVM.operands(v)[3])
        elseif no_tape(v)
            continue
        elseif poolable_tape(v)
            push!(tapes, v)
        else
            return nothing
        end
    end
    return tapes
end

"""
    keep_unpooled_tapes!(f::LLVM.Function)::Bool

Remove each release of a cache in `f` that may be one the pool does not take, of constant size
or of unknown origin, before Julia's `AllocOpt` decides whether a cache escapes.
"""
function keep_unpooled_tapes!(f::LLVM.Function)::Bool
    releases = LLVM.CallInst[]
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst && is_tracked_tape_free(inst) && push!(releases, inst)
    end
    changed = false
    for call in releases
        tapes = released_tapes(call.arguments[1])
        tapes === nothing || all(poolable_tape, tapes) && continue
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
function erase_unused_tape_lookup!(@nospecialize(val::LLVM.Value))
    todo = LLVM.Value[val]
    while !isempty(todo)
        v = pop!(todo)
        v isa LLVM.Instruction && isempty(v.uses) || continue
        if v isa LLVM.LoadInst
            v.volatile && continue
        elseif !(
                v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst ||
                    v isa LLVM.GetElementPtrInst || v isa LLVM.PHIInst || v isa LLVM.SelectInst
            )
            continue
        end
        operands = collect(LLVM.operands(v))
        LLVM.erase!(v)
        for op in operands
            op isa LLVM.Instruction && push!(todo, op)
        end
    end
    return nothing
end

KeepUnpooledTapesPass() = FunctionPass("keep_unpooled_tapes", keep_unpooled_tapes!)

# The most references one stored aggregate may hold for `stored_with_barrier` to check them.
const TRACKED_TAPE_STORE_REFERENCES = 64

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
larger aggregate and each constant aggregate. A member with no value of its own (part of what
an `insertvalue` changed) stays a member of that `insertvalue`.
"""
function value_member(@nospecialize(val::LLVM.Value), path::Vector{Cuint})
    path = copy(path)
    while true
        if val isa LLVM.ExtractValueInst
            path = vcat(value_indices(val), path)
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
    stored_with_barrier(store, tape)::Bool

Whether each Julia reference that `store` writes into the cache `tape` is a constant, or is
named by a write barrier with `tape` as its parent after `store` in its block: the stored
reference itself, or each member of a stored aggregate that is one (Enzyme stores the tape of
a call whole, and gives the barrier each of its references).
"""
function stored_with_barrier(store::LLVM.StoreInst, tape::LLVM.Value)
    val = LLVM.operands(store)[1]
    paths = Vector{Cuint}[]
    tracked_paths!(paths, LLVM.value_type(val), Cuint[]) || return false
    members = Tuple{LLVM.Value, Vector{Cuint}}[]
    for path in paths
        member = value_member(val, path)
        constant_member(member...) || push!(members, member)
    end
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
        (isempty(args) || tape_base(args[1]) != tape) && continue
        for i in 2:length(args)
            filter!(!=(value_member(barrier_child(args[i]), Cuint[])), members)
        end
    end
    return isempty(members)
end

# Whether the derivative only reads, writes and releases the cache `tape`, which `val` points
# into, and stores each reference into it with a write barrier: a pooled cache may be old.
function pooled_tape_uses(val::LLVM.Value, seen::Set{LLVM.Value}, tape::LLVM.Value = val)::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
                user isa LLVM.GetElementPtrInst || user isa LLVM.PHIInst || user isa LLVM.SelectInst
            user isa LLVM.SelectInst && LLVM.operands(user)[1] == val && return false
            pooled_tape_uses(user, seen, tape) || return false
        elseif user isa LLVM.LoadInst || user isa LLVM.ICmpInst
            continue
        elseif user isa LLVM.StoreInst
            stored = LLVM.operands(user)[1]
            stored == val && return false
            any_jltypes(LLVM.value_type(stored)) && !stored_with_barrier(user, tape) && return false
        elseif user isa LLVM.CallInst
            is_tracked_tape_free(user) && continue
            # A write barrier with the cache as its parent, `memset` or `zero_allocation`.
            only_writes_tape(user, val) || return false
        else
            return false
        end
    end
    return true
end

# Whether the pool is used where the code runs: on the host.
tracked_tape_pool_enabled(mod::LLVM.Module) =
    haskey(LLVM.flags(mod), "enzyme_tracked_tape_pool") &&
    !occursin(r"nvptx|amdgcn|spir|air|wasm", LLVM.triple(mod))

"""
    use_tracked_tape_pool!(mod)::Bool

Take the Reverse caches of Julia references of the derivative in `mod` from the pool (repair
`tracked_tape_pool`): each cache that a release names, of a size that is not a constant, comes
from `enzyme_tracked_tape_take`, and each such release calls `enzyme_tracked_tape_give`. A
release that may name another cache is removed, and so is every release where the pool is not
used. Runs after the optimizations and before GC lowering: the calls it adds are safepoints.
"""
function use_tracked_tape_pool!(mod::LLVM.Module)::Bool
    haskey(mod.functions, TRACKED_TAPE_FREE) || return false
    freeF = mod.functions[TRACKED_TAPE_FREE]
    releases = LLVM.CallInst[]
    for u in freeF.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand == freeF && push!(releases, call)
    end
    enabled = tracked_tape_pool_enabled(mod)
    pooled = Dict{LLVM.CallInst, Bool}()
    lowered = Tuple{LLVM.CallInst, Vector{LLVM.CallInst}}[]
    for call in releases
        tapes = enabled ? released_tapes(call.arguments[1]) : nothing
        keep = tapes !== nothing && !isempty(tapes)
        if keep
            for tape in tapes
                if !haskey(pooled, tape)
                    pooled[tape] = pooled_tape_uses(tape, Set{LLVM.Value}())
                end
                keep &= pooled[tape]
            end
        end
        if keep
            push!(lowered, (call, tapes))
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
            for (call, tapes) in lowered
                for tape in tapes
                    tape in taken && continue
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
                released = LLVM.call!(builder, give_ty, give, LLVM.Value[call.arguments[1]])
                released.debug_location = call.debug_location
                LLVM.erase!(call)
            end
        end
    end
    isempty(freeF.uses) && LLVM.erase!(freeF)
    return !isempty(releases)
end

TrackedTapePoolPass() = ModulePass("enzyme_tracked_tape_pool", use_tracked_tape_pool!)
