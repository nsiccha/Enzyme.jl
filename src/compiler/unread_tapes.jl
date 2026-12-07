# Removal of Reverse caches of Julia objects that nothing reads (repair `unread_tracked_tapes`).
#
# A cache whose elements hold Julia references is a Julia object (`julia_allocator`): a
# `julia.gc_alloc_obj` with one slot per iteration, filled in the forward sweep. Later
# simplification can drop every read of it in the reverse sweep. LLVM then removes a cache from
# `malloc` (repair `unread_native_tapes`), but not this one: it takes neither `julia.gc_alloc_obj`
# nor the `julia.write_barrier` after each store for something it may delete, and Julia's
# `AllocOpt` only handles objects of constant size.
#
# The removal cannot free an object early. GC lowering roots a cache up to its last use, so one
# that is only written is not a root once the forward sweep has stored into it.

# Whether `name` is the write barrier Enzyme emits: `julia.write_barrier`, or the name Julia
# gives it since julia#62737 (`WRITE_BARRIER`).
is_object_write_barrier(name::String) = name == "julia.write_barrier" || name == WRITE_BARRIER

# Whether `call`, which takes `val`, a pointer into a cache, only writes that cache.
function only_writes_tape(call::LLVM.CallInst, val::LLVM.Value)::Bool
    fn = call.called_operand
    fn isa LLVM.Function || return false
    args = collect(call.arguments)
    (isempty(args) || args[1] != val) && return false
    for i in 2:length(args)
        args[i] == val && return false
    end
    name = fn.name
    is_object_write_barrier(name) && return true
    if startswith(name, "llvm.memset.")
        volatile = args[end]
        return volatile isa LLVM.ConstantInt && iszero(convert(Int, volatile))
    end
    # `zero_allocation`
    for attr in collect(fn.function_attributes)
        if attr isa LLVM.StringAttribute && attr.kind == "enzyme_math" &&
                attr.value == "enzyme_zerotype"
            return true
        end
    end
    return false
end

# Append to `dead` `val`, a phi or select over a cache, or a cache loaded from a slot of this
# one, after the releases of the cache it reaches through casts and other phis and selects
# (`tracked_tape_free!`). Whether it reaches nothing else.
function collect_tape_releases!(dead::Vector{LLVM.Instruction}, val::LLVM.Instruction, seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        if user isa LLVM.CallInst && is_tracked_tape_free(user)
            push!(dead, user)
        elseif user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
                user isa LLVM.PHIInst || user isa LLVM.SelectInst && user.operands[1] != val
            collect_tape_releases!(dead, user, seen) || return false
        else
            return false
        end
    end
    push!(dead, val)
    return true
end

# Append to `dead` the instructions that use `val`, a pointer into a cache, each after its own
# users. Whether all of them only write the cache, or release it.
function collect_tape_writes!(dead::Vector{LLVM.Instruction}, val::LLVM.Value, seen::Set{LLVM.Value})::Bool
    for u in val.uses
        user = u.user
        if user isa LLVM.StoreInst
            (user.operands[1] == val || user.volatile) && return false
        elseif user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
                user isa LLVM.GetElementPtrInst
            collect_tape_writes!(dead, user, seen) || return false
        elseif user isa LLVM.PHIInst || user isa LLVM.SelectInst && user.operands[1] != val
            collect_tape_releases!(dead, user, seen) || return false
            continue
        elseif user isa LLVM.LoadInst && !user.volatile
            # The cache of an inner loop, looked up in this one only to release it.
            collect_tape_releases!(dead, user, seen) || return false
            continue
        elseif user isa LLVM.CallInst && is_tracked_tape_free(user)
        elseif !(user isa LLVM.CallInst && only_writes_tape(user, val))
            return false
        end
        push!(dead, user)
    end
    return true
end

"""
    remove_unread_tracked_tapes!(f::LLVM.Function)::Bool

Remove each Reverse cache of Julia objects that `f` allocates and only writes, with those writes
and the type tag nothing else uses. A cache stored in another one goes once the outer one has,
when the outer one is read only to release it.
"""
function remove_unread_tracked_tapes!(f::LLVM.Function)::Bool
    changed = false
    dead = LLVM.Instruction[]
    seen = Set{LLVM.Value}()
    while true
        removed = false
        tapes = LLVM.CallInst[]
        for bb in f.blocks, inst in bb.instructions
            inst isa LLVM.CallInst && haskey(inst.metadata, "enzyme_cache_alloc") || continue
            fn = inst.called_operand
            fn isa LLVM.Function && fn.name == "julia.gc_alloc_obj" && push!(tapes, inst)
        end
        for tape in tapes
            empty!(dead)
            empty!(seen)
            collect_tape_writes!(dead, tape, seen) || continue
            # A phi over the cache may use another phi that goes too.
            for inst in dead
                LLVM.value_type(inst) isa LLVM.VoidType ||
                    LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
            end
            for inst in dead
                LLVM.erase!(inst)
            end
            tag = tape.arguments[3]
            LLVM.erase!(tape)
            if tag isa LLVM.CallInst && isempty(tag.uses)
                fn = tag.called_operand
                if fn isa LLVM.Function && fn.name == "julia.enzyme.ntuple_type"
                    LLVM.erase!(tag)
                end
            end
            removed = true
        end
        removed || return changed
        changed = true
    end
    return changed
end

RemoveUnreadTrackedTapesPass() = FunctionPass("remove_unread_tracked_tapes", remove_unread_tracked_tapes!)
