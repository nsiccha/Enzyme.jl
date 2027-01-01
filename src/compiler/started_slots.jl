# Repair `emptied_union_slots`.
#
# Julia keeps the payload of a union in one stack slot and marks the slot as empty before it stores a member
# (`llvm.lifetime.start`). LLVM drops this mark when it puts the slot into registers. Then the bytes behind a
# smaller member are those of an earlier one. For an `Int8` beside a `Float64`, SROA splits the slot into the
# first byte and an `i56`, and a loop carries the `i56` of an earlier `Float64` on, which libEnzyme cannot
# differentiate. On Julia 1.13 this stopped the process in Reverse.
#
# An undefined value that is stored right after the mark says the same, and LLVM keeps it. No loop has to carry
# these bytes then.

# The number of bytes that `inst` writes at the start of the stack slot `slot`, `nothing` if it writes none there.
function slot_start_write(inst::LLVM.Instruction, slot::LLVM.AllocaInst, dl)
    if inst isa LLVM.StoreInst
        pointer_cast_source(inst.operands[2]) == slot || return nothing
        return Int(LLVM.storage_size(dl, inst.operands[1].value_type))
    elseif inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function &&
            startswith(LLVM.name(inst.called_operand), "llvm.memcpy.")
        pointer_cast_source(inst.operands[1]) == slot || return nothing
        bytes = inst.operands[3]
        return bytes isa LLVM.ConstantInt ? convert(Int, bytes) : nothing
    end
    return nothing
end

# Whether `inst` marks all `size` bytes of its stack slot as empty. LLVM 22 dropped the number of bytes, which
# is -1 for the whole slot.
function starts_whole_slot(inst::LLVM.Instruction, size::Int)
    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function &&
        startswith(LLVM.name(inst.called_operand), "llvm.lifetime.start") || return false
    bytes = inst.operands[1]
    bytes isa LLVM.ConstantInt || return true
    marked = convert(Int, bytes)
    return marked < 0 || marked >= size
end

# Store an undefined value after each mark that empties a slot which a member does not fill. Returns the number
# of stores.
function empty_started_slots!(mod::LLVM.Module)
    dl = LLVM.datalayout(mod)
    changed = 0
    starts = LLVM.Instruction[]
    todo = LLVM.Value[]
    for fn in mod.functions
        isempty(fn.blocks) && continue
        for slot in LLVM.instructions(LLVM.entry(fn))
            slot isa LLVM.AllocaInst || continue
            T = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(slot))
            is_untyped_alloca_type(T) || continue
            size = Int(LLVM.storage_size(dl, T))
            empty!(starts)
            push!(empty!(todo), slot)
            partial = false
            while !isempty(todo)
                for use in LLVM.uses(pop!(todo))
                    user = use.user
                    if user isa LLVM.BitCastInst
                        push!(todo, user)
                    elseif user isa LLVM.Instruction
                        if starts_whole_slot(user, size)
                            push!(starts, user)
                        else
                            written = slot_start_write(user, slot, dl)
                            partial |= written !== nothing && written < size
                        end
                    end
                end
            end
            partial || continue
            for start in starts
                @dispose builder = IRBuilder() begin
                    position!(builder, LLVM.after(start))
                    store!(builder, LLVM.UndefValue(T), slot)
                end
                changed += 1
            end
        end
    end
    return changed
end
