# Reads of a stack slot before anything has written there.
#
# A loop that builds a struct in a stack slot, for an error to report, stores its fields in each
# round. LLVM's LICM moves such a store out of the loop, to the places where the loop is left. If the
# loop may be left before its first store, it also reads the field once before the loop. That read
# finds nothing: its value is undefined, and only the errors get to see it.
#
# GVN replaces such a read by `undef`, but not if a fence comes before it, and Julia puts two around
# the safepoint at the entry of a function. So the read stayed. Its value has no type, unless the slot
# has one, and a slot that the function passes on as two Julia types of the same size has none. Reverse
# then raised `EnzymeNoTypeError` for the merge of the read and the stored number.
#
# No other thread writes into a slot whose address the function has not given away, and a safepoint
# does not either. So the read is undefined whatever fences come before it.

"""
    SlotBytes

What a function does with a stack slot: `reads` has the plain loads, each with the bytes that it
reads, and `writes` has the instructions that may change the slot, each with the bytes that it may
change. An instruction after which code that `slot_bytes!` does not see could write into the slot,
such as a call that may keep its address, counts as a write to all of it.
"""
struct SlotBytes
    reads::Vector{Tuple{LLVM.LoadInst, UnitRange{Int}}}
    writes::Vector{Tuple{LLVM.Instruction, UnitRange{Int}}}
end
SlotBytes() = SlotBytes(Tuple{LLVM.LoadInst, UnitRange{Int}}[], Tuple{LLVM.Instruction, UnitRange{Int}}[])

const WHOLE_SLOT = typemin(Int):typemax(Int)

# Add what the uses of `ptr` do, which points `offset` bytes into the slot, or to a place in it that
# is only known at run time (`nothing`).
function slot_bytes!(slot::SlotBytes, @nospecialize(ptr::LLVM.Value), offset::Union{Nothing, Int}, dl::LLVM.DataLayout)::Nothing
    for u in ptr.uses
        user = u.user
        if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst
            slot_bytes!(slot, user, offset, dl)
        elseif user isa LLVM.GetElementPtrInst && user.operands[1] == ptr
            step = offset === nothing ? nothing : constant_gep_offset(user)
            slot_bytes!(slot, user, step === nothing ? nothing : offset + step, dl)
        elseif user isa LLVM.LoadInst
            offset === nothing || user.volatile || LLVM.isatomic(user) ||
                push!(slot.reads, (user, slot_bytes(dl, offset, user.value_type)))
        elseif user isa LLVM.ICmpInst
            # A comparison neither writes nor keeps the address.
        elseif user isa LLVM.StoreInst && user.operands[1] != ptr
            push!(slot.writes, (user, offset === nothing ? WHOLE_SLOT : slot_bytes(dl, offset, user.operands[1].value_type)))
        else
            slot_bytes_call!(slot, user, ptr, offset)
        end
    end
    return nothing
end

# Add what `user` does, which is none of the instructions above.
function slot_bytes_call!(
        slot::SlotBytes, @nospecialize(user::LLVM.Instruction), @nospecialize(ptr::LLVM.Value),
        offset::Union{Nothing, Int},
    )::Nothing
    written = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
    if !(user isa LLVM.CallInst && slot_field_call!(written, user, ptr, something(offset, 0)))
        push!(slot.writes, (user, WHOLE_SLOT))
        return nothing
    end
    for (at, len, _) in written
        push!(slot.writes, (user, offset === nothing ? WHOLE_SLOT : at:(at + len - 1)))
    end
    return nothing
end

# Whether something may have written `bytes` of the slot when `read` runs. `handlers` has the calls of the
# function that enter an exception handler, and `after` is that of `may_follow`.
function may_be_written(
        slot::SlotBytes, read::LLVM.LoadInst, bytes::UnitRange{Int}, handlers::Vector{LLVM.Instruction},
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    written = false
    for (writer, at) in slot.writes
        isdisjoint(bytes, at) && continue
        may_follow(read, writer, after) && return true
        written = true
    end
    written || return false
    # Any throw may lead to the `catch` of a `try`, which no edge between the blocks shows.
    for handler in handlers
        may_follow(read, handler, after) && return true
    end
    return false
end

"""
    drop_unwritten_slot_reads!(fn::LLVM.Function)::Bool

Replace each load of `fn` from one of its stack slots by `undef`, if nothing can have written the
bytes before. Returns whether `fn` changed.
"""
function drop_unwritten_slot_reads!(fn::LLVM.Function)::Bool
    slots = SlotBytes[]
    handlers = LLVM.Instruction[]
    dl = fn.parent.datalayout
    for bb in fn.blocks, inst in bb.instructions
        if inst isa LLVM.AllocaInst
            slot = SlotBytes()
            slot_bytes!(slot, inst, 0, dl)
            isempty(slot.reads) || push!(slots, slot)
        elseif inst isa LLVM.CallInst
            callee = inst.called_operand
            callee isa LLVM.Function && is_exception_handler(callee) && push!(handlers, inst)
        end
    end
    changed = false
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for slot in slots, (read, bytes) in slot.reads
        may_be_written(slot, read, bytes, handlers, after) && continue
        LLVM.replace_uses!(read, LLVM.UndefValue(read.value_type))
        LLVM.erase!(read)
        changed = true
    end
    return changed
end

DropUnwrittenSlotReadsPass() = FunctionPass("enzyme_drop_unwritten_slot_reads", drop_unwritten_slot_reads!)
