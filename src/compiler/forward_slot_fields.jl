# What a function stores into its own stack slot, given to the loads that read it back.
#
# A method with `args::Vararg` that is not inlined builds the tuple of its operands in a stack
# slot. Where the address of the tuple, or of an operand in it, goes to a call, such as that of
# `throw_boundserror` behind a bounds check, SROA cannot take the slot apart, and GVN has to
# forward each stored field to the loads of it. Julia fills the tuple before the safepoint at the
# entry of the function, though, and GVN forwards nothing across the fences around a safepoint. So
# the function went on to read its operands from the slot.
#
# That is cheap in the primal, but not in Reverse. Rather than keep such an operand, libEnzyme
# reads it again in the reverse pass, from the slot. The slot then has to outlive the augmented
# forward pass, which makes it a Julia object that the tape holds: one allocation per call to keep,
# say, one number that the function has in a register.
#
# No other thread sees a slot whose address the function does not give away, and a safepoint does
# not change one. A load of a field then reads what the last store left there.
#
# Only numbers are forwarded, never a reference or an address. A tuple may hold a `Const` array
# beside active ones. If the function writes differentiated values into that array, the load of it
# from the slot is what makes Enzyme raise `EnzymeRuntimeActivityError`. The stored value is plainly
# constant, and with that in its place the derivative through the array would be lost without an
# error. A number has no memory of its own that could be written.

# A diagnostic switch for comparing both in one process: it applies to derivatives compiled after
# it is set.
const ForwardSlotFields = Ref(true)

"""
    SlotAccesses

The loads of a stack slot with their offsets, and the writes into it (`slot_field_accesses!`) with the
instruction behind each.
"""
struct SlotAccesses
    loads::Vector{Tuple{LLVM.LoadInst, Int}}
    writes::Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}}
    writers::Vector{LLVM.Instruction}
end
SlotAccesses() = SlotAccesses(
    Tuple{LLVM.LoadInst, Int}[], Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[], LLVM.Instruction[],
)

# The value that `ld` reads `off` bytes into the slot: that of the store of the whole field that
# dominates the load, and that each other write to the field dominates. No such write then runs
# between the two: from there the load would be reached without the store, on the path that leads
# to that write first. `nothing` if there is no such store.
function stored_field(slot::SlotAccesses, ld::LLVM.LoadInst, off::Int, dl::LLVM.DataLayout, tree::LLVM.DomTree)::Union{Nothing, LLVM.Value}
    size = Int(LLVM.storage_size(dl, ld.value_type))
    last = nothing
    for (i, (at, len, _)) in enumerate(slot.writes)
        at < off + size && off < at + len || continue
        (last === nothing || instruction_dominates(tree, slot.writers[last], slot.writers[i])) && (last = i)
    end
    last === nothing && return nothing
    store = slot.writers[last]
    store isa LLVM.StoreInst && !store.volatile && slot.writes[last][1] == off || return nothing
    val = store.operands[1]
    val != ld && val.value_type == ld.value_type && instruction_dominates(tree, store, ld) || return nothing
    for (i, (at, len, _)) in enumerate(slot.writes)
        i != last && at < off + size && off < at + len || continue
        instruction_dominates(tree, slot.writers[i], store) || return nothing
    end
    return val
end

# Whether `ld` loads a number (see the top of this file). Julia 1.10 holds a `Ptr` in an integer, so
# one that is wide enough counts only if no address is made of it.
function loads_number(ld::LLVM.LoadInst, dl::LLVM.DataLayout)::Bool
    ty = ld.value_type
    while ty isa LLVM.ArrayType || ty isa LLVM.VectorType
        ty = ty.element_type
    end
    ty isa LLVM.FloatingPointType && return true
    ld.value_type isa LLVM.IntegerType || return false
    return LLVM.storage_size(dl, ty) < sizeof(Int) || stays_number(ld, Set{LLVM.Value}())
end

# Whether the integer `val` and those computed from it are only calculated with, compared, or used as
# an index. A call other than of an intrinsic may take one for an address, and so may a reader of the
# memory it is stored into.
function stays_number(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        if user isa LLVM.CallInst
            callee = user.called_operand
            callee isa LLVM.Function && LLVM.isintrinsic(callee) && user.value_type isa LLVM.IntegerType || return false
            stays_number(user, seen) || return false
        elseif user isa LLVM.GetElementPtrInst
            user.operands[1] == val && return false
        elseif user isa LLVM.Instruction && user.value_type isa LLVM.IntegerType
            stays_number(user, seen) || return false
        elseif !(user isa LLVM.SIToFPInst || user isa LLVM.UIToFPInst || user isa LLVM.BrInst || user isa LLVM.SwitchInst)
            return false
        end
    end
    return true
end

"""
    forward_slot_fields!(mod::LLVM.Module)::Int

Before reverse differentiation, replace each load of a number from a stack slot by the value the
function stored there, where that is certain (`stored_field`). A slot takes part if the function only
loads from it, stores to it and passes its address to calls that neither write to it nor keep the
address (`slot_field_accesses!`), or to calls on paths that end in an error, unless the function
could catch that error and go on. Returns the number of loads replaced. `ForwardSlotFields[] = false`
before a derivative compiles leaves the loads.
"""
function forward_slot_fields!(mod::LLVM.Module)::Int
    ForwardSlotFields[] || return 0
    dl = mod.datalayout
    forwarded = 0
    slots = SlotAccesses[]
    for f in mod.functions
        isempty(f.blocks) && continue
        dead = nothing
        for bb in f.blocks, inst in bb.instructions
            inst isa LLVM.AllocaInst || continue
            dead === nothing && (dead = catches_exceptions(f) ? Set{LLVM.BasicBlock}() : guaranteed_unreachable(f))
            slot = SlotAccesses()
            slot_field_accesses!(slot.loads, slot.writes, inst, 0, dl; dead, slot.writers) || continue
            isempty(slot.loads) || isempty(slot.writes) || push!(slots, slot)
        end
        isempty(slots) && continue
        @dispose tree = LLVM.DomTree(f) begin
            for slot in slots, (ld, off) in slot.loads
                unfoldable_phi_load(ld) && loads_number(ld, dl) || continue
                val = stored_field(slot, ld, off, dl, tree)
                val === nothing && continue
                LLVM.replace_uses!(ld, val)
                LLVM.erase!(ld)
                forwarded += 1
            end
        end
        empty!(slots)
    end
    return forwarded
end
