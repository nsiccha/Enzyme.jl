# The stack slot of what a call returned, where the reverse pass reads it.
#
# A call that returns a struct, such as a copied `view`, writes it into a stack slot of its caller
# (`sret`), which then loads the fields. libEnzyme keeps a loaded value for the reverse pass only if
# something may overwrite the memory after the load. Nothing overwrites this slot, so the reverse pass
# loads the fields from it again. The slot then has to outlive the augmented forward pass. That makes it
# and its shadow two Julia objects, allocated where the function starts and kept in the tape, even if the
# call is on a branch that does not run: `copyto!(dest, view(a, inds))` copies the view only where it may
# overlap `dest`, but each call allocated both (repair `returned_slot_reads`).
#
# The fields take no more memory in the tape than in the slot. So a call that may write to the slot follows
# each load of it while libEnzyme differentiates the function, which then keeps the field and its shadow. The
# derivative does not have that call. libEnzyme drops a slot that is only written, also while this call still
# uses it, unless the called function is marked `enzyme_preserve_primal`.
#
# Not where a loop reads the slot: the tape would hold the field once for each iteration. Nor where a field
# is an address, such as a `Ptr` or the data pointer of a `MemoryRef`: only the slot also holds the object that
# keeps the memory there alive. Julia 1.10 holds a `Ptr` in an integer, so the return type of the called
# function has to be known.
#
# Nor in a derivative that may be differentiated again. libEnzyme does not note the type of each value that
# it reads from the tape. An outer derivative knows the type of an integer that comes from the slot, but
# takes one that comes from the tape without a type for active, and its arithmetic then has no derivative
# (`EnzymeNoDerivativeError`, test/nested_unalias_view.jl). It may also import a derivative that was compiled
# on its own before. So a module with marked loads gets the flag `RETURNED_SLOT_READS_KEPT`, and is compiled
# again without them for that (`uses_tape_arena`). Both have to have the same tape type, and the fields are
# part of the tape of a split derivative. So only a combined one keeps them.

const RETURNED_SLOT_READ = "julia.enzyme.returned_slot_read"
const RETURNED_SLOT_READS_KEPT = "enzyme_returned_slot_reads"

# Whether the function named `nm` only tells libEnzyme about a stack slot it gets, and neither reads nor
# writes it: the one above, or a lifetime marker that libEnzyme renamed.
names_slot_mark(nm::String)::Bool =
    nm == RETURNED_SLOT_READ || nm == "llvm.enzyme.lifetime_start" || nm == "llvm.enzyme.lifetime_end"

# Whether a value of the type `T` holds a `Ptr`, or another primitive value that is not a number, in place.
# The one in a `MemoryRef` is a pointer in LLVM too (`holds_address`).
function holds_raw_pointer(@nospecialize(T))::Bool
    T isa Union && return holds_raw_pointer(T.a) || holds_raw_pointer(T.b)
    T isa DataType && Base.allocatedinline(T) || return false
    isprimitivetype(T) && return !(T <: Union{Number, Char, Enum})
    @static if VERSION >= v"1.11-"
        T <: Core.GenericMemoryRef && return false
    end
    for i in 1:fieldcount(T)
        holds_raw_pointer(fieldtype(T, i)) && return true
    end
    return false
end

# Whether `call` is of a Julia function that writes what it returns to the stack slot that `ptr` points
# into, gets the slot in no other argument, and returns no `Ptr` in it.
function returns_into(call::LLVM.CallInst, ptr::LLVM.Value)::Bool
    callee = call.called_operand
    callee isa LLVM.Function && isempty(call.operand_bundles) || return false
    for (i, arg) in enumerate(call.arguments)
        arg == ptr && !any(is_result_slot_attr, call_argument_attributes(call, i)) && return false
    end
    _, RT = enzyme_custom_extract_mi(callee, false)
    return RT !== nothing && !holds_raw_pointer(RT)
end

# Whether a value of the LLVM type `T` holds an address that is not a Julia reference.
holds_address(T::LLVM.PointerType)::Bool = T.addrspace != Tracked
holds_address(T::Union{LLVM.ArrayType, LLVM.VectorType})::Bool = holds_address(T.element_type)
holds_address(T::LLVM.StructType)::Bool = any(holds_address, T.elements)
holds_address(::LLVM.LLVMType)::Bool = false

"""
    returned_slot_loads(slot, dead)::Vector{LLVM.LoadInst}

The loads of `slot`, if it holds what a Julia function returned (`returns_into`), and the function only
stores to it and loads numbers and Julia references from it. Uses in the blocks `dead`, which Enzyme does not
differentiate, do not count.
"""
function returned_slot_loads(slot::LLVM.AllocaInst, dead::Set{LLVM.BasicBlock})::Vector{LLVM.LoadInst}
    loads = LLVM.LoadInst[]
    returned = false
    todo = LLVM.Value[slot]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            user.parent in dead && continue
            if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst || user isa LLVM.GetElementPtrInst
                push!(todo, user)
            elseif user isa LLVM.LoadInst && !user.volatile && !holds_address(user.value_type)
                push!(loads, user)
            elseif user isa LLVM.StoreInst && !user.volatile && user.operands[1] != ptr
                continue
            elseif user isa LLVM.CallInst && ignores_frame(user, ptr)
                continue
            elseif user isa LLVM.CallInst && returns_into(user, ptr)
                returned = true
            else
                return LLVM.LoadInst[]
            end
        end
    end
    return returned ? loads : LLVM.LoadInst[]
end

"""
    mark_returned_slot_reads!(mod::LLVM.Module)::Bool

Before combined reverse differentiation, let a call that may write to the slot follow each load of a stack slot
with what another call returned (`returned_slot_loads`), unless a loop reads the slot.
`unmark_returned_slot_reads!` removes these calls from the derivative. The module keeps the flag
`RETURNED_SLOT_READS_KEPT`.
"""
function mark_returned_slot_reads!(mod::LLVM.Module)::Bool
    marked = Tuple{LLVM.AllocaInst, LLVM.LoadInst}[]
    for f in mod.functions
        isempty(f.blocks) && continue
        dead = nothing
        cfg = nothing
        for bb in f.blocks, slot in bb.instructions
            slot isa LLVM.AllocaInst && slot.value_type.addrspace == 0 || continue
            dead === nothing && (dead = guaranteed_unreachable(f))
            loads = returned_slot_loads(slot, dead)
            isempty(loads) && continue
            cfg === nothing && (cfg = ControlFlow(f))
            any(Base.Fix1(runs_in_loop, cfg), loads) && continue
            for load in loads
                push!(marked, (slot, load))
            end
        end
    end
    isempty(marked) && return false
    mark_tracked_tape_pool!(mod, RETURNED_SLOT_READS_KEPT)
    ptr8 = LLVM.PointerType(LLVM.Int8Type())
    fn, fty = get_function!(
        mod, RETURNED_SLOT_READ, LLVM.FunctionType(LLVM.VoidType(), [ptr8]),
        LLVM.Attribute[
            StringAttribute("enzyme_inactive"), StringAttribute("enzyme_no_escaping_allocation"),
            StringAttribute("enzyme_ta_norecur"), StringAttribute("enzyme_preserve_primal"),
            EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nosync), EnumAttribute(:nofree),
        ];
        memory_effects = LLVM.MemoryEffects(:none; argmem = :write),
    )
    push!(fn.parameter_attributes[1], nocapture_attr())
    @dispose B = LLVM.IRBuilder() begin
        for (slot, load) in marked
            LLVM.position!(B, LLVM.after(load))
            call!(B, fty, fn, LLVM.Value[pointercast!(B, slot, ptr8)])
        end
    end
    return true
end

# Whether `inst` is in a loop of its function. Code that nothing reaches is in none.
function runs_in_loop(cfg::ControlFlow, inst::LLVM.Instruction)::Bool
    block = get(cfg.position, reference_key(inst.parent.ref), 0)
    return block != 0 && cfg.innermost[block] != 0
end

# Remove the calls that `mark_returned_slot_reads!` added, from the derivative and the function.
function unmark_returned_slot_reads!(mod::LLVM.Module)::Nothing
    haskey(mod.functions, RETURNED_SLOT_READ) || return nothing
    fn = mod.functions[RETURNED_SLOT_READ]
    for call in LLVM.Value[u.user for u in fn.uses]
        LLVM.erase!(call)
    end
    LLVM.erase!(fn)
    return nothing
end
