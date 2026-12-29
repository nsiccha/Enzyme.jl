# A copy of an argument in a stack slot, replaced by the argument (repair `argument_copies`).
#
# Julia passes an immutable such as a `view` by reference. A method with `args::Vararg` that is not
# inlined copies each such operand into the tuple `args`, a stack slot. LLVM takes the slot apart,
# unless the address of an operand in it, or of a part of one, goes to a call that is not inlined,
# such as that of `copy(args[1])` on a branch.
#
# That is cheap in the primal, but not in Reverse. The reverse pass of the call reads what the
# address points to, so the slot has to outlive the augmented forward pass. libEnzyme makes it and
# its shadow Julia objects that the tape holds: two allocations per call. The operand it is a copy
# of is in the frame of the caller, which has it for the reverse pass as well. A method that takes
# the operand as an argument of its own gives that address to the call, and allocates nothing.
# Julia 1.10 needs this for a view of a matrix. Julia 1.12 and 1.13 did not allocate there.
#
# Here the function does the same: what it reads from the copy, it reads from the argument. That
# relies on Julia's calling convention. What an argument passed by reference points to
# (`GPUCompiler.BITS_REF`) is immutable, so nothing writes there while the function runs. The
# attribute `readonly` alone would only say that nothing is written through this argument.
#
# The order of writes and reads does not matter. Each byte read must come from the same
# place in the argument whenever it is written. A byte that is never written needs care
# even though its value is undefined (see `writes_cover`).

# A diagnostic switch for comparing both in one process: it applies to derivatives compiled after
# it is set.
const ReadArgumentCopies = Ref(true)

# That a slot holds the `size` bytes behind the argument `param` from byte `at` on. `at` is negative
# for a slot that holds a later part of them.
struct ArgumentCopy
    param::LLVM.Argument
    at::Int
    size::Int
end

# A write of `len` bytes into a slot at `offset`: a part of `copy`, or something else (`nothing`).
struct SlotWrite
    inst::LLVM.Instruction
    offset::Int
    len::Int
    copy::Union{Nothing, ArgumentCopy}
end

# `inst` reads `len` bytes of a slot at `offset`, by the address that is its operand `operand`.
struct SlotRead
    inst::LLVM.Instruction
    operand::Int
    offset::Int
    len::Int
end

# What a function does with a slot of `size` bytes.
struct SlotUses
    size::Int
    writes::Vector{SlotWrite}
    reads::Vector{SlotRead}
    # The start and the end of its lifetime.
    lifetimes::Vector{LLVM.Instruction}
    # The addresses computed from that of the slot, each after the one it comes from.
    addresses::Vector{LLVM.Instruction}
end
SlotUses(size::Int) = SlotUses(size, SlotWrite[], SlotRead[], LLVM.Instruction[], LLVM.Instruction[])

in_copy(copy::ArgumentCopy, offset::Int, len::Int)::Bool = copy.at <= offset && offset + len <= copy.at + copy.size
overlaps_copy(copy::ArgumentCopy, offset::Int, len::Int)::Bool = offset < copy.at + copy.size && copy.at < offset + len

# The bytes behind the argument `param` if Julia passes an immutable by reference there, else
# `nothing`.
function referenced_bytes(param::LLVM.Argument)::Union{Nothing, Int}
    param.value_type isa LLVM.PointerType || return nothing
    f = param.parent
    i = findfirst(==(param), collect(f.parameters))
    i === nothing && return nothing
    attrs = f.parameter_attributes[i]
    haskey(attrs, "enzymejl_parmtype_ref") && haskey(attrs, "enzyme_pointee_size") || return nothing
    attrs["enzymejl_parmtype_ref"].value == string(UInt(GPUCompiler.BITS_REF)) || return nothing
    haskey(attrs, :readonly) && any(is_nocapture_attr, attrs) && !any(is_sret_like_attr, attrs) || return nothing
    return tryparse(Int, attrs["enzyme_pointee_size"].value)
end

# Which argument `ptr` points into, as the copy of it in a slot that has at `offset` what is there.
function copied_argument(@nospecialize(ptr::LLVM.Value), offset::Int, len::Int)::Union{Nothing, ArgumentCopy}
    param, from = constant_field_pointer(ptr)
    param isa LLVM.Argument || return nothing
    size = referenced_bytes(param)
    size !== nothing && 0 <= from && from + len <= size || return nothing
    return ArgumentCopy(param, offset - from, size)
end

# The bytes that `call` may read by its argument `i`, if it only reads them and does not keep the
# address. An address of the slot leads no further than its end, `rest` bytes away.
function read_by_call(call::LLVM.CallInst, i::Int, rest::Int)::Union{Nothing, Int}
    callee = call.called_operand
    isempty(call.operand_bundles) && decay_args_readonly(call, callee, Int[i]) || return nothing
    attrs = call_argument_attributes(call, i)
    any(is_nocapture_attr, attrs) || return nothing
    for attr in attrs
        attr isa LLVM.StringAttribute && attr.kind == "enzyme_pointee_size" || continue
        len = tryparse(Int, attr.value)
        len === nothing || return min(len, rest)
    end
    return rest
end

# Adds the uses of `ptr`, which points `offset` bytes into the slot. False if something else is done
# with the slot than to read or write it at places that are known.
function slot_uses!(uses::SlotUses, @nospecialize(ptr::LLVM.Value), offset::Int, dl::LLVM.DataLayout)::Bool
    0 <= offset <= uses.size || return false
    for u in ptr.uses
        user = u.user
        if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst
            push!(uses.addresses, user)
            slot_uses!(uses, user, offset, dl) || return false
        elseif user isa LLVM.GetElementPtrInst && user.operands[1] == ptr
            step = constant_gep_offset(user)
            step === nothing && return false
            push!(uses.addresses, user)
            slot_uses!(uses, user, offset + step, dl) || return false
        elseif user isa LLVM.LoadInst
            user.volatile && return false
            push!(uses.reads, SlotRead(user, 1, offset, Int(LLVM.storage_size(dl, user.value_type))))
        elseif user isa LLVM.StoreInst
            value, to = user.operands
            to == ptr && value != ptr && !user.volatile || return false
            len = Int(LLVM.storage_size(dl, value.value_type))
            from = value isa LLVM.LoadInst && !value.volatile ? copied_argument(value.operands[1], offset, len) : nothing
            push!(uses.writes, SlotWrite(user, offset, len, from))
        elseif user isa LLVM.CallInst
            slot_call!(uses, user, ptr, offset) || return false
        else
            return false
        end
    end
    return true
end

function slot_call!(uses::SlotUses, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), offset::Int)::Bool
    callee = call.called_operand
    callee == ptr && return false
    args = collect(call.arguments)
    if callee isa LLVM.Function && LLVM.isintrinsic(callee)
        if callee.intrinsic == LLVM.Intrinsic("llvm.lifetime.start") || callee.intrinsic == LLVM.Intrinsic("llvm.lifetime.end")
            push!(uses.lifetimes, call)
            return true
        end
        callee.intrinsic == LLVM.Intrinsic("llvm.memcpy") || return false
        to, from, len, volatile = args
        len isa LLVM.ConstantInt && is_zero(volatile) && to != from || return false
        bytes = convert(Int, len)
        if to == ptr
            push!(uses.writes, SlotWrite(call, offset, bytes, copied_argument(from, offset, bytes)))
        else
            push!(uses.reads, SlotRead(call, 2, offset, bytes))
        end
        return true
    end
    for (i, arg) in enumerate(args)
        arg == ptr || continue
        len = read_by_call(call, i, uses.size - offset)
        len === nothing && return false
        read = SlotRead(call, i, offset, len)
        # A call that takes the address twice is among its uses twice.
        read in uses.reads || push!(uses.reads, read)
    end
    return true
end

# What the address `offset` bytes into the slot is certainly aligned to once it points into the
# argument: as the argument is, or the copies from it.
function argument_alignment(uses::SlotUses, copy::ArgumentCopy, offset::Int)::Int
    f = copy.param.parent
    attrs = f.parameter_attributes[findfirst(==(copy.param), collect(f.parameters))]
    known = haskey(attrs, :align) ? gcd(Int(attrs[:align].value), offset - copy.at) : 1
    for write in uses.writes
        write.copy == copy && write.inst isa LLVM.StoreInst || continue
        from = write.inst.operands[1]::LLVM.LoadInst
        known = max(known, gcd(Int(from.alignment), offset - write.offset))
    end
    return known
end

# Julia can pass the references in a tuple separately. In (rows, size(x, 2)) only the
# second word is then copied into the slot. The preceding word in x can be another size.
# Passing both words from x makes type analysis see that size as the pointer to rows.
# The same goes for padding. Of (x, a, s) with Float32 numbers a and s, the slot (x, a) holds
# 12 of its 16 bytes. The callee takes the last 4 for padding, which has no derivative. In
# the argument they are s, whose derivative would be lost without an error.
# Check that the writes cover the read. `redundant_copy` puts them in address order and
# `only_copy` has checked that every overlapping write comes from the same argument.
function writes_cover(writes::Vector{SlotWrite}, read::SlotRead)::Bool
    next = read.offset
    for write in writes
        write.offset > next && break
        next = max(next, write.offset + write.len)
        next >= read.offset + read.len && return true
    end
    return false
end

# Whether `read` may read from the argument instead.
function movable_read(read::SlotRead, uses::SlotUses, copy::ArgumentCopy)::Bool
    in_copy(copy, read.offset, read.len) || return false
    writes_cover(uses.writes, read) || return false
    inst = read.inst
    if inst isa LLVM.LoadInst
        return !LLVM.isatomic(inst) || argument_alignment(uses, copy, read.offset) >= read.len
    end
    inst = inst::LLVM.CallInst
    callee = inst.called_operand
    callee isa LLVM.Function && LLVM.isintrinsic(callee) && return true
    # The callee takes the address in the address space that Julia passes references in.
    return inst.arguments[read.operand].value_type.addrspace == copy.param.value_type.addrspace
end

# Whether a call that can return reads the slot in `copy`: only then does LLVM leave the slot, and
# the reverse pass needs it.
function read_by_returning_call(uses::SlotUses, copy::ArgumentCopy, dead::Set{LLVM.BasicBlock})::Bool
    for read in uses.reads
        call = read.inst
        call isa LLVM.CallInst && in_copy(copy, read.offset, read.len) && !(call.parent in dead) || continue
        callee = call.called_operand
        callee isa LLVM.Function && LLVM.isintrinsic(callee) || return true
    end
    return false
end

# Whether a part of an argument is copied into the slot.
function holds_copy(uses::SlotUses)::Bool
    for write in uses.writes
        write.copy === nothing || return true
    end
    return false
end

slot_write_offset(write::SlotWrite) = write.offset

# The copy of an argument in the slot that the function can do without: nothing else is written
# there, and each read there is one of the argument alone.
function redundant_copy(uses::SlotUses, dead::Set{LLVM.BasicBlock})::Union{Nothing, ArgumentCopy}
    sort!(uses.writes; by = slot_write_offset)
    seen = Set{ArgumentCopy}()
    for write in uses.writes
        copy = write.copy
        (copy === nothing || copy in seen) && continue
        push!(seen, copy)
        read_by_returning_call(uses, copy, dead) && only_copy(uses, copy) && return copy
    end
    return nothing
end

function only_copy(uses::SlotUses, copy::ArgumentCopy)::Bool
    for write in uses.writes
        overlaps_copy(copy, write.offset, write.len) && write.copy != copy && return false
    end
    for read in uses.reads
        overlaps_copy(copy, read.offset, read.len) && !movable_read(read, uses, copy) && return false
    end
    return true
end

# The address in the argument of what `old` points to in the slot at `offset`.
function argument_address!(B::LLVM.IRBuilder, copy::ArgumentCopy, offset::Int, @nospecialize(old::LLVM.Value))::LLVM.Value
    param = copy.param
    space = param.value_type.addrspace
    T = LLVM.isopaque(old.value_type) ? param.value_type : LLVM.PointerType(old.value_type.element_type, space)
    from = offset - copy.at
    from == 0 && return pointercast!(B, param, T)
    i8 = LLVM.Int8Type()
    bytes = pointercast!(B, param, LLVM.isopaque(T) ? T : LLVM.PointerType(i8, space))
    return pointercast!(B, inbounds_gep!(B, i8, bytes, LLVM.Value[LLVM.ConstantInt(from)]), T)
end

# What metadata says of the memory that is read, not of the value.
const MEMORY_METADATA = ("tbaa", "tbaa.struct", "alias.scope", "noalias", "invariant.group")

# Metadata of a load from an argument that also holds for another load of the same bytes from there.
const ARGUMENT_LOAD_METADATA = (
    "tbaa", "alias.scope", "noalias", "enzyme_type", "enzyme_inactive",
    "enzymejl_byref_BITS_VALUE", "enzymejl_byref_BITS_REF", "enzymejl_byref_MUT_REF",
)

function delete_memory_metadata!(inst::LLVM.Instruction)
    for key in MEMORY_METADATA
        haskey(inst.metadata, key) && delete!(inst.metadata, key)
    end
    return nothing
end

# Give `ld`, which now reads the argument, the metadata of the load that made the copy, if that is
# of the same value. What `ld` had was about the memory of the slot.
function argument_load_metadata!(ld::LLVM.LoadInst, uses::SlotUses, copy::ArgumentCopy, offset::Int)
    delete_memory_metadata!(ld)
    for write in uses.writes
        write.copy == copy && write.offset == offset && write.inst isa LLVM.StoreInst || continue
        from = write.inst.operands[1]::LLVM.LoadInst
        from.value_type == ld.value_type || continue
        for key in ARGUMENT_LOAD_METADATA
            haskey(from.metadata, key) && !haskey(ld.metadata, key) && (ld.metadata[key] = from.metadata[key])
        end
        return nothing
    end
    return nothing
end

# An address in a slot may promise more bytes behind it, or a higher alignment, than the one in the
# argument has. Take that back, on the call and on the function it calls.
function weaken_address_attributes!(attrs, bytes::Int, alignment::Int)
    for (kind, limit) in ((:dereferenceable, bytes), (:dereferenceable_or_null, bytes), (:align, alignment))
        haskey(attrs, kind) || continue
        attr = attrs[kind]
        attr.value > limit || continue
        delete!(attrs, attr)
        limit > 0 && push!(attrs, EnumAttribute(kind, limit))
    end
    return nothing
end

function move_read!(B::LLVM.IRBuilder, read::SlotRead, uses::SlotUses, copy::ArgumentCopy)
    inst = read.inst
    LLVM.position!(B, LLVM.before(inst))
    old = inst isa LLVM.CallInst ? inst.arguments[read.operand] : inst.operands[read.operand]
    address = argument_address!(B, copy, read.offset, old)
    alignment = argument_alignment(uses, copy, read.offset)
    if inst isa LLVM.LoadInst
        inst.operands[1] = address
        inst.alignment > alignment && (inst.alignment = alignment)
        argument_load_metadata!(inst, uses, copy, read.offset)
        return nothing
    end
    callee = inst.called_operand
    if callee isa LLVM.Function && LLVM.isintrinsic(callee)
        # The intrinsic is another one for another address space.
        to, _, len, _ = inst.arguments
        attrs = inst.argument_attributes[1]
        moved = memcpy!(B, to, haskey(attrs, :align) ? Int(attrs[:align].value) : 0, address, alignment, len)
        API.EnzymeCopyMetadata(moved, inst)
        delete_memory_metadata!(moved)
        moved.debug_location = inst.debug_location
        LLVM.erase!(inst)
        return nothing
    end
    bytes = copy.at + copy.size - read.offset
    weaken_address_attributes!(inst.argument_attributes[read.operand], bytes, alignment)
    if callee isa LLVM.Function && read.operand <= length(callee.parameters)
        weaken_address_attributes!(callee.parameter_attributes[read.operand], bytes, alignment)
    end
    delete_memory_metadata!(inst)
    inst.arguments[read.operand] = address
    return nothing
end

# Read from the argument what the function reads from `copy`, and drop the copy. Returns whether
# `slot` held nothing else, and is gone.
function move_copy!(slot::LLVM.AllocaInst, uses::SlotUses, copy::ArgumentCopy)::Bool
    unused = true
    for read in uses.reads
        unused &= in_copy(copy, read.offset, read.len)
    end
    for write in uses.writes
        unused &= write.copy == copy
    end
    @dispose B = LLVM.IRBuilder() begin
        for read in uses.reads
            in_copy(copy, read.offset, read.len) && move_read!(B, read, uses, copy)
        end
    end
    for write in uses.writes
        write.copy == copy || continue
        from = write.inst.operands[1]
        LLVM.erase!(write.inst)
        from isa LLVM.LoadInst && isempty(from.uses) && LLVM.erase!(from)
    end
    if unused
        for lifetime in uses.lifetimes
            LLVM.erase!(lifetime)
        end
    end
    for address in Iterators.reverse(uses.addresses)
        isempty(address.uses) && LLVM.erase!(address)
    end
    unused && LLVM.erase!(slot)
    return unused
end

# Whether Julia passes an immutable by reference to `f`.
function takes_reference(f::LLVM.Function)::Bool
    for param in f.parameters
        referenced_bytes(param) === nothing || return true
    end
    return false
end

# Drop the copies of arguments in the stack slots of `f`. Returns their number.
function read_argument_copies!(f::LLVM.Function, dl::LLVM.DataLayout)::Int
    takes_reference(f) || return 0
    slots = LLVM.AllocaInst[]
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.AllocaInst && push!(slots, inst)
    end
    isempty(slots) && return 0
    dead = nothing
    dropped = 0
    i = 1
    while i <= length(slots)
        slot = slots[i]
        uses = SlotUses(Int(LLVM.API.LLVMABISizeOfType(dl, slot.allocated_type)))
        copy = nothing
        if slot_uses!(uses, slot, 0, dl) && holds_copy(uses)
            dead === nothing && (dead = guaranteed_unreachable(f))
            copy = redundant_copy(uses, dead)
        end
        if copy === nothing
            i += 1
            continue
        end
        move_copy!(slot, uses, copy) && deleteat!(slots, i)
        dropped += 1
        # What was copied on from this slot to another now comes from the argument. This slot may
        # hold a copy of another argument as well.
        i = 1
    end
    return dropped
end

"""
    read_argument_copies!(mod::LLVM.Module)::Int

Before reverse differentiation, let each function read from its arguments what it otherwise reads
from copies of them in its stack slots (see the top of this file). That is done for a copy whose
address goes to a call that can return, if nothing else is written into that part of the slot.
Returns the number of copies dropped. `ReadArgumentCopies[] = false` before a derivative compiles
leaves them.
"""
function read_argument_copies!(mod::LLVM.Module)::Int
    ReadArgumentCopies[] || return 0
    dl = mod.datalayout
    dropped = 0
    for f in mod.functions
        isempty(f.blocks) || (dropped += read_argument_copies!(f, dl))
    end
    return dropped
end
