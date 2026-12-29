# LLVM 15 has typed pointers. There, the address of a struct as an `i8*` can become the address of its first field, if that is
# an `i8`: a `Bool` or an `Int8`. For a field address, libEnzyme's type analysis keeps the types of that field alone. A copy of
# the whole struct to or from it then moved all bytes as one integer, and the derivatives of the numbers in it got lost.

# How many bytes one instruction reads or writes at most at `ptr`, or at the same address with another pointer type.
function accessed_bytes(@nospecialize(ptr::LLVM.Value), dl::LLVM.DataLayout)::Int
    bytes = 0
    for use in ptr.uses
        user = use.user
        if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst
            bytes = max(bytes, accessed_bytes(user, dl))
        elseif user isa LLVM.LoadInst
            bytes = max(bytes, Int(LLVM.storage_size(dl, user.value_type)))
        elseif user isa LLVM.StoreInst
            user.operands[2] == ptr && (bytes = max(bytes, Int(LLVM.storage_size(dl, user.operands[1].value_type))))
        elseif user isa LLVM.CallInst
            callee = user.called_operand
            callee isa LLVM.Function || continue
            startswith(callee.name, "llvm.memcpy.") || startswith(callee.name, "llvm.memmove.") || continue
            len = user.operands[3]
            bytes = max(bytes, len isa LLVM.ConstantInt ? convert(Int, len) : typemax(Int))
        end
    end
    return bytes
end

# Whether type analysis keeps too few types for what the program reads or writes at `address`.
function is_narrow_address(address::LLVM.GetElementPtrInst, dl::LLVM.DataLayout)::Bool
    # With one index, or with a first one that is not zero, the analysis keeps all types from the address on.
    length(address.operands) > 2 || return false
    first_index = address.operands[2]
    first_index isa LLVM.ConstantInt && convert(Int, first_index) == 0 || return false
    return accessed_bytes(address, dl) > Int(LLVM.storage_size(dl, address.value_type.element_type))
end

# The same address without the fields, or `nothing` if its distance from the start of the object is not known. A variable index
# is one of an array in the object. It can stay if only zeros follow.
function whole_address!(B::LLVM.IRBuilder, address::LLVM.GetElementPtrInst)
    base = address.operands[1]
    offset = constant_gep_offset(address)
    if offset === nothing
        last = length(address.operands)
        while last > 3
            index = address.operands[last]
            index isa LLVM.ConstantInt && convert(Int, index) == 0 || break
            last -= 1
        end
        last == length(address.operands) && return nothing
        element = inbounds_gep!(B, base.value_type.element_type, base, LLVM.Value[address.operands[i] for i in 2:last])
        return bitcast!(B, element, address.value_type)
    end
    byte = LLVM.Int8Type()
    bytes = bitcast!(B, base, LLVM.PointerType(byte, base.value_type.addrspace))
    if offset != 0
        bytes = inbounds_gep!(B, byte, bytes, LLVM.Value[LLVM.ConstantInt(Int64(offset))])
    end
    return bytes.value_type == address.value_type ? bytes : bitcast!(B, bytes, address.value_type)
end

"""
    address_whole_copies!(mod::LLVM.Module)::Int

On Julia 1.10, replace each address of a field where the program reads or writes more bytes than that
field has by the same address without the field, so that type analysis knows the types of all bytes.
Return how many addresses changed.
"""
function address_whole_copies!(mod::LLVM.Module)::Int
    changed = 0
    @static if VERSION < v"1.11-"
        dl = mod.datalayout
        for f in mod.functions, bb in f.blocks, inst in collect(bb.instructions)
            inst isa LLVM.GetElementPtrInst && is_narrow_address(inst, dl) || continue
            B = LLVM.IRBuilder()
            position!(B, LLVM.before(inst))
            address = whole_address!(B, inst)
            dispose(B)
            address === nothing && continue
            LLVM.replace_uses!(inst, address)
            LLVM.erase!(inst)
            changed += 1
        end
    end
    return changed
end
