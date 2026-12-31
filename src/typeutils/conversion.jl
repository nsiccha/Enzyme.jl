"""
    TapeMemory

What a pointer in a tape points to when its layout is not known: with opaque pointers
(Julia 1.11 and later) that is every pointer of a tape, and with typed pointers one to
bytes, as `memmove` takes it, and the table of a cache's chunks. The first slot of such a table points to elements; where libEnzyme
packs the chunks into one buffer, the slots after it hold offsets.

Such memory may hold values that carry derivatives, so a pointer to it is not constant
(`active_reg_inner`), and its type tree says only that it is a pointer. An outer derivative
of code that hands a tape on relies on both. Called constant, the tape loses its tangent
and a second derivative comes out zero. Typed as pointers to elements in every slot, the
table contradicts the reads the reverse pass itself makes of its offsets.
"""
struct TapeMemory end

# return result and if contains any
function to_tape_type(@nospecialize(Type::LLVM.LLVMType))::Tuple{DataType, Bool}
    if Type isa LLVM.StructType
        tys = DataType[]
        containsAny = false
        syms = Symbol[]
        for (i, e) in enumerate(Type.elements)
            T, sub = to_tape_type(e)
            containsAny |= sub
            push!(tys, T)
            push!(syms, Symbol(i))
        end
        Tup = Tuple{tys...}
        if containsAny
            res = (syms...,)
            return NamedTuple{res, Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.PointerType
        addrspace = Type.addrspace
        if 10 <= addrspace <= 12
            return Any, true
        elseif LLVM.isopaque(Type)
            return Core.LLVMPtr{TapeMemory, Int(addrspace)}, false
        else
            e = Type.element_type
            if e isa LLVM.FunctionType
                return Core.LLVMPtr{Cvoid, Int(addrspace)}, false
            elseif e isa LLVM.PointerType && !(10 <= e.addrspace <= 12)
                # The table of a cache's chunks (see `TapeMemory`)
                return Core.LLVMPtr{TapeMemory, Int(addrspace)}, false
            elseif e isa LLVM.IntegerType && e.width == 8
                # An address as `memmove` takes it, whatever is there
                return Core.LLVMPtr{TapeMemory, Int(addrspace)}, false
            else
                return Core.LLVMPtr{to_tape_type(e)[1], Int(addrspace)}, false
            end
        end
    end
    if Type isa LLVM.ArrayType
        T, sub = to_tape_type(Type.element_type)
        len = Type.length
        Tup = NTuple{len, T}
        if sub
            return NamedTuple{index_names(Int(len)), Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.VectorType
        T, sub = to_tape_type(Type.element_type)
        len = Type.length
        Tup = NTuple{len, Core.VecElement{T}}
        if sub
            return NamedTuple{index_names(Int(len)), Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.IntegerType
        N = Type.width
        if N == 1
            return Bool, false
        elseif N == 8
            return UInt8, false
        elseif N == 16
            return UInt16, false
        elseif N == 32
            return UInt32, false
        elseif N == 64
            return UInt64, false
        elseif N == 128
            return UInt128, false
        elseif N == 256
            return UInt256, false
        elseif N == 512
            return UInt512, false
        elseif N == 1024
            return UInt1024, false
        elseif N == 2048
            return UInt2048, false
        else
            error("Can't construct tape type for integer of width $N")
        end
    end
    if Type isa LLVM.HalfType
        return Float16, false
    end
    @static if isdefined(Core, :BFloat16)
        if Type isa LLVM.BFloatType
            return Core.BFloat16, false
        end
    end
    if Type isa LLVM.FloatType
        return Float32, false
    end
    if Type isa LLVM.DoubleType
        return Float64, false
    end
    if Type isa LLVM.FP128Type
        return Float128, false
    end
    error("Can't construct tape type for $(string(Type))")
end

function tape_type(@nospecialize(LLVMType::LLVM.LLVMType))::DataType
    TT, isAny = to_tape_type(LLVMType)
    if isAny
        return AnonymousStruct(Tuple{Any})
    end
    return TT
end

from_tape_type(::Type{T}) where {T <: AbstractFloat} = convert(LLVMType, T)
from_tape_type(::Type{T}) where {T <: Integer} = convert(LLVMType, T)
from_tape_type(::Type{NTuple{Size, T}}) where {Size, T} =
    LLVM.ArrayType(from_tape_type(T), Size)
from_tape_type(::Type{Core.VecElement{T}}) where {T} = from_tape_type(T)
from_tape_type(::Type{NTuple{Size, Core.VecElement{T}}}) where {Size, T} =
    LLVM.VectorType(from_tape_type(T), Size)
from_tape_type(::Type{Core.LLVMPtr{T, Addr}}) where {T, Addr} =
    LLVM.PointerType(from_tape_type(UInt8), Addr)
# from_tape_type(::Type{Core.LLVMPtr{T, Addr}}, ctx) where {T, Addr} = LLVM.PointerType(from_tape_type(T, ctx), Addr)
from_tape_type(::Type{Any}) = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
function from_tape_type(::Type{NamedTuple{A, B}}) where {A, B}
    return from_tape_type(B)
end
function from_tape_type(::Type{B}) where {B <: Tuple}
    ar = LLVM.LLVMType[from_tape_type(b) for b in B.parameters]
    if length(B.parameters) >= 1 && all(ar[1] == b for b in ar)
        return LLVM.ArrayType(ar[1], length(B.parameters))
    else
        return LLVM.StructType(LLVM.LLVMType[from_tape_type(b) for b in B.parameters])
    end
end
