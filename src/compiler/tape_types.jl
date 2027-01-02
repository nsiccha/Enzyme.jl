# The types of the values that a derivative reads from its tape, for an outer derivative of it.
#
# libEnzyme notes the type of a value where it reads it from the tape. If only one branch of the reverse pass needs the value, it
# reads it there again, and leaves the type out. An outer derivative takes an integer without a type for a number that has a
# derivative, and its arithmetic has none (`EnzymeNoDerivativeError`): the length of a vector in `insert!(v, length(v), a)` gives
# the address of the new element (repair `repeated_tape_reads`).

"""
    type_repeated_tape_reads!(mod::LLVM.Module)::Nothing

Give each read of a field of a tape in `mod` the type that libEnzyme has noted at another read of the same field. Runs on the
derivative as libEnzyme made it, before the read with the type goes because nothing uses it.
"""
function type_repeated_tape_reads!(mod::LLVM.Module)::Nothing
    for f in mod.functions
        isempty(f.blocks) && continue
        for param in f.parameters
            T = param.value_type
            if T isa Union{LLVM.StructType, LLVM.ArrayType}
                type_repeated_reads!(param)
            elseif T isa LLVM.PointerType
                # A tape in memory is loaded once, at the start.
                for u in param.uses
                    tape = u.user
                    tape isa LLVM.LoadInst && tape.value_type isa Union{LLVM.StructType, LLVM.ArrayType} && type_repeated_reads!(tape)
                end
            end
        end
    end
    return nothing
end

function type_repeated_reads!(@nospecialize(tape::LLVM.Value))::Nothing
    types = Dict{Vector{Cuint}, LLVM.Metadata}()
    untyped = LLVM.ExtractValueInst[]
    for u in tape.uses
        read = u.user
        read isa LLVM.ExtractValueInst || continue
        # A pointer may hold the distance between two addresses, which this read then uses as an integer.
        read.value_type isa LLVM.PointerType && continue
        if haskey(read.metadata, "enzyme_type")
            types[value_indices(read)] = read.metadata["enzyme_type"]
        else
            push!(untyped, read)
        end
    end
    isempty(types) && return nothing
    for read in untyped
        type = get(types, value_indices(read), nothing)
        type === nothing || (read.metadata["enzyme_type"] = type)
    end
    return nothing
end
