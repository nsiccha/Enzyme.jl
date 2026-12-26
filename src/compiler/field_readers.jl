# Functions that read a field of an object whose type is known only at run time.
#
# The reverse of such a `getfield` adds to the shadow of the object, if the field turns out to hold numbers.
# To libEnzyme the `getfield` only reads pointers, so it is an inactive instruction, whose operands the reverse
# pass does not use. The rules tell it otherwise (`getfield_diffuse`), but it only asks them about the call
# itself. A function like `getindex(t::Tuple, i::Int) = t[i]` around it is inactive as well, and its reverse got
# `nothing` as the shadow of the object.
#
# So a call to such a function is marked as an active instruction before the differentiation, and so is a call to
# what calls it. A function that writes to memory needs no mark: a call to it is active if an argument is.

const FIELD_READER_MARK = "enzyme_active_inst"

const NTH_FIELD_CALLS = ("jl_get_nth_field_checked", "ijl_get_nth_field_checked")
const GETFIELD_CALLS = ("jl_f_getfield", "ijl_f_getfield")
const BUILTIN_CALLS = ("julia.call", "julia.call2")

# Whether `inst` reads a field that may hold numbers and whose rule asks for the shadow of the object.
function reads_active_field(@nospecialize(inst::LLVM.Instruction), enzyme_ctx::EnzymeContext)::Bool
    isa(inst, LLVM.CallInst) || return false
    name = called_function_name(inst)
    ops = inst.arguments
    if name in NTH_FIELD_CALLS
        return field_may_be_active(ops[1], ops[2], true, enzyme_ctx)
    end
    offset = name in GETFIELD_CALLS ? 1 : 2
    if offset == 2
        name in BUILTIN_CALLS || return false
        builtin = ops[1]
        isa(builtin, LLVM.Function) && builtin.name in GETFIELD_CALLS || return false
    end
    # `getfield` throws without an object and a field.
    length(ops) >= offset + 2 || return false
    return field_may_be_active(ops[offset + 1], ops[offset + 2], false, enzyme_ctx)
end

function contains_active_field_read(fn::LLVM.Function, enzyme_ctx::EnzymeContext)::Bool
    for bb in fn.blocks, inst in bb.instructions
        reads_active_field(inst, enzyme_ctx) && return true
    end
    return false
end

# Whether libEnzyme takes a call to `fn` for inactive because `fn` writes to no memory that outlives it. A function
# that is inactive by a rule stays so: the mark would come before that.
function is_inactive_reader(fn::LLVM.Function)::Bool
    attrs = fn.function_attributes
    haskey(attrs, "enzyme_inactive") && return false
    return is_readonly(fn) || haskey(attrs, "enzyme_ReadOnlyOrThrow") || haskey(attrs, "enzyme_LocalReadOnlyOrThrow")
end

"""
    mark_field_readers!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Nothing

Mark the functions in `mod` that only read memory and in which a `getfield` runs whose reverse may need the shadow
of the object, so that the reverse of a call to one of them gets the shadows of its arguments.
"""
function mark_field_readers!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Nothing
    readers = LLVM.Function[]
    for fn in mod.functions
        is_inactive_reader(fn) && contains_active_field_read(fn, enzyme_ctx) && push!(readers, fn)
    end
    marked = Set{LLVM.Function}(readers)
    while !isempty(readers)
        fn = pop!(readers)
        push!(fn.function_attributes, StringAttribute(FIELD_READER_MARK))
        for u in fn.uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == fn || continue
            caller = call.parent.parent
            (caller in marked || !is_inactive_reader(caller)) && continue
            push!(marked, caller)
            push!(readers, caller)
        end
    end
    return nothing
end

# Copies of the marked functions in a derivative keep the mark, which an outer differentiation sets anew.
function strip_field_reader_marks!(mod::LLVM.Module)::Nothing
    for fn in mod.functions
        haskey(fn.function_attributes, FIELD_READER_MARK) && delete!(fn.function_attributes, FIELD_READER_MARK)
    end
    return nothing
end
