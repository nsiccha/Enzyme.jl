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
# A call with only constant inputs needs no shadow, even if another call of the same function does
# (`mark_constant_field_readers!`).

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

# Julia may box a Const tuple before passing it to a reader that accepts any tuple.
# Reuse the check for a box filled only from constant arguments (`boxed_constant_argument`).
# Before differentiation the proof for its stores and payload copies comes from
# `ConstantFields`.
is_constant_value(cf::ConstantFields, @nospecialize(value::LLVM.Value)) = constant_field_derived(cf, value)
constant_argument_data(cf::ConstantFields, @nospecialize(ptr::LLVM.Value), enzyme_ctx) =
    constant_field_derived(cf, ptr)

# The return slot for a union is an output. The other arguments must all be constant:
# a function that reads one constant object can also read a differentiated one.
function constant_field_reader_call(cf::ConstantFields, fn::LLVM.Function, call::LLVM.CallInst)::Bool
    found = false
    for (i, arg) in enumerate(call.arguments)
        attrs = fn.parameter_attributes[i]
        haskey(attrs, "enzymejl_sret_union_bytes") && continue
        haskey(attrs, "enzyme_inactive") && continue
        (isa(arg, LLVM.ConstantInt) || isa(arg, LLVM.ConstantFP)) && continue
        constant_field_derived(cf, arg) || boxed_constant_argument(cf, arg, call, cf.enzyme_ctx) || return false
        found = true
    end
    # Leave readers with no data argument (e.g. a read from a global) alone.
    return found
end

# libEnzyme checks instruction metadata before the function's `enzyme_active_inst`,
# which otherwise forces even a call on a Const object to propagate derivatives.
# The fact is local to this differentiation and is stripped with the constant field tags.
function mark_constant_field_readers!(cf::ConstantFields)::Nothing
    for fn in cf.reachable
        haskey(fn.function_attributes, FIELD_READER_MARK) || continue
        constant_field_callee(cf, fn) || continue
        for u in fn.uses
            call = u.user::LLVM.CallInst
            in_unreachable(cf, call) && continue
            haskey(call.metadata, "enzyme_inactive") && continue
            constant_field_reader_call(cf, fn, call) || continue
            call.metadata["enzyme_inactive"] = inactive_md(INACTIVE_FROM_ACTIVITY)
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
