# Large inline arguments of a derivative that is called by its address.
#
# `enzyme_call` hands its arguments to an `llvmcall`. Passed by value there, an immutable
# record becomes one LLVM aggregate: the caller loads each of its words and stores it again
# into the outgoing stack arguments, two instructions for every eight bytes, on every call
# and also for the fields the derivative never reads. Neither side can leave a field out: the
# derivative is compiled at its first call, long after the code that calls it.
#
# Such an argument goes by pointer instead. `enzyme_call` copies the record into a stack slot,
# whole fields at a time, and passes the address of the slot, and the wrapper `create_abi_wrapper`
# builds loads the record from there, where the fields that are not read drop out. The slot is
# a copy because the record is a value: the derivative may write to the memory it came from.
#
# The references a record holds are passed beside the slot, each as an argument of its own. The
# garbage collector does not look into a slot, but it does keep the arguments of a call alive.
# Each reference then costs what it costs by value. Loaded from the slot it would cost more on
# every call: the derivative would root it once more, in a GC frame of its own.
#
# Both sides must agree. The job says whether its derivative takes arguments this way
# (`EnzymeCompilerParams.byPointerArguments`), the thunk says it in the type of its entry
# point (`ByPointerEntry`), and `by_pointer_argument` says which arguments do.

"""
    ByPointerArguments

What the entry point of a derivative that takes its large inline arguments by pointer points
to, as a type: the thunk of such a derivative holds a `Ptr{ByPointerArguments}`
([`ByPointerEntry`](@ref)), that of any other a `Ptr{Cvoid}`.
"""
struct ByPointerArguments end

"""
    ByPointerEntry

The address of a derivative that takes its large inline arguments by pointer.
"""
const ByPointerEntry = Ptr{ByPointerArguments}

# The size in bytes from which an inline argument goes by pointer, without the references it
# holds. The copy and the pointer cost as much as passing about eight words by value; from twice
# that, a pointer costs fewer instructions per call.
const BY_POINTER_MIN_SIZE = 128

# Whether `unsafe_store!` stores an immutable that holds references. On Julia 1.12 and 1.13.0
# it copies the destination onto itself instead (`emit_pointerset` in Julia's
# src/intrinsics.cpp passes the pointer to `recombine_value` in place of the value).
const STORES_REFERENCES = !(v"1.12-" <= VERSION < v"1.13.1")

"""
    by_pointer_argument(T)

Whether an argument of type `T` goes by pointer to a derivative with a
[`ByPointerEntry`](@ref): when it is large, passed inline (not boxed), and `unsafe_store!`
copies it. The references it holds do not count towards its size, since they are passed by value
in either case.
"""
function by_pointer_argument(@nospecialize(T::Type))::Bool
    T isa DataType && isconcretetype(T) || return false
    GPUCompiler.deserves_argbox(T) && return false
    references = datatype_npointers(T)
    Core.sizeof(T) - references * sizeof(Ptr{Cvoid}) >= BY_POINTER_MIN_SIZE || return false
    return STORES_REFERENCES || references == 0
end

"""
    takes_arguments_by_pointer(ABI, FA, TT, width)

Whether the derivative for the annotated function `FA` and arguments `TT` is to take
arguments by pointer: when it has one that [`by_pointer_argument`](@ref) names and is called
by its address.

The code of the inner derivative of a nested one becomes part of the outer one's, which
differentiates it: there the arguments stay values, and no slot stands between them.
"""
function takes_arguments_by_pointer(
        @nospecialize(ABI::Type), @nospecialize(FA::Type), @nospecialize(TT::Type), width::Int
    )::Bool
    ABI <: FFIABI || return false
    Interpreter.in_enzyme_inference() && return false
    takes_argument_by_pointer(FA, width) && return true
    for T in TT.parameters
        takes_argument_by_pointer(T, width) && return true
    end
    return false
end

function takes_argument_by_pointer(@nospecialize(A::Type), width::Int)::Bool
    T = eltype(A)
    by_pointer_argument(T) && return true
    A <: Union{BatchDuplicated, BatchDuplicatedNoNeed} || return false
    return by_pointer_argument(shadow_argument_type(A, T, width))
end

# The type the shadow of an argument annotated `A`, whose value is a `T`, is passed as. A batch
# passes a tuple, also a batch of one, and `by_pointer_argument` need not say the same of a
# tuple and of what it holds: the tuple of one reference is inline.
function shadow_argument_type(@nospecialize(A::Type), @nospecialize(T::Type), width::Int)
    width == 1 && !(A <: Union{BatchDuplicated, BatchDuplicatedNoNeed}) && return T
    return NTuple{width, T}
end

# The type a thunk of `job` holds the address of its derivative as.
entry_type(@nospecialize(job::CompilerJob), @nospecialize(PT::Type)) =
    PT === Ptr{Cvoid} && job.config.params.byPointerArguments ? ByPointerEntry : PT

# ---- The caller, `enzyme_call` ----

# An argument passed by pointer: its type, the expression of its value, the variables that hold
# the value and its slot, and the position of the pointer among the arguments of the `llvmcall`.
# The value comes after the pointer there if it holds references (`pass_references!`).
struct ArgumentSlot
    T::Type
    expr::Union{Expr, Symbol}
    value::Symbol
    slot::Symbol
    index::Int
end

# Add the argument `expr` of type `T` to the types and the expressions of the `llvmcall`.
function push_call_argument!(
        types::Vector{DataType}, ccexprs::Vector{Union{Expr, Symbol}}, slots::Vector{ArgumentSlot},
        by_pointer::Bool, @nospecialize(T::Type), expr::Union{Expr, Symbol},
    )
    if by_pointer && by_pointer_argument(T)
        n = length(slots) + 1
        arg = ArgumentSlot(T, expr, Symbol(:value, n), Symbol(:slot, n), length(types) + 1)
        push!(slots, arg)
        push!(types, Ptr{Cvoid})
        push!(ccexprs, :(slot_pointer($(arg.slot))))
        if datatype_npointers(T) != 0
            push!(types, T)
            push!(ccexprs, arg.value)
        end
    else
        push!(types, GPUCompiler.deserves_argbox(T) ? Any : T)
        push!(ccexprs, expr)
    end
    return nothing
end

# In `params`, the parameters of the `llvmcall`, replace the value of each record in `slots` that
# holds references by those references. The derivative loads the rest from the slot.
function pass_references!(builder::LLVM.IRBuilder, params::Vector{LLVM.Value}, slots::Vector{ArgumentSlot})
    for arg in Iterators.reverse(slots)
        datatype_npointers(arg.T) == 0 && continue
        references = LLVM.Value[]
        push_references!(builder, references, params[arg.index + 1])
        splice!(params, arg.index + 1, references)
    end
    return nothing
end

# Add the references that `value` holds to `references`, in the order of its fields.
function push_references!(builder::LLVM.IRBuilder, references::Vector{LLVM.Value}, value::LLVM.Value)
    T = value.value_type
    any_jltypes(T) || return nothing
    if T isa LLVM.PointerType
        push!(references, value)
    else
        for i in 1:(nfields(T)::Int)
            any_jltypes(field_type(T, i)) || continue
            push_references!(builder, references, extract_value!(builder, value, i - 1))
        end
    end
    return nothing
end

field_type(T::LLVM.StructType, i::Int) = T.elements[i]
field_type(T::LLVM.ArrayType, ::Int) = T.element_type

# `call`, with the slots its arguments point to.
function with_argument_slots(call::Expr, slots::Vector{ArgumentSlot})
    isempty(slots) && return call
    setup = Expr(:block)
    stores = Expr(:block)
    names = Symbol[]
    for arg in slots
        push!(setup.args, :($(arg.value) = $(arg.expr)))
        push!(setup.args, :($(arg.slot) = argument_slot($(arg.T))))
        push!(stores.args, store_argument(arg))
        push!(names, arg.slot)
    end
    return quote
        $setup
        GC.@preserve $(names...) begin
            $stores
            $call
        end
    end
end

# The slot holds plain words whatever `T` is, so that Julia can put it on the stack: it does not
# move an object with references there. Enzyme takes such a slot for integers without a
# derivative, so code that an outer derivative differentiates has a slot of the record's type.
@inline argument_slot(::Type{T}) where {T} =
    Enzyme.within_autodiff() ? Ref{T}() : Ref{NTuple{(sizeof(T) + 7) >> 3, UInt64}}()
@inline slot_pointer(slot::Base.RefValue) = Ptr{Cvoid}(pointer_from_objref(slot))
@inline store_argument!(slot::Base.RefValue, value, offset::Int = 0) =
    unsafe_store!(Ptr{typeof(value)}(slot_pointer(slot) + offset), value)

# The expression that copies a record into its slot, except for its references: nothing loads those
# from there, and Julia roots a reference once more where it is stored to the stack.
function store_argument(arg::ArgumentSlot)
    stores = Any[]
    if datatype_npointers(arg.T) == 0 || !store_plain_fields!(stores, arg.T, arg.value, arg.slot, 0)
        stores = Any[:(store_argument!($(arg.slot), $(arg.value)))]
    end
    return quote
        if Enzyme.within_autodiff()
            $(arg.slot)[] = $(arg.value)
        else
            $(stores...)
        end
    end
end

# Add to `stores` a copy of each field without references of `value`, a `T` that is `offset` bytes
# into the record. `false` if there is a field that has to be copied with the record around it: which
# member of a union a field holds is not part of the field's value.
function store_plain_fields!(
        stores::Vector{Any}, @nospecialize(T::DataType), value::Union{Expr, Symbol}, slot::Symbol, offset::Int
    )::Bool
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        Base.allocatedinline(F) || continue
        F isa DataType || return false
        Core.sizeof(F) == 0 && continue
        field = :(getfield($value, $i))
        at = offset + Int(fieldoffset(T, i))
        if datatype_npointers(F) == 0
            push!(stores, :(store_argument!($slot, $field, $at)))
        else
            store_plain_fields!(stores, F, field, slot, at) || return false
        end
    end
    return true
end

# ---- The derivative, `create_abi_wrapper` ----

# Add an argument of type `T`, which is `llvmT` as a value, to the parameters of the wrapper.
# `slots` gets the position and the LLVM type of each one that is a pointer. The references that
# the value holds are the parameters after the pointer.
function push_wrapper_argument!(
        T_wrapperargs::Vector{LLVMType}, slots::Vector{Tuple{Int, LLVMType}}, by_pointer::Bool,
        @nospecialize(T::Type), llvmT::LLVMType,
    )
    if by_pointer && by_pointer_argument(T)
        push!(T_wrapperargs, convert(LLVMType, Ptr{Cvoid}))
        push!(slots, (length(T_wrapperargs), llvmT))
        push_reference_types!(T_wrapperargs, llvmT)
    else
        push!(T_wrapperargs, llvmT)
    end
    return nothing
end

# Add the type of each reference that a value of type `T` holds, in the order of its fields.
function push_reference_types!(types::Vector{LLVMType}, @nospecialize(T::LLVMType))
    any_jltypes(T) || return nothing
    if T isa LLVM.PointerType
        push!(types, T)
    else
        for i in 1:(nfields(T)::Int)
            push_reference_types!(types, field_type(T, i))
        end
    end
    return nothing
end

# Replace each pointer in `params` that `slots` names, and the references after it, by the value
# they stand for. `offset` is the number of parameters added in front since.
function load_by_pointer_arguments!(
        builder::LLVM.IRBuilder, dl::LLVM.DataLayout, params::Vector{LLVM.Value},
        slots::Vector{Tuple{Int, LLVMType}}, offset::Int
    )
    for (index, llvmT) in Iterators.reverse(slots)
        first = index + offset
        last = first + CountTrackedPointers(llvmT).count
        ptr = params[first]
        ptrT = LLVM.PointerType(llvmT)
        ptr = ptr.value_type isa LLVM.IntegerType ? inttoptr!(builder, ptr, ptrT) : bitcast!(builder, ptr, ptrT)
        references = params[(first + 1):last]
        value = load_from_slot!(builder, dl, llvmT, ptr, 0, references)
        @assert isempty(references)
        splice!(params, first:last, (value,))
    end
    return nothing
end

# The value of type `T` at `ptr`, `offset` bytes into a slot. Each reference it holds is the next
# of `references`, which loses it, and is not loaded.
function load_from_slot!(
        builder::LLVM.IRBuilder, dl::LLVM.DataLayout, @nospecialize(T::LLVMType), ptr::LLVM.Value,
        offset::Int, references::Vector{LLVM.Value}
    )
    if !any_jltypes(T)
        value = load!(builder, T, ptr)
        # A slot is made of words, whatever alignment the record asks for.
        LLVM.alignment!(value, 1 << min(3, trailing_zeros(offset)))
        return value
    end
    T isa LLVM.PointerType && return popfirst!(references)
    value = LLVM.UndefValue(T)
    for i in 1:(nfields(T)::Int)
        F = field_type(T, i)
        at = T isa LLVM.StructType ? LLVM.offsetof(dl, T, i) : (i - 1) * LLVM.abi_size(dl, F)
        field = inbounds_gep!(
            builder, T, ptr, LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(i - 1))]
        )
        part = load_from_slot!(builder, dl, F, field, offset + at, references)
        value = insert_value!(builder, value, part, i - 1)
    end
    return value
end
