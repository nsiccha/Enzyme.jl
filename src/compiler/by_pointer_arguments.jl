# Large inline arguments of a derivative that is called by its address.
#
# `enzyme_call` hands its arguments to an `llvmcall`. Passed by value there, an immutable
# record becomes one LLVM aggregate: the caller loads each of its words and stores it again
# into the outgoing stack arguments, two instructions for every eight bytes, on every call
# and also for the fields the derivative never reads. Neither side can leave a field out: the
# derivative is compiled at its first call, long after the code that calls it.
#
# Such an argument goes by pointer instead. `enzyme_call` copies the record into a stack slot
# with one `memcpy` and passes the address of the slot, and the wrapper `create_abi_wrapper`
# builds loads the record from there, where the fields that are not read drop out. The slot is
# a copy because the record is a value: the derivative may write to the memory it came from.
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

# The size in bytes from which an inline argument goes by pointer. The copy and the pointer cost
# as much as passing about eight words by value; from twice that, a pointer costs fewer
# instructions per call, except for some records with references on Julia 1.10.
const BY_POINTER_MIN_SIZE = 128

# Whether `unsafe_store!` stores an immutable that holds references. On Julia 1.12 and 1.13.0
# it copies the destination onto itself instead (`emit_pointerset` in Julia's
# src/intrinsics.cpp passes the pointer to `recombine_value` in place of the value).
const STORES_REFERENCES = !(v"1.12-" <= VERSION < v"1.13.1")

"""
    by_pointer_argument(T)

Whether an argument of type `T` goes by pointer to a derivative with a
[`ByPointerEntry`](@ref): when it is large, passed inline (not boxed), and one
`unsafe_store!` copies it.
"""
function by_pointer_argument(@nospecialize(T::Type))::Bool
    T isa DataType && isconcretetype(T) || return false
    GPUCompiler.deserves_argbox(T) && return false
    sizeof(T) >= BY_POINTER_MIN_SIZE || return false
    return STORES_REFERENCES || Base.datatype_pointerfree(T)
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

# An argument passed by pointer: its type, the expression of its value, and the variables that
# hold the value and its slot.
struct ArgumentSlot
    T::Type
    expr::Union{Expr, Symbol}
    value::Symbol
    slot::Symbol
end

# Add the argument `expr` of type `T` to the types and the expressions of the `llvmcall`.
function push_call_argument!(
        types::Vector{DataType}, ccexprs::Vector{Union{Expr, Symbol}}, slots::Vector{ArgumentSlot},
        by_pointer::Bool, @nospecialize(T::Type), expr::Union{Expr, Symbol},
    )
    if by_pointer && by_pointer_argument(T)
        n = length(slots) + 1
        arg = ArgumentSlot(T, expr, Symbol(:value, n), Symbol(:slot, n))
        push!(slots, arg)
        push!(types, Ptr{Cvoid})
        push!(ccexprs, :(slot_pointer($(arg.slot))))
    else
        push!(types, GPUCompiler.deserves_argbox(T) ? Any : T)
        push!(ccexprs, expr)
    end
    return nothing
end

# `call`, with the slots its arguments point to. The references a record holds are rooted
# through the record, since the garbage collector does not look into the slot.
function with_argument_slots(call::Expr, slots::Vector{ArgumentSlot})
    isempty(slots) && return call
    setup = Expr(:block)
    stores = Expr(:block)
    roots = Symbol[]
    for arg in slots
        push!(setup.args, :($(arg.value) = $(arg.expr)))
        push!(setup.args, :($(arg.slot) = argument_slot($(arg.T))))
        push!(stores.args, :(store_argument!($(arg.slot), $(arg.value))))
        push!(roots, arg.value, arg.slot)
    end
    return quote
        $setup
        GC.@preserve $(roots...) begin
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
@inline function store_argument!(slot::Base.RefValue, value::T) where {T}
    if Enzyme.within_autodiff()
        slot[] = value
    else
        unsafe_store!(Ptr{T}(slot_pointer(slot)), value)
    end
    return nothing
end

# ---- The derivative, `create_abi_wrapper` ----

# Add an argument of type `T`, which is `llvmT` as a value, to the parameters of the wrapper.
# `slots` gets the position and the LLVM type of each one that is a pointer.
function push_wrapper_argument!(
        T_wrapperargs::Vector{LLVMType}, slots::Vector{Tuple{Int, LLVMType}}, by_pointer::Bool,
        @nospecialize(T::Type), llvmT::LLVMType,
    )
    if by_pointer && by_pointer_argument(T)
        push!(T_wrapperargs, convert(LLVMType, Ptr{Cvoid}))
        push!(slots, (length(T_wrapperargs), llvmT))
    else
        push!(T_wrapperargs, llvmT)
    end
    return nothing
end

# Replace each pointer in `params` that `slots` names by the value it points to. `offset` is the
# number of parameters added in front since.
function load_by_pointer_arguments!(
        builder::LLVM.IRBuilder, params::Vector{LLVM.Value}, slots::Vector{Tuple{Int, LLVMType}}, offset::Int
    )
    for (index, llvmT) in slots
        ptr = params[index + offset]
        ptrT = LLVM.PointerType(llvmT)
        ptr = if ptr.value_type isa LLVM.IntegerType
            inttoptr!(builder, ptr, ptrT)
        else
            bitcast!(builder, ptr, ptrT)
        end
        value = load!(builder, llvmT, ptr)
        # A slot is made of words, whatever alignment the record asks for.
        LLVM.alignment!(value, 8)
        params[index + offset] = value
    end
    return nothing
end
