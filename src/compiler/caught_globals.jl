# Numbers that code stores in constant memory before it always throws.
#
# libEnzyme refuses to read a number with a derivative from a global array or a `Const` argument, but it does not look at code
# that never reaches a `ret`. So the derivative was lost there without an error if the program caught the exception.
# `exception_edges!` gives such code a path to a `ret`, and then libEnzyme sees the store: it raises if the program reads the
# number later, and not for a log that nothing differentiated reads.

# Whether `inst`, or the function that it calls, stores a number, or an object that may hold one, in a global array.
function stores_in_global(inst::LLVM.Instruction, known::KnownFunctions)::Bool
    if isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function)
        isempty(known_parts!(known, (:global, inst.called_operand, 0, 0))) || return true
    end
    for source in address_sources(shown_addresses(inst, known), known)
        is_global_object(source.value) && !is_empty_memory(source.value) && return true
    end
    return false
end

stores_in_global(fn::LLVM.Function, known::KnownFunctions)::Bool = !isempty(known_parts!(known, (:global, fn, 0, 0)))

# As a part of all arguments, as the store may depend on each of them.
function find_global_stores(known::KnownFunctions, fn::LLVM.Function)::ArgumentParts
    haskey(fn.function_attributes, "enzyme_inactive") && return Tuple{Int, Int}[]
    for bb in fn.blocks, inst in bb.instructions
        stores_in_global(inst, known) && return [(0, ITSELF)]
    end
    return Tuple{Int, Int}[]
end

# The addresses where `inst`, or the function that it calls, may put a number with a derivative or an object that holds one.
function shown_addresses(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Address}
    if isa(inst, Union{LLVM.StoreInst, LLVM.AtomicRMWInst, LLVM.AtomicCmpXchgInst})
        moves_number(inst) || may_show_number(stored_value(inst)) || return Address[]
    elseif isa(inst, LLVM.CallInst)
        callee = inst.called_operand
        isa(callee, LLVM.Function) || return Address[]
        isempty(callee.blocks) || return argument_addresses(inst, known_parts!(known, (:shown, callee, 0, 0)))
        is_block_copy(inst) || known_blas_routine(callee) || return Address[]
    end
    return written_addresses(inst, known)
end

# Whether `value` is a number that is not a constant, or refers to an object that may hold one. A program may note the
# exception that it throws in a global.
function may_show_number(@nospecialize(value::LLVM.Value))::Bool
    isa(value, LLVM.Constant) && return false
    (holds_float(value.value_type) || holds_float_bits(value)) && return true
    isa(value.value_type, LLVM.PointerType) || return false
    legal, T, _ = abs_typeof(value, enzyme_context())
    return legal && !(T <: Exception) && active_reg(T, enzyme_world()) != AnyState
end

# The same for a global array or another object that the function of `inst` has not made. That one may belong to a `Const`
# argument.
function shows_numbers(inst::LLVM.Instruction, known::KnownFunctions)::Bool
    stores_in_global(inst, known) && return true
    for source in address_sources(shown_addresses(inst, known), known)
        isa(source.value, LLVM.Constant) || isa(source.value, LLVM.AllocaInst) || is_made_memory(source.value) || return true
    end
    return false
end

# Whether `val` is in the memory without elements that all empty arrays of a type share. Code that makes an array longer may
# choose between that and a new one, and then copy the elements there.
function is_empty_memory(@nospecialize(val::LLVM.Value))::Bool
    base, _ = get_base_and_offset(val; offsetAllowed = true, inttoptr = true)
    # Code may also store at the address of a number, which is no object.
    isa(base, LLVM.ConstantInt) && !is_known_address(base, enzyme_context()) && return false
    held = isa(base, LLVM.GlobalVariable) ? julia_value_of_slot(base, enzyme_context()) : nothing
    found, object = held === nothing ? absint(base, enzyme_context(), false, true) : (true, something(held))
    return found && is_memory_object(object) && isempty(object)
end

is_global_object(@nospecialize(val::LLVM.Value))::Bool = isa(val, LLVM.GlobalVariable) || isa(val, LLVM.ConstantExpr)
