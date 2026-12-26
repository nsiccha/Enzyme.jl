# Which values of a function depend on a differentiated argument.
#
# The activity analysis answers another question. It also calls a value constant if nothing that the value goes
# into has a derivative, and whether it does so depends on what it was asked before. But for a number that a
# function stores in an array without a derivative, that is just the case in which the derivative may be lost.

"""
    DerivedValues(fn::LLVM.Function, gutils::GradientUtils)
    DerivedValues(fn::LLVM.Function, given::Vector{Bool})

The values in `fn` that may depend on an argument with a derivative, or on one that `given` marks: the numbers in `numbers`, and the pointers to
memory that may hold such a number. Pointers of which one may lead to the memory of the other are in one group
(`pointer_group`), so what is stored through one of them counts for all. Of an address in the code, only what is
read and stored there directly is followed.
"""
struct DerivedValues
    groups::Dict{LLVM.Value, LLVM.Value}
    numbers::Set{LLVM.Value}
    memory::Set{LLVM.Value}
end

DerivedValues(fn::LLVM.Function, gutils::GradientUtils)::DerivedValues =
    DerivedValues(fn, Bool[!is_constant_value(gutils, param) for param in fn.parameters])
function DerivedValues(fn::LLVM.Function, given::Vector{Bool})::DerivedValues
    derived = DerivedValues(Dict{LLVM.Value, LLVM.Value}(), Set{LLVM.Value}(), Set{LLVM.Value}())
    # The code that puts together an error's message may take any of the arrays.
    dead = may_catch_errors(fn) ? Set{LLVM.BasicBlock}() : guaranteed_unreachable(fn)
    blocks = LLVM.BasicBlock[bb for bb in fn.blocks if !(bb in dead)]
    for bb in blocks, inst in bb.instructions
        isa(inst, LLVM.PtrToIntInst) && join_address!(derived, inst, inst.operands[1])
    end
    # An address that the function gets as an integer (`passes_address`).
    for param in fn.parameters
        isa(param.value_type, LLVM.IntegerType) || continue
        for ptr in pointers_from_address(param)
            join_groups!(derived, param, ptr)
        end
    end
    for bb in blocks, inst in bb.instructions
        join_pointers!(derived, inst)
    end
    for (param, marked) in zip(fn.parameters, given)
        marked && mark_derived!(derived, param)
    end
    again = true
    while again
        again = false
        for bb in blocks, inst in bb.instructions
            again |= follow_derived!(derived, inst)
        end
    end
    return derived
end

may_be_active(derived::DerivedValues, @nospecialize(val::LLVM.Value))::Bool = is_derived(derived, val)

function is_derived(derived::DerivedValues, @nospecialize(val::LLVM.Value))::Bool
    val in derived.numbers && return true
    return is_pointer_like(derived, val) && pointer_group(derived, val) in derived.memory
end

# Which arguments of `call` may depend on one with a derivative, or point to memory that does.
derived_arguments(derived::DerivedValues, call::LLVM.CallInst)::Vector{Bool} =
    Bool[is_derived(derived, stored_place(op)) for op in call.arguments]

# Whether `val` holds a pointer or is an address as an integer.
is_pointer_like(derived::DerivedValues, @nospecialize(val::LLVM.Value))::Bool =
    haskey(derived.groups, val) || holds_pointer(val.value_type)

# The value that stands for all pointers to the memory that `val` points to.
function pointer_group(derived::DerivedValues, @nospecialize(val::LLVM.Value))::LLVM.Value
    groups = derived.groups
    stands = val
    while true
        above = get(groups, stands, stands)
        above == stands && break
        stands = above
    end
    while val != stands
        above = get(groups, val, stands)
        groups[val] = stands
        val = above
    end
    return stands
end

function join_groups!(derived::DerivedValues, @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value))::Nothing
    stands = pointer_group(derived, a)
    derived.groups[stands] = stands
    derived.groups[pointer_group(derived, b)] = stands
    return nothing
end

# Join `val`, an address as an integer, and what is computed from it with `ptr`.
function join_address!(derived::DerivedValues, val::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Nothing
    todo, seen = LLVM.Instruction[val], Set{LLVM.Value}((val,))
    ptr = stored_place(ptr)
    while !isempty(todo)
        address = pop!(todo)
        join_groups!(derived, ptr, address)
        for u in address.uses
            user = u.user
            isa(user, LLVM.Instruction) && isa(user.value_type, LLVM.IntegerType) || continue
            (isa(user, LLVM.ICmpInst) || isa(user, LLVM.CallInst) || isa(user, LLVM.LoadInst) || user in seen) && continue
            push!(seen, user)
            push!(todo, user)
        end
    end
    return nothing
end

# The place that a load or store at `ptr` uses: for an address in the code, the start of the object there.
function stored_place(@nospecialize(ptr::LLVM.Value))::LLVM.Value
    isa(ptr, LLVM.Constant) || return ptr
    base, _ = get_base_and_offset(ptr; inttoptr = true)
    return base
end

# Runtime functions that make an array or its memory. Their arguments are a type and sizes.
const FRESH_MEMORY_CALLS = (
    "jl_alloc_array_1d", "jl_alloc_array_2d", "jl_alloc_array_3d", "jl_new_array",
    "jl_alloc_genericmemory", "jl_alloc_genericmemory_unchecked", "jl_alloc_string",
)

# Whether `call` brings nothing from one of its arguments to another or to its result.
function brings_nothing(call::LLVM.CallInst)::Bool
    is_fresh_object(call) && return true
    nm = called_function_name(call)
    (is_storage_neutral_call(nm) || is_zero_fill(nm) || startswith(nm, "llvm.memset.")) && return true
    return public_runtime_name(nm) in FRESH_MEMORY_CALLS
end

# Whether `call` calls a routine of BLAS or LAPACK that is known to store numbers in some of its arguments, and nothing
# in the others.
function is_blas_call(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    (isa(fn, LLVM.Function) && isempty(fn.blocks) && !isempty(fn.parameters)) || return false
    return blas_operands(call, fn, Int[1]) !== nothing
end

# Join the pointers that `inst` takes with the one it returns, or with the memory that it stores them in.
function join_pointers!(derived::DerivedValues, inst::LLVM.Instruction)::Nothing
    if isa(inst, LLVM.LoadInst)
        is_pointer_like(derived, inst) && join_groups!(derived, stored_place(inst.operands[1]), inst)
        return nothing
    elseif isa(inst, LLVM.StoreInst)
        val = inst.operands[1]
        (isa(val, LLVM.Constant) || !is_pointer_like(derived, val)) ||
            join_groups!(derived, stored_place(inst.operands[2]), val)
        return nothing
    elseif isa(inst, LLVM.CallInst)
        (brings_nothing(inst) || is_blas_call(inst)) && return nothing
        operands = inst.arguments
    elseif isa(inst, LLVM.GetElementPtrInst) || isa(inst, LLVM.BitCastInst) || isa(inst, LLVM.AddrSpaceCastInst)
        # The indices are no addresses.
        from = stored_place(inst.operands[1])
        (is_pointer_like(derived, from) || is_literal_address(from)) && join_groups!(derived, from, inst)
        return nothing
    else
        operands = inst.operands
    end
    one = is_pointer_like(derived, inst) ? inst : nothing
    for op in operands
        # An array in the code that is one of several here is the business of the search for such arrays.
        (isa(op, LLVM.Constant) || !is_pointer_like(derived, op)) && continue
        one === nothing ? (one = op) : join_groups!(derived, one, op)
    end
    return nothing
end

# Mark `val` as derived, or the memory it points to. Whether that is new.
function mark_derived!(derived::DerivedValues, @nospecialize(val::LLVM.Value))::Bool
    marked = is_pointer_like(derived, val) || is_literal_address(val) ? derived.memory : derived.numbers
    marked === derived.memory && (val = pointer_group(derived, val))
    val in marked && return false
    push!(marked, val)
    return true
end

# Mark what `inst` makes of derived values. Whether something is new.
function follow_derived!(derived::DerivedValues, inst::LLVM.Instruction)::Bool
    if isa(inst, LLVM.LoadInst)
        from = pointer_group(derived, stored_place(inst.operands[1]))
        # Not the size of an array.
        return from in derived.memory && (is_pointer_like(derived, inst) || may_load_number(inst)) && mark_derived!(derived, inst)
    elseif isa(inst, LLVM.StoreInst)
        return is_derived(derived, inst.operands[1]) && mark_derived!(derived, stored_place(inst.operands[2]))
    elseif isa(inst, LLVM.CallInst) || isa(inst, LLVM.AtomicRMWInst) || isa(inst, LLVM.AtomicCmpXchgInst)
        isa(inst, LLVM.CallInst) && brings_nothing(inst) && return false
        operands = isa(inst, LLVM.CallInst) ? inst.arguments : inst.operands
        any(Base.Fix1(is_derived, derived), operands) || return false
        found, blas = false, isa(inst, LLVM.CallInst) && is_blas_call(inst)
        for (i, op) in enumerate(operands)
            (isa(op, LLVM.Constant) || !is_pointer_like(derived, op)) && continue
            blas && is_readonly_parameter(inst, inst.called_operand, i) && continue
            found |= mark_derived!(derived, op)
        end
        return (inst.value_type != LLVM.VoidType() && mark_derived!(derived, inst)) || found
    end
    # Sizes, comparisons and rounded numbers have no derivative.
    (inst.value_type == LLVM.VoidType() || isa(inst, LLVM.ICmpInst) || isa(inst, LLVM.FCmpInst)) && return false
    (isa(inst, LLVM.SIToFPInst) || isa(inst, LLVM.UIToFPInst) || isa(inst, LLVM.FPToSIInst) || isa(inst, LLVM.FPToUIInst)) &&
        return false
    return any(Base.Fix1(is_derived, derived), inst.operands) && mark_derived!(derived, inst)
end
