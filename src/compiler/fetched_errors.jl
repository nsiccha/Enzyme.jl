# Errors that the program fetches with `current_exceptions()` (repair `fetched_exception_reads`).
#
# An error has no derivative, so a number that the program reads from a caught one raises (`check_caught_reads!`). But that only
# follows what a `catch` gets. A helper that fetches the error itself often gets nothing with a derivative. Then no derivative is
# made of it, and that of the number was lost without an error. The checks here are plain code, which runs there, too.

"""
    FetchedErrors

What `check_fetched_reads!` found: the calls that return the list of caught errors, one of them or a part of one, and the
arguments and stack slots that get such a value (`known`), the functions to look at, and where a number is read: the
instructions that read one (`reads`), and the calls of an unknown method with the operands that may hold one (`handed`).
"""
struct FetchedErrors
    known::Set{LLVM.Value}
    todo::Vector{LLVM.Function}
    reads::Set{LLVM.Instruction}
    handed::Set{Tuple{LLVM.CallInst, Int}}
end

# Check each number that the program reads from what `current_exceptions()` returns. Adds the functions with a check to `checked`.
function check_fetched_reads!(mod::LLVM.Module, checked::Set{LLVM.Function})::Nothing
    fetched = FetchedErrors(Set{LLVM.Value}(), LLVM.Function[], Set{LLVM.Instruction}(), Set{Tuple{LLVM.CallInst, Int}}())
    for read in runtime_functions(mod, CAUGHT_STACK_READS), u in read.uses
        isa(u.user, LLVM.CallInst) || continue
        fn = u.user.parent.parent
        returns_exceptions(fn) && note_fetching_calls!(fetched, fn)
    end
    while !isempty(fetched.todo)
        follow_fetched!(fetched, pop!(fetched.todo))
    end
    (isempty(fetched.reads) && isempty(fetched.handed)) && return nothing
    @dispose builder = LLVM.IRBuilder() begin
        for inst in fetched.reads
            position!(builder, LLVM.before(inst))
            call_lost_update_check!(builder, raise_caught_read, LLVM.ConstantInt(LLVM.Int1Type(), 1))
            push!(checked, inst.parent.parent)
        end
        for (call, i) in fetched.handed
            position!(builder, LLVM.before(call))
            call_part_check!(builder, call.arguments[i])
            push!(checked, call.parent.parent)
        end
    end
    return nothing
end

# Note the calls of `fn`, which returns the list of errors or something from it.
function note_fetching_calls!(fetched::FetchedErrors, fn::LLVM.Function)::Nothing
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, fn.parent)
    for call in calls
        call in fetched.known && continue
        caller = call.parent.parent
        for holder in error_holders(call)
            push!(fetched.known, holder)
        end
        # One method of `current_exceptions` calls another.
        returns_exceptions(caller) ? note_fetching_calls!(fetched, caller) : push!(fetched.todo, caller)
    end
    return nothing
end

# Note what `fn` does with the errors that it gets.
function follow_fetched!(fetched::FetchedErrors, fn::LLVM.Function)::Nothing
    dead = guaranteed_unreachable(fn)
    for bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.RetInst)
            !isempty(inst.operands) && holds_pointer(inst.operands[1].value_type) && from_fetched(fetched, inst.operands[1]) &&
                note_fetching_calls!(fetched, fn)
        elseif isa(inst, LLVM.StoreInst)
            slot, _ = constant_field_pointer(inst.operands[2])
            isa(slot, LLVM.Argument) && holds_pointer(inst.operands[1].value_type) && is_result_slot(slot) &&
                from_fetched(fetched, inst.operands[1]) && note_fetching_calls!(fetched, fn)
        elseif reads_number(inst)
            from_fetched(fetched, inst.operands[1]) && !is_number_reported(inst, dead, Set{LLVM.Value}()) && push!(fetched.reads, inst)
        elseif isa(inst, LLVM.CallInst)
            follow_fetched_call!(fetched, inst)
        end
    end
    return nothing
end

# Whether `inst` loads a number, or makes one of the bits that it loaded.
reads_number(@nospecialize(inst::LLVM.Value))::Bool =
    isa(inst, LLVM.LoadInst) ? holds_float(inst.value_type) || moves_number(inst) :
    isa(inst, LLVM.BitCastInst) && is_float_data(inst.value_type) && isa(inst.operands[1].value_type, LLVM.IntegerType)

# Whether the function only compares the number `val`, or hands it to functions that write a text about it. The blocks in `dead`
# never return.
function is_number_reported(@nospecialize(val::LLVM.Value), dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        (user.parent in dead || isa(user, LLVM.FCmpInst)) && continue
        if isa(user, LLVM.StoreInst)
            # Such as the box of a number, which a function of an unknown type gets.
            holder, _ = constant_field_pointer(user.operands[2])
            (is_stack_slot(holder) || is_fresh_object(holder)) && !is_loaded_from(holder) &&
                only_reported(holder, true, dead, Set{LLVM.Value}()) || return false
        elseif isa(user, LLVM.CallInst)
            writes_message(user) || return false
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) ||
                isa(user, LLVM.InsertValueInst) || isa(user, LLVM.ExtractValueInst)
            is_number_reported(user, dead, seen) || return false
        else
            return false
        end
    end
    return true
end

# Whether the function loads something from the memory that `ptr` points into, which may be a number.
function is_loaded_from(@nospecialize(ptr::LLVM.Value))::Bool
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.LoadInst) && !holds_pointer(user.value_type) && return true
        (isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)) &&
            is_loaded_from(user) && return true
    end
    return false
end

function follow_fetched_call!(fetched::FetchedErrors, call::LLVM.CallInst)::Nothing
    (is_inactive_call(call) || writes_message(call)) && return nothing
    if is_block_copy(call)
        from_fetched(fetched, call.arguments[2]) && follow_fetched_copy!(fetched, call)
        return nothing
    end
    operands = rule_dispatch_operands(call)
    if operands !== nothing
        asks_about_object(call) && return nothing
        for i in first(operands):length(call.arguments)
            call.arguments[i].value_type == object_type() && from_fetched(fetched, call.arguments[i]) && push!(fetched.handed, (call, i))
        end
        return nothing
    end
    callee = call.called_operand
    (isa(callee, LLVM.Function) && !isempty(callee.blocks)) || return nothing
    (custom_rule_callee(callee) || returns_exceptions(callee)) && return nothing
    for (i, arg) in enumerate(call.arguments)
        i <= length(callee.parameters) && isa(arg.value_type, LLVM.PointerType) || continue
        param = callee.parameters[i]
        param in fetched.known && continue
        from_fetched(fetched, arg) || holds_only_fetched(fetched, arg) || continue
        push!(fetched.known, param)
        push!(fetched.todo, callee)
    end
    return nothing
end

# Note where `copy` puts a part of a fetched error, such as an immutable error that the function returns.
function follow_fetched_copy!(fetched::FetchedErrors, copy::LLVM.CallInst)::Nothing
    fn = copy.parent.parent
    holder, _ = constant_field_pointer(copy.arguments[1])
    if isa(holder, LLVM.Argument) && is_result_slot(holder)
        note_fetching_calls!(fetched, fn)
    elseif is_stack_slot(holder) || is_fresh_object(holder)
        holder in fetched.known && return nothing
        push!(fetched.known, holder)
        push!(fetched.todo, fn)
    elseif copies_numbers(copy)
        push!(fetched.reads, copy)
    end
    return nothing
end

# Functions that ask for the type or the size of an object, or for a part of it (`PART_FUNCTIONS`). What they return has no
# derivative, or is followed itself.
const ASKING_FUNCTIONS = (length, size, axes, ndims, eltype, isempty, keys, eachindex, typeof, isa, ===, nameof)

# Whether `call` calls one of these by a method that Julia looks up at run time.
function asks_about_object(call::LLVM.CallInst)::Bool
    reads_part(call) && runtime_callee_name(call) != "jl_apply_generic" && return true
    operands = dynamic_call_operands(call)
    operands === nothing && return false
    known, fn = absint(call.arguments[first(operands)], enzyme_context())
    known || return false
    for f in PART_FUNCTIONS
        fn === f && return true
    end
    for f in ASKING_FUNCTIONS
        fn === f && return true
    end
    return false
end

# Whether `call`, which copies memory, may copy numbers.
function copies_numbers(call::LLVM.CallInst)::Bool
    haskey(call.metadata, COPY_WITHOUT_DERIVATIVE) && return false
    parts = listed_parts(call)
    isempty(parts) || return holds_number_at(parts, 0, typemax(Int), false)
    object = pointed_object(call.arguments[2])
    object === nothing && return false
    T = abs_typeof(object, enzyme_context())[2]
    E = isa(T, DataType) ? stored_type(T) : nothing
    return E !== nothing && has_own_number(E)
end

# Whether `arg` is a stack slot into which the function only puts what comes from a fetched error, such as the list itself.
function holds_only_fetched(fetched::FetchedErrors, @nospecialize(arg::LLVM.Value))::Bool
    slot, _ = constant_field_pointer(arg)
    is_stack_slot(slot) || return false
    stored = stored_values(slot, slot.parent.parent.parent.datalayout)
    isempty(stored) && return false
    for (_, _, val) in stored
        from_fetched(fetched, val) || return false
    end
    return true
end

# Whether `val` is the list of errors, one of them or a part of one, or points into that.
function from_fetched(fetched::FetchedErrors, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())::Bool
    val in fetched.known && return true
    val in seen && return false
    push!(seen, val)
    if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
            isa(val, LLVM.ExtractValueInst) || isa(val, LLVM.FreezeInst) || isa(val, LLVM.IntToPtrInst) || isa(val, LLVM.PtrToIntInst)
        return from_fetched(fetched, val.operands[1], seen)
    elseif isa(val, LLVM.LoadInst)
        holder, at = constant_field_pointer(val.operands[1])
        holder in fetched.known && return true
        is_stack_slot(holder) || is_fresh_object(holder) || return from_fetched(fetched, val.operands[1], seen)
        for (offset, _, stored) in stored_values(holder, val.parent.parent.parent.datalayout)
            offset == at && from_fetched(fetched, stored, seen) && return true
        end
    elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        for part in merged_values(val)
            from_fetched(fetched, part, seen) && return true
        end
    elseif isa(val, LLVM.InsertValueInst)
        return from_fetched(fetched, val.operands[2], seen) &&
            (isa(val.operands[1], LLVM.Constant) || from_fetched(fetched, val.operands[1], seen))
    elseif isa(val, LLVM.CallInst)
        return returns_part(fetched, val, seen)
    end
    return false
end

# Whether `call` returns a part or a copy of an object that comes from a fetched error, or points into it.
function returns_part(fetched::FetchedErrors, call::LLVM.CallInst, seen::Set{LLVM.Value})::Bool
    name = called_function_name(call)
    inside = pointer_into(call)
    inside === nothing || return from_fetched(fetched, inside, seen) ||
        name == "julia.gc_loaded" && from_fetched(fetched, call.arguments[1], seen)
    if rule_dispatch_operands(call) !== nothing && !reads_part(call)
        return false
    elseif rule_dispatch_operands(call) !== nothing || name in BUILTIN_CALLS
        asks_about_object(call) || return false
    elseif !(reads_part(call) || name in ARRAY_COPIES || is_address_call(call))
        return false
    end
    for arg in call.arguments
        isa(arg, LLVM.Constant) || !isa(arg.value_type, LLVM.PointerType) || !from_fetched(fetched, arg, seen) || return true
    end
    return false
end

# Call `check_fetched_part` for `part`, of which the code does not know the type.
function call_part_check!(B::LLVM.IRBuilder, part::LLVM.Value)::Nothing
    mod = B.insert_block.parent.parent
    name = "enzymejl_check_fetched_part"
    FT = LLVM.FunctionType(LLVM.VoidType(), [part.value_type])
    if !haskey(mod.functions, name)
        fn = LLVM.Function(mod, name, FT)
        fn.linkage = LLVM.Linkage.Internal
        push!(fn.function_attributes, EnumAttribute(:noinline))
        push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
        @dispose inner = LLVM.IRBuilder() begin
            position!(inner, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            reinsert_gcmarker!(fn, inner)
            emit_apply_generic!(inner, LLVM.Value[unsafe_to_llvm(inner, check_fetched_part), only(fn.parameters)])
            ret!(inner)
        end
    end
    call!(B, FT, mod.functions[name], LLVM.Value[part])
    return nothing
end

# Raise if `part`, which a function gets that is only known now, is a number or an array of numbers that a fetched error held. The
# error itself may go to any function, such as one that logs it.
function check_fetched_part(@nospecialize(part))::Nothing
    T = typeof(part)
    E = stored_type(T)
    (T <: AbstractFloat || E !== nothing && has_own_number(E) || E === nothing && !(T <: Exception) && isbitstype(T) && has_own_number(T)) &&
        raise_caught_read()
    return nothing
end
