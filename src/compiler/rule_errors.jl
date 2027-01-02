# Errors that the function of a custom rule catches (repair `rule_caught_errors`).
#
# An error can hold an array of the function that threw it, as a `BoundsError` does. What leads to a throw is not
# differentiated, so the checks of `Const` data skip it. But a `catch` block in the function gets the array back from
# the error, and can write to it. No derivative is made of the body of a function with a custom rule, so nothing else
# looks at such a write there (`mark_caught_error_stores!` checks those of the other functions): the rule got the
# array as `Const`, and the derivative of what was written was lost without an error.

"""
    RuleError

The error that a `try` in the code of a custom rule catches, if the program reads it: the blocks of the `try`
(`handler_depths`), or `nothing` if they are not known, the blocks of the function that never return, and the calls
that read the error.
"""
struct RuleError
    fn::LLVM.Function
    blocks::Union{Nothing, Dict{LLVM.BasicBlock, Int}}
    dead::Set{LLVM.BasicBlock}
    reads::Vector{LLVM.CallInst}
end

# The errors that `fn` catches and reads, if it is or may run in a function with a custom rule. With `dispatches`, a call
# that Julia resolves at run time counts as a read (`error_readers`).
function rule_errors(fn::LLVM.Function, dispatches::Bool = false)::Vector{RuleError}
    errors = RuleError[]
    enters = LLVM.CallInst[]
    # Most programs have no handler at all.
    for enter in handler_entries(fn.parent)
        enter.parent.parent == fn && push!(enters, enter)
    end
    (isempty(enters) || !may_run_in_rule(fn)) && return errors
    reads = error_reads(fn, error_readers(fn.parent, dispatches), dispatches)
    isempty(reads) && return errors
    dead = guaranteed_unreachable(fn)
    regions = map(try_region, enters)
    handlers = LLVM.BasicBlock[]
    depths = Dict{LLVM.BasicBlock, Int}[]
    for region in regions
        region === nothing && continue
        push!(handlers, region.handler)
        push!(depths, handler_depths(region))
    end
    @dispose tree = LLVM.DomTree(fn) begin
        at = 0
        for region in regions
            if region === nothing
                push!(errors, RuleError(fn, nothing, dead, reads))
                continue
            end
            at += 1
            handled = calls_while_handled(tree, region.handler, handlers, depths)
            own = LLVM.CallInst[]
            for read in reads
                # A function that `read` calls may read all errors that are being handled, and not only the latest.
                direct = called_function_name(read) in CAUGHT_EXCEPTION_READS && !(called_function_name(read) in CAUGHT_STACK_READS)
                (direct ? is_read_of(tree, read, region.handler, handlers) : read in handled) && push!(own, read)
            end
            isempty(own) || push!(errors, RuleError(fn, depths[at], dead, own))
        end
    end
    return errors
end

# The calls that may run while the error which the `catch` block `handler` got is being handled: until the program drops it at the
# end of that `catch`. If another error is thrown there, the `catch` which gets that one still has both. `handlers` are
# the `catch` blocks of the function, and `depths` the blocks of each `try` (`handler_depths`).
function calls_while_handled(
        tree::LLVM.DomTree, handler::LLVM.BasicBlock, handlers::Vector{LLVM.BasicBlock},
        depths::Vector{Dict{LLVM.BasicBlock, Int}},
    )::Set{LLVM.CallInst}
    left = Set{LLVM.BasicBlock}()
    calls, leaves = calls_before_drop(tree, handler, handlers, depths, left)
    # Which state a merged one is depends on the blocks that lead to it while the error is being handled.
    while !issubset(leaves, left)
        union!(left, leaves)
        calls, leaves = calls_before_drop(tree, handler, handlers, depths, left)
    end
    return calls
end

# What `calls_while_handled` finds if only the blocks in `left` are left with the error still being handled, and the
# blocks for which that is so then.
function calls_before_drop(
        tree::LLVM.DomTree, handler::LLVM.BasicBlock, handlers::Vector{LLVM.BasicBlock},
        depths::Vector{Dict{LLVM.BasicBlock, Int}}, left::Set{LLVM.BasicBlock},
    )::Tuple{Set{LLVM.CallInst}, Set{LLVM.BasicBlock}}
    calls = Set{LLVM.CallInst}()
    leaves = Set{LLVM.BasicBlock}()
    seen = Set{LLVM.BasicBlock}((handler,))
    todo = LLVM.BasicBlock[handler]
    while !isempty(todo)
        bb = pop!(todo)
        dropped = false
        for inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            dropped = drops_error(tree, inst, handler, left)
            dropped && break
            push!(calls, inst)
        end
        dropped || push!(leaves, bb)
        next = dropped ? LLVM.BasicBlock[] : collect(LLVM.BasicBlock, bb.terminator.successors)
        for (other, blocks) in zip(handlers, depths)
            haskey(blocks, bb) && push!(next, other)
        end
        for other in next
            other in seen && continue
            push!(seen, other)
            push!(todo, other)
        end
    end
    return calls, leaves
end

# Whether `call` drops the error that the `catch` block `handler` got. The end of a `catch` inside that one only drops its own.
function drops_error(tree::LLVM.DomTree, call::LLVM.CallInst, handler::LLVM.BasicBlock, left::Set{LLVM.BasicBlock})::Bool
    called_function_name(call) in DROPS_CAUGHT_EXCEPTIONS || return false
    return from_before(tree, last(call.arguments), handler, left, Set{LLVM.Value}())
end

# Whether `state`, which `jl_excstack_state` returned, is from before `handler` got its error. Where LLVM copied the head of a
# loop, it is merged from several, and those from a block that is not in `left` are from before, too.
function from_before(
        tree::LLVM.DomTree, @nospecialize(state::LLVM.Value), handler::LLVM.BasicBlock, left::Set{LLVM.BasicBlock},
        seen::Set{LLVM.Value},
    )::Bool
    isa(state, LLVM.CallInst) && return !LLVM.dominates(tree, handler, state.parent)
    isa(state, LLVM.PHIInst) || return false
    state in seen && return true
    push!(seen, state)
    for (part, bb) in state.incoming
        bb in left && !from_before(tree, part, handler, left, seen) && return false
    end
    return true
end

# The calls of `fn` that may run while an error is being handled that `fn` caught.
function calls_in_catches(fn::LLVM.Function)::Set{LLVM.CallInst}
    calls = Set{LLVM.CallInst}()
    catches_exceptions(fn) || return calls
    handlers = LLVM.BasicBlock[]
    depths = Dict{LLVM.BasicBlock, Int}[]
    for enter in handler_entries(fn.parent)
        region = enter.parent.parent == fn ? try_region(enter) : nothing
        region === nothing && continue
        push!(handlers, region.handler)
        push!(depths, handler_depths(region))
    end
    @dispose tree = LLVM.DomTree(fn) begin
        for handler in handlers
            union!(calls, calls_while_handled(tree, handler, handlers, depths))
        end
    end
    return calls
end

# Whether `fn` may run while an error is being handled that a function which calls it caught.
function runs_in_catch(fn::LLVM.Function, seen::Set{LLVM.Function})::Bool
    fn in seen && return false
    push!(seen, fn)
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, fn.parent)
    for call in calls
        caller = call.parent.parent
        (call in calls_in_catches(caller) || runs_in_catch(caller, seen)) && return true
    end
    return false
end

# Whether `read` may read the error that the `catch` block `handler` gets: it is in that block, or in none of `handlers`.
function is_read_of(
        tree::LLVM.DomTree, read::LLVM.CallInst, handler::LLVM.BasicBlock, handlers::Vector{LLVM.BasicBlock},
    )::Bool
    LLVM.dominates(tree, handler, read.parent) && return true
    for other in handlers
        LLVM.dominates(tree, other, read.parent) && return false
    end
    return true
end

# The runtime functions that read all errors which are being handled, as `current_exceptions()` does.
const CAUGHT_STACK_READS = ("jl_get_excstack", "ijl_get_excstack")

# The functions of `mod` that read an error which their caller caught: they read an error outside of a `catch`, or all errors
# anywhere, or call such a function there. With `dispatches`, this includes those that may do so through a call that Julia
# resolves at run time. What Julia's own functions call is not meant to read errors.
function error_readers(mod::LLVM.Module, dispatches::Bool = false)::Set{LLVM.Function}
    readers = stack_readers(mod)
    add_error_readers!(readers, runtime_functions(mod, CAUGHT_EXCEPTION_READS), false)
    dispatches || return readers
    callers = LLVM.Function[]
    for called in runtime_functions(mod, BUILTIN_CALLS), u in called.uses
        call = u.user
        may_read_error(call) || continue
        caller = call.parent.parent
        # The method may read all errors, so a call in a `catch` counts, too.
        is_user_method(caller) && !(caller in readers || caller in callers) && push!(callers, caller)
    end
    union!(readers, callers)
    add_error_readers!(readers, callers, true)
    return readers
end

# Those that read all errors that are being handled, also those of their callers.
function stack_readers(mod::LLVM.Module)::Set{LLVM.Function}
    readers = Set{LLVM.Function}()
    add_error_readers!(readers, runtime_functions(mod, CAUGHT_STACK_READS), true)
    return readers
end

function runtime_functions(mod::LLVM.Module, names)::Vector{LLVM.Function}
    found = LLVM.Function[]
    for name in names
        haskey(mod.functions, name) && push!(found, mod.functions[name])
    end
    return found
end

# Add the functions that call one of `reads`, or a function that does. With `all_errors`, these read all errors, so that a
# call in a `catch` counts, too.
function add_error_readers!(readers::Set{LLVM.Function}, reads::Vector{LLVM.Function}, all_errors::Bool)::Nothing
    todo = copy(reads)
    while !isempty(todo)
        read = pop!(todo)
        for u in read.uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == read || continue
            caller = call.parent.parent
            (caller in readers || !all_errors && in_catch(caller, call)) && continue
            push!(readers, caller)
            push!(todo, caller)
        end
    end
    return nothing
end

# Whether `call` is one that Julia resolves at run time, whose method may read an error.
function may_read_error(@nospecialize(call::LLVM.Value))::Bool
    operands = rule_dispatch_operands(call)
    (operands === nothing || last(operands) !== nothing || is_inactive_call(call) || writes_message(call)) && return false
    for i in first(operands):length(call.arguments)
        may_call_user_code(call.arguments[i], i == first(operands)) && return true
    end
    return false
end

# Whether `val`, an operand of such a call, is a function that is not one of Julia's own. The one that is called (`called`) may
# also be any other object, or not be known.
function may_call_user_code(@nospecialize(val::LLVM.Value), called::Bool)::Bool
    known, object = absint(val, enzyme_context())
    if known
        object = unbind(object)
        called || isa(object, Function) || return false
        return !(Base.moduleroot(parentmodule(typeof(object))) in (Base, Core))
    end
    T = abs_typeof(val, enzyme_context())[2]
    return T === nothing ? called : called || T <: Function
end

# Whether `fn` is compiled from a method, and that is not one of Julia's own. Enzyme adds functions without a method, such as the
# one that raises an error which a `try` has hidden.
function is_user_method(fn::LLVM.Function)::Bool
    mi, _ = enzyme_custom_extract_mi(fn, false)
    return isa(mi, Core.MethodInstance) && isa(mi.def, Method) && !(Base.moduleroot(mi.def.module) in (Base, Core))
end

# Whether `read` is in a `catch` of `fn`, and so reads an error that `fn` caught itself. `current_exceptions()` also gives
# those that its callers caught, which does not count here.
function in_catch(fn::LLVM.Function, read::LLVM.CallInst)::Bool
    catches_exceptions(fn) || return false
    found = false
    @dispose tree = LLVM.DomTree(fn) begin
        for enter in handler_entries(fn.parent)
            enter.parent.parent == fn || continue
            region = try_region(enter)
            found |= region !== nothing && LLVM.dominates(tree, region.handler, read.parent)
        end
    end
    return found
end

# The calls in `fn` that read a caught error, or that call one of `readers`. With `dispatches`, this includes those whose method
# may do so.
function error_reads(fn::LLVM.Function, readers::Set{LLVM.Function}, dispatches::Bool = false)::Vector{LLVM.CallInst}
    found = LLVM.CallInst[]
    for bb in fn.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        callee = inst.called_operand
        isa(callee, LLVM.Function) || continue
        reads = callee.name in CAUGHT_EXCEPTION_READS || callee.name in CAUGHT_STACK_READS || callee in readers
        (reads || dispatches && may_read_error(inst)) && push!(found, inst)
    end
    return found
end

# Whether `call` reads one of the `errors`.
function is_error_read(errors::Vector{RuleError}, call::LLVM.CallInst)::Bool
    for error in errors
        call in error.reads && return true
    end
    return false
end

# What holds the error after `read`: what it returns, or the stack slots into which the function that it calls puts that.
function error_holders(read::LLVM.CallInst)::Vector{LLVM.Value}
    holders = LLVM.Value[read]
    for (i, arg) in enumerate(read.arguments)
        any(is_result_slot_attr, call_argument_attributes(read, i)) && push!(holders, first(constant_field_pointer(arg)))
    end
    return holders
end

# Whether `call` reads one of the `errors`, and puts it into the stack slot that `val` points to.
function returns_error_into(errors::Vector{RuleError}, call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    is_stack_slot(first(constant_field_pointer(val))) && is_error_read(errors, call) || return false
    for (i, arg) in enumerate(call.arguments)
        arg == val && any(is_result_slot_attr, call_argument_attributes(call, i)) && return true
    end
    return false
end

# Whether `read` calls a function that reads the error itself, and gives it something that may hold a number with a
# derivative. `current_exceptions()` only gets the task. The stack slot for the result counts, too, although it is empty.
function gives_number(read::LLVM.CallInst)::Bool
    callee = read.called_operand
    isa(callee, LLVM.Function) && !isempty(callee.blocks) || return false
    for arg in read.arguments
        isa(arg, LLVM.Constant) && continue
        ty = arg.value_type
        holds_float(ty) && return true
        holds_pointer(ty) || continue
        is_task_memory(arg) || return true
    end
    return false
end

# Whether `fn` is a method of Julia's own functions that only return the errors or where they were thrown.
function returns_exceptions(fn::LLVM.Function)::Bool
    mi, _ = enzyme_custom_extract_mi(fn, false)
    isa(mi, Core.MethodInstance) && isa(mi.def, Method) && mi.def.module === Base || return false
    # A method with keyword arguments has its code in a function with a name like `#current_exceptions#87`.
    name = lstrip(String(mi.def.name), '#')
    return first(eachsplit(name, '#')) in ("current_exceptions", "catch_backtrace")
end

# Whether `fn` is a function with a custom rule, or one that such a function may call.
function may_run_in_rule(fn::LLVM.Function)::Bool
    seen = Set{LLVM.Function}()
    todo = LLVM.Function[fn]
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        custom_rule_callee(cur) && return true
        push_callers!(todo, cur) || return true
    end
    return false
end

function is_in_try(error::RuleError, inst::LLVM.Instruction)::Bool
    inst.parent.parent == error.fn || return false
    return error.blocks === nothing || is_inside(error.blocks, inst)
end

# Whether `error` may lead to what `ptr` points to: something in the `try` gets the pointer, or memory with it, and
# may throw.
function may_lead_to(error::RuleError, @nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())::Bool
    ptr in seen && return false
    push!(seen, ptr)
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.StoreInst)
            user.operands[1] == ptr || continue
            in_thrown_memory(error, user.operands[2], seen) && return true
        elseif isa(user, LLVM.CallInst) && pointer_into(user) === nothing
            if is_block_copy(user)
                user.arguments[2] == ptr && in_thrown_memory(error, user.arguments[1], seen) && return true
            elseif (user.parent in error.dead || may_throw(user)) && is_in_try(error, user)
                return true
            else
                # What it returns, or puts into memory that it gets, may hold the pointer, as an error does that the
                # function makes before the `try`.
                holds_pointer(user.value_type) && may_lead_to(error, user, seen) && return true
                for (i, arg) in enumerate(user.arguments)
                    (arg != ptr && isa(arg.value_type, LLVM.PointerType)) || continue
                    holder, _ = constant_field_pointer(arg)
                    (is_stack_slot(holder) || is_fresh_object(holder) || may_put_into(user, ptr, i)) &&
                        may_lead_to(error, holder, seen) && return true
                end
            end
        elseif holds_pointer(user.value_type)
            may_lead_to(error, user, seen) && return true
        end
    end
    return false
end

# Whether code of the program that `call` runs may store `val`, which it gets, into what its argument `i` points to.
function may_put_into(call::LLVM.CallInst, @nospecialize(val::LLVM.Value), i::Int)::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && !isempty(callee.blocks) || rule_dispatch_operands(call) !== nothing) || return false
    (isa(call.arguments[i], LLVM.Constant) || is_task_memory(call.arguments[i])) && return false
    for attr in call_argument_attributes(call, i)
        isa(attr, LLVM.EnumAttribute) && attr.kind in (EnumAttribute(:readonly).kind, EnumAttribute(:readnone).kind) && return false
    end
    isa(val.value_type, LLVM.PointerType) || return true
    for (j, arg) in enumerate(call.arguments)
        arg == val && !any(is_nocapture_attr, call_argument_attributes(call, j)) && return true
    end
    return false
end

# Whether `ptr` points to what Julia keeps about the task.
function is_task_memory(@nospecialize(ptr::LLVM.Value))::Bool
    base, _ = constant_field_pointer(ptr)
    return isa(base, LLVM.CallInst) && called_function_name(base) == "julia.get_pgcstack"
end

# The same for a pointer that is stored at `address`.
function in_thrown_memory(error::RuleError, @nospecialize(address::LLVM.Value), seen::Set{LLVM.Value})::Bool
    holder, _ = constant_field_pointer(address)
    # Anything may get other memory.
    (is_stack_slot(holder) || is_fresh_object(holder)) || return true
    return may_lead_to(error, holder, seen)
end

# Functions of the runtime that return a part of an object, where the compiler does not know its type, and the one for
# a call of unknown code, such as `getproperty`.
const PART_READERS = (
    "jl_f_getfield", "jl_f__svec_ref", "jl_f_arrayref", "jl_f_memoryrefget", "jl_get_nth_field", "jl_get_nth_field_checked",
    "jl_apply_generic", ELEMENT_CALLS...,
)

# Whether `call` may return a part of an object that it gets, as `err.a` does for a caught `err` of unknown type.
function reads_part(call::LLVM.CallInst)::Bool
    holds_pointer(call.value_type) || return false
    name = runtime_callee_name(call)
    return (isempty(name) ? public_runtime_name(called_function_name(call)) : name) in PART_READERS
end

# Whether `val` may be one of `errors`, or a part of one. The function may have loaded it from any stack slot.
function is_part_of_error(
        errors::Vector{RuleError}, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    base, _ = constant_field_pointer(val)
    base in seen && return false
    push!(seen, base)
    is_stack_slot(base) && return true
    if isa(base, LLVM.LoadInst) || isa(base, LLVM.ExtractValueInst) || isa(base, LLVM.GetElementPtrInst)
        return is_part_of_error(errors, base.operands[1], seen)
    elseif isa(base, LLVM.PHIInst) || isa(base, LLVM.SelectInst)
        for part in merged_values(base)
            is_part_of_error(errors, part, seen) && return true
        end
    elseif isa(base, LLVM.CallInst)
        for error in errors
            base in error.reads && return true
        end
        for arg in base.arguments
            isa(arg.value_type, LLVM.PointerType) && !isa(arg, LLVM.Constant) && is_part_of_error(errors, arg, seen) && return true
        end
    end
    return false
end

# Functions that return a part of an object, such as an entry of a tuple.
const PART_FUNCTIONS = (getproperty, getindex, first, last, only, iterate, Base.indexed_iterate)

# Whether `call` is one of a function of these that Julia resolves at run time, with `val` as the object. This only counts where an
# error is being handled, as `getindex` and `first` can also return a copy.
function takes_part(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    args = call.arguments
    called_function_name(call) in BUILTIN_CALLS && length(args) >= 3 && args[3] == val || return false
    dynamic_call_operands(call) == (2, false) || return false
    known, fn = absint(args[2], enzyme_context())
    known || return false
    for f in PART_FUNCTIONS
        fn === f && return runs_in_catch(call.parent.parent, Set{LLVM.Function}())
    end
    return false
end

# Whether `call`, which gets `val`, reads a part of an error that way, or a part of an object in the code of a custom
# rule. Another function may have caught the error that it is.
reads_part_in_rule(errors::Vector{RuleError}, call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool =
    !isempty(errors) && is_part_of_error(errors, val) ||
    (reads_caught_field(call, val) || takes_part(call, val)) && may_run_in_rule(call.parent.parent)

# Functions that only write a text about their arguments.
const MESSAGE_FUNCTIONS = (
    Base.CoreLogging.logging_error, Base.CoreLogging.handle_message,
    (isdefined(Base.CoreLogging, :handle_message_nothrow) ? (Base.CoreLogging.handle_message_nothrow,) : ())...,
    Base.showerror, Base.show, Base.print, Base.println, Base.string, Base.sprint, Base.repr, Base.summary,
)

function is_message_function(@nospecialize(f))::Bool
    for message in MESSAGE_FUNCTIONS
        f === message && return true
    end
    return false
end

# Whether `call` calls Julia code that has no derivative or only writes a text, as a logging macro does.
function writes_message(call::LLVM.CallInst)::Bool
    is_message_call(call) && return true
    return is_inactive_call(call) && (dynamic_call_operands(call) !== nothing || called_method(call) !== nothing)
end

# Whether `call` calls a function that only writes a text about its arguments.
function is_message_call(call::LLVM.CallInst)::Bool
    operands = dynamic_call_operands(call)
    if operands === nothing
        mi = called_method(call)
        return mi !== nothing && is_message_method(mi)
    end
    i, splat = operands
    splat && return false
    args = call.arguments
    while i <= length(args)
        known, f = absint(args[i], enzyme_context())
        known || return false
        f = unbind(f)
        is_message_function(f) && return true
        if f === Core.kwcall
            # The function comes after its keyword arguments.
            i += 2
        elseif f === Base.invokelatest
            i += 1
        else
            return false
        end
    end
    return false
end

function called_method(call::LLVM.CallInst)::Union{Nothing, Core.MethodInstance}
    callee = called_function_name(call) in BUILTIN_CALLS ? call.arguments[1] : call.called_operand
    isa(callee, LLVM.Function) || return nothing
    mi, _ = enzyme_custom_extract_mi(callee, false)
    return isa(mi, Core.MethodInstance) ? mi : nothing
end

function is_message_method(mi::Core.MethodInstance)::Bool
    types = (Base.unwrap_unionall(mi.specTypes)::DataType).parameters
    F = types[1]
    F === typeof(Core.kwcall) && length(types) >= 3 && (F = types[3])
    return isa(F, DataType) && isdefined(F, :instance) && is_message_function(F.instance)
end

"""
    only_reported(val, holds, dead, seen)::Bool

Whether a `catch` only looks at `val`, which it got from the error, or hands it to functions that write a text about it,
as `@warn "failed" err` does. With `holds`, `val` is memory that the function made to hold such a value, such as the
tuple in `exception = (err, catch_backtrace())`. The blocks in `dead` never return.
"""
function only_reported(@nospecialize(val::LLVM.Value), holds::Bool, dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        if isa(user, LLVM.StoreInst)
            if user.operands[1] != val
                holds || return false
                continue
            end
            holder, _ = constant_field_pointer(user.operands[2])
            (is_stack_slot(holder) || is_fresh_object(holder)) && only_reported(holder, true, dead, seen) || return false
        elseif isa(user, LLVM.LoadInst)
            !holds_pointer(user.value_type) || only_reported(user, false, dead, seen) || return false
        elseif isa(user, LLVM.CallInst)
            reported_to(user, val, holds, dead, seen) || return false
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst) ||
                isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || isa(user, LLVM.FreezeInst) ||
                isa(user, LLVM.ExtractValueInst) || isa(user, LLVM.InsertValueInst)
            !holds_pointer(user.value_type) || only_reported(user, holds, dead, seen) || return false
        elseif !isa(user, LLVM.ICmpInst)
            return false
        end
    end
    return true
end

function reported_to(call::LLVM.CallInst, @nospecialize(val::LLVM.Value), holds::Bool, dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    name = called_function_name(call)
    # `LOST_UPDATE_CHECK` asks about the shadow of the object only.
    (is_storage_neutral_call(name) || name == LOST_UPDATE_CHECK || writes_message(call)) && return true
    if is_block_copy(call)
        call.arguments[2] == val || return holds
        holder, _ = constant_field_pointer(call.arguments[1])
        return (is_stack_slot(holder) || is_fresh_object(holder)) && only_reported(holder, true, dead, seen)
    end
    # `jl_new_structv` puts the arguments into a new object, such as the keyword arguments of a log message.
    if name in DATA_ADDRESS_CALLS || name == "julia.pointer_from_objref" || is_nonwriting_runtime_call(call) ||
            reads_element(call) || runtime_callee_name(call) == "jl_new_structv"
        return !holds_pointer(call.value_type) || only_reported(call, false, dead, seen)
    end
    return false
end

# Whether `call` is a call of the runtime that returns an element of an array.
reads_element(call::LLVM.CallInst)::Bool = public_runtime_name(called_function_name(call)) in ELEMENT_CALLS

# The blocks among `dead`, those of `fn` that never return, in which the code of a custom rule may write something before an
# error that it catches, and those that lead there. What it writes into memory that `fn` made does not count
# (`writes_before_throw`).
function blocks_before_caught_throws(fn::LLVM.Function, dead::Set{LLVM.BasicBlock})::Set{LLVM.BasicBlock}
    caught = Set{LLVM.BasicBlock}()
    (isempty(dead) || isempty(handler_entries(fn.parent)) || !may_run_in_rule(fn)) && return caught
    readers = error_readers(fn.parent)
    todo = LLVM.BasicBlock[]
    for bb in dead
        for inst in bb.instructions
            writes_before_throw(inst, readers) && is_throw_caught(inst) || continue
            push!(caught, bb)
            push!(todo, bb)
            break
        end
    end
    while !isempty(todo)
        for bb in pop!(todo).predecessors
            (bb in dead && !(bb in caught)) || continue
            push!(caught, bb)
            push!(todo, bb)
        end
    end
    return caught
end

# Whether `inst` may write to memory that the function did not make: a store, a copy, or a call of code that may do so. That
# needs such memory, or is one of `readers`, which get it from an error. The functions in `seen` are being looked at, or do
# not write.
function writes_before_throw(
        inst::LLVM.Instruction, readers::Set{LLVM.Function}, seen::Set{LLVM.Function} = Set{LLVM.Function}(),
    )::Bool
    isa(inst, LLVM.StoreInst) && return !in_new_memory(inst.operands[2]) && !sets_handler(inst)
    isa(inst, LLVM.CallInst) || return false
    is_block_copy(inst) && return !in_new_memory(inst.arguments[1])
    callee = inst.called_operand
    rule_dispatch_operands(inst) === nothing || return !makes_exception(inst)
    if !isa(callee, LLVM.Function) || isempty(callee.blocks)
        # `jl_box_int64` and the like only make an object, such as the value in an `InexactError`.
        return writes_memory(inst) && !throws_error(inst) && !startswith(public_runtime_name(called_function_name(inst)), "jl_box_")
    end
    # Such as `throw_boundserror`, which only makes the error.
    (callee in seen || !(callee in readers) && !gets_memory(inst)) && return false
    push!(seen, callee)
    for bb in callee.blocks, inner in bb.instructions
        writes_before_throw(inner, readers, seen) && return true
    end
    return false
end

# Whether `call` may get a pointer to memory of the program, other than to a number or a text.
function gets_memory(call::LLVM.CallInst)::Bool
    params = call.called_operand.parameters
    for (i, arg) in enumerate(call.arguments)
        (isa(arg, LLVM.Constant) || isa(arg.value_type, LLVM.FloatingPointType) || is_task_memory(arg)) && continue
        T = abs_typeof(arg, enzyme_context())[2]
        # Julia 1.10 passes a `Ptr` as an integer. Only the parameter says which of the two it is.
        T === nothing && i <= length(params) && (T = abs_typeof(params[i], enzyme_context())[2])
        # Julia 1.12 loads a text that the code contains from a global variable.
        T !== nothing && T <: Union{Number, String, Symbol} || return true
    end
    return false
end

function in_new_memory(@nospecialize(ptr::LLVM.Value))::Bool
    holder, _ = constant_field_pointer(ptr)
    return is_stack_slot(holder) || is_fresh_object(holder)
end

# Whether the program goes on after an error that `inst` leads to: it is in a `try` whose `catch` returns, or in a function
# that is called in one.
function is_throw_caught(inst::LLVM.Instruction, seen::Set{LLVM.Instruction} = Set{LLVM.Instruction}())::Bool
    inst in seen && return false
    push!(seen, inst)
    fn = inst.parent.parent
    for enter in handler_entries(fn.parent)
        enter.parent.parent == fn || continue
        region = try_region(enter)
        # A `finally` goes on with the error.
        (region === nothing || reaches_return(region.handler) && is_inside(handler_depths(region), inst)) && return true
    end
    for u in fn.uses
        call = u.user
        # Anything may call it otherwise.
        (isa(call, LLVM.CallInst) && call.called_operand == fn) || return true
        is_throw_caught(call, seen) && return true
    end
    return false
end
