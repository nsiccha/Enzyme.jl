# Enzyme inserts throws into the code that it differentiates: where a callable that is not
# `Const` may write its data, where runtime activity is needed, and so on. Such a throw can
# run inside a `try` of the program itself. The program's `catch` then took Enzyme's error for
# one of its own, and Enzyme returned the value and derivative of the `catch` block.
#
# Julia ends every `catch` block that the program leaves without an exception with a call of
# `jl_restore_excstack`, which drops what the block caught. The check below runs right before
# it. A `finally`, and a `catch` that rethrows, make no such call: their cleanup runs, and the
# error goes on by itself.

const DROPS_CAUGHT_EXCEPTIONS = ("jl_restore_excstack", "ijl_restore_excstack")

# Marks the function that `raise_swallowed_errors!` calls.
const SWALLOWED_ERROR_CHECK = "enzymejl_swallowed_error_check"

# The exceptions that `task` is handling or has failed with, the latest first.
exception_stack(task::Task)::Vector{Any} =
    ccall(:jl_get_excstack, Any, (Any, Cint, Cint), task, 0, typemax(Cint))::Vector{Any}

function has_enzyme_error(errs::Vector{Any})::Bool
    for err in errs
        is_enzyme_error(err) && return true
    end
    return false
end

# Whether `err` is an error of Enzyme, or reports one of a task.
function is_enzyme_error(@nospecialize(err))::Bool
    err isa Union{EnzymeError, CustomRuleError, ThunkCallError} && return true
    err isa TaskFailedException && return has_enzyme_error(exception_stack(err.task))
    err isa CompositeException && return has_enzyme_error(err.exceptions)
    err isa CapturedException && return is_enzyme_error(err.ex)
    return false
end

"""
    raise_swallowed_error(state::Int)::Nothing

Raise the error of Enzyme, if there is one, among the exceptions that a `catch` block is about
to drop: those above `state`, which `jl_excstack_state` returned before its `try`. Enzyme's
error may lie below the latest exception, where a `catch` threw another one.
"""
function raise_swallowed_error(state::Int)::Nothing
    task = current_task()
    caught = exception_stack(task)
    isempty(caught) && return nothing
    # The latest is always dropped. Raised again, it keeps its backtrace.
    is_enzyme_error(caught[1]) && ccall(:jl_rethrow, Union{}, ())
    has_enzyme_error(caught) || return nothing
    # What stays belongs to a `catch` or `finally` around this one, which goes on with it.
    @static if VERSION < v"1.11-"
        ccall(:jl_restore_excstack, Cvoid, (Csize_t,), state % Csize_t)
    else
        ccall(:jl_restore_excstack, Cvoid, (Any, Csize_t), task, state % Csize_t)
    end
    for i in 2:(length(caught) - length(exception_stack(task)))
        is_enzyme_error(caught[i]) && throw(caught[i])
    end
    return nothing
end

# A function in `mod` that calls `raise_swallowed_error` through the runtime. Enzyme's image has
# that compiled, so a derivative with a `catch` does not compile it again. The call costs little
# beside the exception before it.
function swallowed_error_check!(mod::LLVM.Module)::LLVM.Function
    FT = LLVM.FunctionType(LLVM.VoidType(), [LLVM.Int64Type()])
    check = LLVM.Function(mod, "enzymejl_raise_swallowed_error", FT)
    check.linkage = LLVM.Linkage.Internal
    push!(check.function_attributes, EnumAttribute(:noinline))
    push!(check.function_attributes, EnumAttribute(:nofree))
    push!(check.function_attributes, StringAttribute("enzyme_inactive"))
    push!(check.function_attributes, StringAttribute(SWALLOWED_ERROR_CHECK))
    B = LLVM.IRBuilder()
    position!(B, LLVM.at_end(BasicBlock(check, "entry")))
    reinsert_gcmarker!(check, B)
    state = emit_box_int64!(B, only(check.parameters))
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, raise_swallowed_error), state])
    ret!(B)
    return check
end

"""
    raise_swallowed_errors!(mod::LLVM.Module)::Nothing

Call `raise_swallowed_error` at the end of each `catch` block in `mod`. The derivative keeps
these calls, so they also find what is thrown only by code that Enzyme adds later.
"""
function raise_swallowed_errors!(mod::LLVM.Module)::Nothing
    ends = LLVM.CallInst[]
    fns = mod.functions
    for nm in DROPS_CAUGHT_EXCEPTIONS
        haskey(fns, nm) || continue
        for u in (fns[nm]).uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == fns[nm] || continue
            # A derivative that is differentiated again has the check already.
            is_swallowed_error_check(call.prev) || push!(ends, call)
        end
    end
    isempty(ends) && return nothing
    check = swallowed_error_check!(mod)
    for call in ends
        B = LLVM.IRBuilder()
        position!(B, LLVM.before(call))
        raise = call!(B, check.function_type, check, LLVM.Value[last(call.arguments)])
        raise.debug_location = call.debug_location
        # Julia may have proven that nothing leaves the function by an exception.
        clear_nounwind!(call.parent.parent)
    end
    return nothing
end

function is_swallowed_error_check(@nospecialize(inst::Union{Nothing, LLVM.Instruction}))::Bool
    isa(inst, LLVM.CallInst) || return false
    fn = inst.called_operand
    return isa(fn, LLVM.Function) && haskey(fn.function_attributes, SWALLOWED_ERROR_CHECK)
end
