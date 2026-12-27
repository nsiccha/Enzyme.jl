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
    swallowed_error(state::Int)::Any

The error of Enzyme, if there is one, among the exceptions that a `catch` block is about to
drop: those above `state`, which `jl_excstack_state` returned before its `try`. Otherwise
`nothing`. Enzyme's error may lie below the latest exception, where a `catch` threw another one.

A derivative calls this by the name `SWALLOWED_ERROR`, which is defined in Enzyme's JIT when
Enzyme loads (`JIT.__init__`). So it looks up no method unless it raises an error.
"""
function swallowed_error(state::Int)::Any
    task = current_task()
    caught = exception_stack(task)
    isempty(caught) && return nothing
    # The latest is always dropped. It stays where it is for `raise_swallowed_error`.
    is_enzyme_error(caught[1]) && return caught[1]
    has_enzyme_error(caught) || return nothing
    # What stays belongs to a `catch` or `finally` around this one, which goes on with it.
    @static if VERSION < v"1.11-"
        ccall(:jl_restore_excstack, Cvoid, (Csize_t,), state % Csize_t)
    else
        ccall(:jl_restore_excstack, Cvoid, (Any, Csize_t), task, state % Csize_t)
    end
    for i in 2:(length(caught) - length(exception_stack(task)))
        is_enzyme_error(caught[i]) && return caught[i]
    end
    return nothing
end

const SWALLOWED_ERROR = "enzyme_swallowed_error"

# Raise the error that `swallowed_error` found.
function raise_swallowed_error(@nospecialize(err))::Union{}
    caught = exception_stack(current_task())
    # Raised again, the latest keeps its backtrace.
    !isempty(caught) && caught[1] === err && ccall(:jl_rethrow, Union{}, ())
    throw(err)
end

# A function in `mod` that calls `swallowed_error` and raises what it returns. Enzyme's image has
# both functions compiled, so a derivative with a `catch` does not compile them again. The search
# costs little beside the exception before it.
function swallowed_error_check!(mod::LLVM.Module)::LLVM.Function
    i64 = LLVM.Int64Type()
    FT = LLVM.FunctionType(LLVM.VoidType(), [i64])
    check = LLVM.Function(mod, "enzymejl_raise_swallowed_error", FT)
    check.linkage = LLVM.Linkage.Internal
    push!(check.function_attributes, EnumAttribute(:noinline))
    push!(check.function_attributes, EnumAttribute(:nofree))
    push!(check.function_attributes, StringAttribute("enzyme_inactive"))
    push!(check.function_attributes, StringAttribute(SWALLOWED_ERROR_CHECK))
    search, search_ty = get_function!(
        mod, SWALLOWED_ERROR, LLVM.FunctionType(LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked), [i64]),
        LLVM.Attribute[
            EnumAttribute(:nofree), StringAttribute("enzyme_inactive"),
            StringAttribute("enzyme_no_escaping_allocation"),
        ],
    )
    entry, raises, done = BasicBlock(check, "entry"), BasicBlock(check, "raises"), BasicBlock(check, "done")
    B = LLVM.IRBuilder()
    position!(B, LLVM.at_end(entry))
    reinsert_gcmarker!(check, B)
    err = call!(B, search_ty, search, LLVM.Value[only(check.parameters)])
    none = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, err, unsafe_to_llvm(B, nothing))
    br!(B, none, done, raises)
    position!(B, LLVM.at_end(raises))
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, raise_swallowed_error), err])
    unreachable!(B)
    position!(B, LLVM.at_end(done))
    ret!(B)
    return check
end

"""
    raise_swallowed_errors!(mod::LLVM.Module)::Nothing

At the end of each `catch` block in `mod`, raise the error of Enzyme that it caught. The derivative
keeps these checks, so they also find what is thrown only by code that Enzyme adds later.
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
