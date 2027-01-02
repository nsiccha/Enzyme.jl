# `EnzymeDetectReadonlyOrThrow` and the Attributor leave out code that always ends in a throw. A function that writes only
# there counts as one that only reads, and LLVM then keeps what it knows of the memory across a call. That is right as
# long as such a call never returns. A function that catches the exception does return, and so do those that call it.

function detect_readonly_or_throw!(mod::LLVM.Module)::Nothing
    API.EnzymeDetectReadonlyOrThrow(mod)
    return forget_caught_writes!(mod)
end

# Remove the marks that say that a function only reads if it returns after a write before a caught exception.
function forget_caught_writes!(mod::LLVM.Module)::Nothing
    todo, seen = LLVM.Function[], Set{LLVM.Function}()
    # Not only `handler_entries`: Reverse on Julia 1.13 moves the buffer of a handler from the stack to the heap.
    for name in EXCEPTION_HANDLER_ENTRIES
        haskey(mod.functions, name) || continue
        for enter in calls_of(mod.functions[name])
            fn = enter.parent.parent
            fn in seen && continue
            push!(seen, fn)
            may_write_before_throw(fn) && push!(todo, fn)
        end
    end
    return forget_writes_before_throws!(todo, Set{LLVM.Function}())
end

# Remove the marks that say that these functions, or those that call them, do not write. Those in `returning` got a path
# to a `ret`.
function forget_writes_before_throws!(todo::Vector{LLVM.Function}, returning::Set{LLVM.Function})::Nothing
    seen = Set{LLVM.Function}()
    while !isempty(todo)
        fn = pop!(todo)
        fn in seen && continue
        push!(seen, fn)
        returns = fn in returning
        forget_writes_before_throws!(fn.function_attributes, returns)
        for i in eachindex(fn.parameters)
            forget_memory_effects!(fn.parameter_attributes[i])
        end
        for call in calls_of(fn)
            push!(todo, call.parent.parent)
            forget_writes_before_throws!(call.function_attributes, returns)
            for i in eachindex(call.arguments)
                forget_memory_effects!(call.argument_attributes[i])
            end
        end
    end
    return nothing
end

function forget_writes_before_throws!(attrs, returns::Bool)::Nothing
    forget_memory_effects!(attrs)
    returns && delete!(attrs, EnumAttribute(:noreturn))
    for mark in ("enzyme_ReadOnlyOrThrow", "enzyme_LocalReadOnlyOrThrow")
        delete!(attrs, StringAttribute(mark))
    end
    return nothing
end

# Whether `fn`, or a function that it calls, may write something that the program can still read in code that always
# ends in a throw. For all other code, the marks are right.
function may_write_before_throw(fn::LLVM.Function)::Bool
    todo, seen = LLVM.Function[fn], Set{LLVM.Function}()
    while !isempty(todo)
        fn = pop!(todo)
        fn in seen && continue
        push!(seen, fn)
        dead = dead_ends(fn)
        for bb in fn.blocks, inst in bb.instructions
            bb in dead && may_write_visibly(inst) && return true
            isa(inst, LLVM.CallInst) || continue
            callee = inst.called_operand
            isa(callee, LLVM.Function) && !isempty(callee.blocks) && push!(todo, callee)
        end
    end
    return false
end

function may_write_visibly(inst::LLVM.Instruction)::Bool
    isa(inst, LLVM.StoreInst) && return !is_new_memory(inst.operands[2])
    isa(inst, LLVM.AtomicRMWInst) && return !is_new_memory(inst.operands[1])
    isa(inst, LLVM.AtomicCmpXchgInst) && return !is_new_memory(inst.operands[1])
    isa(inst, LLVM.CallInst) || return false
    fn = inst.called_operand
    isa(fn, LLVM.Function) || return !isa(fn, LLVM.InlineAsm)
    if LLVM.isintrinsic(fn)
        any(startswith(fn.name, name) for name in ("llvm.memcpy", "llvm.memmove", "llvm.memset")) || return false
        return !is_new_memory(inst.arguments[1])
    end
    (is_marked_readonly(fn.function_attributes) || is_readonly(fn)) && return false
    isempty(fn.blocks) || return true
    return !(never_returns(inst) || runtime_callee_name(inst) in NEVER_THROWS || haskey(fn.function_attributes, "enzyme_inactive"))
end

# Whether `ptr` leads into a slot of the function or into an object that it has just made.
function is_new_memory(@nospecialize(ptr::LLVM.Value))::Bool
    root = address_root(ptr)
    isa(root, LLVM.AllocaInst) && return true
    return isa(root, LLVM.CallInst) && called_function_name(root) == "julia.gc_alloc_obj"
end
