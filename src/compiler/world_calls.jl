# Calls of `Base.invokelatest` and `Base.invoke_in_world`, which run a function in another world
# than the one of the caller.

"""
    restore_world_builtins!(mod::LLVM.Module)

Call the builtins again where Julia's codegen has inlined `Base.invokelatest(f, args...)` and
`Base.invoke_in_world(world, f, args...)`, as it does since Julia 1.13:

```llvm
%last_age = load i64, ptr %world_age
%present = load atomic i64, ptr @jl_world_counter acquire
%called = select i1 %not_pure, i64 %present, i64 %last_age  ; or the older of `world` and %present
store i64 %called, ptr %world_age
%result = call @julia.call(ptr @ijl_apply_generic, %f, %args...)
store i64 %last_age, ptr %world_age
```

Differentiated as it is, this is a dynamic call like any other. Its rule for the reverse pass
would run in the world of the caller, as `%world_age` is only set around the call in the forward
pass. The rules of the builtins run in the world of the call in both passes
(`common_apply_latest_rev`), and what else recognizes the builtins needs one form of them only.
"""
function restore_world_builtins!(mod::LLVM.Module)::Nothing
    haskey(mod.globals, "jl_world_counter") || return nothing
    counter = mod.globals["jl_world_counter"]
    for present in LLVM.Value[use.user for use in counter.uses]
        present isa LLVM.LoadInst || continue
        found = inlined_world_call(present)
        found === nothing && continue
        enter, call, leave = found
        called = enter.operands[1]::LLVM.SelectInst
        B = IRBuilder()
        position!(B, LLVM.before(call))
        B.debug_location = call.debug_location
        # Without the function `julia.call` calls, `ijl_apply_generic`.
        args = LLVM.Value[call.arguments[i] for i in 2:length(call.arguments)]
        builtin = if called.operands[2] == present
            emit_call_latest!(B, args)
        else
            emit_call_in_world!(B, emit_box_world!(B, called), args)
        end
        append!(builtin.return_attributes, collect(call.return_attributes))
        dispose(B)
        replace_uses!(call, builtin)
        # The builtin sets the world itself. Without these stores, what a rule emits next to its
        # call runs in the world of the caller, as next to any other call.
        foreach(erase!, (enter, call, leave))
    end
    return nothing
end

"""
    inlined_world_call(present::LLVM.LoadInst)

The store that sets the world, the dynamic call and the store that sets the world back, if the
load `present` of the newest world belongs to a call that [`restore_world_builtins!`](@ref)
describes, and else `nothing`. Boxing an argument can put branches between the first store and the
call, but nothing comes between the call and the second store.
"""
function inlined_world_call(present::LLVM.LoadInst)::Union{Nothing, Tuple{LLVM.StoreInst, LLVM.CallInst, LLVM.StoreInst}}
    called = world_to_enter(present)
    called === nothing && return nothing
    last_age = called.operands[3]
    last_age isa LLVM.LoadInst || return nothing
    enter = only_store_of(called)
    leave = only_store_of(last_age)
    (enter === nothing || leave === nothing) && return nothing
    call = leave.prev
    while call isa LLVM.GetElementPtrInst || call isa LLVM.BitCastInst
        call = call.prev
    end
    call isa LLVM.CallInst || return nothing
    # The function is the second operand only for `jl_apply_generic`.
    dynamic_call_operands(call) == (2, false) || return nothing
    return enter, call, leave
end

# The value the world age is set to for a call: `present`, or the older one of it and another world,
# unless the task may not change its world (a `select` with the present world age of the task).
function world_to_enter(present::LLVM.LoadInst)::Union{Nothing, LLVM.SelectInst}
    for use in present.uses
        user = use.user
        user isa LLVM.SelectInst || continue
        user.operands[2] == present && return user
        for outer in user.uses
            outer.user isa LLVM.SelectInst && outer.user.operands[2] == user && return outer.user
        end
    end
    return nothing
end

# The store of `val`, if there is exactly one.
function only_store_of(val::LLVM.Value)::Union{Nothing, LLVM.StoreInst}
    found = nothing
    for use in val.uses
        store = use.user
        (store isa LLVM.StoreInst && store.operands[1] == val) || continue
        found === nothing || return nothing
        found = store
    end
    return found
end
