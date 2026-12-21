# A local function used only as the target of one direct call. Any other
# use, including taking the address of the function, can bypass that call.
function sole_direct_call(f::LLVM.Function)
    f.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) || return nothing
    count(Returns(true), Iterators.take(f.uses, 2)) == 1 || return nothing
    isempty(f.blocks) && return nothing
    haskey(f.function_attributes, :optnone) && return nothing
    call = first(f.uses).user
    call isa LLVM.CallInst && call.called_operand == f || return nothing
    call.called_type == LLVM.function_type(f) || return nothing
    length(call.arguments) == length(f.parameters) || return nothing
    return call
end

# Follow derived addresses up to loads and stores. In the caller exactly
# one operand of the call may receive the slot, even through different
# casts or offsets. In the callee no address may escape.
function private_stack_uses(base::Union{LLVM.AllocaInst, LLVM.Argument}, call::Union{Nothing, LLVM.CallInst})
    todo = LLVM.Value[base]
    passed = false
    while !isempty(todo)
        ptr = pop!(todo)
        for use in ptr.uses
            user = use.user
            if user isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst}
                push!(todo, user)
            elseif user isa LLVM.LoadInst || (user isa LLVM.StoreInst && user.operands[1] != ptr)
                continue
            elseif user == call && !passed
                passed = true
            elseif call !== nothing && user isa LLVM.CallInst && user.called_operand isa LLVM.Function &&
                    isempty(user.operand_bundles)
                id = LLVM.API.LLVMGetIntrinsicID(user.called_operand)
                id in (
                    LLVM.Intrinsic("llvm.lifetime.start").id, LLVM.Intrinsic("llvm.lifetime.end").id,
                    LLVM.Intrinsic("llvm.memset").id,
                ) || return false
            else
                return false
            end
        end
    end
    return passed == (call !== nothing)
end

# A helper can update both a field of a caller's stack record and an
# array reached through another field. The latter store cannot overwrite
# the record. Only the record parameter gets noalias. Loaded pointers
# can still alias each other. LLVM's loop-invariant code motion decides
# whether a load can move given its ordering, volatility and any stores.
function mark_private_stack_arguments!(mod::LLVM.Module)::Bool
    changed = false
    checked = Set{LLVM.AllocaInst}()
    for f in mod.functions
        call = sole_direct_call(f)
        call === nothing && continue
        args = call.arguments
        for (i, param) in enumerate(f.parameters)
            ty = param.value_type
            ty isa LLVM.PointerType && ty.addrspace == Derived || continue
            attrs = f.parameter_attributes[i]
            haskey(attrs, :noalias) && continue
            slot = pointer_cast_source(args[i])
            slot isa LLVM.AllocaInst || continue
            # A second argument or call using this slot must fail the same proof.
            slot in checked && continue
            push!(checked, slot)
            private_stack_uses(slot, call) && private_stack_uses(param, nothing) || continue
            push!(attrs, LLVM.EnumAttribute(:noalias))
            changed = true
        end
    end
    return changed
end

PrivateStackArgumentsPass() = ModulePass("enzyme_private_stack_arguments", mark_private_stack_arguments!)
