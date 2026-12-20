# A helper filling an array often calls another helper to do part of the
# work. libEnzyme can check the activity of the first helper's stores, but
# treats an undeclared writing call inside it as a possible write anywhere.
# Summarize the destinations in the same terms as rule_writes_attribute.
# The backend still checks their activity, and the caller still has to
# establish disjointness on every invocation of a derivative that needs it.

# Track only writes to elements, never to an array's header. A pointer
# loaded through a box, or through an element of the array, is insufficient.
function array_write_destination(@nospecialize(ptr::LLVM.Value))
    for _ in 1:16
        if ptr isa LLVM.BitCastInst || ptr isa LLVM.AddrSpaceCastInst
            ptr = ptr.operands[1]
        elseif ptr isa LLVM.GetElementPtrInst && Bool(LLVM.API.LLVMIsInBounds(ptr))
            ptr = ptr.operands[1]
        elseif ptr isa LLVM.AllocaInst
            return ptr
        elseif ptr isa LLVM.LoadInst && !ptr.volatile && !LLVM.isatomic(ptr) &&
                ptr.value_type isa LLVM.PointerType && ptr.value_type.addrspace == 13
            obj = pointer_cast_source(ptr.operands[1])
            return obj isa LLVM.Argument ? obj : nothing
        else
            break
        end
    end
    return nothing
end

function array_write_argument!(written::BitSet, @nospecialize(obj))
    obj isa LLVM.Argument || return false
    i = LLVM.index(obj)
    T, cc = enzyme_extract_parm_type(obj.parent, i, false)
    cc == GPUCompiler.MUT_REF && T isa DataType && isconcretetype(T) && T <: Array &&
        isbitstype(eltype(T)) || return false
    push!(written, i)
    return true
end

function local_array_result(call::LLVM.CallInst)
    f = call.called_operand
    f isa LLVM.Function && call.callconv == f.callconv || return false
    attrs = f.function_attributes
    haskey(attrs, "enzyme_LocalReadOnlyOrThrow") || return false
    haskey(attrs, "enzyme_fresh_pointer") || return false
    attrs["enzyme_fresh_pointer"].value == "0" || return false
    length(call.arguments) == length(f.parameters) || return false
    for i in 1:length(call.arguments)
        any(is_sret_like_attr, call_argument_attributes(call, i)) && return false
    end
    return true
end

function array_write_call!(written::BitSet, call::LLVM.CallInst, summaries, depth::Int)
    f = call.called_operand
    f isa LLVM.Function && call.callconv == f.callconv || return false
    f.name in ("julia.get_pgcstack", "julia.safepoint", "julia.pointer_from_objref") && return true
    if f.intrinsic == LLVM.Intrinsic("llvm.memset")
        dest, _, _, volatile = call.arguments
        is_zero(volatile) || return false
        obj = array_write_destination(dest)
        return obj isa LLVM.AllocaInst || array_write_argument!(written, obj)
    end
    length(call.arguments) == length(f.parameters) || return false
    attrs = f.function_attributes
    if haskey(attrs, "enzyme_ReadOnlyOrThrow") || haskey(attrs, "enzyme_LocalReadOnlyOrThrow")
        # A local read-only call can still initialize its return slot.
        for (i, arg) in enumerate(call.arguments)
            if any(is_sret_like_attr, call_argument_attributes(call, i))
                pointer_cast_source(arg) isa LLVM.AllocaInst || return false
            end
        end
        return true
    end
    haskey(call.function_attributes, "enzyme_custom") && return false
    outputs = array_writes!(summaries, f, depth + 1)
    outputs === nothing && return false
    for i in outputs
        arg = call.arguments[i]
        if arg isa LLVM.CallInst && local_array_result(arg)
            continue
        end
        array_write_argument!(written, arg) || return false
    end
    return true
end

function array_writes!(summaries, f::LLVM.Function, depth::Int)::Union{Nothing, BitSet}
    haskey(summaries, f) && return summaries[f]
    depth > 16 && return nothing
    summaries[f] = nothing # Cycles and any unrecognized write stay unknown.
    isempty(f.blocks) && return nothing
    f.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) || return nothing
    LLVM.isvararg(LLVM.function_type(f)) && return nothing
    attrs = f.function_attributes
    (
        haskey(attrs, "enzyme_math") || haskey(attrs, "enzymejl_rule_writes") ||
            haskey(attrs, "enzyme_custom")
    ) && return nothing
    for i in 1:length(f.parameters)
        any(is_sret_like_attr, collect(f.parameter_attributes[i])) && return nothing
    end
    written = BitSet()
    for bb in f.blocks
        bb.terminator isa LLVM.UnreachableInst && continue
        for inst in bb.instructions
            root_path_may_write(inst) || continue
            if inst isa LLVM.StoreInst && !inst.volatile && !LLVM.isatomic(inst)
                obj = array_write_destination(inst.operands[2])
                obj isa LLVM.AllocaInst && continue
                array_write_argument!(written, obj) || return nothing
            elseif inst isa LLVM.CallInst
                array_write_call!(written, inst, summaries, depth) || return nothing
            else
                return nothing
            end
        end
    end
    return summaries[f] = written
end

function infer_array_writes!(primalf::LLVM.Function)
    summaries = Dict{LLVM.Function, Union{Nothing, BitSet}}()
    visited = Set{LLVM.Function}()
    for bb in primalf.blocks, call in bb.instructions
        call isa LLVM.CallInst || continue
        f = call.called_operand
        f isa LLVM.Function && !isempty(f.blocks) || continue
        f.callconv == call.callconv && length(f.parameters) == length(call.arguments) || continue
        f.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) || continue
        read_plan_has_custom_rule(call, f) && continue
        outputs = array_writes!(summaries, f, 1)
        if outputs !== nothing && !isempty(outputs) && !haskey(call.function_attributes, "enzymejl_rule_writes")
            push!(call.function_attributes, LLVM.StringAttribute("enzymejl_rule_writes", join(outputs .- 1, ",")))
        end
        # A wrapper may also call a helper returning a fresh array on a
        # slow path. Its local writes initialize the result. They do not
        # reach existing data, even when the wrapper itself writes to a box.
        f in visited && continue
        push!(visited, f)
        for block in f.blocks, inner in block.instructions
            inner isa LLVM.CallInst || continue
            local_array_result(inner) || continue
            haskey(inner.called_operand.function_attributes, "enzymejl_rule_writes") && continue
            haskey(inner.function_attributes, "enzymejl_rule_writes") && continue
            push!(inner.function_attributes, LLVM.StringAttribute("enzymejl_rule_writes", ""))
        end
    end
    return nothing
end
