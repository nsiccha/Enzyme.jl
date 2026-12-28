# Repair `constant_or_copy_pick`.
#
# Where `x === W` holds, LLVM may read either object in place of the other. For the values a program
# computes that is the same. For a derivative it is not: where one array is passed as both
# `Duplicated` and `Const`, `W === x ? x : copy(W)` means the differentiated one, and the code that
# LLVM makes of it can read the constant one, whose derivative is zero. Base's check of each array
# in a dotted expression, `dest === src ? src : unalias(dest, src)`, means `src`, and LLVM makes the
# same code of it as of a program that means `dest`.
#
# So the passes before differentiation see a call without a body in the place of such a comparison,
# which tells LLVM nothing about the two. It is a comparison again before Enzyme reads the code.

const OBJECT_COMPARISON = "enzymejl_same_object"

object_comparison_name(T::LLVM.PointerType)::String = string(OBJECT_COMPARISON, '_', LLVM.addrspace(T))
object_comparison_name(T::LLVM.IntegerType)::String = string(OBJECT_COMPARISON, "_i", LLVM.width(T))

is_object_comparison(@nospecialize(inst::LLVM.Value))::Bool =
    isa(inst, LLVM.CallInst) && startswith(called_function_name(inst), OBJECT_COMPARISON)

function object_comparison!(mod::LLVM.Module, T::Union{LLVM.PointerType, LLVM.IntegerType})::LLVM.Function
    name = object_comparison_name(T)
    haskey(mod.functions, name) && return mod.functions[name]
    f = LLVM.Function(mod, name, LLVM.FunctionType(LLVM.Int1Type(), LLVM.LLVMType[T, T]))
    for attr in (:nounwind, :willreturn, :nofree, :nosync, :speculatable)
        push!(f.function_attributes, EnumAttribute(attr))
    end
    # A parameter used only by this call would be readnone. The Attributor
    # then gives it noalias, and LLVM 15 folds the restored comparison with
    # a pointer loaded from an array to false, even for the same object.
    # Allow a read until show_object_comparisons! restores the comparison.
    f.memory_effects = RunAttributor[] ? LLVM.MemoryEffects(argmem = :read) : LLVM.MemoryEffects(:none)
    return f
end

# Whether `val` can be an object that holds data. A type, which a run-time type check compares, or
# `nothing` cannot, and LLVM may use what such a comparison tells it.
function may_hold_data(@nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    known, obj = absint(val, enzyme_ctx)
    known || return !isa(val, LLVM.Constant)
    return ismutable(obj) && !(obj isa Union{Type, Symbol, String, Module, Core.TypeName, Method, Core.MethodInstance})
end

# Whether the integer `val` is the address of the type of an object. From Julia 1.12 on, a run-time
# type check compares it with the address of another type. LLVM needs what the check tells it:
# without that, it keeps the offset of an element in a list of lists, which Enzyme rejects.
function is_type_address(@nospecialize(val::LLVM.Value))::Bool
    object = type_test_operand(val)
    return isa(object, LLVM.CallInst) && called_function_name(object) == "julia.typeof"
end

"""
    hide_object_comparisons!(mod::LLVM.Module, enzyme_ctx)

Replace comparisons of objects and their data addresses by calls LLVM cannot see through, until
[`show_object_comparisons!`](@ref).
"""
function hide_object_comparisons!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})::Nothing
    T_jlvalue = LLVM.StructType(LLVMType[])
    types = (LLVM.PointerType(T_jlvalue, Tracked), LLVM.PointerType(T_jlvalue, Derived))
    found = LLVM.ICmpInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.ICmpInst) && inst.predicate in (LLVM.API.LLVMIntEQ, LLVM.API.LLVMIntNE) || continue
        a, b = inst.operands
        if a.value_type in types
            may_hold_data(a, enzyme_ctx) && may_hold_data(b, enzyme_ctx) && push!(found, inst)
        elseif a.value_type isa LLVM.IntegerType && a isa LLVM.PtrToIntInst && b isa LLVM.PtrToIntInst
            # Base.mightalias compares UInt addresses. On the equal edge LLVM can then
            # copy a view's integer indices from the floating-point parent's data pointer.
            # Keep both conversions so the comparison retains its exact integer width.
            is_type_address(a) || is_type_address(b) || push!(found, inst)
        end
    end
    isempty(found) && return nothing
    @dispose builder = LLVM.IRBuilder() begin
        for inst in found
            a, b = inst.operands
            fn = object_comparison!(mod, a.value_type)
            position!(builder, LLVM.before(inst))
            same = LLVM.call!(builder, LLVM.function_type(fn), fn, LLVM.Value[a, b])
            inst.predicate == LLVM.API.LLVMIntNE && (same = LLVM.not!(builder, same))
            LLVM.replace_uses!(inst, same)
            LLVM.erase!(inst)
        end
    end
    return nothing
end

# Whether `val` is a call that returns an object or an array it has just made.
function makes_new_object(@nospecialize(val::LLVM.Value))::Bool
    name = called_function_name(val)
    return name in GC_OBJECT_ALLOCATORS || name in FRESH_STORAGE_ALLOCATORS || name in ("jl_array_copy", "ijl_array_copy")
end

# Whether the object `a` is made after the pointer `b` exists, so that the two are never equal.
function made_after(@nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value), tree::LLVM.DomTree)::Bool
    makes_new_object(a) || return false
    (isa(b, LLVM.Argument) || isa(b, LLVM.Constant) || makes_new_object(b)) && return true
    return isa(b, LLVM.Instruction) && LLVM.dominates(tree, b, a)
end

"""
    fold_object_comparisons!(fn::LLVM.Function)::Bool

Decide the hidden comparisons (`hide_object_comparisons!`) of an object with itself, and of a new
object with one that was there before, which LLVM decides itself where it sees them.
"""
function fold_object_comparisons!(fn::LLVM.Function)::Bool
    found = LLVM.CallInst[]
    for bb in fn.blocks, inst in bb.instructions
        is_object_comparison(inst) && push!(found, inst)
    end
    isempty(found) && return false
    changed = false
    @dispose tree = LLVM.DomTree(fn) begin
        for inst in found
            a, b = uncast_pointer(inst.arguments[1]), uncast_pointer(inst.arguments[2])
            same = a == b
            same || made_after(a, b, tree) || made_after(b, a, tree) || continue
            LLVM.replace_uses!(inst, LLVM.ConstantInt(inst.value_type, same))
            LLVM.erase!(inst)
            changed = true
        end
    end
    return changed
end

FoldObjectComparisonsPass() = FunctionPass("enzyme_fold_object_comparisons", fold_object_comparisons!)

"""
    show_object_comparisons!(mod::LLVM.Module)

Turn the calls of [`hide_object_comparisons!`](@ref) into comparisons again.
"""
function show_object_comparisons!(mod::LLVM.Module)::Nothing
    hidden = LLVM.Function[]
    for f in mod.functions
        startswith(f.name, OBJECT_COMPARISON) && push!(hidden, f)
    end
    isempty(hidden) && return nothing
    @dispose builder = LLVM.IRBuilder() begin
        for f in hidden
            for u in collect(f.uses)
                inst = u.user::LLVM.CallInst
                position!(builder, LLVM.before(inst))
                a, b = inst.arguments
                # When a loop chooses its next object by comparing the current one,
                # Reverse cannot reconstruct that comparison from the object it is
                # still reconstructing. Compare the tracked references directly so
                # it can save the condition instead of an addrspace(11) cast.
                # Strip only casts, never a field offset.
                if a.value_type isa LLVM.PointerType && a.value_type.addrspace == Derived
                    lhs, rhs = uncast_pointer(a), uncast_pointer(b)
                    if is_tracked_pointer(lhs.value_type) && lhs.value_type == rhs.value_type
                        a, b = lhs, rhs
                    end
                end
                same = LLVM.icmp!(builder, LLVM.IntPredicate.EQ, a, b)
                LLVM.replace_uses!(inst, same)
                LLVM.erase!(inst)
            end
            LLVM.erase!(f)
        end
    end
    return nothing
end
