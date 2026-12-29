# Repair `equality_branch_slopes`.
#
# Where `a == 1.0` holds, LLVM may read the constant 1.0 in place of `a`. For the values a program
# computes that is the same. For a derivative it is not: `a == 1 ? 2 * sin(a) : sin(a) + sin(a)`
# has the slope `2 * cos(a)` at 1, but `2 * sin(1.0)` does not depend on `a`. GVN replaces `a`
# behind such a branch, and InstCombine and EarlyCSE turn `a == 1 ? a : 1.0` into 1.0.
#
# So the passes before differentiation compare a copy of `a`, made by a call without a body. They
# can use the comparison itself, but it tells them nothing about `a`. Enzyme reads the comparison of
# `a` again. LLVM never does this for a comparison with 0.0, which also holds for -0.0, so such a
# comparison stays as it is.

const COMPARED_FLOAT = "enzymejl_compared_float"

is_compared_float(@nospecialize(inst::LLVM.Value))::Bool =
    isa(inst, LLVM.CallInst) && startswith(called_function_name(inst), COMPARED_FLOAT)

function compared_float!(mod::LLVM.Module, T::LLVM.LLVMType)::LLVM.Function
    name = string(COMPARED_FLOAT, '_', T)
    haskey(mod.functions, name) && return mod.functions[name]
    f = LLVM.Function(mod, name, LLVM.FunctionType(T, LLVM.LLVMType[T]))
    for attr in (:nounwind, :willreturn, :nofree, :nosync, :speculatable)
        push!(f.function_attributes, EnumAttribute(attr))
    end
    f.memory_effects = LLVM.MemoryEffects(:none)
    return f
end

const FLOAT_EQUALITY_PREDICATES = (
    LLVM.API.LLVMRealOEQ, LLVM.API.LLVMRealUNE, LLVM.API.LLVMRealUEQ, LLVM.API.LLVMRealONE,
)

# Whether a comparison that shows `val` to be equal to `other` can cost `val` its derivative. A
# variable `other` can become a constant later. A number made from an integer has no derivative.
function loses_derivative(@nospecialize(val::LLVM.Value), @nospecialize(other::LLVM.Value))::Bool
    (isa(val, LLVM.Constant) || isa(val, LLVM.SIToFPInst) || isa(val, LLVM.UIToFPInst)) && return false
    return !is_compared_float(val) && !(isa(other, LLVM.Constant) && LLVM.isnull(other))
end

"""
    hide_float_equalities!(f::LLVM.Function)::Bool
    hide_float_equalities!(mod::LLVM.Module)

Let each comparison of floating-point numbers for equality compare copies LLVM cannot see through,
until [`show_float_equalities!`](@ref). A copy of a number that is a constant by now becomes that
constant.
"""
function hide_float_equalities!(f::LLVM.Function)::Bool
    known = LLVM.CallInst[]
    found = LLVM.FCmpInst[]
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.FCmpInst)
            inst.predicate in FLOAT_EQUALITY_PREDICATES || continue
            a, b = inst.operands
            # `x != x` asks whether `x` is NaN.
            a != b && (loses_derivative(a, b) || loses_derivative(b, a)) && push!(found, inst)
        elseif is_compared_float(inst) && isa(inst.arguments[1], LLVM.Constant)
            push!(known, inst)
        end
    end
    for inst in known
        LLVM.replace_uses!(inst, inst.arguments[1])
        LLVM.erase!(inst)
    end
    isempty(found) && return !isempty(known)
    copies = Dict{LLVM.Value, LLVM.Value}()
    @dispose builder = LLVM.IRBuilder() begin
        for inst in found
            a, b = inst.operands
            loses_derivative(a, b) && (inst.operands[1] = compared_copy!(copies, builder, f, a))
            loses_derivative(b, a) && (inst.operands[2] = compared_copy!(copies, builder, f, b))
        end
    end
    return true
end

# One copy of `val` serves all comparisons. It is made where `val` is, so that a block that only
# compares numbers stays as short as it was, and LLVM still merges such blocks.
function compared_copy!(
        copies::Dict{LLVM.Value, LLVM.Value}, builder::LLVM.IRBuilder, f::LLVM.Function, @nospecialize(val::LLVM.Value),
    )::LLVM.Value
    copy = get(copies, val, nothing)
    copy === nothing || return copy
    fn = compared_float!(f.parent, val.value_type)
    position!(builder, isa(val, LLVM.Instruction) ? LLVM.after_def(val) : LLVM.at_begin(f.entry))
    copy = LLVM.call!(builder, LLVM.function_type(fn), fn, LLVM.Value[val])
    copies[val] = copy
    return copy
end

function hide_float_equalities!(mod::LLVM.Module)::Nothing
    for f in mod.functions
        isempty(f.blocks) || hide_float_equalities!(f)
    end
    return nothing
end

HideFloatEqualitiesPass() = FunctionPass("enzyme_hide_float_equalities", hide_float_equalities!)

"""
    show_float_equalities!(mod::LLVM.Module)

Let the comparisons read the numbers themselves again (see [`hide_float_equalities!`](@ref)).
"""
function show_float_equalities!(mod::LLVM.Module)::Nothing
    copies = LLVM.Function[]
    for f in mod.functions
        startswith(f.name, COMPARED_FLOAT) && push!(copies, f)
    end
    for f in copies
        for u in collect(f.uses)
            inst = u.user::LLVM.CallInst
            LLVM.replace_uses!(inst, inst.arguments[1])
            LLVM.erase!(inst)
        end
        LLVM.erase!(f)
    end
    return nothing
end

"""
    simplify_before_ad!(f::LLVM.Function)

InstSimplify for a function that is differentiated afterwards (see [`hide_float_equalities!`](@ref)).
"""
function simplify_before_ad!(f::LLVM.Function)::Nothing
    hide_float_equalities!(f)
    run!(InstSimplifyPass(), f)
    show_float_equalities!(f.parent)
    return nothing
end
