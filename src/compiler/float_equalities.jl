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

# `x <= 1` with an integer 1 reaches LLVM as `x < 1.0 | x == 1.0`. LLVM makes one comparison of the
# two, and Enzyme needs that to see which side of a `select` is not taken. It is done here, because
# LLVM no longer can once `x == 1.0` compares a copy.

# The conditions that `inst` joins, and whether one of them is enough. `||` and `&&` can be a `select`.
function joined_conditions(@nospecialize(inst::LLVM.Instruction))::Union{Nothing, Tuple{LLVM.Value, LLVM.Value, Bool}}
    if isa(inst, LLVM.OrInst) || isa(inst, LLVM.AndInst)
        return inst.operands[1], inst.operands[2], isa(inst, LLVM.OrInst)
    elseif isa(inst, LLVM.SelectInst)
        cond, yes, no = inst.operands
        isa(yes, LLVM.ConstantInt) && !LLVM.isnull(yes) && inst.value_type == LLVM.Int1Type() && return cond, no, true
        isa(no, LLVM.ConstantInt) && LLVM.isnull(no) && inst.value_type == LLVM.Int1Type() && return cond, yes, false
    end
    return nothing
end

compared_number(@nospecialize(val::LLVM.Value))::LLVM.Value = is_compared_float(val) ? val.arguments[1] : val

# A predicate is the sum of the outcomes it holds for: equal 1, greater 2, less 4, unordered 8.
swapped_predicate(bits::UInt32)::UInt32 = (bits & 0x09) | ((bits & 0x02) << 1) | ((bits & 0x04) >> 1)

function join_float_comparisons!(f::LLVM.Function)::Bool
    joins = LLVM.Instruction[]
    for bb in f.blocks, inst in bb.instructions
        joined_conditions(inst) === nothing || push!(joins, inst)
    end
    changed = false
    isempty(joins) && return changed
    @dispose builder = LLVM.IRBuilder() begin
        for inst in joins
            left, right, either = joined_conditions(inst)::Tuple{LLVM.Value, LLVM.Value, Bool}
            isa(left, LLVM.FCmpInst) && isa(right, LLVM.FCmpInst) && left != right || continue
            a, b = compared_number(left.operands[1]), compared_number(left.operands[2])
            c, d = compared_number(right.operands[1]), compared_number(right.operands[2])
            p, q = UInt32(left.predicate), UInt32(right.predicate)
            if a == d && b == c
                q = swapped_predicate(q)
            elseif !(a == c && b == d)
                continue
            end
            position!(builder, LLVM.before(inst))
            both = LLVM.fcmp!(builder, LLVM.API.LLVMRealPredicate(either ? p | q : p & q), a, b)
            LLVM.replace_uses!(inst, both)
            LLVM.erase!(inst)
            for old in (left, right)
                isempty(old.uses) && LLVM.erase!(old)
            end
            changed = true
        end
    end
    return changed
end

"""
    hide_float_equalities!(f::LLVM.Function)::Bool
    hide_float_equalities!(mod::LLVM.Module)

Let each comparison of floating-point numbers for equality compare copies LLVM cannot see through,
until [`show_float_equalities!`](@ref). A copy of a number that is a constant by now becomes that
constant.
"""
function hide_float_equalities!(f::LLVM.Function)::Bool
    joined = join_float_comparisons!(f)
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
    isempty(found) && return joined || !isempty(known)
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
