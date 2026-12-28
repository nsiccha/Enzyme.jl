# Strip only casts that preserve the complete type tag. In particular, a
# truncated ptrtoint is not an exact type comparison.
function type_test_operand(@nospecialize(v::LLVM.Value))
    for _ in 1:32
        if v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            v = v.operands[1]
        elseif v isa LLVM.PtrToIntInst && v.value_type == LLVM.IntType(Sys.WORD_SIZE)
            v = v.operands[1]
        elseif v isa LLVM.CallInst && v.called_operand isa LLVM.Function &&
                v.called_operand.name == "julia.pointer_from_objref"
            v = first(v.arguments)
        else
            return v
        end
    end
    return nothing
end

# Read an address without interpreting it as a Julia object: an arbitrary
# pointer compared with typeof need not point to a valid object at all.
function type_test_constant(@nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    for _ in 1:32
        if v isa LLVM.ConstantInt
            v.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
            return convert(UInt, v)
        elseif v isa LLVM.PointerNull
            return UInt(0)
        elseif v isa LLVM.PtrToIntInst || v isa LLVM.ConstantExpr && v.opcode == LLVM.Opcode.PtrToInt
            # LLVM drops the conversions of both addresses only where it sees the comparison.
            v.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
            v = v.operands[1]
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            v = v.operands[1]
        elseif v isa LLVM.ConstantExpr && v.opcode in
                (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.IntToPtr)
            v = v.operands[1]
        elseif v isa LLVM.GlobalVariable
            found = named_global(v, inserted_values(enzyme_ctx))
            found === nothing && return nothing
            T = something(found)
            return T isa Type ? UInt(unsafe_to_pointer(T)) : nothing
        elseif v isa LLVM.LoadInst && v.operands[1] isa LLVM.GlobalVariable
            found = julia_value_of_slot(v.operands[1], enzyme_ctx)
            found === nothing && return nothing
            T = something(found)
            return T isa Type ? UInt(unsafe_to_pointer(T)) : nothing
        else
            return nothing
        end
    end
    return nothing
end

# julia.typeof produces the GC header tag, which is a small integer for some
# built-in types and the datatype address otherwise. Do not confuse that tag
# with the datatype pointer returned by the Julia-level typeof function.
function type_test_tag(@nospecialize(T::Type))
    address = UInt(unsafe_to_pointer(T))
    small_types = Ptr{UInt}(cglobal(:jl_small_typeof))
    for tag in 0:(JL_MAX_TAGS - 1)
        if unsafe_load(small_types, (tag << 4) ÷ sizeof(UInt) + 1) == address
            return UInt(tag << 4)
        end
    end
    return address
end

# A loop may carry several concrete types through a cycle of PHIs and selects.
# An exact type test is constant only when every leaf gives the same answer.
# Unknown leaves, conflicting answers and exhausted budgets preserve the test.
function constant_type_test(@nospecialize(root::LLVM.Value), target::UInt, enzyme_ctx::Union{EnzymeContext, Nothing})
    todo = LLVM.Value[root]
    seen = Set{LLVM.Value}()
    result = nothing
    budget = 256
    while !isempty(todo)
        v = pop!(todo)
        v in seen && continue
        push!(seen, v)
        if v isa LLVM.PHIInst
            budget -= length(v.incoming)
            budget >= 0 || return nothing
            for (value, _) in v.incoming
                push!(todo, value)
            end
        elseif v isa LLVM.SelectInst
            budget -= 2
            budget >= 0 || return nothing
            push!(todo, v.operands[2], v.operands[3])
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            budget -= 1
            budget >= 0 || return nothing
            push!(todo, v.operands[1])
        else
            legal, T, _ = abs_typeof(v, enzyme_ctx)
            legal && isconcretetype(T) || return nothing
            answer = type_test_tag(T) == target
            result === nothing || result == answer || return nothing
            result = answer
        end
    end
    return result
end

# Remove impossible type arms before Enzyme's path-insensitive type analysis
# combines their incompatible object layouts with the reachable ones.
function fold_type_tests!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})
    changed = 0
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.ICmpInst || continue
        pred = LLVM.API.LLVMGetICmpPredicate(inst)
        pred in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || continue
        lhs, rhs = inst.operands
        for (value, constant) in ((lhs, rhs), (rhs, lhs))
            value = type_test_operand(value)
            value isa LLVM.CallInst || continue
            callee = value.called_operand
            callee isa LLVM.Function && callee.name == "julia.typeof" || continue
            target = type_test_constant(constant, enzyme_ctx)
            target === nothing && continue
            answer = constant_type_test(first(value.arguments), target, enzyme_ctx)
            answer === nothing && continue
            replace_uses!(inst, LLVM.ConstantInt(pred == LLVM.IntPredicate.EQ ? answer : !answer))
            changed += 1
            break
        end
    end
    if changed > 0
        run!(SimplifyCFGPass(), mod)
    end
    return changed
end

# The concrete type that a tag is compared with, if it comes from a global of the module.
function tested_with(@nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    while v isa LLVM.ConstantExpr && v.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.PtrToInt)
        v = v.operands[1]
    end
    found = v isa LLVM.GlobalVariable ? named_global(v, inserted_values(enzyme_ctx)) :
        v isa LLVM.LoadInst && v.operands[1] isa LLVM.GlobalVariable ? julia_value_of_slot(v.operands[1], enzyme_ctx) : nothing
    found === nothing && return nothing
    T = something(found)
    return T isa DataType && isconcretetype(T) ? T : nothing
end

# The type that `object` has where `inst` runs, as a test of its type (`julia.typeof`) before it has succeeded.
# LLVM may merge objects of which the code has only an abstract type, such as those of an abstract field, and
# the test is then all that tells the type.
function tested_type(@nospecialize(object::LLVM.Value), inst::LLVM.Instruction, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    todo = LLVM.Value[]
    for u in object.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand isa LLVM.Function && call.called_operand.name == "julia.typeof" && push!(todo, call)
    end
    while !isempty(todo)
        tag = pop!(todo)
        for u in tag.uses
            user = u.user
            if user isa LLVM.ICmpInst
                pred = LLVM.API.LLVMGetICmpPredicate(user)
                pred in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || continue
                lhs, rhs = user.operands
                T = tested_with(lhs == tag ? rhs : lhs, enzyme_ctx)
                T === nothing || !runs_after_test(user, pred == LLVM.IntPredicate.EQ, inst) || return T
            elseif type_test_operand(user) == type_test_operand(tag)
                push!(todo, user)
            end
        end
    end
    return nothing
end

# Whether `inst` only runs after a branch in which the condition `test` was `answer`.
function runs_after_test(test::LLVM.ICmpInst, answer::Bool, inst::LLVM.Instruction)::Bool
    for u in test.uses
        branch = u.user
        branch isa LLVM.BrInst && LLVM.isconditional(branch) || continue
        taken, other = answer ? branch.successors : reverse(collect(branch.successors))
        # Otherwise one can also reach that block without the test.
        taken != other && count(Returns(true), Iterators.take(taken.predecessors, 2)) == 1 || continue
        taken == inst.parent && return true
        after = @dispose tree = LLVM.DomTree(inst.parent.parent) begin
            LLVM.dominates(tree, taken, inst.parent)
        end
        after && return true
    end
    return false
end
