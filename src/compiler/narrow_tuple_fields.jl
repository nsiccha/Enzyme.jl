# If `cond` is (a cast of) the type of a checked field read from an immutable
# tuple, return that read and the tuple type.
function checked_tuple_field_typeof(@nospecialize(cond::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    cond = type_test_operand(cond)
    cond isa LLVM.CallInst || return nothing
    cf = cond.called_operand
    cf isa LLVM.Function && cf.name == "julia.typeof" || return nothing
    source = first(cond.arguments)
    source isa LLVM.CallInst || return nothing
    sf = source.called_operand
    sf isa LLVM.Function || return nothing
    sf.name in ("jl_get_nth_field_checked", "ijl_get_nth_field_checked") || return nothing
    legal, tuplety, _ = abs_typeof(first(source.arguments), enzyme_ctx)
    legal && tuplety <: Union{Tuple, NamedTuple} && isconcretetype(tuplety) || return nothing
    return source, tuplety
end

# Identify a runtime type test of a checked field from an immutable tuple.
function tuple_field_type_test(term::LLVM.Instruction, enzyme_ctx::Union{EnzymeContext, Nothing})
    if term isa LLVM.SwitchInst
        return checked_tuple_field_typeof(term.operands[1], enzyme_ctx)
    elseif term isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(term) == 2
        # Julia can lower a two-way type test to an equality branch instead
        # of a switch (notably with Julia 1.12).
        cmp = LLVM.Value(LLVM.API.LLVMGetCondition(term))
        cmp isa LLVM.ICmpInst || return nothing
        LLVM.API.LLVMGetICmpPredicate(cmp) in
            (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || return nothing
        # The other operand is the type tested against: a constant, or a load
        # of the global that holds it while Julia values stay symbolic until
        # the module is linked.
        lhs, rhs = cmp.operands
        source = checked_tuple_field_typeof(lhs, enzyme_ctx)
        source === nothing || return source
        return checked_tuple_field_typeof(rhs, enzyme_ctx)
    end
    return nothing
end

# Several tests can inspect the same wide tuple. Index its concrete field
# types once, without ever dereferencing an arbitrary case value.
function tuple_field_tags!(cache, @nospecialize(tuplety::Type))
    haskey(cache, tuplety) && return cache[tuplety]
    tags = Dict{UInt, DataType}()
    for i in 1:fieldcount(tuplety)
        T = fieldtype(tuplety, i)
        isconcretetype(T) && (tags[type_test_tag(T)] = T)
    end
    cache[tuplety] = tags
    return tags
end

# A type test proves the boxed layout on its matching edge. An inequality
# or a default edge need not identify a single remaining type.
function tuple_field_arm_types(term::LLVM.Instruction, tags, enzyme_ctx)
    types = Dict{LLVM.BasicBlock, DataType}()
    if term isa LLVM.SwitchInst
        for (value, dest) in term.cases
            tag = type_test_constant(value, enzyme_ctx)
            haskey(tags, tag) && (types[dest] = tags[tag])
        end
    else
        cmp = term.condition
        lhs, rhs = cmp.operands
        tag = type_test_constant(lhs, enzyme_ctx)
        tag === nothing && (tag = type_test_constant(rhs, enzyme_ctx))
        if haskey(tags, tag)
            eq = LLVM.API.LLVMGetICmpPredicate(cmp) == LLVM.IntPredicate.EQ
            types[term.successors[eq ? 1 : 2]] = tags[tag]
        end
    end
    return types
end

# Give each runtime type arm its own read from an immutable tuple. A boxed
# heterogeneous field otherwise shares one SSA value between distinct layouts,
# causing Enzyme's path-insensitive type analysis to combine their pointer depths.
# Preserve the original checked read and type test; only rematerialize the
# already-checked field where the original read strictly dominates the type arm,
# and only redirect uses that the new read dominates.
function narrow_tuple_fields!(mod::LLVM.Module, enzyme_ctx::EnzymeContext, seen::TypeTreeTable = TypeTreeTable())
    changed = 0
    tag_cache = IdDict{DataType, Dict{UInt, DataType}}()
    dl = string(mod.datalayout)
    for f in mod.functions
        bbs = collect(f.blocks)
        isempty(bbs) && continue
        tests = Tuple{LLVM.Instruction, LLVM.CallInst, DataType}[]
        for bb in bbs
            term = bb.terminator
            term === nothing && continue
            test = tuple_field_type_test(term, enzyme_ctx)
            test === nothing && continue
            push!(tests, (term, test...))
        end
        isempty(tests) && continue

        tree = LLVM.DomTree(f)
        for (term, source, tuplety) in tests
            tags = tuple_field_tags!(tag_cache, tuplety)
            types = tuple_field_arm_types(term, tags, enzyme_ctx)
            users = Set{LLVM.Value}()
            for use in source.uses
                push!(users, use.user)
            end
            for succ in Set(term.successors)
                source.parent != succ || continue
                anchor = nothing
                for inst in succ.instructions
                    inst isa LLVM.PHIInst && continue
                    anchor = inst
                    break
                end
                instruction_dominates(tree, source, anchor) || continue
                builder = IRBuilder()
                position!(builder, LLVM.before(anchor))
                clone = LLVM.Value(LLVM.API.LLVMInstructionClone(source))
                LLVM.API.LLVMInsertIntoBuilderWithName(builder, clone, "tuplefield.narrow")
                dispose(builder)
                replaced = false
                for user in users
                    # PHI operands are used on incoming edges, not in their block.
                    user isa LLVM.Instruction && !(user isa LLVM.PHIInst) || continue
                    instruction_dominates(tree, clone, user) || continue
                    for i in 1:length(user.operands)
                        if user.operands[i] == source
                            LLVM.API.LLVMSetOperand(user, i - 1, clone)
                            replaced = true
                        end
                    end
                end
                if replaced
                    # The original call often knows only that it returns a
                    # pointer. Give its clone the fields of the selected box
                    # only if no other edge can enter this block.
                    if haskey(types, succ) && length(LLVM.predecessors(succ)) == 1
                        tt = boxed_typetree(enzyme_ctx.world, types[succ], mod.context, dl, seen)
                        push!(clone.return_attributes, StringAttribute("enzyme_type", string(tt)))
                        dispose(tt)
                    end
                    changed += 1
                else
                    LLVM.API.LLVMInstructionEraseFromParent(clone)
                end
            end
        end
        dispose(tree)
    end
    return changed
end
