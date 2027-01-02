# Julia can represent a union by selecting between values with different layouts.
# Before path-insensitive type analysis, specialize uses whose control condition
# proves which input was selected. For example, a conditional integer/float
# payload must be selected before its sitofp/bitcast, not after both casts.
# The same proof removes contradictory tag branches, whose unreachable boxing
# paths would otherwise merge incompatible layouts into a pointer PHI.
#
# The payload of a union of numbers reaches its uses in three forms, and each is
# read one outcome at a time: a select; a PHI of the edges of one branch, whether
# or not the selected input is available at the use (`y::Float64 = c ? sqrt(x) :
# 0` merges the bits of a call's result with an integer); and a load through a
# select of two addresses (`c ? ks[i] : xs[i]`). The last two only apply to a
# number that is demonstrably read as both an integer and a float. A pointer
# PHI can also join two layouts when it chooses between a stack slot and a box.
# Two boxed members can also share a PHI that forwards each reference to
# a different successor on a repeat of the branch that chose it.
#
# A PHI of two objects of different types is read the same way. A function that
# returns its argument, a view, or else a new vector merges them, and each repeat
# of its test hands the object to the method for its type. The objects exist only
# in their arms, so each reader gets a PHI of the edges of its own outcome.

function select_condition_expression(@nospecialize(value::LLVM.Value))
    return value isa LLVM.ICmpInst || value isa LLVM.TruncInst ||
        value isa LLVM.ZExtInst || value isa LLVM.SExtInst ||
        value isa LLVM.AndInst || value isa LLVM.OrInst || value isa LLVM.XorInst
end

# Recognize small integer predicates of a single SSA value (e.g. Julia's union
# tag tests `tag < 0` and `(tag & 127) == 1`). Unknown expressions stay opaque.
function select_condition_leaf(@nospecialize(value::LLVM.Value), depth::Int = 8)
    depth == 0 && return nothing
    value isa LLVM.ConstantInt && return nothing
    if select_condition_expression(value)
        result = nothing
        for operand in value.operands
            operand isa LLVM.ConstantInt && continue
            leaf = select_condition_leaf(operand, depth - 1)
            leaf === nothing && return nothing
            result === nothing || result == leaf || return nothing
            result = leaf
        end
        return result
    end
    return value
end

function evaluate_select_condition(@nospecialize(value), @nospecialize(variable), @nospecialize(constant), depth::Int = 8)
    value == variable && return constant
    value isa LLVM.ConstantInt && return value
    depth == 0 && return nothing
    if value isa LLVM.ICmpInst || value isa LLVM.AndInst ||
            value isa LLVM.OrInst || value isa LLVM.XorInst
        lhs = evaluate_select_condition(value.operands[1], variable, constant, depth - 1)
        rhs = evaluate_select_condition(value.operands[2], variable, constant, depth - 1)
        lhs isa LLVM.ConstantInt && rhs isa LLVM.ConstantInt || return nothing
        # IRBuilder folds constant integer operands on all supported LLVM
        # versions; the older LLVMConst* entry points were removed in LLVM 18/19.
        builder = IRBuilder()
        result = if value isa LLVM.ICmpInst
            LLVM.icmp!(builder, LLVM.API.LLVMGetICmpPredicate(value), lhs, rhs)
        elseif value isa LLVM.AndInst
            LLVM.and!(builder, lhs, rhs)
        elseif value isa LLVM.OrInst
            LLVM.or!(builder, lhs, rhs)
        else
            LLVM.xor!(builder, lhs, rhs)
        end
        dispose(builder)
        return result
    elseif value isa LLVM.TruncInst || value isa LLVM.ZExtInst || value isa LLVM.SExtInst
        operand = evaluate_select_condition(value.operands[1], variable, constant, depth - 1)
        operand isa LLVM.ConstantInt || return nothing
        builder = IRBuilder()
        result = if value isa LLVM.TruncInst
            LLVM.trunc!(builder, operand, value.value_type)
        elseif value isa LLVM.ZExtInst
            LLVM.zext!(builder, operand, value.value_type)
        else
            LLVM.sext!(builder, operand, value.value_type)
        end
        dispose(builder)
        return result
    end
    return nothing
end

# An overapproximation of all possible values. Follow aggregate return tags only
# through non-interposable definitions. An unknown leaf, including a parameter,
# undef or poison, invalidates the proof. The work and aggregate paths are bounded
# even for cyclic PHIs, recursive calls and very large functions.
#
# Paths hold `UInt32` indices, and their type says so. Comparing two paths of type `Tuple`
# calls `==(::Tuple, ::Tuple)`, which a package that adds `==` for some tuple (DataStructures
# does) invalidates, and with it every compiler function that reaches this pass.
const SelectPath = Tuple{Vararg{UInt32}}

# Whether two paths agree in their first `n` indices, and a path without its first `n`.
# Slicing with a range allocates an array of unknown type through `similar`, which a package
# that adds array types (CategoricalArrays) invalidates.
function same_select_prefix(a::SelectPath, b::SelectPath, n::Int)
    for i in 1:n
        a[i] === b[i] || return false
    end
    return true
end

function drop_select_prefix(path::SelectPath, n::Int)::SelectPath
    for _ in 1:n
        path = Base.tail(path)
    end
    return path
end

function finite_select_values(@nospecialize(root::LLVM.Value), part::SelectPath = ())
    todo = Tuple{LLVM.Value, SelectPath}[(root, part)]
    seen = Set{Tuple{LLVM.Value, SelectPath}}()
    result = LLVM.ConstantInt[]
    budget = 256
    while !isempty(todo)
        value, path = pop!(todo)
        (value, path) in seen && continue
        push!(seen, (value, path))
        budget -= 1
        budget >= 0 && length(path) <= 8 || return nothing
        if value isa LLVM.ConstantInt && isempty(path)
            value in result || push!(result, value)
        elseif value isa LLVM.PHIInst
            for (incoming, _) in value.incoming
                length(todo) < budget || return nothing
                push!(todo, (incoming, path))
            end
        elseif value isa LLVM.SelectInst
            push!(todo, (value.operands[2], path), (value.operands[3], path))
        elseif value isa LLVM.ExtractValueInst
            LLVM.API.LLVMGetNumIndices(value) <= 8 || return nothing
            indices = Tuple(unsafe_wrap(Array, LLVM.API.LLVMGetIndices(value), Int(LLVM.API.LLVMGetNumIndices(value))))::SelectPath
            push!(todo, (value.operands[1], (indices..., path...)))
        elseif value isa LLVM.InsertValueInst && !isempty(path)
            LLVM.API.LLVMGetNumIndices(value) <= 8 || return nothing
            indices = Tuple(unsafe_wrap(Array, LLVM.API.LLVMGetIndices(value), Int(LLVM.API.LLVMGetNumIndices(value))))::SelectPath
            same = same_select_prefix(path, indices, min(length(indices), length(path)))
            if length(indices) <= length(path) && same
                push!(todo, (value.operands[2], drop_select_prefix(path, length(indices))))
            elseif !same
                push!(todo, (value.operands[1], path))
            else
                return nothing
            end
        elseif value isa LLVM.ConstantStruct && !isempty(path)
            # `ret { ptr, i8 } { ptr null, i8 2 }`: Julia returns a union's number in its slot.
            push!(todo, (value.operands[Int(path[1]) + 1], drop_select_prefix(path, 1)))
        elseif value isa LLVM.CallInst && value.called_operand isa LLVM.Function
            fn = value.called_operand
            fn.linkage in (LLVM.API.LLVMInternalLinkage, LLVM.API.LLVMPrivateLinkage) || return nothing
            found = false
            for bb in fn.blocks
                budget -= 1
                budget >= 0 || return nothing
                term = bb.terminator
                term isa LLVM.RetInst && !isempty(term.operands) || continue
                push!(todo, (term.operands[1], path))
                found = true
            end
            found || return nothing
        else
            folded = isempty(path) ? evaluate_select_condition(value, nothing, nothing) : nothing
            folded isa LLVM.ConstantInt || return nothing
            folded in result || push!(result, folded)
        end
    end
    return isempty(result) ? nothing : result
end

function implied_select_condition(@nospecialize(target), @nospecialize(condition), taken::Bool, domains)
    target == condition && return taken
    variable = select_condition_leaf(target)
    variable === nothing && return nothing
    if !haskey(domains, variable)
        domains[variable] = finite_select_values(variable)
    end
    values = domains[variable]
    values === nothing && return nothing
    answer = nothing
    for value in values
        branch = evaluate_select_condition(condition, variable, value)
        branch isa LLVM.ConstantInt || return nothing
        convert(Bool, branch) == taken || continue
        selected = evaluate_select_condition(target, variable, value)
        selected isa LLVM.ConstantInt || return nothing
        current = convert(Bool, selected)
        answer === nothing || answer == current || return nothing
        answer = current
    end
    return answer
end

# Cache both successful and failed proofs; a shared tag can have many uses.
function cached_select_condition(@nospecialize(target), @nospecialize(condition), taken::Bool, domains, proofs)
    key = (target, condition, taken)
    if !haskey(proofs, key)
        proofs[key] = implied_select_condition(target, condition, taken, domains)
    end
    return proofs[key]
end

function known_condition_at_use(@nospecialize(condition), @nospecialize(user), @nospecialize(local_condition), local_taken::Bool, tree, tests, domains, proofs)
    # The condition of a select that this pass has already decided.
    condition isa LLVM.ConstantInt && return convert(Bool, condition)
    selected = local_condition === nothing ? nothing :
        cached_select_condition(condition, local_condition, local_taken, domains, proofs)
    if selected === nothing
        leaf = something(select_condition_leaf(condition), condition)
        if haskey(tests, leaf)
            for (branch_condition, anchor, taken) in tests[leaf]
                anchor == user || instruction_dominates(tree, anchor, user) || continue
                selected = cached_select_condition(condition, branch_condition, taken, domains, proofs)
                selected === nothing || break
            end
        end
    end
    return selected
end

# A bitcast between an integer and a floating-point number: the same bits read
# as the other class.
function number_bitcast(@nospecialize(value::LLVM.Value))
    value isa LLVM.BitCastInst || return false
    from, to = (value.operands[1]).value_type, value.value_type
    return (from isa LLVM.IntegerType && to isa LLVM.FloatingPointType) ||
        (from isa LLVM.FloatingPointType && to isa LLVM.IntegerType)
end

# Whether a use of `value` reads its bits as the other class of number, also
# behind a change of integer width (a `Float32` in a wider payload).
function payload_read(@nospecialize(value::LLVM.Value), depth::Int)
    for use in value.uses
        user = use.user
        number_bitcast(user) && return true
        if depth > 0 && (user isa LLVM.TruncInst || user isa LLVM.ZExtInst || user isa LLVM.SExtInst)
            payload_read(user, depth - 1) && return true
        end
    end
    return false
end

# Whether `value` holds the bits of the other class of number.
function payload_write(@nospecialize(value::LLVM.Value), depth::Int)
    number_bitcast(value) && return true
    if depth > 0 && (value isa LLVM.TruncInst || value isa LLVM.ZExtInst || value isa LLVM.SExtInst)
        return payload_write(value.operands[1], depth - 1)
    end
    return false
end

# Whether `value` is a load that reads back, as another type of number, what the
# store just before it in the same block wrote to the same address. The stack
# slot of an unboxed union holds one member at a time: Julia stores a `Float32`
# there on one path and reads the slot as a `Float64` on another, and GVN moves
# that read up into the `Float32` path, where no use observes its value. Type
# analysis then sees the slot hold a `float` and a `double` at once.
function reread_payload(@nospecialize(value::LLVM.Value))
    value isa LLVM.LoadInst || return false
    ty = value.value_type
    ty isa LLVM.IntegerType || ty isa LLVM.FloatingPointType || return false
    address = pointer_cast_source(value.operands[1])
    inst = value
    for _ in 1:32
        previous = LLVM.API.LLVMGetPreviousInstruction(inst)
        previous == C_NULL && return false
        inst = LLVM.Instruction(previous)
        if inst isa LLVM.StoreInst
            pointer_cast_source(inst.operands[2]) == address || return false
            stored = (inst.operands[1]).value_type
            return stored != ty && (stored isa LLVM.IntegerType || stored isa LLVM.FloatingPointType)
        end
        # Anything else that may write memory ends the search.
        (
            inst isa LLVM.CallBase || inst isa LLVM.AtomicRMWInst ||
                inst isa LLVM.AtomicCmpXchgInst || inst isa LLVM.FenceInst
        ) && return false
    end
    return false
end

# Whether `value`, a PHI or a load, is the payload of a union of numbers: an
# integer or a float that also holds, or is also read as, the other class, or a
# PHI that takes a slot written as one type of number and read back as another.
function number_payload(@nospecialize(value::LLVM.Instruction))
    ty = value.value_type
    ty isa LLVM.IntegerType || ty isa LLVM.FloatingPointType || return false
    payload_read(value, 3) && return true
    if value isa LLVM.PHIInst
        for (incoming, _) in value.incoming
            (payload_write(incoming, 3) || reread_payload(incoming)) && return true
        end
    end
    return false
end

# Whether `phi` is the address of a number that is read as an integer and as a float, as its PHI would be if each
# edge loaded it.
function payload_address(phi::LLVM.PHIInst)
    phi.value_type isa LLVM.PointerType || return false
    for use in phi.uses
        user = use.user
        user isa LLVM.LoadInst && number_payload(user) && return true
    end
    return false
end

# Julia can keep an unboxed union member on the stack and the other in a box.
# Type and bounds checks can give the box several paths to the merge. Look
# for a single edge carrying a stack slot before doing the branch proof.
function stack_union_payload(phi::LLVM.PHIInst)
    phi.value_type isa LLVM.PointerType || return false
    stack = false
    for input in phi.operands
        source = pointer_cast_source(input)
        if source isa LLVM.AllocaInst
            stack && return false
            stack = true
        elseif !(source isa LLVM.CallInst)
            return false
        end
    end
    return stack
end

# A reference forwarded to PHIs in both successors of a conditional branch.
# Look for this use before walking the arms of a general pointer merge.
function forwarded_reference(phi::LLVM.PHIInst)
    ty = phi.value_type
    ty isa LLVM.PointerType && ty.addrspace == Tracked || return false
    term = phi.parent.terminator
    term isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(term) == 2 || return false
    left = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 0))
    right = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 1))
    left != right || return false
    seen_left = seen_right = false
    for use in phi.uses
        user = use.user
        user isa LLVM.PHIInst || return false
        user.parent == left || user.parent == right || return false
        seen_left |= user.parent == left
        seen_right |= user.parent == right
    end
    return seen_left && seen_right
end

# Whether a PHI merges objects of different types, such as a view and a new vector.
# Only edges whose object has a known concrete type count: references that may well
# share one layout keep their PHI.
function mixed_object_types(phi::LLVM.PHIInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    ty = phi.value_type
    ty isa LLVM.PointerType && ty.addrspace == Tracked || return false
    known = nothing
    previous = nothing
    for (value, _) in phi.incoming
        value == previous && continue
        previous = value
        legal, T, _ = abs_typeof(value, enzyme_ctx)
        legal && Base.isconcretetype(T) || continue
        known === nothing || known === T || return true
        known = T
    end
    return false
end

# The conditional branch of a closed diamond: its two successors are the only
# predecessors of `merge`, each entered by the branch alone and each ending in a
# jump to `merge`.
function conditioned_diamond(merge::LLVM.BasicBlock, preds::Vector{LLVM.BasicBlock}, predecessors)
    length(preds) == 2 && preds[1] != preds[2] || return nothing
    above = conditioned_predecessors!(predecessors, preds[1])
    length(above) == 1 || return nothing
    other = conditioned_predecessors!(predecessors, preds[2])
    length(other) == 1 && other[1] == above[1] || return nothing
    above[1] == merge && return nothing
    for arm in preds
        jump = arm.terminator
        jump isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(jump) == 1 || return nothing
    end
    branch = above[1].terminator
    branch isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(branch) == 2 || return nothing
    taken = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(branch, 0))
    taken in preds && LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(branch, 1)) in preds || return nothing
    return (branch, taken == preds[1])
end

function conditioned_predecessors!(predecessors, block::LLVM.BasicBlock)
    if !haskey(predecessors, block)
        predecessors[block] = collect(LLVM.predecessors(block))
    end
    return predecessors[block]
end

# Whether every path to the end of `block` passes through `above`.
function conditioned_block_dominates(tree, above::LLVM.BasicBlock, block::LLVM.BasicBlock)
    above == block && return true
    for anchor in above.instructions
        return instruction_dominates(tree, anchor, block.terminator)
    end
    return false
end

# Whether `entry` starts an arm of the branch that ends `from`: nothing but that
# branch enters it from outside. Its other predecessors, if any, are the latches
# of a loop it heads.
function conditioned_arm_entry(tree, predecessors, from::LLVM.BasicBlock, entry::LLVM.BasicBlock)
    for candidate in conditioned_predecessors!(predecessors, entry)
        candidate == from && continue
        conditioned_block_dominates(tree, entry, candidate) || return false
    end
    return true
end

# The edges of conditional branches that reach `merge` through `pred` alone: the
# edge from the branching block straight into the merge, or an edge into an arm.
# An arm starts at a block that only this edge enters and that every path to
# `pred` passes, so it runs only after its edge was taken. It may hold calls,
# loads, loops, branches of its own and exits that never return (a bounds or a
# domain error).
#
# The walk up from `pred` only proposes edges, and the dominator tree accepts
# them. It leaves a loop through its entry and an inner merge through one of its
# sides, and it is bounded, so the cost of a function stays linear in its size.
function conditioned_arm_edges!(edges, pred::LLVM.BasicBlock, merge::LLVM.BasicBlock, predecessors, tree)
    empty!(edges)
    block, target = pred, merge
    for _ in 1:32
        term = block.terminator
        if term isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(term) == 2
            taken = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 0))
            other = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 1))
            if taken != other && (taken == target || other == target)
                proven = target == merge ||
                    (conditioned_arm_entry(tree, predecessors, block, target) && conditioned_block_dominates(tree, target, pred))
                proven && push!(edges, (term, taken == target))
            end
        end
        above = conditioned_predecessors!(predecessors, block)
        next = nothing
        for candidate in above
            # A predecessor the block does not dominate lies outside its loop.
            if length(above) == 1 || !conditioned_block_dominates(tree, block, candidate)
                next = candidate
                break
            end
        end
        (next === nothing || next == merge) && break
        block, target = next, block
    end
    return edges
end

# Julia can carry an object and its type test through a loop as two PHIs.
# For example, a vector on entry and a row view on the backedge go to different
# methods, one as an object and the other through a cast. The Boolean PHI says
# which input arrived on this iteration, even though no earlier branch chose it.
function record_tagged_references!(phis, merge::LLVM.BasicBlock)
    branch = merge.terminator
    branch isa LLVM.BrInst && LLVM.isconditional(branch) || return
    tag = branch.condition
    tag isa LLVM.PHIInst && tag.parent == merge || return
    length(tag.incoming) == 2 || return
    (a, first), (b, second) = tag.incoming
    a isa LLVM.ConstantInt && b isa LLVM.ConstantInt && a != b && first != second || return
    left, right = branch.successors
    left != right || return
    for phi in merge.instructions
        phi isa LLVM.PHIInst || break
        ty = phi.value_type
        ty isa LLVM.PointerType && ty.addrspace == Tracked || continue
        cast_left = cast_right = call_left = call_right = false
        for use in phi.uses
            user = use.user
            if user isa LLVM.AddrSpaceCastInst || user isa LLVM.BitCastInst
                cast_left |= user.parent == left
                cast_right |= user.parent == right
            elseif user isa LLVM.CallInst
                call_left |= user.parent == left
                call_right |= user.parent == right
            end
        end
        if (cast_left && call_right) || (cast_right && call_left)
            phis[phi] = (tag, [first, second], Bool[convert(Bool, a), convert(Bool, b)], true)
        end
    end
    return
end

# Recognize a merge whose PHIs have the same selection condition as a select,
# even when calls or stores prevent LLVM from folding the branch itself.
#
# The recorded flag tells whether a use may read the PHI by its edges when the
# selected input is not available there: only for a merge of two layouts.
#
# Every PHI of a closed diamond is recorded. For the union layouts above,
# also accept a merge where every predecessor lies behind one edge of the
# same conditional branch, with at least one predecessor on each edge:
# a branch that jumps to the merge on one side (`y = c ? f(x) : 0`
# with a constant arm), or an arm that reaches the merge from several of its own
# blocks. A path that took the other edge has to pass the branch again before it
# can arrive through an arm's predecessor, because it has to enter the arm first,
# and only the branch enters it. The merge therefore runs with the decision the
# branch made last, also inside a loop.
function record_conditioned_phis!(phis, merge::LLVM.BasicBlock, predecessors, edges, tree, enzyme_ctx::Union{EnzymeContext, Nothing})
    has_phi = false
    for inst in merge.instructions
        has_phi = inst isa LLVM.PHIInst
        break
    end
    has_phi || return
    preds = conditioned_predecessors!(predecessors, merge)
    diamond = conditioned_diamond(merge, preds, predecessors)
    if diamond !== nothing
        branch, first_taken = diamond
        condition = LLVM.Value(LLVM.API.LLVMGetCondition(branch))
        sides = Bool[first_taken, !first_taken]
        for phi in merge.instructions
            phi isa LLVM.PHIInst || break
            phis[phi] = (condition, preds, sides, number_payload(phi) || mixed_object_types(phi, enzyme_ctx))
        end
        return
    end
    2 <= length(preds) <= length(edges) || return
    length(preds) == 2 && record_tagged_references!(phis, merge)
    payloads = false
    for phi in merge.instructions
        phi isa LLVM.PHIInst || break
        if number_payload(phi) || stack_union_payload(phi) || forwarded_reference(phi) || payload_address(phi) || mixed_object_types(phi, enzyme_ctx)
            payloads = true
            break
        end
    end
    payloads && allunique(preds) || return
    for index in 1:length(preds)
        isempty(conditioned_arm_edges!(edges[index], preds[index], merge, predecessors, tree)) && return
    end
    for (branch, taken) in edges[1]
        sides = Bool[taken]
        for index in 2:length(preds)
            for (other, other_taken) in edges[index]
                if other == branch
                    push!(sides, other_taken)
                    break
                end
            end
            length(sides) == index || break
        end
        length(sides) == length(preds) && any(sides) && !all(sides) || continue
        condition = LLVM.Value(LLVM.API.LLVMGetCondition(branch))
        for phi in merge.instructions
            phi isa LLVM.PHIInst || break
            mixed = number_payload(phi) || mixed_object_types(phi, enzyme_ctx)
            if mixed || stack_union_payload(phi) || forwarded_reference(phi) || payload_address(phi)
                phis[phi] = (condition, preds, sides, mixed)
            end
        end
        return
    end
    return
end

# A PHI reads its operand on an incoming edge. Even if the successor has
# other predecessors (e.g. a loop ran zero times), this edge knows which
# reference arrived when the merge repeats the branch that selected it.
function specialize_forwarded_reference!(phi::LLVM.PHIInst, phis, edge_phis, tree)
    haskey(phis, phi) && forwarded_reference(phi) || return 0
    condition, blocks, sides, _ = phis[phi]
    merge = phi.parent
    term = merge.terminator
    LLVM.Value(LLVM.API.LLVMGetCondition(term)) == condition || return 0
    taken = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 0))
    changed = 0
    for use in collect(phi.uses)
        user = use.user
        for (index, (input, block)) in enumerate(user.incoming)
            input == phi && block == merge || continue
            selected = user.parent == taken
            value = conditioned_edge_value(phi, blocks, sides, selected)
            if value === nothing || (value isa LLVM.Instruction && !instruction_dominates(tree, value, term))
                value = conditioned_edge_phi!(edge_phis, phi, condition, blocks, sides, selected)
            end
            LLVM.API.LLVMSetOperand(user, index - 1, value)
            changed += 1
        end
    end
    return changed
end

# Whether the edge from `block` into the merge is taken when the condition holds.
function conditioned_edge_side(blocks::Vector{LLVM.BasicBlock}, sides::Vector{Bool}, block::LLVM.BasicBlock)
    for index in 1:length(blocks)
        blocks[index] == block && return sides[index]
    end
    return false
end

# The value a PHI takes when the condition is `selected`, where a single edge
# carries it.
function conditioned_edge_value(phi::LLVM.PHIInst, blocks::Vector{LLVM.BasicBlock}, sides::Vector{Bool}, selected::Bool)
    found = nothing
    for (value, block) in phi.incoming
        conditioned_edge_side(blocks, sides, block) == selected || continue
        found === nothing || return nothing
        found = value
    end
    return found
end

# Recreate `cast` on another input, at the builder's position. A constant input
# is folded, so that the payload of a constant arm becomes the number it stands
# for. LLVM 18 and later carry the integer arm of a floating-point union as the
# `double` constant with the integer's bits. A cast instruction that read it back
# as an integer would give that one value both layouts again.
function recast_conditioned_value!(builder, @nospecialize(cast::LLVM.Instruction), @nospecialize(input::LLVM.Value), name::String)
    if input isa LLVM.ConstantInt || input isa LLVM.ConstantFP
        return LLVM.Value(LLVM.API.LLVMBuildCast(builder, LLVM.API.LLVMGetInstructionOpcode(cast), input, cast.value_type, name))
    end
    clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(cast))
    LLVM.API.LLVMSetOperand(clone, 0, input)
    LLVM.API.LLVMInsertIntoBuilderWithName(builder, clone, name)
    return clone
end

# A selected PHI input need not dominate the use. Only recreate casts whose
# source is available there; never speculate a load, call, or allocation from
# the selected arm. The original arm and its side effects remain in place.
function available_conditioned_value!(builder, @nospecialize(value), @nospecialize(user), tree, depth::Int)
    value isa LLVM.Instruction || return value
    instruction_dominates(tree, value, user) && return value
    depth == 0 && return nothing
    LLVM.API.LLVMIsACastInst(value) != C_NULL || return nothing
    input = available_conditioned_value!(builder, value.operands[1], user, tree, depth - 1)
    input === nothing && return nothing
    return recast_conditioned_value!(builder, value, input, "phi.cast")
end

# The value a PHI takes on the edges of one outcome, for an input that its arm
# computes (the result of a call or a load) and that is therefore not available
# at the use, or for an arm that reaches the merge on several edges. Nothing
# moves and nothing is speculated: the arm still computes the value where it
# did. The edges of the other outcome contribute a placeholder, which no use that
# proved the selection observes, so the new PHI carries one layout where the
# original merged two.
function conditioned_edge_phi!(edge_phis, phi::LLVM.PHIInst, @nospecialize(condition::LLVM.Value), blocks::Vector{LLVM.BasicBlock}, sides::Vector{Bool}, selected::Bool)
    key = (phi, condition, selected)
    haskey(edge_phis, key) && return edge_phis[key]
    ty = phi.value_type
    # A null reference is safe for the garbage collector to visit.
    placeholder = ty isa LLVM.PointerType ? LLVM.null(ty) : LLVM.UndefValue(ty)
    builder = IRBuilder()
    position!(builder, LLVM.before(phi))
    edge = phi!(builder, ty, "phi.edge")
    for (value, block) in phi.incoming
        push!(edge.incoming, (conditioned_edge_side(blocks, sides, block) == selected ? value : placeholder, block))
    end
    dispose(builder)
    edge_phis[key] = edge
    return edge
end

# A loop can carry the bits of a union beside the test of which member they are. Loop rotation
# can move the selection to each incoming edge:
#   bits = phi(select(a, x, i), select(b, y, j))
#   test = phi(a, b)
# A use on the true arm of test reads phi(x, y), and the false arm reads
# phi(i, j). On an edge whose member is known, the test is a constant, as where a sum starts from
# the integer 0 and is a float from then on:
#   bits = phi(0, x)
#   test = phi(true, false)
# Here the true arm reads the 0, and the false arm reads x. Match the edges by predecessor,
# not by their order. Keep the PHI even on a backedge whose operand is also available in this
# iteration.
function conditioned_select_phi!(edge_phis, phi::LLVM.PHIInst, test::LLVM.PHIInst, taken::Bool)
    phi.parent == test.parent && 2 <= length(phi.incoming) <= 8 || return phi
    number_payload(phi) || return phi
    # Two tests can read one payload, such as "is it an integer" and "is it a float".
    key = (phi, test, taken)
    haskey(edge_phis, key) && return edge_phis[key]
    inputs = LLVM.Value[]
    kept = nothing
    several = false
    for (input, pred) in phi.incoming
        tested = phi_value_from(test, pred)
        if tested isa LLVM.ConstantInt
            if convert(Bool, tested) != taken
                # No use that proved the outcome observes this edge.
                push!(inputs, LLVM.UndefValue(phi.value_type))
                continue
            end
        elseif input isa LLVM.SelectInst && input.operands[1] == tested
            input = input.operands[taken ? 2 : 3]
        else
            return phi
        end
        several |= kept !== nothing && kept != input
        kept = input
        push!(inputs, input)
    end
    # The 0 is the only integer that the sum ever is.
    !several && kept isa LLVM.Constant && return kept
    @dispose builder = IRBuilder() begin
        position!(builder, LLVM.before(phi))
        edge = phi!(builder, phi.value_type, "phi.selected")
        for (input, (_, pred)) in zip(inputs, phi.incoming)
            push!(edge.incoming, (input, pred))
        end
        edge_phis[key] = edge
        return edge
    end
end

# Arithmetic that has no effect but its result and cannot trap, whatever its operands:
# every unary and binary operator but integer division and remainder.
function nontrapping_arithmetic(@nospecialize(inst::LLVM.Instruction))
    LLVM.API.LLVMIsABinaryOperator(inst) != C_NULL || LLVM.API.LLVMIsAUnaryOperator(inst) != C_NULL || return false
    opcode = LLVM.API.LLVMGetInstructionOpcode(inst)
    return !(opcode in (LLVM.API.LLVMSDiv, LLVM.API.LLVMUDiv, LLVM.API.LLVMSRem, LLVM.API.LLVMURem))
end

# Recreate `inst` on other operands, at the builder's position.
function reoperand_conditioned_value!(builder, @nospecialize(inst::LLVM.Instruction), operands::Vector{LLVM.Value})
    clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(inst))
    for index in 1:length(operands)
        LLVM.API.LLVMSetOperand(clone, index - 1, operands[index])
    end
    LLVM.API.LLVMInsertIntoBuilderWithName(builder, clone, "select.op")
    return clone
end

# The integer whose bits `value` holds at their own places, and a mask of these bits; `nothing` if `value` has
# none of the forms that SROA gives to a part of a number: `x & mask`, its low bits cut off and widened again, and
# its high bits shifted down and up again.
function number_part(@nospecialize(value::LLVM.Value))
    value isa LLVM.Instruction && value.value_type isa LLVM.IntegerType && value.value_type.width <= 64 || return nothing
    if value isa LLVM.ZExtInst
        low = value.operands[1]
        low isa LLVM.TruncInst && low.operands[1].value_type == value.value_type || return nothing
        return low.operands[1], (UInt64(1) << low.value_type.width) - UInt64(1)
    end
    LLVM.API.LLVMIsABinaryOperator(value) != C_NULL && value.operands[2] isa LLVM.ConstantInt || return nothing
    opcode = LLVM.API.LLVMGetInstructionOpcode(value)
    bits = convert(UInt64, value.operands[2])
    opcode == LLVM.API.LLVMAnd && return value.operands[1], bits
    opcode == LLVM.API.LLVMShl && bits < value.value_type.width || return nothing
    high = value.operands[1]
    if high isa LLVM.ZExtInst && high.operands[1] isa LLVM.TruncInst
        high.operands[1].value_type.width + bits == value.value_type.width || return nothing
        high = high.operands[1].operands[1]
    end
    high isa LLVM.Instruction && high.value_type == value.value_type &&
        LLVM.API.LLVMGetInstructionOpcode(high) == LLVM.API.LLVMLShr &&
        high.operands[2] isa LLVM.ConstantInt && convert(UInt64, high.operands[2]) == bits || return nothing
    return high.operands[1], ~((UInt64(1) << bits) - UInt64(1))
end

# `inst`, or the number that it puts together again from all of its bits.
function joined_number(@nospecialize(inst::LLVM.Instruction))
    LLVM.API.LLVMGetInstructionOpcode(inst) == LLVM.API.LLVMOr || return inst
    a = number_part(inst.operands[1])
    b = number_part(inst.operands[2])
    (a === nothing || b === nothing || a[1] != b[1]) && return inst
    every = typemax(UInt64) >> (64 - inst.value_type.width)
    return (a[2] | b[2]) & every == every ? a[1] : inst
end

function specialize_conditioned_select!(builder, @nospecialize(value), @nospecialize(user), @nospecialize(local_condition), local_taken::Bool, tree, tests, domains, proofs, phis, edge_phis, depth::Int = 8)
    depth == 0 && return value
    if value.value_type == LLVM.Int1Type() && !(value isa LLVM.ConstantInt)
        known = known_condition_at_use(value, user, local_condition, local_taken, tree, tests, domains, proofs)
        known === nothing || return LLVM.ConstantInt(known)
    end
    if value isa LLVM.SelectInst && (value.operands[1]).value_type == LLVM.Int1Type()
        selected = known_condition_at_use(value.operands[1], user, local_condition, local_taken, tree, tests, domains, proofs)
        selected === nothing && return value
        return specialize_conditioned_select!(builder, value.operands[selected ? 2 : 3], user, local_condition, local_taken, tree, tests, domains, proofs, phis, edge_phis, depth - 1)
    elseif value isa LLVM.PHIInst && haskey(phis, value)
        condition, blocks, sides, payload = phis[value]
        selected = known_condition_at_use(condition, user, local_condition, local_taken, tree, tests, domains, proofs)
        selected === nothing && return value
        # A backedge can carry the previous iteration's result of an instruction
        # that also dominates the use in this iteration. Keep the PHI in that case.
        if condition isa LLVM.PHIInst && condition.parent == value.parent
            return conditioned_edge_phi!(edge_phis, value, condition, blocks, sides, selected)
        end
        input = conditioned_edge_value(value, blocks, sides, selected)
        if input !== nothing
            replacement = available_conditioned_value!(builder, input, user, tree, depth - 1)
            replacement === nothing || return replacement
        end
        return payload ? conditioned_edge_phi!(edge_phis, value, condition, blocks, sides, selected) : value
    elseif value isa LLVM.PHIInst && local_condition isa LLVM.PHIInst
        return conditioned_select_phi!(edge_phis, value, local_condition, local_taken)
    elseif value isa LLVM.Instruction && LLVM.API.LLVMIsACastInst(value) != C_NULL
        input = value.operands[1]
        replacement = specialize_conditioned_select!(builder, input, user, local_condition, local_taken, tree, tests, domains, proofs, phis, edge_phis, depth - 1)
        replacement == input && return value
        # Clone only casts. Loads and calls must retain their execution order,
        # and other users must keep the original (potentially mixed) value.
        return recast_conditioned_value!(builder, value, replacement, "select.cast")
    elseif value isa LLVM.Instruction && nontrapping_arithmetic(value)
        # Arithmetic between the cast and the use, such as the `+ zero(x)` of
        # `f(x) + zero(x)`, which LLVM folds on an integer arm and keeps on a float
        # arm: the same operation on the operands it has under the condition.
        operands = LLVM.Value[]
        changed = false
        for operand in value.operands
            replacement = specialize_conditioned_select!(builder, operand, user, local_condition, local_taken, tree, tests, domains, proofs, phis, edge_phis, depth - 1)
            changed |= replacement != operand
            push!(operands, replacement)
        end
        changed || return value
        # SROA splits the slot of a union at the end of a smaller member. Under the condition, both parts can come
        # from one number (repair `emptied_union_slots`).
        return joined_number(reoperand_conditioned_value!(builder, value, operands))
    end
    return value
end

# The branches that test each condition leaf, with the first instruction that
# their edge alone reaches.
function record_conditioned_tests!(tests, predecessors, fn::LLVM.Function)
    for bb in fn.blocks
        term = bb.terminator
        term isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(term) == 2 || continue
        condition = LLVM.Value(LLVM.API.LLVMGetCondition(term))
        leaf = something(select_condition_leaf(condition), condition)
        entries = get!(tests, leaf, Tuple{LLVM.Value, LLVM.Instruction, Bool}[])
        for edge in 0:1
            # Bound the number of dominance queries per operand. Additional
            # branches only provide opportunities; ignoring them is safe.
            length(entries) < 16 || break
            succ = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, edge))
            length(conditioned_predecessors!(predecessors, succ)) == 1 || continue
            for anchor in succ.instructions
                anchor isa LLVM.PHIInst && continue
                push!(entries, (condition, anchor, edge == 0))
                break
            end
        end
    end
    return
end

# A test that decides which edge `phi` is entered on, the blocks of its edges, and the outcome of the test on each:
# a PHI beside it that holds a known outcome on every edge, as Julia marks the type in a union, or else the branch
# that `record_conditioned_phis!` found. That one can choose between edges that read the same type.
function address_edges(phi::LLVM.PHIInst, phis)
    for test in phi.parent.instructions
        test isa LLVM.PHIInst || break
        test.value_type == LLVM.Int1Type() || continue
        blocks = LLVM.BasicBlock[]
        sides = Bool[]
        for (outcome, block) in test.incoming
            outcome isa LLVM.ConstantInt || break
            push!(blocks, block)
            push!(sides, convert(Bool, outcome))
        end
        length(sides) == length(test.incoming) && any(sides) && !all(sides) && return test, blocks, sides
    end
    haskey(phis, phi) || return nothing
    condition, blocks, sides, _ = phis[phi]
    return condition, blocks, sides
end

# The object that all addresses of `phi` point into at a known offset, and these offsets; `nothing` if there are two.
function phi_field_offsets(phi::LLVM.PHIInst)
    object = nothing
    offsets = Int[]
    for (address, _) in phi.incoming
        base, offset = get_base_and_offset(address; addrcast = false)
        object === nothing || object == base || return nothing
        object = base
        push!(offsets, offset)
    end
    object isa LLVM.Value || return nothing
    ty = object.value_type
    ty isa LLVM.PointerType && ty.addrspace == (phi.value_type).addrspace || return nothing
    return object, offsets
end

# The test that decides which address `ld` reads: the condition of a select of two addresses, or of the selects of
# their offsets, as LLVM writes the read of one of two fields of the same object, or the test of a PHI of the
# addresses of its fields.
function selected_address_test(ld::LLVM.LoadInst, phis)
    address = ld.operands[1]
    if address isa LLVM.SelectInst
        test = address.operands[1]
        return test.value_type == LLVM.Int1Type() && constant_select_load(address) == ld ? test : nothing
    end
    (Bool(LLVM.API.LLVMGetVolatile(ld)) || LLVM.isatomic(ld)) && return nothing
    if address isa LLVM.PHIInst
        edges = address_edges(address, phis)
        return edges === nothing || phi_field_offsets(address) === nothing ? nothing : edges[1]
    end
    address isa LLVM.GetElementPtrInst || return nothing
    test = nothing
    for index in 2:length(address.operands)
        offset = address.operands[index]
        offset isa LLVM.SelectInst && (offset.operands[1]).value_type == LLVM.Int1Type() || continue
        test === nothing || test == offset.operands[1] || return nothing
        test = offset.operands[1]
    end
    return test
end

# The address that `ld` reads through `address`, a PHI or a GEP with selected offsets, for one outcome of its test. A
# PHI becomes one of offsets: the reverse pass can need it, and cannot keep an address inside an object. The edges
# of the other outcome have no offset, as nothing reads there.
function address_on_outcome!(builder, address::LLVM.PHIInst, ld::LLVM.LoadInst, phis, outcome::Bool)
    _, blocks, sides = address_edges(address, phis)
    object, offsets = phi_field_offsets(address)
    position!(builder, LLVM.before(address))
    offset = phi!(builder, LLVM.Int64Type(), "phi.offset")
    for (index, (_, pred)) in enumerate(address.incoming)
        read = conditioned_edge_side(blocks, sides, pred) == outcome
        push!(offset.incoming, (read ? LLVM.ConstantInt(offsets[index]) : LLVM.UndefValue(LLVM.Int64Type()), pred))
    end
    position!(builder, LLVM.before(ld))
    bytes = pointercast!(builder, object, LLVM.PointerType(LLVM.Int8Type(), (address.value_type).addrspace))
    field = gep!(builder, LLVM.Int8Type(), bytes, LLVM.Value[offset])
    return pointercast!(builder, field, address.value_type)
end
function address_on_outcome!(builder, address::LLVM.GetElementPtrInst, ld::LLVM.LoadInst, phis, outcome::Bool)
    test = selected_address_test(ld, phis)
    operands = LLVM.Value[]
    for operand in address.operands
        selected = operand isa LLVM.SelectInst && operand.operands[1] == test
        push!(operands, selected ? operand.operands[outcome ? 2 : 3] : operand)
    end
    position!(builder, LLVM.before(ld))
    return reoperand_conditioned_value!(builder, address, operands)
end

# The select of two addresses that `ld`, which has a `selected_address_test`, reads through. If there is none yet,
# it is added right before the load, and other users keep the old address.
function select_loaded_address!(ld::LLVM.LoadInst, phis)
    address = ld.operands[1]
    address isa LLVM.SelectInst && return address
    test = selected_address_test(ld, phis)
    builder = IRBuilder()
    taken = address_on_outcome!(builder, address, ld, phis, true)
    other = address_on_outcome!(builder, address, ld, phis, false)
    selected = select!(builder, test, taken, other, "select.address")
    dispose(builder)
    LLVM.API.LLVMSetOperand(ld, 0, selected)
    return selected
end

# The load of a number that `value` is, behind any casts, if a test decides which address it reads, and that test.
function conditioned_select_load(@nospecialize(value::LLVM.Value), phis, depth::Int = 8)
    while depth > 0 && value isa LLVM.Instruction && LLVM.API.LLVMIsACastInst(value) != C_NULL
        value = value.operands[1]
        depth -= 1
    end
    value isa LLVM.LoadInst || return nothing
    test = selected_address_test(value, phis)
    return test !== nothing && number_payload(value) ? (value, test) : nothing
end

# LLVM folds two reads that a branch chooses between into one load through a
# select of their addresses, as for `c ? ks[i] : xs[i]` with an integer and a
# floating-point array, or of their offsets, as for `c ? x[1] : x[2]` with a
# tuple of an `Int64` and a `Float64`, or through a PHI of the addresses of a
# longer tuple. Where the loaded number is read as both classes and uses
# prove both outcomes of the condition, it has one layout per outcome, and no
# single load can carry both. Put the load back on a branch, one load per side:
# its PHI is then read one outcome at a time like any other payload. Loading
# both sides instead would read an address the program does not read.
function split_conditioned_select_loads!(original_instructions, tree, tests, domains, proofs, phis)
    loads = LLVM.LoadInst[]
    outcomes = Dict{LLVM.LoadInst, Int}()
    for user in original_instructions
        user isa LLVM.PHIInst && continue
        for index in 1:length(user.operands)
            found = conditioned_select_load(user.operands[index], phis)
            found === nothing && continue
            ld, test = found
            local_condition = user isa LLVM.SelectInst && index in (2, 3) &&
                (user.operands[1]).value_type == LLVM.Int1Type() ? user.operands[1] : nothing
            known = known_condition_at_use(test, user, local_condition, index == 2, tree, tests, domains, proofs)
            known === nothing && continue
            haskey(outcomes, ld) || push!(loads, ld)
            outcomes[ld] = get(outcomes, ld, 0) | (known ? 1 : 2)
        end
    end
    # `phis` names blocks that the splits below replace.
    selects = LLVM.SelectInst[]
    for ld in loads
        outcomes[ld] == 3 && push!(selects, select_loaded_address!(ld, phis))
    end
    split = 0
    for sel in selects
        split += unselect_constant_load!(sel)
    end
    return split
end

# A select whose condition this pass has replaced by a constant is one of its two values. Left as
# `select i1 false, box, slot`, it would still merge the types and the activity of both, and no
# later pass would find the test that decided it. DCE removes the select itself.
function replace_decided_selects!(instructions::Vector{LLVM.Instruction})
    for inst in instructions
        inst isa LLVM.SelectInst || continue
        condition = inst.operands[1]
        condition isa LLVM.ConstantInt || continue
        chosen = inst.operands[convert(Bool, condition) ? 2 : 3]
        # A select can only name itself in code that never runs.
        chosen == inst || LLVM.replace_uses!(inst, chosen)
    end
    return nothing
end

# Returns how many loads it put back on a branch (only with `split_loads`, and
# then nothing else was done: the caller runs it again on the new blocks), how
# many operands it specialized, and whether a branch condition became a constant.
function simplify_conditioned_selects!(fn::LLVM.Function, split_loads::Bool, enzyme_ctx::Union{EnzymeContext, Nothing})
    original_instructions = LLVM.Instruction[]
    has_control = false
    for bb in fn.blocks, inst in bb.instructions
        push!(original_instructions, inst)
        has_control |= inst isa LLVM.SelectInst || (inst isa LLVM.BrInst && LLVM.API.LLVMGetNumSuccessors(inst) == 2)
    end
    has_control || return (0, 0, false)
    tests = Dict{LLVM.Value, Vector{Tuple{LLVM.Value, LLVM.Instruction, Bool}}}()
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    record_conditioned_tests!(tests, predecessors, fn)
    tree = isempty(tests) ? nothing : LLVM.DomTree(fn)
    domains = Dict{LLVM.Value, Union{Nothing, Vector{LLVM.ConstantInt}}}()
    proofs = Dict{Tuple{LLVM.Value, LLVM.Value, Bool}, Union{Nothing, Bool}}()
    phis = Dict{LLVM.PHIInst, Tuple{LLVM.Value, Vector{LLVM.BasicBlock}, Vector{Bool}, Bool}}()
    edge_phis = Dict{Tuple{LLVM.PHIInst, LLVM.Value, Bool}, LLVM.PHIInst}()
    # One list of proposed edges per predecessor of a merge: merges with more
    # predecessors than this are left alone.
    edges = [Tuple{LLVM.BrInst, Bool}[] for _ in 1:8]
    # Without a two-way branch there is no tree, and no PHI to read by its edge.
    if tree !== nothing
        for bb in fn.blocks
            record_conditioned_phis!(phis, bb, predecessors, edges, tree, enzyme_ctx)
        end
    end
    if split_loads
        split = split_conditioned_select_loads!(original_instructions, tree, tests, domains, proofs, phis)
        if split != 0
            tree === nothing || dispose(tree)
            return (split, 0, false)
        end
    end
    changed = 0
    cfg_changed = false
    builder = IRBuilder()
    for user in original_instructions
        # PHI operands are evaluated on incoming edges, not in this block.
        if user isa LLVM.PHIInst
            changed += specialize_forwarded_reference!(user, phis, edge_phis, tree)
            continue
        end
        position!(builder, LLVM.before(user))
        for index in 1:length(user.operands)
            value = user.operands[index]
            local_condition = user isa LLVM.SelectInst && index in (2, 3) &&
                (user.operands[1]).value_type == LLVM.Int1Type() ? user.operands[1] : nothing
            replacement = specialize_conditioned_select!(builder, value, user, local_condition, index == 2, tree, tests, domains, proofs, phis, edge_phis)
            replacement == value && continue
            LLVM.API.LLVMSetOperand(user, index - 1, replacement)
            cfg_changed |= user isa LLVM.BrInst && index == 1
            changed += 1
        end
    end
    changed == 0 || replace_decided_selects!(original_instructions)
    dispose(builder)
    tree === nothing || dispose(tree)
    return (0, changed, cfg_changed)
end

function simplify_conditioned_selects!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing} = nothing)
    changed = 0
    cfg_changed = false
    for fn in mod.functions
        isempty(fn.blocks) && continue
        split, specialized, folded = simplify_conditioned_selects!(fn, true, enzyme_ctx)
        if split != 0
            _, specialized, folded = simplify_conditioned_selects!(fn, false, enzyme_ctx)
        end
        changed += split + specialized
        cfg_changed |= folded
    end
    cfg_changed && run!(SimplifyCFGPass(), mod)
    changed == 0 || run!(DCEPass(), mod)
    return changed
end
