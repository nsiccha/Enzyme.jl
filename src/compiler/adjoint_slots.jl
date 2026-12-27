# libEnzyme gives each scalar adjoint a stack slot initialized to zero in the entry
# block. In a long sequence of independent loops most adjoints are used in just
# one loop. During promotion LLVM walks back from each read to the preceding
# stores, then walks the dominator tree from those stores to place PHIs. An
# entry store makes both searches span much of the function. It also keeps a
# slot that only one block uses off the path LLVM has for such slots, and LLVM
# then scans that block from its start for each of them. Sink just that
# store to a block which executes once before all accesses on any path that
# uses the slot. Keep the slots separate and in their original order so SROA
# can generate the same PHIs in the same order.
#
# Inside a loop no block executes just once. But the reverse pass of a loop
# body adds to an adjoint and then reads it and sets it back to zero, often in
# one block. Such a slot holds zero whenever that block starts, so the block
# can zero it itself, and LLVM again sees a slot of one block. Without this
# the zero stays in front of the loop, and LLVM carries each slot around the
# whole loop only to find that it is zero at the top.
#
# Code with error branches, such as bounds checks, splits the reverse pass into
# a chain of blocks, each reached only from the one before and the only block
# that one branches to. An adjoint added to in one of them and read in the next
# is a slot of two blocks, which LLVM promotes by its general path however
# close the blocks are. Merge such chains first, as LLVM's SimplifyCFG does
# later anyway, so that these are slots of one block as well.

struct AdjointInterval
    init::LLVM.StoreInst
    lo::Int
    hi::Int
    # The one block besides the entry block that loads or stores the slot, if
    # its last store there is a zero.
    zeroed::Union{Nothing, LLVM.BasicBlock}
end

# A moved store must stay within the lifetime of the slot. Start markers
# in the entry and end markers in terminal blocks cannot be crossed.
function adjoint_lifetime_marker(inst, entry)
    inst isa LLVM.CallInst || return false
    callee = inst.called_operand
    callee isa LLVM.Function && isempty(inst.operand_bundles) || return false
    id = LLVM.API.LLVMGetIntrinsicID(callee)
    if id == LLVM.Intrinsic("llvm.lifetime.start").id
        return inst.parent == entry
    end
    return id == LLVM.Intrinsic("llvm.lifetime.end").id && isempty(inst.parent.terminator.successors)
end

# Only direct accesses of exactly the allocated type. The sole access in
# the entry block must be the initial zero. An escaping address, even one
# passed to a readonly call, rules out sinking.
function adjoint_interval(slot::LLVM.AllocaInst, index)::Union{Nothing, AdjointInterval}
    ty = slot.allocated_type
    ty isa Union{LLVM.DoubleType, LLVM.FloatType} || return nothing
    LLVM.addrspace(slot.value_type) == 0 || return nothing
    n = slot.operands[1]
    n isa LLVM.ConstantInt && LLVM.width(n.value_type) <= 64 && convert(UInt64, n) == 1 || return nothing
    init = nothing
    lo, hi = typemax(Int), 0
    read = written = false
    # While one block has every access seen so far: that block and its last store.
    only_block = nothing
    last_store = nothing
    several = false
    for use in slot.uses
        inst = use.user
        if inst isa LLVM.BitCastInst
            for user in inst.users
                adjoint_lifetime_marker(user, slot.parent) || return nothing
            end
            continue
        elseif adjoint_lifetime_marker(inst, slot.parent)
            continue
        elseif inst isa LLVM.LoadInst
            inst.value_type == ty || return nothing
            read = true
        elseif inst isa LLVM.StoreInst
            inst.operands[1].value_type == ty || return nothing
        else
            return nothing
        end
        (inst.volatile || LLVM.isatomic(inst)) && return nothing
        for key in ("invariant.group", "invariant.load", "alias.scope", "tbaa")
            haskey(inst.metadata, key) && return nothing
        end
        if inst.parent == slot.parent
            inst isa LLVM.StoreInst && init === nothing || return nothing
            v = inst.operands[1]
            v isa LLVM.ConstantFP && LLVM.isnull(v) || return nothing
            init = inst
        else
            k = index[inst.parent]
            lo = min(lo, k)
            hi = max(hi, k)
            written |= inst isa LLVM.StoreInst
            if only_block === nothing
                only_block = inst.parent
            elseif only_block != inst.parent
                several = true
            end
            if !several && inst isa LLVM.StoreInst && (last_store === nothing || comes_before(last_store, inst))
                last_store = inst
            end
        end
    end
    init !== nothing && written && read || return nothing
    zeroed = nothing
    if !several && last_store !== nothing
        v = last_store.operands[1]
        v isa LLVM.ConstantFP && LLVM.isnull(v) && (zeroed = only_block)
    end
    return AdjointInterval(init, lo, hi, zeroed)
end

# Number the strongly connected components in topological order, so no path can
# revisit an interval it left, even in an irreducible loop. Only single blocks
# outside cycles may start an interval because the zero must execute at most once.
function adjoint_regions(f::LLVM.Function)
    blocks = collect(f.blocks)
    index = Dict{LLVM.BasicBlock, Int}()
    for (i, bb) in enumerate(blocks)
        index[bb] = i
    end
    succ = Vector{Int}[]
    for bb in blocks
        push!(succ, Int[index[s] for s in bb.terminator.successors])
    end
    component = strongly_connected_components(succ)
    n = maximum(component)
    firstpred = collect(1:n)
    starts = zeros(Int, n)
    for (i, bb) in enumerate(blocks)
        k = index[bb] = n + 1 - component[i]
        starts[k] = starts[k] == 0 && !(i in succ[i]) && i != 1 ? i : -1
        for j in succ[i]
            w = n + 1 - component[j]
            firstpred[w] = min(firstpred[w], k)
        end
    end
    # Unreachable components can precede entry. Treat entry as having an
    # edge from outside the function so none of them can supply its zero.
    firstpred[index[first(blocks)]] = 0
    return blocks, index, starts, firstpred
end

# For an interval ending at k, keep the possible starts on a stack. An
# incoming edge from p to k rules out all starts strictly between p and k:
# it would enter the interval past its initial store. Each start is pushed
# and popped at most once. Find the latest one no later than the first use.
# A slot that one block alone uses and leaves at zero needs no such start:
# it is zero whenever that block begins, in a loop as well.
function sink_adjoint_stores!(ending, blocks, starts, firstpred)
    stack = Int[]
    changed = false
    for k in eachindex(starts)
        while !isempty(stack) && last(stack) > firstpred[k]
            pop!(stack)
        end
        starts[k] > 0 && push!(stack, k)
        for a in ending[k]
            if a.zeroed !== nothing
                LLVM.move!(a.init, LLVM.after_phis(a.zeroed))
                changed = true
                continue
            end
            i = searchsortedlast(stack, a.lo)
            i == 0 && continue
            LLVM.move!(a.init, LLVM.after_phis(blocks[starts[stack[i]]]))
            changed = true
        end
    end
    return changed
end

# Whether the branch `term` is the only use of the block `succ`: no other block
# branches to it and no constant holds its address.
function sole_branch_target(succ::LLVM.BasicBlock, term::LLVM.Instruction)::Bool
    n = 0
    for use in succ.uses
        n += 1
        n == 1 && use.user == term || return false
    end
    return n == 1
end

# Replace each PHI of a block that has one predecessor by its incoming value.
# `false`, with nothing changed, if a PHI has no such value.
function fold_sole_predecessor_phis!(bb::LLVM.BasicBlock)::Bool
    phis = LLVM.PHIInst[]
    for inst in bb.instructions
        inst isa LLVM.PHIInst || break
        incoming = inst.incoming
        length(incoming) == 1 && incoming[1][1] != inst || return false
        push!(phis, inst)
    end
    for phi in phis
        LLVM.replace_uses!(phi, phi.incoming[1][1])
        LLVM.API.LLVMInstructionEraseFromParent(phi)
    end
    return true
end

"""
    merge_block_chains!(f::LLVM.Function)::Bool

Merge each block of `f` that ends in an unconditional branch with the block it
branches to, where that block has no other use, like LLVM's
`MergeBlockIntoPredecessor`. The merged block keeps the name of the first.

The entry block stays as it is, so that it holds what it held before. A block of
the reverse sweep (named `invert...`) is not merged with one of the forward
sweep: the derivative report tells the sweeps apart by that name.
"""
function merge_block_chains!(f::LLVM.Function)::Bool
    blocks = collect(f.blocks)
    merged = Set{LLVM.BasicBlock}()
    for i in 2:length(blocks)
        bb = blocks[i]
        bb in merged && continue
        inverted = startswith(bb.name, "invert")
        while true
            term = bb.terminator
            term isa LLVM.BrInst && !LLVM.isconditional(term) || break
            succ = LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, 0))
            succ != bb && startswith(succ.name, "invert") == inverted || break
            sole_branch_target(succ, term) && fold_sole_predecessor_phis!(succ) || break
            LLVM.API.LLVMInstructionEraseFromParent(term)
            # Also names `bb` in the PHIs of the blocks `succ` branches to.
            LLVM.replace_uses!(succ, bb)
            for inst in collect(succ.instructions)
                LLVM.move!(inst, LLVM.at_end(bb))
            end
            LLVM.erase!(succ)
            push!(merged, succ)
        end
    end
    return !isempty(merged)
end

# Limit the pass to functions with enough slots to recover its own cost,
# checking again on each function in a mixed module. The number of blocks does
# not decide: promotion also scans a block that reads and writes a slot from
# its start, once per slot, so a few long blocks cost as much as many short
# ones. The slot threshold counts only eligible accumulators.
const ADJOINT_MIN_SLOTS = 2048

# Whether the entry block of `f` holds at least `min_slots` floating-point slots.
function has_adjoint_slots(f::LLVM.Function, min_slots::Int)::Bool
    isempty(f.blocks) && return false
    n = 0
    for i in first(f.blocks).instructions
        if i isa LLVM.AllocaInst && i.allocated_type isa LLVM.FloatingPointType
            n += 1
        end
        n >= min_slots && return true
    end
    return false
end

large_reverse_function(f::LLVM.Function, min_slots::Int = ADJOINT_MIN_SLOTS) =
    startswith(f.name, "diffe") && has_adjoint_slots(f, min_slots)

# The load is first after the PHIs. On an unconditional incoming edge it
# crosses no memory operation and executes on exactly the same paths, even
# when a slot is initialized conditionally.
function cache_slot_edges(phi::LLVM.PHIInst, ty::LLVM.PointerType, entry::LLVM.BasicBlock)::Bool
    length(phi.incoming) >= 2 || return false
    for (slot, pred) in phi.incoming
        slot isa LLVM.AllocaInst && slot.parent == entry && slot.allocated_type == ty || return false
        term = pred.terminator
        term isa LLVM.BrInst && !LLVM.isconditional(term) || return false
    end
    return true
end

# InstCombine can fold loads of cached pointers into a PHI of their
# stack addresses and one load. Neither slot then has only loads and stores.
# Put the loads back before sinking zeros, which can insert stores between
# the PHI and the load. This lets libEnzyme promote the slots on this pass.
function unfold_cache_loads!(f::LLVM.Function)::Bool
    entry = first(f.blocks)
    changed = false
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        for bb in f.blocks
            ld = first_non_phi(bb)
            ld isa LLVM.LoadInst && ld.value_type isa LLVM.PointerType || continue
            (ld.volatile || LLVM.isatomic(ld)) && continue
            phi = ld.operands[1]
            phi isa LLVM.PHIInst && phi.parent == bb || continue
            # The load is a use, and must be the only one.
            LLVM.API.LLVMGetNextUse(LLVM.API.LLVMGetFirstUse(phi)) == C_NULL || continue
            cache_slot_edges(phi, ld.value_type, entry) || continue
            unfold_argument_phi_loads!(builder, phi, [(ld, LLVM.Instruction[])])
            changed = true
        end
    end
    return changed
end

function sink_adjoint_initializers!(f::LLVM.Function, min_slots::Int = ADJOINT_MIN_SLOTS)::Bool
    startswith(f.name, "diffe") && !isempty(f.blocks) || return false
    slots = LLVM.AllocaInst[
        i for i in first(f.blocks).instructions if i isa LLVM.AllocaInst && i.allocated_type isa LLVM.FloatingPointType
    ]
    length(slots) >= min_slots || return false
    has_irregular_control_flow(f) && return false
    changed = merge_block_chains!(f)
    changed |= unfold_cache_loads!(f)
    blocks, index, starts, firstpred = adjoint_regions(f)
    ending = [AdjointInterval[] for _ in starts]
    eligible = 0
    for slot in slots
        a = adjoint_interval(slot, index)
        a === nothing && continue
        push!(ending[a.hi], a)
        eligible += 1
    end
    eligible >= min_slots || return changed
    return sink_adjoint_stores!(ending, blocks, starts, firstpred) | changed
end

SinkAdjointInitializersPass() = FunctionPass("enzyme_sink_adjoint_initializers", sink_adjoint_initializers!)

# What the steps above leave are slots that are used in several blocks and that no
# single store dominates: an adjoint that more than one block of a loop adds to,
# the record of which branch ran, and a value that the forward part stores under a
# condition for the reverse part, which reads it much later under the same
# condition. For each of them LLVM walks the blocks in which the slot is live, and
# every block that a storing block dominates, which in the long chain of a reverse
# pass is most of the function. libEnzyme promotes these slots first: it places
# PHI nodes from dominance frontiers that it computes once per function and finds
# the value of each read by a search among the blocks that store to the slot, so
# that a slot costs its uses. The same functions qualify as for the steps above,
# so that the code of every other function stays as it is.
function promote_stack_slots!(f::LLVM.Function, min_slots::Int = ADJOINT_MIN_SLOTS)::Bool
    large_reverse_function(f, min_slots) || return false
    return API.EnzymePromoteStackSlots(f) > 0
end

PromoteStackSlotsPass() = FunctionPass("enzyme_promote_stack_slots", promote_stack_slots!)
