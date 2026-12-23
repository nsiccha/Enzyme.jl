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

function sink_adjoint_initializers!(f::LLVM.Function, min_slots::Int = ADJOINT_MIN_SLOTS)::Bool
    startswith(f.name, "diffe") && !isempty(f.blocks) || return false
    slots = LLVM.AllocaInst[
        i for i in first(f.blocks).instructions if i isa LLVM.AllocaInst && i.allocated_type isa LLVM.FloatingPointType
    ]
    length(slots) >= min_slots || return false
    has_irregular_control_flow(f) && return false
    blocks, index, starts, firstpred = adjoint_regions(f)
    ending = [AdjointInterval[] for _ in starts]
    eligible = 0
    for slot in slots
        a = adjoint_interval(slot, index)
        a === nothing && continue
        push!(ending[a.hi], a)
        eligible += 1
    end
    eligible >= min_slots || return false
    return sink_adjoint_stores!(ending, blocks, starts, firstpred)
end

SinkAdjointInitializersPass() = FunctionPass("enzyme_sink_adjoint_initializers", sink_adjoint_initializers!)
