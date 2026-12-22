# libEnzyme gives each scalar adjoint a stack slot initialized to zero in the entry
# block. In a long sequence of independent loops most adjoints are used in just
# one loop. But when SROA promotes them, LLVM walks the dominator tree from the
# entry for each slot to decide where to insert PHIs. Share one slot among
# disjoint regions, giving it a fresh zero at the entrance to each region.
# SROA still constructs the SSA values, including all loop-carried PHIs.

struct AdjointInterval
    slot::LLVM.AllocaInst
    init::LLVM.StoreInst
    lo::Int
    hi::Int
end

function adjoint_lifetime_marker(inst)
    inst isa LLVM.CallInst || return false
    callee = inst.called_operand
    callee isa LLVM.Function && isempty(inst.operand_bundles) || return false
    id = LLVM.API.LLVMGetIntrinsicID(callee)
    return id == LLVM.Intrinsic("llvm.lifetime.start").id || id == LLVM.Intrinsic("llvm.lifetime.end").id
end

# Only direct accesses of exactly the allocated type. The sole access in
# the entry block must be the initial zero. An escaping address, even one
# passed to a readonly call, rules out sharing.
function adjoint_interval(slot::LLVM.AllocaInst, index)::Union{Nothing, AdjointInterval}
    ty = slot.allocated_type
    ty isa Union{LLVM.DoubleType, LLVM.FloatType} || return nothing
    LLVM.addrspace(slot.value_type) == 0 || return nothing
    n = slot.operands[1]
    n isa LLVM.ConstantInt && LLVM.width(n.value_type) <= 64 && convert(UInt64, n) == 1 || return nothing
    init = nothing
    lo, hi = typemax(Int), 0
    read = written = false
    for use in slot.uses
        inst = use.user
        if inst isa LLVM.BitCastInst
            all(adjoint_lifetime_marker, inst.users) || return nothing
            continue
        elseif adjoint_lifetime_marker(inst)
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
        end
    end
    init !== nothing && written && read || return nothing
    return AdjointInterval(slot, init, lo, hi)
end

# Number the strongly connected components in topological order, so no path can
# revisit an interval it left, even in an irreducible loop. Only single blocks
# outside cycles may start an interval: the initial store must execute at most once.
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
    return blocks, index, starts, firstpred
end

# For an interval ending at k, keep the possible starts on a stack. An
# incoming edge from p to k rules out all starts strictly between p and k:
# it would enter the interval past its initial store. Each start is pushed
# and popped at most once. Find the latest one no later than the first use.
function adjoint_starts(ending, starts, firstpred)
    stack = Int[]
    beginning = [AdjointInterval[] for _ in starts]
    for k in eachindex(starts)
        while !isempty(stack) && last(stack) > firstpred[k]
            pop!(stack)
        end
        starts[k] > 0 && push!(stack, k)
        for a in ending[k]
            i = searchsortedlast(stack, a.lo)
            i == 0 && continue
            lo = stack[i]
            push!(beginning[lo], AdjointInterval(a.slot, a.init, lo, k))
        end
    end
    return beginning
end

# Assign slots in order of initialization. Return each one to its pool
# after the last component that uses it, including the entire last loop.
function adjoint_groups(beginning)
    groups = Vector{AdjointInterval}[]
    free = Dict{LLVM.LLVMType, Vector{Int}}()
    release = [Int[] for _ in beginning]
    for k in eachindex(beginning)
        for a in beginning[k]
            pool = get!(Vector{Int}, free, a.slot.allocated_type)
            if isempty(pool)
                push!(groups, AdjointInterval[])
                g = length(groups)
            else
                g = pop!(pool)
            end
            push!(groups[g], a)
            push!(release[a.hi], g)
        end
        for g in release[k]
            push!(free[first(groups[g]).slot.allocated_type], g)
        end
    end
    return groups
end

# Check the block count before registering the pass, and again on each
# individual function. A large derivative must not switch on sharing in its
# smaller callees. The slot threshold counts only eligible accumulators.
large_reverse_function(f::LLVM.Function, min_blocks::Int = 2048) =
    length(f.blocks) >= min_blocks && startswith(f.name, "diffe")

function share_adjoint_slots!(f::LLVM.Function, min_blocks::Int = 2048, min_slots::Int = 1024)::Bool
    large_reverse_function(f, min_blocks) || return false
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
    beginning = adjoint_starts(ending, starts, firstpred)
    changed = false
    @dispose builder = IRBuilder() begin
        for group in adjoint_groups(beginning)
            length(group) > 1 || continue
            # Keep the original lifetime markers on the old, now unused
            # allocas. SROA removes those and promotes the new scalar.
            slot = first(group).slot
            position!(builder, LLVM.before(slot))
            shared = alloca!(builder, slot.allocated_type, "adjoint"; addrspace = 0)
            for a in group
                shared.alignment = max(shared.alignment, a.slot.alignment)
                position!(builder, LLVM.after_phis(blocks[starts[a.lo]]))
                store!(builder, a.init.operands[1], shared)
                erase!(a.init)
                for inst in collect(a.slot.users)
                    inst isa LLVM.LoadInst && (inst.operands[1] = shared)
                    inst isa LLVM.StoreInst && (inst.operands[2] = shared)
                end
            end
            changed = true
        end
    end
    return changed
end

ShareAdjointSlotsPass() = FunctionPass("enzyme_share_adjoint_slots", share_adjoint_slots!)
