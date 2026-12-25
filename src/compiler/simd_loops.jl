# Repair `simd_loop_adjoint_sums`.
#
# A `@simd` loop that uses a value from outside it, such as the bias in
# `y[i] = f(x[i] + b[j])`, has a reverse loop that sums into that value's adjoint. LLVM
# vectorizes such a sum only if it may reorder the additions and if the sum stays in a
# register. Both were missing. LLVM records the permission of `@simd` only on sums the loop
# itself computes, and Julia's `LowerSIMDLoopPass` drops the mark that the loop had. And
# without a proof that `y` and `b` are different memory, LLVM reads `b[j]` in every iteration,
# so the reverse loop updates the shadow of `b[j]` in every iteration too.
#
# Two passes before differentiation supply both. `mark_simd_loops!` gives `@simd` loops a mark
# that `LowerSIMDLoopPass` keeps; libEnzyme reads it (`canReassociateAdjoint`).
# `hoist_ivdep_loads!` uses the promise of `@simd ivdep`, that no iteration depends on the
# memory another one wrote, to read `b[j]` once before the loop.

"""
    SimdLoopMark

The name of the loop metadata that tells libEnzyme that Julia's `@simd` marked a loop, so that
floating-point sums over its iterations may be reordered.
"""
const SimdLoopMark = "enzyme.simd"

is_md_string(@nospecialize(md), str::String)::Bool = md isa LLVM.MDString && String(md) == str

"""
    loop_id(bb::LLVM.BasicBlock)::Union{Nothing, LLVM.MDNode}

The `llvm.loop` metadata on the terminator of `bb`, which LLVM puts on the branch back to the
loop's first block.
"""
function loop_id(bb::LLVM.BasicBlock)::Union{Nothing, LLVM.MDNode}
    term = bb.terminator
    term === nothing && return nothing
    md = term.metadata
    haskey(md, "llvm.loop") || return nothing
    id = md["llvm.loop"]
    return id isa LLVM.MDNode ? id : nothing
end

"""
    mark_simd_loops!(fn::LLVM.Function)::Bool

Add [`SimdLoopMark`](@ref) to the metadata of each loop that Julia's `@simd` marked. Runs
before `LowerSIMDLoopPass`, which drops Julia's own mark.
"""
function mark_simd_loops!(fn::LLVM.Function)::Bool
    # Branches of one loop share its metadata node, and must still share it afterwards.
    marked = Dict{LLVM.API.LLVMMetadataRef, LLVM.MDTuple}()
    for bb in fn.blocks
        id = loop_id(bb)
        id === nothing && continue
        new = get(marked, id.ref, nothing)
        if new === nothing
            ops = collect(LLVM.operands(id))
            simd = false
            for op in ops
                simd |= is_md_string(op, "julia.simdloop")
            end
            simd || continue
            push!(ops, LLVM.MDNode(LLVM.Metadata[LLVM.MDString(SimdLoopMark)]))
            # The first operand of a loop's node is the node itself.
            ops[1] = nothing
            new = LLVM.MDNode(ops; distinct = true)
            new.operands[1] = new
            marked[id.ref] = new
        end
        bb.terminator.metadata["llvm.loop"] = new
    end
    return !isempty(marked)
end

"""
    in_ivdep_loop(inst::LLVM.Instruction, id::LLVM.MDNode)::Bool

Whether `LowerSIMDLoopPass` marked the memory access `inst` as free of dependences between the
iterations of the loop `id`, as `@simd ivdep` promises.
"""
function in_ivdep_loop(inst::LLVM.Instruction, id::LLVM.MDNode)::Bool
    md = inst.metadata
    haskey(md, "llvm.mem.parallel_loop_access") || return false
    loops = md["llvm.mem.parallel_loop_access"]
    loops == id && return true
    loops isa LLVM.MDNode || return false
    for loop in LLVM.operands(loops)
        loop == id && return true
    end
    return false
end

"""
    may_write_or_exit(inst::LLVM.Instruction)::Bool

Whether `inst` may write memory, synchronize, throw or not return. Any call counts, apart from
the LLVM intrinsics that access no memory.
"""
function may_write_or_exit(inst::LLVM.Instruction)::Bool
    if inst isa LLVM.CallInst
        callee = inst.called_operand
        return !(callee isa LLVM.Function && LLVM.isintrinsic(callee) && is_readnone(callee))
    end
    return inst isa LLVM.StoreInst || inst isa LLVM.FenceInst || inst isa LLVM.AtomicRMWInst ||
        inst isa LLVM.AtomicCmpXchgInst || inst isa LLVM.InvokeInst
end

"""
    natural_loop(header::LLVM.BasicBlock, latch::LLVM.BasicBlock)::Set{LLVM.BasicBlock}

The blocks of the loop that the branch from `latch` to `header` closes. `header` must dominate
`latch`.
"""
function natural_loop(header::LLVM.BasicBlock, latch::LLVM.BasicBlock)::Set{LLVM.BasicBlock}
    blocks = Set{LLVM.BasicBlock}((header,))
    work = LLVM.BasicBlock[latch]
    while !isempty(work)
        bb = pop!(work)
        bb in blocks && continue
        push!(blocks, bb)
        append!(work, LLVM.predecessors(bb))
    end
    return blocks
end

"""
    loop_preheader(header::LLVM.BasicBlock, blocks::Set{LLVM.BasicBlock})::Union{Nothing, LLVM.BasicBlock}

The block that only leads to the loop `blocks` and is the only way into it, if there is one.
"""
function loop_preheader(header::LLVM.BasicBlock, blocks::Set{LLVM.BasicBlock})::Union{Nothing, LLVM.BasicBlock}
    preheader = nothing
    for pred in LLVM.predecessors(header)
        pred in blocks && continue
        preheader === nothing || return nothing
        preheader = pred
    end
    preheader === nothing && return nothing
    return length(preheader.terminator.successors) == 1 ? preheader : nothing
end

"""
    computed_before(@nospecialize(val::LLVM.Value), blocks::Set{LLVM.BasicBlock})::Bool

Whether `val` is computed outside the loop `blocks`.
"""
computed_before(@nospecialize(val::LLVM.Value), blocks::Set{LLVM.BasicBlock})::Bool =
    !(val isa LLVM.Instruction) || !(val.parent in blocks)

"""
    hoist_ivdep_loads!(fn::LLVM.Function)::Bool

Move the loads of a `@simd ivdep` loop whose address does not change in the loop to the block
before it. `ivdep` promises that no iteration depends on the memory that another one wrote, so
such a load returns in every iteration what it returns in the first one. LLVM itself uses that
promise only when it vectorizes.

Only loads that the first iteration certainly reaches move, and only past instructions that
neither write memory nor leave the loop: an iteration may overwrite the address after it read
it, if no later iteration reads it.
"""
function hoist_ivdep_loads!(fn::LLVM.Function)::Bool
    candidates = Tuple{LLVM.BasicBlock, LLVM.BasicBlock, LLVM.MDNode}[]
    for latch in fn.blocks
        id = loop_id(latch)
        id === nothing && continue
        for header in latch.terminator.successors
            any_ivdep_load(header, id) && push!(candidates, (header, latch, id))
        end
    end
    isempty(candidates) && return false
    changed = false
    # Moving an instruction to another block leaves the dominator tree valid.
    @dispose tree = LLVM.DomTree(fn) begin
        for (header, latch, id) in candidates
            LLVM.dominates(tree, header, latch) || continue
            changed |= hoist_ivdep_loads!(header, natural_loop(header, latch), id)
        end
    end
    return changed
end

function any_ivdep_load(header::LLVM.BasicBlock, id::LLVM.MDNode)::Bool
    for inst in header.instructions
        inst isa LLVM.LoadInst && in_ivdep_loop(inst, id) && return true
    end
    return false
end

function hoist_ivdep_loads!(header::LLVM.BasicBlock, blocks::Set{LLVM.BasicBlock}, id::LLVM.MDNode)::Bool
    preheader = loop_preheader(header, blocks)
    preheader === nothing && return false
    # The promise covers the accesses the loop had when Julia's pass read it.
    for bb in blocks, inst in bb.instructions
        may_write_or_exit(inst) && !in_ivdep_loop(inst, id) && return false
    end
    changed = false
    for inst in collect(header.instructions)
        may_write_or_exit(inst) && break
        if inst isa LLVM.LoadInst
            (in_ivdep_loop(inst, id) && !inst.volatile && !LLVM.isatomic(inst)) || continue
        elseif !(inst isa LLVM.GetElementPtrInst || inst isa LLVM.BitCastInst || inst isa LLVM.AddrSpaceCastInst)
            continue
        end
        all(Base.Fix2(computed_before, blocks), LLVM.operands(inst)) || continue
        LLVM.remove!(inst)
        @dispose builder = IRBuilder() begin
            LLVM.position!(builder, LLVM.before(preheader.terminator))
            LLVM.API.LLVMInsertIntoBuilder(builder, inst::LLVM.Instruction)
        end
        changed = true
    end
    return changed
end

MarkSimdLoopsPass() = FunctionPass("enzyme_mark_simd_loops", mark_simd_loops!)
HoistIvdepLoadsPass() = FunctionPass("enzyme_hoist_ivdep_loads", hoist_ivdep_loads!)
