# Repair `distant_value_slots`.
#
# A combined Reverse derivative runs the primal's statements forwards and then their adjoints
# backwards. What the adjoint of an early statement needs (the address of its cache, an array's
# data pointer, a length) is therefore live across almost the whole function. With N statements,
# O(N) values are live across O(N) blocks each. LLVM's live variable and live interval analyses,
# greedy register allocator and debug value analysis all do work for every block a value is live
# in, so the time to emit machine code grows with the square of the function's size.
#
# No register can hold these values: far more of them are live at once than there are registers.
# The allocator spills them after a costly search. `demote_distant_values!` does that directly in
# large functions: it stores such a value in a stack slot where it is defined, and loads it again
# near each group of distant uses, before the loop they are in.

"""
    DistantLimits

What `demote_distant_values!` acts on:

- `blocks`: a value that is live in more than this many blocks other than the one defining it
  is distant. A load is not moved out of a loop with more blocks than this.
- `window`: how far apart, in blocks, uses may be that share one load.
- `values`: the fewest distant values for which a function is changed. With fewer, a register may
  well hold one.
- `work`: the least product of distant values and blocks for which a function is changed. The
  time this saves is about proportional to it. Each call of the changed function may take a few
  percent longer, so functions where it would save less than a few seconds are left alone.
"""
Base.@kwdef struct DistantLimits
    blocks::Int = 128
    window::Int = 16
    values::Int = 64
    work::Int = 2^22
end

"""
    distant_limits

The `DistantLimits` that derivatives are compiled with. Tests lower them, to act on small
functions. `DistantLimits(blocks = typemax(Int))` turns the repair off.
"""
const distant_limits = Ref(DistantLimits())

"""
    ControlFlow

The blocks of a function that its entry reaches, in a reverse postorder that keeps the blocks of
a loop together, with their dominators and natural loops. Blocks are named by their position in
that order, and a loop by the position of its header. 0 stands for no block or loop.
"""
struct ControlFlow
    blocks::Vector{LLVM.API.LLVMBasicBlockRef}
    position::Dict{UInt, Int}
    preds::Vector{Vector{Int}}
    # The interval of each block in a depth-first walk over the dominator tree.
    dom_enter::Vector{Int}
    dom_leave::Vector{Int}
    # The innermost loop of each block, and for a loop the one around it and its block count.
    innermost::Vector{Int}
    outer::Vector{Int}
    loop_size::Vector{Int}
end

function successor_refs(bb::LLVM.API.LLVMBasicBlockRef)::Vector{LLVM.API.LLVMBasicBlockRef}
    refs = LLVM.API.LLVMBasicBlockRef[]
    term = LLVM.API.LLVMGetBasicBlockTerminator(bb)
    term == C_NULL && return refs
    for i in 1:LLVM.API.LLVMGetNumSuccessors(term)
        succ = LLVM.API.LLVMGetSuccessor(term, i - 1)
        succ in refs || push!(refs, succ)
    end
    return refs
end

"""
    reverse_postorder(succs::Vector{Vector{Int}})::Vector{Int}

The nodes reachable from node 1, each before its successors apart from the edges closing a loop.
Of a node's successors, the first in `succs` comes last.
"""
function reverse_postorder(succs::Vector{Vector{Int}})::Vector{Int}
    order = Int[]
    seen = falses(length(succs))
    seen[1] = true
    work = Tuple{Int, Int}[(1, 1)]
    while !isempty(work)
        node, next = work[end]
        if next > length(succs[node])
            pop!(work)
            push!(order, node)
            continue
        end
        work[end] = (node, next + 1)
        succ = succs[node][next]
        seen[succ] && continue
        seen[succ] = true
        push!(work, (succ, 1))
    end
    return reverse!(order)
end

"""
    renumber(succs, order)::Vector{Vector{Int}}

The edges `succs` between the nodes in `order`, each named by its position in `order`.
"""
function renumber(succs::Vector{Vector{Int}}, order::Vector{Int})::Vector{Vector{Int}}
    position = zeros(Int, length(succs))
    for (i, node) in enumerate(order)
        position[node] = i
    end
    return Vector{Int}[Int[position[succ] for succ in succs[node]] for node in order]
end

function predecessor_lists(succs::Vector{Vector{Int}})::Vector{Vector{Int}}
    preds = Vector{Int}[Int[] for _ in eachindex(succs)]
    for (node, targets) in enumerate(succs), succ in targets
        push!(preds[succ], node)
    end
    return preds
end

"""
    immediate_dominators(preds)::Vector{Int}

The immediate dominator of each node of a graph numbered in reverse postorder (Cooper, Harvey and
Kennedy, "A Simple, Fast Dominance Algorithm"). Node 1 is its own.
"""
function immediate_dominators(preds::Vector{Vector{Int}})::Vector{Int}
    idom = zeros(Int, length(preds))
    idom[1] = 1
    changed = true
    while changed
        changed = false
        for node in 2:length(preds)
            new = 0
            for pred in preds[node]
                idom[pred] == 0 && continue
                if new == 0
                    new = pred
                    continue
                end
                a, b = pred, new
                while a != b
                    if a > b
                        a = idom[a]
                    else
                        b = idom[b]
                    end
                end
                new = a
            end
            if idom[node] != new
                idom[node] = new
                changed = true
            end
        end
    end
    return idom
end

function dominator_intervals(idom::Vector{Int})::Tuple{Vector{Int}, Vector{Int}}
    n = length(idom)
    # A node comes after its dominator, so sizes add up from the back and starts from the front.
    size = ones(Int, n)
    for node in n:-1:2
        size[idom[node]] += size[node]
    end
    enter = zeros(Int, n)
    enter[1] = 1
    next = fill(2, n)
    for node in 2:n
        enter[node] = next[idom[node]]
        next[idom[node]] += size[node]
        next[node] = enter[node] + 1
    end
    return enter, enter .+ size .- 1
end

"""
    natural_loops(preds, enter, leave)

The innermost loop of each node, and for each loop header the loop around it and the number of
nodes in it. Inner loops are found first, as LLVM's `LoopInfo` does.
"""
function natural_loops(preds::Vector{Vector{Int}}, enter::Vector{Int}, leave::Vector{Int})
    n = length(preds)
    innermost = zeros(Int, n)
    outer = zeros(Int, n)
    work = Int[]
    for header in n:-1:1
        for pred in preds[header]
            enter[header] <= enter[pred] <= leave[header] && push!(work, pred)
        end
        isempty(work) && continue
        innermost[header] = header
        while !isempty(work)
            node = pop!(work)
            node == header && continue
            if innermost[node] == 0
                innermost[node] = header
                append!(work, preds[node])
                continue
            end
            inner = innermost[node]
            while outer[inner] != 0
                inner = outer[inner]
            end
            inner == header && continue
            outer[inner] = header
            append!(work, preds[inner])
        end
    end
    size = zeros(Int, n)
    for node in 1:n
        loop = innermost[node]
        while loop != 0
            size[loop] += 1
            loop = outer[loop]
        end
    end
    return innermost, outer, size
end

function in_loop(innermost::Vector{Int}, outer::Vector{Int}, node::Int, loop::Int)::Bool
    current = innermost[node]
    while current != 0
        current == loop && return true
        current = outer[current]
    end
    return false
end
in_loop(cfg::ControlFlow, node::Int, loop::Int) = in_loop(cfg.innermost, cfg.outer, node, loop)

function ControlFlow(f::LLVM.Function)
    refs = LLVM.API.LLVMBasicBlockRef[]
    numbers = Dict{UInt, Int}()
    bb = LLVM.API.LLVMGetFirstBasicBlock(f)
    while bb != C_NULL
        push!(refs, bb)
        numbers[reference_key(bb)] = length(refs)
        bb = LLVM.API.LLVMGetNextBasicBlock(bb)
    end
    succs = Vector{Int}[Int[numbers[reference_key(succ)] for succ in successor_refs(ref)] for ref in refs]

    order = reverse_postorder(succs)
    refs = refs[order]
    succs = renumber(succs, order)
    preds = predecessor_lists(succs)
    enter, leave = dominator_intervals(immediate_dominators(preds))
    innermost, outer, size = natural_loops(preds, enter, leave)

    # Once more, with the exits of a loop after its other blocks.
    for node in eachindex(succs)
        loop = innermost[node]
        loop == 0 && continue
        inside = Int[]
        leaving = Int[]
        for succ in succs[node]
            push!(in_loop(innermost, outer, succ, loop) ? inside : leaving, succ)
        end
        succs[node] = append!(leaving, inside)
    end
    order = reverse_postorder(succs)
    refs = refs[order]
    succs = renumber(succs, order)
    preds = predecessor_lists(succs)
    enter, leave = dominator_intervals(immediate_dominators(preds))
    innermost, outer, size = natural_loops(preds, enter, leave)

    position = Dict{UInt, Int}()
    for (i, ref) in enumerate(refs)
        position[reference_key(ref)] = i
    end
    return ControlFlow(refs, position, preds, enter, leave, innermost, outer, size)
end

dominates(cfg::ControlFlow, a::Int, b::Int) = cfg.dom_enter[a] <= cfg.dom_enter[b] <= cfg.dom_leave[a]

"""
    loop_entry(cfg, loop)::Int

The block to load a value in that the blocks of `loop` share: the only block that leads into the
loop, if it runs no more often than the loop is entered, or else the loop's header.
"""
function loop_entry(cfg::ControlFlow, loop::Int)::Int
    entry = 0
    for pred in cfg.preds[loop]
        in_loop(cfg, pred, loop) && continue
        entry == 0 || return loop
        entry = pred
    end
    return entry != 0 && cfg.innermost[entry] == cfg.outer[loop] ? entry : loop
end

"""
    load_block(cfg, def, use, size)::Int

The block in which a use in block `use` loads a value that block `def` defines: before the
outermost loop around the use that does not define the value, among those of at most `size`
blocks. The loaded value would be distant itself in a larger loop.
"""
function load_block(cfg::ControlFlow, def::Int, use::Int, size::Int)::Int
    block = use
    loop = cfg.innermost[use]
    while loop != 0 && cfg.loop_size[loop] <= size && !in_loop(cfg, def, loop)
        block = loop_entry(cfg, loop)
        loop = cfg.outer[loop]
    end
    return block
end

"""
    DistantValues

Scratch space of `demote_distant_values!`: the uses of the value at hand (the user, the operand
and the block that reads it), and which blocks a walk has seen (`seen[block] == walk[]`).
"""
struct DistantValues
    cfg::ControlFlow
    limits::DistantLimits
    uses::Vector{Tuple{LLVM.API.LLVMValueRef, Int, Int}}
    seen::Vector{Int}
    walk::Base.RefValue{Int}
    work::Vector{Int}
end
DistantValues(cfg::ControlFlow, limits::DistantLimits) = DistantValues(
    cfg, limits, Tuple{LLVM.API.LLVMValueRef, Int, Int}[], zeros(Int, length(cfg.blocks)), Ref(0), Int[],
)

"""
    collect_uses!(state, val, def)

Fill `state.uses` with the uses of `val` outside block `def`, which defines it. A PHI reads its
operand at the end of the incoming block. Uses that the entry does not reach are left out.
"""
function collect_uses!(state::DistantValues, val::LLVM.API.LLVMValueRef, def::Int)
    cfg = state.cfg
    empty!(state.uses)
    use = LLVM.API.LLVMGetFirstUse(val)
    previous = C_NULL
    while use != C_NULL
        user = LLVM.API.LLVMGetUser(use)
        use = LLVM.API.LLVMGetNextUse(use)
        LLVM.API.LLVMIsAInstruction(user) == C_NULL && continue
        phi = LLVM.API.LLVMIsAPHINode(user) != C_NULL
        block = get(cfg.position, reference_key(LLVM.API.LLVMGetInstructionParent(user)), 0)
        !phi && (block == 0 || block == def) && continue
        # Every operand of a user is found at once.
        user == previous && continue
        previous = user
        for i in 0:(LLVM.API.LLVMGetNumOperands(user) - 1)
            LLVM.API.LLVMGetOperand(user, i) == val || continue
            if phi
                incoming = LLVM.API.LLVMGetIncomingBlock(user, i)
                block = get(cfg.position, reference_key(incoming), 0)
                (block == 0 || block == def) && continue
            end
            push!(state.uses, (user, i, block))
        end
    end
    return
end

"""
    is_distant!(state, val, def)::Bool

Whether `val` is live in more than `limits.blocks` blocks other than `def`, which defines it.
Fills `state.uses`. The walk stops at that many blocks, so its cost does not depend on the size
of the function.
"""
function is_distant!(state::DistantValues, val::LLVM.API.LLVMValueRef, def::Int)::Bool
    collect_uses!(state, val, def)
    isempty(state.uses) && return false
    cfg = state.cfg
    state.walk[] += 1
    walk = state.walk[]
    state.seen[def] = walk
    work = empty!(state.work)
    count = 0
    for (_, _, block) in state.uses
        state.seen[block] == walk && continue
        state.seen[block] = walk
        count += 1
        push!(work, block)
    end
    while !isempty(work) && count <= state.limits.blocks
        for pred in cfg.preds[pop!(work)]
            state.seen[pred] == walk && continue
            state.seen[pred] = walk
            count += 1
            push!(work, pred)
        end
    end
    return count > state.limits.blocks
end

"""
    is_static_alloca(inst, entry)::Bool

Whether `inst` is a stack slot of the function's frame, whose address no register needs to hold.
"""
is_static_alloca(inst::LLVM.API.LLVMValueRef, entry::LLVM.API.LLVMBasicBlockRef)::Bool =
    LLVM.API.LLVMIsAAllocaInst(inst) != C_NULL &&
    LLVM.API.LLVMGetInstructionParent(inst) == entry &&
    LLVM.API.LLVMIsAConstantInt(LLVM.API.LLVMGetOperand(inst, 0)) != C_NULL

"""
    is_derived_address(inst)::Bool

Whether `inst` is a pointer cast, or an address at a constant offset. Computing it again costs
no more than loading it, and it folds into the memory accesses that use it.
"""
function is_derived_address(inst::LLVM.API.LLVMValueRef)::Bool
    opcode = LLVM.API.LLVMGetInstructionOpcode(inst)
    if opcode == LLVM.API.LLVMBitCast || opcode == LLVM.API.LLVMAddrSpaceCast
        return LLVM.API.LLVMGetTypeKind(LLVM.API.LLVMTypeOf(inst)) == LLVM.API.LLVMPointerTypeKind
    end
    opcode == LLVM.API.LLVMGetElementPtr || return false
    LLVM.API.LLVMGetTypeKind(LLVM.API.LLVMTypeOf(inst)) == LLVM.API.LLVMPointerTypeKind || return false
    for i in 1:(LLVM.API.LLVMGetNumOperands(inst) - 1)
        LLVM.API.LLVMIsAConstantInt(LLVM.API.LLVMGetOperand(inst, i)) == C_NULL && return false
    end
    return true
end

"""
    can_store(val)::Bool

Whether a value of this type can be kept in a stack slot.
"""
function can_store(val::LLVM.API.LLVMValueRef)::Bool
    kind = LLVM.API.LLVMGetTypeKind(LLVM.API.LLVMTypeOf(val))
    return kind in (
        LLVM.API.LLVMIntegerTypeKind, LLVM.API.LLVMPointerTypeKind,
        LLVM.API.LLVMHalfTypeKind, LLVM.API.LLVMBFloatTypeKind, LLVM.API.LLVMFloatTypeKind,
        LLVM.API.LLVMDoubleTypeKind, LLVM.API.LLVMFP128TypeKind, LLVM.API.LLVMX86_FP80TypeKind,
        LLVM.API.LLVMVectorTypeKind, LLVM.API.LLVMStructTypeKind, LLVM.API.LLVMArrayTypeKind,
    )
end

"""
    first_insertion_point(bb)::LLVMValueRef

The first instruction of `bb` that is not a PHI.
"""
function first_insertion_point(bb::LLVM.API.LLVMBasicBlockRef)::LLVM.API.LLVMValueRef
    inst = LLVM.API.LLVMGetFirstInstruction(bb)
    while LLVM.API.LLVMIsAPHINode(inst) != C_NULL
        inst = LLVM.API.LLVMGetNextInstruction(inst)
    end
    return inst
end

load_block_key(read::Tuple{LLVM.API.LLVMValueRef, Int, Int, Int}) = read[4]

"""
    demote_value!(state, builder, val, def, store_before)

Replace the distant uses of `val`, which block `def` defines, by loads of a new stack slot, or by
copies of `val` if it is an address derived from another value. The slot is written before the
instruction `store_before`. Returns whether a use was replaced.
"""
function demote_value!(
        state::DistantValues, builder::LLVM.IRBuilder, val::LLVM.API.LLVMValueRef, def::Int,
        store_before::LLVM.API.LLVMValueRef,
    )::Bool
    cfg = state.cfg
    reads = Tuple{LLVM.API.LLVMValueRef, Int, Int, Int}[]
    for (user, operand, block) in state.uses
        push!(reads, (user, operand, block, load_block(cfg, def, block, state.limits.blocks)))
    end
    sort!(reads; by = load_block_key, alg = MergeSort)

    derived = LLVM.API.LLVMIsAInstruction(val) != C_NULL && is_derived_address(val)
    ty = LLVM.API.LLVMTypeOf(val)
    slot = LLVM.API.LLVMValueRef(C_NULL)
    # Where the value is available: the blocks it is defined, loaded or copied in, in order.
    available = Tuple{Int, LLVM.API.LLVMValueRef}[(def, val)]
    changed = false
    for (user, operand, _, block) in reads
        new = LLVM.API.LLVMValueRef(C_NULL)
        for i in length(available):-1:1
            from, copy = available[i]
            block - from > state.limits.window && break
            if dominates(cfg, from, block)
                new = copy
                break
            end
        end
        if new == C_NULL
            before = first_insertion_point(cfg.blocks[block])
            if derived
                new = LLVM.API.LLVMInstructionClone(val)
                LLVM.API.LLVMPositionBuilderBefore(builder, before)
                LLVM.API.LLVMInsertIntoBuilder(builder, new)
            else
                if slot == C_NULL
                    entry = LLVM.API.LLVMGetFirstInstruction(cfg.blocks[1])
                    LLVM.API.LLVMPositionBuilderBefore(builder, entry)
                    slot = LLVM.API.LLVMBuildAlloca(builder, ty, "distant")
                    LLVM.API.LLVMPositionBuilderBefore(builder, store_before)
                    LLVM.API.LLVMBuildStore(builder, val, slot)
                end
                LLVM.API.LLVMPositionBuilderBefore(builder, before)
                new = LLVM.API.LLVMBuildLoad2(builder, ty, slot, "distant.load")
            end
            push!(available, (block, new))
        end
        new == val && continue
        LLVM.API.LLVMSetOperand(user, operand, new)
        changed = true
    end
    return changed
end

"""
    has_irregular_control_flow(f::LLVM.Function)::Bool

Whether `f` makes a call that can return more than once, such as the `sigsetjmp` of a `try`, or
catches C++ exceptions, whose landing pads must come first in their block.
"""
function has_irregular_control_flow(f::LLVM.Function)::Bool
    LLVM.API.LLVMHasPersonalityFn(f) != 0 && return true
    for bb in f.blocks
        inst = LLVM.API.LLVMGetFirstInstruction(bb)
        while inst != C_NULL
            if LLVM.API.LLVMIsACallInst(inst) != C_NULL
                call = LLVM.Instruction(inst)::LLVM.CallInst
                haskey(call.function_attributes, :returns_twice) && return true
                callee = call.called_operand
                callee isa LLVM.Function && haskey(callee.function_attributes, :returns_twice) && return true
            end
            inst = LLVM.API.LLVMGetNextInstruction(inst)
        end
    end
    return false
end

"""
    can_demote(val, entry)::Bool

Whether the instruction or argument `val` can be kept in a stack slot instead of a register. An
argument that is the address of the caller's memory, or that has a register of its own, cannot.
"""
function can_demote(val::LLVM.API.LLVMValueRef, entry::LLVM.API.LLVMBasicBlockRef)::Bool
    can_store(val) || return false
    LLVM.API.LLVMIsAInstruction(val) == C_NULL && return true
    return !is_static_alloca(val, entry) && LLVM.API.LLVMIsATerminatorInst(val) == C_NULL
end

function demotable_arguments(f::LLVM.Function)::Vector{LLVM.API.LLVMValueRef}
    args = LLVM.API.LLVMValueRef[]
    for (i, arg) in enumerate(f.parameters)
        attrs = f.parameter_attributes[i]
        any(Base.Fix1(haskey, attrs), (:byval, :inalloca, :preallocated, :swiftself, :swifterror)) && continue
        push!(args, arg.ref)
    end
    return args
end

"""
    has_distant_values(state, args)::Bool

Whether the function with the arguments `args` has enough distant values to act on.
"""
function has_distant_values(state::DistantValues, args::Vector{LLVM.API.LLVMValueRef})::Bool
    blocks = state.cfg.blocks
    limits = state.limits
    needed = max(limits.values, cld(limits.work, length(blocks)))
    count = 0
    for arg in args
        count += can_demote(arg, blocks[1]) && is_distant!(state, arg, 1)
    end
    for (block, bb) in enumerate(blocks)
        inst = LLVM.API.LLVMGetFirstInstruction(bb)
        while inst != C_NULL
            count += is_distant!(state, inst, block) && can_demote(inst, blocks[1])
            count >= needed && return true
            inst = LLVM.API.LLVMGetNextInstruction(inst)
        end
    end
    return count >= needed
end

"""
    demote_distant_values!(f::LLVM.Function, limits = distant_limits[])::Bool

Keep the values of `f` that are live across many blocks in stack slots, if there are enough of
them (see `DistantLimits`). Returns whether `f` changed.

This is only for code that goes straight to instruction selection: `mem2reg` or GVN would undo
it, and before GC lowering a slot would hide a reference from the garbage collector.
"""
function demote_distant_values!(f::LLVM.Function, limits::DistantLimits = distant_limits[])::Bool
    length(f.blocks) > limits.blocks || return false
    cfg = ControlFlow(f)
    state = DistantValues(cfg, limits)
    args = demotable_arguments(f)
    has_distant_values(state, args) || return false
    # LLVM keeps values across a second return itself, and knows which of them it may.
    has_irregular_control_flow(f) && return false
    entry = cfg.blocks[1]
    changed = false
    insts = LLVM.API.LLVMValueRef[]
    @dispose builder = IRBuilder() begin
        # Users before operands: a copied address is a new use of the address it derives from.
        for block in length(cfg.blocks):-1:1
            empty!(insts)
            inst = LLVM.API.LLVMGetFirstInstruction(cfg.blocks[block])
            while inst != C_NULL
                push!(insts, inst)
                inst = LLVM.API.LLVMGetNextInstruction(inst)
            end
            for inst in Iterators.reverse(insts)
                is_distant!(state, inst, block) && can_demote(inst, entry) || continue
                next = LLVM.API.LLVMIsAPHINode(inst) == C_NULL ?
                    LLVM.API.LLVMGetNextInstruction(inst) : first_insertion_point(cfg.blocks[block])
                changed |= demote_value!(state, builder, inst, block, next)
            end
        end
        for arg in args
            can_demote(arg, entry) && is_distant!(state, arg, 1) || continue
            changed |= demote_value!(state, builder, arg, 1, LLVM.API.LLVMGetFirstInstruction(entry))
        end
    end
    return changed
end

demote_distant_values_pass!(f::LLVM.Function)::Bool = demote_distant_values!(f)
DemoteDistantValuesPass() = FunctionPass("enzyme_demote_distant_values", demote_distant_values_pass!)
