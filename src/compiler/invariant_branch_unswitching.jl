# Repair `invariant_branch_unswitching`.
#
# The loop passes after differentiation unswitch loops on loop-invariant conditions
# (`SimpleLoopUnswitch` with `nontrivial = true`), but only after `inline_known_math!` has
# marked the Julia bodies of known math functions `alwaysinline` and `AlwaysInlinerPass` has
# inlined them. A loop that branches on a condition computed before it, with a call such as
# `exp` in an arm, has by then grown beyond LLVM's size threshold for duplicating a loop. Its
# reverse tests the condition in every iteration, recomputes the arm the condition rules out,
# and is not vectorized. `addOptimizationPasses!` therefore unswitches once more while those
# calls are still calls.
#
# It does so only in a function with such a loop. Unswitching every function there also
# multiplied the loops of a five-dimensional broadcast's derivative (`test/advanced.jl`,
# "Broadcast noalias"), whose later unrolling then took more than twice as long on Julia 1.10.
# LLVM has no per-loop switch for nontrivial unswitching, but it skips nontrivial unswitching
# in a function marked `optsize`. Every other function carries that mark while the unswitching
# runs, beside a marker that says the mark was added here.
#
# A comparison that a guard of the forward pass already decides is folded twice: before that
# early unswitching, and again after the later jump threading for every function. Only then
# does the guard dominate the copy of the comparison that the reverse pass recomputes, since
# jump threading removes the switch through which the reverse pass is entered.

"""
    EarlyUnswitchSkip

The string attribute that marks a function to which `skip_early_unswitch!` added `optsize`, so
that `restore_after_early_unswitch!` removes both again.
"""
const EarlyUnswitchSkip = "enzyme_early_unswitch_skip"

"""
    calls_inlined_math(call::LLVM.CallInst)::Bool

Whether `call` calls the Julia body of a known math function that `AlwaysInlinerPass` will
inline (see [`inline_known_math!`](@ref)).
"""
function calls_inlined_math(call::LLVM.CallInst)::Bool
    callee = call.called_operand
    callee isa LLVM.Function || return false
    return haskey(callee.function_attributes, :alwaysinline) &&
        !haskey(call.function_attributes, :noinline) && is_known_math_body(callee)
end

"""
    invariant_condition(cond, component, c, position, depth)::Bool

Whether `cond`, which a branch in the strongly connected component `c` of its function's
blocks tests, is computed outside that component: an argument, an instruction in another
block, or (up to `depth` levels) an `and`, `or`, `xor` or `select` with such an operand. These
are the conditions `SimpleLoopUnswitch` unswitches on, wholly or in part. `component` maps
each block's position (`position`, keyed by `reference_key`) to its component.
"""
function invariant_condition(
        cond::LLVM.Value, component::Vector{Int}, c::Int, position::Dict{UInt, Int}, depth::Int,
    )::Bool
    cond isa LLVM.Argument && return true
    cond isa LLVM.Instruction || return false
    i = get(position, reference_key(cond.parent.ref), 0)
    (i == 0 || component[i] != c) && return true
    depth > 0 || return false
    opcode = LLVM.API.LLVMGetInstructionOpcode(cond)
    opcode in (LLVM.API.LLVMAnd, LLVM.API.LLVMOr, LLVM.API.LLVMXor, LLVM.API.LLVMSelect) || return false
    for operand in LLVM.operands(cond)
        invariant_condition(operand, component, c, position, depth - 1) && return true
    end
    return false
end

"""
    has_invariant_branch_math_loop(f::LLVM.Function)::Bool

Whether a loop of `f` (a strongly connected set of its blocks) both calls the Julia body of a
known math function that `AlwaysInlinerPass` will inline and branches on a condition
computed outside the loop.
"""
function has_invariant_branch_math_loop(f::LLVM.Function)::Bool
    blks = collect(f.blocks)
    n = length(blks)
    n == 0 && return false
    position = Dict{UInt, Int}()
    for (i, bb) in enumerate(blks)
        position[reference_key(bb.ref)] = i
    end
    succ = Vector{Int}[Int[] for _ in 1:n]
    for (i, bb) in enumerate(blks)
        term = bb.terminator
        term === nothing && continue
        for target in term.successors
            j = get(position, reference_key(target.ref), 0)
            j == 0 || push!(succ[i], j)
        end
    end
    component = strongly_connected_components(succ)
    sizes = zeros(Int, n)
    for i in 1:n
        sizes[component[i]] += 1
    end
    math = falses(n)
    for (i, bb) in enumerate(blks)
        sizes[component[i]] > 1 || i in succ[i] || continue
        math[component[i]] && continue
        for inst in LLVM.instructions(bb)
            if inst isa LLVM.CallInst && calls_inlined_math(inst)
                math[component[i]] = true
                break
            end
        end
    end
    any(math) || return false
    for (i, bb) in enumerate(blks)
        c = component[i]
        math[c] || continue
        term = bb.terminator
        cond = if term isa LLVM.BrInst && LLVM.isconditional(term)
            term.condition
        elseif term isa LLVM.SwitchInst
            LLVM.operands(term)[1]
        else
            continue
        end
        invariant_condition(cond, component, c, position, 4) && return true
    end
    return false
end

# LLVM encodes an fcmp predicate as a set of outcomes: equal, greater, less,
# unordered. In particular, the false edge of "unordered or <=" proves ">"
# even with NaNs. Do not infer this from the false edge of ordered "<=".
function implied_fcmp(outcomes::Int, test::LLVM.FCmpInst)
    matches = outcomes & Int(test.predicate)
    matches == 0 && return false
    matches == outcomes && return true
    return nothing
end

# The test can have been hoisted above the guard. Only replace it if every
# use is reached through the same edge. PHI operands are used on edges.
function guarded_fcmp_uses(tree, entry::LLVM.BasicBlock, test::LLVM.FCmpInst)::Bool
    for use in test.uses
        user = use.user
        user isa LLVM.Instruction && !(user isa LLVM.PHIInst) || return false
        LLVM.dominates(tree, entry, user.parent) || return false
    end
    return true
end

"""
    fold_guarded_fcmps!(f::LLVM.Function)::Bool

Fold a floating-point comparison implied by a branch on the same operands.
For example, inside a sum guarded by `s > 0`, a test of `s == 0`
needs no separate loop version. Otherwise LLVM can spend its unswitching
budget on copies of the forward loop and leave all the invariant tests in
the reverse loop. Keep LLVM's size and sibling limits for both loops.
Runs before the early unswitching ([`skip_early_unswitch!`](@ref)) and as
[`FoldGuardedComparisonsPass`](@ref).
"""
function fold_guarded_fcmps!(f::LLVM.Function)::Bool
    guards = Dict{Tuple{LLVM.Value, LLVM.Value}, Vector{Tuple{LLVM.BasicBlock, Int}}}()
    for bb in f.blocks
        branch = bb.terminator
        branch isa LLVM.BrInst && LLVM.isconditional(branch) || continue
        guard = branch.condition
        guard isa LLVM.FCmpInst || continue
        key = (guard.operands[1], guard.operands[2])
        entries = get!(guards, key, Tuple{LLVM.BasicBlock, Int}[])
        for (i, entry) in enumerate(branch.successors)
            # Bound the dominance queries per use, even for repeated guards.
            length(entries) < 16 || break
            # A second incoming edge would bypass the guard.
            count(Returns(true), Iterators.take(entry.predecessors, 2)) == 1 || continue
            outcomes = Int(guard.predicate)
            i == 1 || (outcomes ⊻= Int(LLVM.API.LLVMRealPredicateTrue))
            push!(entries, (entry, outcomes))
        end
    end
    isempty(guards) && return false
    changed = false
    @dispose tree = LLVM.DomTree(f) begin
        for bb in f.blocks, test in bb.instructions
            test isa LLVM.FCmpInst && !isempty(test.uses) || continue
            entries = get(guards, (test.operands[1], test.operands[2]), nothing)
            entries === nothing && continue
            for (entry, outcomes) in entries
                result = implied_fcmp(outcomes, test)
                result === nothing && continue
                guarded_fcmp_uses(tree, entry, test) || continue
                LLVM.replace_uses!(test, LLVM.ConstantInt(result))
                changed = true
                break
            end
        end
    end
    return changed
end

"""
    skip_early_unswitch!(f::LLVM.Function)::Bool

Mark `f` `optsize` for the unswitching before the known math bodies are inlined, unless a
loop of `f` branches on an invariant condition and calls such a body
([`has_invariant_branch_math_loop`](@ref)) or `f` is `optsize` already. In functions
admitted to the pass, simplify redundant guards first. Return whether the IR changed.
"""
function skip_early_unswitch!(f::LLVM.Function)::Bool
    isempty(f.blocks) && return false
    attrs = f.function_attributes
    haskey(attrs, :optsize) && return false
    has_invariant_branch_math_loop(f) && return fold_guarded_fcmps!(f)
    push!(attrs, EnumAttribute(:optsize))
    push!(attrs, StringAttribute(EarlyUnswitchSkip))
    return true
end

"""
    restore_after_early_unswitch!(f::LLVM.Function)::Bool

Remove the `optsize` that [`skip_early_unswitch!`](@ref) added to `f`, and its marker.
"""
function restore_after_early_unswitch!(f::LLVM.Function)::Bool
    attrs = f.function_attributes
    haskey(attrs, EarlyUnswitchSkip) || return false
    delete!(attrs, :optsize)
    delete!(attrs, EarlyUnswitchSkip)
    return true
end

"""
    FoldGuardedComparisonsPass()

Run [`fold_guarded_fcmps!`](@ref) on every function. `addOptimizationPasses!` runs it after
jump threading has removed the switch that enters the reverse pass, when a guard of the forward
pass dominates the reverse pass's copies of its comparisons, and before EarlyCSE removes the
arms that the folded comparisons rule out. The loop passes then measure the loops without them.
"""
FoldGuardedComparisonsPass() = FunctionPass("enzyme_fold_guarded_comparisons", fold_guarded_fcmps!)
SkipEarlyUnswitchPass() = FunctionPass("enzyme_skip_early_unswitch", skip_early_unswitch!)
RestoreAfterEarlyUnswitchPass() =
    FunctionPass("enzyme_restore_after_early_unswitch", restore_after_early_unswitch!)
