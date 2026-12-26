# Repairs `known_math_inlined`, `known_math_inline_budget` and `known_math_loop_budget`.
#
# Enzyme keeps a call of a Julia math function that it differentiates itself (`known_ops`:
# `exp`, `log1p`, `sin`, `^`, ...) as a call: the interpreter does not inline it and
# `handle_compiled` marks its body `noinline`, so that libEnzyme sees the call, applies its
# derivative and recomputes the call in the reverse pass. After differentiation nothing puts
# the body back: the post-AD pipeline's only inliner is `AlwaysInlinerPass`. A loop over
# straight-line code that inlines `exp` in its primal (`@inline exp(x)`, as a vectorized
# `@simd` reduction does) then calls the body once per element in the augmented primal and in
# the reverse pass. The call keeps both loops scalar, and since the body begins with a GC
# safepoint, GC lowering roots the loop's live references before every call
# (`restore_safepoint_effects!`).
#
# The code that runs inlines these bodies within a per-caller budget. Julia inlines at the
# level of its IR, where the callee has no entry safepoint. Remove the compiled body's
# entry safepoint before inlining. A math body has no unbounded loop that it would leave
# without a safepoint. Only the code that runs is changed. `_thunk` keeps the bitcode an
# outer derivative imports before it calls `inline_known_math!`, so an outer derivative still
# sees the calls and differentiates them itself.

"""
    known_math_names

The `enzyme_math` names that `handle_compiled` gives the Julia bodies of the math functions
in `known_ops`, for `Float64` and (with an `f` suffix) `Float32`.
"""
const known_math_names = let names = Set{String}()
    for (name, _, _) in values(known_ops)
        push!(names, String(name), String(name) * "f")
    end
    # `find_math_method` names `^` with an integer exponent `powi`.
    push!(names, "powi", "powif")
    names
end

"""
    InlineKnownMath

Whether `inline_known_math!` inlines the Julia bodies of known math functions into the code
that runs. A diagnostic switch for comparing both in one process: it applies to derivatives
compiled after it is set.
"""
const InlineKnownMath = Ref(true)

"""
    is_known_math_body(f::LLVM.Function)::Bool

Whether `f` is the Julia body of a function in `known_ops` (see [`known_math_names`](@ref)).
"""
function is_known_math_body(f::LLVM.Function)::Bool
    isempty(f.blocks) && return false
    name = enzyme_math_name(f)
    return name !== nothing && name in known_math_names
end

"""
    is_safepoint_fence(ref::LLVM.API.LLVMValueRef)::Bool

Whether `ref` is a fence that orders memory only against the compiler
(`syncscope("singlethread")`), as Julia emits on each side of a safepoint.
"""
function is_safepoint_fence(ref::LLVM.API.LLVMValueRef)::Bool
    ref == C_NULL && return false
    inst = LLVM.Instruction(ref)
    return inst isa LLVM.FenceInst && Bool(LLVM.API.LLVMIsAtomicSingleThread(inst))
end

"""
    remove_entry_safepoint!(f::LLVM.Function)

Remove the GC safepoint Julia emits at the entry of `f`: the call of `julia.safepoint`, the
single-thread fences around it, and the atomic load of the safepoint page it reads. LLVM
keeps all of these, as each may write memory, and none of them can be vectorized.
"""
function remove_entry_safepoint!(f::LLVM.Function)
    safepoints = LLVM.CallInst[]
    for inst in LLVM.instructions(first(f.blocks))
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        callee isa LLVM.Function && LLVM.name(callee) == "julia.safepoint" || continue
        push!(safepoints, inst)
    end
    for call in safepoints
        page = LLVM.operands(call)[1]
        before = LLVM.API.LLVMGetPreviousInstruction(call)
        after = LLVM.API.LLVMGetNextInstruction(call)
        is_safepoint_fence(after) && LLVM.erase!(LLVM.Instruction(after))
        is_safepoint_fence(before) && LLVM.erase!(LLVM.Instruction(before))
        LLVM.erase!(call)
        if page isa LLVM.LoadInst && isempty(LLVM.uses(page))
            LLVM.erase!(page)
        end
    end
    return nothing
end

# In a generated derivative each unrolled column can contribute two more copies of
# the same math body, with all its branches. Register allocation then has to split
# live ranges across hundreds of extra blocks. Allow a few dozen copies of a body
# the size of Float64 exp (about 50 instructions), independently for each caller.
const KNOWN_MATH_INLINE_BUDGET = 2048

# For a caller over budget, prefer calls in more deeply nested loops.
# Keep sites at the same depth together. Picking individual calls in
# use-list order can leave a loop scalar, or arbitrarily favor one of many
# unrolled columns. Giving each column a fresh budget defeats the bound.
struct BudgetMathLoops
    sites::Vector{Tuple{LLVM.CallBase, Int}}
end

# The loops of the function that a pass runs on. LLVM.jl asks for an analysis through calls of
# unknown types, which the methods of other packages match (StaticArrays' for `cconvert`). The
# dynamic call keeps such a package from discarding the pass with that code.
loop_info(am::LLVM.FunctionAnalysisManager) =
    Base.inferencebarrier(getindex)(am, LLVM.LoopInfo)::LLVM.LoopInfo

function (pass::BudgetMathLoops)(::LLVM.Function, am)
    loops = loop_info(am)
    # Number each loop once, without walking up the nest for each call.
    depth = Dict{LLVM.Loop, Int}()
    work = collect(loops)
    for loop in work
        parent = loop.parent
        depth[loop] = parent === nothing ? 1 : depth[parent] + 1
        append!(work, loop.subloops)
    end

    growth = zeros(Int, length(work))
    for (call, cost) in pass.sites
        loop = loops[call.parent]
        loop === nothing || (growth[depth[loop]] += cost)
    end
    remaining = KNOWN_MATH_INLINE_BUDGET
    inline_depth = falses(length(growth))
    for d in reverse(eachindex(growth))
        growth[d] > remaining && continue
        inline_depth[d] = true
        remaining -= growth[d]
    end
    # A call-site noinline overrides the callee's alwaysinline in AlwaysInlinerPass.
    for (call, _) in pass.sites
        loop = loops[call.parent]
        loop !== nothing && inline_depth[depth[loop]] && continue
        push!(call.function_attributes, EnumAttribute(:noinline))
    end
    return true
end

# Merge the calls of `f`, a math body that accesses no memory, that take the same arguments, where
# one runs before the other, and return whether there were any. The reverse part calls a function
# again for a value the forward part has, as `exp` for the derivative of `exp`. The optimizer
# merges such calls only while they are calls: of two inlined bodies, the branches remain twice.
function merge_known_math_calls!(f::LLVM.Function)::Bool
    # Per function, the calls by their arguments.
    callers = Dict{LLVM.Function, Dict{Vector{LLVM.Value}, Vector{LLVM.CallInst}}}()
    for call in f.users
        call isa LLVM.CallInst && call.called_operand == f || continue
        groups = get!(Dict{Vector{LLVM.Value}, Vector{LLVM.CallInst}}, callers, call.parent.parent)
        push!(get!(Vector{LLVM.CallInst}, groups, collect(LLVM.Value, call.arguments)), call)
    end
    merged = false
    for (caller, groups) in callers
        length(groups) < sum(length, values(groups)) || continue
        # Merging calls leaves the control flow, and so the tree, as it is.
        @dispose tree = LLVM.DomTree(caller) begin
            for calls in values(groups)
                merged |= merge_equal_calls!(tree, calls)
            end
        end
    end
    return merged
end

# Of `calls`, which all return the same value, keep those that no other one precedes.
function merge_equal_calls!(tree::LLVM.DomTree, calls::Vector{LLVM.CallInst})::Bool
    before = length(calls)
    i = 1
    while i <= length(calls)
        kept = earlier_call(tree, calls, calls[i])
        if kept === nothing
            i += 1
            continue
        end
        # What the remaining call may assume, both could.
        kept.fast_math = map(&, NamedTuple(kept.fast_math), NamedTuple(calls[i].fast_math))
        LLVM.replace_uses!(calls[i], kept)
        LLVM.erase!(calls[i])
        deleteat!(calls, i)
    end
    return length(calls) < before
end

# One of `calls` that runs before `call` whenever `call` runs, or `nothing`.
function earlier_call(tree::LLVM.DomTree, calls::Vector{LLVM.CallInst}, call::LLVM.CallInst)::Union{Nothing, LLVM.CallInst}
    for other in calls
        other != call && instruction_dominates(tree, other, call) && return other
    end
    return nothing
end

"""
    inline_known_math!(mod::LLVM.Module)

Remove the entry safepoint from each Julia math body in `mod` (see [`is_known_math_body`](@ref))
and mark it `alwaysinline` for `post_optimize!`. Respect explicit call-site attributes. Merge
equal calls first (see [`merge_known_math_calls!`](@ref)).
If the estimated growth from the remaining direct calls exceeds `KNOWN_MATH_INLINE_BUDGET`,
spend that budget on whole loop depths that fit, deepest first. Leave calls outside loops
and at depths that do not fit as calls.
Call it only on code that runs, after keeping any copy an outer derivative imports.
"""
function inline_known_math!(mod::LLVM.Module)
    InlineKnownMath[] || return nothing
    sites = Dict{LLVM.Function, Vector{Tuple{LLVM.CallBase, Int}}}()
    bodies = LLVM.Function[]
    for f in mod.functions
        is_known_math_body(f) || continue
        remove_entry_safepoint!(f)
        delete!(f.function_attributes, :noinline)
        push!(f.function_attributes, EnumAttribute(:alwaysinline))
        push!(bodies, f)
    end
    # Merging two calls can make the arguments of others equal.
    merged = true
    while merged
        merged = false
        for f in bodies
            is_readnone(f) && (merged |= merge_known_math_calls!(f))
        end
    end
    for f in bodies
        # A copy replaces the call and loses its return. Count the body just once.
        cost = instruction_count(f) - 2
        cost > 0 || continue
        for call in f.users
            call isa LLVM.CallBase && call.called_operand == f || continue
            haskey(call.function_attributes, :noinline) && continue
            haskey(call.function_attributes, :alwaysinline) && continue
            caller = call.parent.parent
            push!(get!(Vector{Tuple{LLVM.CallBase, Int}}, sites, caller), (call, cost))
        end
    end
    for (caller, calls) in sites
        sum(last, calls) > KNOWN_MATH_INLINE_BUDGET || continue
        pass = FunctionPass(
            "enzyme_budget_math_loops", BudgetMathLoops(calls); analyses = true, required = true,
        )
        run!(pass, caller)
    end
    return nothing
end
