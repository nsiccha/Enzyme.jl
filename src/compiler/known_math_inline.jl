# Repair `known_math_inlined`.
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
# The code that runs inlines these bodies. Julia inlines a function at the level of its IR,
# where the callee has no entry safepoint. The compiled body begins with one, so it is removed
# before the body is inlined; a math body holds no unbounded loop that it would leave
# without a safepoint. Only the code that runs is changed: `_thunk` keeps the bitcode an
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
    attr = get(f.function_attributes, "enzyme_math", nothing)
    attr isa LLVM.StringAttribute || return false
    return attr.value in known_math_names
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

"""
    inline_known_math!(mod::LLVM.Module)

Give the Julia bodies of known math functions in `mod` (see [`is_known_math_body`](@ref)) no
entry safepoint and `alwaysinline`, so that `post_optimize!` inlines them into the derivative.
Call it only on code that runs, after keeping any copy an outer derivative imports.
"""
function inline_known_math!(mod::LLVM.Module)
    InlineKnownMath[] || return nothing
    for f in mod.functions
        is_known_math_body(f) || continue
        remove_entry_safepoint!(f)
        delete!(f.function_attributes, :noinline)
        push!(f.function_attributes, EnumAttribute(:alwaysinline))
    end
    return nothing
end
