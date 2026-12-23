# Julia's `JuliaLICMPass` moves a GC write barrier in front of a loop when the loop changes
# neither the object nor the stored reference. The store stays in the loop, so the barrier
# then runs before it. That is only right while nothing in the loop can collect. Otherwise
# a collection between the two makes the object old, the store into it is never recorded,
# and a later quick collection frees what only that object refers to. That the loop keeps the
# reference alive across the collection is not enough: a younger one is then old, but not
# marked. Julia's own pipeline has the same problem, in 1.10 to 1.14.
#
# Derivatives run that pass over the code of the function and over what libEnzyme adds. It
# gives a stack slot whose address the reverse pass needs an allocation in front of the loop,
# and stores into it in every iteration, next to the loop's own cache allocations. So around
# `JuliaLICMPass` the barriers of a loop that may collect are calls of another function,
# which that pass does not know.

const HELD_BARRIER_PREFIX = "enzyme.held."

const OBJECT_WRITE_BARRIERS = (
    "julia.write_barrier",
    "julia.object_write_barrier",
    "julia.field_write_barrier.p11",
    "julia.field_write_barrier.p13",
)

function held_barrier!(barrier::LLVM.Function)::LLVM.Function
    held, _ = get_function!(
        barrier.parent, HELD_BARRIER_PREFIX * barrier.name, barrier.function_type,
        collect(LLVM.Attribute, barrier.function_attributes),
    )
    return held
end

"""
    hold_write_barriers!(f::LLVM.Function, am)::Bool

Before `JuliaLICMPass`, rename the write barriers of `f` in every loop nest that may
collect, so that the pass leaves them behind their stores. It decides for the outermost
loop: the pass moves a barrier out of one loop after another. The attributes of a call do
not tell whether it collects before [`restore_safepoint_effects!`](@ref), as `readnone`
math functions have a safepoint too, so `may_collect` goes by the name of the function.
[`release_write_barriers!`](@ref) undoes it. Return whether the IR changed.
"""
function hold_write_barriers!(f::LLVM.Function, am)::Bool
    declared = f.parent.functions
    any(Base.Fix1(haskey, declared), OBJECT_WRITE_BARRIERS) || return false
    changed = false
    barriers = LLVM.CallBase[]
    for loop in am[LLVM.LoopInfo]
        empty!(barriers)
        collects = false
        for bb in loop.blocks, inst in bb.instructions
            isa(inst, LLVM.CallBase) || continue
            collects |= !isa(inst, LLVM.CallInst) || may_collect(inst)
            callee = inst.called_operand
            if isa(callee, LLVM.Function) && callee.name in OBJECT_WRITE_BARRIERS
                push!(barriers, inst)
            end
        end
        collects || continue
        for call in barriers
            call.called_operand = held_barrier!(call.called_operand)
            changed = true
        end
    end
    return changed
end

"""
    release_write_barriers!(f::LLVM.Function)::Bool

Give the barriers that [`hold_write_barriers!`](@ref) renamed in `f` their names back.
Return whether the IR changed.
"""
function release_write_barriers!(f::LLVM.Function)::Bool
    declared = f.parent.functions
    changed = false
    for name in OBJECT_WRITE_BARRIERS
        held = HELD_BARRIER_PREFIX * name
        haskey(declared, held) || continue
        barrier = declared[name]
        # Both passes run on one function before the next, so these are all in `f`.
        for call in collect(declared[held].users)
            call.called_operand = barrier
            changed = true
        end
    end
    return changed
end

"""
    erase_held_barriers!(mod::LLVM.Module)

Erase the declarations [`hold_write_barriers!`](@ref) added, which the pass on one function
must leave to the module.
"""
function erase_held_barriers!(mod::LLVM.Module)
    declared = mod.functions
    for name in OBJECT_WRITE_BARRIERS
        held = HELD_BARRIER_PREFIX * name
        haskey(declared, held) && LLVM.erase!(declared[held])
    end
    return nothing
end

HoldWriteBarriersPass() =
    FunctionPass("enzyme_hold_write_barriers", hold_write_barriers!; analyses = true)
ReleaseWriteBarriersPass() =
    FunctionPass("enzyme_release_write_barriers", release_write_barriers!; required = true)
