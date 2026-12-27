# A derivative that undoes a growth can leave the gradient buffer too short
# for a second call. The original storage must stay in place until *all*
# earlier reverse code has used it. At the end, keep the input gradients
# and make room for the primal's final length, with zero adjoints in the tail.
#
# A reverse pass starts with an empty list. Its wrapper holds the previous
# head on the call stack, so a nested derivative has an independent list.
# A dynamic call or a child task contributes to its caller's derivative
# instead. The caller collects those entries when it regains control.
const GROWTH_FRAME_KEY = gensym(:enzyme_growth_frame)
const FloatWorkspaceVector = Union{Vector{Float64}, Vector{Float32}, Vector{Float16}}
mutable struct PendingGrowth
    shadow::FloatWorkspaceVector
    n::Int
    next::Union{PendingGrowth, Nothing}
end

# Mark just the next adjoint as a callee. If it has no wrapper, the marker
# itself comes back. No list or frame is allocated until a vector needs it.
struct GrowthCallee end
const GrowthHead = Union{PendingGrowth, Nothing}
const GrowthState = Union{GrowthHead, GrowthCallee}

@inline function growth_state(task::Task = current_task())
    storage = task.storage
    storage === nothing && return nothing
    return get(storage::IdDict{Any, Any}, GROWTH_FRAME_KEY, nothing)::GrowthState
end

@inline function set_growth_state!(state::GrowthState)
    @inline setindex!(task_local_storage(), state, GROWTH_FRAME_KEY)
    return nothing
end

function begin_growth_frame!()
    previous = growth_state()
    previous === nothing || set_growth_state!(nothing)
    return previous
end

function pass_growth_frame!()
    previous = growth_state()
    set_growth_state!(GrowthCallee())
    return previous
end

function contains_growth(head::GrowthHead, shadow)
    while head !== nothing
        head.shadow === shadow && return true
        head = head.next
    end
    return false
end

@noinline function remember_grown_vector!(shadow::FloatWorkspaceVector, n::Int)
    state = growth_state()
    head = state isa PendingGrowth ? state : nothing
    if !contains_growth(head, shadow)
        set_growth_state!(PendingGrowth(shadow, n, head))
    end
    return nothing
end

# Merge only after the callee has finished. No two tasks write to one
# list, and a vector that grew in several tasks is still extended once.
function merge_growth(head::GrowthState, child::GrowthState)
    child isa PendingGrowth || return head
    head isa PendingGrowth || return child
    while child !== nothing
        tail = child.next
        if !contains_growth(head, child.shadow)
            child.next = head
            head = child
        end
        child = tail
    end
    return head
end

function reclaim_growth_frame!(previous)
    set_growth_state!(merge_growth(previous, growth_state()))
    return nothing
end

# The only reader is the worker itself or its creator after wait(task).
function take_task_growth!(task::Task)
    head = growth_state(task)
    if head !== nothing
        @inline setindex!(task.storage::IdDict{Any, Any}, nothing, GROWTH_FRAME_KEY)
    end
    return head isa PendingGrowth ? head : nothing
end

function collect_task_growth!(head::GrowthHead)
    head === nothing || set_growth_state!(merge_growth(growth_state(), head))
    return nothing
end

function extend_workspace!(shadow, n)
    len = length(shadow)
    if len < n
        @static if VERSION >= v"1.11-"
            # Julia can reserve more than n elements. Later growth treats
            # any spare capacity we leave behind as incoming seeds.
            before = shadow.ref
            resize!(shadow, n)
            after = shadow.ref
            start = Base.memoryrefoffset(after)
            last = before === after ? start + n - 1 : length(after.mem)
            for i in (start + len):last
                @inbounds after.mem[i] = zero(eltype(shadow))
            end
        else
            resize!(shadow, n)
            for i in (len + 1):n
                @inbounds shadow[i] = zero(eltype(shadow))
            end
        end
    end
    return nothing
end

function finish_growth_frame!(previous)
    previous isa GrowthCallee && return nothing
    e = growth_state()
    e === previous || set_growth_state!(previous)
    while e isa PendingGrowth
        extend_workspace!(e.shadow, e.n)
        e = e.next
    end
    return nothing
end

function require_growth_frame!(mod)
    if !haskey(LLVM.flags(mod), "enzyme_growth_frame")
        LLVM.flags(mod)["enzyme_growth_frame", LLVM.API.LLVMModuleFlagBehaviorWarning] = LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    return nothing
end

function track_workspace_length!(shadow, primal)
    shadow isa FloatWorkspaceVector || return nothing
    n = length(primal)
    length(shadow) < n && remember_grown_vector!(shadow, n)
    return nothing
end

# The call to this non-inlined method marks the place for the adjoint.
@noinline function growth_body!(task)
    current_task() === task || error("Unexpected task")
    return nothing
end

@noinline function guarded_growth!()
    previous = begin_growth_frame!()
    try
        growth_body!(current_task())
    catch
        set_growth_state!(previous)
        rethrow()
    end
    finish_growth_frame!(previous)
    return nothing
end

# Use Julia's own exception handling for the target version. Give the
# compiled try/catch the adjoint's signature and replace its one placeholder
# call with the adjoint. This keeps the exception path out of every gradient
# that cannot resize a shadow.
function protect_growth_frame!(mod, adjointf, mode, needed)
    needed || haskey(LLVM.flags(mod), "enzyme_growth_frame") || return adjointf
    template_name = nested_codegen!(mode, mod, guarded_growth!, Tuple{}).name
    ctx = enzyme_context()
    for other in ctx.modules_to_link
        link_split_existing!(mod, other)
    end
    empty!(ctx.modules_to_link)
    template = mod.functions[template_name]
    name = adjointf.name
    adjointf.name = name * ".growth_body"
    FT = adjointf.function_type
    wrapper = LLVM.Function(mod, name, FT)
    LLVM.clone_into!(wrapper, template; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    wrapper.linkage = adjointf.linkage
    wrapper.callconv = adjointf.callconv
    adjointf.linkage = LLVM.Linkage.Internal
    template.linkage = LLVM.Linkage.Internal
    for i in 1:length(adjointf.parameters)
        append!(wrapper.parameter_attributes[i], adjointf.parameter_attributes[i])
    end
    append!(wrapper.return_attributes, adjointf.return_attributes)
    for a in adjointf.function_attributes
        a isa LLVM.StringAttribute && push!(wrapper.function_attributes, a)
    end
    body = nothing
    exit = nothing
    for bb in wrapper.blocks
        if bb.terminator isa LLVM.RetInst
            @assert exit === nothing
            exit = bb.terminator
        end
        for inst in bb.instructions
            inst isa LLVM.CallInst || continue
            callee = inst.called_operand
            callee isa LLVM.Function && startswith(callee.name, "julia_growth_body__") || continue
            @assert body === nothing
            body = inst
        end
    end
    @assert body !== nothing && exit !== nothing
    LLVM.@dispose b = LLVM.IRBuilder() begin
        LLVM.position!(b, LLVM.before(body))
        result = LLVM.call!(b, FT, adjointf, collect(wrapper.parameters))
        result.callconv = adjointf.callconv
        result.debug_location = body.debug_location
        for i in 1:length(adjointf.parameters)
            append!(result.argument_attributes[i], adjointf.parameter_attributes[i])
        end
        append!(result.return_attributes, adjointf.return_attributes)
        eraseInst(body.parent, body)
        if FT.return_type != LLVM.VoidType()
            LLVM.position!(b, LLVM.before(exit))
            ret = LLVM.ret!(b, result)
            ret.debug_location = exit.debug_location
            eraseInst(exit.parent, exit)
        end
    end
    return wrapper
end
