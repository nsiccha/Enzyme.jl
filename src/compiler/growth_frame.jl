# A derivative that undoes a growth can leave the gradient buffer too short
# for a second call. The original storage must stay in place until *all*
# earlier reverse code has used it. At the end, keep the input gradients
# and make room for the primal's final length, with zero adjoints in the tail.
#
# The list starts only in the adjoint, never in the split forward pass.
# Nested derivatives on a task get a stack of lists. Each child task runs
# its own adjoint and finishes its buffers before returning to its parent.
const GROWTH_FRAME_KEY = gensym(:enzyme_growth_frame)
const FloatWorkspaceVector = Union{Vector{Float64}, Vector{Float32}, Vector{Float16}}
mutable struct PendingGrowth
    shadow::FloatWorkspaceVector
    n::Int
    next::Union{PendingGrowth, Nothing}
end
mutable struct GrowthFrame
    previous::Union{GrowthFrame, Nothing}
    first::Union{PendingGrowth, Nothing}
    callee::Bool
    calling::Bool
end

function begin_growth_frame!()
    tls = task_local_storage()
    outer = get(tls, GROWTH_FRAME_KEY, nothing)::Union{Nothing, GrowthFrame}
    callee = outer !== nothing && outer.calling
    callee && (outer.calling = false)
    frame = GrowthFrame(outer, callee ? outer.first : nothing, callee, false)
    @inline setindex!(tls, frame, GROWTH_FRAME_KEY)
    return nothing
end

# The reverse of a call through dynamic dispatch (including a splat) is
# compiled separately. Its caller can still need the old storage after it
# returns. Pass the caller's list to that one adjoint. A nested autodiff
# inside the callee gets a list of its own.
function pass_growth_frame!()
    frame = get(task_local_storage(), GROWTH_FRAME_KEY, nothing)::Union{Nothing, GrowthFrame}
    frame === nothing || (frame.calling = true)
    return frame
end

function reclaim_growth_frame!(frame)
    # A callee without any storage changes has no wrapper to take the list.
    frame === nothing || (frame.calling = false)
    return nothing
end

@noinline function remember_grown_vector!(shadow::FloatWorkspaceVector, n::Int)
    frame = get(task_local_storage(), GROWTH_FRAME_KEY, nothing)::Union{Nothing, GrowthFrame}
    frame === nothing && error("Missing outer reverse frame for vector growth")
    e = frame.first
    while e !== nothing
        e.shadow === shadow && return nothing
        e = e.next
    end
    frame.first = PendingGrowth(shadow, n, frame.first)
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

function pop_growth_frame!()
    tls = task_local_storage()
    frame = tls[GROWTH_FRAME_KEY]::GrowthFrame
    @inline setindex!(tls, frame.previous, GROWTH_FRAME_KEY)
    return frame
end

function finish_growth_frame!()
    frame = pop_growth_frame!()
    if frame.callee
        frame.previous.first = frame.first
        return nothing
    end
    e = frame.first
    while e !== nothing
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
    begin_growth_frame!()
    try
        growth_body!(current_task())
    catch
        pop_growth_frame!()
        rethrow()
    end
    finish_growth_frame!()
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
