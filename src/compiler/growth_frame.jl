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
# Keep the stride alongside an isbits record vector. Dispatch on the
# element type in finish_growth_frame! would also put a dynamic call
# in the generated code of derivatives that only grow float vectors.
struct RecordWorkspace
    shadow::Vector
    stride::Int
    # For records with references: the start of a `Memory` with the final elements of the shadow, with zeros for their numbers.
    final::Any
    @static if VERSION >= v"1.11-"
        function RecordWorkspace(shadow::Vector{T}) where {T}
            isbitstype(T) && return new(shadow, Base.elsize(shadow), nothing)
            final = Memory{T}(undef, length(shadow))
            isempty(final) || Base.unsafe_copyto!(final, 1, shadow.ref.mem, Base.memoryrefoffset(shadow.ref), length(final))
            clear_numbers!(final, 1, length(final))
            return new(shadow, Base.elsize(shadow), memoryref(final))
        end
    else
        # A slot can leave only Vector in the grow's signature. Read the
        # stride directly, just as relocate_grown_shadow! does.
        @inline function RecordWorkspace(shadow::Vector)
            shadow isa LegacyRecordVector || error("Expected inline numeric records")
            return new(shadow, Int(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD)), nothing)
        end
    end
end
const WorkspaceVector = Union{FloatWorkspaceVector, RecordWorkspace}
# Hold the tail of a circular list so both adding a vector and joining a
# worker take constant time. The newest entry follows the tail.
mutable struct PendingGrowth
    shadow::WorkspaceVector
    n::Int
    next::PendingGrowth
    function PendingGrowth(shadow, n)
        entry = new(shadow, n)
        entry.next = entry
        return entry
    end
end

struct GrowthCallee end
struct GrowthActive end
const GrowthHead = Union{PendingGrowth, Nothing}
mutable struct OutputSeeds
    data::IdDict{Vector, Vector}
    # Vectors of records without seeds (see `has_output_seeds`).
    zeros::Base.IdSet{Vector}
    lock::Threads.SpinLock
end
struct SeedCallee
    parent::Union{GrowthActive, OutputSeeds}
end
const GrowthState = Union{GrowthHead, GrowthCallee, GrowthActive, OutputSeeds, SeedCallee}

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
    set_growth_state!(GrowthActive())
    return previous
end

function pass_growth_frame!()
    previous = growth_state()
    set_growth_state!(GrowthCallee())
    return previous
end

# Only a call that continues this forward pass may use its output seeds.
# Independent split calls inside a rule can reuse the same shadow with a
# different seed. Never give them the caller's saved values.
@noinline function pass_output_seeds!()
    state = growth_state()
    state isa Union{GrowthActive, OutputSeeds} && set_growth_state!(SeedCallee(state))
    return nothing
end

@noinline function consume_output_seeds!()
    state = growth_state()
    state isa SeedCallee && set_growth_state!(state.parent)
    return nothing
end

# Worker tasks may add entries for different vectors at the same time.
# Only the augmented forward pass needs this table. The lists of
# workspaces for the reverse pass still belong to individual tasks.
@noinline function shared_output_seeds!()
    state = growth_state()
    state isa OutputSeeds && return state
    state isa GrowthActive || return nothing
    seeds = OutputSeeds(IdDict{Vector, Vector}(), Base.IdSet{Vector}(), Threads.SpinLock())
    set_growth_state!(seeds)
    return seeds
end

# The incoming seeds are indexed by final position. A temporary deletion
# can hide them. Remember the initial contents only for shadows that lose
# a nonzero seed. A fresh slot beyond the initial length always starts at
# zero, regardless of what was in the allocation before this derivative.
@noinline function hide_output_seeds!(shadow, primal, removed::Int)
    shadow === primal && return nothing
    @static if VERSION < v"1.11-"
        shadow isa FloatWorkspaceVector || return nothing
    end
    state = growth_state()
    state isa Union{GrowthActive, OutputSeeds} || return nothing
    for i in (length(shadow) - removed + 1):length(shadow)
        if !is_zero_seed(shadow, i)
            seeds = shared_output_seeds!()::OutputSeeds
            # Only the table is shared. Copy the vector outside the lock.
            found = Base.@lock seeds.lock get(seeds.data, shadow, nothing)
            if found === nothing
                snapshot = copy(shadow)
                Base.@lock seeds.lock begin
                    # IdDict does not specialize on its key and value.
                    # Keep their concrete types visible through the store.
                    @inline setindex!(seeds.data, snapshot, shadow)
                end
            end
            break
        end
    end
    @static if VERSION < v"1.11-"
        for i in (length(shadow) - removed + 1):length(shadow)
            shadow[i] = zero(eltype(shadow))
        end
    end
    return nothing
end

@noinline function restore_output_seeds!(shadow, primal, added::Int)
    shadow === primal && return nothing
    @static if VERSION < v"1.11-"
        shadow isa FloatWorkspaceVector || return nothing
    end
    state = growth_state()
    state isa OutputSeeds || return nothing
    saved = (Base.@lock state.lock get(state.data, shadow, nothing))::Union{Nothing, typeof(shadow)}
    saved === nothing && return nothing
    Base.@lock state.lock delete!(state.zeros, shadow)
    for i in (length(shadow) - added + 1):min(length(shadow), length(saved))
        put_seed!(shadow, saved, i)
    end
    return nothing
end

# Whether the caller has put seeds into the elements of `shadow`, a vector of records. The forward pass writes no other numbers
# there, so it looks through a long vector only once: a program can take one element after the other from a queue.
@static if VERSION >= v"1.11-"
    @noinline function has_output_seeds(shadow::Vector)
        length(shadow) > 32 || return !numbers_are_zero(shadow)
        seeds = shared_output_seeds!()
        seeds === nothing && return !numbers_are_zero(shadow)
        (Base.@lock seeds.lock shadow in seeds.zeros) && return false
        numbers_are_zero(shadow) || return true
        Base.@lock seeds.lock push!(seeds.zeros, shadow)
        return false
    end
end

@noinline function remember_grown_vector!(v::Union{Vector, RecordWorkspace}, n::Int)
    state = growth_state()
    if v isa Vector && !isbitstype(eltype(v))
        # Only the last operation of the forward pass finds the final elements in the shadow. A shorter one has been here before,
        # perhaps in the list of another call or task, or the vector has got longer since the forward pass.
        length(v) == n || return nothing
        state isa PendingGrowth && is_remembered(state, v) && return nothing
    end
    shadow = if VERSION >= v"1.11-" && !(v isa FloatWorkspaceVector)
        RecordWorkspace(v)
    else
        v
    end
    if state isa PendingGrowth
        # A loop usually grows one vector in one or two lanes. Older
        # duplicates are harmless since extending to n is idempotent.
        first = state.next
        (first.shadow === shadow || first.next.shadow === shadow) && return nothing
        entry = PendingGrowth(shadow, n)
        entry.next = first
        state.next = entry
    elseif state isa Union{GrowthActive, OutputSeeds}
        set_growth_state!(PendingGrowth(shadow, n))
    else
        error("Vector growth outside an active reverse pass")
    end
    return nothing
end

# Whether one of the newest entries is for `v`. The search does not take longer than the copy of the final elements that it avoids.
function is_remembered(state::PendingGrowth, v::Vector)
    entry = state.next
    for _ in 1:max(8, length(v))
        workspace = entry.shadow
        workspace isa RecordWorkspace && workspace.shadow === v && return true
        entry === state && return false
        entry = entry.next
    end
    return false
end

# The parent joins completed children. Only one task owns each list.
function merge_growth(head::GrowthState, child::GrowthState)
    child isa PendingGrowth || return head
    head isa Union{GrowthActive, OutputSeeds} && return child
    head isa PendingGrowth || error("Vector growth without a parent reverse pass")
    if child.next === child
        # A function that calls another one again and again for the same vector does not need the elements of each call.
        workspace = child.shadow
        workspace isa RecordWorkspace && refers_to_objects(workspace) && is_remembered(head, workspace.shadow) && return head
    end
    head.next, child.next = child.next, head.next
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

# Construct a fresh, empty adjoint without calling a record's outer
# constructor. Spare capacity is uninitialized, so there is no value to
# pass to make_zero here.
workspace_zero(::Type{T}) where {T <: Union{Base.IEEEFloat, Base.BitInteger, Bool}} = zero(T)
@generated function workspace_zero(::Type{T}) where {T}
    # Other plain data, such as a Char or a raw pointer
    isprimitivetype(T) && return sizeof(T) == 1 ? :(Core.Intrinsics.bitcast(T, 0x00)) : :(Core.Intrinsics.zext_int(T, 0x00))
    fields = Any[:(workspace_zero($(fieldtype(T, i)))) for i in 1:fieldcount(T)]
    return Expr(:new, T, fields...)
end

# The memory behind the shadow can belong to another shadow that the caller passed, as for w = vec(m); pop!(w). A
# growth at the end sets the new elements to zero, and Reverse has taken the derivative of each store from them. So if
# one is not zero now, it is the derivative of that other array, or was never set. The vector itself has new memory
# then, and its shadow gets some, too. The same holds if there is no room: do not let resize! move the elements to the
# front of the memory.
@static if VERSION >= v"1.11-"
    # The number of elements that fit into the memory of a record vector. Its element type is not known here.
    function record_capacity(shadow::Vector)
        ref = getfield(shadow, :ref)
        return getfield(getfield(ref, :mem), :length)::Int - Core.memoryrefoffset(ref)::Int + 1
    end

    function only_zero_bytes(p::Ptr{UInt8}, n::Int)
        for i in 1:n
            iszero(unsafe_load(p, i)) || return false
        end
        return true
    end
end

function extend_workspace!(entry::RecordWorkspace, n)
    shadow, stride, final = entry.shadow, entry.stride, entry.final
    len = @static VERSION >= v"1.11-" ? getfield(shadow, :size)[1] : length(shadow)
    len < n || return nothing
    if final !== nothing
        @static VERSION >= v"1.11-" && extend_with_references!(shadow, final, len, n)
        return nothing
    end
    # Only pointer-free records reach this path. All-zero bits
    # represent zero for every supported field, including padding.
    room = n
    @static if VERSION >= v"1.11-"
        capacity = record_capacity(shadow)
        if capacity >= n
            free = GC.@preserve shadow only_zero_bytes(ccall(:jl_array_ptr, Ptr{UInt8}, (Any,), shadow) + stride * len, stride * (n - len))
            # One more than fits takes new memory.
            free || (room = capacity + 1)
        end
    end
    ccall(:jl_array_grow_end, Cvoid, (Any, Csize_t), shadow, room - len)
    GC.@preserve shadow begin
        p = ccall(:jl_array_ptr, Ptr{UInt8}, (Any,), shadow)
        ccall(:memset, Ptr{Cvoid}, (Ptr{UInt8}, Cint, Csize_t), p + stride * len, 0, stride * (room - len))
    end
    room > n && ccall(:jl_array_del_end, Cvoid, (Any, Csize_t), shadow, room - n)
    return nothing
end

@static if VERSION >= v"1.11-"
    # Only the workspace has the `Memory` with the final elements, so the shadow takes it. Other arrays can use what is behind the
    # elements in the old one. There is no call here that depends on the element type.
    function extend_with_references!(@nospecialize(shadow::Vector), @nospecialize(final), len::Int, n::Int)
        GC.@preserve shadow final begin
            # A vector and a `MemoryRef` begin with the pointer to the first element and the `Memory`.
            from = ccall(:jl_value_ptr, Ptr{Ptr{Cvoid}}, (Any,), shadow)
            to = ccall(:jl_value_ptr, Ptr{Ptr{Cvoid}}, (Any,), final)
            ccall(
                :jl_genericmemory_copyto, Cvoid, (Any, Ptr{Cvoid}, Any, Ptr{Cvoid}, Csize_t),
                unsafe_load(Ptr{Any}(to), 2), unsafe_load(to), unsafe_load(Ptr{Any}(from), 2), unsafe_load(from), len,
            )
        end
        setfield!(shadow, :ref, final)
        setfield!(shadow, :size, (n,))
        return nothing
    end
end

function extend_workspace!(shadow::FloatWorkspaceVector, n)
    len = length(shadow)
    len < n || return nothing
    @static if VERSION >= v"1.11-"
        before = shadow.ref
        start = Base.memoryrefoffset(before)
        free = start + n - 1 <= length(before.mem)
        if free
            for i in (start + len):(start + n - 1)
                free &= iszero(@inbounds before.mem[i])
            end
        end
        if !free
            # Leave any spare capacity reserved here clear for later use.
            mem = typeof(before.mem)(undef, Base.overallocation(n))
            for i in 1:len
                @inbounds mem[i] = before.mem[start + i - 1]
            end
            for i in (len + 1):length(mem)
                @inbounds mem[i] = zero(eltype(mem))
            end
            setfield!(shadow, :ref, memoryref(mem))
        end
        setfield!(shadow, :size, (n,))
        if free
            # A derivative of this derivative has shadows of the new elements. They start at zero.
            for i in (len + 1):n
                @inbounds shadow[i] = zero(eltype(shadow))
            end
        end
    else
        resize!(shadow, n)
        for i in (len + 1):n
            @inbounds shadow[i] = zero(eltype(shadow))
        end
    end
    return nothing
end

function finish_growth_frame!(previous)
    previous isa GrowthCallee && return nothing
    e = growth_state()
    e === previous || set_growth_state!(previous)
    if e isa PendingGrowth
        tail = e
        has_references = false
        while true
            e = e.next
            has_references |= refers_to_objects(e.shadow)
            refers_to_objects(e.shadow) || extend_workspace!(e.shadow, e.n)
            e === tail && break
        end
        has_references && extend_oldest_first!(tail)
    end
    return nothing
end

refers_to_objects(::FloatWorkspaceVector) = false
refers_to_objects(workspace::RecordWorkspace) = workspace.final !== nothing

# A vector can have several entries, from calls that Julia resolves when the program runs. The oldest one has its final elements.
function extend_oldest_first!(oldest::PendingGrowth)
    entry = oldest_growth_first!(oldest)
    while true
        refers_to_objects(entry.shadow) && extend_workspace!(entry.shadow, entry.n)
        entry = entry.next
        entry === oldest && break
    end
    return nothing
end

# Turn the list around, which ends with the oldest entry. Returns that.
function oldest_growth_first!(oldest::PendingGrowth)
    last, entry = oldest, oldest.next
    while entry !== oldest
        next = entry.next
        entry.next = last
        last, entry = entry, next
    end
    oldest.next = last
    return oldest
end

function require_growth_frame!(mod; dynamic = false)
    mark_tracked_tape_pool!(mod, "enzyme_growth_frame")
    dynamic || mark_tracked_tape_pool!(mod, "enzyme_growth_registration")
    return nothing
end

# A dynamic call can require a frame even for the expression that computes
# a ccall library. Rebuilding that derivative would allocate a second cache
# for the very same call site. If only dynamic calls requested the frame,
# the body has no registrations to remove. Import it from the original
# bitcode, provided argument lowering kept the wrapper's ABI intact.
function record_growth_body!(mod::LLVM.Module, wrapper::LLVM.Function)
    flags = LLVM.flags(mod)
    haskey(flags, "enzyme_ccall_cache") || return
    haskey(flags, "enzyme_growth_frame") || return
    haskey(flags, "enzyme_growth_registration") && return
    name = wrapper.name * ".growth_body"
    haskey(mod.functions, name) || return
    body = mod.functions[name]
    body.function_type == wrapper.function_type && body.callconv == wrapper.callconv || return
    haskey(body.function_attributes, :noinline) && return
    for call in body.users
        call isa LLVM.CallInst && call.parent.parent == wrapper && call.called_operand == body || continue
        collect(call.arguments) == collect(wrapper.parameters) || return
        # Set this only after serialization. The name belongs to this
        # thunk and must not propagate into modules that import it.
        flags["enzyme_growth_import_body", LLVM.API.LLVMModuleFlagBehaviorWarning] = LLVM.MDString(name)
        return
    end
    return
end

function cached_adjoint_name(mod::LLVM.Module, name::String)
    flags = LLVM.flags(mod)
    haskey(flags, "enzyme_growth_import_body") || return name
    return convert(String, flags["enzyme_growth_import_body"])
end

function needs_growth_recompile(mod::LLVM.Module)
    flags = LLVM.flags(mod)
    haskey(flags, "enzyme_growth_import_body") && return false
    return haskey(flags, "enzyme_growth_frame") || haskey(flags, "enzyme_growth_wrapper")
end

# When an outer derivative imports the adjoint, keep the storage moves and
# the tape unchanged. Drop only the call that registers the restored vector
# for extension at the boundary of a standalone Reverse call. The Julia
# helper is @noinline, so the call is still present before LLVM optimization.
function omit_growth_registration!(f::LLVM.Function)
    for call in collect(f.users)
        call isa LLVM.CallInst && call.called_operand == f && isempty(call.uses) ||
            error("Cannot omit vector growth registration from an imported derivative")
        LLVM.erase!(call)
    end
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

# The two halves of a refill can be in separate augmented callees.
@noinline function guarded_augmentation!()
    previous = growth_state()
    own = !(previous isa SeedCallee)
    set_growth_state!(own ? GrowthActive() : previous.parent)
    try
        growth_body!(current_task())
    catch
        own && set_growth_state!(previous)
        rethrow()
    end
    own && set_growth_state!(previous)
    return nothing
end

@noinline function unguarded_augmentation!()
    consume_output_seeds!()
    growth_body!(current_task())
    return nothing
end

# Dynamic calls and workers enter through a split adjoint. Even if that
# adjoint cannot grow a vector, consume its marker before running user code.
# Otherwise an independent autodiff inside a custom rule could inherit it.
@noinline function consume_growth_callee!()
    growth_state() isa GrowthCallee && set_growth_state!(nothing)
    return nothing
end

@noinline function unguarded_growth!()
    consume_growth_callee!()
    growth_body!(current_task())
    return nothing
end

# A split adjoint that cannot call out never passes its marker to user
# code. Leave such derivatives alone, including small arithmetic kernels.
function can_call_out(adjointf)
    work = LLVM.Function[adjointf]
    seen = Set{LLVM.Function}()
    while !isempty(work)
        f = pop!(work)
        f in seen && continue
        push!(seen, f)
        for bb in f.blocks, inst in bb.instructions
            inst isa Union{LLVM.InvokeInst, LLVM.CallBrInst} && return true
            inst isa LLVM.CallInst || continue
            callee = inst.called_operand
            callee isa LLVM.Function || return true
            LLVM.isintrinsic(callee) && continue
            callee.name in ("julia.get_pgcstack", "julia.gc_loaded", "julia.pointer_from_objref") && continue
            LLVM.isdeclaration(callee) && return true
            push!(work, callee)
        end
    end
    return false
end

# Use Julia's own exception handling for the target version. Give the
# compiled try/catch the adjoint's signature and replace its one placeholder
# call with the adjoint. This keeps the exception path out of every gradient
# that cannot resize a shadow.
function protect_growth_frame!(mod, adjointf, mode, needed, accepts_marker, augmentation = false)
    # A later caller can reuse a derivative compiled in this module.
    # Record the requirement even when the storage rule was found before
    # differentiating, so the caller can establish the same guard.
    needed && require_growth_frame!(mod)
    guarded = haskey(LLVM.flags(mod), "enzyme_growth_frame")
    split = mode == API.DEM_ReverseModePrimal || mode == API.DEM_ReverseModeGradient
    # Only the FFIABI thunks in the dynamic call and task rules are entered
    # with pass_growth_frame!(). An inline pmap body has no marker to consume.
    # Pulling the task storage lookup into it can leave JIT-only globals in
    # the package image Julia writes for its caller.
    guarded || (accepts_marker && split && can_call_out(adjointf)) || return adjointf
    mark_tracked_tape_pool!(mod, "enzyme_growth_wrapper")
    template_fn = if augmentation
        guarded ? guarded_augmentation! : unguarded_augmentation!
    else
        guarded ? guarded_growth! : unguarded_growth!
    end
    template_name = nested_codegen!(mode, mod, template_fn, Tuple{}).name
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
    # The task rule links an augmented loop body with alwaysinline. Only
    # its template needs the noinline marker.
    augmentation && delete!(wrapper.function_attributes, :noinline)
    # The clone has the adjoint's arguments. Leaving the zero-argument
    # template's Julia identity here makes set_module_types! classify
    # those arguments against the wrong method signature.
    for key in (
            "enzymejl_mi", "enzymejl_rt", "enzymejl_sigt",
            "enzyme_parmremove", "enzyme_retremove", LOWERED_CONVENTION_ATTR_KIND,
        )
        delete!(wrapper.function_attributes, key)
    end
    wrapper.linkage = adjointf.linkage
    wrapper.callconv = adjointf.callconv
    adjointf.linkage = LLVM.Linkage.Internal
    # Julia returns a record containing references through an sret buffer
    # and a separate array of GC roots. The calling convention pass must
    # see the stores to both in the wrapper. It cannot follow these two
    # pointers through the call to the body.
    if length(adjointf.parameters) >= 2 && needs_return_roots(adjointf, 2)
        delete!(adjointf.function_attributes, :noinline)
        push!(adjointf.function_attributes, LLVM.EnumAttribute(:alwaysinline))
    end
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
        # This call is generated. Give LLVM a location for inlining, but
        # keep the template's line out of the caller's derivative report.
        sp = wrapper.subprogram
        result.debug_location = sp === nothing ? nothing : DILocation(0, 0, sp)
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
