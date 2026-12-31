# Zero shadows of constant arrays that nothing reads (repair `unread_zero_shadows`).
#
# Where a phi or select picks a constant array on one side and an array with a derivative on the
# other, as the first and the later states of a loop, the mixed-activity handler in
# `src/errors.jl` gives the constant array a zero-filled copy as its shadow. If the function only
# reads numbers through what was picked, Reverse only adds to that copy, and what it adds is
# discarded: no derivative and no other shadow gets a number from it. What the copy holds then does
# not matter, nor does it matter who else adds to it, so any array of its type and size serves.
# `unread_shadow` keeps such arrays between calls, and a warm gradient allocates none.
#
# `only_adds_to_shadow` proves this for one phi, select or store into a stack slot. It follows the
# pointer through casts, loads, stack slots, tuples and functions with a body, and gives up at
# anything else: a write through the pointer, a custom rule, which gets the shadow itself, a
# function that is known only at run time, memory that outlives the function, a returned value.
#
# Only a combined Reverse derivative on the host that no outer derivative differentiates again does
# this (`unread_shadows_allowed`). Forward reads the shadow of whatever the function reads, so its
# copies have to be zero.

# The arrays kept for one thread, the last ones it asked for. A large one is kept by a `WeakRef`, so
# that the GC can free it. A thread changes only its own entry of `UNREAD_SHADOWS`; if a task moves to
# another thread meanwhile, two threads may use one array or replace the same entry, which is harmless.
mutable struct UnreadShadows
    const arrays::Vector{Any}
    next::Int
end

const UNREAD_SHADOW_ARRAYS = 16
const UNREAD_SHADOW_KEPT_BYTES = 1 << 16

UnreadShadows() = UnreadShadows(fill!(Vector{Any}(undef, UNREAD_SHADOW_ARRAYS), nothing), 0)

const UNREAD_SHADOWS = UnreadShadows[]

# Called when Enzyme loads (`JIT.__init__`): the number of threads is that of this process.
function reset_unread_shadows!()
    empty!(UNREAD_SHADOWS)
    for _ in 1:Threads.maxthreadid()
        push!(UNREAD_SHADOWS, UnreadShadows())
    end
    return nothing
end

"""
    unread_shadow(prim::Array)

An array of the type and size of `prim` with any contents, for a derivative that adds to it and
never uses what it holds. Allocates only if this thread has none.
"""
function unread_shadow(prim::Array{T, N}) where {T <: RetainedSinkElement, N}
    thread = Threads.threadid()
    # A thread that Julia adopted later has no entry.
    thread <= length(UNREAD_SHADOWS) || return make_zero(prim)
    kept = @inbounds UNREAD_SHADOWS[thread]
    for i in 1:UNREAD_SHADOW_ARRAYS
        entry = @inbounds kept.arrays[i]
        found = entry isa WeakRef ? entry.value : entry
        found isa Array{T, N} && size(found) == size(prim) && return found
    end
    return keep_unread_shadow!(kept, make_zero(prim))
end

@noinline function keep_unread_shadow!(kept::UnreadShadows, shadow::Array{T, N})::Array{T, N} where {T, N}
    at = mod(kept.next, UNREAD_SHADOW_ARRAYS) + 1
    kept.next = at
    @inbounds kept.arrays[at] = sizeof(shadow) <= UNREAD_SHADOW_KEPT_BYTES ? shadow : WeakRef(shadow)
    return shadow
end

# Set where such arrays may be used, and where they were (`uses_tape_arena`).
const UNREAD_SHADOWS_ALLOWED = "enzyme_unread_shadows"
const UNREAD_SHADOWS_USED = "enzyme_unread_shadows_used"

unread_shadows_allowed(mod::LLVM.Module)::Bool =
    haskey(LLVM.flags(mod), UNREAD_SHADOWS_ALLOWED) && !haskey(LLVM.flags(mod), "enzyme_no_tape_arena")

# In place of a byte offset: the value is a pointer into the array, not something that holds one.
const INTO_ARRAY = typemin(Int)

# A walk that visits more places than this gives up. A pointer that a loop moves on would never end.
const UNREAD_SHADOW_MAX_PLACES = 4096

# What `only_adds_to_shadow` has met: values that point into the array (`INTO_ARRAY`), and pointers to
# memory, tuples and objects passed by value that hold such a pointer, with the byte where it lies.
struct UnreadShadowWalk
    fn::LLVM.Function
    dl::LLVM.DataLayout
    enzyme_ctx::EnzymeContext
    seen::Set{Tuple{LLVM.Value, Int}}
    todo::Vector{Tuple{LLVM.Value, Int}}
    dead::Dict{LLVM.Function, Set{LLVM.BasicBlock}}
end

function visit!(walk::UnreadShadowWalk, @nospecialize(val::LLVM.Value), at::Int)::Bool
    (val, at) in walk.seen && return true
    length(walk.seen) < UNREAD_SHADOW_MAX_PLACES || return false
    push!(walk.seen, (val, at))
    push!(walk.todo, (val, at))
    return true
end

function in_dead_block(walk::UnreadShadowWalk, inst::LLVM.Instruction)::Bool
    fn = inst.parent.parent
    dead = get(walk.dead, fn, nothing)
    if dead === nothing
        dead = guaranteed_unreachable(fn)
        walk.dead[fn] = dead
    end
    return inst.parent in dead
end

"""
    only_adds_to_shadow(site::LLVM.Instruction, enzyme_ctx)::Bool

Whether Reverse only ever adds to the shadow of an array of numbers that reaches the function at
`site`, a phi, a select or a store of the array into a stack slot.
"""
function only_adds_to_shadow(site::LLVM.Instruction, enzyme_ctx::EnzymeContext)::Bool
    fn = site.parent.parent
    mod = fn.parent
    # What was written before a caught error can be read afterwards, and the search for a derivative
    # that a `try` lost reads shadows.
    goes_on_after_error(mod) && return false
    walk = UnreadShadowWalk(
        fn, mod.datalayout, enzyme_ctx, Set{Tuple{LLVM.Value, Int}}(), Tuple{LLVM.Value, Int}[],
        Dict{LLVM.Function, Set{LLVM.BasicBlock}}(),
    )
    if isa(site, LLVM.StoreInst)
        slot, at = constant_field_pointer(site.operands[2])
        (isa(slot, LLVM.AllocaInst) && visit!(walk, slot, at)) || return false
    elseif isa(site, LLVM.PHIInst) || isa(site, LLVM.SelectInst)
        isa(site.value_type, LLVM.PointerType) && visit!(walk, site, INTO_ARRAY) || return false
    else
        return false
    end
    while !isempty(walk.todo)
        val, at = pop!(walk.todo)
        for u in val.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            in_dead_block(walk, user) && continue
            (at == INTO_ARRAY ? array_use!(walk, user, val) : holder_use!(walk, user, val, at)) || return false
        end
    end
    return true
end

passes_pointer_on(@nospecialize(user::LLVM.Instruction))::Bool =
    isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.FreezeInst) ||
    isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)

# `user` uses `ptr`, a pointer into the array or a tuple of such pointers.
function array_use!(walk::UnreadShadowWalk, user::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Bool
    if passes_pointer_on(user)
        return visit!(walk, user, INTO_ARRAY)
    elseif isa(user, LLVM.GetElementPtrInst)
        return user.operands[1] == ptr && visit!(walk, user, INTO_ARRAY)
    elseif isa(user, LLVM.LoadInst)
        Bool(LLVM.API.LLVMGetVolatile(user)) && return false
        holds_pointer(user.value_type) && return visit!(walk, user, INTO_ARRAY)
        # The first word of an array is an address, which can be loaded as an integer.
        word = isa(user.value_type, LLVM.IntegerType) && last(constant_field_pointer(ptr)) == 0
        return !word || never_pointer_again(user, Set{LLVM.Value}())
    elseif isa(user, LLVM.ExtractValueInst)
        return !holds_pointer(user.value_type) || visit!(walk, user, INTO_ARRAY)
    elseif isa(user, LLVM.InsertValueInst)
        user.operands[1] == ptr && return visit!(walk, user, INTO_ARRAY)
        return hold_all!(walk, user, inserted_offset(user), ptr.value_type)
    elseif isa(user, LLVM.StoreInst)
        user.operands[2] == ptr && return false
        slot, at = constant_field_pointer(user.operands[2])
        return hold_all!(walk, slot, at, ptr.value_type)
    elseif isa(user, LLVM.ICmpInst)
        return true
    elseif isa(user, LLVM.PtrToIntInst)
        return never_pointer_again(user, Set{LLVM.Value}())
    elseif isa(user, LLVM.RetInst)
        return return_to_callers!(walk, user, INTO_ARRAY)
    elseif isa(user, LLVM.CallInst)
        return array_call!(walk, user, ptr)
    end
    return false
end

# `holder`, seen from its byte `at`, gets a value of type `ty` whose pointers all lead into the array.
function hold_all!(walk::UnreadShadowWalk, @nospecialize(holder::LLVM.Value), at::Int, @nospecialize(ty::LLVM.LLVMType))::Bool
    if isa(ty, LLVM.PointerType)
        return hold_pointer_at!(walk, holder, at)
    elseif isa(ty, LLVM.StructType)
        for (i, el) in enumerate(LLVM.elements(ty))
            holds_pointer(el) || continue
            hold_all!(walk, holder, at + Int(LLVM.API.LLVMOffsetOfElement(walk.dl, ty, i - 1)), el) || return false
        end
        return true
    elseif isa(ty, LLVM.ArrayType)
        el = read_plan_array_eltype(ty)
        for i in 1:length(ty)
            hold_all!(walk, holder, at + (i - 1) * Int(LLVM.abi_size(walk.dl, el)), el) || return false
        end
        return true
    end
    return false
end

# The byte `at` of `holder` gets a pointer into the array: a tuple passed by value, a stack slot, or
# memory that a caller made for the function to write its result into.
function hold_pointer_at!(walk::UnreadShadowWalk, @nospecialize(holder::LLVM.Value), at::Int)::Bool
    if isa(holder, LLVM.InsertValueInst) || isa(holder, LLVM.AllocaInst)
        return visit!(walk, holder, at)
    elseif isa(holder, LLVM.Argument)
        (holder, at) in walk.seen && return true
        fn = parent_scope(holder)::LLVM.Function
        calls = known_calls(walk, fn)
        calls === nothing && return false
        visit!(walk, holder, at) || return false
        position = findfirst(==(holder), collect(fn.parameters))::Int
        for call in calls
            slot, off = constant_field_pointer(call.arguments[position])
            hold_pointer_at!(walk, slot, off + at) || return false
        end
        return true
    end
    return false
end

# The calls of `fn`, or `nothing` for the function that is differentiated and one that has others.
function known_calls(walk::UnreadShadowWalk, fn::LLVM.Function)::Union{Nothing, Vector{LLVM.CallInst}}
    fn == walk.fn && return nothing
    calls = LLVM.CallInst[]
    for u in fn.uses
        call = u.user
        (isa(call, LLVM.CallInst) && call.called_operand == fn && !(fn in call.arguments)) || return nothing
        push!(calls, call)
    end
    return calls
end

function return_to_callers!(walk::UnreadShadowWalk, ret::LLVM.RetInst, at::Int)::Bool
    calls = known_calls(walk, ret.parent.parent)
    calls === nothing && return false
    for call in calls
        visit!(walk, call, at) || return false
    end
    return true
end

# Runtime functions that copy an array of numbers. Reverse clears the shadow of the copy.
const NUMBER_ARRAY_COPIES = ("jl_array_copy", "jl_genericmemory_copy_slice")

# `call` gets `ptr`, a pointer into the array.
function array_call!(walk::UnreadShadowWalk, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    call.called_operand == ptr && return false
    nm = called_function_name(call)
    is_storage_neutral_call(nm) && return true
    pointer_into(call) === nothing || return visit!(walk, call, INTO_ARRAY)
    args = call.arguments
    # The call only keeps the array alive.
    ptr in args || return true
    if is_block_copy(call)
        return args[1] != ptr && is_pointerfree_copy(call, walk.enzyme_ctx)
    end
    public_runtime_name(nm) in NUMBER_ARRAY_COPIES && return true
    (inactive_call_arguments(call, ptr, true) || blas_read_arguments(call, ptr)) && return true
    return follow_into_body!(walk, call, ptr, INTO_ARRAY)
end

function follow_into_body!(walk::UnreadShadowWalk, call::LLVM.CallInst, @nospecialize(val::LLVM.Value), at::Int)::Bool
    called = call.called_operand
    # A custom rule gets the shadow itself.
    differentiates_body(called) || return false
    params = called.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == val || continue
        (i <= length(params) && visit!(walk, params[i], at)) || return false
    end
    return true
end

# `user` uses `holder`, whose byte `at` has a pointer into the array: a tuple or an object passed by
# value, or the address of memory.
function holder_use!(walk::UnreadShadowWalk, user::LLVM.Instruction, @nospecialize(holder::LLVM.Value), at::Int)::Bool
    if passes_pointer_on(user)
        return visit!(walk, user, at)
    elseif isa(user, LLVM.GetElementPtrInst)
        off = user.operands[1] == holder ? constant_gep_offset(user) : nothing
        return off !== nothing && visit!(walk, user, at - off)
    elseif isa(user, LLVM.LoadInst)
        return take_out!(walk, user, at)
    elseif isa(user, LLVM.ExtractValueInst)
        off, _ = read_plan_aggregate_offset(walk.dl, holder.value_type, read_plan_extract_indices(user))
        return take_out!(walk, user, at - off)
    elseif isa(user, LLVM.InsertValueInst)
        return visit!(walk, user, user.operands[1] == holder ? at : inserted_offset(user) + at)
    elseif isa(user, LLVM.StoreInst)
        user.operands[1] == holder || return true
        # The address of the memory goes elsewhere.
        isa(holder.value_type, LLVM.PointerType) && return false
        slot, off = constant_field_pointer(user.operands[2])
        return hold_pointer_at!(walk, slot, off + at)
    elseif isa(user, LLVM.ICmpInst)
        return true
    elseif isa(user, LLVM.PtrToIntInst)
        return never_pointer_again(user, Set{LLVM.Value}())
    elseif isa(user, LLVM.RetInst)
        return return_to_callers!(walk, user, at)
    elseif isa(user, LLVM.CallInst)
        return holder_call!(walk, user, holder, at)
    end
    return false
end

# `part` is loaded or extracted from what holds a pointer into the array at the byte `at` of `part`,
# which may lie outside.
function take_out!(walk::UnreadShadowWalk, part::LLVM.Instruction, at::Int)::Bool
    ty = part.value_type
    size = Int(LLVM.storage_size(walk.dl, ty))
    (at >= size || at + sizeof(Int) <= 0) && return true
    if isa(ty, LLVM.PointerType)
        return at == 0 && visit!(walk, part, INTO_ARRAY)
    elseif read_plan_is_aggregate(ty)
        return at >= 0 && visit!(walk, part, at)
    end
    return false
end

function holder_call!(walk::UnreadShadowWalk, call::LLVM.CallInst, @nospecialize(holder::LLVM.Value), at::Int)::Bool
    call.called_operand == holder && return false
    nm = called_function_name(call)
    (is_storage_neutral_call(nm) || haskey(call.metadata, "enzyme_zerostack")) && return true
    args = call.arguments
    holder in args || return true
    startswith(nm, "llvm.memset.") && return true
    if is_block_copy(call)
        args[2] == holder || return true
        len = args[3]
        isa(len, LLVM.ConstantInt) || return false
        (at >= convert(Int, len) || at + sizeof(Int) <= 0) && return true
        slot, off = constant_field_pointer(args[1])
        return hold_pointer_at!(walk, slot, off + at)
    end
    return follow_into_body!(walk, call, holder, at)
end

"""
    emit_unread_shadow!(B, gutils, site, cur, TT, width, created, taken, enzyme_ctx)

The shadow of the constant array `cur`, of type `TT`, at the mixed activity site `site`, if the
derivative only adds to it: an array that `unread_shadow` keeps. `nothing` where the shadow has to be
zero.
"""
function emit_unread_shadow!(
        B::LLVM.IRBuilder,
        gutils::GradientUtils,
        @nospecialize(site::LLVM.Value),
        @nospecialize(cur::LLVM.Value),
        @nospecialize(TT),
        width::Integer,
        created::Vector{LLVM.Instruction},
        @nospecialize(taken::Union{Nothing, LLVM.Value}),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Union{Nothing, LLVM.Value}
    get_mode(gutils) == API.DEM_ReverseModeCombined || return nothing
    get_runtime_activity(gutils) && return nothing
    enzyme_ctx === nothing && return nothing
    isa(TT, DataType) && isconcretetype(TT) && TT <: Array{<:RetainedSinkElement} || return nothing
    mod = B.insert_block.parent.parent
    unread_shadows_allowed(mod) || return nothing
    isa(site, LLVM.Instruction) && only_adds_to_shadow(site, enzyme_ctx) || return nothing
    shadow = emit_zero_shadows!(
        B, get_mode(gutils), TT, new_from_original(gutils, cur), nothing, cur.value_type, width, created, taken,
        unread_shadow,
    )
    shadow === nothing || mark_tracked_tape_pool!(mod, UNREAD_SHADOWS_USED)
    return shadow
end
