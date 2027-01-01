# The Julia type of a pointer reloaded from a stack slot.
#
# A `Const` argument passed by value and stored into a stack slot, such as the
# tuple a vararg method builds of its arguments, is read back from the slot by
# the callee inlined into the calling-convention wrapper. The callee's safepoint
# and its fences sit between the stores and the loads, so GVN leaves the loads in
# place, and `abs_typeof` cannot type a value loaded from a slot that carries no
# Julia type. The mixed-activity handler then cannot see that such a value, for
# instance a `Vector{Int}` of row indices, holds no derivative. It raises
# `EnzymeRuntimeActivityError` where the value meets active data: stored into the
# by-reference copy of a `view` of an active array, or merged with Base's
# `unalias` copy of it.
#
# When every write into a pointer field of a slot stores values that `abs_typeof`
# gives one Julia type, or clears it (a zero `memset`, or a stored null pointer),
# and no code this pass does not see can write into the slot, each load of the
# field returns a value of that type or null. The loads are tagged
# with it (`SLOT_FIELD_TYPE`, read by `abs_typeof`). A call may read the slot
# through argument positions that are `readonly` and `nocapture`; any other use
# of the slot leaves its loads untyped.

# Record the loads and writes of the slot memory that `ptr` points `offset` bytes
# into. `writes` holds (offset, length, stored value), with `nothing` for a write
# of unknown values and `false` for a zero `memset` or a stored zero constant.
# Returns false if code this walk does not see could write into the slot.
#
# A pointer into the slot at an offset known only at run time makes the walk fail,
# unless `dynamic_loads` is a vector and loads are the only accesses through that
# pointer: they are then collected there, since they read some field of the slot.
#
# With `writers`, the instruction behind each entry of `writes` is recorded there.
#
# Uses in the blocks `dead` are skipped. From such a block every path ends in
# `unreachable`, so nothing it writes reaches a load in any other block: under
# `--check-bounds=yes`, the error a bounds check raises receives the slot.
function slot_field_accesses!(
        loads::Vector{Tuple{LLVM.LoadInst, Int}},
        writes::Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}},
        @nospecialize(ptr::LLVM.Value), offset::Int, dl::LLVM.DataLayout;
        dynamic_loads::Union{Nothing, Vector{LLVM.LoadInst}} = nothing,
        dead::Union{Nothing, Set{LLVM.BasicBlock}} = nothing,
        writers::Union{Nothing, Vector{LLVM.Instruction}} = nothing,
    )::Bool
    for u in ptr.uses
        user = u.user
        if dead !== nothing && isa(user, LLVM.Instruction) && user.parent in dead
            continue
        end
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            slot_field_accesses!(loads, writes, user, offset, dl; dynamic_loads, dead, writers) || return false
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            if off === nothing
                dynamic_loads === nothing && return false
                dynamic_slot_loads!(dynamic_loads, user, dead) || return false
                continue
            end
            slot_field_accesses!(loads, writes, user, offset + off, dl; dynamic_loads, dead, writers) || return false
        elseif isa(user, LLVM.LoadInst)
            push!(loads, (user, offset))
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr && user.operands[1] != ptr
            val = user.operands[1]
            len = Int(LLVM.storage_size(dl, val.value_type))
            # A stored null pointer (or any all-zero constant) clears the field,
            # as a zero `memset` does.
            push!(writes, (offset, len, isa(val, LLVM.Constant) && LLVM.isnull(val) ? false : val))
            writers === nothing || push!(writers, user)
        elseif isa(user, LLVM.CallInst)
            count = length(writes)
            slot_field_call!(writes, user, ptr, offset) || return false
            writers === nothing || length(writes) == count || push!(writers, user)
        else
            return false
        end
    end
    return true
end

# The loads through `ptr`, a pointer into a slot at an offset known only at run time,
# such as the field `getfield(nt, s)` reads with a `Symbol` `s` that is not a constant.
# False if anything else uses it: a write through it could change any field. Uses in
# the blocks `dead` are skipped (`slot_field_accesses!`).
function dynamic_slot_loads!(
        loads::Vector{LLVM.LoadInst}, @nospecialize(ptr::LLVM.Value),
        dead::Union{Nothing, Set{LLVM.BasicBlock}} = nothing,
    )::Bool
    for u in ptr.uses
        user = u.user
        if dead !== nothing && isa(user, LLVM.Instruction) && user.parent in dead
            continue
        end
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                (isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr)
            dynamic_slot_loads!(loads, user, dead) || return false
        elseif isa(user, LLVM.LoadInst)
            push!(loads, user)
        else
            return false
        end
    end
    return true
end

function slot_field_call!(
        writes::Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}},
        call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), offset::Int,
    )::Bool
    callee = call.called_operand
    callee == ptr && return false
    args = call.arguments
    if isa(callee, LLVM.Function)
        intr = LLVM.API.LLVMGetIntrinsicID(callee)
        if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
                intr == LLVM.Intrinsic("llvm.lifetime.end").id
            return true
        end
        # What libEnzyme makes of a slot before differentiating, where
        # `constant_slot_load` reads it: renamed lifetime markers (`names_slot_mark`) and, for a slot it moves
        # to the heap (`enzyme_fromstack`), a write barrier per pointer stored into it,
        # which writes nothing into it, and a call that zeroes it.
        nm = callee.name
        names_slot_mark(nm) && return true
        (nm == "julia.write_barrier" && args[1] == ptr) && return true
        if haskey(call.metadata, "enzyme_zerostack")
            (args[1] == ptr && isa(args[3], LLVM.ConstantInt)) || return false
            push!(writes, (offset, convert(Int, args[3]), false))
            return true
        end
        if intr == LLVM.Intrinsic("llvm.memset").id
            (args[1] == ptr && args[2] != ptr && isa(args[3], LLVM.ConstantInt)) || return false
            zero = isa(args[2], LLVM.ConstantInt) && convert(Int, args[2]) == 0
            push!(writes, (offset, convert(Int, args[3]), zero ? false : nothing))
            return true
        end
        if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
            # Copying out of the slot only reads it.
            if args[1] == ptr
                isa(args[3], LLVM.ConstantInt) || return false
                push!(writes, (offset, convert(Int, args[3]), nothing))
            end
            return true
        end
    end
    positions = Int[i for (i, a) in enumerate(args) if a == ptr]
    isempty(positions) && return false
    decay_args_readonly(call, callee, positions) || return false
    for i in positions
        any(is_nocapture_attr, call_argument_attributes(call, i)) || return false
    end
    return true
end

# The Julia type and representation of the values a pointer field `off` bytes
# into a slot holds, or `nothing`. `seen` holds the slots being typed
# (`slot_reload_type`).
function slot_field_type(
        writes::Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}}, off::Int,
        enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Instruction} = Set{LLVM.Instruction}(),
    )
    found = nothing
    for (woff, len, val) in writes
        (woff < off + sizeof(Int) && off < woff + len) || continue
        if val === false
            # A null pointer, from a zero `memset` or a zero store that covers
            # the field.
            (woff <= off && off + sizeof(Int) <= woff + len) || return nothing
            continue
        end
        (val isa LLVM.Value && woff == off && len == sizeof(Int)) || return nothing
        legal, T, byref = abs_typeof(val, enzyme_ctx, false, seen)
        legal || return nothing
        (found === nothing || found == (T, byref)) || return nothing
        found = (T, byref)
    end
    return found
end

# The Julia type and representation of the values that `ld`, a load of a tracked
# pointer from a stack slot, returns by the rule above, read off the function as it
# stands; `nothing` if the rule gives none. `abs_typeof` asks this of a load that
# carries no `SLOT_FIELD_TYPE` tag. It answers only in a module whose reloads
# `type_slot_field_loads!` has typed (`SLOT_TYPED_MODULE`), so it gives a type exactly
# where that pass gives one: not under runtime activity, and not before the pass.
#
# libEnzyme differentiates a copy of the function that it first simplifies. SROA there
# splits a slot into one alloca per field and writes new loads, which carry no tag, and
# a slot the reverse pass may need moves to the heap (`enzyme_fromstack`), declared an
# array of `Any`. A slot that a zero store initializes cannot become a value: the store
# writes an integer and the loads read a tracked pointer, which no cast joins. On Julia
# 1.12 that keeps two kinds of roots slot on the stack: that of an argument an exception
# handler may read, which Julia zero-initializes, and that of the argument tuple of a
# vararg method, which is zeroed before the arguments are stored. What asks for the type
# of their reloads while libEnzyme differentiates (the mixed-activity handler, for one)
# then met them untyped, or typed `Any` from the declaration of the heap slot.
#
# A stored value that is itself a reload, or a merge of reloads, is typed the same way
# through `abs_typeof`, as the fixpoint of `type_slot_field_loads!` does. `seen` holds
# the phis and the slots being typed: a slot whose type would rest on its own reloads
# stays untyped.
function slot_reload_type(
        ld::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Instruction} = Set{LLVM.Instruction}(),
    )
    is_tracked_pointer(ld.value_type) || return nothing
    mod = ld.parent.parent.parent
    haskey(mod.metadata, SLOT_TYPED_MODULE) || return nothing
    slot, _ = constant_field_pointer(ld.operands[1])
    is_stack_slot(slot) || return nothing
    slot in seen && return nothing
    loads = Tuple{LLVM.LoadInst, Int}[]
    writes = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
    slot_field_accesses!(loads, writes, slot, 0, mod.datalayout) || return nothing
    inner = Set{LLVM.Instruction}(seen)
    push!(inner, slot)
    for (other, off) in loads
        other == ld && return slot_field_type(writes, off, enzyme_ctx, inner)
    end
    return nothing
end

slot_field_type_md(@nospecialize(T::Type), byref::GPUCompiler.ArgumentCC)::MDNode = MDNode(
    LLVM.Metadata[
        MDString(string(convert(UInt, unsafe_to_pointer(T)))),
        MDString(string(Int(byref))),
    ]
)

function type_slot_field_loads!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})
    # From here on a reload without a tag is typed when asked (`slot_reload_type`).
    get!(mod.metadata, SLOT_TYPED_MODULE)
    dl = mod.datalayout
    slots = Tuple{Vector{Tuple{LLVM.LoadInst, Int}}, Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}}}[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.AllocaInst) || continue
        loads = Tuple{LLVM.LoadInst, Int}[]
        writes = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
        slot_field_accesses!(loads, writes, inst, 0, dl) || continue
        pointers = Tuple{LLVM.LoadInst, Int}[]
        for (ld, off) in loads
            is_tracked_pointer(ld.value_type) && push!(pointers, (ld, off))
        end
        isempty(pointers) || push!(slots, (pointers, writes))
    end
    # A value stored into one slot may itself be loaded from another.
    typed = 0
    changed = true
    while changed
        changed = false
        for (loads, writes) in slots, (ld, off) in loads
            haskey(ld.metadata, SLOT_FIELD_TYPE) && continue
            found = slot_field_type(writes, off, enzyme_ctx)
            found === nothing && continue
            T, byref = found
            ld.metadata[SLOT_FIELD_TYPE] = slot_field_type_md(T, byref)
            typed += 1
            changed = true
        end
    end
    return typed
end

# Follow constant indices through the slot's own type, from its start. Return the
# selected field's type and byte offset. For a final run-time index, stop at the
# array it indexes. An LLVM array index past the end is legal pointer arithmetic
# but the resulting address need no longer point to an element of that type.
function slot_field_layout(
        gep::LLVM.GetElementPtrInst, slot::LLVM.AllocaInst, dl::LLVM.DataLayout; indexed::Bool = false,
    )
    gep.operands[1] == slot || return nothing
    ty = slot.allocated_type
    gep.source_element_type == ty || return nothing
    indices = gep.operands[2:end]
    length(indices) >= 2 || return nothing
    (isa(indices[1], LLVM.ConstantInt) && convert(Int, indices[1]) == 0) || return nothing
    indexed && isa(indices[end], LLVM.ConstantInt) && return nothing
    offset = 0
    last = indexed ? length(indices) - 1 : length(indices)
    for j in 2:last
        idx = indices[j]
        isa(idx, LLVM.ConstantInt) || return nothing
        i = convert(Int, idx)
        if isa(ty, LLVM.StructType)
            offset += Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i))
            ty = ty.elements[i + 1]
        elseif isa(ty, LLVM.ArrayType) && 0 <= i < ty.length
            ty = ty.element_type
            offset += i * Int(LLVM.abi_size(dl, ty))
        else
            return nothing
        end
    end
    return ty, offset
end

# Whether `gep` counts the elements of `slot`, an array, from its start: `gep T, slot, i`. That is the address of
# `gep [N x T], slot, 0, i`, which `slot_field_layout` follows. Julia 1.12 writes it for a tuple of references read at a
# run-time index with a bounds check. A load there reads an element, as the slot holds nothing else.
function indexes_whole_slot(gep::LLVM.GetElementPtrInst, slot::LLVM.AllocaInst)::Bool
    operands = gep.operands
    ty = slot.allocated_type
    return length(operands) == 2 && operands[1] == slot && !isa(operands[2], LLVM.ConstantInt) &&
        isa(ty, LLVM.ArrayType) && gep.source_element_type == ty.element_type
end

# The byte offsets a load such as `caches[i]` in a vararg tuple can read. Julia
# checks the index of the tuple against the length of just this array of pointers.
function indexed_slot_fields(
        gep::LLVM.GetElementPtrInst, slot::LLVM.AllocaInst, dl::LLVM.DataLayout,
    )::Union{Nothing, StepRange{Int, Int}}
    field = indexes_whole_slot(gep, slot) ? (slot.allocated_type, 0) : slot_field_layout(gep, slot, dl; indexed = true)
    field === nothing && return nothing
    ty, offset = field
    (isa(ty, LLVM.ArrayType) && ty.length > 0 && isa(ty.element_type, LLVM.PointerType)) || return nothing
    stride = Int(LLVM.abi_size(dl, ty.element_type))
    stride == sizeof(Int) || return nothing
    return range(offset; step = stride, length = Int(ty.length))
end

# Tell libEnzyme's type analysis what the objects reloaded from a stack slot hold.
#
# libEnzyme types a slot from the pointers stored into it, but it keeps what holds at
# every offset of a stored pointer's memory, such as the element type of an array, for
# the first offset only, and it keeps nothing about a field more than `maxtypeoffset`
# bytes into the slot. An array reloaded from the slot then has elements of unknown type.
# libEnzyme takes an integer stored into such an array for a pointer and copies it into
# the shadow, although it may be the bits of a float: a wrong derivative, after the
# warning `Cannot deduce type of store`.
#
# The Julia type of the reloaded object is known from the slot's writes by the rule at
# the top of this file (`slot_field_type`): all of them store one type, or clear the
# field. Its layout is attached to the load as `enzyme_type`, in place of the bare
# pointer that a load `abs_typeof` cannot type gets. That says nothing about activity, so
# unlike `type_slot_field_loads!` this also runs under runtime activity. A field read at a
# run-time index is typed if all the fields the index can select hold one type.
#
# Only concrete types are attached: the layout of a `Union` or an abstract type is no more
# than a pointer.
#
# A bounds check hands the slot to the error it raises. Such uses, in blocks from which
# every path ends in `unreachable`, are skipped, unless the function may catch the error
# and read the slot afterwards.
function type_slot_reload_layouts!(
        mod::LLVM.Module, enzyme_ctx::EnzymeContext, dl::String, ctx::LLVM.Context, seen::TypeTreeTable,
    )
    layout = mod.datalayout
    reloads = Tuple{LLVM.LoadInst, Type, GPUCompiler.ArgumentCC}[]
    for f in mod.functions
        dead = nothing
        for bb in f.blocks, slot in bb.instructions
            isa(slot, LLVM.AllocaInst) || continue
            if dead === nothing
                dead = catches_exceptions(f) ? Set{LLVM.BasicBlock}() : guaranteed_unreachable(f)
            end
            loads = Tuple{LLVM.LoadInst, Int}[]
            indexed = LLVM.LoadInst[]
            writes = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
            slot_field_accesses!(loads, writes, slot, 0, layout; dynamic_loads = indexed, dead) || continue
            for (ld, off) in loads
                type_slot_reload_layout!(reloads, ld, off:sizeof(Int):off, writes, enzyme_ctx, dl, ctx, seen)
            end
            for ld in indexed
                gep = ld.operands[1]
                isa(gep, LLVM.GetElementPtrInst) || continue
                fields = indexed_slot_fields(gep, slot, layout)
                fields === nothing && continue
                type_slot_reload_layout!(reloads, ld, fields, writes, enzyme_ctx, dl, ctx, seen)
            end
        end
    end
    isempty(reloads) || type_loads_through_slots!(mod, reloads, enzyme_ctx, dl, ctx, seen)
    return length(reloads)
end

# Attach the layout of the object that `ld` reads from one of the slot's `fields`, if they
# all hold one concrete type, and add the load to `reloads` with that type.
function type_slot_reload_layout!(
        reloads::Vector{Tuple{LLVM.LoadInst, Type, GPUCompiler.ArgumentCC}}, ld::LLVM.LoadInst, fields::StepRange{Int, Int},
        writes::Vector{Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}},
        enzyme_ctx::EnzymeContext, dl::String, ctx::LLVM.Context, seen::TypeTreeTable,
    )::Nothing
    is_tracked_pointer(ld.value_type) || return nothing
    found = nothing
    for off in fields
        field = slot_field_type(writes, off, enzyme_ctx)
        field === nothing && return nothing
        (found === nothing || found == field) || return nothing
        found = field
    end
    found === nothing && return nothing
    T, byref = found
    isconcretetype(T) || return nothing
    attach_layout!(ld, T, byref, enzyme_ctx, dl, ctx, seen)
    push!(reloads, (ld, T, byref))
    return nothing
end

# Give the loads that depend on a typed reload the layout of what they read.
#
# The annotation of the module gives each load the layout of its Julia type before the slots
# are typed. The address of an array that a `try` or its `catch` may leave through a stack
# slot is a merge of the array and a reload, which `abs_typeof` could not type then. A load
# through it stayed untyped, as did a number copied from one such array into another:
# `EnzymeNoTypeError`. With the type of each reload on it, `abs_typeof` answers.
#
# As above, only concrete types are attached, and nothing is said about activity: a reload
# that carries no type for good, as under runtime activity, loses it again here.
function type_loads_through_slots!(
        mod::LLVM.Module, reloads::Vector{Tuple{LLVM.LoadInst, Type, GPUCompiler.ArgumentCC}},
        enzyme_ctx::EnzymeContext, dl::String, ctx::LLVM.Context, seen::TypeTreeTable,
    )::Nothing
    lent = LLVM.LoadInst[]
    for (ld, T, byref) in reloads
        haskey(ld.metadata, SLOT_FIELD_TYPE) && continue
        ld.metadata[SLOT_FIELD_TYPE] = slot_field_type_md(T, byref)
        push!(lent, ld)
    end
    # What the annotation gives a load of a tracked pointer whose type it cannot tell.
    bare = to_md(typetree_in_world(enzyme_ctx.world, Ptr{Cvoid}, ctx, dl, seen), ctx)
    for f in mod.functions, bb in f.blocks, ld in bb.instructions
        isa(ld, LLVM.LoadInst) || continue
        (!haskey(ld.metadata, "enzyme_type") || ld.metadata["enzyme_type"] == bare) || continue
        legal, T, byref = abs_typeof(ld, enzyme_ctx)
        (legal && isconcretetype(T)) || continue
        attach_layout!(ld, T, byref, enzyme_ctx, dl, ctx, seen)
    end
    for ld in lent
        delete!(ld.metadata, SLOT_FIELD_TYPE)
    end
    return nothing
end

# Attach the layout of a value of type `T` as `ld` returns it.
function attach_layout!(
        ld::LLVM.LoadInst, @nospecialize(T::Type), byref::GPUCompiler.ArgumentCC,
        enzyme_ctx::EnzymeContext, dl::String, ctx::LLVM.Context, seen::TypeTreeTable,
    )::Nothing
    tree = copy(typetree_in_world(enzyme_ctx.world, T, ctx, dl, seen))
    if byref == GPUCompiler.MUT_REF || byref == GPUCompiler.BITS_REF
        merge!(tree, TypeTree(API.DT_Pointer, ctx))
        only!(tree, -1)
    end
    ld.metadata["enzyme_type"] = to_md(tree, ctx)
    LLVM.dispose(tree)
    return nothing
end
