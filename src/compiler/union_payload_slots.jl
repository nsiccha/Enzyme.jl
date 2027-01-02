# Julia returns a union of isbits types unboxed, through one payload slot as large as its
# largest member (the parameter marked `enzymejl_sret_union_bytes`), and the caller reads
# that slot after the call. Each path writes or reads the slot as the member its type index
# names: for `Union{Float32, Float64}` a `float` on one path and a `double` on another.
# libEnzyme's type analysis does not tell the paths apart, so the slot held a `float` and a
# `double` at offset 0 at once and differentiation stopped with IllegalTypeAnalysisException.
#
# Give each member layout its own place in the slot. Every access of the slot must belong to
# one member, shown by
# - the type test that guards it: a branch or switch on the type index a call returned,
#   evaluated for every value that index can take (`finite_select_values`);
# - for a load that no such test guards, the select on that index which alone reads it;
# - in the function that returns the union, the type index it returns on every path that
#   follows the access.
# LLVM merges the stores of several members, such as the integer 0 and the float of
# `s = 0; for v in x; s += v; end; s`, into one; they are taken apart again first
# (`unmerge_union_slot_stores!`).
# A slot with an access that belongs to no single member, or a use other than a load, a
# store, a lifetime marker or the call that fills it, is left as it is. A function's slot
# is widened only when every call passes a stack slot of its own whose accesses all belong
# to one member, and then all of them are widened together. Where the type test proves
# which side of a select between the slot and a box an access reads, the access reads that
# side alone.
#
# Julia 1.10 also returns such a union boxed where the function calls a method it could not
# resolve: it returns that call's result with the box bit (0x80) set in the type index, and
# the caller reads the box as the member the index names. The box is then one value that
# each path reads as another member, the same conflict. So the function that returns the
# union first copies a boxed result of a member's type into the slot and returns that
# member's index unboxed. It reads the box behind a test of the box's type, and type
# analysis keeps what such an arm reads to that arm (libEnzyme `c423e860`). No caller then
# reads a box of a member. Julia 1.10 may also copy a member's payload into the slot through
# a stack slot of its own that SROA reads back as a wider number; that copy uses the stored
# value instead (`forward_union_stages!`).

# The members of an unboxed union by type index (Julia's order, `for_each_uniontype_small`):
# each member's type and the LLVM type of its payload, a number, or `nothing` for a member
# without payload. `numbers` is false if a member stored in the slot is anything else, and
# `complete` whether these are all the union's members (none is returned only boxed).
mutable struct UnionSlotMembers
    types::Vector{Any}
    layouts::Vector{Union{Nothing, LLVM.LLVMType}}
    numbers::Bool
    complete::Bool
end

function (members::UnionSlotMembers)(@nospecialize(T::Type))
    push!(members.types, T)
    if Base.issingletontype(T)
        push!(members.layouts, nothing)
    elseif isprimitivetype(T) && T <: Union{Base.IEEEFloat, Base.BitInteger, Bool}
        push!(members.layouts, convert(LLVMType, T))
    else
        members.numbers = false
        push!(members.layouts, nothing)
    end
    return nothing
end

# The members of the union `fn` returns unboxed, when at least two of them store payloads
# of different layouts in its slot; `nothing` otherwise.
function union_slot_members(fn::LLVM.Function)
    RT = nothing
    for attr in collect(fn.function_attributes)
        attr isa LLVM.StringAttribute && attr.kind == "enzymejl_rt" || continue
        RT = Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, parse(UInt, (attr::LLVM.StringAttribute).value)))
    end
    RT isa Union || return nothing
    members = UnionSlotMembers(Any[], Union{Nothing, LLVM.LLVMType}[], true, false)
    for_each_uniontype_small(members, RT)
    members.numbers || return nothing
    members.complete = length(Base.uniontypes(RT)) == length(members.types)
    distinct = LLVM.LLVMType[]
    for layout in members.layouts
        layout === nothing || layout in distinct || push!(distinct, layout)
    end
    length(distinct) >= 2 || return nothing
    return members
end

# The index of the parameter of `fn` that receives the union's payload slot.
function union_slot_parameter(fn::LLVM.Function)
    for i in 1:length(LLVM.parameters(fn))
        for attr in collect(fn.parameter_attributes[i])
            attr isa LLVM.StringAttribute && attr.kind == "enzymejl_sret_union_bytes" && return i
        end
    end
    return nothing
end

# The functions of `mod` whose returned union needs a slot per member layout, with the
# index of their slot parameter and their members.
function union_slot_functions(mod::LLVM.Module)
    found = Dict{LLVM.Function, Tuple{Int, UnionSlotMembers}}()
    for fn in mod.functions
        isempty(fn.blocks) && continue
        index = union_slot_parameter(fn)
        index === nothing && continue
        members = union_slot_members(fn)
        members === nothing && continue
        found[fn] = (index, members)
    end
    return found
end

# Every function of `mod` that returns a union through a payload slot, with the index of its slot
# parameter. Unlike `union_slot_functions`, this includes a union whose members need no slot each,
# such as the `Union{Base._InitialValue, Float64}` of Base's `_foldl_impl`: its callers test the box
# bit too (`fold_union_tag_tests!`).
function union_returning_functions(mod::LLVM.Module)
    found = Dict{LLVM.Function, Int}()
    for fn in mod.functions
        isempty(fn.blocks) && continue
        index = union_slot_parameter(fn)
        index === nothing || (found[fn] = index)
    end
    return found
end

# Whether every user of `fn` is a direct call that passes a stack slot as its union slot.
function union_slot_callers_direct(fn::LLVM.Function, index::Int)
    for use in fn.uses
        call = use.user
        call isa LLVM.CallInst && call.called_operand == fn || return false
        pointer_cast_source(LLVM.arguments(call)[index]) isa LLVM.AllocaInst || return false
    end
    return true
end

# The values the integer `value` can take, each masked to its width: a constant, a select
# of such values, any `i1`, or one of these extended, truncated or combined with a constant,
# as Julia computes the index of a boxed result (`0x80 | zext(typeof(x) === T1)`).
function union_tag_values!(values::Vector{UInt64}, @nospecialize(value::LLVM.Value), depth::Int = 8)
    T = value.value_type
    T isa LLVM.IntegerType && LLVM.width(T) <= 64 || return false
    width = LLVM.width(T)
    mask = width == 64 ? typemax(UInt64) : (UInt64(1) << width) - UInt64(1)
    if value isa LLVM.ConstantInt
        push!(values, reinterpret(UInt64, convert(Int64, value)) & mask)
        return true
    end
    (depth == 0 || length(values) > 16) && return false
    if value isa LLVM.SelectInst
        return union_tag_values!(values, value.operands[2], depth - 1) &&
            union_tag_values!(values, value.operands[3], depth - 1)
    elseif value isa LLVM.ZExtInst || value isa LLVM.SExtInst || value isa LLVM.TruncInst
        source = value.operands[1]
        inner = UInt64[]
        union_tag_values!(inner, source, depth - 1) || return false
        from = LLVM.width(source.value_type)
        for v in inner
            if value isa LLVM.SExtInst && from < 64 && (v >> (from - 1)) & 1 == 1
                v |= ~((UInt64(1) << from) - UInt64(1))
            end
            push!(values, v & mask)
        end
        return true
    elseif value isa LLVM.AndInst || value isa LLVM.OrInst || value isa LLVM.XorInst
        a, b = value.operands[1], value.operands[2]
        a isa LLVM.ConstantInt && ((a, b) = (b, a))
        b isa LLVM.ConstantInt || return false
        c = reinterpret(UInt64, convert(Int64, b)) & mask
        inner = UInt64[]
        union_tag_values!(inner, a, depth - 1) || return false
        for v in inner
            combined = value isa LLVM.AndInst ? v & c : value isa LLVM.OrInst ? v | c : xor(v, c)
            push!(values, combined & mask)
        end
        return true
    elseif width == 1
        push!(values, UInt64(0), UInt64(1))
        return true
    end
    return false
end

# The box and the type index of the union a `ret` returns, from Julia's
# `insertvalue {box, index}`.
function union_return_parts(ret::LLVM.RetInst)
    isempty(ret.operands) && return nothing
    value = ret.operands[1]
    box = nothing
    tag = nothing
    for _ in 1:4
        if value isa LLVM.InsertValueInst
            LLVM.API.LLVMGetNumIndices(value) == 1 || return nothing
            index = unsafe_load(LLVM.API.LLVMGetIndices(value))
            if index == 0
                box === nothing && (box = value.operands[2])
            elseif index == 1
                tag === nothing && (tag = value.operands[2])
            end
            value = value.operands[1]
        else
            if value isa LLVM.ConstantStruct
                box === nothing && (box = value.operands[1])
                tag === nothing && (tag = value.operands[2])
            end
            break
        end
    end
    return box === nothing || tag === nothing ? nothing : (box, tag)
end

# An edge on which `fn` returns a box of a member: the block of the `ret`, the block the
# edge comes from, and the PHIs of the box and the index. The index on the edge always has
# the box bit, so the box is a Julia object, and names a member for some value.
function boxed_union_return(fn::LLVM.Function, box_type::LLVM.LLVMType)
    for bb in fn.blocks
        ret = bb.terminator
        ret isa LLVM.RetInst || continue
        parts = union_return_parts(ret)
        parts === nothing && continue
        box, tag = parts
        box isa LLVM.PHIInst && tag isa LLVM.PHIInst || continue
        LLVM.parent(box) == bb && LLVM.parent(tag) == bb || continue
        tag.value_type == LLVM.Int8Type() || continue
        for (value, pred) in box.incoming
            value isa LLVM.Instruction || value isa LLVM.Argument || continue
            value.value_type == box_type || continue
            term = pred.terminator
            term isa LLVM.BrInst && !LLVM.isconditional(term) || continue
            index = nothing
            for (incoming, from) in tag.incoming
                from == pred && (index = incoming)
            end
            index === nothing && continue
            values = UInt64[]
            union_tag_values!(values, index) || continue
            boxed = true
            member = false
            for v in values
                boxed &= v & 0x80 != 0
                member |= v & 0x7f != 0
            end
            boxed && member || continue
            return bb, pred, box, tag
        end
    end
    return nothing
end

# On the edge from `pred` into `block`, where `fn` returns the object `box`: test its type
# against each member's. For a member, copy the payload into the slot and return the
# member's index unboxed. For any other type, return the box with index 0x80, the index of
# a box whose type is none of the union's small members. If the union has no other
# members, the union being the inferred return type, no such object can be returned, and
# the function throws there.
function unbox_union_return!(
        fn::LLVM.Function, block::LLVM.BasicBlock, pred::LLVM.BasicBlock,
        box_phi::LLVM.PHIInst, tag_phi::LLVM.PHIInst, slot::LLVM.Value,
        members::UnionSlotMembers, typeof_fn::LLVM.Function, enzyme_ctx,
    )
    box = nothing
    for (value, from) in box_phi.incoming
        from == pred && (box = value)
    end
    dl = LLVM.datalayout(LLVM.parent(fn))
    builder = IRBuilder()
    head = LLVM.BasicBlock(fn, "union_unbox")
    LLVM.API.LLVMSetSuccessor(pred.terminator, 0, head)
    position!(builder, LLVM.at_end(head))
    type = call!(builder, LLVM.function_type(typeof_fn), typeof_fn, LLVM.Value[box])
    edges = Tuple{LLVM.Value, LLVM.Value, LLVM.BasicBlock}[]
    for (k, T) in enumerate(members.types)
        expected = unsafe_to_llvm(builder, T; insert_name_if_not_exists = "union_member_type", enzyme_ctx)
        matches = icmp!(builder, LLVM.API.LLVMIntEQ, type, expected)
        arm = LLVM.BasicBlock(fn, "union_unbox.member")
        other = LLVM.BasicBlock(fn, "union_unbox.other")
        br!(builder, matches, arm, other)
        position!(builder, LLVM.at_end(arm))
        layout = members.layouts[k]
        if layout !== nothing
            align = Int(LLVM.abi_alignment(dl, layout))
            payload = load!(builder, layout, addrspacecast!(builder, box, LLVM.PointerType(layout, 11)))
            LLVM.alignment!(payload, align)
            target = bitcast!(builder, slot, LLVM.PointerType(layout, LLVM.addrspace(slot.value_type)))
            LLVM.alignment!(store!(builder, payload, target), align)
        end
        br!(builder, block)
        push!(edges, (LLVM.null(box.value_type), LLVM.ConstantInt(LLVM.Int8Type(), k), arm))
        position!(builder, LLVM.at_end(other))
    end
    if members.complete
        emit_error(builder, nothing, "Enzyme: a function returned a value whose type is not in its inferred union return type")
        unreachable!(builder)
    else
        push!(edges, (box, LLVM.ConstantInt(LLVM.Int8Type(), 0x80), LLVM.insert_block(builder)))
        br!(builder, block)
    end
    # The C API cannot set the block of an incoming value: rebuild the PHIs.
    for phi in collect(block.instructions)
        phi isa LLVM.PHIInst || break
        position!(builder, LLVM.before(phi))
        new = phi!(builder, phi.value_type, LLVM.name(phi))
        from_pred = nothing
        for (value, from) in phi.incoming
            if from == pred
                from_pred = value
            else
                push!(new.incoming, (value, from))
            end
        end
        for (edge_box, edge_tag, edge) in edges
            value = phi == box_phi ? edge_box : phi == tag_phi ? edge_tag : from_pred
            push!(new.incoming, (value, edge))
        end
        for kind in ("enzyme_type", "enzyme_inactive", "enzyme_active")
            haskey(phi.metadata, kind) && (new.metadata[kind] = phi.metadata[kind])
        end
        LLVM.replace_uses!(phi, new)
        LLVM.erase!(phi)
    end
    dispose(builder)
    return nothing
end

# Copy every boxed result of a member `fn` returns into its slot. Returns how many edges
# changed.
function unbox_union_returns!(fn::LLVM.Function, index::Int, members::UnionSlotMembers, enzyme_ctx)
    functions = LLVM.functions(LLVM.parent(fn))
    haskey(functions, "julia.typeof") || return 0
    typeof_fn = functions["julia.typeof"]
    box_type = first(LLVM.parameters(LLVM.function_type(typeof_fn)))
    slot = LLVM.parameters(fn)[index]
    changed = 0
    while changed < 16
        found = boxed_union_return(fn, box_type)
        found === nothing && break
        block, pred, box_phi, tag_phi = found
        unbox_union_return!(fn, block, pred, box_phi, tag_phi, slot, members, typeof_fn, enzyme_ctx)
        changed += 1
    end
    return changed
end

# Instructions that neither read nor write memory, which a store may move above.
function union_store_may_pass(inst::LLVM.Instruction)
    inst isa LLVM.PHIInst && return true
    LLVM.API.LLVMIsACastInst(inst) != C_NULL && return true
    LLVM.API.LLVMIsABinaryOperator(inst) != C_NULL && return true
    return inst isa LLVM.InsertValueInst || inst isa LLVM.ExtractValueInst ||
        inst isa LLVM.ICmpInst || inst isa LLVM.FCmpInst || inst isa LLVM.SelectInst ||
        inst isa LLVM.GetElementPtrInst
end

# The bits of a constant number, or `nothing`.
function constant_number_bits(builder::IRBuilder, @nospecialize(value::LLVM.Value), width::Int)
    value isa LLVM.ConstantInt || value isa LLVM.ConstantFP || return nothing
    bits = value isa LLVM.ConstantInt ? value : bitcast!(builder, value, LLVM.IntType(width))
    return bits isa LLVM.ConstantInt ? convert(UInt64, bits) : nothing
end

# The store of a constant that writes the bytes of the slot before those of `high`, `offset` bytes in:
# the closest store above or below it in its block, with nothing between that uses memory.
function lower_slot_store(high::LLVM.StoreInst, parameter::LLVM.Argument, offset::Int, dl)
    for step in (LLVM.API.LLVMGetPreviousInstruction, LLVM.API.LLVMGetNextInstruction)
        ref = step(high)
        while ref != C_NULL
            inst = LLVM.Instruction(ref)
            if inst isa LLVM.StoreInst
                pointer_cast_source(inst.operands[2]) == parameter || break
                Int(LLVM.storage_size(dl, union_access_type(inst))) == offset || break
                return inst
            end
            union_store_may_pass(inst) || break
            ref = step(inst)
        end
    end
    return nothing
end

# LLVM 18 and later store a constant member in two parts where another member is shorter: the
# `Int64` 0 beside a `Float32` as the `Float32` 0 and four more bytes. Store the number at once, so
# that the slot has one access for it. Returns how many were joined.
function join_constant_slot_stores!(fn::LLVM.Function, parameter::LLVM.Argument, members::UnionSlotMembers)
    dl = LLVM.datalayout(LLVM.parent(fn))
    LLVM.byteorder(dl) == LLVM.API.LLVMLittleEndian || return 0
    parts = Tuple{LLVM.StoreInst, Int}[]
    for use in parameter.uses
        part = use.user
        part isa LLVM.GetElementPtrInst || continue
        base, offset = get_base_and_offset(part; offsetAllowed = true)
        base == parameter && 0 < offset < 8 || continue
        for part_use in part.uses
            store = part_use.user
            store isa LLVM.StoreInst && store.operands[2] == part && push!(parts, (store, offset))
        end
    end
    joined = 0
    builder = IRBuilder()
    for (high, offset) in parts
        low = lower_slot_store(high, parameter, offset, dl)
        low === nothing && continue
        size = offset + Int(LLVM.storage_size(dl, union_access_type(high)))
        size <= 8 && LLVM.IntType(8 * size) in members.layouts || continue
        position!(builder, LLVM.before(high))
        low_bits = constant_number_bits(builder, low.operands[1], 8 * offset)
        high_bits = constant_number_bits(builder, high.operands[1], 8 * (size - offset))
        (low_bits === nothing || high_bits === nothing) && continue
        whole = LLVM.ConstantInt(LLVM.IntType(8 * size), low_bits | (high_bits << (8 * offset)))
        pointer = bitcast!(builder, parameter, LLVM.PointerType(LLVM.IntType(8 * size), LLVM.addrspace(parameter.value_type)))
        LLVM.alignment!(store!(builder, whole, pointer), LLVM.alignment(low))
        address = high.operands[2]
        LLVM.erase!(high)
        LLVM.erase!(low)
        isempty(address.uses) && LLVM.erase!(address)
        joined += 1
    end
    dispose(builder)
    return joined
end

# For a store of `value`, a PHI, into the slot of a function that returns a union: what to store on
# each edge into the PHI's block, each member's payload in its own type. `nothing` unless every
# edge is one of a branch or switch, and leads to returns of one member whose payload has the
# size of the value stored, or of members without payload.
function unmerged_union_stores(value::LLVM.PHIInst, layouts, dl)
    stores = Tuple{LLVM.BasicBlock, Union{Nothing, LLVM.Value}}[]
    distinct = Set{LLVM.LLVMType}()
    block = value.parent
    seen = Set{LLVM.BasicBlock}()
    for (stored, pred) in value.incoming
        term = pred.terminator
        term isa LLVM.BrInst || term isa LLVM.SwitchInst || return nothing
        # A block with two edges into this one, as a switch may have, cannot get a block for each.
        pred in seen && return nothing
        push!(seen, pred)
        tags = returned_union_tags(block, pred)
        tags === nothing && return nothing
        if !union_tags_stored(tags, layouts)
            push!(stores, (pred, nothing))
            continue
        end
        layout = union_tags_layout(tags, layouts)
        layout === nothing && return nothing
        while stored isa LLVM.BitCastInst && stored.value_type != layout && (stored.operands[1]).value_type == layout
            stored = stored.operands[1]
        end
        LLVM.storage_size(dl, stored.value_type) == LLVM.storage_size(dl, layout) || return nothing
        # Giving an edge a block of its own rebuilds the PHIs of this block.
        stored isa LLVM.PHIInst && stored.parent == block && return nothing
        push!(distinct, layout)
        push!(stores, (pred, stored))
    end
    length(distinct) >= 2 || return nothing
    return stores
end

# LLVM sinks the stores of the members' payloads into a block that all of them reach, as one
# store of a PHI beside the type index's PHI; store each payload on its own edge again, so
# each store belongs to one member. Returns how many stores were split.
function unmerge_union_slot_stores!(fn::LLVM.Function, parameter::LLVM.Argument, members::UnionSlotMembers, slots)
    found = UnionSlotUses()
    collect_union_slot_uses!(found, parameter, slots) || return 0
    dl = LLVM.datalayout(LLVM.parent(fn))
    changed = 0
    for access in found.accesses
        access isa LLVM.StoreInst || continue
        block = LLVM.parent(access)
        value = access.operands[1]
        value isa LLVM.PHIInst && LLVM.parent(value) == block || continue
        pointer_cast_source(access.operands[2]) == parameter || continue
        passes = true
        for inst in LLVM.instructions(block)
            inst == access && break
            passes &= union_store_may_pass(inst)
        end
        passes || continue
        stores = unmerged_union_stores(value, members.layouts, dl)
        stores === nothing && continue
        builder = LLVM.IRBuilder()
        for (pred, stored) in stores
            stored === nothing && continue
            # A block that also branches elsewhere, such as the test whether a loop runs at all,
            # gets a block of its own for this edge.
            from = length(LLVM.successors(pred.terminator)) == 1 ? pred : split_edge!(builder, pred, block)
            position!(builder, LLVM.before(from.terminator))
            pointer_type = LLVM.PointerType(stored.value_type, LLVM.addrspace(parameter.value_type))
            pointer = pointer_type == parameter.value_type ? parameter : bitcast!(builder, parameter, pointer_type)
            split = store!(builder, stored, pointer)
            LLVM.alignment!(split, LLVM.alignment(access))
            for (kind, node) in LLVM.metadata(access)
                LLVM.metadata(split)[kind] = node
            end
        end
        LLVM.dispose(builder)
        LLVM.API.LLVMInstructionEraseFromParent(access)
        changed += 1
    end
    return changed
end

# Whether the stack slot `slot` is only cast, loaded from, stored to and marked: no address
# of it escapes. `accesses` collects its loads and stores, `others` its casts and markers.
function local_union_stage(slot::LLVM.AllocaInst, accesses::Vector{LLVM.Instruction}, others::Vector{LLVM.Instruction})
    todo = LLVM.Value[slot]
    while !isempty(todo)
        value = pop!(todo)
        for use in value.uses
            user = use.user
            if user isa LLVM.BitCastInst || zero_offset_gep(user)
                push!(others, user)
                push!(todo, user)
            elseif user isa LLVM.LoadInst
                push!(accesses, user)
            elseif user isa LLVM.StoreInst
                user.operands[2] == value || return false
                push!(accesses, user)
            elseif user isa LLVM.CallInst && user.called_operand isa LLVM.Function &&
                    startswith(LLVM.name(user.called_operand), "llvm.lifetime.")
                push!(others, user)
            else
                return false
            end
        end
    end
    return true
end

# The store into the stack slot `slot` that `load` reads back: the last instruction before
# it in its block that writes memory, when that is a store at the start of the slot.
function union_stage_store(load::LLVM.LoadInst, slot::LLVM.AllocaInst)
    inst = LLVM.API.LLVMGetPreviousInstruction(load)
    while inst != C_NULL
        current = LLVM.Instruction(inst)
        if current isa LLVM.StoreInst
            pointer_cast_source(current.operands[2]) == slot || return nothing
            return current
        elseif current isa LLVM.CallInst
            callee = current.called_operand
            callee isa LLVM.Function && startswith(LLVM.name(callee), "llvm.lifetime.") || return nothing
        elseif LLVM.API.LLVMIsAFenceInst(current) != C_NULL || current isa LLVM.AtomicRMWInst ||
                current isa LLVM.AtomicCmpXchgInst
            return nothing
        end
        inst = LLVM.API.LLVMGetPreviousInstruction(current)
    end
    return nothing
end

# Julia 1.10 copies a member's payload into the union's slot through a stack slot of its
# own, which SROA leaves reading back as a wider number: it stores a `Float16`, loads a
# `float` from the same address and keeps its low 16 bits. The stack slot then holds two
# types at once, the conflict the payload slot had. Where only the bits the store wrote
# are used, use the stored value; a stack slot no longer read then loses its stores.
# Returns how many stack slots changed.
function forward_union_stages!(fn::LLVM.Function)
    dl = LLVM.datalayout(LLVM.parent(fn))
    LLVM.byteorder(dl) == LLVM.API.LLVMLittleEndian || return 0
    slots = LLVM.AllocaInst[]
    for inst in LLVM.instructions(LLVM.entry(fn))
        inst isa LLVM.AllocaInst && push!(slots, inst)
    end
    changed = 0
    for slot in slots
        accesses = LLVM.Instruction[]
        others = LLVM.Instruction[]
        local_union_stage(slot, accesses, others) || continue
        forwarded = false
        for load in accesses
            load isa LLVM.LoadInst || continue
            store = union_stage_store(load, slot)
            store === nothing && continue
            stored = store.operands[1]
            bits = 8 * Int(LLVM.storage_size(dl, stored.value_type))
            8 * Int(LLVM.storage_size(dl, load.value_type)) > bits || continue
            forwarded |= forward_union_stage!(load, stored, bits)
        end
        forwarded || continue
        changed += 1
        any_load = false
        for access in accesses
            access isa LLVM.LoadInst && !isempty(LLVM.uses(access)) && (any_load = true)
        end
        any_load && continue
        # Never read again: drop the stores, the markers, the casts and the slot.
        for access in accesses
            access isa LLVM.StoreInst && LLVM.API.LLVMInstructionEraseFromParent(access)
        end
        for access in accesses
            access isa LLVM.LoadInst && isempty(LLVM.uses(access)) && LLVM.API.LLVMInstructionEraseFromParent(access)
        end
        for inst in others
            inst isa LLVM.CallInst && LLVM.API.LLVMInstructionEraseFromParent(inst)
        end
        for inst in reverse(others)
            inst isa LLVM.CallInst && continue
            isempty(LLVM.uses(inst)) && LLVM.API.LLVMInstructionEraseFromParent(inst)
        end
        isempty(LLVM.uses(slot)) && LLVM.API.LLVMInstructionEraseFromParent(slot)
    end
    return changed
end

# Replace each use of `load` that keeps only its low `bits`, an integer cast of it truncated
# to `bits`, by the bits of `stored`. `true` if no other use is left.
function forward_union_stage!(load::LLVM.LoadInst, @nospecialize(stored::LLVM.Value), bits::Int)
    width = 8 * Int(LLVM.storage_size(LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(load)))), load.value_type))
    truncs = LLVM.TruncInst[]
    casts = LLVM.Instruction[]
    for use in LLVM.uses(load)
        user = use.user
        if user isa LLVM.TruncInst && load.value_type isa LLVM.IntegerType
            push!(truncs, user)
        elseif user isa LLVM.BitCastInst && user.value_type == LLVM.IntType(width)
            push!(casts, user)
            for cast_use in LLVM.uses(user)
                cast_use.user isa LLVM.TruncInst || return false
                push!(truncs, cast_use.user)
            end
        else
            return false
        end
    end
    for trunc in truncs
        trunc.value_type == LLVM.IntType(bits) || return false
    end
    builder = IRBuilder()
    for trunc in truncs
        position!(builder, LLVM.before(trunc))
        bits_of = stored.value_type == trunc.value_type ? stored : bitcast!(builder, stored, trunc.value_type)
        LLVM.replace_uses!(trunc, bits_of)
        LLVM.API.LLVMInstructionEraseFromParent(trunc)
    end
    dispose(builder)
    for cast in casts
        LLVM.API.LLVMInstructionEraseFromParent(cast)
    end
    return true
end

# The call whose returned type index `value` is, when that call returns a union of `slots`. LLVM may
# copy a call onto several paths that meet again: for a PHI of the indexes of calls to one function,
# the first of those calls.
function union_tag_call(value::LLVM.PHIInst, slots)
    found = nothing
    for (input, _) in value.incoming
        input isa LLVM.ExtractValueInst || return nothing
        call = union_tag_call(input, slots)
        call === nothing && return nothing
        found === nothing || found.called_operand == call.called_operand || return nothing
        found === nothing && (found = call)
    end
    return found
end

function union_tag_call(@nospecialize(value::LLVM.Value), slots)
    value isa LLVM.ExtractValueInst || return nothing
    LLVM.API.LLVMGetNumIndices(value) == 1 || return nothing
    unsafe_load(LLVM.API.LLVMGetIndices(value)) == 1 || return nothing
    call = value.operands[1]
    call isa LLVM.CallInst || return nothing
    callee = call.called_operand
    callee isa LLVM.Function && haskey(slots, callee) || return nothing
    return call
end

function union_tag_expression(@nospecialize(value::LLVM.Value))
    return value isa LLVM.SelectInst || select_condition_expression(value)
end

# The one type index returned by a call to a function of `slots` that the integer
# expression `value` (a condition or a switched value) depends on.
function union_tag_leaf(@nospecialize(value::LLVM.Value), slots, depth::Int = 8)
    union_tag_call(value, slots) === nothing || return value
    depth == 0 && return nothing
    union_tag_expression(value) || return nothing
    found = nothing
    for operand in value.operands
        operand isa LLVM.ConstantInt && continue
        leaf = union_tag_leaf(operand, slots, depth - 1)
        leaf === nothing && return nothing
        found === nothing || found == leaf || return nothing
        found = leaf
    end
    return found
end

# `value` when the type index `tag` is `t`: `evaluate_select_condition`, through selects too.
function evaluate_union_tag(@nospecialize(value), @nospecialize(tag), t::LLVM.ConstantInt, depth::Int = 8)
    value == tag && return t
    value isa LLVM.ConstantInt && return value
    depth == 0 && return nothing
    if value isa LLVM.SelectInst
        condition = evaluate_union_tag(value.operands[1], tag, t, depth - 1)
        condition isa LLVM.ConstantInt || return nothing
        return evaluate_union_tag(value.operands[convert(Bool, condition) ? 2 : 3], tag, t, depth - 1)
    end
    select_condition_expression(value) || return nothing
    operands = LLVM.ConstantInt[]
    for operand in value.operands
        folded = evaluate_union_tag(operand, tag, t, depth - 1)
        folded isa LLVM.ConstantInt || return nothing
        push!(operands, folded)
    end
    builder = IRBuilder()
    result = if value isa LLVM.ICmpInst
        LLVM.icmp!(builder, LLVM.API.LLVMGetICmpPredicate(value), operands[1], operands[2])
    elseif value isa LLVM.AndInst
        LLVM.and!(builder, operands[1], operands[2])
    elseif value isa LLVM.OrInst
        LLVM.or!(builder, operands[1], operands[2])
    elseif value isa LLVM.XorInst
        LLVM.xor!(builder, operands[1], operands[2])
    elseif value isa LLVM.TruncInst
        LLVM.trunc!(builder, operands[1], value.value_type)
    elseif value isa LLVM.ZExtInst
        LLVM.zext!(builder, operands[1], value.value_type)
    else
        LLVM.sext!(builder, operands[1], value.value_type)
    end
    dispose(builder)
    return result isa LLVM.ConstantInt ? result : nothing
end

# What the type indexes a call can return, as `finite_select_values` finds them.
function union_tag_domain!(domains, @nospecialize(tag::LLVM.Value))
    if !haskey(domains, tag)
        domains[tag] = finite_select_values(tag)
    end
    return domains[tag]
end

# The type indexes in the domain of `tag` for which `value` equals one of `targets`.
function union_tags_where!(domains, @nospecialize(value), @nospecialize(tag), targets::Vector{LLVM.ConstantInt})
    domain = union_tag_domain!(domains, tag)
    domain === nothing && return nothing
    tags = LLVM.ConstantInt[]
    for t in domain
        folded = evaluate_union_tag(value, tag, t)
        folded isa LLVM.ConstantInt || return nothing
        matches = false
        for target in targets
            matches |= convert(Int, folded) == convert(Int, target)
        end
        matches && push!(tags, t)
    end
    return tags
end

# The one payload layout the type indexes `tags` of a union of `layouts` store in its slot.
# An index with the box bit set, or of a member without payload, stores nothing there.
function union_tags_layout(tags::Vector{LLVM.ConstantInt}, layouts)
    found = nothing
    for t in tags
        index = convert(Int, t) & 0xff
        1 <= index <= length(layouts) || continue
        layout = layouts[index]
        layout === nothing && continue
        found === nothing || found == layout || return nothing
        found = layout
    end
    return found
end

# Whether one of the type indexes `tags` stores a payload in the slot.
function union_tags_stored(tags::Vector{LLVM.ConstantInt}, layouts)
    for t in tags
        index = convert(Int, t) & 0xff
        1 <= index <= length(layouts) && layouts[index] !== nothing && return true
    end
    return false
end

# The member an access of a slot belongs to: its payload layout and, when a test of a
# returned type index shows it, that index and the values of it for which the access runs.
struct UnionSlotAccess
    layout::LLVM.LLVMType
    tag::Union{Nothing, LLVM.Value}
    tags::Vector{LLVM.ConstantInt}
end

UnionSlotAccess(layout::LLVM.LLVMType) = UnionSlotAccess(layout, nothing, LLVM.ConstantInt[])

function union_access_for_tags(tags::Vector{LLVM.ConstantInt}, @nospecialize(tag), slots)
    callee = union_tag_call(tag, slots).called_operand
    layout = union_tags_layout(tags, slots[callee][2].layouts)
    layout === nothing && return nothing
    return UnionSlotAccess(layout, tag, tags)
end

function union_tested_access(domains, @nospecialize(value), @nospecialize(tag), targets::Vector{LLVM.ConstantInt}, slots)
    tags = union_tags_where!(domains, value, tag, targets)
    tags === nothing && return nothing
    return union_access_for_tags(tags, tag, slots)
end

# The test of a returned type index that is known to be `taken` where `condition` is, and that
# index: `condition` itself, or a part of it where Julia joins the test with another.
function decided_union_tag_test(@nospecialize(condition::LLVM.Value), taken::Bool, slots, depth::Int = 4)
    tag = union_tag_leaf(condition, slots)
    tag === nothing || return (condition, tag)
    joined = taken ? condition isa LLVM.AndInst : condition isa LLVM.OrInst
    joined && depth > 0 && condition.value_type == LLVM.Int1Type() || return nothing
    for part in condition.operands
        found = decided_union_tag_test(part, taken, slots, depth - 1)
        found === nothing || return found
    end
    return nothing
end

# The type test closest above `block`: walk up while each block has one predecessor, and
# return the member that the first branch or switch on a returned type index proves.
function guarded_union_access(block::LLVM.BasicBlock, slots, domains, predecessors)
    for _ in 1:32
        preds = conditioned_predecessors!(predecessors, block)
        length(preds) == 1 || return nothing
        above = preds[1]
        term = above.terminator
        if term isa LLVM.BrInst && LLVM.isconditional(term)
            condition = term.condition
            successors = LLVM.successors(term)
            if successors[1] != successors[2]
                taken = successors[1] == block
                decided = decided_union_tag_test(condition, taken, slots)
                if decided !== nothing
                    test, tag = decided
                    targets = LLVM.ConstantInt[LLVM.ConstantInt(LLVM.Int1Type(), taken)]
                    return union_tested_access(domains, test, tag, targets, slots)
                end
            end
        elseif term isa LLVM.SwitchInst
            switched = term.operands[1]
            tag = union_tag_leaf(switched, slots)
            if tag !== nothing
                values = LLVM.ConstantInt[]
                for (value, dest) in term.cases
                    dest == block && push!(values, value)
                end
                isempty(values) || return union_tested_access(domains, switched, tag, values, slots)
                term.default_dest == block || return nothing
                # The default destination: the indexes for which no case matches.
                cases = LLVM.ConstantInt[]
                for (value, _) in term.cases
                    push!(cases, value)
                end
                matching = union_tags_where!(domains, switched, tag, cases)
                domain = union_tag_domain!(domains, tag)
                (matching === nothing || domain === nothing) && return nothing
                tags = LLVM.ConstantInt[]
                for t in domain
                    t in matching || push!(tags, t)
                end
                return union_access_for_tags(tags, tag, slots)
            end
        end
        block = above
    end
    return nothing
end

# The values that the returned type index `tag` can have in `block`: those the call can return for
# which each branch and switch above, while each block has one predecessor, leads here.
function guarded_union_tags(block::LLVM.BasicBlock, @nospecialize(tag::LLVM.Value), domains, predecessors)
    domain = union_tag_domain!(domains, tag)
    domain === nothing && return nothing
    tags = copy(domain)
    for _ in 1:32
        preds = conditioned_predecessors!(predecessors, block)
        length(preds) == 1 || break
        term = preds[1].terminator
        conditional = term isa LLVM.BrInst && LLVM.isconditional(term)
        if conditional || term isa LLVM.SwitchInst
            tested = conditional ? term.condition : term.operands[1]
            kept = LLVM.ConstantInt[]
            for t in tags
                outcome = evaluate_union_tag(tested, tag, t)
                outcome isa LLVM.ConstantInt && !union_test_leads_to(term, outcome, block) && continue
                push!(kept, t)
            end
            tags = kept
        end
        block = preds[1]
    end
    return tags
end

function union_test_leads_to(term::LLVM.BrInst, outcome::LLVM.ConstantInt, block::LLVM.BasicBlock)
    return LLVM.successors(term)[convert(Bool, outcome) ? 1 : 2] == block
end

function union_test_leads_to(term::LLVM.SwitchInst, outcome::LLVM.ConstantInt, block::LLVM.BasicBlock)
    for (value, dest) in term.cases
        value == outcome && return dest == block
    end
    return term.default_dest == block
end

# The side that `pointer`, read in `block`, has for every type index that can lead there, if it is a
# select between a box and the slot, or a cast of one; `pointer` itself otherwise.
function decided_union_pointer!(builder, @nospecialize(pointer::LLVM.Value), block::LLVM.BasicBlock, slots, domains, predecessors, depth::Int = 8)
    depth == 0 && return pointer
    if pointer isa LLVM.BitCastInst || pointer isa LLVM.AddrSpaceCastInst || zero_offset_gep(pointer)
        source = pointer.operands[1]
        decided = decided_union_pointer!(builder, source, block, slots, domains, predecessors, depth - 1)
        decided == source && return pointer
        return pointer isa LLVM.AddrSpaceCastInst ? addrspacecast!(builder, decided, pointer.value_type) :
            bitcast!(builder, decided, pointer.value_type)
    elseif pointer isa LLVM.SelectInst
        condition = pointer.operands[1]
        tag = union_tag_leaf(condition, slots)
        tag === nothing && return pointer
        tags = guarded_union_tags(block, tag, domains, predecessors)
        (tags === nothing || isempty(tags)) && return pointer
        side = nothing
        for t in tags
            outcome = evaluate_union_tag(condition, tag, t)
            outcome isa LLVM.ConstantInt || return pointer
            current = convert(Bool, outcome)
            side === nothing || side == current || return pointer
            side = current
        end
        return decided_union_pointer!(builder, pointer.operands[side ? 2 : 3], block, slots, domains, predecessors, depth - 1)
    end
    return pointer
end

# Julia may return one member in a box and another in the slot, as for `isempty(x) && return 0`
# before a float: the box is that of the constant 0. The caller selects between the two before it
# tests the type. Where the test proves which of them a load reads, read that one alone. Returns
# how many loads changed.
function read_decided_union_pointers!(fn::LLVM.Function, slots, domains)
    loads = LLVM.LoadInst[]
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst && push!(loads, inst)
    end
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    changed = 0
    builder = IRBuilder()
    for load in loads
        position!(builder, LLVM.before(load))
        pointer = load.operands[1]
        decided = decided_union_pointer!(builder, pointer, load.parent, slots, domains, predecessors)
        decided == pointer && continue
        LLVM.API.LLVMSetOperand(load, 0, decided)
        changed += 1
    end
    dispose(builder)
    return changed
end

# The type indexes for which the value of `value` is used: where it reaches an arm of a
# select on a returned type index, only the indexes for which that select picks it, through
# casts, arithmetic with constants and further selects. `(true, _)` if some use takes it
# for every index; `nothing` if a select tests another value. `tag[]` is the index tested.
function selected_union_tags(@nospecialize(value::LLVM.Value), tag::Base.RefValue{Union{Nothing, LLVM.Value}}, slots, domains, budget::Base.RefValue{Int}, depth::Int = 6)
    depth == 0 && return nothing
    tags = LLVM.ConstantInt[]
    for use in value.uses
        budget[] -= 1
        budget[] >= 0 || return nothing
        user = use.user
        if user isa LLVM.SelectInst && user.operands[1] != value
            condition = user.operands[1]
            leaf = union_tag_leaf(condition, slots)
            leaf === nothing && return nothing
            tag[] === nothing && (tag[] = leaf)
            tag[] == leaf || return nothing
            on_true = user.operands[2] == value
            on_false = user.operands[3] == value
            picks = on_true && on_false ? union_tag_domain!(domains, leaf) :
                union_tags_where!(domains, condition, leaf, LLVM.ConstantInt[LLVM.ConstantInt(LLVM.Int1Type(), on_true)])
            picks === nothing && return nothing
            above = selected_union_tags(user, tag, slots, domains, budget, depth - 1)
            above === nothing && return nothing
            for t in picks
                above[1] || t in above[2] || continue
                t in tags || push!(tags, t)
            end
        elseif user isa LLVM.Instruction && (
                LLVM.API.LLVMIsACastInst(user) != C_NULL || union_constant_arithmetic(user, value)
            )
            above = selected_union_tags(user, tag, slots, domains, budget, depth - 1)
            above === nothing && return nothing
            above[1] && return above
            for t in above[2]
                t in tags || push!(tags, t)
            end
        else
            return (true, tags)
        end
    end
    return (false, tags)
end

# Arithmetic on `value` and constants only, which cannot trap whatever `value` is.
function union_constant_arithmetic(user::LLVM.Instruction, @nospecialize(value::LLVM.Value))
    nontrapping_arithmetic(user) || return false
    for operand in user.operands
        operand == value || operand isa LLVM.Constant || return false
    end
    return true
end

# For a load that no type test guards: the member proved by the selects on a returned type
# index that choose where its value is used.
function selected_union_access(load::LLVM.LoadInst, slots, domains)
    tag = Ref{Union{Nothing, LLVM.Value}}(nothing)
    selected = selected_union_tags(load, tag, slots, domains, Ref(32))
    selected === nothing && return nothing
    selected[1] && return nothing
    tag[] === nothing && return nothing
    return union_access_for_tags(selected[2], tag[], slots)
end

# `block` and the blocks that can follow it, or `nothing` if there are too many.
function blocks_after(block::LLVM.BasicBlock)
    after = Set{LLVM.BasicBlock}((block,))
    todo = LLVM.BasicBlock[block]
    while !isempty(todo)
        term = pop!(todo).terminator
        term isa LLVM.UnreachableInst && continue
        for succ in LLVM.successors(term)
            succ in after && continue
            length(after) < 256 || return nothing
            push!(after, succ)
            push!(todo, succ)
        end
    end
    return after
end

# Collect in `tags` the type indexes `ret` can return on a path through `block`, one of whose
# following blocks `after` it ends, entered from `entered` unless that is `nothing`. LLVM merges the
# indexes of several returns in PHIs, and the whole pairs of box and index too. Such a PHI
# takes an input if the path passes that edge after `block`, or may have passed it before.
function returned_union_tags!(tags::Vector{LLVM.ConstantInt}, ret::LLVM.RetInst, block::LLVM.BasicBlock, entered::Union{Nothing, LLVM.BasicBlock}, after::Set{LLVM.BasicBlock})::Bool
    isempty(ret.operands) && return false
    # Each value with whether it is the index, rather than the pair that holds it.
    todo = Tuple{LLVM.Value, Bool}[(ret.operands[1], false)]
    seen = Set{Tuple{LLVM.Value, Bool}}()
    while !isempty(todo)
        value, index = pop!(todo)
        (value, index) in seen && continue
        length(seen) < 64 || return false
        push!(seen, (value, index))
        if value isa LLVM.PHIInst
            merge = value.parent
            before = false
            if merge != block
                later = blocks_after(merge)
                later === nothing && return false
                before = block in later
            elseif entered === nothing
                before = true
            end
            for (input, pred) in value.incoming
                before || pred in after || (merge == block && pred == entered) || continue
                push!(todo, (input, index))
            end
        elseif value isa LLVM.SelectInst
            push!(todo, (value.operands[2], index), (value.operands[3], index))
        elseif index
            value isa LLVM.ConstantInt || return false
            value in tags || push!(tags, value)
        elseif value isa LLVM.InsertValueInst
            LLVM.API.LLVMGetNumIndices(value) == 1 || return false
            part = unsafe_load(LLVM.API.LLVMGetIndices(value))
            push!(todo, part == 1 ? (value.operands[2], true) : (value.operands[1], false))
        elseif value isa LLVM.ConstantStruct
            push!(todo, (value.operands[2], true))
        else
            return false
        end
    end
    return true
end

# In the function that returns the union: the type indexes it returns on the paths through
# `block`, entered from `entered` unless that is `nothing`. `nothing` if they are not known.
function returned_union_tags(block::LLVM.BasicBlock, entered::Union{Nothing, LLVM.BasicBlock} = nothing)
    after = blocks_after(block)
    after === nothing && return nothing
    tags = LLVM.ConstantInt[]
    for bb in after
        ret = bb.terminator
        ret isa LLVM.RetInst || continue
        returned_union_tags!(tags, ret, block, entered, after) || return nothing
    end
    return isempty(tags) ? nothing : tags
end

# In the function that returns the union: the layout of the type index it returns on every
# path that follows `block`.
function returned_union_layout(block::LLVM.BasicBlock, layouts)
    tags = returned_union_tags(block)
    return tags === nothing ? nothing : union_tags_layout(tags, layouts)
end

# The accesses of a slot: loads and stores through it, through casts and through a select
# between it and a box; the lifetime markers on it; the calls it is passed to as their
# slot. `false` if it has any other use.
struct UnionSlotUses
    accesses::Vector{LLVM.Instruction}
    markers::Vector{LLVM.CallInst}
    calls::Vector{LLVM.CallInst}
end

UnionSlotUses() = UnionSlotUses(LLVM.Instruction[], LLVM.CallInst[], LLVM.CallInst[])

# A `getelementptr` whose indices are all zero: the same address, as a cast.
function zero_offset_gep(@nospecialize(value::LLVM.Value))
    value isa LLVM.GetElementPtrInst || return false
    operands = value.operands
    for i in 2:length(operands)
        index = operands[i]
        index isa LLVM.ConstantInt && convert(Int, index) == 0 || return false
    end
    return true
end

function collect_union_slot_uses!(found::UnionSlotUses, @nospecialize(value::LLVM.Value), slots, depth::Int = 8)
    depth == 0 && return false
    for use in value.uses
        user = use.user
        if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst
            collect_union_slot_uses!(found, user, slots, depth - 1) || return false
        elseif zero_offset_gep(user)
            user.operands[1] == value || return false
            collect_union_slot_uses!(found, user, slots, depth - 1) || return false
        elseif user isa LLVM.SelectInst
            user.operands[1] == value && return false
            collect_union_slot_uses!(found, user, slots, depth - 1) || return false
        elseif user isa LLVM.LoadInst
            push!(found.accesses, user)
        elseif user isa LLVM.StoreInst
            user.operands[1] == value && return false
            push!(found.accesses, user)
        elseif user isa LLVM.CallInst
            callee = user.called_operand
            callee isa LLVM.Function || return false
            if startswith(LLVM.name(callee), "llvm.lifetime.")
                push!(found.markers, user)
            elseif haskey(slots, callee)
                index = slots[callee][1]
                arguments = LLVM.arguments(user)
                arguments[index] == value || return false
                for i in 1:length(arguments)
                    i == index || arguments[i] != value || return false
                end
                push!(found.calls, user)
            else
                return false
            end
        else
            return false
        end
    end
    return true
end

function union_access_type(access::LLVM.Instruction)
    return access isa LLVM.LoadInst ? access.value_type : (access.operands[1]).value_type
end

# The member each access of a slot belongs to, or `nothing` when one belongs to none.
# `layouts` are the returning function's, for its own slot parameter.
function union_slot_accesses(found::UnionSlotUses, slots, domains, predecessors, layouts)
    dl = nothing
    assigned = UnionSlotAccess[]
    for access in found.accesses
        block = LLVM.parent(access)
        member = guarded_union_access(block, slots, domains, predecessors)
        if member === nothing && access isa LLVM.LoadInst
            member = selected_union_access(access, slots, domains)
        end
        if member === nothing && layouts !== nothing && access isa LLVM.StoreInst
            layout = returned_union_layout(block, layouts)
            layout === nothing || (member = UnionSlotAccess(layout))
        end
        member === nothing && return nothing
        # An access of another size is not one member's payload: a copy of the whole slot.
        if dl === nothing
            dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(access))))
        end
        LLVM.storage_size(dl, union_access_type(access)) == LLVM.storage_size(dl, member.layout) || return nothing
        push!(assigned, member)
    end
    return assigned
end

# The offset of each layout in the widened slot, the first at 0, and the slot's size.
function union_slot_offsets(layouts_in_order, dl)
    offsets = Dict{LLVM.LLVMType, Int}()
    size = 0
    for layout in layouts_in_order
        layout === nothing && continue
        haskey(offsets, layout) && continue
        align = Int(LLVM.abi_alignment(dl, layout))
        size = cld(size, align) * align
        offsets[layout] = size
        size += Int(LLVM.storage_size(dl, layout))
    end
    return offsets, cld(size, 8) * 8
end

# Which side a select on `condition` takes for every type index the access runs with, or
# `nothing` if that depends on the index.
function union_select_side(@nospecialize(condition), member::UnionSlotAccess)
    member.tag === nothing && return nothing
    answer = nothing
    for t in member.tags
        value = evaluate_union_tag(condition, member.tag, t)
        value isa LLVM.ConstantInt || return nothing
        side = convert(Bool, value)
        answer === nothing || answer == side || return nothing
        answer = side
    end
    return answer
end

# `pointer`, cast from the slot `base` (directly, or on one side of a select), with the
# slot moved `offset` bytes in and each select that the access's type test decides
# replaced by its side. `pointer` itself if nothing changes; `nothing` if it does not
# reach `base`.
function place_union_slot_pointer!(builder, @nospecialize(pointer::LLVM.Value), @nospecialize(base::LLVM.Value), offset::Int, member::UnionSlotAccess, depth::Int = 8)
    depth == 0 && return nothing
    if pointer == base
        offset == 0 && return pointer
        T_int8 = LLVM.Int8Type()
        bytes = bitcast!(builder, pointer, LLVM.PointerType(T_int8, LLVM.addrspace(pointer.value_type)))
        moved = inbounds_gep!(builder, T_int8, bytes, LLVM.Value[LLVM.ConstantInt(Int64(offset))])
        return bitcast!(builder, moved, pointer.value_type)
    elseif pointer isa LLVM.BitCastInst || pointer isa LLVM.AddrSpaceCastInst || zero_offset_gep(pointer)
        source = pointer.operands[1]
        moved = place_union_slot_pointer!(builder, source, base, offset, member, depth - 1)
        moved === nothing && return nothing
        moved == source && return pointer
        return pointer isa LLVM.AddrSpaceCastInst ? addrspacecast!(builder, moved, pointer.value_type) :
            bitcast!(builder, moved, pointer.value_type)
    elseif pointer isa LLVM.SelectInst
        condition, a, b = pointer.operands[1], pointer.operands[2], pointer.operands[3]
        side = union_select_side(condition, member)
        if side !== nothing
            chosen = side ? a : b
            moved = place_union_slot_pointer!(builder, chosen, base, offset, member, depth - 1)
            return something(moved, chosen)
        end
        moved_a = place_union_slot_pointer!(builder, a, base, offset, member, depth - 1)
        moved_b = place_union_slot_pointer!(builder, b, base, offset, member, depth - 1)
        moved_a === nothing && moved_b === nothing && return nothing
        moved_a = something(moved_a, a)
        moved_b = something(moved_b, b)
        moved_a == a && moved_b == b && return pointer
        return select!(builder, condition, moved_a, moved_b)
    end
    return nothing
end

# LLVM may copy a member that is a float as the integer with its bits, which hides its type from
# the code that differentiates the copy. Give the value stored, or the value loaded, the type
# `layout` of the member. LLVM 18 and later also store a constant integer, such as the 1 a product
# starts from, as the float with its bits.
function type_union_slot_access!(builder::IRBuilder, access::LLVM.Instruction, @nospecialize(layout::LLVM.LLVMType))
    ty = union_access_type(access)
    (layout isa LLVM.FloatingPointType && ty isa LLVM.IntegerType) ||
        (layout isa LLVM.IntegerType && access isa LLVM.StoreInst && access.operands[1] isa LLVM.ConstantFP) || return nothing
    index = access isa LLVM.LoadInst ? 1 : 2
    pointer = access.operands[index]
    position!(builder, LLVM.before(access))
    pointer = bitcast!(builder, pointer, LLVM.PointerType(layout, LLVM.addrspace(pointer.value_type)))
    if access isa LLVM.LoadInst
        typed = load!(builder, layout, pointer)
        LLVM.replace_uses!(access, bitcast!(builder, typed, ty))
    else
        typed = store!(builder, bitcast!(builder, access.operands[1], layout), pointer)
    end
    LLVM.alignment!(typed, LLVM.alignment(access))
    for (kind, node) in LLVM.metadata(access)
        # What these say is about the integer.
        kind == LLVM.MDKind("enzyme_type") || kind == LLVM.MDKind("range") || (LLVM.metadata(typed)[kind] = node)
    end
    LLVM.erase!(access)
    return nothing
end

# Do so for the accesses of several slots, once each: an access may choose between two of them.
# All must be in place already.
function type_union_slot_accesses!(plans::Vector{Tuple{UnionSlotUses, Vector{UnionSlotAccess}}})
    typed = Set{LLVM.Instruction}()
    builder = IRBuilder()
    for (found, assigned) in plans, (access, member) in zip(found.accesses, assigned)
        access in typed && continue
        push!(typed, access)
        type_union_slot_access!(builder, access, member.layout)
    end
    dispose(builder)
    return nothing
end

function place_union_slot_accesses!(found::UnionSlotUses, assigned::Vector{UnionSlotAccess}, offsets, @nospecialize(base::LLVM.Value))
    builder = IRBuilder()
    for (access, member) in zip(found.accesses, assigned)
        index = access isa LLVM.LoadInst ? 1 : 2
        pointer = access.operands[index]
        position!(builder, LLVM.before(access))
        moved = place_union_slot_pointer!(builder, pointer, base, offsets[member.layout], member)
        moved === nothing && error("Enzyme: union slot access lost its slot")
        moved == pointer || LLVM.API.LLVMSetOperand(access, index - 1, moved)
    end
    dispose(builder)
    # A lifetime marker names the old size; removing it only drops an optimization hint.
    for marker in found.markers
        LLVM.API.LLVMInstructionEraseFromParent(marker)
    end
    return nothing
end

# A stack slot of `size` bytes in place of `slot`, keeping its uses.
function widen_union_stack_slot!(slot::LLVM.AllocaInst, size::Int)
    builder = IRBuilder()
    position!(builder, LLVM.before(slot))
    T_int8 = LLVM.Int8Type()
    wide = alloca!(builder, LLVM.ArrayType(T_int8, size))
    LLVM.alignment!(wide, max(Int(LLVM.alignment(slot)), 8))
    replacement = bitcast!(builder, wide, slot.value_type)
    dispose(builder)
    LLVM.replace_uses!(slot, replacement)
    LLVM.API.LLVMInstructionEraseFromParent(slot)
    return replacement
end

# The slot's size in its attributes: the one libEnzyme reads for the shadow slot of a
# batched call, and how many bytes may be dereferenced.
function set_union_slot_size!(attrs, size::Int)
    delete!(attrs, "enzymejl_sret_union_bytes")
    push!(attrs, StringAttribute("enzymejl_sret_union_bytes", string(size)))
    delete!(attrs, :dereferenceable)
    push!(attrs, EnumAttribute("dereferenceable", size))
    return nothing
end

function union_slot_planned(plans, slot::LLVM.AllocaInst)
    for plan in plans
        plan[1] == slot && return true
    end
    return false
end

function union_slot_filled_by(found::UnionSlotUses, fn::LLVM.Function)
    for call in found.calls
        call.called_operand == fn || return false
    end
    return true
end

# The value of the test `condition` of a returned type index when it is the same for every
# index the call can return, or `nothing`.
function constant_union_tag_test(condition::LLVM.Instruction, slots, domains)
    tag = union_tag_leaf(condition, slots)
    tag === nothing && return nothing
    domain = union_tag_domain!(domains, tag)
    domain === nothing && return nothing
    answer = nothing
    for t in domain
        value = evaluate_union_tag(condition, tag, t)
        value isa LLVM.ConstantInt || return nothing
        current = convert(Bool, value)
        answer === nothing || answer == current || return nothing
        answer = current
    end
    return answer
end

# A test of a returned type index that comes out the same for every index the call can
# return: Julia tests the box bit of a union whose members are all stored in the slot, and
# the arm that reads the box, never taken, reads it as each member's layout. Where the slot holds
# constant data but the box could be an object with a derivative, as far as activity analysis can
# tell, the select between the two would have mixed activity. Fold the test, with the selects on
# it, before Julia's selects are split into branches.
function fold_union_tag_tests!(fn::LLVM.Function, slots, domains)
    tests = Tuple{LLVM.Instruction, Bool}[]
    for bb in fn.blocks, inst in bb.instructions
        inst.value_type == LLVM.Int1Type() && select_condition_expression(inst) || continue
        answer = constant_union_tag_test(inst, slots, domains)
        answer === nothing || push!(tests, (inst, answer))
    end
    for (test, answer) in tests
        for use in collect(test.uses)
            user = use.user
            user isa LLVM.SelectInst && user.operands[1] == test || continue
            LLVM.replace_uses!(user, user.operands[answer ? 2 : 3])
            LLVM.API.LLVMInstructionEraseFromParent(user)
        end
        LLVM.replace_uses!(test, LLVM.ConstantInt(LLVM.Int1Type(), answer))
    end
    return length(tests)
end

# Julia compares the address of a returned union with null before it reads it. Once the fold above
# has left only the slot there, the answer is known, but LLVM does not look through the cast to
# Julia's address space for it, and the comparison would count as another use of the slot.
function fold_union_slot_null_tests!(fn::LLVM.Function)
    tests = Tuple{LLVM.ICmpInst, Bool}[]
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.ICmpInst || continue
        predicate = LLVM.API.LLVMGetICmpPredicate(inst)
        predicate == LLVM.API.LLVMIntEQ || predicate == LLVM.API.LLVMIntNE || continue
        a, b = inst.operands
        a isa LLVM.PointerNull && ((a, b) = (b, a))
        b isa LLVM.PointerNull && pointer_cast_source(a) isa LLVM.AllocaInst || continue
        push!(tests, (inst, predicate == LLVM.API.LLVMIntNE))
    end
    for (test, answer) in tests
        LLVM.replace_uses!(test, LLVM.ConstantInt(LLVM.Int1Type(), answer))
        LLVM.erase!(test)
    end
    return length(tests)
end

# The one value that every input of `phi` is: a constant, or a stack slot behind casts.
function single_phi_source(phi::LLVM.PHIInst)
    found = nothing
    for (input, _) in phi.incoming
        source = pointer_cast_source(input)
        source isa LLVM.ConstantInt || source isa LLVM.AllocaInst || return nothing
        found === nothing || found == source || return nothing
        found = source
    end
    return found
end

# Where LLVM copied a call onto several paths that meet again, the slot's address and the offset
# into it are PHIs there. Once the folds above have left only the slot on each path, they are that
# slot and 0. Returns how many PHIs were replaced.
function merge_union_slot_addresses!(fn::LLVM.Function)
    phis = LLVM.PHIInst[]
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.PHIInst && push!(phis, inst)
    end
    merged = 0
    builder = IRBuilder()
    for phi in phis
        source = single_phi_source(phi)
        source === nothing && continue
        if source isa LLVM.AllocaInst
            position!(builder, LLVM.before(LLVM.Instruction(LLVM.API.LLVMGetNextInstruction(source))))
            source = LLVM.addrspace(source.value_type) == LLVM.addrspace(phi.value_type) ?
                bitcast!(builder, source, phi.value_type) : addrspacecast!(builder, source, phi.value_type)
        end
        LLVM.replace_uses!(phi, source)
        LLVM.API.LLVMInstructionEraseFromParent(phi)
        merged += 1
    end
    dispose(builder)
    return merged
end

# A stack slot of one function, not passed to a call, whose accesses each belong to one
# member by a test of a returned type index: a copy of a union's payload made after the call.
function split_union_stack_slot!(slot::LLVM.AllocaInst, slots, domains, dl)
    found = UnionSlotUses()
    collect_union_slot_uses!(found, slot, slots) || return false
    isempty(found.calls) || return false
    length(found.accesses) >= 2 || return false
    first_type = union_access_type(found.accesses[1])
    mixed = false
    for access in found.accesses
        mixed |= union_access_type(access) != first_type
    end
    mixed || return false
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    assigned = union_slot_accesses(found, slots, domains, predecessors, nothing)
    assigned === nothing && return false
    layouts = LLVM.LLVMType[]
    for member in assigned
        push!(layouts, member.layout)
    end
    offsets, size = union_slot_offsets(layouts, dl)
    length(offsets) >= 2 || return false
    base = widen_union_stack_slot!(slot, size)
    place_union_slot_accesses!(found, assigned, offsets, base)
    type_union_slot_accesses!([(found, assigned)])
    return true
end

"""
    split_union_payload_slots!(mod::LLVM.Module, enzyme_ctx) -> Int

Give each member layout of an unboxed union its own place in the slot that holds its
payload, in the function that returns the union and in each caller, after copying a
member that function returns boxed into the slot. Returns the number of slots and return
edges changed.
"""
function split_union_payload_slots!(mod::LLVM.Module, enzyme_ctx)
    unions = union_returning_functions(mod)
    isempty(unions) && return 0
    slots = union_slot_functions(mod)
    dl = LLVM.datalayout(mod)
    changed = 0
    for (fn, (index, members)) in slots
        union_slot_callers_direct(fn, index) || continue
        changed += unbox_union_returns!(fn, index, members, enzyme_ctx)
        changed += forward_union_stages!(fn)
    end
    domains = Dict{LLVM.Value, Union{Nothing, Vector{LLVM.ConstantInt}}}()
    folded = 0
    for fn in mod.functions
        isempty(fn.blocks) && continue
        folded += fold_union_tag_tests!(fn, unions, domains)
        folded += fold_union_slot_null_tests!(fn)
    end
    if folded != 0
        run!(SimplifyCFGPass(), mod)
        # SimplifyCFG may erase a type index whose domain is cached under its address.
        empty!(domains)
    end
    changed += folded
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed += test_returned_tags_alone!(fn, slots, domains)
        isempty(slots) && continue
        changed += merge_union_slot_addresses!(fn)
        changed += read_decided_union_pointers!(fn, slots, domains)
    end
    for (fn, (index, members)) in slots
        union_slot_callers_direct(fn, index) || continue
        # Every call passes a stack slot of its own, filled only by calls to `fn`, whose
        # accesses each belong to one member.
        plans = Tuple{LLVM.AllocaInst, UnionSlotUses, Vector{UnionSlotAccess}}[]
        usable = true
        for use in fn.uses
            slot = pointer_cast_source(LLVM.arguments(use.user)[index])::LLVM.AllocaInst
            union_slot_planned(plans, slot) && continue
            found = UnionSlotUses()
            predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
            assigned = collect_union_slot_uses!(found, slot, slots) ?
                union_slot_accesses(found, slots, domains, predecessors, nothing) : nothing
            if assigned === nothing || !union_slot_filled_by(found, fn)
                usable = false
                break
            end
            push!(plans, (slot, found, assigned))
        end
        usable && !isempty(plans) || continue
        parameter = LLVM.parameters(fn)[index]
        changed += join_constant_slot_stores!(fn, parameter, members)
        changed += unmerge_union_slot_stores!(fn, parameter, members, slots)
        found = UnionSlotUses()
        predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
        collect_union_slot_uses!(found, parameter, slots) || continue
        isempty(found.calls) || continue
        assigned = union_slot_accesses(found, slots, domains, predecessors, members.layouts)
        assigned === nothing && continue
        offsets, size = union_slot_offsets(members.layouts, dl)
        place_union_slot_accesses!(found, assigned, offsets, parameter)
        placed = [(found, assigned)]
        set_union_slot_size!(fn.parameter_attributes[index], size)
        for (slot, slot_uses, slot_assigned) in plans
            base = widen_union_stack_slot!(slot, size)
            place_union_slot_accesses!(slot_uses, slot_assigned, offsets, base)
            push!(placed, (slot_uses, slot_assigned))
            for call in slot_uses.calls
                set_union_slot_size!(call.argument_attributes[index], size)
            end
        end
        type_union_slot_accesses!(placed)
        changed += 1 + length(plans)
    end
    for fn in mod.functions
        isempty(fn.blocks) && continue
        stack = LLVM.AllocaInst[]
        for bb in fn.blocks, inst in bb.instructions
            inst isa LLVM.AllocaInst && push!(stack, inst)
        end
        for slot in stack
            changed += split_union_stack_slot!(slot, slots, domains, dl)
        end
    end
    changed == 0 || run!(DCEPass(), mod)
    return changed
end
