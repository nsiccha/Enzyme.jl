# Julia keeps each variable that a `catch` may use in a stack slot, and every access to the slot is
# volatile: LLVM does not see how the program gets from a throw to the `catch`. So LLVM removes none of
# these accesses, also where nothing uses what they read. A struct is copied as a whole, with the fields
# that nothing uses. From Julia 1.12 on, its slot also holds the address of each array a second time, and
# the program reads the arrays through other slots. With the `try` in a loop, such a field is copied from
# slot to slot and round the loop, and no instruction shows what type it has. Reverse raised
# `EnzymeNoTypeError` or `EnzymeInternalError` for it. The pass below removes what is only copied.

# The stack slots of a function that only loads and stores at known places use, and what of them is
# read for more than a copy.
struct TrySlots
    dl::LLVM.DataLayout
    # The slot of each load and store, and the bytes of it that they read or write. Also of each call that
    # checks the derivative of a slot after an exception: see `LOST_UPDATE_CHECK`.
    places::Dict{LLVM.Instruction, Tuple{LLVM.AllocaInst, UnitRange{Int}}}
    stores::Dict{LLVM.AllocaInst, Vector{LLVM.StoreInst}}
    # A memset is a write too, even though it carries no derivative.
    zeroed::Set{LLVM.AllocaInst}
    read::Dict{LLVM.AllocaInst, BitSet}
    # The bytes of each value that are used for more than a copy, and those whose sources are not known yet.
    needed::Dict{LLVM.Instruction, BitSet}
    todo::Vector{Tuple{LLVM.Instruction, BitSet}}
end

function TrySlots(f::LLVM.Function)
    # Typed: converting an untyped `Dict()` calls methods that any package can extend, and Julia then
    # discards the compiled code of everything that calls this.
    slots = TrySlots(
        LLVM.datalayout(f.parent),
        Dict{LLVM.Instruction, Tuple{LLVM.AllocaInst, UnitRange{Int}}}(),
        Dict{LLVM.AllocaInst, Vector{LLVM.StoreInst}}(),
        Set{LLVM.AllocaInst}(),
        Dict{LLVM.AllocaInst, BitSet}(),
        Dict{LLVM.Instruction, BitSet}(),
        Tuple{LLVM.Instruction, BitSet}[],
    )
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.AllocaInst) && add_slot!(slots, inst)
    end
    return slots
end

slot_bytes(dl::LLVM.DataLayout, at::Int, @nospecialize(T::LLVM.LLVMType))::UnitRange{Int} =
    at:(at + Int(LLVM.storage_size(dl, T)) - 1)

# Add `slot` and its loads and stores, unless other code may use it.
function add_slot!(slots::TrySlots, slot::LLVM.AllocaInst)::Nothing
    found = Tuple{LLVM.Instruction, UnitRange{Int}}[]
    todo = Tuple{LLVM.Instruction, Int}[(slot, 0)]
    while !isempty(todo)
        ptr, at = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst)
                push!(todo, (user, at))
            elseif isa(user, LLVM.GetElementPtrInst)
                step = gep_offset(slots.dl, user)
                step !== nothing && step[2] == 0 || return nothing
                push!(todo, (user, at + step[1]))
            elseif isa(user, LLVM.LoadInst) && !LLVM.isatomic(user)
                push!(found, (user, slot_bytes(slots.dl, at, user.value_type)))
            elseif isa(user, LLVM.StoreInst) && !LLVM.isatomic(user) && user.operands[1] != ptr
                push!(found, (user, slot_bytes(slots.dl, at, user.operands[1].value_type)))
            elseif called_function_name(user) == LOST_UPDATE_CHECK && length(user.arguments) == 2
                push!(found, (user, slot_bytes(slots.dl, at, user.arguments[2].value_type)))
            elseif isa(user, LLVM.CallInst) && ignores_frame(user, ptr)
                startswith(called_function_name(user), "llvm.memset.") && push!(slots.zeroed, slot)
            else
                return nothing
            end
        end
    end
    slots.stores[slot] = LLVM.StoreInst[]
    slots.read[slot] = BitSet()
    for (inst, bytes) in found
        slots.places[inst] = (slot, bytes)
        isa(inst, LLVM.StoreInst) && push!(slots.stores[slot], inst)
    end
    return nothing
end

# Whether `inst` only passes on what it is given.
passes_on(@nospecialize(inst::LLVM.Instruction))::Bool =
    isa(inst, LLVM.PHIInst) || isa(inst, LLVM.ExtractValueInst) || isa(inst, LLVM.InsertValueInst) ||
    isa(inst, LLVM.BitCastInst) && !isa(inst.value_type, LLVM.PointerType)

all_bytes(slots::TrySlots, @nospecialize(val::LLVM.Value))::BitSet = BitSet(slot_bytes(slots.dl, 0, val.value_type))

function moved(bytes::BitSet, by::Int)::BitSet
    at = BitSet()
    for byte in bytes
        push!(at, byte + by)
    end
    return at
end

# The bytes `bytes` of `val` are used for more than a copy.
function need!(slots::TrySlots, @nospecialize(val::LLVM.Value), bytes::BitSet)::Nothing
    !isempty(bytes) && isa(val, LLVM.Instruction) && (passes_on(val) || haskey(slots.places, val)) || return nothing
    needed = get!(BitSet, slots.needed, val)
    new = setdiff(bytes, needed)
    isempty(new) && return nothing
    union!(needed, new)
    push!(slots.todo, (val, new))
    return nothing
end

# The bytes of its record that `inst`, an `extractvalue` or `insertvalue`, takes or sets.
function member_bytes(slots::TrySlots, inst::Union{LLVM.ExtractValueInst, LLVM.InsertValueInst})::UnitRange{Int}
    offset, T = member_offset(slots.dl, inst.operands[1].value_type, value_indices(inst))
    return slot_bytes(slots.dl, offset, T)
end

# Follow every value used for more than a copy back to the slots it was read from.
function find_reads!(slots::TrySlots, f::LLVM.Function)::Nothing
    for bb in f.blocks, inst in bb.instructions
        (passes_on(inst) || haskey(slots.places, inst)) && continue
        for op in inst.operands
            isa(op, LLVM.Instruction) && (passes_on(op) || haskey(slots.places, op)) || continue
            need!(slots, op, all_bytes(slots, op))
        end
    end
    while !isempty(slots.todo)
        val, bytes = pop!(slots.todo)
        if isa(val, LLVM.LoadInst)
            slot, place = slots.places[val]
            read = moved(bytes, first(place))
            union!(slots.read[slot], read)
            for store in slots.stores[slot]
                from = last(slots.places[store])
                need!(slots, store.operands[1], moved(intersect(read, from), -first(from)))
            end
        elseif isa(val, LLVM.ExtractValueInst)
            need!(slots, val.operands[1], moved(bytes, first(member_bytes(slots, val))))
        elseif isa(val, LLVM.InsertValueInst)
            member = member_bytes(slots, val)
            need!(slots, val.operands[2], moved(intersect(bytes, member), -first(member)))
            need!(slots, val.operands[1], setdiff(bytes, member))
        elseif isa(val, LLVM.PHIInst)
            for (from, _) in val.incoming
                need!(slots, from, bytes)
            end
        else
            need!(slots, val.operands[1], bytes)
        end
    end
    return nothing
end

# The path, type and bytes of each number and address in a value of type `T`.
function record_leaves!(leaves, dl::LLVM.DataLayout, path::Vector{Cuint}, at::Int, @nospecialize(T::LLVM.LLVMType))
    if isa(T, LLVM.StructType) || isa(T, LLVM.ArrayType)
        for i in 1:(isa(T, LLVM.StructType) ? length(T.elements) : Int(T.length))
            offset, member = member_offset(dl, T, Cuint[i - 1])
            push!(path, i - 1)
            record_leaves!(leaves, dl, path, at + offset, member)
            pop!(path)
        end
    else
        push!(leaves, (copy(path), T, slot_bytes(dl, at, T)))
    end
    return leaves
end

record_leaves(dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType)) =
    record_leaves!(Tuple{Vector{Cuint}, LLVM.LLVMType, UnitRange{Int}}[], dl, Cuint[], 0, T)

# Where a slot has bytes that nothing reads, load only the members of `load` that are needed.
function load_needed_members!(slots::TrySlots, load::LLVM.LoadInst)::Nothing
    slot, place = slots.places[load]
    needed = slots.needed[load]
    issubset(place, slots.read[slot]) && return nothing
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(load))
    whole = false
    for user in LLVM.Instruction[u.user for u in load.uses]
        if !isa(user, LLVM.ExtractValueInst)
            whole = true
        elseif haskey(slots.needed, user)
            member = load_record_field!(B, slots.dl, load, value_indices(user), user.value_type)
            for key in ("enzyme_type", "enzyme_truetype", "enzyme_active")
                haskey(user.metadata, key) && (member.metadata[key] = user.metadata[key])
            end
            replace_uses!(user, member)
            delete!(slots.needed, user)
        end
    end
    if whole
        record = LLVM.UndefValue(load.value_type)
        for (path, T, bytes) in record_leaves(slots.dl, load.value_type)
            isdisjoint(needed, bytes) && continue
            record = insert_value!(B, record, load_record_field!(B, slots.dl, load, path, T), path)
            slots.needed[record] = needed
        end
        replace_uses!(load, record)
    end
    delete!(slots.needed, load)
    dispose(B)
    return nothing
end

# Store only the members of a record that something reads from the slot.
function store_read_members!(slots::TrySlots, store::LLVM.StoreInst)::Nothing
    slot, place = slots.places[store]
    record, ptr = store.operands
    leaves = record_leaves(slots.dl, record.value_type)
    read = moved(intersect(slots.read[slot], place), -first(place))
    kept = 0
    for (_, _, bytes) in leaves
        kept += !isdisjoint(read, bytes)
    end
    kept == length(leaves) && return nothing
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(store))
    align = Int(LLVM.alignment(store))
    for (path, _, bytes) in leaves
        isdisjoint(read, bytes) && continue
        member = extract_value!(B, record, path)
        isa(member, LLVM.Instruction) && (slots.needed[member] = all_bytes(slots, member))
        indices = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), i) for i in pushfirst!(path, 0)]
        part = store!(B, member, inbounds_gep!(B, record.value_type, ptr, indices))
        part.volatile = store.volatile
        align != 0 && LLVM.alignment!(part, first(bytes) == 0 ? align : gcd(align, first(bytes)))
        for key in ("tbaa", "alias.scope", "noalias")
            haskey(store.metadata, key) && (part.metadata[key] = store.metadata[key])
        end
    end
    dispose(B)
    LLVM.erase!(store)
    isa(record, LLVM.LoadInst) && !haskey(slots.places, record) && load_used_members!(slots, record)
    return nothing
end

# If only some members of the record `load` are left in use, load each of them alone. No
# single type fits a record of an address and a number that LLVM loads as two integers, and libEnzyme cannot
# remove the shadow of a whole record that is loaded for a number alone.
function load_used_members!(slots::TrySlots, load::LLVM.LoadInst)::Nothing
    LLVM.isatomic(load) && return nothing
    users = LLVM.Instruction[u.user for u in load.uses]
    for user in users
        isa(user, LLVM.ExtractValueInst) || return nothing
    end
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(load))
    for user in users
        member = load_record_field!(B, slots.dl, load, value_indices(user), user.value_type)
        for key in ("enzyme_type", "enzyme_truetype", "enzyme_active")
            haskey(user.metadata, key) && (member.metadata[key] = user.metadata[key])
        end
        replace_uses!(user, member)
        delete!(slots.needed, user)
        LLVM.erase!(user)
    end
    dispose(B)
    LLVM.erase!(load)
    return nothing
end

"""
    remove_unread_try_slots!(mod::LLVM.Module, reverse::Bool)::Nothing

In each function with a `try`, remove the stores into stack slots, and the parts of them, that the
function only copies to other slots.
"""
function remove_unread_try_slots!(mod::LLVM.Module, reverse::Bool)::Nothing
    entries = handler_entries(mod)
    isempty(entries) && return nothing
    seen = Set{LLVM.Function}()
    for entry in entries
        f = entry.parent.parent
        f in seen && continue
        push!(seen, f)
        remove_unread_slots!(f, reverse)
    end
    return nothing
end

# Julia saves even an unchanged reference for a catch. When the only use of
# the saved array is to overwrite an element with a constant, activity
# analysis can discard the shadow of the slot. Reverse then leaves the old
# element's adjoint in place, or sees different activities on the two paths.
#
# Look for a single store of a reference, apart from initialisation and
# clears of exactly the same bytes. In particular, do not forward a reference
# if the try can assign another object to the variable.
function saved_reference(slots::TrySlots, stores::Vector{LLVM.StoreInst})::Union{Nothing, LLVM.StoreInst}
    isempty(stores) && return nothing
    bytes = last(slots.places[first(stores)])
    source = nothing
    for store in stores
        last(slots.places[store]) == bytes || return nothing
        value = store.operands[1]
        isa(value, LLVM.Constant) && LLVM.isnull(value) && continue
        source === nothing && store.volatile && value.value_type == object_type() || return nothing
        source = store
    end
    return source
end

# Whether `value` may be an object that this function made. LLVM takes such an object to stay as it is until other
# code can reach it, and the call that throws is not on LLVM's path to the `catch`. A read there of the reference
# itself then gives the length and the elements from before the `try`, also if the `catch` or the call changed them
# through the error. A reference in a stack slot, such as in a returned struct, counts too: LLVM can turn a load of it
# into the object. What an argument or any other loaded reference leads to can change in any call, such as the one that
# enters the `try`, and a volatile load hides which object it gives.
function may_be_made_here(@nospecialize(value::LLVM.Value))::Bool
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[value]
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        if isa(val, LLVM.PHIInst)
            for (from, _) in val.incoming
                push!(todo, from)
            end
        elseif isa(val, LLVM.SelectInst)
            push!(todo, val.operands[2], val.operands[3])
        elseif isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.ExtractValueInst)
            push!(todo, val.operands[1])
        elseif isa(val, LLVM.LoadInst)
            val.volatile || !isa(first(constant_field_pointer(val.operands[1])), LLVM.AllocaInst) || return true
        elseif !(isa(val, LLVM.Argument) || isa(val, LLVM.Constant))
            return true
        end
    end
    return false
end

# Take out of `stores` one that no other one in there dominates.
function take_first_store!(stores::Vector{LLVM.StoreInst}, tree::LLVM.DomTree)::LLVM.StoreInst
    first_store = stores[1]
    for store in stores
        store != first_store && instruction_dominates(tree, store, first_store) && (first_store = store)
    end
    return popat!(stores, findfirst(==(first_store), stores)::Int)
end

# Read the reference that `store` saves in `slot` back once, right after the store, and use it from there on in place of
# the stored one. The reloads for the `catch` then give the same reference as every other use, and LLVM still does not
# know which object it is (`may_be_made_here`). `nothing` if no reload of it has a use.
function read_saved_reference!(
        slots::TrySlots, tree::LLVM.DomTree, slot::LLVM.AllocaInst, store::LLVM.StoreInst,
    )::Union{Nothing, LLVM.LoadInst}
    bytes = last(slots.places[store])
    reloaded = false
    for (load, (from, at)) in slots.places
        isa(load, LLVM.LoadInst) && from == slot && at == bytes && load.volatile || continue
        load.value_type == object_type() && !isempty(load.uses) && instruction_dominates(tree, store, load) || continue
        reloaded = true
        break
    end
    reloaded || return nothing
    value = store.operands[1]
    users = LLVM.Instruction[use.user for use in value.uses]
    early = @dispose builder = LLVM.IRBuilder() begin
        position!(builder, LLVM.after(store))
        load!(builder, value.value_type, store.operands[2])
    end
    early.volatile = true
    LLVM.alignment!(early, LLVM.alignment(store))
    slots.places[early] = (slot, bytes)
    for user in users
        user == store && continue
        if isa(user, LLVM.PHIInst)
            for (i, (from, block)) in enumerate(collect(user.incoming))
                from == value && instruction_dominates(tree, early, block.terminator) && (user.operands[i] = early)
            end
        elseif instruction_dominates(tree, early, user)
            for i in eachindex(user.operands)
                user.operands[i] == value && (user.operands[i] = early)
            end
        end
    end
    return early
end

# If both exits pass on the same reference, Reverse must see the same
# activity on both sides of the phi. Leave other nullable loads alone.
# In particular, adding a select to a direct read from a saved root in a
# nested catch can make type analysis fail to converge (ts_around).
function rejoins_reference(load::LLVM.LoadInst, @nospecialize(value::LLVM.Value))::Bool
    isempty(load.uses) && return false
    for use in load.uses
        phi = use.user
        isa(phi, LLVM.PHIInst) && length(phi.operands) == 2 && value in phi.operands || return false
    end
    return true
end

function forward_try_references!(slots::TrySlots, f::LLVM.Function)::Nothing
    saved = Dict{LLVM.AllocaInst, Tuple{LLVM.StoreInst, Bool}}()
    @dispose tree = LLVM.DomTree(f) begin
        for (slot, stores) in slots.stores
            slot in slots.zeroed && continue
            store = saved_reference(slots, stores)
            store === nothing && continue
            cleared = false
            for other in stores
                other == store && continue
                other.parent == first(f.blocks) && instruction_dominates(tree, other, store) && continue
                cleared = true
                break
            end
            saved[slot] = (store, cleared)
        end
        isempty(saved) && return nothing
        references = Dict{LLVM.AllocaInst, LLVM.Value}()
        # From the first store on: if two variables hold the same array, the second one then saves what the first one
        # gave, and both use the same read.
        stores = LLVM.StoreInst[first(entry) for entry in values(saved)]
        while !isempty(stores)
            store = take_first_store!(stores, tree)
            may_be_made_here(store.operands[1]) || continue
            slot = first(slots.places[store])
            early = read_saved_reference!(slots, tree, slot, store)
            early === nothing || (references[slot] = early)
        end
        for (load, (slot, bytes)) in slots.places
            isa(load, LLVM.LoadInst) && load.volatile && load.value_type == object_type() || continue
            haskey(saved, slot) || continue
            store, cleared = saved[slot]
            # This includes the path straight from entering the handler to
            # its catch, even when the try itself is in a loop.
            last(slots.places[store]) == bytes && instruction_dominates(tree, store, load) || continue
            value = get(references, slot, store.operands[1])
            load == value && continue
            if cleared && !haskey(load.metadata, "nonnull")
                rejoins_reference(load, value) || continue
                # Julia 1.13 clears the slot on both exits. Keep the actual
                # load for the null test, since LLVM cannot see a throw's edge.
                @dispose builder = LLVM.IRBuilder() begin
                    position!(builder, LLVM.after(load))
                    test = icmp!(builder, LLVM.IntPredicate.EQ, load, no_object())
                    chosen = select!(builder, test, no_object(), value)
                    replace_uses!(load, chosen)
                    test.operands[1] = load
                end
            else
                replace_uses!(load, value)
            end
        end
    end
    return nothing
end

function remove_unread_slots!(f::LLVM.Function, reverse::Bool)::Nothing
    slots = TrySlots(f)
    # Forward keeps the implicit edge from a throwing call to its catch.
    # Without the volatile reload, LLVM can fold a read in the catch to
    # the value a mutable object held before the try.
    reverse && forward_try_references!(slots, f)
    find_reads!(slots, f)
    unread = LLVM.Instruction[]
    for bb in f.blocks, inst in collect(bb.instructions)
        if isa(inst, LLVM.StoreInst) && haskey(slots.places, inst)
            slot, place = slots.places[inst]
            isdisjoint(slots.read[slot], place) ? push!(unread, inst) : store_read_members!(slots, inst)
        elseif isa(inst, LLVM.CallInst) && haskey(slots.places, inst)
            # What nothing reads has no derivative.
            slot, place = slots.places[inst]
            isdisjoint(slots.read[slot], place) && push!(unread, inst)
        elseif isa(inst, LLVM.LoadInst) && haskey(slots.needed, inst)
            load_needed_members!(slots, inst)
        end
    end
    for bb in f.blocks, inst in bb.instructions
        (passes_on(inst) || isa(inst, LLVM.LoadInst) && haskey(slots.places, inst)) || continue
        needed = get(slots.needed, inst, nothing)
        if needed === nothing || isa(inst, LLVM.InsertValueInst) && isdisjoint(needed, member_bytes(slots, inst))
            push!(unread, inst)
        end
    end
    # They may use each other round a loop.
    for inst in unread
        isempty(inst.uses) && continue
        # The rest of a record is needed where only one member of it is not.
        replace_uses!(inst, haskey(slots.needed, inst) ? inst.operands[1] : LLVM.UndefValue(inst.value_type))
    end
    # The records that lose a use here.
    left = Set{LLVM.LoadInst}()
    for inst in unread
        if isa(inst, LLVM.ExtractValueInst) || isa(inst, LLVM.StoreInst)
            record = inst.operands[1]
            isa(record, LLVM.LoadInst) && (haskey(slots.needed, record) || !haskey(slots.places, record)) && push!(left, record)
        end
        LLVM.erase!(inst)
    end
    isempty(left) && return nothing
    for bb in f.blocks, inst in collect(bb.instructions)
        isa(inst, LLVM.LoadInst) && inst in left && load_used_members!(slots, inst)
    end
    return nothing
end
