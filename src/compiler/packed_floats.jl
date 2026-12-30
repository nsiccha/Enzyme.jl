# LLVM copies neighbouring fields of a struct as one integer, such as a `Float16` and a `Float32` in an `i64`. libEnzyme gives an
# integer a single number type, and ends the process if it holds numbers of two types (`TypeResults::addingType`).
# `split_packed_floats!` cuts such an integer into its numbers. The Julia layout of the memory, which `loadstore_entries` has put
# at the load or store, says where they are. The program does the same as before: the pass only goes by the bytes.

# The `size` bytes from `offset` of an integer: a number, or an integer for what lies between the numbers.
struct PackedPart
    offset::Int
    size::Int
    type::LLVM.LLVMType
end

struct PackedFloats
    builder::IRBuilder
    # The loads, PHIs, selects, freezes and truncations to cut, in the order in which they were found.
    order::Vector{LLVM.Instruction}
    layouts::Dict{LLVM.Value, Vector{PackedPart}}
    parts::Dict{LLVM.Value, Vector{LLVM.Value}}
end

const PackedMerge = Union{LLVM.PHIInst, LLVM.SelectInst, LLVM.FreezeInst}
const PlainAccess = Union{LLVM.LoadInst, LLVM.StoreInst}

is_plain_access(inst::PlainAccess)::Bool =
    LLVM.API.LLVMGetVolatile(inst) == 0 && LLVM.API.LLVMGetOrdering(inst) == LLVM.API.LLVMAtomicOrderingNotAtomic

# The number of bytes of the integer `val`, or 0 for another type or width.
function integer_bytes(@nospecialize(val::LLVM.Value))::Int
    ty = val.value_type
    return ty isa LLVM.IntegerType && LLVM.width(ty) % 8 == 0 ? Int(LLVM.width(ty)) ÷ 8 : 0
end

# Add integers for the bytes from `at` to before `stop`.
function push_integer_parts!(layout::Vector{PackedPart}, at::Int, stop::Int)::Nothing
    while at < stop
        size = min(prevpow(2, stop - at), at == 0 ? 8 : 1 << trailing_zeros(at))
        push!(layout, PackedPart(at, size, LLVM.IntType(8 * size)))
        at += size
    end
    return nothing
end

# The parts of the integer that `inst` loads or stores, if that holds numbers of several types.
function packed_layout(inst::PlainAccess, bytes::Int)::Union{Nothing, Vector{PackedPart}}
    haskey(inst.metadata, "enzyme_truetype") || return nothing
    types = inst.metadata["enzyme_truetype"]
    types isa LLVM.MDNode || return nothing
    entries = types.operands
    numbers = PackedPart[]
    for i in 1:2:(length(entries) - 1)
        name = convert(String, entries[i]::LLVM.MDString)
        name == "Pointer" && return nothing
        T, size = name == "Float@half" ? (LLVM.HalfType(), 2) : name == "Float@bf16" ? (LLVM.BFloatType(), 2) :
            name == "Float@float" ? (LLVM.FloatType(), 4) : name == "Float@double" ? (LLVM.DoubleType(), 8) : continue
        push!(numbers, PackedPart(convert(Int, LLVM.Value(entries[i + 1])::LLVM.ConstantInt), size, T))
    end
    sort!(numbers; by = Base.Fix2(getfield, :offset))
    layout, at, mixed = PackedPart[], 0, false
    for number in numbers
        # The access begins or ends inside a number, or the numbers overlap.
        at <= number.offset && number.offset % number.size == 0 && number.offset + number.size <= bytes || return nothing
        push_integer_parts!(layout, at, number.offset)
        push!(layout, number)
        at = number.offset + number.size
        mixed |= number.type != numbers[1].type
    end
    mixed || return nothing
    push_integer_parts!(layout, at, bytes)
    return layout
end

# Whether `entries` are numbers of several types.
function has_several_float_types(entries::Vector{Tuple{API.CConcreteType, Int}})::Bool
    first = API.DT_Unknown
    for (type, _) in entries
        type in (API.DT_Half, API.DT_BFloat16, API.DT_Float, API.DT_Double) || continue
        first == API.DT_Unknown && (first = type)
        type == first || return true
    end
    return false
end

# Where in an element of `size` bytes the byte offset `val` ends, or `nothing` if that is not known or not always the same place.
# `known` has the places of the PHIs above `val`, `nothing` for one whose first place is still looked for.
function place_in_element(@nospecialize(val::LLVM.Value), size::Int, known::Dict{LLVM.PHIInst, Union{Nothing, Int}})::Union{Nothing, Int}
    val isa LLVM.ConstantInt && return mod(convert(Int, val), size)
    val isa LLVM.Instruction || return nothing
    # The data pointer of a vector or `MemoryRef` is the address of an element (`data_distance!`).
    haskey(val.metadata, DATA_DISTANCE) && return 0
    if val isa LLVM.AddInst || val isa LLVM.SubInst || val isa LLVM.SelectInst
        a = place_in_element(val.operands[end - 1], size, known)
        a === nothing && return nothing
        b = place_in_element(val.operands[end], size, known)
        b === nothing && return nothing
        val isa LLVM.SelectInst && return a == b ? a : nothing
        return mod(val isa LLVM.AddInst ? a + b : a - b, size)
    elseif val isa LLVM.PHIInst
        haskey(known, val) && return known[val]
        known[val] = place = nothing
        for (value, _) in val.incoming
            place = place_in_element(value, size, known)
            place === nothing || break
        end
        known[val] = place
        place === nothing && return nothing
        for (value, _) in val.incoming
            place_in_element(value, size, known) == place || return known[val] = nothing
        end
        return place
    end
    return is_multiple_of(val, size, 1) ? 0 : nothing
end

# The entries of `loadstore_entries` for the `size` bytes at `ptr` if the address is that of an element in a `Memory` or array which
# `memtransfer_entries` cannot follow: a loop reads the element, and the address has a distance and an offset that change
# (`nodecayed_phis!`). Only for numbers of several types, since all others do not need the entries.
function packed_element_entries(
        world::UInt, @nospecialize(ptr::LLVM.Value), size::Int, enzyme_ctx::EnzymeContext,
    )::Union{Nothing, Vector{Tuple{API.CConcreteType, Int}}}
    1 < size <= 16 || return nothing
    offsets = LLVM.Value[]
    base, offset = get_base_and_offset(ptr)
    while base isa LLVM.GetElementPtrInst
        length(base.operands) == 2 && base.source_element_type == LLVM.Int8Type() || return nothing
        push!(offsets, base.operands[2])
        base, more = get_base_and_offset(base.operands[1])
        offset += more
    end
    isempty(offsets) && return nothing
    legal, T, byref = abs_typeof(base, enzyme_ctx)
    legal && byref == GPUCompiler.BITS_VALUE && T <: Ptr && isconcretetype(T) || return nothing
    E = eltype(T)
    isconcretetype(E) && Base.allocatedinline(E) || return nothing
    stride = Base.aligned_sizeof(E)
    stride > 0 || return nothing
    for value in offsets
        place = place_in_element(value, stride, Dict{LLVM.PHIInst, Union{Nothing, Int}}())
        place === nothing && return nothing
        offset += place
    end
    offset = mod(offset, stride)
    entries = offset + size > stride ? fullmd_entries(world, E, offset, size, stride) : fullmd_entries(world, E, offset, size)
    return has_several_float_types(entries) ? entries : nothing
end

# Give `val` the parts `layout` if it can be cut.
function set_packed_layout!(cx::PackedFloats, @nospecialize(val::LLVM.Value), layout::Vector{PackedPart})::Nothing
    (val isa LLVM.LoadInst || val isa PackedMerge || val isa LLVM.TruncInst) && !haskey(cx.layouts, val) || return nothing
    if val isa LLVM.LoadInst
        is_plain_access(val) || return nothing
    elseif val isa LLVM.PHIInst
        LLVM.after_phis(val.parent) === nothing && return nothing
        for (value, bb) in val.incoming
            # What a terminator returns is not available before it, on the edge.
            (value == bb.terminator || bb.terminator isa LLVM.CatchSwitchInst) && return nothing
        end
    end
    cx.layouts[val] = layout
    push!(cx.order, val)
    return nothing
end

# Give a truncation of `val`, or of `val` shifted by `offset` bytes, its parts if it holds more than one of those in `layout`.
function cut_truncations!(cx::PackedFloats, val::LLVM.Instruction, layout::Vector{PackedPart}, offset::Int)::Nothing
    for use in val.uses
        user = use.user
        if user isa LLVM.LShrInst && offset == 0 && user.operands[1] == val
            by = shifted_bytes(user)
            by === nothing || by == 0 || cut_truncations!(cx, user, layout, by)
        elseif user isa LLVM.TruncInst
            stop = offset + integer_bytes(user)
            parts = PackedPart[]
            for part in layout
                offset <= part.offset && part.offset + part.size <= stop || continue
                push!(parts, PackedPart(part.offset - offset, part.size, part.type))
            end
            # Otherwise `use_packed_part!` finds the part, or the truncation takes only some bytes of a number.
            length(parts) > 1 && sum(Base.Fix2(getfield, :size), parts) == stop - offset && set_packed_layout!(cx, user, parts)
        end
    end
    return nothing
end

# Find the integers to cut in `f`: those that a load or store with several types reads or writes, those that a PHI or select
# joins with them, and shorter ones that are taken out of them. Returns the stores with their parts.
function find_packed_floats!(cx::PackedFloats, f::LLVM.Function)::Vector{Tuple{LLVM.StoreInst, Vector{PackedPart}}}
    stores = Tuple{LLVM.StoreInst, Vector{PackedPart}}[]
    known = Set{LLVM.StoreInst}()
    for bb in f.blocks, inst in bb.instructions
        inst isa PlainAccess && is_plain_access(inst) || continue
        val = inst isa LLVM.LoadInst ? inst : inst.operands[1]
        bytes = integer_bytes(val)
        1 < bytes <= 16 || continue
        layout = packed_layout(inst, bytes)
        layout === nothing && continue
        set_packed_layout!(cx, val, layout)
        inst isa LLVM.StoreInst && (push!(stores, (inst, layout)); push!(known, inst))
    end
    next = 1
    while next <= length(cx.order)
        val = cx.order[next]
        next += 1
        layout = cx.layouts[val]
        if val isa LLVM.PHIInst
            for (value, _) in val.incoming
                set_packed_layout!(cx, value, layout)
            end
        elseif val isa LLVM.SelectInst
            set_packed_layout!(cx, val.operands[2], layout)
            set_packed_layout!(cx, val.operands[3], layout)
        elseif val isa LLVM.FreezeInst
            set_packed_layout!(cx, val.operands[1], layout)
        end
        cut_truncations!(cx, val, layout, 0)
        for use in val.uses
            user = use.user
            if user isa PackedMerge
                set_packed_layout!(cx, user, layout)
            elseif user isa LLVM.StoreInst && user.operands[1] == val && !(user in known) && is_plain_access(user)
                push!(stores, (user, layout))
                push!(known, user)
            end
        end
    end
    return stores
end

# The number of bytes by which `inst` shifts, or `nothing`.
function shifted_bytes(inst::Union{LLVM.LShrInst, LLVM.ShlInst})::Union{Nothing, Int}
    by = inst.operands[2]
    by isa LLVM.ConstantInt || return nothing
    bits = convert(Int, by)
    return bits % 8 == 0 && 0 <= bits < LLVM.width(inst.value_type) ? bits ÷ 8 : nothing
end

# Whether the `size` bytes from `offset` of the integer `val` are certainly zero.
function has_zero_bytes(@nospecialize(val::LLVM.Value), offset::Int, size::Int)::Bool
    bytes = integer_bytes(val)
    0 < bytes <= 8 && size < 8 || return false
    if val isa LLVM.ConstantInt
        return (convert(UInt64, val) >> (8 * offset)) & ((UInt64(1) << (8 * size)) - 1) == 0
    elseif val isa LLVM.ZExtInst
        from = integer_bytes(val.operands[1])
        return from != 0 && (offset >= from || offset + size <= from && has_zero_bytes(val.operands[1], offset, size))
    elseif val isa LLVM.ShlInst
        by = shifted_bytes(val)
        by === nothing && return false
        return offset + size <= by || offset >= by && has_zero_bytes(val.operands[1], offset - by, size)
    elseif val isa LLVM.OrInst
        return has_zero_bytes(val.operands[1], offset, size) && has_zero_bytes(val.operands[2], offset, size)
    end
    return false
end

# Follow the `size` bytes from `offset` of `val` back to an integer that holds them, too. Returns it with their offset there, or
# `nothing` if they are zero.
function bytes_source(cx::PackedFloats, @nospecialize(val::LLVM.Value), offset::Int, size::Int)::Union{Nothing, Tuple{LLVM.Value, Int}}
    while !haskey(cx.layouts, val)
        has_zero_bytes(val, offset, size) && return nothing
        if val isa LLVM.ZExtInst || val isa LLVM.TruncInst
            from = integer_bytes(val.operands[1])
            offset + size <= from || break
            val = val.operands[1]
        elseif val isa LLVM.LShrInst || val isa LLVM.ShlInst
            by = shifted_bytes(val)
            by === nothing && break
            at = val isa LLVM.LShrInst ? offset + by : offset - by
            0 <= at && at + size <= integer_bytes(val) || break
            val, offset = val.operands[1], at
        elseif val isa LLVM.OrInst
            if has_zero_bytes(val.operands[1], offset, size)
                val = val.operands[2]
            elseif has_zero_bytes(val.operands[2], offset, size)
                val = val.operands[1]
            else
                break
            end
        else
            break
        end
    end
    return val, offset
end

# The part of `val` that is exactly the `size` bytes from `offset`, or 0.
function packed_part_at(cx::PackedFloats, @nospecialize(val::LLVM.Value), offset::Int, size::Int)::Int
    layout = get(cx.layouts, val, nothing)
    layout === nothing && return 0
    for i in eachindex(layout)
        layout[i].offset == offset && layout[i].size == size && return i
    end
    return 0
end

function cast_part!(builder::IRBuilder, @nospecialize(val::LLVM.Value), T::LLVM.LLVMType)::LLVM.Value
    val.value_type == T && return val
    # The bits of a number go back to the number.
    val isa LLVM.BitCastInst && val.operands[1].value_type == T && return val.operands[1]
    return bitcast!(builder, val, T)
end

# The bytes of `val` that `part` describes, as a value of its type, before the instruction `at`.
function packed_value!(cx::PackedFloats, at::LLVM.Instruction, @nospecialize(val::LLVM.Value), part::PackedPart)::LLVM.Value
    val isa Union{LLVM.UndefValue, LLVM.PoisonValue} && return LLVM.UndefValue(part.type)
    source = bytes_source(cx, val, part.offset, part.size)
    source === nothing && return LLVM.null(part.type)
    from, offset = source
    i = packed_part_at(cx, from, offset, part.size)
    if i != 0
        bits = packed_parts!(cx, from)[i]
        position!(cx.builder, LLVM.before(at))
    else
        position!(cx.builder, LLVM.before(at))
        bits = from
        offset == 0 || (bits = lshr!(cx.builder, bits, LLVM.ConstantInt(bits.value_type, 8 * offset)))
        integer_bytes(from) == part.size || (bits = trunc!(cx.builder, bits, LLVM.IntType(8 * part.size)))
    end
    return cast_part!(cx.builder, bits, part.type)
end

# The parts of `val`, one of the values to cut. Those of a PHI get their incoming values later.
function packed_parts!(cx::PackedFloats, val::LLVM.Instruction)::Vector{LLVM.Value}
    haskey(cx.parts, val) && return cx.parts[val]
    layout, builder, parts = cx.layouts[val], cx.builder, LLVM.Value[]
    if val isa LLVM.LoadInst
        position!(builder, LLVM.before(val))
        for part in layout
            push!(parts, packed_access!(builder, val, val.operands[1], part, nothing))
        end
    elseif val isa LLVM.PHIInst
        position!(builder, LLVM.before(val))
        for part in layout
            push!(parts, phi!(builder, part.type))
        end
    elseif val isa LLVM.SelectInst
        position!(builder, LLVM.before(val))
        # Also for an undefined condition, all parts come from the same side.
        cond = freeze!(builder, val.operands[1])
        for part in layout
            yes = packed_value!(cx, val, val.operands[2], part)
            no = packed_value!(cx, val, val.operands[3], part)
            push!(parts, select!(builder, cond, yes, no))
        end
    else
        for part in layout
            bits = packed_value!(cx, val, val.operands[1], part)
            push!(parts, val isa LLVM.FreezeInst ? freeze!(builder, bits) : bits)
        end
    end
    return cx.parts[val] = parts
end

# Load a part of what `inst` loads, or store `val` as a part of what it stores, at the builder's place.
function packed_access!(builder::IRBuilder, inst::PlainAccess, @nospecialize(ptr::LLVM.Value), part::PackedPart, @nospecialize(val::Union{Nothing, LLVM.Value}))::LLVM.Instruction
    bytes = bitcast!(builder, ptr, LLVM.PointerType(LLVM.Int8Type(), ptr.value_type.addrspace))
    address = record_part_pointer!(builder, bytes, part.offset, part.type)
    access = val === nothing ? load!(builder, part.type, address) : store!(builder, val, address)
    align = Int(LLVM.alignment(inst))
    align == 0 || LLVM.alignment!(access, alignment_at(align, part.offset))
    for key in ("tbaa", "alias.scope", "noalias")
        haskey(inst.metadata, key) && (access.metadata[key] = inst.metadata[key])
    end
    set_part_type!(access, part)
    return access
end

# Tell the type of what `access` loads or stores. Type analysis can not always follow the address, and between the numbers there can
# be padding, for which nothing else tells a type.
function set_part_type!(access::PlainAccess, part::PackedPart)::Nothing
    concrete = part.type isa LLVM.IntegerType ? API.DT_Integer : floating_point_concrete_type(part.type)
    ends = part.type isa LLVM.IntegerType ? part.size - 1 : 0
    # An untyped comprehension lets new methods of similar invalidate the compiler on Julia 1.10.
    access.metadata["enzyme_truetype"] = fullmd_entries_to_md(Enzyme.OffsetEntry[(concrete, i) for i in 0:ends])
    return nothing
end

# Put the integer together again, for a use that takes it whole.
function join_packed_parts!(builder::IRBuilder, layout::Vector{PackedPart}, parts::Vector{LLVM.Value}, T::LLVM.IntegerType)::LLVM.Value
    whole = nothing
    for (part, val) in zip(layout, parts)
        bits = zext!(builder, cast_part!(builder, val, LLVM.IntType(8 * part.size)), T)
        part.offset == 0 || (bits = shl!(builder, bits, LLVM.ConstantInt(T, 8 * part.offset)))
        whole = whole === nothing ? bits : or!(builder, whole, bits)
    end
    return whole::LLVM.Value
end

# Let `trunc`, which takes some bytes of a cut integer, use the part with these bytes.
function use_packed_part!(cx::PackedFloats, trunc::LLVM.TruncInst)::Nothing
    size = integer_bytes(trunc)
    size == 0 && return nothing
    source = bytes_source(cx, trunc, 0, size)
    source === nothing && return nothing
    i = packed_part_at(cx, source[1], source[2], size)
    i == 0 && return nothing
    part = packed_parts!(cx, source[1])[i]
    for user in LLVM.Value[use.user for use in trunc.uses]
        if user isa LLVM.BitCastInst && user.value_type == part.value_type
            replace_uses!(user, part)
            erase!(user)
        elseif user isa LLVM.StoreInst && user.operands[1] == trunc
            set_part_type!(user, cx.layouts[source[1]][i])
        end
    end
    if !isempty(trunc.uses)
        position!(cx.builder, LLVM.before(trunc))
        replace_uses!(trunc, cast_part!(cx.builder, part, trunc.value_type))
    end
    erase!(trunc)
    return nothing
end

function split_packed_floats!(builder::IRBuilder, f::LLVM.Function)::Bool
    cx = PackedFloats(builder, LLVM.Instruction[], Dict{LLVM.Value, Vector{PackedPart}}(), Dict{LLVM.Value, Vector{LLVM.Value}}())
    stores = find_packed_floats!(cx, f)
    isempty(stores) && isempty(cx.order) && return false
    for val in cx.order
        packed_parts!(cx, val)
    end
    for val in cx.order
        val isa LLVM.PHIInst || continue
        for (part, phi) in zip(cx.layouts[val], cx.parts[val])
            # LLVM requires the same value on all edges from one block.
            seen = Dict{LLVM.BasicBlock, LLVM.Value}()
            for (value, bb) in val.incoming
                haskey(seen, bb) || (seen[bb] = packed_value!(cx, bb.terminator, value, part))
                push!(phi.incoming, (seen[bb], bb))
            end
        end
    end
    for (store, layout) in stores
        parts = LLVM.Value[packed_value!(cx, store, store.operands[1], part) for part in layout]
        position!(builder, LLVM.before(store))
        for (part, val) in zip(layout, parts)
            packed_access!(builder, store, store.operands[2], part, val)
        end
        erase!(store)
    end
    for bb in f.blocks, inst in collect(bb.instructions)
        inst isa LLVM.TruncInst && use_packed_part!(cx, inst)
    end
    for val in cx.order
        whole = false
        for use in val.uses
            whole |= !haskey(cx.layouts, use.user)
        end
        if whole
            position!(builder, val isa LLVM.PHIInst ? LLVM.after_phis(val.parent) : LLVM.before(val))
            replace_uses!(val, join_packed_parts!(builder, cx.layouts[val], cx.parts[val], val.value_type))
        else
            replace_uses!(val, LLVM.UndefValue(val.value_type))
        end
    end
    foreach(erase!, cx.order)
    return true
end

"""
    split_packed_floats!(mod::LLVM.Module)

Cut the integers that hold numbers of several types, such as a `Float16` and a `Float32`, into these numbers before reverse
differentiation (repair `packed_floats`).
"""
function split_packed_floats!(mod::LLVM.Module)::Nothing
    @dispose builder = IRBuilder() begin
        for f in mod.functions
            isempty(f.blocks) && continue
            # Removes what is left of putting the integers together and of taking them apart.
            split_packed_floats!(builder, f) && simplify_before_ad!(f)
        end
    end
    return nothing
end
