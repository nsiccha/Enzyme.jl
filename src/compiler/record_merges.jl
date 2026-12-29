# A record's pointer shadow follows the chosen edge. Its floating-point adjoint
# accumulates on that edge in reverse. A PHI or select of the whole record
# makes libEnzyme try to use one differentiation rule for both.
record_has_float(ty::LLVM.LLVMType) = ty isa LLVM.FloatingPointType
# A loop, as in `is_among`.
function record_has_float(ty::LLVM.StructType)::Bool
    for element in ty.elements
        record_has_float(element)::Bool && return true
    end
    return false
end
record_has_float(ty::Union{LLVM.ArrayType, LLVM.VectorType}) = record_has_float(ty.element_type)

# libEnzyme gives a whole value only one type of numbers, and ends the process for a merge of two `{half, float}`.
function has_several_float_types(@nospecialize(ty::LLVM.LLVMType))::Bool
    types = LLVM.LLVMType[]
    float_types!(types, ty)
    return length(types) > 1
end
function float_types!(types::Vector{LLVM.LLVMType}, @nospecialize(ty::LLVM.LLVMType))::Nothing
    if ty isa LLVM.FloatingPointType
        ty in types || push!(types, ty)
    elseif ty isa LLVM.StructType
        for element in ty.elements
            float_types!(types, element)
        end
    elseif ty isa Union{LLVM.ArrayType, LLVM.VectorType}
        float_types!(types, ty.element_type)
    end
    return nothing
end

function record_merge_fields!(fields, path::Vector{Cuint}, @nospecialize(ty::LLVM.LLVMType))
    if ty isa Union{LLVM.StructType, LLVM.ArrayType} && record_has_float(ty) && floating_point_aggregate_type(ty) === nothing
        count = ty isa LLVM.StructType ? length(ty.elements) : Int(ty.length)
        for i in 1:count
            child = ty isa LLVM.StructType ? ty.elements[i] : ty.element_type
            push!(path, i - 1)
            record_merge_fields!(fields, path, child)
            pop!(path)
        end
    else
        # Keep homogeneous subaggregates together, e.g. an entire NTuple of floats.
        push!(fields, (copy(path), ty))
    end
    return nothing
end

function split_record_merge!(builder::IRBuilder, inst::Union{LLVM.PHIInst, LLVM.SelectInst})
    if inst isa LLVM.PHIInst
        insert_at = LLVM.after_phis(inst.parent)
        insert_at === nothing && return false
        # A terminator's result is unavailable before it on the incoming edge.
        for (value, bb) in inst.incoming
            (value == bb.terminator || bb.terminator isa LLVM.CatchSwitchInst) && return false
        end
    else
        insert_at = LLVM.before(inst)
        position!(builder, insert_at)
        # Even for an undef condition, all fields must take the same arm.
        cond = freeze!(builder, inst.operands[1])
    end

    fields = Tuple{Vector{Cuint}, LLVM.LLVMType}[]
    record_merge_fields!(fields, Cuint[], inst.value_type)
    record = LLVM.UndefValue(inst.value_type)
    for (path, fieldty) in fields
        if inst isa LLVM.PHIInst
            position!(builder, LLVM.before(inst))
            field = phi!(builder, fieldty)
            # LLVM requires identical values on repeated edges from one block.
            extracted = Dict{LLVM.BasicBlock, LLVM.Value}()
            for (value, bb) in inst.incoming
                if !haskey(extracted, bb)
                    position!(builder, LLVM.before(bb.terminator))
                    extracted[bb] = extract_value!(builder, value, path)
                end
                push!(field.incoming, (extracted[bb], bb))
            end
        else
            position!(builder, insert_at)
            lhs = extract_value!(builder, inst.operands[2], path)
            rhs = extract_value!(builder, inst.operands[3], path)
            field = select!(builder, cond, lhs, rhs)
        end
        position!(builder, insert_at)
        record = insert_value!(builder, record, field, path)
    end
    if record isa LLVM.Instruction
        for key in ("enzyme_type", "enzyme_truetype", "enzyme_active")
            haskey(inst.metadata, key) && (record.metadata[key] = inst.metadata[key])
        end
    end
    replace_uses!(inst, record)
    erase!(inst)
    return true
end

# Forward copies the tangent of a whole record. So with `only_floats`, take only those records apart that have several types of
# numbers.
function split_record_merges!(mod::LLVM.Module, only_floats::Bool = false)
    pending = Union{LLVM.PHIInst, LLVM.SelectInst}[]
    @dispose builder = IRBuilder() begin
        for f in mod.functions
            for bb in f.blocks, inst in bb.instructions
                inst isa Union{LLVM.PHIInst, LLVM.SelectInst} || continue
                ty = inst.value_type
                ty isa Union{LLVM.StructType, LLVM.ArrayType} || continue
                record_has_float(ty) || continue
                # Derived addresses require a separate GC root on each edge.
                # This pass runs after nodecayed_phis! has established those roots.
                tracked = CountTrackedPointers(ty)
                tracked.derived && continue
                (tracked.count != 0 && !only_floats || has_several_float_types(ty)) || continue
                haskey(inst.metadata, "enzyme_inactive") || push!(pending, inst)
            end
            changed = false
            for inst in pending
                changed |= split_record_merge!(builder, inst)
            end
            empty!(pending)
            # Fold field reads through record construction, including reads on
            # a backedge between two formerly aggregate PHIs.
            changed && simplify_before_ad!(f)
        end
    end
    return nothing
end

# Whether `split_record_loads!` splits a load of a whole mixed record (see its docstring).
const SplitRecordLoads = Ref(true)

function record_field_offset(dl::LLVM.DataLayout, @nospecialize(ty::LLVM.LLVMType), path::Vector{Cuint})
    offset = 0
    for idx in path
        if ty isa LLVM.StructType
            offset += LLVM.offsetof(dl, ty, Int(idx) + 1)
            ty = ty.elements[Int(idx) + 1]
        else
            ty = ty.element_type
            offset += Int(idx) * LLVM.abi_size(dl, ty)
        end
    end
    return offset
end

# The part of `types`, the `enzyme_type` metadata of a record, that describes the `size`
# bytes from `offset`, or `nothing` when it has no type for them. The node holds the type
# of the value itself, unknown for a record, and then pairs of a byte offset and the node
# for what lies there (libEnzyme's `TypeTree::toMD`).
function record_field_types(types::LLVM.MDNode, offset::Int, size::Int)::Union{Nothing, LLVM.MDNode}
    ops = types.operands
    kept = LLVM.Metadata[ops[1]]
    for i in 2:2:(length(ops) - 1)
        at = convert(Int, LLVM.Value(ops[i])::LLVM.ConstantInt)
        # A type at offset -1 holds for every byte.
        if at == -1
            push!(kept, ops[i], ops[i + 1])
        elseif offset <= at < offset + size
            push!(kept, LLVM.Metadata(LLVM.ConstantInt(LLVM.Int32Type(), at - offset)), ops[i + 1])
        end
    end
    return length(kept) == 1 ? nothing : LLVM.MDNode(kept)
end

# Load the field at `path` of the record that `inst` loads.
function load_record_field!(builder::IRBuilder, dl::LLVM.DataLayout, inst::LLVM.LoadInst, path::Vector{Cuint}, @nospecialize(fieldty::LLVM.LLVMType))::LLVM.LoadInst
    ty = inst.value_type
    i32 = LLVM.Int32Type()
    indices = LLVM.Value[LLVM.ConstantInt(i32, 0)]
    for idx in path
        push!(indices, LLVM.ConstantInt(i32, idx))
    end
    field = load!(builder, fieldty, inbounds_gep!(builder, ty, LLVM.operands(inst)[1], indices))
    field.volatile = inst.volatile
    align = Int(LLVM.alignment(inst))
    offset = record_field_offset(dl, ty, path)
    align != 0 && LLVM.alignment!(field, offset == 0 ? align : gcd(align, offset))
    for key in ("tbaa", "alias.scope", "noalias")
        haskey(inst.metadata, key) && (field.metadata[key] = inst.metadata[key])
    end
    types = haskey(inst.metadata, "enzyme_type") ? inst.metadata["enzyme_type"] : nothing
    # The function may not use this field, and then nothing else tells its type.
    if types isa LLVM.MDNode
        field_types = record_field_types(types, offset, Int(LLVM.abi_size(dl, fieldty)))
        field_types === nothing || (field.metadata["enzyme_type"] = field_types)
    end
    return field
end

function split_record_load!(builder::IRBuilder, dl::LLVM.DataLayout, inst::LLVM.LoadInst)
    ty = inst.value_type
    fields = Tuple{Vector{Cuint}, LLVM.LLVMType}[]
    record_merge_fields!(fields, Cuint[], ty)
    length(fields) > 1 || return false
    position!(builder, LLVM.before(inst))
    record = LLVM.UndefValue(ty)
    for (path, fieldty) in fields
        field = load_record_field!(builder, dl, inst, path, fieldty)
        record = insert_value!(builder, record, field, path)
    end
    if record isa LLVM.Instruction
        for key in ("enzyme_type", "enzyme_truetype", "enzyme_active")
            haskey(inst.metadata, key) && (record.metadata[key] = inst.metadata[key])
        end
    end
    replace_uses!(inst, record)
    erase!(inst)
    return true
end

"""
    split_record_loads!(mod::LLVM.Module)

Before reverse differentiation, replace a load of a whole inline record that holds both a
floating-point value and a GC-tracked pointer by one load per field, joined with
`insertvalue`, as `split_record_merges!` does for a PHI or select of such a record.

libEnzyme differentiates such a load as one instruction. On Julia 1.10, when padding follows
a `Float16` or `Float32` field, its reverse pass did not add the adjoint the loaded value
received back into the shadow of the memory it was read from, so the derivative of
everything upstream came back zero with no error (Julia 1.12 and 1.13 were not affected).
Julia copies a record argument into its result this way, as in
`f(m, D) = (m, D)` or `Base.broadcasted(op, bc::Broadcasted, x)`, which holds the nested
`Broadcasted` of `t .* D` in the outer one's arguments. A load per field is what Julia emits
for a field-wise copy (`(m.t, m.a)`), which libEnzyme already differentiated.

Only non-volatile, non-atomic loads of a struct or array type that holds a floating-point
leaf and a tracked pointer, and is not homogeneous floating-point data, are rewritten. Each
field keeps the record's TBAA and alias metadata, its part of the record's `enzyme_type`
and an alignment implied by the record's alignment and the field's offset.
`SplitRecordLoads[] = false` before a derivative compiles leaves such loads whole.
"""
function split_record_loads!(mod::LLVM.Module)
    SplitRecordLoads[] || return nothing
    dl = LLVM.datalayout(mod)
    pending = LLVM.LoadInst[]
    @dispose builder = IRBuilder() begin
        for f in mod.functions
            for bb in f.blocks, inst in bb.instructions
                inst isa LLVM.LoadInst || continue
                ty = inst.value_type
                ty isa Union{LLVM.StructType, LLVM.ArrayType} || continue
                record_has_float(ty) || continue
                floating_point_aggregate_type(ty) === nothing || continue
                tracked = CountTrackedPointers(ty)
                tracked.count != 0 && !tracked.derived || continue
                LLVM.API.LLVMGetVolatile(inst) == 0 || continue
                LLVM.API.LLVMGetOrdering(inst) == LLVM.API.LLVMAtomicOrderingNotAtomic || continue
                haskey(inst.metadata, "enzyme_inactive") || push!(pending, inst)
            end
            changed = false
            for inst in pending
                changed |= split_record_load!(builder, dl, inst)
            end
            empty!(pending)
            # Fold field reads of the rebuilt record into the loads of those fields.
            changed && simplify_before_ad!(f)
        end
    end
    return nothing
end
