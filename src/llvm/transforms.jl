# Julia's AllocOpt turns an allocation that does not escape into an `alloca`, which
# takes the allocation's name and, except on Julia 1.12.0–1.12.4 and 1.13.0–1.13.1,
# its metadata, among it the `enzymejl_gc_alloc_rt` type that `prepare_llvm` records.
# Without that type, the alloca of a small `Memory` with its data inline is untyped,
# and Enzyme cannot type the zero `memset` of that data (EnzymeNoTypeError "Cannot
# deduce type of memset"). On those versions `stash_gc_alloc_types!` runs right
# before each AllocOpt and records on the function the type of each allocation by
# name, and `restore_alloca_type!`, right after it, gives it to the alloca of that
# name, as later Julia versions do.
const ALLOC_OPT_DROPS_METADATA = (v"1.12.0-" <= VERSION < v"1.12.5") ||
    (v"1.13.0-" <= VERSION < v"1.13.2")

# Before Julia 1.13, AllocOpt counts an atomic update as a read of the object but
# only a write to its field. When splitting the object it can omit that field's
# stack slot and still redirect the update to it. Make the read explicit just
# before AllocOpt. An unused unordered load can then be removed, and the original
# update keeps its ordering. Only locally allocated objects can be split.
function mark_atomic_field_read!(inst::Union{LLVM.AtomicRMWInst, LLVM.AtomicCmpXchgInst})::Bool
    ptr = inst.operands[1]
    is_fresh_object(first(get_base_and_offset(ptr))) || return false
    LLVM.@dispose builder = IRBuilder() begin
        position!(builder, LLVM.before(inst))
        read = load!(builder, inst.operands[2].value_type, ptr)
        read.alignment = inst.alignment
        read.ordering = LLVM.AtomicOrdering.Unordered
    end
    return true
end

function stash_gc_alloc_types!(f::LLVM.Function)
    (ALLOC_OPT_DROPS_METADATA || VERSION < v"1.13-") || return false
    haskey(f.parent.functions, "julia.gc_alloc_obj") || return false
    changed = false
    types = ALLOC_OPT_DROPS_METADATA ? LLVM.Metadata[] : nothing
    for bb in f.blocks, inst in bb.instructions
        if VERSION < v"1.13-" && inst isa Union{LLVM.AtomicRMWInst, LLVM.AtomicCmpXchgInst}
            changed |= mark_atomic_field_read!(inst)
        end
        ALLOC_OPT_DROPS_METADATA || continue
        inst isa LLVM.CallInst || continue
        haskey(inst.metadata, "enzymejl_gc_alloc_rt") || continue
        called_function_name(inst) == "julia.gc_alloc_obj" || continue
        nm = LLVM.name(inst)
        isempty(nm) && continue
        push!(types, MDString(nm), inst.metadata["enzymejl_gc_alloc_rt"].operands[1]::MDString)
    end
    if !ALLOC_OPT_DROPS_METADATA
        return changed
    elseif isempty(types)
        delete!(f.metadata, "enzymejl_gc_alloc_types")
    else
        f.metadata["enzymejl_gc_alloc_types"] = MDNode(types)
    end
    return changed
end

function restore_gc_alloc_types!(f::LLVM.Function)
    ALLOC_OPT_DROPS_METADATA || return
    stash = get(f.metadata, "enzymejl_gc_alloc_types", nothing)
    stash === nothing && return
    delete!(f.metadata, "enzymejl_gc_alloc_types")
    ops = (stash::MDNode).operands
    types = Dict{String, MDString}()
    for i in 1:2:length(ops)
        types[Base.convert(String, ops[i]::MDString)] = ops[i + 1]::MDString
    end
    for inst in LLVM.entry(f).instructions
        inst isa LLVM.AllocaInst || continue
        haskey(inst.metadata, "enzymejl_gc_alloc_rt") && continue
        haskey(inst.metadata, "enzymejl_allocart") && continue
        rt = get(types, LLVM.name(inst), nothing)
        rt === nothing && continue
        inst.metadata["enzymejl_gc_alloc_rt"] = MDNode(LLVM.Metadata[rt])
    end
    return
end

# The size in bytes of what an `alloca` or a `julia.gc_alloc_obj` call allocates, or
# `nothing` when it is not a constant.
function allocation_size(inst::LLVM.Instruction, DL::LLVM.DataLayout)
    if inst isa LLVM.AllocaInst
        cnt = inst.operands[1]
        cnt isa LLVM.ConstantInt || return nothing
        return Int(LLVM.storage_size(DL, inst.allocated_type)) * convert(Int, cnt)
    elseif inst isa LLVM.CallInst && called_function_name(inst) == "julia.gc_alloc_obj"
        sz = inst.operands[2]
        sz isa LLVM.ConstantInt || return nothing
        return convert(Int, sz)
    end
    return nothing
end

function restore_alloca_type!(f::LLVM.Function)
    restore_gc_alloc_types!(f)
    replaceAndErase = Tuple{LLVM.AllocaInst, LLVMType}[]
    dl = f.parent.datalayout
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.AllocaInst)
            if haskey(inst.metadata, "enzymejl_allocart") || haskey(inst.metadata, "enzymejl_gc_alloc_rt")
                mds = inst.metadata[haskey(inst.metadata, "enzymejl_allocart") ? "enzymejl_allocart" : "enzymejl_gc_alloc_rt"].operands[1]::MDString
                mds = Base.convert(String, mds)
                ptr = reinterpret(Ptr{Cvoid}, parse(UInt, mds))
                RT = Base.unsafe_pointer_to_objref(ptr)
                if RT isa Union
                    continue
                end
                at = inst.allocated_type
                lrt = struct_to_llvm(RT)
                if at == lrt
                    continue
                end
                cnt = inst.operands[1]
                if !isa(cnt, LLVM.ConstantInt) || convert(UInt, cnt) != 1
                    continue
                end
                if LLVM.storage_size(dl, at) == LLVM.storage_size(dl, lrt) && CountTrackedPointers(at).count == 0
                    push!(replaceAndErase, (inst, lrt))
                end
            end
        end
    end

    if length(replaceAndErase) == 0
        return false
    end

    for (al, lrt) in replaceAndErase
        at = al.allocated_type
        tracked_lrt = CountTrackedPointers(lrt).count
        tracked_at = CountTrackedPointers(at).count
        if tracked_lrt != 0 && tracked_at == 0
            lrt2 = strip_tracked_pointers(lrt)
            @assert LLVM.storage_size(dl, lrt2) == LLVM.storage_size(dl, lrt)
            lrt = lrt2
            tracked_lrt = CountTrackedPointers(lrt).count
            if tracked_lrt != 0
                ccall(:jl_, Cvoid, (Any,), ("BAD1", string(al), string(lrt), tracked_lrt))
                throw(AssertionError("tracked_lrt ($tracked_lrt) != 0, $(string(lrt))"))
            end
        end
        if tracked_lrt != tracked_at
            ccall(:jl_, Cvoid, (Any,), ("BAD2", string(al), string(lrt), tracked_lrt))
            throw(AssertionError("tracked_lrt ($tracked_lrt) != tracked_at ($tracked_at), at=$(string(at)), lrt=$(string(lrt)) al=$(string(al))"))
        end
        b = IRBuilder()
        position!(b, LLVM.before(al))
        al2 = alloca!(b, lrt)
        cst = al2
        if cst.value_type != al.value_type
            cst = bitcast!(b, cst, al.value_type)
        end
        API.EnzymeCopyMetadata(al2, al)
        al2.alignment = al.alignment
        take_name!(al2, al)
        LLVM.replace_uses!(al, cst)
        erase!(al)
    end
    return true
end

# libEnzyme gives the loads and stores of its caches `!invariant.group`. For a load
# with that tag, LLVM's MemoryDependenceAnalysis caches the dominating load or store
# of the same pointer in another block as the value it equals (`NonLocalDefsCache`).
# When GVN erases an instruction, `MemoryDependenceResults::removeInstruction` drops
# the cache entries that refer to it only if the instruction is a pointer. An erased
# load of a non-pointer type (a cached `double`, a loop count) stays cached as the
# value of a later load of the same slot. GVN then replaces that later load with the
# erased one: the IR refers to freed memory, and GVN, the verifier or InstCombine
# crashes (SIGSEGV), or the program computes with freed memory. This is LLVM issue
# llvm/llvm-project#219885, fixed by llvm/llvm-project#219929 (`a3b12f0c`, 2026-09-08)
# after LLVM 23 branched. LLVM 15 through 23 and Julia's LLVM forks do not have it.
#
# GVN does drop the entries for an erased pointer, and never erases a store.
const MEMDEP_KEEPS_ERASED_INVARIANT_GROUP_DEFS = LLVM.version().major < 24

# There is a second problem with loads through Julia object fields (address space
# Derived). libEnzyme tags loads it repeats in the reverse pass. When GVN replaces
# such a load with a phi, it can copy the tag to the incoming loads, even across a
# write to the field. For example, the reverse of a loop reading a Vector reloads
# its Memory. GVN tags both the load before a preceding push! loop and the reload
# after a resize. The next GVN then replaces the reload with the old Memory.
# Strip the tag before it can spread, including on pointer loads. Keep the tags
# on pointer loads from tape slots and on stores.
function strip_unsafe_load_invariant_groups!(f::LLVM.Function)::Bool
    changed = false
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst || continue
        md = inst.metadata
        haskey(md, LLVM.MD_invariant_group) || continue
        if inst.value_type isa LLVM.PointerType || !MEMDEP_KEEPS_ERASED_INVARIANT_GROUP_DEFS
            inst.operands[1].value_type.addrspace == Derived || continue
        end
        delete!(md, LLVM.MD_invariant_group)
        changed = true
    end
    return changed
end

# Julia's `PropagateJuliaAddrspaces` lets an access in one of its special address spaces
# (10 to 13) use the pointer it was cast from, such as the `alloca` behind it. Its
# `visitMemSetInst` gets two things wrong, so the pass runs between the two functions below
# (see `add_propagate_addrspaces!`):
#
# - It names no place for the bitcast that typed pointers (Julia 1.10 and 1.11) need when
#   the address is itself a cast of a pointer to another type, such as the `double*` to
#   an element of a shadow whose data pointer Reverse saved. The bitcast is then inserted
#   before a null instruction, which crashes the compiler (SIGSEGV in
#   `llvm::Instruction::insertBefore`).
#   `index_cast_memset_dests!` gives such a memset a zero-index `getelementptr` of the
#   cast as its address. The pass clones that and puts the bitcast before the clone.
# - It takes the type of the length from the byte that is stored, so a memset of an `i64`
#   length calls `llvm.memset.p0.i8`, which is invalid IR. Julia 1.10 through 1.13 do
#   this. `restore_memset_length_types!` makes the call name the declaration for the
#   length it passes.
function index_cast_memset_dests!(f::LLVM.Function)::Bool
    LLVM.supports_typed_pointers(f.context) || return false
    memsets = LLVM.CallInst[]
    for bb in f.blocks, inst in bb.instructions
        is_memset(inst) || continue
        dest = inst.operands[1]
        dest isa LLVM.BitCastInst || dest isa LLVM.AddrSpaceCastInst || continue
        10 <= dest.value_type.addrspace <= 13 || continue
        push!(memsets, inst)
    end
    isempty(memsets) && return false
    @dispose B = IRBuilder() begin
        for inst in memsets
            position!(B, LLVM.before(inst))
            zero_index = LLVM.ConstantInt(LLVM.Int64Type(), 0)
            inst.operands[1] = gep!(B, LLVM.Int8Type(), inst.operands[1], LLVM.Value[zero_index])
        end
    end
    return true
end

function restore_memset_length_types!(f::LLVM.Function)::Bool
    changed = false
    for bb in f.blocks, inst in bb.instructions
        is_memset(inst) || continue
        length_type = inst.operands[3].value_type
        inst.called_type.parameters[3] == length_type && continue
        overloads = LLVMType[inst.operands[1].value_type, length_type]
        inst.called_function = LLVM.Function(f.parent, LLVM.Intrinsic("llvm.memset"), overloads)
        changed = true
    end
    return changed
end

is_memset(@nospecialize(inst::LLVM.Instruction))::Bool =
    inst isa LLVM.CallInst && LLVM.isintrinsic(inst.called_operand, LLVM.Intrinsic("llvm.memset"))

# Rewrite calls with "jl_roots" to only have the jl_value_t attached and not  { { {} addrspace(10)*, [1 x [2 x i64]], i64, i64 }, [2 x i64] } %unbox110183_replacementA
function rewrite_ccalls!(mod::LLVM.Module)
    @dispose B = IRBuilder() begin
        rewrite_ccalls!(B, mod)
    end
    return
end
function rewrite_ccalls!(B::IRBuilder, mod::LLVM.Module)
    for f in collect(mod.functions)
        replaceAndErase = Tuple{Instruction, Instruction}[]
        for bb in f.blocks, inst in bb.instructions
            if isa(inst, LLVM.CallInst)
                fn = inst.called_operand
                changed = false
                position!(B, LLVM.before(inst))
                if isa(fn, LLVM.Function) && fn.name == "llvm.julia.gc_preserve_begin"
                    uservals = LLVM.Value[]
                    # the argument of the original call that each of `uservals` is, if any
                    userargs = Union{Int, Nothing}[]
                    for (i, lval) in enumerate(collect(inst.arguments))
                        llty = lval.value_type
                        if isa(llty, LLVM.PointerType)
                            push!(uservals, lval)
                            push!(userargs, i)
                            continue
                        end
                        vals = get_julia_inner_types(B, nothing, lval)
                        unchanged = length(vals) == 1 && vals[1] == lval
                        for v in vals
                            if isa(v, LLVM.PointerNull)
                                subchanged = true
                                continue
                            end
                            push!(uservals, v)
                            push!(userargs, unchanged ? i : nothing)
                        end
                        if unchanged
                            continue
                        end
                        changed = true
                    end
                    if changed
                        prevname = inst.name
                        inst.name = ""
                        newinst = call!(
                            B,
                            inst.called_type,
                            inst.called_operand,
                            uservals,
                            collect(inst.operand_bundles),
                            prevname,
                        )
                        append!(newinst.function_attributes, inst.function_attributes)
                        append!(newinst.return_attributes, inst.return_attributes)
                        # arguments that were split or dropped have no attributes to keep
                        for (j, i) in enumerate(userargs)
                            i === nothing && continue
                            append!(newinst.argument_attributes[j], inst.argument_attributes[i])
                        end
                        API.EnzymeCopyMetadata(newinst, inst)
                        newinst.callconv = inst.callconv
                        push!(replaceAndErase, (inst, newinst))
                    end
                    continue
                end
                newbundles = OperandBundle[]
                for bunduse in inst.operand_bundles
                    if bunduse.tag != "jl_roots"
                        push!(newbundles, bunduse)
                        continue
                    end
                    uservals = LLVM.Value[]
                    subchanged = false
                    for lval in bunduse.inputs
                        llty = lval.value_type
                        if isa(llty, LLVM.PointerType)
                            push!(uservals, lval)
                            continue
                        end
                        vals = get_julia_inner_types(B, nothing, lval)
                        for v in vals
                            if isa(v, LLVM.PointerNull)
                                subchanged = true
                                continue
                            end
                            push!(uservals, v)
                        end
                        if length(vals) == 1 && vals[1] == lval
                            continue
                        end
                        subchanged = true
                    end
                    if !subchanged
                        push!(newbundles, bunduse)
                        continue
                    end
                    changed = true
                    push!(newbundles, OperandBundle(bunduse.tag, uservals))
                end
                changed = false
                if changed
                    prevname = inst.name
                    inst.name = ""
                    newinst = call!(
                        B,
                        inst.called_type,
                        inst.called_operand,
                        collect(inst.arguments),
                        newbundles,
                        prevname,
                    )
                    append!(newinst.function_attributes, inst.function_attributes)
                    append!(newinst.return_attributes, inst.return_attributes)
                    for i in 1:(length(inst.arguments))
                        append!(newinst.argument_attributes[i], inst.argument_attributes[i])
                    end
                    API.EnzymeCopyMetadata(newinst, inst)
                    newinst.callconv = inst.callconv
                    push!(replaceAndErase, (inst, newinst))
                end
            end
        end
        for (inst, newinst) in replaceAndErase
            replace_uses!(inst, newinst)
            erase!(inst)
        end
    end
    return
end

"""
    fixup_1p12_sret!(f::LLVM.Function)

Rewrite the untyped store of a return value that needs both an `sret` buffer and a
`returnRoots` array into field-wise stores that skip the GC-tracked slots.

Julia 1.12 changed the convention for such a return: the callee writes the tracked
pointers only into `returnRoots` and leaves the corresponding slots of the `sret`
buffer undefined, so a caller has to recombine the two halves (which is what
[`recombine_value!`](@ref) does). Codegen spells the write of the remaining, inline
data as a single untyped `llvm.memcpy` out of an `[N x i64]` alloca, which also
drags the undefined bytes into the tracked slots -- and Enzyme would then take those
for live `jlvalue`s. Replacing the memcpy with stores of just the untracked fields
keeps the tracked slots alone, matching what the convention promises the caller.

The rewrite is keyed on the ABI actually present in the IR rather than on a version
bound: it only fires for a `memcpy` whose destination parameter carries an `sret`
attribute for exactly `RT`.
"""
function fixup_1p12_sret!(f::LLVM.Function)
    if VERSION < v"1.12"
        return
    end
    _, RT = enzyme_custom_extract_mi(f, false)
    if RT === nothing
        return
    end

    _, sret, returnRoots = get_return_info(RT)

    # A union return (julia#55045) keeps its roots apart from the union buffer,
    # whose layout depends on the member, so there is no struct copy to split.
    if sret === nothing || returnRoots == nothing || is_sret_union(RT)
        return
    end

    lltype = convert(LLVMType, RT)

    # Bail out if parameter 1 is not the `sret` buffer holding an `RT`, i.e. if the
    # calling convention is not the one this rewrite knows about.
    if sret_ty(f, 1, #=btval=# nothing, #=throw_error=# false) != lltype
        return
    end

    dl = f.parent.datalayout

    torep = LLVM.Instruction[]
    for u in f.parameters[1].uses
        ci = u.user
        if isa(ci, LLVM.CallInst)
            cf = ci.called_function
            if cf !== nothing && cf.intrinsic == LLVM.Intrinsic("llvm.memcpy")
                cst = ci.operands[3]
                if cst isa LLVM.ConstantInt
                    push!(torep, ci)
                end
            end
        end
    end

    if length(torep) > 0
        # The memcpy covers the full layout up to Julia 1.13.0 and only the data
        # half, without the trailing tracked slots, since 1.13.1.
        sz = LLVM.storage_size(dl, lltype)
        split_sz = split_value_size(dl, lltype)
        for ci in torep
            cst = ci.operands[3]::LLVM.ConstantInt
            if convert(UInt, cst) != sz && convert(UInt, cst) != split_sz
                continue
            end
            B = LLVM.IRBuilder()
            position!(B, LLVM.before(ci))
            copy_struct_into!(B, lltype, ci.operands[1], ci.operands[2], false)
            LLVM.erase!(ci)
        end
    end
    return
end

# Julia may build a tuple of arguments by copying the entire data half of
# each split argument. Its tracked pointers travel in the roots argument,
# leaving undefined words in this copy. SROA can turn one of those words
# into an integer load and store that Enzyme takes for a live reference.
# Copy only the runs of inline bytes, before SROA splits the memcpy. As in
# fixup_1p12_sret!, the last tracked words may already be absent.
function split_argument_copies!(data::LLVM.Argument, @nospecialize(T::Type))
    for inst in collect(data.users)
        inst isa LLVM.CallInst || continue
        fn = inst.called_operand
        fn isa LLVM.Function && fn.intrinsic == LLVM.Intrinsic("llvm.memcpy") || continue
        dst, src, len, volatile = inst.arguments
        src == data && len isa LLVM.ConstantInt && is_zero(volatile) || continue
        first(get_base_and_offset(dst)) isa LLVM.AllocaInst || continue

        dl = data.parent.parent.datalayout
        ty = convert(LLVMType, T)
        sz = split_value_size(dl, ty)
        convert(UInt, len) == sz || continue
        offsets = tracked_pointer_offsets!(Int[], dl, ty)
        !isempty(offsets) && first(offsets) < sz || continue
        @dispose b = LLVM.IRBuilder() begin
            position!(b, LLVM.before(inst))
            start = 0
            for stop in push!(offsets, sz)
                if start < stop
                    idx = [LLVM.ConstantInt(start)]
                    to = gep!(b, LLVM.Int8Type(), dst, idx)
                    from = gep!(b, LLVM.Int8Type(), src, idx)
                    memcpy!(b, to, 0, from, 0, LLVM.ConstantInt(len.value_type, stop - start))
                end
                stop == sz && break
                start = stop + sizeof(Ptr{Cvoid})
            end
        end
        LLVM.erase!(inst)
    end
    return nothing
end

# Julia passes a split argument's roots as an immutable tuple by reference.
# That ABI guarantee matters: readonly alone would allow a write through
# another pointer between the original load and the call.
function single_argument_root(f::LLVM.Function, idx::Int)
    attrs = f.parameter_attributes[idx]
    haskey(attrs, "enzymejl_rooted_typ") || return nothing
    haskey(f.function_attributes, :null_pointer_is_valid) && return nothing
    haskey(attrs, "enzyme_pointee_size") && (attrs["enzyme_pointee_size"]::LLVM.StringAttribute).value == string(sizeof(Int)) || return nothing
    haskey(attrs, :readonly) && any(is_nocapture_attr, attrs) || return nothing
    haskey(attrs, :align) && (attrs[:align]::LLVM.EnumAttribute).value > sizeof(Int) && return nothing
    haskey(attrs, :dereferenceable) && (attrs[:dereferenceable]::LLVM.EnumAttribute).value > sizeof(Int) && return nothing
    (haskey(attrs, :noalias) || haskey(attrs, "enzyme_inactive")) && return nothing

    tracked = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    arg = f.parameters[idx]
    load = nothing
    for user in arg.users
        load === nothing && root_load_in(user, arg, f.entry, tracked) || return nothing
        # Julia 1.12 can omit align and dereferenceable on the parameter.
        # The load feeding the copy already requires a non-null, aligned
        # address valid for one pointer on every path reaching the call.
        user.alignment == sizeof(Int) && !haskey(user.metadata, "enzyme_inactive") || return nothing
        load = user
    end
    return load
end

function forward_root_copy!(st::LLVM.StoreInst, arg::LLVM.Argument, rooted_type::LLVM.StringAttribute)
    slot = st.operands[2]
    slot isa LLVM.AllocaInst && slot.allocated_type == st.operands[1].value_type && slot.value_type == arg.value_type || return
    entry = arg.parent.entry
    slot.parent == entry && !haskey(slot.metadata, "enzyme_inactive") || return
    (st.volatile || LLVM.isatomic(st) || haskey(st.metadata, "enzyme_inactive")) && return
    # The only uses besides the copy are an optional initial zero and one
    # call in the same block as the copy, in that order.
    init = call = nothing
    for user in slot.users
        user == st && continue
        if user isa LLVM.StoreInst && init === nothing
            user.parent == entry && user.operands[2] == slot && is_zero(user.operands[1]) || return
            (user.volatile || LLVM.isatomic(user)) && return
            st.parent != entry || comes_before(user, st) || return
            init = user
        elseif user isa LLVM.CallInst && call === nothing
            user.parent == st.parent && comes_before(st, user) || return
            call = user
        else
            return
        end
    end
    call === nothing && return
    # The callee must read the same Julia root and the call site must not
    # make stronger promises about the address than the argument does.
    callee = call.called_operand
    callee isa LLVM.Function && !isempty(callee.blocks) && callee.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) || return
    for (idx, operand) in enumerate(call.arguments)
        operand == slot || continue
        idx <= length(callee.parameters) && rooted_type in callee.parameter_attributes[idx] || return
        single_argument_root(callee, idx) === nothing && return
        for attr in call.argument_attributes[idx]
            is_nocapture_attr(attr) || (attr isa LLVM.EnumAttribute && attr.kind in (:readonly, :nonnull)) || return
        end
        call.operands[idx] = arg
        LLVM.erase!(st)
        init === nothing || LLVM.erase!(init)
        LLVM.erase!(slot)
        return
    end
    return
end

# Repacking an argument for a branch-local call can copy its root to a
# temporary alloca. Reverse promotes the slot to the heap at function entry,
# even on paths that skip the call. Reuse the original root tuple where
# neither function can observe the address of the copy. The referenced
# object itself may be mutable and active.
function forward_argument_roots!(f::LLVM.Function)
    for (i, arg) in enumerate(f.parameters)
        ld = single_argument_root(f, i)
        ld === nothing && continue
        rooted_type = f.parameter_attributes[i]["enzymejl_rooted_typ"]
        for st in collect(ld.users)
            st isa LLVM.StoreInst && st.operands[1] == ld || continue
            forward_root_copy!(st, arg, rooted_type)
        end
    end
    return nothing
end

"""
    unfold_root_phi_loads!(f::LLVM.Function) -> Bool

Turn a load through a phi of root-array pointers back into a phi of loads.

Julia 1.13.1+ keeps the inline GC roots of a split value lazily, as a pointer
into whatever roots array already holds them (`jl_gc_roots_t`), so the roots a
phi merges may be loaded right in its predecessors: from the roots argument of the
function on one edge, from a local roots alloca on another. LLVM's instcombine
then folds that phi of loads into one load of a `phi ptr` of the arrays. Enzyme
promotes every alloca of the augmented primal to a heap allocation and cannot
push that address-space change through a phi whose other operands are not
allocas ("Illegal address space propagation"). Sinking the load back into the
predecessors gives the alloca only plain loads again.

Only rewrite what is certainly equivalent: a `phi ptr` in address space 0 with an
alloca among its incoming values, whose users are all non-atomic loads of tracked
pointers, in its own block or in a successor whose only predecessor it is, that no
memory write precedes. Each load is re-created before the terminator of every
predecessor. That load is speculative on an edge whose predecessor has other
successors, and on every edge when the original load is in the successor, so it is
then only done for a pointer that is always dereferenceable: an alloca, or an
argument whose `dereferenceable` bytes cover it.
"""
function unfold_root_phi_loads!(f::LLVM.Function)::Bool
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    changed = false
    for bb in f.blocks
        for phi in collect(bb.instructions)
            isa(phi, LLVM.PHIInst) || continue
            pty = phi.value_type
            (isa(pty, LLVM.PointerType) && pty.addrspace == 0) || continue

            incs = collect(phi.incoming)
            any(((v, _),) -> isa(first(get_base_and_offset(v)), LLVM.AllocaInst), incs) || continue

            # The users: loads of tracked pointers, directly or through a GEP
            # with constant indices, before any write. They may sit in this
            # block, or in a successor whose only predecessor it is (a split
            # critical edge).
            accesses = Tuple{LLVM.LoadInst, Union{Nothing, LLVM.GetElementPtrInst}}[]
            ok = true
            for u in phi.uses
                inst = u.user
                if isa(inst, LLVM.GetElementPtrInst) && root_block_after(inst, bb) &&
                        inst.operands[1] == phi && all(isa(op, LLVM.ConstantInt) for op in @view inst.operands[2:end])
                    for u2 in inst.uses
                        ld = u2.user
                        if !(root_load_in(ld, inst, inst.parent, T_prjlvalue))
                            ok = false
                            break
                        end
                        push!(accesses, (ld, inst))
                    end
                elseif root_block_after(inst, bb) && root_load_in(inst, phi, inst.parent, T_prjlvalue)
                    push!(accesses, (inst, nothing))
                else
                    ok = false
                end
                ok || break
            end
            (ok && !isempty(accesses)) || continue
            # A write before one of the loads could change what they read: none
            # in this block after the phi, and none in a load's own block before it.
            for inst in bb.instructions
                root_path_may_write(inst) || continue
                # The first write in this block: a load in a successor, or
                # after it in this block, may read what it wrote.
                for (ld, _) in accesses
                    if ld.parent != bb || comes_before(inst, ld)
                        ok = false
                        break
                    end
                end
                break
            end
            for (ld, _) in accesses
                ld.parent == bb && continue
                for inst in ld.parent.instructions
                    root_path_may_write(inst) || continue
                    if comes_before(inst, ld)
                        ok = false
                    end
                    break
                end
            end
            ok || continue

            # A speculative load needs an always dereferenceable pointer.
            hoisted = any(((ld, _),) -> ld.parent != bb, accesses)
            for (v, pred) in incs
                nsucc = length(collect(pred.terminator.successors))
                if (hoisted || nsucc != 1) && !dereferenceable_root_ptr(v)
                    ok = false
                    break
                end
            end
            ok || continue

            builder = LLVM.IRBuilder()
            for (ld, gep) in accesses
                newphi = let
                    position!(builder, LLVM.before(phi))
                    phi!(builder, T_prjlvalue, ld.name)
                end
                done = Dict{LLVM.BasicBlock, LLVM.LoadInst}()
                for (v, pred) in incs
                    nld = get!(done, pred) do
                        position!(builder, LLVM.before(pred.terminator))
                        ptr = v
                        if gep !== nothing
                            elty = gep.source_element_type
                            inds = LLVM.Value[op for op in @view gep.operands[2:end]]
                            ptr = if gep.inbounds
                                inbounds_gep!(builder, elty, v, inds)
                            else
                                gep!(builder, elty, v, inds)
                            end
                        end
                        nld = load!(builder, T_prjlvalue, ptr)
                        nld.alignment = ld.alignment
                        copy_metadata!(nld, ld)
                        nld
                    end
                    push!(newphi.incoming, (nld, pred))
                end
                # Memory metadata such as `!tbaa` is not allowed on a phi.
                for k in ("enzyme_type", "enzyme_inactive", "enzyme_active")
                    if haskey(ld.metadata, k)
                        newphi.metadata[k] = ld.metadata[k]
                    end
                end
                replace_uses!(ld, newphi)
                LLVM.erase!(ld)
            end
            for (_, gep) in accesses
                if gep !== nothing && isempty(collect(gep.uses))
                    LLVM.erase!(gep)
                end
            end
            @assert isempty(collect(phi.uses))
            LLVM.erase!(phi)
            dispose(builder)
            changed = true
        end
    end
    return changed
end

"""
    root_block_after(inst, bb)

Whether `inst` is in `bb`, or in a successor of `bb` that has no other
predecessor, so that `bb` runs right before it.
"""
function root_block_after(@nospecialize(inst::LLVM.Value), bb::LLVM.BasicBlock)::Bool
    isa(inst, LLVM.Instruction) || return false
    ib = inst.parent
    ib == bb && return true
    preds = ib.predecessors
    return length(preds) == 1 && first(preds) == bb
end

"""
    root_path_may_write(inst) -> Bool

Whether `inst` may write memory. Unlike `mayWriteToMemory`, which only reads the
attributes of the call site, a call is also known not to write when its callee is
read-only, as for intrinsics such as `llvm.smax` that LLVM leaves between a phi
and the loads it moved into a successor.
"""
function root_path_may_write(@nospecialize(inst::LLVM.Instruction))::Bool
    mayWriteToMemory(inst) || return false
    if isa(inst, LLVM.CallInst)
        callee = inst.called_operand
        if isa(callee, LLVM.Function) && is_readonly(callee)
            return false
        end
    end
    return true
end

"""
    dereferenceable_root_ptr(v) -> Bool

Whether a pointer-sized load from `v` is safe even where the program would not
have loaded from it: `v` points into an alloca, or at a constant offset into an
argument whose `dereferenceable` attribute covers the load.
"""
function dereferenceable_root_ptr(@nospecialize(v::LLVM.Value))::Bool
    base, offset = get_base_and_offset(v)
    isa(base, LLVM.AllocaInst) && return true
    isa(base, LLVM.Argument) || return false
    offset >= 0 || return false
    f = base.parent
    idx = findfirst(==(base), collect(f.parameters))
    idx === nothing && return false
    for attr in collect(f.parameter_attributes[idx])
        if isa(attr, LLVM.EnumAttribute) && attr.kind == :dereferenceable
            return offset + sizeof(Int) <= attr.value
        end
    end
    return false
end

# Julia may box an immutable for a dynamic call with one full memcpy of its
# payload. Returns the box and the pointer the payload is copied from.
function boxed_payload_copy(inst::LLVM.CallInst)
    fn = inst.called_operand
    fn isa LLVM.Function && fn.intrinsic == LLVM.Intrinsic("llvm.memcpy") || return nothing
    dst, src, len, volatile = inst.arguments
    len isa LLVM.ConstantInt && is_zero(volatile) || return nothing
    box, _ = get_base_and_offset(dst; offsetAllowed = false)
    called_function_name(box) == "julia.gc_alloc_obj" && len == box.arguments[2] || return nothing
    return box, src
end

# Julia may box a by-reference argument for a dynamic call with one full memcpy.
function boxed_argument_copy(inst::LLVM.CallInst)
    pair = boxed_payload_copy(inst)
    pair === nothing && return nothing
    box, src = pair
    arg, _ = get_base_and_offset(src; offsetAllowed = false)
    arg isa LLVM.Argument || return nothing
    return box, arg
end

# In particular, a nested derivative may see the primal box saved on an inner
# tape. Copy the fields individually so the outer pass can give a constant
# reference its own shadow. Only split copies whose references travel inline.
function split_boxed_argument_copies!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    for fn in mod.functions
        fn.intrinsic == LLVM.Intrinsic("llvm.memcpy") || continue
        for copy in collect(fn.users)
            copy isa LLVM.CallInst || continue
            pair = boxed_argument_copy(copy)
            pair === nothing && continue
            box, arg = pair
            known, T, cc = abs_typeof(arg, enzyme_ctx)
            known && cc == GPUCompiler.BITS_REF && isconcretetype(T) && !ismutabletype(T) || continue
            known_box, BT, _ = abs_typeof(box, enzyme_ctx)
            known_box && BT === T || continue
            ty = convert(LLVMType, T)
            any_jltypes(ty) && iszero(inline_roots_type(ty)) || continue
            dst, src, len = copy.arguments
            LLVM.storage_size(mod.datalayout, ty) == convert(Int, len) || continue
            @dispose b = LLVM.IRBuilder() begin
                position!(b, LLVM.before(copy))
                from = pointercast!(b, src, LLVM.PointerType(ty, src.value_type.addrspace))
                to = pointercast!(b, dst, LLVM.PointerType(ty, dst.value_type.addrspace))
                copy_struct_into!(b, ty, to, from, true)
            end
            LLVM.erase!(copy)
        end
    end
    return nothing
end

# SROA can split a floating-point value that passes through a union slot into
# its integer halves, `trunc(bitcast V)` and `trunc(lshr(bitcast V, N))`, and
# store them into the two halves of its destination. Julia 1.10 does so when it
# boxes the Float64 arm of a `Union{Float32, Float64}` value, as `collect` of a
# generator of both does. Type analysis cannot type those halves, and no
# derivative rule shifts the bits of a float, so store V itself instead.
function merge_split_float_stores!(mod::LLVM.Module)
    LLVM.byteorder(mod.datalayout) == LLVM.API.LLVMLittleEndian || return nothing
    for f in mod.functions, bb in f.blocks
        # The half stores since the last instruction that may touch memory.
        halves = LLVM.StoreInst[]
        for inst in collect(bb.instructions)
            if inst isa LLVM.StoreInst
                if split_float_half(inst) === nothing
                    empty!(halves)
                    continue
                end
                other = matching_float_half(halves, inst)
                if other === nothing
                    push!(halves, inst)
                    continue
                end
                first_half = halves[other]
                deleteat!(halves, other)
                merge_float_halves!(first_half, inst)
            elseif inst isa Union{
                    LLVM.LoadInst, LLVM.CallInst, LLVM.InvokeInst, LLVM.FenceInst,
                    LLVM.AtomicRMWInst, LLVM.AtomicCmpXchgInst,
                }
                empty!(halves)
            end
        end
    end
    return nothing
end

# For a store of one half of a floating-point value's bits: the value, whether
# it is the high half, the half's bitcast and shift, and the base and byte
# offset of the address it stores to.
function split_float_half(st::LLVM.StoreInst)
    (LLVM.isatomic(st) || Bool(LLVM.API.LLVMGetVolatile(st))) && return nothing
    val, ptr = st.operands
    val isa LLVM.TruncInst || return nothing
    half_bits = LLVM.width(val.value_type)
    bits = val.operands[1]
    shift = nothing
    if bits isa LLVM.LShrInst
        amount = bits.operands[2]
        amount isa LLVM.ConstantInt && convert(Int, amount) == half_bits || return nothing
        shift = bits
        bits = bits.operands[1]
    end
    bits isa LLVM.BitCastInst || return nothing
    whole = bits.operands[1]
    whole.value_type isa LLVM.FloatingPointType || return nothing
    LLVM.width(bits.value_type) == 2 * half_bits || return nothing
    base, offset = get_base_and_offset(ptr)
    return (; whole, high = shift !== nothing, bits, shift, base, offset, bytes = half_bits ÷ 8)
end

# The index in `halves` of the store of the other half of the value `st` stores
# a half of, at the adjacent place, or `nothing`.
function matching_float_half(halves::Vector{LLVM.StoreInst}, st::LLVM.StoreInst)
    h = split_float_half(st)::NamedTuple
    for (i, other) in enumerate(halves)
        o = split_float_half(other)::NamedTuple
        o.whole == h.whole && o.high != h.high && o.base == h.base || continue
        o.offset == (h.high ? h.offset - h.bytes : h.offset + h.bytes) && return i
    end
    return nothing
end

# Replace the two half stores by one store of the whole value at the place of
# the low half, where the later of the two stood, and erase the bit slices
# nothing else reads.
function merge_float_halves!(first_half::LLVM.StoreInst, second_half::LLVM.StoreInst)
    h = split_float_half(second_half)::NamedTuple
    low = h.high ? first_half : second_half
    high = h.high ? second_half : first_half
    # The low half's truncation, the high half's.
    slices = LLVM.Value[low.operands[1], high.operands[1]]
    @dispose b = LLVM.IRBuilder() begin
        position!(b, LLVM.before(second_half))
        ptr = low.operands[2]
        ptr = pointercast!(b, ptr, LLVM.PointerType(h.whole.value_type, ptr.value_type.addrspace))
        st = store!(b, h.whole, ptr)
        LLVM.alignment!(st, LLVM.alignment(low))
        md = LLVM.metadata(second_half)
        haskey(md, LLVM.MD_dbg) && (LLVM.metadata(st)[LLVM.MD_dbg] = md[LLVM.MD_dbg])
    end
    LLVM.erase!(first_half)
    LLVM.erase!(second_half)
    # Each slice once, users before what they read: the two truncations, the
    # shift, then the bitcast they share.
    push!(slices, slices[2].operands[1], h.bits)
    for val in slices
        isempty(LLVM.uses(val)) && LLVM.erase!(val)
    end
    return nothing
end

# A Julia by-reference immutable argument and its separate roots array contain
# the references the caller supplied. LLVM can copy one of those fields into a
# freshly boxed object as a machine integer. Keep it GC-tracked, and read it
# before the allocation so reverse mode can obtain a separate zero shadow
# without calling the collector during object initialization.
function restore_boxed_reference_copies!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    split_boxed_argument_copies!(mod, enzyme_ctx)
    layout = mod.datalayout
    tracked = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    init_blocks = Set{LLVM.BasicBlock}()
    for name in GC_OBJECT_ALLOCATORS
        haskey(mod.functions, name) || continue
        allocator = mod.functions[name]
        for call in allocator.users
            call isa LLVM.CallInst && call.called_operand == allocator && push!(init_blocks, call.parent)
        end
    end
    for bb in init_blocks
        first_alloc = nothing
        fresh = Set{LLVM.Value}()
        for inst in collect(bb.instructions)
            if called_function_name(inst) in GC_OBJECT_ALLOCATORS
                first_alloc === nothing && (first_alloc = inst)
                push!(fresh, inst)
            elseif first_alloc !== nothing
                if inst isa Union{LLVM.FenceInst, LLVM.AtomicCmpXchgInst, LLVM.AtomicRMWInst} ||
                        (inst isa LLVM.LoadInst && (LLVM.isatomic(inst) || Bool(LLVM.API.LLVMGetVolatile(inst))))
                    first_alloc = nothing
                    empty!(fresh)
                elseif inst isa LLVM.LoadInst
                    restore_boxed_reference_copy!(inst, first_alloc, fresh, tracked, layout, enzyme_ctx)
                elseif root_path_may_write(inst)
                    dst = written_pointer(inst)
                    if dst === nothing || !(first(get_base_and_offset(dst)) in fresh)
                        first_alloc = nothing
                        empty!(fresh)
                    end
                end
            end
        end
    end
    return nothing
end

function restore_boxed_reference_copy!(ld::LLVM.LoadInst, first_alloc::LLVM.CallInst, fresh, tracked, layout, enzyme_ctx)
    ty = ld.value_type
    integer_copy = ty == LLVM.IntType(8 * sizeof(Int))
    (integer_copy || ty == tracked) || return
    (LLVM.isatomic(ld) || Bool(LLVM.API.LLVMGetVolatile(ld)) || haskey(ld.metadata, "range")) && return
    src = ld.operands[1]
    base, off = get_base_and_offset(src)
    base isa LLVM.Argument && dereferenceable_root_ptr(src) || return
    f = base.parent
    idx = findfirst(==(base), collect(f.parameters))::Int
    if haskey(f.parameter_attributes[idx], "enzymejl_rooted_typ")
        iszero(rem(off, sizeof(Int))) || return
    else
        ok, T, cc = abs_typeof(base, enzyme_ctx)
        ok && cc == GPUCompiler.BITS_REF && isconcretetype(T) && !ismutabletype(T) || return
        lt = convert(LLVMType, T)
        inline_roots_type(lt) == 0 && off in tracked_pointer_offsets!(Int[], layout, lt) || return
    end
    stores = LLVM.StoreInst[]
    for st in ld.users
        st isa LLVM.StoreInst && st.operands[1] == ld || continue
        dst, offset = get_base_and_offset(st.operands[2])
        dst in fresh || continue
        if integer_copy
            ok, T, _ = abs_typeof(dst, enzyme_ctx)
            ok && isconcretetype(T) && !ismutabletype(T) || continue
            offset in tracked_pointer_offsets!(Int[], layout, convert(LLVMType, T)) || continue
        end
        push!(stores, st)
    end
    isempty(stores) && return
    @dispose b = LLVM.IRBuilder() begin
        position!(b, LLVM.before(first_alloc))
        as = base.value_type.addrspace
        bytes = pointercast!(b, base, LLVM.PointerType(LLVM.Int8Type(), as))
        p = gep!(b, LLVM.Int8Type(), bytes, [LLVM.ConstantInt(off)])
        ptr = pointercast!(b, p, LLVM.PointerType(tracked, as))
        ref = load!(b, tracked, ptr)
        ref.alignment = ld.alignment
        copy_metadata!(ref, ld)
        # A noalias scope may have been introduced after the allocation.
        for key in ("alias.scope", "noalias")
            haskey(ref.metadata, key) && delete!(ref.metadata, key)
        end
        for st in stores
            position!(b, LLVM.before(st))
            dst = st.operands[2]
            st.operands[2] = pointercast!(b, dst, LLVM.PointerType(tracked, dst.value_type.addrspace))
            st.operands[1] = ref
        end
    end
    isempty(ld.uses) && LLVM.erase!(ld)
    return nothing
end

"""
    root_load_in(inst, ptr, bb, T_prjlvalue)

Whether `inst` is a plain (non-volatile, non-atomic) load of a tracked pointer
from `ptr`, placed in the block `bb`.
"""
function root_load_in(@nospecialize(inst::LLVM.Value), @nospecialize(ptr::LLVM.Value), bb::LLVM.BasicBlock, T_prjlvalue::LLVM.LLVMType)::Bool
    return isa(inst, LLVM.LoadInst) && inst.parent == bb &&
        inst.operands[1] == ptr && inst.value_type == T_prjlvalue &&
        !inst.volatile && !LLVM.isatomic(inst)
end

function cfunc_call_users(unspec::LLVM.Function)
    calls = LLVM.CallInst[]
    worklist = LLVM.Value[unspec]
    seen = Set{LLVM.Value}(worklist)
    while !isempty(worklist)
        v = pop!(worklist)
        for u in v.uses
            user = u.user
            if isa(user, LLVM.CallInst) && user.called_operand == v
                push!(calls, user)
            elseif isa(user, LLVM.PHIInst) && !(user in seen)
                push!(seen, user)
                push!(worklist, user)
            end
        end
    end
    return calls
end

"""
    rewrite_abi_converter_calls!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)

Julia 1.12+ lowers `@cfunction` to a world-age-guarded dispatch site that calls
`jl_get_abi_converter` to obtain a callable pointer for the target in the
current world. That runtime resolver picks a code instance from the native JIT
cache, which is the wrong one for GPUCompiler-emitted code: both its owner
(`ci->owner`) and its ABI (compiled with `gcstack_arg = true`, i.e. pgcstack in
the swiftself register) differ from this module (`gcstack_arg = false`), so the
raw specsig pointer handed back is called with a mismatched ABI and reads a
garbage GC stack out of the swiftself register (#3284).

Rewrite each such site to act like `jl_apply_generic` instead: Julia's codegen
already emitted an in-module `unspecialized` dispatcher thunk for every site
(stored in the cfuncdata global) that boxes the arguments and dispatches via
`jl_apply_generic`. That thunk was compiled with this module's own ABI and
resolves the callee from the correct cache in the current world, so replace
every `jl_get_abi_converter` call with it and let the world-age guard fold
away.

Also record the thunk's declared return type and signature from `cfuncdata` as
`enzymejl_rt` / `enzymejl_sigt` (plus any `sret`-union or `returnRoots`
attributes), since the thunk has no `MethodInstance` and `set_module_types!`
needs those types to attach `enzymejl_rooted_typ` and parameter type metadata.
"""
function rewrite_abi_converter_calls!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    for fname in ("jl_get_abi_converter", "ijl_get_abi_converter")
        if !haskey(mod.functions, fname)
            continue
        end
        f = mod.functions[fname]
        for u in collect(f.uses)
            ci = u.user
            if !isa(ci, LLVM.CallInst) || ci.called_operand != f
                continue
            end
            # `jl_get_abi_converter(ct, data)` on 1.13+, `(ct, fptr, last_world, data)`
            # on 1.12; the last argument is the cfuncdata global in both.
            data = ci.arguments[end]
            if !isa(data, LLVM.GlobalVariable)
                error("Enzyme internal error: expected cfuncdata global as last argument of $fname in $(string(ci))")
            end
            init = data.initializer
            nslots = length(init.operands)
            # struct cfuncdata_t: the unspecialized thunk is the 3rd field on 1.12
            # ([plast_codeinst, last_codeinst, unspecialized, declrt, sigt, flags]) and
            # the 5th on 1.13+ ([fptr, last_world, plast_codeinst, last_codeinst,
            # unspecialized, declrt, sigt, flags]).
            slot = nslots == 6 ? 3 : nslots == 8 ? 5 : error("Enzyme internal error: unknown cfuncdata layout with $nslots slots in $(string(data))")
            unspec = init.operands[slot]
            if !isa(unspec, LLVM.Function)
                error("Enzyme internal error: cfuncdata of $fname has no unspecialized dispatcher in $(string(data))")
            end
            has_rt, declrt = absint_slot(init.operands[slot + 1], enzyme_ctx, ci)
            has_sig, sigt = absint_slot(init.operands[slot + 2], enzyme_ctx, ci)
            replace_uses!(ci, unspec)
            LLVM.erase!(ci)
            if has_rt && has_sig && declrt isa Type && sigt isa DataType && sigt <: Tuple && !isempty(sigt.parameters)
                if !haskey(unspec.function_attributes, "enzymejl_rt")
                    push!(
                        unspec.function_attributes,
                        StringAttribute("enzymejl_rt", string(convert(UInt, unsafe_to_pointer(declrt)))),
                    )
                    push!(
                        unspec.function_attributes,
                        StringAttribute("enzymejl_sigt", string(convert(UInt, unsafe_to_pointer(sigt)))),
                    )
                    fixup_1p12_sret!(unspec)
                end
                _, _, returnRoots0 = get_return_info(declrt)
                calls = (is_sret_union(declrt) || returnRoots0 !== nothing) ? cfunc_call_users(unspec) : LLVM.CallInst[]
                if is_sret_union(declrt)
                    attr = StringAttribute("enzymejl_sret_union_bytes", string(union_alloca_type(declrt)))
                    push!(unspec.parameter_attributes[1], attr)
                    for call in calls
                        push!(call.argument_attributes[1], attr)
                    end
                end
                if returnRoots0 !== nothing
                    attr = StringAttribute("enzymejl_returnRoots", string(return_roots_count(returnRoots0)))
                    push!(unspec.parameter_attributes[2], attr)
                    for call in calls
                        push!(call.argument_attributes[2], attr)
                    end
                end
            end
        end
    end
    return nothing
end

"""
    memoryref_root_load(call::LLVM.CallInst)

The root operand of `julia.gc_loaded(root, data)` when both operands are loads of the two
fields of one `MemoryRef` (`ptr_or_offset`, then `mem`, the next pointer-sized word), and
`nothing` otherwise.

From Julia 1.11 an element read loads both fields of the array's `MemoryRef` and joins them
in `julia.gc_loaded`. Where storage is stable, `force_recompute!` recomputes the data pointer
in the reverse pass. libEnzyme then recomputes `julia.gc_loaded` too, so it needs the root
there. Left cacheable,
that root, or its shadow, went on the tape whenever a later write might overwrite the memory
holding the `MemoryRef`. The two fields are only ever written together, so reloading the
data pointer already assumes the `mem` field is unchanged as well, and the tape kept a root
for a pointer it no longer roots. A recursive function's tape is a heap object, so that one
cached root cost an allocation per recursive call: 48 bytes per node of Base's pairwise
`mapreduce_impl` over a `SubArray`, on every Reverse call.
"""
function memoryref_root_load(call::LLVM.CallInst)
    ops = call.operands
    root = ops[1]
    data = ops[2]
    if isa(data, LLVM.BitCastInst)
        data = data.operands[1]
    end
    isa(root, LLVM.LoadInst) || return nothing
    isa(data, LLVM.LoadInst) || return nothing
    root_base, root_offset = get_base_and_offset(root.operands[1])
    data_base, data_offset = get_base_and_offset(data.operands[1])
    root_base == data_base || return nothing
    root_offset == data_offset + sizeof(Ptr{Cvoid}) || return nothing
    return root
end

"""
    cache_memoryref_pointer_integers(value)

Keep integer addresses derived from a recomputed MemoryRef data pointer when the reverse
pass needs them. Julia's bounds checks compute offsets relative to the Memory's data
pointer. A later sizehint! can change the primal Array's MemoryRef, so recomputing only
one address in that subtraction gives an offset into a different allocation. This also
occurs when reversing the pointer arithmetic generated by an inner Forward pass.

Cache the integer uses, rather than the pointer or its GC root: ordinary recursive
reductions must still recompute their MemoryRef loads without allocating rooted tapes.
"""
function cache_memoryref_pointer_integers(value::LLVM.Value)
    seen = Set{LLVM.Value}()
    work = LLVM.Value[value]
    while !isempty(work)
        value = pop!(work)
        value in seen && continue
        push!(seen, value)
        for use in value.uses
            user = use.user
            if user isa LLVM.PtrToIntInst
                user.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
            elseif user isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst, LLVM.PHIInst, LLVM.SelectInst}
                push!(work, user)
            end
        end
    end
    return nothing
end

# LLVM can reassociate a MemoryRef byte offset (data - base) + index into
# (index - base) + data, or split that sum across two byte GEPs. Group the
# two addresses so Enzyme can recognize their difference as a displacement.
function regroup_memoryref_offset!(gep::LLVM.GetElementPtrInst, intptr::LLVM.IntegerType)
    length(gep.operands) == 2 && gep.source_element_type == LLVM.Int8Type() || return
    ptr, offset = gep.operands
    offset.value_type == intptr || return
    split = ptr isa LLVM.GetElementPtrInst
    loaded = split ? ptr.operands[1] : ptr
    called_function_name(loaded) == "julia.gc_loaded" || return
    if split
        length(ptr.operands) == 2 && ptr.source_element_type == LLVM.Int8Type() || return
        delta = ptr.operands[2]
        delta.value_type == intptr || return
        data = offset
        original = gep
    else
        original = nodecayed_strip(offset)
        original isa LLVM.AddInst || return
        delta, data = original.operands
    end
    if data isa LLVM.SubInst
        delta, data = data, delta
    end
    delta isa LLVM.SubInst && data isa LLVM.PtrToIntInst || return
    index, base = delta.operands
    base isa LLVM.PtrToIntInst && base.operands[1] == loaded.operands[2] || return
    index isa LLVM.PtrToIntInst && return

    @dispose b = IRBuilder() begin
        position!(b, LLVM.before(original))
        # Use wrapping arithmetic because the original flags apply to different operands.
        distance = sub!(b, data, base)
        replacement = add!(b, distance, index)
        if split
            replacement = gep!(b, LLVM.Int8Type(), loaded, [replacement])
        end
        copy_metadata!(replacement, original)
        replace_uses!(original, replacement)
    end
    LLVM.erase!(original)
    split && isempty(ptr.uses) && LLVM.erase!(ptr)
    isempty(delta.uses) && LLVM.erase!(delta)
    return
end

# In a separate reverse function, Enzyme can reload a shadow MemoryRef at
# entry, before reversing the growth that replaced it. In that case the
# reverse of an earlier store reads the wrong Memory, even though the rule
# restored the header. Let Enzyme's overwrite analysis decide which loads
# need a tape in callers of storage-changing rules, including callers that
# reach one through a helper. Keep recomputation in read-only callees such
# as pairwise reductions.
# The reverse of such a rule changes the header, too: it sets the shadow back.
# If that is differentiated again, nothing undoes this for the shadow of the
# shadow, and a reloaded header leads to the wrong Memory.
function storage_change_callers(mod::LLVM.Module)
    callers = Set{LLVM.Function}()
    @static if VERSION >= v"1.11-"
        work = LLVM.Function[]
        for f in mod.functions
            mi = function_method_instance(f)
            mi === nothing && continue
            params = (Base.unwrap_unionall(mi.specTypes)::DataType).parameters::Core.SimpleVector
            isempty(params) && continue
            F = params[1]
            if F === typeof(Enzyme.restore_array_storage_shadow)
                push!(callers, f)
                push!(work, f)
                continue
            end
            haskey(f.function_attributes, "enzyme_math") || continue
            if F === typeof(Core.kwcall) && length(params) >= 3
                F = params[3]
            end
            F isa Type && F <: Union{Enzyme.ArrayStorageChange, Interpreter.RecordStorage} && push!(work, f)
        end
        add_callers!(callers, work)
    end
    return callers
end

# Adds the functions that call one of `work`, directly or through others.
function add_callers!(callers::Set{LLVM.Function}, work::Vector{LLVM.Function})::Nothing
    while !isempty(work)
        for inst in pop!(work).users
            inst isa LLVM.CallInst || continue
            caller = inst.parent.parent
            caller in callers && continue
            push!(callers, caller)
            push!(work, caller)
        end
    end
    return nothing
end

# Run the forward part of each function that can reach a storage-changing rule where the call is. Otherwise the shadow
# already holds derivatives of what comes later, and the rule would take them for seeds. A call that Julia resolves when
# the program runs can reach one, too, unless it only makes an exception.
function split_storage_changes!(mod::LLVM.Module, callers::Set{LLVM.Function})::Set{LLVM.Function}
    functions = copy(callers)
    @static if VERSION >= v"1.11-"
        for name in ("julia.call", "julia.call2")
            haskey(mod.functions, name) || continue
            for inst in mod.functions[name].users
                inst isa LLVM.CallInst && dynamic_call_operands(inst) !== nothing || continue
                inst.parent.terminator isa LLVM.UnreachableInst || push!(functions, inst.parent.parent)
            end
        end
        add_callers!(functions, collect(functions))
        for f in functions
            push!(f.function_attributes, StringAttribute("enzyme_split_reverse"))
        end
    end
    return functions
end

function force_recompute!(mod::LLVM.Module)
    intptr = LLVM.intptr(mod.datalayout, 13)
    callers = storage_change_callers(mod)
    # A call that Julia resolves when the program runs can change an array, too.
    changes = split_storage_changes!(mod, callers)
    for f in mod.functions, bb in f.blocks
        iter = LLVM.API.LLVMGetFirstInstruction(bb)
        while iter != C_NULL
            inst = LLVM.Instruction(iter)
            iter = LLVM.API.LLVMGetNextInstruction(iter)
            if inst isa LLVM.GetElementPtrInst && inst.value_type isa LLVM.PointerType && inst.value_type.addrspace == 13
                regroup_memoryref_offset!(inst, intptr)
            end
            if isa(inst, LLVM.CallInst)
                cf = inst.called_operand
                if isa(cf, LLVM.Function) && cf.name == "julia.gc_loaded"
                    root = memoryref_root_load(inst)
                    if root !== nothing && !(f in changes)
                        root.metadata["enzyme_nocache"] = MDNode(LLVM.Metadata[])
                    end
                end
            end
            if isa(inst, LLVM.LoadInst)
                has_loaded = false
                for u in inst.uses
                    v = u.user
                    if isa(v, LLVM.CallInst)
                        cf = v.called_operand
                        if isa(cf, LLVM.Function) && cf.name == "julia.gc_loaded" && v.operands[2] == inst
                            has_loaded = true
                            break
                        end
                    end
                    if isa(v, LLVM.BitCastInst)
                        for u2 in v.uses
                            v2 = u2.user
                            if isa(v2, LLVM.CallInst)
                                cf = v2.called_operand
                                if isa(cf, LLVM.Function) && cf.name == "julia.gc_loaded" && v2.operands[2] == v
                                    has_loaded = true
                                    break
                                end
                            end
                        end
                    end
                end
                if has_loaded
                    cache_memoryref_pointer_integers(inst)
                    if !(f in changes)
                        inst.metadata["enzyme_nocache"] = MDNode(LLVM.Metadata[])
                    end
                end
            end
            if isa(inst, LLVM.CallInst)
                cf = inst.called_operand
                if isa(cf, LLVM.Function)
                    if cf.name == "llvm.julia.gc_preserve_begin"
                        has_use = false
                        for u2 in inst.uses
                            has_use = true
                            break
                        end
                        if !has_use
                            eraseInst(bb, inst)
                        end
                    end
                end
            end
        end
    end
    # The rule for a call resolved at run time asks for the growth frame itself, and registers no vector in this module.
    return !isempty(callers)
end

function permit_inlining!(f::LLVM.Function)
    for bb in f.blocks, inst in bb.instructions
        # remove illegal invariant.load and jtbaa_const invariants
        if isa(inst, LLVM.LoadInst)
            md = inst.metadata
            if haskey(md, LLVM.MD_tbaa)
                modified = LLVM.Metadata(
                    ccall(
                        (:EnzymeMakeNonConstTBAA, API.libEnzyme),
                        LLVM.API.LLVMMetadataRef,
                        (LLVM.API.LLVMMetadataRef,),
                        md[LLVM.MD_tbaa],
                    ),
                )
                setindex!(md, modified, LLVM.MD_tbaa)
            end
            if haskey(md, LLVM.MD_invariant_load)
                delete!(md, LLVM.MD_invariant_load)
            end
        end
    end
    return
end

function addNA(@nospecialize(inst::LLVM.Instruction), @nospecialize(node::LLVM.Metadata), MD::LLVM.MDKind)
    md = inst.metadata
    next = nothing
    if haskey(md, MD)
        next = LLVM.MDNode(Metadata[node, md[MD].operands...])
    else
        next = LLVM.MDNode(Metadata[node])
    end
    return setindex!(md, next, MD)
end

# Put the loads of `addrspace(13)` pointers, the data pointers of arrays, in an alias scope of
# their own, and declare every other load and store disjoint from them.
#
# Only a store could change such a pointer, but the other loads need the declaration too. A
# derivative updates a shadow in place, with a load and a store of one address, and LLVM's alias
# set tracker (before LLVM 18) keeps the `noalias` scopes of an address only while all its
# accesses carry the same list. A scope that only the store has would discard those both share,
# such as the one that separates the program's memory from the tape of a split derivative, and
# the loop would not be vectorized.
function addr13NoAlias(mod::LLVM.Module)
    ctx = mod.context
    dom = API.EnzymeAnonymousAliasScopeDomain("addr13", ctx)
    scope = API.EnzymeAnonymousAliasScope(dom, "na_addr13")
    aliasscope = noalias = scope
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.StoreInst)
            addNA(inst, noalias, LLVM.MD_noalias)
        elseif isa(inst, LLVM.CallInst)
            fn = inst.called_operand
            if isa(fn, LLVM.Function)
                name = fn.name
                if startswith(name, "llvm.memcpy") || startswith(name, "llvm.memmove")
                    addNA(inst, noalias, LLVM.MD_noalias)
                end
            end
        elseif isa(inst, LLVM.LoadInst)
            ty = inst.value_type
            if isa(ty, LLVM.PointerType) && ty.addrspace == 13
                addNA(inst, aliasscope, LLVM.MD_alias_scope)
            else
                addNA(inst, noalias, LLVM.MD_noalias)
            end
        end
    end
    return true
end

## given code like
#  %a = alloca
#  ...                          (nothing stores to, sets, or copies into %a)
#  memcpy(%dst, %a + off, n)
# the copy reads only undefined bytes, so dropping it is a refinement of the
# program. Julia 1.13 emits exactly this for the tracked slots of an aggregate
# whose roots travel separately: SROA leaves the slice of the data half that
# would hold them unwritten and unread, but still copies it into the destination.
# There is no type to be found for such bytes, so type analysis cannot type the
# copy; see #3589.
function erase_memcpy_from_undef!(mod::LLVM.Module)
    memcpy = LLVM.Intrinsic("llvm.memcpy")
    memmove = LLVM.Intrinsic("llvm.memmove")
    lstart = LLVM.Intrinsic("llvm.lifetime.start")
    lend = LLVM.Intrinsic("llvm.lifetime.end")
    for f in mod.functions
        isempty(f.blocks) && continue
        todel = Set{LLVM.Instruction}()
        for alloca in first(f.blocks).instructions
            isa(alloca, LLVM.AllocaInst) || continue
            todo = LLVM.Value[alloca]
            copies = LLVM.Instruction[]
            written = false
            while !isempty(todo) && !written
                cur = pop!(todo)
                for u in cur.uses
                    user = u.user
                    if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                            isa(user, LLVM.GetElementPtrInst)
                        push!(todo, user)
                        continue
                    end
                    if isa(user, LLVM.LoadInst)
                        continue
                    end
                    if isa(user, LLVM.CallInst) && isa(user.called_operand, LLVM.Function)
                        intr = user.called_operand.intrinsic
                        if intr == lstart || intr == lend
                            continue
                        end
                        if (intr == memcpy || intr == memmove) &&
                                user.operands[2] == cur && user.operands[1] != cur
                            push!(copies, user)
                            continue
                        end
                    end
                    # a store, memset, copy into it, or an escape
                    written = true
                    break
                end
            end
            if !written
                union!(todel, copies)
            end
        end
        for inst in todel
            eraseInst(inst.parent, inst)
        end
    end
    return
end

# Alignment in bytes of argument `idx` (1-based) of a memory intrinsic call,
# from its `align` parameter attribute; 1 if there is none.
function memcpy_operand_alignment(call::LLVM.CallInst, idx::Int)
    attr = LLVM.API.LLVMGetCallSiteEnumAttribute(
        call,
        LLVM.API.LLVMAttributeIndex(idx),
        LLVM.API.LLVMGetEnumAttributeKindForName("align", 5),
    )
    attr == C_NULL && return 1
    return Int(LLVM.API.LLVMGetEnumAttributeValue(attr))
end

# Tell Enzyme the type of `src`, a load that copies a value from memory of a known Julia type.
function type_copied_value!(src::LLVM.LoadInst, world::UInt, enzyme_ctx::EnzymeContext, dl::LLVM.DataLayout, ctx::LLVM.Context, seen::TypeTreeTable)::Nothing
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    legal, source_typ, byref = abs_typeof(src, enzyme_ctx)
    codegen_typ = src.value_type
    if legal
        codegen_typ isa Union{LLVM.PointerType, LLVM.IntegerType} || @assert byref == GPUCompiler.BITS_VALUE

        ec = typetree_in_world(world, source_typ, ctx, string(dl), seen)
        if byref == GPUCompiler.MUT_REF || byref == GPUCompiler.BITS_REF
            ec = copy(ec)
            merge!(ec, TypeTree(API.DT_Pointer, ctx))
            only!(ec, -1)
        end
        src.metadata["enzyme_type"] = to_md(ec, ctx)
        if EmitTypeNames[]
            src.metadata["enzymejl_source_type_$(source_typ)"] = MDNode(LLVM.Metadata[])
        end
        src.metadata["enzymejl_byref_$(byref)"] = MDNode(LLVM.Metadata[])
        mark_load_dereferenceable!(src, source_typ, byref)

        @static if VERSION < v"1.11-"
        else
            legal2, obj = absint(src, enzyme_ctx)
            if legal2 && is_memory_instance(unbind(obj))
                src.metadata["nonnull"] = MDNode(LLVM.Metadata[])
            end
        end
    elseif codegen_typ == T_prjlvalue
        src.metadata["enzyme_type"] =
            to_md(typetree_in_world(world, Ptr{Cvoid}, ctx, dl, seen), ctx)
    end
    return nothing
end

# Give the load `ld` and the store `st`, which together replace the `memcpy` `copy`, the type of the
# bytes that `copy` had. `type_copied_value!` knows whole Julia values only. LLVM also copies a part of
# a struct at once, such as the `{ double, i8 }` behind the first number of a `{Float64, Float64, Int8}`
# in `sort!`. Without a type, Enzyme took all of it for an integer, and the derivative was lost.
function keep_copied_type!(ld::LLVM.LoadInst, st::LLVM.StoreInst, copy::LLVM.CallInst)::Nothing
    haskey(ld.metadata, "enzyme_type") && return nothing
    haskey(copy.metadata, "enzyme_truetype") || return nothing
    md = copy.metadata["enzyme_truetype"]
    ld.metadata["enzyme_truetype"] = md
    st.metadata["enzyme_truetype"] = md
    return nothing
end

## given code like
#  % a = alloca
#  ...
#  memref(cast(%a), %b, constant size == sizeof(a))
#
#  turn this into load/store, as this is more
#  amenable to caching analysis infrastructure
function memcpy_alloca_to_loadstore(mod::LLVM.Module, world::UInt, enzyme_ctx::EnzymeContext)
    dl = mod.datalayout
    dl_str = string(dl)
    ctx = mod.context
    seen = Enzyme.typetree_table(enzyme_ctx, ctx, dl_str)
    for f in mod.functions
        if length(f.blocks) != 0
            bb = first(f.blocks)
            todel = Set{LLVM.Instruction}()
            for alloca in bb.instructions
                if !isa(alloca, LLVM.AllocaInst)
                    continue
                end
                todo = Tuple{LLVM.Instruction, LLVM.Value}[(alloca, alloca)]
                copy = nothing
                legal = true
                elty = alloca.allocated_type
                lifetimestarts = LLVM.Instruction[]
                while length(todo) > 0
                    cur, prev = pop!(todo)
                    if isa(cur, LLVM.AllocaInst) ||
                            isa(cur, LLVM.AddrSpaceCastInst) ||
                            isa(cur, LLVM.BitCastInst)
                        for u in cur.users
                            push!(todo, (u, cur))
                        end
                        continue
                    end
                    if isa(cur, LLVM.CallInst) &&
                            isa(cur.called_operand, LLVM.Function)
                        intr = cur.called_operand.intrinsic
                        if intr == LLVM.Intrinsic("llvm.lifetime.start")
                            push!(lifetimestarts, cur)
                            continue
                        end
                        if intr == LLVM.Intrinsic("llvm.lifetime.end")
                            continue
                        end
                        if intr == LLVM.Intrinsic("llvm.memcpy")
                            sz = cur.operands[3]
                            if cur.operands[1] == prev &&
                                    isa(sz, LLVM.ConstantInt) &&
                                    convert(Int, sz) == LLVM.storage_size(dl, elty)
                                if copy === nothing || copy == cur
                                    copy = cur
                                    continue
                                end
                            end
                        end
                    end

                    # read only insts of arg, don't matter
                    if isa(cur, LLVM.LoadInst)
                        continue
                    end
                    if isa(cur, LLVM.CallInst) &&
                            isa(cur.called_operand, LLVM.Function)
                        legalc = true
                        for (i, ci) in enumerate(cur.arguments)
                            if ci == prev
                                nocapture = false
                                readonly = false
                                # vararg arguments have no callee parameter attributes
                                callee_params = cur.called_operand.parameters
                                param_attrs = if i <= length(callee_params)
                                    collect(cur.called_operand.parameter_attributes[i])
                                else
                                    LLVM.Attribute[]
                                end
                                for a in param_attrs
                                    if a.kind == READONLY_ATTR_KIND
                                        readonly = true
                                    end
                                    if a.kind == READNONE_ATTR_KIND
                                        readonly = true
                                    end
                                    if is_nocapture_attr(a)
                                        nocapture = true
                                    end
                                end
                                if !nocapture || !readonly
                                    legalc = false
                                    break
                                end
                            end
                        end
                        if legalc
                            continue
                        end
                    end

                    legal = false
                    break
                end

                if legal && copy !== nothing
                    B = LLVM.IRBuilder()
                    position!(B, LLVM.before(copy))
                    dst = copy.operands[1]
                    src = copy.operands[2]
                    dst0 = bitcast!(
                        B,
                        dst,
                        LLVM.PointerType(LLVM.IntType(8), dst.value_type.addrspace),
                    )

                    dst =
                        bitcast!(B, dst, LLVM.PointerType(elty, dst.value_type.addrspace))
                    src =
                        bitcast!(B, src, LLVM.PointerType(elty, src.value_type.addrspace))

                    src = load!(B, elty, src)
                    # The memcpy only promises the alignment of its pointer operands
                    # (default 1), not the ABI alignment of `elty`.
                    LLVM.alignment!(src, memcpy_operand_alignment(copy, 2))
                    type_copied_value!(src, world, enzyme_ctx, dl, ctx, seen)
                    LLVM.lifetime_start!(B, dst0)
                    st = store!(B, src, dst)
                    LLVM.alignment!(st, memcpy_operand_alignment(copy, 1))
                    keep_copied_type!(src, st, copy)
                    push!(todel, copy)
                end
                for lt in lifetimestarts
                    push!(todel, lt)
                end
            end
            for inst in todel
                eraseInst(inst.parent, inst)
            end
        end
    end
    return
end

# How many bytes the `memcpy` or `memmove` `call` copies, if that is known now.
function copied_bytes(call::LLVM.CallInst)::Union{Nothing, Int}
    f = call.called_operand
    isa(f, LLVM.Function) || return nothing
    intr = f.intrinsic
    intr == LLVM.Intrinsic("llvm.memcpy") || intr == LLVM.Intrinsic("llvm.memmove") || return nothing
    len = call.arguments[3]
    return isa(len, LLVM.ConstantInt) ? convert(Int, len) : nothing
end

# The offset of a part of a record, in bytes from where a copy starts, and its type.
const RecordPart = Tuple{Int, LLVM.LLVMType}

# Add the parts in which to copy the bytes from `start` to `stop` of a record, of which `T` lies
# `offset` bytes into it. Each pointer to a device array is a part of its own. Return `false` if the
# copy cuts a number or a pointer in two.
function record_parts!(parts::Vector{RecordPart}, dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType), offset::Int, start::Int, stop::Int)::Bool
    last = offset + Int(LLVM.storage_size(dl, T))
    (last == offset || last <= start || stop <= offset) && return true
    is_record = isa(T, LLVM.StructType) || isa(T, LLVM.ArrayType)
    if start <= offset && last <= stop && !(is_record && any_device_pointers(T))
        push!(parts, (offset - start, T))
        return true
    end
    is_record || return false
    fields = isa(T, LLVM.StructType) ? collect(LLVM.LLVMType, T.elements) : fill(T.element_type, T.length)
    for (i, F) in enumerate(fields)
        at = isa(T, LLVM.StructType) ? LLVM.offsetof(dl, T, i) : (i - 1) * LLVM.abi_size(dl, F)
        record_parts!(parts, dl, F, offset + Int(at), start, stop) || return false
    end
    return true
end

# The parts in which to copy what `call` copies, or none if it copies no pointer to a device array
# out of or into a stack slot, whose type tells where the pointers are.
function copied_record_parts(dl::LLVM.DataLayout, call::LLVM.CallInst)::Vector{RecordPart}
    len = copied_bytes(call)
    len === nothing && return RecordPart[]
    for ptr in call.arguments[1:2]
        slot, start = constant_field_pointer(ptr)
        isa(slot, LLVM.AllocaInst) || continue
        T = slot.allocated_type
        any_device_pointers(T) && 0 <= start && start + len <= Int(LLVM.abi_size(dl, T)) || continue
        parts = RecordPart[]
        record_parts!(parts, dl, T, 0, start, start + len) || continue
        for (_, F) in parts
            any_device_pointers(F) && return parts
        end
    end
    return RecordPart[]
end

"""
    split_record_copies!(mod::LLVM.Module, world::UInt, enzyme_ctx::EnzymeContext)

In a kernel, copy each record that holds pointers to device arrays, or a part of one with such a
pointer, field by field instead of in one `memcpy`. `mark_constant_fields!` can then follow each
pointer, so that a `Const` array may sit beside an active one in the record.
"""
function split_record_copies!(mod::LLVM.Module, world::UInt, enzyme_ctx::EnzymeContext)::Nothing
    is_device_triple(mod.triple) || return nothing
    dl = mod.datalayout
    ctx = mod.context
    seen = TypeTreeTable()
    T_int8 = LLVM.Int8Type()
    for f in mod.functions, bb in f.blocks, call in collect(bb.instructions)
        isa(call, LLVM.CallInst) || continue
        parts = copied_record_parts(dl, call)
        isempty(parts) && continue
        LLVM.@dispose B = LLVM.IRBuilder() begin
            position!(B, LLVM.before(call))
            B.debug_location = call.debug_location
            dst, src = call.arguments[1], call.arguments[2]
            dst = bitcast!(B, dst, LLVM.PointerType(T_int8, dst.value_type.addrspace))
            src = bitcast!(B, src, LLVM.PointerType(T_int8, src.value_type.addrspace))
            vals = LLVM.LoadInst[]
            for (offset, T) in parts
                val = load!(B, T, record_part_pointer!(B, src, offset, T))
                LLVM.alignment!(val, alignment_at(memcpy_operand_alignment(call, 2), offset))
                type_copied_value!(val, world, enzyme_ctx, dl, ctx, seen)
                push!(vals, val)
            end
            for ((offset, T), val) in zip(parts, vals)
                st = store!(B, val, record_part_pointer!(B, dst, offset, T))
                LLVM.alignment!(st, alignment_at(memcpy_operand_alignment(call, 1), offset))
            end
        end
        eraseInst(bb, call)
    end
    return nothing
end

# The address of a part of type `T`, `offset` bytes after the byte pointer `ptr`.
function record_part_pointer!(B::LLVM.IRBuilder, @nospecialize(ptr::LLVM.Value), offset::Int, @nospecialize(T::LLVM.LLVMType))::LLVM.Value
    ptr = inbounds_gep!(B, LLVM.Int8Type(), ptr, [LLVM.ConstantInt(offset)])
    return bitcast!(B, ptr, LLVM.PointerType(T, ptr.value_type.addrspace))
end

# The alignment that is known `offset` bytes into memory with the alignment `align`.
alignment_at(align::Int, offset::Int) = offset == 0 ? align : min(align, 1 << trailing_zeros(offset))

# Split a memcpy into an sret with jlvaluet into individual load/stores.
# By default only an sret that mixes GC-tracked pointers with other data is split: the
# post-AD calling-convention fixup needs exactly those. Before AD, `all_tracked = true`
# also splits an sret of only tracked pointers (a `NamedTuple` or `Tuple` of arrays), so
# that each copied pointer is a store the mixed-activity handler sees.
# That pre-AD split copies the pointer fields on every Julia version. Only the post-AD
# fixup omits them on Julia 1.12+, where their roots are handled separately.
function memcpy_sret_split!(mod::LLVM.Module; all_tracked::Bool = false)
    dl = mod.datalayout
    ctx = mod.context
    sretkind = (
        if LLVM.version().major >= 12
            LLVM.TypeAttribute(:sret, LLVM.Int32Type())
        else
            LLVM.EnumAttribute(:sret)
        end
    ).kind
    for f in mod.functions

        if length(f.blocks) == 0
            continue
        end
        if length(f.parameters) == 0
            continue
        end
        sty = nothing
        for attr in collect(f.parameter_attributes[1])
            if attr isa LLVM.TypeAttribute && attr.kind == sretkind
                sty = attr.value
                break
            end
        end
        if sty === nothing
            continue
        end
        tracked = CountTrackedPointers(sty)
        if tracked.count == 0 || (tracked.all && !all_tracked)
            continue
        end
        todo = LLVM.CallInst[]
        for bb in f.blocks
            for cur in bb.instructions
                if isa(cur, LLVM.CallInst) &&
                        isa(cur.called_operand, LLVM.Function)
                    intr = cur.called_operand.intrinsic
                    if intr == LLVM.Intrinsic("llvm.memcpy")
                        dst, _ = get_base_and_offset(cur.operands[1]; offsetAllowed = false)
                        if isa(dst, LLVM.Argument) && f.parameters[1] == dst
                            if isa(cur.operands[3], LLVM.ConstantInt) && LLVM.storage_size(dl, sty) == convert(Int, cur.operands[3])
                                push!(todo, cur)
                            end
                        end
                    end
                end
            end
        end
        for cur in todo
            B = IRBuilder()
            position!(B, LLVM.before(cur))
            dst, _ = get_base_and_offset(cur.operands[1]; offsetAllowed = false)
            src, _ = get_base_and_offset(cur.operands[2]; offsetAllowed = false)
            if !LLVM.isopaque(dst.value_type) && dst.value_type.element_type != src.value_type.element_type
                src = pointercast!(B, src, LLVM.PointerType(dst.value_type.element_type, src.value_type.addrspace), "memcpy_sret_split_pointercast")
            end
            copy_struct_into!(B, sty, dst, src, all_tracked || VERSION < v"1.12")
            LLVM.API.LLVMInstructionEraseFromParent(cur)
        end
    end
    return
end

# Root object of a derived pointer for the purpose of deciding whether an addrspace(11) phi
# needs an addrspace(10) parent. Unlike `get_base_and_offset` this also looks through GEPs with
# non-constant indices: LLVM 20 (Julia 1.13) strength-reduces loop indices into pointer
# induction variables (`%invariant.gep = gep i8 %arg, -8` + `gep double %invariant.gep, %iv`),
# and the byte offset is irrelevant for the rooting question.
function nodecayed_root(@nospecialize(v::LLVM.Value))::LLVM.Value
    base, _ = get_base_and_offset(v)
    while isa(base, LLVM.GetElementPtrInst)
        base, _ = get_base_and_offset(base.operands[1])
    end
    return base
end

# True if every value flowing into the addrspace(11) phi `inst` (through phis and selects) is
# derived from an addrspace(11) argument, undef or poison. Such a phi has no addrspace(10)
# object to root it and is left untouched by `nodecayed_phis!`.
function nodecayed_all_args(inst::LLVM.PHIInst)::Bool
    addrtodo = LLVM.Value[inst]
    seen = Set{LLVM.Value}()
    while length(addrtodo) != 0
        v = pop!(addrtodo)
        base = nodecayed_root(v)
        if in(base, seen)
            continue
        end
        push!(seen, base)
        if isa(base, LLVM.Argument) && base.value_type.addrspace == 11
            continue
        end
        if isa(base, LLVM.PHIInst)
            for (iv, _) in base.incoming
                push!(addrtodo, iv)
            end
            continue
        end
        if isa(base, LLVM.SelectInst)
            push!(addrtodo, base.operands[2])
            push!(addrtodo, base.operands[3])
            continue
        end
        undeforpoison = isa(base, LLVM.UndefValue)
        undeforpoison |= isa(base, LLVM.PoisonValue)
        if undeforpoison
            # undef/poison incomings impose no GC constraint
            continue
        end
        return false
    end
    return true
end

"""
    unfold_argument_phi_loads!(f::LLVM.Function) -> Bool

Turn a load through an addrspace(11) phi that merges an addrspace(11) argument with a
pointer into an object back into a phi of loads. Do the same for a phi of plain pointers
that merges a stack slot of references with another address.

`nodecayed_phis!` gives an addrspace(11) phi a phi of addrspace(10) parent objects and
a phi of offsets. An addrspace(11) argument has no parent in the function (its caller
roots it), so a phi that merges one with a pointer into an object cannot be rewritten:
`nodecayed_getparent` fails on the argument, and reaching the phi throws "Enzyme could
not determine how to keep a pointer phi in this function rooted". Unless every incoming
value is an argument (`nodecayed_all_args`), which leaves the phi alone.

LLVM's instcombine makes such phis out of a phi of loads: it folds
`phi [load (gep %obj, k)], [load (gep %arg, k)]` into `load (gep (phi [%obj, %arg]), k)`.
Enzyme's augmented primal of Base's `copyto!(dest, doffs, src::SubArray, soffs, n)` is
one: `unalias(dest, src)` is either `src`, the argument, or `unaliascopy(src)`, held in
a stack slot that Enzyme moved to the heap, and the loop reads one field of whichever it
is. First-order Reverse never runs `nodecayed_phis!` on an augmented primal, but a
nested derivative (Forward over Reverse of `append!(v, @view w[i:end])`) imports it and
runs the pre-AD pipeline on it again.

The phi of plain pointers comes from the same fold. From Julia 1.12 on, the references of
an inline struct are passed and returned apart from it, through a plain pointer. On Julia
1.13, `unaliascopy(src)` leaves them in a stack slot and those of `src` lie behind an
argument, so instcombine merges the slot with the argument and loads through the phi. In
split Reverse, libEnzyme moves a stack slot that holds references to the garbage-collected
heap. A plain pointer to an object would not keep it alive, so libEnzyme cannot give such a
phi the new address, and stops with "Illegal address space propagation"
(`EnzymeInternalError`). `copyto!(dest, doffs, view(m, inds), soffs, n)` with a matrix
`inds` is one.

Only rewrite what is certainly equivalent: a phi in address space 11 with an argument
among the roots of its incoming values and another root besides, or a phi in address space
0 with a slot of references among them and another root besides, whose users are all
non-volatile, non-atomic or unordered loads from it, directly or through bitcasts and
GEPs with constant indices, in its own block, that no memory write there precedes. Each
load is re-created, with its address, before the terminator of every predecessor, and
the loaded values are merged by a phi. An edge whose predecessor also branches elsewhere
is split first, so no load becomes speculative. Any other such phi still throws when
reached.
"""
function unfold_argument_phi_loads!(f::LLVM.Function)::Bool
    # Splitting an edge rebuilds the phis of the block it leads to, so the candidates
    # are collected again afterwards.
    edges = Tuple{LLVM.BasicBlock, LLVM.BasicBlock}[]
    any_candidate = false
    for bb in f.blocks
        for phi in bb.instructions
            isa(phi, LLVM.PHIInst) || break
            argument_phi_loads(phi) === nothing && continue
            any_candidate = true
            for (_, pred) in phi.incoming
                length(collect(pred.terminator.successors)) == 1 && continue
                (pred, bb) in edges || push!(edges, (pred, bb))
            end
        end
    end
    any_candidate || return false
    changed = false
    builder = IRBuilder()
    for (pred, succ) in edges
        split_edge!(builder, pred, succ)
    end
    for bb in f.blocks
        phis = LLVM.PHIInst[]
        for phi in bb.instructions
            isa(phi, LLVM.PHIInst) || break
            push!(phis, phi)
        end
        for phi in phis
            loads = argument_phi_loads(phi)
            loads === nothing && continue
            single = true
            for (_, pred) in phi.incoming
                single &= length(collect(pred.terminator.successors)) == 1
            end
            single || continue
            unfold_argument_phi_loads!(builder, phi, loads)
            changed = true
        end
    end
    dispose(builder)
    return changed
end

# Whether the addrspace(11) phi `phi` merges a value derived from an addrspace(11)
# argument with one that is not, so that `nodecayed_phis!` has no parent to give it.
function nodecayed_mixed_argument_phi(phi::LLVM.PHIInst)::Bool
    ty = phi.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Derived) || return false
    for (v, _) in phi.incoming
        base = nodecayed_root(v)
        if isa(base, LLVM.Argument) && base.value_type.addrspace == Derived
            return !nodecayed_all_args(phi)
        end
    end
    return false
end

# Whether `v` is a stack slot that holds references to objects. libEnzyme moves such a slot to
# the garbage-collected heap when the reverse pass may need it (`UpgradeAllocasToMallocs`).
function reference_slot(@nospecialize(v::LLVM.Value))::Bool
    isa(v, LLVM.AllocaInst) || return false
    return CountTrackedPointers(v.allocated_type).count != 0
end

# Whether the phi `phi` of plain pointers merges a stack slot of references with an address
# outside of any such slot, so that only some of its incoming values can move to the heap.
function mixed_reference_slot_phi(phi::LLVM.PHIInst)::Bool
    ty = phi.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == 0) || return false
    slot = false
    other = false
    for (v, _) in phi.incoming
        if reference_slot(nodecayed_root(v))
            slot = true
        else
            other = true
        end
    end
    return slot && other
end

# Whether `ld` is a load that may be moved to the end of a predecessor of its block.
function unfoldable_phi_load(ld::LLVM.LoadInst)::Bool
    Bool(LLVM.API.LLVMGetVolatile(ld)) && return false
    ord = LLVM.API.LLVMGetOrdering(ld)
    return ord == LLVM.API.LLVMAtomicOrderingNotAtomic ||
        ord == LLVM.API.LLVMAtomicOrderingUnordered
end

# The loads that `unfold_argument_phi_loads!` moves out of the block of `phi`, each with
# the bitcasts and constant GEPs that compute its address from `phi` (innermost first),
# or `nothing`.
function argument_phi_loads(phi::LLVM.PHIInst)::Union{Nothing, Vector{Tuple{LLVM.LoadInst, Vector{LLVM.Instruction}}}}
    nodecayed_mixed_argument_phi(phi) || mixed_reference_slot_phi(phi) || return nothing
    bb = phi.parent
    for (_, pred) in phi.incoming
        term = pred.terminator
        (isa(term, LLVM.BrInst) || isa(term, LLVM.SwitchInst)) || return nothing
        count(Base.Fix2(==, bb), term.successors) == 1 || return nothing
    end
    loads = Tuple{LLVM.LoadInst, Vector{LLVM.Instruction}}[]
    todo = Tuple{LLVM.Value, Vector{LLVM.Instruction}}[(phi, LLVM.Instruction[])]
    while !isempty(todo)
        addr, chain = pop!(todo)
        for u in addr.uses
            user = u.user
            (isa(user, LLVM.Instruction) && user.parent == bb) || return nothing
            if isa(user, LLVM.LoadInst)
                unfoldable_phi_load(user) || return nothing
                push!(loads, (user, chain))
            elseif isa(user, LLVM.BitCastInst)
                push!(todo, (user, LLVM.Instruction[chain..., user]))
            elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == addr
                for op in user.operands[2:end]
                    isa(op, LLVM.ConstantInt) || return nothing
                end
                push!(todo, (user, LLVM.Instruction[chain..., user]))
            else
                return nothing
            end
        end
    end
    isempty(loads) && return nothing
    # A write before one of the loads could change what it reads.
    remaining = length(loads)
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) && continue
        if isa(inst, LLVM.LoadInst) && any(Base.Fix2(==, inst) ∘ first, loads)
            remaining -= 1
            remaining == 0 && break
        elseif root_path_may_write(inst)
            return nothing
        end
    end
    return loads
end

# Clone `inst` before the builder's position, with `ptr` as its pointer operand.
function clone_with_pointer!(builder::LLVM.IRBuilder, inst::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::LLVM.Instruction
    clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(inst))
    LLVM.API.LLVMSetOperand(clone, 0, ptr)
    LLVM.API.LLVMInsertIntoBuilderWithName(builder, clone, inst.name)
    return clone
end

function unfold_argument_phi_loads!(builder::LLVM.IRBuilder, phi::LLVM.PHIInst, loads::Vector{Tuple{LLVM.LoadInst, Vector{LLVM.Instruction}}})
    # The address computations shared by several loads are cloned once per predecessor.
    clones = Dict{Tuple{LLVM.Instruction, LLVM.BasicBlock}, LLVM.Instruction}()
    for (ld, chain) in loads
        position!(builder, LLVM.before(phi))
        merged = phi!(builder, ld.value_type, ld.name)
        for (v, pred) in phi.incoming
            position!(builder, LLVM.before(pred.terminator))
            addr = v
            for inst in chain
                key = (inst, pred)
                if !haskey(clones, key)
                    clones[key] = clone_with_pointer!(builder, inst, addr)
                end
                addr = clones[key]
            end
            push!(merged.incoming, (clone_with_pointer!(builder, ld, addr), pred))
        end
        # Memory metadata such as `!tbaa` is not allowed on a phi.
        for k in ("enzyme_type", "enzyme_inactive", "enzyme_active")
            haskey(ld.metadata, k) && (merged.metadata[k] = ld.metadata[k])
        end
        replace_uses!(ld, merged)
        LLVM.erase!(ld)
    end
    # The address computations, now unused, users before definitions.
    dead = LLVM.Instruction[]
    for (_, chain) in loads, inst in chain
        inst in dead || push!(dead, inst)
    end
    while !isempty(dead)
        remaining = LLVM.Instruction[]
        for inst in dead
            if isempty(inst.uses)
                LLVM.erase!(inst)
            else
                push!(remaining, inst)
            end
        end
        @assert length(remaining) < length(dead)
        dead = remaining
    end
    @assert isempty(phi.uses)
    LLVM.erase!(phi)
    return
end

# If there is a phi node of a decayed value, Enzyme may need to cache it
# Here we force all decayed pointer phis to first addrspace from 10
# State shared by every level of the `nodecayed_getparent` recursion below. It used to be
# captured by a closure defined inside `nodecayed_phis!`; as a closure its type embedded all of
# these and the ~200-line recursive body cost ~0.6 s to compile on the first `autodiff` of a
# session, outside of anything the precompile workload can cover.
struct NoDecayedPhiState
    addr::Int
    offty::LLVM.IntegerType
    ctx::LLVM.Context
    f::LLVM.Function
    inst::LLVM.PHIInst          # the phi whose incoming value is being analyzed (for error reporting)
    v0::LLVM.Value              # that incoming value, before any rewriting (for error reporting)
    nextvs::Dict{LLVM.PHIInst, LLVM.PHIInst}
    goffsets::Dict{LLVM.PHIInst, LLVM.PHIInst}
    phicache::Dict{LLVM.PHIInst, Tuple{LLVM.PHIInst, LLVM.PHIInst}}
    distances::Dict{LLVM.PHIInst, LLVM.PHIInst}
end

# What `nodecayed_getparent` returns: the parent, the byte offset, `hasload`, and for a pointer into a `Memory` the distance of the
# data pointer that the offset counts from (`data_distance!`), `nothing` for the start of the parent's memory.
const NoDecayedParent = Tuple{LLVM.Value, LLVM.Value, Bool, Union{Nothing, LLVM.Value}}

no_distance() = LLVM.ConstantInt(LLVM.IntType(8 * sizeof(Int)), 0)

# Marks the distance of a data pointer from the start of its `Memory`, for `separate_data_distances!`.
const DATA_DISTANCE = "enzymejl_data_distance"

# The flag of a module in which `lower_data_distances!` replaced the calls for such distances.
const LOWERED_DATA_DISTANCES = "enzyme_lowered_data_distances"

# The distance in bytes of the data pointer `data` from the start of the `Memory` `root`.
function data_distance!(b::LLVM.IRBuilder, @nospecialize(root::LLVM.Value), @nospecialize(data::LLVM.Value))::LLVM.Value
    word = LLVM.IntType(8 * sizeof(Int))
    pointer, integer = TypeTree(API.DT_Pointer, data.context), TypeTree(API.DT_Integer, data.context)
    only!(pointer, -1)
    only!(integer, -1)
    start = ptrtoint!(b, get_memory_data(b, root), word)
    start.metadata["enzyme_type"] = to_md(pointer, data.context)
    address = ptrtoint!(b, data, word)
    if isa(address, LLVM.Instruction)
        address.metadata["enzyme_type"] = to_md(pointer, data.context)
    end
    distance = nuwsub!(b, address, start)
    distance.metadata["enzyme_type"] = to_md(integer, data.context)
    distance.metadata[DATA_DISTANCE] = MDNode(LLVM.Metadata[])
    return distance
end

# Whether `data` is the address of the first element of the `Memory` `root`: a load of its data field, or the address behind its
# header, which LLVM can forward from the store into that field if a small `Memory` holds its elements itself.
function is_memory_start(@nospecialize(root::LLVM.Value), @nospecialize(data::LLVM.Value))::Bool
    root_base, root_offset = get_base_and_offset(root)
    loaded, _ = get_base_and_offset(data; offsetAllowed = false)
    if isa(loaded, LLVM.LoadInst) && isa(loaded.value_type, LLVM.PointerType)
        base, offset = get_base_and_offset(loaded.operands[1])
        return base == root_base && offset == root_offset + sizeof(Int)
    end
    address, header = get_base_and_offset(data)
    called_function_name(address) == "julia.pointer_from_objref" || return false
    base, offset = get_base_and_offset(address.operands[1])
    return base == root_base && offset + header == root_offset + 2 * sizeof(Int)
end

# Whether `v`, the owner of an address, is null or a merge with null: the owner of memory that LLVM moved to the stack.
function can_be_null(@nospecialize(v::LLVM.Value))::Bool
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[v]
    while !isempty(todo)
        v = pop!(todo)
        v in seen && continue
        push!(seen, v)
        if isa(v, LLVM.PHIInst)
            for (source, _) in v.incoming
                push!(todo, source)
            end
        elseif isa(v, LLVM.SelectInst)
            push!(todo, v.operands[2], v.operands[3])
        elseif isa(v, LLVM.FreezeInst) || isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst)
            push!(todo, v.operands[1])
        elseif LLVM.isnull(v)
            return true
        end
    end
    return false
end

# Walk `v` back to its addrspace-10 parent.
function nodecayed_getparent(st::NoDecayedPhiState, b::LLVM.IRBuilder, @nospecialize(v::LLVM.Value), @nospecialize(offset::LLVM.Value), hasload::Bool)::NoDecayedParent
    v_pt = LLVM.value_type(v)::LLVM.PointerType
    if st.addr == 11 && v_pt.addrspace == 10
        return v, offset, hasload, nothing
    end
    if st.addr == 13 && hasload && v_pt.addrspace == 10
        return v, offset, hasload, nothing
    end

    if st.addr == 13  && !hasload
        if isa(v, LLVM.LoadInst)
            v2, o2, hl2, _ = nodecayed_getparent(st, b, v.operands[1], LLVM.ConstantInt(st.offty, 0), true)
            @static if VERSION < v"1.11-"
            else
                @assert offset == LLVM.ConstantInt(st.offty, 0)
                return v2, o2, true, nothing
            end

            rhs = LLVM.ConstantInt(st.offty, 0)
            if o2 != rhs
                msg = sprint() do io::IO
                    println(
                        io,
                        "Enzyme internal error addr13 load doesn't keep offset 0",
                    )
                    println(io, "v=", string(v))
                    println(io, "v2=", string(v2))
                    println(io, "o2=", string(o2))
                    println(io, "hl2=", string(hl2))
                    println(io, "st.offty=", string(st.offty))
                    println(io, "rhs=", string(rhs))
                end
                throw(AssertionError(msg))
            end
            return v2, offset, true, nothing
        end
        if isa(v, LLVM.CallInst)
            cf = v.called_operand
            # `null` has no data to take an offset from (see `merge_unowned_addresses!`).
            if isa(cf, LLVM.Function) && cf.name == "julia.gc_loaded" && !can_be_null(v.operands[1])
                root, data = v.operands[1], v.operands[2]
                # gc_loaded already gives us the root.
                return root, offset, true, is_memory_start(root, data) ? nothing : data_distance!(b, root, data)
            end
        end
    end

    if st.addr == 13 && isa(v, LLVM.ConstantExpr)
        if v.opcode == LLVM.Opcode.AddrSpaceCast
            v2 = v.operands[1]
            if (LLVM.value_type(v2)::LLVM.PointerType).addrspace == 0
                if st.addr == 13 && isa(v, LLVM.ConstantExpr)
                    PT = if LLVM.isopaque(v_pt)
                        LLVM.PointerType(10)
                    else
                        LLVM.PointerType(v_pt.element_type, 10)
                    end
                    v2 = const_addrspacecast(
                        v.operands[1],
                        PT
                    )
                    return v2, offset, hasload, nothing
                end
            end
        end
    end

    if isa(v, LLVM.ConstantExpr)
        if v.opcode == LLVM.Opcode.AddrSpaceCast
            v2 = v.operands[1]
            v2_as = (LLVM.value_type(v2)::LLVM.PointerType).addrspace
            if v2_as == 10
                return v2, offset, hasload, nothing
            end
            if v2_as == 0
                if st.addr == 11
                    PT = if LLVM.isopaque(v_pt)
                        LLVM.PointerType(10)
                    else
                        LLVM.PointerType(v_pt.element_type, 10)
                    end
                    v2 = const_addrspacecast(
                        v2,
                        PT
                    )
                    return v2, offset, hasload, nothing
                end
            end
            if LLVM.isnull(v2)
                PT = if LLVM.isopaque(v_pt)
                    LLVM.PointerType(10)
                else
                    LLVM.PointerType(v_pt.element_type, 10)
                end
                v2 = const_addrspacecast(
                    v2,
                    PT
                )
                return v2, offset, hasload, nothing
            end
        end
        if v.opcode == LLVM.Opcode.BitCast
            preop = v.operands[1]
            while isa(preop, LLVM.ConstantExpr) && preop.opcode == LLVM.Opcode.BitCast
                preop = preop.operands[1]
            end
            v2, off, skipload, distance =
                nodecayed_getparent(st, b, preop, offset, hasload)
            v2 = const_bitcast(
                v2,
                LLVM.PointerType(
                    v_pt.element_type,
                    (LLVM.value_type(v2)::LLVM.PointerType).addrspace,
                ),
            )
            @assert (LLVM.value_type(v2)::LLVM.PointerType).element_type == v_pt.element_type
            return v2, off, skipload, distance
        end

        if v.opcode == LLVM.Opcode.GetElementPtr
            v2, off, skipload, distance =
                nodecayed_getparent(st, b, v.operands[1], offset, hasload)
            off = const_add(
                off,
                API.EnzymeComputeByteOffsetOfGEP(b, v, st.offty),
            )
            if !LLVM.isopaque(v_pt)
                v2 = const_bitcast(
                    v2,
                    LLVM.PointerType(
                        v_pt.element_type,
                        (LLVM.value_type(v2)::LLVM.PointerType).addrspace,
                    ),
                )
                @assert (LLVM.value_type(v2)::LLVM.PointerType).element_type == v_pt.element_type
            end
            return v2, off, skipload, distance
        end

    end

    if isa(v, LLVM.AddrSpaceCastInst)
        if (LLVM.value_type(v.operands[1])::LLVM.PointerType).addrspace == 0
            PT = if LLVM.isopaque(v_pt)
                LLVM.PointerType(10)
            else
                LLVM.PointerType(v_pt.element_type, 10)
            end
            v2 = addrspacecast!(
                b,
                v.operands[1],
                PT
            )
            return v2, offset, hasload, nothing
        end
        nv, noffset, nhasload, distance =
            nodecayed_getparent(st, b, v.operands[1], offset, hasload)
        nv_pt = LLVM.value_type(nv)::LLVM.PointerType
        if !isopaque(nv_pt) && nv_pt.element_type != v_pt.element_type
            nv = bitcast!(
                b,
                nv,
                LLVM.PointerType(
                    v_pt.element_type,
                    nv_pt.addrspace,
                ),
            )
        end
        return nv, noffset, nhasload, distance
    end

    if isa(v, LLVM.BitCastInst)
        preop = v.operands[1]
        while isa(preop, LLVM.BitCastInst)
            preop = preop.operands[1]
        end
        v2, off, skipload, distance =
            nodecayed_getparent(st, b, preop, offset, hasload)
        v2 = bitcast!(
            b,
            v2,
            LLVM.PointerType(
                v_pt.element_type,
                (LLVM.value_type(v2)::LLVM.PointerType).addrspace,
            ),
        )
        @assert (LLVM.value_type(v2)::LLVM.PointerType).element_type == v_pt.element_type
        return v2, off, skipload, distance
    end

    if isa(v, LLVM.GetElementPtrInst) && all(
            x -> (isa(x, LLVM.ConstantInt) && LLVM.isnull(x)),
            @view(v.operands[2:end]),
        )
        v2, off, skipload, distance =
            nodecayed_getparent(st, b, v.operands[1], offset, hasload)
        if !LLVM.isopaque(v_pt)
            v2 = bitcast!(
                b,
                v2,
                LLVM.PointerType(
                    v_pt.element_type,
                    (LLVM.value_type(v2)::LLVM.PointerType).addrspace,
                ),
            )
        end
        @assert (LLVM.value_type(v2)::LLVM.PointerType).element_type == v_pt.element_type
        return v2, off, skipload, distance
    end

    if isa(v, LLVM.GetElementPtrInst)
        v2, off, skipload, distance =
            nodecayed_getparent(st, b, v.operands[1], offset, hasload)
        # The byte offset of a GEP can be negative. Julia 1.14 emits such GEPs for the next
        # element of an iteration (`getelementptr i8, ptr %p, i64 -8`). An `add nuw` of a
        # negative offset is poison. Thus the sum must not have the `nuw` flag.
        off = add!(
            b,
            off,
            API.EnzymeComputeByteOffsetOfGEP(b, v, st.offty),
        )
        v2_pt = LLVM.value_type(v2)::LLVM.PointerType
        if !LLVM.isopaque(v2_pt)
            v2 = bitcast!(
                b,
                v2,
                LLVM.PointerType(
                    v_pt.element_type,
                    v2_pt.addrspace,
                ),
            )
            @assert (LLVM.value_type(v2)::LLVM.PointerType).element_type == v_pt.element_type
        end
        return v2, off, skipload, distance
    end

    undeforpoison = isa(v, LLVM.UndefValue)
    undeforpoison |= isa(v, LLVM.PoisonValue)
    if undeforpoison
        PT = if LLVM.isopaque(v_pt)
            LLVM.PointerType(10)
        else
            LLVM.PointerType(v_pt.element_type, 10)
        end
        return LLVM.UndefValue(PT), offset, st.addr == 13, nothing
    end

    # A null pointer derives from no object: its base is null. Such a phi arm appears where
    # the code tests a pointer it loaded from a `julia.constgv` slot, which LLVM cannot fold
    # while the slot is a declaration (see `make_slots_symbolic!`).
    if isa(v, LLVM.PointerNull)
        PT = if LLVM.isopaque(v_pt)
            LLVM.PointerType(10)
        else
            LLVM.PointerType(v_pt.element_type, 10)
        end
        return LLVM.null(PT), offset, st.addr == 13, nothing
    end

    if isa(v, LLVM.PHIInst) && !hasload && haskey(st.goffsets, v)
        offset = add!(b, offset, st.goffsets[v])
        nv = st.nextvs[v]
        return nv, offset, st.addr == 13, get(st.distances, v, nothing)
    end

    @static if VERSION < v"1.11-"
    else
        if st.addr == 13 && isa(v, LLVM.PHIInst)
            if haskey(st.phicache, v)
                vphi_cached, ophi_cached = st.phicache[v]
                return (vphi_cached, ophi_cached, hasload, nothing)
            end
            vs = Tuple{LLVM.Value, LLVM.BasicBlock}[]
            offs = Tuple{LLVM.Value, LLVM.BasicBlock}[]

            sPT = if !LLVM.isopaque(v_pt)
                LLVM.PointerType(v_pt.element_type, 10)
            else
                LLVM.PointerType(10)
            end
            vphi, ophi = (
                @dispose B = LLVM.IRBuilder() begin
                    position!(B, LLVM.before(v))
                    (
                        phi!(B, sPT, "nondecay.vphi." * v.name),
                        phi!(B, LLVM.value_type(offset), "nondecay.ophi" * v.name),
                    )
                end
            )::Tuple{LLVM.PHIInst, LLVM.PHIInst}
            st.phicache[v] = (vphi, ophi)

            bbcache = Dict{BasicBlock, Value}()
            for (vt, bb) in v.incoming
                v2, o2 = (
                    @dispose b2 = IRBuilder() begin
                        position!(b2, LLVM.before(bb.terminator))
                        v2, o2, hl2, distance = nodecayed_getparent(st, b2, vt, offset, hasload)
                        # All phis of pointers into a `Memory` are in `goffsets`. This one is of addresses that such a pointer
                        # is loaded from.
                        @assert distance === nothing
                        if LLVM.value_type(v2) != sPT
                            if haskey(bbcache, bb)
                                v2 = bbcache[bb]
                            else
                                v2 = bitcast!(b2, v2, sPT)
                                bbcache[bb] = v2
                            end
                        end
                        (v2, o2)
                    end
                )::Tuple{LLVM.Value, LLVM.Value}

                @assert sPT == LLVM.value_type(v2)
                push!(vs, (v2, bb))
                @assert LLVM.value_type(offset) == LLVM.value_type(o2)
                push!(offs, (o2, bb))
            end

            append!(ophi.incoming, offs)
            append!(vphi.incoming, vs)

            return vphi, ophi, hasload, nothing
        end
    end

    if isa(v, LLVM.SelectInst)
        lhs_v, lhs_offset, lhs_skipload, lhs_distance =
            nodecayed_getparent(st, b, v.operands[2], offset, hasload)
        rhs_v, rhs_offset, rhs_skipload, rhs_distance =
            nodecayed_getparent(st, b, v.operands[3], offset, hasload)
        if LLVM.value_type(lhs_v) != LLVM.value_type(rhs_v) ||
                LLVM.value_type(lhs_offset) != LLVM.value_type(rhs_offset) ||
                lhs_skipload != rhs_skipload
            msg = sprint() do io
                println(
                    io,
                    "Could not analyze [select] garbage collection behavior of",
                )
                println(io, " st.v0: ", string(st.v0))
                println(io, " v: ", string(v))
                println(io, " offset: ", string(offset))
                println(io, " hasload: ", string(hasload))
                println(io, " lhs_v", string(lhs_v))
                println(io, " rhs_v", string(rhs_v))
                println(io, " lhs_offset", string(lhs_offset))
                println(io, " rhs_offset", string(rhs_offset))
                println(io, " lhs_skipload", string(lhs_skipload))
                println(io, " rhs_skipload", string(rhs_skipload))
            end
            bt = instruction_backtrace(st.inst)
            mi, _ = Compiler.enzyme_custom_extract_mi(st.f, false) #=error=#
            world = enzyme_world_if_active()
            if mi !== nothing && world !== nothing
                throw(EnzymeInternalError{Core.MethodInstance, UInt}(msg, string(st.f)::String, bt, mi, world))
            else
                throw(EnzymeInternalError{Nothing, Nothing}(msg, string(st.f)::String, bt, mi, nothing))
            end
        end
        return select!(b, v.operands[1], lhs_v, rhs_v),
            select!(b, v.operands[1], lhs_offset, rhs_offset),
            lhs_skipload,
            lhs_distance === nothing && rhs_distance === nothing ? nothing :
            select!(b, v.operands[1], something(lhs_distance, no_distance()), something(rhs_distance, no_distance()))
    end

    msg = sprint() do io
        println(io, "Could not analyze garbage collection behavior of")
        println(io, " st.inst: ", string(st.inst))
        println(io, " st.v0: ", string(st.v0))
        println(io, " v: ", string(v))
        println(io, " offset: ", string(offset))
        println(io, " hasload: ", string(hasload))
    end
    bt = instruction_backtrace(st.inst)
    mi, _ = Compiler.enzyme_custom_extract_mi(st.f, false) #=error=#
    world = enzyme_world_if_active()
    if mi !== nothing && world !== nothing
        throw(EnzymeInternalError{Core.MethodInstance, UInt}(msg, string(st.f)::String, bt, mi, world))
    else
        throw(EnzymeInternalError{Nothing, Nothing}(msg, string(st.f)::String, bt, mi, nothing))
    end
end

# Message of the runtime error thrown on reaching a phi `nodecayed_phis!` could
# not handle, carrying the compile-time diagnosis.
function nodecayed_runtime_message(err::EnzymeInternalError)::String
    return sprint() do io
        println(io, "Enzyme could not determine how to keep a pointer phi in this function rooted for")
        println(io, "the garbage collector, so reaching the phi throws this error. Please open an issue")
        println(io, "with the code to reproduce on github.com/EnzymeAD/Enzyme.jl.")
        println(io)
        print(io, err.msg)
        if err.bt !== nothing && !isempty(err.bt)
            println(io, "Location of the phi:")
            show_frames(io, err.bt)
            println(io)
        end
        if VERBOSE_ERRORS[] && err.ir !== nothing
            println(io, "Function at the time of the failure:")
            print(io, err.ir)
        end
    end
end

# Attributes a function loses once it may throw, on itself and its calls: the
# throw unwinds, does not return, and allocates and writes the exception.
const THROWING_BODY_DROPPED_ATTRS = (
    :nounwind, :willreturn, :speculatable, :readnone, :readonly, :writeonly,
    :argmemonly, :inaccessiblememonly, :inaccessiblemem_or_argmemonly, :memory,
)

function drop_throwing_body_attrs!(attrs)
    for kind in THROWING_BODY_DROPPED_ATTRS
        delete!(attrs, kind)
    end
    return nothing
end

# Rebuild `phi` without its incoming values from blocks in `dropped`.
function drop_phi_incoming!(phi::LLVM.PHIInst, dropped::Set{LLVM.BasicBlock})
    kept = Tuple{LLVM.Value, LLVM.BasicBlock}[(v, bb) for (v, bb) in phi.incoming if !in(bb, dropped)]
    if length(kept) == length(phi.incoming)
        return nothing
    end
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(phi))
    nphi = phi!(B, phi.value_type, phi.name)
    append!(nphi.incoming, kept)
    replace_uses!(phi, nphi)
    LLVM.API.LLVMInstructionEraseFromParent(phi)
    return nothing
end

# `nodecayed_phis!` could not give the phis in `failed` an addrspace(10)
# parent. Such a phi is only a problem if it is reached, so make reaching its
# block throw the compile-time diagnosis instead: keep the block's phis, then
# throw, and remove the code that this leaves unreachable, which holds every
# use of the phi.
function nodecayed_cut_failed!(f::LLVM.Function, failed::Vector{Tuple{LLVM.PHIInst, EnzymeInternalError}})
    # Placeholder phis whose rewrite failed have no incoming values yet.
    preds = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}(bb => LLVM.BasicBlock[] for bb in f.blocks)
    for bb in f.blocks, succ in bb.successors
        push!(preds[succ], bb)
    end
    for bb in f.blocks, inst in collect(bb.instructions)
        isa(inst, LLVM.PHIInst) || break
        if isempty(inst.incoming)
            append!(inst.incoming, [(LLVM.UndefValue(inst.value_type), pb) for pb in preds[bb]])
        end
    end

    cut = Dict{LLVM.BasicBlock, EnzymeInternalError}()
    for (inst, err) in failed
        get!(cut, inst.parent, err)
    end

    # The cut blocks will no longer branch anywhere.
    reachable = Set{LLVM.BasicBlock}()
    worklist = LLVM.BasicBlock[f.entry]
    while !isempty(worklist)
        bb = pop!(worklist)
        in(bb, reachable) && continue
        push!(reachable, bb)
        haskey(cut, bb) && continue
        append!(worklist, collect(bb.successors))
    end
    deadblocks = LLVM.BasicBlock[bb for bb in f.blocks if !in(bb, reachable)]
    # A cut block reached only through other cut blocks is deleted with the rest
    # of the dead code; cutting it too would erase its instructions twice.
    for bb in deadblocks
        delete!(cut, bb)
    end

    dead = LLVM.Instruction[]
    for (bb, err) in cut
        rest = LLVM.Instruction[inst for inst in bb.instructions if !isa(inst, LLVM.PHIInst)]
        append!(dead, rest)
        B = LLVM.IRBuilder()
        position!(B, LLVM.before(first(rest)))
        msg = nodecayed_runtime_message(err)
        if err.mi !== nothing && err.world !== nothing
            emit_error(B, nothing, (msg, err.mi, err.world), EnzymeRuntimeExceptionMI)
        else
            emit_error(B, nothing, msg)
        end
        unreachable!(B)
    end

    dropped = Set{LLVM.BasicBlock}(deadblocks)
    union!(dropped, keys(cut))
    for bb in reachable
        for inst in collect(bb.instructions)
            isa(inst, LLVM.PHIInst) || break
            drop_phi_incoming!(inst, dropped)
        end
    end

    # Erase the dead code, users before definitions. Its only cycles go through
    # phis, which are not of token type.
    for bb in deadblocks, inst in bb.instructions
        push!(dead, inst)
    end
    for inst in dead
        if isa(inst, LLVM.PHIInst)
            replace_uses!(inst, LLVM.UndefValue(inst.value_type))
        end
    end
    while !isempty(dead)
        remaining = LLVM.Instruction[]
        for inst in dead
            if isempty(inst.uses)
                LLVM.API.LLVMInstructionEraseFromParent(inst)
            else
                push!(remaining, inst)
            end
        end
        @assert length(remaining) < length(dead)
        dead = remaining
    end
    for bb in deadblocks
        LLVM.API.LLVMDeleteBasicBlock(bb)
    end

    # The failed phis and their placeholders are now unused.
    for bb in keys(cut)
        changed = true
        while changed
            changed = false
            for inst in collect(bb.instructions)
                isa(inst, LLVM.PHIInst) || break
                if isempty(inst.uses)
                    LLVM.API.LLVMInstructionEraseFromParent(inst)
                    changed = true
                end
            end
        end
    end

    drop_throwing_body_attrs!(f.function_attributes)
    for u in f.uses
        call = u.user
        if isa(call, LLVM.CallInst) && call.called_operand == f
            drop_throwing_body_attrs!(call.function_attributes)
        end
    end
    return nothing
end

# `v` with the steps that do not change its value stripped: pointer bitcasts, and the
# `add x, 0` / `mul x, 1` that `nodecayed_getparent` builds for zero offsets.
function nodecayed_strip(@nospecialize(v::LLVM.Value))::LLVM.Value
    if isa(v, LLVM.BitCastInst) || (isa(v, LLVM.ConstantExpr) && v.opcode == LLVM.Opcode.BitCast)
        return nodecayed_strip(v.operands[1])
    end
    if isa(v, LLVM.Instruction) && (v.opcode == LLVM.Opcode.Add || v.opcode == LLVM.Opcode.Mul)
        unit = v.opcode == LLVM.Opcode.Add ? 0 : 1
        lhs, rhs = v.operands
        if isa(rhs, LLVM.ConstantInt) && convert(Int, rhs) == unit
            return nodecayed_strip(lhs)
        end
        if isa(lhs, LLVM.ConstantInt) && convert(Int, lhs) == unit
            return nodecayed_strip(rhs)
        end
    end
    return v
end

function nodecayed_undef_or_poison(@nospecialize(v::LLVM.Value))::Bool
    undeforpoison = isa(v, LLVM.UndefValue)
    @static if LLVM.version() >= v"12"
        undeforpoison |= isa(v, LLVM.PoisonValue)
    end
    return undeforpoison
end

# Replace each set of the phis in `live` that take, besides each other, one and the same
# value by that value.
#
# GVN keeps a field it re-reads after a call that may write memory (say the data pointer of a
# `Const` array, loaded before a loop and again after a call inside it) as a web of phis.
# `nodecayed_phis!` turns that web into phis of the parent object and of the byte offset,
# which then only ever carry the one object and offset 0, but through a cycle of phis and
# bitcasts that it does not fold. Enzyme then cannot recompute the data pointer reloaded from
# such a phi in the reverse pass, so it caches that addrspace(13) pointer, and fails with
# "Illegal cached pointer".
#
# A set of phis whose operands are each other or one value `V` (undef or poison aside)
# can only ever hold `V`. Without undef or poison operands `V` also dominates every one of
# them: each path to one of the phis reaches it with `V`, or with another of them, which it
# reached before. An undef or poison operand breaks that argument, since its path need not
# pass `V`. Under `--check-bounds=yes`, for instance, Julia 1.10's `matmul3x3` reaches a
# block from seven bounds-checked paths, and only one of them carries the array whose data
# pointer the phi carries; the other six bring undef, and `V`, that load, does not dominate
# the phi. So only the phis that `V` dominates are replaced, and any other stays a phi,
# which then takes `V` instead of the replaced ones (an operand of a phi dominates the end of
# its incoming block, and `V` dominates the block of each replaced phi).
function fold_redundant_nodecayed_phis!(live::Set{LLVM.PHIInst})
    isempty(live) && return
    # `live` holds the phis created in one function.
    domtree = LLVM.DomTree(((first(live)).parent).parent)
    fold_redundant_nodecayed_phis!(domtree, live)
    dispose(domtree)
    return
end

# Whether instruction `a` dominates instruction `b`, as `LLVM.dominates` answers it. That
# method and the C wrapper under it are compiled once for every pair of instruction types they
# are called with, and the passes here ask about instructions whose types are known only at run
# time: for a large derivative Julia compiled this one question a few hundred times. This method
# is compiled once.
function instruction_dominates(domtree::LLVM.DomTree, @nospecialize(a::LLVM.Instruction), @nospecialize(b::LLVM.Instruction))::Bool
    return LLVM.API.LLVMDominatorTreeInstructionDominates(
        domtree, Base.unsafe_convert(LLVM.API.LLVMValueRef, a), Base.unsafe_convert(LLVM.API.LLVMValueRef, b)
    ) != 0
end

nodecayed_dominates(domtree::LLVM.DomTree, @nospecialize(v::LLVM.Value), q::LLVM.PHIInst)::Bool =
    !isa(v, LLVM.Instruction) || instruction_dominates(domtree, v, q)

function fold_redundant_nodecayed_phis!(domtree::LLVM.DomTree, live::Set{LLVM.PHIInst})
    changed = true
    while changed
        changed = false
        for p in collect(live)
            in(p, live) || continue
            group = LLVM.PHIInst[p]
            seen = Set{LLVM.PHIInst}(group)
            same = nothing
            ok = true
            i = 1
            while ok && i <= length(group)
                for (v, _) in (group[i]).incoming
                    sv = nodecayed_strip(v)
                    if isa(sv, LLVM.PHIInst) && in(sv, live)
                        if !in(sv, seen)
                            push!(seen, sv)
                            push!(group, sv)
                        end
                    elseif nodecayed_undef_or_poison(sv)
                        continue
                    elseif same === nothing
                        same = sv
                    elseif same != sv
                        ok = false
                        break
                    end
                end
                i += 1
            end
            (ok && same !== nothing) || continue
            castable = true
            for q in group
                castable &= nodecayed_castable(same.value_type, q.value_type)
            end
            castable || continue
            for q in group
                nodecayed_dominates(domtree, same, q) || continue
                repl = same
                if repl.value_type != q.value_type
                    b = IRBuilder()
                    position!(b, LLVM.before(first_non_phi(q.parent)))
                    repl = bitcast!(b, repl, q.value_type)
                end
                replace_uses!(q, repl)
                LLVM.API.LLVMInstructionEraseFromParent(q)
                delete!(live, q)
                changed = true
            end
        end
    end
    return
end

# Whether a value of type `from` can stand for one of type `to`, with at most a bitcast.
function nodecayed_castable(@nospecialize(from::LLVM.LLVMType), @nospecialize(to::LLVM.LLVMType))::Bool
    from == to && return true
    return isa(from, LLVM.PointerType) && isa(to, LLVM.PointerType) && from.addrspace == to.addrspace
end

function first_non_phi(bb::LLVM.BasicBlock)::LLVM.Instruction
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) || return inst
    end
    error("block without a terminator")
end

# Julia 1.11+ can keep both an Array phi and a separate phi of the raw data
# pointers stored in those Arrays. Recreate the latter from the former when each
# Array has exactly one write to its data field. This lets Enzyme use the Array's
# shadow for the data pointer as well.
function array_data_store(alloc::LLVM.CallInst, array_phi::LLVM.PHIInst)
    called_function_name(alloc) in GC_OBJECT_ALLOCATORS || return nothing
    data = nothing
    todo = LLVM.Value[alloc]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        for use in cur.uses
            user = use.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                    isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.StoreInst)
                user.operands[1] == cur && return nothing
                base, off = get_base_and_offset(user.operands[2])
                base == alloc || return nothing
                if off == 0
                    data === nothing || return nothing
                    data = user.operands[1]
                end
            elseif isa(user, LLVM.CallInst)
                if readonly_noreturn_use(user, cur)
                    continue
                end
                memoff = sizeof(Ptr{Cvoid})
                if writes_beside_memory_field(user, cur, alloc, memoff)
                    _, off = get_base_and_offset(cur)
                    off >= memoff && continue
                end
                return nothing
            elseif user == array_phi || isa(user, LLVM.LoadInst)
                continue
            else
                return nothing
            end
        end
    end
    return data
end

function matching_array_data_phi(raw_phi::LLVM.PHIInst, phis::Vector{LLVM.PHIInst})
    raw_incoming = raw_phi.incoming
    for array_phi in phis
        ty = array_phi.value_type
        (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || continue
        array_incoming = array_phi.incoming
        length(raw_incoming) == length(array_incoming) || continue
        matched = true
        for ((raw, raw_bb), (array, array_bb)) in zip(raw_incoming, array_incoming)
            if raw_bb != array_bb
                matched = false
                break
            end
            alloc, off = get_base_and_offset(array; offsetAllowed = false)
            if off != 0 || !(isa(alloc, LLVM.CallInst)) ||
                    array_data_store(alloc, array_phi) != raw
                matched = false
                break
            end
        end
        matched && return array_phi
    end
    return nothing
end

function fold_array_data_phis!(mod::LLVM.Module)
    @static if VERSION < v"1.11-"
        return nothing
    else
        for fn in mod.functions, bb in fn.blocks
            phis = LLVM.PHIInst[]
            for inst in bb.instructions
                isa(inst, LLVM.PHIInst) || break
                push!(phis, inst)
            end
            for raw_phi in phis
                ty = raw_phi.value_type
                (isa(ty, LLVM.PointerType) && ty.addrspace == 0) || continue
                # A load in this block cannot replace a phi incoming from a
                # different predecessor, since it would not dominate that edge.
                has_phi_user = false
                for use in raw_phi.uses
                    if isa(use.user, LLVM.PHIInst)
                        has_phi_user = true
                        break
                    end
                end
                has_phi_user && continue
                array_phi = matching_array_data_phi(raw_phi, phis)
                array_phi === nothing && continue
                B = IRBuilder()
                position!(B, LLVM.before(first_non_phi(bb)))
                ptrty = LLVM.PointerType(LLVM.Int8Type())
                data_field = pointercast!(B, array_phi, LLVM.PointerType(ptrty, 11))
                data = load!(B, ty, data_field)
                replace_uses!(raw_phi, data)
                LLVM.API.LLVMInstructionEraseFromParent(raw_phi)
            end
        end
        return nothing
    end
end

"""
    catches_exceptions(fn::LLVM.Function) -> Bool

Whether `fn` may catch an exception it raised: it enters a handler (`try`), which Julia
1.10 does with `jl_enter_handler` and a `setjmp`, a `returns_twice` call.
"""
function catches_exceptions(fn::LLVM.Function)
    for bb in fn.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        callee = inst.called_operand
        isa(callee, LLVM.Function) && is_exception_handler(callee) && return true
    end
    return false
end

# Whether a call of `callee` enters an exception handler (see `catches_exceptions`).
function is_exception_handler(callee::LLVM.Function)::Bool
    handlers = (
        "julia.except_enter", "jl_enter_handler", "ijl_enter_handler", "jl_setjmp",
        "ijl_setjmp", "__sigsetjmp", "sigsetjmp", "_setjmp", "setjmp",
    )
    return callee.name in handlers || haskey(callee.function_attributes, :returns_twice)
end

function never_returns(call::LLVM.CallInst)
    callee = call.called_operand
    isa(callee, LLVM.Function) && is_noreturn(callee) && return true
    noreturn = (EnumAttribute(:noreturn)).kind
    for attr in callsite_function_attributes(call)
        isa(attr, LLVM.EnumAttribute) && attr.kind == noreturn && return true
    end
    return false
end

"""
    fresh_array_length_loads(alloc::LLVM.CallInst, catches::Bool) -> Union{Vector{LLVM.LoadInst}, Nothing}

The loads of the length of the vector `alloc`, a call of `jl_alloc_array_1d(atype, n)`,
that are certain to read `n`: those of its `length` and `nrows` fields (byte offsets 8
and 24 of Julia 1.10's `jl_array_t`). Only the runtime's resize functions change those
fields, and they receive the array. So this answers `nothing` unless every use of the
array, through casts and constant-offset GEPs, is a load, a comparison, or a write
barrier or GC preserve, which do not resize it. A store of the array, passing it to any
other call, a merge with another value and a store into its header all answer `nothing`.
The loads of its data pointer, and what is stored through that pointer, are not uses of
the header. A call that never returns, such as the bounds error a checked read throws,
may also receive the array when the function cannot catch (`catches` is false): no load
of the function runs after it.
"""
function fresh_array_length_loads(alloc::LLVM.CallInst, catches::Bool)
    lengths = LLVM.LoadInst[]
    todo = LLVM.Value[alloc]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        for use in cur.uses
            user = use.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, user)
            elseif isa(user, LLVM.GetElementPtrInst)
                base, _ = get_base_and_offset(user)
                base == alloc || return nothing
                push!(todo, user)
            elseif isa(user, LLVM.LoadInst)
                (Bool(LLVM.API.LLVMGetVolatile(user)) || LLVM.isatomic(user)) && continue
                user.value_type == LLVM.IntType(8 * sizeof(Int)) || continue
                base, off = get_base_and_offset(cur)
                base == alloc || return nothing
                off in (8, 24) && push!(lengths, user)
            elseif isa(user, LLVM.ICmpInst)
                continue
            elseif isa(user, LLVM.CallInst)
                fn = user.called_operand
                isa(fn, LLVM.Function) || return nothing
                fn.name in ("julia.write_barrier", "llvm.julia.gc_preserve_begin") &&
                    continue
                !catches && never_returns(user) && continue
                return nothing
            else
                return nothing
            end
        end
    end
    return lengths
end

"""
    fold_fresh_array_lengths!(mod::LLVM.Module) -> Bool

Replace each load of the length of a vector that `jl_alloc_array_1d(atype, n)` made in
the same function by `n`, where `fresh_array_length_loads` shows that nothing can have
resized it (Julia 1.10; later versions build an array's header with stores that LLVM
already forwards).

On Julia 1.10 the allocator is opaque, so a loop over `eachindex(out)` after
`out = similar(r)` reads the bound from `out`. The reverse pass then needs `out` itself
for that bound. When the allocation is in a loop, Enzyme rebuilds it there (rematerializes
it, which allocates it again and replays every store into it) only to read its length.
After the fold the reverse pass reads `n` instead and needs no copy of `out`.
"""
function fold_fresh_array_lengths!(mod::LLVM.Module)
    @static if VERSION >= v"1.11-"
        return false
    else
        changed = false
        for fn in mod.functions
            allocs = LLVM.CallInst[]
            for bb in fn.blocks, inst in bb.instructions
                isa(inst, LLVM.CallInst) || continue
                callee = inst.called_operand
                isa(callee, LLVM.Function) || continue
                callee.name in ("jl_alloc_array_1d", "ijl_alloc_array_1d") || continue
                push!(allocs, inst)
            end
            isempty(allocs) && continue
            catches = catches_exceptions(fn)
            for alloc in allocs
                n = collect(alloc.arguments)[2]
                lengths = fresh_array_length_loads(alloc, catches)
                lengths === nothing && continue
                for ld in lengths
                    ld.value_type == n.value_type || continue
                    replace_uses!(ld, n)
                    LLVM.API.LLVMInstructionEraseFromParent(ld)
                    changed = true
                end
            end
        end
        return changed
    end
end

"""
    unfold_field_phi_loads!(f::LLVM.Function) -> Bool

Turn a load through a phi of field addresses at different offsets back into a phi
of loads.

LLVM's instcombine folds a phi of two loads into one load through a phi of their
addresses. Julia 1.13.1 (LLVM 20) does so in broadcast's `unalias`, for the data
pointer of a copied `Memory` (its field at offset 8) and that of the original
`Array` (its field at offset 0). `nodecayed_phis!` then rewrites that phi into a
phi of the two objects and a phi of the offsets, and Enzyme's type analysis merges
the layouts of a `Memory` and an `Array` (`IllegalTypeAnalysisException`). Loading
in the predecessors keeps the objects apart, as they were before the fold.

The same fold makes a phi of addresses into array data (address space 13) out of a
loop-carried value that is read from an array on every edge into the loop, such as
`prev` in `prev = x[first]; for i in first+1:last; ...; prev = x[i]; end`, the shape
of a loop whose first iteration is peeled. On Julia 1.10, `nodecayed_phis!` rewrites
that phi into a phi of the array objects and a phi of byte offsets, and reloads the
data pointer from the object on every iteration. The reverse pass then reloads the
object and its data pointer on every iteration of the loop's reverse: an `i8` GEP of
the offset makes instcombine retype those loads, which drops the `!invariant.group`
Enzyme gave them, so nothing hoists them past the stores into the shadow. Loading in
the predecessors leaves a phi of the values, as in the loop that is not peeled.
`UnfoldDataPhiLoads[] = false` before a derivative compiles leaves such phis to
`nodecayed_phis!`.

Only rewrite what is certainly equivalent: a phi in address space 11 whose incoming
values are not all at the same constant offset from their base, or on Julia 1.10 a phi
in address space 13, whose users are all non-volatile loads from it in its own block that no
memory write precedes (in address space 13 also non-atomic or unordered). Each load is
re-created before the terminator of every predecessor. An edge whose predecessor also
branches elsewhere is split first, so no load becomes speculative.
"""
function unfold_field_phi_loads!(f::LLVM.Function)::Bool
    # Splitting an edge rebuilds the phis of the block it leads to, so the
    # candidates are collected again afterwards.
    edges = Tuple{LLVM.BasicBlock, LLVM.BasicBlock}[]
    for bb in f.blocks
        for phi in bb.instructions
            isa(phi, LLVM.PHIInst) || break
            field_phi_loads(phi) === nothing && continue
            for (_, pred) in phi.incoming
                length(pred.terminator.successors) == 1 && continue
                (pred, bb) in edges || push!(edges, (pred, bb))
            end
        end
    end
    changed = false
    builder = IRBuilder()
    for (pred, succ) in edges
        split_edge!(builder, pred, succ)
    end
    for bb in f.blocks
        phis = LLVM.PHIInst[]
        for phi in bb.instructions
            isa(phi, LLVM.PHIInst) || break
            push!(phis, phi)
        end
        for phi in phis
            loads = field_phi_loads(phi)
            loads === nothing && continue
            all_single = true
            for (_, pred) in phi.incoming
                all_single &= length(pred.terminator.successors) == 1
            end
            all_single || continue
            unfold_field_phi_loads!(builder, phi, loads)
            changed = true
        end
    end
    dispose(builder)
    return changed
end

# Whether `unfold_field_phi_loads!` also turns loads through a phi of addresses into
# array data (address space 13) into a phi of loads (see its docstring).
const UnfoldDataPhiLoads = Ref(true)

# The loads `unfold_field_phi_loads!` moves out of `phi`'s block, or `nothing`.
function field_phi_loads(phi::LLVM.PHIInst)::Union{Nothing, Vector{LLVM.LoadInst}}
    ty = phi.value_type
    isa(ty, LLVM.PointerType) || return nothing
    # Later versions read the data pointer through `julia.gc_loaded`, and their phis of
    # data addresses are left to `nodecayed_phis!` as before.
    data = VERSION < v"1.11-" && ty.addrspace == 13
    if data
        UnfoldDataPhiLoads[] || return nothing
    elseif ty.addrspace != Derived
        return nothing
    end
    bb = phi.parent
    offset = nothing
    same = true
    for (v, pred) in phi.incoming
        count(Base.Fix2(==, bb), pred.terminator.successors) == 1 || return nothing
        data && continue
        _, off = get_base_and_offset(v)
        offset === nothing || offset == off || (same = false)
        offset = off
    end
    same && !data && return nothing
    loads = LLVM.LoadInst[]
    for u in phi.uses
        ld = u.user
        (isa(ld, LLVM.LoadInst) && ld.parent == bb) || return nothing
        Bool(LLVM.API.LLVMGetVolatile(ld)) && return nothing
        data && !unfoldable_phi_load(ld) && return nothing
        ld in loads || push!(loads, ld)
    end
    isempty(loads) && return nothing
    # A write before one of the loads could change what it reads.
    remaining = length(loads)
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) && continue
        if isa(inst, LLVM.LoadInst) && inst in loads
            remaining -= 1
            remaining == 0 && break
        elseif root_path_may_write(inst)
            return nothing
        end
    end
    return loads
end

function unfold_field_phi_loads!(builder::LLVM.IRBuilder, phi::LLVM.PHIInst, loads::Vector{LLVM.LoadInst})
    for ld in loads
        position!(builder, LLVM.before(phi))
        merged = phi!(builder, ld.value_type, ld.name)
        for (v, pred) in phi.incoming
            position!(builder, LLVM.before(pred.terminator))
            clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(ld))
            LLVM.API.LLVMSetOperand(clone, 0, v)
            LLVM.API.LLVMInsertIntoBuilderWithName(builder, clone, ld.name)
            push!(merged.incoming, (clone, pred))
        end
        # Memory metadata such as `!tbaa` is not allowed on a phi.
        for k in ("enzyme_type", "enzyme_inactive", "enzyme_active")
            haskey(ld.metadata, k) && (merged.metadata[k] = ld.metadata[k])
        end
        replace_uses!(ld, merged)
        LLVM.erase!(ld)
    end
    LLVM.erase!(phi)
    return
end

# The distance that the offset of the phi `inst` of pointers into a `Memory` counts from, or `nothing` for the start of the memory.
# `incoming` holds those of the incoming pointers, as `nodecayed_getparent` returns them.
function join_data_distances!(
        distances::Dict{LLVM.PHIInst, LLVM.PHIInst}, created::Set{LLVM.PHIInst}, inst::LLVM.PHIInst,
        incoming::Vector{Tuple{Union{Nothing, LLVM.Value}, LLVM.BasicBlock}}
    )::Union{Nothing, LLVM.PHIInst}
    haskey(distances, inst) || return nothing
    phi = distances[inst]
    at_start = true
    for (distance, _) in incoming
        at_start &= distance === nothing || distance == phi
    end
    if at_start
        replace_uses!(phi, no_distance())
        delete!(created, phi)
        delete!(distances, inst)
        LLVM.API.LLVMInstructionEraseFromParent(phi)
        return nothing
    end
    values = Tuple{LLVM.Value, LLVM.BasicBlock}[]
    for (distance, bb) in incoming
        push!(values, (something(distance, no_distance()), bb))
    end
    append!(phi.incoming, values)
    return phi
end

function data_distance_function!(mod::LLVM.Module, name::String)::Tuple{LLVM.Function, LLVM.FunctionType}
    pointer = LLVM.PointerType(LLVM.IntType(8))
    FT = LLVM.FunctionType(pointer, LLVM.LLVMType[pointer, pointer])
    f, _ = get_function!(mod, name, FT)
    isempty(collect(f.function_attributes)) || return f, FT
    attributes = f.function_attributes
    for kind in (:nounwind, :willreturn, :nosync, :nofree)
        push!(attributes, EnumAttribute(kind))
    end
    # An outer derivative reads the distances and addresses from the tape of the inner one, where only this call says what they are.
    type = TypeTree(API.DT_Pointer, mod.context)
    only!(type, -1)
    is_pointer = StringAttribute("enzyme_type", string(type))
    for i in 1:2
        push!(f.parameter_attributes[i], is_pointer)
    end
    if name == DATA_AT_DISTANCE
        f.memory_effects = LLVM.MemoryEffects(:none)
        push!(attributes, StringAttribute("enzyme_math", "julia.gc_loaded"))
        # The reverse pass needs the address in the `Memory` it finds in the array, so the forward pass keeps the distance.
        push!(attributes, StringAttribute("enzyme_shouldrecompute"))
        push!(attributes, StringAttribute("enzyme_nocache"))
    else
        # It reads nothing. But the reverse pass must not compute it again, after the array got another start.
        f.memory_effects = LLVM.MemoryEffects(argmem = :read)
        push!(f.return_attributes, is_pointer)
    end
    return f, FT
end

function call_data_distance!(b::LLVM.IRBuilder, name::String, @nospecialize(first::LLVM.Value), @nospecialize(second::LLVM.Value))::LLVM.Value
    f, FT = data_distance_function!(b.insert_block.parent.parent, name)
    pointer = FT.return_type
    first.value_type == pointer || (first = pointercast!(b, first, pointer))
    second.value_type == pointer || (second = pointercast!(b, second, pointer))
    return call!(b, FT, f, LLVM.Value[first, second])
end

"""
    separate_data_distances!(mod)

Give each shadow distances of its own from the start of its memory to its first element.

A vector can start behind the start of its `Memory`, for instance after a `popfirst!`, and its shadow can start elsewhere in its
own. `nodecayed_phis!` splits the address of an element into the `Memory`, the distance of the vector's first element from the
start of that memory (`data_distance!`), and an offset. The distance is a number, so libEnzyme would use that of the vector for the
shadow, too. As the result of `DISTANCE_FROM_START`, it is a value with a shadow, which `distance_from_start_augfwd` computes from
the shadow's two addresses. The forward pass keeps it for the reverse pass, which may find another start or another `Memory` in the
array.

The other analyses before differentiation know the subtraction, but not the calls, so `enzyme!` runs this pass after them. The
check for late reads runs again during the differentiation, and knows both.
`lower_data_distances!` replaces the calls after the differentiation.
"""
function separate_data_distances!(mod::LLVM.Module)::Nothing
    marked = LLVM.Instruction[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.SubInst) && haskey(inst.metadata, DATA_DISTANCE) || continue
        isa(inst.operands[1], LLVM.PtrToIntInst) && isa(inst.operands[2], LLVM.PtrToIntInst) && push!(marked, inst)
    end
    isempty(marked) && return nothing
    pointer = LLVM.PointerType(LLVM.IntType(8))
    # The distances and the choices between them, each with its replacement.
    separate = Dict{LLVM.Value, LLVM.Value}()
    @dispose b = IRBuilder() begin
        for distance in marked
            position!(b, LLVM.before(distance))
            data, start = distance.operands[1].operands[1], distance.operands[2].operands[1]
            separate[distance] = call_data_distance!(b, DISTANCE_FROM_START, start, data)
        end
        choices = LLVM.Instruction[]
        todo = copy(marked)
        while !isempty(todo)
            for user in collect(pop!(todo).users)
                (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)) && !haskey(separate, user) || continue
                position!(b, LLVM.before(user))
                separate[user] = isa(user, LLVM.PHIInst) ? phi!(b, pointer, user.name) :
                    select!(b, user.operands[1], LLVM.UndefValue(pointer), LLVM.null(pointer))
                push!(choices, user)
                push!(todo, user)
            end
        end
        for choice in choices
            new = separate[choice]
            if isa(choice, LLVM.PHIInst)
                incoming = Tuple{LLVM.Value, LLVM.BasicBlock}[]
                for (value, bb) in choice.incoming
                    position!(b, LLVM.before(bb.terminator))
                    push!(incoming, (@something(value_from(incoming, bb), separate_distance!(b, separate, value)), bb))
                end
                append!((new::LLVM.PHIInst).incoming, incoming)
            else
                position!(b, LLVM.before(choice))
                for i in 2:3
                    new.operands[i] = separate_distance!(b, separate, choice.operands[i])
                end
            end
        end
        old = vcat(marked, choices)
        for distance in old, user in collect(distance.users)
            haskey(separate, user) && continue
            position!(b, LLVM.before(user))
            if is_address_at_distance(user, distance)
                base = user.operands[1]
                owner, start = base.operands[1], base.operands[2]
                data = call_data_distance!(b, DATA_AT_DISTANCE, separate[distance], start)
                data.value_type == start.value_type || (data = bitcast!(b, data, start.value_type))
                address = call!(b, base.called_type, base.called_operand, LLVM.Value[owner, data])
                address.value_type == user.value_type || (address = bitcast!(b, address, user.value_type))
                copy_metadata!(address, user)
                replace_uses!(user, address)
                LLVM.erase!(user)
            else
                # Not an address: the number itself.
                number = ptrtoint!(b, separate[distance], distance.value_type)
                for (i, op) in enumerate(collect(user.operands))
                    op == distance && (user.operands[i] = number)
                end
            end
        end
        for distance in old
            replace_uses!(distance, LLVM.UndefValue(distance.value_type))
        end
        for distance in old
            addresses = isa(distance, LLVM.SubInst) ? collect(distance.operands) : LLVM.Value[]
            LLVM.erase!(distance)
            for address in addresses
                isempty(address.uses) && LLVM.erase!(address)
            end
        end
    end
    return nothing
end

# A block that comes into a phi twice brings the same value both times.
function value_from(incoming::Vector{Tuple{LLVM.Value, LLVM.BasicBlock}}, bb::LLVM.BasicBlock)::Union{Nothing, LLVM.Value}
    for (value, from) in incoming
        from == bb && return value
    end
    return nothing
end

function separate_distance!(b::LLVM.IRBuilder, separate::Dict{LLVM.Value, LLVM.Value}, @nospecialize(distance::LLVM.Value))::LLVM.Value
    haskey(separate, distance) && return separate[distance]
    pointer = LLVM.PointerType(LLVM.IntType(8))
    nodecayed_undef_or_poison(distance) && return LLVM.UndefValue(pointer)
    isa(distance, LLVM.ConstantInt) && LLVM.isnull(distance) && return LLVM.null(pointer)
    return inttoptr!(b, distance, pointer)
end

# Whether `user` is the address at `distance` bytes from an address of `julia.gc_loaded`.
is_address_at_distance(@nospecialize(user::LLVM.Value), @nospecialize(distance::LLVM.Value))::Bool =
    isa(user, LLVM.GetElementPtrInst) && length(user.operands) == 2 && user.operands[2] == distance &&
    user.source_element_type == LLVM.Int8Type() && called_function_name(user.operands[1]) == "julia.gc_loaded"

# After differentiation, replace the calls of `separate_data_distances!` by what they compute.
function lower_data_distances!(mod::LLVM.Module)::Nothing
    word = LLVM.IntType(8 * sizeof(Int))
    for name in (DISTANCE_FROM_START, DATA_AT_DISTANCE)
        haskey(mod.functions, name) || continue
        f = mod.functions[name]
        # An outer derivative that imports this code has to compile it again, with the calls (`uses_tape_arena`).
        isempty(f.uses) || mark_tracked_tape_pool!(mod, LOWERED_DATA_DISTANCES)
        for use in collect(f.uses)
            call = use.user::LLVM.CallInst
            @dispose b = IRBuilder() begin
                position!(b, LLVM.before(call))
                first, second = call.operands[1], call.operands[2]
                result = if name == DATA_AT_DISTANCE
                    gep!(b, LLVM.IntType(8), second, LLVM.Value[ptrtoint!(b, first, word)])
                else
                    inttoptr!(b, sub!(b, ptrtoint!(b, second, word), ptrtoint!(b, first, word)), call.value_type)
                end
                replace_uses!(call, result)
            end
            LLVM.erase!(call)
        end
        LLVM.erase!(f)
    end
    return nothing
end

# Select between objects instead of between the addrspace(11) pointers derived from them.
#
# LLVM turns the merge after a short branch into a `select`. If the two pointers were derived
# in the branches (GVN moves a repeated cast there), the `select` takes derived pointers, for
# which a phi would have been replaced by `nodecayed_phis!`. Enzyme fails with "Illegal cached
# pointer" when the reverse pass needs such a pointer: it cannot keep a derived pointer on the
# tape, only the object. This runs after the phis are replaced, whose casts it looks through.
function nodecayed_selects!(f::LLVM.Function)::Nothing
    offty = LLVM.IntType(8 * sizeof(Int))
    i8 = LLVM.IntType(8)
    b = IRBuilder()
    for bb in f.blocks, sel in collect(bb.instructions)
        isa(sel, LLVM.SelectInst) || continue
        ty = sel.value_type
        (isa(ty, LLVM.PointerType) && ty.addrspace == Derived) || continue
        lhs, loff = get_base_and_offset(sel.operands[2]; inst = sel)
        rhs, roff = get_base_and_offset(sel.operands[3]; inst = sel)
        (is_tracked_pointer(lhs.value_type) && is_tracked_pointer(rhs.value_type)) || continue
        position!(b, LLVM.before(sel))
        lhs.value_type == rhs.value_type || (rhs = bitcast!(b, rhs, lhs.value_type))
        cond = sel.operands[1]
        # Even for an undefined condition, the object and the offset must be from the same side.
        loff == roff || (cond = freeze!(b, cond))
        obj = select!(b, cond, lhs, rhs)
        ptr = addrspacecast!(b, obj, LLVM.PointerType(i8, Derived))
        if loff != 0 || roff != 0
            off = loff == roff ? LLVM.ConstantInt(offty, loff) :
                select!(b, cond, LLVM.ConstantInt(offty, loff), LLVM.ConstantInt(offty, roff))
            ptr = gep!(b, i8, ptr, LLVM.Value[off])
        end
        ptr.value_type == ty || (ptr = bitcast!(b, ptr, ty))
        replace_uses!(sel, ptr)
        LLVM.erase!(sel)
    end
    dispose(b)
    return nothing
end

# A phi of addresses of array elements, with a phi of the objects that own the memory (`null` without one) and a phi of
# the plain data pointers.
struct SplitAddressPhi
    owner::LLVM.PHIInst
    data::LLVM.PHIInst
end

# Whether `v` is a call of `julia.gc_loaded`: an address with the object that keeps its memory alive.
is_owned_address(@nospecialize(v::LLVM.Value))::Bool = isa(v, LLVM.CallInst) && called_function_name(v) == "julia.gc_loaded"

# The addresses that `v` is an offset from, through selects. `nothing` if one of them can not be split into an owner
# and a data pointer.
function address_bases(@nospecialize(v::LLVM.Value))::Union{Nothing, Vector{LLVM.Value}}
    bases = LLVM.Value[]
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[v]
    while !isempty(todo)
        v = pop!(todo)
        while isa(v, LLVM.GetElementPtrInst)
            v = v.operands[1]
        end
        v in seen && continue
        push!(seen, v)
        if isa(v, LLVM.SelectInst)
            push!(todo, v.operands[2], v.operands[3])
        elseif isa(v, LLVM.PHIInst) || is_owned_address(v) || isa(v, LLVM.PointerNull) || nodecayed_undef_or_poison(v)
            push!(bases, v)
        else
            return nothing
        end
    end
    return bases
end

# The owner and the data pointer of `v`, computed at the position of `b`.
function split_address!(b::LLVM.IRBuilder, @nospecialize(v::LLVM.Value), splits::Dict{LLVM.PHIInst, SplitAddressPhi})::Tuple{LLVM.Value, LLVM.Value}
    if isa(v, LLVM.PHIInst)
        split = splits[v]
        return split.owner, split.data
    elseif isa(v, LLVM.GetElementPtrInst)
        owner, data = split_address!(b, v.operands[1], splits)
        T = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(v))
        indices = LLVM.Value[v.operands[i] for i in 2:length(v.operands)]
        return owner, v.inbounds ? inbounds_gep!(b, T, data, indices) : gep!(b, T, data, indices)
    elseif isa(v, LLVM.SelectInst)
        owner, data = split_address!(b, v.operands[2], splits)
        owner2, data2 = split_address!(b, v.operands[3], splits)
        owner == owner2 && return owner, select!(b, v.operands[1], data, data2)
        # Even for an undefined condition, the owner and the data must be from the same side.
        cond = freeze!(b, v.operands[1])
        return select!(b, cond, owner, owner2), select!(b, cond, data, data2)
    elseif is_owned_address(v)
        return v.operands[1], v.operands[2]
    end
    # No memory
    T = LLVM.PointerType(0)
    return LLVM.null(LLVM.PointerType(10)), isa(v, LLVM.PointerNull) ? LLVM.null(T) : LLVM.UndefValue(T)
end

# The phis of `f` that merge an address without an owner, as of an array that LLVM moved to the stack, with other
# addresses, and all phis that these take their addresses from.
function unowned_address_phis(f::LLVM.Function)::Vector{LLVM.PHIInst}
    phis = LLVM.PHIInst[]
    for bb in f.blocks
        for inst in bb.instructions
            isa(inst, LLVM.PHIInst) || break
            T = inst.value_type
            isa(T, LLVM.PointerType) && T.addrspace == 13 && LLVM.isopaque(T) && push!(phis, inst)
        end
    end
    isempty(phis) && return phis
    sources = Dict{LLVM.PHIInst, Vector{LLVM.PHIInst}}()
    failed = Set{LLVM.PHIInst}()
    wanted = Set{LLVM.PHIInst}()
    for phi in phis
        sources[phi] = LLVM.PHIInst[]
        for (v, _) in phi.incoming
            bases = address_bases(v)
            if bases === nothing
                push!(failed, phi)
                break
            end
            for base in bases
                if isa(base, LLVM.PHIInst)
                    push!(sources[phi], base)
                elseif is_owned_address(base) && can_be_null(base.operands[1])
                    push!(wanted, phi)
                end
            end
        end
    end
    isempty(wanted) && return empty!(phis)
    # A phi of a phi with such an address has one too, and a phi can only be split with all that it takes.
    changed = true
    while changed
        changed = false
        for phi in phis, source in sources[phi]
            if source in wanted && !(phi in wanted)
                push!(wanted, phi)
                changed = true
            end
            if source in failed && !(phi in failed)
                push!(failed, phi)
                changed = true
            end
        end
    end
    setdiff!(wanted, failed)
    todo = collect(wanted)
    while !isempty(todo)
        for source in sources[pop!(todo)]
            source in wanted && continue
            push!(wanted, source)
            push!(todo, source)
        end
    end
    return filter!(in(wanted), phis)
end

# Give a phi of addresses, one of them without an owner, a phi of the owners and a phi of the data pointers instead.
# `nodecayed_phis!` splits an address into its owner and the offset from the data of the owner. `null` has no data: the
# offset was right in the primal, but the shadow is at another place, and its derivative was lost.
function merge_unowned_addresses!(f::LLVM.Function)::Nothing
    phis = unowned_address_phis(f)
    isempty(phis) && return nothing
    splits = Dict{LLVM.PHIInst, SplitAddressPhi}()
    created = Set{LLVM.PHIInst}()
    b = IRBuilder()
    for phi in phis
        position!(b, LLVM.before(phi))
        owner = phi!(b, LLVM.PointerType(10), "owner." * phi.name)
        data = phi!(b, LLVM.PointerType(0), "data." * phi.name)
        splits[phi] = SplitAddressPhi(owner, data)
        push!(created, owner, data)
    end
    for phi in phis
        owners = Tuple{LLVM.Value, LLVM.BasicBlock}[]
        datas = Tuple{LLVM.Value, LLVM.BasicBlock}[]
        # A block that reaches the phi over several edges passes the same value on each.
        known = Dict{LLVM.BasicBlock, Int}()
        for (i, (v, pb)) in enumerate(phi.incoming)
            j = get!(known, pb, i)
            if j == i
                position!(b, LLVM.before(pb.terminator))
                owner, data = split_address!(b, v, splits)
                push!(owners, (owner, pb))
                push!(datas, (data, pb))
            else
                push!(owners, owners[j])
                push!(datas, datas[j])
            end
        end
        append!(splits[phi].owner.incoming, owners)
        append!(splits[phi].data.incoming, datas)
    end
    T = LLVM.PointerType(13)
    FT = LLVM.FunctionType(T, LLVM.LLVMType[LLVM.PointerType(10), LLVM.PointerType(0)])
    gc_loaded, _ = get_function!(f.parent, "julia.gc_loaded", FT)
    for phi in phis
        position!(b, LLVM.before(first_non_phi(phi.parent)))
        split = splits[phi]
        replace_uses!(phi, call!(b, FT, gc_loaded, LLVM.Value[split.owner, split.data]))
    end
    for phi in phis
        erase!(phi)
    end
    dispose(b)
    fold_redundant_nodecayed_phis!(created)
    return nothing
end

function nodecayed_phis!(mod::LLVM.Module)
    # Simple handler to fix addrspace 11
    #complex handler for addrspace 13, which itself comes from a load of an
    # addrspace 10
    ctx = mod.context
    drop_address_promises!(mod)
    for f in mod.functions

        guaranteedInactive = false

        for attr in collect(f.function_attributes)
            if !isa(attr, LLVM.StringAttribute)
                continue
            end
            if attr.kind == "enzyme_inactive"
                guaranteedInactive = true
                break
            end
        end

        if guaranteedInactive
            continue
        end


        entry_ft = f.function_type

        RT = entry_ft.return_type
        inactiveRet = RT == LLVM.VoidType()

        for attr in collect(f.return_attributes)
            if !isa(attr, LLVM.StringAttribute)
                continue
            end
            if attr.kind == "enzyme_inactive"
                inactiveRet = true
                break
            end
        end

        if inactiveRet
            for idx in 1:length(f.parameters)
                inactiveParm = false
                for attr in collect(f.parameter_attributes[idx])
                    if !isa(attr, LLVM.StringAttribute)
                        continue
                    end
                    if attr.kind == "enzyme_inactive"
                        inactiveParm = true
                        break
                    end
                end
                if !inactiveParm
                    inactiveRet = false
                    break
                end
            end
            if inactiveRet
                continue
            end
        end

        offty = LLVM.IntType(8 * sizeof(Int))
        i8 = LLVM.IntType(8)

        # A phi that merges an addrspace(11) argument with a pointer into an object has
        # no parent to give it below, and libEnzyme cannot move one side of a phi that merges
        # a stack slot of references with another address to the heap. Load through both in
        # their predecessors instead.
        unfold_argument_phi_loads!(f)
        merge_unowned_addresses!(f)

        for addr in (11, 13)

            nextvs = Dict{LLVM.PHIInst, LLVM.PHIInst}()
            failed = Tuple{LLVM.PHIInst, EnzymeInternalError}[]
            # The phis created below that are still in the function.
            created = Set{LLVM.PHIInst}()
            mtodo = Vector{LLVM.PHIInst}[]
            goffsets = Dict{LLVM.PHIInst, LLVM.PHIInst}()
            # For each phi of pointers into a `Memory`, the distance of the data pointer that its offset counts from.
            distances = Dict{LLVM.PHIInst, LLVM.PHIInst}()
            nonphis = LLVM.Instruction[]
            anyV = false
            for bb in f.blocks
                todo = LLVM.PHIInst[]
                nonphi = nothing
                for inst in bb.instructions
                    if !isa(inst, LLVM.PHIInst)
                        nonphi = inst
                        break
                    end
                    ty = inst.value_type
                    if !isa(ty, LLVM.PointerType)
                        continue
                    end
                    if ty.addrspace != addr
                        continue
                    end
                    if addr == 11 && nodecayed_all_args(inst)
                        continue
                    end

                    push!(todo, inst)
                    nb = IRBuilder()
                    position!(nb, LLVM.before(inst))
                    el_ty = if addr == 11 && !LLVM.isopaque(ty)
                        ty.element_type
                    else
                        LLVM.StructType(LLVM.LLVMType[])
                    end
                    nphi = phi!(
                        nb,
                        LLVM.PointerType(el_ty, 10),
                        "nodecayed." * inst.name,
                    )
                    nextvs[inst] = nphi
                    push!(created, nphi)
                    anyV = true

                    goffsets[inst] = phi!(nb, offty, "nodecayedoff." * inst.name)
                    push!(created, goffsets[inst])

                    if VERSION >= v"1.11-" && addr == 13
                        distances[inst] = phi!(nb, offty, "nodecayeddistance." * inst.name)
                        push!(created, distances[inst])
                    end
                end
                push!(mtodo, todo)
                push!(nonphis, nonphi)
            end
            for (bb, todo, nonphi) in zip(f.blocks, mtodo, nonphis)

                for inst in todo
                    ty = inst.value_type
                    el_ty = if addr == 11 && !LLVM.isopaque(ty)
                        ty.element_type
                    else
                        LLVM.StructType(LLVM.LLVMType[])
                    end
                    nvs = Tuple{LLVM.Value, LLVM.BasicBlock}[]
                    offsets = Tuple{LLVM.Value, LLVM.BasicBlock}[]
                    starts = Tuple{Union{Nothing, LLVM.Value}, LLVM.BasicBlock}[]
                    try
                        for (v, pb) in inst.incoming
                            done = false
                            for ((nv, pb0), (offset, pb1), (distance, pb2)) in zip(nvs, offsets, starts)
                                if pb0 == pb
                                    push!(nvs, (nv, pb))
                                    push!(offsets, (offset, pb))
                                    push!(starts, (distance, pb))
                                    done = true
                                    break
                                end
                            end
                            if done
                                continue
                            end

                            v0 = v

                            b = IRBuilder()
                            position!(b, LLVM.before(pb.terminator))

                            phicache = Dict{LLVM.PHIInst, Tuple{LLVM.PHIInst, LLVM.PHIInst}}()
                            st = NoDecayedPhiState(addr, offty, ctx, f, inst, v0, nextvs, goffsets, phicache, distances)
                            v, offset, hadload, distance = nodecayed_getparent(st, b, v, LLVM.ConstantInt(offty, 0), false)

                            if addr == 13
                                @assert hadload
                            end

                            if !LLVM.isopaque(v.value_type) && v.value_type.element_type != el_ty
                                v = bitcast!(
                                    b,
                                    v,
                                    LLVM.PointerType(el_ty, v.value_type.addrspace),
                                )
                            end
                            push!(nvs, (v, pb))
                            push!(offsets, (offset, pb))
                            push!(starts, (distance, pb))
                        end
                    catch err
                        err isa EnzymeInternalError || rethrow()
                        push!(failed, (inst, err))
                        continue
                    end

                    nb = IRBuilder()
                    position!(nb, LLVM.before(nonphi))

                    offset = goffsets[inst]
                    append!(offset.incoming, offsets)
                    if all(x -> x[1] == offsets[1][1], offsets)
                        offset = offsets[1][1]
                    end

                    nphi = nextvs[inst]

                    function ogbc(@nospecialize(x::LLVM.Value))
                        while isa(x, LLVM.BitCastInst)
                            x = x.operands[1]
                        end
                        return x
                    end

                    if all(x -> ogbc(x[1]) == ogbc(nvs[1][1]), nvs)
                        bc = ogbc(nvs[1][1])
                        if bc.value_type != nphi.value_type
                            bc = bitcast!(nb, bc, nphi.value_type)
                        end
                        replace_uses!(nphi, bc)
                        delete!(created, nphi)
                        LLVM.API.LLVMInstructionEraseFromParent(nphi)
                        nphi = bc
                    else
                        append!(nphi.incoming, nvs)
                    end

                    if addr == 13
                        @static if VERSION < v"1.11-"
                            nphi = bitcast!(nb, nphi, LLVM.PointerType(ty, 10))
                            nphi = addrspacecast!(nb, nphi, LLVM.PointerType(ty, 11))
                            nphi = load!(nb, ty, nphi)
                        else
                            base_obj = nphi

                            jlt = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
                            pjlt = LLVM.PointerType(jlt)

                            nphi = get_memory_data(nb, nphi)
                            nphi = bitcast!(nb, nphi, pjlt)

                            GTy = LLVM.FunctionType(LLVM.PointerType(jlt, 13), LLVM.LLVMType[jlt, pjlt])
                            gcloaded, _ = get_function!(
                                mod,
                                "julia.gc_loaded",
                                GTy
                            )
                            nphi = call!(nb, GTy, gcloaded, LLVM.Value[base_obj, nphi])
                            distance = join_data_distances!(distances, created, inst, starts)
                            if distance !== nothing
                                nphi = bitcast!(nb, nphi, LLVM.PointerType(i8, ty.addrspace))
                                nphi = gep!(nb, i8, nphi, LLVM.Value[distance])
                            end
                            if nphi.value_type != ty
                                nphi = bitcast!(nb, nphi, ty)
                            end
                        end
                    else
                        nphi = addrspacecast!(nb, nphi, ty)
                    end
                    if !isa(offset, LLVM.ConstantInt) || !LLVM.isnull(offset)
                        nphi = bitcast!(nb, nphi, LLVM.PointerType(i8, ty.addrspace))
                        nphi = gep!(nb, i8, nphi, [offset])
                        nphi = bitcast!(nb, nphi, ty)
                    end
                    replace_uses!(inst, nphi)
                end
                for inst in todo
                    any(x -> x[1] == inst, failed) && continue
                    erase!(inst)
                end
            end
            # The placeholders of the phis that failed above never get incoming
            # values, so they are not foldable; `nodecayed_cut_failed!` removes them.
            # Fold first: the cut erases dead code, which can hold phis in `created`.
            for (inst, _) in failed
                delete!(created, nextvs[inst])
                delete!(created, goffsets[inst])
                haskey(distances, inst) && delete!(created, distances[inst])
            end
            fold_redundant_nodecayed_phis!(created)
            if !isempty(failed)
                nodecayed_cut_failed!(f, failed)
            end
        end
        nodecayed_selects!(f)
    end
    return nothing
end

function is_sret_like_attr(attr::LLVM.Attribute)::Bool
    sretkind = :sret
    k = attr.kind
    return k == sretkind ||
        k == "enzyme_sret" ||
        k == "enzymejl_returnRoots" ||
        k == "enzymejl_rooted_typ"
end

"""
    decay_args_readonly(st, fop, args)

Whether the call `st` merely reads through each of the argument positions in
`args`. That is the case when the position itself is marked `readonly` /
`readnone`, or when the callee as a whole only reads memory -- which is how
plain libcalls such as `memcmp` are annotated. Positions that carry an
sret-like marker are never treated as read-only, since the callee writes the
object back through them.
"""
function decay_args_readonly(
        st::LLVM.CallInst,
        @nospecialize(fop::LLVM.Value),
        args::Vector{Int},
    )::Bool
    fn_readonly = false
    for attr in collect(st.function_attributes)
        if is_readonly(attr)
            fn_readonly = true
            break
        end
    end
    if !fn_readonly && isa(fop, LLVM.Function) && is_readonly(fop)
        fn_readonly = true
    end
    for i in args
        attrs = collect(st.argument_attributes[i])
        # vararg arguments only have call site attributes
        if isa(fop, LLVM.Function) && i <= length(fop.parameters)
            append!(attrs, collect(fop.parameter_attributes[i]))
        end
        arg_readonly = fn_readonly
        for attr in attrs
            if is_sret_like_attr(attr)
                return false
            end
            if is_readonly(attr)
                arg_readonly = true
            end
        end
        if !arg_readonly
            return false
        end
    end
    return true
end

"""
    legalize_readonly_decay!(st, inst, args)

Rewrite the argument positions `args` of the read-only call `st`, all of which
are the illegal `addrspace(10) -> addrspace(0)` cast `inst`, to use a legally
derived pointer instead: decay to addrspace 11 and go through
`julia.pointer_from_objref`, with the object gc-preserved across the call.
Julia's late GC lowering understands that form; the raw cast it does not.
"""
function legalize_readonly_decay!(
        st::LLVM.CallInst,
        inst::LLVM.Instruction,
        args::Vector{Int},
    )
    obj = inst.operands[1]
    nb = IRBuilder()
    position!(nb, LLVM.before(st))
    if obj.value_type.addrspace == Derived
        # Already derived: preserve the tracked object it points into.
        token = emit_gc_preserve_begin(nb, LLVM.Value[decay_tracked_base(obj)])
        derived = obj
    else
        token = emit_gc_preserve_begin(nb, LLVM.Value[obj])
        derived = if LLVM.isopaque(obj.value_type)
            addrspacecast!(nb, obj, LLVM.PointerType(Derived))
        else
            T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
            addrspacecast!(
                nb,
                bitcast!(nb, obj, LLVM.PointerType(T_jlvalue, Tracked)),
                LLVM.PointerType(T_jlvalue, Derived),
            )
        end
    end
    raw = emit_pointerfromobjref!(nb, derived)
    if raw.value_type != inst.value_type
        raw = bitcast!(nb, raw, inst.value_type)
    end
    for i in args
        st.operands[i] = raw
    end
    eb = IRBuilder()
    position!(eb, LLVM.after(st))
    emit_gc_preserve_end(eb, token)
    return nothing
end

# The tracked (addrspace 10) object a derived pointer points into, or
# `nothing` if it does not trace back to one through GEPs and casts.
function decay_tracked_base(@nospecialize(v::LLVM.Value))
    while true
        if v.value_type.addrspace == Tracked
            return v
        end
        if isa(v, LLVM.GetElementPtrInst) ||
                isa(v, LLVM.BitCastInst) ||
                isa(v, LLVM.AddrSpaceCastInst)
            v = v.operands[1]
            continue
        end
        return nothing
    end
    return
end

# Classify the original casts before rewriting any of them. The address walk
# covers the whole module and can include instructions the rewrite erases.
function collect_decay_casts(mod::LLVM.Module)
    work = Tuple{LLVM.Function, Vector{Tuple{LLVM.AddrSpaceCastInst, Bool}}}[]
    undefined = nothing
    for f in mod.functions
        invalid = Tuple{LLVM.AddrSpaceCastInst, Bool}[]
        for bb in f.blocks, inst in bb.instructions
            inst isa LLVM.AddrSpaceCastInst || continue
            inst.value_type.addrspace == 0 || continue
            prety = inst.operands[1].value_type
            # A derived pointer into a heap-promoted returnRoots buffer can
            # also decay to addrspace 0 when passed to another call.
            if prety.addrspace == Derived
                decay_tracked_base(inst.operands[1]) === nothing && continue
            elseif prety.addrspace != Tracked
                continue
            end
            undefined === nothing && (undefined = undefined_shadow_addresses(mod))
            push!(invalid, (inst, inst in undefined))
        end
        isempty(invalid) || push!(work, (f, invalid))
    end
    return work
end

function fix_decayaddr!(mod::LLVM.Module)
    # The shadow of an allocation that libEnzyme leaves undefined in the forward pass
    # (`jl_nothing`, see undefined_shadow_stores.jl) is no object. When it is passed as the
    # `sret` buffer of an augmented call, copying the buffer in and back around the call
    # reads past `nothing` in the system image, and the write barrier of the copy back
    # dereferences whatever word lies there as an object. The call gets a zeroed buffer
    # instead, and nothing is copied back.
    for (f, invalid) in collect_decay_casts(mod)
        for (inst, placeholder) in invalid
            temp = nothing
            # A single user may consume `inst` in more than one operand, and the
            # handlers below rewrite all of them at once. Snapshot the distinct
            # users first so that detaching a use does not invalidate the
            # iteration, and so that no user is visited twice.
            seen = Set{LLVM.Value}()
            users = LLVM.Value[]
            for user in inst.users
                if !(user in seen)
                    push!(seen, user)
                    push!(users, user)
                end
            end
            for st in users
                # Storing _into_ the decay addr is okay
                # we just cannot store the decayed addr into
                # somewhere
                if isa(st, LLVM.StoreInst)
                    if st.operands[2] == inst
                        st.operands[2] = inst.operands[1]
                        nb = IRBuilder()
                        position!(nb, LLVM.after(st))
                        julia_post_cache_store(st.ref, nb.ref, reinterpret(Ptr{UInt64}, C_NULL))
                        continue
                    end
                end
                if isa(st, LLVM.LoadInst)
                    st.operands[1] = inst.operands[1]
                    continue
                end

                if isa(st, LLVM.GetElementPtrInst)
                    legal = true
                    torem = LLVM.Instruction[]
                    for u in st.uses
                        st2 = u.user
                        # Storing _into_ the decay addr is okay
                        # we just cannot store the decayed addr into
                        # somewhere
                        if isa(st2, LLVM.StoreInst)
                            if st2.operands[2] == st
                                push!(torem, st2)
                                continue
                            end
                        end
                        if isa(st2, LLVM.LoadInst)
                            push!(torem, st2)
                            continue
                        end
                        legal = false
                    end
                    if legal
                        B = IRBuilder()
                        position!(B, LLVM.after(st))
                        op1 = inst.operands[1]
                        # A derived pointer, with typed pointers too: a cast to
                        # addrspace 0 would be the illegal decay this pass removes.
                        cst = addrspacecast!(B, op1, LLVM.isopaque(op1.value_type) ? LLVM.PointerType(Derived) : LLVM.PointerType(op1.value_type.element_type, Derived))
                        gep2 = gep!(B, st.source_element_type, cst, st.operands[2:end])
                        for st2 in torem
                            if isa(st2, LLVM.StoreInst)
                                st2.operands[2] = gep2
                                nb = IRBuilder()
                                position!(nb, LLVM.after(st2))
                                julia_post_cache_store(st2.ref, nb.ref, reinterpret(Ptr{UInt64}, C_NULL))
                                continue
                            end
                            if isa(st2, LLVM.LoadInst)
                                st2.operands[1] = gep2
                                continue
                            end

                        end
                        erase!(st)
                        continue
                    end
                end

                # if isa(st, LLVM.InsertValueInst)
                #    if operands(st)[1] == inst
                #        push!(invalid, st)
                #        st.operands[1] = LLVM.UndefValue(value_type(inst))
                #        continue
                #    end
                #    if operands(st)[2] == inst
                #        push!(invalid, st)
                #        st.operands[2] = LLVM.UndefValue(value_type(inst))
                #        continue
                #    end
                # end
                if !isa(st, LLVM.CallInst)
                    bt = instruction_backtrace(st)
                    msg = sprint() do io::IO
                        println(io, string(f))
                        println(io, inst)
                        println(io, st)
                        print(io, "Illegal decay of nonnull\n")
                        if bt !== nothing
                            print(io, "\nCaused by:")
                            show_frames(io, bt)
                            println(io)
                        end
                    end
                    throw(AssertionError(msg))
                end

                fop = st.operands[end]
                if is_mem_intrinsic(fop)
                    @dispose nb = IRBuilder() begin
                        replace_mem_intrinsic!(nb, st, inst, inst.operands[1])
                    end
                    continue
                end

                # An ordinary libcall such as `memcmp` is not an intrinsic that
                # can be re-created over addrspace 10, and it has no sret to
                # copy the object through either. Since it only reads through
                # the pointer, hand it a legally derived one.
                decay_args = Int[]
                for (i, v) in enumerate(st.arguments)
                    if v == inst
                        push!(decay_args, i)
                    end
                end
                if !isempty(decay_args) && decay_args_readonly(st, fop, decay_args)
                    legalize_readonly_decay!(st, inst, decay_args)
                    continue
                end

                mayread = false
                maywrite = false
                sret = true
                sret_elty = nothing
                sretkind = :sret
                for (i, v) in enumerate(st.arguments)
                    if v == inst
                        readnone = false
                        readonly = false
                        writeonly = false
                        t_sret = false
                        # vararg arguments have no callee parameter attributes
                        param_attrs = if i <= length(fop.parameters)
                            collect(fop.parameter_attributes[i])
                        else
                            LLVM.Attribute[]
                        end
                        for a in param_attrs
                            if a.kind == sretkind
                                sret_elty = sret_ty(fop, i)
                                t_sret = true
                            end
                            if a.kind == "enzyme_sret"
                                sret_elty = sret_ty(fop, i)
                                t_sret = true
                            end
                            if a.kind == "enzymejl_returnRoots"
                                sret_elty = sret_ty(fop, i)
                                t_sret = true
                            end
                            if a.kind == "enzymejl_rooted_typ"
                                sret_elty = convert(LLVMType, AnyArray(Int(CountTrackedPointers(get_rooted_typ(fop, i)).count)))
                                t_sret = true
                            end
                            # if kind(a) == kind(StringAttribute("enzyme_sret_v"))
                            #     t_sret = true
                            # end
                            if a.kind == :readonly
                                readonly = true
                            end
                            if a.kind == :readnone
                                readnone = true
                            end
                            if a.kind == :writeonly
                                writeonly = true
                            end
                        end
                        if !t_sret
                            sret = false
                        end
                        # Copying what the callee does not touch in and back would read and
                        # write the object, which nothing else may do.
                        if readnone || i <= length(fop.parameters) && parameter_unread(fop, i)
                            continue
                        end
                        if !readonly
                            maywrite = true
                        end
                        if !writeonly
                            mayread = true
                        end
                    end
                end
                if !sret
                    msg = sprint() do io
                        println(io, "Enzyme Internal Error: did not have sret when expected")
                        println(io, "f=", string(f))
                        println(io, "inst=", string(inst))
                        println(io, "st=", string(st))
                        println(io, "fop=", string(fop))
                    end
                    throw(AssertionError(msg))
                end

                @assert sret_elty !== nothing
                if temp === nothing
                    nb = IRBuilder()
                    position!(nb, LLVM.at_begin(first(f.blocks)))
                    temp = alloca!(nb, sret_elty)
                end
                if placeholder
                    # No object to copy from or back to (see above).
                    nb = IRBuilder()
                    position!(nb, LLVM.before(st))
                    store!(nb, LLVM.null(sret_elty), temp)
                    continue
                end
                if mayread
                    nb = IRBuilder()
                    position!(nb, LLVM.before(st))
                    ld = load!(nb, sret_elty, inst.operands[1])
                    store!(nb, ld, temp)
                end
                if maywrite
                    nb = IRBuilder()
                    position!(nb, LLVM.after(st))
                    ld = load!(nb, sret_elty, temp)
                    si = store!(nb, ld, inst.operands[1])
                    julia_post_cache_store(si.ref, nb.ref, reinterpret(Ptr{UInt64}, C_NULL))
                end
            end

            if temp !== nothing
                replace_uses!(inst, temp)
            end
            erase!(inst)
        end
    end
    decay_tracked_geps!(mod)
    return nothing
end

const RETURNED_ARGUMENT = "julia.enzyme.returned_argument"

"""
    hide_returned_arguments!(mod)

Hide from the Attributor what a function that Enzyme handles itself (`enzyme_math_name`) returns: put a
call of a function without a body around it, until `show_returned_arguments!`. The Attributor would
replace the result of each call of the function by the argument that it returns, also if it gets that
from another function, or by a constant. The custom rule, or that the function is inactive, would be
lost with it, as in `returned_through_itself`. Of functions that return a pointer, this is done only for
those that return an argument, so that what the Attributor infers about new objects stays.
"""
function hide_returned_arguments!(mod::LLVM.Module)::Nothing
    for fn in collect(mod.functions)
        (isempty(fn.blocks) || enzyme_math_name(fn) === nothing) && continue
        ty = fn.function_type.return_type
        ty == LLVM.VoidType() && continue
        rets = LLVM.Instruction[]
        returned = LLVM.Value[]
        for bb in fn.blocks
            isa(bb.terminator, LLVM.RetInst) || continue
            push!(rets, bb.terminator)
            push!(returned, bb.terminator.operands[1])
        end
        isempty(rets) && continue
        if isa(ty, LLVM.PointerType)
            same = false
            for (i, arg) in enumerate(fn.parameters)
                same = same || arg.value_type == ty && returns_parameter(fn, i, returned)
            end
            same || continue
        end
        fty = LLVM.FunctionType(ty, LLVM.LLVMType[ty])
        # LLVM can rename the declaration when its name is taken. Identify it by its
        # attribute so that we never rewrite a call to an existing function.
        hide = LLVM.Function(mod, RETURNED_ARGUMENT, fty)
        push!(hide.function_attributes, StringAttribute(RETURNED_ARGUMENT))
        for attr in (:nounwind, :willreturn, :nofree, :nosync)
            push!(hide.function_attributes, EnumAttribute(attr))
        end
        hide.memory_effects = LLVM.MemoryEffects(:none)
        LLVM.@dispose B = IRBuilder() begin
            for ret in rets
                position!(B, LLVM.before(ret))
                ret.operands[1] = call!(B, fty, hide, LLVM.Value[ret.operands[1]])
            end
        end
    end
    return
end

function is_mem_intrinsic(@nospecialize(fop::LLVM.Value))::Bool
    fop isa LLVM.Function || return false
    intr = fop.intrinsic
    return intr == LLVM.Intrinsic("llvm.memcpy") ||
        intr == LLVM.Intrinsic("llvm.memmove") ||
        intr == LLVM.Intrinsic("llvm.memset")
end

function replace_mem_intrinsic!(
        B::LLVM.IRBuilder,
        st::LLVM.CallInst,
        @nospecialize(old::LLVM.Value),
        @nospecialize(rep::LLVM.Value),
    )
    intr = (st.operands[end]::LLVM.Function).intrinsic
    args = LLVM.Value[v == old ? rep : v for v in st.arguments]
    position!(B, LLVM.before(st))
    newi = if intr == LLVM.Intrinsic("llvm.memcpy")
        memcpy!(B, args[1], 0, args[2], 0, args[3])
    elseif intr == LLVM.Intrinsic("llvm.memmove")
        memmove!(B, args[1], 0, args[2], 0, args[3])
    else
        memset!(B, args[1], args[2], args[3], 0)
    end
    append!(newi.function_attributes, st.function_attributes)
    append!(newi.return_attributes, st.return_attributes)
    for i in 1:length(st.arguments)
        append!(newi.argument_attributes[i], st.argument_attributes[i])
    end
    API.EnzymeCopyMetadata(newi, st)
    erase!(st)
    return newi
end

derived_pointer_type(@nospecialize(ty::LLVM.PointerType))::LLVM.PointerType =
    LLVM.isopaque(ty) ? LLVM.PointerType(Derived) : LLVM.PointerType(ty.element_type, Derived)

function can_decay_gep_uses(@nospecialize(val::LLVM.Value))::Bool
    for u in val.uses
        user = u.user
        if user isa LLVM.LoadInst
            continue
        elseif user isa LLVM.StoreInst
            # Rewriting the destination address is legal; storing a tracked interior
            # pointer as a value is not.
            user.operands[1] == val && return false
            continue
        elseif user isa LLVM.AtomicRMWInst
            (user.operands[1] == val && user.operands[2] != val) || return false
            continue
        elseif user isa LLVM.AtomicCmpXchgInst
            (user.operands[1] == val && user.operands[2] != val && user.operands[3] != val) || return false
            continue
        elseif user isa LLVM.GetElementPtrInst
            (user.operands[1] == val && can_decay_gep_uses(user)) || return false
            continue
        elseif user isa LLVM.BitCastInst
            ty = user.value_type
            (ty isa LLVM.PointerType && ty.addrspace == Tracked && can_decay_gep_uses(user)) || return false
            continue
        elseif user isa LLVM.AddrSpaceCastInst
            # Only casts to `Derived` can be folded away; `Derived -> 0/12` is rejected by
            # `GCInvariantVerifierPass`.
            ty = user.value_type
            (ty isa LLVM.PointerType && ty.addrspace == Derived) || return false
            continue
        elseif user isa LLVM.CallInst
            is_mem_intrinsic(user.operands[end]) || return false
            args = user.arguments
            (length(args) >= 4 && args[4] isa LLVM.ConstantInt && convert(UInt, args[4]) == 0) || return false
            continue
        else
            return false
        end
    end
    return true
end

function rebuild_gep!(B::LLVM.IRBuilder, gep::LLVM.GetElementPtrInst, @nospecialize(base::LLVM.Value))::LLVM.Value
    idxs = LLVM.Value[gep.operands[i] for i in 2:length(gep.operands)]
    new_gep = if LLVM.API.LLVMIsInBounds(gep) != 0
        inbounds_gep!(B, gep.source_element_type, base, idxs, gep.name)
    else
        gep!(B, gep.source_element_type, base, idxs, gep.name)
    end
    API.EnzymeCopyMetadata(new_gep, gep)
    return new_gep
end

function rewrite_decayed_users!(
        B::LLVM.IRBuilder,
        @nospecialize(old::LLVM.Value),
        @nospecialize(rep::LLVM.Value),
        erased::Set{LLVM.Instruction},
    )
    seen = Set{LLVM.Value}()
    users = LLVM.Instruction[]
    for u in old.uses
        user = u.user
        if user isa LLVM.Instruction && !(user in seen)
            push!(seen, user)
            push!(users, user)
        end
    end
    for user in users
        if user isa LLVM.LoadInst || user isa LLVM.AtomicRMWInst || user isa LLVM.AtomicCmpXchgInst
            user.operands[1] = rep
        elseif user isa LLVM.StoreInst
            user.operands[2] = rep
        elseif user isa LLVM.GetElementPtrInst
            position!(B, LLVM.before(user))
            new_gep = rebuild_gep!(B, user, rep)
            rewrite_decayed_users!(B, user, new_gep, erased)
            push!(erased, user)
            erase!(user)
        elseif user isa LLVM.BitCastInst
            position!(B, LLVM.before(user))
            new_bc = bitcast!(B, rep, derived_pointer_type(user.value_type::LLVM.PointerType), user.name)
            API.EnzymeCopyMetadata(new_bc, user)
            rewrite_decayed_users!(B, user, new_bc, erased)
            push!(erased, user)
            erase!(user)
        elseif user isa LLVM.AddrSpaceCastInst
            dst_ty = user.value_type::LLVM.PointerType
            position!(B, LLVM.before(user))
            replacement = rep.value_type == dst_ty ? rep : bitcast!(B, rep, dst_ty)
            replace_uses!(user, replacement)
            push!(erased, user)
            erase!(user)
        elseif user isa LLVM.CallInst
            push!(erased, user)
            replace_mem_intrinsic!(B, user, old, rep)
        end
    end
    return nothing
end

# Undo `hide_returned_arguments!`.
function show_returned_arguments!(mod::LLVM.Module)::Nothing
    for fn in collect(mod.functions)
        haskey(fn.function_attributes, RETURNED_ARGUMENT) || continue
        for u in collect(fn.uses)
            inst = u.user::LLVM.CallInst
            replace_uses!(inst, inst.arguments[1])
            erase!(inst)
        end
        erase!(fn)
    end
    return nothing
end

# Julia's strong `GCInvariantVerifierPass` forbids `getelementptr` directly on a GC-tracked
# (`addrspace(10)`) pointer, and at `-O0` an un-decayed interior tracked pointer can be
# mistakenly rooted as a GC object by `LateLowerGCFrame`. Decay each tracked GEP base to
# `Derived` (`addrspace(11)`) first and rewrite its users accordingly.
function decay_tracked_geps!(mod::LLVM.Module)::Bool
    changed = false
    @dispose B = IRBuilder() begin
        for f in mod.functions
            geps = LLVM.GetElementPtrInst[]
            for bb in f.blocks, inst in bb.instructions
                if inst isa LLVM.GetElementPtrInst
                    pty = inst.operands[1].value_type
                    if pty isa LLVM.PointerType && pty.addrspace == Tracked
                        push!(geps, inst)
                    end
                end
            end
            isempty(geps) && continue
            erased = Set{LLVM.Instruction}()
            for gep in geps
                gep in erased && continue
                if isempty(gep.uses)
                    push!(erased, gep)
                    erase!(gep)
                    changed = true
                    continue
                end
                can_decay_gep_uses(gep) || continue
                position!(B, LLVM.before(gep))
                base = gep.operands[1]
                decayed = addrspacecast!(B, base, derived_pointer_type(base.value_type::LLVM.PointerType))
                new_gep = rebuild_gep!(B, gep, decayed)
                rewrite_decayed_users!(B, gep, new_gep, erased)
                push!(erased, gep)
                erase!(gep)
                changed = true
            end
        end
    end
    return changed
end

function pre_attr!(mod::LLVM.Module, run_attr)
    if run_attr
        hide_returned_arguments!(mod)
        for fn in mod.functions
            if isempty(fn.blocks)
                continue
            end
            attrs = collect(fn.function_attributes)
            prevent = any(
                attr.kind == PRESERVEPRIMAL_ATTR_KIND for attr in attrs
            )
            if !prevent
                continue
            end

            if fn.linkage == LLVM.Linkage.Internal
                push!(fn.function_attributes, StringAttribute("restorelinkage_internal"))
                fn.linkage = LLVM.Linkage.External
            end

            if fn.linkage == LLVM.Linkage.Private
                push!(fn.function_attributes, StringAttribute("restorelinkage_private"))
                fn.linkage = LLVM.Linkage.External
            end
            continue

            if !haskey(fn.function_attributes, :noinline)
                push!(fn.function_attributes, EnumAttribute(:noinline))
                push!(fn.function_attributes, StringAttribute("remove_noinline"))
            end

            if !haskey(fn.function_attributes, :optnone)
                push!(fn.function_attributes, EnumAttribute(:optnone))
                push!(fn.function_attributes, StringAttribute("remove_optnone"))
            end
        end
    end
    return nothing

    for fn in collect(mod.functions)
        if isempty(fn.blocks)
            continue
        end
        if fn.linkage != LLVM.Linkage.Internal &&
                fn.linkage != LLVM.Linkage.Private
            continue
        end

        fty = LLVM.FunctionType(fn)
        nfn = LLVM.Function(mod, "enzyme_attr_prev_" * enzymefn.name, fty)
        LLVM.IRBuilder() do builder
            entry = BasicBlock(nfn, "entry")
            position!(builder, LLVM.at_end(entry))
            cv = call!(fn, [LLVM.UndefValue(ty) for ty in fty.parameters])
            push!(res.argument_attributes[1], attr)
            if fty.return_type == LLVM.VoidType()
                ret!(builder)
            else
                ret!(builder, cv)
            end
        end
    end
end

function post_attr!(mod::LLVM.Module, run_attr)
    if run_attr
        show_returned_arguments!(mod)
        for fn in mod.functions
            if haskey(fn.function_attributes, "restorelinkage_internal")
                delete!(fn.function_attributes, "restorelinkage_internal")
                fn.linkage = LLVM.Linkage.Internal
            end

            if haskey(fn.function_attributes, "restorelinkage_private")
                delete!(fn.function_attributes, "restorelinkage_private")
                fn.linkage = LLVM.Linkage.Private
            end

            if haskey(fn.function_attributes, "remove_noinline")
                delete!(fn.function_attributes, :noinline)
                delete!(fn.function_attributes, "remove_noinline")
            end

            if haskey(fn.function_attributes, "remove_optnone")
                delete!(fn.function_attributes, :optnone)
                delete!(fn.function_attributes, "remove_optnone")
            end
        end
    end
    return nothing
end

"""
    constant_aggregate_element(ty, idx)

The type of element `idx` (zero-based) of a constant of type `ty`, or `nothing` when
the constant has no such element: `idx` is past the end, or `ty` is not an array, a
vector or a struct.
"""
function constant_aggregate_element(@nospecialize(ty::LLVM.LLVMType), idx::UInt64)
    idx <= typemax(Cuint) || return nothing
    if isa(ty, LLVM.ArrayType) || isa(ty, LLVM.VectorType)
        return idx < ty.length ? ty.element_type : nothing
    elseif isa(ty, LLVM.StructType)
        elems = collect(ty.elements)
        return idx < length(elems) ? elems[idx + 1] : nothing
    end
    return nothing
end

"""
    constant_gep_path(ty, gep)

The element indices that the `getelementptr` instruction `gep` appends to a path
ending at a constant of type `ty`, together with the type they select, or `nothing` when
`gep` does not address an element of that constant.

The first index must be zero. With opaque pointers the GEP may index the type of an
aggregate's first element (including further nested first elements). Include that
prefix in the path. An all-zero GEP through an unrelated type still names the address
of the aggregate itself. Leave other type mismatches and out-of-bounds indices alone.
"""
function constant_gep_path(@nospecialize(ty::LLVM.LLVMType), gep::LLVM.GetElementPtrInst)
    ops = gep.operands
    first_index = ops[2]
    first_index isa LLVM.ConstantInt && LLVM.isnull(first_index) || return nothing
    src = gep.source_element_type
    path = Cuint[]
    if src != ty
        all_zero = true
        for i in 3:length(ops)
            idx = ops[i]
            idx isa LLVM.ConstantInt || return nothing
            all_zero &= LLVM.isnull(idx)
        end
        all_zero && return path, ty
        while ty != src
            ty = constant_aggregate_element(ty, UInt64(0))
            ty === nothing && return nothing
            push!(path, 0)
        end
    end
    for i in 3:length(ops)
        idx = ops[i]
        idx isa LLVM.ConstantInt && idx.value_type.width <= 64 || return nothing
        val = LLVM.API.LLVMConstIntGetZExtValue(idx)
        ty = constant_aggregate_element(ty, val)
        ty === nothing && return nothing
        push!(path, val)
    end
    return path, ty
end

function prop_global!(g::LLVM.GlobalVariable)
    newfns = String[]
    changed = false
    # The indices from the initializer down to the constant a pointer addresses, the
    # type of that constant, and a user of the pointer.
    todo = Tuple{Vector{Cuint}, LLVM.LLVMType, LLVM.Value}[]
    for u in g.users
        push!(todo, (Cuint[], g.global_value_type, u))
    end
    while length(todo) > 0
        path, ty, var = pop!(todo)
        if isa(var, LLVM.LoadInst)
            B = IRBuilder()
            position!(B, LLVM.before(var))
            res = g.initializer
            for p in path
                res = if res.value_type isa LLVM.VectorType
                    extract_element!(B, res, LLVM.ConstantInt(p))
                else
                    extract_value!(B, res, p)
                end
            end
            changed = true
            for u in var.users
                if isa(u, LLVM.CallInst)
                    f2 = u.called_operand
                    if isa(f2, LLVM.Function)
                        push!(newfns, f2.name)
                    end
                end
            end
            if var.value_type != res.value_type
                al = alloca!(B, res.value_type)
                store!(B, res, al)
                res = load!(B, var.value_type, al)
            end
            replace_uses!(var, res)
            eraseInst(var.parent, var)
            continue
        end
        if isa(var, LLVM.AddrSpaceCastInst)
            for u in var.users
                push!(todo, (path, ty, u))
            end
            continue
        end
        if isa(var, LLVM.ConstantExpr) && var.opcode == LLVM.Opcode.AddrSpaceCast
            for u in var.users
                push!(todo, (path, ty, u))
            end
            continue
        end
        if isa(var, LLVM.GetElementPtrInst)
            element = constant_gep_path(ty, var)
            element === nothing && continue
            subpath, subty = element
            subpath = vcat(path, subpath)
            for u in var.users
                push!(todo, (subpath, subty, u))
            end
            continue
        end
    end
    return changed, newfns
end

# From https://llvm.org/doxygen/IR_2Instruction_8cpp_source.html#l00959
function mayWriteToMemory(@nospecialize(inst::LLVM.Instruction); err_is_readonly::Bool = false)::Bool
    # we will ignore fense here
    if isa(inst, LLVM.StoreInst)
        return true
    end
    if isa(inst, LLVM.VAArgInst)
        return true
    end
    if isa(inst, LLVM.AtomicCmpXchgInst)
        return true
    end
    if isa(inst, LLVM.AtomicRMWInst)
        return true
    end
    if isa(inst, LLVM.CatchPadInst)
        return true
    end
    if isa(inst, LLVM.CatchRetInst)
        return true
    end
    if isa(inst, LLVM.CallInst) || isa(inst, LLVM.InvokeInst) || isa(inst, LLVM.CallBrInst)
        for attr in inst.function_attributes
            if attr.kind == READNONE_ATTR_KIND
                return false
            end
            if attr.kind == READONLY_ATTR_KIND
                return false
            end
            # Note out of spec, and only legal in context of removing unused calls
            if attr.kind == "enzyme_error" && err_is_readonly
                return false
            end
        end
        # the call site's own memory effects
        if is_readonly(LLVM.MemoryEffects(inst.memory_effects))
            return false
        end
        return true
    end
    # Ignoring load unordered case
    return false
end

function remove_readonly_unused_calls!(fn::LLVM.Function, next::Set{String})
    calls = LLVM.CallInst[]

    hasUser = false
    for u in fn.uses
        un = u.user

        # Only permit call users
        if !isa(un, LLVM.CallInst)
            return false
        end
        un = un::LLVM.CallInst

        # Passing the fn as an argument is not permitted
        for op in un.arguments
            if op == fn
                return false
            end
        end

        # Something with a user is not permitted
        for u2 in un.uses
            hasUser = true
            break
        end
        push!(calls, un)
    end

    done = Set{LLVM.Function}()
    todo = LLVM.Function[fn]

    while length(todo) != 0
        cur = pop!(todo)
        if cur in done
            continue
        end
        push!(done, cur)

        if is_readonly(cur)
            continue
        end

        if cur.name == "julia.safepoint"
            continue
        end

        if isempty(cur.blocks)
            return false
        end

        err_is_readonly = true

        for bb in cur.blocks
            for inst in bb.instructions
                if !mayWriteToMemory(inst; err_is_readonly)
                    continue
                end
                if isa(inst, LLVM.CallInst)

                    fn2 = inst.called_operand
                    if isa(fn2, LLVM.Function)
                        push!(todo, fn2)
                        continue
                    end
                end
                return false
            end
        end
    end

    changed = set_readonly!(fn)

    if length(calls) == 0 || hasUser || !is_nounwind(fn)
        return changed
    end

    for c in calls
        parentf = c.parent.parent
        push!(next, parentf.name::String)
        erase!(c)
    end
    push!(next, fn.name::String)
    return true
end

"""
    needs_return_roots(fn, i)

Whether parameter `i` of `fn` is the `returnRoots` array of an `sret` in the
first parameter.
"""
function needs_return_roots(fn::LLVM.Function, i::Integer)
    i == 2 || return false
    roots = (StringAttribute("enzymejl_returnRoots")).kind
    any(attr -> attr.kind == roots, collect(fn.parameter_attributes[2])) || return false
    sretkind = (LLVM.TypeAttribute(:sret, LLVM.Int32Type())).kind
    return any(attr -> attr.kind == sretkind, collect(fn.parameter_attributes[1]))
end

"""
    returned_through_itself(fn)::Union{Nothing, Int}

The parameter that `fn`, a function that calls itself, always returns, or `nothing`. LLVM gives
a parameter the attribute `returned` only if every return names it. A function such as
`f(a, n) = (n == 0 && return a; b = f(a, n - 1); b[1] *= 2; b)` returns it, too: the
innermost call returns `a`, and each other one what the call inside it returned.

A function that Enzyme handles itself (`enzyme_math_name`) is not looked at, even if all it does is
to return its argument: a custom rule gives its result another derivative than the argument has, and
an inactive function gives it none.
"""
function returned_through_itself(fn::LLVM.Function)::Union{Nothing, Int}
    isa(fn.function_type.return_type, LLVM.PointerType) || return nothing
    enzyme_math_name(fn) === nothing || return nothing
    returned = LLVM.Value[]
    for bb in fn.blocks
        isa(bb.terminator, LLVM.RetInst) && push!(returned, bb.terminator.operands[1])
    end
    for (i, arg) in enumerate(fn.parameters)
        arg.value_type == fn.function_type.return_type || continue
        returns_parameter(fn, i, returned) && return i
    end
    return nothing
end

# Whether each value in `returned` is parameter `i` of `fn` if a call of `fn` returns what it gets
# there, and one is the parameter itself.
function returns_parameter(fn::LLVM.Function, i::Int, returned::Vector{LLVM.Value})::Bool
    arg = fn.parameters[i]
    todo = copy(returned)
    seen = Set{LLVM.Value}()
    direct = false
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        if val == arg
            direct = true
        elseif isa(val, LLVM.PHIInst)
            for (from, _) in val.incoming
                push!(todo, from)
            end
        elseif isa(val, LLVM.SelectInst)
            push!(todo, val.operands[2], val.operands[3])
        elseif isa(val, LLVM.CallInst) && val.called_operand == fn && val.called_type == fn.function_type
            push!(todo, val.arguments[i])
        else
            return false
        end
    end
    return direct
end

# An existing `returned` on either the function or a call lets us or InstCombine
# replace the result before the Attributor runs. The primal equality says nothing
# about the derivative supplied by a rule.
function drop_rule_returned!(fn::LLVM.Function)::Nothing
    haskey(fn.function_attributes, "enzyme_math") || return nothing
    fn.function_type.return_type == LLVM.VoidType() && return nothing
    for i in 1:length(fn.parameters)
        attrs = fn.parameter_attributes[i]
        haskey(attrs, :returned) && delete!(attrs, EnumAttribute(:returned))
    end
    for call in fn.users
        isa(call, LLVM.CallBase) && call.called_operand == fn || continue
        for i in 1:length(call.arguments)
            attrs = call.argument_attributes[i]
            haskey(attrs, :returned) && delete!(attrs, EnumAttribute(:returned))
        end
    end
    return nothing
end

function propagate_returned!(mod::LLVM.Module; keep_return_roots::Bool = false)
    globs = LLVM.GlobalVariable[]
    for g in mod.globals
        if g.linkage == LLVM.Linkage.Internal ||
                g.linkage == LLVM.Linkage.Private
            if !g.constant
                continue
            end
            push!(globs, g)
        end
    end
    todo = collect(mod.functions)
    for fn in todo
        drop_rule_returned!(fn)
    end
    while true
        next = Set{String}()
        changed = false
        for g in globs
            tc, tn = prop_global!(g)
            changed |= tc
            for f in tn
                push!(next, f::String)
            end
        end
        tofinalize = Tuple{LLVM.Function, Bool, Vector{Int64}}[]
        for fn in mod.functions
            if isempty(fn.blocks)
                continue
            end
            if remove_readonly_unused_calls!(fn, next)
                changed = true
            end
            has_user = false
            for u in fn.uses
                has_user = true
                break
            end
            attrs = collect(fn.function_attributes)
            prevent = any(
                attr.kind == PRESERVEPRIMAL_ATTR_KIND for
                    attr in attrs
            )
            # if any(kind(attr) == kind(EnumAttribute(:noinline)) for attr in attrs)
            #     continue
            # end
            argn = nothing
            toremove = Int64[]
            # Don't bother with functions we're about to delete anyways
            if has_user
                argn = returned_through_itself(fn)
                for (i, arg) in enumerate(fn.parameters)
                    if any(
                            attr.kind == RETURNED_ATTR_KIND for
                                attr in collect(fn.parameter_attributes[i])
                        )
                        argn = i
                    end

                    # GC lowering takes the argument after an sret for its
                    # returnRoots, so once the calling convention is fixed up the
                    # roots stay as long as the sret does, even if nothing reads
                    # them. Before that the fixup rebuilds any it needs.
                    if keep_return_roots && needs_return_roots(fn, i) && !(0 in toremove)
                        continue
                    end

                    # remove unused sret-like
                    if !prevent &&
                            (
                            fn.linkage == LLVM.Linkage.Internal ||
                                fn.linkage == LLVM.Linkage.Private
                        ) &&
                            any(
                            is_nocapture_attr(attr) for
                                attr in collect(fn.parameter_attributes[i])
                        )
                        val = nothing
                        illegalUse = false
                        torem = LLVM.Instruction[]

                        for u in fn.uses
                            un = u.user
                            if !isa(un, LLVM.CallInst)
                                illegalUse = true
                                break
                            end
                            if un.called_type != fn.function_type
                                illegalUse = true
                                break
                            end
                            bad = false
                            for op in un.arguments
                                if op == fn
                                    bad = true
                                    break
                                end
                            end
                            if bad
                                illegalUse = true
                                break
                            end
                            op_i = un.operands[i]
                            if !isa(op_i, LLVM.AllocaInst) && !isa(op_i, LLVM.UndefValue) && !isa(op_i, LLVM.PoisonValue)
                                illegalUse = true
                                break
                            end
                            seenfn = false
                            todo = LLVM.Instruction[]
                            if isa(op_i, LLVM.AllocaInst)
                                for u2 in op_i.uses
                                    un2 = u2.user
                                    push!(todo, un2)
                                end
                            end
                            while length(todo) > 0
                                un2 = pop!(todo)
                                if isa(un2, LLVM.BitCastInst)
                                    push!(torem, un2)
                                    for u3 in un2.uses
                                        un3 = u3.user
                                        push!(todo, un3)
                                    end
                                    continue
                                end
                                if isa(un2, LLVM.GetElementPtrInst)
                                    push!(torem, un2)
                                    for u3 in un2.uses
                                        un3 = u3.user
                                        push!(todo, un3)
                                    end
                                    continue
                                end
                                if !isa(un2, LLVM.CallInst)
                                    illegalUse = true
                                    break
                                end
                                ff = un2.called_operand
                                if !isa(ff, LLVM.Function)
                                    illegalUse = true
                                    break
                                end
                                if un2 == un && !seenfn
                                    seenfn = true
                                    continue
                                end
                                intr = ff.intrinsic
                                if intr == LLVM.Intrinsic("llvm.lifetime.start")
                                    push!(torem, un2)
                                    continue
                                end
                                if intr == LLVM.Intrinsic("llvm.lifetime.end")
                                    push!(torem, un2)
                                    continue
                                end
                                if ff.name != "llvm.enzyme.sret_use"
                                    illegalUse = true
                                    break
                                end
                                push!(torem, un2)
                            end
                            if illegalUse
                                break
                            end
                        end
                        if !illegalUse
                            has_use = false
                            for _ in arg.uses
                                has_use = true
                                break
                            end

                            argeltype = if has_use
                                argeltype0 = sret_ty(fn, i, #=btval=# nothing, #=throw_error=# false)
                                if argeltype0 === nothing
                                    illegalUse = true
                                end
                                argeltype0
                            end
                            if !illegalUse
                                for c in reverse(torem)
                                    eraseInst(c.parent, c)
                                end
                                if has_use
                                    B = IRBuilder()
                                    position!(B, LLVM.at_begin(first(fn.blocks)))
                                    al = alloca!(B, argeltype)
                                    if al.value_type != arg.value_type
                                        al = addrspacecast!(B, al, arg.value_type)
                                    end
                                    LLVM.replace_uses!(arg, al)
                                end
                            end
                        end
                    end

                    # interprocedural const prop from callers of arg
                    if !prevent && (
                            fn.linkage == LLVM.Linkage.Internal ||
                                fn.linkage == LLVM.Linkage.Private
                        )
                        val = nothing
                        illegalUse = false
                        for u in fn.uses
                            un = u.user
                            if !isa(un, LLVM.CallInst)
                                illegalUse = true
                                break
                            end
                            if un.called_type != fn.function_type
                                illegalUse = true
                                break
                            end
                            bad = false
                            for op in un.arguments
                                if op == fn
                                    bad = true
                                    break
                                end
                            end
                            if bad
                                illegalUse = true
                                break
                            end
                            op_i = un.operands[i]
                            if isa(op_i, LLVM.UndefValue) || isa(op_i, LLVM.PoisonValue)
                                continue
                            end
                            if op_i == arg
                                continue
                            end
                            if isa(op_i, LLVM.Constant)
                                if val === nothing
                                    val = op_i
                                else
                                    if val != op_i
                                        illegalUse = true
                                        break
                                    end
                                end
                                continue
                            end
                            illegalUse = true
                            break
                        end
                        if !illegalUse
                            if val === nothing
                                val = LLVM.UndefValue(arg.value_type)
                            end
                            for u in arg.users
                                if isa(u, LLVM.CallInst)
                                    f2 = u.called_operand
                                    if isa(f2, LLVM.Function)
                                        push!(next, f2.name::String)
                                    end
                                end
                                changed = true
                            end
                            LLVM.replace_uses!(arg, val)
                        end
                    end

                    # see if there are no users of the value (excluding recursive/return)
                    if !prevent
                        baduse = false
                        for u in arg.users
                            if argn == i && u isa LLVM.RetInst
                                continue
                            end
                            if !isa(u, LLVM.CallInst)
                                baduse = true
                                break
                            end
                            if u.called_operand != fn
                                baduse = true
                                break
                            end
                            for (si, op) in enumerate(u.operands)
                                if si == i
                                    continue
                                end
                                if op == arg
                                    baduse = true
                                    break
                                end
                            end
                            if baduse
                                break
                            end
                        end
                        if !baduse
                            push!(toremove, i - 1)
                        end
                    end
                end
            end
            illegalUse = !(
                fn.linkage == LLVM.Linkage.Internal ||
                    fn.linkage == LLVM.Linkage.Private
            )
            hasAnyUse = false
            for u in fn.uses
                un = u.user
                if !isa(un, LLVM.CallInst)
                    illegalUse = true
                    continue
                end
                if un.called_type != fn.function_type
                    illegalUse = true
                    continue
                end
                bad = false
                for op in un.arguments
                    if op == fn
                        bad = true
                        break
                    end
                end
                if bad
                    illegalUse = true
                    continue
                end
                if argn !== nothing
                    hasUse = false
                    for u2 in un.uses
                        hasUse = true
                        break
                    end
                    if hasUse
                        changed = true
                        push!(next, (un::LLVM.Instruction).parent.parent.name::String)
                        LLVM.replace_uses!(un, un.operands[argn])
                        # In `fn` itself, the argument may now have the uses the result had, which
                        # the check above has not seen. The next round decides about it.
                        un.parent.parent == fn && filter!(!=(argn - 1), toremove)
                    end
                else
                    for u in un.users
                        if u isa LLVM.CallInst
                            op = u.called_operand
                            if op isa LLVM.Function && op.name == "llvm.enzymefakeread"
                                continue
                            end
                        end
                        hasAnyUse = true
                        break
                    end
                end
            end
            #if the function return has no users whatsoever, remove it
            if argn === nothing &&
                    !hasAnyUse &&
                    fn.function_type.return_type != LLVM.VoidType()
                argn = -1
            end
            if argn === nothing && length(toremove) == 0
                continue
            end
            if !illegalUse
                push!(tofinalize, (fn, argn === nothing, toremove))
            end
        end
        for (fn, keepret, toremove) in tofinalize
            todo = LLVM.CallInst[]
            for u in fn.uses
                un = u.user
                push!(next, (un::LLVM.Instruction).parent.parent.name::String)
            end
            delete_writes_into_removed_args(fn, toremove, keepret)
            nm = fn.name
            #try
            nfn = LLVM.Function(
                API.EnzymeCloneFunctionWithoutReturnOrArgs(fn, keepret, toremove),
            )
            for u in fn.uses
                un = u.user
                push!(todo, un)
            end
            for un in todo
                md = un.metadata
                if !keepret && haskey(md, LLVM.MD_range)
                    delete!(md, LLVM.MD_range)
                end
                API.EnzymeSetCalledFunction(un, nfn, toremove)
            end
            eraseInst(mod, fn)
            changed = true
            # catch e
            #    break
            #end
        end
        if !changed
            break
        else
            todo = LLVM.Function[]
            for name in next
                fn = mod.functions[name]
                if fn.linkage == LLVM.Linkage.Internal ||
                        fn.linkage == LLVM.Linkage.Private
                    has_external_user = false
                    for u in fn.uses
                        user_inst = u.user
                        if isa(user_inst, LLVM.Instruction)
                            user_fn = user_inst.parent.parent
                            if user_fn != fn
                                has_external_user = true
                                break
                            end
                        else
                            has_external_user = true
                            break
                        end
                    end
                    if !has_external_user
                        erase!(fn)
                        continue
                    end
                end
                push!(todo, fn)
            end
        end
    end
    return
end

function delete_writes_into_removed_args(fn::LLVM.Function, toremove::Vector{Int64}, keepret::Bool)
    args = collect(fn.parameters)
    if !keepret
        for u in fn.users
            replace_uses!(u, LLVM.UndefValue(u.value_type))
        end
    end
    for tr in toremove
        tr = tr + 1
        todorep = Tuple{LLVM.Instruction, LLVM.Value}[]
        for opv in args[tr].uses
            u = opv.user
            push!(todorep, (u, args[tr]))
        end
        toerase = LLVM.Instruction[]
        while length(todorep) != 0
            cur, cval = pop!(todorep)
            if isa(cur, LLVM.StoreInst)
                if cur.operands[2] == cval
                    erase!(nphi)
                    continue
                end
            end
            if isa(cur, LLVM.GetElementPtrInst) ||
                    isa(cur, LLVM.BitCastInst) ||
                    isa(cur, LLVM.AddrSpaceCastInst)
                for opv in cur.uses
                    u = opv.user
                    push!(todorep, (u, cur))
                end
                continue
            end
            if isa(cur, LLVM.CallInst)
                cf = cur.called_operand
                if cf == fn
                    baduse = false
                    for (i, v) in enumerate(cur.operands)
                        if i - 1 in toremove
                            continue
                        end
                        if v == cval
                            baduse = true
                        end
                    end
                    if !baduse
                        continue
                    end
                end
            end
            if !keepret && cur isa LLVM.RetInst
                cur.operands[1] = LLVM.UndefValue(cval.value_type)
                continue
            end
            throw(AssertionError("Deleting argument with an unknown dependency, $(string(cur)) uses $(string(cval))"))
        end
    end
    return
end

function validate_return_roots!(mod::LLVM.Module)
    for f in mod.functions
        srets = []
        enzyme_srets = Int[]
        enzyme_srets_v = Int[]
        rroots = Int[]
        rroots_v = Int[]
        sretkind = :sret
        for (i, a) in enumerate(f.parameters)
            for attr in collect(f.parameter_attributes[i])
                if isa(attr, StringAttribute)
                    if attr.kind == "enzymejl_returnRoots"
                        push!(rroots, i)
                    end
                    if attr.kind == "enzymejl_returnRoots_v"
                        push!(rroots_v, i)
                    end
                    if attr.kind == "enzyme_sret"
                        push!(enzyme_srets, i)
                    end
                    if attr.kind == "enzyme_sret_v"
                        push!(enzyme_srets, i)
                    end
                end
                if attr.kind == sretkind
                    push!(srets, (i, attr))
                end
            end
        end
        if length(enzyme_srets) >= 1 && length(srets) == 0
            @assert enzyme_srets[1] == 1
            VT = LLVM.VoidType()
            if length(enzyme_srets) == 1 &&
                    f.function_type.return_type == VT &&
                    length(enzyme_srets_v) == 0
                # Upgrading to sret requires writeonly
                if !any(
                        attr.kind == :writeonly for
                            attr in collect(f.parameter_attributes[1])
                    )
                    msg = sprint() do io::IO
                        println(io, "Enzyme internal error (not writeonly sret)")
                        println(io, string(f))
                        println(
                            io,
                            "collect(parameter_attributes(f, 1))=",
                            collect(f.parameter_attributes[1]),
                        )
                    end
                    throw(AssertionError(msg))
                end

                alty = nothing
                for u in f.users
                    @assert isa(u, LLVM.CallInst)
                    @assert u.called_operand == f
                    alop = u.operands[1]
                    if !isa(alop, LLVM.AllocaInst)
                        msg = sprint() do io::IO
                            println(io, "Enzyme internal error (!isa(alop, LLVM.AllocaInst))")
                            println(io, "alop=", alop)
                            println(io, "u=", u)
                            println(io, "f=", string(f))
                        end
                        throw(AssertionError(msg))

                    end
                    @assert isa(alop, LLVM.AllocaInst)
                    nty = alop.allocated_type
                    if alty === nothing
                        alty = nty
                    else
                        @assert alty == nty
                    end
                    attr = TypeAttribute(:sret, alty)
                    push!(u.argument_attributes[1], attr)
                    delete!(u.argument_attributes[1], "enzyme_sret")
                end
                @assert alty !== nothing
                attr = TypeAttribute(:sret, alty)

                push!(f.parameter_attributes[1], attr)
                delete!(f.parameter_attributes[1], "enzyme_sret")
                srets = [(1, attr)]
                enzyme_srets = Int[]
            else

                enzyme_srets2 = Int[]
                for idx in enzyme_srets
                    alty = nothing
                    bad = false
                    for u in f.users
                        @assert isa(u, LLVM.CallInst)
                        @assert u.called_operand == f
                        alop = u.operands[1]
                        @assert isa(alop, LLVM.AllocaInst)
                        nty = alop.allocated_type
                        if any_jltypes(nty)
                            bad = true
                        end
                        delete!(u.argument_attributes[idx], "enzyme_sret")
                    end
                    if !bad
                        delete!(f.parameter_attributes[idx], "enzyme_sret")
                    else
                        push!(enzyme_srets2, idx)
                    end
                end
                enzyme_srets = enzyme_srets2

                if length(enzyme_srets) != 0
                    msg = sprint() do io::IO
                        println(io, "Enzyme internal error (length(enzyme_srets) != 0)")
                        println(io, "f=", string(f))
                        println(io, "enzyme_srets=", enzyme_srets)
                        println(io, "enzyme_srets_v=", enzyme_srets_v)
                        println(io, "srets=", srets)
                        println(io, "rroots=", rroots)
                        println(io, "rroots_v=", rroots_v)
                    end
                    throw(AssertionError(msg))
                end
            end
        end
        @assert length(enzyme_srets_v) == 0
        for (i, attr) in srets
            @assert i == 1
        end
        for i in rroots
            @assert length(srets) != 0
            @assert i == 2
        end
        # illegal
        for i in rroots_v
            @assert false
        end
    end
    return
end

function checkNoAssumeFalse(mod::LLVM.Module, shouldshow::Bool = false)
    for f in mod.functions
        for bb in f.blocks, inst in bb.instructions
            if !isa(inst, LLVM.CallInst)
                continue
            end
            cf = inst.called_function
            if cf === nothing || cf.intrinsic != LLVM.Intrinsic("llvm.assume")
                continue
            end
            op = inst.operands[1]
            if isa(op, LLVM.ConstantInt)
                op2 = convert(Bool, op)
                if !op2
                    msg = sprint() do io
                        println(io, "Enzyme Internal Error: non-constant assume condition")
                        println(io, "mod=", string(mod))
                        println(io, "f=", string(f))
                        println(io, "bb=", string(bb))
                        println(io, "op2=", string(op2))
                    end
                    throw(AssertionError(msg))
                end
            end
            if isa(op, LLVM.ICmpInst)
                if op.predicate == LLVM.IntPredicate.NE &&
                        op.operands[1] == op.operands[2]
                    msg = sprint() do io
                        println(io, "Enzyme Internal Error: non-icmp assume condition")
                        println(io, "mod=", string(mod))
                        println(io, "f=", string(f))
                        println(io, "bb=", string(bb))
                        println(io, "op=", string(op))
                    end
                    throw(AssertionError(msg))
                end
            end
        end
    end
    return
end

function removeDeadArgs!(
        mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, post_gc_fixup::Bool;
        attributor::Bool = RunAttributor[], sink_adjoints::Bool = false,
    )
    # We need to run globalopt first. This is because remove dead args will otherwise
    # take internal functions and replace their args with undef. Then on LLVM up to
    # and including 12 (but fixed 13+), Attributor will incorrectly change functions that
    # call code with undef to become unreachable, even when there exist other valid
    # callsites. See: https://godbolt.org/z/9Y3Gv6q5M
    run!(GlobalDCEPass(), mod)

    # Prevent dead-arg-elimination of functions which we may require args for in the derivative
    funcT = LLVM.FunctionType(LLVM.VoidType(), LLVMType[], vararg = true)
    if LLVM.version().major <= 15
        # These fake calls must not write memory they are passed, yet each also
        # writes inaccessible memory. On LLVM 15 a call that writes nothing is
        # deleted once it is nounwind, which InstCombine marks every call in a
        # nounwind function: InstCombine assumes an `llvm.` call that only
        # reads memory will return, and the Attributor deletes a nounwind
        # read-only call to any other function.
        func, _ = get_function!(
            mod,
            "llvm.enzymefakeuse",
            funcT,
            LLVM.Attribute[EnumAttribute(:inaccessiblememonly), EnumAttribute(:nofree)],
        )
        # The read of the pointer argument is stated at the call site.
        rfunc, _ = get_function!(
            mod,
            "llvm.enzymefakeread",
            funcT,
            LLVM.Attribute[
                EnumAttribute(:nofree),
                EnumAttribute(:inaccessiblemem_or_argmemonly),
            ],
        )
        sfunc, _ = get_function!(
            mod,
            "llvm.enzyme.sret_use",
            funcT,
            LLVM.Attribute[
                EnumAttribute(:nofree),
                EnumAttribute(:inaccessiblemem_or_argmemonly),
            ],
        )
        wfunc, _ = get_function!(
            mod,
            "llvm.enzymefakewrite",
            funcT,
            LLVM.Attribute[
                EnumAttribute(:writeonly),
                EnumAttribute(:nofree),
                EnumAttribute(:argmemonly),
            ],
        )
        rwfunc, _ = get_function!(
            mod,
            "llvm.enzymefakereadwrite",
            funcT,
            LLVM.Attribute[
                EnumAttribute(:nofree),
                EnumAttribute(:inaccessiblemem_or_argmemonly),
            ],
        )
    else
        func, _ = get_function!(
            mod, "llvm.enzymefakeuse", funcT, LLVM.Attribute[EnumAttribute(:nofree)];
            memory_effects = LLVM.MemoryEffects(:none),
        )
        rfunc, _ = get_function!(
            mod, "llvm.enzymefakeread", funcT, LLVM.Attribute[EnumAttribute(:nofree)];
            memory_effects = LLVM.MemoryEffects(argmem = :read),
        )
        sfunc, _ = get_function!(
            mod, "llvm.enzyme.sret_use", funcT, LLVM.Attribute[EnumAttribute(:nofree)];
            memory_effects = LLVM.MemoryEffects(argmem = :read),
        )
        wfunc, _ = get_function!(
            mod, "llvm.enzymefakewrite", funcT, LLVM.Attribute[EnumAttribute(:nofree)];
            memory_effects = LLVM.MemoryEffects(argmem = :write),
        )
        rwfunc, _ = get_function!(
            mod, "llvm.enzymefakereadwrite", funcT, LLVM.Attribute[EnumAttribute(:nofree)];
            memory_effects = LLVM.MemoryEffects(argmem = :read, inaccessiblemem = :write),
        )
    end

    for fn in mod.functions
        if isempty(fn.blocks)
            continue
        end

        rt = fn.function_type.return_type
        if rt isa LLVM.PointerType && rt.addrspace == 10
            for u in fn.users
                if isa(u, LLVM.CallInst)
                    B = IRBuilder()
                    position!(B, LLVM.after(u))
                    cl = call!(B, funcT, rfunc, LLVM.Value[u])
                    push!(cl.argument_attributes[1], nocapture_attr())
                    push!(cl.argument_attributes[1], EnumAttribute(:readonly))
                end
            end
        end

        sretkind = :sret

        # Ensure that interprocedural optimizations do not delete the use of gc sret or returnRoots, this will only occur on 2.
        if post_gc_fixup
            for idx in (1, 2)
                if length(collect(fn.parameters)) >= idx && any(
                        (
                            (attr isa LLVM.TypeAttribute && attr.kind == sretkind && any_jltypes(attr.value)) ||
                                (attr isa LLVM.StringAttribute && attr.kind == "enzymejl_returnRoots")
                        ) for attr in collect(fn.parameter_attributes[idx])
                    )
                    if !isempty(fn.blocks)
                        B = IRBuilder()
                        position!(B, LLVM.at_begin(fn.entry))
                        p = fn.parameters[idx]
                        cl = call!(B, funcT, wfunc, LLVM.Value[p])
                        if isa(p.value_type, LLVM.PointerType)
                            push!(cl.argument_attributes[1], nocapture_attr())
                        end
                    end
                    for u in fn.users
                        if !isa(u, LLVM.CallInst)
                            # TODO investigate if the inttoptr store that comes from reference caller poses an issue.
                            continue
                            msg = sprint() do io
                                println(io, "Unknown user of fn: ", string(u))
                                println(io, "fn: ", string(fn))
                                println(io, "mod: ", string(fn.parent))
                            end
                            throw(AssertionError(msg))
                        end
                        B = IRBuilder()
                        position!(B, LLVM.after(u))
                        inp = u.operands[idx]
                        cl = call!(B, funcT, rwfunc, LLVM.Value[inp])
                        if isa(inp.value_type, LLVM.PointerType)
                            push!(cl.argument_attributes[1], nocapture_attr())
                            push!(cl.argument_attributes[1], EnumAttribute(:readonly))
                        end
                    end
                end
            end
        end
        for idx in (1, 2)
            if length(collect(fn.parameters)) < idx
                continue
            end
            attrs = collect(fn.parameter_attributes[idx])
            if any(
                    (
                        attr.kind == sretkind ||
                            attr.kind == "enzyme_sret" ||
                            attr.kind == "enzyme_sret_v"
                    ) for attr in attrs
                ) && any_jltypes(sret_ty(fn, idx))
                for u in fn.users
                    if isa(u, LLVM.ConstantExpr)
                        for u in u.users
                            if !isa(u, LLVM.CallInst)
                                continue
                            end
                            @assert isa(u, LLVM.CallInst)
                            B = IRBuilder()
                            position!(B, LLVM.after(u))
                            inp = u.operands[idx]
                            cl = call!(B, funcT, sfunc, LLVM.Value[inp])
                            if isa(inp.value_type, LLVM.PointerType)
                                push!(cl.argument_attributes[1], nocapture_attr())
                                push!(cl.argument_attributes[1], EnumAttribute(:readonly))
                            end
                        end
                        continue
                    end
                    if !isa(u, LLVM.CallInst)
                        continue
                    end
                    @assert isa(u, LLVM.CallInst)
                    B = IRBuilder()
                    position!(B, LLVM.after(u))
                    inp = u.operands[idx]
                    cl = call!(B, funcT, sfunc, LLVM.Value[inp])
                    if isa(inp.value_type, LLVM.PointerType)
                        push!(cl.argument_attributes[1], nocapture_attr())
                        push!(cl.argument_attributes[1], EnumAttribute(:readonly))
                    end
                end
            end
        end
        attrs = collect(fn.function_attributes)
        prevent = any(
            attr.kind == PRESERVEPRIMAL_ATTR_KIND for attr in attrs
        )
        # && any(kind(attr) == kind(StringAttribute("enzyme_math")) for attr in attrs)
        if prevent
            B = IRBuilder()
            position!(B, LLVM.at_begin(first(fn.blocks)))
            call!(B, funcT, func, LLVM.Value[p for p in fn.parameters])
        end
    end
    propagate_returned!(mod; keep_return_roots = post_gc_fixup)
    LLVM.@dispose pb = PassBuilder() begin
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, StashGCAllocTypes())
        register!(pb, RestoreAllocaType())
        sink_adjoints && register!(pb, SinkAdjointInitializersPass())
        sink_adjoints && register!(pb, PromoteStackSlotsPass())
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, InstCombinePass())
                add!(fpm, JLInstSimplifyPass())
                add!(fpm, StashGCAllocTypes())
                add!(fpm, AllocOptPass())
                add!(fpm, RestoreAllocaType())
                sink_adjoints && add!(fpm, SinkAdjointInitializersPass())
                sink_adjoints && add!(fpm, PromoteStackSlotsPass())
                add!(fpm, SROAPass())
                add!(fpm, EarlyCSEPass())
            end
        end
        LLVM.run!(pb, mod)
    end
    propagate_returned!(mod; keep_return_roots = post_gc_fixup)
    pre_attr!(mod, attributor)
    if attributor
        detect_readonly_or_throw!(mod)
        LLVM.@dispose pb = PassBuilder() begin
            register!(pb, EnzymeAttributorPass())
            add!(pb, ModulePassManager()) do mpm
                add!(mpm, EnzymeAttributorPass())
            end
            LLVM.run!(pb, mod)
        end
    end
    propagate_returned!(mod; keep_return_roots = post_gc_fixup)
    LLVM.@dispose pb = PassBuilder() begin
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, EnzymeAttributorPass())
        register!(pb, StashGCAllocTypes())
        register!(pb, RestoreAllocaType())
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, InstCombinePass())
                add!(fpm, JLInstSimplifyPass())
                add!(fpm, StashGCAllocTypes())
                add!(fpm, AllocOptPass())
                add!(fpm, RestoreAllocaType())
                add!(fpm, SROAPass())
            end
            if attributor
                add!(mpm, EnzymeAttributorPass())
            end
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, EarlyCSEPass())
            end
        end
        LLVM.run!(pb, mod)
    end
    detect_readonly_or_throw!(mod)
    post_attr!(mod, attributor)
    propagate_returned!(mod; keep_return_roots = post_gc_fixup)

    for u in rwfunc.users
        eraseInst(u.parent, u)
    end
    eraseInst(mod, rwfunc)
    for u in wfunc.users
        eraseInst(u.parent, u)
    end
    eraseInst(mod, wfunc)
    for u in rfunc.users
        eraseInst(u.parent, u)
    end
    eraseInst(mod, rfunc)
    for u in sfunc.users
        eraseInst(u.parent, u)
    end
    eraseInst(mod, sfunc)
    for u in func.users
        eraseInst(u.parent, u)
    end
    return eraseInst(mod, func)
end

function safe_atomic_to_regular_store!(f::LLVM.Function)
    changed = false
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.StoreInst)
            continue
        end
        if !haskey(inst.metadata, "enzymejl_atomicgc")
            continue
        end
        Base.delete!(inst.metadata, "enzymejl_atomicgc")
        inst.syncscope = LLVM.SyncScope("system")
        inst.ordering = LLVM.AtomicOrdering.NotAtomic
        changed = true
    end
    return changed
end

function replace_builtin_fptr!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    if !haskey(mod.functions, "jl_get_builtin_fptr")
        return false
    end
    jl_get_builtin_fptr_fn = mod.functions["jl_get_builtin_fptr"]

    to_replace_fptr = Tuple{LLVM.CallInst, LLVM.Value}[]

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
    T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
    T_int32 = LLVM.Int32Type()
    generic_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_pprjlvalue, T_int32])

    for f in collect(mod.functions)
        if isempty(f.blocks)
            continue
        end
        for bb in f.blocks, inst in bb.instructions
            if isa(inst, LLVM.CallInst)
                if inst.called_operand == jl_get_builtin_fptr_fn
                    arg1 = inst.operands[1]
                    legal, obj = absint(arg1, enzyme_ctx)
                    if legal
                        if isa(obj, DataType) && isdefined(obj, :instance)
                            obj = obj.instance
                        end
                        if isa(obj, Core.Builtin)
                            builtin_name = string(nameof(obj))
                            builtin_c_name = "jl_f_" * builtin_name
                            if haskey(mod.functions, "ijl_f_" * builtin_name)
                                builtin_c_name = "ijl_f_" * builtin_name
                            end
                            # Declare / Get the function
                            builtin_fn, _ = get_function!(mod, builtin_c_name, generic_FT)

                            # Cast fptr itself for any remaining uses
                            casted_val = builtin_fn
                            if builtin_fn.value_type != inst.value_type
                                B_fptr = IRBuilder()
                                position!(B_fptr, LLVM.before(inst))
                                casted_val = LLVM.pointercast!(B_fptr, builtin_fn, inst.value_type)
                            end
                            push!(to_replace_fptr, (inst, casted_val))
                        end
                    end
                end
            end
        end
    end

    changed = false
    for (inst, casted_val) in to_replace_fptr
        replace_uses!(inst, casted_val)
        eraseInst(inst.parent, inst)
        changed = true
    end
    return changed
end

function get_callee(inst::LLVM.CallInst)
    fn = inst.called_operand
    while true
        if isa(fn, LLVM.Function)
            return fn
        elseif isa(fn, LLVM.ConstantExpr)
            opc = fn.opcode
            if opc == LLVM.Opcode.BitCast || opc == LLVM.Opcode.AddrSpaceCast
                fn = fn.operands[1]
                continue
            end
        end
        break
    end
    return nothing
end

function md_node_name(@nospecialize(md))::String
    md isa LLVM.MDNode || return ""
    ops = md.operands
    (length(ops) >= 1 && ops[1] isa LLVM.MDString) || return ""
    return convert(String, ops[1])
end

"""
    has_const_alias_claim(inst) -> Bool

Say if `inst` carries Julia's claim that it reads constant memory: `jtbaa_const`
TBAA, or the `jnoalias_const` alias scope.
"""
function has_const_alias_claim(inst::LLVM.Instruction)::Bool
    md = inst.metadata
    if haskey(md, "tbaa")
        ops = md["tbaa"].operands
        if length(ops) >= 2 && md_node_name(ops[2]) == "jtbaa_const"
            return true
        end
    end
    if haskey(md, "alias.scope")
        for scope in md["alias.scope"].operands
            if md_node_name(scope) == "jnoalias_const"
                return true
            end
        end
    end
    return false
end

"""
    drop_const_alias_metadata!(f) -> Bool

Julia tags a load from an immutable object reached through an argument as a
read of constant memory, which no store in the same function can alias. That
holds for a Julia function on its own, but not once LLVM inlines it into a
caller that constructs the object: there the caller's initializing stores and
the callee's loads share a function, and LLVM folds the loads to `undef`.
Enzyme inlines rule functions this way, so remove the claim from the loads of
a function it is about to inline.
"""
function drop_const_alias_metadata!(f::LLVM.Function)::Bool
    changed = false
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.LoadInst) || continue
        has_const_alias_claim(inst) || continue
        md = inst.metadata
        for kind in ("tbaa", "alias.scope", "noalias")
            if haskey(md, kind)
                delete!(md, kind)
            end
        end
        changed = true
    end
    return changed
end

# LLVM's Inliner pass refuses to inline functions if their call sites have "jl_roots" operand bundles.
# This pass finds all calls to alwaysinline functions carrying "jl_roots", extracts the roots,
# wraps the call site in gc_preserve_begin/gc_preserve_end block pairs, and removes the "jl_roots" bundle
# from the call instruction itself. This preserves GC rooting safety while enabling successful inlining.
# This prevents JIT cross-module calling convention mismatches (e.g. DAE optimizing functions to fastcc
# but leaving call declarations as ccc).
function remove_alwaysinline_roots!(mod::LLVM.Module)
    changed = false
    for f in collect(mod.functions)
        if isempty(f.blocks)
            continue
        end
        if haskey(f.function_attributes, :alwaysinline)
            changed |= drop_const_alias_metadata!(f)
        end

        B = IRBuilder()
        to_rewrite = Tuple{LLVM.CallInst, Vector{LLVM.Value}, Vector{LLVM.OperandBundle}}[]

        for bb in f.blocks, inst in bb.instructions
            if isa(inst, LLVM.CallInst)
                callee = get_callee(inst)
                if callee !== nothing && isa(callee, LLVM.Function) && haskey(callee.function_attributes, :alwaysinline)
                    has_roots = false
                    roots = LLVM.Value[]

                    other_bundles = OperandBundle[]

                    for bunduse in inst.operand_bundles
                        if bunduse.tag == "jl_roots"
                            has_roots = true
                            for val in bunduse.inputs
                                push!(roots, val)
                            end
                        else
                            push!(other_bundles, bunduse)
                        end
                    end

                    if has_roots
                        push!(to_rewrite, (inst, roots, other_bundles))
                    end
                end
            end
        end

        for (inst, roots, other_bundles) in to_rewrite
            position!(B, LLVM.before(inst))
            token = emit_gc_preserve_begin(B, roots)

            prevname = inst.name
            inst.name = ""

            newinst = call!(
                B,
                inst.called_type,
                inst.called_operand,
                collect(inst.arguments),
                other_bundles,
                prevname,
            )

            append!(newinst.function_attributes, inst.function_attributes)
            append!(newinst.return_attributes, inst.return_attributes)
            for i in 1:(length(inst.arguments)::Int)
                append!(newinst.argument_attributes[i], inst.argument_attributes[i])
            end
            API.EnzymeCopyMetadata(newinst, inst)
            newinst.callconv = inst.callconv

            emit_gc_preserve_end(B, token)

            replace_uses!(inst, newinst)
            LLVM.erase!(inst)
            changed = true
        end
    end
    return changed
end


function is_cast(v::LLVM.Value)
    if isa(v, LLVM.AddrSpaceCastInst) || isa(v, LLVM.BitCastInst)
        return true
    end
    if isa(v, LLVM.ConstantExpr)
        op = v.opcode
        return op == LLVM.Opcode.AddrSpaceCast || op == LLVM.Opcode.BitCast
    end
    return false
end

function evaluates_to_nothing(inst::LLVM.Value)
    if isa(inst, LLVM.LoadInst)
        ptr = inst.operands[1]
        while is_cast(ptr)
            ptr = ptr.operands[1]
        end
        return isa(ptr, LLVM.GlobalVariable) && ptr.name == "jl_nothing"
    elseif is_cast(inst)
        return evaluates_to_nothing(inst.operands[1])
    end
    return false
end

function evaluates_to_nothing_addr(val::LLVM.Value)
    if isa(val, LLVM.ConstantExpr) && val.opcode == LLVM.Opcode.IntToPtr
        val = val.operands[1]
    end
    if isa(val, LLVM.ConstantInt) && val.value_type.width == sizeof(Int) * 8
        nothing_addr = unsafe_load(cglobal(:jl_nothing, Ptr{Cvoid}))
        return convert(UInt, val) == reinterpret(UInt, nothing_addr)
    end
    return false
end

function is_nothing_val(val::LLVM.Value)
    if isa(val, LLVM.GlobalVariable)
        return false
    end
    if evaluates_to_nothing(val)
        return true
    end

    ptr = val
    while is_cast(ptr)
        ptr = ptr.operands[1]
    end
    return evaluates_to_nothing_addr(ptr)
end

function replace_nothing_loads!(mod::LLVM.Module)
    ejl_nothing = unsafe_nothing_to_llvm(mod)
    for f in mod.functions
        if isempty(f.blocks)
            continue
        end

        to_replace = LLVM.Instruction[]
        for bb in f.blocks, inst in bb.instructions
            if is_nothing_val(inst)
                push!(to_replace, inst)
            end

            for (idx, op) in enumerate(inst.operands)
                if !isa(op, LLVM.Instruction) && is_nothing_val(op)
                    replacement = ejl_nothing
                    if ejl_nothing.value_type != op.value_type
                        if isa(op.value_type, LLVM.PointerType) && ejl_nothing.value_type.addrspace != op.value_type.addrspace
                            replacement = LLVM.const_addrspacecast(ejl_nothing, op.value_type)
                        else
                            replacement = LLVM.const_bitcast(ejl_nothing, op.value_type)
                        end
                    end
                    inst.operands[idx] = replacement
                end
            end
        end

        for inst in to_replace
            replacement = ejl_nothing
            if ejl_nothing.value_type != inst.value_type
                if isa(inst.value_type, LLVM.PointerType) && ejl_nothing.value_type.addrspace != inst.value_type.addrspace
                    replacement = LLVM.const_addrspacecast(ejl_nothing, inst.value_type)
                else
                    replacement = LLVM.const_bitcast(ejl_nothing, inst.value_type)
                end
            end

            LLVM.replace_uses!(inst, replacement)
        end

        for inst in to_replace
            if isempty(inst.uses)
                erase!(inst)
            end
        end
    end
    return
end
