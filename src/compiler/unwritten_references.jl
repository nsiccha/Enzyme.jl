# Keeping the stores that make a new object safe to scan.
#
# Julia writes every reference field of an object right after it allocates it, before the garbage
# collector can run: with the field's value, or with null. LLVM doesn't know that the collector
# reads these fields. It deletes such a store if no code reads the field before the end of the
# function or the next store to it, and the collector then follows whatever the memory held before.
# Two of Enzyme's steps give LLVM the chance, by letting it look into the functions that take the
# object: the Attributor (`RunAttributor`), which drops the store before differentiation, and dead
# store elimination, which drops the one to a derivative object that a derivative only writes to.
#
# So before the first dead store elimination of a derivative, `protect_references!` sets each
# reference without a store to null, which the collector skips, and makes the first store of each
# reference one that LLVM keeps (`atomic release`). Julia itself does the latter since 1.12. It
# costs nothing on x86, and on other processors no more than Julia's own stores there.

# Append the offsets in bytes of the references in an object of type `T`, those of its inline
# fields among them, to `offsets`.
function reference_offsets!(offsets::Vector{Int}, @nospecialize(T::DataType), base::Int = 0)::Vector{Int}
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        at = base + Int(fieldoffset(T, i))
        if !Base.allocatedinline(F)
            push!(offsets, at)
        elseif F isa DataType
            # An inline `Union` holds no reference.
            reference_offsets!(offsets, F, at)
        end
    end
    return offsets
end

# The type of the new object `object`, or `nothing` if it isn't known. A module that isn't linked
# yet refers to the type by a name in `values`.
function new_object_type(object::LLVM.CallInst, values::Union{Nothing, JuliaValueTable})
    tag, at = get_base_and_offset(object.operands[3]; inttoptr = true)
    at == 0 || return nothing
    if tag isa LLVM.ConstantInt
        address = convert(UInt, tag)
        found = small_typeof(address)
        found === nothing || return something(found)
        return Base.unsafe_pointer_to_objref(Ptr{Cvoid}(address))
    elseif tag isa LLVM.GlobalVariable
        found = julia_global(tag.name)
        found === nothing || return something(found)
        key = strip_ejl(tag.name)
        key === nothing || values === nothing || return get(values.inserted, key, nothing)
    elseif tag isa LLVM.LoadInst && values !== nothing
        slot, _ = get_base_and_offset(tag.operands[1])
        slot isa LLVM.GlobalVariable && haskey(values.slots, slot.name) && return first(values.slots[slot.name])
    end
    return nothing
end

# The offsets of the references in a new object of type `T`. None where the type isn't known. That
# is a cache of Reverse, a tuple whose length is only known at run time, whose references
# `zero_fill_function!` sets with stores that LLVM keeps; or the box of a value of a `Union`, whose
# types hold no references.
function references_of_new_object(@nospecialize(T))::Vector{Int}
    T isa DataType && isconcretetype(T) || return Int[]
    @static if VERSION >= v"1.11-"
        # Its elements are cleared with a `memset` through a raw address, which LLVM keeps.
        T <: GenericMemory && return Int[]
    end
    return reference_offsets!(Int[], T)
end

# Remove the offsets in `size` bytes from `at` on. Returns whether there were any.
function remove_written!(offsets::Vector{Int}, at::Int, size::Int)::Bool
    before = length(offsets)
    i = 1
    while i <= length(offsets)
        if at <= offsets[i] && offsets[i] + sizeof(Ptr{Cvoid}) <= at + size
            deleteat!(offsets, i)
        else
            i += 1
        end
    end
    return length(offsets) < before
end

# Make `store` one that LLVM doesn't delete.
function keep_store!(store::LLVM.StoreInst)::Nothing
    LLVM.isatomic(store) && !(store.ordering in (LLVM.AtomicOrdering.Unordered, LLVM.AtomicOrdering.Monotonic)) && return
    # Only values of the size of a register can be stored atomically.
    T = store.operands[1].value_type
    T isa LLVM.PointerType || T isa LLVM.IntegerType || return
    store.ordering = LLVM.AtomicOrdering.Release
    store.syncscope = LLVM.SyncScope("singlethread")
    # LLVM would turn a store that it takes for unaligned into a call.
    store.alignment = max(store.alignment, sizeof(Ptr{Cvoid}))
    return
end

# Whether the garbage collector can't run during `call`.
function never_collects(call::LLVM.CallBase)::Bool
    name = called_function_name(call)
    return startswith(name, "llvm.") || name == "julia.pointer_from_objref" || name == "julia.write_barrier"
end

# Keep the stores that write `offsets` in `object` before a collection can run, and remove the
# offsets they write from `offsets`.
function keep_first_stores!(offsets::Vector{Int}, object::LLVM.CallInst, dl::LLVM.DataLayout)::Nothing
    ref = LLVM.API.LLVMGetNextInstruction(object)
    while !isempty(offsets) && ref != C_NULL
        inst = LLVM.Instruction(ref)
        if inst isa LLVM.StoreInst
            base, at = get_base_and_offset(inst.operands[2])
            T = inst.operands[1].value_type
            # A store of more than one word stays removable, so it doesn't count.
            if base == object && Int(LLVM.storage_size(dl, T)) == sizeof(Ptr{Cvoid}) && !(T isa LLVM.StructType || T isa LLVM.ArrayType || T isa LLVM.VectorType)
                remove_written!(offsets, at, sizeof(Ptr{Cvoid})) && keep_store!(inst)
            end
        elseif inst isa LLVM.CallBase && !never_collects(inst)
            return
        end
        ref = LLVM.API.LLVMGetNextInstruction(ref)
    end
    return
end

"""
    protect_references!(mod::LLVM.Module, values::Union{Nothing, JuliaValueTable})::Bool

Make sure that each reference in an object allocated in `mod` holds a reference or null when the
garbage collector scans the object, whatever LLVM deletes later. `values` holds the Julia values
that `mod` refers to by name, if it isn't linked yet. Returns whether `mod` changed.
"""
function protect_references!(mod::LLVM.Module, values::Union{Nothing, JuliaValueTable})::Bool
    haskey(mod.functions, "julia.gc_alloc_obj") && !is_device_triple(mod.triple) || return false
    allocate = mod.functions["julia.gc_alloc_obj"]
    objects = LLVM.CallInst[]
    for use in allocate.uses
        object = use.user
        object isa LLVM.CallInst && object.called_operand == allocate && push!(objects, object)
    end
    dl = mod.datalayout
    T_word = LLVM.IntType(8 * sizeof(Ptr{Cvoid}))
    T_reference = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
    changed = false
    for object in objects
        offsets = references_of_new_object(new_object_type(object, values))
        isempty(offsets) && continue
        changed = true
        keep_first_stores!(offsets, object, dl)
        isempty(offsets) && continue
        @dispose B = LLVM.IRBuilder() begin
            position!(B, LLVM.after(object))
            fields = bitcast!(B, object, LLVM.PointerType(T_reference, Tracked))
            for at in offsets
                field = inbounds_gep!(B, T_reference, fields, LLVM.Value[LLVM.ConstantInt(T_word, at ÷ sizeof(Ptr{Cvoid}))])
                keep_store!(store!(B, LLVM.null(T_reference), field))
            end
        end
    end
    return changed
end
