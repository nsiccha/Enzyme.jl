# Julia 1.12 and later allocate a `Memory` whose length is not a constant, or that does not
# fit a pool cell, with `jl_alloc_genericmemory_unchecked`. It returns the object with its
# data pointer set and leaves the length to the calling code, which stores it right away
# and, where elements hold references, then zeroes the data: no safepoint in between.
#
# Forward mode allocates the shadow of an allocation right after it, and each further
# shadow of a batch after the one before. That allocation is a safepoint, at which the
# earlier object still has the length its cell held before. A collection that starts there
# scans that many elements where they hold references, and follows whatever is in them.
# For other elements it counts that many bytes as scanned.
#
# So wherever a call that can collect comes before the store of an allocation's length, the
# length is stored as zero right after the allocation, which is how an empty `Memory`
# reads, until the calling code stores the real one. The store is volatile: dead store
# elimination would remove a plain one that a later store overwrites, since it does not
# know that a collection in between reads the field. Reverse mode allocates the shadow
# first, and the shadow's allocation rule (`array_shadow_handler`) stores its length at
# once, so nothing changes there.

const UNCHECKED_MEMORY_ALLOCATORS =
    ("jl_alloc_genericmemory_unchecked", "ijl_alloc_genericmemory_unchecked")

# Whether the length of the `Memory` that `alloc` allocates is stored before any later call
# that can collect. A `Memory` holds its length at its own address.
function memory_length_stored_first(alloc::LLVM.Instruction)::Bool
    ref = LLVM.API.LLVMGetNextInstruction(alloc)
    while ref != C_NULL
        inst = LLVM.Instruction(ref)
        if inst isa LLVM.StoreInst
            base, offset = constant_field_pointer(inst.operands[2])
            base == alloc && offset == 0 && return true
        elseif inst isa LLVM.CallBase
            callee = inst.called_operand
            callee isa LLVM.Function || return false
            fname = callee.name
            startswith(fname, "llvm.") || fname == "julia.pointer_from_objref" || return false
        end
        ref = LLVM.API.LLVMGetNextInstruction(inst)
    end
    return false
end

# Store `len` into the length field of the `Memory` `mem`, with `B`.
function store_memory_length!(
        B::LLVM.IRBuilder, @nospecialize(mem::LLVM.Value), @nospecialize(len::LLVM.Value)
    )::LLVM.StoreInst
    ST = get_memory_struct()
    lenptr = inbounds_gep!(
        B, ST, struct_ptr!(B, mem, ST),
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(0))],
    )
    return store!(B, len, lenptr)
end

function store_empty_memory_lengths!(mod::LLVM.Module)::Bool
    changed = false
    for fname in UNCHECKED_MEMORY_ALLOCATORS
        haskey(mod.functions, fname) || continue
        allocator = mod.functions[fname]
        for use in collect(allocator.uses)
            alloc = use.user
            alloc isa LLVM.CallInst && alloc.called_operand == allocator || continue
            memory_length_stored_first(alloc) && continue
            B = LLVM.IRBuilder()
            position!(B, LLVM.after(alloc))
            st = store_memory_length!(B, alloc, LLVM.ConstantInt(LLVM.IntType(8 * sizeof(Csize_t)), 0))
            st.volatile = true
            dispose(B)
            changed = true
        end
    end
    return changed
end

# The bytes per element that the `nbytes` argument of `jl_alloc_genericmemory_unchecked`
# counts for a `Memory` with elements of type `T`: the aligned element size, or a pointer
# for boxed elements, and one selector byte more for an isbits union.
function unchecked_memory_stride(@nospecialize(T))::Int
    isunboxed, elsz, al = Base.uniontype_layout(T)
    elsz = isunboxed ? LLT_ALIGN(elsz, al) : sizeof(Ptr{Cvoid})
    return elsz + (isunboxed && T isa Union)
end

# Optimization before differentiation can remove the store of the length that follows
# `alloc`, a call of `jl_alloc_genericmemory_unchecked(ptls, nbytes, type)` making a
# `Memory` with elements of type `T`, where the function reads that length nowhere: the
# allocation does not escape. Code that differentiation adds and that reads the length,
# such as a zero-filled shadow made from the `Memory` at run time (`make_zero`), would
# then read whatever its cell held before. Store the length again right after `alloc`,
# recovered from `nbytes` (`unchecked_memory_stride`). The store is volatile, as the
# shadow allocation's is (`array_shadow_handler`): it also stands for the zero length
# `store_empty_memory_lengths!` would otherwise store, which a collection reads. A
# `Memory` of zero-size elements has no such `nbytes`, and is left as it is.
function restore_memory_length!(@nospecialize(alloc::LLVM.Value), @nospecialize(T))::Bool
    called_function_name(alloc) in UNCHECKED_MEMORY_ALLOCATORS || return false
    memory_length_stored_first(alloc) && return false
    stride = unchecked_memory_stride(T)
    stride > 0 || return false
    nbytes = (LLVM.arguments(alloc::LLVM.CallInst))[2]
    B = LLVM.IRBuilder()
    position!(B, LLVM.after(alloc))
    len = udiv!(B, nbytes, LLVM.ConstantInt(nbytes.value_type, stride))
    st = store_memory_length!(B, alloc, len)
    st.volatile = true
    dispose(B)
    return true
end
