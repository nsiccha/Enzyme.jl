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

# The bytes of data of the `Memory` that `alloc` allocates in place, behind its own two
# fields, which Julia does where the length is a small constant. Julia does not round them
# up: they count the elements exactly (`unchecked_memory_stride`). `nothing` for any other
# value. Only for a value known to be a `Memory`.
function inline_memory_bytes(@nospecialize(alloc::LLVM.Value))::Union{Nothing, Int}
    called_function_name(alloc) == "julia.gc_alloc_obj" || return nothing
    size = (LLVM.arguments(alloc::LLVM.CallInst))[2]
    isa(size, LLVM.ConstantInt) || return nothing
    nbytes = convert(Int, size) - 2 * sizeof(Int)
    return nbytes >= 0 ? nbytes : nothing
end

# The `Memory` allocated in place whose data starts at the address `ptr`, or `nothing`.
function inline_memory_of_data(@nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.Value}
    base, offset = get_base_and_offset(ptr)
    (offset == 2 * sizeof(Int) && called_function_name(base) == "julia.pointer_from_objref") ||
        return nothing
    mem, offset = get_base_and_offset((LLVM.arguments(base::LLVM.CallInst))[1])
    return offset == 0 && inline_memory_bytes(mem) !== nothing ? mem : nothing
end

# As `restore_memory_length!`, for a `Memory` with elements of type `T` that `alloc`
# allocates in place. Its address leads to its data, so the store of its data pointer can
# be removed too.
function restore_inline_memory!(@nospecialize(alloc::LLVM.Value), @nospecialize(T))::Bool
    nbytes = inline_memory_bytes(alloc)
    nbytes === nothing && return false
    stride = unchecked_memory_stride(T)
    stride > 0 || return false
    B = LLVM.IRBuilder()
    position!(B, LLVM.after(alloc))
    T_int8 = LLVM.Int8Type()
    len = LLVM.ConstantInt(LLVM.IntType(8 * sizeof(Csize_t)), nbytes ÷ stride)
    st = store_memory_length!(B, alloc, len)
    st.volatile = true
    object = addrspacecast!(B, alloc, LLVM.PointerType(T_int8, Derived))
    address = bitcast!(B, emit_pointerfromobjref!(B, object), LLVM.PointerType(T_int8))
    data = inbounds_gep!(B, T_int8, address, LLVM.Value[LLVM.ConstantInt(Int64(2 * sizeof(Int)))])
    field = inbounds_gep!(B, T_int8, object, LLVM.Value[LLVM.ConstantInt(Int64(sizeof(Int)))])
    st = store!(B, data, bitcast!(B, field, LLVM.PointerType(data.value_type, Derived)))
    st.volatile = true
    dispose(B)
    return true
end

@static if VERSION >= v"1.11-"
    # The fresh `Array` `x`, whose header was stored only in part, with a complete header.
    # `stored` names the data pointer and then each dimension (`array_wrapper_stores`). The
    # header's `Memory` is always stored, and has its length. The differentiated function
    # reads no part that was not stored. So without the data pointer, the array starts where
    # its memory does. The missing dimensions only have to agree with the stored ones and to
    # leave room for every element the function can reach: the first takes all that the
    # memory holds beside the stored dimensions, the rest are 1. A single missing dimension
    # is thus the true one, unless the memory has room for more elements than the array.
    function complete_array(
            x::Array{T, N}, stored::Tuple{Bool, Vararg{Bool, N}}
        )::Array{T, N} where {T, N}
        ref = getfield(x, :ref)
        mem = getfield(ref, :mem)
        first(stored) || (ref = memoryref(mem))
        room = length(mem) - Core.memoryrefoffset(ref) + 1
        dims = size(x)
        kept = Base.tail(stored)
        return Base.wrap(Array, ref, fill_dims(missing_dim(room, dims, kept), dims, kept))
    end

    # How many times the stored dimensions fit into `room` elements.
    missing_dim(room::Int, ::Tuple{}, ::Tuple{})::Int = room
    function missing_dim(room::Int, dims::Tuple, stored::Tuple)::Int
        if first(stored)
            first(dims) == 0 && return 0
            room = room ÷ first(dims)
        end
        return missing_dim(room, Base.tail(dims), Base.tail(stored))
    end

    # `dims` with `dim` for the first dimension that is not stored, and 1 for the rest.
    fill_dims(::Int, ::Tuple{}, ::Tuple{}) = ()
    function fill_dims(dim::Int, dims::Tuple, stored::Tuple)
        first(stored) && return (first(dims), fill_dims(dim, Base.tail(dims), Base.tail(stored))...)
        return (dim, fill_dims(1, Base.tail(dims), Base.tail(stored))...)
    end
end
