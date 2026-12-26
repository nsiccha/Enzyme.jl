# The memory of a work-item in a SPIR-V kernel: what the reverse pass saves there, and the derivatives
# that it adds up there.
#
# Enzyme keeps the values that a reverse pass needs in memory from `malloc`. OpenCL gives a kernel no
# allocator, so such a kernel did not compile. `save_on_stack!` gives each differentiated call
# `opencl_tape_bytes` bytes on the stack of its work-item, and takes the memory from there. How much
# a call needs is often known only when it runs, so the kernel checks that the values fit, and
# otherwise stops with an error of Enzyme.

"""
    opencl_tape_bytes

The size of the memory in which one differentiated call in an OpenCL kernel saves values, in bytes.
The preference `opencl_tape_bytes` of Enzyme sets it. Every work-item has this memory on its stack,
so the larger it is, the fewer work-items a backend allows per group.
"""
const opencl_tape_bytes = 16 * cld(Int(@load_preference("opencl_tape_bytes", 16384)), 16)

# Before each block of memory, the position where the block ends. As long as a block's alignment.
const OPENCL_TAPE_HEADER = 16

const OPENCL_TAPE_FULL = "Enzyme: the values that the reverse pass saves do not fit into $opencl_tape_bytes bytes. " *
    "An OpenCL kernel cannot allocate memory. The preference `opencl_tape_bytes` of Enzyme sets this size."

const OPENCL_TAPE_OUTLIVES = "Enzyme: a split reverse pass has to keep values between its two functions. " *
    "An OpenCL kernel cannot allocate memory for them. Differentiate with one call of `autodiff_deferred`."

const OPENCL_ALLOCATION_FUNCTIONS = ("malloc", "realloc", "free")

"""
    save_on_stack!(mod::LLVM.Module, entry::LLVM.Function)

Replace `malloc`, `realloc` and `free` in the derivative `entry` of an OpenCL kernel by memory on the
stack of the work-item. The functions of `mod` that allocate or free are inlined into `entry`: what
they save has to outlive their own frame.
"""
function save_on_stack!(mod::LLVM.Module, entry::LLVM.Function)
    any(Base.Fix1(haskey, mod.functions), OPENCL_ALLOCATION_FUNCTIONS) || return nothing
    inline_allocating_functions!(mod, entry)
    calls = LLVM.CallInst[]
    for name in OPENCL_ALLOCATION_FUNCTIONS
        haskey(mod.functions, name) || continue
        for call in called_directly(mod.functions[name])
            call.parent.parent == entry && push!(calls, call)
        end
    end
    isempty(calls) && return nothing

    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    T_ptr = LLVM.PointerType(T_int8)
    LLVM.@dispose B = IRBuilder() begin
        position!(B, LLVM.before(first(entry.entry.instructions)))
        tape = alloca!(B, LLVM.ArrayType(T_int64, opencl_tape_bytes ÷ 8), "enzyme_tape"; align = OPENCL_TAPE_HEADER)
        tape = bitcast!(B, tape, T_ptr)
        used = alloca!(B, T_int64, "enzyme_tape_used")
        store!(B, LLVM.ConstantInt(T_int64, 0), used)
        for call in calls
            name = (call.called_operand::LLVM.Function).name
            f = opencl_tape_function!(mod, name, used.value_type)
            args = LLVM.Value[tape, used]
            position!(B, LLVM.before(call))
            B.debug_location = call.debug_location
            for (arg, T) in zip(call.arguments, collect(f.function_type.parameters)[3:end])
                push!(args, arg.value_type isa LLVM.IntegerType ? zext!(B, arg, T) : pointercast!(B, arg, T))
            end
            memory = call!(B, f.function_type, f, args)
            name == "free" || replace_uses!(call, pointercast!(B, memory, call.value_type))
            erase!(call)
        end
    end
    run_alwaysinliner!(mod)
    return nothing
end

"""
    refuse_allocations!(mod::LLVM.Module)

Report an error of Enzyme where `mod`, code of an OpenCL kernel, still allocates memory.
"""
function refuse_allocations!(mod::LLVM.Module)
    for name in OPENCL_ALLOCATION_FUNCTIONS
        haskey(mod.functions, name) || continue
        f = mod.functions[name]
        for call in called_directly(f)
            if name != "free"
                LLVM.@dispose B = IRBuilder() begin
                    position!(B, LLVM.before(call))
                    B.debug_location = call.debug_location
                    emit_error(B, call, OPENCL_TAPE_OUTLIVES)
                end
                replace_uses!(call, LLVM.UndefValue(call.value_type))
            end
            erase!(call)
        end
        isempty(f.uses) && erase!(f)
    end
    return nothing
end

# Inline each function of `mod` that allocates or frees memory, itself or in a call, into `entry`.
function inline_allocating_functions!(mod::LLVM.Module, entry::LLVM.Function)
    allocating = Set{LLVM.Function}()
    pending = LLVM.Function[mod.functions[name] for name in OPENCL_ALLOCATION_FUNCTIONS if haskey(mod.functions, name)]
    while !isempty(pending)
        for call in called_directly(pop!(pending))
            caller = call.parent.parent
            (caller == entry || caller in allocating) && continue
            push!(allocating, caller)
            push!(pending, caller)
        end
    end
    isempty(allocating) && return nothing
    for f in allocating
        delete!(f.function_attributes, :noinline)
        delete!(f.function_attributes, :optnone)
        push!(f.function_attributes, EnumAttribute(:alwaysinline))
    end
    run_alwaysinliner!(mod)
    return nothing
end

# The function that does what `name` does, with the memory `tape`, of which `used` holds the number
# of bytes in use: `malloc(tape, used, size)`, `realloc(tape, used, block, size)`, `free(tape, used, block)`.
function opencl_tape_function!(mod::LLVM.Module, name::String, T_used::LLVM.LLVMType)
    tape_name = "enzyme_tape_" * name
    haskey(mod.functions, tape_name) && return mod.functions[tape_name]
    T_int64 = LLVM.Int64Type()
    T_ptr = LLVM.PointerType(LLVM.Int8Type())
    parameters = LLVM.LLVMType[T_ptr, T_used]
    name == "malloc" || push!(parameters, T_ptr)
    name == "free" || push!(parameters, T_int64)
    ft = LLVM.FunctionType(name == "free" ? LLVM.VoidType() : T_ptr, parameters)
    f = LLVM.Function(mod, tape_name, ft)
    f.linkage = LLVM.Linkage.Internal
    push!(f.function_attributes, EnumAttribute(:alwaysinline))
    LLVM.@dispose B = IRBuilder() begin
        position!(B, LLVM.at_end(BasicBlock(f, "entry")))
        if name == "malloc"
            emit_opencl_tape_malloc!(B, f)
        elseif name == "realloc"
            emit_opencl_tape_realloc!(B, f, opencl_tape_function!(mod, "malloc", T_used))
        else
            emit_opencl_tape_free!(B, f)
        end
    end
    return f
end

# Take the next bytes, if they are left.
function emit_opencl_tape_malloc!(B::LLVM.IRBuilder, f::LLVM.Function)
    tape, used, size = f.parameters
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    bytes = LLVM.ConstantInt(T_int64, opencl_tape_bytes)
    header = LLVM.ConstantInt(T_int64, OPENCL_TAPE_HEADER)
    fits = BasicBlock(f, "fits")
    full = BasicBlock(f, "full")

    start = load!(B, T_int64, used)
    rounded = and!(B, add!(B, size, LLVM.ConstantInt(T_int64, OPENCL_TAPE_HEADER - 1)), LLVM.ConstantInt(T_int64, -OPENCL_TAPE_HEADER))
    block = add!(B, start, header)
    stop = add!(B, block, rounded)
    # The first comparison keeps the sum in the second one from wrapping around.
    small = icmp!(B, LLVM.IntPredicate.ULE, size, bytes)
    br!(B, and!(B, small, icmp!(B, LLVM.IntPredicate.ULE, stop, bytes)), fits, full)

    position!(B, LLVM.at_end(full))
    emit_error(B, nothing, OPENCL_TAPE_FULL)
    unreachable!(B)

    position!(B, LLVM.at_end(fits))
    store!(B, stop, opencl_tape_header!(B, inbounds_gep!(B, T_int8, tape, [block])))
    store!(B, stop, used)
    ret!(B, inbounds_gep!(B, T_int8, tape, [block]))
    return nothing
end

# Give back the block, if it is the last one. Enzyme frees in the reverse order, so it mostly is.
function emit_opencl_tape_free!(B::LLVM.IRBuilder, f::LLVM.Function)
    tape, used, block = f.parameters
    T_int64 = LLVM.Int64Type()
    release = BasicBlock(f, "release")
    done = BasicBlock(f, "done")
    br!(B, icmp!(B, LLVM.IntPredicate.EQ, block, LLVM.null(block.value_type)), done, release)

    position!(B, LLVM.at_end(release))
    stop = load!(B, T_int64, opencl_tape_header!(B, block))
    in_use = load!(B, T_int64, used)
    start = sub!(B, opencl_tape_position!(B, tape, block), LLVM.ConstantInt(T_int64, OPENCL_TAPE_HEADER))
    store!(B, select!(B, icmp!(B, LLVM.IntPredicate.EQ, stop, in_use), start, in_use), used)
    br!(B, done)

    position!(B, LLVM.at_end(done))
    ret!(B)
    return nothing
end

# Take a new block and copy the old one, which stays in use.
function emit_opencl_tape_realloc!(B::LLVM.IRBuilder, f::LLVM.Function, malloc::LLVM.Function)
    tape, used, block, size = f.parameters
    T_int64 = LLVM.Int64Type()
    copy = BasicBlock(f, "copy")
    done = BasicBlock(f, "done")
    new = call!(B, malloc.function_type, malloc, [tape, used, size])
    br!(B, icmp!(B, LLVM.IntPredicate.EQ, block, LLVM.null(block.value_type)), done, copy)

    position!(B, LLVM.at_end(copy))
    old_size = sub!(B, load!(B, T_int64, opencl_tape_header!(B, block)), opencl_tape_position!(B, tape, block))
    smaller = select!(B, icmp!(B, LLVM.IntPredicate.ULT, old_size, size), old_size, size)
    memcpy!(B, new, OPENCL_TAPE_HEADER, block, OPENCL_TAPE_HEADER, smaller)
    br!(B, done)

    position!(B, LLVM.at_end(done))
    ret!(B, new)
    return nothing
end

# The address of the header of `block`.
function opencl_tape_header!(B::LLVM.IRBuilder, block::LLVM.Value)
    T_int64 = LLVM.Int64Type()
    address = inbounds_gep!(B, LLVM.Int8Type(), block, [LLVM.ConstantInt(T_int64, -OPENCL_TAPE_HEADER)])
    return bitcast!(B, address, LLVM.PointerType(T_int64))
end

# How many bytes of `tape` come before `block`.
function opencl_tape_position!(B::LLVM.IRBuilder, tape::LLVM.Value, block::LLVM.Value)
    T_int64 = LLVM.Int64Type()
    return sub!(B, ptrtoint!(B, block, T_int64), ptrtoint!(B, tape, T_int64))
end

"""
    add_plainly_to_private_memory!(mod::LLVM.Module)

Replace Enzyme's atomic additions into the memory of a work-item by plain ones. Enzyme adds
derivatives into every shadow of a kernel atomically, but SPIR-V has no atomic operations on private
memory, and no other work-item can add into it.

In SPIR-V, address space 0 is private memory. The memory behind a Julia reference is a stack slot of
the derivative, for a record that is passed by reference. The arrays of a kernel are in global memory,
and additions into them stay atomic.
"""
function add_plainly_to_private_memory!(mod::LLVM.Module)
    additions = LLVM.AtomicRMWInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.AtomicRMWInst && inst.binop in (LLVM.AtomicRMWBinOp.FAdd, LLVM.AtomicRMWBinOp.FSub) || continue
        inst.pointer_operand.value_type.addrspace in (0, Tracked, Derived) && push!(additions, inst)
    end
    foreach(LLVM.lower_atomic!, additions)
    return nothing
end
