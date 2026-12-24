# One function per layout that fills the Reverse caches of Julia references with `nothing`.
#
# A collection that runs before the forward sweep has written every slot of such a cache must find
# a reference in each. `zero_allocation` used to emit a loop over the elements for each cache, which
# LLVM unrolled eight times and gave a second loop for the rest, so a derivative with many caches
# spent a good part of its size, and of the time LLVM took for it, on copies of the same few stores.

# The attribute of the shared functions: the slots they fill (`zero_fill_layout`).
const ZERO_FILL_LAYOUT = "enzymejl_zero_fill"

# Whether `zero_allocation` calls a shared function to fill `size` bytes of elements of the LLVM
# type `T`. Not for a size known at compile time: Julia's `AllocOpt` can move such a cache to the
# stack, or remove it, only where it sees every access. It never does for one of unknown size.
function shares_zero_fill(@nospecialize(T::LLVM.LLVMType), @nospecialize(size::LLVM.Value))::Bool
    size isa LLVM.Constant && return false
    references = CountTrackedPointers(T)
    return references.count > 0 && !references.derived
end

# The slots to fill in elements of the LLVM type `T` that are `stride` bytes apart: that distance,
# and the offset of each reference in an element, all in bytes (`"24:0,16"`).
function zero_fill_layout(dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType), stride::Int)::String
    offsets = tracked_pointer_offsets!(Int[], dl, T)
    # Nothing but references: each slot is an element, however `T` groups them.
    if length(offsets) * sizeof(Ptr{Cvoid}) == stride
        return string(sizeof(Ptr{Cvoid}), ":0")
    end
    return string(stride, ":", join(offsets, ","))
end

"""
    zero_fill_function!(mod, layout, T_cache, T_size)::LLVM.Function

The function of `mod` that takes a cache (a pointer of type `T_cache`), a byte it ignores and the
size of the cache in bytes, and writes `nothing` to the slots that `layout` names (see
`zero_fill_layout`).

The parameters are those of `memset`, which libEnzyme requires of the call that fills a cache.
Where a cache grows (in a loop whose trip count is known only when it ends), libEnzyme takes that
call for the new part: it replaces the first operand with the start of that part and the third
with its size (`getOrInsertExponentialAllocator`). On a call with two arguments the third operand
is the function.

While `mod` is differentiated, a function found here is one that this made for it: `optimize!` has
inlined those of the derivatives that `mod` imports (`inline_zero_fills!`).
"""
function zero_fill_function!(
        mod::LLVM.Module, layout::String, @nospecialize(T_cache::LLVM.LLVMType),
        @nospecialize(T_size::LLVM.LLVMType),
    )::LLVM.Function
    FT = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_cache, LLVM.Int8Type(), T_size])
    # A decayed reference (`create_recursive_stores`) is of another type.
    name = string("enzyme_zero_fill.", T_cache.addrspace, ".", replace(layout, ':' => '.', ',' => '_'))
    if haskey(mod.functions, name)
        f = mod.functions[name]
        f.function_type == FT && return f
    end

    f = LLVM.Function(mod, name, FT)
    f.linkage = LLVM.Linkage.Internal
    attributes = f.function_attributes
    push!(attributes, StringAttribute(ZERO_FILL_LAYOUT, layout))
    # What `only_writes_tape` and libEnzyme know a fill by.
    push!(attributes, StringAttribute("enzyme_math", "enzyme_zerotype"))
    push!(attributes, StringAttribute("enzyme_inactive"))
    push!(attributes, StringAttribute("enzyme_no_escaping_allocation"))
    push!(attributes, EnumAttribute(:noinline))
    push!(attributes, EnumAttribute(:nofree))
    # GC lowering takes a call that only accesses its arguments for no safepoint, which is right.
    #
    # Never `willreturn`. libEnzyme finds the function `nounwind`, and LLVM deletes a call with
    # both and these effects when nothing it can see reads the cache afterwards: it does not see
    # the collector. The stores of a fill in place are atomic for the same reason.
    f.memory_effects = LLVM.MemoryEffects(argmem = :write)
    push!(f.parameter_attributes[1], EnumAttribute(:writeonly))
    push!(f.parameter_attributes[1], nocapture_attr())

    stride, offsets = split(layout, ':')
    @dispose builder = IRBuilder() begin
        entry = BasicBlock(f, "entry")
        loop = BasicBlock(f, "loop")
        exit = BasicBlock(f, "exit")
        cache, _, size = collect(f.parameters)
        T_int8 = LLVM.Int8Type()

        position!(builder, LLVM.at_end(entry))
        base = bitcast!(builder, cache, LLVM.PointerType(T_int8, T_cache.addrspace))
        if T_cache.addrspace == Tracked
            base = addrspacecast!(builder, base, LLVM.PointerType(T_int8, Derived))
        end
        # The loop counts elements. LLVM unrolls a loop only where it can compute the trip count,
        # and it cannot from a byte offset that is compared for equality with the size: for all
        # it knows the offset steps past it. The copy in place counted elements too, and LLVM
        # unrolls it eight times, which is 1.4 instead of 4 instructions for each element.
        stride_size = LLVM.ConstantInt(T_size, parse(Int, stride))
        count = exactudiv!(builder, size, stride_size, "zero_alloc_count")
        br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, count, LLVM.ConstantInt(T_size, 0)), exit, loop)

        position!(builder, LLVM.at_end(loop))
        index = LLVM.phi!(builder, T_size, "zero_alloc_idx")
        element = nuwmul!(builder, index, stride_size)
        value = unsafe_nothing_to_llvm(mod)
        for offset in eachsplit(offsets, ',')
            at = add!(builder, element, LLVM.ConstantInt(T_size, parse(Int, offset)))
            slot = inbounds_gep!(builder, T_int8, base, LLVM.Value[at])
            slot = bitcast!(builder, slot, LLVM.PointerType(value.value_type, slot.value_type.addrspace))
            st = store!(builder, value, slot)
            st.alignment = sizeof(Ptr{Cvoid})
            st.ordering = LLVM.AtomicOrdering.Release
            st.syncscope = LLVM.SyncScope("singlethread")
            st.metadata["enzymejl_atomicgc"] = LLVM.MDNode(LLVM.Metadata[])
        end
        next = nuwadd!(builder, index, LLVM.ConstantInt(T_size, 1))
        append!(index.incoming, [(LLVM.ConstantInt(T_size, 0), entry), (next, loop)])
        br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, next, count), exit, loop)

        position!(builder, LLVM.at_end(exit))
        ret!(builder)
    end
    return f
end

"""
    inline_zero_fills!(mod::LLVM.Module)

Mark the functions `zero_fill_function!` made `alwaysinline`, in a module that holds a finished
derivative: one that is differentiated again, where libEnzyme differentiates the stores
themselves, or one that Julia or GPUCompiler compiles further.
"""
function inline_zero_fills!(mod::LLVM.Module)
    for f in mod.functions
        attributes = f.function_attributes
        haskey(attributes, ZERO_FILL_LAYOUT) || continue
        delete!(attributes, :noinline)
        push!(attributes, EnumAttribute(:alwaysinline))
    end
    return nothing
end
