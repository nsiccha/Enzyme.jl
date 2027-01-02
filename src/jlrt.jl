# For julia runtime function emission

"""
    is_device_triple(triple::String)

Whether `triple` names a GPU/accelerator target. Such modules have no Julia
runtime, so exceptions have to go through GPUCompiler (see `emit_exception_site!`)
or its `gpu_report_exception` family instead of `jl_throw`.
"""
function is_device_triple(triple::String)
    # NOTE: Metal (air64-apple-macosx) is deliberately not listed here yet; it has
    #       never taken this path and enabling it is untested.
    return occursin("ptx", triple) ||      # nvptx64-nvidia-cuda
        occursin("amdgcn", triple) ||      # amdgcn-amd-amdhsa
        occursin("spir", triple)           # spirv64-unknown-unknown / spir64-unknown-unknown
end

"""
    coerce_ptr!(B, val, ty)

Bring pointer `val` into the representation `ty`. Targets whose datalayout sets a
non-zero global address space (`-G1`: SPIR-V, AMDGPU) put string constants in
`addrspace(1)`, while the GPUCompiler runtime declarations take an `addrspace(0)`
pointer, so an explicit `addrspacecast` is needed -- this is what GPUCompiler
itself emits. On targets where both are `addrspace(0)` this is a no-op.
"""
function coerce_ptr!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(ty::LLVM.LLVMType))
    vty = val.value_type
    vty == ty && return val
    if vty isa LLVM.PointerType && ty isa LLVM.PointerType
        return addrspacecast!(B, val, ty)
    end
    return ptrtoint!(B, val, ty)
end

function emit_allocobj!(
        B::LLVM.IRBuilder,
        @nospecialize(tag::LLVM.Value),
        @nospecialize(Size::LLVM.Value),
        needs_workaround::Bool,
        name::String = "",
    )
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_pjlvalue = LLVM.PointerType(T_jlvalue)
    T_ppjlvalue = LLVM.PointerType(T_pjlvalue)
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    T_int8 = LLVM.Int8Type()
    T_pint8 = LLVM.PointerType(T_int8)

    pgcstack = reinsert_gcmarker!(fn, B)
    bc = bitcast!(B, pgcstack, T_ppjlvalue, pgcstack.name * "_bc")

    ct = inbounds_gep!(
        B,
        T_pjlvalue,
        bc,
        [LLVM.ConstantInt(current_task_offset())],
    )


    @static if VERSION < v"1.11.0-"
        ptls_field = inbounds_gep!(B, T_pjlvalue, ct, [LLVM.ConstantInt(current_ptls_offset())])
        T_ppint8 = LLVM.PointerType(T_pint8)
        ptls = load!(B, T_pint8, bitcast!(B, ptls_field, T_ppint8))
    else
        ct = bitcast!(B, ct, T_pjlvalue)
    end

    if needs_workaround
        T_size_t = convert(LLVM.LLVMType, Int)
        # This doesn't allow for optimizations
        alty = LLVM.FunctionType(T_prjlvalue, [T_pint8, T_size_t, T_prjlvalue])
        alloc_obj, _ = get_function!(mod, "jl_gc_alloc_typed", alty)
        if Size.value_type != T_size_t # Fix Int32/Int64 issues on 32bit systems
            Size = trunc!(B, Size, T_size_t)
        end
        return call!(B, alty, alloc_obj, LLVM.Value[ptls, Size, tag])
    end

    T_size_t = convert(LLVM.LLVMType, Int)

    @static if VERSION < v"1.11.0-"
        alty = LLVM.FunctionType(T_prjlvalue, [T_ppjlvalue, T_size_t, T_prjlvalue])
    else
        alty = LLVM.FunctionType(T_prjlvalue, [T_pjlvalue, T_size_t, T_prjlvalue])
    end

    alloc_obj, _ = get_function!(mod, "julia.gc_alloc_obj", alty)

    return call!(B, alty, alloc_obj, LLVM.Value[ct, Size, tag], name)
end
"""
    emit_bool_box!(B, val)

The box of the `Bool` whose LLVM value is `val` (an `i1`, or Julia's `i8`): `jl_true` or
`jl_false`. Julia compares boxed `Bool`s by pointer (`jl_egal`), so every boxed `Bool` is one
of those two objects, as Julia's codegen boxes them; a `Bool` box of its own, however
tagged, is `===` to neither.
"""
function emit_bool_box!(B::LLVM.IRBuilder, val::LLVM.Value)::LLVM.Value
    isset = if val.value_type == LLVM.Int1Type()
        val
    else
        icmp!(B, LLVM.IntPredicate.NE, val, LLVM.ConstantInt(val.value_type, 0))
    end
    return select!(B, isset, unsafe_to_llvm(B, true), unsafe_to_llvm(B, false))
end

function emit_allocobj!(B::LLVM.IRBuilder, @nospecialize(T::DataType), name::String = "")
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue_UT = LLVM.PointerType(T_jlvalue)
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    # Obtain tag
    tag = type_tag_to_llvm(B, T)

    T_size_t = convert(LLVM.LLVMType, UInt)
    Size = LLVM.ConstantInt(T_size_t, Core.sizeof(T))
    return emit_allocobj!(B, tag, Size, false, name) #=needs_workaround=#
end

"""
    small_type_tag(T) -> Union{UInt, Nothing}

Return the header of an object of type `T` if `T` has a small type tag, such
as `Int64`, `Bool` or `UInt8` (see `enum jl_small_typeof_tags` in julia.h), and
`nothing` otherwise. The header of such an object holds the tag and not the
address of `T`.
"""
function small_type_tag(@nospecialize(T::DataType))::Union{UInt, Nothing}
    table = cglobal(:jl_small_typeof, Ptr{Cvoid})
    ptr = Base.pointer_from_objref(T)
    # `jl_small_typeof` is indexed by the header, in bytes.
    for tag in 1:63 # jl_max_tags - 1
        header = UInt(tag) << 4
        if unsafe_load(table, header ÷ sizeof(Ptr{Cvoid}) + 1) == ptr
            return header
        end
    end
    return nothing
end

"""
    type_tag_to_llvm(B, T) -> LLVM.Value

Return the type tag to give `emit_allocobj!` for an object of type `T`: the
value that the header of the object holds. This is the address of `T`
(`unsafe_to_llvm`), but for a type with a small type tag it is the tag.
Compiled code compares the header against the tag to test for such a type, so
an `Int64` whose header holds the address of `Int64` is not an `Int64` to
`isa`.
"""
function type_tag_to_llvm(B::LLVM.IRBuilder, @nospecialize(T::DataType))::LLVM.Value
    header = small_type_tag(T)
    header === nothing && return unsafe_to_llvm(B, T)
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_pjlvalue = LLVM.PointerType(T_jlvalue)
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_size_t = convert(LLVM.LLVMType, UInt)
    return LLVM.const_addrspacecast(LLVM.const_inttoptr(LLVM.ConstantInt(T_size_t, header), T_pjlvalue), T_prjlvalue)
end

# With the attributes that Julia's codegen gives it. Julia also puts them on each call, and LLVM rejects a
# `speculatable` call if the module has a declaration without that.
declare_pointerfromobjref!(mod::LLVM.Module) = begin
    attrs = LLVM.Attribute[
        LLVM.EnumAttribute(:nounwind), LLVM.EnumAttribute(:willreturn), LLVM.EnumAttribute(:speculatable),
        LLVM.EnumAttribute(:norecurse), LLVM.EnumAttribute(:nosync),
    ]
    F, fty = get_function!(mod, "julia.pointer_from_objref", attrs; memory_effects = LLVM.MemoryEffects(:none)) do
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Derived)
        T_pjlvalue = LLVM.PointerType(T_jlvalue)
        LLVM.FunctionType(T_pjlvalue, [T_prjlvalue])
    end
    return F, fty
end

function emit_pointerfromobjref!(B::LLVM.IRBuilder, @nospecialize(T::LLVM.Value))
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    func, fty = declare_pointerfromobjref!(mod)
    return call!(B, fty, func, [T])
end

# Since julia#62737 codegen emits `julia.object_write_barrier(parent, children...)` and the
# field-aware `julia.field_write_barrier.p11/.p13(parent, slot, child, ...)` instead of
# `julia.write_barrier(parent, children...)`, which Julia no longer lowers.
const WRITE_BARRIER = @static if VERSION >= v"1.14.0-DEV.3304"
    "julia.object_write_barrier"
else
    "julia.write_barrier"
end

# The attributes Julia's codegen declares `julia.write_barrier` with. Without them alias
# analysis takes the barrier for a write to any memory, so a store Enzyme gives a barrier
# (into a stack slot libEnzyme moved to the heap, say) made every load before it look
# overwritten, and the reverse pass taped the loaded values.
function declare_writebarrier!(mod::LLVM.Module)
    inaccessible_attr = if LLVM.version().major <= 15
        LLVM.EnumAttribute(:inaccessiblememonly)
    else
        LLVM.EnumAttribute(LLVM.MemoryEffects(inaccessiblemem = :readwrite))
    end
    attrs = LLVM.Attribute[inaccessible_attr, LLVM.EnumAttribute(:norecurse), LLVM.EnumAttribute(:nounwind)]
    return get_function!(mod, WRITE_BARRIER, attrs) do
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
        LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]; vararg = true)
    end
end

# Enzyme emits `julia.write_barrier` into modules that had no julia#62737 barrier to
# take the name from. Rename those to `julia.object_write_barrier`, which has the same
# signature, before Julia's GC lowering runs.
function modern_write_barriers!(mod::LLVM.Module)
    @static if VERSION >= v"1.14.0-DEV.3304"
        fns = mod.functions
        haskey(fns, "julia.write_barrier") || return
        wb = fns["julia.write_barrier"]
        if haskey(fns, "julia.object_write_barrier")
            replace_uses!(wb, fns["julia.object_write_barrier"])
            erase!(wb)
        else
            wb.name = "julia.object_write_barrier"
        end
    end
    return
end
declare_apply_generic!(mod::LLVM.Module) =
    get_function!(mod, "ijl_apply_generic") do
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    LLVM.FunctionType(
        T_prjlvalue,
        [T_prjlvalue, LLVM.PointerType(T_prjlvalue), LLVM.Int32Type()],
    )
end
declare_juliacall!(mod::LLVM.Module) =
    get_function!(mod, "julia.call") do
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true)
end

function emit_jl!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue])
    fn, _ = get_function!(mod, "jl_", FT)
    return call!(B, FT, fn, LLVM.Value[val])
end

function emit_jl_isa!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(ty::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    ity = LLVM.IntType(8 * sizeof(Int))
    FT = LLVM.FunctionType(ity, [T_prjlvalue, T_prjlvalue])
    fn, _ = get_function!(mod, "jl_isa", FT)
    return call!(B, FT, fn, LLVM.Value[val, ty])
end

function emit_jl_isa!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(ty::Type))::LLVM.Value
    return emit_jl_isa!(B, val, unsafe_to_llvm(B, ty))
end

function emit_getfield!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(fld::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
    T_int32 = LLVM.Int32Type()

    gen_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_pprjlvalue, T_int32])
    inv, _ = get_function!(mod, "jl_f_getfield", gen_FT)

    args = [val, fld]

    julia_call, FT = get_function!(
        mod,
        "julia.call",
        LLVM.FunctionType(
            T_prjlvalue,
            [LLVM.PointerType(gen_FT), T_prjlvalue];
            vararg = true,
        ),
    )
    nargs = LLVM.Value[inv, val, fld]
    res = call!(B, FT, julia_call, nargs)
    return res
end


function emit_nthfield!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(fld::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_size_t = convert(LLVM.LLVMType, Int)

    gen_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_size_t])
    inv, _ = get_function!(mod, "jl_get_nth_field_checked", gen_FT)

    args = LLVM.Value[val, fld]
    return call!(B, gen_FT, inv, args)
end

function emit_nthfield!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), fld::Int)::LLVM.Value
    return emit_nthfield!(B, val, LLVM.ConstantInt(fld))
end

function emit_jl_throw!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    T_void = LLVM.VoidType()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, 12)
    FT = LLVM.FunctionType(T_void, [T_prjlvalue])
    fn, _ = get_function!(mod, "jl_throw", FT)
    cb = call!(B, FT, fn, LLVM.Value[val])
    push!(cb.function_attributes, EnumAttribute(:noreturn))
    return cb
end

# The fields after the message of the error object `emit_error` builds from `string`.
error_fields(B::LLVM.IRBuilder, @nospecialize(string::Union{String, LLVM.Value})) = ()
error_fields(B::LLVM.IRBuilder, @nospecialize(string::Tuple{Union{String, LLVM.Value}, Core.MethodInstance, UInt})) =
    (unsafe_to_llvm(B, string[2]), LLVM.ConstantInt(string[3]))

# Stores the message `str` and then `fields` into the pointer-sized fields of the
# error object `err`.
function store_error_fields!(B::LLVM.IRBuilder, @nospecialize(err::LLVM.Value), @nospecialize(str::LLVM.Value), fields::LLVM.Value...)
    err2 = bitcast!(B, err, LLVM.PointerType(LLVM.PointerType(LLVM.Int8Type()), 10))
    err2 = addrspacecast!(B, err2, LLVM.PointerType(LLVM.PointerType(LLVM.Int8Type()), Derived))
    store!(B, str, err2)
    for (i, field) in enumerate(fields)
        g = LLVM.inbounds_gep!(B, LLVM.PointerType(LLVM.Int8Type()), err2, [LLVM.ConstantInt(i)])
        g = LLVM.bitcast!(B, g, LLVM.PointerType(field.value_type, Derived))
        store!(B, field, g)
    end
    return
end

# Throws an `errty` built from the message `str` and `fields` when `cond` holds.
function emit_conditional_throw!(B::LLVM.IRBuilder, @nospecialize(cond::LLVM.Value), @nospecialize(errty::Type), @nospecialize(str::LLVM.Value), fields::LLVM.Value...)::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    T_void = LLVM.VoidType()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
    strty = LLVM.PointerType(LLVM.Int8Type())
    argtys = LLVMType[strty, LLVM.IntType(1)]
    for field in fields
        push!(argtys, field.value_type)
    end
    FT = LLVM.FunctionType(T_void, argtys)

    errname = errty isa DataType ? String(nameof(errty)) : ""
    name = "jl_conditional_throw_" * errname * "_" * string(objectid(errty))
    if haskey(mod.functions, name)
        fn = mod.functions[name]
    else
        fn = LLVM.Function(mod, name, FT)
        fn.linkage = LLVM.Linkage.Internal
        params = collect(fn.parameters)
        builder = LLVM.IRBuilder()
        entry = BasicBlock(fn, "entry")
        errb = BasicBlock(fn, "err")
        exitb = BasicBlock(fn, "errb")
        position!(builder, LLVM.at_end(entry))
        br!(builder, params[2], errb, exitb)
        position!(builder, LLVM.at_end(errb))

        err = emit_allocobj!(builder, errty)
        store_error_fields!(builder, err, params[1], params[3:end]...)

        err = addrspacecast!(builder, err, LLVM.PointerType(T_jlvalue, 12))
        thrown = emit_jl_throw!(builder, err)
        # Inlining the helper moves this throw into the caller.
        mark_inserted_error!(thrown)
        unreachable!(builder)
        position!(builder, LLVM.at_end(exitb))
        ret!(builder)

        push!(fn.function_attributes, LLVM.EnumAttribute(:alwaysinline))
    end

    return call!(B, FT, fn, LLVM.Value[str, cond, fields...])
end

function emit_box_int32!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_int32 = LLVM.Int32Type()

    FT = LLVM.FunctionType(T_prjlvalue, [T_int32])
    box_int32, _ = get_function!(mod, "ijl_box_int32", FT)
    return call!(B, FT, box_int32, LLVM.Value[val])
end

function emit_box_int64!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value))::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_int64 = LLVM.Int64Type()

    FT = LLVM.FunctionType(T_prjlvalue, [T_int64])
    box_int64, _ = get_function!(mod, "ijl_box_int64", FT)
    return call!(B, FT, box_int64, [val])
end

function emit_apply_generic!(B::LLVM.IRBuilder, args::Vector{LLVM.Value})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
    T_int32 = LLVM.Int32Type()

    gen_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_pprjlvalue, T_int32])
    inv, _ = get_function!(mod, "ijl_apply_generic", gen_FT)

    # %5 = call nonnull {}* ({}* ({}*, {}**, i32)*, {}*, ...) @julia.call({}* ({}*, {}**, i32)* @jl_f_apply_type, {}* null, {}* inttoptr (i64 139640605802128 to {}*), {}* %4, {}* inttoptr (i64 139640590432896 to {}*))
    julia_call, FT = get_function!(
        mod,
        "julia.call",
        LLVM.FunctionType(
            T_prjlvalue,
            [LLVM.PointerType(gen_FT), T_prjlvalue];
            vararg = true,
        ),
    )
    nargs = Vector{LLVM.Value}(undef, 1 + length(args))
    nargs[1] = inv
    for (i, v) in enumerate(args)
        nargs[1 + i] = v
    end
    res = call!(B, FT, julia_call, nargs)
    return res
end

# Call the builtin `name` with `args`.
function emit_builtin_call!(B::LLVM.IRBuilder, name::String, args::Vector{LLVM.Value})::LLVM.CallInst
    mod = B.insert_block.parent.parent
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    gen_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, LLVM.PointerType(T_prjlvalue), LLVM.Int32Type()])
    builtin, _ = get_function!(mod, name, gen_FT)
    julia_call, FT = get_function!(
        mod,
        "julia.call",
        LLVM.FunctionType(T_prjlvalue, [LLVM.PointerType(gen_FT), T_prjlvalue]; vararg = true),
    )
    return call!(B, FT, julia_call, LLVM.Value[builtin, LLVM.PointerNull(T_prjlvalue), args...])
end

# Call `args[1]` on the rest of `args` in the newest world, as `Base.invokelatest` does.
function emit_call_latest!(B::LLVM.IRBuilder, args::Vector{LLVM.Value})::LLVM.CallInst
    return emit_builtin_call!(B, isdefined(Core, :invokelatest) ? "jl_f_invokelatest" : "jl_f__call_latest", args)
end

# Call `args[1]` on the rest of `args` in the world `world`, a `UInt` object, as `Base.invoke_in_world` does.
function emit_call_in_world!(B::LLVM.IRBuilder, @nospecialize(world::LLVM.Value), args::Vector{LLVM.Value})::LLVM.CallInst
    builtin = isdefined(Core, :invoke_in_world) ? "jl_f_invoke_in_world" : "jl_f__call_in_world"
    return emit_builtin_call!(B, builtin, LLVM.Value[world, args...])
end

# The world `world`, an integer, as a `UInt` object.
function emit_box_world!(B::LLVM.IRBuilder, @nospecialize(world::LLVM.Value))::LLVM.Value
    mod = B.insert_block.parent.parent
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    box, FT = get_function!(mod, "ijl_box_uint$(Sys.WORD_SIZE)", LLVM.FunctionType(T_prjlvalue, [convert(LLVMType, UInt)]))
    return call!(B, FT, box, LLVM.Value[world])
end

# The newest world, as a `UInt` object.
function emit_newest_world!(B::LLVM.IRBuilder)::LLVM.Value
    mod = B.insert_block.parent.parent
    counter, FT = get_function!(mod, "ijl_get_world_counter", LLVM.FunctionType(convert(LLVMType, UInt), LLVMType[]))
    return emit_box_world!(B, call!(B, FT, counter, LLVM.Value[]))
end

function declare_invoke!(mod::LLVM.Module)
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    # {} addrspace(10)* ({} addrspace(10)*, {} addrspace(10)**, i32, {} addrspace(10)*)* @ijl_invoke
    FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, LLVM.PointerType(T_prjlvalue), LLVM.Int32Type(), T_prjlvalue])
    return get_function!(mod, "ijl_invoke", FT)
end

# Call the method instance `args[1]` through `jl_invoke`: `args[2]` is the function and the rest are
# its arguments, all boxed.
function emit_invoke!(B::LLVM.IRBuilder, args::Vector{LLVM.Value})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    inv, gen_FT = declare_invoke!(mod)

    # call {}* @julia.call2(@ijl_invoke, {}* method instance, {}* function, {}* arguments...)
    julia_call, FT = get_function!(
        mod,
        "julia.call2",
        LLVM.FunctionType(
            T_prjlvalue,
            [LLVM.PointerType(gen_FT), T_prjlvalue, T_prjlvalue];
            vararg = true,
        ),
    )
    nargs = Vector{LLVM.Value}(undef, 1 + length(args))
    nargs[1] = inv
    for (i, v) in enumerate(args)
        nargs[1 + i] = v
    end
    return call!(B, FT, julia_call, nargs)
end

# Raise a `TypeError` unless the object `val` is a `T`.
function emit_typeassert!(B::LLVM.IRBuilder, val::LLVM.Value, @nospecialize(T::Type), enzyme_ctx::EnzymeContext)::Nothing
    mod = B.insert_block.parent.parent
    T_callee_rooted = LLVM.PointerType(LLVM.StructType(LLVMType[]), 12)
    fn, FT = get_function!(mod, "ijl_typeassert", LLVM.FunctionType(LLVM.VoidType(), [T_callee_rooted, T_callee_rooted]))
    expected = unsafe_to_llvm(B, T; insert_name_if_not_exists = "asserted_type", enzyme_ctx)
    call!(B, FT, fn, LLVM.Value[addrspacecast!(B, val, T_callee_rooted), addrspacecast!(B, expected, T_callee_rooted)])
    return nothing
end

function emit_svec!(B::LLVM.IRBuilder, args::Vector{LLVM.Value})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    fn, fty = get_function!(mod, "jl_svec")
    sz = convert(LLVMType, Csize_t)
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    LLVM.FunctionType(T_prjlvalue, [sz]; vararg = true)

    sz = convert(LLVMType, Csize_t)

    nargs = Vector{LLVM.Value}(undef, 1 + length(args))
    nargs[1] = LLVM.ConstantInt(sz, length(args))
    for (i, v) in enumerate(args)
        nargs[1 + i] = v
    end
    return call!(B, fty, fn, nargs)
end


function load_if_mixed(oval::OT, val::VT) where {OT, VT}
    if !(oval isa Base.RefValue) && (val isa Base.RefValue)
        return val[]
    else
        return val
    end
end

function val_from_byref_if_mixed(B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(oval::LLVM.Value), @nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    world = enzyme_world()
    legal, TT, _ = abs_typeof(oval, enzyme_ctx)
    if !legal
        legal, TT, _ = abs_typeof(oval, enzyme_ctx, true)
        if legal
            if active_reg(TT, world) == AnyState
                return val
            end
        end
        return emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, load_if_mixed), new_from_original(gutils, oval), val])
    end
    if !guaranteed_nonactive(TT, world)
        legal2, TT2, _ = abs_typeof(val, enzyme_ctx)
        if legal2
            @assert TT2 <: Base.RefValue
        else
            shadowpointer = false
            if isa(val, LLVM.PHIInst)
                if size(val.incoming)[1] == 0
                    shadowpointer = true
                end
            elseif isa(val, LLVM.ExtractValueInst)
                m = val.operands[1]
                if isa(m, LLVM.PHIInst)
                    if size(m.incoming)[1] == 0
                        shadowpointer = true
                    end
                end
            end
            @assert shadowpointer
        end
        return emit_nthfield!(B, val, 0)
    else
        return val
    end
end

@inline function ref_if_mixed(val::VT) where {VT}
    areg = active_reg_nothrow(VT)
    return if areg == ActiveState || areg == MixedState
        Ref(val)
    else
        val
    end
end

function byref_from_val_if_mixed(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    world = enzyme_world()
    legal, TT, _ = abs_typeof(val, enzyme_ctx)
    if !legal
        legal, TT, _ = abs_typeof(val, enzyme_ctx, true)
        if legal && active_reg(TT, world) == AnyState
            return val
        end
        return emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, ref_if_mixed), val])
    end

    if !guaranteed_nonactive(TT, world)
        obj = emit_allocobj!(B, Base.RefValue{TT})
        lty = convert(LLVMType, TT)
        ld = load!(B, lty, bitcast!(B, val, LLVM.PointerType(lty, val.value_type.addrspace)))
        store!(B, ld, bitcast!(B, obj, LLVM.PointerType(lty, val.value_type.addrspace)))
        emit_writebarrier!(B, get_julia_inner_types(B, obj, ld))
        return obj
    else
        return val
    end
end

# Largest `count` for which `define_ntuple_type!` builds `NTuple{count, T}`
# from a stack array; larger counts use an array from `malloc`.
const NTUPLE_TYPE_STACK_SIZE = 64

"""
    declare_ntuple_type!(mod::LLVM.Module)

Declare `julia.enzyme.ntuple_type(T, count)`, which returns `NTuple{count, T}`.
It stays a bare declaration while Enzyme differentiates, including in the
module kept for nested differentiation, so that no optimization drops its
constant `T` argument and `abs_ntuple_type` can always recover `T`.
`define_ntuple_type!` gives it a body after differentiation.
"""
function declare_ntuple_type!(mod::LLVM.Module)
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_size = convert(LLVMType, Int)
    FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_size])
    # The result depends only on the arguments and is interned, so the call can be
    # treated as readnone + willreturn + nosync, which lets LLVM DCE unused calls,
    # CSE duplicates, and hoist calls out of loops.
    fn, _ = get_function!(
        mod, "julia.enzyme.ntuple_type", FT,
        LLVM.Attribute[
            EnumAttribute(:nounwind),
            EnumAttribute(:willreturn),
            EnumAttribute(:nosync),
            StringAttribute("enzyme_inactive"),
            StringAttribute("enzyme_no_escaping_allocation"),
        ];
        memory_effects = LLVM.MemoryEffects(:none),
    )
    if isa(fn, LLVM.Function) && isempty(collect(fn.parameter_attributes[1]))
        push!(fn.parameter_attributes[1], nocapture_attr())
        push!(fn.parameter_attributes[1], EnumAttribute(:readonly))
    end
    return fn, FT
end

"""
    define_ntuple_type!(mod::LLVM.Module; inline::Bool = false)

Give `julia.enzyme.ntuple_type`, if `mod` declares it, a body, which every cache of a size known
only at run time calls. A copy at each of them (`inline`) is some 50 instructions with two loops
and a stack array, for a call that takes longer than the copy saves. As a call that only depends
on its arguments, LLVM can also share its result between caches and take it out of loops;
`restore_safepoint_effects!` tells GC lowering that it may collect.
It fills an array with `T` and calls `jl_apply_tuple_type_v`: a stack array for
`count <= NTUPLE_TYPE_STACK_SIZE`, and otherwise one from `malloc`, which it
frees, so that finding the interned type allocates no Julia object (a cache of
references with more slots is a Julia object per call otherwise, even where it
comes from the pool of such caches). Only where `malloc` fails does it call
`jl_apply_tuple_type(jl_svec_fill(count, T))`. Each finds the interned type
several times faster than `jl_f_apply_type(NTuple, count, T)`, which first
instantiates the `NTuple` `UnionAll`. Call this once differentiation is done,
after the module for nested differentiation has been saved.
"""
function define_ntuple_type!(mod::LLVM.Module; inline::Bool = false)
    haskey(mod.functions, "julia.enzyme.ntuple_type") || return
    fn = mod.functions["julia.enzyme.ntuple_type"]
    isempty(fn.blocks) || return

    # Drop any calls whose result is already unused (e.g. in reverse passes whose
    # tape allocation was replaced or removed) before giving the function a body
    # containing runtime calls.
    for u in collect(fn.uses)
        ci = u.user
        if ci isa LLVM.CallInst && LLVM.called_operand(ci) == fn && isempty(ci.uses)
            erase!(ci)
        end
    end
    if isempty(fn.uses)
        eraseInst(mod, fn)
        return
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pjlvalue = LLVM.PointerType(T_jlvalue)
    T_size = convert(LLVMType, Int)

    fn.linkage = LLVM.Linkage.Internal
    push!(fn.function_attributes, EnumAttribute(inline ? :alwaysinline : :noinline))

    let builder = IRBuilder()
        entry = BasicBlock(fn, "entry")
        prefill = BasicBlock(fn, "prefill")
        loop = BasicBlock(fn, "fill")
        stack = BasicBlock(fn, "stack")
        heap = BasicBlock(fn, "heap")
        heap_loop = BasicBlock(fn, "heap_fill")
        heap_done = BasicBlock(fn, "heap_apply")
        svec = BasicBlock(fn, "svec")
        eltype, n = collect(fn.parameters)

        position!(builder, LLVM.at_end(entry))
        # `T` is a type, which is never freed, so the untracked slots need no rooting
        # of their own; `T` itself is rooted across the call by `jl_roots`.
        raw = emit_pointerfromobjref!(builder, addrspacecast!(builder, eltype, LLVM.PointerType(T_jlvalue, Derived)))
        br!(builder, icmp!(builder, LLVM.IntPredicate.ULE, n, LLVM.ConstantInt(T_size, NTUPLE_TYPE_STACK_SIZE)), prefill, heap)

        position!(builder, LLVM.at_end(prefill))
        buf = array_alloca!(builder, T_pjlvalue, n, "ntuple_params")
        br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, n, LLVM.ConstantInt(T_size, 0)), stack, loop)

        position!(builder, LLVM.at_end(loop))
        emit_ntuple_params_fill!(builder, buf, raw, n, prefill, stack)

        # More than `NTUPLE_TYPE_STACK_SIZE` slots: the array comes from `malloc`.
        position!(builder, LLVM.at_end(heap))
        ptr8 = LLVM.PointerType(LLVM.IntType(8))
        mallocF, malloc_FT = get_function!(mod, "malloc", LLVM.FunctionType(ptr8, [T_size]))
        bytes = mul!(builder, n, LLVM.ConstantInt(T_size, sizeof(Ptr{Cvoid})))
        heap_buf = pointercast!(builder, call!(builder, malloc_FT, mallocF, LLVM.Value[bytes]), LLVM.PointerType(T_pjlvalue))
        br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, heap_buf, LLVM.null(LLVM.PointerType(T_pjlvalue))), svec, heap_loop)

        position!(builder, LLVM.at_end(heap_loop))
        emit_ntuple_params_fill!(builder, heap_buf, raw, n, heap, heap_done)

        position!(builder, LLVM.at_end(stack))
        memory = if LLVM.version().major <= 15
            EnumAttribute(:inaccessiblemem_or_argmemonly)
        else
            EnumAttribute(LLVM.MemoryEffects(argmem = :read, inaccessiblemem = :readwrite))
        end
        apply_tuple_v, apply_tuple_v_FT = get_function!(
            mod, "ijl_apply_tuple_type_v", LLVM.FunctionType(T_prjlvalue, [LLVM.PointerType(T_pjlvalue), T_size]),
            LLVM.Attribute[memory, EnumAttribute(:nounwind)]
        )
        if isa(apply_tuple_v, LLVM.Function) && isempty(collect(apply_tuple_v.parameter_attributes[1]))
            push!(apply_tuple_v.parameter_attributes[1], EnumAttribute(:readonly))
            push!(apply_tuple_v.parameter_attributes[1], nocapture_attr())
        end
        roots = [LLVM.OperandBundle("jl_roots", LLVM.Value[eltype])]
        ret!(builder, call!(builder, apply_tuple_v_FT, apply_tuple_v, LLVM.Value[buf, n], roots))

        position!(builder, LLVM.at_end(heap_done))
        heap_tag = call!(builder, apply_tuple_v_FT, apply_tuple_v, LLVM.Value[heap_buf, n], roots)
        freeF, free_FT = get_function!(mod, "free", LLVM.FunctionType(LLVM.VoidType(), [ptr8]))
        call!(builder, free_FT, freeF, LLVM.Value[pointercast!(builder, heap_buf, ptr8)])
        ret!(builder, heap_tag)

        # Where `malloc` fails.
        position!(builder, LLVM.at_end(svec))
        svec_fill, svec_fill_FT = get_function!(mod, "ijl_svec_fill", LLVM.FunctionType(T_prjlvalue, [T_size, T_prjlvalue]))
        params = call!(builder, svec_fill_FT, svec_fill, LLVM.Value[n, eltype])
        tag = @static if VERSION >= v"1.11"
            # The tape element type `T` is a valid type parameter, so skip the check.
            T_int32 = LLVM.Int32Type()
            apply_tuple, apply_tuple_FT = get_function!(mod, "ijl_apply_tuple_type", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_int32]))
            call!(builder, apply_tuple_FT, apply_tuple, LLVM.Value[params, LLVM.ConstantInt(T_int32, 0)])
        else
            apply_tuple, apply_tuple_FT = get_function!(mod, "ijl_apply_tuple_type", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]))
            call!(builder, apply_tuple_FT, apply_tuple, LLVM.Value[params])
        end
        ret!(builder, tag)
        dispose(builder)
    end
    return
end

# The body of the block `B` is in: store `raw` into the first `n` slots of `buf`, one per
# iteration of that block, which `from` enters, and then go to `done`. `n` is not 0.
function emit_ntuple_params_fill!(
        B::LLVM.IRBuilder, @nospecialize(buf::LLVM.Value), @nospecialize(raw::LLVM.Value),
        @nospecialize(n::LLVM.Value), from::LLVM.BasicBlock, done::LLVM.BasicBlock,
    )
    loop = B.insert_block
    T_size = LLVM.value_type(n)
    T_pjlvalue = LLVM.value_type(raw)
    idx = LLVM.phi!(B, T_size, "idx")
    store!(B, raw, inbounds_gep!(B, T_pjlvalue, buf, LLVM.Value[idx]))
    next = add!(B, idx, LLVM.ConstantInt(T_size, 1))
    append!(idx.incoming, [(LLVM.ConstantInt(T_size, 0), from), (next, loop)])
    br!(B, icmp!(B, LLVM.IntPredicate.ULT, next, n), loop, done)
    return nothing
end

"""
    emit_ntuple_type!(B, count, T) -> LLVM.Value

Emit the type `NTuple{count, T}` for a runtime `count::Int` as a call to
`julia.enzyme.ntuple_type` (see `declare_ntuple_type!` and `define_ntuple_type!`).
"""
function emit_ntuple_type!(B::LLVM.IRBuilder, @nospecialize(count::LLVM.Value), @nospecialize(T::Type))::LLVM.Value
    fn, FT = declare_ntuple_type!(B.insert_block.parent.parent)
    return call!(B, FT, fn, LLVM.Value[unsafe_to_llvm(B, T), count])
end

function emit_apply_type!(B::LLVM.IRBuilder, @nospecialize(Ty::Type), args::Vector{LLVM.Value}, enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    legal = true
    found = Any[]
    for arg in args
        slegal, foundv = absint(arg, enzyme_ctx)
        if slegal
            push!(found, unbind(foundv))
        else
            legal = false
            break
        end
    end

    if legal
        return unsafe_to_llvm(B, Ty{found...})
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
    T_int32 = LLVM.Int32Type()

    generic_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_pprjlvalue, T_int32])
    f_apply_type, _ = get_function!(mod, "jl_f_apply_type", generic_FT)

    # %5 = call nonnull {}* ({}* ({}*, {}**, i32)*, {}*, ...) @julia.call({}* ({}*, {}**, i32)* @jl_f_apply_type, {}* null, {}* inttoptr (i64 139640605802128 to {}*), {}* %4, {}* inttoptr (i64 139640590432896 to {}*))
    julia_call, FT = get_function!(
        mod,
        "julia.call",
        LLVM.FunctionType(
            T_prjlvalue,
            [LLVM.PointerType(generic_FT), T_prjlvalue];
            vararg = true,
        ),
    )
    nargs = Vector{LLVM.Value}(undef, 3 + length(args))
    nargs[1] = f_apply_type
    nargs[2] = LLVM.PointerNull(T_prjlvalue)
    nargs[3] = unsafe_to_llvm(B, Ty)
    for (i, v) in enumerate(args)
        nargs[3 + i] = v
    end
    tag = call!(
        B,
        FT,
        julia_call,
        nargs
    )
    return tag
end

function emit_tuple!(B::LLVM.IRBuilder, args::Vector{LLVM.Value}, enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    legal = true
    found = Any[]
    for arg in args
        slegal, foundv = absint(arg, enzyme_ctx)
        if slegal
            push!(found, unbind(foundv))
        else
            legal = false
            break
        end
    end

    if legal
        return unsafe_to_llvm(B, (found...,))
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
    T_int32 = LLVM.Int32Type()

    generic_FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_pprjlvalue, T_int32])
    f_apply_type, _ = get_function!(mod, "jl_f_tuple", generic_FT)

    # %5 = call nonnull {}* ({}* ({}*, {}**, i32)*, {}*, ...) @julia.call({}* ({}*, {}**, i32)* @jl_f_apply_type, {}* null, {}* inttoptr (i64 139640605802128 to {}*), {}* %4, {}* inttoptr (i64 139640590432896 to {}*))
    julia_call, FT = get_function!(
        mod,
        "julia.call",
        LLVM.FunctionType(
            T_prjlvalue,
            [LLVM.PointerType(generic_FT), T_prjlvalue];
            vararg = true,
        ),
    )
    nargs = Vector{LLVM.Value}(undef, 2 + length(args))
    nargs[1] = f_apply_type
    nargs[2] = LLVM.PointerNull(T_prjlvalue)
    for (i, v) in enumerate(args)
        nargs[2 + i] = v
    end
    tag = call!(
        B,
        FT,
        julia_call,
        nargs
    )
    return tag
end

function emit_jltypeof!(B::LLVM.IRBuilder, @nospecialize(arg::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    legal, val, byref = abs_typeof(arg, enzyme_ctx)
    if legal
        return unsafe_to_llvm(B, val)
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    FT = LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true)
    fn, _ = get_function!(mod, "jl_typeof", FT)
    return call!(B, FT, fn, [arg])
end

function emit_methodinstance!(B::LLVM.IRBuilder, @nospecialize(func), args::Vector{LLVM.Value}, enzyme_ctx::Union{EnzymeContext, Nothing})::LLVM.Value
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    world = enzyme_world()

    sizeT = convert(LLVMType, Csize_t)
    psizeT = LLVM.PointerType(sizeT)

    primalvaltys = LLVM.Value[unsafe_to_llvm(B, Core.Typeof(func))]
    for a in args
        push!(primalvaltys, emit_jltypeof!(B, a, enzyme_ctx))
    end

    meth = only(methods(func))
    tag = emit_apply_type!(B, Tuple, primalvaltys, enzyme_ctx)

    #    TT = meth.sig
    #    while TT isa UnionAll
    #        TT = TT.body
    #    end
    #    parms = TT.parameters
    #
    #    tosv = primalvaltys
    #    if length(parms) > 0 && typeof(parms[end]) == Core.TypeofVararg
    #        tosv = LLVM.Value[tosv[1:length(parms)-1]..., emit_apply_type!(B, Tuple, tosv[length(parms):end])]
    #    end
    #    sv = emit_svec!(B, tosv[2:end])
    #

    meth = unsafe_to_llvm(B, meth)

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    worlds, FT = get_function!(
        mod,
        "jl_gf_invoke_lookup_worlds",
        LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_prjlvalue, sizeT, psizeT, psizeT]),
    )
    EB = LLVM.IRBuilder()
    position!(EB, LLVM.at_begin(fn.entry))
    minworld = alloca!(EB, sizeT)
    maxworld = alloca!(EB, sizeT)
    store!(B, LLVM.ConstantInt(sizeT, 0), minworld)
    store!(B, LLVM.ConstantInt(sizeT, -1), maxworld)
    methodmatch = call!(
        B,
        FT,
        worlds,
        LLVM.Value[
            tag,
            unsafe_to_llvm(B, nothing),
            LLVM.ConstantInt(sizeT, world),
            minworld,
            maxworld,
        ],
    )
    # emit_jl!(B, methodmatch)
    # emit_jl!(B, emit_jltypeof!(B, methodmatch))
    offset = 1
    AT = LLVM.ArrayType(T_prjlvalue, offset + 1)
    methodmatch = addrspacecast!(B, methodmatch, LLVM.PointerType(T_jlvalue, Derived))
    methodmatch = bitcast!(B, methodmatch, LLVM.PointerType(AT, Derived))
    gep = LLVM.inbounds_gep!(
        B,
        AT,
        methodmatch,
        LLVM.Value[LLVM.ConstantInt(0), LLVM.ConstantInt(offset)],
    )
    sv = LLVM.load!(B, T_prjlvalue, gep)

    fn, FT = get_function!(
        mod,
        "jl_specializations_get_linfo",
        LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_prjlvalue, T_prjlvalue]),
    )

    mi = call!(B, FT, fn, [meth, tag, sv])

    return mi
end

function emit_writebarrier!(B::LLVM.IRBuilder, T::Vector{LLVM.Value})
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    func, FT = declare_writebarrier!(mod)
    return call!(B, FT, func, T)
end

# The pointer that `val` casts, through any number of pointer casts.
function pointer_cast_source(@nospecialize(val::LLVM.Value))::LLVM.Value
    while val isa LLVM.BitCastInst || val isa LLVM.AddrSpaceCastInst
        val = LLVM.operands(val)[1]
    end
    return val
end

# Whether `val`, a Julia reference, may be NULL: anything but a constant other than NULL or a
# load that Julia marks `!nonnull`, through casts.
function maybe_null_reference(@nospecialize(val::LLVM.Value))::Bool
    val = pointer_cast_source(val)
    val isa LLVM.PointerNull && return true
    val isa LLVM.Constant && return false
    val isa LLVM.Instruction && haskey(LLVM.metadata(val), "nonnull") && return false
    return true
end

"""
    null_safe_barrier_child!(B, child, added)::LLVM.Value

`child`, a Julia reference that a store into a Reverse cache writes, as the write barrier after
the store names it: `nothing` where `child` is NULL. A cache keeps what the reverse sweep reads,
also a value loaded from an array slot or a field that may be `#undef` (`isassigned`). Julia
lowers a barrier whose parent is old and marked to a read of each child's tag, which for NULL
reads below address 0. A cache is old and marked when it comes from the pool of such caches
(repair `tracked_tape_pool`), or when the GC runs twice while the forward sweep fills it. A
barrier naming `nothing`, which the GC never frees, does nothing. Pushes the instructions it
adds onto `added`, in order.
"""
function null_safe_barrier_child!(B::LLVM.IRBuilder, @nospecialize(child::LLVM.Value), added::Vector{LLVM.API.LLVMValueRef})
    maybe_null_reference(child) || return child
    mod = LLVM.parent(LLVM.parent(B.insert_block))
    isnull = icmp!(B, LLVM.IntPredicate.EQ, child, LLVM.PointerNull(LLVM.value_type(child)))
    guarded = select!(B, isnull, unsafe_nothing_to_llvm(mod), child)
    for inst in (isnull, guarded)
        inst isa LLVM.Instruction && push!(added, inst.ref)
    end
    return guarded
end

"""
    barrier_child(val)::LLVM.Value

The reference that `val`, an operand of a write barrier, names: the reference itself where `val`
is the guard `null_safe_barrier_child!` made for it (a constant where the reference is NULL, as
the optimizer may have rewritten it), else `val`.
"""
function barrier_child(@nospecialize(val::LLVM.Value))::LLVM.Value
    val isa LLVM.SelectInst || return val
    cond, iftrue, iffalse = LLVM.operands(val)
    cond isa LLVM.ICmpInst || return val
    if cond.predicate == LLVM.IntPredicate.EQ
        ref, other = iffalse, iftrue
    elseif cond.predicate == LLVM.IntPredicate.NE
        ref, other = iftrue, iffalse
    else
        return val
    end
    other isa LLVM.Constant || return val
    a, b = LLVM.operands(cond)
    tested = b isa LLVM.PointerNull ? a : a isa LLVM.PointerNull ? b : nothing
    tested === nothing && return val
    pointer_cast_source(tested) == pointer_cast_source(ref) || return val
    return ref
end


# Cast `ptr` to a pointer to `ST`, for a GEP into the fields of `ST`. Julia does not allow
# a GEP on a GC-tracked pointer. Thus, a tracked pointer also gets a cast to the derived
# address space.
function struct_ptr!(B::LLVM.IRBuilder, @nospecialize(ptr::LLVM.Value), @nospecialize(ST::LLVM.LLVMType))
    as = ptr.value_type.addrspace
    ptr = LLVM.pointercast!(B, ptr, LLVM.PointerType(ST, as))
    if as == Tracked
        ptr = LLVM.addrspacecast!(B, ptr, LLVM.PointerType(ST, Derived))
    end
    return ptr
end

function get_array_struct()
    @static if VERSION < v"1.11-"
        # JL_EXTENSION typedef struct {
        #     JL_DATA_TYPE
        #     void *data;
        # #ifdef STORE_ARRAY_LEN (just true new newer versions)
        # 	size_t length;
        # #endif
        #     jl_array_flags_t flags;
        #     uint16_t elsize;  // element size including alignment (dim 1 memory stride)
        #     uint32_t offset;  // for 1-d only. does not need to get big.
        #     size_t nrows;
        #     union {
        #         // 1d
        #         size_t maxsize;
        #         // Nd
        #         size_t ncols;
        #     };
        #     // other dim sizes go here for ndims > 2
        #
        #     // followed by alignment padding and inline data, or owner pointer
        # } jl_array_t;

        i8 = LLVM.IntType(8)
        ptrty = LLVM.PointerType(i8, 13)
        sizeT = LLVM.IntType(8 * sizeof(Csize_t))
        arrayFlags = LLVM.IntType(16)
        elsz = LLVM.IntType(16)
        off = LLVM.IntType(32)
        nrows = LLVM.IntType(8 * sizeof(Csize_t))

        return LLVM.StructType([ptrty, sizeT, arrayFlags, elsz, off, nrows]; packed = true)
    else
        # JL_EXTENSION typedef struct {
        #     JL_DATA_TYPE
        #     size_t length;
        #     void *ptr;
        #     // followed by padding and inline data, or owner pointer
        # #ifdef _P64
        #     // union {
        #     //     jl_value_t *owner;
        #     //     T inl[];
        #     // };
        # #else
        #     //
        #     // jl_value_t *owner;
        #     // size_t padding[1];
        #     // T inl[];
        # #endif
        # } jl_genericmemory_t;
        #
        # JL_EXTENSION typedef struct {
        #     JL_DATA_TYPE
        #     void *ptr_or_offset;
        #     jl_genericmemory_t *mem;
        # } jl_genericmemoryref_t;
        #
        # JL_EXTENSION typedef struct {
        #     JL_DATA_TYPE
        #     jl_genericmemoryref_t ref;
        #     size_t dimsize[]; // length for 1-D, otherwise length is mem->length
        # } jl_array_t;
        i8 = LLVM.IntType(8)
        ptrty = LLVM.PointerType(i8, 10)
        sizeT = LLVM.IntType(8 * sizeof(Csize_t))
        return LLVM.StructType([ptrty, sizeT]; packed = true)
    end
end

function get_memory_struct()
    # JL_EXTENSION typedef struct {
    #     JL_DATA_TYPE
    #     size_t length;
    #     void *ptr;
    #     // followed by padding and inline data, or owner pointer
    # #ifdef _P64
    #     // union {
    #     //     jl_value_t *owner;
    #     //     T inl[];
    #     // };
    # #else
    #     //
    #     // jl_value_t *owner;
    #     // size_t padding[1];
    #     // T inl[];
    # #endif
    # } jl_genericmemory_t;

    i8 = LLVM.IntType(8)
    ptrty = LLVM.PointerType(i8)
    sizeT = LLVM.IntType(8 * sizeof(Csize_t))

    return LLVM.StructType([sizeT, ptrty]; packed = true)
end

function get_memory_data(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value))
    mty = get_memory_struct()
    array = struct_ptr!(B, array, mty)
    v = inbounds_gep!(
        B,
        mty,
        array,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(1))],
    )
    i8 = LLVM.IntType(8)
    ptrty = LLVM.PointerType(i8)
    return LLVM.load!(B, ptrty, v)
end

function get_layout_struct()
    # typedef struct {
    #     uint32_t size;
    #     uint32_t nfields;
    #     uint32_t npointers; // number of pointers embedded inside
    #     int32_t first_ptr; // index of the first pointer (or -1)
    #     uint16_t alignment; // strictest alignment over all fields
    #     struct { // combine these fields into a struct so that we can take addressof them
    #         uint16_t haspadding : 1; // has internal undefined bytes
    #         uint16_t fielddesc_type : 2; // 0 -> 8, 1 -> 16, 2 -> 32, 3 -> foreign type
    #         // metadata bit only for GenericMemory eltype layout
    #         uint16_t arrayelem_isboxed : 1;
    #         uint16_t arrayelem_isunion : 1;
    #         // If set, this type's egality can be determined entirely by comparing
    #         // the non-padding bits of this datatype.
    #         uint16_t isbitsegal : 1;
    #         uint16_t padding : 10;
    #     } flags;
    #     // union {
    #     //     jl_fielddesc8_t field8[nfields];
    #     //     jl_fielddesc16_t field16[nfields];
    #     //     jl_fielddesc32_t field32[nfields];
    #     // };
    #     // union { // offsets relative to data start in words
    #     //     uint8_t ptr8[npointers];
    #     //     uint16_t ptr16[npointers];
    #     //     uint32_t ptr32[npointers];
    #     // };
    # } jl_datatype_layout_t;
    i32 = LLVM.IntType(32)
    i16 = LLVM.IntType(16)
    return LLVM.StructType([i32, i32, i32, i32, i16, i16]; packed = true)
end

function get_datatype_struct()
    # typedef struct _jl_datatype_t {
    #     JL_DATA_TYPE
    #     jl_typename_t *name;
    #     struct _jl_datatype_t *super;
    #     jl_svec_t *parameters;
    #     jl_svec_t *types;
    #     jl_value_t *instance;  // for singletons
    #     const jl_datatype_layout_t *layout;
    #     // memoized properties (set on construction)
    #     uint32_t hash;
    #     uint16_t hasfreetypevars:1; // majority part of isconcrete computation
    #     uint16_t isconcretetype:1; // whether this type can have instances
    #     uint16_t isdispatchtuple:1; // aka isleaftupletype
    #     uint16_t isbitstype:1; // relevant query for C-api and type-parameters
    #     uint16_t zeroinit:1; // if one or more fields requires zero-initialization
    #     uint16_t has_concrete_subtype:1; // If clear, no value will have this datatype
    #     uint16_t maybe_subtype_of_cache:1; // Computational bit for has_concrete_supertype. See description in jltypes.c.
    #     uint16_t isprimitivetype:1; // whether this is declared with 'primitive type' keyword (sized, no fields, and immutable)
    #     uint16_t ismutationfree:1; // whether any mutable memory is reachable through this type (in the type or via fields)
    #     uint16_t isidentityfree:1; // whether this type or any object reachable through its fields has non-content-based identity
    #     uint16_t smalltag:6; // whether this type has a small-tag optimization
    # } jl_datatype_t;
    jlvaluet = LLVM.PointerType(LLVM.StructType(LLVMType[]), 10)
    # The layout field points to memory that the GC does not manage.
    # Thus it is a pointer in address space 0 and not in address space 10.
    lptr = LLVM.PointerType(get_layout_struct())
    i32 = LLVM.IntType(32)
    i16 = LLVM.IntType(16)
    return LLVM.StructType([jlvaluet, jlvaluet, jlvaluet, jlvaluet, jlvaluet, lptr, i32, i16]; packed = true)
end

function get_array_data(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value))
    i8 = LLVM.IntType(8)
    ptrty = LLVM.PointerType(i8, 13)
    array = LLVM.pointercast!(
        B,
        array,
        LLVM.PointerType(ptrty, array.value_type.addrspace),
    )
    return LLVM.load!(B, ptrty, array)
end

function get_array_elsz(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value))
    ST = get_array_struct()
    elsz = LLVM.IntType(16)
    array = struct_ptr!(B, array, ST)
    v = inbounds_gep!(
        B,
        ST,
        array,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(3))],
    )
    return LLVM.load!(B, elsz, v)
end

function emit_layout_of_type!(B::LLVM.IRBuilder, @nospecialize(ty::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    legal, JTy = absint(ty, enzyme_ctx)
    # The layout is not a GC object. Do not use address space 10 for it,
    # because LateLowerGCFrame then puts the pointer in a GC frame slot
    # and the GC writes mark bits before the layout.
    lptr = LLVM.PointerType(get_layout_struct())
    if legal
        JTy = unbind(JTy)
        return LLVM.const_inttoptr(LLVM.ConstantInt(Base.reinterpret(UInt, JTy.layout)), lptr)
    end
    @assert !isa(ty, LLVM.ConstantExpr)
    @assert !isa(ty, LLVM.Constant)
    dt = get_datatype_struct()
    lty = struct_ptr!(B, ty, dt)
    layoutp = inbounds_gep!(
        B, dt, lty,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(5))],
    )
    return load!(B, lptr, layoutp)
end

function emit_type_layout_elsz!(B::LLVM.IRBuilder, @nospecialize(ty::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    legal, JTy = absint(ty, enzyme_ctx)
    if legal
        JTy = unbind(JTy)
        @assert JTy isa Type
        res = Compiler.datatype_layoutsize(JTy)
        return LLVM.ConstantInt(res)
    end

    ty = emit_layout_of_type!(B, ty, enzyme_ctx)
    @assert !isa(ty, LLVM.ConstantExpr)
    @assert !isa(ty, LLVM.Constant)
    i32 = LLVM.IntType(32)
    lty = bitcast!(B, ty, LLVM.PointerType(i32, ty.value_type.addrspace))
    return load!(B, i32, lty)
end

function get_memory_elsz(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    ty = emit_jltypeof!(B, array, enzyme_ctx)
    return emit_type_layout_elsz!(B, ty, enzyme_ctx)
end

"""
    get_array_len(B, array; just_allocated = false)

The number of elements of `array`. `just_allocated` says that `B` comes right after the call that
made it. A vector has the length it was made with only then: `pop!`, `push!` and `resize!` change
it, so elsewhere the length has to be read from the array.
"""
function get_array_len(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value); just_allocated::Bool = false)
    if isa(array, LLVM.CallInst)
        fn = array.called_operand
        nm = ""
        if isa(fn, LLVM.Function)
            nm = fn.name
        end

        for (fname, num) in (
                ("jl_alloc_array_1d", 1),
                ("ijl_alloc_array_1d", 1),
                ("jl_alloc_array_2d", 2),
                ("jl_alloc_array_2d", 2),
                ("jl_alloc_array_2d", 3),
                ("jl_alloc_array_2d", 3),
            )
            if nm == fname && (num > 1 || just_allocated)
                res = array.operands[2]
                for i in 2:num
                    res = mul!(B, res, array.operands[1 + i])
                end
                return res
            end
        end
    end
    ST = get_array_struct()
    array = struct_ptr!(B, array, ST)
    v = inbounds_gep!(
        B,
        ST,
        array,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(1))],
    )
    sizeT = LLVM.IntType(8 * sizeof(Csize_t))
    return LLVM.load!(B, sizeT, v)
end

function get_memory_len(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    if isa(array, LLVM.CallInst)
        fn = array.called_operand
        nm = ""
        if isa(fn, LLVM.Function)
            nm = fn.name
        end

        if nm in (
                "jl_alloc_genericmemory",
                "ijl_alloc_genericmemory",
            )
            res = array.operands[2]
            return res
        end
        if nm == "julia.gc_alloc_memory"
            # julia.gc_alloc_memory(task, nbytes, type, length, zeroinit)
            return array.operands[4]
        end
        if nm in (
                "jl_alloc_genericmemory_unchecked",
                "ijl_alloc_genericmemory_unchecked",
            )
            # This is number of bytes not number of elements
            res = get_memory_size(B, array)
            es = get_memory_elsz(B, array, enzyme_ctx)
            return udiv!(B, res, es)
        end
    end
    ST = get_memory_struct()
    array = struct_ptr!(B, array, ST)
    v = inbounds_gep!(
        B,
        ST,
        array,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(0))],
    )
    sizeT = LLVM.IntType(8 * sizeof(Csize_t))
    return LLVM.load!(B, sizeT, v)
end


# nel - number of elements
#
@static if VERSION >= v"1.11"
    function get_memory_nbytes(B::LLVM.IRBuilder, memty::Type{<:Memory}, nel::LLVM.Value)
        elsz = LLVM.ConstantInt(Compiler.datatype_layoutsize(memty))
        isboxed = Base.datatype_arrayelem(memty) == 1
        isunion = Base.datatype_arrayelem(memty) == 2

        if isboxed
            elsz = LLVM.ConstantInt(sizeof(Ptr{Cvoid}))
        end
        nbytes = LLVM.mul!(B, nel, elsz)

        if isunion
            # an extra byte for each isbits union memory element, stored at m->ptr + m->length
            nbytes = LLVM.add!(B, nbytes, nel)
        end
        return nbytes
    end
end

function get_memory_nbytes(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    if isa(array, LLVM.CallInst)
        fn = array.called_operand
        nm = ""
        if isa(fn, LLVM.Function)
            nm = fn.name
        end
        if nm in (
                "jl_alloc_genericmemory_unchecked",
                "ijl_alloc_genericmemory_unchecked",
                "julia.gc_alloc_memory",
            )
            # This is number of bytes not number of elements
            res = array.operands[2]
            return res
        end
    end
    nel = get_memory_len(B, array, enzyme_ctx)
    legal, memty = abs_typeof(array, enzyme_ctx)
    @assert legal
    return get_memory_nbytes(B, memty, nel)
end

function get_array_nrows(B::LLVM.IRBuilder, @nospecialize(array::LLVM.Value))
    ST = get_array_struct()
    array = struct_ptr!(B, array, ST)
    v = inbounds_gep!(
        B,
        ST,
        array,
        LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(5))],
    )
    nrows = LLVM.IntType(8 * sizeof(Csize_t))
    return LLVM.load!(B, nrows, v)
end

function emit_gc_preserve_begin(B::LLVM.IRBuilder, args::Vector{LLVM.Value} = LLVM.Value[])
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    func, FT = get_function!(
        mod,
        "llvm.julia.gc_preserve_begin",
        LLVM.FunctionType(LLVM.TokenType(), vararg = true),
    )

    token = call!(B, FT, func, args)
    return token
end

function emit_gc_preserve_end(B::LLVM.IRBuilder, @nospecialize(token::LLVM.Value))
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    func, FT = get_function!(
        mod,
        "llvm.julia.gc_preserve_end",
        LLVM.FunctionType(LLVM.VoidType(), [LLVM.TokenType()]),
    )

    call!(B, FT, func, [token])
    return
end

function allocate_sret!(B::LLVM.IRBuilder, @nospecialize(N::LLVM.LLVMType))
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    al = LLVM.alloca!(B, LLVM.ArrayType(T_prjlvalue, N))
    return al
end

function allocate_sret!(gutils::API.EnzymeGradientUtilsRef, @nospecialize(N::LLVM.LLVMType))
    B = LLVM.IRBuilder()
    position!(B, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))
    return allocate_sret!(B, N)
end

function emit_printf(B::LLVM.IRBuilder, string::String, v::LLVM.Value...)
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    string = globalstring_ptr!(B, string, "enz_printf")
    vt = LLVM.VoidType()
    args = LLVM.Value[string, v...]
    for i in 1:length(args)
        if args[i].value_type isa LLVM.PointerType
            if args[i].value_type.addrspace == 10
                args[i] = addrspacecast!(B, args[i], LLVM.PointerType(args[i].value_type.element_type, 11))
            end
            if args[i].value_type.addrspace == 11
                args[i] = emit_pointerfromobjref!(B, args[i])
            end
        end
    end
    exc, _ = get_function!(mod, "printf", LLVM.FunctionType(vt, [string.value_type], ; vararg = true))
    return call!(B, exc.function_type, exc, args)
end

"""
    exception_site_job()

The job of the running compilation if its back-end reports device exceptions by throw
site (`GPUCompiler.uses_exception_sites`), and `nothing` otherwise. Such a back-end does
not provide the `gpu_report_exception` family.
"""
function exception_site_job()
    @static if isdefined(GPUCompiler, :uses_exception_sites)
        isassigned(ENZYME_CONTEXT) || return nothing
        job = enzyme_context().primal_job
        job !== nothing && Enzyme._invoke_current_world(GPUCompiler.uses_exception_sites, job)::Bool && return job
    end
    return nothing
end

"""
    emit_exception_site!(job, B, name, reason, orig)

Report an exception called `name` by its throw site, at the location of `orig`, and trap.
"""
function emit_exception_site!(@nospecialize(job::CompilerJob), B::LLVM.IRBuilder, name::String, reason::String, @nospecialize(orig::Union{Nothing, LLVM.Instruction}))
    mod = B.insert_block.parent.parent
    trap = LLVM.Function(mod, LLVM.Intrinsic("llvm.trap"))
    ct = call!(B, trap.function_type, trap)
    if orig !== nothing
        ct.debug_location = orig.debug_location
    end
    IRBuilder() do builder
        position!(builder, LLVM.before(ct))
        Enzyme._invoke_current_world(GPUCompiler.emit_exception_site!, job, builder, name, reason, ct)
    end
    return ct
end

# Names the type of an error that `emit_error` reports in device code.
const ERROR_TYPE_MD = "enzymejl_error_type"

function emit_error(B::LLVM.IRBuilder, @nospecialize(orig::Union{Nothing, LLVM.Instruction}), @nospecialize(string::Union{String, LLVM.Value, Tuple{Union{String, LLVM.Value}, Core.MethodInstance, UInt}}), @nospecialize(errty::Type) = EnzymeRuntimeException, @nospecialize(cond::Union{Nothing, LLVM.Value}) = nothing)
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent

    stringv = string
    if stringv isa Tuple
        stringv = stringv[1]
    end

    site_job = exception_site_job()
    if site_job === nothing && !isa(stringv, LLVM.Value)
        stringv = globalstring_ptr!(B, stringv, "enz_exception")
    end

    ct = if site_job !== nothing
        # Only a constant message can be part of a throw site.
        reason = stringv isa String ? stringv : ""
        emit_exception_site!(site_job, B, Base.string(nameof(errty)), reason, orig)
    elseif is_device_triple(mod.triple)
        if string isa Tuple
            errty = errty.name.wrapper{Nothing, Nothing}
        end
        vt = LLVM.VoidType()
        ptr = convert(LLVMType, Ptr{Cvoid})

        exc, _ =
            get_function!(mod, "gpu_report_exception", LLVM.FunctionType(vt, [ptr]))

        stringv = coerce_ptr!(B, stringv, ptr)

        report = call!(B, exc.function_type, exc, [stringv])
        report.metadata[ERROR_TYPE_MD] = MDNode([MDString(String(nameof(errty)))])

        framefn, ft = get_function!(
            mod,
            "gpu_report_exception_frame",
            LLVM.FunctionType(vt, [LLVM.Int32Type(), ptr, ptr, LLVM.Int32Type()]),
        )

        if orig !== nothing
            bt = instruction_backtrace(orig)
            for (i, frame) in enumerate(bt)
                idx = ConstantInt(ft.parameters[1], i)
                func = globalstring_ptr!(B, String(frame.func), "di_func")
                func = coerce_ptr!(B, func, ptr)
                file = globalstring_ptr!(B, String(frame.file), "di_file")
                file = coerce_ptr!(B, file, ptr)
                line = ConstantInt(ft.parameters[4], frame.line)
                call!(B, ft, framefn, [idx, func, file, line])
            end
        end

        sigfn, sigft = get_function!(
            mod,
            "gpu_signal_exception",
            LLVM.FunctionType(vt, LLVM.LLVMType[]),
        )
        call!(B, sigft, sigfn)
        trap_ft = LLVM.FunctionType(LLVM.VoidType())
        trap = if haskey(mod.functions, "llvm.trap")
            mod.functions["llvm.trap"]
        else
            LLVM.Function(mod, "llvm.trap", trap_ft)
        end
        call!(B, trap_ft, trap)
    else
        fields = error_fields(B, string)
        if cond !== nothing
            emit_conditional_throw!(B, cond, errty, stringv, fields...)
        else
            err = emit_allocobj!(B, errty)
            store_error_fields!(B, err, stringv, fields...)
            emit_jl_throw!(
                B,
                addrspacecast!(B, err, LLVM.PointerType(LLVM.StructType(LLVMType[]), 12)),
            )
        end
    end

    # 2. Call error function and insert unreachable
    if cond === nothing
        push!(ct.function_attributes, EnumAttribute(:noreturn))
        if EnzymeMutabilityException != errty
            push!(ct.function_attributes, StringAttribute("enzyme_error"))
        end
    end
    # An error in a block that already ends in `unreachable` adds no new
    # unreachable path; see `strip_invariant_group_after_inserted_errors!`.
    if !isa(current_bb.terminator, LLVM.UnreachableInst)
        mark_inserted_error!(ct)
    end
    return ct
end

"""
    report_at_exception_sites!(job::CompilerJob, mod::LLVM.Module)

Report the errors that `emit_error` put into the device code `mod` the way the backend of `job`
expects. A backend that `uses_exception_sites` does not define `gpu_report_exception`,
`gpu_report_exception_frame` and `gpu_signal_exception`. Its device code passes the number of the
exception site to `gpu_exception_site`, and the host looks up the message.

`emit_error` does not know the job, so this runs after differentiation.
"""
function report_at_exception_sites!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    @static if isdefined(GPUCompiler, :uses_exception_sites)
        GPUCompiler.uses_exception_sites(job) || return nothing
        haskey(mod.functions, "gpu_report_exception") || return nothing
        for report in called_directly(mod.functions["gpu_report_exception"])
            type = get(report.metadata, ERROR_TYPE_MD, nothing)
            name = type === nothing ? "EnzymeError" : convert(String, type.operands[1]::MDString)
            message = something(GPUCompiler.constant_string(report.arguments[1]), "")
            LLVM.@dispose B = IRBuilder() begin
                position!(B, LLVM.before(report))
                GPUCompiler.emit_exception_site!(job, B, name, String(message), report)
            end
        end
        for name in ("gpu_report_exception", "gpu_report_exception_frame", "gpu_signal_exception")
            haskey(mod.functions, name) || continue
            f = mod.functions[name]
            isempty(f.blocks) || continue
            foreach(LLVM.erase!, called_directly(f))
            isempty(f.uses) && LLVM.erase!(f)
        end
    end
    return nothing
end

# Call-site attribute marking an error `emit_error` inserted into a block that
# would otherwise continue.
const INSERTED_ERROR_ATTR = "enzymejl_inserted_error"

function mark_inserted_error!(@nospecialize(call::LLVM.Value))
    LLVM.API.LLVMAddCallSiteAttribute(
        call,
        reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeFunctionIndex),
        StringAttribute(INSERTED_ERROR_ATTR),
    )
    return
end

function is_inserted_error(@nospecialize(inst::LLVM.Instruction))::Bool
    isa(inst, LLVM.CallInst) || return false
    attr = LLVM.API.LLVMGetCallSiteStringAttribute(
        inst,
        reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeFunctionIndex),
        INSERTED_ERROR_ATTR,
        length(INSERTED_ERROR_ATTR),
    )
    return attr != C_NULL
end
