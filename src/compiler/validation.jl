using LLVM
using ObjectFile
using Libdl

module FFI
    using LLVM
    import ...ProcessOnce, ...has_codegen
    module BLASSupport
        # TODO: LAPACK handling
        using LinearAlgebra
        using ObjectFile
        using Libdl
        const blas_handle = Ref{Ptr{Cvoid}}(C_NULL)
        function init!()
            blas_handle[] = Libdl.dlopen(BLAS.libblastrampoline)
            return nothing
        end
        function get_blas_symbols()
            symbols = BLAS.get_config().exported_symbols
            if BLAS.USE_BLAS64
                return map(Base.Fix2(*, "64_"), symbols)
            end
            return symbols
        end

        function lookup_blas_symbol(name::String)
            return Libdl.dlsym(blas_handle[], name; throw_error = false)
        end
    end

    const ptr_map = Dict{Ptr{Cvoid}, String}()

    function init!()
        BLASSupport.init!()
        empty!(ptr_map)
        known_names = (
            "jl_alloc_array_1d",
            "jl_alloc_array_2d",
            "jl_alloc_array_3d",
            "ijl_alloc_array_1d",
            "ijl_alloc_array_2d",
            "ijl_alloc_array_3d",
            "jl_new_array",
            "ijl_new_array",
            "jl_array_copy",
            "ijl_array_copy",
            "jl_alloc_string",
            "jl_in_threaded_region",
            "jl_enter_threaded_region",
            "jl_exit_threaded_region",
            "jl_set_task_tid",
            "jl_new_task",
            "malloc",
            "free",
            "realloc",
            "calloc",
            "memmove",
            "memcpy",
            "memset",
            "jl_array_grow_beg",
            "ijl_array_grow_beg",
            "jl_array_grow_end",
            "ijl_array_grow_end",
            "jl_array_grow_at",
            "ijl_array_grow_at",
            "jl_array_del_beg",
            "ijl_array_del_beg",
            "jl_array_del_end",
            "ijl_array_del_end",
            "jl_array_del_at",
            "ijl_array_del_at",
            "jl_array_ptr",
            "ijl_array_ptr",
            "jl_value_ptr",
            "jl_get_ptls_states",
            "jl_gc_add_finalizer_th",
            "jl_symbol_n",
            "jl_",
            "jl_object_id",
            "jl_reshape_array",
            "ijl_reshape_array",
            "jl_matching_methods",
            "ijl_matching_methods",
            "jl_array_sizehint",
            "ijl_array_sizehint",
            "jl_get_keyword_sorter",
            "ijl_get_keyword_sorter",
            "jl_ptr_to_array",
            "ijl_ptr_to_array",
            "jl_box_float32",
            "ijl_box_float32",
            "jl_box_float64",
            "ijl_box_float64",
            "jl_ptr_to_array_1d",
            "ijl_ptr_to_array_1d",
            "jl_eqtable_get",
            "ijl_eqtable_get",
            "jl_eqtable_put",
            "ijl_eqtable_put",
            "memcmp",
            "memchr",
            "jl_get_nth_field_checked",
            "ijl_get_nth_field_checked",
            "jl_stored_inline",
            "ijl_stored_inline",
            "jl_array_isassigned",
            "ijl_array_isassigned",
            "jl_array_ptr_copy",
            "ijl_array_ptr_copy",
            "jl_array_typetagdata",
            "ijl_array_typetagdata",
            "jl_idtable_rehash",
        )
        for name in known_names
            sym = LLVM.find_symbol(name)
            if sym == C_NULL
                continue
            end
            if haskey(ptr_map, sym)
                # On MacOS memcpy and memmove seem to collide?
                if name == "memcpy"
                    continue
                end
            end
            @assert !haskey(ptr_map, sym)
            ptr_map[sym] = name
        end
        for sym in BLASSupport.get_blas_symbols()
            ptr = BLASSupport.lookup_blas_symbol(sym)
            if ptr !== nothing
                if haskey(ptr_map, ptr)
                    if ptr_map[ptr] != sym
                        @warn "Duplicated symbol in ptr_map" ptr, sym, ptr_map[ptr]
                    end
                    continue
                end
                ptr_map[ptr] = sym
            end
        end
        return nothing
    end

    const init = ProcessOnce(init!)

    # `__init__` does not run while a system image is generated: the compiler fills the
    # tables on its first use then (`Compiler.ensure_compiler_init!`).
    @inline ensure_init!() = init()

    function __init__()
        has_codegen() && init()
        return nothing
    end

    function memoize!(ptr::Ptr{Cvoid}, fn::String)::String
        fn = get(ptr_map, ptr, fn)
        if haskey(ptr_map, ptr)
            @assert ptr_map[ptr] == fn
        end
        return fn
    end
end

import GPUCompiler: IRError, InvalidIRError

# Fetch the pointer recorded for later `restore_lookups` on `f`, if any.
function restoration_ptr(f::LLVM.Function)::Union{UInt, Nothing}
    for fattr in collect(f.function_attributes)
        if isa(fattr, LLVM.StringAttribute) && fattr.kind == "enzymejl_needs_restoration"
            return parse(UInt, fattr.value)
        end
    end
    return nothing
end

struct DlInfo
    fname::Ptr{Cchar}
    fbase::Ptr{Cvoid}
    sname::Ptr{Cchar}
    saddr::Ptr{Cvoid}
end

# `jl_lookup_code_address` reports the nearest preceding symbol for a C pointer, so on
# platforms with incomplete symbol info (notably Windows, where lookups only see DLL
# exports) two distinct pointers can be attributed to the same symbol name. Verify a
# reported name by asking the loader which module contains `ptr` and resolving `fn`
# within exactly that module; comparing the resulting address against `ptr` is
# alias-safe and independent of the nearest-symbol guess. The lookup is deliberately
# scoped to `ptr`'s own module: a process-wide search could find an unrelated library's
# copy of the symbol and misreport a correct name as wrong. Returns:
#   :match    — the name resolves to `ptr`
#   :mismatch — the name resolves to a different pointer, so it is the wrong name for `ptr`
#   :unknown  — the name could not be resolved
function resolve_symbol_name(fn::String, file::String, ptr::Ptr{Cvoid})::Symbol
    hnd, needsclose = open_containing_library(file, ptr)
    if hnd == C_NULL
        return :unknown
    end
    resolved = Libdl.dlsym(hnd, fn; throw_error = false)
    if needsclose
        Libdl.dlclose(hnd)
    end
    if resolved === nothing
        return :unknown
    end
    return resolved == ptr ? (:match) : (:mismatch)
end

# A handle of the library that contains `ptr`, or `C_NULL`, and whether the caller closes it.
function open_containing_library(file::String, ptr::Ptr{Cvoid})::Tuple{Ptr{Cvoid}, Bool}
    hnd = C_NULL
    needsclose = false
    @static if Sys.iswindows()
        # GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT
        href = Ref{Ptr{Cvoid}}(C_NULL)
        if ccall(
                :GetModuleHandleExW,
                stdcall,
                Cint,
                (UInt32, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
                UInt32(0x06),
                ptr,
                href,
            ) != 0
            hnd = href[]
        end
    else
        info = Ref(DlInfo(C_NULL, C_NULL, C_NULL, C_NULL))
        if ccall(:dladdr, Cint, (Ptr{Cvoid}, Ref{DlInfo}), ptr, info) != 0 &&
                info[].fname != C_NULL
            lib = Libdl.dlopen(
                unsafe_string(info[].fname),
                Libdl.RTLD_LAZY | Libdl.RTLD_NOLOAD;
                throw_error = false,
            )
            if lib !== nothing
                hnd = lib
                needsclose = true
            end
        end
    end
    if hnd == C_NULL && !isempty(file)
        # Fall back to the object `jl_lookup_code_address` reported (on Windows this is
        # the containing DLL; on Linux/macOS it is a source path, which fails to load).
        lib = Libdl.dlopen(file, Libdl.RTLD_LAZY | Libdl.RTLD_NOLOAD; throw_error = false)
        if lib !== nothing
            hnd = lib
            needsclose = true
        end
    end
    return hnd, needsclose
end

# C math functions of floating-point arguments that libEnzyme differentiates by their names.
# The names with the suffix `f` are those for `Float32`.
const C_MATH_FUNCTIONS = (
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil", "copysign",
    "cos", "cosh", "erf", "erfc", "exp", "exp10", "exp2", "expm1", "fabs", "fdim", "floor",
    "fmax", "fmin", "fmod", "hypot", "j0", "j1", "log", "log10", "log1p", "log2", "nearbyint",
    "pow", "remainder", "rint", "round", "sin", "sinh", "sqrt", "tan", "tanh", "trunc", "y0", "y1",
)
const C_MATH_NAMES = (C_MATH_FUNCTIONS..., map(Base.Fix2(*, "f"), C_MATH_FUNCTIONS)...)

# The name in `C_MATH_NAMES` of the function at `ptr`, or `fn` if it has none. glibc gives one
# function several names, such as `fmodf`, `fmodf32` and `__fmodf_finite`, of which `fn` can be
# any, and none at all to the implementation of `sin` that it selects for the processor.
function c_math_name(fn::String, file::String, ptr::Ptr{Cvoid})::String
    fn in C_MATH_NAMES && return fn
    hnd, needsclose = open_containing_library(file, ptr)
    hnd == C_NULL && return fn
    for name in C_MATH_NAMES
        if Libdl.dlsym(hnd, name; throw_error = false) == ptr
            fn = name
            break
        end
    end
    needsclose && Libdl.dlclose(hnd)
    return fn
end

"""
    restore_native_invokes!(mod::LLVM.Module)

Bind the declarations of natively called functions in `mod` to their entry
addresses. `restore_lookups(mod; native_invokes = false)` skips them, so that
the module can still be differentiated again while they are symbolic.
"""
function restore_native_invokes!(mod::LLVM.Module)::Nothing
    T_size_t = convert(LLVM.LLVMType, Int)
    for f in mod.functions
        haskey(f.function_attributes, "enzymejl_native_invoke") || continue
        for fattr in collect(f.function_attributes)
            if isa(fattr, LLVM.StringAttribute) && fattr.kind == "enzymejl_needs_restoration"
                v = parse(UInt, fattr.value)
                replace_uses!(
                    f,
                    const_inttoptr(ConstantInt(T_size_t, convert(UInt, v)), f.value_type),
                )
            end
        end
    end
    return nothing
end

function restore_lookups(mod::LLVM.Module; native_invokes::Bool = true)::Nothing
    T_size_t = convert(LLVM.LLVMType, Int)
    for f in mod.functions
        nm = f.name
        if nm == "malloc" || nm == "free" || nm == "realloc" || nm == "calloc"
            continue
        end
        if !native_invokes && haskey(f.function_attributes, "enzymejl_native_invoke")
            continue
        end
        for fattr in collect(f.function_attributes)
            if isa(fattr, LLVM.StringAttribute)
                if fattr.kind == "enzymejl_needs_restoration"
                    v = parse(UInt, fattr.value)
                    replace_uses!(
                        f,
                        const_inttoptr(ConstantInt(T_size_t, convert(UInt, v)), f.value_type),
                    )
                end
            end
        end
    end
    for (v, k) in FFI.ptr_map
        if haskey(mod.functions, k)
            f = mod.functions[k]

            if k == "malloc" || k == "free" || k == "realloc" || k == "calloc"
                if VERSION < v"1.11" || !Sys.iswindows()
                    continue
                end
                # On windows we explicitly normalize all malloc/free calls to be the same,
                # to ensure compatibility with calls to Libc.malloc/free from Julia
                # Windows throws an error if an malloc/free pair come from different allocators
                # and apparently the default malloc/free names are distinct from Libc.malloc
                # Since julia-side functions may need to manage tape memory (like in threading),
                # we adjust to that allocator.
                repname = "ejlstr\$$k\$msvcrt"

                attrs = LLVM.Attribute[StringAttribute("enzyme_math", k)]
                repf, _ = get_function!(mod, repname, f.function_type, attrs)

                replace_uses!(
                    f,
                    repf,
                )
                eraseInst(mod, f)
            else
                replace_uses!(
                    f,
                    const_inttoptr(ConstantInt(T_size_t, convert(UInt, v)), f.value_type),
                )
                eraseInst(mod, f)
            end
        end
    end
    return
end

# The C functions that allocate and free memory, each with the number of its pointer parameter
# (0 if it has none).
const C_ALLOCATION_FUNCTIONS = (("malloc", 0), ("calloc", 0), ("realloc", 1), ("free", 1))

# `ft`, the type of such a function or of a call of one, with a pointer for each integer that
# stands for one.
function pointer_allocation_type(ft::LLVM.FunctionType, ptr8::LLVM.PointerType, param::Int)::LLVM.FunctionType
    params = collect(LLVM.LLVMType, ft.parameters)
    if 0 < param <= length(params) && params[param] isa LLVM.IntegerType
        params[param] = ptr8
    end
    rt = ft.return_type
    return LLVM.FunctionType(rt isa LLVM.IntegerType ? ptr8 : rt, params)
end

# The calls of `f`, those through a cast of it included: with typed pointers, a call of another
# type than the one `f` is declared with goes through one.
function calls_through_casts(f::LLVM.Function)::Vector{LLVM.CallInst}
    calls = LLVM.CallInst[]
    todo = LLVM.Value[f]
    while !isempty(todo)
        called = pop!(todo)
        for use in called.uses
            user = use.user
            if user isa LLVM.CallInst
                user.called_operand == called && push!(calls, user)
            elseif user isa LLVM.ConstantExpr && user.opcode == LLVM.API.LLVMBitCast
                push!(todo, user)
            end
        end
    end
    return calls
end

# A new call before `call` that calls `called`, a function of type `ft` or a cast of one, with
# `args`, and is like `call` otherwise. An argument of another type than before loses its attributes.
function call_with!(
        B::IRBuilder, call::LLVM.CallInst, ft::LLVM.FunctionType, called::LLVM.Value, args::Vector{LLVM.Value},
    )::LLVM.CallInst
    new = call!(B, ft, called, args, collect(call.operand_bundles))
    append!(new.function_attributes, call.function_attributes)
    before = call.arguments
    for i in eachindex(args)
        args[i].value_type == before[i].value_type || continue
        append!(new.argument_attributes[i], call.argument_attributes[i])
    end
    API.EnzymeCopyMetadata(new, call)
    new.callconv = call.callconv
    return new
end

function pass_allocation_pointers!(B::IRBuilder, call::LLVM.CallInst, f::LLVM.Function, ptr8::LLVM.PointerType, param::Int)::Nothing
    ft = call.called_type
    nft = pointer_allocation_type(ft, ptr8, param)
    nft == ft && return nothing
    position!(B, LLVM.before(call))
    args = collect(LLVM.Value, call.arguments)
    if 0 < param <= length(args) && args[param].value_type isa LLVM.IntegerType
        args[param] = inttoptr!(B, args[param], ptr8)
    end
    called = f.function_type == nft ? f : const_pointercast(f, LLVM.PointerType(nft))
    new = call_with!(B, call, nft, called, args)
    rt = ft.return_type
    if nft.return_type != rt
        replace_uses!(call, ptrtoint!(B, new, rt))
    elseif !(rt isa LLVM.VoidType)
        append!(new.return_attributes, call.return_attributes)
        replace_uses!(call, new)
    end
    erase!(call)
    return nothing
end

"""
    pass_allocation_pointers!(mod)

Make every call of `malloc`, `calloc`, `realloc` and `free` return and take pointers.

Before Julia 1.12 a `Ptr` is an integer in a `ccall`: `Libc.malloc` returns an `i64`, which
`Libc.free` takes. libEnzyme knows these functions by name. It types what they return as a
pointer and an integer argument of `free` as an integer, so memory that was allocated and freed
in one function had two types (`IllegalTypeAnalysisException`), and it aborted the process where
it replaces a `realloc` that returns an integer.
"""
function pass_allocation_pointers!(mod::LLVM.Module)::Nothing
    ptr8 = LLVM.PointerType(LLVM.IntType(8))
    @dispose B = IRBuilder() begin
        for (name, param) in C_ALLOCATION_FUNCTIONS
            haskey(mod.functions, name) || continue
            f = mod.functions[name]
            isempty(f.blocks) || continue
            calls = calls_through_casts(f)
            ft = f.function_type
            nft = pointer_allocation_type(ft, ptr8, param)
            declared = f
            if nft != ft
                f.name = ""
                declared = LLVM.Function(mod, name, nft)
                append!(declared.function_attributes, collect(f.function_attributes))
            end
            for call in calls
                pass_allocation_pointers!(B, call, declared, ptr8, param)
            end
            if nft != ft
                replace_uses!(f, const_pointercast(declared, f.value_type))
                eraseInst(mod, f)
            end
        end
    end
    return nothing
end

function pass_declared_pointers!(B::IRBuilder, call::LLVM.CallInst, f::LLVM.Function)::Nothing
    ft, declared = call.called_type, f.function_type
    (ft != declared && ft.return_type == declared.return_type) || return nothing
    (LLVM.isvararg(ft) || LLVM.isvararg(declared)) && return nothing
    params = collect(LLVM.LLVMType, declared.parameters)
    args = collect(LLVM.Value, call.arguments)
    length(args) == length(params) || return nothing
    for (arg, param) in zip(args, params)
        arg.value_type == param && continue
        (arg.value_type isa LLVM.IntegerType && param isa LLVM.PointerType) || return nothing
    end
    position!(B, LLVM.before(call))
    for (i, param) in enumerate(params)
        args[i].value_type == param || (args[i] = inttoptr!(B, args[i], param))
    end
    new = call_with!(B, call, declared, f, args)
    if !(ft.return_type isa LLVM.VoidType)
        append!(new.return_attributes, call.return_attributes)
        replace_uses!(call, new)
    end
    erase!(call)
    return nothing
end

"""
    pass_declared_pointers!(mod)

Make every call that passes an integer where the function it calls is declared with a pointer pass
that pointer.

Before Julia 1.12 a `Ptr` is an integer in a `ccall`. libEnzyme declares a BLAS routine it knows
with pointers instead (`EnzymeAttributeKnownFunctions`) and says that the routine only accesses
memory through them. LLVM takes a call that passes integers to access no memory then. It merged
two calls of `dot` on an array that the function changes in between.
"""
function pass_declared_pointers!(mod::LLVM.Module)::Nothing
    @dispose B = IRBuilder() begin
        for f in collect(mod.functions)
            isempty(f.blocks) || continue
            for call in calls_through_casts(f)
                pass_declared_pointers!(B, call, f)
            end
        end
    end
    return nothing
end

function check_ir(interp, @nospecialize(job::CompilerJob), mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    errors = check_ir!(interp, job, IRError[], mod, enzyme_ctx)
    pass_allocation_pointers!(mod)
    if !isempty(errors)
        # Comparing errors compares values of any type, which a package that adds `isequal`
        # (CategoricalArrays) invalidates. Only a failing compilation needs the call.
        Base.inferencebarrier(unique!)(errors)
        throw(InvalidIRError(job, errors))
    end
    return
end

"""
    PLTGot

What the got of a PLT stub (`jlplt_<name>_<n>_got`) resolves to, read out of the stub before
`check_ir!` walks any function (see [`plt_gots`](@ref)): `lib` and `sym`, what the stub looks
up (`lib` a library name or handle, or `nothing` for a function of Julia's runtime, called by
name). Only that is read ahead: it is what walking the stub folds away. The stub itself and the
global it stores the address to are read where the got is rewritten, as rewriting another got
may have deleted a global they share.
"""
struct PLTGot
    lib::Union{String, Ptr{Cvoid}, Nothing}
    sym::String
end

"""
    plt_gots(mod)::Dict{String, PLTGot}

What every PLT got of `mod` resolves to, keyed by the name of the got. Rewriting a load of a
got reads the library and symbol out of the `ijl_load_and_lookup` call in its stub, and walking
the stub folds that call away; reading them all before the walk makes the order in which
`check_ir!` walks the functions irrelevant (GPUCompiler 1.x happens to list stubs after their
users, 2.x before).
"""
function plt_gots(mod::LLVM.Module)::Dict{String, PLTGot}
    gots = Dict{String, PLTGot}()
    for fn_got in mod.globals
        match_ = match(r"^jlplt_(.*)_\d+_got$", fn_got.name)
        match_ === nothing && continue
        init = fn_got.initializer
        init === nothing && continue
        initfn, _ = get_base_and_offset(init; offsetAllowed = false, inttoptr = false)
        # A got resolved before has a null initializer.
        isa(initfn, LLVM.Function) || continue
        gots[fn_got.name] = plt_got(fn_got, String(match_[1]), initfn)
    end
    return gots
end

# The global the PLT stub `initfn` stores the address of the symbol to.
function plt_stub_store(mod::LLVM.Module, initfn::LLVM.Function)::LLVM.GlobalVariable
    loadfn = first((first(initfn.blocks)).instructions)::LLVM.LoadInst
    opv = loadfn.operands[1]
    if !isa(opv, LLVM.GlobalVariable)
        for iv in (last(initfn.blocks)).instructions
            if !(iv isa LLVM.StoreInst)
                continue
            end
            gv = iv.operands[2]
            if !(gv isa LLVM.GlobalVariable)
                continue
            end
            opv = gv
            break
        end
    end
    if !isa(opv, LLVM.GlobalVariable)
        msg = sprint() do io::IO
            println(io, "Enzyme internal error unsupported got(load)")
            println(io, "mod=", string(mod))
            println(io, "initfn=", string(initfn))
            println(io, "loadfn=", string(loadfn))
            println(io, "opv=", string(opv))
        end
        throw(AssertionError(msg))
    end
    return opv::LLVM.GlobalVariable
end

function plt_got(fn_got::LLVM.GlobalVariable, fname::String, initfn::LLVM.Function)::PLTGot
    if startswith(fname, "jl_") || startswith(fname, "ijl_") || startswith(fname, "_j_")
        return PLTGot(nothing, fname)
    end

    found = nothing
    for lbb in initfn.blocks
        # iteration looks up the next instruction first, so `linst` can be erased
        for linst in lbb.instructions
            if !isa(linst, LLVM.CallInst)
                continue
            end
            cv = linst.called_operand
            if !isa(cv, LLVM.Function)
                continue
            end
            if cv.name == "ijl_load_and_lookup"
                found = linst
                break
            end
        end
    end
    if found === nothing
        msg = sprint() do io::IO
            println(io, "Enzyme internal error unsupported got")
            println(io, "fname=", fname)
            println(io, "fn_got=", fn_got)
            println(io, "init=", string(initfn))
        end
        throw(AssertionError(msg))
    end

    legal1, arg1 = abs_cstring(found.operands[1])
    if !legal1
        arg1, _ = get_base_and_offset(found.operands[1]; offsetAllowed = false, inttoptr = true)
        if isa(arg1, LLVM.PointerNull)
            arg1 = LLVM.ConstantInt(0)
        elseif !isa(arg1, LLVM.ConstantInt)
            msg = sprint() do io::IO
                println(io, "Enzyme internal error unsupported got(arg1)")
                println(io, "fname=", fname)
                println(io, "fn_got=", fn_got)
                println(io, "init=", string(initfn))
                println(io, "found=", string(found))
                println(io, "arg1=", string(arg1))
            end
            throw(AssertionError(msg))
        end
        arg1 = reinterpret(Ptr{Cvoid}, convert(UInt, arg1))
    end

    legal2, sym = abs_cstring(found.operands[2])
    if !legal2
        msg = sprint() do io::IO
            println(io, "Enzyme internal error unsupported got(fname)")
            println(io, "fname=", fname)
            println(io, "fn_got=", fn_got)
            println(io, "init=", string(initfn))
            println(io, "found=", string(found))
            println(io, "fname=", string(found.operands[2]))
        end
        throw(AssertionError(msg))
    end
    return PLTGot(arg1, sym)
end

"""
    looked_up_by_plain_name(lib::Ptr{Cvoid})::Bool

Whether a PLT stub that looks its symbol up in `lib` (a `PLTGot` whose library is a handle) finds
the function its plain name resolves to where a derivative is linked: `lib` is libjulia-internal
(Julia's `JL_LIBJULIA_INTERNAL_DL_LIBNAME`, 3), or no library at all, which Julia looks up in the
process's global scope (`jl_RTLD_DEFAULT_handle`), as the JIT does a plain name. A `ccall` without
a library gets the latter since Julia 1.13: its `jl_dlfind` no longer counts a function of a
library libjulia-internal depends on, such as libc's `memchr`, as one of libjulia-internal's own,
where Julia 1.10 and 1.12 gave the former. The plain name is also what libEnzyme knows such a
function by; under any other name it is an unknown declaration that it cannot differentiate.
"""
function looked_up_by_plain_name(lib::Ptr{Cvoid})::Bool
    return lib == C_NULL || lib == reinterpret(Ptr{Cvoid}, UInt(0x03))
end

function check_ir!(interp, @nospecialize(job::CompilerJob), errors::Vector{IRError}, mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    imported = Set(String[])
    if haskey(mod.functions, "malloc")
        f = mod.functions["malloc"]
        f.name = ""
        ptr8 = LLVM.PointerType(LLVM.IntType(8))

        prev_ft = f.function_type

        mfn = LLVM.Function(mod, "malloc", LLVM.FunctionType(ptr8, prev_ft.parameters))
        replace_uses!(f, const_pointercast(mfn, f.value_type))
        eraseInst(mod, f)
    end
    Compiler.rewrite_ccalls!(mod)

    del = LLVM.Function[]
    gots = plt_gots(mod)
    for f in collect(mod.functions)
        if in(f, del)
            continue
        end
        check_ir!(interp, job, errors, imported, f, del, mod, gots, enzyme_ctx)
    end
    for d in del
        erase!(d)
    end

    del = LLVM.Function[]
    gots = plt_gots(mod)
    for f in collect(mod.functions)
        if in(f, del)
            continue
        end
        check_ir!(interp, job, errors, imported, f, del, mod, gots, enzyme_ctx)
    end
    for d in del
        erase!(d)
    end

    return errors
end

function is_const_binding(addr::UInt)
    addr == 0 && return false
    tag = Base.unsafe_load(Base.reinterpret(Ptr{UInt}, addr - sizeof(UInt))) & ~UInt(15)
    tag == UInt(Base.pointer_from_objref(Core.Binding)) || return false
    b = Base.unsafe_pointer_to_objref(Base.reinterpret(Ptr{Cvoid}, addr))::Core.Binding
    gr = b.globalref
    return isconst(gr.mod, gr.name)
end

"""
    slot_object_address(gv, enzyme_ctx) -> Union{LLVM.Value, Nothing}

The address of the object the `julia.constgv` slot `gv` holds, as a constant, or `nothing` if
it is not known. It is only read from at compile time, never written into the IR: what a fold
inserts is a named global for the object, which the JIT or GPUCompiler resolves.
"""
function slot_object_address(gv::LLVM.GlobalVariable, enzyme_ctx::EnzymeContext)::Union{LLVM.Value, Nothing}
    # The address is the one `resolve_slots!` writes into the slot: GPUCompiler 2.x reports the
    # value of a slot as it was emitted, and its address as that of the instance it roots, which
    # for an immutable value may be another, egal one.
    ptr = slot_address(enzyme_ctx, gv.name)
    ptr === nothing || return LLVM.ConstantInt(reinterpret(UInt, ptr))
    init = gv.initializer
    init === nothing && return nothing
    return get_base_and_offset(init; offsetAllowed = false, inttoptr = true)[1]
end

# Fold a load of a constant Julia value into a global named after the value, the slots it may
# load through being those of the compilation `enzyme_ctx`.
function try_replace_constant_load!(@nospecialize(inst::LLVM.Instruction), enzyme_ctx::EnzymeContext; check_mutability::Bool = true, do_replace::Bool = true)::LLVM.Value
    if !(isa(inst.value_type, LLVM.PointerType) && inst.value_type.addrspace == Tracked)
        return inst
    end
    inst0, _ = get_base_and_offset(inst; offsetAllowed = false, inttoptr = true)
    if !(isa(inst0, LLVM.LoadInst) && inst0.operands[1].value_type.addrspace == 0)
        return inst
    end
    addr = inst0.operands[1]
    addr, off = get_base_and_offset(addr; offsetAllowed = true, inttoptr = true)
    gname = nothing
    load1 = false
    originally_tracked = false
    originally_tracked_load = false
    if isa(addr, LLVM.GlobalVariable) && (haskey(addr.metadata, "julia.constgv") || !check_mutability)
        paddr = addr
        addr = slot_object_address(paddr, enzyme_ctx)
        addr === nothing && return inst
        gname = paddr.name * "\$false"
        originally_tracked = true
    elseif isa(addr, LLVM.LoadInst)
        paddr = addr.operands[1]
        if isa(paddr, LLVM.GlobalVariable) && (haskey(paddr.metadata, "julia.constgv") || !check_mutability)
            addr = slot_object_address(paddr, enzyme_ctx)
            addr === nothing && return inst
            gname = paddr.name * "\$true"
            originally_tracked = true
            load1 = true
            originally_tracked_load = true
        end
    elseif isa(addr, LLVM.ConstantInt)
        # On 1.10 reads from a `jl_binding_t*` are literal pointer loads. Fold them only for a `const` binding.
        if check_mutability && !(off == 0 && is_const_binding(convert(UInt, addr)))
            return inst
        end
        gname = "jl_binding\$true"
        load1 = true
    end

    if isa(addr, LLVM.ConstantInt)
        if check_mutability && originally_tracked
            ptr0 = Base.reinterpret(Ptr{Ptr{Cvoid}}, convert(UInt, addr))
            obj0 = Base.unsafe_pointer_to_objref(ptr0)
            if obj0 === nothing
                return inst
            end

            # If we are loading from the object, or there is not expected to already be
            # one level of indirection [e.g. binding], we are actually loading from within
            # the global object itself.
            if originally_tracked_load || !isa(obj0, Core.Binding)
                # If mutable object the inner object may not be the same at runtime
                if isstructtype(Core.Typeof(obj0)) && ismutable(obj0) && nameof(Core.Typeof(obj0)) !== :GenericMemory
                    return inst
                end
            end
        end

        initaddr = convert(UInt, addr) + off
        ptr = Base.reinterpret(Ptr{Ptr{Cvoid}}, initaddr)
        if load1
            ptr = Base.unsafe_load(ptr, :unordered)
            if ptr == C_NULL
                return inst
            end
        end
        obj = Base.unsafe_pointer_to_objref(ptr)
        if obj === nothing
            return inst
        end

        obj0 = obj

        # TODO we can use this to make it properly relocatable
        if isa(obj, Core.Binding)
            obj = obj.value
            if gname === nothing
                obj0 = obj
            end
        end

        newf = @dispose b = IRBuilder() begin
            position!(b, LLVM.before(inst))
            unsafe_to_llvm(b, obj0; insert_name_if_not_exists = gname, enzyme_ctx)
        end
        if do_replace
            replace_uses!(inst, newf)
            erase!(inst)
        end
        return newf
    end
    return inst
end

function check_ir!(interp, @nospecialize(job::CompilerJob), errors::Vector{IRError}, imported::Set{String}, f::LLVM.Function, deletedfns::Vector{LLVM.Function}, mod::LLVM.Module, gots::Dict{String, PLTGot}, enzyme_ctx::EnzymeContext)
    calls = LLVM.CallInst[]
    isInline = API.EnzymeGetCLBool(cglobal((:EnzymeInline, API.libEnzyme))) != 0
    mod = f.parent
    for bb in f.blocks
        # iteration looks up the next instruction first, so `inst` can be erased
        for inst in bb.instructions

            if try_replace_constant_load!(inst, enzyme_ctx; check_mutability = true, do_replace = true) != inst
                continue
            end
            if isa(inst, LLVM.CallInst)
                push!(calls, inst)
                # remove illegal invariant.load and jtbaa_const invariants
            elseif isa(inst, LLVM.LoadInst)
                fn_got, _ = get_base_and_offset(inst.operands[1]; offsetAllowed = false, inttoptr = false)
                fname = String(fn_got.name)
                match_ = match(r"^jlplt_(.*)_\d+_got$", fname)

                if match_ !== nothing
                    fname = String(match_[1])
                    FT = nothing
                    todo = LLVM.Instruction[inst]
                    while length(todo) != 0
                        v = pop!(todo)
                        for u in v.users
                            if isa(u, LLVM.CallInst)
                                FT = u.called_type
                                break
                            end
                            if isa(u, LLVM.BitCastInst)
                                push!(todo, u)
                                continue
                            end
                        end
                        if FT !== nothing
                            break
                        end
                    end
                    @assert FT !== nothing
                    got = get(gots, fn_got.name, nothing)
                    if got !== nothing
                        initfn, _ = get_base_and_offset(fn_got.initializer; offsetAllowed = false, inttoptr = false)
                        opv = plt_stub_store(mod, initfn)
                        if got.lib === nothing
                            newf, _ = get_function!(mod, got.sym, FT)
                        else
                            arg1 = got.lib
                            fname = got.sym
                            newf = nothing
                            if arg1 isa AbstractString
                                found, newf = try_import_llvmbc(mod, arg1, fname, imported)
                            end
                            if newf isa Nothing
                                fused_name = if arg1 isa AbstractString
                                    "ejlstr\$$fname\$$arg1"
                                else
                                    if looked_up_by_plain_name(arg1)
                                        fname
                                    else
                                        arg1 = reinterpret(UInt, arg1)
                                        "ejlptr\$$fname\$$arg1"
                                    end
                                end

                                newf, _ = get_function!(mod, fused_name, FT)

                                while isa(newf, LLVM.ConstantExpr)
                                    newf = newf.operands[1]
                                end
                                push!(newf.function_attributes, StringAttribute("enzyme_math", fname))
                                push!(newf.function_attributes, StringAttribute(PRESERVEPRIMAL_ATTR_KIND, "*"))
                                # TODO we can make this relocatable if desired by having restore lookups re-create this got initializer/etc
                                # metadata(newf)["enzymejl_flib"] = flib
                                # metadata(newf)["enzymejl_flib"] = flib
                            end
                        end

                        if newf.value_type != inst.value_type
                            newf = const_pointercast(newf, inst.value_type)
                        end
                        replace_uses!(inst, newf)
                        erase!(inst)

                        baduse = false
                        for u in fn_got.users
                            if isa(u, LLVM.StoreInst)
                                continue
                            end
                            baduse = true
                        end

                        if !baduse
                            opv_is_got = opv == fn_got

                            push!(deletedfns, initfn)
                            fn_got.initializer = LLVM.null(fn_got.initializer.value_type)
                            replace_uses!(opv, LLVM.null(opv.value_type))
                            erase!(opv)
                            if !opv_is_got
                                replace_uses!(fn_got, LLVM.null(fn_got.value_type))
                                erase!(fn_got)
                            end
                        end
                    end

                elseif isInline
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
        end
    end

    while length(calls) > 0
        inst = pop!(calls)
        check_ir!(interp, job, errors, imported, inst, calls, mod, enzyme_ctx)
    end

    return errors
end

const libjulia = Ref{Ptr{Cvoid}}(C_NULL)

# List of methods to location of arg which is the mi/function, then start of args
const generic_method_offsets = Dict{String, Tuple{Int, Int}}(
    (
        "jl_f__apply_latest" => (2, 3),
        "ijl_f__apply_latest" => (2, 3),
        "jl_f__call_latest" => (2, 3),
        "ijl_f__call_latest" => (2, 3),
        "jl_f_invokelatest" => (2, 3),
        "ijl_f_invokelatest" => (2, 3),
        "jl_f_invoke_in_world" => (3, 4),
        "ijl_f_invoke_in_world" => (3, 4),
        "jl_f__call_in_world" => (3, 4),
        "ijl_f__call_in_world" => (3, 4),
        "jl_f_invoke" => (2, 3),
        "jl_invoke" => (1, 3),
        "jl_apply_generic" => (1, 2),
        "ijl_f_invoke" => (2, 3),
        "ijl_invoke" => (1, 3),
        "ijl_apply_generic" => (1, 2),
    )
)

@inline function is_inactive(@nospecialize(tys::Union{Vector{Union{Type, Core.TypeofVararg}}, Core.SimpleVector}), world::UInt, @nospecialize(mt))
    specTypes = Interpreter.simplify_kw(Tuple{tys...})
    if Enzyme.has_method(Tuple{typeof(EnzymeRules.inactive), tys...}, world, mt)
        return true
    end
    if Enzyme.has_method(Tuple{typeof(EnzymeRules.inactive_noinl), tys...}, world, mt)
        return true
    end
    # TODO if we can deduce the return type is inactive, and arg types inactive, we can mark inactive in total
    @static if false
        if !Enzyme.Compiler.no_type_setting(specTypes; world)
            any_active = false
            for ty in tys
                if !guaranteed_const_nongen(ty, world)
                    any_active = true
                    break
                end
            end
        end
    end

    return false
end

const DebugLTO = Ref(false)

# Recover the function type used to call the result of an `ijl_lazy_load_and_lookup`.
# The looked-up pointer reaches the indirect call directly, through a cache slot
# (`store`/`load`, possibly via a global), and/or through phi/cast nodes. Walk that
# transitive closure to find the call. Returns the LLVM function type or `nothing`.
function lazy_lookup_callee_type(inst::LLVM.Instruction)
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[inst]
    while !isempty(worklist)
        v = pop!(worklist)
        v in seen && continue
        push!(seen, v)
        for u in v.uses
            user = u.user
            if isa(user, LLVM.CallInst)
                if user.called_operand == v
                    return user.called_type
                end
            elseif isa(user, LLVM.PHIInst) ||
                    isa(user, LLVM.BitCastInst) ||
                    isa(user, LLVM.AddrSpaceCastInst)
                push!(worklist, user)
            elseif isa(user, LLVM.StoreInst) &&
                    user.operands[1] == v
                ptr = user.operands[2]
                for u2 in ptr.uses
                    ld = u2.user
                    isa(ld, LLVM.LoadInst) && push!(worklist, ld)
                end
            end
        end
    end
    return nothing
end

"""
    lazy_lookup_cached(inst) -> Bool

Whether the code around the lazy symbol lookup `inst` resolves its library only once: Julia 1.10
and 1.12 store the pointer found in a slot of the call site (`libname_<function>_<n>`) and call
through that slot from then on, so a later change of the library is not observed. Julia 1.13
looks a non-constant library up at every call and keeps no such slot.
"""
function lazy_lookup_cached(inst::LLVM.CallInst)::Bool
    for u in inst.uses
        st = u.user
        isa(st, LLVM.StoreInst) || continue
        LLVM.Value(LLVM.API.LLVMGetOperand(st, 0)) == inst || continue
        isa(LLVM.Value(LLVM.API.LLVMGetOperand(st, 1)), LLVM.GlobalVariable) && return true
    end
    return false
end

function read_ccall_global(ref::GlobalRef, mutable_ok::Bool)
    isdefined(ref.mod, ref.name) || return nothing
    (mutable_ok || isconst(ref.mod, ref.name)) || return nothing
    return Some{Any}(getglobal(ref.mod, ref.name))
end

# The compiler can predate the module that supplies a ccall library or symbol.
# Check and read the binding together in the differentiated code's world. Even
# outside a generator, use the pure context so Julia 1.12 treats a constant
# defined only in a later world as undefined instead of backdating its value.
function ccall_global_value(ctx::EnzymeContext, ref::GlobalRef, mutable_ok::Bool)
    @static if isdefined(Base, :lookup_binding_partition)
        value = Core._call_in_world_total(ctx.world, read_ccall_global, ref, mutable_ok)::Union{Some{Any}, Nothing}
        value === nothing || push!(ctx.edges, convert(Core.Binding, ref))
        return value
    else
        return read_ccall_global(ref, mutable_ok)
    end
end

"""
    library_global_value(lib, enzyme_ctx, mutable_ok, reads) -> Union{Some{Any}, Nothing}

The value of the module global that `lib`, the library operand of a lazy symbol lookup, reads at
run time; `nothing` if `lib` is not such a read, or its value may not be taken when the
derivative is compiled.

Julia resolves the library of `ccall((:f, lib), ...)` itself where it can evaluate `lib` while
compiling. Two spellings reach the lookup as a run-time read of a global instead:

- Julia 1.12 keeps a module-qualified library (`Mod.lib`, `Outer.Inner.lib`) as an uninferred
  expression inside the `foreigncall`, so it runs as a dynamic call of `getproperty(Mod, :lib)`,
  one call per dot, although the binding is `const`.
- Julia 1.12 and 1.13 read a non-constant global through its binding
  (`jl_get_binding_value_seqcst`).

A `const` binding has one value in the world being compiled. The value of a non-constant global is
taken only where the code itself resolves the library once (`mutable_ok`, see
[`lazy_lookup_cached`](@ref)), as it already is for the plain binding load Julia 1.10 emits.
Every call read through is added to `reads`, the innermost first.
"""
function library_global_value(@nospecialize(lib::LLVM.Value), enzyme_ctx::EnzymeContext, mutable_ok::Bool, reads::Vector{LLVM.CallInst})::Union{Some{Any}, Nothing}
    isa(lib, LLVM.CallInst) || return nothing
    fn = lib.called_operand
    isa(fn, LLVM.Function) || return nothing
    nm = fn.name
    ops = lib.arguments
    mod = nothing
    name = nothing
    if nm == "julia.call" && length(ops) == 4
        callee = ops[1]
        isa(callee, LLVM.Function) || return nothing
        cname = callee.name
        (cname == "jl_apply_generic" || cname == "ijl_apply_generic") || return nothing
        legal, f = absint(ops[2], enzyme_ctx)
        (legal && unbind(f) === Base.getproperty) || return nothing
        legal, name = absint(ops[4], enzyme_ctx)
        legal || return nothing
        name = unbind(name)
        legal, mod = absint(ops[3], enzyme_ctx)
        if legal
            mod = unbind(mod)
        else
            # `Outer.Inner.lib`: the module is itself read from a global, which must be constant.
            outer = library_global_value(ops[3], enzyme_ctx, false, reads)
            outer === nothing && return nothing
            mod = something(outer)
        end
    elseif (nm == "jl_get_binding_value_seqcst" || nm == "ijl_get_binding_value_seqcst") && length(ops) == 1
        legal, binding = absint(ops[1], enzyme_ctx, false, true)
        (legal && isa(binding, Core.Binding)) || return nothing
        mod = binding.globalref.mod
        name = binding.globalref.name
    else
        return nothing
    end
    (isa(mod, Module) && isa(name, Symbol)) || return nothing
    value = ccall_global_value(enzyme_ctx, GlobalRef(mod, name), mutable_ok)
    value === nothing && return nothing
    push!(reads, lib)
    return value
end

# Erase the reads of module globals that `library_global_value` saw through, once the lookup
# they fed is gone: nothing uses them, and reading a defined global has no effect. `calls` is
# the worklist of `check_ir!`, which must not keep an erased instruction.
function erase_library_reads!(reads::Vector{LLVM.CallInst}, calls::Vector{LLVM.CallInst})
    # The outermost read comes last and holds the only use of the one before it.
    for read in Iterators.reverse(reads)
        isempty(read.uses) || continue
        filter!(!=(read), calls)
        erase!(read)
    end
    return nothing
end

# The name of the function that stands for the symbol `fname` behind the call-site slot `slot`.
runtime_lookup_stub_name(slot::LLVM.GlobalVariable, fname::String) = "ejlrt\$" * fname * "\$" * slot.name

"""
    runtime_lookup_stub!(mod, slot, address_type, fname, FT, cc) -> LLVM.Function

The function that stands for the native symbol `fname` behind the call-site slot `slot`: its
body loads the address the lazy lookup stored there and calls it with its own arguments, in the
calling convention `cc`. It carries the symbol's name (`enzyme_math`), is not inlined before
differentiation, and keeps its signature.
"""
function runtime_lookup_stub!(mod::LLVM.Module, slot::LLVM.GlobalVariable, address_type::LLVM.LLVMType, fname::String, FT::LLVM.FunctionType, cc)::LLVM.Function
    name = runtime_lookup_stub_name(slot, fname)
    funcs = mod.functions
    haskey(funcs, name) && return funcs[name]
    stub = LLVM.Function(mod, name, FT)
    stub.linkage = LLVM.Linkage.Internal
    stub.callconv = cc
    attributes = stub.function_attributes
    push!(attributes, StringAttribute("enzyme_math", fname))
    push!(attributes, StringAttribute(PRESERVEPRIMAL_ATTR_KIND, "*"))
    push!(attributes, EnumAttribute(:noinline))
    builder = IRBuilder()
    position!(builder, LLVM.at_end(BasicBlock(stub, "entry")))
    # Imported call sites can store their pointer in a rooted Julia value. The
    # lookup determines the loaded type even if the slot has an opaque body.
    location = bitcast!(builder, slot, LLVM.PointerType(address_type, slot.value_type.addrspace))
    address = load!(builder, address_type, location)
    address.ordering = LLVM.AtomicOrdering.Unordered
    callee = address
    T_callee = LLVM.PointerType(FT)
    if callee.value_type != T_callee
        callee = bitcast!(builder, callee, T_callee)
    end
    result = call!(builder, FT, callee, LLVM.Value[p for p in stub.parameters])
    result.callconv = cc
    if FT.return_type == LLVM.VoidType()
        ret!(builder)
    else
        ret!(builder, result)
    end
    return stub
end

# Typed LLVM pointers may view a symbol address both as a generic function
# pointer and as the function pointer in the indirect call's signature.
function collect_runtime_lookup_accesses!(accesses::Vector{LLVM.Instruction}, location::LLVM.Value)
    for user in location.users
        if user isa LLVM.LoadInst || (user isa LLVM.StoreInst && user.operands[2] == location && user.operands[1] != location)
            push!(accesses, user)
        elseif user isa LLVM.ConstantExpr && user.opcode == LLVM.Opcode.BitCast
            collect_runtime_lookup_accesses!(accesses, user) || return false
        else
            return false
        end
    end
    return true
end

# Keep a host call site's runtime address with its compiled thunk. The table of Julia
# values referenced by a thunk is shared with every compilation importing its bitcode.
function share_runtime_lookup_caches!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    for slot in collect(mod.globals)
        haskey(slot.metadata, "enzymejl_ccall_cache") || continue
        slot.initializer isa LLVM.PointerNull || continue
        accesses = LLVM.Instruction[]
        collect_runtime_lookup_accesses!(accesses, slot) || continue
        isempty(accesses) && continue
        mark_tracked_tape_pool!(mod, "enzyme_ccall_cache")
        @dispose builder = IRBuilder() begin
            position!(builder, LLVM.before(first(accesses)))
            cell = unsafe_to_llvm(builder, Ref{Ptr{Cvoid}}(C_NULL); insert_name_if_not_exists = "ccall_cache", enzyme_ctx)
            for access in accesses
                index = access isa LLVM.LoadInst ? 1 : 2
                element_type = access isa LLVM.LoadInst ? access.value_type : access.operands[1].value_type
                access.operands[index] = LLVM.const_bitcast(cell, LLVM.PointerType(element_type, Tracked))
            end
        end
        LLVM.remove_dead_constant_users!(slot)
        erase!(slot)
    end
    return nothing
end

"""
    outline_runtime_lookup_calls!(mod, inst, fname, enzyme_ctx)

The lazy lookup `inst` of the symbol `fname` keeps a library that is a run-time value: an
expression Julia 1.12 and earlier evaluate the first time the call runs. The code stores the
address it finds in a slot of the call site and calls through that slot from then on.

Each call through the address becomes a call of a function named for the symbol
([`runtime_lookup_stub!`](@ref)), which makes the same call through the slot. A derivative rule
Enzyme has for `fname` then applies as it does for a library known when the derivative is
compiled, where an indirect call through a looked-up address has no name to go by. The slot
holds the address of native code and no derivative data (`enzyme_inactive`), so a call that
stays indirect is reported as one without a derivative (`EnzymeNoDerivativeError`) if it
carries derivative data.

BLAS rules can introduce other routines from the same library. Keep their native ABI opaque
until the rule has run, then bind those declarations to the handle chosen by the call site.
"""
function outline_runtime_lookup_calls!(mod::LLVM.Module, inst::LLVM.CallInst, fname::String, enzyme_ctx::EnzymeContext)
    slot = nothing
    for u in inst.uses
        st = u.user
        isa(st, LLVM.StoreInst) || continue
        LLVM.Value(LLVM.API.LLVMGetOperand(st, 0)) == inst || continue
        dest = LLVM.Value(LLVM.API.LLVMGetOperand(st, 1))
        if isa(dest, LLVM.GlobalVariable)
            slot = dest
            break
        end
    end
    slot === nothing && return nothing
    slot.metadata["enzyme_inactive"] = LLVM.MDNode(LLVM.Metadata[])
    @static if VERSION < v"1.13-"
        slot.metadata["enzymejl_ccall_cache"] = LLVM.MDNode(LLVM.Metadata[])
    end
    blas = API.supports_blas_library_call(fname)
    # Older builds leave a computed BLAS call behind its inactive pointer.
    if blas === nothing && FFI.BLASSupport.lookup_blas_symbol(fname) !== nothing
        return nothing
    end

    # The calls through the address: of the lookup's result or of a load of the slot, which
    # reach the call through phis and casts. The slot may already have its function, from
    # another copy of the call site in the module; the load in that function's body is the one
    # call that must stay a call through the address.
    stub_name = runtime_lookup_stub_name(slot, fname)
    through = LLVM.CallInst[]
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[inst]
    for u in slot.uses
        ld = u.user
        isa(ld, LLVM.LoadInst) || continue
        ld.parent.parent.name == stub_name && continue
        push!(worklist, ld)
    end
    while !isempty(worklist)
        v = pop!(worklist)
        v in seen && continue
        push!(seen, v)
        for u in v.uses
            user = u.user
            if isa(user, LLVM.CallInst)
                user.called_operand == v && push!(through, user)
            elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(worklist, user)
            end
        end
    end
    if blas !== true
        for call in through
            stub = runtime_lookup_stub!(mod, slot, inst.value_type, fname, call.called_type, call.callconv)
            call.called_operand = stub
        end
        return nothing
    end
    @dispose B = IRBuilder() begin
        position!(B, LLVM.before(inst))
        # A second copy of the lookup (e.g. after inlining) uses the same library.
        key = "enzymejl_blas_library"
        site = if haskey(slot.metadata, key)
            mod.globals[convert(String, only(slot.metadata[key].operands))]
        else
            value = RuntimeBLASLibrary(Symbol(fname), C_NULL, nothing)
            gv = unsafe_to_llvm(B, value; insert_name_if_not_exists = "blas_library", enzyme_ctx)
            slot.metadata[key] = MDNode(LLVM.Metadata[MDString(gv.name)])
            gv
        end
        binder = unsafe_to_llvm(B, bind_runtime_blas!; insert_name_if_not_exists = "bind_library", enzyme_ctx)
        boxed = emit_apply_generic!(B, LLVM.Value[binder, site, inst.arguments[1]])
        push!(boxed.function_attributes, StringAttribute("enzyme_inactive"))
        replacement = load!(B, inst.value_type, bitcast!(B, boxed, LLVM.PointerType(inst.value_type, Tracked)))
        replace_uses!(inst, replacement)
        erase!(inst)
        name = "ejlblas\$$fname\$" * site.name
        for call in through
            target, _ = get_function!(mod, name, call.called_type, LLVM.Attribute[StringAttribute("enzyme_math", fname)])
            mod.functions[name].callconv = call.callconv
            call.called_operand = target
        end
    end
    return nothing
end

# Both entries of a split derivative must share the chosen library, even if Julia
# inlines them into separate modules. The compilation's Julia value table roots the site.
mutable struct RuntimeBLASLibrary
    const primal::Symbol
    @atomic handle::Ptr{Cvoid}
    owner::Any
end

function open_runtime_blas(lib::Union{String, Symbol}, primal::Symbol)
    # Borrow the handle from Julia's ccall library map.
    handle = Ref{Ptr{Cvoid}}(C_NULL)
    address = ccall(:jl_load_and_lookup, Ptr{Cvoid}, (Cstring, Cstring, Ref{Ptr{Cvoid}}), lib, primal, handle)
    return handle[], address
end

function open_runtime_blas(lib, primal::Symbol)
    @static if isdefined(Base.Libc.Libdl, :LazyLibrary)
        handle = Libdl.dlopen(lib)
        return handle, Libdl.dlsym(handle, primal)
    else
        throw(TypeError(:ccall, "", Symbol, lib))
    end
end

(site::RuntimeBLASLibrary)(symbol::Symbol) = Libdl.dlsym(@atomic(:acquire, site.handle), symbol)

function bind_runtime_blas!(site::RuntimeBLASLibrary, lib)
    cached = @atomic :acquire site.handle
    cached == C_NULL || return Libdl.dlsym(cached, site.primal)
    handle, address = open_runtime_blas(lib, site.primal)
    # Publish only a successful lookup. Concurrent initializers must use the winner's
    # handle for the primal and all derivative calls.
    previous = @atomicreplace :acquire_release :acquire site.handle Ptr{Cvoid}(C_NULL) => handle
    if previous.success
        # A library object may own the handle returned by its dlopen method.
        site.owner = lib
    end
    return previous.success || previous.old == handle ? address : Libdl.dlsym(previous.old, site.primal)
end

# Keep the native calls as external declarations (with the exact foreigncall signature)
# through every AD pass, including an outer pass over an imported derivative. Once
# linking executable code, resolve each symbol on first use from its Julia call site.
function materialize_runtime_blas!(mod::LLVM.Module)
    for fn in collect(mod.functions)
        startswith(fn.name, "ejlblas\$") && isempty(fn.blocks) && !isempty(fn.uses) || continue
        # Native symbols may themselves contain a dollar. The last field names the
        # inserted Julia global, which always starts with ejl_.
        symbol, key = rsplit(chopprefix(fn.name, "ejlblas\$"), "\$ejl_"; limit = 2)
        site = mod.globals["ejl_" * key]
        ptr = LLVM.PointerType(LLVM.Int8Type())
        cache = LLVM.GlobalVariable(mod, ptr, "ccall_address")
        cache.initializer = LLVM.PointerNull(ptr)
        cache.linkage = LLVM.Linkage.Internal
        ty = LLVM.FunctionType(ptr)
        resolve = LLVM.Function(mod, "lookup_" * fn.name, ty)
        resolve.linkage = LLVM.Linkage.Internal
        @dispose B = IRBuilder() begin
            position!(B, LLVM.at_end(BasicBlock(resolve, "entry")))
            hit = BasicBlock(resolve, "cached")
            miss = BasicBlock(resolve, "lookup")
            cached = load!(B, ptr, cache)
            cached.ordering = LLVM.AtomicOrdering.Acquire
            br!(B, icmp!(B, LLVM.IntPredicate.EQ, cached, LLVM.PointerNull(ptr)), miss, hit)
            position!(B, LLVM.at_end(hit))
            ret!(B, cached)
            position!(B, LLVM.at_end(miss))
            intern, intern_ty = get_function!(mod, "ijl_symbol", LLVM.FunctionType(site.value_type, [ptr]))
            sym = call!(B, intern_ty, intern, LLVM.Value[globalstring_ptr!(B, String(symbol))])
            boxed = emit_apply_generic!(B, LLVM.Value[site, sym])
            resolved = load!(B, ptr, bitcast!(B, boxed, LLVM.PointerType(ptr, Tracked)))
            store!(B, resolved, cache).ordering = LLVM.AtomicOrdering.Release
            ret!(B, resolved)
            # Replace only the called address. Keep the rule's argument types, ABI
            # attributes, calling convention and Julia's GC-root operand bundles.
            work = LLVM.Value[fn]
            while !isempty(work)
                value = pop!(work)
                for use in collect(value.uses)
                    user = use.user
                    if isa(user, LLVM.ConstantExpr) && user.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
                        push!(work, user)
                    else
                        @assert isa(user, LLVM.CallBase) && user.called_operand == value
                        position!(B, LLVM.before(user))
                        user.called_operand = bitcast!(B, call!(B, ty, resolve), value.value_type)
                    end
                end
            end
        end
        reinsert_gcmarker!(resolve)
        replace_uses!(fn, LLVM.UndefValue(fn.value_type)) # discard unused constant casts
        erase!(fn)
    end
    return nothing
end

@noinline function _resolve_flib_path(@nospecialize(flib))::Union{String, Nothing}
    try
        return Libdl.dlpath(flib)
    catch
        try
            return Libdl.dlpath(Libdl.dlopen(flib))
        catch
            return nothing
        end
    end
end

function try_import_llvmbc(mod::LLVM.Module, flib::String, fname::String, imported::Set{String})::Tuple{Bool, Union{Nothing, LLVM.Function}}
    found = false
    inmod = nothing

    try
        data = open(flib, "r") do io
            lib = only(readmeta(io))
            sections = Sections(lib)
            llvmbc::Union{Nothing, Vector{UInt8}} = nothing
            for s in sections
                if DebugLTO[]
                    ccall(:jl_, Cvoid, (Any,), s)
                end
                sn = section_name(s)
                if sn == ".llvmbc" || sn == "__LLVM,__bundle"
                    llvmbc = read(s)::Vector{UInt8}
                    break
                end
            end
            return llvmbc
        end::Union{Nothing, Vector{UInt8}}

        if data !== nothing
            try
                inmod = parse(LLVM.Module, data)
                found = haskey(inmod.functions, fname)
            catch e2
                if DebugLTO[]
                    ccall(:jl_, Cvoid, (Any,), e2)
                end
                # TODO MethodError: no method matching redir_out(::Cmd, ::ObjectFile.ELF.ELFSectionRef{ObjectFile.ELF.ELFHandle{IOStream}})
                @static if false
                    cmd = `$(LLVMDowngrader_jll.llvm_as()) --bitcode-version=7.0 -o -`
                    data2 = open(flib, "r") do io
                        lib = only(readmeta(io))
                        sections = Sections(lib)
                        llvmbc = nothing
                        for s in sections
                            sn = section_name(s)
                            if sn == ".llvmbc" || sn == "__LLVM,__bundle"
                                read(run(pipeline(cmd, s)))
                                break
                            end
                        end
                        return nothing
                    end

                    try
                        inmod = parse(LLVM.Module, data2)
                        found = haskey(inmod.functions, fname)
                    catch e3
                        if DebugLTO[]
                            ccall(:jl_, Cvoid, (Any,), e2)
                        end
                    end
                end
            end
        end
    catch e
        if DebugLTO[]
            ccall(:jl_, Cvoid, (Any,), e)
        end
    end

    if !found
        return false, nothing
    end

    if !(fname in imported)
        internalize = String[]
        for fn in inmod.functions
            if !isempty(fn.blocks)
                push!(internalize, fn.name)
            end
        end
        for g in inmod.globals
            g.linkage = LLVM.Linkage.External
        end
        # override libdevice's triple and datalayout to avoid warnings
        inmod.triple = mod.triple
        inmod.datalayout = mod.datalayout
        LLVM.link!(mod, copy(inmod))
        for n in internalize
            mod.functions[n].linkage = LLVM.Linkage.Internal
            push!(imported, n)
        end
    end
    replaceWith = mod.functions[fname]
    return true, replaceWith
end

"""
    import_cached_autodiff!(mod, ptr, FT)

Make the derivative thunk compiled at `ptr` callable from `mod`, and return the
function to call in its place.

`cached_compilation` keeps the bitcode of every thunk it compiles in
`autodiff_cache`, so that a later compilation which sees a call to the thunk's
address can use its IR instead of calling an opaque pointer. That blob is a
fixed serialization: every module it is linked into gets the very same symbol
names for the Julia functions it carries. `compile_unhooked` links all the
modules `nested_codegen!` emitted into one module, so two of them importing the
same blob define those symbols twice and `LLVM.link!` rejects the second one
("symbol multiply defined", EnzymeAD/Enzyme.jl#2788). The names collide even
though nothing else does, because they were minted once, when the thunk was
compiled, and are replayed verbatim on every import.

Import the blob once per compilation instead. The first module to need it gets
the definitions; every later one gets a declaration of the entry, which the
final link binds to that single definition. The entry stays externally visible
for as long as those declarations do: `compile_unhooked` internalizes it again
once every module is linked (see [`internalize_imported_thunks!`](@ref)), so it
is inlined and discarded just as a lone import was.
"""
function import_cached_autodiff!(mod::LLVM.Module, ptr::Ptr{Cvoid}, FT::LLVM.FunctionType)
    enzyme_ctx = enzyme_context()
    cached = cached_autodiff(ptr)::CachedThunk
    # The thunk becomes part of this compilation's module: it is imported as compiled for the
    # number of threads the module is compiled for, and what the number of threads decides in
    # it, it decides in the module (see `ForSeveralThreads`).
    several_threads = enzyme_ctx.several_threads
    if several_threads
        # A dynamic call: compiling the thunk again goes through the whole compiler, which
        # the code that checks a module must not come to depend on (see `in_calling_world`).
        cached = in_calling_world(cached_autodiff_for_several_threads, cached)::CachedThunk
    end
    # Its code is differentiated again with this module, which cannot be done through
    # libEnzyme's tape arena (repair `tape_arena`).
    if cached.tape_arena
        cached = in_calling_world(cached_autodiff_without_tape_arena, cached, several_threads)::CachedThunk
    end
    enzyme_ctx.by_threads |= cached.by_threads
    # Add the address of the thunk to the name of the entry. Two thunks can have the same
    # entry name: each thunk has its own JITDylib, and Julia's codegen gives names that are
    # unique only in one module (JuliaLang/julia#60031).
    pname = cached.entry * "_" * string(convert(UInt, ptr); base = 62)

    if haskey(enzyme_ctx.imported_thunks, ptr)
        if haskey(mod.functions, pname)
            return mod.functions[pname]
        end
        decl, _ = get_function!(mod, pname, FT)
        while isa(decl, LLVM.ConstantExpr)
            decl = decl.operands[1]
        end
        return decl
    end

    @assert !haskey(mod.functions, pname) || isdeclaration(mod.functions[pname])
    pmod = parse(LLVM.Module, unsafe_wrap(Vector{UInt8}, cached.bitcode))
    @assert haskey(pmod.functions, cached.entry)
    LLVM.name!(pmod.functions[cached.entry], pname)

    # Everything the blob carries besides the entry is internal, so that a
    # second blob carrying the same Julia function does not collide with it.
    for fn in pmod.functions
        if !isempty(fn.blocks)
            fn.linkage = fn.name != pname ? LLVM.Linkage.Internal : LLVM.Linkage.External
        end
    end

    # Make the globals that the blob defines internal too, and keep their initializers. The
    # JITDylib of this compilation does not resolve the definitions in the JITDylib of the
    # thunk.
    for glob in pmod.globals
        if !isdeclaration(glob) && glob.linkage == LLVM.Linkage.External
            glob.linkage = LLVM.Linkage.Internal
        end
    end

    # The blob refers to Julia values by name; this compilation resolves them along with its own.
    # The merge can rename globals of the blob, thus it comes before the link.
    merge_julia_value_table!(enzyme_ctx, pmod, cached.value_table)
    LLVM.link!(mod, pmod)

    replaceWith = mod.functions[pname]
    push!(replaceWith.function_attributes, EnumAttribute(:alwaysinline))
    enzyme_ctx.imported_thunks[ptr] = pname
    return replaceWith
end

"""
    internalize_imported_thunks!(mod)

Undo the external linkage [`import_cached_autodiff!`](@ref) gave the entry of
every cached thunk this compilation imported.

The entry is externally visible only so that the modules which did not import
the blob can declare it and have the final link bind them to the one
definition. Once `mod` holds every such module, nothing outside it refers to
the entry any more, and leaving it visible would keep a copy of the thunk that
`post_optimize!` may neither inline nor drop.
"""
function internalize_imported_thunks!(mod::LLVM.Module)
    for pname in values(enzyme_context().imported_thunks)
        haskey(mod.functions, pname) || continue
        fn = mod.functions[pname]
        isempty(fn.blocks) && continue
        fn.linkage = LLVM.Linkage.Internal
    end
    return nothing
end

import GPUCompiler:
    DYNAMIC_CALL, DELAYED_BINDING, RUNTIME_FUNCTION, UNKNOWN_FUNCTION, POINTER_FUNCTION
import GPUCompiler: isintrinsic

# Whether the operands are all the same value. A loop, as in `is_among`.
function all_equal(operands)::Bool
    v = first(operands)
    for operand in operands
        operand == v || return false
    end
    return true
end

function check_ir!(interp, @nospecialize(job::CompilerJob), errors::Vector{IRError}, imported::Set{String}, inst::LLVM.CallInst, calls::Vector{LLVM.CallInst}, mod::LLVM.Module, enzyme_ctx::EnzymeContext)
    world = job.world
    method_table = Core.Compiler.method_table(interp)
    bt = instruction_backtrace(inst)
    dest = inst.called_operand

    if isa(dest, LLVM.PHIInst) && !isempty(dest.operands) && all_equal(dest.operands)
        dest = dest.operands[1]
        inst.called_operand = dest
    end
    if isa(dest, LLVM.ConstantExpr) && dest.opcode == LLVM.Opcode.IntToPtr && isa(dest.operands[1], LLVM.ConstantExpr) && dest.operands[1].opcode == LLVM.Opcode.PtrToInt
        dest = dest.operands[1].operands[1]
    end

    if isa(dest, LLVM.Function)
        fn = dest.name

        # some special handling for runtime functions that we don't implement
        if fn == "jl_get_binding_or_error"
        elseif fn == "jl_invoke"
        elseif fn == "jl_apply_generic"
        elseif fn == "gpu_malloc"
            ofn = inst.parent.parent
            mod = ofn.parent
            b = IRBuilder()
            position!(b, LLVM.before(inst))

            mfn2 = get(mod.functions, "malloc", nothing)
            if mfn2 === nothing
                ptr8 = LLVM.PointerType(LLVM.IntType(8))
                mfn2 = LLVM.Function(mod, "malloc", LLVM.FunctionType(ptr8, [inst.operands[1].value_type]))
            end
            nval = ptrtoint!(
                b,
                call!(
                    b,
                    mfn2.function_type,
                    mfn2,
                    [inst.operands[1]],
                ),
                inst.value_type,
            )
            replace_uses!(inst, nval)
            erase!(inst)
        elseif fn == "jl_load_and_lookup" || fn == "ijl_load_and_lookup"
            ofn = inst.parent.parent
            mod = ofn.parent

            op1 = inst.operands[1]
            if isa(op1, LLVM.Instruction)
                op1 = try_replace_constant_load!(op1, enzyme_ctx; check_mutability = false, do_replace = false)
            end
            arg1, _ = get_base_and_offset(op1; offsetAllowed = false, inttoptr = true)
            if isa(arg1, LLVM.ConstantInt)
                arg1 = reinterpret(Ptr{Cvoid}, convert(UInt, arg1))
                legal2, fname = abs_cstring(inst.operands[2])
                if legal2
                    hnd = inst.operands[3]
                    if isa(hnd, LLVM.GlobalVariable)
                        hnd = hnd.name
                        if fn == "jl_lazy_load_and_lookup"
                            res = ccall(
                                :jl_load_and_lookup,
                                Ptr{Cvoid},
                                (Ptr{Cvoid}, Cstring, Ptr{Cvoid}),
                                arg1,
                                fname,
                                pointer(JIT.lookup(hnd)),
                            )
                        else
                            res = ccall(
                                :ijl_load_and_lookup,
                                Ptr{Cvoid},
                                (Ptr{Cvoid}, Cstring, Ptr{Cvoid}),
                                arg1,
                                fname,
                                pointer(JIT.lookup(hnd)),
                            )
                        end
                        replaceWith = LLVM.ConstantInt(
                            LLVM.IntType(8 * sizeof(Int)),
                            reinterpret(UInt, res),
                        )
                        for u in inst.uses
                            st = u.user
                            if isa(st, LLVM.StoreInst) &&
                                    st.operands[1] == inst
                                ptr = st.operands[2]
                                for u in ptr.uses
                                    ld = u.user
                                    if isa(ld, LLVM.LoadInst)
                                        b = IRBuilder()
                                        position!(b, LLVM.before(ld))
                                        for u in ld.users
                                            if isa(u, LLVM.CallInst)
                                                push!(calls, u)
                                            end
                                        end
                                        replace_uses!(
                                            ld,
                                            LLVM.const_inttoptr(
                                                replaceWith,
                                                inst.value_type,
                                            ),
                                        )
                                    end
                                end
                            end
                        end

                        replacement = LLVM.const_inttoptr(replaceWith, inst.value_type)
                        for u in inst.users
                            if isa(u, LLVM.CallInst)
                                push!(calls, u)
                            end
                            if isa(u, LLVM.PHIInst)
                                if all(
                                        x -> first(x) == inst || first(x) == replacement,
                                        u.incoming,
                                    )

                                    for u in u.users
                                        if isa(u, LLVM.CallInst)
                                            push!(calls, u)
                                        end
                                        if isa(u, LLVM.BitCastInst)
                                            for u1 in u.users
                                                if isa(u1, LLVM.CallInst)
                                                    push!(calls, u1)
                                                end
                                            end
                                            replace_uses!(
                                                u,
                                                LLVM.const_inttoptr(
                                                    replaceWith,
                                                    u.value_type,
                                                ),
                                            )
                                        end
                                    end
                                end
                            end
                        end
                        replace_uses!(inst, replacement)
                        erase!(inst)
                    end
                end
            end


        elseif fn == "jl_lazy_load_and_lookup" || fn == "ijl_lazy_load_and_lookup"
            ofn = inst.parent.parent
            mod = ofn.parent

            ops = inst.arguments
            @assert length(ops) == 2
            flib = ops[1]
            if isa(flib, LLVM.Instruction)
                flib = try_replace_constant_load!(flib, enzyme_ctx; check_mutability = false, do_replace = false)
            end
            if isa(flib, LLVM.ConstantExpr) || isa(flib, LLVM.GlobalVariable)
                legal, flib2 = absint(flib, enzyme_ctx)
                if legal
                    flib = unbind(flib2)
                end
            end
            if isa(flib, GlobalRef)
                flib = something(ccall_global_value(enzyme_ctx, flib, true), flib)
            end
            # A library that is still a run-time read of a module global: Julia 1.12 leaves a
            # module-qualified one (`Mod.lib`) to a dynamic `getproperty` call, and a
            # non-constant global is read through its binding.
            library_reads = LLVM.CallInst[]
            if isa(flib, LLVM.CallInst)
                library = library_global_value(flib, enzyme_ctx, lazy_lookup_cached(inst), library_reads)
                if library !== nothing
                    flib = something(library)
                end
            end

            fname_llvm = inst.operands[2]
            if isa(fname_llvm, LLVM.ConstantExpr)
                fname_llvm = fname_llvm.operands[1]
            end
            fname = fname_llvm
            if isa(fname, LLVM.GlobalVariable)
                init = fname.initializer
                if init !== nothing
                    fname = init
                end
            end

            if (isa(fname, LLVM.ConstantArray) || isa(fname, LLVM.ConstantDataArray)) &&
                    fname.value_type.element_type == LLVM.IntType(8)
                fname = String(map(Base.Fix1(convert, UInt8), fname.elements[1:(end - 1)]))
            end

            # Julia 1.13+: fname is an ejl_inserted GlobalVariable holding a Julia Symbol.
            if !isa(fname, String)
                legal2, sym = absint(fname_llvm, enzyme_ctx)
                if legal2
                    sym = unbind(sym)
                    if isa(sym, GlobalRef)
                        sym = something(ccall_global_value(enzyme_ctx, sym, true), sym)
                    end
                    if isa(sym, Symbol)
                        fname = String(sym)
                    end
                end
            end
            if !isa(fname, String)
                return
            end

            # Resolve the library reference to an on-disk path so we can either import
            # its bitcode or emit a named `ejlstr$...` declaration. On Julia 1.13+ `flib`
            # is a library-reference object (e.g. a LazyLibrary) rather than a path string.
            flib_path = if isa(flib, String)
                flib
            else
                Base.inferencebarrier(_resolve_flib_path)(flib)::Union{String, Nothing}
            end

            found, replaceWith = if isa(flib_path, String)
                f2, rw = try_import_llvmbc(mod, flib_path, fname, imported)
                if f2
                    (true, rw::LLVM.Value)
                else
                    # The library ships no bitcode for `fname`. Mirror the PLT (`jlplt_*_got`)
                    # path: emit a named declaration carrying `enzyme_math` so Enzyme recognizes
                    # the foreign math function (e.g. `Faddeeva_erf`) for activity analysis,
                    # instead of leaving an anonymous `inttoptr` indirect call.
                    FT = lazy_lookup_callee_type(inst)
                    if FT !== nothing
                        fused_name = "ejlstr\$$fname\$$flib_path"
                        newf, _ = get_function!(mod, fused_name, FT)
                        while isa(newf, LLVM.ConstantExpr)
                            newf = newf.operands[1]
                        end
                        push!(newf.function_attributes, StringAttribute("enzyme_math", fname))
                        push!(newf.function_attributes, StringAttribute(PRESERVEPRIMAL_ATTR_KIND, "*"))
                        (true, newf::LLVM.Value)
                    else
                        (false, nothing)
                    end
                end
            else
                (false, nothing)
            end

            if found && replaceWith !== nothing

                for u in inst.uses
                    st = u.user
                    if isa(st, LLVM.StoreInst) &&
                            st.operands[1] == inst
                        ptr = st.operands[2]
                        for u in ptr.uses
                            ld = u.user
                            if isa(ld, LLVM.LoadInst)
                                replace_uses!(
                                    ld,
                                    LLVM.const_pointercast(replaceWith, inst.value_type),
                                )
                            end
                        end
                    end
                end

                replace_uses!(inst, LLVM.const_pointercast(replaceWith, inst.value_type))
                erase!(inst)
                erase_library_reads!(library_reads, calls)

            else
                res = try
                    if isa(flib, String)
                        if fn == "jl_lazy_load_and_lookup"
                            ccall(
                                :jl_lazy_load_and_lookup,
                                Ptr{Cvoid},
                                (Any, Cstring),
                                flib,
                                fname,
                            )
                        else
                            ccall(
                                :ijl_lazy_load_and_lookup,
                                Ptr{Cvoid},
                                (Any, Cstring),
                                flib,
                                fname,
                            )
                        end
                    elseif !isa(flib, LLVM.Value)
                        # Julia 1.13+: flib resolved to a Julia object (library reference)
                        # via absint; call with (Any, Any) matching the Julia 1.13 C signature.
                        ccall(
                            :ijl_lazy_load_and_lookup,
                            Ptr{Cvoid},
                            (Any, Any),
                            flib,
                            Symbol(fname),
                        )
                    else
                        # flib is still an LLVM.Value — absint failed to resolve the library; skip.
                        nothing
                    end
                catch e
                    nothing
                end

                if res !== nothing
                    replaceWith =
                        LLVM.ConstantInt(LLVM.IntType(8 * sizeof(Int)), reinterpret(UInt, res))
                    for u in inst.uses
                        st = u.user
                        if isa(st, LLVM.StoreInst) &&
                                st.operands[1] == inst
                            ptr = st.operands[2]
                            for u in ptr.uses
                                ld = u.user
                                if isa(ld, LLVM.LoadInst)
                                    b = IRBuilder()
                                    position!(b, LLVM.before(ld))
                                    for u in ld.users
                                        if isa(u, LLVM.CallInst)
                                            push!(calls, u)
                                        end
                                    end
                                    replace_uses!(
                                        ld,
                                        LLVM.const_inttoptr(replaceWith, inst.value_type),
                                    )
                                end
                            end
                        end
                    end

                    replacement = LLVM.const_inttoptr(replaceWith, inst.value_type)
                    for u in inst.users
                        if isa(u, LLVM.CallInst)
                            push!(calls, u)
                        end
                        if isa(u, LLVM.PHIInst)
                            if all(
                                    x -> first(x) == inst || first(x) == replacement,
                                    u.incoming,
                                )

                                for u in u.users
                                    if isa(u, LLVM.CallInst)
                                        push!(calls, u)
                                    end
                                    if isa(u, LLVM.BitCastInst)
                                        for u1 in u.users
                                            if isa(u1, LLVM.CallInst)
                                                push!(calls, u1)
                                            end
                                        end
                                        replace_uses!(
                                            u,
                                            LLVM.const_inttoptr(replaceWith, u.value_type),
                                        )
                                    end
                                end
                            end
                        end
                    end
                    replace_uses!(inst, replacement)
                    erase!(inst)
                    erase_library_reads!(library_reads, calls)
                else
                    # The library stays a run-time value: an expression Julia 1.12 and earlier
                    # evaluate the first time the call runs.
                    outline_runtime_lookup_calls!(mod, inst, fname, enzyme_ctx)
                end
            end
        elseif fn == "julia.call" || fn == "julia.call2"
            dest = inst.operands[1]

            if isa(dest, LLVM.Function) && dest.name == "jl_f__apply_iterate"
                # Add 1 to account for function being first arg
                iteroff = 2

                legal, iterlib = absint(inst.operands[iteroff + 1], enzyme_ctx)
                iterlib = unbind(iterlib)
                if legal && iterlib == Base.iterate
                    legal, GT, byref = abs_typeof(inst.operands[4 + 1], enzyme_ctx, true)
                    funcoff = 3
                    legal2, funclib, byref2 = abs_typeof(inst.operands[funcoff + 1], enzyme_ctx)
                    if legal && (GT <: Vector || GT <: Tuple)
                        if legal2
                            tys = Union{Type, Core.TypeofVararg}[funclib, Vararg{Any}]
                            if funclib === typeof(Core.apply_type) ||
                                    is_inactive(tys, world, method_table)
                                inactive = LLVM.StringAttribute("enzyme_inactive", "")
                                push!(inst.function_attributes, inactive)
                                nofree = LLVM.EnumAttribute(:nofree)
                                push!(inst.function_attributes, nofree)
                                no_escaping_alloc =
                                    LLVM.StringAttribute("enzyme_no_escaping_allocation")
                                push!(inst.function_attributes, no_escaping_alloc)
                            elseif funclib === typeof(Base.tuple) &&
                                    length(inst.operands) == 4 + 1 + 1 &&
                                    Base.isconcretetype(GT) &&
                                    Enzyme.Compiler.guaranteed_const_nongen(GT, world)
                                inactive = LLVM.StringAttribute("enzyme_inactive", "")
                                push!(inst.function_attributes, inactive)
                                nofree = LLVM.EnumAttribute(:nofree)
                                push!(inst.function_attributes, nofree)
                                no_escaping_alloc =
                                    LLVM.StringAttribute("enzyme_no_escaping_allocation")
                                push!(inst.function_attributes, no_escaping_alloc)
                            end
                        end
                    end
                end
            end

            if isa(dest, LLVM.Function) && in(dest.name, keys(generic_method_offsets))
                gmo_offset, gmo_start = generic_method_offsets[dest.name]::Tuple{Int, Int}
                # Add 1 to account for function being first arg
                legal, flibty, byref = abs_typeof(inst.operands[gmo_offset + 1], enzyme_ctx)
                if legal
                    tys = Union{Type, Core.TypeofVararg}[flibty]
                    for op in @view inst.arguments[(gmo_start + 1):end]
                        legal, typ, byref2 = abs_typeof(op, enzyme_ctx, true)
                        if !legal
                            typ = Any
                        end
                        push!(tys, typ)
                    end
                    legal, flib = absint(inst.operands[gmo_offset + 1], enzyme_ctx)
                    flib = unbind(flib)
                    if legal && isa(flib, Core.MethodInstance)
                        spec_params = (Base.unwrap_unionall(flib.specTypes)::DataType).parameters::Core.SimpleVector
                        if !Base.isvarargtype(spec_params[end])
                            @assert length(tys) == length(spec_params)
                        end
                        tys = spec_params
                    end
                    if is_inactive(tys, world, method_table)
                        inactive = LLVM.StringAttribute("enzyme_inactive", "")
                        push!(inst.function_attributes, inactive)
                        nofree = LLVM.EnumAttribute(:nofree)
                        push!(inst.function_attributes, nofree)
                        no_escaping_alloc =
                            LLVM.StringAttribute("enzyme_no_escaping_allocation")
                        push!(inst.function_attributes, no_escaping_alloc)
                    end
                end
            end
        end

    elseif isa(dest, InlineAsm)
        # let's assume it's valid ASM

    elseif isa(dest, ConstantExpr)
        # Enzyme should be able to handle these
        # detect calls to literal pointers and replace with function name, if possible
        if occursin("inttoptr", string(dest))
            # extract the literal pointer
            ptr_arg = first(dest.operands)
            if !isa(ptr_arg, ConstantInt)
                throw(AssertionError("Call inst $(string(inst)) dest=$(string(dest))"))
            end
            ptr_val = convert(Int, ptr_arg)
            ptr = Ptr{Cvoid}(ptr_val)

            if cached_autodiff(ptr) !== nothing
                replaceWith = import_cached_autodiff!(
                    mod,
                    ptr,
                    inst.called_type,
                )
                # `ptr_arg` is constant data, which has no use list (RAUW on it
                # asserts on LLVM 21+); retarget this call instead. With typed
                # pointers the imported entry's type can differ from the call's.
                inst.called_operand = LLVM.const_pointercast(replaceWith, LLVM.value_type(dest))
                return errors
            end

            # look it up in the Julia JIT cache
            frames = ccall(:jl_lookup_code_address, Any, (Ptr{Cvoid}, Cint), ptr, 0)::Core.SimpleVector

            if length(frames) >= 1
                frame = frames[end]::Core.SimpleVector
                fn = String(frame[1]::Symbol)
                file = String(frame[2]::Symbol)
                fromC = frame[5]::Bool

                if fromC

                    found, replaceWith = if length(fn) > 0
                        try_import_llvmbc(mod, file, fn, imported)
                    else
                        false, nothing
                    end

                    lfn::Union{Nothing, LLVM.Value} = nothing
                    if found
                        lfn = replaceWith
                    else
                        fn = FFI.memoize!(ptr, fn)
                        if !haskey(FFI.ptr_map, ptr)
                            fn = c_math_name(fn, file, ptr)
                        end

                        # Names from `jl_lookup_code_address` are nearest-symbol guesses;
                        # a wrong guess maps two distinct pointers to one name (seen on
                        # Windows with `__gmpz_init2`/`__gmpz_set_si`). Drop names that
                        # provably belong to a different address. Curated `FFI.ptr_map`
                        # names are trusted as-is.
                        if length(fn) > 0 && !haskey(FFI.ptr_map, ptr) &&
                                resolve_symbol_name(fn, file, ptr) == :mismatch
                            fn = ""
                        end

                        if length(fn) > 0
                            mod = inst.parent.parent.parent
                            lfn = get(mod.functions, fn, nothing)
                            if lfn !== nothing
                                # An earlier call site may have claimed this name for a
                                # different pointer. Reusing its declaration would make
                                # `restore_lookups` stamp that pointer onto this call site
                                # too, so key the declaration by pointer instead.
                                prev = restoration_ptr(lfn)
                                if prev !== nothing && prev != reinterpret(UInt, ptr)
                                    fn = string(fn, "\$", reinterpret(UInt, ptr))
                                    lfn = get(mod.functions, fn, nothing)
                                end
                            end
                            if lfn === nothing
                                lfn = LLVM.Function(mod, fn, inst.called_type)
                                # Remember pointer for subsequent restoration
                                push!(lfn.function_attributes, StringAttribute("enzymejl_needs_restoration", string(reinterpret(UInt, ptr))))
                            else
                                lfn = const_bitcast(lfn, LLVM.PointerType(inst.called_type))
                            end
                        end
                    end

                    if lfn !== nothing
                        inst.called_operand = lfn
                    end
                end
            end
        end
        dest = dest.operands[1]
        if isa(dest, LLVM.Function) && in(dest.name, keys(generic_method_offsets))
            gmo_offset, gmo_start = generic_method_offsets[dest.name]::Tuple{Int, Int}

            legal, flibty, byref = abs_typeof(inst.operands[gmo_offset], enzyme_ctx)
            if legal
                tys = Union{Type, Core.TypeofVararg}[flibty]
                for op in @view inst.arguments[gmo_start:end]
                    legal, typ, byref2 = abs_typeof(op, enzyme_ctx, true)
                    if !legal
                        typ = Any
                    end
                    push!(tys, typ)
                end
                legal, flib = absint(inst.operands[gmo_offset + 1], enzyme_ctx)
                flib = unbind(flib)
                if legal && isa(flib, Core.MethodInstance)
                    spec_params = (Base.unwrap_unionall(flib.specTypes)::DataType).parameters::Core.SimpleVector
                    if !Base.isvarargtype(spec_params[end])
                        if length(tys) != length(spec_params)
                            inst_str = string(inst)
                            throw(
                                AssertionError(
                                    lazy"""Enzyme internal error (length(tys) != length(flib.specTypes.parameters))
                                    tys=$tys
                                    flib=$flib
                                    inst=$inst_str
                                    offset=$gmo_offset
                                    start=$gmo_start
                                    """
                                )
                            )
                        end
                    end
                    tys = spec_params
                end
                if is_inactive(tys, world, method_table)
                    ofn = inst.parent.parent
                    mod = ofn.parent
                    inactive = LLVM.StringAttribute("enzyme_inactive", "")
                    push!(inst.function_attributes, inactive)
                    nofree = LLVM.EnumAttribute(:nofree)
                    push!(inst.function_attributes, nofree)
                    no_escaping_alloc =
                        LLVM.StringAttribute("enzyme_no_escaping_allocation")
                    push!(inst.function_attributes, no_escaping_alloc)
                end
            end
        end
    end

    return errors
end


# Whether `ptr` addresses an entry of the array a run-time rule returns in an augmented
# forward pass. `generic_setup` calls `runtime_generic_augfwd` (a dynamic call, also through
# `Base.invoke_in_world`) or `runtime_iterate_augfwd` (a splat, `Core._apply_iterate`) through `julia.call`, and the
# derivative loads the call's primal, shadows and tape from the array it returns. The
# shadow of an active result there is already a box the reverse pass writes into: the
# `Ref(make_zero(origRet))` that `augfwd_with_return` and `runtime_generic_augfwd` make.
function runtime_augfwd_result_entry(ptr::LLVM.Value, enzyme_ctx::EnzymeContext)
    while true
        if isa(ptr, LLVM.AddrSpaceCastInst) || isa(ptr, LLVM.BitCastInst)
            ptr = ptr.operands[1]
        elseif isa(ptr, LLVM.GetElementPtrInst)
            ops = ptr.operands
            for i in 2:length(ops)
                isa(ops[i], LLVM.ConstantInt) || return false
            end
            ptr = ops[1]
        else
            break
        end
    end
    isa(ptr, LLVM.CallInst) || return false
    fn = ptr.called_operand
    (isa(fn, LLVM.Function) && fn.name == "julia.call") || return false
    called = dynamic_call_operands(ptr)
    called === nothing && return false
    legal, callee = absint(ptr.arguments[first(called)], enzyme_ctx)
    legal || return false
    callee = unbind(callee)
    return callee === runtime_generic_augfwd || callee === runtime_iterate_augfwd
end

# The position of a value in nested aggregates. Shorten it with `Base.tail`: slicing with a
# range allocates an array of unknown type through `similar`, which a package that adds array
# types (CategoricalArrays) invalidates.
const AggregatePath = Tuple{Vararg{Int}}

function rewrite_union_returns_as_ref(enzymefn::LLVM.Function, off::Int64, world::UInt, width::Int, enzyme_ctx::EnzymeContext)
    todo = Tuple{LLVM.Value, AggregatePath}[]
    for b in enzymefn.blocks
        term = b.terminator
        if term isa LLVM.RetInst
            if width == 1
                push!(todo, (term.operands[1], off == -1 ? () : (off,)))
            else
                for i in 1:width
                    push!(todo, (term.operands[1], off == -1 ? (i,) : (off, i)))
                end
            end
        end
    end

    seen = Set{Tuple{LLVM.Value, AggregatePath}}()
    while length(todo) != 0
        cur, off = pop!(todo)

        while isa(cur, LLVM.AddrSpaceCastInst) # || isa(cur, LLVM.BitCastInst)
            cur = cur.operands[1]
        end

        if cur in seen
            continue
        end
        push!(seen, (cur, off))

        if isa(cur, LLVM.PHIInst)
            for (v, _) in cur.incoming
                push!(todo, (v, off))
            end
            continue
        end

        if isa(cur, LLVM.ExtractValueInst)
            noff = off
            for ind in cur.indices
                noff = (noff..., convert(Int, ind))
            end
            push!(todo, (cur.operands[1]::LLVM.Value, noff::AggregatePath))
            continue
        end

        if isa(cur, LLVM.InsertValueInst)
            @assert length(off) != 0
            @assert length(cur.indices) == 1

            ind = cur.indices[1]

            # if inserting at the current desired offset, we have found the value we need
            if ind == off[1]
                push!(todo, (cur.operands[2], Base.tail(off)))
                # otherwise it must be inserted at a different point
            else
                push!(todo, (cur.operands[1], off))
            end
            continue
        end

        if isa(cur, LLVM.CallInst)
            fn = cur.called_operand
            nm = ""
            if isa(fn, LLVM.Function)
                nm = fn.name
            end

            if nm == "julia.gc_alloc_obj"
                legal, Ty, byref = abs_typeof(cur, enzyme_ctx)
                @assert legal
                if !guaranteed_nonactive(Ty, world)
                    NTy = Base.RefValue{Ty}
                    @assert Core.sizeof(Ty) == Core.sizeof(NTy)
                    cur.operands[3] = unsafe_to_llvm(LLVM.IRBuilder(cur), NTy)
                end
                continue
            end
        end

        undefpoisonornull = isa(cur, LLVM.UndefValue) || isa(cur, LLVM.PointerNull)
        undefpoisonornull |= isa(cur, LLVM.PoisonValue)
        if undefpoisonornull
            continue
        end

        if isa(cur, LLVM.LoadInst)
            al = cur.operands[1]
            if isa(al, LLVM.AllocaInst)
                atodo = Tuple{LLVM.Value, AggregatePath, LLVM.Value}[]
                for u in al.uses
                    push!(atodo, (u.user, off, al))
                end
                while length(atodo) > 0
                    acur, aoff, prev = pop!(atodo)
                    if isa(acur, LLVM.LoadInst)
                        continue
                    end
                    if isa(acur, LLVM.StoreInst)
                        @assert acur.operands[2] == prev
                        push!(todo, (acur.operands[1], aoff))
                        continue
                    end
                    if isa(acur, LLVM.GetElementPtrInst)
                        aoff2 = aoff
                        @assert convert(Int, acur.operands[2]) == 0
                        match = true
                        for val in (convert(Int, op) for op in @view acur.operands[3:end])
                            @assert length(aoff) > 0
                            if val == aoff2[1]
                                aoff2 = Base.tail(aoff2)
                            else
                                match = false
                                break
                            end
                        end
                        if match
                            for u in acur.uses
                                push!(atodo, (u.user, aoff2, acur))
                            end
                        end
                        continue
                    end

                    throw(
                        AssertionError(
                            lazy"Enzyme Internal Error (rewrite_union_returns_as_ref[1])\n$(string(enzymefn))\nBAD\nacur=$(string(acur))\naoff=$aoff\nprev=$(string(prev))",
                        ),
                    )
                end
                continue
            elseif isa(al, LLVM.GlobalVariable)
                name_gv = al.name
                if haskey(JuliaGlobalNameMap, name_gv)
                    val = JuliaGlobalNameMap[name_gv]
                    if guaranteed_nonactive(Core.Typeof(val), world)
                        continue
                    end
                end
            elseif length(off) == 0 && runtime_augfwd_result_entry(al, enzyme_ctx)
                # A shadow a run-time rule returned, such as the result of a splat
                # `f(u..., vs...)` whose callee returns a float.
                continue
            end
        end

        if length(off) == 0 &&
                cur.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
            legal, typ, byref = abs_typeof(cur, enzyme_ctx)
            if legal
                if guaranteed_nonactive(typ, world)
                    continue
                end
            end
        end

        if isa(cur, LLVM.ConstantArray)
            push!(todo, (cur.elements[off[1]], Base.tail(off)))
            continue
        end

        if isa(cur, LLVM.CallInst)
            dest = cur.called_operand
            if isa(dest, LLVM.Function)
                fn = dest.name
                if fn == "julia.call" || fn == "julia.call2"
                    continue
                end
            end
        end

        throw(
            AssertionError(
                lazy"Enzyme Internal Error (rewrite_union_returns_as_ref[2])\n$(string(enzymefn))\ncur=$(string(cur))\noff=$off",
            ),
        )
    end
    return
end
