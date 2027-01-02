module JIT

using LLVM, LLVM.IR, LLVM.ORC
using Libdl
import LLVM: TargetMachine

import GPUCompiler
import ..Compiler
import ..Compiler: API, cpu_name, cpu_features

export get_trampoline

struct CompilerInstance
    jit::LLVM.JuliaOJIT
    # The JITDylib that defines the globals of Enzyme. `lookup(name)` also uses it.
    # Before Julia 1.14, this is the one JITDylib that Julia's JIT gives to its users. Enzyme
    # adds each module to it. Since Julia 1.14, this is a JITDylib that only has the globals
    # of Enzyme, and each module has its own JITDylib that resolves names in it (see `dylib`).
    jd::LLVM.JITDylib
    lctm::Union{LLVM.LazyCallThroughManager, Nothing}
    ism::Union{LLVM.IndirectStubsManager, Nothing}
end

function LLVM.dispose(ci::CompilerInstance)
    if ci.ism !== nothing
        dispose(ci.ism)
    end
    if ci.lctm !== nothing
        dispose(ci.lctm)
    end
    dispose(ci.jit)
    return nothing
end

const jit = Ref{CompilerInstance}()
const tm = Ref{TargetMachine}() # for opt pipeline

# The JIT is set up the first time the compiler is used, see
# `Compiler.ensure_compiler_init!`; every accessor of it goes through that.
function get_tm()
    Compiler.ensure_compiler_init!()
    return tm[]
end
function get_jit()
    Compiler.ensure_compiler_init!()
    return jit[].jit
end
function get_instance()
    Compiler.ensure_compiler_init!()
    return jit[]
end

const hnd_string_map = Dict{String, Ref{Ptr{Cvoid}}}()
const hnd_int_map = Dict{Int, Ref{Ptr{Cvoid}}}()
# Held only to look up or add a handle cell: derivatives can compile beside each other (see
# `Compiler.cached_compilation`), and a spin lock is safe to take in a generator.
const hnd_lock = Threads.SpinLock()

function handle_cell!(map::Dict{K, Ref{Ptr{Cvoid}}}, key::K) where {K}
    lock(hnd_lock)
    try
        cell = get(map, key, nothing)
        if cell === nothing
            cell = Ref{Ptr{Cvoid}}(C_NULL)
            map[key] = cell
        end
        return cell
    finally
        unlock(hnd_lock)
    end
end

function fix_ptr_lookup(name::String)
    if startswith(name, "ejlstr\$") || startswith(name, "ejlptr\$")
        _, fname, arg1 = split(name, "\$"; limit = 3)
        if startswith(name, "ejlstr\$")
            hnd_cache = handle_cell!(hnd_string_map, String(arg1))
        else
            arg1 = parse(Int, arg1)
            hnd_cache = handle_cell!(hnd_int_map, arg1)
            arg1 = reinterpret(Ptr{Cchar}, arg1)
        end
        return @ccall jl_load_and_lookup(arg1::Cstring, fname::Cstring, hnd_cache::Ptr{Cvoid})::Ptr{Cvoid}
    end
    return nothing
end

# Define `name` in the JIT as the address of the symbol with that name in the process.
function define_absolute_symbol(jd, lljit, name::String)
    ptr = LLVM.find_symbol(name)
    if ptr !== C_NULL
        define!(jd, absolute_symbols(mangle(lljit, name) => ptr))
        return true
    end
    return false
end

# Define `name` in `jd` as the address that the name has in Julia's own JITDylib. This is for
# a name that Julia defines there only, which the JITDylibs of Enzyme thus do not resolve.
function define_julia_jit_symbol(jd, lljit, name::String)
    julia_jd = something(LLVM.lookup_dylib(lljit.execution_session, "JuliaOJIT"))
    addr = try
        LLVM.lookup(lljit, julia_jd, name, true)
    catch err
        err isa LLVM.LLVMException || rethrow()
        return false
    end
    define!(jd, absolute_symbols(mangle(lljit, name) => pointer(addr)))
    return true
end

function setup_globals()
    opt_level = Base.JLOptions().opt_level
    if opt_level < 2
        optlevel = LLVM.CodeGenOptLevel.None
    elseif opt_level == 2
        optlevel = LLVM.CodeGenOptLevel.Default
    else
        optlevel = LLVM.CodeGenOptLevel.Aggressive
    end

    lljit = JuliaOJIT()

    tempTM = LLVM.JITTargetMachine(;
        triple = lljit.triple, cpu = cpu_name(), features = cpu_features(), opt_level = optlevel
    )
    LLVM.asm_verbosity!(tempTM, true)
    tm[] = tempTM

    es = lljit.execution_session

    # `jd_globals` is the JITDylib that defines the globals of Enzyme for each module.
    @static if VERSION >= v"1.14.0-DEV.2171"
        # Each JITDylib that Julia's JIT creates resolves the names of Julia and the symbols
        # of the process (JuliaLang/julia#60988), but not the names in a JITDylib of a
        # different user. `dylib` adds this JITDylib to the link order of each JITDylib that
        # Enzyme creates.
        jd_globals = JITDylib(lljit, "enzyme.globals")
        # Julia compiles the thunks of the `InlineABI` in its own JITDylib, and these thunks
        # refer to the globals of Enzyme. Julia's JITDylib resolves a name in the JITDylibs
        # of its link order in sequence, so it uses `jd_globals` only for a name that Julia
        # does not define.
        LLVM.add_to_link_order!(something(LLVM.lookup_dylib(es, "JuliaOJIT")), jd_globals)
    else
        # Julia's JIT has one JITDylib for all its users.
        jd_globals = lljit.external_dylib
        LLVM.add!(jd_globals, DynamicLibrarySearchGenerator(lljit))
    end

    try
        lctm = LLVM.LocalLazyCallThroughManager(lljit.triple, es)
        ism = LLVM.LocalIndirectStubsManager(lljit.triple)
        jit[] = CompilerInstance(lljit, jd_globals, lctm, ism)
    catch err
        @warn "OrcV2 initialization failed with" err
        jit[] = CompilerInstance(lljit, jd_globals, nothing, nothing)
    end

    # Precompile workloads create the JIT before __init__ runs. Register the well-known
    # Julia values here too, so every module can refer to their canonical names.
    hnd = unsafe_load(cglobal(:jl_libjulia_handle, Ptr{Cvoid}))
    pairs = Pair{LLVMSymbol, Ptr{Cvoid}}[]
    for k in keys(Compiler.JuliaGlobalNameMap)
        ptr = unsafe_load(Base.reinterpret(Ptr{Ptr{Cvoid}}, Libdl.dlsym(hnd, k)))
        push!(pairs, mangle(lljit, "ejl_" * k) => ptr)
    end
    for (k, v) in Compiler.JuliaEnzymeNameMap
        ptr = Compiler.unsafe_to_ptr(Compiler.unbind(v))
        push!(pairs, mangle(lljit, "ejl_" * k) => ptr)
    end
    define!(jd_globals, absolute_symbols(pairs))

    return jd_globals, lljit
end

# Return the JITDylib to add one module to.
#
# Since Julia 1.14 (JuliaLang/julia#60988), each call creates a new JITDylib. The new JITDylib
# resolves the names that Julia and the process define, and the globals of Enzyme, because
# the JITDylib of `setup_globals` is in its link order. No other JITDylib
# resolves the names that the module defines. Thus two modules can define the same name. Each
# module must define all other names that it refers to. Julia's codegen gives names that are
# unique only in one module (JuliaLang/julia#60031).
#
# Before Julia 1.14, Julia's JIT has one JITDylib for all its users. There, Julia's codegen
# gives names that are unique in the session.
function dylib()
    compiler = get_instance()
    @static if VERSION >= v"1.14.0-DEV.2171"
        jd = JITDylib(compiler.jit, "enzyme")
        LLVM.add_to_link_order!(jd, compiler.jd)
        return jd
    else
        return compiler.jd
    end
end

# Enzyme's C entry points. Those of the pool of Reverse caches in native memory (repairs `tape_pool`,
# `thread_tape_pool` and `tape_pool_realloc`) and of the pool of Reverse caches of Julia
# references (repair `tracked_tape_pool`): `@cfunction`s of `tape_pool_malloc`, `tape_pool_free`,
# `tape_pool_realloc`, `tracked_tape_take`, `tracked_tape_give` and `tracked_tape_copy`, which
# derivatives call by name. So are the walks that look for an array behind an object
# (`enter_overwrites_behind` and `enter_overwrites_between`), and the search for an error of
# Enzyme that a `catch` is about to drop (`swallowed_error`).
#
# Before Julia 1.12, a `@cfunction` compiled into a package image or a system image calls its
# target through `jl_apply_generic`, boxing each argument and result that is not a Julia
# object: the size and both pointers, 48 bytes per malloc/free pair, on every gradient that
# pools a cache. It is slow even where nothing is boxed, as for a cache of references, which a
# gradient may take and give back for each reference its loops keep.
# Julia generates such a `jlcapi` wrapper without looking up the target's code
# (`gen_cfun_wrapper` needs `params.cache`, which only its JIT sets). A `@cfunction` compiled
# in the running session calls the target directly. So on these versions `__init__` evaluates
# a thunk, lowered when the image is written; no image keeps a thunk's code. It is evaluated in
# `Main`, since Julia refuses an `eval` into Enzyme's modules while a package that loads
# Enzyme is precompiled; the thunk holds the functions themselves, not names to resolve there.
# A function holding the `@cfunction`s, compiled at load, would be compiled into a system
# image (or this package's image) by anything that precompiles it.
@static if VERSION < v"1.12-"
    cfunction_expr(f, rt, at...) =
        Expr(:cfunction, Ptr{Cvoid}, QuoteNode(f), rt, Expr(:call, GlobalRef(Core, :svec), at...), QuoteNode(:ccall))

    const ENTRY_POINTS = Meta.lower(
        @__MODULE__,
        Expr(
            :tuple,
            cfunction_expr(Compiler.tape_pool_malloc, Ptr{Cvoid}, Csize_t),
            cfunction_expr(Compiler.tape_pool_free, Cvoid, Ptr{Cvoid}),
            cfunction_expr(Compiler.tape_pool_realloc, Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
            cfunction_expr(Compiler.tracked_tape_take, Any, Any),
            cfunction_expr(Compiler.tracked_tape_give, Cvoid, Any),
            cfunction_expr(Compiler.tracked_tape_copy, Cvoid, Any, Any, Csize_t),
            cfunction_expr(Compiler.tape_scope_enter, Cvoid, Ptr{UInt}),
            cfunction_expr(Compiler.tape_scope_malloc, Ptr{Cvoid}, Csize_t, Ptr{UInt}),
            cfunction_expr(Compiler.enter_overwrites_behind, Int, Any, Ptr{Int}, Int, Ptr{UInt}, Int),
            cfunction_expr(Compiler.enter_overwrites_between, Int, Any, Ptr{Int}, Any, Ptr{Int}),
            cfunction_expr(Compiler.swallowed_error, Any, Int),
            cfunction_expr(Compiler.lost_shadows, Any, Any, Any, Any, Int),
            cfunction_expr(Compiler.lost_derivative, Int, Any),
        ),
    )::Expr

    # The first use of the JIT can be in a generated function. Julia forbids
    # eval there, so obtain the pointers before running the precompile workload
    # and again when the package image loads in a new process.
    const RUNTIME_ENTRY_POINTS = Ref{NTuple{13, Ptr{Cvoid}}}()

    function prepare_entry_points!()
        # `eval` rewrites a thunk's code in place (it evaluates the argument types), so it gets
        # a copy.
        thunk = Expr(:thunk, copy(ENTRY_POINTS.args[1]::Core.CodeInfo))
        RUNTIME_ENTRY_POINTS[] = Core.eval(Main, thunk)::NTuple{13, Ptr{Cvoid}}
        return nothing
    end
    entry_points() = RUNTIME_ENTRY_POINTS[]
else
    prepare_entry_points!() = nothing
    entry_points() = (
        @cfunction(Compiler.tape_pool_malloc, Ptr{Cvoid}, (Csize_t,)),
        @cfunction(Compiler.tape_pool_free, Cvoid, (Ptr{Cvoid},)),
        @cfunction(Compiler.tape_pool_realloc, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t)),
        @cfunction(Compiler.tracked_tape_take, Any, (Any,)),
        @cfunction(Compiler.tracked_tape_give, Cvoid, (Any,)),
        @cfunction(Compiler.tracked_tape_copy, Cvoid, (Any, Any, Csize_t)),
        @cfunction(Compiler.tape_scope_enter, Cvoid, (Ptr{UInt},)),
        @cfunction(Compiler.tape_scope_malloc, Ptr{Cvoid}, (Csize_t, Ptr{UInt})),
        @cfunction(Compiler.enter_overwrites_behind, Int, (Any, Ptr{Int}, Int, Ptr{UInt}, Int)),
        @cfunction(Compiler.enter_overwrites_between, Int, (Any, Ptr{Int}, Any, Ptr{Int})),
        @cfunction(Compiler.swallowed_error, Any, (Int,)),
        @cfunction(Compiler.lost_shadows, Any, (Any, Any, Any, Int)),
        @cfunction(Compiler.lost_derivative, Int, (Any,)),
    )
end

function init!()
    jd_globals, lljit = setup_globals()

    if Sys.iswindows() && Int === Int64
        # TODO can we check isGNU?
        define_absolute_symbol(jd_globals, lljit, "___chkstk_ms")
    end

    @static if VERSION >= v"1.14.0-DEV.2171"
        # `LowerPTLS` calls `jl_get_pgcstack_resolved` to get the pgcstack on a platform
        # where it cannot read the thread pointer inline (Windows, x86_64 macOS). The
        # process does not export this name: Julia defines it as the getter that it picked
        # at startup, and only in its own JITDylib.
        define_julia_jit_symbol(jd_globals, lljit, "jl_get_pgcstack_resolved")
    end

    pairs = Pair{LLVMSymbol, Ptr{Cvoid}}[]
    # The pools of Reverse caches, which derivatives call by name.
    malloc_ptr, free_ptr, realloc_ptr, take_ptr, give_ptr, copy_ptr, enter_ptr, scope_malloc_ptr, behind_ptr, between_ptr,
        swallowed_ptr, shadows_ptr, lost_ptr = entry_points()
    Compiler.reset_tape_pool!()
    if Compiler.tape_pool_supported()
        push!(pairs, mangle(lljit, "enzyme_tape_pool_malloc") => malloc_ptr)
        push!(pairs, mangle(lljit, "enzyme_tape_pool_free") => free_ptr)
        push!(pairs, mangle(lljit, "enzyme_tape_pool_realloc") => realloc_ptr)
        push!(pairs, mangle(lljit, Compiler.TAPE_SCOPE_MALLOC) => scope_malloc_ptr)
    end
    # A derivative borrows the workspace its caches of either kind come from.
    push!(pairs, mangle(lljit, Compiler.TAPE_SCOPE_ENTER) => enter_ptr)
    Compiler.reset_tracked_tape_pool!()
    Compiler.reset_unread_shadows!()
    push!(pairs, mangle(lljit, Compiler.TRACKED_TAPE_TAKE) => take_ptr)
    push!(pairs, mangle(lljit, Compiler.TRACKED_TAPE_GIVE) => give_ptr)
    push!(pairs, mangle(lljit, Compiler.TRACKED_TAPE_COPY) => copy_ptr)
    # The walks that look for an array behind an object.
    push!(pairs, mangle(lljit, Compiler.OVERWRITES_BEHIND) => behind_ptr)
    push!(pairs, mangle(lljit, Compiler.OVERWRITES_BETWEEN) => between_ptr)
    # The search for an error of Enzyme that a `catch` is about to drop.
    push!(pairs, mangle(lljit, Compiler.SWALLOWED_ERROR) => swallowed_ptr)
    # The note of the shadows that a `try` changed and lost, and the search for a derivative in them.
    push!(pairs, mangle(lljit, Compiler.LOST_SHADOWS) => shadows_ptr)
    push!(pairs, mangle(lljit, Compiler.LOST_DERIVATIVE) => lost_ptr)
    define!(jd_globals, absolute_symbols(pairs))

    # A process that generates output runs its `atexit` hooks before it compiles that output
    # (`jl_atexit_hook`), and the generated functions of Enzyme compile then: the target
    # machine must outlive the hooks there.
    if !Compiler.generating_output()
        atexit() do
            dispose(tm[])
        end
    end
    return nothing
end

function move_to_threadsafe(ir)
    LLVM.verify(ir) # try to catch broken modules

    # So 1. serialize the module, and 2. deserialize it in the new context and wrap it by a
    # ThreadSafeModule. `parse` makes the module in the active context, which is still that of
    # `ir`: `ThreadSafeModule` would have to serialize and parse the module a second time.
    return @dispose buf = convert(MemoryBuffer, ir) ctx = ThreadSafeContext() begin
        LLVM.activate(LLVM.context(ctx))
        mod = try
            parse(LLVM.Module, buf)
        finally
            LLVM.deactivate(LLVM.context(ctx))
        end
        ThreadSafeModule(mod)
    end
end

function add_trampoline!(jd, (lljit, lctm, ism), entry, target)
    flags = SymbolFlags(callable = true, exported = true)
    mu = lazy_reexports(lctm, ism, jd, [mangle(lljit, entry) => (mangle(lljit, target), flags)])
    define!(jd, mu)

    return LLVM.lookup(lljit, jd, entry)
end

function prepare!(mod)
    Compiler.modern_write_barriers!(mod)
    # If Julia compiles this module (the `llvmcall` ABIs), the LateLowerGCFrame pass of
    # Julia runs on it and the Enzyme pipeline does not. Mark the return roots and
    # preserve safepoint memory effects here also.
    Compiler.preserve_safepoint_effects!(mod)
    Compiler.decay_tracked_geps!(mod)
    if Compiler.RETURN_ROOTS_ATTRIBUTE
        for f in mod.functions
            Compiler.mark_return_roots!(f)
        end
    end
    # On Windows, LLVM's GlobalOpt demotes internal functions to `private` linkage,
    # which emits no object symbol. Julia's per-symbol Win64 JIT unwind registrar
    # (create_PRUNTIME_FUNCTION) then skips those functions, so their frames get no
    # RUNTIME_FUNCTION and a fault (e.g. a GC safepoint) landing on one defeats
    # Windows exception dispatch. Promote them back to `internal` here -- the last
    # step before JIT emission, after all optimization -- so they keep a local
    # symbol and get registered. See EnzymeAD/Enzyme.jl#3374.
    if Sys.iswindows()
        for f in mod.functions
            if !LLVM.isdeclaration(f) && f.linkage == LLVM.Linkage.Private
                f.linkage = LLVM.Linkage.Internal
            end
        end
    end
    for f in collect(mod.functions)
        ptr = fix_ptr_lookup(f.name)
        if ptr === nothing
            continue
        end
        ptr = reinterpret(UInt, ptr)
        ptr = LLVM.ConstantInt(ptr)
        ptr = LLVM.const_inttoptr(ptr, LLVM.PointerType(f.function_type))
        replace_uses!(f, ptr)
        Compiler.eraseInst(mod, f)
    end
    return
end

"""
    exported_linkage(linkage)

Whether a definition with `linkage` becomes a global symbol of the object file it is emitted
into. `available_externally` emits no code, and `appending` belongs to the `llvm.*` globals.
"""
exported_linkage(linkage::LLVM.API.LLVMLinkage) = linkage in (
    LLVM.API.LLVMExternalLinkage,
    LLVM.API.LLVMLinkOnceAnyLinkage,
    LLVM.API.LLVMLinkOnceODRLinkage,
    LLVM.API.LLVMWeakAnyLinkage,
    LLVM.API.LLVMWeakODRLinkage,
    LLVM.API.LLVMCommonLinkage,
    LLVM.API.LLVMDLLExportLinkage,
)

"""
    export_only!(mod, name)

Give every definition in `mod` other than the function `name` internal linkage, so that the
object emitted from `mod` defines no global symbol but `name`.

A trampoline's materializer emits its module through `IRCompileLayer` against a
materialization responsibility that covers `name` alone. Julia's object layer does not claim
the other global symbols an object defines (`AutoClaimObjectSymbols` is off), yet it resolves
every one of them through that responsibility, and a release build of LLVM looks the
unclaimed ones up in the dylib's symbol table without checking that they are there: it reads
and writes past the end of the table. A derivative module carries such definitions, for
example the `libname_<function>_<n>` global Julia 1.10 and 1.12 keep for each `ccall` whose
library is a run-time value (SpecialFunctions' `erfcx` reaches one), and they are only ever
used inside the module.
"""
function export_only!(mod::LLVM.Module, name::String)
    for gv in mod.globals
        LLVM.isdeclaration(gv) && continue
        startswith(gv.name, "llvm.") && continue
        exported_linkage(gv.linkage) || continue
        gv.linkage = LLVM.Linkage.Internal
    end
    for fn in mod.functions
        LLVM.isdeclaration(fn) && continue
        fn.name == name && continue
        exported_linkage(fn.linkage) || continue
        fn.linkage = LLVM.Linkage.Internal
    end
    alias = LLVM.API.LLVMGetFirstGlobalAlias(mod)
    while alias != C_NULL
        if exported_linkage(LLVM.API.LLVMGetLinkage(alias))
            LLVM.API.LLVMSetLinkage(alias, LLVM.API.LLVMInternalLinkage)
        end
        alias = LLVM.API.LLVMGetNextGlobalAlias(alias)
    end
    return nothing
end

function get_trampoline(job)
    compiler = get_instance()
    lljit = compiler.jit
    lctm = compiler.lctm
    ism = compiler.ism

    if lctm === nothing || ism === nothing
        error("Delayed compilation not available.")
    end

    mode = job.config.params.mode
    use_primal = mode == API.DEM_ReverseModePrimal

    jd = dylib()

    sym = String(gensym(:func))
    _sym = String(gensym(:func))
    addr = add_trampoline!(jd, (lljit, lctm, ism), _sym, sym)

    # 3. add MU that will call back into the compiler
    function materialize(mr)
        # Rename adjointf to match target_sym
        # Really we should do:
        # Create a re-export for a unique name, and a custom materialization unit that makes the deferred decision. E.g. add "foo" -> "my_deferred_decision_sym.1". Then define a CustomMU whose materialization method looks like:
        # 1. Make the runtime decision about what symbol should implement "foo". Let's call this "foo.rt.impl".
        # 2 Add a module defining "foo.rt.impl" to the JITDylib.
        # 2. Call MR.replace(symbolAliases({"my_deferred_decision_sym.1" -> "foo.rt.impl"})).
        GPUCompiler.JuliaContext() do ctx
            mod, edges, adjoint_name, primal_name = Compiler._thunk(job)
            # Tell a running report what was compiled (see `derivative_report`). Later calls
            # through the trampoline are not seen: they share their code with device kernels.
            record, ir = Compiler.compiled_derivative_record(job, mod)
            Compiler.publish_derivative_record!(record, ir, pointer(addr), nothing)
            func_name = use_primal ? primal_name : adjoint_name
            other_name = !use_primal ? primal_name : adjoint_name

            func = mod.functions[func_name]
            func.name = sym

            if other_name !== nothing
                # Otherwise MR will complain -- we could claim responsibility,
                # but it would be nicer if _thunk just codegen'd the half
                # we need.
                other_func = mod.functions[other_name]
                Compiler.eraseInst(mod, other_func)
            end
            # The materialization responsibility covers `sym` alone.
            export_only!(mod, sym)

            prepare!(mod)
            tsm = move_to_threadsafe(mod)
            dispose(mod)

            emit!(lljit.ir_compile_layer, mr, tsm)
        end
        return nothing
    end

    function discard(jd, sym) end

    flags = SymbolFlags(callable = true, exported = true)
    symbols = [mangle(lljit, sym) => flags]

    mu = CustomMaterializationUnit(sym, symbols, materialize, discard)
    define!(jd, mu)
    return addr
end

function add!(mod)
    prepare!(mod)
    lljit = get_jit()
    jd = dylib()
    tsm = move_to_threadsafe(mod)
    LLVM.add!(lljit, jd, tsm)
    return jd
end

function lookup(name)
    compiler = get_instance()
    return LLVM.lookup(compiler.jit, compiler.jd, name)
end

function lookup(jd::JITDylib, name)
    return LLVM.lookup(get_jit(), jd, name)
end

end # module
