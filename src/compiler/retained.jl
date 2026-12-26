# Derivatives kept in package images.
#
# A package image holds Julia's native code for what a package compiled while it precompiled,
# but a derivative is not Julia's code: Enzyme compiles it itself and hands it to a JIT, and
# the code holds the addresses of the Julia objects and C functions it refers to. Those mean
# nothing to another process, which is why a derivative compiled while an image is written
# used to be dropped and compiled again at its first call in every later session.
#
# While an image is written, the generator of `thunk` compiles the derivative with every
# reference by name instead (`retained_derivative`) and emits an object file, which goes into
# the image inside the `LazyThunk` that the generated code holds. The first call in a later
# session links that object into the JIT and resolves the names against that session
# (`materialize_retained`), which compiles nothing. The code holds no data: the arguments,
# their values and their sizes are inputs as they always are.
#
# Whether the object may still be used is decided by Julia, and not by anything here. The
# generated code carries the derivative's edges, Julia checks those when it loads the image,
# and an invalidated `CodeInstance` is not used: the code is inferred again, its generator
# makes a cell with nothing retained, and the derivative compiles at its first call. What
# Julia cannot know about, the process the object was compiled for, is in `conditions`. The
# generated code holds an edge on nothing else: it reaches the compiler by a dynamic call (see
# `in_calling_world`), so that invalidating the compiler does not cost the derivative.

"""
    RetainDerivatives

Whether a derivative compiled while a package image is written is kept in the image. Set it
in the package before the workload to keep them out.
"""
const RetainDerivatives = Ref(true)

"""
    retains_derivatives(job)

Whether `job` should be compiled for keeping in the package image being written. Only the
FFI ABI on the host holds a derivative by an address the JIT hands out.
"""
function retains_derivatives(@nospecialize(job::CompilerJob))::Bool
    return retention_supported() && RetainDerivatives[] && generating_output() &&
        Base.JLOptions().incremental != 0 &&
        job.config.params.ABI <: FFIABI &&
        job.config.target isa EnzymeTarget
end

"""
    retention_supported()

Whether this platform keeps derivatives in package images at all: x86-64 Linux with GPUCompiler
2 on Julia 1.10, 1.12 or 1.13, which is where linking an object has been measured.
"""
retention_supported()::Bool = HAS_GPUCOMPILER_2 && Sys.islinux() && Sys.ARCH === :x86_64 && VERSION.minor in (10, 12, 13)

"""
    ForeignAddress(symbol, library)

A C symbol of a shared library, the address of which a retained derivative refers to.
"""
struct ForeignAddress
    symbol::String
    library::String
end

@static if HAS_GPUCOMPILER_2
    const RetainedRelocation = GPUCompiler.Relocation
else
    const RetainedRelocation = Any
end

"""
    RetainedDerivative

The machine code of a derivative compiled while a package image was written, and what it
takes to use it in another process.

- `conditions`: the facts about the process that the code depends on (see
  [`retention_conditions`](@ref)).
- `object`: the object file.
- `adjoint`, `primal`: the names of its entry points.
- `TapeType`, `edges`, `activity_deps`: as in a [`CompileResult`](@ref).
- `relocations`: the words of its data to write (a slot holding a Julia value).
- `values`: symbols that stand for the address of a Julia value.
- `foreign`: symbols that stand for the address of a C function.
- `by_threads`: whether the number of threads decided anything in its code: whether it
  accumulates into shadow memory atomically (see `atomic_add_by_threads`), or whether a
  derivative linked into it does (see `ForSeveralThreads`).
- `findings`: what the code calls (see [`scan_derivative`](@ref)), for a
  [`derivative_report`](@ref) in the session that links it: that session has no module to
  read. `nothing` if the scan failed, and `findings_note` then says why.
"""
struct RetainedDerivative
    conditions::String
    object::Vector{UInt8}
    adjoint::String
    primal::Union{Nothing, String}
    TapeType::Type
    edges::Vector{Any}
    activity_deps::Vector{Any}
    relocations::Vector{RetainedRelocation}
    values::Vector{Pair{String, Any}}
    foreign::Vector{Pair{String, ForeignAddress}}
    by_threads::Bool
    findings::Union{Nothing, Vector{DerivativeFinding}}
    findings_note::String
end

"""
    RetainedDerivatives(serial, threaded)

What an image keeps of one derivative, or why it does not. A derivative accumulates into
shadow memory atomically when it runs with more than one thread (see `atomic_add_for`), and an
image is written with one thread, so a job that leaves that choice open has two: `serial` and
`threaded`. Either is a [`RetainedDerivative`](@ref) or the reason there is none. The second
is the whole derivative as a process with several threads compiles it, the derivatives linked
into it included (see `ForSeveralThreads`).

A job in whose code the number of threads decides nothing has one, in `serial`, and `threaded`
is `nothing`: one compiled with `set_atomic_add`, or a callee that inherits plain accumulation
through dynamic dispatch, that runs no threaded loop and has no derivative with the default
setting linked into it.
"""
struct RetainedDerivatives
    serial::Union{RetainedDerivative, String}
    threaded::Union{RetainedDerivative, String, Nothing}
end

# libEnzyme's options that change the code it generates, and that Enzyme's API can set.
const RETAINED_LIBENZYME_OPTIONS = (
    :EnzymeFastMath,
    :EnzymeStrictAliasing,
    :EnzymeInline,
    :EnzymeZeroCache,
    :EnzymeNonPower2Cache,
    :EnzymeJuliaAddrLoad,
)

"""
    retention_conditions()

The facts about this process that the machine code of a derivative depends on and that Julia
does not check when it loads a package image: the CPU it was compiled for, the offset of the
thread-local storage it reads the task through, the library that differentiated it, and the
options that library and Enzyme were set to. Julia itself checks the rest: an image is only
loaded by the Julia, the packages and the options it was written with.
"""
function retention_conditions()::String
    io = IOBuffer()
    print(io, cpu_name(), '|', cpu_features(), '|')
    print(io, unsafe_load(cglobal(:jl_tls_offset, Int)), '|')
    print(io, Enzyme_jll.libEnzyme_path, '|')
    print(io, RunAttributor[], '|', RunAttributorAfterAD[], '|', UnfoldDataPhiLoads[], '|', SplitRecordLoads[], '|', ForwardSlotFields[], '|')
    handle = Libdl.dlopen(API.libEnzyme)
    for option in RETAINED_LIBENZYME_OPTIONS
        print(io, Int(API.EnzymeGetCLBool(Libdl.dlsym(handle, option))), ',')
    end
    return String(take!(io))
end

# Addresses of the values `unsafe_to_ptr` handed out while an image is written, for finding
# them again in a module. It does not survive the process, and it is not kept at all outside
# of writing an image.
function captured_address_value(addr::UInt)
    lock(Enzyme.captured_constants_lock)
    try
        return get(Enzyme.captured_addresses, addr, nothing)
    finally
        unlock(Enzyme.captured_constants_lock)
    end
end

struct SymbolAddressInfo
    fname::Cstring
    fbase::Ptr{Cvoid}
    sname::Cstring
    saddr::Ptr{Cvoid}
end

"""
    foreign_address(addr)::Union{ForeignAddress, Nothing}

The symbol of a shared library that `addr` is exactly the address of, if any. A library may be
at another address in another process, but its symbols keep their names.
"""
function foreign_address(addr::UInt)::Union{ForeignAddress, Nothing}
    info = Ref{SymbolAddressInfo}()
    ptr = Ptr{Cvoid}(addr)
    found = ccall(:dladdr, Cint, (Ptr{Cvoid}, Ptr{SymbolAddressInfo}), ptr, info)
    found == 0 && return nothing
    info[].fname == C_NULL && return nothing
    library = unsafe_string(info[].fname)
    # An ELF indirect function can resolve to a hidden implementation (glibc's memchr,
    # for example), so dladdr knows its library but not its exported name. The FFI map
    # already records the addresses Enzyme resolves by name; use that same information
    # here, and verify the name in this library before keeping it for another process.
    symbol = if info[].saddr == ptr && info[].sname != C_NULL
        unsafe_string(info[].sname)
    else
        get(FFI.ptr_map, ptr, nothing)
    end
    symbol === nothing && return nothing
    resolve_symbol_name(symbol, library, ptr) === :match || return nothing
    return ForeignAddress(symbol, library)
end

# The constant expressions `inttoptr (iN <address> to T)` reachable from the constant `c`.
function collect_inttoptrs!(found::Dict{LLVM.API.LLVMValueRef, LLVM.Value}, seen::Set{LLVM.API.LLVMValueRef}, @nospecialize(c::LLVM.Value))
    if c isa LLVM.ConstantExpr
        c.ref in seen && return
        push!(seen, c.ref)
        if c.opcode == LLVM.Opcode.IntToPtr
            c.operands[1] isa LLVM.ConstantInt && (found[c.ref] = c)
            return
        end
        for op in c.operands
            collect_inttoptrs!(found, seen, op)
        end
    elseif c isa LLVM.ConstantStruct || c isa LLVM.ConstantArray || c isa LLVM.ConstantVector
        c.ref in seen && return
        push!(seen, c.ref)
        for op in c.operands
            collect_inttoptrs!(found, seen, op)
        end
    end
    return
end

function module_inttoptrs(mod::LLVM.Module)::Vector{LLVM.Value}
    found = Dict{LLVM.API.LLVMValueRef, LLVM.Value}()
    seen = Set{LLVM.API.LLVMValueRef}()
    for gv in mod.globals
        init = gv.initializer
        init === nothing || collect_inttoptrs!(found, seen, init)
    end
    for fn in mod.functions, bb in fn.blocks, inst in bb.instructions, op in inst.operands
        op isa LLVM.Constant && collect_inttoptrs!(found, seen, op)
    end
    return collect(values(found))
end

# Below this no address is ever mapped; it is where Julia's small type tags and sentinels live.
const RETAINED_FIRST_ADDRESS = UInt(4096)

"""
    RetainedSymbols

The names a module being compiled for an image uses in place of addresses.
"""
mutable struct RetainedSymbols
    const prefix::String
    const values::Vector{Pair{String, Any}}
    const foreign::Vector{Pair{String, ForeignAddress}}
    # One global per object: LLVM folds a comparison of two different globals to false.
    const by_value::IdDict{Any, String}
    const by_address::Dict{UInt, String}
    count::Int
end
RetainedSymbols(prefix::String) = RetainedSymbols(prefix, Pair{String, Any}[], Pair{String, ForeignAddress}[], IdDict{Any, String}(), Dict{UInt, String}(), 0)

function new_address_global!(mod::LLVM.Module, symbols::RetainedSymbols)::String
    symbols.count += 1
    name = symbols.prefix * "addr" * string(symbols.count)
    gv = LLVM.GlobalVariable(mod, LLVM.StructType(LLVM.LLVMType[]), name)
    gv.metadata["enzyme_ta_norecur"] = LLVM.MDNode(LLVM.Metadata[])
    gv.metadata["enzyme_inactive"] = LLVM.MDNode(LLVM.Metadata[])
    return name
end

"""
    symbolic_addresses!(mod, symbols)

Replace every literal address in `mod` with a global that the process linking the code gives
that address, and record what it is the address of in `symbols`: a Julia value `unsafe_to_ptr`
gave out, or a symbol of a shared library. Throw an error for any other address.
"""
function symbolic_addresses!(mod::LLVM.Module, symbols::RetainedSymbols)
    for expr in module_inttoptrs(mod)
        addr = convert(UInt, expr.operands[1])
        addr < RETAINED_FIRST_ADDRESS && continue
        name = get(symbols.by_address, addr, nothing)
        if name === nothing
            val = captured_address_value(addr)
            if val !== nothing
                value = something(val)
                name = get(symbols.by_value, value, nothing)
                if name === nothing
                    name = new_address_global!(mod, symbols)
                    symbols.by_value[value] = name
                    push!(symbols.values, name => value)
                end
            else
                foreign = foreign_address(addr)
                foreign === nothing && error("the address $(repr(addr)) in `$(string(expr))` is neither a Julia value Enzyme inserted nor a symbol of a library")
                name = new_address_global!(mod, symbols)
                push!(symbols.foreign, name => foreign)
            end
            symbols.by_address[addr] = name
        end
        replace_uses!(expr, LLVM.const_pointercast(mod.globals[name], expr.value_type))
    end
    return nothing
end

"""
    symbolic_inserted_values!(mod, inserted, symbols)

Record what each global `ejl_<key>` that the compilation inserted into `mod` stands for (see
`insert_julia_value!`), where [`bake_inserted_values!`](@ref) would write in its address.
"""
function symbolic_inserted_values!(mod::LLVM.Module, inserted::Dict{String, Any}, symbols::RetainedSymbols)
    for (key, val) in inserted
        name = "ejl_" * key
        haskey(mod.globals, name) || continue
        value = unbind(val)
        symbols.by_value[value] = name
        push!(symbols.values, name => value)
    end
    return nothing
end

"""
    finish_retained_module!(mod, symbols, relocs, entries)

Make the optimized `mod` fit to emit as an object for any process: every name it defines or
that this process's JIT would resolve specially is unique to this object, and what the loader
writes into is a definition it can find (see `GPUCompiler.emit_patchable_relocations!`). Return
the records that are left, and the new names of `entries`.
"""
function finish_retained_module!(mod::LLVM.Module, symbols::RetainedSymbols, relocs, entries::Vector{String})
    prefix = symbols.prefix

    # What optimization left unused needs no word.
    for rec in copy(relocs.records)
        haskey(mod.globals, rec.name) || continue
        gv = mod.globals[rec.name]
        if isempty(gv.uses)
            LLVM.erase!(gv)
        end
    end
    GPUCompiler.prune_dead_relocations!(mod, relocs)

    for fn in mod.functions
        name = fn.name
        if startswith(name, "ejlstr\$") || startswith(name, "ejlptr\$")
            _, fname, lib = split(name, "\$"; limit = 3)
            library = startswith(name, "ejlstr\$") ? String(lib) : unsafe_string(reinterpret(Ptr{UInt8}, parse(Int, lib)))
            new = prefix * name
            fn.name = new
            push!(symbols.foreign, new => ForeignAddress(String(fname), library))
        end
    end

    # The names of inserted values are the same in every object that refers to the object.
    renamed = Pair{String, Any}[]
    for (name, value) in symbols.values
        if haskey(mod.globals, name)
            gv = mod.globals[name]
            if isempty(gv.uses)
                LLVM.erase!(gv)
                continue
            end
            new = startswith(name, prefix) ? name : prefix * name
            gv.name = new
            push!(renamed, new => value)
        end
    end
    empty!(symbols.values)
    append!(symbols.values, renamed)
    used = Pair{String, ForeignAddress}[]
    for entry in symbols.foreign
        name = first(entry)
        if haskey(mod.globals, name)
            gv = mod.globals[name]
            if isempty(gv.uses)
                LLVM.erase!(gv)
                continue
            end
        elseif !haskey(mod.functions, name)
            continue
        end
        push!(used, entry)
    end
    empty!(symbols.foreign)
    append!(symbols.foreign, used)

    # Everything else this object defines stays inside it.
    record_names = Set{String}(rec.name for rec in relocs.records)
    for gv in mod.globals
        LLVM.isdeclaration(gv) && continue
        gv.name in record_names && continue
        startswith(gv.name, "llvm.") && continue
        gv.linkage in (LLVM.API.LLVMPrivateLinkage, LLVM.API.LLVMInternalLinkage) && continue
        gv.linkage = LLVM.Linkage.Internal
    end
    new_entries = String[]
    for fn in mod.functions
        LLVM.isdeclaration(fn) && continue
        fn.name in entries && continue
        fn.linkage in (LLVM.API.LLVMPrivateLinkage, LLVM.API.LLVMInternalLinkage, LLVM.API.LLVMLinkerPrivateLinkage) && continue
        fn.linkage = LLVM.Linkage.Internal
    end
    for entry in entries
        new = prefix * entry
        (mod.functions[entry]).name = new
        push!(new_entries, new)
    end

    GPUCompiler.emit_patchable_relocations!(mod, relocs)
    return copy(relocs.records)::Vector{RetainedRelocation}, new_entries
end

# From here on, eight bytes of code or data that match a mapped address are one. Below, they are
# mostly two numbers of 32 bits side by side, the upper one small: the end of an instruction and
# the 1 it stores, or two elements of `<8 x i32> <0, 1, ...>`. The julia executable is not
# position independent, so its heap starts below 4 GiB and grows through those numbers. Nothing
# else is mapped there: libraries, stacks and what `mmap` returns are far above.
const RETAINED_TELLING_ADDRESS = UInt(1) << 44

# The regions this process has mapped, as far as they are within `from` and `below`.
function mapped_regions(from::UInt, below::UInt)::Vector{Tuple{UInt, UInt}}
    regions = Tuple{UInt, UInt}[]
    for line in eachline("/proc/self/maps")
        range = first(split(line, ' '))
        first_address, last_address = split(range, '-')
        start = max(parse(UInt, first_address; base = 16), from)
        stop = min(parse(UInt, last_address; base = 16), below)
        start < stop && push!(regions, (start, stop))
    end
    sort!(regions)
    return regions
end

function in_regions(regions::Vector{Tuple{UInt, UInt}}, word::UInt)::Bool
    k = searchsortedlast(regions, (word, typemax(UInt)))
    return k >= 1 && regions[k][1] <= word < regions[k][2]
end

# The integers of 64 bits in the constant `c`.
function collect_words!(words::Set{UInt}, seen::Set{LLVM.API.LLVMValueRef}, @nospecialize(c::LLVM.Value))
    if c isa LLVM.ConstantInt
        T = c.value_type
        T isa LLVM.IntegerType && LLVM.width(T) == 64 && push!(words, convert(UInt, c))
    elseif c isa LLVM.ConstantDataSequential
        T = c.value_type.element_type
        T isa LLVM.IntegerType && LLVM.width(T) == 64 || return
        c.ref in seen && return
        push!(seen, c.ref)
        for element in c.elements
            push!(words, convert(UInt, element))
        end
    elseif c isa LLVM.ConstantExpr || c isa LLVM.ConstantStruct || c isa LLVM.ConstantArray || c isa LLVM.ConstantVector
        c.ref in seen && return
        push!(seen, c.ref)
        for op in c.operands
            collect_words!(words, seen, op)
        end
    end
    return
end

"""
    address_in_constants(mod[, regions])::Union{UInt, Nothing}

The lowest 64-bit integer in the constants of `mod` that is an address in the part of the heap
where the bytes of the object cannot tell one (see [`address_in_object`](@ref)), if there is one.
The module still says which eight bytes are one number.

Two numbers of 32 bits can be one of 64 bits here too: LLVM merges the stores of two fields, and
counts a loop over `Int32` in the upper half. If the lower one is less than a page from zero, the
number is not taken for an address, which leaves out two pages in 4 GiB.
"""
function address_in_constants(
        mod::LLVM.Module,
        regions::Vector{Tuple{UInt, UInt}} = mapped_regions(UInt(1) << 32, RETAINED_TELLING_ADDRESS)
    )::Union{UInt, Nothing}
    isempty(regions) && return nothing
    words = Set{UInt}()
    seen = Set{LLVM.API.LLVMValueRef}()
    for gv in mod.globals
        init = gv.initializer
        init === nothing || collect_words!(words, seen, init)
    end
    for fn in mod.functions, bb in fn.blocks, inst in bb.instructions, op in inst.operands
        op isa LLVM.Constant && collect_words!(words, seen, op)
    end
    lowest = nothing
    for word in words
        abs(Int(word % Int32)) < RETAINED_FIRST_ADDRESS && continue
        in_regions(regions, word) || continue
        lowest = lowest === nothing ? word : min(lowest, word)
    end
    return lowest
end

"""
    address_in_object(object)::Union{UInt, Nothing}

A word in the object's loaded code or data that matches an address mapped in this process,
if there is one. This is a conservative check after replacing literal pointers in the IR.
An x86-64 instruction holds a 64-bit address as eight consecutive bytes wherever it is, so
every offset within each file-backed allocated section is checked. ELF metadata (including
relocation records) is not loaded data: adjacent fields can look like an address by chance.

So can ordinary code and data, if the heap has grown past 4 GiB: addresses there are left to
[`address_in_constants`](@ref).
"""
function address_in_object(object::Vector{UInt8})::Union{UInt, Nothing}
    regions = mapped_regions(RETAINED_TELLING_ADDRESS, typemax(UInt))
    isempty(regions) && return nothing
    low = regions[1][1]
    high = regions[end][2]
    elf = only(ObjectFile.readmeta(IOBuffer(object), ObjectFile.ELF.ELFHandle))
    for section in ObjectFile.Sections(elf)
        header = ObjectFile.deref(section)
        header.sh_flags & ObjectFile.ELF.SHF_ALLOC == 0 && continue
        header.sh_type == ObjectFile.ELF.SHT_NOBITS && continue
        start = Int(ObjectFile.section_offset(section)) + 1
        stop = start + Int(ObjectFile.section_size(section)) - 1
        @inbounds for i in start:(stop - 7)
            # User addresses leave the two top bytes zero; nearly all other bytes do not.
            (object[i + 7] == 0x00 && object[i + 6] == 0x00) || continue
            word = UInt(object[i]) | UInt(object[i + 1]) << 8 | UInt(object[i + 2]) << 16 | UInt(object[i + 3]) << 24 |
                UInt(object[i + 4]) << 32 | UInt(object[i + 5]) << 40
            (low <= word < high) || continue
            in_regions(regions, word) && return word
        end
    end
    return nothing
end

const RETAINED_ID = Threads.Atomic{UInt}(0)

function retained_prefix(@nospecialize(job::CompilerJob))::String
    id = Threads.atomic_add!(RETAINED_ID, UInt(1))
    return "enzret" * string(hash((hash(job), id, time_ns(), getpid())); base = 16) * "\$"
end

"""
    emit_retained_object(mod)::Vector{UInt8}

The object file of `mod`. Its code goes through the JIT's loader without the JIT's compile
layer, so it takes the code model the JIT itself compiles with on 64 bits: the loader places
code and data apart, further than a 32-bit offset reaches.
"""
function emit_retained_object(mod::LLVM.Module)::Vector{UInt8}
    opt_level = Base.JLOptions().opt_level
    optlevel = opt_level < 2 ? LLVM.API.LLVMCodeGenLevelNone :
        opt_level == 2 ? LLVM.API.LLVMCodeGenLevelDefault : LLVM.API.LLVMCodeGenLevelAggressive
    triple = LLVM.triple(JIT.get_jit())
    tm = LLVM.TargetMachine(
        LLVM.Target(; triple), triple;
        cpu = cpu_name(), features = cpu_features(), opt_level = optlevel,
        reloc = LLVM.RelocMode.Static, code = LLVM.CodeModel.Large,
    )
    try
        return LLVM.emit(tm, mod, LLVM.API.LLVMObjectFile)
    finally
        LLVM.dispose(tm)
    end
end

"""
    keep_native_edges!(edges, primal, world)

Infer the primal and the functions in `edges` with Julia's native interpreter.

A change to a function in the middle of a call chain reaches the code at the top through the
edges Julia recorded while inferring it. Julia writes into an image, checks when it loads it,
and restores afterwards the edges of code in its own cache. Enzyme's interpreter keeps its
results apart on Julia 1.10, where a derivative that is the only thing to have inferred a
function, as a custom rule's helper is, would leave nothing to invalidate it by. The results
of native inference are not used here: they are there for their edges.
"""
function keep_native_edges!(edges::Vector{Any}, primal::Core.MethodInstance, world::UInt)
    interp = Core.Compiler.NativeInterpreter(world)
    infer_natively(interp, primal)
    for e in edges
        e isa Core.MethodInstance && e.def isa Method && infer_natively(interp, e)
    end
    return nothing
end

@static if VERSION >= v"1.12-"
    infer_natively(interp, mi::Core.MethodInstance) =
        Base.inferencebarrier(Core.Compiler.typeinf_ext_toplevel)(interp, mi, Core.Compiler.SOURCE_MODE_NOT_REQUIRED)
else
    infer_natively(interp, mi::Core.MethodInstance) = Core.Compiler.typeinf_ext_toplevel(interp, mi)
end

"""
    compile_retained(job)::RetainedDerivative

Compile `job` as `_thunk` does, but with every reference by name, down to an object file.
"""
function compile_retained(@nospecialize(job::CompilerJob))::RetainedDerivative
    config = CompilerConfig(job.config; optimize = false)
    job = CompilerJob(job.source, config, job.world)
    mod, meta = compile(:llvm, job)
    adjoint_name = meta.adjointf.name
    primal_name = meta.augmented_primalf === nothing ? nothing : meta.augmented_primalf.name

    run!(ReinsertGCMarkerPass(), mod)
    fixup_callconv!(mod, JIT.get_tm(); values = meta.value_table)

    materialize_runtime_blas!(mod)
    symbols = RetainedSymbols(retained_prefix(job))
    symbolic_inserted_values!(mod, meta.value_table.inserted, symbols)
    symbolic_addresses!(mod, symbols)

    # As in `_link`: the code takes its large caches from the pool of large Reverse caches,
    # starts its small ones in its own frame, and inlines the Julia bodies of known math
    # functions.
    mark_tape_pool!(mod)
    mark_tape_scope!(meta.adjointf, meta.augmented_primalf)
    use_tape_frame_chunks!(mod)
    inline_known_math!(mod)
    post_optimize!(mod, JIT.get_tm(); callconv = false, names = Dict{String, Any}(symbols.values))

    # What the code calls. An address is still the global `symbolic_addresses!` gave it.
    global_names = Dict{String, String}()
    for (name, foreign) in symbols.foreign
        global_names[name] = foreign.symbol
    end
    findings, findings_note = scanned_findings(mod, global_names)

    # Optimization may fold what it could not before. Nothing but names may be left.
    entries = primal_name === nothing ? [adjoint_name] : [adjoint_name, primal_name]
    records, new_entries = finish_retained_module!(mod, symbols, meta.relocations, entries)
    for expr in module_inttoptrs(mod)
        addr = convert(UInt, expr.operands[1])
        addr < RETAINED_FIRST_ADDRESS || error("optimizing left the address $(repr(addr)) in `$(string(expr))`")
    end

    address = address_in_constants(mod)
    address === nothing || error("the code holds the number $(repr(address)), which is an address mapped in this process")

    LLVM.verify(mod)
    object = emit_retained_object(mod)
    # The call is dynamic: ObjectFile's iteration does not infer, and a package that adds numbers
    # (VectorizationBase) invalidates it.
    address = Base.inferencebarrier(address_in_object)(object)::Union{UInt, Nothing}
    address === nothing || error("the object holds the address $(repr(address)), which is mapped in this process")

    # A generated `thunk` holds an edge on the primal only, and leaves the callees to their
    # callers' edges. This code holds the callees too, so it depends on each directly.
    edges = Any[e for e in meta.edges::Vector{Any}]
    for mi in keys(meta.compiled)
        push!(edges, mi)
    end
    keep_native_edges!(edges, job.source, job.world)

    return RetainedDerivative(
        retention_conditions(),
        object,
        new_entries[1],
        primal_name === nothing ? nothing : new_entries[2],
        meta.TapeType::Type,
        edges,
        flatten_activity_deps(meta.activity_deps),
        records,
        symbols.values,
        symbols.foreign,
        meta.by_threads::Bool,
        findings,
        findings_note,
    )
end

# What this session did with retained derivatives (see `retained_derivative_stats`).
mutable struct RetainedStatistics
    # Derivatives taken from an image, and the time it took to link them.
    materialized::Int
    seconds::Float64
    # The time it took to start tracking what they depend on.
    validity_seconds::Float64
    # Why a derivative an image holds was not used in this process.
    rejected::Dict{String, Int}
    # Why an image holds no derivative for a cell that was called.
    absent::Dict{String, Int}
end
const retained_statistics = RetainedStatistics(0, 0.0, 0.0, Dict{String, Int}(), Dict{String, Int}())

function reset_retained_statistics!()
    retained_statistics.materialized = 0
    retained_statistics.seconds = 0.0
    retained_statistics.validity_seconds = 0.0
    empty!(retained_statistics.rejected)
    empty!(retained_statistics.absent)
    return nothing
end

# Derivatives compiled in this process, retained or not.
const compiled_derivatives = Threads.Atomic{Int}(0)

"""
    retained_derivative_stats()

What this session did with derivatives kept in package images:

- `compiled`: derivatives this process compiled;
- `materialized`, `seconds`: derivatives taken from an image, and the time it took to link them;
- `validity_seconds`: the time it took to start tracking what those depend on;
- `rejected`: why a derivative an image holds could not be used here, with counts;
- `absent`: why an image holds none for a call that wanted one, with counts. That includes
  [`NOT_FROM_AN_IMAGE`](@ref), for the code of a call that was not loaded from an image.
"""
function retained_derivative_stats()
    lock(cache_publish_lock)
    try
        stats = retained_statistics
        return (;
            compiled = compiled_derivatives[],
            materialized = stats.materialized,
            seconds = stats.seconds,
            validity_seconds = stats.validity_seconds,
            rejected = copy(stats.rejected),
            absent = copy(stats.absent),
        )
    finally
        unlock(cache_publish_lock)
    end
end

function count_retained!(field::Symbol, reason::String)
    lock(cache_publish_lock)
    try
        counts = getfield(retained_statistics, field)
        counts[reason] = get(counts, reason, 0) + 1
    finally
        unlock(cache_publish_lock)
    end
    return nothing
end

"""
    NOT_FROM_AN_IMAGE

The reason in `retained_derivative_stats().absent` for a derivative whose call was generated in
this session. No image holds that derivative, or Julia invalidated the code in the image that
did: Julia then generates the code of the call again, and a session keeps nothing.
"""
const NOT_FROM_AN_IMAGE = "the code of this call was generated in this session: no image holds it, or a method it depends on changed"

# What a cell holds for its first call, and the reason if that is nothing.
function retained_of_cell(retained::Union{Nothing, RetainedDerivatives})::Union{Nothing, RetainedDerivatives}
    if retained === nothing && retention_supported() && !generating_output()
        count_retained!(:absent, NOT_FROM_AN_IMAGE)
    end
    return retained
end

# What this process linked, by the name of its entry point: a cell compiled again and a second
# variant of a job must not define the same names twice.
const materialized_derivatives = Dict{String, CompileResult}()

"""
    materialize_retained(retained)::CompileResult

Link the object of `retained` into this process and return it as `_link` would.
"""
function materialize_retained(retained::RetainedDerivative)::CompileResult
    lock(cache_publish_lock)
    done = try
        get(materialized_derivatives, retained.adjoint, nothing)
    finally
        unlock(cache_publish_lock)
    end
    done === nothing || return done

    started = time()
    lljit = JIT.get_jit()
    jd = JIT.jit[].jd
    pairs = Pair{LLVM.LLVMSymbol, Ptr{Cvoid}}[]
    for (symbol, value) in retained.values
        push!(pairs, LLVM.mangle(lljit, symbol) => unsafe_to_ptr(value))
    end
    for (symbol, foreign) in retained.foreign
        ptr = JIT.fix_ptr_lookup("ejlstr\$" * foreign.symbol * "\$" * foreign.library)
        push!(pairs, LLVM.mangle(lljit, symbol) => ptr)
    end
    isempty(pairs) || LLVM.define!(jd, LLVM.absolute_symbols(pairs))

    LLVM.add!(lljit, jd, LLVM.MemoryBuffer(retained.object, retained.adjoint, true))
    adjoint = pointer(JIT.lookup(jd, retained.adjoint))
    primal = retained.primal === nothing ? C_NULL : pointer(JIT.lookup(jd, retained.primal))
    for rec in retained.relocations
        word = GPUCompiler.resolve_relocation_target(rec.target)
        site = pointer(JIT.lookup(jd, rec.name))
        unsafe_store!(Ptr{UInt}(site + rec.offset), word)
    end
    result = CompileResult(adjoint, primal, retained.TapeType, retained.edges, retained.activity_deps)

    lock(cache_publish_lock)
    try
        materialized_derivatives[retained.adjoint] = result
        retained_statistics.materialized += 1
        retained_statistics.seconds += time() - started
    finally
        unlock(cache_publish_lock)
    end
    return result
end

# `track_validity` for a derivative taken from an image.
function track_retained_validity(compile_result::CompileResult, world::UInt)
    started = time()
    validity = track_validity(compile_result.edges, compile_result.activity_deps, world)
    elapsed = time() - started
    lock(cache_publish_lock)
    try
        retained_statistics.validity_seconds += elapsed
    finally
        unlock(cache_publish_lock)
    end
    return validity
end

# The variant this session uses: what it would compile itself (see `atomic_add_for`).
session_variant(retained::RetainedDerivatives)::Union{RetainedDerivative, String} =
    retained.threaded !== nothing && runs_several_threads() ? retained.threaded : retained.serial

"""
    retained_result(retained, job)::Union{CompileResult, Nothing}

The derivative an image kept for `job`, linked into this process, or `nothing` when there is
none that fits this process.
"""
function retained_result(retained::RetainedDerivatives, @nospecialize(job::CompilerJob))::Union{CompileResult, Nothing}
    variant = session_variant(retained)
    if variant isa String
        count_retained!(:absent, variant)
        return nothing
    end
    if variant.conditions != retention_conditions()
        count_retained!(:rejected, "compiled for other conditions: " * variant.conditions)
        return nothing
    end
    try
        result = materialize_retained(variant)
        linked_derivative_record!(job, variant.findings, variant.findings_note, result.adjoint, result.primal)
        return result
    catch err
        count_retained!(:rejected, sprint(showerror, err))
        return nothing
    end
end

# `job` with another `AtomicAdd` setting.
function with_atomic_add(@nospecialize(job::CompilerJob), setting::Union{AtomicAddSetting, ForSeveralThreads})
    p = job.config.params
    params = EnzymeCompilerParams(
        p.params, p.TT, p.mode, p.width, p.rt, p.run_enzyme, p.abiwrap, p.modifiedBetween,
        p.returnPrimal, p.shadowInit, p.expectedTapeType, p.ABI, p.err_if_func_written,
        p.runtimeActivity, p.strongZero, setting, p.constArgsDisjoint, p.byPointerArguments,
    )
    return CompilerJob(job.source, CompilerConfig(job.config; params), job.world)
end

# `job`, with every choice the number of threads decides made as a process with several
# makes it (see `ForSeveralThreads`).
function for_several_threads(@nospecialize(job::CompilerJob))
    setting = job.config.params.atomicAdd
    setting isa ForSeveralThreads && return job
    return with_atomic_add(job, ForSeveralThreads(setting))
end

function retained_variant(@nospecialize(job::CompilerJob))::Union{RetainedDerivative, String}
    ts_ctx = JuliaContext()
    ctx = context(ts_ctx)
    activate(ctx)
    return try
        retained = compile_retained(job)
        # A derivative that does not link here will not link anywhere else.
        materialize_retained(retained)
        retained
    catch err
        sprint(showerror, err)
    finally
        deactivate(ctx)
        dispose(ts_ctx)
    end
end

"""
    retained_derivatives!(job, edges, activity_deps)::Union{RetainedDerivatives, Nothing}

Compile what a package image being written should keep of the derivative of `job`, if any,
and add what it depends on to `edges` and `activity_deps`, those of the code the generator of
`thunk` returns: that code is what Julia checks when it loads the image, and what it invalidates afterwards.

A failure here is not an error. It is the reason the session that calls the derivative
compiles it, and fails there if it has to, as it would have anyway.
"""
function retained_derivatives!(@nospecialize(job::CompilerJob), edges::Vector{Any}, activity_deps::Base.IdSet{Any})::Union{RetainedDerivatives, Nothing}
    retains_derivatives(job) || return nothing
    serial = retained_variant(job)
    setting = job.config.params.atomicAdd
    # Whether the number of threads decides anything is known once the derivative is compiled,
    # since it may do so in a derivative linked into it only. A variant that did not compile
    # does not say.
    by_threads = serial isa RetainedDerivative ? serial.by_threads :
        setting === nothing || setting === InheritedPlainAdd || setting === BelowPlainAdd
    threaded = by_threads ? retained_variant(for_several_threads(job)) : nothing
    if threaded isa RetainedDerivative && serial isa RetainedDerivative && threaded.TapeType !== serial.TapeType
        threaded = "the threaded variant has another tape type"
    end
    for variant in (serial, threaded)
        variant isa RetainedDerivative || continue
        for e in variant.edges
            push!(edges, e)
        end
        union!(activity_deps, variant.activity_deps)
    end
    return RetainedDerivatives(serial, threaded)
end
