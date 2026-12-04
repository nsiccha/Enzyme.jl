# Reuse of large Reverse caches (repair `tape_pool`).
#
# A numeric cache of a Reverse derivative is native memory: `julia_allocator` emits a `malloc`
# and `julia_deallocator` a `free`. glibc serves a block above its mmap threshold (at most
# 32 MiB) with fresh pages from the kernel and returns them on `free`, so a cache that large,
# such as the copy a BLAS rule makes of a matrix the function may overwrite later, costs a page
# fault per 4 KiB on every gradient: many times the copy itself (with one BLAS thread on strato2,
# a 173 MB matrix took 136 ms to copy into new memory and 9 ms into memory that already held it).
#
# A block of at least `TAPE_POOL_MIN_BYTES` that a derivative frees goes to a process-wide pool
# instead, and the next derivative that allocates a cache of a fitting size takes it back. The
# pool keeps at most `TAPE_POOL_SLOTS` blocks and `tape_pool_limit` bytes, and frees the oldest
# block to make room. Smaller caches keep `malloc` and `free`.
#
# The derivative reaches the pool by name: `enzyme_tape_pool_malloc` and
# `enzyme_tape_pool_free` are defined in Enzyme's JIT when Enzyme loads (`JIT.__init__`), so the
# code holds no address and a derivative kept in a package image links them in a later session.
# A derivative that another derivative may differentiate again does not use the pool, as it
# does not use libEnzyme's tape arena: an outer derivative cannot differentiate the pool's calls.

const TAPE_POOL_MIN_BYTES = UInt(8) << 20
const TAPE_POOL_SLOTS = 32

mutable struct TapePool
    lock::Threads.SpinLock
    # Blocks from `malloc`, oldest first, and their usable sizes.
    ptrs::Vector{Ptr{Cvoid}}
    sizes::Vector{UInt}
    count::Int
    bytes::UInt
    limit::UInt
end

const tape_pool = TapePool(
    Threads.SpinLock(), fill(C_NULL, TAPE_POOL_SLOTS), zeros(UInt, TAPE_POOL_SLOTS), 0, UInt(0),
    UInt(1) << 30,
)

# Whether this host's C library tells the size of a block (`malloc_usable_size`), which the pool
# needs to take back a block it did not hand out.
tape_pool_supported() = Sys.islinux()

function tape_pool_remove!(pool::TapePool, i::Int)
    for j in i:(pool.count - 1)
        pool.ptrs[j] = pool.ptrs[j + 1]
        pool.sizes[j] = pool.sizes[j + 1]
    end
    pool.ptrs[pool.count] = C_NULL
    pool.sizes[pool.count] = 0
    pool.count -= 1
    return nothing
end

"""
    tape_pool_malloc(size)

A block of at least `size` bytes for a Reverse cache: the smallest pooled block that holds it
and is at most a quarter larger, or a new block from `malloc`.
"""
function tape_pool_malloc(size::Csize_t)::Ptr{Cvoid}
    pool = tape_pool
    found = C_NULL
    lock(pool.lock)
    try
        best = 0
        for i in 1:pool.count
            s = pool.sizes[i]
            if s >= size && s - size <= size >> 2 && (best == 0 || s < pool.sizes[best])
                best = i
            end
        end
        if best != 0
            found = pool.ptrs[best]
            pool.bytes -= pool.sizes[best]
            tape_pool_remove!(pool, best)
        end
    finally
        unlock(pool.lock)
    end
    found == C_NULL || return found
    return ccall(:malloc, Ptr{Cvoid}, (Csize_t,), size)
end

"""
    tape_pool_free(ptr)

Return the cache at `ptr`, which `malloc` allocated, to the pool if it is large enough and fits,
freeing the oldest pooled blocks to make room; otherwise free it.
"""
function tape_pool_free(ptr::Ptr{Cvoid})::Cvoid
    ptr == C_NULL && return nothing
    size = ccall(:malloc_usable_size, Csize_t, (Ptr{Cvoid},), ptr)
    pool = tape_pool
    evict = C_NULL
    kept = false
    if size >= TAPE_POOL_MIN_BYTES
        lock(pool.lock)
        try
            if size <= pool.limit
                # Make room, oldest block first. Free one block per call outside the lock;
                # the others go now, as the lock only guards the table.
                while pool.count > 0 && (pool.count == TAPE_POOL_SLOTS || pool.bytes + size > pool.limit)
                    old = pool.ptrs[1]
                    pool.bytes -= pool.sizes[1]
                    tape_pool_remove!(pool, 1)
                    if evict == C_NULL
                        evict = old
                    else
                        ccall(:free, Cvoid, (Ptr{Cvoid},), old)
                    end
                end
                pool.count += 1
                pool.ptrs[pool.count] = ptr
                pool.sizes[pool.count] = size
                pool.bytes += size
                kept = true
            end
        finally
            unlock(pool.lock)
        end
    end
    evict == C_NULL || ccall(:free, Cvoid, (Ptr{Cvoid},), evict)
    kept || ccall(:free, Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

"""
    tape_pool_limit!(bytes)

Set how many bytes the pool of large Reverse caches keeps after derivatives return (0 turns the
pool off), free pooled blocks beyond it, and return the previous limit.
"""
function tape_pool_limit!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("the pool limit must not be negative, got $bytes"))
    # Statistics and the returned previous limit use Int. Check before changing the pool.
    limit = UInt(Int(bytes))
    pool = tape_pool
    lock(pool.lock)
    previous = pool.limit
    try
        pool.limit = limit
        while pool.count > 0 && pool.bytes > pool.limit
            old = pool.ptrs[1]
            pool.bytes -= pool.sizes[1]
            tape_pool_remove!(pool, 1)
            ccall(:free, Cvoid, (Ptr{Cvoid},), old)
        end
    finally
        unlock(pool.lock)
    end
    return Int(previous)
end

"""
    tape_pool_stats()

The number of blocks and bytes the pool of large Reverse caches holds now, and its limit.
"""
function tape_pool_stats()
    pool = tape_pool
    lock(pool.lock)
    try
        return (; blocks = pool.count, bytes = Int(pool.bytes), limit = Int(pool.limit))
    finally
        unlock(pool.lock)
    end
end

# Whether the derivative compiled into `mod` may take its large caches from the pool: on a host
# whose C library supports it, for code that runs on the host, and only where no outer
# derivative may differentiate the derivative again (see `enzyme_no_tape_arena` in
# `compile_unhooked_impl`). `_link` and the retention of a derivative in a package image mark
# the module they run (`mark_tape_pool!`) after keeping the copy an outer derivative imports.
function tape_pool_enabled(mod::LLVM.Module)
    tape_pool_supported() || return false
    haskey(LLVM.flags(mod), "enzyme_tape_pool") || return false
    haskey(LLVM.flags(mod), "enzyme_no_tape_arena") && return false
    occursin(r"nvptx|amdgcn|spir|air|wasm", LLVM.triple(mod)) && return false
    return true
end

function mark_tape_pool!(mod::LLVM.Module)
    if !haskey(LLVM.flags(mod), "enzyme_tape_pool")
        LLVM.flags(mod)["enzyme_tape_pool", LLVM.API.LLVMModuleFlagBehaviorWarning] =
            LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    return nothing
end

# A new internal function of `mod` named `name`, with the type of `like` (`malloc` or `free`),
# and its blocks: the entry, which picks one of the other two, the pool and the C library.
function tape_pool_function(mod::LLVM.Module, name::String, like::LLVM.Function)
    fn = LLVM.Function(mod, name, LLVM.function_type(like))
    fn.linkage = LLVM.Linkage.Internal
    return fn, LLVM.BasicBlock(fn, "entry"), LLVM.BasicBlock(fn, "pooled"), LLVM.BasicBlock(fn, "plain")
end

# `enzyme_tape_alloc(size)`: `enzyme_tape_pool_malloc(size)` for a size of at least
# `TAPE_POOL_MIN_BYTES`, `malloc(size)` otherwise.
function tape_alloc_function!(mod::LLVM.Module, mallocF::LLVM.Function)
    haskey(mod.functions, "enzyme_tape_alloc") && return mod.functions["enzyme_tape_alloc"]
    malloc_ty = LLVM.function_type(mallocF)
    T_size = LLVM.parameters(malloc_ty)[1]
    pool_malloc, pool_malloc_ty = get_function!(
        mod, "enzyme_tape_pool_malloc", LLVM.FunctionType(LLVM.return_type(malloc_ty), [T_size]),
    )
    fn, entry, pooled, plain = tape_pool_function(mod, "enzyme_tape_alloc", mallocF)
    size = LLVM.parameters(fn)[1]
    @dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(entry))
        large = LLVM.icmp!(builder, LLVM.IntPredicate.UGE, size, LLVM.ConstantInt(T_size, TAPE_POOL_MIN_BYTES))
        LLVM.br!(builder, large, pooled, plain)
        LLVM.position!(builder, LLVM.at_end(pooled))
        LLVM.ret!(builder, LLVM.call!(builder, pool_malloc_ty, pool_malloc, [size]))
        LLVM.position!(builder, LLVM.at_end(plain))
        LLVM.ret!(builder, LLVM.call!(builder, malloc_ty, mallocF, [size]))
    end
    return fn
end

# `enzyme_tape_free(ptr)`: `enzyme_tape_pool_free(ptr)` for a block of at least
# `TAPE_POOL_MIN_BYTES` (`malloc_usable_size`), `free(ptr)` otherwise.
function tape_free_function!(mod::LLVM.Module, freeF::LLVM.Function, T_size::LLVM.LLVMType)
    haskey(mod.functions, "enzyme_tape_free") && return mod.functions["enzyme_tape_free"]
    free_ty = LLVM.function_type(freeF)
    T_void = LLVM.return_type(free_ty)
    T_arg = LLVM.parameters(free_ty)[1]
    pool_free, pool_free_ty = get_function!(mod, "enzyme_tape_pool_free", LLVM.FunctionType(T_void, [T_arg]))
    usableF, usable_ty = get_function!(mod, "malloc_usable_size", LLVM.FunctionType(T_size, [T_arg]))
    fn, entry, pooled, plain = tape_pool_function(mod, "enzyme_tape_free", freeF)
    ptr = LLVM.parameters(fn)[1]
    @dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(entry))
        usable = LLVM.call!(builder, usable_ty, usableF, [ptr])
        large = LLVM.icmp!(builder, LLVM.IntPredicate.UGE, usable, LLVM.ConstantInt(T_size, TAPE_POOL_MIN_BYTES))
        LLVM.br!(builder, large, pooled, plain)
        LLVM.position!(builder, LLVM.at_end(pooled))
        LLVM.call!(builder, pool_free_ty, pool_free, [ptr])
        LLVM.ret!(builder)
        LLVM.position!(builder, LLVM.at_end(plain))
        LLVM.call!(builder, free_ty, freeF, [ptr])
        LLVM.ret!(builder)
    end
    return fn
end

"""
    use_tape_pool!(mod)::Bool

Take the large caches of the derivative in `mod` from the pool of large Reverse caches (repair
`tape_pool`): every `malloc` whose size is not a constant below `TAPE_POOL_MIN_BYTES` calls a
function that takes a pooled block for a size at least that large, and every `free` calls one
that returns such a block to the pool. A pooled block is a block `malloc` allocated, so either
function may get a block the other did not hand out. Runs where [`tape_pool_enabled`](@ref),
after the optimizations and before GC lowering: the calls it adds are safepoints.
"""
function use_tape_pool!(mod::LLVM.Module)::Bool
    tape_pool_enabled(mod) || return false
    haskey(mod.functions, "malloc") || return false
    mallocF = mod.functions["malloc"]
    length(LLVM.parameters(mallocF)) == 1 || return false
    calls = LLVM.CallInst[]
    for u in mallocF.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand == mallocF || continue
        size = call.operands[1]
        size isa LLVM.ConstantInt && convert(UInt, size) < TAPE_POOL_MIN_BYTES && continue
        push!(calls, call)
    end
    isempty(calls) && return false
    alloc = tape_alloc_function!(mod, mallocF)
    for call in calls
        call.called_operand = alloc
    end
    if haskey(mod.functions, "free")
        freeF = mod.functions["free"]
        release = tape_free_function!(mod, freeF, LLVM.parameters(LLVM.function_type(mallocF))[1])
        for u in collect(freeF.uses)
            call = u.user
            call isa LLVM.CallInst && call.called_operand == freeF || continue
            LLVM.parent(LLVM.parent(call)) == release && continue
            call.called_operand = release
        end
    end
    return true
end

TapePoolPass() = ModulePass("enzyme_tape_pool", use_tape_pool!)

# The functions `use_tape_pool!` defines, by the C function each replaces (see
# `called_function` in the derivative report).
const TAPE_POOL_FUNCTIONS = Dict{String, String}("enzyme_tape_alloc" => "malloc", "enzyme_tape_free" => "free")
