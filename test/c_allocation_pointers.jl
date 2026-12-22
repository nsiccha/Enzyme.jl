using Enzyme, Libdl, Test

# Derivatives of functions that take their scratch memory from C and give it back (repair
# `c_allocation_pointers`).
#
# Before Julia 1.12 a `Ptr` is an integer in a `ccall`, so `Libc.malloc` returned an `i64` that
# `Libc.free` took. Type analysis called the same value a pointer at one and an integer at the
# other: every derivative of such a function failed with `IllegalTypeAnalysisException`. A
# `realloc` ended the process with a failed assertion, also without a `free`.

# sum(x .^ 3), through a copy of the squares at `p`, which the reverse pass reads.
function cubes(p::Ptr{Float64}, x)
    @inbounds for i in eachindex(x)
        unsafe_store!(p, x[i]^2, i)
    end
    s = 0.0
    @inbounds for i in eachindex(x)
        s += unsafe_load(p, i) * x[i]
    end
    return s
end

function with_malloc(x)
    p = Ptr{Float64}(Libc.malloc(sizeof(x)))
    s = cubes(p, x)
    Libc.free(p)
    return s
end
function with_calloc(x)
    p = Ptr{Float64}(Libc.calloc(length(x), sizeof(Float64)))
    s = cubes(p, x)
    Libc.free(p)
    return s
end
function with_realloc(x)
    p = Ptr{Float64}(Libc.realloc(Libc.malloc(8), sizeof(x)))
    s = cubes(p, x)
    Libc.free(p)
    return s
end
function with_ccalls(x)
    p = ccall(:malloc, Ptr{Float64}, (Csize_t,), sizeof(x))
    s = cubes(p, x)
    ccall(:free, Cvoid, (Ptr{Float64},), p)
    return s
end
function in_a_loop(x)
    s = 0.0
    for _ in 1:3
        p = Ptr{Float64}(Libc.malloc(sizeof(x)))
        s += cubes(p, x)
        Libc.free(p)
    end
    return s / 3
end
@noinline take(n) = Ptr{Float64}(Libc.malloc(n))
@noinline give_back(p) = Libc.free(p)
function through_wrappers(x)
    p = take(sizeof(x))
    s = cubes(p, x)
    give_back(p)
    return s
end
# Nothing is freed: the function itself leaks its block.
never_freed(x) = cubes(Ptr{Float64}(Libc.malloc(sizeof(x))), x)
never_freed_realloc(x) = cubes(Ptr{Float64}(Libc.realloc(Libc.malloc(8), sizeof(x))), x)

const FREED = (with_malloc, with_calloc, with_realloc, with_ccalls, in_a_loop, through_wrappers)

function gradient(mode, f, x)
    dx = zero(x)
    autodiff(mode, f, Active, Duplicated(x, dx))
    return dx
end

@testset "$f" for f in (FREED..., never_freed, never_freed_realloc)
    x = [0.5, 1.5, -2.0, 3.0]
    expected = 3 .* x .^ 2
    @test gradient(Reverse, f, x) ≈ expected
    @test gradient(set_runtime_activity(Reverse), f, x) ≈ expected
    @test autodiff(Forward, f, Duplicated(x, [1.0, 0.0, 0.0, 0.0]))[1] ≈ expected[1]
    seeds = ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    @test collect(autodiff(Forward, f, BatchDuplicated(x, seeds))[1]) ≈ expected[2:3]
    shadows = (zero(x), zero(x))
    autodiff(Reverse, f, Active, BatchDuplicated(x, shadows))
    @test all(≈(expected), shadows)
    @test x == [0.5, 1.5, -2.0, 3.0]
end

# What glibc has handed out and not got back, in bytes.
const LIBC = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
const MALLINFO2 = LIBC == C_NULL ? C_NULL : Libdl.dlsym_e(LIBC, :mallinfo2)
function bytes_in_use()
    info = ccall(MALLINFO2, NTuple{10, Csize_t}, ())
    return Int(info[8] + info[5])
end

function leaked_blocks(run!, f, x, n)
    run!(f, x)
    GC.gc()
    before = bytes_in_use()
    for _ in 1:n
        run!(f, x)
    end
    GC.gc()
    return (bytes_in_use() - before) / sizeof(x)
end
reverse!(f, x) = gradient(Reverse, f, x)
forward!(f, x) = autodiff(Forward, f, Duplicated(x, one.(x)))

if MALLINFO2 != C_NULL
    @testset "nothing stays allocated: $f, $run!" for f in FREED, run! in (reverse!, forward!)
        @test abs(leaked_blocks(run!, f, fill(0.5, 8192), 100)) < 10
    end
    # The measurement sees a block that is never freed.
    @test leaked_blocks(forward!, never_freed, fill(0.5, 8192), 100) > 90
end
