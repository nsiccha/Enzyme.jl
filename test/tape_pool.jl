using Enzyme, LinearAlgebra, Libdl, Test
using Enzyme: EnzymeRules

# A Reverse cache of at least 8 MiB that a derivative frees goes to a pool, and
# the next derivative that needs a cache of a fitting size takes it back instead
# of new pages from the kernel (repair `tape_pool`). Here the cache is the copy a
# BLAS rule makes of a matrix that an integer store after the product may
# overwrite.

const TP = Enzyme.Compiler

@testset "The pool of large Reverse caches" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        previous = TP.tape_pool_limit!(0)
        @test previous > 0
        @test TP.tape_pool_stats().blocks == 0
        TP.tape_pool_limit!(64 << 20)
        big = UInt(20 << 20)
        p = TP.tape_pool_malloc(big)
        @test p != C_NULL
        TP.tape_pool_free(p)
        @test TP.tape_pool_stats().blocks == 1
        # A fitting request takes the pooled block back.
        q = TP.tape_pool_malloc(big - 4096)
        @test q == p
        @test TP.tape_pool_stats().blocks == 0
        # A request much smaller than any pooled block does not take it.
        TP.tape_pool_free(q)
        r = TP.tape_pool_malloc(UInt(9 << 20))
        @test r != q
        @test TP.tape_pool_stats().blocks == 1
        TP.tape_pool_free(r)
        @test TP.tape_pool_stats().blocks == 2
        # Small blocks are freed, not pooled.
        s = TP.tape_pool_malloc(UInt(4096))
        TP.tape_pool_free(s)
        @test TP.tape_pool_stats().blocks == 2
        # The limit holds: the oldest blocks go to make room.
        blocks = [TP.tape_pool_malloc(UInt(20 << 20)) for _ in 1:4]
        foreach(TP.tape_pool_free, blocks)
        stats = TP.tape_pool_stats()
        @test stats.bytes <= 64 << 20
        @test stats.blocks <= 3
        # A block larger than the limit is freed.
        TP.tape_pool_free(TP.tape_pool_malloc(UInt(80 << 20)))
        @test TP.tape_pool_stats().bytes <= 64 << 20
        TP.tape_pool_free(C_NULL)
        TP.tape_pool_limit!(0)
        @test TP.tape_pool_stats() == (; blocks = 0, bytes = 0, limit = 0)
        TP.tape_pool_limit!(previous)
        @test_throws ArgumentError TP.tape_pool_limit!(-1)
    end
end

# Derivatives call the pool through C entry points that Enzyme's JIT defines at load. Before
# Julia 1.12, a `@cfunction` compiled into Enzyme's package image boxed the size and both
# pointers on every call (48 bytes per malloc/free pair).
const TPE_MALLOC = Ref(C_NULL)
const TPE_FREE = Ref(C_NULL)

tpe_pair(n::Csize_t) = ccall(TPE_FREE[], Cvoid, (Ptr{Cvoid},), ccall(TPE_MALLOC[], Ptr{Cvoid}, (Csize_t,), n))

function tpe_pair_bytes(n::Csize_t)
    for _ in 1:3
        tpe_pair(n)
    end
    return @allocated tpe_pair(n)
end

@testset "The pool's entry points in the JIT allocate nothing" begin
    if !TP.tape_pool_supported()
        @test_skip TP.tape_pool_supported()
    else
        TPE_MALLOC[] = pointer(TP.JIT.lookup("enzyme_tape_pool_malloc"))
        TPE_FREE[] = pointer(TP.JIT.lookup("enzyme_tape_pool_free"))
        previous = TP.tape_pool_limit!(0)
        TP.tape_pool_limit!(64 << 20)
        try
            # A size above the values that `jl_box_uint64` caches, so boxing would show.
            @test tpe_pair_bytes(Csize_t(20 << 20)) == 0
            @test TP.tape_pool_stats().blocks == 1
        finally
            TP.tape_pool_limit!(previous)
        end
    end
end

# A 36 MB matrix: above glibc's largest mmap threshold (32 MiB), which serves a
# smaller block from its heap once a block that large was freed.
const TPD_N, TPD_D = 45_000, 100

struct TPDMallInfo
    arena::Csize_t
    ordblks::Csize_t
    smblks::Csize_t
    hblks::Csize_t
    hblkhd::Csize_t
    usmblks::Csize_t
    fsmblks::Csize_t
    uordblks::Csize_t
    fordblks::Csize_t
    keepcost::Csize_t
end

const TPD_MALLINFO2 = Ref{Ptr{Cvoid}}(C_NULL)
# The native bytes in use (glibc's uordblks + hblkhd), read in the reverse pass:
# a copy of the matrix that is not pooled is new memory there, while a pooled
# block was in use before the gradient began.
const TPD_LIVE_IN_REVERSE = Ref(0)
tpd_live() = (info = ccall(TPD_MALLINFO2[], TPDMallInfo, ()); Int(info.uordblks + info.hblkhd))

@noinline tpd_probe(x::Float64) = x + 0.0

function EnzymeRules.augmented_primal(config, ::Const{typeof(tpd_probe)}, ::Type{RT}, x::Active) where {RT}
    primal = EnzymeRules.needs_primal(config) ? x.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
function EnzymeRules.reverse(config, ::Const{typeof(tpd_probe)}, dret::Active, tape, x::Active)
    TPD_MALLINFO2[] != C_NULL && (TPD_LIVE_IN_REVERSE[] = tpd_live())
    return (dret.val,)
end

# An integer store after the product: the matrix is copied.
function tpd_counter(u, X, y, count)
    mul!(y, X, u)
    count[] += 1
    return tpd_probe(sum(abs2, y))
end

function tpd_gradient(X, u)
    du = zero(u)
    y, dy = zeros(TPD_N), zeros(TPD_N)
    GC.gc()
    before = TPD_MALLINFO2[] == C_NULL ? 0 : tpd_live()
    autodiff(Reverse, tpd_counter, Active, Duplicated(u, du), Const(X), Duplicated(y, dy), Const(Ref(0)))
    return du, TPD_LIVE_IN_REVERSE[] - before
end

function tpd_gradient!(du, u, X)
    fill!(du, 0.0)
    autodiff(Reverse, tpd_counter, Active, Duplicated(u, du), Const(X), Duplicated(zeros(TPD_N), zeros(TPD_N)), Const(Ref(0)))
    return nothing
end

@testset "A large copy of a matrix comes from the pool" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    TPD_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    X = [sin(0.37i + 1.3j) / 8 for i in 1:TPD_N, j in 1:TPD_D]
    u = [0.1 * sin(k) for k in 1:TPD_D]
    expected = 2 .* (X' * (X * u))
    matrix_bytes = sizeof(X)

    previous = TP.tape_pool_limit!(0)
    try
        du, _ = tpd_gradient(X, u)
        @test du ≈ expected rtol = 1.0e-12
        if TP.tape_pool_supported() && TPD_MALLINFO2[] != C_NULL
            # Without the pool every gradient allocates the copy anew.
            _, live = tpd_gradient(X, u)
            @test live >= matrix_bytes
            TP.tape_pool_limit!(1 << 30)
            tpd_gradient(X, u)
            @test TP.tape_pool_stats().blocks >= 1
            # With it the copy reuses the block the last gradient freed.
            du, live = tpd_gradient(X, u)
            @test du ≈ expected rtol = 1.0e-12
            @test live < matrix_bytes ÷ 2
            @test TP.tape_pool_stats().blocks >= 1
        end

        # Forward over Reverse: the inner derivative may be differentiated
        # again, so it does not use the pool, and the product is right.
        TP.tape_pool_limit!(1 << 30)
        v = [cos(0.3k) for k in eachindex(u)]
        du, ddu = zero(u), zero(u)
        autodiff(Forward, Const(tpd_gradient!), Const, Duplicated(du, ddu), Duplicated(u, v), Const(X))
        @test du ≈ expected rtol = 1.0e-12
        @test ddu ≈ 2 .* (X' * (X * v)) rtol = 1.0e-12
    finally
        TP.tape_pool_limit!(previous)
    end
end

@testset "A derivative's report names a pooled cache as malloc" begin
    X = [sin(0.37i + 1.3j) / 8 for i in 1:TPD_N, j in 1:TPD_D]
    u = [0.1 * sin(k) for k in 1:TPD_D]
    report = Enzyme.derivative_report() do
        tpd_gradient(X, u)
    end
    findings = [f for d in report.derivatives if d.findings !== nothing for f in d.findings]
    @test !isempty(findings)
    @test any(f -> f.kind === :native_allocation && f.callee == "malloc", findings)
    @test !any(f -> occursin("enzyme_tape", f.callee), findings)
end
