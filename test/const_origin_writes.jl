using Enzyme, InteractiveUtils, LinearAlgebra, Libdl, Test
using Enzyme: EnzymeRules
import LLVM

# `mul!` reaches BLAS through `gemv!`, which Julia does not inline. The reverse
# pass of that call reads the matrix again, so the call's augmented pass copies
# the matrix whenever a write after the call may overwrite it. A later write of
# differentiable data, such as `exp.(y)` stored into a `Duplicated` buffer, goes
# through memory reachable from the arguments other than the `Const` ones. When
# none of that memory is reachable from a `Const` argument, the write cannot
# reach the matrix, and the matrix stays uncopied (repair `const_origin_writes`).
# `autodiff` checks that before each call (`Enzyme.Compiler.const_args_disjoint`)
# and otherwise runs the ordinary derivative, which copies. A later write of a
# constant can reach the matrix, legally, so the copy stays for those.

const COW_N, COW_D = 2000, 20

# The live native bytes, read by a custom reverse rule placed after the product
# (see test/typed_later_writes.jl): its reverse runs while the product's tape,
# and any copy of the matrix in it, is still allocated.
struct COWMallInfo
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

const COW_MALLINFO2 = Ref{Ptr{Cvoid}}(C_NULL)
const COW_LIVE_IN_REVERSE = Ref(0)

cow_live_bytes() = (info = ccall(COW_MALLINFO2[], COWMallInfo, ()); Int(info.uordblks + info.hblkhd))

@noinline cow_probe(x::Float64) = x + 0.0

function EnzymeRules.augmented_primal(config, ::Const{typeof(cow_probe)}, ::Type{RT}, x::Active) where {RT}
    primal = EnzymeRules.needs_primal(config) ? x.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function cow_record_live_bytes()
    COW_MALLINFO2[] != C_NULL && (COW_LIVE_IN_REVERSE[] = cow_live_bytes())
    return nothing
end

function EnzymeRules.reverse(config, ::Const{typeof(cow_probe)}, dret::Active, tape, x::Active)
    cow_record_live_bytes()
    return (dret.val,)
end

function EnzymeRules.reverse(config, ::Const{typeof(cow_probe)}, ::Type{<:Const}, tape, x::Active)
    cow_record_live_bytes()
    return (0.0,)
end

# exp.(1e-3 .* y) stored into z, then summed: the writer of the report.
@noinline function cow_finish!(z, y)
    @inbounds for i in eachindex(y)
        z[i] = exp(1.0e-3 * y[i])
    end
    s = 0.0
    @inbounds for i in eachindex(z)
        s += z[i]
    end
    return s
end

# The reference: a fresh product and a fresh output, nothing written later.
function cow_fresh(u, X, y, z, consts)
    w = X * u
    return cow_probe(cow_finish!(similar(w), w))
end

# The report's shape: the product into an existing buffer, then a call that
# stores differentiable numbers into another existing buffer.
function cow_direct(u, X, y, z, consts)
    mul!(y, X, u)
    return cow_probe(cow_finish!(z, y))
end

# The same with the matrix in a Const tuple and the buffers in Refs of a
# Duplicated tuple, the shape of ReactiveKernels' non-allocating kernel.
function cow_slots(u, X, y, z, consts)
    A = consts[1]
    buf, out = y[1][], z[1][]
    mul!(buf, A, u)
    return cow_probe(cow_finish!(out, buf))
end

# A store of a differentiable number into the other buffer, in this function.
function cow_activestore(u, X, y, z, consts)
    mul!(y, X, u)
    z[1] = y[1] * y[2]
    return cow_probe(sum(abs2, y) + z[1])
end

# Later writes of constants into the other buffer. Const memory may hold constants, so
# without repair `const_origin_pointer_writes` they may reach the matrix and the copy stays;
# with it, a write through a pointer that activity analysis holds active cannot reach the
# matrix, whatever it stores.
const COW_POINTER_WRITES = Enzyme.has_dogfood_repair(:const_origin_pointer_writes)

# A constant stored into the other buffer.
function cow_constantstore(u, X, y, z, consts)
    mul!(y, X, u)
    z[1] = 1.0
    return cow_probe(sum(abs2, y) + z[1])
end

# A call that fills the other buffer with a constant.
@noinline function cow_ones!(z)
    @inbounds for i in eachindex(z)
        z[i] = 1.0
    end
    return nothing
end
function cow_constantcall(u, X, y, z, consts)
    mul!(y, X, u)
    cow_ones!(z)
    return cow_probe(sum(abs2, y) + z[1])
end

# The other buffer zeroed, as a retained buffer is reused after a product: LLVM makes
# `fill!(z, 0.0)` a memset.
function cow_zerofill(u, X, y, z, consts)
    mul!(y, X, u)
    fill!(z, 0.0)
    return cow_probe(sum(abs2, y) + z[1])
end

# The matrix is an array that `reshape` makes of a vector, and nothing is written through it.
function cow_reshaped(u, X, y, z, consts)
    mul!(y, reshape(consts[2], COW_N, COW_D), u)
    return cow_probe(cow_finish!(z, y))
end

# A helper returns that array.
@noinline cow_as_matrix(consts) = reshape(consts[2], COW_N, COW_D)
function cow_reshaped_returned(u, X, y, z, consts)
    mul!(y, cow_as_matrix(consts), u)
    return cow_probe(cow_finish!(z, y))
end

# Such an array of the other buffer, written with differentiable numbers.
function cow_buffer_reshaped(u, X, y, z, consts)
    mul!(y, X, u)
    return cow_probe(cow_finish!(reshape(z, COW_N ÷ 2, 2), y))
end

# A constant stored into the matrix itself, through a vector sharing its
# memory: legal for Const memory, and the reverse pass must read the matrix as
# the product saw it.
function cow_overwrite(u, X, y, z, consts)
    mul!(y, X, u)
    consts[2][1] = 5.0
    return cow_probe(sum(abs2, y))
end

function cow_setup()
    X = [sin(0.37i + 1.3j) / 4 for i in 1:COW_N, j in 1:COW_D]
    u = [0.1 * sin(k) for k in 1:COW_D]
    return X, u
end

# Measured with the pool of Reverse caches off (repairs `tape_pool` and `thread_tape_pool`):
# it would give the gradient blocks an earlier gradient freed, which glibc still counts as
# live, so what the derivative allocates would not show.
# The gradient of f at u on fresh data, and the native bytes live in its reverse
# pass beyond those before it. `extra` goes into the Const tuple after the matrix.
function cow_gradient(f, mode = Reverse; extra = ())
    X, u = cow_setup()
    du = zero(u)
    consts = (X, vec(X), extra...)
    if f === cow_slots
        y = (Ref(zeros(COW_N)),)
        dy = (Ref(zeros(COW_N)),)
        z = (Ref(zeros(COW_N)),)
        dz = (Ref(zeros(COW_N)),)
    else
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
    end
    GC.gc()
    pool = Enzyme.Compiler.tape_pool_limit!(0)
    before = COW_MALLINFO2[] == C_NULL ? 0 : cow_live_bytes()
    try
        autodiff(mode, f, Active, Duplicated(u, du), Const(X), Duplicated(y, dy), Duplicated(z, dz), Const(consts))
        return du, COW_LIVE_IN_REVERSE[] - before
    finally
        Enzyme.Compiler.tape_pool_limit!(pool)
    end
end

# The gradient of sum(abs2, X * u) with respect to u.
cow_sumsq_gradient(X, u) = 2 .* (X' * (X * u))

@testset "Later writes of differentiable data keep Const inputs uncopied" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    COW_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    X, u = cow_setup()
    reference, _ = cow_gradient(cow_fresh)
    @test any(!iszero, reference)

    @testset "gradient: $f" for f in (cow_direct, cow_slots, cow_reshaped, cow_reshaped_returned, cow_buffer_reshaped)
        du, _ = cow_gradient(f)
        @test du ≈ reference rtol = 1.0e-12
    end
    w = X * u
    @testset "gradient: $f" for f in (cow_activestore, cow_constantstore, cow_constantcall, cow_zerofill)
        du, _ = cow_gradient(f)
        expected = cow_sumsq_gradient(X, u)
        if f === cow_activestore
            expected = expected .+ (X[1, :] .* w[2] .+ X[2, :] .* w[1])
        end
        @test du ≈ expected rtol = 1.0e-12
    end
    du, _ = cow_gradient(cow_overwrite)
    @test du ≈ cow_sumsq_gradient(X, u) rtol = 1.0e-12

    # Runtime activity keeps the copy; its gradient is the same.
    du, _ = cow_gradient(cow_direct, set_runtime_activity(Reverse))
    @test du ≈ reference rtol = 1.0e-12

    if COW_MALLINFO2[] != C_NULL
        matrix_bytes = COW_N * COW_D * sizeof(Float64)
        constant_writes = (cow_constantstore, cow_constantcall, cow_zerofill)
        uncopied = (cow_direct, cow_slots, cow_activestore, cow_buffer_reshaped)
        COW_POINTER_WRITES && (uncopied = (uncopied..., constant_writes...))
        @testset "matrix not copied: $f" for f in uncopied
            cow_gradient(f)
            _, live = cow_gradient(f)
            @test live < matrix_bytes ÷ 2
        end
        # Enzyme.jl marks the constant source of these arrays, but the declared libEnzyme does not
        # follow that mark yet and saves the matrix. On Julia 1.10 it needs no mark in the first one.
        @testset "matrix not copied: $f" for f in (cow_reshaped, cow_reshaped_returned)
            cow_gradient(f)
            _, live = cow_gradient(f)
            @test live < matrix_bytes ÷ 2 broken = VERSION >= v"1.11-" || f === cow_reshaped_returned
        end
        # cow_overwrite writes the matrix's own memory and needs the copy, so it is
        # also the control that the measurement sees a copy.
        copied = COW_POINTER_WRITES ? (cow_overwrite,) : (constant_writes..., cow_overwrite)
        @testset "matrix copied: $f" for f in copied
            cow_gradient(f)
            _, live = cow_gradient(f)
            @test live >= matrix_bytes
        end
        @testset "runtime activity keeps the copy" begin
            cow_gradient(cow_direct, set_runtime_activity(Reverse))
            _, live = cow_gradient(cow_direct, set_runtime_activity(Reverse))
            @test live >= matrix_bytes
        end
    else
        @test_skip COW_MALLINFO2[] != C_NULL
    end
end

# Forward over Reverse of the report's shape. The inner derivative is one that
# another derivative differentiates again, and an outer derivative cannot yet
# differentiate a tape that holds a pointer into Const memory (it fails that way
# with nothing written after the product, too). So the inner reverse pass keeps
# its copy of the matrix, and the Hessian-vector product is right.
function cow_direct_gradient!(du, u, X, y, dy, z, dz)
    fill!(du, 0.0)
    fill!(dy, 0.0)
    fill!(dz, 0.0)
    autodiff(Reverse, Const(cow_direct_plain), Active, Duplicated(u, du), Const(X), Duplicated(y, dy), Duplicated(z, dz))
    return nothing
end
cow_direct_plain(u, X, y, z) = (mul!(y, X, u); cow_finish!(z, y))

@testset "Forward over Reverse after a later write of differentiable data" begin
    X, u = cow_setup()
    v = [cos(0.3k) for k in eachindex(u)]
    du, ddu = zero(u), zero(u)
    y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
    autodiff(
        Forward, Const(cow_direct_gradient!), Const, Duplicated(du, ddu), Duplicated(u, v), Const(X),
        Duplicated(y, zeros(COW_N)), Duplicated(dy, zeros(COW_N)), Duplicated(z, zeros(COW_N)),
        Duplicated(dz, zeros(COW_N)),
    )
    # f(u) = sum(exp.(1e-3 X u)): gradient 1e-3 X' e, Hessian 1e-6 X' diag(e) X.
    e = exp.(1.0e-3 .* (X * u))
    @test du ≈ 1.0e-3 .* (X' * e) rtol = 1.0e-12
    @test ddu ≈ 1.0e-6 .* (X' * (e .* (X * v))) rtol = 1.0e-10
end

# A Const argument that holds a reference to the buffer the function writes later:
# the coefficients read through `data` are overwritten by the write into `scratch`,
# so the reverse pass must keep what it read. libEnzyme 1d733454 reread them after
# the write whenever static activity held; `autodiff` now finds that `data` reaches
# `scratch` and runs the ordinary derivative.
@noinline function cow_alias_coefficients(u, data, scratch)
    a = data[1]
    s = 0.0
    for i in eachindex(u)
        s += a[i] * u[i]^2
    end
    for i in eachindex(scratch)
        scratch[i] = u[i]^2
    end
    return s + sum(scratch)
end

@testset "A Const argument that holds a buffer the function writes" begin
    for n in (1, 3, 8)
        u = [0.3 + 0.1k for k in 1:n]
        a0 = [1.0 + 0.5k for k in 1:n]
        scratch = copy(a0)
        du, dscratch = zero(u), zero(scratch)
        autodiff(
            Reverse, Const(cow_alias_coefficients), Active, Duplicated(u, du),
            Const((scratch,)), Duplicated(scratch, dscratch),
        )
        @test du ≈ 2 .* a0 .* u .+ 2 .* u rtol = 1.0e-12
        @test scratch ≈ u .^ 2
    end
end

# The same read and write in a `@noinline` callee, whose derivative is compiled once and
# called by every later derivative that calls the callee (repair `shared_callee_derivatives`).
# Compiled in a module with `enzyme_const_args_disjoint`, it rereads the coefficients after
# the write, which is right only for calls `autodiff` checked. So a derivative compiled
# without the flag (the aliasing calls) must not call it, and one compiled with the flag that
# calls it must keep the check (`Enzyme.Compiler.SharedCalleeKey`, `import_shared_callee!`).
# The callee takes the coefficient array itself: one that read it from a field of the `Const`
# argument would carry its caller's activity facts and would not be shared.
@noinline function cow_shared_coefficients!(scratch, a, u)
    s = 0.0
    for i in eachindex(u)
        s += a[i] * u[i]^2
    end
    for i in eachindex(scratch)
        scratch[i] = u[i]^2
    end
    return s
end
# `data` is the coefficient array, or a tuple that holds it.
cow_shared_array(data::Tuple) = data[1]
cow_shared_array(data::Vector{Float64}) = data
cow_shared_first(u, data, scratch) = cow_shared_coefficients!(scratch, cow_shared_array(data), u) + 1.0
cow_shared_second(u, data, scratch) = 2.0 * cow_shared_coefficients!(scratch, cow_shared_array(data), u)

function cow_shared_gradient(f, aliased::Bool, wrap::Bool)
    n = 4
    u = [0.3 + 0.1k for k in 1:n]
    a0 = [1.0 + 0.5k for k in 1:n]
    scratch = aliased ? copy(a0) : zeros(n)
    a = aliased ? scratch : copy(a0)
    data = wrap ? (a,) : a
    du, dscratch = zero(u), zero(scratch)
    autodiff(Reverse, Const(f), Active, Duplicated(u, du), Const(data), Duplicated(scratch, dscratch))
    return du, 2 .* a0 .* u
end

@testset "A shared derivative of a callee that reads a Const argument before a write" begin
    stats = Enzyme.Compiler.shared_callee_stats()
    # Disjoint calls first, so the callee's derivative is shared from a module with the flag;
    # then the same functions with the coefficients in `scratch`. Before the repair, all four
    # aliasing calls returned wrong gradients: `cow_shared_first`'s ordinary derivative called
    # the shared one, and `cow_shared_second` ran without the check.
    @testset "wrap=$wrap aliased=$aliased $f" for wrap in (true, false), aliased in (false, true),
            (f, c) in ((cow_shared_first, 1.0), (cow_shared_second, 2.0))
        du, reference = cow_shared_gradient(f, aliased, wrap)
        @test du ≈ c .* reference rtol = 1.0e-12
    end
    if Enzyme.has_dogfood_repair(:shared_callee_derivatives) && Enzyme.Compiler.SHARED_CALLEES_SUPPORTED[]
        after = Enzyme.Compiler.shared_callee_stats()
        # Shared, once for the checked calls and once for the others.
        @test after.compiled - stats.compiled >= 2
        @test after.reused > stats.reused
    end
end

# The arguments are disjoint, but when `flag` holds the merge writes active values
# into the Const matrix after the product and then reads them back. Decision
# 1bz5l37 requires an error on that path. Giving the aliased fields a shared
# derivative buffer must recover the gradient, including the original product.
struct COWMergeHolder
    B::Matrix{Float64}
    b::Vector{Float64}   # vec(B): the same memory
end
COWMergeHolder(B::Matrix{Float64}) = COWMergeHolder(B, vec(B))

@noinline function cow_merge_store!(p, y)
    @inbounds for i in eachindex(y)
        p[i] = exp(1.0e-3 * y[i])
    end
    return nothing
end

# The product reads B, a callee writes the merge.
function cow_merge_call(u, y, z, h, flag)
    mul!(y, h.B, u)
    p = flag ? h.b : z
    cow_merge_store!(p, y)
    s = 0.0
    @inbounds for i in eachindex(y)
        s += y[i] + p[i]
    end
    return s
end

# The product reads B, this function writes the merge.
function cow_merge_store(u, y, z, h, flag)
    mul!(y, h.B, u)
    p = flag ? h.b : z
    @inbounds for i in eachindex(y)
        p[i] = exp(1.0e-3 * y[i])
    end
    s = 0.0
    @inbounds for i in eachindex(y)
        s += y[i] + p[i]
    end
    return s
end

# Loads read B's first column, this function writes the merge.
function cow_merge_loads(u, y, z, h, flag)
    b = h.b
    t = 0.0
    @inbounds for i in eachindex(y)
        t += b[i] * u[1] * u[2]
    end
    p = flag ? h.b : z
    @inbounds for i in eachindex(y)
        p[i] = exp(1.0e-3 * u[1] * i)
    end
    s = t
    @inbounds for i in eachindex(y)
        s += p[i]
    end
    return s
end

@testset "A Const vector merged with a Duplicated one and written after the read" begin
    n, d = 50, 4
    B0 = [sin(0.37i + 1.3j) / 4 for i in 1:n, j in 1:d]
    u = [0.3 + 0.1 * sin(k) for k in 1:d]
    y0 = B0 * u
    product_gradient = B0' * (1 .+ 1.0e-3 .* exp.(1.0e-3 .* y0))
    c = sum(B0[:, 1])
    loads_gradient = zeros(d)
    loads_gradient[1] = u[2] * c + sum(1.0e-3 * i * exp(1.0e-3 * u[1] * i) for i in 1:n)
    loads_gradient[2] = u[1] * c
    @testset "$f flag=$flag" for (f, reference) in (
                (cow_merge_call, product_gradient),
                (cow_merge_store, product_gradient),
                (cow_merge_loads, loads_gradient),
            ), flag in (false, true)
        h = COWMergeHolder(copy(B0))
        y, dy, z, dz = zeros(n), zeros(n), zeros(n), zeros(n)
        du = zero(u)
        @test Enzyme.Compiler.const_args_disjoint(
            Const(f), Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(h), Const(flag)
        )
        if flag
            @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
                Reverse, f, Active, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(h), Const(flag),
            )
        end
        holder = flag ? Duplicated(COWMergeHolder(copy(B0)), COWMergeHolder(zero(B0))) : Const(h)
        autodiff(Reverse, f, Active, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), holder, Const(flag))
        @test du ≈ reference rtol = 1.0e-10
    end
end

# Mixed-activity sites through which nothing is written into memory a Const argument holds
# (`Enzyme.Compiler.exposes_written_memory`): the derivative that relies on the premise stays,
# so the matrix stays uncopied, and the gradient is right whichever side the merge takes.
struct COWMixedHolder
    B::Matrix{Float64}
    b::Vector{Float64}   # memory of its own
end

@noinline function cow_sumsq(v)
    t = 0.0
    @inbounds for i in eachindex(v)
        t += v[i] * v[i]
    end
    return t
end

# A merge of the Const vector with an active one, only read.
function cow_mixed_read(u, y, z, h, flag)
    mul!(y, h.B, u)
    v = flag ? h.b : y
    t = 0.0
    @inbounds for i in eachindex(v)
        t += v[i] * v[i]
    end
    return cow_probe(cow_finish!(z, y) + t)
end

# The same merge read by a callee.
function cow_mixed_readcall(u, y, z, h, flag)
    mul!(y, h.B, u)
    v = flag ? h.b : y
    return cow_probe(cow_finish!(z, y) + cow_sumsq(v))
end

# The Const vector stored beside an active one into a struct that a callee reads, merging
# the two: the shape of the operand pack ReactiveKernels passes beside its caches.
struct COWMixedPair
    a::Vector{Float64}
    c::Vector{Float64}
end
@noinline cow_pairread(p::COWMixedPair, flag) = cow_sumsq(flag ? p.a : p.c)
function cow_mixed_pair(u, y, z, h, flag)
    mul!(y, h.B, u)
    return cow_probe(cow_finish!(z, y) + cow_pairread(COWMixedPair(h.b, y), flag))
end

# `copyto!` from a view of the Const vector: the `SubArray` it builds for
# `copyto_unaliased!` holds either a fresh copy of the parent or the parent itself.
function cow_mixed_copyto(u, y, z, h, flag)
    copyto!(z, view(h.b, 1:length(z)))
    mul!(y, h.B, u)
    return cow_probe(cow_finish!(z, y))
end

# An array this function allocates, merged with an active one, only read.
function cow_mixed_fresh(u, y, z, h, flag)
    mul!(y, h.B, u)
    v = flag ? zeros(length(y)) : y
    t = 0.0
    @inbounds for i in eachindex(v)
        t += v[i] * v[i]
    end
    return cow_probe(cow_finish!(z, y) + t)
end

# The control writes the merge after the product. Sum the computed values
# directly so the log remains write-only on either path. The possible write
# through the mixed pointer must still force a copy of the matrix.
function cow_mixed_written(u, y, z, h, flag)
    mul!(y, h.B, u)
    p = flag ? h.b : z
    s = 0.0
    @inbounds for i in eachindex(y)
        value = exp(1.0e-3 * y[i])
        p[i] = value
        s += y[i] + value
    end
    return cow_probe(s)
end

function cow_mixed_setup()
    X, u = cow_setup()
    return COWMixedHolder(X, [cos(0.11i) for i in 1:COW_N]), u
end

# The gradient at u, and the native bytes live in its reverse pass beyond those before it.
function cow_mixed_gradient(f, flag)
    h, u = cow_mixed_setup()
    du = zero(u)
    y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
    GC.gc()
    pool = Enzyme.Compiler.tape_pool_limit!(0)
    before = COW_MALLINFO2[] == C_NULL ? 0 : cow_live_bytes()
    try
        autodiff(Reverse, f, Active, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(h), Const(flag))
        return du, COW_LIVE_IN_REVERSE[] - before
    finally
        Enzyme.Compiler.tape_pool_limit!(pool)
    end
end

@testset "Mixed-activity sites that write nothing into Const memory keep it uncopied" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    COW_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    matrix_bytes = COW_N * COW_D * sizeof(Float64)
    h0, u0 = cow_mixed_setup()
    y0 = h0.B * u0
    # Every function adds sum(exp.(1e-3 .* y)) for y = B * u; the second column says whether it
    # adds sum(y .^ 2) when `flag` is false, the third whether it adds sum(y) whatever `flag`.
    @testset "$f flag=$flag" for (f, squares, plain) in (
                (cow_mixed_read, true, false),
                (cow_mixed_readcall, true, false),
                (cow_mixed_pair, true, false),
                (cow_mixed_copyto, false, false),
                (cow_mixed_fresh, true, false),
                (cow_mixed_written, false, true),
            ), flag in (false, true)
        dy = 1.0e-3 .* exp.(1.0e-3 .* y0)
        squares && !flag && (dy .+= 2 .* y0)
        plain && (dy .+= 1)
        du, _ = cow_mixed_gradient(f, flag)
        @test du ≈ h0.B' * dy rtol = 1.0e-10
        if COW_MALLINFO2[] != C_NULL
            _, live = cow_mixed_gradient(f, flag)
            if f === cow_mixed_written
                @test live >= matrix_bytes
            else
                @test live < matrix_bytes ÷ 2
            end
        end
    end
end

# A Const argument's fields kept in a stack slot beside an active value, as Julia keeps a wide
# by-value argument, where the slot also holds an index tuple that a bounds check passes to
# `throw_boundserror`, which copies it out. Storing the Const pointer into the slot is a
# mixed-activity site; the copy reads bytes beside the pointer's field and does not expose it.
# `copied` names what is passed: the index tuple, or the slot from its start, whose copy
# takes the pointer along.
function cow_slot_copy_ir(copied)
    slot = "{ {} addrspace(10)*, {} addrspace(10)*, [2 x i64] }"
    src = copied == :index ? "%f2" : "%whole"
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    declare void @llvm.memcpy.p11i8.p11i8.i64(i8 addrspace(11)* noalias nocapture writeonly, i8 addrspace(11)* noalias nocapture readonly, i64, i1 immarg)
    declare void @ijl_throw({} addrspace(12)*)

    define internal void @throw_index([2 x i64] addrspace(11)* nocapture readonly %idx) {
    top:
      %box = alloca [2 x i64], align 8
      %dst = addrspacecast [2 x i64]* %box to i8 addrspace(11)*
      %src = bitcast [2 x i64] addrspace(11)* %idx to i8 addrspace(11)*
      call void @llvm.memcpy.p11i8.p11i8.i64(i8 addrspace(11)* %dst, i8 addrspace(11)* %src, i64 16, i1 false)
      call void @ijl_throw({} addrspace(12)* null)
      unreachable
    }

    define double @f($slot %ctx, {} addrspace(10)* %active, i1 %bad) {
    top:
      %slot = alloca $slot, align 8
      %f0 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 0
      %f1 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 1
      %f2 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 2
      %whole = bitcast $slot* %slot to [2 x i64]*
      %base = extractvalue $slot %ctx, 0
      store {} addrspace(10)* %base, {} addrspace(10)** %f0, align 8
      store {} addrspace(10)* %active, {} addrspace(10)** %f1, align 8
      %idx = extractvalue $slot %ctx, 2
      store [2 x i64] %idx, [2 x i64]* %f2, align 8
      br i1 %bad, label %err, label %ok

    err:
      %copied = addrspacecast [2 x i64]* $src to [2 x i64] addrspace(11)*
      call void @throw_index([2 x i64] addrspace(11)* %copied)
      unreachable

    ok:
      %reload = load {} addrspace(10)*, {} addrspace(10)** %f0, align 8
      %data = addrspacecast {} addrspace(10)* %reload to double addrspace(11)*
      %v = load double, double addrspace(11)* %data, align 8
      ret double %v
    }
    """
end

# Whether the store of `%base` into the slot in `@f` of `ir` is a mixed-activity site that can
# expose written memory.
function cow_site_exposes(ir::String)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        for inst in (first(mod.functions["f"].blocks)).instructions
            inst isa LLVM.StoreInst || continue
            data2 = inst.operands[1]
            data2.name == "base" || continue
            return Enzyme.Compiler.exposes_written_memory(inst, data2, nothing)
        end
        error("no store of %base")
    end
end

@testset "A copy out of a stack slot beside a Const pointer's field" begin
    @test !cow_site_exposes(cow_slot_copy_ir(:index))
    @test cow_site_exposes(cow_slot_copy_ir(:whole))
end

# A mixed-activity site whose inactive operand is an LLVM aggregate with an array or vector in
# it, as a closure that captures a tuple holds (snag `dogfood-holds-po-74043cc4`): `%base` goes
# into a stack slot that a function which may write through it receives. Whether the site can
# expose written memory follows the element type of the array or vector.
function cow_aggregate_site_ir(agg::String)
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    declare void @writes($agg*)

    define void @f($agg %base) {
    top:
      %slot = alloca $agg, align 16
      store $agg %base, $agg* %slot, align 16
      call void @writes($agg* %slot)
      ret void
    }
    """
end

@testset "A mixed-activity site whose inactive operand holds an LLVM array or vector" begin
    @testset "$agg" for (agg, exposes) in (
            "{ double, [2 x {} addrspace(10)*] }" => true,
            "[2 x {} addrspace(10)*]" => true,
            "<2 x {} addrspace(10)*>" => true,
            "{ double, [2 x double] }" => false,
            "<2 x double>" => false,
        )
        @test cow_site_exposes(cow_aggregate_site_ir(agg)) == exposes
    end
    LLVM.Context() do ctx
        ptr = LLVM.PointerType(LLVM.Int8Type())
        @test Enzyme.Compiler.read_plan_holds_pointer_or_ptrint(LLVM.VectorType(ptr, 2))
        @test Enzyme.Compiler.read_plan_holds_pointer_or_ptrint(LLVM.VectorType(LLVM.Int64Type(), 2))
        @test !Enzyme.Compiler.read_plan_holds_pointer_or_ptrint(LLVM.VectorType(LLVM.DoubleType(), 2))
    end
end

# The pointer read back from the slot also goes, on the path of a bounds check, into a second
# slot that a helper boxes into the error it throws (Julia's `throw_boundserror` with the array
# it indexed). A helper that never returns ends the run unless a handler on the stack catches
# the error and goes on, so the boxed pointer reaches no later code. `caller` is the function
# that calls `@f` from within a `try`: none, one whose catch block returns (`:resumes`), one
# whose catch block rethrows (`:rethrows`, Julia's `try ... finally`), or none but another
# function with a catch block that returns (`:unrelated`). A helper not marked `noreturn` is
# followed and boxes the pointer where the walk cannot follow it.
function cow_throw_box_ir(noreturn::Bool, caller::Symbol)
    slot = "{ {} addrspace(10)*, {} addrspace(10)* }"
    held = "[1 x {} addrspace(10)*]"
    callee = caller === :unrelated ? "@other" : "@f"
    catchblock = caller === :rethrows ? """
        call void @ijl_rethrow()
          unreachable""" : "ret double 0.0"
    handler = caller === :none ? "" : """
        declare i32 @julia.except_enter() #1
        declare void @ijl_pop_handler(i32)
        declare void @ijl_rethrow() #0
        declare double @other($slot, {} addrspace(10)*, i1)
        define double @caller($slot %ctx, {} addrspace(10)* %active, i1 %bad) {
        top:
          %h = call i32 @julia.except_enter() #1
          %ok = icmp eq i32 %h, 0
          br i1 %ok, label %try, label %catch
        try:
          %r = call double $callee($slot %ctx, {} addrspace(10)* %active, i1 %bad)
          call void @ijl_pop_handler(i32 1)
          ret double %r
        catch:
          call void @ijl_pop_handler(i32 1)
          $catchblock
        }
        """
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    declare {} addrspace(10)* @julia.gc_alloc_obj({}**, i64, {} addrspace(10)*)
    declare {} addrspace(10)* @make_error({} addrspace(10)*)
    declare void @ijl_throw({} addrspace(12)*) #0
    $handler
    define internal void @throw_holding($held addrspace(11)* nocapture readonly %held) $(noreturn ? "#0" : "") {
    top:
      %box = call noalias nonnull {} addrspace(10)* @julia.gc_alloc_obj({}** null, i64 8, {} addrspace(10)* null)
      %src = getelementptr inbounds $held, $held addrspace(11)* %held, i64 0, i64 0
      %dst = addrspacecast {} addrspace(10)* %box to {} addrspace(10)* addrspace(11)*
      %v = load {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %src, align 8
      store {} addrspace(10)* %v, {} addrspace(10)* addrspace(11)* %dst, align 8
      %err = call {} addrspace(10)* @make_error({} addrspace(10)* %box)
      %e = addrspacecast {} addrspace(10)* %err to {} addrspace(12)*
      call void @ijl_throw({} addrspace(12)* %e)
      unreachable
    }

    define double @f($slot %ctx, {} addrspace(10)* %active, i1 %bad) {
    top:
      %slot = alloca $slot, align 8
      %f0 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 0
      %f1 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 1
      %base = extractvalue $slot %ctx, 0
      store {} addrspace(10)* %base, {} addrspace(10)** %f0, align 8
      store {} addrspace(10)* %active, {} addrspace(10)** %f1, align 8
      %reload = load {} addrspace(10)*, {} addrspace(10)** %f0, align 8
      br i1 %bad, label %err, label %ok

    err:
      %heldslot = alloca $held, align 8
      %h0 = getelementptr inbounds $held, $held* %heldslot, i64 0, i64 0
      store {} addrspace(10)* %reload, {} addrspace(10)** %h0, align 8
      %hc = addrspacecast $held* %heldslot to $held addrspace(11)*
      call void @throw_holding($held addrspace(11)* %hc)
      unreachable

    ok:
      %data = addrspacecast {} addrspace(10)* %reload to double addrspace(11)*
      %v = load double, double addrspace(11)* %data, align 8
      ret double %v
    }

    attributes #0 = { noreturn }
    attributes #1 = { returns_twice }
    """
end

@testset "A Const pointer boxed into an error that a call throws" begin
    @testset "caller $caller" for caller in (:none, :rethrows, :unrelated)
        @test !cow_site_exposes(cow_throw_box_ir(true, caller))
        @test cow_site_exposes(cow_throw_box_ir(false, caller))
    end
    @test cow_site_exposes(cow_throw_box_ir(true, :resumes))
end

# The pointer read back from the slot is copied (`copy`'s `jl_array_copy`, which writes
# nothing the array refers to). Without the array's Julia type the copy may share what its
# elements point to, so the walk follows it: reading the copy exposes nothing, writing
# through it does. (A copy of elements that hold no references, which `abs_typeof` tells,
# shares nothing and is not followed.)
function cow_array_copy_ir(writes::Bool)
    slot = "{ {} addrspace(10)*, {} addrspace(10)* }"
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    declare {} addrspace(10)* @ijl_array_copy({} addrspace(10)*)

    define double @f($slot %ctx, {} addrspace(10)* %active) {
    top:
      %slot = alloca $slot, align 8
      %f0 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 0
      %f1 = getelementptr inbounds $slot, $slot* %slot, i64 0, i32 1
      %base = extractvalue $slot %ctx, 0
      store {} addrspace(10)* %base, {} addrspace(10)** %f0, align 8
      store {} addrspace(10)* %active, {} addrspace(10)** %f1, align 8
      %reload = load {} addrspace(10)*, {} addrspace(10)** %f0, align 8
      %copy = call {} addrspace(10)* @ijl_array_copy({} addrspace(10)* %reload)
      %data = addrspacecast {} addrspace(10)* %copy to double addrspace(11)*
      $(writes ? "store double 1.0, double addrspace(11)* %data, align 8" : "")
      %v = load double, double addrspace(11)* %data, align 8
      ret double %v
    }
    """
end

@testset "A Const array copied out of a stack slot" begin
    @test !cow_site_exposes(cow_array_copy_ir(false))
    @test cow_site_exposes(cow_array_copy_ir(true))
end

# The check `autodiff` makes before a call of a derivative that relies on it.
@testset "Const arguments that share memory with the others" begin
    disjoint = Enzyme.Compiler.const_args_disjoint
    X = [sin(0.37i + 1.3j) for i in 1:6, j in 1:4]
    u = collect(1.0:4.0)
    du = zero(u)
    f = Const(cow_direct)
    @test disjoint(f, Duplicated(u, du), Const(X), Duplicated(zeros(6), zeros(6)))
    @test disjoint(f, Duplicated(u, du), Const((X, vec(X))), Duplicated((Ref(zeros(6)),), (Ref(zeros(6)),)))
    @test disjoint(f, Duplicated(u, du), Const(X), Duplicated(copy(X), zero(X)))
    @test disjoint(f, Active(1.0), Const(X))
    # The same memory reached from both sides, directly or through references.
    @test !disjoint(f, Duplicated(u, du), Const((u,)))
    @test !disjoint(f, Const(X), Duplicated(vec(X), zeros(24)))
    @test !disjoint(f, Const(X), Duplicated(view(X, :, 2), view(zero(X), :, 2)))
    @test !disjoint(f, Const(view(X, 2:3, 1)), Duplicated(X, zero(X)))
    @test !disjoint(f, Const(X), Duplicated((Ref(X),), (Ref(zero(X)),)))
    @test disjoint(f, Const(Ref(1.0)), Duplicated(Ref(1.0), Ref(0.0)))
    r = Ref(1.0)
    @test !disjoint(f, Const(r), Duplicated(r, Ref(0.0)))
    GC.@preserve X begin
        w = unsafe_wrap(Array, pointer(X, 7), 5)
        @test !disjoint(f, Const(X), Duplicated(w, zeros(5)))
    end
    # A function object that captures an argument.
    g = let u = u
        t -> sum(t) + sum(u)
    end
    @test !disjoint(Const(g), Duplicated(u, du))
    @test disjoint(Const(g), Duplicated(copy(u), du))
    # What the check cannot see through counts as shared.
    @test !disjoint(f, Const((pointer(X),)), Duplicated(u, du))
    @test disjoint(f, Const((Ptr{Float64}(C_NULL),)), Duplicated(u, du))
    nested = Any[1.0]
    for _ in 1:(Enzyme.Compiler.DISJOINT_WALK_MAX_DEPTH + 1)
        nested = Any[nested]
    end
    @test !disjoint(f, Const(nested), Duplicated(u, du))
end

# The check before each call compares the arrays' byte ranges in code generated for the
# argument types, without allocating, when all memory is arrays of plain values.
plain_check(f, u, du, X, cs) =
    Enzyme.Compiler.const_args_disjoint(f, Duplicated(u, du), Const(X), map(Const, cs)...)

@testset "The check allocates nothing for arrays of plain values" begin
    X = [sin(0.37i + 1.3j) for i in 1:6, j in 1:4]
    u = collect(1.0:4.0)
    du = zero(u)
    cs = Tuple([0.1i, 0.2i] for i in 1:3)
    f = Const(cow_direct)
    @test plain_check(f, u, du, X, cs)
    @test !plain_check(f, u, du, X, (cs..., u))
    @test (@allocated plain_check(f, u, du, X, cs)) == 0
    @test Enzyme.Compiler.plain_annotations(f, (Duplicated(u, du), Const((X, view(X, :, 1)))))
    @test !Enzyme.Compiler.plain_annotations(f, (Duplicated(u, du), Const(Ref(1.0))))
    @test !Enzyme.Compiler.plain_annotations(f, (Duplicated(u, du), Const([u])))
end

# A few comparisons take less time than finding the recorded answer, so they come first, and the
# caller holds no reference to the table of answers.
applies_plain(ptr, f, u, du, c) =
    Enzyme.Compiler.disjoint_derivative_applies(ptr, f, (Duplicated(u, du), Const(c)))

@testset "A few arrays of plain values are compared before the recorded answer" begin
    C = Enzyme.Compiler
    u, c = collect(1.0:4.0), collect(5.0:8.0)
    du = zero(u)
    f = Const(cow_direct)
    # Low addresses, where no derivative's code can be, and none the testsets below record.
    unrecorded, any_arguments = Ptr{Cvoid}(UInt(72)), Ptr{Cvoid}(UInt(88))
    C.no_disjoint_check!(any_arguments)
    for (other, apart) in ((c, true), (u, false), (view(u, 2:3), false), (Float64[], true), ((c, u), false))
        @test applies_plain(unrecorded, f, u, du, other) == apart
        @test applies_plain(any_arguments, f, u, du, other)
    end
    @test C.needs_disjoint_check(unrecorded)
    @test (@allocated applies_plain(unrecorded, f, u, du, c)) == 0

    types = Tuple{Ptr{Cvoid}, typeof(f), typeof(u), typeof(du), typeof(c)}
    code = sprint(io -> code_llvm(io, applies_plain, types; debuginfo = :none))
    @test occursin("recorded_disjoint_answer", code)
    @test !occursin("gcframe", code) && !occursin("ht_keyindex", code)
    # With more arrays the recorded answer comes first, as one lookup saves all comparisons.
    many = ntuple(i -> [Float64(i)], C.DisjointCheck.PLAIN_DISJOINT_FIRST_PAIRS)
    @test applies_plain(unrecorded, f, u, du, many)
    @test !applies_plain(unrecorded, f, u, du, (many..., u))
    @test applies_plain(any_arguments, f, u, du, (many..., u))
end

# Other arguments are walked. The walk keeps its state per task, so a check that reaches no
# more objects than an earlier one of its task allocates nothing, and each check starts afresh.
mutable struct COWWalked
    X::Matrix{Float64}
    next::Any
end

walked_check(f, u, du, h, rows) =
    Enzyme.Compiler.const_args_disjoint(f, Duplicated(u, du), Const(h), Const(rows))

@testset "The walk allocates nothing once warm" begin
    f = Const(cow_direct)
    u = collect(1.0:4.0)
    du = zero(u)
    h = COWWalked([sin(0.37i + 1.3j) for i in 1:6, j in 1:4], nothing)
    h.next = h
    rows = [collect(0.1:0.1:0.3) for _ in 1:4]
    shared = [rows; [u]]
    @test !Enzyme.Compiler.plain_annotations(f, (Duplicated(u, du), Const(h), Const(rows)))
    @test walked_check(f, u, du, h, rows)
    @test !walked_check(f, u, du, h, shared)
    @test walked_check(f, u, du, h, rows)
    @test (@allocated walked_check(f, u, du, h, rows)) == 0
    # Enough objects that the set of objects reached grows; later checks reuse it.
    many = [COWWalked(fill(Float64(i), 2, 2), nothing) for i in 1:3000]
    @test walked_check(f, u, du, many, rows)
    @test (@allocated walked_check(f, u, du, many, rows)) == 0
    @test (@allocated walked_check(f, u, du, h, rows)) == 0
    X = many[2999].X
    @test !walked_check(f, vec(X), zeros(4), many, rows)
    @test walked_check(f, u, du, many, rows)
end

# A value stored inline in a struct whose type does not name the value's type. Inference took the
# walk of such a field for a recursion that may not end, and each call then put the value on the
# heap. Which calls it gave up on depends on the types inferred before, so each test below has
# types of its own.
struct COWGrow{T}
    x::T
    next::Vector{COWGrow{Tuple{T}}}
end
struct COWCounters
    at::Ptr{Int}
    n::Int
end
struct COWRow
    data::Tuple{Vector{Float64}, Int}
    n::Int
end
struct COWRows
    row::COWRow
    pair::Pair{Symbol, Tuple{Vector{Float64}, Vector{Int}}}
end
struct COWMaybe
    at::Union{Nothing, Tuple{Ptr{Int}, Int}}
    row::Union{Nothing, Tuple{Vector{Float64}, Int}}
end
struct COWStore{B, K}
    buffers::B
    more::K
end
struct COWHeld{A <: COWStore}
    store::A
    before::Int
end

cow_get(a::COWHeld, i) = @inbounds a.store.buffers[1][a.before + i]
cow_set!(a::COWHeld, v, i) = @inbounds a.store.buffers[1][a.before + i] = v

# Reads `c` and writes afterwards, so its derivative relies on the check.
function cow_held(q, c)
    for i in 1:3
        cow_set!(q, cow_get(q, i) * c[i], 3 + i)
    end
    cow_set!(q, cow_get(q, 4) + c[1] * cow_get(q, 2), 4)
    return cow_get(q, 4)^2 + cow_get(q, 5)^2 + cow_get(q, 6)^2
end
# The same with the constants inside a struct, where the check follows the read plan.
cow_held_row(q, r) = cow_held(q, r.row.data[1])

cow_held_gradient(f::F, q, dq, c) where {F} =
    autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(q, dq), Const(c))[2]
cow_walk_bytes(f, u, du, c) = @allocated Enzyme.Compiler.const_args_disjoint(f, Duplicated(u, du), Const(c))
cow_gradient_bytes(f::F, q, dq, c) where {F} = @allocated cow_held_gradient(f, q, dq, c)

@testset "The check does not allocate for values stored inline" begin
    held(x, more) = COWHeld(COWStore((x,), more), 0)
    row() = COWRow(([1.0, 2.0, 3.0], 1), 2)
    rows() = COWRows(row(), :a => ([1.0], [1]))
    numbers = zeros(Int, 8)
    null = Ptr{Int}(C_NULL)
    f = Const(cow_direct)
    c = [1.0]
    GC.@preserve numbers for (more, disjoint) in (
            COWCounters(pointer(numbers), 2) => false, COWCounters(null, 2) => true, row() => true, rows() => true,
            COWMaybe((null, 1), ([1.0], 1)) => true, COWMaybe((pointer(numbers), 1), nothing) => false,
            [row() for _ in 1:10] => true, [COWCounters(null, i) for i in 1:10] => true, Any[row(), rows()] => true,
        )
        q, dq = held(zeros(6), more), held(zeros(6), more)
        for (u, du, k) in ((q, dq, c), (c, zero(c), q))
            @test Enzyme.Compiler.const_args_disjoint(f, Duplicated(u, du), Const(k)) == disjoint
            @test cow_walk_bytes(f, u, du, k) == 0
        end
    end

    x = [0.3, 0.1, 0.2, 0.0, 0.0, 0.0]
    constants = [1.0, 2.0, 3.0]
    # With `y = x[1:3] .* constants` and `y[1] += constants[1] * x[2]`, the derivative of `sum(abs2, y)`.
    expected = [2 * 0.4, 2 * 0.4 + 2 * 0.2 * 2, 2 * 0.6 * 3, 0, 0, 0]
    GC.@preserve numbers for (g, k, more) in (
            (cow_held, constants, COWCounters(pointer(numbers), 2)), (cow_held, constants, rows()),
            (cow_held_row, rows(), [rows()]),
        )
        k isa COWRows && copyto!(k.row.data[1], constants)
        q, dq = held(copy(x), more), held(zeros(6), more)
        cow_held_gradient(g, q, dq, k)
        @test dq.store.buffers[1] ≈ expected
        cow_gradient_bytes(g, q, dq, k)
        @test cow_gradient_bytes(g, q, dq, k) == 0
    end
end

@testset "Inference follows the walk into values stored inline, and ends" begin
    # Set when Enzyme is compiled, and kept in its image.
    for walk in Enzyme.Compiler.FOLLOWED_WALKS, m in methods(walk)
        @test m.recursion_relation === Returns(true)
    end
    # The type of each `next` is deeper than the one before, without end. Later versions of Julia
    # print that they overflowed the stack for such a type, whether or not the limit is lifted.
    if VERSION < v"1.12"
        x = COWGrow([1.0], [COWGrow(([2.0],), COWGrow{Tuple{Tuple{Vector{Float64}}}}[])])
        c = [1.0]
        for (more, disjoint) in (x => true, COWGrow(c, typeof(x.next)()) => false, COWGrow([1.0], [COWGrow((c,), typeof(x.next[1].next)())]) => false)
            u = COWStore((zeros(6),), more)
            @test Enzyme.Compiler.const_args_disjoint(Const(cow_direct), Duplicated(u, u), Const(c)) == disjoint
            @test Enzyme.Compiler.const_args_disjoint(Const(cow_direct), Duplicated(c, c), Const(u)) == disjoint
        end
    end
end

# The table of derivatives that need no check survives collections while it grows. Julia
# 1.10.12 lost the table when it was a `Set` in an `@atomic` field: the first addition after
# a collection then segfaulted in `copy`, and writing a package image aborted in the GC.
@testset "Derivatives that need no check stay recorded across collections" begin
    # Low addresses, where no derivative's code can be.
    addresses = [Ptr{Cvoid}(UInt(16) * i) for i in 1:4000]
    for (i, ptr) in enumerate(addresses)
        Enzyme.Compiler.no_disjoint_check!(ptr)
        if i % 50 == 0
            [Vector{Float64}(undef, 8) for _ in 1:2000]
            GC.gc(false)
        end
    end
    GC.gc(false)
    @test !any(Enzyme.Compiler.needs_disjoint_check, addresses)
    @test Enzyme.Compiler.needs_disjoint_check(Ptr{Cvoid}(UInt(8)))
end

# A check that reaches more than `DISJOINT_CHECK_MAX_VISITS` objects on one side is given up:
# `autodiff` runs the ordinary derivative, for that call and every later one of the derivative,
# without walking again. `const_args_disjoint` itself has no bound.
applies_check(ptr, f, u, du, c) =
    Enzyme.Compiler.disjoint_derivative_applies(ptr, f, (Duplicated(u, du), Const(c)))

@testset "A check that reaches too much runs the ordinary derivative from then on" begin
    u = collect(1.0:4.0)
    du = zero(u)
    many = [Ref(Float64(i)) for i in 1:(Enzyme.Compiler.DISJOINT_CHECK_MAX_VISITS + 1)]
    few = [Ref(1.0)]
    f = Const(cow_direct)
    # Low addresses, where no derivative's code can be, and none the testset above records.
    p1, p2 = Ptr{Cvoid}(UInt(24)), Ptr{Cvoid}(UInt(40))
    @test applies_check(p1, f, u, du, few)
    @test Enzyme.Compiler.needs_disjoint_check(p1)
    @test !applies_check(p1, f, u, du, many)
    @test !Enzyme.Compiler.needs_disjoint_check(p1)
    @test !applies_check(p1, f, u, du, few)
    @test applies_check(p2, f, u, du, few)
    @test !applies_check(p2, f, u, du, [few; [Ref(1.0), u]])
    @test Enzyme.Compiler.needs_disjoint_check(p2)
    @test Enzyme.Compiler.const_args_disjoint(f, Duplicated(u, du), Const(many))
    # A recorded answer is read without a walk.
    @test (@allocated applies_check(p1, f, u, du, many)) == 0
end

# Whether Reverse requested the variant compiled with ConstArgsDisjoint. The gradient alone
# would not reveal that the compiler built a derivative only to throw it away.
function cow_large_first(u, X, y, z, cells)
    mul!(y, X, u)
    return cow_finish!(z, y) + cells[1][]
end

cow_small_first(u, X, y, z, cells) = cow_large_first(u, X, y, z, cells)

function cow_variants(f)
    C = Enzyme.Compiler
    entries = @lock C.cache_publish_lock copy(C.autodiff_cache)
    variants = Set{Bool}()
    for cached in values(entries)
        params = cached.job.config.params
        params.TT.parameters[1] === Const{typeof(f)} || continue
        push!(variants, params.constArgsDisjoint)
    end
    return variants
end

function cow_cells_gradient(f, cells)
    X, u = cow_setup()
    du = zero(u)
    y = zeros(COW_N)
    z = similar(y)
    dcells = [Ref(0.0) for _ in cells]
    autodiff(
        Reverse, f, Active, Duplicated(u, du), Const(X),
        Duplicated(y, zero(y)), Duplicated(z, zero(y)), Duplicated(cells, dcells),
    )
    @test dcells[1][] == 1.0
    return du
end

@testset "Skip compiling a checked derivative already over the non-Const budget" begin
    C = Enzyme.Compiler
    # One visit for each of u, y, z and cells, and one per distinct Ref.
    many = [Ref(Float64(i)) for i in 1:(C.DISJOINT_CHECK_MAX_VISITS - 3)]
    limit = many[1:(end - 1)]
    few = many[1:1]
    X, u = cow_setup()
    reference = X' * (1.0e-3 .* exp.(1.0e-3 .* (X * u)))
    @test cow_cells_gradient(cow_large_first, many) ≈ reference rtol = 1.0e-12
    @test cow_cells_gradient(cow_large_first, few) ≈ reference rtol = 1.0e-12
    @test cow_variants(cow_large_first) == Set([false])
    @test cow_cells_gradient(cow_small_first, limit) ≈ reference rtol = 1.0e-12
    @test cow_variants(cow_small_first) == Set([true])
    @test cow_cells_gradient(cow_small_first, many) ≈ reference rtol = 1.0e-12
    @test cow_variants(cow_small_first) == Set([false, true])

    # A successful trial says nothing about aliasing, even on a later call of the same type.
    ptr = Ptr{Cvoid}(UInt(56))
    f = Const(cow_direct)
    a = Duplicated(few, [Ref(0.0)])
    separate = (a, Const(Ref(1.0)))
    shared = (a, Const(few[1]))
    @test C.try_disjoint_derivative(f, separate)
    @test C.disjoint_derivative_applies(ptr, f, separate)
    @test C.try_disjoint_derivative(f, shared)
    @test !C.disjoint_derivative_applies(ptr, f, shared)
    @test C.disjoint_derivative_applies(ptr, f, separate)
end

# The same through `autodiff`: a Const argument whose *read* memory reaches too much runs the
# ordinary derivative (copying the matrix) from then on, with the same gradient, while a large
# *unread* field in the same Const tuple is skipped by the compile-time read plan and keeps the
# matrix uncopied.
function cow_direct_reads_many(u, X, y, z, consts)
    mul!(y, X, u)
    s = 0.0
    for r in consts[3]
        s += r[]
    end
    return cow_probe(cow_finish!(z, y) + 0.0 * s)
end

function cow_direct_reads_many_few(u, X, y, z, consts)
    mul!(y, X, u)
    s = 0.0
    for r in consts[3]
        s += r[]
    end
    return cow_probe(cow_finish!(z, y) + 0.0 * s)
end

@testset "A Const argument that reaches too much keeps the copy" begin
    reference, _ = cow_gradient(cow_fresh)
    many = [Ref(Float64(i)) for i in 1:(Enzyme.Compiler.DISJOINT_CHECK_MAX_VISITS + 1)]
    du, _ = cow_gradient(cow_direct; extra = (many,))
    @test du ≈ reference rtol = 1.0e-12
    du, _ = cow_gradient(cow_direct_reads_many; extra = (many,))
    @test du ≈ reference rtol = 1.0e-12
    du, _ = cow_gradient(cow_direct_reads_many_few; extra = ([Ref(1.0)],))
    @test du ≈ reference rtol = 1.0e-12
    if COW_MALLINFO2[] != C_NULL
        matrix_bytes = COW_N * COW_D * sizeof(Float64)
        # `cow_direct` does not read `consts[3]`, so the read plan skips `many` and keeps the
        # matrix uncopied.
        _, live = cow_gradient(cow_direct; extra = (many,))
        @test live < matrix_bytes ÷ 2
        # `cow_direct_reads_many` reads `consts[3]`: few objects stay uncopied, too many give
        # up the check once per derivative and copy on that call and every later one.
        _, live = cow_gradient(cow_direct_reads_many_few; extra = ([Ref(1.0)],))
        @test live < matrix_bytes ÷ 2
        _, live = cow_gradient(cow_direct_reads_many; extra = (many,))
        @test live >= matrix_bytes
        _, live = cow_gradient(cow_direct_reads_many; extra = ([Ref(1.0)],))
        @test live >= matrix_bytes
    else
        @test_skip COW_MALLINFO2[] != C_NULL
    end
end

# ---- Compile-time Const read plan ----

struct COWWithType
    T::Type{Float64}
    X::Matrix{Float64}
    unused::Vector{Any}
end

function cow_with_type(u, y, z, s::COWWithType)
    mul!(y, s.X, u)
    return cow_probe(cow_finish!(z, y))
end

struct COWWithPtr
    p::Ptr{Float64}
    X::Matrix{Float64}
    unused::Vector{Any}
end

function cow_reads_ptr(u, y, z, s::COWWithPtr)
    mul!(y, s.X, u)
    v = unsafe_load(s.p)
    return cow_probe(cow_finish!(z, y) + 0.0 * v)
end

function cow_ignores_ptr(u, y, z, s::COWWithPtr)
    mul!(y, s.X, u)
    return cow_probe(cow_finish!(z, y))
end

mutable struct COWPair
    s::Vector{Float64}
    b::Matrix{Float64}
    unused::Vector{Any}
end

function cow_two_plans(u, y, z, pair::Tuple{COWPair, COWPair})
    c = sum(pair[1].s)
    mul!(y, pair[2].b, u)
    return cow_probe(cow_finish!(z, y) + 0.0 * c)
end

mutable struct COWLink
    X::Matrix{Float64}
    next::Union{Nothing, COWLink}
end

function cow_linked_list(u, y, z, head::COWLink, steps::Int)
    cur = head
    for _ in 1:steps
        nxt = cur.next
        nxt === nothing && break
        cur = nxt
    end
    mul!(y, cur.X, u)
    return cow_probe(cow_finish!(z, y))
end

struct COWRuleBox
    X::Matrix{Float64}
    hidden::Matrix{Float64}
end

@noinline cow_custom_use(u, box::COWRuleBox) = sum(box.X * u)

function EnzymeRules.augmented_primal(config, ::Const{typeof(cow_custom_use)}, ::Type{RT}, u::Duplicated, box::Const{COWRuleBox}) where {RT}
    primal = EnzymeRules.needs_primal(config) ? sum(box.val.X * u.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(cow_custom_use)}, dret::Active, tape, u::Duplicated, box::Const{COWRuleBox})
    mul!(u.dval, box.val.hidden', fill(dret.val, size(box.val.hidden, 1)), 1.0, 1.0)
    return (nothing, nothing)
end

function cow_with_custom(u, y, z, box::COWRuleBox)
    r = cow_custom_use(u, box)
    mul!(y, box.X, u)
    return cow_probe(cow_finish!(z, y) + r)
end

@noinline cow_inactive_read(box::COWRuleBox) = box.hidden[1]
EnzymeRules.inactive(::typeof(cow_inactive_read), ::Any) = true

function cow_with_inactive(u, y, z, box::COWRuleBox)
    mul!(y, box.X, u)
    c = cow_inactive_read(box)
    return cow_probe(cow_finish!(z, y) + 0.0 * c)
end

@noinline function cow_copy_and_sum(v::Vector{Float64})
    c = copy(v)
    s = 0.0
    @inbounds for x in c
        s += x
    end
    return s
end

struct COWWithCopy
    X::Matrix{Float64}
    v::Vector{Float64}
    unused::Vector{Any}
end

function cow_reads_copy(u, y, z, s::COWWithCopy)
    mul!(y, s.X, u)
    c = cow_copy_and_sum(s.v)
    return cow_probe(cow_finish!(z, y) + 0.0 * c)
end

function cow_run_live(f, args...)
    GC.gc()
    pool = Enzyme.Compiler.tape_pool_limit!(0)
    before = COW_MALLINFO2[] == C_NULL ? 0 : cow_live_bytes()
    try
        autodiff(Reverse, Const(f), Active, args...)
        return COW_LIVE_IN_REVERSE[] - before
    finally
        Enzyme.Compiler.tape_pool_limit!(pool)
    end
end

@testset "Compile-time Const read plan skips unread memory and catches read aliases" begin
    X, u = cow_setup()
    reference, _ = cow_gradient(cow_fresh)
    alias_reference = 1.0e-3 .* (X' * exp.(1.0e-3 .* (X * u)))
    many = Any[Ref(Float64(i)) for i in 1:(Enzyme.Compiler.DISJOINT_CHECK_MAX_VISITS + 1)]
    matrix_bytes = COW_N * COW_D * sizeof(Float64)

        # Zero-sized Type{Float64} field before the read matrix: disjoint stays uncopied even with
    # a huge unread sibling, and aliasing the read matrix is still caught.
    @testset "Type field before read matrix and huge unread sibling" begin
        du = zero(u)
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
        s = COWWithType(Float64, X, many)
        before_plans = keys(Enzyme.Compiler.disjoint_checks())
        cow_run_live(cow_with_type, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
        after_plans = keys(Enzyme.Compiler.disjoint_checks())
        new_plans = collect(setdiff(after_plans, before_plans))
        @test length(new_plans) == 1
        plan_ptr = Ptr{Cvoid}(new_plans[1])
        @test Enzyme.Compiler.disjoint_check(plan_ptr) isa Enzyme.Compiler.ConstReadPlan
        fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0)
        live = cow_run_live(cow_with_type, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
        @test du ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live < matrix_bytes ÷ 2

        # Planned check allocates nothing once warm.
        check_args = (Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
        planned_call(ptr, f, args) = Enzyme.Compiler.disjoint_derivative_applies(ptr, f, args)
        @test planned_call(plan_ptr, Const(cow_with_type), check_args)
        @test (@allocated planned_call(plan_ptr, Const(cow_with_type), check_args)) == 0

        # Alias the read matrix `s.X` with the written buffer `z`: must copy and keep the right gradient.
        X2, _ = cow_setup()
        s2 = COWWithType(Float64, X2, many)
        du2 = zero(u)
        y2, dy2 = zeros(COW_N), zeros(COW_N)
        z2, dz2 = vec(X2), zeros(COW_N * COW_D)
        @test !planned_call(plan_ptr, Const(cow_with_type), (Duplicated(u, du2), Duplicated(y2, dy2), Duplicated(z2, dz2), Const(s2)))
        live_alias = cow_run_live(cow_with_type, Duplicated(u, du2), Duplicated(y2, dy2), Duplicated(z2, dz2), Const(s2))
        @test du2 ≈ alias_reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_alias >= matrix_bytes
    end

    # Raw Ptr{Float64} (lowered as i64 in LLVM): reading it forces fallback; ignoring it does not.
    @testset "Read vs unread raw Ptr field" begin
        du = zero(u)
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), fill(2.0, COW_N), zeros(COW_N)
        GC.@preserve z begin
            s = COWWithPtr(pointer(z), X, many)
            cow_run_live(cow_reads_ptr, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
            fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0); fill!(z, 2.0)
            live_read = cow_run_live(cow_reads_ptr, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
            @test du ≈ reference rtol = 1.0e-12
            COW_MALLINFO2[] != C_NULL && @test live_read >= matrix_bytes

            fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0); fill!(z, 2.0)
            cow_run_live(cow_ignores_ptr, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
            fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0); fill!(z, 2.0)
            live_ignore = cow_run_live(cow_ignores_ptr, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
            @test du ≈ reference rtol = 1.0e-12
            COW_MALLINFO2[] != C_NULL && @test live_ignore < matrix_bytes ÷ 2
        end
    end

    # Same mutable object reached under two different sub-plans: walking `(m, n1)` must not
    # suppress walking `(m, n2)` on the second field.
    @testset "Same mutable object under two different read sub-plans" begin
        X2, _ = cow_setup()
        m = COWPair([1.0, 2.0, 3.0], X2, many)
        du = zero(u)
        y, dy = zeros(COW_N), zeros(COW_N)
        z, dz = zeros(COW_N), zeros(COW_N)
        cow_run_live(cow_two_plans, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const((m, m)))
        fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0)
        live = cow_run_live(cow_two_plans, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const((m, m)))
        @test du ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live < matrix_bytes ÷ 2

        # Now `z` aliases `m.b` (read only through `pair[2]`, not `pair[1]`): must detect alias
        # and copy `X2a` before `cow_finish!` overwrites it.
        X2a, _ = cow_setup()
        ma = COWPair([1.0, 2.0, 3.0], X2a, many)
        du2 = zero(u)
        ya, dya = zeros(COW_N), zeros(COW_N)
        za, dza = vec(X2a), zeros(COW_N * COW_D)
        live_alias = cow_run_live(cow_two_plans, Duplicated(u, du2), Duplicated(ya, dya), Duplicated(za, dza), Const((ma, ma)))
        @test du2 ≈ alias_reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_alias >= matrix_bytes
    end

    # Linked-list loop at compile time + cyclic object at run time: terminates cleanly and
    # catches aliasing.
    @testset "Cyclic linked-list traversal terminates and checks aliases" begin
        Xc, _ = cow_setup()
        h = COWLink(Xc, nothing)
        h.next = h
        du = zero(u)
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
        cow_run_live(cow_linked_list, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(h), Const(2))
        fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0)
        live = cow_run_live(cow_linked_list, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(h), Const(2))
        @test du ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live < matrix_bytes ÷ 2

        Xa, _ = cow_setup()
        ha = COWLink(Xa, nothing)
        ha.next = ha
        dua = zero(u)
        ya, dya = zeros(COW_N), zeros(COW_N)
        za, dza = vec(Xa), zeros(COW_N * COW_D)
        live_alias = cow_run_live(cow_linked_list, Duplicated(u, dua), Duplicated(ya, dya), Duplicated(za, dza), Const(ha), Const(1))
        @test dua ≈ alias_reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_alias >= matrix_bytes
    end

    # Custom rule callee and EnzymeRules.inactive callee: neither hides fields reachable from
    # a Const argument.
    @testset "Custom rule and inactive callee check hidden fields" begin
        H = 0.25 .* X .+ 0.05
        box_ok = COWRuleBox(X, H)
        du = zero(u)
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
        cow_run_live(cow_with_custom, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(box_ok))
        fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0)
        live_ok = cow_run_live(cow_with_custom, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(box_ok))
        expected_custom = reference .+ vec(sum(H; dims = 1))
        @test du ≈ expected_custom rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_ok < matrix_bytes ÷ 2

        # Alias `z` with `box.hidden` (read only in the custom rule's reverse pass): planner
        # gave up on the custom rule, so the check walks `box.hidden` and copies `X`.
        Xa, _ = cow_setup()
        Ha = 0.25 .* Xa .+ 0.05
        box_alias = COWRuleBox(Xa, Ha)
        dua = zero(u)
        ya, dya = zeros(COW_N), zeros(COW_N)
        za, dza = vec(Ha), zeros(COW_N * COW_D)
        live_alias = cow_run_live(cow_with_custom, Duplicated(u, dua), Duplicated(ya, dya), Duplicated(za, dza), Const(box_alias))
        COW_MALLINFO2[] != C_NULL && @test live_alias >= matrix_bytes

        # `EnzymeRules.inactive` callee reading `box.hidden`: planner follows its body (not
        # skipping it), so aliasing `z` with `box.hidden` is detected and copies `X`.
        Xi, _ = cow_setup()
        Hi = 0.25 .* Xi .+ 0.05
        box_inact = COWRuleBox(Xi, Hi)
        dui = zero(u)
        yi, dyi = zeros(COW_N), zeros(COW_N)
        zi, dzi = zeros(COW_N), zeros(COW_N)
        cow_run_live(cow_with_inactive, Duplicated(u, dui), Duplicated(yi, dyi), Duplicated(zi, dzi), Const(box_inact))
        fill!(dui, 0.0); fill!(dyi, 0.0); fill!(dzi, 0.0)
        live_inact_ok = cow_run_live(cow_with_inactive, Duplicated(u, dui), Duplicated(yi, dyi), Duplicated(zi, dzi), Const(box_inact))
        @test dui ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_inact_ok < matrix_bytes ÷ 2

        Xib, _ = cow_setup()
        Hib = 0.25 .* Xib .+ 0.05
        box_inact_alias = COWRuleBox(Xib, Hib)
        duib = zero(u)
        yib, dyib = zeros(COW_N), zeros(COW_N)
        zib, dzib = vec(Hib), zeros(COW_N * COW_D)
        live_inact_alias = cow_run_live(cow_with_inactive, Duplicated(u, duib), Duplicated(yib, dyib), Duplicated(zib, dzib), Const(box_inact_alias))
        @test duib ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live_inact_alias >= matrix_bytes
    end

    # Copying a pointer-free Const vector (`jl_array_copy` / `GenericMemory` copy) stays planned
    # and skips a large unread sibling field.
    @testset "Pointer-free runtime array copy stays planned" begin
        du = zero(u)
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
        s = COWWithCopy(X, collect(1.0:8.0), many)
        cow_run_live(cow_reads_copy, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
        fill!(du, 0.0); fill!(dy, 0.0); fill!(dz, 0.0)
        live = cow_run_live(cow_reads_copy, Duplicated(u, du), Duplicated(y, dy), Duplicated(z, dz), Const(s))
        @test du ≈ reference rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live < matrix_bytes ÷ 2
    end
end

# The shapes above whose matrix stays uncopied, called with a Const argument that
# shares the matrix's memory with the buffer the function writes later: `autodiff`
# runs the ordinary derivative, which copies the matrix, and the gradient is the
# one of the matrix as the product read it.
function cow_alias_gradient(f)
    X, u = cow_setup()
    du = zero(u)
    # The buffer the function writes after the product is the matrix's own memory.
    y = zeros(COW_N)
    dy = zero(y)
    z = vec(X)
    dz = zero(z)
    # For reshapes only the second field overlaps the output.
    consts = (f === cow_slots ? X : zeros(1, 1), vec(X))
    if f === cow_slots
        y, dy, z, dz = (Ref(y),), (Ref(dy),), (Ref(z),), (Ref(dz),)
    end
    GC.gc()
    pool = Enzyme.Compiler.tape_pool_limit!(0)
    before = COW_MALLINFO2[] == C_NULL ? 0 : cow_live_bytes()
    try
        autodiff(Reverse, Const(f), Active, Duplicated(u, du), Const(nothing), Duplicated(y, dy), Duplicated(z, dz), Const(consts))
        return du, COW_LIVE_IN_REVERSE[] - before
    finally
        Enzyme.Compiler.tape_pool_limit!(pool)
    end
end

@testset "The output shares the matrix's memory: $f" for f in (cow_slots, cow_reshaped, cow_reshaped_returned)
    X, u = cow_setup()
    # The first column of the matrix is overwritten after the product, which saw it whole.
    reference = 1.0e-3 .* (X' * exp.(1.0e-3 .* (X * u)))
    cow_alias_gradient(f)
    du, live = cow_alias_gradient(f)
    @test du ≈ reference rtol = 1.0e-12
    if COW_MALLINFO2[] != C_NULL
        @test live >= COW_N * COW_D * sizeof(Float64)
    end
    # The same function on memory that is not shared stays uncopied (testset above).
end

# Creating the header before a write is not enough. Reading the element
# through that header afterwards would lose the derivative of the store.
function cow_reshaped_late_read(u, X, y, z, consts)
    A = cow_as_matrix(consts)
    z[1] = u[1]
    return A[1, 1] * u[1]
end

function cow_reshaped_overwrite(u, X, y, z, consts)
    mul!(y, cow_as_matrix(consts), u)
    consts[2][1] = 5.0
    return cow_probe(sum(abs2, y))
end

@testset "Reverse saves the data behind a constant reshape when needed" begin
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError cow_alias_gradient(cow_reshaped_late_read)
    X, u = cow_setup()
    cow_gradient(cow_reshaped_overwrite)
    du, live = cow_gradient(cow_reshaped_overwrite)
    @test du ≈ cow_sumsq_gradient(X, u) rtol = 1.0e-12
    COW_MALLINFO2[] != C_NULL && @test live >= sizeof(X)

    w = exp.(1.0e-3 .* (X * u))
    expected = 1.0e-3 .* (X' * w)
    @testset "runtime activity and split mode: $f" for f in (cow_reshaped, cow_reshaped_returned)
        cow_gradient(f, set_runtime_activity(Reverse))
        du, live = cow_gradient(f, set_runtime_activity(Reverse))
        @test du ≈ expected rtol = 1.0e-12
        COW_MALLINFO2[] != C_NULL && @test live >= sizeof(X)

        # Split mode permits the caller to change the matrix between passes.
        data, grad = copy(X), zero(u)
        y, z = zeros(COW_N), zeros(COW_N)
        args = (Duplicated(u, grad), Const(nothing), Duplicated(y, zero(y)), Duplicated(z, zero(z)), Const((data, vec(data))))
        forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, typeof.(args)...)
        tape, primal, _ = forward(Const(f), args...)
        @test primal ≈ sum(w)
        fill!(data, 0.0)
        reverse(Const(f), args..., 1.0, tape)
        @test grad ≈ expected rtol = 1.0e-12
    end
end

# A later call of a function with a custom rule. Whether the call writes differentiable data
# alone depends on what the callee stores; Enzyme takes the callee's types from the rule and
# never analyzes its code. Julia 1.10's `x^y` reinterprets its operands, which libEnzyme's type
# analysis rejects: with libEnzyme `6b2d53f1`, which analyzed every such callee, this gradient
# stopped with an `IllegalTypeAnalysisException` in `^`.
function cow_pow_sum(lambda, x)
    s = zero(lambda)
    @inbounds for i in eachindex(x)
        s += lambda^x[i]
    end
    return s
end

@testset "A later call of a function with a custom rule" begin
    x = collect(range(1.0, 31.5; length = 20))
    lambda = 0.86
    exact = Float64(sum(big(xi) * big(lambda)^(big(xi) - 1) for xi in x))
    @test Enzyme.Compiler.const_args_disjoint_candidate(
        Const{typeof(cow_pow_sum)}, Tuple{Active{Float64}, Const{Vector{Float64}}}, Val(false), Enzyme.DefaultABI,
    )
    g = autodiff(Reverse, cow_pow_sum, Active, Active(lambda), Const(x))[1][1]
    @test isapprox(g, exact; rtol = 8 * eps())
end
