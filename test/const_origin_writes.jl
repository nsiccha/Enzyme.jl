using Enzyme, LinearAlgebra, Libdl, Test
using Enzyme: EnzymeRules

# `mul!` reaches BLAS through `gemv!`, which Julia does not inline. The reverse
# pass of that call reads the matrix again, so the call's augmented pass copies
# the matrix whenever a write after the call may overwrite it. Under static
# activity the memory of a `Const` argument holds no differentiable values: a
# later write that stores differentiable data through differentiable memory,
# such as `exp.(y)` stored into a `Duplicated` buffer, cannot reach it, and the
# matrix stays uncopied (repair `const_origin_writes`). A later write of a
# constant can reach it, legally, so the copy stays for those.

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

# Later writes of constants, which may reach the matrix: the copy stays.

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

# The gradient of f at u on fresh data, and the native bytes live in its reverse
# pass beyond those before it.
function cow_gradient(f, mode = Reverse)
    X, u = cow_setup()
    du = zero(u)
    consts = (X, vec(X))
    if f === cow_slots
        y = (Ref(zeros(COW_N)),)
        dy = (Ref(zeros(COW_N)),)
        z = (Ref(zeros(COW_N)),)
        dz = (Ref(zeros(COW_N)),)
    else
        y, dy, z, dz = zeros(COW_N), zeros(COW_N), zeros(COW_N), zeros(COW_N)
    end
    GC.gc()
    before = COW_MALLINFO2[] == C_NULL ? 0 : cow_live_bytes()
    autodiff(mode, f, Active, Duplicated(u, du), Const(X), Duplicated(y, dy), Duplicated(z, dz), Const(consts))
    return du, COW_LIVE_IN_REVERSE[] - before
end

const COW_REPAIR = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:const_origin_writes)

# The gradient of sum(abs2, X * u) with respect to u.
cow_sumsq_gradient(X, u) = 2 .* (X' * (X * u))

@testset "Later writes of differentiable data keep Const inputs uncopied" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    COW_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    X, u = cow_setup()
    reference, _ = cow_gradient(cow_fresh)
    @test any(!iszero, reference)

    @testset "gradient: $f" for f in (cow_direct, cow_slots)
        du, _ = cow_gradient(f)
        @test du ≈ reference rtol = 1.0e-12
    end
    w = X * u
    @testset "gradient: $f" for f in (cow_activestore, cow_constantstore, cow_constantcall)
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
        # Enzyme.jl switches the option off by default (a Const argument may hold a
        # reference to memory the function writes, last testset), and the repair then
        # reads absent from the registry.
        if COW_REPAIR
            @testset "matrix not copied: $f" for f in (cow_direct, cow_slots, cow_activestore)
                cow_gradient(f)
                _, live = cow_gradient(f)
                @test live < matrix_bytes ÷ 2
            end
        else
            @testset "matrix copied while the option is off: $f" for f in (cow_direct, cow_slots, cow_activestore)
                cow_gradient(f)
                _, live = cow_gradient(f)
                @test live >= matrix_bytes
            end
        end
        # Writes of constants keep the copy, and cow_overwrite needs it; these
        # are also the control that the measurement sees a copy.
        @testset "matrix copied: $f" for f in (cow_constantstore, cow_constantcall, cow_overwrite)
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
# so the reverse pass must keep what it read. With `EnzymeConstOriginWrites` on,
# libEnzyme 1d733454 reread them after the write.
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
