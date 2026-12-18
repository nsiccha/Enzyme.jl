using Enzyme, Test

# A `@simd ivdep` loop that uses a value from outside it, as the bias in
# `y[i, j] = f(x[i, j] + b[j])`. Its reverse loop sums into the adjoint of `b[j]` (repair
# `simd_loop_adjoint_sums`). LLVM vectorizes that only if the sum may be reordered, which
# `@simd` permits, and if `b[j]` is read once before the loop, so that its adjoint stays in a
# register, which `ivdep` permits. Before the repair the loop was scalar, and the zero tests of
# the repair `select_strong_zero`, one per product of a guarded expression, made it several
# times as slow as without them.
#
# LuxLib calls such a loop in place, with `x` and `y` two arrays over one buffer. LLVM then
# vectorizes the reverse loop only behind a check that the adjoints of `x` and `y` do not
# overlap, which fails, unless the reverse loop is declared parallel as its source is.

# A guarded rational function: LLVM turns the `ifelse` into selects, and each product of the
# reverse then tests for a zero adjoint beside a nonfinite factor.
@inline function sla_squash(x::Float64)
    x2 = x * x
    p = x * (1.0 - x2 * (0.3 - 0.1 * x2))
    q = x / (1.0 + x2)
    return ifelse(x2 > 900.0, sign(x), ifelse(x2 < 0.25, p, q))
end
function sla_dsquash(x::Float64)
    x2 = x * x
    x2 > 900.0 && return 0.0
    return x2 < 0.25 ? 1.0 - 0.9 * x2 + 0.5 * x2 * x2 : (1.0 - x2) / (1.0 + x2)^2
end

@noinline function sla_ivdep!(y, x, b)
    for j in axes(x, 2)
        @simd ivdep for i in axes(x, 1)
            @inbounds y[i, j] = sla_squash(x[i, j] + b[j])
        end
    end
    return nothing
end
@noinline function sla_simd!(y, x, b)
    for j in axes(x, 2)
        @simd for i in axes(x, 1)
            @inbounds y[i, j] = sla_squash(x[i, j] + b[j])
        end
    end
    return nothing
end
@noinline function sla_plain!(y, x, b)
    for j in axes(x, 2)
        for i in axes(x, 1)
            @inbounds y[i, j] = sla_squash(x[i, j] + b[j])
        end
    end
    return nothing
end

# One iteration may read what it wrote itself: `y` can be `b` if the loop runs once.
@noinline function sla_write_first!(y, x, b)
    @simd ivdep for i in eachindex(x)
        @inbounds y[i] = 2 * x[i]
        @inbounds y[i] += b[1]
    end
    return nothing
end

# In place, as LuxLib's `bias_activation!(y, opmode, σ, y, bias)`: two arrays over one buffer.
@noinline function sla_inplace!(y, b)
    m = length(y) ÷ length(b)
    sla_ivdep!(reshape(y, m, length(b)), reshape(y, m, length(b)), b)
    return nothing
end

# Two iterations read `x[i + 1]`, so their reverses both add into its adjoint.
@noinline function sla_stencil!(y, x)
    @simd ivdep for i in eachindex(y)
        @inbounds y[i] = sla_squash(x[i] + x[i + 1])
    end
    return nothing
end

# The optimized module of the derivative, as `_thunk` prints it under `DumpPostOpt`: the code
# that runs.
function sla_running_ir(f!, args...)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Enzyme.Compiler.DumpPostOpt[] = true
            try
                autodiff(
                    set_atomic_add(Reverse, false), Const(f!), Const,
                    (Duplicated(a, zero(a)) for a in args)...,
                )
            finally
                Enzyme.Compiler.DumpPostOpt[] = false
            end
        end
        close(io)
        return read(path, String)
    finally
        rm(path; force = true)
    end
end

@testset "Adjoint of a value that a @simd loop takes from outside" begin
    for m in (0, 1, 2, 7, 8, 9, 49), n in (1, 3), f! in (sla_ivdep!, sla_simd!, sla_plain!)
        x = [3 * sin(1.7 * i + 0.3 * j) for i in 1:m, j in 1:n]
        b = [0.2 * cos(j) for j in 1:n]
        seed = [1.0 + 0.1 * i - 0.2 * j for i in 1:m, j in 1:n]
        want = seed .* sla_dsquash.(x .+ b')
        y = zeros(m, n)
        # Nonzero incoming shadows must be added to.
        dy, dx, db = copy(seed), fill(0.25, m, n), fill(0.5, n)
        autodiff(Reverse, Const(f!), Const, Duplicated(y, dy), Duplicated(x, dx), Duplicated(b, db))
        @test y == sla_squash.(x .+ b')
        @test dx ≈ want .+ 0.25 rtol = 1.0e-13 atol = 1.0e-13
        @test db ≈ vec(sum(want; dims = 1)) .+ 0.5 rtol = 1.0e-13 atol = 1.0e-13
        @test all(iszero, dy)
    end
end

@testset "A discarded arm beside a nonfinite value still gives a zero gradient" begin
    x = reshape([1.0e200, -1.0e200, 31.0, 0.0, 0.3, 2.0, -0.4, 1.0e160, -2.0], :, 1)
    for f! in (sla_ivdep!, sla_plain!)
        dx, db = zero(x), zeros(1)
        autodiff(Reverse, Const(f!), Const, Duplicated(zero(x), ones(size(x))), Duplicated(x, dx), Duplicated([0.0], db))
        @test dx ≈ sla_dsquash.(x) rtol = 1.0e-13
        @test db[1] ≈ sum(sla_dsquash, x) rtol = 1.0e-13
    end
end

@testset "In place" begin
    for m in (0, 1, 2, 7, 8, 9, 49), n in (1, 3)
        x = [3 * sin(1.7 * i + 0.3 * j) for i in 1:m, j in 1:n]
        b = [0.2 * cos(j) for j in 1:n]
        seed = [1.0 + 0.1 * i - 0.2 * j for i in 1:m, j in 1:n]
        want = seed .* sla_dsquash.(x .+ b')
        y, dy, db = vec(copy(x)), vec(copy(seed)), fill(0.5, n)
        autodiff(Reverse, Const(sla_inplace!), Const, Duplicated(y, dy), Duplicated(b, db))
        @test y == vec(sla_squash.(x .+ b'))
        @test dy ≈ vec(want) rtol = 1.0e-13 atol = 1.0e-13
        @test db ≈ vec(sum(want; dims = 1)) .+ 0.5 rtol = 1.0e-13 atol = 1.0e-13
    end
end

@testset "Iterations that read one element" begin
    for m in (1, 2, 7, 8, 9, 49)
        x = [3 * sin(1.7 * i) for i in 1:(m + 1)]
        seed = [1.0 + 0.1 * i for i in 1:m]
        d = seed .* sla_dsquash.(x[1:m] .+ x[2:(m + 1)])
        dx = fill(0.25, m + 1)
        autodiff(Reverse, Const(sla_stencil!), Const, Duplicated(zeros(m), copy(seed)), Duplicated(x, dx))
        @test dx ≈ [d; 0.0] .+ [0.0; d] .+ 0.25 rtol = 1.0e-13 atol = 1.0e-13
    end
end

@testset "A read that follows a write of the same iteration stays there" begin
    y, dy = [5.0], [1.0]
    x, dx = [3.0], [0.0]
    autodiff(Reverse, Const(sla_write_first!), Const, Duplicated(y, dy), Duplicated(x, dx), Duplicated(y, dy))
    @test y == [12.0]
    @test dx == [4.0]
end

@testset "The adjoint sum vectorizes" begin
    x = [3 * sin(1.7 * i + 0.3 * j) for i in 1:49, j in 1:3]
    b = [0.1, 0.2, 0.3]
    # nsz comes from the derivative policy, so this is the adjoint sum.
    vector_adjoint = r"(?:call reassoc nsz contract double @llvm.vector.reduce.fadd|f(?:add|sub) reassoc nsz contract <\d+ x double>)"
    # Under forced bounds checks no such loop vectorizes.
    if Base.JLOptions().check_bounds != 1
        # From Julia 1.11 on an array keeps its elements in a `Memory`, and the reverse loop
        # reads the data pointer of the shadow of `x` from the shadow array in every iteration.
        # LLVM vectorizes no loop whose addresses depend on a load inside it, and libEnzyme
        # does not declare it parallel, because the call that yields the pointer
        # (`julia.gc_loaded`) counts as a read of memory. That reverse loop stays scalar.
        scalar = VERSION >= v"1.11"
        @test occursin(vector_adjoint, sla_running_ir(sla_ivdep!, zero(x), x, b)) broken = scalar
        # Julia marks the accesses of an `ivdep` loop with `llvm.mem.parallel_loop_access`;
        # `llvm.loop.parallel_accesses` declares the reverse loop parallel.
        inplace = sla_running_ir(sla_inplace!, vec(copy(x)), b)
        @test occursin(vector_adjoint, inplace) broken = scalar
        @test occursin("llvm.loop.parallel_accesses", inplace) broken = scalar
    end
    # A loop without `@simd` keeps its order.
    @test !occursin("reassoc", sla_running_ir(sla_plain!, zero(x), x, b))
    # Nor is the reverse parallel when two iterations read one element.
    @test !occursin("llvm.loop.parallel_accesses", sla_running_ir(sla_stencil!, zeros(48), vec(x)[1:49]))
end
