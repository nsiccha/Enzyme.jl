using Enzyme, Test

# A `@simd ivdep` loop that uses a value from outside it, as the bias in
# `y[i, j] = f(x[i, j] + b[j])`. Its reverse loop sums into the adjoint of `b[j]` (repair
# `simd_loop_adjoint_sums`). LLVM vectorizes that only if the sum may be reordered, which
# `@simd` permits, and if `b[j]` is read once before the loop, so that its adjoint stays in a
# register, which `ivdep` permits. Before the repair the loop was scalar, and the zero tests of
# the repair `select_strong_zero`, one per product of a guarded expression, made it several
# times as slow as without them.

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

# The optimized module of the derivative, as `_thunk` prints it under `DumpPostOpt`: the code
# that runs.
function sla_running_ir(f!, y, x, b)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Enzyme.Compiler.DumpPostOpt[] = true
            try
                autodiff(
                    set_atomic_add(Reverse, false), Const(f!), Const,
                    Duplicated(y, zero(y)), Duplicated(x, zero(x)), Duplicated(b, zero(b)),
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
        @test occursin(vector_adjoint, sla_running_ir(sla_ivdep!, zero(x), x, b))
    end
    # A loop without `@simd` keeps its order.
    @test !occursin("reassoc", sla_running_ir(sla_plain!, zero(x), x, b))
end
