using Enzyme, Test

# A `@simd` sum over rows whose terms call a known math function (`exp`, kept as a call
# through differentiation and inlined again afterwards), differentiated with respect to
# scalars that every row uses, as in a logistic regression's intercept and slope. The
# adjoint sums of those scalars inherit the sum's permission to reassociate, as they do
# when the terms are plain arithmetic, so the reverse loop vectorizes (repair
# `simd_known_math_adjoints`). Before it, libEnzyme took a call that may throw (Julia's
# math functions are not `nounwind`) and any call other than an LLVM intrinsic as a reason
# to keep strict order, and the slope's sum under a strong-zero select could not
# vectorize at all.

@inline skm_term(z::Float64) = max(z, 0.0) + @inline exp(-abs(z))
function skm_loglik(a::Float64, b::Float64, x::Vector{Float64}, y::Vector{Bool})
    s = 0.0
    @inbounds @simd for i in eachindex(x, y)
        z = a + b * x[i]
        s -= skm_term(ifelse(y[i], -z, z))
    end
    return s
end
# The same loop with a strict sum: its adjoint sums keep strict order.
function skm_loglik_strict(a::Float64, b::Float64, x::Vector{Float64}, y::Vector{Bool})
    s = 0.0
    @inbounds for i in eachindex(x, y)
        z = a + b * x[i]
        s -= skm_term(ifelse(y[i], -z, z))
    end
    return s
end

# Plain arithmetic, so the permission held before the repair too. The sign that `ifelse`
# picks makes the slope's contribution a strong zero, and the slope's sum then took the
# form of a select, which LLVM does not vectorize as a reduction.
@inline skm_poly_term(z::Float64) = max(z, 0.0) + 0.5 * z * z
function skm_poly_loglik(a::Float64, b::Float64, x::Vector{Float64}, y::Vector{Bool})
    s = 0.0
    @inbounds @simd for i in eachindex(x, y)
        z = a + b * x[i]
        s -= skm_poly_term(ifelse(y[i], -z, z))
    end
    return s
end

skm_dterm(w) = (w > 0) - sign(w) * exp(-abs(w))
skm_poly_dterm(w) = (w > 0) + w
function skm_reference(a, b, x, y; dterm = skm_dterm)
    da = 0.0
    db = 0.0
    for i in eachindex(x, y)
        z = a + b * x[i]
        dz = -(y[i] ? -1.0 : 1.0) * dterm(y[i] ? -z : z)
        da += dz
        db += dz * x[i]
    end
    return da, db
end

# The optimized module of the derivative, as `_thunk` prints it under `DumpPostOpt`: the
# code that runs.
function skm_running_ir(f, a, b, x, y)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Enzyme.Compiler.DumpPostOpt[] = true
            try
                autodiff(set_atomic_add(ReverseWithPrimal, false), Const(f), Active, Active(a), Active(b), Const(x), Const(y))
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

const skm_adjoint_sum = r"fadd reassoc nsz contract double [^\n]*'de"
const skm_adjoint_select = r"select [^\n]*'de"

@testset "Scalars every row uses through a known math call" begin
    for n in (0, 1, 3, 8, 17, 1000)
        x = [2 * sin(1.7 * i) for i in 1:n]
        y = [isodd(3i + (i ÷ 4)) for i in 1:n]
        a, b = 0.3, -0.7
        da, db = skm_reference(a, b, x, y)
        for f in (skm_loglik, skm_loglik_strict)
            result = autodiff(ReverseWithPrimal, Const(f), Active, Active(a), Active(b), Const(x), Const(y))
            @test result[1][1] ≈ da rtol = 1.0e-12 atol = 1.0e-12
            @test result[1][2] ≈ db rtol = 1.0e-12 atol = 1.0e-12
            @test result[2] ≈ f(a, b, x, y) rtol = 1.0e-13
        end
    end

    x = [2 * sin(1.7 * i) for i in 1:100]
    y = [isodd(3i + (i ÷ 4)) for i in 1:100]
    ir = skm_running_ir(skm_loglik, 0.3, -0.7, x, y)
    strict = skm_running_ir(skm_loglik_strict, 0.3, -0.7, x, y)
    # nsz comes from the derivative policy, so these are the adjoint sums of a and b (named
    # `a::Float64'de` and `b::Float64'de`, or `'de` and `'de1` where Julia leaves arguments
    # unnamed), not the primal sum.
    @test count(skm_adjoint_sum, ir) >= 2
    # Not a select of the slope's sum, which LLVM does not vectorize as a reduction.
    @test !occursin(skm_adjoint_select, ir)
    @test !occursin(r"f(?:add|sub) reassoc nsz contract", strict)
    # Not under forced bounds checks, where no loop vectorizes.
    if Base.JLOptions().check_bounds != 1
        vector_adjoint = r"(?:call reassoc nsz contract double @llvm.vector.reduce.fadd|f(?:add|sub) reassoc nsz contract <\d+ x double>)"
        @test occursin(vector_adjoint, ir)
    end
end

@testset "A masked term keeps the slope's adjoint sum vectorizable" begin
    for n in (0, 1, 3, 8, 17, 1000)
        x = [2 * sin(1.7 * i) for i in 1:n]
        y = [isodd(3i + (i ÷ 4)) for i in 1:n]
        a, b = 0.3, -0.7
        da, db = skm_reference(a, b, x, y; dterm = skm_poly_dterm)
        result = autodiff(ReverseWithPrimal, Const(skm_poly_loglik), Active, Active(a), Active(b), Const(x), Const(y))
        @test result[1][1] ≈ da rtol = 1.0e-12 atol = 1.0e-12
        @test result[1][2] ≈ db rtol = 1.0e-12 atol = 1.0e-12
        @test result[2] ≈ skm_poly_loglik(a, b, x, y) rtol = 1.0e-13
    end

    x = [2 * sin(1.7 * i) for i in 1:100]
    y = [isodd(3i + (i ÷ 4)) for i in 1:100]
    ir = skm_running_ir(skm_poly_loglik, 0.3, -0.7, x, y)
    @test count(skm_adjoint_sum, ir) >= 2
    @test !occursin(skm_adjoint_select, ir)
    if Base.JLOptions().check_bounds != 1
        vector_adjoint = r"(?:call reassoc nsz contract double @llvm.vector.reduce.fadd|f(?:add|sub) reassoc nsz contract <\d+ x double>)"
        @test occursin(vector_adjoint, ir)
    end
end
