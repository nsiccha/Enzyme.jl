# Derivatives inside kernels that are compiled to SPIR-V for OpenCL. The `CPU` backend of
# KernelAbstractions 0.10 does that, and runs them with PoCL, so no graphics card is needed.
using Test
using Enzyme
using KernelAbstractions

@kernel function both_slopes!(rev, fwd, @Const(x), f)
    i = @index(Global, Linear)
    @inbounds rev[i] = autodiff_deferred(Reverse, Const(f), Active, Active(x[i]))[1][1]
    @inbounds fwd[i] = autodiff_deferred(Forward, Const(f), Duplicated, Duplicated(x[i], one(x[i])))[1]
end

# Calls the function `F`. A kernel uses the OpenCL built-in for a function that the differentiated
# function calls. For the differentiated function itself, Enzyme takes the method of the host.
struct Calls{F} end
(::Calls{F})(x) where {F} = F.instance(x)

shifted_acosh(x) = acosh(x + 1)
atan2_first(x) = atan(x, oftype(x, 1.5))
atan2_second(x) = atan(oftype(x, 1.5), x)
hypot_first(x) = hypot(x, oftype(x, 1.5))
power_base(x) = x^oftype(x, 2.5)
power_exponent(x) = oftype(x, 2.5)^x
power_int(x) = x^Int32(3)
both_sincos(x) = ((s, c) = sincos(x); s * s * c)
fused(x) = fma(x, x, 3x)
muladded(x) = muladd(x, x, 3x)
scaled(x) = ldexp(x, Int32(3))
negative(x) = copysign(x, -one(x))
rounded(x) = x * floor(4x) + x * ceil(4x) + x * trunc(4x) + abs(x)

const unary = (
    sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, shifted_acosh, atanh, sinpi, cospi,
    exp, exp2, exp10, expm1, log, log2, log10, log1p, sqrt, cbrt,
)
const others = (
    atan2_first, atan2_second, hypot_first, power_base, power_exponent, power_int, both_sincos,
    fused, muladded, scaled, negative, rounded,
)

@testset "$f, $T" for f in (unary..., others...), T in (Float64, Float32)
    x = T[0.3, 0.7]
    rev, fwd = zero(x), zero(x)
    calls = Calls{typeof(f)}()
    both_slopes!(CPU())(rev, fwd, x, calls; ndrange = length(x))
    KernelAbstractions.synchronize(CPU())
    expected = [autodiff(Reverse, calls, Active, Active(xi))[1][1] for xi in x]
    @test rev ≈ expected
    @test fwd ≈ expected
end

@kernel function slopes!(out, f, x, dx)
    i = @index(Global, Linear)
    u = @inbounds view(x, :, i)
    du = @inbounds view(dx, :, i)
    # `false`: the size check of `Duplicated` prints, which does not compile here.
    @inbounds out[i] = autodiff_deferred(ReverseWithPrimal, Const(f), Active, Duplicated(u, du, false))[2]
end
function kernel_gradient(f, x)
    out = zeros(eltype(x), size(x, 2))
    dx = zero(x)
    slopes!(CPU())(out, f, x, dx; ndrange = size(x, 2))
    KernelAbstractions.synchronize(CPU())
    return out, dx
end

sine(u) = @inbounds sin(u[1]) + 3u[2]
function matrix_product(u)
    s = zero(eltype(u))
    @inbounds for j in 1:2
        t = zero(s)
        for i in 1:2
            t += muladd(u[i], u[j], zero(s))
        end
        s += t * t
    end
    return s
end
checked(u) = exp(u[1]) + 3u[2]
# The reverse pass needs `exp(u[i])` of each iteration. It computes it again, since a kernel cannot
# allocate memory to save it in.
function exp_in_loop(u)
    s = zero(eltype(u))
    @inbounds for i in 1:length(u)
        s -= abs2(u[i] * exp(u[i]) - 1)
    end
    return s
end

@testset "gradients of $f" for f in (sine, matrix_product, checked, exp_in_loop)
    x = [0.3 0.4; 0.5 0.6]
    out, dx = kernel_gradient(f, x)
    @test out ≈ [f(x[:, i]) for i in 1:2]
    @test dx ≈ reduce(hcat, [Enzyme.gradient(Reverse, f, x[:, i])[1] for i in 1:2])
end

# `tanpi` has no derivative in Enzyme. A user sees Enzyme's own message.
no_derivative(u) = @inbounds tanpi(u[1]) + 3u[2]
out_of_bounds(u) = u[3] * u[1]

function message(f)
    return try
        kernel_gradient(f, [0.3 0.4; 0.5 0.6])
        "no error"
    catch err
        sprint(showerror, err)
    end
end

@testset "errors reach the user" begin
    msg = message(no_derivative)
    @test occursin("EnzymeNoDerivativeError", msg)
    # Which pass Enzyme names depends on whether it splits the reverse pass, so on the optimization level.
    @test occursin(r"No (reverse|augmented forward) pass found for _Z5tanpid", msg)
    # An error of the function itself stays what it is.
    msg = message(out_of_bounds)
    @test occursin("BoundsError", msg)
    @test !occursin("Enzyme", msg)
end
