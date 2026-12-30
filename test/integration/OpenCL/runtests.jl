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

# Calls the function `F`.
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
    # The function itself, which the kernel also has as an OpenCL built-in
    if f in unary
        both_slopes!(CPU())(rev, fwd, x, f; ndrange = length(x))
        KernelAbstractions.synchronize(CPU())
        @test rev ≈ expected
        @test fwd ≈ expected
    end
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

# The reverse pass of these functions needs values that the function has written over, or that it could
# have written over as far as Enzyme can tell. It saves them on the stack of the work-item.
@kernel function stored_slopes!(began, out, f, w, dw, x, dx)
    i = @index(Global, Linear)
    @inbounds began[i] = 1
    v, dv = @inbounds view(w, :, i), view(dw, :, i)
    u, du = @inbounds view(x, :, i), view(dx, :, i)
    @inbounds out[i] = autodiff_deferred(ReverseWithPrimal, Const(f), Active, Duplicated(v, dv, false), Duplicated(u, du, false))[2]
    @inbounds began[i] = 2
end
function stored_gradient(f, x, n)
    began, out, dx = zeros(Int, size(x, 2)), zeros(eltype(x), size(x, 2)), zero(x)
    w = zeros(eltype(x), n, size(x, 2))
    stored_slopes!(CPU())(began, out, f, w, zero(w), x, dx; ndrange = size(x, 2))
    KernelAbstractions.synchronize(CPU())
    return began, out, dx
end

function stored_product(w, u)
    s, n = zero(eltype(u)), length(u)
    @inbounds for j in 1:n, i in 1:n
        w[i + n * (j - 1)] = u[i] * u[j]
    end
    @inbounds for j in 1:(n * n)
        s += abs2(w[j])
    end
    return s
end
# The second product reads the first one from the array that it writes to.
function chained_products(w, u)
    s, n = zero(eltype(u)), length(u)
    @inbounds for j in 1:n, i in 1:n
        w[i + n * (j - 1)] = u[i] * u[j]
    end
    @inbounds for i in 1:n
        t = zero(s)
        for k in 1:n
            t += w[i + n * (k - 1)] * u[k]
        end
        w[n * n + i] = t
    end
    @inbounds for i in 1:n
        s += abs2(w[n * n + i])
    end
    return s
end
function written_over(w, u)
    @inbounds for i in 1:4
        w[i] = u[1 + (i & 1)]
    end
    @inbounds for k in 1:length(u), i in 1:4
        w[i] = w[i] * w[i] + u[k]
    end
    s = zero(eltype(u))
    @inbounds for j in 1:4
        s += w[j]
    end
    return s
end
# Nothing says before the loop how often it runs, so the memory for its values grows with it.
function until_large(w, u)
    s = @inbounds u[1] * u[2]
    while abs(s) < 40
        s = s * s + @inbounds(u[1]) + 1
    end
    return @inbounds s * u[2]
end

@testset "saved values, $f, $T" for f in (stored_product, chained_products, written_over, until_large), T in (Float64, Float32)
    x = T[0.3 0.4; 0.5 0.6]
    began, out, dx = stored_gradient(f, x, 8)
    @test began == [2, 2]
    @test out ≈ [f(zeros(T, 8), x[:, i]) for i in 1:2]
    expected = map(1:2) do i
        du = zeros(T, 2)
        autodiff(Reverse, Const(f), Active, Duplicated(zeros(T, 8), zeros(T, 8)), Duplicated(x[:, i], du))
        du
    end
    @test dx ≈ reduce(hcat, expected)
end

# Every work-item has its own memory for saved values, also when there are many in one group.
@testset "saved values of many work-items, groups of $size" for size in (nothing, 1, 64)
    x = [0.3 0.4; 0.5 0.6][:, mod1.(1:10_000, 2)] .+ (1:10_000)' ./ 1.0e5
    out, dx, w = zeros(10_000), zero(x), zeros(4, 10_000)
    stored_slopes!(CPU())(zeros(Int, 10_000), out, stored_product, w, zero(w), x, dx; ndrange = 10_000, workgroupsize = size)
    KernelAbstractions.synchronize(CPU())
    # The product sums the squares of all u[i] * u[j], which is sum(abs2, u)^2.
    @test out ≈ vec(sum(abs2, x; dims = 1)) .^ 2
    @test dx ≈ 4 .* sum(abs2, x; dims = 1) .* x
end

# A `Const` array in a record beside an active one. The record reaches `weighted` by reference.
struct Weighted{W, E, S}
    weights::W
    entries::E
    scale::S
end
@noinline function weighted(r::Weighted)
    s = zero(eltype(r.entries))
    @inbounds for i in 1:length(r.entries)
        s += r.weights[i] * abs2(r.entries[i])
    end
    return s * r.scale
end
# The scales differ in type, so each call has a compiled `weighted` of its own.
weighted_twice(c, u) = weighted(Weighted(c, u, 1.5)) + weighted(Weighted(u, c, 0.5f0))
# Both calls use the same compiled `weighted`, with the constant array in another field.
weighted_both(c, u) = weighted(Weighted(c, u, 1.5)) + weighted(Weighted(u, c, 0.5))

# The second record goes into a tuple, so it is copied.
@noinline paired(r, rs...) = weighted(r) * weighted(rs[1])
weighted_paired(c, u) = (r = Weighted(c, u, 1.5); paired(r, r))

@kernel function weighted_slopes!(out, f, c, x, dx)
    i = @index(Global, Linear)
    v, u, du = @inbounds view(c, :, i), view(x, :, i), view(dx, :, i)
    @inbounds out[i] = autodiff_deferred(ReverseWithPrimal, Const(f), Active, Const(v), Duplicated(u, du, false))[2]
end

@testset "a constant array in a record beside an active one, $f" for f in (weighted_twice, weighted_both, weighted_paired)
    c, x = [1.0 2.0; 3.0 4.0], [0.3 0.4; 0.5 0.6]
    out, dx = zeros(2), zero(x)
    weighted_slopes!(CPU())(out, f, c, x, dx; ndrange = 2)
    KernelAbstractions.synchronize(CPU())
    @test out ≈ [f(c[:, i], x[:, i]) for i in 1:2]
    @test dx ≈ reduce(hcat, [Enzyme.gradient(Reverse, f, Const(c[:, i]), x[:, i])[2] for i in 1:2])
    @test c == [1.0 2.0; 3.0 4.0]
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
    # More values than the stack of a work-item has room for.
    n = isqrt(Enzyme.Compiler.opencl_tape_bytes ÷ sizeof(Float64)) + 1
    msg = try
        stored_gradient(stored_product, fill(0.5, n, 2), n * n)
        "no error"
    catch err
        sprint(showerror, err)
    end
    @test occursin("the values that the reverse pass saves do not fit", msg)
    # An error of the function itself stays what it is.
    msg = message(out_of_bounds)
    @test occursin("BoundsError", msg)
    @test !occursin("Enzyme", msg)
end

include("custom_rules.jl")
