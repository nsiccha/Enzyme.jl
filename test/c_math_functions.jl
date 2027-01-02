using Enzyme, Test

# Julia 1.10 compiles a `ccall` without a library to a call of an address. The C library on Linux
# has several names for one math function, such as `log` and `logf64`, or none for the address
# of `sin`, so Enzyme did not find its derivative.

const ONE_ARGUMENT = (
    :acos, :acosh, :asin, :asinh, :atan, :atanh, :cbrt, :ceil, :cos, :cosh, :erf, :erfc, :exp, :exp10, :exp2, :expm1, :fabs, :floor,
    :j0, :j1, :log, :log10, :log1p, :log2, :nearbyint, :rint, :round, :sin, :sinh, :sqrt, :tan, :tanh, :trunc, :y0, :y1,
)
const TWO_ARGUMENTS = (:atan2, :copysign, :fdim, :fmax, :fmin, :fmod, :hypot, :pow, :remainder)

has_symbol(name) = Enzyme.Compiler.LLVM.find_symbol(String(name)) != C_NULL

module CMath end
for name in ONE_ARGUMENT
    @eval CMath $name(x::Float64) = ccall($(QuoteNode(name)), Float64, (Float64,), x)
    # Julia takes `ccall(:sinf, ...)` for a call of `isinf`.
    name === :sin && continue
    @eval CMath $name(x::Float32) = ccall($(QuoteNode(Symbol(name, "f"))), Float32, (Float32,), x)
end
for name in TWO_ARGUMENTS
    @eval CMath $name(x::Float64, y::Float64) = ccall($(QuoteNode(name)), Float64, (Float64, Float64), x, y)
    @eval CMath $name(x::Float32, y::Float32) = ccall($(QuoteNode(Symbol(name, "f"))), Float32, (Float32, Float32), x, y)
end

difference(f, x) = (f(x + 1.0e-6) - f(x - 1.0e-6)) / 2.0e-6

@testset "C math functions called without a library, $T" for (T, atol) in ((Float64, 1.0e-7), (Float32, 1.0e-5))
    @testset "$name" for name in ONE_ARGUMENT
        f = getfield(CMath, name)
        x = name === :acosh ? 1.3 : 0.6
        (hasmethod(f, Tuple{T}) && has_symbol(T === Float32 ? Symbol(name, "f") : name)) || continue
        slope = difference(f, x)
        @test only(only(autodiff(Reverse, f, Active, Active(T(x))))) ≈ slope atol = atol
        @test only(autodiff(Forward, f, Duplicated(T(x), one(T)))) ≈ slope atol = atol
    end
    @testset "$name" for name in TWO_ARGUMENTS
        f = getfield(CMath, name)
        x, y = 1.7, 0.6
        slopes = [difference(Base.Fix2(f, y), x), difference(Base.Fix1(f, x), y)]
        @test collect(only(autodiff(Reverse, f, Active, Active(T(x)), Active(T(y))))) ≈ slopes atol = atol
        @test only(autodiff(Forward, f, Duplicated(T(x), one(T)), Const(T(y)))) ≈ slopes[1] atol = atol
        @test only(autodiff(Forward, f, Const(T(x)), Duplicated(T(y), one(T)))) ≈ slopes[2] atol = atol
    end
end
