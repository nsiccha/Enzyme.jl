using Enzyme, Test

# Forward wrote the code that raises the error to memory that it had freed, which crashed Julia 1.10.

# `rem` without its rule: it counts the leading zeros of the bits of a number.
remainder_from_bits(x, y) = Base.rem_internal(abs(x), abs(y))
swapped_halves(x) = reinterpret(Float64, ccall("llvm.fshl.i64", llvmcall, Int64, (Int64, Int64, Int64), reinterpret(Int64, x), reinterpret(Int64, x), 32))
canonical(x) = ccall("llvm.canonicalize.f64", llvmcall, Float64, (Float64,), x)

const MISSING_DERIVATIVE = Enzyme.Compiler.EnzymeNoDerivativeError

@testset "Forward names a function that has no derivative" begin
    @testset "$f" for f in (swapped_halves, canonical)
        @test_throws MISSING_DERIVATIVE autodiff(Forward, f, Duplicated(3.0, 1.0))
        @test_throws MISSING_DERIVATIVE autodiff(ForwardWithPrimal, f, Duplicated(3.0, 1.0))
        @test_throws MISSING_DERIVATIVE autodiff(Forward, f, BatchDuplicated(3.0, (1.0, 2.0)))
    end
    for T in (Float32, Float64)
        @test_throws MISSING_DERIVATIVE autodiff(Forward, remainder_from_bits, Duplicated(T(7), T(1)), Duplicated(T(2), T(1)))
    end
end
