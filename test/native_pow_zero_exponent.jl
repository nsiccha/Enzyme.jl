using Enzyme, Test

# Julia's own `^` on floats goes through Enzyme.jl's rule (`pow_zero_exponent`).
# A direct `llvm.pow` call reaches libEnzyme's native rule instead, as C and C++
# `pow` calls do. x^0 == 1 for every x, so the partial in the base is zero for
# a zero exponent; y * x^(y - 1) would give 0 * Inf = NaN at x == 0.
llvm_pow(x::Float64, y::Float64) = ccall("llvm.pow.f64", llvmcall, Float64, (Float64, Float64), x, y)
llvm_pow(x::Float32, y::Float32) = ccall("llvm.pow.f32", llvmcall, Float32, (Float32, Float32), x, y)

weight(a, y) = llvm_pow(1 - a, y)

survival(a, lags) = sum(llvm_pow.(1 - a, lags))

@testset "native pow: zero partial in the base for a zero exponent" begin
    for T in (Float64, Float32), y in (zero(T), -zero(T))
        # bases 0, NaN and 2
        for a in (one(T), T(NaN), T(-1))
            @test autodiff(Reverse, weight, Active, Active(a), Const(y))[1][1] == 0
            @test autodiff(Forward, weight, Duplicated(a, one(T)), Const(y))[1] == 0
        end
    end

    # Nonzero exponents keep their derivative: d/da (1 - a)^y = -y (1 - a)^(y - 1).
    @test autodiff(Reverse, weight, Active, Active(1.0), Const(1.0))[1][1] == -1
    @test autodiff(Reverse, weight, Active, Active(-1.0), Const(3.0))[1][1] == -12
    @test autodiff(Forward, weight, Duplicated(1.0, 1.0), Const(1.0))[1] == -1
    @test autodiff(Forward, weight, Duplicated(-1.0, 1.0), Const(3.0))[1] == -12
    @test autodiff(Reverse, weight, Active, Active(1.0f0), Const(1.0f0))[1][1] == -1

    # With both arguments active, the exponent's partial is unchanged.
    dx, dy = autodiff(Reverse, llvm_pow, Active, Active(0.0), Active(0.0))[1]
    @test dx == 0
    @test dy == 0
    dx, dy = autodiff(Reverse, llvm_pow, Active, Active(2.0), Active(3.0))[1]
    @test dx == 12
    @test dy ≈ 8 * log(2.0)

    # Survival weights (1 - a)^k with k = 0, 1, 2 at a = 1: only k = 1 contributes.
    lags = [0.0, 1.0, 2.0]
    @test autodiff(Reverse, survival, Active, Active(1.0), Const(lags))[1][1] == -1
    @test autodiff(Forward, survival, Duplicated(1.0, 1.0), Const(lags))[1] == -1
end
