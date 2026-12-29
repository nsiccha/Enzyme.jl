using Enzyme, Test
using LLVM
using LinearAlgebra: BLAS

# A branch entered by `a == 1`. Where the comparison holds, LLVM may read the constant 1.0 in place
# of `a`, and inference does so for `a === 1.0`. The value of the program stays the same, but its
# derivative by `a` was lost (`hide_float_equalities!`). The derivative of such a branch is the one
# of the side that is taken, as it is written.

ebs_equal(a) = a == 1 ? 2 * sin(a) : sin(a) + sin(a)
ebs_unequal(a) = a != 1 ? sin(a) + sin(a) : 2 * sin(a)
ebs_isone(a) = isone(a) ? a^3 : a^2
ebs_identical(a) = a === one(a) ? a * a * a : a * a
ebs_identical_zero(a) = a === zero(a) ? 3 * a : sin(a)
ebs_picked(a) = 3 * (a == 1 ? a : one(a))
ebs_range(a) = 1 <= a <= 1 ? 2 * sin(a) : zero(a)
@noinline ebs_callee(a) = a == 1 ? 2 * sin(a) : sin(a) + sin(a)
ebs_call(a) = 2 * ebs_callee(a)
@inline ebs_either(a, b) = a == b ? a * a * a : a * a
ebs_inlined(a) = ebs_either(a, one(a))
ebs_stored(a) = ebs_either(a, Ref(one(a))[])
ebs_chain(a) = a == 1 ? a * a : a == 2 ? a * a * a : a == 3 ? sin(a) : a
ebs_zero(a) = a == 0 ? 3 * a : sin(a)
ebs_infinite(a) = a == Inf ? 3 * a : 2 * a

function ebs_loop(x)
    s = zero(eltype(x))
    for v in x
        s += v == 1 ? v * v : v * v * v
    end
    return s
end

# Enzyme puts its own code in the place of `asum`, and folds the result before the other passes run.
ebs_beside_blas(a) = 3 * ifelse(a == 1, a, one(a)) * BLAS.asum(2, [3.0, 4.0], 1)
ebs_only_blas(a) = 3 * a * BLAS.asum(2, [3.0, 4.0], 1)

ebs_reverse(f::F, x) where {F} = autodiff(Reverse, Const(f), Active, Active(x))[1][1]
ebs_forward(f::F, x) where {F} = autodiff(Forward, Const(f), Duplicated(x, one(x)))[1]

@testset "slope in a branch entered by an equality, $T" for T in (Float64, Float32)
    for (f, x, slope) in (
            (ebs_equal, 1, 2 * cos(1)), (ebs_unequal, 1, 2 * cos(1)), (ebs_isone, 1, 3),
            (ebs_identical, 1, 3), (ebs_identical_zero, 0, 3), (ebs_picked, 1, 3), (ebs_range, 1, 2 * cos(1)),
            (ebs_call, 1, 4 * cos(1)), (ebs_inlined, 1, 3), (ebs_stored, 1, 3),
            (ebs_chain, 1, 2), (ebs_chain, 2, 12), (ebs_chain, 3, cos(3)), (ebs_chain, 4, 1),
            (ebs_zero, 0, 3), (ebs_infinite, Inf, 3),
            # The other side
            (ebs_equal, 2, 2 * cos(2)), (ebs_isone, 2, 4), (ebs_identical, 2, 4), (ebs_picked, 2, 0),
        )
        @test ebs_reverse(f, T(x)) ≈ T(slope)
        @test ebs_forward(f, T(x)) ≈ T(slope)
    end
end

@testset "two active numbers, complex numbers and loops" begin
    @test autodiff(Reverse, Const(ebs_either), Active, Active(2.0), Active(2.0))[1] == (12.0, 0.0)
    @test autodiff(Forward, Const(ebs_either), Duplicated(2.0, 1.0), Duplicated(2.0, 0.0))[1] == 12.0

    identical(z) = z === 1.0 + 2.0im ? abs2(z) * real(z) : real(z)
    dz = autodiff(Reverse, Const(identical), Active, Active(1.0 + 2.0im))[1][1]
    @test dz ≈ 7.0 + 4.0im

    x = [1.0, 2.0, 1.0, 3.0]
    dx = zero(x)
    autodiff(Reverse, Const(ebs_loop), Active, Duplicated(x, dx))
    @test dx == [2.0, 12.0, 2.0, 27.0]
end

@testset "beside a BLAS call" begin
    for f in (ebs_beside_blas, ebs_only_blas)
        @test ebs_reverse(f, 1.0) ≈ 21.0
        @test ebs_forward(f, 1.0) ≈ 21.0
    end
end

@testset "second derivative" begin
    slope(a) = ebs_reverse(ebs_equal, a)
    @test ebs_forward(slope, 1.0) ≈ -2 * sin(1.0)
end

const EBS_IR = """
declare double @f(double)
define double @equal(double %a) {
top:
  %c = fcmp oeq double %a, 1.000000e+00
  br i1 %c, label %yes, label %no
yes:
  %s = call double @f(double %a)
  ret double %s
no:
  ret double 0.000000e+00
}
define double @zero(double %a) {
top:
  %c = fcmp oeq double %a, 0.000000e+00
  br i1 %c, label %yes, label %no
yes:
  %s = call double @f(double %a)
  ret double %s
no:
  ret double 0.000000e+00
}
define i1 @nan(double %a) {
  %c = fcmp une double %a, %a
  ret i1 %c
}
define i1 @integer(i64 %i) {
  %a = sitofp i64 %i to double
  %c = fcmp oeq double %a, 1.000000e+00
  ret i1 %c
}
define i1 @constant() {
  %a = fadd double 1.000000e+00, 0.000000e+00
  %c = fcmp fast oeq double %a, 1.000000e+00
  ret i1 %c
}
"""

@testset "only what can lose a derivative is hidden" begin
    hidden(mod, name) = occursin("enzymejl_compared_float", string(mod.functions[name]))
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, EBS_IR)
        before = string(mod)
        Enzyme.Compiler.hide_float_equalities!(mod)
        verify(mod)
        @test hidden(mod, "equal")
        @test !hidden(mod, "zero")
        @test !hidden(mod, "nan")
        @test !hidden(mod, "integer")
        @test hidden(mod, "constant")

        # A second run adds nothing, and the comparisons are the same again afterwards.
        once = string(mod)
        Enzyme.Compiler.hide_float_equalities!(mod)
        @test string(mod) == once
        LLVM.run!(LLVM.GVNPass(), mod)
        @test occursin("@f(double %a)", string(mod.functions["equal"]))
        LLVM.run!(LLVM.InstCombinePass(), mod)

        # LLVM found that this number is a constant, and can decide the comparison.
        Enzyme.Compiler.hide_float_equalities!(mod)
        @test !hidden(mod, "constant")

        Enzyme.Compiler.show_float_equalities!(mod)
        verify(mod)
        @test !occursin("enzymejl_compared_float", string(mod))

        # Control: without the repair GVN reads the constant.
        plain = parse(LLVM.Module, before)
        LLVM.run!(LLVM.GVNPass(), plain)
        @test occursin("@f(double 1.000000e+00)", string(plain.functions["equal"]))
    end
end
