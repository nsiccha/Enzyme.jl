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
ebs_identical_union(a) = (u = Ref{Union{Nothing, typeof(a)}}(a)[]; u === one(a) ? u * u * u : a * a)
ebs_identical_tuple(a) = (t = (a, 2 * one(a)); t === (one(a), 2 * one(a)) ? t[1]^3 : a * a)
ebs_picked(a) = 3 * (a == 1 ? a : one(a))
ebs_range(a) = 1 <= a <= 1 ? 2 * sin(a) : zero(a)
ebs_range_picked(a) = 3 * ifelse((1 <= a) & (a <= 1), a, one(a))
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
            (ebs_identical, 1, 3), (ebs_identical_zero, 0, 3), (ebs_identical_union, 1, 3),
            (ebs_identical_tuple, 1, 3), (ebs_picked, 1, 3), (ebs_range, 1, 2 * cos(1)), (ebs_range_picked, 1, 3),
            (ebs_call, 1, 4 * cos(1)), (ebs_inlined, 1, 3), (ebs_stored, 1, 3),
            (ebs_chain, 1, 2), (ebs_chain, 2, 12), (ebs_chain, 3, cos(3)), (ebs_chain, 4, 1),
            (ebs_infinite, Inf, 3),
            # These were right before: LLVM does not read 0.0 in place of `a`, and here the other side is taken.
            (ebs_zero, 0, 3),
            (ebs_equal, 2, 2 * cos(2)), (ebs_isone, 2, 4), (ebs_identical, 2, 4), (ebs_picked, 2, 0),
        )
        @test ebs_reverse(f, T(x)) ≈ T(slope)
        @test ebs_forward(f, T(x)) ≈ T(slope)
    end
end

@testset "two active numbers, complex numbers and loops" begin
    # Right before, too, but a comparison of two variables is hidden as well.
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

# A comparison with an integer reaches LLVM as `a < 1.0 | a == 1.0`. LLVM has to make one comparison
# of it, for Enzyme to see that the side that is not taken adds nothing to the slope.
ebs_fourth(a) = -1 <= a <= 1 ? (b = a * a; b * b) : zero(a)
ebs_fourth_either(a) = (a < 1 || a == 1) && (a > -1 || a == -1) ? (b = a * a; b * b) : zero(a)
@inline ebs_fourth_within(a, n) = -n <= a <= n ? (b = a * a; b * b) : zero(a)
ebs_fourth_inlined(a) = ebs_fourth_within(a, 1)

@testset "the side that is not taken overflows, $f, $T" for f in (ebs_fourth, ebs_fourth_either, ebs_fourth_inlined),
        T in (Float64, Float32)
    for x in T.((-1, -0.5, 0, 1, 2, Inf, -Inf, NaN, floatmax(T), -floatmax(T)))
        slope = -1 <= x <= 1 ? 4 * x^3 : zero(x)
        @test ebs_reverse(f, x) ≈ slope
        @test ebs_forward(f, x) ≈ slope
    end
end

@testset "beside a BLAS call" begin
    for f in (ebs_beside_blas, ebs_only_blas) # the second was right before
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
    body(mod, name) = string(mod.functions[name])
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, EBS_IR)
        before = Dict(name => body(mod, name) for name in ("equal", "zero", "nan", "integer"))
        Enzyme.Compiler.hide_float_equalities!(mod)
        LLVM.verify(mod)
        @test hidden(mod, "equal")
        @test !hidden(mod, "zero")
        @test !hidden(mod, "nan")
        @test !hidden(mod, "integer")
        @test hidden(mod, "constant")

        # A second run adds nothing.
        once = string(mod)
        Enzyme.Compiler.hide_float_equalities!(mod)
        @test string(mod) == once

        # The copies do not stand in the way of moving loads or write barriers out of a loop.
        copies = [
            inst for bb in mod.functions["equal"].blocks for inst in bb.instructions
                if Enzyme.Compiler.is_compared_float(inst)
        ]
        @test length(copies) == 1
        @test !any(Enzyme.Compiler.may_write_or_exit, copies)
        @test !any(Enzyme.Compiler.may_collect, copies)

        # The functions are the same again afterwards.
        Enzyme.Compiler.show_float_equalities!(mod)
        LLVM.verify(mod)
        for (name, text) in before
            @test body(mod, name) == text
        end
        @test !occursin("enzymejl_compared_float", string(mod))

        Enzyme.Compiler.hide_float_equalities!(mod)
        LLVM.run!(LLVM.GVNPass(), mod)
        @test occursin("@f(double %a)", body(mod, "equal"))
        LLVM.run!(LLVM.InstCombinePass(), mod)

        # LLVM found that this number is a constant, and can decide the comparison.
        Enzyme.Compiler.hide_float_equalities!(mod)
        @test !hidden(mod, "constant")
        Enzyme.Compiler.show_float_equalities!(mod)
        LLVM.verify(mod)

        # Control: without the repair GVN reads the constant.
        plain = parse(LLVM.Module, EBS_IR)
        LLVM.run!(LLVM.GVNPass(), plain)
        @test occursin("@f(double 1.000000e+00)", body(plain, "equal"))
    end
end

const EBS_JOINED_IR = """
define i1 @or(double %x) {
  %a = fcmp olt double %x, 1.000000e+00
  %b = fcmp oeq double %x, 1.000000e+00
  %c = or i1 %a, %b
  ret i1 %c
}
define i1 @swapped(double %x) {
  %a = fcmp olt double 1.000000e+00, %x
  %b = fcmp oeq double %x, 1.000000e+00
  %c = select i1 %a, i1 true, i1 %b
  ret i1 %c
}
define i1 @and(double %x) {
  %a = fcmp ult double %x, 1.000000e+00
  %b = fcmp une double %x, 1.000000e+00
  %c = select i1 %a, i1 %b, i1 false
  ret i1 %c
}
define i1 @range(double %x) {
  %a = fcmp oge double %x, 1.000000e+00
  %b = fcmp ole double %x, 1.000000e+00
  %c = and i1 %a, %b
  ret i1 %c
}
define i1 @later(double %x) {
  %a = fcmp olt double %x, 1.000000e+00
  %b = fcmp oeq double %x, 1.000000e+00
  %t = and i1 %b, true
  %c = or i1 %a, %t
  ret i1 %c
}
define i1 @two(double %x, double %y) {
  %a = fcmp olt double %x, 1.000000e+00
  %b = fcmp oeq double %y, 1.000000e+00
  %c = or i1 %a, %b
  ret i1 %c
}
"""

@testset "comparisons of the same numbers become one" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, EBS_JOINED_IR)
        body(name) = string(mod.functions[name])
        Enzyme.Compiler.hide_float_equalities!(mod)
        LLVM.verify(mod)
        for (name, comparison) in (
                ("or", "fcmp ole double %x, 1.0"), ("swapped", "fcmp ole double 1.0"),
                ("and", "fcmp ult double %x, 1.0"),
            )
            @test occursin(comparison, body(name))
            @test count("fcmp", body(name)) == 1
            @test !occursin("enzymejl_compared_float", body(name))
        end
        # This is `x == 1`, and stays hidden.
        @test count("fcmp", body("range")) == 1
        @test occursin("fcmp oeq", body("range"))
        @test occursin("enzymejl_compared_float", body("range"))
        # Two different numbers.
        @test count("fcmp", body("two")) == 2

        # LLVM removes the `true` in between, and then one half already compares a copy.
        @test count("fcmp", body("later")) == 2
        LLVM.run!(LLVM.InstCombinePass(), mod)
        Enzyme.Compiler.hide_float_equalities!(mod)
        LLVM.verify(mod)
        @test occursin("fcmp ole double %x, 1.0", body("later"))
        @test count("fcmp", body("later")) == 1
    end
end

const EBS_REFERENCE = Base.libllvm_version < v"17" ? "{} addrspace(10)*" : "ptr addrspace(10)"
const EBS_RECORD_IR = """
declare void @use(double, $EBS_REFERENCE)
define double @record(i1 %up, double %a, double %x, double %y, $EBS_REFERENCE %v, $EBS_REFERENCE %w) {
top:
  br i1 %up, label %yes, label %no
yes:
  %r1 = insertvalue { double, $EBS_REFERENCE } undef, double %x, 0
  %r2 = insertvalue { double, $EBS_REFERENCE } %r1, $EBS_REFERENCE %v, 1
  br label %end
no:
  %s1 = insertvalue { double, $EBS_REFERENCE } undef, double %y, 0
  %s2 = insertvalue { double, $EBS_REFERENCE } %s1, $EBS_REFERENCE %w, 1
  br label %end
end:
  %r = phi { double, $EBS_REFERENCE } [ %r2, %yes ], [ %s2, %no ]
  %f = extractvalue { double, $EBS_REFERENCE } %r, 0
  %g = extractvalue { double, $EBS_REFERENCE } %r, 1
  call void @use(double %f, $EBS_REFERENCE %g)
  %c = fcmp oeq double %a, 1.000000e+00
  %pick = select i1 %c, double %a, double 1.000000e+00
  %z = fmul double %pick, %f
  ret double %z
}
"""

# The records are split right before differentiation, and LLVM simplifies the function after that.
@testset "a number picked beside a record that is split" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, EBS_RECORD_IR)
        Enzyme.Compiler.split_record_merges!(mod)
        LLVM.verify(mod)
        text = string(mod)
        @test occursin("select i1 %c, double %a, double 1.000000e+00", text)
        @test !occursin("enzymejl_compared_float", text)

        # Control: LLVM simplifies the pick to 1.0 where it sees the comparison.
        plain = parse(LLVM.Module, EBS_RECORD_IR)
        LLVM.run!(LLVM.InstSimplifyPass(), plain)
        @test !occursin("select", string(plain))
    end
end
