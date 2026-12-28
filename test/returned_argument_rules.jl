using Enzyme, LinearAlgebra, Test
using Enzyme.EnzymeRules
using Enzyme.Compiler: LLVM

@testset "Only the temporary declaration is removed after the Attributor" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            declare double @julia.enzyme.returned_argument(double)
            define double @rule(double %x) "enzyme_math"="enzyme_custom" {
                %y = call double @julia.enzyme.returned_argument(double %x)
                ret double %y
            }
            """
        )
        original = string(mod)
        Enzyme.Compiler.hide_returned_arguments!(mod)
        @test length(collect(mod.functions)) == 3
        Enzyme.Compiler.show_returned_arguments!(mod)
        @test string(mod) == original
    end
end

@testset "An existing returned attribute does not bypass a rule" begin
    LLVM.Context() do ctx
        for (rule, parameter, argument) in (
                (true, "returned", ""), (true, "", "returned"),
                (true, "returned", "returned"), (false, "returned", ""),
            )
            marker = rule ? "\"enzyme_math\"=\"enzyme_custom\"" : ""
            mod = parse(
                LLVM.Module, """
                define double @identity(double $parameter %x) $marker {
                    ret double %x
                }
                define double @caller(double %x) {
                    %y = call double @identity(double $argument %x)
                    ret double %y
                }
                """
            )
            Enzyme.Compiler.propagate_returned!(mod)
            caller = mod.functions["caller"]
            result = first(caller.blocks).terminator.operands[1]
            if rule
                @test result isa LLVM.CallInst
                @test !haskey(mod.functions["identity"].parameter_attributes[1], :returned)
                @test !haskey(result.argument_attributes[1], :returned)
            else
                @test result == caller.parameters[1]
            end
            @test LLVM.verify(mod) === nothing
        end
    end
end

# Functions that return their argument unchanged. `propagate_returned!` put the argument in place of
# the result of the call before Enzyme differentiated it, and with the call went the rule.

mutable struct RARBox
    a::Vector{Float64}
end

rar_double(a) = a
@noinline rar_double_noinline(a) = a
@noinline rar_double_copy(a) = copy(a)
@noinline rar_double_again(a, n) = n == 0 ? a : rar_double_again(a, n - 1)
@noinline rar_double_second(n, a) = a
@noinline rar_double_changed(a) = (a[1] += 1; a)
const RARDouble = Union{
    typeof(rar_double), typeof(rar_double_noinline), typeof(rar_double_again), typeof(rar_double_second),
    typeof(rar_double_changed), typeof(rar_double_copy),
}

# The rule doubles the gradient of the array, whichever argument that is.
rar_array(a::Annotation{<:Array}, _...) = a
rar_array(_, a::Annotation{<:Array}) = a
rar_zeros(config, a) = EnzymeRules.width(config) == 1 ? zero(a) : ntuple(i -> zero(a), Val(EnzymeRules.width(config)))
rar_each(f, config, x...) = EnzymeRules.width(config) == 1 ? f(x...) : foreach(f, x...)
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, f::Const{<:RARDouble}, ::Type, args::Vararg{Annotation, N},
    ) where {N}
    result = f.val(map(x -> x.val, args)...)
    shadow = rar_zeros(config, result)
    primal = EnzymeRules.needs_primal(config) ? result : nothing
    return EnzymeRules.AugmentedReturn(primal, EnzymeRules.needs_shadow(config) ? shadow : nothing, shadow)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{<:RARDouble}, ::Type, shadow, args::Vararg{Annotation, N},
    ) where {N}
    a = rar_array(args...)
    a isa Const || rar_each((da, ds) -> (da .+= 2 .* ds; ds .= 0), config, a.dval, shadow)
    return ntuple(Returns(nothing), Val(N))
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, f::Const{<:RARDouble}, ::Type, args::Vararg{Annotation, N},
    ) where {N}
    result = f.val(map(x -> x.val, args)...)
    a = rar_array(args...)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? result : nothing
    single = EnzymeRules.width(config) == 1
    shadow = a isa Const ? rar_zeros(config, a.val) : single ? 2 .* a.dval : map(d -> 2 .* d, a.dval)
    EnzymeRules.needs_primal(config) || return shadow
    return single ? Duplicated(result, shadow) : BatchDuplicated(result, shadow)
end

# The same for numbers. Before Julia 1.12, an LLVM pass put the argument in place of these results.
rar_number(x) = x
@noinline rar_number_noinline(x) = x
@noinline rar_same_number(x) = x
rar_number_through(x) = rar_same_number(x)
const RARNumber = Union{typeof(rar_number), typeof(rar_number_noinline), typeof(rar_number_through)}
rar_twofold(d::Active) = 2 * d.val
rar_twofold(d::Real) = 2 * d
rar_twofold(d::Tuple) = map(rar_twofold, d)
EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{<:RARNumber}, ::Type, x::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? x.val : nothing, nothing, nothing)
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{<:RARNumber}, dret, ::Nothing, ::Active) = (rar_twofold(dret),)
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, ::Const{<:RARNumber}, ::Type, x::Annotation)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? x.val : nothing
    EnzymeRules.needs_primal(config) || return rar_twofold(x.dval)
    return EnzymeRules.width(config) == 1 ? Duplicated(x.val, rar_twofold(x.dval)) : BatchDuplicated(x.val, rar_twofold(x.dval))
end

rar_stop(a) = a
@noinline rar_stop_noinline(a) = a
EnzymeRules.inactive(::typeof(rar_stop), args...) = nothing
EnzymeRules.inactive(::typeof(rar_stop_noinline), args...) = nothing

rar_direct(a) = sum(abs2, rar_double(a))
rar_direct_noinline(a) = sum(abs2, rar_double_noinline(a))
rar_recursive(a) = sum(abs2, rar_double_again(a, 2))
rar_later_argument(a) = sum(abs2, rar_double_second(1, a))
rar_with_store(a) = (b = 1 .* a; c = rar_double_changed(b); c[1] * c[2]^2)
@noinline rar_inner(a) = sum(abs2, rar_double(a))
rar_in_helper(a) = 1.0 * rar_inner(a)
rar_own(a) = (b = 1 .* a; sum(abs2, rar_double(b)))
rar_twice(a) = sum(abs2, rar_double(rar_double_noinline(a)))
@noinline rar_wrapped(a) = rar_double(a)
rar_through_wrapper(a) = sum(abs2, rar_wrapped(a))
# Even a wrapper that only returns its argument needs the input's gradient buffer in
# reverse. Compare with the same rule on a function that returns a fresh array.
rar_direct_copy(a) = sum(abs2, rar_double_copy(a))
@noinline rar_wrapped_copy(a) = rar_double_copy(a)
rar_through_wrapper_copy(a) = sum(abs2, rar_wrapped_copy(a))
rar_in_object(a) = (q = RARBox(1 .* a); sum(abs2, rar_double(q.a)))

rar_numbers(a) = rar_number(a[1])^2 + rar_number_noinline(a[2])^2
rar_numbers_through(a) = sum(abs2, (rar_number_through(a[1]), rar_number_through(a[2])))

rar_stopped(a) = a[1] + sum(abs2, rar_stop(a))
rar_stopped_noinline(a) = a[1] + sum(abs2, rar_stop_noinline(a))
rar_stopped_own(a) = (b = 1 .* a; a[1] + sum(abs2, rar_stop(b)))

# Enzyme's own rule for `sort!` returns the array that it sorts.
rar_sorted(a) = (y = sort!(1 .* a); y[1]^2 + 3 * y[2])

# Without a rule, the result is the argument with its derivative.
@noinline rar_plain(a) = a
@noinline rar_plain_again(a, n) = n == 0 ? a : rar_plain_again(a, n - 1)
rar_no_rule(a) = 0.5 * sum(abs2, rar_plain(a)) + 0.5 * sum(abs2, rar_plain_again(a, 2))

# A constant array that is filled and then read through the result: its derivative would be lost.
rar_const_same(t, x) = (t.b .= x; y = rar_double_noinline(t.b); y[1] * x[2])
rar_const_same_elements(t, x) = (t.b .= 2 .* x; y = rar_double_noinline(t.b); y[1] * x[2])
rar_const_sorted(t, x) = (t.b .= x; y = sort!(t.b); y[1] * x[2])
rar_const_sorted_elements(t, x) = (t.b .= 2 .* x; y = sort!(t.b); y[1] * x[2])
rar_const_copied(t, x) = (t.b .= x; y = copy(rar_double_noinline(t.b)); y[1] * x[2])
rar_const_copied_elements(t, x) = (t.b .= 2 .* x; y = copy(sort!(t.b)); y[1] * x[2])
rar_const_dot(t, x) = (t.b .= x; y = rar_double_noinline(t.b); dot(y, y) * x[2])
rar_const_called(t, x) = (t.b .= x; y = rar_double_noinline(t.b); Base.invokelatest(first, y)::Float64 * x[2])
rar_const_called_elements(t, x) = (t.b .= 2 .* x; y = sort!(t.b); Base.invokelatest(first, y)::Float64 * x[2])
# Only the number of elements is read, or the numbers are constant.
rar_const_length(t, x) = (t.b .= x; y = rar_double_noinline(t.b); length(y) * x[2])
rar_const_numbers(t, x) = (t.b .= 2.0; y = rar_double_noinline(t.b); y[1] * x[2])
rar_const_sorted_numbers(t, x) = (t.b .= 2.0; y = sort!(t.b); y[1] * x[2])
rar_const_other(t, x) = (t.o .= x; y = copy(rar_double_noinline(t.b)); (y[1] + 2) * x[2])

rar_reverse(f, x) = (dx = zero(x); autodiff(Reverse, f, Active, Duplicated(copy(x), dx)); dx)
rar_forward(f, x) = [only(autodiff(Forward, f, Duplicated(copy(x), d))) for d in ([1.0, 0.0], [0.0, 1.0])]
rar_batched(f, x) = (dx = (zero(x), zero(x)); autodiff(Reverse, f, Active, BatchDuplicated(copy(x), dx)); dx)
rar_batched_forward(f, x) = collect(only(autodiff(Forward, f, BatchDuplicated(copy(x), ([1.0, 0.0], [0.0, 1.0])))))

@testset "functions that return their argument and have a derivative of their own" begin
    x = [0.5, 1.5]
    @testset "$f" for (f, expected) in (
            (rar_direct, [2.0, 6.0]), (rar_direct_noinline, [2.0, 6.0]), (rar_recursive, [2.0, 6.0]),
            (rar_later_argument, [2.0, 6.0]), (rar_with_store, [4.5, 9.0]), (rar_in_helper, [2.0, 6.0]),
            (rar_own, [2.0, 6.0]), (rar_twice, [4.0, 12.0]), (rar_in_object, [2.0, 6.0]),
            (rar_through_wrapper, [2.0, 6.0]), (rar_direct_copy, [2.0, 6.0]), (rar_through_wrapper_copy, [2.0, 6.0]),
            (rar_stopped, [1.0, 0.0]), (rar_stopped_noinline, [1.0, 0.0]), (rar_stopped_own, [1.0, 0.0]),
            (rar_numbers, [2.0, 6.0]), (rar_numbers_through, [2.0, 6.0]), (rar_sorted, [1.0, 3.0]), (rar_no_rule, [1.0, 3.0]),
        )
        @test rar_reverse(f, x) ≈ expected
        @test rar_forward(f, x) ≈ expected
        @test all(≈(expected), rar_batched(f, x))
        @test rar_batched_forward(f, x) ≈ expected
    end

    buffer() = Const((; b = zeros(2), o = zeros(2)))
    @testset "$f raises" for f in (
            rar_const_same, rar_const_same_elements, rar_const_sorted, rar_const_sorted_elements,
            rar_const_copied, rar_const_copied_elements, rar_const_dot, rar_const_called, rar_const_called_elements,
        )
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, f, Active, buffer(), Duplicated(copy(x), zero(x)))
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Forward, f, buffer(), Duplicated(copy(x), [1.0, 0.0]))
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Reverse, f, Active, buffer(), BatchDuplicated(copy(x), (zero(x), zero(x))),
        )
    end
    @testset "$f keeps differentiating" for f in (rar_const_length, rar_const_numbers, rar_const_sorted_numbers, rar_const_other)
        dx = zero(x)
        autodiff(Reverse, f, Active, buffer(), Duplicated(copy(x), dx))
        @test dx ≈ [0.0, 2.0]
        @test only(autodiff(Forward, f, buffer(), Duplicated(copy(x), [0.0, 1.0]))) ≈ 2.0
    end
end
