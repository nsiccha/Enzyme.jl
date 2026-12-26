using Enzyme, Test
using Enzyme.EnzymeRules

# Functions that return their argument unchanged. `propagate_returned!` put the argument in place of
# the result of the call before Enzyme differentiated it, and with the call went the rule.

mutable struct RARBox
    a::Vector{Float64}
end

rar_double(a) = a
@noinline rar_double_noinline(a) = a
@noinline rar_double_again(a, n) = n == 0 ? a : rar_double_again(a, n - 1)
@noinline rar_double_second(n, a) = a
@noinline rar_double_changed(a) = (a[1] += 1; a)
const RARDouble = Union{
    typeof(rar_double), typeof(rar_double_noinline), typeof(rar_double_again), typeof(rar_double_second),
    typeof(rar_double_changed),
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

rar_stop(a) = a
@noinline rar_stop_noinline(a) = a
EnzymeRules.inactive(::typeof(rar_stop), args...) = nothing
EnzymeRules.inactive(::typeof(rar_stop_noinline), args...) = nothing

rar_direct(a) = sum(abs2, rar_double(a))
rar_direct_noinline(a) = sum(abs2, rar_double_noinline(a))
rar_recursive(a) = sum(abs2, rar_double_again(a, 2))
rar_later_argument(a) = sum(abs2, rar_double_second(1, a))
rar_with_store(a) = (b = 1 .* a; c = rar_double_changed(b); c[1] * c[2])
@noinline rar_inner(a) = sum(abs2, rar_double(a))
rar_in_helper(a) = 1.0 * rar_inner(a)
rar_own(a) = (b = 1 .* a; sum(abs2, rar_double(b)))
rar_twice(a) = sum(abs2, rar_double(rar_double_noinline(a)))
rar_in_object(a) = (q = RARBox(1 .* a); sum(abs2, rar_double(q.a)))

rar_stopped(a) = a[1] + sum(abs2, rar_stop(a))
rar_stopped_noinline(a) = a[1] + sum(abs2, rar_stop_noinline(a))
rar_stopped_own(a) = (b = 1 .* a; a[1] + sum(abs2, rar_stop(b)))

# Without a rule, the result is the argument with its derivative.
@noinline rar_plain(a) = a
@noinline rar_plain_again(a, n) = n == 0 ? a : rar_plain_again(a, n - 1)
rar_no_rule(a) = 0.5 * sum(abs2, rar_plain(a)) + 0.5 * sum(abs2, rar_plain_again(a, 2))

rar_reverse(f, x) = (dx = zero(x); autodiff(Reverse, f, Active, Duplicated(copy(x), dx)); dx)
rar_forward(f, x) = [only(autodiff(Forward, f, Duplicated(copy(x), d))) for d in ([1.0, 0.0], [0.0, 1.0])]
rar_batched(f, x) = (dx = (zero(x), zero(x)); autodiff(Reverse, f, Active, BatchDuplicated(copy(x), dx)); dx)
rar_batched_forward(f, x) = collect(only(autodiff(Forward, f, BatchDuplicated(copy(x), ([1.0, 0.0], [0.0, 1.0])))))

@testset "functions that return their argument and have a derivative of their own" begin
    x = [0.5, 1.5]
    @testset "$f" for (f, expected) in (
            (rar_direct, [2.0, 6.0]), (rar_direct_noinline, [2.0, 6.0]), (rar_recursive, [2.0, 6.0]),
            (rar_later_argument, [2.0, 6.0]), (rar_with_store, [3.0, 3.0]), (rar_in_helper, [2.0, 6.0]),
            (rar_own, [2.0, 6.0]), (rar_twice, [4.0, 12.0]), (rar_in_object, [2.0, 6.0]),
            (rar_stopped, [1.0, 0.0]), (rar_stopped_noinline, [1.0, 0.0]), (rar_stopped_own, [1.0, 0.0]),
            (rar_no_rule, [1.0, 3.0]),
        )
        @test rar_reverse(f, x) ≈ expected
        @test rar_forward(f, x) ≈ expected
        @test all(≈(expected), rar_batched(f, x))
        @test rar_batched_forward(f, x) ≈ expected
    end
end
