using Enzyme, Test
using Enzyme: EnzymeRules

# A custom rule whose result holds an array and a number, such as `(A, s)`. Its
# shadow lives in memory, so `augmented_primal` returns one, and the reverse pass of
# the code after the call accumulates the derivative of the number in the shadow of
# the buffer the result came back in. A `reverse` method that takes the return as
# `dret::Active` receives that shadow with the derivative of the number in place.
# A rule without one raises `MixedReturnException` when that derivative is not zero.

const A0 = [0.5 -1.0 2.0; 1.5 0.25 -0.75]

# The array's shadow is the argument's own, so its derivative needs no reverse work.
arg_shadow(A::Const) = zero(A.val)
arg_shadow(A::Duplicated) = A.dval
arg_shadow(A::BatchDuplicated, i) = A.dval[i]
arg_shadow(A::Const, i) = zero(A.val)

@noinline wrap(A, s) = (A, s)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(wrap)}, ::Type, A::Annotation, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? wrap(A.val, s.val) : nothing
    # A number in the shadow is not a derivative; Enzyme ignores it.
    shadow = EnzymeRules.needs_shadow(config) ? (arg_shadow(A), 7.0) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{N}, ::Const{typeof(wrap)}, ::Type, A::Annotation, s::Annotation,
    ) where {N}
    primal = EnzymeRules.needs_primal(config) ? wrap(A.val, s.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? ntuple(i -> (arg_shadow(A, i), 7.0), Val(N)) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

const SEEN_ARRAY = Ref(true)

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(wrap)}, dret::Active, tape, A::Annotation, s::Annotation,
    )
    SEEN_ARRAY[] &= A isa Const || dret.val[1] === A.dval
    return (nothing, s isa Active ? dret.val[2] : nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{N}, ::Const{typeof(wrap)}, dret::NTuple{N, Active}, tape, A::Annotation, s::Annotation,
    ) where {N}
    for i in 1:N
        SEEN_ARRAY[] &= A isa Const || dret[i].val[1] === A.dval[i]
    end
    return (nothing, s isa Active ? ntuple(i -> dret[i].val[2], Val(N)) : nothing)
end

# Only the array of the result is used, so no number has a derivative. `wrap` has
# no `reverse` method that takes the return as a type, and is still called.
wrap_array(A, s) = sum(wrap(A, s)[1])
wrap_unused_number(x, A) = sum(wrap(A, x[1])[1]) * x[2]

direct(x, A) = (t = wrap(A, x[1]); sum(t[1]) * t[2])
dynamic(x, A) = (t = Base.inferencebarrier(wrap)(A, x[1]); sum(t[1]) * t[2])
const_number(A, s) = (t = wrap(A, s); sum(t[1]) * t[2])
both(x, A) = (t = wrap(A, x[1]); sum(t[1]) * t[2])

# A fresh array in the result, whose derivative the rule reads from `dret`: the
# shadow of each call must be the one that call's `augmented_primal` returned.
@noinline fresh(A, s) = (copy(A), s)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(fresh)}, ::Type, A::Annotation, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? fresh(A.val, s.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? (zero(A.val), 0.0) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(fresh)}, dret::Active, tape, A::Annotation, s::Annotation,
    )
    # Only the tape of the forward pass refers to the fresh shadow: a collection
    # here frees it unless that tape and the seed keep it alive.
    GC.gc(false)
    if !(A isa Const)
        A.dval .+= dret.val[1]
    end
    return (nothing, s isa Active ? dret.val[2] : nothing)
end

function fresh_loop(x, As)
    acc = 0.0
    for i in eachindex(As)
        t = fresh(As[i], x[i])
        acc += sum(abs2, t[1]) * t[2]
    end
    return acc
end

# A rule that takes the return only as a type: `Const` where no argument of the call
# carries a derivative, else `Duplicated`.
@noinline typed(A, s) = (A, s)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(typed)}, ::Type, A::Annotation, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? typed(A.val, s.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? (arg_shadow(A), 7.0) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(typed)}, ::Type{<:Union{Const, Duplicated}}, tape, A::Annotation, s::Annotation,
    )
    return (nothing, s isa Active ? 0.0 : nothing)
end

typed_number(x, A) = (t = typed(A, x[1]); sum(t[1]) * t[2])
typed_array(A, s) = sum(typed(A, s)[1])
typed_const_number(A, s) = (t = typed(A, s); sum(t[1]) * t[2])
# The rule's arguments are constant, so no derivative can depend on the number.
typed_const_args(x, A) = (t = typed(A, 0.3); x[1] * sum(t[1]) * t[2])

# A rule that declares the return without a type receives `dret::Active`.
@noinline untyped(A, s) = (A, s)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(untyped)}, ::Type, A::Annotation, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? untyped(A.val, s.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? (arg_shadow(A), 0.0) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(untyped)}, dret, tape, A::Annotation, s::Annotation,
    )
    return (nothing, s isa Active ? dret.val[2] : nothing)
end

untyped_number(x, A) = (t = untyped(A, x[1]); sum(t[1]) * t[2])

function grad_x(f::F, mode = Reverse) where {F}
    x = [0.3, -0.7]
    dx = zero(x)
    autodiff(mode, Const(f), Active, Duplicated(x, dx), Const(copy(A0)))
    return dx
end

@testset "repair" begin
    @test Enzyme.has_dogfood_repair(:mixed_return_active)
end

@testset "dret::Active receives the derivative of the number" begin
    expected = [sum(A0), 0.0]
    SEEN_ARRAY[] = true
    @testset "$name, $mname" for (name, f) in (("direct call", direct), ("dynamic call", dynamic)),
            (mname, mode) in (
                ("Reverse", Reverse), ("ReverseWithPrimal", ReverseWithPrimal),
                ("runtime activity", set_runtime_activity(Reverse)),
            )

        @test grad_x(f, mode) ≈ expected
    end

    A = copy(A0)
    dA = zero(A)
    autodiff(Reverse, Const(const_number), Active, Duplicated(A, dA), Const(0.3))
    @test dA ≈ fill(0.3, size(A0))

    x = [0.3, -0.7]
    dx = zero(x)
    dA = zero(A)
    autodiff(Reverse, Const(both), Active, Duplicated(x, dx), Duplicated(A, dA))
    @test dx ≈ expected
    @test dA ≈ fill(0.3, size(A0))
    @test SEEN_ARRAY[]
end

@testset "a result whose numbers are not used" begin
    A = copy(A0)
    dA = zero(A)
    autodiff(Reverse, Const(wrap_array), Active, Duplicated(A, dA), Const(0.3))
    @test dA ≈ ones(size(A0))
    @test grad_x(wrap_unused_number) ≈ [0.0, sum(A0)]
end

@testset "a batch of two derivatives" begin
    x = [0.3, -0.7]
    dxs = (zero(x), zero(x))
    autodiff(Reverse, Const(direct), Active, BatchDuplicated(x, dxs), Const(copy(A0)))
    @test dxs[1] ≈ [sum(A0), 0.0]
    @test dxs[2] ≈ [sum(A0), 0.0]
end

@testset "each call of a loop receives its own shadow" begin
    As = [A0, 2 .* A0, -A0]
    x = [0.3, -0.7, 1.1]
    dx = zero(x)
    dAs = [zero(A) for A in As]
    autodiff(Reverse, Const(fresh_loop), Active, Duplicated(x, dx), Duplicated(As, dAs))
    @test dx ≈ [sum(abs2, A) for A in As]
    for i in eachindex(As)
        @test dAs[i] ≈ 2 .* x[i] .* As[i]
    end
end

@testset "split mode" begin
    As = [A0, 2 .* A0]
    x = [0.3, -0.7]
    dx = zero(x)
    dAs = [zero(A) for A in As]
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(fresh_loop)}, Active,
        Duplicated{Vector{Float64}}, Duplicated{Vector{Matrix{Float64}}},
    )
    args = (Const(fresh_loop), Duplicated(x, dx), Duplicated(As, dAs))
    tape, primal, _ = fwd(args...)
    @test primal ≈ fresh_loop(x, As)
    rev(args..., 1.0, tape)
    @test dx ≈ [sum(abs2, A) for A in As]
    @test dAs[2] ≈ 2 .* x[2] .* As[2]
end

@testset "a rule that takes the return as a type" begin
    err = try
        grad_x(typed_number)
        nothing
    catch e
        e
    end
    @test err isa Enzyme.Compiler.MixedReturnException
    @test err isa Enzyme.Compiler.MixedReturnException{Tuple{Matrix{Float64}, Float64}, true}
    @test occursin("dret::Active", sprint(showerror, err))

    # No derivative reaches the number: nothing is dropped.
    A = copy(A0)
    dA = zero(A)
    autodiff(Reverse, Const(typed_array), Active, Duplicated(A, dA), Const(0.3))
    @test dA ≈ ones(size(A0))

    # A constant number whose derivative is not zero: Enzyme cannot tell it from a
    # dropped derivative.
    dA = zero(A)
    @test_throws Enzyme.Compiler.MixedReturnException autodiff(
        Reverse, Const(typed_const_number), Active, Duplicated(A, dA), Const(0.3),
    )

    @test grad_x(typed_const_args) ≈ [0.3 * sum(A0), 0.0]
end

@testset "a return declared without a type" begin
    @test grad_x(untyped_number) ≈ [sum(A0), 0.0]
end
