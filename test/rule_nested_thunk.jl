using Enzyme, Test
using Enzyme: EnzymeRules

# A custom rule whose partials come from a nested `autodiff` call. The nested derivative is a
# compiled thunk, and every module Enzyme emits for a rule body that calls it imports the
# thunk's code (`import_cached_autodiff!`): the first one gets its definition and later ones
# a declaration of its entry, which the link binds to that definition. A function that calls
# the rule with two activities (here `Active, Const` and `Active, Active`) emits two rule
# bodies, so the second one declares the entry. `nested_codegen!` used to make the entry
# local to the first module, and the derivative failed to link with
# `JIT session error: Symbols not found: [ fwddiffe2julia_rule_nested_inner_<n>wrap_<id> ]`
# (repair `imported_thunk_linkage`).

rule_nested_inner(a, b) = a * sin(b) + a^2 * b

function rule_nested_partials(a::Float64, b::Float64)
    return autodiff(
        Forward, rule_nested_inner,
        BatchDuplicated(a, (1.0, 0.0)), BatchDuplicated(b, (0.0, 1.0)),
    )[1]
end

@noinline rule_nested_outer(a, b) = rule_nested_inner(a, b)

EnzymeRules.@easy_rule(
    rule_nested_outer(a::Float64, b::Float64),
    @setup((da, db) = rule_nested_partials(a, b)),
    (da, db),
)

# The derivatives of rule_nested_inner.
rule_nested_da(a, b) = sin(b) + 2a * b
rule_nested_db(a, b) = a * cos(b) + a^2

rule_nested_one(x) = rule_nested_outer(x[1], 2.0)
rule_nested_two(x) = rule_nested_outer(x[1], 2.0) + rule_nested_outer(x[2], x[3])
rule_nested_three(x) = rule_nested_outer(x[1], 2.0) + rule_nested_outer(x[2], x[3]) +
    rule_nested_outer(0.5, x[3])

@testset "a rule whose body calls the same nested derivative in several activities" begin
    x = [1.5, 0.3, 0.7]
    expected = [
        rule_nested_da(x[1], 2.0),
        rule_nested_da(x[2], x[3]),
        rule_nested_db(x[2], x[3]),
    ]
    @test Enzyme.gradient(Reverse, rule_nested_one, x)[1] ≈ [expected[1], 0.0, 0.0]
    @test Enzyme.gradient(Reverse, rule_nested_two, x)[1] ≈ expected
    with_third = copy(expected)
    with_third[3] += rule_nested_db(0.5, x[3])
    @test Enzyme.gradient(Reverse, rule_nested_three, x)[1] ≈ with_third

    # Split mode emits the augmented forward pass and the reverse pass in two jobs.
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(rule_nested_two)}, Active, Duplicated{Vector{Float64}}
    )
    dx = zero(x)
    tape, primal, _ = fwd(Const(rule_nested_two), Duplicated(x, dx))
    @test primal ≈ rule_nested_two(x)
    rev(Const(rule_nested_two), Duplicated(x, dx), 1.0, tape)
    @test dx ≈ expected

    # Forward mode emits a forward rule body for each activity.
    for i in 1:3
        dx = zeros(3)
        dx[i] = 1.0
        @test autodiff(Forward, rule_nested_three, Duplicated(x, dx))[1] ≈ with_third[i]
    end
end
