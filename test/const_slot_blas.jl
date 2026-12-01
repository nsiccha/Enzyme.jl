using Enzyme, LinearAlgebra, Test

# A pullback over several outputs, as a compiled model prepares it: one callable takes
# the active argument, then its `Const` operands, a `Duplicated` box that keeps the
# outputs and a `Const` seed tuple, all in one vararg tuple. A wide tuple stays on the
# stack past the safepoint, so the operands are read back from it, and the seed is
# passed on by reference into it, beside the box. The operands reach BLAS: `X * u`
# calls `gemv!` and the seeded `dot` calls `ddot`, each through `GC.@preserve` and
# `pointer`.
#
# Julia 1.10 static Reverse raised `EnzymeRuntimeActivityError` here, at the store of
# a `Const` operand into the tuple, until such stores got a zero-filled shadow. Then it
# made that zero copy of each operand and seed vector on every call, which runtime
# activity does not: the constant-field proof read `GC.@preserve`, `pointer_from_objref`
# and a BLAS argument as uses that could meet active data.
const SEEDED_PLAN_FIELDS = 96
@eval struct SeededPlan
    $([:($(Symbol(:r, i))::Vector{Int}) for i in 1:SEEDED_PLAN_FIELDS]...)
end
@noinline seeded_rows(plan) = length(plan.r1)
@noinline seeded_dot(seed::Tuple, values::Tuple) = dot(seed[1], values[1]) + dot(seed[2], values[2])

struct SeededPorts end
@noinline function (::SeededPorts)(u, contexts::Vararg{Any, N}) where {N}
    X = getfield(contexts, 1)
    Z = getfield(contexts, 2)
    plan = getfield(contexts, 3)
    seeded_rows(plan) == 0 && return 0.0
    values = (exp.(X * u), exp.(Z * u))
    getfield(contexts, N - 1)[] = values
    return seeded_dot(getfield(contexts, N), values)
end

function seeded_data(n)
    X = [sin(i + j) / 4 for i in 1:n, j in 1:2]
    Z = [cos(i - j) / 4 for i in 1:n, j in 1:2]
    plan = SeededPlan((collect(1:3) for _ in 1:SEEDED_PLAN_FIELDS)...)
    seed = ([sin(3i) for i in 1:n], [cos(5i) for i in 1:n])
    box = Ref((zeros(n), zeros(n)))
    return X, Z, plan, seed, box
end

function seeded_reverse!(du, mode, u, X, Z, plan, seed, box)
    fill!(du, 0)
    autodiff(
        mode, Const(SeededPorts()), Active, Duplicated(u, du), Const(X), Const(Z), Const(plan),
        Duplicated(box, make_zero(box)), Const(seed),
    )
    return du
end

@testset "Const operands and a seed read back from a stack tuple and passed to BLAS" begin
    u = [0.3, -0.2]
    for n in (6, 40_000)
        X, Z, plan, seed, box = seeded_data(n)
        want = X' * (seed[1] .* exp.(X * u)) + Z' * (seed[2] .* exp.(Z * u))
        du = seeded_reverse!(zero(u), Reverse, u, X, Z, plan, seed, box)
        @test du ≈ want rtol = 1.0e-12
        @test box[][1] ≈ exp.(X * u) && box[][2] ≈ exp.(Z * u)
        @test du ≈ seeded_reverse!(zero(u), set_runtime_activity(Reverse), u, X, Z, plan, seed, box) rtol = 1.0e-14
        X0, Z0, _, seed0, _ = seeded_data(n)
        @test X == X0 && Z == Z0 && seed == seed0
    end
    # No zero-filled copy of an operand or of the seed: static Reverse allocates what
    # runtime activity does, whatever the size of the data.
    X, Z, plan, seed, box = seeded_data(40_000)
    du = zero(u)
    static() = seeded_reverse!(du, Reverse, u, X, Z, plan, seed, box)
    runtime() = seeded_reverse!(du, set_runtime_activity(Reverse), u, X, Z, plan, seed, box)
    static()
    runtime()
    @test minimum(_ -> @allocated(static()), 1:3) <= minimum(_ -> @allocated(runtime()), 1:3) + sizeof(seed[1]) ÷ 10
end
