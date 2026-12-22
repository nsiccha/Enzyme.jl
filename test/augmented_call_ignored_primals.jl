using Enzyme, Test
using Enzyme: EnzymeRules
using Enzyme.EnzymeRules: RevConfig, AugmentedReturn, needs_primal

# Where a function is differentiated in two passes (split mode), the primal of a number that a
# callee's reverse pass never reads is not taped (`ignored_call_primals`). The forward pass still
# passes it to that callee, whose call it keeps even when the call has no side effect and its
# result is unused. The forward pass dropped the computation of such a number all the same: a
# number from a call with a custom rule failed with "Illegal replace ficticious phi", one from a
# plain call aborted Julia ("calling with wrong number of arguments").

# A callable with a custom reverse rule.
struct AcipRule <: Function end
@noinline (::AcipRule)(a::Float64, b::Float64) = a * b + log(a)
function EnzymeRules.augmented_primal(
        config::RevConfig, f::Const{AcipRule}, ::Type{<:Active}, a::Active, b::Active
    )
    primal = needs_primal(config) ? f.val(a.val, b.val) : nothing
    return AugmentedReturn(primal, nothing, (b.val + 1 / a.val, a.val))
end
EnzymeRules.reverse(config::RevConfig, ::Const{AcipRule}, dret::Active, tape, ::Active, ::Active) =
    (dret.val * tape[1], dret.val * tape[2])

# The same function without a rule.
@noinline acip_plain(a::Float64, b::Float64) = a * b + log(a)

# Its reverse pass never reads `lb`, which it only subtracts.
@noinline function acip_inner(s, a, b, lb, lx)
    ly = lx - s
    lf = -log1p(exp(-ly))
    lc = -log1p(exp(ly))
    return (a - 1) * lf + (b + 1) * lc - lb - s
end
@inline function acip_inner_inlined(s, a, b, lb, lx)
    ly = lx - s
    lf = -log1p(exp(-ly))
    lc = -log1p(exp(ly))
    return (a - 1) * lf + (b + 1) * lc - lb - s
end

# A log density with boundary branches; only the last branch calls `inner`.
@noinline function acip_piece(lbf::F, inner::G, a, b, n2, n1, x, lx) where {F, G}
    s = log(n2) - log(n1)
    lb = lbf(a, b)
    if x < 0 || x == Inf
        return -Inf
    elseif x == 0
        return a == 1 ? -lb - s : (a < 1 ? Inf : -Inf)
    else
        return inner(s, a, b, lb, lx)
    end
end

struct AcipObjective{F, G}
    lbf::F
    inner::G
end
(o::AcipObjective)(q) = acip_piece(o.lbf, o.inner, q[1] / 2, q[2] / 2, q[2], q[1], 1.0, 0.0) - q[3]

const ACIP_OBJECTIVES = (
    AcipObjective(AcipRule(), acip_inner),
    AcipObjective(acip_plain, acip_inner),
    AcipObjective(AcipRule(), acip_inner_inlined),
    AcipObjective(acip_plain, acip_inner_inlined),
)

function acip_gradient(f::F, q) where {F}
    dq = zero(q)
    autodiff(Reverse, Const(f), Active, Duplicated(q, dq))
    return dq
end

function acip_difference(f::F, q, i) where {F}
    h = 1.0e-6
    e = [j == i ? h : 0.0 for j in eachindex(q)]
    return (f(q .+ e) - f(q .- e)) / (2h)
end

const ACIP_Q = [2.7, 4.1, 0.4]
# d/dq of the log density at ACIP_Q (registered Enzyme 0.13.227 gives the same gradient).
const ACIP_EXPECTED = [-1.8572057899562588, -0.9279678192358997, -1.0]

@testset "an argument an augmented call takes is computed" begin
    @test Enzyme.has_dogfood_repair(:augmented_call_ignored_primals)
    for shared in (true, false)
        before = Enzyme.Compiler.SharedCalleeDerivatives[]
        Enzyme.Compiler.SharedCalleeDerivatives[] = shared
        try
            for f in ACIP_OBJECTIVES
                dq = acip_gradient(f, ACIP_Q)
                @test dq ≈ ACIP_EXPECTED
                for i in eachindex(ACIP_Q)
                    @test dq[i] ≈ acip_difference(f, ACIP_Q, i) rtol = 1.0e-6 atol = 1.0e-8
                end
            end
        finally
            Enzyme.Compiler.SharedCalleeDerivatives[] = before
        end
    end
end

@testset "split mode" begin
    for f in ACIP_OBJECTIVES
        fwd, rev = autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}
        )
        q = copy(ACIP_Q)
        dq = zero(q)
        tape, primal, _ = fwd(Const(f), Duplicated(q, dq))
        @test primal ≈ f(ACIP_Q)
        rev(Const(f), Duplicated(q, dq), 1.0, tape)
        @test dq ≈ ACIP_EXPECTED
    end
end
