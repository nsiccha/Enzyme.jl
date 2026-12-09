using Enzyme, LinearAlgebra, Test

# A splat `f(v...)` whose argument lengths inference does not know runs as
# `Core._apply_iterate`, which Enzyme differentiates at run time element by element
# (`runtime_iterate_augfwd` and `runtime_iterate_rev`). The reverse pass calls the
# callee's adjoint with its operands, the splatted elements in their annotations,
# again. It made them again from the splatted argument as it found it then, so when
# the primal changed that argument after the splat, the adjoint got the changed
# values: `v .= 0` after `*(v...)` gave a zero gradient with no error. The augmented
# forward pass now keeps the operands of each argument the primal may modify between
# the two passes, and the reverse pass uses those.

const SPLAT_X = [2.0, 3.0, 4.0]
const SPLAT_PROD = [12.0, 8.0, 6.0]  # the gradient of x[1] * x[2] * x[3] at SPLAT_X

splat_unchanged(x, k) = (v = x[1:k]; *(v...))
function splat_overwritten(x, k)
    v = x[1:k]
    r = *(v...)
    v .= 0.0
    return r
end
# Each splatted argument has its own flag in the call's `ModifiedBetween`, after the
# function's: the second of two arguments is overwritten, then the first.
function splat_overwritten_second(x, k)
    u = [1.0]
    v = x[1:k]
    r = *(u..., v...)
    v .= 0.0
    return r
end
function splat_overwritten_first(x, k)
    u = [1.0]
    v = x[1:k]
    r = *(v..., u...)
    v .= 0.0
    return r
end
# A constant argument overwritten after the splat: the partials of the active
# elements are its values.
function splat_overwritten_const(x, k)
    c = [5.0]
    v = x[1:k]
    r = *(c..., v...)
    c .= 0.0
    return r
end
# The operands kept for the reverse pass also hold the elements' shadows. An element
# array replaced after the splat (which was differentiated right before the repair
# too) still gets its gradient through the shadow it had at the call.
function splat_replaced_element(x, k)
    a = x[1:k]
    b = 2 .* x[1:k]
    vs = [a, b]
    r = dot(vs...)
    vs[1] = zeros(k)
    return r
end
# A splatted generator, which is collected first, beside an overwritten array.
function splat_overwritten_beside_generator(x, k)
    v = x[1:k]
    r = *((x[j] for j in 1:k)..., v...)
    v .= 0.0
    return r
end
# The callee overwrites the array splatted into it. The call's `ModifiedBetween` does
# not cover this write, which happens during the call.
function splat_overwritten_by_callee(x, k)
    v = x[1:k]
    g = (a...) -> (r = *(a...); v .= 0.0; r)
    return g(v...)
end
# Elements with a float and an array (`MixedDuplicated`): an array of them, whose
# operands are kept with the shadows made for them, beside a named tuple of them,
# which is not kept and whose element shadows the reverse pass takes back in the
# order the augmented forward pass made them (this was differentiated right before
# the repair too). A plain tuple there arrives as a `Core.SimpleVector` on Julia 1.12
# and later, whose element shadows the reverse pass cannot write (Enzyme todo
# `2026-12-09T20-41-10-693-1ofg3ko`).
splat_mixed_term(a, b, c, d) =
    a[1] * sum(a[2]) + b[1] * sum(b[2]) + c[1] * sum(c[2]) + d[1] * sum(d[2])
function splat_mixed(x, k)
    ts = [(x[1], x[1:k]), (x[2], 2 .* x[1:k])]
    us = (a = (x[3], 3 .* x[1:k]), b = (x[1], x[1:k] .^ 2))
    r = splat_mixed_term(ts..., us...)
    ts[1] = (0.0, zeros(k))
    return r
end
# d/dx of `splat_mixed`, by hand, with S = sum(x) and Q = sum(abs2, x):
# x1 * S + x2 * 2S + x3 * 3S + x1 * Q.
function splat_mixed_gradient(x)
    S = sum(x)
    Q = sum(abs2, x)
    d1 = S + x[1] + 2x[2] + 3x[3] + Q + 2x[1]^2
    d2 = x[1] + 2S + 2x[2] + 3x[3] + 2x[1] * x[2]
    d3 = x[1] + 2x[2] + 3S + 3x[3] + 2x[1] * x[3]
    return [d1, d2, d3]
end

function splat_reverse(f, x = SPLAT_X)
    x = copy(x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(x, dx), Const(length(x)))
    return dx
end

@testset "Reverse through a splat of an argument the primal changes after it" begin
    @test splat_reverse(splat_unchanged) ≈ SPLAT_PROD
    @test splat_reverse(splat_overwritten) ≈ SPLAT_PROD
    @test splat_reverse(splat_overwritten_second) ≈ SPLAT_PROD
    @test splat_reverse(splat_overwritten_first) ≈ SPLAT_PROD
    @test splat_reverse(splat_overwritten_const) ≈ 5 .* SPLAT_PROD
    @test splat_reverse(splat_replaced_element) ≈ 4 .* SPLAT_X
    @test splat_reverse(splat_overwritten_beside_generator) ≈ 2 .* prod(SPLAT_X) .* SPLAT_PROD
    @test splat_reverse(splat_overwritten_by_callee) ≈ SPLAT_PROD
    @test splat_reverse(splat_mixed) ≈ splat_mixed_gradient(SPLAT_X)

    x = copy(SPLAT_X)
    dx1 = zero(x)
    dx2 = zero(x)
    autodiff(Reverse, splat_overwritten, Active, BatchDuplicated(x, (dx1, dx2)), Const(3))
    @test dx1 ≈ SPLAT_PROD
    @test dx2 ≈ SPLAT_PROD
end

# The rules give each element of the `i`th splatted argument that argument's entry of
# the call's `ModifiedBetween`, `MB[i + 1]` (the function's comes first); the callee
# caches what it reads through an element whose entry is `true`. They gave it
# `MB[i]`, the previous operand's. The overwrite analysis marks every operand of a
# call that a later write may reach, so this is checked on the rules directly, with
# a `ModifiedBetween` that marks the second splatted argument alone.
mutable struct SplatBox
    x::Float64
end
splat_box_term(s, b) = s * b.x * b.x
function splat_rules_modified_between(MB)
    C = Enzyme.Compiler
    u = [1.5]
    du = [0.0]
    b = SplatBox(2.0)
    db = SplatBox(0.0)
    bs = [b]
    dbs = [db]
    activity = Val{(false, true, true)}
    primal, shadow, tape = C.runtime_iterate_augfwd(
        activity, Val(false), Val(false), Val(1), Val(MB), Val(false), Val(C.AnyArray(3)),
        splat_box_term, nothing, u, du, bs, dbs,
    )
    shadow[] = 1.0
    b.x = 0.0  # what the primal does after the splat
    C.runtime_iterate_rev(
        activity, Val(false), Val(false), Val(1), Val(MB), Val(false),
        tape, splat_box_term, nothing, u, du, bs, dbs,
    )
    return primal, du[1], db.x
end

@testset "Each splatted argument's elements get its ModifiedBetween entry" begin
    @test splat_rules_modified_between((false, false, true)) == (6.0, 4.0, 6.0)
end

@testset "Forward through a splat of an argument the primal changes after it" begin
    for f in (splat_overwritten, splat_overwritten_second, splat_overwritten_const)
        scale = f === splat_overwritten_const ? 5.0 : 1.0
        for j in 1:3
            dx = Float64.(1:3 .== j)
            @test only(autodiff(Forward, f, Duplicated(copy(SPLAT_X), dx), Const(3))) ≈
                scale * SPLAT_PROD[j]
        end
    end
end
