using Enzyme, LinearAlgebra, Test
import Enzyme: EnzymeRules

# The address of a field in the code is not the address of an object.
#
# Before Julia 1.12, the code holds the address of a global object as a number. LLVM adds the offset of a field to it.
# Enzyme looks for the arrays that a function reaches from such an object (src/compiler/global_arrays.jl), and took
# the word before the field for the type of an object there. Where that was another reference, compiling the
# derivative failed with a `TypeError` in `<:` or crashed. Where it was a type, Enzyme missed the array, and the
# gradient lost what the function stores in it. LLVM had already run in a function that calls a BLAS routine which
# Enzyme replaces, such as `asum`, and in the rules that a derivative of a derivative calls.

const LOAError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct LOATwo
    first::Vector{Float64}
    second::Vector{Float64}
end
mutable struct LOATyped
    kind::DataType
    values::Vector{Float64}
end
const LOA_TWO = LOATwo(zeros(3), [1.0, 2.0, 3.0])
const LOA_TYPED = LOATyped(Vector{Float64}, zeros(3))
const LOA_WEIGHTS = LOATwo(zeros(3), [2.0, 3.0, 4.0])

function loa_fill!(y, x)
    for i in eachindex(x)
        y[i] = 2 * x[i]
    end
    return nothing
end
function loa_dot(y, x)
    s = 0.0
    for i in eachindex(y)
        s += y[i] * x[i]
    end
    return s
end

loa_read(x) = loa_dot(LOA_TWO.second, x) + BLAS.asum(x)
loa_store(a, x) = (loa_fill!(LOA_TYPED.values, x); loa_dot(a, a) + BLAS.asum(x))

const LOA_MODES = (:reverse, :forward)
function loa_gradient(mode, f, args...)
    x = [1.1, -0.7, 1.3]
    if mode === :reverse
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, args..., Duplicated(x, dx))
        return dx
    end
    return [only(autodiff(Forward, Const(f), args..., Duplicated(x, Float64.(eachindex(x) .== k)))) for k in eachindex(x)]
end

@testset "A field after another reference ($mode)" for mode in LOA_MODES
    @test loa_gradient(mode, loa_read) ≈ [2.0, 1.0, 4.0]
end

@testset "A field after a type ($mode)" for mode in LOA_MODES
    @test_throws LOAError loa_gradient(mode, loa_store, Const(LOA_TYPED.values))
    @test loa_gradient(mode, loa_store, Const(ones(3))) ≈ [1.0, -1.0, 1.0]
end

# The rule reads the second field. It is called as compiled code, and the derivative of the gradient differentiates it.
@noinline loa_weighted(x::Vector{Float64}) = loa_dot(LOA_WEIGHTS.second, x)^2
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(loa_weighted)}, ::Type{<:Active}, x::Duplicated{Vector{Float64}},
    )
    s = loa_dot(LOA_WEIGHTS.second, x.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? s^2 : nothing, nothing, s)
end
@noinline function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(loa_weighted)}, dret::Active, s, x::Duplicated{Vector{Float64}},
    )
    w = LOA_WEIGHTS.second
    for i in eachindex(w)
        x.dval[i] += 2 * s * dret.val * w[i]
    end
    return (nothing,)
end
function loa_inner!(dx, x)
    autodiff_deferred(Reverse, Const(loa_weighted), Active, Duplicated(x, dx))
    return nothing
end

@testset "A field that a rule reads, in the derivative of a gradient" begin
    x, v = [1.1, -0.7, 1.3], [1.0, 0.0, 2.0]
    w = LOA_WEIGHTS.second
    dx, ddx = zero(x), zero(x)
    autodiff(Forward, loa_inner!, Const, Duplicated(dx, ddx), Duplicated(x, v))
    @test dx ≈ 2 .* dot(w, x) .* w
    @test ddx ≈ 2 .* dot(w, v) .* w
end
