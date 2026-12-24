using Enzyme, Test

# `[a, b]` of a matrix and a vector has the element type `Array{Float64}`, without the number of
# dimensions. Before Julia 1.11 Enzyme described such an element as an array header stored inline
# instead of a pointer to one, and the derivative failed with an internal error.
@noinline aue_total(a, x) = (
    s = 0.0; for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end; s
)
aue_first(a, x) = (w = [a, x .+ 1.0]; aue_total(w[1], x))
aue_both(a, x) = (w = [a, x .+ 1.0]; aue_total(w[1], x) + sum(w[2]))
aue_constant(a, x) = (w = [a, a[:, 1]]; aue_total(w[1], x))
aue_union(a, x) = (w = VecOrMat{Float64}[a, x .* 2]; aue_total(w[2], x) + aue_total(w[1], x))

# References in a vector whose element type is a union: there is no selector byte per element, and
# clearing the shadow as if there were wrote past its end. Enough elements to leave the size class.
aue_references(a, x) = (w = Union{Vector{Float64}, Nothing}[x .* 2, nothing]; v = w[1]; v === nothing ? 0.0 : aue_total(v, x))
function aue_many(a, x)
    w = Vector{Union{Vector{Float64}, Nothing}}(nothing, 64)
    for i in eachindex(w)
        w[i] = x .* i
    end
    s = 0.0
    for v in w
        v === nothing || (s += aue_total(v, x))
    end
    return s
end

aue_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
const AUE_X = [0.3, 0.7, 1.1]
aue_expected(::Union{typeof(aue_first), typeof(aue_constant)}) = vec(sum(aue_matrix(); dims = 2))
aue_expected(::typeof(aue_both)) = vec(sum(aue_matrix(); dims = 2)) .+ 1
aue_expected(::typeof(aue_union)) = vec(sum(aue_matrix(); dims = 2)) .+ 4 .* AUE_X
aue_expected(::typeof(aue_references)) = 4 .* AUE_X
aue_expected(::typeof(aue_many)) = 2 * sum(1:64) .* AUE_X

@testset "Arrays as elements of a vector: $f" for f in (
        aue_first, aue_both, aue_constant, aue_union, aue_references, aue_many,
    )
    for _ in 1:3
        dx = zero(AUE_X)
        autodiff(Reverse, f, Active, Const(aue_matrix()), Duplicated(copy(AUE_X), dx))
        # A collection stops Julia if memory beside the shadow was overwritten.
        GC.gc()
        @test dx ≈ aue_expected(f)
    end
    @test only(autodiff(Forward, f, Const(aue_matrix()), Duplicated(copy(AUE_X), [1.0, 0.0, 0.0]))) ≈ aue_expected(f)[1]
end
