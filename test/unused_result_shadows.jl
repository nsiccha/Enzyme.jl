using Enzyme, Test

# A vector holds a `Const` matrix beside a product that nothing reads. The call that makes the
# product is inactive, but its shadow is still stored in the shadow of the vector, so Reverse runs
# the reverse of that call. It got an undefined value in place of the shadow of `x`, and Julia 1.10
# crashed.
@noinline urs_total(a, x) = (
    s = 0.0; for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end; s
)
urs_vector(a, x) = (w = [a, x * x']; urs_total(w[1], x))
urs_read(a, x) = (w = [a, x * x']; urs_total(w[1], x) + sum(w[2]))
urs_broadcast(a, x) = (w = [a, broadcast(*, x, x')]; urs_total(w[1], x))
urs_tuple(a, x) = (w = Ref((a, x * x')); urs_total(w[][1], x))
urs_twice(a, x) = (v = [a, x * x']; w = [a, x * x']; urs_total(v[1], x) + urs_total(w[1], x))
function urs_loop(a, x)
    s = 0.0
    for i in eachindex(x)
        w = [a, x * x' .* i]
        s += urs_total(w[1], x) * x[i]
    end
    return s
end

const URS_X = [0.3, 0.7, 1.1]
urs_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
urs_rows() = vec(sum(urs_matrix(); dims = 2))
urs_expected(::Union{typeof(urs_vector), typeof(urs_broadcast), typeof(urs_tuple)}) = urs_rows()
urs_expected(::typeof(urs_read)) = urs_rows() .+ 2 * sum(URS_X)
urs_expected(::typeof(urs_twice)) = 2 .* urs_rows()
urs_expected(::typeof(urs_loop)) = urs_rows() .* sum(URS_X) .+ sum(urs_rows() .* URS_X)

@testset "A product that nothing reads beside a Const matrix: $f" for f in (
        urs_vector, urs_read, urs_broadcast, urs_tuple, urs_twice, urs_loop,
    )
    for _ in 1:3
        dx = zero(URS_X)
        autodiff(Reverse, f, Active, Const(urs_matrix()), Duplicated(copy(URS_X), dx))
        # A collection stops Julia if memory beside a shadow was overwritten.
        GC.gc()
        @test dx ≈ urs_expected(f)
    end
    @test only(autodiff(Forward, f, Const(urs_matrix()), Duplicated(copy(URS_X), [1.0, 0.0, 0.0]))) ≈ urs_expected(f)[1]
end
