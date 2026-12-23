using Enzyme, Test

# A comprehension with two `for` clauses, `[g(i, j) for i in R for j in 1:i]`,
# collects an `Iterators.Flatten` of generators. Its `collect` grows the result
# with `push!` (the iterator's size is unknown) and carries the inner generator
# from one outer step to the next as one loop-carried record: the closure over
# `i` and the captured array, beside the inner range `1:i`. On Julia 1.10
# (LLVM 15) that record is a phi of `{ { i64, {} addrspace(10)* }, [2 x i64] }`,
# whose range start is the literal `1`. Type analysis types those eight bytes
# `Anything`, and the reverse pass counted an `Anything` byte as a possible
# float, so building the phi's reverse raised `EnzymeNoTypeError` ("Cannot
# deduce type of phi"), for the untyped and the typed (`Float64[...]`)
# comprehension alike, while the same terms written as a filtered product
# (`for i in R, j in R if j <= i`) differentiated (Enzyme snag
# reverse-through-f22f5200, dogfood 8d569e33 with libEnzyme 9b12ed29).
# libEnzyme 36e4c343 counts such bytes as no float (repair
# `reverse_phi_anything_bytes`).
#
# Each sum is Σ_{j ≤ i} u_i u_j = ((Σu)^2 + Σu^2) / 2, so its gradient is
# sum(u) .+ u.

fc_untyped(u) = sum([u[i] * u[j] for i in 1:3 for j in 1:i])
fc_typed(u) = sum(Float64[u[i] * u[j] for i in 1:3 for j in 1:i])
fc_product(u) = sum([u[i] * u[j] for i in 1:3, j in 1:3 if j <= i])

# The trip counts known only at run time.
fc_untyped_n(u) = sum([u[i] * u[j] for i in eachindex(u) for j in 1:i])
fc_typed_n(u) = sum(Float64[u[i] * u[j] for i in eachindex(u) for j in 1:i])

# The strictly lower triangle, the outer range starting at 2 and the inner one
# ending at i - 1: Σ_{j < i} u_i u_j = ((Σu)^2 - Σu^2) / 2, gradient sum(u) .- u.
fc_strict_n(u) = sum(Float64[u[i] * u[j] for i in 2:length(u) for j in 1:(i - 1)])

@testset "Reverse through collect of a flattened comprehension" begin
    u = [0.1, -0.2, 0.3]
    expected = sum(u) .+ u
    for f in (fc_untyped, fc_typed, fc_product, fc_untyped_n, fc_typed_n)
        @test f(u) ≈ (sum(u)^2 + sum(abs2, u)) / 2
        @test Enzyme.gradient(Reverse, f, u)[1] ≈ expected
    end

    v = [0.5, -1.25, 2.0, 0.75, -0.5]
    for f in (fc_untyped_n, fc_typed_n)
        @test Enzyme.gradient(Reverse, f, v)[1] ≈ sum(v) .+ v
    end
    @test Enzyme.gradient(Reverse, fc_strict_n, v)[1] ≈ sum(v) .- v

    # The same derivative through autodiff, with the primal returned.
    du = zero(u)
    _, val = autodiff(ReverseWithPrimal, fc_typed, Active, Duplicated(u, du))
    @test val ≈ fc_product(u)
    @test du ≈ expected
end

# The same collect over a view. The view travels inside the carried record, so
# the record is active, while the next inner position `j + 1` in it is not. The
# reverse pass builds the record's shadow again and inserts that position, which
# libEnzyme dropped because it can be recomputed and nothing else used it. Reverse
# stopped with "Illegal replace ficticious phi" on libEnzyme builds from 78e9f214
# to 2418c1da (Enzyme snag reverse-of-a-col-56ab0a5e, repair
# `recomputed_shadow_fields`). The typed comprehension differentiated there too.

fc_view(u) = (d = view(u, 1:3); sum([d[i] * d[j] for i in 1:3 for j in 1:i]))
fc_view_n(u, n) = (d = view(u, 1:n); sum([d[i] * d[j] for i in 1:n for j in 1:i]))
fc_view_typed_n(u, n) = (d = view(u, 1:n); sum(Float64[d[i] * d[j] for i in 1:n for j in 1:i]))

# Generators over callable structs that hold the view, which is how
# ReactiveKernels writes the comprehension, collected in place and in a callee.
struct FCOuter{D}
    d::D
end
struct FCInner{D}
    d::D
    i::Int
end
(f::FCInner)(j) = f.d[f.i] * f.d[j]
(f::FCOuter)(i) = Base.Generator(FCInner(f.d, i), 1:i)
fc_flatten(u, n) = Iterators.flatten(Base.Generator(FCOuter(view(u, 1:n)), 1:n))
fc_view_struct(u, n) = sum(collect(fc_flatten(u, n)))
@noinline fc_collect(itr) = collect(itr)
fc_view_callee(u, n) = sum(fc_collect(fc_flatten(u, n)))

@testset "Reverse through collect of a flattened comprehension over a view" begin
    u = [0.1, -0.2, 0.3]
    @test Enzyme.gradient(Reverse, fc_view, u)[1] ≈ sum(u) .+ u

    v = [0.5, -1.25, 2.0, 0.75, -0.5]
    for f in (fc_view_n, fc_view_typed_n, fc_view_struct, fc_view_callee), n in (1, 3, 5)
        w = v[1:n]
        expected = [sum(w) .+ w; zeros(5 - n)]
        @test f(v, n) ≈ (sum(w)^2 + sum(abs2, w)) / 2
        @test Enzyme.gradient(Reverse, f, v, Const(n))[1] ≈ expected
    end
end
