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
