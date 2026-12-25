using Enzyme, Test

# A function reads a `Const` array and then overwrites it with differentiated numbers, which nothing
# reads. The reverse pass needs what the array held before, so the forward pass keeps a copy. From
# Julia 1.11 on, Enzyme's own rule for `reshape` gives the array that `vec`, `reshape` and most views
# make of a constant one a shadow, and `autodiff` took what is written through that for a write into
# other memory. It kept no copy, and the gradient was wrong (repair `const_overwritten_after_read`).

@noinline function oar_total(a, x)
    s = 0.0
    for i in eachindex(x)
        s += a[i] * x[i]^2
    end
    return s
end
@noinline function oar_fill!(v, x)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return nothing
end

oar_direct(a, x) = (s = oar_total(a, x); oar_fill!(a, x); s)
oar_column(a, x) = (s = oar_total(a, x); oar_fill!(view(a, :, 1), x); s)
oar_range(a, x) = (s = oar_total(a, x); oar_fill!(view(a, 1:2), x); s)
oar_range_of_vec(a, x) = (s = oar_total(a, x); oar_fill!(view(vec(a), 1:2), x); s)
oar_vec(a, x) = (s = oar_total(a, x); oar_fill!(vec(a), x); s)
oar_reshaped(a, x) = (s = oar_total(a, x); oar_fill!(reshape(a, 4), x); s)
# The write is in this function, and the array is read in it.
function oar_inline(a, x)
    s = 0.0
    for i in eachindex(x)
        s += a[i] * x[i]^2
    end
    v = vec(a)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return s
end
# A helper makes the array and writes. Its derivative is compiled once and shared.
@noinline oar_overwrite!(a, x) = (oar_fill!(vec(a), x); nothing)
oar_in_helper(a, x) = (s = oar_total(a, x); oar_overwrite!(a, x); s)
oar_only_written(a, x) = (oar_overwrite!(a, x); sum(abs2, x))

oar_tuple(f) = (t, x) -> f(t[1], x)
struct OARHolder
    a::Matrix{Float64}
    n::Int
end
oar_struct(f) = (o, x) -> f(o.a, x)

oar_matrix() = [1.0 3.0; 2.0 4.0]
const OAR_X = [0.3, 0.7, 1.1, 1.3]
const OAR_GRADIENT = [2 * a * x for (a, x) in zip(oar_matrix(), OAR_X)]

function oar_reverse(f, a)
    dx = zero(OAR_X)
    autodiff(Reverse, f, Active, Const(a), Duplicated(copy(OAR_X), dx))
    return dx
end
function oar_batched(f, a)
    dxs = (zero(OAR_X), zero(OAR_X))
    autodiff(Reverse, f, Active, Const(a), BatchDuplicated(copy(OAR_X), dxs))
    return dxs
end
function oar_split(f, a)
    dx = zero(OAR_X)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Const{typeof(a)}, Duplicated{Vector{Float64}},
    )
    x = Duplicated(copy(OAR_X), dx)
    tape, _, _ = forward(Const(f), Const(a), x)
    reverse(Const(f), Const(a), x, 1.0, tape)
    return dx
end

@testset "A Const array overwritten after it is read: $f" for f in (
        oar_direct, oar_column, oar_range, oar_range_of_vec, oar_vec, oar_reshaped, oar_inline,
    )
    for (g, make) in (
            (f, oar_matrix), (oar_tuple(f), () -> (oar_matrix(), 1)), (oar_struct(f), () -> OARHolder(oar_matrix(), 1)),
        )
        @test oar_reverse(g, make()) ≈ OAR_GRADIENT rtol = 1.0e-12
        @test all(≈(OAR_GRADIENT; rtol = 1.0e-12), oar_batched(g, make()))
        @test oar_split(g, make()) ≈ OAR_GRADIENT rtol = 1.0e-12
        a = make()
        oar_reverse(g, a)
        written = a isa OARHolder ? a.a : a isa Tuple ? a[1] : a
        @test written[1:2] == 2 .* OAR_X[1:2]
    end
end

# The helper returns the array. The first gradient only reads it, the second one writes through it.
@noinline oar_as_vector(a, ::Val) = vec(a)
oar_vector_read(a, x) = oar_total(oar_as_vector(a, Val(1)), x)
oar_vector_written(a, x) = (v = oar_as_vector(a, Val(1)); s = oar_total(a, x); oar_fill!(v, x); s)
@testset "A Const array overwritten through what a helper with a shared derivative returns" begin
    @test oar_reverse(oar_vector_read, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
    @test oar_reverse(oar_vector_written, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
end

# The first gradient reads nothing before the write, and compiles the derivative of the helper. The
# second one uses that derivative and has to keep a copy all the same.
@testset "A Const array overwritten in a helper with a shared derivative" begin
    @test oar_reverse(oar_only_written, oar_matrix()) ≈ 2 .* OAR_X rtol = 1.0e-12
    @test oar_reverse(oar_in_helper, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
end
