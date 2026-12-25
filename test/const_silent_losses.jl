using Enzyme, Test

# More ways in which a function puts numbers that depend on the active input into `Const` data and
# reads them back, which lost their derivative without an error: it moves them within the array
# itself, puts an active array into a field of an object, or writes them as bits.

const SilentLossError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline function csl_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

# The function itself moves a number that it stored to another place of the array.
function csl_shifted(v, x)
    v[1] = x[1]
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    return v[2]
end
function csl_shifted_twice(v, x)
    v[1] = x[1]
    for _ in 1:2, i in length(v):-1:2
        v[i] = v[i - 1]
    end
    return v[3]
end
csl_copied(v, x) = (v[1] = x[1]; copyto!(v, 2, v, 1, 2); v[2])
csl_reversed(v, x) = (v[1] = x[1]; reverse!(v); v[3])
csl_summed(v, x) = (v[1] = x[1]; cumsum!(v, v); v[3])

# Nothing that is read comes from an active number.
function csl_scaled(v, x)
    v[1] = x[1]
    for i in eachindex(v)
        v[i] *= 0.5
    end
    return x[2]^2
end
csl_scaled_other(v, x) = (v[1] = x[1]; v[3] *= 0.5; v[3] * x[2])
function csl_moved_first(v, x)
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    s = v[2] * x[2]
    v[1] = x[1]
    return s
end
function csl_moved_unread(v, x)
    v[1] = x[1]
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    return x[2]^2
end

# An active array goes into a field of the object and is read from there.
mutable struct CslBuffers
    a::Vector{Float64}
    b::Vector{Float64}
end
@noinline csl_put!(c, x) = (c.a = x; nothing)
@noinline csl_put_copy!(c, x) = (c.a = 2 .* x; nothing)
@noinline csl_put_zeros!(c, x) = (c.a = zeros(length(x)); nothing)
@noinline csl_triple!(b, a) = (
    for i in eachindex(a)
        b[i] = 3 * a[i]
    end; nothing
)
csl_put_read(c, x) = (csl_put!(c, x); csl_sum(c.a, x))
csl_put_copy_read(c, x) = (csl_put_copy!(c, x); csl_sum(c.a, x))
csl_put_used(c, x) = (csl_put!(c, x); csl_triple!(c.b, c.a); csl_sum(c.b, x))
csl_put_own(c, x) = (csl_triple!(c.b, x); c.a = c.b; csl_sum(c.a, x))

csl_put_unread(c, x) = (csl_put!(c, x); csl_sum(c.b, x))
csl_put_constant(c, x) = (csl_put_zeros!(c, x); csl_sum(c.a, x))
csl_put_length(c, x) = (csl_put!(c, x); length(c.a) * x[1])

csl_vector() = [0.5, 0.25, 0.125]
csl_buffers() = CslBuffers(ones(3), ones(3))

function csl_difference(f, make, x)
    h = 1.0e-6
    return map(eachindex(x)) do i
        d = [h * (j == i) for j in eachindex(x)]
        (f(make(), x .+ d) - f(make(), x .- d)) / 2h
    end
end
function csl_reverse(f, make, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(make()), Duplicated(copy(x), dx))
    return dx
end
csl_forward(f, make, x) = only(autodiff(Forward, f, Const(make()), Duplicated(copy(x), ones(length(x)))))
function csl_batched(f, make, x)
    dxs = (zero(x), zero(x))
    autodiff(Reverse, f, Active, Const(make()), BatchDuplicated(copy(x), dxs))
    return dxs
end
csl_batched_forward(f, make, x) =
    only(autodiff(Forward, f, Const(make()), BatchDuplicated(copy(x), (ones(length(x)), ones(length(x))))))

@testset "Const data that keeps active numbers" begin
    x = [0.3, 0.7, 1.1]

    @testset "$f raises" for (f, make) in (
            (csl_shifted, csl_vector), (csl_shifted_twice, csl_vector), (csl_copied, csl_vector),
            (csl_reversed, csl_vector), (csl_summed, csl_vector),
            (csl_put_read, csl_buffers), (csl_put_copy_read, csl_buffers), (csl_put_used, csl_buffers),
            (csl_put_own, csl_buffers),
        )
        @test_throws SilentLossError csl_reverse(f, make, x)
        @test_throws SilentLossError csl_forward(f, make, x)
        @test_throws SilentLossError csl_batched(f, make, x)
        @test_throws SilentLossError csl_batched_forward(f, make, x)
    end

    @testset "$f keeps differentiating" for (f, make) in (
            (csl_scaled, csl_vector), (csl_scaled_other, csl_vector), (csl_moved_first, csl_vector),
            (csl_moved_unread, csl_vector),
            (csl_put_unread, csl_buffers), (csl_put_constant, csl_buffers), (csl_put_length, csl_buffers),
        )
        expected = csl_difference(f, make, x)
        @test csl_reverse(f, make, x) ≈ expected rtol = 1.0e-6
        @test csl_forward(f, make, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), csl_batched(f, make, x))
        @test all(≈(sum(expected); rtol = 1.0e-6), csl_batched_forward(f, make, x))
    end
end
