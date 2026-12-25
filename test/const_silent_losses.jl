using Enzyme, Test

# More ways in which a function puts numbers that depend on the active input into `Const` data and
# reads them back, which lost their derivative without an error: it moves them within the array
# itself, puts an active array into a field of an object, writes them as bits, or writes them through
# a view with a list of indices.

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

# `flipsign` changes the bits of a number, so LLVM loads and stores it as an integer.
@noinline csl_flip!(W, x) = (view(W, :, 1) .= flipsign.(x, -1.0); nothing)
@noinline csl_flip_into!(y, W) = (y .= flipsign.(view(W, :, 1), -1.0); nothing)
@noinline csl_double!(W, x) = (view(W, :, 1) .= 2 .* x; nothing)
csl_flipped(W, x) = (csl_flip!(W, x); csl_sum(W, x))
csl_read_flipped(W, x) = (csl_double!(W, x); y = zero(x); csl_flip_into!(y, W); csl_sum(y, x))
csl_flipped_unread(W, x) = (csl_flip!(W, x); sum(abs2, x))
csl_flipped_constant(W, x) = (y = zero(x); csl_flip_into!(y, W); csl_sum(y, x))
@noinline csl_flip_own!(W) = (W .= flipsign.(W, -1.0); nothing)
csl_flipped_own(W, x) = (csl_flip_own!(W); csl_sum(W, x))

# A view with a list of indices holds that list beside the array.
@noinline csl_fill!(v, x) = (
    for i in eachindex(v)
        v[i] = 2 * x[mod1(i, length(x))]
    end; nothing
)
@noinline csl_fill_listed!(a, x) = (csl_fill!(view(vec(a), [1, 2]), x); nothing)
@noinline csl_fill_given!(a, x, list) = (csl_fill!(view(vec(a), list), x); nothing)
csl_listed(a, x) = (csl_fill_listed!(a, x); csl_sum(a, x))
csl_listed_given(a, x) = (csl_fill_given!(a, x, [1, 3]); csl_sum(a, x))
csl_listed_unread(a, x) = (csl_fill_listed!(a, x); sum(abs2, x))
@noinline csl_sum_listed(a, x) = csl_sum(view(vec(a), [1, 2]), x)
csl_listed_constant(a, x) = csl_sum_listed(a, x)

# A round of a loop leaves numbers for a later one, which reads them through a view of its own.
function csl_first_round(a, x)
    s = 0.0
    for k in 1:2
        v = view(vec(a), 1:2)
        k == 1 && csl_fill!(v, x)
        s += csl_sum(v, x)
    end
    return s
end
function csl_read_then_fill(a, x)
    s = 0.0
    for k in 1:2
        v = vec(a)
        s += csl_sum(v, x)
        csl_fill!(view(v, 1:2), x)
    end
    return s
end
function csl_read_then_fill_many(a, x)
    s = 0.0
    for k in 1:length(a)
        v = view(vec(a), 1:2)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end

# Each round reads what no other one wrote, or what it wrote itself.
function csl_own_place(a, x)
    s = 0.0
    for k in 1:3
        v = view(vec(a), k:k)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
function csl_own_place_many(a, x)
    s = 0.0
    for k in 1:length(a)
        v = view(vec(a), k:k)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
@noinline csl_next!(n) = (n[] += 1; nothing)
function csl_counted_place(a, x)
    s = 0.0
    n = Ref(0)
    for k in 1:length(a)
        csl_next!(n)
        v = view(vec(a), n[]:n[])
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
@noinline csl_zero!(v) = (fill!(v, 0.0); nothing)
function csl_filled_each(a, x)
    s = 0.0
    for k in 1:3
        v = view(vec(a), 1:3)
        isodd(k) ? csl_fill!(v, x) : csl_zero!(v)
        s += csl_sum(v, x)
    end
    return s
end
function csl_filled_by_loop(a, x)
    s = 0.0
    for k in 1:length(x)
        v = view(vec(a), 1:3)
        for i in eachindex(v)
            v[i] = k * x[i]
        end
        s += csl_sum(v, x)
    end
    return s
end

# A helper that makes an array of constants, and moves them within it or to new memory.
@noinline csl_pushed(x) = (c = Float64[]; push!(c, 0.5); push!(c, 0.25); (c, length(x)))
@noinline csl_pushed_first(x) = (c = [0.5, 0.25]; pushfirst!(c, 2.0); (c, length(x)))
@noinline csl_inserted(x) = (c = [0.5, 0.25]; insert!(c, 2, 2.0); (c, length(x)))
@noinline csl_popped_first(x) = (c = [0.5, 0.25, 2.0]; popfirst!(c); (c, length(x)))
@noinline csl_deleted(x) = (c = [0.5, 0.25, 2.0]; deleteat!(c, 2); (c, length(x)))
@noinline csl_copied_list(x) = (c = [[0.5, 0.25]]; (copyto!(similar(c), c)[1], length(x)))
# This helper puts an active number there.
@noinline csl_pushed_active(x) = (c = Float64[]; push!(c, 0.5); push!(c, 2 * x[1]); (c, length(x)))
@noinline csl_pushed_first_active(x) = (c = [0.5, 2 * x[1]]; pushfirst!(c, 2.0); (c, length(x)))
function csl_through(make, W, x)
    c = make(x)[1]
    for i in eachindex(c)
        W[i] = c[i]
    end
    return csl_sum(W, x)
end
csl_from_pushed(W, x) = csl_through(csl_pushed, W, x)
csl_from_pushed_first(W, x) = csl_through(csl_pushed_first, W, x)
csl_from_inserted(W, x) = csl_through(csl_inserted, W, x)
csl_from_popped_first(W, x) = csl_through(csl_popped_first, W, x)
csl_from_deleted(W, x) = csl_through(csl_deleted, W, x)
csl_from_copied_list(W, x) = csl_through(csl_copied_list, W, x)
csl_from_pushed_active(W, x) = csl_through(csl_pushed_active, W, x)
csl_from_pushed_first_active(W, x) = csl_through(csl_pushed_first_active, W, x)

# An array in a tuple or struct that is passed by value.
struct CslTwo
    a::Vector{Float64}
    s::Float64
    b::Vector{Float64}
end
@noinline csl_shift!(v) = (v[2] = v[1]; nothing)
@noinline csl_second(o) = o.b
csl_tuple_shifted(t, x) = (t[1][1] = x[1]; csl_shift!(t[1]); t[1][2])
csl_tuple_moved(t, x) = (v = t[1]; v[1] = x[1]; v[2] = v[1]; v[2])
csl_tuple_viewed(t, x) = (csl_fill!(view(vec(t[2]), 1:2), x); csl_sum(t[2], x))
csl_two_returned(o, x) = (csl_fill!(csl_second(o), x); csl_sum(o.b, x) * o.s)
csl_two_filled(o, x) = (csl_fill!(o.b, x); csl_sum(o.b, x) * o.s)
csl_tuple_shift_unread(t, x) = (t[1][1] = x[1]; csl_shift!(t[1]); x[2]^2)
csl_tuple_shift_constant(t, x) = (csl_shift!(t[1]); t[1][2] * x[1])
csl_two_read(o, x) = csl_sum(csl_second(o), x) * o.s

# Two functions that call each other, one of which writes and the other reads.
@noinline csl_write_turn!(v, x, n) = n == 0 ? 0.0 : (csl_fill!(v, x); csl_read_turn!(v, x, n - 1))
@noinline csl_read_turn!(v, x, n) = n == 0 ? 0.0 : csl_sum(v, x) + csl_write_turn!(v, x, n - 1)
csl_turns(v, x) = csl_write_turn!(v, x, 3)
csl_read_turns(v, x) = csl_read_turn!(v, x, 3)
@noinline csl_one(v, n) = n == 0 ? v : csl_other(v, n - 1)
@noinline csl_other(v, n) = n == 0 ? v : csl_one(v, n - 1)
csl_turns_returned(v, x) = (w = csl_one(v, 3); csl_fill!(w, x); csl_sum(v, x))
csl_turns_unwritten(v, x) = csl_sum(csl_other(v, 3), x)

csl_tuple() = ([0.5, 0.25, 0.125], csl_matrix())
csl_two() = CslTwo([0.5, 0.25, 0.125], 1.5, [0.75, 0.375, 0.25])
csl_vector() = [0.5, 0.25, 0.125]
csl_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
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
            (csl_flipped, csl_matrix), (csl_read_flipped, csl_matrix),
            (csl_listed, csl_matrix), (csl_listed_given, csl_matrix),
            (csl_first_round, csl_matrix), (csl_read_then_fill, csl_matrix), (csl_read_then_fill_many, csl_matrix),
            (csl_from_pushed_active, csl_matrix), (csl_from_pushed_first_active, csl_matrix),
            (csl_tuple_shifted, csl_tuple), (csl_tuple_moved, csl_tuple), (csl_tuple_viewed, csl_tuple),
            (csl_two_returned, csl_two), (csl_two_filled, csl_two),
            (csl_turns, csl_vector), (csl_read_turns, csl_vector), (csl_turns_returned, csl_vector),
        )
        @test_throws SilentLossError csl_reverse(f, make, x)
        @test_throws SilentLossError csl_forward(f, make, x)
        @test_throws SilentLossError csl_batched(f, make, x)
        @test_throws SilentLossError csl_batched_forward(f, make, x)
    end

    # On Julia 1.10 the check cannot tell the header that `vec` makes from the array and raises.
    rounds = VERSION < v"1.11-" ? () : (
            (csl_own_place, csl_matrix), (csl_own_place_many, csl_matrix), (csl_counted_place, csl_matrix),
            (csl_filled_each, csl_matrix), (csl_filled_by_loop, csl_matrix),
        )
    @testset "$f keeps differentiating" for (f, make) in (
            (csl_scaled, csl_vector), (csl_scaled_other, csl_vector), (csl_moved_first, csl_vector),
            (csl_moved_unread, csl_vector),
            (csl_put_unread, csl_buffers), (csl_put_constant, csl_buffers), (csl_put_length, csl_buffers),
            (csl_flipped_unread, csl_matrix), (csl_flipped_constant, csl_matrix), (csl_flipped_own, csl_matrix),
            (csl_listed_unread, csl_matrix), (csl_listed_constant, csl_matrix), rounds...,
            (csl_from_pushed, csl_matrix), (csl_from_pushed_first, csl_matrix), (csl_from_inserted, csl_matrix),
            (csl_from_popped_first, csl_matrix), (csl_from_deleted, csl_matrix), (csl_from_copied_list, csl_matrix),
            (csl_tuple_shift_unread, csl_tuple), (csl_tuple_shift_constant, csl_tuple), (csl_two_read, csl_two),
            (csl_turns_unwritten, csl_vector),
        )
        expected = csl_difference(f, make, x)
        @test csl_reverse(f, make, x) ≈ expected rtol = 1.0e-6
        @test csl_forward(f, make, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), csl_batched(f, make, x))
        @test all(≈(sum(expected); rtol = 1.0e-6), csl_batched_forward(f, make, x))
    end
end
