using Enzyme, Test

# A `Const` array that the function writes differentiated values into through a view of another
# array header, as `vec` and `reshape` make one, or whose numbers a helper moves within the
# array. If the function reads them back, their derivative is lost, as with a direct write
# (`const_argument_storage.jl`), and there was no error.

const ViewStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline cvs_fill!(v, x) = (
    for i in eachindex(v)
        v[i] = 2 * x[mod1(i, length(x))]
    end; nothing
)
@noinline function cvs_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

# Written through a view of another header, and read back.
cvs_vec(a, x) = (cvs_fill!(view(vec(a), 1:2), x); cvs_sum(a, x))
cvs_reshape(a, x) = (cvs_fill!(view(reshape(a, 9), 2:4), x); cvs_sum(a, x))
cvs_view_of_view(a, x) = (cvs_fill!(view(view(vec(a), 1:6), 2:4), x); cvs_sum(a, x))
cvs_column(a, x) = (cvs_fill!(view(reshape(vec(a), 3, 3), :, 2), x); cvs_sum(a, x))
cvs_read_view(a, x) = (cvs_fill!(vec(a), x); cvs_sum(view(vec(a), 1:3), x))
@noinline cvs_helper!(a, x) = (cvs_fill!(view(vec(a), 1:2), x); nothing)
cvs_in_helper(a, x) = (cvs_helper!(a, x); cvs_sum(a, x))
function cvs_loop(a, x)
    s = 0.0
    for k in 1:2
        cvs_fill!(view(vec(a), k:(k + 1)), x)
        s += cvs_sum(a, x)
    end
    return s
end
# Each round makes a header, and reads what the rounds before it wrote through theirs.
function cvs_rounds(a, x)
    s = 0.0
    for k in eachindex(x)
        v = vec(a)
        v[k] = x[k]
        s += cvs_sum(v, x)
    end
    return s
end
function cvs_rounds_reshaped(a, x)
    s = 0.0
    for k in eachindex(x)
        v = reshape(vec(a), 3, 3)
        v[k] = x[k]
        s += cvs_sum(v, x)
    end
    return s
end
function cvs_rounds_viewed(a, x)
    s = 0.0
    for k in eachindex(x)
        v = vec(a)
        v[k] = x[k]
        s += cvs_sum(view(v, 1:3), x)
    end
    return s
end

# LLVM unrolls this loop. Each round adds to what the round before left, through another header.
function cvs_rounds_added(a, x)
    s = 0.0
    for k in 1:2
        v = vec(a)
        v[1] += x[k]
        s += cvs_sum(v, x)
    end
    return s
end
# Two headers made on one line, but not by one instruction in two rounds of a loop.
cvs_same_line(a, x) = (v = vec(a); v[1] += x[1]; w = vec(a); w[1] += x[2]; cvs_sum(w, x))
cvs_same_line_view(a, x) = (cvs_fill!(view(vec(a), 1:2), x); cvs_sum(view(vec(a), 1:2), x))

# A helper that gets nothing but the object moves a number that was stored there.
mutable struct CvsPair
    a::Float64
    b::Float64
end
@noinline cvs_shift!(v) = (v[2] = v[1]; nothing)
@noinline cvs_shift_inside!(v) = (cvs_shift!(v); nothing)
@noinline cvs_shift_beside!(v, y) = (cvs_shift!(v); v[3] = y; nothing)
@noinline cvs_move!(p) = (p.b = p.a; nothing)
mutable struct CvsCounter
    a::Float64
    b::Float64
    c::Float64
    n::Float64
end
@noinline cvs_step!(p) = (p.c = p.b; p.b = p.a; p.n += 1.0; nothing)
@noinline cvs_chain!(p) = (p.b = p.a; p.c = p.b; nothing)
@noinline cvs_copy!(to, from) = (to[1] = from[1]; nothing)
cvs_moved(v, x) = (v[1] = x[1]; cvs_shift!(v); v[2])
cvs_moved_inside(v, x) = (v[1] = x[1]; cvs_shift_inside!(v); v[2])
cvs_moved_beside(v, x) = (v[1] = x[1]; cvs_shift_beside!(v, x[2]); v[2])
cvs_moved_field(p, x) = (p.a = x[1]; cvs_move!(p); p.b)
cvs_moved_chain(p, x) = (p.a = x[1]; cvs_chain!(p); p.c)
cvs_moved_views(v, x) = (v[1] = x[1]; cvs_copy!(view(v, 2:3), view(v, 1:2)); v[2])

# Only read, only written, or read before the write: nothing is lost.
cvs_only_read(a, x) = cvs_sum(view(vec(a), 1:3), x)
cvs_only_read_reshape(a, x) = cvs_sum(view(reshape(a, 9), 2:4), x)
cvs_only_written(a, x) = (cvs_fill!(view(vec(a), 1:2), x); sum(abs2, x))
cvs_only_written_reshape(a, x) = (cvs_fill!(view(reshape(a, 9), 2:4), x); sum(abs2, x))
cvs_read_first(a, x) = (s = cvs_sum(view(vec(a), 1:3), x); cvs_fill!(view(vec(a), 1:2), x); s)
cvs_moved_constant(v, x) = (cvs_shift!(v); v[2] * x[1])
cvs_moved_early(v, x) = (s = v[2] * x[1]; cvs_shift!(v); v[1] = x[1]; s)
cvs_moved_unread(v, x) = (v[1] = x[1]; cvs_shift!(v); x[2]^2)
# The counter gets no number that was stored there.
cvs_counted(p, x) = (p.a = x[1]; cvs_step!(p); p.n * x[2])

# Written and read through one header or one view, which has one shadow.
cvs_one_header(a, x) = (v = vec(a); cvs_fill!(view(v, 1:2), x); cvs_sum(view(v, 1:3), x))
cvs_one_view(a, x) = (v = view(vec(a), 1:3); cvs_fill!(v, x); cvs_sum(v, x))
function cvs_round_header(a, x)
    s = 0.0
    for k in 1:2
        v = view(vec(a), k:(k + 1))
        cvs_fill!(v, x)
        s += cvs_sum(v, x)
    end
    return s
end
@noinline cvs_fill_part!(v, x) = (cvs_fill!(view(v, 1:2), x); nothing)
function cvs_round_helper(a, x)
    s = 0.0
    for _ in 1:2
        v = vec(a)
        cvs_fill_part!(v, x)
        s += cvs_sum(v, x)
    end
    return s
end
@noinline cvs_part(a, k) = view(vec(a), k:(k + 1))
function cvs_round_part(a, x)
    s = 0.0
    for k in 1:2
        v = cvs_part(a, k)
        cvs_fill!(v, x)
        s += cvs_sum(v, x)
    end
    return s
end
function cvs_round_view(a, x)
    s = 0.0
    for k in 1:2
        v = view(a, :, k)
        cvs_fill!(v, x)
        s += cvs_sum(v, x)
    end
    return s
end
cvs_header_itself(a, x) = (v = vec(a); cvs_fill!(view(v, 1:2), x); cvs_sum(v, x))
cvs_header_or_other(a, x) = (v = length(a) == length(x) ? vec(a) : similar(x); cvs_fill!(v, x); cvs_sum(v, x))

cvs_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
cvs_vector() = [0.5, 0.25, 0.125]
cvs_pair() = CvsPair(0.5, 0.25)
cvs_counter() = CvsCounter(0.5, 0.25, 0.125, 1.0)

function cvs_difference(f, make, x)
    h = 1.0e-6
    return map(eachindex(x)) do i
        d = [h * (j == i) for j in eachindex(x)]
        (f(make(), x .+ d) - f(make(), x .- d)) / 2h
    end
end
function cvs_reverse(f, make, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(make()), Duplicated(copy(x), dx))
    return dx
end
cvs_forward(f, make, x) = only(autodiff(Forward, f, Const(make()), Duplicated(copy(x), ones(length(x)))))
function cvs_batched(f, make, x)
    dxs = (zero(x), zero(x))
    autodiff(Reverse, f, Active, Const(make()), BatchDuplicated(copy(x), dxs))
    return dxs
end
cvs_batched_forward(f, make, x) =
    only(autodiff(Forward, f, Const(make()), BatchDuplicated(copy(x), (ones(length(x)), ones(length(x))))))

@noinline cvs_read_cost(a, x, dx) = (autodiff(Reverse, cvs_only_read, Active, Const(a), Duplicated(x, dx)); nothing)

@testset "Const arrays written through views of other headers" begin
    x = [0.3, 0.7, 1.1]

    @testset "$f raises" for (f, make) in (
            (cvs_vec, cvs_matrix), (cvs_reshape, cvs_matrix), (cvs_view_of_view, cvs_matrix),
            (cvs_column, cvs_matrix), (cvs_read_view, cvs_matrix), (cvs_in_helper, cvs_matrix),
            (cvs_loop, cvs_matrix), (cvs_rounds, cvs_matrix), (cvs_rounds_reshaped, cvs_matrix),
            (cvs_rounds_viewed, cvs_matrix), (cvs_rounds_added, cvs_matrix),
            (cvs_same_line, cvs_matrix), (cvs_same_line_view, cvs_matrix),
            (cvs_moved, cvs_vector), (cvs_moved_inside, cvs_vector), (cvs_moved_beside, cvs_vector),
            (cvs_moved_field, cvs_pair), (cvs_moved_chain, cvs_counter), (cvs_moved_views, cvs_vector),
        )
        @test_throws ViewStorageError cvs_reverse(f, make, x)
        @test_throws ViewStorageError cvs_forward(f, make, x)
        @test_throws ViewStorageError cvs_batched(f, make, x)
        @test_throws ViewStorageError cvs_batched_forward(f, make, x)
    end

    @testset "$f with Duplicated" for (f, make) in (
            (cvs_vec, cvs_matrix), (cvs_reshape, cvs_matrix), (cvs_moved, cvs_vector), (cvs_moved_field, cvs_pair),
        )
        dx = zero(x)
        a = make()
        autodiff(Reverse, f, Active, Duplicated(a, make_zero(a)), Duplicated(copy(x), dx))
        @test dx ≈ cvs_difference(f, make, x) rtol = 1.0e-6
    end

    # Written and read through one header or view that `vec` or `reshape` made. On Julia 1.10 the
    # check cannot tell these headers from the array and raises.
    one_header = VERSION < v"1.11-" ? () : (
            (cvs_one_header, cvs_matrix), (cvs_one_view, cvs_matrix), (cvs_header_itself, cvs_matrix),
            (cvs_header_or_other, cvs_matrix), (cvs_round_header, cvs_matrix),
            (cvs_round_helper, cvs_matrix), (cvs_round_part, cvs_matrix),
        )
    @testset "$f keeps differentiating" for (f, make) in (
            (cvs_only_read, cvs_matrix), (cvs_only_read_reshape, cvs_matrix), (cvs_only_written, cvs_matrix),
            (cvs_only_written_reshape, cvs_matrix), (cvs_read_first, cvs_matrix),
            (cvs_moved_constant, cvs_vector), (cvs_moved_early, cvs_vector), (cvs_moved_unread, cvs_vector),
            (cvs_counted, cvs_counter),
            (cvs_round_view, cvs_matrix), one_header...,
        )
        expected = cvs_difference(f, make, x)
        @test cvs_reverse(f, make, x) ≈ expected rtol = 1.0e-6
        @test cvs_forward(f, make, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), cvs_batched(f, make, x))
        @test all(≈(sum(expected); rtol = 1.0e-6), cvs_batched_forward(f, make, x))
    end

    @testset "An array that is only read through a view is not copied" begin
        a = [sin(i + j) for i in 1:100, j in 1:100]
        dx = zero(x)
        cvs_read_cost(a, x, dx)
        @test (@allocated cvs_read_cost(a, x, dx)) < sizeof(a) ÷ 10
    end
end
