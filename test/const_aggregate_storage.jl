using Enzyme, LinearAlgebra, Test

# An array in a `Const` tuple or callable object that the function uses as temporary storage
# for differentiated values. Reverse and Forward returned a derivative without the part that
# went through the array. An array passed on its own raises (`const_argument_storage.jl`).

const AggregateStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline cgs_fill!(a, x) = (
    for i in eachindex(x)
        a[i] = 3 * x[i]
    end; nothing
)
@noinline cgs_sum(a) = sum(abs2, a)
@noinline cgs_fill_sum!(a, x) = (cgs_fill!(a, x); cgs_sum(a))
@noinline cgs_inner!(t, x) = (cgs_fill!(t[1], x); cgs_sum(t[1]))

# Written and read: here, by helpers, inside one helper, through `vec`, `mul!` and a broadcast.
cgs_here(t, x) = (a = t[1]; a[1] = x[1]^2; a[2] = x[2]; sum(abs2, a))
cgs_helpers(t, x) = (cgs_fill!(t[1], x); cgs_sum(t[1]))
cgs_inside(t, x) = cgs_fill_sum!(t[1], x)
cgs_passed(t, x) = 2 * cgs_inner!(t, x)
cgs_vec(t, x) = (cgs_fill!(vec(t[1]), x); cgs_sum(t[1]))
cgs_broadcast(t, x) = (t[1] .= x .^ 2; cgs_sum(t[1]))
cgs_mul(t, x) = (mul!(t[1], t[2], x); cgs_sum(t[1]))

# Written through another header or a view of the matrix, which is not the first element.
@noinline cgs_flat(a) = vec(a)
cgs_vec_matrix(t, x) = (cgs_fill!(vec(t[2]), x); cgs_sum(t[2]))
cgs_reshape_matrix(t, x) = (cgs_fill!(reshape(t[2], 4), x); cgs_sum(t[2]))
cgs_view_matrix(t, x) = (cgs_fill!(view(t[2], :, 1), x); cgs_sum(t[2]))
cgs_helper_vec(t, x) = (cgs_fill!(cgs_flat(t[2]), x); cgs_sum(t[2]))
cgs_vec_twice(t, x) = (cgs_fill!(reshape(vec(t[2]), 2, 2), x); cgs_sum(t[2]))
@noinline cgs_pick(a, b) = length(a) > 100 ? b : a
cgs_picked(t, x) = (cgs_fill!(cgs_pick(t[2], t[2]), x); cgs_sum(t[2]))

# Right as they are: only read, only written, constant numbers written, written after the
# last read, written on a path not taken, or another buffer used instead.
cgs_read(t, x) = cgs_sum(t[1]) * x[1]
cgs_write(t, x) = (cgs_fill!(t[1], x); sum(abs2, x))
cgs_constant(t, x) = (fill!(t[1], 2.0); cgs_sum(t[1]) * x[1])
cgs_after(t, x) = (s = cgs_sum(t[1]) * x[1]; cgs_fill!(t[1], x); s)
@noinline cgs_rare!(a, x) = (abs(x[1]) > 1.0e300 && (a[1] = x[1]); sum(a))
cgs_not_taken(t, x) = cgs_rare!(t[1], x) * x[1] + cgs_rare!(t[1], x) * x[2]
function cgs_other(t, x)
    a = length(t[1]) == length(x) + 1 ? t[1] : similar(x)
    cgs_fill!(a, x)
    return cgs_sum(a)
end
cgs_view_unread(t, x) = (cgs_fill!(view(t[2], :, 1), x); sum(abs2, x))
cgs_choice(t, x) = length(t[2]) == length(x) ? t[2] : x * x'
cgs_other_vec(t, x) = (a = cgs_choice(t, x); cgs_fill!(vec(a), x); cgs_sum(a))
cgs_other_view(t, x) = (a = cgs_choice(t, x); cgs_fill!(view(a, :, 1), x); cgs_sum(a))
@noinline cgs_own_vec(t, x) = vec(cgs_choice(t, x))
@noinline cgs_own_view(t, x) = view(cgs_choice(t, x), :, 1)
cgs_other_own_vec(t, x) = (v = cgs_own_vec(t, x); cgs_fill!(v, x); cgs_sum(v))
cgs_other_own_view(t, x) = (v = cgs_own_view(t, x); cgs_fill!(v, x); cgs_sum(v))
@noinline cgs_scale!(a, v, x) = (
    for i in eachindex(x)
        a[i] = v[i] * x[i]
    end; nothing
)
function cgs_view_read(t, x)
    a = length(t[1]) == length(x) + 1 ? t[1] : similar(x)
    cgs_scale!(a, view(t[2], :, 1), x)
    return cgs_sum(a)
end
cgs_picked_other(t, x) = (a = cgs_pick(x * x', t[2]); cgs_fill!(a, x); cgs_sum(a))

struct AggregateHolder{F, T}
    f::F
    t::T
end
(h::AggregateHolder)(x) = h.f(h.t, x)

const CGS_X = [0.3, 0.7]
cgs_data() = ([1.0, 2.0], [1.0 2.0; 3.0 4.0], 1)

function cgs_difference(f, x)
    g = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        g[i] = (f(cgs_data(), up) - f(cgs_data(), down)) / 2.0e-6
    end
    return g
end
cgs_direction(i) = Float64[j == i for j in eachindex(CGS_X)]
cgs_reverse(f, t) = (dx = zero(CGS_X); autodiff(Reverse, f, Active, Const(t), Duplicated(copy(CGS_X), dx)); dx)
cgs_forward(f, t) = [only(autodiff(Forward, f, Const(t), Duplicated(copy(CGS_X), cgs_direction(i)))) for i in 1:2]
function cgs_batched(f, t)
    dx = (zero(CGS_X), zero(CGS_X))
    autodiff(Reverse, f, Active, Const(t), BatchDuplicated(copy(CGS_X), dx))
    @test dx[1] == dx[2]
    return dx[1]
end
function cgs_held_reverse(f, t)
    dx = zero(CGS_X)
    autodiff(Reverse, Const(AggregateHolder(f, t)), Active, Duplicated(copy(CGS_X), dx))
    return dx
end
cgs_held_forward(f, t) =
    [only(autodiff(Forward, Const(AggregateHolder(f, t)), Duplicated(copy(CGS_X), cgs_direction(i)))) for i in 1:2]
const CGS_MODES = (cgs_reverse, cgs_forward, cgs_batched, cgs_held_reverse, cgs_held_forward)

# A helper returns a header around a header, or a view.
@noinline cgs_twice(a) = reshape(vec(a), 2, 2)
cgs_helper_twice(t, x) = (cgs_fill!(cgs_twice(t[2]), x); cgs_sum(t[2]))
@noinline cgs_first_column(a) = view(a, :, 1)
cgs_helper_view(t, x) = (cgs_fill!(cgs_first_column(t[2]), x); cgs_sum(t[2]))

@testset "Temporary storage in a Const tuple or object: $f, $mode" for f in (
            cgs_here, cgs_helpers, cgs_inside, cgs_passed, cgs_vec, cgs_broadcast, cgs_mul,
            cgs_vec_matrix, cgs_reshape_matrix, cgs_view_matrix, cgs_helper_vec, cgs_picked,
            cgs_vec_twice, cgs_helper_twice, cgs_helper_view,
        ), mode in CGS_MODES
    @test_throws AggregateStorageError mode(f, cgs_data())
end

@testset "Other uses of an array in a Const tuple or object: $f, $mode" for f in (
            cgs_read, cgs_write, cgs_constant, cgs_after, cgs_not_taken, cgs_other,
            cgs_view_unread, cgs_other_vec, cgs_other_view, cgs_picked_other,
            cgs_other_own_vec, cgs_other_own_view, cgs_view_read,
        ), mode in CGS_MODES
    @test mode(f, cgs_data()) ≈ cgs_difference(f, CGS_X) rtol = 1.0e-6
end

# An object that holds a number beside the array, given to a helper that returns a view of the
# array, or of an array that the helper makes. From Julia 1.13 on, the helper gets a second block
# of memory for what the view refers to.
struct AggregateNumbered
    s::Float64
    data::Matrix{Float64}
end
struct AggregateJob
    out::Matrix{Float64}
    n::Int
end
cgs_numbered() = AggregateNumbered(1.0, [1.0 2.0; 3.0 4.0])
@noinline cgs_column(b) = view(b.data, :, 1)
@noinline cgs_column_or_own(b, x) = view(length(b.data) == length(x) ? b.data : x * x', :, 1)
@noinline cgs_two_rows(a) = view(a, [1, 2], 1)
@noinline cgs_put_job!(j, x) = (cgs_fill!(j.out, x); nothing)
cgs_numbered_lost(b, x) = (cgs_fill!(cgs_column(b), x); cgs_sum(b.data))
cgs_numbered_read(b, x) = cgs_sum(cgs_column(b)) * x[1]
cgs_numbered_own(b, x) = (v = cgs_column_or_own(b, x); cgs_fill!(v, x); cgs_sum(v))
# Reading the original matrix instead of the view used to give a silent zero
# when the helper selected that matrix. A new matrix leaves the original alone.
cgs_view_then_data(b, x) = (v = cgs_column_or_own(b, x); cgs_fill!(v, x); cgs_sum(b.data))
cgs_view_then_matrix(t, x) = (v = cgs_own_view(t, x); cgs_fill!(v, x); cgs_sum(t[2]))
@noinline cgs_fill_column!(b, x) = (cgs_fill!(cgs_column_or_own(b, x), x); nothing)
cgs_view_in_helper(b, x) = (cgs_fill_column!(b, x); cgs_sum(b.data))
cgs_column_unread(b, x) = (cgs_fill_column!(b, x); sum(abs2, x))
# Even with a fresh view, the same writer can reach the original matrix
# through a different argument.
@noinline cgs_other_matrix(b, x) = length(b.data) == length(x) ? x * x' : b.data
@noinline cgs_fill_pair!(v, a, x) = (cgs_fill!(v, x); cgs_fill!(a, x); nothing)
@noinline cgs_fill_both!(b, x) = cgs_fill_pair!(cgs_column_or_own(b, x), cgs_other_matrix(b, x), x)
cgs_other_writer(b, x) = (cgs_fill_both!(b, x); cgs_sum(b.data))
# The helper returns the matrix itself or a new one, and the caller has the matrix in an object
# or directly.
@noinline cgs_fill_other!(b, x) = (cgs_fill!(cgs_other_matrix(b, x), x); nothing)
cgs_other_in_helper(b, x) = (cgs_fill_other!(b, x); cgs_sum(b.data))
@noinline cgs_same_or_new(a, x) = length(a) == length(x) ? x * x' : a
@noinline cgs_column_or_new(a, x) = view(length(a) == length(x) ? x * x' : a, :, 1)
@noinline cgs_fill_same!(a, x) = (cgs_fill!(cgs_same_or_new(a, x), x); nothing)
@noinline cgs_fill_same_column!(a, x) = (cgs_fill!(cgs_column_or_new(a, x), x); nothing)
@noinline cgs_fill_second!(a, x) = cgs_fill_pair!(x * x', cgs_same_or_new(a, x), x)
cgs_direct_same(a, x) = (cgs_fill_same!(a, x); cgs_sum(a))
cgs_direct_column(a, x) = (cgs_fill_same_column!(a, x); cgs_sum(a))
cgs_direct_second(a, x) = (cgs_fill_second!(a, x); cgs_sum(a))
cgs_index_lost(t, x) = (cgs_fill!(cgs_two_rows(t[2]), x); cgs_sum(t[2]))
cgs_job_lost(t, x) = (cgs_put_job!(AggregateJob(t[2], 3), x); cgs_sum(t[2]))

@testset "A helper returns a view of an array in an object: $mode" for mode in CGS_MODES
    @test_throws AggregateStorageError mode(cgs_numbered_lost, cgs_numbered())
    # Before Julia 1.13 this loses the derivative without an error.
    VERSION >= v"1.13-" && @test_throws AggregateStorageError mode(cgs_index_lost, cgs_data())
    @test_throws AggregateStorageError mode(cgs_job_lost, cgs_data())
    @test mode(cgs_numbered_read, cgs_numbered()) ≈ [1.0^2 + 3.0^2, 0.0] rtol = 1.0e-6
    # The sum of the squares of `3 .* x`.
    @test mode(cgs_numbered_own, cgs_numbered()) ≈ 18 .* CGS_X rtol = 1.0e-6
    # With a matching size, the same helpers return a view of the constant matrix.
    @test_throws AggregateStorageError mode(cgs_numbered_own, AggregateNumbered(1.0, ones(2, 1)))
    @test_throws AggregateStorageError mode(cgs_other_own_view, (ones(2), ones(2, 1), 1))
    @test_throws AggregateStorageError mode(cgs_view_then_data, AggregateNumbered(1.0, ones(2, 1)))
    @test_throws AggregateStorageError mode(cgs_view_then_matrix, (ones(2), ones(2, 1), 1))
    @test_throws AggregateStorageError mode(cgs_view_in_helper, AggregateNumbered(1.0, ones(2, 1)))
    @test mode(cgs_view_then_data, cgs_numbered()) == zero(CGS_X)
    @test mode(cgs_view_then_matrix, cgs_data()) == zero(CGS_X)
    @test mode(cgs_view_in_helper, cgs_numbered()) == zero(CGS_X)
    @test mode(cgs_column_unread, AggregateNumbered(1.0, ones(2, 1))) ≈ 2 .* CGS_X
    @test_throws AggregateStorageError mode(cgs_other_writer, cgs_numbered())
    @test_throws AggregateStorageError mode(cgs_other_in_helper, cgs_numbered())
    @test mode(cgs_other_in_helper, AggregateNumbered(1.0, ones(2, 1))) == zero(CGS_X)
    @testset "$f" for f in (cgs_direct_same, cgs_direct_column, cgs_direct_second)
        @test_throws AggregateStorageError mode(f, ones(2, 2))
        # A matrix that is an argument of the differentiated function itself is refused before
        # it is known which one the helper returns.
        if mode in (cgs_held_reverse, cgs_held_forward)
            @test mode(f, ones(2, 1)) == zero(CGS_X)
        end
    end
end

# Reverse compiles the derivative of a `@noinline` function once for all its callers. The write
# is one call further down, and only one of the two callers reads the array. Either may come first.
@noinline cgs_outer!(a, x) = (cgs_fill!(a, x); nothing)
@noinline cgs_outer_two!(a, x) = (cgs_fill!(a, x); nothing)
cgs_unread_first(t, x) = (cgs_outer!(t[1], x); cgs_sum(t[2]) * x[1])
cgs_reread_second(t, x) = (cgs_outer!(t[1], x); cgs_sum(t[1]))
cgs_reread_first(t, x) = (cgs_outer_two!(t[1], x); cgs_sum(t[1]))
cgs_unread_second(t, x) = (cgs_outer_two!(t[1], x); cgs_sum(t[2]) * x[1])

@testset "One caller of a function reads the array, another does not: $mode" for mode in CGS_MODES
    @test mode(cgs_unread_first, cgs_data()) ≈ cgs_difference(cgs_unread_first, CGS_X) rtol = 1.0e-6
    @test_throws AggregateStorageError mode(cgs_reread_second, cgs_data())
    @test_throws AggregateStorageError mode(cgs_reread_first, cgs_data())
    @test mode(cgs_unread_second, cgs_data()) ≈ cgs_difference(cgs_unread_second, CGS_X) rtol = 1.0e-6
end

@testset "The error comes before the write, and Duplicated gives the derivative" begin
    t = cgs_data()
    err = try
        cgs_reverse(cgs_helpers, t)
        nothing
    catch e
        e
    end
    @test err isa AggregateStorageError
    @test t[1] == [1.0, 2.0]
    @test occursin("temporary storage", sprint(showerror, err))
    dx = zero(CGS_X)
    dt = Enzyme.make_zero(t)
    autodiff(Reverse, cgs_helpers, Active, Duplicated(t, dt), Duplicated(copy(CGS_X), dx))
    @test dx ≈ cgs_difference(cgs_helpers, CGS_X) rtol = 1.0e-6
end

# More arrays than the check records places: only the last one is written, and only the others
# are read. Then the last one is read too.
cgs_many() = ntuple(i -> [1.0i, 2.0], 41)
@eval cgs_many_read(t, x) = (cgs_fill!(t[41], x); s = 0.0; $((:(s += t[$i][1] * x[1]) for i in 1:40)...); s)
@eval cgs_many_lost(t, x) = (cgs_fill!(t[41], x); s = 0.0; $((:(s += t[$i][1] * x[1]) for i in 1:41)...); s)
@testset "Many arrays in a Const tuple: $mode" for mode in CGS_MODES
    @test mode(cgs_many_read, cgs_many()) ≈ [820, 0]
    @test_throws AggregateStorageError mode(cgs_many_lost, cgs_many())
end

# Two buffers that change places in a mutable object, as a solver swaps them. libEnzyme takes the
# object for active, but no derivative is lost while only constant numbers are in the buffers.
mutable struct AggregateWork{A}
    a::A
    b::A
end
@noinline cgs_smooth!(w) = (
    for i in 2:(length(w.a) - 1)
        w.b[i] = w.a[i - 1] + w.a[i + 1]
    end; nothing
)
cgs_exchange!(w) = (b = w.b; w.b = w.a; w.a = b; nothing)
@noinline cgs_dot(a, x) = (
    s = 0.0; for i in eachindex(a)
        s += a[i] * x[1]
    end; s
)
function cgs_swap(t, x)
    w = AggregateWork(t[1], t[2])
    for _ in 1:3
        cgs_smooth!(w)
        cgs_exchange!(w)
    end
    return sum(w.a) * x[1]
end
function cgs_swap_read(t, x)
    w = AggregateWork(t[1], t[2])
    for _ in 1:3
        cgs_smooth!(w)
        cgs_exchange!(w)
    end
    return cgs_dot(w.a, x)
end
function cgs_swap_rounds(t, x)
    w = AggregateWork(t[1], t[2])
    for _ in eachindex(x)
        cgs_smooth!(w)
        cgs_exchange!(w)
    end
    return cgs_dot(w.a, x)
end
# A function returns an array of its own, and not the buffer.
@noinline function cgs_times(a, x)
    y = similar(a)
    for i in eachindex(a)
        y[i] = a[i] * x[1]
    end
    return y
end
function cgs_swap_times(t, x)
    w = AggregateWork(t[1], t[2])
    s = 0.0
    for _ in 1:3
        cgs_smooth!(w)
        cgs_exchange!(w)
        s += sum(cgs_times(w.a, x))
    end
    return s
end
# Differentiated numbers that one buffer hands on to the other.
function cgs_swap_filled(t, x)
    w = AggregateWork(t[1], t[2])
    t[1] .= x[1]
    for _ in 1:3
        cgs_smooth!(w)
        cgs_exchange!(w)
    end
    return cgs_dot(t[1], x) + cgs_dot(t[2], x)
end
function cgs_swap_set(t, x)
    w = AggregateWork(t[1], t[2])
    for _ in eachindex(x)
        w.a[1] = x[1]
        cgs_smooth!(w)
        cgs_exchange!(w)
    end
    return cgs_dot(t[1], x) + cgs_dot(t[2], x)
end
@testset "Buffers that change places: $mode" for mode in CGS_MODES
    data = (ones(5), ones(5), 1)
    for f in (cgs_swap, cgs_swap_read, cgs_swap_rounds, cgs_swap_times)
        @test mode(f, deepcopy(data)) ≈ [f(deepcopy(data), CGS_X) / CGS_X[1], 0]
    end
    for f in (cgs_swap_filled, cgs_swap_set)
        @test_throws AggregateStorageError mode(f, deepcopy(data))
    end
end

# libEnzyme takes the object for active because a function changes it. Differentiated numbers get
# into the first buffer without the object, and a function that only gets the object hands them on.
mutable struct AggregateCounted
    a::Vector{Float64}
    b::Vector{Float64}
    n::Int
end
mutable struct AggregateInner
    buffer::Vector{Float64}
end
mutable struct AggregateOuter
    a::Vector{Float64}
    inner::AggregateInner
    n::Int
end
@noinline cgs_count!(w) = (w.n += 1; nothing)
@noinline cgs_copy_first!(w) = (
    for i in eachindex(w.b)
        w.b[i] = w.a[i]
    end; nothing
)
@noinline cgs_put!(v, x) = (v .= x[1]; nothing)
function cgs_through_view(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    cgs_put!(view(w.a, 1:2), x)
    cgs_copy_first!(w)
    return sum(t[2])
end
@noinline cgs_swap_inner!(inner, x) = (inner.buffer = x; nothing)
@noinline cgs_take_inner!(w) = (w.a[1] = w.inner.buffer[1]; nothing)
function cgs_through_field(t, x)
    w = AggregateOuter(t[1], t[2], 0)
    cgs_count!(w)
    cgs_swap_inner!(w.inner, x)
    cgs_take_inner!(w)
    return t[1][1]
end
# Which function runs is only known when it does.
const CGS_SETTERS = Any[(a, x) -> (a[1] = x[1]; nothing)]
@noinline cgs_set_unknown!(a, x) = (CGS_SETTERS[1](a, x); nothing)
function cgs_through_unknown(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    cgs_set_unknown!(w.a, x)
    cgs_copy_first!(w)
    return sum(t[2])
end
function cgs_through_inner(t, x)
    w = AggregateOuter(t[1], t[2], 0)
    cgs_count!(w)
    cgs_swap_inner!(t[2], x)
    cgs_take_inner!(w)
    return t[1][1]
end
# A function returns the buffer it gets or the input.
@noinline cgs_newer(a, x) = length(a) > 1 ? x : a
function cgs_through_result(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    w.a = cgs_newer(w.a, x)
    cgs_copy_first!(w)
    return sum(t[2])
end
# A buffer replaced by a new one, made from constant numbers or from the input.
@noinline cgs_scaled(a, x) = (
    y = similar(a); for i in eachindex(a)
        y[i] = a[i] * x[1]
    end; y
)
@noinline cgs_doubled(a) = (
    y = similar(a); for i in eachindex(a)
        y[i] = 2 * a[i]
    end; y
)
function cgs_through_new(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    w.a = cgs_scaled(w.a, x)
    cgs_copy_first!(w)
    return sum(t[2])
end
function cgs_through_filled(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    y = cgs_doubled(w.a)
    cgs_put!(y, x)
    w.a = y
    cgs_copy_first!(w)
    return sum(t[2])
end
function cgs_constant_new(t, x)
    w = AggregateCounted(t[1], t[2], 0)
    cgs_count!(w)
    w.a = cgs_doubled(w.a)
    cgs_copy_first!(w)
    return sum(t[2]) * x[1]
end
@testset "Constant numbers in a new buffer: $mode" for mode in CGS_MODES
    @test mode(cgs_constant_new, (ones(2), ones(2))) ≈ [4, 0]
end
@testset "Numbers handed on in an object of Const buffers: $f, $mode" for (f, data) in (
            (cgs_through_view, () -> (ones(3), ones(3))), (cgs_through_unknown, () -> (ones(3), ones(3))),
            (cgs_through_field, () -> (ones(2), AggregateInner(ones(2)))),
            (cgs_through_inner, () -> (ones(2), AggregateInner(ones(2)))),
            (cgs_through_result, () -> (ones(2), ones(2))),
            (cgs_through_new, () -> (ones(2), ones(2))), (cgs_through_filled, () -> (ones(2), ones(2))),
        ), mode in CGS_MODES
    @test_throws AggregateStorageError mode(f, data())
end

# Julia passes the array on beside a differentiated number in one stack slot, at the offset
# the array has in the tuple. A store of the number into that slot is none into the array.
struct AggregatePair{A}
    a::A
    x::Float64
end
@noinline cgs_pair(p) = sum(abs2, p.a) * p.x
cgs_beside(t, x) = cgs_pair(AggregatePair(t[1], x[1])) + cgs_pair(AggregatePair(t[1], x[2]^2))

@testset "Array passed on beside a differentiated number: $mode" for mode in CGS_MODES
    @test mode(cgs_beside, cgs_data()) ≈ cgs_difference(cgs_beside, CGS_X) rtol = 1.0e-6
end

# A helper that stores what nothing reads in one call, and constant data in another.
@noinline cgs_through!(a, x) = cgs_fill!(a, x)
cgs_unread(t, x) = (cgs_through!(t[1], x); cgs_through!(t[2], t[3]); cgs_sum(t[2]) * sum(abs2, x))
cgs_unread_copy(t, x) = (t[1] .= x; t[2] .= t[3]; cgs_sum(t[2]) * sum(abs2, x))
cgs_unread_other(t, x) = (cgs_through!(t[1], x); cgs_through!(t[2], t[3]); cgs_sum(t[1]) + cgs_sum(t[2]))
# Constant data first, then what depends on `x`, into the same array.
cgs_refilled(t, x) = (cgs_through!(t[1], t[3]); cgs_through!(t[1], x); cgs_sum(t[1]))
cgs_refilled_copy(t, x) = (copyto!(t[1], t[3]); copyto!(t[1], x); cgs_sum(t[1]))
cgs_refilled_unread(t, x) = (cgs_through!(t[1], t[3]); s = cgs_sum(t[1]); cgs_through!(t[1], x); s * sum(abs2, x))

@testset "Helper that also stores what nothing reads: $mode" for mode in CGS_MODES
    @test mode(cgs_unread, (ones(2), ones(2), ones(2))) ≈ 36 * CGS_X
    @test mode(cgs_unread_copy, (ones(2), ones(2), ones(2))) ≈ 4 * CGS_X
    @test mode(cgs_refilled_unread, (ones(2), ones(2), ones(2))) ≈ 36 * CGS_X
    for f in (cgs_unread_other, cgs_refilled, cgs_refilled_copy)
        @test_throws AggregateStorageError mode(f, (ones(2), ones(2), ones(2)))
    end
end

# What a function with a custom rule returns has the shadow its rule gives it. Numbers stored
# into it are lost only if they are read some other way, or the other way around.
struct AggregateCache
    a::Vector{Float64}
    b::Vector{Float64}
end
cgs_buffer(c::AggregateCache) = c.a
# A copy, which nothing written into it changes the array through.
cgs_copied(c::AggregateCache) = copy(c.a)
# Writes constant numbers into the array itself.
cgs_reset!(c::AggregateCache) = fill!(c.a, 1.0)
# One of the two arrays.
cgs_picked(c::AggregateCache) = length(c.a) == 2 ? c.a : c.b
const CgsRuled = Union{typeof(cgs_buffer), typeof(cgs_copied), typeof(cgs_reset!), typeof(cgs_picked)}
cgs_buffer_shadow(config, a) = Enzyme.EnzymeRules.width(config) == 1 ? zero(a) :
    map(zero, ntuple(Returns(a), Val(Enzyme.EnzymeRules.width(config))))
function Enzyme.EnzymeRules.forward(
        config::Enzyme.EnzymeRules.FwdConfig, f::Const{<:CgsRuled}, ::Type{<:Annotation},
        c::Const{AggregateCache},
    )
    primal = f.val(c.val)
    shadow = cgs_buffer_shadow(config, primal)
    Enzyme.EnzymeRules.needs_shadow(config) || return Enzyme.EnzymeRules.needs_primal(config) ? primal : nothing
    Enzyme.EnzymeRules.needs_primal(config) || return shadow
    return Enzyme.EnzymeRules.width(config) == 1 ? Duplicated(primal, shadow) : BatchDuplicated(primal, shadow)
end
function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig, f::Const{<:CgsRuled}, ::Type{<:Annotation},
        c::Const{AggregateCache},
    )
    returned = f.val(c.val)
    primal = Enzyme.EnzymeRules.needs_primal(config) ? returned : nothing
    shadow = Enzyme.EnzymeRules.needs_shadow(config) ? cgs_buffer_shadow(config, returned) : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end
Enzyme.EnzymeRules.reverse(
    ::Enzyme.EnzymeRules.RevConfig, ::Const{<:CgsRuled}, ::Type{<:Annotation}, tape,
    ::Const{AggregateCache},
) = (nothing,)

cgs_rule_same(c, x) = (a = cgs_buffer(c); cgs_fill!(a, x); cgs_sum(a) + sum(c.b))
function cgs_rule_loop(c, x)
    s = zero(eltype(x))
    for i in 1:2
        a = cgs_buffer(c)
        cgs_fill!(a, x)
        s += i * cgs_sum(a)
    end
    return s
end
@noinline cgs_rule_step!(c, x) = (a = cgs_buffer(c); cgs_fill!(a, x); cgs_sum(a))
cgs_rule_twice(c, x) = cgs_rule_step!(c, x) + 2 * cgs_rule_step!(c, x)
# The assignment copies its source if that may be the destination.
cgs_rule_assigned(c, x) = (y = zero(x); a = cgs_buffer(c); cgs_fill!(a, x); y .= a; sum(abs2, y))
# The array beside a buffer that the function made itself, a copy that the rule or a helper made, and
# an array that a rule only fills with constants.
cgs_rule_chosen(c, x) = (a = length(x) == 3 ? cgs_buffer(c) : similar(x); cgs_fill!(a, x); cgs_sum(a) + sum(c.a))
cgs_rule_copy(c, x) = (a = cgs_copied(c); cgs_fill!(a, x); cgs_sum(a) + sum(c.a))
@noinline cgs_copy(a) = copy(a)
cgs_rule_copy_after(c, x) = (a = cgs_copy(cgs_buffer(c)); cgs_fill!(a, x); cgs_sum(a) + sum(c.a))
cgs_rule_picked(c, x) = (a = cgs_picked(c); cgs_fill!(a, x); cgs_sum(a) + sum(c.b))
@noinline cgs_rule_late(c, x) = length(c.a) != length(x) ? c.b : cgs_buffer(c)
cgs_rule_behind(c, x) = (a = cgs_rule_late(c, x); cgs_fill!(a, x); cgs_sum(a) + sum(c.b))
cgs_rule_reset(c, x) = (cgs_reset!(c); a = similar(x); cgs_fill!(a, x); cgs_sum(a) * (sum(c.a) / 2))
cgs_rule_other(c, x) = (cgs_fill!(cgs_buffer(c), x); cgs_sum(c.a))
cgs_rule_other_assigned(c, x) = (y = zero(x); cgs_fill!(cgs_buffer(c), x); y .= c.a; sum(abs2, y))
@noinline cgs_rule_filled!(c, x) = (a = cgs_buffer(c); cgs_fill!(a, x); a)
cgs_rule_helper(c, x) = (cgs_rule_filled!(c, x); cgs_sum(c.a))
cgs_rule_both(c, x) = (cgs_fill!(cgs_buffer(c), x); s = cgs_sum(c.a); s * cgs_sum(cgs_buffer(c)))
cgs_rule_before(c, x) = (cgs_fill!(c.a, x); cgs_sum(cgs_buffer(c)))
# After a constant, and read by a function that is only known when this runs.
cgs_rule_refilled(c, x) = (a = cgs_buffer(c); c.a[1] = c.b[1]; a[1] = x[1]; c.a[1]^2)
cgs_rule_dynamic(c, x) = (cgs_fill!(cgs_buffer(c), x); Base.inferencebarrier(cgs_sum)(c.a)::Float64)

@testset "Buffer from a function with a custom rule: $mode" for mode in CGS_MODES
    # The sum of the squares of `3x`, once or once and twice.
    for (f, times) in (
            (cgs_rule_same, 1), (cgs_rule_assigned, 1), (cgs_rule_loop, 3), (cgs_rule_twice, 3),
            (cgs_rule_chosen, 1), (cgs_rule_copy, 1), (cgs_rule_copy_after, 1), (cgs_rule_reset, 1),
            (cgs_rule_picked, 1), (cgs_rule_behind, 1),
        )
        @test mode(f, AggregateCache(ones(2), ones(2))) ≈ 18 * times * CGS_X
    end
    # The same compiled functions can select b, or select a when it shares b's data.
    for f in (cgs_rule_picked, cgs_rule_behind)
        @test_throws AggregateStorageError mode(f, AggregateCache(ones(3), ones(2)))
        data = ones(2, 1)
        c = AggregateCache(vec(data), vec(data))
        @test c.a !== c.b && pointer(c.a) == pointer(c.b)
        @test_throws AggregateStorageError mode(f, c)
    end
    for f in (
            cgs_rule_other, cgs_rule_other_assigned, cgs_rule_both, cgs_rule_helper, cgs_rule_before,
            cgs_rule_refilled, cgs_rule_dynamic,
        )
        @test_throws AggregateStorageError mode(f, AggregateCache(ones(2), ones(2)))
    end
end

# A method with varargs has its arguments in one tuple. LLVM puts the fields of a Const record
# there one by one, at the offsets they have in the record, and the buffers follow them. They are
# not part of the record: writing into them loses no derivative.
@noinline cgs_weigh(w, v) = sum(w[1] .* v[1]) + sum(w[2] .* v[2])
@inline cgs_scaled!(a, v, s) = (
    for i in eachindex(a, v)
        a[i] = v[i] * s
    end; a
)
function cgs_beside(x, rest::Vararg{Any, 3})
    data, buffers, weights = rest
    a = cgs_scaled!(buffers[1][], data.a, x[1])
    b = cgs_scaled!(buffers[2][], data.b, x[2])
    return cgs_weigh(weights, (a, b))
end
# The second array of the record is the buffer.
function cgs_beside_lost(x, rest::Vararg{Any, 3})
    data, buffers, weights = rest
    a = cgs_scaled!(buffers[1][], data.a, x[1])
    b = cgs_scaled!(data.b, data.b, x[2])
    return cgs_weigh(weights, (a, b))
end
# The array of the record is taken from a tuple with a buffer at a position that is only known when
# the function runs. It is the buffer, and read directly.
@noinline cgs_taken(q, i) = q[i]
@noinline cgs_scale_into!(a, v, s) = (cgs_scaled!(a, v, s); nothing)
function cgs_beside_taken(x, rest::Vararg{Any, 3})
    data, buffers, weights = rest
    a = cgs_taken((data.a, buffers[1][]), length(x) - 1)
    cgs_scale_into!(a, weights[1], x[1])
    return sum(abs2, data.a)
end
# Everything in the tuple is constant, and an array of the record is the buffer.
function cgs_beside_constants(x, rest::Vararg{Any, 2})
    data, weights = rest
    a = data.a
    x1 = x[1]
    b = cgs_scaled!(data.b, data.b, x[2])
    return x1 * cgs_weigh(weights, (a, b))
end
# A helper that is not inlined gets the record in the tuple by reference.
@noinline cgs_fill_second!(d, s) = (fill!(d[2], 2 * s); nothing)
function cgs_beside_helper(x, rest::Vararg{Any, 2})
    data, weights = rest
    cgs_fill_second!(data, x[2])
    return x[1] * cgs_weigh(weights, data)
end
# The buffer is an array of the record at a position that is only known when the function runs,
# without other data beside the record, and with it.
@noinline cgs_fill_first!(p, s) = (p[1][1] = 2 * s; nothing)
@noinline cgs_firsts(p) = p[1][1] + p[2][1]
cgs_chosen_pair(x, d, k) = (cgs_fill_first!(d[k[]], x[1]); cgs_firsts(d[k[]]) * x[2])
@noinline cgs_set_chosen!(d, k, s) = (a = d[k]; a[1] = 2 * s; nothing)
@noinline cgs_get_chosen(d, k) = (d[k])[1]
function cgs_beside_chosen(x, rest::Vararg{Any, 2})
    data, k = rest
    cgs_set_chosen!(data[1], k[], x[1])
    return cgs_get_chosen(data[1], k[]) * x[2]
end
cgs_ones() = (ones(2), ones(2))
cgs_lost_programs() = (
    (cgs_beside_constants, (; a = [1.0, 2.0], b = [3.0, 4.0]), cgs_ones()),
    (cgs_beside_helper, ([1.0, 2.0], [3.0, 4.0]), cgs_ones()),
    (cgs_chosen_pair, (([1.0, 2.0], [3.0, 4.0]), ([5.0, 6.0], [7.0, 8.0])), Ref(2)),
    (cgs_beside_chosen, (([1.0, 2.0], [3.0, 4.0]), [1.0]), Ref(2)),
)
cgs_constants_reverse(f, args...) =
    autodiff(Reverse, f, Active, Duplicated(copy(CGS_X), zero(CGS_X)), map(Const, args)...)
cgs_constants_forward(f, args...) =
    autodiff(Forward, f, Duplicated(copy(CGS_X), cgs_direction(1)), map(Const, args)...)
struct AggregateBeside
    a::Vector{Float64}
    flag::Bool
    b::Vector{Float64}
end
cgs_two_buffers() = (Ref(zeros(3)), Ref(zeros(2)))
cgs_beside_arguments(data) =
    (Const(data), Duplicated(cgs_two_buffers(), cgs_two_buffers()), Const((ones(3), ones(2))))
cgs_beside_reverse(f, data) = (
    dx = zero(CGS_X);
    autodiff(Reverse, f, Active, Duplicated(copy(CGS_X), dx), cgs_beside_arguments(data)...);
    dx
)
cgs_beside_forward(f, data) = [
    only(autodiff(Forward, f, Duplicated(copy(CGS_X), cgs_direction(i)), cgs_beside_arguments(data)...)) for i in 1:2
]

@testset "Buffers beside a Const record in one tuple: $mode" for mode in (cgs_beside_reverse, cgs_beside_forward)
    for record in (
            (a, b) -> (; a, b), (a, b) -> (; a, b, n = 2), (a, b) -> (; a, h = 0.5, b),
            (a, b) -> AggregateBeside(a, true, b),
        )
        @test mode(cgs_beside, record([0.0, 1.0, 2.0], [0.5, -1.0])) ≈ [3.0, -0.5]
        @test_throws AggregateStorageError mode(cgs_beside_lost, record([0.0, 1.0, 2.0], [0.5, -1.0]))
        @test_throws AggregateStorageError mode(cgs_beside_taken, record([0.0, 1.0, 2.0], [0.5, -1.0]))
    end
end

@testset "The buffer is an array of a Const record: $mode, $f" for mode in (cgs_constants_reverse, cgs_constants_forward),
        (f, args...) in cgs_lost_programs()

    @test_throws AggregateStorageError mode(f, args...)
end
