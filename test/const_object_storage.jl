using Enzyme, Test

# A `Const` array in an object that also holds differentiated data. Enzyme gives the array a
# zero-filled shadow for that object alone. What the function writes into the array through the
# object keeps its derivative if it is read back through the same object. Read directly or
# through another object, the derivative was lost without an error.

const ObjectStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline cos_fill!(a, x) = (
    for i in eachindex(a)
        a[i] = 2 * x[mod1(i, length(x))]
    end; nothing
)
@noinline function cos_total(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

mutable struct ObjectStorage{A, X}
    a::A
    x::X
end
mutable struct ObjectStorageTwo{A, B, X}
    a::A
    b::B
    x::X
end

@noinline cos_write(h) = (cos_fill!(h.a, h.x); nothing)
@noinline cos_write_vec(h) = (cos_fill!(vec(h.a), h.x); nothing)
@noinline cos_read(h) = cos_total(h.a, h.x)
@noinline cos_write_ref(h) = (cos_fill!(h[][1], h[][2]); nothing)
@noinline cos_read_ref(h) = cos_total(h[][1], h[][2])
@noinline cos_inside_ref(h) = (cos_fill!(h[][1], h[][2]); cos_total(h[][1], h[][2]))

# Written through one object and read directly, or through another object.
cos_ref_after(a, x) = (cos_write_ref(Ref((a, x))); cos_total(a, x))
cos_ref_other(a, x) = (cos_write_ref(Ref((a, x))); cos_read_ref(Ref((a, x))))
cos_after(a, x) = (cos_write(ObjectStorage(a, x)); cos_total(a, x))
cos_other(a, x) = (cos_write(ObjectStorage(a, x)); cos_read(ObjectStorage(a, x)))
cos_vec_after(a, x) = (cos_write_vec(ObjectStorage(a, x)); cos_total(a, x))
cos_other_field(a, x) = (h = ObjectStorageTwo(a, a, x); cos_write(h); cos_total(h.b, x))
function cos_carried(a, x)
    s = 0.0
    for k in 1:3
        k > 1 && (s += cos_read(ObjectStorage(a, x)))
        cos_write(ObjectStorage(a, x))
    end
    return s
end
# The object is made by a function that this one calls, or filled in there.
@noinline cos_write_own(a, x) = cos_write(ObjectStorage(a, x))
cos_callee_after(a, x) = (cos_write_own(a, x); cos_total(a, x))
@noinline cos_made(a, x) = (h = ObjectStorage(a, x); cos_write(h); h)
cos_made_after(a, x) = (h = cos_made(a, x); cos_read(h) + cos_total(a, x))
@noinline cos_put!(h, a) = (h.a = a; nothing)
cos_put_after(a, x) = (h = ObjectStorage(zero(a), x); cos_put!(h, a); cos_write(h); cos_total(a, x))
@noinline cos_write_moved(t) = cos_write_ref(Ref(t))
cos_moved_after(a, x) = (cos_write_moved((a, x)); cos_total(a, x))

# Written and read through one object: these have the right gradient.
cos_ref_inside(a, x) = cos_inside_ref(Ref((a, x)))
cos_ref_same(a, x) = (h = Ref((a, x)); cos_write_ref(h); cos_read_ref(h))
cos_same(a, x) = (h = ObjectStorage(a, x); cos_write(h); cos_read(h))
cos_loop_same(a, x) = (
    h = Ref((a, x)); s = 0.0; for k in 1:3
        s += k * cos_inside_ref(h)
    end; s
)
@noinline cos_own_same(a, x) = cos_same(a, x)
cos_callee_same(a, x) = cos_own_same(a, x)
cos_made_same(a, x) = cos_read(cos_made(a, x))
@noinline cos_made_outer(a, x) = cos_made(a, x)
cos_made_twice(a, x) = cos_read(cos_made_outer(a, x))
cos_put_same(a, x) = (h = ObjectStorage(zero(a), x); cos_put!(h, a); cos_write(h); cos_read(h))
@noinline cos_inside_moved(t) = cos_inside_ref(Ref(t))
cos_moved_same(a, x) = cos_inside_moved((a, x))

# The object is inside another object, or the array is an element of a vector.
@noinline cos_write_nested(o) = (cos_write(o[]); nothing)
@noinline cos_write_deep(o) = (cos_write_nested(o[]); nothing)
@noinline cos_write_in_tuple(t) = (cos_write(t[1]); nothing)
@noinline cos_write_first(v, x) = (cos_fill!(v[1], x); nothing)
@noinline cos_write_second(v, x) = (cos_fill!(v[2], x); nothing)
@noinline cos_write_each(v, x) = (
    for m in v
        cos_fill!(m, x)
    end; nothing
)
cos_nested_after(a, x) = (cos_write_nested(Ref(ObjectStorage(a, x))); cos_total(a, x))
cos_deep_after(a, x) = (cos_write_deep(Ref(Ref(ObjectStorage(a, x)))); cos_total(a, x))
cos_in_tuple_after(a, x) = (cos_write_in_tuple((ObjectStorage(a, x), 1)); cos_total(a, x))
cos_vector_after(a, x) = (v = [a, x * x']; cos_write_first(v, x); cos_total(a, x) + sum(v[2]))
cos_vector_second(a, x) = (v = [x * x', a]; cos_write_second(v, x); cos_total(a, x) + sum(v[1]))
cos_vector_each(a, x) = (v = [a, x * x']; cos_write_each(v, x); cos_total(a, x) + sum(v[2]))
cos_nested_same(a, x) = (o = Ref(ObjectStorage(a, x)); cos_write_nested(o); cos_read(o[]))
cos_nested_inner(a, x) = (h = ObjectStorage(a, x); cos_write_nested(Ref(h)); cos_read(h))
cos_vector_same(a, x) = (v = [a, x * x']; cos_write_first(v, x); cos_total(v[1], x) + sum(v[2]))
cos_vector_other(a, x) = (v = [a, x * x']; cos_write_second(v, x); cos_total(a, x) + sum(v[2]))
function cos_nested_read(a, x)
    v = [a, x * x']
    return cos_read(Ref(ObjectStorage(a, x))[]) + cos_total(v[1], x) + sum(v[2]) + cos_total(a, x)
end

# Each round writes into the second array of a pair, and only the first one is `Const`.
@noinline cos_each_out!(v, x) = (
    for (m, out) in v, i in eachindex(out)
        out[i] = m[i] * x[1]
    end; nothing
)
function cos_each_other(a, x)
    b = similar(a); c = similar(a)
    cos_each_out!([(a, b), (a, c)], x)
    return sum(b) + sum(c)
end
function cos_each_out(a, x)
    b = copy(a); c = copy(a)
    cos_each_out!([(b, a), (c, a)], x)
    return cos_total(a, x)
end

# Which element or object it is, is only known when the function runs.
@noinline cos_total_each(v, x) = (
    s = 0.0; for m in v
        s += cos_total(m, x)
    end; s
)
@noinline cos_write_last(v, x) = (cos_fill!(v[end], x); nothing)
@noinline cos_total_at(v, i, x) = cos_total(v[i], x)
cos_place(x) = x[1] > 0 ? 2 : 1
cos_pick(a, x) = x[1] > 0 ? ObjectStorage(a, x) : ObjectStorage(a, 2x)
cos_each_later(a, x) = (v = [x * x', a]; cos_write_each(v, x); cos_total(a, x))
cos_put_at(a, x) = (v = [x * x', x * x']; v[cos_place(x)] = a; cos_write_last(v, x); cos_total(a, x))
cos_picked_after(a, x) = (h = cos_pick(a, x); cos_write(h); cos_total(a, x))
# One of two objects that both hold the array, or of which one does, also when it is put there later.
@noinline cos_read_b(h) = cos_total(h.b, h.x)
cos_pick_two(a, x) = x[1] > 0 ? ObjectStorageTwo(a, a, x) : ObjectStorageTwo(a, a, 2x)
cos_picked_field(a, x) = (h = cos_pick_two(a, x); cos_write(h); cos_read_b(h))
function cos_picked_replaced(a, x)
    h1 = ObjectStorageTwo(a, a, x)
    h = x[1] > 0 ? h1 : ObjectStorageTwo(a, a, 2x)
    cos_write(h)
    cos_put!(h1, a)
    return cos_read(h)
end
cos_pick_empty(a, x) = x[1] > 0 ? ObjectStorage(zero(a), x) : ObjectStorage(zero(a), 2x)
cos_picked_put(a, x) = (h = cos_pick_empty(a, x); cos_put!(h, a); cos_write(h); cos_total(a, x))
cos_picked_stored(a, x) = (h = cos_pick_empty(a, x); h.a = a; cos_write(h); cos_total(a, x))
cos_picked_put_same(a, x) = (h = cos_pick_empty(a, x); cos_put!(h, a); cos_write(h); cos_read(h))
function cos_picked_kept(a, x)
    h = ObjectStorage(a, x)
    cos_write(h)
    return cos_read(x[1] > 0 ? h : ObjectStorage(x * x', x))
end
# A function gets the array through two parameters.
@noinline cos_two_arrays(b, c, x) = (cos_write(ObjectStorage(b, x)); cos_total(c, x))
cos_passed_twice(a, x) = cos_two_arrays(a, a, x)
cos_passed_once(a, x) = cos_two_arrays(a, x * x', x)
cos_each_same(a, x) = (v = [x * x', a]; cos_write_each(v, x); cos_total_each(v, x))
cos_each_unread(a, x) = (v = [x * x', a]; cos_write_each(v, x); sum(abs2, x))
cos_each_read(a, x) = (v = [x * x', a]; cos_total_each(v, x) + cos_total_at(v, cos_place(x), x))
cos_put_at_same(a, x) =
    (v = [x * x', x * x']; v[cos_place(x)] = a; cos_write_last(v, x); cos_total_at(v, 2, x))
cos_picked_same(a, x) = (h = cos_pick(a, x); cos_write(h); cos_read(h))

# Reverse compiles the derivative of a `@noinline` function once for all its callers. Only
# some of them read the array another way, and either kind may come first.
@noinline cos_made_first(a, x) = (h = Ref((a, x)); cos_write_ref(h); h)
@noinline cos_made_second(a, x) = (h = Ref((a, x)); cos_write_ref(h); h)
cos_right_first(a, x) = cos_read_ref(cos_made_first(a, x))
cos_lost_second(a, x) = (cos_made_first(a, x); cos_total(a, x))
cos_lost_first(a, x) = (cos_made_second(a, x); cos_total(a, x))
cos_right_second(a, x) = cos_read_ref(cos_made_second(a, x))
@noinline cos_vector_made(a, x) = (v = [a, x * x']; cos_write_first(v, x); v)
cos_vector_right(a, x) = (v = cos_vector_made(a, x); cos_total(v[1], x) + sum(v[2]))
cos_vector_lost(a, x) = (v = cos_vector_made(a, x); cos_total(a, x) + sum(v[2]))

# Each round, or each call, has an object of its own, which the check cannot tell apart. These
# may raise although the derivative would be right.
cos_loop_inside(a, x) = (
    s = 0.0; for k in 1:3
        s += k * cos_inside_ref(Ref((a, x)))
    end; s
)
cos_callee_twice(a, x) = cos_own_same(a, x) + cos_own_same(a, x)

# No derivative goes through the array: only read, only written, read before the write, a
# neighbouring array written, or constant numbers written.
cos_only_read(a, x) = cos_read_ref(Ref((a, x))) + cos_total(a, x) + cos_read(ObjectStorage(a, x))
cos_only_written(a, x) = (cos_write(ObjectStorage(a, x)); sum(abs2, x))
function cos_read_before(a, x)
    s = cos_total(a, x) + cos_read(ObjectStorage(a, x))
    cos_write(ObjectStorage(a, x))
    return s + sum(abs2, x)
end
@noinline cos_read_then_write(a, x) = (s = cos_total(a, x); cos_write(ObjectStorage(a, x)); s)
cos_read_before_called(a, x) = cos_read_then_write(a, x)
@noinline cos_write_b(h) = (
    for i in eachindex(h.b)
        h.b[i] = h.a[i] * h.x[mod1(i, length(h.x))]
    end; nothing
)
cos_neighbour(a, x) = (h = ObjectStorageTwo(a, similar(a), x); cos_write_b(h); sum(abs2, h.b) + cos_total(a, x))
@noinline cos_clear(h) = (fill!(h.a, 0.5); nothing)
cos_constant(a, x) = (cos_clear(ObjectStorage(a, x)); cos_total(a, x))
# More places than the check records one by one.
@eval @noinline function cos_many(h, k)
    s = 0.0
    $((:(k > $i && (h.a[$(mod1(i, 9))] = h.x[$(mod1(i, 3))] * $i; s += h.a[$(mod1(i, 9))] * h.x[1])) for i in 1:40)...)
    return s
end
cos_many_places(a, x) = cos_many(ObjectStorage(a, x), 100)

# The array sits in a `Const` tuple or object itself.
mutable struct ObjectStorageHolder
    a::Matrix{Float64}
end
cos_from_tuple(t, x) = cos_ref_after(t[1], x)
cos_from_holder(t, x) = cos_ref_after(t.a, x)
cos_from_tuple_same(t, x) = cos_ref_same(t[1], x)
cos_from_holder_same(t, x) = cos_ref_same(t.a, x)

const COS_X = [0.3, 0.7, 1.1]
cos_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
cos_tuple() = (cos_matrix(), 1)
cos_holder() = ObjectStorageHolder(cos_matrix())
cos_direction(i) = Float64[j == i for j in eachindex(COS_X)]
cos_difference(f, data) = map(eachindex(COS_X)) do i
    h = 1.0e-5 .* cos_direction(i)
    return (f(data(), COS_X .+ h) - f(data(), COS_X .- h)) / 2.0e-5
end
# Each call gets data of its own, since some of the functions overwrite it.
cos_reverse(f, a) = (dx = zero(COS_X); autodiff(Reverse, f, Active, Const(a), Duplicated(copy(COS_X), dx)); dx)
cos_forward(f, a) =
    [only(autodiff(Forward, f, Const(deepcopy(a)), Duplicated(copy(COS_X), cos_direction(i)))) for i in 1:3]
cos_batched(f, a) =
    collect(values(only(autodiff(Forward, f, Const(a), BatchDuplicated(copy(COS_X), ntuple(cos_direction, 3))))))
const COS_MODES = (cos_reverse, cos_forward, cos_batched)

@testset "Const array written through one object and read another way: $f, $mode" for f in (
            cos_ref_after, cos_ref_other, cos_after, cos_other, cos_vec_after, cos_other_field, cos_carried,
            cos_callee_after, cos_made_after, cos_put_after, cos_moved_after, cos_nested_after,
            cos_deep_after, cos_in_tuple_after, cos_vector_after, cos_vector_second, cos_vector_each,
            cos_each_later, cos_put_at, cos_picked_after, cos_picked_field, cos_picked_replaced,
            cos_picked_put, cos_picked_stored, cos_passed_twice, cos_each_out,
        ), mode in COS_MODES
    @test_throws ObjectStorageError mode(f, cos_matrix())
end

@testset "Const array beside active data without a lost derivative: $f, $mode" for f in (
            cos_ref_inside, cos_ref_same, cos_same, cos_loop_same, cos_callee_same, cos_made_same,
            cos_made_twice, cos_put_same, cos_moved_same, cos_only_read, cos_only_written, cos_read_before,
            cos_read_before_called,
            cos_neighbour, cos_constant, cos_many_places, cos_nested_same, cos_nested_inner,
            cos_vector_same, cos_vector_other, cos_nested_read, cos_each_same, cos_each_unread,
            cos_each_read, cos_put_at_same, cos_picked_same, cos_picked_put_same, cos_picked_kept,
            cos_passed_once, cos_each_other,
        ), mode in COS_MODES
    @test mode(f, cos_matrix()) ≈ cos_difference(f, cos_matrix) rtol = 1.0e-6
end

@testset "One caller of a function loses the derivative, another does not: $mode" for mode in COS_MODES
    for (right, lost, right_first) in (
            (cos_right_first, cos_lost_second, true), (cos_right_second, cos_lost_first, false),
            (cos_vector_right, cos_vector_lost, true),
        )
        right_first && @test mode(right, cos_matrix()) ≈ cos_difference(right, cos_matrix) rtol = 1.0e-6
        @test_throws ObjectStorageError mode(lost, cos_matrix())
        right_first || @test mode(right, cos_matrix()) ≈ cos_difference(right, cos_matrix) rtol = 1.0e-6
    end
end

@testset "An object for each round or call raises or is right: $f, $mode" for f in (
            cos_loop_inside, cos_callee_twice,
        ), mode in COS_MODES
    derivative = try
        mode(f, cos_matrix())
    catch err
        err isa ObjectStorageError || rethrow()
        nothing
    end
    @test derivative === nothing || isapprox(derivative, cos_difference(f, cos_matrix); rtol = 1.0e-6)
end

@testset "Array of a Const tuple or object in another object: $mode" for mode in COS_MODES
    @test_throws ObjectStorageError mode(cos_from_tuple, cos_tuple())
    @test_throws ObjectStorageError mode(cos_from_holder, cos_holder())
    @test mode(cos_from_tuple_same, cos_tuple()) ≈ cos_difference(cos_from_tuple_same, cos_tuple) rtol = 1.0e-6
    @test mode(cos_from_holder_same, cos_holder()) ≈ cos_difference(cos_from_holder_same, cos_holder) rtol = 1.0e-6
end

# Each case with its own data, and whether the derivative is lost.
cos_check(mode, f, data, lost::Bool) = lost ? (@test_throws ObjectStorageError mode(f, data())) :
    (@test mode(f, data()) ≈ cos_difference(f, data) rtol = 1.0e-6)
cos_vector() = ones(3)

# An array beside other data in each element of a vector, which LLVM reads as fields of a struct.
@noinline cos_first_each(v) = (
    s = 0.0; for t in v
        s += t[1][1] * t[2][1]
    end; s
)
@noinline cos_put_second!(v, x) = (
    for t in v
        t[2][1] = x[1]
    end; nothing
)
cos_triple_read(a, x) = cos_first_each([(a, x, 1), (a, x, 2)])
cos_triple_lost(a, x) = (cos_put_second!([(x, a, 1), (x, a, 2)], x); a[1])
cos_triple_other(a, x) = (b = similar(a); cos_put_second!([(a, b, 1), (a, b, 2)], x); b[1] + a[1] * x[2])

# One function writes through the object, and another hands on what it wrote.
mutable struct ObjectBuffers
    a::Vector{Float64}
    b::Vector{Float64}
end
mutable struct ObjectNumbers
    f1::Float64
    f2::Float64
end
cos_buffers() = ObjectBuffers(ones(3), ones(3))
cos_numbers() = ObjectNumbers(1.0, 1.0)
@noinline cos_triple!(b, a) = (
    for i in eachindex(a)
        b[i] = 3 * a[i]
    end; nothing
)
@noinline cos_triple_in!(h) = (cos_triple!(h.a.b, h.a.a); nothing)
@noinline cos_shift!(p) = (p.f2 = p.f1; nothing)
cos_handed(c, x) = (h = ObjectStorage(c, x); cos_fill!(h.a.a, h.x); cos_triple!(h.a.b, h.a.a); cos_total(c.b, x))
cos_handed_in(c, x) = (h = ObjectStorage(c, x); cos_fill!(h.a.a, h.x); cos_triple_in!(h); cos_total(c.b, x))
@noinline cos_fill_in!(h) = (cos_fill!(h.a.a, h.x); nothing)
@noinline cos_total_in(h) = cos_total(h.a.b, h.x)
cos_handed_same(c, x) = (h = ObjectStorage(c, x); cos_fill_in!(h); cos_triple_in!(h); cos_total_in(h))
cos_handed_constant(c, x) = (h = ObjectStorage(c, x); cos_triple!(h.a.b, h.a.a); cos_total(c.b, h.x))
@noinline cos_put_number!(h) = (h.a.f1 = h.x[1]; nothing)
cos_handed_number(p, x) = (h = ObjectStorage(p, x); cos_put_number!(h); cos_shift!(h.a); p.f2)

# More numbers in one object than the check records places.
@eval mutable struct ObjectForty
    $((:($(Symbol(:f, i))::Float64) for i in 1:40)...)
end
cos_forty() = ObjectForty(ones(40)...)
@eval @noinline cos_put_forty!(h) = ($((:(h.a.$(Symbol(:f, i)) = $i * h.x[1]) for i in 1:40)...); nothing)
cos_forty_lost(p, x) = (cos_put_forty!(ObjectStorage(p, x)); p.f40)

# One of three objects.
function cos_picked_nested(a, x)
    h1, h2, h3 = ObjectStorage(zero(a), x), ObjectStorage(zero(a), 2x), ObjectStorage(zero(a), 3x)
    h = x[1] < 0 ? h1 : (x[2] > 0 ? h2 : h3)
    h.a = a
    cos_write(h2)
    return cos_total(a, x)
end

# The array reaches a function on its own and in a tuple.
@noinline cos_two_ways(b, t, x) = (cos_write(ObjectStorage(b, x)); cos_total(t[1], x))
cos_in_tuple_too(a, x) = cos_two_ways(a, (a, 1), x)
cos_in_tuple_copy(a, x) = cos_two_ways(a, (copy(a), 1), x)

# A function that gets the array twice and reads it before it writes.
@noinline cos_read_first(b, c, x) = (s = cos_total(c, x); cos_write(ObjectStorage(b, x)); s)
cos_passed_read_first(a, x) = cos_read_first(a, a, x)

@noinline cos_read_first_in(b, c, x) = cos_read_first(b, c, x)
cos_passed_read_first_in(a, x) = cos_read_first_in(a, a, x)
@noinline cos_put_after_read!(h, a, x) = (s = cos_total(a, x); h.a = a; cos_write(h); s + cos_total(h.a, h.x))
cos_filled_by_call(a, x) = cos_put_after_read!(ObjectStorage(zero(a), x), a, x)

# The numbers come from the array or from the input, which is only known when the function runs.
cos_either(a, x) = (from = length(a) > 100 ? a : x; cos_triple!(a, from); cos_total(a, x))
cos_either_in_tuple(t, x) = (cos_triple!(t[2], x[1] > 0 ? x : t[1]); cos_total(t[2], x))
cos_either_object(c, x) = (h = length(x) > 100 ? c : ObjectBuffers(x, x); cos_triple!(c.b, h.a); cos_total(c.b, x))
# A function works in place on whichever array it gets.
@noinline cos_halve!(u) = (
    for i in eachindex(u)
        u[i] /= 2
    end; nothing
)
function cos_halved(a, x)
    u = a
    for _ in 1:2
        cos_halve!(u)
        u = u .* x
    end
    return sum(u)
end
@noinline cos_scan!(b, a) = (
    s = 0.0; for i in eachindex(a)
        s += a[i]
        b[i] = s
    end; nothing
)
function cos_scanned(a, x)
    u = a
    for _ in 1:2
        cos_scan!(u, u)
        u = u .* x
    end
    return sum(u)
end
function cos_smoothed(c, x)
    h = x[1] > 0 ? ObjectBuffers(2 .* x, zero(x)) : c
    cos_triple!(h.b, h.a)
    return cos_total(h.b, x) + cos_total(c.b, x)
end
# A helper replaces an array that does not fit, or makes it longer.
@noinline cos_fit!(c, x) = (length(c.a) == length(x) || (c.a = similar(x)); nothing)
@noinline cos_total_first(h) = cos_total(h.a.a, h.x)
cos_fitted(c, x) = (cos_fit!(c, x); h = ObjectStorage(c, x); cos_fill_in!(h); cos_total_first(h))
@noinline cos_grow!(v) = (push!(v, 1.0); nothing)
cos_grown(a, x) = (cos_grow!(a); h = ObjectStorage(a, x); cos_write(h); cos_read(h))
# The object gets the input itself, not numbers from it.
@noinline cos_put_input!(h) = (h.a.a = h.x; nothing)
cos_replaced(c, x) = (h = ObjectStorage(c, x); cos_put_input!(h); cos_triple!(h.a.b, h.a.a); cos_total(c.b, x))
# Constant numbers are handed on, and differentiated ones come later.
cos_handed_before(c, x) = (h = ObjectStorage(c, x); cos_triple!(h.a.b, h.a.a); cos_fill_in!(h); cos_total(c.b, x))
cos_handed_beside(c, x) = (h = ObjectStorage(c, x); cos_fill!(h.a.b, h.x); cos_triple!(h.a.b, h.a.a); cos_total(c.a, x))
# An array added to a vector of arrays, before or after an active one.
@noinline cos_write_at!(v, i, x) = (cos_fill!(v[i], x); nothing)
cos_pushed_first(a, x) = (v = Matrix{Float64}[]; push!(v, a); push!(v, x * x'); cos_write_at!(v, 1, x); cos_total(a, x))
cos_pushed_last(a, x) = (v = Matrix{Float64}[]; push!(v, x * x'); push!(v, a); cos_write_at!(v, 2, x); cos_total(a, x))
cos_pushed_read(a, x) = (v = Matrix{Float64}[]; push!(v, x * x'); push!(v, a); cos_total(v[2], x) + cos_total(a, x))
# One of two objects that hold the same two shadows, in the other order.
@noinline cos_double!(h) = (h.x = 2 .* h.x; nothing)
function cos_picked_crossed(a, x)
    h1 = ObjectStorageTwo(a, a, x)
    cos_double!(h1)
    h2 = ObjectStorageTwo(h1.b, h1.a, x)
    h = x[1] > 0 ? h1 : h2
    cos_write(h)
    return cos_total(h.b, h.x)
end

@testset "Numbers handed on, and other ways to an array: $f, $mode" for (f, data, lost) in (
            (cos_triple_read, cos_vector, false), (cos_triple_lost, cos_vector, true),
            (cos_triple_other, cos_vector, false), (cos_handed, cos_buffers, true),
            (cos_handed_in, cos_buffers, true), (cos_handed_same, cos_buffers, false),
            (cos_handed_constant, cos_buffers, false), (cos_handed_number, cos_numbers, true),
            (cos_forty_lost, cos_forty, true), (cos_picked_nested, cos_matrix, true),
            (cos_in_tuple_too, cos_matrix, true), (cos_in_tuple_copy, cos_matrix, false),
            (cos_passed_read_first, cos_matrix, false), (cos_passed_read_first_in, cos_matrix, false),
            (cos_filled_by_call, cos_matrix, false), (cos_either, cos_vector, true),
            (cos_either_in_tuple, () -> (ones(3), ones(3)), true), (cos_replaced, cos_buffers, true),
            (cos_handed_before, cos_buffers, false), (cos_handed_beside, cos_buffers, false),
            (cos_picked_crossed, cos_matrix, true), (cos_pushed_first, cos_matrix, true),
            (cos_pushed_last, cos_matrix, true), (cos_pushed_read, cos_matrix, false),
            (cos_either_object, cos_buffers, true), (cos_halved, cos_vector, false),
            (cos_scanned, cos_vector, false), (cos_smoothed, cos_buffers, false), (cos_grown, cos_vector, false),
            (cos_fitted, () -> ObjectBuffers(ones(2), ones(3)), false), (cos_fitted, cos_buffers, false),
        ), mode in COS_MODES
    cos_check(mode, f, data, lost)
end

@testset "Duplicated gives the derivative, and a read costs no copy" begin
    dx = zero(COS_X)
    a = cos_matrix()
    autodiff(Reverse, cos_ref_after, Active, Duplicated(a, zero(a)), Duplicated(copy(COS_X), dx))
    @test dx ≈ cos_difference(cos_ref_after, cos_matrix) rtol = 1.0e-6

    gradient!(dx, a, x) = (autodiff(Reverse, cos_only_read, Active, Const(a), Duplicated(x, dx)); nothing)
    bytes = map((6, 60)) do n
        b = rand(n, n)
        x = copy(COS_X)
        gradient!(dx, b, x)
        return @allocated gradient!(dx, b, x)
    end
    @test bytes[1] == bytes[2]
end
