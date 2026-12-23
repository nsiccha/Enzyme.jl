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

# No derivative goes through the array: only read, only written, read before the write, a
# neighbouring array written, or constant numbers written.
cos_only_read(a, x) = cos_read_ref(Ref((a, x))) + cos_total(a, x) + cos_read(ObjectStorage(a, x))
cos_only_written(a, x) = (cos_write(ObjectStorage(a, x)); sum(abs2, x))
function cos_read_before(a, x)
    s = cos_total(a, x) + cos_read(ObjectStorage(a, x))
    cos_write(ObjectStorage(a, x))
    return s + sum(abs2, x)
end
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
cos_reverse(f, a) = (dx = zero(COS_X); autodiff(Reverse, f, Active, Const(a), Duplicated(copy(COS_X), dx)); dx)
cos_forward(f, a) =
    [only(autodiff(Forward, f, Const(a), Duplicated(copy(COS_X), cos_direction(i)))) for i in 1:3]
cos_batched(f, a) =
    collect(values(only(autodiff(Forward, f, Const(a), BatchDuplicated(copy(COS_X), ntuple(cos_direction, 3))))))
const COS_MODES = (cos_reverse, cos_forward, cos_batched)

@testset "Const array written through one object and read another way: $f, $mode" for f in (
            cos_ref_after, cos_ref_other, cos_after, cos_other, cos_vec_after, cos_other_field, cos_carried,
            cos_callee_after, cos_made_after, cos_put_after, cos_moved_after,
        ), mode in COS_MODES
    @test_throws ObjectStorageError mode(f, cos_matrix())
end

@testset "Const array beside active data without a lost derivative: $f, $mode" for f in (
            cos_ref_inside, cos_ref_same, cos_same, cos_loop_same, cos_callee_same, cos_made_same,
            cos_made_twice, cos_put_same, cos_moved_same, cos_only_read, cos_only_written, cos_read_before,
            cos_neighbour, cos_constant, cos_many_places,
        ), mode in COS_MODES
    @test mode(f, cos_matrix()) ≈ cos_difference(f, cos_matrix) rtol = 1.0e-6
end

@testset "Array of a Const tuple or object in another object: $mode" for mode in COS_MODES
    @test_throws ObjectStorageError mode(cos_from_tuple, cos_tuple())
    @test_throws ObjectStorageError mode(cos_from_holder, cos_holder())
    @test mode(cos_from_tuple_same, cos_tuple()) ≈ cos_difference(cos_from_tuple_same, cos_tuple) rtol = 1.0e-6
    @test mode(cos_from_holder_same, cos_holder()) ≈ cos_difference(cos_from_holder_same, cos_holder) rtol = 1.0e-6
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
