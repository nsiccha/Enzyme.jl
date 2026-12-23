using Enzyme, Test

# A copy of a `Const` array of arrays refers to the same inner arrays. Its shadow used to
# refer to them too, on Julia 1.12: Reverse accumulated adjoints into the caller's data and
# Forward read that data as tangents. On Julia 1.10 the shadow held null references, and the
# derivative crashed.

const CopiedStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline crc_fill!(a, x) = (for i in eachindex(a); a[i] = 3 * x[i]; end; nothing)
@noinline crc_fill_first!(c, x) = crc_fill!(c[1], x)
@noinline crc_copy(W) = copy(W)
@noinline crc_first(c, x) = c[1][1] * x[1] + c[1][2] * x[2]

# The copy is only read.
crc_sum(W, x) = sum(sum, copy(W)) * x[1]
crc_branch(W, x) = (c = x[1] > -9 ? copy(W) : W; sum(abs2, c[1] .* x[1] .+ c[2]))
crc_index(W, x) = (c = copy(W); (c[1][1] + c[2][1]) * x[1])
crc_helper(W, x) = (c = crc_copy(W); crc_first(c, x) + sum(W[2]) * x[2])
function crc_loop(W, x)
    s = 0.0
    for i in eachindex(x)
        c = copy(W)
        s += crc_first(c, x) * x[i]
    end
    return s
end
# No proof that the copy is only read reaches into a dynamic call.
crc_dynamic(W, x) = (c = copy(W); Base.inferencebarrier(crc_first)(c, x)::Float64)
crc_copyto(W, x) = (c = copyto!(similar(W), W); crc_first(c, x) + sum(sum, c) * x[2])
crc_part(W, x) = (c = copyto!(similar(W, 3), 2, W, 1, 2); c[1] = x; sum(sum, c) * x[1])
# An element of the copy is replaced. `W` still holds constant data only.
crc_replace(W, x) = (c = copy(W); c[1] = 3 .* x; sum(abs2, c[1] .* x[1] .+ c[2]))
function crc_replace_all(W, x)
    c = copy(W)
    for i in eachindex(c)
        c[i] = zeros(2)
    end
    for i in eachindex(c)
        crc_fill!(c[i], x)
    end
    return sum(sum, c) * x[1]
end
# Written and read through one copy, which has a shadow of its own.
crc_same(W, x) = (c = copy(W); crc_fill!(c[1], x); sum(abs2, c[1] .* x[1]))
crc_same_copyto(W, x) = (c = copyto!(similar(W), W); crc_fill_first!(c, x); crc_first(c, x))
@noinline crc_fill_sum!(a, x) = (crc_fill!(a, x); sum(abs2, a))
crc_same_inside(W, x) = (c = copy(W); crc_fill_sum!(c[1], x) * x[1])
crc_same_helper(W, x) = (c = copy(W); crc_fill_first!(c, x); crc_first(c, x))

# A function that calls itself with its copy.
function crc_recursive(W, x, n)
    c = copy(W)
    n == 0 && return crc_first(c, x)
    crc_fill!(c[1], x)
    return crc_recursive(c, x, n - 1) + crc_first(W, x)
end
crc_through_recursion(W, x) = crc_recursive(W, x, 2)

# Written through a copy and read some other way.
crc_through(W, x) = (c = copy(W); crc_fill!(c[1], x); sum(abs2, W[1] .* x[1]))
crc_through_tuple(t, x) = crc_through(t[1], x)
crc_through_helpers(W, x) = (c = crc_copy(W); crc_fill_first!(c, x); crc_first(W, x))
crc_through_copies(W, x) = (c = copy(W); d = copy(W); crc_fill!(c[1], x); crc_first(d, x))
crc_through_original(W, x) = (c = copy(W); crc_fill!(W[1], x); crc_first(c, x))
crc_through_copyto(W, x) = (c = copyto!(similar(W), W); crc_fill!(c[1], x); crc_first(W, x))

crc_data() = [[1.0, 2.0], [3.0, 4.0]]
const CRC_X = [0.3, 0.7]

function crc_difference(f, W, x)
    g = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        g[i] = (f(deepcopy(W), up) - f(deepcopy(W), down)) / 2.0e-6
    end
    return g
end
function crc_reverse(mode, f, W, x)
    dx = zero(x)
    autodiff(mode, f, Active, Const(W), Duplicated(copy(x), dx))
    return dx
end
function crc_batched(mode, f, W, x)
    dx = (zero(x), zero(x))
    autodiff(mode, f, Active, Const(W), BatchDuplicated(copy(x), dx))
    @test dx[1] == dx[2]
    return dx[1]
end
crc_forward(mode, f, W, x) =
    [only(autodiff(mode, f, Const(W), Duplicated(copy(x), Float64[j == i for j in eachindex(x)]))) for i in eachindex(x)]

const CRC_STATIC = ((crc_reverse, Reverse), (crc_batched, Reverse), (crc_forward, Forward))
const CRC_RUNTIME = ((crc_reverse, set_runtime_activity(Reverse)), (crc_forward, set_runtime_activity(Forward)))

@testset "Copy of a Const array of arrays: $f" for f in (
        crc_sum, crc_branch, crc_index, crc_helper, crc_loop, crc_dynamic, crc_copyto, crc_part, crc_replace,
        crc_replace_all,
    )
    expected = crc_difference(f, crc_data(), CRC_X)
    for (derivative, mode) in (CRC_STATIC..., CRC_RUNTIME...)
        W = crc_data()
        @test derivative(mode, f, W, CRC_X) ≈ expected rtol = 1.0e-6
        @test W == crc_data()
    end
end

@testset "Written and read through one copy: $f" for f in (
        crc_same, crc_same_helper, crc_same_inside, crc_same_copyto,
    )
    expected = crc_difference(f, crc_data(), CRC_X)
    for (derivative, mode) in CRC_STATIC
        @test derivative(mode, f, crc_data(), CRC_X) ≈ expected rtol = 1.0e-6
    end
end

@testset "Temporary storage through a copy: $f" for f in (
        crc_through, crc_through_tuple, crc_through_helpers, crc_through_copies, crc_through_original,
        crc_through_copyto, crc_through_recursion,
    )
    for (derivative, mode) in CRC_STATIC
        W = f === crc_through_tuple ? (crc_data(), 1) : crc_data()
        @test_throws CopiedStorageError derivative(mode, f, W, CRC_X)
    end
end

# A tuple or an object that holds the array and is passed by value.
struct CopiedHolder{F, A}
    f::F
    arrays::A
    n::Int
end
(h::CopiedHolder)(x) = h.f(h.arrays, x)
crc_held_reverse(mode, h, x) = (dx = zero(x); autodiff(mode, Const(h), Active, Duplicated(copy(x), dx)); dx)
crc_held_forward(mode, h, x) =
    [only(autodiff(mode, Const(h), Duplicated(copy(x), Float64[j == i for j in eachindex(x)]))) for i in eachindex(x)]
crc_tuple_read(t, x) = crc_sum(t[1], x) + crc_replace(t[1], x)
@noinline crc_tuple_inner(t, x) = crc_through(t[1], x)
crc_tuple_passed(t, x) = 2 * crc_tuple_inner(t, x)
crc_tuple_added(t, x) = (t[1] .+= x; sum(abs2, x) * t[2])
crc_tuple_other(t, x) = (crc_fill!(t[1], x); sum(t[2]) * x[1])

@testset "Const arrays in a tuple or an object passed by value" begin
    for f in (crc_sum, crc_branch, crc_dynamic, crc_replace), (derivative, mode) in (
                (crc_held_reverse, Reverse), (crc_held_reverse, set_runtime_activity(Reverse)),
                (crc_held_forward, Forward), (crc_held_forward, set_runtime_activity(Forward)),
            )
        holder = CopiedHolder(f, crc_data(), 2)
        @test derivative(mode, holder, CRC_X) ≈ crc_difference(f, crc_data(), CRC_X) rtol = 1.0e-6
        @test holder.arrays == crc_data()
    end
    for (derivative, mode) in ((crc_held_reverse, Reverse), (crc_held_forward, Forward))
        @test_throws CopiedStorageError derivative(mode, CopiedHolder(crc_through, crc_data(), 2), CRC_X)
    end
    for (f, make) in (
                (crc_tuple_read, () -> (crc_data(), 1)),
                (crc_tuple_added, () -> ([1.0, 2.0], 1)),
                (crc_tuple_other, () -> ([1.0, 2.0], [3.0, 4.0])),
            ), (derivative, mode) in CRC_STATIC
        @test derivative(mode, f, make(), CRC_X) ≈ crc_difference(f, make(), CRC_X) rtol = 1.0e-6
    end
    for (f, make) in (
                (crc_tuple_passed, () -> (crc_data(), 1)), (crc_through_tuple, () -> (crc_data(), 1)),
            ), (derivative, mode) in CRC_STATIC
        @test_throws CopiedStorageError derivative(mode, f, make(), CRC_X)
    end
end

# Other element types.
crc_records(W, x) = (c = copy(W); s = 0.0; for (a, v) in c; s += a * x[1] + v[1] * x[2]; end; s)
crc_nested(W, x) = (c = copy(W); c[1][1][1] * x[1] + sum(sum, c[2]) * x[2])
crc_names(W, x) = (c = copy(W); s = 0.0; for i in eachindex(c); s += ncodeunits(c[i]) * x[i]; end; s)
crc_numbers(W, x) = (c = copy(W); c[1] = x[1]; sum(abs2, c) * x[2])
crc_unassigned(W, x) = (c = copy(W); (isassigned(c, 2) ? 1.0 : 2.0) * c[1][1] * x[1])

@testset "Elements of other types: $f" for (f, make) in (
        (crc_records, () -> [(1.0, [2.0]), (3.0, [4.0])]),
        (crc_nested, () -> [[[1.0, 2.0]], [[3.0], [4.0]]]),
        (crc_names, () -> ["a", "bcd"]),
        (crc_numbers, () -> [1.0, 2.0]),
        (crc_index, () -> (a = [5.0, 6.0]; [a, a])),
        (crc_sum, () -> [[1.0 2.0; 3.0 4.0] for _ in 1:2, _ in 1:2]),
    )
    expected = crc_difference(f, make(), CRC_X)
    for (derivative, mode) in CRC_STATIC
        W = make()
        @test derivative(mode, f, W, CRC_X) ≈ expected rtol = 1.0e-6
        @test W == make()
    end
end

@testset "An element without a value" begin
    for (derivative, mode) in CRC_STATIC
        W = Vector{Vector{Float64}}(undef, 2)
        W[1] = [5.0]
        @test derivative(mode, crc_unassigned, W, CRC_X) ≈ [10.0, 0.0]
        @test W[1] == [5.0] && !isassigned(W, 2)
    end
end
