using Enzyme, Test

# A function that calls itself and returns its array argument, or another header around its
# elements. Differentiating it stopped with an `AssertionError` in `propagate_returned!`, aborted
# Julia ("function failed verification"), or gave a wrong gradient for a `Const` array that the
# caller fills through the result.

@noinline rra_fill!(a, x) = (
    for i in eachindex(a)
        a[i] = 2 * x[mod1(i, length(x))]
    end; nothing
)
@noinline function rra_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

@noinline rra_same(a, n) = n == 0 ? a : rra_same(a, n - 1)
@noinline rra_vec(a, n) = n == 0 ? vec(a) : vec(rra_vec(a, n - 1))
@noinline rra_reshape(a, n) = n == 0 ? reshape(vec(a), 3, 3) : reshape(vec(rra_reshape(a, n - 1)), 3, 3)
@noinline rra_deepest(a, n) = n == 0 ? reshape(vec(a), 3, 3) : rra_deepest(a, n - 1)
# Uses the result of the call before it returns it.
@noinline function rra_used(a, n)
    n == 0 && return a
    b = rra_used(a, n - 1)
    b[1] *= 2
    return b
end

# Moves a number that was there before.
@noinline function rra_moved(a, n)
    n == 0 && return a
    b = rra_moved(a, n - 1)
    b[2] = b[1]
    return b
end

rra_used_after(a, x) = (rra_fill!(a, x); rra_sum(rra_used(a, 2), x))
rra_moved_after(a, x) = (a[1] = x[1]; rra_moved(a, 2)[2] * x[2])

# Moves a number and reads it before it returns. It returns another array.
@noinline rra_second(a) = a[2]
@noinline function rra_moved_read(a, n)
    n == 0 && return zeros(3)
    c = rra_moved_read(a, n - 1)
    a[2] = a[1] + c[1]
    c[1] += rra_second(a)
    return c
end
rra_moved_inside(a, x) = (a[1] = x[1]; rra_moved_read(a, 2)[1] * x[2])
# Moves it with a helper that adds another number.
@noinline rra_put(a, c) = (a[2] = a[1] + c[1]; nothing)
@noinline function rra_put_read(a, n)
    n == 0 && return zeros(3)
    c = rra_put_read(a, n - 1)
    rra_put(a, c)
    c[1] += rra_second(a)
    return c
end
rra_put_inside(a, x) = (a[1] = x[1]; rra_put_read(a, 2)[1] * x[2])
# Moves it only after the last read.
@noinline function rra_read_moved(a, c)
    a[2] = c[1]
    s = rra_second(a)
    a[2] = a[1]
    return s
end
const RRA_CONSTANT = [1.5]
rra_moved_unread(a, x) = (a[1] = x[1]; rra_read_moved(a, RRA_CONSTANT) * x[2])

rra_filled(g) = (a, x) -> (rra_fill!(g(a, 2), x); rra_sum(a, x))
rra_read(g) = (a, x) -> rra_sum(g(a, 2), x)

const RRA_RETURNING = (rra_same, rra_vec, rra_reshape, rra_deepest, rra_used)

rra_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
rra_zero(a, ::Val{1}) = Duplicated(a, zero(a))
rra_zero(a, ::Val{2}) = BatchDuplicated(a, (zero(a), zero(a)))

function rra_difference(f, x)
    h = 1.0e-6
    return map(eachindex(x)) do i
        d = [h * (j == i) for j in eachindex(x)]
        (f(rra_matrix(), x .+ d) - f(rra_matrix(), x .- d)) / 2h
    end
end
function rra_reverse(f, activity, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, activity(rra_matrix(), Val(1)), Duplicated(copy(x), dx))
    return dx
end
rra_forward(f, activity, x) =
    only(autodiff(Forward, f, activity(rra_matrix(), Val(1)), Duplicated(copy(x), ones(length(x)))))
function rra_batched(f, activity, x)
    dxs = (zero(x), zero(x))
    autodiff(Reverse, f, Active, activity(rra_matrix(), Val(2)), BatchDuplicated(copy(x), dxs))
    return dxs
end
rra_const(a, _) = Const(a)

@testset "A function that calls itself and returns its array argument" begin
    x = [0.3, 0.7, 1.1]

    @testset "$g, Duplicated" for g in RRA_RETURNING
        for f in (rra_filled(g), rra_read(g))
            expected = rra_difference(f, x)
            @test rra_reverse(f, rra_zero, x) ≈ expected rtol = 1.0e-6
            @test rra_forward(f, rra_zero, x) ≈ sum(expected) rtol = 1.0e-6
            @test all(≈(expected; rtol = 1.0e-6), rra_batched(f, rra_zero, x))
        end
    end

    # Constant data used as temporary storage: a clear error, never a wrong gradient.
    @testset "$g, Const and filled" for g in RRA_RETURNING
        f = rra_filled(g)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_reverse(f, rra_const, x)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_forward(f, rra_const, x)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_batched(f, rra_const, x)
    end

    # The function gets nothing differentiated itself: its caller stored the numbers before.
    @testset "$f" for f in (rra_used_after, rra_moved_after, rra_moved_inside, rra_put_inside)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_reverse(f, rra_const, x)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_forward(f, rra_const, x)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError rra_batched(f, rra_const, x)
        @test rra_reverse(f, rra_zero, x) ≈ rra_difference(f, x) rtol = 1.0e-6
    end

    @testset "A moved number that is not read again" begin
        expected = rra_difference(rra_moved_unread, x)
        @test rra_reverse(rra_moved_unread, rra_const, x) ≈ expected rtol = 1.0e-6
        @test rra_forward(rra_moved_unread, rra_const, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), rra_batched(rra_moved_unread, rra_const, x))
    end

    @testset "$g, Const and read" for g in RRA_RETURNING
        f = rra_read(g)
        expected = rra_difference(f, x)
        @test rra_reverse(f, rra_const, x) ≈ expected rtol = 1.0e-6
        @test rra_forward(f, rra_const, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), rra_batched(f, rra_const, x))
    end
end
