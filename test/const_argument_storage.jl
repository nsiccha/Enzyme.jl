using Enzyme, LinearAlgebra, Test

# A `Const` array that the differentiated function gets as an argument of its own has no
# shadow anywhere. If the function fills it with values that depend on a differentiated
# input and reads them back, the derivative of these values has no place to go: the
# gradient was wrong without an error. `const_temporary_storage.jl` has the arrays that
# come out of an object or a branch, `constant_matrix_products.jl` those in a tuple.

const ArgumentStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline function cas_fill!(a, x)
    for i in eachindex(a)
        a[i] = 2 * x[mod1(i, length(x))]
    end
    return nothing
end
@noinline function cas_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

# Used as temporary storage.
cas_helpers(a, x) = (cas_fill!(a, x); cas_sum(a, x))
function cas_loops(a, x)
    for i in eachindex(a)
        a[i] = x[mod1(i, length(x))]^2
    end
    s = 0.0
    for i in eachindex(a)
        s += a[i]
    end
    return s
end
cas_broadcast(a, x) = (a .= 2 .* x; sum(abs2, a))
cas_vec(a, x) = (cas_fill!(vec(a), x); cas_sum(a, x))
cas_reshape_read(a, x) = (b = reshape(a, length(a), 1); cas_fill!(a, x); cas_sum(b, x))
cas_view(a, x) = (cas_fill!(view(a, :, 1:2), x); cas_sum(a, x))
cas_product(a, x) = (mul!(a, x, x); sum(abs2, a))
@noinline cas_inner(a, x) = (cas_fill!(a, x); cas_sum(a, x))
cas_nested(a, x) = cas_inner(a, x) + sum(x)
@noinline cas_vararg(args::Vararg{Any, N}) where {N} = (cas_fill!(vec(args[1]), args[2]); cas_sum(args[1], args[2]))
cas_varargs(a, x) = cas_vararg(a, x)

cas_accumulated_read(a, x) = (cas_accumulate!(a, x); cas_sum(a, x))
# The second pass of the loop reads what the first one stored.
function cas_state(a, x)
    s = 0.0
    for _ in 1:2
        s += cas_sum(a, x)
        cas_fill!(a, x)
    end
    return s
end
# The helper writes through one name of the array and reads through another.
@noinline cas_two_names(b, a, x) = (cas_fill!(b, x); cas_sum(a, x))
cas_alias(a, x) = 2 * cas_two_names(reshape(a, 1, length(a)), a, x)
@noinline cas_again(a, x, n) = n == 0 ? 0.0 : (s = cas_sum(a, x); cas_fill!(a, x); s + cas_again(a, x, n - 1))
cas_recursive(a, x) = cas_again(a, x, 2)

# From "Activity of temporary storage" in the FAQ.
function cas_faq(x, tmp, k, n)
    tmp[1] = 1.0
    for i in 1:n
        tmp[k] *= x
    end
    return tmp[1]
end

# Not used as temporary storage.
cas_read(a, x) = cas_sum(a, x)
cas_written(a, x) = (cas_fill!(a, x); sum(abs2, x))
cas_cleared(a, x) = (fill!(a, 0.5); cas_sum(a, x))
@noinline function cas_refresh!(a, c)
    for i in eachindex(a)
        a[i] = 3 * c[i]
    end
    return nothing
end
cas_refreshed(a, x, c) = (cas_refresh!(a, c); cas_sum(a, x))
# The same in a helper that also gets the differentiated input: only the activity analysis of
# the helper says that what it stores is constant.
@noinline cas_refresh_sum(a, x, c) = (cas_refresh!(a, c); cas_sum(a, x))
cas_refreshed_inside(a, x, c) = 2 * cas_refresh_sum(a, x, c)
# What such a program reads from the array goes back into it, or was there before.
@noinline function cas_accumulate!(a, x)
    for i in eachindex(a)
        a[i] += x[mod1(i, length(x))]^2
    end
    return nothing
end
cas_accumulated(a, x) = (cas_accumulate!(a, x); cas_accumulate!(a, x); sum(abs2, x))
cas_product_only(a, x) = (mul!(a, x, x); sum(abs2, x))
cas_product_added(a, x) = (mul!(a, x, x, 1.0, 1.0); sum(abs2, x))
cas_read_then_written(a, x) = (s = cas_sum(a, x); cas_fill!(a, x); s)
@noinline cas_replace(a, x) = (s = cas_sum(a, x); cas_fill!(a, x); s)
cas_replaced(a, x) = 2 * cas_replace(a, x)
# Right without the check, but it may refuse them: it does not tell the elements of an array
# apart, nor which of the inputs of a helper the values depend on that it stores.
cas_halves(a, x) = (cas_fill!(view(a, :, 1), x); cas_sum(view(a, :, 2), x))
function cas_exchanged(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[i]
        a[i] = x[i]^2
    end
    return s
end
@noinline cas_refresh_beside!(a, x, c) = (cas_refresh!(a, c); sum(abs2, x))
cas_refreshed_beside(a, x) = (s = cas_refresh_beside!(a, x, CAS_CONSTANTS); s + cas_sum(a, x))
const CAS_CONSTANTS = [1.0 + sin(i + 2j) for i in 1:3, j in 1:3]
# The array gets a zero-filled copy in the object, and every access goes through it.
@noinline cas_in_ref(h) = (cas_fill!(h[][1], h[][2]); cas_sum(h[][1], h[][2]))
cas_ref(a, x) = cas_in_ref(Ref((a, x)))

function cas_difference(f, a, x, rest...)
    g = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        g[i] = (f(copy(a), up, rest...) - f(copy(a), down, rest...)) / 2.0e-6
    end
    return g
end
cas_const(rest) = map(Const, rest)
function cas_reverse(f, a, x, rest...)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(copy(a)), Duplicated(copy(x), dx), cas_const(rest)...)
    return dx
end
cas_forward(f, a, x, rest...) =
    only(autodiff(Forward, f, Const(copy(a)), Duplicated(copy(x), one.(x)), cas_const(rest)...))
function cas_batched(f, a, x, rest...)
    dx = (zero(x), zero(x))
    autodiff(Reverse, f, Active, Const(copy(a)), BatchDuplicated(copy(x), dx), cas_const(rest)...)
    return dx
end
function cas_split(f, a, x)
    dx = zero(x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Const{typeof(a)}, Duplicated{typeof(x)},
    )
    tape, = forward(Const(f), Const(copy(a)), Duplicated(x, dx))
    reverse(Const(f), Const(copy(a)), Duplicated(x, dx), 1.0, tape)
    return dx
end

@testset "Const argument as temporary storage" begin
    a, x = zeros(3, 3), [cos(3i - j) for i in 1:3, j in 1:3]
    c = [sin(i + 2j) for i in 1:3, j in 1:3]
    @testset "$f raises" for f in (
            cas_helpers, cas_loops, cas_broadcast, cas_vec, cas_reshape_read, cas_view, cas_product, cas_nested, cas_varargs,
            cas_accumulated_read, cas_state, cas_alias, cas_recursive,
        )
        @test_throws ArgumentStorageError cas_reverse(f, a, x)
        @test_throws ArgumentStorageError cas_forward(f, a, x)
        @test_throws ArgumentStorageError cas_batched(f, a, x)
        @test_throws ArgumentStorageError cas_split(f, a, x)
        # As the error says, `Duplicated` gives the derivative.
        da, dx = zero(a), zero(x)
        autodiff(Reverse, f, Active, Duplicated(copy(a), da), Duplicated(copy(x), dx))
        @test dx ≈ cas_difference(f, a, x) rtol = 1.0e-6
    end

    @testset "The example of the FAQ" begin
        buffer() = Vector{Float64}(undef, 1)
        @test_throws ArgumentStorageError autodiff(Reverse, cas_faq, Active(1.2), Const(buffer()), Const(1), Const(5))
        got = autodiff(Reverse, cas_faq, Active(1.2), Duplicated(buffer(), zeros(1)), Const(1), Const(5))
        @test got[1][1] ≈ 5 * 1.2^4
    end

    @testset "The message names the argument" begin
        message = try
            cas_reverse(cas_helpers, a, x)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("temporary storage", message)
        @test occursin("`a::Matrix{Float64}`", message)
        @test occursin("Duplicated(x, make_zero(x))", message)
    end

    @testset "$f keeps differentiating" for (f, rest) in (
            (cas_read, ()), (cas_written, ()), (cas_cleared, ()), (cas_ref, ()),
            (cas_refreshed, (c,)), (cas_refreshed_inside, (c,)),
            (cas_accumulated, ()), (cas_product_only, ()), (cas_product_added, ()),
            (cas_read_then_written, ()), (cas_replaced, ()),
        )
        b = [sin(i + j) for i in 1:3, j in 1:3]
        expected = cas_difference(f, b, x, rest...)
        @test cas_reverse(f, b, x, rest...) ≈ expected rtol = 1.0e-6
        @test cas_forward(f, b, x, rest...) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), cas_batched(f, b, x, rest...))
    end

    @testset "$f is right or refused" for f in (cas_halves, cas_exchanged, cas_refreshed_beside)
        got = try
            cas_reverse(f, a, x)
        catch err
            err
        end
        @test got isa ArgumentStorageError || isapprox(got, cas_difference(f, a, x); rtol = 1.0e-6)
    end
end
