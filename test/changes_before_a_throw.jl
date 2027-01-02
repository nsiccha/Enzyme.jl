using Enzyme, Test

# A called function changes something and then always throws, and the program catches that. Enzyme and LLVM leave out code
# that always ends in a throw. Forward once lost the derivative of such a change without an error, and a function with
# the `try` in it counted as one that only reads, so that its caller went on with the old value.
struct CBTError <: Exception
    b::Any
end
mutable struct CBTHold
    a::Float64
    w::Vector{Float64}
end
mutable struct CBTField
    w::Vector{Float64}
end
macro cbt_try(call)
    return esc(
        :(
            try
                $call
            catch
            end
        )
    )
end

@noinline cbt_set(b, v) = (b[2] = v; error("no"))
@noinline cbt_set_deeper(b, v) = (b[1] = 2v; cbt_set(b, v))
@noinline cbt_set_deepest(b, v) = cbt_set_deeper(b, v)
@noinline cbt_square(r, v) = (r[] = v * v; error("no"))
@noinline cbt_set_hold(h, v) = (h.a = v; h.w[1] = 3v; throw(CBTError(h)))
@noinline cbt_new_field(h, v) = (h.w = [v, v]; error("no"))
@noinline cbt_multiples(b, v) = (
    for i in eachindex(b)
        b[i] = i * v
    end; error("no")
)
@noinline cbt_either(b, v, k) = (
    b[1] = v; if k > 3
        b[2] = v
        error("no")
    end; b[2] = 3v; nothing
)
@noinline cbt_own_try(b, v) = try
    b[1] = v
    error("in")
catch
    b[2] = v
    rethrow()
end
@noinline cbt_recursive(b, v, k) = (b[k] = v; k == 1 ? error("no") : cbt_recursive(b, v, k - 1))
@noinline cbt_copy(b, c) = (copyto!(b, c); error("no"))
@noinline cbt_push(c, v) = (push!(c, v); error("no"))
@noinline cbt_swap(h, g) = ((h.w, g.w) = (g.w, h.w); error("no"))
@noinline cbt_reads(b, v) = sum(b) > v ? error("no") : v

cbt_deep(x) = (b = [3.0, 4.0]; @cbt_try(cbt_set_deepest(b, x)); b[1] * b[2])
cbt_after(x) = (
    b = [3.0, 4.0]; try
        cbt_set(b, x)
        b[1] = x
    catch
        b[2] *= x
    end; b[1] * b[2]
)
cbt_ref(x) = (r = Ref(1.0); @cbt_try(cbt_square(r, x)); r[] * x)
cbt_hold(x) = (h = CBTHold(1.0, [2.0, x]); @cbt_try(cbt_set_hold(h, x)); h.a * h.w[1] * h.w[2])
cbt_hold_new(x) = (h = CBTHold(1.0, [2.0, 1.0]); @cbt_try(cbt_new_field(h, x)); h.w[1] * h.w[2])
cbt_sometimes(x, k = 5) = (b = [3.0, 4.0]; @cbt_try(cbt_either(b, x, k)); b[1] * b[2])
cbt_not_now(x) = cbt_sometimes(x, 2)
cbt_rethrown(x) = (b = [3.0, 4.0]; @cbt_try(cbt_own_try(b, x)); b[1] * b[2])
cbt_around(x) = (
    b = [3.0, 4.0]; try
        try
            cbt_set(b, x)
        finally
            b[1] *= x
        end
    catch
    end; b[1] * b[2]
)
cbt_calls_itself(x) = (b = [3.0, 4.0, 5.0]; @cbt_try(cbt_recursive(b, x, 3)); b[1] * b[2] * b[3])
cbt_copied(x) = (b = [3.0, 4.0]; @cbt_try(cbt_copy(b, [x, 2x])); b[1] * b[2])
cbt_untyped(x) = (c = Any[1.0]; @cbt_try(cbt_push(c, x)); (c[2]::Float64) * x)
cbt_constant(x) = (b = [x, x]; @cbt_try(cbt_set(b, 5.0)); b[1] * b[2])
cbt_part(x) = (b = [3.0, 4.0, 5.0]; @cbt_try(cbt_set(view(b, 2:3), x)); b[3] * x)
cbt_swapped(x) = (
    h = CBTField([2.0, x]); g = CBTField([x * x, 3.0]); @cbt_try(cbt_swap(h, g)); h.w[1] * g.w[2] + g.w[1]
)
cbt_twice(x) = (b = [3.0, 4.0]; @cbt_try(cbt_set(b, x)); @cbt_try(cbt_set(b, b[2] * x)); b[2])
cbt_own_array(x) = (
    s = 0.0; for i in 1:3
        b = [3.0, 4.0]
        @cbt_try(cbt_set(b, i * x))
        s += b[2] * x
    end; s
)
cbt_only_reads(x) = (
    b = [3.0, 4.0]; s = x; for i in 1:3
        try
            cbt_reads(b, x)
        catch
            s += x * i
        end
    end; s
)

# In these loops, Forward cannot always tell which `catch` an exception reaches.
cbt_looped(x) = (
    b = [3.0, 4.0]; s = 0.0; for i in 1:3
        @cbt_try(cbt_multiples(b, i * x))
        s += b[1] * b[2]
    end; s
)
@noinline cbt_rounds(x, n) = (
    b = [3.0, 4.0]; s = 0.0; for i in 1:n
        @cbt_try(cbt_set(b, i * x))
        s += b[2]
    end; s
)
cbt_five_rounds(x) = cbt_rounds(x, 5)
cbt_unrelated(x) = (
    b = [3.0, 4.0]; s = x; for _ in 1:3
        @cbt_try(cbt_set(b, 1.0))
        s *= x
    end; s
)

# That the called function always throws only shows once LLVM has put in the constant for `k`. On 1.12, it does so without
# removing the way that is left out.
@noinline cbt_throws_if(k) = (k > 1 && throw(CBTError(k)); nothing)
@noinline cbt_set_and_throw_if(b, v, k) = (b[1] = v; k > 1 && throw(CBTError(b)); nothing)
@noinline cbt_add_and_throw_if(b, v, k) = (pushfirst!(b, v); k > 1 && throw(CBTError(b)); nothing)
cbt_known(x) = (b = [3.0, 4.0]; @cbt_try(cbt_set_and_throw_if(b, x, 2)); b[1] * x)
cbt_known_twice(x) = (
    b = [3.0, 4.0]; @cbt_try(cbt_set_and_throw_if(b, x, 2)); @cbt_try(cbt_set_and_throw_if(b, x * b[1], 2)); b[1] * x
)
cbt_known_arrays(x) = (
    b = [3.0, 4.0]; c = [3.0, 4.0]; @cbt_try(cbt_set_and_throw_if(b, x, 2)); @cbt_try(cbt_set_and_throw_if(c, 2x, 2)); b[1] * c[1]
)
cbt_known_longer(x) = (b = [x, 4.0]; @cbt_try(cbt_add_and_throw_if(b, 2x, 2)); b[1] * b[2])
cbt_known_outside(x) = (
    b = [3.0, 4.0]; try
        b[1] = x
        cbt_throws_if(2)
    catch
    end; b[1] * x
)
cbt_known_in_loop(x) = (
    b = [3.0, 4.0]; for i in 1:3
        try
            b[1] = i * x
            cbt_throws_if(2)
        catch
        end
    end; b[1] * x
)

# Only when the program runs does Julia know which function to call, or on which task. That function gets a derivative of its
# own, which does not know of the `try`.
@noinline cbt_store(b, v) = (b[2] = v; nothing)
const CBT_FUNCTIONS = Any[cbt_set, cbt_either, cbt_store]
@noinline cbt_set_any(b, v) = (CBT_FUNCTIONS[1](b, v); nothing)
cbt_dispatched(x) = (b = [3.0, 4.0]; f = CBT_FUNCTIONS[1]; @cbt_try(f(b, x)); b[1] * b[2])
cbt_dispatched_deeper(x) = (b = [3.0, 4.0]; @cbt_try(cbt_set_any(b, x)); b[1] * b[2])
# Nothing throws here, but reading the list could: the error would name the list, which is a global array.
@noinline cbt_store_any(b, v) = (CBT_FUNCTIONS[3](b, v); nothing)
cbt_dispatched_only(x) = (b = [3.0, 4.0]; @cbt_try(cbt_store_any(b, x)); b[1] * b[2])
cbt_dispatched_sometimes(x) = (b = [3.0, 4.0]; f = CBT_FUNCTIONS[2]; @cbt_try(f(b, x, 5)); b[1] * b[2])
cbt_latest(x) = (b = [3.0, 4.0]; @cbt_try(Base.invokelatest(cbt_set, b, x)); b[1] * b[2])
cbt_splatted(x) = (b = [3.0, 4.0]; a = Any[b, x]; @cbt_try(cbt_set(a...)); b[1] * b[2])
cbt_from_list(x) = (b = Any[[3.0, 4.0]]; @cbt_try(cbt_set(b[1], x)); (b[1]::Vector{Float64})[2] * x)
cbt_on_task(x) = (b = [3.0, 4.0]; t = Threads.@spawn (b[2] = 5x; error("no")); @cbt_try(wait(t)); b[2] * x)
cbt_on_threads(x) = (
    b = [3.0, 4.0]; try
        Threads.@threads for i in 1:2
            i == 2 && (b[2] = 5x; error("no"))
        end
    catch
    end; b[2] * x
)

# What it changes is an object that it has made itself, and put into one of the program before.
@noinline cbt_new_first(h, v) = (w = [1.0, 1.0]; h.w = w; v > 0 && (w[1] = 5v; error("no")); nothing)
@noinline cbt_push_first(l, v) = (w = [1.0]; push!(l, w); v > 0 && (w[1] = 3v; error("no")); nothing)
cbt_own_new_field(x) = (h = CBTField([3.0]); @cbt_try(cbt_new_first(h, x)); h.w[1] * x)
cbt_own_in_list(x) = (l = [[3.0]]; @cbt_try(cbt_push_first(l, x)); l[2][1] * x)

const CBT_RIGHT = (
    (cbt_deep, 2.8, 4.0), (cbt_after, 4.2, 6.0), (cbt_ref, 1.47, 4.2), (cbt_hold, 4.41, 12.6), (cbt_hold_new, 1.4, 2.0),
    (cbt_sometimes, 1.4, 2.0), (cbt_not_now, 4.2, 6.0), (cbt_rethrown, 1.4, 2.0), (cbt_around, 4.2, 6.0),
    (cbt_calls_itself, 1.47, 4.2), (cbt_copied, 2.8, 4.0), (cbt_untyped, 1.4, 2.0), (cbt_constant, 5.0, 0.0),
    (cbt_part, 1.4, 2.0), (cbt_swapped, 1.47, 4.2), (cbt_twice, 1.4, 2.0), (cbt_own_array, 8.4, 12.0), (cbt_only_reads, 7.0, 0.0),
    (cbt_known, 1.4, 2.0), (cbt_known_twice, 1.47, 4.2), (cbt_known_arrays, 2.8, 4.0), (cbt_known_longer, 2.8, 4.0),
    (cbt_known_outside, 1.4, 2.0), (cbt_dispatched, 3.0, 0.0), (cbt_dispatched_deeper, 3.0, 0.0), (cbt_dispatched_only, 3.0, 0.0),
    (cbt_dispatched_sometimes, 1.4, 2.0), (cbt_latest, 3.0, 0.0), (cbt_splatted, 3.0, 0.0), (cbt_from_list, 1.4, 2.0),
    (cbt_own_new_field, 7.0, 10.0), (cbt_own_in_list, 4.2, 6.0),
)
const CBT_LOOPS = (
    (cbt_looped, 39.2, 56.0), (cbt_five_rounds, 15.0, 0.0), (cbt_unrelated, 1.372, 5.88), (cbt_known_in_loop, 4.2, 6.0),
)
const CBT_FORWARD = (Forward, set_runtime_activity(Forward))
const CBT_REVERSE = (Reverse, set_runtime_activity(Reverse))

cbt_forward(f, x) = autodiff(Forward, f, Duplicated(x, 1.0))[1]
cbt_reverse(f, x) = autodiff(Reverse, f, Active, Active(x))[1][1]
cbt_result(f, args...) = try
    f(args...)
catch err
    err
end
# An error that says that there is no derivative is fine, a wrong derivative is not.
const CBT_REFUSALS = Union{Enzyme.Compiler.EnzymeCaughtExceptionError, Enzyme.Compiler.EnzymeRuntimeActivityError}
cbt_right_or_refused(found, want) = found isa CBT_REFUSALS || cbt_right(found, want)
cbt_right(found, want) = found isa Number && isapprox(found, want; atol = 1.0e-9)

# What the tests expect, compared with the program itself.
cbt_differences(f, x) = ((f(x + 1.0e-6) - f(x - 1.0e-6)) / 2.0e-6, (f(x + 1.0e-4) - 2f(x) + f(x - 1.0e-4)) / 1.0e-8)
cbt_agree(f, first_want, second_want) =
    all(isapprox.(cbt_differences(f, 0.7), (first_want, second_want); rtol = 1.0e-5, atol = 1.0e-5))

@testset "Forward after a call that always throws: $f" for (f, first_want, second_want) in CBT_RIGHT
    @test cbt_agree(f, first_want, second_want)
    for mode in CBT_FORWARD
        @test autodiff(mode, f, Duplicated(0.7, 1.0))[1] ≈ first_want
        @test collect(autodiff(mode, f, BatchDuplicated(0.7, (1.0, 2.0)))[1]) ≈ [first_want, 2first_want]
    end
    slope, value = autodiff(ForwardWithPrimal, f, Duplicated(0.7, 1.0))
    @test slope ≈ first_want
    @test value == f(0.7)
    # Since Julia 1.12, Forward over Forward needs runtime activity for a dynamic call that returns `nothing`, also without a `try`.
    twice = f === cbt_dispatched_only ? set_runtime_activity(Forward) : Forward
    # On Julia 1.13, Forward over Forward cannot compile a call with a splatted list, also without a `try`.
    if VERSION < v"1.13-" || f !== cbt_splatted
        @test autodiff(twice, cbt_forward, Const(f), Duplicated(0.7, 1.0))[1] ≈ second_want atol = 1.0e-9
    end
end

@testset "Forward after a call that always throws, in a loop: $f" for (f, first_want, second_want) in CBT_LOOPS
    @test cbt_agree(f, first_want, second_want)
    for mode in CBT_FORWARD
        @test cbt_right_or_refused(cbt_result(() -> autodiff(mode, f, Duplicated(0.7, 1.0))[1]), first_want)
    end
    @test cbt_right_or_refused(cbt_result(() -> autodiff(Forward, cbt_forward, Const(f), Duplicated(0.7, 1.0))[1]), second_want)
end

# An array that is marked `Const` has no place for the derivative of the number in it. On Julia 1.10, the error for it once
# came without end if the function begins with the `try`.
@noinline cbt_put(d, a) = (d[1] = a; throw(ErrorException("x")))
@noinline cbt_put_sometimes(d, a) = (d[1] = a; a > 0.5 && throw(ErrorException("x")); nothing)
function cbt_constant_always(d, a)
    try
        cbt_put(d, a)
    catch
    end
    return d[1]
end
function cbt_constant_sometimes(d, a)
    try
        cbt_put_sometimes(d, a)
    catch
    end
    return d[1]
end
function cbt_constant_directly(d, a)
    try
        d[1] = a
        throw(ErrorException("x"))
    catch
    end
    return d[1]
end
@testset "A number in a `Const` array before the throw: $f" for f in (cbt_constant_always, cbt_constant_sometimes, cbt_constant_directly)
    @test f([0.0], 0.7) == 0.7
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Forward, f, Const([0.0]), Duplicated(0.7, 1.0))
    found = cbt_result(() -> autodiff(Reverse, f, Active, Const([0.0]), Active(0.7))[1][2])
    @test found isa Enzyme.Compiler.EnzymeRuntimeActivityError
end

@testset "Forward after a task that always throws: $f" for f in (cbt_on_task, cbt_on_threads)
    for mode in CBT_FORWARD
        @test autodiff(mode, f, Duplicated(0.7, 1.0))[1] ≈ 7.0
    end
end

# With bounds checks, `cbt_looped` once ended Julia on 1.12: a check in the `catch` named an array that only one of the two
# ways into the `try` had read.
@testset "Reverse after a call that always throws: $f" for (f, first_want, _) in (CBT_RIGHT..., CBT_LOOPS...)
    for mode in CBT_REVERSE
        @test cbt_right_or_refused(cbt_result(() -> autodiff(mode, f, Active, Active(0.7))[1][1]), first_want)
    end
end

# The `try` is in a called function.
@noinline cbt_set_integer(r, x) = (r[] = 7; error("no"))
@noinline cbt_catches_integer(r, x) = (@cbt_try(cbt_set_integer(r, x)); x)
@noinline cbt_catches_square(r, x) = (@cbt_try(cbt_square(r, x)); r[])
@noinline cbt_catches_array(b, x) = (@cbt_try(cbt_set(b, x)); nothing)
cbt_inside_integer(x) = (r = Ref(2); y = cbt_catches_integer(r, x); y * r[])
cbt_inside_square(x) = (r = Ref(2.0); y = cbt_catches_square(r, x); y * r[] * x)
cbt_inside_array(x) = (b = [3.0, 4.0]; cbt_catches_array(b, x); b[2] * x)

@testset "A called function catches the exception: $f" for (f, value, slope) in (
        (cbt_inside_integer, 4.9, 7.0), (cbt_inside_square, 0.7^5, 5 * 0.7^4), (cbt_inside_array, 0.49, 1.4),
    )
    for mode in (ForwardWithPrimal, set_runtime_activity(ForwardWithPrimal))
        @test collect(autodiff(mode, f, Duplicated(0.7, 1.0))) ≈ [slope, value]
    end
    for mode in (ReverseWithPrimal, set_runtime_activity(ReverseWithPrimal))
        found = cbt_result(() -> autodiff(mode, f, Active, Active(0.7)))
        if f === cbt_inside_integer
            @test found[1][1] ≈ slope
            @test found[2] ≈ value
        else
            @test found isa Enzyme.Compiler.EnzymeCaughtExceptionError || (found[1][1] ≈ slope && found[2] ≈ value)
        end
    end
end

# The function puts an array of the program into an object. Reverse once gave that object a new derivative, and what went
# on through one of the two names was lost.
struct CBTTwo
    v::Float64
    w::Float64
end
@noinline cbt_put(h, o) = (h.w = o; throw(CBTError(h)))
@noinline cbt_push_error(l, o) = (push!(l, o); throw(CBTError(l)))
@noinline cbt_put_and_write(h, o, x) = (o[1] = 3x; h.w = o; throw(CBTError(h)))
cbt_same(x) = (o = [x, 4.0]; h = CBTField([3.0, 4.0]); @cbt_try(cbt_put(h, o)); h.w[1] = x^2; o[1] * x)
cbt_longer(x) = (o = [x, 4.0, 5.0]; h = CBTField([3.0, 4.0]); @cbt_try(cbt_put(h, o)); h.w[1] = x^2; o[1] * x)
cbt_other_name(x) = (o = [x, 4.0]; h = CBTField([3.0, 4.0]); @cbt_try(cbt_put(h, o)); o[1] = x^2; h.w[1] * x)
cbt_in_list(x) = (o = [x]; l = [[1.0]]; @cbt_try(cbt_push_error(l, o)); l[2][1] = x^2; o[1] * x)
cbt_read_only(x) = (o = [x, 4.0]; h = CBTField([3.0, 4.0]); @cbt_try(cbt_put(h, o)); h.w[1] * x + o[1])
cbt_written_too(x) = (o = [x, 4.0]; h = CBTField([3.0, 4.0]); @cbt_try(cbt_put_and_write(h, o, x)); o[1] * x + h.w[1])
cbt_untyped_tuple(x) = (b = Any[2.0]; @cbt_try(cbt_push_error(b, (3x, x))); (b[2]::Tuple{Float64, Float64})[1] * x)
cbt_untyped_struct(x) = (b = Any[2.0]; @cbt_try(cbt_push_error(b, CBTTwo(3x, x))); (b[2]::CBTTwo).v * x)
cbt_untyped_real(x) = (b = Real[2.0]; @cbt_try(cbt_push_error(b, 3x)); (b[2]::Float64) * x)

@testset "An array or a number in an object that changed before the throw: $f" for (f, first_want, second_want) in (
        (cbt_same, 1.47, 4.2), (cbt_longer, 1.47, 4.2), (cbt_other_name, 1.47, 4.2), (cbt_in_list, 1.47, 4.2),
        (cbt_read_only, 2.4, 2.0), (cbt_written_too, 7.2, 6.0), (cbt_untyped_tuple, 4.2, 6.0), (cbt_untyped_struct, 4.2, 6.0),
        (cbt_untyped_real, 4.2, 6.0),
    )
    @test cbt_agree(f, first_want, second_want)
    for mode in CBT_REVERSE
        @test cbt_right_or_refused(cbt_result(() -> autodiff(mode, f, Active, Active(0.7))[1][1]), first_want)
    end
    # The outer derivative takes the inner one of such an array for a constant.
    @test cbt_right_or_refused(cbt_result(() -> autodiff(Forward, cbt_reverse, Const(f), Duplicated(0.7, 1.0))[1]), second_want)
    @test cbt_right_or_refused(cbt_result(() -> autodiff(Reverse, cbt_reverse, Active, Const(f), Active(0.7))[1][2]), second_want)
end

# The function makes an array of the caller shorter, and the program then adds elements again. Reverse once lost what the
# derivative held for the elements that were gone.
@noinline cbt_empty(b) = (empty!(b); error("no"))
cbt_refilled(b, x) = (y = b[3] * x; @cbt_try(cbt_empty(b)); push!(b, x); b[1] * x + y)
cbt_filled_up(b, x) = (y = b[3] * x; @cbt_try(cbt_empty(b)); push!(b, x); push!(b, 2x); push!(b, 3x); b[3] * x + y)
cbt_left_empty(b, x) = (y = b[3] * x; @cbt_try(cbt_empty(b)); y + length(b))
cbt_emptied_in_loop(b, x) = (
    s = b[3] * x; for i in 1:3
        push!(b, i * x)
        s += b[end]^2
        @cbt_try(cbt_empty(b))
    end; s
)

@testset "The function that throws made an array shorter: $f" for (f, slope) in (
        (cbt_refilled, 2.4), (cbt_filled_up, 5.2), (cbt_left_empty, 1.0), (cbt_emptied_in_loop, 20.6),
    )
    for mode in CBT_REVERSE
        b, weights = [3.0, 4.0, 1.0, 2.0], zeros(4)
        @test autodiff(mode, f, Active, Duplicated(b, weights), Active(0.7))[1][2] ≈ slope
        @test weights ≈ [0.0, 0.0, 0.7, 0.0]
        b = [3.0, 4.0, 1.0, 2.0]
        found = cbt_result(() -> autodiff(Forward, f, Duplicated(b, zeros(4)), Duplicated(0.7, 1.0))[1])
        # As the other loops, that one can be refused.
        @test f === cbt_emptied_in_loop ? cbt_right_or_refused(found, slope) : cbt_right(found, slope)
    end
end

# The function writes to the array of the caller through a new object that the error then holds, too.
@noinline cbt_store_in(h, v) = (h.w[2] = v; nothing)
@noinline cbt_new_holder(b, v, bad) = (
    if bad
        h = CBTField(b)
        cbt_store_in(h, v)
        throw(CBTError(h))
    end; nothing
)
cbt_through_holder(x, bad) = (b = [3.0, 4.0]; @cbt_try(cbt_new_holder(b, 5x, bad)); b[2] * x)

@testset "A change through a new object before the throw" begin
    for mode in CBT_FORWARD
        @test autodiff(mode, cbt_through_holder, Duplicated(0.7, 1.0), Const(true))[1] ≈ 7.0
        @test autodiff(mode, cbt_through_holder, Duplicated(0.7, 1.0), Const(false))[1] ≈ 4.0
    end
end

# The same for an object that the code which throws has made and put into one of the caller, before it writes to it.
mutable struct CBTPart
    v::Float64
end
mutable struct CBTWhole
    part::CBTPart
end
@noinline cbt_new_part(h, x, k) = (
    part = CBTPart(0.0); h.part = part; if k > 0
        part.v = 5x
        throw(DomainError(k))
    end; throw(ArgumentError("k"))
)
@noinline cbt_fill_part(part, x) = (part.v = 5x; error("no"))
@noinline cbt_new_part_filled(h, x, k) = (part = CBTPart(0.0); h.part = part; cbt_fill_part(part, x))
cbt_from_new_part(f, x, k) = (h = CBTWhole(CBTPart(3.0)); @cbt_try(f(h, x, k)); h.part.v * x)

@testset "A change of a new object that the caller gets: $f" for (f, k, want) in (
        (cbt_new_part, 1, 7.0), (cbt_new_part, 0, 0.0), (cbt_new_part_filled, 1, 7.0),
    )
    for mode in CBT_FORWARD
        @test autodiff(mode, cbt_from_new_part, Const(f), Duplicated(0.7, 1.0), Const(k))[1] ≈ want atol = 1.0e-12
    end
    found = cbt_result(() -> autodiff(Reverse, cbt_from_new_part, Active, Const(f), Active(0.7), Const(k))[1][2])
    @test cbt_right_or_refused(found, want)
end

# Code that only builds an error needs no derivative, and may have none, also if it takes several blocks after a change.
@noinline cbt_describe(x) = sum(x) > 1.0e9 ? "large" : "small"
Enzyme.EnzymeRules.forward(config, ::Const{typeof(cbt_describe)}, RT::Type, x) = error("differentiated the text of an error")
@noinline cbt_explained(y, x, bad, n) = (
    y .= 2 .* x; if bad
        throw(CBTError(n > 9 ? cbt_describe(x) : "bad"))
    end; nothing
)
@noinline cbt_explained_in_loop(y, x, bad, n) = (
    for i in eachindex(y)
        y[i] = 2x[i]
        (bad && i == n) && throw(CBTError(x[i] > 0.1 ? cbt_describe(x) : "bad"))
    end; nothing
)
const CBT_EXPLAINED = Any[cbt_explained]
cbt_caught(f, x, bad, n) = (
    y = [0.0, 0.0]; try
        f(y, [x, x], bad, n)
    catch e
        e isa CBTError || rethrow()
    end; (y[1] + y[2]) * x
)
cbt_text(x, bad, n) = cbt_caught(cbt_explained, x, bad, n)
cbt_text_dispatched(x, bad, n) = cbt_caught(CBT_EXPLAINED[1], x, bad, n)
cbt_text_in_loop(x, bad, n) = cbt_caught(cbt_explained_in_loop, x, bad, n)
cbt_text_not_caught(y, x, bad, n) = (cbt_explained(y, x, bad, n); nothing)

@testset "The text of an error needs no derivative: $f" for (f, bad, n) in (
        (cbt_text, true, 10), (cbt_text, true, 1), (cbt_text, false, 10), (cbt_text_dispatched, true, 10),
        (cbt_text_in_loop, true, 1), (cbt_text_in_loop, true, 2), (cbt_text_in_loop, true, 3),
    )
    want = f === cbt_text_in_loop && n == 1 ? 2.8 : 5.6
    @test autodiff(Forward, f, Duplicated(0.7, 1.0), Const(bad), Const(n))[1] ≈ want
end
@testset "The text of an error that nobody catches" begin
    y, dy = zeros(2), zeros(2)
    x, dx = [0.7, 0.8], [1.0, 1.0]
    @test_throws CBTError autodiff(Forward, cbt_text_not_caught, Duplicated(y, dy), Duplicated(x, dx), Const(true), Const(10))
    @test dy ≈ [2.0, 2.0]
end

# Growing an array can throw, but the checks themselves do not write to the log.
const CBT_LOG = Any[]
cbt_append(x) = (push!(CBT_LOG, "last"); x * x)
cbt_prepend(x) = (pushfirst!(CBT_LOG, "first"); x * x)

@testset "Forward through a constant log" begin
    empty!(CBT_LOG)
    @test cbt_forward(cbt_append, 1.5) == 3.0
    @test cbt_forward(cbt_prepend, 1.5) == 3.0
    @test CBT_LOG == ["first", "last"]
    empty!(CBT_LOG)
end
