using Enzyme, Test
using Enzyme: EnzymeRules

# An error can hold an array of the function that threw it, such as the array in a `BoundsError`. If the function
# of a custom rule catches the error, it can write to the array through it. The rule got the array as `Const` then,
# and the derivative of what was written was lost without an error.

const RCEStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct RCEHeld <: Exception
    b::Vector{Float64}
end
struct RCEPair
    b::Vector{Float64}
    n::Int
end

# These leave `a` in each element of `x`, reached through an error that they catch.
@noinline function rce_bounds(x, a)
    try
        x[10]
    catch err
        fill!((err::BoundsError).a::Vector{Float64}, a)
    end
    return a
end
@noinline function rce_own(x, a)
    try
        throw(RCEHeld(x))
    catch err
        fill!((err::RCEHeld).b, a)
    end
    return a
end
# The error exists before the branch that throws it.
@noinline function rce_made_before(x, a)
    made = RCEHeld(x)
    try
        length(x) > 2 && throw(made)
    catch err
        fill!((err::RCEHeld).b, a)
    end
    return a
end
@noinline rce_get(x, i) = x[i]
@noinline function rce_helper_throws(x, a)
    try
        rce_get(x, 10)
    catch err
        fill!((err::BoundsError).a::Vector{Float64}, a)
    end
    return a
end
@noinline rce_put!(err, a) = (fill!(err.a::Vector{Float64}, a); nothing)
@noinline function rce_helper_writes(x, a)
    try
        x[10]
    catch err
        rce_put!(err::BoundsError, a)
    end
    return a
end
@noinline function rce_stack(x, a)
    try
        x[10]
    catch
        fill!((first(current_exceptions()).exception::BoundsError).a::Vector{Float64}, a)
    end
    return a
end
# The compiler does not know the type of the error, so the runtime reads its field.
@noinline function rce_untyped(x, a)
    try
        rce_get(x, 10)
    catch err
        fill!(err.a::Vector{Float64}, a)
    end
    return a
end
@noinline function rce_catching(x)
    try
        x[10]
    catch err
        return err
    end
    return nothing
end
@noinline rce_returned(x, a) = (fill!((rce_catching(x)::BoundsError).a::Vector{Float64}, a); a)
# The inner `catch` throws the error again.
@noinline function rce_nested(x, a)
    try
        try
            x[10]
        catch
            rethrow()
        end
    catch err
        fill!((err::BoundsError).a::Vector{Float64}, a)
    end
    return a
end
# A function that is not inlined makes the error, before the `try`.
@noinline rce_make(x) = RCEHeld(x)
@noinline function rce_made_by_helper(x, a)
    made = rce_make(x)
    try
        length(x) > 2 && throw(made)
    catch err
        fill!((err::RCEHeld).b, a)
    end
    return a
end
# The error goes from one function to another, and the compiler does not know its type.
@noinline rce_returned_untyped(x, a) = (fill!(rce_catching(x).a::Vector{Float64}, a); a)
@noinline rce_put_untyped!(@nospecialize(err), a) = (fill!(err.a::Vector{Float64}, a); nothing)
@noinline function rce_passed_untyped(x, a)
    try
        x[10]
    catch err
        rce_put_untyped!(err, a)
    end
    return a
end
# The function that writes reads the error itself.
@noinline rce_read_and_put!(a) = (fill!((first(current_exceptions()).exception::BoundsError).a::Vector{Float64}, a); nothing)
@noinline function rce_helper_reads(x, a)
    try
        x[10]
    catch
        rce_read_and_put!(a)
    end
    return a
end
# The error holds the number, too, and a helper gets nothing else.
struct RCEBoth <: Exception
    b::Vector{Float64}
    a::Float64
end
mutable struct RCEChanging <: Exception
    b::Vector{Float64}
    a::Float64
end
struct RCEArrays <: Exception
    b::Vector{Float64}
    c::Vector{Float64}
end
@noinline rce_put_own!(err) = (fill!(err.b, err.a); nothing)
@noinline function rce_both(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        err isa RCEBoth && rce_put_own!(err)
    end
    return a
end
@noinline function rce_both_untyped(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        rce_put_own!(err)
    end
    return a
end
@noinline function rce_both_hidden(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        Base.inferencebarrier(rce_put_own!)(Base.inferencebarrier(err))
    end
    return a
end
@noinline rce_set!(err, a) = (err.a = a; nothing)
@noinline function rce_both_changed(x, a)
    made = RCEChanging(x, 0.0)
    try
        rce_set!(made, a)
        throw(made)
    catch err
        err isa RCEChanging && rce_put_own!(err)
    end
    return a
end
@noinline rce_hand_on!(err) = (rce_put_own!(err); nothing)
@noinline function rce_both_handed_on(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        err isa RCEBoth && rce_hand_on!(err)
    end
    return a
end
@noinline rce_throw_both(x, a) = throw(RCEBoth(x, a))
@noinline function rce_both_thrown_by_helper(x, a)
    try
        rce_throw_both(x, a)
    catch err
        err isa RCEBoth && rce_put_own!(err)
    end
    return a
end
@noinline function rce_catching_both(x, a)
    try
        rce_throw_both(x, a)
    catch err
        return err
    end
end
@noinline rce_both_returned(x, a) = (rce_put_own!(rce_catching_both(x, a)::RCEBoth); a)
@noinline rce_read_and_put_own!() = (rce_put_own!(first(current_exceptions()).exception::RCEBoth); nothing)
@noinline function rce_both_read_by_helper(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_read_and_put_own!()
    end
    return a
end
# The number is in a part of the error, which is stored inline, and the field may hold something else.
struct RCEPart
    b::Vector{Float64}
    a::Float64
end
struct RCEOuter <: Exception
    n::Int
    part::RCEPart
end
@noinline function rce_both_inline(x, a)
    try
        throw(RCEOuter(1, RCEPart(x, a)))
    catch err
        err isa RCEOuter && fill!(err.part.b, err.part.a)
    end
    return a
end
struct RCEMaybe <: Exception
    b::Vector{Float64}
    a::Union{Float64, Nothing}
end
@noinline function rce_both_optional(x, a)
    try
        throw(RCEMaybe(x, a))
    catch err
        err isa RCEMaybe && err.a isa Float64 && fill!(err.b, err.a::Float64)
    end
    return a
end
# An array of integers that the error holds beside a number gets no derivative.
struct RCECounts <: Exception
    b::Vector{Int}
    n::Int
    a::Float64
end
@noinline function rce_counts(c, a)
    try
        throw(RCECounts(c, 7, a))
    catch err
        err isa RCECounts && fill!(err.b, err.n)
    end
    return a
end
@noinline function rce_both_twice(x, a)
    for _ in 1:2
        try
            throw(RCEBoth(x, a))
        catch err
            err isa RCEBoth && rce_put_own!(err)
        end
    end
    return a
end
# The error holds nothing but the number.
struct RCENumber <: Exception
    a::Float64
end
@noinline function rce_number(x, a)
    try
        throw(RCENumber(a))
    catch err
        err isa RCENumber && fill!(x, err.a)
    end
    return a
end
# The error holds the numbers in another array.
@noinline function rce_arrays(x, a)
    y = [a, a, a]
    try
        throw(RCEArrays(x, y))
    catch err
        err isa RCEArrays && copyto!(err.b, err.c)
    end
    return a
end
@noinline rce_copy_over!(b, c) = (foreach(i -> b[i] = c[i], eachindex(b)); nothing)
@noinline function rce_arrays_helper(x, a)
    y = [a, a, a]
    try
        throw(RCEArrays(x, y))
    catch err
        err isa RCEArrays && rce_copy_over!(err.b, err.c)
    end
    return a
end

# What comes before the throw is a write, too, if the function goes on after it.
@noinline rce_fill_and_throw!(x, a) = (fill!(x, a); throw(ArgumentError("no")))
@noinline function rce_throws_after(x, a)
    try
        rce_fill_and_throw!(x, a)
    catch
    end
    return a
end
@noinline function rce_throws_after_loop(x, a)
    try
        for i in eachindex(x)
            x[i] = a
        end
        throw(ArgumentError("no"))
    catch
    end
    return a
end
@noinline function rce_throws_in_branch(x, a)
    try
        if length(x) > 2
            fill!(x, a)
            throw(ArgumentError("no"))
        end
    catch
    end
    return a
end
@noinline rce_throw_further_down!(x, a) = rce_fill_and_throw!(x, a)
@noinline function rce_throws_two_down(x, a)
    try
        rce_throw_further_down!(x, a)
    catch
    end
    return a
end
@noinline rce_some_throw!(x, a) = (length(x) > 2 && rce_fill_and_throw!(x, a); nothing)
@noinline function rce_helper_throws_in_branch(x, a)
    try
        rce_some_throw!(x, a)
    catch
    end
    return a
end
@noinline function rce_catches_inside!(x, a)
    try
        rce_fill_and_throw!(x, a)
    catch
    end
    return nothing
end
@noinline rce_helper_catches(x, a) = (rce_catches_inside!(x, a); a)
# The `finally` throws the error again.
@noinline function rce_throws_past_finally(x, a)
    try
        try
            rce_fill_and_throw!(x, a)
        finally
            length(x)
        end
    catch
    end
    return a
end
@noinline rce_unpack_and_throw!(t) = rce_fill_and_throw!(t[1], t[2])
@noinline function rce_throws_with_tuple(x, a)
    try
        rce_unpack_and_throw!((x, a))
    catch
    end
    return a
end
@noinline rce_put_own_and_throw!(err) = (rce_put_own!(err); throw(ArgumentError("no")))
@noinline function rce_throws_on_error(x, a)
    try
        try
            throw(RCEBoth(x, a))
        catch err
            err isa RCEBoth && rce_put_own_and_throw!(err)
        end
    catch
    end
    return a
end
# Something else than the error that the function throws itself may be caught, so its type is not known.
struct RCEOther <: Exception
    n::Int
end
@noinline rce_fill_bounds!(err, a) = (err isa BoundsError && fill!(err.a::Vector{Float64}, a); nothing)
@noinline function rce_other_error(x, a)
    try
        length(x) > 100 && throw(RCEOther(1))
        Base.inferencebarrier(rce_get)(x, 10)
    catch err
        Base.inferencebarrier(rce_fill_bounds!)(err, a)
    end
    return a
end
@noinline rce_fill_held!(err, a) = (err isa RCEHeld && fill!(err.b, a); nothing)
@noinline function rce_rethrown(x, a)
    try
        try
            throw(RCEOther(1))
        catch
            rethrow(RCEHeld(x))
        end
    catch err
        Base.inferencebarrier(rce_fill_held!)(err, a)
    end
    return a
end
# A helper puts the array into memory that the function goes on to use, and then throws.
@noinline rce_give_and_throw!(r, x) = (r[] = x; throw(ArgumentError("no")))
@noinline function rce_given_before_throw(x, a)
    r = Ref(zeros(3))
    try
        rce_give_and_throw!(r, x)
    catch
        fill!(r[], a)
    end
    return a
end
# Helpers make the error and put the number there, before the `try`.
@noinline rce_make_changing(x) = RCEChanging(x, 0.0)
@noinline function rce_made_and_set(x, a)
    made = rce_make_changing(x)
    rce_set!(made, a)
    try
        throw(made)
    catch err
        err isa RCEChanging && rce_put_own!(err)
    end
    return a
end
# A helper gets the error from Julia, writes and then throws, or has a `try` of its own, which `@warn` makes.
@noinline rce_current() = first(current_exceptions()).exception::RCEBoth
@noinline rce_read_and_throw!() = (rce_put_own!(rce_current()); throw(ArgumentError("no")))
@noinline function rce_helper_reads_and_throws(x, a)
    try
        try
            throw(RCEBoth(x, a))
        catch
            rce_read_and_throw!()
        end
    catch
    end
    return a
end
# The number in the error comes from the array and from `a`.
@noinline function rce_mixes_old(x, a)
    try
        throw(RCEBoth(x, 0 * x[end] + a))
    catch err
        err isa RCEBoth && rce_put_own!(err)
    end
    return a
end
# The function takes the array into a variable or a `Ref` before it throws, and writes afterwards.
@noinline function rce_assigned_before_throw(x, a)
    y = zeros(3)
    try
        if length(x) > 2
            y = x
            throw(ArgumentError("no"))
        end
    catch
    end
    fill!(y, a)
    return a
end
@noinline function rce_kept_before_throw(x, a)
    r = Ref(zeros(3))
    try
        if length(x) > 2
            r[] = x
            throw(ArgumentError("no"))
        end
    catch
    end
    fill!(r[], a)
    return a
end
# Here, a helper only returns the error, which Julia puts into the stack frame of the function.
@noinline function rce_gets_current(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        err = rce_current()
        fill!(err.b, err.a)
    end
    return a
end
@noinline function rce_read_and_log!()
    err = first(current_exceptions()).exception::RCEBoth
    @warn "restoring"
    fill!(err.b, err.a)
    return nothing
end
@noinline function rce_helper_reads_and_logs(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_read_and_log!()
    end
    return a
end
# A helper only gets the address of the numbers.
@noinline function rce_store_and_throw!(p::Ptr{Float64}, n, a)
    for i in 1:n
        unsafe_store!(p, a, i)
    end
    throw(ArgumentError("no"))
end
@noinline function rce_throws_after_address(x, a)
    try
        GC.@preserve x rce_store_and_throw!(pointer(x), length(x), a)
    catch
    end
    return a
end
# A helper fetches the error itself. Here it does so in a `catch` of its own, where `current_exceptions()` also gives the errors
# that its callers caught.
rce_first_error() = first(current_exceptions()).exception
@noinline function rce_fetch_in_catch!()
    try
        error("second")
    catch
        err = rce_first_error()::RCEBoth
        fill!(err.b, err.a)
    end
    return nothing
end
@noinline function rce_fetches_in_catch(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fetch_in_catch!()
    end
    return a
end
@noinline function rce_fetches_outer(x, a)
    try
        try
            throw(RCEBoth(x, a))
        catch
            error("second")
        end
    catch
        err = rce_first_error()::RCEBoth
        fill!(err.b, err.a)
    end
    return a
end
# It gets the array, and takes the number from the error.
@noinline rce_fetch_number!(x) = (fill!(x, (rce_first_error()::RCENumber).a); nothing)
@noinline rce_fetch_number_below!(x) = (rce_fetch_number!(x); nothing)
@noinline function rce_fetches_number(x, a)
    try
        throw(RCENumber(a))
    catch
        rce_fetch_number!(x)
    end
    return a
end
@noinline function rce_fetches_number_below(x, a)
    try
        throw(RCENumber(a))
    catch
        rce_fetch_number_below!(x)
    end
    return a
end
# It puts the array of the error into memory of its caller, which then writes there.
@noinline rce_keep_fetched!(r) = (r[] = (rce_first_error()::RCEHeld).b; nothing)
@noinline rce_keep_fetched_below!(r) = (rce_keep_fetched!(r); nothing)
@noinline function rce_fetches_into_ref(x, a)
    r = Ref(zeros(3))
    try
        throw(RCEHeld(x))
    catch
        rce_keep_fetched!(r)
    end
    fill!(r[], a)
    return a
end
@noinline function rce_fetches_into_ref_below(x, a)
    r = Ref(zeros(3))
    try
        throw(RCEHeld(x))
    catch
        rce_keep_fetched_below!(r)
    end
    fill!(r[], a)
    return a
end
# Julia only finds the helper at run time.
@noinline rce_fetch_bounds!(a) = (fill!((rce_first_error()::BoundsError).a, a); nothing)
@noinline rce_fetch_bounds_below!(a) = (Base.inferencebarrier(rce_fetch_bounds!)(a); nothing)
@noinline rce_fetch_both!() = (err = rce_first_error()::RCEBoth; fill!(err.b, err.a); nothing)
@noinline rce_fetch_array() = (rce_first_error()::RCEHeld).b
@noinline function rce_fetches_untyped(x, a)
    try
        x[10]
    catch
        Base.inferencebarrier(rce_fetch_bounds!)(a)
    end
    return a
end
@noinline function rce_fetches_untyped_below(x, a)
    try
        x[10]
    catch
        rce_fetch_bounds_below!(a)
    end
    return a
end
@noinline function rce_fetches_both_untyped(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        Base.inferencebarrier(rce_fetch_both!)()
    end
    return a
end
@noinline function rce_fetches_array_untyped(x, a)
    try
        throw(RCEHeld(x))
    catch
        fill!(Base.inferencebarrier(rce_fetch_array)()::Vector{Float64}, a)
    end
    return a
end
@noinline function rce_fetches_number_untyped(x, a)
    try
        throw(RCENumber(a))
    catch
        Base.inferencebarrier(rce_fetch_number!)(x)
    end
    return a
end
# The field of a `BoundsError` can be anything, and the code does not say that it is a `Vector{Float64}`.
@noinline function rce_field_untyped(x, a)
    try
        x[10]
    catch err
        fill!(err.a, a)
    end
    return a
end
@noinline rce_fill_field!(err, a) = (fill!(err.a, a); nothing)
@noinline function rce_field_untyped_below(x, a)
    try
        x[10]
    catch err
        rce_fill_field!(err, a)
    end
    return a
end
# One of Julia's own functions calls the helper.
@noinline function rce_fetches_in_foreach(x, a)
    try
        x[10]
    catch
        Base.inferencebarrier(foreach)(rce_fetch_bounds!, [a])
    end
    return a
end
# It takes the error out of the list in other ways. Julia does not know the type of an entry, nor of anything in it.
@noinline rce_fetch_entry!() = (err = first(current_exceptions())[1]; fill!(err.b, err.a); nothing)
@noinline rce_fetch_pair!() = ((err, trace) = first(current_exceptions()); fill!(err.b, err.a); nothing)
@noinline function rce_fetch_each!()
    for entry in current_exceptions()
        fill!(entry.exception.b, entry.exception.a)
    end
    return nothing
end
@noinline rce_fill_entry!(entry, a) = (fill!(entry.exception.b, a); nothing)
@noinline function rce_fetches_entry(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fetch_entry!()
    end
    return a
end
@noinline function rce_fetches_pair(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fetch_pair!()
    end
    return a
end
@noinline function rce_fetches_each(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fetch_each!()
    end
    return a
end
@noinline function rce_passes_entry(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fill_entry!(first(current_exceptions()), a)
    end
    return a
end
# The error holds the array in something else, or the program also throws an error with a field of the same name.
struct RCEAny <: Exception
    held::Any
end
struct RCENumbered <: Exception
    a::Int
end
@noinline function rce_held_in_tuple(x, a)
    try
        throw(RCEAny((x, 1)))
    catch err
        err isa RCEAny && fill!(err.held[1]::Vector{Float64}, a)
    end
    return a
end
@noinline function rce_held_as_argument(x, a)
    try
        Base.inferencebarrier(sin)(x)
    catch err
        err isa MethodError && fill!(err.args[1]::Vector{Float64}, a)
    end
    return a
end
@noinline function rce_same_field(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        x[10]
    catch err
        fill!(err.a::Vector{Float64}, a)
    end
    return a
end
# There is a method for each error.
@noinline rce_handle!(::RCENumbered, a) = nothing
@noinline rce_handle!(err::BoundsError, a) = (fill!(err.a::Vector{Float64}, a); nothing)
@noinline rce_handle!(err::RCEHeld, a) = (fill!(err.b, a); nothing)
@noinline rce_handle!(err::RCEBoth, a) = (fill!(err.b, a); nothing)
@noinline function rce_method_of_bounds(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        x[10]
    catch err
        rce_handle!(err, a)
    end
    return a
end
@noinline function rce_method_of_either(x, a)
    try
        length(x) > 100 && throw(RCEHeld(x))
        throw(RCEBoth(x, 1.0))
    catch err
        rce_handle!(err, a)
    end
    return a
end
# A helper fetches the error of its caller in a `catch` of its own, by a call that Julia resolves at run time.
@noinline function rce_fetch_both_in_catch!()
    try
        error("second")
    catch
        Base.inferencebarrier(rce_fetch_both!)()
    end
    return nothing
end
@noinline function rce_fetches_untyped_in_catch(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fetch_both_in_catch!()
    end
    return a
end
# A helper puts the array into memory of its caller, and is called twice.
@noinline rce_put_first!(r) = (r[] = (rce_first_error()::RCEBoth).b; nothing)
@noinline rce_keep_twice!(r, s) = (rce_put_first!(r); rce_put_first!(s); nothing)
@noinline function rce_fetches_twice(x, a)
    r, s = Ref(zeros(3)), Ref(zeros(3))
    try
        throw(RCEBoth(x, a))
    catch
        rce_keep_twice!(r, s)
    end
    fill!(s[], a)
    return a
end
# The array in the error is another one with the same numbers.
@noinline function rce_wrapped(x, a)
    GC.@preserve x begin
        y = unsafe_wrap(Array, pointer(x), length(x))
        try
            throw(RCEBoth(y, a))
        catch err
            err isa RCEBoth && fill!(err.b, err.a)
        end
    end
    return a
end
# Julia knows neither the method nor what it returns.
@noinline rce_array(err::RCEBoth) = err.b
@noinline rce_array(err::RCEHeld) = err.b
@noinline rce_array(err::BoundsError) = err.a::Vector{Float64}
@noinline rce_array(::RCENumbered) = zeros(3)
@noinline rce_fill_array!(@nospecialize(err), a) = (fill!(rce_array(err)::Vector{Float64}, a); nothing)
@noinline function rce_array_by_method(x, a)
    try
        length(x) > 100 && x[200] > 0 && return a
        throw(RCEBoth(x, a))
    catch err
        rce_fill_array!(err, a)
    end
    return a
end
@noinline function rce_field_by_latest(x, a)
    try
        length(x) > 100 && x[200] > 0 && return a
        throw(RCEBoth(x, a))
    catch err
        fill!(Base.invokelatest(getproperty, err, :b)::Vector{Float64}, a)
    end
    return a
end
# A helper gets an entry of the list of errors.
@noinline rce_fill_first!(entry, a) = (fill!(entry[1].b::Vector{Float64}, a); nothing)
@noinline function rce_hands_on_entry(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_fill_first!(first(current_exceptions()), a)
    end
    return a
end
# The number is in the error that was caught first.
@noinline function rce_number_in_errors()
    for entry in current_exceptions()
        entry.exception isa RCENumber && return entry.exception
    end
    return nothing
end
@noinline rce_fill_from_errors!(x) = (fill!(x, (rce_number_in_errors()::RCENumber).a); nothing)
@noinline function rce_fill_in_catch!(x)
    try
        error("second")
    catch
        rce_fill_from_errors!(x)
    end
    return nothing
end
@noinline function rce_number_of_caller(x, a)
    try
        throw(RCENumber(a))
    catch
        rce_fill_in_catch!(x)
    end
    return a
end
@noinline function rce_number_of_first(x, a)
    try
        throw(RCENumber(a))
    catch
        try
            error("second")
        catch
            rce_fill_from_errors!(x)
        end
    end
    return a
end
# Helpers that call each other, or themselves.
@noinline rce_put_even!(r, n) = (r[] = (rce_first_error()::RCEBoth).b; n > 0 && rce_put_odd!(r, n - 1); nothing)
@noinline rce_put_odd!(r, n) = (n > 0 && rce_put_even!(r, n - 1); nothing)
@noinline rce_put_both!(r, s) = (rce_put_even!(r, 2); rce_put_odd!(s, 1); nothing)
@noinline function rce_helpers_in_turn(x, a)
    r, s = Ref(zeros(3)), Ref(zeros(3))
    try
        throw(RCEBoth(x, a))
    catch
        rce_put_both!(r, s)
    end
    fill!(s[], a)
    return a
end
@noinline rce_put_again!(r, n) = (rce_put_first!(r); n > 0 && rce_put_again!(r, n - 1); nothing)
@noinline function rce_helper_in_itself(x, a)
    r = Ref(zeros(3))
    try
        throw(RCEBoth(x, a))
    catch
        rce_put_again!(r, 2)
    end
    fill!(r[], a)
    return a
end
# Julia knows a type of the field, but not which array it is.
struct RCEAbstract <: Exception
    b::AbstractVector{Float64}
end
@noinline rce_fill_field_b!(@nospecialize(err), a) = (fill!(err.b, a); nothing)
@noinline function rce_abstract_field(x, a)
    try
        throw(RCEAbstract(x))
    catch err
        rce_fill_field_b!(err, a)
    end
    return a
end
# The helper that makes the call has no `catch`.
@noinline rce_fetch_number_later!(x) = (Base.inferencebarrier(rce_fetch_number!)(x); nothing)
@noinline function rce_fetches_number_later(x, a)
    try
        throw(RCENumber(a))
    catch
        rce_fetch_number_later!(x)
    end
    return a
end
# A helper gets the error, and then the array.
@noinline rce_fill_any!(x::Vector{Float64}, a) = (fill!(x, a); nothing)
@noinline rce_fill_any!(::RCEHeld, a) = nothing
@noinline rce_fill_any!(::BoundsError, a) = nothing
@noinline rce_fill_any!(::RCENumbered, a) = nothing
@noinline rce_fill_any!(::RCENumber, a) = nothing
@noinline rce_hand_any!(@nospecialize(val), a) = (rce_fill_any!(val, a); nothing)
@noinline function rce_error_and_array(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        throw(RCEHeld(x))
    catch err
        rce_hand_any!(err, a)
        rce_hand_any!(err.b, a)
    end
    return a
end
# The array comes from the error by the number of its field, or from a helper that may also return the error.
@noinline function rce_field_by_number(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        throw(RCEHeld(x))
    catch err
        rce_fill_any!(getfield(err, 1), a)
    end
    return a
end
@noinline rce_unwrap(@nospecialize(err)) = err isa RCEHeld ? err.b : err
@noinline function rce_field_or_error(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        throw(RCEHeld(x))
    catch err
        rce_fill_any!(rce_unwrap(err), a)
    end
    return a
end
const RCEWritesByMethod = Union{
    typeof(rce_field_by_number), typeof(rce_field_or_error),
    typeof(rce_array_by_method), typeof(rce_field_by_latest), typeof(rce_hands_on_entry), typeof(rce_number_of_caller),
    typeof(rce_number_of_first), typeof(rce_helpers_in_turn), typeof(rce_helper_in_itself), typeof(rce_abstract_field),
    typeof(rce_fetches_number_later), typeof(rce_error_and_array),
}
const RCEWritesFetched = Union{
    typeof(rce_fetches_in_catch), typeof(rce_fetches_outer), typeof(rce_fetches_number), typeof(rce_fetches_number_below),
    typeof(rce_fetches_into_ref), typeof(rce_fetches_into_ref_below), typeof(rce_fetches_untyped),
    typeof(rce_fetches_untyped_below), typeof(rce_fetches_both_untyped), typeof(rce_fetches_array_untyped),
    typeof(rce_fetches_number_untyped), typeof(rce_field_untyped), typeof(rce_field_untyped_below),
    typeof(rce_fetches_in_foreach), typeof(rce_wrapped), typeof(rce_fetches_entry), typeof(rce_fetches_pair),
    typeof(rce_fetches_each), typeof(rce_passes_entry), typeof(rce_held_in_tuple), typeof(rce_held_as_argument),
    typeof(rce_same_field), typeof(rce_method_of_bounds), typeof(rce_method_of_either),
    typeof(rce_fetches_untyped_in_catch), typeof(rce_fetches_twice),
}
const RCEWritesReviewed = Union{
    typeof(rce_other_error), typeof(rce_rethrown), typeof(rce_given_before_throw), typeof(rce_made_and_set),
    typeof(rce_helper_reads_and_throws), typeof(rce_helper_reads_and_logs), typeof(rce_gets_current),
    typeof(rce_mixes_old), typeof(rce_kept_before_throw),
}
const RCEWritesBoth = Union{
    typeof(rce_both), typeof(rce_both_untyped), typeof(rce_both_hidden), typeof(rce_both_changed),
    typeof(rce_both_handed_on), typeof(rce_both_thrown_by_helper), typeof(rce_both_returned),
    typeof(rce_both_read_by_helper), typeof(rce_both_twice), typeof(rce_both_inline), typeof(rce_both_optional), typeof(rce_arrays), typeof(rce_arrays_helper),
    typeof(rce_throws_on_error),
}
const RCEWritesPlainly = Union{
    typeof(rce_assigned_before_throw),
    typeof(rce_number), typeof(rce_throws_after_address),
    typeof(rce_throws_after), typeof(rce_throws_after_loop), typeof(rce_throws_in_branch), typeof(rce_throws_two_down),
    typeof(rce_helper_throws_in_branch), typeof(rce_helper_catches), typeof(rce_throws_past_finally),
    typeof(rce_throws_with_tuple),
}
const RCEWrites = Union{
    RCEWritesBoth, RCEWritesPlainly, RCEWritesReviewed, RCEWritesFetched, RCEWritesByMethod,
    typeof(rce_bounds), typeof(rce_own), typeof(rce_made_before), typeof(rce_helper_throws),
    typeof(rce_helper_writes), typeof(rce_stack), typeof(rce_untyped), typeof(rce_returned), typeof(rce_nested),
    typeof(rce_made_by_helper), typeof(rce_helper_reads), typeof(rce_returned_untyped), typeof(rce_passed_untyped),
}

# These write nothing, so the rule still gets `Const`.
@noinline rce_checks(x, a) = (length(x) > 100 ? x[length(x) + 1] : x[1]; a)
@noinline function rce_ignores(x, a)
    try
        x[10]
    catch
    end
    return a
end
@noinline function rce_looks(x, a)
    try
        x[10]
    catch err
        err isa BoundsError || rethrow()
    end
    return a
end
@noinline function rce_finally(x, a)
    try
        x[2]
    finally
        length(x)
    end
    return a
end
# A log message has a `try` of its own, which reads its error.
@noinline rce_logs(x, a) = (x[1] > 1.0e9 && @warn("large", a); x[1] + x[2] > 1.0e9 ? x[10] : a)
# So does one that reads the array.
@noinline rce_logs_array(x, a) = (x[1] > 1.0e9 && @warn("large", v = x[1], total = sum(x)); a)
# The error itself goes into the message.
@noinline function rce_logs_error(x, a)
    try
        x[10]
    catch err
        @warn "failed" err
    end
    return a
end
@noinline function rce_logs_exception(x, a)
    try
        x[10]
    catch err
        @error "failed" exception = (err, catch_backtrace())
    end
    return a
end
@noinline function rce_prints(x, a)
    try
        x[10]
    catch err
        showerror(devnull, err)
        println(devnull, err)
    end
    return a
end
# The error holds a number as well.
@noinline rce_sum_own(err) = err.a * sum(err.b)
@noinline function rce_both_read(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        return err isa RCEBoth && rce_sum_own(err) > 1.0e9 ? 2a : a
    end
end
@noinline function rce_both_logged(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        @warn "failed" err
        @error "failed" exception = (err, catch_backtrace())
        showerror(devnull, err)
    end
    return a
end
# The numbers that a helper puts into the array are those of the array.
@noinline rce_keep!(b) = (foreach(i -> b[i] = 0.5 * (2.0 * b[i]), eachindex(b)); nothing)
@noinline rce_keep_own!(err) = (rce_keep!(err.b); nothing)
@noinline function rce_held_kept(x, a)
    try
        throw(RCEHeld(x))
    catch err
        err isa RCEHeld && rce_keep_own!(err)
    end
    return a
end
@noinline function rce_both_kept(x, a)
    try
        throw(RCEBoth(x, a))
    catch err
        err isa RCEBoth && rce_keep!(err.b)
    end
    return a
end
# A helper throws after it wrote a number without a derivative, or into an array of its own.
@noinline rce_reset_and_throw!(x) = (x[1] = 10.0; throw(ArgumentError("no")))
@noinline function rce_throws_after_reset(x, a)
    try
        rce_reset_and_throw!(x)
    catch
    end
    return a
end
@noinline rce_throw_copy(x, a) = (y = copy(x); fill!(y, a); throw(RCEHeld(y)))
@noinline function rce_throws_copy(x, a)
    try
        rce_throw_copy(x, a)
    catch
    end
    return a
end
@noinline rce_throw_message(x, a) = throw(ArgumentError("bad number $a beside $(length(x)) numbers"))
@noinline function rce_throws_message(x, a)
    try
        rce_throw_message(x, a)
    catch
    end
    return a
end
@noinline rce_half_own(err) = 0.5 * sum(err.b)
@noinline function rce_reads_current(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        err = rce_current()
        rce_half_own(err) > 1.0e9 && print(err.a)
    end
    return a
end
# The error holds the array and a number from it, and a helper puts that number back.
@noinline rce_undo!(err) = (err.b[1] = err.a; nothing)
@noinline function rce_undone(x, a)
    old = x[1]
    try
        throw(RCEBoth(x, old))
    catch err
        err isa RCEBoth && rce_undo!(err)
    end
    return a
end
# Nothing catches the error of the helper, and nothing was written if the function returns.
@noinline function rce_throws_in_finally(x, a)
    try
        a > 1.0e9 && rce_fill_and_throw!(x, a)
    finally
        length(x)
    end
    return a
end
# The helper only writes the number into the text of the error.
struct RCENamed <: Exception
    b::Vector{Float64}
    text::String
end
@noinline rce_refuse(x, a) = throw(RCENamed(x, "bad number $a"))
@noinline function rce_named(x, a)
    try
        rce_refuse(x, a)
    catch
    end
    return a
end
# Julia puts the number of elements into a box for the error.
struct RCECounted <: Exception
    b::Vector{Float64}
    n::Any
end
@noinline rce_throws_count(x) = throw(RCECounted(x, length(x)))
@noinline function rce_counted(x, a)
    try
        length(x) > 1 && rce_throws_count(x)
    catch
    end
    return a
end
# The text of the error has an integer in it.
@noinline rce_refuse_length(x) = throw(RCENamed(x, "bad length $(length(x))"))
@noinline function rce_named_length(x, a)
    try
        rce_refuse_length(x)
    catch
    end
    return a
end
# The number is read at an index that is only known at run time, or computed from nothing but the array.
@noinline rce_undo_last!(err) = (err.b[end] = err.a; nothing)
@noinline function rce_undone_last(x, a)
    old = x[end]
    try
        throw(RCEBoth(x, old))
    catch err
        err isa RCEBoth && rce_undo_last!(err)
    end
    return a
end
@noinline rce_undo_sum!(err) = (err.b[1] = err.a - err.b[2] - err.b[3]; nothing)
@noinline function rce_undone_sum(x, a)
    old = sum(x)
    try
        throw(RCEBoth(x, old))
    catch err
        err isa RCEBoth && rce_undo_sum!(err)
    end
    return a
end
# A helper fetches the error itself, and writes nothing into the array.
const RCE_COUNT = Ref(0)
@noinline rce_count_errors!() = (RCE_COUNT[] += length(current_exceptions()); nothing)
@noinline function rce_counts_errors(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_count_errors!()
    end
    return a
end
@noinline function rce_count_in_catch!()
    try
        error("second")
    catch
        RCE_COUNT[] += length(current_exceptions())
    end
    return nothing
end
@noinline function rce_counts_in_catch(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_count_in_catch!()
    end
    return a
end
@noinline rce_count!(n) = (RCE_COUNT[] += n; nothing)
@noinline function rce_counts_untyped(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        Base.inferencebarrier(rce_count!)(1)
    end
    return a
end
@noinline rce_name_fetched!(r) = (r[] = string(nameof(typeof(rce_first_error()))); nothing)
@noinline function rce_names_fetched(x, a)
    r = Ref("")
    try
        throw(RCEBoth(x, a))
    catch
        rce_name_fetched!(r)
    end
    isempty(r[]) && return zero(a)
    return a
end
@noinline rce_look_and_fetch(x) = (RCE_COUNT[] += length(x) + length(current_exceptions()); nothing)
@noinline function rce_looks_and_fetches(x, a)
    try
        throw(RCEBoth(x, a))
    catch
        rce_look_and_fetch(x)
    end
    return a
end
@noinline function rce_keeps_fetched(x, a)
    r = Ref(zeros(3))
    try
        throw(RCEHeld(x))
    catch
        rce_keep_fetched!(r)
    end
    length(r[]) == 3 || return zero(a)
    return a
end
@noinline function rce_prints_length(x, a)
    try
        x[10]
    catch
        println(devnull, "failed ", length(x))
    end
    return a
end
# The program has dropped the error with the array before, or catches it later.
@noinline function rce_fetches_own_error(x, a)
    y = zeros(3)
    try
        x[10]
    catch
    end
    try
        throw(RCEHeld(y))
    catch
        fill!((rce_first_error()::RCEHeld).b, a)
    end
    return length(y) == 3 ? a : zero(a)
end
@noinline rce_call_untyped(n) = (Base.inferencebarrier(rce_count!)(n); nothing)
@noinline function rce_calls_before_try(x, a)
    rce_call_untyped(1)
    try
        x[10]
    catch
    end
    return a
end
@noinline function rce_calls_after_try(x, a)
    try
        x[10]
    catch
    end
    rce_call_untyped(1)
    return a
end
@noinline function rce_length_or_errors(x)
    return try
        length(x)
    catch
        length(current_exceptions())
    end
end
@noinline function rce_reads_before_try(x, a)
    n = rce_length_or_errors(x)
    try
        x[10]
    catch
    end
    return n == 3 ? a : zero(a)
end
# Only the method for an error that is never thrown would write.
@noinline rce_look_at!(::RCENumbered, a) = nothing
@noinline rce_look_at!(::RCEHeld, a) = nothing
@noinline rce_look_at!(::RCENumber, a) = nothing
@noinline rce_look_at!(err::BoundsError, a) = (fill!(err.a::Vector{Float64}, a); nothing)
@noinline function rce_method_not_met(x, a)
    try
        length(x) > 100 && throw(RCENumbered(1))
        throw(RCEHeld(x))
    catch err
        rce_look_at!(err, a)
    end
    return a
end
# LLVM copies the head of the loop, which enters the `try`.
@noinline function rce_tries_until_error(x, a)
    while true
        try
            x[10]
        catch
            break
        end
    end
    rce_call_untyped(1)
    return a
end
# The function writes into a copy, or writes what is no derivative.
@noinline function rce_writes_copy(x, a)
    y = Base.inferencebarrier(x)[1:2]::Vector{Float64}
    y[1] = a
    return y[1]
end
@noinline rce_shift_and_count!(x) = (x[1] = x[2] - 10; RCE_COUNT[] += length(current_exceptions()); nothing)
@noinline function rce_shifts_and_counts(x, a)
    try
        x[10]
    catch
        rce_shift_and_count!(x)
    end
    return a
end
const RCEReadsFetched = Union{
    typeof(rce_writes_copy), typeof(rce_shifts_and_counts),
    typeof(rce_method_not_met), typeof(rce_tries_until_error), typeof(rce_prints_length), typeof(rce_fetches_own_error), typeof(rce_calls_before_try), typeof(rce_calls_after_try),
    typeof(rce_reads_before_try),
    typeof(rce_counts_errors), typeof(rce_counts_in_catch), typeof(rce_counts_untyped), typeof(rce_names_fetched),
    typeof(rce_looks_and_fetches), typeof(rce_keeps_fetched),
}
const RCEReads = Union{
    RCEReadsFetched,
    typeof(rce_named_length), typeof(rce_undone_last), typeof(rce_undone_sum),
    typeof(rce_undone), typeof(rce_throws_in_finally), typeof(rce_named), typeof(rce_reads_current), typeof(rce_counted),
    typeof(rce_both_read), typeof(rce_both_logged), typeof(rce_held_kept), typeof(rce_both_kept),
    typeof(rce_throws_after_reset), typeof(rce_throws_copy), typeof(rce_throws_message),
    typeof(rce_checks), typeof(rce_ignores), typeof(rce_looks), typeof(rce_finally), typeof(rce_logs), typeof(rce_logs_array),
    typeof(rce_logs_error), typeof(rce_logs_exception), typeof(rce_prints),
}

@noinline rce_total(x, a) = a * sum(x)

const RCE_SEEN = Type[]
function EnzymeRules.augmented_primal(
        config, f::Const{<:Union{RCEWrites, RCEReads, typeof(rce_total)}}, ::Type{<:Active}, x::Annotation, a::Active,
    )
    push!(RCE_SEEN, typeof(x))
    s = sum(x.val)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, s)
end
function EnzymeRules.reverse(config, ::Const{typeof(rce_total)}, dret::Active, s, x::Annotation, a::Active)
    x isa Duplicated && (x.dval .+= dret.val * a.val)
    return (nothing, dret.val * s)
end
function EnzymeRules.reverse(config, ::Const{<:RCEWrites}, dret::Active, s, x::Annotation, a::Active)
    da = dret.val
    if x isa Duplicated
        da += sum(x.dval)
        fill!(x.dval, 0.0)
    end
    return (nothing, da)
end
EnzymeRules.reverse(config, ::Const{<:RCEReads}, dret::Active, s, x::Annotation, a::Active) = (nothing, dret.val)

# How the array gets to the rule. Each gives `a + q[1] * sum(d)` with `a = q[2]`.
@noinline rce_after_tuple(f, t) = (r = f(t[1], t[2][2]); r + rce_total(t[1], t[2][1]))
rce_tuple(f, q, d) = rce_after_tuple(f, (d, q))
@noinline rce_after_ref(f, t) = (r = f(t[][1], t[][2][2]); r + rce_total(t[][1], t[][2][1]))
rce_ref(f, q, d) = rce_after_ref(f, Ref((d, q)))
@noinline rce_after_struct(f, t) = (r = f(t[1].b, t[2][2]); r + rce_total(t[1].b, t[2][1]))
rce_struct(f, q, d) = rce_after_struct(f, (RCEPair(d, 1), q))
rce_direct(f, q, d) = (r = f(d, q[2]); r + rce_total(d, q[1]))
# The rule gets the array from the tuple, and the program then reads it under its own name.
@noinline rce_in_tuple(f, t, a) = f(t[1], a)
rce_beside(f, q, d) = (r = rce_in_tuple(f, (d, q), q[2]); r + rce_total(d, q[1]))

# Nothing else in the tuple or `Ref` has a derivative, so the array has no shadow there.
@noinline rce_after_constant(f, t, q) = (r = f(t[1], q[2]); r + rce_total(t[1], q[1]))
rce_with_number(f, q, d) = rce_after_constant(f, (d, 1), q)
@noinline rce_after_constant_ref(f, h, q) = (r = f(h[], q[2]); r + rce_total(h[], q[1]))
rce_in_constant_ref(f, q, d) = rce_after_constant_ref(f, Ref(d), q)

# The gradient, or the type of the error, and what the rules got.
function rce_run(how, f)
    empty!(RCE_SEEN)
    q = [1.5, 0.5, -1.0]
    dq = zeros(3)
    result = try
        autodiff(Reverse, Const(how), Active, Const(f), Duplicated(q, dq), Const([10.0, 20.0, 30.0]))
        dq
    catch err
        err isa RCEStorageError || rethrow()
        RCEStorageError
    end
    return result, all(T -> T <: Const, RCE_SEEN)
end

@testset "A rule whose function writes through a caught error ($how)" for how in (rce_tuple, rce_ref, rce_struct, rce_direct, rce_beside)
    @testset "$f" for f in (
            rce_bounds, rce_own, rce_made_before, rce_helper_throws, rce_helper_writes, rce_stack, rce_untyped, rce_returned,
            rce_nested, rce_made_by_helper, rce_helper_reads, rce_returned_untyped, rce_passed_untyped,
            rce_both, rce_both_untyped, rce_both_hidden, rce_both_changed, rce_both_handed_on, rce_both_thrown_by_helper,
            rce_both_returned, rce_both_read_by_helper, rce_both_twice, rce_both_inline, rce_both_optional,
            rce_arrays, rce_arrays_helper, rce_number,
            rce_throws_after, rce_throws_after_loop, rce_throws_in_branch, rce_throws_two_down, rce_helper_throws_in_branch,
            rce_helper_catches, rce_throws_past_finally, rce_throws_with_tuple, rce_throws_on_error,
            rce_other_error, rce_rethrown, rce_given_before_throw, rce_made_and_set, rce_helper_reads_and_throws,
            rce_helper_reads_and_logs, rce_gets_current, rce_throws_after_address,
            rce_mixes_old, rce_assigned_before_throw, rce_kept_before_throw,
            rce_fetches_in_catch, rce_fetches_outer, rce_fetches_number, rce_fetches_number_below, rce_fetches_into_ref,
            rce_fetches_into_ref_below, rce_fetches_untyped, rce_fetches_untyped_below, rce_fetches_both_untyped,
            rce_fetches_array_untyped, rce_fetches_number_untyped, rce_field_untyped, rce_field_untyped_below,
            rce_fetches_in_foreach, rce_wrapped, rce_fetches_entry, rce_fetches_pair, rce_fetches_each, rce_passes_entry,
            rce_held_in_tuple, rce_held_as_argument, rce_same_field, rce_method_of_bounds, rce_method_of_either,
            rce_fetches_untyped_in_catch, rce_fetches_twice,
        )
        result, _ = rce_run(how, f)
        # In a tuple or an object with `q`, the array has a shadow, which the rule and the later read share. Without that,
        # only an error is right, which says what to change.
        shared = !(how in (rce_direct, rce_beside))
        if f isa RCEWritesPlainly
            # As for a function that writes without a `try`, the rule may get the array as `Const`, with an error.
            @test result == RCEStorageError || shared && result == [1.5, 5.5, 0.0]
        else
            @test result == (shared ? [1.5, 5.5, 0.0] : RCEStorageError)
        end
    end
    @testset "$f" for f in (
            rce_checks, rce_ignores, rce_looks, rce_finally, rce_logs, rce_logs_array, rce_logs_error, rce_logs_exception,
            rce_prints, rce_both_read, rce_both_logged, rce_held_kept, rce_both_kept, rce_throws_after_reset, rce_throws_copy,
            rce_throws_message, rce_undone, rce_throws_in_finally, rce_named, rce_reads_current, rce_counted,
            rce_named_length, rce_undone_last, rce_undone_sum,
            rce_counts_errors, rce_counts_in_catch, rce_counts_untyped, rce_names_fetched, rce_looks_and_fetches, rce_keeps_fetched,
            rce_prints_length, rce_fetches_own_error, rce_calls_before_try, rce_calls_after_try, rce_reads_before_try,
        )
        result, constant = Base.CoreLogging.with_logger(() -> rce_run(how, f), Base.CoreLogging.NullLogger())
        # From Julia 1.12 on, a helper gets the array and the number in two arguments, and the number may come from anywhere.
        undone = f in (rce_undone, rce_undone_last, rce_undone_sum)
        split = undone && VERSION >= v"1.12-" && how in (rce_direct, rce_beside)
        @test result == [60.0, 1.0, 0.0] || split && result == RCEStorageError
        # The macro catches the error of a forced bounds check of `x[1]`, which holds the memory of the array since Julia 1.11.
        cautious = f === rce_logs_array && VERSION >= v"1.11-" && Base.JLOptions().check_bounds == 1
        # From a tuple, any write gives the array a shadow, whatever number it writes. On Julia 1.10, LLVM removes the tuple
        # of `rce_beside`.
        writes = (undone || f in (rce_throws_after_reset, rce_held_kept, rce_both_kept)) && how !== rce_direct
        # So does an error that a helper returns into the stack frame of the function, or what a helper takes out of the list of
        # `current_exceptions()`, as Julia does not know its type.
        fetched = f in (rce_reads_current, rce_counts_untyped, rce_names_fetched, rce_looks_and_fetches, rce_keeps_fetched)
        @test constant skip = cautious || writes || fetched && how !== rce_direct
    end
end

@testset "A rule whose function writes by a method that Julia looks up ($how)" for how in (rce_tuple, rce_direct)
    @testset "$f" for f in (
            rce_array_by_method, rce_field_by_latest, rce_hands_on_entry, rce_number_of_caller, rce_number_of_first,
            rce_helpers_in_turn, rce_helper_in_itself, rce_abstract_field, rce_fetches_number_later, rce_error_and_array,
            rce_field_by_number, rce_field_or_error,
        )
        @test rce_run(how, f)[1] == (how === rce_direct ? RCEStorageError : [1.5, 5.5, 0.0])
    end
    @testset "$f" for f in (rce_method_not_met, rce_tries_until_error, rce_writes_copy, rce_shifts_and_counts)
        result, constant = rce_run(how, f)
        @test result == [60.0, 1.0, 0.0]
        # From a tuple, any write gives the array a shadow, and so does a method that Julia looks up.
        @test constant skip = how !== rce_direct && f !== rce_tries_until_error
    end
end

# The function writes, but nothing reads the array afterwards, so the rule needs no shadow.
rce_unread(f, q, d) = q[1] * f(d, q[2])
@testset "Nothing reads what a method wrote ($f)" for f in (rce_method_of_bounds, rce_method_of_either, rce_method_not_met)
    q, dq = [1.5, 0.5], zeros(2)
    autodiff(Reverse, Const(rce_unread), Active, Const(f), Duplicated(q, dq), Const([10.0, 20.0, 30.0]))
    @test dq == [0.5, 1.5]
end

@testset "The rule and the later read get the array without a shadow ($how)" for how in (rce_with_number, rce_in_constant_ref)
    for f in (rce_bounds, rce_own, rce_helper_writes, rce_passed_untyped)
        # Enzyme can also see that the rule's function writes to the array, and give it a shadow.
        @test rce_run(how, f)[1] in (RCEStorageError, [1.5, 5.5, 0.0])
    end
    @test rce_run(how, rce_ignores)[1] == [60.0, 1.0, 0.0]
end

# With a shadow of its own, the array may be written.
@testset "Duplicated ($f)" for f in (rce_bounds, rce_own, rce_stack)
    q, dq = [1.5, 0.5, -1.0], zeros(3)
    d, dd = [10.0, 20.0, 30.0], zeros(3)
    autodiff(Reverse, Const(rce_direct), Active, Const(f), Duplicated(q, dq), Duplicated(d, dd))
    @test dq == [1.5, 5.5, 0.0]
end

# The function of the rule throws, and its caller, which is differentiated, writes through the error. The caller does not use the
# result, so Enzyme may hand over the number as a `Const`, as it does on Julia 1.13.
@noinline rce_throws(x, a) = (x[1] > 1.0 && throw(RCEHeld(x)); a)
function EnzymeRules.augmented_primal(config, f::Const{typeof(rce_throws)}, ::Type{<:Annotation}, x::Annotation, a::Annotation)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rce_throws)}, dret, tape, x::Annotation, a::Annotation) =
    (nothing, a isa Active ? (dret isa Active ? dret.val : 0.0) : nothing)
function rce_caller(q, d)
    try
        rce_throws(d, q[2])
    catch err
        fill!((err::RCEHeld).b, q[2])
    end
    return q[1] * sum(d)
end
@testset "The caller of the rule's function catches the error" begin
    dq = zeros(3)
    @test_throws RCEStorageError autodiff(
        Reverse, Const(rce_caller), Active, Duplicated([1.5, 0.5, -1.0], dq), Const([10.0, 20.0, 30.0]),
    )
end

# Only the numbers that a write may take from the error count, not the integers beside them.
function EnzymeRules.augmented_primal(config, f::Const{typeof(rce_counts)}, ::Type{<:Active}, c::Const, a::Active)
    y = f.val(c.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rce_counts)}, dret::Active, tape, c::Const, a::Active) = (nothing, dret.val)
rce_count_and_sum(q, c) = (r = rce_counts(c, q[2]); r + q[1] * sum(c))
@testset "A rule whose function writes integers from a caught error" begin
    q, dq = [1.5, 0.5, -1.0], zeros(3)
    autodiff(Reverse, Const(rce_count_and_sum), Active, Duplicated(q, dq), Const([1, 2, 3]))
    @test dq == [21.0, 1.0, 0.0]
end

# The number shares eight bytes with an integer, which LLVM may copy at once.
struct RCEMixed{N, A}
    first::N
    second::A
end
struct RCEMixedError{T} <: Exception
    b::Vector{T}
    part::T
end
@noinline function rce_mixed(x, part, a)
    try
        throw(RCEMixedError(x, part))
    catch err
        err isa RCEMixedError{eltype(x)} && (err.b[1] = err.part)
    end
    return a
end
@noinline rce_number_first(x, a) = rce_mixed(x, RCEMixed(a, Int32(1)), a)
@noinline rce_number_second(x, a) = rce_mixed(x, RCEMixed(Int32(1), a), a)
const RCEMixes = Union{typeof(rce_number_first), typeof(rce_number_second)}
function EnzymeRules.augmented_primal(config, f::Const{<:RCEMixes}, ::Type{<:Active}, x::Const, a::Active)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{<:RCEMixes}, dret::Active, tape, x::Const, a::Active) = (nothing, dret.val)
rce_mix_and_read_first(a, x) = (r = rce_number_first(x, a); r + 2 * x[1].first)
rce_mix_and_read_second(a, x) = (r = rce_number_second(x, a); r + 2 * x[1].second)
rce_raises(f, x) = try
    autodiff(Reverse, Const(f), Active, Active(1.5f0), Const(x))
    false
catch err
    err isa RCEStorageError || rethrow()
    true
end
@testset "A rule whose function copies a number and an integer from a caught error" begin
    @test rce_raises(rce_mix_and_read_first, [RCEMixed(0.0f0, Int32(0))])
    @test rce_raises(rce_mix_and_read_second, [RCEMixed(Int32(0), 0.0f0)])
end
