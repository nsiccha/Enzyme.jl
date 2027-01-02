# Repair `fetched_exception_reads`: a helper that a `catch` calls can fetch the error itself with `current_exceptions()`. It often
# gets nothing with a derivative, so Enzyme made no derivative of it. If it took a number from the error, the derivative of that
# was lost without an error. Enzyme now raises, as it does if the `catch` reads the number itself.
using Enzyme, LinearAlgebra, Logging, Test

const FERError = Enzyme.Compiler.EnzymeExceptionPayloadError

struct FERBoth <: Exception
    a::Vector{Float64}
    b::Vector{Float64}
    x::Float64
    n::Int
end
Base.showerror(io::IO, e::FERBoth) = print(io, "failed at x = ", e.x, " with a = ", e.a)

fer_fetched() = first(current_exceptions()).exception

# Helpers that write a number from the error into its array. The code knows the type of the error in some.
@noinline fer_fills!() = (err = fer_fetched()::FERBoth; fill!(err.b, err.x); nothing)
@noinline fer_sets_unknown!() = (err = fer_fetched(); err.b[1] = err.x; nothing)
@noinline fer_fills_unknown!() = (err = first(current_exceptions())[1]; fill!(err.b, err.a[1]); nothing)
@noinline fer_copies!() = (err = fer_fetched()::FERBoth; copyto!(err.b, err.a); nothing)
@noinline fer_copies_unknown!() = (err = last(current_exceptions()).exception; copyto!(err.b, err.a); nothing)
@noinline fer_broadcasts!() = (err = only(current_exceptions()).exception::FERBoth; err.b .= err.a; nothing)
@noinline fer_sums!() = (err = current_exceptions()[end].exception; err.b[1] = sum(err.a); nothing)
@noinline function fer_each!()
    for (err, trace) in current_exceptions()
        err.b[1] = err.x
    end
    return nothing
end
# The helper hands the error to another function.
@noinline fer_doubles!(err) = (err.b[1] = 2 * err.x; nothing)
@noinline fer_hands_on!() = (fer_doubles!(fer_fetched()::FERBoth); nothing)

@noinline function fer_writes(helper!, x, a)
    try
        throw(FERBoth(x, a, x[1], 2))
    catch
        helper!()
    end
    return x[1] + sum(a)
end

# Helpers that return a number, or the error for the `catch` to read.
@noinline fer_number() = (fer_fetched()::FERBoth).x
@noinline fer_unknown_number() = fer_fetched().x
@noinline fer_twice() = 2 * fer_number()
@noinline fer_error() = fer_fetched()

@noinline function fer_returns(helper, x, a)
    return try
        throw(FERBoth(x, a, x[1], 2))
    catch
        got = helper()
        got isa Float64 ? got : (got::FERBoth).x
    end
end

# Helpers that only look at the error, or write a text about it.
const FER_LOG = IOBuffer()
@noinline fer_counts() = length(current_exceptions())
@noinline fer_code() = (fer_fetched()::FERBoth).n - 1
@noinline fer_type() = fer_fetched() isa FERBoth ? 1 : 2
@noinline fer_size() = length(fer_fetched().a)::Int
@noinline fer_sign() = (fer_fetched()::FERBoth).x > 0 ? 1 : 2
@noinline fer_shows() = (showerror(FER_LOG, fer_fetched()); 1)
@noinline fer_shows_all() = (showerror(FER_LOG, current_exceptions()); 1)
@noinline fer_prints() = (err = fer_fetched()::FERBoth; println(FER_LOG, "x = ", err.x, ", a = ", err.a); 1)
@noinline fer_prints_unknown() = (err = fer_fetched(); println(FER_LOG, "x = ", err.x, ", a = ", err.a); 1)
@noinline fer_logs() = (err = fer_fetched(); @warn "failed" exception = (err, catch_backtrace()); 1)

@noinline function fer_looks(helper, x, a)
    factor = try
        throw(FERBoth(x, a, x[1], 2))
    catch
        helper()
    end
    return x[1] * factor
end

function fer_reverse(mode, f, helper)
    x, dx = [1.5], [0.0]
    autodiff(mode, Const(f), Active, Const(helper), Duplicated(x, dx), Duplicated([0.0], [0.0]))
    return only(dx)
end
fer_forward(f, helper) = only(autodiff(Forward, Const(f), Const(helper), Duplicated([1.5], [1.0]), Duplicated([0.0], [0.0])))

@testset "a helper writes a number from an error that it fetches: $helper!" for helper! in (
        fer_fills!, fer_sets_unknown!, fer_fills_unknown!, fer_copies!, fer_copies_unknown!, fer_broadcasts!, fer_sums!, fer_each!,
        fer_hands_on!,
    )
    @test_throws FERError fer_reverse(Reverse, fer_writes, helper!)
    @test_throws FERError fer_forward(fer_writes, helper!)
end
@testset "with runtime activity, or an array without a derivative" begin
    @test_throws FERError fer_reverse(set_runtime_activity(Reverse), fer_writes, fer_fills!)
    @test_throws FERError autodiff(Reverse, Const(fer_writes), Active, Const(fer_fills!), Duplicated([1.5], [0.0]), Const([0.0]))
end

@testset "a helper returns a number from an error that it fetches, or the error: $helper" for helper in (
        fer_number, fer_unknown_number, fer_twice, fer_error,
    )
    @test_throws FERError fer_reverse(Reverse, fer_returns, helper)
    @test_throws FERError fer_forward(fer_returns, helper)
end

@testset "a helper only looks at an error that it fetches: $helper" for helper in (
        fer_counts, fer_code, fer_type, fer_size, fer_sign, fer_shows, fer_shows_all, fer_prints, fer_prints_unknown, fer_logs,
    )
    with_logger(SimpleLogger(FER_LOG)) do
        @test fer_reverse(Reverse, fer_looks, helper) == 1
        @test fer_forward(fer_looks, helper) == 1
    end
end

# The code of the first derivative has the check already, and the second derivative gets one of its own.
const FER_FOUND_LATE = Any[identity]
@noinline fer_hands_number() = FER_FOUND_LATE[1](fer_fetched().x)::Float64
@noinline function fer_square(helper, x)
    factor = try
        x > 1 ? throw(FERBoth([x], [x], x, 2)) : 1.0
    catch
        helper()
    end
    return x^2 * factor
end
fer_first(helper, x) = autodiff(Reverse, Const(fer_square), Active, Const(helper), Active(x))[1][2]
fer_second(::ForwardMode, helper, x) = only(autodiff(Forward, Const(fer_first), Const(helper), Duplicated(x, 1.0)))
fer_second(::ReverseMode, helper, x) = autodiff(Reverse, Const(fer_first), Active, Const(helper), Active(x))[1][2]

@testset "a second derivative, $(nameof(typeof(mode))) over Reverse" for mode in (Forward, Reverse)
    @test fer_second(mode, fer_type, 1.5) == 2
    @test fer_second(mode, fer_hands_number, 0.5) == 2
    @test_throws FERError fer_second(mode, fer_hands_number, 1.5)
end

# A function that both the program and a helper with the error call only raises for the helper.
@noinline function fer_total(v)
    s = 0.0
    for e in v
        s += e
    end
    return s
end
@noinline fer_notes() = (fer_total((fer_fetched()::FERBoth).a) > 100 && println(FER_LOG, "large"); nothing)
function fer_shared_helper(x)
    return try
        x[1] > 10 && throw(FERBoth(x, x, x[1], 2))
        fer_total(x)
    catch
        fer_notes()
        0.0
    end
end
# Functions that return a value, or the error.
@noinline function fer_value_or_error(x)
    return try
        x[1] < 0 && error("negative")
        x .* x
    catch
        fer_fetched()
    end
end
fer_uses_value(x) = (r = fer_value_or_error(x); r isa Vector{Float64} ? 3 * r[1] : 0.0)
struct FERAttempt
    y::Float64
    err::Any
end
@noinline function fer_attempts(x)
    return try
        x[1] < 0 && error("negative")
        FERAttempt(x[1]^2, nothing)
    catch
        FERAttempt(0.0, fer_fetched())
    end
end
fer_uses_attempt(x) = (r = fer_attempts(x); r.err === nothing ? 3 * r.y : 0.0)
@noinline function fer_number_or_error(x)
    return try
        x[1] > 100 && throw(FERBoth(x, x, x[1], 2))
        x[1]^2
    catch
        err = fer_fetched()
        err isa FERBoth ? err : 0.0
    end
end
fer_uses_number(x) = (r = fer_number_or_error(x); r isa FERBoth ? r.x : 3 * r)

function fer_gradient(f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    return dx
end

@testset "no error is thrown: $f" for (f, right) in (
        (fer_shared_helper, [1.0, 1.0]), (fer_uses_value, [12.0, 0.0]), (fer_uses_attempt, [12.0, 0.0]), (fer_uses_number, [12.0, 0.0]),
    )
    @test fer_gradient(f, [2.0, 3.0]) == right
end

# What a helper reads in other ways: with BLAS, out of an array of errors, and in a function that it makes.
@noinline fer_dots!() = (err = fer_fetched()::FERBoth; err.b[1] = LinearAlgebra.dot(err.a, err.a); nothing)
@noinline function fer_collects!()
    errs = Any[]
    for (err, _) in current_exceptions()
        push!(errs, err)
    end
    err = errs[1]::FERBoth
    err.b[1] = err.x
    return nothing
end
@noinline function fer_weighs(f, n)
    s = 0.0
    for i in 1:n
        s += i * f(i)
    end
    return s
end
@noinline fer_closes_over!() = (err = fer_fetched()::FERBoth; a = err.a; n = length(a); err.b[1] = fer_weighs(i -> a[n + 1 - i], n); nothing)
@noinline fer_error_or_number() = (err = fer_fetched(); err isa FERBoth ? err : 0.0)

@testset "a helper reads a number in another way: $helper!" for helper! in (fer_dots!, fer_collects!, fer_closes_over!)
    @test_throws FERError fer_reverse(Reverse, fer_writes, helper!)
end
@testset "a helper returns the error or a number" begin
    @test_throws FERError fer_reverse(Reverse, fer_returns, fer_error_or_number)
end

# Helpers that only print what they copy, compare, or hand on, and one that the user declared inactive.
const FER_SEEN = Float64[]
@noinline fer_remembers() = (push!(FER_SEEN, fer_number()); 1)
EnzymeRules.inactive(::typeof(fer_remembers), args...) = nothing
@noinline fer_prints_copy() = (println(FER_LOG, copy((fer_fetched()::FERBoth).a)); 1)
@noinline fer_prints_number() = (println(FER_LOG, "x = ", fer_number()); 1)
@noinline fer_compares() = fer_fetched().x < 0 ? 2 : 1

@testset "a helper reads a number that the result does not need: $helper" for helper in (
        fer_remembers, fer_prints_copy, fer_prints_number, fer_compares,
    )
    @test fer_reverse(Reverse, fer_looks, helper) == 1
    @test fer_forward(fer_looks, helper) == 1
end

# A small error without an array, which a helper returns as a copy. Another helper reads the number from that.
struct FERSmall <: Exception
    x::Float64
    n::Int
end
@noinline fer_small() = first(current_exceptions()).exception::FERSmall
@noinline fer_first(err) = err.x
fer_small_body(f, x) =
try
    throw(FERSmall(x[1], 2))
catch
    f()
end
const FER_KEPT = [FERSmall(0.0, 0)]
fer_reads_small() = fer_small().x
fer_hands_small() = fer_first(fer_small())
fer_keeps_small() = (FER_KEPT[1] = fer_small(); FER_KEPT[1].x)
fer_counts_small() = Float64(fer_small().n)
fer_prints_small() = (println(FER_LOG, fer_small()); 1.0)

# Enzyme may first find that it has no derivative of Julia's function that fetches the errors, which is as good.
const FERNoDerivative = Union{FERError, Enzyme.Compiler.EnzymeNoDerivativeError}
@testset "a number of a small error: $f" for f in (fer_reads_small, fer_hands_small, fer_keeps_small)
    @test_throws FERNoDerivative autodiff(Forward, Const(fer_small_body), Const(f), Duplicated([1.5], [1.0]))
end
# Since `forget_caught_writes!`, Enzyme often asks for a derivative of Julia's function that fetches the errors here, with and without
# `fetched_exception_reads`. Julia 1.13 also reads each number of the error for the copy, which Enzyme takes for a use of it.
const FERUnneeded = VERSION >= v"1.13-" ? FERNoDerivative : Enzyme.Compiler.EnzymeNoDerivativeError
function fer_small_forward(f)
    return try
        only(autodiff(Forward, Const(fer_small_body), Const(f), Duplicated([1.5], [1.0])))
    catch err
        err
    end
end
@testset "no number of a small error: $f" for f in (fer_counts_small, fer_prints_small)
    derivative = fer_small_forward(f)
    @test derivative isa FERUnneeded || derivative == 0
end

# Memory that a helper makes, and into which it puts the error or a part of it, or else what another function writes there.
@noinline fer_sets_squares!(r, x) = (r[] = x .* x; nothing)
@noinline function fer_squares!(y, x)
    @inbounds for i in eachindex(y)
        y[i] = x[i] * x[i]
    end
    return nothing
end
@noinline function fer_ref_value(x, failed)
    r = Ref{Any}()
    failed ? (r[] = fer_fetched()) : fer_sets_squares!(r, x)
    return r[]
end
@noinline function fer_called_array(x, failed)
    y = similar(x)
    failed ? copyto!(y, (fer_fetched()::FERBoth).a) : fer_squares!(y, x)
    return y
end
@noinline function fer_filled_array(x, failed)
    y = similar(x)
    if failed
        copyto!(y, (fer_fetched()::FERBoth).a)
    else
        for i in eachindex(x)
            y[i] = x[i] * x[i]
        end
    end
    return y
end
struct FERState
    u::Vector{Float64}
    v::Vector{Float64}
end
struct FERStateError <: Exception
    state::FERState
end
@noinline fer_state(x, failed) = failed ? (fer_fetched()::FERStateError).state : FERState(x .* x, x)
@noinline fer_error_state() = (fer_fetched()::FERStateError).state
@noinline fer_returned_state(x, failed) = failed ? fer_error_state() : FERState(x .* x, x)
mutable struct FERHolder
    v::Any
    w::Any
end
const FER_FIELD = Ref(:v)
@noinline function fer_named_field(x, failed)
    r = FERHolder(nothing, nothing)
    failed ? (r.v = fer_fetched()) : setfield!(r, FER_FIELD[], x .* x)
    return r.v
end
function fer_shared_memory(x, get)
    v = try
        x[1] > 100 && throw(get in (fer_state, fer_returned_state) ? FERStateError(FERState(x, x)) : FERBoth(x, x, x[1], 2))
        get(x, false)
    catch
        get(x, true)
    end
    return v isa FERState ? 3 * v.u[1] : v isa Vector{Float64} ? 3 * v[1] : v isa FERBoth ? v.x : 0.0
end

@testset "memory for a part of an error or for something else: $get" for get in (
        fer_ref_value, fer_called_array, fer_filled_array, fer_state, fer_returned_state, fer_named_field,
    )
    dx = [0.0, 0.0]
    autodiff(Reverse, fer_shared_memory, Active, Duplicated([2.0, 3.0], dx), Const(get))
    @test dx == [12.0, 0.0]
    @test_throws FERNoDerivative autodiff(Reverse, fer_shared_memory, Active, Duplicated([101.0, 3.0], dx), Const(get))
end

# The same if the other function is declared inactive: the array has no derivative then, but it is not of the error either.
fer_ones!(y) = (fill!(y, 1.0); nothing)
Enzyme.EnzymeRules.inactive(::typeof(fer_ones!), args...) = nothing
@noinline function fer_inactive_array(x, failed)
    y = similar(x)
    failed ? copyto!(y, (fer_fetched()::FERBoth).a) : fer_ones!(y)
    return y
end
@noinline function fer_inactive_looked_up(x, failed)
    y = similar(x)
    failed ? copyto!(y, (fer_fetched()::FERBoth).a) : Base.invokelatest(fer_ones!, y)
    return y
end
@testset "an array that an inactive function fills: $get" for get in (fer_inactive_array, fer_inactive_looked_up)
    dx = [0.0, 0.0]
    autodiff(Reverse, fer_shared_memory, Active, Duplicated([2.0, 3.0], dx), Const(get))
    @test dx == [0.0, 0.0]
    @test_throws FERNoDerivative autodiff(Reverse, fer_shared_memory, Active, Duplicated([101.0, 3.0], dx), Const(get))
end

# Tuples and structs that Julia makes of a part of unknown type, another shape of an array, and functions with a custom rule.
struct FEROutcome
    v::Any
end
@noinline fer_tuple() = (err = fer_fetched(); (err.x, err.n))
@noinline fer_outcome() = (err = fer_fetched(); FEROutcome(err isa FERBoth ? err : 0.0))
@noinline fer_reads_tuple() = fer_tuple()[1]::Float64
@noinline fer_reads_outcome() = fer_outcome().v.x::Float64
@noinline fer_reads_copy() = deepcopy((fer_fetched()::FERBoth).a)[1]
@noinline fer_reads_reshaped() = vec(reshape((fer_fetched()::FERBoth).a, 1, :))[1]
@noinline fer_solves() = (a = (fer_fetched()::FERBoth).a; ([a[1] > 0 1.0; 0.0 1.0] \ a)[2])

@testset "a helper returns a number that it gets in another way: $helper" for helper in (
        fer_reads_tuple, fer_reads_outcome, fer_reads_copy, fer_reads_reshaped, fer_solves,
    )
    @test_throws FERError fer_reverse(Reverse, fer_returns, helper)
    @test_throws FERError fer_forward(fer_returns, helper)
end

@noinline fer_is_finite() = isfinite((fer_fetched()::FERBoth).x) ? 1 : 2
@noinline fer_is_small() = abs((fer_fetched()::FERBoth).x) > 100 ? 2 : 1
@noinline fer_has_large() = maximum((fer_fetched()::FERBoth).a) > 100 ? 2 : 1
@noinline fer_rounds() = (round(Int, (fer_fetched()::FERBoth).x); 1)

@testset "a helper only computes with a number to compare it: $helper" for helper in (
        fer_is_finite, fer_is_small, fer_has_large, fer_rounds,
    )
    @test fer_reverse(Reverse, fer_looks, helper) == 1
    @test fer_forward(fer_looks, helper) == 1
end

# The same function makes a number of an error that one helper only compares, and another one writes.
@noinline fer_compares_total() = fer_total((fer_fetched()::FERBoth).a) > 100 ? 1 : 2
@noinline fer_writes_total!() = (err = fer_fetched()::FERBoth; err.b[1] = fer_total(err.a) * fer_compares_total(); nothing)
@noinline fer_writes_total_last!() = (n = fer_compares_total(); err = fer_fetched()::FERBoth; err.b[n] = fer_total(err.a); nothing)

@testset "helpers that share a function: $helper!" for helper! in (fer_writes_total!, fer_writes_total_last!)
    @test_throws FERError fer_reverse(Reverse, fer_writes, helper!)
end
