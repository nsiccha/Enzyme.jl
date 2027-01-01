# Repair `fetched_exception_reads`: a helper that a `catch` calls can fetch the error itself with `current_exceptions()`. It often
# gets nothing with a derivative, so Enzyme made no derivative of it. If it took a number from the error, the derivative of that
# was lost without an error. Enzyme now raises, as it does if the `catch` reads the number itself.
using Enzyme, Logging, Test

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
