# Enzyme's errors must reach the caller of `autodiff`, also when they are thrown inside a `try`
# of the program itself (`Enzyme.Compiler.raise_swallowed_errors!`).
module SwallowedErrors

using Enzyme, Test
using Enzyme.Compiler: EnzymeMutabilityException, EnzymeNoDerivativeError, EnzymeRuntimeActivityError

# Reads only, but the readonly check cannot follow the recursion and guards it.
@noinline se_total(w, i, x) = i > length(w) ? 0.0 : w[i] * x + se_total(w, i + 1, x)
struct SERecursive{W}
    w::W
end
function (h::SERecursive)(x)
    return try
        se_total(h.w, 1, x) + se_total(h.w, 2, x)
    catch
        -x
    end
end

# Writes the data that it holds.
struct SEWrite{W}
    w::W
end
function (h::SEWrite)(x)
    return try
        h.w[1] = x
        h.w[1] * x
    catch
        -x
    end
end

# Leaves the `catch` with a `return`, and after looking at what it caught.
struct SEReturn{W}
    w::W
end
function (h::SEReturn)(x)
    try
        h.w[1] = x
        return h.w[1] * x
    catch err
        err isa BoundsError || return -x
    end
    return 2.0 * x
end

# Tries again until it works, which it never does.
struct SERetry{W}
    w::W
end
function (h::SERetry)(x)
    s = 0.0
    for i in 1:3
        try
            h.w[i] = x
            s += h.w[i] * x
        catch
            continue
        end
    end
    return s
end

# The `try` is in a caller of the function that writes.
@noinline function se_write!(w, x)
    w[1] = x
    return w[1] * x
end
@noinline function se_caller(w, x)
    return try
        se_write!(w, x)
    catch
        -x
    end
end
struct SECaller{W}
    w::W
end
(h::SECaller)(x) = 2.0 * se_caller(h.w, x)

# The method that writes is known only at run time.
struct SEDynamic{W}
    w::W
end
function (h::SEDynamic)(x)
    return try
        (Base.inferencebarrier(se_write!)(h.w, x))::Float64
    catch
        -x
    end
end

# The first `catch` throws another exception, which the second one catches.
struct SEBuried{W}
    w::W
end
function (h::SEBuried)(x)
    return try
        try
            h.w[1] = x
        catch
            error("could not store")
        end
        h.w[1] * x
    catch
        -x
    end
end

# Cleans up with a `finally` whose code has a `try` of its own. The error waits below the one
# that this `try` drops, so all of the cleanup runs.
const SE_CLEANED = Ref(0)
@noinline se_fail() = error("cleanup failed")
struct SECleanup{W}
    w::W
end
function (h::SECleanup)(x)
    return try
        try
            h.w[1] = x
        finally
            try
                se_fail()
            catch
                SE_CLEANED[] += 1
            end
            SE_CLEANED[] += 10
        end
        h.w[1] * x
    catch
        -x
    end
end

const SE_MODES = (Reverse, ReverseWithPrimal, Forward, ForwardWithPrimal)
se_derivative(mode::ReverseMode, f, x) = only(autodiff(mode, f, Active, Active(x))[1])
se_derivative(mode::ForwardMode, f, x) = first(autodiff(mode, f, Duplicated(x, 1.0)))

@testset "A write of held data inside a try" begin
    for T in (SERecursive, SEWrite, SEReturn, SERetry, SECaller, SEDynamic, SEBuried, SECleanup), mode in SE_MODES
        w = [1.7, 2.0, 3.0]
        @test_throws EnzymeMutabilityException se_derivative(mode, T(w), 0.3)
        @test w == [1.7, 2.0, 3.0]
    end
end

@testset "The cleanup of the program runs before the error reaches the caller" begin
    for mode in SE_MODES
        SE_CLEANED[] = 0
        @test_throws EnzymeMutabilityException se_derivative(mode, SECleanup([1.7, 2.0]), 0.3)
        @test SE_CLEANED[] == 11
    end
end

# What Enzyme raises keeps saying where the write is.
@testset "The error keeps its backtrace" begin
    names = Symbol[]
    try
        autodiff(Reverse, SECaller([1.7, 2.0]), Active, Active(0.3))
    catch
        append!(names, [frame.func for frame in stacktrace(catch_backtrace())])
    end
    @test any(n -> occursin("se_write!", String(n)), names)
end

# The guard of a write that this call does not reach.
struct SEUnreached{W}
    w::W
end
function (h::SEUnreached)(x)
    return try
        x > 1 && (h.w[1] = x)
        h.w[1] * x
    catch
        -x
    end
end

# The program's own exceptions stay its own.
struct SEOwn{W}
    w::W
    k::Int
end
function (h::SEOwn)(x)
    return try
        h.w[h.k] * x
    catch err
        err isa BoundsError || rethrow()
        3.0 * x
    end
end
struct SEOwnBuried{W}
    w::W
    k::Int
end
function (h::SEOwnBuried)(x)
    return try
        try
            h.w[h.k] * x
        catch
            throw(ArgumentError("no such element"))
        end
    catch err
        err isa ArgumentError ? 4.0 * x : 5.0 * x
    end
end

@testset "Programs that catch their own exceptions" begin
    w = [1.7, 2.0]
    for mode in SE_MODES
        @test se_derivative(mode, SEUnreached(w), 0.3) == 1.7
        @test se_derivative(mode, SEOwn(w, 1), 0.3) == 1.7
        @test se_derivative(mode, SEOwn(w, 9), 0.3) == 3.0
        @test se_derivative(mode, SEOwnBuried(w, 1), 0.3) == 1.7
        @test se_derivative(mode, SEOwnBuried(w, 9), 0.3) == 4.0
        # `Const` promises that the callable holds nothing to differentiate, so nothing is guarded.
        @test se_derivative(mode, Const(SERecursive(w)), 0.3) ≈ 5.7
        @test w == [1.7, 2.0]
    end
end

# A C function that Enzyme has no derivative of.
const SE_LIBM = Base.libm_name
function se_foreign(x)
    quotient = Ref{Cint}(0)
    return try
        ccall((:remquo, SE_LIBM), Float64, (Float64, Float64, Ref{Cint}), x, 2.0, quotient)
    catch
        -x
    end
end

# A store through one name of an array that is read through its `Const` name.
@noinline se_put!(y, x) = (y[1] = x[1] * 3.0; nothing)
function se_shared(y, z, x)
    return try
        se_put!(y, x)
        z[1] * 2.0
    catch
        -x[1]
    end
end

# A rule that returns something else than Enzyme asks for.
@noinline se_ruled(x) = x * x
function EnzymeRules.forward(config, ::Const{typeof(se_ruled)}, ::Type, x::Duplicated)
    return "not a derivative"
end
function se_broken_rule(x)
    return try
        se_ruled(x)
    catch
        -x
    end
end

@testset "Other errors of Enzyme" begin
    @test_throws EnzymeNoDerivativeError autodiff(Forward, se_foreign, Duplicated(3.0, 1.0))
    @test_throws EnzymeNoDerivativeError autodiff(Reverse, se_foreign, Active, Active(3.0))
    y = [0.0]
    @test_throws EnzymeRuntimeActivityError autodiff(
        Forward, se_shared, Duplicated(y, [0.0]), Const(y), Duplicated([3.0], [1.0]),
    )
    @test_throws EnzymeRuntimeActivityError autodiff(
        Reverse, se_shared, Active, Duplicated(y, [0.0]), Const(y), Duplicated([3.0], [0.0]),
    )
    @test_throws Enzyme.Compiler.CustomRuleError autodiff(Forward, se_broken_rule, Duplicated(3.0, 1.0))
end

# The check looks up no method unless it raises an error, so the derivative of code that is type
# stable is type stable too.
se_guarded(x) = try
    sum(abs2, x)
catch
    0.0
end
function se_recovers(x)
    s = 0.0
    for i in 1:3
        s += try
            i > length(x) ? throw(ArgumentError("i")) : x[i]^2
        catch
            2 * x[1]
        end
    end
    return s
end

@testset "The check is no generic call: $(nameof(f)), $(nameof(typeof(mode)))" for (f, slope) in (
            (se_guarded, [2.0, 4.0]), (se_recovers, [4.0, 4.0]),
        ), mode in (Reverse, Forward)
    x, dx = [1.0, 2.0], mode isa ForwardMode ? ones(2) : zeros(2)
    returned = mode isa ForwardMode ? () : (Active,)
    report = Enzyme.derivative_report() do
        autodiff(mode, Const(f), returned..., Duplicated(x, dx))
    end
    findings = [f for d in report.derivatives for f in d.findings]
    @test any(f -> f.callee == "enzyme_swallowed_error" && !f.throw_only, findings)
    @test isempty(filter(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box), findings))
    if mode isa ForwardMode
        @test report.value[1] ≈ sum(slope)
    else
        @test dx ≈ slope
    end
end

# The check itself, on exceptions that are thrown here.
const SE_MESSAGE = "a write"
const SE_ERROR = EnzymeMutabilityException(Base.unsafe_convert(Cstring, SE_MESSAGE))
@static if VERSION < v"1.11-"
    se_state() = ccall(:jl_excstack_state, Csize_t, ())
else
    se_state() = ccall(:jl_excstack_state, Csize_t, (Any,), current_task())
end
function se_caught(errs...)
    state = se_state()
    try
        se_throw_all(errs...)
    catch
        err = Enzyme.Compiler.swallowed_error(Int(state))
        err === nothing || Enzyme.Compiler.raise_swallowed_error(err)
        return true
    end
end
se_throw_all(err) = throw(err)
function se_throw_all(err, errs...)
    return try
        throw(err)
    catch
        se_throw_all(errs...)
    end
end
function se_failed_task(errs...)
    task = Task(() -> se_throw_all(errs...))
    task.sticky = false
    schedule(task)
    while !istaskdone(task)
        yield()
    end
    return TaskFailedException(task)
end

@testset "Which exceptions are Enzyme's" begin
    own = ErrorException("the program's")
    @test se_caught(own)
    @test se_caught(own, own, own)
    for errs in ((SE_ERROR,), (own, SE_ERROR), (SE_ERROR, own), (own, SE_ERROR, own), (SE_ERROR, own, own))
        @test_throws EnzymeMutabilityException se_caught(errs...)
    end
    # What an outer `catch` is still handling stays with it.
    try
        throw(SE_ERROR)
    catch
        @test se_caught(own)
        @test se_caught(own, own)
        @test only(current_exceptions()).exception === SE_ERROR
    end
    # Errors of tasks
    @test se_caught(se_failed_task(own))
    @test_throws TaskFailedException se_caught(se_failed_task(SE_ERROR))
    @test_throws TaskFailedException se_caught(se_failed_task(SE_ERROR, own))
    @test_throws CompositeException se_caught(CompositeException([own, se_failed_task(SE_ERROR)]))
    @test_throws CapturedException se_caught(CapturedException(SE_ERROR, []))
end

end # module
