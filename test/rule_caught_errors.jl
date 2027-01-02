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
const RCEWrites = Union{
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
const RCEReads = Union{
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
        )
        result, _ = rce_run(how, f)
        # In a tuple or an object with `q`, the array has a shadow, which the rule and the later read share. Without that,
        # only an error is right, which says what to change.
        @test result == (how in (rce_direct, rce_beside) ? RCEStorageError : [1.5, 5.5, 0.0])
    end
    @testset "$f" for f in (
            rce_checks, rce_ignores, rce_looks, rce_finally, rce_logs, rce_logs_array, rce_logs_error, rce_logs_exception,
            rce_prints,
        )
        result, constant = Base.CoreLogging.with_logger(() -> rce_run(how, f), Base.CoreLogging.NullLogger())
        @test result == [60.0, 1.0, 0.0]
        # The macro catches the error of a forced bounds check of `x[1]`, which holds the memory of the array since Julia 1.11.
        cautious = f === rce_logs_array && VERSION >= v"1.11-" && Base.JLOptions().check_bounds == 1
        @test constant skip = cautious
    end
end

@testset "The rule and the later read get the array without a shadow ($how)" for how in (rce_with_number, rce_in_constant_ref)
    for f in (rce_bounds, rce_own, rce_helper_writes, rce_passed_untyped)
        @test rce_run(how, f)[1] === RCEStorageError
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

# The function of the rule throws, and its caller, which is differentiated, writes through the error.
@noinline rce_throws(x, a) = (x[1] > 1.0 && throw(RCEHeld(x)); a)
function EnzymeRules.augmented_primal(config, f::Const{typeof(rce_throws)}, ::Type{<:Annotation}, x::Annotation, a::Active)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rce_throws)}, dret, tape, x::Annotation, a::Active) =
    (nothing, dret isa Active ? dret.val : 0.0)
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
