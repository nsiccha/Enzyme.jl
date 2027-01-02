using Enzyme, Test
using Enzyme: EnzymeRules

# A `try` changes a variable or an array, then something in it throws, and the program goes on with
# what was changed. Enzyme lost that change (repair `caught_exceptions`): in both modes for a
# variable, and in Reverse for an array, because LLVM's control flow goes from the start of the
# `try` straight to its `catch`.

const LostUpdate = Enzyme.Compiler.EnzymeCaughtExceptionError

# Julia 1.13 and foreign code can both call setjmp in the same function.
@testset "only the buffer set up by Julia enters a try" begin
    LL = Enzyme.Compiler.LLVM
    LL.Context() do ctx
        ptr = LL.supports_typed_pointers(ctx) ? "i8*" : "ptr"
        mod = parse(
            LL.Module, """
            declare void @ijl_enter_handler($ptr, $ptr)
            declare i32 @__sigsetjmp($ptr, i32) returns_twice
            define i32 @entries($ptr %task) {
                %outer = alloca i8, i32 264, align 16
                %foreign = alloca i8, i32 264, align 16
                call void @ijl_enter_handler($ptr %task, $ptr %outer)
                %entered = call i32 @__sigsetjmp($ptr %outer, i32 0)
                %other = call i32 @__sigsetjmp($ptr %foreign, i32 0)
                ret i32 %entered
            }
            """
        )
        try
            LL.verify(mod)
            @test only(Enzyme.Compiler.handler_entries(mod)).name == "entered"
        finally
            LL.dispose(mod)
        end
    end
end

@noinline fail(k) = k > 1 ? throw(ArgumentError("k")) : nothing
@noinline inactive_fail(k) = k > 1 ? throw(ArgumentError("k")) : nothing
@noinline square(x, k) = k > 1 ? throw(ArgumentError("k")) : x * x
EnzymeRules.inactive(::typeof(inactive_fail), args...) = nothing

mutable struct Total
    sum::Float64
    count::Int
end

module Forms
    import ..fail, ..inactive_fail, ..square, ..Total
    call(x, k) = (
        s = 0.3x; try
            s += x; fail(k)
        catch
            s += 2x
        end; s
    )
    inactive(x, k) = (
        s = 0.3x; try
            s += x; inactive_fail(k)
        catch
            s += 2x
        end; s
    )
    active(x, k) = (
        s = 0.3x; try
            s += x; s += square(x, k)
        catch
            s += 2x
        end; s
    )
    raised(x, k) = (
        s = 0.3x; try
            s += x; k > 1 && error("own")
        catch
            s += 2x
        end; s
    )
    bounds(x, k) = (
        s = 0.3x; v = [x, 2x]; try
            s += x; s += v[k]
        catch
            s += 2x
        end; s
    )
    domain(x, k) = (
        s = 0.3x; try
            s += x; s += sqrt(3.0 - k)
        catch
            s += 2x
        end; s
    )
    parsed(x, k) = (
        s = 0.3x; try
            s += x; parse(Int, k > 1 ? "a" : "1")
        catch
            s += 2x
        end; s
    )
    asserted(x, k) = (
        s = 0.3x; try
            s += x; @assert k < 2
        catch
            s += 2x
        end; s
    )
    empty_catch(x, k) = (
        s = 0.3x; try
            s = x * x; fail(k)
        catch
        end; s
    )
    array(x, k) = (
        s = [0.3x]; try
            s[1] += x; fail(k)
        catch
            s[1] += 2x
        end; s[1]
    )
    ref(x, k) = (
        s = Ref(0.3x); try
            s[] += x; fail(k)
        catch
            s[] += 2x
        end; s[]
    )
    object(x, k) = (
        t = Total(0.3x, 0); try
            t.sum += x; t.count += 1; fail(k)
        catch
            t.sum += t.count * 2x
        end; t.sum
    )
    with_finally(x, k) = (
        s = 0.3x; try
            try
                s += x; fail(k)
            finally
                s += 7x
            end
        catch
            s += 2x
        end; s
    )
    rethrown(x, k) = (
        s = 0.3x; try
            try
                s += x; fail(k)
            catch
                s *= x; rethrow()
            end
        catch
            s += 2x
        end; s
    )
    second(x, k) = (
        s = 0.3x; try
            s += x; fail(1); s *= x; fail(k); s += 9x
        catch
            s += 2x
        end; s
    )
    nested(x, k) = (
        s = 0.3x; try
            s += x; try
                s *= 3x; fail(k)
            catch
                s += x
            end; fail(k)
        catch
            s += 2x
        end; s
    )
    passed_on(x, k) = (
        s = 0.3x; try
            try
                try
                    s += x; fail(k)
                catch
                    s *= 3x; fail(k)
                end; s += x
            catch
                rethrow()
            end
        catch
            s += 2x
        end; s
    )
    # After its cleanup, the `finally` asks whether the inner `try` threw.
    finished(x, k) = (
        s = 0.3x; v = [x, 2x]; try
            try
                s += v[k]
            finally
                s = s * sin(x) + x
            end
        catch
            s += 2x
        end; s
    )
    finished_calls(x, k) = (
        s = 0.3x; r = Ref(x); try
            try
                r[] = x * s; fail(k)
            finally
                s = s * sin(x) + r[]; fail(1)
            end; s += x; fail(k)
        catch
            s += 2x
        end; s + r[]
    )
    passed_twice(x, k) = (
        s = 0.3x; try
            s *= x; try
                s += x; fail(k)
            catch
                s *= 3x; fail(1)
            end; s += x; fail(k)
        catch
            s += 2x
        end; s
    )
    preserved(x, k) = (
        s = [0.3x, x]; try
            GC.@preserve s begin
                p = pointer(s); unsafe_store!(p, unsafe_load(p) + x); fail(k); unsafe_store!(p, unsafe_load(p, 2), 2); fail(k)
            end
        catch
            s[1] += 2x
        end; s[1] * s[2]
    )
    repeated(x, k) = (
        s = 0.3x; for i in 1:3
            try
                s += i * x; i == 2 && fail(k); s *= x
            catch
                s += 2x
            end
        end; s
    )
    from_loop(x, k) = (
        s = 0.3x; try
            for i in 1:(k + 8)
                s += i * x; i > k && k > 1 && error("own")
            end
        catch
            s += 2x
        end; s
    )
    # The code after the exception uses nothing that the `try` changed.
    fallback(x, k) = (
        s = 0.3x; t = 0.0; try
            for i in 1:(k + 3)
                t += x * i; fail(i > 4 ? k : 1)
            end; s += t
        catch
            s = 7x
        end; s
    )
    only_reads(x, k) = (
        u = [0.3x, x]; s = 0.0; for j in 1:3
            try
                s += sum(u) * x; j == 2 && fail(k)
            catch
                s -= x
            end
        end; s + u[1]
    )
    returns(x, k) = (
        u = [0.3x]; try
            u[1] += x; fail(k)
        catch
            return x
        end; u[1]
    )
end

const FORMS = [
    getfield(Forms, name) for name in (
            :call, :inactive, :active, :raised, :bounds, :domain, :parsed, :asserted, :empty_catch, :array, :ref, :object,
            :with_finally, :rethrown, :second, :nested, :passed_on, :finished, :finished_calls, :passed_twice, :preserved, :repeated, :fallback, :only_reads, :returns,
        )
]

# Throws from inside a loop, and from a function that has changed an array itself.
@noinline check(i, k) = i > k ? throw(ArgumentError("k")) : i
@noinline add!(u, x, k) = (u[1] += x; k > 1 && throw(ArgumentError("k")); u[1] += 3x; nothing)
@noinline add_and_throw!(u, x, k) = (k > 1 && (u[1] += x; throw(ArgumentError("k"))); u[1] += 3x; nothing)
slot_in_loop(x, k, n) = (
    s = 0.3x; try
        for i in 1:n
            s += x * i; check(i, k)
        end
    catch
        s += 2x
    end; s
)
array_in_loop(x, k, n) = (
    u = [0.3x, 0.0]; try
        for i in 1:n
            u[1] += x * i; check(i, k)
        end
    catch
        u[1] += 2x
    end; u[1]
)
# Variables that hold two kinds of objects.
objects_in_loop(x, k, n) = (
    u = [0.3x]; r = Ref(x); try
        for i in 1:n
            u = [x * i]; r = Ref(x * x * i); check(i, k)
        end
    catch
        r[] += 2x
    end; u[1] + r[]
)
changed_by_call(x, k, n) = (
    u = [0.3x]; try
        add!(u, x, k)
    catch
        u[1] += 2x
    end; u[1]
)
changed_and_thrown(x, k, n) = (
    u = [0.3x]; try
        add_and_throw!(u, x, k)
    catch
        u[1] += 2x
    end; u[1]
)
changed_unused(x, k, n) = (
    u = [0.3x]; try
        add!(u, x, k)
    catch
        return x * x
    end; u[1]
)

central(f, x, args...) = (f(x + 1.0e-6, args...) - f(x - 1.0e-6, args...)) / 2.0e-6

struct Refusal{T} <: Exception
    value::T
    code::Int
    message::String
end

function read_number(x, k)
    try
        k > 1 && throw(Refusal(x * x, 2, "stop"))
        return x * x
    catch err
        return (err::Refusal{Float64}).value + x
    end
end

@noinline function reject_array(w, x)
    w[1] *= x
    throw(Refusal(w, 2, "stop"))
end

function read_array(x)
    w = [x, 1.0]
    try
        reject_array(w, x)
    catch err
        return (err::Refusal{Vector{Float64}}).value[1] + x
    end
end

@noinline read_at(w, i) = w[i]

function read_bounds_array(x, access)
    w = [3.0, x[1]]
    try
        read_at(w, 5)
    catch err
        return (access(err, :a)::Vector{Float64})[2] * x[1]
    end
    return 0.0
end

function read_after_write(x)
    w = [3.0, 4.0]
    try
        read_at(w, 5)
    catch err
        w[2] = x
        return ((err::BoundsError).a::Vector{Float64})[2] * x
    end
    return 0.0
end

function read_code(x)
    try
        throw(Refusal(x * x, 2, "stop"))
    catch err
        code = (err::Refusal{Float64}).code
        return xor(code, typemin(Int)) < 0 ? 2x : x
    end
end

function read_message(x)
    w = [x * x, 1.0]
    try
        throw(Refusal(w, 2, "stop"))
    catch err
        err isa Refusal{Vector{Float64}} || rethrow()
        return w[1] + (err.code + length(err.message)) * x
    end
end

# The program only moves the number, which Julia 1.12 does with an integer.
struct Measured <: Exception
    value::Float64
end
function store_number(x, y)
    try
        throw(Measured(x[1]))
    catch err
        y[1] = (err::Measured).value
    end
    return y[1]
end
function fill_with_number(x, y)
    try
        throw(Measured(x[1]))
    catch err
        fill!(y, (err::Measured).value)
    end
    return y[1]
end
function push_number(x, y)
    try
        throw(Measured(x[1]))
    catch err
        push!(empty!(y), (err::Measured).value)
    end
    return y[1]
end

@testset "a number in a caught exception that the program only moves: $f" for f in (store_number, fill_with_number, push_number)
    err = Enzyme.Compiler.EnzymeExceptionPayloadError
    @test_throws err autodiff(Reverse, f, Active, Duplicated([1.5], [0.0]), Duplicated([2.5], [0.0]))
    @test_throws err autodiff(Forward, f, Duplicated([1.5], [1.0]), Duplicated([2.5], [0.0]))
end

@testset "floating-point data in a caught exception" begin
    err = Enzyme.Compiler.EnzymeExceptionPayloadError
    @test_throws err autodiff(Reverse, read_number, Active, Active(3.0), Const(5))
    @test_throws err autodiff(Forward, read_number, Duplicated(3.0, 1.0), Const(5))
    @test_throws err autodiff(Reverse, read_array, Active, Active(3.0))
    @test_throws err autodiff(Forward, read_array, Duplicated(3.0, 1.0))
    # The array already holds an active number when the BoundsError is thrown.
    for access in (getproperty, getfield)
        @test read_bounds_array([0.6], access) ≈ 0.36
        # Forward can reject the builtin getfield before loading the number.
        failure = access === getfield ? Union{err, Enzyme.Compiler.EnzymeRuntimeActivityError} : err
        for mode in (Reverse, set_runtime_activity(Reverse))
            @test_throws err autodiff(mode, read_bounds_array, Active, Duplicated([0.6], [0.0]), Const(access))
        end
        for mode in (Forward, set_runtime_activity(Forward))
            @test_throws failure autodiff(mode, read_bounds_array, Duplicated([0.6], [1.0]), Const(access))
        end
    end
    @test_throws err autodiff(Reverse, read_after_write, Active, Active(3.0))
    @test_throws err autodiff(Forward, read_after_write, Duplicated(3.0, 1.0))
    @test autodiff(Reverse, read_number, Active, Active(3.0), Const(1))[1][1] == 6.0
    @test autodiff(Forward, read_number, Duplicated(3.0, 1.0), Const(1))[1] == 6.0
    @test autodiff(Reverse, read_code, Active, Active(3.0))[1][1] == 2.0
    @test autodiff(Forward, read_code, Duplicated(3.0, 1.0))[1] == 2.0
    @test autodiff(Reverse, read_message, Active, Active(3.0))[1][1] == 12.0
    @test autodiff(Forward, read_message, Duplicated(3.0, 1.0))[1] == 12.0
end

# Reverse does not need the value of square to compute its derivative. It still
# has to run the call before leaving the handler that catches its exception.
function caught_square(x, k)
    return try
        square(x, k)
    catch
        2x
    end
end
@testset "a call whose value only the primal needs" for k in (1, 5)
    dx = autodiff(Reverse, caught_square, Active, Active(0.7), Const(k))[1][1]
    @test dx ≈ (k == 1 ? 1.4 : 2.0)
end

@testset "exception in a try: $(nameof(f)), k = $k" for f in FORMS, k in (1, 5)
    x = 0.7
    value, slope = f(x, k), central(f, x, k)
    derivative, primal = autodiff(ForwardWithPrimal, f, Duplicated(x, 1.0), Const(k))
    @test primal ≈ value
    @test derivative ≈ slope atol = 1.0e-7
    derivatives, primal = autodiff(ForwardWithPrimal, f, BatchDuplicated(x, (1.0, 2.0)), Const(k))
    @test primal ≈ value
    @test derivatives[1] ≈ slope atol = 1.0e-7
    @test derivatives[2] ≈ 2slope atol = 1.0e-7
    (derivative, _), primal = autodiff(ReverseWithPrimal, f, Active, Active(x), Const(k))
    @test primal ≈ value
    @test derivative ≈ slope atol = 1.0e-7
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Active{Float64}, Const{Int})
    tape, primal, _ = forward(Const(f), Active(x), Const(k))
    @test primal ≈ value
    @test reverse(Const(f), Active(x), Const(k), 1.0, tape)[1][1] ≈ slope atol = 1.0e-7
end

@testset "what Reverse cannot undo: $(nameof(f))" for f in (slot_in_loop, array_in_loop, objects_in_loop, changed_by_call, changed_and_thrown)
    x, n = 0.7, 9
    in_loop = f in (slot_in_loop, array_in_loop, objects_in_loop)
    throws = in_loop ? 4 : 5
    for k in (in_loop ? n : 1, throws)
        value, slope = f(x, k, n), central(f, x, k, n)
        derivative, primal = autodiff(ForwardWithPrimal, f, Duplicated(x, 1.0), Const(k), Const(n))
        @test primal ≈ value
        @test derivative ≈ slope atol = 1.0e-7
        if k == throws
            @test_throws LostUpdate autodiff(Reverse, f, Active, Active(x), Const(k), Const(n))
        else
            @test autodiff(Reverse, f, Active, Active(x), Const(k), Const(n))[1][1] ≈ slope atol = 1.0e-7
        end
    end
end

# The loop and the call have changed something, but the result doesn't depend on it.
# A throw inside `GC.@preserve`, on a path that skips its end. Forward pointed that end at a begin that
# only the throw reaches, and Julia aborted with "function failed verification".
thrown_preserved(x, k) = (
    s = [0.3x, x]; try
        GC.@preserve s begin
            p = pointer(s); unsafe_store!(p, unsafe_load(p) + x)
            k > 1 && throw(ArgumentError("k"))
            unsafe_store!(p, unsafe_load(p), 2)
        end
    catch
        s[1] += 2x
    end; s[1] * s[2]
)
thrown_preserved_twice(x, k) = (
    s = [0.3x, x]; r = [x]; try
        GC.@preserve s begin
            p = pointer(s)
            GC.@preserve r begin
                q = pointer(r); unsafe_store!(p, unsafe_load(p) + unsafe_load(q))
                k > 1 && throw(ArgumentError("k"))
                unsafe_store!(q, unsafe_load(p))
            end
            unsafe_store!(p, unsafe_load(q), 2)
        end
    catch
        s[1] += 2x
    end; s[1] * s[2] + r[1]
)
# LLVM copies the end of this one, one for each branch.
preserved_in_branches(x, k) = (
    s = [0.3x, x]; try
        GC.@preserve s begin
            p = pointer(s)
            if x > 0
                unsafe_store!(p, unsafe_load(p) + x); fail(k)
            else
                unsafe_store!(p, unsafe_load(p) * x); fail(k + 1)
            end
        end
        x > 0 && (s[2] = 2x)
        fail(k - 1)
    catch
        s[1] += 2x
    end; s[1] * s[2]
)
@testset "a throw inside GC.@preserve: $(nameof(f)), k = $k" for f in (thrown_preserved, thrown_preserved_twice, preserved_in_branches), k in (1, 5)
    x = 0.7
    value, slope = f(x, k), central(f, x, k)
    derivative, primal = autodiff(ForwardWithPrimal, f, Duplicated(x, 1.0), Const(k))
    @test primal ≈ value
    @test derivative ≈ slope atol = 1.0e-7
    if k == 1
        (derivative, _), primal = autodiff(ReverseWithPrimal, f, Active, Active(x), Const(k))
        @test primal ≈ value
        @test derivative ≈ slope atol = 1.0e-7
    else
        # The reverse pass could not close what the exception left preserved.
        @test_throws LostUpdate autodiff(Reverse, f, Active, Active(x), Const(k))
    end
end

@testset "a change that doesn't matter" begin
    @test autodiff(Reverse, changed_unused, Active, Active(0.7), Const(5), Const(9))[1][1] ≈ 1.4
    @test autodiff(Reverse, Forms.fallback, Active, Active(0.7), Const(5))[1][1] ≈ 7.0
end

# An array of the caller, which already holds a derivative.
log_density(x, k) = (
    s = 0.0; try
        for v in x
            s -= v * v
        end; fail(k)
    catch
        return -Inf
    end; s
)
accumulated(x, k, n) = (
    s = 0.0; for j in 1:3
        try
            for i in 1:n
                s += x[i] * j
            end; j == 2 && fail(k)
        catch
            s -= 100
        end
    end; s
)
@testset "arguments" begin
    x, dx = [0.5, 0.25], [3.0, 4.0]
    autodiff(Reverse, log_density, Active, Duplicated(x, dx), Const(5))
    @test dx == [3.0, 4.0]
    autodiff(Reverse, log_density, Active, Duplicated(x, dx), Const(1))
    @test dx == [2.0, 3.5]
    dx = zeros(2)
    autodiff(Reverse, accumulated, Active, Duplicated(x, dx), Const(5), Const(2))
    @test dx == [6.0, 6.0]
end

struct Holder
    w::Vector{Float64}
    scale::Float64
end
mutable struct Model
    params::Vector{Float64}
    cache::Vector{Float64}
end
struct Pair2
    holder::Holder
    model::Model
end
mutable struct Loose
    buffer::Any
end
buffers(::Type{Vector}) = [0.0, 0.0]
buffers(::Type{Holder}) = Holder([0.0], 1.0)
buffers(::Type{Model}) = Model([1.5], [0.0])
buffers(::Type{Pair2}) = Pair2(buffers(Holder), buffers(Model))
buffers(::Type{Loose}) = Loose([0.0])

# On Julia 1.13, reloading the shadows after a jump to the catch could crash
# with two directions, even when the argument was only read after the try.
function changed_before_jump(w, k)
    s = w[2]
    try
        w[1] *= s
        inactive_fail(k)
    catch
        s += 2w[1]
    end
    return s * w[2]
end

function read_after_jump(m, k)
    s = 1.0
    try
        inactive_fail(k)
    catch
        s = 2.0
    end
    return s * m.params[1]
end

mutable struct BoxedFields
    a
    b
    c
end
function read_in_catch(p)
    s = 0.0
    try
        (p.b::Float64) > 1 && error("stop")
    catch
        s = (p.a::Float64) * (p.c::Float64)
    end
    return s
end
function write_then_read(p)
    s = 0.0
    try
        s = 3.0 * (p.a::Float64)
        p.a = 2.0 * (p.b::Float64)
        (p.b::Float64) > 1 && error("stop")
        p.a = 0.0
    catch
        s = (p.a::Float64) * (p.c::Float64)
    end
    return s + (p.a::Float64)
end

@testset "both shadows survive a caught exception" begin
    for k in (1, 5)
        dw = (zeros(2), zeros(2))
        autodiff(Reverse, changed_before_jump, Active, BatchDuplicated([0.9, 0.7], dw), Const(k))
        dm = (make_zero(buffers(Model)), make_zero(buffers(Model)))
        autodiff(Reverse, read_after_jump, Active, BatchDuplicated(buffers(Model), dm), Const(k))
        for i in 1:2
            @test dw[i] ≈ (k == 1 ? [0.0, 1.4] : [0.98, 3.92])
            @test dm[i].params == [k == 1 ? 1.0 : 2.0]
            @test dm[i].cache == [0.0]
        end
    end
    for (f, expected) in ((read_in_catch, [0.75, 0.0, 1.5]), (write_then_read, [0.0, 3.5, 5.0])), n in (1, 2)
        p = BoxedFields(1.5, 2.5, 0.75)
        dp = ntuple(_ -> make_zero(p), n)
        autodiff(Reverse, Const(f), Active, n == 1 ? Duplicated(p, only(dp)) : BatchDuplicated(p, dp))
        for d in dp
            @test [d.a[], d.b[], d.c[]] == expected
        end
    end
end

@noinline fill_in!(u, x, k) = (u[1] += x; k > 1 && throw(ArgumentError("k")); u[1] += 3x; nothing)
Base.@assume_effects :nothrow @noinline quiet!(u, x) = (@inbounds u[1] += x; nothing)

# The `try` changes memory of the caller, which it reaches in different ways.
module Buffers
    import ..fail, ..check, ..fill_in!, ..quiet!
    holder(x, h, k) = (
        h.w[1] = 0.3x; try
            h.w[1] += h.scale * x; fail(k)
        catch
            h.w[1] += 2x
        end; h.w[1]
    )
    field(x, m, k) = (
        m.cache[1] = 0.3x; try
            m.cache[1] += m.params[1] * x; fail(k)
        catch
            m.cache[1] += 2x
        end; m.cache[1]
    )
    fields(x, d, k) = (
        d.holder.w[1] = 0.3x; d.model.cache[1] = x; try
            d.holder.w[1] += x; d.model.cache[1] *= x; fail(k)
        catch
            d.holder.w[1] += 2x
        end; d.holder.w[1] + d.model.cache[1]
    )
    untyped(x, l, k) = (
        b = l.buffer::Vector{Float64}; b[1] = 0.3x; try
            (l.buffer::Vector{Float64})[1] += x; fail(k)
        catch
            b[1] += 2x
        end; b[1]
    )
    replaced(x, m, k) = (
        m.cache[1] = 0.3x; try
            m.cache = [m.cache[1] + x]; fail(k)
        catch
            m.cache[1] += 2x
        end; m.cache[1]
    )
    pointed(x, u, k) = (
        u[1] = 0.3x; GC.@preserve u begin
            p = pointer(u); try
                unsafe_store!(p, unsafe_load(p) + x); fail(k)
            catch
                u[1] += 2x
            end
        end; u[1]
    )
    pointed_in(x, u, k) = (
        u[2] = 0.3x; GC.@preserve u begin
            try
                p = pointer(u) + 8; unsafe_store!(p, unsafe_load(p) + x); fail(k)
            catch
                u[2] += 2x
            end
        end; u[2]
    )
    quiet(x, u, k) = (
        u[1] = 0.3x; try
            quiet!(u, x); fail(k)
        catch
            u[1] += 2x
        end; u[1]
    )
    viewed(x, u, k) = (
        u[2] = 0.3x; v = view(u, 2:2); try
            v[1] += x; fail(k)
        catch
            u[2] += 2x
        end; u[2]
    )
    in_tuple(x, u, k) = (
        t = (u, 2.0); u[1] = 0.3x; try
            t[1][1] += x * t[2]; fail(k)
        catch
            u[1] += 2x
        end; u[1]
    )
    either(x, u, k) = (
        a = [0.3x]; b = [x]; c = k > 3 ? a : b; try
            c[1] += x; fail(k)
        catch
            a[1] += 2x
        end; a[1] * b[1]
    )
    copied(x, u, k) = (
        u .= 0.3x; v = [x, 2x]; try
            copyto!(u, v); fail(k)
        catch
            u[1] += 2x
        end; u[1] + u[2]
    )
    broadcasted(x, u, k) = (
        u .= 0.3x; try
            u .+= x; fail(k)
        catch
            u[1] += 2x
        end; u[1] + u[2]
    )
    # Only the cache is changed and it isn't used, but the other field has a derivative.
    unused_call(x, m, k) = (
        s = 0.0; for j in 1:3
            s += m.params[1] * x * j; try
                fill_in!(m.cache, x, j == 2 ? k : 1)
            catch
                s -= 1.0
            end; m.cache[1] = 0.0
        end; s
    )
    unused_loop(x, m, k) = (
        s = 0.0; for j in 1:3
            s += m.params[1] * x * j; try
                for i in 1:(k + 8)
                    m.cache[1] += x * i; check(i, j == 2 && k > 1 ? 3 : 99)
                end
            catch
                s -= 1.0
            end; m.cache[1] = 0.0
        end; s
    )
end

@testset "a buffer: $f, k = $k" for (f, T) in (
            (:holder, Holder), (:field, Model), (:fields, Pair2), (:untyped, Loose), (:replaced, Model), (:pointed, Vector),
            (:pointed_in, Vector), (:quiet, Vector), (:viewed, Vector), (:in_tuple, Vector), (:either, Vector), (:copied, Vector),
            (:broadcasted, Vector), (:unused_call, Model), (:unused_loop, Model),
        ), k in (1, 5)
    x, f = 0.7, getfield(Buffers, f)
    slope = (f(x + 1.0e-6, buffers(T), k) - f(x - 1.0e-6, buffers(T), k)) / 2.0e-6
    b = buffers(T)
    @test autodiff(Forward, f, Duplicated(x, 1.0), Duplicated(b, make_zero(b)), Const(k))[1] ≈ slope atol = 1.0e-7
    b = buffers(T)
    @test autodiff(Reverse, f, Active, Active(x), Duplicated(b, make_zero(b)), Const(k))[1][1] ≈ slope atol = 1.0e-7
end

field_in_loop(x, m, k) = (
    m.cache[1] = 0.3x; try
        for i in 1:(k + 8)
            m.cache[1] += x * i; check(i, k > 1 ? 3 : 99)
        end
    catch
        m.cache[1] += 2x
    end; m.cache[1]
)
field_by_call(x, m, k) = (
    m.cache[1] = 0.3x; try
        fill_in!(m.cache, x, k)
    catch
        m.cache[1] += 2x
    end; m.cache[1]
)
@testset "a buffer that Reverse cannot undo: $(nameof(f))" for f in (field_in_loop, field_by_call)
    m = buffers(Model)
    @test_throws LostUpdate autodiff(Reverse, f, Active, Active(0.7), Duplicated(m, make_zero(m)), Const(5))
    m = buffers(Model)
    slope = (f(0.7 + 1.0e-6, buffers(Model), 1) - f(0.7 - 1.0e-6, buffers(Model), 1)) / 2.0e-6
    @test autodiff(Reverse, f, Active, Active(0.7), Duplicated(m, make_zero(m)), Const(1))[1][1] ≈ slope atol = 1.0e-7
end

# The `try` hands an array to a function, inside something else. The function changes the array and throws.
struct Nested
    holder::Holder
    b::Float64
end
mutable struct Named
    w::Vector{Float64}
    a::Float64
end
struct Adds
    w::Vector{Float64}
end
@noinline change!(w::AbstractArray, s, k) = (@inbounds w[1] += s; fail(k); s)
@noinline change!(h::Union{Holder, Named, NamedTuple}, s, k) = change!(h.w, s, k)
@noinline change!(n::Nested, s, k) = (@inbounds n.holder.w[1] += s; fail(k); s)
@noinline change!(t::Union{Tuple, Vector{Vector{Float64}}, Vector{Holder}}, s, k) = change!(t[1], s, k)
@noinline change!(p::Ptr{Float64}, s, k) = (unsafe_store!(p, unsafe_load(p) + s); fail(k); s)
@noinline (a::Adds)(s, k) = (@inbounds a.w[1] += s; fail(k); s)
@noinline change_by!(s, k; w, a = 1.0) = (@inbounds w[1] += s * a; fail(k); s)
@noinline named(w, x) = Named(w, x)
@noinline swapped!(a, b, s, k, n) = (n > 0 && swapped!(b, a, s, k, n - 1); n == 0 && change!(a, s, k); s)
@noinline first_of!(a, b, s, k, n) = (n > 0 && second_of!(a, b, s, k, n - 1); n == 0 && change!(a, s, k); s)
@noinline second_of!(a, b, s, k, n) = (n > 0 && first_of!(b, a, s, k, n - 1); s)
const CHANGE = Ref{Any}(change!)
# Objects that get the array later, lose it before the exception, or hold its address.
mutable struct Link
    old::Vector{Float64}
    w::Vector{Float64}
end
struct Spot
    p::Ptr{Float64}
    n::Int
end
mutable struct MutableSpot
    p::Ptr{Float64}
    n::Int
end
@noinline change!(o::Link, s, k) = change!(o.w, s, k)
@noinline change!(h::Union{Spot, MutableSpot}, s, k) = change!(h.p, s, k)
@noinline link(x) = Link([x], [x])
@noinline arrays() = Vector{Float64}[]
@noinline address(w) = pointer(w)
@noinline replace!(o, s, k) = (@inbounds o.w[1] += s; o.w = o.old; fail(k); s)
@noinline take_out!(v, s, k) = (w = pop!(v); @inbounds w[1] += s; fail(k); push!(v, w); s)

module Handed
    import ..Holder, ..Nested, ..Adds, ..change!, ..change_by!, ..named, ..swapped!, ..first_of!, ..second_of!, ..CHANGE
    import ..Link, ..Spot, ..MutableSpot, ..link, ..arrays, ..address, ..replace!, ..take_out!, ..fail
    const WAYS = Function[]
    for (name, call) in (
            :holder => :(change!(Holder(w, x), s, k)), :nested => :(change!(Nested(Holder(w, x), x), s, k)), :given => :(change!(h, s, k)),
            :tuple => :(change!((w, x), s, k)), :named_tuple => :(change!((w = w, a = x), s, k)), :viewed => :(change!(view(w, 1:2), s, k)),
            :reshaped => :(change!(reshape(w, 2, 1), s, k)), :arrays => :(change!([w, [x]], s, k)), :holders => :(change!([Holder(w, x)], s, k)),
            :pointed => :(GC.@preserve w change!(pointer(w), s, k)), :callable => :(Adds(w)(s, k)), :keyword => :(change_by!(s, k; w, a = x)),
            :new_object => :(change!(named(w, x), s, k)), :at_run_time => :(CHANGE[](Holder(w, x), s, k)::Float64),
            :calls_itself => :(swapped!([x], w, s, k, 1)), :call_each_other => :(first_of!(w, [x], s, 1, 9); second_of!([x], w, s, k, 1)),
            :linked_later => :(l = link(x); l.w = w; change!(l, s, k)), :pushed => :(change!(push!(arrays(), w), s, k)),
            :array_copy => :(change!(copy([w, [x]]), s, k)), :filled => :(change!(fill(w, k > 0 ? 2 : 1), s, k)),
            :selected => :(change!(filter(a -> length(a) > 1, [w, [x]]), s, k)), :replaced => :(replace!(o, s, k)),
            :taken_out => :(take_out!(v, s, k)), :replaced_in_loop => :(
                for i in 1:(k + 1)
                    change!(o, s, 1); o.w = o.old; fail(i > k ? k : 1)
                end
            ),
            :returned_pointer => :(GC.@preserve w change!(address(w), s, k)), :pointer_in_struct => :(GC.@preserve w change!(Spot(pointer(w), 2), s, k)),
            :pointer_in_object => :(GC.@preserve w change!(MutableSpot(pointer(w), 2), s, k)),
        )
        @eval $name(x, h, k) = (
            s = 0.3x; w = [0.9, x]; o = Link([x, x], w); v = [[x], w]; try
                $call; s = 0.3x
            catch
                s += 2x
            end; s + w[1] + h.w[1]
        )
        @eval push!(WAYS, $name)
    end
end
@testset "an array handed over in something else: $(nameof(f))" for f in Handed.WAYS
    x, h = 0.7, () -> Holder([1.7, 0.4], 1.3)
    for k in (1, 5)
        slope = (f(x + 1.0e-6, h(), k) - f(x - 1.0e-6, h(), k)) / 2.0e-6
        @test autodiff(Forward, f, Duplicated(x, 1.0), Duplicated(h(), make_zero(h())), Const(k))[1] ≈ slope atol = 1.0e-7
        if k == 1
            @test autodiff(Reverse, f, Active, Active(x), Duplicated(h(), make_zero(h())), Const(k))[1][1] ≈ slope atol = 1.0e-7
        else
            @test_throws LostUpdate autodiff(Reverse, f, Active, Active(x), Duplicated(h(), make_zero(h())), Const(k))
        end
    end
end

# The `try` gets only an address.
@noinline try_change!(p::Ptr{Float64}, x, k) = (
    s = 0.3x; try
        change!(p, s, k)
    catch
        s += 2x
    end; s
)
by_address(x, k) = (w = [0.9, x]; GC.@preserve w (s = try_change!(pointer(w), x, k)); s + w[1])
# A struct that a loop replaces.
struct Five
    a::Float64
    b::Float64
    c::Float64
    d::Float64
    e::Float64
    i::Int
end
@noinline next(p, s) = Five(p.a + s, p.b * s, p.c, p.d, p.e, p.i + 1)
stepwise(x, k) = (
    p = Five(x, x, x, x, x, 1); s = 0.3x; try
        for i in 1:2
            p = next(p, s); fail(i == 2 ? k : 1)
        end
    catch
        s += 2x
    end; s + p.a + p.b
)
# The pass followed the address of this loop for ever.
@noinline function change_all!(p::Ptr{Ptr{Float64}}, n, s, k)
    stop = p + n * sizeof(p)
    while p != stop
        a = unsafe_load(p)
        unsafe_store!(a, unsafe_load(a) + s)
        p += sizeof(p)
    end
    fail(k)
    return s
end
by_addresses(x, k) = (
    w = [0.9, x]; u = [x, x]; s = 0.3x; a = [pointer(w), pointer(u)]; GC.@preserve w u a try
        change_all!(pointer(a), 2, s, k)
    catch
        s += 2x
    end; s + w[1]
)
function in_memory_of_c(x, k)
    p = Ptr{Float64}(Libc.malloc(sizeof(Float64))); unsafe_store!(p, x); s = 0.3x
    try
        for _ in 1:2
            s += change!(p, s, k)
        end
    catch
        s += 2x
    end
    s += unsafe_load(p); Libc.free(p)
    return s
end
@testset "changed where only an address leads: $(nameof(f))" for f in (by_address, by_addresses, in_memory_of_c)
    @test autodiff(Reverse, f, Active, Active(0.7), Const(1))[1][1] ≈ central(f, 0.7, 1) atol = 1.0e-7
    @test_throws LostUpdate autodiff(Reverse, f, Active, Active(0.7), Const(5))
end
@testset "a struct that a loop replaces" for k in (1, 5)
    @test autodiff(Reverse, stepwise, Active, Active(0.7), Const(k))[1][1] ≈ central(stepwise, 0.7, k) atol = 1.0e-7
end

# The memory of an array whose length is only known at run time comes from one of two branches before the `try`.
@noinline fill_up!(w, x, k) = (
    for i in eachindex(w)
        w[i] = x * i; fail(i == 2 ? k : 1)
    end; sum(w)
)
of_length(x, k, n) = (
    w = zeros(n); w[1] = x; s = 0.3x; try
        for _ in 1:2
            s += fill_up!(w, x, k)
        end
    catch
        s += 2x
    end; s + w[2]
)
of_length_unneeded(x, k, n) = (
    w = zeros(n); s = 0.3x; try
        for _ in 1:2
            s += fill_up!(w, x, k)
        end
    catch
        s = 2x
    end; s * x
)
of_a_branch(x, k, n) = (
    w = [[x, 1.0]]; n > 2 && (w[1] = [x, x]); s = 0.3x; try
        for _ in 1:2
            s += fill_up!(w[1], x, k)
        end
    catch
        s += 2x
    end; s + w[1][1]
)
# An earlier run of the same `try` made the array.
function of_an_earlier_run(x, k, n)
    w = [[x, x]]; s = 0.3x
    for i in 1:n
        try
            for j in 1:2
                i == 1 && (w[1] = [s, x])
                change!(w[1], s, i == n ? k : 1)
            end
        catch
            s += 2x
        end
    end
    return s + w[1][1]
end
@testset "changed in an array from elsewhere: $(nameof(f))" for f in (of_length, of_length_unneeded, of_a_branch, of_an_earlier_run)
    @test autodiff(Reverse, f, Active, Active(0.7), Const(1), Const(3))[1][1] ≈ central(f, 0.7, 1, 3) atol = 1.0e-6
    if f === of_length_unneeded
        @test autodiff(Reverse, f, Active, Active(0.7), Const(5), Const(3))[1][1] ≈ central(f, 0.7, 5, 3) atol = 1.0e-6
    else
        @test_throws LostUpdate autodiff(Reverse, f, Active, Active(0.7), Const(5), Const(3))
    end
    @test autodiff(Forward, f, Duplicated(0.7, 1.0), Const(5), Const(3))[1] ≈ central(f, 0.7, 5, 3) atol = 1.0e-6
end

# A reference to the changed array is replaced, so that the object no longer leads to its derivative: after the exception,
# or before it by a function that reaches the object through a new one or by a copy.
mutable struct Owner
    object::Link
    n::Int
end
@noinline replace_in!(h, s, k) = replace!(h.object, s, k)
@noinline replace_first!(h, s, k) = replace!(h[1], s, k)
@noinline copy_over!(v, u, s, k) = (@inbounds v[1][1] += s; copyto!(v, u); fail(k); s)
@noinline shorten!(w, s, k) = (@inbounds w[2] += s; pop!(w); fail(k); s)
@noinline owner_of(o) = Owner(o, 1)
module Replaced
    import ..Link, ..Owner, ..change!, ..replace_in!, ..replace_first!, ..copy_over!, ..shorten!, ..owner_of
    for (name, setup, call, later) in (
            (:after, :(o = Link([x, x], w)), :(change!(o, s, k)), :(o.w = o.old)),
            (:in_array, :(v = [w, [x, x]]), :(change!(v, s, k)), :(v[1] = v[2])),
            (:by_new_object, :(o = Link([x, x], w)), :(replace_in!(Owner(o, 1), s, k)), nothing),
            (:by_function, :(o = Link([x, x], w)), :(replace_in!(owner_of(o), s, k)), nothing),
            (:by_new_array, :(o = Link([x, x], w)), :(replace_first!([o], s, k)), nothing),
            (:by_copy, :(v = [w]; u = [[x, x]]), :(copy_over!(v, u, s, k)), nothing),
        )
        @eval $name(x, k) = (
            w = [0.9, x]; $setup; s = 0.3x; try
                $call
            catch
                s += 2x
            end; $later; s + w[1]
        )
    end
    in_catch(x, k) = (
        w = [0.9, x]; o = Link([x, x], w); s = 0.3x; try
            change!(o, s, k)
        catch
            s += 2x; o.w = o.old
        end; s + w[1]
    )
    # Another array has the same memory.
    shortened(x, k) = (
        w = [0.9, x]; m = reshape(w, 2, 1); s = 0.3x; try
            shorten!(w, s, k)
        catch
            s += 2x
        end; s + m[2]
    )
    # Each round changes an array of its own.
    function in_rounds(x, k)
        o = Link([x, x], [x, x]); s = 0.3x; t = 0.0
        for i in 1:2
            w = o.w = [x, 2x]
            try
                change!(o, s, i == 1 ? k : 1)
            catch
                s += 2x
            end
            t += w[1]
        end
        return s + t
    end
end
@testset "a reference to a changed array is replaced: $(nameof(f))" for f in (
        Replaced.after, Replaced.in_array, Replaced.in_catch, Replaced.in_rounds, Replaced.by_new_object, Replaced.by_function,
        Replaced.by_new_array, Replaced.by_copy, Replaced.shortened,
    )
    # Julia 1.10 doesn't make an array shorter that shares its memory.
    f === Replaced.shortened && VERSION < v"1.11-" && continue
    for mode in (Reverse, set_runtime_activity(Reverse))
        @test autodiff(mode, f, Active, Active(0.7), Const(1))[1][1] ≈ central(f, 0.7, 1) atol = 1.0e-7
        @test_throws LostUpdate autodiff(mode, f, Active, Active(0.7), Const(5))
    end
    @test autodiff(Forward, f, Duplicated(0.7, 1.0), Const(5))[1] ≈ central(f, 0.7, 5) atol = 1.0e-7
end

# A loop of the `try` changes the array in a field and then puts another one there, or a function does that with an object
# that only holds a number. In the `catch`, the object leads to the new one.
mutable struct Number
    value::Float64
end
mutable struct Numbers
    number::Number
    other::Number
end
struct Fixed
    object::Link
    n::Float64
end
@noinline next_array!(o, s) = (@inbounds o.w[1] += s; o.w = o.old; nothing)
@noinline next_number!(o, s, k) = (o.number.value += s; o.number = o.other; fail(k); s)
@noinline last_number!(v, s, k) = (v[2].value += s; pop!(v); fail(k); s)
@noinline replace_inside!(h, s, k) = (@inbounds h.object.w[1] += s; h.object.w = h.object.old; fail(k); s)
module ReplacedInLoop
    import ..fail, ..Link, ..Number, ..Numbers, ..Fixed, ..next_array!, ..next_number!, ..last_number!, ..replace_inside!
    number_in(w::Vector{Float64}) = w[1]
    number_in(n::Number) = n.value
    for (name, setup, loop) in (
            (:array, :(w = [x, 0.9]; o = Link([x, x], w)), :(@inbounds(o.w[1] += s); o.w = o.old)),
            (:by_function, :(w = [x, 0.9]; o = Link([x, x], w)), :(next_array!(o, s))),
            (:in_ref, :(w = [x, 0.9]; o = Ref(w)), :(@inbounds(o[][1] += s); o[] = [x, x])),
            (:number, :(w = Number(x); o = Numbers(w, Number(x))), :(o.number.value += s; o.number = o.other)),
        )
        @eval begin
            # LLVM must not know the number of rounds, or it writes them out one by one and nothing is lost.
            @noinline function $(Symbol(name, :_called))(w, o, x, k)
                s = 0.3x
                try
                    for i in 1:(k + 4)
                        $loop
                        fail(i >= 3 ? k : 1)
                    end
                catch
                    s += 2x
                end
                return s + number_in(w)
            end
            $name(x, k) = ($setup; $(Symbol(name, :_called))(w, o, x, k))
        end
    end
    for (name, setup, call, result) in (
            (:number_in_object, :(n = Number(x); o = Numbers(n, Number(x))), :(next_number!(o, s, k)), :(n.value)),
            (:number_in_array, :(n = Number(x); o = [Number(x), n]), :(last_number!(o, s, k)), :(n.value)),
            (:in_immutable, :(w = [0.9, x]; o = Fixed(Link([x, x], w), x)), :(replace_inside!(o, s, k)), :(w[1])),
            (:in_named_tuple, :(w = [0.9, x]; o = (object = Link([x, x], w), n = x)), :(replace_inside!(o, s, k)), :(w[1])),
        )
        @eval begin
            @noinline $(Symbol(name, :_called))(o, x, k) = (
                s = 0.3x; try
                    s += $call
                catch
                    s += 2x
                end; s
            )
            $name(x, k) = ($setup; $(Symbol(name, :_called))(o, x, k) + $result)
        end
    end
end
right_or_lost(f, k) =
try
    isapprox(autodiff(Reverse, f, Active, Active(0.7), Const(k))[1][1], central(f, 0.7, k); atol = 1.0e-7)
catch err
    err isa LostUpdate || rethrow()
    true
end
@testset "a reference is replaced in a loop or by a function: $(nameof(f))" for f in (
        ReplacedInLoop.array, ReplacedInLoop.by_function, ReplacedInLoop.in_ref, ReplacedInLoop.number, ReplacedInLoop.number_in_object,
        ReplacedInLoop.number_in_array, ReplacedInLoop.in_immutable, ReplacedInLoop.in_named_tuple,
    )
    @test autodiff(Reverse, f, Active, Active(0.7), Const(1))[1][1] ≈ central(f, 0.7, 1) atol = 1.0e-7
    @test right_or_lost(f, 5)
    @test autodiff(Forward, f, Duplicated(0.7, 1.0), Const(5))[1] ≈ central(f, 0.7, 5) atol = 1.0e-7
end

# The `try` is in a function that the differentiated one calls, and gets its array in something that Julia passes by
# reference: `EnzymeInternalError` in Reverse, also where nothing throws. Where only the number of such a struct is used in or
# after the `catch`, Julia 1.12 and 1.13 stopped with `LLVM ERROR: function failed verification`.
struct Params
    w::Vector{Float64}
    a::Float64
end
@noinline change_first!(h, x, k) = (@inbounds h.w[1] += x; fail(k); @inbounds h.w[2] * x)
@noinline change_first!(w::AbstractVector, x, k) = (@inbounds w[1] += x; fail(k); @inbounds w[2] * x)
module InCalled
    import ..change_first!, ..square
    @noinline changes(h, x, k) = (
        s = x; try
            s += change_first!(h, x, k)
        catch
            s += x
        end; s
    )
    @noinline field(h, x, k) = (
        s = x; w = h.w; try
            s += change_first!(w, x, k)
        catch
            s += x
        end; s + w[2]
    )
    @noinline rounds(h, x, k) = (
        s = x; for i in 1:3
            try
                s += change_first!(h, x, i == 2 ? k : 1)
            catch
                s += x
            end
        end; s
    )
    @noinline number_after(h, x, k) = (
        s = x; try
            s += square(x, k)
        catch
            s += x
        end; s + h.a
    )
    @noinline number_in_catch(h, x, k) = (
        s = x; try
            s += square(x, k)
        catch
            s = h.a
        end; s
    )
end
first_of(h) = h.w[1]
first_of(w::AbstractVector) = w[1]
in_called(f, make, x, k) = (h = make(x); f(h, x, k) + first_of(h))
unneeded(f, make, x, k) = (h = make(x); f(h, x, k))
as_struct(x) = Params([x, 0.3], 2x)
as_named_tuple(x) = (w = [x, 0.3], a = 2x)
as_mutable(x) = Link([x, x], [x, 0.3])
as_view(x) = view([x, 0.3, x], 1:2)
@testset "a try in a called function: $(nameof(f)), $(nameof(make))" for (f, make, changes) in (
        (InCalled.changes, as_struct, true), (InCalled.changes, as_named_tuple, true), (InCalled.changes, as_mutable, true),
        (InCalled.changes, as_view, true), (InCalled.field, as_struct, true), (InCalled.rounds, as_struct, true),
        (InCalled.number_after, as_struct, false), (InCalled.number_after, as_named_tuple, false),
        (InCalled.number_in_catch, as_struct, false), (InCalled.number_in_catch, as_named_tuple, false),
    )
    reverse(g, k) = autodiff(Reverse, g, Active, Const(f), Const(make), Active(0.7), Const(k))[1][3]
    # If Julia 1.10 knows the value of `k`, it can drop the `catch` and return a wrong value.
    value(g, x, k) = Base.invokelatest(g, f, make, x, k)
    slope(g, k) = (value(g, 0.7 + 1.0e-6, k) - value(g, 0.7 - 1.0e-6, k)) / 2.0e-6
    @test reverse(in_called, 1) ≈ slope(in_called, 1) atol = 1.0e-7
    if changes
        @test_throws LostUpdate reverse(in_called, 5)
    else
        @test reverse(in_called, 5) ≈ slope(in_called, 5) atol = 1.0e-7
        @test reverse(unneeded, 5) ≈ slope(unneeded, 5) atol = 1.0e-7
        both = autodiff(ReverseWithPrimal, unneeded, Active, Const(f), Const(make), Active(0.7), Const(5))
        @test both[1][3] ≈ slope(unneeded, 5) atol = 1.0e-7
        @test both[2] ≈ value(unneeded, 0.7, 5)
    end
    @test autodiff(Forward, in_called, Const(f), Const(make), Duplicated(0.7, 1.0), Const(5))[1] ≈ slope(in_called, 5) atol = 1.0e-7
end

# With runtime activity, the shadow of the constant array is that array itself. What it holds is no derivative.
@noinline scaled!(o, s, k) = (@inbounds o.w[1] += s * o.old[1]; fail(k); s)
function beside_constant(c, w, x, k)
    o = Link(c, w)
    s = 0.3x
    try
        scaled!(o, s, k)
    catch
        s += 2x
    end
    w[1] = x
    w[2] = x
    return s + w[1] + o.old[1]
end
@testset "constant data in a changed object, k = $k" for k in (1, 5)
    given = (Const([2.0]), Duplicated([1.0, 2.0], [0.0, 0.0]), Active(0.7), Const(k))
    @test autodiff(set_runtime_activity(Reverse), beside_constant, Active, given...)[1][3] ≈ (k == 1 ? 1.3 : 3.3)
end

# A task that the `try` waits for fails, or changes something before the `try` throws. Reverse waited for ever for the reverse
# pass of the task. Run as tasks, so that the test ends then too.
@noinline task_body(w, x, k) = (@inbounds w[2] *= x; fail(k); nothing)
@noinline wait_and_fail(t, k) = (wait(t); fail(k); nothing)
module WithTask
    import ..fail, ..task_body, ..wait_and_fail
    waits(x, k) = (
        w = [x, x]; s = 0.3x; try
            wait(Threads.@spawn task_body(w, x, k)); s *= x
        catch
            s += 2x
        end; s + w[2]
    )
    fetches(x, k) = (
        s = 0.3x; try
            s += fetch(Threads.@spawn (fail(k); x * x))::Float64
        catch
            s += 2x
        end; s
    )
    in_function(x, k) = (
        w = [x, x]; s = 0.3x; t = Threads.@spawn task_body(w, x, 1); try
            wait_and_fail(t, k); s *= x
        catch
            s += 2x
        end; s + w[2]
    )
    in_loop(x, k) = (
        w = [x, x]; s = 0.3x; try
            for i in 1:3
                wait(Threads.@spawn task_body(w, x, 1)); fail(i == 2 ? k : 1)
            end
        catch
            s += 2x
        end; s + w[2]
    )
end
@testset "a task in a try: $(nameof(f))" for f in (WithTask.waits, WithTask.fetches, WithTask.in_function, WithTask.in_loop)
    result(k) = (
        t = Threads.@spawn try
            autodiff(Reverse, f, Active, Active(0.7), Const(k))[1][1]
        catch err
            err
        end; timedwait(() -> istaskdone(t), 600.0) === :ok ? fetch(t) : nothing
    )
    @test result(1) ≈ central(f, 0.7, 1) atol = 1.0e-7
    @test result(5) isa LostUpdate
end

# One call in a `try` takes the lock for files and timers, and a later one releases it. With a handler around the first call
# alone, leaving that handler on Julia 1.10 released the lock at once, and Julia crashed some time after it. The wait for a
# timer does the same in Julia's own code.
@noinline pause() = (sleep(0.001); nothing)
EnzymeRules.inactive(::typeof(pause)) = nothing
module HoldsLock
    import ..fail, ..pause
    locked(x, k) = (
        w = [x, x]; s = 0.3x; try
            w[2] *= x; Base.iolock_begin(); fail(k); Base.iolock_end(); s *= x
        catch
            s += 2x
        end; s + w[2]
    )
    pauses(x, k) = (
        w = [x, x]; s = 0.3x; try
            w[2] *= x; pause(); fail(k); s *= x
        catch
            s += 2x
        end; s + w[2]
    )
end
@testset "a lock that a later call in the try releases: $(nameof(f)), k = $k" for f in (HoldsLock.locked, HoldsLock.pauses), k in (1, 5)
    @test autodiff(Reverse, f, Active, Active(0.7), Const(k))[1][1] ≈ central(f, 0.7, k) atol = 1.0e-7
    # Each wait takes the lock again.
    @test (foreach(_ -> sleep(0.001), 1:3); true)
end

# A test of the arguments fails before the `try` changed anything. What the calls behind it change does not matter then.
@noinline check_first(k) = k == 5 ? throw(ArgumentError("k")) : nothing
@noinline scale_first!(w, x, k) = (w[1] *= x; k == 7 && fail(k); nothing)
@noinline swap_first!(o, x, k) = (o.w[1] *= x; o.w = o.old; k == 7 && fail(k); nothing)
module CheckFirst
    import ..check_first, ..scale_first!, ..swap_first!, ..Link
    scaled(x, k) = (
        w = [x, 2x]; s = 0.3x; try
            check_first(k); scale_first!(w, x, k)
        catch
            s += 2x
        end; s + w[1]
    )
    in_branches(x, k) = (
        w = [x, 2x]; s = 0.3x; try
            check_first(k); x > 0 ? scale_first!(w, x, k) : scale_first!(w, 2x, k)
        catch
            s += 2x
        end; s + w[1]
    )
    swapped(x, k) = (
        o = Link([x, 2x], [3x, x]); s = 0.3x; try
            check_first(k); swap_first!(o, x, k)
        catch
            s += 2x
        end; s + o.w[1]
    )
    # A call in a loop gets no handler of its own.
    looped(x, k) = (
        w = [x, 2x]; s = 0.3x; try
            check_first(k)
            for i in 1:3
                scale_first!(w, x, i == 2 ? k : 1)
            end
        catch
            s += 2x
        end; s + w[1]
    )
    threads(x, k) = (
        w = [x, 2x]; s = 0.3x; try
            check_first(k)
            Threads.@threads for i in 1:2
                w[i] *= x
            end
            s = sum(w)
        catch
            s += 2x
        end; s + w[2]
    )
    tasks(x, k) = (
        w = [x, 2x]; s = 0.3x; try
            check_first(k)
            @sync for i in 1:2
                Threads.@spawn w[i] *= x
            end
            s = sum(w)
        catch
            s += 2x
        end; s + w[2]
    )
end
@testset "a check before the first change: $(nameof(f))" for f in (
        CheckFirst.scaled, CheckFirst.in_branches, CheckFirst.swapped, CheckFirst.looped, CheckFirst.threads, CheckFirst.tasks,
    )
    for k in (1, 5)
        @test autodiff(Reverse, f, Active, Active(0.7), Const(k))[1][1] ≈ central(f, 0.7, k) atol = 1.0e-7
    end
    f in (CheckFirst.threads, CheckFirst.tasks) || @test_throws LostUpdate autodiff(Reverse, f, Active, Active(0.7), Const(7))
end

# A half precision number that a loop of the `try` changes.
@noinline half_step(p, s) = p + Float16(s)
half(x, k) = (
    p = Float16(x); s = 0.3x; try
        for i in 1:2
            p = half_step(p, s); fail(i == 2 ? k : 1)
        end
    catch
        s += 2x
    end; s + Float64(p)
)
@testset "a half precision number in a loop" begin
    @test autodiff(Reverse, half, Active, Active(0.7), Const(1))[1][1] ≈ 1.9 atol = 1.0e-2
    @test autodiff(Reverse, half, Active, Active(0.7), Const(5))[1][1] ≈ 3.9 atol = 1.0e-2
end

# Nearly all memory is allocated where the check notes the arrays of `v`, right after the exception. When it did so before
# Julia had left the handler, a collection there read the stack of the function that threw: a crash.
@noinline many_arrays!(v, x, k) = (v[1][1] *= x; fail(k); v[1][1])
in_many_arrays(v, x, k) = (
    s = x; try
        s += many_arrays!(v, x, k)
    catch
        s *= 2
    end; s + v[1][1]
)
@testset "a collection right after the exception" begin
    v, dv = [[1.0] for _ in 1:50_000], [[0.0] for _ in 1:50_000]
    before = Base.gc_num()
    raised = 0
    for _ in 1:60
        v[1][1] = 1.0
        try
            autodiff(Reverse, in_many_arrays, Active, Duplicated(v, dv), Active(0.7), Const(5))
        catch err
            err isa LostUpdate || rethrow()
            raised += 1
        end
    end
    @test raised == 60
    @test Base.GC_Diff(Base.gc_num(), before).pause > 0
end

# The reverse pass needs the arrays in two fields after an inner `try`: `EnzymeInternalError` on Julia 1.12 and 1.13.
two_fields(x, k) = (
    o = Link([0.3, x], [x, 0.8]); s = x; try
        try
            s *= o.w[k]
        catch
        end
        s += o.w[2] * o.old[1]
    catch
    end; s
)
@testset "two fields after an inner try, k = $k" for k in (2, 5)
    @test autodiff(Reverse, two_fields, Active, Active(0.7), Const(k))[1][1] ≈ central(two_fields, 0.7, k) atol = 1.0e-7
end

# Notes about what a loop does are no numbers.
noted(x, k) = (
    notes = String[]; s = 0.3x; try
        for i in 1:3
            push!(notes, "step"); fail(i == 3 ? k : 1)
        end
    catch
        s += 2x
    end; s + length(notes)
)
@testset "a list of notes in a try, k = $k" for k in (1, 5)
    @test autodiff(Reverse, noted, Active, Active(0.7), Const(k))[1][1] ≈ central(noted, 0.7, k) atol = 1.0e-7
end

# Such a function has changed something else than what the derivative needs, as a work array next to the parameters.
struct Worker
    params::Vector{Float64}
    cache::Vector{Float64}
end
@noinline work!(m, s, k) = (@inbounds m.cache[1] = m.params[1] * s; fail(k); m.cache[1])
@noinline work_on!((p, cache), s, k) = (@inbounds cache[1] = p[1] * s; fail(k); cache[1])
@noinline fill_first!(t, s, k) = (@inbounds t[1] = s; fail(k); t[1])
@noinline copied(p) = (copy(p), 1.0)
@noinline worker(p, x) = Worker(p, [x, x])
# The caller uses the array again. Clearing an element in the callee
# has to clear its adjoint before the caller undoes the initial store.
@noinline function reset_on_failure!(w, k)
    try
        fail(k)
    catch
        w[2] = 1.5
    end
    return nothing
end
@noinline function reset_after_try!(w, k)
    try
        fail(k)
    catch
    end
    w[2] = 0.0
    return nothing
end
function sum_after_reset(x, k, reset!)
    w = [x, x]
    reset!(w, k)
    return sum(w)
end

function clear_cache(x, m, k)
    s = 0.3x
    try
        s = work!(m, s, k)
    catch
        s = 2x
    end
    m.cache[1] = 0.0
    return s * m.params[1]
end

@testset "overwriting an element with a constant, k = $k" for k in (1, 5)
    for reset! in (reset_on_failure!, reset_after_try!)
        dx = autodiff(Reverse, sum_after_reset, Active, Active(0.7), Const(k), Const(reset!))[1][1]
        @test dx == (reset! === reset_on_failure! && k == 1 ? 2.0 : 1.0)
    end
    m = Worker([1.5, 0.5], zeros(2))
    dm = make_zero(m)
    dx = autodiff(Reverse, clear_cache, Active, Active(0.7), Duplicated(m, dm), Const(k))[1][1]
    @test dx ≈ (k == 1 ? 0.675 : 3.0)
    @test dm.params ≈ [k == 1 ? 0.63 : 1.4, 0.0]
    @test dm.cache == zeros(2)
end

@noinline add_step!(w, s) = (@inbounds w[1] += s; s)
function try_each_step(x, k)
    a = Any[[x, x]]
    s = 0.3x
    for i in 1:3
        try
            add_step!(a[1]::Vector{Float64}, s)
            inactive_fail(k)
        catch
            s += 2x
        end
    end
    return s + (a[1]::Vector{Float64})[1]
end

@testset "a loop with an array in an Any slot" begin
    @test autodiff(Reverse, try_each_step, Active, Active(0.7), Const(1))[1][1] ≈ 2.2
    try
        dx = autodiff(Reverse, try_each_step, Active, Active(0.7), Const(5))[1][1]
        @test dx ≈ 14.2
    catch err
        @test err isa LostUpdate
    end
end

function reassign_before_failure(x, k)
    w = [x]
    other = [3x]
    try
        k > 1 && (w = other)
        fail(k)
    catch
        w[1] *= 2
    end
    return w[1]
end

@testset "a try can replace the saved reference" for k in (1, 5)
    dx = autodiff(Reverse, reassign_before_failure, Active, Active(0.7), Const(k))[1][1]
    @test dx == (k == 1 ? 1.0 : 6.0)
end

module Unneeded
    import ..Worker, ..work!, ..work_on!, ..fill_first!, ..copied, ..worker
    using LinearAlgebra: mul!
    for (name, call) in (
            :in_struct => :(work!(m, s, k)), :in_tuple => :(work_on!((m.params, m.cache), s, k)), :in_new_struct => :(work!(worker(w, x), s, k)),
            :in_copy => :(fill_first!(copied(m.params)[1], s, k)), :in_product => :(t = [0.0, 0.0]; mul!(t, [x 1.0; 2.0 x], w); fill_first!(t, s, k)),
        )
        @eval $name(x, m, k) = (
            s = 0.3x; w = [0.9, x]; try
                s = $call
            catch
                s = 2x
            end; s * m.params[1] + w[1] * w[2]
        )
    end
end
@testset "a work array that a throw leaves changed: $(nameof(f)), k = $k" for f in (
            Unneeded.in_struct, Unneeded.in_tuple, Unneeded.in_new_struct, Unneeded.in_copy, Unneeded.in_product,
        ), k in (1, 5)
    x, m = 0.7, () -> Worker([1.5, 0.5], [0.0, 0.0])
    slope = (f(x + 1.0e-6, m(), k) - f(x - 1.0e-6, m(), k)) / 2.0e-6
    @test autodiff(Reverse, f, Active, Active(x), Duplicated(m(), make_zero(m())), Const(k))[1][1] ≈ slope atol = 1.0e-7
end

# The exception comes from a function that is only known at run time.
const FAIL, SQUARE = Ref{Any}(fail), Ref{Any}(square)
fails_at_run_time(x, k) = (
    s = 0.3x; try
        s += x; FAIL[](k)
    catch
        s += 2x
    end; s
)
squares_at_run_time(x, k) = (
    s = 0.3x; u = [x, 2x]; try
        u[1] += x; s += SQUARE[](x, k)::Float64
    catch
        u[2] += x
    end; s + u[1] * u[2]
)
@testset "an exception from a function known at run time: $(nameof(f)), k = $k" for f in (fails_at_run_time, squares_at_run_time), k in (1, 5)
    slope = central(f, 0.7, k)
    @test autodiff(Forward, f, Duplicated(0.7, 1.0), Const(k))[1] ≈ slope atol = 1.0e-7
    @test autodiff(Reverse, f, Active, Active(0.7), Const(k))[1][1] ≈ slope atol = 1.0e-7
end

# With too many arguments, `typeof` throws.
two_types(x, k) = (
    s = 0.3x; try
        s += x; k > 1 && typeof(k, 2)
    catch
        s += 2x
    end; s
)
@testset "a builtin that throws, k = $k" for k in (1, 5)
    @test autodiff(Reverse, two_types, Active, Active(0.7), Const(k))[1][1] ≈ central(two_types, 0.7, k) atol = 1.0e-7
end

# Many calls that can throw, each after a change. LLVM's SLP vectorizer took a minute for 100 of them.
@eval many_calls(x, k) = (
    s = 0.3x; w = [0.9, x]; try
        $((:(w[2] = w[2] * x + s; s += 0.1w[1]; fail(k == $i ? 5 : 1)) for i in 1:60)...)
    catch
        s += 2x
    end; s + w[1] + w[2]
)
function slp_marks(handlers)
    calls = join("  %r$i = call i32 @julia.except_enter()\n" for i in 1:handlers)
    LL = Enzyme.Compiler.LLVM
    return LL.Context() do ctx
        mod = parse(LL.Module, "declare i32 @julia.except_enter()\ndefine void @f() {\n$(calls)  ret void\n}\n")
        f = LL.functions(mod)["f"]
        attrs = LL.function_attributes(f)
        skipped = Enzyme.Compiler.skip_slp!(f)
        marked = haskey(attrs, :noimplicitfloat)
        restored = Enzyme.Compiler.restore_after_slp!(f)
        return (; skipped, marked, restored, left = length(collect(attrs)))
    end
end
@testset "many calls in a try, k = $k" for k in (1, 30, 99)
    @test autodiff(Reverse, many_calls, Active, Active(0.7), Const(k))[1][1] ≈ central(many_calls, 0.7, k) atol = 1.0e-7
    @test autodiff(Forward, many_calls, Duplicated(0.7, 1.0), Const(k))[1] ≈ central(many_calls, 0.7, k) atol = 1.0e-7
end
@testset "the SLP vectorizer skips many handlers" begin
    @test slp_marks(16) == (; skipped = false, marked = false, restored = false, left = 0)
    @test slp_marks(17) == (; skipped = true, marked = true, restored = true, left = 0)
end

# No method fits this call, so it throws before anything changes. One that is defined later does change the array.
function add_late end
add_late(w::Int, name) = nothing
late(x, name) = (
    w = [x, 1.0]; s = 0.0; try
        w[1] *= x; add_late(w, name); s = 1.0
    catch
        s = 2x
    end; s + w[1]
)
late_gradient() = Base.invokelatest(autodiff, Reverse, late, Active, Active(3.0), Const("a"))[1][1]
@testset "a call that no method fits" begin
    @test late_gradient() == 8.0
    @eval @noinline add_late(w::Vector{Float64}, name) = (w[1] *= w[1]; length(name) > 0 && error("late"); nothing)
    @test_throws Enzyme.Compiler.EnzymeCaughtExceptionError late_gradient()
end

# The derivative throws where the program does.
own_error(x, k) = (
    s = 0.3x; v = [x, 2x]; r = Ref(x); try
        try
            r[] = v[1] * x; s += v[k]
        finally
            s = s * sin(x) + x
        end
    catch
        k > 1 && error("thrown by the catch")
    end; s + r[]
)
@testset "a catch that throws" begin
    @test autodiff(Forward, own_error, Duplicated(0.7, 1.0), Const(1))[1] ≈ central(own_error, 0.7, 1) atol = 1.0e-7
    @test autodiff(Reverse, own_error, Active, Active(0.7), Const(1))[1][1] ≈ central(own_error, 0.7, 1) atol = 1.0e-7
    @test_throws "thrown by the catch" autodiff(Forward, own_error, Duplicated(0.7, 1.0), Const(5))
    @test_throws "thrown by the catch" autodiff(Reverse, own_error, Active, Active(0.7), Const(5))
end

# A `try` at the head of a loop. LLVM copies the head to the block before the loop, and Julia then enters the
# same `try` from two places.
head_of_loop(x, k, n) = (
    s = 0.3x; for i in 1:n
        try
            s += i * x
            fail(i > 1 ? k : 1)
        catch
            s += 2i * x * x
        end
    end; s
)
head_with_array(x, k, n) = (
    s = 0.3x; u = [x, 2x]; for i in 1:n
        try
            u[1] = u[1] * x + i
            s += square(u[2], i > 2 ? k : 1)
        catch
            s += u[1]
        end
    end; s + u[1]
)
head_in_try(x, k, n) = (
    s = 0.3x; try
        for i in 1:n
            try
                s = s * sin(x) + i
                fail(k)
            finally
                s *= 2x
            end
            s += i * x
        end
    catch
        s += x
    end; s
)
# A `catch` that leaves the loop.
head_returns(x, k, n) = (
    s = 0.3x; for i in 1:n
        try
            s += i * x
            fail(i > 2 ? k : 1)
        catch
            return s * x
        end
        s *= sin(x)
    end; s
)
head_breaks(x, k, n) = (
    s = 0.3x; u = [x, 2x]; for i in 1:n
        try
            u[1] = u[1] * x + i
            s += square(u[2], i > 2 ? k : 1)
        catch
            s += u[1]
            break
        end
        s = s * sin(x) + i
    end; s + u[1]
)
# What the derivative throws, or the code after it.
function caught_after(mode, f, x, args...)
    try
        autodiff(mode, f, x, map(Const, args)...)
        error("after the derivative")
    catch err
        return err
    end
end
@testset "a try at the head of a loop: $(nameof(f)), k = $k" for f in (head_of_loop, head_with_array, head_in_try, head_returns, head_breaks), k in (1, 5)
    x, n = 0.7, 4
    value, slope = f(x, k, n), central(f, x, k, n)
    derivative, primal = autodiff(ForwardWithPrimal, f, Duplicated(x, 1.0), Const(k), Const(n))
    @test primal ≈ value
    @test derivative ≈ slope atol = 1.0e-6
    # Reverse cannot undo what the outer `try` did before an exception from inside its loop.
    lost = f === head_in_try && k > 1
    if !lost
        (derivative, _), primal = autodiff(ReverseWithPrimal, f, Active, Active(x), Const(k), Const(n))
        @test primal ≈ value
        @test derivative ≈ slope atol = 1.0e-6
    end
    # The derivative leaves the caller its own `catch`.
    @test caught_after(Forward, f, Duplicated(x, 1.0), k, n) == ErrorException("after the derivative")
    @test caught_after(Reverse, f, Active(x), k, n) == (lost ? LostUpdate() : ErrorException("after the derivative"))
end

# Enzyme adds an error to the inner `catch`, which may write to the array of a callable that is not
# `Const`, and the code after it stays. The first `try` ends there too. On Julia 1.10, Reverse counted the
# code after it as still inside, and took a handler off that was not its own, which ended Julia.
struct TryAfterTry
    w::Vector{Float64}
end
@noinline tail_sum(w, i, x) = i > length(w) ? 0.0 : w[i] * x + tail_sum(w, i + 1, x)
function (h::TryAfterTry)(x)
    s = 0.3x
    try
        try
        catch
            try
                s += h.w[2] * x
                s += tail_sum(h.w, 3, x) * 0.5
            catch
                error("wrapped")
            end
        end
        try
        catch
            return s * x
        end
    catch
    end
    return s
end
@testset "a try after another one" begin
    h = TryAfterTry([1.7, 2.0, -0.6])
    derivative, primal = autodiff(ForwardWithPrimal, h, Duplicated(0.7, 1.0))
    @test primal ≈ 0.21
    @test derivative ≈ 0.3
    (derivative,), primal = autodiff(ReverseWithPrimal, h, Active, Active(0.7))
    @test primal ≈ 0.21
    @test derivative ≈ 0.3
    # The handlers of Julia are still in order.
    @test (
        try
            error("later")
        catch err
            err
        end
    ) isa ErrorException
end

@testset "the error says what to do" begin
    msg = sprint(showerror, LostUpdate())
    @test occursin("Reverse mode cannot compute this gradient", msg)
    @test occursin("Forward", msg)
    @test occursin("Forward mode cannot compute this derivative", sprint(showerror, LostUpdate(true)))
end

# The checks of code with a `try` look up no method, which strict checks refuse.
@testset "no generic calls: $(nameof(f))" for f in (Forms.call, Forms.active, head_of_loop)
    args = f === head_of_loop ? (Const(1), Const(4)) : (Const(1),)
    report = Enzyme.derivative_report() do
        autodiff(ForwardWithPrimal, f, Duplicated(0.7, 1.0), args...)
        autodiff(ReverseWithPrimal, f, Active, Active(0.7), args...)
    end
    findings = [finding for derivative in report.derivatives for finding in derivative.findings]
    @test !any(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box), findings)
end


# Constructing a BoundsError can pass the whole input array to a call. Distinguish
# that from an exception constructor that actually changes the input.
module Recovery
    using Enzyme, Test
    explicit_bounds(x) = (
        s = 0.0; for i in 1:3
            s += try
                i > length(x) ? throw(ArgumentError("i")) : x[i]^2
            catch
                2 * x[1]
            end
        end; s
    )
    implicit_bounds(x) = (
        s = 0.0; for i in 1:3
            s += try
                x[i]^2
            catch
                2 * x[1]
            end
        end; s
    )
    read_outside(x) = (
        s = try
            x[3]^2
        catch
            2 * x[1]
        end; s
    )
    read_at_index(x, i) = (
        s = try
            i > length(x) ? throw(ArgumentError("i")) : x[i]^2
        catch
            2 * x[1]
        end; s
    )
    checked_loop(x) = (
        s = 0.0; for i in 1:3
            s += try
                i > length(x) ? error("i") : @inbounds(x[i]^2)
            catch
                2 * x[1]
            end
        end; s
    )
    constant_fallback(x) = (
        try
            x[3]^2
        catch
            7.0
        end
    )
    write_outside(x) = (
        try
            x[3] = 5.0; x[1]^2
        catch
            2 * x[1]
        end
    )
    missing_key(x) = (
        try
            get(Dict(1 => 2.0), length(x) + 5, nothing) * x[1]
        catch
            2 * x[1]
        end
    )
    invalid_view(x) = (
        try
            sum(view(x, 1:(length(x) + 1)))
        catch
            2 * x[1]
        end
    )
    negative_root(x) = (
        try
            x[1] * sqrt(-abs(x[1]))
        catch
            2 * x[1]
        end
    )

    struct Refused <: Exception
        x::Vector{Float64}
    end
    struct Loose <: Exception
        x; y
    end
    struct Clears <: Exception
        x::Vector{Float64}; Clears(x) = (x[1] = 5.0; new(x))
    end
    @noinline make(x) = Clears(x)

    typed_exception(x) = (
        try
            x[1] > 0 && throw(Refused(x)); x[1]^2
        catch
            2 * x[1]
        end
    )
    untyped_exception(x) = (
        try
            x[1] > 0 && throw(Loose(x, x[1])); x[1]^2
        catch
            2 * x[1]
        end
    )
    mutating_exception(x) = (
        try
            x[1] > 0 && throw(Clears(x)); x[1]^2
        catch
            2 * x[1]
        end
    )
    size_message(x) = (
        try
            x[1] > 0 && throw(DimensionMismatch("size $(size(x))")); x[1]^2
        catch
            2 * x[1]
        end
    )
    array_message(x) = (
        try
            x[1] > 0 && error("bad $x"); x[1]^2
        catch
            2 * x[1]
        end
    )
    scalar_message(x) = (
        try
            x[1] > 0 && throw(ArgumentError("bad $(x[1])")); x[1]^2
        catch
            2 * x[1]
        end
    )
    inexact(x) = (
        try
            Int(x[1] + 0.5) * x[1]
        catch
            2 * x[1]
        end
    )
    invalid_shape(x) = (
        try
            reshape(x, 3, 4)[1]
        catch
            2 * x[1]
        end
    )
    mismatched_sizes(x) = (
        try
            sum(x .+ x[1:1] .+ [1.0, 2.0, 3.0])
        catch
            2 * x[1]
        end
    )
    invalid_product(x) = (
        try
            x * x
        catch
            2 * x[1]
        end
    )
    typed_catch(x) = (
        s = 0.0; for i in 1:3
            try
                s += x[i]
            catch e
                e isa BoundsError || rethrow(); s += 2 * x[1]
            end
        end; s
    )
    change_before_bounds(x) = (
        y = copy(x); try
            y[1] = 3x[1]; y[3]
        catch
        end; y[1] * x[2]
    )
    invalid_copy(x) = (
        try
            copyto!(x, 1, x, 2, 5); x[1]
        catch
            2 * x[1]
        end
    )
    mutating_factory(x) = (
        try
            x[1] > 0 && throw(make(x)); x[1]^2
        catch
            2 * x[1]
        end
    )

    # A successful copy can affect the derivative even when another call throws.
    function copy_then_throw(x)
        try
            copyto!(x, 1, x, 2, 1)
            error("after the copy")
        catch
            return 2 * x[1]
        end
    end

    const CASES = (
        (explicit_bounds, 7.0, [4.0, 4.0]),
        (implicit_bounds, 7.0, [4.0, 4.0]),
        (read_outside, 2.0, [2.0, 0.0]),
        (read_at_index, 2.0, [2.0, 0.0]),
        (checked_loop, 7.0, [4.0, 4.0]),
        (constant_fallback, 7.0, [0.0, 0.0]),
        (write_outside, 2.0, [2.0, 0.0]),
        (missing_key, 2.0, [2.0, 0.0]),
        (invalid_view, 2.0, [2.0, 0.0]),
        (negative_root, 2.0, [2.0, 0.0]),
        (typed_exception, 2.0, [2.0, 0.0]),
        (untyped_exception, 2.0, [2.0, 0.0]),
        (mutating_exception, 10.0, [0.0, 0.0]),
        (size_message, 2.0, [2.0, 0.0]),
        (array_message, 2.0, [2.0, 0.0]),
        (scalar_message, 2.0, [2.0, 0.0]),
        (inexact, 2.0, [2.0, 0.0]),
        (invalid_shape, 2.0, [2.0, 0.0]),
        (mismatched_sizes, 2.0, [2.0, 0.0]),
        (invalid_product, 2.0, [2.0, 0.0]),
        (typed_catch, 5.0, [3.0, 1.0]),
        (change_before_bounds, 6.0, [6.0, 3.0]),
        (invalid_copy, 2.0, [2.0, 0.0]),
        (mutating_factory, 10.0, [0.0, 0.0]),
        (copy_then_throw, 4.0, [0.0, 2.0]),
    )

    # Several cases deliberately access an array out of bounds.
    if Base.JLOptions().check_bounds != 2
        @testset "recover from an exception in $(nameof(f))" for (f, value, gradient) in CASES
            x = [1.0, 2.0]
            dx = zero(x)
            args = f === read_at_index ? (3,) : ()
            @test f(copy(x), args...) == value
            _, primal = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dx), map(Const, args)...)
            @test primal == value
            @test dx == gradient
        end
    end
end
