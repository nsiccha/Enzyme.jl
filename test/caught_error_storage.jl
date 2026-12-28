using Enzyme, Test

# An error can hold data of the function that threw it, such as the array in a `BoundsError`. Enzyme has no
# derivative for what a `catch` block reads from its error, and lost that of numbers stored there without an error.
struct CESError <: Exception
    b::Vector{Float64}
end
mutable struct CESNumber <: Exception
    v::Float64
end
@noinline ces_get(b, i) = b[i]
@noinline ces_throw(b) = throw(CESError(b))
@noinline ces_throw_number(m) = throw(m)
@noinline ces_put!(b, v) = (b[1] = v; nothing)
@noinline ces_solve(y) = y > 0.5 ? throw(DomainError(y, "too large")) : 2y
@noinline ces_log(io, e, v) = (print(io, e, " ", v); nothing)

# These store `x[1]` in `b` through the error, and then read it from `b`.
ces_typed(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = x[1]
    end; b[1] * x[1]
)
ces_dynamic(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        e.a[1] = x[1]
    end; b[1] * x[1]
)
ces_helper(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        ces_put!(e.a::Vector{Float64}, x[1])
    end; b[1] * x[1]
)
ces_own(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        (e::CESError).b[1] = x[1]
    end; b[1] * x[1]
)
ces_number(x) = (
    m = CESNumber(3.0); try
        ces_throw_number(m)
    catch e
        (e::CESNumber).v = x[1]
    end; m.v * x[1]
)
ces_copyto(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        copyto!(e.a::Vector{Float64}, x)
    end; b[1] * x[1]
)
ces_broadcast(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64}) .= 2 .* x
    end; b[1] * x[1]
)
ces_view(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        v = view(e.a, 1:1)
        v[1] = x[1]
    end; b[1] * x[1]
)
# The store comes after the `catch` block.
ces_after(x) = (
    b = [3.0, 4.0]; r = try
        ces_get(b, 5)
    catch e
        e
    end; (r.a::Vector{Float64})[1] = x[1]; b[1] * x[1]
)
ces_kept(x) = (
    b = [3.0, 4.0]; r = Ref{Any}(); try
        ces_get(b, 5)
    catch e
        r[] = e
    end; (r[].a::Vector{Float64})[1] = x[1]; b[1] * x[1]
)
ces_chosen(x) = (
    b = [3.0, 4.0]; c = zeros(2); a = try
        ces_get(b, 5)
        c
    catch e
        e.a::Vector{Float64}
    end; a[1] = x[1]; b[1] * x[1]
)
@noinline ces_catcher!(b, v) = (
    try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = v
    end; nothing
)
ces_below(x) = (b = [3.0, 4.0]; ces_catcher!(b, x[1]); b[1] * x[1])
const CES_LOST = (
    ces_typed, ces_dynamic, ces_helper, ces_own, ces_number, ces_copyto, ces_broadcast, ces_view, ces_after, ces_kept,
    ces_chosen, ces_below,
)

# No number with a derivative goes through the error, or the program never gets there.
ces_read(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        s = (e.a::Vector{Float64})[2]
    end; s * x[1]
)
ces_copy(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        c = copy(e.a::Vector{Float64})
        c[1] = x[1]
        s = c[1] * c[2]
    end; s
)
ces_copy_dynamic(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        c = copy(e.a)
        c[1] = x[1]
        s = (c[1] * c[2])::Float64
    end; s
)
ces_other(x) = (
    b = [3.0, 4.0]; c = zeros(2); try
        ces_get(b, 5)
    catch e
        c[1] = x[1]
        c[2] = (e.a::Vector{Float64})[2]
    end; c[1] * c[2]
)
ces_not_thrown(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 1)
    catch e
        (e.a::Vector{Float64})[1] = x[1]
    end; b[1] * x[1]
)
ces_other_chosen(x) = (
    b = [3.0, 4.0]; c = zeros(2); a = try
        ces_get(b, 1)
        c
    catch e
        e.a::Vector{Float64}
    end; a[1] = x[1]; c[1] * x[2]
)
ces_fallback(x) = (
    r = try
        ces_solve(x[1])
    catch e
        e isa DomainError || rethrow()
        3 * x[1]
    end; r * x[2]
)
ces_rethrow(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 1)
    catch e
        rethrow()
    end; b[1] = x[1]; b[1] * x[1]
)
const CES_RIGHT = (
    ces_read, ces_copy, ces_copy_dynamic, ces_other, ces_not_thrown, ces_other_chosen, ces_fallback, ces_rethrow,
)
# With runtime activity only: the plain modes refuse them for another reason on some versions of Julia.
ces_constant(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = 7.0
    end; b[1] * x[1]
)
ces_message(x) = (
    b = [3.0, 4.0]; n = 0; try
        ces_get(b, 5)
    catch e
        n = length(sprint(showerror, e))
    end; b[1] * x[1] + 0 * n
)
ces_logged(x) = (
    io = IOBuffer(); try
        ces_solve(x[1])
    catch e
        ces_log(io, e, x[1])
    end; x[1] * x[2] + 0 * position(io)
)
const CES_RIGHT_WITH_RUNTIME_ACTIVITY = (ces_constant, ces_message, ces_logged)

function ces_differences(f, x)
    d = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        d[i] = (f(up) - f(down)) / 2.0e-6
    end
    return d
end
function ces_gradient(mode, f, x)
    dx = zero(x)
    autodiff(mode, Const(f), Active, Duplicated(copy(x), dx))
    return dx
end
# Two gradients at once, with the seeds 1 and 3.
ces_into!(out, f, x) = (out[] = f(x); nothing)
function ces_gradients(mode, f, x)
    dx = (zero(x), zero(x))
    out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(3.0)))
    autodiff(mode, Const(ces_into!), Const, out, Const(f), BatchDuplicated(copy(x), dx))
    return dx
end
ces_forward(mode, f, x, dx) = autodiff(mode, Const(f), Duplicated, Duplicated(copy(x), dx))[1]

const CES_REVERSE = (Reverse, set_runtime_activity(Reverse))
const CES_FORWARD = (Forward, set_runtime_activity(Forward))
const CES_RAISES = Enzyme.Compiler.EnzymeRuntimeActivityError

@testset "A number stored through a caught error: $f" for f in CES_LOST
    x = [0.6, 1.3]
    for mode in CES_REVERSE
        @test_throws CES_RAISES ces_gradient(mode, f, x)
        @test_throws CES_RAISES ces_gradients(mode, f, x)
    end
    for mode in CES_FORWARD
        @test_throws CES_RAISES ces_forward(mode, f, x, [1.0, 0.0])
    end
end

function ces_check(f, reverse, forward)
    x = [0.6, 1.3]
    want = ces_differences(f, x)
    for mode in reverse
        @test ces_gradient(mode, f, x) ≈ want rtol = 1.0e-6 atol = 1.0e-9
        dx = ces_gradients(mode, f, x)
        @test dx[1] ≈ want rtol = 1.0e-6 atol = 1.0e-9
        @test dx[2] ≈ 3 .* want rtol = 1.0e-6 atol = 1.0e-9
    end
    for mode in forward
        @test ces_forward(mode, f, x, [1.0, 0.0]) ≈ want[1] rtol = 1.0e-6 atol = 1.0e-9
        @test ces_forward(mode, f, x, [0.0, 1.0]) ≈ want[2] rtol = 1.0e-6 atol = 1.0e-9
    end
    return
end

@testset "A program that catches an error: $f" for f in CES_RIGHT
    ces_check(f, CES_REVERSE, CES_FORWARD)
end

@testset "A program that catches an error, with runtime activity: $f" for f in CES_RIGHT_WITH_RUNTIME_ACTIVITY
    ces_check(f, CES_REVERSE[2:2], CES_FORWARD[2:2])
end

@testset "What a caught error leads to" begin
    shares = Enzyme.Compiler.shares_caught_data
    a = [1.0, 2.0]
    err = BoundsError(a, 5)
    @test shares(err, a)
    @test shares(err, view(a, 1:1))
    @test shares(err, reshape(a, 1, 2))
    @test shares(err, Any[a])
    @test shares(CESError(a), a)
    @test !shares(err, copy(a))
    @test !shares(err, 5)
    @test !shares(err, "text")
    @test !shares(err, Float64[])
end
