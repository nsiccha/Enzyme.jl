using Enzyme, Test

# `unsafe_wrap` around the data of an array without a derivative.
#
# The array that it makes can also hold numbers with a derivative, so it needs derivative storage. That was the
# constant data itself: Forward took the numbers there for derivatives, and Reverse added to them, which
# changed the constant array of the caller.

wcd_wrap(W::Vector) = unsafe_wrap(Array, pointer(W), length(W))
wcd_matrix(W::Vector) = unsafe_wrap(Array, pointer(W), (length(W) ÷ 2, 2))

struct WCDHeld
    a::Vector{Float64}
end
const WCD_GLOBAL = [3.0, 4.0, 5.0, 6.0]

wcd_reads(W, x) = wcd_wrap(W)[1] * x[1]
wcd_stores(W, x) = (x[1] = wcd_wrap(W)[1] * x[1]; x[1])
wcd_in_matrix(W, x) = (x[1] = wcd_matrix(W)[1, 1] * x[1]; x[1])
wcd_field(p, x) = (x[1] = wcd_wrap(p.a)[1] * x[1]; x[1])
wcd_global(W, x) = (x[1] = wcd_wrap(WCD_GLOBAL)[1] * x[1]; x[1])
# All elements, in a loop that the wrapper outlives.
function wcd_loop(W, x)
    w = wcd_wrap(W)
    s = 0.0
    for i in eachindex(x)
        x[i] = w[i] * x[i]
        s += x[i]
    end
    return s
end
# Chosen when the function runs.
function wcd_either(W, x)
    w = x[1] > 0 ? wcd_wrap(W) : x
    return w[1] * x[1]
end

const WCD_PROGRAMS = (
    (wcd_reads, identity, [3.0, 0.0, 0.0, 0.0]), (wcd_stores, identity, [3.0, 0.0, 0.0, 0.0]),
    (wcd_in_matrix, identity, [3.0, 0.0, 0.0, 0.0]), (wcd_field, WCDHeld, [3.0, 0.0, 0.0, 0.0]),
    (wcd_global, identity, [3.0, 0.0, 0.0, 0.0]), (wcd_loop, identity, [3.0, 4.0, 5.0, 6.0]),
    (wcd_either, identity, [3.0, 0.0, 0.0, 0.0]),
)

function wcd_gradient(::Val{:reverse}, f, p, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Const(p), Duplicated(x, dx))
    return dx
end
function wcd_gradient(::Val{:runtime_activity}, f, p, x)
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), Const(f), Active, Const(p), Duplicated(x, dx))
    return dx
end
function wcd_gradient(::Val{:thunk}, f, p, x)
    dx = zero(x)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Const{typeof(p)}, Duplicated{typeof(x)})
    tape, _, _ = fwd(Const(f), Const(p), Duplicated(x, dx))
    rev(Const(f), Const(p), Duplicated(x, dx), 1.0, tape)
    return dx
end
function wcd_gradient(::Val{:forward}, f, p, x)
    grad = zero(x)
    for k in eachindex(x)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Const(p), Duplicated(copy(x), dx)))
    end
    return grad
end
function wcd_gradient(::Val{:batched_forward}, f, p, x)
    dxs = ntuple(k -> (dx = zero(x); dx[k] = 1.0; dx), Val(4))
    return collect(only(autodiff(Forward, Const(f), Const(p), BatchDuplicated(x, dxs))))
end
function wcd_gradient(::Val{:batched_reverse}, f, p, x)
    dxs = (zero(x), zero(x))
    autodiff(Reverse, (y, p, x) -> (y[1] = f(p, x); nothing), BatchDuplicated([0.0], ([1.0], [2.0])), Const(p), BatchDuplicated(x, dxs))
    @test dxs[2] ≈ 2 .* dxs[1]
    return dxs[1]
end

const WCD_MODES = (:reverse, :runtime_activity, :thunk, :forward, :batched_forward, :batched_reverse)

@testset "$f ($mode)" for (f, hold, expected) in WCD_PROGRAMS, mode in WCD_MODES
    W = [3.0, 4.0, 5.0, 6.0]
    # The second call sees what the first one did to the constant data.
    for call in 1:2
        @test wcd_gradient(Val(mode), f, hold(W), [2.0, 1.0, 1.0, 1.0]) ≈ expected
        @test W == [3.0, 4.0, 5.0, 6.0]
        @test WCD_GLOBAL == [3.0, 4.0, 5.0, 6.0]
    end
end

# What the function stores through the wrapper has a derivative as long as it reads it from there.
function wcd_written(W, x)
    w = wcd_wrap(W)
    w[1] = x[1] * x[2]
    return w[1] * x[1]
end
@testset "Numbers stored through the wrapper ($mode)" for mode in WCD_MODES
    for call in 1:2
        @test wcd_gradient(Val(mode), wcd_written, zeros(4), [2.0, 1.0, 1.0, 1.0]) ≈ [4.0, 4.0, 0.0, 0.0]
    end
end

# Each wrapper has derivative storage of its own, and the constant array has none. So what the function stores through
# one and reads some other way has no derivative.
const WCDError = Enzyme.Compiler.EnzymeRuntimeActivityError
wcd_two_wrappers(W, x) = (wcd_wrap(W)[1] = x[1] * x[2]; wcd_wrap(W)[1] * x[1])
wcd_read_directly(W, x) = (wcd_wrap(W)[1] = x[1] * x[2]; W[1] * x[1])
wcd_written_directly(W, x) = (W[1] = x[1] * x[2]; wcd_wrap(W)[1] * x[1])
wcd_shifted(W, x) = (unsafe_wrap(Array, pointer(W, 2), 2)[1] = x[1] * x[2]; W[2] * x[1])
wcd_in_field(p, x) = (wcd_wrap(p.a)[1] = x[1] * x[2]; p.a[1] * x[1])
@testset "$f raises ($mode)" for (f, hold) in (
            (wcd_two_wrappers, identity), (wcd_read_directly, identity), (wcd_written_directly, identity),
            (wcd_shifted, identity), (wcd_in_field, WCDHeld),
        ), mode in (:reverse, :thunk, :forward, :batched_forward)

    @test_throws WCDError wcd_gradient(Val(mode), f, hold(zeros(4)), [2.0, 1.0, 1.0, 1.0])
end

# Two wrappers of which one is only read before the other is written, and one that the function does not read.
function wcd_apart(W, x)
    a = wcd_wrap(W)[1]
    wcd_wrap(W)[1] = x[1]
    return a * x[2]
end
@testset "Wrappers that lose nothing ($mode)" for mode in WCD_MODES
    @test wcd_gradient(Val(mode), (W, x) -> (wcd_wrap(W)[1] = x[1]; x[1]^2), zeros(4), [2.0, 1.0, 1.0, 1.0]) ≈ [4.0, 0.0, 0.0, 0.0]
    mode in (:forward, :batched_reverse) && continue
    @test wcd_gradient(Val(mode), wcd_apart, [3.0, 0.0, 0.0, 0.0], [2.0, 1.0, 1.0, 1.0]) ≈ [0.0, 3.0, 0.0, 0.0]
end

# Indices have no derivative.
function wcd_indices(I, x)
    k = unsafe_wrap(Array, pointer(I), length(I))
    x[1] = x[k[1]] * x[1]
    return x[1]
end
@testset "Wrapped integers ($mode)" for mode in WCD_MODES
    I = [2, 1]
    @test wcd_gradient(Val(mode), wcd_indices, I, [2.0, 5.0, 1.0, 1.0]) ≈ [5.0, 2.0, 0.0, 0.0]
    @test I == [2, 1]
end
