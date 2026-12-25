using Enzyme, Test

# A function that uses a `Const` array as temporary storage and puts its old numbers back before it returns.
#
# What it stores there has no derivative, so the gradient would lose it. On Julia 1.12 it was zero without an
# error: the store that brings the old numbers back was taken to be the only one.

const RCAError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline function rca_squares(a)
    s = 0.0
    for v in a
        s += v * v
    end
    return s
end
function rca_fill!(W, x)
    for i in eachindex(x)
        W[i] = 2 * x[i]
    end
    return nothing
end
function rca_copy(W, x)
    old = copy(W)
    rca_fill!(W, x)
    s = rca_squares(W)
    copyto!(W, old)
    return s
end
function rca_similar(W, x)
    old = similar(x)
    copyto!(old, W)
    rca_fill!(W, x)
    s = rca_squares(W)
    copyto!(W, old)
    return s
end
function rca_broadcast(W, x)
    old = copy(W)
    W .= 2 .* x
    s = rca_squares(W)
    W .= old
    return s
end
function rca_unsafe(W, x)
    old = similar(W)
    unsafe_copyto!(old, 1, W, 1, 3)
    rca_fill!(W, x)
    s = rca_squares(W)
    unsafe_copyto!(W, 1, old, 1, 3)
    return s
end
function rca_loop(W, x)
    old = copy(W)
    s = 0.0
    for _ in 1:2
        rca_fill!(W, x)
        s += rca_squares(W)
        copyto!(W, old)
    end
    return s
end

# Only numbers without a derivative go in.
function rca_filled(W, x)
    old = copy(W)
    fill!(W, 3.0)
    s = rca_squares(W) * x[1]
    copyto!(W, old)
    return s
end
rca_ones(W, C, x) = (old = copy(W); copyto!(W, C); s = rca_squares(W) * x[1]; copyto!(W, old); s)

rca_x() = [1.0, 2.0, 3.0]
function rca_gradient(::Val{:reverse}, f, given...)
    dx = zeros(3)
    autodiff(Reverse, Const(f), Active, map(Const, given)..., Duplicated(rca_x(), dx))
    return dx
end
function rca_gradient(::Val{:thunk}, f, given...)
    args = (map(Const, given)..., Duplicated(rca_x(), zeros(3)))
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape = forward(Const(f), args...)[1]
    reverse(Const(f), args..., 1.0, tape)
    return last(args).dval
end
rca_gradient(::Val{:forward}, f, given...) = map(1:3) do i
    only(autodiff(Forward, Const(f), map(Const, given)..., Duplicated(rca_x(), Float64.(1:3 .== i))))
end

@testset "$f loses a derivative ($mode)" for f in (rca_copy, rca_similar, rca_broadcast, rca_unsafe, rca_loop),
        mode in (:reverse, :thunk, :forward)
    @test_throws RCAError rca_gradient(Val(mode), f, zeros(3))
end

@testset "only constant numbers ($mode)" for mode in (:reverse, :thunk, :forward)
    W = [4.0, 5.0, 6.0]
    @test rca_gradient(Val(mode), rca_filled, W) ≈ [27.0, 0.0, 0.0]
    @test rca_gradient(Val(mode), rca_ones, W, ones(3)) ≈ [3.0, 0.0, 0.0]
    @test W == [4.0, 5.0, 6.0]
end
