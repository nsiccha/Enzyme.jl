using Enzyme, LinearAlgebra, Test

# An entry of a fresh array read behind a branch, then a call that may write memory for all
# Enzyme knows: BLAS, or a call Julia dispatches at run time (repair
# `reverse_only_array_shadows`).
#
# Before Julia 1.11 an array's data pointer lives in its header. In split mode, libEnzyme kept
# the address of the shadow's data on the tape if a later call might resize the array. It took
# the calls below for such ones, because the bounds check of the guarded read passes the array
# on before it throws. But the array does not escape, so the reverse function allocates its
# shadow anew. The adjoint of the read went into the new shadow and the reverse of the array's
# construction read the old one, so the derivative was lost without an error. Ordinary Reverse
# was wrong too where the read sits in a function that Julia does not inline, which Enzyme
# differentiates in split mode.

function roas_guarded(u, i, P, w)
    p = 2 .* u
    a = i > 0 ? p[i] : 0.0
    return (P * (a .* w))[1]
end

# The read loads its data pointer from a fresh array or from the argument.
function roas_fresh_or_argument(u, i, P, w)
    q = i > 0 ? 2 .* u : u
    a = i < 3 ? q[abs(i)] : 0.0
    return (P * (a .* w))[1]
end

# From one of two fresh arrays.
function roas_two_fresh(u, i, P, w)
    q = i > 0 ? 2 .* u : 3 .* u
    a = i < 3 ? q[abs(i)] : 0.0
    return (P * (a .* w))[1]
end

# From a fresh array of each iteration.
function roas_loop(u, i, P, w)
    s = 0.0
    for k in 1:3
        p = k .* u
        a = i > 0 ? p[i] : 0.0
        s += (P * (a .* w))[1]
    end
    return s
end

# Through a view of the fresh array.
function roas_view(u, i, P, w)
    v = view(2 .* u, 1:2)
    a = i > 0 ? v[i] : 0.0
    return (P * (a .* w))[1]
end

# A guarded write beside the read.
function roas_write(u, i, P, w)
    p = 2 .* u
    if i > 0
        p[i] *= u[3]
    end
    a = p[abs(i)]
    return (P * (a .* w))[1] + sum(p)
end

# An array that a later call does resize: the adjoint of the read belongs in the storage the
# array had before.
function roas_grown(u, i, P, w)
    q = i > 1 ? 2 .* u : 3 .* u
    a = i > 0 ? q[i] : 0.0
    push!(q, a)
    push!(q, a)
    return (P * (a .* w))[1] * sum(q)
end

roas_triple(x) = 3 * x
const ROAS_TABLE = Any[roas_triple]
function roas_dynamic(u, i, P, w)
    p = 2 .* u
    a = i > 0 ? p[i] : 0.0
    return (ROAS_TABLE[1](a)::Float64) * w[1]
end

# The guarded read in a function that is not inlined.
@noinline roas_callee(u, i, P, w) = roas_guarded(u, i, P, w)
roas_nested(u, i, P, w) = roas_callee(u, i, P, w) * u[2]
function roas_branch(u, i, P, w)
    y = roas_callee(u, i, P, w)
    return y > 0 ? y^2 : -y
end

function roas_reverse(f, u, data)
    du = zero(u)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(u), du), map(Const, data)...)
    return du
end

function roas_split(f, u, data)
    du = zero(u)
    args = (Duplicated(copy(u), du), map(Const, data)...)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active{Float64}, map(typeof, args)...
    )
    tape, primal, _ = forward(Const(f), args...)
    # The tape must keep alive every shadow it refers to.
    GC.gc()
    reverse(Const(f), args..., 1.0, tape)
    return du, primal
end

@testset "Guarded read of a fresh array before an opaque call" begin
    u = [-0.5, 0.2, 0.3]
    P = [0.1 * i * j for i in 1:4, j in 1:2]
    w = [0.3, 0.7]
    c = P[1, 1] * w[1] + P[1, 2] * w[2]
    cases = (
        (roas_guarded, 1, [2c, 0, 0]),
        (roas_guarded, 0, [0, 0, 0]),
        (roas_fresh_or_argument, 1, [2c, 0, 0]),
        (roas_fresh_or_argument, -2, [0, c, 0]),
        (roas_fresh_or_argument, 3, [0, 0, 0]),
        (roas_two_fresh, 1, [2c, 0, 0]),
        (roas_two_fresh, -2, [0, 3c, 0]),
        (roas_loop, 1, [6c, 0, 0]),
        (roas_view, 2, [0, 2c, 0]),
        (roas_write, 1, [2 * (c + 1) * u[3], 2, 2 * (c + 1) * u[1] + 2]),
        (roas_write, -2, [2, 2 * (c + 1), 2]),
        (roas_grown, 1, [9c * (6 * u[1] + u[2] + u[3]), 9c * u[1], 9c * u[1]]),
        (roas_dynamic, 1, [6 * w[1], 0, 0]),
        (roas_nested, 1, [2c * u[2], 2c * u[1], 0]),
        (roas_branch, 1, [-2c, 0, 0]),
        (roas_branch, 2, [0, 8 * c^2 * u[2], 0]),
    )
    @testset "$f, entry $i" for (f, i, want) in cases
        data = (i, P, w)
        @test roas_reverse(f, u, data) ≈ want
        du, primal = roas_split(f, u, data)
        @test du ≈ want
        @test primal ≈ f(u, data...)
    end
end
