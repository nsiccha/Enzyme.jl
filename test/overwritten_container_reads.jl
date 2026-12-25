using Enzyme, LinearAlgebra, Test

# One array passed as `Duplicated` that also sits inside a `Const` tuple, object, view or callable,
# or the other way around.
#
# What the function stores in the array has a derivative, also where it reads it back through the
# `Const` argument, but there Enzyme finds none: the gradient lost that part without an error. The
# derivative now raises, as for two arrays passed on their own (test/overwritten_const_reads.jl).
# Containers that share no element with the other argument never raise.

const OHRError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct OHRHeld
    a::Vector{Float64}
end
struct OHRTwo
    n::Int
    a::Vector{Float64}
    b::Vector{Float64}
end
struct OHRDeep
    k::Int
    h::OHRHeld
end
struct OHRUnset
    n::Int
    a::Vector{Float64}
    OHRUnset(n) = new(n)
end
mutable struct OHRMutable
    a::Vector{Float64}
end
struct OHRCall{F}
    a::Vector{Float64}
    f::F
end
(c::OHRCall)(x) = c.f(c.a, x)

# Reads what it stored: the gradient is `8x` for one array and zero for two.
function ohr_late(W, x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    s = 0.0
    for i in eachindex(W)
        s += W[i]^2
    end
    return s
end
# Reads every element of `W` before it stores one there.
function ohr_first(W, x)
    for i in eachindex(x)
        x[i] = W[i] * x[i]
    end
    s = 0.0
    for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
# Reads all of `W` before it stores anything.
function ohr_before(W, x)
    s = 0.0
    for i in eachindex(W)
        s += W[i] * x[i]
    end
    for i in eachindex(x)
        x[i] = s * x[i]
    end
    return x[1] + x[2]
end
ohr_gradient(::typeof(ohr_late), W, x, shared) = shared ? 8 .* x : zero(x)
ohr_gradient(::typeof(ohr_first), W, x, shared) = 2 .* W .^ 2 .* x
ohr_gradient(::typeof(ohr_before), W, x, shared) = W .* (x[1] + x[2]) .+ [dot(W, x), dot(W, x), 0.0]

ohr_itself(p) = p
ohr_first_field(p) = p[1]
ohr_field(p) = p.a
ohr_second_field(p) = p.b
ohr_deep_field(p) = p.h.a
@noinline ohr_field_not_inlined(p) = p.a
@noinline ohr_call_not_inlined(f, p, x) = f(p.a, x)

# How an argument holds the array `x`, and how the function gets it out.
const OHR_CONTAINERS = [
    ("tuple", x -> (x, 1), ohr_first_field),
    ("named tuple", x -> (; n = 2, a = x), ohr_field),
    ("struct", OHRHeld, ohr_field),
    ("struct, not inlined", OHRHeld, ohr_field_not_inlined),
    ("second array", x -> OHRTwo(1, [3.0], x), ohr_second_field),
    ("struct in a struct", x -> OHRDeep(1, OHRHeld(x)), ohr_deep_field),
    ("mutable struct", OHRMutable, ohr_field),
    ("Ref", Ref, getindex),
    ("adjoint", adjoint, parent),
    ("tuple of 40", x -> ntuple(i -> i == 1 ? x : [1.0], 40), ohr_first_field),
    ("view", x -> view(x, :), ohr_itself),
    ("range", x -> view(x, 1:3), ohr_itself),
]

ohr_mode(::Val{:reverse}, f, p, q, dq) = autodiff(Reverse, f, Active, p, Duplicated(q, dq))
function ohr_mode(::Val{:thunk}, f, p, q, dq)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, typeof(f), Active, typeof(p), Duplicated{typeof(q)})
    tape, _, _ = fwd(f, p, Duplicated(q, dq))
    return rev(f, p, Duplicated(q, dq), 1.0, tape)
end

# The gradient for `x` of `f(p, q)`, where `hold` makes `q` from `x`.
function ohr_run(mode, f, p, x, hold)
    dx = zero(x)
    ohr_mode(mode, Const(f), Const(p), hold(x), hold(dx))
    return dx
end
function ohr_run(::Val{:forward}, f, p, x, hold)
    x0 = copy(x)
    grad = similar(x)
    for k in eachindex(x)
        copyto!(x, x0)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Const(p), Duplicated(hold(x), hold(dx))))
    end
    return grad
end

ohr_x() = [1.0, 2.0, 1.5]
const OHR_MODES = (:reverse, :thunk, :forward)

# With `shared`, both arguments have the same array.
function ohr_check(mode, body, hold_const, get_const, hold_shadowed, get_shadowed; shared, raises)
    f = (p, q) -> body(get_const(p), get_shadowed(q))
    x = ohr_x()
    W = shared ? x : [0.5, 2.5, 3.0]
    expected = ohr_gradient(body, copy(W), copy(x), shared)
    p = hold_const(W)
    if raises
        @test_throws OHRError ohr_run(Val(mode), f, p, x, hold_shadowed)
    else
        @test ohr_run(Val(mode), f, p, x, hold_shadowed) ≈ expected
    end
    return nothing
end

@testset "The array is in a Const $name ($mode)" for (name, hold, get) in OHR_CONTAINERS, mode in OHR_MODES
    # Where a view starts is only known when the function runs.
    views = name in ("view", "range")
    ohr_check(mode, ohr_late, hold, get, identity, identity; shared = true, raises = true)
    ohr_check(mode, ohr_first, hold, get, identity, identity; shared = true, raises = views)
    ohr_check(mode, ohr_before, hold, get, identity, identity; shared = true, raises = false)
    for body in (ohr_late, ohr_first, ohr_before)
        ohr_check(mode, body, hold, get, identity, identity; shared = false, raises = false)
    end
end

@testset "The array is in a Duplicated $name ($mode)" for (name, hold, get) in OHR_CONTAINERS, mode in OHR_MODES
    # All arrays of a `Duplicated` tuple need a shadow of their own size.
    name == "tuple of 40" && continue
    views = name in ("view", "range")
    ohr_check(mode, ohr_late, identity, identity, hold, get; shared = true, raises = true)
    ohr_check(mode, ohr_first, identity, identity, hold, get; shared = true, raises = views)
    ohr_check(mode, ohr_late, identity, identity, hold, get; shared = false, raises = false)
    ohr_check(mode, ohr_late, hold, get, hold, get; shared = true, raises = true)
    ohr_check(mode, ohr_before, hold, get, hold, get; shared = true, raises = false)
    ohr_check(mode, ohr_late, hold, get, hold, get; shared = false, raises = false)
end

function ohr_call(::Val{:reverse}, c, x)
    dx = zero(x)
    autodiff(Reverse, Const(c), Active, Duplicated(x, dx))
    return dx
end
function ohr_call(::Val{:thunk}, c, x)
    dx = zero(x)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(c)}, Active, Duplicated{typeof(x)})
    tape, _, _ = fwd(Const(c), Duplicated(x, dx))
    rev(Const(c), Duplicated(x, dx), 1.0, tape)
    return dx
end
function ohr_call(::Val{:forward}, c, x)
    x0 = copy(x)
    grad = similar(x)
    for k in eachindex(x)
        copyto!(x, x0)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(c), Duplicated(x, dx)))
    end
    return grad
end
ohr_closure(W, body) = x -> body(W, x)

@testset "The array is in the callable ($mode)" for mode in OHR_MODES, make in (OHRCall, ohr_closure)
    x = ohr_x()
    @test_throws OHRError ohr_call(Val(mode), make(x, ohr_late), x)
    for body in (ohr_first, ohr_before)
        x = ohr_x()
        expected = ohr_gradient(body, copy(x), copy(x), true)
        @test ohr_call(Val(mode), make(x, body), x) ≈ expected
    end
    @test ohr_call(Val(mode), make(ohr_x(), ohr_late), ohr_x()) == zeros(3)
end

@testset "A function that is not inlined ($mode)" for mode in OHR_MODES
    x = ohr_x()
    late = (p, x) -> ohr_call_not_inlined(ohr_late, p, x)
    @test_throws OHRError ohr_run(Val(mode), late, OHRHeld(x), x, identity)
    first = (p, x) -> ohr_call_not_inlined(ohr_first, p, x)
    expected = ohr_gradient(ohr_first, copy(x), copy(x), true)
    @test ohr_run(Val(mode), first, OHRHeld(x), x, identity) ≈ expected
end

# Reads `W` and `x` after the store.
function ohr_product(W, x)
    s = 0.0
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    for i in eachindex(W, x)
        s += W[i] * x[i]
    end
    return s
end

# Many arrays on each side. Loop `i` stores in array `i` of `q` and reads array `i` of `p`, before the store
# if `first`, else after it. Loop `i` runs before loop `i + 1`.
const OHR_MANY = 7
struct OHRMany{N}
    v::NTuple{N, Vector{Float64}}
end
@generated function ohr_many(p, q, ::Val{first}) where {first}
    body = quote
        s = 0.0
    end
    for i in 1:OHR_MANY
        step = first ? :(x[k] = w[k] * x[k]; s += x[k]) : :(x[k] = 2 * x[k]; s += w[k] * x[k])
        loop = quote
            let w = p.v[$i], x = q.v[$i]
                for k in eachindex(x)
                    $step
                end
            end
        end
        push!(body.args, loop)
    end
    push!(body.args, :(return s))
    return body
end
ohr_many_first(p, q) = ohr_many(p, q, Val(true))
ohr_many_after(p, q) = ohr_many(p, q, Val(false))
# The same arrays as arguments of their own.
ohr_plain(f, a, b, c, x, y, z) = f(a, x) + f(b, y) + f(c, z)

@testset "Many arrays ($mode)" for mode in OHR_MODES, (f, first) in ((ohr_many_first, true), (ohr_many_after, false))
    positions = mode === :reverse ? [(i, j) for i in 1:OHR_MANY for j in 1:OHR_MANY] : [(1, 1), (OHR_MANY, 2), (2, OHR_MANY)]
    asked = 0
    for (i, j) in positions
        w = [fill(0.5 + n, 3) for n in 1:OHR_MANY]
        x = [fill(1.0, 3) for _ in 1:OHR_MANY]
        w[i] = x[j]
        dx = [zeros(3) for _ in 1:OHR_MANY]
        p, q, dq = OHRMany(Tuple(w)), OHRMany(Tuple(x)), OHRMany(Tuple(dx))
        lost = first ? i > j : i >= j
        expected = [(first ? 1.0 : 2.0) .* copy(v) for v in w]
        raised = try
            if mode === :forward
                autodiff(Forward, Const(f), Const(p), Duplicated(q, OHRMany(Tuple([ones(3) for _ in 1:OHR_MANY]))))
            else
                ohr_mode(Val(mode), Const(f), Const(p), q, dq)
            end
            false
        catch e
            e isa OHRError || rethrow()
            true
        end
        asked += raised == lost && (lost || mode === :forward || dx ≈ expected)
    end
    @test asked == length(positions)
end

@testset "Many arguments" begin
    for (i, j, lost) in ((1, 1, true), (3, 1, true), (1, 3, false), (0, 0, false))
        w = [[0.5, 2.5, 3.0] for _ in 1:3]
        x = [ohr_x() for _ in 1:3]
        i == 0 || (w[i] = x[j])
        dx = [zeros(3) for _ in 1:3]
        run() = autodiff(Reverse, Const(ohr_plain), Active, Const(ohr_product), map(Const, w)..., map(Duplicated, x, dx)...)
        if lost
            @test_throws OHRError run()
        else
            expected = [2 .* copy(v) for v in w]
            run()
            @test dx ≈ expected
        end
    end
end

# A branch or a loop chooses the container that the function reads.
mutable struct OHRLink
    a::Vector{Float64}
    next::Union{Nothing, OHRLink}
    b::Vector{Float64}
end
struct OHRPair
    a::Vector{Float64}
    b::Vector{Float64}
end
ohr_hold(::Type{OHRLink}, a) = OHRLink(a, nothing, [7.0, 7.0, 7.0])
ohr_hold(::Type{OHRPair}, a) = OHRPair(a, [7.0, 7.0, 7.0])
@noinline ohr_noinline(f, p, q, x, n) = f(p, q, x, n)
ohr_choose_first(p, q, x, n) = ohr_before((n > 0 ? p : q).a, x)
ohr_choose_late(p, q, x, n) = ohr_late((n > 0 ? p : q).a, x)
ohr_choose_callee(p, q, x, n) = ohr_noinline(ohr_choose_late, p, q, x, n)
function ohr_choose_in_loop(p, q, x, n)
    s = 0.0
    for k in 1:4
        c = isodd(k + n) ? p : q
        s += c.a[1]^2
        x[1] = 2 * x[1]
    end
    return s
end
function ohr_swap(p, q, x, n)
    s = 0.0
    for _ in 1:3
        s += dot(p.a, x)
        p, q = q, p
    end
    return s + ohr_late(x, x)
end
function ohr_last(p, n)
    for _ in 1:n
        next = p.next
        next === nothing && break
        p = next
    end
    return p
end
ohr_list_first(p, q, x, n) = ohr_before(ohr_last(p, n).a, x)
ohr_list_late(p, q, x, n) = ohr_late(ohr_last(p, n).a, x)
# The array gets into another field, of an object with a second name.
function ohr_move_chosen(p, q, x, n)
    c = n > 0 ? p : q
    c.b = c.a
    return ohr_late(p.b, x)
end
ohr_move(p, q, x, n) = (p.b = p.a; ohr_late(q.b, x))

function ohr_run_two(::Val{:reverse}, f, p, q, x, n)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Const(p), Const(q), Duplicated(x, dx), Const(n))
    return dx
end
function ohr_run_two(::Val{:forward}, f, p, q, x, n)
    dx = zero(x)
    dx[1] = 1.0
    return only(autodiff(Forward, Const(f), Const(p), Const(q), Duplicated(x, dx), Const(n)))
end
ohr_same(::Val{:reverse}, got, expected) = got ≈ expected
ohr_same(::Val{:forward}, got, expected) = got ≈ expected[1]

@testset "A branch chooses between two $T ($mode)" for T in (OHRLink, OHRPair), mode in (:reverse, :forward)
    other = [3.0, 1.0, 2.0]
    for n in (0, 1), in_first in (true, false)
        two(x) = in_first ? (ohr_hold(T, x), ohr_hold(T, other)) : (ohr_hold(T, other), ohr_hold(T, x))
        x = ohr_x()
        W = in_first == (n > 0) ? copy(x) : other
        expected = ohr_gradient(ohr_before, W, x, false)
        @test ohr_same(Val(mode), ohr_run_two(Val(mode), ohr_choose_first, two(x)..., x, n), expected)
        # Both are read in the loop, and else only the one that has `x` loses something.
        for f in (in_first == (n > 0) ? (ohr_choose_late, ohr_choose_callee, ohr_choose_in_loop) : (ohr_choose_in_loop,))
            x = ohr_x()
            @test_throws OHRError ohr_run_two(Val(mode), f, two(x)..., x, n)
        end
    end
    # Two reads of the first array, one of the second, and what `x` holds later.
    x = ohr_x()
    expected = 2 .* x .+ other .+ 8 .* x
    @test ohr_same(Val(mode), ohr_run_two(Val(mode), ohr_swap, ohr_hold(T, x), ohr_hold(T, other), x, 0), expected)
    for f in (ohr_choose_late, ohr_choose_callee, ohr_choose_in_loop), n in (0, 1)
        x = ohr_x()
        got = ohr_run_two(Val(mode), f, ohr_hold(T, copy(x)), ohr_hold(T, other), x, n)
        @test ohr_same(Val(mode), got, zero(x))
    end
end

@testset "A list, or an object with two names ($mode)" for mode in (:reverse, :forward)
    other = ohr_hold(OHRLink, [3.0, 1.0, 2.0])
    function ring(x)
        p = ohr_hold(OHRLink, x)
        p.next = p
        return p
    end
    for n in (0, 1, 2)
        x = ohr_x()
        expected = ohr_gradient(ohr_before, copy(x), x, false)
        @test ohr_same(Val(mode), ohr_run_two(Val(mode), ohr_list_first, ring(x), other, x, n), expected)
        x = ohr_x()
        @test_throws OHRError ohr_run_two(Val(mode), ohr_list_late, ring(x), other, x, n)
    end
    x = ohr_x()
    @test_throws OHRError ohr_run_two(Val(mode), ohr_move_chosen, ohr_hold(OHRLink, x), other, x, 1)
    x = ohr_x()
    p = ohr_hold(OHRLink, x)
    @test_throws OHRError ohr_run_two(Val(mode), ohr_move, p, p, x, 1)
end

@testset "Views of one matrix" begin
    A0 = [0.5 1.0 1.5; 2.0 2.5 3.0; 3.5 4.0 4.5]
    # Views without an element in common.
    apart = [
        ((:, 1), (:, 2)), ((:, 1:1), (:, 3:3)), ((1, :), (3, :)), ((1:1, 1:2), (2:2, 2:3)), ((1:2, 1), (1:2, 3)),
        ((1:2,), (5:6,)), ((1:2:3, 1), (2:2:2, 1:1)),
    ]
    for (w, v) in apart
        size(view(A0, w...)) == size(view(A0, v...)) || continue
        A = copy(A0)
        dA = zero(A)
        autodiff(Reverse, Const(ohr_product), Active, Const(view(A, w...)), Duplicated(view(A, v...), view(dA, v...)))
        expected = zero(A)
        view(expected, v...) .= 2 .* view(A0, w...)
        @test dA ≈ expected
    end
    for (w, v) in [((:, 1), (:, 1)), ((1:2, 1), (2:3, 1)), ((1, :), (1, :)), ((1:2, 1:2), (2:3, 2:3)), ((2:3,), (3:4,))]
        A = copy(A0)
        dA = zero(A)
        @test_throws OHRError autodiff(
            Reverse, Const(ohr_product), Active, Const(view(A, w...)), Duplicated(view(A, v...), view(dA, v...)),
        )
    end
end

@testset "What views have in common" begin
    function said(v, w)
        a, b = Ref(v), Ref(w)
        return GC.@preserve a b Enzyme.Compiler.views_overlap(
            true, Base.unsafe_convert(Ptr{typeof(v)}, a), Base.unsafe_convert(Ptr{typeof(w)}, b),
        )
    end
    M = reshape(collect(1.0:12.0), 3, 4)
    picks = [
        (:, 1), (:, 2), (1, :), (3, :), (1:2, 1:2), (3:3, 1:3), (:, 2:3), ([1, 3], 2), (2, [1, 2]), (2:5,), (7:9,),
        (1:0, :), (1:2:3, 1), (2:1:2, 1), (3:-1:2, 2),
    ]
    at = LinearIndices(M)
    missed = 0
    needless = 0
    for v in picks, w in picks
        shares = !isempty(intersect(vec(collect(view(at, v...))), vec(collect(view(at, w...)))))
        answer = said(view(M, v...), view(M, w...))
        missed += shares && !answer
        # Numbers and ranges in the same dimensions are told apart exactly.
        exact = length(v) == length(w) && !any(i -> i isa Vector, (v..., w...))
        needless += exact && answer && !shares
    end
    @test missed == 0
    @test needless == 0
    @test !said(view(M, :, 1), view(copy(M), :, 1))
end

@testset "A field without an array ($mode)" for mode in OHR_MODES
    function unset(p, x)
        s = 0.0
        for i in eachindex(x)
            x[i] = 2 * x[i]
        end
        p.n > 0 && (s += sum(abs2, p.a))
        return s + x[1]
    end
    @test ohr_run(Val(mode), unset, OHRUnset(0), ohr_x(), identity) == [2.0, 0.0, 0.0]
end

@testset "A derivative of the derivative" begin
    function gradient_sum(W, x)
        dx = zero(x)
        autodiff_deferred(Reverse, Const(ohr_product), Active, Const(W), Duplicated(x, dx))
        return sum(abs2, dx)
    end
    A = [1.0 0.5; 2.0 1.5]
    v = [1.0, 0.0]
    @test only(autodiff(Forward, Const(gradient_sum), Const(view(A, :, 1)), Duplicated(A[:, 2], v))) == 0.0
    @test only(autodiff(Forward, Const(gradient_sum), Const((A[:, 1],)[1]), Duplicated(A[:, 2], v))) == 0.0
end
