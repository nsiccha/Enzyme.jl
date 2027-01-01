using Enzyme, Test

# A vector and its shadow can start at different places in their memory: after `popfirst!`, the vector starts at the second
# element of its memory, and a new shadow at the first one of its own. If a loop read a number and an array from each element,
# Reverse took the start from the vector for the shadow, too, and put the derivatives of the numbers into the wrong elements, or
# in front of or behind the shadow. There was no error.
struct VSPoint
    w::Float64
    v::Vector{Float64}
end
struct VSMixed
    n::Int32
    a::Float32
    w::Float64
    v::Any
end
vs_element(::Type{VSPoint}, w, x) = VSPoint(w, [x])
vs_element(::Type{VSMixed}, w, x) = VSMixed(1, 0.0f0, w, [x])
vs_first(x::VSPoint) = x.v[1]
vs_first(x::VSMixed) = (x.v::Vector{Float64})[1]

vs_total(v) = (
    s = 0.0; for x in v
        s += x.w * vs_first(x)
    end; s
)
@noinline vs_weighted(v) = (
    s = 0.0; for (i, x) in enumerate(v)
        s += i * (x.w + vs_first(x))
    end; s
)
vs_nested(v) = 2 * vs_weighted(v)
function vs_until(v, limit)
    s = 0.0
    for x in v
        s > limit && break
        s += x.w * vs_first(x)
    end
    return s
end
# Two vectors, one of which the loop reads in each round.
function vs_alternate(v, u)
    s = 0.0
    for i in eachindex(v, u)
        x = isodd(i) ? v[i] : u[i]
        s += x.w * vs_first(x)
    end
    return s
end

# The same with three vectors
function vs_three(v, u, t)
    s = 0.0
    for i in eachindex(v, u, t)
        x = i % 3 == 1 ? v[i] : i % 3 == 2 ? u[i] : t[i]
        s += x.w * vs_first(x)
    end
    return s
end

# A vector of `n` elements that starts at position `front + 1` of its memory
function vs_vector(::Type{T}, n, front, w, x) where {T}
    v = T[vs_element(T, w(max(i - front, 1)), x(max(i - front, 1))) for i in 1:(n + front)]
    for _ in 1:front
        popfirst!(v)
    end
    return v
end
vs_input(::Type{T}, front) where {T} = vs_vector(T, 5, front, i -> 1.0 * i, i -> 10.0 * i)
vs_zeros(::Type{T}, front) where {T} = vs_vector(T, 5, front, i -> 0.0, i -> 0.0)
vs_slopes(d) = ([x.w for x in d], [vs_first(x) for x in d])

@testset "$T, the vector starts at $(a + 1) and its shadow at $(b + 1)" for T in (VSPoint, VSMixed), (a, b) in ((0, 0), (3, 3), (3, 0), (0, 3), (2, 5))
    tens, ones5 = 10.0 .* (1:5), 1.0 .* (1:5)
    for (f, args, want) in (
            (vs_total, (), (tens, ones5)), (vs_weighted, (), (ones5, ones5)), (vs_nested, (), (2 .* ones5, 2 .* ones5)),
            (vs_until, (Const(100.0),), ([10, 20, 30, 0, 0], [1, 2, 3, 0, 0])),
        )
        for mode in (Reverse, set_runtime_activity(Reverse))
            v, d = vs_input(T, a), vs_zeros(T, b)
            autodiff(mode, f, Active, Duplicated(v, d), args...)
            @test vs_slopes(d) == want
        end

        v, d1, d2 = vs_input(T, a), vs_zeros(T, b), vs_zeros(T, 1)
        autodiff(Reverse, f, Active, BatchDuplicated(v, (d1, d2)), args...)
        @test vs_slopes(d1) == want
        @test vs_slopes(d2) == want

        v, d = vs_input(T, a), vs_zeros(T, b)
        forward, back = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{Vector{T}}, map(typeof, args)...)
        tape, = forward(Const(f), Duplicated(v, d), args...)
        back(Const(f), Duplicated(v, d), args..., 1.0, tape)
        @test vs_slopes(d) == want
    end

    v, d, u, e = vs_input(T, a), vs_zeros(T, b), vs_input(T, 1), vs_zeros(T, 0)
    autodiff(Reverse, vs_alternate, Active, Duplicated(v, d), Duplicated(u, e))
    @test vs_slopes(d) == ([10, 0, 30, 0, 50], [1, 0, 3, 0, 5])
    @test vs_slopes(e) == ([0, 20, 0, 40, 0], [0, 2, 0, 4, 0])
end

@testset "A shadow from make_zero after popfirst!" begin
    v = vs_input(VSPoint, 0)
    popfirst!(v)
    d = make_zero(v)
    autodiff(Reverse, vs_total, Active, Duplicated(v, d))
    @test vs_slopes(d) == ([20, 30, 40, 50], [2, 3, 4, 5])
end

@testset "$T, some of the vectors are constant, $mode" for T in (VSPoint, VSMixed), mode in (Reverse, set_runtime_activity(Reverse))
    odd, even = ([10, 0, 30, 0, 50], [1, 0, 3, 0, 5]), ([0, 20, 0, 40, 0], [0, 2, 0, 4, 0])
    for (a, b) in ((0, 0), (3, 0), (0, 3))
        v, u, t = vs_input(T, a), vs_input(T, 0), vs_input(T, 1)
        d = vs_zeros(T, b)
        autodiff(mode, vs_alternate, Active, Duplicated(v, d), Const(u))
        @test vs_slopes(d) == odd
        d = vs_zeros(T, b)
        autodiff(mode, vs_alternate, Active, Const(u), Duplicated(v, d))
        @test vs_slopes(d) == even

        d1, d2 = vs_zeros(T, b), vs_zeros(T, 1)
        autodiff(mode, vs_alternate, Active, BatchDuplicated(v, (d1, d2)), Const(u))
        @test vs_slopes(d1) == vs_slopes(d2) == odd

        d = vs_zeros(T, b)
        split = mode == Reverse ? ReverseSplitNoPrimal : set_runtime_activity(ReverseSplitNoPrimal)
        forward, back = autodiff_thunk(split, Const{typeof(vs_alternate)}, Active, Duplicated{Vector{T}}, Const{Vector{T}})
        tape, = forward(Const(vs_alternate), Duplicated(v, d), Const(u))
        back(Const(vs_alternate), Duplicated(v, d), Const(u), 1.0, tape)
        @test vs_slopes(d) == odd

        d = vs_zeros(T, b)
        autodiff(mode, vs_three, Active, Duplicated(v, d), Const(u), Const(t))
        @test vs_slopes(d) == ([10, 0, 0, 40, 0], [1, 0, 0, 4, 0])
        d, e = vs_zeros(T, b), vs_zeros(T, 2)
        autodiff(mode, vs_three, Active, Duplicated(v, d), Const(u), Duplicated(t, e))
        @test vs_slopes(d) == ([10, 0, 0, 40, 0], [1, 0, 0, 4, 0])
        @test vs_slopes(e) == ([0, 0, 30, 0, 0], [0, 0, 3, 0, 0])
        # The constant vectors stay as they were.
        @test vs_slopes(u) == vs_slopes(t) == (1.0:5.0, 10.0:10.0:50.0)
    end
end

@testset "$T, Forward" for T in (VSPoint, VSMixed)
    for (a, b) in ((0, 0), (3, 0), (0, 3), (2, 5))
        v, d = vs_input(T, a), vs_vector(T, 5, b, i -> 1.0 * i, i -> 0.0)
        for mode in (Forward, set_runtime_activity(Forward))
            @test only(autodiff(mode, vs_total, Duplicated(v, d))) == 550
            @test only(autodiff(mode, vs_until, Duplicated(v, d), Const(100.0))) == 140
            @test only(autodiff(mode, vs_alternate, Duplicated(v, d), Const(vs_input(T, 0)))) == 350
            @test only(autodiff(mode, vs_alternate, Const(vs_input(T, 0)), Duplicated(v, d))) == 200
        end
        e = vs_vector(T, 5, 1, i -> 0.0, i -> 1.0)
        for mode in (Forward, set_runtime_activity(Forward))
            @test values(only(autodiff(mode, vs_total, BatchDuplicated(v, (d, e))))) == (550, 15)
            @test values(only(autodiff(mode, vs_until, BatchDuplicated(v, (d, e)), Const(100.0)))) == (140, 6)
            @test values(only(autodiff(mode, vs_alternate, BatchDuplicated(v, (d, e)), Const(vs_input(T, 0))))) == (350, 9)
            @test values(only(autodiff(mode, vs_alternate, Const(vs_input(T, 0)), BatchDuplicated(v, (d, e))))) == (200, 6)
        end
    end
end

# A function that takes the first element away without a rule, after the loop has read it. The reverse pass may not start from the
# new first element.
@static if VERSION >= v"1.11-"
    @noinline function vs_move!(v)
        # Behind the last element there may be no memory.
        length(v) > 1 && setfield!(v, :ref, @inbounds memoryref(v.ref, 2))
        setfield!(v, :size, (length(v) - 1,))
        return nothing
    end
    function vs_then_move(v)
        s = vs_total(v)
        vs_move!(v)
        return s
    end
    @noinline vs_read(v) = vs_total(v)
    function vs_call_then_move(v)
        s = vs_read(v)
        vs_move!(v)
        return s
    end
    function vs_drain(v)
        s = 0.0
        while !isempty(v)
            s += vs_total(v)
            vs_move!(v)
        end
        return s
    end

    @testset "$T, $f, the vector starts at $(a + 1) and its shadow at $(b + 1)" for T in (VSPoint, VSMixed), (a, b) in ((0, 0), (3, 3), (3, 0), (0, 3)),
            (f, want) in (
                (vs_then_move, 10.0 .* (1:5)), (vs_call_then_move, 10.0 .* (1:5)), (vs_drain, 10.0 .* (1:5) .^ 2),
            )

        v, d = vs_input(T, a), vs_zeros(T, b)
        first_slope = d.ref
        autodiff(Reverse, f, Active, Duplicated(v, d))
        @test length(v) == length(d) == (f === vs_drain ? 0 : 4)
        @test [memoryref(first_slope, i)[].w for i in 1:5] == want

        v, d = vs_input(T, a), vs_zeros(T, b)
        first_slope = d.ref
        forward, back = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{Vector{T}})
        tape, = forward(Const(f), Duplicated(v, d))
        back(Const(f), Duplicated(v, d), 1.0, tape)
        @test [memoryref(first_slope, i)[].w for i in 1:5] == want
    end
end

# One branch makes a constant array and the other an active one, and the result meets the active vector again. Forward aborted.
vs_branch_then_add(x, e) = sum(abs2, (e ? zeros(length(x)) : x .* 2.0) .+ x)
vs_literal_or_input(x, e) = sum(abs2, e ? [1.0, 2.0, 3.0] : x)
vs_fill_or_scaled(x, e) = sum(abs2, e ? fill(3.0, length(x)) : 2 .* x)
@testset "$f, $e" for (f, e, want) in (
        (vs_branch_then_add, true, [2, 4, 6]), (vs_branch_then_add, false, [18, 36, 54]),
        (vs_literal_or_input, true, [0, 0, 0]), (vs_literal_or_input, false, [2, 4, 6]),
        (vs_fill_or_scaled, true, [0, 0, 0]), (vs_fill_or_scaled, false, [8, 16, 24]),
    )
    x = [1.0, 2.0, 3.0]
    @test only(autodiff(Forward, f, Duplicated(x, ones(3)), Const(e))) == sum(want)
    @test values(only(autodiff(Forward, f, BatchDuplicated(x, (ones(3), x)), Const(e)))) == (sum(want), sum(want .* x))
    d = zeros(3)
    autodiff(Reverse, f, Active, Duplicated(x, d), Const(e))
    @test d == want
    d1, d2 = zeros(3), zeros(3)
    autodiff(Reverse, f, Active, BatchDuplicated(x, (d1, d2)), Const(e))
    @test d1 == d2 == want
end

# The function reads a vector and then takes elements away, puts some in, or makes it longer. The derivatives of the elements that
# were read belong to the places these had then.
vs_copy_drain(u) = (
    v = collect(u); s = 0.0; while !isempty(v)
        s += vs_total(v)
        popfirst!(v)
    end; s
)
vs_copy_three(u) = (
    v = VSPoint[x for x in u]; s = 0.0; for _ in 1:3
        s += vs_total(v)
        popfirst!(v)
    end; s
)
vs_copy_delete(u) = (
    v = collect(u); s = 0.0; while length(v) > 1
        s += vs_total(v)
        deleteat!(v, 1)
    end; s
)
function vs_untyped_queues(u)
    queues = Any[collect(u)]
    s = 0.0
    for q in queues, _ in 1:3
        s += vs_total(q)::Float64
        popfirst!(q)
    end
    return s
end
@testset "$f" for (f, want) in (
        (vs_copy_drain, 10.0 .* (1:5) .^ 2), (vs_copy_three, [10, 40, 90, 120, 150]), (vs_copy_delete, [10, 40, 90, 160, 200]),
        (vs_untyped_queues, [10, 40, 90, 120, 150]),
    )
    v, d = vs_input(VSPoint, 0), vs_zeros(VSPoint, 0)
    autodiff(Reverse, f, Active, Duplicated(v, d))
    @test vs_slopes(d) == (want, want ./ 10)
end

# The derivative of such a gradient. The reverse pass keeps the distance of each round and the numbers of each round.
vs_cubes_drain(x) = (
    v = VSPoint[VSPoint(a^2, [a]) for a in x]; s = 0.0; while !isempty(v)
        s += vs_total(v)
        popfirst!(v)
    end; s
)
vs_cubes_built(x) = (
    v = VSPoint[]; s = 0.0; for a in x
        push!(v, VSPoint(a^2, [a]))
        s += vs_total(v)
    end; s
)
vs_gradient!(d, x, f, mode = Reverse) = (autodiff(mode, f, Active, Duplicated(x, d)); nothing)
vs_until_all(v) = vs_until(v, 1000.0)
@testset "Forward over Reverse of $f" for (f, times) in ((vs_cubes_drain, 1:4), (vs_cubes_built, 4:-1:1))
    x, t = [1.0, 2.0, 0.5, 1.5], [1.0, -2.0, 0.5, 3.0]
    d, dd = zeros(4), zeros(4)
    autodiff(Forward, vs_gradient!, Const, Duplicated(d, dd), Duplicated(x, t), Const(f))
    @test d ≈ 3 .* times .* x .^ 2
    @test dd ≈ 6 .* times .* x .* t
end

# The vector, its tangent, the gradient and the tangent of the gradient can all start at different places. The outer derivative
# used the vector's distance for the tangent, too, without an error. It could also stop with an `IllegalTypeAnalysisException`,
# even at equal starts.
@testset "Forward over Reverse of $f for $T, starts $starts, $(outer == Forward ? "static" : "runtime activity")" for
    T in (VSPoint, VSMixed), f in (vs_total, vs_nested, vs_until_all),
        starts in ((0, 0, 0, 0), (3, 0, 0, 0), (0, 3, 0, 0), (0, 0, 3, 0), (0, 0, 0, 3), (2, 1, 3, 5)),
        (outer, inner) in ((Forward, Reverse), (set_runtime_activity(Forward), set_runtime_activity(Reverse)))

    v = vs_vector(T, 5, starts[1], i -> 1.0 * i, i -> 10.0 * i)
    t = vs_vector(T, 5, starts[2], i -> 0.5 * i, i -> 3.0 - i)
    d, dd = vs_zeros(T, starts[3]), vs_zeros(T, starts[4])
    autodiff(outer, vs_gradient!, Const, Duplicated(d, dd), Duplicated(v, t), Const(f), Const(inner))
    # `vs_nested` is linear, and the others are the sum of the products of the two numbers.
    @test vs_slopes(d) == (f === vs_nested ? (2.0 .* (1:5), 2.0 .* (1:5)) : (10.0 .* (1:5), 1.0 .* (1:5)))
    @test vs_slopes(dd) == (f === vs_nested ? (zeros(5), zeros(5)) : (3.0 .- (1:5), 0.5 .* (1:5)))
end

# The same with Forward as the inner mode. The vector, the two directions and the gradient have a start each.
vs_direction(mode, f, v, t) = only(autodiff(mode, f, Duplicated(v, t)))
@testset "Forward and Reverse over Forward of $f for $T, starts $starts, $(inner == Forward ? "static" : "runtime activity")" for
    T in (VSPoint, VSMixed), f in (vs_total, vs_until_all),
        starts in ((0, 0, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 5)),
        (inner, reverse) in ((Forward, Reverse), (set_runtime_activity(Forward), set_runtime_activity(Reverse)))

    v = vs_vector(T, 5, starts[1], i -> 1.0 * i, i -> 10.0 * i)
    t = vs_vector(T, 5, starts[2], i -> 0.5 * i, i -> 3.0 - i)
    u = vs_vector(T, 5, starts[3], i -> 1.0, i -> 2.0 * i)
    @test only(autodiff(inner, vs_direction, Const(inner), Const(f), Duplicated(v, u), Const(t))) ≈
        sum(0.5 * i * 2.0 * i + (3.0 - i) for i in 1:5)
    d = vs_zeros(T, starts[3])
    autodiff(reverse, vs_direction, Active, Const(inner), Const(f), Duplicated(v, d), Const(t))
    @test vs_slopes(d) == (3.0 .- (1:5), 0.5 .* (1:5))
end

# The same if the loop reads the vector's own numbers through an index, and the vector is a field of a struct.
struct VSOverlay <: AbstractVector{Float64}
    base::Vector{Float64}
    active::Vector{Float64}
    slots::Vector{Int32}
end
Base.size(u::VSOverlay) = size(u.base)
Base.@propagate_inbounds Base.getindex(u::VSOverlay, i::Int) = (k = u.slots[i]; k == 0 ? u.base[i] : u.active[k])
@noinline vs_overlay_sum(u, rows) = sum(exp(u[j] * u[3]) for j in rows)
vs_overlay(x, base, slots, rows) = vs_overlay_sum(VSOverlay(base, x, slots), rows)
vs_overlay_gradient!(d, x, base, slots, rows, mode) =
    (autodiff(mode, vs_overlay, Active, Duplicated(x, d), Const(base), Const(slots), Const(rows)); nothing)
# `x` behind `front` removed elements
vs_behind(x, front) = (v = vcat(fill(NaN, front), x); foreach(_ -> popfirst!(v), 1:front); v)
@testset "Forward over Reverse of an overlay, starts $starts, $(outer == Forward ? "static" : "runtime activity")" for
    starts in ((0, 0), (2, 0), (0, 2), (2, 1)),
        (outer, inner) in ((Forward, Reverse), (set_runtime_activity(Forward), set_runtime_activity(Reverse)))

    base, slots, rows = collect(range(-0.5, 0.5; length = 12)), Int32[1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 2, 5, 9]
    x, t = [0.3, -0.2, 0.4], [1.0, -0.5, 2.0]
    d, dd = zeros(3), zeros(3)
    autodiff(
        outer, vs_overlay_gradient!, Const, Duplicated(d, dd), Duplicated(vs_behind(x, starts[1]), vs_behind(t, starts[2])),
        Const(base), Const(slots), Const(rows), Const(inner),
    )
    # s = exp(x1 * x3) + exp(x2 * x3) + exp(b5 * x3) + exp(b9 * x3)
    e, c = [exp(a * x[3]) for a in (x[1], x[2], base[5], base[9])], [x[1], x[2], base[5], base[9]]
    @test d ≈ [x[3] * e[1], x[3] * e[2], sum(c .* e)]
    dc = [t[1], t[2], 0.0, 0.0]
    de = e .* (dc .* x[3] .+ c .* t[3])
    @test dd ≈ [t[3] * e[1] + x[3] * de[1], t[3] * e[2] + x[3] * de[2], sum(dc .* e .+ c .* de)]
end

# After the loop, a vector gets longer and has a new `Memory`, or an element moves in front of others. The reverse pass has to
# find the shadow's elements where they are then. On Julia 1.10, the shadow has the length of the input again.
const VS_LONGER = VERSION < v"1.11-" ? 5 : 200
struct VSNumbers
    w::Float64
    name::String
    k::Float64
end
vs_square(v) = (
    s = 0.0; for x in v
        s += x.w * x.k
    end; s
)
@noinline vs_longer!(v) = (resize!(v, 200); nothing)
@noinline vs_shorter!(v) = (popfirst!(v); nothing)
vs_then_longer(v) = (s = vs_total(v); vs_longer!(v); s)
vs_numbers_then_longer(v) = (s = vs_square(v); vs_longer!(v); s)
vs_one_longer(v, u) = (s = vs_total(v) + vs_total(u); vs_longer!(v); vs_shorter!(u); s)
# The first `n` numbers of a shadow, of which elements after them can be undefined
vs_numbers_of(d, n) = GC.@preserve d [unsafe_load(Ptr{Float64}(pointer(d, i))) for i in 1:n]
@testset "A vector gets longer after the loop, it starts at $(a + 1) and its shadow at $(b + 1)" for (a, b) in ((0, 0), (3, 3), (3, 0), (0, 3))
    v, d = vs_input(VSPoint, a), vs_zeros(VSPoint, b)
    autodiff(Reverse, vs_then_longer, Active, Duplicated(v, d))
    @test length(d) == VS_LONGER && vs_numbers_of(d, 5) == 10:10:50

    v = [VSNumbers(max(i - a, 1), "a", 10.0 * max(i - a, 1)) for i in 1:(5 + a)]
    d = [VSNumbers(0.0, "a", 0.0) for _ in 1:(5 + b)]
    foreach(_ -> popfirst!(v), 1:a)
    foreach(_ -> popfirst!(d), 1:b)
    autodiff(Reverse, vs_numbers_then_longer, Active, Duplicated(v, d))
    @test length(d) == VS_LONGER && vs_numbers_of(d, 5) == 10:10:50

    v, d = vs_input(VSPoint, a), vs_zeros(VSPoint, b)
    u, e = vs_input(VSPoint, b), vs_zeros(VSPoint, a)
    autodiff(Reverse, vs_one_longer, Active, Duplicated(v, d), Duplicated(u, e))
    @test vs_numbers_of(d, 5) == 10:10:50
    @test length(e) == 5 && vs_numbers_of(e, 5) == 10:10:50
end

# `insert!` moves the elements before it to the front if there is room.
vs_then_insert(v) = (s = vs_total(v); insert!(v, 2, VSPoint(7.0, [7.0])); s)
@testset "insert! near the front after the loop" begin
    v, d = vs_input(VSPoint, 3), vs_zeros(VSPoint, 3)
    autodiff(Reverse, vs_then_insert, Active, Duplicated(v, d))
    @test length(v) == 6 && length(d) == (VERSION < v"1.11-" ? 5 : 6)
    @test vs_numbers_of(d, 5) == 10:10:50 && all(iszero, vs_numbers_of(d, length(d))[6:end])
end

# Enzyme does not differentiate a function that always throws an error, but compiles the derivative that it calls.
vs_squares(x) = vs_total([VSPoint(a, [a]) for a in x])
vs_throws(x) = (d = zero(x); autodiff(Reverse, vs_squares, Active, Duplicated(x, d)); throw(ArgumentError(string(d))))
vs_throws_deferred(x) = (d = zero(x); autodiff_deferred(Reverse, Const(vs_squares), Active, Duplicated(x, d)); throw(ArgumentError(string(d))))
@testset "$f in $(nameof(typeof(mode)))" for f in (vs_throws, vs_throws_deferred), mode in (Reverse, Forward)
    @test_throws ArgumentError("[2.0, 4.0]") autodiff(mode, Const(f), Const, Duplicated([1.0, 2.0], [0.0, 0.0]))
end

# Julia does not inline calls in a branch that throws, so the derivative there passes the vector's fields to functions.
@noinline vs_report(a) = throw(ArgumentError(string(a)))
function vs_drained(x, drop!)
    v = [VSPoint(x[1], [x[2]]), VSPoint(x[2], [x[1]]), VSPoint(x[1], [x[1]])]
    drop!(v)
    return v[1].w * v[1].v[1]
end
function vs_derivative(x, drop!)
    d = zero(x)
    autodiff_deferred(Reverse, Const(vs_drained), Active, Duplicated(x, d), Const(drop!))
    return d[1]
end
vs_checked(x, drop!) = (x[1] < 0 && vs_report(vs_derivative(x, drop!)); vs_drained(x, drop!))
@testset "a derivative in a branch that throws, $drop!" for (drop!, want) in ((popfirst!, [2.0, 1.0]), (pop!, [2.0, 1.0]))
    d = [0.0, 0.0]
    autodiff(Reverse, vs_checked, Active, Duplicated([1.0, 2.0], d), Const(drop!))
    @test d == want
end
