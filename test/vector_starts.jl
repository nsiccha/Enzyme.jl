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
        @test only(autodiff(Forward, vs_total, BatchDuplicated(v, (d, e)))) == (var"1" = 550.0, var"2" = 15.0)
    end
end

# A function that takes the first element away without a rule, after the loop has read it. The reverse pass may not start from the
# new first element.
@static if VERSION >= v"1.11-"
    @noinline function vs_move!(v)
        setfield!(v, :ref, @inbounds memoryref(v.ref, 2))
        setfield!(v, :size, (length(v) - 1,))
        return nothing
    end
    function vs_then_move(v)
        s = vs_total(v)
        vs_move!(v)
        return s
    end
    function vs_index_then_move(v)
        s = 0.0
        for i in eachindex(v)
            s += v[i].w * vs_first(v[i])
        end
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
    # The same for a vector of numbers
    function vs_numbers(v)
        s = 0.0
        for x in v
            s += x^2
        end
        vs_move!(v)
        return s
    end

    @testset "$T, $f, the vector starts at $(a + 1) and its shadow at $(b + 1)" for T in (VSPoint, VSMixed), (a, b) in ((0, 0), (3, 3), (3, 0), (0, 3)),
            (f, want) in (
                (vs_then_move, 10.0 .* (1:5)), (vs_index_then_move, 10.0 .* (1:5)), (vs_call_then_move, 10.0 .* (1:5)),
                (vs_drain, 10.0 .* (1:5) .^ 2),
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

    @testset "Numbers, the vector starts at $(a + 1) and its shadow at $(b + 1)" for (a, b) in ((0, 0), (3, 3), (3, 0), (0, 3))
        v, d = collect(1.0:(5 + a)), zeros(5 + b)
        a == 0 || deleteat!(v, 1:a)
        b == 0 || deleteat!(d, 1:b)
        v .= 1:5
        first_slope = d.ref
        autodiff(Reverse, vs_numbers, Active, Duplicated(v, d))
        @test [memoryref(first_slope, i)[] for i in 1:5] == 2:2:10
    end
end
