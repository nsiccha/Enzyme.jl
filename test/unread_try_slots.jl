using Enzyme, Test

# A `try` in a loop, with a struct of arrays and numbers around. Julia keeps the struct in stack slots
# for the `catch`, and the loop hands it on from one round to the next.

struct TsWeighted
    v::Vector{Float64}
    a::Float64
end

struct TsPair
    v::Vector{Float64}
    a::Float64
    w::Vector{Float64}
    b::Float64
end

struct TsNested
    n::Int
    inner::TsWeighted
    w::Vector{Float64}
end

@noinline ts_check(j, k) = j > k ? throw(ArgumentError("j")) : j

# The original failure needs no throw. The loop carries a reference and a
# Float64 together across the catch, even though it only uses the reference.
function ts_inner_array(p, d)
    s = 0.0
    for j in 1:3
        s += d.inner.v[1] * p * j
        try
            ts_check(j, 9)
        catch
            s -= 1.0
        end
    end
    return s
end

function ts_array(p, d, k)
    s = 0.0
    for j in 1:3
        s += d.v[1] * p * j
        try
            ts_check(j, k)
        catch
            s -= 1.0
        end
    end
    return s
end

function ts_both(p, d, k)
    s = 0.0
    for j in 1:4
        s += d.v[1] * p * j + d.a * p
        try
            ts_check(j, k)
        catch
            s -= d.a * d.v[2]
        end
    end
    return s
end

# The struct is another one in each round.
function ts_changed(p, d, k)
    s = 0.0
    for j in 1:3
        d = TsWeighted(d.v, d.a * p)
        try
            ts_check(j, k)
        catch
            s += 1.0
        end
        s += d.a * d.v[j]
    end
    return s
end

function ts_pair(p, d, k)
    s = 0.0
    for j in 1:3
        s += d.v[1] * d.w[2] * p * j + d.b * p
        try
            ts_check(j, k)
        catch
            s *= d.a
        end
    end
    return s
end

function ts_nested(p, d, k)
    s = 0.0
    for j in 1:d.n
        s += d.inner.v[1] * d.w[j] * p + d.inner.a * p
        try
            ts_check(j, k)
        catch
            s -= 1.0
        end
    end
    return s
end

# No loop: the struct is used after the `try`.
function ts_after(p, d, k)
    s, e = 0.0, d
    try
        s = ts_check(1, k) * p
    catch
        s = 2p
    end
    return s + e.inner.a * p + e.inner.v[1] * e.w[2]
end

function ts_tuple(p, v, k)
    s, t = 0.0, (v, p)
    for j in 1:3
        try
            ts_check(j, k)
        catch
            s += t[2]
        end
        s += t[1][j] * t[2]
        t = (t[1], t[2] * p)
    end
    return s
end

# A `try` around the loop. Its `catch` reads none of the slots of the inner `try`.
function ts_around(p, d, k)
    s = 0.0
    try
        for j in 1:3
            try
                ts_check(j, k)
            catch
                s += d.v[j] * p
            end
        end
        ts_check(3, k + 1)
    catch
        s = d.v[1] * p
    end
    return s
end

function ts_around_both(p, d, k)
    s = 0.0
    try
        for j in 1:3
            try
                s += ts_check(j, k) * d.a * p
            catch
                s += d.v[j] * p
            end
        end
    catch
        s = 2p
    end
    return s
end

# After the exception, the outer loop leads back to the inner `try`, and so to its slots.
function ts_around_again(p, d, k)
    s = 0.0
    for i in 1:2
        try
            for j in 1:3
                try
                    ts_check(j, k)
                catch
                    s += d.v[j] * p
                end
            end
            ts_check(i, k)
        catch
            s += d.v[1] * p * i
        end
    end
    return s
end

ts_zero(d::TsWeighted) = TsWeighted(zero(d.v), 0.0)
ts_zero(d::TsPair) = TsPair(zero(d.v), 0.0, zero(d.w), 0.0)
ts_zero(d::TsNested) = TsNested(d.n, ts_zero(d.inner), zero(d.w))

const TS_P = 0.7
const TS_D = TsWeighted([1.5, -0.4, 2.5], 0.3)
const TS_PAIR = TsPair([1.5, 0.2], 1.1, [0.5, -2.0], 0.3)
const TS_NESTED = TsNested(3, TsWeighted([1.5], 0.3), [0.5, -2.0, 0.25])

@testset "only the inner array contributes to the derivative" begin
    d = TS_NESTED
    dd = ts_zero(d)
    @test autodiff(Reverse, ts_inner_array, Active, Active(TS_P), Const(d))[1][1] == 9.0
    @test autodiff(Reverse, ts_inner_array, Active, Active(TS_P), Duplicated(d, dd))[1][1] == 9.0
    @test dd.inner.v ≈ [6 * TS_P]
    @test iszero(dd.w)
end

# The value and the derivative in the first argument, and those in the struct where it is `MixedDuplicated`.
function ts_reverse(f, d, k)
    shadow = Ref(ts_zero(d))
    grads, y = autodiff(ReverseWithPrimal, f, Active, Active(TS_P), MixedDuplicated(d, shadow), Const(k))
    # The modes may add the same terms in another order.
    for (dp, value) in (
            autodiff(ForwardWithPrimal, f, Duplicated(TS_P, 1.0), Const(d), Const(k)),
            map(first, autodiff(ReverseWithPrimal, f, Active, Active(TS_P), Const(d), Const(k))),
        )
        @test dp ≈ grads[1]
        @test value ≈ y
    end
    @test y ≈ f(TS_P, d, k)
    return grads[1], shadow[]
end

# `k = 9` never throws.
@testset "try in a loop with a struct of an array and a number, k = $k" for k in (9, 2, 0)
    p, (v, a) = TS_P, (TS_D.v, TS_D.a)

    dp, dd = ts_reverse(ts_array, TS_D, k)
    @test dp ≈ 6 * v[1]
    @test dd.v ≈ [6 * p, 0, 0]
    @test dd.a == 0

    # Only the array has a shadow.
    dv = zero(v)
    @test autodiff(Reverse, ts_array, Active, Active(p), Duplicated(TS_D, TsWeighted(dv, 0.0)), Const(k))[1][1] ≈ 6 * v[1]
    @test dv ≈ [6 * p, 0, 0]

    caught = count(>(k), 1:4)
    dp, dd = ts_reverse(ts_both, TS_D, k)
    @test dp ≈ 10 * v[1] + 4 * a
    @test dd.v ≈ [10 * p, -caught * a, 0]
    @test dd.a ≈ 4 * p - caught * v[2]

    dp, dd = ts_reverse(ts_changed, TS_D, k)
    @test dp ≈ a * (v[1] + 2 * p * v[2] + 3 * p^2 * v[3])
    @test dd.v ≈ [a * p, a * p^2, a * p^3]
    @test dd.a ≈ p * v[1] + p^2 * v[2] + p^3 * v[3]
end

@testset "try in a loop with a struct of several arrays and numbers, k = $k" for k in (9, 2, 0)
    p, (; v, a, w, b) = TS_P, TS_PAIR
    # What is added in round `j` is multiplied by `a` for each throw from then on.
    scale = [a^count(>(k), j:3) for j in 1:3]
    lost = [count(>(k), j:3) * a^max(count(>(k), j:3) - 1, 0) for j in 1:3]
    dp, dd = ts_reverse(ts_pair, TS_PAIR, k)
    @test dp ≈ sum(scale[j] * (v[1] * w[2] * j + b) for j in 1:3)
    @test dd.v ≈ [sum(scale[j] * w[2] * p * j for j in 1:3), 0]
    @test dd.w ≈ [0, sum(scale[j] * v[1] * p * j for j in 1:3)]
    @test dd.a ≈ sum(lost[j] * (v[1] * w[2] * p * j + b * p) for j in 1:3) atol = 1.0e-12
    @test dd.b ≈ sum(scale) * p

    n, inner, w = TS_NESTED.n, TS_NESTED.inner, TS_NESTED.w
    dp, dd = ts_reverse(ts_nested, TS_NESTED, k)
    @test dp ≈ inner.v[1] * sum(w) + n * inner.a
    @test dd.inner.v ≈ [sum(w) * p]
    @test dd.inner.a ≈ n * p
    @test dd.w ≈ fill(inner.v[1] * p, 3)

    dp, dd = ts_reverse(ts_after, TS_NESTED, k)
    @test dp ≈ (k == 0 ? 2 : 1) + inner.a
    @test dd.inner.v ≈ [w[2]]
    @test dd.inner.a ≈ p
    @test dd.w ≈ [0, inner.v[1], 0]
end

@testset "try in a loop with a tuple of an array and a number, k = $k" for k in (9, 2, 0)
    p, v = TS_P, TS_D.v
    want = sum(j * p^(j - 1) * (v[j] + (j > k)) for j in 1:3)
    dv = zero(v)
    @test autodiff(Reverse, ts_tuple, Active, Active(p), Duplicated(v, dv), Const(k))[1][1] ≈ want
    @test dv ≈ [p, p^2, p^3]
    @test autodiff(Reverse, ts_tuple, Active, Active(p), Const(v), Const(k))[1][1] ≈ want
    @test autodiff(Forward, ts_tuple, Duplicated(p, 1.0), Const(v), Const(k))[1] ≈ want
end

@testset "try in a loop inside another try, k = $k" for k in (9, 2, 1, 0)
    p, (v, a) = TS_P, (TS_D.v, TS_D.a)
    caught = [j > k ? 1.0 : 0.0 for j in 1:3]

    dp, dd = ts_reverse(ts_around, TS_D, k)
    want = 3 > k + 1 ? [1.0, 0.0, 0.0] : caught
    @test dp ≈ sum(want .* v)
    @test dd.v ≈ want .* p
    @test dd.a == 0

    dp, dd = ts_reverse(ts_around_both, TS_D, k)
    rounds = sum((1:3) .* (1 .- caught))
    @test dp ≈ sum(caught .* v) + rounds * a
    @test dd.v ≈ caught .* p
    @test dd.a ≈ rounds * p

    dp, dd = ts_reverse(ts_around_again, TS_D, k)
    want = 2 .* caught .+ [sum(i for i in 1:2 if i > k; init = 0), 0, 0]
    @test dp ≈ sum(want .* v)
    @test dd.v ≈ want .* p
    @test dd.a == 0
end

# The `catch` uses only the number of a struct that Julia copied to a stack slot as a whole. Reverse loaded the
# struct as a whole there, nothing used its shadow, and Julia aborted, also when nothing threw.
@noinline ts_square(p, k) = k < 1 ? throw(ArgumentError("k")) : p * p

@noinline function ts_number_left(p, d, k)
    s = p
    try
        s += d.v[1] * p
        ts_check(1, k)
    catch
        try
            ts_check(1, k)
            s += d.a
        catch
            s += d.a * p
        end
    end
    return s
end

@noinline function ts_replaced(p, d, k)
    s, c = p, d
    try
        c = TsWeighted(d.v, d.a * p)
        s += ts_square(p, k)
    catch
        try
            s += c.v[1]
            ts_check(1, k)
        catch
            s += c.a
        end
    end
    return s + c.a
end

ts_number_left_called(p, d, k) = ts_number_left(p, d, k) + d.v[1]
ts_replaced_called(p, d, k) = ts_replaced(p, d, k) + d.v[1]

@testset "a catch uses only the number of a struct, k = $k" for k in (1, 0)
    p, (v, a), thrown = TS_P, (TS_D.v, TS_D.a), k == 0
    dp, dd = ts_reverse(ts_number_left_called, TS_D, k)
    @test dp ≈ 1 + v[1] + thrown * a
    @test dd.v ≈ [p + 1, 0, 0]
    @test dd.a ≈ thrown * p

    dp, dd = ts_reverse(ts_replaced_called, TS_D, k)
    @test dp ≈ (thrown ? 1 + 2a : 1 + 2p + a)
    @test dd.v ≈ [1 + thrown, 0, 0]
    @test dd.a ≈ (1 + thrown) * p
end
