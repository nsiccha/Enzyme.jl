using Enzyme, Test

# Julia keeps what a `try` may still need after an exception in stack slots, so an array used after the `try` is a
# merge of the array and a reload. Enzyme gave the array's elements no type then: Reverse raised `EnzymeNoTypeError`
# for a number that is copied from one such array into another (`array_types_after_try`).
struct AfterTryPair
    a::Float64
    n::Int
end

function after_try_get(x, u, v, k)
    s = x
    try
        s += u[1]
    catch
    end
    u[k] = get(v, 3 - k, x)
    return s
end
function after_try_matrix(x, u, v, k)
    s = x
    try
        s += u[1, 1]
    catch
    end
    u[k, 2] = v[3 - k, 1]
    return s
end
# The exception happens, and the arrays come from the slots.
function after_try_caught(x, u, v, k)
    s = x
    try
        s += u[9]
    catch
        s += 2x
    end
    u[k] = get(v, 3 - k, x)
    return s + u[k]
end
# The `try` decides which array the number goes to.
function after_try_chosen(x, u, v, k)
    s = x
    o = u
    try
        s += u[1]
        o = v
        k == 2 && error("k")
        s += x
    catch
        s *= 2
    end
    o[k] = get(v, 3 - k, x)
    return s
end
function after_try_nested(x, u, v, k)
    s = x
    try
        s += u[1][1]
    catch
    end
    u[k] = v[3 - k]
    u[k][1] += x
    return s + v[3 - k][1]
end
function after_try_pair(x, u, v, k)
    s = x
    try
        s += u[1].a
    catch
    end
    u[k] = v[3 - k]
    return s + u[k].a * x
end

after_try_numbers(z::Vector{Float64}) = z
after_try_numbers(z::Matrix{Float64}) = vec(z)
after_try_numbers(z::Vector{AfterTryPair}) = [p.a for p in z]

two_vectors() = ([0.6, 0.12], [0.3, 0.6])
two_matrices() = ([0.6 0.2; 0.1 0.4], [0.3 0.6; 0.5 0.7])
two_nested() = ([[0.6], [0.12]], [[0.3], [0.6]])
two_pairs() = ([AfterTryPair(0.6, 1), AfterTryPair(0.2, 2)], [AfterTryPair(0.3, 3), AfterTryPair(0.5, 4)])

const AFTER_TRY = (
    # function, arguments, k, dx, du, dv
    (after_try_get, two_vectors, 1, 1.0, [1.0, 0.0], [0.0, 0.0]),
    (after_try_get, two_vectors, 2, 1.0, [1.0, 0.0], [0.0, 0.0]),
    (after_try_matrix, two_matrices, 1, 1.0, [1.0, 0.0, 0.0, 0.0], zeros(4)),
    (after_try_matrix, two_matrices, 2, 1.0, [1.0, 0.0, 0.0, 0.0], zeros(4)),
    (after_try_caught, two_vectors, 1, 3.0, [0.0, 0.0], [0.0, 1.0]),
    (after_try_caught, two_vectors, 2, 3.0, [0.0, 0.0], [1.0, 0.0]),
    (after_try_chosen, two_vectors, 1, 2.0, [1.0, 0.0], [0.0, 0.0]),
    (after_try_chosen, two_vectors, 2, 2.0, [2.0, 0.0], [0.0, 0.0]),
    (after_try_pair, two_pairs, 1, 1.5, [1.0, 0.0], [0.0, 0.7]),
    (after_try_pair, two_pairs, 2, 1.3, [1.0, 0.0], [0.7, 0.0]),
)

@testset "$f, k = $k, runtime activity: $runtime" for (f, make, k, dx, du, dv) in AFTER_TRY, runtime in (false, true)
    reverse = runtime ? set_runtime_activity(ReverseWithPrimal) : ReverseWithPrimal
    u, v = make()
    gu, gv = Enzyme.make_zero(u), Enzyme.make_zero(v)
    (slope, _, _, _), value = autodiff(reverse, f, Active, Active(0.7), Duplicated(u, gu), Duplicated(v, gv), Const(k))
    @test value ≈ f(0.7, make()..., k)
    @test slope ≈ dx
    @test after_try_numbers(gu) ≈ du
    @test after_try_numbers(gv) ≈ dv
    forward = runtime ? set_runtime_activity(Forward) : Forward
    u, v = make()
    @test autodiff(forward, f, Duplicated(0.7, 1.0), Duplicated(u, Enzyme.make_zero(u)), Duplicated(v, Enzyme.make_zero(v)), Const(k))[1] ≈ dx
end

@testset "arrays of arrays, k = $k, runtime activity: $runtime" for k in (1, 2), runtime in (false, true)
    reverse = runtime ? set_runtime_activity(Reverse) : Reverse
    u, v = two_nested()
    gu, gv = Enzyme.make_zero(u), Enzyme.make_zero(v)
    # `u[k]` names an array of `v` afterwards, in the shadow too, so hold the shadows of the arrays from before.
    before = [gu; gv]
    slope = autodiff(reverse, after_try_nested, Active, Active(0.7), Duplicated(u, gu), Duplicated(v, gv), Const(k))[1][1]
    @test slope ≈ 2.0
    @test before == [[1.0], [0.0], [k == 2 ? 1.0 : 0.0], [k == 1 ? 1.0 : 0.0]]
end
