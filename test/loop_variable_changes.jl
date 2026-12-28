using Enzyme, Test

# A loop reads a variable in memory, and later in the same round something changes it. libEnzyme replaced
# the read by the value from before the loop, so from the second round on the value and the derivative
# were those of another program, without an error.
@noinline lvc_scale!(r, x) = (r[] *= x; nothing)
@noinline lvc_move!(r, x) = (r[] = r[] * x + 0.1; nothing)
@noinline lvc_next!(c) = (c[] += 1; nothing)
@noinline lvc_check(i, k) = (i >= 3 && k > 1) ? error("check") : nothing
mutable struct LvcPair
    a::Float64
    b::Float64
end
@noinline function lvc_step!(p, x)
    a = p.a
    p.a = p.b * x
    p.b = a + x
    return nothing
end

function lvc_ref(x, n)
    r = Ref(x)
    s = 0.0
    for i in 1:n
        s += r[]
        lvc_scale!(r, x)
    end
    return s
end
function lvc_moved(x, n)
    r = Ref(x)
    s = 0.0
    for i in 1:n
        s += r[] * x
        lvc_move!(r, x)
    end
    return s
end
function lvc_until(x, n)
    r = Ref(x)
    s = 0.0
    i = 0
    while true
        s += r[]
        lvc_scale!(r, x)
        i += 1
        i >= n && break
    end
    return s * r[]
end
function lvc_struct(x, n)
    p = LvcPair(x, 2x)
    s = 0.0
    for i in 1:n
        s += p.a * p.b
        lvc_step!(p, x)
    end
    return s
end
# The number that changes is no part of the derivative, but it says which one is right.
function lvc_counter(x, n)
    c = Ref(1)
    s = 0.0
    for i in 1:n
        s += x^c[]
        lvc_next!(c)
    end
    return s
end
function lvc_nested(x, n)
    r = Ref(x)
    s = 0.0
    for i in 1:n
        for j in 1:i
            s += r[]
            lvc_scale!(r, x)
        end
        s += r[]
    end
    return s
end
# Julia keeps a tuple that a `try` changes in memory.
@noinline function lvc_tuple_in_try(t, x, n, k)
    try
        for i in 1:n
            t = (t[2] * x, t[1] + x)
            lvc_check(i, k)
        end
    catch
    end
    return t[1] * t[2]
end
lvc_tuple(x, n) = lvc_tuple_in_try((x, 2x), x, n, 1)

@testset "a loop changes a variable after reading it: $f, $n rounds" for f in (
            lvc_ref, lvc_moved, lvc_until, lvc_struct, lvc_counter, lvc_nested, lvc_tuple,
        ), n in (1, 2, 5)
    value = f(0.7, n)
    slope = (f(0.7 + 1.0e-6, n) - f(0.7 - 1.0e-6, n)) / 2.0e-6
    (dx, _), reverse_value = autodiff(ReverseWithPrimal, f, Active, Active(0.7), Const(n))
    @test reverse_value ≈ value
    @test dx ≈ slope atol = 1.0e-6
    @test autodiff(Reverse, f, Active, Active(0.7), Const(n))[1][1] ≈ slope atol = 1.0e-6
    dy, forward_value = autodiff(ForwardWithPrimal, f, Duplicated(0.7, 1.0), Const(n))
    @test forward_value ≈ value
    @test dy ≈ slope atol = 1.0e-6
end
