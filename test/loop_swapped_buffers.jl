using Enzyme, Test

# Loops that read one of two buffers and write the other, and then swap them, as in many time steps. The reverse pass needs
# the values from before the next round writes them. libEnzyme asked whether the two buffers can be the same memory for one
# round only, where they never are. That gave wrong gradients in C and C++. These Julia programs were right before, too.

struct LSBPair
    a::Float64
    b::Float64
end
function lsb_vectors(x, n)
    p, q = [x[1], x[2]], [0.0, 0.0]
    for i in 1:n
        q[1] = p[1] * p[2]
        q[2] = p[2] + 0.1 * p[1]^2
        p, q = q, p
    end
    return p[1] + 2.0 * p[2]
end
@noinline lsb_step!(q, p, x) = (q[1] = p[1] * p[2] * x[1]; q[2] = p[2] + 0.1 * p[1]^2; nothing)
function lsb_calls(x, n)
    p, q = [x[1], x[2]], [0.0, 0.0]
    for i in 1:n
        lsb_step!(q, p, x)
        p, q = q, p
    end
    return p[1] + 2.0 * p[2]
end
# The buffers are on the stack, where Julia keeps their addresses in variables.
function lsb_references(x, n)
    p, q = Ref(LSBPair(x[1], x[2])), Ref(LSBPair(0.0, 0.0))
    for i in 1:n
        q[] = LSBPair(p[].a * p[].b, p[].b + 0.1 * p[].a^2)
        p, q = q, p
    end
    return p[].a + 2.0 * p[].b
end
function lsb_pointers(x, n)
    s, t = Ref((x[1], x[2])), Ref((0.0, 0.0))
    return GC.@preserve s t begin
        p, q = Ptr{Float64}(pointer_from_objref(s)), Ptr{Float64}(pointer_from_objref(t))
        for i in 1:n
            a, b = unsafe_load(p, 1), unsafe_load(p, 2)
            unsafe_store!(q, a * b, 1)
            unsafe_store!(q, b + 0.1 * a^2, 2)
            p, q = q, p
        end
        unsafe_load(p, 1) + 2.0 * unsafe_load(p, 2)
    end
end
# One buffer with two halves, chosen by the round, as in `step(u + (t + 1) % 2 * n, u + t % 2 * n)`.
function lsb_halves(x, n)
    u = [x[1], x[2], 0.0, 0.0]
    for t in 0:(n - 1)
        p, q = 2 * (t % 2), 2 * ((t + 1) % 2)
        u[q + 1] = u[p + 1] * u[p + 2]
        u[q + 2] = u[p + 2] + 0.1 * u[p + 1]^2
    end
    return u[2 * (n % 2) + 1] + 2.0 * u[2 * (n % 2) + 2]
end
# New buffers in each round, which nothing refers to at the end.
function lsb_new_buffers(x, n)
    s = 0.0
    for i in 1:n
        p, q = [x[1], x[2] * i], [0.0, 0.0]
        for j in 1:3
            q[1] = p[1] * p[2]
            q[2] = p[2] + 0.1 * p[1]^2
            p, q = q, p
        end
        s += p[1] + 2.0 * p[2]
    end
    return s
end
@testset "$f, $n rounds" for f in (lsb_vectors, lsb_calls, lsb_references, lsb_pointers, lsb_halves, lsb_new_buffers), n in (0, 1, 2, 5)
    x = [1.1, 0.7]
    want = map(1:2) do i
        a, b = copy(x), copy(x)
        a[i] += 1.0e-6
        b[i] -= 1.0e-6
        (f(a, n) - f(b, n)) / 2.0e-6
    end
    # With bounds checks, Reverse asks for runtime activity on Julia 1.12 if a loop swaps two references.
    mode = f === lsb_references ? set_runtime_activity(Reverse) : Reverse
    d = zeros(2)
    autodiff(mode, f, Active, Duplicated(x, d), Const(n))
    @test d ≈ want rtol = 1.0e-6
    d, e = zeros(2), zeros(2)
    autodiff(mode, f, Active, BatchDuplicated(x, (d, e)), Const(n))
    @test d == e
    @test d ≈ want rtol = 1.0e-6
end
