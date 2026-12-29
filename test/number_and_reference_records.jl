using Enzyme, Test, Random

# A vector of structs that hold a number and an array: the numbers are in the memory of the vector, and so are their derivatives.
# Reverse lost them, or left them in another element, if the function made the vector longer or shorter.
# On Julia 1.10, Reverse has no rules for `popfirst!`, `pushfirst!`, `insert!` and `deleteat!`, and the shadow does not get longer.
const NAR_ALL = VERSION >= v"1.11-"
struct NARPoint
    w::Float64
    v::Vector{Float64}
end
struct NARNested
    k::Int32
    a::Float32
    p::Tuple{NARPoint, Float64}
    u::Any
end
NARNested(w, v::Vector{Float64}) = NARNested(7, 0.5f0, (NARPoint(0.25, zeros(1)), w), v)
# The number behind others. LLVM reads all of them at once as integers to copy an element.
struct NARMiddle
    k::Int64
    a::Float64
    w::Float64
    v::Vector{Float64}
end
NARMiddle(w, v::Vector{Float64}) = NARMiddle(7, 0.5, w, v)
struct NARGap
    a::Float32
    w::Float64
    v::Vector{Float64}
end
NARGap(w, v::Vector{Float64}) = NARGap(0.5f0, w, v)
nar_number(x) = x.w
nar_number(x::NARNested) = x.p[2]
nar_array(x) = x.v
nar_array(x::NARNested) = x.u::Vector{Float64}
nar_value(x) = nar_number(x) * nar_array(x)[1]
@noinline nar_first(v) = nar_value(v[1])
@noinline nar_sum(v) = (
    s = 0.0; for x in v
        s += nar_value(x)^2
    end; s
)

# Each changes the length of `v` and returns a number.
function nar_popfirst(v)
    a = nar_first(v)
    popfirst!(v)
    return a * nar_first(v)
end
function nar_sum_popfirst(v)
    a = nar_sum(v)
    popfirst!(v)
    return a * nar_first(v)
end
function nar_popfirst_twice(v)
    x = popfirst!(v)
    y = popfirst!(v)
    return nar_value(x) * nar_value(y) * nar_first(v)
end
function nar_deleteat(v)
    a = nar_first(v)
    deleteat!(v, 2)
    return a * nar_value(v[2]) + nar_value(v[end])
end
function nar_delete_range(v)
    a = nar_sum(v)
    deleteat!(v, 1:2)
    return a * nar_sum(v)
end
function nar_pop(v)
    x = pop!(v)
    return nar_value(x) * nar_value(v[end])
end
function nar_push(v)
    a = nar_first(v)
    push!(v, v[2])
    return a * nar_value(v[end])
end
function nar_pushfirst(v)
    a = nar_first(v)
    pushfirst!(v, v[2])
    return a * nar_first(v) + nar_value(v[end])
end
function nar_insert(v)
    a = nar_first(v)
    insert!(v, 2, v[4])
    return a * nar_value(v[2]) * nar_value(v[3])
end
function nar_append(v)
    append!(v, v)
    return nar_sum(v) * nar_value(v[3])
end
function nar_loop(v)
    s = 0.0
    for i in 1:3
        s += i * nar_first(v)
        popfirst!(v)
    end
    return s
end
function nar_queue(v)
    s = 0.0
    for i in 1:12
        x = popfirst!(v)
        s += i * nar_value(x)^2
        push!(v, x)
    end
    return s
end
function nar_sizehint(v)
    a = nar_sum(v)
    sizehint!(v, 100)
    return a * nar_first(v)
end
function nar_resize(v)
    a = nar_sum(v)
    resize!(v, 2)
    push!(v, v[1])
    return a * nar_sum(v)
end
function nar_stack(v)
    s = 0.0
    for i in 1:30
        push!(v, v[mod1(3i, length(v))])
        s += i * nar_value(v[end])
    end
    for i in 1:32
        s += i * nar_value(pop!(v))^2
    end
    return s * nar_first(v)
end
const NAR_PROGRAMS = (
    nar_pop, nar_push, nar_append, nar_resize, nar_stack, nar_sizehint, (
        NAR_ALL ? (
                nar_popfirst, nar_sum_popfirst, nar_popfirst_twice, nar_deleteat, nar_delete_range, nar_pushfirst, nar_insert, nar_loop,
                nar_queue,
            ) : ()
    )...,
)
# The function makes the vector itself.
nar_inside(v, f) = f(copy(v))

nar_elements(::Type{T}, ws, as) where {T} = T[T(w, [a, a]) for (w, a) in zip(ws, as)]
nar_numbers(v, n) = [(nar_number(v[i]), nar_array(v[i])[1]) for i in 1:n]
const NAR_W, NAR_A = [1.5, 2.5, 3.5, 4.5], [0.7, -0.4, 1.1, 0.9]
function nar_slopes(f, ::Type{T}) where {T}
    value(k, i, e) = (x = (copy(NAR_W), copy(NAR_A)); x[k][i] += e; f(nar_elements(T, x...)))
    return [ntuple(k -> (value(k, i, 1.0e-5) - value(k, i, -1.0e-5)) / 2.0e-5, 2) for i in 1:4]
end
function nar_split(f, v, d)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, typeof(Duplicated(v, d)))
    tape, value, _ = forward(Const(f), Duplicated(v, d))
    GC.gc(false)
    reverse(Const(f), Duplicated(v, d), 1.0, tape)
    return value
end

const NAR_COPIES = filter(in((nar_push, nar_insert, nar_queue, nar_resize)), collect(NAR_PROGRAMS))
@testset "$f of $T" for (T, programs) in ((NARPoint, NAR_PROGRAMS), (NARNested, NAR_PROGRAMS), (NARMiddle, NAR_COPIES), (NARGap, NAR_COPIES)), f in programs
    want = nar_slopes(f, T)
    zeros4() = nar_elements(T, zeros(4), zeros(4))
    right(d) = length(d) >= 4 && all(((x, y),) -> all(isapprox.(x, y; rtol = 1.0e-6, atol = 1.0e-6)), zip(nar_numbers(d, 4), want))
    @testset "combined" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        autodiff(Reverse, f, Active, Duplicated(v, d))
        @test right(d)
        @test length(d) == (NAR_ALL ? max(4, length(v)) : 4)
        # The elements past those of the input have derivatives of zero, and what they refer to.
        @test all(i -> iszero(nar_number(d[i])) && length(nar_array(d[i])) == 2, 5:length(d))
    end
    @testset "split" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        @test nar_split(f, v, d) == f(nar_elements(T, NAR_W, NAR_A))
        @test right(d)
    end
    @testset "two shadows, runtime activity $(mode != Reverse)" for mode in (Reverse, set_runtime_activity(Reverse))
        v, d = nar_elements(T, NAR_W, NAR_A), (zeros4(), zeros4())
        autodiff(mode, f, Active, BatchDuplicated(v, d))
        @test all(right, d)
    end
    @testset "a vector of its own" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        autodiff(Reverse, nar_inside, Active, Duplicated(v, d), Const(f))
        @test right(d)
    end
    @testset "twice with the same shadow" begin
        d = zeros4()
        v = nar_elements(T, NAR_W, NAR_A)
        autodiff(Reverse, f, Active, Duplicated(v, d))
        resize!(d, 4)
        autodiff(Reverse, nar_inside, Active, Duplicated(nar_elements(T, NAR_W, NAR_A), d), Const(f))
        @test all(((x, y),) -> all(isapprox.(x, 2 .* y; rtol = 1.0e-6, atol = 1.0e-6)), zip(nar_numbers(d, 4), want))
    end
end

# Random programs. The result is linear in all numbers, so the gradient follows from where each element came from.
function nar_program!(v, pool, ops)
    s = 0.0
    for (k, i, j, c) in ops
        if k == 1
            s += c * nar_number(v[i]) + 2c * nar_array(v[i])[1]
        elseif k == 2
            push!(v, pool[j])
        elseif k == 3
            x = pop!(v)
            s += c * nar_number(x) + c * nar_array(x)[1]
        elseif k == 4
            popfirst!(v)
        elseif k == 5
            pushfirst!(v, pool[j])
        elseif k == 6
            insert!(v, i, pool[j])
        elseif k == 7
            deleteat!(v, i)
        elseif k == 8
            v[i] = v[j]
        elseif k == 9
            x = popfirst!(v)
            s += c * nar_number(x)
            push!(v, x)
        elseif k == 10
            deleteat!(v, i:j)
        elseif k == 11
            append!(v, pool)
        end
    end
    return s
end
# The operations, where the number and the array of each final element came from, and the gradients.
function nar_random_program(rng, n, m)
    at, ops = collect(1:n), NTuple{4, Int}[]
    numbers, arrays = zeros(n + m), zeros(n + m)
    for _ in 1:rand(rng, 1:20)
        len = length(at)
        k = rand(rng, NAR_ALL ? (len == 0 ? (2, 5, 11) : 1:11) : (len == 0 ? (2, 11) : (1, 1, 2, 3, 3, 8, 11)))
        i, j, c = rand(rng, 1:max(len, 1)), rand(rng, 1:m), rand(rng, 1:3)
        if k == 1
            numbers[at[i]] += c
            arrays[at[i]] += 2c
        elseif k == 2
            push!(at, n + j)
        elseif k == 3
            q = pop!(at)
            numbers[q] += c
            arrays[q] += c
        elseif k == 4
            popfirst!(at)
        elseif k == 5
            pushfirst!(at, n + j)
        elseif k == 6
            insert!(at, i, n + j)
        elseif k == 7
            deleteat!(at, i)
        elseif k == 8
            j = rand(rng, 1:len)
            at[i] = at[j]
        elseif k == 9
            q = popfirst!(at)
            numbers[q] += c
            push!(at, q)
        elseif k == 10
            j = min(len, i + rand(rng, 0:3))
            deleteat!(at, i:j)
        else
            append!(at, (n + 1):(n + m))
        end
        push!(ops, (k, i, j, c))
    end
    return ops, at, numbers, arrays
end
# `removed` elements at the start of the memory are not in use any more. `weights` are the derivatives of the final elements that
# the caller already knows.
function nar_random_check(::Type{T}, seed, mode, removed, weighted) where {T}
    rng = Xoshiro(seed)
    n, m = rand(rng, 1:8), rand(rng, 1:3)
    ops, at, numbers, arrays = nar_random_program(rng, n, m)
    make(ws, as) = deleteat!(nar_elements(T, ws, as), 1:removed)
    values = 1.25 .* (1:(n + removed))
    weights = weighted ? Float64.(rand(rng, 0:4, n + removed)) : zeros(n + removed)
    v, pool = make(values, values), nar_elements(T, 1.25 .* (1:m), 1.25 .* (1:m))
    d, dpool = make(weights, zero(values)), nar_elements(T, zeros(m), zeros(m))
    for (i, from) in enumerate(at)
        i <= n && (numbers[from] += weights[removed + i])
    end
    # `v[i] = v[j]` puts the array of another element into the shadow, too.
    darrays = [nar_array.(d); nar_array.(dpool)]
    autodiff(mode, nar_program!, Active, Duplicated(v, d), Duplicated(pool, dpool), Const(ops))
    length(d) == (NAR_ALL ? max(n, length(at)) : n) || return false
    return [nar_number.(d[1:n]); nar_number.(dpool)] == numbers && first.(darrays) == arrays
end
@testset "random programs with $T, runtime activity $(mode != Reverse)" for T in (NARPoint, NARNested, NARGap),
        mode in (Reverse, set_runtime_activity(Reverse))
    @testset "$removed removed elements, weights $weighted" for removed in (0, 5), weighted in (NAR_ALL ? (false, true) : (false,))
        @test filter(seed -> !nar_random_check(T, seed, mode, removed, weighted), 1:200) == []
    end
end
