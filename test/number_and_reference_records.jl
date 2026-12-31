using Enzyme, Test, Random

# A vector of structs that hold a number and an array: the numbers are in the memory of the vector, and so are their derivatives.
# Reverse lost them, or left them in another element, if the function made the vector longer or shorter.
# On Julia 1.10, the shadow does not get longer. Julia raises an error if the array whose memory another one shares changes its length.
const NAR_LONGER = VERSION >= v"1.11-"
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
# An integer beside the numbers, and no array.
struct NARCounted
    k::Int
    w::Float64
    a::Float64
end
NARCounted(w, v::Vector{Float64}) = NARCounted(7, w, v[1])
nar_number(x) = x.w
nar_number(x::NARNested) = x.p[2]
nar_array(x) = x.v
nar_array(x::NARCounted) = (x.a,)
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
# Calls that Julia resolves when the program runs, and tasks. Each keeps a list of its own of the vectors that get longer.
@noinline nar_untyped(r::Base.RefValue{Any}) = r[]
nar_add!(v, i) = (push!(v, v[i]); nothing)
nar_fill!(v, n) = (
    for _ in 1:n
        push!(v, v[1])
    end; nothing
)
function nar_untyped_pushes(v)
    r = Ref{Any}(v)
    push!(nar_untyped(r), v[2])
    push!(nar_untyped(r), v[3])
    return nar_value(v[5]) * nar_value(v[6])
end
function nar_untyped_fill(v)
    r = Ref{Any}(v)
    nar_fill!(nar_untyped(r), 1)
    nar_fill!(nar_untyped(r), 100)
    return nar_first(v) * nar_value(v[end])
end
function nar_task_pushes(v)
    wait(Threads.@spawn nar_add!(v, 1))
    wait(Threads.@spawn nar_add!(v, 2))
    return nar_value(v[5]) * nar_value(v[6])
end
function nar_untyped_popfirst(v)
    r = Ref{Any}(v)
    a = nar_first(v)
    popfirst!(nar_untyped(r))
    return a^2 * nar_first(v)
end
function nar_untyped_mix(v)
    r = Ref{Any}(v)
    a = nar_first(v)
    push!(nar_untyped(r), v[2])
    popfirst!(nar_untyped(r))
    insert!(nar_untyped(r), 2, v[1])
    return a * nar_sum(v)
end
const NAR_PROGRAMS = (
    nar_pop, nar_push, nar_append, nar_resize, nar_stack, nar_sizehint, nar_untyped_pushes, nar_untyped_fill,
    nar_task_pushes, nar_untyped_popfirst, nar_untyped_mix,
    nar_popfirst, nar_sum_popfirst, nar_popfirst_twice, nar_deleteat, nar_delete_range, nar_pushfirst, nar_insert, nar_loop,
    nar_queue,
)
# The function makes the vector itself.
nar_inside(v, f) = f(copy(v))

nar_elements(::Type{T}, ws, as) where {T} = T[T(w, [a, a]) for (w, a) in zip(ws, as)]
# The derivatives of the arrays, which were in `arrays` before the call, or those of the numbers in their place.
nar_array_slopes(arrays, d) = first.(arrays)
nar_array_slopes(arrays, d::Vector{NARCounted}) = first.(nar_array.(d))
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
    @testset "combined, $f of $T" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        autodiff(Reverse, f, Active, Duplicated(v, d))
        @test right(d)
        @test length(d) == (NAR_LONGER ? max(4, length(v)) : 4)
        # The elements past those of the input have derivatives of zero, and what they refer to.
        @test all(i -> iszero(nar_number(d[i])) && length(nar_array(d[i])) == 2, 5:length(d))
    end
    @testset "split, $f of $T" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        @test nar_split(f, v, d) == f(nar_elements(T, NAR_W, NAR_A))
        @test right(d)
    end
    @testset "two shadows, runtime activity $(mode != Reverse)" for mode in (Reverse, set_runtime_activity(Reverse))
        v, d = nar_elements(T, NAR_W, NAR_A), (zeros4(), zeros4())
        autodiff(mode, f, Active, BatchDuplicated(v, d))
        @test all(right, d)
    end
    @testset "a vector of its own, $f of $T" begin
        v, d = nar_elements(T, NAR_W, NAR_A), zeros4()
        autodiff(Reverse, nar_inside, Active, Duplicated(v, d), Const(f))
        @test right(d)
    end
    @testset "twice with the same shadow, $f of $T" begin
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
        k = rand(rng, len == 0 ? (2, 5, 11) : 1:11)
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
    length(d) == (NAR_LONGER ? max(n, length(at)) : n) || return false
    return [nar_number.(d[1:n]); nar_number.(dpool)] == numbers && nar_array_slopes(darrays, [d[1:n]; dpool]) == arrays
end
@testset "random programs with $T, runtime activity $(mode != Reverse)" for T in (NARPoint, NARNested, NARGap, NARCounted),
        mode in (Reverse, set_runtime_activity(Reverse))
    @testset "$removed removed elements, weights $weighted" for removed in (0, 5), weighted in (false, true)
        @test filter(seed -> !nar_random_check(T, seed, mode, removed, weighted), 1:200) == []
    end
end

# Random programs in which a second array reads and writes the memory that the vector had at the beginning, whatever is there at
# that point.
function nar_shared_program!(v, pool, ops)
    m = reshape(v, 1, :)
    s = 0.0
    for op in ops
        if op[1] == 12
            x = m[op[2]]
            s += op[4] * nar_number(x) + 2 * op[4] * nar_array(x)[1]
        elseif op[1] == 13
            m[op[2]] = pool[op[3]]
        elseif op[1] == 14
            resize!(v, length(v) + 1)
        elseif op[1] == 15
            sizehint!(v, op[2]; first = op[4] > 1, shrink = op[4] < 3)
        else
            s += nar_program!(v, pool, (op,))
        end
    end
    return s
end
# The vector with free places in its memory, as `push!` leaves them: 1 behind the elements, 2 in front of them, 3 both.
function nar_with_room!(v, room)
    room & 1 != 0 && foreach(_ -> push!(v, v[1]), 1:3)
    room & 2 != 0 && foreach(_ -> pushfirst!(v, v[1]), 1:3)
    room & 1 != 0 && foreach(_ -> pop!(v), 1:3)
    room & 2 != 0 && foreach(_ -> popfirst!(v), 1:3)
    return v
end
# Each element holds its own number, so a run without derivatives shows which one an operation reads.
function nar_shared_check(::Type{T}, seed, mode, weighted, room = 0) where {T}
    rng = Xoshiro(seed)
    n, k = rand(rng, 2:8), rand(rng, 1:3)
    ids(range) = nar_elements(T, Float64.(range), Float64.(range))
    v, pool = ids(1:n), ids((n + 1):(n + k))
    m = reshape(v, 1, :)
    ops, numbers, arrays = NTuple{4, Int}[], zeros(n + k), zeros(n + k)
    read!(x, a, b) = (i = Int(nar_number(x)); numbers[i] += a; arrays[i] += b)
    for _ in 1:rand(rng, 1:20)
        len = length(v)
        kind = rand(rng, len == 0 ? (2, 5, 11, 12, 13, 14) : (1, 2, 4, 4, 5, 6, 7, 7, 8, 9, 12, 12, 12, 13, 13, 14, 14, 14, 15, 15))
        i, j, c = rand(rng, 1:max(len, 1)), rand(rng, 1:k), rand(rng, 1:3)
        if kind == 12
            i = rand(rng, 1:n)
            isassigned(m, i) || continue
            read!(m[i], c, 2c)
        elseif kind == 13
            i = rand(rng, 1:n)
            m[i] = pool[j]
        elseif kind == 14
            # `v` can take back a place where only `m` has an element.
            i = div(pointer(v) - pointer(m), Base.elsize(v)) + len + 1
            1 <= i <= n && isassigned(m, i) || continue
        elseif kind == 15
            i = rand(rng, 1:20)
        elseif kind == 1
            read!(v[i], c, 2c)
        elseif kind == 9
            read!(v[1], c, 0)
        elseif kind == 8
            j = rand(rng, 1:len)
        end
        op = (kind, i, j, c)
        kind in (12, 13) || nar_shared_program!(v, pool, (op,))
        push!(ops, op)
    end
    weights = weighted ? Float64.(rand(rng, 1:4, n)) : zeros(n)
    for i in 1:min(n, length(v))
        numbers[Int(nar_number(v[i]))] += weights[i]
    end
    v, pool = ids(1:n), ids((n + 1):(n + k))
    d, dpool = nar_elements(T, weights, zeros(n)), nar_elements(T, zeros(k), zeros(k))
    darrays = [nar_array.(d); nar_array.(dpool)]
    nar_with_room!(d, room)
    autodiff(mode, nar_shared_program!, Active, Duplicated(v, d), Duplicated(pool, dpool), Const(ops))
    return [nar_number.(d[1:n]); nar_number.(dpool)] == numbers && nar_array_slopes(darrays, [d[1:n]; dpool]) == arrays
end
@static if VERSION >= v"1.11-"
    @testset "random programs with a second array, weights $weighted, $T" for T in (NARPoint, NARMiddle, NARCounted), weighted in (false, true)
        @test filter(seed -> !nar_shared_check(T, seed, Reverse, weighted), 1:200) == []
        @test filter(seed -> !nar_shared_check(T, seed, Reverse, weighted, mod(seed, 3) + 1), 201:500) == []
    end

    # The shadow has room where the vector has none, so only the vector needs a new memory. The other array still reads what was in
    # the old one.
    nar_total(x) = nar_number(x) * nar_array(x)[1]
    nar_first_leaves(v) = (m = reshape(v, 1, :); push!(v, v[1]); popfirst!(v); nar_total(m[1]) * nar_total(v[1]))
    nar_hint_moves(v) = (push!(v, v[1]); m = reshape(v, 1, :); sizehint!(v, 5); popfirst!(v); nar_total(m[1]) * nar_total(v[1]))
    function nar_front_then_grow(v)
        m = reshape(v, 1, :)
        pushfirst!(v, v[2])
        s = nar_total(m[1]) * nar_total(v[1])
        for _ in 1:20
            push!(v, v[1])
        end
        return s
    end
    @testset "a shadow with room $room, $T, $f" for T in (NARPoint, NARMiddle, NARCounted), room in 0:3,
            f in (nar_first_leaves, nar_hint_moves, nar_front_then_grow)

        v, d = nar_elements(T, [2.0, 3.0, 5.0, 7.0], [1.5, 0.5, 2.5, 0.8]), nar_elements(T, zeros(4), zeros(4))
        darrays = nar_array.(d)
        nar_with_room!(d, room)
        autodiff(Reverse, f, Active, Duplicated(v, d))
        @test nar_number.(d[1:4]) == [1.5 * 3 * 0.5, 0.5 * 2 * 1.5, 0, 0]
        @test nar_array_slopes(darrays, d[1:4]) == [2 * 3 * 0.5, 3 * 2 * 1.5, 0, 0]
    end
    @testset "two calls with one shadow, $T" for T in (NARPoint, NARMiddle, NARCounted)
        d = nar_elements(T, zeros(4), zeros(4))
        for _ in 1:2
            # The first call leaves the shadow with room at its end.
            resize!(d, 4)
            copyto!(d, nar_elements(T, zeros(4), zeros(4)))
            darrays = nar_array.(d)
            autodiff(Reverse, nar_front_then_grow, Active, Duplicated(nar_elements(T, [2.0, 3.0, 5.0, 7.0], [1.5, 0.5, 2.5, 0.8]), d))
            @test nar_number.(d[1:4]) == [2.25, 1.5, 0, 0]
            @test nar_array_slopes(darrays, d[1:4]) == [3, 9, 0, 0]
        end
    end
end

# `sizehint!` with keywords. `prepend!` of an iterator uses `first = true`.
nar_hint!(v, first, shrink) = (sizehint!(v, 50; first, shrink); nothing)
nar_hint_first!(v, first, shrink) = (sizehint!(v, 50; first = true); pushfirst!(v, v[2]); nothing)
nar_prepend!(v, first, shrink) = (prepend!(v, (x for x in (v[2], v[1]))); nothing)
@static if VERSION >= v"1.11-"
    @testset "weights and sizehint! with first = $first, shrink = $shrink, $T, $f" for T in (NARPoint, NARNested, NARMiddle, NARCounted),
            first in (false, true), shrink in (false, true), (f, want) in (
                (nar_hint!, [1, 2, 3, 4]), (nar_hint_first!, [2, 1 + 3, 4, 0]), (nar_prepend!, [2 + 3, 1 + 4, 0, 0]),
            )
        make() = nar_elements(T, [1.0, 2.0, 3.0, 4.0], ones(4))
        d = make()
        autodiff(Reverse, f, Const, Duplicated(make(), d), Const(first), Const(shrink))
        @test nar_number.(d[1:4]) == want
        # More memory than the elements need, so that `shrink` makes it smaller.
        v, d = sizehint!(make(), 500), make()
        autodiff(Reverse, f, Const, Duplicated(v, d), Const(first), Const(shrink))
        @test nar_number.(d[1:4]) == want
    end

    # Another array reads elements at the places that they had before `push!` moved them to the front of the same memory.
    function nar_old_places(v)
        m = reshape(v, 2, :)
        for _ in 1:6
            popfirst!(v)
        end
        push!(v, v[1])
        return 3 * nar_number(m[7]) + nar_number(v[1]) + 5 * nar_number(v[2]) + 7 * nar_number(v[3])
    end
    @testset "another array at the old places, $T" for T in (NARPoint, NARMiddle, NARCounted)
        v, d = nar_elements(T, 1.0:8.0, ones(8)), nar_elements(T, zeros(8), zeros(8))
        autodiff(Reverse, nar_old_places, Active, Duplicated(v, d))
        @test nar_number.(d) == [0, 0, 0, 0, 0, 0, 3 + 1 + 7, 5]
    end

    # The same with the arrays in the elements. Julia leaves the references in the old places.
    function nar_old_elements(v)
        m = reshape(v, 1, :)
        for _ in 1:6
            popfirst!(v)
        end
        push!(v, v[1])
        return 3 * nar_total(m[7]) * nar_total(v[1]) + nar_total(v[3])^2
    end
    @testset "another array reads the old elements, room $room, weights $weighted, $T" for T in (NARPoint, NARMiddle, NARCounted), room in 0:3,
            weighted in (false, true)

        v, weights = nar_elements(T, 1.0:8.0, fill(0.5, 8)), weighted ? collect(1.0:8.0) : zeros(8)
        d = nar_elements(T, weights, zeros(8))
        darrays = nar_array.(d)
        nar_with_room!(d, room)
        autodiff(Reverse, nar_old_elements, Active, Duplicated(v, d))
        # 4 t^2 with t = 7.0 * 0.5. The final vector has the elements 7, 8 and 7.
        @test nar_number.(d[1:8]) == [0, 0, 0, 0, 0, 0, 14 + weights[1] + weights[3], weights[2]]
        @test nar_array_slopes(darrays, d[1:8]) == [0, 0, 0, 0, 0, 0, 196, 0]
    end

    # Two forward parts for the same vector, and a vector that the caller makes longer between the two halves.
    @testset "split mode with other lengths" begin
        types = (ReverseSplitNoPrimal, Const{typeof(nar_push)}, Active, Duplicated{Vector{NARPoint}})
        forward, reverse = autodiff_thunk(types...)
        make(n) = nar_elements(NARPoint, zeros(n), zeros(n))
        v, d, e = nar_elements(NARPoint, NAR_W, NAR_A), make(4), make(5)
        tape = forward(Const(nar_push), Duplicated(v, d))[1]
        append!(v, nar_elements(NARPoint, ones(2000), ones(2000)))
        reverse(Const(nar_push), Duplicated(v, d), 1.0, tape)
        @test all(((x, y),) -> all(isapprox.(x, y; rtol = 1.0e-6)), zip(nar_numbers(d, 2), nar_slopes(nar_push, NARPoint)))
        @test all(i -> isassigned(d, i) && nar_array(d[i]) isa Vector{Float64}, eachindex(d))

        v, d = nar_elements(NARPoint, NAR_W, NAR_A), make(4)
        first_tape = forward(Const(nar_push), Duplicated(v, d))[1]
        second_tape = forward(Const(nar_push), Duplicated(v, e))[1]
        reverse(Const(nar_push), Duplicated(v, e), 1.0, second_tape)
        reverse(Const(nar_push), Duplicated(v, d), 1.0, first_tape)
        GC.gc()
        @test all(i -> isassigned(d, i) && nar_array(d[i]) isa Vector{Float64}, eachindex(d))
        @test all(i -> isassigned(e, i) && nar_array(e[i]) isa Vector{Float64}, eachindex(e))
    end

    # The memory that Reverse uses does not grow with the length of the vectors.
    function nar_queues(queues, n)
        s = 0.0
        for _ in 1:n, q in queues
            x = popfirst!(q)
            s += nar_number(x)^2
            push!(q, x)
        end
        return s
    end
    function nar_queues_memory(length)
        queues(x) = [nar_elements(NARPoint, fill(x, length), fill(x, length)) for _ in 1:12]
        v, d = queues(1.0), queues(0.0)
        return @allocated autodiff(Reverse, nar_queues, Active, Duplicated(v, d), Const(100))
    end
    @testset "twelve queues" begin
        nar_queues_memory(10)
        @test nar_queues_memory(1000) < nar_queues_memory(10) + 2_000_000
    end
end

# A `Float16` and a `Float32` that LLVM copies in one register
struct NARSmall
    h::Float16
    f::Float32
    v::Vector{Float64}
end
nar_small(v) = (push!(v, v[2]); Float64(v[3].f) * v[3].v[1])
@testset "Float16 beside Float32" begin
    make(f, a) = [NARSmall(0.5, x, [y]) for (x, y) in zip(f, a)]
    v, d = make((1.5, 2.5), (2.0, 3.0)), make((0, 0), (0.0, 0.0))
    autodiff(Reverse, nar_small, Active, Duplicated(v, d))
    @test [x.f for x in d[1:2]] == [0, 3] && [x.v[1] for x in d[1:2]] == [0, 2.5]
end

# The structs hold an array that the caller passes as `Const`. A new vector has the empty `Memory` that all vectors of its type
# share, so other functions of the module use the same address.
nar_total(o) = (
    s = 0.0; for y in o
        s += y.w^2 * y.v[1]
    end; s
)
nar_const_pushed(x, u) = (o = NARPoint[]; push!(o, NARPoint(x[1], u)); nar_total(o))
nar_const_loop(x, u) = (
    o = NARPoint[]; for i in 1:5
        push!(o, NARPoint(i * x[1], u))
    end; nar_total(o)
)
nar_const_front(x, u) = (o = NARPoint[]; pushfirst!(o, NARPoint(x[1], u)); nar_total(o))
nar_const_appended(x, u) = (o = NARPoint[]; append!(o, [NARPoint(x[1], u), NARPoint(2 * x[1], u)]); nar_total(o))
nar_const_queue(x, u) = (
    o = NARPoint[]; for i in 1:5
        push!(o, NARPoint(i * x[1], u))
    end; s = 0.0; while !isempty(o)
        s += o[1].w^2 * o[end].v[1]; popfirst!(o)
    end; s
)
@testset "$f, a new vector of structs with a constant array, $mode" for (f, factor) in (
            (nar_const_pushed, 1.0), (nar_const_loop, 55.0), (nar_const_front, 1.0), (nar_const_appended, 5.0), (nar_const_queue, 55.0),
        ), mode in (Reverse, set_runtime_activity(Reverse))
    d, u = [0.0], [0.5]
    autodiff(mode, Const(f), Active, Duplicated([1.3], d), Const(u))
    @test d ≈ [factor * 2 * 1.3 * 0.5]
    @test u == [0.5]
end
