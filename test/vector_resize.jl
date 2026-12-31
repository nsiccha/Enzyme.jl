using Enzyme, Test, LinearAlgebra, Random

const RESIZE_SYSTEM = [2.0 1.0 0.0; 0.5 3.0 1.0; 0.0 1.0 4.0]

function solve_resize(x)
    y = RESIZE_SYSTEM \ x
    resize!(y, 2)
    return sum(y)
end

scale2!(v) = (v .*= 2; nothing)
function EnzymeRules.augmented_primal(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(scale2!)}, ::Type{<:Const}, v::Duplicated)
    scale2!(v.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(scale2!)}, ::Type{<:Const}, tape, v::Duplicated)
    scale2!(v.dval)
    return (nothing,)
end
function user_resize(x)
    y = copy(x)
    scale2!(y)
    push!(y, 0.0)
    pop!(y)
    return y[1] + y[2]
end

@testset "Reverse rules see the shadow at the time of the call" begin
    x = [1.0, 2.0, 3.0]
    @test only(Enzyme.gradient(Reverse, solve_resize, x)) ≈ [0.45, 0.2, -0.05]
    @test only(Enzyme.gradient(Reverse, user_resize, x)) ≈ [2.0, 2.0, 0.0]
end

function refill!(y, x, ::Val{op}) where {op}
    if op === :rotate
        for i in eachindex(x)
            y[i] = 2x[i]
        end
        push!(y, popfirst!(y))
        return nothing
    end
    if op === :repeated
        while !isempty(y)
            pop!(y)
        end
    else
        empty!(y)
    end
    if op === :resize
        resize!(y, length(x))
    elseif op === :reserve
        sizehint!(y, 100)
    end
    for i in eachindex(x)
        if op === :resize
            y[i] = 2x[i]
        elseif op === :front
            pushfirst!(y, 2x[i])
        elseif op === :append
            append!(y, (2x[i],))
        else
            push!(y, 2x[i])
        end
    end
    return nothing
end

function spare_output(x)
    v = fill(eltype(x)(123), 12)
    resize!(v, length(x))
    return copyto!(v, x)
end

# If the function makes the vector longer, the shadow gets longer after Reverse. In these programs the vector either starts at the
# same place, and the shadow stays in its memory, or it has new memory, and so has the shadow, even if its own has room. (See
# `extend_workspace!` for a vector that moves inside its memory.) If the vector is not longer, the shadow stays where it is.
function output_grads(op, x, y, seed, want)
    for v in (copy(y), spare_output(y))
        dx, dy = zero(x), spare_output(seed)
        @static if VERSION >= v"1.11-"
            start, shadow_start = v.ref, dy.ref
        end
        autodiff(Reverse, refill!, Const, Duplicated(v, dy), Duplicated(x, dx), Const(Val(op)))
        @test dx == want
        @test dy == zero(x)
        @static if VERSION >= v"1.11-"
            if length(v) <= length(y) || v.ref === start
                @test dy.ref === shadow_start
            else
                @test dy.ref.mem !== shadow_start.mem
            end
        end
    end
    lanes = (zero(x), zero(x))
    seeds = (spare_output(seed), spare_output(-seed))
    autodiff(Reverse, refill!, Const, BatchDuplicated(copy(y), seeds), BatchDuplicated(x, lanes), Const(Val(op)))
    @test lanes == (want, -want)
    @test seeds == (zero(x), zero(x))
    @test Enzyme.Compiler.growth_state() === nothing
    return nothing
end

@testset "Incoming seeds end at the visible length of the output" begin
    for T in (Float64, Float32)
        x, seed = T[0.5, 1.25, 2], T[1, 10, 100]
        for op in (:push, :resize, :append, :repeated)
            output_grads(op, x, zero(x), seed, 2 .* seed)
            output_grads(op, x, T[1, 2], seed[1:2], T[2, 20, 0])
            output_grads(op, x, T[], T[], zero(x))
        end
        output_grads(:front, x, zero(x), seed, 2 .* reverse(seed))
        output_grads(:rotate, x, zero(x), seed, T[200, 2, 20])
        @static if VERSION >= v"1.11-"
            output_grads(:reserve, x, zero(x), seed, 2 .* seed)
        end
    end
end

function grow_output!(y, x)
    push!(y, 2x[1])
    y[1] = 3x[2]
    return nothing
end

@testset "A spare slot cannot seed a push" begin
    x = [0.5, 1.25, 2.0]
    dx = zero(x)
    dy = spare_output([1.0, 0.0, 0.0])
    autodiff(Reverse, grow_output!, Const, Duplicated(zero(x), dy), Duplicated(x, dx))
    @test dx == [0, 3, 0]
    @test dy == zeros(4)
end

function replace_element!(v, ::Val{op}) where {op}
    if op === :front
        a = popfirst!(v)
        pushfirst!(v, 2a)
    elseif op === :middle
        a = popat!(v, 2)
        insert!(v, 2, 2a)
    elseif op === :end
        a = pop!(v)
        push!(v, 2a)
    elseif op === :pop_insert
        # Reversing the insertion moves v[3]'s adjoint to v[2]. Leaving a
        # copy there counts it again when the pop restores the third slot.
        a = pop!(v)
        insert!(v, 2, v[1] - v[2])
        return sum(abs2, v) + abs2(a)
    elseif op === :push
        push!(v, v[1])
    elseif op === :popfirst
        a = popfirst!(v)
        return sum(abs2, v) + a
    end
    return sum(abs2, v)
end

# Generate valid indices outside the differentiated function. Each replay
# follows the same operations on the original and the perturbed inputs.
function changes(rng, n, steps)
    ops = Tuple{Int, Int}[]
    for _ in 1:steps
        op = n == 0 ? rand(rng, (1, 3, 5, 7, 8)) : rand(rng, 1:9)
        i = 0
        if op in (1, 3, 5)
            i = rand(rng, 1:(n + 1))
            n += 1
        elseif op in (2, 4, 6)
            i = rand(rng, 1:n)
            n -= 1
        elseif op == 7
            n = i = rand(rng, 0:9)
        elseif op == 8
            n += 2
        else
            n = 0
        end
        push!(ops, (op, i))
    end
    return ops
end

function replay!(v, ops)
    a, b = v[1], v[2]
    s = zero(a)
    for (op, i) in ops
        if op == 1
            push!(v, a)
        elseif op == 2
            s += abs2(pop!(v))
        elseif op == 3
            pushfirst!(v, b)
        elseif op == 4
            s += abs2(popfirst!(v))
        elseif op == 5
            insert!(v, i, a - b)
        elseif op == 6
            s += abs2(popat!(v, i))
        elseif op == 7
            n = length(v)
            resize!(v, i)
            for j in (n + 1):i
                v[j] = a + b
            end
        elseif op == 8
            append!(v, (a, b))
        else
            empty!(v)
        end
    end
    for x in v
        s += abs2(x)
    end
    return s
end

function resize_outputs!(out, f, v, ops)
    out[1] = f(v, ops)
    out[2] = 3 * out[1]
    return nothing
end

function buffer(x, reserve)
    reserve || return copy(x)
    # The spare slots in the caller's shadow carry no output seeds.
    @static if VERSION >= v"1.11-"
        mem = zeros(eltype(x), 128).ref.mem
        return copyto!(Base.wrap(Array, Base.memoryref(mem, 49), length(x)), x)
    else
        v = zeros(eltype(x), 128)
        Base._deletebeg!(v, 48)
        return copyto!(resize!(v, length(x)), x)
    end
end
# Where a shadow is, and whether it has room there for `n` elements.
@static if VERSION >= v"1.11-"
    place(v) = v.ref
    has_room(ref, n, x, reserve) = Base.memoryrefoffset(ref) + n - 1 <= length(ref.mem)
else
    place(v) = pointer(v)
    has_room(ref, n, x, reserve) = reserve || n <= length(x)
end

function check_resize(f, x::Vector{T}, ops, reserve) where {T}
    h = T(0.125)
    final = copy(x)
    f(final, ops)
    # If length is preserved, seed the final contents as well as the
    # return value. The second batch lane uses the opposite seed.
    for seeded in (false, true)
        seeded && length(final) != length(x) && continue
        seed = seeded ? T[11, 12, 13] : zero(x)
        want = similar(x)
        extra = zero(x)
        for i in eachindex(x)
            lo, hi = copy(x), copy(x)
            lo[i] -= h
            hi[i] += h
            want[i] = (f(hi, ops) - f(lo, ops)) / (2h)
            if seeded
                extra[i] = (dot(seed, hi) - dot(seed, lo)) / (2h)
            end
        end

        dx = buffer(seed, reserve)
        first = buffer(seed, reserve)
        second = buffer(-seed, reserve)
        before = (place(dx), place(first), place(second))
        autodiff(Reverse, f, Active, Duplicated(buffer(x, reserve), dx), Const(ops))
        out = BatchDuplicated(zeros(T, 2), (T[1, 0], T[0, 1]))
        autodiff(Reverse, resize_outputs!, Const, out, Const(f), BatchDuplicated(buffer(x, reserve), (first, second)), Const(ops))
        for (lane, ref, expected) in zip((dx, first, second), before, (want + extra, want + extra, 3 .* want - extra))
            n = max(length(x), length(final))
            if has_room(ref, n, x, reserve)
                @test place(lane) === ref
            end
            @test length(lane) == n
            @test lane ≈ [expected; zeros(T, n - length(x))]
        end
    end
    return nothing
end

@testset "Caller-owned vector, $T" for T in (Float64, Float32)
    @testset "$op" for op in (:front, :middle, :end, :pop_insert, :push, :popfirst)
        for reserve in (false, true)
            check_resize(replace_element!, T[0.6, 1.3, 1.1], Val(op), reserve)
        end
    end
    # The operations are linear and the objective quadratic. Dyadic
    # values and a dyadic step keep Float32 differences exact.
    rng = Xoshiro(0x000671df)
    @testset "sequence $j" for j in 1:300
        ops = changes(rng, 3, 24)
        for reserve in (false, true)
            check_resize(replay!, T[0.5, 1.25, 2], ops, reserve)
        end
    end
end

struct ResizePoint
    x::Float64
    y::Float64
end
resize_cost(p::ResizePoint) = abs2(p.x) + 3abs2(p.y)
resize_cost(p::ComplexF64) = abs2(p)
resize_cost(p::Tuple) = abs2(p[1]) + 3abs2(p[2])

# Keep both the scalar reads and the writes of complete records in the
# differentiated code. In particular a pair appended in one call can
# read its shadow through a different address than a single push!.
function resize_records!(x, ops, ::Val{local_copy}) where {local_copy}
    v = local_copy ? copy(x) : x
    a, b = v[1], v[2]
    s = 0.0
    for (op, i) in ops
        if op == 1
            push!(v, a)
        elseif op == 2
            s += resize_cost(pop!(v))
        elseif op == 3
            pushfirst!(v, b)
        elseif op == 4
            s += resize_cost(popfirst!(v))
        elseif op == 5
            insert!(v, i, a)
        elseif op == 6
            s += resize_cost(popat!(v, i))
        elseif op == 7
            n = length(v)
            resize!(v, i)
            for j in (n + 1):i
                v[j] = b
            end
        elseif op == 8
            append!(v, (a, b))
        elseif op == 9
            empty!(v)
        elseif op == 10
            push!(v, a, b)
        else
            pushfirst!(v, a, b)
        end
    end
    for p in v
        s += resize_cost(p)
    end
    return s
end

resize_record(::Type{ComplexF64}, a, b) = complex(a, b)
resize_record(::Type{ResizePoint}, a, b) = ResizePoint(a, b)
resize_record(::Type{<:Tuple}, a, b) = (a, b)

function refill_records!(y::Vector{T}, x) where {T}
    empty!(y)
    for i in eachindex(x)
        first = fieldtype(T, 1) === Int ? i : Float64(i)
        push!(y, resize_record(T, first, 2x[i]))
    end
    return nothing
end

# On Julia 1.10, a shadow gets longer only if its elements hold nothing but floating-point numbers of one type.
resize_longer(T) = VERSION >= v"1.11-" || T in (ComplexF64, Tuple{Float64, Float64})
# The integer of an element that the function added again does not come back there.
resize_seen(v) = VERSION >= v"1.11-" || eltype(v) !== Tuple{Int, Float64} ? v : getfield.(v, 2)

@testset "Two output weights and a spare slot in $T" for T in (ComplexF64, Tuple{Float64, Float64}, ResizePoint, Tuple{Int, Float64})
    x = [0.5, 1.25, 2.0]
    first = fieldtype(T, 1) === Int ? (7, 9) : (0.0, 0.0)
    a = T[resize_record(T, first[1], 1.0), resize_record(T, first[2], 10.0)]
    b = T[resize_record(T, first[1], 7.0), resize_record(T, first[2], 13.0)]
    expected = Enzyme.make_zero(a)
    for seed in (a, b)
        push!(seed, resize_record(T, first[1], 123.0))
        pop!(seed)
    end
    lanes = (zero(x), zero(x))
    autodiff(Reverse, refill_records!, Const, BatchDuplicated(copy(expected), (a, b)), BatchDuplicated(x, lanes))
    @test lanes == ([2, 20, 0], [14, 26, 0])
    @test resize_seen(a[1:2]) == resize_seen(b[1:2]) == resize_seen(expected)
    @test length(a) == length(b) == (resize_longer(T) ? 3 : 2)
end

function record_gradient(x::Vector{T}, ops) where {T}
    # Perturb one floating field at a time. The objective is quadratic.
    h = 0.125
    fields = Matrix{Float64}(undef, 2, length(x))
    for i in eachindex(x), j in 1:2
        a, b = getfield(x[i], 1), getfield(x[i], 2)
        if j == 1 && a isa Int
            continue
        end
        lo, hi = copy(x), copy(x)
        lo[i] = j == 1 ? resize_record(T, a - h, b) : resize_record(T, a, b - h)
        hi[i] = j == 1 ? resize_record(T, a + h, b) : resize_record(T, a, b + h)
        fields[j, i] = (resize_records!(hi, ops, Val(false)) - resize_records!(lo, ops, Val(false))) / (2h)
    end
    return [resize_record(T, fieldtype(T, 1) === Int ? x[i][1] : fields[1, i], fields[2, i]) for i in eachindex(x)]
end

@testset "Storage of $T" for T in (ComplexF64, Tuple{Float64, Float64}, ResizePoint, Tuple{Int, Float64})
    rng = Xoshiro(0x000671df)
    x = T[resize_record(T, fieldtype(T, 1) === Int ? i : Float64(i), 0.25i) for i in 1:3]
    sequences = [fill((op, 2), 8) for op in (1, 5, 8, 10, 11)]
    append!(sequences, [changes(rng, 3, 24) for _ in 1:100])
    if VERSION < v"1.11-" && T === Tuple{Int, Float64}
        # `append!(v, (a, b))` with such elements stops with an `EnzymeNoTypeError` on Julia 1.10, and `push!(v, a, b)` and
        # `pushfirst!(v, a, b)` call it or `prepend!` (Enzyme todo 1kqcgjq). Add the two elements one after the other instead.
        sequences = [[(op in (8, 10) ? 1 : op == 11 ? 3 : op, i) for (op, i) in ops for _ in 1:(op in (8, 10, 11) ? 2 : 1)] for ops in sequences]
    end
    for ops in sequences
        expected = record_gradient(x, ops)
        for local_copy in (false, true)
            v, w = copy(x), copy(x)
            dx, da, db = Enzyme.make_zero(x), Enzyme.make_zero(x), Enzyme.make_zero(x)
            autodiff(Reverse, resize_records!, Active, Duplicated(v, dx), Const(ops), Const(Val(local_copy)))
            autodiff(Reverse, resize_records!, Active, BatchDuplicated(w, (da, db)), Const(ops), Const(Val(local_copy)))
            @test v == w
            for lane in (dx, da, db)
                @test length(lane) == (resize_longer(T) ? max(length(x), length(v)) : length(x))
                @test resize_seen(lane[eachindex(x)]) == resize_seen(expected)
            end
        end
    end
end

function twice!(y, x)
    y .= 2 .* x
    return nothing
end
function EnzymeRules.augmented_primal(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(twice!)}, ::Type{<:Const}, y::Duplicated, x::Duplicated)
    twice!(y.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(twice!)}, ::Type{<:Const}, tape, y::Duplicated, x::Duplicated)
    size(y.val) == size(y.dval) || throw(DimensionMismatch("shadow has wrong length in reverse"))
    x.dval .+= 2 .* y.dval
    fill!(y.dval, 0)
    return (nothing, nothing)
end
function shorten!(y, x)
    pop!(y)
    return twice!(y, x)
end

@testset "A user rule sees a shorter output even with a nonzero third seed" begin
    x, y = [0.6, 1.3], zeros(3)
    dx, dy = zero(x), [1.0, 10.0, 100.0]
    autodiff(Reverse, shorten!, Const, Duplicated(y, dy), Duplicated(x, dx))
    @test dx == [2.0, 20.0]
    @test length(dy) == 3
end
