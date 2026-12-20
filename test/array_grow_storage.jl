using Enzyme, Test

# Before Julia 1.11, push! and append! grow a Vector through the runtime's
# array_grow_end, which moves it to new storage once its capacity runs out. The
# reverse code of what ran before the grow (the copy that made `x[1:k]`, a
# load of `v[1]`) addresses the shadow's old storage, and what ran after it the
# new one, so the reverse of the grow must hand the retained elements' adjoints
# back to the old storage. Without that, only the pushed values' gradients
# arrived. The same programs run on every Julia version. On Julia 1.11 and later,
# where a vector's storage is a `Memory`, some of them are still wrong and are
# marked broken there: a batched grow that reallocates (Enzyme todo 1t9iw45), a
# `Duplicated` vector argument grown inside the function or split mode through
# `sizehint!` (Enzyme todo 04amh9j), and a push! onto a vector read from a union
# or `Any` slot (Enzyme todo 1amzity).
const GROWN_MEMORY_BROKEN = VERSION >= v"1.11-"

push_static(x) = (v = x[1:3]; push!(v, v[1]); sum(abs2, v))
push_runtime(x, k) = (v = x[1:k]; push!(v, v[1]); sum(abs2, v))
append_alias(x, k) = (v = x[1:k]; append!(v, v...); sum(abs2, v))
append_copy(x, k) = (v = x[1:k]; w = copy(v); append!(v, w...); sum(abs2, v))
append_tuple(x, k) = (v = x[1:k]; append!(v, (v[1], v[2], v[3])); sum(abs2, v))
function push_loop(x, k)
    v = x[1:k]
    for i in 1:k
        push!(v, v[i])
    end
    return sum(abs2, v)
end
push_splat(x, k) = (v = x[1:k]; w = copy(v); push!(v, w...); sum(abs2, v))
push_copy_self(x) = (v = copy(x); push!(v, v[1]); sum(abs2, v))
# Relocates the shadow twice: 3 -> 8 -> 41 elements of capacity.
function push_many(x)
    v = x[1:3]
    for i in 1:20
        push!(v, v[mod1(i, 3)])
    end
    return sum(abs2, v)
end

# Each case with the factor of x it multiplies into each gradient entry.
const GROW_CASES = (
    (push_static, (), [4, 2, 2, 0, 0]),
    (push_runtime, (3,), [4, 2, 2, 0, 0]),
    (append_alias, (3,), [4, 4, 4, 0, 0]),
    (append_copy, (3,), [4, 4, 4, 0, 0]),
    (append_tuple, (3,), [4, 4, 4, 0, 0]),
    (push_loop, (3,), [4, 4, 4, 0, 0]),
    (push_splat, (3,), [4, 4, 4, 0, 0]),
    (push_copy_self, (), [4, 2, 2, 2, 2]),
    (push_many, (), [16, 16, 14, 0, 0]),
)

@testset "Reverse keeps the adjoints of a grown vector's elements" begin
    for T in (Float32, Float64), mode in (Reverse, set_runtime_activity(Reverse))
        original = T[0.5, 1.25, 2, -1, 3]
        for (f, extra, factor) in GROW_CASES
            x = copy(original)
            dx = fill(T(17), length(x))
            autodiff(mode, f, Active, Duplicated(x, dx), map(Const, extra)...)
            @test x == original
            @test dx ≈ T(17) .+ factor .* original

            x = copy(original)
            dx1 = fill(T(17), length(x))
            dx2 = fill(T(-3), length(x))
            autodiff(mode, f, Active, BatchDuplicated(x, (dx1, dx2)), map(Const, extra)...)
            if GROWN_MEMORY_BROKEN && f === push_many
                @test_broken dx1 ≈ T(17) .+ factor .* original
                @test_broken dx2 ≈ T(-3) .+ factor .* original
            else
                @test dx1 ≈ T(17) .+ factor .* original
                @test dx2 ≈ T(-3) .+ factor .* original
            end
        end
    end
end

# Above 16 KiB a vector is born on storage the runtime mallocs, which it
# reallocates (and so frees) in place on a grow.
push_large(x) = (v = x[1:3000]; push!(v, v[1]); sum(abs2, v))

@testset "Reverse through a grown malloc'd vector" begin
    original = collect(range(0.5, 2.0; length = 3000))
    x = copy(original)
    dx = zero(x)
    autodiff(Reverse, push_large, Active, Duplicated(x, dx))
    expected = 2 .* original
    expected[1] += 2 * original[1]
    @test dx ≈ expected
end

function grow_argument!(v)
    for i in 1:6
        push!(v, v[i])
    end
    return sum(abs2, v)
end

# A vector built by push! sits in a GC buffer with room for 8 elements.
function gc_buffer_vector(values)
    v = eltype(values)[]
    for value in values
        push!(v, value)
    end
    return v
end

@testset "A grown argument's shadow returns to its storage" begin
    values = [0.5, 1.25, 2.0]
    v = gc_buffer_vector(values)
    dv = gc_buffer_vector(fill(17.0, 3))
    storage = pointer(dv)
    autodiff(Reverse, grow_argument!, Active, Duplicated(v, dv))
    @test v == repeat(values, 3)
    @test dv[1:3] ≈ 17 .+ 6 .* values broken = GROWN_MEMORY_BROKEN
    @static if VERSION < v"1.11-"
        @test pointer(dv) == storage
    end

    # The storage outlives a collection between the passes, and holds the
    # adjoints after the reverse pass put the shadow back on it.
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(grow_argument!)}, Active, Duplicated{Vector{Float64}}
    )
    v = gc_buffer_vector(values)
    dv = gc_buffer_vector(fill(17.0, 3))
    storage = pointer(dv)
    tape, result, _ = forward(Const(grow_argument!), Duplicated(v, dv))
    @test result ≈ 3 * sum(abs2, values)
    GC.gc(true)
    reverse(Const(grow_argument!), Duplicated(v, dv), 1.0, tape)
    tape = nothing
    for _ in 1:3
        GC.gc(true)
        garbage = [fill(-1.0, 3) for _ in 1:10_000]
    end
    @test dv[1:3] ≈ 17 .+ 6 .* values broken = GROWN_MEMORY_BROKEN
    @static if VERSION < v"1.11-"
        @test pointer(dv) == storage
    end
end

# Before Julia 1.11 sizehint! can move a vector to new storage, growing or shrinking its
# buffer. Each of these reads v[1] and v[2] before the hint.
hint_grow!(v) = (a = v[1] * v[2]; sizehint!(v, 100); a + sum(abs2, v))
hint_shrink!(v) = (a = v[1] * v[2]; sizehint!(v, 3); a + sum(abs2, v))
hint_push!(v) = (a = v[1] * v[2]; sizehint!(v, 100); push!(v, v[1]); a + sum(abs2, v))
hint_range(x) = (v = x[1:3]; sizehint!(v, 100); sum(abs2, v))
roomy_vector(values) = sizehint!(gc_buffer_vector(values), 1000)

@testset "sizehint! keeps the adjoints of what was read before it" begin
    values = [0.5, 1.25, 2.0]
    gradient = [values[2] + 2values[1], values[1] + 2values[2], 2values[3]]
    pushed = gradient .+ [2values[1], 0, 0]
    cases = (
        (hint_grow!, gc_buffer_vector, gradient),
        (hint_grow!, copy, gradient),
        (hint_shrink!, roomy_vector, gradient),
        (hint_push!, gc_buffer_vector, pushed),
    )
    for (f, make, expected) in cases
        v = make(values)
        dv = make(fill(17.0, 3))
        autodiff(Reverse, f, Active, Duplicated(v, dv))
        @test dv ≈ 17 .+ expected

        forward, reverse = autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}
        )
        v = make(values)
        dv = make(fill(17.0, 3))
        tape, _, _ = forward(Const(f), Duplicated(v, dv))
        GC.gc(true)
        reverse(Const(f), Duplicated(v, dv), 1.0, tape)
        @test dv ≈ 17 .+ expected broken = GROWN_MEMORY_BROKEN
    end

    x = [0.5, 1.25, 2.0, -1.0]
    dx = zero(x)
    autodiff(Reverse, hint_range, Active, Duplicated(x, dx))
    @test dx ≈ [2x[1], 2x[2], 2x[3], 0]
end

function grow_either!(x, c, flag)
    v = flag ? x : c
    push!(v, v[1])
    return sum(abs2, v)
end

# Under runtime activity a constant vector is its own shadow: the primal's
# grow is the only one, and nothing moves it.
@testset "Runtime activity grows a constant vector once" begin
    x = [0.5, 1.25, 2.0]
    dx = fill(17.0, 3)
    c = [3.0, 4.0, 5.0]
    autodiff(set_runtime_activity(Reverse), grow_either!, Active, Duplicated(x, dx), Const(c), Const(false))
    @test c == [3.0, 4.0, 5.0, 3.0]
    @test dx == fill(17.0, 3)

    autodiff(set_runtime_activity(Reverse), grow_either!, Active, Duplicated(x, dx), Const(c), Const(true))
    @test x == [0.5, 1.25, 2.0, 0.5]
    @test dx[1:3] ≈ [17 + 4 * 0.5, 17 + 2 * 1.25, 17 + 2 * 2.0] broken = GROWN_MEMORY_BROKEN
end

# A grow of a vector in a loop compiles to a derivative that neither dispatches nor boxes at
# run time for the grow (`grown_shadow_relocation` in src/rules/llvmrules.jl). A vector whose
# elements are not bits never moves to new storage there, so its grow calls nothing more; one of
# bits elements calls the grow-storage helpers compiled for its type. ReactiveKernels refuses a
# derivative that dispatches or boxes (`type_stability = :error`).
function group_arrays(tables)
    groups = eltype(tables)[]
    for t in tables
        push!(groups, t)
    end
    s = zero(eltype(eltype(tables)))
    for g in groups
        s += sum(abs2, g)
    end
    return s
end
function push_squares(x)
    v = eltype(x)[]
    for xi in x
        push!(v, xi * xi)
    end
    return sum(v)
end

# What the derivatives `f()` used dispatch or box at run time, off the error paths.
function unstable_findings(f)
    report = Enzyme.derivative_report(f)
    return [
        finding for d in report.derivatives for finding in something(d.findings, [])
            if !finding.throw_only && finding.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box)
    ]
end

@testset "A grow in a loop dispatches nothing at run time" begin
    for T in (Float32, Float64)
        # On Julia 1.13 the Reverse of `group_arrays` segfaults in its `sum(abs2, g)`
        # (Enzyme todo 1qyn0uu), so it runs before 1.13 only.
        @static if VERSION < v"1.13-"
            tables = [T[1, 2], T[3], T[0.5, -1, 2]]
            dtables = map(zero, tables)
            found = unstable_findings() do
                autodiff(Reverse, group_arrays, Active, Duplicated(tables, dtables))
            end
            @test dtables ≈ map(t -> 2 .* t, tables)
            @test isempty(found)

            dt1, dt2 = map(zero, tables), map(zero, tables)
            autodiff(Reverse, group_arrays, Active, BatchDuplicated(tables, (dt1, dt2)))
            @test dt1 ≈ map(t -> 2 .* t, tables)
            @test dt2 ≈ map(t -> 2 .* t, tables)
        end

        x = T[0.5, 1.25, 2, -1, 3]
        dx = zero(x)
        found = unstable_findings() do
            autodiff(Reverse, push_squares, Active, Duplicated(x, dx))
        end
        @test dx ≈ 2 .* x
        @test isempty(found)

        dx1, dx2 = zero(x), zero(x)
        found = unstable_findings() do
            autodiff(Reverse, push_squares, Active, BatchDuplicated(x, (dx1, dx2)))
        end
        # A batched grow that reallocates loses adjoints on 1.11+ (see the top of the file).
        @test dx1 ≈ 2 .* x broken = GROWN_MEMORY_BROKEN
        @test dx2 ≈ 2 .* x broken = GROWN_MEMORY_BROKEN
        @test isempty(found)
    end
end

# The same for a vector read from a place that can hold other types too, such as a buffer that
# starts as `nothing`, where the code that grows it has checked its type. Only a vector grows,
# so the grow takes the vector type from the place's type; where more than one is left, or the
# place says nothing, it calls the helpers compiled for any vector. Each vector is read before
# it grows, so its first elements' adjoints must come back with its storage.
function grow_slots(::Type{V}, x, slots) where {V}
    s = zero(eltype(x))
    for slot in slots
        v = slot[]
        v isa V || continue
        s += sum(abs2, v)
        resize!(v, length(x))
        for i in eachindex(x)
            @inbounds v[i] = 2 * x[i]
        end
        s += sum(abs2, v)
    end
    return s
end
# Vectors whose elements are pointers, which a grow never moves away.
function grow_nested_slots(x, slots)
    s = zero(eltype(x))
    for slot in slots
        v = slot[]
        v === nothing && continue
        push!(v, x)
        s += sum(abs2, v[end])
    end
    return s
end
slots_of(::Type{S}, values) where {S} = [Base.RefValue{S}(copy(v)) for v in values]

@static if VERSION < v"1.11-"
    @testset "A grow of a vector read from a $S dispatches nothing at run time" for S in (
            Vector{Float64}, Union{Nothing, Vector{Float64}}, Union{Missing, Nothing, Vector{Float64}},
            AbstractVector{Float64}, Union{Vector{Float32}, Vector{Float64}}, Vector, Any,
        )
        V = Vector{Float64}
        x = [0.5, 1.25, 2, -1, 3]
        values = [[0.25, -2.0], [1.5], [3.0, 0.5, -0.75]]

        slots, dslots = slots_of(S, values), slots_of(S, map(zero, values))
        dx = zero(x)
        found = unstable_findings() do
            autodiff(Reverse, grow_slots, Active, Const(V), Duplicated(x, dx), Duplicated(slots, dslots))
        end
        @test dx ≈ 24 .* x
        @test map(getindex, dslots) ≈ 2 .* values
        @test isempty(found)

        slots = slots_of(S, values)
        dslots1, dslots2 = slots_of(S, map(zero, values)), slots_of(S, map(zero, values))
        dx1, dx2 = zero(x), zero(x)
        found = unstable_findings() do
            autodiff(
                Reverse, grow_slots, Active, Const(V), BatchDuplicated(x, (dx1, dx2)),
                BatchDuplicated(slots, (dslots1, dslots2)),
            )
        end
        @test dx1 ≈ 24 .* x
        @test dx2 ≈ 24 .* x
        @test map(getindex, dslots1) ≈ 2 .* values
        @test map(getindex, dslots2) ≈ 2 .* values
        @test isempty(found)
    end

    @testset "A grow of a vector of vectors read from a union dispatches nothing at run time" begin
        S = Union{Nothing, Vector{Vector{Float64}}}
        x = [0.5, 1.25, 2, -1, 3]
        dx = zero(x)
        slots, dslots = slots_of(S, [[[1.0]], [[2.0]]]), slots_of(S, [[[0.0]], [[0.0]]])
        found = unstable_findings() do
            autodiff(Reverse, grow_nested_slots, Active, Duplicated(x, dx), Duplicated(slots, dslots))
        end
        @test dx ≈ 4 .* x
        @test isempty(found)
    end
end

# Forward over Reverse (a Hessian-vector product) through a grown vector. The outer Forward
# derivative gives each shadow vector a tangent vector of its own, which has to move away and
# come back with the shadow (Enzyme todo 1rw6fpu). The split cases grow inside a call whose
# result is used afterwards, which Reverse differentiates in split mode: there the reverse pass
# reaches the storage the shadow had before the grow through an address kept on the tape.
@noinline grown_static(x) = (v = x[1:3]; push!(v, v[1]); v)
push_static_split(x) = sum(abs2, grown_static(x))
@noinline function grown_many(x)
    v = x[1:3]
    for i in 1:20
        push!(v, v[mod1(i, 3)])
    end
    return v
end
push_many_split(x) = sum(abs2, grown_many(x))
@noinline slot_of(::Type{S}, v) where {S} = Base.RefValue{S}(v)
function push_slot(x, ::Type{S}) where {S}
    v = slot_of(S, x[1:3])[]
    v isa Vector{Float64} || return 0.0
    push!(v, v[1])
    return sum(abs2, v)
end

function reverse_gradient(f, x, extra...)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx), map(Const, extra)...)
    return dx
end

# Each case is quadratic in x, so its Hessian is the diagonal of its factor.
const HVP_CASES = (
    (push_static, (), [4, 2, 2, 0, 0]),
    (push_runtime, (3,), [4, 2, 2, 0, 0]),
    (push_loop, (3,), [4, 4, 4, 0, 0]),
    (push_many, (), [16, 16, 14, 0, 0]),
    (push_squares, (), [2, 2, 2, 2, 2]),
    (push_static_split, (), [4, 2, 2, 0, 0]),
    (push_many_split, (), [16, 16, 14, 0, 0]),
    (push_slot, (Union{Nothing, Vector{Float64}},), [4, 2, 2, 0, 0]),
    (push_slot, (Any,), [4, 2, 2, 0, 0]),
)

@testset "Forward over Reverse through a grown vector" begin
    x = [0.5, 1.25, 2, -1, 3]
    v = [1.0, -0.5, 0.25, 2, 0.75]
    w = [0.3, 0.7, -1.1, 0.4, -2]
    for (f, extra, factor) in HVP_CASES
        broken = GROWN_MEMORY_BROKEN && f === push_slot
        hv = autodiff(Forward, Const(reverse_gradient), Const(f), Duplicated(copy(x), v), map(Const, extra)...)[1]
        @test hv ≈ factor .* v broken = broken
        hvs = autodiff(Forward, Const(reverse_gradient), Const(f), BatchDuplicated(copy(x), (v, w)), map(Const, extra)...)[1]
        @test hvs[1] ≈ factor .* v broken = broken
        @test hvs[2] ≈ factor .* w broken = broken
    end
end
