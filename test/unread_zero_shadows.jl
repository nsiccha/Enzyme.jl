using Enzyme, LinearAlgebra, Test
import Enzyme: EnzymeRules

# Where a loop starts from a `Const` array and goes on with `Duplicated` buffers, the array has a
# zero shadow. Reverse only adds to that shadow if the function only reads the array, so
# the derivative takes one that an earlier call left, whatever it holds (repair `unread_zero_shadows`).

const UZS = Enzyme.Compiler

# Forget the arrays that are kept, or overwrite them, so that a derivative that read one would show it.
uzs_reset!() = UZS.reset_unread_shadows!()
uzs_kept() = Any[
    x isa WeakRef ? x.value : x for kept in UZS.UNREAD_SHADOWS for x in kept.arrays if x !== nothing
]
function uzs_poison!()
    for x in uzs_kept()
        x === nothing || fill!(x, NaN)
    end
    return nothing
end

function uzs_loop(x, initial, a, b, steps)
    state = initial
    for k in 1:steps
        out = isodd(k) ? a : b
        for i in eachindex(state, x, out)
            out[i] = 0.5 * state[i] + x[i]
        end
        state = out
    end
    return sum(state)
end

struct UZSRecord{A, B}
    state::A
    out::B
    scale::Float64
end
@noinline function uzs_record_step!(r::UZSRecord, x)
    for i in eachindex(r.state, x, r.out)
        r.out[i] = r.scale * r.state[i] + x[i]
    end
    return nothing
end
function uzs_records(x, initial, a, b, steps)
    state = initial
    for k in 1:steps
        out = isodd(k) ? a : b
        uzs_record_step!(UZSRecord(state, out, 0.5), x)
        state = out
    end
    return sum(state)
end

function uzs_gradient!(f::F, dx, start::S, a, b, steps) where {F, S}
    fill!(dx.dval, 0)
    fill!(a.dval, 0)
    fill!(b.dval, 0)
    return autodiff(ReverseWithPrimal, f, Active, dx, start, a, b, Const(steps))[2]
end

function uzs_arguments(n, ::Type{T} = Float64) where {T}
    x = T[i / 8 for i in 1:n]
    return Duplicated(x, zero(x)), fill(T(-0.5), n), Duplicated(zero(x), zero(x)), Duplicated(zero(x), zero(x))
end

# Every argument has a type parameter: a call that is not specialized allocates by itself.
function uzs_bytes(f::F, dx::X, start::S, a::A, b::B, steps::Int) where {F, X, S, A, B}
    bytes = typemax(Int)
    for _ in 1:4
        bytes = min(bytes, @allocated uzs_gradient!(f, dx, start, a, b, steps))
    end
    return bytes
end

@testset "A loop from a Const array: $f, $T" for f in (uzs_loop, uzs_records), T in (Float64, Float32)
    for n in (2, 33), steps in (0, 1, 2, 7)
        dx, seed, a, b = uzs_arguments(n, T)
        power = 0.5^steps
        for poisoned in (false, true)
            poisoned && uzs_poison!()
            @test uzs_gradient!(f, dx, Const(seed), a, b, steps) ≈ power * sum(seed) + 2 * (1 - power) * sum(dx.val)
            @test dx.dval ≈ fill(2 * (1 - power), n)
            @test seed == fill(T(-0.5), n)
        end
        @test uzs_bytes(f, dx, Duplicated(copy(seed), zero(seed)), a, b, steps) == 0
        @test uzs_bytes(f, dx, Const(seed), a, b, steps) == 0
    end
end

# Other ways to read the array, each with a function that writes `out`.
uzs_broadcast!(out, state, x) = (out .= 0.5 .* state .+ x; nothing)
uzs_product!(out, state, x) = (mul!(out, UZS_MATRIX, state); out .+= x; nothing)
uzs_copy!(out, state, x) = (copyto!(out, state); out .= 0.5 .* out .+ x; nothing)
uzs_new_copy!(out, state, x) = (y = copy(state); out .= 0.5 .* y .+ x; nothing)
uzs_dot!(out, state, x) = (s = dot(state, x); out .= s .+ x; nothing)
uzs_view!(out, state, x) = (y = view(state, 1:length(x)); out .= 0.5 .* y .+ x; nothing)
uzs_matrix!(out, state, x) = (y = reshape(state, :, 1); out .= 0.5 .* view(y, :, 1) .+ x; nothing)
@noinline uzs_called!(out, state, x) = uzs_broadcast!(out, state, x)
const UZS_MATRIX = [0.5 0.25 0.0; 0.0 0.5 0.25; 0.25 0.0 0.5]

function uzs_steps(step!::F, x, initial, a, b, steps) where {F}
    state = initial
    for k in 1:steps
        out = isodd(k) ? a : b
        step!(out, state, x)
        state = out
    end
    return sum(abs2, state)
end

@testset "The array is read by $step!" for step! in (
        uzs_broadcast!, uzs_product!, uzs_copy!, uzs_new_copy!, uzs_dot!, uzs_view!, uzs_matrix!, uzs_called!,
    )
    f(x, initial, a, b, steps) = uzs_steps(step!, x, initial, a, b, steps)
    dx, seed, a, b = uzs_arguments(3)
    for T in (Float64, ComplexF64), steps in (0, 1, 4)
        start = T.(seed)
        T <: Complex && step! !== uzs_broadcast! && continue
        a1, b1 = Duplicated(T.(a.val), T.(a.dval)), Duplicated(T.(b.val), T.(b.dval))
        # With a shadow of its own for the array, nothing is kept.
        value = uzs_gradient!(f, dx, Duplicated(start, zero(start)), a1, b1, steps)
        expected = copy(dx.dval)
        for _ in 1:2
            uzs_poison!()
            @test uzs_gradient!(f, dx, Const(start), a1, b1, steps) == value
            @test dx.dval == expected
            @test start == T.(seed)
        end
    end
end

@testset "Kept arrays" begin
    uzs_reset!()
    dx, seed, a, b = uzs_arguments(5)
    uzs_gradient!(uzs_loop, dx, Const(seed), a, b, 3)
    kept = only(uzs_kept())
    @test size(kept) == size(seed)
    @test kept !== seed
    # A call with another array of that size uses it again, one of another size does not.
    uzs_gradient!(uzs_loop, dx, Const(copy(seed)), a, b, 3)
    @test only(uzs_kept()) === kept
    others = uzs_arguments(6)
    uzs_gradient!(uzs_loop, others[1], Const(others[2]), others[3], others[4], 3)
    @test length(uzs_kept()) == 2

    # No more than a few arrays are kept, and a large one only until the GC needs the memory.
    for n in 1:100
        UZS.unread_shadow(zeros(n))
    end
    @test length(uzs_kept()) <= UZS.UNREAD_SHADOW_ARRAYS * length(UZS.UNREAD_SHADOWS)
    uzs_reset!()
    UZS.unread_shadow(zeros(100_000))
    @test count(x -> x isa WeakRef, reduce(vcat, [kept.arrays for kept in UZS.UNREAD_SHADOWS])) == 1
    uzs_reset!()
end

# Not these: the shadow has to be zero, or a new array.

# The function writes into the array that it started from.
function uzs_swaps(x, a, b, steps)
    state, out = a, b
    for _ in 1:steps
        for i in eachindex(state, x, out)
            out[i] = 0.5 * state[i] + x[i]
        end
        state, out = out, state
    end
    return sum(state)
end

# A custom rule gets the shadow and may read it.
uzs_ruled(v) = sum(v)
const UZS_SHADOW_SUM = Ref(0.0)
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(uzs_ruled)}, ::Type{<:Active}, v::Duplicated,
    )
    UZS_SHADOW_SUM[] = sum(abs, v.dval)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? sum(v.val) : nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(uzs_ruled)}, dret::Active, _, v::Duplicated,
    )
    v.dval .+= dret.val
    return (nothing,)
end
uzs_calls_rule(x, c, e) = uzs_ruled(e ? c : x)

# The function hands the array to its caller.
function uzs_escapes(x, c, e, box)
    v = e ? c : x
    box[] = v
    return sum(abs2, v)
end

@testset "Shadows that have to be zero" begin
    dx, seed, a, _ = uzs_arguments(4)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
        Reverse, uzs_swaps, Active, dx, Const(copy(seed)), a, Const(3),
    )

    uzs_reset!()
    for e in (true, false)
        x = [1.0, 2.0]
        d = zero(x)
        c = [3.0, 4.0]
        for _ in 1:3
            uzs_poison!()
            fill!(d, 0)
            autodiff(Reverse, uzs_calls_rule, Active, Duplicated(x, d), Const(c), Const(e))
            @test UZS_SHADOW_SUM[] == 0
            @test d == (e ? [0.0, 0.0] : [1.0, 1.0])
        end

        box, dbox = Ref(x), Ref(d)
        for _ in 1:3
            uzs_poison!()
            fill!(d, 0)
            dbox[] = d
            autodiff(Reverse, uzs_escapes, Active, Duplicated(x, d), Const(c), Const(e), Duplicated(box, dbox))
            @test d == (e ? [0.0, 0.0] : 2 .* x)
            @test box[] === (e ? c : x)
            # The shadow the caller gets has this call's derivative, and nothing from another call.
            @test dbox[] == 2 .* (e ? c : x)
        end
    end
    @test isempty(uzs_kept())

    # Forward reads the shadow of the array.
    x, c = [1.0, 2.0], [3.0, 4.0]
    pick(x, c, e) = sum(abs2, e ? c : x)
    for _ in 1:2
        uzs_poison!()
        @test autodiff(Forward, pick, Duplicated(x, [1.0, 0.0]), Const(c), Const(true))[1] == 0
        @test autodiff(Forward, pick, Duplicated(x, [1.0, 0.0]), Const(c), Const(false))[1] == 2
    end
end

@testset "Several gradients at once" begin
    function gradients(n)
        dx, seed, a, b = uzs_arguments(n)
        for _ in 1:50
            uzs_gradient!(uzs_loop, dx, Const(seed), a, b, 7)
            all(≈(2 * (1 - 0.5^7)), dx.dval) || return false
            yield()
        end
        return true
    end
    @test all(fetch, [Threads.@spawn(gradients(n)) for n in (3, 3, 3, 9)])
end

@testset "Two derivatives at once" begin
    dx, seed, a, b = uzs_arguments(3)
    batch(d) = BatchDuplicated(d.val, (zero(d.val), zero(d.val)))
    bx, ba, bb = batch(dx), batch(a), batch(b)
    for _ in 1:3
        uzs_poison!()
        foreach(d -> foreach(v -> fill!(v, 0), d.dval), (bx, ba, bb))
        autodiff(Reverse, uzs_loop, Active, bx, Const(seed), ba, bb, Const(2))
        @test all(d -> d ≈ fill(1.5, 3), bx.dval)
    end
end
