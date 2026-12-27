using Enzyme, Test

# Before it differentiates a function, libEnzyme moves to the heap each stack slot the
# reverse pass may need, and marks the allocation with the slot's type so that it can move
# the slot back (`enzyme_fromstack`). A split derivative that Enzyme keeps for an outer
# derivative still carried those marks. Enzyme_jll's library records the type by its
# address, which means nothing once the code is read back: with Enzyme 0.13.234
# (Enzyme_jll 0.0.321), Reverse over Reverse of the functions below with runtime activity
# read that address and ended Julia with a segmentation fault. The kept code has no marks
# now (dogfood repair `kept_stack_slot_markers`).

# Each takes a tuple by reference and returns one through memory: stack slots of the caller.
@noinline function kept_slots_cubic(p::NTuple{3, Float64}, t)
    c = p[1] * p[3] * t + p[2]
    return c, 1.0 + c^2
end
@noinline function kept_slots_product(p::NTuple{2, Float64}, t)
    c = p[1] * p[2] * t
    return c, c * p[1]
end

# `_twice` below overwrites their buffer between two calls, so the derivatives of the calls
# run in split mode. Keep the form of these functions: an outer Reverse derivative refuses a
# tape that holds numbers beside pointers ("Mismatched estimated activity type"), which a
# loop of constant length gave.
@noinline function kept_slots_shared(e, ts)
    p = @inbounds (e[1], 2.0 * e[2], e[3])
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_cubic(p, ts[j])
        s += c * v
    end
    return s
end
@noinline function kept_slots_pair(e, ts)
    p = @inbounds (e[1], e[2])
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_product(p, ts[j])
        s += c + v
    end
    return s
end
@noinline function kept_slots_each_step(e, ts)
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_cubic((e[1] * ts[j], e[2], e[3]), ts[j])
        s += c * v
    end
    return s
end
for name in (:kept_slots_shared, :kept_slots_pair, :kept_slots_each_step)
    @eval function $(Symbol(name, :_twice))(x, ts)
        e = zeros(3)
        @inbounds for i in 1:3
            e[i] = x[i]
        end
        s = $name(e, ts)
        @inbounds for i in 1:3
            e[i] = x[3 + i]
        end
        return s + $name(e, ts)
    end
end

const KEPT_SLOTS_MODE = set_runtime_activity(Reverse)

function kept_slots_directional(f::F, x, v, ts) where {F}
    g = zero(x)
    autodiff(KEPT_SLOTS_MODE, Const(f), Active, Duplicated(x, g), Const(ts))
    return sum(g .* v)
end

function kept_slots_differences(f::F, x, v, ts, h) where {F}
    d = zero(x)
    for i in eachindex(x)
        up = copy(x)
        down = copy(x)
        up[i] += h
        down[i] -= h
        d[i] = (kept_slots_directional(f, up, v, ts) - kept_slots_directional(f, down, v, ts)) / 2h
    end
    return d
end

@testset "Reverse over Reverse through a split derivative with stack slots" begin
    x = [0.4, 0.5, -0.6, -0.2, 0.3, 0.7]
    v = [1.0, 0.2, 0.5, 1.0, -0.3, -0.5]
    ts = [0.5, 1.0, 1.5]
    @testset "$f" for f in (
            kept_slots_shared_twice, kept_slots_pair_twice, kept_slots_each_step_twice,
        )
        hv = zero(x)
        autodiff(
            KEPT_SLOTS_MODE, Const(kept_slots_directional), Active, Const(f),
            Duplicated(x, hv), Const(v), Const(ts),
        )
        @test hv ≈ kept_slots_differences(f, x, v, ts, 1.0e-5) rtol = 1.0e-6
    end
end
