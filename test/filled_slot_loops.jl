using Enzyme, Test

# A loop over a `Dict` has an inner loop that looks for the next filled slot. Reverse computes the arrays that the
# previous iteration found again, and libEnzyme lost the slot that belongs to an array's shadow. It then stopped
# with "undef value upon lcssa", which ended the whole process.

mutable struct SlotHolder
    a::Vector{Float64}
end

function squares_by_key(d)
    r = 0.0
    for (k, v) in d
        r += k * v[1]^2
    end
    return r
end
function neighbours(d)
    r = 0.0
    p = d[1]
    for (k, v) in d
        r += k * v[1] * p[2]
        p = v
    end
    return r
end
function two_neighbours(d)
    r = 0.0
    p = d[1]
    q = d[2]
    for (k, v) in d
        r += k * v[1] * p[2] * q[1]
        q = p
        p = v
    end
    return r
end
function overwrites_values(d)
    r = 0.0
    for (k, v) in d
        r += k * v[1]^2
        v[1] = v[2]
        r += v[1]
    end
    return r
end
function branches_by_value(d)
    r = 0.0
    for (k, v) in d
        if v[1] > 1.0
            r += sin(v[1])
        else
            r += k * v[2]
        end
    end
    return r
end
function all_elements(d)
    r = 0.0
    for (k, v) in d, i in eachindex(v)
        r += k * v[i]^2
    end
    return r
end
function all_pairs(d)
    r = 0.0
    for (k, v) in d, (l, w) in d
        r += k * l * v[1] * w[2]
    end
    return r
end

# The same loop without a `Dict`
function next_set(mask, i)
    i += 1
    while i <= length(mask) && !mask[i]
        i += 1
    end
    return i
end
function masked_squares(xs, mask)
    r = 0.0
    k = 1
    i = next_set(mask, 0)
    i > length(xs) && return r
    v = xs[i]
    while true
        r += k * v[1]^2
        k += 1
        i = next_set(mask, i)
        i > length(xs) && break
        v = xs[i]
    end
    return r
end
function masked_holders(xs, mask)
    r = 0.0
    h = SlotHolder(xs[1])
    i = next_set(mask, 0)
    while i <= length(xs)
        r += i * h.a[1] * h.a[2]
        h = SlotHolder(xs[i])
        i = next_set(mask, i)
    end
    return r + h.a[1]
end

slot_vectors(z) = [z[(2i - 1):(2i)] for i in 1:(length(z) ÷ 2)]
slot_dict(z) = Dict(zip(1:(length(z) ÷ 2), slot_vectors(z)))
function central_difference(g, z, i)
    h = 1.0e-6
    above = copy(z)
    below = copy(z)
    above[i] += h
    below[i] -= h
    return (g(above) - g(below)) / 2h
end

const SLOT_NUMBERS = [0.6, 1.1, 1.7, 0.4, 0.9, 2.1, 1.3, 0.8, 0.5, 1.9]
const SLOT_MASK = Bool[0, 1, 0, 0, 1]

@testset "loops over filled slots, $mode" for mode in (Reverse, set_runtime_activity(Reverse))
    @testset "$f" for f in (
            squares_by_key, neighbours, two_neighbours, overwrites_values, branches_by_value, all_elements, all_pairs,
        )
        d = slot_dict(SLOT_NUMBERS)
        dd = Enzyme.make_zero(d)
        autodiff(mode, f, Active, Duplicated(d, dd))
        got = reduce(vcat, [dd[k] for k in 1:length(dd)])
        @test got ≈ [central_difference(f ∘ slot_dict, SLOT_NUMBERS, i) for i in eachindex(SLOT_NUMBERS)] rtol = 1.0e-6
    end
    @testset "$f" for f in (masked_squares, masked_holders)
        dxs = [zeros(2) for _ in SLOT_MASK]
        autodiff(mode, f, Active, Duplicated(slot_vectors(SLOT_NUMBERS), dxs), Const(SLOT_MASK))
        g = z -> f(slot_vectors(z), SLOT_MASK)
        @test reduce(vcat, dxs) ≈ [central_difference(g, SLOT_NUMBERS, i) for i in eachindex(SLOT_NUMBERS)] rtol = 1.0e-6
    end
end
