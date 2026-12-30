using Enzyme, Test

# A loop that reads an object from a field, stores another one there, and still needs the first object in its next
# iteration. The reverse pass must have the shadow of that object from the forward pass: the field of the shadow holds
# another one by then. With several shadows, libEnzyme read the field again and added to the wrong object.

mutable struct MovedArrays
    a::Vector{Float64}
    b::Vector{Float64}
end
mutable struct MovedNumber
    x::Float64
end
mutable struct MovedNumbers
    a::MovedNumber
    b::MovedNumber
end

function turn_arrays(p, n)
    for _ in 1:n
        t = p.a
        p.a = p.b
        p.b = [3.0 * t[1]]
    end
    return p.b[1]
end
function add_arrays(p, n)
    for _ in 1:n
        t = p.a
        p.a = p.b
        p.b = [t[1] + 2.0 * p.b[1]]
    end
    return p.b[1]
end
function turn_and_sum(p, n)
    s = 0.0
    for i in 1:n
        t = p.a
        p.a = p.b
        p.b = t
        s += i * p.a[1]^2
    end
    return s + p.b[1]
end
function turn_numbers(p, n)
    for i in 1:n
        t = p.a
        p.a = p.b
        p.b = isodd(i) ? MovedNumber(3.0 * t.x) : t
    end
    return p.a.x * p.b.x
end
function turn_elements(xs, n)
    for _ in 1:n
        t = xs[1]
        xs[1] = xs[2]
        xs[2] = [t[1] * xs[2][1]]
    end
    return xs[1][1] + 2.0 * xs[2][1]
end

number_slot(v::Vector{Float64}) = v[1]
number_slot(v::MovedNumber) = v.x
moved_arrays(x, y) = MovedArrays([x], [y])
moved_numbers(x, y) = MovedNumbers(MovedNumber(x), MovedNumber(y))
moved_elements(x, y) = [[x], [y]]
parts(p) = (p.a, p.b)
parts(p::Vector) = (p[1], p[2])

function moved_differences(f, make, n)
    h = 1.0e-6
    return [
        (f(make(1.5 + h, 0.5), n) - f(make(1.5 - h, 0.5), n)) / 2h,
        (f(make(1.5, 0.5 + h), n) - f(make(1.5, 0.5 - h), n)) / 2h,
    ]
end

@testset "$f" for (f, make) in (
        (turn_arrays, moved_arrays), (add_arrays, moved_arrays), (turn_and_sum, moved_arrays),
        (turn_numbers, moved_numbers), (turn_elements, moved_elements),
    )
    for n in (1, 3, 4), mode in (Reverse, set_runtime_activity(Reverse))
        want = moved_differences(f, make, n)
        shadow = make(0.0, 0.0)
        originals = parts(shadow)
        autodiff(mode, f, Active, Duplicated(make(1.5, 0.5), shadow), Const(n))
        @test [number_slot(d) for d in originals] ≈ want rtol = 1.0e-6
        for width in (2, 3)
            shadows = ntuple(_ -> make(0.0, 0.0), width)
            lanes = map(parts, shadows)
            autodiff(mode, f, Active, BatchDuplicated(make(1.5, 0.5), shadows), Const(n))
            for lane in lanes
                @test [number_slot(d) for d in lane] ≈ want rtol = 1.0e-6
            end
        end
    end
end
