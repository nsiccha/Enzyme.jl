using Enzyme, Test

# Values that a function saves for its reverse pass in branches that exclude
# each other share a slot of its tape, and the slots after it move up. What the
# augmented pass notes about the slots of its loop caches must move with them
# (`shared_tape_slots`): whether the caller owns the memory, and where in a
# packed group a cache is. Otherwise the reverse pass freed its caller's memory
# (`free(): invalid size`) or read one cache as another, a wrong derivative.
# Both functions first save a number that one of two branches overwrites, with no
# bounds check, whose blocks would put the shared slot after those of the loop.

@noinline function slot_gather!(p, x, indices, first, n, square)
    @inbounds if square
        p[1] = p[1] * p[1]
    else
        p[2] = p[2] * p[2] * p[2]
    end
    total = 0.0
    @inbounds for i in first:(first + n - 1)
        total += x[indices[i]]^2
        indices[i] = 1
    end
    return total
end

function slot_gathers!(p, x, indices, n, calls)
    total = 0.0
    for call in 1:calls
        total += slot_gather!(p, x, indices, (call - 1) * n + 1, n, isodd(call))
    end
    return total + p[1] + p[2]
end

@noinline function slot_rows!(p, x, y, lengths, square)
    @inbounds if square
        p[1] = p[1] * p[1]
    else
        p[2] = p[2] * p[2] * p[2]
    end
    total = 0.0
    @inbounds for len in lengths
        for j in 1:len
            z = x[j] * y[j]
            x[j] = z
            y[j] = z
            total += z
        end
    end
    return total + p[1] + p[2]
end

# A call in a loop is differentiated in two passes with a tape between them.
function slot_rows_calls!(ps, xs, ys, lengths, square)
    total = 0.0
    for i in eachindex(ps)
        total += slot_rows!(ps[i], xs[i], ys[i], lengths, square)
    end
    return total
end

# Element 1 is in three rows and element 2 in two: with z = x * y they add
# z + z^2 + z^4 and z + z^2.
const SLOT_ROWS = [2, 0, 1, 2]
slot_rows_gradient(square) =
    (square ? [4.0, 1.0] : [1.0, 12.0], [5 * 4021.0, 7 * 43.0], [2 * 4021.0, 3 * 43.0])

function slot_rows_split!(dp, dx, dy, square)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(slot_rows!)}, Active,
        Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}},
        Const{Vector{Int}}, Const{Bool}
    )
    args = (
        Const(slot_rows!), Duplicated([2.0, 2.0], dp), Duplicated([2.0, 3.0], dx),
        Duplicated([5.0, 7.0], dy), Const(SLOT_ROWS), Const(square),
    )
    tape, _, _ = forward(args...)
    reverse(args..., 1.0, tape)
    return (dp, dx, dy)
end

@testset "Loop caches after a shared tape slot" begin
    @testset "Memory of the caller" begin
        dp = zeros(2); dx = zeros(4)
        indices = [1, 3, 2, 3, 3, 4, 1, 2, 4]
        autodiff(
            Reverse, slot_gathers!, Active, Duplicated([1.0, 1.0], dp),
            Duplicated([1.0, 2.0, 3.0, 4.0], dx), Const(indices), Const(3), Const(3)
        )
        @test dp == [4.0, 3.0]
        @test dx == [4.0, 8.0, 18.0, 16.0]
    end
    @testset "Fields of a packed group, square = $square" for square in (true, false)
        dp = [zeros(2) for _ in 1:2]; dx = deepcopy(dp); dy = deepcopy(dp)
        autodiff(
            Reverse, slot_rows_calls!, Active, Duplicated([[2.0, 2.0] for _ in 1:2], dp),
            Duplicated([[2.0, 3.0] for _ in 1:2], dx),
            Duplicated([[5.0, 7.0] for _ in 1:2], dy), Const(SLOT_ROWS), Const(square)
        )
        @test collect(zip(dp, dx, dy)) == fill(slot_rows_gradient(square), 2)
        @test slot_rows_split!(zeros(2), zeros(2), zeros(2), square) == slot_rows_gradient(square)
    end
end
