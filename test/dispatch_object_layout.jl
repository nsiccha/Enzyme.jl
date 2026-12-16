using Enzyme, Test

# A cache slot is refilled in place with zeros when its matrix has the step's
# size and replaced otherwise. Julia splits the call on the type of the slot's
# value, and in the matrix arm fill!(cache, 0.0) becomes a memset of the data
# pointer read through the arm's own cast of the value. libEnzyme 9d03586d
# (boxed_union_layouts) kept every layout out of such a cast, and Julia 1.10
# Reverse raised EnzymeNoTypeError ("Cannot deduce type of memset") until what
# holds for the value was let into the arm (dispatch_object_layout).
#
# - A Union{Nothing, Matrix{Float64}} slot reached through an untyped container:
#   the value's layout comes from the code after the arms, and only the matrix
#   arm uses its memory.
# - A Union{Vector{Float64}, Matrix{Float64}} slot: Julia 1.10 gives both the
#   same header, so Enzyme declares that layout for the value read from it.
#
# Julia 1.12 and 1.13 are checked for the same shapes.

const MaybeMatrix = Union{Nothing, Matrix{Float64}}
const VectorOrMatrix = Union{Vector{Float64}, Matrix{Float64}}

@inline refill!!(::Nothing, m::Int, n::Int) = zeros(m, n)
@inline refill!!(::Vector{Float64}, m::Int, n::Int) = zeros(m, n)
@inline function refill!!(cache::Matrix{Float64}, m::Int, n::Int)
    size(cache) == (m, n) || return zeros(m, n)
    fill!(cache, 0.0)
    return cache
end

@inline function fill_slot_loss(x, slot)
    cache = refill!!(slot[], 1, 2)
    slot[] = cache
    cache[1] = x[1] * x[2]
    cache[2] = sin(x[1])
    return sum(abs2, cache)
end

boxed_slot_loss(x, slots::Vector{Any}, i::Int) =
    fill_slot_loss(x, slots[i]::Base.RefValue{MaybeMatrix})

typed_slot_loss(x, slot::Base.RefValue{VectorOrMatrix}) = fill_slot_loss(x, slot)

slot_gradient(x) = [
    2 * x[1] * x[2]^2 + 2 * sin(x[1]) * cos(x[1]),
    2 * x[1]^2 * x[2],
]

function boxed_slot_reverse(x, value::MaybeMatrix, shadow::MaybeMatrix)
    slots = Any[Ref{MaybeMatrix}(value)]
    dslots = Any[Ref{MaybeMatrix}(shadow)]
    dx = zero(x)
    _, y = Enzyme.autodiff(
        ReverseWithPrimal, boxed_slot_loss, Active,
        Duplicated(x, dx), Duplicated(slots, dslots), Const(1),
    )
    return y, dx, slots[1][]
end

function typed_slot_reverse(x, value::VectorOrMatrix, shadow::VectorOrMatrix)
    slot = Ref{VectorOrMatrix}(value)
    dslot = Ref{VectorOrMatrix}(shadow)
    dx = zero(x)
    _, y = Enzyme.autodiff(
        ReverseWithPrimal, typed_slot_loss, Active, Duplicated(x, dx), Duplicated(slot, dslot)
    )
    return y, dx, slot[]
end

@testset "Object layout in a type-dispatch arm" begin
    x = [0.7, -1.3]
    expected = (x[1] * x[2])^2 + sin(x[1])^2

    @testset "Union{Nothing, Matrix{Float64}} behind an untyped container" begin
        # A matrix of the step's size is refilled in place by memset.
        held = [5.0 6.0]
        y, dx, after = boxed_slot_reverse(x, held, zeros(1, 2))
        @test y ≈ expected
        @test dx ≈ slot_gradient(x)
        @test after === held
        # An empty slot and a matrix of another size are replaced.
        for (value, shadow) in ((nothing, nothing), (zeros(2, 2), zeros(2, 2)))
            y, dx, after = boxed_slot_reverse(x, value, shadow)
            @test y ≈ expected
            @test dx ≈ slot_gradient(x)
            @test size(after) == (1, 2)
        end
    end

    @testset "Union{Vector{Float64}, Matrix{Float64}}" begin
        held = [5.0 6.0]
        y, dx, after = typed_slot_reverse(x, held, zeros(1, 2))
        @test y ≈ expected
        @test dx ≈ slot_gradient(x)
        @test after === held
        for (value, shadow) in ((zeros(2, 2), zeros(2, 2)), (zeros(2), zeros(2)))
            y, dx, after = typed_slot_reverse(x, value, shadow)
            @test y ≈ expected
            @test dx ≈ slot_gradient(x)
            @test size(after) == (1, 2)
        end
    end
end
