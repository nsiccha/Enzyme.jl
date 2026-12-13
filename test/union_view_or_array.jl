using Enzyme, Test

# A helper that returns its view argument when the length fits and a fresh
# Vector otherwise has the boxed result type Union{SubArray, Vector}. The caller
# splits the union with a switch on the box's type: the Vector arm passes the
# box to a call as it is, the SubArray arm reads it through the view's inline
# layout. On Julia 1.10, type analysis joined both layouts in the box and raised
# IllegalTypeAnalysisException until the boxed-layout repair kept each layout in
# its own dispatch arm (snag `reverse-illegal-aea2c249`). Julia 1.12 and 1.13
# already differentiated it.

function union_widen(value, n::Integer)
    if typeof(value) <: Number
        result = fill(value, n)
    elseif typeof(value) <: AbstractVector && length(value) == n
        result = value
    elseif typeof(value) <: AbstractVector && length(value) == 1
        result = fill(value[1], n)
    else
        throw(DimensionMismatch("does not fit"))
    end
    return result
end

function union_entries(x::AbstractArray, dims::Tuple)
    Base.Broadcast.check_broadcast_axes(map(Base.OneTo, dims), x)
    out = Vector{eltype(x)}(undef, prod(dims))
    for (k, I) in enumerate(CartesianIndices(dims))
        out[k] = x[ntuple(d -> size(x, d) == 1 ? 1 : I[d], Val(ndims(x)))...]
    end
    return out
end

@noinline function union_column!(cells, w, K, dims)
    for i in eachindex(cells)
        cells[i] = union_entries(union_widen(w, K), dims)
    end
    return cells
end

function union_sum_squares(cells)
    s = zero(eltype(eltype(cells)))
    for c in cells, x in c
        s += x^2
    end
    return s
end

# The view's length fits: the SubArray arm runs.
function union_view_loss(u)
    w = view(u, 1:4)
    cells = Vector{Vector{eltype(u)}}(undef, 2)
    union_column!(cells, w, 4, (4,))
    return union_sum_squares(cells)
end

# A view of length one: the fresh Vector arm runs.
function union_fill_loss(u)
    w = view(u, 2:2)
    cells = Vector{Vector{eltype(u)}}(undef, 2)
    union_column!(cells, w, 4, (4,))
    return union_sum_squares(cells)
end

# A column of a matrix: a SubArray of a Matrix.
function union_column_loss(u)
    w = view(reshape(u, 3, 2), :, 2)
    cells = Vector{Vector{eltype(u)}}(undef, 2)
    union_column!(cells, w, 3, (3,))
    return union_sum_squares(cells)
end

@testset "Boxed Union{SubArray, Vector} from a broadcast helper" begin
    u = collect(range(-0.6, 0.8; length = 6))
    expected = Dict(
        union_view_loss => [4 .* u[1:4]; 0.0; 0.0],
        union_fill_loss => [0.0, 16 * u[2], 0.0, 0.0, 0.0, 0.0],
        union_column_loss => [0.0; 0.0; 0.0; 4 .* u[4:6]],
    )
    @testset "$f" for f in (union_view_loss, union_fill_loss, union_column_loss)
        du = zero(u)
        autodiff(Reverse, f, Active, Duplicated(u, du))
        @test du ≈ expected[f]
        @test u == collect(range(-0.6, 0.8; length = 6))

        du = zero(u)
        derivs, primal = autodiff(ReverseWithPrimal, f, Active, Duplicated(u, du))
        @test primal ≈ f(u)
        @test du ≈ expected[f]

        du = ones(length(u))
        tangent = only(autodiff(Forward, f, Duplicated, Duplicated(u, du)))
        @test tangent ≈ sum(expected[f])
    end
end
