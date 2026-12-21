using Enzyme, Test

# Each partial shape controls the next comparison and is also a possible
# result of that comparison. The final length bounds a reverse cache.
@generated function wide_row_sum!(cache, u, rows, columns::NTuple{N, Vector{Float64}}) where {N}
    shape = :(Base.Broadcast.broadcast_shape(axes(u), axes(rows)))
    weight = :(Base.Broadcast._broadcast_getindex(u, i))
    for j in 1:N
        shape = :(Base.Broadcast.broadcast_shape($shape, axes(columns[$j])))
        weight = :($weight + Base.Broadcast._broadcast_getindex(columns[$j], i))
    end
    return quote
        ax = $shape
        old = cache[]
        result = axes(old) == ax ? old : similar(old, ax)
        for i in CartesianIndices(ax)
            row = Base.Broadcast._broadcast_getindex(rows, i)
            scale = $weight
            dest = isassigned(result, i) ? result[i] : nothing
            if dest === nothing || axes(dest) != axes(row)
                result[i] = scale .* row
            else
                dest .= scale .* row
            end
        end
        cache[] = result
        total = 0.0
        for row in result, value in row
            total += value
        end
        return total
    end
end

@testset "Reverse cache bound from 33 broadcast operands" begin
    u = [1.0, 2.0, 3.0]
    rows = [[1.0, 2.0], Float64[], [4.0]]
    columns = Tuple([i, i + 1.0, i + 2.0] for i in 1:31)
    cache = Ref(similar(rows, 0))

    # Allocate lazily, then use the same destinations for a different input.
    for offset in (0.0, 0.5)
        x = u .+ offset
        previous = cache[]
        old = copy(previous)
        dx = zero(x)
        Enzyme.autodiff(
            Reverse, wide_row_sum!, Active,
            Duplicated(cache, Enzyme.make_zero(cache)), Duplicated(x, dx),
            Const(rows), Const(columns),
        )
        @test dx == [3.0, 0.0, 4.0]
        @test cache[] == [(x[i] + sum(c[i] for c in columns)) .* rows[i] for i in eachindex(rows)]
        if !isempty(old)
            @test cache[] === previous
        end
        for i in eachindex(old)
            @test cache[][i] === old[i]
        end
    end
end
