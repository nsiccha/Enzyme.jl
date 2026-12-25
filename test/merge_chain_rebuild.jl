using Enzyme, Test

# The shape of a broadcast over many arrays is a chain of merges: each step compares its
# result so far with the next array's axes and takes one of the two. The loop over that shape
# is in a function of its own, so its reverse function rebuilds the loop's length, and that
# chain, from the arguments. libEnzyme rebuilt a step again for every later step, and tried a
# step again for both of its uses, so the time to create the derivative grew steeply with the
# number of arrays. libEnzyme's own test `unwrap-merge-chain.ll` checks that each step is
# rebuilt once; this one checks the gradient.
function chain_rows_body(n)
    shape = :(Base.Broadcast.broadcast_shape(axes(u), axes(rows)))
    weight = :(u[i])
    for j in 1:n
        shape = :(Base.Broadcast.broadcast_shape($shape, axes(cols[$j])))
        weight = :($weight + cols[$j][i])
    end
    return quote
        shape = $shape
        old = cache[]
        result = axes(old) == shape ? old : similar(old, shape)
        for i in CartesianIndices(shape)
            row = rows[i]
            scale = $weight
            dest = isassigned(result, i) ? result[i] : nothing
            if dest === nothing || axes(dest) != axes(row)
                result[i] = scale .* row
            else
                dest .= scale .* row
            end
        end
        cache[] = result
        return result
    end
end

@generated function chain_rows(cache, u, rows, cols::Vararg{Vector{Float64}, N}) where {N}
    return chain_rows_body(N)
end

@generated function chain_total(cache, u, rows, cols::NTuple{N, Vector{Float64}}) where {N}
    args = (:(cols[$j]) for j in 1:N)
    return quote
        total = 0.0
        # The caller sums the rows: what the loop fills is then read outside its function.
        for row in (@noinline chain_rows(cache, u, rows, $(args...))), value in row
            total += value
        end
        return 2 * total
    end
end

@testset "Loop over a broadcast of $n arrays" for n in (4, 16)
    u = [1.0, 2.0, 3.0]
    rows = [[1.0, 2.0], Float64[], [4.0]]
    cols = ntuple(j -> [j, j + 1.0, j + 2.0], n)
    cache = Ref(similar(rows, 0))
    value = chain_total(cache, u, rows, cols)
    @test value == 2 * sum(sum(rows[i]) * (u[i] + sum(c -> c[i], cols)) for i in 1:3)
    dcache, du, dcols = Enzyme.make_zero(cache), zero(u), Enzyme.make_zero(cols)
    result = autodiff(
        ReverseWithPrimal, chain_total, Active,
        Duplicated(cache, dcache), Duplicated(u, du), Const(rows), Duplicated(cols, dcols)
    )
    @test result[2] == value
    @test du == [6.0, 0.0, 8.0]
    @test all(==(du), dcols)
end
