using Enzyme, Test

const RowRecord = @NamedTuple{a::Float64, row::Vector{Float64}, scaled::Vector{Float64}}
empty_records(n) = RowRecord[(; a = 0.0, row = Float64[], scaled = Float64[]) for _ in 1:n]

function fill_records!(held, u, rows)
    for i in eachindex(rows)
        row = rows[i]
        scaled = Vector{Float64}(undef, length(row))
        for j in eachindex(row)
            scaled[j] = u[1] * row[j] + u[2]
        end
        held[i] = (; a = sum(scaled), row, scaled)
    end
    total = 0.0
    for h in held
        total += h.a + 2 * sum(h.scaled) + 0.0 * length(h.row)
    end
    return total
end

function record_gradient(f, held, u, rows, dheld = empty_records(length(held)))
    du = zero(u)
    autodiff(Reverse, f, Active, Duplicated(held, dheld), Duplicated(u, du), Const(rows))
    return du
end

function write_row!(held, u, rows)
    held[2] = held[1]
    held[1].row[1] = u[1]
    return rows[1][1] * u[2]
end

@testset "Replacing records that hold read-only rows" begin
    u = [0.7, -0.3]
    rows = [[1.0, 2.0], [3.0, 4.0], Float64[], [-2.0, 5.0]]
    held = empty_records(length(rows))
    @test record_gradient(fill_records!, held, u, rows) == [39.0, 18.0]
    fill_records!(held, u, rows)
    @test all(held[i].row === rows[i] for i in eachindex(rows))
    @test record_gradient(fill_records!, held, u, rows) == [39.0, 18.0]

    # A long row takes the recursive branch in the pairwise sum.
    long = [ones(2049)]
    one_record = empty_records(1)
    fill_records!(one_record, u, long)
    @test record_gradient(fill_records!, one_record, u, long) == fill(3.0 * 2049, 2)

    # Keep the record store, but also write through a reference in the record.
    @test record_gradient(write_row!, deepcopy(held), u, rows, make_zero(held)) == [0.0, 1.0]
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError record_gradient(write_row!, held, u, rows, make_zero(held))
end
