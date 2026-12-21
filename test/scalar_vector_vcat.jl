using Enzyme, Test

# The fallback passes a view inside a vararg tuple. Reverse used to allocate
# both the tuple and its shadow even when the destination had the right size.
@noinline function pack_vector!(dest, items...)
    head, tail = items
    length(dest) == 1 + length(tail) || return vcat(items...)
    @inbounds begin
        dest[1] = head
        for i in eachindex(tail)
            dest[i + 1] = tail[i]
        end
    end
    return dest
end

function packed_energy(dest, x)
    v = pack_vector!(dest, x[1], view(x, 2:length(x)))
    result = 0.0
    @inbounds for i in eachindex(v)
        result += v[i]^2
    end
    return result
end

function packed_gradient!(dest, ddest, x, dx)
    fill!(ddest, 0)
    fill!(dx, 0)
    return autodiff(ReverseWithPrimal, packed_energy, Active, Duplicated(dest, ddest), Duplicated(x, dx))[2]
end

@testset "Scalar and view concatenation on a fallback path" begin
    x = [2.0, 3.0, 5.0, 7.0]
    dx = zero(x)
    dest = similar(x)
    ddest = zero(x)
    for i in 1:4
        x[1] = i
        @test packed_gradient!(dest, ddest, x, dx) == sum(abs2, x)
        @test dx == 2x
        @test dest == x
        @test packed_gradient!(Float64[], Float64[], x, dx) == sum(abs2, x)
        @test dx == 2x
    end
    bytes = @allocated packed_gradient!(dest, ddest, x, dx)
    if VERSION < v"1.11-"
        @test bytes == 0
    else
        # Julia 1.12 and 1.13 can save a one-field named tuple. Neither
        # the argument tuple nor its shadow should reach the heap.
        @test bytes < sizeof((x[1], view(x, 2:length(x))))
    end
end

join_vectors(x, c) = vcat(c, x[1], view(x, 2:length(x)), Float32(3))

@testset "Scalar and vector concatenation keeps operand order and activity" begin
    for x in ([1.5], [2.0, 4.0, 8.0])
        c = [10.0, 11.0]
        dx = 2x
        tangent, value = autodiff(ForwardWithPrimal, join_vectors, Duplicated, Duplicated(x, dx), Const(c))
        @test value == [c; x; 3.0]
        @test tangent == [zero(c); dx; 0.0]
        @test c == [10.0, 11.0]
    end
end

@testset "Scalar and vector concatenation dispatch" begin
    I = Enzyme.Compiler.Interpreter
    cat_t = typeof(Base._cat_t)
    v = [1.0, 2.0]
    sig = Tuple{cat_t, Val{1}, Type{Float64}, Float64, typeof(view(v, 1:2))}
    @test last(I.concat_replacement(Base._cat_t, sig)) === I.override_vector_cat_t
    for other in (
            Tuple{cat_t, Val{2}, Type{Float64}, Float64, Vector{Float64}},
            Tuple{cat_t, Val{1}, Type{Float64}, Float64, Matrix{Float64}},
            Tuple{cat_t, Val{1}, Type{Float64}, Float64, UnitRange{Int}},
            Tuple{cat_t, Val{1}, Type{Float64}, Float64, Float64},
        )
        @test I.concat_replacement(Base._cat_t, other) === nothing
    end
end
