using Enzyme, Test

# A constant transfer size gives Julia's frontend enough layout information.
# The native IR regressions also exercise runtime lengths.
@noinline function move_within!(x::Vector{T}, dst::Int, src::Int, ::Val{N}) where {T, N}
    GC.@preserve x ccall(
        :memmove, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
        pointer(x, dst), pointer(x, src), N * sizeof(T),
    )
    return nothing
end

function moved_weighted_sum(x, dst, src, n)
    move_within!(x, dst, src, n)
    result = zero(eltype(x))
    for i in eachindex(x)
        result += i * x[i]
    end
    return result
end

function move_gradient(::Type{T}, len, dst, src, n) where {T}
    result = zeros(T, len)
    for i in 1:len
        input = dst <= i < dst + n ? src + i - dst : i
        result[input] += i
    end
    return result
end

@testset "Overlapping memmove" begin
    for T in (Float32, Float64)
        for (dst, src, n) in ((1, 2, 3), (2, 1, 3), (1, 3, 4), (1, 5, 3), (5, 1, 3), (1, 1, 4), (1, 2, 0), (1, 2, 1))
            expected = move_gradient(T, 8, dst, src, n)
            for mode in (Reverse, set_runtime_activity(Reverse), set_atomic_add(Reverse, true))
                x = T.(1:8)
                dx = zeros(T, 8)
                Enzyme.autodiff(mode, moved_weighted_sum, Active, Duplicated(x, dx), Const(dst), Const(src), Const(Val(n)))
                @test dx == expected
            end

            x = T.(1:8)
            dx = T.(1:8)
            dy = T.(11:18)
            expected_x = copy(x)
            expected_x[dst:(dst + n - 1)] = x[src:(src + n - 1)]
            expected_dx = copy(dx)
            expected_dx[dst:(dst + n - 1)] = dx[src:(src + n - 1)]
            expected_dy = copy(dy)
            expected_dy[dst:(dst + n - 1)] = dy[src:(src + n - 1)]
            Enzyme.autodiff(Forward, move_within!, BatchDuplicated(x, (dx, dy)), Const(dst), Const(src), Const(Val(n)))
            @test x == expected_x
            @test dx == expected_dx
            @test dy == expected_dy
        end
    end
end

struct MoveRecord
    a::Float64
    tag::Int
    b::Float64
    c::Float64
    count::Int
end

@noinline function move_records!(x, dst, src)
    GC.@preserve x ccall(
        :memmove, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
        pointer(x, dst), pointer(x, src), 2 * sizeof(MoveRecord),
    )
    return nothing
end

function moved_record_sum(x, dst, src)
    move_records!(x, dst, src)
    result = 0.0
    for i in eachindex(x)
        result += i * (x[i].a + 2 * x[i].b + 3 * x[i].c)
    end
    return result
end

@testset "Overlapping memmove of typed regions" begin
    for (dst, src) in ((1, 2), (2, 1))
        expected = move_gradient(Float64, 3, dst, src, 2)
        for mode in (Reverse, set_runtime_activity(Reverse), set_atomic_add(Reverse, true))
            x = [MoveRecord(i, i + 10, i + 1, i + 2, i + 20) for i in 1:3]
            dx = [MoveRecord(0, 0, 0, 0, 0) for _ in 1:3]
            Enzyme.autodiff(mode, moved_record_sum, Active, Duplicated(x, dx), Const(dst), Const(src))
            @test getfield.(dx, :a) == expected
            @test getfield.(dx, :b) == 2 .* expected
            @test getfield.(dx, :c) == 3 .* expected
        end
    end
end
