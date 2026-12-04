using Enzyme, Test

# A function whose return type is inferred only as a `UnionAll` returns its value boxed.
# Forward mode declared that value a `DataType` in the result it returns.

struct UnionAllReturnBox{T}
    a::Vector{T}
end

unionall_vector(x) = Base.inferencebarrier([x])::Vector
unionall_struct(x) = Base.inferencebarrier(UnionAllReturnBox([x]))::UnionAllReturnBox
unionall_type(x) = Base.inferencebarrier(x > 0 ? Float64 : Int)::Type{<:Real}

@testset "Forward return of a value inferred as a UnionAll" begin
    r = autodiff(Forward, unionall_vector, Duplicated, Duplicated(2.0, 1.0))
    @test r[1] isa Vector{Float64}
    @test r[1] == [1.0]

    r = autodiff(ForwardWithPrimal, unionall_vector, Duplicated, Duplicated(2.0, 1.0))
    @test r[1] == [1.0]
    @test r[2] == [2.0]

    r = autodiff(Forward, unionall_vector, BatchDuplicated, BatchDuplicated(2.0, (1.0, 3.0)))
    @test r[1][1] == [1.0]
    @test r[1][2] == [3.0]

    r = autodiff(Forward, unionall_struct, Duplicated, Duplicated(2.0, 1.0))
    @test r[1] isa UnionAllReturnBox{Float64}
    @test r[1].a == [1.0]

    # A returned type: what the result declared before.
    r = autodiff(ForwardWithPrimal, unionall_type, Const, Duplicated(2.0, 1.0))
    @test r[1] === Float64
end
