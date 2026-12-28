using Enzyme, Test

mixed_hvcat_active(s, A) = sum([s .* A [exp(s), 0.0]; 0.0 0.0 1.0])
mixed_hvcat_data(s, A, v) = sum([s .* A v; 0.0 0.0 1.0])
mixed_hvcat_first(s, A, v) = sum([s v'; v A])
mixed_hvcat_top(s, v) = sum([s 1.0; v v])
mixed_hvcat_bottom(s, v) = sum([v v; s 1.0])
mixed_hvcat_loss(A, v) = sum(abs2, [A v; transpose(v) 1.0])
mixed_hvcat_typed(s, v) = Float64[s 1; view(v, :) v]

@testset "Matrix literals with numbers and dense blocks" begin
    A = [1.0 2.0; 3.0 4.0]
    v = [0.1, 0.2]
    before = (copy(A), copy(v))
    s = 0.3
    @test autodiff(Reverse, mixed_hvcat_active, Active, Active(s), Const(A))[1][1] ≈ sum(A) + exp(s)
    @test autodiff(Reverse, mixed_hvcat_data, Active, Active(s), Const(A), Const(v))[1][1] == sum(A)
    @test autodiff(Reverse, mixed_hvcat_first, Active, Active(s), Const(A), Const(v))[1][1] == 1
    for f in (mixed_hvcat_top, mixed_hvcat_bottom)
        @test autodiff(Reverse, f, Active, Active(s), Const(v))[1][1] == 1
    end

    # Both appearances of v contribute, once as a column and once as a row.
    dA, dv = zero(A), zero(v)
    result = autodiff(ReverseWithPrimal, mixed_hvcat_loss, Active, Duplicated(A, dA), Duplicated(v, dv))
    @test result[2] ≈ mixed_hvcat_loss(A, v)
    @test dA ≈ 2 .* A
    @test dv ≈ 4 .* v

    # The first block is a scalar. The type prefix controls the whole output.
    tangent, primal = autodiff(
        ForwardWithPrimal, mixed_hvcat_typed, Duplicated,
        Duplicated(0.5f0, 3.0f0), Duplicated(v, [4.0, 5.0]),
    )
    @test primal isa Matrix{Float64}
    @test primal == mixed_hvcat_typed(0.5f0, v)
    @test tangent == [3.0 0.0; 4.0 4.0; 5.0 5.0]
    @test (A, v) == before
end

struct HvcatNumber <: Number
    value::Float64
end

Base.typed_hvcat(::Type{Float64}, rows::Tuple{Int, Int}, a::HvcatNumber, v::Vector{Float64}) =
    fill(2a.value + v[1], 1, 1)
mixed_hvcat_dispatch(s, v) = only(Base.typed_hvcat(Float64, (1, 1), HvcatNumber(s), v))

@testset "Mixed hvcat dispatch and shapes" begin
    interp = Enzyme.Compiler.Interpreter
    result = autodiff(ReverseWithPrimal, mixed_hvcat_dispatch, Active, Active(3.0), Const([5.0]))
    @test result[2] == 11.0
    @test result[1][1] == 2.0
    for T in (Float64, UnitRange{Int}, Array{Float64, 3})
        sig = Tuple{typeof(Base.typed_hvcat), Type{Float64}, Tuple{Int}, Float64, T}
        @test interp.concat_replacement(Base.typed_hvcat, sig) === nothing
    end
    for args in ((Float64, (2,), [1.0, 2.0], 1.0), (Float64, (1, 1), 1.0, [1.0 2.0]))
        @test_throws DimensionMismatch Base.typed_hvcat(args...)
        @test_throws DimensionMismatch interp.override_typed_hvcat(args...)
    end
end
