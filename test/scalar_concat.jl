using Enzyme, Test

# `vcat` and `hcat` of numbers. Base copies the arguments through a tuple, and with
# SparseArrays loaded (as it is with Enzyme) through a splat of all but the first.
# Past the splat limit that splat stayed a dynamic call, which Enzyme differentiated
# at run time by compiling a wrapper specialized on every argument. A model that
# concatenated about 2000 scalars compiled for hours. The concatenation now stores
# each argument into the fresh output directly.

scalar_vcat_loss(x, c) = sum(abs2, vcat(x[1], c, x[2], 2x[1]))
scalar_hcat_loss(x, c) = sum(abs2, hcat(x[1], c, x[2], 2x[1]))
mixed_vcat_loss(x, k) = sum(abs2, vcat(x[1], k, Float32(x[2])))
single_vcat_loss(x) = only(vcat(x[1] * x[2]))
scalar_vcat_vector(x, c) = vcat(x[1], c, x[2])

@generated function wide_scalar_vcat(x, ::Val{N}) where {N}
    return :(vcat($((:(@inbounds x[$i]) for i in 1:N)...)))
end
wide_scalar_loss(x, ::Val{N}) where {N} = sum(abs2, wide_scalar_vcat(x, Val(N)))

returning(d, kind::Symbol) = [f for f in d.findings if !f.throw_only && f.kind === kind]
derivative_of(report, f) = only(d for d in report.derivatives if d.func === typeof(f))

@testset "vcat and hcat of numbers" begin
    for T in (Float32, Float64)
        x, c = T[1.5, -2.0], T(3)
        for (loss, shape) in ((scalar_vcat_loss, (4,)), (scalar_hcat_loss, (1, 4)))
            @test size(loss === scalar_vcat_loss ? vcat(x[1], c, x[2], 2x[1]) : hcat(x[1], c, x[2], 2x[1])) == shape
            dx = zero(x)
            result = autodiff(ReverseWithPrimal, loss, Active, Duplicated(x, dx), Active(c))
            @test result[2] ≈ loss(x, c)
            @test dx ≈ T[2x[1] + 8x[1], 2x[2]]
            @test result[1][2] ≈ 2c
            @test x == T[1.5, -2.0]

            dx = [one(T), zero(T)]
            @test only(autodiff(Forward, loss, Duplicated(x, dx), Const(c))) ≈ 10x[1]
        end

        dxs = (zero(x), zero(x))
        autodiff(Reverse, scalar_vcat_loss, Active, BatchDuplicated(x, dxs), Const(c))
        @test dxs[1] ≈ T[10x[1], 2x[2]]
        @test dxs[2] ≈ dxs[1]

        result = autodiff(ForwardWithPrimal, scalar_vcat_vector, Duplicated, Duplicated(x, T[1, 2]), Const(c))
        @test result[2] == T[x[1], c, x[2]]
        @test result[2] isa Vector{T}
        @test result[1] == T[1, 0, 2]
    end

    # Mixed number types promote as in Base.
    x = [1.5, -2.0]
    @test vcat(x[1], 3, Float32(x[2])) isa Vector{Float64}
    dx = zero(x)
    autodiff(Reverse, mixed_vcat_loss, Active, Duplicated(x, dx), Const(3))
    @test dx ≈ 2x

    dx = zero(x)
    autodiff(Reverse, single_vcat_loss, Active, Duplicated(x, dx))
    @test dx == [x[2], x[1]]
end

@testset "vcat of more numbers than the splat limit" begin
    N = 600
    x = collect(range(0.1, 1.0; length = N))
    dx = zero(x)
    report = Enzyme.derivative_report() do
        autodiff(ReverseWithPrimal, wide_scalar_loss, Active, Duplicated(x, dx), Const(Val(N)))
    end
    @test report.value[2] ≈ sum(abs2, x)
    @test dx ≈ 2x
    derivative = derivative_of(report, wide_scalar_loss)
    @test isempty(returning(derivative, :enzyme_runtime_fallback))
    @test isempty(returning(derivative, :dynamic_dispatch))
end

struct ScalarConcatNumber <: Number
    value::Float64
end

# A more specific method keeps its own semantics.
Base.vcat(a::ScalarConcatNumber, b::ScalarConcatNumber) = [a.value + 2b.value]
scalar_concat_dispatch(x) = only(vcat(ScalarConcatNumber(x[1]), ScalarConcatNumber(x[2])))

@testset "vcat of numbers keeps custom dispatch" begin
    x = [3.0, 5.0]
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, scalar_concat_dispatch, Active, Duplicated(x, dx))
    @test result[2] == 13.0
    @test dx == [1.0, 2.0]
end
