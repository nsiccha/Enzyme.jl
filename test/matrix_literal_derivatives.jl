using Enzyme, Test

# The reverse rule of `Base.hvcat_fill!`, which builds every matrix literal of numbers.

struct LiteralNumber <: Number
    value::Float64
end

literal_complex(x) = abs2(sum([complex(x[1], x[2]) 1.0im; 2.0 + 0im complex(x[3], 0.0)]))
literal_complex_gradient(x) = [2 * (x[1] + 2 + x[3]), 2 * (x[2] + 1), 2 * (x[1] + 2 + x[3]), 0.0, 0.0]

# Real, complex and integer elements in one matrix, each with a weight of its own: the sum is
# x1 + 2im * (x2 + im * x3) + 3 * x4 + 4.
literal_beside_real(x) = abs2(sum([x[1] complex(x[2], x[3]); x[4] 1] .* [1 2im; 3 4]))
function literal_beside_real_gradient(x)
    re, im = x[1] - 2 * x[3] + 3 * x[4] + 4, 2 * x[2]
    return [2 * re, 4 * im, -4 * re, 6 * re, 0.0]
end

literal_complex32(x) = abs2(sum([complex(x[1], x[2]) x[3]; 1 complex(x[4], x[5])] .* ComplexF32[1 2im; 3 4im]))
function literal_complex32_gradient(x)
    re, im = x[1] + 3 - 4 * x[5], x[2] + 2 * x[3] + 4 * x[4]
    return [2 * re, 2 * im, 4 * im, 8 * im, -8 * re]
end

literal_converted(x) = sum(abs2, Float64[complex(x[1], 0.0) x[2]; 1 x[3]])
literal_converted_gradient(x) = [2 * x[1], 2 * x[2], 2 * x[3], 0.0, 0.0]

literal_position(x) = sum([x[1] x[2] x[3]; x[4] x[5] 1.0] .* [1 2 3; 4 5 6])
literal_position_gradient(x) = [1.0, 2.0, 3.0, 4.0, 5.0]

literal_inactive(x) = sum(abs2, [x[1] π 1 // 2; true x[2] 3])
literal_inactive_gradient(x) = [2 * x[1], 2 * x[2], 0.0, 0.0, 0.0]

function literal_user_number(x)
    m = [LiteralNumber(x[1]) LiteralNumber(x[2]); LiteralNumber(1.0) LiteralNumber(x[3])]
    return m[1, 1].value * m[1, 2].value + m[2, 2].value^2
end
literal_user_number_gradient(x) = [x[2], x[1], 2 * x[3], 0.0, 0.0]

function literal_long(x)
    return sum(
        abs2, [
            x[1] 1 x[2] 2 x[3] 3 x[4] 4 x[5] 5 x[1] 1 x[2] 2 x[3] 3 x[4] 4 x[5] 5
            x[1] 1 x[2] 2 x[3] 3 x[4] 4 x[5] 5 x[1] 1 x[2] 2 x[3] 3 x[4] 4 x[5] 5
        ]
    )
end
literal_long_gradient(x) = 8 .* x

# The constants replace elements that `s` still depends on.
function literal_overwritten(x)
    m = [x[1] x[2]; x[3] x[4]] .* 1.0
    s = sum(abs2, m)
    Base.hvcat_fill!(m, (1.0, 2.0, 3.0, 4.0))
    return s + sum(m)
end
literal_overwritten_gradient(x) = [2 * x[1], 2 * x[2], 2 * x[3], 2 * x[4], 0.0]

# Constants in a matrix of references, where every entry needs a shadow of its own.
function literal_any_constants(x)
    m = Any[1.0 2; 3.0 4.0]
    m[1, 1] = x[1]
    return (m[1, 1]::Float64)^2 * (m[1, 2]::Int) * (m[2, 1]::Float64) * (m[2, 2]::Float64)
end
function literal_real_constants(x)
    m = Real[1.0 2; 3.0 4.0]
    m[1, 1] = x[1]
    return (m[1, 1]::Float64)^2 * (m[1, 2]::Int) * (m[2, 1]::Float64) * (m[2, 2]::Float64)
end
literal_constants_gradient(x) = [48 * x[1], 0.0, 0.0, 0.0, 0.0]

literal_any(x) = (m = Any[x[1] x[2]; 1.0 x[3]]; (m[1, 1]::Float64) * (m[1, 2]::Float64))

function fill_marked(x, m)
    Base.hvcat_fill!(m, (x[1], x[2], x[3], x[4]))
    return sum(abs2, m) + x[1]^2
end

function overwrite_references(x, m)
    y = (m[1, 1]::Float64)^2 * x[1]
    Base.hvcat_fill!(m, (1.0, 2.0, 3.0, 4.0))
    return y + (m[1, 1]::Float64) * x[2] + (m[2, 2]::Float64)^2
end

function check_literal(f, gradient, x)
    before = copy(x)
    for mode in (Reverse, ReverseWithPrimal, set_runtime_activity(Reverse))
        dx = zero(x)
        result = autodiff(mode, Const(f), Active, Duplicated(x, dx))
        @test dx ≈ gradient(x)
        mode === ReverseWithPrimal && @test result[2] ≈ f(x)
        shadows = (zero(x), zero(x), zero(x))
        autodiff(mode, Const(f), Active, BatchDuplicated(x, shadows))
        for shadow in shadows
            @test shadow ≈ gradient(x)
        end
    end
    @test x == before
    return nothing
end

@testset "Matrix literal derivatives" begin
    x = [0.7, 1.1, 1.3, 0.4, 0.9]
    @testset "$f" for (f, gradient) in (
            literal_complex => literal_complex_gradient,
            literal_beside_real => literal_beside_real_gradient,
            literal_converted => literal_converted_gradient,
            literal_position => literal_position_gradient,
            literal_inactive => literal_inactive_gradient,
            literal_user_number => literal_user_number_gradient,
            literal_long => literal_long_gradient,
            literal_any_constants => literal_constants_gradient,
            literal_real_constants => literal_constants_gradient,
        )
        check_literal(f, gradient, x)
    end
    check_literal(literal_complex32, literal_complex32_gradient, Float32.(x))
end

if isdefined(Base, :hvcat_fill!)
    @testset "hvcat_fill! over data with a derivative" begin
        check_literal(literal_overwritten, literal_overwritten_gradient, [0.7, 1.1, 1.3, 0.4, 0.9])
    end

    @testset "Shadows of hvcat_fill!, one per lane" begin
        xs = (1.0, 2.0 + 0im, 3, 4.0f0, true, 6.0)
        out = zeros(ComplexF64, 2, 3)
        shadows = (ComplexF64[1 2im 3; 4 + 1im 5 6im], ComplexF64[10 20 30im; 40 50 60])
        dxs = autodiff(Reverse, Base.hvcat_fill!, Const, BatchDuplicated(out, shadows), Active(xs))[1][2]
        @test dxs === (
            (1.0, 0.0 + 2.0im, 0, 4.0f0, false, 0.0),
            (10.0, 20.0 + 0.0im, 0, 40.0f0, false, 60.0),
        )
        @test out == [1 2 3; 4 1 6]
        @test all(iszero, shadows[1]) && all(iszero, shadows[2])

        shadows = (ones(2, 3), ones(2, 3))
        autodiff(Reverse, Base.hvcat_fill!, Const, BatchDuplicated(zeros(2, 3), shadows), Const((1, 2, 3, 4, 5, 6)))
        @test all(iszero, shadows[1]) && all(iszero, shadows[2])
    end

    # With runtime activity, the primal itself in place of the shadow marks a constant. Nothing
    # flows back from it, as in a loop of stores, and the rule leaves the primal alone.
    @testset "hvcat_fill! into a matrix marked constant" begin
        mode = set_runtime_activity(Reverse)
        x = [0.7, 1.1, 1.3, 0.4, 0.9]
        gradient = [2 * x[1], 0.0, 0.0, 0.0, 0.0]
        filled = [x[1] x[2]; x[3] x[4]]
        m, dx = zeros(2, 2), zero(x)
        autodiff(mode, Const(fill_marked), Active, Duplicated(x, dx), Duplicated(m, m))
        @test dx ≈ gradient
        @test m == filled
        m, shadows = zeros(2, 2), (zero(x), zero(x))
        autodiff(mode, Const(fill_marked), Active, BatchDuplicated(x, shadows), BatchDuplicated(m, (m, m)))
        @test shadows[1] ≈ gradient && shadows[2] ≈ gradient
        @test m == filled

        # Each lane has a mark of its own.
        m, dm = zeros(2, 2), [1.0 2.0; 3.0 4.0]
        for xs in (Active((5.0, 6.0, 7.0, 8.0)), Const((5.0, 6.0, 7.0, 8.0)))
            dm .= [1.0 2.0; 3.0 4.0]
            dxs = autodiff(mode, Base.hvcat_fill!, Const, BatchDuplicated(m, (m, dm)), xs)[1][2]
            @test dxs === (xs isa Active ? ((0.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0, 4.0)) : nothing)
            @test m == [5.0 6.0; 7.0 8.0]
            @test all(iszero, dm)
        end
    end

    @testset "Constants over a matrix of references" begin
        for mode in (Reverse, set_runtime_activity(Reverse))
            x, dxs = [0.7, 1.1], (zeros(2), zeros(2))
            # A box for each entry: `make_zero` can give equal entries the same one.
            dms = (Matrix{Any}(zeros(2, 2)), Matrix{Any}(zeros(2, 2)))
            m = Any[5.0 6.0; 7.0 8.0]
            autodiff(mode, Const(overwrite_references), Active, BatchDuplicated(x, dxs), BatchDuplicated(m, dms))
            @test all(≈([25.0, 1.0]), dxs)
            @test all(==([7.0 0.0; 0.0 0.0]), dms)
            @test m == [1.0 2.0; 3.0 4.0]
        end
    end

    @testset "Elements the rule does not know" begin
        x = [0.7, 1.1, 1.3, 0.4, 0.9]
        @test_throws ArgumentError autodiff(Reverse, Const(literal_any), Active, Duplicated(x, zero(x)))
    end
end
