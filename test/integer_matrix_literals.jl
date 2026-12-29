using Enzyme, Test

# A matrix literal that carries no derivative, such as an index matrix, is `Const` in the reverse
# rule of `Base.hvcat_fill!`, which builds it.

literal_gather(x) = sum(x[[2 1; 1 2]])
@noinline literal_reader(m, inds) = sum(abs2, m[inds])
literal_argument(x) = literal_reader(x .* 2.0, [2 1; 1 2]) * x[1]
@noinline function literal_copy(m, inds)
    copyto!(m, 1, view(m, inds), 1, length(inds))
    return sum(abs2, m)
end
literal_copied(x) = literal_copy(x .* 2.0, [2 1; 1 2]) * x[1]
literal_mixed(x) = sum(x[[2 true; 1 2]])
literal_runtime(x, n) = sum(x[[n 1; 1 2]])
literal_beside_active(x) = sum(abs2, [x[1] x[2]; 3 x[1]][[2 1; 1 2]])

@testset "Integer matrix literals" begin
    x = [0.7, 1.1, 1.3, 0.4, 0.9]
    before = copy(x)
    # 8 x[1] (x[1]^2 + x[2]^2)
    argument_gradient = [24x[1]^2 + 8x[2]^2, 16x[1] * x[2], 0.0, 0.0, 0.0]
    # The copy leaves 2 .* [x[2], x[1], x[1], x[2], x[5]], so the function is
    # 4 x[1] (2 x[1]^2 + 2 x[2]^2 + x[5]^2).
    copied_gradient = [
        24x[1]^2 + 8x[2]^2 + 4x[5]^2, 16x[1] * x[2], 0.0, 0.0, 8x[1] * x[5],
    ]
    cases = [
        literal_gather => [2.0, 2.0, 0.0, 0.0, 0.0],
        literal_argument => argument_gradient,
        literal_mixed => [2.0, 2.0, 0.0, 0.0, 0.0],
    ]
    # On Julia 1.13 Enzyme cannot compile this `copyto!`, with or without a literal.
    VERSION < v"1.13-" && push!(cases, literal_copied => copied_gradient)

    for mode in (Reverse, ReverseWithPrimal, set_runtime_activity(Reverse))
        for (f, gradient) in cases
            dx = zero(x)
            autodiff(mode, Const(f), Active, Duplicated(x, dx))
            @test dx ≈ gradient
            shadows = (zero(x), zero(x))
            autodiff(mode, Const(f), Active, BatchDuplicated(x, shadows))
            @test shadows[1] ≈ gradient
            @test shadows[2] ≈ gradient
        end
        dx = zero(x)
        autodiff(mode, Const(literal_runtime), Active, Duplicated(x, dx), Const(2))
        @test dx == [2.0, 2.0, 0.0, 0.0, 0.0]
    end
    @test autodiff(ReverseWithPrimal, literal_gather, Active, Duplicated(x, zero(x)))[2] == literal_gather(x)
    @test x == before

    # A literal with a derivative keeps it beside one without.
    dx = zero(x)
    autodiff(Reverse, Const(literal_beside_active), Active, Duplicated(x, dx))
    @test dx ≈ [4x[1], 0.0, 0.0, 0.0, 0.0]
end

# The result of `hvcat_fill!` is its destination, here a constant matrix beside active data.
function fill_or_double(x, m, elements, fill)
    a = Base.hvcat_fill!(m, elements)
    return sum(fill ? a : x .* 2.0)
end
function fill_active_or_double(x, m, fill)
    a = Base.hvcat_fill!(m, (x[1], 2.0, 3.0, 4.0))
    return sum(fill ? a : x .* 2.0)
end

if isdefined(Base, :hvcat_fill!)
    @testset "hvcat_fill! into a constant matrix" begin
        elements = (1.0, 2, 3.0f0, true)
        zeros4 = (0.0, 0, 0.0f0, false)
        m = zeros(2, 2)
        @test autodiff(Reverse, Base.hvcat_fill!, Const, Const(m), Const(elements)) == ((nothing, nothing),)
        @test m == [1 2; 3 1]
        @test autodiff(Reverse, Base.hvcat_fill!, Const, Const(m), Active(elements))[1][2] === zeros4

        # Runtime activity asks for a shadow of the result.
        mode = set_runtime_activity(Reverse)
        x = [1.0 2.0; 3.0 4.0]
        values = (5.0, 6.0, 7.0, 8.0)
        for (filled, gradient) in (true => zeros(2, 2), false => [2.0 2.0; 2.0 2.0])
            m = zeros(2, 2)
            dx = zero(x)
            autodiff(mode, Const(fill_or_double), Active, Duplicated(x, dx), Const(m), Const(values), Const(filled))
            @test dx == gradient
            @test m == [5.0 6.0; 7.0 8.0]
            shadows = (zero(x), zero(x))
            autodiff(mode, Const(fill_or_double), Active, BatchDuplicated(x, shadows), Const(m), Const(values), Const(filled))
            @test shadows == (gradient, gradient)
            @test m == [5.0 6.0; 7.0 8.0]
        end
        # The constant matrix cannot carry the derivative of an element.
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            mode, Const(fill_active_or_double), Active, Duplicated(x, zero(x)), Const(zeros(2, 2)), Const(true)
        )
    end
end
