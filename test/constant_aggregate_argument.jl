using Enzyme, Test

struct ConstantAggregateHolder{T}
    values::T
end

constant_aggregate_hold(t) = ConstantAggregateHolder(t)

function constant_aggregate_energy(x, t)
    held = Base.inferencebarrier(constant_aggregate_hold)(t)
    return x[1] * (sum(held.values[1]) + sum(held.values[2]) + sum(held.values[3]))
end

function active_aggregate_energy(x)
    held = Base.inferencebarrier(constant_aggregate_hold)((x, x, x))
    return sum(abs2, held.values[1]) + sum(abs2, held.values[2]) + sum(abs2, held.values[3])
end

@testset "Inline constant aggregates receive independent zero shadows" begin
    for width in (1, 2)
        a = [2.0, 3.0]
        b = [5.0, 7.0]
        c = [11.0, 13.0]
        values = (a, c, b)
        input = values
        f = constant_aggregate_hold
        mode = ReverseSplitWidth(ReverseSplitWithPrimal, Val(width))
        annotation = width == 1 ? Duplicated : BatchDuplicated
        fwd, rev = autodiff_thunk(mode, Const{typeof(f)}, annotation, Const{typeof(input)})
        tape, primal, shadow = fwd(Const(f), Const(input))
        @test primal.values[1] === a
        @test primal.values[2] === c
        @test primal.values[3] === b
        shadows = width == 1 ? (shadow,) : shadow
        for lane in shadows
            @test lane.values[1] !== lane.values[2]
            @test lane.values[2] !== c
            @test lane.values[1] !== a
            @test lane.values[3] !== b
            @test lane.values[1] == zeros(2)
            @test lane.values[3] == zeros(2)
            lane.values[1] .= 1.0
            @test lane.values[2] == zeros(2)
        end
        if width == 2
            @test shadows[1].values[1] !== shadows[2].values[1]
            @test shadows[1].values[3] !== shadows[2].values[3]
        end
        GC.gc()
        rev(Const(f), Const(input), tape)
        @test a == [2.0, 3.0]
        @test b == [5.0, 7.0]
        @test c == [11.0, 13.0]
    end
end

@testset "Dynamic calls distinguish constant and active aggregates" begin
    x = [0.5]
    a = [2.0, 3.0]
    t = (a, a, [5.0, 7.0])
    dx = zero(x)
    _, value = autodiff(ReverseWithPrimal, constant_aggregate_energy, Active, Duplicated(x, dx), Const(t))
    @test value == 11.0
    @test dx == [22.0]
    @test a == [2.0, 3.0]
    @test t[3] == [5.0, 7.0]
    @test autodiff(Forward, constant_aggregate_energy, Duplicated(x, [1.0]), Const(t))[1] == 22.0

    dx1, dx2 = zero(x), zero(x)
    autodiff(Reverse, constant_aggregate_energy, Active, BatchDuplicated(x, (dx1, dx2)), Const(t))
    @test dx1 == dx2 == [22.0]
    @test a == [2.0, 3.0]

    x = [0.5, 1.5]
    dx = zero(x)
    autodiff(Reverse, active_aggregate_energy, Active, Duplicated(x, dx))
    @test dx == 6 .* x
    @test autodiff(Forward, active_aggregate_energy, Duplicated(x, ones(2)))[1] == 6 * sum(x)
end
