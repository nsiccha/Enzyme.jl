using Enzyme, Test

@testset "IdDict keys keep their identity when zeroing values" begin
    k = [5.0, 7.0]
    other = copy(k)
    h = IdDict{Any, Any}(k => k, other => k, :n => 2.0)
    h[:self] = h
    for copy_inactive in (Val(false), Val(true))
        dh = make_zero(h, copy_inactive)
        @test dh !== h
        @test length(dh) == 4
        @test haskey(dh, k) && haskey(dh, other)
        @test !haskey(dh, copy(k))
        @test dh[k] === dh[other]
        @test dh[k] !== k
        @test dh[k] == zeros(2)
        @test dh[:self] === dh
        @test dh[:n] === 0.0
        for reset! in (make_zero!, remake_zero!)
            dh[k][1] = 8.0
            dh[:n] = 4.0
            reset!(dh)
            @test dh[k] === dh[other]
            @test dh[k] == zeros(2)
            @test dh[:n] === 0.0
            @test dh[:self] === dh
            @test k == other == [5.0, 7.0]
        end
    end
    @test h[k] === h[other] === k
    @test h[:n] === 2.0

    inactive = IdDict(k => 1)
    @test make_zero(inactive) === inactive
    copied = make_zero(inactive, Val(true))
    @test copied !== inactive
    @test copied[k] == 1
end

id_product(h, k) = h[k][1] * h[k][2]

@testset "Reverse reads the shadow with the original array key" begin
    k = [1.0]
    x = [5.0, 7.0]
    h = IdDict(k => x)
    dh = make_zero(h)
    @test first(keys(dh)) === k
    autodiff(Reverse, Const(id_product), Active, Duplicated(h, dh), Const(k))
    for i in eachindex(x)
        step = zeros(2)
        step[i] = 1.0e-5
        plus = id_product(IdDict(k => x + step), k)
        minus = id_product(IdDict(k => x - step), k)
        @test dh[k][i] ≈ (plus - minus) / (2 * step[i])
    end
    @test h[k] === x
    @test x == [5.0, 7.0]
    @test k == [1.0]
end

id_weighted(h) = 3.0 * h[:a] + 5.0 * h[:b]

@testset "Independently accumulated numbers in a typed IdDict" begin
    h = IdDict(:a => 2.0, :b => 2.0)
    dh = make_zero(h)
    for reset! in (make_zero!, remake_zero!)
        autodiff(Reverse, Const(id_weighted), Active, Duplicated(h, dh))
        @test (dh[:a], dh[:b]) == (3.0, 5.0)
        reset!(dh)
        @test (dh[:a], dh[:b]) == (0.0, 0.0)
        @test (h[:a], h[:b]) == (2.0, 2.0)
    end
end
