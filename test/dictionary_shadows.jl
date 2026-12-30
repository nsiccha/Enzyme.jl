using Enzyme, Random, Test

# A shadow from `make_zero` must have each value at the place of the table where the original has it: the derivative of
# `d[k]` takes the place from the original. It was made by inserting the entries again, so derivatives came to other keys.
place(k) = Base.ht_keyindex(Dict(k => 1.0), k)
keys_at(p, n) = first(Iterators.filter(k -> place(k) == p, 1:10_000), n)
weighted(d, ks) = (s = 0.0; for i in eachindex(ks); s += i * d[ks[i]]; end; s)
weighted_copy(d, ks) = weighted(copy(d), ks)
squares(d, ks) = (s = 0.0; for i in eachindex(ks); s += i * d[ks[i]][1]^2; end; s)
squares_copy(d, ks) = squares(copy(d), ks)
squares_deepcopy(d, ks) = squares(deepcopy(d), ks)

function shadow_after(f, d, ks)
    dd = make_zero(d)
    @test Set(keys(dd)) == Set(keys(d))
    autodiff(Reverse, Const(f), Active, Duplicated(d, dd), Const(ks))
    return dd
end
right(dd, ks) = all(i -> dd[ks[i]] == i, eachindex(ks))
right_squares(dd, d, ks) = all(i -> dd[ks[i]] == [2 * i * d[ks[i]][1]], eachindex(ks))

@testset "derivatives come to their keys in a $D" for D in (Dict, IdDict)
    a, b = keys_at(5, 2)
    deleted = D(a => 1.0, b => 2.0)
    delete!(deleted, a)
    last = keys_at(16, 2)
    roomy = D(:x => 1.0)
    sizehint!(roomy, 1000)
    many = D(k => 1.0 for k in 1:300)
    foreach(k -> delete!(many, k), 1:290)
    for (d, ks) in ((deleted, [b]), (D(k => 1.0 for k in last), last), (roomy, [:x]), (many, collect(291:300)))
        before = copy(d)
        @test right(shadow_after(weighted, d, ks), ks)
        @test right(shadow_after(weighted_copy, d, ks), ks)
        # Forward does not support a lookup in an `IdDict` on Julia 1.10.
        for i in (D === Dict ? eachindex(ks) : ())
            tangent = make_zero(d)
            tangent[ks[i]] = 1.0
            @test autodiff(Forward, Const(weighted), Duplicated(d, tangent), Const(ks))[1] == i
        end
        # A reset leaves the values at their places.
        dd = shadow_after(weighted, d, ks)
        for reset! in (make_zero!, remake_zero!)
            reset!(dd)
            @test all(iszero, values(dd))
            autodiff(Reverse, Const(weighted), Active, Duplicated(d, dd), Const(ks))
            @test right(dd, ks)
        end
        @test d == before
    end
    rng = Xoshiro(1)
    for n in (8, 40, 150)
        @test all(1:50) do _
            ks = unique(rand(rng, 1:10^6, n))
            right(shadow_after(weighted, D(k => rand(rng) for k in ks), ks), ks)
        end
    end
end

# The rule for `deepcopy` added the shadow of the copy place by place. From Julia 1.11 on it added nothing at all.
struct HasMemory{M}
    data::M
end
struct HasKey{K, D}
    key::K
    dict::D
end
function through_copied_key(h)
    c = deepcopy(h)
    return c.dict[c.key][1]^2
end
first_of(h) = deepcopy(h).data[1]^2
added_later(d) = (c = deepcopy(d); c[:new] = [d[:a][1]]; c[:a][1]^2 + 3 * c[:new][1])
both(d) = (d[:a]::Float64) * (deepcopy(d)[:a]::Float64)

@testset "deepcopy of a $D keeps the derivative" for D in (Dict, IdDict)
    last = keys_at(16, 2)
    for ks in ([:a, :b], [1.5, 2.5], last)
        d = D(ks[i] => [2.0 + i] for i in eachindex(ks))
        @test right_squares(shadow_after(squares_deepcopy, d, ks), d, ks)
    end
    # Numbers in boxes, which the function also reads itself.
    d = D{Symbol, Any}(:a => 3.0)
    @test shadow_after((d, _) -> both(d), d, nothing)[:a] == 6.0
end
@testset "deepcopy leaves array keys alone" begin
    k = [1.5]
    d = Dict(k => [3.0])
    dd = shadow_after(squares_deepcopy, d, [k])
    @test k == [1.5] && first(keys(d)) === first(keys(dd)) === k
    @test dd[k] == [6.0]
    h = HasKey(k, d)
    dh = make_zero(h)
    autodiff(Reverse, Const(through_copied_key), Active, Duplicated(h, dh))
    @test k == [1.5] && dh.dict[k] == [6.0]
    # The copy of an `IdDict` has another key, so nothing can find the value that belongs to it.
    h = HasKey(k, IdDict(k => [3.0]))
    @test_throws "differs from its deep copy" autodiff(Reverse, Const(through_copied_key), Active, Duplicated(h, make_zero(h)))
    @test k == [1.5]
end
@testset "an entry that the program adds to the copy" begin
    d = Dict(:a => [3.0])
    @test shadow_after((d, _) -> added_later(d), d, nothing)[:a] == [9.0]
end
if VERSION >= v"1.11-"
    @testset "deepcopy of a Memory" begin
        h = HasMemory(Memory{Float64}([3.0, 4.0]))
        dh = make_zero(h)
        autodiff(Reverse, Const(first_of), Active, Duplicated(h, dh))
        @test dh.data == [6.0, 0.0]
    end
end
