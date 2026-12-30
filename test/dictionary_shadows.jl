using Enzyme, Random, Test

# The shadow of a `Dict` from `make_zero` must have each value at the place of the table where the original has it: the
# derivative of `d[k]` takes the place from the original. It was made by inserting the entries again, so derivatives came to
# other keys. A lookup in an `IdDict` finds the value by its key.
place(k) = Base.ht_keyindex(Dict(k => 1.0), k)
keys_at(p, n) = first(Iterators.filter(k -> place(k) == p, 1:10_000), n)
function weighted(d, ks)
    s = 0.0
    for i in eachindex(ks)
        s += i * d[ks[i]]
    end
    return s
end
weighted_copy(d, ks) = weighted(copy(d), ks)
function squares(d, ks)
    s = 0.0
    for i in eachindex(ks)
        s += i * d[ks[i]][1]^2
    end
    return s
end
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
            ks = unique(rand(rng, 1:(10^6), n))
            right(shadow_after(weighted, D(k => rand(rng) for k in ks), ks), ks)
        end
    end
end

@testset "a reset leaves the places in an IdDict" begin
    d = IdDict{Any, Any}(k => 1.0 * k for k in 1:10)
    dd = make_zero(d)
    # So many deletions that the next `setindex!` would insert all entries again.
    while dd.ndel < (3 * length(dd.ht)) >> 2
        dd[1] = 0.0
        pop!(dd, 1)
    end
    for reset! in (make_zero!, remake_zero!)
        table, places = dd.ht, collect(keys(dd))
        foreach(k -> setindex!(dd.ht, 7.0, 2 * findfirst(j -> isassigned(table, 2j - 1) && table[2j - 1] === k, 1:(length(table) >> 1))), places)
        @test all(==(7.0), values(dd))
        reset!(dd)
        @test dd.ht === table && collect(keys(dd)) == places == collect(keys(dd))
        @test length(places) == 9 && all(iszero, values(dd))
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
    @test_throws "another key" autodiff(Reverse, Const(through_copied_key), Active, Duplicated(h, make_zero(h)))
    @test k == [1.5]
    # No error if no derivative is lost.
    counted(h) = length(deepcopy(h).dict) * h.key[1]
    dh = make_zero(h)
    autodiff(Reverse, Const(counted), Active, Duplicated(h, dh))
    @test dh.key == [1.0] && dh.dict[k] == [0.0]
    constant = HasKey([2.0], IdDict{Any, Any}(k => 1))
    from_key(h) = deepcopy(h).key[1]^2
    dh = make_zero(constant)
    autodiff(Reverse, Const(from_key), Active, Duplicated(constant, dh))
    @test dh.key == [4.0]
end

# Either dictionary can change after the copy. The derivative belongs to what was copied.
number(x::Float64) = x
number(x::Vector{Float64}) = x[1]
number(x::Tuple{Float64, Vector{Float64}}) = x[1] * x[2][1]
number(x::Tuple{Vector{Float64}}) = x[1][1]
number(x) = x isa Vector{Float64} ? x[1] : x isa Tuple{Float64, Vector{Float64}} ? x[1] * x[2][1] :
    x isa Tuple{Vector{Float64}} ? x[1][1] : x::Float64
from_vector(::Float64, y) = y[1]
from_vector(::Vector{Float64}, y) = y
from_vector(::Tuple{Float64, Vector{Float64}}, y) = (y[1], [1.0])
from_vector(::Tuple{Vector{Float64}}, y) = (y,)
replaced_in_copy(d, y, v) = (c = deepcopy(d); c[:a] = from_vector(v, y); 3 * number(c[:a]) + 5 * number(d[:a]))
replaced_in_original(d, y, v) = (c = deepcopy(d); d[:a] = from_vector(v, y); 3 * number(c[:a]) + 5 * number(d[:a]))
added_to_both(d, y, v) = (c = deepcopy(d); c[:b] = from_vector(v, y); d[:b] = v; 3 * number(c[:b]) + 5 * number(c[:a]))
function grown(d, y, v)
    c = deepcopy(d)
    for i in 1:20
        c[Symbol(:k, i)] = from_vector(v, y)
    end
    return 3 * number(c[:a]) + 5 * number(c[:k7])
end
deleted_in_original(d, y, v) = (c = deepcopy(d); delete!(d, :a); 3 * number(c[:a]) + 5 * y[1])
taken_from_copy(d, y, v) = (c = deepcopy(d); x = pop!(c, :a); 3 * number(x) + 5 * y[1])
constant_in_copy(d, y, v) = (c = deepcopy(d); c[:a] = v; 3 * number(c[:a]) + 5 * y[1] + 0 * number(c[:z]))
constant_in_original(d, y, v) = (c = deepcopy(d); d[:a] = v; 3 * number(c[:a]) + 5 * y[1])
copied_twice(d, y, v) = (b = deepcopy(d); c = deepcopy(d); d[:a] = from_vector(v, y); 1 * number(b[:a]) + 2 * number(c[:a]) + 5 * number(d[:a]))
# Whether the derivative of the value that was at `:a` is `da`. `slot` is its place in the table now, also after a
# `delete!`, and `shadow` what was there at first.
has_derivative(::Float64, slot, shadow, da) = slot == da
has_derivative(::Vector{Float64}, slot, shadow, da) = shadow == [da]
has_derivative(a::Tuple{Float64, Vector{Float64}}, slot, shadow, da) = slot[1] == da * a[2][1] && shadow[2] == [da * a[1]]
has_derivative(::Tuple{Vector{Float64}}, slot, shadow, da) = shadow[1] == [da]
changes = (
    (replaced_in_copy, 5.0, 3.0), (replaced_in_original, 3.0, 5.0), (constant_in_copy, 0.0, 5.0), (constant_in_original, 3.0, 5.0),
    (added_to_both, 5.0, 3.0), (grown, 3.0, 5.0), (deleted_in_original, 3.0, 5.0), (taken_from_copy, 3.0, 5.0),
    (copied_twice, 3.0, 5.0),
)
with_array = (2.0, [1.0])
@testset "changes after the deepcopy, $E values $(typeof(a)), $(runtime ? "with" : "without") runtime activity" for (E, a) in (
            (Float64, 2.0), (Any, 2.0), (Vector{Float64}, [2.0]), (Any, [2.0]), (typeof(with_array), with_array), (Any, with_array),
            (Tuple{Vector{Float64}}, ([2.0],)), (Any, ([2.0],)),
        ), runtime in (false, true)
    @testset "$f" for (f, da, dy) in (runtime ? changes[1:4] : changes)
        # Enzyme stops with an error if the program reads a slot of a table for `Any` and clears it later, also without a copy.
        f === taken_from_copy && E === Any && continue
        d, y, constant = Dict{Symbol, E}(:a => a, :z => deepcopy(a)), [4.0], deepcopy(a)
        dd, sy = make_zero(d), [0.0]
        table, at, shadow = dd.vals, Base.ht_keyindex(d, :a), dd[:a]
        autodiff(runtime ? set_runtime_activity(Reverse) : Reverse, Const(f), Active, Duplicated(d, dd), Duplicated(y, sy), Const(constant))
        @test sy == [dy]
        @test has_derivative(a, isassigned(table, at) ? table[at] : nothing, shadow, da)
        @test constant == a && y == [4.0]
    end
end

# The copy of such a key is another key.
mutable struct Key
    name::Int
end
struct ByKey{E}
    key::Key
    dict::Dict{Key, E}
end
value_of_key(h) = (c = deepcopy(h); 3 * number(c.dict[c.key]))
@testset "keys that are other objects in the copy, $E values $(typeof(a))" for (E, a) in (
        (Float64, 2.0), (Any, 2.0), (Vector{Float64}, [2.0]), (Tuple{Float64, Vector{Float64}}, (2.0, [1.0])),
    )
    key = Key(1)
    h = ByKey{E}(key, Dict{Key, E}(key => a))
    @test_throws "another key" autodiff(Reverse, Const(value_of_key), Active, Duplicated(h, make_zero(h)))
end

struct Holder
    list::Vector{Dict{Symbol, Any}}
    pair::Tuple{Float64, Dict{Symbol, Vector{Float64}}}
end
nested(h) = (c = deepcopy(h); (c.list[1][:in]::Dict{Symbol, Float64})[:x] * c.pair[2][:y][1])
built(x) = (d = Dict(:a => [x], :b => [2x]); c = deepcopy(d); c[:a][1] * c[:b][1])
built_numbers(x) = (d = Dict{Symbol, Any}(:a => x, :b => 2x); c = deepcopy(d); (c[:a]::Float64) * (c[:b]::Float64))
tuples(d) = (c = deepcopy(d); c[:a][1] * c[:a][2][1])
@testset "dictionaries inside of other values" begin
    inner = Dict{Symbol, Float64}(:x => 3.0)
    h = Holder([Dict{Symbol, Any}(:in => inner)], (1.0, Dict(:y => [5.0])))
    dh = make_zero(h)
    autodiff(Reverse, Const(nested), Active, Duplicated(h, dh))
    @test dh.list[1][:in][:x] == 5.0 && dh.pair[2][:y] == [3.0]
    @test autodiff(Reverse, Const(built), Active, Active(3.0))[1][1] == 12.0
    @test autodiff(Reverse, Const(built_numbers), Active, Active(3.0))[1][1] == 12.0
    # A number beside an array, in the table and in an object of its own.
    for d in (Dict(:a => (3.0, [5.0])), Dict{Symbol, Any}(:a => (3.0, [5.0])))
        f = valtype(d) === Any ? (d -> (t = deepcopy(d)[:a]::Tuple{Float64, Vector{Float64}}; t[1] * t[2][1])) : tuples
        dd = make_zero(d)
        autodiff(Reverse, Const(f), Active, Duplicated(d, dd))
        @test dd[:a] == (5.0, [3.0])
    end
end
# A field without a concrete type holds its number in an object.
struct Untyped
    a::Any
    v::Vector{Float64}
end
struct Settings
    tolerance::Union{Nothing, Float64}
    v::Vector{Float64}
end
of_untyped_pair(d) = 3 * (deepcopy(d)[:a].a::Tuple{Float64, Vector{Float64}})[1]
of_built_settings(x) = (d = Dict{Symbol, Any}(); d[:a] = Settings(x, [1.0]); 3 * ((deepcopy(d)[:a]::Settings).tolerance::Float64))
read_and_replaced(d, y, v) = (c = deepcopy(d); s = 3 * number(c[:a]); d[:a] = v isa Tuple{Float64, Vector{Float64}} ? (1.0, y) : (y,); s)
between_copies(d, y) = (b = deepcopy(d); d[:a] = (y[1], y); c = deepcopy(d); number(b[:a]) + 10 * number(c[:a]))
other_type(d, y) = (c = deepcopy(d); d[:a] = y; 3 * (c[:a]::Float64))
struct Weighted
    a::Any
    t::Float64
end
of_weighted(d) = (s = deepcopy(d)[:a]::Weighted; 3 * (s.a::Float64) + 5 * s.t)
both_weighted(d) = (c = deepcopy(d); 7 * ((d[:a]::Weighted).a::Float64) + 3 * ((c[:a]::Weighted).a::Float64) + 2 * (d[:a]::Weighted).t)
built_weighted(x) = (d = Dict{Symbol, Any}(); d[:a] = Weighted(x, x); s = deepcopy(d)[:a]::Weighted; 3 * (s.a::Float64) + 5 * s.t)
beside_constant(x) = (d = Dict{Symbol, Any}(); d[:a] = Weighted(1.0, x); s = deepcopy(d)[:a]::Weighted; 3 * (s.a::Float64) * s.t)
function moved_weighted(d, e)
    s = e[:a]::Weighted
    u = s.a::Float64
    d[:b] = s
    return 3 * ((deepcopy(d)[:b]::Weighted).a::Float64) + 7 * u
end
two_weighted(v) = 3 * ((v[1]::Weighted).a::Float64) + 5 * ((v[2]::Weighted).a::Float64)
lost_weighted(d, y) = (c = deepcopy(d); d[:a] = y; 3 * ((c[:a]::Weighted).a::Float64))
same_weighted(d, y) = (c = deepcopy(d); d[:a] = Weighted(y[1], y[1]); 3 * ((c[:a]::Weighted).a::Float64) + 5 * (c[:a]::Weighted).t)
nested_number(d) = ((d[:a]::Weighted).a::Untyped).a::Float64
read_then_copy(d) = 7 * nested_number(d) + 5 * nested_number(deepcopy(d))
copy_then_read(d) = (c = deepcopy(d); 7 * nested_number(d) + 5 * nested_number(c))
# The copy of the value that was read, and not of its dictionary.
copy_of_read(d) = (s = d[:a]::Weighted; 7 * (s.a::Float64) + 3 * (deepcopy(s).a::Float64) + 2 * s.t)
struct WithRef
    r::Base.RefValue{Any}
end
ref_in_value(h) = 3 * (deepcopy(h).r[]::Vector{Float64})[1]
ref_alone(r) = 3 * (deepcopy(r)[]::Vector{Float64})[1]
ref_in_dictionary(d) = 3 * ((deepcopy(d)[:a]::Base.RefValue{Any})[]::Vector{Float64})[1]
ref_to_dictionary(h) = 3 * (deepcopy(h).r[]::Dict{Symbol, Vector{Float64}})[:a][1]
ref_to_weighted(h) = 3 * ((deepcopy(h).r[]::Weighted).a::Float64)
# A number beside another type in a field of a value without a number that Enzyme knows of.
nested_union(d) = 3 * (((deepcopy(d)[:a]::Weighted).a::Settings).tolerance::Float64)
# Julia stores these immutable values as objects, although their type is concrete.
struct Node
    x::Float64
    next::Union{Nothing, Node}
end
struct Unfinished
    x::Float64
    v::Vector{Float64}
    Unfinished(x) = new(x)
    Unfinished(x, v) = new(x, v)
end
struct Lazy
    x::Float64
    d::Dict{Symbol, Vector{Float64}}
    Lazy(x) = new(x)
    Lazy(x, d) = new(x, d)
end
dictionary_in_lazy(y) = (v = [Lazy(1.0, Dict(:a => y))]; 3 * deepcopy(v)[1].d[:a][1])
copy_from_lazies(v) = 3 * deepcopy(v)[1].d[:a][1] + 2 * v[1].d[:a][1]
built_node(x) = (d = Dict{Symbol, Node}(); d[:a] = Node(x, Node(2x, nothing)); c = deepcopy(d)[:a]; 5 * c.x + 3 * (c.next::Node).x)
built_node_before_copy(x) = (d = Dict{Symbol, Node}(); d[:a] = Node(x, Node(2x, nothing)); c = deepcopy(d); u = d[:a]; 5 * u.x + 3 * (u.next::Node).x + length(c))
copied_node(x) = 5 * (deepcopy(Node(x, nothing))::Node).x
read_other_node(d) = 7 * d[:a].x + 5 * deepcopy(d)[:b].x
read_both_nodes(d) = (u = d[:a]; c = deepcopy(d)[:a]; 7 * u.x + 5 * c.x + 3 * (c.next::Node).x + 2 * (u.next::Node).x)
nodes_after_store(d, y) = (c = deepcopy(d); d[:a] = Node(y[1], nothing); 3 * c[:a].x + 5 * d[:a].x)
of_unfinished(d) = (c = deepcopy(d); 7 * d[:a].x + 3 * c[:a].x + 2 * c[:b].x * c[:b].v[1])
# A field whose name is only known at run time. Julia finds it without a call if all fields have the same type.
mutable struct Record
    n::Float64
    s::Any
    k::Int
end
struct Beside
    v::Vector{Float64}
    t::Float64
end
by_name(p, name) = (s = getfield(p, name)::Weighted; 3 * (s.a::Float64) + 5 * s.t)
first_number(t) = t[1].a::Float64
splat_beside(d) = Base.inferencebarrier(first_number)((d[:a], d[:b]...))::Float64
by_index(p, i) = (s = getfield(p, i)::Weighted; 3 * (s.a::Float64) + 5 * s.t)
copy_by_name(p, name) = (s = deepcopy(getfield(p, name)::Weighted); 3 * (s.a::Float64) + 5 * s.t)
array_by_name(p, name) = (s = getfield(p, name)::Beside; 3 * s.v[1] + 5 * s.t)
mutable struct Cycle
    a::Any
    w::Vector{Float64}
end
through_cycle(x) = (m = Cycle(nothing, [x]); m.a = Weighted((x, m), x); c = deepcopy(m); c.w[1]^2 + 3 * (c.a::Weighted).t)
struct Option
    n::Union{Nothing, Int}
    t::Float64
end
other_option(d, y) = (c = deepcopy(d); d[:a] = Option(3, y[1]); 3 * c[:a].t)
other_field(d, y) = (c = deepcopy(d); d[:a] = Settings(nothing, y); 3 * (c[:a].tolerance::Float64))
read_twice(d) = 7 * (d[:a].a::Float64) + 5 * (deepcopy(d)[:a].a::Float64)
in_tuple(x) = (
    d = Dict{Symbol, Any}(); d[:p] = (x, Dict(:y => [x]));
    t = deepcopy(d)[:p]::Tuple{Float64, Dict{Symbol, Vector{Float64}}}; t[1] * t[2][:y][1]
)
struct Tagged <: DenseMatrix{Float64}
    data::Matrix{Float64}
    aux::Dict{Symbol, Vector{Float64}}
end
Base.size(t::Tagged) = size(t.data)
Base.getindex(t::Tagged, i::Int...) = t.data[i...]
tagged(t) = deepcopy(t).aux[:a][1]^2
struct Shared
    w::Vector{Float64}
    by::IdDict{Vector{Float64}, Vector{Float64}}
end
of_shared(p) = sum(abs2, deepcopy(p).w)
of_settings(d) = (deepcopy(d)[:a]::Settings).v[1]^2
union_in_copy(d) = (c = deepcopy(d); v = c[:a]::Float64; c[:a] = missing; 3 * v)
union_in_original(d) = (c = deepcopy(d); d[:a] = missing; 3 * (c[:a]::Float64))
union_field(d) = (c = deepcopy(d); v = pop!(c, :a); 3 * (v.tolerance::Float64))
replaced_in_iddict(d, y) = (c = deepcopy(d); d[:a] = y; 3 * c[:a][1] + 5 * d[:a][1])
two_keys(d) = (c = deepcopy(d); c[:a][1] * c[:b][1])
of_mixed(t) = (c = deepcopy(t); c[1] * c[2][:a][1])
@testset "derivatives in and beside the values of a dictionary" begin
    d = Dict(:a => Untyped(2.0, [1.0]))
    dd = make_zero(d)
    autodiff(Reverse, Const(read_twice), Active, Duplicated(d, dd))
    @test dd[:a].a == 12.0 && d[:a].a == 2.0
    for D in (Dict, IdDict)
        d = D(:a => Untyped((2.0, [1.0]), [1.0]))
        dd = make_zero(d)
        autodiff(Reverse, Const(of_untyped_pair), Active, Duplicated(d, dd))
        @test dd[:a].a == (3.0, [0.0]) && d[:a].a == (2.0, [1.0])
    end
    @test autodiff(Reverse, Const(in_tuple), Active, Active(3.0))[1][1] == 6.0
    @test autodiff(Reverse, Const(of_built_settings), Active, Active(2.0))[1][1] == 3.0
    # The shadows fit the dictionaries after the call, so a second one is right too.
    for a in (([2.0],), (2.0, [1.0])), E in (typeof(a), Any)
        d, y, sy = Dict{Symbol, E}(:a => a), [4.0], [0.0]
        dd = make_zero(d)
        for want in (0.0, 3.0)
            autodiff(Reverse, Const(read_and_replaced), Active, Duplicated(d, dd), Duplicated(y, sy), Const(a))
            @test sy == [want]
        end
    end
    for E in (Tuple{Float64, Vector{Float64}}, Any)
        d, y, sy = Dict{Symbol, E}(:a => (2.0, [3.0])), [4.0], [0.0]
        dd = make_zero(d)
        table, at, shadow = dd.vals, Base.ht_keyindex(d, :a), dd[:a]
        autodiff(Reverse, Const(between_copies), Active, Duplicated(d, dd), Duplicated(y, sy))
        @test table[at][1] == 3.0 && shadow[2] == [2.0] && sy == [80.0]
    end
    for E in (Weighted, Any), (f, want) in ((of_weighted, (3.0, 5.0)), (both_weighted, (10.0, 2.0)))
        d = Dict{Symbol, E}(:a => Weighted(2.0, 1.0))
        dd = make_zero(d)
        autodiff(Reverse, Const(f), Active, Duplicated(d, dd))
        @test (dd[:a].a, dd[:a].t) == want && d[:a] == Weighted(2.0, 1.0)
        # Julia can use one object for every zero that a function returns. Nothing may change the number in it.
        @test all(x -> Base.invokelatest(make_zero, x) === 0.0, Any[1.0, 2.0])
    end
    @test autodiff(Reverse, Const(built_weighted), Active, Active(2.0))[1][1] == 8.0
    @test autodiff(Reverse, Const(beside_constant), Active, Active(2.0))[1][1] == 3.0 && beside_constant(2.0) == 6.0
    d, e = Dict{Symbol, Any}(), Dict{Symbol, Any}(:a => Weighted(2.0, 1.0))
    de = make_zero(e)
    autodiff(Reverse, Const(moved_weighted), Active, Duplicated(d, make_zero(d)), Duplicated(e, de))
    @test de[:a] == Weighted(10.0, 0.0)
    # Each read has a shadow of its own, also without a dictionary.
    v = Any[Weighted(2.0, 1.0), Weighted(4.0, 1.0)]
    for _ in 1:2
        dv = make_zero(v)
        autodiff(Reverse, Const(two_weighted), Active, Duplicated(v, dv))
        @test dv == [Weighted(3.0, 0.0), Weighted(5.0, 0.0)]
    end
    # A value without a number of its own keeps its object, also if a read has it.
    for f in (read_then_copy, copy_then_read), E in (Weighted, Any)
        d = Dict{Symbol, E}(:a => Weighted(Untyped(2.0, [1.0]), 1.0))
        dd = make_zero(d)
        autodiff(Reverse, Const(f), Active, Duplicated(d, dd))
        @test nested_number(dd) == 12.0 && nested_number(d) == 2.0
    end
    for E in (Weighted, Any)
        d = Dict{Symbol, E}(:a => Weighted(2.0, 1.0))
        dd = make_zero(d)
        autodiff(Reverse, Const(copy_of_read), Active, Duplicated(d, dd))
        @test dd[:a] == Weighted(10.0, 2.0)
    end
    # A `Ref` of the program, and not one that Enzyme uses for the derivative of a number.
    for mode in (Reverse, set_runtime_activity(Reverse))
        r = Ref{Any}([2.0])
        for (f, x) in ((ref_in_value, WithRef(r)), (ref_alone, r), (ref_in_dictionary, Dict(:a => r)), (ref_in_dictionary, Dict{Symbol, Any}(:a => r)))
            dx = make_zero(x)
            autodiff(mode, Const(f), Active, Duplicated(x, dx))
            dr = dx isa WithRef ? dx.r : dx isa Dict ? dx[:a] : dx
            @test dr[] == [3.0] && r[] == [2.0]
        end
    end
    h = WithRef(Ref{Any}(Dict(:a => [2.0])))
    dh = make_zero(h)
    autodiff(Reverse, Const(ref_to_dictionary), Active, Duplicated(h, dh))
    @test dh.r[][:a] == [3.0]
    h = WithRef(Ref{Any}(Weighted(2.0, 1.0)))
    dh = make_zero(h)
    autodiff(Reverse, Const(ref_to_weighted), Active, Duplicated(h, dh))
    @test dh.r[] == Weighted(3.0, 0.0)
    d = Dict{Symbol, Any}(:a => Weighted(Settings(2.0, [1.0]), 1.0))
    dd = make_zero(d)
    autodiff(Reverse, Const(nested_union), Active, Duplicated(d, dd))
    @test dd[:a].a.tolerance == 3.0
    # Enzyme gives the derivative of a value that the function makes the wrong type, so the copy cannot have a derivative.
    @test_throws "as objects of their own" autodiff(Reverse, Const(built_node), Active, Active(2.0))
    @test autodiff(Reverse, Const(built_node_before_copy), Active, Active(2.0))[1][1] == 11.0
    # On Julia 1.10 the rule for the array stops first, with another message.
    @test_throws AssertionError autodiff(Reverse, Const(dictionary_in_lazy), Active, Duplicated([2.0], [0.0]))
    # The call of `deepcopy` can stop before the rule does.
    @test_throws Union{AssertionError, UndefRefError} autodiff(Reverse, Const(copied_node), Active, Active(2.0))
    # With runtime activity, only the same object is inactive, and not another one with the same content.
    n, other = Base.inferencebarrier(Node)(0.0, nothing), Base.inferencebarrier(Node)(0.0, nothing)
    @test_throws "as objects of their own" Enzyme.accumulate_copy!(other, Ref(Node(5.0, nothing)), n, Val(true))
    @test Enzyme.accumulate_copy!(n, Ref(Node(5.0, nothing)), n, Val(true)) === nothing
    @test_throws "as objects of their own" Enzyme.accumulate_copy!(Ref(other), Ref(Node(5.0, nothing)), n, Val(false))
    v = [Lazy(1.0, Dict(:a => [2.0]))]
    dv = make_zero(v)
    autodiff(Reverse, Const(copy_from_lazies), Active, Duplicated(v, dv))
    @test dv[1].d[:a] == [5.0]
    for mode in (Reverse, set_runtime_activity(Reverse))
        d = Dict(:a => Node(1.0, Node(2.0, nothing)), :b => Node(3.0, nothing))
        dd = make_zero(d)
        autodiff(mode, Const(read_other_node), Active, Duplicated(d, dd))
        @test (dd[:a].x, dd[:b].x) == (7.0, 5.0)
        dd = make_zero(d)
        autodiff(mode, Const(read_both_nodes), Active, Duplicated(d, dd))
        @test (dd[:a].x, (dd[:a].next::Node).x) == (12.0, 5.0)
        d = Dict(:a => Unfinished(1.0), :b => Unfinished(2.0, [3.0]))
        dd = make_zero(d)
        autodiff(mode, Const(of_unfinished), Active, Duplicated(d, dd))
        @test (dd[:a].x, dd[:b].x, dd[:b].v) == (10.0, 6.0, [4.0])
    end
    # The derivative of the copied value stays in its own shadow, as for an array.
    d, y, sy = Dict(:a => Node(1.0, nothing)), [4.0], [0.0]
    dd = make_zero(d)
    shadow = dd[:a]
    autodiff(Reverse, Const(nodes_after_store), Active, Duplicated(d, dd), Duplicated(y, sy))
    @test shadow.x == 3.0 && sy == [5.0]
    # The second call adds to the derivative of the first.
    d = Dict{Symbol, Any}(:a => Weighted(2.0, 1.0), :b => (1.0, 2.0))
    dd = make_zero(d)
    for i in 1:2
        autodiff(Reverse, Const(splat_beside), Active, Duplicated(d, dd))
        @test dd[:a] == Weighted(1.0 * i, 0.0) && dd[:b] == (0.0, 0.0)
    end
    for (f, key) in ((by_name, :s), (by_index, 2), (copy_by_name, :s))
        p = Record(1.0, Weighted(2.0, 1.0), 1)
        dp = make_zero(p)
        for i in 1:2
            autodiff(Reverse, Const(f), Active, Duplicated(p, dp), Const(key))
            @test dp.s == Weighted(3.0 * i, 5.0 * i)
        end
    end
    for (f, x, want) in ((by_name, Weighted(2.0, 1.0), i -> (3.0 * i, 5.0 * i)), (array_by_name, Beside([2.0], 1.0), i -> ([3.0 * i], 5.0 * i)))
        p = Record(1.0, x, 1)
        dp, dq = make_zero(p), make_zero(p)
        for i in 1:2
            autodiff(Reverse, Const(f), Active, BatchDuplicated(p, (dp, dq)), Const(:s))
            @test all(d -> (getfield(d.s, 1), d.s.t) == want(i), (dp, dq))
        end
    end
    for E in (Weighted, Any)
        d = Dict{Symbol, E}(:a => Weighted(2.0, 1.0))
        dd, de = make_zero(d), make_zero(d)
        autodiff(Reverse, Const(both_weighted), Active, BatchDuplicated(d, (dd, de)))
        @test dd[:a] == de[:a] == Weighted(10.0, 2.0)
    end
    @test autodiff(Reverse, Const(through_cycle), Active, Active(2.0))[1][1] == 7.0
    d, y = Dict{Symbol, Any}(:a => Weighted(2.0, 1.0)), [4.0]
    @test_throws "something else than a number" autodiff(Reverse, Const(lost_weighted), Active, Duplicated(d, make_zero(d)), Duplicated(y, [0.0]))
    d, sy = Dict{Symbol, Any}(:a => Weighted(2.0, 1.0)), [0.0]
    dd = make_zero(d)
    autodiff(Reverse, Const(same_weighted), Active, Duplicated(d, dd), Duplicated(y, sy))
    @test dd[:a] == Weighted(3.0, 5.0) && sy == [0.0]
    d, sy = Dict(:a => Option(nothing, 2.0)), [0.0]
    dd = make_zero(d)
    autodiff(Reverse, Const(other_option), Active, Duplicated(d, dd), Duplicated(y, sy))
    @test dd[:a].t == 3.0 && sy == [0.0]
    d, y = Dict(:a => Settings(2.0, [1.0])), [4.0]
    @test_throws "something else than a number" autodiff(Reverse, Const(other_field), Active, Duplicated(d, make_zero(d)), Duplicated(y, [0.0]))
    d, y = Dict{Symbol, Any}(:a => 2.0), [4.0]
    @test_throws "something else than a number" autodiff(Reverse, Const(other_type), Active, Duplicated(d, make_zero(d)), Duplicated(y, [0.0]))
    t = Tagged(ones(1, 1), Dict(:a => [3.0]))
    dt = make_zero(t)
    autodiff(Reverse, Const(tagged), Active, Duplicated(t, dt))
    @test dt.aux[:a] == [6.0]
    # The copy has another key, but the derivative of the value is moved for the field.
    w = [2.0]
    p = Shared(w, IdDict(w => w))
    dp = make_zero(p)
    autodiff(Reverse, Const(of_shared), Active, Duplicated(p, dp))
    @test dp.w == [4.0]
    for tolerance in (nothing, 0.5), D in (Dict, IdDict)
        d = D{Symbol, Any}(:a => Settings(tolerance, [3.0]))
        dd = make_zero(d)
        autodiff(Reverse, Const(of_settings), Active, Duplicated(d, dd))
        @test dd[:a].v == [6.0]
    end
    # A number that shares its slot, or its field, with another type.
    for f in (union_in_copy, union_in_original)
        d = Dict{Symbol, Union{Missing, Float64}}(:a => 2.0)
        dd = make_zero(d)
        at = Base.ht_keyindex(d, :a)
        autodiff(Reverse, Const(f), Active, Duplicated(d, dd))
        @test dd.vals[at] == 3.0
    end
    d = Dict(:a => Settings(2.0, [1.0]))
    dd = make_zero(d)
    autodiff(Reverse, Const(union_field), Active, Duplicated(d, dd))
    @test dd[:a].tolerance == 3.0
    d, y, sy = IdDict(:a => [2.0]), [4.0], [0.0]
    dd = make_zero(d)
    shadow = dd[:a]
    autodiff(Reverse, Const(replaced_in_iddict), Active, Duplicated(d, dd), Duplicated(y, sy))
    @test shadow == [3.0] && sy == [5.0]
    d = Dict(:a => w, :b => w)
    dd = make_zero(d)
    autodiff(Reverse, Const(two_keys), Active, Duplicated(d, dd))
    @test dd[:a] === dd[:b] && dd[:a] == [4.0]
    t = (2.0, Dict(:a => [3.0]))
    dt = Ref(make_zero(t))
    autodiff(Reverse, Const(of_mixed), Active, MixedDuplicated(t, dt))
    @test dt[][1] == 3.0 && dt[][2][:a] == [2.0]
end
@testset "several shadows and runtime activity" begin
    d = Dict(:a => [3.0])
    dd = (make_zero(d), make_zero(d))
    autodiff(Reverse, Const(squares_deepcopy), Active, BatchDuplicated(d, dd), Const([:a]))
    @test all(x -> x[:a] == [6.0], dd)
    for d in (Dict{Symbol, Any}(:a => 3.0, :b => 4.0), IdDict{Symbol, Any}(:a => 3.0, :b => 4.0))
        dd = make_zero(d)
        # The shadow of an inactive value is the value.
        dd[:b] = d[:b]
        f(d) = (c = deepcopy(d); (c[:a]::Float64)^2 * (c[:b]::Float64))
        autodiff(set_runtime_activity(Reverse), Const(f), Active, Duplicated(d, dd))
        @test dd[:a] == 24.0 && dd[:b] == 4.0
        @test d[:a] == 3.0 && d[:b] == 4.0
    end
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
