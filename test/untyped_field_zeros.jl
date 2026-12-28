using Enzyme, Test

# Julia keeps a number in a field without a concrete type as an object of its own, and Reverse adds
# the derivative to the number in the shadow's object. `make_zero` took its zeros from compiled code,
# which returns one ready-made object each time. All such fields shared it, and so each got the sum of
# all derivatives; the next `make_zero` started with that sum. There was no error.
struct UntypedFields
    a
    b
end
struct RealFields
    a::Real
    b::Real
end
mutable struct UntypedMutable
    a
    b
end
struct TypedPart
    x::Float64
end
mutable struct TypedObject
    x::Float64
end

untyped_number(x::AbstractFloat) = Float64(x)
untyped_number(x::Complex) = Float64(real(x))
untyped_number(x::Union{TypedPart, TypedObject}) = x.x
untyped_number(x::Union{Tuple, NamedTuple}) = Float64(x[1])

untyped_sum(p, ::Type{T}) where {T} = 3.0 * untyped_number(p.a::T) + 5.0 * untyped_number(p.b::T)

@testset "$S with $(typeof(v))" for S in (UntypedFields, UntypedMutable), (v, w) in (
            (0.4, 0.7), (0.4, 0.4), (0.4f0, 0.7f0), (TypedPart(0.4), TypedPart(0.7)), (TypedPart(0.4), TypedPart(0.4)),
            ((0.4, 1), (0.7, 1)), ((; x = 0.4), (; x = 0.4)), (TypedObject(0.4), TypedObject(0.4)),
        )
    # Twice: the second derivative must not start with the values of the first.
    for _ in 1:2
        p = S(v, w)
        d = Enzyme.make_zero(p)
        autodiff(Reverse, untyped_sum, Active, Duplicated(p, d), Const(typeof(v)))
        @test untyped_number(d.a) == 3.0
        @test untyped_number(d.b) == 5.0
    end
end

real_sum(p) = 3.0 * (p.a::Float64) + 5.0 * (p.b::Float64)
@testset "gradient of $S" for S in (UntypedFields, RealFields, UntypedMutable)
    for _ in 1:2
        g = gradient(Reverse, real_sum, S(0.4, 0.7))[1]
        @test (g.a, g.b) == (3.0, 5.0)
    end
    g, h = gradient(Reverse, (p, q) -> real_sum(p) + 10.0 * real_sum(q), S(0.4, 0.7), S(0.4, 0.7))
    @test (g.a, g.b, h.a, h.b) == (3.0, 5.0, 30.0, 50.0)
end

# A loop chooses the field, so a call at run time stores the number and its zero.
function fields_set_in_a_loop(x, y, p)
    for (name, v) in ((:a, x), (:b, y))
        setproperty!(p, name, v)
    end
    return real_sum(p)
end
function fields_set_twice(x, y, p)
    for (name, v) in ((:a, x), (:b, y), (:a, 2.0 * y), (:b, 2.0 * x))
        setproperty!(p, name, v)
        name === :b && (p.c += real_sum(p))
    end
    return p.c
end
mutable struct UntypedSum
    a
    b
    c::Float64
end
mutable struct RealMutable
    a::Real
    b::Real
end
@testset "fields set in a loop: $(typeof(new()))" for new in (() -> UntypedMutable(nothing, nothing), () -> UntypedMutable(1.0, 2.0), () -> RealMutable(1, 2))
    for _ in 1:2
        d = Duplicated(new(), Enzyme.make_zero(new()))
        @test autodiff(Reverse, fields_set_in_a_loop, Active, Active(1.5), Active(2.5), d)[1][1:2] == (3.0, 5.0)
    end
end
@testset "fields set twice in a loop" for _ in 1:2
    d = Duplicated(UntypedSum(nothing, nothing, 0.0), UntypedSum(nothing, nothing, 0.0))
    # 3x + 5y + 3 * 2y + 5 * 2x
    @test autodiff(Reverse, fields_set_twice, Active, Active(1.5), Active(2.5), d)[1][1:2] == (13.0, 11.0)
end

copied_sum(p) = real_sum(deepcopy(p)) + 10.0 * real_sum(deepcopy(p))
@testset "a deep copy of $S" for S in (UntypedFields, UntypedMutable)
    for _ in 1:2
        g = gradient(Reverse, copied_sum, S(0.4, 0.7))[1]
        @test (g.a, g.b) == (33.0, 55.0)
    end
end

# An earlier read keeps the object with the shadow's number. A later store in a loop or a deep copy
# put a new object into the field, and the read's derivative was lost.
struct OneUntyped
    a
end
mutable struct OneUntypedMutable
    a
end
store_in_loop!(p, names, v) = (
    for name in names
        setproperty!(p, name, v)
    end; nothing
)
read_in_loop(p, names) = (
    s = 0.0; for name in names
        s += 3.0 * getfield(p, name)::Float64
    end; s
)
one_number(p) = p.a::Float64
function stored_twice(x, y, p, names)
    store_in_loop!(p, names, x)
    s = 3.0 * one_number(p)
    store_in_loop!(p, names, y)
    return s + 5.0 * one_number(p) + 2.0 * read_in_loop(p, names)
end
function multiplied_in_place(x, y, p, names)
    store_in_loop!(p, names, x)
    for _ in 1:3
        store_in_loop!(p, names, one_number(p) * y)
    end
    return one_number(p)
end
read_then_overwritten(p, names) = (s = 3.0 * one_number(p); store_in_loop!(p, names, 1.0); s)
read_and_copied(p, names) = 7.0 * one_number(p) + 5.0 * one_number(deepcopy(p)) + read_in_loop(p, names)
copied_number(x) = 3.0 * (deepcopy(Base.inferencebarrier(TypedPart(x)))::TypedPart).x

@testset "one untyped number, $(typeof(names)), runtime activity $rta" for names in ((:a,), [:a]), rta in (false, true)
    mode = set_runtime_activity(Reverse, rta)
    for (f, want) in ((stored_twice, (3.0, 11.0)), (multiplied_in_place, (2.5^3, 1.5 * 3 * 2.5^2)))
        d = Duplicated(OneUntypedMutable(nothing), OneUntypedMutable(nothing))
        @test autodiff(mode, f, Active, Active(1.5), Active(2.5), d, Const(names))[1][1:2] == want
    end
    for x in (1.5, 0.0)
        d = Enzyme.make_zero(OneUntypedMutable(x))
        autodiff(mode, read_then_overwritten, Active, Duplicated(OneUntypedMutable(x), d), Const(names))
        @test d.a == 3.0
        for S in (OneUntyped, OneUntypedMutable)
            p = S(x)
            d = Enzyme.make_zero(p)
            autodiff(mode, read_and_copied, Active, Duplicated(p, d), Const(names))
            @test d.a == 15.0
            @test p.a == x
        end
        @test autodiff(mode, copied_number, Active, Active(x))[1][1] == 3.0
    end
end

# With runtime activity, an inactive argument is its own shadow and must keep its numbers.
@testset "an inactive $S stays unchanged by a copy" for S in (OneUntyped, OneUntypedMutable)
    p = S(1.5)
    copied(p, x) = one_number(deepcopy(p)) * x
    @test autodiff(set_runtime_activity(Reverse), copied, Active, Duplicated(p, p), Active(2.0))[1][2] == 1.5
    @test p.a == 1.5
end

@noinline zero_object(@nospecialize(x)) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)
@noinline same_object(@nospecialize(x), @nospecialize(y)) = zero_object(x) == zero_object(y)
Base.@noinline untyped_named_tuple(x, y) = NamedTuple{(:a, :b), Tuple{Any, Any}}((x, y))

@testset "each place has its own zero: $(typeof(v))" for (v, w) in (
        (0.4, 0.7), (0.4, 0.4), (0.4f0, 0.7f0), (0.4 + 1.0im, 0.7 + 1.0im), (TypedPart(0.4), TypedPart(0.4)), ((0.4, 1.0), (0.7, 1.0)),
    )
    z = zero.(v isa TypedPart ? 0.0 : v)
    iszero_part(@nospecialize(x)) = x isa TypedPart ? x.x == 0 : x == z
    function check(@nospecialize(x), @nospecialize(y))
        @test iszero_part(x) && iszero_part(y)
        @test typeof(x) == typeof(v)
        @test !same_object(x, y)
    end
    for copy_if_inactive in (Val(false), Val(true))
        mz(x) = Enzyme.make_zero(x, copy_if_inactive)
        d = mz(UntypedFields(v, w)); check(d.a, d.b)
        d = mz(UntypedMutable(v, w)); check(d.a, d.b)
        check(mz(UntypedMutable(v, w)).a, mz(UntypedMutable(v, w)).a)
        d = mz(Any[v, w]); check(d[1], d[2])
        d = mz(Dict{Symbol, Any}(:a => v, :b => w)); check(d[:a], d[:b])
        check(mz(Ref{Any}(v))[], mz(Ref{Any}(w))[])
        check(mz(Core.Box(v)).contents, mz(Core.Box(w)).contents)
        d = mz(untyped_named_tuple(v, w)); check(d.a, d.b)
        d = mz(Core.svec(v, w)); check(d[1], d[2])
        d = mz((UntypedFields(v, 1), UntypedFields(v, 1))); check(d[1].a, d[2].a)
    end
    for zero! in (Enzyme.make_zero!, Enzyme.remake_zero!)
        d = UntypedMutable(v, w); zero!(d); check(d.a, d.b)
        d = Any[v, w]; zero!(d); check(d[1], d[2])
        d = Dict{Symbol, Any}(:a => v, :b => w); zero!(d); check(d[:a], d[:b])
        d = Any[untyped_named_tuple(v, w)]; zero!(d); check(d[1].a, d[1].b)
        d = Any[UntypedFields(v, w)]; zero!(d); check(d[1].a, d[1].b)
        d, e = Ref{Any}(v), Ref{Any}(w); zero!(d); zero!(e); check(d[], e[])
        d, e = Core.Box(v), Core.Box(w); zero!(d); zero!(e); check(d.contents, e.contents)
    end
end

@testset "one object in two fields keeps one shadow" begin
    o = TypedObject(0.4)
    d = Enzyme.make_zero(UntypedFields(o, o))
    @test d.a === d.b
    d = Enzyme.make_zero(UntypedFields(UntypedFields(o, 1.0), UntypedFields(o, 1.0)))
    @test d.a.a === d.b.a
end
