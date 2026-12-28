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
