# On Julia 1.10, a copy of a whole struct whose first field has one byte lost the derivatives of its numbers.
using Enzyme, Test

struct WSCRecord{I, F}
    n::I
    x::F
end
struct WSCOuter{I, F}
    k::Int
    w::WSCRecord{I, F}
end
struct WSCTail{F}
    k::Int
    n::Bool
    x::F
end
mutable struct WSCBox{I, F}
    k::Int
    w::WSCRecord{I, F}
end
mutable struct WSCThree{I, F}
    k::Int
    t::NTuple{3, WSCRecord{I, F}}
end

# Julia does not know the type of the first field, so it makes the struct with a call at run time and copies the result.
wsc_record(::Type{I}, x) where {I} = WSCRecord{I, typeof(x)}(convert(I, Base.inferencebarrier(1)), x)
# The struct comes as an object of unknown type.
@noinline wsc_object(::Type{I}, x) where {I} = Base.inferencebarrier(WSCRecord{I, typeof(x)}(1, x))
wsc_known(::Type{I}, x) where {I} = wsc_object(I, x)::WSCRecord{I, typeof(x)}

wsc_result(I, x) = wsc_record(I, x).x^2
wsc_element(I, x) = (v = [wsc_record(I, x), wsc_record(I, 2x)]; v[1].x * v[2].x / 2)
@noinline wsc_outer(::Type{I}, x) where {I} = WSCOuter{I, typeof(x)}(1, wsc_known(I, x))
wsc_nested(I, x) = wsc_outer(I, x).w.x^2
@noinline wsc_tuple(::Type{I}, x) where {I} = (2, wsc_known(I, x), wsc_known(I, 2x))
wsc_in_tuple(I, x) = (t = wsc_tuple(I, x); t[2].x * t[3].x / 2)
wsc_set_field(::Type{I}, x) where {I} = (b = WSCBox{I, typeof(x)}(1, WSCRecord{I, typeof(x)}(1, 0)); b.w = wsc_known(I, x); b.w.x^2)
wsc_set_element(::Type{I}, x) where {I} = (v = Vector{WSCRecord{I, typeof(x)}}(undef, 3); v[2] = wsc_known(I, x); v[2].x^2)
# The index is a variable, so the distance from the start is not known.
@noinline function wsc_three(::Type{I}, x, i) where {I}
    r = WSCRecord{I, typeof(x)}(1, 1)
    return WSCThree{I, typeof(x)}(1, Base.setindex((r, r, r), wsc_known(I, x), i))
end
wsc_at_index(I, x) = wsc_three(I, x, Base.inferencebarrier(2)::Int).t[2].x^2
@noinline wsc_tail_object(x) = Base.inferencebarrier(WSCTail(1, true, x))
@noinline wsc_tail(x) = wsc_tail_object(x)::WSCTail{typeof(x)}
wsc_after_number(_, x) = wsc_tail(x).x^2

const WSC_FUNCTIONS = (
    wsc_result, wsc_element, wsc_nested, wsc_in_tuple, wsc_set_field, wsc_set_element, wsc_at_index, wsc_after_number,
)

# With bounds checks, Julia 1.10 copies the two new structs of this program into the vector as integers. Reverse stops there with
# an `EnzymeNoShadowError`, whatever type the first field has.
wsc_stops(f, F) = VERSION < v"1.11-" && Base.JLOptions().check_bounds == 1 && f === wsc_element && F === Float32

@testset "$f with $I and $F" for f in WSC_FUNCTIONS, I in (Bool, Int8, UInt8, Int32), F in (Float64, Float32)
    @test f(I, F(3)) == 9
    @test autodiff(Reverse, f, Active, Const(I), Active(F(3)))[1][2] == 6 broken = wsc_stops(f, F)
    @test autodiff(set_runtime_activity(Reverse), f, Active, Const(I), Active(F(3)))[1][2] == 6 broken = wsc_stops(f, F)
    @test autodiff(Forward, f, Const(I), Duplicated(F(3), F(1)))[1] == 6
    @test collect(autodiff(Forward, f, Const(I), BatchDuplicated(F(3), (F(1), F(2))))[1]) == [6, 12]
end

# An array of such structs
function wsc_scaled(v)
    w = [wsc_record(Bool, 2 * e.x) for e in v]
    s = 0.0
    for i in eachindex(w)
        s += i * w[i].x
    end
    return s
end
@testset "an array of new structs" begin
    v, d = [WSCRecord(true, x) for x in (3.0, 2.0, 1.0)], [WSCRecord(false, 0.0) for _ in 1:3]
    autodiff(Reverse, wsc_scaled, Active, Duplicated(v, d))
    @test [e.x for e in d] == [2.0, 4.0, 6.0]
end
