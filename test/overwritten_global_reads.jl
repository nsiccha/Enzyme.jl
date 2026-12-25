using Enzyme, LinearAlgebra, Test

# A function that stores into an array which it has from a global, while the same array is passed
# as `Const`.
#
# What Enzyme reads from a global is constant, so nothing stored there has a derivative. Where the
# function read it back through the `Const` argument, the gradient was zero without an error. The
# derivative now raises. It does not where the global refers to another array, or where the
# function reads each element before it stores there.

const OGRError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct OGRFields
    n::Int
    a::Vector{Float64}
    m::Matrix{Float64}
end
mutable struct OGRUnset
    n::Int
    a::Vector{Float64}
    OGRUnset(n) = new(n)
end
mutable struct OGROuter
    n::Int
    inner::OGRFields
end

const OGR_REF = Ref(zeros(5))
const OGR_ARRAY = zeros(5)
const OGR_FIELDS = OGRFields(1, zeros(5), zeros(2, 3))
struct OGRHolder
    n::Int
    a::Vector{Float64}
    r::Base.RefValue{Vector{Float64}}
end
const OGR_HOLDER = OGRHolder(1, zeros(5), Ref(zeros(5)))
const OGR_OUTER = OGROuter(1, OGR_FIELDS)
const OGR_UNSET = OGRUnset(1)
const OGR_TUPLE = (u = zeros(5), v = zeros(5))
const OGR_SMALL = Ref(zeros(Float32, 5))
const OGR_LATER = Ref{Union{Nothing, Vector{Float64}}}(nothing)
global ogr_typed::Vector{Float64} = zeros(5)

function ogr_sum(W)
    s = 0.0
    for i in eachindex(W)
        s += W[i]^2
    end
    return s
end
function ogr_fill!(h, x)
    for i in eachindex(x)
        h[i] = 2 * x[i]
    end
    return nothing
end
@noinline ogr_fill_far!(x) = ogr_fill!(OGR_REF[], x)
@noinline ogr_fill_further!(x) = ogr_fill_far!(x)
@noinline ogr_fill_given!(h, x) = ogr_fill!(h, x)

# The gradient is `8x` if the global and `W` are one array, and zero if they are two.
ogr_ref(W, x) = (ogr_fill!(OGR_REF[], x); ogr_sum(W))
ogr_array(W, x) = (ogr_fill!(OGR_ARRAY, x); ogr_sum(W))
ogr_field(W, x) = (ogr_fill!(OGR_FIELDS.a, x); ogr_sum(W))
ogr_matrix(W, x) = (ogr_fill!(OGR_FIELDS.m, x); ogr_sum(W))
ogr_outer(W, x) = (ogr_fill!(OGR_OUTER.inner.a, x); ogr_sum(W))
ogr_tuple(W, x) = (ogr_fill!(OGR_TUPLE.v, x); ogr_sum(W))
ogr_global(W, x) = (ogr_fill!(ogr_typed, x); ogr_sum(W))
ogr_far(W, x) = (ogr_fill_far!(x); ogr_sum(W))
ogr_further(W, x) = (ogr_fill_further!(x); ogr_sum(W))
ogr_given(W, x) = (ogr_fill_given!(OGR_ARRAY, x); ogr_sum(W))
# The array, or the object that refers to it, is what a function returns that is not inlined.
@noinline ogr_the_array(x) = OGR_ARRAY
@noinline ogr_the_array_further(x) = ogr_the_array(x)
@noinline ogr_the_fields(x) = OGR_FIELDS
@noinline ogr_the_tuple(x) = OGR_TUPLE
@noinline ogr_the_holder(x) = OGR_HOLDER
@noinline ogr_the_holder_further(x) = ogr_the_holder(x)
@noinline ogr_one_of_two(x) = x[1] > 0 ? OGR_ARRAY : OGR_TUPLE.u
ogr_returned(W, x) = (ogr_fill!(ogr_the_array(x), x); ogr_sum(W))
ogr_returned_further(W, x) = (ogr_fill!(ogr_the_array_further(x), x); ogr_sum(W))
ogr_returned_object(W, x) = (ogr_fill!(ogr_the_fields(x).a, x); ogr_sum(W))
ogr_returned_tuple(W, x) = (ogr_fill!(ogr_the_tuple(x).v, x); ogr_sum(W))
ogr_returned_struct(W, x) = (ogr_fill!(ogr_the_holder(x).a, x); ogr_sum(W))
ogr_returned_struct_further(W, x) = (ogr_fill!(ogr_the_holder_further(x).a, x); ogr_sum(W))
ogr_returned_one(W, x) = (ogr_fill!(ogr_one_of_two(x), x); ogr_sum(W))
ogr_broadcast(W, x) = (OGR_REF[] .= 2 .* x; ogr_sum(W))
ogr_held(W, x) = (ogr_fill!(OGR_REF[], x); ogr_sum(W[1]))
# Reads all of `W` first: the gradient is that of `sum(W .* x)`.
function ogr_first(W, x)
    s = 0.0
    for i in eachindex(x)
        s += W[i] * x[i]
    end
    ogr_fill!(OGR_REF[], x)
    return s
end
# Stores nothing with a derivative.
ogr_plain(W, x) = (fill!(OGR_REF[], 3.0); ogr_sum(W) * x[1])
# Sets the global before it uses it.
function ogr_sets(W, x)
    OGR_UNSET.a = zeros(length(x))
    ogr_fill!(OGR_UNSET.a, x)
    return ogr_sum(W) * x[1]
end
# Only uses what is set.
function ogr_checks(W, x)
    isdefined(OGR_UNSET, :a) && ogr_fill!(OGR_UNSET.a, x)
    return ogr_sum(W) * x[1]
end
# Writes only once there is a buffer.
function ogr_later(W, x)
    buffer = OGR_LATER[]
    buffer === nothing || ogr_fill!(buffer::Vector{Float64}, x)
    return ogr_sum(W) * x[1]
end
ogr_float32(W, x) = (OGR_SMALL[] .= Float32.(x); ogr_sum(W) * x[1])

ogr_x() = collect(1.0:5.0)
function ogr_gradient(f, W, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(W), Duplicated(x, dx))
    return dx
end
function ogr_raised(f, W, x)
    try
        ogr_gradient(f, W, x)
    catch e
        return e
    end
    return nothing
end

@testset "a Const array that the function overwrites through a global" begin
    @testset "$f" for (f, array) in (
            (ogr_ref, OGR_REF[]), (ogr_array, OGR_ARRAY), (ogr_field, OGR_FIELDS.a), (ogr_outer, OGR_FIELDS.a),
            (ogr_tuple, OGR_TUPLE.v), (ogr_global, ogr_typed), (ogr_far, OGR_REF[]), (ogr_further, OGR_REF[]),
            (ogr_given, OGR_ARRAY), (ogr_broadcast, OGR_REF[]), (ogr_returned, OGR_ARRAY),
            (ogr_returned_further, OGR_ARRAY), (ogr_returned_object, OGR_FIELDS.a),
        )
        e = ogr_raised(f, array, ogr_x())
        @test e isa OGRError
        @test occursin("from a global", sprint(showerror, e))
        # Two arrays: nothing is lost.
        @test ogr_gradient(f, ones(5), ogr_x()) == zeros(5)
        # The advice in the message: a copy.
        @test ogr_gradient(f, copy(array), ogr_x()) == zeros(5)
    end
    # Enzyme refuses some of these for any array, as it cannot tell what the function returns.
    @testset "$f" for (f, array) in (
            (ogr_returned_tuple, OGR_TUPLE.v), (ogr_returned_one, OGR_ARRAY), (ogr_returned_struct, OGR_HOLDER.a),
            (ogr_returned_struct_further, OGR_HOLDER.a),
        )
        @test ogr_raised(f, array, ogr_x()) isa OGRError
        e = ogr_raised(f, ones(5), ogr_x())
        @test e isa OGRError || (e === nothing && ogr_gradient(f, ones(5), ogr_x()) == zeros(5))
    end
    @testset "a matrix and a vector of the same memory" begin
        x = collect(1.0:6.0)
        @test ogr_raised(ogr_matrix, OGR_FIELDS.m, x) isa OGRError
        @test ogr_gradient(ogr_matrix, ones(2, 3), x) == zeros(6)
    end
    @testset "the Const array is in a tuple" begin
        @test ogr_raised(ogr_held, (OGR_REF[], 1), ogr_x()) isa OGRError
        @test ogr_gradient(ogr_held, (ones(5), 1), ogr_x()) == zeros(5)
    end
    @testset "part of the array" begin
        long = zeros(8)
        short = unsafe_wrap(Array, pointer(long, 4), 5)
        before = OGR_REF[]
        OGR_REF[] = short
        GC.@preserve long begin
            @test ogr_raised(ogr_ref, long, ogr_x()) isa OGRError
            ahead = unsafe_wrap(Array, pointer(long, 1), 3)
            @test ogr_gradient(ogr_ref, ahead, ogr_x()) == zeros(5)
        end
        OGR_REF[] = before
    end
    @testset "Forward mode" begin
        @test_throws OGRError autodiff(Forward, ogr_ref, Const(OGR_REF[]), Duplicated(ogr_x(), ones(5)))
        @test autodiff(Forward, ogr_ref, Const(ones(5)), Duplicated(ogr_x(), ones(5)))[1] == 0
    end
end

@testset "a global array that loses nothing" begin
    @testset "read before the store" begin
        W = OGR_REF[]
        W .= 1.0:5.0
        @test ogr_gradient(ogr_first, W, ogr_x()) == collect(1.0:5.0)
    end
    @testset "a store without a derivative" begin
        @test ogr_gradient(ogr_plain, OGR_REF[], ogr_x()) == [45.0, 0, 0, 0, 0]
    end
    @testset "a reference that is not set" begin
        @test !isdefined(OGR_UNSET, :a)
        @test ogr_gradient(ogr_checks, ones(5), ogr_x()) == [5.0, 0, 0, 0, 0]
        @test ogr_gradient(ogr_sets, ones(5), ogr_x()) == [5.0, 0, 0, 0, 0]
        # Now it is.
        @test isdefined(OGR_UNSET, :a)
        @test ogr_gradient(ogr_checks, ones(5), ogr_x()) == [5.0, 0, 0, 0, 0]
        @test ogr_raised(ogr_checks, OGR_UNSET.a, ogr_x()) isa OGRError
    end
    @testset "an array that the global refers to only later" begin
        @test OGR_LATER[] === nothing
        @test ogr_gradient(ogr_later, ones(5), ogr_x()) == [5.0, 0, 0, 0, 0]
        W = ones(5)
        OGR_LATER[] = W
        @test ogr_raised(ogr_later, W, ogr_x()) isa OGRError
        @test W == ones(5)
        OGR_LATER[] = nothing
        @test ogr_gradient(ogr_later, W, ogr_x()) == [5.0, 0, 0, 0, 0]
    end
    @testset "other numbers" begin
        @test ogr_gradient(ogr_float32, ones(5), ogr_x()) == [5.0, 0, 0, 0, 0]
    end
end
