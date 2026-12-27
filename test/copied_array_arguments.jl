# Reverse of `copyto!` between two arrays of structs that the function receives as arguments.
# On Julia 1.10 the compiler crashed: the copy runs under a condition, between the ends of
# two `GC.@preserve` regions that libEnzyme tried to move to the reverse pass with it.
using Enzyme, Test

struct caa_Array
    v::Vector{Float64}
end
struct caa_First
    w::Float64
    v::Vector{Float64}
end
struct caa_Last
    v::Vector{Float64}
    k::Int
    w::Float64
end
caa_make(::Type{caa_Array}, w, v) = caa_Array([v])
caa_make(::Type{caa_First}, w, v) = caa_First(w, [v])
caa_make(::Type{caa_Last}, w, v) = caa_Last([v], 1, w)
caa_number(p::caa_Array) = 1.0
caa_number(p) = p.w

# The value reads both parts of every copied element.
function caa_value(d)
    s = 0.0
    for i in eachindex(d)
        s += i * caa_number(d[i]) * d[i].v[1]^2
    end
    return s
end
caa_copy!(d, s) = (copyto!(d, s); caa_value(d))
caa_copy_part!(d, s) = (copyto!(d, 2, s, 1, 2); caa_value(d))
function caa_batched!(y, d, s)
    y[1] = caa_copy!(d, s)
    y[2] = 3 * y[1]
    return nothing
end
caa_only_copy!(d, s) = (copyto!(d, s); nothing)
function caa_made_source!(d, x)
    copyto!(d, [caa_First(x[1], [x[2]]), caa_First(x[2], [x[1]])])
    return caa_value(d)
end

const caa_W, caa_V = [0.5, 1.5], [1.2, 0.7]
caa_source(::Type{T}) where {T} = [caa_make(T, caa_W[i], caa_V[i]) for i in 1:2]
caa_other(::Type{T}, n) where {T} = [caa_make(T, 9.0, 8.0) for _ in 1:n]
caa_zeros(::Type{T}, n) where {T} = [caa_make(T, 0.0, 0.0) for _ in 1:n]

# The derivatives by the number and by the array of element `i`, at position `at`.
caa_number_gradient(::Type{caa_Array}, i, at) = 1.0
caa_number_gradient(::Type, i, at) = at * caa_V[i]^2
caa_array_gradient(::Type{caa_Array}, i, at) = 2 * at * caa_V[i]
caa_array_gradient(::Type, i, at) = 2 * at * caa_W[i] * caa_V[i]
function caa_check(::Type{T}, ds, first, scale) where {T}
    for i in 1:2
        T === caa_Array || @test caa_number(ds[i]) ≈ scale * caa_number_gradient(T, i, first + i - 1)
        @test ds[i].v[1] ≈ scale * caa_array_gradient(T, i, first + i - 1)
    end
    return
end

# From Julia 1.11 on, a runtime function copies such arrays. There Reverse loses the
# numbers of the elements without the repair `copied_struct_numbers`.
const caa_TYPES = if VERSION < v"1.11-" || Enzyme.has_dogfood_repair(:copied_struct_numbers)
    (caa_Array, caa_First, caa_Last)
else
    (caa_Array,)
end

@testset "copyto! between arrays of $T that are arguments" for T in caa_TYPES
    @testset "whole array" begin
        ds = caa_zeros(T, 2)
        autodiff(Reverse, caa_copy!, Active, Duplicated(caa_other(T, 2), caa_zeros(T, 2)), Duplicated(caa_source(T), ds))
        caa_check(T, ds, 1, 1.0)
    end
    @testset "part of a longer array" begin
        d, dd, ds = caa_other(T, 3), caa_zeros(T, 3), caa_zeros(T, 2)
        autodiff(Reverse, caa_copy_part!, Active, Duplicated(d, dd), Duplicated(caa_source(T), ds))
        caa_check(T, ds, 2, 1.0)
        # The first element was not overwritten and keeps its own derivative.
        T === caa_Array || @test caa_number(dd[1]) ≈ 64.0
        @test dd[1].v[1] ≈ 16 * caa_number(d[1])
    end
    @testset "nothing to copy" begin
        d, dd = caa_other(T, 1), caa_zeros(T, 1)
        autodiff(Reverse, caa_copy!, Active, Duplicated(d, dd), Duplicated(T[], T[]))
        @test dd[1].v[1] ≈ 16 * caa_number(d[1])
    end
    @testset "two directions" begin
        ds = (caa_zeros(T, 2), caa_zeros(T, 2))
        autodiff(
            Reverse, caa_batched!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])),
            BatchDuplicated(caa_other(T, 2), (caa_zeros(T, 2), caa_zeros(T, 2))), BatchDuplicated(caa_source(T), ds),
        )
        caa_check(T, ds[1], 1, 1.0)
        caa_check(T, ds[2], 1, 3.0)
    end
    @testset "a Const array on one side" begin
        d, s, dd, ds = caa_other(T, 2), caa_source(T), caa_zeros(T, 2), caa_zeros(T, 2)
        autodiff(Reverse, caa_only_copy!, Const, Const(d), Duplicated(s, ds))
        @test d[2].v === s[2].v
        @test all(p -> p.v == [0.0], ds)
        d = caa_other(T, 2)
        autodiff(Reverse, caa_only_copy!, Const, Duplicated(d, dd), Const(s))
        @test d[2].v === s[2].v
    end
end

if caa_First in caa_TYPES
    @testset "copyto! from an array that the function makes" begin
        x, dx = [0.5, 1.5], zeros(2)
        autodiff(Reverse, caa_made_source!, Active, Duplicated(caa_other(caa_First, 2), caa_zeros(caa_First, 2)), Duplicated(x, dx))
        # x1 * x2^2 + 2 * x2 * x1^2
        @test dx ≈ [x[2]^2 + 4 * x[1] * x[2], 2 * x[1] * x[2] + 2 * x[1]^2]
    end
end
