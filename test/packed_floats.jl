using Enzyme, Test

# LLVM copies neighbouring fields of a struct as one integer: a `Float16`, its padding and a `Float32` are an `i64`. libEnzyme
# gives an integer one number type, and ended Julia with a failed assertion for two. Each program here runs with such a struct
# and with the same one of `Float64`s, and must give the same derivatives.
struct PKFBeside{H, F}
    h::H
    f::F
    v::Vector{Float64}
end
struct PKFNumbers{H, F}
    h::H
    f::F
end
struct PKFThree{H, F}
    f::F
    h::H
    g::H
    v::Vector{Float64}
end
struct PKFWide{H, F}
    x::Float64
    h::H
    g::H
    f::F
end
struct PKFNested{H, F}
    p::PKFNumbers{H, F}
    v::Vector{Float64}
    t::Tuple{H, F}
end
struct PKFCount{H, F}
    h::H
    n::Int16
    f::F
end
mutable struct PKFHolder{T}
    x::T
    const y::T
end
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFBeside{H, F}} = T(a, b, [c])
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFNumbers{H, F}} = T(a, b)
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFThree{H, F}} = T(b, a, c, [c])
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFWide{H, F}} = T(c, a, c, b)
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFNested{H, F}} = T(PKFNumbers{H, F}(a, b), [c], (c, a))
pkf_make(::Type{T}, a, b, c) where {H, F, T <: PKFCount{H, F}} = T(a, 3, b)
# Every number of the element is in the result.
pkf_value(x::PKFBeside) = Float64(x.h) * x.f + x.f * x.v[1]
pkf_value(x::PKFNumbers) = Float64(x.h) * x.f + 2.0 * x.f
pkf_value(x::PKFThree) = Float64(x.h) * x.f + x.g * x.v[1]
pkf_value(x::PKFWide) = Float64(x.h) * x.f + x.g * x.x
pkf_value(x::PKFNested) = pkf_value(x.p) + x.v[1] * x.t[1] + Float64(x.t[2])^2
pkf_value(x::PKFCount) = Float64(x.h) * x.f * x.n
pkf_numbers(x::AbstractFloat) = [Float64(x)]
pkf_numbers(::Integer) = Float64[]
pkf_numbers(x::Vector{Float64}) = x
pkf_numbers(x) = reduce(vcat, [pkf_numbers(getfield(x, i)) for i in 1:fieldcount(typeof(x))])

pkf_test(x) = x.f
pkf_test(x::PKFNested) = x.p.f

pkf_total(v) = (
    s = 0.0; for (i, x) in enumerate(v)
        s += i * pkf_value(x)
    end; s
)
pkf_copy(v) = (v[1] = v[2]; pkf_total(v))
pkf_swap(v) = (t = v[1]; v[1] = v[3]; v[3] = t; pkf_total(v))
pkf_shift(v) = (
    for i in length(v):-1:2
        v[i] = v[i - 1]
    end; pkf_total(v)
)
pkf_pick(v) = (x = pkf_value(v[1]) > 2 ? v[1] : v[2]; v[3] = x; pkf_total(v))
pkf_greatest(v) = (
    best = v[1]; for x in v
        pkf_test(x) > pkf_test(best) && (best = x)
    end; pkf_value(best)
)
pkf_filter(v) = pkf_total([x for x in v if pkf_test(x) > 2])
pkf_push(v) = (
    w = eltype(v)[]; for x in v
        pkf_test(x) > 1 && push!(w, x)
    end; pkf_total(w)
)
pkf_array_copy(v) = pkf_total(copy(v)[2:end])
pkf_reverse(v) = pkf_total(reverse(v))
pkf_ref(v) = (r = Ref(v[2]); r[] = v[3]; pkf_value(r[]) * pkf_value(v[1]))
pkf_holder(v) = (h = PKFHolder(v[1], v[2]); h.x = v[3]; pkf_value(h.x) * pkf_value(h.y))
@noinline pkf_store!(w, i, x) = (w[i] = x; nothing)
pkf_calls(v) = (w = copy(v); pkf_store!(w, 1, v[3]); pkf_store!(w, 3, w[2]); pkf_total(w))
@noinline pkf_first(v) = v[1]
pkf_returned(v) = pkf_value(pkf_first(v)) + 2.0 * pkf_value(pkf_first(reverse(v)))
pkf_loop_store(v) = (
    x = v[1]; for i in eachindex(v)
        y = v[i]; v[i] = x; x = y
    end; pkf_total(v) + pkf_value(x)
)
# LLVM chooses one of the whole structs here.
@noinline pkf_choose(a, b, first) = first ? a : b
pkf_chosen(v) = pkf_value(pkf_choose(v[1], v[2], pkf_test(v[3]) > 2))
@noinline pkf_better(a, b) = pkf_test(a) > pkf_test(b) ? a : b
pkf_foldl(v) = pkf_value(foldl(pkf_better, v))
pkf_reduce(v) = pkf_value(reduce(pkf_better, v))
const PKF_PROGRAMS = (
    pkf_total, pkf_copy, pkf_swap, pkf_shift, pkf_pick, pkf_greatest, pkf_filter, pkf_push, pkf_array_copy, pkf_reverse, pkf_ref,
    pkf_holder, pkf_calls, pkf_returned, pkf_loop_store, pkf_chosen, pkf_foldl, pkf_reduce,
)
const PKF_VALUES = ((0.5, 1.5, 2.0), (0.25, 2.5, 3.0), (1.5, 3.5, 4.0), (2.0, 0.5, 1.0))
function pkf_gradient(f, ::Type{T}) where {T}
    v, d, e = [pkf_make(T, x...) for x in PKF_VALUES], [pkf_make(T, 0, 0, 0) for _ in PKF_VALUES], [pkf_make(T, 0, 0, 0) for _ in PKF_VALUES]
    value = autodiff(ReverseWithPrimal, f, Active, Duplicated(v, d))[2]
    v = [pkf_make(T, x...) for x in PKF_VALUES]
    if f === pkf_reduce && VERSION >= v"1.11-"
        # With two shadows, libEnzyme ends the process for `reduce` with a function that returns one of two structs, also for a
        # struct of two `Float64`.
        autodiff(Reverse, f, Active, Duplicated(v, e))
    else
        autodiff(Reverse, f, Active, BatchDuplicated(v, (e, [pkf_make(T, 0, 0, 0) for _ in PKF_VALUES])))
    end
    return value, reduce(vcat, pkf_numbers.(d)), reduce(vcat, pkf_numbers.(e))
end
# These stop with an error, most of them also with `Float64` or before `packed_floats`: `push!` into an empty vector for structs with
# more numbers, and some programs on Julia 1.10 and 1.13. A third entry is the first type of numbers.
const PKF_LEFT_OUT = Any[(pkf_push, S) for S in (PKFThree, PKFNested, PKFWide, PKFCount)]
VERSION < v"1.11-" && append!(
    PKF_LEFT_OUT, [
        (pkf_greatest, PKFNumbers), (pkf_greatest, PKFCount), (pkf_swap, PKFWide), (pkf_pick, PKFWide), (pkf_filter, PKFWide),
        (pkf_pick, PKFNested), (pkf_filter, PKFNested), (pkf_loop_store, PKFNested), (pkf_pick, PKFCount),
    ]
)
VERSION >= v"1.13-" && append!(PKF_LEFT_OUT, [(pkf_filter, PKFThree), (pkf_reduce, PKFThree, Float32)])
@testset "$f of $S{$H, $F}" for S in (PKFBeside, PKFNumbers, PKFThree, PKFWide, PKFNested, PKFCount), f in PKF_PROGRAMS,
        (H, F) in ((Float16, Float32), (Float32, Float16))
    ((f, S) in PKF_LEFT_OUT || (f, S, H) in PKF_LEFT_OUT) && continue
    value, d, e = pkf_gradient(f, S{H, F})
    want, dwant, _ = pkf_gradient(f, S{Float64, Float64})
    @test value == want
    @test d == dwant
    @test e == dwant
end

# The derivatives in the direction of each number.
function pkf_forward(f, ::Type{T}) where {T}
    derivatives = Float64[]
    for i in eachindex(PKF_VALUES), k in 1:3
        v, d = [pkf_make(T, x...) for x in PKF_VALUES], [pkf_make(T, 0, 0, 0) for _ in PKF_VALUES]
        d[i] = pkf_make(T, k == 1, k == 2, k == 3)
        push!(derivatives, autodiff(Forward, f, Duplicated(v, d))[1])
    end
    return derivatives
end
@testset "$f of $S{$H, $F} in Forward" for S in (PKFBeside, PKFNumbers, PKFThree, PKFWide, PKFNested, PKFCount),
        f in (pkf_copy, pkf_pick, pkf_greatest, pkf_chosen, pkf_foldl), (H, F) in ((Float16, Float32), (Float32, Float16))
    VERSION < v"1.11-" && (f, S) in PKF_LEFT_OUT && continue
    @test pkf_forward(f, S{H, F}) == pkf_forward(f, S{Float64, Float64})
end
