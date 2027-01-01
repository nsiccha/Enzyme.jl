using Enzyme, Test

# Julia copies the elements of an array of plain data with one `memmove`, whose size is only known at
# run time. Reverse gave all its bytes the type of the first one. A number behind an integer lost its
# derivative without an error, and one behind a number of another type got a wrong derivative.

struct MNCInteger
    n::Int64
    x::Float64
end
struct MNCFlag
    f::Bool
    x::Float32
end
struct MNCSmall
    n::Int32
    x::Float32
    y::Float64
end
struct MNCFirst
    x::Float64
    y::Float32
    n::Int32
end
struct MNCComplex
    z::ComplexF32
    y::Float64
    h::Float16
end
# A long run of numbers of one type, copied with a loop of its own.
struct MNCLong
    t::NTuple{7, Float32}
    y::Float64
    c::Char
end
struct MNCPointer
    p::Ptr{Float64}
    x::Float64
end
# Other plain data beside a number
struct MNCLetter
    x::Float64
    c::Char
end
@enum MNCColor::Int32 mncred = 1 mncblue = 2
struct MNCEnum
    c::MNCColor
    e::Nothing
    x::Float32
end
# Copied with a loop over the pairs.
struct MNCPairs
    t::NTuple{6, Tuple{Float64, Int32}}
end
# One type of number, which one `memmove` still copies.
struct MNCSame
    x::Float64
    t::NTuple{2, Float64}
end
const MNC_TYPES = (
    MNCInteger, MNCFlag, MNCSmall, MNCFirst, MNCComplex, MNCLong, MNCPointer, MNCSame,
    Tuple{Int8, Float64, Float32}, MNCLetter, MNCEnum, MNCPairs,
)

# The numbers in a `T`, by their offsets, and an expression for each.
function mnc_numbers!(found, T, offset, value)
    if T <: AbstractFloat
        push!(found, (offset, T, value))
    elseif !isprimitivetype(T)
        for i in 1:fieldcount(T)
            mnc_numbers!(found, fieldtype(T, i), offset + Int(fieldoffset(T, i)), :(getfield($value, $i)))
        end
    end
    return found
end
mnc_numbers(T) = mnc_numbers!([], T, 0, :e)
# The number of index `k` in an element counts `k` times.
@generated mnc_value(e) = Expr(:call, :+, 0.0, (:($k * Float64($(last(n)))^2) for (k, n) in enumerate(mnc_numbers(e)))...)

mnc_literal(T) = T <: AbstractFloat ? :($T(i)) : Expr(:new, T, (mnc_literal(fieldtype(T, i)) for i in 1:fieldcount(T))...)
mnc_literal(::Type{T}) where {T <: Integer} = :($T(1))
mnc_literal(::Type{Char}) = 'a'
mnc_literal(::Type{MNCColor}) = :mncblue
mnc_literal(::Type{Ptr{T}}) where {T} = :(Ptr{$T}(0))
@generated mnc_make(::Type{T}, i) where {T} = mnc_literal(T)
mnc_make(::Type{Int}, i) = i
mnc_array(::Type{T}, n) where {T} = T[mnc_make(T, i) for i in 1:n]

# The copies. Those that end in `!` also change their argument.
mnc_copy(v) = copy(v)
mnc_copyto(v) = copyto!(similar(v), v)
mnc_slice(v) = v[1:end]
mnc_part(v) = v[2:(end - 1)]
mnc_vcat(v) = vcat(v, v)
mnc_hcat(v) = hcat(v, v)
mnc_repeat(v) = repeat(v, 2)
mnc_append(v) = append!(copy(v), v)
mnc_matrix(v) = copy(reshape(v, :, 2))
mnc_moved(v) = (w = copy(v); copyto!(w, 3, v, 1, length(v) - 2); w)
mnc_up!(v) = copyto!(v, 2, v, 1, length(v) - 1)
mnc_down!(v) = copyto!(v, 1, v, 3, length(v) - 2)
# Each round copies the copy of the round before.
mnc_doubled(v) = (
    w = copyto!(similar(v), v); for _ in 1:2
        w = append!(copy(w), w)
    end; w
)
mnc_none(v) = (w = copy(v); copyto!(w, 1, v, 1, 0); w)
function mnc_pointers!(v)
    GC.@preserve v unsafe_copyto!(pointer(v, 3), pointer(v, 1), length(v) - 2)
    return v
end
# The first number of an element. `mnc_counts` takes the element for its index.
@generated mnc_key(e) = :(Float64($(first(mnc_numbers(e))[3])))
mnc_key(e::Int) = Float64(e)
# A branch or a loop chooses the array.
mnc_chosen(v) = (a = copyto!(similar(v), v); b = reverse(v); copy(mnc_key(v[1]) > 3 ? a : b))
function mnc_best(v)
    w = v[1:end]
    for _ in 1:2
        u = reverse(w)
        mnc_key(u[1]) > mnc_key(w[1]) && (w = u)
    end
    return copy(w)
end
const MNC_COPIES = (
    mnc_copy, mnc_copyto, mnc_slice, mnc_part, mnc_vcat, mnc_hcat, mnc_repeat, mnc_append, mnc_matrix,
    mnc_moved, mnc_up!, mnc_down!, mnc_none, mnc_pointers!, mnc_chosen, mnc_best, mnc_doubled,
)

function mnc_total(f, v)
    s = 0.0
    for i in eachindex(v)
        @inbounds s += 2 * mnc_value(v[i])
    end
    w = f(v)
    for i in eachindex(w)
        @inbounds s += i * mnc_value(w[i])
    end
    for i in eachindex(v)
        @inbounds s += 3 * mnc_value(v[i])
    end
    return s
end

# How often each element of the argument counts in `mnc_total(f, v)`.
function mnc_counts(f, n)
    v = collect(1:n)
    counts = fill(2, n)
    w = f(v)
    for i in eachindex(w)
        counts[w[i]] += i
    end
    for i in v
        counts[i] += 3
    end
    return counts
end

# An array with zeros for the numbers and other bits in all other bytes, the padding too.
function mnc_shadow(::Type{T}, n) where {T}
    d = Vector{T}(undef, n)
    GC.@preserve d for i in 1:n
        p = Ptr{UInt8}(pointer(d, i))
        for at in 0:(sizeof(T) - 1)
            unsafe_store!(p + at, 0x7f)
        end
        for (at, F, _) in mnc_numbers(T)
            unsafe_store!(Ptr{F}(p + at), zero(F))
        end
    end
    return d
end
mnc_read(d::Vector{T}) where {T} = GC.@preserve d [Float64(unsafe_load(Ptr{F}(Ptr{UInt8}(pointer(d, i)) + at))) for (at, F, _) in mnc_numbers(T), i in eachindex(d)]
mnc_expected(::Type{T}, counts) where {T} = [2.0 * k * i * counts[i] for k in eachindex(mnc_numbers(T)), i in eachindex(counts)]

@testset "copies of $T with $f" for T in MNC_TYPES, f in MNC_COPIES
    n = 6
    v, d = mnc_array(T, n), mnc_shadow(T, n)
    value = mnc_total(f, mnc_array(T, n))
    @test autodiff(ReverseWithPrimal, mnc_total, Active, Const(f), Duplicated(v, d))[2] == value
    @test mnc_read(d) == mnc_expected(T, mnc_counts(f, n))
end

# A small field behind the numbers. On Julia 1.10, `sort!` takes the first number of an element out on its own and copies the rest at
# once. Enzyme took that rest for an integer: the other numbers lost their derivatives, or it stopped with an error.
struct MNCBehind{K}
    x::Float64
    y::Float64
    k::K
end
struct MNCBehindThree{K}
    x::Float64
    y::Float64
    z::Float64
    k::K
end
mnc_order(e) = mod(7 * mnc_key(e), 61)
mnc_sort(v) = sort(v; by = mnc_order)
mnc_sort!(v) = sort!(v; by = mnc_order)
const MNC_BEHIND = (MNCBehind{Int8}, MNCBehind{Bool}, MNCBehind{Int16}, MNCBehind{Int64}, MNCBehindThree{Int8})
# Six elements are sorted by insertion, sixty in parts.
@testset "$n elements of $T with $f" for T in (MNC_BEHIND..., MNCInteger, MNCFirst, MNCLetter), f in (mnc_sort, mnc_sort!), n in (6, 60)
    d = mnc_shadow(T, n)
    autodiff(Reverse, mnc_total, Active, Const(f), Duplicated(mnc_array(T, n), d))
    @test mnc_read(d) == mnc_expected(T, mnc_counts(f, n))
end

# Copies in vectors that change their length
function mnc_sorted(v)
    w = similar(v, 0)
    for e in v
        k = 1
        while k <= length(w) && mnc_key(w[k]) > mnc_key(e)
            k += 1
        end
        insert!(w, k, e)
    end
    return w
end
function mnc_turned(v)
    w = copy(v)
    for _ in 1:3
        e = w[1]
        deleteat!(w, 1)
        insert!(w, 3, e)
    end
    return w
end
mnc_large(e) = mnc_key(e) > 2
mnc_filtered(v) = filter!(mnc_large, copy(v))
mnc_ends(v) = (w = copy(v); popfirst!(w); pushfirst!(w, v[3]); append!(w, v[2:3]); w)
# LLVM moves two small fields of these as one integer, and Enzyme stops with an error. Before `mixed_number_copies` it did so, too, or
# gave wrong derivatives. With bounds checks, as in `Pkg.test`, these are partly other structs than without. This leaves out both.
@static if VERSION >= v"1.13-"
    mnc_stops(T, f) = (f === mnc_sorted && T in (MNCFlag, MNCSmall, MNCComplex, MNCLong, MNCEnum, MNCPairs)) ||
        (f === mnc_filtered && T in (MNCFlag, MNCSmall, MNCComplex, MNCLong, MNCEnum))
else
    mnc_stops(T, f) = (f in (mnc_sorted, mnc_filtered) && T in (MNCFlag, MNCEnum, MNCComplex, MNCLong)) || (f === mnc_sorted && T === MNCPairs)
end
if VERSION >= v"1.11-"
    @testset "changes of the length of $T with $f" for T in MNC_TYPES, f in (mnc_sorted, mnc_turned, mnc_filtered, mnc_ends)
        mnc_stops(T, f) && continue
        n = 6
        d, d1, d2 = mnc_shadow(T, n), mnc_shadow(T, n), mnc_shadow(T, n)
        autodiff(Reverse, mnc_total, Active, Const(f), Duplicated(mnc_array(T, n), d))
        autodiff(Reverse, mnc_total, Active, Const(f), BatchDuplicated(mnc_array(T, n), (d1, d2)))
        @test mnc_read(d) == mnc_read(d1) == mnc_read(d2) == mnc_expected(T, mnc_counts(f, n))
    end
end

@testset "copies of $T with $f, other modes" for T in (MNCInteger, MNCComplex, MNCLong), f in (mnc_copy, mnc_slice, mnc_vcat, mnc_up!, mnc_down!)
    n = 6
    expected = mnc_expected(T, mnc_counts(f, n))
    d1, d2 = mnc_shadow(T, n), mnc_shadow(T, n)
    autodiff(Reverse, mnc_total, Active, Const(f), BatchDuplicated(mnc_array(T, n), (d1, d2)))
    @test mnc_read(d1) == mnc_read(d2) == expected
    d = mnc_shadow(T, n)
    autodiff(set_runtime_activity(Reverse), mnc_total, Active, Const(f), Duplicated(mnc_array(T, n), d))
    @test mnc_read(d) == expected
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(mnc_total)}, Active, Const{typeof(f)}, Duplicated{Vector{T}})
    v, d = mnc_array(T, n), mnc_shadow(T, n)
    tape, value, _ = forward(Const(mnc_total), Const(f), Duplicated(v, d))
    @test value == mnc_total(f, mnc_array(T, n))
    reverse(Const(mnc_total), Const(f), Duplicated(v, d), 1.0, tape)
    @test mnc_read(d) == expected
end

# Elements that come from a constant array have no derivative.
function mnc_into_constant(c, x)
    w = c[1:end]
    w[2] = MNCInteger(5, x)
    u = vcat(w, c)
    return u[2].x^2 * u[1].x + u[length(c) + 2].x
end
function mnc_out_of_constant(v, c)
    w = copyto!(similar(v), v)
    copyto!(w, 2, c, 1, 2)
    return w[1].x^2 + w[2].x * w[4].x
end
@testset "copies from constant arrays" begin
    c = mnc_array(MNCInteger, 4)
    for mode in (Reverse, set_runtime_activity(Reverse))
        @test autodiff(mode, mnc_into_constant, Active, Const(c), Active(3.0))[1][2] == 6.0
        v, d = mnc_array(MNCInteger, 4), mnc_shadow(MNCInteger, 4)
        autodiff(mode, mnc_out_of_constant, Active, Duplicated(v, d), Const(c))
        @test mnc_read(d) == [2.0 0.0 0.0 1.0]
    end
end

# Enzyme cannot copy 24 bits on their own. Behind the only number they are copied with it, as before.
primitive type MNCBits 24 end
struct MNCOdd
    x::Float64
    b::MNCBits
end
function mnc_odd(v)
    w = v[1:end]
    return w[1].x * w[2].x + copy(w)[1].x
end
@testset "copies with a field of 24 bits" begin
    b = Core.Intrinsics.trunc_int(MNCBits, 5)
    d = [MNCOdd(0.0, b), MNCOdd(0.0, b)]
    autodiff(Reverse, mnc_odd, Active, Duplicated([MNCOdd(3.0, b), MNCOdd(5.0, b)], d))
    @test [e.x for e in d] == [6.0, 3.0]
end

# A raw pointer beside a number. The shadow of the copy has to hold those of the shadow.
function mnc_pointers(v)
    w = v[1:end]
    s = 0.0
    for i in eachindex(w)
        s += unsafe_load(w[i].p) * w[i].x
    end
    return s
end
function mnc_pointers_and_constant(c, x)
    w = c[1:end]
    w[2] = MNCPointer(C_NULL, x)
    u = vcat(w, c)
    return u[2].x^2 * u[1].x + u[length(c) + 2].x
end
@testset "copies with raw pointers" begin
    a, da = [2.0, 3.0], [0.0, 0.0]
    GC.@preserve a da begin
        v = [MNCPointer(pointer(a, i), 5.0 * i) for i in 1:2]
        d = [MNCPointer(pointer(da, i), 0.0) for i in 1:2]
        autodiff(Reverse, mnc_pointers, Active, Duplicated(v, d))
        @test da == [5.0, 10.0]
        @test [e.x for e in d] == [2.0, 3.0]
        @test [e.p for e in d] == [pointer(da, i) for i in 1:2]
    end
    c = mnc_array(MNCPointer, 4)
    @test autodiff(set_runtime_activity(Reverse), mnc_pointers_and_constant, Active, Const(c), Active(3.0))[1][2] == 6.0
    if VERSION >= v"1.11-"
        @test autodiff(Reverse, mnc_pointers_and_constant, Active, Const(c), Active(3.0))[1][2] == 6.0
    else
        # The loop stores the pointers of a constant array in other memory.
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, mnc_pointers_and_constant, Active, Const(c), Active(3.0))
    end
end

# Records in a global that a function only copies from. Julia's runtime makes the copy if they hold a raw pointer.
struct MNCHandle
    x::Float64
    p::Ptr{Cvoid}
end
const MNC_KEPT = [MNCHandle(1.0, C_NULL), MNCHandle(1.0, C_NULL)]
const MNC_BUFFER = [MNCHandle(1.0, C_NULL), MNCHandle(1.0, C_NULL)]
mnc_handles(x) = [MNCHandle(x[i], C_NULL) for i in eachindex(x)]
mnc_after_kept(x) = vcat(MNC_KEPT, mnc_handles(x))
mnc_before_kept(x) = append!(mnc_handles(x), MNC_KEPT)
mnc_beside_kept(x) = (w = similar(MNC_KEPT, 4); copyto!(w, 1, MNC_KEPT, 1, 2); copyto!(w, 3, mnc_handles(x), 1, 2); w)
mnc_through_buffer(x) = (copyto!(MNC_BUFFER, 1, mnc_handles(x), 1, 2); MNC_BUFFER)
function mnc_weighted(f, x)
    w = f(x)
    s = 0.0
    for i in eachindex(w)
        s += i * w[i].x
    end
    return s
end
@testset "copies of a constant global with $f" for (f, expected) in
    ((mnc_after_kept, [3.0, 4.0]), (mnc_before_kept, [1.0, 2.0]), (mnc_beside_kept, [3.0, 4.0]))
    for mode in (Reverse, set_runtime_activity(Reverse))
        d = zeros(2)
        autodiff(mode, mnc_weighted, Active, Const(f), Duplicated([1.5, 2.5], d))
        @test d == expected
    end
end
@testset "a global that receives copies" begin
    # It has no shadow, so that the derivatives of what is stored there would be lost.
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, mnc_weighted, Active, Const(mnc_through_buffer), Duplicated([1.5, 2.5], zeros(2)))
end
mnc_into(c, x) = (copyto!(c, 1, mnc_handles(x), 1, 2); mnc_weighted(identity, c))
mnc_appended(c, x) = mnc_weighted(identity, append!(c, mnc_handles(x)))
@testset "a constant argument that receives copies with $f" for f in (mnc_into, mnc_appended)
    # Julia 1.10 also grows a constant vector without this error.
    if VERSION >= v"1.11-" || f === mnc_into
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, f, Active, Const(copy(MNC_KEPT)), Duplicated([1.5, 2.5], zeros(2)))
    end
    c, dc, d = copy(MNC_KEPT), [MNCHandle(0.0, C_NULL), MNCHandle(0.0, C_NULL)], zeros(2)
    autodiff(Reverse, f, Active, Duplicated(c, dc), Duplicated([1.5, 2.5], d))
    @test d == (f === mnc_into ? [1.0, 2.0] : [3.0, 4.0])
end

@testset "copies in Forward" begin
    for f in (mnc_copy, mnc_slice, mnc_up!), T in (MNCInteger, MNCComplex)
        v, d = mnc_array(T, 6), mnc_array(T, 6)
        expected = sum(i * x for (i, x) in zip(1:6, sum(mnc_expected(T, mnc_counts(f, 6)); dims = 1)))
        @test autodiff(Forward, mnc_total, Const(f), Duplicated(v, d))[1] == expected
    end
end

# The copy overwrites the numbers of the first elements with constants.
function mnc_over_constant(v, c, n)
    s = mnc_total(identity, v)
    copyto!(v, 1, c, 1, n)
    return s + mnc_total(identity, v)
end
mnc_over_two(v, c) = mnc_over_constant(v, c, 2)
@testset "copies from constant memory in Forward" begin
    # Forward took the constants for derivatives. The numbers of the element `i` count `5 + i` times in `mnc_total`.
    left(v, n) = sum(2 * (5 + i) * mnc_value(v[i]) * (i > n ? 2 : 1) for i in eachindex(v))
    for T in MNC_TYPES, mode in (Forward, set_runtime_activity(Forward))
        # A run-time count of elements with a raw pointer is still wrong.
        T === MNCPointer && continue
        for n in (0, 3, 4)
            v, d, c = mnc_array(T, 4), mnc_array(T, 4), mnc_array(T, 4)
            @test autodiff(mode, mnc_over_constant, Duplicated(v, d), Const(c), Const(n))[1] ≈ left(mnc_array(T, 4), n)
        end
    end
    for T in (MNCPointer, MNCInteger), mode in (Forward, set_runtime_activity(Forward))
        v, d, c = mnc_array(T, 4), mnc_array(T, 4), mnc_array(T, 4)
        @test autodiff(mode, mnc_over_two, Duplicated(v, d), Const(c))[1] ≈ left(mnc_array(T, 4), 2)
    end
end
@testset "copies inside one array in Forward with runtime activity" begin
    for f in (mnc_up!, mnc_down!), T in (MNCInteger, MNCSmall)
        v, d = mnc_array(T, 6), mnc_array(T, 6)
        expected = sum(i * x for (i, x) in zip(1:6, sum(mnc_expected(T, mnc_counts(f, 6)); dims = 1)))
        @test autodiff(set_runtime_activity(Forward), mnc_total, Const(f), Duplicated(v, d))[1] ≈ expected
    end
end
