using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# One array passed as both `Const(W)` and `Duplicated(x, dx)`, written through `x`.
#
# `Const(W)` asks for no derivative of the caller's data. What the function stores in `x` has one,
# also where it reads it back through `W`, but there Enzyme finds none: the gradient lost that part
# without an error. The derivative now raises for a call whose arrays share memory if the function
# may read an element through `W` after it stored something in it (src/compiler/overwritten_reads.jl).
# Programs that read every element first stay right, and separate arrays never raise.

const OCRError = Enzyme.Compiler.EnzymeRuntimeActivityError

# The reference: a dual number per element that knows whether it is still the caller's data.
struct OCRDual <: Real
    v::Float64
    d::Float64
    given::Bool
end
OCRDual(v::Real) = OCRDual(Float64(v), 0.0, false)
OCRDual(a::OCRDual) = a
Base.convert(::Type{OCRDual}, a::OCRDual) = a
Base.convert(::Type{OCRDual}, v::Real) = OCRDual(v)
Base.promote_rule(::Type{OCRDual}, ::Type{<:Real}) = OCRDual
Base.:+(a::OCRDual, b::OCRDual) = OCRDual(a.v + b.v, a.d + b.d, false)
Base.:*(a::OCRDual, b::OCRDual) = OCRDual(a.v * b.v, a.d * b.v + a.v * b.d, false)
Base.:<(a::OCRDual, b::OCRDual) = a.v < b.v
Base.zero(::Type{OCRDual}) = OCRDual(0.0)
Base.zero(::OCRDual) = OCRDual(0.0)
Base.literal_pow(::typeof(^), a::OCRDual, ::Val{2}) = a * a

# The array under its `Const` name.
struct OCRHeld{N} <: AbstractArray{OCRDual, N}
    a::Array{OCRDual, N}
end
Base.size(h::OCRHeld) = size(h.a)
function Base.getindex(h::OCRHeld{N}, i::Vararg{Int, N}) where {N}
    e = h.a[i...]
    return e.given ? OCRDual(e.v) : e
end

# The gradient for `x`, with `W` the same array or one of its own.
function ocr_reference(f, x0, shared::Bool)
    grad = similar(x0)
    for k in eachindex(x0)
        x = similar(x0, OCRDual)
        for i in eachindex(x0)
            x[i] = OCRDual(x0[i], i == k ? 1.0 : 0.0, true)
        end
        grad[k] = OCRDual(f(OCRHeld(shared ? x : copy(x)), x)).d
    end
    return grad
end

function ocr_gradient(::Val{:autodiff}, f, W, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Const(W), Duplicated(x, dx))
    return dx
end
function ocr_gradient(::Val{:deferred}, f, W, x)
    dx = zero(x)
    autodiff_deferred(Reverse, Const(f), Active, Const(W), Duplicated(x, dx))
    return dx
end
function ocr_gradient(::Val{:thunk}, f, W, x)
    dx = zero(x)
    fwd, rev = autodiff_thunk(
        ReverseSplitNoPrimal, Const{typeof(f)}, Active, Const{typeof(W)}, Duplicated{typeof(x)},
    )
    tape, _, _ = fwd(Const(f), Const(W), Duplicated(x, dx))
    rev(Const(f), Const(W), Duplicated(x, dx), 1.0, tape)
    return dx
end
function ocr_gradient(::Val{:forward}, f, W, x)
    x0, w0 = copy(x), copy(W)
    grad = similar(x)
    for k in eachindex(x)
        copyto!(W, w0)
        copyto!(x, x0)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Const(W), Duplicated(x, dx)))
    end
    return grad
end
const OCR_MODES = (:autodiff, :thunk, :deferred, :forward)

function ocr_sq(a)
    s = zero(eltype(a))
    for i in eachindex(a)
        s += a[i]^2
    end
    return s
end
function ocr_double!(x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return nothing
end
@noinline ocr_double_apart!(x) = ocr_double!(x)
function ocr_mul!(x, W)
    for i in eachindex(x, W)
        x[i] = W[i] * x[i]
    end
    return nothing
end

# Programs that read an overwritten element through `W`.
ocr_both(W, x) = (ocr_double!(x); ocr_sq(x) + ocr_sq(W))
ocr_only(W, x) = (ocr_double!(x); ocr_sq(W))
ocr_apart(W, x) = (ocr_double_apart!(x); ocr_sq(x) + ocr_sq(W))
ocr_copied(W, x) = (ocr_double!(x); ocr_sq(copy(W)))
ocr_twice(W, x) = (ocr_mul!(x, W); ocr_mul!(x, W); ocr_sq(x))
ocr_dots(W, x) = (x .= 2 .* x; x .= W .* x; ocr_sq(x))
ocr_blas(W, x) = (ocr_double!(x); dot(W, W))
function ocr_shift(W, x)
    for i in 1:(length(x) - 1)
        x[i + 1] = W[i] * x[i + 1]
    end
    return ocr_sq(x)
end
function ocr_columns(W, x)
    for j in 2:size(x, 2), i in axes(x, 1)
        x[i, j] = W[i, j - 1] * x[i, j]
    end
    return ocr_sq(x)
end
ocr_view(W, x) = (ocr_double!(view(x, :, 1)); ocr_sq(x) + ocr_sq(view(W, :, 1)))
ocr_product(W, x) = (ocr_double!(x); ocr_sq(W * [1.0, 2.0, 3.0]))

function ocr_column_dots_late(W, x)
    for j in 2:size(x, 2)
        view(x, :, j) .= view(W, :, j - 1) .* view(x, :, j)
    end
    return ocr_sq(x)
end
# A choice between `W` and a copy, made with the place to read from. The call keeps it a branch.
const OCR_PICKS = Ref(0)
@noinline ocr_picked() = (OCR_PICKS[] += 1; nothing)
@inline function ocr_picked_columns(W, x, back)
    c = copy(W)
    for j in axes(x, 2)
        if j == 1
            ocr_picked()
            src, at = c, 1
        else
            src, at = W, j - back
        end
        for i in axes(x, 1)
            x[i, j] = src[i, at] * x[i, j]
        end
    end
    return ocr_sq(x)
end
ocr_picked_late(W, x) = ocr_picked_columns(W, x, 1)
# Either the array itself or its numbers with other sizes.
function ocr_picked_shape(W, x)
    y = reshape(W, 3, 2)
    for j in size(x, 2):-1:1
        if j > size(y, 2)
            ocr_picked()
            src = W
        else
            src = y
        end
        for i in axes(x, 1)
            x[i, j] = src[i, j] * x[i, j]
        end
    end
    return ocr_sq(x)
end
# One of two copies or, in the last step, the array with what the first step wrote.
function ocr_picked_twice(W, x)
    c, d = copy(W), 2 .* W
    for j in axes(x, 2)
        if j == 1
            ocr_picked()
            src, at = c, 1
        elseif j == 2
            OCR_PICKS[] += 2
            src, at = d, 2
        else
            src, at = W, 1
        end
        for i in axes(x, 1)
            x[i, j] = src[i, at] * x[i, j]
        end
    end
    return ocr_sq(x)
end
# Picks a copy or the array, and then uses the sizes of what it picked.
function ocr_picked_sizes(W, x)
    src = size(W, 2) > 5 ? copy(W) : W
    return ocr_picked_sizes_loop(src, x)
end
@noinline function ocr_picked_sizes_loop(src, x)
    for j in axes(src, 2), i in axes(src, 1)
        x[i, j] = src[i, j] * x[i, j]
    end
    return ocr_sq(x)
end
# The same element in every step.
function ocr_one_element(W, x)
    for _ in 1:3
        x[2] = W[2] * x[2]
    end
    return ocr_sq(x)
end
# The first step writes more elements than the second one reads.
function ocr_picked_count(W, x)
    c = copy(W)
    for j in 1:2
        if j == 1
            ocr_picked()
            src, n = c, 5
        else
            src, n = W, 1
        end
        for i in 1:min(n, length(x))
            x[i] = src[i] * x[i]
        end
    end
    return ocr_sq(x)
end

# Programs that read every element through `W` before they overwrite it.
ocr_picked_first(W, x) = ocr_picked_columns(W, x, 0)
function ocr_column_dots(W, x)
    for j in axes(x, 2)
        view(x, :, j) .= view(W, :, j) .* 2 .* view(x, :, j)
    end
    return ocr_sq(x)
end
ocr_first(W, x) = (s = ocr_sq(W); ocr_double!(x); ocr_sq(x) + s)
ocr_loop(W, x) = (ocr_mul!(x, W); ocr_sq(x))
ocr_unread(W, x) = (ocr_double!(x); ocr_sq(x) + length(W))
ocr_dotted(W, x) = (x .= W .* x; ocr_sq(x))
ocr_dotted_sum(W, x) = (x .= W .* x .+ W; ocr_sq(x))
ocr_mapped(W, x) = (map!(*, x, W, x); ocr_sq(x))
ocr_blas_first(W, x) = (s = dot(W, x); ocr_double!(x); s + ocr_sq(x))
function ocr_ahead(W, x)
    for i in 1:(length(x) - 1)
        x[i] = W[i + 1] * x[i]
    end
    return ocr_sq(x)
end
# A bounds check of another array between the read and the store.
function ocr_checked(W, x)
    scale = [2.0, 3.0]
    for i in 1:length(x)
        x[i] = W[i] * scale[1 + isodd(i)] * x[i]
    end
    return ocr_sq(x)
end
function ocr_nested(W, x)
    for j in axes(x, 2), i in axes(x, 1)
        x[i, j] = W[i, j] * x[i, j]
    end
    return ocr_sq(x)
end
function ocr_by_row(W, x)
    for i in axes(x, 1), j in axes(x, 2)
        x[i, j] = W[i, j] * x[i, j]
    end
    return ocr_sq(x)
end
function ocr_next_column(W, x)
    for j in 1:(size(x, 2) - 1), i in axes(x, 1)
        x[i, j] = W[i, j + 1] * x[i, j]
    end
    return ocr_sq(x)
end

# The array again, from calls that Enzyme cannot see through.
const OCR_ALIAS = Ref{Any}(identity)
function ocr_dynamic(W, x)
    y = OCR_ALIAS[](W)::typeof(W)
    ocr_double!(x)
    return ocr_sq(y)
end
@noinline ocr_again(W) = OCR_ALIAS[](W)::typeof(W)
function ocr_dynamic_apart(W, x)
    y = ocr_again(W)
    ocr_double!(x)
    return ocr_sq(y)
end
@noinline ocr_same(W) = W
function ocr_returned(W, x)
    y = ocr_same(W)
    ocr_double!(x)
    return ocr_sq(y)
end
# The same routine reads the array before and after the store.
function ocr_blas_twice(W, x)
    s = length(W) > 2 ? dot(W, W) : zero(eltype(W))
    ocr_double!(x)
    return s + dot(W, W)
end
# Steps through the array by a number that may be zero, or another one each time.
const OCR_STRIDE = Ref(0)
function ocr_stride(W, x)
    k = OCR_STRIDE[]
    @inbounds for i in 1:length(x)
        x[1 + (i - 1) * k] = W[1 + (i - 1) * k] * x[1 + (i - 1) * k]
    end
    return ocr_sq(x)
end
const OCR_STEPS = [1, 0, 1]
function ocr_steps(W, x)
    steps = OCR_STEPS
    @inbounds for i in 1:3
        x[1 + (i - 1) * steps[i]] = W[1 + (i - 1) * steps[i]] * x[1 + (i - 1) * steps[i]]
    end
    return ocr_sq(x)
end
# Windows of 64 elements that overlap, run through from the end or moved against their loop.
function ocr_windows(W, x)
    @inbounds for j in 1:((length(x) - 64) >> 1), i in 64:-1:1
        x[2 * j + i - 2] = W[2 * j + i - 2] * x[2 * j + i - 2]
    end
    return ocr_sq(x)
end
function ocr_windows_down(W, x)
    @inbounds for j in 1:((length(x) - 64) >> 1), i in 1:64
        x[2 * j - i + 64] = W[2 * j - i + 64] * x[2 * j - i + 64]
    end
    return ocr_sq(x)
end
# Neighbours: a step reads what the last one wrote.
function ocr_pairs(W, x)
    @inbounds for i in 1:(length(x) - 1)
        a, b, c, d = W[i], W[i + 1], x[i], x[i + 1]
        x[i], x[i + 1] = a * c, b * d
    end
    return ocr_sq(x)
end

const OCR_LONG = [0.5 + 0.01 * i + 0.2 * (i % 3) for i in 1:80]
const OCR_VECTOR = [1.0, 2.0, 1.5, 2.5, 0.5]
const OCR_MATRIX = [1.0 2.0 1.5; 2.5 0.5 1.25]
const OCR_LATE = (
    (ocr_both, OCR_VECTOR), (ocr_only, OCR_VECTOR), (ocr_apart, OCR_VECTOR), (ocr_copied, OCR_VECTOR),
    (ocr_twice, OCR_VECTOR), (ocr_dots, OCR_VECTOR), (ocr_dots, OCR_MATRIX), (ocr_blas, OCR_VECTOR),
    (ocr_shift, OCR_VECTOR), (ocr_columns, OCR_MATRIX), (ocr_view, OCR_MATRIX), (ocr_product, OCR_MATRIX),
    (ocr_column_dots_late, OCR_MATRIX), (ocr_picked_late, OCR_MATRIX),
    (ocr_one_element, OCR_VECTOR), (ocr_picked_count, OCR_VECTOR), (ocr_picked_shape, OCR_MATRIX),
    (ocr_picked_twice, OCR_MATRIX), (ocr_dynamic, OCR_VECTOR), (ocr_dynamic_apart, OCR_VECTOR),
    (ocr_returned, OCR_VECTOR), (ocr_blas_twice, OCR_VECTOR), (ocr_stride, OCR_VECTOR),
    (ocr_steps, OCR_VECTOR), (ocr_windows, OCR_LONG), (ocr_windows_down, OCR_LONG), (ocr_pairs, OCR_VECTOR),
)
const OCR_READ_FIRST = (
    (ocr_first, OCR_VECTOR), (ocr_loop, OCR_VECTOR), (ocr_loop, OCR_MATRIX), (ocr_unread, OCR_VECTOR),
    (ocr_dotted, OCR_VECTOR), (ocr_dotted, OCR_MATRIX), (ocr_dotted_sum, OCR_VECTOR),
    (ocr_mapped, OCR_MATRIX), (ocr_blas_first, OCR_VECTOR), (ocr_ahead, OCR_VECTOR),
    (ocr_nested, OCR_MATRIX), (ocr_by_row, OCR_MATRIX), (ocr_next_column, OCR_MATRIX),
    (ocr_column_dots, OCR_MATRIX), (ocr_picked_first, OCR_MATRIX), (ocr_checked, OCR_VECTOR),
    (ocr_picked_sizes, OCR_MATRIX),
)

@testset "Reads of overwritten data through a Const array" begin
    @testset "$mode" for mode in OCR_MODES
        @testset "one array, read late: $f $(ndims(x0))d" for (f, x0) in OCR_LATE
            x = copy(x0)
            @test_throws OCRError ocr_gradient(Val(mode), f, x, x)
        end
        @testset "one array, read first: $f $(ndims(x0))d" for (f, x0) in OCR_READ_FIRST
            x = copy(x0)
            @test ocr_gradient(Val(mode), f, x, x) ≈ ocr_reference(f, x0, true)
        end
        @testset "two arrays: $f $(ndims(x0))d" for (f, x0) in (OCR_LATE..., OCR_READ_FIRST...)
            @test ocr_gradient(Val(mode), f, copy(x0), copy(x0)) ≈ ocr_reference(f, x0, false)
        end
    end
end

# Runtime activity does not help here, so the error must not advise it.
# Reads and writes that are no loads and stores of single numbers, or go through another array object.
# The derivative of the sum is 2 for each element, all of it through `W`.
function ocr_wrapped(W, x)
    y = unsafe_wrap(Array, pointer(W), length(W))
    ocr_double!(x)
    return sum(y)
end
function ocr_bits(W, x)
    ocr_double!(x)
    y = zero(W)
    GC.@preserve W y for i in eachindex(W)
        unsafe_store!(Ptr{UInt64}(pointer(y)), unsafe_load(Ptr{UInt64}(pointer(W)), i), i)
    end
    return sum(y)
end
# Two numbers at a time from every place, so that a step reads what the last one wrote.
function ocr_wide(W, x)
    T = NTuple{2, Core.VecElement{Float64}}
    GC.@preserve W x for i in 1:(length(x) - 1)
        a, b = unsafe_load(Ptr{T}(pointer(W, i)))
        c, d = unsafe_load(Ptr{T}(pointer(x, i)))
        unsafe_store!(Ptr{T}(pointer(x, i)), (Core.VecElement(a.value * c.value), Core.VecElement(b.value * d.value)))
    end
    return ocr_sq(x)
end
# The store is followed by an error that the function catches.
function ocr_caught(W, x)
    try
        ocr_double!(x)
        length(x) > 2 && throw(DomainError(1))
    catch
    end
    return ocr_sq(W)
end
# Moves the second element, which was written, to the first place.
function ocr_popped(W, x)
    x[2] = 2 * x[2]
    popfirst!(W)
    return W[1]
end

@testset "Hidden reads: $f $mode" for f in (ocr_wrapped, ocr_bits, ocr_wide, ocr_caught, ocr_popped), mode in OCR_MODES
    f === ocr_popped && mode === :forward && continue
    x = copy(OCR_VECTOR)
    @test_throws OCRError ocr_gradient(Val(mode), f, x, x)
end

# Doubles the array itself and then sums it under both names: the gradient lost one of the sums.
# With two arrays it doubles a copy.
function ocr_reported(W, x)
    c = x === W ? x : copy(x)
    ocr_double!(c)
    return ocr_sq(c) + ocr_sq(W)
end

@testset "Compared with the Const array: $mode" for mode in OCR_MODES
    x = copy(OCR_VECTOR)
    @test_throws OCRError ocr_gradient(Val(mode), ocr_reported, x, x)
    @test ocr_gradient(Val(mode), ocr_reported, 3 .* OCR_VECTOR, copy(OCR_VECTOR)) ≈ 8 .* OCR_VECTOR
end

@testset "What the error says" begin
    x = copy(OCR_VECTOR)
    err = try
        ocr_gradient(Val(:thunk), ocr_both, x, x)
        nothing
    catch e
        e
    end
    @test err isa OCRError
    text = sprint(showerror, err)
    @test occursin("The derivative of values stored in an array would be lost", text)
    @test !occursin("runtime activity", text)
end

# The program takes the column length from another matrix first, then from `W`: what it stores in the
# first step lies where the second one reads.
function ocr_other_size(W, x, other)
    n = 0
    for j in 2:-1:1
        if j == 2
            ocr_picked()
            src = other
        else
            src = W
        end
        n = size(src, 1)
        for i in axes(x, 1)
            k = (j - 1) * n + i
            x[k] = W[k] * x[k]
        end
    end
    return ocr_sq(x)
end
@testset "Sizes of another array: $mode" for mode in OCR_MODES
    late(W, x) = ocr_other_size(W, x, zeros(1, 1))
    own(W, x) = ocr_other_size(W, x, W)
    x = copy(OCR_MATRIX)
    @test_throws OCRError ocr_gradient(Val(mode), late, x, x)
    @test ocr_gradient(Val(mode), own, copy(OCR_MATRIX), copy(OCR_MATRIX)) ≈ ocr_reference(own, OCR_MATRIX, false)
end

# The last element but one, through `W`, is what the previous step wrote: `x` grew in between.
function ocr_grown(W, x)
    s = 0.0
    for _ in 1:2
        s += W[length(W) - 1]
        x[length(x)] = 2 * x[length(x)]
        push!(x, 1.0)
    end
    return s
end

# Without the growth, that element is never written.
function ocr_not_grown(W, x)
    s = zero(eltype(x))
    for _ in 1:2
        s += W[length(W) - 1]
        x[length(x)] = 2 * x[length(x)]
    end
    return s + ocr_sq(x)
end

@testset "A vector that grows: $mode" for mode in OCR_MODES
    x = copy(OCR_VECTOR)
    @test_throws OCRError ocr_gradient(Val(mode), ocr_grown, x, x)
    x = copy(OCR_VECTOR)
    @test ocr_gradient(Val(mode), ocr_not_grown, x, x) ≈ ocr_reference(ocr_not_grown, OCR_VECTOR, true)
end

# Arrays that share memory without being the same: `x[i]` is `W[i + 1]`, which the next step reads.
@testset "Arrays that overlap: $mode" for mode in OCR_MODES
    data = copy(OCR_VECTOR)
    n = length(data) - 1
    GC.@preserve data begin
        W = unsafe_wrap(Array, pointer(data), n)
        x = unsafe_wrap(Array, pointer(data, 2), n)
        @test_throws OCRError ocr_gradient(Val(mode), ocr_loop, W, x)
    end
end

# Two array objects around the same data. What is only proved for one object raises; nothing may
# lose a derivative without an error.
@testset "Two objects, one memory: $mode" for mode in OCR_MODES
    @testset "$f" for (f, x0) in OCR_READ_FIRST
        x = copy(x0)
        GC.@preserve x begin
            W = unsafe_wrap(Array, pointer(x), size(x))
            grad = try
                ocr_gradient(Val(mode), f, W, x)
            catch err
                err isa OCRError || rethrow()
                nothing
            end
            @test grad === nothing || grad ≈ ocr_reference(f, x0, true)
        end
    end
end

# After a store to row 1, the broadcast loop starts at row 2. A read of
# row 1 would see the store. Only a guard on the same dimension rules it out.
@testset "Broadcast indices after the first row" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i64*" : "ptr"
        rows = Enzyme.Compiler.array_size_byte(1, 2) ÷ sizeof(Int)
        cols = Enzyme.Compiler.array_size_byte(2, 2) ÷ sizeof(Int)
        @testset "$case" for case in (
                :equal, :unequal, :other_dimension, :other_bound, :reversed, :bypass,
                :resize, :compound, :unknown_rank, :vector, :other_field,
            )
            guard = "icmp eq i64 %rows, 1"
            case == :unequal && (guard = "icmp ne i64 %rows, 1")
            case == :other_dimension && (guard = "icmp eq i64 %cols, 1")
            case == :other_bound && (guard = "icmp eq i64 %rows, 2")
            case == :compound && (guard = "and i1 %one, %flag")
            entry = case == :bypass ? "br i1 %flag, label %start, label %check" : "br label %check"
            edges = case in (:unequal, :reversed) ? "label %start, label %exit" : "label %exit, label %start"
            # Two objects with the same data and sizes can have different flags or capacities.
            field = case == :vector ? cols : case == :other_field ? rows - 1 : rows
            mod = parse(
                LLVM.Module, """
                define void @column($ptr %dst, $ptr %src, i1 %flag, $ptr %data) {
                entry:
                    %a = getelementptr i64, $ptr %dst, i64 $field
                    %b = getelementptr i64, $ptr %src, i64 $field
                    %c = getelementptr i64, $ptr %dst, i64 $cols
                    %rows = load i64, $ptr %a
                    %source_rows = load i64, $ptr %b
                    %cols = load i64, $ptr %c
                    store i64 0, $ptr %data
                    %single = icmp eq i64 %source_rows, 1
                    $entry
                check:
                    %one = icmp eq i64 %rows, 1
                    %test = $guard
                    br i1 %test, $edges
                start:
                    br label %loop
                loop:
                    %row = phi i64 [ 2, %start ], [ %next, %loop ]
                    %index = select i1 %single, i64 1, i64 %row
                    %offset = add i64 %index, -1
                    %p = getelementptr i64, $ptr %data, i64 %offset
                    %val = load i64, $ptr %p
                    %next = add i64 %row, 1
                    %last = icmp eq i64 %row, %rows
                    br i1 %last, label %exit, label %loop
                exit:
                    ret void
                }
                """,
            )
            @test LLVM.verify(mod) === nothing
            fn = mod.functions["column"]
            arrays = LLVM.Value[fn.parameters[1], fn.parameters[2]]
            dims = case == :vector ? 1 : case == :unknown_rank ? 0 : 2
            facts = Enzyme.Compiler.OffsetFacts(fn)
            scope = Enzyme.Compiler.OffsetScope(facts, arrays, case != :resize, dims)
            union!(scope.sure, arrays)
            store = only(i for i in fn.entry.instructions if i isa LLVM.StoreInst)
            load = only(i for i in only(scope.loops).header.instructions if i isa LLVM.LoadInst)
            push!(scope.blocks, load.parent, store.parent)
            _, at = Enzyme.Compiler.pointer_place(scope, load.operands[1])
            first_row = Enzyme.Compiler.constant_offset(0)
            safe = case in (:equal, :unequal)
            @test Enzyme.Compiler.reads_before_write(scope, load, store, at, first_row, 8) == safe
            # Reading the previous row must still count as a read of row 1.
            previous = Enzyme.Compiler.plus(at, Enzyme.Compiler.constant_offset(-8))
            @test !Enzyme.Compiler.reads_before_write(scope, load, store, previous, first_row, 8)
            # A proof kept for other pairs of arrays must say that it asked about this argument.
            if case == :equal
                asked = Set{Tuple{LLVM.Value, Int}}()
                unnamed = Enzyme.Compiler.OffsetScope(facts, LLVM.Value[], true, dims, asked)
                index = only(i for i in load.parent.instructions if i isa LLVM.SelectInst)
                @test !Enzyme.Compiler.excludes_singleton(unnamed, index, index.operands[1].operands[1])
                @test (fn.parameters[2], Enzyme.Compiler.ARGUMENT_ITSELF) in asked
            end
        end
    end
end
