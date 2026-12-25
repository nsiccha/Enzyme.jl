using Enzyme, LinearAlgebra, Test

# A function that stores something in an array which it has from a global, and reads it back from there.
#
# What Enzyme reads from a global is constant, so what the function stores there has no derivative: the
# gradient lost the part that goes through the array, without an error. The derivative now raises if the function
# may read an element after it stored something with a derivative there (src/compiler/overwritten_reads.jl).
# See test/overwritten_global_reads.jl for arrays that are also a `Const` argument.

const OGBError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct OGBCache
    n::Int
    work::Vector{Float64}
end
struct OGBNested
    cache::OGBCache
end

const OGB_REF = Ref(zeros(3))
const OGB_ARRAY = zeros(3)
const OGB_CACHE = OGBCache(1, zeros(3))
const OGB_NESTED = OGBNested(OGBCache(1, zeros(3)))
const OGB_MATRIX = zeros(3, 3)
const OGB_LATE = Ref{Union{Nothing, Vector{Float64}}}(nothing)
const OGB_OTHER = zeros(3)
const OGB_LOG = Float64[]
const OGB_TABLE = [2.0, 3.0, 4.0]
const OGB_SQUARE = [2.0 0.0 1.0; 0.0 1.0 0.0; 1.0 0.0 3.0]

function ogb_fill!(y, x)
    for i in eachindex(x)
        y[i] = 2 * x[i]
    end
    return nothing
end
function ogb_squares(y)
    s = 0.0
    for i in eachindex(y)
        s += y[i]^2
    end
    return s
end
@noinline ogb_fill_global!(x) = ogb_fill!(OGB_ARRAY, x)
@noinline ogb_read_global() = ogb_squares(OGB_ARRAY)
@noinline ogb_fill_given!(y, x) = ogb_fill!(y, x)

ogb_broadcast(x) = (OGB_REF[] .= 2 .* x; sum(abs2, OGB_REF[]))
ogb_ref(x) = (ogb_fill!(OGB_REF[], x); ogb_squares(OGB_REF[]))
ogb_array(x) = (ogb_fill!(OGB_ARRAY, x); ogb_squares(OGB_ARRAY))
ogb_field(x) = (ogb_fill!(OGB_CACHE.work, x); ogb_squares(OGB_CACHE.work))
ogb_nested(x) = (ogb_fill!(OGB_NESTED.cache.work, x); ogb_squares(OGB_NESTED.cache.work))
ogb_called(x) = (ogb_fill_global!(x); ogb_squares(OGB_ARRAY))
ogb_read_called(x) = (ogb_fill!(OGB_ARRAY, x); ogb_read_global())
ogb_both_called(x) = (ogb_fill_global!(x); ogb_read_global())
ogb_given(x) = (ogb_fill_given!(OGB_REF[], x); ogb_squares(OGB_REF[]))
ogb_matrix(x) = (ogb_fill!(view(OGB_MATRIX, :, 1), x); ogb_squares(OGB_MATRIX))
ogb_mul(x) = (mul!(OGB_ARRAY, OGB_SQUARE, x); dot(OGB_ARRAY, OGB_ARRAY))
ogb_one_element(x) = (OGB_ARRAY[2] = x[1]; OGB_ARRAY[2] * x[2])
const OGB_LOST = (
    ogb_broadcast, ogb_ref, ogb_array, ogb_field, ogb_nested, ogb_called, ogb_read_called, ogb_both_called, ogb_given,
    ogb_matrix, ogb_mul,
)

# Each call starts with the same numbers in the global arrays.
function ogb_reset!()
    fill!(OGB_ARRAY, 0)
    fill!(OGB_OTHER, 0)
    empty!(OGB_LOG)
    return nothing
end

function ogb_gradient(::Val{:reverse}, f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    return dx
end
function ogb_gradient(::Val{:thunk}, f, x)
    dx = zero(x)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{typeof(x)})
    tape, _, _ = fwd(Const(f), Duplicated(x, dx))
    rev(Const(f), Duplicated(x, dx), 1.0, tape)
    return dx
end
function ogb_gradient(::Val{:forward}, f, x)
    grad = zero(x)
    for k in eachindex(x)
        dx = zero(x)
        dx[k] = 1.0
        ogb_reset!()
        grad[k] = only(autodiff(Forward, Const(f), Duplicated(copy(x), dx)))
    end
    return grad
end
ogb_x() = [1.0, 2.0, 1.5]
const OGB_MODES = (:reverse, :thunk, :forward)

@testset "$f loses a derivative ($mode)" for f in OGB_LOST, mode in OGB_MODES
    @test_throws OGBError ogb_gradient(Val(mode), f, ogb_x())
end

@testset "The error names the store and the read" begin
    message = try
        ogb_gradient(Val(:reverse), ogb_array, ogb_x())
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("in an array that it has from a global", message)
    @test occursin("The store: ", message)
    @test occursin("The read: ", message)
end

@testset "A number instead of an array ($mode)" for mode in (Reverse, Forward)
    f(a) = (fill!(OGB_ARRAY, a); ogb_squares(OGB_ARRAY))
    @test_throws OGBError mode == Reverse ? autodiff(Reverse, f, Active, Active(2.0)) : autodiff(Forward, f, Duplicated(2.0, 1.0))
end

# These lose nothing.
function ogb_table(x)
    s = 0.0
    for i in eachindex(x)
        s += OGB_TABLE[i] * x[i]
    end
    return s
end
# Reads the array before it stores something there.
function ogb_read_first(x)
    s = 0.0
    for i in eachindex(x)
        s += OGB_OTHER[i] * x[i]
    end
    for i in eachindex(x)
        OGB_OTHER[i] = x[i]
    end
    return s + x[1]
end
# The result does not depend on what it stores.
function ogb_only_stored(x)
    ogb_fill!(OGB_ARRAY, x)
    return ogb_squares(x)
end
# Stores numbers without a derivative, and reads them.
function ogb_constants(x)
    for i in eachindex(OGB_ARRAY)
        OGB_ARRAY[i] = i
    end
    s = 0.0
    for i in eachindex(x)
        s += OGB_ARRAY[i] * x[i]
    end
    return s
end
# Adds up in the array, which it reads for that only.
function ogb_total(x)
    s = 0.0
    for i in eachindex(x)
        OGB_ARRAY[1] += x[i]
        s += x[i]^2
    end
    return s
end
# Remembers its input, and only compares it.
function ogb_compared(x)
    for i in eachindex(x)
        OGB_ARRAY[i] = x[i]
    end
    return OGB_ARRAY[1] > 100 ? 2 * x[1] : 3 * x[1]
end
# Keeps a log that it does not read.
function ogb_log(x)
    s = 0.0
    for i in eachindex(x)
        s += x[i]^2
        push!(OGB_LOG, s)
    end
    return s
end
const OGB_KEPT = (
    (ogb_table, x -> OGB_TABLE), (ogb_read_first, x -> [1.0, 0.0, 0.0]), (ogb_only_stored, x -> 2 .* x),
    (ogb_constants, x -> [1.0, 2.0, 3.0]), (ogb_total, x -> 2 .* x), (ogb_compared, x -> [3.0, 0.0, 0.0]), (ogb_log, x -> 2 .* x),
)

@testset "$f loses nothing ($mode)" for (f, expected) in OGB_KEPT, mode in OGB_MODES
    x = ogb_x()
    ogb_reset!()
    @test ogb_gradient(Val(mode), f, x) ≈ expected(x)
end

# The buffer is allocated by the first call.
function ogb_allocates(x)
    if OGB_LATE[] === nothing
        OGB_LATE[] = zeros(length(x))
    end
    h = OGB_LATE[]::Vector{Float64}
    ogb_fill!(h, x)
    return ogb_squares(h)
end
@testset "A buffer that the first call allocates ($mode)" for mode in OGB_MODES
    x = ogb_x()
    OGB_LATE[] = nothing
    for call in 1:3
        grad = try
            ogb_gradient(Val(mode), ogb_allocates, x)
        catch e
            e isa OGBError || rethrow()
            nothing
        end
        @test grad === nothing || grad ≈ 8 .* x
    end
end

# What is stored in the global goes nowhere else, so for the activity analysis it is constant. Whether it finds that
# depends on what else the function does, such as a copy into an array that nothing reads.
@noinline ogb_squares_called(y) = ogb_squares(y)
function ogb_copied_first(x)
    y = zero(x)
    copyto!(y, OGB_ARRAY)
    OGB_ARRAY[1] = x[1]
    return ogb_squares_called(OGB_ARRAY)
end
function ogb_copied_last(x)
    y = zero(x)
    OGB_ARRAY[1] = x[1]
    s = ogb_squares_called(OGB_ARRAY)
    copyto!(y, OGB_ARRAY)
    return s
end
function ogb_through_array(x)
    y = zero(x)
    copyto!(y, OGB_ARRAY)
    y[1] = 2 * x[1]
    OGB_ARRAY[1] = y[1]
    return ogb_squares_called(OGB_ARRAY)
end
function ogb_through_ref(x)
    y = zero(x)
    copyto!(y, OGB_ARRAY)
    r = Ref(y)
    r[][1] = x[1]
    OGB_ARRAY[1] = y[1]
    return ogb_squares_called(OGB_ARRAY)
end
@testset "$f raises after a copy ($mode)" for f in (ogb_copied_first, ogb_copied_last, ogb_through_array, ogb_through_ref), mode in OGB_MODES
    ogb_reset!()
    @test_throws OGBError ogb_gradient(Val(mode), f, ogb_x())
end

# The same for a global that is also the `Const` argument.
ogb_from_const(w, x) = (y = zero(x); copyto!(y, w); OGB_ARRAY[1] = x[1]; ogb_squares_called(w))
@testset "A Const array written through its global, after a copy" begin
    x = ogb_x()
    ogb_reset!()
    @test_throws OGBError autodiff(Reverse, Const(ogb_from_const), Active, Const(OGB_ARRAY), Duplicated(x, zero(x)))
    @test_throws OGBError autodiff(Forward, Const(ogb_from_const), Const(OGB_ARRAY), Duplicated(x, one.(x)))
    # Not the global.
    dx = zero(x)
    autodiff(Reverse, Const(ogb_from_const), Active, Const([1.0, 2.0, 3.0]), Duplicated(x, dx))
    @test iszero(dx)
end

# What is stored does not depend on the input, also if it comes from another array or from the size of the input.
function ogb_scaled_table(c, x)
    h = similar(c)
    for i in eachindex(c)
        h[i] = 2 * c[i]
    end
    for i in eachindex(h)
        OGB_ARRAY[i] = h[i]
    end
    return dot(OGB_ARRAY, x)
end
function ogb_weights(c, x)
    for i in eachindex(x)
        OGB_ARRAY[i] = 1 / length(x)
    end
    return dot(OGB_ARRAY, x)
end
function ogb_copied_table(c, x)
    y = zero(x)
    copyto!(y, OGB_ARRAY)
    OGB_ARRAY[1] = c[1]
    return OGB_ARRAY[1] * x[1]
end
const OGB_FROM_CONSTANTS = (
    (ogb_scaled_table, [2.0, 4.0, 6.0]), (ogb_weights, fill(1 / 3, 3)), (ogb_copied_table, [1.0, 0.0, 0.0]),
)
@testset "$f stores no derivative" for (f, expected) in OGB_FROM_CONSTANTS
    c, x = [1.0, 2.0, 3.0], ogb_x()
    ogb_reset!()
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Const(c), Duplicated(x, dx))
    @test dx ≈ expected
    for k in eachindex(x)
        ogb_reset!()
        @test only(autodiff(Forward, Const(f), Const(c), Duplicated(x, Float64.(eachindex(x) .== k)))) ≈ expected[k]
    end
end
