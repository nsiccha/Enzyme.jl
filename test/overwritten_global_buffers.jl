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
# Another product reads what the first one stored, at once or in the next step of a loop.
ogb_mul_twice(x) = (y = zero(x); mul!(OGB_ARRAY, OGB_SQUARE, x); mul!(y, OGB_SQUARE, OGB_ARRAY); sum(y))
function ogb_mul_loop(x)
    y = zero(x)
    for _ in 1:2
        mul!(y, OGB_SQUARE, OGB_ARRAY)
        mul!(OGB_ARRAY, OGB_SQUARE, x)
    end
    return sum(y)
end
ogb_one_element(x) = (OGB_ARRAY[2] = x[1]; OGB_ARRAY[2] * x[2])
# The object that holds the array goes to a function, or the function chooses between two.
struct OGBModel
    cache::OGBCache
    n::Int
end
const OGB_SECOND = OGBCache(2, zeros(3))
const OGB_FIRST = Ref(true)
@noinline ogb_store!(cache, x) = ogb_fill!(cache.work, x)
@noinline ogb_read(cache) = ogb_squares(cache.work)
@noinline ogb_store_in!(model, x) = ogb_fill!(model.cache.work, x)
@noinline ogb_read_in(model) = ogb_squares(model.cache.work)
@noinline ogb_choose() = OGB_FIRST[] ? OGB_CACHE : OGB_SECOND
@noinline ogb_call(g, x) = g(x)
ogb_given_object(x) = (ogb_store!(OGB_CACHE, x); ogb_squares(OGB_CACHE.work))
ogb_given_objects(x) = (ogb_store!(OGB_CACHE, x); ogb_read(OGB_CACHE))
ogb_given_nested(x) = (ogb_store_in!(OGB_NESTED, x); ogb_read_in(OGB_NESTED))
ogb_in_struct(x) = (model = OGBModel(OGB_CACHE, length(x)); ogb_store_in!(model, x); ogb_read_in(model))
ogb_in_closure(x) = (cache = OGB_CACHE; ogb_call(z -> ogb_store!(cache, z), x); ogb_call(z -> ogb_read(cache), x))
ogb_chosen(x) = (cache = OGB_FIRST[] ? OGB_CACHE : OGB_SECOND; ogb_fill_given!(cache.work, x); ogb_squares(cache.work))
ogb_chosen_call(x) = (cache = ogb_choose(); ogb_fill_given!(cache.work, x); ogb_squares(cache.work))
ogb_each_of_two(x) = sum(cache -> (ogb_store!(cache, x); ogb_read(cache)), (OGB_CACHE, OGB_SECOND))
# LLVM loads the global in both branches of the test whether `x` is empty, and joins the two (Julia 1.12).
function ogb_joined(x)
    y = zero(x)
    ogb_fill_given!(OGB_CACHE.work, x)
    s = ogb_squares(y) + OGB_CACHE.work[3]
    OGB_CACHE.work[1] = x[2]
    return s
end
# The choice is between two fields, or between objects that have the array in different places.
mutable struct OGBPair
    first::Vector{Float64}
    second::Vector{Float64}
end
mutable struct OGBOther
    work::Vector{Float64}
    n::Int
end
const OGB_PAIR = OGBPair(zeros(3), zeros(3))
const OGB_REVERSED = OGBOther(zeros(3), 5)
function ogb_chosen_field(x)
    ogb_fill_given!(OGB_FIRST[] ? OGB_PAIR.first : OGB_PAIR.second, x)
    return ogb_squares(OGB_FIRST[] ? OGB_PAIR.first : OGB_PAIR.second)
end
function ogb_chosen_type(x)
    cache = OGB_FIRST[] ? OGB_CACHE : OGB_REVERSED
    ogb_fill_given!(cache.work, x)
    return ogb_squares(cache.work)
end
function ogb_one_type(x)
    cache = OGB_FIRST[] ? OGB_CACHE : OGB_REVERSED
    cache isa OGBCache || return x[1]
    ogb_fill_given!(cache.work, x)
    return ogb_squares(cache.work)
end
# LLVM splits the address of the field into an object and an offset, and joins both after the copy.
function ogb_joined_choice(x)
    first = OGB_FIRST[]
    y = zero(x)
    copyto!(y, (first ? OGB_CACHE : OGB_NESTED.cache).work)
    s = ogb_squares(y)
    ogb_call(z -> ogb_store!(first ? OGB_CACHE : OGB_NESTED.cache, z), x)
    return s + (first ? OGB_CACHE : OGB_NESTED.cache).work[2] * x[1]
end
# The object is in another one that a function makes, returns or fills, or in a struct that it returns.
mutable struct OGBHolder
    cache::OGBCache
    n::Int
end
struct OGBOne
    cache::OGBCache
end
struct OGBLarge
    cache::OGBCache
    a::Int
    b::Float64
    c::Int
    last::OGBCache
end
@noinline ogb_new_holder() = OGBHolder(OGB_CACHE, 1)
@noinline ogb_new_one() = OGBOne(OGB_CACHE)
@noinline ogb_new_model() = OGBModel(OGB_CACHE, 1)
@noinline ogb_new_large() = OGBLarge(OGB_SECOND, 1, 2.0, 3, OGB_CACHE)
@noinline ogb_new_names() = (first = OGB_SECOND, then = OGB_CACHE, n = 1)
@noinline ogb_put!(ref) = (ref[] = OGB_CACHE; nothing)
ogb_in_ref(x) = (ref = Ref(OGB_CACHE); ogb_call(z -> ogb_store!(ref[], z), x); ogb_read(OGB_CACHE))
ogb_in_refs(x) = (ref = Ref(Ref(OGB_CACHE)); ogb_call(z -> ogb_store!(ref[][], z), x); ogb_read(OGB_CACHE))
@noinline ogb_new_ref(n) = (Ref(OGB_CACHE), n)
ogb_returned_ref(x) = (ogb_store!(ogb_new_ref(length(x))[1][], x); ogb_read(OGB_CACHE))
ogb_in_holder(x) = (holder = OGBHolder(OGB_CACHE, 1); ogb_store_in!(holder, x); ogb_read_in(holder))
ogb_returned_holder(x) = (ogb_store_in!(ogb_new_holder(), x); ogb_read_in(ogb_new_holder()))
ogb_returned_one(x) = (ogb_store_in!(ogb_new_one(), x); ogb_read_in(ogb_new_one()))
ogb_returned_model(x) = (ogb_store_in!(ogb_new_model(), x); ogb_read_in(ogb_new_model()))
ogb_returned_large(x) = (ogb_store!(ogb_new_large().last, x); ogb_read(ogb_new_large().last))
ogb_returned_names(x) = (ogb_fill!(ogb_new_names().then.work, x); ogb_squares(ogb_new_names().then.work))
function ogb_put_in_ref(x)
    ref = Ref(OGB_SECOND)
    ogb_put!(ref)
    ogb_store!(ref[], x)
    return ogb_read(OGB_CACHE)
end
# The choice is between two arrays, and the array is in a struct that is a field.
struct OGBInline
    n::Int
    inner::OGBModel
end
const OGB_INLINE = Ref(OGBInline(1, OGBModel(OGBCache(1, zeros(3)), 2)))
function ogb_chosen_array(x)
    ogb_fill_given!(OGB_FIRST[] ? OGB_ARRAY : OGB_OTHER, x)
    return ogb_squares(OGB_FIRST[] ? OGB_ARRAY : OGB_OTHER)
end
ogb_inline(x) = (ogb_fill_given!(OGB_INLINE[].inner.cache.work, x); ogb_squares(OGB_INLINE[].inner.cache.work))
# Arrays that `unsafe_wrap` puts around the buffer. Each has derivative storage of its own.
@inline ogb_wrap(y) = unsafe_wrap(Array, pointer(y), length(y))
ogb_two_wrappers(x) = (ogb_fill!(ogb_wrap(OGB_ARRAY), x); ogb_squares(ogb_wrap(OGB_ARRAY)))
ogb_wrapper_stored(x) = (ogb_fill!(ogb_wrap(OGB_ARRAY), x); ogb_squares(OGB_ARRAY))
ogb_wrapper_read(x) = (ogb_fill!(OGB_REF[], x); ogb_squares(ogb_wrap(OGB_REF[])))
ogb_wrapper_shifted(x) = (unsafe_wrap(Array, pointer(OGB_ARRAY, 2), 2)[1] = x[1]; OGB_ARRAY[2] * x[2])
@noinline ogb_read_both(w) = ogb_squares(w) + ogb_squares(OGB_ARRAY)
ogb_wrapper_and_global(x) = (w = ogb_wrap(OGB_ARRAY); ogb_fill!(w, x); ogb_read_both(w))
function ogb_wrapper_or_global(x)
    w = OGB_FIRST[] ? ogb_wrap(OGB_ARRAY) : OGB_ARRAY
    ogb_fill!(w, x)
    return ogb_squares(OGB_ARRAY)
end
# These lose nothing.
@noinline ogb_read_given(w) = ogb_squares(w)
ogb_one_wrapper(x) = (w = ogb_wrap(OGB_ARRAY); ogb_fill!(w, x); ogb_squares(w))
ogb_wrapper_given(x) = (w = ogb_wrap(OGB_ARRAY); ogb_fill_given!(w, x); ogb_read_given(w))
ogb_wrapper_only_read(x) = dot(ogb_wrap(OGB_TABLE), x)
ogb_wrapper_only_stored(x) = (ogb_fill!(ogb_wrap(OGB_ARRAY), x); sum(abs2, x))

const OGB_LOST = (
    ogb_two_wrappers, ogb_wrapper_stored, ogb_wrapper_read, ogb_wrapper_shifted, ogb_wrapper_and_global, ogb_wrapper_or_global,
    ogb_chosen_field, ogb_chosen_type, ogb_one_type, ogb_joined_choice, ogb_given_object, ogb_given_objects,
    ogb_given_nested, ogb_in_struct, ogb_in_closure, ogb_chosen, ogb_chosen_call, ogb_each_of_two, ogb_joined,
    ogb_in_ref, ogb_in_refs, ogb_returned_ref, ogb_in_holder, ogb_returned_holder, ogb_returned_one, ogb_returned_model, ogb_returned_large,
    ogb_returned_names, ogb_put_in_ref, ogb_chosen_array, ogb_inline,
    ogb_broadcast, ogb_ref, ogb_array, ogb_field, ogb_nested, ogb_called, ogb_read_called, ogb_both_called, ogb_given,
    ogb_matrix, ogb_mul, ogb_mul_twice, ogb_mul_loop,
)

# Each call starts with the same numbers in the global arrays.
function ogb_reset!()
    fill!(OGB_ARRAY, 0)
    fill!(OGB_OTHER, 0)
    fill!(OGB_SECOND.work, 0)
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
# The same, where an index out of bounds would be caught.
function ogb_table_or_number(x)
    s = 0.0
    try
        for i in eachindex(x)
            s += OGB_TABLE[i] * x[i]
        end
    catch
        return -1.0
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
# The same functions, given other objects.
ogb_two_objects(x) = (ogb_store!(OGB_CACHE, x); ogb_read(OGB_SECOND) + sum(x))
ogb_own_object(x) = (cache = OGBCache(1, zeros(3)); ogb_store!(cache, x); ogb_read(cache) + ogb_read(OGB_CACHE))
function ogb_chosen_read(x)
    cache = OGB_FIRST[] ? OGB_CACHE : OGB_SECOND
    s = 0.0
    for i in eachindex(x)
        s += (cache.n + i) * x[i] + 0 * cache.work[i]
    end
    return s
end
# Another field of the struct that a function returns.
ogb_other_returned(x) = (ogb_store!(ogb_new_large().last, x); ogb_read(ogb_new_large().cache) + sum(x))
const OGB_KEPT = (
    (ogb_one_wrapper, x -> 8 .* x), (ogb_wrapper_given, x -> 8 .* x), (ogb_wrapper_only_read, x -> OGB_TABLE),
    (ogb_wrapper_only_stored, x -> 2 .* x),
    (ogb_other_returned, x -> ones(3)), (ogb_two_objects, x -> ones(3)), (ogb_own_object, x -> 8 .* x), (ogb_chosen_read, x -> [2.0, 3.0, 4.0]),
    (ogb_table, x -> OGB_TABLE), (ogb_table_or_number, x -> OGB_TABLE), (ogb_read_first, x -> [1.0, 0.0, 0.0]), (ogb_only_stored, x -> 2 .* x),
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

# Data whose type Julia only knows when the function runs, as in a script: each operation on it is a call for which
# Julia looks up the method then. The check does not see what such a call does with the array. Most only read it, so
# that does not count as a store. What the function itself stores before such a call is lost if the call reads it.
ogb_untyped_vector = [2.0, 3.0, 4.0]
ogb_untyped_matrix = [1.0 0.5 0.2; 0.0 1.0 0.3; 0.4 0.0 1.0]
const OGB_SETTINGS = Dict{Symbol, Any}(:weights => [1.0, 2.0, 3.0], :scale => 2.0)
const OGB_ANYTHING = Any[[1.0, 2.0, 3.0], 2.5]
struct OGBUntyped
    weights
    scale
end
const OGB_UNTYPED = OGBUntyped([1.0, 2.0, 3.0], 2.0)
ogb_dispatched(f, args...) = Base.inferencebarrier(f)(args...)

const OGB_READ_ONLY = (
    ("matrix", x -> sum(ogb_untyped_matrix * x), x -> [1.4, 1.5, 1.5]),
    ("matrix, twice", x -> sum(ogb_untyped_matrix * (ogb_untyped_matrix * x)), x -> vec(sum(ogb_untyped_matrix^2; dims = 1))),
    ("vector in dots", x -> sum(ogb_untyped_vector .* x .+ ogb_untyped_vector), x -> [2.0, 3.0, 4.0]),
    ("vector, dispatched", x -> ogb_dispatched(dot, ogb_untyped_vector, x), x -> [2.0, 3.0, 4.0]),
    ("Dict", x -> sum(OGB_SETTINGS[:weights] .* x) * OGB_SETTINGS[:scale], x -> [2.0, 4.0, 6.0]),
    ("Dict, twice", x -> sum(OGB_SETTINGS[:weights] .* (OGB_SETTINGS[:weights] .* x)), x -> [1.0, 4.0, 9.0]),
    ("vector of anything", x -> sum(OGB_ANYTHING[1] .* x) * OGB_ANYTHING[2], x -> [2.5, 5.0, 7.5]),
    ("number in a vector of anything", x -> sin(x[1]) * (OGB_ANYTHING[2] + 1) + x[2], x -> [3.5 * cos(x[1]), 1.0, 0.0]),
    ("struct", x -> sum(OGB_UNTYPED.weights .* x) * OGB_UNTYPED.scale, x -> [2.0, 4.0, 6.0]),
)
@testset "Reading an untyped $name ($mode)" for (name, f, expected) in OGB_READ_ONLY, mode in (:reverse, :forward)
    x = ogb_x()
    @test ogb_gradient(Val(mode), f, x) ≈ expected(ogb_x())
end
@testset "Stored here, read by a call that Julia looks up ($mode)" for mode in OGB_MODES
    ogb_reset!()
    @test_throws OGBError ogb_gradient(Val(mode), x -> (ogb_fill!(OGB_ARRAY, x); ogb_dispatched(ogb_squares, OGB_ARRAY)::Float64), ogb_x())
end

# One constant array under two names, in a function that Julia looks up at run time.
ogb_both_names(t, x) = ogb_dispatched(dot, t[1], x) + ogb_dispatched(dot, t[2], x)
@testset "One Const array twice, dispatched" begin
    w, x = [1.0, 2.0, 3.0], ogb_x()
    dx = zero(x)
    autodiff(Reverse, Const(ogb_both_names), Active, Const((w, w)), Duplicated(x, dx))
    @test dx ≈ 2 .* w
    @test only(autodiff(Forward, Const(ogb_both_names), Const((w, w)), Duplicated(x, [1.0, 0.0, 0.0]))) ≈ 2.0
end

# A buffer in a global without `const`. Julia 1.12 gets such a global from a function of the runtime.
ogb_untyped_buffer = zeros(3)
global ogb_typed_buffer::Vector{Float64} = zeros(3)
@noinline ogb_fill_untyped!(x) = ogb_fill!(ogb_untyped_buffer::Vector{Float64}, x)
@noinline ogb_read_untyped() = ogb_squares(ogb_untyped_buffer::Vector{Float64})
const OGB_UNTYPED_STORES = (
    ("asserted type", x -> (b = ogb_untyped_buffer::Vector{Float64}; ogb_fill!(b, x); ogb_squares(ogb_untyped_buffer::Vector{Float64}))),
    ("declared type", x -> (ogb_typed_buffer .= 2 .* x; sum(ogb_typed_buffer))),
    ("two functions", x -> (ogb_fill_untyped!(x); ogb_read_untyped())),
    ("dots", x -> (ogb_untyped_buffer .= 2 .* x; sum(ogb_untyped_buffer)::Float64)),
    (
        "loop", x -> (
            for i in 1:3
                ogb_untyped_buffer[i] = x[i]
            end; ogb_dispatched(ogb_squares, ogb_untyped_buffer)::Float64
        ),
    ),
    ("mul!", x -> (mul!(ogb_untyped_buffer, OGB_SQUARE, x); sum(ogb_untyped_buffer)::Float64)),
    (
        "untyped numbers", x -> (
            y = x ./ ogb_untyped_vector; for i in 1:3
                OGB_ARRAY[i] = y[i]
            end; ogb_squares(OGB_ARRAY)
        ),
    ),
)
@testset "Untyped global buffer, $name ($mode)" for (name, f) in OGB_UNTYPED_STORES, mode in (:reverse, :forward)
    ogb_reset!()
    fill!(ogb_untyped_buffer, 0.0)
    fill!(ogb_typed_buffer, 0.0)
    @test_throws OGBError ogb_gradient(Val(mode), f, ogb_x())
end

# Programs that keep something in a global, and don't read it back.
const OGB_LOSSES = Dict{Symbol, Float64}()
const OGB_STATES = Dict{Int, Vector{Float64}}()
const OGB_HISTORY = Any[]
const OGB_CALLS = Dict{Symbol, Int}()
const OGB_WEIGHTS = Dict{Int, Vector{Float64}}()
const OGB_KEEPING = (
    ("number in a Dict", x -> (s = ogb_squares(x); OGB_LOSSES[:loss] = s; s), x -> 2 .* x),
    ("vector in a Dict", x -> (y = 2 .* x; OGB_STATES[1] = y; sum(y)), x -> fill(2.0, 3)),
    ("vector in a log of anything", x -> (y = 2 .* x; push!(OGB_HISTORY, y); sum(y)), x -> fill(2.0, 3)),
    ("number of calls", x -> (OGB_CALLS[:f] = get(OGB_CALLS, :f, 0) + 1; ogb_squares(x)), x -> 2 .* x),
    ("table filled once", x -> (haskey(OGB_WEIGHTS, 3) || (OGB_WEIGHTS[3] = [1.0, 2.0, 3.0]); sum(OGB_WEIGHTS[3] .* x)), x -> [1.0, 2.0, 3.0]),
    ("product", x -> (mul!(OGB_ARRAY, OGB_SQUARE, x); ogb_squares(x)), x -> 2 .* x),
    ("product added to a buffer", x -> (mul!(OGB_ARRAY, OGB_SQUARE, x, 2.0, 1.0); ogb_squares(x)), x -> 2 .* x),
    ("untyped buffer that is only filled", x -> (ogb_untyped_buffer .= 2 .* x; ogb_squares(x)), x -> 2 .* x),
    ("untyped buffer read before it is filled", x -> (s = sum(ogb_untyped_buffer); ogb_untyped_buffer .= 2 .* x; ogb_squares(x) + 0 * s), x -> 2 .* x),
)
@testset "Kept in a global, $name ($mode)" for (name, f, expected) in OGB_KEEPING, mode in (:reverse, :forward)
    x = ogb_x()
    @test ogb_gradient(Val(mode), f, x) ≈ expected(ogb_x())
end

# Making room for a new entry copies the old entries. Only the functions that read
# the new entry from the log need a derivative for the log.
const OGB_ANY_LOG = Any[]
const OGB_TYPED_LOG = Vector{Float64}[]
ogb_append_any(x) = (y = 2 .* x; push!(OGB_ANY_LOG, y); sum(y))
ogb_append_typed(x) = (y = 2 .* x; push!(OGB_TYPED_LOG, y); sum(y))
ogb_read_any(x) = (push!(OGB_ANY_LOG, 2 .* x); sum(OGB_ANY_LOG[end]::Vector{Float64}))
ogb_read_typed(x) = (push!(OGB_TYPED_LOG, 2 .* x); sum(OGB_TYPED_LOG[end]))
ogb_read_any(x, i) = (push!(OGB_ANY_LOG, 2 .* x); sum(OGB_ANY_LOG[i]::Vector{Float64}))
ogb_read_typed(x, i) = (push!(OGB_TYPED_LOG, 2 .* x); sum(OGB_TYPED_LOG[i]))
function ogb_replace_existing(x)
    isempty(OGB_TYPED_LOG) && return sum(x)
    OGB_TYPED_LOG[1] = 2 .* x
    return sum(OGB_TYPED_LOG[1])
end

function ogb_log_derivative(mode, f, args...)
    x = ogb_x()
    if mode == :forward
        return only(autodiff(Forward, Const(f), Duplicated(x, ones(3)), args...))
    end
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx), args...)
    return dx
end

# On Julia 1.10 the compiler can replace history[end] with the vector just stored.
# Pass the index at run time to make sure that the derivative really reads the list.
ogb_log_index(history) = VERSION < v"1.11-" ? (Const(length(history) + 1),) : ()

@testset "Append to a global list of $T ($mode)" for (T, history, keep, read_back) in (
            (Any, OGB_ANY_LOG, ogb_append_any, ogb_read_any),
            (Vector{Float64}, OGB_TYPED_LOG, ogb_append_typed, ogb_read_typed),
        ), mode in (:reverse, :forward)
    empty!(history)
    sizehint!(history, 0)
    if T === Vector{Float64}
        @test ogb_gradient(Val(mode), ogb_replace_existing, ogb_x()) ≈ ones(3)
    end
    # Check the first call alone. An error on the second direction could hide a
    # lost derivative on the first, when the list had no elements yet.
    @test_throws OGBError ogb_log_derivative(mode, read_back, ogb_log_index(history)...)
    @test isempty(history)
    @test ogb_gradient(Val(mode), keep, ogb_x()) ≈ fill(2.0, 3)
    @test last(history) == 2 .* ogb_x()
    @test_throws OGBError ogb_log_derivative(mode, read_back, ogb_log_index(history)...)

    # Make the next append grow the backing memory even if an earlier call left spare space.
    if VERSION >= v"1.11-"
        memory = history.ref.mem
        capacity = length(memory) + 1 - Base.memoryrefoffset(history.ref)
        for _ in (length(history) + 1):capacity
            push!(history, zeros(3))
        end
    end
    before = copy(history)
    @test ogb_gradient(Val(mode), keep, ogb_x()) ≈ fill(2.0, 3)
    @test history[1:length(before)] == before
    @test length(history) == length(before) + (mode == :forward ? 3 : 1)
    if VERSION >= v"1.11-"
        @test history.ref.mem !== memory
    end
    empty!(history)
    sizehint!(history, 0)
    @test_throws OGBError ogb_log_derivative(mode, read_back, ogb_log_index(history)...)
    @test isempty(history)

    if VERSION < v"1.11-"
        # Also check the literal history[end]. If the load disappears the sum must
        # still receive the full derivative, even on the first call.
        for _ in 1:2
            result = try
                ogb_log_derivative(mode, read_back)
            catch err
                err isa OGBError || rethrow()
                nothing
            end
            @test result === nothing || result ≈ (mode == :forward ? 6.0 : fill(2.0, 3))
        end
    end
end

# Several such lists are compared in one check.
ogb_append_both(x) = (y = 2 .* x; push!(OGB_ANY_LOG, y); push!(OGB_TYPED_LOG, 3 .* x); sum(y))
ogb_append_shared(x) = (y = 2 .* x; push!(OGB_ANY_LOG, y); push!(OGB_TYPED_LOG, y); sum(y))
function ogb_read_both(x, i)
    push!(OGB_ANY_LOG, 2 .* x)
    push!(OGB_TYPED_LOG, 3 .* x)
    return sum(OGB_ANY_LOG[i]::Vector{Float64}) + sum(OGB_TYPED_LOG[i])
end
@testset "Append to two global lists ($mode)" for mode in (:reverse, :forward)
    for history in (OGB_ANY_LOG, OGB_TYPED_LOG)
        empty!(history)
        sizehint!(history, 0)
    end
    @test_throws OGBError ogb_log_derivative(mode, ogb_read_both, Const(1))
    @test isempty(OGB_ANY_LOG) && isempty(OGB_TYPED_LOG)
    # The second round finds entries in both.
    for _ in 1:2
        @test ogb_gradient(Val(mode), ogb_append_both, ogb_x()) ≈ fill(2.0, 3)
    end
    @test length(OGB_ANY_LOG) == length(OGB_TYPED_LOG) == (mode == :forward ? 6 : 2)
    @test_throws OGBError ogb_log_derivative(mode, ogb_read_both, Const(1))
end

# One vector in both lists, neither of which the function reads.
@testset "Append one vector to two global lists ($mode)" for mode in (:reverse, :forward)
    foreach(empty!, (OGB_ANY_LOG, OGB_TYPED_LOG))
    for _ in 1:2
        @test ogb_gradient(Val(mode), ogb_append_shared, ogb_x()) ≈ fill(2.0, 3)
    end
end

# Here the derivative is lost: the function writes through one list into the vector that it reads through the other.
ogb_write_grow_read(x) = (OGB_TYPED_LOG[1] .= 2 .* x; push!(OGB_ANY_LOG, copy(x)); sum(OGB_ANY_LOG[1]::Vector{Float64}))
ogb_grow_write_read(x) = (push!(OGB_ANY_LOG, copy(x)); OGB_TYPED_LOG[1] .= 2 .* x; sum(OGB_ANY_LOG[1]::Vector{Float64}))
@testset "Read one vector through the other of two global lists ($mode, $f)" for mode in (:reverse, :forward),
        f in (ogb_write_grow_read, ogb_grow_write_read)

    shared = ones(3)
    for history in (OGB_ANY_LOG, OGB_TYPED_LOG)
        push!(empty!(history), shared)
    end
    @test_throws OGBError ogb_log_derivative(mode, f)
end
