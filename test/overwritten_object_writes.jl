using Enzyme, LinearAlgebra, Test

# The other way round than in test/overwritten_object_reads.jl: the `Duplicated` argument reaches the array
# through another object, such as a vector of arrays or a nested model, and the `Const` argument is that array
# or reaches it in the same way.
#
# The derivative compares what the function writes through the `Duplicated` argument. Arrays that it only
# reads there may also be in the `Const` argument.

const OBWError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct OBWHeld{A}
    n::Int
    a::A
end
mutable struct OBWMutable
    a::Vector{Float64}
end
struct OBWAny
    a
end
struct OBWUnion
    a::Union{Nothing, Vector{Float64}}
end
mutable struct OBWUnset
    n::Int
    a::Vector{Float64}
    OBWUnset(n) = new(n)
end
mutable struct OBWNode
    a::Vector{Float64}
    next::Union{Nothing, OBWNode}
end

# Reads what it stored: the gradient is `8x` for one array and zero for two.
function obw_late(W, x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    s = 0.0
    for i in eachindex(W)
        s += W[i]^2
    end
    return s
end
# Reads every element of `W` before it stores one there.
function obw_first(W, x)
    for i in eachindex(x)
        x[i] = W[i] * x[i]
    end
    s = 0.0
    for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
# Reads all of `W` before it stores anything.
function obw_before(W, x)
    s = 0.0
    for i in eachindex(W)
        s += W[i] * x[i]
    end
    for i in eachindex(x)
        x[i] = s * x[i]
    end
    return x[1] + x[2]
end
obw_gradient(::typeof(obw_late), W, x, shared) = shared ? 8 .* x : zero(x)
obw_gradient(::typeof(obw_first), W, x, shared) = 2 .* W .^ 2 .* x
obw_gradient(::typeof(obw_before), W, x, shared) = W .* (x[1] + x[2]) .+ [dot(W, x), dot(W, x), 0.0]

@noinline obw_second_not_inlined(p) = p[2]
obw_last(p) = p.next === nothing ? p.a : obw_last(p.next)

# How the `Const` argument holds the array `x`, and how the function gets it out.
const OBW_CONTAINERS = [
    ("vector of vectors", x -> [[3.0], x], p -> p[2]),
    ("vector of vectors, not inlined", x -> [[3.0], x], obw_second_not_inlined),
    ("tuple of vectors of vectors", x -> (1, [x]), p -> p[2][1]),
    ("three vectors deep", x -> [[[3.0]], [[1.0], x]], p -> p[2][2]),
    ("tuple with a Ref", x -> (Ref(x), 1), p -> p[1][]),
    ("struct with a mutable struct", x -> OBWHeld(1, OBWMutable(x)), p -> p.a.a),
    ("Ref of a mutable struct", x -> Ref(OBWMutable(x)), p -> p[].a),
    ("vector of structs", x -> [OBWHeld(1, x)], p -> p[1].a),
    ("vector of views", x -> [view(x, 1:3)], p -> p[1]),
    ("field of type Any", OBWAny, p -> p.a::Vector{Float64}),
    ("field of a union", OBWUnion, p -> p.a::Vector{Float64}),
    ("vector of anything", x -> Any["name", x], p -> p[2]::Vector{Float64}),
    ("Dict", x -> Dict(:other => [3.0], :a => x), p -> p[:a]),
    ("linked list", x -> OBWNode([3.0], OBWNode(x, nothing)), obw_last),
]
# With these the object is the array itself, and the order of the reads and stores counts.
const OBW_KNOWN_ORDER = ("field of type Any", "field of a union")

obw_mode(::Val{:reverse}, f, p, q, dq) = autodiff(Reverse, f, Active, p, Duplicated(q, dq))
function obw_mode(::Val{:thunk}, f, p, q, dq)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, typeof(f), Active, typeof(p), Duplicated{typeof(q)})
    tape, _, _ = fwd(f, p, Duplicated(q, dq))
    return rev(f, p, Duplicated(q, dq), 1.0, tape)
end


# The gradient for `x` of `f(p, q)`, where `hold(x)` is `q`.
function obw_run(mode, f, p, x, hold)
    dx = zero(x)
    obw_mode(mode, Const(f), Const(p), hold(x), hold(dx))
    return dx
end
function obw_run(::Val{:forward}, f, p, x, hold)
    x0 = copy(x)
    grad = similar(x)
    for k in eachindex(x)
        copyto!(x, x0)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Const(p), Duplicated(hold(x), hold(dx))))
    end
    return grad
end

obw_x() = [1.0, 2.0, 1.5]
const OBW_MODES = (:reverse, :thunk, :forward)

# With `shared`, both arguments have the same array. With `both`, the `Const` one also has it behind an object.
function obw_check(mode, body, hold, get; both, shared, raises)
    f = both ? (p, q) -> body(get(p), get(q)) : (p, q) -> body(p, get(q))
    x = obw_x()
    W = shared ? x : [0.5, 2.5, 3.0]
    expected = obw_gradient(body, copy(W), copy(x), shared)
    p = both ? hold(W) : W
    if raises
        @test_throws OBWError obw_run(Val(mode), f, p, x, hold)
    else
        @test obw_run(Val(mode), f, p, x, hold) ≈ expected
    end
    return nothing
end

@testset "The array is in a Duplicated $name ($mode)" for (name, hold, get) in OBW_CONTAINERS, mode in OBW_MODES
    for both in (false, true)
        obw_check(mode, obw_late, hold, get; both, shared = true, raises = true)
        obw_check(mode, obw_before, hold, get; both, shared = true, raises = false)
        # Behind an object the order of the elements is not compared.
        obw_check(mode, obw_first, hold, get; both, shared = true, raises = both || !(name in OBW_KNOWN_ORDER))
        for body in (obw_late, obw_first, obw_before)
            obw_check(mode, body, hold, get; both, shared = false, raises = false)
        end
    end
end

struct OBWModel
    layers::Vector{Vector{Float64}}
    work::OBWMutable
    places::Vector{Int}
end
# Fills the work array of the model and then reads the data.
function obw_model(data, model)
    x, y = model.layers[1], model.work.a
    for i in eachindex(y)
        y[i] = 3 * x[model.places[i]]
    end
    s = 0.0
    for i in eachindex(y)
        s += data[i] * y[i]
    end
    return s
end

@testset "Only what the function writes counts ($mode)" for mode in OBW_MODES
    # The data is also in the model, where the function only reads it.
    data = [2.0, 0.5, 4.0]
    places = [1, 2, 3]
    hold(x) = OBWModel([x, data], OBWMutable(zeros(3)), places)
    @test obw_run(Val(mode), obw_model, data, obw_x(), hold) ≈ 3 .* data
    @test obw_run(Val(mode), (p, q) -> obw_model(p[1], q), [data, data], obw_x(), hold) ≈ 3 .* data
    # The data is what the function reads and writes.
    work = zeros(3)
    @test_throws OBWError obw_run(Val(mode), obw_model, work, obw_x(), x -> OBWModel([x], OBWMutable(work), places))
    @test_throws OBWError obw_run(
        Val(mode), (p, q) -> obw_model(p[1], q), [work], obw_x(), x -> OBWModel([x], OBWMutable(work), places),
    )
end

mutable struct OBWPair
    a::Vector{Float64}
    b::Vector{Float64}
end
struct OBWPairHeld
    m::OBWPair
end
# Stores numbers in `q.m.b`, and the bits of numbers in `q.m.a`.
function obw_bits(p, q)
    x, y = q.m.a, q.m.b
    for i in eachindex(x)
        y[i] = 3 * x[i]
    end
    for i in eachindex(x)
        GC.@preserve x begin
            at = Ptr{UInt64}(pointer(x, i))
            unsafe_store!(at, unsafe_load(at) & 0x7fffffffffffffff)
        end
    end
    return p[1]^2 + p[2]^2
end

@testset "The function stores the bits of a number ($mode)" for mode in OBW_MODES
    hold(x) = OBWPairHeld(OBWPair(x, zeros(3)))
    x = obw_x()
    @test_throws OBWError obw_run(Val(mode), obw_bits, x, x, hold)
    @test obw_run(Val(mode), obw_bits, [1.0, 2.0], obw_x(), hold) == zeros(3)
end

@testset "Integers have no derivative" begin
    places = [1, 2, 3]
    f(p, q) = (q.places[1] = 2; q.work.a[1] = q.layers[1][1]; q.places[1] = 1; q.work.a[1] * p[1])
    @test obw_run(Val(:reverse), f, places, obw_x(), x -> OBWModel([x], OBWMutable(zeros(3)), places)) == [1.0, 0.0, 0.0]
end

# Two functions that call each other: the inner one stores something in the array.
obw_even!(q, n) = n == 0 ? nothing : obw_odd!(q.next, n - 1)
obw_odd!(q, n) = (q.a[1] *= 2; n == 0 ? nothing : obw_even!(q.next, n - 1))

@testset "Functions that call each other" begin
    f(p, q) = (obw_even!(q, 2); p[1] * p[2])
    hold(x) = OBWNode([3.0], OBWNode(x, OBWNode([1.0], nothing)))
    x = obw_x()
    @test_throws OBWError obw_run(Val(:reverse), f, x, x, hold)
    @test obw_run(Val(:reverse), f, [1.0, 2.0], obw_x(), hold) == zeros(3)
end

@testset "A long list" begin
    function list(x, n)
        node = OBWNode(x, nothing)
        for _ in 1:n
            node = OBWNode([1.0], node)
        end
        return node
    end
    f(p, q) = obw_late(p, obw_last(q))
    @test obw_run(Val(:reverse), f, [1.0], obw_x(), x -> list(x, 100)) == zeros(3)
    # The derivative does not follow a list to any length, so it cannot tell whether the array is in there.
    @test_throws OBWError obw_run(Val(:reverse), f, [1.0], obw_x(), x -> list(x, 2000))
end
