using Enzyme, LinearAlgebra, Test

# One array passed as `Duplicated` that a `Const` argument reaches through another object: an array in
# a vector of arrays, in a `Dict`, or in a `Ref` that a tuple holds.
#
# What the function stores in the array has a derivative, also where it reads it back through the `Const`
# argument, but there Enzyme finds none: the gradient lost that part without an error. The derivative
# now raises, as for an array that the `Const` argument holds itself (test/overwritten_container_reads.jl).
# It looks for the array when it runs. Containers without it never raise.

const OBRError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct OBRHeld{A}
    n::Int
    a::A
end
mutable struct OBRMutable
    a::Vector{Float64}
end
struct OBRAny
    a
end
struct OBRUnion
    a::Union{Nothing, Vector{Float64}}
end
mutable struct OBRUnset
    n::Int
    a::Vector{Float64}
    OBRUnset(n) = new(n)
end
mutable struct OBRNode
    a::Vector{Float64}
    next::Union{Nothing, OBRNode}
end

# Reads what it stored: the gradient is `8x` for one array and zero for two.
function obr_late(W, x)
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
function obr_first(W, x)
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
function obr_before(W, x)
    s = 0.0
    for i in eachindex(W)
        s += W[i] * x[i]
    end
    for i in eachindex(x)
        x[i] = s * x[i]
    end
    return x[1] + x[2]
end
obr_gradient(::typeof(obr_late), W, x, shared) = shared ? 8 .* x : zero(x)
obr_gradient(::typeof(obr_first), W, x, shared) = 2 .* W .^ 2 .* x
obr_gradient(::typeof(obr_before), W, x, shared) = W .* (x[1] + x[2]) .+ [dot(W, x), dot(W, x), 0.0]

@noinline obr_second_not_inlined(p) = p[2]
obr_last(p) = p.next === nothing ? p.a : obr_last(p.next)

# How the `Const` argument holds the array `x`, and how the function gets it out.
const OBR_CONTAINERS = [
    ("vector of vectors", x -> [[3.0], x], p -> p[2]),
    ("vector of vectors, not inlined", x -> [[3.0], x], obr_second_not_inlined),
    ("tuple of vectors of vectors", x -> (1, [x]), p -> p[2][1]),
    ("three vectors deep", x -> [[[3.0]], [[1.0], x]], p -> p[2][2]),
    ("tuple with a Ref", x -> (Ref(x), 1), p -> p[1][]),
    ("struct with a mutable struct", x -> OBRHeld(1, OBRMutable(x)), p -> p.a.a),
    ("Ref of a mutable struct", x -> Ref(OBRMutable(x)), p -> p[].a),
    ("vector of structs", x -> [OBRHeld(1, x)], p -> p[1].a),
    ("vector of views", x -> [view(x, 1:3)], p -> p[1]),
    ("field of type Any", OBRAny, p -> p.a::Vector{Float64}),
    ("field of a union", OBRUnion, p -> p.a::Vector{Float64}),
    ("vector of anything", x -> Any["name", x], p -> p[2]::Vector{Float64}),
    ("Dict", x -> Dict(:other => [3.0], :a => x), p -> p[:a]),
    ("linked list", x -> OBRNode([3.0], OBRNode(x, nothing)), obr_last),
]
# With these the object is the array itself, and the order of the reads and stores counts.
const OBR_KNOWN_ORDER = ("field of type Any", "field of a union")

obr_mode(::Val{:reverse}, f, p, q, dq) = autodiff(Reverse, f, Active, p, Duplicated(q, dq))
function obr_mode(::Val{:thunk}, f, p, q, dq)
    fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, typeof(f), Active, typeof(p), Duplicated{typeof(q)})
    tape, _, _ = fwd(f, p, Duplicated(q, dq))
    return rev(f, p, Duplicated(q, dq), 1.0, tape)
end

# The gradient for `x` of `f(p, x)`.
function obr_run(mode, f, p, x)
    dx = zero(x)
    obr_mode(mode, Const(f), Const(p), x, dx)
    return dx
end
function obr_run(::Val{:forward}, f, p, x)
    x0 = copy(x)
    grad = similar(x)
    for k in eachindex(x)
        copyto!(x, x0)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Const(p), Duplicated(x, dx)))
    end
    return grad
end

obr_x() = [1.0, 2.0, 1.5]
const OBR_MODES = (:reverse, :thunk, :forward)

# With `shared`, both arguments have the same array.
function obr_check(mode, body, hold, get; shared, raises)
    f = (p, x) -> body(get(p), x)
    x = obr_x()
    W = shared ? x : [0.5, 2.5, 3.0]
    expected = obr_gradient(body, copy(W), copy(x), shared)
    p = hold(W)
    if raises
        @test_throws OBRError obr_run(Val(mode), f, p, x)
    else
        @test obr_run(Val(mode), f, p, x) ≈ expected
    end
    return nothing
end

@testset "The array is in a Const $name ($mode)" for (name, hold, get) in OBR_CONTAINERS, mode in OBR_MODES
    obr_check(mode, obr_late, hold, get; shared = true, raises = true)
    obr_check(mode, obr_before, hold, get; shared = true, raises = false)
    # Behind an object the order of the elements is not compared.
    obr_check(mode, obr_first, hold, get; shared = true, raises = !(name in OBR_KNOWN_ORDER))
    for body in (obr_late, obr_first, obr_before)
        obr_check(mode, body, hold, get; shared = false, raises = false)
    end
end

@testset "Only what the function reads counts" begin
    # The function reads the first array only.
    x = obr_x()
    @test obr_run(Val(:reverse), (p, x) -> obr_late(p[1].a, x), (OBRMutable([3.0]), OBRMutable(x)), x) == zeros(3)
    x = obr_x()
    @test_throws OBRError obr_run(Val(:reverse), (p, x) -> obr_late(p[2].a, x), (OBRMutable([3.0]), OBRMutable(x)), x)
end

@testset "A place without an object, and a cycle" begin
    f(p, x) = (s = obr_late([1.0], x); isdefined(p[1], :a) ? s + obr_late(p[1].a, x) : s)
    x = obr_x()
    @test obr_run(Val(:reverse), f, (OBRUnset(1), 2), x) == zeros(3)
    node = OBRNode([3.0], nothing)
    node.next = node
    g(p, x) = obr_late(p.next.next.a, x)
    x = obr_x()
    @test obr_run(Val(:reverse), g, node, x) == zeros(3)
    node.a = x
    @test_throws OBRError obr_run(Val(:reverse), g, node, x)
end

@testset "The type of the argument does not tell" begin
    f(p, x) = obr_late(p[1]::Vector{Float64}, x)
    x = obr_x()
    dx = zero(x)
    @test_throws OBRError autodiff(Reverse, Const(f), Active, Const{Any}([x]), Duplicated(x, dx))
    autodiff(Reverse, Const(f), Active, Const{Any}([[3.0]]), Duplicated(x, dx))
    @test iszero(dx)
end

# Looking for the array takes time in every gradient, but no memory.
obr_vectors_late(p, x) = obr_late(p[1], x)
obr_any_late(p, x) = obr_late(p.a::Vector{Float64}, x)
obr_both_late(p, q) = obr_late(p[1], q[1])
function obr_bytes(f::F, p::P, x::X, dx::X) where {F, P, X}
    autodiff(Reverse, Const(f), Active, Const(p), Duplicated(x, dx))
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(autodiff(Reverse, Const(f), Active, Const(p), Duplicated(x, dx))))
    end
    return best
end
@testset "The search allocates nothing: $f" for (f, p, x) in (
        (obr_vectors_late, [ones(4), ones(4)], ones(4)),
        (obr_any_late, OBRAny(ones(4)), ones(4)),
        (obr_both_late, [ones(4)], [ones(4)]),
    )
    @test obr_bytes(f, p, x, make_zero(x)) == 0
end

# The derivative of a function without run-time dispatch has none either (repair `direct_object_search`): it calls
# the search, which is compiled once, by its name.
const OBR_LOOKUPS = (:dynamic_dispatch, :enzyme_runtime_fallback, :box)
const OBR_POOL = [ones(4), ones(4)]
obr_from_pool(x) = obr_late(OBR_POOL[1], x)
@testset "The search is called directly: $f ($mode)" for (f, args, x, entry) in (
            (obr_vectors_late, (Const([ones(4), ones(4)]),), ones(4), "enzyme_overwrites_behind"),
            (obr_any_late, (Const(OBRAny(ones(4))),), ones(4), "enzyme_overwrites_behind"),
            (obr_from_pool, (), ones(4), "enzyme_overwrites_behind"),
            (obr_both_late, (Const([ones(4)]),), [ones(4)], "enzyme_overwrites_between"),
        ), mode in (Reverse, Forward)
    dx = make_zero(x)
    returned = mode isa ForwardMode ? () : (Active,)
    report = Enzyme.derivative_report() do
        autodiff(mode, Const(f), returned..., args..., Duplicated(x, dx))
    end
    findings = [f for d in report.derivatives if d.findings !== nothing for f in d.findings if !f.throw_only]
    @test any(f -> f.callee == entry, findings)
    @test isempty(filter(f -> f.kind in OBR_LOOKUPS, findings))
    @test iszero(dx)
end
@testset "The search in a derivative that Julia compiles into its caller" begin
    inline = set_abi(Reverse, Enzyme.InlineABI)
    x = obr_x()
    dx = zero(x)
    @test autodiff(inline, Const(obr_vectors_late), Active, Const([[3.0]]), Duplicated(x, dx)) == ((nothing, nothing),)
    @test iszero(dx)
    @test_throws OBRError autodiff(inline, Const(obr_vectors_late), Active, Const([x]), Duplicated(x, dx))
end

# The derivative that looks for the array is differentiated itself. Its gradient is `8 .* W .^ 2 .* x`.
function obr_weighted(W, x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    s = 0.0
    for i in eachindex(W)
        s += W[i]^2 * x[i]^2
    end
    return s
end
obr_weighted_vectors(p, x) = obr_weighted(p[1], x)
function obr_gradient_sum(p, x)
    dx = zero(x)
    autodiff_deferred(Reverse, Const(obr_weighted_vectors), Active, Const(p), Duplicated(x, dx))
    return sum(abs2, dx)
end
@testset "A derivative of the derivative ($name)" for (name, mode) in (("plain", Forward), ("runtime activity", set_runtime_activity(Forward)))
    d = autodiff(mode, Const(obr_gradient_sum), Const([[1.0, 2.0], [0.5, 1.5]]), Duplicated([1.0, 3.0], [1.0, 0.0]))
    @test only(d) ≈ 128.0
end

@testset "Part of the array" begin
    buffer = collect(1.0:6.0)
    x = view(buffer, 1:3)
    dx = view(zeros(6), 1:3)
    f(p, x) = obr_late(p[1], x)
    # The second view has no element of the first, but the memory is the same array.
    @test_throws OBRError autodiff(Reverse, f, Active, Const([view(buffer, 2:4)]), Duplicated(x, dx))
    @test autodiff(Reverse, f, Active, Const([view(collect(1.0:6.0), 2:4)]), Duplicated(x, dx)) == ((nothing, nothing),)
    @test iszero(dx)
end

@testset "The error names the places" begin
    x = obr_x()
    f(p, x) = obr_late(p[1], x)
    err = try
        obr_run(Val(:reverse), f, [x], x)
    catch e
        e
    end
    @test err isa OBRError
    message = sprint(showerror, err)
    @test occursin("The derivative of values stored in an array would be lost.", message)
    @test occursin("The store:", message)
    @test occursin("The read:", message)
end
