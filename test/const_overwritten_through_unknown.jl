using Enzyme, Libdl, Test
using Enzyme: EnzymeRules

# A function reads a `Const` array and then overwrites it with differentiated numbers, which nothing
# reads. The reverse pass needs what the array held before, so the forward pass keeps a copy. Here the
# function writes through an array of which Enzyme cannot tell at compile time that it is the `Const` one,
# or takes it for one of its own. `autodiff` kept no copy then, and the gradient was wrong without an error
# (repair `const_overwritten_through_unknown`).

@noinline function otu_total(a, x)
    s = 0.0
    for i in eachindex(x)
        s += a[i] * x[i]^2
    end
    return s
end
@noinline function otu_fill!(v, x)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return nothing
end

struct OTUCalls
    a::Matrix{Float64}
    f::Any
end
struct OTULoose
    a::Matrix{Float64}
    b::Any
end
mutable struct OTUNamed
    a::Matrix{Float64}
    n::Int
end

# A function that is only known at run time returns the array, or one that shares its memory.
otu_call(h, x) = (v = h.f(h.a)::Vector{Float64}; s = otu_total(h.a, x); otu_fill!(v, x); s)
otu_call_same(h, x) = (v = h.f(h.a)::Matrix{Float64}; s = otu_total(h.a, x); otu_fill!(v, x); s)
otu_latest(h, x) = (v = Base.invokelatest(h.f, h.a)::Vector{Float64}; s = otu_total(h.a, x); otu_fill!(v, x); s)
otu_splatted(h, x) = (v = h.f((h.a,)...)::Vector{Float64}; s = otu_total(h.a, x); otu_fill!(v, x); s)
@noinline otu_ask(h) = h.f(h.a)::Vector{Float64}
otu_call_in_helper(h, x) = (v = otu_ask(h); s = otu_total(h.a, x); otu_fill!(v, x); s)
# The array is also an element of a list of any objects.
otu_element(h, x) = (v = h[2][1]::Matrix{Float64}; s = otu_total(h[1], x); otu_fill!(v, x); s)
otu_field(h, x) = (v = h.b::Matrix{Float64}; s = otu_total(h.a, x); otu_fill!(v, x); s)
otu_by_name(h, x) = (v = getfield(h[1], h[2])::Matrix{Float64}; s = otu_total(h[1].a, x); otu_fill!(v, x); s)
# `unsafe_wrap` puts an array around the memory of the `Const` one.
function otu_wrapped(a, x)
    return GC.@preserve a begin
        v = unsafe_wrap(Array, pointer(a), 4)
        s = otu_total(a, x)
        otu_fill!(v, x)
        s
    end
end
@noinline otu_wrap(a) = unsafe_wrap(Array, pointer(a), 4)
function otu_wrapped_in_helper(a, x)
    return GC.@preserve a begin
        v = otu_wrap(a)
        s = otu_total(a, x)
        otu_fill!(v, x)
        s
    end
end

otu_matrix() = [1.0 3.0; 2.0 4.0]
const OTU_X = [0.3, 0.7, 1.1, 1.3]
const OTU_GRADIENT = [2 * a * x for (a, x) in zip(otu_matrix(), OTU_X)]
otu_self(a) = a

const OTU_CASES = (
    (otu_call, () -> OTUCalls(otu_matrix(), vec)),
    (otu_call_same, () -> OTUCalls(otu_matrix(), otu_self)),
    (otu_latest, () -> OTUCalls(otu_matrix(), vec)),
    (otu_splatted, () -> OTUCalls(otu_matrix(), vec)),
    (otu_call_in_helper, () -> OTUCalls(otu_matrix(), vec)),
    (otu_element, () -> (a = otu_matrix(); (a, Any[a]))),
    (otu_field, () -> (a = otu_matrix(); OTULoose(a, a))),
    (otu_by_name, () -> (OTUNamed(otu_matrix(), 1), :a)),
    (otu_wrapped, otu_matrix),
    (otu_wrapped_in_helper, otu_matrix),
)

function otu_reverse(f, h, x = OTU_X)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(h), Duplicated(copy(x), dx))
    return dx
end
function otu_batched(f, h)
    dxs = (zero(OTU_X), zero(OTU_X))
    autodiff(Reverse, f, Active, Const(h), BatchDuplicated(copy(OTU_X), dxs))
    return dxs
end
function otu_split(f, h)
    dx = zero(OTU_X)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Const{typeof(h)}, Duplicated{Vector{Float64}},
    )
    x = Duplicated(copy(OTU_X), dx)
    tape, _, _ = forward(Const(f), Const(h), x)
    reverse(Const(f), Const(h), x, 1.0, tape)
    return dx
end

@testset "A Const array overwritten through an array Enzyme cannot recognize: $f" for (f, make) in OTU_CASES
    @test otu_reverse(f, make()) ≈ OTU_GRADIENT rtol = 1.0e-12
    @test all(≈(OTU_GRADIENT; rtol = 1.0e-12), otu_batched(f, make()))
    @test otu_split(f, make()) ≈ OTU_GRADIENT rtol = 1.0e-12
end

# Where nothing is written through such an array, no copy is kept. A copy lies in native memory, which
# Julia's allocation counter does not see; glibc's mallinfo2 does. A rule at the end of the function reads
# it as the reverse pass begins, while every copy is still there (see test/const_origin_writes.jl). The
# array of zeros that such an array has for its derivative is there as well.
struct OTUMallInfo
    fields::NTuple{10, Csize_t}
end
const OTU_MALLINFO2 = Ref{Ptr{Cvoid}}(C_NULL)
const OTU_LIVE = Ref(0)
function otu_live_bytes()
    info = ccall(OTU_MALLINFO2[], OTUMallInfo, ()).fields
    return Int(info[8] + info[5])
end
@noinline otu_probe(s::Float64) = s + 0.0
EnzymeRules.augmented_primal(config, ::Const{typeof(otu_probe)}, ::Type, s::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? s.val : nothing, nothing, nothing)
function EnzymeRules.reverse(config, ::Const{typeof(otu_probe)}, dret::Active, tape, s::Active)
    OTU_LIVE[] = otu_live_bytes()
    return (dret.val,)
end

otu_vector(h) = h.f(h.a)::Vector{Float64}
otu_listed(h) = h[2][1]::Matrix{Float64}
otu_around(a) = unsafe_wrap(Array, pointer(a), length(a))
otu_const(h) = h.a
otu_const(h::Tuple) = h[1]
otu_const(a::Matrix) = a
otu_only_read(h, x, get) = GC.@preserve h (v = get(h); otu_probe(otu_total(otu_const(h), x) + otu_total(v, x)))
otu_written(h, x, get) = GC.@preserve h (v = get(h); s = otu_total(otu_const(h), x); otu_fill!(v, x); otu_probe(s))
# The gradient, and the arrays of the size of `x` that are live in native memory.
function otu_measured(f, wrap, x, get)
    dx = zero(x)
    pool = Enzyme.Compiler.tape_pool_limit!(0)
    try
        for _ in 1:2
            dx .= 0
            h = wrap(ones(isqrt(length(x)), isqrt(length(x))))
            GC.gc()
            before = otu_live_bytes()
            autodiff(Reverse, f, Active, Const(h), Duplicated(x, dx), Const(get))
            OTU_LIVE[] -= before
        end
    finally
        Enzyme.Compiler.tape_pool_limit!(pool)
    end
    return dx, OTU_LIVE[] / sizeof(x)
end
@testset "Copies of a Const array: $get" for (get, wrap) in (
        (otu_vector, a -> OTUCalls(a, vec)), (otu_listed, a -> (a, Any[a])), (otu_around, identity),
    )
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    OTU_MALLINFO2[] = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    if OTU_MALLINFO2[] != C_NULL
        x = ones(400 * 400)
        dx, arrays = otu_measured(otu_only_read, wrap, x, get)
        @test dx ≈ fill(4.0, length(x))
        @test arrays < 1.5
        dx, arrays = otu_measured(otu_written, wrap, x, get)
        @test dx ≈ fill(2.0, length(x))
        @test arrays > 1.5
    end
end
