using Enzyme, Test
using Enzyme: EnzymeRules

# The program gets an array in a `Const` tuple or object. The function of a custom rule puts that array into a new tuple
# or object together with a number, and a helper writes the number into the array through that. The derivative of what was
# written was lost without an error.

const RHWStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct RHWPair
    x::Vector{Float64}
    a::Float64
end
@noinline rhw_fill_tuple!(t) = (fill!(t[1], t[2]); nothing)
@noinline rhw_fill_ref!(r) = (fill!(r[][1], r[][2]); nothing)
@noinline rhw_fill_pair!(p) = (fill!(p.x, p.a); nothing)
# These leave `a` in each element of `x`.
@noinline rhw_plain(x, a) = (fill!(x, a); a)
@noinline rhw_tuple(x, a) = (rhw_fill_tuple!((x, a)); a)
@noinline rhw_ref(x, a) = (rhw_fill_ref!(Ref((x, a))); a)
@noinline rhw_pair(x, a) = (rhw_fill_pair!(RHWPair(x, a)); a)
@noinline rhw_pass_on!(t) = (rhw_fill_tuple!((t[2], t[1])); nothing)
@noinline rhw_twice(x, a) = (rhw_pass_on!((a, x)); a)
# The helper is only known when the function runs.
@noinline rhw_untyped(x, a) = (rhw_fill_tuple!(Base.inferencebarrier((x, a))); a)
const RHWWrites = Union{typeof(rhw_plain), typeof(rhw_tuple), typeof(rhw_ref), typeof(rhw_pair), typeof(rhw_twice), typeof(rhw_untyped)}

# These write nothing into `x`, so the program keeps working.
@noinline rhw_larger(t) = sum(t[1]) > 1.0e9 ? 2 * t[2] : t[2]
@noinline rhw_reads(x, a) = rhw_larger((x, a))
@noinline rhw_reads_ref(x, a) = (r = Ref((x, a)); rhw_larger(r[]))
@noinline rhw_copies(x, a) = (rhw_fill_tuple!((copy(x), a)); a)
@noinline rhw_fill_second!(t) = (fill!(t[2], t[3] + t[1][1]); nothing)
@noinline rhw_own(x, a) = (rhw_fill_second!((x, zeros(3), a)); a)
const RHWReads = Union{typeof(rhw_reads), typeof(rhw_reads_ref), typeof(rhw_copies), typeof(rhw_own)}

function EnzymeRules.augmented_primal(
        config, f::Const{<:Union{RHWWrites, RHWReads}}, ::Type{<:Active}, x::Annotation, a::Active,
    )
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
function EnzymeRules.reverse(config, ::Const{<:RHWWrites}, dret::Active, tape, x::Annotation, a::Active)
    da = dret.val
    if x isa Duplicated
        da += sum(x.dval)
        fill!(x.dval, 0.0)
    end
    return (nothing, da)
end
EnzymeRules.reverse(config, ::Const{<:RHWReads}, dret::Active, tape, x::Annotation, a::Active) = (nothing, dret.val)

struct RHWFixed
    x::Vector{Float64}
    n::Int
end
mutable struct RHWChanging
    x::Vector{Float64}
    n::Int
end
struct RHWNested
    inner::Tuple{RHWFixed, Int}
end
rhw_array(c::Vector{Float64}) = c
rhw_array(c::Tuple) = c[1]
rhw_array(c::Union{RHWFixed, RHWChanging}) = c.x
rhw_array(c::RHWNested) = c.inner[1].x
# `a + q[1] * sum(x)` with `a = q[2]`.
rhw_program(f, q, c) = (r = f(rhw_array(c), q[2]); r + q[1] * sum(rhw_array(c)))

function rhw_gradient(f, c)
    dq = zeros(3)
    autodiff(Reverse, Const(rhw_program), Active, Const(f), Duplicated([1.5, 0.5, -1.0], dq), Const(c))
    return dq
end

@testset "The array comes in a constant $(nameof(typeof(make([0.0]))))" for make in (
        identity, d -> (d, 1), d -> RHWFixed(d, 1), d -> RHWChanging(d, 1), d -> RHWNested((RHWFixed(d, 1), 2)),
    )
    @testset "$f writes" for f in (rhw_plain, rhw_tuple, rhw_ref, rhw_pair, rhw_twice, rhw_untyped)
        @test_throws RHWStorageError rhw_gradient(f, make([10.0, 20.0, 30.0]))
    end
    @testset "$f only reads" for f in (rhw_reads, rhw_reads_ref, rhw_copies, rhw_own)
        @test rhw_gradient(f, make([10.0, 20.0, 30.0])) == [60.0, 1.0, 0.0]
    end
end
