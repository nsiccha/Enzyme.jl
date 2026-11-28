using Enzyme, Test
using Enzyme: EnzymeRules

# A custom rule whose `Active` result does not fit in registers, here five numbers, gets
# it back in a return buffer. The reverse pass reads the derivative of the result from
# the shadow of that buffer, clears it there, and hands it to the rule's `reverse` method
# as `dret`. The rule handler looked for the buffer one operand late whenever the callee
# was a callable that holds data, and so took the callable itself for the buffer:
#
# - a constant callable failed an assertion while the derivative was being compiled
#   ("Handle constant RT, but active roots");
# - a mutable callable with a shadow raised a `MethodError` from `addrspacecast!`;
# - an immutable callable with a shadow, such as one that holds an array, handed
#   `reverse` a `dret` read from the callable's shadow and the memory behind it, and
#   had a zero result stored over that shadow: a wrong gradient without an error,
#   or a crash once the rule used the callable's shadow.

@noinline plain(x::Float64) = (2.0 * x, x, x * x, 2 * x, 3 * x)

struct WithNumber
    a::Float64
end
@noinline (f::WithNumber)(x::Float64) = (f.a * x, x, x * x, 2 * x, 3 * x)

mutable struct Mutable
    a::Float64
end
@noinline (f::Mutable)(x::Float64) = (f.a * x, x, x * x, 2 * x, 3 * x)

struct WithArray
    a::Vector{Float64}
end
@noinline (f::WithArray)(x::Float64) = (f.a[1] * x, x, x * x, 2 * x, 3 * x)

# A closure that captures an array is a callable that holds it.
capture(a) = @noinline (x::Float64) -> (a[1] * x, x, x * x, 2 * x, 3 * x)
const Capturing = typeof(capture([2.0]))

const Callee = Union{typeof(plain), WithNumber, Mutable, WithArray, Capturing}
const WithShadow = Union{Mutable, WithArray, Capturing}

scale(::typeof(plain)) = 2.0
scale(f::Union{WithNumber, Mutable}) = f.a
scale(f::Union{WithArray, Capturing}) = f.a[1]

# The derivative in the callee's own number goes to the callee's shadow.
add_scale!(df::Mutable, d) = (df.a += d; nothing)
add_scale!(df::Union{WithArray, Capturing}, d) = (df.a[1] += d; nothing)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, f::Annotation{<:Callee}, ::Type{<:Active}, x::Active,
    )
    primal = EnzymeRules.needs_primal(config) ? f.val(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, f::Annotation{<:Callee}, dret::Active, tape, x::Active,
    )
    d = dret.val
    f isa Duplicated && add_scale!(f.dval, x.val * d[1])
    return (scale(f.val) * d[1] + d[2] + 2 * x.val * d[3] + 2 * d[4] + 3 * d[5],)
end

# Every element of the result has its own weight, so a derivative read from the wrong
# place cannot give the right sum.
weigh(t) = t[1] + 10 * t[2] + 100 * t[3] + 1000 * t[4] + 10000 * t[5]

once(f::F, x) where {F} = weigh(f(x))
function looped(f::F, x) where {F}
    total = 0.0
    for i in 1:3
        total += weigh(f(i * x))
    end
    return total
end

# With the callee's number `a`: the derivatives in `x` and in `a`.
dx_once(a, x) = a + 10 + 200 * x + 2000 + 30000
da_once(x) = x
dx_looped(a, x) = sum(i * dx_once(a, i * x) for i in 1:3)
da_looped(x) = sum(i * x for i in 1:3)

const X = 1.5
const A = 2.0

make_plain() = plain
make_with_number() = WithNumber(A)
make_mutable() = Mutable(A)
make_with_array() = WithArray([A])
make_capturing() = capture([A])

const CALLEES = (
    ("a function", make_plain),
    ("a callable that holds a number", make_with_number),
    ("a mutable callable", make_mutable),
    ("a callable that holds an array", make_with_array),
    ("a closure that captures an array", make_capturing),
)
const ENTRIES = (("one call", once, dx_once, da_once), ("a loop of calls", looped, dx_looped, da_looped))

@testset "repair" begin
    @test Enzyme.has_dogfood_repair(:callable_rule_return_buffer)
end

@testset "$cname, $ename" for (cname, make) in CALLEES, (ename, entry, dx, da) in ENTRIES
    f = make()
    @test autodiff(Reverse, entry, Active, Const(f), Active(X))[1][2] ≈ dx(A, X)
    grads, primal = autodiff(ReverseWithPrimal, entry, Active, Const(f), Active(X))
    @test grads[2] ≈ dx(A, X)
    @test primal ≈ entry(f, X)
    if f isa WithShadow
        df = Enzyme.make_zero(f)
        @test autodiff(Reverse, entry, Active, Duplicated(f, df), Active(X))[1][2] ≈ dx(A, X)
        @test scale(df) ≈ da(X)
        # The value itself is only read.
        @test scale(f) == A
    end
end

@testset "split mode, $cname" for (cname, make) in CALLEES
    f = make()
    callee = f isa WithShadow ? Duplicated(f, Enzyme.make_zero(f)) : Const(f)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(looped)}, Active, typeof(callee), Active{Float64},
    )
    args = (Const(looped), callee, Active(X))
    tape, primal, _ = fwd(args...)
    @test primal ≈ looped(f, X)
    @test rev(args..., 1.0, tape)[1][2] ≈ dx_looped(A, X)
    callee isa Duplicated && @test scale(callee.dval) ≈ da_looped(X)
end
