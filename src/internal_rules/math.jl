_expnegexp(x::Float64) = exp(-exp(x))

# With a = exp(x), the nth derivative is exp(-a) P_n(a), where
# P_1 = -a and P_{n+1} = a (P_n' - P_n). The differentiation order is
# known at compilation. Omit the constant coefficient, which is always zero.
function _expnegexp_next(::Val{C}) where {C}
    degrees = ntuple(identity, Val(length(C)))
    differentiated = map(*, degrees, C)
    return Val(map(-, (differentiated..., 0.0), (0.0, C...)))
end

function _expnegexp_polynomial(x, a, ::Val{C}) where {C}
    # For the second derivative, preserve the zero at x = 0 and its slope
    # even when exp(x) rounds to one.
    if length(C) == 2
        return x > 0 ? -expm1(-x) : expm1(x)
    end
    return x > 0 ? evalpoly(inv(a), reverse(C)) : evalpoly(a, C)
end

function _expnegexp_seeded(x, polynomial::Val{C}, seeds::Tuple) where {C}
    a = exp(x)
    # Factor out the highest power of a on the right and a on the left. Both Horner
    # evaluations then have an argument in [0, 1].
    z = isinf(a) ? -Inf : (x > 0 ? length(C) * x : x) - a
    m, e = frexp(_expnegexp_polynomial(x, a, polynomial))
    for seed in seeds
        s, k = frexp(seed)
        m, carry = frexp(m * s)
        e += k + carry
    end
    isnan(z) && return z
    # Even after applying all the seeds, this is below half a subnormal.
    # The loose bound also keeps the integer range reduction below in range.
    z < -2.0 * (abs(e) + 1075) && return 0.0 * m
    # In this interval, multiplying exp(z) by a normalized significand
    # stays in the normal range. The final ldexp applies the seeds' scale.
    if abs(z) < 500
        return ldexp(m * exp(z), e)
    end
    k = round(Int, z * log2(MathConstants.e))
    # Split log(2) to retain the residual after removing k powers of two.
    r = fma(-Float64(k), 0.6931471803691238, z)
    r = fma(-Float64(k), 1.9082149292705877e-10, r)
    return ldexp(m * exp(r), k + e)
end

# A further derivative in x appends its seed. A derivative in an earlier
# seed replaces just that factor, including when the earlier seed is zero.
struct ExpNegExpPartial{C, S}
    x::Float64
    polynomial::Val{C}
    seeds::S
end
_expnegexp_add(::Type, v) = v
_expnegexp_add(prev, v) = prev + v

function EnzymeRules.multiply_fwd_into(prev, p::ExpNegExpPartial, d::Float64)
    return _expnegexp_add(prev, _expnegexp_seeded(p.x, p.polynomial, (p.seeds..., d)))
end
function EnzymeRules.multiply_rev_into(prev, p::ExpNegExpPartial, d::Float64)
    return EnzymeRules.multiply_fwd_into(prev, p, d)
end

struct ExpNegExpSeeds{P}
    partial::P
end
function EnzymeRules.multiply_fwd_into(prev, ds::ExpNegExpSeeds, d::Tuple)
    p = ds.partial
    for i in eachindex(d)
        prev = _expnegexp_add(prev, _expnegexp_seeded(p.x, p.polynomial, Base.setindex(p.seeds, d[i], i)))
    end
    return prev
end
struct ExpNegExpSeedPullback{P}
    partial::P
    seed::Float64
end
function (pb::ExpNegExpSeedPullback)(i)
    p = pb.partial
    return _expnegexp_seeded(p.x, p.polynomial, Base.setindex(p.seeds, pb.seed, i))
end
function EnzymeRules.multiply_rev_into(prev, ds::ExpNegExpSeeds, d::Float64)
    p = ds.partial
    v = ntuple(ExpNegExpSeedPullback(p, d), Val(length(p.seeds)))
    return prev isa Type ? v : map(+, prev, v)
end

EnzymeRules.@easy_rule(_expnegexp(x::Float64), (ExpNegExpPartial(x, Val((-1.0,)), ()),))
EnzymeRules.@easy_rule(
    _expnegexp_seeded(x::Float64, polynomial::Val, seeds::Tuple),
    (
        ExpNegExpPartial(x, _expnegexp_next(polynomial), seeds),
        @Constant,
        ExpNegExpSeeds(ExpNegExpPartial(x, polynomial, seeds)),
    ),
)

_hypotvalue(x) = x.val

# Change the evaluation order when x * dx leaves the normal range. Always
# normalizing first can instead lose a tiny x / h that a large seed rescales.
function _hypotmul(x, dx, h)
    product = x * dx
    if isfinite(product) && abs(product) >= floatmin(real(product))
        return product / h
    else
        return (x / h) * dx
    end
end

_hypotforward(x::Const, h, i) = zero(real(x.val))
function _hypotforward(x, h, i)
    dx = i === nothing ? x.dval : x.dval[i]
    return real(_hypotmul(conj(x.val), dx, h))
end

struct HypotForward{A, H}
    args::A
    h::H
end
# Convert to the primal's type, as upstream #3981 does: mixed-precision arguments
# give a tangent of another type than `hypot`'s result.
(f::HypotForward)(i) = convert(typeof(f.h), sum(_hypotforward.(f.args, f.h, i)))

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.hypot)},
        RT,
        x::Annotation,
        y::Annotation,
        xs::Vararg{Annotation, N}
    ) where {N}
    args = (x, y, xs...)
    if EnzymeRules.needs_shadow(config)
        h = func.val(map(_hypotvalue, args)...)
        n = iszero(h) ? one(h) : h
        tangent = HypotForward(args, n)
        if EnzymeRules.width(config) == 1
            dh = tangent(nothing)
            if EnzymeRules.needs_primal(config)
                return Duplicated(h, dh)
            else
                return dh
            end
        else
            dh = ntuple(tangent, Val(EnzymeRules.width(config)))
            if EnzymeRules.needs_primal(config)
                return BatchDuplicated(h, dh)
            else
                return dh
            end
        end
    elseif EnzymeRules.needs_primal(config)
        return func.val(map(_hypotvalue, args)...)
    else
        return nothing
    end
end

_hypotreverse(x::Const, ::Val{W}, ::Type{<:Const}, h) where {W} = nothing
_hypotreverse(x::Const, ::Val{W}, dret, h) where {W} = nothing
function _hypotreverse(x, w::Val{W}, ::Type{<:Const}, h) where {W}
    if W == 1
        return zero(x.val)
    else
        return ntuple(Returns(zero(x.val)), w)
    end
end
function _hypotreverse(x, w::Val{W}, dret, h) where {W}
    if W == 1
        return _hypotreverse_seed((x.val, h), dret)
    else
        return map(Base.Fix1(_hypotreverse_seed, (x.val, h)), dret)
    end
end

function _hypotreverse_seed(x_h, dret)
    x, h = x_h
    return oftype(x, _hypotmul(x, dret.val, h))
end

struct HypotReverse{W, D, H}
    width::Val{W}
    dret::D
    h::H
end
(r::HypotReverse)(x) = _hypotreverse(x, r.width, r.dret, r.h)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.hypot)},
        ::Type,
        x::Annotation,
        y::Annotation,
        xs::Vararg{Annotation, N}
    ) where {N}
    h = hypot(map(_hypotvalue, (x, y, xs...))...)
    primal = needs_primal(config) ? h : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.hypot)},
        dret,
        tape,
        x::Annotation,
        y::Annotation,
        xs::Vararg{Annotation, N}
    ) where {N}
    args = (x, y, xs...)
    h = hypot(map(_hypotvalue, args)...)
    n = iszero(h) ? one(h) : h
    w = Val(EnzymeRules.width(config))
    return map(HypotReverse(w, dret, n), args)
end

# x^y with a floating-point base and exponent of one type. The native rule
# evaluates the power again for each partial, x^(y - 1) for the base and x^y for
# the exponent, and the reverse pass recomputes x^y where it needs the value. Each
# is a full power, so a derivative of x^y cost about three times its value. These
# rules evaluate the power once and take both partials from it.
const PowFloat = Union{Float32, Float64}

_pow_normal(v) = floatmin(v) <= abs(v) <= floatmax(v)

# x^(y - 1) is x^y / x to within a rounding while the power and the quotient are
# normal numbers, so one division replaces the second power. Elsewhere (a zero,
# subnormal, infinite or NaN power or quotient) evaluate x^(y - 1), as the native
# rule does.
#
# A zero exponent is the exception: x^0 is one for every x, NaN and the infinities
# included, so its partial in the base is zero. The native formula gives
# 0 * 0^(-1) = 0 * Inf = NaN at a zero base and 0 * NaN at a NaN base, as the
# native powi rule avoids with the same test.
function _pow_dbase(x::T, y::T, z::T) where {T <: PowFloat}
    iszero(y) && return zero(T)
    q = z / x
    if _pow_normal(z) && _pow_normal(q)
        return y * q
    end
    return y * x^(y - one(T))
end

# The native rule's partial in the exponent: zero at x == 0 and z * log(x)
# elsewhere, NaN for a negative x (whose power has an integer exponent).
function _pow_dexp(x::T, z::T) where {T <: PowFloat}
    iszero(x) && return zero(T)
    x < zero(T) && return T(NaN)
    return z * log(x)
end

# The native rules multiply a seed into a partial with checkedMul: with strong
# zero, a zero seed gives zero even where the partial is infinite or NaN.
_pow_scale(::Val{SZ}, d::T, p::T) where {SZ, T} = (SZ && iszero(d)) ? zero(T) : d * p

_pow_dval(x, ::Nothing) = x.dval
_pow_dval(x, i::Int) = x.dval[i]

_pow_tangent(x::Const, i, p, sz) = nothing
_pow_tangent(x::Annotation, i, p, sz) = _pow_scale(sz, _pow_dval(x, i), p)

_pow_sum(::Type{T}, ::Nothing, ::Nothing) where {T} = zero(T)
_pow_sum(::Type, a, ::Nothing) = a
_pow_sum(::Type, ::Nothing, b) = b
_pow_sum(::Type, a, b) = a + b

struct PowForward{X, Y, T, SZ}
    x::X
    y::Y
    px::T
    py::T
end
(f::PowForward{X, Y, T, SZ})(i) where {X, Y, T, SZ} = _pow_sum(
    T, _pow_tangent(f.x, i, f.px, Val(SZ)), _pow_tangent(f.y, i, f.py, Val(SZ)),
)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.:^)},
        ::Type{RT},
        x::Annotation{T},
        y::Annotation{T},
    ) where {RT, T <: PowFloat}
    # Evaluated whether or not the value is needed: it throws for a negative base
    # with a non-integer exponent, as the primal does.
    z = func.val(x.val, y.val)
    if EnzymeRules.needs_shadow(config)
        px = x isa Const ? zero(T) : _pow_dbase(x.val, y.val, z)
        py = y isa Const ? zero(T) : _pow_dexp(x.val, z)
        tangent = PowForward{typeof(x), typeof(y), T, EnzymeRules.strong_zero(config)}(x, y, px, py)
        if EnzymeRules.width(config) == 1
            dz = tangent(nothing)
            return EnzymeRules.needs_primal(config) ? Duplicated(z, dz) : dz
        else
            dz = ntuple(tangent, Val(EnzymeRules.width(config)))
            return EnzymeRules.needs_primal(config) ? BatchDuplicated(z, dz) : dz
        end
    elseif EnzymeRules.needs_primal(config)
        return z
    else
        return nothing
    end
end

struct PowReverse{SZ, T}
    p::T
end
(r::PowReverse{SZ, T})(d::Active) where {SZ, T} = _pow_scale(Val(SZ), d.val, r.p)

_pow_partial(x::Const, w, dret, p, sz) = nothing
_pow_partial(x::Annotation, w, dret, p, sz) = _pow_seeded(w, dret, p, sz)

function _pow_seeded(::Val{W}, ::Type{<:Const}, p::T, ::Val) where {W, T}
    return W == 1 ? zero(T) : ntuple(Returns(zero(T)), Val(W))
end
function _pow_seeded(::Val{W}, dret, p::T, ::Val{SZ}) where {W, T, SZ}
    return W == 1 ? PowReverse{SZ, T}(p)(dret) : map(PowReverse{SZ, T}(p), dret)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.:^)},
        ::Type{RT},
        x::Annotation{T},
        y::Annotation{T},
    ) where {RT, T <: PowFloat}
    z = func.val(x.val, y.val)
    primal = EnzymeRules.needs_primal(config) ? z : nothing
    # The reverse pass takes both partials from the power, so keep it, rather than
    # evaluating it again, whenever a partial is needed.
    tape = (RT <: Active && !(x isa Const && y isa Const)) ? z : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.:^)},
        dret,
        tape,
        x::Annotation{T},
        y::Annotation{T},
    ) where {T <: PowFloat}
    w = Val(EnzymeRules.width(config))
    sz = Val(EnzymeRules.strong_zero(config))
    px = (x isa Const || tape === nothing) ? zero(T) : _pow_dbase(x.val, y.val, tape)
    py = (y isa Const || tape === nothing) ? zero(T) : _pow_dexp(x.val, tape)
    return (_pow_partial(x, w, dret, px, sz), _pow_partial(y, w, dret, py, sz))
end

# Base._cpow preserves signed zeros by copying imaginary components when its
# inputs lie on the real axis, and uses integer powers for integral floating
# exponents. Those paths have the right value but not the power's differential.
# Keep Base's primal and differentiate the analytic power on its chosen branch.
function _cpow_dbase(x, y, z)
    iszero(y) && return zero(z)
    isone(y) && return one(z)
    return y * complex(x)^(y - one(y))
end

function _cpow_dexp(x, y, z)
    if iszero(x) && real(y) > 0
        return zero(z)
    end
    return z * log(complex(x))
end

_cpow_scale(::Val{SZ}, d, p) where {SZ} = (SZ && iszero(d)) ? zero(p) : d * p
_cpow_tangent(x::Const, i, p, sz) = nothing
_cpow_tangent(x::Annotation, i, p, sz) = _cpow_scale(sz, _pow_dval(x, i), p)

struct ComplexPowForward{X, Y, T, SZ}
    x::X
    y::Y
    px::T
    py::T
end
(f::ComplexPowForward{X, Y, T, SZ})(i) where {X, Y, T, SZ} = _pow_sum(
    T, _cpow_tangent(f.x, i, f.px, Val(SZ)), _cpow_tangent(f.y, i, f.py, Val(SZ)),
)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base._cpow)},
        ::Type{RT},
        x::Annotation{<:Union{T, Complex{T}}},
        y::Annotation{<:Union{T, Complex{T}}},
    ) where {RT, T <: PowFloat}
    z = func.val(x.val, y.val)
    if EnzymeRules.needs_shadow(config)
        px = x isa Const ? zero(z) : _cpow_dbase(x.val, y.val, z)
        py = y isa Const ? zero(z) : _cpow_dexp(x.val, y.val, z)
        tangent = ComplexPowForward{typeof(x), typeof(y), typeof(z), EnzymeRules.strong_zero(config)}(x, y, px, py)
        if EnzymeRules.width(config) == 1
            dz = tangent(nothing)
            return EnzymeRules.needs_primal(config) ? Duplicated(z, dz) : dz
        else
            dz = ntuple(tangent, Val(EnzymeRules.width(config)))
            return EnzymeRules.needs_primal(config) ? BatchDuplicated(z, dz) : dz
        end
    elseif EnzymeRules.needs_primal(config)
        return z
    else
        return nothing
    end
end

struct ComplexPowReverse{X, SZ, T}
    p::T
end
function (r::ComplexPowReverse{X, SZ})(d::Active) where {X, SZ}
    return convert(X, _project(X, _cpow_scale(Val(SZ), d.val, conj(r.p))))
end

_cpow_partial(x::Const, w, dret, p, sz) = nothing
_cpow_partial(x::Annotation{X}, w, dret, p, sz) where {X} = _cpow_seeded(X, w, dret, p, sz)

function _cpow_seeded(::Type{X}, ::Val{W}, ::Type{<:Const}, p::T, ::Val{SZ}) where {X, W, T, SZ}
    return W == 1 ? zero(X) : ntuple(Returns(zero(X)), Val(W))
end
function _cpow_seeded(::Type{X}, ::Val{W}, dret, p::T, ::Val{SZ}) where {X, W, T, SZ}
    pullback = ComplexPowReverse{X, SZ, T}(p)
    return W == 1 ? pullback(dret) : map(pullback, dret)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base._cpow)},
        ::Type{RT},
        x::Annotation{<:Union{T, Complex{T}}},
        y::Annotation{<:Union{T, Complex{T}}},
    ) where {RT, T <: PowFloat}
    z = func.val(x.val, y.val)
    primal = EnzymeRules.needs_primal(config) ? z : nothing
    tape = (RT <: Active && !(x isa Const && y isa Const)) ? z : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base._cpow)},
        dret,
        tape,
        x::Annotation{<:Union{T, Complex{T}}},
        y::Annotation{<:Union{T, Complex{T}}},
    ) where {T <: PowFloat}
    w = Val(EnzymeRules.width(config))
    sz = Val(EnzymeRules.strong_zero(config))
    px = (x isa Const || tape === nothing) ? zero(Complex{T}) : _cpow_dbase(x.val, y.val, tape)
    py = (y isa Const || tape === nothing) ? zero(Complex{T}) : _cpow_dexp(x.val, y.val, tape)
    return (_cpow_partial(x, w, dret, px, sz), _cpow_partial(y, w, dret, py, sz))
end
