module EnzymeLogExpFunctionsExt

using LogExpFunctions
using Enzyme

# `xlogx`, `xlogy`, `xlog1py` and `xexpy` return a constant zero at `x = 0`, so that the value
# is the limit where the other factor is infinite. Differentiating that branch loses the slope
# by `x`, which is the other factor (`log1p(y)` for `xlog1py`), for every `y`. These rules
# give the slope of the product instead.

"""
    LimitSlope(slope)

A partial derivative that may be infinite, such as `log(y)` at `y = 0`. A zero seed times
this partial is zero, as in the functions themselves and as `set_strong_zero` asks for.
"""
struct LimitSlope{T <: Real}
    slope::T
end

@inline function times_seed(p::LimitSlope, seed::Real)
    product = p.slope * seed
    return iszero(seed) ? zero(product) : product
end

@inline EnzymeRules.multiply_fwd_into(prev::Type, p::LimitSlope, seed::Real) = prev(times_seed(p, seed))
@inline EnzymeRules.multiply_fwd_into(prev::Real, p::LimitSlope, seed::Real) =
    oftype(prev, prev + times_seed(p, seed))
@inline EnzymeRules.multiply_rev_into(prev, p::LimitSlope, seed::Real) =
    EnzymeRules.multiply_fwd_into(prev, p, seed)

# `x / y`, and zero where both are zero.
@inline function limit_ratio(x::Real, y::Real)
    ratio = x / y
    return iszero(x) && iszero(y) ? zero(ratio) : ratio
end

EnzymeRules.@easy_rule(LogExpFunctions.xlogx(x::Real), (LimitSlope(log(x) + 1),))

EnzymeRules.@easy_rule(
    LogExpFunctions.xlogy(x::Real, y::Real),
    (LimitSlope(log(y)), LimitSlope(limit_ratio(x, y))),
)

EnzymeRules.@easy_rule(
    LogExpFunctions.xlog1py(x::Real, y::Real),
    (LimitSlope(log1p(y)), LimitSlope(limit_ratio(x, 1 + y))),
)

# LogExpFunctions 0.3.2 does not have `xexpy` yet.
@static if isdefined(LogExpFunctions, :xexpy)
    # `xexpy(x, y)` for a known `expy = exp(y)`.
    @inline function xexpy_product(x::Real, y::Real, expy::Real)
        product = x * expy
        return (iszero(x) && isfinite(y)) || (iszero(expy) && !isnan(x)) ? zero(product) : product
    end

    EnzymeRules.@easy_rule(
        LogExpFunctions.xexpy(x::Real, y::Real),
        @setup(expy = exp(y)),
        (LimitSlope(expy), LimitSlope(xexpy_product(x, y, expy))),
    )
end

end
