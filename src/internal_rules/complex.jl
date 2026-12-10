# Base preserves exact zeros in several complex elementary functions by copying
# an input component or returning a constant. Differentiating those branches
# misses the derivative normal to the axis. Keep Base's primal (including its
# signed zeros), and supply the holomorphic partial to the scalar rule machinery.
# It multiplies forward seeds by the partial and reverse seeds by its conjugate.
const ComplexElementaryFloat = Complex{<:Union{Float32, Float64}}

EnzymeRules.@easy_rule(exp(z::ComplexElementaryFloat), (Ω,))
EnzymeRules.@easy_rule(expm1(z::ComplexElementaryFloat), (exp(z),))
EnzymeRules.@easy_rule(sin(z::ComplexElementaryFloat), (cos(z),))
EnzymeRules.@easy_rule(cos(z::ComplexElementaryFloat), (-sin(z),))
EnzymeRules.@easy_rule(sinpi(z::ComplexElementaryFloat), (π * cospi(z),))
EnzymeRules.@easy_rule(cospi(z::ComplexElementaryFloat), (-π * sinpi(z),))
EnzymeRules.@easy_rule(sincospi(z::ComplexElementaryFloat), (π * Ω[2],), (-π * Ω[1],))

# Separate square roots select the same side of each branch cut as Base.asin.
# Invert before multiplying so large finite inputs do not overflow the product.
_complex_asin_partial(z) = inv(sqrt(1 - z)) * inv(sqrt(1 + z))
EnzymeRules.@easy_rule(asin(z::ComplexElementaryFloat), (_complex_asin_partial(z),))
EnzymeRules.@easy_rule(acos(z::ComplexElementaryFloat), (-_complex_asin_partial(z),))
EnzymeRules.@easy_rule(atanh(z::ComplexElementaryFloat), (inv(1 - z) * inv(1 + z),))

# Base's sinh, cosh, asinh, and atan rotate their arguments and call sin, cos,
# asin, and atanh respectively. The rules above also repair those compositions,
# as well as sincos, sinc and the reciprocal trigonometric functions.
