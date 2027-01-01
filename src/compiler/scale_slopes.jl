# Repair `scale_slopes`.
#
# `mul!(C, A, B, α, β)` sets `C` to `α * A * B + β * C`. LinearAlgebra leaves out what a scale of zero
# or one makes needless:
#
#     iszero(α) && return _rmul_or_fill!(C, β)    # no product
#     (::MulAddMul{true})(x) = x                  # `α` is one
#     iszero(beta) && fill!(C, 0)                 # the old `C` is not read
#
# `axpy!` and `axpby!` return early in the same way, and `axpy!` with a sparse vector adds or subtracts it
# where the scale is 1 or -1. The value is right, but it no longer depends on
# the scale. Enzyme differentiates the path that is taken, so the derivative with respect to a scale
# that is exactly 0, 1 or -1 was silently 0.
#
# At such a scale, the library now gets it as a constant and computes the same value as before. The
# slope is added on its own: `C` changes by the product `A * B` per unit of `α`, and by the old `C` per
# unit of `β`. `add_slope!` does nothing itself. Its rules (internal_rules/linalg.jl) add that direction
# to the shadow of `C` in Forward and read the derivative of the scale from it in Reverse.

import LinearAlgebra, SparseArrays
import LinearAlgebra: axpby!, axpy!, mul!

const FloatScale = Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}

# These comparisons stay out of the caller: behind `s == 1`, LLVM may put the constant 1 for `s`, and then
# `add_slope!` would see a scale without a derivative.
@noinline is_left_out(s) = iszero(s) | isone(s) | isone(-s)
@noinline is_sum_left_out(α, β) = iszero(α) & isone(β)

# Whether the library may treat this scale as the constant that it is now. Its rule answers `false` for
# a scale with a derivative. Enzyme calls the function itself for a constant one.
@noinline has_no_slope(s) = iszero(s) | isone(s) | isone(-s)

@inline loses_slope(s) = false
@inline loses_slope(s::FloatScale) = is_left_out(s) && !has_no_slope(s)

# No derivative goes through these three (`EnzymeRules.inactive`): the scale as a constant, and how `C`
# changes per unit of a scale.
@noinline constant_scale(s) = s
@noinline product_direction(C, A, B) = mul!(similar(C), A, B, true, false)
@noinline saved_direction(C) = copy(C)

@inline held_scale(s, held::Bool) = s
@inline held_scale(s::FloatScale, held::Bool) = held ? constant_scale(s) : s

@noinline function add_slope!(C, s, direction)
    Base.donotdelete(C, s, direction)
    return nothing
end

# The library call on its own, so that it compiles to the same code as without the replacement.
@noinline library_mul!(C, A, B, α, β) = mul!(C, A, B, α, β)

# The directions are read before the library call. Enzyme can take that call for a write of any argument, and a
# later read of `A` or `B` for a read of what it wrote.
@inline function mul_with_slopes!(C, A, B, α, β)
    lost_α, lost_β = loses_slope(α), loses_slope(β)
    old = lost_β ? saved_direction(C) : nothing
    product = lost_α ? product_direction(C, A, B) : nothing
    library_mul!(C, A, B, held_scale(α, lost_α), held_scale(β, lost_β))
    old === nothing || add_slope!(C, β, old)
    product === nothing || add_slope!(C, α, product)
    return C
end

@inline function axpy_with_slope!(α, x, y)
    lost = loses_slope(α)
    added = lost ? saved_direction(x) : nothing
    axpy!(held_scale(α, lost), x, y)
    added === nothing || add_slope!(y, α, added)
    return y
end

@inline function axpy_with_slope!(α, x, rx, y, ry)
    lost = loses_slope(α)
    added = lost ? saved_direction(view(x, rx)) : nothing
    axpy!(held_scale(α, lost), x, rx, y, ry)
    added === nothing || add_slope!(view(y, ry), α, added)
    return y
end

# The library returns early only if `α` is zero and `β` is one, and then both slopes are lost.
@inline function axpby_with_slopes!(α, x, β, y)
    lost = is_sum_left_out(α, β) && (loses_slope(α) | loses_slope(β))
    old = lost ? saved_direction(y) : nothing
    added = lost ? saved_direction(x) : nothing
    axpby!(held_scale(α, lost), x, held_scale(β, lost), y)
    old === nothing || add_slope!(y, β, old)
    added === nothing || add_slope!(y, α, added)
    return y
end

# The five-argument `mul!` of the two libraries. Methods of other packages keep their own meaning.
struct LibraryProduct end
is_library_product(method::Method)::Bool =
    method.name === :mul! && method.nargs == 6 && method.module in (LinearAlgebra, SparseArrays)
replaces_method(method::Method, ::LibraryProduct) = is_library_product(method)

# These do not reach BLAS, whose own derivative is right at every scale.
const GENERIC_AXPY = which(axpy!, Tuple{Any, AbstractArray, AbstractArray})
const SPARSE_AXPY = which(axpy!, Tuple{Float64, SparseArrays.SparseVector{Float64, Int}, Vector{Float64}})
const GENERIC_RANGE_AXPY =
    which(axpy!, Tuple{Any, AbstractArray, AbstractArray{<:Integer}, AbstractArray, AbstractArray{<:Integer}})
const GENERIC_AXPBY = which(axpby!, Tuple{Any, AbstractArray, Any, AbstractArray})

scaled_element(@nospecialize(T))::Bool =
    T <: FloatScale || (T <: AbstractArray && isbitstype(T) && scaled_element(eltype(T)))

# Whether the slope of a scale can be added to an array of this type. A product with a sparse
# destination can change which entries it stores.
function scaled_destination(@nospecialize(argtype))::Bool
    C = widenconst(argtype)
    return C isa DataType && C <: AbstractArray && !(C <: SparseArrays.AbstractSparseArray) && scaled_element(eltype(C))
end

runtime_scale(@nospecialize(argtype))::Bool = !(argtype isa Core.Const) && widenconst(argtype) <: FloatScale

is_scale_replacement(method::Method)::Bool =
    method.module === @__MODULE__() && method.name in (:mul_with_slopes!, :library_mul!, :axpy_with_slope!, :axpby_with_slopes!)

# The replacements call the library, and some of its methods for `mul!` call others with the same scales.
function inside_scaled_call(sv::AbsIntState)::Bool
    method = Core.Compiler.frame_instance(sv).def
    return method isa Method && (is_library_product(method) || is_scale_replacement(method))
end

# The replacement for a call of `f`, with the library methods that it stands for.
function scale_slope_replacement(@nospecialize(f), argtypes::Vector{Any})
    nargs = length(argtypes) - 1
    if f === mul! && nargs == 5
        destination, scales, replacement = 2, (5, 6), (LibraryProduct(), mul_with_slopes!)
    elseif f === axpy! && nargs == 3
        destination, scales, replacement = 4, (2,), ((GENERIC_AXPY, SPARSE_AXPY), axpy_with_slope!)
    elseif f === axpy! && nargs == 5
        destination, scales, replacement = 5, (2,), (GENERIC_RANGE_AXPY, axpy_with_slope!)
    elseif f === axpby! && nargs == 4
        destination, scales, replacement = 5, (2, 4), (GENERIC_AXPBY, axpby_with_slopes!)
    else
        return nothing
    end
    scaled = false
    for i in scales
        scaled |= runtime_scale(argtypes[i])
    end
    return scaled && scaled_destination(argtypes[destination]) ? replacement : nothing
end

function scale_slope_rewrite(interp, @nospecialize(f), argtypes::Vector{Any}, sv::AbsIntState)
    replacement = scale_slope_replacement(f, argtypes)
    (replacement === nothing || inside_scaled_call(sv)) && return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    Base.isdispatchtuple(sig) || return nothing
    return checked_method_rewrite(interp, f, sig, sv, replacement)
end

# Such a function can also be the one that is differentiated: in `autodiff(Reverse, mul!, ...)`, and where
# Julia finds the method of a call only at run time. There is no caller to rewrite then.
function scale_slope_entry(interp::EnzymeInterpreter, @nospecialize(ft::Type), @nospecialize(tt::Type))
    Base.issingletontype(ft) || return nothing
    return scale_slope_replacement(ft.instance, Any[ft, tt.parameters...])
end

function Enzyme.my_methodinstance(
        interp::EnzymeInterpreter, @nospecialize(ft::Type), @nospecialize(tt::Type),
        min_world::Union{Nothing, Base.RefValue{UInt}} = nothing, max_world::Union{Nothing, Base.RefValue{UInt}} = nothing,
    )::Union{MethodInstance, Nothing}
    methods = Core.Compiler.method_table(interp)
    mi = Enzyme.my_methodinstance(methods, ft, tt, interp.world, min_world, max_world)
    mi === nothing && return nothing
    entry = scale_slope_entry(interp, ft, tt)
    entry === nothing && return mi
    expected, replacement = entry
    replaces_method(mi.def, expected) || return mi
    enzyme_call_kind(interp, Tuple{ft, tt.parameters...}) === nothing || return mi
    return Enzyme.my_methodinstance(methods, typeof(replacement), tt, interp.world, min_world, max_world)
end

# The derivative of a replacement also depends on which method the call of `ft` itself runs.
function add_scale_slope_edge!(
        edges::Vector{Any}, mi::MethodInstance, @nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt,
        min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt},
    )
    mi.def isa Method && is_scale_replacement(mi.def) || return edges
    return Enzyme.add_method_set_edge!(edges, Tuple{ft, tt.parameters...}, world, min_world, max_world)
end
