# Repair `symmetric_output_slopes`.
#
# `mul!(C, A', A, α, β)` tests whether `C` happens to be symmetric. If so, `syrk!` computes one triangle of
# `C` and `copytri!` copies it over the other. The value is right, but it reads only one triangle of the old
# `C`. So the derivative with respect to an entry of `C` was silently doubled in one triangle and 0 in the
# other.
#
# `syrk_wrapper!` and `herk_wrapper!` of LinearAlgebra decide this. In their code, a `C` with a derivative now
# counts as not symmetric. Its product is then the general one, which reads every entry.

import LinearAlgebra
import LinearAlgebra: ishermitian, issymmetric

# Their rules (internal_rules/linalg.jl) answer `false` for a `C` with a derivative. Enzyme calls the
# function itself for a constant one.
@noinline is_constant_symmetric(C) = issymmetric(C)
@noinline is_constant_hermitian(C) = ishermitian(C)

# No derivative goes through these two either.
@noinline had_symmetry(C, hermitian::Bool) = hermitian ? ishermitian(C) : issymmetric(C)
@noinline function copy_upper_triangle!(C, hermitian::Bool)
    LinearAlgebra.copytri!(C, 'U', hermitian)
    if hermitian
        for i in axes(C, 1)
            C[i, i] = real(C[i, i])
        end
    end
    return nothing
end

@inline real_scales(α::Number, β::Number) = isreal(α) && isreal(β)
@static if isdefined(LinearAlgebra, :MulAddMul)
    @inline real_scales(add::LinearAlgebra.MulAddMul) = real_scales(add.alpha, add.beta)
end
@inline real_scales() = true

# The general product `F`. On some processors it rounds the two triangles in different ways, while `syrk!`
# returns an exactly symmetric matrix, and `cholesky` tests for that. So where the product is symmetric, one
# triangle is copied over the other here too. This changes the rounding and nothing else, so it has no
# derivative.
struct SymmetricProduct{Hermitian, F} <: Function
    general::F
end
SymmetricProduct{Hermitian}(general::F) where {Hermitian, F} = SymmetricProduct{Hermitian, F}(general)

Base.@constprop :aggressive @inline function (product::SymmetricProduct{Hermitian})(
        C, tA::AbstractChar, tB::AbstractChar, A, B, scales...,
    ) where {Hermitian}
    equal = had_symmetry(C, Hermitian) && (!Hermitian || real_scales(scales...))
    product.general(C, tA, tB, A, B, scales...)
    equal && copy_upper_triangle!(C, Hermitian)
    return C
end

Base.@constprop :aggressive @inline function (product::SymmetricProduct{Hermitian})(
        C, A::AbstractVecOrMat, B::AbstractVecOrMat, scales...,
    ) where {Hermitian}
    equal = had_symmetry(C, Hermitian) && (!Hermitian || real_scales(scales...))
    product.general(C, A, B, scales...)
    equal && copy_upper_triangle!(C, Hermitian)
    return C
end

# What stands for a call of `f` in the code of the two functions above, for a `C` of floating-point numbers. A
# new matrix of other numbers, like `BigFloat`, can have entries that are not set yet and must not be read.
function symmetric_output_rewrite(interp, @nospecialize(f), argtypes::Vector{Any}, sv::AbsIntState)
    test = f === issymmetric || f === ishermitian
    test || f === LinearAlgebra.gemm_wrapper! || f === LinearAlgebra._generic_matmatmul! || return nothing
    method = Core.Compiler.frame_instance(sv).def
    method isa Method && method.module === LinearAlgebra && method.name in (:syrk_wrapper!, :herk_wrapper!) || return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    Base.isdispatchtuple(sig) || return nothing
    C = sig.parameters[2]
    C <: AbstractMatrix && eltype(C) <: FloatScale && isbitstype(eltype(C)) || return nothing
    enzyme_call_kind(interp, sig) === nothing || return nothing
    test && return f === issymmetric ? is_constant_symmetric : is_constant_hermitian
    return SymmetricProduct{method.name === :herk_wrapper!}(f)
end
