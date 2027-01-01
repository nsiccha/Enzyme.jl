# Repair `zero_factor_slopes`.
#
# Some loops of LinearAlgebra and SparseArrays leave out a term whose factor is zero:
#
#     iszero(Balpha) && continue               # a column of `A * B`, since Julia 1.11
#     !iszero(yj) && (s += dot(temp, yj))      # `dot(x, A, y)`, before Julia 1.10.14 and 1.13
#
# The sum stays the same, but its slope in the factor does not. Enzyme differentiates the branch that
# is taken, so the derivative with respect to `B` was silently 0 wherever `B` is.
#
# In these methods, a factor with a derivative is no longer left out. Whether it has one is known only
# when Enzyme differentiates, so a rule for `skip_zero_factor` decides it (internal_rules/linalg.jl). A
# constant factor is still left out.

import LinearAlgebra, SparseArrays
import LinearAlgebra: UniformScaling, UpperHessenberg
import LinearAlgebra: UpperTriangular, UnitUpperTriangular, LowerTriangular, UnitLowerTriangular

@noinline skip_zero_factor(x::Base.IEEEFloat) = iszero(x)
# A number of several parts, like a complex one, is passed in memory of its own. Enzyme takes that memory
# for constant, since only the answer comes of it. So the rule is asked about each part.
@inline skip_zero_factor(x) = iszero(x) && skip_zero_parts(x)
@inline skip_zero_parts(x::Base.IEEEFloat) = skip_zero_factor(x)
@inline skip_zero_parts(x) = skip_zero_parts(x, Val(fieldcount(typeof(x))))
@inline skip_zero_parts(x, ::Val{0}) = true
@inline skip_zero_parts(x, ::Val{N}) where {N} =
    skip_zero_parts(getfield(x, N)) & skip_zero_parts(x, Val(N - 1))
@inline keep_factor(x) = !skip_zero_factor(x)

# The term can be `Inf * 0`, which the loop never sees. It stays out of the sum, which would be NaN.
@inline all_finite(a) = true
@inline all_finite(a::Union{AbstractFloat, Rational, Complex{<:Union{AbstractFloat, Rational}}}) = isfinite(a)
@inline all_finite(a::AbstractArray) = all(all_finite, a)
# Two selects, since LLVM moves the test of `x` out of the loop: one test of both took 1.8 times as long
# on Julia 1.11.
@inline finite_if(left_out::Bool, a) = ifelse(left_out, ifelse(all_finite(a), a, zero(a)), a)
@inline finite_cofactor(a, x) = finite_if(iszero(x), a)
@inline kept_muladd(a, x, c) = muladd(finite_cofactor(a, x), x, c)
@inline kept_dot(a, x) = LinearAlgebra.dot(finite_cofactor(a, x), x)
@inline kept_product(a, x) = finite_cofactor(a, x) * x
@inline kept_left_product(x, a) = x * finite_cofactor(a, x)

# `dot(x, A, y)` with a symmetric sparse `A` leaves out a column where both `x` and `y` are zero, which
# they are together in a quadratic form `dot(x, A, x)`. Two factors decide there, so this stands for the
# whole method.
function kept_symmetric_dot(x, A, y, rangefun, diagop, odiagop)
    Base.require_one_based_indexing(x, y)
    m, n = size(A)
    if length(x) != m || n != length(y)
        throw(DimensionMismatch("x has length $(length(x)), A has size ($m, $n), y has length $(length(y))"))
    end
    if iszero(m) || iszero(n)
        return LinearAlgebra.dot(zero(eltype(x)), zero(eltype(A)), zero(eltype(y)))
    end
    r = zero(promote_type(eltype(x), eltype(A), eltype(y)))
    rows, entries = SparseArrays.rowvals(A), SparseArrays.nonzeros(A)
    @inbounds for col in axes(A, 2)
        ycol = y[col]
        xcol = x[col]
        skip_zero_factor(ycol) && skip_zero_factor(xcol) && continue
        left_out = iszero(ycol) & iszero(xcol)
        for k in rangefun(A, col)
            i = rows[k]
            a = finite_if(left_out, entries[k])
            if i != col
                r += LinearAlgebra.dot(finite_if(left_out, x[i]), a, ycol)
                r += LinearAlgebra.dot(xcol, odiagop(a), finite_if(left_out, y[i]))
            else
                r += LinearAlgebra.dot(x[i], diagop(a), ycol)
            end
        end
    end
    return r
end

# Lowering can read a variable into an SSA value before the call that uses it.
lowered_operand(code::Vector{Any}, @nospecialize(x)) = x isa Core.SSAValue ? code[x.id] : x

function is_local_variable(src::Core.CodeInfo, @nospecialize(x), names::Tuple{Vararg{Symbol}})::Bool
    x = lowered_operand(src.code, x)
    return x isa Core.SlotNumber && src.slotnames[x.id] in names
end

# Whether `method` compares one of its local variables `names` with zero.
function tests_for_zero(method::Method, names::Tuple{Vararg{Symbol}})::Bool
    src = Base.uncompressed_ir(method)
    for stmt in src.code
        stmt isa Expr && stmt.head === :(=) && (stmt = stmt.args[2])
        stmt isa Expr && stmt.head === :call && length(stmt.args) == 2 || continue
        f = lowered_operand(src.code, stmt.args[1])
        f isa GlobalRef && f.name in (:iszero, :_isnotzero) || continue
        is_local_variable(src, stmt.args[2], names) && return true
    end
    return false
end

# The methods that leave out such terms, with the names they give the factor. Which ones do depends on
# the version of Julia, so each is asked.
function zero_skipping_methods()::Vector{Tuple{Method, Tuple{Vararg{Symbol}}}}
    V, M, S = Vector{Float64}, Matrix{Float64}, SparseArrays.SparseVector{Float64, Int}
    calls = Tuple{Any, Any, Tuple{Vararg{Symbol}}}[]
    if isdefined(LinearAlgebra, :_generic_matmatmul_nonadjtrans!)
        push!(calls, (LinearAlgebra._generic_matmatmul_nonadjtrans!, Tuple{M, M, M, Bool, Bool}, (:Balpha,)))
    elseif isdefined(LinearAlgebra, :_generic_matmatmul!) && isdefined(LinearAlgebra, :MulAddMul)
        add = LinearAlgebra.MulAddMul{true, true, Bool, Bool}
        push!(calls, (LinearAlgebra._generic_matmatmul!, Tuple{M, M, M, add}, (:Balpha,)))
    end
    for A in (
            M, UpperTriangular{Float64, M}, UnitUpperTriangular{Float64, M}, LowerTriangular{Float64, M},
            UnitLowerTriangular{Float64, M}, UpperHessenberg{Float64, M},
        )
        push!(calls, (LinearAlgebra.dot, Tuple{V, A, V}, (:yj, :ym)))
    end
    push!(calls, (LinearAlgebra.dot, Tuple{V, SparseArrays.SparseMatrixCSC{Float64, Int}, V}, (:ycol,)))
    push!(calls, (LinearAlgebra.mul!, Tuple{M, Float64, UniformScaling{Float64}, Float64, Float64}, (:s,)))
    if isdefined(SparseArrays, :_spmul!)
        for A in (M, SparseArrays.SparseMatrixCSC{Float64, Int})
            push!(calls, (SparseArrays._spmul!, Tuple{V, A, S, Bool, Bool}, (:v, :αv)))
        end
    end
    found = Tuple{Method, Tuple{Vararg{Symbol}}}[]
    for (f, types, names) in calls
        hasmethod(f, types) || continue
        method = which(f, types)
        tests_for_zero(method, names) && push!(found, (method, names))
    end
    return found
end

const ZERO_SKIPPING_METHODS = zero_skipping_methods()

# The functions that choose between BLAS and the loop above. They wrap each matrix as a flag says
# (`wrap(B, tB)`). Their own code does not know the flag, so the type is a union, the loop is called
# dynamically and a constant `B` arrives there as active. The caller does know the flag, so they are
# inlined into it, unless BLAS takes the product or a rule stands for the function.
function product_wrappers(names::Tuple{Vararg{Symbol}})::Vector{DataType}
    found = DataType[]
    (:Balpha,) in last.(ZERO_SKIPPING_METHODS) || return found
    for name in names
        isdefined(LinearAlgebra, name) && push!(found, typeof(getglobal(LinearAlgebra, name)))
    end
    return found
end

const PRODUCT_WRAPPERS = product_wrappers(
    (
        :generic_matmatmul!, :generic_matmatmul_wrapper!, :_syrk_herk_gemm_wrapper!, :gemm_wrapper!,
        :_symm_hemm_generic!,
    )
)
# Those for a matrix times its own transpose or adjoint. Julia tests `A === B` when the product runs, so
# the code for any two matrices of one type calls them as well.
const SELF_PRODUCT_WRAPPERS = product_wrappers((:syrk_wrapper!, :herk_wrapper!))

# The arguments are `(C, tA, tB, A, B, α, β)`, and `(C, tA, A, α, β)` for a matrix times its own transpose,
# with `MulAddMul(α, β)` for both scalars on Julia 1.11. On Julia 1.12 and later, a flag can follow that
# says which function of BLAS fits.
function is_product_wrapper(@nospecialize(TT))::Bool
    TT isa DataType || return false
    types = TT.parameters
    isempty(types) && return false
    if types[1] in PRODUCT_WRAPPERS
        factors = 5:6
    elseif types[1] in SELF_PRODUCT_WRAPPERS
        factors = 4:4
    else
        return false
    end
    length(types) > last(factors) && !Base.isvarargtype(types[end]) || return false
    return !reaches_blas(types, factors)
end

# `factors` says which of the arguments are the matrices that are multiplied.
function reaches_blas(types::Core.SimpleVector, factors::UnitRange{Int})::Bool
    C = types[2]
    C <: DenseArray || return false
    T = eltype(C)
    isconcretetype(T) && T <: LinearAlgebra.BlasFloat || return false
    for i in factors
        types[i] <: DenseArray && eltype(types[i]) === T || return false
    end
    for i in (last(factors) + 1):length(types)
        S = types[i]
        if S <: LinearAlgebra.MulAddMul
            S isa DataType && S.parameters[3] <: Union{Bool, T} && S.parameters[4] <: Union{Bool, T} || return false
        elseif S <: Number
            S <: Union{Bool, T} || return false
        elseif isdefined(LinearAlgebra, :BlasFlag)
            S === Val{LinearAlgebra.BlasFlag.NONE} && return false
        end
    end
    return true
end

# Ask for it as `@inline` at the call does. Inference then keeps the source that the inliner needs.
function request_product_inlining!(interp, @nospecialize(atype), sv::AbsIntState)
    is_product_wrapper(atype) && enzyme_call_kind(interp, atype) === nothing || return nothing
    Core.Compiler.add_curr_ssaflag!(sv, Core.Compiler.IR_FLAG_INLINE)
    return nothing
end

# The method that `kept_symmetric_dot` stands for. On Julia 1.11 it leaves out a column where only one
# factor is zero, so its value is wrong. Nothing stands for that one.
function symmetric_dot_method()::Union{Nothing, Method}
    isdefined(SparseArrays, :_dot) && isdefined(SparseArrays, :nzrangeup) || return nothing
    V, A = Vector{Float64}, SparseArrays.SparseMatrixCSC{Float64, Int}
    types = Tuple{V, A, V, typeof(SparseArrays.nzrangeup), typeof(identity), typeof(transpose)}
    hasmethod(SparseArrays._dot, types) || return nothing
    method = which(SparseArrays._dot, types)
    tests_for_zero(method, (:xcol, :ycol)) || return nothing
    ones_everywhere = LinearAlgebra.Symmetric(SparseArrays.sparse(ones(2, 2)))
    LinearAlgebra.dot([1.0, 0.0], ones_everywhere, [0.0, 1.0]) == 1 || return nothing
    return method
end

const SYMMETRIC_DOT_METHOD = symmetric_dot_method()

function symmetric_dot_rewrite(interp, argtypes::Vector{Any}, sv::AbsIntState)
    length(argtypes) == 7 || return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    sig isa DataType && length(sig.parameters) == 7 || return nothing
    # Which triangle `A` stores is often known only at run time. The fifth type is then that of either
    # `nzrangeup` or `nzrangelo`.
    for i in (2, 3, 4, 6, 7)
        isconcretetype(sig.parameters[i]) || return nothing
    end
    x, A, y = eltype(sig.parameters[2]), eltype(sig.parameters[3]), eltype(sig.parameters[4])
    isbitstype(x) && isbitstype(A) && isbitstype(y) || return nothing
    holds_float(x) || holds_float(y) || return nothing
    return checked_method_rewrite(interp, SparseArrays._dot, sig, sv, (SYMMETRIC_DOT_METHOD, kept_symmetric_dot))
end

# The names of the factors in `mi`, if it is one of these methods, for arrays of plain numbers.
function skipped_factors(mi::Core.MethodInstance)::Union{Nothing, Tuple{Vararg{Symbol}}}
    for (method, names) in ZERO_SKIPPING_METHODS
        mi.def === method || continue
        Base.isdispatchtuple(mi.specTypes) || return nothing
        for T in mi.specTypes.parameters
            T <: AbstractArray && !isbitstype(eltype(T)) && return nothing
        end
        return names
    end
    return nothing
end

const HAS_ISNOTZERO = isdefined(SparseArrays, :_isnotzero)

# What stands for a call of `f` in the methods above, if it tests or multiplies such a factor.
function zero_factor_rewrite(interp, @nospecialize(f), arginfo::ArgInfo, sv::AbsIntState)
    if SYMMETRIC_DOT_METHOD !== nothing && f === SparseArrays._dot
        return symmetric_dot_rewrite(interp, arginfo.argtypes, sv)
    elseif f === iszero
        nargs, replacement = 2, skip_zero_factor
    elseif HAS_ISNOTZERO && f === SparseArrays._isnotzero
        nargs, replacement = 2, keep_factor
    elseif f === muladd
        nargs, replacement = 4, kept_muladd
    elseif f === LinearAlgebra.dot
        nargs, replacement = 3, kept_dot
    elseif f === (*)
        nargs, replacement = 3, kept_product
    else
        return nothing
    end
    (; fargs, argtypes) = arginfo
    sv isa InferenceState && fargs !== nothing && length(fargs) == length(argtypes) == nargs || return nothing
    names = skipped_factors(Core.Compiler.frame_instance(sv))
    names === nothing && return nothing
    factor = min(nargs, 3)
    if f === (*) && is_local_variable(sv.src, fargs[2], names)
        factor, replacement = 2, kept_left_product
    end
    is_local_variable(sv.src, fargs[factor], names) || return nothing
    argtypes[factor] isa Core.Const && return nothing
    # With a real `B` and a complex `α`, `Balpha` is a real or a complex number (Julia 1.12 and later).
    for T in Base.uniontypes(widenconst(argtypes[factor]))
        holds_float(T) && return replacement
    end
    return nothing
end
