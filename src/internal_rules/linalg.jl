@static if VERSION >= v"1.13-"
    import .Compiler.Interpreter: skip_scaling

    # lmul! and rmul! skip the loop at one. With an active factor the
    # result still depends on it, so differentiate the loop at one too.
    # The predicate itself contributes no derivative.
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{typeof(skip_scaling)}, ::Type{<:Const}, s::Annotation,
        )
        return EnzymeRules.needs_primal(config) ? s isa Const && isone(s.val) : nothing
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig, ::Const{typeof(skip_scaling)}, ::Type{<:Const}, s::Annotation,
        )
        primal = EnzymeRules.needs_primal(config) ? s isa Const && isone(s.val) : nothing
        return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig, ::Const{typeof(skip_scaling)}, ::Type{<:Const}, ::Nothing, s::Annotation,
        )
        return (s isa Active ? zero(s.val) : nothing,)
    end
end

import .Compiler.Interpreter: skip_zero_factor

# Whether a loop leaves out the term of a zero factor (src/compiler/zero_factors.jl). The term of a
# factor with a derivative has a slope, so it is never left out. The answer itself has no derivative.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(skip_zero_factor)}, ::Type{<:Const}, x::Annotation{<:Base.IEEEFloat},
    )
    return EnzymeRules.needs_primal(config) ? x isa Const && iszero(x.val) : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(skip_zero_factor)}, ::Type{<:Const}, x::Annotation{<:Base.IEEEFloat},
    )
    primal = EnzymeRules.needs_primal(config) ? x isa Const && iszero(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(skip_zero_factor)}, ::Type{<:Const}, ::Nothing, x::Annotation{<:Base.IEEEFloat},
    )
    x isa Active || return (nothing,)
    none = zero(x.val)
    return (EnzymeRules.width(config) == 1 ? none : ntuple(Returns(none), Val(EnzymeRules.width(config))),)
end

# How `A \ b` solves with a matrix, as LinearAlgebra's `\` decides it (generic.jl, the same
# on Julia 1.10, 1.12 and 1.13): a diagonal, lower or upper triangular solve, or an LU
# factorization of a square matrix, and a pivoted QR factorization of a rectangular one.
const _DENSE_DIAGONAL = 0x01
const _DENSE_LOWER = 0x02
const _DENSE_UPPER = 0x03
const _DENSE_LU = 0x04
# For a real rectangular system the pullback needs the matrix for both the transpose solve
# and the least-squares residuals, so the matrix itself is solved with.
const _DENSE_MATRIX = 0x05
const _DENSE_QR = 0x06

@inline function _dense_solve_kind(cache_A::AT, b::BT) where {AT, BT}
    LinearAlgebra.require_one_based_indexing(cache_A, b)
    m, n = size(cache_A)

    if m == n
        if LinearAlgebra.istril(cache_A)
            return LinearAlgebra.istriu(cache_A) ? _DENSE_DIAGONAL : _DENSE_LOWER
        end
        return LinearAlgebra.istriu(cache_A) ? _DENSE_UPPER : _DENSE_LU
    end
    return _dense_rectangular_kind(AT, BT)
end

# How a rectangular system is solved, which the types alone decide.
@inline _dense_rectangular_kind(::Type{AT}, ::Type{BT}) where {AT, BT} =
    AT <: Matrix{<:LinearAlgebra.BlasReal} && eltype(AT) === eltype(BT) ? _DENSE_MATRIX : _DENSE_QR

@inline function compute_lu_cache(cache_A, b)
    kind = _dense_solve_kind(cache_A, b)
    if kind == _DENSE_DIAGONAL
        return LinearAlgebra.Diagonal(cache_A)
    elseif kind == _DENSE_LOWER
        return LinearAlgebra.LowerTriangular(cache_A)
    elseif kind == _DENSE_UPPER
        return LinearAlgebra.UpperTriangular(cache_A)
    elseif kind == _DENSE_LU
        return LinearAlgebra.lu(cache_A)
    elseif kind == _DENSE_MATRIX
        return cache_A
    end
    return LinearAlgebra.qr(cache_A, ColumnNorm())
end

# The factorization `compute_lu_cache` makes of a matrix, in fields of concrete types. Its
# six types as one value form a union Julia cannot split, so a rule that solved with it,
# or kept it on its tape, would dispatch at run time on every call. `R` is
# `_dense_rectangular_kind` of the matrix and the right-hand side, so code for the other
# way of solving a rectangular system is not compiled.
struct DenseSolveCache{T, M <: AbstractMatrix{T}, R}
    kind::UInt8
    # The matrix (a diagonal, triangular or rectangular solve), or the factors of the LU
    # or the QR factorization.
    factors::M
    # The diagonal of a diagonal matrix, or the scalars τ of the QR factorization.
    values::Union{Nothing, Vector{T}}
    # The row pivots of the LU, or the column permutation of the QR factorization.
    perm::Union{Nothing, Vector{Int}}
    info::LinearAlgebra.BlasInt
end

@inline function DenseSolveCache(cache_A::M, b::BT) where {T, M <: AbstractMatrix{T}, BT}
    R = _dense_rectangular_kind(M, BT)
    kind = _dense_solve_kind(cache_A, b)
    if kind == _DENSE_DIAGONAL
        D = LinearAlgebra.Diagonal(cache_A)
        return DenseSolveCache{T, M, R}(kind, cache_A, D.diag, nothing, 0)
    elseif kind == _DENSE_LU
        F = LinearAlgebra.lu(cache_A)
        return DenseSolveCache{T, M, R}(kind, F.factors::M, nothing, F.ipiv::Vector{Int}, F.info)
    elseif R == _DENSE_QR && kind == _DENSE_QR
        F = LinearAlgebra.qr(cache_A, ColumnNorm())
        return DenseSolveCache{T, M, R}(kind, F.factors::M, F.τ::Vector{T}, F.jpvt::Vector{Int}, 0)
    end
    return DenseSolveCache{T, M, R}(kind, cache_A, nothing, nothing, 0)
end

# `f(F)`, for the factorization F that `C` holds, of the type `compute_lu_cache` gives it.
# Each branch calls `f` with a concrete type.
@inline function _with_factorization(f::F, C::DenseSolveCache{T, M, R}) where {F, T, M, R}
    kind = C.kind
    if kind == _DENSE_DIAGONAL
        return f(LinearAlgebra.Diagonal(C.values::Vector{T}))
    elseif kind == _DENSE_LOWER
        return f(LinearAlgebra.LowerTriangular(C.factors))
    elseif kind == _DENSE_UPPER
        return f(LinearAlgebra.UpperTriangular(C.factors))
    elseif kind == _DENSE_LU
        return f(LinearAlgebra.LU(C.factors, C.perm::Vector{Int}, C.info))
    elseif R == _DENSE_MATRIX
        return f(C.factors)
    end
    return f(LinearAlgebra.QRPivoted(C.factors, C.values::Vector{T}, C.perm::Vector{Int}))
end

# Whether `C` holds a real rectangular matrix, solved with as it is.
_solves_with_matrix(C::DenseSolveCache{T, M, R}) where {T, M, R} = R == _DENSE_MATRIX && C.kind == _DENSE_MATRIX

# F \ B
struct _LeftDivide{B}
    B::B
end
(d::_LeftDivide)(F) = F \ d.B

# transpose(F) \ B
struct _TransposeSolve{B}
    B::B
end

# Triangular solves for derivatives. For a strided triangular BLAS matrix, `ldiv!` and `\`
# call LAPACK's trtrs, which besides solving checks the matrix for singularity, which the
# primal computation already did. OpenBLAS also runs trtrs multithreaded for any matrix with
# more than one right-hand side, so that solving a 2×2 system took microseconds. Solve with
# BLAS's trsv/trsm instead, which compute the same result.
const _EnzymeTriangular{T, S} = Union{
    LowerTriangular{T, S},
    UpperTriangular{T, S},
    UnitLowerTriangular{T, S},
    UnitUpperTriangular{T, S},
}

_tri_uplo(::Union{LowerTriangular, UnitLowerTriangular}) = 'L'
_tri_uplo(::Union{UpperTriangular, UnitUpperTriangular}) = 'U'
_tri_diag(::Union{LowerTriangular, UpperTriangular}) = 'N'
_tri_diag(::Union{UnitLowerTriangular, UnitUpperTriangular}) = 'U'
_flip_uplo(uplo::Char) = uplo == 'L' ? 'U' : 'L'

# The stored matrix, and the uplo, trans and diag arguments, with which BLAS solves with A, or
# nothing if it cannot.
_tri_blas_args(A) = nothing
_tri_blas_args(A::_EnzymeTriangular{T, <:StridedMatrix{T}}) where {T <: LinearAlgebra.BlasFloat} =
    (A.data, _tri_uplo(A), 'N', _tri_diag(A))
# The triangle used of the transpose of the stored matrix is the opposite one of the stored matrix.
_tri_blas_args(A::_EnzymeTriangular{T, <:Transpose{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A.data), _flip_uplo(_tri_uplo(A)), 'T', _tri_diag(A))
_tri_blas_args(A::_EnzymeTriangular{T, <:Adjoint{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A.data), _flip_uplo(_tri_uplo(A)), 'C', _tri_diag(A))
_tri_blas_args(A::Transpose{T, <:_EnzymeTriangular{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A).data, _tri_uplo(parent(A)), 'T', _tri_diag(parent(A)))
_tri_blas_args(A::Adjoint{T, <:_EnzymeTriangular{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A).data, _tri_uplo(parent(A)), 'C', _tri_diag(parent(A)))

# Like `ldiv!(A, B)`, for A triangular.
_trisolve!(A, B) = ldiv!(A, B)
function _trisolve!(A::AbstractMatrix{T}, B::StridedVecOrMat{T}) where {T <: LinearAlgebra.BlasFloat}
    args = _tri_blas_args(A)
    if args === nothing || stride(args[1], 1) != 1 || stride(B, 1) != 1
        return ldiv!(A, B)
    end
    data, uplo, trans, diag = args
    if B isa AbstractVector
        BLAS.trsv!(uplo, trans, diag, data, B)
    else
        BLAS.trsm!('L', uplo, trans, diag, one(T), data, B)
    end
    return B
end

# Like `A \ B`, for A triangular.
_trisolve(A, B) = A \ B
_trisolve(A::AbstractMatrix{T}, B::StridedVecOrMat{T}) where {T <: LinearAlgebra.BlasFloat} =
    _tri_blas_args(A) === nothing ? A \ B : _trisolve!(A, copy(B))

(d::_TransposeSolve)(F) = _trisolve(transpose(F), d.B)

# y=inv(A) B
#   dA −= z y^T
#   dB += z, where  z = inv(A^T) dy
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        A::Annotation{AT},
        b::Annotation{BT},
    ) where {RT, AT <: Array, BT <: Array}
    return _augmented_dense_solve(config, RT, A, b)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        A::Annotation{Matrix{T}},
        b::Annotation{<:Base.StridedSubArray{T, 1}},
    ) where {RT, T <: LinearAlgebra.BlasReal}
    return _augmented_dense_solve(config, RT, A, b)
end

function _augmented_dense_solve(config, ::Type{RT}, A::Annotation{AT}, b) where {RT, AT}
    cache_A = if EnzymeRules.overwritten(config)[2]
        copy(A.val)
    else
        A.val
    end

    cache_A = DenseSolveCache(cache_A, b.val)

    res = _with_factorization(_LeftDivide(b.val), cache_A)::eltype(RT)

    dres = if EnzymeRules.width(config) == 1
        zero(res)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            zero(res)
        end
    end

    retres = if EnzymeRules.needs_primal(config)
        res
    else
        nothing
    end

    cache_res = if EnzymeRules.needs_primal(config)
        copy(res)
    else
        res
    end

    cache_b = if EnzymeRules.overwritten(config)[3]
        copy(b.val)
    else
        nothing
    end

    cache = NamedTuple{
        (Symbol("1"), Symbol("2"), Symbol("3"), Symbol("4")),
        Tuple{
            eltype(RT),
            EnzymeRules.needs_shadow(config) ?
                (
                    EnzymeRules.width(config) == 1 ? eltype(RT) :
                    NTuple{EnzymeRules.width(config), eltype(RT)}
                ) : Nothing,
            typeof(cache_A),
            typeof(cache_b),
        },
    }((cache_res, dres, cache_A, cache_b))

    return EnzymeRules.AugmentedReturn{
        EnzymeRules.primal_type(config, RT),
        EnzymeRules.shadow_type(config, RT),
        typeof(cache),
    }(
        retres,
        dres,
        cache,
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        cache,
        A::Annotation{<:Array},
        b::Annotation{<:Union{Array, Base.StridedSubArray{<:LinearAlgebra.BlasReal, 1}}},
    ) where {RT}

    y, dys, cache_A, cache_b = cache

    if !EnzymeRules.overwritten(config)[3]
        cache_b = b.val
    end

    if EnzymeRules.width(config) == 1
        dys = (dys,)
    end

    dAs = if EnzymeRules.width(config) == 1
        if typeof(A) <: Const
            (nothing,)
        else
            (A.dval,)
        end
    else
        if typeof(A) <: Const
            ntuple(Returns(nothing), Val(EnzymeRules.width(config)))
        else
            A.dval
        end
    end

    dbs = if EnzymeRules.width(config) == 1
        if typeof(b) <: Const
            (nothing,)
        else
            (b.dval,)
        end
    else
        if typeof(b) <: Const
            ntuple(Returns(nothing), Val(EnzymeRules.width(config)))
        else
            b.dval
        end
    end

    for (dA, db, dy) in zip(dAs, dbs, dys)
        z = _with_factorization(_TransposeSolve(dy), cache_A)
        if dA !== nothing && !(EnzymeRules.runtime_activity(config) && dA === A.val)
            dA .-= z * transpose(y)
            if _solves_with_matrix(cache_A)
                # The pseudoinverse also differentiates the residual and the
                # projection onto the row space when the system is rectangular.
                M = cache_A.factors
                dA .+= (cache_b - M * y) * transpose(M \ z)
                dA .+= (transpose(M) \ y) * transpose(dy - transpose(M) * z)
            end
        end
        if db !== nothing && !(EnzymeRules.runtime_activity(config) && db === b.val)
            db .+= z
        end
        dy .= eltype(dy)(0)
    end

    return (nothing, nothing)
end

# The shadow of `x` in batch lane `i`, or `nothing` if `x` is inactive there: it is `Const`, or
# runtime activity is on and its shadow is the primal itself.
@inline function _active_shadow(config, x::Annotation, i)
    x isa Const && return nothing
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

# y = inv(A) B
# dy = inv(A) [ dB - dA y ]
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        A::Annotation{<:Matrix},
        B::Annotation{<:VecOrMat},
    ) where {RT}
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? func.val(A.val, B.val) : nothing
    end

    fact = compute_lu_cache(A.val, B.val)
    y = (fact \ B.val)::eltype(RT)
    square = size(A.val, 1) == size(A.val, 2)

    dys = ntuple(Val(EnzymeRules.width(config))) do i
        Base.@_inline_meta
        dA = _active_shadow(config, A, i)
        dB = _active_shadow(config, B, i)
        dA === nothing && dB === nothing && return zero(y)
        # For a non-square A, y is a least-squares or minimum-norm solution. It is still linear
        # in B, but its derivative with respect to A is not the one above.
        if dA !== nothing && !square
            throw(ArgumentError("forward mode of `A \\ B` is not implemented for an active non-square `A`"))
        end
        # dB - dA y, in the element type of y
        rhs = similar(y, size(B.val))
        dB === nothing ? fill!(rhs, 0) : copyto!(rhs, dB)
        dA === nothing || mul!(rhs, dA, y, -1, 1)
        return (square ? _trisolve!(fact, rhs) : fact \ rhs)::typeof(y)
    end

    if EnzymeRules.needs_primal(config)
        return EnzymeRules.width(config) == 1 ? Duplicated(y, dys[1]) : BatchDuplicated(y, dys)
    else
        return EnzymeRules.width(config) == 1 ? dys[1] : dys
    end
end

const EnzymeTriangulars = Union{
    UpperTriangular{<:Complex},
    LowerTriangular{<:Complex},
    UnitUpperTriangular{<:Complex},
    UnitLowerTriangular{<:Complex},
}

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(ldiv!)},
        ::Type{RT},
        Y::Annotation{YT},
        A::Annotation{AT},
        B::Annotation{BT},
    ) where {RT, YT <: Array, AT <: EnzymeTriangulars, BT <: Array}
    # EnzymeRules.overwritten(config)[3] only tracks the top-level wrapper
    # reference, not mutations to A.val.data (see Enzyme.jl#3955), so copy A.val
    # whenever Y is active.
    cache_A = !(Y isa Const) ? copy(A.val) : A.val
    primal = EnzymeRules.needs_primal(config) ? Y.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? Y.dval : nothing
    func.val(Y.val, A.val, B.val)
    cache_Y = if !(Y isa Const) && !(A isa Const) && EnzymeRules.overwritten(config)[2]
        copy(Y.val)
    else
        Y.val
    end
    return EnzymeRules.AugmentedReturn{
        EnzymeRules.primal_type(config, RT),
        EnzymeRules.shadow_type(config, RT),
        Tuple{typeof(cache_Y), typeof(cache_A)},
    }(
        primal,
        shadow,
        (cache_Y, cache_A),
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(ldiv!)},
        ::Type{RT},
        cache,
        Y::Annotation{YT},
        A::Annotation{AT},
        B::Annotation{BT},
    ) where {YT <: Array, RT, AT <: EnzymeTriangulars, BT <: Array}
    if !isa(Y, Const)
        (cache_Yout, cache_A) = cache
        rta = EnzymeRules.runtime_activity(config)
        N = EnzymeRules.width(config)
        for b in 1:N
            dY = N == 1 ? Y.dval : Y.dval[b]
            rta && dY === Y.val && continue
            z = _trisolve(adjoint(cache_A), dY)
            if !isa(B, Const)
                dB = N == 1 ? B.dval : B.dval[b]
                if !(rta && dB === B.val)
                    dB .+= z
                end
            end
            if !isa(A, Const)
                dA = N == 1 ? A.dval : A.dval[b]
                if !(rta && dA === A.val)
                    dA.data .-= _zero_unused_elements!(z * adjoint(cache_Yout), cache_A)
                end
            end
            dY .= zero(eltype(dY))
        end
    end
    return (nothing, nothing, nothing)
end

# `dB .-= A * B` for A triangular, using `tmp`, which is like B, as scratch. Unlike `mul!`, this
# uses BLAS also when A wraps the transpose or adjoint of a matrix, except for tiny products,
# for which the generic `mul!` is faster than a BLAS call (n^2 m <= 128, as measured with
# OpenBLAS).
_trimul_sub!(dB, A, B, tmp) = mul!(dB, A, B, -1, 1)
function _trimul_sub!(
        dB::StridedVecOrMat{T}, A::AbstractMatrix{T}, B::StridedVecOrMat{T}, tmp::StridedVecOrMat{T}
    ) where {T <: LinearAlgebra.BlasFloat}
    args = _tri_blas_args(A)
    if args === nothing || stride(args[1], 1) != 1 || stride(tmp, 1) != 1 ||
            size(A, 1)^2 * size(B, 2) <= 128
        return mul!(dB, A, B, -1, 1)
    end
    data, uplo, trans, diag = args
    copyto!(tmp, B)
    if tmp isa AbstractVector
        BLAS.trmv!(uplo, trans, diag, data, tmp)
    else
        BLAS.trmm!('L', uplo, trans, diag, one(T), data, tmp)
    end
    dB .-= tmp
    return dB
end

# Solve with, or multiply by, the lower (`Val(:L)`) or upper (`Val(:U)`) triangular factor of a
# Cholesky factorization C. Unlike `C.L` and `C.U`, these do not copy the factor that is not
# stored, but use its adjoint. They branch on `C.uplo` so that each branch has concrete types.
function _chol_trisolve!(C::Cholesky, ::Val{:L}, B)
    return C.uplo == 'L' ? _trisolve!(LowerTriangular(C.factors), B) :
        _trisolve!(LowerTriangular(C.factors'), B)
end
function _chol_trisolve!(C::Cholesky, ::Val{:U}, B)
    return C.uplo == 'U' ? _trisolve!(UpperTriangular(C.factors), B) :
        _trisolve!(UpperTriangular(C.factors'), B)
end
function _chol_trimul_sub!(dB, uplo::Char, factors, ::Val{:L}, B, tmp)
    return uplo == 'L' ? _trimul_sub!(dB, LowerTriangular(factors), B, tmp) :
        _trimul_sub!(dB, LowerTriangular(factors'), B, tmp)
end
function _chol_trimul_sub!(dB, uplo::Char, factors, ::Val{:U}, B, tmp)
    return uplo == 'U' ? _trimul_sub!(dB, UpperTriangular(factors), B, tmp) :
        _trimul_sub!(dB, UpperTriangular(factors'), B, tmp)
end
_chol_trimul_sub!(dB, C::Cholesky, v::Union{Val{:L}, Val{:U}}, B, tmp) =
    _chol_trimul_sub!(dB, C.uplo, C.factors, v, B, tmp)

# y = inv(A) B
# dY = inv(A) [ dB - dA y ]
# ->
# B(out) = inv(A) B(in)
# dB(out) = inv(A) [ dB(in) - dA B(out) ]
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(ldiv!)},
        RT::Type{<:Union{Const, Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed}},
        fact::Annotation{<:Cholesky},
        B::Annotation{<:AbstractVecOrMat};
        kwargs...,
    )
    return if B isa Const
        retval = func.val(fact.val, B.val; kwargs...)
        if EnzymeRules.needs_primal(config)
            retval
        else
            return nothing
        end
    else
        N = EnzymeRules.width(config)
        rta = EnzymeRules.runtime_activity(config)
        retval = B.val
        uplo = fact.val.uplo

        # Scratch for the products with the factors' shadows, shared by all lanes
        fact_inactive = fact isa Const || (
            rta && (
                N == 1 ? (fact.dval === fact.val || fact.dval.factors === fact.val.factors) :
                    all(df -> df === fact.val || df.factors === fact.val.factors, fact.dval)
            )
        )
        tmp = fact_inactive ? nothing : similar(B.val)

        _chol_trisolve!(fact.val, Val(:L), B.val)
        ntuple(Val(N)) do b
            Base.@_inline_meta
            dB = N == 1 ? B.dval : B.dval[b]
            rta && dB === B.val && return nothing
            if !(fact isa Const)
                dfact = N == 1 ? fact.dval : fact.dval[b]
                if !(rta && (dfact === fact.val || dfact.factors === fact.val.factors))
                    _chol_trimul_sub!(dB, uplo, dfact.factors, Val(:L), B.val, tmp)
                end
            end
            _chol_trisolve!(fact.val, Val(:L), dB)
            return nothing
        end

        _chol_trisolve!(fact.val, Val(:U), B.val)
        dretvals = ntuple(Val(N)) do b
            Base.@_inline_meta
            dB = N == 1 ? B.dval : B.dval[b]
            rta && dB === B.val && return dB
            if !(fact isa Const)
                dfact = N == 1 ? fact.dval : fact.dval[b]
                if !(rta && (dfact === fact.val || dfact.factors === fact.val.factors))
                    _chol_trimul_sub!(dB, uplo, dfact.factors, Val(:U), B.val, tmp)
                end
            end
            _chol_trisolve!(fact.val, Val(:U), dB)
            return dB
        end


        if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
            if EnzymeRules.width(config) == 1
                return Duplicated(retval, dretvals[1])
            else
                return BatchDuplicated(retval, dretvals)
            end
        elseif EnzymeRules.needs_shadow(config)
            if EnzymeRules.width(config) == 1
                return dretvals[1]
            else
                return dretvals
            end
        elseif EnzymeRules.needs_primal(config)
            return retval
        else
            return nothing
        end
    end
end


_zero_unused_elements!(X, ::UpperTriangular) = triu!(X)
_zero_unused_elements!(X, ::LowerTriangular) = tril!(X)
_zero_unused_elements!(X, ::UnitUpperTriangular) = triu!(X, 1)
_zero_unused_elements!(X, ::UnitLowerTriangular) = tril!(X, -1)

# LAPACK.trtrs!(uplo, trans, diag, A, B) overwrites B with X = op(A) \ B, where op is chosen
# by trans and only the uplo triangle of A is read, its diagonal taken as ones when diag is
# 'U'. It is what `\` and `ldiv!` call for a strided triangular BLAS matrix. Enzyme's BLAS
# rules differentiate the LAPACK call in reverse mode only, so forward mode had no derivative
# for it, and neither had forward over reverse, which differentiates the trtrs call that the
# reverse pass solves with. These rules handle both in Julia and solve with trtrs! itself, so
# that differentiating a rule again (forward over reverse, forward over forward) reaches these
# rules rather than the LAPACK call.

# The shadow of A in batch lane b, or nothing if A is inactive. A shadow that is the primal
# itself holds no derivative: Enzyme passes one for data that is inactive at run time.
_lapack_shadow(::Const, b, N) = nothing
function _lapack_shadow(A::Annotation, b, N)
    dA = N == 1 ? A.dval : A.dval[b]
    return dA === A.val ? nothing : dA
end

# Newer LinearAlgebra versions use lacpy! to copy the stored triangle of a
# Hermitian matrix before factoring it. Each copied element overwrites B.
@static if isdefined(LinearAlgebra.LAPACK, :lacpy!)
    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(LinearAlgebra.LAPACK.lacpy!)},
            ::Type{RT},
            B::Annotation{<:StridedMatrix{T}},
            A::Annotation{<:StridedMatrix{T}},
            uplo::Const{<:AbstractChar},
        ) where {RT, T <: LinearAlgebra.BlasComplex}
        result = func.val(B.val, A.val, uplo.val)
        primal = EnzymeRules.needs_primal(config) ? result : nothing
        shadow = if !EnzymeRules.needs_shadow(config)
            nothing
        elseif B isa Const
            EnzymeRules.width(config) == 1 ? result : ntuple(Returns(result), Val(EnzymeRules.width(config)))
        else
            B.dval
        end
        return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
    end

    function EnzymeRules.reverse(
            config::EnzymeRules.RevConfig,
            ::Const{typeof(LinearAlgebra.LAPACK.lacpy!)},
            ::Type{RT},
            tape,
            B::Annotation{<:StridedMatrix{T}},
            A::Annotation{<:StridedMatrix{T}},
            uplo::Const{<:AbstractChar},
        ) where {RT, T <: LinearAlgebra.BlasComplex}
        m, n = size(A.val)
        upper = uplo.val in ('U', 'u')
        lower = uplo.val in ('L', 'l')
        N = EnzymeRules.width(config)
        for b in 1:N
            dB = _lapack_shadow(B, b, N)
            dB === nothing && continue
            dA = _lapack_shadow(A, b, N)
            for j in n:-1:1
                firstrow = lower ? j : 1
                lastrow = upper ? min(j, m) : m
                for i in lastrow:-1:firstrow
                    seed = dB[i, j]
                    dB[i, j] = zero(T)
                    if dA !== nothing
                        dA[i, j] += seed
                    end
                end
            end
        end
        return (nothing, nothing, nothing)
    end
end

# The reverse of LAPACK's complex potrf!. F holds the factor in its lower (A = L Lᴴ) or upper
# (A = Uᴴ U) triangle, and the same triangle of dA holds the factor's adjoint, which becomes
# the adjoint of A, with a real diagonal. The other triangles are neither read nor written.
#
# This is the blocked reverse of the factorization (I. Murray, "Differentiation of the
# Cholesky decomposition", arXiv:1602.07527): it needs about twice the arithmetic of potrf!
# and two small buffers, where the closed form L⁻ᴴ Φ(Lᴴ dL) L⁻¹ needs nine times and an n×n
# matrix or more.
#
# The factorization computes a block of columns J = j+1:k of L from the columns to its left.
# With L[J, 1:j] = R, L[J, J] = D, L[k+1:n, 1:j] = B and L[k+1:n, J] = C it does
#     D -= R Rᴴ,  D = chol(D),  C -= B Rᴴ,  C = C D⁻ᴴ,
# which the loop below reverses block by block, from the last to the first.
const _POTRF_BLOCK = 16

function _potrf_pullback!(lower::Bool, F::AbstractMatrix{T}, dA::AbstractMatrix{T}) where {T <: LinearAlgebra.BlasComplex}
    n = size(F, 1)
    nb = min(n, _POTRF_BLOCK)
    # The diagonal block of Lᴴ = U and its adjoint, in their upper triangles.
    Ublock = zeros(T, nb, nb)
    dblock = zeros(T, nb, nb)
    k = n
    while k > 0
        j = max(k - _POTRF_BLOCK, 0)
        b = k - j
        left, J, below = 1:j, (j + 1):k, (k + 1):n
        U = view(Ublock, 1:b, 1:b)
        dU = view(dblock, 1:b, 1:b)
        @inbounds for c in 1:b, r in 1:c
            U[r, c] = lower ? conj(F[j + c, j + r]) : F[j + r, j + c]
            dU[r, c] = lower ? conj(dA[j + c, j + r]) : dA[j + r, j + c]
        end
        if k < n
            # dC = dC D⁻¹ and dD -= dCᴴ C
            if lower
                C, dC = view(F, below, J), view(dA, below, J)
                LinearAlgebra.BLAS.trsm!('R', 'L', 'N', 'N', one(T), view(F, J, J), dC)
                LinearAlgebra.BLAS.gemm!('C', 'N', -one(T), C, dC, one(T), dU)
            else
                C, dC = view(F, J, below), view(dA, J, below)
                LinearAlgebra.BLAS.trsm!('L', 'U', 'N', 'N', one(T), view(F, J, J), dC)
                LinearAlgebra.BLAS.gemm!('N', 'C', -one(T), C, dC, one(T), dU)
            end
        end
        _potrf_block_pullback!(U, dU)
        @inbounds for c in 1:b, r in 1:c
            if lower
                dA[j + c, j + r] = conj(dU[r, c])
            else
                dA[j + r, j + c] = dU[r, c]
            end
        end
        if j > 0
            # dR -= (dD + dDᴴ) R
            @inbounds for c in 1:b
                dU[c, c] *= 2
                for r in 1:(c - 1)
                    dU[c, r] = conj(dU[r, c])
                end
            end
            if lower
                R, dR = view(F, J, left), view(dA, J, left)
                LinearAlgebra.BLAS.gemm!('N', 'N', -one(T), dU, R, one(T), dR)
            else
                R, dR = view(F, left, J), view(dA, left, J)
                LinearAlgebra.BLAS.gemm!('N', 'N', -one(T), R, dU, one(T), dR)
            end
            if k < n
                # dB -= dC R and dR -= dCᴴ B
                if lower
                    B, dB = view(F, below, left), view(dA, below, left)
                    LinearAlgebra.BLAS.gemm!('N', 'N', -one(T), dC, R, one(T), dB)
                    LinearAlgebra.BLAS.gemm!('C', 'N', -one(T), dC, B, one(T), dR)
                else
                    B, dB = view(F, left, below), view(dA, left, below)
                    LinearAlgebra.BLAS.gemm!('N', 'N', -one(T), R, dC, one(T), dB)
                    LinearAlgebra.BLAS.gemm!('N', 'C', -one(T), B, dC, one(T), dR)
                end
            end
        end
        k = j
    end
    return nothing
end

# The same for one diagonal block, in the upper triangles of U and dU. Reverses, for column q
# of L = Uᴴ from the last to the first,
#     L[q, q] = sqrt(A[q, q] - L[q, 1:q-1] L[q, 1:q-1]ᴴ)
#     L[i, q] = (A[i, q] - L[i, 1:q-1] L[q, 1:q-1]ᴴ) / L[q, q]  for i > q.
function _potrf_block_pullback!(U::AbstractMatrix{T}, dU::AbstractMatrix{T}) where {T}
    b = size(U, 1)
    @inbounds for q in b:-1:1
        pivot = real(U[q, q])
        dpivot = real(dU[q, q])
        for i in (q + 1):b
            a = dU[q, i] / pivot
            dU[q, i] = a
            dpivot -= real(U[q, i] * conj(a))
            @simd for p in 1:(q - 1)
                dU[p, i] -= U[p, q] * a
                dU[p, q] -= U[p, i] * conj(a)
            end
        end
        a = dpivot / pivot
        @simd for p in 1:(q - 1)
            dU[p, q] -= U[p, q] * a
        end
        dU[q, q] = a / 2
    end
    return nothing
end

# Whether the stored triangle of dA is zero.
function _potrf_zero_adjoint(lower::Bool, dA::AbstractMatrix)
    n = size(dA, 1)
    @inbounds for j in 1:n, i in (lower ? (j:n) : (1:j))
        iszero(dA[i, j]) || return false
    end
    return true
end

# Whether F holds a factor that can be differentiated: positive pivots, finite entries. A
# factorization that fails leaves one that is not. LAPACK can report success for a NaN pivot,
# so the status does not tell.
function _potrf_usable_factor(lower::Bool, F::AbstractMatrix)
    n = size(F, 1)
    @inbounds for j in 1:n
        real(F[j, j]) > 0 || return false
        for i in (lower ? (j:n) : (1:j))
            isfinite(F[i, j]) || return false
        end
    end
    return true
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.potrf!)},
        ::Type{RT},
        uplo::Const{<:AbstractChar},
        A::Annotation{<:StridedMatrix{<:LinearAlgebra.BlasComplex}},
    ) where {RT}
    result = func.val(uplo.val, A.val)
    factor, info = result
    cache = !(A isa Const) && EnzymeRules.overwritten(config)[3] ? copy(factor) : nothing
    primal = EnzymeRules.needs_primal(config) ? result : nothing
    shadow = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif A isa Const
        EnzymeRules.width(config) == 1 ? result : ntuple(Returns(result), Val(EnzymeRules.width(config)))
    elseif EnzymeRules.width(config) == 1
        (A.dval, info)
    else
        map(Base.Fix2(tuple, info), A.dval)
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, (cache, info))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(LinearAlgebra.LAPACK.potrf!)},
        ::Type{RT},
        tape,
        uplo::Const{<:AbstractChar},
        A::Annotation{<:StridedMatrix{<:LinearAlgebra.BlasComplex}},
    ) where {RT}
    cache, info = tape
    factor = cache === nothing ? A.val : cache
    lower = uplo.val == 'L'
    N = EnzymeRules.width(config)
    for b in 1:N
        dA = _lapack_shadow(A, b, N)
        dA === nothing && continue
        # A failed potrf! returns a partial factor. The caller can still select a fallback
        # whose result is independent of that factor, which gives the factor, and so A, a
        # zero adjoint. The pullback would divide it by the failed pivot. A usable factor
        # takes the pullback also for a zero adjoint, because forward mode over this rule
        # differentiates it, and the adjoint's own derivative need not be zero.
        if _potrf_zero_adjoint(lower, dA)
            iszero(info) && _potrf_usable_factor(lower, factor) || continue
        end
        iszero(info) || throw(LinearAlgebra.PosDefException(info))
        _potrf_pullback!(lower, factor, dA)
    end
    return (nothing, nothing)
end

# What a forward rule returns for a LAPACK routine that overwrites B with its result X.
function _lapack_inplace_forward_return(config::EnzymeRules.FwdConfig, X, B)
    N = EnzymeRules.width(config)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return N == 1 ? Duplicated(X, B.dval) : BatchDuplicated(X, B.dval)
    elseif EnzymeRules.needs_shadow(config)
        return B.dval
    elseif EnzymeRules.needs_primal(config)
        return X
    else
        return nothing
    end
end

# LAPACK.potri!(uplo, A) reads from the uplo triangle of A the Cholesky factor F of a
# Hermitian positive-definite matrix (F = L for 'L', of L Lᴴ; F = Uᴴ for 'U', of Uᴴ U),
# overwrites that triangle with the same triangle of X = (F Fᴴ)⁻¹, and leaves the other
# triangle unchanged. `inv` and `inv!` of a dense `Cholesky` and `inv` of a
# `CholeskyPivoted` call it. libEnzyme has no rule for potri in either mode.
#
# With W = X dF F⁻¹ the tangent is dX = -(W + Wᴴ). Given the adjoint X̄ of the stored
# triangle and S = X̄ + X̄ᴴ, the adjoint of F is -X S F⁻ᴴ, of which the stored triangle is
# kept. A Cholesky factor has a real diagonal, which LAPACK's complex potri does not
# assume: it inverts the factor with its complex diagonal, then uses only the real part of
# the diagonal of that inverse. These rules differentiate (F Fᴴ)⁻¹ for a factor with a real
# diagonal, so they ignore the imaginary part of a diagonal tangent and give the diagonal a
# real adjoint, as the complex potrf! rule does. The rules call BLAS for the products and
# triangular solves, so nested modes differentiate those calls, not potri.

# Whether A has a shadow of its own in some batch lane.
function _lapack_has_shadow(A::Annotation, N)
    for b in 1:N
        _lapack_shadow(A, b, N) === nothing || return true
    end
    return false
end

# The leading square block of A, which potri! reads and writes, as a new matrix.
_potri_block(A::AbstractMatrix) = A[:, 1:size(A, 1)]

# The full Hermitian matrix of which the leading square block of M holds the uplo triangle.
function _potri_hermitian(uplo::AbstractChar, M::AbstractMatrix)
    n = size(M, 1)
    return Matrix(Hermitian(view(M, :, 1:n), uplo == 'L' ? :L : :U))
end

# The lower triangular matrix, with a real diagonal, that the uplo triangle of dA holds in
# the coordinates of F: the triangle itself for 'L', its adjoint for 'U'.
function _potri_lower(uplo::AbstractChar, dA::AbstractMatrix{T}) where {T}
    n = size(dA, 1)
    M = zeros(T, n, n)
    @inbounds for j in 1:n
        M[j, j] = real(dA[j, j])
        for i in (j + 1):n
            M[i, j] = uplo == 'L' ? dA[i, j] : conj(dA[j, i])
        end
    end
    return M
end

# Write the lower triangle of G, in the coordinates of F, into the uplo triangle of dA, with
# a real diagonal. The inverse of `_potri_lower`.
function _potri_store_lower!(uplo::AbstractChar, dA::AbstractMatrix, G::AbstractMatrix)
    n = size(dA, 1)
    @inbounds for j in 1:n
        dA[j, j] = real(G[j, j])
        for i in (j + 1):n
            if uplo == 'L'
                dA[i, j] = G[i, j]
            else
                dA[j, i] = conj(G[i, j])
            end
        end
    end
    return dA
end

# Replace the tangent of F in the stored triangle of dA with that of X, for the full
# inverse X and the lower triangular factor F.
function _potri_tangent!(uplo::AbstractChar, F::AbstractMatrix, X::Matrix, dA::AbstractMatrix)
    W = X * _potri_lower(uplo, dA)
    rdiv!(W, F)
    return _potri_store_lower!(uplo, dA, -(W + W'))
end

# Replace the adjoint of X in the stored triangle of dA with that of F.
function _potri_adjoint!(uplo::AbstractChar, F::AbstractMatrix, X::Matrix, dA::AbstractMatrix)
    X̄ = _potri_lower(uplo, dA)
    G = X * (X̄ + X̄')
    rdiv!(G, F')
    return _potri_store_lower!(uplo, dA, rmul!(G, -1))
end

# f(uplo, F, X, dA) for the factor that the uplo triangle of M stores, as a lower triangular
# matrix F. Each branch calls f with a concrete type.
function _potri_with_factor(f::Fn, uplo::AbstractChar, M::Matrix, X::Matrix, dA) where {Fn}
    if uplo == 'L'
        return f(uplo, LowerTriangular(M), X, dA)
    else
        return f(uplo, UpperTriangular(M)', X, dA)
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.potri!)},
        ::Type{RT},
        uplo::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
    ) where {RT, T <: LinearAlgebra.BlasFloat}
    N = EnzymeRules.width(config)
    # potri! overwrites the factor, which the tangent needs.
    factor = _lapack_has_shadow(A, N) ? _potri_block(A.val) : nothing
    X = func.val(uplo.val, A.val)
    if factor !== nothing
        Xfull = _potri_hermitian(uplo.val, X)
        for b in 1:N
            dA = _lapack_shadow(A, b, N)
            dA === nothing || _potri_with_factor(_potri_tangent!, uplo.val, factor, Xfull, dA)
        end
    end
    return _lapack_inplace_forward_return(config, X, A)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.potri!)},
        ::Type{RT},
        uplo::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
    ) where {RT, T <: LinearAlgebra.BlasFloat}
    N = EnzymeRules.width(config)
    active = _lapack_has_shadow(A, N)
    # The adjoint needs the factor, which potri! overwrites, and X, which A holds unless a
    # later write overwrites it.
    factor = active ? _potri_block(A.val) : nothing
    result = func.val(uplo.val, A.val)
    X = active && EnzymeRules.overwritten(config)[3] ? _potri_block(result) : nothing
    primal = EnzymeRules.needs_primal(config) ? result : nothing
    shadow = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif A isa Const
        N == 1 ? result : ntuple(Returns(result), Val(N))
    else
        A.dval
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, (factor, X))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.potri!)},
        ::Type{RT},
        tape,
        uplo::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
    ) where {RT, T <: LinearAlgebra.BlasFloat}
    factor, X = tape
    factor === nothing && return (nothing, nothing)
    N = EnzymeRules.width(config)
    Xfull = _potri_hermitian(uplo.val, X === nothing ? A.val : X)
    for b in 1:N
        dA = _lapack_shadow(A, b, N)
        dA === nothing || _potri_with_factor(_potri_adjoint!, uplo.val, factor, Xfull, dA)
    end
    return (nothing, nothing)
end

# Rows of column j with a tangent. A unit diagonal has no tangent.
@inline function _trtrs_rows(uplo, diag, n, j)
    k = diag == 'U' ? 1 : 0
    return uplo == 'L' ? ((j + k):n) : (1:(j - k))
end

# The rows and columns of a block on the diagonal, of which only a triangle is used.
const _TRTRS_BLOCK = 16

# Once the triangles of all blocks of s rows and columns are done, that of a block of
# 2s lacks only one rectangle of s×s. Doubling s covers the rest in few large products.
function _trtrs_offdiag!(f!::F, dA, uplo, args::Vararg{Any, N}) where {F, N}
    n = size(dA, 1)
    s = _TRTRS_BLOCK
    while s < n
        for mid in s:(2s):(n - 1)
            before, after = (mid - s + 1):mid, (mid + 1):min(mid + s, n)
            rows, cols = uplo == 'L' ? (after, before) : (before, after)
            f!(view(dA, rows, cols), rows, cols, args...)
        end
        s *= 2
    end
    return nothing
end

# dB -= op(dA) X. Visit dA by column for both the product and its transposes.
function _trtrs_sub_op_mul!(dB, uplo, trans, diag, dA, X::AbstractVector{T}) where {T}
    n = size(dA, 1)
    @inbounds for j in 1:n
        rows = _trtrs_rows(uplo, diag, n, j)
        if trans == 'N'
            x = X[j]
            @simd for i in rows
                dB[i] -= dA[i, j] * x
            end
        else
            z = zero(T)
            @simd for i in rows
                a = dA[i, j]
                z += (trans == 'C' ? conj(a) : a) * X[i]
            end
            dB[j] -= z
        end
    end
    return dB
end

function _trtrs_tangent_block!(M, rows, cols, dB, trans, X::AbstractMatrix{T}) where {T}
    dest, src = trans == 'N' ? (rows, cols) : (cols, rows)
    LinearAlgebra.BLAS.gemm!(trans, 'N', -one(T), M, view(X, src, :), one(T), view(dB, dest, :))
    return nothing
end

# Pack only the diagonal blocks. The same triangle of the buffer stays zero throughout,
# including the diagonal for a unit triangular solve. All other blocks use dA directly.
function _trtrs_sub_op_mul!(dB, uplo, trans, diag, dA, X::AbstractMatrix{T}) where {T}
    isempty(X) && return dB
    n = size(dA, 1)
    s = _TRTRS_BLOCK
    buffer = zeros(T, s, s)
    for start in 1:s:n
        J = start:min(start + s - 1, n)
        m = length(J)
        M = view(buffer, 1:m, 1:m)
        D = view(dA, J, J)
        for j in 1:m, i in _trtrs_rows(uplo, diag, m, j)
            @inbounds M[i, j] = D[i, j]
        end
        _trtrs_tangent_block!(M, J, J, dB, trans, X)
    end
    _trtrs_offdiag!(_trtrs_tangent_block!, dA, uplo, dB, trans, X)
    return dB
end

# dA[i, j] -= G[i, j] over the part of dA that trtrs! reads.
function _trtrs_sub_used_part!(dA, uplo::AbstractChar, diag::AbstractChar, G)
    n = size(dA, 1)
    for j in 1:n
        for i in _trtrs_rows(uplo, diag, n, j)
            @inbounds dA[i, j] -= G[i, j]
        end
    end
    return dA
end

# dA -= P Qᵀ over the part of dA that trtrs! reads, for two vectors or two matrices P and Q.
# Neither method makes the n×n matrix P Qᵀ.
function _trtrs_sub_product!(dA, uplo::AbstractChar, diag::AbstractChar, P::AbstractVector, Q::AbstractVector)
    n = size(dA, 1)
    @inbounds for j in 1:n
        q = Q[j]
        @simd for i in _trtrs_rows(uplo, diag, n, j)
            dA[i, j] -= P[i] * q
        end
    end
    return dA
end

function _trtrs_adjoint_block!(M, rows, cols, P::AbstractMatrix{T}, Q) where {T}
    LinearAlgebra.BLAS.gemm!('N', 'T', -one(T), view(P, rows, :), view(Q, cols, :), one(T), M)
    return nothing
end

# For matrices, gemm! is much faster than a loop, but it updates whole rectangles. So form the
# product of each block on the diagonal in a small buffer and subtract its triangle.
function _trtrs_sub_product!(
        dA, uplo::AbstractChar, diag::AbstractChar, P::AbstractMatrix{T}, Q::AbstractMatrix{T}
    ) where {T}
    n = size(dA, 1)
    s = _TRTRS_BLOCK
    buffer = Matrix{T}(undef, min(n, s), min(n, s))
    for start in 1:s:n
        J = start:min(start + s - 1, n)
        G = view(buffer, 1:length(J), 1:length(J))
        LinearAlgebra.BLAS.gemm!('N', 'T', one(T), view(P, J, :), view(Q, J, :), zero(T), G)
        _trtrs_sub_used_part!(view(dA, J, J), uplo, diag, G)
    end
    _trtrs_offdiag!(_trtrs_adjoint_block!, dA, uplo, P, Q)
    return dA
end

# Tangent of X = op(A) \ B, into dB: dX = op(A) \ (dB - op(dA) X).
function _trtrs_tangent!(uplo, trans, diag, A, dA, X, dB)
    if dA !== nothing
        _trtrs_sub_op_mul!(dB, uplo, trans, diag, dA, X)
    end
    LinearAlgebra.LAPACK.trtrs!(uplo, trans, diag, A, dB)
    return dB
end

# Adjoint of X = op(A) \ B for real A, given dB = the adjoint of X. The adjoint of B is
# Z = op(A)ᵀ \ dB, solved in place in dB, and dA decreases by Z Xᵀ (trans 'N') or X Zᵀ.
function _trtrs_adjoint!(uplo, trans, diag, A, dA, X, dB)
    LinearAlgebra.LAPACK.trtrs!(uplo, trans == 'N' ? 'T' : 'N', diag, A, dB)
    if dA !== nothing
        if trans == 'N'
            _trtrs_sub_product!(dA, uplo, diag, dB, X)
        else
            _trtrs_sub_product!(dA, uplo, diag, X, dB)
        end
    end
    return dB
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.trtrs!)},
        RT::Type{<:Union{Const, Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed}},
        uplo::Const{<:AbstractChar},
        trans::Const{<:AbstractChar},
        diag::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
        B::Annotation{<:AbstractVecOrMat{T}},
    ) where {T <: LinearAlgebra.BlasFloat}
    N = EnzymeRules.width(config)
    X = func.val(uplo.val, trans.val, diag.val, A.val, B.val)
    for b in 1:N
        dB = _lapack_shadow(B, b, N)
        if dB !== nothing
            _trtrs_tangent!(uplo.val, trans.val, diag.val, A.val, _lapack_shadow(A, b, N), X, dB)
        end
    end
    return _lapack_inplace_forward_return(config, X, B)
end

# Reverse mode is for real matrices only: complex trtrs keeps its previous handling.
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.trtrs!)},
        ::Type{RT},
        uplo::Const{<:AbstractChar},
        trans::Const{<:AbstractChar},
        diag::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
        B::Annotation{<:AbstractVecOrMat{T}},
    ) where {RT, T <: LinearAlgebra.BlasReal}
    X = func.val(uplo.val, trans.val, diag.val, A.val, B.val)
    # The adjoint solves with A, and the adjoint of A also needs X.
    cache_A = !(B isa Const) && EnzymeRules.overwritten(config)[5] ? copy(A.val) : nothing
    cache_X = !(B isa Const) && !(A isa Const) && EnzymeRules.overwritten(config)[6] ? copy(X) : nothing
    primal = EnzymeRules.needs_primal(config) ? X : nothing
    shadow = EnzymeRules.needs_shadow(config) ? B.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (cache_A, cache_X))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.LAPACK.trtrs!)},
        ::Type{RT},
        cache,
        uplo::Const{<:AbstractChar},
        trans::Const{<:AbstractChar},
        diag::Const{<:AbstractChar},
        A::Annotation{<:AbstractMatrix{T}},
        B::Annotation{<:AbstractVecOrMat{T}},
    ) where {RT, T <: LinearAlgebra.BlasReal}
    cache_A, cache_X = cache
    Aval = cache_A === nothing ? A.val : cache_A
    X = cache_X === nothing ? B.val : cache_X
    N = EnzymeRules.width(config)
    for b in 1:N
        dB = _lapack_shadow(B, b, N)
        if dB !== nothing
            _trtrs_adjoint!(uplo.val, trans.val, diag.val, Aval, _lapack_shadow(A, b, N), X, dB)
        end
    end
    return (nothing, nothing, nothing, nothing, nothing)
end

# LAPACK routines that overwrite C with op(Q) C (side 'L') or C op(Q) (side 'R'), where Q
# is a unitary matrix stored as Householder reflectors and trans chooses op(Q) as Q ('N'),
# Qᵀ ('T', real) or Qᴴ ('C', complex). `lmul!` and `rmul!` call them for the Q of every
# BLAS-typed factorization, and so do `*` and `Matrix` through them: `gemqrt!` for
# `qr(A).Q` (QRCompactWYQ), `ormqr!` for `qr(A, ColumnNorm()).Q` (QRPackedQ), `ormlq!` for
# `lq(A).Q`, and `ormhr!` and `ormtr!` for `hessenberg(A).Q`. Enzyme had no derivative for
# any of them. With Q held constant the product is linear in C: the tangent of C is op(Q)
# times the tangent of C, and the adjoint of C is op(Q)ᴴ times the adjoint of C, so these
# rules call the routine itself on each shadow, with trans flipped in reverse mode.
# Differentiating a rule again (forward over reverse) therefore reaches these rules.
#
# Each entry is a routine and its arguments before the two arrays that store Q, as
# (name, annotation type) pairs; every routine's last argument is C.
const _HOUSEHOLDER_MULTIPLIES = (
    (:gemqrt!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormqr!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormlq!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormql!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormrq!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormrz!, ((:side, AbstractChar), (:trans, AbstractChar))),
    (:ormhr!, ((:side, AbstractChar), (:trans, AbstractChar), (:ilo, Integer), (:ihi, Integer))),
    (:ormtr!, ((:side, AbstractChar), (:uplo, AbstractChar), (:trans, AbstractChar))),
)

# The trans of op(Q)ᴴ.
_householder_adjoint_trans(::Type{<:Real}, trans::AbstractChar) = trans == 'N' ? 'T' : 'N'
_householder_adjoint_trans(::Type{<:Complex}, trans::AbstractChar) = trans == 'N' ? 'C' : 'N'

# The routine's arguments before the arrays that store Q, with trans flipped.
_householder_adjoint_flags(::typeof(LinearAlgebra.LAPACK.ormtr!), ::Type{T}, flags) where {T} =
    (flags[1], flags[2], _householder_adjoint_trans(T, flags[3]))
_householder_adjoint_flags(::Any, ::Type{T}, flags) where {T} =
    (flags[1], _householder_adjoint_trans(T, flags[2]), Base.tail(Base.tail(flags))...)

# Whether a stored array has a derivative these rules would have to handle: in some batch
# lane, a shadow of its own (not the array itself), which in Forward mode must also be
# nonzero, since a zero tangent of the reflectors contributes nothing to the tangent of C.
# Nested modes produce such zero tangents: an outer Forward pass over a Reverse pass reads
# constant reflectors back from the inner pass's tape, which it cannot prove inactive.
_householder_carries_derivative(::Const, N, forward::Bool) = false
function _householder_carries_derivative(A::Annotation, N, forward::Bool)
    for b in 1:N
        dA = _lapack_shadow(A, b, N)
        dA === nothing || (forward && iszero(dA)) || return true
    end
    return false
end

# The rules differentiate with respect to C only. A derivative with respect to the stored
# reflectors needs the derivative of the Householder product itself, which these rules do
# not compute, so refuse rather than drop it.
function _householder_refuse_factor_derivative(f, N, A, τ, forward::Bool)
    if _householder_carries_derivative(A, N, forward) ||
            _householder_carries_derivative(τ, N, forward)
        throw(
            ArgumentError(
                "Enzyme differentiates LinearAlgebra.LAPACK.$(nameof(f)) with respect to C only, " *
                    "not with respect to the Householder reflectors that store Q, but they carry a " *
                    "derivative here. Pass the factorization, or its Q, as Const when no derivative " *
                    "with respect to it is needed."
            )
        )
    end
    return nothing
end

function _householder_forward(config, f, flags, A, τ, C)
    N = EnzymeRules.width(config)
    _householder_refuse_factor_derivative(f, N, A, τ, true)
    X = f(flags..., A.val, τ.val, C.val)
    for b in 1:N
        dC = _lapack_shadow(C, b, N)
        dC === nothing || f(flags..., A.val, τ.val, dC)
    end
    return _lapack_inplace_forward_return(config, X, C)
end

function _householder_augmented_primal(config, f, flags, A, τ, C)
    N = EnzymeRules.width(config)
    _householder_refuse_factor_derivative(f, N, A, τ, false)
    X = f(flags..., A.val, τ.val, C.val)
    # The adjoint multiplies by Q again. Argument 1 of `overwritten` is the function, so A
    # and τ follow the flags.
    overwritten = EnzymeRules.overwritten(config)
    k = length(flags) + 2
    cache_A = !(C isa Const) && overwritten[k] ? copy(A.val) : nothing
    cache_τ = !(C isa Const) && overwritten[k + 1] ? copy(τ.val) : nothing
    primal = EnzymeRules.needs_primal(config) ? X : nothing
    shadow = EnzymeRules.needs_shadow(config) ? C.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (cache_A, cache_τ))
end

function _householder_reverse(config, f, flags, cache, A, τ, C)
    cache_A, cache_τ = cache
    Aval = cache_A === nothing ? A.val : cache_A
    τval = cache_τ === nothing ? τ.val : cache_τ
    adjoint_flags = _householder_adjoint_flags(f, eltype(Aval), flags)
    N = EnzymeRules.width(config)
    for b in 1:N
        dC = _lapack_shadow(C, b, N)
        dC === nothing || f(adjoint_flags..., Aval, τval, dC)
    end
    return ntuple(Returns(nothing), Val(length(flags) + 3))
end

for (name, flag_args) in _HOUSEHOLDER_MULTIPLIES
    flag_sig = [:($s::Const{<:$T}) for (s, T) in flag_args]
    flag_vals = Expr(:tuple, [:($s.val) for (s, _) in flag_args]...)
    array_sig = (
        :(A::Annotation{<:AbstractMatrix{T}}),
        :(τ::Annotation{<:AbstractVecOrMat{T}}),
        :(C::Annotation{<:AbstractVecOrMat{T}}),
    )
    func_sig = :(func::Const{typeof(LinearAlgebra.LAPACK.$name)})
    @eval begin
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfig, $func_sig,
                RT::Type{
                    <:Union{
                        Const, Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed,
                    },
                },
                $(flag_sig...), $(array_sig...),
            ) where {T <: LinearAlgebra.BlasFloat}
            return _householder_forward(config, func.val, $flag_vals, A, τ, C)
        end

        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig, $func_sig, ::Type{RT},
                $(flag_sig...), $(array_sig...),
            ) where {RT, T <: LinearAlgebra.BlasFloat}
            return _householder_augmented_primal(config, func.val, $flag_vals, A, τ, C)
        end

        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig, $func_sig, ::Type{RT}, cache,
                $(flag_sig...), $(array_sig...),
            ) where {RT, T <: LinearAlgebra.BlasFloat}
            return _householder_reverse(config, func.val, $flag_vals, cache, A, τ, C)
        end
    end
end

# SparseArrays' `mul!(C, A, B, α, β)` for a sparse `A` writes only the elements of `C`, so a
# later call of it does not make this rule copy a `Const` `A` (`rule_primal_writes`).
const SparseMulSignature = Tuple{
    typeof(LinearAlgebra.mul!), Array, SparseArrays.SparseMatrixCSCUnion, StridedVecOrMat,
    Number, Number,
}
Compiler.rule_primal_writes(::Type{<:SparseMulSignature}) = (2,)
Compiler.rule_returns_destination(::Type{<:SparseMulSignature}) = true

# With runtime activity, the primal itself in place of a shadow marks a constant
# in that direction. Returning it is safe only when the product is constant too.
function _check_sparse_mul_shadow(config, C, A, B, α, β)
    missing_return = C isa Const && EnzymeRules.needs_shadow(config)
    for i in 1:EnzymeRules.width(config)
        _active_shadow(config, C, i) === nothing || continue
        constant_product = α isa Const && β isa Const &&
            _active_shadow(config, A, i) === nothing && _active_shadow(config, B, i) === nothing
        constant_product && !missing_return && continue
        msg = Compiler.CONSTANT_STORAGE_HEADLINE * "\n\n" *
            "The product of `mul!(C, A, B, α, β)` needs a derivative in a direction where the destination `C` is constant. " *
            "Pass the argument holding `C` as `Duplicated(x, make_zero(x))` or allocate `C` inside the differentiated call."
        throw(Compiler.EnzymeRuntimeActivityError(msg, nothing, nothing))
    end
    return nothing
end

function Compiler.augmented_primal_with_read(
        config::EnzymeRules.RevConfig, func::Const{typeof(LinearAlgebra.mul!)}, ::Type{RT}, C, A, B, α, β,
    ) where {RT}
    _check_sparse_mul_shadow(config, C, A, B, α, β)
    return EnzymeRules.augmented_primal(config, func, RT, C, A, B, α, β)
end

@inline function _scale_slope_lane(args, i)
    config, C, scale, value = args
    dC = _active_shadow(config, C, i)
    dC === nothing && return zero(scale)
    return _project(typeof(scale), conj(LinearAlgebra.dot(dC, value)))
end

@inline function _scale_slope(config, C, scale, value)
    scale isa Const && return nothing
    args = (config, C, scale.val, value)
    N = EnzymeRules.width(config)
    return N == 1 ? _scale_slope_lane(args, 1) : ntuple(Base.Fix1(_scale_slope_lane, args), Val(N))
end

@inline function _any_active(config, x::Annotation)
    x isa Const && return false
    EnzymeRules.runtime_activity(config) || return true
    N = EnzymeRules.width(config)
    N == 1 && return x.dval !== x.val
    for i in 1:N
        x.dval[i] !== x.val && return true
    end
    return false
end

struct _SparseMulTape{TC, TA, TB, Tα}
    C::TC
    A::TA
    B::TB
    α::Tα
end

@inline _is_array_backed(::Type{<:Array}) = true
@inline _is_array_backed(::Type{<:SubArray{<:Any, <:Any, P}}) where {P} = _is_array_backed(P)
@inline _is_array_backed(::Type{<:Base.ReshapedArray{<:Any, <:Any, P}}) where {P} =
    _is_array_backed(P)
@inline _is_array_backed(::Type{<:Base.ReinterpretArray{<:Any, <:Any, <:Any, P}}) where {P} =
    _is_array_backed(P)
@inline _is_array_backed(::Type) = false

const _SparseMatrixCSCAdjTrans = Union{
    Adjoint{<:Any, <:SparseArrays.SparseMatrixCSCUnion},
    Transpose{<:Any, <:SparseArrays.SparseMatrixCSCUnion},
}
const _SparseMatrixCSCOrAdjTrans = Union{
    SparseArrays.SparseMatrixCSCUnion,
    _SparseMatrixCSCAdjTrans,
}

@inline _sparse_copy(A::SparseArrays.SparseMatrixCSCUnion) = copy(A)
@inline _sparse_copy(A::Adjoint{<:Any, <:SparseArrays.SparseMatrixCSCUnion}) =
    Adjoint(copy(parent(A)))
@inline _sparse_copy(A::Transpose{<:Any, <:SparseArrays.SparseMatrixCSCUnion}) =
    Transpose(copy(parent(A)))

@inline _sparse_mul_copy_type(::Type{T}) where {T <: Array} = T
@inline _sparse_mul_copy_type(::Type{T}) where {T <: StridedArray} =
    _is_array_backed(T) ? Array{eltype(T), ndims(T)} : Any
@inline _sparse_mul_copy_type(::Type{T}) where {T <: SparseArrays.SparseMatrixCSC} = T
@inline function _sparse_mul_copy_type(
        ::Type{SubArray{Tv, 2, P, I, L}}
    ) where {Tv, P <: SparseArrays.AbstractSparseMatrixCSC, I, L}
    return _sparse_mul_copy_type(P)
end
@inline function _sparse_mul_copy_type(
        ::Type{Adjoint{T, P}}
    ) where {T, P <: SparseArrays.SparseMatrixCSCUnion}
    CP = _sparse_mul_copy_type(P)
    return CP === Any ? Any : Adjoint{T, CP}
end
@inline function _sparse_mul_copy_type(
        ::Type{Transpose{T, P}}
    ) where {T, P <: SparseArrays.SparseMatrixCSCUnion}
    CP = _sparse_mul_copy_type(P)
    return CP === Any ? Any : Transpose{T, CP}
end
@inline _sparse_mul_copy_type(::Type) = Any

@inline function _sparse_mul_prod_type(::Type{AT}, ::Type{BT}) where {AT, BT}
    TA = eltype(AT)
    TB = eltype(BT)
    if _is_array_backed(BT) && isconcretetype(TA) && isconcretetype(TB) &&
            TA <: Number && TB <: Number
        a0 = zero(TA) * zero(TB)
        return Array{typeof(a0 + a0), ndims(BT)}
    end
    return Any
end

@inline function _mul_return_shadow(config, C::Annotation)
    C isa Const || return C.dval
    N = EnzymeRules.width(config)
    rta = EnzymeRules.runtime_activity(config)
    if N == 1
        return rta ? C.val : Enzyme.make_zero(C.val)
    else
        return ntuple(Val(N)) do _
            Base.@_inline_meta
            rta ? C.val : Enzyme.make_zero(C.val)
        end
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.mul!)},
        ::Type{RT},
        C::Annotation{CT},
        A::Annotation{AT},
        B::Annotation{BT},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) where {RT, CT <: StridedVecOrMat, AT <: _SparseMatrixCSCOrAdjTrans, BT <: StridedVecOrMat}
    EnzymeRules.needs_shadow(config) && _check_sparse_mul_shadow(config, C, A, B, α, β)
    any_C = _any_active(config, C)
    any_A = _any_active(config, A)
    any_B = _any_active(config, B)
    α_active = !isa(α, Const)
    β_active = !isa(β, Const)

    cache_C = (any_C && β_active) ? copy(C.val) : nothing
    # Always need to do forward pass otherwise primal may not be correct
    func.val(C.val, A.val, B.val, α.val, β.val)

    primal = EnzymeRules.needs_primal(config) ? C.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? _mul_return_shadow(config, C) : nothing

    # Cache A / B whenever needed by the reverse pass: `overwritten(config)` only tracks
    # the top-level LLVM argument pointer, not mutations to `SparseMatrixCSC.nzval` or an
    # `Array`'s underlying `GenericMemory` (see #3725, #3955).
    # When B is active we already cache A for dB, so fuse dα with dB instead of running an
    # extra `A * B` forward matvec.
    # For a direct CSC matrix the fork checks writes through its storage.
    # A wrapper may hide a write to its parent, so keep the copy there.
    save_A = EnzymeRules.overwritten(config)[3] || A.val isa _SparseMatrixCSCAdjTrans
    cache_A = (any_C && any_B && save_A) ? _sparse_copy(A.val) : nothing
    cache_B = (any_C && (any_A || (α_active && any_B))) ? copy(B.val) : nothing
    cache_α = (any_C && α_active && !any_B) ? A.val * B.val : nothing

    tape = if EnzymeRules.runtime_activity(config)
        C_may = !isa(C, Const)
        A_may = !isa(A, Const)
        B_may = !isa(B, Const)
        TC = (C_may && β_active) ? Union{Nothing, _sparse_mul_copy_type(CT)} : Nothing
        TA = (C_may && B_may) ? Union{Nothing, _sparse_mul_copy_type(AT)} : Nothing
        TB = (C_may && (A_may || (α_active && B_may))) ?
            Union{Nothing, _sparse_mul_copy_type(BT)} : Nothing
        Tα = (C_may && α_active) ? Union{Nothing, _sparse_mul_prod_type(AT, BT)} : Nothing
        _SparseMulTape{TC, TA, TB, Tα}(cache_C, cache_A, cache_B, cache_α)
    else
        _SparseMulTape(cache_C, cache_A, cache_B, cache_α)
    end

    return EnzymeRules.AugmentedReturn(primal, shadow, tape)
end

# This is required to handle arguments that mix real and complex numbers
_project(::Type{<:Real}, x) = x
_project(::Type{<:Real}, x::Complex) = real(x)
_project(::Type{<:Complex}, x) = x

@noinline function _throw_sparse_mul_dim_mismatch(dA, dC, B)
    return throw(
        DimensionMismatch(
            "incompatible dimensions for sparse mul! adjoint: size(dA)=$(size(dA)), size(dC)=$(size(dC)), size(B)=$(size(B))"
        )
    )
end

@noinline function _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    return throw(
        DimensionMismatch(
            "incompatible dimensions for sparse mul! adjoint: size(A)=$(size(A)), size(dC)=$(size(dC))" *
                (dB !== nothing ? ", size(dB)=$(size(dB))" : "") *
                (B !== nothing ? ", size(B)=$(size(B))" : "")
        )
    )
end

@noinline function _throw_sparse_mul_shadow_dim_mismatch(dC, C)
    return throw(
        DimensionMismatch(
            "incompatible shadow dimensions for sparse mul!: size(dC)=$(size(dC)), size(C)=$(size(C))"
        )
    )
end

# dP[i, j] += α * (conjX ? conj(X[i, k]) : X[i, k]) * (conjY ? conj(Y[j, k]) : Y[j, k])
# for every stored entry (i, j) of dP, leaving its sparsity pattern untouched.
function _sparse_accumulate_outer_csc!(
        dP::SparseArrays.SparseMatrixCSCUnion, X, Y, α, ::Val{conjX}, ::Val{conjY},
    ) where {conjX, conjY}
    α isa Bool && !α && return nothing
    rows = SparseArrays.rowvals(dP)
    vals = SparseArrays.nonzeros(dP)
    cols = axes(dP, 2)
    isempty(cols) && return nothing
    nz = first(SparseArrays.nzrange(dP, first(cols))):last(SparseArrays.nzrange(dP, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    TA = eltype(dP)
    @inbounds for ti in axes(X, 2), j in cols
        rk = SparseArrays.nzrange(dP, j)
        isempty(rk) && continue
        Yj = conjY ? conj(Y[j, ti]) : Y[j, ti]
        αYj = α isa Bool ? Yj : α * Yj
        for k in rk
            Xik = conjX ? conj(X[rows[k], ti]) : X[rows[k], ti]
            vals[k] += _project(TA, Xik * αYj)
        end
    end
    return nothing
end

# dA[i, j] += α (dC * B')[i, j] for every stored entry (i, j) of dA, leaving its sparsity
# pattern untouched. For Adjoint(dP): dP += conj(α) * B * dC'; for Transpose(dP):
# dP += α * conj(B) * transpose(dC).
function _sparse_accumulate_outer!(dA::_SparseMatrixCSCOrAdjTrans, dC, B, α)
    if axes(dA, 1) != axes(dC, 1) || axes(dA, 2) != axes(B, 1) || axes(dC, 2) != axes(B, 2)
        _throw_sparse_mul_dim_mismatch(dA, dC, B)
    end
    if dA isa Adjoint
        _sparse_accumulate_outer_csc!(parent(dA), B, dC, conj(α), Val(false), Val(true))
    elseif dA isa Transpose
        _sparse_accumulate_outer_csc!(parent(dA), B, dC, α, Val(true), Val(false))
    else
        _sparse_accumulate_outer_csc!(dA, dC, B, α, Val(false), Val(true))
    end
    return nothing
end

# Accumulate `dB[j, ti] += _project(eltype(dB), conj(α) * (A' * dC)[j, ti])` when
# `dB !== nothing`, and return `conj(dot(dC, A * B)) = sum((A' * dC)[j, ti] * conj(B[j, ti]))`
# when `B !== nothing` (else `nothing`), in a single allocation-free pass over `A`.
function _sparse_adjoint_mul_and_dot!(
        dB::Union{Nothing, AbstractVecOrMat},
        A::SparseArrays.SparseMatrixCSCUnion,
        dC::AbstractVecOrMat,
        α::Number,
        B::Union{Nothing, AbstractVecOrMat},
    )
    if axes(A, 1) != axes(dC, 1) ||
            (dB !== nothing && (axes(dB, 1) != axes(A, 2) || axes(dB, 2) != axes(dC, 2))) ||
            (B !== nothing && (axes(B, 1) != axes(A, 2) || axes(B, 2) != axes(dC, 2)))
        _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    end
    skip_dB = dB === nothing || (α isa Bool && !α)
    a0 = conj(zero(eltype(A))) * zero(eltype(dC))
    Tcol = typeof(a0 + a0)
    acc = if B === nothing
        nothing
    else
        b0 = zero(Tcol) * conj(zero(eltype(B)))
        zero(b0 + b0)
    end
    if skip_dB && B === nothing
        return acc
    end
    cols = axes(A, 2)
    isempty(cols) && return acc
    rows = SparseArrays.rowvals(A)
    vals = SparseArrays.nonzeros(A)
    nz = first(SparseArrays.nzrange(A, first(cols))):last(SparseArrays.nzrange(A, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    αc = conj(α)
    @inbounds for ti in axes(dC, 2), j in cols
        rk = SparseArrays.nzrange(A, j)
        isempty(rk) && continue
        col_acc = zero(Tcol)
        for k in rk
            col_acc += conj(vals[k]) * dC[rows[k], ti]
        end
        if B !== nothing
            acc += col_acc * conj(B[j, ti])
        end
        if !skip_dB
            contrib = α isa Bool ? col_acc : αc * col_acc
            dB[j, ti] += _project(eltype(dB), contrib)
        end
    end
    return acc
end

function _sparse_adjoint_mul_and_dot!(
        dB::Union{Nothing, AbstractVecOrMat},
        A::_SparseMatrixCSCAdjTrans,
        dC::AbstractVecOrMat,
        α::Number,
        B::Union{Nothing, AbstractVecOrMat},
    )
    if axes(A, 1) != axes(dC, 1) ||
            (dB !== nothing && (axes(dB, 1) != axes(A, 2) || axes(dB, 2) != axes(dC, 2))) ||
            (B !== nothing && (axes(B, 1) != axes(A, 2) || axes(B, 2) != axes(dC, 2)))
        _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    end
    skip_dB = dB === nothing || (α isa Bool && !α)
    P = parent(A)
    is_adj = A isa Adjoint
    v0 = is_adj ? zero(eltype(P)) : conj(zero(eltype(P)))
    Tcol = if B === nothing
        Union{}
    else
        b0 = v0 * conj(zero(eltype(B)))
        typeof(b0 + b0)
    end
    acc = if B === nothing
        nothing
    else
        a0 = zero(eltype(dC)) * zero(Tcol)
        zero(a0 + a0)
    end
    if skip_dB && B === nothing
        return acc
    end
    cols = axes(P, 2)
    isempty(cols) && return acc
    rows = SparseArrays.rowvals(P)
    vals = SparseArrays.nonzeros(P)
    nz = first(SparseArrays.nzrange(P, first(cols))):last(SparseArrays.nzrange(P, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    αc = conj(α)
    @inbounds for ti in axes(dC, 2), j in cols
        rk = SparseArrays.nzrange(P, j)
        isempty(rk) && continue
        dCj = dC[j, ti]
        αdC = α isa Bool ? dCj : αc * dCj
        col_acc = B === nothing ? nothing : zero(Tcol)
        for k in rk
            r = rows[k]
            v = is_adj ? vals[k] : conj(vals[k])
            if B !== nothing
                col_acc += v * conj(B[r, ti])
            end
            if !skip_dB
                dB[r, ti] += _project(eltype(dB), αdC * v)
            end
        end
        if B !== nothing
            acc += dCj * col_acc
        end
    end
    return acc
end

@inline function _sparse_mul_reverse_lane!(
        config,
        C::Annotation,
        A::Annotation,
        B::Annotation,
        α::Annotation,
        β::Annotation,
        Cval,
        Aval,
        Bval,
        cache_α,
        i::Int,
    )
    Rα = α isa Const ? Nothing : typeof(α.val)
    Rβ = β isa Const ? Nothing : typeof(β.val)
    dC = _active_shadow(config, C, i)
    if dC === nothing
        return (
            α isa Const ? nothing : zero(α.val),
            β isa Const ? nothing : zero(β.val),
        )::Tuple{Rα, Rβ}
    end
    # Compute dβ before scaling dC below.
    dβ_i = if β isa Const
        nothing
    elseif Cval !== nothing
        convert(Rβ, _project(Rβ, conj(LinearAlgebra.dot(dC, Cval))))
    else
        zero(β.val)
    end
    dA = _active_shadow(config, A, i)
    if dA !== nothing && Bval !== nothing
        # dA .+= α' * dC * B' on the stored entries of dA so its sparsity pattern is preserved.
        _sparse_accumulate_outer!(dA, dC, Bval, conj(α.val))
    end
    dB = _active_shadow(config, B, i)
    dα_i = if !(α isa Const)
        raw_dα = if cache_α !== nothing
            # `cache_α` is only populated when `!any_B`, so `dB === nothing` here.
            conj(LinearAlgebra.dot(dC, cache_α))
        elseif Aval !== nothing && Bval !== nothing
            _sparse_adjoint_mul_and_dot!(dB, Aval, dC, α.val, Bval)
        else
            zero(α.val)
        end
        convert(Rα, _project(Rα, raw_dα))
    else
        if dB !== nothing && Aval !== nothing
            _sparse_adjoint_mul_and_dot!(dB, Aval, dC, α.val, nothing)
        end
        nothing
    end
    if !(β.val isa Bool && β.val)
        dC .*= _project(eltype(dC), conj(β.val))
    end
    return (dα_i, dβ_i)::Tuple{Rα, Rβ}
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(LinearAlgebra.mul!)},
        ::Type{RT},
        tape::_SparseMulTape,
        C::Annotation{<:StridedVecOrMat},
        A::Annotation{<:_SparseMatrixCSCOrAdjTrans},
        B::Annotation{<:StridedVecOrMat},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) where {RT}
    N = EnzymeRules.width(config)
    if N == 1
        dα, dβ = _sparse_mul_reverse_lane!(
            config, C, A, B, α, β, tape.C, something(tape.A, A.val), tape.B, tape.α, 1
        )
    else
        res = ntuple(Val(N)) do i
            Base.@_inline_meta
            _sparse_mul_reverse_lane!(
                config, C, A, B, α, β, tape.C, something(tape.A, A.val), tape.B, tape.α, i
            )
        end
        dα = α isa Const ? nothing : map(first, res)
        dβ = β isa Const ? nothing : map(last, res)
    end

    return (nothing, nothing, nothing, dα, dβ)
end

# Scalar tangent in batch lane `i`, or `nothing` if inactive. Unlike `_active_shadow`,
# bitstype scalars compare equal by value (`1.0 === 1.0`), so `dx === x.val` only signals
# runtime inactivity for non-bitstype numbers such as `BigFloat` or `Complex{BigFloat}`.
@inline function _scalar_shadow(config, x::Annotation{T}, i) where {T <: Number}
    x isa Const && return nothing
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return !isbitstype(T) && EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

@inline function _sparse_mul_forward_lane!(
        config,
        C::Annotation,
        A::Annotation,
        B::Annotation,
        α::Annotation,
        β::Annotation,
        i::Int,
    )
    dC = _active_shadow(config, C, i)
    dC === nothing && return nothing
    dA = _active_shadow(config, A, i)
    dB = _active_shadow(config, B, i)
    dα = _scalar_shadow(config, α, i)
    dβ = _scalar_shadow(config, β, i)

    αval = α.val
    βval = β.val
    α_is_false = αval isa Bool && !αval
    have_dA = dA !== nothing && !α_is_false
    have_dB = dB !== nothing && !α_is_false
    have_dα = dα !== nothing

    # Compute dC = β * dC₀ + dβ * C₀ + dα * A * B + α * dA * B + α * A * dB
    # while C.val still holds C₀. Fold the β scaling into the first sparse mul! when possible.
    if have_dB
        LinearAlgebra.mul!(dC, A.val, dB, αval, βval)
    elseif have_dA
        LinearAlgebra.mul!(dC, dA, B.val, αval, βval)
        have_dA = false
    elseif have_dα
        LinearAlgebra.mul!(dC, A.val, B.val, dα, βval)
        have_dα = false
    else
        if axes(dC) != axes(C.val)
            _throw_sparse_mul_shadow_dim_mismatch(dC, C.val)
        end
        if iszero(βval)
            fill!(dC, zero(eltype(dC)))
        elseif !(βval isa Bool)
            dC .*= βval
        end
    end

    if dβ !== nothing
        dC .+= dβ .* C.val
    end
    if have_dA
        LinearAlgebra.mul!(dC, dA, B.val, αval, true)
    end
    if have_dα
        LinearAlgebra.mul!(dC, A.val, B.val, dα, true)
    end
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(LinearAlgebra.mul!)},
        ::Type{RT},
        C::Annotation{CT},
        A::Annotation{AT},
        B::Annotation{BT},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) where {RT, CT <: StridedVecOrMat, AT <: _SparseMatrixCSCOrAdjTrans, BT <: StridedVecOrMat}
    N = EnzymeRules.width(config)
    if !(C isa Const)
        for i in 1:N
            _sparse_mul_forward_lane!(config, C, A, B, α, β, i)
        end
    end
    func.val(C.val, A.val, B.val, α.val, β.val)

    if EnzymeRules.needs_shadow(config)
        dC = _mul_return_shadow(config, C)
        if EnzymeRules.needs_primal(config)
            return N == 1 ? Duplicated(C.val, dC) : BatchDuplicated(C.val, dC)
        else
            return dC
        end
    elseif EnzymeRules.needs_primal(config)
        return C.val
    else
        return nothing
    end
end

# The slope of a scale that is exactly 0, 1 or -1, where LinearAlgebra leaves the scale out of the
# computation (src/compiler/scale_slopes.jl).
import .Compiler.Interpreter:
    add_slope!, constant_scale, has_no_slope, is_left_out, is_sum_left_out, product_direction, saved_direction

EnzymeRules.inactive(::typeof(is_left_out), args...) = nothing
EnzymeRules.inactive(::typeof(is_sum_left_out), args...) = nothing
EnzymeRules.inactive(::typeof(constant_scale), args...) = nothing
EnzymeRules.inactive(::typeof(product_direction), args...) = nothing
EnzymeRules.inactive(::typeof(saved_direction), args...) = nothing

# Enzyme calls these only for a scale with a derivative. The answer itself has none.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(has_no_slope)}, ::Type{<:Const}, s::Annotation,
    )
    return EnzymeRules.needs_primal(config) ? s isa Const && has_no_slope(s.val) : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(has_no_slope)}, ::Type{<:Const}, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? s isa Const && has_no_slope(s.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(has_no_slope)}, ::Type{<:Const}, ::Nothing, s::Annotation,
    )
    s isa Active || return (nothing,)
    none = zero(s.val)
    return (EnzymeRules.width(config) == 1 ? none : ntuple(Returns(none), Val(EnzymeRules.width(config))),)
end

# `C` changes by `direction` per unit of `s`, which its value does not show. The call writes nothing
# but the shadow of `C`.
Compiler.rule_primal_writes(::Type{<:Tuple{typeof(add_slope!), Array, Any, Any}}) = (2,)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(add_slope!)}, ::Type{<:Const},
        C::Annotation, s::Annotation, direction::Annotation,
    )
    s isa Const && return nothing
    for i in 1:EnzymeRules.width(config)
        dC = _active_shadow(config, C, i)
        dC === nothing && continue
        ds = EnzymeRules.width(config) == 1 ? s.dval : s.dval[i]
        LinearAlgebra.axpy!(ds, direction.val, dC)
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfig, ::Const{typeof(add_slope!)}, ::Type{<:Const},
        C::Annotation, s::Annotation, direction::Annotation,
    )
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(add_slope!)}, ::Type{<:Const}, ::Nothing,
        C::Annotation, s::Annotation, direction::Annotation,
    )
    return (nothing, _scale_slope(config, C, s, direction.val), nothing)
end

# Whether `mul!(C, A', A, α, β)` may compute one triangle of `C` and copy it over the other, which needs the
# old `C` to be symmetric (src/compiler/symmetric_outputs.jl). Enzyme calls these only for a `C` with a
# derivative, whose entries each need their own.
import .Compiler.Interpreter: copy_upper_triangle!, had_symmetry, is_constant_hermitian, is_constant_symmetric

EnzymeRules.inactive(::typeof(had_symmetry), args...) = nothing

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{<:Union{typeof(is_constant_symmetric), typeof(is_constant_hermitian)}},
        ::Type{<:Const}, C::Annotation,
    )
    return EnzymeRules.needs_primal(config) ? false : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{<:Union{typeof(is_constant_symmetric), typeof(is_constant_hermitian)}},
        ::Type{<:Const}, C::Annotation,
    )
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? false : nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{<:Union{typeof(is_constant_symmetric), typeof(is_constant_hermitian)}},
        ::Type{<:Const}, ::Nothing, C::Annotation,
    )
    return (nothing,)
end

# This changes the rounding of `C`, and its shadow stays as it is.
Compiler.rule_primal_writes(::Type{<:Tuple{typeof(copy_upper_triangle!), Array, Bool}}) = (2,)

function EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, func::Const{typeof(copy_upper_triangle!)}, ::Type{<:Const}, C::Annotation, hermitian::Const,
    )
    func.val(C.val, hermitian.val)
    return nothing
end

function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfig, func::Const{typeof(copy_upper_triangle!)}, ::Type{<:Const}, C::Annotation, hermitian::Const,
    )
    func.val(C.val, hermitian.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(copy_upper_triangle!)}, ::Type{<:Const}, ::Nothing, C::Annotation, ::Const,
    )
    return (nothing, nothing)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        ::Type{RT},
        A::Annotation{AT},
    ) where {RT, AT <: StridedMatrix}
    cache_A = EnzymeRules.overwritten(config)[2] ? copy(A.val) : A.val
    res = det(A.val)
    retres = EnzymeRules.needs_primal(config) ? res : nothing
    dres = if EnzymeRules.width(config) == 1 && EnzymeRules.needs_shadow(config)
        zero(res)
    elseif EnzymeRules.width(config) > 1 && EnzymeRules.needs_shadow(config)
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            zero(res)
        end
    else
        nothing
    end
    cache = (res, cache_A)
    return EnzymeRules.AugmentedReturn(retres, dres, cache)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        dret::Active,
        cache,
        A::Annotation{<:StridedMatrix},
    )
    ret, cache_A = cache
    if !isa(A, Const)
        A.dval .+= inv(cache_A)' * dot(ret, dret.val)
    end
    return (nothing,)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        ::Type{<:Const},
        cache,
        A::Annotation{<:Array},
    )
    return (nothing,)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(det)},
        ::Type{RT},
        A::Annotation{<:StridedMatrix},
    ) where {RT}
    res = det(A.val)
    dres = !isa(A, Const) ? res * sum(diag(A.val \ A.dval)) : zero(res)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(res, dres)
    elseif EnzymeRules.needs_primal(config)
        return res
    elseif EnzymeRules.needs_shadow(config)
        return dres
    else
        return nothing
    end
end

# Matrix logdet rules also apply to dense real symmetric and Hermitian wrappers. Their
# shadows are backing storage, so reverse mode must fold the reflected triangle
# into the triangle selected by uplo.
# Complex Symmetric logdet can infer a Real/Complex union return on Julia 1.12,
# which the custom-rule calling convention cannot lower.
const _LogDetMatrix = Union{
    StridedMatrix,
    Symmetric{<:Real, <:StridedMatrix},
    Hermitian{<:Any, <:StridedMatrix},
}

_logdet_reflect(::Symmetric, x) = x
_logdet_reflect(::Hermitian, x) = conj(x)
_logdet_diagonal(::Symmetric, x) = x
_logdet_diagonal(::Hermitian, x) = real(x)

function _logdet_add!(dA::StridedMatrix, seed, invA)
    for j in axes(dA, 2), i in axes(dA, 1)
        dA[i, j] += _project(eltype(dA), seed * conj(invA[j, i]))
    end
    return nothing
end

function _logdet_add!(dA::Union{Symmetric, Hermitian}, seed, invA)
    data = parent(dA)
    for j in axes(data, 2)
        data[j, j] += _project(eltype(data), _logdet_diagonal(dA, seed * conj(invA[j, j])))
        rows = dA.uplo == 'U' ? (firstindex(data, 1):(j - 1)) : ((j + 1):lastindex(data, 1))
        for i in rows
            g = seed * conj(invA[j, i])
            reflected = _logdet_reflect(dA, seed * conj(invA[i, j]))
            data[i, j] += _project(eltype(data), g + reflected)
        end
    end
    return nothing
end

struct _LogDetForward{T, A}
    primal::A
end
function (f::_LogDetForward{T})(dA) where {T}
    return dA === f.primal ? zero(T) : _project(T, tr(f.primal \ dA))
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        ::Type{RT},
        A::Annotation{AT},
    ) where {RT, AT <: _LogDetMatrix}
    res = logdet(A.val)
    # Keep the derivative itself: a wrapper can retain its identity while its
    # backing storage is overwritten between the forward and reverse passes.
    cache = !isa(A, Const) && !(RT <: Const) ? inv(A.val) : nothing
    retres = EnzymeRules.needs_primal(config) ? res : nothing
    dres = if EnzymeRules.width(config) == 1 && EnzymeRules.needs_shadow(config)
        zero(res)
    elseif EnzymeRules.width(config) > 1 && EnzymeRules.needs_shadow(config)
        ntuple(Returns(zero(res)), Val(EnzymeRules.width(config)))
    else
        nothing
    end
    return EnzymeRules.AugmentedReturn(retres, dres, cache)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        dret::Union{Active, NTuple{<:Any, Active}},
        invA,
        A::Annotation{<:_LogDetMatrix},
    )
    if !isa(A, Const)
        N = EnzymeRules.width(config)
        for b in 1:N
            dA = _lapack_shadow(A, b, N)
            dA === nothing && continue
            seed = N == 1 ? dret.val : dret[b].val
            _logdet_add!(dA, seed, invA)
        end
    end
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        ::Type{<:Const},
        cache,
        A::Annotation{<:_LogDetMatrix},
    )
    return (nothing,)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(logdet)},
        ::Type{RT},
        A::Annotation{<:_LogDetMatrix},
    ) where {RT}
    res = logdet(A.val)
    N = EnzymeRules.width(config)
    dres = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif isa(A, Const)
        N == 1 ? zero(res) : ntuple(Returns(zero(res)), Val(N))
    else
        tangent = _LogDetForward{typeof(res), typeof(A.val)}(A.val)
        N == 1 ? tangent(A.dval) : map(tangent, A.dval)
    end
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return N == 1 ? Duplicated(res, dres) : BatchDuplicated(res, dres)
    elseif EnzymeRules.needs_primal(config)
        return res
    elseif EnzymeRules.needs_shadow(config)
        return dres
    else
        return nothing
    end
end

EnzymeRules.has_readonly_rule(::typeof(logdet), ::_LogDetMatrix) = true
EnzymeRules.has_attribute_preserving_rule(::typeof(logdet), ::_LogDetMatrix) = true
EnzymeRules.has_readonly_rule(::typeof(det), ::StridedMatrix) = true
EnzymeRules.has_attribute_preserving_rule(::typeof(det), ::StridedMatrix) = true
