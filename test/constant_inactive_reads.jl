using Enzyme, Test

# A `Const` array beside active data in a tuple, a lazy broadcast or another object that a call
# Enzyme never differentiates reads.
#
# Code that fills an array from several operands first asks `Base.mightalias` whether one of
# them overlaps the destination. `mightalias` has an `inactive_noinl` rule, so the
# constant-field proof (src/compiler/constant_fields.jl) could not follow the pointer to that
# operand into it, and gave up the whole tuple. The constant array beside the operand then got a
# zero-filled copy on every call. The call only reads the tuple, so the proof now goes on.

const CIRStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

# A lazy `x[idx]`. Its `dataids` name both arrays; with Base's default method Julia removes the
# overlap check before Enzyme runs.
struct CIRGather{X, I} <: AbstractMatrix{Float64}
    x::X
    idx::I
end
Base.size(g::CIRGather) = size(g.idx)
Base.IndexStyle(::Type{<:CIRGather}) = IndexLinear()
Base.dataids(g::CIRGather) = (Base.dataids(g.x)..., Base.dataids(g.idx)...)
Base.@propagate_inbounds Base.getindex(g::CIRGather, i::Int) = g.x[g.idx[i]]

@noinline function cir_fill!(a, x)
    for i in eachindex(a, x)
        a[i] = 2 * x[i]
    end
    return nothing
end
@noinline function cir_product!(out, W, a)
    for i in eachindex(out, W, a)
        out[i] = W[i] * a[i]
    end
    return nothing
end

# The overlap check of one operand, of a tuple and of a lazy broadcast.
@noinline function cir_checked!(out, t::Tuple)
    Base.mightalias(out, t[2]) && return nothing
    return cir_product!(out, t[1], t[2])
end
@noinline function cir_checked!(out, bc::Base.Broadcast.Broadcasted)
    Base.mightalias(out, bc.args[2]) && return nothing
    return cir_product!(out, bc.args[1], bc.args[2])
end

# A function of one's own that Enzyme is told not to differentiate, and that only reads the tuple.
@noinline cir_lengths(t) = length(t[1]) == length(t[2]) && isfinite(t[1][1])
Enzyme.EnzymeRules.inactive_noinl(::typeof(cir_lengths), args...) = nothing
@noinline function cir_validated!(out, t)
    cir_lengths(t) || return nothing
    return cir_product!(out, t[1], t[2])
end

cir_index(a) = reshape(mod1.(eachindex(a) .+ 2, length(a)), :, 1)
cir_tuple!(out, W, a, J) = cir_checked!(out, (W, CIRGather(a, J)))
cir_view!(out, W, a, J) = cir_checked!(out, (W, view(a, eachindex(a))))
cir_lazy!(out, W, a, J) = cir_checked!(out, Base.broadcasted(*, W, CIRGather(a, J)))
cir_own_rule!(out, W, a, J) = cir_validated!(out, (W, a))

function cir_loss(f!::F, x, W, J, a, out) where {F}
    cir_fill!(a, x)
    f!(out, W, a, J)
    return sum(abs2, out)
end

function cir_grad!(dx, da, dout, f!::F, x, W, J, a, out) where {F}
    fill!(dx, 0)
    fill!(da, 0)
    fill!(dout, 0)
    autodiff(Reverse, Const(cir_loss), Active, Const(f!), Duplicated(x, dx), Const(W), Const(J), Duplicated(a, da), Duplicated(out, dout))
    return nothing
end

# Bytes a warm call allocates.
function cir_bytes(args::Vararg{Any, N}) where {N}
    cir_grad!(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(cir_grad!(args...)))
    end
    return best
end

@testset "Const matrix in an object an undifferentiated call reads: $f!" for (f!, index) in (
        (cir_tuple!, cir_index), (cir_view!, eachindex), (cir_lazy!, cir_index), (cir_own_rule!, eachindex),
    )
    for n in (6, 300)
        x, W, a, out = sin.(1.0:n), reshape(cos.(1.0:n), n, 1), zeros(n), zeros(n, 1)
        J = reshape(collect(index(a)), n, 1)
        W0 = copy(W)
        dx = zero(x)
        @test cir_bytes(dx, zero(a), zero(out), f!, x, W, J, a, out) == 0
        @test W == W0
        # out[i] = W[i] * 2x[J[i]]
        expected = zero(x)
        for i in 1:n
            expected[J[i]] += 8 * W[i]^2 * x[J[i]]
        end
        @test dx ≈ expected rtol = 1.0e-10
        v = cos.(1.0:n)
        dl = autodiff(Forward, Const(cir_loss), Const(f!), Duplicated(x, v), Const(W), Const(J), Duplicated(a, zero(a)), Duplicated(out, zero(out)))[1]
        @test dl ≈ sum(expected .* v) rtol = 1.0e-10
    end
end

# The array is temporary storage for differentiated values. In a tuple that is refused, as
# without the check. In an object on the heap one copy keeps the derivative.
@noinline function cir_scratch!(out, t)
    Base.mightalias(out, t[2]) && return nothing
    cir_lengths(t) || return nothing
    cir_fill!(t[1], t[2])
    return cir_product!(out, t[1], t[2])
end
@noinline cir_scratch!(out, r::Ref) = cir_scratch!(out, r[])
cir_scratch_tuple!(out, W, a, J) = cir_scratch!(out, (W, CIRGather(a, J)))
cir_scratch_object!(out, W, a, J) = cir_scratch!(out, Ref((W, CIRGather(a, J))))

@testset "Const matrix used as temporary storage" begin
    n = 6
    x, W, a, out = sin.(1.0:n), reshape(cos.(1.0:n), n, 1), zeros(n), zeros(n, 1)
    dx = zero(x)
    @test_throws CIRStorageError cir_grad!(dx, zero(a), zero(out), cir_scratch_tuple!, x, W, cir_index(a), a, out)
    cir_grad!(dx, zero(a), zero(out), cir_scratch_object!, x, W, cir_index(a), a, out)
    # out[i] = 2 * (2x[J[i]])^2
    @test dx ≈ 256 .* x .^ 3 rtol = 1.0e-10
end
