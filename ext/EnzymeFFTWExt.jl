module EnzymeFFTWExt

using Enzyme
using FFTW
import Enzyme.EnzymeRules

# A plan describes a linear transform. Its pointers and layout metadata do not
# depend differentiably on the values of the arrays used to construct it.
EnzymeRules.inactive_type(::Type{<:FFTW.cFFTWPlan}) = true
EnzymeRules.inactive(::Type{<:FFTW.cFFTWPlan}, args...) = true
EnzymeRules.inactive(::typeof(FFTW.alignment_of), args...) = true

@inline fftw_shadow(::Const, config, lane) = nothing
@inline function fftw_shadow(x::Annotation, config, lane)
    dx = x isa Union{BatchDuplicated, BatchDuplicatedNoNeed} ? x.dval[lane] : x.dval
    return EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

# Make fresh plans for the derivative arrays. They need not have the strides or
# alignment of the primal buffers, including when those buffers are views.
fftw_transform(x, dims, ::Val{FFTW.FORWARD}) = fft(x, dims)
fftw_transform(x, dims, ::Val{FFTW.BACKWARD}) = bfft(x, dims)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(FFTW.unsafe_execute!)},
        ::Type{RT},
        plan::Const{<:FFTW.cFFTWPlan{T, K}},
        x::Annotation{<:StridedArray{T}},
        y::Annotation{<:StridedArray{T}},
    ) where {RT, T, K}
    func.val(plan.val, x.val, y.val)
    for lane in 1:EnzymeRules.width(config)
        dy = fftw_shadow(y, config, lane)
        dy === nothing && continue
        dx = fftw_shadow(x, config, lane)
        if dx === nothing
            fill!(dy, zero(eltype(dy)))
        else
            copyto!(dy, fftw_transform(dx, plan.val.region, Val(K)))
        end
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(FFTW.unsafe_execute!)},
        ::Type{RT},
        plan::Const{<:FFTW.cFFTWPlan{T, K}},
        x::Annotation{<:StridedArray{T}},
        y::Annotation{<:StridedArray{T}},
    ) where {RT, T, K}
    dims = plan.val.region isa Tuple ? plan.val.region : copy(plan.val.region)
    func.val(plan.val, x.val, y.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, dims)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(FFTW.unsafe_execute!)},
        ::Type{RT},
        dims,
        plan::Const{<:FFTW.cFFTWPlan{T, K}},
        x::Annotation{<:StridedArray{T}},
        y::Annotation{<:StridedArray{T}},
    ) where {RT, T, K}
    for lane in 1:EnzymeRules.width(config)
        dy = fftw_shadow(y, config, lane)
        dy === nothing && continue
        dx = fftw_shadow(x, config, lane)
        # Read the complete seed before clearing it: an in-place plan has the
        # same shadow for both arguments. FFTW's backward transform is unscaled.
        contribution = dx === nothing ? nothing : fftw_transform(dy, dims, Val(-K))
        fill!(dy, zero(eltype(dy)))
        if dx !== nothing
            dx .+= contribution
        end
    end
    return (nothing, nothing, nothing)
end

end
