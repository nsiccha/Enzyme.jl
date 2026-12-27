# Sort the values and all their shadows by the same permutation.
function sort_with_shadows!(config, xs, shadows; kwargs...)
    inds = sortperm(xs; kwargs...)
    xs .= xs[inds]
    # An inactive lane can be the primal itself. Remember this before
    # shadow_at_call wraps each array in a new header for the reverse pass.
    inactive = EnzymeRules.runtime_activity(config) ? map(Base.Fix2(===, xs), shadows) : nothing
    for (i, dx) in enumerate(shadows)
        inactive !== nothing && inactive[i] && continue
        dx .= dx[inds]
    end
    return inds, inactive
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicatedNoNeed, BatchDuplicated}},
        xs::Union{Duplicated{T}, BatchDuplicated{T}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    sort_with_shadows!(config, xs.val, array_storage_shadows(xs); kwargs...)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return xs
    elseif EnzymeRules.needs_shadow(config)
        return xs.dval
    elseif EnzymeRules.needs_primal(config)
        return xs.val
    else
        return nothing
    end
end

# Even if the result is unused, the caller can still see the sorted array.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Const},
        xs::Const{<:AbstractArray{<:AbstractFloat}};
        kwargs...,
    )
    sort!(xs.val; kwargs...)
    return EnzymeRules.needs_primal(config) ? xs.val : nothing
end

# The shadow as it was when the rule ran, for its reverse pass. Since Julia 1.11 an in-place
# resize after the call (`resize!`, `unique!`, `push!`, `deleteat!`, ...) rewrites the shadow
# `Array`'s `size` and `ref` fields too. Keep the header at this call even when a later
# operation has no rule that restores it: the derivatives flow back into its old storage.
shadow_at_call(dval::AbstractArray) = dval
@static if VERSION >= v"1.11"
    shadow_at_call(dval::Array) = Base.wrap(Array, dval.ref, size(dval))
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicatedNoNeed, BatchDuplicated}},
        xs::Union{Duplicated{T}, BatchDuplicated{T}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    shadows = array_storage_shadows(xs)
    inds, inactive = sort_with_shadows!(config, xs.val, shadows; kwargs...)
    primal = EnzymeRules.needs_primal(config) ? xs.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? xs.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (inds, map(shadow_at_call, shadows), inactive))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicatedNoNeed, BatchDuplicated}},
        tape,
        xs::Union{Duplicated{T}, BatchDuplicated{T}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    inds, shadows, inactive = tape
    for (i, dx) in enumerate(shadows)
        inactive !== nothing && inactive[i] && continue
        # Send the adjoint of each sorted element back to its original position.
        dx[inds] = copy(dx)
    end
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Const},
        xs::Const{<:AbstractArray{<:AbstractFloat}};
        kwargs...,
    )
    sort!(xs.val; kwargs...)
    primal = EnzymeRules.needs_primal(config) ? xs.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(sort!)},
        ::Type{<:Const},
        ::Nothing,
        xs::Const{<:AbstractArray{<:AbstractFloat}};
        kwargs...,
    )
    return (nothing,)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(partialsort!)},
        RT::Type{<:Union{Const, DuplicatedNoNeed, Duplicated}},
        xs::Duplicated{T},
        k::Const{<:Union{Integer, OrdinalRange}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    kv = k.val
    inds = collect(eachindex(xs.val))
    partialsortperm!(inds, xs.val, kv; kwargs...)
    xs.val .= xs.val[inds]
    xs.dval .= xs.dval[inds]

    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        if kv isa Integer
            return Duplicated(xs.val[kv], xs.dval[kv])
        else
            return Duplicated(view(xs.val, kv), view(xs.dval, kv))
        end
    elseif EnzymeRules.needs_shadow(config)
        return kv isa Integer ? xs.dval[kv] : view(xs.dval, kv)
    elseif EnzymeRules.needs_primal(config)
        return kv isa Integer ? xs.val[kv] : view(xs.val, kv)
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(partialsort!)},
        RT::Type{<:Union{Const, BatchDuplicatedNoNeed, BatchDuplicated}},
        xs::BatchDuplicated{T, N},
        k::Const{<:Union{Integer, OrdinalRange}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}, N}
    kv = k.val
    inds = collect(eachindex(xs.val))
    partialsortperm!(inds, xs.val, kv; kwargs...)
    xs.val .= xs.val[inds]
    for i in 1:N
        xs.dval[i] .= xs.dval[i][inds]
    end

    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        if kv isa Integer
            return BatchDuplicated(xs.val[kv], ntuple(i -> xs.dval[i][kv], N))
        else
            return BatchDuplicated(view(xs.val, kv), ntuple(i -> view(xs.dval[i], kv), N))
        end
    elseif EnzymeRules.needs_shadow(config)
        if kv isa Integer
            return ntuple(i -> xs.dval[i][kv], N)
        else
            return ntuple(i -> view(xs.dval[i], kv), N)
        end
    elseif EnzymeRules.needs_primal(config)
        return kv isa Integer ? xs.val[kv] : view(xs.val, kv)
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(partialsort!)},
        RT::Type{<:Union{Const, Active, DuplicatedNoNeed, Duplicated}},
        xs::Duplicated{T},
        k::Const{<:Union{Integer, OrdinalRange}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    kv = k.val
    inds = collect(eachindex(xs.val))
    partialsortperm!(inds, xs.val, kv; kwargs...)
    xs.val .= xs.val[inds]
    xs.dval .= xs.dval[inds]
    if EnzymeRules.needs_primal(config)
        primal = kv isa Integer ? xs.val[kv] : view(xs.val, kv)
    else
        primal = nothing
    end
    if RT <: Const || RT <: Active
        shadow = nothing
    else
        shadow = kv isa Integer ? xs.dval[kv] : view(xs.dval, kv)
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, (inds, shadow_at_call(xs.dval)))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(partialsort!)},
        dret::Union{Active, Type{<:Union{Const, Active, DuplicatedNoNeed, Duplicated}}},
        tape,
        xs::Duplicated{T},
        k::Const{<:Union{Integer, OrdinalRange}};
        kwargs...,
    ) where {T <: AbstractArray{<:AbstractFloat}}
    inds, dval = tape
    kv = k.val
    if dret isa Active
        if kv isa Integer
            dval[kv] += dret.val
        else
            dval[kv] .+= dret.val
        end
    end
    back_inds = sortperm(inds)
    dval .= dval[back_inds]
    return (nothing, nothing)
end
