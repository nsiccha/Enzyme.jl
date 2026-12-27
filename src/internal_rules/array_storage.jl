array_storage_shadows(x::Union{Duplicated, DuplicatedNoNeed}) = (x.dval,)
array_storage_shadows(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}) = x.dval

# Earlier reverse instructions can recompute element addresses through the
# shadow vector's header. Reversing just the copy in _growend! would move
# the adjoints back and clear their destination, but leave the header pointing
# at that cleared storage. Restore both the MemoryRef and the length at each
# growth, deletion or size hint.
@static if VERSION >= v"1.11-"
    const ArrayStorageChange = Union{
        typeof(Base._growend!), typeof(Base._growbeg!), typeof(Base._growat!),
        typeof(Base._deleteend!), typeof(Base._deletebeg!), typeof(Base._deleteat!), typeof(sizehint!),
    }

    # Insertion and deletion shift the suffix by the signed width of the
    # gap. Either part may move in physical memory.
    storage_gap(::typeof(Base._growbeg!), args) = (0, Int(args[1]))
    storage_gap(::typeof(Base._growat!), args) = (Int(args[1]) - 1, Int(args[2]))
    storage_gap(::typeof(Base._deletebeg!), args) = (0, -Int(args[1]))
    storage_gap(::typeof(Base._deleteat!), args) = (Int(args[1]) - 1, -Int(args[2]))
    storage_gap(f, args) = nothing
    storage_index(arg) = arg.val

    function restore_storage_range!(before, after, offset, shift, count)
        count == 0 && return nothing
        dst = Base.memoryrefoffset(before) + offset
        src = Base.memoryrefoffset(after) + offset + shift
        if before.mem === after.mem
            # Base moved the seeds along with the elements. Move them back
            # with their new adjoints, allowing the two ranges to overlap.
            dst == src && return nothing
            Base.unsafe_copyto!(before.mem, dst, after.mem, src, count)
            # Consume only the part of the source outside the destination.
            # These slots can become visible again when undoing an earlier
            # pop! or resize!, even when this operation grew the vector.
            first = dst < src ? max(src, dst + count) : src
            for j in 0:(min(count, abs(src - dst)) - 1)
                @inbounds before.mem[first + j] = zero(eltype(before.mem))
            end
        else
            # The old Memory still holds its seeds and any contributions from
            # aliases. Add the new adjoints to them and consume the new ones.
            for j in 0:(count - 1)
                @inbounds before.mem[dst + j] += after.mem[src + j]
                @inbounds after.mem[src + j] = zero(eltype(after.mem))
            end
        end
        return nothing
    end

    function restore_array_storage_shadow(tape)
        before, dims, shadow, after, gap, inactive = tape
        inactive === true && return nothing
        if gap !== nothing
            prefix, width = gap
            restore_storage_range!(before, after, 0, 0, prefix)
            suffix = prefix - min(width, 0)
            restore_storage_range!(before, after, suffix, width, dims[1] - suffix)
        elseif before !== after
            restore_storage_range!(before, after, 0, 0, dims[1])
        end
        setfield!(shadow, :ref, before)
        setfield!(shadow, :size, dims)
        return nothing
    end

    struct ArrayStorageShadow{F, P, N, K, A}
        func::F
        primal::P
        args::N
        kwargs::K
    end

    function (r::ArrayStorageShadow{F, P, N, K, A})(shadow) where {F, P, N, K, A}
        # A constant vector is its own shadow under runtime activity. Give
        # active and inactive lanes the same tape type, even in a mixed batch.
        inactive = r.primal === nothing ? nothing : shadow === r.primal
        # Save the fields directly. A push that fits in the existing capacity
        # needs no temporary array.
        before, dims = shadow.ref, size(shadow)
        inactive === true || r.func(shadow, r.args...; r.kwargs...)
        if A
            gap = storage_gap(r.func, r.args)
            if before.mem !== shadow.ref.mem
                # The shadow's copied values belong to the old storage. Keep
                # them there and collect only new contributions in this storage.
                # Zero all of the new Memory, not only the shadow's length: it
                # was allocated uninitialized, and later growth within its
                # capacity (push!, append!, resize!) makes those slots elements
                # whose adjoints the reverse pass accumulates into.
                fill!(shadow.ref.mem, zero(eltype(shadow)))
            elseif inactive !== true && (r.func === Base._growend! || (gap !== nothing && gap[2] > 0))
                # In-place copies can leave a second copy of a seed in the
                # gap. Only the newly added slots start with zero adjoints.
                prefix, width = gap === nothing ? (dims[1], Int(r.args[1])) : gap
                for j in 1:width
                    @inbounds shadow[prefix + j] = zero(eltype(shadow))
                end
            end
            return (before, dims, shadow, shadow.ref, gap, inactive)
        end
        return nothing
    end

    function array_storage_lane(f, x, args, kwargs, rta, ::Val{A}) where {A}
        # Without runtime activity the tape needs no flag.
        primal = rta ? x : nothing
        return ArrayStorageShadow{typeof(f), typeof(primal), typeof(args), typeof(kwargs), A}(f, primal, args, kwargs)
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{F},
            ::Type{RT},
            x::Union{Duplicated{Vector{T}}, BatchDuplicated{Vector{T}}},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat, RT}
        args = map(storage_index, indices)
        value = func.val(x.val, args...; kwargs...)
        lane = array_storage_lane(func.val, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), Val(true))
        tape = map(lane, array_storage_shadows(x))
        primal = EnzymeRules.needs_primal(config) ? value : nothing
        shadow = EnzymeRules.needs_shadow(config) ? x.dval : nothing
        # _growat! can return either nothing or the new size tuple. The
        # rule's primal type must cover both branches even when one runs.
        return EnzymeRules.augmented_rule_return_type(config, RT, tape)(primal, shadow, tape)
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{F},
            dret,
            tape,
            x::Union{Duplicated{Vector{T}}, BatchDuplicated{Vector{T}}},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat}
        foreach(restore_array_storage_shadow, tape)
        return ntuple(Returns(nothing), Val(N + 1))
    end

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig,
            func::Const{F},
            ::Type{RT},
            x::Union{Duplicated{Vector{T}}, BatchDuplicated{Vector{T}}},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat, RT}
        args = map(storage_index, indices)
        value = func.val(x.val, args...; kwargs...)
        lane = array_storage_lane(func.val, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), Val(false))
        foreach(lane, array_storage_shadows(x))
        if EnzymeRules.needs_shadow(config)
            return EnzymeRules.needs_primal(config) ? EnzymeRules.forward_rule_return_type(config, RT)(value, x.dval) : x.dval
        end
        return EnzymeRules.needs_primal(config) ? value : nothing
    end
end
