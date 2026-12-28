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
    const ArrayStorageVector{T} = Union{Const{Vector{T}}, Duplicated{Vector{T}}, BatchDuplicated{Vector{T}}}

    # A storage operation on a Const argument can reach the rule under
    # runtime activity. Mutate the primal just once. There are no separate
    # lanes to resize or restore, and sizehint! returns the vector itself.
    array_storage_shadows(::Const) = ()
    storage_return_shadow(config, x) = x.dval
    function storage_return_shadow(config, x::Const)
        width = EnzymeRules.width(config)
        # Only runtime activity recognizes the primal as an inactive
        # shadow. Otherwise a sizehint! result stored beside active data
        # needs independent zero storage in each lane.
        runtime = EnzymeRules.runtime_activity(config)
        if width == 1
            return runtime ? x.val : zero(x.val)
        end
        values = ntuple(Returns(x.val), Val(width))
        return runtime ? values : map(zero, values)
    end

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
            # Move the final positions' adjoints back to the initial positions.
            # The source and destination may overlap.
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
            # Preserve adjoints from aliases of the old Memory.
            # Consume the adjoints in the new Memory.
            for j in 0:(count - 1)
                @inbounds before.mem[dst + j] += after.mem[src + j]
                @inbounds after.mem[src + j] = zero(eltype(after.mem))
            end
        end
        return nothing
    end

    # Undo a move inside one Memory for a shadow that moved with the primal. Every derivative then lies where its
    # number was, also one that another array left in the same Memory: add it where the number came from.
    function return_storage_range!(before, after, offset, shift, count)
        mem = before.mem
        dst = Base.memoryrefoffset(before) + offset
        src = Base.memoryrefoffset(after) + offset + shift
        dst == src && return nothing
        # The ranges may overlap. Read each source before anything is added to it.
        for k in 0:(count - 1)
            j = dst < src ? k : count - 1 - k
            moved = @inbounds mem[src + j]
            @inbounds mem[src + j] = zero(eltype(mem))
            @inbounds mem[dst + j] += moved
        end
        return nothing
    end

    function restore_array_storage_shadow(tape, final_length)
        before, dims, shadow, after, gap, inactive, together = tape
        inactive === true && return nothing
        if gap === nothing && together && before.mem === after.mem
            return_storage_range!(before, after, 0, 0, dims[1])
        elseif gap !== nothing && together && before.mem === after.mem
            prefix, width = gap
            return_storage_range!(before, after, 0, 0, prefix)
            suffix = prefix - min(width, 0)
            return_storage_range!(before, after, suffix, width, dims[1] - suffix)
        elseif gap !== nothing
            prefix, width = gap
            restore_storage_range!(before, after, 0, 0, prefix)
            suffix = prefix - min(width, 0)
            restore_storage_range!(before, after, suffix, width, dims[1] - suffix)
        elseif before !== after
            restore_storage_range!(before, after, 0, 0, dims[1])
        end
        setfield!(shadow, :ref, before)
        setfield!(shadow, :size, dims)
        dims[1] < final_length && Enzyme.Compiler.remember_grown_vector!(shadow, final_length)
        return nothing
    end

    struct ArrayStorageShadow{F, P, N, K, A}
        func::F
        primal::P
        args::N
        kwargs::K
    end

    # Whether an operation without a gap can move the vector. push! does so only if there is no room at the end, so
    # a loop with push! looks through the Memory as rarely as it copies it.
    # sizehint! moves it to grow the Memory, or to shrink that by more than an eighth.
    function may_move(::typeof(sizehint!), v, args; first::Bool = false, shrink::Bool = true)
        capacity, wanted = length(v.ref.mem), max(Int(args[1]), length(v))
        return wanted > capacity || (shrink && capacity - wanted > div(capacity, 8))
    end
    may_move(::typeof(Base._growend!), v, args) = Base.memoryrefoffset(v.ref) + length(v) + Int(args[1]) - 1 > length(v.ref.mem)
    may_move(f, v, args) = false

    # Whether a Memory holds no seeds, neither for a visible element nor for a hidden one.
    function has_only_zeros(mem)
        nonzero = false
        @simd for i in eachindex(mem)
            nonzero |= !iszero(@inbounds mem[i])
        end
        return !nonzero
    end

    # The incoming seeds belong to the final positions in the vector. Leave
    # their order alone until Reverse undoes the insertion or deletion. Keep
    # the current length visible to other rules even if a later refill needs
    # seeds beyond that length.
    #
    # Without seeds, change the shadow just as the primal. Another array can share the Memory, such as
    # reshape(v, 2, :), and its elements stay where they are when popfirst! moves the start of v, or push! moves
    # v to the front. Returns whether the shadow moved together with the primal.
    function resize_storage_shadow!(shadow, f, args, kwargs, gap)
        before = shadow.ref
        if (gap !== nothing || may_move(f, shadow, args; kwargs...)) && has_only_zeros(before.mem)
            f(shadow, args...; kwargs...)
            after = shadow.ref
            after.mem === before.mem || fill!(after.mem, zero(eltype(shadow)))
            return true
        end
        if f === sizehint!
            # Reserve at the end, where every shadow grows. Shrinking could
            # discard the seeds of positions hidden by an earlier deletion.
            sizehint!(shadow, args[1]; shrink = false)
        elseif gap === nothing
            f(shadow, args...)
        elseif gap[2] > 0
            Base._growend!(shadow, gap[2])
        else
            Base._deleteend!(shadow, -gap[2])
        end
        after = shadow.ref
        before === after && return false

        # A reallocation or a move to the front of the same Memory can
        # expose uninitialized slots. Transfer the old seeds exactly once,
        # including those hidden by empty! or pop!, then zero new capacity.
        # New Memory can also have slots before the start of the vector.
        # As with an in-place refill, unused caller capacity must start zero.
        first = Base.memoryrefoffset(before)
        start = Base.memoryrefoffset(after)
        n = min(length(before.mem) - first + 1, length(after.mem) - start + 1)
        Base.unsafe_copyto!(after.mem, start, before.mem, first, n)
        if before.mem !== after.mem
            for j in 0:(n - 1)
                @inbounds before.mem[first + j] = zero(eltype(shadow))
            end
        end
        for j in (start + n):length(after.mem)
            @inbounds after.mem[j] = zero(eltype(shadow))
        end
        if before.mem !== after.mem
            for j in 1:(start - 1)
                @inbounds after.mem[j] = zero(eltype(shadow))
            end
        end
        return false
    end

    function (r::ArrayStorageShadow{F, P, N, K, A})(shadow) where {F, P, N, K, A}
        # A constant vector is its own shadow under runtime activity. Give
        # active and inactive lanes the same tape type, even in a mixed batch.
        inactive = r.primal === nothing ? nothing : shadow === r.primal
        # Save the fields directly. A push that fits in the existing capacity
        # needs no temporary array.
        before, dims = shadow.ref, size(shadow)
        if A
            gap = storage_gap(r.func, r.args)
            together = inactive !== true && resize_storage_shadow!(shadow, r.func, r.args, r.kwargs, gap)
            return (before, dims, shadow, shadow.ref, gap, inactive, together)
        end
        inactive === true || r.func(shadow, r.args...; r.kwargs...)
        return nothing
    end

    function array_storage_lane(f, x, args, kwargs, rta, ::Val{A}) where {A}
        # Without runtime activity the tape needs no flag.
        primal = rta ? x : nothing
        return ArrayStorageShadow{typeof(f), typeof(primal), typeof(args), typeof(kwargs), A}(f, primal, args, kwargs)
    end

    # A previous call may have left gradients of removed inputs in a
    # longer shadow. Read the current lengths together before the resize.
    # Inlining this comparison into a push! loop on Julia 1.13 can fold
    # the primal's length to the length it had at allocation.
    @noinline function trim_vector_shadow!(shadow, primal)
        extra = length(shadow) - length(primal)
        extra > 0 && Base._deleteend!(shadow, extra)
        return nothing
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{F},
            ::Type{RT},
            x::ArrayStorageVector{T},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat, RT}
        args = map(storage_index, indices)
        for shadow in array_storage_shadows(x)
            trim_vector_shadow!(shadow, x.val)
        end
        value = func.val(x.val, args...; kwargs...)
        lane = array_storage_lane(func.val, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), Val(true))
        tape = map(lane, array_storage_shadows(x))
        primal = EnzymeRules.needs_primal(config) ? value : nothing
        shadow = EnzymeRules.needs_shadow(config) ? storage_return_shadow(config, x) : nothing
        # _growat! can return either nothing or the new size tuple. The
        # rule's primal type must cover both branches even when one runs.
        return EnzymeRules.augmented_rule_return_type(config, RT, tape)(primal, shadow, tape)
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{F},
            dret,
            tape,
            x::ArrayStorageVector{T},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat}
        n = length(x.val)
        for lane in tape
            restore_array_storage_shadow(lane, n)
        end
        return ntuple(Returns(nothing), Val(N + 1))
    end

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig,
            func::Const{F},
            ::Type{RT},
            x::ArrayStorageVector{T},
            indices::Vararg{Annotation{<:Integer}, N}; kwargs...,
        ) where {N, F <: ArrayStorageChange, T <: Base.IEEEFloat, RT}
        args = map(storage_index, indices)
        value = func.val(x.val, args...; kwargs...)
        lane = array_storage_lane(func.val, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), Val(false))
        foreach(lane, array_storage_shadows(x))
        if EnzymeRules.needs_shadow(config)
            shadow = storage_return_shadow(config, x)
            return EnzymeRules.needs_primal(config) ? EnzymeRules.forward_rule_return_type(config, RT)(value, shadow) : shadow
        end
        return EnzymeRules.needs_primal(config) ? value : nothing
    end
end
