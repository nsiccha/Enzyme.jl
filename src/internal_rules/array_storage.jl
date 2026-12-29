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
            return runtime ? x.val : Enzyme.make_zero(x.val)
        end
        values = ntuple(Returns(x.val), Val(width))
        return runtime ? values : map(Enzyme.make_zero, values)
    end

    # Insertion and deletion shift the suffix by the signed width of the
    # gap. Either part may move in physical memory.
    storage_gap(::typeof(Base._growbeg!), args) = (0, Int(args[1]))
    storage_gap(::typeof(Base._growat!), args) = (Int(args[1]) - 1, Int(args[2]))
    storage_gap(::typeof(Base._deletebeg!), args) = (0, -Int(args[1]))
    storage_gap(::typeof(Base._deleteat!), args) = (Int(args[1]) - 1, -Int(args[2]))
    storage_gap(f, args) = nothing
    storage_index(arg) = arg.val

    # Moving adjoints changes the floating fields only. An integer next to
    # a derivative belongs to the destination and must not be accumulated
    # or cleared along with it.
    storage_move(dst::Base.IEEEFloat, src) = src
    @generated function storage_move(dst::T, src) where {T}
        isprimitivetype(T) && return :dst
        fields = Any[:(storage_move(getfield(dst, $i), getfield(src, $i))) for i in 1:fieldcount(T)]
        return Expr(:new, T, fields...)
    end
    storage_clear(x::T) where {T} = storage_move(x, Enzyme.Compiler.workspace_zero(T))

    function restore_storage_range!(before, after, offset, shift, count)
        count == 0 && return nothing
        dst = Base.memoryrefoffset(before) + offset
        src = Base.memoryrefoffset(after) + offset + shift
        if before.mem === after.mem
            # Move the final positions' adjoints back to the initial positions.
            # The source and destination may overlap.
            dst == src && return nothing
            if eltype(before.mem) <: Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}
                Base.unsafe_copyto!(before.mem, dst, after.mem, src, count)
            else
                indices = dst < src ? (0:1:(count - 1)) : ((count - 1):-1:0)
                for j in indices
                    @inbounds before.mem[dst + j] = storage_move(before.mem[dst + j], after.mem[src + j])
                end
            end
            # Consume only the part of the source outside the destination.
            # These slots can become visible again when undoing an earlier
            # pop! or resize!, even when this operation grew the vector.
            first = dst < src ? max(src, dst + count) : src
            for j in 0:(min(count, abs(src - dst)) - 1)
                @inbounds before.mem[first + j] = storage_clear(before.mem[first + j])
            end
        else
            # Preserve adjoints from aliases of the old Memory.
            # Consume the adjoints in the new Memory.
            for j in 0:(count - 1)
                @inbounds before.mem[dst + j] = Enzyme.Compiler.recursive_add(before.mem[dst + j], after.mem[src + j])
                @inbounds after.mem[src + j] = storage_clear(after.mem[src + j])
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
            @inbounds mem[src + j] = Enzyme.Compiler.workspace_zero(eltype(mem))
            @inbounds mem[dst + j] = Enzyme.Compiler.recursive_add(mem[dst + j], moved)
        end
        return nothing
    end

    # A store into a gap may also overwrite the integer fields of the
    # shadow at that position. A later refill may do the same to the tail
    # removed by a deletion. Keep precisely the affected input records.
    @generated function has_integer_fields(::Type{T}) where {T}
        return Enzyme.Compiler.Interpreter.storage_fields(T) == 3
    end

    function saved_records(shadow, f, args, gap, inactive)
        has_integer_fields(eltype(shadow)) || return nothing
        n = length(shadow)
        if gap === nothing
            f === Base._deleteend! || return nothing
            start = n - Int(args[1]) + 1
            stop = n
        else
            prefix, width = gap
            start = width < 0 ? n + width + 1 : prefix + 1
            stop = width < 0 ? n : min(n, prefix + width)
        end
        # The tape must have one concrete type even if the insertion is
        # at the end or runtime activity makes this lane inactive.
        inactive === true && return (1, similar(shadow, 0))
        return (start, shadow[start:stop])
    end

    function restore_array_storage_shadow(tape, final_length)
        before, dims, shadow, after, gap, inactive, together, saved = tape
        inactive === true && return nothing
        # An operation that moves the vector to new memory counts too, for the shadow has to do the same at the end.
        (dims[1] < final_length || before.mem !== after.mem) && Enzyme.Compiler.remember_grown_vector!(shadow, final_length)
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
        if saved !== nothing
            start, records = saved
            for i in eachindex(records)
                j = start + i - 1
                @inbounds shadow[j] = storage_move(records[i], shadow[j])
            end
        end
        return nothing
    end

    struct ArrayStorageShadow{F, P, N, K, M, A}
        func::F
        primal::P
        args::N
        kwargs::K
        # Where the elements of the vector began before the operation, and where after it. Forward does not need it.
        moved::M
    end

    # Whether an operation can move elements of the vector or its start. push! does so only if there is no room at
    # the end, so a loop with push! looks through the vector as rarely as it copies it.
    # sizehint! moves it to grow the Memory, or to shrink that by more than an eighth. With `first`, Julia throws a
    # BoundsError when it shrinks an empty vector, so do not shrink a shadow that has more memory than the primal.
    function may_move(::typeof(sizehint!), v, args; first::Bool = false, shrink::Bool = true)
        capacity, wanted = length(v.ref.mem), max(Int(args[1]), length(v))
        return wanted > capacity || (shrink && !(first && isempty(v)) && capacity - wanted > div(capacity, 8))
    end
    may_move(::typeof(Base._growend!), v, args) = Base.memoryrefoffset(v.ref) + length(v) + Int(args[1]) - 1 > length(v.ref.mem)
    may_move(::typeof(Base._deleteend!), v, args) = false
    function may_move(f, v, args)
        prefix, width = storage_gap(f, args)
        # At the end, these are _growend! and _deleteend!.
        prefix > 0 && prefix - min(width, 0) == length(v) || return true
        return width > 0 && may_move(Base._growend!, v, (width,))
    end

    is_zero_storage(x::Union{Base.IEEEFloat, Base.BitInteger, Bool}) = iszero(x)
    @generated is_zero_storage(x::T) where {T} =
        Expr(:call, :&, true, (:(is_zero_storage(getfield(x, $i))) for i in 1:fieldcount(T))...)

    function has_only_zeros(v)
        nonzero = false
        @simd for i in eachindex(v)
            nonzero |= !is_zero_storage(@inbounds v[i])
        end
        return !nonzero
    end

    # Whether the vector has moved inside its `Memory`, from `old` to `new`.
    moves_inside((old, new)) = old.mem === new.mem && Base.memoryrefoffset(old) != Base.memoryrefoffset(new)

    # How many elements an operation adds, or removes if negative.
    length_change(f, args) = storage_gap(f, args)[2]
    length_change(::typeof(Base._growend!), args) = Int(args[1])
    length_change(::typeof(Base._deleteend!), args) = -Int(args[1])
    length_change(::typeof(sizehint!), args) = 0

    # A `MemoryRef` to the element at `start` of `mem`.
    memory_start(mem, start) = start == 1 ? memoryref(mem) : memoryref(memoryref(mem), start)

    # Memory of zeros like that of the vector at `ref`, with room for `n` elements from there.
    function zeros_like_memory(::Type{T}, ref, n) where {T}
        room = max(length(ref.mem), Base.memoryrefoffset(ref) + n - 1)
        return memory_start(fill!(Memory{T}(undef, room), Enzyme.Compiler.workspace_zero(T)), Base.memoryrefoffset(ref))
    end

    # A shadow of zeros moves in its `Memory` as far as the vector has moved, from `old` to `new`, and then has `n` elements.
    # Return its new start, or 0 if it needs new memory: the vector has some too, there is no such place, or one in front of the
    # shadow that it takes holds something. That can be the derivative of another array. What is behind the end does not count,
    # because Julia leaves anything there: old derivatives after `pop!`, and what was in new memory before after `push!`.
    function start_beside(shadow, (old, new), n)
        old.mem === new.mem || return 0
        mem, first = shadow.ref.mem, Base.memoryrefoffset(shadow.ref)
        start = first + Base.memoryrefoffset(new) - Base.memoryrefoffset(old)
        1 <= start <= max(1, length(mem)) && start + n - 1 <= length(mem) || return 0
        for i in start:min(first - 1, start + n - 1)
            is_zero_storage(@inbounds mem[i]) || return 0
        end
        return start
    end

    # Another array can use the same `Memory`, so write nothing there but zeros for the elements that the shadow gets at its end.
    function change_zero_storage!(shadow::Vector{T}, start, new, n) where {T}
        mem, stop = shadow.ref.mem, Base.memoryrefoffset(shadow.ref) + length(shadow)
        if start != 0
            for i in max(stop, start):(start + n - 1)
                @inbounds mem[i] = Enzyme.Compiler.workspace_zero(T)
            end
        end
        setfield!(shadow, :ref, start == 0 ? zeros_like_memory(T, new, n) : memory_start(mem, start))
        setfield!(shadow, :size, (n,))
        return nothing
    end

    # Change a shadow just as the primal if it holds no seeds, and return whether it did. Another array can share the
    # Memory, such as reshape(v, 2, :), and its elements stay where they are when popfirst! moves the start of v, or
    # push! moves v to the front.
    @noinline function move_zero_storage!(shadow, f, args, kwargs, moved)
        # An integer in a record belongs to its position, so a record with integers cannot move.
        has_integer_fields(eltype(shadow)) && return false
        (may_move(f, shadow, args; kwargs...) || moves_inside(moved)) && has_only_zeros(shadow) || return false
        n = length(shadow) + length_change(f, args)
        change_zero_storage!(shadow, start_beside(shadow, moved, n), moved[2], n)
        return true
    end

    # If the derivative is differentiated again, a seed can be zero and its own derivative not. That belongs to a
    # final position too. Forward sees it. Reverse finds it only later, so nothing moves together there.
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{typeof(move_zero_storage!)}, ::Type{RT},
            shadow::Annotation{<:Vector}, f::Const, args::Const, kwargs::Const, moved::Annotation,
        ) where {RT}
        together = false
        if !has_integer_fields(eltype(shadow.val)) &&
                (may_move(f.val, shadow.val, args.val; kwargs.val...) || moves_inside(moved.val))
            together = has_only_zeros(shadow.val) && all(has_only_zeros, array_storage_shadows(shadow))
        end
        if together
            # Reverse compares only the memory of the shadow, so either all stay in their memory or none.
            n = length(shadow.val) + length_change(f.val, args.val)
            beside = start_beside(shadow.val, moved.val, n) != 0
            for tangent in array_storage_shadows(shadow)
                beside = beside && start_beside(tangent, moved.val, n) != 0
            end
            for tangent in array_storage_shadows(shadow)
                tangent === shadow.val ||
                    change_zero_storage!(tangent, beside ? start_beside(tangent, moved.val, n) : 0, moved.val[2], n)
            end
            change_zero_storage!(shadow.val, beside ? start_beside(shadow.val, moved.val, n) : 0, moved.val[2], n)
        end
        return EnzymeRules.needs_primal(config) ? together : nothing
    end
    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig, ::Const{typeof(move_zero_storage!)}, ::Type{RT},
            shadow::Annotation{<:Vector}, f::Const, args::Const, kwargs::Const, moved::Annotation,
        ) where {RT}
        primal = EnzymeRules.needs_primal(config) ? false : nothing
        return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
    end
    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig, ::Const{typeof(move_zero_storage!)}, ::Type{RT}, tape,
            shadow::Annotation{<:Vector}, f::Const, args::Const, kwargs::Const, moved::Annotation,
        ) where {RT}
        return (nothing, nothing, nothing, nothing, nothing)
    end

    # If the vector has taken a new `Memory`, another array can still use the old one. Its derivatives must not mix with those of
    # the vector, so give the shadow a new one like that of the vector, with room for `n` elements.
    function follow_to_new_memory!(shadow::Vector{T}, (old, new), n) where {T}
        old.mem === new.mem && return nothing
        ref = zeros_like_memory(T, new, max(n, length(shadow)))
        isempty(shadow) || Base.unsafe_copyto!(ref.mem, Base.memoryrefoffset(ref), shadow.ref.mem, Base.memoryrefoffset(shadow.ref), length(shadow))
        setfield!(shadow, :ref, ref)
        return nothing
    end

    # The incoming seeds belong to the final positions in the vector. Leave
    # their order alone until Reverse undoes the insertion or deletion. Keep
    # the current length visible to other rules even if a later refill needs
    # seeds beyond that length. Returns whether the shadow moved together with
    # the primal.
    function resize_storage_shadow!(shadow, f, args, kwargs, moved, gap)
        before = shadow.ref
        n = length(shadow)
        if move_zero_storage!(shadow, f, args, kwargs, moved)
            # An earlier deletion can have hidden seeds.
            length(shadow) > n && Enzyme.Compiler.restore_output_seeds!(shadow, nothing, length(shadow) - n)
            return true
        end
        delta = length_change(f, args)
        follow_to_new_memory!(shadow, moved, n + delta)
        if delta < 0
            Enzyme.Compiler.hide_output_seeds!(shadow, nothing, -delta)
            for i in (n + delta + 1):n
                @inbounds shadow[i] = Enzyme.Compiler.workspace_zero(eltype(shadow))
            end
        end
        if f === sizehint!
            # Reserve at the end, where every shadow grows.
            sizehint!(shadow, args[1]; shrink = false)
        elseif gap === nothing
            f(shadow, args...)
        elseif gap[2] > 0
            Base._growend!(shadow, gap[2])
        else
            Base._deleteend!(shadow, -gap[2])
        end
        after = shadow.ref
        if before.mem !== after.mem
            first = Base.memoryrefoffset(before)
            for j in 0:(n - 1)
                @inbounds before.mem[first + j] = storage_clear(before.mem[first + j])
            end
        end
        if length(shadow) > n
            # Initialization is part of the storage change. Keep the stores
            # visible even when the caller omits the seed bookkeeping.
            for i in (n + 1):length(shadow)
                @inbounds shadow[i] = Enzyme.Compiler.workspace_zero(eltype(shadow))
            end
            Enzyme.Compiler.restore_output_seeds!(shadow, nothing, length(shadow) - n)
        end
        return false
    end

    function (r::ArrayStorageShadow{F, P, N, K, M, A})(shadow) where {F, P, N, K, M, A}
        # A constant vector is its own shadow under runtime activity. Give
        # active and inactive lanes the same tape type, even in a mixed batch.
        inactive = r.primal === nothing ? nothing : shadow === r.primal
        # Save the fields directly. A push that fits in the existing capacity
        # needs no temporary array.
        before, dims = shadow.ref, size(shadow)
        if A && Enzyme.Compiler.Interpreter.holds_references(eltype(shadow))
            return change_referring_storage!(shadow, r.func, r.args, r.moved, inactive === true)
        elseif A
            gap = storage_gap(r.func, r.args)
            saved = saved_records(shadow, r.func, r.args, gap, inactive)
            together = inactive !== true && resize_storage_shadow!(shadow, r.func, r.args, r.kwargs, r.moved, gap)
            return (before, dims, shadow, shadow.ref, gap, inactive, together, saved)
        end
        inactive === true || r.func(shadow, r.args...; r.kwargs...)
        return nothing
    end

    function array_storage_lane(f, x, args, kwargs, rta, moved, ::Val{A}) where {A}
        # Without runtime activity the tape needs no flag.
        primal = rta ? x : nothing
        return ArrayStorageShadow{typeof(f), typeof(primal), typeof(args), typeof(kwargs), typeof(moved), A}(f, primal, args, kwargs, moved)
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
        return augment_storage(config, func.val, RT, x, indices, kwargs)
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            ::Const{Enzyme.Compiler.Interpreter.RecordStorage{F}},
            ::Type{RT},
            x::ArrayStorageVector,
            indices::Vararg{Annotation{<:Integer}, N},
        ) where {N, F, RT}
        return augment_storage(config, F, RT, x, indices, (;))
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            ::Const{Enzyme.Compiler.Interpreter.RecordStorage{Core.kwcall}},
            ::Type{RT},
            keywords::Const, f::Const{typeof(sizehint!)}, x::ArrayStorageVector, n::Annotation{<:Integer},
        ) where {RT}
        return augment_storage(config, f.val, RT, x, (n,), pairs(keywords.val))
    end

    function augment_storage(config, f, ::Type{RT}, x, indices, kwargs) where {RT}
        args = map(storage_index, indices)
        for shadow in array_storage_shadows(x)
            trim_vector_shadow!(shadow, x.val)
        end
        old = x.val.ref
        value = f(x.val, args...; kwargs...)
        lane = array_storage_lane(f, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), (old, x.val.ref), Val(true))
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
        return reverse_storage(tape, x, Val(N))
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{Enzyme.Compiler.Interpreter.RecordStorage{F}},
            dret, tape, x::ArrayStorageVector,
            indices::Vararg{Annotation{<:Integer}, N},
        ) where {N, F}
        return reverse_storage(tape, x, Val(N))
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{Enzyme.Compiler.Interpreter.RecordStorage{Core.kwcall}},
            dret, tape,
            keywords::Const, ::Const{typeof(sizehint!)}, x::ArrayStorageVector, n::Annotation{<:Integer},
        )
        return reverse_storage(tape, x, Val(3))
    end

    function reverse_storage(tape, x, ::Val{N}) where {N}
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
        lane = array_storage_lane(func.val, x.val, args, values(kwargs), EnzymeRules.runtime_activity(config), nothing, Val(false))
        foreach(lane, array_storage_shadows(x))
        if EnzymeRules.needs_shadow(config)
            shadow = storage_return_shadow(config, x)
            return EnzymeRules.needs_primal(config) ? EnzymeRules.forward_rule_return_type(config, RT)(value, shadow) : shadow
        end
        return EnzymeRules.needs_primal(config) ? value : nothing
    end
end
