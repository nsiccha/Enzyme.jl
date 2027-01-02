# Growing and shrinking a vector whose elements hold references, such as the array in `struct P; w::Float64; v::Vector{Float64}; end`.
#
# As for the vectors of numbers in `array_storage.jl`, the reverse pass has to find the shadow as it was before the operation: it
# loads the arrays of an element from there. The references move with their elements, in the shadow as in the vector itself. So the
# shadow changes as the vector has, and Reverse puts back the header and those references that the operation has changed. Julia
# deletes the references of removed elements, and moves others inside the same `Memory`. If it takes a new one, the old one keeps
# its references.
#
# The numbers in the elements follow the rules for vectors of numbers. The incoming ones are seeds for the final positions, so they
# stay where they are when the elements move. Reverse moves the derivatives back to where the numbers were.
#
# The same holds for elements with integers beside their numbers, such as `struct P; k::Int; w::Float64; end`. The integers move as
# references do.
@static if VERSION >= v"1.11-"
    import .Compiler: clear_numbers!, move_numbers!, return_numbers!, has_output_seeds

    struct ReferringStorage{T}
        shadow::Vector{T}
        # Where the elements began and begin, each as a `Memory` and a place in it. The outer derivative of a second one loses the
        # address in a `MemoryRef` on its way from here to the reverse pass.
        before::Memory{T}
        old_start::Int
        after::Memory{T}
        new_start::Int
        length::Int
        # The elements after the first `prefix` ones have moved by `width` positions. Those between are new, or deleted.
        prefix::Int
        width::Int
        # What was in the `Memory` from the place `first` on, before the operation.
        first::Int
        saved::Memory{T}
        inactive::Bool
    end

    # See `ReferringStorage`: `prefix` and `width`.
    storage_change(::typeof(Base._growend!), n::Int, args) = (n, Int(args[1]))
    storage_change(::typeof(Base._deleteend!), n::Int, args) = (n - Int(args[1]), -Int(args[1]))
    storage_change(::typeof(sizehint!), n::Int, args) = (n, 0)
    storage_change(f, n::Int, args) = storage_gap(f, args)

    # The places in the `Memory` whose references change if the elements stay in it: the first `prefix` of the `n` elements from
    # `start` on move by `shift` places, those after the gap by `shift + width`. The deleted ones go.
    function changed_places(start::Int, n::Int, prefix::Int, width::Int, shift::Int)
        rest, stop = prefix - min(width, 0), start + n
        # Nothing moves and nothing is deleted at the end.
        first, last = rest > prefix ? (start + prefix, start + rest - 1) : (typemax(Int), 0)
        if shift != 0 && prefix > 0
            first, last = min(first, start, start + shift), max(last, start + prefix - 1, start + shift + prefix - 1)
        end
        if shift + width != 0 && rest < n
            first = min(first, start + rest, start + rest + shift + width)
            last = max(last, stop - 1, stop - 1 + shift + width)
        end
        return first > last ? (1:0) : (first:last)
    end

    place_in_memory(mem::Memory, start::Int) = start == 1 ? memoryref(mem) : memoryref(memoryref(mem), start)

    function unset_places!(mem::Memory, places::UnitRange{Int})
        for place in places
            Base._unsetindex!(place_in_memory(mem, place))
        end
        return nothing
    end

    # Move the elements inside their `Memory`, see `changed_places`. The places that they leave hold nothing then. Neither does a gap
    # between them. New elements at an end can have what another array has stored there.
    #
    # `_growend!` is the exception: if it moves the elements to the front of the `Memory`, it copies them. Another array can go on
    # reading them in the old places, so the shadow has to keep the references there, too.
    function move_in_memory!(mem::Memory, start::Int, n::Int, prefix::Int, width::Int, shift::Int)
        rest, first, last = prefix - min(width, 0), start + shift, start + shift + n + width - 1
        # If both parts move to the right, the second one makes room for the first.
        for part in (shift > 0 ? (2, 1) : (1, 2))
            from, by, count = part == 1 ? (start, shift, prefix) : (start + rest, shift + width, n - rest)
            by == 0 || count == 0 || Base.unsafe_copyto!(mem, from + by, mem, from, count)
        end
        if prefix == n && shift < 0
            left = max(start, last + 1)
            clear_numbers!(mem, left, max(start + n - left, 0))
            return nothing
        end
        unset_places!(mem, start:min(start + n - 1, first - 1))
        unset_places!(mem, max(start, last + 1):(start + n - 1))
        width > 0 && 0 < prefix < n && unset_places!(mem, (first + prefix):(first + prefix + width - 1))
        return nothing
    end

    # If the derivative is differentiated again, a seed can be zero and its own derivative not. It belongs to a final position, too.
    # Forward sees it. Reverse finds it only later.
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{typeof(has_output_seeds)}, ::Type{RT}, shadow::Annotation{<:Vector},
        ) where {RT}
        EnzymeRules.needs_primal(config) || return nothing
        return has_output_seeds(shadow.val) || any(has_output_seeds, array_storage_shadows(shadow))
    end
    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig, ::Const{typeof(has_output_seeds)}, ::Type{RT}, shadow::Annotation{<:Vector},
        ) where {RT}
        primal = EnzymeRules.needs_primal(config) ? !isempty(array_storage_shadows(shadow)) || has_output_seeds(shadow.val) : nothing
        return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
    end
    EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(has_output_seeds)}, ::Type{RT}, tape, shadow::Annotation{<:Vector},
    ) where {RT} = (nothing,)

    # Change the shadow as the operation has changed the vector, whose elements began at `old` and begin at `new` now. The shadow can
    # have other room than the vector: `push!` has reserved some in a shadow that it has built. If the shadow stayed in its `Memory`
    # while the vector took a new one, it would delete references that another array on the old `Memory` still needs. So the shadow
    # takes a new one whenever the vector does, and also if there is no room for the same move.
    function change_referring_storage!(shadow::Vector{T}, f, args, (old, new), inactive::Bool) where {T}
        before, n = shadow.ref, length(shadow)
        prefix, width = storage_change(f, n, args)
        if inactive
            mem, start = before.mem, Base.memoryrefoffset(before)
            return ReferringStorage{T}(shadow, mem, start, mem, start, n, prefix, width, 1, Memory{T}(undef, 0), true)
        end
        rest, count = prefix - min(width, 0), n + width
        0 <= prefix && rest <= n || throw(DimensionMismatch("the shadow of a vector has only $n elements, too few for this operation"))
        width < 0 && Enzyme.Compiler.hide_output_seeds!(shadow, nothing, -width)
        mem, start = before.mem, Base.memoryrefoffset(before)
        # The elements after the gap get other positions, but the seeds do not.
        seeds = Memory{T}(undef, rest < n && width != 0 && has_output_seeds(shadow) ? n : 0)
        isempty(seeds) || Base.unsafe_copyto!(seeds, 1, mem, start, n)
        if isbitstype(T)
            # Without references, Julia leaves the elements in the places that the vector gives up. Another array can read them, and
            # Reverse then finds its derivatives there. So no seed stays.
            if !isempty(seeds)
                clear_numbers!(mem, start, n)
            elseif width < 0
                clear_numbers!(mem, start + count, -width)
            end
        end
        shift = Base.memoryrefoffset(new) - Base.memoryrefoffset(old)
        stays = old.mem === new.mem && 1 <= start + shift <= max(length(mem), 1) && start + shift + count - 1 <= length(mem)
        changed = stays ? changed_places(start, n, prefix, width, shift) : (1:0)
        saved = Memory{T}(undef, length(changed))
        if stays
            isempty(changed) || Base.unsafe_copyto!(saved, 1, mem, first(changed), length(changed))
            move_in_memory!(mem, start, n, prefix, width, shift)
            after = place_in_memory(mem, start + shift)
        else
            after = place_in_memory(Memory{T}(undef, length(new.mem)), Base.memoryrefoffset(new))
            offset = Base.memoryrefoffset(after)
            prefix == 0 || Base.unsafe_copyto!(after.mem, offset, mem, start, prefix)
            rest == n || Base.unsafe_copyto!(after.mem, offset + rest + width, mem, start + rest, n - rest)
            # Reverse adds the derivatives to the old memory, which another array can use, too.
            clear_numbers!(mem, start, n)
        end
        offset = Base.memoryrefoffset(after)
        clear_numbers!(after.mem, offset + prefix, max(width, 0))
        setfield!(shadow, :ref, after)
        setfield!(shadow, :size, (count,))
        if !isempty(seeds)
            kept = min(n, count)
            move_numbers!(after.mem, offset, seeds, 1, kept)
            clear_numbers!(after.mem, offset + kept, count - kept)
        end
        width > 0 && Enzyme.Compiler.restore_output_seeds!(shadow, nothing, width)
        return ReferringStorage{T}(shadow, mem, start, after.mem, offset, n, prefix, width, first(changed), saved, false)
    end

    @noinline function restore_array_storage_shadow(change::ReferringStorage{T}, final_length) where {T}
        change.inactive && return nothing
        shadow, before, after, n = change.shadow, change.before, change.after, change.length
        dst, src = change.old_start, change.new_start
        prefix, width, saved = change.prefix, change.width, change.saved
        # The vector can be longer at the end than it was before. The new elements at its end then need what they refer to.
        # That is known before the first operation is undone. Without references, they are zero.
        grown = isbitstype(T) ? n < final_length || before !== after : length(shadow) == final_length
        grown && Enzyme.Compiler.remember_grown_vector!(shadow, final_length)
        rest = prefix - min(width, 0)
        # Inside one `Memory`, at most one of the two parts has moved. The derivatives at the places of the new elements belong to the
        # elements of another array that were there before. A store of a new element has taken its own.
        return_numbers!(before, dst, after, src, prefix)
        return_numbers!(before, dst + rest, after, src + rest + width, n - rest)
        # The deleted elements have not had a derivative since then, unless another array can still read them.
        isbitstype(T) || clear_numbers!(before, dst + prefix, rest - prefix)
        if !isempty(saved)
            move_numbers!(saved, 1, before, change.first, length(saved))
            Base.unsafe_copyto!(before, change.first, saved, 1, length(saved))
        end
        setfield!(shadow, :ref, place_in_memory(before, dst))
        setfield!(shadow, :size, (n,))
        return nothing
    end
end
