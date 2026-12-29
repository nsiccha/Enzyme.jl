# Growing and shrinking a vector whose elements hold references, such as the array in `struct P; w::Float64; v::Vector{Float64}; end`.
#
# As for the vectors of numbers in `array_storage.jl`, the reverse pass has to find the shadow as it was before the operation: it
# loads the arrays of an element from there. The references move with their elements, in the shadow as in the vector itself. So the
# shadow gets the same operation, and Reverse puts back the header and those references that the operation has changed. Julia
# deletes the references of removed elements, and moves others inside the same `Memory`. If it takes a new one, the old one keeps
# its references.
#
# The numbers in the elements follow the rules for vectors of numbers. The incoming ones are seeds for the final positions, so they
# stay where they are when the elements move. Reverse moves the derivatives back to where the numbers were.
@static if VERSION >= v"1.11-"
    import .Compiler: clear_numbers!, move_numbers!, add_numbers!, numbers_are_zero

    struct ReferringStorage{T}
        shadow::Vector{T}
        before::MemoryRef{T}
        after::MemoryRef{T}
        length::Int
        # The elements after the first `prefix` ones have moved by `width` positions. Those between are new, or deleted.
        prefix::Int
        width::Int
        # The elements from position `first` on, as they were before the operation.
        first::Int
        saved::Memory{T}
        inactive::Bool
    end

    # See `ReferringStorage`: `prefix` and `width`.
    storage_change(::typeof(Base._growend!), n::Int, args) = (n, Int(args[1]))
    storage_change(::typeof(Base._deleteend!), n::Int, args) = (n - Int(args[1]), -Int(args[1]))
    storage_change(::typeof(sizehint!), n::Int, args) = (n, 0)
    storage_change(f, n::Int, args) = storage_gap(f, args)

    # The positions whose references the operation changes, unless it takes a new `Memory`.
    function changed_references(f, v::Vector, args)
        n, offset, capacity = length(v), Base.memoryrefoffset(v.ref), length(v.ref.mem)
        if f === Base._growend!
            return offset + n + Int(args[1]) - 1 <= capacity ? (1:0) : (1:n)
        elseif f === Base._growbeg!
            return Int(args[1]) <= offset - 1 ? (1:0) : (1:n)
        elseif f === Base._growat!
            i = Int(args[1])
            i == 1 && return changed_references(Base._growbeg!, v, (args[2],))
            i == n + 1 && return changed_references(Base._growend!, v, (args[2],))
            return i <= div(n, 2) ? (1:(i - 1)) : (i:n)
        elseif f === Base._deletebeg!
            return 1:Int(args[1])
        elseif f === Base._deleteend!
            return (n - Int(args[1]) + 1):n
        elseif f === Base._deleteat!
            i, width = Int(args[1]), Int(args[2])
            return 2 * i + width <= n ? (1:(i + width - 1)) : (i:n)
        else
            return may_move(sizehint!, v, args; shrink = false) ? (1:n) : (1:0)
        end
    end
    # This follows how Julia 1.11 to 1.13 move the elements. Do not go on with wrong references if another version does it differently.
    function check_changed_references(changed, n::Int, prefix::Int, width::Int, before, after)
        moved = Base.memoryrefoffset(after) - Base.memoryrefoffset(before)
        rest = prefix - min(width, 0)
        (moved == 0 || prefix == 0 || first(changed) <= 1 && last(changed) >= prefix) &&
            (moved + width == 0 || rest == n || first(changed) <= rest + 1 && last(changed) >= n) ||
            error("Enzyme does not know how this version of Julia moves the elements of a vector")
        return nothing
    end

    # Whether the operation has put all `n` elements into another part of the same `Memory`, away from their old places. These then
    # still hold the elements, too.
    function leaves_old_places(before, after, n::Int, prefix::Int, width::Int)
        width >= 0 && (prefix == 0 || prefix == n) || return false
        moved = Base.memoryrefoffset(after) - Base.memoryrefoffset(before) + (prefix == 0 ? width : 0)
        return abs(moved) >= n
    end

    function change_referring_storage!(shadow::Vector{T}, f, args, inactive::Bool) where {T}
        before, n = shadow.ref, length(shadow)
        prefix, width = storage_change(f, n, args)
        inactive && return ReferringStorage{T}(shadow, before, before, n, prefix, width, 1, Memory{T}(undef, 0), true)
        width < 0 && Enzyme.Compiler.hide_output_seeds!(shadow, nothing, -width)
        # The elements after the gap get other positions, but the seeds do not.
        rest = prefix - min(width, 0)
        seeds = Memory{T}(undef, rest < n && width != 0 && !numbers_are_zero(shadow) ? n : 0)
        isempty(seeds) || Base.unsafe_copyto!(seeds, 1, before.mem, Base.memoryrefoffset(before), n)
        changed = changed_references(f, shadow, args)
        saved = Memory{T}(undef, length(changed))
        isempty(changed) || Base.unsafe_copyto!(saved, 1, before.mem, Base.memoryrefoffset(before) + first(changed) - 1, length(changed))
        if f === sizehint!
            # Reserve at the end, and never shrink: a caller's shadow can have more memory than the vector.
            sizehint!(shadow, args[1]; shrink = false)
        else
            f(shadow, args...)
        end
        after = shadow.ref
        if after.mem === before.mem
            check_changed_references(changed, n, prefix, width, before, after)
            # The seeds do not belong to the old places, where another array can read the elements.
            leaves_old_places(before, after, n, prefix, width) && clear_numbers!(before.mem, Base.memoryrefoffset(before), n)
        else
            saved = Memory{T}(undef, 0)
            # Reverse adds the derivatives to the old memory, which another array can use, too.
            clear_numbers!(before.mem, Base.memoryrefoffset(before), n)
        end
        offset = Base.memoryrefoffset(after)
        clear_numbers!(after.mem, offset + prefix, max(width, 0))
        if !isempty(seeds)
            kept = min(n, n + width)
            move_numbers!(after.mem, offset, seeds, 1, kept)
            clear_numbers!(after.mem, offset + kept, n + width - kept)
        end
        width > 0 && Enzyme.Compiler.restore_output_seeds!(shadow, nothing, width)
        return ReferringStorage{T}(shadow, before, after, n, prefix, width, first(changed), saved, false)
    end

    function restore_array_storage_shadow(change::ReferringStorage, final_length)
        change.inactive && return nothing
        shadow, before, after, n = change.shadow, change.before, change.after, change.length
        prefix, width, saved = change.prefix, change.width, change.saved
        # The vector can be longer at the end than it was before. The new elements at its end then need what they refer to.
        # That is known before the first operation is undone.
        length(shadow) == final_length && Enzyme.Compiler.remember_grown_vector!(shadow, final_length)
        rest = prefix - min(width, 0)
        dst, src = Base.memoryrefoffset(before), Base.memoryrefoffset(after)
        if before.mem === after.mem && !leaves_old_places(before, after, n, prefix, width)
            # At most one of the two parts has moved.
            move_numbers!(before.mem, dst, after.mem, src, prefix)
            move_numbers!(before.mem, dst + rest, after.mem, src + rest + width, n - rest)
        else
            # The old places have the derivatives of what another array did with the numbers there. New elements can lie on them.
            clear_numbers!(after.mem, src + prefix, max(width, 0))
            add_numbers!(before.mem, dst, after.mem, src, prefix)
            add_numbers!(before.mem, dst + rest, after.mem, src + rest + width, n - rest)
        end
        # The deleted elements have not had a derivative since then.
        clear_numbers!(before.mem, dst + prefix, rest - prefix)
        if !isempty(saved)
            start = dst + change.first - 1
            move_numbers!(saved, 1, before.mem, start, length(saved))
            Base.unsafe_copyto!(before.mem, start, saved, 1, length(saved))
        end
        setfield!(shadow, :ref, before)
        setfield!(shadow, :size, (n,))
        return nothing
    end
end
