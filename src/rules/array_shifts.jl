# Julia 1.10: `insert!`, `pushfirst!`, `popfirst!`, `deleteat!` and what else adds or removes elements in front of others.
#
# `jl_array_grow_beg` and `jl_array_grow_at` make room for new elements, `jl_array_del_beg` and `jl_array_del_at` close the place
# of removed ones. They move the elements on one side of that place, in the storage of the vector or to a new one.
#
# The numbers of a shadow do not move with them in the forward pass. A seed that the caller has put into the shadow belongs to
# the final position of an element, so the shadow only gets longer or shorter at its end. The rules of `jl_array_grow_end` and
# `jl_array_del_end` know how to do that, and the shadow starts at the same address all the time, which reverse code from before
# the change needs. The reverse pass then moves the derivatives from the new positions to the old ones. It is the Julia 1.10
# counterpart of `resize_storage_shadow!` in `src/internal_rules/array_storage.jl`.
#
# All else in an element, such as a reference to an array or an integer in a record, is not a derivative. The forward pass reads
# it at the new position, so it moves there at once, and back in the reverse pass.
@static if VERSION < v"1.11-"
    # The bytes of an element that do not hold a derivative, as (offset, number of bytes).
    @noinline function places_beside_numbers(@nospecialize(T), elsz::Int, references::Bool)::Vector{Tuple{Int, Int}}
        T isa Type && T <: Base.IEEEFloat && return Tuple{Int, Int}[]
        beside = Tuple{Int, Int}[]
        at = 0
        if !references && T isa DataType
            for (offset, F) in number_places(T)
                offset > at && push!(beside, (at, offset - at))
                at = offset + Core.sizeof(F)
            end
        end
        at < elsz && push!(beside, (at, elsz - at))
        return beside
    end

    @inline function copy_whole_elements!(to::Ptr{Cvoid}, from::Ptr{Cvoid}, count::Int, elsz::Int)
        ccall(:memmove, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), to, from, count * elsz)
        return nothing
    end

    # Copy those bytes of `count` elements. The two ranges can overlap.
    function copy_beside_numbers!(to::Ptr{Cvoid}, from::Ptr{Cvoid}, count::Int, elsz::Int, beside::Vector{Tuple{Int, Int}})
        # Nothing in the elements is a number.
        length(beside) == 1 && beside[1] == (0, elsz) && return copy_whole_elements!(to, from, count, elsz)
        for j in 0:(count - 1)
            k = to < from ? j : count - 1 - j
            for (offset, n) in beside
                ccall(:memmove, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), to + k * elsz + offset, from + k * elsz + offset, n)
            end
        end
        return nothing
    end
    function clear_beside_numbers!(to::Ptr{Cvoid}, count::Int, elsz::Int, beside::Vector{Tuple{Int, Int}})
        for k in 0:(count - 1), (offset, n) in beside
            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), to + k * elsz + offset, 0, n)
        end
        return nothing
    end

    # The elements of the vectors that the helpers below get. They read it from the vector, whose type can be unknown to the
    # derivative, so that no call depends on it.
    @inline shifted_elements(a::Vector) = (
        array_field(a, Ptr{Cvoid}, 0), Int(array_field(a, UInt, ARRAY_NROWS_FIELD)), Int(array_field(a, UInt16, ARRAY_ELSIZE_FIELD)),
    )
    @inline shifted_places(a::Vector, elsz::Int) = places_beside_numbers(
        element_type_unknown(a), elsz, array_field(a, UInt16, ARRAY_FLAGS_FIELD) & ARRAY_PTRARRAY != 0,
    )
    @noinline refuse_shifted_union() = error(
        "Enzyme cannot differentiate insert!, pushfirst!, popfirst! or deleteat! on Julia 1.10 for a vector whose elements ",
        "can be of several plain types, such as a Vector{Union{Missing, Float64}}. Julia 1.11 and later can.",
    )

    """
        open_shadow_gap!(shadow, primal, first, added)

    In an augmented forward pass, before Julia makes room for `added` elements behind the first `first` ones of `primal`: make
    `shadow` longer at its end, with zeros for the numbers there, and move all but the numbers as Julia moves the elements.
    """
    function open_shadow_gap!(shadow::Vector, primal, first::Int, added::Int)
        shadow === primal && return nothing
        stores_bits_union(shadow) && refuse_shifted_union()
        n = shifted_elements(shadow)[2]
        # Julia raises the error for a wrong position.
        0 <= first <= n && added >= 0 || return nothing
        # Without new elements, too, Julia gives a vector memory of its own if it shares it.
        ccall(:jl_array_grow_end, Cvoid, (Any, UInt), shadow, added)
        added == 0 && return nothing
        GC.@preserve shadow begin
            data, _, elsz = shifted_elements(shadow)
            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), data + n * elsz, 0, added * elsz)
            beside = shifted_places(shadow, elsz)
            if !isempty(beside)
                gap = data + first * elsz
                copy_beside_numbers!(gap + added * elsz, gap, n - first, elsz, beside)
                clear_beside_numbers!(gap, added, elsz, beside)
            end
        end
        return nothing
    end
    open_shadow_gap!(shadow, primal, first, added) = nothing

    """
        undo_shadow_gap!(shadow, primal, first, added, lane, moved)

    The reverse of `open_shadow_gap!`: move the derivatives of the elements behind the new ones back to their old positions, make
    `shadow` as long as it was, and restore the storage that `relocate_grown_shadow!` moved it from.
    """
    function undo_shadow_gap!(shadow::Vector, primal, first::Int, added::Int, lane::Int, moved)
        shadow === primal && return nothing
        GC.@preserve shadow begin
            data, n, elsz = shifted_elements(shadow)
            gap = data + first * elsz
            copy_whole_elements!(gap, gap + added * elsz, n - first - added, elsz)
        end
        ccall(:jl_array_del_end, Cvoid, (Any, UInt), shadow, added)
        @inline restore_grown_shadow!(shadow, lane, moved)
        return nothing
    end
    undo_shadow_gap!(shadow, primal, first, added, lane, moved) = nothing

    # Let the `count` elements behind the first `first` ones change places with those behind them, or back. The numbers stay where
    # they are if `beside` says which bytes hold none.
    #
    # Another thread can start the collector meanwhile, when the references of the first ones are only in `kept`. So `kept` is an
    # array of the same type, which the collector looks through, and both arrays tell it about the references that they get.
    function rotate_elements!(shadow::Vector, first::Int, count::Int, back::Bool, beside::Union{Nothing, Vector{Tuple{Int, Int}}})
        kept = ccall(:jl_alloc_array_1d, Any, (Any, Int), typeof(shadow), count)::typeof(shadow)
        GC.@preserve shadow kept begin
            data, n, elsz = shifted_elements(shadow)
            buffer = shifted_elements(kept)[1]
            references = array_field(shadow, UInt16, ARRAY_FLAGS_FIELD) & ARRAY_POINTERS != 0
            place, last = data + first * elsz, data + (n - count) * elsz
            from, to = back ? (last, place) : (place, last)
            behind = place + count * elsz
            target, source = back ? (behind, place) : (place, behind)
            if beside === nothing
                copy_whole_elements!(buffer, from, count, elsz)
                references && mark_array_again!(kept)
                copy_whole_elements!(target, source, n - first - count, elsz)
                copy_whole_elements!(to, buffer, count, elsz)
            else
                copy_beside_numbers!(buffer, from, count, elsz, beside)
                references && mark_array_again!(kept)
                copy_beside_numbers!(target, source, n - first - count, elsz, beside)
                copy_beside_numbers!(to, buffer, count, elsz, beside)
            end
            references && mark_array_again!(shadow)
        end
        return nothing
    end

    """
        close_shadow_gap!(shadow, primal, first, removed, lane, earlier)

    In an augmented forward pass, before Julia removes `removed` elements behind the first `first` ones of `primal`: move all but
    the numbers as Julia moves the elements, and make `shadow` shorter at its end. Return a record of the references of the
    removed elements, linked to `earlier` as in `relocate_grown_shadow!`, or `earlier` if they have none.
    """
    function close_shadow_gap!(shadow::Vector, primal, first::Int, removed::Int, lane::Int, earlier)
        earlier = earlier::GrownShadowStorage
        shadow === primal && return earlier
        stores_bits_union(shadow) && refuse_shifted_union()
        _, n, elsz = shifted_elements(shadow)
        # Julia raises the error for a wrong position.
        0 <= first <= n - removed && removed >= 0 || return earlier
        # References alone can still be in memory that another array uses, too, such as the shadow of `m` for `vec(m)`. Let Julia
        # copy them, as it does for `primal`.
        ccall(:jl_array_del_end, Cvoid, (Any, UInt), shadow, 0)
        removed == 0 && return earlier
        beside = shifted_places(shadow, elsz)
        isempty(beside) || rotate_elements!(shadow, first, removed, false, beside)
        saved = @inline save_deleted_elements(shadow, primal, removed, lane, earlier)
        ccall(:jl_array_del_end, Cvoid, (Any, UInt), shadow, removed)
        return saved
    end
    close_shadow_gap!(shadow, primal, first, removed, lane, earlier) = earlier

    """
        undo_closed_gap!(shadow, primal, first, removed, lane, saved)

    The reverse of `close_shadow_gap!`: make `shadow` as long as it was, move the derivatives of the elements behind the removed
    ones back to their old positions, leave zeros and the old references for the removed ones, and restore the storage that
    `relocate_grown_shadow!` moved it from.
    """
    function undo_closed_gap!(shadow::Vector, primal, first::Int, removed::Int, lane::Int, saved)
        shadow === primal && return nothing
        ccall(:jl_array_grow_end, Cvoid, (Any, UInt), shadow, removed)
        GC.@preserve shadow begin
            data, n, elsz = shifted_elements(shadow)
            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), data + (n - removed) * elsz, 0, removed * elsz)
        end
        @inline restore_deleted_elements!(shadow, lane, saved)
        rotate_elements!(shadow, first, removed, true, nothing)
        @inline restore_grown_shadow!(shadow, lane, saved)
        return nothing
    end
    undo_closed_gap!(shadow, primal, first, removed, lane, saved) = nothing

    # An outer Forward derivative changes each tangent of a shadow in the same way (see `grown_shadow_tangents`).
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, f::Const{typeof(open_shadow_gap!)}, ::Type{RT},
            shadow::Annotation, primal::Annotation, first::Annotation, added::Annotation,
        ) where {RT}
        f.val(shadow.val, primal.val, first.val, added.val)
        tangents = grown_shadow_tangents(shadow)
        for w in eachindex(tangents)
            tangents[w] === shadow.val && continue
            f.val(tangents[w], grown_shadow_tangent(primal, w), first.val, added.val)
        end
        return nothing
    end
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, f::Const{typeof(close_shadow_gap!)}, ::Type{RT},
            shadow::Annotation, primal::Annotation, first::Annotation, removed::Annotation, lane::Annotation, earlier::Annotation,
        ) where {RT}
        saved = f.val(shadow.val, primal.val, first.val, removed.val, lane.val, earlier.val)
        tangents = grown_shadow_tangents(shadow)
        for w in eachindex(tangents)
            tangents[w] === shadow.val && continue
            saved = f.val(tangents[w], grown_shadow_tangent(primal, w), first.val, removed.val, lane.val, saved)
        end
        return EnzymeRules.needs_primal(config) ? saved : nothing
    end
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, f::Const{<:Union{typeof(undo_shadow_gap!), typeof(undo_closed_gap!)}}, ::Type{RT},
            shadow::Annotation, primal::Annotation, first::Annotation, count::Annotation, lane::Annotation, record::Annotation,
        ) where {RT}
        f.val(shadow.val, primal.val, first.val, count.val, lane.val, record.val)
        tangents = grown_shadow_tangents(shadow)
        for w in eachindex(tangents)
            tangents[w] === shadow.val && continue
            f.val(tangents[w], grown_shadow_tangent(primal, w), first.val, count.val, lane.val, record.val)
        end
        return nothing
    end
end
