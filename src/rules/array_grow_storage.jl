# Julia 1.10: keep a growing shadow vector's adjoints where earlier reverse code finds them.
#
# `jl_array_grow_end` moves a vector to new storage once its capacity runs out. The reverse
# code of an instruction before the grow can address the shadow's old storage directly: a
# pointer the derivative kept from before the grow, or one a callee's tape holds (the
# `memmove` of `x[1:k]`'s `copyto!`). The reverse code after the grow and anything that
# reads the header in the reverse pass (`jl_array_copy`'s rule, a loop that recomputes its
# addresses) uses the new storage instead. So the adjoints of the retained elements must move
# back to the old storage when the grow is reversed, and the old storage must still exist.
#
# The augmented forward of a grow that must move the shadow therefore moves it itself
# (`relocate_grown_shadow!`): into a `malloc` buffer the shadow manages (`how` 2, not
# aligned, so Julia's own later resizes `realloc` it), registered with nobody, while the old
# storage stays alive. Inline storage lives in the array object; a GC buffer is kept by a
# private array that marks it; `malloc` storage the shadow managed is simply not freed;
# storage another object owns is kept by keeping that object. The reverse of the grow
# (`restore_grown_shadow!`) copies the retained adjoints back, frees the buffer and restores
# the header, so the reverse code before the grow and every header read see the old storage
# again, as they would have without the move. This is the Julia 1.10 counterpart of
# `src/internal_rules/array_storage.jl`, which restores a 1.11+ vector's `MemoryRef`.
#
# A forward pass whose reverse never runs (a split forward pass whose tape is dropped) leaves
# the shadow on its buffer and leaks one of the two: the old storage when the shadow managed
# `malloc` storage before (the shadow stays registered, so the collector frees the buffer
# with it), the buffer otherwise. Storage of isbits unions, of pointers without numbers beside
# them, or of shared data is left to Julia as before.
#
# The elements can hold references beside their numbers, such as the array in
# `struct P; w::Float64; v::Vector{Float64}; end`. The old storage then keeps its references for the
# reverse pass, and a private array marks what they refer to. Only the numbers move back. Julia
# deletes the references of the elements that `jl_array_del_end` removes, so these are saved, too.
#
# The derivative calls these helpers without run-time dispatch where it can
# (`grown_shadow_relocation` in `src/rules/llvmrules.jl`): a vector whose element type is known
# and holds no numbers inline never moves here, so a grow of it calls nothing, one of another known
# element type calls the helpers compiled for it, and one whose element type is not known (read
# from a `Ref{Any}`) calls them compiled for `Vector`. So the helpers read what depends on the
# element type from the vector itself, and the two that take a vector from another helper are
# inlined there: Julia dispatches a call with an argument of the abstract type `Vector`.
#
# One tape value serves every batch lane: the record of each lane the grow moved, linked to
# those of the lanes before it, whichever way the augmented forward pass and the reverse pass
# each call the helpers. A chain ends at `NO_GROWN_SHADOW_STORAGE`, so a record always has the
# one concrete type, which an outer derivative of the helpers' calls needs (see their forward
# rules below).
@static if VERSION < v"1.11-"

    # Julia 1.10's `jl_array_t` header (src/julia.h): data, length, flags, elsize,
    # offset, nrows, maxsize; the owner pointer of a 1-d array with `how` 3 follows it.
    const ARRAY_LENGTH_FIELD = sizeof(Ptr{Cvoid})
    const ARRAY_FLAGS_FIELD = 2 * sizeof(Ptr{Cvoid})
    const ARRAY_ELSIZE_FIELD = ARRAY_FLAGS_FIELD + 2
    const ARRAY_OFFSET_FIELD = ARRAY_FLAGS_FIELD + 4
    const ARRAY_NROWS_FIELD = ARRAY_FLAGS_FIELD + 8
    const ARRAY_MAXSIZE_FIELD = ARRAY_NROWS_FIELD + sizeof(Csize_t)
    const ARRAY_OWNER_FIELD = ARRAY_MAXSIZE_FIELD + sizeof(Csize_t)
    # `jl_array_flags_t`: how:2, ndims:9, pooled:1, ptrarray:1, hasptr:1, isshared:1, isaligned:1.
    const ARRAY_HOW = 0x0003
    const ARRAY_DIMENSIONS = 0x07fc
    const ARRAY_ONE_DIMENSION = 0x0004
    const ARRAY_POINTERS = 0x3000
    const ARRAY_PTRARRAY = 0x1000
    const ARRAY_ISSHARED = 0x4000
    const ARRAY_ISALIGNED = 0x8000

    # What the reverse of a grow needs to put the shadow back on the storage it had.
    mutable struct GrownShadowStorage
        data::Ptr{Cvoid}
        offset::UInt32
        flags::UInt16
        maxsize::UInt
        retained::UInt
        # Keeps that storage alive until then (an array marking its GC buffer, or its owner).
        keep::Any
        # The batch lane of the shadow (from 1), the shadow itself (its address: an outer
        # derivative's tangents of the shadow add their records to the same chain, under the
        # same lane), and the record of the lanes before it this grow moved.
        lane::Int
        array::Ptr{Cvoid}
        next::GrownShadowStorage
        GrownShadowStorage(data, offset, flags, maxsize, retained, keep, lane, array, next) =
            new(data, offset, flags, maxsize, retained, keep, lane, array, next)
        # The end of every chain: the record of no lane.
        GrownShadowStorage() = new(C_NULL, 0, 0, 0, 0, nothing, 0, C_NULL)
    end
    const NO_GROWN_SHADOW_STORAGE = GrownShadowStorage()
    # A derivative refers to it by name, as to the other values Enzyme knows when it loads.
    JuliaEnzymeNameMap["enz_no_grown_shadow_storage"] = NO_GROWN_SHADOW_STORAGE

    array_field(a::Array, ::Type{T}, field) where {T} = unsafe_load(Ptr{T}(pointer_from_objref(a) + field))
    set_array_field!(a::Array, field, value) = unsafe_store!(Ptr{typeof(value)}(pointer_from_objref(a) + field), value)

    # Julia 1.10's growth policy (`overallocation` in src/array.c).
    function grown_capacity(maxsize::UInt)
        maxsize < 8 && return UInt(8)
        exp2 = 8 * sizeof(UInt) - leading_zeros(maxsize)
        return maxsize + (UInt(1) << (exp2 * 7 ÷ 8)) * 4 + maxsize ÷ 8
    end

    # Whether the elements of `a` are stored as a bits union, with selector bytes behind them.
    function stores_bits_union(a::Vector)
        T = (typeof(a)::DataType).parameters[1]
        return T isa Union && Base.allocatedinline(T)
    end

    # Where the numbers in an element are, for a vector whose elements hold numbers beside references. `nothing` for all other
    # vectors. It does not dispatch, also if the derivative does not know the type of `a`.
    const ElementPlaces = Union{Nothing, Vector{Tuple{Int, DataType}}}
    # With an argument other than `Any`, Julia would look for the compiled function at run time.
    @inline element_type_unknown(a) = Base.inferencebarrier((typeof(a)::DataType).parameters[1])
    @inline element_places(a::Vector) =
        array_field(a, UInt16, ARRAY_FLAGS_FIELD) & ARRAY_POINTERS == 0 ? nothing : element_type_places(element_type_unknown(a))
    @noinline function element_type_places(@nospecialize(T))::ElementPlaces
        T isa DataType || return nothing
        return Interpreter.holds_references(T) ? number_places(T) : nothing
    end
    function copy_places!(to::Ptr{Cvoid}, from::Ptr{Cvoid}, n::UInt, elsz::UInt, places::Vector{Tuple{Int, DataType}})
        for k in 0:(Int(n) - 1), (offset, F) in places
            at = k * Int(elsz) + offset
            unsafe_copyto!(Ptr{UInt8}(to + at), Ptr{UInt8}(from + at), Core.sizeof(F))
        end
        return nothing
    end
    function clear_places!(to::Ptr{Cvoid}, n::UInt, elsz::UInt, places::Vector{Tuple{Int, DataType}})
        for k in 0:(Int(n) - 1), (offset, F) in places
            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), to + k * Int(elsz) + offset, 0, Core.sizeof(F))
        end
        return nothing
    end
    # Where the numbers in the elements of any vector are. As `element_places`, this does not dispatch.
    @noinline function all_number_places(@nospecialize(T))::Vector{Tuple{Int, DataType}}
        places = Tuple{Int, DataType}[]
        T isa DataType || return places
        if T <: Base.IEEEFloat
            push!(places, (0, T))
        elseif Base.allocatedinline(T)
            number_places!(places, T, 0)
        end
        return places
    end
    @inline number_places_in(a) = all_number_places(element_type_unknown(a))
    function add_places!(to::Ptr{Cvoid}, from::Ptr{Cvoid}, n::UInt, elsz::UInt, places::Vector{Tuple{Int, DataType}})
        for k in 0:(Int(n) - 1), (offset, F) in places
            at = k * Int(elsz) + offset
            if F === Float64
                add_number!(Ptr{Float64}(to + at), Ptr{Float64}(from + at))
            elseif F === Float32
                add_number!(Ptr{Float32}(to + at), Ptr{Float32}(from + at))
            else
                add_number!(Ptr{Float16}(to + at), Ptr{Float16}(from + at))
            end
        end
        return nothing
    end
    @inline add_number!(to::Ptr{F}, from::Ptr{F}) where {F} = unsafe_store!(to, unsafe_load(to) + unsafe_load(from))
    function places_are_zero(from::Ptr{Cvoid}, n::UInt, elsz::UInt, places::Vector{Tuple{Int, DataType}})::Bool
        for k in 0:(Int(n) - 1), (offset, F) in places
            at = from + k * Int(elsz) + offset
            zero = F === Float64 ? iszero(unsafe_load(Ptr{Float64}(at))) :
                F === Float32 ? iszero(unsafe_load(Ptr{Float32}(at))) : iszero(unsafe_load(Ptr{Float16}(at)))
            zero || return false
        end
        return true
    end

    # Whether the last `count` elements hold no seeds. Most vectors have none, and a program can take one element after the other
    # from a long one. This knows the type of the elements, so it needs no list of places, which takes memory.
    @inline function last_numbers_are_zero(shadow::Vector{T}, count::Int) where {T}
        T isa DataType && Base.allocatedinline(T) || return true
        n, zeros = length(shadow), true
        GC.@preserve shadow for k in max(0, n - count):(n - 1)
            zeros &= zero_numbers_at(Ptr{Cvoid}(pointer(shadow)) + k * Base.elsize(shadow), T)
        end
        return zeros
    end
    last_numbers_are_zero(shadow, count::Int) = true

    # `hide_output_seeds!` and `restore_output_seeds!` for a vector whose elements hold numbers, but are none. The type of the
    # elements can be unknown to the derivative, so no call here depends on it. A caller passes `Base.inferencebarrier(shadow)`:
    # with a type other than `Any`, Julia would look for the compiled function at run time. The seeds of what an element refers to
    # are elsewhere, and its integers are no seeds.
    @noinline function hide_record_seeds!(@nospecialize(shadow), removed::Int)
        shadow isa Vector || return nothing
        state = growth_state()
        state isa Union{GrowthActive, OutputSeeds} || return nothing
        places = number_places_in(shadow)
        isempty(places) && return nothing
        GC.@preserve shadow begin
            n, elsz = array_field(shadow, UInt, ARRAY_NROWS_FIELD), UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
            0 < removed <= n || return nothing
            last = array_field(shadow, Ptr{Cvoid}, 0) + (n - UInt(removed)) * elsz
            places_are_zero(last, UInt(removed), elsz, places) && return nothing
            seeds = shared_output_seeds!()::OutputSeeds
            found = Base.@lock seeds.lock get(seeds.data, shadow, nothing)
            if found === nothing
                snapshot = ccall(:jl_array_copy, Any, (Any,), shadow)::Vector
                Base.@lock seeds.lock begin
                    @inline setindex!(seeds.data, snapshot, shadow)
                end
            end
            clear_places!(last, UInt(removed), elsz, places)
        end
        return nothing
    end
    @noinline function restore_record_seeds!(@nospecialize(shadow), added::Int)
        shadow isa Vector || return nothing
        state = growth_state()
        state isa OutputSeeds || return nothing
        saved = Base.@lock state.lock get(state.data, shadow, nothing)
        saved === nothing && return nothing
        saved = saved::Vector
        places = number_places_in(shadow)
        GC.@preserve shadow saved begin
            elsz = UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
            n = Int(array_field(shadow, UInt, ARRAY_NROWS_FIELD))
            first, last = n - added, min(n, Int(array_field(saved, UInt, ARRAY_NROWS_FIELD)))
            0 <= first < last || return nothing
            to, from = array_field(shadow, Ptr{Cvoid}, 0) + first * elsz, array_field(saved, Ptr{Cvoid}, 0) + first * elsz
            copy_places!(to, from, UInt(last - first), elsz, places)
        end
        return nothing
    end
    # An old array now refers to storage or objects that the collector may not have reached through it: queue it to be marked again
    # (`jl_gc_wb_back`).
    @inline function mark_array_again!(a::Vector)
        tag = unsafe_load(Ptr{UInt}(pointer_from_objref(a) - sizeof(UInt)))
        tag & 0x03 == 0x03 && ccall(:jl_gc_queue_root, Cvoid, (Any,), a)
        return nothing
    end

    # A private array that marks the GC buffer `data` points into, as the shadow did, and what its first `n` elements refer to.
    # With another `how` than 1, it does not own the storage, and only does the latter.
    @inline function gc_buffer_keeper(shadow::Vector, data::Ptr{Cvoid}, offset::UInt32, maxsize::UInt, n::UInt, how::UInt16)
        # `Vector{T}(undef, 0)` for the shadow's element type `T`, known when compiling or not.
        keeper = ccall(:jl_alloc_array_1d, Any, (Any, Int), typeof(shadow), 0)::typeof(shadow)
        GC.@preserve keeper begin
            set_array_field!(keeper, ARRAY_OFFSET_FIELD, offset)
            set_array_field!(keeper, ARRAY_MAXSIZE_FIELD, maxsize)
            set_array_field!(keeper, 0, data)
            flags = array_field(keeper, UInt16, ARRAY_FLAGS_FIELD)
            set_array_field!(keeper, ARRAY_FLAGS_FIELD, (flags & ~ARRAY_HOW) | how)
            if flags & ARRAY_POINTERS != 0
                set_array_field!(keeper, ARRAY_LENGTH_FIELD, n)
                set_array_field!(keeper, ARRAY_NROWS_FIELD, n)
            end
        end
        return keeper
    end

    # These element types contain only floating fields. Extending their
    # shadows with zero bytes needs neither a constructor nor a write barrier.
    const FloatRecordVector{T} = Union{Vector{Complex{T}}, Vector{NTuple{N, T}} where {N}}
    const LegacyRecordVector = Union{FloatRecordVector{Float16}, FloatRecordVector{Float32}, FloatRecordVector{Float64}}
    const LegacyWorkspaceVector = Union{FloatWorkspaceVector, LegacyRecordVector}

    function track_workspace_length!(shadow, primal)
        shadow isa LegacyWorkspaceVector || return nothing
        n = length(primal)
        if length(shadow) < n
            if shadow isa FloatWorkspaceVector
                remember_grown_vector!(shadow, n)
            else
                remember_grown_vector!(RecordWorkspace(shadow), n)
            end
        end
        return nothing
    end

    @inline function trim_workspace!(shadow::Vector, primal::Vector)
        shadow isa LegacyWorkspaceVector || return nothing
        extra = length(shadow) - length(primal)
        extra > 0 && Base._deleteend!(shadow, extra)
        return nothing
    end

    # In place of the array that owns the memory of a shadow, and keeps it alive: the derivative has made this shadow itself, as
    # for `v = vec(m)`. The caller does not know it, so numbers in that memory before the reverse pass are weights of `m`.
    mutable struct ReshapedShadow
        const owner::Any
    end

    """
        mark_reshaped_shadow!(shadow, primal)

    In an augmented forward pass, after `jl_reshape_array` has made `shadow` of another shadow: let `relocate_grown_shadow!` know.
    A store of a reference tells the collector about the owner of the memory. So the owner stays if the elements hold references.
    """
    function mark_reshaped_shadow!(shadow::Vector, primal)
        shadow === primal && return nothing
        GC.@preserve shadow begin
            flags = array_field(shadow, UInt16, ARRAY_FLAGS_FIELD)
            # A derivative that does not know the type passes arrays with more dimensions, too. They cannot change their length.
            flags & ARRAY_DIMENSIONS == ARRAY_ONE_DIMENSION || return nothing
            flags & ARRAY_HOW == 0x0003 && flags & ARRAY_POINTERS == 0 || return nothing
            owner = unsafe_pointer_to_objref(array_field(shadow, Ptr{Cvoid}, ARRAY_OWNER_FIELD))
            owner isa Union{String, ReshapedShadow} && return nothing
            made = ReshapedShadow(owner)
            GC.@preserve made begin
                set_array_field!(shadow, ARRAY_OWNER_FIELD, pointer_from_objref(made))
                mark_array_again!(shadow)
            end
        end
        return nothing
    end
    mark_reshaped_shadow!(shadow, primal) = nothing

    @noinline refuse_shared_weights(@nospecialize(T)) = error(
        "Enzyme cannot tell to which array the derivatives in the shadow of a $T belong: to this vector, which now changes its ",
        "length, or to an array that it shared its memory with, such as `m` for `vec(m)`. Pass a copy of the vector or shadows ",
        "that hold only zeros, or use Julia 1.11 or later.",
    )

    """
        relocate_grown_shadow!(shadow, primal, inc, lane, earlier)

    Before `jl_array_grow_end(shadow, inc)` in an augmented forward pass, for the shadow of
    batch lane `lane`: when the shadow must move to grow, move it here and return the record
    `restore_grown_shadow!` needs, linked to `earlier` (the record of the lanes before it, or
    `NO_GROWN_SHADOW_STORAGE`). Else return `earlier` and leave the grow to Julia.

    A vector that shares its memory with another array, such as `vec(m)`, gets memory of its own from Julia when its length
    changes. Its shadow does so here, also for `inc == 0`, before a function makes the vector shorter. What the reverse pass
    then adds there belongs to the elements of both arrays, so `restore_grown_shadow!` adds it to the shared memory.
    """
    function relocate_grown_shadow!(shadow::Vector, primal, inc::Int, lane::Int, earlier)
        # A derivative may pass the record untyped; the result's type is that of a record.
        earlier = earlier::GrownShadowStorage
        # A constant vector under runtime activity is its own shadow, grown by the primal.
        shadow === primal && return earlier
        # A slot can leave both arguments typed only as Vector. Inline
        # here too so this helper never needs dynamic dispatch in a loop.
        @inline trim_workspace!(shadow, primal)
        stores_bits_union(shadow) && return earlier
        GC.@preserve shadow begin
            flags = array_field(shadow, UInt16, ARRAY_FLAGS_FIELD)
            shared = flags & ARRAY_ISSHARED != 0
            # Julia raises an error for the array that owns the memory.
            shared && flags & ARRAY_HOW != 0x0003 && return earlier
            references = flags & ARRAY_POINTERS != 0
            offset = array_field(shadow, UInt32, ARRAY_OFFSET_FIELD)
            n = array_field(shadow, UInt, ARRAY_NROWS_FIELD)
            maxsize = array_field(shadow, UInt, ARRAY_MAXSIZE_FIELD)
            needed = offset + n + UInt(inc)
            !shared && needed <= maxsize && return earlier
            references && element_places(shadow) === nothing && return earlier
            how = flags & ARRAY_HOW
            data = array_field(shadow, Ptr{Cvoid}, 0)
            elsz = UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
            made_here = false
            keep = if how == 0x0001
                gc_buffer_keeper(shadow, data, offset, maxsize, n, 0x0001)
            elseif how == 0x0003
                owner = unsafe_pointer_to_objref(array_field(shadow, Ptr{Cvoid}, ARRAY_OWNER_FIELD))
                # Julia reallocates a String it shares in place of the old one.
                owner isa String && return earlier
                made_here = owner isa ReshapedShadow
                references ? Any[owner, gc_buffer_keeper(shadow, data, offset, maxsize, n, 0x0002)] : owner
            elseif references
                keeper = gc_buffer_keeper(shadow, data, offset, maxsize, n, 0x0002)
                # The elements of a small array can be a part of the array object itself.
                how == 0 ? Any[shadow, keeper] : keeper
            else
                nothing
            end
            places = shared ? number_places_in(shadow) : nothing
            places !== nothing && references && !places_are_zero(data, n, elsz, places) && refuse_shared_weights(typeof(shadow))
            capacity = needed <= maxsize ? maxsize : max(grown_capacity(maxsize), needed)
            # Julia keeps a NUL after byte arrays.
            nbytes = capacity * elsz + (elsz == 1 ? UInt(1) : UInt(0))
            buffer = Libc.malloc(nbytes)
            buffer == C_NULL && throw(OutOfMemoryError())
            elsz == 1 && unsafe_store!(Ptr{UInt8}(buffer + nbytes - 1), 0x00)
            moved = buffer + offset * elsz
            unsafe_copyto!(Ptr{UInt8}(moved), Ptr{UInt8}(data), n * elsz)
            # Weights that the caller has put there belong to this vector if it is the caller's, else to the other array.
            places === nothing || clear_places!(made_here ? moved : data, n, elsz, places)
            set_array_field!(shadow, 0, moved)
            set_array_field!(shadow, ARRAY_MAXSIZE_FIELD, capacity)
            set_array_field!(shadow, ARRAY_FLAGS_FIELD, (flags & ~(ARRAY_HOW | ARRAY_ISALIGNED | ARRAY_ISSHARED)) | 0x0002)
            # The collector has looked for the references in shared memory through its owner until now.
            references && mark_array_again!(shadow)
        end
        return GrownShadowStorage(data, offset, flags, maxsize, n, keep, lane, pointer_from_objref(shadow), earlier)
    end
    relocate_grown_shadow!(shadow, primal, inc, lane, earlier) = earlier

    """
        separate_hinted_shadow!(shadow, primal, hint, lane, earlier)

    Before `jl_array_sizehint(primal, hint)` in an augmented forward pass: if Julia gives `primal` memory of its own there, do the
    same for `shadow`, as `relocate_grown_shadow!` does. A hint that needs no more room leaves the memory shared.
    """
    function separate_hinted_shadow!(shadow::Vector, primal, hint::Int, lane::Int, earlier)
        earlier = earlier::GrownShadowStorage
        shadow === primal && return earlier
        GC.@preserve shadow primal begin
            array_field(shadow, UInt16, ARRAY_FLAGS_FIELD) & (ARRAY_ISSHARED | ARRAY_HOW) == ARRAY_ISSHARED | 0x0003 || return earlier
            used = array_field(primal, UInt32, ARRAY_OFFSET_FIELD) + array_field(primal, UInt, ARRAY_NROWS_FIELD)
            max(hint % UInt, used) > array_field(primal, UInt, ARRAY_MAXSIZE_FIELD) || return earlier
        end
        separate = relocate_grown_shadow!(shadow, primal, 0, lane, earlier)
        # Vectors of nothing but references. The derivatives are in what these refer to, so there is nothing to put back.
        separate === earlier && ccall(:jl_array_grow_end, Cvoid, (Any, UInt), shadow, 0)
        return separate
    end
    separate_hinted_shadow!(shadow, primal, hint, lane, earlier) = earlier

    """
        restore_grown_shadow!(shadow, lane, moved)

    After the reverse of the grow restored the shadow's length: if the record `moved` holds one
    for `shadow` in batch lane `lane`, move the retained elements' adjoints back to the storage
    `relocate_grown_shadow!` moved the shadow from, free the storage it moved it to, and
    restore the header.
    """
    function restore_grown_shadow!(shadow::Vector, lane::Int, moved)
        moved = moved::GrownShadowStorage
        while moved !== NO_GROWN_SHADOW_STORAGE
            # A record of deleted elements has no storage.
            moved.lane == lane && moved.array == pointer_from_objref(shadow) && moved.data != C_NULL &&
                return restore_grown_storage!(shadow, moved)
            moved = moved.next
        end
        return nothing
    end
    restore_grown_shadow!(shadow, lane, moved) = nothing

    @inline function restore_grown_storage!(shadow::Vector, saved::GrownShadowStorage)
        GC.@preserve shadow saved begin
            elsz = UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
            data = array_field(shadow, Ptr{Cvoid}, 0)
            offset = array_field(shadow, UInt32, ARRAY_OFFSET_FIELD)
            flags = array_field(shadow, UInt16, ARRAY_FLAGS_FIELD)
            places = element_places(shadow)
            if saved.flags & ARRAY_ISSHARED != 0
                add_places!(saved.data, data, saved.retained, elsz, number_places_in(shadow))
            elseif places !== nothing
                copy_places!(saved.data, data, saved.retained, elsz, places)
            else
                unsafe_copyto!(Ptr{UInt8}(saved.data), Ptr{UInt8}(data), saved.retained * elsz)
            end
            # Julia only reallocates the buffer in place of the one moved to (`how` stays 2).
            flags & ARRAY_HOW == 0x0002 && Libc.free(data - offset * elsz)
            set_array_field!(shadow, 0, saved.data)
            set_array_field!(shadow, ARRAY_OFFSET_FIELD, saved.offset)
            set_array_field!(shadow, ARRAY_MAXSIZE_FIELD, saved.maxsize)
            set_array_field!(shadow, ARRAY_FLAGS_FIELD, saved.flags)
            set_array_field!(shadow, ARRAY_LENGTH_FIELD, saved.retained)
            set_array_field!(shadow, ARRAY_NROWS_FIELD, saved.retained)
            how = saved.flags & ARRAY_HOW
            # The collector may only have reached the storage through `saved.keep`.
            (how == 0x0001 || how == 0x0003 || places !== nothing) && mark_array_again!(shadow)
        end
        return nothing
    end

    """
        save_deleted_elements(shadow, primal, removed, lane, earlier)

    Before `jl_array_del_end(shadow, removed)` in an augmented forward pass: if the elements hold references,
    return a record of the elements that it deletes, with zeros for the numbers beside them, linked to `earlier` as in `relocate_grown_shadow!`. Else return `earlier`.
    """
    function save_deleted_elements(shadow::Vector, primal, removed::Int, lane::Int, earlier)
        earlier = earlier::GrownShadowStorage
        shadow === primal && return earlier
        GC.@preserve shadow begin
            places = element_places(shadow)
            n = array_field(shadow, UInt, ARRAY_NROWS_FIELD)
            array_field(shadow, UInt16, ARRAY_FLAGS_FIELD) & ARRAY_POINTERS == 0 && return earlier
            0 < removed <= n || return earlier
            deleted = ccall(:jl_alloc_array_1d, Any, (Any, Int), typeof(shadow), removed)::typeof(shadow)
            GC.@preserve deleted begin
                elsz = UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
                to, from = array_field(deleted, Ptr{Cvoid}, 0), array_field(shadow, Ptr{Cvoid}, 0) + (n - removed) * elsz
                # `deleted` is new, so this needs no write barrier.
                unsafe_copyto!(Ptr{UInt8}(to), Ptr{UInt8}(from), removed * elsz)
                places === nothing || clear_places!(to, UInt(removed), elsz, places)
            end
        end
        return GrownShadowStorage(C_NULL, 0, 0, 0, n, deleted, lane, pointer_from_objref(shadow), earlier)
    end
    save_deleted_elements(shadow, primal, removed, lane, earlier) = earlier

    """
        restore_deleted_elements!(shadow, lane, saved)

    After the reverse of `jl_array_del_end` has given `shadow` its length back: put what `save_deleted_elements` saved for it there.
    """
    function restore_deleted_elements!(shadow::Vector, lane::Int, saved)
        saved = saved::GrownShadowStorage
        while saved !== NO_GROWN_SHADOW_STORAGE
            if saved.lane == lane && saved.array == pointer_from_objref(shadow) && saved.data == C_NULL
                deleted = saved.keep::typeof(shadow)
                GC.@preserve shadow deleted begin
                    elsz = UInt(array_field(shadow, UInt16, ARRAY_ELSIZE_FIELD))
                    n = array_field(deleted, UInt, ARRAY_NROWS_FIELD)
                    to, from = array_field(shadow, Ptr{Cvoid}, 0) + (saved.retained - n) * elsz, array_field(deleted, Ptr{Cvoid}, 0)
                    unsafe_copyto!(Ptr{UInt8}(to), Ptr{UInt8}(from), n * elsz)
                    mark_array_again!(shadow)
                end
                return nothing
            end
            saved = saved.next
        end
        return nothing
    end
    restore_deleted_elements!(shadow, lane, saved) = nothing

    # An outer Forward derivative of a derivative that calls these helpers (Forward over Reverse,
    # a Hessian-vector product) gives each shadow vector a tangent vector of its own, which
    # `jl_array_grow_end`'s and `jl_array_del_end`'s forward rules grow and shrink with it. The
    # outer tangents of the pointers that reverse code before the grow keeps name the tangent's
    # old storage, so the tangent must move away and come back exactly like the shadow: the rules
    # below call the helpers on each tangent too. A tangent's records join the shadow's chain
    # under the same lane, so they reach `restore_grown_shadow!` with the shadow's tape value.
    # Differentiating the helpers' bodies instead fails: they compute addresses
    # (IllegalTypeAnalysisException).
    grown_shadow_tangents(::Const) = ()
    grown_shadow_tangents(x::Union{Duplicated, DuplicatedNoNeed}) = (x.dval,)
    grown_shadow_tangents(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}) = x.dval

    grown_shadow_tangent(x::Const, _) = x.val
    grown_shadow_tangent(x::Annotation, w) = grown_shadow_tangents(x)[w]

    # The record needs no tangent of its own: the chain holds the tangents' records already. So
    # its type is inactive, and the rules return only the record and read only its value.
    EnzymeRules.inactive_type(::Type{GrownShadowStorage}) = true

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, f::Const{<:Union{typeof(relocate_grown_shadow!), typeof(separate_hinted_shadow!), typeof(save_deleted_elements)}},
            ::Type{RT},
            shadow::Annotation, primal::Annotation, inc::Annotation, lane::Annotation,
            earlier::Annotation,
        ) where {RT}
        moved = f.val(shadow.val, primal.val, inc.val, lane.val, earlier.val)
        tangents = grown_shadow_tangents(shadow)
        for w in eachindex(tangents)
            tangent = tangents[w]
            # Under runtime activity a constant shadow is its own tangent, moved already.
            tangent === shadow.val && continue
            moved = f.val(
                tangent, grown_shadow_tangent(primal, w), inc.val, lane.val, moved
            )
        end
        return EnzymeRules.needs_primal(config) ? moved : nothing
    end

    # Each tangent is an array that the outer derivative has made of the tangent of the other shadow. An outer Reverse finds this
    # call for each reshaped array, whether it changes its length or not.
    function mark_reshaped_tangents!(shadow::Annotation, primal::Annotation)
        mark_reshaped_shadow!(shadow.val, primal.val)
        tangents = grown_shadow_tangents(shadow)
        for w in eachindex(tangents)
            tangents[w] === shadow.val || mark_reshaped_shadow!(tangents[w], grown_shadow_tangent(primal, w))
        end
        return nothing
    end
    EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, ::Const{typeof(mark_reshaped_shadow!)}, ::Type{RT}, shadow::Annotation, primal::Annotation,
    ) where {RT} = mark_reshaped_tangents!(shadow, primal)
    function EnzymeRules.augmented_primal(
            ::EnzymeRules.RevConfig, ::Const{typeof(mark_reshaped_shadow!)}, ::Type{RT}, shadow::Annotation, primal::Annotation,
        ) where {RT}
        mark_reshaped_tangents!(shadow, primal)
        return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
    end
    EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(mark_reshaped_shadow!)}, ::Type{RT}, tape, shadow::Annotation, primal::Annotation,
    ) where {RT} = (nothing, nothing)

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, f::Const{<:Union{typeof(restore_grown_shadow!), typeof(restore_deleted_elements!)}}, ::Type{RT},
            shadow::Annotation, lane::Annotation, moved::Annotation,
        ) where {RT}
        f.val(shadow.val, lane.val, moved.val)
        for tangent in grown_shadow_tangents(shadow)
            tangent === shadow.val && continue
            f.val(tangent, lane.val, moved.val)
        end
        return nothing
    end

end
