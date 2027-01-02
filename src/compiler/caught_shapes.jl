# Give the shadow of data that changed its shape before an exception the same shape.
#
# Reverse calls a function that always throws without a derivative. If that function first makes a vector longer,
# or puts another array into an object, only the data changes: its shadow keeps the old length and the old array.
# The code after the `catch` then reads and writes behind the end of the shadow. The derivative there was lost
# without an error, and the write could end Julia later.
#
# So where the exception reaches the `catch`, `match_shape!` makes every shadow vector as long as its data, longer or
# shorter, and puts zeros where the shadow holds nothing that fits the data. The function that threw may have computed the
# new numbers from anything. So the reverse pass raises an error if they have a derivative (`lost_derivative`), unless they
# can only be constants. If there is no error, it undoes the change (`undo_shape!`) before it goes on to the code before the
# exception, which used the old memory.

# What `match_shape!` changed: the field or element `place` of `object`, or with 0 the storage of the vector `object`.
struct ShapeChange
    object::Any
    place::Int
    before::Any
end

# Make the shadow `x` of `data` fit it, and note what changed. Returns the data and the shadow of each new part.
function match_shape!(lost, @nospecialize(x), @nospecialize(data), flags::Int)::Vector{Any}
    # The shadow of each object, so that a new part that refers to an older object gets the shadow of that one.
    seen, older, added = IdDict{Any, Any}(), IdDict{Any, Any}(), Any[]
    for (lane, own, shadow) in lost.older
        lane == flags ÷ NOTE_LANE && (older[own] = shadow)
    end
    short, long, missing_parts = compare_shapes!(seen, x, data, older)
    while !isempty(long)
        shadow, own = pop!(long), pop!(long)
        push!(lost.changes, ShapeChange(shadow, 0, shorten_shadow!(shadow, own)))
    end
    isempty(short) && isempty(missing_parts) && return added
    for (own, shadow) in older
        seen[own] = shadow
    end
    while !isempty(short)
        shadow, own = pop!(short), pop!(short)
        n = length(shadow)::Int
        push!(lost.changes, ShapeChange(shadow, 0, lengthen_shadow!(shadow, own)))
        lost.linked |= !isempty(older) && has_references(eltype(own))
        add_zeros!(shadow, own, n, seen)
        add_pair!(added, own, shadow)
    end
    for (shadow, i, part) in missing_parts
        E = stored_type(typeof(shadow))
        F = E === nothing ? fieldtype(typeof(shadow), i) : E
        lost.linked |= !isempty(older)
        zeros = zero_part(F, seen, part)
        has_part(shadow, i) && push!(lost.changes, ShapeChange(shadow, i, read_part(shadow, i)))
        write_part!(shadow, i, zeros)
        # An older object has a derivative of its own, which is not lost.
        (is_inline_union(F) || ismutable(part) && (zeros === part || haskey(older, part))) && continue
        # What the shadow holds now: storing a number can give it a new object.
        now = read_part(shadow, i)
        add_pair!(added, part, now)
        add_slot!(added, shadow, i, now)
    end
    return added
end

# Compare the objects that `data` leads to with their shadows, and add both to `seen`, as far as the shadow `x` fits.
# `older` has the shadows of objects that `data` may refer to now. Returns the vectors with a shadow that is too short and
# those with one that is too long, each behind its shadow, and the fields and elements where a shadow holds nothing that fits.
function compare_shapes!(
        seen::IdDict{Any, Any}, @nospecialize(x), @nospecialize(data), older::IdDict{Any, Any},
    )::Tuple{Vector{Any}, Vector{Any}, Vector{Tuple{Any, Int, Any}}}
    todo, short, long, missing_parts = Any[], Any[], Any[], Tuple{Any, Int, Any}[]
    add_fitting!(todo, x, data) || return short, long, missing_parts
    while !isempty(todo)
        shadow, own = pop!(todo), pop!(todo)
        haskey(seen, own) && continue
        seen[own] = shadow
        T = typeof(own)
        E = stored_type(T)
        n = E === nothing ? fieldcount(T) : min(length(shadow), length(own))::Int
        if E !== nothing && T <: Vector && length(shadow)::Int != length(own)::Int
            push!(n < length(own)::Int ? short : long, own, shadow)
        end
        E === nothing || (has_references(E) || is_inline_union(E)) && (T <: Array || is_plain_array(own)) || continue
        for i in 1:n
            F = E === nothing ? fieldtype(T, i) : E
            has_references(F) || is_inline_union(F) || continue
            has_part(own, i) || continue
            part = read_part(own, i)
            if is_inline_union(F)
                typeof(read_part(shadow, i)) === typeof(part) || push!(missing_parts, (shadow, i, part))
                continue
            end
            if has_part(shadow, i)
                fits = read_part(shadow, i)
                other = ismutable(part) && get(older, part, fits) !== fits
                !other && add_fitting!(todo, fits, part) && continue
            end
            push!(missing_parts, (shadow, i, part))
        end
    end
    return short, long, missing_parts
end

function move_back!(changes::Vector{ShapeChange})::Nothing
    for change in changes
        change.place == 0 && move_back!(change.object, change.before)
    end
    return nothing
end

# Set the derivative of the elements to zero that `changes` added to vectors: they are constants.
function drop_new_elements!(changes::Vector{ShapeChange})::Nothing
    for change in changes
        change.place == 0 && drop_elements!(change.object, old_length(change.object, change.before))
    end
    return nothing
end

function drop_elements!(shadow::Vector, n::Int)::Nothing
    for i in (n + 1):length(shadow)
        isassigned(shadow, i) && (shadow[i] = EnzymeCore.make_zero(shadow[i]))
    end
    return nothing
end

# Undo `changes`, the last one first.
function undo_shape!(changes::Vector{ShapeChange})::Nothing
    while !isempty(changes)
        change = pop!(changes)
        if change.place == 0
            restore_length!(change.object, change.before)
        else
            write_part!(change.object, change.place, change.before)
        end
    end
    return nothing
end

# Add the data `own` and its shadow. One by one: `push!` with two values, and `Any[own, shadow]`, make a tuple of them,
# which holds the number of a shadow such as a boxed `Float64`, and what comes out is a new object with a copy of it.
function add_pair!(todo::Vector{Any}, @nospecialize(own), @nospecialize(shadow))::Nothing
    push!(todo, own)
    push!(todo, shadow)
    return nothing
end

# The field or element `place` of the shadow `object`.
struct ShadowSlot
    object::Any
    place::Int
end

# Add the slot too if it holds the number `x` as an object of its own, not in a `Ref`: a read of the slot in the derivative
# can put a new object there.
function add_slot!(todo::Vector{Any}, @nospecialize(object), i::Int, @nospecialize(x))::Nothing
    ismutable(x) || !has_own_number(typeof(x)) || add_pair!(todo, nothing, ShadowSlot(object, i))
    return nothing
end

# Whether the type `F` of a field or an element stores a value of one of several types without a reference. The shadow
# must hold the same type as the data.
is_inline_union(@nospecialize(F))::Bool = isa(F, Union) && Base.allocatedinline(F) && has_own_number(F)

# Whether `x` can be the shadow of `own` as it is now, but for the length of a vector. Adds the objects in it to `todo`.
function add_fitting!(todo::Vector{Any}, @nospecialize(x), @nospecialize(own))::Bool
    # Constant data can be its own shadow.
    x === own && return true
    T = typeof(own)
    # Enzyme keeps the derivative of a number that is an object of its own in a `Ref`.
    if !ismutabletype(T) && isa(x, Base.RefValue{T})
        return isdefined(x, :x) && add_fitting!(todo, x[], own)
    end
    typeof(x) === T || return false
    T <: Union{Type, Module, Symbol, String, Task, Core.MethodInstance} && return true
    if ismutabletype(T)
        stored_type(T) === nothing || T <: Vector || size(x) == size(own) || return false
        push!(todo, own, x)
        return true
    end
    for i in 1:fieldcount(T)
        has_references(fieldtype(T, i)) && is_field_defined(own, i) || continue
        is_field_defined(x, i) && add_fitting!(todo, read_field(x, i), read_field(own, i)) || return false
    end
    return true
end

has_part(@nospecialize(x), i::Int)::Bool = stored_type(typeof(x)) === nothing ? is_field_defined(x, i) : isassigned(x, i)
read_part(@nospecialize(x), i::Int) = stored_type(typeof(x)) === nothing ? read_field(x, i) : x[i]
function write_part!(@nospecialize(x), i::Int, @nospecialize(part))::Nothing
    if stored_type(typeof(x)) !== nothing
        x[i] = part
    elseif Base.isfieldatomic(typeof(x), i)
        setfield!(x, i, part, :sequentially_consistent)
    else
        setfield!(x, i, part)
    end
    return nothing
end

# The shadow of the new part `own`, which a field or an element of the type `F` holds. A number that is an object of its
# own gets a `Ref`: a read puts a new object in the place of any other, and the check for lost derivatives would not see it.
function zero_part(@nospecialize(F), seen::IdDict, @nospecialize(own))
    T = Core.Typeof(own)
    zeros = EnzymeCore.make_zero(T, seen, own, Val(false))
    boxed = !Base.allocatedinline(F) && !ismutabletype(T) && !guaranteed_nonactive(T)
    return boxed && Base.RefValue{T} <: F ? Base.RefValue{T}(zeros) : make_zero_own(F, zeros)
end

function add_zeros!(shadow::Vector{E}, own::Vector{E}, n::Int, seen::IdDict)::Nothing where {E}
    for i in (n + 1):length(own)
        isassigned(own, i) && (shadow[i] = zero_part(E, seen, own[i]))
    end
    return nothing
end

# Make `shadow` as long as `own` and return what `restore_length!` needs. The shadow gets new memory if the data did, and
# the old memory stays as it is: the reverse pass of the code before the exception may use its address.
@static if VERSION >= v"1.11-"
    function lengthen_shadow!(shadow::Vector{E}, own::Vector{E}) where {E}
        ref, dims, n = shadow.ref, shadow.size, length(shadow)
        first_, old = Base.memoryrefoffset(ref), ref.mem
        if length(old) == length(own.ref.mem) && first_ == Base.memoryrefoffset(own.ref)
            # The data is where it was, and other arrays may share it. Behind the end can be derivatives from before.
            behind = (first_ + n):(first_ + length(own) - 1)
            kept = old[behind]
            setfield!(shadow, :size, (length(own),))
            return (ref, dims, kept, behind)
        end
        memory = typeof(old)(undef, length(own))
        for i in 1:n
            isassigned(shadow, i) && (memory[i] = shadow[i])
        end
        setfield!(shadow, :ref, memoryref(memory))
        setfield!(shadow, :size, (length(own),))
        inside = first_:(first_ + n - 1)
        return (ref, dims, has_own_number(E) ? old[inside] : similar(old, 0), inside)
    end
    # Make `shadow` as short as `own`. What the program then adds to the vector goes to the places behind the end.
    function shorten_shadow!(shadow::Vector, own::Vector)
        ref, dims, n = shadow.ref, shadow.size, length(own)
        first_ = Base.memoryrefoffset(ref)
        behind = (first_ + n):(first_ + length(shadow) - 1)
        kept = ref.mem[behind]
        setfield!(shadow, :size, (n,))
        return (ref, dims, kept, behind)
    end
    did_move(shadow::Vector, before)::Bool = shadow.ref.mem !== before[1].mem
    old_length(shadow::Vector, before)::Int = before[2][1]
    function restore_length!(shadow::Vector, before)::Nothing
        moved = did_move(shadow, before)
        setfield!(shadow, :ref, before[1])
        setfield!(shadow, :size, before[2])
        moved || copy_assigned!(before[1].mem, before[4], before[3])
        return nothing
    end

    # The derivatives that a shadow had before it got new memory, such as those that the program was called with, are in the
    # new memory too, and the code after the exception used them there. Bring back what is left of them, unless another
    # array has used the old memory since.
    function move_back!(shadow::Vector, before)::Nothing
        ref, _, kept, inside = before
        (did_move(shadow, before) && !isempty(kept)) || return nothing
        for (i, at) in enumerate(inside)
            isassigned(kept, i) && kept[i] !== ref.mem[at] && return nothing
        end
        copy_assigned!(ref.mem, inside, shadow)
        return nothing
    end

    function copy_assigned!(memory::Memory, places::UnitRange{Int}, from::AbstractVector)::Nothing
        for (i, at) in enumerate(places)
            isassigned(from, i) && (memory[at] = from[i])
        end
        return nothing
    end
else
    function lengthen_shadow!(shadow::Vector, own::Vector)
        more = length(own) - length(shadow)
        moved = relocate_grown_shadow!(shadow, own, more, 1, NO_GROWN_SHADOW_STORAGE)
        ccall(:jl_array_grow_end, Cvoid, (Any, UInt), shadow, more)
        return (more, moved, nothing)
    end
    function shorten_shadow!(shadow::Vector, own::Vector)
        # With a vector of the same length, so that this only gives the shadow memory of its own if it shares it.
        moved = relocate_grown_shadow!(shadow, similar(shadow), 0, 1, NO_GROWN_SHADOW_STORAGE)
        kept = shadow[(length(own) + 1):end]
        ccall(:jl_array_del_end, Cvoid, (Any, UInt), shadow, length(kept))
        return (-length(kept), moved, kept)
    end
    move_back!(::Vector, before)::Nothing = nothing
    old_length(shadow::Vector, before)::Int = length(shadow) - before[1]
    function restore_length!(shadow::Vector, before)::Nothing
        more, _, kept = before
        if kept === nothing
            ccall(:jl_array_del_end, Cvoid, (Any, UInt), shadow, more)
        else
            n = length(shadow)
            ccall(:jl_array_grow_end, Cvoid, (Any, UInt), shadow, -more)
            for i in eachindex(kept)
                isassigned(kept, i) && (shadow[n + i] = kept[i])
            end
        end
        restore_grown_shadow!(shadow, 1, before[2])
        return nothing
    end
end
