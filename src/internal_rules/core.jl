# Note all of these forward mode definitions do not support runtime activity as
# they do not keep the primal if shadow(x.y) == primal(x.y)
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:Const},
        x::Annotation,
    )
    if EnzymeRules.needs_primal(config)
        return func.val(x.val)
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Duplicated,
    )
    return deepcopy(x.dval)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    return ntuple(Val(N)) do i
        deepcopy(x.dval[i])
    end
end

# Deepcopy preserving the primal if runtime inactive
@inline function deepcopy_rtact(
        copied::RT,
        primal::RT,
        seen::Union{IdDict, Nothing},
        shadow::RT,
    )::RT where {RT}
    rt = Enzyme.Compiler.active_reg_nothrow(RT)
    return if rt == Enzyme.Compiler.ActiveState || rt == Enzyme.Compiler.AnyState
        if seen === nothing
            return Base.deepcopy(shadow)
        else
            return Base.deepcopy_internal(shadow, seen)
        end
    else
        if seen !== nothing && haskey(seen, shadow)
            return seen[shadow]
        end
        if primal === shadow
            if seen !== nothing
                seen[shadow] = copied
            end
            return copied
        end

        if RT <: Array
            newa = similar(primal, size(shadow))
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = newa
            for i in eachindex(shadow)
                @inbounds newa[i] = deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
            return newa
        elseif RT <: Tuple
            return ntuple(Val(length(shadow))) do i
                deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
        end

        nf = nfields(shadow)
        if nf == 0 || isbitstype(RT)
            return shadow
        end

        if ismutabletype(RT)
            new_shadow = ccall(:jl_new_struct_uninit, Any, (Any,), RT)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), new_shadow, i - 1, xi)
                    end
                end
            end
            return new_shadow
        else
            flds = Vector{Any}(undef, nf)
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        flds[i] = xi
                    else
                        nf = i - 1
                        break
                    end
                else
                    nf = i - 1
                    break
                end
            end
            new_shadow = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds, nf)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            return new_shadow
        end
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:Duplicated},
        x::Duplicated,
    )
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(primal, deepcopy_rtact(primal, x.val, nothing, x.dval))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:BatchDuplicated},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(
        primal, ntuple(Val(N)) do i
            deepcopy_rtact(primal, x.val, nothing, x.dval[i])
        end
    )
end

# A `Const` argument carries no shadow, but a `Duplicated` result may still be
# requested (e.g. via runtime-activity widening), so deepcopy the primal and
# pair it with a freshly zeroed shadow.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Const,
    )
    return Enzyme.make_zero(func.val(x.val))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::Const,
    )
    primal = func.val(x.val)
    return ntuple(Val(EnzymeRules.width(config))) do _
        Enzyme.make_zero(primal)
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:Duplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return Duplicated(primal, Enzyme.make_zero(primal))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return BatchDuplicated(
        primal, ntuple(Val(EnzymeRules.width(config))) do _
            Enzyme.make_zero(primal)
        end
    )
end

# Whether a value of type `T` holds differentiable numbers directly, alone (a `Float64`,
# a tuple of floats) or beside mutable data (a tuple of an array and a float). Such
# numbers are immutable, so their derivative cannot accumulate in the value itself.
@inline function deepcopy_holds_numbers(::Type{T}) where {T}
    state = Enzyme.Compiler.active_reg_nothrow(T)
    return state == Enzyme.Compiler.ActiveState || state == Enzyme.Compiler.MixedState
end

# The shadow of a deep copy `source`, whose declared type is `Declared`. Where that
# type is abstract the copy is passed boxed, and the shadow of a boxed value that holds
# differentiable numbers directly is a `Ref` box of the value's type: the derivative
# of those numbers accumulates in the box. That is also the shadow such an argument
# arrives with.
@inline function deepcopy_shadow(::Type{Declared}, source, copy_if_inactive) where {Declared}
    shadow = Enzyme.make_zero(source, copy_if_inactive)
    if !isconcretetype(Declared) && deepcopy_holds_numbers(typeof(source))
        return Ref(shadow)
    end
    return shadow
end

# One shadow per batch lane.
struct DeepcopyShadow{Declared, S, C}
    source::S
    copy_if_inactive::C
end
@inline (lane::DeepcopyShadow{Declared})(::Int) where {Declared} =
    deepcopy_shadow(Declared, lane.source, lane.copy_if_inactive)

# What `deepcopy` copies element by element. Julia 1.11 and later have the tables of dictionaries in a `Memory`.
@static if VERSION < v"1.11-"
    const PlainMemory = Array
else
    const PlainMemory = Union{Array, Memory}
end

# Which values of a dictionary and of its deep copy belong together. Equal keys can be at different places in the two
# tables, and the program can change either dictionary later, so this is noted when the program makes the copy.

# Values whose derivative is in the slot of a table: numbers, and other immutable values. `A` is the type of the tables.
struct CopiedSlots{A}
    # The tables of the shadows of the dictionary and of its copy.
    into::A
    from::A
    # The tables of the dictionary and of its copy. The reverse pass does not change them, so they tell what the program
    # has replaced. There is no copy if the program does not use it.
    primal::A
    copied::Union{Nothing, A}
    # What was in the tables `into`, `from`, `primal` and `copied`.
    given::NTuple{3, A}
    copies::Union{Nothing, A}
    # The places of a value in `into`, and of its copy in `from`.
    places::Vector{NTuple{2, Int}}
    # The places in `from` of copies whose key the dictionary does not have. An array as the key of an `IdDict` has a copy
    # that is another key.
    unmatched::Vector{Int}
end

# The objects that were in the tables, for values whose derivative stays in an object.
struct CopiedObjects
    into::Vector{Any}
    from::Vector{Any}
    primal::Vector{Any}
    # The derivatives of copies whose key the dictionary does not have.
    unmatched::Vector{Any}
end
CopiedObjects() = CopiedObjects(Any[], Any[], Any[], Any[])

# The shadow of the copy of a value whose own shadow is a `Ref` without content (`has_content`).
struct WithoutContent
    from::Any
end

# Whether the deep copy of a value of type `T` can hold a dictionary with a derivative.
@inline may_hold_dictionary(::Type{T}) where {T} = !(isbitstype(T) || Enzyme.Compiler.guaranteed_const(T)) &&
    (!(T <: PlainMemory) || may_hold_dictionary(eltype(T)))

# What is in a `Ref` that Enzyme uses for the derivative of `primal`, but not in one of the program, such as a `Ref{Any}`.
unboxed_shadow(shadow, primal::T) where {T} = shadow isa Base.RefValue{T} && has_content(T) ? shadow[] : shadow
# Whether a `Ref` that Enzyme uses for the derivative of a value of type `T` holds such a value. Enzyme also gives the memory
# of a value that the program makes the type `Ref{T}`. If Julia stores values of type `T` as objects of their own, that memory
# is the value itself, and its first number is not a reference. Compiled code reads it by the type that it expects.
has_content(::Type{T}) where {T} = Base.allocatedinline(T) || ismutabletype(T)

# Note the dictionaries in `primal`. `into` is its shadow, `copied` its deep copy or `nothing`, and `from` the shadow of that.
function note_dictionaries!(
        noted::Vector{Any}, seen::Base.IdSet{Any},
        @nospecialize(into), @nospecialize(from), @nospecialize(primal), @nospecialize(copied), rtact::Bool
    )::Nothing
    T = typeof(primal)
    may_hold_dictionary(T) || return nothing
    # The shadow of a value that holds numbers beside references can be a `Ref`.
    into, from = unboxed_shadow(into, primal), unboxed_shadow(from, primal)
    # `accumulate_copy!` has the shadow of the whole copy.
    from isa Base.RefValue{T} && return nothing
    if into isa Base.RefValue{T}
        push!(noted, WithoutContent(from))
        return nothing
    end
    if ismutabletype(T)
        ((rtact && into === primal) || into in seen) && return nothing
        push!(seen, into)
    end
    if T <: Union{Dict, IdDict}
        note_copied_values!(noted, seen, into, from, primal, copied, rtact)
    elseif T <: PlainMemory
        for i in 1:(length(primal)::Int)
            isassigned(primal, i)::Bool && isassigned(into, i)::Bool && isassigned(from, i)::Bool || continue
            note_dictionaries!(noted, seen, into[i], from[i], primal[i], copied === nothing ? nothing : copied[i], rtact)
        end
    else
        for i in 1:fieldcount(T)
            isdefined(primal, i) && isdefined(into, i) && isdefined(from, i) || continue
            note_dictionaries!(
                noted, seen, getfield(into, i), getfield(from, i), getfield(primal, i),
                copied === nothing ? nothing : getfield(copied, i), rtact
            )
        end
    end
    return nothing
end

# The reverse pass of a store clears the numbers in a slot, so numbers alone need no copy of their table.
noted_table(table) = table === nothing || isbitstype(eltype(table)) ? table : copy(table)

# Whether the derivative of `x`, the value of a `Dict`, is in the slot of the table. If the element type of a table of
# references is not concrete, the reverse pass puts a new object into the slot for a value that can be active
# (`boxed_memory_reverse`). It changes the object itself for all others, also for an immutable value of a concrete type that
# Julia does not store in the table, such as a struct that refers to its own type.
is_slot_value(::Type{E}, @nospecialize(x)) where {E} =
    Base.allocatedinline(E) || !(isconcretetype(E) || ismutable(x) || Enzyme.Compiler.guaranteed_nonactive(Core.Typeof(x)))

# Enzyme makes the shadow of a dictionary that the program builds, and only its values are sure to be right there. So a
# place in `into` is the place in `primal`.
function note_copied_values!(
        noted::Vector{Any}, seen::Base.IdSet{Any}, into::D, from::D, primal::D, copied::Union{Nothing, D}, rtact::Bool
    )::Nothing where {D <: Dict}
    table = copied === nothing ? nothing : copied.vals
    slots = CopiedSlots(
        into.vals, from.vals, primal.vals, table,
        (noted_table(into.vals), noted_table(from.vals), noted_table(primal.vals)), noted_table(table),
        NTuple{2, Int}[], Int[]
    )
    objects = CopiedObjects()
    push!(noted, slots, objects)
    for (key, value) in from
        Enzyme.Compiler.guaranteed_const(Core.Typeof(value)) && continue
        i, j = Base.ht_keyindex(primal, key), Base.ht_keyindex(from, key)
        found = i > 0 && isassigned(into.vals, i)
        if !is_slot_value(valtype(D), value)
            found ? note_objects!(objects, into.vals[i], value, primal.vals[i]) : push!(objects.unmatched, value)
        elseif found
            push!(slots.places, (i, j))
        else
            push!(slots.unmatched, j)
        end
        found && note_dictionaries!(noted, seen, into.vals[i], value, primal.vals[i], table === nothing ? nothing : table[j], rtact)
    end
    return nothing
end
function note_copied_values!(
        noted::Vector{Any}, seen::Base.IdSet{Any}, into::D, from::D, primal::D, copied::Union{Nothing, D}, rtact::Bool
    )::Nothing where {D <: IdDict}
    objects = CopiedObjects()
    push!(noted, objects)
    for (key, value) in from
        Enzyme.Compiler.guaranteed_const(Core.Typeof(value)) && continue
        given, x = table_value(into.ht, key), table_value(primal.ht, key)
        if given === nothing
            push!(objects.unmatched, table_value(from.ht, key))
        else
            note_objects!(objects, given, table_value(from.ht, key), x)
            note_dictionaries!(noted, seen, given, value, x, copied === nothing ? nothing : table_value(copied.ht, key), rtact)
        end
    end
    return nothing
end
table_value(table, @nospecialize(key)) = ccall(:jl_eqtable_get, Any, (Any, Any, Any), table, key, nothing)

# The objects themselves, also those of numbers, and never copies of them.
function note_objects!(objects::CopiedObjects, @nospecialize(into), @nospecialize(from), @nospecialize(primal))::Nothing
    push!(objects.into, into)
    push!(objects.from, from)
    push!(objects.primal, primal)
    return nothing
end

# Add the derivatives of the copies to the shadows of the values, and clear them.
function add_copied_values!(noted::Vector{Any}, rtact::Val)::Nothing
    seen = IdDict()
    for copied in noted
        add_values!(copied, seen, rtact)
    end
    return nothing
end
@inline add_copied_values!(::Nothing, ::Val)::Nothing = nothing

function add_values!(slots::CopiedSlots{A}, seen::IdDict, rtact::Val)::Nothing where {A}
    for (i, j) in slots.places
        if isbitstype(eltype(A))
            slots.into[i], slots.from[j] = accumulate_into(slots.into[i], seen, slots.from[j], slots.given[3][i], rtact)
        else
            add_slot!(slots, i, j, slots.given[3][i], seen, rtact)
        end
    end
    return nothing
end

function add_slot!(slots::CopiedSlots{A}, i::Int, j::Int, x::T, seen::IdDict, rtact::Val{active})::Nothing where {A, T, active}
    given, _, values = slots.given
    # With runtime activity, an inactive value shares its object with the shadow.
    active && is_same_object(given, values, i) && return nothing
    source, from = given[i], copied_value(slots, j)::T
    if source isa Base.RefValue{T}
        slots.from[j] = accumulate_into(source, seen, from, x, rtact)[2]
        return nothing
    end
    inline = Base.allocatedinline(eltype(A))
    if inline
        # Reads change a number in a field without a concrete type in its object, so do the same.
        into = slot_value(slots.into, i, source::T)
        res = accumulate_into(into, seen, from, x, rtact)
        move_untyped_numbers!(into, from, x, seen, Val(true))
        slots.from[j] = with_numbers(from, res[2], true)
        now = isconcretetype(eltype(A)) && isassigned(slots.into, i) ? slots.into[i] : into
    else
        # Do the same as a read (`boxed_register_zero`), which puts a new value into the slot. That one keeps the objects that
        # hold no number directly. All the other numbers are new, because others can use the object of the old one.
        # With runtime activity, the slot can have a constant that the program has put there.
        constant = active && is_same_object(slots.into, slots.primal, i)
        into = constant ? source::T : slot_object(slots.into, i, source::T)
        # The program has replaced the value: only the numbers in the slot can be those of the copied one.
        is_replaced(slots.primal, values, i) && (into = with_numbers(source::T, into, false))
        res = accumulate_into(into, seen, from, x, rtact)
        move_kept_numbers!(into, from, x, seen, rtact)
        slots.from[j] = res[2]
        now = isassigned(slots.into, i) ? slots.into[i] : into
        now = unboxed_shadow(now, x)
    end
    # The program can have stored another value there, whose turn in the reverse pass is over. The slot keeps the references
    # of that value, because the dictionary still has it.
    now isa T && (slots.into[i] = with_numbers(now, res[1], inline))
    (now isa T ? loses_number(now, from, inline) : has_nonzero_number(from, inline)) && throw(
        AssertionError(
            "Reverse cannot add the derivative of a number that was in a dictionary when it was copied with `deepcopy`, " *
                "because the function later stored something else than a number of that type in its place. Store it for " *
                "another key."
        )
    )
    return nothing
end

# Whether the slots `i` of two tables hold the same object.
function is_same_object(a::A, b::A, i::Int)::Bool where {A}
    Base.allocatedinline(eltype(A)) && return false
    checkbounds(a, i)
    checkbounds(b, i)
    return GC.@preserve a b unsafe_load(Ptr{Ptr{Cvoid}}(pointer(a)), i) == unsafe_load(Ptr{Ptr{Cvoid}}(pointer(b)), i)
end
# Whether the program has put another object into slot `i` of `table`, which was `was`.
is_replaced(table::A, was::A, i::Int) where {A} =
    !Base.allocatedinline(eltype(A)) && isassigned(table, i) && !is_same_object(table, was, i)
is_replaced(::Nothing, ::Nothing, ::Int) = false

# The derivative of `was`, the value that was in slot `i` of a table that holds the values themselves. The numbers are in the
# slot, but the references are those of `was`: the reverse pass does not put them back if the program has stored another
# value.
function slot_value(table, i::Int, was::T)::T where {T}
    checkbounds(table, i)
    return GC.@preserve table read_numbers(was, Ptr{Cvoid}(pointer(table, i)))
end
# `x` with the numbers in the memory of a value of its type. All of it is zero if the program has removed the value.
function read_numbers(x::T, memory::Ptr{Cvoid})::T where {T}
    Enzyme.Compiler.guaranteed_const(T) && return x
    isbitstype(T) && fieldcount(T) == 0 && return unsafe_load(Ptr{T}(memory))
    fields = Any[]
    for i in 1:fieldcount(T)
        isdefined(x, i) || break
        field = getfield(x, i)
        push!(fields, Base.allocatedinline(fieldtype(T, i)) ? read_numbers(field, memory + fieldoffset(T, i)) : field)
    end
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields))::T
end

# The derivative of the copy that was in slot `j`.
function copied_value(slots::CopiedSlots{A}, j::Int) where {A}
    was = slots.given[2][j]
    Base.allocatedinline(eltype(A)) && return slot_value(slots.from, j, was)
    # What the reverse pass has put into the slot belongs to another value.
    return is_replaced(slots.copied, slots.copies, j) ? was : slot_object(slots.from, j, was)
end

# What is in slot `i` of a table of references, or `was`. A slot can have a `Ref` for a value that the program has put there.
function slot_object(table, i::Int, was::T)::T where {T}
    return isassigned(table, i) && table[i] isa T ? table[i]::T : was
end

# Whether `field`, from a field of the type `F`, is immutable and has numbers that change with the value: if `inline`, those in
# the value itself, otherwise also those that a read gives a new object (`boxed_register_zero`).
function is_number_field(@nospecialize(F), @nospecialize(field), inline::Bool)::Bool
    (ismutable(field) || Enzyme.Compiler.guaranteed_const(Core.Typeof(field))) && return false
    return Base.allocatedinline(F) || !(inline || is_kept(field))
end
# Whether a read keeps the objects of the numbers in fields of `x`, because no field is a number.
is_kept(@nospecialize(x))::Bool = Enzyme.Compiler.guaranteed_nonactive(Core.Typeof(x))
# Move the numbers in the objects that `with_numbers(x, numbers, false)` keeps.
function move_kept_numbers!(into::T, from::T, primal::T, seen::IdDict, rtact::Val)::Nothing where {T}
    for i in 1:fieldcount(T)
        isdefined(primal, i) || break
        x = getfield(primal, i)
        (isbits(x) || ismutable(x) || getfield(into, i) isa Base.RefValue) && continue
        if is_kept(x)
            move_object_numbers!(into, from, primal, i, x, seen, rtact)
        else
            move_kept_numbers!(getfield(into, i), getfield(from, i), x, seen, rtact)
        end
    end
    return nothing
end

# Whether a number in `x` is not zero.
function has_nonzero_number(x::T, inline::Bool)::Bool where {T}
    x isa AbstractFloat && return !iszero(x)
    for i in 1:fieldcount(T)
        isdefined(x, i) || continue
        field = getfield(x, i)
        is_number_field(fieldtype(T, i), field, inline) && has_nonzero_number(field, inline || is_kept(field)) && return true
    end
    return false
end

# `x` with the numbers that are in `numbers`, but with its own mutable objects. A field can have a number in only one of them.
function with_numbers(x::T, numbers::T, inline::Bool)::T where {T}
    Enzyme.Compiler.guaranteed_const(T) && return x
    isbitstype(T) && fieldcount(T) == 0 && return numbers
    fields = Any[]
    for i in 1:fieldcount(T)
        isdefined(x, i) || break
        field = getfield(x, i)
        number = isdefined(numbers, i) ? getfield(numbers, i) : field
        inline || (field = unboxed_shadow(field, number))
        same = typeof(field) === typeof(number) && is_number_field(fieldtype(T, i), field, inline)
        push!(fields, same ? with_numbers(field, number, inline || is_kept(field)) : field)
    end
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields))::T
end
# Whether `with_numbers(x, numbers, inline)` leaves out a number that is not zero.
function loses_number(x::T, numbers::T, inline::Bool)::Bool where {T}
    for i in 1:fieldcount(T)
        isdefined(numbers, i) || break
        F, number = fieldtype(T, i), getfield(numbers, i)
        is_number_field(F, number, inline) || continue
        field = isdefined(x, i) ? getfield(x, i) : nothing
        field = unboxed_shadow(field, number)
        same, only = typeof(field) === typeof(number), inline || is_kept(number)
        (same ? loses_number(field, number, only) : has_nonzero_number(number, only)) && return true
    end
    return false
end

# `check_unmatched` stops for these if they have a derivative.
add_values!(::WithoutContent, ::IdDict, ::Val)::Nothing = nothing
function add_values!(objects::CopiedObjects, seen::IdDict, rtact::Val{active})::Nothing where {active}
    into, from, primal = objects.into, objects.from, objects.primal
    GC.@preserve into from primal for i in eachindex(into)
        active && is_same_object(into, primal, i) && continue
        add_object!(into[i], from[i], primal[i], object_address(into, i), object_address(from, i), seen, rtact)
    end
    return nothing
end
object_address(objects::Vector{Any}, i::Int) = unsafe_load(Ptr{Ptr{Cvoid}}(pointer(objects)), i)

# Stop if a derivative is left in a copy whose key the dictionary does not have. The derivative of an object that is also
# at another place has been moved.
function check_unmatched(noted::Vector{Any})::Nothing
    for copied in noted
        check_unmatched(copied)
    end
    return nothing
end
@inline check_unmatched(::Nothing)::Nothing = nothing
function check_unmatched(slots::CopiedSlots)::Nothing
    for j in slots.unmatched
        check_moved(copied_value(slots, j))
    end
    return nothing
end
function check_unmatched(objects::CopiedObjects)::Nothing
    for from in objects.unmatched
        check_moved(from)
    end
    return nothing
end
check_unmatched(copied::WithoutContent)::Nothing = check_content(copied.from)
# Stop if the copy `from` has a derivative, because the shadow of its value is a `Ref` without content (`has_content`).
function check_content(@nospecialize(from))::Nothing
    lost = Enzyme.Compiler.lost_shadows(from, nothing, nothing)
    Enzyme.Compiler.lost_derivative(lost) == 1 && throw_without_content(typeof(from))
    return nothing
end
@noinline throw_without_content(@nospecialize(T)) = throw(
    AssertionError(
        "Reverse cannot add the derivative of a value of type `$T` in the result of `deepcopy`. Julia stores values of " *
            "this type as objects of their own, because the type refers to itself or a value can have undefined fields, " *
            "and Enzyme cannot tell yet where the derivative of such a value is. Use the original value instead of its " *
            "copy, or put it into a dictionary outside of the function and copy the dictionary."
    )
)
function check_moved(@nospecialize(from))::Nothing
    lost = Enzyme.Compiler.lost_shadows(from, nothing, nothing)
    Enzyme.Compiler.lost_derivative(lost) == 1 && throw(
        AssertionError(
            "Reverse cannot add the derivative of a value in the deep copy of a dictionary, because the dictionary has " *
                "another key for it. `deepcopy` also copies the keys, such as an array that is the key of an `IdDict`. " *
                "Copy the values alone, or use keys that stay the same, such as symbols."
        )
    )
    return nothing
end

# As for a field without a concrete type (`move_untyped_numbers!`), change the numbers in their objects.
function add_object!(into::T, from::T, primal::T, object::Ptr{Cvoid}, copied::Ptr{Cvoid}, seen::IdDict, rtact::Val)::Nothing where {T}
    res = accumulate_into(into, seen, from, primal, rtact)
    ismutabletype(T) && return nothing
    isbitstype(T) || move_untyped_numbers!(into, from, primal, seen, rtact)
    store_numbers!(object, res[1])
    store_numbers!(copied, res[2])
    return nothing
end
function add_object!(into::Base.RefValue{T}, from::T, primal::T, ::Ptr{Cvoid}, copied::Ptr{Cvoid}, seen::IdDict, rtact::Val)::Nothing where {T}
    store_numbers!(copied, accumulate_into(into, seen, from, primal, rtact)[2])
    return nothing
end
# Clear the numbers of the value `x`, whose memory is `object`, but nothing behind a reference.
function clear_copied_numbers!(object::Ptr{Cvoid}, x::T)::Nothing where {T}
    if T <: AbstractFloat
        unsafe_store!(Ptr{T}(object), zero(T))
        return nothing
    end
    for i in 1:fieldcount(T)
        Base.allocatedinline(fieldtype(T, i)) && isdefined(x, i) || continue
        clear_copied_numbers!(object + fieldoffset(T, i), getfield(x, i))
    end
    return nothing
end
function store_numbers!(object::Ptr{Cvoid}, x::T)::Nothing where {T}
    if isbitstype(T) && fieldcount(T) == 0
        unsafe_store!(Ptr{T}(object), x)
        return nothing
    end
    for i in 1:fieldcount(T)
        (Base.allocatedinline(fieldtype(T, i)) && isdefined(x, i)) || continue
        field = getfield(x, i)
        Enzyme.Compiler.guaranteed_const(typeof(field)) || store_numbers!(object + fieldoffset(T, i), field)
    end
    return nothing
end

@inline function copied_dictionaries(
        config::EnzymeRules.RevConfig, x::Annotation, shadow, copied
    )
    (EnzymeRules.needs_shadow(config) && !(x isa Const) && may_hold_dictionary(Core.Typeof(x.val))) || return nothing
    noted = Any[]
    for i in 1:EnzymeRules.width(config)
        into, from = EnzymeRules.width(config) == 1 ? (x.dval, shadow) : (x.dval[i], shadow[i])
        note_dictionaries!(
            noted, Base.IdSet{Any}(), into, from, x.val, copied, EnzymeRules.runtime_activity(config)
        )
    end
    return noted
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        x::Annotation{Ty},
    ) where {RT, Ty}
    primal = if EnzymeRules.needs_primal(config)
        func.val(x.val)
    else
        nothing
    end

    source = if EnzymeRules.needs_primal(config)
        primal
    else
        x.val
    end

    shadow = if EnzymeRules.needs_shadow(config)
        @assert !(x isa Active)
        copy_if_inactive = Val(!EnzymeRules.needs_primal(config))
        if EnzymeRules.width(config) == 1
            deepcopy_shadow(eltype(RT), source, copy_if_inactive)
        else
            ntuple(
                DeepcopyShadow{eltype(RT), typeof(source), typeof(copy_if_inactive)}(source, copy_if_inactive),
                Val(EnzymeRules.width(config)),
            )
        end
    else
        nothing
    end

    tape = (shadow, copied_dictionaries(config, x, shadow, primal))
    return EnzymeRules.augmented_rule_return_type(config, RT)(primal, shadow, tape)
end


@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: PlainMemory, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    if rtact && into === primal
        return (into, from)
    end
    if !haskey(seen, into)
        seen[into] = (into, from)
        for i in eachindex(from)
            isdefinto = isassigned(into, i)
            isdeffrom = isassigned(from, i)
            if isdefinto && isdeffrom
                tup = accumulate_into(into[i], seen, from[i], primal[i], Val(rtact))
                @inbounds into[i] = tup[1]
                @inbounds from[i] = tup[2]
            elseif !isdefinto && !isdeffrom
                continue
            else
                throw(AssertionError("Unimplemented accumulate_into for array elements at index $i of type $RT"))
            end
        end
    end
    return seen[into]
end

# The shadow of a number, or of an immutable value with one, that the program has stored in a place without a concrete type
# is a `Ref` of its type. Other shadows of the program can use the objects of numbers in fields of the value, so change
# those in place.
function accumulate_into(
        into::Base.RefValue{RT},
        seen::IdDict,
        from::RT,
        primal::RT,
        rtact::Val,
    )::Tuple{Base.RefValue{RT}, RT} where {RT}
    # Three objects of the program, such as a `Ref{Any}`, also fit this method.
    isconcretetype(RT) || return accumulate_fields(into, seen, from, primal, rtact)
    if !has_content(RT)
        check_content(from)
        return (into, from)
    end
    old = into[]
    res = accumulate_into(old, seen, from, primal, rtact)
    move_untyped_numbers!(old, from, primal, seen, Val(true))
    into[] = with_numbers(old, res[1], true)
    return (into, with_numbers(from, res[2], true))
end

# The derivatives of the values of a dictionary are moved by `add_copied_values!`.
@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: Union{Dict, IdDict}, rtact}
    return (into, from)
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: AbstractFloat, rtact}
    return (into + from, RT(0))
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: Tuple, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    res = ntuple(Val(length(into))) do i
        Base.@_inline_meta
        @inline accumulate_into(into[i], seen, from[i], primal[i], Val(rtact))
    end
    new_into = map(first, res)
    new_from = map(Base.Fix2(Base.getindex, 2), res)
    return (new_into, new_from)
end

@inline accumulate_into(into::RT, seen::IdDict, from::RT, primal::RT, rtact::Val) where {RT} =
    accumulate_fields(into, seen, from, primal, rtact)
@inline function accumulate_fields(into::RT, seen::IdDict, from::RT, primal::RT, ::Val{rtact})::Tuple{RT, RT} where {RT, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    # With runtime activity, a shadow that is its primal marks an inactive value. An immutable value
    # has no identity: a zero shadow of a value that is zero itself is active.
    if rtact && ismutable(into) && into === primal
        return (into, from)
    end
    if ismutable(into)
        if !haskey(seen, into)
            seen[into] = (into, from)
            nf = fieldcount(RT)
            for i in 1:nf
                isdeffrom = isdefined(from, i)
                isdefinto = isdefined(into, i)
                if isdeffrom && isdefinto
                    xi_into = getfield(into, i)
                    xi_from = getfield(from, i)
                    xi_primal = getfield(primal, i)
                    tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val(rtact))
                    if Enzyme.Compiler.is_const_field(RT, i)
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), into, i - 1, tup[1])
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), from, i - 1, tup[2])
                    else
                        setfield!(into, i, tup[1])
                        setfield!(from, i, tup[2])
                    end
                elseif !isdeffrom && !isdefinto
                    continue
                else
                    throw(AssertionError("Unimplemented accumulate_into for type $RT"))
                end
            end
        end
        return seen[into]
    else
        nf = fieldcount(RT)
        if nf == 0
            return (into, from)
        end
        flds_into = Vector{Any}(undef, nf)
        flds_from = Vector{Any}(undef, nf)
        nf_def = nf
        for i in 1:nf
            isdeffrom = isdefined(from, i)
            isdefinto = isdefined(into, i)
            if isdeffrom && isdefinto
                xi_into = getfield(into, i)
                xi_from = getfield(from, i)
                xi_primal = getfield(primal, i)
                tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val(rtact))
                flds_into[i] = tup[1]
                flds_from[i] = tup[2]
            elseif !isdeffrom && !isdefinto
                nf_def = i - 1
                break
            else
                throw(AssertionError("Unimplemented accumulate_into for type $RT"))
            end
        end
        new_into = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_into, nf_def)::RT
        new_from = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_from, nf_def)::RT
        return (new_into, new_from)
    end
end


value_address(@nospecialize(x)) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)

# Add the derivative `from` of a deep copy to the shadow `into` of the copied value `primal`, and clear it. For a boxed value
# that holds differentiable numbers directly, both shadows are a `Ref` of its type (see `deepcopy_shadow`).
@inline function accumulate_copy!(into, from, primal::RT, rtact::Val{active}) where {RT, active}
    seen = IdDict()
    if from isa Base.RefValue{RT}
        if active && !(into isa Base.RefValue{RT})
            # With runtime activity, a shadow that is its primal marks an inactive argument: it has no shadow box, and the
            # derivative of the copy goes nowhere. Values that Julia stores as objects can be equal and not the same object.
            if has_content(RT)
                @assert into === primal
                return nothing
            elseif value_address(into) == value_address(primal)
                return nothing
            end
        end
        # A read of the copy can have changed the reference in this `Ref`, so do not use it.
        has_content(RT) || throw_without_content(RT)
        from[] = accumulate_into(into::Base.RefValue{RT}, seen, from[], primal, rtact)[2]
        return nothing
    end
    accumulate_into(into::RT, seen, from::RT, primal, rtact)
    ismutabletype(RT) || move_untyped_numbers!(into, from, primal, seen, rtact)
    return nothing
end

# Add the numbers in fields without a concrete type of the immutable shadow `from` to those of `into`,
# and clear them. Such a field cannot take another object, so change the number in its object, as the
# derivative of a read does. Two fields can share an object, so take one number after the other. An
# inactive value shares its objects with the primal, which must keep its numbers. `seen` has the mutable objects that
# `accumulate_into` has moved for these values already.
function move_untyped_numbers!(into::RT, from::RT, primal::RT, seen::IdDict, ::Val{rtact}) where {RT, rtact}
    (isbitstype(RT) || Compiler.guaranteed_const(RT)) && return nothing
    for i in 1:fieldcount(RT)
        isdefined(into, i) || break
        x = getfield(primal, i)
        if ismutable(x) || Compiler.guaranteed_const(Core.Typeof(x))
            continue
        elseif !isbits(x) && getfield(into, i) isa Base.RefValue{typeof(x)}
            # `accumulate_into` has added these, so only clear them.
            GC.@preserve from clear_copied_numbers!(untyped_number(from, i), getfield(from, i))
        elseif !isbits(x)
            move_object_numbers!(into, from, primal, i, x, seen, Val(rtact))
        elseif Compiler.make_zero_boxes(fieldtype(RT, i))
            object = untyped_number(into, i)
            # `accumulate_into` has added those that have a `Ref`.
            inactive = rtact && object == untyped_number(primal, i) || getfield(into, i) isa Base.RefValue{typeof(x)}
            GC.@preserve into from move_number!(object, untyped_number(from, i), x, inactive)
        end
    end
    return nothing
end
# The same for all numbers of the immutable value `x` in the field `i`, if it has an object of its own.
function move_object_numbers!(into::RT, from::RT, primal::RT, i::Int, x, seen::IdDict, rtact::Val)::Nothing where {RT}
    move_untyped_numbers!(getfield(into, i), getfield(from, i), x, seen, rtact)
    Base.allocatedinline(fieldtype(RT, i)) || !Compiler.has_own_number(typeof(x)) ||
        move_own_numbers!(getfield(into, i), getfield(from, i), x, seen, into, from, primal, i, rtact)
    return nothing
end
# `into`, `from` and `primal` are the objects in the fields `i` of the other three.
@noinline function move_own_numbers!(into::T, from::T, primal::T, seen::IdDict, @nospecialize(a), @nospecialize(b), @nospecialize(c), i::Int, rtact::Val{active})::Nothing where {T, active}
    object = untyped_number(a, i)
    active && object == untyped_number(c, i) && return nothing
    res = accumulate_into(into, seen, from, primal, rtact)
    GC.@preserve a b begin
        store_numbers!(object, res[1])
        store_numbers!(untyped_number(b, i), res[2])
    end
    return nothing
end
@inline untyped_number(@nospecialize(obj), i::Int) = ccall(:jl_get_nth_field, Ptr{Cvoid}, (Any, Csize_t), obj, i - 1)
@noinline function move_number!(object::Ptr{Cvoid}, copied::Ptr{Cvoid}, primal::T, inactive::Bool) where {T}
    into, from = Ptr{T}(object), Ptr{T}(copied)
    res = accumulate_into(unsafe_load(into), IdDict(), unsafe_load(from), primal, Val(false))
    inactive || unsafe_store!(into, res[1])
    unsafe_store!(from, res[2])
    return nothing
end

# A value that holds differentiable numbers directly, copied by a rule compiled for its
# own type: the argument's shadow is a `Ref` box, and the copy's derivative `from` is a
# value of that type, with the derivatives of the copy's numbers in place (the
# `dret::Active` reverse methods below). Its mutable data accumulates in place, and
# its numbers are replaced in the box. This is not a method of `accumulate_copy!`: the
# shadow a rule returned holds no derivative of its numbers, and passing that one must
# stay an error.
@inline function accumulate_mixed_copy!(
        into::Base.RefValue{RT},
        from::RT,
        primal::RT,
        rtact::Val,
    ) where {RT}
    accumulate_into(into, IdDict(), from, primal, rtact)
    return nothing
end

@inline zero_active_derivative(x, ::Val{1}) = Enzyme.make_zero(x)
@inline zero_active_derivative(x, ::Val{W}) where {W} = ntuple(Returns(Enzyme.make_zero(x)), Val(W))

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        tape,
        x::Annotation{Ty},
    ) where {RT, Ty}
    if x isa Active
        # The copy of this number is not differentiated (an `Active` copy takes the
        # method below), so nothing flows back through it. Julia 1.10 compiles a copy
        # of a bits value to a function that returns its argument, and a caller then
        # reads the argument in place of the copy.
        @assert !EnzymeRules.needs_shadow(config)
        return (zero_active_derivative(x.val, Val(EnzymeRules.width(config))),)
    end
    # A `Const` argument has no shadow. The copy got a zero shadow of its own, and the
    # derivative accumulated there is not that of anything differentiated.
    if EnzymeRules.needs_shadow(config) && !(x isa Const)
        rtact = Val(EnzymeRules.runtime_activity(config))
        shadow, dictionaries = tape
        add_copied_values!(dictionaries, rtact)
        if EnzymeRules.width(config) == 1
            accumulate_copy!(x.dval, shadow, x.val, rtact)
        else
            for i in 1:EnzymeRules.width(config)
                accumulate_copy!(x.dval[i], shadow[i], x.val, rtact)
            end
        end
        check_unmatched(dictionaries)
    end

    return (nothing,)
end

# The copy of an active value.
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::Active,
        tape,
        x::Annotation,
    )
    return (x isa Active ? dret.val : nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::NTuple{N, Active},
        tape,
        x::Annotation,
    ) where {N}
    return (x isa Active ? map(Base.Fix2(getfield, :val), dret) : nothing,)
end

# The copy of a value that holds numbers beside references, made by a rule compiled for
# the value's own type. Such a result is not `Active`, but its reverse rule receives
# the copy's derivative the same way: `dret.val` is the shadow `augmented_primal`
# returned, with the derivatives of the copy's numbers in place. Both go to the
# argument's shadow box.
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::Active{Ty},
        tape,
        x::MixedDuplicated{Ty},
    ) where {Ty}
    rtact = Val(EnzymeRules.runtime_activity(config))
    add_copied_values!(tape[2], rtact)
    accumulate_mixed_copy!(x.dval, dret.val, x.val, rtact)
    check_unmatched(tape[2])
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::NTuple{N, Active{Ty}},
        tape,
        x::BatchMixedDuplicated{Ty, N},
    ) where {Ty, N}
    rtact = Val(EnzymeRules.runtime_activity(config))
    add_copied_values!(tape[2], rtact)
    for i in 1:N
        accumulate_mixed_copy!(x.dval[i], dret[i].val, x.val, rtact)
    end
    check_unmatched(tape[2])
    return (nothing,)
end

# Julia 1.11+ builds a reshaped Array by copying its MemoryRef fields into a new
# Array header. When the source is Const but the result is used with active data,
# the copied data pointer otherwise looks like an inactive value stored into an
# active object. Give the result an independent zero shadow, as for deepcopy of
# a Const argument; derivatives accumulated there must not reach the source.
#
# Enzyme picks a rule from the primal argument types alone, so the rule also
# receives active sources. Their shadow is the same reshape of the source
# shadow, which shares the source shadow's memory as the primal shares the
# source's, so derivatives reach the source without a reverse step. The integer
# dimensions carry no derivative, whatever their annotation (forward over
# reverse can pass them as `Duplicated`). Only the method that builds the new
# header is intercepted; reshapes that return the source itself, such as
# `reshape(v, Val(1))` in `view(v, i)`, stay native.
@static if VERSION >= v"1.11-"
    struct ConstReshapeZero{T}
        primal::T
    end
    (f::ConstReshapeZero)(::Int) = Enzyme.make_zero(f.primal)

    # With runtime activity, a shadow identical to its primal marks inactive
    # data, so the result keeps that marker.
    reshape_shadow(source, value, shadow, runtime_activity) =
        runtime_activity && shadow === source ? value : Base.reshape(shadow, size(value))

    struct ReshapeShadowLane{T, R, S}
        source::T
        value::R
        shadows::S
        runtime_activity::Bool
    end
    (f::ReshapeShadowLane)(i::Int) =
        reshape_shadow(f.source, f.value, f.shadows[i], f.runtime_activity)

    reshape_shadows(::Val{1}, a::Const, value, rta) = Enzyme.make_zero(value)
    reshape_shadows(::Val{W}, a::Const, value, rta) where {W} =
        ntuple(ConstReshapeZero(value), Val(W))
    reshape_shadows(::Val{1}, a::Union{Duplicated, DuplicatedNoNeed}, value, rta) =
        reshape_shadow(a.val, value, a.dval, rta)
    reshape_shadows(::Val{W}, a::Union{BatchDuplicated, BatchDuplicatedNoNeed}, value, rta) where {W} =
        ntuple(ReshapeShadowLane(a.val, value, a.dval, rta), Val(W))

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.reshape)},
            ::Type{RT},
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        ) where {RT}
        value = func.val(a.val, dims.val)
        shadow = if EnzymeRules.needs_shadow(config)
            reshape_shadows(
                Val(EnzymeRules.width(config)), a, value, EnzymeRules.runtime_activity(config)
            )
        else
            nothing
        end
        primal = EnzymeRules.needs_primal(config) ? value : nothing
        return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{typeof(Base.reshape)},
            dret,
            tape,
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        )
        return (nothing, nothing)
    end

    # Forward mode differentiating the body of the reverse rule, as in forward
    # over reverse, meets the same call and needs a forward rule for it.
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig,
            func::Const{typeof(Base.reshape)},
            ::Type{RT},
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        ) where {RT}
        value = func.val(a.val, dims.val)
        EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? value : nothing
        shadow = reshape_shadows(
            Val(EnzymeRules.width(config)), a, value, EnzymeRules.runtime_activity(config)
        )
        EnzymeRules.needs_primal(config) || return shadow
        return EnzymeRules.forward_rule_return_type(config, RT)(value, shadow)
    end
end


@inline function pmap_fwd(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return @inbounds tapes[idx] = thunk(f, Const(idx), fargs...)[1]
end

@inline function pmap_fwd(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return unsafe_store!(tapes, thunk(f, Const(idx), fargs...)[1], idx)
end

# The mode in which the rules of `Enzyme.pmap` take the derivative of the loop body, with
# `AtomicAdd` as its setting for the accumulation into shadow memory.
@inline function pmap_body_mode(config::EnzymeRules.RevConfig, ::Val{AtomicAdd}) where {AtomicAdd}
    return ReverseModeSplit{
        false,
        false,
        EnzymeRules.runtime_activity(config),
        EnzymeRules.strong_zero(config),
        EnzymeRules.width(config),
        EnzymeRules.overwritten(config)[2:end],
        VERSION < v"1.11-" ? Enzyme.Compiler.PMapBodyABI : InlineABI,
        false,
        false,
        false,
        AtomicAdd,
    }()
end

# `Enzyme.pmap` runs its iterations on as many tasks as the process has threads, and each of
# them accumulates into the shadows of the loop's arguments. Whether they must do that
# atomically is decided where the loop runs, not where its derivative is compiled: the code
# of the body's derivative goes wherever the rule's value goes, so when a package image keeps
# it, it runs in another process than the one that compiled it, with another number of
# threads. The rules hold both derivatives of the body and take the atomic one with several
# threads, also where only one of them is in the default pool and the loop is a single task:
# a task that the loop's caller started may run beside it. With one thread the body
# accumulates plainly, unless it runs work on other threads itself (`InheritedPlainAdd`).
@inline pmap_runs_in_parallel() = Enzyme.Compiler.runs_several_threads()

function pmap_augmented(
        config2::ReverseModeSplit,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    tapes = if Enzyme.Compiler.any_jltypes(TapeType)
        Vector{TapeType}(undef, count.val)
    else
        Base.unsafe_convert(Ptr{TapeType}, Libc.malloc(sizeof(TapeType) * count.val))
    end

    Enzyme.pmap(pmap_fwd, count.val, tapes, fwd_thunk, body, args...)
    return tapes
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    tapes = if pmap_runs_in_parallel()
        pmap_augmented(pmap_body_mode(config, Val(true)), body, count, args...)
    else
        pmap_augmented(pmap_body_mode(config, Val(Enzyme.InheritedPlainAdd)), body, count, args...)
    end
    return EnzymeRules.AugmentedReturn(nothing, nothing, tapes)
end

# An iteration may start the reverse pass of a task that the loop's caller started, in a
# function below one that accumulates plainly. That pass ends before the loop does (see
# `Compiler.ReverseTeam`).
@inline function pmap_rev(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    thunk(f, Const(idx), fargs..., @inbounds tapes[idx])
    Enzyme.Compiler.settle_reverses()
    return nothing
end

@inline function pmap_rev(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    thunk(f, Const(idx), fargs..., unsafe_load(tapes, idx))
    Enzyme.Compiler.settle_reverses()
    return nothing
end

function pmap_reverse(
        config2::ReverseModeSplit,
        tapes,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    Enzyme.pmap(pmap_rev, count.val, tapes, rev_thunk, body, args...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    if !Enzyme.Compiler.any_jltypes(TapeType)
        Libc.free(tapes)
    end
    return nothing
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        tapes,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    # The same derivative of the body as the augmented primal ran: the number of threads of a
    # process does not change.
    if pmap_runs_in_parallel()
        pmap_reverse(pmap_body_mode(config, Val(true)), tapes, body, count, args...)
    else
        pmap_reverse(pmap_body_mode(config, Val(Enzyme.InheritedPlainAdd)), tapes, body, count, args...)
    end
    return ntuple(Returns(nothing), Val(2 + length(args)))
end

if isdefined(Base, :hvcat_fill!)
    # `hvcat_fill!(a, xs)` stores the numbers of the tuple `xs` row by row in `a` and returns `a`.
    # It has a rule because it reads `xs` at a runtime index, which is type unstable if the
    # elements differ in type, as in `(1, 2.0, 3, 4.0)`.

    const HvcatFloat = Union{AbstractFloat, Complex{<:AbstractFloat}}

    # Whether the rule knows the derivative of storing an `x::X` in an array of `T`.
    @inline function hvcat_stores(::Type{T}, ::Type{X}) where {T, X}
        Compiler.guaranteed_const(X) && return true
        isbitstype(T) && isbitstype(X) || return false
        return T === X || (T <: HvcatFloat && X <: HvcatFloat)
    end

    struct HvcatStores{T, XS <: Tuple} end
    @inline (::HvcatStores{T, XS})(k::Int) where {T, XS} = hvcat_stores(T, fieldtype(XS, k))

    # An element that the rule does not handle would otherwise lose its derivative.
    @inline function check_hvcat_stores(::Array{T}, inp::Annotation{XS}) where {T, XS <: Tuple}
        inp isa Const && return nothing
        inp isa Active && all(ntuple(HvcatStores{T, XS}(), Val(fieldcount(XS)))) && return nothing
        throw(
            ArgumentError(
                "Reverse cannot differentiate `hvcat_fill!(a, xs)`, which builds a matrix literal such as " *
                    "`[x y; z w]`, for elements $XS stored in an array of $T. It supports real and complex " *
                    "floating-point numbers, and other immutable numbers stored without a conversion."
            )
        )
    end

    @inline hvcat_zero(x::Union{Integer, HvcatFloat}) = zero(x)
    @inline hvcat_zero(x) = EnzymeCore.make_zero(x)

    # The derivative of an `x::X` from that of the element of `a` it was stored in. A real number
    # stored in a complex element moves only the real part.
    @inline function hvcat_adjoint(::Type{X}, d::T) where {X, T}
        X === T && return d
        return X <: Complex ? X(d) : X(real(d))
    end

    # The derivative of the `k`th element of `xs`, where `da` is the shadow of `a`, or `nothing` if
    # `a` is constant. The store overwrites the element of `a`, whose derivative becomes zero.
    struct HvcatAdjoint{XS <: Tuple, DA <: Union{Nothing, Array}}
        xs::XS
        da::DA
    end
    @inline (adjoint::HvcatAdjoint{<:Tuple, Nothing})(k::Int) = hvcat_zero(adjoint.xs[k])
    @inline function (adjoint::HvcatAdjoint{<:Tuple, <:Array})(k::Int)
        x, da = adjoint.xs[k], adjoint.da
        i, j = fldmod1(k, size(da, 2))
        l = i + (j - 1) * size(da, 1)
        d = da[l]
        da[l] = hvcat_zero(d)
        return Compiler.guaranteed_const(typeof(x)) ? hvcat_zero(x) : hvcat_adjoint(typeof(x), d)
    end

    @inline hvcat_adjoints(da, xs::Tuple) = ntuple(HvcatAdjoint(xs, da), Val(fieldcount(typeof(xs))))

    # The result of the reverse rule in one lane of a batch. With runtime activity, the primal
    # itself in place of the shadow marks a constant.
    struct HvcatLane{RuntimeActivity, O <: Annotation, I <: Annotation, S}
        out::O
        inp::I
        saved::S
    end
    @inline function (lane::HvcatLane{RuntimeActivity, O, I, S})(b::Int) where {RuntimeActivity, O, I, S}
        out, inp = lane.out, lane.inp
        da = O <: Const ? nothing : O <: BatchDuplicated ? out.dval[b] : out.dval
        if da === nothing || (RuntimeActivity && da === out.val)
            return I <: Active ? hvcat_adjoints(nothing, inp.val) : nothing
        elseif I <: Active
            return hvcat_adjoints(da, inp.val)
        end
        if S <: Tuple{Array, Vararg{Array}}
            copyto!(da, lane.saved[b])
            return nothing
        end
        for l in 1:fieldcount(typeof(inp.val))
            da[l] = hvcat_zero(da[l])
        end
        return nothing
    end

    # The zero shadow of `x` for an array of references. Derivatives are added in place, so each
    # entry needs memory of its own, but equal numbers can share one box.
    @noinline function hvcat_unshared_zero(x::X)::Any where {X}
        isbitstype(X) && !Compiler.guaranteed_const(X) || return EnzymeCore.make_zero(x)
        zero_x = Ref(hvcat_zero(x))
        return GC.@preserve zero_x ccall(:jl_new_bits, Any, (Any, Ptr{Cvoid}), X, Base.unsafe_convert(Ptr{X}, zero_x))
    end

    # Give the constants stored in `out`, whose elements are not plain bits, their zero shadows in
    # one lane. Return the references this replaces: they lead to the derivatives of the elements
    # that the constants overwrite, so the reverse rule puts them back.
    struct HvcatConstants{RuntimeActivity, O <: Annotation}
        out::O
    end
    @inline function (constants::HvcatConstants{RuntimeActivity, O})(b::Int) where {RuntimeActivity, O}
        a = constants.out.val
        da = O <: BatchDuplicated ? constants.out.dval[b] : constants.out.dval
        inactive = RuntimeActivity && da === a
        saved = if Base.allocatedinline(eltype(a))
            nothing
        elseif inactive
            similar(da, map(Returns(0), size(da))) # one tape type for all lanes
        else
            copy(da)
        end
        if !inactive
            for l in eachindex(a)
                da[l] = hvcat_unshared_zero(a[l])
            end
        end
        return saved
    end

    # The shadow of the result of `hvcat_fill!`, which is its destination `out`, if that is `Const`.
    # With runtime activity the primal itself marks a constant, which it is with constant elements.
    function constant_hvcat_shadow(config, out::Const, inp::Annotation)
        if inp isa Const && EnzymeRules.runtime_activity(config)
            EnzymeRules.width(config) == 1 && return out.val
            return ntuple(Returns(out.val), Val(EnzymeRules.width(config)))
        end
        msg = Compiler.CONSTANT_STORAGE_HEADLINE * "\n\n" *
            "The result of `hvcat_fill!(a, xs)` needs a derivative, but the destination `a` is constant. " *
            "Pass the argument holding `a` as `Duplicated(x, make_zero(x))` or allocate `a` inside the differentiated call."
        throw(Compiler.EnzymeRuntimeActivityError(msg, nothing, nothing))
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        out isa Const || check_hvcat_stores(out.val, inp)
        primal = if EnzymeRules.needs_primal(config)
            out.val
        else
            nothing
        end
        shadow = if EnzymeRules.needs_shadow(config)
            out isa Const ? constant_hvcat_shadow(config, out, inp) : out.dval
        else
            nothing
        end
        func.val(out.val, inp.val)
        saved = if inp isa Const && !(out isa Const) && !isbitstype(eltype(out.val))
            constants = HvcatConstants{EnzymeRules.runtime_activity(config), typeof(out)}(out)
            ntuple(constants, Val(EnzymeRules.width(config)))
        else
            nothing
        end
        return EnzymeRules.AugmentedReturn(primal, shadow, saved)
    end

    function EnzymeRules.reverse(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            saved,
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        lane = HvcatLane{EnzymeRules.runtime_activity(config), typeof(out), typeof(inp), typeof(saved)}(out, inp, saved)
        width = EnzymeRules.width(config)
        dinps = ntuple(lane, Val(width))
        inp isa Active || return (nothing, nothing)
        return (nothing, width == 1 ? dinps[1] : dinps)
    end
end

function EnzymeRules.forward(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    if EnzymeRules.needs_primal(config)
        return o
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    @assert !(o isa Active)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    primal = EnzymeRules.needs_primal(config) ? o.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? o.dval : nothing

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(Base.finalizer)}, dret, tape, f::Const, o)
    # No-op
    return (nothing, nothing)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        RT,
        prev::Annotation{T},
    ) where {T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            shadow = EnzymeCore.make_zero(prev.val)
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
            else
                return shadow
            end
        else
            shadows = ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadows)
            else
                return shadows
            end
        end
    else
        return primal
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        ::Type{RT},
        prev::Annotation{T},
    ) where {RT, T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    shadow = if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            EnzymeCore.make_zero(prev.val)
        else
            ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
        end
    else
        nothing
    end

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(EnzymeCore.make_zero)},
        dret,
        tape,
        prev::Annotation,
    )
    # The result can carry an Active seed (one per lane in a batch). None
    # of it flows back to the input, even for a number beside an array.
    if prev isa Active
        return (zero_active_derivative(prev.val, Val(EnzymeRules.width(config))),)
    end
    return (nothing,)
end

# Locks
#
# Taking or releasing a lock carries no derivative information, but the
# region it protects is replayed in the reverse sweep, so the reverse pass must
# hold the same lock over the same region.  The adjoint of `lock` is therefore
# `unlock` and the adjoint of `unlock` is `lock`; `trylock` releases in the
# reverse pass exactly when it acquired in the forward pass.  The shadow lock
# is never touched.
#
# The closure-taking `lock(f, l)` / `trylock(f, l)` methods are deliberately
# not matched, since `f` may be active; they reach these rules through the
# inner single-argument calls.

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    return EnzymeRules.needs_primal(config) ? acquired : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.lock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.unlock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.lock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    primal = EnzymeRules.needs_primal(config) ? acquired : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, acquired)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        tape::Bool,
        l::Annotation{<:Base.AbstractLock},
    )
    if tape
        Base.unlock(l.val)
    end
    return (nothing,)
end

# Base.sync_end
#
# In forward mode, `newtask_fwd` runs the primal and all shadow lanes in a single task, the one
# in `c.val`, so running `Base.sync_end(c.val)` suffices. The shadow tasks in the shadow
# channel(s) only hold the tangents of the results.
#
# In reverse mode, `newtask_augfwd` makes a primal task and a shadow whose task runs the reverse
# pass (with several lanes, that of the first lane, see `Compiler.LaneTask`), which `put!` pushes
# into the shadow channel(s). Running `Base.sync_end(c.val)` in the augmented primal drains
# `c.val` while leaving each shadow channel's `data` buffer intact (so preceding `put!`/`push!`
# reverse passes such as `jl_array_grow_end_rev` on Julia 1.10 also see the expected length).
#
# `sync_end` waits for every task, so its rule does what the rule of `wait` does for each of
# them: the augmented primal counts the wait, and the reverse pass starts the reverse pass of
# the task if this wait is the last one to be reversed (`Compiler.last_wait!`).

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    return nothing
end

# The shadow channel that holds the tasks of the reverse passes: the first lane's that is not
# the channel itself, which is how runtime activity marks an inactive one. The tasks of the
# other lanes stand for the same reverse passes.
synced_shadow(config, ::Const{Channel{Any}}) = nothing
function synced_shadow(config, c::Annotation{Channel{Any}})
    if EnzymeRules.width(config) == 1
        return EnzymeRules.runtime_activity(config) && c.dval === c.val ? nothing : c.dval
    end
    for dc in c.dval
        EnzymeRules.runtime_activity(config) && dc === c.val && continue
        return dc
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    dc = synced_shadow(config, c)
    if dc !== nothing
        for i in eachindex(dc.data)
            task = dc.data[i]
            task isa Task && Enzyme.Compiler.runtime_wait_aug(task)
        end
    end
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Const{Channel{Any}},
    )
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Annotation{Channel{Any}},
    )
    dc = synced_shadow(config, c)
    if dc !== nothing
        for i in length(dc.data):-1:1
            task = dc.data[i]
            task isa Task && Enzyme.Compiler.runtime_wait_rev(task)
        end
    end
    return (nothing,)
end
