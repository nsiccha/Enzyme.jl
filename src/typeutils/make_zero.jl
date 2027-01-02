@inline function EnzymeCore.make_zero(x::FT)::FT where {FT <: AbstractFloat}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(x::Complex{FT})::Complex{FT} where {FT <: AbstractFloat}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(
        x::Array{FT, N},
    )::Array{FT, N} where {FT <: AbstractFloat, N}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(
        x::Array{Complex{FT}, N},
    )::Array{Complex{FT}, N} where {FT <: AbstractFloat, N}
    return Base.zero(x)
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            x::GenericMemory{kind, FT},
        )::GenericMemory{kind, FT} where {FT <: AbstractFloat, kind}
        return Base.zero(x)
    end
    @inline function EnzymeCore.make_zero(
            x::GenericMemory{kind, Complex{FT}},
        )::GenericMemory{kind, Complex{FT}} where {FT <: AbstractFloat, kind}
        return Base.zero(x)
    end
end

# `make_zero(x)` and `make_zero!(x)` without a `seen` table, for a tuple or named
# tuple (nested to any depth) of numbers, type objects, and Arrays and
# `Ref`s of floating-point numbers, or for such a `Ref` itself: the active point a
# gradient of several arguments takes. Only Base types qualify, so no package can
# give a part of such a value a `make_zero` method of its own.
#
# The table costs more than such a shadow: `IdDict()` is two allocations and 336
# bytes, and each lookup and insertion is a hash-table call. A copy needs it here
# only to give two references to one Array or `Ref` one shadow, so
# `make_zero_aliased` checks that instead. An in-place zeroing never needs it:
# zeroing one array twice is harmless, and nothing in such a value can reach
# itself. Any other value keeps the general path below.
const MakeZeroFloat = Union{Base.IEEEFloat, Complex{Float16}, Complex{Float32}, Complex{Float64}}
const MakeZeroInactive = Union{Base.BitInteger, Bool, Nothing, DataType}

# The most Arrays and `Ref`s a copy compares pairwise instead of using a table
# (at 32 `Ref`s of one type the 496 comparisons cost less than half of what the
# table does), and the most fields of one tuple the fast paths take.
const MAKE_ZERO_FLAT_LEAVES = 32
const MAKE_ZERO_FLAT_FIELDS = 32

# The number of Arrays and `Ref`s in a value of type `T` built only from the types
# above, or -1 when `T` is any other type. With `scalars = false` (zeroing in
# place) a floating-point number is excluded too: no tuple field can be zeroed in
# place, so the general path raises its error for it.
Base.@assume_effects :foldable function make_zero_flat_leaves(
        @nospecialize(T::Type), scalars::Bool,
    )::Int
    Base.isconcretetype(T) || return -1
    if T <: MakeZeroFloat
        return scalars ? 0 : -1
    elseif T <: MakeZeroInactive
        return 0
    elseif T <: Array || T <: Base.RefValue
        FT = eltype(T)
        return Base.isconcretetype(FT) && FT <: MakeZeroFloat ? 1 : -1
    elseif T <: Tuple || T <: NamedTuple
        nf = fieldcount(T)
        nf <= MAKE_ZERO_FLAT_FIELDS || return -1
        n = 0
        for i in 1:nf
            k = make_zero_flat_leaves(fieldtype(T, i), scalars)
            k < 0 && return -1
            n += k
        end
        return n
    end
    return -1
end

# The shadow of a value `make_zero_flat_leaves` accepts, as the general path makes it.
@inline make_zero_flat(x::MakeZeroFloat) = zero(x)
@inline make_zero_flat(x::MakeZeroInactive) = x
@inline make_zero_flat(x::Array) = Base.zero(x)
@inline make_zero_flat(::Base.RefValue{T}) where {T} = Base.RefValue{T}(zero(T))
@inline make_zero_flat(x::Tuple) = ntuple(MakeZeroFlatField(x), Val(length(x)))
@inline make_zero_flat(x::NamedTuple{A}) where {A} = NamedTuple{A}(make_zero_flat(values(x)))

# A standalone array with only scalar leaves in each element cannot contain
# aliases. Use the same field-wise zeros as for a tuple point. Recursive
# calls with a shared IdDict must still register the array itself.
@inline function EnzymeCore.make_zero(
        prev::Array{T}, copy_if_inactive::Val,
    ) where {T <: Union{Tuple, NamedTuple}}
    if make_zero_flat_leaves(T, true) == 0 && !guaranteed_const(typeof(prev))
        return map!(make_zero_flat, similar(prev), prev)
    end
    return EnzymeCore.make_zero(typeof(prev), IdDict(), prev, copy_if_inactive)
end

# Field `i` of such a tuple, zeroed: `ntuple` with a callable unrolls at every
# length the fast path takes, where Base's `map` stops at 32 fields.
struct MakeZeroFlatField{P}
    prev::P
end
@inline function (f::MakeZeroFlatField{P})(i::Int) where {P}
    x = getfield(f.prev, i)
    # Dispatch on a type object can widen the inferred field on Julia 1.10.
    return fieldtype(P, i) === DataType ? x : make_zero_flat(x)
end

# The Arrays and `Ref`s of such a value, as a tuple.
@inline make_zero_flat_refs(x::Union{Array, Base.RefValue}) = (x,)
@inline make_zero_flat_refs(::Union{MakeZeroFloat, MakeZeroInactive}) = ()
@inline make_zero_flat_refs(x::NamedTuple) = make_zero_flat_refs(values(x))
@inline make_zero_flat_refs(::Tuple{}) = ()
@inline function make_zero_flat_refs(x::Tuple)
    return (make_zero_flat_refs(first(x))..., make_zero_flat_refs(Base.tail(x))...)
end

# Whether two elements of `x` are one object. `===` of two values of different
# types folds to `false`, so only elements of one type are compared at run time.
@inline make_zero_aliased(::Tuple{}) = false
@inline function make_zero_aliased(x::Tuple)
    return make_zero_aliases(first(x), Base.tail(x)) || make_zero_aliased(Base.tail(x))
end
@inline make_zero_aliases(x, ::Tuple{}) = false
@inline make_zero_aliases(x, ys::Tuple) = x === first(ys) || make_zero_aliases(x, Base.tail(ys))

@inline function EnzymeCore.make_zero(
        prev::T, ::Val{false} = Val(false),
    )::T where {T <: Union{Tuple, NamedTuple, Base.RefValue}}
    n = make_zero_flat_leaves(T, true)
    if 0 <= n <= MAKE_ZERO_FLAT_LEAVES && !make_zero_aliased(make_zero_flat_refs(prev))
        return make_zero_flat(prev)
    end
    return EnzymeCore.make_zero(T, IdDict(), prev, Val(false))
end

# Zero in place a value `make_zero_flat_leaves(T, false)` accepts.
@inline make_zero_flat!(x::Array{T}) where {T} = (fill!(x, zero(T)); nothing)
@inline make_zero_flat!(x::Base.RefValue{T}) where {T} = (x[] = zero(T); nothing)
@inline make_zero_flat!(::MakeZeroInactive) = nothing
@inline make_zero_flat!(x::NamedTuple) = make_zero_flat!(values(x))
@inline make_zero_flat!(::Tuple{}) = nothing
@inline function make_zero_flat!(x::Tuple)
    make_zero_flat!(first(x))
    return make_zero_flat!(Base.tail(x))
end


# The zero `x`, as an object of its own if a field or an element of the declared type `T` holds it as one.
#
# Julia keeps a number in a field without a concrete type, such as `a::Any`, as an object, and
# Reverse adds to the number in that object. But compiled code returns a zero as one ready-made
# object. All such fields then shared one zero: each got the sum of all derivatives, and the next
# `make_zero` returned that sum.
@inline function make_zero_own(@nospecialize(T::Type), @nospecialize(x))
    return make_zero_boxes(T) && isbits(x) && !isa(x, NumberWithoutDerivative) ? make_zero_new_object(x) : x
end
@inline function make_zero_new_object(@nospecialize(x))
    # The common types without a call dispatched at run time.
    x isa Float64 && return make_zero_computed_object(x)
    x isa Float32 && return make_zero_computed_object(x)
    return make_zero_computed_object(x)
end
# `x` can be the ready-made object, and a program can have changed the number in that one, for example
# with a shadow that it writes as `Duplicated(p, P(0.0))`. So do not copy `x`, but compute the zero in
# code for its type, which does not hold it as an object.
@noinline function make_zero_computed_object(x::T) where {T}
    zero_of_x = Ref{T}(make_zero(x))
    return GC.@preserve zero_of_x new_bits_object(T, Base.unsafe_convert(Ptr{T}, zero_of_x))
end
new_bits_object(T::DataType, bits::Ptr) = ccall(:jl_new_bits, Any, (Any, Ptr{Cvoid}), T, bits)
# A new object that holds the same number as the object `x`.
@noinline copy_number_object(@nospecialize(x)) =
    GC.@preserve x new_bits_object(typeof(x), ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x))
# These never change in a shadow, so they need no object of their own. This is only for speed.
const NumberWithoutDerivative = Union{Base.BitInteger, Bool, Char, Nothing, Missing}
# `make_zero(x)` for a call from generated code, which holds the result as an object.
make_zero_object(@nospecialize(x)) = make_zero_own(Any, make_zero(x))
# Whether a field or an element of the declared type `T` can hold a number as an object of its own.
Base.@assume_effects :foldable function make_zero_boxes(@nospecialize(T::Type))::Bool
    return !Base.isconcretetype(T) && !Base.allocatedinline(T)
end
Base.@assume_effects :foldable function make_zero_has_boxes(@nospecialize(T::Type))::Bool
    return any(make_zero_boxes, fieldtypes(T))
end

# The shadow the table `seen` holds for `prev`. Every method below stores a shadow
# of `prev`'s own type, and so does `deepcopy_internal`. Asserting that type keeps
# the read inferred: without it a method's return type annotation converts the
# untyped table entry, which is a call dispatched at run time.
@inline make_zero_seen(seen::IdDict, prev::T) where {T} = seen[prev]::T

# Record `shadow` as the shadow of `prev`. `setindex!` of an `IdDict` takes both
# unspecialized, and on Julia 1.10 the code Enzyme compiles reaches such a method
# through `jl_invoke`. Inlined here, only the table's own runtime call remains.
@inline function make_zero_seen!(seen::IdDict, shadow, prev)
    @inline setindex!(seen, shadow, prev)
    return nothing
end


@inline function EnzymeCore.make_zero(
        ::Type{Array{Union{}, N}},
        seen::IdDict,
        prev::Array{Union{}, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{Union{}, N} where {copy_if_inactive, N}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    newa = copy(prev)
    make_zero_seen!(seen, newa, prev)
    return newa
end

@inline function EnzymeCore.make_zero(
        ::Type{Array{FT, N}},
        seen::IdDict,
        prev::Array{FT, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{FT, N} where {copy_if_inactive, FT <: AbstractFloat, N}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    newa = Base.zero(prev)
    make_zero_seen!(seen, newa, prev)
    return newa
end
@inline function EnzymeCore.make_zero(
        ::Type{Array{Complex{FT}, N}},
        seen::IdDict,
        prev::Array{Complex{FT}, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{Complex{FT}, N} where {copy_if_inactive, FT <: AbstractFloat, N}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    newa = Base.zero(prev)
    make_zero_seen!(seen, newa, prev)
    return newa
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            ::Type{GenericMemory{kind, FT}},
            seen::IdDict,
            prev::GenericMemory{kind, FT},
            ::Val{copy_if_inactive} = Val(false),
        )::GenericMemory{kind, FT} where {copy_if_inactive, FT <: AbstractFloat, kind}
        if haskey(seen, prev)
            return make_zero_seen(seen, prev)
        end
        newa = Base.zero(prev)
        make_zero_seen!(seen, newa, prev)
        return newa
    end
    @inline function EnzymeCore.make_zero(
            ::Type{GenericMemory{kind, Complex{FT}}},
            seen::IdDict,
            prev::GenericMemory{kind, Complex{FT}},
            ::Val{copy_if_inactive} = Val(false),
        )::GenericMemory{kind, Complex{FT}} where {copy_if_inactive, FT <: AbstractFloat, kind}
        if haskey(seen, prev)
            return make_zero_seen(seen, prev)
        end
        newa = Base.zero(prev)
        make_zero_seen!(seen, newa, prev)
        return newa
    end
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: AbstractFloat}
    return RT(0)
end

# The shadow of `x`, a field or an element of a value. `x` is the only argument that has its
# type, so that inference splits the call over the types a field can have. Code that does not
# know the type looks up the method at run time; the commonest values skip that.
@inline function make_zero_part(seen::IdDict, @nospecialize(x), copy_if_inactive::Val)
    x isa Union{Nothing, Symbol, Int, Bool} && return x
    x isa Float64 && return zero(x)
    x isa Vector{Float64} && return EnzymeCore.make_zero(Vector{Float64}, seen, x, copy_if_inactive)
    return EnzymeCore.make_zero(Core.Typeof(x), seen, x, copy_if_inactive)
end

@inline function EnzymeCore.make_zero(
        ::Type{Complex{RT}},
        seen::IdDict,
        prev::Complex{RT},
        ::Val{copy_if_inactive} = Val(false),
    )::Complex{RT} where {copy_if_inactive, RT <: AbstractFloat}
    return Complex{RT}(0)
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Array}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    if guaranteed_const(RT)
        return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
    end
    newa = RT(undef, size(prev))
    make_zero_seen!(seen, newa, prev)
    for I in eachindex(prev)
        if isassigned(prev, I)
            @inbounds newa[I] = make_zero_own(eltype(RT), make_zero_part(seen, prev[I], Val(copy_if_inactive)))
        end
    end
    return newa
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            ::Type{RT},
            seen::IdDict,
            prev::RT,
            ::Val{copy_if_inactive} = Val(false),
        )::RT where {copy_if_inactive, RT <: GenericMemory}
        if haskey(seen, prev)
            return make_zero_seen(seen, prev)
        end
        if guaranteed_const(RT)
            return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
        end
        newa = RT(undef, size(prev))
        make_zero_seen!(seen, newa, prev)
        for I in eachindex(prev)
            if isassigned(prev, I)
                @inbounds newa[I] = make_zero_own(eltype(RT), make_zero_part(seen, prev[I], Val(copy_if_inactive)))
            end
        end
        return newa
    end
end

@static if VERSION < v"1.11-"
else
    # A `MemoryRef` must point into the shadow of its `Memory`. The generic struct method
    # would zero the `Memory` but copy the `ptr_or_offset` field, leaving the shadow
    # `MemoryRef` pointing into the primal data.
    @inline function EnzymeCore.make_zero(
            ::Type{RT},
            seen::IdDict,
            prev::RT,
            ::Val{copy_if_inactive} = Val(false),
        )::RT where {copy_if_inactive, RT <: GenericMemoryRef}
        if haskey(seen, prev)
            return make_zero_seen(seen, prev)
        end
        if guaranteed_const(RT)
            return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
        end
        mem = prev.mem
        newmem = EnzymeCore.make_zero(Core.Typeof(mem), seen, mem, Val(copy_if_inactive))
        # `memoryrefoffset` is 1-based; no bounds check, so that refs into empty
        # memories (e.g. of an empty `Vector`) are supported as well
        newref = Base.memoryref(newmem)
        offset = Base.memoryrefoffset(prev)
        if offset != 1
            newref = @inbounds Base.memoryref(newref, offset)
        end
        make_zero_seen!(seen, newref, prev)
        return newref
    end
end

# Field `i` of a tuple of type `RT`, zeroed. A callable struct rather than a closure,
# so that `fieldtype(RT, i)` folds for each constant `i`, and each field's
# `make_zero` dispatches statically.
struct MakeZeroTupleField{RT, copy_if_inactive, S, P}
    seen::S
    prev::P
end

@inline function MakeZeroTupleField{RT, copy_if_inactive}(
        seen::S, prev::P,
    ) where {RT, copy_if_inactive, S, P}
    return MakeZeroTupleField{RT, copy_if_inactive, S, P}(seen, prev)
end

@inline function (f::MakeZeroTupleField{RT, copy_if_inactive})(
        i::Int,
    ) where {RT, copy_if_inactive}
    return EnzymeCore.make_zero(
        fieldtype(RT, i), f.seen, getfield(f.prev, i), Val(copy_if_inactive)
    )
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Tuple}
    if !Base.isconcretetype(RT)
        # A tuple type with an abstract or `Vararg` field: zero the tuple as the
        # concrete type it has.
        return EnzymeCore.make_zero(Core.Typeof(prev), seen, prev, Val(copy_if_inactive))
    end
    f = MakeZeroTupleField{RT, copy_if_inactive}(seen, prev)
    N = fieldcount(RT)
    # Unrolled up to `MAKE_ZERO_FLAT_FIELDS` fields, as Base's `map` over a tuple is;
    # a longer tuple loops, and its `make_zero` calls still dispatch statically
    # when all its fields have one type.
    return N <= MAKE_ZERO_FLAT_FIELDS ? ntuple(f, Val(N)) : ntuple(f, N)
end

# The named tuple of type `NT` with the fields `x`, each of them its own object where `NT` does
# not store it inline.
@inline function make_zero_named_tuple(::Type{NT}, x::Tuple) where {NT <: NamedTuple}
    make_zero_has_boxes(NT) || return NT(x)
    return make_zero_boxed_named_tuple(NT, x)::NT
end
@noinline function make_zero_boxed_named_tuple(@nospecialize(NT::Type), @nospecialize(x::Tuple))
    flds = Any[make_zero_own(fieldtype(NT, i), getfield(x, i)) for i in 1:length(x)]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), NT, flds, length(flds))
end

@inline function EnzymeCore.make_zero(
        ::Type{NamedTuple{A, RT}},
        seen::IdDict,
        prev::NamedTuple{A, RT},
        ::Val{copy_if_inactive} = Val(false),
    )::NamedTuple{A, RT} where {copy_if_inactive, A, RT}
    # A field declared as Type{Int} holds Int, whose type in a tuple is DataType.
    # Use the values' concrete tuple type and restore the declarations on return.
    prevtup = values(prev)
    TT = Core.Typeof(prevtup)
    zeros = EnzymeCore.make_zero(TT, seen, prevtup, Val(copy_if_inactive))
    return make_zero_named_tuple(NamedTuple{A, RT}, zeros)
end

@inline function EnzymeCore.make_zero(
        ::Type{Core.Box},
        seen::IdDict,
        prev::Core.Box,
        ::Val{copy_if_inactive} = Val(false),
    ) where {copy_if_inactive}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    prev2 = prev.contents
    res = Core.Box()
    make_zero_seen!(seen, res, prev)
    res.contents = make_zero_own(Any, EnzymeCore.make_zero(Core.Typeof(prev2), seen, prev2, Val(copy_if_inactive)))
    return res
end

@inline function EnzymeCore.make_zero(
        ::Type{Core.SimpleVector},
        seen::IdDict,
        prev::Core.SimpleVector,
        ::Val{copy_if_inactive} = Val(false),
    )::Core.SimpleVector where {copy_if_inactive}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    data = Vector{Any}(undef, length(prev))
    for i in eachindex(prev)
        v = prev[i]
        @inbounds data[i] = make_zero_own(Any, EnzymeCore.make_zero(Core.Typeof(v), seen, v, Val(copy_if_inactive)))
    end
    newa = Core.svec(data...)
    make_zero_seen!(seen, newa, prev)
    return newa
end

# The shadow of a dictionary has the keys of `prev` themselves, as a lookup in it uses them, also if a key is a value
# with a derivative of its own. Each value is at the same place of the table as in `prev`: the derivative of a lookup
# takes the place from `prev`, and entries that are inserted anew can get other places.
@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Dict}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    res = copy(prev)
    make_zero_seen!(seen, res, prev)
    vals = EnzymeCore.make_zero(typeof(prev.vals), seen, prev.vals, Val(copy_if_inactive))
    # Values without a derivative are shared, but not the table that has them.
    if vals !== prev.vals
        res.vals = vals
    end
    return res
end

# The table of an `IdDict` has the keys and the values in turn, and numbers in boxes even if the type of the values is
# concrete. Reverse needs a box of its own for each number.
@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: IdDict}
    if haskey(seen, prev)
        return make_zero_seen(seen, prev)
    end
    if !copy_if_inactive && guaranteed_const(RT)
        return prev
    end
    res = copy(prev)
    make_zero_seen!(seen, res, prev)
    table = res.ht
    at = Base._oidd_nextind(table, 0)
    while at != -1
        v = table[at + 2]
        new_v = EnzymeCore.make_zero(Core.Typeof(v), seen, v, Val(copy_if_inactive))
        table[at + 2] = make_zero_own(Any, new_v)
        at = Base._oidd_nextind(table, at + 2)
    end
    return res
end

# Runtime objects that make_zero shares with the primal instead of copying, also
# under `copy_if_inactive`. A
# `Task` holds no derivative, and a field-wise copy is not a task: it is smaller
# than the runtime's task struct, so the next garbage collection reads past it
# and crashes. A `Core.Binding` is the identity of a global variable. Both are
# reached from data through a lock's owner, a condition's wait queue, or a
# `GlobalRef`. `Task` stays active: the rules for spawned tasks make their own
# shadow tasks.
const MakeZeroShared = Union{Task, Core.Binding}

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: MakeZeroShared}
    return prev
end

# Whether field `i` of `T` is declared `const`, or `@atomic`. Julia keeps these marks in
# memory that `T.name` points to, and that memory has another address in every process. For
# a `T` the compiler knows, Julia 1.10, 1.12 and 1.13 before 1.13.3 write the address into
# the compiled code as a number (JuliaLang/julia#61590). In a package image that number is
# stale: a process that loads the image reads unmapped or unrelated memory. The barrier
# hides `T`, so the code reads the pointer from the type each time.
@inline is_const_field(@nospecialize(T::Type), i::Int) =
    Base.isconst(Base.inferencebarrier(T)::Type, i)::Bool
@inline is_atomic_field(@nospecialize(T::Type), i::Int) =
    Base.isfieldatomic(Base.inferencebarrier(T)::Type, i)::Bool

# Write `v` into field `i` of the mutable struct `x`: a `const` field through the
# runtime, an `@atomic` field with an atomic store, any other with `setfield!`.
@inline function make_zero_setfield!(@nospecialize(x), i::Int, @nospecialize(v))
    T = typeof(x)
    if is_const_field(T, i)
        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), x, i - 1, v)
    elseif is_atomic_field(T, i)
        setfield!(x, i, v, :sequentially_consistent)
    else
        setfield!(x, i, v)
    end
    return nothing
end

# Any other struct. The arguments are not specialized, so all calls dispatched at run time,
# one for each struct type an object graph holds, share one compiled method. A call of known
# types is still inferred for them and inlined.
@inline function EnzymeCore.make_zero(
        @nospecialize(RT::Type),
        seen::IdDict,
        @nospecialize(prev),
        ::Val{copy_if_inactive} = Val(false),
    ) where {copy_if_inactive}
    prev isa RT || throw(MethodError(EnzymeCore.make_zero, (RT, seen, prev, Val(copy_if_inactive))))
    # The only value of its type is its own shadow. This saves the lookup of `guaranteed_const`
    # at run time for most values without derivatives.
    Base.issingletontype(RT) && return prev::RT
    # A bits value contains no references. Reconstruct it field by field
    # without boxing its fields or walking an object graph.
    Base.isbitstype(RT) && return make_zero_immutable!(prev, nothing)::RT
    # A mutable struct is looked up in `seen`, where it is found by its address. An immutable one
    # would be found by its contents, and two fields with equal contents would share one shadow.
    # `deepcopy` does not look it up either.
    Base.ismutabletype(RT) && haskey(seen, prev) && return seen[prev]::RT
    if guaranteed_const(RT)
        return (copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev)::RT
    end
    return make_zero_struct(RT, seen, prev, Val(copy_if_inactive))
end

# The shadow of `prev`, a struct of type `RT` that may hold derivatives and is not in `seen`.
@inline function make_zero_struct(
        @nospecialize(RT::Type), seen::IdDict, @nospecialize(prev), copy_if_inactive::Val,
    )
    @assert !Base.isabstracttype(RT)
    @assert Base.isconcretetype(RT)
    nf = fieldcount(RT)
    if ismutable(prev)
        y = ccall(:jl_new_struct_uninit, Any, (Any,), RT)::RT
        make_zero_seen!(seen, y, prev)
        for i in 1:nf
            if isdefined(prev, i)
                make_zero_setfield!(y, i, make_zero_field_object(RT, seen, getfield(prev, i), copy_if_inactive))
            end
        end
        return y
    end
    if nf == 0
        return prev::RT
    end
    flds = Vector{Any}(undef, nf)
    for i in 1:nf
        if isdefined(prev, i)
            flds[i] = make_zero_field_object(RT, seen, getfield(prev, i), copy_if_inactive)
        else
            nf = i - 1 # rest of tail must be undefined values
            break
        end
    end
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds, nf)::RT
end

# The same, compiled once for all types.
Base.@nospecializeinfer @noinline function make_zero_struct_shared(
        @nospecialize(RT::Type), seen::IdDict, @nospecialize(prev), copy_if_inactive::Val,
    )
    ismutable(prev) && haskey(seen, prev) && return seen[prev]::RT
    return make_zero_struct(RT, seen, prev, copy_if_inactive)
end

# The shadow of `x`, a field of a struct of type `RT`. A field of the struct's own type takes
# the same `make_zero` with the same answer of `guaranteed_const`, so it goes on to
# `make_zero_struct`; inference then meets no recursion for it, and inlines the struct.
@inline function make_zero_field(
        @nospecialize(RT::Type), seen::IdDict, @nospecialize(x), copy_if_inactive::Val,
    )
    Core.Typeof(x) === RT && return make_zero_struct_shared(RT, seen, x, copy_if_inactive)::RT
    return make_zero_part(seen, x, copy_if_inactive)
end
# The same for code that takes the number as an object, whatever the type of the field: even a
# typed field must not read its zero from the ready-made object.
@inline function make_zero_field_object(
        @nospecialize(RT::Type), seen::IdDict, @nospecialize(x), copy_if_inactive::Val,
    )
    isbits(x) || return make_zero_field(RT, seen, x, copy_if_inactive)
    return x isa NumberWithoutDerivative ? x : make_zero_new_object(x)
end

# Generator helper: build an immutable `T` from per-field expressions. Fields past
# `nf - n_uninitialized` may be undefined, and once one is, so are all later ones.
function new_immutable_expr(T::DataType, fieldexprs::Vector{Any}, record_seen::Bool)
    nf = fieldcount(T)
    ninit = nf - T.name.n_uninitialized
    vars = [Symbol(:z_, i) for i in 1:nf]
    exprs = Any[]
    for i in 1:(nf + 1)
        if i > ninit
            newexpr = Expr(:new, T, vars[1:(i - 1)]...)
            ret = record_seen ? :(y = $newexpr; seen[prev] = y; return y) : :(return $newexpr)
            if i > nf
                push!(exprs, ret)
            else
                push!(
                    exprs, :(
                        if !isdefined(prev, $i)
                            $ret
                        end
                    )
                )
            end
        end
        if i <= nf
            push!(exprs, :($(vars[i]) = $(fieldexprs[i])::$(fieldtype(T, i))))
        end
    end
    return Expr(:block, exprs...)
end

function make_zero_immutable!(prev::T, seen::S)::T where {T <: AbstractFloat, S}
    return zero(T)
end

function make_zero_immutable!(
        prev::Complex{T},
        seen::S,
    )::Complex{T} where {T <: AbstractFloat, S}
    return zero(Complex{T})
end

function make_zero_immutable_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        T,
        S,
        self,
        _prev,
        _seen,
    )
    @nospecialize T S self _prev _seen
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)

    no_seen = S === Nothing
    body = if res.state == AnyState
        quote
            Base.@_inline_meta
            return prev
        end
    elseif ismutabletype(T) || !Base.isconcretetype(T)
        quote
            Base.@_inline_meta
            @assert !ismutabletype($T)
            @assert !Base.isabstracttype($T)
            @assert Base.isconcretetype($T)
            return prev
        end
    else
        nf = fieldcount(T)
        if nf == 0
            # primitive types and singletons have nothing to zero; `new(T)` would be uninitialized
            quote
                Base.@_inline_meta
                return prev
            end
        else
            call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.make_zero!, xi)) : :(EnzymeCore.make_zero!(xi, seen))
            fieldexprs = Any[]
            for i in 1:nf
                FT = fieldtype(T, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                if ft_res.state == AnyState
                    push!(fieldexprs, :(getfield(prev, $i)))
                elseif Base.isconcretetype(FT) && !(FT <: Type)
                    if !ismutabletype(FT)
                        push!(fieldexprs, :(make_zero_immutable!(getfield(prev, $i), seen)))
                    else
                        push!(
                            fieldexprs, :(
                                let xi = getfield(prev, $i)
                                    $call
                                    xi
                                end
                            )
                        )
                    end
                else
                    push!(
                        fieldexprs, :(
                            let xi = getfield(prev, $i), ST = Core.Typeof(xi)
                                if guaranteed_const(ST)
                                    xi
                                elseif !ismutabletype(ST)
                                    make_zero_own(Any, make_zero_immutable!(xi, seen))
                                else
                                    $call
                                    xi
                                end
                            end
                        )
                    )
                end
            end
            if T <: Tuple
                quote
                    Base.@_inline_meta
                    return Core.tuple($(fieldexprs...))
                end
            else
                quote
                    Base.@_inline_meta
                    $(new_immutable_expr(T, fieldexprs, false))
                end
            end
        end
    end

    return _finish_make_zero_codeinfo(
        Core.svec(Symbol("#self#"), :prev, :seen),
        world,
        source,
        body,
        deps,
    )
end

@eval function make_zero_immutable!(prev::T, seen::S)::T where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_immutable_generator))
end

macro register_make_zero_inplace(sym)
    return quote
        @inline function $sym(
                prev::Base.RefValue{T},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            prev[] = zero(T)
            return nothing
        end

        @inline function $sym(
                prev::Base.RefValue{Complex{T}},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            prev[] = zero(Complex{T})
            return nothing
        end
        @inline function $sym(
                prev::Array{T, N},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, N, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            fill!(prev, zero(T))
            return nothing
        end

        @inline function $sym(
                prev::Array{Complex{T}, N},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, N, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            fill!(prev, zero(Complex{T}))
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(
                    prev::GenericMemory{kind, T},
                    seen::ST,
                )::Nothing where {T <: AbstractFloat, kind, ST}
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                fill!(prev, zero(T))
                return nothing
            end

            @inline function $sym(
                    prev::GenericMemory{kind, Complex{T}},
                    seen::ST,
                )::Nothing where {T <: AbstractFloat, kind, ST}
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                fill!(prev, zero(Complex{T}))
                return nothing
            end
        end

        @inline function $sym(
                prev::Base.RefValue{T};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Base.RefValue{Complex{T}};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Array{T, N};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Array{Complex{T}, N};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(
                    prev::GenericMemory{kind, T};
                    deduplicate::Union{Val{true}, Val{false}} = Val(true),
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end

            @inline function $sym(
                    prev::GenericMemory{kind, Complex{T}};
                    deduplicate::Union{Val{true}, Val{false}} = Val(true),
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end
        end

        @inline function $sym(prev::Array{T, N}, seen::ST)::Nothing where {T, N, ST}
            if guaranteed_const(T)
                return nothing
            end
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            for I in eachindex(prev)
                if isassigned(prev, I)
                    pv = prev[I]
                    SBT = Core.Typeof(pv)
                    if guaranteed_const(SBT)
                        continue
                    elseif !ismutabletype(SBT)
                        @inbounds prev[I] = make_zero_own(T, make_zero_immutable!(pv, seen))
                    else
                        isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
                    end
                end
            end
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(prev::GenericMemory{kind, T}, seen::ST)::Nothing where {T, kind, ST}
                if guaranteed_const(T)
                    return nothing
                end
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                for I in eachindex(prev)
                    if isassigned(prev, I)
                        pv = prev[I]
                        SBT = Core.Typeof(pv)
                        if guaranteed_const(SBT)
                            continue
                        elseif !ismutabletype(SBT)
                            @inbounds prev[I] = make_zero_own(T, make_zero_immutable!(pv, seen))
                        else
                            isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
                        end
                    end
                end
                return nothing
            end
        end

        @inline function $sym(
                prev::Base.RefValue{T},
                seen::ST,
            )::Nothing where {T, ST}
            if guaranteed_const(T)
                return nothing
            end
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            pv = prev[]
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev[] = make_zero_own(T, make_zero_immutable!(pv, seen))
            else
                isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Core.Box, seen::ST)::Nothing where {ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            pv = prev.contents
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev.contents = make_zero_own(Any, make_zero_immutable!(pv, seen))
            else
                isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Dict, seen::ST)::Nothing where {ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            for (k, v) in prev
                SBT = Core.Typeof(v)
                if guaranteed_const(SBT)
                    continue
                elseif !ismutabletype(SBT)
                    prev[k] = make_zero_own(valtype(prev), make_zero_immutable!(v, seen))
                else
                    isnothing(seen) ? _make_zero_no_seen!($sym, v) : $sym(v, seen)
                end
            end
            return nothing
        end

        # Without `setindex!`, which can move the values to other places of the table.
        @inline function $sym(prev::IdDict, seen::ST)::Nothing where {ST}
            if seen !== nothing
                prev in seen && return nothing
                push!(seen, prev)
            end
            table = prev.ht
            at = Base._oidd_nextind(table, 0)
            while at != -1
                v = table[at + 2]
                SBT = Core.Typeof(v)
                if !guaranteed_const(SBT)
                    if !ismutabletype(SBT)
                        table[at + 2] = make_zero_own(Any, make_zero_immutable!(v, seen))
                    else
                        isnothing(seen) ? _make_zero_no_seen!($sym, v) : $sym(v, seen)
                    end
                end
                at = Base._oidd_nextind(table, at + 2)
            end
            return nothing
        end

        @inline function $sym(prev::MakeZeroShared, seen::ST)::Nothing where {ST}
            return nothing
        end
    end
end

@register_make_zero_inplace(Enzyme.make_zero!)
@register_make_zero_inplace(Enzyme.remake_zero!)

# Conservatively determine at compile time (in `world`) whether a value of type
# `T` could contain a reference cycle or two references to the same active
# mutable object. Inactive (`AnyState`) subtrees are skipped, recording their
# activity dependencies in `deps` so the caller attaches the proper backedges.
function _can_alias_mutable(
        @nospecialize(T),
        world::UInt,
        deps::Base.IdSet{Any},
        has_mut::Base.IdSet{Any} = Base.IdSet{Any}(),
        no_mut::Base.IdSet{Any} = Base.IdSet{Any}(),
    )::Bool
    T === Union{} && return false
    if T isa Union
        return _can_alias_mutable(T.a, world, deps, has_mut, no_mut) ||
            _can_alias_mutable(T.b, world, deps, has_mut, no_mut)
    end
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    res.state == AnyState && return false
    Base.isconcretetype(T) || return true
    Base.isbitstype(T) && return false
    T === Core.SimpleVector && return true
    T in no_mut && return false
    T in has_mut && return true
    push!(has_mut, T)
    n_before = length(has_mut)
    if T <: Array
        return _can_alias_mutable(T.parameters[1], world, deps, has_mut, no_mut) ||
            length(has_mut) > n_before
    end
    @static if VERSION >= v"1.11-"
        if T <: GenericMemory
            return _can_alias_mutable(T.parameters[2], world, deps, has_mut, no_mut) ||
                length(has_mut) > n_before
        end
    end
    if T <: Dict
        return _can_alias_mutable(T.parameters[2], world, deps, has_mut, no_mut) ||
            length(has_mut) > n_before
    end
    for i in 1:fieldcount(T)
        _can_alias_mutable(fieldtype(T, i), world, deps, has_mut, no_mut) && return true
    end
    if !ismutabletype(T) && length(has_mut) == n_before
        delete!(has_mut, T)
        push!(no_mut, T)
    end
    return false
end

# Conservatively determine at compile time (in `world`) whether a value of type
# `T` could contain a reference cycle through active objects, by looking for a
# cycle among the types `make_zero!` recurses into (`visiting` holds the types on
# the current path, `acyclic` the ones already cleared). Unlike
# `_can_alias_mutable`, this is false for a type that merely holds the same
# mutable type twice, e.g. `Tuple{Vector{Float64}, Vector{Float64}}`.
function _can_cycle_mutable(
        @nospecialize(T),
        world::UInt,
        deps::Base.IdSet{Any},
        visiting::Base.IdSet{Any} = Base.IdSet{Any}(),
        acyclic::Base.IdSet{Any} = Base.IdSet{Any}(),
    )::Bool
    T === Union{} && return false
    if T isa Union
        return _can_cycle_mutable(T.a, world, deps, visiting, acyclic) ||
            _can_cycle_mutable(T.b, world, deps, visiting, acyclic)
    end
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    res.state == AnyState && return false
    Base.isconcretetype(T) || return true
    Base.isbitstype(T) && return false
    T === Core.SimpleVector && return true
    T in visiting && return true
    T in acyclic && return false
    push!(visiting, T)
    if T <: Array
        _can_cycle_mutable(T.parameters[1], world, deps, visiting, acyclic) && return true
    elseif T <: Dict || @static(VERSION >= v"1.11-" ? T <: GenericMemory : false)
        _can_cycle_mutable(T.parameters[2], world, deps, visiting, acyclic) && return true
    else
        for i in 1:fieldcount(T)
            _can_cycle_mutable(fieldtype(T, i), world, deps, visiting, acyclic) && return true
        end
    end
    delete!(visiting, T)
    push!(acyclic, T)
    return false
end

@noinline function _throw_immutable_make_zero(@nospecialize(xi))
    throw(
        ArgumentError(
            string(
                "cannot set ",
                xi,
                " to zero in-place, as it contains differentiable values in immutable positions\n",
                "If the argument is known to have all immutable positions already zero (e.g. was the result of Enzyme.make_zero), Enzyme.remake_zero! will skip this error check.",
            )
        )
    )
end

# Generator helper: set field `i` of mutable `obj::T`, including `const` fields.
function setfield_expr(T::DataType, obj::Symbol, i::Int, val::Symbol)
    if Base.isconst(T, i)
        return :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), $obj, $(i - 1), $val))
    end
    if Base.isfieldatomic(T, i)
        return :(setfield!($obj, $i, $val, :sequentially_consistent))
    end
    return :(setfield!($obj, $i, $val))
end

function _finish_make_zero_codeinfo(
        slotnames::Core.SimpleVector,
        world::UInt,
        source::Union{Method, LineNumberNode},
        @nospecialize(body),
        deps::Base.IdSet{Any},
        @nospecialize(method_sig = nothing),
    )
    stub = Core.GeneratedFunctionStub(identity, slotnames, Core.svec())
    ci = Enzyme.lower_generated_body(@__MODULE__, stub, world, source, body)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    edges = add_activity_edges!(Any[], deps, world, min_world, max_world)
    # `body` was chosen from the set of methods that match `method_sig`.
    if method_sig !== nothing
        add_method_set_edge!(edges, method_sig, world, min_world, max_world)
    end
    # Lowering may have given the code edges of its own (to the bindings it refers to, since
    # Julia 1.12); keep them.
    if isdefined(ci, :edges) && ci.edges !== nothing
        for edge in ci.edges
            push!(edges, edge)
        end
    end
    ci.edges = edges
    bound_worlds!(ci, min_world, max_world)
    return ci
end

# Generator of the generic 1-arg `fn(prev::T)`, with or without the `deduplicate` keyword,
# for `fn` either `make_zero!` or `remake_zero!`. The keyword reaches the generic method
# even for a type with a 1-arg method of its own, such as the one that
# `fn(prev::T, seen::IdSet{Any} = IdSet())` defines, so that method is called if there is
# one. Otherwise forward to the 2-arg method, with an `IdSet` if a value of type `T` needs
# one: to zero every mutable value once if `deduplicate`, otherwise only to terminate on a
# reference cycle.
function _make_zero_1arg_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        slotnames::Core.SimpleVector,
        @nospecialize(F),
        @nospecialize(T),
        deduplicate::Bool,
    )
    sig = Tuple{F, T}
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(sig, nothing, -1, world, false, lo, hi, Ptr{Int32}(C_NULL))
    generic = matches isa Vector && length(matches) == 1 &&
        (matches[1]::Core.MethodMatch).method.sig == Tuple{F, Any}
    fn = F.instance
    remake = fn === EnzymeCore.remake_zero!
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    body = if !generic
        quote
            Base.@_inline_meta
            return $fn(prev)
        end
    elseif res.state == AnyState ||
            (remake && res.state == ActiveState && Base.isconcretetype(T) && !ismutabletype(T))
        quote
            Base.@_inline_meta
            return nothing
        end
    elseif deduplicate ? _can_alias_mutable(T, world, deps) : _can_cycle_mutable(T, world, deps)
        quote
            Base.@_inline_meta
            return $fn(prev, Base.IdSet())
        end
    else
        quote
            Base.@_inline_meta
            return $fn(prev, nothing)
        end
    end
    return _finish_make_zero_codeinfo(slotnames, world, source, body, deps, sig)
end

# Generator helper shared by the generic 2-arg `make_zero!` and `remake_zero!` methods.
function _make_zero_2arg_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        @nospecialize(T),
        @nospecialize(S),
        remake::Bool,
    )
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    no_seen = S === Nothing

    body = if res.state == AnyState ||
            (remake && res.state == ActiveState && Base.isconcretetype(T) && !ismutabletype(T))
        quote
            Base.@_inline_meta
            return nothing
        end
    elseif !Base.isconcretetype(T)
        quote
            Base.@_inline_meta
            @assert !Base.isabstracttype($T)
            @assert Base.isconcretetype($T)
            return nothing
        end
    else
        nf = fieldcount(T)
        if nf == 0
            quote
                Base.@_inline_meta
                return nothing
            end
        else
            is_parent_mut = ismutabletype(T)
            dup_call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.make_zero!, xi)) :
                :(EnzymeCore.make_zero!(xi, seen))
            remake_call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.remake_zero!, xi)) :
                :(EnzymeCore.remake_zero!(xi, seen))
            exprs = Any[]
            for i in 1:nf
                FT = fieldtype(T, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                ft_res.state == AnyState && continue

                concrete_ft = Base.isconcretetype(FT) && !(FT <: Type)
                always_def = T <: Tuple || Base.isbitstype(FT)

                if concrete_ft
                    field_body = if is_parent_mut && !ismutabletype(FT)
                        quote
                            yi = make_zero_immutable!(xi, seen)
                            $(setfield_expr(T, :prev, i, :yi))
                        end
                    elseif ft_res.state == DupState
                        dup_call
                    elseif !remake
                        :(_throw_immutable_make_zero(xi))
                    elseif ft_res.state == MixedState
                        remake_call
                    else
                        # ActiveState in remake_zero! on an immutable parent: nothing to zero
                        continue
                    end
                    field_expr = quote
                        let xi = getfield(prev, $i)
                            $field_body
                        end
                    end
                else
                    field_body = if is_parent_mut
                        quote
                            if !guaranteed_const(SBT)
                                if !ismutabletype(SBT)
                                    yi = make_zero_own(Any, make_zero_immutable!(xi, seen))
                                    $(setfield_expr(T, :prev, i, :yi))
                                else
                                    $dup_call
                                end
                            end
                        end
                    elseif remake
                        quote
                            if !guaranteed_const(SBT)
                                if guaranteed_nonactive(SBT)
                                    $dup_call
                                else
                                    $remake_call
                                end
                            end
                        end
                    else
                        quote
                            if !guaranteed_const(SBT)
                                if guaranteed_nonactive(SBT)
                                    $dup_call
                                else
                                    _throw_immutable_make_zero(xi)
                                end
                            end
                        end
                    end
                    field_expr = quote
                        let xi = getfield(prev, $i), SBT = Core.Typeof(xi)
                            $field_body
                        end
                    end
                end
                if !always_def
                    field_expr = :(
                        if isdefined(prev, $i)
                            $field_expr
                        end
                    )
                end
                push!(exprs, field_expr)
            end
            # Only a mutable value is tracked in `seen`: a reference cycle has to pass
            # through one, and looking an immutable value up in an `IdSet{Any}` boxes it
            # and hashes everything it contains.
            if no_seen || !is_parent_mut
                quote
                    Base.@_inline_meta
                    $(exprs...)
                    return nothing
                end
            else
                quote
                    Base.@_inline_meta
                    prev in seen && return nothing
                    push!(seen, prev)
                    $(exprs...)
                    return nothing
                end
            end
        end
    end

    return _finish_make_zero_codeinfo(
        Core.svec(Symbol("#self#"), :prev, :seen),
        world,
        source,
        body,
        deps,
    )
end

function make_zero_inplace_generator(world::UInt, source::Union{Method, LineNumberNode}, F, T, D, self, fn, prev, dedup)
    @nospecialize
    slotnames = Core.svec(Symbol("#self#"), :_fn, :prev, :_dedup)
    return _make_zero_1arg_generator(world, source, slotnames, F, T, D::Bool)
end

function make_zero_no_seen_generator(world::UInt, source::Union{Method, LineNumberNode}, F, T, self, fn, prev)
    @nospecialize
    slotnames = Core.svec(Symbol("#self#"), :_fn, :prev)
    return _make_zero_1arg_generator(world, source, slotnames, F, T, false)
end

function make_zero_2arg_generator(world::UInt, source::Union{Method, LineNumberNode}, T, S, self, prev, seen)
    @nospecialize
    return _make_zero_2arg_generator(world, source, T, S, false)
end

function remake_zero_2arg_generator(world::UInt, source::Union{Method, LineNumberNode}, T, S, self, prev, seen)
    @nospecialize
    return _make_zero_2arg_generator(world, source, T, S, true)
end

# The generic 1-arg `fn(prev; deduplicate)`.
@eval function _make_zero_inplace!(fn::F, prev::T, ::Val{D})::Nothing where {F, T, D}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_inplace_generator))
end

# `_make_zero_inplace!(fn, prev, Val(false))`, which a method called with `seen === nothing`
# recurses with in place of `fn(prev)`: a value reached without an `IdSet` gets one only if
# it can contain a reference cycle, so the recursion terminates also when a caller passes
# `seen = nothing` for a cyclic value. It is a function of its own because a `Val` argument
# inside the recursion keeps Julia 1.10 from inlining it.
@eval function _make_zero_no_seen!(fn::F, prev::T)::Nothing where {F, T}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_no_seen_generator))
end

@inline function EnzymeCore.make_zero!(
        prev::T;
        deduplicate::Union{Val{true}, Val{false}} = Val(true),
    )::Nothing where {T}
    if T <: Union{Tuple, NamedTuple} && make_zero_flat_leaves(T, false) >= 0
        return make_zero_flat!(prev)
    end
    return _make_zero_inplace!(EnzymeCore.make_zero!, prev, deduplicate)
end

@inline function EnzymeCore.remake_zero!(
        prev::T;
        deduplicate::Union{Val{true}, Val{false}} = Val(true),
    )::Nothing where {T}
    if T <: Union{Tuple, NamedTuple} && make_zero_flat_leaves(T, false) >= 0
        return make_zero_flat!(prev)
    end
    return _make_zero_inplace!(EnzymeCore.remake_zero!, prev, deduplicate)
end

@eval function EnzymeCore.make_zero!(prev::T, seen::S)::Nothing where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_2arg_generator))
end

@eval function EnzymeCore.remake_zero!(prev::T, seen::S)::Nothing where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, remake_zero_2arg_generator))
end
