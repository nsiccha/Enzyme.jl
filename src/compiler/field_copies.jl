# Enzyme gives all bytes of a copy of a run-time size one type, that of the first byte. In Reverse
# mode the `x` of a `struct S; n::Int; x::Float64; end` then counts as an integer and loses its
# derivative, and that of a `struct S; w::Float32; x::Float64; end` is added as two `Float32`s.
# In Forward mode, a copy from constant memory leaves the values of the constants in the shadow of
# the `x`, as it would have to for a pointer.
# Julia copies the elements of an array with such a call. Copy each field with its own type
# instead if the elements hold data of several types.

# The types of the plain data in a `T`, each once. What a reference in the `T` points to does not count.
function data_types!(types::Vector{DataType}, @nospecialize(T))
    if isprimitivetype(T)
        T in types || push!(types, T)
        return types
    end
    if T isa Union
        data_types!(types, T.a)
        return data_types!(types, T.b)
    end
    Base.allocatedinline(T) || return types
    for i in 1:fieldcount(T)
        i > 1 && fieldtype(T, i) === fieldtype(T, i - 1) && continue
        data_types!(types, fieldtype(T, i))
    end
    return types
end

"""
    holds_mixed_numbers(T)::Bool

Whether a `T` is plain data that holds a floating-point number and data of another type as well.
Enzyme cannot copy a field of an odd size, such as 24 bits, on its own. A `T` with such a field only counts if the copy of
the whole element would be wrong: if a number does not come first, or if there are numbers of several types.
"""
function holds_mixed_numbers(@nospecialize(T))::Bool
    isbitstype(T) && !isprimitivetype(T) || return false
    types = data_types!(DataType[], T)
    length(types) > 1 || return false
    numbers, odd = 0, false
    for F in types
        numbers += F <: AbstractFloat
        odd |= !ispow2(sizeof(F))
    end
    odd && numbers == 1 && types[1] <: AbstractFloat && return false
    return numbers > 0
end

# Whether a `T` holds a raw pointer beside its references, if it has any.
function holds_raw_pointer(@nospecialize(T))::Bool
    for F in data_types!(DataType[], T)
        F <: Ptr && return true
    end
    return false
end

# Statements that copy a `T` at the byte offset `at`, in the order of `memmove`: up from the first byte, or down from the last.
function field_copy_statements(@nospecialize(T), @nospecialize(at), up::Bool)::Expr
    isprimitivetype(T) && return :(unsafe_store!(Ptr{$T}(to + $at), unsafe_load(Ptr{$T}(from + $at))))
    n = fieldcount(T)
    if n > 1 && fieldtype(T, 1) === fieldtype(T, n)
        repeats = true
        for i in 2:(n - 1)
            repeats &= fieldtype(T, i) === fieldtype(T, 1)
        end
        repeats && return repeated_copy_statements(fieldtype(T, 1), n, Int(fieldoffset(T, 2)), at, up)
    end
    statements = Expr(:block)
    for i in (up ? (1:n) : (n:-1:1))
        push!(statements.args, field_copy_statements(fieldtype(T, i), :($at + $(Int(fieldoffset(T, i)))), up))
    end
    return statements
end

# The same for `count` values of the type `F`, each `stride` bytes after the one before.
function repeated_copy_statements(@nospecialize(F), count::Int, stride::Int, @nospecialize(at), up::Bool)::Expr
    if count <= 4
        statements = Expr(:block)
        for k in (up ? (0:(count - 1)) : ((count - 1):-1:0))
            push!(statements.args, field_copy_statements(F, :($at + $(stride * k)), up))
        end
        return statements
    end
    k = gensym(:k)
    place = up ? :($at + $stride * $k) : :($at + $stride * ($(count - 1) - $k))
    return quote
        $k = 0
        while $k < $count
            $(field_copy_statements(F, place, up))
            $k += 1
        end
    end
end

@generated function copy_fields!(dest::Ptr{T}, src::Ptr{T}, n::Int) where {T}
    size = Base.aligned_sizeof(T)
    return quote
        # Julia 1.10 passes a `Ptr` as an integer. Enzyme has to see which arrays the loop reads and fills.
        $(VERSION < v"1.11-" ? Expr(:meta, :inline) : nothing)
        i = 0
        if dest <= src || dest >= src + n * $size
            while i < n
                from, to = src + i * $size, dest + i * $size
                $(field_copy_statements(T, 0, true))
                i += 1
            end
        else
            while i < n
                from, to = src + (n - 1 - i) * $size, dest + (n - 1 - i) * $size
                $(field_copy_statements(T, 0, false))
                i += 1
            end
        end
        return nothing
    end
end

@inline function copy_mixed_elements!(dest::Ptr{T}, src::Ptr{T}, n) where {T}
    copy_fields!(dest, src, Int(n))
    return dest
end

@static if VERSION >= v"1.11-"
    @inline function copy_mixed_elements!(dest::MemoryRef{T}, src::MemoryRef{T}, n) where {T}
        GC.@preserve dest src copy_fields!(Ptr{T}(pointer(dest)), Ptr{T}(pointer(src)), Int(n))
        return dest
    end

    # For a raw pointer in constant memory, a loop that stores it in other memory would need runtime
    # activity. The copy of Julia's runtime has a rule, which copies the pointers of the shadow.
    @inline function copy_with_runtime!(dest::MemoryRef{T}, src::MemoryRef{T}, n) where {T}
        ccall(
            :jl_genericmemory_copyto, Cvoid, (Any, Ptr{Cvoid}, Any, Ptr{Cvoid}, Int),
            getfield(dest, :mem), getfield(dest, :ptr_or_offset), getfield(src, :mem), getfield(src, :ptr_or_offset), Int(n)
        )
        return dest
    end
    element_copy(@nospecialize(S)) = S <: MemoryRef && holds_raw_pointer(eltype(S)) ? copy_with_runtime! : copy_mixed_elements!

    const CopiedStorage = Union{Ptr, MemoryRef}
    const ELEMENT_COPY_METHODS = (
        which(unsafe_copyto!, (Ptr{Int}, Ptr{Int}, Int)), which(unsafe_copyto!, (MemoryRef{Int}, MemoryRef{Int}, Int)),
    )
else
    @inline function copy_mixed_elements!(dest::Array{T}, doffs, src::Array{T}, soffs, n) where {T}
        GC.@preserve dest src copy_fields!(pointer(dest, doffs), pointer(src, soffs), Int(n))
        return dest
    end

    element_copy(@nospecialize(S)) = copy_mixed_elements!

    const CopiedStorage = Union{Ptr, Array}
    const ELEMENT_COPY_METHODS = (
        which(unsafe_copyto!, (Ptr{Int}, Ptr{Int}, Int)), which(unsafe_copyto!, (Vector{Int}, Int, Vector{Int}, Int, Int)),
    )

    # The rule for Julia's own copy of an array has to know the type of the elements from the LLVM code.
    function copy_array_fields(x::Array{T}) where {T}
        y = similar(x)
        GC.@preserve x y copy_fields!(pointer(y), pointer(x), length(x))
        return y
    end
    const ARRAY_COPY_METHOD = which(copy, (Vector{Int},))

    function array_copy_rewrite(interp::EnzymeInterpreter, argtypes, sv::AbsIntState)
        length(argtypes) == 2 || return nothing
        A = widenconst(argtypes[2])
        A isa DataType && isconcretetype(A) && A <: Array || return nothing
        # A constant array with raw pointers would need runtime activity here.
        holds_mixed_numbers(eltype(A)) && !holds_raw_pointer(eltype(A)) || return nothing
        return checked_method_rewrite(interp, copy, Tuple{typeof(copy), A}, sv, (ARRAY_COPY_METHOD, copy_array_fields))
    end
end

function field_copy_rewrite(interp::EnzymeInterpreter, argtypes, sv::AbsIntState)
    length(argtypes) in (4, 6) || return nothing
    dest = widenconst(argtypes[2])
    dest isa DataType && isconcretetype(dest) && dest <: CopiedStorage || return nothing
    holds_mixed_numbers(eltype(dest)) || return nothing
    # From constant memory, a loop that stores raw pointers would need runtime activity in Forward too,
    # and the runtime's copy takes the numbers beside them for derivatives. A copy of a constant count is right as it is.
    interp.reverse_rules || !holds_raw_pointer(eltype(dest)) || return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    Base.isdispatchtuple(sig) || return nothing
    return checked_method_rewrite(interp, unsafe_copyto!, sig, sv, (ELEMENT_COPY_METHODS, element_copy(dest)))
end
