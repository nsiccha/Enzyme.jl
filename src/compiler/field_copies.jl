# Enzyme gives all bytes of a copy of a run-time size one type, that of the first byte. In Reverse
# mode the `x` of a `struct S; n::Int; x::Float64; end` then counts as an integer and loses its
# derivative, and that of a `struct S; w::Float32; x::Float64; end` is added as two `Float32`s.
# Julia copies the elements of an array with such a call. Copy each field with its own type
# instead if the elements hold data of several types.

# Data of one type in an element: `count` values one after another from `offset` on.
struct DataRun
    offset::Int
    type::DataType
    count::Int
end

function add_data_runs!(runs::Vector{DataRun}, @nospecialize(T), offset::Int)
    if isprimitivetype(T)
        if !isempty(runs)
            run = runs[end]
            if run.type === T && run.offset + run.count * sizeof(T) == offset
                runs[end] = DataRun(run.offset, T, run.count + 1)
                return runs
            end
        end
        return push!(runs, DataRun(offset, T, 1))
    end
    for i in 1:fieldcount(T)
        add_data_runs!(runs, fieldtype(T, i), offset + Int(fieldoffset(T, i)))
    end
    return runs
end

"""
    holds_mixed_numbers(T)::Bool

Whether a `T` is plain data that holds a floating-point number and data of another type as well.
"""
function holds_mixed_numbers(@nospecialize(T))::Bool
    isbitstype(T) && !isprimitivetype(T) || return false
    runs = add_data_runs!(DataRun[], T, 0)
    float = mixed = false
    for run in runs
        float |= run.type <: AbstractFloat
        mixed |= run.type !== runs[1].type
    end
    return float && mixed
end

# Whether a `T` that `holds_mixed_numbers` holds a raw pointer too.
function holds_raw_pointer(@nospecialize(T))::Bool
    for run in add_data_runs!(DataRun[], T, 0)
        run.type <: Ptr && return true
    end
    return false
end

# The statements that copy the data of one element, in the order of `memmove`: up from the first byte, or down from the last.
function field_copy_statements(runs::Vector{DataRun}, up::Bool)
    statements = Expr(:block)
    for run in (up ? runs : reverse(runs))
        F, size = run.type, sizeof(run.type)
        if run.count > 4
            last = run.count - 1
            push!(
                statements.args, quote
                    k = 0
                    while k < $(run.count)
                        at = $(run.offset) + $size * $(up ? :k : :($last - k))
                        unsafe_store!(Ptr{$F}(to + at), unsafe_load(Ptr{$F}(from + at)))
                        k += 1
                    end
                end
            )
            continue
        end
        for k in (up ? (0:(run.count - 1)) : ((run.count - 1):-1:0))
            at = run.offset + size * k
            push!(statements.args, :(unsafe_store!(Ptr{$F}(to + $at), unsafe_load(Ptr{$F}(from + $at)))))
        end
    end
    return statements
end

@generated function copy_fields!(dest::Ptr{T}, src::Ptr{T}, n::Int) where {T}
    runs = add_data_runs!(DataRun[], T, 0)
    size = Base.aligned_sizeof(T)
    return quote
        i = 0
        if dest <= src || dest >= src + n * $size
            while i < n
                from, to = src + i * $size, dest + i * $size
                $(field_copy_statements(runs, true))
                i += 1
            end
        else
            while i < n
                from, to = src + (n - 1 - i) * $size, dest + (n - 1 - i) * $size
                $(field_copy_statements(runs, false))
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
end

function field_copy_rewrite(interp::EnzymeInterpreter, argtypes, sv::AbsIntState)
    length(argtypes) in (4, 6) || return nothing
    dest = widenconst(argtypes[2])
    dest isa DataType && isconcretetype(dest) && dest <: CopiedStorage || return nothing
    holds_mixed_numbers(eltype(dest)) || return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    Base.isdispatchtuple(sig) || return nothing
    return checked_method_rewrite(interp, unsafe_copyto!, sig, sv, (ELEMENT_COPY_METHODS, element_copy(dest)))
end
