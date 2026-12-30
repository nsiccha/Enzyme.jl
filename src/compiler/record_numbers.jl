# The numbers in the elements of a vector whose elements also hold references, such as `struct P; w::Float64; v::Vector{Float64}; end`.
# They are read and written in memory: an element can be unassigned, and a store of a whole element would write its references, too.

# The places of the floating-point numbers in a value of type `T`, as offsets in bytes, each with the type of the number.
# As `inline_floats`, this does not dispatch.
number_places(T::DataType) = number_places!(Tuple{Int, DataType}[], T, 0)
function number_places!(places::Vector{Tuple{Int, DataType}}, T::DataType, start::Int)
    fields = Base.datatype_fieldtypes(T)
    for i in 1:length(fields)
        F, offset = Interpreter.type_at(fields, i), start + Int(fieldoffset(T, i))
        if F isa DataType && F <: Base.IEEEFloat
            push!(places, (offset, F))
        elseif F isa DataType && Base.allocatedinline(F)
            number_places!(places, F, offset)
        end
    end
    return places
end

@generated clear_numbers_at!(p::Ptr{Cvoid}, ::Type{T}) where {T} =
    Expr(:block, Expr(:meta, :inline), (:(unsafe_store!(Ptr{$F}(p + $o), $(zero(F)))) for (o, F) in number_places(T))..., nothing)
@generated copy_numbers_at!(p::Ptr{Cvoid}, q::Ptr{Cvoid}, ::Type{T}) where {T} =
    Expr(:block, Expr(:meta, :inline), (:(unsafe_store!(Ptr{$F}(p + $o), unsafe_load(Ptr{$F}(q + $o)))) for (o, F) in number_places(T))..., nothing)
@generated add_numbers_at!(p::Ptr{Cvoid}, q::Ptr{Cvoid}, ::Type{T}) where {T} =
    Expr(:block, Expr(:meta, :inline), (:(unsafe_store!(Ptr{$F}(p + $o), unsafe_load(Ptr{$F}(p + $o)) + unsafe_load(Ptr{$F}(q + $o)))) for (o, F) in number_places(T))..., nothing)
@generated zero_numbers_at(p::Ptr{Cvoid}, ::Type{T}) where {T} =
    Expr(:block, Expr(:meta, :inline), Expr(:call, :&, true, (:(iszero(unsafe_load(Ptr{$F}(p + $o)))) for (o, F) in number_places(T))...))

@static if VERSION >= v"1.11-"
    @inline record_pointer(mem::Memory, i::Int) = Ptr{Cvoid}(mem.ptr) + (i - 1) * Base.elsize(mem)

    function clear_numbers!(mem::Memory{T}, start::Int, count::Int) where {T}
        GC.@preserve mem for k in 0:(count - 1)
            clear_numbers_at!(record_pointer(mem, start + k), T)
        end
        return nothing
    end
    # Copies the numbers of `count` elements. The two ranges can overlap.
    function move_numbers!(to::Memory{T}, dst::Int, from::Memory{T}, src::Int, count::Int) where {T}
        to === from && dst == src && return nothing
        GC.@preserve to from for j in 0:(count - 1)
            k = dst < src ? j : count - 1 - j
            copy_numbers_at!(record_pointer(to, dst + k), record_pointer(from, src + k), T)
        end
        return nothing
    end
    # Adds the numbers of `count` elements to those at their old places, and leaves zeros. The two ranges can overlap.
    function return_numbers!(to::Memory{T}, dst::Int, from::Memory{T}, src::Int, count::Int) where {T}
        to === from && dst == src && return nothing
        GC.@preserve to from for j in 0:(count - 1)
            k = dst < src ? j : count - 1 - j
            add_numbers_at!(record_pointer(to, dst + k), record_pointer(from, src + k), T)
            clear_numbers_at!(record_pointer(from, src + k), T)
        end
        return nothing
    end
    function numbers_are_zero(v::Vector{T}) where {T}
        mem, start, zeros = v.ref.mem, Base.memoryrefoffset(v.ref), true
        GC.@preserve mem for k in 0:(length(v) - 1)
            zeros &= zero_numbers_at(record_pointer(mem, start + k), T)
        end
        return zeros
    end
    @inline function is_zero_seed(v::Vector{T}, i::Int) where {T}
        isbitstype(T) && return v[i] === workspace_zero(T)
        mem = v.ref.mem
        return GC.@preserve mem zero_numbers_at(record_pointer(mem, Base.memoryrefoffset(v.ref) + i - 1), T)
    end
    @inline function put_seed!(v::Vector{T}, saved::Vector{T}, i::Int) where {T}
        if isbitstype(T)
            v[i] = saved[i]
        else
            move_numbers!(v.ref.mem, Base.memoryrefoffset(v.ref) + i - 1, saved.ref.mem, Base.memoryrefoffset(saved.ref) + i - 1, 1)
        end
        return nothing
    end
else
    @inline is_zero_seed(v::Vector{T}, i::Int) where {T} = v[i] === workspace_zero(T)
    @inline put_seed!(v::Vector{T}, saved::Vector{T}, i::Int) where {T} = (v[i] = saved[i]; nothing)
end
