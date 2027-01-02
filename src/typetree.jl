# TODO:
# - type tags?
# - recursive types

import LLVM: refcheck
import GPUCompiler
LLVM.@checked struct TypeTree
    ref::API.CTypeTreeRef
end
Base.unsafe_convert(::Type{API.CTypeTreeRef}, tt::TypeTree) = tt.ref
LLVM.dispose(tt::TypeTree) = API.EnzymeFreeTypeTree(tt)

TypeTree() = TypeTree(API.EnzymeNewTypeTree())
TypeTree(CT, ctx) = TypeTree(API.EnzymeNewTypeTreeCT(CT, ctx))
function TypeTree(CT, idx, ctx)
    tt = TypeTree(CT, ctx)
    only!(tt, idx)
    return tt
end
Base.copy(tt::TypeTree) = TypeTree(API.EnzymeNewTypeTreeTR(tt))
Base.copy!(dst::TypeTree, src::TypeTree) = API.EnzymeSetTypeTree(dst, src)

function Base.string(tt::TypeTree)
    raw = API.EnzymeTypeTreeToString(tt)
    str = Base.unsafe_string(raw)
    API.EnzymeStringFree(raw)
    return str
end

# The type a name in the string of a type tree stands for (libEnzyme's `ConcreteType::str`).
function concrete_type_named(name::AbstractString)::Union{Nothing, API.CConcreteType}
    name == "Pointer" && return API.DT_Pointer
    name == "Integer" && return API.DT_Integer
    name == "Anything" && return API.DT_Anything
    name == "Float@double" && return API.DT_Double
    name == "Float@float" && return API.DT_Float
    name == "Float@half" && return API.DT_Half
    name == "Float@bf16" && return API.DT_BFloat16
    name == "Float@fp80" && return API.DT_X86_FP80
    return nothing
end

"""
    parse_typetree(str, ctx) -> Union{Nothing, TypeTree}

The type tree that `str` describes in the form `string(::TypeTree)` gives it, which is the
form of an `enzyme_type` attribute (libEnzyme's `TypeTree::str`, read back by its
`TypeTree::parse`). `nothing` when `str` names a type this function does not know, or when
the tree it builds does not print as `str`.
"""
function parse_typetree(str::AbstractString, ctx)::Union{Nothing, TypeTree}
    (startswith(str, "{") && endswith(str, "}")) || return nothing
    tt = TypeTree()
    for m in eachmatch(r"\[([-0-9, ]*)\]:([A-Za-z0-9@_]+)", str)
        ct = concrete_type_named(m.captures[2])
        indices = Int64[]
        for part in split(m.captures[1], ',')
            index = tryparse(Int64, strip(part))
            if index === nothing
                ct = nothing
                break
            end
            push!(indices, index)
        end
        if ct === nothing
            LLVM.dispose(tt)
            return nothing
        end
        API.EnzymeTypeTreeInsertEq(tt, indices, ct, ctx)
    end
    if string(tt) != str
        LLVM.dispose(tt)
        return nothing
    end
    return tt
end

# function Base.show(io::IO, ::MIME"text/plain", tt::TypeTree)
#     print(io, "TypeTree: ")
#     for data in tt.data
#         println(io)
#         print(io, "- ")
#         show(io, data)
#     end
# end

function only!(tt::TypeTree, offset::Integer)
    return API.EnzymeTypeTreeOnlyEq(tt, offset)
end

function data0!(tt::TypeTree)
    return API.EnzymeTypeTreeData0Eq(tt)
end

function canonicalize!(tt::TypeTree, size, dl)
    return API.EnzymeTypeTreeCanonicalizeInPlace(tt, size, dl)
end
function shift!(tt::TypeTree, dl, offset, maxSize, addOffset)
    return API.EnzymeTypeTreeShiftIndiciesEq(tt, dl, offset, maxSize, addOffset)
end

function merge!(dst::TypeTree, src::TypeTree; consume = true)
    API.EnzymeMergeTypeTree(dst, src)
    if consume
        LLVM.dispose(src)
    end
    return nothing
end

@inline function typetree_primitive(t)
    return nothing
end
@inline function typetree_primitive(::Type{Union{}})
    return nothing
end
@inline function typetree_primitive(::Type{T}) where {T <: Integer}
    return Base.isprimitivetype(T) ? API.DT_Integer : nothing
end
@inline function typetree_primitive(::Type{T}) where {T <: Enum}
    return Base.isprimitivetype(T) ? API.DT_Integer : nothing
end
@inline function typetree_primitive(::Type{Char})
    return API.DT_Integer
end
@inline function typetree_primitive(::Type{Float16})
    return API.DT_Half
end
@inline function typetree_primitive(::Type{Float32})
    return API.DT_Float
end
@inline function typetree_primitive(::Type{Float64})
    return API.DT_Double
end
@static if VERSION >= v"1.11-"
    @inline function typetree_primitive(::Type{Core.BFloat16})
        return API.DT_BFloat16
    end
end


@static if VERSION >= v"1.11-"
    const TypeTreePrimitives = (Char, Float16, Float32, Float64, Core.BFloat16)
else
    const TypeTreePrimitives = (Char, Float16, Float32, Float64)
end

const TypeTreeEmptyPointers = (BigFloat, Any, Symbol, Union{})

"""
    get_offsets(T)

Return the description of a value of type `T` for the type analysis of Enzyme.
The result is a collection of `(type, offset)` pairs. Each pair tells that the data at the
byte `offset` has the concrete type `type`, an `API.CConcreteType`. Examples are
`API.DT_Pointer` and `API.DT_Double`.

For a struct, the result has the pairs of each field. A field that Julia does not store
inline is a pointer.

For some types the result is one pointer at offset 0, and `get_offsets` does not look at
the fields. Examples are `String` and `DataType`. See [`is_reference_typetree`](@ref).
"""
function get_offsets(@nospecialize(T::Type))
    if Base.isprimitivetype(T)
        p = typetree_primitive(T)
        if p !== nothing
            return ((p, 0),)
        end
    end
    for sT in (DataType, AbstractString)
        if T <: sT
            return ((API.DT_Pointer, 0),)
        end
    end
    for sT in TypeTreeEmptyPointers
        if T == sT
            return ((API.DT_Pointer, 0),)
        end
    end
    @static if VERSION < v"1.11-"
        TypeTreePtrs = (Core.SimpleVector, Ptr, Core.LLVMPtr, Array)
    else
        TypeTreePtrs = (Core.SimpleVector, Ptr, Core.LLVMPtr, GenericMemory)
    end
    for sT in TypeTreePtrs
        if T <: sT
            return ((API.DT_Pointer, 0),)
        end
    end

    if Base.isabstracttype(T) || T isa UnionAll || (T isa Union && !allocatedinline(T))
        return ((API.DT_Pointer, 0),)
    end

    # Singleton floats have no runtime payload to describe.
    @assert !(T <: AbstractFloat) || Base.issingletontype(T)

    if fieldcount(T) == 0
        return ()
    end

    results = Tuple{API.CConcreteType, Int}[]
    for f in 1:fieldcount(T)
        offset = fieldoffset(T, f)
        subT = typed_fieldtype(T, f)

        if subT isa Union && allocatedinline(subT)
            # The bytes of whichever member is live, then a selector byte.
            fsize = Int(Base.DataTypeFieldDesc(T)[f].size)
            rmT = remove_nothing_from_union_type(subT)
            if !(rmT isa Union)
                for (sT, sO) in get_offsets(rmT)
                    push!(results, (sT, sO + offset))
                end
            elseif fsize > 1
                push!(results, (API.DT_Unknown, offset))
            end
            push!(results, (API.DT_Integer, offset + fsize - 1))
            continue
        end

        if !allocatedinline(subT) || subT isa UnionAll || subT isa Union || subT == Union{}
            push!(results, (API.DT_Pointer, offset))
            continue
        end

        for (sT, sO) in get_offsets(subT)
            push!(results, (sT, sO + offset))
        end
    end
    return results
end

"""
    is_reference_typetree(T)

Whether [`get_offsets`](@ref) describes a `T` as a single pointer without looking at
its fields, i.e. as a reference to the object rather than as its contents.
"""
function is_reference_typetree(@nospecialize(T::Type))
    T <: DataType && return true
    T <: AbstractString && return true
    T <: Core.SimpleVector && return true
    @static if VERSION < v"1.11-"
        T <: Array && return true
    else
        T <: GenericMemory && return true
    end
    for sT in TypeTreeEmptyPointers
        T == sT && return true
    end
    return false
end

function push_offset_md!(mds::Vector{LLVM.Metadata}, sT::API.CConcreteType, rel_off::Int)
    if sT == API.DT_Pointer
        push!(mds, LLVM.MDString("Pointer"))
    elseif sT == API.DT_Integer
        push!(mds, LLVM.MDString("Integer"))
    elseif sT == API.DT_Anything
        push!(mds, LLVM.MDString("Anything"))
    elseif sT == API.DT_Unknown
        push!(mds, LLVM.MDString("Unknown"))
    elseif sT == API.DT_Half
        push!(mds, LLVM.MDString("Float@half"))
    elseif sT == API.DT_Float
        push!(mds, LLVM.MDString("Float@float"))
    elseif sT == API.DT_BFloat16
        push!(mds, LLVM.MDString("Float@bf16"))
    elseif sT == API.DT_Double
        push!(mds, LLVM.MDString("Float@double"))
    else
        @assert false
    end
    push!(mds, LLVM.Metadata(LLVM.ConstantInt(rel_off)))
    return nothing
end

"""
    to_fullmd(world, T, offset, lim)

Construct the full type metadata of `T` for the bytes from `offset` to `lim`.

Packages can add methods to `get_offsets`. Thus `to_fullmd` calls `get_offsets` in `world`.
See [`typetree_in_world`](@ref).
"""
function to_fullmd(world::UInt, @nospecialize(T::Type), offset::Int, lim::Int)
    return fullmd_entries_to_md(fullmd_entries(world, T, offset, lim))
end

"""
    to_fullmd(world, ET, offset, lim, sz_et)

Construct the full type metadata for `lim` bytes starting at byte `offset` (`0 <= offset < sz_et`)
within a contiguous sequence of inline elements of type `ET` with byte stride `sz_et`.
"""
function to_fullmd(world::UInt, @nospecialize(ET::Type), offset::Int, lim::Int, sz_et::Int)
    return fullmd_entries_to_md(fullmd_entries(world, ET, offset, lim, sz_et))
end

const OffsetEntry = Tuple{API.CConcreteType, Int}
const OffsetCollection = Union{Tuple{}, Tuple{OffsetEntry}, Vector{OffsetEntry}}

function _get_offsets_typed(@nospecialize(T::Type))::OffsetCollection
    offs = get_offsets(T)
    if offs isa OffsetCollection
        return offs
    end
    return OffsetEntry[(sT::API.CConcreteType, Int(sO)) for (sT, sO) in offs]
end

# The offset in `offs` of the part of a type that has the byte at `offset`, or -1 if `offset` is in padding. The entries do not have
# the size of an integer. A number of another type ends after its size, and the bytes behind it can be padding.
function entry_at_offset(offs::OffsetCollection, offset::Int)::Int
    at, type = -1, API.DT_Unknown
    for (sT, sO) in offs
        at < sO <= offset && ((at, type) = (sO, sT))
    end
    size = type == API.DT_Half || type == API.DT_BFloat16 ? 2 : type == API.DT_Float ? 4 : type == API.DT_Double ? 8 : typemax(Int) - at
    return at + size > offset ? at : -1
end

# Nothing in padding has a derivative, as in an integer. LLVM also moves padding alone, and packs it into an integer or beside a
# number. `Anything` agrees with both.
function end_in_padding!(entries::Vector{OffsetEntry})::Nothing
    length(entries) == 1 && (entries[1] = (API.DT_Anything, 0))
    return nothing
end

"""
    fullmd_entries(world, T, offset, lim)
    fullmd_entries(world, ET, offset, lim, sz_et)

The `(type, offset)` entries of the corresponding [`to_fullmd`](@ref) method, with
offsets relative to `offset`.
"""
function fullmd_entries(world::UInt, @nospecialize(T::Type), offset::Int, lim::Int)
    entries = OffsetEntry[]
    offs = Core._call_in_world_total(world, _get_offsets_typed, T)::OffsetCollection

    minoff = entry_at_offset(offs, offset)
    in_padding = minoff == -1 && !isempty(offs)
    in_padding && push!(entries, (API.DT_Integer, 0))

    for (sT, sO) in offs
        if sO != minoff && (sO < offset)
            continue
        end
        if sO >= lim + offset
            continue
        end
        push!(entries, (sT, max(0, sO - offset)))
    end
    in_padding && end_in_padding!(entries)
    return entries
end

function fullmd_entries(world::UInt, @nospecialize(ET::Type), offset::Int, lim::Int, sz_et::Int)
    entries = OffsetEntry[]
    offs = Core._call_in_world_total(world, _get_offsets_typed, ET)::OffsetCollection
    isempty(offs) && return entries

    end_off = offset + lim
    nel = cld(end_off, sz_et)

    minoff = entry_at_offset(offs, offset)
    minoff == -1 && push!(entries, (API.DT_Integer, 0))

    for (sT, sO) in offs
        if sO != minoff && sO < offset
            continue
        end
        if sO >= end_off
            continue
        end
        push!(entries, (sT, max(0, sO - offset)))
    end

    for elem_idx in 1:(nel - 1)
        base_off = elem_idx * sz_et
        for (sT, sO) in offs
            pos = base_off + sO
            if pos >= end_off
                continue
            end
            push!(entries, (sT, pos - offset))
        end
    end
    minoff == -1 && end_in_padding!(entries)
    return entries
end

function fullmd_entries_to_md(entries::Vector{Tuple{API.CConcreteType, Int}})
    mds = LLVM.Metadata[]
    for (sT, off) in entries
        push_offset_md!(mds, sT, off)
    end
    return LLVM.MDNode(mds)
end

function to_md(tt::TypeTree, ctx)
    return LLVM.Metadata(
        LLVM.MetadataAsValue(
            ccall(
                (:EnzymeTypeTreeToMD, API.libEnzyme),
                LLVM.API.LLVMValueRef,
                (API.CTypeTreeRef, LLVM.API.LLVMContextRef),
                tt,
                ctx,
            ),
        ),
    )
end

const TypeTreeTable = IdDict{Any, Union{Nothing, TypeTree}}

function typetree_table(enzyme_ctx::EnzymeContext, ctx::LLVM.Context, dl::String)::TypeTreeTable
    ref = convert(Ptr{Cvoid}, ctx.ref)
    seen = enzyme_ctx.typetree_seen
    if seen isa TypeTreeTable && enzyme_ctx.typetree_ctx === ref && enzyme_ctx.typetree_dl == dl
        return seen
    end
    tbl = TypeTreeTable()
    enzyme_ctx.typetree_seen = tbl
    enzyme_ctx.typetree_ctx = ref
    enzyme_ctx.typetree_dl = dl
    return tbl
end

"""
    function typetree(T, ctx, dl, seen=TypeTreeTable())

Construct a Enzyme typetree from a Julia type.

!!! warning
    When using a memoized lookup by providing `seen` across multiple calls to typtree
    the user must call `copy` on the returned value before mutating it.
"""
function typetree(@nospecialize(T::Type), ctx, dl, seen = TypeTreeTable())
    if haskey(seen, T)
        tree = seen[T]
        if tree === nothing
            return TypeTree() # stop recursion, but don't cache
        end
    else
        seen[T] = nothing # place recursion marker
        tree = typetree_inner(T, ctx, dl, seen)
        seen[T] = tree
    end
    return tree::TypeTree
end

"""
    typetree_in_world(world, T, ctx, dl, seen=TypeTreeTable())

Call [`typetree`](@ref) in `world`, usually the world of the compilation.

Packages can add methods to `typetree_inner` (for example, in a package extension). The
compiler runs in a generator, in the world in which Enzyme defined the generated function.
That world is older than the world of these methods. Thus plain dispatch does not find them.

In a generator, `Base.invoke_in_world` does not change the world. Thus use
`Core._call_in_world_total`, which changes the world also in a generator. The recursive
calls to `typetree` in `typetree_inner` then also dispatch in `world`.
"""
function typetree_in_world(world::UInt, @nospecialize(T::Type), ctx, dl, seen::TypeTreeTable = TypeTreeTable())
    return Core._call_in_world_total(world, typetree, T, ctx, dl, seen)::TypeTree
end

for sT in TypeTreePrimitives
    @eval function typetree_inner(::Type{$sT}, ctx, dl, seen::TypeTreeTable)
        return TypeTree($(typetree_primitive(sT)), -1, ctx)
    end
end

function typetree_inner(@nospecialize(_::Type{<:DataType}), ctx, dl, seen::TypeTreeTable)
    return TypeTree()
end
function typetree_inner(@nospecialize(_::Type{<:AbstractString}), ctx, dl, seen::TypeTreeTable)
    return TypeTree()
end
for sT in TypeTreeEmptyPointers
    @eval function typetree_inner(::Type{$sT}, ctx, dl, seen::TypeTreeTable)
        return TypeTree()
    end
end


function typetree_inner(::Type{Core.SimpleVector}, ctx, dl, seen::TypeTreeTable)
    tt = TypeTree()
    for i in 0:(sizeof(Csize_t) - 1)
        merge!(tt, TypeTree(API.DT_Integer, i, ctx))
    end
    return tt
end

# The structs of CHOLMOD are mutable types, but a `Ptr` to one never points to an array of references.
@static if Base.USE_GPL_LIBS
    is_cholmod_struct(@nospecialize(T))::Bool = T === SparseArrays.LibSuiteSparse.cholmod_dense_struct ||
        T === SparseArrays.LibSuiteSparse.cholmod_sparse_struct || T === SparseArrays.LibSuiteSparse.cholmod_factor_struct
else
    is_cholmod_struct(@nospecialize(T))::Bool = false
end

# Whether a `Ptr{T}` can point to two kinds of memory: to the fields of a `T`, which is how `unsafe_load` reads it,
# or, as `pointer(v)` for a `v::Vector{T}`, to references. Before Julia 1.11, no `Ptr` gives the fields of an `Array`.
function is_ambiguous_pointee(@nospecialize(T))::Bool
    VERSION < v"1.11-" && T <: Array && return false
    return Base.isconcretetype(T) && !allocatedinline(T) && !is_cholmod_struct(T)
end

# The memory that holds the elements of an array with the element type `T`. If they are not stored inline, it
# holds references to them.
function element_storage_typetree(@nospecialize(T), ctx, dl, seen::TypeTreeTable)
    tt = copy(typetree(T == UInt8 ? Nothing : T, ctx, dl, seen))
    # Before Julia 1.11, `Array{Float64}` and a union of arrays are described by the array header too.
    described = Base.isconcretetype(T) || (VERSION < v"1.11-" && T <: Array && T != Union{})
    if !allocatedinline(T) && described && !is_cholmod_struct(T)
        merge!(tt, TypeTree(API.DT_Pointer, ctx))
        only!(tt, -1)
    end
    merge!(tt, TypeTree(API.DT_Pointer, ctx))
    only!(tt, -1)
    return tt
end

function typetree_inner(
        @nospecialize(PT::Type{<:Union{Ptr, Core.LLVMPtr}}),
        ctx,
        dl,
        seen::TypeTreeTable,
    )
    uPT = Base.unwrap_unionall(PT)
    uPT isa DataType || return TypeTree()
    T = (uPT.parameters::Core.SimpleVector)[1]
    Base.has_free_typevars(T) && return TypeTree()
    is_ambiguous_pointee(T) || return element_storage_typetree(T, ctx, dl, seen)
    # The loads and copies through the pointer tell which memory it is.
    tt = TypeTree(API.DT_Pointer, ctx)
    only!(tt, -1)
    return tt
end

@static if VERSION < v"1.11-"
    function typetree_inner(@nospecialize(AT::Type{<:Array}), ctx, dl, seen::TypeTreeTable)
        uAT = Base.unwrap_unionall(AT)
        # VecOrMat{T} has no single dimension, but every arm has the same
        # array header and element layout. Check that the first arm's
        # element type describes the whole union before using its layout.
        while uAT isa Union
            uAT = Base.unwrap_unionall(uAT.a)
        end
        uAT isa DataType || return TypeTree()
        T = (uAT.parameters::Core.SimpleVector)[1]
        Base.has_free_typevars(T) && return TypeTree()
        AT <: Array{T} || return TypeTree()
        offset = 0

        tt = element_storage_typetree(T, ctx, dl, seen)
        if !allocatedinline(T) && T !== Union{}
            st0 = TypeTree(API.DT_Pointer, -1, ctx)
            only!(st0, -1)
            merge!(tt, st0)
        end
        shift!(tt, dl, 0, sizeof(Int), offset)

        offset += sizeof(Ptr{Cvoid})

        sizeofstruct = offset + 2 + 2 + 4 + 2 * sizeof(Csize_t)
        if true # STORE_ARRAY_LEN
            sizeofstruct += sizeof(Csize_t)
        end

        for i in offset:(sizeofstruct - 1)
            merge!(tt, TypeTree(API.DT_Integer, i, ctx))
        end
        return tt
    end
else
    function typetree_inner(
            @nospecialize(MT::Type{<:GenericMemory}),
            ctx,
            dl,
            seen::TypeTreeTable,
        )
        uMT = Base.unwrap_unionall(MT)
        uMT isa DataType || return TypeTree()
        params = uMT.parameters::Core.SimpleVector
        params[1] isa TypeVar && return TypeTree()
        T = params[2]
        Base.has_free_typevars(T) && return TypeTree()
        tt = element_storage_typetree(T, ctx, dl, seen)

        if !allocatedinline(T) && T !== Union{}
            st0 = TypeTree(API.DT_Pointer, -1, ctx)
            only!(st0, -1)
            merge!(tt, st0)
        end

        shift!(tt, dl, 0, sizeof(Int), sizeof(Csize_t))
        for i in 0:(sizeof(Csize_t) - 1)
            merge!(tt, TypeTree(API.DT_Integer, i, ctx))
        end

        return tt
    end

    function typetree_inner(
            @nospecialize(AT::Type{<:GenericMemoryRef}),
            ctx,
            dl,
            seen::TypeTreeTable,
        )
        (AT isa DataType && Base.isconcretetype(AT)) || return TypeTree()
        tt = copy(typetree(typed_fieldtype(AT, 1), ctx, dl, seen))
        shift!(tt, dl, 0, sizeof(Int), 0)

        for f in 2:fieldcount(AT)
            offset = fieldoffset(AT, f)
            subT = typed_fieldtype(AT, f)

            subtree = copy(typetree(subT, ctx, dl, seen))

            # Allocated inline so adjust first path
            if allocatedinline(subT)
                shift!(subtree, dl, 0, Core.sizeof(subT), offset)
            else
                Enzyme.merge!(subtree, TypeTree(API.DT_Pointer, ctx))
                only!(subtree, offset)
            end

            Enzyme.merge!(tt, subtree)
        end
        canonicalize!(tt, Core.sizeof(AT), dl)

        return tt
    end

    # Julia allocates a `Memory` of a small constant length as one object: its header (the
    # length and the data pointer), then its elements, from the header's size rounded up to
    # 16 bytes (`emit_const_len_memorynew` in Julia's cgutils.cpp). The type tree of a
    # `GenericMemory` describes only the header, since the elements of a `Memory` of any
    # other length lie elsewhere.
    const INLINE_MEMORY_DATA_OFFSET = cld(2 * sizeof(Int), 16) * 16

    """
        inline_memory_elements!(tt, world, MT, nbytes, ctx, dl, seen)

    Add to `tt`, the type tree of what an allocation of the `GenericMemory` type `MT` holds,
    the elements that an allocation of `nbytes` bytes holds inline after the header. The
    types of the elements otherwise come only from the data pointer the header stores,
    which the optimizer can remove once the allocation is on the stack: every read then
    takes the elements' address directly, and the `memset` that zeroes them is untyped.
    """
    function inline_memory_elements!(tt::TypeTree, world::UInt, @nospecialize(MT::Type), nbytes::Integer, ctx, dl, seen::TypeTreeTable)
        (MT isa DataType && MT <: GenericMemory) || return tt
        kind, T, addrspace = MT.parameters
        (kind === :not_atomic && addrspace === Core.CPU) || return tt
        (T isa Type && allocatedinline(T) && !Base.isbitsunion(T)) || return tt
        elsize = Base.elsize(MT)::Int
        (elsize > 0 && nbytes > INLINE_MEMORY_DATA_OFFSET) || return tt
        elt = typetree_in_world(world, T, ctx, dl, seen)
        for i in 0:(div(nbytes - INLINE_MEMORY_DATA_OFFSET, elsize) - 1)
            sub = copy(elt)
            shift!(sub, dl, 0, Core.sizeof(T), INLINE_MEMORY_DATA_OFFSET + i * elsize)
            merge!(tt, sub)
        end
        return tt
    end
end

import Base: ismutabletype

function typetree_inner(@nospecialize(T::Type), ctx, dl, seen::TypeTreeTable)
    if T isa UnionAll || T isa Union || T == Union{} || Base.isabstracttype(T)
        return TypeTree()
    end

    if Base.isprimitivetype(T) && (T <: Integer || T <: Enum)
        return TypeTree(API.DT_Integer, -1, ctx)
    end

    if T === Tuple
        return TypeTree()
    end

    if is_concrete_tuple(T) && any(T2 isa Core.TypeofVararg for T2 in (T.parameters::Core.SimpleVector))
        return TypeTree()
    end

    if T <: AbstractFloat && !Base.issingletontype(T)
        throw(AssertionError(lazy"Unknown floating point type $T"))
    end

    try
        fieldcount(T)
    catch
        @safe_warn "Type does not have a definite number of fields" T
        return TypeTree()
    end

    if fieldcount(T) == 0
        if T <: Function
            return TypeTree()
        end
        if isa(T, DataType) && !ismutabletype(T) # singleton
            return TypeTree()
        end
        if T <: Module
            return TypeTree()
        end
    end

    if !Base.isconcretetype(T)
        return TypeTree(API.DT_Pointer, -1, ctx)
    end

    tt = TypeTree()

    desc = Base.DataTypeFieldDesc(T)

    for f in 1:fieldcount(T)
        offset = Int(fieldoffset(T, f))
        subT = typed_fieldtype(T, f)

        endbytes = offset + Int(desc[f].size)
        nextbytes = if f == fieldcount(T)
            Int(Core.sizeof(T))
        else
            Int(fieldoffset(T, f + 1))
        end

        # Fill in padding gaps with Anything, unless subT was a primitive integer or Enum
        padding_T =
            (Base.isprimitivetype(subT) && (subT <: Integer || subT <: Enum)) ? API.DT_Integer :
            API.DT_Anything
        for i in endbytes:(nextbytes - 1)
            merge!(tt, TypeTree(padding_T, i, ctx))
        end

        if !desc[f].isptr && subT isa Union
            rmT = remove_nothing_from_union_type(subT)
            if !(rmT isa Union)
                subtree = copy(typetree(rmT, ctx, dl, seen))
                shift!(subtree, dl, 0, Core.sizeof(rmT), offset)
                merge!(tt, subtree)
            end
            subtree = copy(typetree(UInt8, ctx, dl, seen))
            shift!(subtree, dl, 0, 1, offset + desc[f].size - 1)
            merge!(tt, subtree)
            continue
        end

        if subT isa UnionAll || subT isa Union || subT == Union{}
            if desc[f].isptr
                subtree = TypeTree(API.DT_Pointer, offset, ctx)
                merge!(tt, subtree)
            end
            # FIXME: Handle union
            continue
        end

        subtree = copy(typetree(subT, ctx, dl, seen))

        # Allocated inline so adjust first path
        if !desc[f].isptr
            shift!(subtree, dl, 0, Core.sizeof(subT), offset)
        else
            merge!(subtree, TypeTree(API.DT_Pointer, ctx))
            only!(subtree, offset)
        end

        merge!(tt, subtree)
    end

    canonicalize!(tt, Core.sizeof(T), dl)
    return tt
end

struct FnTypeInfo
    rTT::TypeTree
    argTTs::Vector{TypeTree}
    known_values::Vector{API.IntList}
end
Base.cconvert(::Type{API.CFnTypeInfo}, fnti::FnTypeInfo) = fnti
function Base.unsafe_convert(::Type{API.CFnTypeInfo}, fnti::FnTypeInfo)
    args_kv = Base.unsafe_convert(
        Ptr{API.IntList},
        Base.cconvert(Ptr{API.IntList}, fnti.known_values),
    )
    rTT = Base.unsafe_convert(API.CTypeTreeRef, Base.cconvert(API.CTypeTreeRef, fnti.rTT))

    tts = API.CTypeTreeRef[]
    for tt in fnti.argTTs
        raw_tt = Base.unsafe_convert(API.CTypeTreeRef, Base.cconvert(API.CTypeTreeRef, tt))
        push!(tts, raw_tt)
    end
    argTTs = Base.unsafe_convert(
        Ptr{API.CTypeTreeRef},
        Base.cconvert(Ptr{API.CTypeTreeRef}, tts),
    )
    return API.CFnTypeInfo(argTTs, rTT, args_kv)
end
