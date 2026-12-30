using Enzyme, Test

# An array in a library such as CUDA is an object that also says which queue used its data last. A function that
# only reads the array still changes that. Julia copies a field of two words or more, such as a handle of a C library
# with a number, as a block of memory. Enzyme took each such block for differentiated values, and refused a `Const`
# array with "Constant data is used as temporary storage for differentiated values".

const PlainCopyError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct PlainContextData end
# These hold no derivative.
struct PlainHandle
    at::Ptr{PlainContextData}
    id::UInt64
end
struct PlainIntegers
    a::Int
    b::UInt64
end
primitive type PlainFlags 32 end  # such as an enum of a C library
struct PlainNested
    name::Symbol
    handle::PlainHandle
    flags::PlainFlags
    sizes::NTuple{3, Int}
end
plain_nested(name, id) = PlainNested(
    name, PlainHandle(Ptr{PlainContextData}(8 * id), id), reinterpret(PlainFlags, UInt32(id)), (id, 2id, 3id),
)
# These may, or may lead to one: a C function gets data of any type as a `Ptr{Cvoid}`, and the pointers of a GPU package
# are primitive types.
struct PlainAddress
    at::Ptr{Cvoid}
    id::UInt64
end
struct PlainByteAddress
    id::UInt64
    at::Ptr{UInt8}
end
primitive type PlainDevicePointer{T} 64 end
struct PlainDeviceMemory
    at::PlainDevicePointer{Cvoid}
    id::UInt64
end
struct PlainNumbers
    a::Float64
    b::Float64
end
struct PlainMixed
    id::Int
    b::Float64
end
struct PlainRawNumbers
    at::Ptr{Float64}
    id::UInt64
end

mutable struct PlainHolder{T}
    now::T
end
mutable struct PlainOwner{T}
    now::T
    before::T
    uses::Int
    seconds::Float64
end
mutable struct PlainArray{T}
    data::Vector{Float64}
    owner::PlainOwner{T}
end

plain_holder(::Type{T}) where {T} = task_local_storage(:enzyme_plain_copies)::PlainHolder{T}

# Say who uses the array now.
@noinline function plain_own!(out, array::PlainArray{T}, owner::PlainOwner{T}) where {T}
    holder = plain_holder(T)
    array.owner.uses > 100 && (owner.before = array.owner.now)
    owner.before = owner.now
    owner.now = holder.now
    owner.uses += 1
    out[1] += array.data[1]
    return nothing
end
function plain_used(array, x)
    y = copy(x)
    plain_own!(y, array, array.owner)
    plain_own!(y, array, array.owner)
    return y[1] * y[2]
end

function plain_gradient(first::T, second::T) where {T}
    array = PlainArray([3.0], PlainOwner(first, first, 0, 0.0))
    x = [2.0, 5.0]
    dx = zero(x)
    task_local_storage(:enzyme_plain_copies, PlainHolder(second)) do
        autodiff(Reverse, plain_used, Active, Const(array), Duplicated(x, dx))
    end
    return dx, array
end

@testset "copies of handles and integers into a constant object" begin
    context = Ptr{PlainContextData}
    for (first, second) in (
            (PlainHandle(context(0), 0), PlainHandle(context(16), 7)),
            (PlainIntegers(0, 0), PlainIntegers(1, 7)),
            ((0, 0, 0), (1, 2, 3)),
            (plain_nested(:a, 0), plain_nested(:b, 7)),
        )
        @testset "$(typeof(first))" begin
            dx, array = plain_gradient(first, second)
            @test dx == [5.0, 8.0]
            @test array.owner.now === second
            @test array.owner.before === second
            @test array.owner.uses == 2
            @test array.data == [3.0]
        end
    end
end

# These types could carry differentiated data, but the values here are independent of `x`.
# If Enzyme accepts the copy, the two calls add 6 to x[1] and the gradient must be the same as above.
@testset "copies of values independent of the input" begin
    device(address) = PlainDeviceMemory(reinterpret(PlainDevicePointer{Cvoid}, UInt64(address)), address)
    for (a, b) in (
            (PlainNumbers(0, 0), PlainNumbers(1, 7)),
            (PlainMixed(0, 0), PlainMixed(1, 7)),
            (PlainRawNumbers(C_NULL, 0), PlainRawNumbers(Ptr{Float64}(16), 7)),
            (device(0), device(16)),
        )
        @testset "$(typeof(a))" begin
            result = try
                first(plain_gradient(a, b))
            catch err
                err isa PlainCopyError || rethrow()
                err
            end
            @test result isa PlainCopyError || result == [5.0, 8.0]
        end
    end
end

# Here the stored data depends on `x` and is read back. Without the error its derivative would be lost.
struct PlainReference
    data::Vector{Float64}
    id::UInt64
end
plain_made(::Type{PlainNumbers}, x) = PlainNumbers(x[1], x[2])
plain_made(::Type{PlainMixed}, x) = PlainMixed(1, x[1])
plain_made(::Type{PlainReference}, x) = PlainReference(x, 1)
plain_made(::Type{PlainAddress}, x) = PlainAddress(Ptr{Cvoid}(pointer(x)), 1)
plain_made(::Type{PlainByteAddress}, x) = PlainByteAddress(1, Ptr{UInt8}(pointer(x)))
plain_made(::Type{PlainRawNumbers}, x) = PlainRawNumbers(pointer(x), 1)
@noinline plain_value(n::PlainNumbers) = n.a * n.b
@noinline plain_value(n::PlainMixed) = n.b * n.b
@noinline plain_value(n::PlainReference) = n.data[1] * n.data[2]
@noinline function plain_value(n::Union{PlainAddress, PlainByteAddress, PlainRawNumbers})
    p = Ptr{Float64}(n.at)
    return unsafe_load(p, 1) * unsafe_load(p, 2)
end
@noinline plain_fill!(owner, holder) = (owner.now = holder.now; nothing)
function plain_through(owner::PlainOwner{T}, holder::PlainHolder{T}, x) where {T}
    holder.now = plain_made(T, x)
    plain_fill!(owner, holder)
    owner.before = owner.now
    return GC.@preserve x plain_value(owner.before)
end
function plain_direct(owner::PlainOwner{T}, holder::PlainHolder{T}, x) where {T}
    holder.now = plain_made(T, x)
    plain_fill!(owner, holder)
    p = Ptr{Float64}(owner.now.at)
    return GC.@preserve x unsafe_load(p, 1) * unsafe_load(p, 2)
end
function plain_unread(owner::PlainOwner{T}, holder::PlainHolder{T}, x) where {T}
    holder.now = plain_made(T, x)
    plain_fill!(owner, holder)
    return unsafe_load(Ptr{Float64}(owner.before.at)) * x[1] * x[2]
end
function plain_through_gradient(::Type{T}, f = plain_through) where {T}
    initial = [1.0, 1.0]
    first = plain_made(T, initial)
    holder = PlainHolder(first)
    x = [2.0, 5.0]
    dx = zero(x)
    GC.@preserve initial autodiff(
        Reverse, f, Active, Const(PlainOwner(first, first, 0, 0.0)),
        Duplicated(holder, make_zero(holder)), Duplicated(x, dx),
    )
    return dx
end

@testset "differentiated values copied through a constant object" begin
    # Julia 1.13 can copy each word separately. Test the pointer in both the first and the second word.
    @testset "$T" for T in (PlainNumbers, PlainMixed, PlainReference, PlainAddress, PlainByteAddress, PlainRawNumbers)
        @test_throws PlainCopyError plain_through_gradient(T)
    end
    @testset "read directly through $T" for T in (PlainAddress, PlainByteAddress, PlainRawNumbers)
        @test_throws PlainCopyError plain_through_gradient(T, plain_direct)
        # A read through the untouched pointer in the same object is fine.
        @test plain_through_gradient(T, plain_unread) == [5.0, 2.0]
    end
end

# The address of numbers may be cast to that of integers of the same size, or of bytes.
@noinline function plain_bytes!(into, from, ::Val{P}, ::Val{N}) where {P, N}
    GC.@preserve into from unsafe_copyto!(P(pointer(into)), P(pointer(from)), N)
    return nothing
end
function plain_through_bytes(array, x, pointer_type, count)
    plain_bytes!(array.data, x, pointer_type, count)
    return array.data[1] * array.data[2]
end
@testset "numbers copied as $P" for (P, N) in ((Ptr{UInt8}, 16), (Ptr{UInt64}, 2), (Ptr{UInt128}, 1))
    array = PlainArray([1.0, 1.0], PlainOwner(1, 1, 0, 0.0))
    x = [2.0, 5.0]
    @test_throws PlainCopyError autodiff(
        Reverse, plain_through_bytes, Active, Const(array), Duplicated(x, zero(x)), Const(Val(P)), Const(Val(N)),
    )
end

# A number that nothing reads is stored beside the handle, and the handle is copied out of the object.
@noinline plain_seconds!(array, owner, x) = (owner.seconds = x[1]; array.owner.uses += 1; nothing)
@noinline plain_note!(array, holder) = (holder.now = array.owner.now; nothing)
function plain_noted(array, holder, x)
    plain_seconds!(array, array.owner, x)
    plain_note!(array, holder)
    return x[1] * x[2]
end
function plain_noted_gradient(handle)
    array = PlainArray([3.0], PlainOwner(handle, handle, 0, 0.0))
    holder = PlainHolder(PlainHandle(C_NULL, 0))
    x = [2.0, 5.0]
    dx = zero(x)
    autodiff(Reverse, plain_noted, Active, Const(array), Const(holder), Duplicated(x, dx))
    return dx, holder
end
@testset "a handle copied out of a constant object" begin
    handle = PlainHandle(Ptr{PlainContextData}(16), 7)
    dx, holder = plain_noted_gradient(handle)
    @test dx == [5.0, 2.0]
    @test holder.now === handle
end
