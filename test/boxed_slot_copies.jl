using Enzyme, Test
import LLVM

# The storage of an array of mutable objects holds references. A copy of several slots, as of two
# addresses that `unsafe_load` reads at once, has to be typed as references, not as the fields of
# an object.
mutable struct BSCFloatFirst
    scale::Float64
    n::Int
    a::Vector{Float64}
end
mutable struct BSCIntFirst
    n::Int
    scale::Float64
    a::Vector{Float64}
end
mutable struct BSCHalves
    s::Float32
    t::Float32
    n::Int
    a::Vector{Float64}
end

const BSCPair = NTuple{2, Ptr{Cvoid}}

@inline bsc_slot(x) = 1 + (x[1] > 100)
# x[1] * sum(abs2, o.a) for the object at the address `p`
@inline function bsc_sum(p, x)
    data = unsafe_load(Ptr{Ptr{Float64}}(unsafe_load(Ptr{Ptr{Cvoid}}(p + 16))))
    s = 0.0
    for i in eachindex(x)
        s += x[1] * unsafe_load(data, i)^2
    end
    return s
end

# Two addresses read at once from an array made here, from one that the caller has, and from its
# second slot on, and one address read as an integer.
@noinline function bsc_fresh(o, x)
    v = [o[1], o[2]]
    return GC.@preserve v bsc_sum(unsafe_load(Ptr{BSCPair}(pointer(v)))[bsc_slot(x)], x)
end
@noinline bsc_given(o, x) =
    GC.@preserve o bsc_sum(unsafe_load(Ptr{BSCPair}(pointer(o)))[bsc_slot(x)], x)
@noinline bsc_shifted(o, x) =
    GC.@preserve o bsc_sum(unsafe_load(Ptr{BSCPair}(pointer(o, 2)))[bsc_slot(x)], x)
@noinline function bsc_integer(o, x)
    v = [o[1], o[2]]
    return GC.@preserve v bsc_sum(Ptr{Cvoid}(unsafe_load(Ptr{UInt}(pointer(v)), bsc_slot(x))), x)
end

# The write to `x` before a call that is not inlined makes Reverse run the call in the forward pass
# and keep the pair of addresses for the reverse pass.
function bsc_after_write(read::F, o, x) where {F}
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return x[1] + read(o, x)
end

function bsc_gradient(read, o, x)
    dx = zero(x)
    GC.@preserve o autodiff(Reverse, Const(bsc_after_write), Active, Const(read), Const(o), Duplicated(x, dx))
    return dx
end

@testset "copies of the slots of an array of mutable objects" begin
    a, b = [0.5, 2.5, 3.0], [1.5, 1.0, 0.5]
    objects = (
        (BSCFloatFirst(0.25, 7, a), BSCFloatFirst(0.5, 8, b)),
        (BSCIntFirst(7, 0.25, a), BSCIntFirst(8, 0.5, b)),
        (BSCHalves(0.25f0, 0.5f0, 7, a), BSCHalves(0.5f0, 1.0f0, 8, b)),
    )
    @testset "$(typeof(o[1])), slot $slot" for o in objects, slot in 1:2
        x = [slot == 1 ? 1.0 : 51.0, 2.0, 1.5]
        right = [2 + 2 * sum(abs2, o[slot].a), 0.0, 0.0]
        for (read, arg) in (
                (bsc_fresh, o), (bsc_given, [o[1], o[2]]), (bsc_shifted, [o[2], o[1], o[2]]), (bsc_integer, o),
            )
            @test bsc_after_write(read, arg, copy(x)) == x[1] * right[1]
            @test bsc_gradient(read, arg, copy(x)) == right
        end
    end
end

# The types that a copy of 16 bytes at an argument of the type `Ptr{T}` gets
function bsc_types_behind_pointer(@nospecialize(T::Type))
    return LLVM.Context() do ctx
        mod = LLVM.Module("behind_pointer")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [LLVM.PointerType(LLVM.Int8Type())]))
        address = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(Ptr{T})))
        attributes = LLVM.parameter_attributes(fn)[1]
        push!(attributes, LLVM.StringAttribute("enzymejl_parmtype", address))
        push!(attributes, LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(Enzyme.Compiler.GPUCompiler.BITS_VALUE))))
        world = Base.get_world_counter()
        found = Enzyme.Compiler.memtransfer_entries(
            world, LLVM.parameters(fn)[1], 16, Enzyme.Compiler.EnzymeContext(world), 0, 0,
        )
        LLVM.dispose(mod)
        found
    end
end

# `unsafe_load` of a `Ptr` to a mutable type reads the fields of an object, not references.
@testset "a Ptr that is not from an array" begin
    if Sys.WORD_SIZE == 64
        double, integer = Enzyme.API.DT_Double, Enzyme.API.DT_Integer
        @test bsc_types_behind_pointer(BSCFloatFirst) == [(double, 0), (integer, 8)]
        @test bsc_types_behind_pointer(BSCIntFirst) == [(integer, 0), (double, 8)]
    end
end
