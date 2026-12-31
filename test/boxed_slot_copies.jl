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

# These hold no floating-point number in the first 16 bytes. Only the first leads to one.
mutable struct BSCIntegersFirst
    n::Int
    m::Int
    a::Vector{Float64}
end
mutable struct BSCCounts
    n::Int
    m::Int
end

# What Enzyme says of a copy of 16 bytes at `address(builder, parameter)`, in a function with one parameter of the
# type `P`: the types of the bytes, and whether they hold no derivative and lead to none.
function bsc_copied_bytes(address::F, @nospecialize(P::Type), llvm_type, convention) where {F}
    mod = LLVM.Module("copied_bytes")
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [llvm_type]))
    attributes = LLVM.parameter_attributes(fn)[1]
    push!(attributes, LLVM.StringAttribute("enzymejl_parmtype", string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(P)))))
    push!(attributes, LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(convention))))
    ptr = LLVM.IRBuilder() do builder
        LLVM.position!(builder, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        address(builder, LLVM.parameters(fn)[1])
    end
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    types = Enzyme.Compiler.memtransfer_entries(world, ptr, 16, enzyme_ctx, 0, 0)
    constant = Enzyme.Compiler.memory_without_derivative(world, ptr, LLVM.ConstantInt(Int64(16)), enzyme_ctx)
    LLVM.dispose(mod)
    return types, constant
end

# The data pointer of an array, as `pointer(v)` loads it
const BSCStorage = VERSION >= v"1.11-" ? Memory : Vector
const BSC_DATA_OFFSET = VERSION >= v"1.11-" ? Int(fieldoffset(Memory{Int}, 2)) : 0
function bsc_data_pointer(builder, array)
    bytes = LLVM.PointerType(LLVM.Int8Type())
    at = LLVM.bitcast!(builder, array, LLVM.PointerType(LLVM.Int8Type(), 10))
    at = LLVM.gep!(builder, LLVM.Int8Type(), at, [LLVM.ConstantInt(Int64(BSC_DATA_OFFSET))])
    return LLVM.load!(builder, bytes, LLVM.bitcast!(builder, at, LLVM.PointerType(bytes, 10)))
end

if Sys.WORD_SIZE == 64
    @testset "what a copy of 16 bytes holds" begin
        double, integer, pointer = Enzyme.API.DT_Double, Enzyme.API.DT_Integer, Enzyme.API.DT_Pointer
        LLVM.Context() do ctx
            object = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
            in_array(T) = bsc_copied_bytes(bsc_data_pointer, BSCStorage{T}, object, Enzyme.Compiler.GPUCompiler.MUT_REF)
            # References, whose objects decide whether they lead to a derivative
            for (T, constant) in ((BSCFloatFirst, false), (BSCIntFirst, false), (BSCIntegersFirst, false), (BSCCounts, true))
                @test in_array(T) == ([(pointer, 0), (pointer, 8)], constant)
            end
            # A `Ptr` to a mutable type from elsewhere can point to the fields of an object, which `unsafe_load` reads and
            # which have these types, or to two references, which `unsafe_copyto!` copies. Those can lead to a derivative
            # where the fields hold none, so it is only known of a type without any.
            bytes = LLVM.PointerType(LLVM.Int8Type())
            behind(T) = bsc_copied_bytes((_, ptr) -> ptr, Ptr{T}, bytes, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
            @test behind(BSCFloatFirst) == ([(double, 0), (integer, 8)], nothing)
            @test behind(BSCIntFirst) == ([(integer, 0), (double, 8)], nothing)
            @test behind(BSCIntegersFirst) == ([(integer, 0), (integer, 8)], nothing)
            @test behind(BSCCounts) == ([(integer, 0), (integer, 8)], true)
        end
    end
end
