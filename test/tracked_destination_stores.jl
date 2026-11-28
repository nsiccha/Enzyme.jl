using Enzyme, Test
using LLVM

# Three helpers of the compiler write a record into memory field by field:
# `extract_nonjlvalues_into!` and `extract_struct_into!` take the record as a value,
# `copy_struct_into!` reads it from other memory. Each accepts the destination as a
# tracked reference (address space 10), which cannot be indexed directly: it casts the
# reference to a derived pointer (address space 11) once and stores through that.
#
# The two `extract` helpers passed that cast its arguments in the wrong order, type
# first, so a tracked destination raised a `MethodError` while the derivative was being
# compiled. `copy_struct_into!` had the same call until the repair `boxed_argument_memcpy`
# and is checked here beside them.

const Compiler = Enzyme.Compiler

# One call of each helper, writing `record` (or the record at `source`) to `destination`.
emit_nonjlvalues!(B, record, destination, source) =
    Compiler.extract_nonjlvalues_into!(B, record.value_type, destination, record)
emit_struct!(B, record, destination, source) =
    Compiler.extract_struct_into!(B, destination, record, "record")
emit_copy_numbers!(B, record, destination, source) =
    Compiler.copy_struct_into!(B, record.value_type, destination, source, false)
emit_copy_all!(B, record, destination, source) =
    Compiler.copy_struct_into!(B, record.value_type, destination, source, true)

# The call, and how many numbers and references of the record below it stores.
const HELPERS = (
    (emit_nonjlvalues!, 2, 0),
    (emit_struct!, 2, 2),
    (emit_copy_numbers!, 2, 0),
    (emit_copy_all!, 2, 2),
)

# A function `name(record, destination, source)` with one call of a helper as its body.
function emit_function(emit!, mod::LLVM.Module, name::String, T_record, T_destination, T_source)
    fn = LLVM.Function(
        mod, name,
        LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_record, T_destination, T_source]),
    )
    record, destination, source = fn.parameters
    LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        emit!(B, record, destination, source)
        LLVM.ret!(B)
    end
    return fn
end

instructions_of(fn::LLVM.Function, ::Type{T}) where {T} =
    T[inst for bb in LLVM.blocks(fn) for inst in LLVM.instructions(bb) if inst isa T]

# The pointer an address is computed from.
function base_of(address::LLVM.Value)
    while address isa LLVM.GetElementPtrInst
        address = address.operands[1]
    end
    return address
end

stores_reference(store::LLVM.StoreInst) = store.operands[1].value_type isa LLVM.PointerType

@testset "a tracked destination is written through a derived pointer" begin
    LLVM.Context() do ctx
        T_reference = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Compiler.Tracked)
        # A reference and a number, and the same again one level down.
        T_inner = LLVM.StructType(LLVM.LLVMType[T_reference, LLVM.Int64Type()])
        T_record = LLVM.StructType(LLVM.LLVMType[T_reference, LLVM.DoubleType(), T_inner])
        T_tracked = LLVM.PointerType(T_record, Compiler.Tracked)
        T_derived = LLVM.PointerType(T_record, Compiler.Derived)
        mod = LLVM.Module("tracked_destinations")

        @testset "$(nameof(emit!))" for (emit!, numbers, references) in HELPERS
            name = string(nameof(emit!))
            fn = emit_function(emit!, mod, name * "_tracked", T_record, T_tracked, T_derived)
            destination = fn.parameters[2]
            casts = instructions_of(fn, LLVM.AddrSpaceCastInst)
            @test length(casts) == 1
            cast = first(casts)
            @test cast.operands[1] == destination
            @test cast.value_type.addrspace == Compiler.Derived
            stores = instructions_of(fn, LLVM.StoreInst)
            @test count(!stores_reference, stores) == numbers
            @test count(stores_reference, stores) == references
            @test all(store -> base_of(store.operands[2]) == cast, stores)

            # A destination that already is a derived pointer gets the same stores and
            # no cast.
            fn = emit_function(emit!, mod, name * "_derived", T_record, T_derived, T_derived)
            destination = fn.parameters[2]
            @test isempty(instructions_of(fn, LLVM.AddrSpaceCastInst))
            stores = instructions_of(fn, LLVM.StoreInst)
            @test length(stores) == numbers + references
            @test all(store -> base_of(store.operands[2]) == destination, stores)
        end

        @testset "copy_struct_into! casts a tracked source the same way" begin
            fn = emit_function(emit_copy_all!, mod, "both_tracked", T_record, T_tracked, T_tracked)
            _, destination, source = fn.parameters
            casts = instructions_of(fn, LLVM.AddrSpaceCastInst)
            @test length(casts) == 2
            @test all(cast -> cast.value_type.addrspace == Compiler.Derived, casts)
            from = [cast for cast in casts if cast.operands[1] == source]
            into = [cast for cast in casts if cast.operands[1] == destination]
            @test length(from) == 1 && length(into) == 1
            loads = instructions_of(fn, LLVM.LoadInst)
            stores = instructions_of(fn, LLVM.StoreInst)
            @test length(loads) == 4 && length(stores) == 4
            @test all(load -> base_of(load.operands[1]) == first(from), loads)
            @test all(store -> base_of(store.operands[2]) == first(into), stores)
        end

        @test LLVM.verification_error(mod) === nothing
        LLVM.dispose(mod)
    end
end
