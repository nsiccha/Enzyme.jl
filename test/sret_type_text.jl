using Enzyme, LLVM, Test

# libEnzyme names the type of an sret-like argument in its "enzyme_sret" attribute
# by the type's LLVM text (dogfood repair `sret_type_text`), and `Enzyme.sret_ty`
# reads that text back through libEnzyme's own reader, so a derivative is the same
# on every run and a written module names its types in any process. A decimal value
# is a type's address in this process, which a library without the repair writes.

const TYPE_TEXT = Enzyme.has_dogfood_repair(:sret_type_text)

# The type `Enzyme.sret_ty` reads from `"enzyme_sret"="<value>"` on the first
# parameter of a function whose parameter points to `pointee`, printed (a named
# struct prints with its body), or the exception it throws. `decls` are type
# definitions for the module.
function read_sret(value, pointee; decls = "")
    return LLVM.Context() do ctx
        ptr(T) = LLVM.supports_typed_pointers(ctx) ? "$T*" : "ptr"
        mod = parse(
            LLVM.Module, """
            $decls
            declare void @f($(ptr(pointee)) "enzyme_sret"="$value")
            """
        )
        try
            fn = mod.functions["f"]
            return try
                string(Enzyme.sret_ty(fn, 1))
            catch err
                err
            end
        finally
            LLVM.dispose(mod)
        end
    end
end

@testset "enzyme_sret names its type by its text" begin
    literal = "{ [2 x double], double, i64 }"
    if TYPE_TEXT
        @test read_sret(literal, literal) == literal
        # A named struct, whose name needs quoting: the attribute escapes its quotes.
        @test read_sret(
            "%\\22struct.std::box\\22", "%\"struct.std::box\"";
            decls = "%\"struct.std::box\" = type { double, i64 }",
        ) == "%\"struct.std::box\" = type { double, i64 }"
        # A Julia sret holding a tracked pointer, in the context's pointer syntax.
        tracked = LLVM.Context() do ctx
            LLVM.supports_typed_pointers(ctx) ? "{ {} addrspace(10)*, i64 }" : "{ ptr addrspace(10), i64 }"
        end
        @test read_sret(tracked, tracked) == tracked
        # A struct name the module does not define names no type.
        @test read_sret("%missing", "{ double }") isa AssertionError
    else
        @test read_sret(literal, literal) isa AssertionError
    end
end

@testset "enzyme_sret as a type's address in this process" begin
    T = "{ double, i64 }"
    @test LLVM.Context() do ctx
        ty = LLVM.StructType([LLVM.DoubleType(), LLVM.Int64Type()])
        addr = UInt(Base.unsafe_convert(LLVM.API.LLVMTypeRef, ty))
        ptr = LLVM.supports_typed_pointers(ctx) ? "$T*" : "ptr"
        mod = parse(LLVM.Module, "declare void @f($ptr \"enzyme_sret\"=\"$addr\")")
        try
            Enzyme.sret_ty(mod.functions["f"], 1) == ty
        finally
            LLVM.dispose(mod)
        end
    end
end
