using Enzyme, Test
using Enzyme.Compiler: LLVM

# The previous vector is an argument on entry, then alternates between
# the work buffer and a new allocation. Every other step overwrites the buffer.
function alternating_vectors(x, w, n, buffer)
    v = x
    for k in 1:n
        if v === buffer
            v = [v[3] + 1.0, v[2] + 1.0, v[1] + 1.0]
        else
            a, b, c = v[3] + 1.0, v[2] + 1.0, v[1] + 1.0
            buffer[1] = a
            buffer[2] = b
            buffer[3] = c
            v = buffer
        end
    end
    return w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
end

@testset "Object identity preserves interior addresses" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            declare i1 @enzymejl_same_object_11(i8 addrspace(11)*, i8 addrspace(11)*)
            define i1 @compare(i8 addrspace(10)* %x, i8 addrspace(10)* %y) {
            entry:
                %a = addrspacecast i8 addrspace(10)* %x to i8 addrspace(11)*
                %b = addrspacecast i8 addrspace(10)* %y to i8 addrspace(11)*
                %c = getelementptr i8, i8 addrspace(11)* %a, i64 1
                %same = call i1 @enzymejl_same_object_11(i8 addrspace(11)* %a, i8 addrspace(11)* %b)
                %offset = call i1 @enzymejl_same_object_11(i8 addrspace(11)* %c, i8 addrspace(11)* %b)
                %result = xor i1 %same, %offset
                ret i1 %result
            }
            """
        )
        Enzyme.Compiler.show_object_comparisons!(mod)
        LLVM.verify(mod)
        f = mod.functions["compare"]
        same, offset = [inst for inst in only(f.blocks).instructions if inst isa LLVM.ICmpInst]
        @test collect(same.operands) == collect(f.parameters)
        @test offset.operands[1] isa LLVM.GetElementPtrInst
        @test offset.operands[2] isa LLVM.AddrSpaceCastInst
    end
end

@testset "Reverse through alternating fresh and reused vectors" begin
    x, w = [1.0, 2.0, 3.5], [0.5, -1.0, 2.0]
    for n in (0, 1, 2, 3, 4, 17)
        dx, dbuffer = zero(x), zero(x)
        _, value = autodiff(
            ReverseWithPrimal, Const(alternating_vectors), Active,
            Duplicated(x, dx), Const(w), Const(n), Duplicated(zero(x), dbuffer),
        )
        expected = isodd(n) ? reverse(w) : w
        @test value == sum(expected .* (x .+ n))
        @test dx == expected
        @test iszero(dbuffer)
    end
end
