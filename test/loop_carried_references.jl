using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# The first dot takes a Vector and a view. All later ones take two views.
function row_products(q, X, w)
    A = X .* q[1]
    previous = copy(w)
    s = 0.0
    for row in eachrow(A)
        s += dot(previous, row) * q[2]
        previous = row
    end
    return s
end

@testset "Reverse through a vector followed by strided row views" begin
    q, w = [0.7, 0.2], [0.3, -0.1, 0.5]
    for n in (0, 1, 2, 4)
        X = Float64[sin(i + 2j) for i in 1:n, j in 1:3]
        # Only the first product has a single factor of q[1].
        initial = n == 0 ? 0.0 : dot(w, X[1, :])
        pairs = sum((dot(X[i - 1, :], X[i, :]) for i in 2:n); init = 0.0)
        a, b = q
        want = [b * (initial + 2a * pairs), a * initial + a^2 * pairs]
        dq = zero(q)
        autodiff(Reverse, Const(row_products), Active, Duplicated(q, dq), Const(X), Const(w))
        @test dq ≈ want
        _, y = autodiff(ReverseWithPrimal, Const(row_products), Active, Duplicated(q, dq), Const(X), Const(w))
        @test y ≈ b * want[2]
        @test dq ≈ 2want
    end
end

# The flag and the reference deliberately list the incoming blocks in opposite
# orders. The current allocation dominates the cast but the cast needs the
# previous allocation. A use before the test must still see both inputs.
function loop_reference_fixture(; guard = "%first", next = "false")
    ptr = "i8 addrspace(10)*"
    return parse(
        LLVM.Module, """
        declare $ptr @allocate()
        declare void @use($ptr)
        declare void @read(i8 addrspace(11)*)
        define void @test($ptr %start, i1 %other, i1 %done) {
        entry:
            br label %header
        header:
            %first = phi i1 [ true, %entry ], [ $next, %latch ]
            %both = phi $ptr [ %current, %latch ], [ %start, %entry ]
            %current = call $ptr @allocate()
            call void @use($ptr %both)
            br i1 $guard, label %vector, label %view
        vector:
            call void @use($ptr %both)
            br label %latch
        view:
            %cast = addrspacecast $ptr %both to i8 addrspace(11)*
            call void @read(i8 addrspace(11)* %cast)
            br label %latch
        latch:
            br i1 %done, label %exit, label %header
        exit:
            ret void
        }
        """
    )
end

@testset "Only the flag for the same incoming edges identifies the reference" begin
    LLVM.Context() do ctx
        mod = loop_reference_fixture()
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 2
        LLVM.verify(mod)
        fn = mod.functions["test"]
        blocks = Dict(bb.name => bb for bb in fn.blocks)
        insts = Dict(inst.name => inst for bb in fn.blocks for inst in bb.instructions)
        vector = first(blocks["vector"].instructions).operands[1]
        viewref = insts["cast"].operands[1]
        @test vector isa LLVM.PHIInst
        @test viewref isa LLVM.PHIInst
        @test LLVM.isnull(vector.operands[1])
        @test vector.operands[2] == fn.parameters[1]
        @test viewref.operands[1] == insts["current"]
        @test LLVM.isnull(viewref.operands[2])
        @test only(insts["both"].uses).user.parent == blocks["header"]
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
        for options in ((; guard = "%other"), (; next = "%other"), (; next = "true"))
            mod = loop_reference_fixture(; options...)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
            LLVM.verify(mod)
        end
    end
end
