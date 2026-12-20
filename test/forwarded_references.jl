using Enzyme, Test
using Enzyme.Compiler: LLVM

# The empty paths go straight to the reader for their layout. The other
# paths share a store before dispatching to the same two readers.
@inline function comparison_mask(slot, x)
    a = slot[]
    if (size(a, 1) == length(x)) & (size(a, 2) == length(x))
        @inbounds for j in eachindex(x), i in eachindex(x)
            a[i, j] = x[i] > x[j]
        end
        return a
    end
    return x .> transpose(x)
end

@noinline function sum_winners(mask, x)
    y = 0.0
    @inbounds for j in eachindex(x), i in eachindex(x)
        if mask[i, j]
            y += x[i]
        end
    end
    return y
end

function pairwise_sum(slot, x, stride)
    mask = comparison_mask(slot, x)
    stride[] = max(1, length(x))
    return sum_winners(mask, x)
end

@testset "Reverse through a cached Matrix{Bool} or a fresh BitMatrix" begin
    for x in ([-3.0, 0.4, 4.0, -0.5], Float64[]), cached in (true, false)
        n = cached ? length(x) : 1
        slot = Ref(fill(false, n, n))
        stride = Ref(0)
        dx = zero(x)
        _, y = autodiff(ReverseWithPrimal, pairwise_sum, Active, Const(slot), Duplicated(x, dx), Const(stride))
        @test y ≈ (isempty(x) ? 0.0 : 12.3)
        @test dx == (isempty(x) ? Float64[] : [0.0, 2.0, 3.0, 1.0])
        @test stride[] == max(1, length(x))
        @test slot[] == (cached ? x .> transpose(x) : fill(false, 1, 1))
    end
end

function forwarded_reference_fixture(; unrelated = false, extra_entry = false)
    entry = extra_entry ? "br i1 %other, label %left, label %dispatch" : "br label %dispatch"
    guard = unrelated ? "%other" : "%cached"
    ptr = "i8 addrspace(10)*"
    return parse(
        LLVM.Module, """
        declare $ptr @allocate()
        declare void @touch()
        define $ptr @test(i1 %cached, i1 %empty, i1 %other, $ptr %a) {
        entry:
            $entry
        dispatch:
            br i1 %cached, label %left, label %right
        left:
            br i1 %empty, label %dense, label %fill_a
        fill_a:
            call void @touch()
            br label %merge
        right:
            %b = call $ptr @allocate()
            br i1 %empty, label %packed, label %fill_b
        fill_b:
            call void @touch()
            br label %merge
        merge:
            %both = phi $ptr [ %a, %fill_a ], [ %b, %fill_b ]
            call void @touch()
            br i1 $guard, label %dense, label %packed
        dense:
            %d = phi $ptr [ %a, %left ], [ %both, %merge ]
            ret $ptr %d
        packed:
            %p = phi $ptr [ %both, %merge ], [ %b, %right ]
            ret $ptr %p
        }
        """
    )
end

@testset "Only the incoming edge with a proven layout changes" begin
    LLVM.Context() do ctx
        mod = forwarded_reference_fixture()
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 2
        LLVM.verify(mod)
        fn = mod.functions["test"]
        insts = Dict(inst.name => inst for bb in fn.blocks for inst in bb.instructions)
        @test !haskey(insts, "both")
        @test collect(insts["d"].operands) == [fn.parameters[4], fn.parameters[4]]
        edge, bypass = insts["p"].operands
        @test bypass == insts["b"]
        @test edge isa LLVM.PHIInst
        @test LLVM.isnull(edge.operands[1])
        @test edge.operands[2] == insts["b"]
        @test count(inst isa LLVM.CallInst for bb in fn.blocks for inst in bb.instructions) == 4
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
        for options in ((; unrelated = true), (; extra_entry = true))
            mod = forwarded_reference_fixture(; options...)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
            LLVM.verify(mod)
        end
    end
end
