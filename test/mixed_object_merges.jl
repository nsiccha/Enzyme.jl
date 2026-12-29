using Enzyme, Test
using Enzyme.Compiler: LLVM

# A column of a gathered matrix, or a new vector when it has another number of
# rows. Both columns are read after both tests, so each test runs a second time
# to choose the method for the object that its first run chose.
@inline fit_rows(x, n) = axes(x, 1) == Base.OneTo(n) ? x : ones(n) .* x

@noinline function squared_residual(y, column)
    s = 0.0
    for i in eachindex(y, column)
        s += (y[i] - column[i])^2
    end
    return s
end

function gathered_columns(x, c, y)
    p = x[c, :]
    a = fit_rows(view(p, :, 1), length(y))
    b = fit_rows(view(p, :, 2), length(y))
    return squared_residual(y, a) + squared_residual(y, b)
end

function gathered_columns_gradient(x, c, y)
    dx = zero(x)
    for i in eachindex(y), k in axes(x, 2)
        row = length(c) == 1 ? only(c) : c[i]
        dx[row, k] -= 2 * (y[i] - x[row, k])
    end
    return dx
end

# The first object is the caller's own vector instead of one made here.
@inline own_or_view(x, m, n) = length(x) == n ? x : view(m, 1:n, 2)

function own_or_view_loss(x, m, y)
    a = own_or_view(x, m, length(y))
    b = own_or_view(view(m, :, 1), m, length(y))
    return squared_residual(y, a) + squared_residual(y, b)
end

@testset "Reverse through a view or a new vector" begin
    x = reshape(collect(0.1:0.1:0.8), 4, 2)
    y = [2.0, 0.2, 0.9, -1.0]
    # The first two gathers have one row per number and give views, the others
    # have one row for all numbers and give new vectors.
    for (c, y) in (([3, 2, 3, 1], y), ([4], y[1:1]), ([3], y), ([2], y[1:3]))
        dx = zero(x)
        _, value = autodiff(ReverseWithPrimal, gathered_columns, Active, Duplicated(x, dx), Const(c), Const(y))
        @test value ≈ gathered_columns(x, c, y)
        @test dx ≈ gathered_columns_gradient(x, c, y)
    end
end

@testset "Forward through a view or a new vector" begin
    x = reshape(collect(0.1:0.1:0.8), 4, 2)
    y = [2.0, 0.2, 0.9, -1.0]
    seed = [sin(i + 3k) for i in axes(x, 1), k in axes(x, 2)]
    for c in ([3, 2, 3, 1], [3])
        slope = only(autodiff(Forward, gathered_columns, Duplicated(x, seed), Const(c), Const(y)))
        @test slope ≈ sum(gathered_columns_gradient(x, c, y) .* seed)
    end
end

@testset "Reverse through the caller's vector or a view" begin
    m = reshape(collect(0.1:0.1:0.8), 4, 2)
    for n in (3, 4)
        x = [0.5, -0.3, 0.2]
        y = [2.0, 0.2, 0.9, -1.0][1:n]
        dx, dm = zero(x), zero(m)
        _, value = autodiff(ReverseWithPrimal, own_or_view_loss, Active, Duplicated(x, dx), Duplicated(m, dm), Const(y))
        @test value ≈ own_or_view_loss(x, m, y)
        rows = 1:n
        want = zero(m)
        if n == 3
            @test dx ≈ -2 .* (y .- x)
            want[rows, 2] .-= 2 .* (y .- m[rows, 2])
        else
            @test iszero(dx)
            want[rows, 2] .-= 2 .* (y .- m[rows, 2])
            want[rows, 1] .-= 2 .* (y .- m[rows, 1])
        end
        @test dm ≈ want
    end
end

# Two objects made in the arms of one branch. The right arm reaches the merge on
# two edges. `box` names the types of the objects.
function object_merge_fixture(left::Type, right::Type; guard = "%left", diamond = false)
    ptr = "i8 addrspace(10)*"
    tag(T) = string(UInt(pointer_from_objref(T)))
    fork = diamond ? "br label %merge" : "br i1 %other, label %fill, label %merge"
    fill = diamond ? "" : "fill:\n            call void @touch()\n            br label %merge"
    edge = diamond ? "" : ", [ %b, %fill ]"
    return parse(
        LLVM.Module, """
        declare $ptr @allocate()
        declare void @touch()
        declare void @read_left($ptr)
        declare void @read_right($ptr)
        declare void @read_any($ptr)
        define void @test(i1 %left, i1 %other) {
        entry:
            br i1 %left, label %make_left, label %make_right
        make_left:
            %a = call $ptr @allocate(), !enzymejl_gc_alloc_rt !0
            br label %merge
        make_right:
            %b = call $ptr @allocate(), !enzymejl_gc_alloc_rt !1
            $fork
        $fill
        merge:
            %both = phi $ptr [ %a, %make_left ], [ %b, %make_right ]$edge
            call void @read_any($ptr %both)
            br i1 $guard, label %use_left, label %use_right
        use_left:
            call void @read_left($ptr %both)
            ret void
        use_right:
            call void @read_right($ptr %both)
            ret void
        }
        !0 = !{!"$(tag(left))"}
        !1 = !{!"$(tag(right))"}
        """
    )
end

@testset "Only a merge of two object types is read by its edges" begin
    View = typeof(view([0.0;;], :, 1))
    LLVM.Context() do ctx
        for diamond in (false, true)
            mod = object_merge_fixture(View, Vector{Float64}; diamond)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 2
            LLVM.verify(mod)
            fn = mod.functions["test"]
            calls = Dict(
                inst.called_operand.name => inst.operands[1]
                    for bb in fn.blocks for inst in bb.instructions
                    if inst isa LLVM.CallInst && startswith(inst.called_operand.name, "read_")
            )
            insts = Dict(inst.name => inst for bb in fn.blocks for inst in bb.instructions)
            # The use before the second test may see either object.
            @test calls["read_any"] == insts["both"]
            for (reader, made) in ("read_left" => "a", "read_right" => "b")
                edge = calls[reader]
                @test edge isa LLVM.PHIInst && edge != insts["both"]
                @test all(value == insts[made] || LLVM.isnull(value) for value in edge.operands)
                @test any(==(insts[made]), edge.operands)
            end
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
            # One type has one layout, and another condition proves nothing.
            for mod in (
                    object_merge_fixture(View, View; diamond),
                    object_merge_fixture(View, Vector{Float64}; diamond, guard = "%other"),
                )
                @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
                LLVM.verify(mod)
            end
        end
    end
end
