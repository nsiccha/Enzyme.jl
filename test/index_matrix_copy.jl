using Enzyme
using LLVM
using Test

# Reverse through a view whose indices are a matrix, read by linear index. Julia turns the linear
# index into a row and a column with an integer division, once per element. `copyto!` with offsets
# is the function in Base that reads its source in this way.

# Every function below returns `sum(abs2, y[picked])` for `y = 2x`, and the loss multiplies that by
# `x[1]`, so that the values are needed in the reverse pass.
index_matrix_loss(f::F, x, inds) where {F} = f(x .* 2.0, inds) * x[1]

function index_matrix_gradient(x, picked)
    dx = zero(x)
    for j in picked
        dx[j] += 8 * x[j] * x[1]
        dx[1] += 4 * x[j]^2
    end
    return dx
end

@noinline function copy_to_vector(m, inds)
    n = zeros(5)
    copyto!(n, 1, view(m, inds), 1, length(inds))
    return sum(abs2, n)
end

@noinline function copy_with_offsets(m, inds)
    n = zeros(5)
    copyto!(n, 3, view(m, inds), 2, length(inds) - 2)
    return sum(abs2, n)
end

@noinline function copy_to_itself(m, inds)
    copyto!(m, 1, view(m, inds), 1, length(inds))
    return sum(abs2, m)
end

@noinline function read_linear(m, inds)
    v = view(m, inds)
    s = 0.0
    for k in 1:length(v)
        s += abs2(v[k])
    end
    return s
end

@noinline function read_linear_inbounds(m, inds)
    v = view(m, inds)
    s = 0.0
    @inbounds for k in 1:length(v)
        s += abs2(v[k])
    end
    return s
end

@noinline function store_linear(m, inds)
    v = view(m, inds)
    n = zeros(5)
    @inbounds for k in 0:(length(v) - 1)
        n[1 + k] = v[1 + k]
    end
    return sum(abs2, n)
end

@noinline function read_cartesian(m, inds)
    s = 0.0
    c = CartesianIndices(inds)
    for k in 1:length(inds)
        s += abs2(m[inds[c[k]]])
    end
    return s
end

@noinline function read_each_index(m, inds)
    v = view(m, inds)
    s = 0.0
    for i in eachindex(v)
        s += abs2(v[i])
    end
    return s
end

function check_index_matrix(f::F, x, inds, picked) where {F}
    dx = zero(x)
    primal = autodiff(
        ReverseWithPrimal, Const(index_matrix_loss), Active,
        Const(f), Duplicated(copy(x), dx), Const(copy(inds)),
    )[2]
    @test primal ≈ 4 * sum(abs2, x[picked]) * x[1]
    @test dx ≈ index_matrix_gradient(x, picked)
    return nothing
end

@testset "Views with an index matrix, read by linear index" begin
    x = [0.7, 1.1, 1.3, 0.4, 0.9]
    square = [2 1; 1 2]
    @test index_matrix_gradient(x, vec(square)) ≈ [21.44, 12.32, 0.0, 0.0, 0.0]

    @testset "$name" for (name, inds) in (
            ("2×2", square), ("4×1", reshape([5, 1, 3, 3], 4, 1)), ("1×4", [4 2 2 1]),
            ("2×1×2", reshape([3, 5, 1, 4], 2, 1, 2)),
        )
        all_picked = vec(inds)
        @testset "$f" for f in (
                copy_to_vector, read_linear, read_linear_inbounds, store_linear,
                read_cartesian, read_each_index,
            )
            check_index_matrix(f, x, inds, all_picked)
        end
        @testset "copy_with_offsets" begin
            check_index_matrix(copy_with_offsets, x, inds, all_picked[2:3])
        end
        @testset "copy_to_itself" begin
            check_index_matrix(copy_to_itself, x, inds, vcat(all_picked, 5))
        end
    end
end

# `unalias` returns the view or a copy of it, here to a function that is not inlined.
@noinline read_one(v, k) = v[k]
@noinline function read_unaliased(m, inds)
    v = Base.unalias(m, view(m, inds))
    s = 0.0
    for k in 1:length(v)
        s += abs2(read_one(v, k))
    end
    return s
end

@testset "An unaliased view passed on to another function" begin
    x = [0.7, 1.1, 1.3, 0.4, 0.9]
    check_index_matrix(read_unaliased, x, [2 1; 1 2], [2, 1, 1, 2])
end

# On Julia 1.13 the references of the source and those of its copy are read through one merge of
# their addresses: an argument, and a stack slot that libEnzyme moves to the heap. Only one side
# moves, so the loads have to be made on both sides instead.
const REFERENCE = "{} addrspace(10)*"

# Merges the address of a slot of two values of type `T` with `other`, runs `before`, and loads
# both values through the merge. `%orig` also branches elsewhere, so that edge needs a block.
function merged_slot_ir(T; other = "%arg", before = "")
    return """
    declare void @fill($T*)

    define $T @merged(i1 %c, i1 %d, $T* %arg, $T* %out) {
    top:
      %slot = alloca [2 x $T], align 8
      %slot2 = alloca [2 x $T], align 8
      %first = getelementptr inbounds [2 x $T], [2 x $T]* %slot, i64 0, i64 0
      %first2 = getelementptr inbounds [2 x $T], [2 x $T]* %slot2, i64 0, i64 0
      br i1 %c, label %copy, label %orig

    copy:
      call void @fill($T* %first)
      br label %merge

    orig:
      call void @fill($T* %first2)
      br i1 %d, label %merge, label %done

    merge:
      %p = phi $T* [ %first, %copy ], [ $other, %orig ]
      $before
      %q = getelementptr inbounds $T, $T* %p, i64 1
      %v0 = load $T, $T* %p, align 8
      %v1 = load $T, $T* %q, align 8
      %v = select i1 %d, $T %v0, $T %v1
      ret $T %v

    done:
      ret $T $(T == "i64" ? "0" : "null")
    }
    """
end

phis_of(f) = [inst for bb in f.blocks for inst in bb.instructions if isa(inst, LLVM.PHIInst)]

@testset "Loads through a merge of a stack slot of references and another address" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, merged_slot_ir(REFERENCE))
        f = mod.functions["merged"]
        @test Enzyme.Compiler.unfold_argument_phi_loads!(f)
        @test LLVM.verify(mod) === nothing
        phis = phis_of(f)
        # One merge per loaded reference, and none of addresses.
        @test length(phis) == 2
        @test all(phi -> phi.value_type.addrspace == 10, phis)
        for phi in phis, (v, pred) in phi.incoming
            @test isa(v, LLVM.LoadInst)
            @test v.parent == pred
            @test length(collect(pred.terminator.successors)) == 1
        end
        @test !Enzyme.Compiler.unfold_argument_phi_loads!(f)
    end
    # Left alone: both addresses move, no reference in the slot (it does not move to the
    # garbage-collected heap), and a write between the merge and the loads.
    for (T, options) in (
            (REFERENCE, (; other = "%first2")),
            ("i64", (;)),
            (REFERENCE, (; before = "store $REFERENCE null, $REFERENCE* %out, align 8")),
        )
        LLVM.Context() do ctx
            mod = parse(LLVM.Module, merged_slot_ir(T; options...))
            f = mod.functions["merged"]
            @test !Enzyme.Compiler.unfold_argument_phi_loads!(f)
            @test length(phis_of(f)) == 1
        end
    end
end
