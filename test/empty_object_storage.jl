using Enzyme, LinearAlgebra, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# The check for constant data used as temporary storage follows every value that may point to the
# data. A phi that merges the data with `nothing` made it follow `nothing` too, and from there each
# other phi of the function that merges `nothing`, with whatever that points to. The static Forward
# derivative of a Reverse gradient has many: one for each part of the inner derivative's tape that
# only some branches set. So it raised for data that nothing is stored into (repair
# `empty_object_storage`).

eos_sum_exp(x, Q) = sum(exp, Q * x)
function eos_gradient(x, Q)
    dx = zero(x)
    autodiff_deferred(Reverse, Const(eos_sum_exp), Active, Duplicated(x, dx), Const(Q))
    return dx
end
eos_hvp(x, v, Q) = autodiff(Forward, eos_gradient, Duplicated, Duplicated(x, v), Const(Q))[1]

# The roots of the phi `name` in a function that merges `%a`, `%b` and `%c` with other objects.
const EOS_REFERENCE = LLVM.version() < v"17" ? "{} addrspace(10)*" : "ptr addrspace(10)"
function eos_roots(name)
    return LLVM.Context() do _
        mod = parse(
            LLVM.Module, """
            @ejl_jl_nothing = external addrspace(10) global {}
            @ejl_jl_emptytuple = external addrspace(10) global {}

            define void @f($EOS_REFERENCE %a, $EOS_REFERENCE %b, $EOS_REFERENCE %c, i1 %flag) {
            top:
              br i1 %flag, label %set, label %merge
            set:
              br label %merge
            merge:
              %first = phi $EOS_REFERENCE [ %a, %set ], [ @ejl_jl_nothing, %top ]
              %second = phi $EOS_REFERENCE [ %b, %set ], [ @ejl_jl_nothing, %top ]
              %tuple = phi $EOS_REFERENCE [ %c, %set ], [ @ejl_jl_emptytuple, %top ]
              %both = phi $EOS_REFERENCE [ %a, %set ], [ %b, %top ]
              %selected = select i1 %flag, $EOS_REFERENCE %first, $EOS_REFERENCE @ejl_jl_nothing
              ret void
            }
            """
        )
        try
            insts = [inst for bb in mod.functions["f"].blocks for inst in bb.instructions]
            cur = insts[findfirst(inst -> inst.name == name, insts)]
            roots = Compiler.ScopedValues.with(Compiler.ENZYME_CONTEXT => Enzyme.EnzymeContext(Base.get_world_counter())) do
                Compiler.storage_roots(cur)
            end
            return sort!([root.name for root in roots])
        finally
            LLVM.dispose(mod)
        end
    end
end

@testset "the repair is registered" begin
    @test Enzyme.has_dogfood_repair(:empty_object_storage)
end

@testset "Forward over Reverse of a product with $name" for (name, factor) in (
        "the Q of qr" => qr, "the Q of a pivoted qr" => A -> qr(A, ColumnNorm()),
        "the Q of lq" => A -> lq(copy(A')), "the Q of hessenberg" => A -> hessenberg(A * A'),
        "the Q of a symmetric hessenberg" => A -> hessenberg(Symmetric(A * A')),
    )
    A = [sin(3i + j^2) for i in 1:6, j in 1:3]
    Q = factor(A).Q
    x = [cos(i) for i in 1:6]
    v = [sin(2i) for i in 1:6]
    M = Q * Matrix(1.0I, 6, 6)
    @test eos_hvp(x, v, Q) ≈ M' * (exp.(M * x) .* (M * v))
end

@testset "an object without bytes is no storage" begin
    @test eos_roots("first") == ["a", "first"]
    @test eos_roots("second") == ["b", "second"]
    @test eos_roots("tuple") == ["c", "tuple"]
    @test eos_roots("both") == ["a", "b", "both"]
    @test eos_roots("selected") == ["a", "first", "selected"]
end
