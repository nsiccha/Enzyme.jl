using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# The code tests whether an object is a `Matrix`, and hands it to a function that takes one if so. The objects that it can
# be are merged in several steps, so that the `Diagonal` is the only new object that a PHI merges itself.
@noinline tm_dense(E::Matrix, x) = (
    s = 0.0; for j in axes(E, 2), i in axes(E, 1)
        s += 3.0 * E[i, j] * x[j]
    end; s
)
tm_either(E::Matrix, x) = tm_dense(E, x)
tm_either(E::Diagonal, x) = (
    s = 0.0; for j in eachindex(E.diag)
        s += 19.0 * E.diag[j] * x[j]
    end; s
)

const TM_SEEN = Ref(0)
@noinline tm_note(n) = (TM_SEEN[] += n; nothing)
@noinline tm_fresh(u, c) = c .* (u * u')

# For Julia, `E` is a `Diagonal` or a `Matrix`. LLVM finds that `n & 0` is 0, so that it is a `Diagonal`, and the call for a
# `Matrix` never runs.
tm_only(u, x, n) = tm_either(Diagonal(u) .+ Float64(n & 0), x)
# The same if `x[1]` is zero, and a `Matrix` if not.
function tm_new(u, x, n)
    if iszero(x[1])
        E = Diagonal(u) .+ Float64(n & 0)
        tm_note(1)
    else
        M = x[2] > 3 ? tm_fresh(u, 2.0) : tm_fresh(u, 5.0)
        tm_note(1)
        E = M
    end
    return tm_either(E, x)
end
# The matrices are read from an array.
function tm_read(u, x, n, h)
    if iszero(x[1])
        E = Diagonal(u) .+ Float64(n & 0)
        tm_note(1)
    else
        M = h[n]
        tm_note(1)
        E = M
    end
    return tm_either(E, x)
end
tm_read(u, x, n) = tm_read(u, x, n, [u * u', 2.0 .* (u * u')])
function tm_loop(u, x, n)
    s = 0.0
    for t in x
        s += tm_new(u, [t, 4.0], n)
    end
    return s
end

tm_u() = [1.0, 2.0]
function tm_gradient(::Val{:reverse}, f, x)
    du = zeros(2)
    autodiff(Reverse, Const(f), Active, Duplicated(tm_u(), du), Const(x), Const(1))
    return du
end
function tm_gradient(::Val{:thunk}, f, x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}, Const{typeof(x)}, Const{Int},
    )
    du = zeros(2)
    u = Duplicated(tm_u(), du)
    tape = forward(Const(f), u, Const(x), Const(1))[1]
    reverse(Const(f), u, Const(x), Const(1), 1.0, tape)
    return du
end
tm_gradient(::Val{:forward}, f, x) =
    [autodiff(Forward, Const(f), Duplicated(tm_u(), Float64.(1:2 .== i)), Const(x), Const(1))[1] for i in 1:2]

@testset "a tested object of two types passed on as one" begin
    @testset "$f $x $mode" for (f, x, right) in (
                (tm_only, [3.0, 4.0], [57.0, 76.0]),
                (tm_new, [0.0, 4.0], [0.0, 76.0]), (tm_new, [1.0, 4.0], [72.0, 126.0]), (tm_new, [1.0, 2.0], [120.0, 165.0]),
                (tm_read, [0.0, 4.0], [0.0, 76.0]), (tm_read, [1.0, 4.0], [36.0, 63.0]),
                (tm_loop, [0.0, 4.0], [144.0, 220.0]), (tm_loop, [1.0, 2.0], [168.0, 258.0]),
            ), mode in (:reverse, :thunk, :forward)
        @test tm_gradient(Val(mode), f, x) ≈ right
    end
end

# `@jl_nothing`, `@jl_true`, `%unknown` and a second merge meet in `%object`, whose type is tested. `%again` merges what the
# branches pass on.
function tm_fixture()
    typed = LLVM.supports_typed_pointers(LLVM.context())
    tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    derived = typed ? "{} addrspace(11)*" : "ptr addrspace(11)"
    return parse(
        LLVM.Module, """
        @jl_nothing = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @jl_false = external addrspace(10) global {}
        @jl_bool_type = external addrspace(10) global {}
        declare $tracked @julia.typeof($tracked)
        declare void @take($tracked)
        declare void @look($derived)
        define $tracked @test($tracked %unknown, i64 %which, i1 %c) {
        entry:
            switch i64 %which, label %a [ i64 1, label %b i64 2, label %d ]
        a:
            br label %merge
        b:
            %flags = select i1 %c, $tracked @jl_true, $tracked @jl_false
            br label %merge
        d:
            br label %merge
        merge:
            %object = phi $tracked [ @jl_nothing, %a ], [ %flags, %b ], [ %unknown, %d ]
            call void @take($tracked %object)
            %tag = call $tracked @julia.typeof($tracked %object)
            %is = icmp eq $tracked %tag, @jl_bool_type
            br i1 %is, label %yes, label %no
        yes:
            call void @take($tracked %object)
            %cast = addrspacecast $tracked %object to $derived
            call void @look($derived %cast)
            br label %join
        no:
            call void @take($tracked %object)
            br label %join
        join:
            %again = phi $tracked [ %object, %yes ], [ %object, %no ]
            call void @take($tracked %object)
            ret $tracked %again
        }
        """
    )
end

@testset "each reader gets the objects that the test leaves" begin
    LLVM.Context() do _
        mod = tm_fixture()
        # The calls in both branches and both inputs of `%again`.
        @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == 4
        LLVM.verify(mod)
        insts = Dict(inst.name => inst for bb in mod.functions["test"].blocks for inst in bb.instructions if !isempty(inst.name))
        blocks = Dict(bb.name => bb for bb in mod.functions["test"].blocks)
        object = insts["object"]
        taken(name) = only(
            inst.operands[1] for inst in blocks[name].instructions if
                inst isa LLVM.CallInst && inst.called_operand.name == "take"
        )
        inputs(phi) = [value isa LLVM.Constant && LLVM.isnull(value) ? nothing : value for (value, _) in phi.incoming]
        # Outside of the branches, and for a cast, nothing changes.
        @test taken("merge") == object && taken("join") == object
        @test insts["cast"].operands[1] == object
        @test inputs(taken("yes")) == [nothing, insts["flags"], mod.functions["test"].parameters[1]]
        @test inputs(taken("no")) == [mod.globals["jl_nothing"], nothing, mod.functions["test"].parameters[1]]
        # One PHI per set of objects.
        @test [value for (value, _) in insts["again"].incoming] == [taken("yes"), taken("no")]
        # There is nothing left to do.
        @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == 0
    end
end
