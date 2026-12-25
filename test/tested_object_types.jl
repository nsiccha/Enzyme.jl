using Enzyme, Test
using Enzyme.Compiler: LLVM

# A function that picks one of two containers, and has the array in an abstract field. Only the check of the
# array's type tells what is loaded from it.
struct TOTVector
    a::AbstractVector
    n::Int
end
struct TOTMatrix
    a::AbstractMatrix
    n::Int
end
const TOT_FIRST = Ref(1)

function tot_last(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTVector(fill(0.5, 3), 2))
    W = c[2].a::Vector{Float64}
    return W[length(W)] * x[1]
end
function tot_last_two(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTVector(fill(0.5, 3), 2))
    W = c[2].a::Vector{Float64}
    s = 0.0
    for i in 1:2
        s += W[length(W) - i + 1] * x[i]
    end
    return s
end
function tot_sum_and_last(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTVector(fill(0.5, 3), 2))
    W = c[2].a::Vector{Float64}
    s = 0.0
    for v in W
        s += v * x[2]
    end
    return s + W[length(W)] * x[1]
end
function tot_corner(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTMatrix(fill(0.5, 2, 3), 2))
    W = c[2].a::Matrix{Float64}
    return W[size(W, 1), size(W, 2)] * x[1]
end
function tot_either(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTVector(fill(0.5, 3), 2))
    W = c[2].a
    return W isa Vector{Float64} ? W[length(W)] * x[1] : x[2]
end
function tot_two_types(p, x)
    c = TOT_FIRST[] >= 0 ? p : (1, TOTVector(Float32[0.5], 2))
    W = c[2].a
    W isa Vector{Float64} && return W[length(W)] * x[1]
    W isa Vector{Float32} && return W[length(W)] * x[2]
    return 0.0
end

tot_x() = [2.0, 1.0]
function tot_gradient(::Val{:reverse}, f, p)
    dx = zeros(2)
    autodiff(Reverse, Const(f), Active, Const(p), Duplicated(tot_x(), dx))
    return dx
end
function tot_gradient(::Val{:thunk}, f, p)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Const{typeof(p)}, Duplicated{Vector{Float64}},
    )
    dx = zeros(2)
    x = Duplicated(tot_x(), dx)
    tape = forward(Const(f), Const(p), x)[1]
    reverse(Const(f), Const(p), x, 1.0, tape)
    return dx
end
tot_gradient(::Val{:forward}, f, p) =
    [autodiff(Forward, Const(f), Const(p), Duplicated(tot_x(), Float64.(1:2 .== i)))[1] for i in 1:2]

tot_vector() = (1, TOTVector([1.0, 2.0, 3.0], 2))
tot_floats() = (1, TOTVector(Float32[1, 2], 2))
tot_matrix() = (1, TOTMatrix([1.0 2.0 3.0; 4.0 5.0 6.0], 2))

@testset "size of an array whose type only a check tells" begin
    @testset "$f $mode" for (f, p, right) in (
                (tot_last, tot_vector(), [3.0, 0.0]), (tot_last_two, tot_vector(), [3.0, 2.0]),
                (tot_sum_and_last, tot_vector(), [3.0, 6.0]), (tot_corner, tot_matrix(), [6.0, 0.0]),
                (tot_either, tot_vector(), [3.0, 0.0]), (tot_two_types, tot_vector(), [3.0, 0.0]),
                (tot_two_types, tot_floats(), [0.0, 2.0]),
            ), mode in (:reverse, :thunk, :forward)
        @test tot_gradient(Val(mode), f, p) ≈ right
    end
end

# `%before` runs before the test, `%passed` and `%later` only after it, `%failed` where it was not true and
# `%joined` in both cases.
function tot_fixture(predicate::String)
    tracked, derived = LLVM.supports_typed_pointers(LLVM.context()) ?
        ("{} addrspace(10)*", "{} addrspace(11)*") : ("ptr addrspace(10)", "ptr addrspace(11)")
    place = LLVM.supports_typed_pointers(LLVM.context()) ? "i64 addrspace(11)*" : "ptr addrspace(11)"
    load(name) = "%$name.d = addrspacecast $tracked %object to $place\n    %$name = load i64, $place %$name.d"
    return parse(
        LLVM.Module, """
        @jl_float64_type = external addrspace(10) global {}
        declare $tracked @julia.typeof($tracked)
        define void @test($tracked %object, i1 %again) {
        entry:
            $(load("before"))
            %tag = call $tracked @julia.typeof($tracked %object)
            %test = icmp $predicate $tracked %tag, @jl_float64_type
            br i1 %test, label %yes, label %no
        yes:
            $(load("passed"))
            br i1 %again, label %inner, label %join
        inner:
            $(load("later"))
            br label %join
        no:
            $(load("failed"))
            br label %join
        join:
            $(load("joined"))
            ret void
        }
        """
    )
end

@testset "a type check only tells the type after it ($predicate)" for predicate in ("eq", "ne")
    LLVM.Context() do _
        mod = tot_fixture(predicate)
        found = Dict{String, Any}()
        for bb in mod.functions["test"].blocks, inst in bb.instructions
            inst isa LLVM.LoadInst || continue
            found[inst.name] = Enzyme.Compiler.tested_type(mod.functions["test"].parameters[1], inst, nothing)
        end
        after = predicate == "eq" ? ("passed", "later") : ("failed",)
        for (name, T) in found
            @test T === (name in after ? Float64 : nothing)
        end
        @test length(found) == 5
    end
end
