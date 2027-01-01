using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# A function that returns a union of a number and types without data, such as the `_foldl_impl`
# behind `sum` over a generator, returns the number in a slot of its caller and no box. The caller
# still tests for a box and selects between the two. Activity analysis takes the box for any object
# that exists there, so next to a struct with an active number it was active while the slot, which
# holds a sum of constant data, was constant: Reverse and Forward raised
# `EnzymeRuntimeActivityError` ("Mismatched activity for: ... select ...").

struct UBScales{A, B}
    alpha::A
    beta::B
end
@inline (s::UBScales)(x, y) = x * s.alpha + y * s.beta

function ub_product!(C, A, B, scale)
    for I in CartesianIndices(C)
        col = Base.tail(Tuple(I))
        C[I] = scale(sum(A[I[1], k] * B[k, col...] for k in axes(A, 2)), C[I])
    end
    return C
end

# A different weight for each entry, so that a derivative in the wrong place shows.
ub_weigh(D) = sum(i * d for (i, d) in enumerate(D))
ub_own(C, A, B, α, β) = ub_weigh(ub_product!(copy(C), A, B, UBScales(α, β)))
ub_mul(C, A, B, α, β) = ub_weigh(mul!(copy(C), A, B, α, β))

@noinline ub_inner(A, B, i, j) = sum(A[i, k] * B[k, j] for k in axes(A, 2))
ub_call(C, A, B, α, β) = (s = UBScales(α, β); s(ub_inner(A, B, 1, 1), C[1]))

# Returns a number or `nothing`, in a slot too.
@noinline ub_positive(x, i) = x[i] > 0 ? x[i]^2 : nothing
function ub_something(x, scales)
    total = 0.0
    for i in eachindex(x)
        total += scales[](something(ub_positive(x, i), 0.5), 1.0)
    end
    return total
end

# The box is a real one: the callee does not know the type of what it returns.
@noinline ub_boxed(r) = r[]::Union{Nothing, Float64, Vector{Float64}}
ub_through_box(r, α) = α * (v = ub_boxed(r); v isa Float64 ? v : 0.0)

ub_matrix(T, n) = T === SymTridiagonal ? SymTridiagonal(collect(2.0:(n + 1)), collect(1.0:(n - 1))) :
    T === Bidiagonal ? Bidiagonal(collect(2.0:(n + 1)), collect(1.0:(n - 1)), :U) :
    Tridiagonal(collect(1.0:(n - 1)), collect(2.0:(n + 1)), collect(3.0:(n + 1)))

@testset "Scales of a sum of constant data" begin
    @testset "$T, $n rows, scales $α and $β, $f" for T in (Tridiagonal, SymTridiagonal, Bidiagonal),
            n in (2, 3, 5), (α, β) in ((1.5, 2.5), (1.0, 0.0), (0.0, 1.0)), f in (ub_own, ub_mul)
        A = ub_matrix(T, n)
        B, C = reshape(collect(1.0:(3n)), n, 3), reshape(collect(3.0:(3n + 2)), n, 3)
        dα, dβ = ub_weigh(Matrix(A) * B), ub_weigh(C)
        grads = autodiff(Reverse, f, Active, Const(C), Const(A), Const(B), Active(α), Active(β))[1]
        @test grads[4] ≈ dα
        @test grads[5] ≈ dβ
        @test autodiff(Forward, f, Const(C), Const(A), Const(B), Duplicated(α, 1.0), Const(β))[1] ≈ dα
        @test autodiff(Forward, f, Const(C), Const(A), Const(B), Const(α), Duplicated(β, 1.0))[1] ≈ dβ
        batch = autodiff(
            Forward, f, Const(C), Const(A), Const(B),
            BatchDuplicated(α, (1.0, 0.0)), BatchDuplicated(β, (0.0, 2.0)),
        )[1]
        @test collect(batch) ≈ [dα, 2dβ]
    end
end

@testset "The data of the sum has a derivative too" begin
    A = ub_matrix(Tridiagonal, 3)
    B, C = reshape(collect(1.0:9.0), 3, 3), reshape(collect(3.0:11.0), 3, 3)
    W = reshape(collect(1.0:9.0), 3, 3)
    for f in (ub_own, ub_mul)
        dA, dB = Enzyme.make_zero(A), zero(B)
        grads = autodiff(Reverse, f, Active, Const(C), Duplicated(A, dA), Duplicated(B, dB), Active(1.5), Active(2.5))[1]
        @test grads[4] ≈ ub_weigh(Matrix(A) * B)
        @test grads[5] ≈ ub_weigh(C)
        @test dB ≈ 1.5 * Matrix(A)' * W
        full = 1.5 * W * B'
        @test dA.d ≈ diag(full) && dA.du ≈ diag(full, 1) && dA.dl ≈ diag(full, -1)
    end
end

@testset "Other calls that return a union" begin
    A, B, C = ub_matrix(Tridiagonal, 3), reshape(collect(1.0:9.0), 3, 3), ones(3, 3)
    grads = autodiff(Reverse, ub_call, Active, Const(C), Const(A), Const(B), Active(1.5), Active(2.5))[1]
    @test grads[4] ≈ (Matrix(A) * B)[1, 1]
    @test grads[5] ≈ 1.0

    x = [1.0, -2.0, 3.0]
    scales, dscales = Ref(UBScales(1.5, 2.5)), Ref(UBScales(0.0, 0.0))
    autodiff(Reverse, ub_something, Active, Const(x), Duplicated(scales, dscales))
    @test dscales[].alpha ≈ 1.0 + 0.5 + 9.0
    @test dscales[].beta ≈ 3.0
    dx, dscales = zero(x), Ref(UBScales(0.0, 0.0))
    autodiff(Reverse, ub_something, Active, Duplicated(x, dx), Duplicated(scales, dscales))
    @test dx ≈ 1.5 .* [2.0, 0.0, 6.0]
    @test dscales[].alpha ≈ 10.5

    # A callee that does return a box keeps the test for it.
    r = Ref{Any}(3.0)
    @test ub_through_box(r, 2.0) == 6.0
    @test autodiff(Forward, ub_through_box, Const(r), Duplicated(2.0, 1.0))[1] ≈ 3.0
    @test ub_through_box(Ref{Any}([1.0]), 2.0) == 0.0
end

ub_pointer(ctx, T) = LLVM.supports_typed_pointers(ctx) ? "$T*" : "ptr"

# The caller of a function that returns a number in a slot with index 2, or as `last` says. With
# `tested`, the caller first branches on index 1, as `sum` does for an empty collection: the pass
# for selects, which runs first, then decides the test for a box by itself.
function ub_selects_left(last; tested = false)
    return LLVM.Context() do ctx
        box, words, double = (ub_pointer(ctx, T) for T in ("i8", "i64", "double"))
        slot = "$words \"enzymejl_sret_union_bytes\"=\"8\""
        mod = parse(
            LLVM.Module, """
            @object = external global i8
            define internal { $box, i8 } @returned($slot %slot, double %x) {
            entry:
                %positive = fcmp ogt double %x, 0.0
                br i1 %positive, label %number, label %other
            number:
                %payload = bitcast $words %slot to $double
                store double %x, $double %payload
                ret { $box, i8 } { $box null, i8 2 }
            other:
                ret { $box, i8 } { $box $(last[1]), i8 $(last[2]) }
            }
            define double @test(double %x) {
            entry:
                %slot = alloca i64
                %union = call { $box, i8 } @returned($slot %slot, double %x)
                %box = extractvalue { $box, i8 } %union, 0
                %tag = extractvalue { $box, i8 } %union, 1
                $(tested ? "%none = icmp eq i8 %tag, 1" : "")
                $(tested ? "br i1 %none, label %empty, label %read" : "br label %read")
            empty:
                ret double 0.0
            read:
                %boxed = icmp slt i8 %tag, 0
                %own = bitcast $words %slot to $box
                %either = select i1 %boxed, $box %box, $box %own
                %at = bitcast $box %either to $double
                %number = load double, $double %at
                ret double %number
            }
            """
        )
        Enzyme.Compiler.simplify_conditioned_selects!(mod)
        Enzyme.Compiler.split_union_payload_slots!(mod, Enzyme.Compiler.EnzymeContext(Base.get_world_counter()))
        LLVM.verify(mod)
        return count(inst -> inst isa LLVM.SelectInst, inst for bb in mod.functions["test"].blocks for inst in bb.instructions)
    end
end

@testset "The test for a box goes only if no return has one" begin
    for tested in (false, true)
        @test ub_selects_left(("null", "1"); tested) == 0
        @test ub_selects_left(("@object", "-126"); tested) == 1
        @test ub_selects_left(("null", "undef"); tested) == 1
    end
end
