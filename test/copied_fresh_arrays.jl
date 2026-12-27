using Enzyme, Test
using Enzyme.Compiler: GPUCompiler, LLVM

# `copy(a)` of an array the function has just computed. From Julia 1.12 on it allocates a
# `Memory` and copies with one `memmove`. For length 0 both sides are the empty `Memory`
# instead of an allocation, so LLVM merges the data pointer of each fresh `Memory` with the
# one it loads from the empty `Memory`, whose address is a constant. Enzyme did not look
# through that constant address, so the load had no type, neither had the merged pointers, and
# Reverse raised `EnzymeNoTypeError` ("Cannot deduce type of copy") for every length.
copied_double(q) = sum(copy(2 .* q))
copied_sines(q) = sum(abs2, copy(sin.(q)))
copied_map(q) = sum(copy(map(sin, q)))
copied_twice(q) = sum(abs2, copy(copy(2 .* q)))
copied_complex(q) = sum(abs2, copy(complex.(q, 2 .* q)))

struct CopiedPair{T}
    a::T
    b::T
end
pair_products(ps) = sum(p -> p.a * p.b, ps)
copied_pairs(q) = pair_products(copy(map(x -> CopiedPair(x, 3x), q)))

function copied_into!(r, q)
    r .= copy(2 .* q)
    return nothing
end

function reverse_gradient(f, q; mode = Reverse)
    g = zero(q)
    autodiff(mode, Const(f), Active, Duplicated(copy(q), g))
    return g
end

@testset "Copy of a freshly computed array" begin
    @testset "$T, size $dims" for T in (Float32, Float64), dims in ((0,), (1,), (2,), (100,), (2, 3), (0, 2))
        q = reshape(T[i / (prod(dims) + 1) for i in 1:prod(dims)], dims)
        @test reverse_gradient(copied_double, q) == fill(T(2), dims)
        @test reverse_gradient(copied_sines, q) ≈ sin.(2 .* q)
        @test reverse_gradient(copied_map, q) ≈ cos.(q)
        @test reverse_gradient(copied_twice, q) ≈ 8 .* q
    end

    q = [0.3, 0.7]
    @test reverse_gradient(copied_double, q; mode = set_runtime_activity(Reverse)) == [2.0, 2.0]
    @test reverse_gradient(copied_complex, q) ≈ 10 .* q
    @test reverse_gradient(copied_pairs, q) ≈ 6 .* q
    @test autodiff(ReverseWithPrimal, Const(copied_sines), Active, Duplicated(copy(q), zero(q)))[2] ≈ copied_sines(q)
    @test autodiff(Forward, Const(copied_sines), Duplicated(copy(q), [1.0, 0.0]))[1] ≈ sin(0.6)

    dq = (zeros(2), zeros(2))
    autodiff(
        Reverse, Const(copied_into!), Const,
        BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), BatchDuplicated(copy(q), dq)
    )
    @test dq == ([2.0, 0.0], [0.0, 2.0])
end

# The lookup by itself: the data pointer read from the empty `Memory` that a global names.
@static if VERSION >= v"1.11-"
    @testset "Type of a load from a constant address" begin
        LLVM.Context(; opaque_pointers = true) do ctx
            mod = parse(
                LLVM.Module, """
                target datalayout = "e-p:$(Sys.WORD_SIZE):$(Sys.WORD_SIZE)"
                @ejl_empty = external addrspace(10) global {}
                define ptr @data() {
                  %data = load ptr, ptr addrspace(11) getelementptr inbounds (i8, ptr addrspace(11) addrspacecast (ptr addrspace(10) @ejl_empty to ptr addrspace(11)), i$(Sys.WORD_SIZE) $(sizeof(Int)))
                  ret ptr %data
                }
                """
            )
            enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
            enzyme_ctx.inserted_values["empty"] = Memory{Float64}.instance
            data = first(first(mod.functions["data"].blocks).instructions)
            @test Enzyme.Compiler.abs_typeof(data, enzyme_ctx) ==
                (true, Ptr{Float64}, GPUCompiler.BITS_VALUE)
            LLVM.dispose(mod)
        end
    end
end
