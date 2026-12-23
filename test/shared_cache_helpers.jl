using Enzyme, LLVM, Test

# A Reverse cache of Julia references whose size is known only at run time is filled with
# `nothing`, so that a collection finds a reference in every slot, and its type is looked up. Both
# are calls of functions that the derivative's caches share, not a copy per cache.

@noinline shared_helpers_work(x, i, c) = [c * x[i], x[i]^2, sin(x[i])]

function shared_helpers_two_loops(x, n)
    s = 0.0
    for i in 1:n
        v = shared_helpers_work(x, i, 0.5)
        v[1] = v[1] * v[2]
        s += v[1] * v[3]
    end
    for i in 1:n
        v = shared_helpers_work(x, i, 1.5)
        v[1] = v[1] * v[2]
        s += v[1] * v[3]
    end
    return s
end

shared_helpers_derivative(x) = 2 * (3 * x^2 * sin(x) + x^3 * cos(x))

function shared_helpers_gradient!(dx, x, n)
    autodiff(Reverse, shared_helpers_two_loops, Active, Duplicated(x, dx), Const(n))
    return nothing
end

function shared_helpers_fills(mod)
    return filter(f -> haskey(f.function_attributes, Enzyme.Compiler.ZERO_FILL_LAYOUT), collect(mod.functions))
end

@testset "caches share the functions that fill them and look up their type" begin
    Enzyme.Compiler.JuliaContext() do ctx
        _, mod = Enzyme.Compiler.reflect(
            shared_helpers_two_loops, Active, Tuple{Duplicated{Vector{Float64}}, Const{Int}};
            second_stage = false
        )
        fills = shared_helpers_fills(mod)
        calls = sum(length ∘ Enzyme.Compiler.calls_of, fills)
        @test !isempty(fills)
        @test allunique(f.function_attributes[Enzyme.Compiler.ZERO_FILL_LAYOUT].value for f in fills)
        @test calls >= 2 * length(fills)

        # Everything up to, but not including, GC lowering.
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm(), false)
        fills = shared_helpers_fills(mod)
        # No fill was deleted or inlined.
        @test sum(length ∘ Enzyme.Compiler.calls_of, fills) == calls
        for f in fills
            attributes = collect(f.function_attributes)
            # LLVM may delete a call that is `nounwind` and `willreturn` although the collector
            # reads what it writes.
            @test !haskey(f.function_attributes, :willreturn)
            for call in Enzyme.Compiler.calls_of(f)
                @test !haskey(call.function_attributes, :willreturn)
            end
            # A fill cannot collect, and GC lowering knows.
            @test Enzyme.Compiler.excludes_safepoint(attributes)
        end
        # Looking up the type can.
        tag = mod.functions["julia.enzyme.ntuple_type"]
        @test !isempty(tag.blocks)
        @test !isempty(Enzyme.Compiler.calls_of(tag))
        @test !Enzyme.Compiler.excludes_safepoint(collect(tag.function_attributes))
        for call in Enzyme.Compiler.calls_of(tag)
            @test !Enzyme.Compiler.excludes_safepoint(Enzyme.Compiler.callsite_function_attributes(call))
        end
    end
end

@testset "the slots a fill writes" begin
    Enzyme.Compiler.JuliaContext() do ctx
        dl = LLVM.DataLayout("e-m:e-p:64:64-i64:64-n8:16:32:64-S128")
        object = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
        double = LLVM.DoubleType()
        layout(T, stride) = Enzyme.Compiler.zero_fill_layout(dl, T, stride)
        @test layout(object, 8) == "8:0"
        # Only references: one slot at a time.
        @test layout(LLVM.StructType([object, LLVM.ArrayType(object, 2)]), 24) == "8:0"
        @test layout(LLVM.StructType([object, double]), 16) == "16:0"
        @test layout(LLVM.StructType([double, object, LLVM.Int8Type(), object]), 32) == "32:8,24"
    end
end

@testset "gradients through shared fills, n = $n" for n in (0, 1, 7, 20)
    x = [0.1 + 0.05i for i in 1:20]
    expected = [i <= n ? shared_helpers_derivative(x[i]) : 0.0 for i in 1:20]
    dx = zero(x)
    shared_helpers_gradient!(dx, x, n)
    @test dx ≈ expected

    # Forward over Reverse differentiates the fills themselves.
    v = [cos(i) for i in 1:20]
    h = 1.0e-6
    dx = zero(x)
    ddx = zero(x)
    autodiff(Forward, shared_helpers_gradient!, Const, Duplicated(dx, ddx), Duplicated(x, v), Const(n))
    @test dx ≈ expected
    second = [i <= n ? (shared_helpers_derivative(x[i] + h) - shared_helpers_derivative(x[i] - h)) / 2h : 0.0 for i in 1:20]
    @test ddx ≈ second .* v rtol = 1.0e-7
end
