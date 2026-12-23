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

# A loop whose trip count is known only when it ends: its cache grows as the loop runs, and
# libEnzyme takes the call that fills a cache for the part that is new.
function shared_helpers_growing_loop(x, limit)
    s = 0.0
    i = 0
    while true
        i += 1
        v = shared_helpers_work(x, i, 0.5)
        v[1] = v[1] * v[2]
        s += v[1] * v[3]
        s > limit && break
        i == length(x) && break
    end
    return s
end

# What the first argument of a fill points into, and whether it points past its start.
function shared_helpers_filled(ptr)
    inside = false
    while ptr isa LLVM.BitCastInst || ptr isa LLVM.AddrSpaceCastInst || ptr isa LLVM.GetElementPtrInst
        inside |= ptr isa LLVM.GetElementPtrInst
        ptr = LLVM.operands(ptr)[1]
    end
    return ptr, inside
end

# The number of iterations of `shared_helpers_growing_loop`.
function shared_helpers_growing_trips(x, limit)
    s = 0.0
    for i in eachindex(x)
        s += 0.5 * x[i]^3 * sin(x[i])
        (s > limit || i == length(x)) && return i
    end
    return 0
end

@testset "a cache that grows is filled by a call of a shared function" begin
    Enzyme.Compiler.JuliaContext() do ctx
        _, mod = Enzyme.Compiler.reflect(
            shared_helpers_growing_loop, Active, Tuple{Duplicated{Vector{Float64}}, Const{Float64}};
            second_stage = false
        )
        fills = shared_helpers_fills(mod)
        @test !isempty(fills)
        for f in fills
            # The parameters of `memset`: libEnzyme sets the first and the third operand of the
            # call that fills the new part. With two parameters the third operand is the function,
            # and the module does not verify.
            parameters = LLVM.parameters(f.function_type)
            @test length(parameters) == 3
            @test parameters[2] == LLVM.Int8Type()
            @test !isempty(Enzyme.Compiler.calls_of(f))
        end
        LLVM.verify(mod)

        # The fill of the new part takes a pointer into the larger cache. The pool of caches
        # (`tracked_tape_pool`) gives that cache all the same: a warm gradient allocates none.
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm(), false)
        grown = 0
        for f in shared_helpers_fills(mod), call in Enzyme.Compiler.calls_of(f)
            cache, inside = shared_helpers_filled(call.arguments[1])
            inside || continue
            grown += 1
            @test cache isa LLVM.CallInst
            @test LLVM.name(cache.called_operand) == Enzyme.Compiler.TRACKED_TAPE_TAKE
        end
        @test grown >= 1
    end
end

@testset "gradients through a cache that grows, $trips iterations" for trips in (1, 2, 3, 5, 9, 17, 40)
    x = [0.6 + 0.01i for i in 1:40]
    partial = cumsum(0.5 .* x .^ 3 .* sin.(x))
    limit = trips == 40 ? Inf : (partial[trips] + (trips == 1 ? 0.0 : partial[trips - 1])) / 2
    @test shared_helpers_growing_trips(x, limit) == trips
    dx = zero(x)
    autodiff(Reverse, shared_helpers_growing_loop, Active, Duplicated(x, dx), Const(limit))
    # One loop with the factor 0.5, where `shared_helpers_two_loops` has 0.5 and 1.5.
    @test dx ≈ [i <= trips ? shared_helpers_derivative(x[i]) / 4 : 0.0 for i in 1:40]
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

# How many slots the function `f` writes.
shared_helpers_stores(f) = count(inst -> inst isa LLVM.StoreInst, [inst for bb in LLVM.blocks(f) for inst in LLVM.instructions(bb)])

@testset "LLVM can unroll the loop of a fill, layout $layout" for layout in ("8:0", "32:8,24")
    # The loop counts elements, so LLVM can compute its trip count and write eight elements per
    # iteration, as it does where the loop stands in the derivative itself. From a byte offset that
    # is compared for equality with the size it could not, and a fill took 4 instead of 1.4
    # instructions for each element: a warm gradient of loops that keep an array for each of 20
    # or more iterations executed 1.1% more instructions.
    Enzyme.Compiler.JuliaContext() do ctx
        mod = LLVM.Module("fill")
        object = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
        f = Enzyme.Compiler.zero_fill_function!(mod, layout, object, LLVM.Int64Type())
        slots = length(split(split(layout, ':')[2], ','))
        @test shared_helpers_stores(f) == slots
        LLVM.run!(LLVM.LoopUnrollPass(; opt_level = 2, partial = true, runtime = true), mod)
        LLVM.verify(mod)
        @test shared_helpers_stores(f) >= 8 * slots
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

# The number of iterations is known only at the end, so the cache of the vectors grows while the
# loop runs, and libEnzyme rewrites the arguments of the call that fills it.
function shared_helpers_grown(x, stop)
    result = 0.0
    s = x[1]
    while s < stop
        v = [s, x[2] * s]
        s = v[1] * 1.25 + 0.01 * v[2]
        result += sin(v[2]) * v[1]
    end
    return result
end

# Each iteration calls a function of unknown type.
const SHARED_HELPERS_FUNCTIONS = Any[x -> x * x, sin, x -> 3x + 1]
function shared_helpers_dynamic(x)
    result = 0.0
    for f in SHARED_HELPERS_FUNCTIONS
        result += f(x[1])::Float64
    end
    return result
end

@testset "gradients through a cache that grows, stop = $stop" for stop in (0.2, 0.32, 4.0, 2.0e5)
    x = [0.3, 0.7]
    expected = map(1:2) do i
        only(autodiff(Forward, shared_helpers_grown, Duplicated(x, [Float64(i == j) for j in 1:2]), Const(stop)))
    end
    for _ in 1:3
        dx = zero(x)
        autodiff(Reverse, shared_helpers_grown, Active, Duplicated(x, dx), Const(stop))
        @test dx ≈ expected
        GC.gc()
    end
end

@testset "calls of unknown type in a loop, $mode" for mode in (Reverse, set_runtime_activity(Reverse))
    x = [0.3, 0.7]
    dx = zero(x)
    autodiff(mode, shared_helpers_dynamic, Active, Duplicated(x, dx))
    @test dx ≈ [2 * 0.3 + cos(0.3) + 3, 0.0]
end
