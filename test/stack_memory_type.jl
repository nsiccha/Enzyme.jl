using Enzyme, Test
import GPUCompiler

const LLVM = Enzyme.Compiler.LLVM

# Julia 1.12 and later allocate a `Memory` of a small constant length as one object, its
# elements inline after the header. When it does not escape, Julia's AllocOpt moves it to
# the stack, as an untyped `[4 x i64]` alloca for two `Float64`s, and zeroes the elements
# with a `memset`. Enzyme records the type of every allocation before optimization
# (`enzymejl_gc_alloc_rt`), and the alloca gets it from the allocation, except on Julia
# 1.12.0–1.12.4 and 1.13.0–1.13.1, whose AllocOpt drops the allocation's metadata. The type
# of a `GenericMemory` describes only the header, so the elements were typed only through
# the data pointer stored in the header, and on Julia 1.13.3 the optimizer removes that
# store, as every read takes the elements' address directly. Either way, when nothing else
# typed the elements, as here, where they are read at a run-time index, static Reverse
# raised EnzymeNoTypeError ("Cannot deduce type of memset"), as it did for ReactiveKernels'
# nested event likelihoods on Julia 1.13.1.
function stack_memory_loop(x::Vector{Float64}, idx::Vector{Int}, m::Int)
    acc = 0.0
    @inbounds for g in eachindex(x, idx)
        buf = Memory{Float64}(undef, 2)
        buf[1] = 0.0
        buf[2] = 0.0
        buf[idx[g]] = x[g]
        for k in 1:m
            acc += buf[k] * x[g]
        end
    end
    return acc
end

# The sum of `x[g]^2` over the `g` whose element is among the first `m` that are read.
stack_memory_gradient(x, idx, m) = [idx[g] <= m ? 2 * x[g] : 0.0 for g in eachindex(x)]

# The types of the allocas and of the allocations left in the entry function of `f` after
# Enzyme's optimizer, as `abs_typeof` reports them (`nothing` for an unknown type).
function stack_memory_types(f, tt)
    world = Base.get_world_counter()
    mi = Enzyme.Compiler.my_methodinstance(Reverse, typeof(f), tt, world)
    config = GPUCompiler.CompilerConfig(
        Enzyme.Compiler.DefaultCompilerTarget(),
        Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ReverseModeCombined);
        kernel = false, libraries = true, toplevel = false, optimize = false,
        cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc,
    )
    job = GPUCompiler.CompilerJob(mi, config, world)
    return GPUCompiler.JuliaContext() do _
        GPUCompiler.prepare_job!(job)
        mod, meta = GPUCompiler.emit_llvm(job)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        Enzyme.Compiler.record_julia_values!(enzyme_ctx, job, meta)
        Enzyme.Compiler.prepare_llvm(GPUCompiler.get_interpreter(job), mod, job, meta, enzyme_ctx)
        Enzyme.Compiler.optimize!(mod, Enzyme.Compiler.JIT.get_tm(), enzyme_ctx)
        slots = Any[]
        allocations = Any[]
        for bb in LLVM.blocks(meta.entry), inst in LLVM.instructions(bb)
            if inst isa LLVM.AllocaInst
                legal, T, _ = Enzyme.Compiler.abs_typeof(inst, enzyme_ctx)
                push!(slots, legal ? T : nothing)
            elseif inst isa LLVM.CallInst &&
                    Enzyme.Compiler.called_function_name(inst) in ("julia.gc_alloc_obj", "julia.gc_alloc_memory")
                legal, T, _ = Enzyme.Compiler.abs_typeof(inst, enzyme_ctx)
                push!(allocations, legal ? T : nothing)
            end
        end
        (slots, allocations)
    end
end

@static if VERSION >= v"1.12-"
    @testset "a Memory keeps its type when AllocOpt moves it to the stack" begin
        slots, allocations = stack_memory_types(stack_memory_loop, Tuple{Vector{Float64}, Vector{Int}, Int})
        # Julia 1.13 moves this Memory to the stack in Enzyme's pipeline; Julia 1.12.7
        # keeps it on the heap, where the allocation itself carries the type.
        @static if v"1.13-" <= VERSION < v"1.14-"
            @test !(Memory{Float64} in allocations)
        end
        @test (Memory{Float64} in allocations) || (Memory{Float64} in slots)
    end
end

@static if VERSION >= v"1.11-"
    # The type tree of what an allocation of `nbytes` bytes of the `GenericMemory` type `MT`
    # holds, as a string.
    function memory_tree(MT, nbytes)
        dl = string(LLVM.DataLayout(LLVM.JITTargetMachine()))
        world = Base.get_world_counter()
        return LLVM.Context() do ctx
            tt = copy(Enzyme.typetree_in_world(world, MT, ctx, dl, Enzyme.TypeTreeTable()))
            Enzyme.inline_memory_elements!(tt, world, MT, nbytes, ctx, dl, Enzyme.TypeTreeTable())
            string(tt)
        end
    end

    @testset "the type of a Memory allocation includes its inline elements" begin
        header = join(("[$i]:Integer" for i in 0:7), ", ")
        # Two `Float64` after the 16-byte header.
        @test memory_tree(Memory{Float64}, 32) ==
            "{$header, [8]:Pointer, [8,-1]:Float@double, [16]:Float@double, [24]:Float@double}"
        # Only the header: the elements lie elsewhere.
        @test memory_tree(Memory{Float64}, 16) == "{$header, [8]:Pointer, [8,-1]:Float@double}"
        # Each element laid out by its fields.
        @test occursin("[16]:Float@float, [20]:Integer", memory_tree(Memory{Tuple{Float32, Int32}}, 40))
        @test occursin("[32]:Float@float, [36]:Integer", memory_tree(Memory{Tuple{Float32, Int32}}, 40))
        # Elements of a union (with their type tags after them) or boxed are left out.
        @test memory_tree(Memory{Union{Nothing, Float64}}, 48) == "{$header, [8]:Pointer}"
        @test !occursin("[16]", memory_tree(Memory{Vector{Float64}}, 32))
    end

    @testset "Reverse through a Memory read at a run-time index" begin
        x = [0.5, -1.25, 2.0, 0.75]
        for idx in ([1, 2, 1, 2], [2, 2, 1, 1]), m in (1, 2)
            dx = zero(x)
            autodiff(Reverse, stack_memory_loop, Active, Duplicated(x, dx), Const(idx), Const(m))
            @test dx == stack_memory_gradient(x, idx, m)
        end
    end
end
