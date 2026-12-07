using Enzyme, Test
import LLVM

# libEnzyme gives the loads and stores of its caches `!invariant.group`. For such a
# load, LLVM's MemoryDependenceAnalysis caches the dominating load or store of the same
# pointer in another block as the value the load equals. When GVN erases a load whose
# type is not a pointer, LLVM 15 through 23 keep it in that cache
# (llvm/llvm-project#219885, fixed by #219929 after LLVM 23 branched), and GVN later
# replaces another load with the erased one. The derivative then refers to freed
# memory: GVN, the verifier or InstCombine crash with SIGSEGV. A reverse derivative of
# an 80-statement broadcast chain (4035 tagged cache accesses in one function) crashed
# that way on Julia 1.13.1 in every run, and so did a plain 24-statement chain
# `m_k = m_{k-1} .+ q[k] .* xs[k]` (in SimplifyCFG). Which pass reads the freed load
# first, and whether the run crashes at all, depends on the heap, so these tests check
# the strip itself, not the crash.
#
# Before each GVN, Enzyme removes the tag from the loads of non-pointer types
# (`strip_nonpointer_load_invariant_groups!`). Loads of pointers and stores keep it.

const STRIPS = Enzyme.Compiler.MEMDEP_KEEPS_ERASED_INVARIANT_GROUP_DEFS

has_group(inst) = haskey(inst.metadata, LLVM.MD_invariant_group)

@testset "Only loads of non-pointer types lose their invariant group" begin
    # Typed-pointer syntax: LLVM 15 reads it as typed pointers, later LLVMs as `ptr`.
    ir = """
    define i64 @f(i64* %p, i8** %q, double* %d, <2 x i8*>* %v) {
    entry:
      %int = load i64, i64* %p, align 8, !invariant.group !0
      %pointer = load i8*, i8** %q, align 8, !invariant.group !0
      %float = load double, double* %d, align 8, !invariant.group !0
      %pointers = load <2 x i8*>, <2 x i8*>* %v, align 16, !invariant.group !0
      %untagged = load i64, i64* %p, align 8
      store i64 %int, i64* %p, align 8, !invariant.group !0
      ret i64 %int
    }

    !0 = !{}
    """
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        insts = Dict(LLVM.name(i) => i for i in LLVM.instructions(first(LLVM.blocks(f))))
        store = only(i for i in LLVM.instructions(first(LLVM.blocks(f))) if i isa LLVM.StoreInst)
        @test Enzyme.Compiler.strip_nonpointer_load_invariant_groups!(f) == STRIPS
        # A vector of pointers is not a pointer to LLVM's `removeInstruction` either.
        for nm in ("int", "float", "pointers")
            @test has_group(insts[nm]) == !STRIPS
        end
        @test has_group(insts["pointer"])
        @test !has_group(insts["untagged"])
        @test has_group(store)
        @test !Enzyme.Compiler.strip_nonpointer_load_invariant_groups!(f)
        LLVM.verify(mod)
    end
end

function gvn_cache_loop(x)
    s = 0.0
    @inbounds for i in 2:length(x)
        t = x[i] * x[i - 1]
        s += t > 0 ? sin(t) : t * t
    end
    return s
end

# Loads tagged `!invariant.group` in printed IR, by whether they load a pointer.
function tagged_loads(ir::AbstractString)
    nonpointer = pointer = 0
    for line in eachline(IOBuffer(ir))
        m = match(r"= load (?:atomic )?(?:volatile )?([^,]+),.*!invariant\.group", line)
        m === nothing && continue
        ty = strip(m.captures[1])
        if endswith(ty, "*") || startswith(ty, "ptr")
            pointer += 1
        else
            nonpointer += 1
        end
    end
    return (; nonpointer, pointer)
end

# The derivative's module before (`second_stage = false`) or after `post_optimize!`,
# metadata kept (`raw = true`).
derivative_ir(second_stage) = sprint() do io
    Enzyme.Compiler.enzyme_code_llvm(
        io, gvn_cache_loop, Active, Tuple{Duplicated{Vector{Float64}}};
        dump_module = true, second_stage, raw = true, debuginfo = :none
    )
end

@testset "A Reverse derivative's cache loads leave the post-AD pipeline untagged" begin
    # Julia 1.13.1: 10 tagged non-pointer loads before `post_optimize!`; after it none
    # with the strip, and 2 with the strip made a no-op.
    @test tagged_loads(derivative_ir(false)).nonpointer > 0
    after = tagged_loads(derivative_ir(true)).nonpointer
    STRIPS ? (@test after == 0) : (@test after > 0)
    x = [0.5, -1.0, 2.0, 0.25, 3.0]
    dx = zero(x)
    autodiff(Reverse, gvn_cache_loop, Active, Duplicated(x, dx))
    want = zero(x)
    for i in 2:length(x)
        t = x[i] * x[i - 1]
        g = t > 0 ? cos(t) : 2t
        want[i] += g * x[i - 1]
        want[i - 1] += g * x[i]
    end
    @test dx ≈ want
end

@testset "The reduced crash input passes through Enzyme's GVN" begin
    # `gvn_erased_invariant_group_load.ll` is the 80-statement chain's derivative, reduced
    # by llvm-reduce to a function GVN alone crashes on (value names stripped). Inside
    # Julia, GVN without the strip died with SIGSEGV in 3 of 3 processes on Julia 1.13.1
    # and in 1 of 1 on 1.12.7; `add_gvn!` passed every time.
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, read(joinpath(@__DIR__, "gvn_erased_invariant_group_load.ll"), String))
        @test tagged_loads(string(mod)).nonpointer > 0
        LLVM.@dispose pb = LLVM.PassBuilder(; verify_each = true) begin
            LLVM.register!(pb, Enzyme.Compiler.StripNonPointerLoadInvariantGroups())
            LLVM.add!(pb, LLVM.AAManager()) do aam
                LLVM.add!(aam, LLVM.ScopedNoAliasAA())
                LLVM.add!(aam, LLVM.TypeBasedAA())
                LLVM.add!(aam, LLVM.BasicAA())
            end
            LLVM.add!(pb, LLVM.ModulePassManager()) do mpm
                LLVM.add!(mpm, LLVM.FunctionPassManager()) do fpm
                    Enzyme.Compiler.add_gvn!(fpm)
                end
            end
            LLVM.run!(pb, mod, Enzyme.Compiler.JIT.get_tm())
        end
        LLVM.verify(mod)
        if STRIPS
            @test tagged_loads(string(mod)).nonpointer == 0
        end
    end
end

@testset "Every GVN of Enzyme's pipelines runs after the strip" begin
    # An upstream merge that adds `add!(fpm, GVNPass())` directly would bypass it.
    gvn = r"(?<![A-Za-z_])GVNPass\(\)"
    for (root, _, files) in walkdir(joinpath(pkgdir(Enzyme), "src")), file in files
        endswith(file, ".jl") || continue
        path = joinpath(root, file)
        src = read(path, String)
        expected = path == joinpath(pkgdir(Enzyme), "src", "compiler", "optimize.jl") ? 1 : 0
        @test count(gvn, src) == expected
    end
    src = read(joinpath(pkgdir(Enzyme), "src", "compiler", "optimize.jl"), String)
    helper = match(r"function add_gvn!\(fpm\)\n(.*?)\nend"s, src)
    @test helper !== nothing
    @test occursin(r"StripNonPointerLoadInvariantGroups\(\)\)\n\s*add!\(fpm, GVNPass\(\)\)", helper.captures[1])
end
