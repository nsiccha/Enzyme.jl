using Enzyme, Test
import LLVM

# On LLVM 18 and later libEnzyme tags cache accesses with `!invariant.group`. For such a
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
# (`strip_unsafe_load_invariant_groups!`). It also removes the tag from loads through
# Julia object fields, where GVN can transfer it across a write.

const STRIPS = Enzyme.Compiler.MEMDEP_KEEPS_ERASED_INVARIANT_GROUP_DEFS

has_group(inst) = haskey(inst.metadata, LLVM.MD_invariant_group)

@testset "Pointer loads from tape slots keep their invariant group" begin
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
        @test Enzyme.Compiler.strip_unsafe_load_invariant_groups!(f) == STRIPS
        # A vector of pointers is not a pointer to LLVM's `removeInstruction` either.
        for nm in ("int", "float", "pointers")
            @test has_group(insts[nm]) == !STRIPS
        end
        @test has_group(insts["pointer"])
        @test !has_group(insts["untagged"])
        @test has_group(store)
        @test !Enzyme.Compiler.strip_unsafe_load_invariant_groups!(f)
        LLVM.verify(mod)
    end
end

@testset "Pointers read through Julia object fields can change on resize" begin
    ir = """
    define void @read_ref(i8* addrspace(11)* %data, i8 addrspace(10)* addrspace(11)* %mem) {
    entry:
      %d = load i8*, i8* addrspace(11)* %data, align 8, !invariant.group !0
      %m = load i8 addrspace(10)*, i8 addrspace(10)* addrspace(11)* %mem, align 8, !invariant.group !1
      ret void
    }

    !0 = distinct !{}
    !1 = distinct !{}
    """
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        f = mod.functions["read_ref"]
        loads = [i for i in LLVM.instructions(first(LLVM.blocks(f))) if i isa LLVM.LoadInst]
        @test length(loads) == 2 && all(has_group, loads)
        @test Enzyme.Compiler.strip_unsafe_load_invariant_groups!(f)
        @test !any(has_group, loads)
        @test !Enzyme.Compiler.strip_unsafe_load_invariant_groups!(f)
        LLVM.verify(mod)
    end
end

# The reverse pass needs `s` from before each round, so it is cached also with forced bounds checks.
function gvn_cache_loop(x)
    s = 1.0
    for i in eachindex(x)
        s = s * x[i] + cos(s)
    end
    return s
end

function tagged_nonpointer_loads(mod)
    return count(
        inst isa LLVM.LoadInst && !(inst.value_type isa LLVM.PointerType) && has_group(inst)
            for f in mod.functions for bb in f.blocks for inst in bb.instructions
    )
end

# Before LLVM 18 libEnzyme omits the tags to protect reused local variables.
# Restore them only in this test's IR. In this derivative the indexed double
# loads in address space zero read the cache. Array data are in address space
# 13 and the scalar adjoints are loaded directly from stack slots.
function tag_cache_loads!(f)
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst && inst.value_type == LLVM.DoubleType() || continue
        ptr = inst.operands[1]
        ptr isa LLVM.GetElementPtrInst && ptr.value_type.addrspace == 0 || continue
        inst.metadata[LLVM.MD_invariant_group] = LLVM.MDNode(LLVM.Metadata[])
    end
    return
end

@testset "A Reverse derivative's cache loads leave the post-AD pipeline untagged" begin
    Enzyme.Compiler.JuliaContext() do ctx
        f, mod = Enzyme.Compiler.reflect(
            gvn_cache_loop, Active, Tuple{Duplicated{Vector{Float64}}}; second_stage = false
        )
        if Base.libllvm_version < v"18" && Enzyme.has_dogfood_repair(:reused_local_variables)
            @test tagged_nonpointer_loads(mod) == 0
            tag_cache_loads!(f)
        end
        @test tagged_nonpointer_loads(mod) > 0
        Enzyme.Compiler.inline_known_math!(mod)
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm())
        after = tagged_nonpointer_loads(mod)
        STRIPS ? (@test after == 0) : (@test after > 0)
    end
    x = [0.5, -1.0, 2.0, 0.25, 3.0]
    dx = zero(x)
    autodiff(Reverse, gvn_cache_loop, Active, Duplicated(x, dx))
    before = accumulate((s, xi) -> s * xi + cos(s), x; init = 1.0)
    pushfirst!(before, 1.0)
    want, ds = zero(x), 1.0
    for i in reverse(eachindex(x))
        want[i] = ds * before[i]
        ds *= x[i] - sin(before[i])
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
        @test tagged_nonpointer_loads(mod) > 0
        LLVM.@dispose pb = LLVM.PassBuilder(; verify_each = true) begin
            LLVM.register!(pb, Enzyme.Compiler.StripUnsafeLoadInvariantGroups())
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
            @test tagged_nonpointer_loads(mod) == 0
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
    @test occursin(r"StripUnsafeLoadInvariantGroups\(\)\)\n\s*add!\(fpm, GVNPass\(\)\)", helper.captures[1])
end
