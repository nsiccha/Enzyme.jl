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
# that way on Julia 1.13.1 in every run.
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
