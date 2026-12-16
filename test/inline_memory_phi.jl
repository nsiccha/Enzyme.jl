using Enzyme, Test
using Enzyme.Compiler: LLVM

# On Julia 1.12 and later, a small `Memory` can hold its data inline, and
# codegen stores `julia.pointer_from_objref(mem) + <header size>` as its data pointer. Once
# LLVM forwards that store, the data operand of a `julia.gc_loaded` of the `Memory` is that
# address instead of a load of the data field. A phi of such a pointer and one loaded from
# the field (a loop over the fresh array that LLVM jump-threaded, as in Enzyme's own
# `bc_mapreduce` under `sum`) has to be rooted by the `Memory` at the offset of its data.
@static if VERSION >= v"1.11-"
    const inline_memory_phi_ir = """
    declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr)
    declare ptr @julia.pointer_from_objref(ptr addrspace(11))

    define double @first(ptr addrspace(10) %mem, i1 %c) {
    top:
      %decayed = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
      br i1 %c, label %fresh, label %loaded

    fresh:
      %obj = call ptr @julia.pointer_from_objref(ptr addrspace(11) %decayed)
      %inline = getelementptr inbounds i8, ptr %obj, i$(Sys.WORD_SIZE) $(2 * sizeof(Int))
      %a = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %inline)
      br label %join

    loaded:
      %field = getelementptr inbounds i8, ptr addrspace(11) %decayed, i$(Sys.WORD_SIZE) $(sizeof(Int))
      %data = load ptr, ptr addrspace(11) %field
      %b = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
      br label %join

    join:
      %p = phi ptr addrspace(13) [ %a, %fresh ], [ %b, %loaded ]
      %v = load double, ptr addrspace(13) %p
      ret double %v
    }
    """

    @testset "Root a phi of inline and loaded Memory data" begin
        LLVM.Context(; opaque_pointers = true) do ctx
            mod = parse(LLVM.Module, inline_memory_phi_ir)
            Enzyme.Compiler.nodecayed_phis!(mod)
            @test LLVM.verify(mod) === nothing
            f = mod.functions["first"]
            insts = [inst for bb in f.blocks for inst in bb.instructions]
            @test !any(isa(inst, LLVM.UnreachableInst) for inst in insts)
            # Both arms have the same root. Only their byte offsets need a phi.
            offsets = only(inst for inst in insts if isa(inst, LLVM.PHIInst))
            @test offsets.value_type == LLVM.IntType(Sys.WORD_SIZE)
            arms = Dict(bb.name => value for (value, bb) in offsets.incoming)
            @test isa(arms["fresh"], LLVM.Instruction)
            @test isa(arms["loaded"], LLVM.ConstantInt) && LLVM.isnull(arms["loaded"])
            addresses = [inst for inst in insts if isa(inst, LLVM.PtrToIntInst)]
            @test length(addresses) == 2
            @test all(haskey(inst.metadata, "enzyme_type") for inst in addresses)
        end
    end
end
