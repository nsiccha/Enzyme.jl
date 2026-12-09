using Enzyme, Test

# The thunk of an `InlineABI` llvmcall goes through Julia's own pipeline, in the caller of the
# llvmcall. Julia's GC lowering takes a function's pgcstack from a `julia.get_pgcstack` call in
# its entry block (or from a pgcstack argument), and lowers the GC intrinsics of no other
# function: those reach the JIT, and the caller fails to link with `Symbols not found:
# [ julia.gc_alloc_bytes, julia.safepoint ]` (repair `inline_abi_pgcstack`).

const IAP = Enzyme.Compiler
const IAP_LLVM = IAP.LLVM
const IAP_TYPED_POINTERS = IAP_LLVM.version() < v"17"
# The getter's type as Julia and Enzyme declare it: with typed pointers a `jl_value_t***`.
const IAP_PGCSTACK = IAP_TYPED_POINTERS ? "{}***" : "ptr"
# A pointer into the thread's state, from the pgcstack.
iap_ptls(pgcstack) = IAP_TYPED_POINTERS ?
    "%ptls = getelementptr {}**, {}*** $pgcstack, i64 2" :
    "%ptls = getelementptr i8, ptr $pgcstack, i64 16"
# What Enzyme declares the getter to be (`src/llvm/attributes.jl`).
const IAP_GETTER_ATTRIBUTES = "nofree nosync nounwind willreturn " *
    (IAP_LLVM.version() < v"16" ? "readnone" : "memory(none)")

# `@cold` has its getter where `InstCombine` leaves it: in the one block that uses it. `@hot` has
# it in its entry block, from where `InstCombine` moves it into that block, and `@plain` has
# none, as `InstCombine` leaves a function whose getter nothing used.
const IAP_MODULE = """
declare $IAP_PGCSTACK @julia.get_pgcstack() #0
declare void @julia.safepoint($IAP_PGCSTACK)
declare void @callee()

define private void @cold(i1 %c) {
entry:
  br i1 %c, label %slow, label %done
slow:
  %pgcstack = call $IAP_PGCSTACK @julia.get_pgcstack()
  $(iap_ptls("%pgcstack"))
  call void @julia.safepoint($IAP_PGCSTACK %ptls)
  br label %done
done:
  ret void
}

define private void @hot(i1 %c) {
entry:
  %pgcstack = call $IAP_PGCSTACK @julia.get_pgcstack()
  br i1 %c, label %slow, label %done
slow:
  $(iap_ptls("%pgcstack"))
  call void @julia.safepoint($IAP_PGCSTACK %ptls)
  br label %done
done:
  ret void
}

define private void @plain() {
entry:
  call void @callee()
  ret void
}

define void @caller(i1 %c) {
entry:
  call void @cold(i1 %c)
  call void @hot(i1 %c)
  call void @plain()
  ret void
}

attributes #0 = { $IAP_GETTER_ATTRIBUTES }
"""

iap_getter_call(@nospecialize(inst)) =
    inst isa IAP_LLVM.CallInst && IAP_LLVM.name(inst.called_operand) == "julia.get_pgcstack"

# For each function: whether its first instruction is a getter, and how many getters it calls.
function iap_getters(mod)
    return Dict(
        IAP_LLVM.name(f) => (
            iap_getter_call(first(IAP_LLVM.instructions(first(IAP_LLVM.blocks(f))))),
            count(iap_getter_call, (inst for bb in IAP_LLVM.blocks(f) for inst in IAP_LLVM.instructions(bb))),
        ) for f in IAP_LLVM.functions(mod) if !IAP_LLVM.isdeclaration(f)
    )
end

# The getters of `IAP_MODULE` after `julia_pgcstack_getters!` (with `repair`) and then
# `InstCombine`, as Julia's pipeline runs it.
function iap_getters_after(; repair::Bool)
    return IAP_LLVM.Context() do _
        mod = parse(IAP_LLVM.Module, IAP_MODULE)
        try
            IAP_LLVM.verify(mod)
            repair && IAP.julia_pgcstack_getters!(mod)
            IAP_LLVM.verify(mod)
            repaired = iap_getters(mod)
            IAP_LLVM.run!(IAP_LLVM.InstCombinePass(), mod)
            IAP_LLVM.verify(mod)
            return repaired, iap_getters(mod)
        finally
            IAP_LLVM.dispose(mod)
        end
    end
end

@testset "An InlineABI thunk keeps a pgcstack getter at the start of each entry block" begin
    # As Enzyme declares the getter, `InstCombine` moves it out of the entry block that
    # `ReinsertGCMarkerPass` put it in (snag `rkppl-suite-juli-b723d9d5`).
    _, combined = iap_getters_after(; repair = false)
    @test combined["hot"] == (false, 1)
    @test combined["cold"] == (false, 1)
    @test combined["plain"] == (false, 0)

    repaired, combined = iap_getters_after(; repair = true)
    for getters in (repaired, combined)
        for name in ("cold", "hot", "plain", "caller")
            @test getters[name] == (true, 1)
        end
    end
end
