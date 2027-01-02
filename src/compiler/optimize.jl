function registerEnzymeAndPassPipeline!(pb::PassBuilder)
    enzyme_callback = cglobal((:registerEnzymeAndPassPipeline, API.libEnzyme))
    return register_callbacks!(pb, enzyme_callback)
end

LLVM.@function_pass "jl-inst-simplify" JLInstSimplifyPass
LLVM.@module_pass "preserve-nvvm" PreserveNVVMPass
LLVM.@module_pass "preserve-nvvm-end" PreserveNVVMEndPass
LLVM.@module_pass "simple-gvn" SimpleGVNPass
LLVM.@module_pass "enzyme-fixup-julia" FixupJuliaCallingConventionPass
LLVM.@module_pass "enzyme-fixup-julia-sret" FixupJuliaCallingConventionSRetPass
LLVM.@module_pass "enzyme-fixup-batched-julia" FixupBatchedJuliaCallingConventionPass

const RunAttributor = Ref(VERSION < v"1.12")

# Whether the Attributor also runs on code that has already been differentiated.
# Seeding it walks the code that must execute around every pointer and every value
# passed to a call (`followUsesInMBEC`, LLVM's `AttributorAttributes.cpp`), so its
# time grows with the square of a straight-line region, and a batch of width `W`
# makes that region `W` times longer. By then differentiation has already used what
# the Attributor inferred, and a nested differentiation runs it again on the code it
# imports (`optimize!`), so only later machine-code optimization could gain from it.
const RunAttributorAfterAD = Ref(false)
attributor_after_ad() = RunAttributor[] && RunAttributorAfterAD[]

function enzyme_attributor_pass!(mod::LLVM.Module)
    ccall(
        (:RunAttributorOnModule, API.libEnzyme),
        Cvoid,
        (LLVM.API.LLVMModuleRef,),
        mod,
    )
    forget_caught_writes!(mod)
    return true
end

EnzymeAttributorPass() = ModulePass("enzyme_attributor", enzyme_attributor_pass!)
ReinsertGCMarkerPass() = FunctionPass("reinsert_gcmarker", reinsert_gcmarker_pass!; required = true)
StashGCAllocTypes() = FunctionPass("stash_gc_alloc_types", stash_gc_alloc_types!)
RestoreAllocaType() = FunctionPass("restore_alloca_type", restore_alloca_type!)
StripUnsafeLoadInvariantGroups() =
    FunctionPass("strip_unsafe_load_invariant_groups", strip_unsafe_load_invariant_groups!)

# Every GVN needs the strip first, both for erased loads (llvm/llvm-project#219885)
# and for loads from mutable Julia fields. Register StripUnsafeLoadInvariantGroups()
# with each pass builder that uses this helper.
function add_gvn!(fpm)
    add!(fpm, StripUnsafeLoadInvariantGroups())
    add!(fpm, GVNPass())
    return
end

# Before differentiation, GVN must not learn a number from a comparison (see
# `hide_float_equalities!`). InstCombine can have made a new comparison for equality, and GVN can
# find the constant that a hidden number is. GVN also leaves reads of a stack slot that find nothing if
# a fence comes before them (see `drop_unwritten_slot_reads!`). Register `HideFloatEqualitiesPass()` and
# `DropUnwrittenSlotReadsPass()` as well.
function add_gvn_before_ad!(fpm)
    add!(fpm, HideFloatEqualitiesPass())
    add!(fpm, DropUnwrittenSlotReadsPass())
    add_gvn!(fpm)
    add!(fpm, HideFloatEqualitiesPass())
    return
end

# SCCP tracks a lattice value for every (instruction, struct field) pair.
# A helper returning a tape or one adjoint per argument can build an N-field
# struct with N insertvalues. Each visits all N fields and LLVM 15 can queue
# the same instruction once per changed field, making the work cubic.
const SCCP_MAX_STRUCT_FIELDS = 64

function has_wide_insertvalue(f::LLVM.Function)::Bool
    # Scan at the point of use, without allocating a wrapper per instruction.
    for bb in f.blocks
        inst = LLVM.API.LLVMGetFirstInstruction(bb)
        while inst != C_NULL
            if LLVM.API.LLVMIsAInsertValueInst(inst) != C_NULL
                ty = LLVM.API.LLVMTypeOf(inst)
                # SCCP does not track array elements individually.
                if LLVM.API.LLVMGetTypeKind(ty) == LLVM.API.LLVMStructTypeKind &&
                        LLVM.API.LLVMCountStructElementTypes(ty) > SCCP_MAX_STRUCT_FIELDS
                    return true
                end
            end
            inst = LLVM.API.LLVMGetNextInstruction(inst)
        end
    end
    return false
end

# Limit only the optional runs after differentiation. Use the enclosing
# analysis manager for SCCP in every other function in the same module.
function post_sccp!(f::LLVM.Function, am::LLVM.FunctionAnalysisManager)
    has_wide_insertvalue(f) && return false
    # A dynamic call, for the reason given at `loop_info`.
    return Base.inferencebarrier(run!)(SCCPPass(), f, am)
end

PostSCCPPass() = FunctionPass("enzyme_post_sccp", post_sccp!; analyses = true)

# `required`, like the pass between them, which also runs on `optnone` functions.
IndexCastMemsetDestsPass() =
    FunctionPass("index_cast_memset_dests", index_cast_memset_dests!; required = true)
RestoreMemsetLengthTypesPass() =
    FunctionPass("restore_memset_length_types", restore_memset_length_types!; required = true)

# Every `PropagateJuliaAddrspaces` in Enzyme's pipelines is added through this. The pass
# crashes on, or leaves invalid IR for, a memset of memory in a special address space; see
# `index_cast_memset_dests!`. The pass builder must `register!` both passes around it.
function add_propagate_addrspaces!(fpm)
    add!(fpm, IndexCastMemsetDestsPass())
    add!(fpm, PropagateJuliaAddrspacesPass())
    add!(fpm, RestoreMemsetLengthTypesPass())
    return
end

SafeAtomicToRegularStorePass() = FunctionPass("safe_atomic_to_regular_store", safe_atomic_to_regular_store!)
Addr13NoAliasPass() = ModulePass("addr13_noalias", addr13NoAlias)
RemoveAlwaysInlineRootsPass() = ModulePass("remove_alwaysinline_roots", remove_alwaysinline_roots!)

"""
    run_alwaysinliner!(mod)

Inline the `alwaysinline` functions of `mod`, after SimplifyCFG on every function.

The `AlwaysInlinerPass` of LLVM 18 computes the `BlockFrequencyInfo` of each callee. Its
`BranchProbabilityInfo` is superlinear in the number of blocks in a loop. An unoptimized
kernel body can have several 100k blocks, which mostly SimplifyCFG removes; without it
the inliner takes minutes per such function.
"""
function run_alwaysinliner!(mod::LLVM.Module)
    @dispose pb = PassBuilder() begin
        register!(pb, RemoveAlwaysInlineRootsPass())
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, SimplifyCFGPass())
            end
            add!(mpm, RemoveAlwaysInlineRootsPass())
            add!(mpm, AlwaysInlinerPass())
        end
        run!(pb, mod)
    end
    return
end

# `mark_loads_dereferenceable!` for the compilation `enzyme_ctx`.
struct MarkLoadsDereferenceable
    enzyme_ctx::Union{EnzymeContext, Nothing}
end
(pass::MarkLoadsDereferenceable)(fn::LLVM.Function) = mark_loads_dereferenceable!(fn, pass.enzyme_ctx)

MarkLoadsDereferenceablePass(enzyme_ctx::Union{EnzymeContext, Nothing}) =
    FunctionPass("enzyme_mark_loads_dereferenceable", MarkLoadsDereferenceable(enzyme_ctx))

"""
    UnswitchBeforeMathInlining

Whether the optimization after differentiation unswitches the derivative's loops on
loop-invariant conditions that are not trivial to hoist (`SimpleLoopUnswitch` with
`nontrivial = true`) before it inlines the Julia bodies of known math functions
(see [`inline_known_math!`](@ref)). Julia's pipeline gives the primal one loop per side of
such a branch, and the later loop passes here unswitch too, but by then an inlined `exp`
makes the loop too large for LLVM's size threshold for duplicating a loop. The reverse loop
then branched per iteration on the condition and recomputed the arm it ruled out, which kept
LLVM from vectorizing it. Only a function with a loop that both calls such a math function
and branches on a condition computed before the loop is unswitched at this point
(see [`has_invariant_branch_math_loop`](@ref)). Only the code that runs is changed, after
differentiation; an outer derivative imports the code before this. A diagnostic switch for
comparing both in one process: it applies to derivatives compiled after it is set.
"""
const UnswitchBeforeMathInlining = Ref(true)

# `enzyme_ctx` is the compilation `mod` belongs to, `nothing` outside of one.
function optimize!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, enzyme_ctx::Union{EnzymeContext, Nothing}, tti = nothing)
    inline_zero_fills!(mod)
    # Before SROA, which drops the marks (repair `emptied_union_slots`).
    empty_started_slots!(mod)
    hide_object_comparisons!(mod, enzyme_ctx)
    hide_float_equalities!(mod)
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, Addr13NoAliasPass())
        register!(pb, StashGCAllocTypes())
        register!(pb, RestoreAllocaType())
        register!(pb, RemoveAlwaysInlineRootsPass())
        register!(pb, IndexCastMemsetDestsPass())
        register!(pb, RestoreMemsetLengthTypesPass())
        register!(pb, FoldObjectComparisonsPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, Addr13NoAliasPass())

            add!(mpm, FunctionPassManager()) do fpm
                add_propagate_addrspaces!(fpm)
                add!(fpm, SimplifyCFGPass())
                add!(fpm, DCEPass())
            end
            add!(mpm, CPUFeaturesPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, SROAPass())
                add!(fpm, MemCpyOptPass())
            end
            add!(mpm, RemoveAlwaysInlineRootsPass())
            add!(mpm, AlwaysInlinerPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, FoldObjectComparisonsPass())
                add!(fpm, StashGCAllocTypes())
                add!(fpm, AllocOptPass())
                add!(fpm, RestoreAllocaType())
            end
        end
        run!(pb, mod, tm)
    end

    # Globalopt is separated as it can delete functions, which invalidates the Julia hardcoded pointers to
    # known functions
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        register!(pb, StripUnsafeLoadInvariantGroups())
        register!(pb, HideFloatEqualitiesPass())
        register!(pb, DropUnwrittenSlotReadsPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, CPUFeaturesPass()) # why is this duplicated?
            add!(mpm, GlobalOptPass())
            add!(mpm, FunctionPassManager()) do fpm
                add_gvn_before_ad!(fpm)
            end
        end
        run!(pb, mod, tm)
    end

    function middle_optimize!(second_stage = false)
        # Infer which functions only write on paths that throw before the loop
        # passes below run: with EnzymeAD/Enzyme#3264, Enzyme also states this as
        # LLVM `memory` attributes, which lets LICM hoist loads (e.g. of an array's
        # `Memory` pointer) past calls to such functions instead of Enzyme having
        # to cache them per loop iteration.
        detect_readonly_or_throw!(mod)
        return @dispose pb = PassBuilder() begin
            if tti !== nothing
                LLVM.target_transform_info!(pb, tti)
            end
            registerEnzymeAndPassPipeline!(pb)
            register!(pb, StashGCAllocTypes())
            register!(pb, RestoreAllocaType())
            register!(pb, StripUnsafeLoadInvariantGroups())
            register!(pb, HideFloatEqualitiesPass())
            register!(pb, DropUnwrittenSlotReadsPass())
            register!(pb, FoldObjectComparisonsPass())
            register!(pb, MarkLoadsDereferenceablePass(enzyme_ctx))
            register!(pb, MarkSimdLoopsPass())
            register!(pb, MarkLoopRoundsPass())
            register!(pb, HoistIvdepLoadsPass())
            register!(pb, HoldWriteBarriersPass())
            register!(pb, ReleaseWriteBarriersPass())
            add!(pb, AAManager()) do aam
                add!(aam, ScopedNoAliasAA())
                add!(aam, TypeBasedAA())
                add!(aam, BasicAA())
            end
            add!(pb, ModulePassManager()) do mpm
                add!(mpm, CPUFeaturesPass()) # why is this duplicated?

                add!(mpm, FunctionPassManager()) do fpm
                    # Inlining and GVN have found more constants.
                    add!(fpm, HideFloatEqualitiesPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, SimplifyCFGPass())
                    add!(fpm, SROAPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, CorrelatedValuePropagationPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, ReassociatePass())
                    add!(fpm, EarlyCSEPass())
                    add!(fpm, FoldObjectComparisonsPass())
                    add!(fpm, StashGCAllocTypes())
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())

                    # Loaded pointers to heap objects of a known type are `dereferenceable`
                    # (see `mark_load_dereferenceable!`), so that LICM can hoist loads such as
                    # an array's `Memory` pointer out of loops.
                    add!(fpm, MarkLoadsDereferenceablePass(enzyme_ctx))
                    # The reverse of a `@simd` loop sums into the adjoints of the values the
                    # loop takes from outside. Keep the loop's mark through `LowerSIMDLoopPass`,
                    # so that those sums may be reordered, and read such a value from memory
                    # once, so that its adjoint stays in a register.
                    add!(fpm, MarkSimdLoopsPass())
                    # For `JuliaLICMPass`, which moves a barrier in front of its store.
                    add!(fpm, HoldWriteBarriersPass())
                    add!(fpm, LoopPassManager(use_memory_ssa = true)) do lpm
                        add!(lpm, LoopIdiomRecognizePass())
                        add!(lpm, LoopRotatePass())
                        add!(lpm, LowerSIMDLoopPass())
                        add!(lpm, LICMPass())
                        add!(lpm, JuliaLICMPass())
                        add!(lpm, SimpleLoopUnswitchPass())
                    end
                    add!(fpm, ReleaseWriteBarriersPass())
                    add!(fpm, HoistIvdepLoadsPass())

                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, LoopPassManager()) do lpm
                        add!(lpm, IndVarSimplifyPass())
                        add!(lpm, LoopDeletionPass())
                    end
                    # todo peeling=false?
                    # Only fully unroll before AD. Runtime unrolling a loop with an
                    # unknown trip count gives it a strided body and a remainder loop,
                    # which the reverse pass inherits and the vectorizer after AD turns
                    # into gathers and scatters.
                    # The storage check treats the copies of an instruction like the rounds of a loop.
                    add!(fpm, MarkLoopRoundsPass())
                    add!(fpm, LoopUnrollPass(opt_level = 2, partial = false, runtime = false)) # what opt level?
                    add!(fpm, StashGCAllocTypes())
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())
                    add!(fpm, SROAPass())
                    add_gvn_before_ad!(fpm)

                    # This InstCombine needs to be after GVN
                    # Otherwise it will generate load chains in GPU code...
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, MemCpyOptPass())
                    add!(fpm, SCCPPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, DSEPass())
                    add!(fpm, StashGCAllocTypes())
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())
                    add!(fpm, SimplifyCFGPass())


                    add!(fpm, LoopPassManager()) do lpm
                        add!(lpm, LoopIdiomRecognizePass())
                        add!(lpm, LoopDeletionPass())
                    end
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, CorrelatedValuePropagationPass())
                    if second_stage

                        add!(fpm, ADCEPass())
                        add!(fpm, InstCombinePass())
                        add!(fpm, JLInstSimplifyPass())

                        # GC passes
                        add!(fpm, GCInvariantVerifierPass(strong = false))
                        add!(fpm, SimplifyCFGPass())
                        add!(fpm, InstCombinePass())
                        add!(fpm, JLInstSimplifyPass())
                    end # second_stage
                end
            end
            run!(pb, mod, tm)
        end
    end # middle_optimize!

    run!(GCInvariantVerifierPass(strong = false), mod)

    middle_optimize!()

    run!(GCInvariantVerifierPass(strong = false), mod)

    middle_optimize!(true)
    erase_held_barriers!(mod)

    run!(GCInvariantVerifierPass(strong = false), mod)

    # Globalopt is separated as it can delete functions, which invalidates the Julia hardcoded pointers to
    # known functions
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        register!(pb, StripUnsafeLoadInvariantGroups())
        register!(pb, HideFloatEqualitiesPass())
        register!(pb, DropUnwrittenSlotReadsPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, GlobalOptPass())
            add!(mpm, FunctionPassManager()) do fpm
                add_gvn_before_ad!(fpm)
            end
        end
        run!(pb, mod, tm)
    end

    run!(GCInvariantVerifierPass(strong = false), mod)

    removeDeadArgs!(mod, tm, #=post_gc_fixup=# false)

    run!(GCInvariantVerifierPass(strong = false), mod)

    detect_readonly_or_throw!(mod)

    run!(GCInvariantVerifierPass(strong = false), mod)

    # No pass below uses what a comparison says about its operands.
    show_object_comparisons!(mod)
    show_float_equalities!(mod)
    for f in mod.functions
        isempty(f.blocks) && continue
        unfold_field_phi_loads!(f)
    end
    nodecayed_phis!(mod)
    fold_array_data_phis!(mod)
    fold_fresh_array_lengths!(mod)

    return run!(GCInvariantVerifierPass(strong = false), mod)
end

# Julia's `aggressiveSimplifyCFGOptions`
const aggressiveSimplifyCFGOptions = (
    forward_switch_cond = true,
    switch_range_to_icmp = true,
    switch_to_lookup = true,
    hoist_common_insts = true,
)

function addOptimizationPasses!(mpm::LLVM.PassManager, machine::Bool)
    # Enzyme can introduce bare malloc/free declarations for reverse-mode tapes.
    # Infer their target-library attributes so InstCombine can remove a tape
    # whose reads have all been optimized away.
    add!(mpm, InferFunctionAttrsPass())
    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, ReinsertGCMarkerPass())
    end

    add!(mpm, ConstantMergePass())

    add!(mpm, FunctionPassManager()) do fpm
        add_propagate_addrspaces!(fpm)

        add!(fpm, SimplifyCFGPass())
        add!(fpm, DCEPass())
        add!(fpm, SROAPass())
        # The slots that held the caches are gone. Before the type tags are inlined.
        add!(fpm, KeepUnpooledTapesPass())
        add!(fpm, RemoveUnreadTrackedTapesPass())
        if UnswitchBeforeMathInlining[]
            # While a known math function is still a call: one loop per side of a branch
            # on a loop-invariant condition, before its arms grow by the inlined bodies
            # beyond LLVM's size threshold for duplicating a loop. Only in a function with
            # such a loop (the others are `optsize` meanwhile), and only the unswitching:
            # LICM at this point, before the inliner, made the Reverse over Forward
            # derivative in test/const_element_store.jl crash on Julia 1.13.
            add!(fpm, SkipEarlyUnswitchPass())
            add!(fpm, LoopPassManager(use_memory_ssa = true)) do lpm
                add!(lpm, SimpleLoopUnswitchPass(; nontrivial = true, trivial = true))
            end
            add!(fpm, RestoreAfterEarlyUnswitchPass())
        end
    end
    # What the reverse passes do not read is gone. Before `AllocOpt`. Not for a GPU, whose stack
    # may be in another address space.
    machine && add!(mpm, StackUnreadCallRecordsPass())
    add!(mpm, RemoveAlwaysInlineRootsPass())
    add!(mpm, AlwaysInlinerPass())

    add!(mpm, FunctionPassManager()) do fpm
        # Running `memcpyopt` between this and `sroa` seems to give `sroa` a hard time
        # merging the `alloca` for the unboxed data and the `alloca` created by the `alloc_opt`
        # pass.

        add!(fpm, StashGCAllocTypes())
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())
        # consider AggressiveInstCombinePass at optlevel > 2

        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, SimplifyCFGPass())
        add!(fpm, SROAPass())
        add!(fpm, InstSimplifyPass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, JumpThreadingPass())
    end
    # Finish jump threading in the caller before specializing its callees.
    add!(mpm, PrivateStackArgumentsPass())
    add!(mpm, FoldGuardedComparisonsPass())
    return add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, CorrelatedValuePropagationPass())

        add!(fpm, ReassociatePass())
        add!(fpm, EarlyCSEPass())

        # Load forwarding above can expose allocations that aren't actually used
        # remove those before optimizing loops.
        add!(fpm, KeepUnpooledTapesPass())
        add!(fpm, RemoveUnreadTrackedTapesPass())
        add!(fpm, StashGCAllocTypes())
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())

        # The reverse of a loop without adjoint work only counts down. SimpleLoopUnswitch
        # still counts it among the top-level loops that share its budget, so delete it
        # before the loops are unswitched, not only after IndVarSimplify.
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopDeletionPass())
        end
        # For `JuliaLICMPass`, which moves a barrier in front of its store.
        add!(fpm, HoldWriteBarriersPass())
        add!(fpm, LoopPassManager(use_memory_ssa = true)) do lpm
            add!(lpm, LoopRotatePass())
            # moving IndVarSimplify here prevented removing the loop in perf_sumcartesian(10:-1:1)
            add!(lpm, LoopIdiomRecognizePass())

            # LoopRotate strips metadata from terminator, so run LowerSIMD afterwards
            add!(lpm, LowerSIMDLoopPass()) # Annotate loop marked with "loopinfo" as LLVM parallel loop
            add!(lpm, LICMPass())
            # Runtime-activity checks compare loop-invariant pointers inside loops;
            # hoist them so the loop bodies can vectorize.
            add!(lpm, SimpleLoopUnswitchPass(; nontrivial = true, trivial = true))
            add!(lpm, JuliaLICMPass())
        end
        add!(fpm, ReleaseWriteBarriersPass())
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, IRCEPass())
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopInstSimplifyPass())
            add!(lpm, IndVarSimplifyPass())
            add!(lpm, LoopDeletionPass())
            # As in Julia, only unroll loops whose trip count is known and small
            # here, so that no loop remains. Partial and runtime unrolling happen
            # after vectorization, as unrolling first leaves the vectorizer a
            # strided loop that it can only vectorize with gathers and scatters.
            add!(lpm, LoopFullUnrollPass())
        end

        # Run our own SROA on heap objects before LLVM's
        add!(fpm, StashGCAllocTypes())
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())
        # Re-run SROA after loop-unrolling (useful for small loops that operate,
        # over the structure of an aggregate)
        add!(fpm, SROAPass())
        add!(fpm, InstSimplifyPass())

        add_gvn!(fpm)
        add!(fpm, MemCpyOptPass())
        add!(fpm, PostSCCPPass())

        # Run instcombine after redundancy elimination to exploit opportunities
        # opened up by them.
        # This needs to be InstCombine instead of InstSimplify to allow
        # loops over Union-typed arrays to vectorize.
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, JumpThreadingPass())
        add!(fpm, DSEPass())
        add!(fpm, SafeAtomicToRegularStorePass())

        # More dead allocation (store) deletion before loop optimization
        # consider removing this:
        add!(fpm, StashGCAllocTypes())
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())

        # see if all of the constant folding has exposed more loops
        # to simplification and deletion
        # this helps significantly with cleaning up iteration
        add!(fpm, SimplifyCFGPass())
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopDeletionPass())
        end
        # Use the simplified loop exits before InstCombine removes their PHIs.
        add!(fpm, FullIndexLoopsPass())
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())

        # The loops have their final preheaders, and the vectorizer weighs what is left in them.
        add!(fpm, DoubleLoopFactorsPass())

        # Vectorization, following Julia's `buildVectorPipeline`.
        add!(fpm, InjectTLIMappings())
        add!(fpm, LoopVectorizePass())
        add!(fpm, LoopLoadEliminationPass())
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, SimplifyCFGPass(; aggressiveSimplifyCFGOptions...))
        add!(fpm, SkipSLPPass())
        add!(fpm, SLPVectorizerPass())
        add!(fpm, RestoreAfterSLPPass())
        add!(fpm, VectorCombinePass())
        add!(fpm, ADCEPass())
        # Unroll vectorized loops, as well as loops that failed to vectorize.
        add!(fpm, LoopUnrollPass(opt_level = 2))
    end
end

if VERSION < v"1.14.0-DEV.61"
    import Libdl
    const RUN_ASAN_PASS = any(contains("libclang_rt.asan"), Libdl.dllist())
end

function addMachinePasses!(mpm::LLVM.PassManager)
    add!(mpm, FunctionPassManager()) do fpm
        if VERSION < v"1.12.0-DEV.1390"
            add!(fpm, CombineMulAddPass())
        end
        add!(fpm, DivRemPairsPass())
        add!(fpm, AnnotationRemarksPass())
    end
    @static if VERSION >= v"1.14.0-DEV.61"
        if Base.JLOptions().target_sanitize_address != 0
            add!(mpm, AddressSanitizerPass())
        end
    else
        if RUN_ASAN_PASS
            add!(mpm, AddressSanitizerPass())
        end
    end
    return add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, DemoteFloat16Pass())
        add_gvn!(fpm)
    end
end

# Since julia#55045 (1.14.0-DEV.165), LateLowerGCFrame roots the memory of a return only if
# the call argument has the attribute `julia.return_roots`. Before, it used the `sret`
# attribute of the call.
const RETURN_ROOTS_ATTRIBUTE = VERSION >= v"1.14.0-DEV.165"

"""
    return_roots_count(call, callee, i) -> Int

The number of GC roots that argument `i` of `call` holds for the return value of the call,
or 0 if the argument holds none:

- the count of the attribute `enzymejl_returnRoots`, for a return roots argument.
- the number of pointers of the `sret` type, if all its elements are GC pointers. Julia
  uses such an `sret` memory as the return roots.
"""
function return_roots_count(call::LLVM.CallBase, @nospecialize(callee::LLVM.Value), i::Int)::Int
    sretkind = LLVM.kind(TypeAttribute("sret", LLVM.Int8Type()))
    count = 0
    for attr in collect(call.argument_attributes[i])
        if attr isa StringAttribute && attr.kind == "enzymejl_returnRoots"
            return parse(Int, attr.value)
        elseif attr isa TypeAttribute && attr.kind == sretkind
            tracked = CountTrackedPointers(attr.value)
            if tracked.all && !tracked.derived
                count = Int(tracked.count)
            end
        end
    end
    if callee isa LLVM.Function && i <= length(callee.parameters)
        for attr in collect(callee.parameter_attributes[i])
            if attr isa StringAttribute && attr.kind == "enzymejl_returnRoots"
                return parse(Int, attr.value)
            elseif attr isa TypeAttribute && attr.kind == sretkind
                tracked = CountTrackedPointers(attr.value)
                if tracked.all && !tracked.derived
                    count = Int(tracked.count)
                end
            end
        end
    end
    return count
end

"""
    mark_return_roots!(f::LLVM.Function) -> Bool

Add the attribute `julia.return_roots` to the call arguments of `f` that hold the GC roots
of a return value. Enzyme makes calls to augmented functions, derivative functions and
custom rules. These calls do not have the attribute that Julia codegen gives its calls.
Without the attribute, LateLowerGCFrame does not root the returned pointers before the
caller loads them, and a garbage collection in that interval frees the objects.

LateLowerGCFrame stops the process if it does not find the stack slot of such an argument.
Thus only an argument that is a stack slot gets the attribute.
"""
function mark_return_roots!(f::LLVM.Function)
    changed = false
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.CallBase) || continue
        callee = LLVM.called_operand(inst)
        isa(callee, LLVM.Function) && LLVM.isintrinsic(callee) && continue
        for (i, arg) in enumerate(collect(LLVM.arguments(inst)))
            isa(LLVM.value_type(arg), LLVM.PointerType) || continue
            haskey(inst.argument_attributes[i], "julia.return_roots") && continue
            n = return_roots_count(inst, callee, i)
            n == 0 && continue
            # LateLowerGCFrame roots the first `n` pointers of the stack slot. Thus the
            # argument must point to the start of the stack slot.
            base, offset = get_base_and_offset(arg; offsetAllowed = true, inttoptr = false)
            (isa(base, LLVM.AllocaInst) && offset == 0) || continue
            push!(inst.argument_attributes[i], StringAttribute("julia.return_roots", string(n)))
            changed = true
        end
    end
    return changed
end

MarkReturnRootsPass() = FunctionPass("mark_return_roots", mark_return_roots!)

function add_safepoint_memory_effects!(obj::Union{LLVM.Function, LLVM.CallBase})::Bool
    old = LLVM.MemoryEffects(obj.memory_effects)
    old[:inaccessiblemem] == :readwrite && return false
    eff = if LLVM.version() >= v"16"
        old | LLVM.MemoryEffects(inaccessiblemem = :readwrite)
    elseif old[:other] != :none
        LLVM.MemoryEffects(:readwrite)
    elseif old[:argmem] != :none
        LLVM.MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite)
    else
        LLVM.MemoryEffects(inaccessiblemem = :readwrite)
    end
    obj.memory_effects = eff
    return true
end

"""
    preserve_safepoint_effects!(mod::LLVM.Module) -> Bool

Ensure every defined function in `mod` that can reach `julia.safepoint` (and every
direct call to one) has memory effects that allow reading and writing `inaccessiblemem`.

During AD and optimization, Enzyme marks pure Julia callees (including math routines
and functions whose only side effect is `julia.safepoint`) `readonly` / `readnone` so
LICM, DCE, and caching analyses can optimize across them. Julia's `LateLowerGCFrame`,
however, treats any `onlyReadsMemory()` or `onlyAccessesArgPointees()` (`readonly` /
`readnone` / `argmemonly`) callee or call site as a non-safepoint and omits GC roots
across it. Running this pass immediately before `LateLowerGCFrame` restores
`inaccessiblemem: readwrite` on functions that can reach `julia.safepoint` (preserving
read-only / argmem-only effects on user memory on LLVM 16+).
"""
function preserve_safepoint_effects!(mod::LLVM.Module)::Bool
    haskey(mod.functions, "julia.safepoint") || return false
    todo = LLVM.Function[mod.functions["julia.safepoint"]]
    done = Set{LLVM.Function}()
    changed = false
    while !isempty(todo)
        cur = pop!(todo)
        cur in done && continue
        push!(done, cur)

        changed |= add_safepoint_memory_effects!(cur)

        work = LLVM.Value[cur]
        while !isempty(work)
            v = pop!(work)
            for u in v.uses
                usr = u.user
                if usr isa LLVM.CallBase && LLVM.called_operand(usr) == v
                    changed |= add_safepoint_memory_effects!(usr)
                    caller = usr.parent.parent
                    caller in done || push!(todo, caller)
                elseif usr isa LLVM.ConstantExpr &&
                        (usr.opcode == LLVM.Opcode.BitCast || usr.opcode == LLVM.Opcode.AddrSpaceCast)
                    push!(work, usr)
                end
            end
        end
    end
    return changed
end

PreserveSafepointEffectsPass() = ModulePass("preserve_safepoint_effects", preserve_safepoint_effects!)
DecayTrackedGEPsPass() = ModulePass("decay_tracked_geps", decay_tracked_geps!)

function addJuliaLegalizationPasses!(mpm::LLVM.PassManager, lower_intrinsics::Bool = true)
    return if lower_intrinsics
        add!(mpm, DecayTrackedGEPsPass())
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, ReinsertGCMarkerPass())
            if VERSION < v"1.13.0-DEV.36"
                add!(fpm, LowerExcHandlersPass())
            end
            # TODO: strong=false?
            add!(fpm, GCInvariantVerifierPass())
        end
        add!(mpm, VerifierPass())
        add!(mpm, RemoveNIPass())
        add!(mpm, PreserveSafepointEffectsPass())
        add!(mpm, FunctionPassManager()) do fpm
            if RETURN_ROOTS_ATTRIBUTE
                add!(fpm, MarkReturnRootsPass())
            end
            add!(fpm, LateLowerGCPass())
            if VERSION >= v"1.11.0-DEV.208"
                add!(fpm, FinalLowerGCPass())
            end
            if VERSION >= v"1.13.0-DEV.321"
                # after LateLowerGCPass so that all IPO is valid
                add!(fpm, ExpandAtomicModifyPass())
            end
        end
        if VERSION < v"1.11.0-DEV.208"
            add!(mpm, FinalLowerGCPass())
        end
        # We need these two passes and the instcombine below
        # after GC lowering to let LLVM do some constant propagation on the tags.
        # and remove some unnecessary write barrier checks.
        add!(mpm, FunctionPassManager()) do fpm
            add_gvn!(fpm)
            add!(fpm, PostSCCPPass())
            # Remove dead use of ptls
            add!(fpm, DCEPass())
        end
        add!(mpm, LowerPTLSPass())
        # Clean up write barrier and ptls lowering
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, InstCombinePass())
            add!(fpm, JLInstSimplifyPass())
            add!(fpm, SimplifyCFGPass(; aggressiveSimplifyCFGOptions...))
        end
    else
        add!(mpm, RemoveNIPass())
    end
end

const DumpPreCallConv = Ref(false)
const DumpPostCallConv = Ref(false)

# `values` holds the Julia values that `mod` refers to by name (`JuliaValueTable`), if it isn't linked yet.
function fixup_callconv!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, tti = nothing; values = nothing)
    addr13NoAlias(mod)

    removeDeadArgs!(
        mod, tm, #=post_gc_fixup=# false;
        attributor = attributor_after_ad(), sink_adjoints = any(large_reverse_function, mod.functions),
    )

    memcpy_sret_split!(mod)
    # if we did the move_sret_tofrom_roots, we will have loaded out of the sret, then stored into the rooted.
    # we should forward the value we actually stored [fixing the sret to therefore be writeonly and also ensuring
    # we can find the root store from the jlvaluet]
    # Instcombine breaks apart struct stores into individual components
    run!(InstCombinePass(), mod)
    # GVN actually forwards
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        add!(pb, SimpleGVNPass())
        run!(pb, mod, tm)
    end

    if DumpPreCallConv[]
        API.EnzymeDumpModuleRef(mod.ref)
    end

    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        add!(pb, "enzyme-fixup-batched-julia")
        if VERSION < v"1.12"
            add!(pb, "enzyme-fixup-julia-sret")
        else
            add!(pb, "enzyme-fixup-julia")
        end
        run!(pb, mod, tm)
    end
    if DumpPostCallConv[]
        API.EnzymeDumpModuleRef(mod.ref)
    end
    for g in collect(mod.globals)
        if startswith(g.name, "ccall")
            hasuse = false
            for u in g.uses
                hasuse = true
                break
            end
            if !hasuse
                eraseInst(mod, g)
            end
        end
    end
    # Since LLVM 22, `enzyme-fixup-julia` turns the lifetime markers of the sret and
    # return-roots allocas it replaces into calls of the placeholders
    # `llvm.enzyme.lifetime_start/end`, because the replacement is not an alloca
    # (EnzymeAD/Enzyme#3904). Enzyme lowers these only while it preprocesses a function for
    # differentiation, which is over by now, and no symbol of that name exists to link
    # against. A marker on the replacement would be invalid, so drop them.
    for name in ("llvm.enzyme.lifetime_start", "llvm.enzyme.lifetime_end")
        haskey(mod.functions, name) || continue
        fn = mod.functions[name]
        for u in collect(fn.uses)
            ci = u.user
            if ci isa LLVM.CallInst && LLVM.called_operand(ci) == fn
                erase!(ci)
            end
        end
        isempty(fn.uses) && eraseInst(mod, fn)
    end
    # Since LLVM 22, lifetime intrinsics must refer directly to an alloca (or
    # poison). Argument promotion above may leave them on other pointers.
    if LLVM.version() >= v"22"
        for name in ("llvm.lifetime.start.p0", "llvm.lifetime.end.p0")
            haskey(mod.functions, name) || continue
            for u in collect(mod.functions[name].uses)
                ci = u.user
                ci isa LLVM.CallInst || continue
                ptr = last(collect(ci.arguments))
                if !(ptr isa LLVM.AllocaInst || ptr isa LLVM.PoisonValue)
                    erase!(ci)
                end
            end
        end
    end
    # Before the first dead store elimination, here or in Julia's pipeline.
    protect_references!(mod, values)
    verifier_msg = verification_error(mod)
    if verifier_msg !== nothing
        throw(
            LLVM.LLVMException(
                "broken gc calling conv fix\n" *
                    verifier_msg *
                    "\n" *
                    string(mod),
            ),
        )
    end
    return
end

# Since LLVM 18 the loop vectorizer hoists the runtime alias checks of an inner
# loop into its outer loop (`-hoist-runtime-checks`). The hoisted checks assume
# that the outer loop walks memory forwards: for one that walks it backwards
# they add a stride check that always fails, so the vectorized inner loop never
# runs. A reverse pass walks the loop nest of its primal backwards, so the
# post-AD pipeline does not hoist the checks, as before LLVM 18. The option is a
# global of Julia's LLVM, so it is only turned off while Enzyme's passes run.
const HoistRuntimeChecksLock = ReentrantLock()
const HoistRuntimeChecksUsers = Ref(0)
const HoistRuntimeChecksDefault = Ref(false)
const HoistRuntimeChecksWarned = Ref(false)

# The address of `llvm::VectorizerParams::HoistRuntimeChecks`, or `C_NULL` if
# Julia's LLVM predates the option (LLVM 16 and earlier) or does not export it.
function hoist_runtime_checks_ptr()
    handle = Libdl.dlopen(String(Base.libllvm_path()))
    ptr = Libdl.dlsym(handle, :_ZN4llvm16VectorizerParams18HoistRuntimeChecksE; throw_error = false)
    return ptr === nothing ? Ptr{Bool}(C_NULL) : Ptr{Bool}(ptr)
end

# LLVM 18 and later have the option, so a failed lookup there means this build
# of Julia's LLVM does not export it. Say so once rather than silently keeping
# the hoisting on. Nothing is said while precompiling: the flag would be
# serialized as spent and every later session would stay silent.
function warn_missing_runtime_check_hoisting!()
    if LLVM.version().major < 18 || generating_output()
        return
    end
    lock(HoistRuntimeChecksLock)
    warned = true
    try
        warned = HoistRuntimeChecksWarned[]
        HoistRuntimeChecksWarned[] = true
    finally
        unlock(HoistRuntimeChecksLock)
    end
    if !warned
        @safe_warn "Enzyme could not find llvm::VectorizerParams::HoistRuntimeChecks in Julia's LLVM $(LLVM.version()); runtime-check hoisting stays on, so reverse-mode derivatives of loop nests may always take the scalar fallback of their vectorized inner loops"
    end
    return
end

function disable_runtime_check_hoisting!()
    ptr = hoist_runtime_checks_ptr()
    if ptr == C_NULL
        warn_missing_runtime_check_hoisting!()
        return ptr
    end
    lock(HoistRuntimeChecksLock)
    try
        if HoistRuntimeChecksUsers[] == 0
            HoistRuntimeChecksDefault[] = unsafe_load(ptr)
            unsafe_store!(ptr, false)
        end
        HoistRuntimeChecksUsers[] += 1
    finally
        unlock(HoistRuntimeChecksLock)
    end
    return ptr
end

function restore_runtime_check_hoisting!(ptr::Ptr{Bool})
    if ptr == C_NULL
        return
    end
    lock(HoistRuntimeChecksLock)
    try
        HoistRuntimeChecksUsers[] -= 1
        if HoistRuntimeChecksUsers[] == 0
            unsafe_store!(ptr, HoistRuntimeChecksDefault[])
        end
    finally
        unlock(HoistRuntimeChecksLock)
    end
    return
end

function post_optimize!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, machine::Bool = true; callconv::Bool = true, tti = nothing, names::Union{Nothing, Dict{String, Any}} = nothing)
    modern_write_barriers!(mod)
    define_ntuple_type!(mod)
    if callconv
        fixup_callconv!(mod, tm, tti)
    end

    for f in mod.functions
        if isempty(f.blocks)
            continue
        end
        # Before additional dead arg removal, get rid of the body of functions
        # that we will retain the original calling convention for.
        if startswith(f.name, "ejlstr\$") || startswith(f.name, "ejlptr\$")
            Base.empty!(f)
        end

        if haskey(f.function_attributes, "enzyme_preserve_primal")
            delete!(f.function_attributes, "enzyme_preserve_primal")
        end
    end

    removeDeadArgs!(mod, tm, #=post_gc_fixup=# true; attributor = attributor_after_ad())
    mark_tape_reserve!(mod)

    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, ReinsertGCMarkerPass())
        register!(pb, PostSCCPPass())
        register!(pb, SafeAtomicToRegularStorePass())
        register!(pb, StashGCAllocTypes())
        register!(pb, RestoreAllocaType())
        register!(pb, StripUnsafeLoadInvariantGroups())
        register!(pb, MarkReturnRootsPass())
        register!(pb, PreserveSafepointEffectsPass())
        register!(pb, DecayTrackedGEPsPass())
        register!(pb, RemoveAlwaysInlineRootsPass())
        register!(pb, IndexCastMemsetDestsPass())
        register!(pb, RestoreMemsetLengthTypesPass())
        register!(pb, RestoreSafepointEffectsPass())
        register!(pb, TapePoolPass())
        register!(pb, RemoveUnreadTrackedTapesPass())
        register!(pb, KeepUnpooledTapesPass())
        register!(pb, TrackedTapePoolPass())
        register!(pb, TapeScopePass())
        register!(pb, HoldWriteBarriersPass())
        register!(pb, ReleaseWriteBarriersPass())
        register!(pb, SkipEarlyUnswitchPass())
        register!(pb, RestoreAfterEarlyUnswitchPass())
        register!(pb, SkipSLPPass())
        register!(pb, RestoreAfterSLPPass())
        # The pipeline finds a pass by its name, so this is the one that runs.
        register!(pb, StackUnreadCallRecordsPass(names))
        register!(pb, PrivateStackArgumentsPass())
        register!(pb, FoldGuardedComparisonsPass())
        register!(pb, FullIndexLoopsPass())
        register!(pb, DoubleLoopFactorsPass())
        register!(pb, DemoteDistantValuesPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            addOptimizationPasses!(mpm, machine)
            # Before `RestoreSafepointEffectsPass`: the calls it adds are safepoints.
            add!(mpm, TapePoolPass())
            add!(mpm, TrackedTapePoolPass())
            # After both: a derivative borrows its workspace before it takes a cache from either.
            add!(mpm, TapeScopePass())
            add!(mpm, RestoreSafepointEffectsPass())
            if machine
                # TODO enable validate_return_roots
                # validate_return_roots!(mod)
                addJuliaLegalizationPasses!(mpm, true)
                addMachinePasses!(mpm)
                # Last: a later promotion of stack slots to registers would undo it.
                add!(mpm, FunctionPassManager()) do fpm
                    add!(fpm, DemoteDistantValuesPass())
                end
            end
        end
        hoisting = disable_runtime_check_hoisting!()
        try
            run!(pb, mod, tm)
        finally
            restore_runtime_check_hoisting!(hoisting)
        end
    end
    erase_held_barriers!(mod)
    for f in mod.functions
        if isempty(f.blocks)
            continue
        end
        if !haskey(f.function_attributes, "frame-pointer")
            push!(f.function_attributes, StringAttribute("frame-pointer", "all"))
        end
    end
    # @safe_show "post_mod", mod
    # flush(stdout)
    # flush(stderr)
    return
end

const FUNCTION_ATTRIBUTE_INDEX =
    reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeFunctionIndex)

"""
    callsite_function_attributes(call::LLVM.CallBase)::Vector{LLVM.Attribute}

The function attributes written on `call` itself, not those of its callee.
"""
function callsite_function_attributes(call::LLVM.CallBase)::Vector{LLVM.Attribute}
    count = LLVM.API.LLVMGetCallSiteAttributeCount(call, FUNCTION_ATTRIBUTE_INDEX)
    refs = Vector{LLVM.API.LLVMAttributeRef}(undef, count)
    if count > 0
        LLVM.API.LLVMGetCallSiteAttributes(call, FUNCTION_ATTRIBUTE_INDEX, refs)
    end
    attrs = LLVM.Attribute[]
    for ref in refs
        push!(attrs, LLVM.Attribute(ref))
    end
    return attrs
end

"""
    excludes_safepoint(attr::LLVM.Attribute)::Bool

Whether Julia's GC lowering (`LateLowerGCFrame`) reads the function or call-site
attribute `attr` as "this call cannot reach a GC safepoint", and so roots nothing
across the call: `readnone`, `readonly` or `argmemonly` up to LLVM 15, and from
LLVM 16 a `memory` effect that only reads, or only accesses argument memory.
"""
function excludes_safepoint(attr::LLVM.Attribute)::Bool
    attr isa LLVM.EnumAttribute || return false
    if LLVM.version().major <= 15
        return attr.kind == READNONE_ATTR_KIND ||
            attr.kind == READONLY_ATTR_KIND ||
            attr.kind == (EnumAttribute(:argmemonly)).kind
    end
    attr.kind == (EnumAttribute(:memory)).kind || return false
    effect = LLVM.MemoryEffects(attr)
    return is_readonly(effect) || (
        effect[:inaccessiblemem] == :none &&
            effect[:other] == :none
    )
end

function excludes_safepoint(attrs::AbstractVector)::Bool
    for attr in attrs
        excludes_safepoint(attr) && return true
    end
    return false
end

"""
    calls_safepoint(f::LLVM.Function)::Bool

Whether the body of `f` holds a call that Julia's GC lowering takes as a GC
safepoint (`julia.safepoint`, an allocation, a runtime call, an indirect call),
leaving out calls to functions defined in the same module, which
[`restore_safepoint_effects!`](@ref) follows separately.
"""
function calls_safepoint(f::LLVM.Function)::Bool
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.CallBase) || continue
        callee = inst.called_operand
        isa(callee, LLVM.InlineAsm) && continue
        if isa(callee, LLVM.Function)
            isempty(callee.blocks) || continue
            startswith(callee.name, "llvm.") && continue
            excludes_safepoint(collect(callee.function_attributes)) && continue
        end
        excludes_safepoint(callsite_function_attributes(inst)) && continue
        return true
    end
    return false
end

"""
    calls_of(f::LLVM.Function)::Vector{LLVM.CallBase}

Every call or invoke of `f`, directly or through a constant cast of it.
"""
function calls_of(f::LLVM.Function)::Vector{LLVM.CallBase}
    calls = LLVM.CallBase[]
    for u in f.uses
        user = u.user
        if isa(user, LLVM.CallBase)
            user.called_operand == f && push!(calls, user)
        elseif isa(user, LLVM.ConstantExpr)
            for cu in user.uses
                call = cu.user
                if isa(call, LLVM.CallBase) && call.called_operand == user
                    push!(calls, call)
                end
            end
        end
    end
    return calls
end

"""
    jlcall_sites_of(f::LLVM.Function)::Vector{LLVM.CallBase}

Every `julia.call` or `julia.call2` that calls `f` through Julia's generic calling
convention, as codegen calls builtins such as `jl_f_getfield`.
"""
function jlcall_sites_of(f::LLVM.Function)::Vector{LLVM.CallBase}
    calls = LLVM.CallBase[]
    for u in f.uses
        call = u.user
        isa(call, LLVM.CallBase) || continue
        callee = call.called_operand
        isa(callee, LLVM.Function) || continue
        callee.name in ("julia.call", "julia.call2") || continue
        call.operands[1] == f || continue
        push!(calls, call)
    end
    return calls
end

"""
    ALLOCATING_READONLY_RUNTIME

Julia runtime functions that `annotate!` marks as only reading memory, which lets
Enzyme cache and recompute their calls, although they can allocate and so start a
collection. `jl_f_getfield` and `jl_get_nth_field_checked` box a field that is
stored inline, such as a `Float64` field of a `NamedTuple` read with a field name
known only at run time (`jl_get_nth_field` calls `jl_gc_alloc`). `jl_types_equal`
subtypes, which can allocate a renamed `UnionAll` (`jl_rename_unionall`).

[`restore_safepoint_effects!`](@ref) gives them and their calls the effects of a
safepoint before GC lowering. Otherwise a value that is live across such a call is
left unrooted, for example the `Ref` shadow that `rt_jl_getfield_aug` has just
returned for the previous field, and the collection that the call's own
allocation starts frees it.
"""
const ALLOCATING_READONLY_RUNTIME = (
    "jl_f_getfield",
    "ijl_f_getfield",
    "jl_get_nth_field_checked",
    "ijl_get_nth_field_checked",
    "jl_types_equal",
    "ijl_types_equal",
)

"""
    safepoint_effects(attr::LLVM.EnumAttribute)::LLVM.EnumAttribute

The LLVM 16+ `memory` attribute `attr` with read-write access to inaccessible
memory added, which is how Julia declares `julia.safepoint` itself.
"""
function safepoint_effects(attr::LLVM.EnumAttribute)::LLVM.EnumAttribute
    effect = LLVM.MemoryEffects(attr)
    widened = effect | LLVM.MemoryEffects(inaccessiblemem = :readwrite)
    return EnumAttribute(widened)
end

"""
    restore_safepoint_effects!(f::LLVM.Function)

Replace the attributes of `f` that tell GC lowering it cannot reach a safepoint
(see [`excludes_safepoint`](@ref)) by ones that keep its effects on visible
memory but add inaccessible memory: `readnone` becomes `inaccessiblememonly`,
`argmemonly` becomes `inaccessiblemem_or_argmemonly`, `readonly` is dropped, and
on LLVM 16+ the `memory` effect gains inaccessible read-write access. The same
attributes are removed from, or widened on, every call site of `f`. Returns
whether it changed anything.
"""
function restore_safepoint_effects!(f::LLVM.Function)::Bool
    changed = false
    attrs = f.function_attributes
    if LLVM.version().major <= 15
        readnone = false
        argmemonly = false
        inaccessible = false
        for attr in collect(attrs)
            attr isa LLVM.EnumAttribute || continue
            if attr.kind == (EnumAttribute(:inaccessiblememonly)).kind ||
                    attr.kind == (EnumAttribute(:inaccessiblemem_or_argmemonly)).kind
                inaccessible = true
            end
            excludes_safepoint(attr) || continue
            readnone |= attr.kind == READNONE_ATTR_KIND
            argmemonly |= attr.kind == (EnumAttribute(:argmemonly)).kind
            delete!(attrs, attr)
            changed = true
        end
        if argmemonly
            delete!(attrs, EnumAttribute(:inaccessiblememonly))
            push!(attrs, EnumAttribute(:inaccessiblemem_or_argmemonly))
        elseif readnone && !inaccessible
            push!(attrs, EnumAttribute(:inaccessiblememonly))
        end
    else
        for attr in collect(attrs)
            excludes_safepoint(attr) || continue
            delete!(attrs, attr)
            push!(attrs, safepoint_effects(attr))
            changed = true
        end
    end

    for call in calls_of(f)
        changed |= restore_callsite_safepoint_effects!(call)
    end
    return changed
end

"""
    restore_callsite_safepoint_effects!(call::LLVM.CallBase)::Bool

Remove from `call` the function attributes that tell GC lowering it cannot reach
a safepoint (see [`excludes_safepoint`](@ref)), widening an LLVM 16+ `memory`
effect by inaccessible read-write access instead. Returns whether it changed
anything.
"""
function restore_callsite_safepoint_effects!(call::LLVM.CallBase)::Bool
    changed = false
    for attr in callsite_function_attributes(call)
        excludes_safepoint(attr) || continue
        delete!(call.function_attributes, attr.kind)
        if LLVM.version().major > 15
            push!(call.function_attributes, safepoint_effects(attr))
        end
        changed = true
    end
    return changed
end

"""
    restore_safepoint_effects!(mod::LLVM.Module)

Before GC lowering, give back to every function defined in `mod` that may reach a
GC safepoint the memory effects that a safepoint has.

`handle_compiled` annotates the Julia definitions of known functions (math
functions such as `tanh`, `sqrt` and `pow`, `eps`, `Threads.threadid`, ...)
as `readnone` or `readonly` (`memory(none)` /
`memory(read)` on LLVM 16+), which is true of the value they compute and lets
Enzyme recompute them. Their bodies are still Julia code with a GC safepoint.
Julia's GC lowering treats a call to such a function as a point where no
collection can happen, so a GC-tracked value that is live across the call gets
no root, for example a shadow array that the reverse pass allocates. A
collection requested by another thread stops this thread at the callee's
safepoint and frees that value, and the reverse pass then reads and writes freed
memory.

A function may reach a safepoint when its body has a call that GC lowering takes
as one (see [`calls_safepoint`](@ref)), or calls a function defined here that
may.

The runtime functions in [`ALLOCATING_READONLY_RUNTIME`](@ref) have no body here,
but `annotate!` marks them read-only although they allocate. Their declarations
and every call of them, direct or through `julia.call`, are restored first, so
that the functions calling them count as reaching a safepoint too.

It runs as [`RestoreSafepointEffectsPass`](@ref) at the end of the optimization
passes of `post_optimize!`, right before GC lowering: after `removeDeadArgs!`,
whose `EnzymeDetectReadonlyOrThrow` (and the attributor, where it runs) takes
`julia.safepoint` as read-only and marks such functions `readonly` again, and
after the optimizations that the original effects allow, such as merging the
forward and reverse calls of `tanh(x)`. Returns whether it changed anything.
"""
function restore_safepoint_effects!(mod::LLVM.Module)::Bool
    changed = false
    funcs = LLVM.functions(mod)
    for name in ALLOCATING_READONLY_RUNTIME
        haskey(funcs, name) || continue
        f = funcs[name]
        changed |= restore_safepoint_effects!(f)
        for call in jlcall_sites_of(f)
            changed |= restore_callsite_safepoint_effects!(call)
        end
    end
    reaching = Set{LLVM.Function}()
    todo = LLVM.Function[]
    for f in mod.functions
        isempty(f.blocks) && continue
        if calls_safepoint(f)
            push!(reaching, f)
            push!(todo, f)
        end
    end
    while !isempty(todo)
        f = pop!(todo)
        for call in calls_of(f)
            caller = call.parent.parent
            caller in reaching && continue
            push!(reaching, caller)
            push!(todo, caller)
        end
    end
    for f in reaching
        changed |= restore_safepoint_effects!(f)
    end
    return changed
end

RestoreSafepointEffectsPass() = ModulePass("restore_safepoint_effects", restore_safepoint_effects!)
