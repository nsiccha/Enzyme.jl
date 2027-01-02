using PrecompileTools: PrecompileTools, @setup_workload

# What a package image differentiates so that it holds Enzyme's compiler. Enzyme's own image
# runs it below, and `EnzymeStaticArraysExt` runs it again because loading StaticArrays discards
# that image's code, so this is the one place that says what they compile. It is a macro and not
# a function so that each image differentiates functions of its own, for which nothing has
# compiled `autodiff` yet, whereas a function here would call what Enzyme's image already holds.
macro compiler_workload()
    return esc(
        quote
            $PrecompileTools.@setup_workload begin
                precompile_module = @eval module $(gensym())
                f(x) = x^2
                # Branches and selects, here those of Base's `cos`, are what the passes that act
                # on control flow (`simplify_conditioned_selects!`, for one) work on. `f` has
                # none, so without `g` the first derivative of a session compiles those passes'
                # code.
                g(x) = cos(x)
                end

                # This workload is for Enzyme's compiler, and has no use for these derivatives
                # afterwards.
                $Enzyme.Compiler.RetainDerivatives[] = false
                $Enzyme.Compiler.MarkImages[] = false
                $PrecompileTools.@compile_workload begin
                    $Enzyme.autodiff($Enzyme.Reverse, precompile_module.f, $Enzyme.Active(2.0))
                    $Enzyme.autodiff($Enzyme.Reverse, precompile_module.g, $Enzyme.Active(2.0))
                    # Reflection enters the compiler world dynamically.
                    $Enzyme.Compiler.enzyme_code_llvm(devnull, precompile_module.f, $Enzyme.Active, Tuple{$Enzyme.Active{Float64}})
                    $Enzyme.Compiler.enzyme_code_native(devnull, precompile_module.f, $Enzyme.Active, Tuple{$Enzyme.Active{Float64}})
                    $Enzyme.precompile_handlers()
                end
                $Enzyme.Compiler.RetainDerivatives[] = true
                $Enzyme.Compiler.MarkImages[] = true

                # Everything the workload cached belongs to this process: thunks are held as JIT
                # addresses, the rule and activity memos are keyed on worlds that mean nothing
                # once the image is loaded elsewhere. Serializing them hands every session that
                # loads the image a cache it must not use, so drop them and leave it with none.
                $Enzyme.Compiler.clear_caches!()
            end
        end
    )
end

# What a derivative larger than those of the workload is compiled through besides: the handlers
# of calls with a rule and of arrays that grow or are copied, and the passes over the caches of
# such a derivative. Name the handlers that the workload does not exercise here. None of them
# specializes on the kind of LLVM value it is given, so each needs one signature.
function precompile_handlers()
    C = Compiler
    # `@callback_cfunction` C -> Julia callbacks sit behind dynamic world-age
    # boundaries (`invoke_callback`), so precompile their hot entry points explicitly.
    precompile(
        C.julia_sanitize,
        (
            LLVM.API.LLVMValueRef,
            LLVM.API.LLVMValueRef,
            LLVM.API.LLVMBuilderRef,
            LLVM.API.LLVMValueRef,
        ),
    )
    precompile(
        C.zero_allocation,
        (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMTypeRef, LLVM.API.LLVMValueRef, UInt8),
    )
    precompile(
        C.julia_allocator,
        (
            LLVM.API.LLVMBuilderRef,
            LLVM.API.LLVMTypeRef,
            LLVM.API.LLVMValueRef,
            LLVM.API.LLVMValueRef,
            UInt8,
            Ptr{LLVM.API.LLVMValueRef},
        ),
    )
    precompile(
        C.julia_deallocator,
        (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMValueRef),
    )
    precompile(
        C.julia_default_tape_type,
        (LLVM.API.LLVMContextRef,),
    )
    precompile(
        C.julia_post_cache_store,
        (LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef, Ptr{UInt64}),
    )
    precompile(
        C.fixup_return,
        (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMValueRef),
    )
    precompile(
        C.julia_undef_value_for_type,
        (LLVM.API.LLVMModuleRef, LLVM.API.LLVMTypeRef, UInt8),
    )
    precompile(
        C.shadow_alloc_rewrite,
        (
            LLVM.API.LLVMValueRef,
            API.EnzymeGradientUtilsRef,
            LLVM.API.LLVMValueRef,
            UInt64,
            LLVM.API.LLVMValueRef,
            UInt8,
        ),
    )
    precompile(
        C.array_shadow_handler,
        (
            LLVM.API.LLVMBuilderRef,
            LLVM.API.LLVMValueRef,
            Csize_t,
            Ptr{LLVM.API.LLVMValueRef},
            API.EnzymeGradientUtilsRef,
        ),
    )
    Value = C.LLVM.Value
    IRBuilder = C.LLVM.IRBuilder
    CallInst = C.LLVM.CallInst
    GradientUtils = C.GradientUtils
    Out = Ptr{C.LLVM.API.LLVMValueRef}
    precompile(C.enzyme_custom_augfwd, (IRBuilder, CallInst, GradientUtils, Out, Out, Out))
    precompile(C.enzyme_custom_common_rev, (Bool, IRBuilder, CallInst, GradientUtils, Out, Out, Value))
    precompile(C.enzyme_custom_rev, (IRBuilder, CallInst, GradientUtils, Value))
    precompile(C.enzyme_custom_diffuse, (CallInst, GradientUtils, Value, Bool, API.CDerivativeMode))
    # The check for arrays that a function overwrites under one name and reads under another.
    precompile(C.overwritten_read_fwd, (IRBuilder, CallInst, GradientUtils, Out, Out))
    precompile(C.overwritten_read_augfwd, (IRBuilder, CallInst, GradientUtils, Out, Out, Out))
    precompile(C.overwritten_read_rev, (IRBuilder, CallInst, GradientUtils, Any))
    precompile(C.range_note_fwd, (IRBuilder, CallInst, GradientUtils, Out, Out))
    precompile(C.range_note_augfwd, (IRBuilder, CallInst, GradientUtils, Out, Out, Out))
    precompile(C.range_note_rev, (IRBuilder, CallInst, GradientUtils, Any))
    # What a derivative with a `catch` block is given, and what it calls at the end of one.
    precompile(C.raise_swallowed_errors!, (C.LLVM.Module,))
    precompile(C.swallowed_error, (Int,))
    precompile(C.raise_swallowed_error, (Any,))
    precompile(C.remove_unread_try_slots!, (C.LLVM.Module, Bool))
    precompile(C.exception_edges!, (C.LLVM.Module, Bool, Bool))
    # Behind a barrier for inference (`look_for_parts`).
    precompile(C.find_parts, (C.KnownFunctions, C.PartsKey))
    precompile(C.unmark_lost_updates!, (C.LLVM.Module,))
    precompile(C.raise_lost_update, ())
    precompile(C.raise_unknown_change, ())
    precompile(C.lost_shadows, (Any, Any, Any, Int))
    precompile(C.lost_derivative, (Any,))
    precompile(C.jl_array_grow_end_augfwd, (IRBuilder, CallInst, GradientUtils, Out, Out, Out))
    precompile(C.jl_array_grow_end_rev, (IRBuilder, CallInst, GradientUtils, Any))
    precompile(C.arraycopy_common, (Bool, IRBuilder, CallInst, Any, GradientUtils, Any, EnzymeContext))
    for post in (C.post_arraycopy_memset, C.post_copy_zero_references, C.post_copy_keep_references)
        precompile(
            Core.kwcall,
            (
                @NamedTuple{postprocess_const::typeof(post)}, typeof(C.batch_call_same_with_inverted_arg_if_active!),
                IRBuilder, GradientUtils, CallInst, Vector{Value}, Vector{API.CValueType}, Bool, String,
            ),
        )
    end
    precompile(Core.kwcall, (@NamedTuple{path::Vector{Cuint}}, typeof(C.tape_uses), C.ReferenceReads, Value))
    precompile(C.StackUnreadCallRecords(nothing), (C.LLVM.Module,))
    precompile(C.sink_adjoint_initializers!, (C.LLVM.Function,))
    precompile(C.BudgetMathLoops(Tuple{C.LLVM.CallBase, Int}[]), (C.LLVM.Function, C.LLVM.FunctionAnalysisManager))
    # `codeinst` calls `_codeinst_impl` across a dynamic world-age boundary
    # (`_invoke_current_world`), so precompile it explicitly for custom rules.
    precompile(
        Compiler._codeinst_impl,
        (Core.MethodInstance, UInt),
    )
    # `typetree` is invoked via `Core._call_in_world_total` in `typetree_in_world`.
    # Pass concrete type arguments so `precompile` populates each `@nospecialize`
    # method's single unspecialized entry.
    precompile(Enzyme.typetree, (Type{Tuple{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable))
    precompile(Enzyme.typetree_inner, (Type{Tuple{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable))
    precompile(
        Enzyme.typetree_inner,
        (Type{Ptr{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
    )
    @static if VERSION < v"1.11-"
        precompile(
            Enzyme.typetree_inner,
            (Type{Vector{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
        )
    else
        precompile(
            Enzyme.typetree_inner,
            (Type{Memory{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
        )
        precompile(
            Enzyme.typetree_inner,
            (Type{MemoryRef{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
        )
    end
    precompile(
        Compiler.Interpreter.codeinst_entry,
        (Core.CodeInstance,),
    )
    # `julia_error` sits behind `@callback_cfunction` (`invoke_callback`) and handles
    # soft-error/no-shadow recovery during `EnzymeCreatePrimalAndGradient`.
    precompile(
        Compiler.julia_error,
        (
            Cstring,
            LLVM.API.LLVMValueRef,
            API.ErrorType,
            Ptr{Cvoid},
            LLVM.API.LLVMValueRef,
            LLVM.API.LLVMBuilderRef,
        ),
    )
    precompile(
        Compiler.julia_error,
        (
            String,
            LLVM.API.LLVMValueRef,
            API.ErrorType,
            Ptr{Cvoid},
            LLVM.API.LLVMValueRef,
            LLVM.API.LLVMBuilderRef,
            EnzymeContext,
        ),
    )
    return nothing
end

# Ask for these specializations before the first derivative. When Julia 1.10 infers them
# while compiling the rest of the interpreter it can cache only their return types. A
# later `precompile` then succeeds but leaves each new session to compile them again.
@static if VERSION < v"1.11-"
    @setup_workload begin
        CC = Core.Compiler
        interp = Compiler.Interpreter.EnzymeInterpreter{Nothing}
        for state in (CC.InferenceState, CC.IRInterpretationState)
            precompile(CC.abstract_call, (interp, CC.ArgInfo, CC.StmtInfo, state, Int))
        end
        precompile(CC.abstract_apply, (interp, Vector{Any}, CC.StmtInfo, CC.InferenceState, Int))
        precompile(
            CC.abstract_call_method_with_const_args,
            (interp, CC.MethodCallResult, Any, CC.ArgInfo, CC.StmtInfo, Core.MethodMatch, CC.InferenceState, Nothing),
        )
    end
end

@setup_workload begin
    Compiler.JIT.prepare_entry_points!()
    Compiler.ensure_compiler_init!()
end

@compiler_workload

# A derivative in a kernel. The methods with which Enzyme compiles one (`compiler/kernel_rules.jl`)
# apply to jobs and to an interpreter of GPUCompiler, so Julia discards what the image of
# GPUCompiler holds for these. Without this workload each session that compiles a kernel, also one
# without a derivative, compiles that code again. Nothing here runs the kernel or needs a device.
# Enzyme does not load if a workload fails, so this one keeps to the Julia versions it is tested on.
@static if VERSION < v"1.14-"
    # The parameters of a back-end that leaves everything to the defaults of GPUCompiler.
    struct WorkloadKernelParams <: GPUCompiler.AbstractCompilerParams end

    @setup_workload begin
        kernel_module = @eval module $(gensym())
        using ..Enzyme: Active, Const, Reverse, autodiff_deferred
        @inline branched(x) = x > 1 ? x * x : 3 * x
        kernel(out, x) = (unsafe_store!(out, branched(x)); nothing)
        function kernel_slope(out, x)
            slope = autodiff_deferred(Reverse, Const(branched), Active, Active(x))[1][1]
            unsafe_store!(out, slope)
            return nothing
        end
        end
        config = GPUCompiler.CompilerConfig(
            GPUCompiler.SPIRVCompilerTarget(), WorkloadKernelParams(); kernel = true, libraries = false, validate = false,
        )

        # As in `compiler_workload`: these derivatives serve no other purpose, and the caches they
        # fill must not get into the image.
        Compiler.RetainDerivatives[] = false
        Compiler.MarkImages[] = false
        PrecompileTools.@compile_workload begin
            for f in (kernel_module.kernel, kernel_module.kernel_slope)
                source = GPUCompiler.methodinstance(typeof(f), Tuple{Ptr{Float64}, Float64})
                GPUCompiler.JuliaContext() do ctx
                    mod, _ = GPUCompiler.compile(:llvm, GPUCompiler.CompilerJob(source, config))
                    LLVM.dispose(mod)
                end
            end
        end
        Compiler.RetainDerivatives[] = true
        Compiler.MarkImages[] = true
        Compiler.clear_caches!()
    end
end

# `make_zero` of values whose types are known only at run time: the code all structs share.
@setup_workload begin
    for copy_if_inactive in (Val(false), Val(true))
        EnzymeCore.make_zero(Any[Ref{Any}([1.0])], copy_if_inactive)
        precompile(Compiler.make_zero_struct_shared, (Type, IdDict{Any, Any}, Any, typeof(copy_if_inactive)))
    end
    # Both calls keep what they learn about a type's activity, as the workload above does, and
    # that must not get into the image either.
    Compiler.clear_caches!()
end

# A derivative taken from a package image spends its first call on nothing but this, so have it
# compiled.
@setup_workload begin
    precompile(Compiler.retention_conditions, ())
    precompile(Compiler.retained_result, (Compiler.RetainedDerivatives, Compiler.CompilerJob))
    precompile(Compiler.materialize_retained, (Compiler.RetainedDerivative,))
    precompile(Compiler.track_retained_validity, (Compiler.CompileResult{Ptr{Cvoid}, Ptr{Cvoid}}, UInt))
    precompile(Compiler.first_call_of_thunk, (Compiler.LazyThunk,))
    precompile(Compiler.first_call_of_thunk, (Compiler.LazySplitThunks,))
    precompile(Compiler.compile_lazy_thunk!, (Compiler.LazyThunk,))
    precompile(Compiler.compile_lazy_thunk!, (Compiler.LazySplitThunks,))
    precompile(Compiler.lazy_compilation, (Compiler.CompilerJob, Compiler.RetainedDerivatives))
end

# The check of a call's other arguments before its derivative is compiled, once for their types
# (`try_disjoint_derivative`). The same code serves all types.
@setup_workload begin
    precompile(Compiler.first_disjoint_trial!, (Compiler.DisjointTrial, Any, Any))
end

# The JIT takes C entry points for these. The workload takes no derivative that uses a pool.
@setup_workload begin
    precompile(Compiler.tape_pool_malloc, (Csize_t,))
    precompile(Compiler.tape_pool_free, (Ptr{Cvoid},))
    precompile(Compiler.tape_scope_enter, (Ptr{UInt},))
    precompile(Compiler.tape_scope_malloc, (Csize_t, Ptr{UInt}))
    precompile(Compiler.reset_tape_pool!, ())
    precompile(Compiler.tracked_tape_take, (Any,))
    precompile(Compiler.tracked_tape_give, (Any,))
    precompile(Compiler.tracked_tape_copy, (Any, Any, Csize_t))
    precompile(Compiler.reset_tracked_tape_pool!, ())
end

# The first derivative that shares the derivative of a callee (repair
# `shared_callee_derivatives`) spends its compilation on these as well. No derivative is
# shared while an image is written, so the workload above does not reach them.
@setup_workload begin
    LLVMFunction = Compiler.LLVM.Function
    LLVMModule = Compiler.LLVM.Module
    precompile(Compiler.shared_callee_conditions, ())
    precompile(Compiler.shares_callee_derivatives, (Compiler.CompilerJob, EnzymeContext))
    precompile(Compiler.mark_shared_callee!, (Compiler.HandlerState, LLVMFunction, Core.MethodInstance, Type, EnzymeContext))
    precompile(Compiler.restore_shared_callee_linkage!, (LLVMModule,))
    precompile(Compiler.keep_context_free_shared_callees!, (LLVMModule,))
    precompile(Compiler.strip_shared_callee_marks!, (LLVMModule,))
    precompile(Compiler.annotate_shared_callee_calls!, (LLVMModule,))
    precompile(
        Compiler.shared_callee_key,
        (
            LLVMFunction, Bool, API.CDIFFE_TYPE, Ptr{API.CDIFFE_TYPE}, Csize_t, UInt8, UInt8, UInt8,
            Ptr{UInt8}, Ptr{UInt8}, Csize_t, UInt8, UInt8, UInt8, UInt8, UInt8,
        ),
    )
    precompile(Compiler.shared_callee_use, (LLVMFunction, Compiler.SharedCalleeKey, EnzymeContext))
    precompile(Compiler.try_define_shared_callee!, (LLVMFunction, Compiler.SharedCalleeKey, EnzymeContext))
    precompile(Compiler.define_shared_callee!, (LLVMFunction, Compiler.SharedCalleeKey, EnzymeContext))
    precompile(Compiler.import_shared_callee!, (LLVMFunction, Compiler.SharedCalleeDerivative, EnzymeContext))
    precompile(Compiler.publish_defined_shared_callees!, (LLVMModule, Compiler.LLVM.JITDylib, UInt))
    precompile(Compiler.shared_callee_findings, (LLVMModule, Vector{Compiler.DefinedSharedCallee}))
    precompile(Compiler.shared_callee_declarations, (LLVMModule, Vector{Pair{String, Ptr{Cvoid}}}))
    precompile(Compiler.track_validity, (Vector{Any},))
    precompile(Compiler.track_validity, (Vector{Any}, Vector{Any}, UInt))
    precompile(
        Compiler.external_augmented,
        (
            Compiler.LLVM.API.LLVMValueRef, API.CDIFFE_TYPE, Ptr{API.CDIFFE_TYPE}, Csize_t, UInt8, UInt8,
            UInt8, Ptr{UInt8}, Ptr{UInt8}, Csize_t, UInt8, UInt8, Cuint, UInt8, UInt8,
            Ptr{API.CExternalAugmentedReturn},
        ),
    )
    precompile(
        Compiler.external_gradient,
        (
            Compiler.LLVM.API.LLVMValueRef, API.CDIFFE_TYPE, Ptr{API.CDIFFE_TYPE}, Csize_t, UInt8, UInt8,
            API.CDerivativeMode, UInt8, Ptr{UInt8}, UInt8, UInt8, Cuint, UInt8, UInt8,
            Compiler.LLVM.API.LLVMTypeRef, Compiler.LLVM.API.LLVMValueRef,
        ),
    )
end

# The search for arrays that an argument reaches through another object: what it takes to compile the first
# such derivative, and its walks at run time for a vector of vectors.
@setup_workload begin
    precompile(
        Compiler.raise_behind_objects!,
        (LLVM.IRBuilder, Compiler.GradientUtils, LLVM.CallInst, Vector{Compiler.LatePair}, Compiler.OverwriteText),
    )
    precompile(Compiler.plan_behind, (Compiler.BuildReadNode, Int, Bool))
    precompile(Compiler.enter_overwrites_behind, (Any, Ptr{Int}, Int, Ptr{UInt}, Int))
    precompile(Compiler.enter_overwrites_between, (Any, Ptr{Int}, Any, Ptr{Int}))
    precompile(Compiler.overwrites_behind, (Compiler.DisjointWalks, Vector{Vector{Float64}}))
    precompile(Compiler.walk_planned!, (Compiler.DisjointWalk, Vector{Vector{Float64}}, Compiler.ConstReadNode))
    precompile(Compiler.walk_planned!, (Compiler.DisjointWalk, Vector{Float64}, Compiler.ConstReadNode))
end
