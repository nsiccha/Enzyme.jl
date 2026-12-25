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
                $PrecompileTools.@compile_workload begin
                    $Enzyme.autodiff($Enzyme.Reverse, precompile_module.f, $Enzyme.Active(2.0))
                    $Enzyme.autodiff($Enzyme.Reverse, precompile_module.g, $Enzyme.Active(2.0))
                end
                $Enzyme.Compiler.RetainDerivatives[] = true

                # Everything the workload cached belongs to this process: thunks are held as JIT
                # addresses, the rule and activity memos are keyed on worlds that mean nothing
                # once the image is loaded elsewhere. Serializing them hands every session that
                # loads the image a cache it must not use, so drop them and leave it with none.
                $Enzyme.Compiler.clear_caches!()
            end
        end
    )
end

# `__init__` sets up the JIT of a loaded Enzyme, and it has not run in the process that writes
# Enzyme's own image. An extension's image is written with Enzyme loaded, so this stays out of
# the macro: running it a second time there would make a second JIT.
@setup_workload begin
    Compiler.JIT.setup_globals()
end

@compiler_workload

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

# Enzyme makes C entry points for these as it loads (`JIT.__init__`), which would compile them
# then. The workload takes no derivative that uses a pool.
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
    precompile(Compiler.raise_behind_objects!, (LLVM.IRBuilder, Compiler.GradientUtils, LLVM.CallInst, Vector{Compiler.LatePair}))
    precompile(Compiler.plan_behind, (LLVM.Argument, Int, Bool, Compiler.EnzymeContext))
    precompile(Compiler.store_overwrites_behind, (Vector{Vector{Float64}}, Ptr{Int}, Bool, Ptr{UInt}, Int))
    precompile(
        Compiler.store_overwrites_between,
        (Vector{Vector{Float64}}, Ptr{Int}, Vector{Vector{Float64}}, Ptr{Int}, Ptr{UInt}),
    )
    precompile(Compiler.walk_planned!, (Compiler.DisjointWalk, Vector{Vector{Float64}}, Compiler.ConstReadNode))
    precompile(Compiler.walk_planned!, (Compiler.DisjointWalk, Vector{Float64}, Compiler.ConstReadNode))
end
