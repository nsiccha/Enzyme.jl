# Rules in a derivative that is linked into a kernel (`autodiff_deferred` in the kernel).
#
# The function to differentiate is compiled with the job of the back-end that compiles the kernel,
# so that it gets the kernel's methods, passes and error reports. That job knows nothing about
# rules, and inlines a function that has one like any other: only the code of the function was left
# to differentiate, and the rule was ignored without an error. `kernel_rule_config` wraps the job.
# The wrapped one is compiled in the same way, except that its interpreter leaves the calls that
# have a rule alone (`Interpreter.KernelInterpreter`). The rules themselves are compiled with it
# too: compiled for the host, they use its runtime, which a kernel does not have.

"""
    KernelRuleParams(params, forward)

The parameters of a back-end's compiler job, for a job that keeps the calls with a rule for
forward or for reverse mode. Used with an [`EnzymeTarget`](@ref) around the back-end's target, so
that no method of a back-end applies to the job by itself (see [`KERNEL_JOB_HOOKS`](@ref)).
"""
struct KernelRuleParams{Params <: AbstractCompilerParams} <: AbstractCompilerParams
    params::Params
    forward::Bool
end

const KernelRuleJob = CompilerJob{<:EnzymeTarget, <:KernelRuleParams}

# A derivative inside such a function is one of the kernel, as the function is.
GPUCompiler.nest_params(params::AbstractEnzymeCompilerParams, parent::KernelRuleParams) =
    GPUCompiler.nest_params(params, parent.params)

# `config`, a back-end's, with the calls kept that have a rule under `mode`.
function kernel_rule_config(@nospecialize(config::CompilerConfig), mode::API.CDerivativeMode)
    return CompilerConfig(
        config;
        target = EnzymeTarget(config.target), params = KernelRuleParams(config.params, mode == API.DEM_ForwardMode)
    )
end

# The back-end's own job.
function backend_job(@nospecialize(job::KernelRuleJob))
    config = CompilerConfig(job.config; target = job.config.target.target, params = job.config.params.params)
    return CompilerJob(job.source, config, job.world)
end

"""
    KERNEL_JOB_HOOKS

The functions through which GPUCompiler asks a back-end how to compile a job. For a
`KernelRuleJob` each one asks the back-end about its own job. Those that GPUCompiler answers itself,
from the job's type or for its caches, are in [`GENERIC_JOB_HOOKS`](@ref): `test/kernel_rules.jl`
checks that every hook of the GPUCompiler in use is in one of the two lists.
"""
const KERNEL_JOB_HOOKS = (
    :can_safepoint, :can_throw, :can_vectorize, :device_libraries, :dump_native, :finish_ir!,
    :finish_linked_module!, :finish_module!, :finish_runtime_intrinsics!, :inference_params,
    :is_opaque_constant, :isintrinsic, :julia_ir_passes, :julia_reference_addrspace,
    :kernel_state_type, :legalize_device_ir!, :link_libraries!, :llvm_debug_info, :method_table,
    :method_table_view, :method_tables, :optimization_option, :optimization_options,
    :optimization_params, :optimize_module!, :pass_by_ref, :pass_by_value, :prepare_device_ir!,
    :prepare_job!, :process_entry!, :process_module!, :relocation_lowering,
    :relocation_table_pointer, :runtime_cstring_type, :runtime_module, :runtime_slug,
    :uses_exception_sites, :uses_julia_runtime, :valid_function_pointer, :validate_ir,
)

"""
    GENERIC_JOB_HOOKS

See [`KERNEL_JOB_HOOKS`](@ref).
"""
const GENERIC_JOB_HOOKS = (
    :cache_owner, :cache_view, :can_persist_results, :ci_cache, :ci_cache_token, :compile_kernel,
    :compiler_world, :get_interpreter, :job_code_instance,
)

# The argument types after the job, of each method of `hook` that GPUCompiler has for all jobs.
function hook_arguments(@nospecialize(hook))
    arguments = Any[]
    for method in methods(hook)
        sig = Base.unwrap_unionall(method.sig)::DataType
        length(sig.parameters) >= 2 && sig.parameters[2] === CompilerJob || continue
        push!(arguments, sig.parameters[3:end])
    end
    return arguments
end

for name in KERNEL_JOB_HOOKS
    isdefined(GPUCompiler, name) || continue
    for types in hook_arguments(getfield(GPUCompiler, name))
        args = [Symbol(:arg, i) for i in eachindex(types)]
        typed = [:($arg::$T) for (arg, T) in zip(args, types)]
        call = :(GPUCompiler.$name(backend_job(job), $(args...)))
        if name === :device_libraries
            # Of a job of unknown type, Julia infers code that lists the functions of the runtime,
            # which a method of another package can discard, and this method with it.
            call = :(Base.inferencebarrier(GPUCompiler.$name)(backend_job(job), $(args...))::Tuple)
        end
        @eval GPUCompiler.$name(@nospecialize(job::KernelRuleJob), $(typed...)) = $call
    end
end

# Enzyme compiles a job for an `EnzymeTarget` as a derivative. This one is for a function that is
# compiled as it is. GPUCompiler 1 compiles the runtime library of a device program with it.
# Julia does not infer the call, as above: it knows no more of the job than that it is one.
GPUCompiler.compile_unhooked(output::Symbol, @nospecialize(job::KernelRuleJob); kwargs...) =
    Base.inferencebarrier(invoke)(GPUCompiler.compile_unhooked, Tuple{Symbol, CompilerJob}, output, job; kwargs...)::Tuple

# What separates the code inferred for `job` from other code: what separates the back-end's, and
# the rules that calls were kept for.
struct KernelRuleOwner
    backend::Any
    forward::Bool
    rules::Tuple
    inactive_rules::Tuple
end
function kernel_rule_owner(@nospecialize(job::KernelRuleJob), @nospecialize(backend))
    forward = job.config.params.forward
    rules = if forward
        Interpreter.get_rule_signatures(EnzymeRules.forward, Tuple{<:EnzymeRules.FwdConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, job.world)
    else
        Interpreter.get_rule_signatures(EnzymeRules.augmented_primal, Tuple{<:EnzymeRules.RevConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, job.world)
    end
    inactive_rules = Interpreter.get_rule_signatures(EnzymeRules.inactive, Tuple{Vararg{Any}}, job.world)
    return KernelRuleOwner(backend, forward, (rules...,), (inactive_rules...,))
end

@static if HAS_GPUCOMPILER_2
    # On Julia 1.10 this is the key of the job's `CodeCache`.
    GPUCompiler.cache_owner(@nospecialize(job::KernelRuleJob)) =
        kernel_rule_owner(job, GPUCompiler.cache_owner(backend_job(job)))
elseif VERSION >= v"1.11.0-DEV.1552"
    GPUCompiler.ci_cache_token(@nospecialize(job::KernelRuleJob)) =
        kernel_rule_owner(job, GPUCompiler.ci_cache_token(backend_job(job)))
else
    const KernelRuleCaches = Dict{KernelRuleOwner, GPUCompiler.CodeCache}()
    const KernelRuleCachesLock = ReentrantLock()
    function GPUCompiler.ci_cache(@nospecialize(job::KernelRuleJob))
        owner = kernel_rule_owner(job, backend_job(job).config)
        return @lock KernelRuleCachesLock get!(GPUCompiler.CodeCache, KernelRuleCaches, owner)
    end
end

function GPUCompiler.get_interpreter(@nospecialize(job::KernelRuleJob))
    interp = GPUCompiler.get_interpreter(backend_job(job))
    if !(interp isa GPUCompiler.GPUInterpreter)
        error("Enzyme cannot apply custom rules in a kernel that is compiled with an interpreter of type $(typeof(interp))")
    end
    method_table_view = Interpreter.KernelRuleView(interp.method_table_view, job.config.params.forward)
    @static if HAS_GPUCOMPILER_2 && VERSION >= v"1.11.0-DEV.1552"
        return GPUCompiler.GPUInterpreter(interp; method_table_view, owner = GPUCompiler.cache_owner(job))
    elseif HAS_GPUCOMPILER_2
        return GPUCompiler.GPUInterpreter(interp; method_table_view, code_cache = GPUCompiler.get_code_cache(job))
    elseif VERSION >= v"1.11.0-DEV.1552"
        return GPUCompiler.GPUInterpreter(interp; method_table_view, token = GPUCompiler.ci_cache_token(job))
    else
        return GPUCompiler.GPUInterpreter(interp; method_table_view, code_cache = GPUCompiler.ci_cache(job))
    end
end

"""
    KernelContext(config, interp)

What the functions that Enzyme adds to a derivative in a kernel are compiled with, such as the
rules: the configuration of the function that is differentiated (see
[`kernel_rule_config`](@ref)), and the interpreter of its derivative.
"""
struct KernelContext
    config::Any
    interp::Any
end

# The kernel's own method for what `mi` calls, if it has one.
function kernel_method(mi::Core.MethodInstance, @nospecialize(view), world::UInt)
    sig = mi.specTypes
    sig isa DataType || return mi
    found = my_methodinstance(view, sig.parameters[1], Tuple{sig.parameters[2:end]...}, world)
    return found === nothing ? mi : found
end

"""
    host_function_job(mode, mi, world)

The job that compiles the function `mi`, which Enzyme adds to a derivative for the host, such as a
rule. See [`kernel_function_job`](@ref) for a derivative that is linked into a kernel.
"""
function host_function_job(mode::API.CDerivativeMode, mi::Core.MethodInstance, world::UInt)
    target = DefaultCompilerTarget()
    params = PrimalCompilerParams(mode)
    return CompilerJob(mi, CompilerConfig(target, params; kernel = false, libraries = true, toplevel = true, optimize = false, cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc), world)
end

"""
    kernel_function_job(kernel, mi, world)

The job that compiles the function `mi`, which Enzyme adds to a derivative that is linked into
`kernel`, such as a rule. If the kernel has its own method for the call, it compiles that one.
"""
function kernel_function_job(kernel::KernelContext, mi::Core.MethodInstance, world::UInt)
    source = kernel_method(mi, Core.Compiler.method_table(kernel.interp), world)
    return CompilerJob(source, kernel.config::CompilerConfig, world)
end

"""
    added_function_return_type(mode, mi)::Type

What the function `mi` returns, as inferred for the job that compiles it: the
[`kernel_function_job`](@ref) or the [`host_function_job`](@ref).
"""
function added_function_return_type(mode::API.CDerivativeMode, mi::Core.MethodInstance)::Type
    enzyme_ctx = enzyme_context()
    kernel = enzyme_ctx.kernel
    if kernel isa KernelContext
        job = kernel_function_job(kernel, mi, enzyme_ctx.world)
        return return_type(GPUCompiler.get_interpreter(job), job.source)
    end
    return return_type(GPUCompiler.get_interpreter(host_function_job(mode, mi, enzyme_ctx.world)), mi)
end
