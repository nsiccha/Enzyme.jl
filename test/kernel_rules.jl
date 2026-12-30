# Custom rules in a derivative that is linked into a kernel. The tests here compile for a device
# without running anything; test/integration/OpenCL and test/cuda.jl run such kernels.
using Enzyme, LLVM, Test
using Enzyme: EnzymeRules
using GPUCompiler: GPUCompiler, CompilerConfig, CompilerJob

# GPUCompiler asks a back-end how to compile through functions of the job and of its target. The job
# with which Enzyme compiles the functions of a derivative in a kernel has types of its own, so each
# of these functions must be passed on to the back-end's job, or be listed as one that must not be.
# This fails if a new version of GPUCompiler has another one.
function interface_functions(T)
    documented = Base.Docs.meta(GPUCompiler)
    return filter(names(GPUCompiler; all = true)) do name
        # Julia 1.13 also lists names that the compiler made for functions.
        isdefined(GPUCompiler, name) && !startswith(String(name), "#") || return false
        f = getfield(GPUCompiler, name)
        f isa Function || return false
        return any(methods(f)) do method
            sig = Base.unwrap_unionall(method.sig)
            method.module === GPUCompiler && length(sig.parameters) >= 2 && sig.parameters[2] === T || return false
            # The other file also has the steps that link a library, which have no documentation.
            return endswith(String(method.file), "interface.jl") ||
                endswith(String(method.file), "devicelib.jl") && haskey(documented, Base.Docs.Binding(GPUCompiler, name))
        end
    end
end
@testset "every question to the back-end is passed on" begin
    known = (Enzyme.Compiler.KERNEL_JOB_HOOKS..., Enzyme.Compiler.GENERIC_JOB_HOOKS...)
    found = interface_functions(CompilerJob)
    @test :runtime_module in found
    @test isdefined(GPUCompiler, :device_libraries) == (:device_libraries in found)
    @test setdiff(found, known) == []
    of_target = interface_functions(GPUCompiler.AbstractCompilerTarget)
    @test :llvm_triple in of_target
    missed = filter(of_target) do name
        # The first method that applies to an `EnzymeTarget`, with any other arguments
        f = getfield(GPUCompiler, name)
        !any(m -> m.module === Enzyme.Compiler, methods(f))
    end
    # GPUCompiler names a file after the first, and `cache_owner` is made of the job's types.
    @test setdiff(missed, (:source_code, :cache_owner)) == []
end

# Compile the derivative of a kernel for a device, and return the names of the functions that the
# result still calls and its code.
module DeviceRuntime
    signal_exception() = return
    malloc(sz) = C_NULL
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end
struct RuleParams <: GPUCompiler.AbstractCompilerParams end
GPUCompiler.runtime_module(::CompilerJob{<:Any, RuleParams}) = DeviceRuntime
GPUCompiler.isintrinsic(::CompilerJob{<:Any, RuleParams}, name::String) = false
# GPUCompiler 1 keeps the compiled runtime library on the disk under a name that does not depend on
# the back-end. Without a name of its own, the one of these tests would be loaded by others.
if isdefined(GPUCompiler, :runtime_slug)
    const RUNTIME_NAME = "enzyme-kernel-rules-test-$(getpid())"
    GPUCompiler.runtime_slug(::CompilerJob{GPUCompiler.SPIRVCompilerTarget, RuleParams}) = RUNTIME_NAME
    atexit() do
        for name in readdir(GPUCompiler.compile_cache; join = true)
            occursin(RUNTIME_NAME, name) && rm(name; force = true)
        end
    end
end

function kernel_code(f, types...)
    target = GPUCompiler.SPIRVCompilerTarget()
    config = CompilerConfig(target, RuleParams(); kernel = false)
    job = CompilerJob(GPUCompiler.methodinstance(typeof(f), Tuple{types...}), config)
    return GPUCompiler.JuliaContext() do ctx
        string(first(GPUCompiler.compile(:llvm, job)))
    end
end

# The rules give 6, the code of the functions 2.
twice(x) = 2 * x
@noinline twice_kept(x) = 2 * x
for f in (:twice, :twice_kept)
    @eval begin
        EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof($f)}, ::Type{<:Active}, x::Active) =
            EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, nothing)
        EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof($f)}, d::Active, tape, x::Active) = (6 * d.val,)
        EnzymeRules.forward(::EnzymeRules.FwdConfig, ::Const{typeof($f)}, ::Type{<:Annotation}, x::Duplicated) = 6 * x.dval
    end
end
frozen(x) = 3 * x
EnzymeRules.inactive(::typeof(frozen), args...) = nothing

struct Reversed{F} end
(::Reversed{F})(x) where {F} = autodiff_deferred(Reverse, Const(F.instance), Active, Active(x))[1][1]
struct Forwarded{F} end
(::Forwarded{F})(x) where {F} = autodiff_deferred(Forward, Const(F.instance), Duplicated, Duplicated(x, one(x)))[1]
in_twice(x) = twice(x) + frozen(x)
in_twice_kept(x) = twice_kept(x) + frozen(x)

@testset "$(nameof(typeof(kernel))), $f" for f in (twice, twice_kept, in_twice, in_twice_kept),
        kernel in (Reversed{typeof(f)}(), Forwarded{typeof(f)}())
    ir = kernel_code(kernel, Float64)
    @test occursin("ret double 6.000000e+00", ir)
end

# A derivative in a function that is compiled for a derivative is one of the same kernel.
@testset "a derivative in a rule belongs to the kernel" begin
    params = Enzyme.Compiler.KernelRuleParams(RuleParams(), false)
    target = Enzyme.Compiler.EnzymeTarget(GPUCompiler.SPIRVCompilerTarget())
    @test GPUCompiler.nest_target(Enzyme.Compiler.EnzymeTarget(), target) === target
    enzyme_params = Enzyme.Compiler.EnzymeCompilerParams{RuleParams}
    @test hasmethod(GPUCompiler.nest_params, Tuple{enzyme_params, typeof(params)})
    @test which(GPUCompiler.nest_params, Tuple{enzyme_params, typeof(params)}).module === Enzyme.Compiler
end

# In a kernel, the kernel's own compilation links the runtime library. A derivative that is compiled
# as a whole program links it itself, so the functions of the library are compiled for its job.
positive(x) = x > 0 ? 2x : throw(DomainError(x))
@testset "a derivative that is a whole device program" begin
    config = CompilerConfig(
        GPUCompiler.SPIRVCompilerTarget(), RuleParams();
        kernel = false, toplevel = true, libraries = true, optimize = false, validate = false, only_entry = false, entry_abi = :specfunc,
    )
    job = CompilerJob(
        GPUCompiler.methodinstance(typeof(positive), Tuple{Float64}),
        Enzyme.Compiler.kernel_rule_config(config, Enzyme.API.DEM_ReverseModeCombined),
    )
    code = GPUCompiler.JuliaContext() do ctx
        string(first(Enzyme.Compiler.emit_unresolved_llvm(job)))
    end
    @test occursin(r"define [^\n]*gpu_report_exception", code)
    @test !occursin(r"declare [^\n]*gpu_report_exception", code)
end
