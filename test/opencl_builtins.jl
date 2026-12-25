# How Enzyme handles the OpenCL built-ins and the errors of a kernel that is compiled to SPIR-V.
# test/integration/OpenCL runs such kernels.
using Enzyme, LLVM, Test
using GPUCompiler: GPUCompiler

const SPIRV_LAYOUT = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"

@testset "names of the OpenCL built-ins" begin
    names = Enzyme.Compiler.opencl_math_names
    @test names["_Z3sind"] == "sin"
    @test names["_Z3sinf"] == "sinf"
    @test names["_Z3sinDh"] == "sinf"
    @test names["_Z3fmaddd"] == "fma"
    @test names["_Z3madfff"] == "fmaf"
    @test names["_Z5atan2dd"] == "atan2"
    @test names["_Z4powrdd"] == "pow"
    @test names["_Z4powndi"] == "powi"
    @test names["_Z5ldexpfi"] == "ldexpf"
end

function transform_ir(transform!, ir)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        transform!(mod)
        LLVM.verify(mod)
        string(mod)
    end
end

@testset "built-ins get the C name of their function" begin
    ir = transform_ir(
        Enzyme.Compiler.mark_opencl_builtins!, """
        target triple = "spirv64-unknown-unknown"
        declare double @_Z3sind(double)
        declare double @_Z5tanpid(double)
        define double @f(double %x) {
          %a = call double @_Z3sind(double %x)
          %b = call double @_Z5tanpid(double %a)
          ret double %b
        }
        """
    )
    @test occursin("\"enzyme_math\"=\"sin\"", ir)
    # Enzyme has no derivative of `tanpi`.
    @test !occursin("\"enzyme_math\"=\"tanpi\"", ir)
end

@testset "sincos becomes sin and cos" begin
    ir = transform_ir(
        Enzyme.Compiler.mark_opencl_builtins!, """
        target triple = "spirv64-unknown-unknown"
        declare double @_Z6sincosdPU3AS0Vd(double, double*)
        define double @f(double %x) {
          %p = alloca double
          %s = call double @_Z6sincosdPU3AS0Vd(double %x, double* %p)
          %c = load double, double* %p
          %r = fmul double %s, %c
          ret double %r
        }
        """
    )
    @test !occursin("sincos", ir)
    @test occursin("call double @_Z3cosd(double %x)", ir)
    @test occursin("call double @_Z3sind(double %x)", ir)
end

@testset "math functions of a derivative become built-ins" begin
    ir = transform_ir(
        Enzyme.Compiler.call_opencl_builtins!, """
        target triple = "spirv64-unknown-unknown"
        declare double @cosh(double)
        declare float @coshf(float)
        declare double @sinh(double, double)
        define double @f(double %x, float %y) {
          %a = call double @cosh(double %x)
          %b = call float @coshf(float %y)
          %c = fpext float %b to double
          %d = call double @sinh(double %a, double %c)
          ret double %d
        }
        """
    )
    @test occursin("call double @_Z4coshd(double %x)", ir)
    @test occursin("call float @_Z4coshf(float %y)", ir)
    @test !occursin("@cosh", ir)
    # Another function of that name, by its parameters.
    @test occursin(r"call double @sinh\(double %\w+, double %c\)", ir)
end

# A pretend backend that reports exceptions by the number of their site, as PoCL's does.
struct SiteParams <: GPUCompiler.AbstractCompilerParams end
struct NameParams <: GPUCompiler.AbstractCompilerParams end
@static if isdefined(GPUCompiler, :uses_exception_sites)
    GPUCompiler.uses_exception_sites(::GPUCompiler.CompilerJob{<:Any, SiteParams}) = true
end

function reported_error(params)
    target = GPUCompiler.SPIRVCompilerTarget()
    config = GPUCompiler.CompilerConfig(target, params; kernel = false, debug_level = 1)
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(identity), Tuple{Int}), config)
    return LLVM.Context() do ctx
        mod = LLVM.Module("spirv")
        mod.triple = "spirv64-unknown-unknown"
        mod.datalayout = SPIRV_LAYOUT
        f = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(f, "entry")))
            Enzyme.Compiler.emit_error(B, nothing, "boom", Enzyme.Compiler.EnzymeNoShadowError)
            LLVM.unreachable!(B)
        end
        Enzyme.Compiler.report_at_exception_sites!(job, mod)
        LLVM.verify(mod)
        string(mod)
    end
end

@testset "errors are reported the way the backend expects" begin
    ir = reported_error(NameParams())
    @test occursin("call void @gpu_report_exception(", ir)
    @test occursin("call void @gpu_signal_exception()", ir)
    @static if isdefined(GPUCompiler, :uses_exception_sites)
        ir = reported_error(SiteParams())
        @test occursin("call void @gpu_exception_site(", ir)
        @test occursin("EnzymeNoShadowError", ir)
        @test occursin("boom", ir)
        @test occursin("call void @llvm.trap()", ir)
        @test !occursin("gpu_report_exception", ir)
        @test !occursin("gpu_signal_exception", ir)
    end
end
