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

# `save` allocates in a function of its own, `f` frees, allocates again and lets a block grow.
const TYPED_POINTERS = LLVM.version() < v"17"
const BYTES = TYPED_POINTERS ? "i8*" : "ptr"
const NUMBER = TYPED_POINTERS ? "i64*" : "ptr"
as_number(name, block) = TYPED_POINTERS ? "$name = bitcast i8* $block to i64*" : "$name = getelementptr i8, ptr $block, i64 0"
const ALLOCATING_IR = """
target triple = "spirv64-unknown-unknown"
target datalayout = "$SPIRV_LAYOUT"
declare $BYTES @malloc(i64)
declare $BYTES @realloc($BYTES, i64)
declare void @free($BYTES)
define internal $BYTES @save(i64 %x, i64 %bytes) noinline {
  %block = call noalias nonnull $BYTES @malloc(i64 %bytes)
  $(as_number("%number", "%block"))
  store i64 %x, $NUMBER %number
  ret $BYTES %block
}
define i64 @f(i64 %x, i64 %bytes) {
  %a = call $BYTES @save(i64 %x, i64 %bytes)
  %b = call $BYTES @save(i64 7, i64 24)
  call void @free($BYTES %b)
  %c = call $BYTES @save(i64 5, i64 8)
  %d = call $BYTES @realloc($BYTES %a, i64 64)
  %e = call $BYTES @realloc($BYTES null, i64 8)
  call void @free($BYTES null)
  $(as_number("%cn", "%c"))
  $(as_number("%dn", "%d"))
  %cv = load i64, $NUMBER %cn
  %dv = load i64, $NUMBER %dn
  %reused = icmp eq $BYTES %b, %c
  %thousand = select i1 %reused, i64 1000, i64 0
  %sum = add i64 %cv, %dv
  %result = add i64 %sum, %thousand
  ret i64 %result
}
"""

@testset "saved values are on the stack of the work-item" begin
    ir = transform_ir(ALLOCATING_IR) do mod
        Enzyme.Compiler.save_on_stack!(mod, mod.functions["f"])
    end
    @test !occursin(r"call [^\n]*@(malloc|realloc|free)\(", ir)
    @test occursin("do not fit into $(Enzyme.Compiler.opencl_tape_bytes) bytes", ir)

    # Run it on the host, where an error does nothing and `f` then returns -1.
    # The functions are not `internal`: LLVM leaves out an internal function that nothing calls, and
    # Julia 1.10 crashes when a function of an `llvmcall` is missing.
    ir = replace(
        ir, r"target (triple|datalayout) = [^\n]*" => "", r"declare void @gpu_(\w+)\(([^)]*)\)[^\n]*" => s"define void @gpu_\1(\2) { ret void }",
        r"call void @llvm\.trap\(\)[^\n]*\n\s*unreachable" => "ret i64 -1",
    )
    run_f = @eval (x, bytes) -> Base.llvmcall(($ir, "f"), Int64, Tuple{Int64, Int64}, x, bytes)
    limit = Enzyme.Compiler.opencl_tape_bytes
    # `realloc` keeps the 11, and the 5 goes where `free` made room.
    @test all(bytes -> Base.invokelatest(run_f, 11, bytes) == 1016, (8, 16, limit - 200))
    # Too large alone, too large with what follows, and sizes with which a sum wraps around.
    @test all(bytes -> Base.invokelatest(run_f, 11, bytes) == -1, (limit + 1, limit - 16, -8, typemin(Int64), typemax(Int64)))
end

@testset "an allocation that has to outlive its function is an error" begin
    ir = transform_ir(Enzyme.Compiler.refuse_allocations!, ALLOCATING_IR)
    @test !occursin(r"@(malloc|realloc|free)\(", ir)
    @test occursin("a split reverse pass has to keep values", ir)
end

# `f` puts a `Const` array and an active one into a record, copies the record and passes the copy by
# reference, as a kernel does that calls a function which is not inlined. The address of the copy goes
# through a `getelementptr`, as that of a tuple's first element. The function copies the second array
# alone, and the sizes alone.
const ARRAY = TYPED_POINTERS ? "double addrspace(1)*" : "ptr addrspace(1)"
const RECORD = "{ $ARRAY, $ARRAY, [2 x i64] }"
const FIELD = TYPED_POINTERS ? "$ARRAY*" : "ptr"
const MEMCPY = TYPED_POINTERS ? "@llvm.memcpy.p0i8.p0i8.i64" : "@llvm.memcpy.p0.p0.i64"
pointer_to(type) = TYPED_POINTERS ? "$type*" : "ptr"
as_bytes(name, type, slot) = TYPED_POINTERS ? "$name = bitcast $type* $slot to i8*" : "$name = getelementptr i8, ptr $slot, i64 0"
const RECORD_IR = """
target triple = "spirv64-unknown-unknown"
target datalayout = "$SPIRV_LAYOUT"
declare void $MEMCPY($BYTES nocapture writeonly, $BYTES nocapture readonly, i64, i1 immarg)
define internal double @product($(pointer_to(RECORD)) nocapture readonly %record) noinline {
  %local = alloca [1 x $ARRAY], align 8
  %sizes = alloca [2 x i64], align 8
  $(as_bytes("%from", RECORD, "%record"))
  $(as_bytes("%to", "[1 x $ARRAY]", "%local"))
  $(as_bytes("%to_sizes", "[2 x i64]", "%sizes"))
  %from_second = getelementptr i8, $BYTES %from, i64 8
  %from_sizes = getelementptr i8, $BYTES %from, i64 16
  call void $MEMCPY($BYTES align 8 %to, $BYTES align 8 %from_second, i64 8, i1 false)
  call void $MEMCPY($BYTES align 8 %to_sizes, $BYTES align 8 %from_sizes, i64 16, i1 false)
  %first = getelementptr $RECORD, $(pointer_to(RECORD)) %record, i64 0, i32 0
  %weights = load $ARRAY, $FIELD %first
  %place = getelementptr [1 x $ARRAY], $(pointer_to("[1 x $ARRAY]")) %local, i64 0, i64 0
  %entries = load $ARRAY, $FIELD %place
  %w = load double, $ARRAY %weights
  %e = load double, $ARRAY %entries
  %p = fmul double %w, %e
  ret double %p
}
define double @f($ARRAY %weights, $ARRAY %entries) {
  %record = alloca $RECORD, align 8
  %copy = alloca [1 x $RECORD], align 8
  %first = getelementptr $RECORD, $(pointer_to(RECORD)) %record, i64 0, i32 0
  %second = getelementptr $RECORD, $(pointer_to(RECORD)) %record, i64 0, i32 1
  store $ARRAY %weights, $FIELD %first
  store $ARRAY %entries, $FIELD %second
  $(as_bytes("%from", RECORD, "%record"))
  $(as_bytes("%to", "[1 x $RECORD]", "%copy"))
  call void $MEMCPY($BYTES align 8 %to, $BYTES align 8 %from, i64 32, i1 false)
  %element = getelementptr [1 x $RECORD], $(pointer_to("[1 x $RECORD]")) %copy, i64 0, i64 0
  %p = call double @product($(pointer_to(RECORD)) %element)
  ret double %p
}
"""

@testset "a constant array of a kernel in a record beside an active one" begin
    world = Base.get_world_counter()
    for (weights, constant) in ((Enzyme.API.DFT_CONSTANT, true), (Enzyme.API.DFT_DUP_ARG, false))
        ir = transform_ir(RECORD_IR) do mod
            Enzyme.Compiler.split_record_copies!(mod, world, Enzyme.Compiler.EnzymeContext(world))
            activities = Enzyme.API.CDIFFE_TYPE[weights, Enzyme.API.DFT_DUP_ARG]
            Enzyme.Compiler.mark_constant_fields!(mod, mod.functions["f"], activities)
        end
        # The copy of the sizes stays as it is.
        @test count("call void @llvm.memcpy", ir) == 1
        @test occursin(r"call void @llvm\.memcpy.*%to_sizes", ir)
        lines = split(ir, '\n')
        line(text) = only(filter(contains(text), lines))
        @test occursin("enzyme_inactive", line("%weights = load")) == constant
        @test occursin("enzymejl_constant_field", line("store $ARRAY %weights")) == constant
        # The other field can hold a derivative.
        @test !occursin("enzyme_inactive", line("%entries = load"))
        @test !occursin("enzymejl_constant_field", line("store $ARRAY %entries"))
        # The pointers are copied one by one, both in `f` and the second in `product`. Only the
        # constant one gets a tag.
        copies = filter(l -> occursin("load $ARRAY", l) && !occursin("%weights =", l) && !occursin("%entries =", l), lines)
        @test length(copies) == 3
        @test count(contains("enzyme_inactive"), copies) == constant
    end
end

@testset "derivatives are added atomically into global memory only" begin
    ir = transform_ir(
        Enzyme.Compiler.add_plainly_to_private_memory!, """
        target triple = "spirv64-unknown-unknown"
        target datalayout = "$SPIRV_LAYOUT"
        define void @f($(TYPED_POINTERS ? "double*" : "ptr") %slot, $(TYPED_POINTERS ? "double addrspace(11)*" : "ptr addrspace(11)") %reference, $ARRAY %array, double %x) {
          %a = atomicrmw fadd $(TYPED_POINTERS ? "double*" : "ptr") %slot, double %x monotonic, align 8
          %b = atomicrmw fadd $(TYPED_POINTERS ? "double addrspace(11)*" : "ptr addrspace(11)") %reference, double %x monotonic, align 8
          %c = atomicrmw fadd $ARRAY %array, double %x monotonic, align 8
          ret void
        }
        """
    )
    @test count("atomicrmw", ir) == 1
    @test occursin("atomicrmw fadd $ARRAY %array", ir)
    @test count("= fadd double", ir) == 2
    @test count("store double", ir) == 2
end
