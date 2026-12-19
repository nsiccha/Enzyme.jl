using Enzyme, Test
using Enzyme: LLVM

const C = Enzyme.Compiler

features_with(sign, features) = filter(startswith(sign), split(features, ','; keepempty = false))

# The assembly of the sum of two vectors of 64 bytes, for a CPU with that name and features.
function vector_sum_assembly(cpu, features)
    return LLVM.@dispose ctx = LLVM.Context() begin
        mod = parse(
            LLVM.Module,
            """
            define <8 x double> @vector_sum(<8 x double> %x, <8 x double> %y) {
              %sum = fadd <8 x double> %x, %y
              ret <8 x double> %sum
            }
            """
        )
        triple = LLVM.triple(C.JIT.get_jit())
        tm = LLVM.TargetMachine(LLVM.Target(; triple), triple; cpu, features)
        try
            String(LLVM.emit(tm, mod, LLVM.API.LLVMAssemblyFile))
        finally
            LLVM.dispose(tm)
            LLVM.dispose(mod)
        end
    end
end

@testset "absent features follow the present ones" begin
    @test C.with_absent_features("+a,+b", "-c,+a,-d,+b") == "+a,+b,-c,-d"
    # A string that names them already, as Julia's does before 1.13, stays as it is.
    @test C.with_absent_features("+a,+b,-c,-d", "-c,+a,-d,+b") == "+a,+b,-c,-d"
    # What the string says about a feature stands.
    @test C.with_absent_features("+a,+b", "-b,+a") == "+a,+b"
    # A name that another one starts with is a feature of its own.
    @test C.with_absent_features("+avx512f16", "-avx512f") == "+avx512f16,-avx512f"
    @test C.with_absent_features("", "-a,+b,-c") == "-a,-c"
    @test C.with_absent_features("+a", "") == "+a"
    @test C.with_absent_features("", "") == ""
end

@testset "the features of this CPU" begin
    features = C.cpu_features()
    host = LLVM.host_cpu_features()
    julia = ccall(:jl_get_cpu_features, String, ())
    @test features_with('+', features) == features_with('+', julia)
    if Sys.ARCH !== :riscv64
        @test issubset(features_with('-', host), features_with('-', features))
        signs = first.(split(features, ','; keepempty = false))
        @test issorted(signs; by = ==('-'))
    end
    @test startswith(C.retention_conditions(), string(C.cpu_name(), '|', features, '|'))
end

# A virtual machine can report a CPU that has AVX-512 and hide AVX-512. The CPU's name alone
# makes LLVM use it.
if Sys.ARCH === :x86_64
    @testset "AVX-512 that the CPU's name implies and the machine hides" begin
        hidden(feature) = contains(feature, r"^[+-](avx512|avx10|evex512)")
        visible = filter(!hidden, split(LLVM.host_cpu_features(), ','; keepempty = false))
        host = join([visible; "-avx512f"; "-avx512vl"; "-avx512bw"; "-avx512dq"], ',')
        # As Julia 1.13 lists them.
        present = join(features_with('+', host), ',')
        for cpu in ("skylake-avx512", "sapphirerapids")
            @test contains(vector_sum_assembly(cpu, present), "zmm")
            @test !contains(vector_sum_assembly(cpu, C.with_absent_features(present, host)), "zmm")
        end
        # Where the machine offers it, it is used.
        offered = C.with_absent_features(present * ",+avx512f", join(visible, ','))
        @test contains(vector_sum_assembly("sapphirerapids", offered), "zmm")
    end
end
