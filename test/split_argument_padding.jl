using Enzyme, LLVM, Test

# Keep one component of the varargs tuple addressable while reading a
# scalar and a separately rooted constant array from the next component.
@noinline split_component(p) = p.x[p.index]

@noinline function split_arg_product(args...)
    p, data = args
    return split_component(p) * data.y[1] + p.x[2] * data.scale
end

split_arg_loss(x, data) = split_arg_product((x = x, index = 1), data)

@testset "Static Reverse through a tuple of split arguments" begin
    x = [2.0, 4.0]
    dx = zero(x)
    data = (y = [3.0, 5.0], scale = 7.0)
    _, value = autodiff(ReverseWithPrimal, split_arg_loss, Active, Duplicated(x, dx), Const(data))
    @test value == 34.0
    @test dx == [3.0, 7.0]
    @test x == [2.0, 4.0]
    @test data.y == [3.0, 5.0]
end

# Whether SROA exposes a padding word as an integer load varies with
# optimization. Check the copy before that pass, including the case where
# Julia has removed the last tracked word from the data buffer.
function check_padding_copy()
    return LLVM.Context() do _
        T = Tuple{Vector{Float64}, Float64, Vector{Float64}, Float64, Vector{Float64}}
        @test sizeof(T) == 40
        bytes = Enzyme.Compiler.shrinks_split_values() ? 32 : 40
        ir = """
        target datalayout = "e-m:e-i64:64-n8:16:32:64-S128-ni:10:11:12:13"
        declare void @llvm.memcpy.p0.p11.i64(ptr, ptr addrspace(11), i64, i1 immarg)
        define void @pack(ptr addrspace(11) %data, ptr addrspace(11) %roots, ptr %out) {
          %buf = alloca [48 x i8], align 1
          %dst = getelementptr i8, ptr %buf, i64 8
          call void @llvm.memcpy.p0.p11.i64(ptr %dst, ptr addrspace(11) %data, i64 $bytes, i1 false)
          call void @llvm.memcpy.p0.p11.i64(ptr %dst, ptr addrspace(11) %data, i64 $bytes, i1 true)
          call void @llvm.memcpy.p0.p11.i64(ptr %dst, ptr addrspace(11) %data, i64 8, i1 false)
          call void @llvm.memcpy.p0.p11.i64(ptr %out, ptr addrspace(11) %data, i64 $bytes, i1 false)
          call void @llvm.memcpy.p0.p11.i64(ptr %dst, ptr addrspace(11) %roots, i64 $bytes, i1 false)
          ret void
        }
        """
        mod = parse(LLVM.Module, ir)
        f = mod.functions["pack"]
        data, roots, out = f.parameters
        @test LLVM.verify(mod) === nothing
        Enzyme.Compiler.split_argument_copies!(data, T)
        @test LLVM.verify(mod) === nothing
        copies = Tuple[]
        for inst in first(f.blocks).instructions
            inst isa LLVM.CallInst || continue
            dst, src, len, vol = inst.arguments
            base, i = Enzyme.Compiler.get_base_and_offset(src)
            dest, j = Enzyme.Compiler.get_base_and_offset(dst)
            push!(copies, (base.name, i, dest.name, j, convert(Int, len), Enzyme.Compiler.is_zero(vol)))
        end
        @test copies == [
            ("data", 8, "buf", 16, 8, true),
            ("data", 24, "buf", 32, 8, true),
            ("data", 0, "buf", 8, bytes, false),
            ("data", 0, "buf", 8, 8, true),
            ("data", 0, "out", 0, bytes, true),
            ("roots", 0, "buf", 8, bytes, true),
        ]
    end
end
if VERSION >= v"1.12" && Sys.WORD_SIZE == 64
    @testset "Split argument copies omit only the unused root slots" begin
        check_padding_copy()
    end
end
