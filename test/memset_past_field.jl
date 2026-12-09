using Enzyme, Test

# LLVM zeroes or copies a run of adjacent fields of a record with one memset or memcpy,
# and may address it from an earlier field's pointer: in a ReactiveKernels context tuple
# on Julia 1.10, `getelementptr double, double* %field53, i64 12`, field 53's pointer plus
# 96 bytes, zeroing eight Float64 fields and a one-byte field. Type analysis gives a
# pointer to a field only that field's own bytes, so such an address had no type past the
# pointer, while the record held a type for every byte the call writes. libEnzyme stopped
# with `EnzymeNoTypeError` ("Cannot deduce type of memset", or "of copy"). It now reads the
# types from the record the address is a constant offset into.
#
# LLVM would split these records into registers in functions small enough to write down
# here, so the functions write the IR directly. Each record stores its own address in its
# Int64 field 0: SROA splits a record whose address does not escape field by field, even
# when every access is `volatile`, and the memset or memcpy with it. The run starts one
# double past field 1, which sits at offset 8: LLVM folds a run addressed from field 0
# into an address from the record itself, which was always typed. Each run mixes two
# Float64 fields and an Int8 field, so the call is split by type: the Float64 bytes must
# be handled as floats for the gradients below to come out right.

past_field_ptr(T) = VERSION >= v"1.12" ? "ptr" : "$T*"

function past_field_memset_ir()
    rec = "{ i64, double, double, double, i8 }"
    recp = past_field_ptr(rec)
    ip = past_field_ptr("i64")
    dp = past_field_ptr("double")
    bp = past_field_ptr("i8")
    memset = VERSION >= v"1.12" ? "llvm.memset.p0.i64" : "llvm.memset.p0i8.i64"
    return """
    declare void @$memset($bp, i8, i64, i1)

    define double @f(double %x) {
    top:
      %a = alloca $rec, align 8
      %f0 = getelementptr inbounds $rec, $recp %a, i64 0, i32 0
      %f1 = getelementptr inbounds $rec, $recp %a, i64 0, i32 1
      %f2 = getelementptr inbounds $rec, $recp %a, i64 0, i32 2
      %f3 = getelementptr inbounds $rec, $recp %a, i64 0, i32 3
      %f4 = getelementptr inbounds $rec, $recp %a, i64 0, i32 4
      %ai = ptrtoint $recp %a to i64
      store volatile i64 %ai, $ip %f0, align 8
      store volatile double %x, $dp %f1, align 8
      store volatile double %x, $dp %f2, align 8
      store volatile double %x, $dp %f3, align 8
      store volatile i8 1, $bp %f4, align 8
      %run = getelementptr inbounds double, $dp %f1, i64 1
      %runb = bitcast $dp %run to $bp
      call void @$memset($bp align 8 %runb, i8 0, i64 17, i1 true)
      %v1 = load volatile double, $dp %f1, align 8
      %v2 = load volatile double, $dp %f2, align 8
      %v3 = load volatile double, $dp %f3, align 8
      %b = load volatile i8, $bp %f4, align 8
      %bf = uitofp i8 %b to double
      %sq = fmul double %v1, %v1
      %s1 = fadd double %sq, %v2
      %s2 = fadd double %s1, %v3
      %s3 = fadd double %s2, %bf
      ret double %s3
    }
    """
end

function past_field_memcpy_ir()
    rec = "{ i64, double, double, double, i8 }"
    recp = past_field_ptr(rec)
    ip = past_field_ptr("i64")
    dp = past_field_ptr("double")
    bp = past_field_ptr("i8")
    memcpy = VERSION >= v"1.12" ? "llvm.memcpy.p0.p0.i64" : "llvm.memcpy.p0i8.p0i8.i64"
    return """
    declare void @$memcpy($bp, $bp, i64, i1)

    define double @f(double %x) {
    top:
      %a = alloca $rec, align 8
      %b = alloca $rec, align 8
      %a0 = getelementptr inbounds $rec, $recp %a, i64 0, i32 0
      %b0 = getelementptr inbounds $rec, $recp %b, i64 0, i32 0
      %ai = ptrtoint $recp %a to i64
      %bi = ptrtoint $recp %b to i64
      store volatile i64 %ai, $ip %a0, align 8
      store volatile i64 %bi, $ip %b0, align 8
      %a1 = getelementptr inbounds $rec, $recp %a, i64 0, i32 1
      %a2 = getelementptr inbounds $rec, $recp %a, i64 0, i32 2
      %a3 = getelementptr inbounds $rec, $recp %a, i64 0, i32 3
      %a4 = getelementptr inbounds $rec, $recp %a, i64 0, i32 4
      %sq = fmul double %x, %x
      store volatile double %x, $dp %a2, align 8
      store volatile double %sq, $dp %a3, align 8
      store volatile i8 1, $bp %a4, align 8
      %b1 = getelementptr inbounds $rec, $recp %b, i64 0, i32 1
      %srcd = getelementptr inbounds double, $dp %a1, i64 1
      %dstd = getelementptr inbounds double, $dp %b1, i64 1
      %src = bitcast $dp %srcd to $bp
      %dst = bitcast $dp %dstd to $bp
      call void @$memcpy($bp align 8 %dst, $bp align 8 %src, i64 17, i1 true)
      %b2 = getelementptr inbounds $rec, $recp %b, i64 0, i32 2
      %b3 = getelementptr inbounds $rec, $recp %b, i64 0, i32 3
      %b4 = getelementptr inbounds $rec, $recp %b, i64 0, i32 4
      %v2 = load volatile double, $dp %b2, align 8
      %v3 = load volatile double, $dp %b3, align 8
      %c = load volatile i8, $bp %b4, align 8
      %cf = uitofp i8 %c to double
      %s1 = fadd double %v2, %v3
      %s2 = fadd double %s1, %cf
      ret double %s2
    }
    """
end

const PAST_FIELD_MEMSET_IR = past_field_memset_ir()
const PAST_FIELD_MEMCPY_IR = past_field_memcpy_ir()

# x^2 + 0 + 0 + 0: the memset zeroes fields 2 to 4, which held x, x and 1.
past_field_memset(x::Float64) = Base.llvmcall((PAST_FIELD_MEMSET_IR, "f"), Float64, Tuple{Float64}, x)
# x + x^2 + 1, read from the copy.
past_field_memcpy(x::Float64) = Base.llvmcall((PAST_FIELD_MEMCPY_IR, "f"), Float64, Tuple{Float64}, x)

@testset "a memset addressed past its field" begin
    for x in (1.5, -0.25)
        @test past_field_memset(x) == x^2
        @test autodiff(Reverse, past_field_memset, Active, Active(x))[1][1] ≈ 2x
        @test autodiff(set_runtime_activity(Reverse), past_field_memset, Active, Active(x))[1][1] ≈ 2x
        @test only(autodiff(Forward, past_field_memset, Duplicated(x, 1.0))) ≈ 2x
    end
end

@testset "a memcpy addressed past its field" begin
    for x in (1.5, -0.25)
        @test past_field_memcpy(x) == x + x^2 + 1
        @test autodiff(Reverse, past_field_memcpy, Active, Active(x))[1][1] ≈ 1 + 2x
        @test autodiff(set_runtime_activity(Reverse), past_field_memcpy, Active, Active(x))[1][1] ≈ 1 + 2x
        @test only(autodiff(Forward, past_field_memcpy, Duplicated(x, 1.0))) ≈ 1 + 2x
    end
end
