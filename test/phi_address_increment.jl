using Enzyme, Test

# Accumulate weighted pairs with a runtime mask. As in a vectorized matrix
# product, the loop carries the input address as an integer. Enzyme used to
# report "Could not keep minus one" at the increment while testing whether
# that address was an integer. Use LLVM to keep the casts in the loop.
function masked_pairs_ir()
    typed = VERSION < v"1.12-"
    vector = typed ? "<2 x double>*" : "ptr"
    byte = typed ? "i8*" : "ptr"
    load = typed ? "llvm.masked.load.v2f64.p0v2f64" : "llvm.masked.load.v2f64.p0"
    return """
    declare <2 x double> @$load($vector, i32, <2 x i1>, <2 x double>)
    define double @pairs(i64 %base, i64 %n, i64 %stride, i8 %bits, i64 %weights) {
    entry:
      %low = trunc i8 %bits to i2
      %mask = bitcast i2 %low to <2 x i1>
      %wp = inttoptr i64 %weights to $vector
      %factor = load <2 x double>, $vector %wp, align 8
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
      %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
      %acc = phi <2 x double> [ zeroinitializer, %entry ], [ %sum, %loop ]
      %p = inttoptr i64 %addr to $vector
      %v = call <2 x double> @$load($vector %p, i32 8, <2 x i1> %mask, <2 x double> zeroinitializer)
      %product = fmul <2 x double> %v, %factor
      %sum = fadd <2 x double> %product, %acc
      %q = inttoptr i64 %addr to $byte
      %next = getelementptr inbounds i8, $byte %q, i64 %stride
      %again = ptrtoint $byte %next to i64
      %inc = add nuw i64 %i, 1
      %done = icmp eq i64 %inc, %n
      br i1 %done, label %exit, label %loop
    exit:
      %a = extractelement <2 x double> %sum, i32 0
      %b = extractelement <2 x double> %sum, i32 1
      %total = fadd double %a, %b
      ret double %total
    }
    """
end

const MASKED_PAIRS_IR = masked_pairs_ir()

function masked_pairs(x, stride, bits, weights)
    GC.@preserve x weights begin
        return Base.llvmcall(
            (MASKED_PAIRS_IR, "pairs"), Float64, Tuple{UInt64, Int64, Int64, UInt8, UInt64},
            UInt64(pointer(x)), Int64(length(x) ÷ 2), stride, bits, UInt64(pointer(weights)),
        )
    end
end

@testset "Reverse through a masked load with a loop-carried address" begin
    x = [1.0, 3.0, 5.0, 7.0]
    weights = [2.0, 3.0]
    for (bits, expected, gradient) in ((0x01, 12.0, [6.0, 0.0]), (0x03, 42.0, [6.0, 10.0]))
        dw = zero(weights)
        _, value = autodiff(
            ReverseWithPrimal, masked_pairs, Active, Const(x), Const(Int64(16)), Const(bits), Duplicated(weights, dw),
        )
        @test value == expected
        @test dw == gradient
    end
end

# With an active input, Reverse also needs the type of the address. A masked
# load does not say that its address is a pointer, as a false mask reads
# nothing, so Enzyme used to report "Cannot deduce type of phi" here. The loop
# starts at a pointer and only moves it, so the address always is one.
# Enzyme has no atomic form of a masked addition, which it would use by default
# if Julia runs several threads, as Julia 1.12 and later do without `--threads=1`.
@testset "Differentiate the input of a masked load with a loop-carried address" begin
    x = [1.0, 3.0, 5.0, 7.0]
    weights = [2.0, 3.0]
    for (bits, expected, lanes) in ((0x00, 0.0, [0.0, 0.0]), (0x01, 12.0, [1.0, 0.0]), (0x03, 42.0, [1.0, 1.0]))
        dx, dw = zero(x), zero(weights)
        _, value = autodiff(
            set_atomic_add(ReverseWithPrimal, false), masked_pairs, Active,
            Duplicated(x, dx), Const(Int64(16)), Const(bits), Duplicated(weights, dw),
        )
        @test value == expected
        @test dx == repeat(lanes .* weights, 2)
        @test dw == lanes .* [6.0, 10.0]

        tangent = [1.0, 10.0, 100.0, 1000.0]
        derivative, = autodiff(
            Forward, masked_pairs,
            Duplicated(x, tangent), Const(Int64(16)), Const(bits), Const(weights),
        )
        @test derivative == sum(dx .* tangent)
    end
end
