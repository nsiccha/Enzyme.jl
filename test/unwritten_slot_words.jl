using Enzyme, LLVM, Test

# Copying a reshaped view into a nested broadcast on Julia 1.12 can leave
# the first word of the data unwritten. The array travels in a separate
# roots argument. Check the IR after the aggregate copy has been split.
function check_slot_word(extra::String)
    ir = """
    target datalayout = "e-m:e-i64:64-n8:16:32:64-S128-ni:10:11:12:13"
    declare void @observe(ptr nocapture readonly)
    declare void @unknown(ptr)
    define void @copy(ptr %dst, i64 %i) {
      %slot = alloca [7 x i64], align 8
      %next = getelementptr i8, ptr %slot, i64 8
      store i64 4, ptr %next, align 8
      $extra
      call void @observe(ptr nocapture readonly %slot)
      %first = getelementptr [7 x i64], ptr %slot, i32 0, i32 0
      %a = load i64, ptr %first, align 8
      %b = load i64, ptr %next, align 8
      %x = insertvalue [7 x i64] poison, i64 %a, 0
      %y = insertvalue [7 x i64] %x, i64 %b, 1
      %hole = extractvalue [7 x i64] %y, 0
      store i64 %hole, ptr %dst, align 8
      %written = extractvalue [7 x i64] %y, 1
      %z = insertvalue [7 x i64] %y, i64 %i, 0
      %replaced = extractvalue [7 x i64] %z, 0
      ret void
    }
    """
    mod = parse(LLVM.Module, ir)
    @test LLVM.verify(mod) === nothing
    words = [inst for inst in first(mod.functions["copy"].blocks).instructions if inst isa LLVM.ExtractValueInst]
    return map(Enzyme.Compiler.unwritten_slot_word, words)
end

if VERSION >= v"1.12" && Sys.WORD_SIZE == 64
    @testset "An unwritten word in a stack record" begin
        LLVM.Context() do _
            @test check_slot_word("") == [true, false, false]
            @test !any(check_slot_word("store i64 %i, ptr %slot, align 8"))
            @test !any(check_slot_word("%p = getelementptr i8, ptr %slot, i64 7\nstore i8 1, ptr %p"))
            @test !any(check_slot_word("%p = getelementptr i8, ptr %slot, i64 %i\nstore i8 1, ptr %p"))
            @test !any(check_slot_word("call void @unknown(ptr %slot)"))
        end
    end
end
