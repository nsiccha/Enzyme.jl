using Enzyme, Test
using Enzyme.Compiler: LLVM

# A value that is a `Float32` on some paths and a `Float64` on others is one payload of 8
# bytes with a tag beside it. LLVM carries the payload across merges as integers, or in a
# stack slot that is stored as one type and loaded as the other, and each read tests the
# tag first. Type analysis gives a value one type for all paths, so a sum of two such values
# raised `IllegalTypeAnalysisException`. `split_mixed_float_payloads!` gives each read a
# value of its own type, from the edges that its tag allows (repair `mixed_float_payloads`).

mixed_float_changes(mod) = Enzyme.Compiler.split_mixed_float_payloads!(mod.functions["test"])

@testset "A double reassembled from the two halves of a load" begin
    LLVM.Context() do ctx
        for high in ("%x", "%y")
            mod = parse(
                LLVM.Module, """
                define double @test(i64* %a, i64* %b, i32 %small, i1 %which) {
                entry:
                    %x = load i64, i64* %a
                    %y = load i64, i64* %b
                    %lo = trunc i64 %x to i32
                    %shift = lshr i64 $high, 32
                    %hi = trunc i64 %shift to i32
                    %upper = zext i32 %hi to i64
                    %left = shl i64 %upper, 32
                    %right = zext i32 %lo to i64
                    %joined = or i64 %left, %right
                    %wide = bitcast i64 %joined to double
                    %single = bitcast i32 %small to float
                    %narrow = fpext float %single to double
                    %result = select i1 %which, double %wide, double %narrow
                    ret double %result
                }
                """
            )
            @test mixed_float_changes(mod) == (high == "%x" ? 1 : 0)
            LLVM.verify(mod)
            insts = Dict(inst.name => inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
            @test insts["wide"].operands[1] == insts[high == "%x" ? "x" : "joined"]
            @test haskey(insts, "lo") == (high != "%x")
        end
    end
end

@testset "A single packed into the low bits of a wider value" begin
    LLVM.Context() do ctx
        # A mask that keeps even one low bit can change the number.
        for mask in (-4294967296, -4294967295)
            mod = parse(
                LLVM.Module, """
                define double @test(i32* %a, i64 %prev, i64 %big, i1 %which) {
                entry:
                    %x = load i32, i32* %a
                    %extended = zext i32 %x to i64
                    %upper = and i64 %prev, $mask
                    %packed = or i64 %upper, %extended
                    %low = trunc i64 %packed to i32
                    %single = bitcast i32 %low to float
                    %narrow = fpext float %single to double
                    %wide = bitcast i64 %big to double
                    %result = select i1 %which, double %wide, double %narrow
                    ret double %result
                }
                """
            )
            clean = iseven(mask)
            @test mixed_float_changes(mod) == (clean ? 1 : 0)
            LLVM.verify(mod)
            insts = Dict(inst.name => inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
            @test insts["single"].operands[1] == insts[clean ? "x" : "low"]
            @test haskey(insts, "packed") == !clean
        end
    end
end

function integers_left(mod)
    count = 0
    for bb in (mod.functions["test"]).blocks, inst in bb.instructions
        (inst isa LLVM.PHIInst || inst isa LLVM.BitCastInst) || continue
        inst.value_type isa LLVM.IntegerType && LLVM.width(inst.value_type) >= 32 && (count += 1)
    end
    return count
end

# The payload of one branch, read behind `test`, a test of its tag or of something else.
function payload_fixture(test; tag32 = 1, tag64 = 2, read32 = "yes", extra = "")
    read64 = read32 == "yes" ? "no" : "yes"
    return parse(
        LLVM.Module, """
        declare i8 @llvm.smax.i8(i8, i8)
        define double @test(i1 %big, i1 %other, double %x) {
        entry:
            br i1 %big, label %single, label %full
        single:
            %small = fptrunc double %x to float
            %bits32 = bitcast float %small to i32
            %wide = zext i32 %bits32 to i64
            br label %merge
        full:
            %square = fmul double %x, %x
            %bits64 = bitcast double %square to i64
            br label %merge
        merge:
            %payload = phi i64 [ %wide, %single ], [ %bits64, %full ]
            %tag = phi i8 [ $tag32, %single ], [ $tag64, %full ]
            $test
        $read32:
            %low = trunc i64 %payload to i32
            %as32 = bitcast i32 %low to float
            %from32 = fpext float %as32 to double
            br label %exit
        $read64:
            %as64 = bitcast i64 %payload to double
            br label %exit
        never:
            unreachable
        exit:
            %result = phi double [ %from32, %$read32 ], [ %as64, %$read64 ]
            ret double %result
        }
        """
    )
end

const TAG_TESTS = (
    "%is = icmp eq i8 %tag, 1\n br i1 %is, label %yes, label %no",
    "switch i8 %tag, label %never [ i8 1, label %yes\n i8 2, label %no ]",
    # LLVM 20 bounds the tag from below first.
    "%bounded = call i8 @llvm.smax.i8(i8 %tag, i8 0)\n switch i8 %bounded, label %never [ i8 1, label %yes\n i8 2, label %no ]",
    # The test may be joined with another one.
    "%is = icmp ne i8 %tag, 1\n %joined = or i1 %is, false\n br i1 %joined, label %no, label %yes",
    "%kind = and i8 %tag, 127\n %is = icmp eq i8 %kind, 1\n br i1 %is, label %yes, label %no",
    # An array stores the tag less one.
    "%next = add i8 %tag, 1\n switch i8 %next, label %never [ i8 2, label %yes\n i8 3, label %no ]",
)

@testset "Each read of a payload takes the member its tag names" begin
    LLVM.Context() do ctx
        for test in TAG_TESTS
            mod = payload_fixture(test)
            @test integers_left(mod) == 3
            @test mixed_float_changes(mod) == 2
            LLVM.verify(mod)
            # No integer carries the payload any more.
            @test integers_left(mod) == 0
            values = Dict(inst.name => inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
            single = values["from32"].operands[1]
            @test single isa LLVM.PHIInst && single.value_type == LLVM.FloatType()
            @test Set(first.(collect(single.incoming))) == Set([values["small"], LLVM.UndefValue(LLVM.FloatType())])
        end
    end
end

@testset "A payload whose tag proves nothing is left alone" begin
    LLVM.Context() do ctx
        for (test, options) in (
                # Another condition than the tag.
                ("br i1 %other, label %yes, label %no", (;)),
                # Both members with one tag.
                (TAG_TESTS[1], (; tag32 = 1, tag64 = 1)),
                # The tag is known only in one of the arms.
                ("%is = icmp eq i8 %tag, 1\n %joined = and i1 %is, %other\n br i1 %joined, label %yes, label %no", (;)),
            )
            mod = payload_fixture(test; options...)
            changes = mixed_float_changes(mod)
            LLVM.verify(mod)
            # What is read as the other member's type must still come from the integer.
            @test integers_left(mod) > 0
            @test changes < 2
        end
    end
end

# A total whose type changes from one iteration to the next. Its flag agrees with its tag
# because both did in the iteration before: no fixed number of steps back proves that. If they
# disagree at the start, the first `Float32` can be read as a `Float64`, which must stay as it is.
@testset "A tag and a flag that agree around a loop" begin
    LLVM.Context() do ctx
        for agree in (true, false)
            mod = parse(
                LLVM.Module, """
                define double @test(double %x, float %first, i64 %n) {
                entry:
                    %firstbits = bitcast float %first to i32
                    %start = zext i32 %firstbits to i64
                    br label %loop
                loop:
                    %i = phi i64 [ 0, %entry ], [ %next, %latch ]
                    %total = phi i64 [ %start, %entry ], [ %merged, %latch ]
                    %tag = phi i8 [ 1, %entry ], [ %newtag, %latch ]
                    %flag = phi i8 [ $(agree ? 1 : 0), %entry ], [ %newflag, %latch ]
                    %skip = fcmp ogt double %x, 2.0
                    br i1 %skip, label %latch, label %update
                update:
                    %big = fcmp ogt double %x, 1.0
                    br i1 %big, label %single, label %full
                single:
                    %small = fptrunc double %x to float
                    %bits32 = bitcast float %small to i32
                    %wide = zext i32 %bits32 to i64
                    br label %latch
                full:
                    %bits64 = bitcast double %x to i64
                    br label %latch
                latch:
                    %merged = phi i64 [ %total, %loop ], [ %wide, %single ], [ %bits64, %full ]
                    %newtag = phi i8 [ %tag, %loop ], [ 1, %single ], [ 2, %full ]
                    %newflag = phi i8 [ %flag, %loop ], [ 1, %single ], [ 0, %full ]
                    %next = add i64 %i, 1
                    %done = icmp eq i64 %next, %n
                    br i1 %done, label %after, label %loop
                after:
                    %is32 = icmp eq i8 %newtag, 1
                    br i1 %is32, label %high0, label %high
                high0:
                    br label %join
                high:
                    %upper = and i64 %merged, -4294967296
                    br label %join
                join:
                    %half = phi i64 [ 0, %high0 ], [ %upper, %high ]
                    %flagged = trunc i8 %newflag to i1
                    br i1 %flagged, label %read32, label %read64
                read32:
                    %low = trunc i64 %merged to i32
                    %as32 = bitcast i32 %low to float
                    %from32 = fpext float %as32 to double
                    br label %exit
                read64:
                    %lower = and i64 %merged, 4294967295
                    %both = or i64 %lower, %half
                    %as64 = bitcast i64 %both to double
                    br label %exit
                exit:
                    %result = phi double [ %from32, %read32 ], [ %as64, %read64 ]
                    ret double %result
                }
                """
            )
            changes = mixed_float_changes(mod)
            LLVM.verify(mod)
            if agree
                @test changes == 2
                left = [inst.name for bb in (mod.functions["test"]).blocks for inst in bb.instructions if inst isa LLVM.PHIInst && inst.value_type == LLVM.Int64Type()]
                @test left == ["i"]
            else
                @test changes < 2
            end
        end
    end
end

# LLVM may convert before it tests: one side of `%either` is half of a `Float64` as a `Float32`.
function early_conversion_fixture(test)
    return parse(
        LLVM.Module, """
        define double @test(i1 %big, i1 %other, double %x) {
        entry:
            br i1 %big, label %single, label %full
        single:
            %small = fptrunc double %x to float
            br label %merge
        full:
            %square = fmul double %x, %x
            %bits64 = bitcast double %square to i64
            %low = trunc i64 %bits64 to i32
            %half = bitcast i32 %low to float
            br label %merge
        merge:
            %either = phi float [ %small, %single ], [ %half, %full ]
            %whole = phi double [ 0.0, %single ], [ %square, %full ]
            %tag = phi i8 [ 1, %single ], [ 2, %full ]
            $test
            br i1 %is, label %yes, label %no
        yes:
            %from32 = fpext float %either to double
            br label %exit
        no:
            br label %exit
        exit:
            %result = phi double [ %from32, %yes ], [ %whole, %no ]
            ret double %result
        }
        """
    )
end

@testset "Half of a `Float64` that is converted but never used" begin
    LLVM.Context() do ctx
        mod = early_conversion_fixture("%is = icmp eq i8 %tag, 1")
        @test mixed_float_changes(mod) > 0
        LLVM.verify(mod)
        @test !any(inst -> inst isa LLVM.BitCastInst, inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
        # Where the half is used, it stays what it is.
        mod = early_conversion_fixture("%is = icmp eq i1 %other, true")
        @test mixed_float_changes(mod) == 0
        LLVM.verify(mod)
        @test any(inst -> inst isa LLVM.BitCastInst, inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
    end
end

# Both members of a sum may be either type. LLVM 20 joins the flags of the two before it tests
# them, and only the three tests that failed show that the last sum is one of two `Float64`.
function joined_flags_fixture(last_test)
    member(name, big) = """
        br i1 $big, label %$(name)single, label %$(name)full
    $(name)single:
        %$(name)small = fptrunc double %$name to float
        %$(name)bits32 = bitcast float %$(name)small to i32
        %$(name)wide = zext i32 %$(name)bits32 to i64
        br label %$(name)merge
    $(name)full:
        %$(name)square = fmul double %$name, %$name
        %$(name)bits64 = bitcast double %$(name)square to i64
        br label %$(name)merge
    $(name)merge:
        %$(name)payload = phi i64 [ %$(name)wide, %$(name)single ], [ %$(name)bits64, %$(name)full ]
        %$(name)is32 = phi i8 [ 1, %$(name)single ], [ 0, %$(name)full ]
        %$(name)is64 = phi i8 [ 0, %$(name)single ], [ 1, %$(name)full ]
    """
    read32(name, at) = """
        %$(name)low$at = trunc i64 %$(name)payload to i32
        %$(name)as32$at = bitcast i32 %$(name)low$at to float
        %$(name)value$at = fpext float %$(name)as32$at to double
    """
    read64(name, at) = "%$(name)value$at = bitcast i64 %$(name)payload to double\n"
    sum(at, a, b) = """
    $at:
        $(a("t", at))
        $(b("c", at))
        %sum$at = fadd double %tvalue$at, %cvalue$at
        br label %exit
    """
    return parse(
        LLVM.Module, """
        define double @test(i1 %tbig, i1 %cbig, i8 %other, double %t, double %c) {
        entry:
            $(member("t", "%tbig"))
            $(member("c", "%cbig"))
            %flags1 = and i8 %cis32, %tis32
            %test1 = trunc i8 %flags1 to i1
            br i1 %test1, label %singles, label %second
        second:
            %flags2 = and i8 %cis32, %tis64
            %test2 = trunc i8 %flags2 to i1
            br i1 %test2, label %full_single, label %third
        third:
            $last_test
            br i1 %test3, label %single_full, label %fulls
        $(sum("singles", read32, read32))
        $(sum("full_single", read64, read32))
        $(sum("single_full", read32, read64))
        $(sum("fulls", read64, read64))
        exit:
            %result = phi double [ %sumsingles, %singles ], [ %sumfull_single, %full_single ], [ %sumsingle_full, %single_full ], [ %sumfulls, %fulls ]
            ret double %result
        }
        """
    )
end

@testset "Flags that are tested together" begin
    LLVM.Context() do ctx
        for last_test in (
                "%flags3 = and i8 %cis64, %tis32\n %test3 = trunc i8 %flags3 to i1",
                "%ctest = trunc i8 %cis64 to i1\n %ttest = trunc i8 %tis32 to i1\n %test3 = and i1 %ctest, %ttest",
            )
            mod = joined_flags_fixture(last_test)
            @test integers_left(mod) == 6
            @test mixed_float_changes(mod) == 8
            LLVM.verify(mod)
            @test integers_left(mod) == 0
        end
        # The last sum may then be reached with a `Float32` in `t`.
        mod = joined_flags_fixture("%flags3 = and i8 %other, %tis32\n %test3 = trunc i8 %flags3 to i1")
        @test mixed_float_changes(mod) < 8
        LLVM.verify(mod)
        @test integers_left(mod) > 0
    end
end

@testset "One test that short-circuits another" begin
    LLVM.Context() do ctx
        # Not (not a `Float32`, or something else) is a `Float32`. The other outcome says nothing.
        for joined in ("or i1 %is, %other", "select i1 %is, i1 true, i1 %other")
            mod = payload_fixture("%is = icmp ne i8 %tag, 1\n %joined = $joined\n br i1 %joined, label %no, label %yes")
            @test mixed_float_changes(mod) == 1
            LLVM.verify(mod)
        end
    end
end

@testset "A block that nothing reaches still has an edge" begin
    LLVM.Context() do ctx
        ir = string(payload_fixture(TAG_TESTS[1]))
        ir = replace(ir, "[ %bits64, %full ]" => "[ %bits64, %full ], [ undef, %dead ]", "[ 2, %full ]" => "[ 2, %full ], [ undef, %dead ]", r"\nyes:" => "\ndead:\n  br label %merge\n\nyes:")
        mod = parse(LLVM.Module, ir)
        @test mixed_float_changes(mod) == 2
        LLVM.verify(mod)
        @test integers_left(mod) == 0
    end
end

# Pointers have types on Julia 1.10.
mfp_pointer(ctx, T) = LLVM.supports_typed_pointers(ctx) ? "$T*" : "ptr"
mfp_loads(fn) = [inst for bb in fn.blocks for inst in bb.instructions if inst isa LLVM.LoadInst]

# Both stores take an integer PHI. Only the second carries a float, and one of its
# incoming values is itself a constant. The tag rules out the Float32 on that path.
@testset "Constant integers beside a float payload" begin
    LLVM.Context() do ctx
        words = mfp_pointer(ctx, "i64")
        mod = parse(
            LLVM.Module, """
            define void @test(i8 %choice, float %x, double %y, $words %out, $words %data) {
            entry:
                switch i8 %choice, label %single [ i8 1, label %full
                                                  i8 2, label %zero ]
            single:
                %low = bitcast float %x to i32
                %wide = zext i32 %low to i64
                br label %merge
            full:
                %bits = bitcast double %y to i64
                br label %merge
            zero:
                br label %merge
            merge:
                %index = phi i64 [ 1, %single ], [ 2, %full ], [ 4, %zero ]
                %payload = phi i64 [ %wide, %single ], [ %bits, %full ], [ 0, %zero ]
                %isdouble = phi i1 [ false, %single ], [ true, %full ], [ true, %zero ]
                store i64 %index, $words %out
                br i1 %isdouble, label %write, label %exit
            write:
                store i64 %payload, $words %data
                br label %exit
            exit:
                ret void
            }
            """
        )
        @test mixed_float_changes(mod) == 1
        LLVM.verify(mod)
        index, payload = [inst.operands[1] for bb in mod.functions["test"].blocks for inst in bb.instructions if inst isa LLVM.StoreInst]
        @test index isa LLVM.PHIInst && index.value_type == LLVM.Int64Type()
        @test payload isa LLVM.BitCastInst && payload.operands[1].value_type == LLVM.DoubleType()
    end
end

# A payload in a slot that a call fills, loaded once as an integer from `place` and read behind the
# tag. `before` stands before the load, and `between` between the load and the reads.
function slot_fixture(ctx, between; before = "", place = "%slot")
    bytes, words = mfp_pointer(ctx, "i8"), mfp_pointer(ctx, "i64")
    holders = mfp_pointer(ctx, words)
    suffix = LLVM.supports_typed_pointers(ctx) ? "p0i8" : "p0"
    return parse(
        LLVM.Module, """
        declare i8 @fill($words, double)
        declare void @llvm.lifetime.end.$suffix(i64, $bytes)
        define double @test(double %x, $holders %holder) {
        entry:
            %slot = alloca i64
            %unrelated = alloca i64
            %slotbytes = bitcast $words %slot to $bytes
            %unrelatedbytes = bitcast $words %unrelated to $bytes
            %tag = call i8 @fill($words %slot, double %x)
            $(replace(before, "WORDS" => words, "HOLDERS" => holders))
            %payload = load i64, $words $place
            $(replace(between, "END" => "call void @llvm.lifetime.end.$suffix(i64 8, $bytes", "\n" => ")\n"))
            %is = icmp eq i8 %tag, 1
            br i1 %is, label %yes, label %no
        yes:
            %low = trunc i64 %payload to i32
            %as32 = bitcast i32 %low to float
            %from32 = fpext float %as32 to double
            br label %exit
        no:
            %as64 = bitcast i64 %payload to double
            br label %exit
        exit:
            %result = phi double [ %from32, %yes ], [ %as64, %no ]
            ret double %result
        }
        """
    )
end

@testset "A slot is not read again after its life" begin
    LLVM.Context() do ctx
        for (between, again) in (("", true), ("END %unrelatedbytes\n", true), ("END %slotbytes\n", false))
            mod = slot_fixture(ctx, between)
            mixed_float_changes(mod)
            LLVM.verify(mod)
            floats = count(load -> load.value_type isa LLVM.FloatingPointType, mfp_loads(mod.functions["test"]))
            @test (floats > 0) == again
        end
        # A pointer that was loaded leads to a slot only if the address of that slot was stored.
        for (before, again) in (("", true), ("store WORDS %unrelated, HOLDERS %holder\n", false))
            before *= "%loaded = load WORDS, HOLDERS %holder"
            mod = slot_fixture(ctx, "END %unrelatedbytes\n"; before, place = "%loaded")
            mixed_float_changes(mod)
            LLVM.verify(mod)
            floats = count(load -> load.value_type isa LLVM.FloatingPointType, mfp_loads(mod.functions["test"]))
            @test (floats > 0) == again
        end
    end
end

# Many branches between a slice of an integer and its only definition must not use up the search
# for the reads that come after it.
@testset "Many branches after a value that cannot be told apart" begin
    LLVM.Context() do ctx
        branches = 14
        flags = join(("%flag$i = icmp eq i64 %n, $i\n" for i in 1:branches))
        diamonds = join(
            """
                br i1 %flag$i, label %left$i, label %right$i
            left$i:
                br label %join$i
            right$i:
                br label %join$i
            join$i:
            """ for i in 1:branches
        )
        ir = string(payload_fixture(TAG_TESTS[1]))
        words = mfp_pointer(ctx, "i64")
        ir = replace(
            ir, "double %x)" => "double %x, i64 %n, $words %memory, double* %out)",
            "br i1 %big, label %single, label %full" => """
                $flags
                %word = load i64, $words %memory
                store i64 %n, $words %memory
                $diamonds
                %wordlow = trunc i64 %word to i32
                %word32 = bitcast i32 %wordlow to float
                %word64 = bitcast i64 %word to double
                %wordwide = fpext float %word32 to double
                %wordsum = fadd double %wordwide, %word64
                store double %wordsum, double* %out
                br i1 %big, label %single, label %full
                """
        )
        ir = replace(ir, "double*" => mfp_pointer(ctx, "double"))
        mod = parse(LLVM.Module, ir)
        @test mixed_float_changes(mod) == 2
        LLVM.verify(mod)
        @test count(inst -> inst isa LLVM.PHIInst, inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions) < 10
    end
end

const MFP_UNION = Union{Float32, Float64}

# Two calls that return a `Union{Float32, Float64}` through a slot each, and one read that chooses
# between the slots where both are a `Float64`.
@testset "One read of either of two returned unions" begin
    LLVM.Context() do ctx
        tag32, tag64 = (findfirst(==(T), Base.uniontypes(MFP_UNION)) for T in (Float32, Float64))
        box, words, single, double = (mfp_pointer(ctx, T) for T in ("i8", "i64", "float", "double"))
        slot = "$words \"enzymejl_sret_union_bytes\"=\"8\""
        mod = parse(
            LLVM.Module, """
            define internal { $box, i8 } @returned($slot %slot, double %x) "enzymejl_rt"="$(UInt(Enzyme.Compiler.unsafe_to_pointer(MFP_UNION)))" {
            entry:
                %big = fcmp ogt double %x, 1.0
                br i1 %big, label %as32, label %as64
            as32:
                %small = fptrunc double %x to float
                %slot32 = bitcast $words %slot to $single
                store float %small, $single %slot32
                br label %done
            as64:
                %slot64 = bitcast $words %slot to $double
                store double %x, $double %slot64
                br label %done
            done:
                %tag = phi i8 [ $tag32, %as32 ], [ $tag64, %as64 ]
                %unboxed = insertvalue { $box, i8 } undef, $box null, 0
                %union = insertvalue { $box, i8 } %unboxed, i8 %tag, 1
                ret { $box, i8 } %union
            }
            define double @test(i1 %choice, double %x, double %y) {
            entry:
                %a = alloca i64
                %b = alloca i64
                %returneda = call { $box, i8 } @returned($slot %a, double %x)
                %returnedb = call { $box, i8 } @returned($slot %b, double %y)
                %taga = extractvalue { $box, i8 } %returneda, 1
                %tagb = extractvalue { $box, i8 } %returnedb, 1
                %isa = icmp eq i8 %taga, $tag64
                br i1 %isa, label %next, label %neither
            next:
                %isb = icmp eq i8 %tagb, $tag64
                br i1 %isb, label %both, label %neither
            both:
                %chosen = select i1 %choice, $words %a, $words %b
                %payload = load i64, $words %chosen, !range !0
                %number = bitcast i64 %payload to double
                ret double %number
            neither:
                ret double 0.0
            }
            !0 = !{i64 0, i64 4611686018427387904}
            """
        )
        GC.@preserve MFP_UNION @test Enzyme.Compiler.split_union_payload_slots!(mod, Enzyme.Compiler.EnzymeContext(Base.get_world_counter())) > 0
        LLVM.verify(mod)
        loads = mfp_loads(mod.functions["test"])
        @test length(loads) == 1
        @test loads[1].value_type == LLVM.DoubleType()
    end
end

# One element of an array, copied where the byte at index `tag` says it is a `Float64`. The elements
# come first, then a byte for each. `T` is the type of the object that holds them.
@static if VERSION < v"1.11-"
    const MFP_ELEMENTS = Vector{MFP_UNION}
    mfp_elements_fixture(T, element, tag) = """
    define void @test({} addrspace(10)* $T %array, i64 %i, i64 %j) {
    entry:
        %out = alloca i64
        %fields = addrspacecast {} addrspace(10)* %array to i64 addrspace(13)* addrspace(11)*
        %data = load i64 addrspace(13)*, i64 addrspace(13)* addrspace(11)* %fields
        %words = bitcast i64 addrspace(13)* addrspace(11)* %fields to i64 addrspace(11)*
        %size_at = getelementptr i64, i64 addrspace(11)* %words, i64 4
        %size = load i64, i64 addrspace(11)* %size_at
        %end = getelementptr i64, i64 addrspace(13)* %data, i64 %size
        %tags = bitcast i64 addrspace(13)* %end to i8 addrspace(13)*
        %tag_at = getelementptr i8, i8 addrspace(13)* %tags, i64 $tag
        %tag = load i8, i8 addrspace(13)* %tag_at
        %element_at = getelementptr i64, i64 addrspace(13)* %data, i64 $element
        %element = load i64, i64 addrspace(13)* %element_at
        %single = icmp eq i8 %tag, 0
        br i1 %single, label %done, label %copy
    copy:
        store i64 %element, i64* %out
        br label %done
    done:
        ret void
    }
    """
else
    const MFP_ELEMENTS = Memory{MFP_UNION}
    mfp_elements_fixture(T, element, tag) = """
    declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr)
    define void @test(ptr addrspace(10) $T %memory, i64 %i, i64 %j) {
    entry:
        %out = alloca i64
        %fields = addrspacecast ptr addrspace(10) %memory to ptr addrspace(11)
        %size = load i64, ptr addrspace(11) %fields
        %data_at = getelementptr i8, ptr addrspace(11) %fields, i64 8
        %raw = load ptr, ptr addrspace(11) %data_at
        %data = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %memory, ptr %raw)
        %tags = getelementptr i64, ptr addrspace(13) %data, i64 %size
        %tag_at = getelementptr i8, ptr addrspace(13) %tags, i64 $tag
        %tag = load i8, ptr addrspace(13) %tag_at
        %element_at = getelementptr i64, ptr addrspace(13) %data, i64 $element
        %element = load i64, ptr addrspace(13) %element_at
        %single = icmp eq i8 %tag, 0
        br i1 %single, label %done, label %copy
    copy:
        store i64 %element, ptr %out
        br label %done
    done:
        ret void
    }
    """
end

@testset "A copied element has the type that its own byte names" begin
    @test Base.uniontypes(MFP_UNION) == [Float32, Float64]
    for (element, tag, proven) in (("%i", "%i", true), ("0", "0", true), ("%i", "%j", false), ("0", "%j", false), ("%i", "0", false))
        LLVM.Context() do ctx
            T = "\"enzymejl_parmtype\"=\"$(UInt(Enzyme.Compiler.unsafe_to_pointer(MFP_ELEMENTS)))\" " *
                "\"enzymejl_parmtype_ref\"=\"$(UInt(Enzyme.Compiler.GPUCompiler.MUT_REF))\""
            mod = parse(LLVM.Module, mfp_elements_fixture(T, element, tag))
            fn = mod.functions["test"]
            enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
            copies = GC.@preserve MFP_ELEMENTS Enzyme.Compiler.split_float_element_copies!(fn, enzyme_ctx, true)
            @test copies == (proven ? (1, 0) : (0, 1))
            LLVM.verify(mod)
            @test any(load -> load.value_type == LLVM.DoubleType(), mfp_loads(fn)) == proven
        end
    end
end

# A `Float32` in the second half of an element is a part of another number, so the array keeps one data
# pointer. The copy must stay as it is then: a `Float64` read through the same pointer stops Enzyme.
@testset "A copy beside a read of part $half of the element" for (half, proven) in ((0, true), (1, false))
    LLVM.Context() do ctx
        T = "\"enzymejl_parmtype\"=\"$(UInt(Enzyme.Compiler.unsafe_to_pointer(MFP_ELEMENTS)))\" " *
            "\"enzymejl_parmtype_ref\"=\"$(UInt(Enzyme.Compiler.GPUCompiler.MUT_REF))\""
        out = mfp_pointer(ctx, "i64")
        words, floats = LLVM.supports_typed_pointers(ctx) ? ("i64 addrspace(13)*", "float addrspace(13)*") : ("ptr addrspace(13)", "ptr addrspace(13)")
        source = replace(
            mfp_elements_fixture(T, "%i", "%i"),
            "store i64 %element, $out %out" => """
                %parts = bitcast $words %element_at to $floats
                    %half_at = getelementptr float, $floats %parts, i64 $half
                    %half = load float, $floats %half_at
                    store i64 %element, $out %out""",
        )
        mod = parse(LLVM.Module, source)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        copies = GC.@preserve MFP_ELEMENTS Enzyme.Compiler.split_float_element_copies!(mod.functions["test"], enzyme_ctx, false)
        @test copies == (proven ? (1, 0) : (0, 1))
        @test !any(load -> load.value_type == LLVM.DoubleType(), mfp_loads(mod.functions["test"]))
    end
end

# The address that the data pointer is loaded from moves on in a loop, so there is no end to the arrays
# it may be of.
@testset "An address that moves on in a loop" begin
    LLVM.Context() do ctx
        double, pointers = mfp_pointer(ctx, "double"), mfp_pointer(ctx, mfp_pointer(ctx, "double"))
        mod = parse(
            LLVM.Module, """
            define void @test($pointers %start, i1 %again) {
            entry:
                br label %loop
            loop:
                %at = phi $pointers [ %start, %entry ], [ %next, %loop ]
                %next = getelementptr $double, $pointers %at, i64 1
                br i1 %again, label %loop, label %done
            done:
                ret void
            }
            """
        )
        fn = mod.functions["test"]
        at = first(collect(fn.blocks)[2].instructions)
        types = Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}((at, 0) => Set{LLVM.LLVMType}([LLVM.DoubleType()]))
        Enzyme.Compiler.join_merged_arrays!(types)
        @test length(types) > Enzyme.Compiler.FLOAT_ARRAYS_LIMIT
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        @test !Enzyme.Compiler.can_separate_elements(fn, Tuple{}[], types, enzyme_ctx)
    end
end

# The number is chosen by a comparison that comes after a write to memory. It cannot be read as a
# `Float64` before that write, where the choice is not known yet, nor after it.
@testset "A copied element is read after what chooses it: $chosen" for chosen in ("fcmp ogt double %y, 3.0", "trunc i8 %b to i1")
    LLVM.Context() do ctx
        T = "\"enzymejl_parmtype\"=\"$(UInt(Enzyme.Compiler.unsafe_to_pointer(MFP_ELEMENTS)))\" " *
            "\"enzymejl_parmtype_ref\"=\"$(UInt(Enzyme.Compiler.GPUCompiler.MUT_REF))\""
        double, out = mfp_pointer(ctx, "double"), mfp_pointer(ctx, "i64")
        words, bytes = LLVM.supports_typed_pointers(ctx) ? ("i64 addrspace(13)*", "i8 addrspace(13)*") : ("ptr addrspace(13)", "ptr addrspace(13)")
        source = replace(
            mfp_elements_fixture(T, "%i", "%i"),
            "%i, i64 %j)" => "%i, i64 %j, $double %w, double %y, i8 %b)",
            "store i64 %element, $out %out" => """
                store double %y, $double %w
                    %chosen = $chosen
                    %number = select i1 %chosen, i64 %element, i64 0
                    store i8 1, $bytes %tag_at
                    store i64 %number, $words %element_at""",
        )
        mod = parse(LLVM.Module, source)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        copies = GC.@preserve MFP_ELEMENTS Enzyme.Compiler.split_float_element_copies!(mod.functions["test"], enzyme_ctx, true)
        LLVM.verify(mod)
        @test copies == (0, 1)
    end
end

mfp_cell(a, s) = a > 0.5 ? Float32(a * s) : a * a * s
mfp_slope(a, s) = a > 0.5 ? s : 2a * s

mfp_one(x, s) = Float64(mfp_cell(x[1], s))
mfp_two(x, s) = Float64(mfp_cell(x[1], s) + mfp_cell(x[2], s))
mfp_mix(x, s) = Float64(mfp_cell(x[1], s) + mfp_cell(x[2], s) * mfp_cell(x[3], s))

function mfp_total(start, x, s)
    t = start
    for a in x
        t = t + mfp_cell(a, s)
    end
    return Float64(t)
end
mfp_from32(x, s) = mfp_total(0.0f0, x, s)
mfp_from64(x, s) = mfp_total(0.0, x, s)

# The first value starts the total.
struct MFPStart end
@inline mfp_add(t, c) = t + c
@inline mfp_add(::MFPStart, c) = c
function mfp_from_first(x, s)
    t = MFPStart()
    for a in x
        t = mfp_add(t, mfp_cell(a, s))
    end
    return Float64(t)
end

# Some iterations carry the value on unchanged.
function mfp_last(x, s)
    t = 0.0f0
    for a in x
        a > 0.2 && (t = mfp_cell(a, s))
    end
    return Float64(t)
end

mfp_array_sum(x, s) = Float64(sum(Union{Float32, Float64}[mfp_cell(a, s) for a in x]))
mfp_reduce(x, s) = Float64(mapreduce(Base.Fix2(mfp_cell, s), +, x))
mfp_maximum(x, s) = Float64(maximum(Union{Float32, Float64}[mfp_cell(a, s) for a in x]))

@noinline mfp_called(a, s) = mfp_cell(a, s)
function mfp_calls(x, s)
    t = 0.0f0
    for a in x
        t = t + mfp_called(a, s)
    end
    return Float64(t)
end

function mfp_reset(x, s)
    t = 0.0f0
    u = 0.0
    for a in x
        t = t + mfp_cell(a, s)
        if a > 0.5
            u += Float64(t)
            t = 0.0f0
        end
    end
    return u + Float64(t)
end

function mfp_two_totals(x, s)
    t = 0.0f0
    r = 1.0f0
    for a in x
        t = t + mfp_cell(a, s)
        r = r * mfp_cell(a, s)
    end
    return Float64(t) + 2 * Float64(r)
end

# One total for each type.
function mfp_split(x, s)
    a = 0.0f0
    b = 0.0
    for e in Union{Float32, Float64}[mfp_cell(a, s) for a in x]
        e isa Float32 ? (a += e) : (b += e)
    end
    return Float64(a) + b
end

mfp_ones(x, s, count) = [i <= count ? mfp_slope(x[i], s) : 0.0 for i in eachindex(x)]
mfp_all(x, s) = mfp_ones(x, s, length(x))
mfp_others(x, s, i) = prod(Float64(mfp_cell(x[j], s)) for j in eachindex(x) if j != i)

function mfp_expected(f, x, s)
    f === mfp_one && return mfp_ones(x, s, 1)
    f === mfp_two && return mfp_ones(x, s, 2)
    d = mfp_all(x, s)
    f === mfp_mix && return [d[1], d[2] * mfp_cell(x[3], s), d[3] * mfp_cell(x[2], s)]
    f === mfp_last && return [i == findlast(>(0.2), x) ? d[i] : 0.0 for i in eachindex(x)]
    f === mfp_maximum && return [i == argmax(Float64[mfp_cell(a, s) for a in x]) ? d[i] : 0.0 for i in eachindex(x)]
    f === mfp_two_totals && return [d[i] * (1 + 2 * mfp_others(x, s, i)) for i in eachindex(x)]
    return d
end

const MFP_POINTS = ([0.1, 0.7, 0.3], [0.7, 0.2, 0.9], [0.65, 0.9, 0.6], [0.1, 0.25, 0.3])

# Julia copies an element as the integer with its bits, on a path of its own for each type. Such a
# copy had no type, and could lose its derivative without an error. Each program is right or stops.
mfp_copy_one!(u, v) = (u[1] = v[2]; nothing)
mfp_move_in!(u, v) = (u[2] = u[1]; u[1] = v[1]; nothing)
function mfp_copy_loop!(u, v)
    for i in eachindex(u, v)
        u[i] = v[i]
    end
    return nothing
end

mfp_bits(T, x) = Union{Float32, Float64}[t(a) for (t, a) in zip(T, x)]

@testset "$f of $T" for (f, expected) in (mfp_copy_one! => [0.0, 2.0, 0.0], mfp_copy_loop! => [2.0, 3.0, 5.0], mfp_move_in! => [2.0, 0.0, 0.0]),
        T in ((Float64, Float64, Float64), (Float32, Float32, Float32), (Float64, Float32, Float64))
    u, v = mfp_bits(T, [0.1, 0.7, 0.3]), mfp_bits(T, [0.4, 0.8, 0.2])
    copied = copy(u)
    f(copied, v)
    # The derivative of each number has the type of the number it ends up as.
    du = mfp_bits(typeof.(copied), [2.0, 3.0, 5.0])
    dv = mfp_bits(T, zeros(3))
    autodiff(Reverse, Const(f), Const, Duplicated(u, du), Duplicated(v, dv))
    @test dv == expected
end

# The bits copied are not those of a float of the same type: half of a `Float64` stored as a `Float32`,
# from one element or from one of two.
mfp_low_half!(u, v, c) = (a = v[1]; a isa Float64 && (u[1] = reinterpret(Float32, reinterpret(UInt64, a) % UInt32)); nothing)
mfp_either_low!(u, v, c) = (a = c ? v[1] : v[2]; a isa Float64 && (u[1] = reinterpret(Float32, reinterpret(UInt64, a) % UInt32)); nothing)
mfp_either_high!(u, v, c) = (a = c ? v[1] : v[2]; a isa Float64 && (u[1] = reinterpret(Float32, (reinterpret(UInt64, a) >> 32) % UInt32)); nothing)

@testset "$f, $c" for f in (mfp_low_half!, mfp_either_low!, mfp_either_high!), c in (true, false)
    dv = mfp_bits((Float64, Float64), [0.0, 0.0])
    u, du = mfp_bits((Float32, Float64), [0, 1]), mfp_bits((Float32, Float64), [2, 3])
    stopped = try
        autodiff(Reverse, Const(f), Const, Duplicated(u, du), Duplicated(mfp_bits((Float64, Float64), [0.4, 0.8]), dv), Const(c))
        false
    catch err
        err isa Enzyme.Compiler.EnzymeError || rethrow()
        true
    end
    @test stopped || dv == [0.0, 0.0]
end

mutable struct MFPHolder
    t::Union{Float32, Float64}
end
mfp_hold(holder, v, x) = (holder.t = v[1]; x[1]^2)

@testset "A copy to a field that holds either type, of $T" for T in (Float32, Float64)
    dx = [0.0]
    autodiff(Reverse, Const(mfp_hold), Active, Const(MFPHolder(0.0)), Const(mfp_bits((T, Float64), [0.4, 0.8])), Duplicated([3.0], dx))
    @test dx == [6.0]
end

# After the first copy, each path has loaded the memory of the array for itself.
function mfp_copy_two!(u, v, j)
    @inbounds u[1] = v[2]
    @inbounds u[j] = v[1]
    return nothing
end

@testset "Two copies to one array, of $T" for T in ((Float64, Float64), (Float32, Float64), (Float64, Float32))
    u, v = mfp_bits((Float32, Float64), [0.0, 1.0]), mfp_bits(T, [0.4, 0.8])
    du, dv = mfp_bits(reverse(T), [2.0, 3.0]), mfp_bits(T, [0.0, 0.0])
    autodiff(Reverse, Const(mfp_copy_two!), Const, Duplicated(u, du), Duplicated(v, dv), Const(2))
    @test u == [v[2], v[1]]
    @test dv == [3.0, 2.0]
    @test du == [0.0, 0.0]
end

# One array, reached both as each path of the first copy has loaded it and through the merge of these.
# Each has only one type there. All the arrays are constant.
function mfp_copy_and_write(u, v, w, j, x)
    @inbounds u[1] = v[2]
    @inbounds u[j] = 2 * w[1]
    return x[1]^2
end
# The second copy goes to either of two arrays.
function mfp_copy_and_choose(u, v, w, c, x)
    @inbounds u[1] = v[2]
    @inbounds (c ? u : w)[2] = v[1]
    return x[1]^2
end
# The second copy is always of a `Float32`.
function mfp_copy_and_single(u, v, j, x)
    a = @inbounds v[1]
    if a isa Float32
        @inbounds u[1] = v[2]
        @inbounds u[j] = a
    end
    return x[1]^2
end

@testset "A constant array reached in two ways, of $T" for T in (Float32, Float64)
    for v in (mfp_bits((Float64, T), [0.4, 0.8]), mfp_bits((Float32, T), [0.4, 0.8]))
        u, dx = mfp_bits((Float32, Float64), [0.0, 1.0]), [0.0]
        autodiff(Reverse, Const(mfp_copy_and_write), Active, Const(u), Const(v), Const(T[0.5]), Const(2), Duplicated([3.0], dx))
        @test dx == [6.0]
        @test u == [v[2], 1.0]
        dx = [0.0]
        autodiff(Reverse, Const(mfp_copy_and_choose), Active, Const(u), Const(v), Const(copy(u)), Const(true), Duplicated([3.0], dx))
        @test dx == [6.0]
        @test u == [v[2], v[1]]
    end
    u, v, dx = mfp_bits((Float64, Float64), [0.0, 1.0]), mfp_bits((Float32, T), [0.4, 0.8]), [0.0]
    autodiff(Reverse, Const(mfp_copy_and_single), Active, Const(u), Const(v), Const(2), Duplicated([3.0], dx))
    @test dx == [6.0]
    @test u == [v[2], v[1]]
end

# The type of the copy to the field is not known. The other copy must stay as it is then, or the two
# types it can have stop Enzyme where no derivative is lost.
mfp_hold_and_copy(holder, u, v, x) = (u[1] = v[2]; holder.t = v[1]; x[1]^2)

@testset "A copy beside one that is left alone, of $T" for T in ((Float64, Float64), (Float32, Float64), (Float64, Float32))
    dx = [0.0]
    autodiff(
        Reverse, Const(mfp_hold_and_copy), Active, Const(MFPHolder(0.0)), Const(mfp_bits(T, [0.0, 0.0])),
        Const(mfp_bits(T, [0.4, 0.8])), Duplicated([3.0], dx)
    )
    @test dx == [6.0]
end

@testset "Copies in Forward, of $T" for T in ((Float64, Float64), (Float32, Float32), (Float32, Float64))
    for dv in (nothing, mfp_bits(T, [2.0, 3.0]))
        u, v = mfp_bits(T, [0.0, 0.0]), mfp_bits(T, [0.4, 0.8])
        du = mfp_bits(T, [5.0, 6.0])
        autodiff(Forward, Const(mfp_copy_loop!), Const, Duplicated(u, du), dv === nothing ? Const(v) : Duplicated(v, dv))
        @test du == (dv === nothing ? [0.0, 0.0] : [2.0, 3.0])
    end
end

function mfp_copied(x, s)
    v = Union{Float32, Float64}[mfp_cell(a, s) for a in x]
    w = similar(v)
    for i in eachindex(v, w)
        w[i] = v[i]
    end
    return Float64(sum(w))
end

function mfp_sum_and_copy(x, s)
    v = Union{Float32, Float64}[mfp_cell(a, s) for a in x]
    w = similar(v)
    for i in eachindex(v, w)
        w[i] = v[i]
    end
    return Float64(sum(v)) + 2 * Float64(w[1] + w[2])
end

# Arrays whose elements all turn out to be of one type are the ones that lost a derivative.
@testset "$f at $x" for (f, weights) in (mfp_copied => [1, 1, 1], mfp_sum_and_copy => [3, 3, 1]),
        x in ([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], [0.1, 0.7, 0.3])
    dx = zero(x)
    stopped = try
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(1.5))
        false
    catch err
        err isa Enzyme.Compiler.EnzymeError || rethrow()
        true
    end
    @test stopped || dx ≈ weights .* mfp_slope.(x, 1.5)
end

@testset "$f" for f in (
        mfp_one, mfp_two, mfp_mix, mfp_from32, mfp_from64, mfp_from_first, mfp_last,
        mfp_array_sum, mfp_reduce, mfp_maximum, mfp_calls, mfp_reset, mfp_two_totals, mfp_split,
    )
    s = 1.5
    for x in MFP_POINTS
        expected = mfp_expected(f, x, s)
        dx = zero(x)
        result = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(copy(x), dx), Const(s))
        @test result[2] == f(x, s)
        @test dx ≈ expected rtol = 1.0e-6
        forward = map(eachindex(x)) do i
            only(autodiff(Forward, Const(f), Duplicated(copy(x), Float64.(eachindex(x) .== i)), Const(s)))
        end
        @test forward ≈ expected rtol = 1.0e-6
    end
end

# The two bit tests bring both float types into the pass. On Julia 1.12 the bounds
# check stores the column in the tuple it would pass to throw_boundserror.
function mfp_pick_index(x, a)
    (issubnormal(x) || issubnormal(Float64(x) + 1)) && return -x
    if x > 1
        a[1] > 0 || return -x
        col = 1
    else
        a[2] > 0 || return zero(x)
        col = 2
    end
    return x * Float32(a[1, col])
end

@testset "Bounds checks keep integer indices" begin
    a = [3.0 5.0]
    for (x, slope) in ((2.5f0, 3.0f0), (0.5f0, 5.0f0))
        @test only(autodiff(Forward, mfp_pick_index, Duplicated(x, 1.0f0), Const(a))) == slope
        @test only(autodiff(Reverse, mfp_pick_index, Active, Active(x), Const(a)))[1] == slope
    end
end

# The same bytes read as numbers of two types have no derivative with respect to either:
# the array is not one of a union, and Reverse must go on refusing it.
function mfp_reinterpreted(x)
    v = copy(x)
    GC.@preserve v begin
        p = pointer(v)
        a = unsafe_load(p)
        b = unsafe_load(Ptr{Float32}(p), 2)
    end
    return 2a + Float64(b)
end

@testset "Bytes read as both types are still refused" begin
    @test_throws Enzyme.Compiler.EnzymeError autodiff(Reverse, Const(mfp_reinterpreted), Active, Duplicated([1.5, 2.5], zeros(2)))
end

@testset "The repair is registered" begin
    @test Enzyme.has_dogfood_repair(:mixed_float_payloads)
    @test Enzyme.has_dogfood_repair(:mixed_float_integer_stores)
    @test Enzyme.has_dogfood_repair(:rejoined_float_loads)
end
