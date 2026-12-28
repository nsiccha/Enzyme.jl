using Enzyme, Test
using Enzyme.Compiler: LLVM

# A value that is a `Float32` on some paths and a `Float64` on others is one payload of 8
# bytes with a tag beside it. LLVM carries the payload across merges as integers, or in a
# stack slot that is stored as one type and loaded as the other, and each read tests the
# tag first. Type analysis gives a value one type for all paths, so a sum of two such values
# raised `IllegalTypeAnalysisException`. `split_mixed_float_payloads!` gives each read a
# value of its own type, from the edges that its tag allows (repair `mixed_float_payloads`).

mixed_float_changes(mod) = Enzyme.Compiler.split_mixed_float_payloads!(mod.functions["test"])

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
end
