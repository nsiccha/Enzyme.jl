using Enzyme, Test
using Enzyme.Compiler: LLVM

# A local that a branch fills with a float on one side and an integer on the other,
# converted to one float type: `y::Float64 = c ? sqrt(x) : 0`. Julia keeps both in one
# payload, and the conversion reads it as an integer (`sitofp`) and as a float (a
# bitcast), each behind a select on the branch's own condition. Type analysis gives a
# value one layout, so `simplify_conditioned_selects!` hands each read the payload of
# its own outcome first. The payload arrives as a PHI of the branch's two edges, with a
# call's result on one of them, or as a load through a select of two addresses.

function payload_phi_fixture(;
        float_payload = false, exit_in_arm = false, merge_in_arm = false, loop_in_arm = false,
        entered_arm = false, third_edge = false, unrelated = false, observed = false,
    )
    arm = if exit_in_arm
        """
        arm:
            %valid = fcmp oge double %x, 0.0
            br i1 %valid, label %compute, label %fail
        fail:
            call void @fail()
            unreachable
        compute:
        """
    elseif merge_in_arm
        """
        arm:
            br i1 %other, label %one, label %two
        one:
            br label %compute
        two:
            br label %compute
        compute:
        """
    elseif loop_in_arm
        # The branch enters the loop at its header, which the latch enters too.
        """
        arm:
            %count = phi i64 [ 0, %dispatch ], [ %next, %latch ]
            %next = add i64 %count, 1
            br label %latch
        latch:
            %again = icmp slt i64 %next, 4
            br i1 %again, label %arm, label %compute
        compute:
        """
    else
        "arm:"
    end
    last_arm = exit_in_arm || merge_in_arm || loop_in_arm ? "compute" : "arm"
    # With `entered_arm` something other than the branch also enters the arm.
    entry = third_edge ? "br i1 %other, label %merge, label %dispatch" :
        entered_arm ? "br i1 %other, label %arm, label %dispatch" : "br label %dispatch"
    extra = third_edge ? ", [ $(float_payload ? "0.0" : "7"), %entry ]" : ""
    condition = unrelated ? "%other" : "%condition"
    observe = observed ? "call void @observe($(float_payload ? "double" : "i64") %payload)" : ""
    body = if float_payload
        # LLVM 18 and later: the integer 3 is the `double` constant with its bits.
        """
            %payload = phi double [ %value, %$last_arm ], [ 0x0000000000000003, %dispatch ]$extra
            $observe
            %asbits = bitcast double %payload to i64
            %asint = sitofp i64 %asbits to double
            %result = select i1 $condition, double %asint, double %payload
        """
    else
        # LLVM 15: the float is the integer with its bits.
        """
            %payload = phi i64 [ %bits, %$last_arm ], [ 3, %dispatch ]$extra
            $observe
            %asfloat = bitcast i64 %payload to double
            %asint = sitofp i64 %payload to double
            %result = select i1 $condition, double %asint, double %asfloat
        """
    end
    return parse(
        LLVM.Module, """
        declare double @compute(double)
        declare void @fail()
        declare void @observe($(float_payload ? "double" : "i64"))
        define double @test(i1 %condition, i1 %other, double %x) {
        entry:
            $entry
        dispatch:
            br i1 %condition, label %merge, label %arm
        $arm
            %value = call double @compute(double %x)
            %bits = bitcast double %value to i64
            br label %merge
        merge:
        $body
            ret double %result
        }
        """
    )
end

named_instructions(mod) = Dict(inst.name => inst for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
count_instructions(mod, T) = count(inst isa T for bb in (mod.functions["test"]).blocks for inst in bb.instructions)
calls_in(mod, block) = [inst for bb in (mod.functions["test"]).blocks if bb.name == block for inst in bb.instructions if inst isa LLVM.CallInst]

# The value `phi` takes on the edge from the block named `block`.
function incoming_from(phi, block)
    for (value, bb) in phi.incoming
        bb.name == block && return value
    end
    return nothing
end

@testset "A PHI of a branch's two edges is read one edge at a time" begin
    LLVM.Context() do ctx
        # The arm may be one block, or hold an exit that never returns, a merge of its
        # own, or a loop that the branch enters at its header.
        for float_payload in (false, true),
                options in ((;), (; exit_in_arm = true), (; merge_in_arm = true), (; loop_in_arm = true), (; observed = true))
            mod = payload_phi_fixture(; float_payload, options...)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 2
            LLVM.verify(mod)
            insts = named_instructions(mod)
            result = insts["result"]
            last_arm = (insts["value"]).parent.name
            @test last_arm == (isempty(options) || get(options, :observed, false) ? "arm" : "compute")
            # The integer side is the number the constant stands for.
            integer = result.operands[2]
            @test integer isa LLVM.ConstantFP && convert(Float64, integer) == 3.0
            # The float side reads a PHI that only carries the arm's value.
            edge = result.operands[3]
            float_payload || (edge = edge.operands[1])
            @test edge isa LLVM.PHIInst
            @test incoming_from(edge, last_arm) == insts[float_payload ? "value" : "bits"]
            @test incoming_from(edge, "dispatch") isa LLVM.UndefValue
            # The call stays where it was and runs once.
            @test count_instructions(mod, LLVM.CallInst) == 1 + get(options, :exit_in_arm, false) + get(options, :observed, false)
            # The merged payload goes away unless something else still reads it.
            @test haskey(insts, "payload") == get(options, :observed, false)
            get(options, :observed, false) && @test (only(calls_in(mod, "merge"))).operands[1] == insts["payload"]
        end
        # An arm that something else enters, an edge into the merge from before the
        # branch, and a select on another condition prove nothing.
        for float_payload in (false, true), options in ((; entered_arm = true), (; third_edge = true), (; unrelated = true))
            mod = payload_phi_fixture(; float_payload, options...)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
            LLVM.verify(mod)
            insts = named_instructions(mod)
            @test ((insts["asint"]).operands[1]) == insts[float_payload ? "asbits" : "payload"]
            @test count_instructions(mod, LLVM.PHIInst) == 1
        end
    end
end

@testset "A loop carries the selected number and its test separately" begin
    LLVM.Context() do ctx
        # The two PHIs list the same edges in opposite orders. Only a test
        # that agrees on both edges can separate the two kinds of number.
        for matched in (true, false)
            tag = matched ? "%next" : "%other"
            mod = parse(
                LLVM.Module, """
                declare void @observe(i64)
                define double @test(i1 %first, i1 %next, i1 %other, i1 %again, i64 %x, i64 %y, i64 %i, i64 %j) {
                entry:
                    %start = select i1 %first, i64 %x, i64 %i
                    br label %loop
                loop:
                    %payload = phi i64 [ %start, %entry ], [ %step, %back ]
                    %tag = phi i1 [ $tag, %back ], [ %first, %entry ]
                    call void @observe(i64 %payload)
                    %asfloat = bitcast i64 %payload to double
                    %asint = sitofp i64 %payload to double
                    %result = select i1 %tag, double %asfloat, double %asint
                    br i1 %again, label %back, label %exit
                back:
                    %step = select i1 %next, i64 %y, i64 %j
                    br label %loop
                exit:
                    ret double %result
                }
                """
            )
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == (matched ? 2 : 0)
            LLVM.verify(mod)
            insts = named_instructions(mod)
            @test only(calls_in(mod, "loop")).operands[1] == insts["payload"]
            result = insts["result"]
            floats = result.operands[2].operands[1]
            integers = result.operands[3].operands[1]
            if matched
                @test incoming_from(floats, "entry").name == "x"
                @test incoming_from(floats, "back").name == "y"
                @test incoming_from(integers, "entry").name == "i"
                @test incoming_from(integers, "back").name == "j"
            else
                @test floats == integers == insts["payload"]
            end
        end
    end
end

@testset "A loop carries a number that is an integer only at its start" begin
    LLVM.Context() do ctx
        # Two tests read one number: one asks for the integer, the other for the float. An edge whose
        # test is not known leaves the number as it is.
        for known in (true, false)
            first = known ? "true" : "%first"
            mod = parse(
                LLVM.Module, """
                define double @test(i1 %first, i1 %again, double %x) {
                entry:
                    br label %loop
                loop:
                    %payload = phi i64 [ 3, %entry ], [ %bits, %back ]
                    %isint = phi i1 [ $first, %entry ], [ false, %back ]
                    %isfloat = phi i1 [ false, %entry ], [ true, %back ]
                    %asfloat = bitcast i64 %payload to double
                    %asint = sitofp i64 %payload to double
                    %one = select i1 %isint, double %asint, double %asfloat
                    %two = select i1 %isfloat, double %asfloat, double %asint
                    %both = fadd double %one, %two
                    %next = fadd double %both, %x
                    br i1 %again, label %back, label %exit
                back:
                    %bits = bitcast double %next to i64
                    br label %loop
                exit:
                    ret double %next
                }
                """
            )
            Enzyme.Compiler.simplify_conditioned_selects!(mod)
            LLVM.verify(mod)
            insts = named_instructions(mod)
            two = insts["two"]
            @test two.operands[3] isa LLVM.ConstantFP && convert(Float64, two.operands[3]) == 3.0
            floats = two.operands[2].operands[1]
            @test incoming_from(floats, "entry") isa LLVM.UndefValue
            @test incoming_from(floats, "back").name == "bits"
            one = insts["one"]
            if known
                @test one.operands[2] isa LLVM.ConstantFP && convert(Float64, one.operands[2]) == 3.0
                @test incoming_from(one.operands[3].operands[1], "entry") isa LLVM.UndefValue
                @test !haskey(insts, "payload")
            else
                @test one.operands[2].operands[1] == one.operands[3].operands[1] == insts["payload"]
            end
        end
    end
end

@inline payload_column(x, c) = c == 1 ? x[1] : x[2]

# Keep the tuple in memory in the callee. The bounds check on the second
# read lets LLVM rotate the loop between choosing and using a column.
@noinline function payload_squares(x, columns, offsets)
    total = 0.0
    for c in columns
        total += (payload_column(x, c) - offsets[c])^2
    end
    return total
end

payload_total(x, columns, offsets) = payload_squares(x, columns, offsets)

@testset "Integer and floating-point columns in a loop" begin
    x = (Int8(-2), 3.25)
    offsets = [0.5, 1.0]
    for columns in (Int[], [1], [2], [1, 2, 2, 1, 2], [2, 1, 1, 2, 1])
        n1, n2 = count(==(1), columns), count(==(2), columns)
        doffsets = zero(offsets)
        grad, result = autodiff(
            ReverseWithPrimal, payload_total, Active, Active(x), Const(columns), Duplicated(offsets, doffsets),
        )
        @test result == 2.5^2 * n1 + 2.25^2 * n2
        @test grad[1] == (0, 4.5 * n2)
        @test doffsets == [5.0 * n1, -4.5 * n2]
    end
end

# Only a number that is read as both an integer and a float is the payload of a
# union. A merge of two floats, or of two references, keeps the treatment it had:
# nothing here has two layouts.
@testset "A merge that is not a union payload is left alone" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            declare double @compute(double)
            declare i8* @allocate()
            declare double @read(i8*)
            define double @test(i1 %condition, double %x, i8* %existing) {
            entry:
                br i1 %condition, label %merge, label %arm
            arm:
                %value = call double @compute(double %x)
                %fresh = call i8* @allocate()
                br label %merge
            merge:
                %number = phi double [ %value, %arm ], [ 1.0, %entry ]
                %reference = phi i8* [ %fresh, %arm ], [ %existing, %entry ]
                br i1 %condition, label %done, label %used
            used:
                %contents = call double @read(i8* %reference)
                %sum = fadd double %number, %contents
                ret double %sum
            done:
                %kept = fmul double %number, 2.0
                ret double %kept
            }
            """
        )
        # Both PHIs are read behind a branch on their own condition, and the constant
        # side would even be available there.
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
        LLVM.verify(mod)
        insts = named_instructions(mod)
        @test (insts["sum"]).operands[1] == insts["number"]
        @test (insts["kept"]).operands[1] == insts["number"]
        @test (insts["contents"]).operands[1] == insts["reference"]
        @test count_instructions(mod, LLVM.PHIInst) == 2
    end
end

# LLVM 18 and later: the float arm branches and reaches the merge from both of its
# blocks, so the merge has three edges, two of them for one outcome.
function payload_edges_fixture(; float_payload = false)
    ty = float_payload ? "double" : "i64"
    constant = float_payload ? "0x0000000000000003" : "3"
    one, two = float_payload ? ("%value1", "%value2") : ("%bits1", "%bits2")
    reads = if float_payload
        """
            %asbits = bitcast double %payload to i64
            %asint = sitofp i64 %asbits to double
            %result = select i1 %condition, double %asint, double %payload
        """
    else
        """
            %asfloat = bitcast i64 %payload to double
            %asint = sitofp i64 %payload to double
            %result = select i1 %condition, double %asint, double %asfloat
        """
    end
    return parse(
        LLVM.Module, """
        declare double @compute(double)
        define double @test(i1 %condition, i1 %other, double %x) {
        entry:
            br i1 %condition, label %merge, label %arm
        arm:
            br i1 %other, label %one, label %two
        one:
            %value1 = call double @compute(double %x)
            %bits1 = bitcast double %value1 to i64
            br label %merge
        two:
            %value2 = call double @compute(double 2.0)
            %bits2 = bitcast double %value2 to i64
            br label %merge
        merge:
            %payload = phi $ty [ $one, %one ], [ $two, %two ], [ $constant, %entry ]
        $reads
            ret double %result
        }
        """
    )
end

@testset "An arm that reaches the merge on two edges" begin
    LLVM.Context() do ctx
        for float_payload in (false, true)
            mod = payload_edges_fixture(; float_payload)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 2
            LLVM.verify(mod)
            insts = named_instructions(mod)
            result = insts["result"]
            integer = result.operands[2]
            @test integer isa LLVM.ConstantFP && convert(Float64, integer) == 3.0
            edge = result.operands[3]
            float_payload || (edge = edge.operands[1])
            @test edge isa LLVM.PHIInst && length(collect(edge.incoming)) == 3
            @test incoming_from(edge, "one") == insts[float_payload ? "value1" : "bits1"]
            @test incoming_from(edge, "two") == insts[float_payload ? "value2" : "bits2"]
            @test incoming_from(edge, "entry") isa LLVM.UndefValue
            @test !haskey(insts, "payload")
            @test count_instructions(mod, LLVM.CallInst) == 2
        end
    end
end

function payload_load_fixture(; one_outcome = false, unrelated = false, volatile = false)
    condition = unrelated ? "%other" : "%condition"
    float_side = one_outcome ? "0.0" : "%asfloat"
    return parse(
        LLVM.Module, """
        define double @test(i1 %condition, i1 %other, i64* %ints, double* %floats) {
        entry:
            %asints = bitcast double* %floats to i64*
            %address = select i1 %condition, i64* %ints, i64* %asints
            %payload = load $(volatile ? "volatile " : "")i64, i64* %address
            %asint = sitofp i64 %payload to double
            %asfloat = bitcast i64 %payload to double
            %result = select i1 $condition, double %asint, double $float_side
            ret double %result
        }
        """
    )
end

@testset "A load through a select of two addresses goes back on its branch" begin
    LLVM.Context() do ctx
        mod = payload_load_fixture()
        # One load put back on a branch, then two reads specialized.
        @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 3
        LLVM.verify(mod)
        fn = mod.functions["test"]
        loads = [inst for bb in fn.blocks for inst in bb.instructions if inst isa LLVM.LoadInst]
        @test length(loads) == 2
        # Each address is read only on its own side of the branch.
        @test (loads[1]).parent != (loads[2]).parent
        for load in loads
            @test length(collect(LLVM.predecessors(load.parent))) == 1
        end
        # Only the select of the two conversions is left. (The instructions that
        # moved behind the branch lost their names.)
        result = only([inst for bb in fn.blocks for inst in bb.instructions if inst isa LLVM.SelectInst])
        integer, float = result.operands[2], result.operands[3]
        @test integer isa LLVM.SIToFPInst && integer.operands[1] isa LLVM.PHIInst
        @test float isa LLVM.BitCastInst && float.operands[1] isa LLVM.PHIInst
        @test integer.operands[1] != float.operands[1]
        # Reads that prove one outcome or none leave the load alone, and so does a
        # volatile load.
        for options in ((; one_outcome = true), (; unrelated = true), (; volatile = true))
            mod = payload_load_fixture(; options...)
            @test Enzyme.Compiler.simplify_conditioned_selects!(mod) == 0
            LLVM.verify(mod)
            @test count_instructions(mod, LLVM.LoadInst) == 1
            @test count_instructions(mod, LLVM.SelectInst) == 2
        end
    end
end

# The reported function: the declared local takes the square root on the selected
# lanes and the integer 0 elsewhere. Its gradient is 1 on the selected lanes.
function payload_declared(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : 0
        total += y * y
    end
    return total
end
payload_declared_gradient(xs, active) = Float64.(active)

function payload_nonzero(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : 3
        total += y * xs[i]
    end
    return total
end
payload_nonzero_gradient(xs, active) = [active[i] ? 1.5 * sqrt(xs[i]) : 3.0 for i in eachindex(xs)]

# The conversion spelled out, with the integer on the taken side.
function payload_converted(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        total += convert(Float64, active[i] ? 2 : exp(xs[i]))
    end
    return total
end
payload_converted_gradient(xs, active) = [active[i] ? 0.0 : exp(xs[i]) for i in eachindex(xs)]

@noinline payload_count(x) = x > 1 ? 2 : 1
function payload_calls(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : payload_count(xs[i])
        total += y * xs[i]
    end
    return total
end
payload_calls_gradient(xs, active) = [active[i] ? 1.5 * sqrt(xs[i]) : Float64(payload_count(xs[i])) for i in eachindex(xs)]

# The branch tests the differentiated value itself.
function payload_guarded(xs)
    total = 0.0
    for i in eachindex(xs)
        y::Float64 = xs[i] > 1 ? log(xs[i]) : 0
        total += y * xs[i]
    end
    return total
end
payload_guarded_gradient(xs) = [xs[i] > 1 ? log(xs[i]) + 1 : 0.0 for i in eachindex(xs)]

# Other number types beside `Float64`.
function payload_bool(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? exp(xs[i]) : true
        total += y * xs[i]
    end
    return total
end
payload_bool_gradient(xs, active) = [active[i] ? exp(xs[i]) * (1 + xs[i]) : 1.0 for i in eachindex(xs)]

function payload_int32(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? exp(xs[i]) : Int32(4)
        total += y * xs[i]
    end
    return total
end
payload_int32_gradient(xs, active) = [active[i] ? exp(xs[i]) * (1 + xs[i]) : 4.0 for i in eachindex(xs)]

function payload_float32(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? exp(xs[i]) : 1.5f0
        total += y * xs[i]
    end
    return total
end
payload_float32_gradient(xs, active) = [active[i] ? exp(xs[i]) * (1 + xs[i]) : 1.5 for i in eachindex(xs)]

# The arms do more than one call: a loop on the float side, a branch with a call on
# each of its sides, and a loop on the integer side.
@inline function payload_partial(xs, i)
    s = 0.0
    for j in 1:i
        s += xs[j] * xs[j]
    end
    return s
end
function payload_loop(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? payload_partial(xs, i) : 0
        total += y
    end
    return total
end
payload_loop_gradient(xs, active) = [2 * xs[j] * count(active[j:end]) for j in eachindex(xs)]

function payload_branch(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? (xs[i] > 1 ? log(xs[i]) : exp(xs[i])) : 0
        total += y * xs[i]
    end
    return total
end
payload_branch_gradient(xs, active) = [active[i] ? (xs[i] > 1 ? log(xs[i]) + 1 : exp(xs[i]) * (1 + xs[i])) : 0.0 for i in eachindex(xs)]

@inline function payload_large(xs, i)
    n = 0
    for j in 1:i
        n += xs[j] > 1
    end
    return n
end
function payload_counted(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : payload_large(xs, i)
        total += y * xs[i]
    end
    return total
end
payload_counted_gradient(xs, active) = [active[i] ? 1.5 * sqrt(xs[i]) : Float64(payload_large(xs, i)) for i in eachindex(xs)]

# Both sides are array reads: LLVM loads the payload through a select of addresses.
function payload_arrays(xs, active, counts)
    total = 0.0
    for i in eachindex(xs, active, counts)
        y::Float64 = active[i] ? xs[i] : counts[i]
        total += y * xs[i]
    end
    return total
end
payload_arrays_gradient(xs, active, counts) = [active[i] ? 2 * xs[i] : Float64(counts[i]) for i in eachindex(xs)]

function payload_array_and_call(xs, active, counts)
    total = 0.0
    @inbounds for i in eachindex(xs, active, counts)
        y::Float64 = active[i] ? sqrt(xs[i]) : counts[i]
        total += y * xs[i]
    end
    return total
end
payload_array_and_call_gradient(xs, active, counts) = [active[i] ? 1.5 * sqrt(xs[i]) : Float64(counts[i]) for i in eachindex(xs)]

payload_scalar(x, flag) = (y::Float64 = flag ? sqrt(x) : 0; y * y + x)

function payload_single(xs, active)
    total = 0.0f0
    for i in eachindex(xs, active)
        y::Float32 = active[i] ? sqrt(xs[i]) : 0
        total += y * y
    end
    return total
end

function check_payload_gradient(f, gradient, xs, rest...)
    expected = gradient(xs, rest...)
    kept = copy(xs)
    dxs = zero(xs)
    primal = autodiff(ReverseWithPrimal, f, Active, Duplicated(xs, dxs), map(Const, rest)...)[2]
    @test primal ≈ f(xs, rest...)
    @test dxs ≈ expected
    dxs = fill(0.25, length(xs))
    autodiff(Reverse, f, Active, Duplicated(xs, dxs), map(Const, rest)...)
    @test dxs ≈ expected .+ 0.25
    dxs = zero(xs)
    autodiff(set_runtime_activity(Reverse), f, Active, Duplicated(xs, dxs), map(Const, rest)...)
    @test dxs ≈ expected
    for i in eachindex(xs)
        seed = zero(xs)
        seed[i] = 1
        @test autodiff(Forward, f, Duplicated(xs, seed), map(Const, rest)...)[1] ≈ expected[i]
    end
    if !isempty(xs)
        ones_seed, alternating = fill(1.0, length(xs)), [isodd(i) ? 1.0 : -1.0 for i in eachindex(xs)]
        batch = autodiff(Forward, f, BatchDuplicated(xs, (ones_seed, alternating)), map(Const, rest)...)[1]
        @test batch[1] ≈ sum(expected)
        @test batch[2] ≈ sum(expected .* alternating)
    end
    @test xs == kept
    return nothing
end

@testset "A declared float local filled by a branch with a float or an integer" begin
    active = [true, false, true, false, true]
    # The unselected lanes hold numbers whose square root does not exist.
    check_payload_gradient(payload_declared, payload_declared_gradient, [4.0, -1.0, 2.25, -3.0, 0.5], active)
    check_payload_gradient(payload_declared, payload_declared_gradient, Float64[], Bool[])
    check_payload_gradient(payload_declared, payload_declared_gradient, [-1.0, -2.0], [false, false])
    check_payload_gradient(payload_declared, payload_declared_gradient, [1.0, 2.0], [true, true])
    xs = [4.0, 0.25, 2.25, 1.5, 0.5]
    check_payload_gradient(payload_nonzero, payload_nonzero_gradient, xs, active)
    check_payload_gradient(payload_converted, payload_converted_gradient, xs, active)
    check_payload_gradient(payload_calls, payload_calls_gradient, xs, active)
    check_payload_gradient(payload_guarded, payload_guarded_gradient, xs)
    check_payload_gradient(payload_bool, payload_bool_gradient, xs, active)
    check_payload_gradient(payload_int32, payload_int32_gradient, xs, active)
    check_payload_gradient(payload_loop, payload_loop_gradient, xs, active)
    check_payload_gradient(payload_branch, payload_branch_gradient, xs, active)
    check_payload_gradient(payload_counted, payload_counted_gradient, xs, active)
    # A `Float32` fills half of the union's slot. LLVM 18 and later keep the other half from the
    # previous iteration and carry the slot around the loop.
    check_payload_gradient(payload_float32, payload_float32_gradient, xs, active)
    @test autodiff(Reverse, payload_scalar, Active, Active(2.0), Const(true))[1][1] ≈ 2.0
    @test autodiff(Reverse, payload_scalar, Active, Active(-2.0), Const(false))[1][1] ≈ 1.0
    @test autodiff(Forward, payload_scalar, Duplicated(2.0, 1.0), Const(true))[1] ≈ 2.0
    @test autodiff(Forward, payload_scalar, Duplicated(-2.0, 1.0), Const(false))[1] ≈ 1.0
    single = Float32[4, -1, 2.25]
    dsingle = zero(single)
    autodiff(Reverse, payload_single, Active, Duplicated(single, dsingle), Const([true, false, true]))
    @test dsingle ≈ Float32[1, 0, 1]
end

@testset "Both sides of the branch read an array" begin
    xs = [4.0, 0.25, 2.25, 1.5, 0.5]
    active = [true, false, true, false, true]
    counts = [7, -2, 3, 5, 1]
    check_payload_gradient(payload_array_and_call, payload_array_and_call_gradient, xs, active, counts)
    if v"1.12-" <= VERSION < v"1.13-" && Base.JLOptions().check_bounds == 1
        # Julia 1.12 with forced bounds checks: each side checks its index in blocks of
        # its own, so the two addresses merge in a PHI, which `nodecayed_phis!` has made a
        # PHI of the two `Memory` objects and a PHI of offsets before this pass runs
        # (Enzyme todo 0jam1t9). Julia 1.13 differentiates it.
        dxs = zero(xs)
        @test_broken (autodiff(Reverse, payload_arrays, Active, Duplicated(xs, dxs), Const(active), Const(counts)); dxs ≈ payload_arrays_gradient(xs, active, counts))
    else
        check_payload_gradient(payload_arrays, payload_arrays_gradient, xs, active, counts)
        # The integer array passed with a shadow, as a `Duplicated` container would hold it.
        dxs, dcounts = zero(xs), zero(counts)
        autodiff(Reverse, payload_arrays, Active, Duplicated(xs, dxs), Const(active), Duplicated(counts, dcounts))
        @test dxs ≈ payload_arrays_gradient(xs, active, counts)
    end
    @test counts == [7, -2, 3, 5, 1]
end
