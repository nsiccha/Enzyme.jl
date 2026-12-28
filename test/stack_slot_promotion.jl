using Enzyme, Test
using Enzyme: LLVM
using Enzyme.Compiler: promote_stack_slots!

# A loop whose body takes one of two branches and then a common block. Each of the `n`
# sums is added to in the branch taken and again in the common block, and each of the
# `n` records holds which branch the iteration took: slots that several blocks store
# to and several blocks use. The result is `n * (sum + record)` with
# `sum = (iters + 1) ÷ 2 * x - 2 * (iters ÷ 2) * x + iters` and `record` the parity
# of `iters - 1`.
function branch_slots(n, typed; name = "diffe_branches")
    double = typed ? "double*" : "ptr"
    byte = typed ? "i8*" : "ptr"
    io = IOBuffer()
    println(io, "define double @$name(i64 %iters, double %x) {\nentry:")
    for i in 1:n
        println(io, "  %s$i = alloca double, align 8")
        println(io, "  %w$i = alloca i8, align 1")
        println(io, "  store double 0.0, $double %s$i, align 8")
    end
    println(io, "  br label %head\nhead:")
    println(io, "  %i = phi i64 [0, %entry], [%next, %latch]")
    println(io, "  %bit = and i64 %i, 1")
    println(io, "  %even = icmp eq i64 %bit, 0")
    println(io, "  br i1 %even, label %left, label %right")
    for (block, op, taken) in (("left", "fadd double %a_, %x", 0), ("right", "fsub double %a_, %twice", 1))
        println(io, "$block:")
        block == "right" && println(io, "  %twice = fmul double %x, 2.0")
        for i in 1:n
            println(io, "  %a$block$i = load double, $double %s$i, align 8")
            println(io, "  %b$block$i = ", replace(op, "%a_" => "%a$block$i"))
            println(io, "  store double %b$block$i, $double %s$i, align 8")
            println(io, "  store i8 $taken, $byte %w$i, align 1")
        end
        println(io, "  br label %latch")
    end
    println(io, "latch:")
    for i in 1:n
        println(io, "  %c$i = load double, $double %s$i, align 8")
        println(io, "  %d$i = fadd double %c$i, 1.0")
        println(io, "  store double %d$i, $double %s$i, align 8")
    end
    println(io, "  %next = add i64 %i, 1")
    println(io, "  %done = icmp eq i64 %next, %iters")
    println(io, "  br i1 %done, label %exit, label %head\nexit:")
    for i in 1:n
        println(io, "  %o$i = load double, $double %s$i, align 8")
        println(io, "  %r$i = load i8, $byte %w$i, align 1")
        println(io, "  %f$i = uitofp i8 %r$i to double")
        println(io, "  %g$i = fadd double %o$i, %f$i")
        println(io, "  %sum$i = fadd double ", i == 1 ? "0.0" : "%sum$(i - 1)", ", %g$i")
    end
    println(io, "  ret double %sum$n\n}")
    return String(take!(io))
end

branch_slots_value(n, iters, x) = n * (cld(iters, 2) * x - 2 * fld(iters, 2) * x + iters + isodd(iters - 1))

slot_count(f) = count(i -> i isa LLVM.AllocaInst, first(f.blocks).instructions)

@testset "The loaded libEnzyme promotes stack slots" begin
    @test Enzyme.API.optional_symbol(:EnzymePromoteStackSlots) != C_NULL
end

@testset "Slots that several blocks store to become PHIs" begin
    LLVM.Context() do ctx
        ir = branch_slots(3, LLVM.supports_typed_pointers(ctx))
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            f = m.functions["diffe_branches"]
            @test slot_count(f) == 6
            # Three floating-point slots: the default threshold and a higher one leave the
            # function alone.
            before = string(m)
            @test !promote_stack_slots!(f)
            @test !promote_stack_slots!(f, 4)
            @test before == string(m)
            @test promote_stack_slots!(f, 3)
            LLVM.verify(m)
            @test slot_count(f) == 0
            @test !occursin("alloca", string(f))
            @test !promote_stack_slots!(f, 3)
            promoted = string(m)
            LLVM.@dispose control = parse(LLVM.Module, before) begin
                LLVM.run!(LLVM.SROAPass(), control)
                LLVM.verify(control)
                reference = string(control)
                @test count("= phi", promoted) == count("= phi", reference)
                run_promoted = @eval (n, x) -> Base.llvmcall(($promoted, "diffe_branches"), Float64, Tuple{Int64, Float64}, n, x)
                run_reference = @eval (n, x) -> Base.llvmcall(($reference, "diffe_branches"), Float64, Tuple{Int64, Float64}, n, x)
                for iters in (1, 2, 3, 8), x in (0.25, -2.0)
                    got = Base.invokelatest(run_promoted, Int64(iters), x)
                    @test got == Base.invokelatest(run_reference, Int64(iters), x)
                    @test got == branch_slots_value(3, iters, x)
                end
            end
        end
    end
end

@testset "Only large Reverse functions are touched" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ir = branch_slots(2100, typed) * branch_slots(2, typed; name = "diffe_small") *
            branch_slots(2100, typed; name = "other")
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            large = m.functions["diffe_branches"]
            small = string(m.functions["diffe_small"])
            other = string(m.functions["other"])
            LLVM.run!(Enzyme.Compiler.PromoteStackSlotsPass(), m)
            LLVM.verify(m)
            @test slot_count(large) == 0
            @test string(m.functions["diffe_small"]) == small
            @test string(m.functions["other"]) == other
        end
    end
end

@testset "Slots LLVM promotes at the cost of their uses stay" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        ir = """
        declare void @seen(double)

        define double @diffe_kept(i64 %n, double %x) {
        entry:
          %once = alloca double, align 8
          %local = alloca double, align 8
          %both = alloca double, align 8
          store double %x, $ptr %once, align 8
          store double 0.0, $ptr %both, align 8
          %skip = icmp eq i64 %n, 0
          br i1 %skip, label %exit, label %body

        body:
          store double %x, $ptr %local, align 8
          %l = load double, $ptr %local, align 8
          %m = fmul double %l, 3.0
          store double %m, $ptr %local, align 8
          %k = load double, $ptr %local, align 8
          call void @seen(double %k)
          store double %k, $ptr %both, align 8
          br label %exit

        exit:
          %a = load double, $ptr %once, align 8
          %b = load double, $ptr %both, align 8
          %r = fadd double %a, %b
          ret double %r
        }
        """
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            f = m.functions["diffe_kept"]
            @test promote_stack_slots!(f, 3)
            LLVM.verify(m)
            text = string(f)
            # One store, and one block: left for LLVM. Two stores in two blocks: promoted.
            @test occursin("%once = alloca", text)
            @test occursin("%local = alloca", text)
            @test !occursin("%both = alloca", text)
            @test occursin("0.000000e+00, %entry ]", text)
            @test occursin("[ %k, %body ]", text)
        end
    end
end

# What a derivative has for a value of its forward part that its reverse part reads under the same
# condition: one store that does not dominate the load. `%where` holds a pointer, which typed
# pointers store through a cast of the slot's address. Nothing stores to `%never`.
late_slots_value(n, x) = n <= 0 ? 2x : (n == 1 ? x^2 + 3x : x^2 + 3x + x^3)

@testset "Slots with one store that does not dominate the load" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ptr = typed ? "double*" : "ptr"
        slot = typed ? "double**" : "ptr"
        keep = typed ? """
            %raw = bitcast double** %where to i8**
            %cell8 = bitcast double* %cell to i8*
            store i8* %cell8, i8** %raw, align 8""" : "store ptr %cell, ptr %where, align 8"
        ir = """
        define double @diffe_late(i64 %n, double %x) {
        entry:
          %kept = alloca double, align 8
          %twice = alloca double, align 8
          %never = alloca double, align 8
          %cell = alloca double, align 8
          %where = alloca $ptr, align 8
          store double %x, $ptr %cell, align 8
          %pos = icmp sgt i64 %n, 0
          br i1 %pos, label %forward, label %middle

        forward:
          %sq = fmul double %x, %x
          store double %sq, $ptr %kept, align 8
        $keep
          %unused = load double, $ptr %never, align 8
          %big = icmp sgt i64 %n, 1
          br i1 %big, label %again, label %middle

        again:
          %cube = fmul double %sq, %x
          store double %cube, $ptr %twice, align 8
          br label %middle

        middle:
          %base = fmul double %x, 2.0
          br i1 %pos, label %reverse, label %exit

        reverse:
          %k = load double, $ptr %kept, align 8
          %w = load $ptr, $slot %where, align 8
          %c = load double, $ptr %w, align 8
          %s0 = fadd double %k, %base
          %s = fadd double %s0, %c
          %unused2 = load double, $ptr %never, align 8
          %big2 = icmp sgt i64 %n, 1
          br i1 %big2, label %reverse2, label %exit

        reverse2:
          %t = load double, $ptr %twice, align 8
          %u = fadd double %s, %t
          br label %exit

        exit:
          %r = phi double [ %u, %reverse2 ], [ %s, %reverse ], [ %base, %middle ]
          ret double %r
        }
        """
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            f = m.functions["diffe_late"]
            before = string(m)
            @test promote_stack_slots!(f, 3)
            LLVM.verify(m)
            text = string(f)
            # `%cell` stays: its address is stored.
            @test slot_count(f) == 1
            @test occursin("%cell = alloca", text)
            @test !occursin("bitcast double**", text)
            promoted = string(m)
            LLVM.@dispose control = parse(LLVM.Module, before) begin
                LLVM.run!(LLVM.SROAPass(), control)
                LLVM.verify(control)
                reference = string(control)
                @test count("= phi", promoted) == count("= phi", reference)
                run_promoted = @eval (n, x) -> Base.llvmcall(($promoted, "diffe_late"), Float64, Tuple{Int64, Float64}, n, x)
                run_reference = @eval (n, x) -> Base.llvmcall(($reference, "diffe_late"), Float64, Tuple{Int64, Float64}, n, x)
                for n in (0, 1, 2, 5), x in (0.25, -2.0)
                    got = Base.invokelatest(run_promoted, Int64(n), x)
                    @test got == Base.invokelatest(run_reference, Int64(n), x)
                    @test got == late_slots_value(n, x)
                end
            end
        end
    end
end

@testset "Promote the caches whose addresses InstCombine merged" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ptr = typed ? "double*" : "ptr"
        slot = typed ? "double**" : "ptr"
        ir = """
        define $ptr @diffe_caches(i1 %cond, $ptr %base) {
        entry:
          %adj = alloca double, align 8
          %a = alloca $ptr, align 8
          %b = alloca $ptr, align 8
          br i1 %cond, label %forward_a, label %forward_b
        forward_a:
          %x = getelementptr double, $ptr %base, i64 1
          store $ptr %x, $slot %a, align 8
          br label %middle
        forward_b:
          %y = getelementptr double, $ptr %base, i64 2
          store $ptr %y, $slot %b, align 8
          br label %middle
        middle:
          br i1 %cond, label %left, label %right
        left:
          br label %join
        right:
          br label %join
        join:
          %where = phi $slot [ %a, %left ], [ %b, %right ]
          %value = load $ptr, $slot %where, align 8, !noalias !0
          ret $ptr %value
        }
        !0 = !{!1}
        !1 = distinct !{!1, !2}
        !2 = distinct !{!2}
        """
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            f = m.functions["diffe_caches"]
            before = string(m)
            @test !Enzyme.Compiler.sink_adjoint_initializers!(f)
            @test string(m) == before
            @test !promote_stack_slots!(f, 1)
            @test Enzyme.Compiler.sink_adjoint_initializers!(f, 1)
            LLVM.verify(m)
            @test count("!noalias ", string(f)) == 2
            @test promote_stack_slots!(f, 1)
            LLVM.verify(m)
            @test slot_count(f) == 1
            @test occursin("%adj = alloca", string(f))
        end
        # No speculation, no motion past a write, and no change to a shared
        # address or to a volatile or atomic access.
        for text in (
                replace(ir, "br label %join" => "br i1 %cond, label %join, label %skip\nskip:\n  ret $ptr null"; count = 1),
                replace(ir, "%value =" => "store $ptr null, $slot %a, align 8\n  %value ="),
                replace(ir, "[ %b, %right ]" => "[ null, %right ]"),
                replace(ir, "ret $ptr %value" => "%again = load $ptr, $slot %where\n  ret $ptr %value"),
                replace(ir, "load $ptr" => "load volatile $ptr"),
                replace(ir, "load $ptr, $slot %where," => "load atomic $ptr, $slot %where monotonic,"),
            )
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                LLVM.verify(m)
                before = string(m)
                @test !Enzyme.Compiler.sink_adjoint_initializers!(m.functions["diffe_caches"], 1)
                @test string(m) == before
            end
        end
    end
end

# `n` steps that each fill a record under a condition, and as many that read it back later
# under the same condition, as the forward and the reverse part of a derivative do with what
# a call leaves for its reverse. Each record is cleared first and has a lifetime.
function record_slots(n, typed)
    rec = "{ double, i64, [2 x double] }"
    double, int, byte, slot = typed ? ("double*", "i64*", "i8*", "$rec*") : ("ptr", "ptr", "ptr", "ptr")
    suffix = typed ? "p0i8" : "p0"
    io = IOBuffer()
    println(io, "declare void @llvm.memset.$suffix.i64($byte, i8, i64, i1)")
    println(io, "declare void @llvm.lifetime.start.$suffix(i64, $byte)")
    println(io, "define double @diffe_records(i64 %bits, double %x) {\nentry:\n  %adj = alloca double, align 8")
    for i in 1:n
        println(io, "  %s$i = alloca $rec, align 8")
        println(io, "  %b$i = bitcast $slot %s$i to $byte")
    end
    for i in 1:n
        println(io, "  call void @llvm.lifetime.start.$suffix(i64 32, $byte %b$i)")
        println(io, "  call void @llvm.memset.$suffix.i64($byte align 8 %b$i, i8 0, i64 32, i1 false)")
    end
    println(io, "  br label %f1")
    field(name, i, path) = "  %$name$i = getelementptr inbounds $rec, $slot %s$i, i32 0, $path"
    for i in 1:n
        println(io, "f$i:\n  %m$i = and i64 %bits, $(1 << (i - 1))\n  %t$i = icmp eq i64 %m$i, 0")
        println(io, "  br i1 %t$i, label %g$i, label %w$i\nw$i:")
        println(io, field("p", i, "i32 0"), "\n  %u$i = fmul double %x, $i.0\n  store double %u$i, $double %p$i, align 8")
        println(io, field("q", i, "i32 1"), "\n  %v$i = add i64 %bits, $i\n  store i64 %v$i, $int %q$i, align 8")
        println(io, field("z", i, "i32 2, i32 1"), "\n  %y$i = fadd double %x, $i.0\n  store double %y$i, $double %z$i, align 8")
        println(io, "  br label %g$i\ng$i:\n  br label %", i < n ? "f$(i + 1)" : "r$n")
    end
    for i in n:-1:1
        println(io, "r$i:\n  %a$i = phi double [ ", i == n ? "0.0, %g$n" : "%o$(i + 1), %e$(i + 1)", " ]")
        println(io, "  br i1 %t$i, label %e$i, label %l$i\nl$i:")
        println(io, field("pp", i, "i32 0"), "\n  %uu$i = load double, $double %pp$i, align 8")
        println(io, field("qq", i, "i32 1"), "\n  %vv$i = load i64, $int %qq$i, align 8\n  %vf$i = sitofp i64 %vv$i to double")
        println(io, field("rr", i, "i32 2, i32 1"), "\n  %yy$i = load double, $double %rr$i, align 8")
        println(io, "  %h$i = fadd double %a$i, %uu$i\n  %j$i = fmul double %h$i, %yy$i\n  %k$i = fadd double %j$i, %vf$i")
        println(io, "  br label %e$i\ne$i:\n  %o$i = phi double [ %a$i, %r$i ], [ %k$i, %l$i ]")
        println(io, "  br label %", i > 1 ? "r$(i - 1)" : "exit")
    end
    println(io, "exit:\n  ret double %o1\n}")
    return String(take!(io))
end

function record_slots_value(n, bits, x)
    acc = 0.0
    for i in n:-1:1
        iszero(bits & (1 << (i - 1))) && continue
        acc = (acc + x * i) * (x + i) + (bits + i)
    end
    return acc
end

record_count(f) = count(i -> i isa LLVM.AllocaInst && Enzyme.Compiler.is_record(i.allocated_type), first(f.blocks).instructions)

@testset "Records are split so that their fields can be promoted" begin
    LLVM.Context() do ctx
        ir = record_slots(5, LLVM.supports_typed_pointers(ctx))
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            f = m.functions["diffe_records"]
            LLVM.verify(m)
            before = string(m)
            # One floating-point slot: the default threshold leaves the function alone.
            @test !promote_stack_slots!(f)
            @test before == string(m)
            @test record_count(f) == 5
            @test Enzyme.Compiler.drop_slot_lifetimes!(f)
            @test !occursin("call void @llvm.lifetime", string(f))
            @test !Enzyme.Compiler.drop_slot_lifetimes!(f)
            # libEnzyme alone promotes no field.
            @test Enzyme.API.EnzymePromoteStackSlots(f) == 0
            @test Enzyme.Compiler.split_record_slots!(f)
            LLVM.verify(m)
            @test record_count(f) == 0
            @test !occursin("volatile", string(f))
            # Each field is cleared by a store of its own.
            @test !occursin("call void @llvm", string(f))
            # Three fields of each record are read.
            @test Enzyme.API.EnzymePromoteStackSlots(f) == 15
            LLVM.verify(m)
        end
        LLVM.@dispose m = parse(LLVM.Module, ir) control = parse(LLVM.Module, ir) begin
            @test promote_stack_slots!(m.functions["diffe_records"], 1)
            LLVM.verify(m)
            for each in (m, control)
                LLVM.run!(LLVM.SROAPass(), each)
                # Deletes the clearing of the field that nothing reads, which SROA can leave.
                LLVM.run!(LLVM.InstCombinePass(), each)
                LLVM.verify(each)
                @test slot_count(each.functions["diffe_records"]) == 0
            end
            promoted, reference = string(m), string(control)
            @test !occursin("volatile", promoted)
            @test count("= phi", promoted) == count("= phi", reference)
            run_promoted = @eval (n, x) -> Base.llvmcall(($promoted, "diffe_records"), Float64, Tuple{Int64, Float64}, n, x)
            run_reference = @eval (n, x) -> Base.llvmcall(($reference, "diffe_records"), Float64, Tuple{Int64, Float64}, n, x)
            for bits in 0:31, x in (0.25, -2.0)
                got = Base.invokelatest(run_promoted, Int64(bits), x)
                @test got === Base.invokelatest(run_reference, Int64(bits), x)
                @test got ≈ record_slots_value(5, bits, x)
            end
        end
    end
end

# The slots of `branch_slots`, each with the lifetime that LLVM's inliner states for the slots
# of a function that it inlines.
function inlined_branch_slots(n, typed)
    ir = branch_slots(n, typed)
    byte, suffix = typed ? ("i8*", "p0i8") : ("ptr", "p0")
    starts, ends = IOBuffer(), IOBuffer()
    for (name, ty, len) in (("s", "double", 8), ("w", "i8", 1)), i in 1:n
        println(starts, "  %l$name$i = bitcast ", typed ? "$ty*" : "ptr", " %$name$i to $byte")
        println(starts, "  call void @llvm.lifetime.start.$suffix(i64 $len, $byte %l$name$i)")
        println(ends, "  call void @llvm.lifetime.end.$suffix(i64 $len, $byte %l$name$i)")
    end
    entry, rest = split(ir, "  br label %head\n"; limit = 2)
    lines = split(entry, '\n'; keepempty = false)
    is_slot = contains.(lines, " = alloca ")
    # The slots first, then their lifetimes, then the stores that initialize them.
    return string(
        "declare void @llvm.lifetime.start.$suffix(i64, $byte)\ndeclare void @llvm.lifetime.end.$suffix(i64, $byte)\n",
        join([lines[1:2]; lines[is_slot]], '\n'), '\n', String(take!(starts)), join(lines[.!is_slot][3:end], '\n'),
        "\n  br label %head\n", replace(rest, "  ret double" => String(take!(ends)) * "  ret double"),
    )
end

@testset "Slots with a lifetime, as in a derivative inlined into its caller" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ir = inlined_branch_slots(3, typed)
        LLVM.@dispose m = parse(LLVM.Module, ir) plain = parse(LLVM.Module, branch_slots(3, typed)) begin
            LLVM.verify(m)
            f, g = m.functions["diffe_branches"], plain.functions["diffe_branches"]
            before = string(m)
            # Below the threshold nothing changes, the lifetimes included.
            @test !promote_stack_slots!(f)
            @test string(m) == before
            @test Enzyme.API.EnzymePromoteStackSlots(f) == 0
            @test promote_stack_slots!(f, 1)
            LLVM.verify(m)
            @test promote_stack_slots!(g, 1)
            @test slot_count(f) == slot_count(g) == 0
            @test count("= phi", string(f)) == count("= phi", string(g))
        end
        # A slot whose address escapes, or with a volatile access, keeps its lifetime.
        byte, suffix = typed ? ("i8*", "p0i8") : ("ptr", "p0")
        for text in (
                replace(ir, "  br label %head\n" => "  call void @seen($byte %ls1)\n  br label %head\n"; count = 1) * "declare void @seen($byte)\n",
                replace(ir, "store double 0.0, " => "store volatile double 0.0, "; count = 1),
            )
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                f = m.functions["diffe_branches"]
                @test Enzyme.Compiler.drop_slot_lifetimes!(f)
                LLVM.verify(m)
                @test count("call void @llvm.lifetime.start.$suffix", string(f)) == 1
                @test count("call void @llvm.lifetime.end.$suffix", string(f)) == 1
            end
        end
    end
end

@testset "Records that must stay as they are" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ir = record_slots(2, typed)
        int = typed ? "i64*" : "ptr"
        byte = typed ? "i8*" : "ptr"
        for text in (
                # Accesses that are volatile in the program keep every record in the function.
                replace(ir, "load i64, $int %qq1" => "load volatile i64, $int %qq1"),
                replace(ir, "store i64 %v2" => "store volatile i64 %v2"),
                # No record is left that SROA could split.
                replace(ir, "ret double" => "call void @seen($byte %b1)\n  call void @seen($byte %b2)\n  ret double") *
                    "declare void @seen($byte)\n",
            )
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                LLVM.verify(m)
                before = string(m)
                @test !Enzyme.Compiler.split_record_slots!(m.functions["diffe_records"])
                @test string(m) == before
            end
        end
        # A record whose address escapes does not keep the other one in memory.
        text = replace(ir, "ret double" => "call void @seen($byte %b1)\n  ret double") * "declare void @seen($byte)\n"
        LLVM.@dispose m = parse(LLVM.Module, text) begin
            f = m.functions["diffe_records"]
            @test Enzyme.Compiler.split_record_slots!(f)
            LLVM.verify(m)
            @test record_count(f) == 1
            @test !occursin("volatile", string(f))
        end
    end
end

@testset "The printed slot counts" begin
    LLVM.Context() do ctx
        ir = record_slots(4, LLVM.supports_typed_pointers(ctx))
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            path = tempname()
            Enzyme.Compiler.PrintSlotCounts[] = true
            try
                open(io -> redirect_stderr(() -> promote_stack_slots!(m.functions["diffe_records"], 1), io), path, "w")
            finally
                Enzyme.Compiler.PrintSlotCounts[] = false
            end
            line = read(path, String)
            @test count("\n", line) == 1
            @test occursin("blocks, 5 slots, 0 promoted in ", line)
            @test occursin(" 12 fields of records promoted in ", line)
            @test occursin(" 0 records, 0 address used in another way", line)
            @test !occursin("diffe", line)
        end
    end
end

# Many separately allocated buffers handed over as one tuple, each array updated in its own
# loop. The loop body takes one of two branches, so the reverse pass adds to an adjoint in
# more than one block of the loop.
branch_buffer(i) = i % 3 == 0 ? fill(0.1 * i, 3) : i % 3 == 1 ? Ref(0.1 * i) : fill(0.1 * i, 1, 3)

@generated function branch_kernel(bufs::T, x::Vector{Float64}) where {T <: Tuple}
    body = Expr(:block, :(acc = x[1]), :(total = 0.0))
    for i in 1:fieldcount(T)
        b = Symbol(:b, i)
        push!(body.args, :($b = bufs[$i]))
        if fieldtype(T, i) <: Base.RefValue
            push!(body.args, :($b[] = $b[] * acc * x[2] + $(0.01 * i)), :(acc = sin($b[]) * 0.5 + acc * 0.5))
        else
            push!(
                body.args, quote
                    s = 0.0
                    for j in eachindex($b)
                        if isodd(j)
                            s += sin($b[j])
                        else
                            s += cos($b[j]) * x[2]
                        end
                        $b[j] = $b[j] * acc + x[2] * $(0.01 * i)
                    end
                    acc = s * 0.25 + acc * 0.5
                end
            )
        end
        # Every buffer reaches the result directly, so no derivative is lost in rounding.
        push!(body.args, :(total += acc))
    end
    push!(body.args, :(return total))
    return body
end

first_value(b::Base.RefValue) = b[]
first_value(b::Array) = b[1]
add_to_first_value!(b::Base.RefValue, delta) = b[] += delta
add_to_first_value!(b::Array, delta) = b[1] += delta

# The value with `delta` added to the first entry of buffer `at`, on fresh buffers.
function branch_value(x, n, at, delta)
    bufs = ntuple(branch_buffer, n)
    add_to_first_value!(bufs[at], delta)
    return branch_kernel(bufs, x)
end

function largest_reverse_function(m::LLVM.Module)
    best = nothing
    for f in LLVM.functions(m)
        startswith(LLVM.name(f), "diffe") || continue
        (best === nothing || length(LLVM.blocks(f)) > length(LLVM.blocks(best))) && (best = f)
    end
    return best
end

@testset "A Reverse gradient large enough for the promotion" begin
    # Enough buffers that the derivative holds more than 2,048 adjoints.
    n = 240
    h = 1.0e-6
    x = [0.3, 0.7]
    bufs = ntuple(branch_buffer, n)
    dbufs = map(Enzyme.make_zero, bufs)
    dx = zero(x)
    branch_kernel(ntuple(branch_buffer, n), x)
    # Keep the module as libEnzyme leaves it, to see below that this derivative is one
    # the promotion applies to.
    dump = tempname()
    Enzyme.Compiler.DumpPostEnzyme[] = true
    Enzyme.Compiler.PrintSlotCounts[] = true
    result = try
        open(dump, "w") do io
            redirect_stderr(io) do
                autodiff(ReverseWithPrimal, branch_kernel, Active, Duplicated(bufs, dbufs), Duplicated(x, dx))
            end
        end
    finally
        Enzyme.Compiler.DumpPostEnzyme[] = false
        Enzyme.Compiler.PrintSlotCounts[] = false
    end
    is_count = startswith("Enzyme stack slots: ")
    counts = filter(is_count, readlines(dump))
    # The module above is not what the compiler promotes: it first inlines the derivative
    # into its caller, which states lifetimes for the slots. Check what it did promote.
    @test length(counts) == 1
    promoted = match(r"(\d+) slots, (\d+) promoted in ", only(counts))
    @test parse(Int, promoted[2]) > parse(Int, promoted[1]) ÷ 4
    @test occursin(" 0 several stores,", only(counts))
    @test result[2] == branch_value(x, n, 1, 0.0)
    for k in eachindex(x)
        step = zero(x)
        step[k] = h
        @test dx[k] ≈ (branch_value(x + step, n, 1, 0.0) - branch_value(x - step, n, 1, 0.0)) / 2h rtol = 1.0e-6
    end
    # One buffer of each type, early and late in the tuple.
    for at in (1, 2, 3, n - 2, n - 1, n)
        expected = (branch_value(x, n, at, h) - branch_value(x, n, at, -h)) / 2h
        @test first_value(dbufs[at]) ≈ expected rtol = 1.0e-6
    end
    LLVM.Context() do ctx
        LLVM.@dispose m = parse(LLVM.Module, join(filter(!is_count, readlines(dump)), '\n')) begin
            f = largest_reverse_function(m)
            @test f !== nothing
            @test Enzyme.Compiler.large_reverse_function(f)
            # As in the compiler: simplify, place the zeros, then promote.
            LLVM.run!(LLVM.InstCombinePass(), m)
            Enzyme.Compiler.sink_adjoint_initializers!(f)
            before = slot_count(f)
            @test promote_stack_slots!(f)
            @test slot_count(f) < before
            LLVM.verify(f)
        end
    end
    rm(dump; force = true)
end
