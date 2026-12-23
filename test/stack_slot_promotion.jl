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
