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
    result = try
        open(dump, "w") do io
            redirect_stderr(io) do
                autodiff(ReverseWithPrimal, branch_kernel, Active, Duplicated(bufs, dbufs), Duplicated(x, dx))
            end
        end
    finally
        Enzyme.Compiler.DumpPostEnzyme[] = false
    end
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
        LLVM.@dispose m = parse(LLVM.Module, read(dump, String)) begin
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
