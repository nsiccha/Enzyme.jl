using Enzyme, Test
using Enzyme: LLVM
using Enzyme.Compiler: ControlFlow, DistantLimits, demote_distant_values!, distant_limits

# Limits that make almost every value distant, to act on small functions.
const EAGER = DistantLimits(blocks = 2, window = 1, values = 1, work = 1)
const OFF = DistantLimits(blocks = typemax(Int))

function with_limits(f::F, limits) where {F}
    previous = distant_limits[]
    distant_limits[] = limits
    try
        return f()
    finally
        distant_limits[] = previous
    end
end

is_slot(inst) = inst isa LLVM.AllocaInst && startswith(LLVM.name(inst), "distant")
is_reload(inst) = inst isa LLVM.LoadInst && startswith(LLVM.name(inst), "distant.load")
instructions(f) = [inst for bb in f.blocks for inst in bb.instructions]

"""
The shape of a combined Reverse derivative: `n` values defined one per block, and then read in
the opposite order, one per block. Returns their sum, weighted by the order they are read in.
"""
function mirrored_ir(n; loop = false, twice = false)
    io = IOBuffer()
    println(io, "declare i32 @setjmp(i64)")
    println(io, "define i64 @mirrored(i64 %x) {")
    println(io, "entry:")
    twice && println(io, "  %jump = call i32 @setjmp(i64 0) returns_twice")
    println(io, "  br label %f1")
    for i in 1:n
        println(io, "f$i:")
        println(io, "  %v$i = mul i64 %x, $(2i + 1)")
        println(io, "  br label %", i == n ? "r$n" : "f$(i + 1)")
    end
    for i in n:-1:1
        sum = i == n ? "0" : "%s$(i + 1)"
        next = i == 1 ? "exit" : "r$(i - 1)"
        println(io, "r$i:")
        if loop
            # Adds the value three times.
            println(io, "  br label %b$i")
            println(io, "b$i:")
            println(io, "  %k$i = phi i64 [ 0, %r$i ], [ %l$i, %b$i ]")
            println(io, "  %t$i = phi i64 [ $sum, %r$i ], [ %s$i, %b$i ]")
            println(io, "  %s$i = add i64 %t$i, %v$i")
            println(io, "  %l$i = add i64 %k$i, 1")
            println(io, "  %c$i = icmp eq i64 %l$i, 3")
            println(io, "  br i1 %c$i, label %$next, label %b$i")
        else
            println(io, "  %w$i = mul i64 %v$i, $i")
            println(io, "  %s$i = add i64 $sum, %w$i")
            println(io, "  br label %$next")
        end
    end
    println(io, "exit:")
    println(io, "  ret i64 %s1")
    println(io, "}")
    return String(take!(io))
end

# The most values that are live at the start of a block.
function peak_live(f)
    cfg = ControlFlow(f)
    live = zeros(Int, length(cfg.blocks))
    for (def, ref) in enumerate(cfg.blocks), inst in LLVM.BasicBlock(ref).instructions
        is_slot(inst) && continue
        seen = Set{Int}()
        work = Int[]
        for use in inst.uses
            user = use.user
            if user isa LLVM.PHIInst
                for (val, bb) in user.incoming
                    val == inst && push!(work, cfg.position[Enzyme.Compiler.reference_key(bb.ref)])
                end
            else
                push!(work, cfg.position[Enzyme.Compiler.reference_key(user.parent.ref)])
            end
        end
        while !isempty(work)
            block = pop!(work)
            (block == def || block in seen) && continue
            push!(seen, block)
            append!(work, cfg.preds[block])
        end
        for block in seen
            live[block] += 1
        end
    end
    return maximum(live)
end

@testset "Values read in the opposite order" begin
    n = 2000
    LLVM.Context() do ctx
        LLVM.@dispose mod = parse(LLVM.Module, mirrored_ir(n)) begin
            f = mod.functions["mirrored"]
            @test peak_live(f) >= n
            @test demote_distant_values!(f, DistantLimits())
            LLVM.verify(mod)
            # Only what is read close to its definition may stay in a register.
            @test peak_live(f) <= 130
            @test n - 130 <= count(is_slot, instructions(f)) <= n + 1
            # Nothing is left to do.
            @test !demote_distant_values!(f, DistantLimits())
        end
        # Too few such values for the time they cost to matter.
        LLVM.@dispose mod = parse(LLVM.Module, mirrored_ir(300)) begin
            f = mod.functions["mirrored"]
            before = string(mod)
            @test !demote_distant_values!(f, DistantLimits())
            @test !demote_distant_values!(f, OFF)
            @test string(mod) == before
        end
        # A slot written after `setjmp` need not keep its value for the second return.
        LLVM.@dispose mod = parse(LLVM.Module, mirrored_ir(n; twice = true)) begin
            @test !demote_distant_values!(mod.functions["mirrored"], DistantLimits())
        end
    end
end

@testset "Loads stay out of small loops" begin
    LLVM.Context() do ctx
        LLVM.@dispose mod = parse(LLVM.Module, mirrored_ir(20; loop = true)) begin
            f = mod.functions["mirrored"]
            @test demote_distant_values!(f, DistantLimits(blocks = 4, window = 1, values = 1, work = 1))
            LLVM.verify(mod)
            reloads = filter(is_reload, instructions(f))
            @test length(reloads) >= 15
            cfg = ControlFlow(f)
            loops = [cfg.innermost[cfg.position[Enzyme.Compiler.reference_key(load.parent.ref)]] for load in reloads]
            @test all(iszero, loops)
            @test count(!iszero, cfg.innermost) == 20
        end
    end
end

@testset "Constant offsets are computed again, not stored" begin
    ir = """
    define i64 @offsets(i64 %address, i1 %again) {
    entry:
      %base = inttoptr i64 %address to i64*
      %field = getelementptr inbounds i64, i64* %base, i64 3
      br label %a
    a:
      br label %b
    b:
      br label %c
    c:
      br label %d
    d:
      %x = load i64, i64* %field, align 8
      ret i64 %x
    }
    """
    LLVM.Context() do ctx
        # Typed pointers do not parse once LLVM has only opaque ones.
        text = LLVM.version() < v"17" ? ir : replace(ir, "i64*" => "ptr")
        LLVM.@dispose mod = parse(LLVM.Module, text) begin
            f = mod.functions["offsets"]
            @test demote_distant_values!(f, EAGER)
            LLVM.verify(mod)
            last_block = collect(last(collect(f.blocks)).instructions)
            @test any(inst -> inst isa LLVM.GetElementPtrInst, last_block)
            # The address it is computed from is what the slot holds.
            @test count(is_slot, instructions(f)) == 1
        end
    end
end

# Random programs of branches and nested loops with early exits, whose values come from
# arguments, PHIs and arithmetic, and are read anywhere below.
mutable struct ProgramWriter
    state::UInt32
    names::Int
end
function pick!(g::ProgramWriter, n)
    g.state = g.state * 0x41c64e6d + 0x00003039
    return Int(g.state >> 16) % n + 1
end
pick!(g::ProgramWriter, vals::Vector) = vals[pick!(g, length(vals))]
name!(g::ProgramWriter, prefix) = string(prefix, g.names += 1)

# Writes statements to `io` from the end of `block`, and returns the block they end in.
function write_body!(g::ProgramWriter, io, block, vals, depth)
    for _ in 1:(2 + pick!(g, 4))
        kind = depth == 0 ? 1 : pick!(g, 4)
        if kind <= 2
            val = name!(g, "%v")
            op = pick!(g, ["add", "sub", "mul", "xor"])
            println(io, "  $val = $op i64 $(pick!(g, vals)), $(pick!(g, vals))")
            push!(vals, val)
        elseif kind == 3
            cond, yes, no, join, val = name!(g, "%c"), name!(g, "yes"), name!(g, "no"), name!(g, "join"), name!(g, "%p")
            println(io, "  $cond = icmp slt i64 $(pick!(g, vals)), $(pick!(g, vals))")
            println(io, "  br i1 $cond, label %$yes, label %$no")
            println(io, "$yes:")
            yes_vals = copy(vals)
            yes_end = write_body!(g, io, yes, yes_vals, depth - 1)
            println(io, "  br label %$join\n$no:")
            no_vals = copy(vals)
            no_end = write_body!(g, io, no, no_vals, depth - 1)
            println(io, "  br label %$join\n$join:")
            println(io, "  $val = phi i64 [ $(last(yes_vals)), %$yes_end ], [ $(last(no_vals)), %$no_end ]")
            push!(vals, val)
            block = join
        else
            head, latch, done = name!(g, "head"), name!(g, "latch"), name!(g, "done")
            i, acc, val, stop, again = name!(g, "%i"), name!(g, "%a"), name!(g, "%d"), name!(g, "%s"), name!(g, "%g")
            body = IOBuffer()
            inner = push!(copy(vals), i, acc)
            tail = write_body!(g, body, head, inner, depth - 1)
            println(io, "  br label %$head\n$head:")
            println(io, "  $i = phi i64 [ 0, %$block ], [ $i.next, %$latch ]")
            println(io, "  $acc = phi i64 [ $(pick!(g, vals)), %$block ], [ $(last(inner)), %$latch ]")
            write(io, take!(body))
            println(io, "  $stop = icmp eq i64 $(pick!(g, inner)), $(pick!(g, inner))")
            println(io, "  br i1 $stop, label %$done, label %$latch\n$latch:")
            println(io, "  $i.next = add i64 $i, 1")
            println(io, "  $again = icmp ult i64 $i.next, $(1 + pick!(g, 3))")
            println(io, "  br i1 $again, label %$head, label %$done\n$done:")
            println(io, "  $val = phi i64 [ $acc, %$tail ], [ $(pick!(g, inner)), %$latch ]")
            push!(vals, val)
            block = done
        end
    end
    return block
end

function random_program(seed)
    g = ProgramWriter(seed, 0)
    io = IOBuffer()
    println(io, "define i64 @program(i64 %x, i64 %y) {\nentry:")
    vals = ["%x", "%y", "7"]
    write_body!(g, io, "entry", vals, 4)
    # Reads what the first statements defined.
    sum = "0"
    for (i, val) in enumerate(vals)
        println(io, "  %sum$i = xor i64 $sum, $val")
        println(io, "  %out$i = mul i64 %sum$i, 31")
        sum = "%out$i"
    end
    println(io, "  ret i64 $sum\n}")
    return String(take!(io))
end

@testset "The changed code computes the same" begin
    changed = 0
    for seed in 1:12
        text = random_program(seed)
        modules = LLVM.Context() do ctx
            map((OFF, EAGER, DistantLimits(blocks = 1, window = 4, values = 1, work = 1))) do limits
                LLVM.@dispose mod = parse(LLVM.Module, text) begin
                    LLVM.verify(mod)
                    f = mod.functions["program"]
                    @test demote_distant_values!(f, limits) == any(is_slot, instructions(f))
                    changed += count(is_reload, instructions(f))
                    LLVM.verify(mod)
                    string(mod)
                end
            end
        end
        runs = map(modules) do ir
            @eval (x, y) -> Base.llvmcall(($ir, "program"), Int64, Tuple{Int64, Int64}, x, y)
        end
        results = map(runs) do run
            [Base.invokelatest(run, x, y) for x in -6:6, y in (-3, 0, 1, 8, typemax(Int64))]
        end
        @test results[1] == results[2] == results[3]
    end
    @test changed > 500
end

# Gradients through the whole pipeline, with almost every value of the derivative in a slot.
# Each function is compiled once with and once without, as separate methods.
for name in (:with_slots, :without_slots)
    @eval function $name(x, scratch, n)
        total = 0.0
        list = Vector{Float64}[]
        for k in 1:n
            row = similar(scratch)
            for i in eachindex(row, x)
                row[i] = sin(x[i]) * k + (x[i] > 0.3 ? x[i]^2 : exp(-x[i]))
            end
            push!(list, row)
        end
        for row in list
            scratch .= row .* 0.5 .+ x
            total += sum(abs2, scratch) + (total > 5 ? row[1] : row[end])
        end
        return total
    end
end

@testset "Gradients" begin
    x = collect(range(0.1, 0.9; length = 7))
    results = map(((without_slots, OFF), (with_slots, EAGER))) do (f, limits)
        with_limits(limits) do
            dx = zero(x)
            _, y = autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Duplicated(zero(x), zero(x)), Const(5))
            GC.gc()
            # Again, now that it is compiled, with collections in between.
            for _ in 1:50
                fill!(dx, 0)
                autodiff(Reverse, f, Active, Duplicated(x, dx), Duplicated(zero(x), zero(x)), Const(5))
                GC.gc(false)
            end
            forward = only(autodiff(Forward, f, Duplicated(x, one.(x)), Duplicated(zero(x), zero(x)), Const(5)))
            (; y, dx, forward)
        end
    end
    @test results[1].y == results[2].y == without_slots(x, zero(x), 5)
    @test results[1].dx == results[2].dx
    @test results[1].forward == results[2].forward
    @test sum(results[2].dx) ≈ results[2].forward
end

@testset "The pipeline changes derivatives" begin
    for limits in (OFF, EAGER)
        with_limits(limits) do
            Enzyme.Compiler.JuliaContext() do ctx
                x = Vector{Float64}
                _, mod = Enzyme.Compiler.reflect(
                    without_slots, Active, Tuple{Duplicated{x}, Duplicated{x}, Const{Int}};
                    mode = Enzyme.API.DEM_ReverseModeCombined
                )
                found = any(f -> any(is_slot, instructions(f)), mod.functions)
                @test found == (limits == EAGER)
            end
        end
    end
end
