using Enzyme, Test
using Enzyme: LLVM
using Enzyme.Compiler: merge_block_chains!, sink_adjoint_initializers!

# Each loop carries two independent adjoints. Read them both at the exit,
# then start the next loop. Every other loop can be skipped entirely.
function adjoint_loops(n, ptr)
    io = IOBuffer()
    println(io, "define double @diffe_loops(i64 %n, double %x) {\nentry:")
    for i in 1:(2n)
        println(io, "  %s$i = alloca double, align 8")
        println(io, "  store double 0.0, $ptr %s$i, align 8")
    end
    println(io, "  %skip = icmp eq i64 %n, 1")
    for j in 1:n
        println(io, "  br label %start$j\nstart$j:")
        if iseven(j)
            println(io, "  br i1 %skip, label %end$j, label %loop$j")
        else
            println(io, "  br label %loop$j")
        end
        println(io, "loop$j:")
        println(io, "  %i$j = phi i64 [0, %start$j], [%next$j, %loop$j]")
        for i in (2j - 1):(2j)
            op = isodd(i) ? "fadd" : "fsub"
            println(io, "  %v$i = load double, $ptr %s$i, align 8")
            println(io, "  %r$i = $op double %v$i, %x")
            println(io, "  store double %r$i, $ptr %s$i, align 8")
        end
        println(io, "  %next$j = add i64 %i$j, 1")
        println(io, "  %done$j = icmp eq i64 %next$j, %n")
        println(io, "  br i1 %done$j, label %end$j, label %loop$j\nend$j:")
        for i in (2j - 1):(2j)
            prev = i == 1 ? "0.0" : "%sum$(i - 1)"
            op = isodd(i) ? "fadd" : "fsub"
            println(io, "  %o$i = load double, $ptr %s$i, align 8")
            println(io, "  %sum$i = $op double $prev, %o$i")
        end
    end
    println(io, "  ret double %sum$(2n)\n}")
    return String(take!(io))
end

# One long block reads and writes every adjoint, as the reverse pass of
# straight-line code does. The result is (n + 1) * x.
function adjoint_block(n, ptr)
    io = IOBuffer()
    println(io, "define double @diffe_block(double %x) {\nentry:")
    for i in 1:n
        println(io, "  %s$i = alloca double, align 8")
        println(io, "  store double 0.0, $ptr %s$i, align 8")
    end
    println(io, "  br label %reverse\nreverse:")
    for i in 1:n
        prev = i == 1 ? "%x" : "%q$(i - 1)"
        println(io, "  %v$i = load double, $ptr %s$i, align 8")
        println(io, "  %r$i = fadd double %v$i, $prev")
        println(io, "  store double %r$i, $ptr %s$i, align 8")
        println(io, "  %w$i = load double, $ptr %s$i, align 8")
        println(io, "  %q$i = fadd double %w$i, %x")
        println(io, "  store double %q$i, $ptr %s$i, align 8")
    end
    println(io, "  %o = load double, $ptr %s$n, align 8")
    println(io, "  ret double %o\n}")
    return String(take!(io))
end

# A loop whose body is one block per `per` slots, with a branch that can leave the function
# between two of them. Each slot is added to and then read and set back to zero, as the reverse
# pass of a loop body does; with `carry` the last slot instead keeps its sum across iterations,
# and with `after` that sum is also read after the loop.
function adjoint_loop_body(n, ptr; per = n, carry = false, after = false)
    io = IOBuffer()
    println(io, "define double @diffe_body(i64 %n, double %x) {\nentry:")
    for i in 1:n
        println(io, "  %s$i = alloca double, align 8")
        println(io, "  store double 0.0, $ptr %s$i, align 8")
    end
    println(io, "  %ok = icmp sgt i64 %n, 0")
    last = "b$(cld(n, per))"
    println(io, "  br label %b1\nb1:")
    println(io, "  %i = phi i64 [0, %entry], [%next, %$last]")
    println(io, "  %acc = phi double [%x, %entry], [%q$n, %$last]")
    for i in 1:n
        i > 1 && rem(i - 1, per) == 0 && println(io, "  br i1 %ok, label %b$(div(i - 1, per) + 1), label %stop\nb$(div(i - 1, per) + 1):")
        prev = i == 1 ? "%acc" : "%q$(i - 1)"
        println(io, "  %v$i = load double, $ptr %s$i, align 8")
        println(io, "  %r$i = fadd double %v$i, $prev")
        println(io, "  store double %r$i, $ptr %s$i, align 8")
        println(io, "  %w$i = load double, $ptr %s$i, align 8")
        carry && i == n || println(io, "  store double 0.0, $ptr %s$i, align 8")
        println(io, "  %q$i = fmul double %w$i, 5.000000e-01")
    end
    println(io, "  %next = add i64 %i, 1")
    println(io, "  %done = icmp eq i64 %next, %n")
    println(io, "  br i1 %done, label %exit, label %b1\nexit:")
    if after
        println(io, "  %o = load double, $ptr %s$n, align 8")
        println(io, "  %sum = fadd double %o, %q$n")
        println(io, "  ret double %sum")
    else
        println(io, "  ret double %q$n")
    end
    per < n && println(io, "stop:\n  unreachable")
    println(io, "}")
    return String(take!(io))
end

# A loop whose body is a chain of `n + 1` blocks, each reached only from the one before, as the
# reverse pass of a loop body with bounds checks is. Slot `i` is added to in block `i` and read
# and set back to zero in block `i + 1`.
function adjoint_chain(n, ptr)
    io = IOBuffer()
    println(io, "define double @diffe_chain(i64 %n, double %x) {\nentry:")
    for i in 1:n
        println(io, "  %s$i = alloca double, align 8")
        println(io, "  store double 0.0, $ptr %s$i, align 8")
    end
    println(io, "  br label %head\nhead:")
    println(io, "  %i = phi i64 [0, %entry], [%next, %invertb$(n + 1)]")
    println(io, "  %acc = phi double [%x, %entry], [%q$n, %invertb$(n + 1)]")
    println(io, "  br label %invertb1")
    for i in 1:(n + 1)
        println(io, "invertb$i:")
        if i > 1
            println(io, "  %w$(i - 1) = load double, $ptr %s$(i - 1), align 8")
            println(io, "  store double 0.0, $ptr %s$(i - 1), align 8")
            println(io, "  %q$(i - 1) = fmul double %w$(i - 1), 5.000000e-01")
        end
        i > n && break
        println(io, "  %v$i = load double, $ptr %s$i, align 8")
        println(io, "  %r$i = fadd double %v$i, $(i == 1 ? "%acc" : "%q$(i - 1)")")
        println(io, "  store double %r$i, $ptr %s$i, align 8")
        println(io, "  br label %invertb$(i + 1)")
    end
    println(io, "  %next = add i64 %i, 1")
    println(io, "  %done = icmp eq i64 %next, %n")
    println(io, "  br i1 %done, label %exit, label %head\nexit:")
    println(io, "  ret double %q$n\n}")
    return String(take!(io))
end

function adjoint_pointers(f)
    return Set(i.operands[1] for bb in f.blocks for i in bb.instructions if i isa LLVM.LoadInst)
end

function entry_stores(f)
    return Set(i.operands[2].name for i in first(f.blocks).instructions if i isa LLVM.StoreInst)
end

@testset "Initialize adjoints outside their loops" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        small = replace(adjoint_loops(2, ptr), "diffe_loops" => "diffe_small")
        LLVM.@dispose m = parse(LLVM.Module, adjoint_loops(1400, ptr) * small) begin
            f = m.functions["diffe_loops"]
            other = m.functions["diffe_small"]
            before = string(other)
            @test length(entry_stores(f)) == 2800
            LLVM.run!(Enzyme.Compiler.SinkAdjointInitializersPass(), m)
            LLVM.verify(m)
            @test string(other) == before
            @test isempty(entry_stores(f))
            @test length(adjoint_pointers(f)) == 2800
            LLVM.run!(LLVM.SROAPass(), m)
            LLVM.verify(m)
            @test isempty(adjoint_pointers(f))
            @test !occursin("alloca", string(f))
        end
        LLVM.@dispose m = parse(LLVM.Module, adjoint_loops(6, ptr)) begin
            f = m.functions["diffe_loops"]
            before = string(m)
            @test !sink_adjoint_initializers!(f)
            @test !sink_adjoint_initializers!(f, 13)
            @test before == string(m)
            @test sink_adjoint_initializers!(f, 2)
            LLVM.verify(m)
            @test isempty(entry_stores(f))
            @test length(adjoint_pointers(f)) == 12
            LLVM.run!(LLVM.SROAPass(), m)
            LLVM.verify(m)
            ir = string(m)
            LLVM.@dispose control = parse(LLVM.Module, before) begin
                merge_block_chains!(control.functions["diffe_loops"])
                LLVM.run!(LLVM.SROAPass(), control)
                @test string(control.functions["diffe_loops"]) == string(f)
            end
            runloops = @eval (n, x) -> Base.llvmcall(($ir, "diffe_loops"), Float64, Tuple{Int64, Float64}, n, x)
            for n in (1, 2, 5), x in (0.25, -2.0)
                @test Base.invokelatest(runloops, Int64(n), x) == (n == 1 ? 6 : 12) * n * x
            end
        end
    end
end

@testset "Initialize adjoints in the one long block that uses them" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        text = adjoint_block(2100, ptr)
        LLVM.@dispose m = parse(LLVM.Module, text) begin
            f = m.functions["diffe_block"]
            @test length(f.blocks) == 2
            @test Enzyme.Compiler.large_reverse_function(f)
            @test !Enzyme.Compiler.large_reverse_function(f, 2101)
            @test length(entry_stores(f)) == 2100
            LLVM.run!(Enzyme.Compiler.SinkAdjointInitializersPass(), m)
            LLVM.verify(m)
            @test isempty(entry_stores(f))
            LLVM.run!(LLVM.SROAPass(), m)
            LLVM.verify(m)
            @test !occursin("alloca", string(f))
            ir = string(m)
            LLVM.@dispose control = parse(LLVM.Module, text) begin
                merge_block_chains!(control.functions["diffe_block"])
                LLVM.run!(LLVM.SROAPass(), control)
                @test string(control.functions["diffe_block"]) == string(f)
            end
            runblock = @eval x -> Base.llvmcall(($ir, "diffe_block"), Float64, Tuple{Float64}, x)
            for x in (0.25, -2.0)
                @test Base.invokelatest(runblock, x) == 2101 * x
            end
        end
    end
end

function loop_body_value(n, x, slots, carry, after)
    acc, kept, out = x, 0.0, 0.0
    for _ in 1:n, i in 1:slots
        if carry && i == slots
            kept += acc
            out = kept
        else
            out = 0.0 + acc
        end
        acc = out * 0.5
    end
    return after ? kept + acc : acc
end

@testset "Initialize adjoints in the loop block that uses them" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        for (per, carry, after) in ((6, false, false), (2, false, false), (6, true, true), (2, true, true), (6, true, false))
            text = adjoint_loop_body(6, ptr; per, carry, after)
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                f = m.functions["diffe_body"]
                @test length(entry_stores(f)) == 6
                @test sink_adjoint_initializers!(f, 2)
                LLVM.verify(m)
                # Each slot is zeroed in the block that uses it, at its top. A slot that keeps
                # its sum across iterations has no block that may zero it, whether or not
                # another block reads it.
                @test entry_stores(f) == Set(carry ? ["s6"] : String[])
                moved = String[]
                for bb in f.blocks
                    for i in bb.instructions
                        i isa LLVM.PHIInst && continue
                        i isa LLVM.StoreInst && i.operands[1] isa LLVM.ConstantFP || break
                        slot = LLVM.name(i.operands[2])
                        push!(moved, slot)
                        @test LLVM.name(bb) == "b$(cld(parse(Int, slot[2:end]), per))"
                    end
                end
                @test sort!(moved) == sort!(["s$i" for i in 1:(carry ? 5 : 6)])
                LLVM.run!(LLVM.SROAPass(), m)
                LLVM.verify(m)
                ir = string(m)
                @test !occursin("alloca", string(f))
                LLVM.@dispose control = parse(LLVM.Module, text) begin
                    merge_block_chains!(control.functions["diffe_body"])
                    LLVM.run!(LLVM.SROAPass(), control)
                    @test string(control.functions["diffe_body"]) == string(f)
                end
                runbody = @eval (n, x) -> Base.llvmcall(($ir, "diffe_body"), Float64, Tuple{Int64, Float64}, n, x)
                for n in (1, 2, 5), x in (0.25, -2.0)
                    @test Base.invokelatest(runbody, Int64(n), x) == loop_body_value(n, x, 6, carry, after)
                end
            end
        end
    end
end

@testset "Merge a chain of blocks so that one block uses each adjoint" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        text = adjoint_chain(6, ptr)
        LLVM.@dispose m = parse(LLVM.Module, text) begin
            f = m.functions["diffe_chain"]
            @test length(f.blocks) == 10
            @test sink_adjoint_initializers!(f, 2)
            LLVM.verify(m)
            # The chain is one block. It is not merged with the block of the forward sweep
            # that branches to it, nor is that one with the entry block.
            @test [LLVM.name(bb) for bb in f.blocks] == ["entry", "head", "invertb1", "exit"]
            @test isempty(entry_stores(f))
            zeroed = String[]
            for i in f.blocks[3].instructions
                i isa LLVM.StoreInst && i.operands[1] isa LLVM.ConstantFP || break
                push!(zeroed, LLVM.name(i.operands[2]))
            end
            @test sort!(zeroed) == ["s$i" for i in 1:6]
            LLVM.run!(LLVM.SROAPass(), m)
            LLVM.verify(m)
            @test !occursin("alloca", string(f))
            ir = string(m)
            # What LLVM makes of the function without the pass, once it has merged the blocks too.
            LLVM.run!(LLVM.SimplifyCFGPass(), m)
            LLVM.@dispose control = parse(LLVM.Module, text) begin
                LLVM.run!(LLVM.SROAPass(), control)
                LLVM.run!(LLVM.SimplifyCFGPass(), control)
                @test string(control.functions["diffe_chain"]) == string(f)
            end
            runchain = @eval (n, x) -> Base.llvmcall(($ir, "diffe_chain"), Float64, Tuple{Int64, Float64}, n, x)
            for n in (1, 2, 5), x in (0.25, -2.0)
                @test Base.invokelatest(runchain, Int64(n), x) == x * 0.5^(6n)
            end
        end
    end
end

@testset "Blocks that stay apart" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ptr, bptr, bslot = typed ? ("double*", "i8*", "i8**") : ("ptr", "ptr", "ptr")
        text = """
        define double @diffe_apart(i1 %c, double %x, $bslot %out) {
        entry:
          br label %a
        a:
          %y = fadd double %x, 1.0
          br label %b
        b:
          %p = phi double [%y, %a]
          store $bptr blockaddress(@diffe_apart, %taken), $bslot %out, align 8
          br label %taken
        taken:
          br i1 %c, label %twice, label %twice
        twice:
          br label %invertb
        invertb:
          br label %invertc
        invertc:
          %q = fmul double %p, 2.0
          br label %invertc2
        invertc2:
          ret double %q
        }
        """
        LLVM.@dispose m = parse(LLVM.Module, text) begin
            f = m.functions["diffe_apart"]
            @test merge_block_chains!(f)
            LLVM.verify(m)
            # `a` takes in `b`, whose PHI becomes its one value. A block whose address is
            # taken, one that a branch names twice, and the first block of the reverse sweep
            # are not merged into the block before them.
            @test [LLVM.name(bb) for bb in f.blocks] == ["entry", "a", "taken", "twice", "invertb"]
            @test !occursin("phi", string(f))
            @test occursin("fmul double %y, 2.0", string(f))
            @test !merge_block_chains!(f)
        end
    end
end

@testset "Keep entry initialization when needed" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        ir = adjoint_loops(2, ptr)
        # Functions the pass leaves as they are.
        untouched = [
            replace(ir, "diffe_loops" => "primal"),
            "declare i32 @again() returns_twice\n" * replace(ir, "  %skip =" => "  %twice = call i32 @again()\n  %skip ="),
        ]
        for text in untouched
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                f = only(f for f in m.functions if !isempty(f.blocks))
                LLVM.verify(m)
                before = string(m)
                @test !sink_adjoint_initializers!(f, 2)
                @test before == string(m)
            end
        end
        # Functions in which it merges chains of blocks and moves no store.
        unmoved = [
            replace(ir, "load double" => "load volatile double"),
            replace(ir, "store double 0.0" => "store double 1.0"),
            replace(ir, r"store double (%r\d+, (?:double\*|ptr) %s\d+), align" => s"store atomic double \1 monotonic, align"),
            # A back edge spanning both loops prevents either reset from moving into them.
            replace(ir, "  ret double %sum4" => "  br i1 %skip, label %start1, label %exit\nexit:\n  ret double %sum4"),
            # An unreachable block can come before entry in topological order.
            replace(ir, "  ret double %sum4" => "  br i1 %skip, label %start1, label %exit\nexit:\n  ret double %sum4\ndead:\n  unreachable"),
        ]
        for text in unmoved
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                f = m.functions["diffe_loops"]
                LLVM.verify(m)
                sink_adjoint_initializers!(f, 2)
                LLVM.verify(m)
                LLVM.@dispose control = parse(LLVM.Module, text) begin
                    merge_block_chains!(control.functions["diffe_loops"])
                    @test string(control) == string(m)
                end
            end
        end
        # A lifetime starting inside a loop cannot be crossed. The other
        # three slots still have their original lifetimes.
        marker = ptr == "ptr" ? "llvm.lifetime.start.p0" : "llvm.lifetime.start.p0i8"
        arg = ptr == "ptr" ? "ptr" : "i8*"
        size_arg = Base.libllvm_version >= v"22" ? "" : "i64 8, "
        cast = ptr == "ptr" ? "" : "  %p = bitcast double* %s1 to i8*\n"
        addr = ptr == "ptr" ? "%s1" : "%p"
        start = cast * "  call void @$marker($size_arg$arg $addr)\n"
        marked = "declare void @$marker($(isempty(size_arg) ? "" : "i64, ")$arg)\n" * replace(ir, "  %v1 =" => start * "  %v1 =")
        LLVM.@dispose m = parse(LLVM.Module, marked) begin
            f = m.functions["diffe_loops"]
            LLVM.verify(m)
            @test sink_adjoint_initializers!(f, 2)
            LLVM.verify(m)
            @test entry_stores(f) == Set(["s1"])
        end
        # The first pair escapes. Only the second pair can move.
        escape = "declare void @borrow($ptr)\n" * replace(ir, "  %skip =" => "  call void @borrow($ptr %s1)\n  call void @borrow($ptr %s2)\n  %skip =")
        LLVM.@dispose m = parse(LLVM.Module, escape) begin
            f = m.functions["diffe_loops"]
            sink_adjoint_initializers!(f, 3)
            @test length(entry_stores(f)) == 4
            @test sink_adjoint_initializers!(f, 2)
            LLVM.verify(m)
            @test entry_stores(f) == Set(["s1", "s2"])
        end
        # The second pair can be read on a path that skips both loops.
        skip = replace(
            ir,
            "  br label %start1" => "  br i1 %skip, label %start1, label %end2",
            "end2:\n" => "end2:\n  %prefix = phi double [ %sum2, %loop2 ], [ %sum2, %start2 ], [ 0.0, %entry ]\n",
            "double %sum2, %o3" => "double %prefix, %o3",
        )
        LLVM.@dispose m = parse(LLVM.Module, skip) begin
            f = m.functions["diffe_loops"]
            @test sink_adjoint_initializers!(f, 2)
            LLVM.verify(m)
            @test entry_stores(f) == Set(["s3", "s4"])
        end
    end
end
