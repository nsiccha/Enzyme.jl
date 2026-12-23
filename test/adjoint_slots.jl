using Enzyme, Test
using Enzyme: LLVM
using Enzyme.Compiler: sink_adjoint_initializers!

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

@testset "Keep entry initialization when needed" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        ir = adjoint_loops(2, ptr)
        variants = [
            replace(ir, "diffe_loops" => "primal"),
            replace(ir, "load double" => "load volatile double"),
            replace(ir, "store double 0.0" => "store double 1.0"),
            replace(ir, r"store double (%r\d+, (?:double\*|ptr) %s\d+), align" => s"store atomic double \1 monotonic, align"),
            "declare i32 @again() returns_twice\n" * replace(ir, "  %skip =" => "  %twice = call i32 @again()\n  %skip ="),
            # A back edge spanning both loops prevents either reset from moving into them.
            replace(ir, "  ret double %sum4" => "  br i1 %skip, label %start1, label %exit\nexit:\n  ret double %sum4"),
            # An unreachable block can come before entry in topological order.
            replace(ir, "  ret double %sum4" => "  br i1 %skip, label %start1, label %exit\nexit:\n  ret double %sum4\ndead:\n  unreachable"),
        ]
        for text in variants
            LLVM.@dispose m = parse(LLVM.Module, text) begin
                f = only(f for f in m.functions if !isempty(f.blocks))
                LLVM.verify(m)
                before = string(m)
                @test !sink_adjoint_initializers!(f, 2)
                @test before == string(m)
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
            @test !sink_adjoint_initializers!(f, 3)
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
