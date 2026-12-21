using Enzyme, Test

# Both exits need a fresh array. Merely having the two calls in the
# non-inlined helper used to allocate two root slots on the reuse path.
@noinline function pack_views!(dest, parts::Vararg{Any, N}) where {N}
    head, tail = parts
    n = length(head)
    length(dest) == n + length(tail) || return vcat(parts...)
    (Base.mightalias(dest, head) || Base.mightalias(dest, tail)) && return vcat(parts...)
    @inbounds for i in eachindex(head)
        dest[i] = head[i]
    end
    @inbounds for i in eachindex(tail)
        dest[n + i] = tail[i]
    end
    return dest
end

view_loss(dest, x, tail) = sum(abs2, pack_views!(dest, view(x, 1:1), tail))

function view_gradient!(dest, ddest, x, dx, tail, dtail)
    fill!(ddest, 0)
    fill!(dx, 0)
    fill!(dtail, 0)
    return autodiff(ReverseWithPrimal, view_loss, Active, Duplicated(dest, ddest), Duplicated(x, dx), Duplicated(tail, dtail))[2]
end

@testset "Reverse through a buffered concatenation of a view and a vector" begin
    x = [2.0, -3.0]
    dx = zero(x)
    for tail in ([3.0], [1.0, 3.0, 5.0], Float64[])
        dtail = zero(tail)
        dest = zeros(1 + length(tail))
        ddest = zero(dest)
        short = Float64[]
        GC.gc(false)
        for a in (2.0, -4.0, 2.0)
            x[1] = a
            expected = vcat(a, tail)
            @test pack_views!(dest, view(x, 1:1), tail) === dest
            @test pack_views!(short, view(x, 1:1), tail) !== short
            for buffer in (short, dest)
                @test view_gradient!(buffer, zero(buffer), x, dx, tail, dtail) == sum(abs2, expected)
                @test dx == [2a, 0.0]
                @test dtail == 2tail
            end
            @test isempty(short)
            @test dest == expected
        end
        @test view_loss(dest, x, tail) == sum(abs2, dest)
        @test (@allocated view_loss(dest, x, tail)) == 0
        if VERSION >= v"1.12-"
            @test (@allocated view_gradient!(dest, ddest, x, dx, tail, dtail)) == 0
        end
    end

    # A matching destination may still alias the view's parent.
    tail = [5.0]
    dtail = zero(tail)
    y = pack_views!(x, view(x, 1:1), tail)
    @test y !== x && y == [2.0, 5.0]
    @test view_gradient!(x, dx, x, dx, tail, dtail) == 29.0
    @test x == [2.0, -3.0]
    @test dx == [4.0, 0.0]
    @test dtail == [10.0]

    for dest in (zeros(2), Float64[])
        fill!(dtail, 0)
        value = autodiff(ReverseWithPrimal, view_loss, Active, Duplicated(dest, zero(dest)), Const(x), Duplicated(tail, dtail))[2]
        @test value == 29.0
        @test dtail == [10.0]
        @test x == [2.0, -3.0]
    end
end

# A one-root argument is an immutable tuple containing a single tracked
# reference. Exercise the slot and call checks independently of Julia codegen.
using Enzyme.Compiler: LLVM

function forwards_root(ir)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ir)
        try
            f = mod.functions["caller"]
            LLVM.verify(mod)
            Enzyme.Compiler.forward_argument_roots!(f)
            LLVM.verify(mod)
            for inst in f.entry.instructions
                inst isa LLVM.CallInst || continue
                inst.called_operand.name == "consume" || continue
                return only(inst.arguments) == first(f.parameters)
            end
            error("missing call")
        finally
            LLVM.dispose(mod)
        end
    end
end

if VERSION >= v"1.12-" && Sys.WORD_SIZE == 64
    @testset "Only a private copy of the same read-only root may be forwarded" begin
        capture = LLVM.version() >= v"21" ? "captures(none)" : "nocapture"
        root = """ptr $capture readonly align 8 dereferenceable(8) "enzyme_pointee_size"="8" "enzymejl_rooted_typ"="1" """
        ir = """
        define internal ptr addrspace(10) @consume($root%in) {
          %value = load ptr addrspace(10), ptr %in, align 8
          ret ptr addrspace(10) %value
        }
        define ptr addrspace(10) @caller($root%arg) {
          %slot = alloca ptr addrspace(10), align 8
          store i64 0, ptr %slot
          %ref = load ptr addrspace(10), ptr %arg, align 8
          store ptr addrspace(10) %ref, ptr %slot
          %result = call ptr addrspace(10) @consume(ptr %slot)
          ret ptr addrspace(10) %result
        }
        """
        @test forwards_root(ir)
        # Julia 1.12 supplies the alignment on the load and nonnull at the call.
        implicit = replace(ir, "align 8 dereferenceable(8) " => "", "ptr %slot)" => "ptr nonnull %slot)")
        @test forwards_root(implicit)
        @test !forwards_root(replace(implicit, "%arg, align 8" => "%arg, align 4"))
        @test !forwards_root(replace(implicit, "%arg) {" => "%arg) null_pointer_is_valid {"))
        for change in (
                "align 8 dereferenceable(8)" => "align 16 dereferenceable(8)",
                "dereferenceable(8)" => "dereferenceable(16)",
                "load ptr" => "load volatile ptr",
                "load ptr addrspace(10), ptr %arg" => "load atomic ptr addrspace(10), ptr %arg monotonic",
                "store ptr" => "store volatile ptr",
                "store i64" => "store volatile i64",
                "%result =" => "store i64 0, ptr %slot\n  %result =",
                "%result =" => "%other = load ptr addrspace(10), ptr %slot\n  %result =",
                "%value =" => "%same = icmp eq ptr %in, null\n  %value =",
                "ptr %slot)" => "ptr noalias %slot)",
                "\"1\" %in" => "\"2\" %in",
                "readonly" => "",
            )
            modified = replace(ir, change)
            @assert modified != ir
            @test !forwards_root(modified)
        end
    end
end
