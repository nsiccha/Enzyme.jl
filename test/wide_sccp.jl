using Enzyme, Test
using Enzyme: LLVM

# Test the pass decision without a wall-time assertion. The add folds if SCCP
# runs. All three functions are in one module, just like a caller and its helpers.
function sccp_builder(name, ty, n)
    io = IOBuffer()
    println(io, "define $ty @$name(i32 %x) {")
    println(io, "  %sum = add i32 1, 2")
    prev = "undef"
    for i in 1:n
        val = i == n ? "%sum" : "%x"
        println(io, "  %v$i = insertvalue $ty $prev, i32 $val, ", i - 1)
        prev = "%v$i"
    end
    println(io, "  ret $ty $prev")
    println(io, "}")
    return String(take!(io))
end

@testset "Post-AD SCCP on struct and array insertions" begin
    LLVM.Context() do ctx
        small = join(fill("i32", 64), ", ")
        ir = """
        %Small = type { $small }
        %Wide = type { $small, i32 }
        $(sccp_builder("wide", "%Wide", 65))
        $(sccp_builder("small", "%Small", 64))
        $(sccp_builder("array", "[65 x i32]", 65))
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            LLVM.verify(mod)
            LLVM.run!(Enzyme.Compiler.PostSCCPPass(), mod)
            LLVM.verify(mod)
            @test occursin("add i32", string(mod.functions["wide"]))
            @test !occursin("add i32", string(mod.functions["small"]))
            @test !occursin("add i32", string(mod.functions["array"]))
            # Positive control for the skipped fold.
            LLVM.run!(LLVM.SCCPPass(), mod)
            @test !occursin("add i32", string(mod.functions["wide"]))
        end
    end
end

# The reverse of this call needs every old value. Keep the helper separate
# so its augmented forward pass returns a wide tape to the caller.
@generated function wide_squares!(x, ::Val{N}) where {N}
    body = Expr(:block, :(s = 0.0))
    for i in 1:N
        push!(body.args, :(s += x[$i]^2))
        push!(body.args, :(x[$i] = 0.0))
    end
    return quote
        Base.@_noinline_meta
        @inbounds $body
        return s
    end
end

wide_loss!(x) = wide_squares!(x, Val(96))^2

@testset "Wide tape in combined and split Reverse" begin
    original = collect(1:96) ./ 128
    x = copy(original)
    dx = zero(x)
    f = Const(wide_loss!)
    arg = Duplicated(x, dx)
    s = sum(abs2, original)
    report = Enzyme.derivative_report() do
        autodiff(Reverse, f, Active, arg)
    end
    findings = only(report.derivatives).findings
    @test findings !== nothing
    # Forced bounds checks can dispatch while raising a bounds error.
    unstable = [
        f for f in findings if
            !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box)
    ]
    @test isempty(unstable)
    @test dx == 4s .* original

    copyto!(x, original)
    fill!(dx, 0)
    _, y = autodiff(ReverseWithPrimal, f, Active, arg)
    @test y == s^2
    @test iszero(x)
    @test dx == 4s .* original

    copyto!(x, original)
    fill!(dx, 0)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, typeof(f), Active, typeof(arg))
    tape, y, _ = forward(f, arg)
    @test y == s^2
    @test iszero(x)
    reverse(f, arg, 0.5, tape)
    @test dx == 2s .* original
end
