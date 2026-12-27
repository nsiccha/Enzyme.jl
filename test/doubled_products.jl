using Enzyme, Test
import LLVM

# The derivative of a square adds the same product to its adjoint twice. In a loop, one factor
# of that product is the adjoint of the sum, which is the same in every round, so it is doubled
# once before the loop (repair `doubled_loop_products`). That needs no permission to regroup
# arithmetic, as doubling a floating-point number is exact.

function dp_residuals(q, x, y)
    s = zero(eltype(q))
    @inbounds @simd for i in eachindex(x, y)
        s += abs2(y[i] - q[1] - q[2] * x[i])
    end
    return s
end

# Without `@simd` the order of the additions is fixed.
function dp_squares(x)
    s = zero(eltype(x))
    for v in x
        s += v^2
    end
    return s
end

dp_scaled(c, x) = c * dp_squares(x)

# An addition of a vector to itself, which only a vectorized loop has.
const DP_VECTOR_SELF_ADD = r"fadd [^%\n]*<\d+ x \w+> (%[\w.]+), \1\b"

# The additions in the loops of `ir` that add a value to itself.
function dp_self_adds_in_loops(ir)
    count = 0
    LLVM.Context() do _
        LLVM.@dispose m = parse(LLVM.Module, ir) begin
            for f in m.functions
                isempty(f.blocks) && continue
                LLVM.@dispose tree = LLVM.DomTree(f) begin
                    looped = Set{LLVM.BasicBlock}()
                    for latch in f.blocks, header in latch.terminator.successors
                        LLVM.dominates(tree, header, latch) || continue
                        union!(looped, Enzyme.Compiler.natural_loop(header, latch))
                    end
                    for bb in looped, inst in bb.instructions
                        inst isa LLVM.FAddInst || continue
                        a, b = LLVM.operands(inst)
                        count += a == b
                    end
                end
            end
        end
    end
    return count
end

# A loop that adds `product + product` to a sum. `flags` are those of its arithmetic.
function dp_loop(; flags = "nsz contract", type = "double", factor = "%d", other = "%x", extra = "")
    return """
    define $type @loop(i64 %n, $type %d, $type %start) {
    entry:
      br label %body
    body:
      %i = phi i64 [ 0, %entry ], [ %next, %body ]
      %x = phi $type [ %start, %entry ], [ %grown, %body ]
      %s = phi $type [ 0.0, %entry ], [ %sum, %body ]
      %product = fmul $flags $type $factor, $other
      %twice = fadd $flags $type %product, %product
      $extra
      %sum = fadd $type %s, %twice
      %grown = fadd $type %x, 1.0
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %exit, label %body
    exit:
      ret $type %sum
    }
    """
end

function dp_run_pass(text)
    return LLVM.Context() do _
        LLVM.@dispose m = parse(LLVM.Module, text) begin
            before = string(m)
            LLVM.@dispose pb = LLVM.PassBuilder() begin
                pass = Enzyme.Compiler.DoubleLoopFactorsPass()
                LLVM.register!(pb, pass)
                LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
                    LLVM.add!(fpm, pass)
                end
                LLVM.run!(pb, m)
            end
            LLVM.verify(m)
            (string(m) != before, string(m))
        end
    end
end

@testset "Double the factor of a product before the loop" begin
    for type in ("double", "float"), (factor, other) in (("%d", "%x"), ("%x", "%d"))
        changed, ir = dp_run_pass(dp_loop(; type, factor, other))
        @test changed
        @test dp_self_adds_in_loops(ir) == 0
        @test occursin(Regex("fadd nsz contract $type %d, %d"), ir)
        @test length(collect(eachmatch(r"fmul", ir))) == 1
    end
    _, ir = dp_run_pass(dp_loop())
    # Up to the largest factor that can be doubled, and with products that are not subnormal.
    doubled = @eval (n, d, x) -> Base.llvmcall(($ir, "loop"), Float64, Tuple{Int64, Float64, Float64}, n, d, x)
    plain = @eval (n, d, x) -> Base.llvmcall(($(dp_loop()), "loop"), Float64, Tuple{Int64, Float64, Float64}, n, d, x)
    for d in (0.3, -1.7, 1.0e-300, -8.9e307, 0.0, -0.0, Inf, NaN), x in (0.7, -3.0, 1.0e-3), n in (1, 5)
        @test isequal(Base.invokelatest(doubled, n, d, x), Base.invokelatest(plain, n, d, x))
    end
end

@testset "Leave other sums alone" begin
    # Arithmetic of the user and strict derivative arithmetic.
    @test !dp_run_pass(dp_loop(; flags = ""))[1]
    @test !dp_run_pass(dp_loop(; flags = "contract"))[1]
    # A product of which both factors change in the loop.
    @test !dp_run_pass(dp_loop(; factor = "%x", other = "%s"))[1]
    # A product that something else reads.
    @test !dp_run_pass(dp_loop(; extra = "%kept = fsub double %product, 1.0"))[1]
    # The range of Float16 is small enough that the doubled factor may well overflow.
    @test !dp_run_pass(dp_loop(; type = "half"))[1]
end

@testset "Reverse of a sum of squares" begin
    for T in (Float64, Float32)
        types = Tuple{Duplicated{Vector{T}}, Const{Vector{T}}, Const{Vector{T}}}
        # Plain shadow accumulation, as with one thread, since atomic updates do not vectorize.
        # Julia 1.12 and later start with two threads. Forced bounds checks also keep the loop
        # from vectorizing.
        if Base.JLOptions().check_bounds != 1
            ir = sprint(io -> Enzyme.Compiler.enzyme_code_llvm(io, dp_residuals, Active, types; AtomicAdd = false))
            @test occursin("vector.body", ir)
            @test !occursin(DP_VECTOR_SELF_ADD, ir)
        end
        for n in (0, 1, 7, 8, 33, 100, 1000)
            # Small whole numbers, for which all the arithmetic is exact.
            q = T[2, -3]
            x = T[mod(7i, 5) - 2 for i in 1:n]
            y = T[mod(3i, 11) - 5 for i in 1:n]
            r = y .- q[1] .- q[2] .* x
            dq = zeros(T, 2)
            _, value = autodiff(ReverseWithPrimal, dp_residuals, Active, Duplicated(q, dq), Const(x), Const(y))
            @test value == sum(abs2, r; init = zero(T))
            @test dq == T[-2 * sum(r; init = zero(T)), -2 * sum(r .* x; init = zero(T))]
        end
    end
end

@testset "Reverse of squares with a tiny or huge factor" begin
    x = [1.0, -0.75, 3.0, 0.5, 2.0]
    for c in (1.0, -0.3, 1.0e-200, 2.0^-1060, 1.0e300)
        dx = zero(x)
        autodiff(Reverse, dp_scaled, Active, Const(c), Duplicated(x, dx))
        @test dx == c .* x .+ c .* x
    end
end

@testset "The fold is a recorded repair" begin
    @test Enzyme.has_dogfood_repair(:doubled_loop_products)
end
