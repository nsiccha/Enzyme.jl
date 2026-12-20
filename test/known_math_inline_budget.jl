using Enzyme, Test
using Enzyme: LLVM

# Give two known math bodies the same size, independently of Julia's math library
# and the target. Each inlined call adds 32 instructions (33 multiplies replace
# one call). Neither body alone puts the wide caller over budget.
function math_budget_module()
    body = join(("%v$i = fmul double %v$(i - 1), 1.25" for i in 1:33), "\n  ")
    calls = ["%v$i = call double @$(isodd(i) ? "a" : "b")(double %v$(i - 1))" for i in 1:80]
    return parse(
        LLVM.Module, """
        define internal double @a(double %v0) noinline "enzyme_math"="exp" {
          $body
          ret double %v33
        }
        define internal double @b(double %v0) noinline "enzyme_math"="log1p" {
          $body
          ret double %v33
        }
        define double @wide(double %v0) {
          $(join(calls, "\n  "))
          %result = call double @a(double %v80) alwaysinline
          ret double %result
        }
        define double @at_limit(double %v0) {
          $(join(calls[1:64], "\n  "))
          %result = call double @a(double %v64) noinline
          ret double %result
        }
        define double @small(double %x) {
          %y = call double @a(double %x)
          ret double %y
        }
        """,
    )
end

@testset "Known math inlining is bounded separately in each caller" begin
    LLVM.Context() do ctx
        mod = math_budget_module()
        wide = mod.functions["wide"]
        at_limit = mod.functions["at_limit"]
        small = mod.functions["small"]
        Enzyme.Compiler.inline_known_math!(mod)
        # Early loop unswitching must see the same decision as the inliner.
        @test !Enzyme.Compiler.calls_inlined_math(first(first(wide.blocks).instructions))
        @test Enzyme.Compiler.calls_inlined_math(first(first(small.blocks).instructions))
        Enzyme.Compiler.run_alwaysinliner!(mod)
        @test LLVM.verify(mod) === nothing
        # Explicit attributes survive both decisions. The 64 automatic calls in
        # at_limit add exactly 2048 instructions, so only its final call remains.
        @test count(inst isa LLVM.CallInst for inst in only(wide.blocks).instructions) == 80
        @test count(inst isa LLVM.CallInst for inst in only(at_limit.blocks).instructions) == 1
        @test !any(inst isa LLVM.CallInst for inst in only(small.blocks).instructions)
    end
end
