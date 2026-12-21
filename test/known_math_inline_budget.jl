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
        define double @nested(double %x, i1 %more, i1 %again) {
        entry:
          %start = call double @a(double %x)
          br label %outer
        outer:
          %acc = phi double [ %start, %entry ], [ %v64, %latch ]
          %next = call double @b(double %acc)
          br label %inner
        inner:
          %v0 = phi double [ %next, %outer ], [ %v64, %inner ]
          $(join(calls[1:64], "\n  "))
          br i1 %more, label %inner, label %latch
        latch:
          br i1 %again, label %outer, label %exit
        exit:
          ret double %v64
        }
        define double @columns(double %x, i1 %more, i1 %again) {
        entry:
          br label %outer
        outer:
          %acc = phi double [ %x, %entry ], [ %v66, %latch ]
          %v0 = call double @a(double %acc)
          br label %first
        first:
          $(join(calls[1:33], "\n  "))
          br i1 %more, label %first, label %second
        second:
          $(join(calls[34:66], "\n  "))
          br i1 %more, label %second, label %latch
        latch:
          br i1 %again, label %outer, label %exit
        exit:
          ret double %v66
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
        nested = mod.functions["nested"]
        columns = mod.functions["columns"]
        Enzyme.Compiler.inline_known_math!(mod)
        # Early loop unswitching must see the same decision as the inliner.
        @test !Enzyme.Compiler.calls_inlined_math(first(first(wide.blocks).instructions))
        @test Enzyme.Compiler.calls_inlined_math(first(first(small.blocks).instructions))
        # The inner loop alone fits exactly, even though its caller does not.
        entry, outer, inner, _, _ = nested.blocks
        @test !Enzyme.Compiler.calls_inlined_math(first(entry.instructions))
        @test !Enzyme.Compiler.calls_inlined_math(collect(outer.instructions)[2])
        @test Enzyme.Compiler.calls_inlined_math(collect(inner.instructions)[2])
        Enzyme.Compiler.run_alwaysinliner!(mod)
        @test LLVM.verify(mod) === nothing
        # Explicit attributes survive both decisions. The 64 automatic calls in
        # at_limit add exactly 2048 instructions, so only its final call remains.
        @test count(inst isa LLVM.CallInst for inst in only(wide.blocks).instructions) == 80
        @test count(inst isa LLVM.CallInst for inst in only(at_limit.blocks).instructions) == 1
        @test !any(inst isa LLVM.CallInst for inst in only(small.blocks).instructions)
        @test count(inst isa LLVM.CallInst for bb in nested.blocks for inst in bb.instructions) == 2
        # Two sibling loops fit individually, but not together. Skip that
        # depth and spend the budget on the one call in the outer loop.
        @test count(inst isa LLVM.CallInst for bb in columns.blocks for inst in bb.instructions) == 66
    end
end
