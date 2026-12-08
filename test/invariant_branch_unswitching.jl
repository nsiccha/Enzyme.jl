using Enzyme, LLVM, Test

# A loop whose cells branch on a data-dependent condition and, inside one arm, on a Bool
# that is computed once before the loop (`p.ok`), against the same loop unswitched on
# `p.ok` by hand. The loop passes after differentiation unswitched the derivative only
# after the known math bodies were inlined, when the inlined `exp(-u)` of the arm `p.ok`
# rules out made the loop too large to duplicate. The reverse loop then branched per row
# and recomputed that arm, and LLVM could not vectorize it.
@inline invariant_part(u) = (t = -u; t < 1.0 ? (ok = true, scale = exp(t)) : (ok = false, scale = 0.0))
@inline invariant_cell(z, s, y, m, ls) = -0.5 * z^2 - ((s == 0 && y != m) ? 0.0 : ls)

function invariant_nested(u, a, b, x, y)
    s = exp(u); t = 0.0
    isempty(x) && return t
    p = invariant_part(u)
    @inbounds @simd for i in eachindex(x)
        m = a + b * x[i]; n = y[i] - m
        z = (s == 0 && y[i] == m) ? n : (p.ok ? n * p.scale : n * exp(-u))
        t += invariant_cell(z, s, y[i], m, u)
    end
    return t
end

function invariant_unswitched(u, a, b, x, y)
    s = exp(u); t = 0.0
    isempty(x) && return t
    p = invariant_part(u)
    if p.ok
        sc = p.scale
        @inbounds @simd for i in eachindex(x)
            m = a + b * x[i]; n = y[i] - m
            z = (s == 0 && y[i] == m) ? n : n * sc
            t += invariant_cell(z, s, y[i], m, u)
        end
    else
        @inbounds @simd for i in eachindex(x)
            m = a + b * x[i]; n = y[i] - m
            z = (s == 0 && y[i] == m) ? n : n * exp(-u)
            t += invariant_cell(z, s, y[i], m, u)
        end
    end
    return t
end

# Keep the fast-math derivatives separate from the default-arithmetic cache entries.
invariant_nested_fast(u, a, b, x, y) = @inline invariant_nested(u, a, b, x, y)
invariant_unswitched_fast(u, a, b, x, y) = @inline invariant_unswitched(u, a, b, x, y)

# With exp(u) != 0 both functions are sum(-0.5 * (n * exp(-u))^2 - u), n = y - a - b * x.
function invariant_reference(u, a, b, x, y)
    n = y .- a .- b .* x
    w = exp(-2u)
    return (w * sum(abs2, n) - length(x), w * sum(n), w * sum(n .* x))
end

invariant_gradient(f, u, a, b, x, y) =
    autodiff(Reverse, f, Active, Active(u), Active(a), Active(b), Const(x), Const(y))[1][1:3]

function invariant_ir(f)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active,
        Tuple{Active{Float64}, Active{Float64}, Active{Float64}, Const{Vector{Float64}}, Const{Vector{Float64}}};
        second_stage = true,
    )
    return String(take!(io))
end

function check_invariant_gradients(nested, unswitched; rtol)
    a, b = 0.25, 0.75
    # u = 0.5 takes the `ok` arm; u = log(0.2) the other one (t = 1.6 is not below 1).
    for n in (0, 1, 2, 7, 62, 200), u in (log(0.2), 0.5)
        x = sin.(3.0 .* (1:n)); y = 0.3 .+ 0.8 .* x .+ 0.2 .* cos.(5.0 .* (1:n))
        expected = invariant_reference(u, a, b, x, y)
        for f in (nested, unswitched)
            @test collect(invariant_gradient(f, u, a, b, x, y)) ≈ collect(expected) rtol = rtol atol = rtol
            @test autodiff(Forward, f, Duplicated(u, 1.0), Const(a), Const(b), Const(x), Const(y))[1] ≈ expected[1] rtol = rtol atol = rtol
        end
    end
    return
end

@testset "Loop-invariant branches are unswitched before the math bodies are inlined" begin
    @test Enzyme.Compiler.UnswitchBeforeMathInlining[]
    check_invariant_gradients(invariant_nested, invariant_unswitched; rtol = 1.0e-12)

    fast_math_default = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeFastMath, Enzyme.API.libEnzyme))) != 0
    try
        # Vectorizing the adjoint sums requires reassociation, which the default
        # arithmetic of a derivative does not grant to a loop with these selects.
        Enzyme.API.fast_math!(true)
        check_invariant_gradients(invariant_nested_fast, invariant_unswitched_fast; rtol = 1.0e-10)

        # The adjoint of the nested loop is vectorized like the one unswitched by hand.
        # `fast` marks the derivative's arithmetic, not the primal's @simd sum. Without
        # the repair the first fails on Julia 1.12 and 1.13, and on 1.10 with bounds
        # checks forced.
        vector_adjoint = r"f(?:add|sub) fast <\d+ x double>"
        @test occursin(vector_adjoint, invariant_ir(invariant_nested_fast))
        @test occursin(vector_adjoint, invariant_ir(invariant_unswitched_fast))
    finally
        Enzyme.API.fast_math!(fast_math_default)
    end
end

# The unswitching runs only in a function with a loop that calls a known math body and
# branches on a condition computed before the loop; the others are `optsize` meanwhile. Rows
# of a loop that branch on `cond` (`:invariant`, the argument `%ok`; `:partly`, `%ok` and a
# value of the row; `:row`, only that value) and call `exp`'s Julia body in one arm (`:arm`),
# before the loop (`:before`) or not at all (`:none`).
function gate_ir(; cond::Symbol, call::Symbol, inline::Bool = true)
    branch = cond === :invariant ? "%ok" : cond === :partly ? "%both" : "%row"
    before = call === :before ? "call double @julia_exp_7(double %u)" : "fadd double %u, 1.0"
    arm = call === :arm ? "call double @julia_exp_7(double %u)" : "fmul double %u, 2.0"
    attrs = inline ? "alwaysinline \"enzyme_math\"=\"exp\"" : "\"enzyme_math\"=\"exp\""
    return """
    define double @julia_exp_7(double %x) #0 {
    top:
      ret double %x
    }

    define double @rows(i1 %ok, i64 %n, double %u) {
    top:
      %e0 = $before
      br label %head
    head:
      %i = phi i64 [ 0, %top ], [ %i1, %latch ]
      %t = phi double [ 0.0, %top ], [ %t1, %latch ]
      %row = fcmp olt double %t, 1.0
      %both = and i1 %ok, %row
      br i1 $branch, label %a, label %b
    a:
      %e = $arm
      br label %latch
    b:
      br label %latch
    latch:
      %z = phi double [ %e, %a ], [ %e0, %b ]
      %t1 = fadd double %t, %z
      %i1 = add i64 %i, 1
      %more = icmp slt i64 %i1, %n
      br i1 %more, label %head, label %exit
    exit:
      ret double %t1
    }

    attributes #0 = { $attrs }
    """
end

gate_admits(; kwargs...) = LLVM.Context() do ctx
    mod = parse(LLVM.Module, gate_ir(; kwargs...))
    return Enzyme.Compiler.has_invariant_branch_math_loop(LLVM.functions(mod)["rows"])
end

function gate_marks(; optsize::Bool, kwargs...)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, gate_ir(; kwargs...))
        f = LLVM.functions(mod)["rows"]
        attrs = LLVM.function_attributes(f)
        optsize && push!(attrs, LLVM.EnumAttribute(:optsize))
        skipped = Enzyme.Compiler.skip_early_unswitch!(f)
        marked = haskey(attrs, :optsize)
        restored = Enzyme.Compiler.restore_after_early_unswitch!(f)
        return (;
            skipped, marked, restored, optsize = haskey(attrs, :optsize),
            marker = haskey(attrs, Enzyme.Compiler.EarlyUnswitchSkip),
        )
    end
end

@testset "Only loops that need it are unswitched before the math bodies are inlined" begin
    @test gate_admits(cond = :invariant, call = :arm)
    @test gate_admits(cond = :partly, call = :arm)
    @test !gate_admits(cond = :row, call = :arm)
    @test !gate_admits(cond = :invariant, call = :none)
    @test !gate_admits(cond = :invariant, call = :before)
    @test !gate_admits(cond = :invariant, call = :arm, inline = false)

    # A function the unswitching skips is `optsize` while it runs, and not afterwards.
    @test gate_marks(cond = :row, call = :arm, optsize = false) ==
        (skipped = true, marked = true, restored = true, optsize = false, marker = false)
    # One it unswitches is left alone, and so is one that was `optsize` before.
    @test gate_marks(cond = :invariant, call = :arm, optsize = false) ==
        (skipped = false, marked = false, restored = false, optsize = false, marker = false)
    @test gate_marks(cond = :row, call = :arm, optsize = true) ==
        (skipped = false, marked = true, restored = false, optsize = true, marker = false)
end
