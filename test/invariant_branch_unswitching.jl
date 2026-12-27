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

# Both passes of a combined derivative need to choose the broadcast indexes.
# Splitting the forward loop on the redundant zero check as well exhausted
# LLVM's budget for specializing the reverse loop on Julia 1.10.
function guarded_rows(mu, y, s)
    s > 0 || return -Inf
    ny = length(y)
    nm = length(mu)
    t = 0.0
    @inbounds @simd for i in 1:max(ny, nm)
        yi = y[ny == 1 ? 1 : i]
        mi = mu[nm == 1 ? 1 : i]
        z = (s != 0 || yi != mi) ? (yi - mi) / s : 0.0
        t += -0.5 * z * z - ((s == 0 && yi == mi) ? 0.0 : log(s))
    end
    return t
end

function guarded_rows_ir(f)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active,
        Tuple{Duplicated{Vector{Float64}}, Const{Vector{Float64}}, Active{Float64}};
        returnPrimal = true, debuginfo = :none,
    )
    return String(take!(io))
end

@testset "A guard shared by the forward and reverse loops" begin
    for scale in (0.0, -0.0, -1.0, NaN)
        dmu = [0.0]
        grad, value = autodiff(
            ReverseWithPrimal, Const(guarded_rows), Active, Duplicated([0.0], dmu), Const([1.0]), Active(scale),
        )
        @test value == -Inf
        @test iszero(dmu) && iszero(grad[3])
    end

    ir = guarded_rows_ir(guarded_rows)
    # With bounds checks forced on Julia 1.12, the skipped and completed
    # loops rejoin at a switch before the reverse blocks. Only the forward
    # loop is then dominated by the guard when this pass runs.
    if VERSION >= v"1.11" && Base.JLOptions().check_bounds == 1
        ir = first(split(ir, r"(?m)^invert"; limit = 2))
    end
    @test occursin("fdiv", ir)
    # Check for yi == mi, allowing comparisons against constants for log
    # and for zero adjoints.
    @test !occursin(r"fcmp oeq double %[^,\n]+, %", ir)
    if VERSION < v"1.11"
        @test !occursin(r"select i1 [^,\n]+, i64 0, i64 %", ir)
    end
end

# The same rows with the log computed before the loop, so no loop calls a known math body
# and the early unswitching leaves this function alone. Nonpositive scales take a loop whose
# reverse has no adjoint work. The reverse pass recomputes `s != 0` behind a switch over the
# forward pass's exits. Only after jump threading removes that switch does `s > 0` decide it.
function hoisted_guarded_rows(mu, y, s)
    ny = length(y)
    nm = length(mu)
    t = 0.0
    if s > 0
        ls = log(s)
        @inbounds for i in 1:max(ny, nm)
            yi = y[ny == 1 ? 1 : i]
            mi = mu[nm == 1 ? 1 : i]
            z = (s != 0 || yi != mi) ? (yi - mi) / s : yi - mi
            t += -0.5 * z * z - ((s != 0 || yi == mi) ? ls : 0.0)
        end
    else
        for _ in 1:max(ny, nm)
            t += -Inf
        end
    end
    return t
end

# The first loop is small enough to specialize on both lengths once LLVM stops
# counting the empty reverse of the second loop against the unswitching budget.
function scaled_squared_error(mu, y, s)
    ny = length(y)
    nm = length(mu)
    t = 0.0
    if s > 0
        @inbounds for i in 1:max(ny, nm)
            z = (y[ny == 1 ? 1 : i] - mu[nm == 1 ? 1 : i]) / s
            t += z * z
        end
    else
        for _ in 1:max(ny, nm)
            t += -Inf
        end
    end
    return t
end

@testset "Guarded row values and derivatives with singleton and full inputs" begin
    s = 0.7
    for f in (guarded_rows, hoisted_guarded_rows, scaled_squared_error), (nm, ny) in ((0, 0), (1, 1), (1, 63), (63, 1), (63, 63))
        mu = cos.(1:nm)
        y = sin.(1:ny)
        dmu = zero(mu)
        grad, value = autodiff(
            ReverseWithPrimal, Const(f), Active, Duplicated(mu, dmu), Const(y), Active(s),
        )
        residual = y .- mu
        ss = sum(abs2, residual)
        n = length(residual)
        summed = nm == 1 ? [sum(residual)] : residual
        if f === scaled_squared_error
            @test value ≈ ss / s^2
            @test dmu ≈ -2 .* summed ./ s^2
            @test grad[3] ≈ -2 * ss / s^3
        else
            @test value ≈ -0.5 * ss / s^2 - n * log(s)
            @test dmu ≈ summed ./ s^2
            @test grad[3] ≈ ss / s^3 - n / s
        end
    end
    for f in (hoisted_guarded_rows, scaled_squared_error), scale in (0.0, -0.0, -1.0, NaN), n in (0, 1, 3)
        dmu = zeros(n)
        grad, value = autodiff(
            ReverseWithPrimal, Const(f), Active, Duplicated(ones(n), dmu), Const(zeros(n)), Active(scale),
        )
        @test value == (n == 0 ? 0.0 : -Inf)
        @test iszero(dmu) && iszero(grad[3])
    end
end

# Count each index choice once per loop. LLVM can unroll a loop and put
# the leftover iterations in a prologue or epilogue. The two unswitched
# loops can test the very same condition, so keep their blocks distinct.
function loop_index_choices(ir)
    choices = Set{Tuple{String, String}}()
    block = ""
    for line in eachline(IOBuffer(ir))
        label = match(r"^(\S+):", line)
        if label !== nothing
            block = replace(label[1], r"\.(?:prol|epil)$" => "")
        end
        choice = match(r"select i1 ([^,]+), i64 0, i64 %", line)
        choice === nothing || push!(choices, (block, choice[1]))
    end
    return choices
end

@testset "An empty reverse loop leaves room to specialize the other loop" begin
    if VERSION < v"1.11" && Base.JLOptions().check_bounds != 1
        ir = guarded_rows_ir(scaled_squared_error)
        @test occursin("fdiv", ir)
        # With the empty loop still present, both copies of the reverse loop
        # select an index per row. Only the singleton case needs that choice now.
        @test length(loop_index_choices(ir)) <= 1
    end
end

# `s > 0` decides `s == 0` in the first loop only. The second runs for every scale.
function partly_guarded_rows(mu, s)
    t = 0.0
    if s > 0
        @inbounds for i in eachindex(mu)
            t += s == 0 ? mu[i] : mu[i] / s
        end
    end
    @inbounds for i in eachindex(mu)
        t += s == 0 ? mu[i] : mu[i] * s
    end
    return t
end

@testset "A guard of the forward pass decides the reverse pass's comparisons" begin
    for scale in (0.7, 0.0, -0.0, -1.0, NaN), n in (0, 1, 5)
        mu = collect(1.0:n)
        dmu = zero(mu)
        grad, value = autodiff(ReverseWithPrimal, Const(partly_guarded_rows), Active, Duplicated(mu, dmu), Active(scale))
        inner = scale > 0 ? 1 / scale : 0.0
        outer = scale == 0 ? 1.0 : scale
        expected = n == 0 ? 0.0 : sum(mu) * (inner + outer)
        @test value ≈ expected nans = true
        @test dmu ≈ fill(inner + outer, n) nans = true
        @test grad[2] ≈ (scale > 0 ? -sum(mu) / scale^2 : 0.0) + (scale == 0 ? 0.0 : sum(mu))
    end

    # `s > 0` decides every test of `s`, so no comparison of `yi` with `mi` is left.
    # Comparisons against constants belong to the guard and to zero adjoints.
    if VERSION < v"1.11"
        ir = guarded_rows_ir(hoisted_guarded_rows)
        @test occursin("fdiv", ir)
        @test !occursin(r"fcmp (?:oeq|une) double %[^,\n]+, %", ir)
    end
end

# The cold path must still be able to observe the test. Even a single use
# after the two edges rejoin cannot be replaced from one edge's facts.
function guarded_comparison(guard, test; other = "%y", both = false, merge = false, inside = false, taken = false, phi = false)
    cold = both ? "%test" : "false"
    compare = "%test = fcmp $test double %x, $other"
    edges = taken ? "label %hot, label %cold" : "label %cold, label %hot"
    return LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            define i1 @check(double %x, double %y, double %z) {
            top:
              %guard = fcmp $guard double %x, %y
              $(inside ? "" : compare)
              br i1 %guard, $edges
            cold:
              $(merge ? "br label %hot" : "ret i1 $cold")
            hot:
              $(inside ? compare : "")
              $(phi ? "%result = phi i1 [ %test, %top ]" : "")
              ret i1 $(phi ? "%result" : "%test")
            }
            """,
        )
        f = LLVM.functions(mod)["check"]
        changed = Enzyme.Compiler.fold_guarded_fcmps!(f)
        LLVM.verify(mod)
        ret = last(collect(f.blocks)).terminator.operands[1]
        return changed ? convert(Bool, ret) : nothing
    end
end

@testset "Only comparisons established on every use are folded" begin
    @test guarded_comparison("ule", "oeq") === false
    @test guarded_comparison("ule", "ogt") === true
    @test guarded_comparison("ogt", "oeq"; inside = true, taken = true) === false
    # The false edge of ordered <= admits NaN as well as greater values.
    @test guarded_comparison("ole", "ogt") === nothing
    @test guarded_comparison("ole", "ugt") === true
    @test guarded_comparison("ule", "oeq"; other = "%z") === nothing
    @test guarded_comparison("ule", "oeq"; both = true) === nothing
    @test guarded_comparison("ule", "oeq"; merge = true) === nothing
    @test guarded_comparison("ule", "oeq"; phi = true) === nothing
end

# The forward and reverse helpers can both be out of line. Put the callee
# first so that the result cannot depend on visiting its caller first.
function guarded_call(guard, test; linkage = "internal", arg = "%x", rhs = "0.0", cold = "ret i1 false", escape = false, attrs = "")
    return LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i1 (double)*" : "ptr"
        mod = parse(
            LLVM.Module, """
            $(escape ? "@addr = global $ptr @helper" : "")
            define $linkage i1 @helper(double %s) $attrs {
              %test = fcmp $test double %s, $rhs
              ret i1 %test
            }
            define i1 @caller(double %x, double %y) {
              %guard = fcmp $guard double %x, 0.0
              br i1 %guard, label %cold, label %hot
            cold:
              $cold
            hot:
              %r = call i1 @helper(double $arg)
              ret i1 %r
            }
            """,
        )
        LLVM.verify(mod)
        # A function pass must not change another function.
        @test !Enzyme.Compiler.fold_guarded_fcmps!(LLVM.functions(mod)["caller"])
        changed = Enzyme.Compiler.fold_guarded_fcmps!(mod)
        LLVM.verify(mod)
        ret = first(LLVM.functions(mod)["helper"].blocks).terminator.operands[1]
        @test changed == (ret isa LLVM.ConstantInt)
        return changed ? convert(Bool, ret) : nothing
    end
end

@testset "A guard reaches the only call of a local helper" begin
    @test guarded_call("ule", "oeq") === false
    @test guarded_call("ule", "une"; linkage = "private") === true
    @test guarded_call("ole", "ogt") === nothing  # NaN also reaches the call.
    @test guarded_call("ule", "oeq"; arg = "%y") === nothing
    @test guarded_call("ule", "oeq"; rhs = "1.0") === nothing
    @test guarded_call("ule", "oeq"; cold = "br label %hot") === nothing
    @test guarded_call("ule", "oeq"; cold = "%other = call i1 @helper(double %y)\nret i1 %other") === nothing
    @test guarded_call("ule", "oeq"; linkage = "") === nothing
    @test guarded_call("ule", "oeq"; escape = true) === nothing
    @test guarded_call("ule", "oeq"; attrs = "noinline optnone") === nothing
end

function full_index_ir(; attrs = "", extra = "", third = "%c", lcssa = true, reverse = false)
    return LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        edges = reverse ? "label %exit, label %loop" : "label %loop, label %exit"
        mod = parse(
            LLVM.Module, """
            declare void @other()
            define double @rows($ptr %p, i1 %a, i1 %b, i1 %c, i64 %n) $attrs {
            entry:
              br label %loop
            loop:
              %i = phi i64 [ 0, %entry ], [ %next, %loop ]
              %t = phi double [ 0.0, %entry ], [ %sum, %loop ]
              %ia = select i1 %a, i64 0, i64 %i
              %ib = select i1 %b, i64 0, i64 %i
              %row = icmp eq i64 %i, 1
              %ic = select i1 $third, i64 0, i64 %i
              %pa = getelementptr double, $ptr %p, i64 %ia
              %pb = getelementptr double, $ptr %p, i64 %ib
              %pc = getelementptr double, $ptr %p, i64 %ic
              %x = load double, $ptr %pa
              %y = load double, $ptr %pb
              %z = load double, $ptr %pc
              %xy = fadd double %x, %y
              %xyz = fadd double %xy, %z
              %sum = fadd double %t, %xyz
              $extra
              %next = add i64 %i, 1
              %more = icmp $(reverse ? "eq" : "ne") i64 %next, %n
              br i1 %more, $edges
            exit:
              $(lcssa ? "%out = phi double [ %sum, %loop ]" : "")
              ret double $(lcssa ? "%out" : "%sum")
            }
            """,
        )
        f = LLVM.functions(mod)["rows"]
        LLVM.verify(mod)
        changed = Enzyme.Compiler.specialize_full_indexes!(f)
        LLVM.verify(mod)
        if changed
            entry, loop, exit, full = collect(f.blocks)
            @test collect(entry.successors) == [loop, full]
            @test count(r"freeze i1", string(entry)) == 3
            @test length(first(exit.instructions).incoming) == 2
            for inst in full.instructions
                inst isa LLVM.GetElementPtrInst || continue
                @test inst.operands[2] == first(full.instructions)
            end
        end
        return changed
    end
end

@testset "One full-index path preserves the general loop" begin
    @test full_index_ir()
    @test full_index_ir(; reverse = true)
    @test !full_index_ir(; third = "%row")
    @test !full_index_ir(; third = "%b")
    @test !full_index_ir(; attrs = "optsize")
    @test !full_index_ir(; extra = "call void @other()")
    @test !full_index_ir(; lcssa = false)
    @test !full_index_ir(; extra = join(("%pad$i = add i64 %i, $i" for i in 1:50), "\n"))
end

function indexed_product(x, y, z, n)
    t = 0.0
    @inbounds for i in 1:n
        t += x[length(x) == 1 ? 1 : i] * y[length(y) == 1 ? 1 : i] * z[length(z) == 1 ? 1 : i]
    end
    return t
end

@testset "Singleton and full indexes in each input" begin
    for n in (0, 1, 37), nx in (1, n), ny in (1, n), nz in (1, n)
        x, y, z = sin.(1:nx), cos.(1:ny), sqrt.(1:nz)
        dx = zero(x)
        _, value = autodiff(
            ReverseWithPrimal, Const(indexed_product), Active, Duplicated(x, dx), Const(y), Const(z), Const(n),
        )
        weights = ones(n) .* y .* z
        @test value ≈ sum(x .* weights)
        @test dx ≈ (nx == 1 ? [sum(weights)] : weights)
    end
end
