using Enzyme, Test

# Enzyme differentiates a call of a Julia math function in `known_ops` (`exp`, `log1p`,
# `tanh`, ...) itself, so it keeps the call through differentiation. The code that runs
# inlines the function's body again, without the GC safepoint at its entry, so that a loop
# whose primal inlines `exp` vectorizes in the derivative as well (repair
# `known_math_inlined`).

@inline kmi_logistic(x::Float64) = 1 / (1 + @inline exp(-x))
@inline kmi_logistic(x::Float32) = 1.0f0 / (1.0f0 + @inline exp(-x))

function kmi_sum(z::Vector{T}) where {T}
    s = zero(T)
    @inbounds @simd for i in eachindex(z)
        s += kmi_logistic(z[i])
    end
    return s
end

kmi_dlogistic(x) = (σ = 1 / (1 + exp(-x)); σ * (1 - σ))
kmi_d2logistic(x) = (σ = 1 / (1 + exp(-x)); σ * (1 - σ) * (1 - 2σ))

function kmi_inner_gradient!(z, dz)
    autodiff_deferred(Reverse, Const(kmi_sum), Active, Duplicated(z, dz))
    return nothing
end

# `exp(-abs(x))`, as in a numerically stable softplus or logistic: LLVM drops the
# overflow branch of `exp`'s body, so the rest is straight-line code it vectorizes.
@inline kmi_decay(x) = @inline exp(-abs(x))
function kmi_decay_sum(z::Vector{Float64})
    s = 0.0
    @inbounds @simd for i in eachindex(z)
        s += kmi_decay(z[i])
    end
    return s
end
# The same loop, compiled with the repair switched off (each derivative keeps the setting
# it was compiled with).
function kmi_decay_sum_calls(z::Vector{Float64})
    s = 0.0
    @inbounds @simd for i in eachindex(z)
        s += kmi_decay(z[i])
    end
    return s
end

# The optimized module of the derivative that `f` compiles, as `_thunk` prints it to
# standard error under `DumpPostOpt`: the code that runs. Plain shadow accumulation, as
# with one thread, since atomic updates do not vectorize.
function kmi_running_ir(f, z)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Enzyme.Compiler.DumpPostOpt[] = true
            try
                autodiff(set_atomic_add(Reverse, false), f, Active, Duplicated(z, zero(z)))
            finally
                Enzyme.Compiler.DumpPostOpt[] = false
            end
        end
        close(io)
        return read(path, String)
    finally
        rm(path; force = true)
    end
end

@testset "Known math bodies are inlined into the code that runs" begin
    for n in (0, 1, 3, 17, 1000)
        z = [30.0 * sin(i) for i in 1:n]
        dz = zero(z)
        autodiff(Reverse, kmi_sum, Active, Duplicated(z, dz))
        @test dz ≈ kmi_dlogistic.(z) atol = 1.0e-15 rtol = 1.0e-13

        fill!(dz, 1.0)
        _, value = autodiff(ReverseWithPrimal, kmi_sum, Active, Duplicated(z, dz))
        @test value ≈ sum(kmi_logistic, z; init = 0.0) rtol = 1.0e-13
        @test dz ≈ 1 .+ kmi_dlogistic.(z) rtol = 1.0e-13

        v = [cos(i) for i in 1:n]
        tangent = autodiff(Forward, kmi_sum, Duplicated(z, v))[1]
        @test tangent ≈ sum(kmi_dlogistic.(z) .* v; init = 0.0) atol = 1.0e-13 rtol = 1.0e-13

        z32 = Float32.(z)
        dz32 = zero(z32)
        autodiff(Reverse, kmi_sum, Active, Duplicated(z32, dz32))
        @test dz32 ≈ Float32.(kmi_dlogistic.(z)) atol = 1.0f-6 rtol = 1.0f-5

        dd = zero(z)
        autodiff(Reverse, kmi_decay_sum, Active, Duplicated(z, dd))
        @test dd ≈ -sign.(z) .* exp.(-abs.(z)) atol = 1.0e-15 rtol = 1.0e-13
    end

    # An outer derivative still differentiates the inner derivative's `exp` as a call.
    z = collect(range(-4.0, 4.0; length = 23))
    v = collect(range(1.0, -2.0; length = 23))
    dz = zero(z)
    hv = zero(z)
    autodiff(Forward, kmi_inner_gradient!, Duplicated(z, v), Duplicated(dz, hv))
    @test dz ≈ kmi_dlogistic.(z) rtol = 1.0e-13
    @test hv ≈ kmi_d2logistic.(z) .* v atol = 1.0e-14 rtol = 1.0e-12
end

# The primal value is returned, so the call runs and can throw.
@testset "Inlined known math bodies keep their own errors" begin
    @test_throws DomainError autodiff(ReverseWithPrimal, log1p, Active, Active(-2.0))
    @test_throws DomainError autodiff(ReverseWithPrimal, x -> sqrt(x) * x, Active, Active(-1.0))
    @test autodiff(Reverse, x -> tanh(x) * log1p(x), Active, Active(0.5))[1][1] ≈
        (1 - tanh(0.5)^2) * log1p(0.5) + tanh(0.5) / 1.5
end

@testset "A loop over an inlined known math body vectorizes in Reverse" begin
    @test Enzyme.Compiler.InlineKnownMath[]
    exp_call = r"call[^\n]*@julia_exp_\d+"
    # The reverse loop is the one that writes the shadow of `z`.
    vector_shadow_store = r"store <\d+ x double>"
    z = [30.0 * sin(i) for i in 1:100]
    ir = kmi_running_ir(kmi_decay_sum, z)
    @test occursin("diffe", ir)
    @test !occursin(exp_call, ir)
    # Not under forced bounds checks, where no loop vectorizes.
    if Base.JLOptions().check_bounds != 1
        @test occursin("vector.body", ir)
        @test occursin(vector_shadow_store, ir)
    end

    # The checks above tell the two apart: with the repair off, the derivative calls the
    # body in a scalar loop.
    try
        Enzyme.Compiler.InlineKnownMath[] = false
        calls = kmi_running_ir(kmi_decay_sum_calls, z)
        @test occursin(exp_call, calls)
        @test !occursin(vector_shadow_store, calls)
    finally
        Enzyme.Compiler.InlineKnownMath[] = true
    end
end

# `exp` of one parameter, in the forward part and again in the derivative of `exp`.
function kmi_scale(q, y)
    s, total = exp(q[1]), 0.0
    for yi in y
        total -= (yi / s)^2 / 2
    end
    return total + exp(exp(q[1]))
end

# The calls of `@body` that remain in each function after merging, and the module's text.
function kmi_merge(ir::String)
    C = Enzyme.Compiler
    return C.LLVM.Context() do _
        mod = parse(C.LLVM.Module, ir)
        try
            body = mod.functions["body"]
            merged = C.merge_known_math_calls!(body)
            C.LLVM.verify(mod)
            counts = Dict{String, Int}()
            for call in body.users
                name = call.parent.parent.name
                counts[name] = get(counts, name, 0) + 1
            end
            return (; merged, counts, ir = string(mod))
        finally
            C.LLVM.dispose(mod)
        end
    end
end

@testset "Equal calls of a known math body merge before they are inlined" begin
    out = kmi_merge(
        """
        declare double @body(double) readnone nounwind willreturn
        define double @straight(double %x, i1 %c) {
        entry:
          %a = call nnan nsz contract double @body(double %x) nounwind willreturn
          br i1 %c, label %more, label %out
        more:
          %b = call nsz arcp double @body(double %x)
          br label %out
        out:
          %r = phi double [ %a, %entry ], [ %b, %more ]
          %d = call nsz double @body(double %x)
          %s = fadd double %r, %d
          ret double %s
        }
        define double @branches(double %x, i1 %c) {
        entry:
          br i1 %c, label %left, label %right
        left:
          %a = call double @body(double %x)
          br label %out
        right:
          %b = call double @body(double %x)
          br label %out
        out:
          %r = phi double [ %a, %left ], [ %b, %right ]
          ret double %r
        }
        define double @different(double %x, double %y) {
        entry:
          %a = call double @body(double %x)
          %b = call double @body(double %y)
          %s = fadd double %a, %b
          ret double %s
        }
        """
    )
    @test out.merged
    @test out.counts == Dict("straight" => 1, "branches" => 2, "different" => 2)
    # The call that stays assumes only what every merged one did.
    @test occursin("%a = call nsz double @body(double %x)", out.ir)

    q, y = [0.3], [0.1, -0.4, 0.9]
    dq = zero(q)
    autodiff(Reverse, kmi_scale, Active, Duplicated(q, dq), Const(y))
    @test dq[1] ≈ sum(abs2, y) * exp(-2 * q[1]) + exp(q[1] + exp(q[1])) rtol = 1.0e-14
end
