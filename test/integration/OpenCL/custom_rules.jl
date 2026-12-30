# Custom rules in derivatives inside kernels. Included by runtests.jl.
using Enzyme: EnzymeRules

# The derivative that each rule gives is not that of the code, so that a test sees which one the
# kernel uses. A call of `ruled_kept` stays a call when its rule is not looked for, too.
ruled(x) = 2 * x
@noinline ruled_kept(x) = 2 * x
for f in (:ruled, :ruled_kept)
    @eval begin
        EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof($f)}, ::Type{<:Active}, x::Active) =
            EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, nothing)
        EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof($f)}, d::Active, tape, x::Active) = (6 * d.val,)
        function EnzymeRules.forward(c::EnzymeRules.FwdConfig, f::Const{typeof($f)}, ::Type{<:Annotation}, x::Duplicated)
            dy = 6 * x.dval
            EnzymeRules.needs_primal(c) && EnzymeRules.needs_shadow(c) && return Duplicated(f.val(x.val), dy)
            EnzymeRules.needs_shadow(c) && return dy
            return EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing
        end
    end
end

# The reverse pass reads what `augmented_primal` saved, and calls `cos`, which a kernel has its own
# version of.
ruled_taped(x) = x * x
EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof(ruled_taped)}, ::Type{<:Active}, x::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, (sin(x.val), 1.0))
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled_taped)}, d::Active, tape, x::Active) =
    (tape[1] * cos(x.val) * d.val + tape[2],)

# The rule adds to the shadow of an array.
ruled_sum(u) = @inbounds u[1] + u[2]
EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof(ruled_sum)}, ::Type{<:Active}, u::Duplicated) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(u.val) : nothing, nothing, nothing)
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled_sum)}, d::Active, tape, u::Duplicated)
    @inbounds u.dval[1] += 5 * d.val
    @inbounds u.dval[2] += 7 * d.val
    return (nothing,)
end

ruled_keyword(x; by) = by * x
EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof(ruled_keyword)}, ::Type{<:Active}, x::Active; by) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val; by) : nothing, nothing, nothing)
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled_keyword)}, d::Active, tape, x::Active; by) = (100 * by * d.val,)

ruled_inactive(x) = 3 * x
EnzymeRules.inactive(::typeof(ruled_inactive), args...) = nothing

struct CallsTwice{F} end
(::CallsTwice{F})(u) where {F} = @inbounds F.instance(u[1]) + F.instance(u[2])
struct CallsInLoop{F} end
function (::CallsInLoop{F})(u) where {F}
    s = zero(eltype(u))
    @inbounds for i in 1:length(u)
        s += F.instance(u[i]) * u[i]
    end
    return s
end
times_sum(u) = ruled_sum(u) * @inbounds(u[1])
with_keyword(u) = @inbounds ruled_keyword(u[1]; by = 2.0) + ruled_keyword(u[2]; by = 3.0)

@kernel function tangents!(out, f, x, dx)
    i = @index(Global, Linear)
    u, du = @inbounds view(x, :, i), view(dx, :, i)
    @inbounds out[i] = autodiff_deferred(Forward, Const(f), Duplicated, Duplicated(u, du, false))[1]
end

@testset "custom rules, Reverse, $f" for f in (
        CallsTwice{typeof(ruled)}(), CallsTwice{typeof(ruled_kept)}(), CallsTwice{typeof(ruled_taped)}(),
        CallsTwice{typeof(ruled_inactive)}(), CallsInLoop{typeof(ruled)}(), CallsInLoop{typeof(ruled_kept)}(),
        CallsInLoop{typeof(ruled_taped)}(), CallsInLoop{typeof(ruled_inactive)}(), times_sum, with_keyword,
    )
    x = [0.3 0.4; 0.5 0.6]
    out, dx = kernel_gradient(f, x)
    @test out ≈ [f(x[:, i]) for i in 1:2]
    @test dx ≈ reduce(hcat, [Enzyme.gradient(Reverse, f, x[:, i])[1] for i in 1:2])
end
@testset "the rule's derivative and not that of the code" begin
    x = [0.3 0.4; 0.5 0.6]
    @test kernel_gradient(CallsTwice{typeof(ruled)}(), x)[2] == fill(6.0, 2, 2)
    @test kernel_gradient(CallsTwice{typeof(ruled_kept)}(), x)[2] == fill(6.0, 2, 2)
    @test kernel_gradient(CallsTwice{typeof(ruled_inactive)}(), x)[2] == zeros(2, 2)
end

@testset "custom rules, Forward, $f" for f in (
        CallsTwice{typeof(ruled)}(), CallsTwice{typeof(ruled_kept)}(), CallsTwice{typeof(ruled_inactive)}(),
        CallsInLoop{typeof(ruled)}(), CallsInLoop{typeof(ruled_kept)}(),
    )
    x = [0.3 0.4; 0.5 0.6]
    out = zeros(2)
    tangents!(CPU())(out, f, x, one.(x); ndrange = 2)
    KernelAbstractions.synchronize(CPU())
    @test out ≈ [autodiff(Forward, f, Duplicated, Duplicated(x[:, i], ones(2)))[1] for i in 1:2]
end

@testset "the rule of the differentiated function itself, $f" for f in (ruled, ruled_kept)
    x = [0.3, 0.7]
    rev, fwd = zero(x), zero(x)
    both_slopes!(CPU())(rev, fwd, x, f; ndrange = 2)
    KernelAbstractions.synchronize(CPU())
    @test rev == [6.0, 6.0]
    @test fwd == [6.0, 6.0]
end

# The forward and the reverse pass as two functions. The host finds the type of what the first one
# saves, so a kernel must save the same.
@kernel function split_slopes!(out, x, f::F, ::Val{Tape}) where {F, Tape}
    i = @index(Global, Linear)
    forward, reverse = autodiff_deferred_thunk(ReverseSplitWithPrimal, Tape, Const{F}, Active, Active{Float64})
    tape, _, _ = forward(Const(f), Active(@inbounds x[i]))
    @inbounds out[i] = reverse(Const(f), Active(x[i]), 1.0, tape)[1][1]
end
plus_ruled(x) = ruled(x) + x
plus_taped(x) = ruled_taped(x) + x
@testset "a split derivative, $f" for f in (ruled, ruled_kept, ruled_taped, plus_ruled, plus_taped)
    x = [0.3, 0.7]
    out = zero(x)
    Tape = tape_type(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Active{Float64})
    split_slopes!(CPU())(out, x, f, Val(Tape); ndrange = 2)
    KernelAbstractions.synchronize(CPU())
    @test out ≈ [autodiff(Reverse, f, Active, Active(v))[1][1] for v in x]
end

# A rule that takes a derivative itself. It gives ten times the derivative.
cube(x) = x * x * x
ruled_cube(x) = cube(x)
EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof(ruled_cube)}, ::Type{<:Active}, x::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, nothing)
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled_cube)}, d::Active, tape, x::Active) =
    (10 * d.val * autodiff_deferred(Reverse, Const(cube), Active, Active(x.val))[1][1],)
function EnzymeRules.forward(c::EnzymeRules.FwdConfig, f::Const{typeof(ruled_cube)}, ::Type{<:Annotation}, x::Duplicated)
    dy = 10 * x.dval * autodiff_deferred(Forward, Const(cube), Duplicated, Duplicated(x.val, 1.0))[1]
    EnzymeRules.needs_primal(c) && return Duplicated(f.val(x.val), dy)
    return dy
end
plus_ruled_cube(x) = ruled_cube(x) + x
@testset "a rule that takes a derivative, $f" for (f, slope) in ((ruled_cube, 0), (plus_ruled_cube, 1))
    x = [0.3, 0.7]
    rev, fwd = zero(x), zero(x)
    both_slopes!(CPU())(rev, fwd, x, f; ndrange = 2)
    KernelAbstractions.synchronize(CPU())
    @test rev ≈ 30 .* x .^ 2 .+ slope
    @test fwd ≈ 30 .* x .^ 2 .+ slope
end

# A rule that is added later applies to the next kernel that Julia compiles.
ruled_later(x) = 2 * x
@testset "a rule that is added later" begin
    x = [0.3 0.4; 0.5 0.6]
    f = CallsTwice{typeof(ruled_later)}()
    @test kernel_gradient(f, x)[2] == fill(2.0, 2, 2)
    @eval begin
        EnzymeRules.augmented_primal(c::EnzymeRules.RevConfig, f::Const{typeof(ruled_later)}, ::Type{<:Active}, x::Active) =
            EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, nothing)
        EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled_later)}, d::Active, tape, x::Active) = (6 * d.val,)
    end
    @test Base.invokelatest(kernel_gradient, f, x .+ 0)[2] == fill(6.0, 2, 2)
end
