using Enzyme, Test
import Enzyme: EnzymeRules

# A function whose rule says that it only reads its arguments, called with one array under two names.
#
# If a `Const` and a `Duplicated` argument share an array, a derivative is lost where the function stores something
# through one of them and reads it through the other. The derivative raises then (src/compiler/overwritten_reads.jl).
# It also raised for a function that stores nothing but calls something that Enzyme cannot follow, such as a solver
# that gets the times to save at both from its algorithm and from its options. The author of the rule tells with
# `EnzymeRules.has_readonly_rule` that the function only reads. Without that, the derivative still raises.

const ORRError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct ORRMethod
    limit::Int
    times::Vector{Float64}
end
struct ORROptions
    saveat::Vector{Float64}
    first::Bool
end

# Julia looks up the methods for these two at run time, so Enzyme only knows their names.
orr_count!(log::Vector{Int}, times::Vector{Float64}) = (push!(log, length(times)); nothing)
orr_scale!(times::Vector{Float64}, u::Vector{Float64}) = (times .*= u[1]; nothing)

function orr_solve(u, method, options)
    Base.inferencebarrier(orr_count!)(Int[], method.times)
    return [u[1] * exp(-t) for t in options.saveat]
end
@noinline orr_declared(u::Vector{Float64}, method::ORRMethod, options::ORROptions) = orr_solve(u, method, options)
@noinline orr_undeclared(u::Vector{Float64}, method::ORRMethod, options::ORROptions) = orr_solve(u, method, options)
EnzymeRules.has_readonly_rule(::typeof(orr_declared), ::Vector{Float64}, ::ORRMethod, ::ORROptions) = nothing

const ORRSolve = Union{typeof(orr_declared), typeof(orr_undeclared)}
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, f::Const{<:ORRSolve}, RT::Type{<:Annotation},
        u::Annotation{Vector{Float64}}, method::Annotation{ORRMethod}, options::Annotation{ORROptions},
    )
    y = f.val(u.val, method.val, options.val)
    dy = EnzymeRules.needs_shadow(config) ? zero(y) : nothing
    return EnzymeRules.augmented_rule_return_type(config, RT)(
        EnzymeRules.needs_primal(config) ? y : nothing, dy, (dy, u.val[1], copy(options.val.saveat)),
    )
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{<:ORRSolve}, ::Type{<:Annotation}, (dy, u1, times),
        u::Annotation{Vector{Float64}}, ::Annotation{ORRMethod}, options::Annotation{ORROptions},
    )
    dy === nothing && return (nothing, nothing, nothing)
    u isa Const || (u.dval[1] += sum(dy .* exp.(-times)))
    options isa Const || (options.dval.saveat .-= dy .* u1 .* exp.(-times))
    fill!(dy, 0)
    return (nothing, nothing, nothing)
end

@noinline function orr_stores(u::Vector{Float64}, method::ORRMethod, options::ORROptions)
    Base.inferencebarrier(orr_scale!)(method.times, u)
    return [u[1] * exp(-t) for t in options.saveat]
end

# This one only reads, but it returns the times it got, alone or in an object.
@noinline function orr_returns(u::Vector{Float64}, method::ORRMethod, ::ORROptions)
    Base.inferencebarrier(orr_count!)(Int[], method.times)
    return method.times
end
@noinline orr_returns_object(u::Vector{Float64}, method::ORRMethod, options::ORROptions) =
    ORRMethod(length(u), orr_returns(u, method, options))
EnzymeRules.has_readonly_rule(::typeof(orr_returns), ::Vector{Float64}, ::ORRMethod, ::ORROptions) = nothing
EnzymeRules.has_readonly_rule(::typeof(orr_returns_object), ::Vector{Float64}, ::ORRMethod, ::ORROptions) = nothing
orr_times(times::Vector{Float64}) = times
orr_times(method::ORRMethod) = method.times

orr_loss(f, u, method, options) = sum(f(u, method, options))
# The function stores in the times itself, after or before a call that only reads them.
function orr_stores_after(f, u, method, options)
    s = sum(f(u, method, options))
    method.times[1] = u[1]
    return s * options.saveat[1]
end
function orr_stores_before(f, u, method, options)
    method.times[1] = u[1]
    return sum(f(u, method, options))
end
function orr_stores_in_result(f, u, method, options)
    orr_times(f(u, method, options))[1] = u[1]
    return 3 * options.saveat[1]
end

function orr_gradient(loss, f; shared::Bool)
    u, times = [0.7], [0.4, 1.6]
    options = ORROptions(times, true)
    du, doptions = zero(u), Enzyme.make_zero(options)
    method = ORRMethod(3, shared ? times : copy(times))
    autodiff(Reverse, Const(loss), Active, Const(f), Duplicated(u, du), Const(method), Duplicated(options, doptions))
    return only(du), doptions.saveat
end

@testset "A rule that only reads, arrays shared = $shared" for shared in (false, true)
    du, dtimes = orr_gradient(orr_loss, orr_declared; shared)
    @test du ≈ exp(-0.4) + exp(-1.6)
    @test dtimes ≈ -0.7 .* exp.(-[0.4, 1.6])
end

@testset "The derivative still raises" begin
    # Nothing tells that this one only reads.
    @test_throws ORRError orr_gradient(orr_loss, orr_undeclared; shared = true)
    @test first(orr_gradient(orr_loss, orr_undeclared; shared = false)) ≈ exp(-0.4) + exp(-1.6)
    # These store something and read it through the other name.
    @test_throws ORRError orr_gradient(orr_loss, orr_stores; shared = true)
    @test_throws ORRError orr_gradient(orr_stores_after, orr_declared; shared = true)
    @test_throws ORRError orr_gradient(orr_stores_before, orr_declared; shared = true)
    @test_throws ORRError orr_gradient(orr_stores_in_result, orr_returns; shared = true)
    @test_throws ORRError orr_gradient(orr_stores_in_result, orr_returns_object; shared = true)
    @test first(orr_gradient(orr_stores_in_result, orr_returns; shared = false)) == 0
end
