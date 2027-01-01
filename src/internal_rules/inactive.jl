@static if VERSION >= v"1.12"
    function EnzymeRules.inactive(::typeof(Base.CoreLogging.handle_message_nothrow), args...)
        return nothing
    end
    function EnzymeRules.inactive(::typeof(LinearAlgebra.norm_recursive_check), args...)
        return nothing
    end
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.logmsg_code), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.shouldlog), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.current_logger), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.current_logger_for_env), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.fixup_stdlib_path), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.handle_message), args...; kwargs...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.CoreLogging.logging_error), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.to_tuple_type), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.println), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.print), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.show), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.flush), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.string), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.repr), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.print_to_string), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.Threads.threadid), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.Threads.nthreads), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.eps), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.nextfloat), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.prevfloat), args...)
    return nothing
end
function EnzymeRules.inactive(::Type{Float64}, ::Int128)
    return nothing
end
function EnzymeRules.inactive(::Type{Base.Val}, args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Core.kwfunc), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.thisind), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.nextind), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Core.Compiler.return_type), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.Broadcast.combine_eltypes), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.typejoin), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.size), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.hash), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.ht_keyindex), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(
        ::typeof(Base.setindex!),
        ::IdDict{K, V},
        ::K,
        ::V,
    ) where {K, V <: Integer}
    return nothing
end

function EnzymeRules.inactive_noinl(::typeof(Base.hasproperty), args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.startswith), ::AbstractString, args...)
    return nothing
end

# CompositeException construction and mutation are error-path bookkeeping (e.g.
# Base.sync_end(::Channel{Any})), where storing heterogeneous exception types
# into `c_ex.exceptions::Vector{Any}` otherwise trips strict-aliasing
# TypeAnalysis when inlined.
function EnzymeRules.inactive(::Type{Base.CompositeException}, args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.push!), ::Base.CompositeException, args...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.pushfirst!), ::Base.CompositeException, args...)
    return nothing
end

Enzyme.EnzymeRules.inactive_noinl(::typeof(Core._compute_sparams), args...) = nothing
function EnzymeRules.inactive_noinl(::typeof(Base.time_ns), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.time), args...)
    return nothing
end
# `sleep` only waits and returns `nothing`. Its body makes a `Timer` with calls into
# Julia's event loop that have no derivative rule, so it must not be inlined.
function EnzymeRules.inactive(::typeof(Base.sleep), args...)
    return nothing
end
# The same for a `Timer` that the function makes, waits for and closes itself. Only these
# methods: another `wait` can be for a task whose work has a derivative, which its own rule
# takes. `Timer(f, seconds)` starts such work, see `EnzymeTimerCallbackError`.
function EnzymeRules.inactive(::Type{Base.Timer}, ::Real; kwargs...)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.wait), ::Base.Timer)
    return nothing
end
function EnzymeRules.inactive(::typeof(Base.close), ::Base.Timer)
    return nothing
end

# `Timer(f, seconds)` makes a task that calls `f`, and Julia's event loop starts it. No rule sees
# that start, so nothing would start the reverse pass of the task, and the derivative of what `f`
# does would be lost without an error. An `f` without data that has a derivative runs as it is.
function timer_with_callback(config, f::Annotation, seconds::Annotation; kwargs...)
    f isa Const || throw(Compiler.EnzymeTimerCallbackError())
    timer = Base.Timer(f.val, seconds.val; kwargs...)
    primal = EnzymeRules.needs_primal(config) ? timer : nothing
    # A timer holds nothing with a derivative, so it is its own shadow.
    shadow = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif EnzymeRules.width(config) == 1
        timer
    else
        ntuple(Returns(timer), Val(EnzymeRules.width(config)))
    end
    return primal, shadow
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{Type{Base.Timer}}, ::Type{RT},
        f::Annotation{<:Function}, seconds::Annotation; kwargs...,
    ) where {RT}
    primal, shadow = timer_with_callback(config, f, seconds; kwargs...)
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{Type{Base.Timer}}, ::Type{RT}, tape,
        f::Annotation{<:Function}, seconds::Annotation; kwargs...,
    ) where {RT}
    f isa Const || throw(Compiler.EnzymeTimerCallbackError())
    seconds isa Active || return (nothing, nothing)
    zero_seconds = zero(seconds.val)
    EnzymeRules.width(config) == 1 && return (nothing, zero_seconds)
    return (nothing, ntuple(Returns(zero_seconds), Val(EnzymeRules.width(config))))
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{Type{Base.Timer}}, ::Type{RT},
        f::Annotation{<:Function}, seconds::Annotation; kwargs...,
    ) where {RT}
    primal, shadow = timer_with_callback(config, f, seconds; kwargs...)
    EnzymeRules.needs_shadow(config) || return primal
    EnzymeRules.needs_primal(config) || return shadow
    return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
end
import Printf as _EnzymePrintf
function EnzymeRules.inactive_noinl(::typeof(_EnzymePrintf.format), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.GC.enable), args...)
    return nothing
end
# Keep Julia's overlap check. With the jl_mightalias tag, libEnzyme can
# compare the addresses of two view descriptors that share array storage.
function EnzymeRules.inactive_noinl(::typeof(Base.mightalias), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base._parentsmatch), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.dataids), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.signature_type), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.methods), args...)
    return nothing
end
function EnzymeRules.inactive_noinl(::typeof(Base.fieldnames), args...)
    return nothing
end

# Querying a lock never mutates it and never carries derivative information.
# `lock`, `unlock` and `trylock` are not inactive: the reverse sweep of a
# locked region must itself hold the lock, so they get proper rules in
# core.jl that run `unlock` as the adjoint of `lock` and vice versa.
function EnzymeRules.inactive_noinl(::typeof(Base.islocked), ::Base.AbstractLock)
    return nothing
end

@inline EnzymeRules.inactive_type(v::Type{Nothing}) = true
@inline EnzymeRules.inactive_type(v::Type{Union{}}) = true
@inline EnzymeRules.inactive_type(v::Type{Char}) = true
@inline EnzymeRules.inactive_type(v::Type{T}) where {T <: Integer} = true
@inline EnzymeRules.inactive_type(v::Type{T}) where {T <: DataType} = true
@inline EnzymeRules.inactive_type(v::Type{Core.TypeofVararg}) = true
@inline EnzymeRules.inactive_type(v::Type{TypeVar}) = true
@inline EnzymeRules.inactive_type(v::Type{T}) where {T <: Module} = true
@inline EnzymeRules.inactive_type(v::Type{T}) where {T <: AbstractString} = true
@inline EnzymeRules.inactive_type(v::Type{Core.MethodMatch}) = true
@inline EnzymeRules.inactive_type(v::Type{Core.Compiler.WorldRange}) = true
@inline EnzymeRules.inactive_type(v::Type{Core.MethodInstance}) = true
@inline EnzymeRules.inactive_type(v::Type{T}) where {T <: IO} = true
