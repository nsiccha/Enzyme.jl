module Interpreter
import Enzyme: API
using Core.Compiler:
    AbstractInterpreter,
    InferenceResult,
    InferenceParams,
    InferenceState,
    OptimizationParams,
    MethodInstance
import ..Enzyme: @safe_debug
using GPUCompiler
if VERSION < v"1.11.0-DEV.1552"
    using GPUCompiler: CodeCache
    using Core.Compiler: WorldView
end
const HAS_INTEGRATED_CACHE = VERSION >= v"1.11.0-DEV.1552"

import ..Enzyme
import ..EnzymeRules
import ..cached_has_frule, ..cached_has_rrule, ..cached_is_inactive, ..method_tables

@static if VERSION ≥ v"1.11.0-DEV.1498"
    import Core.Compiler: get_inference_world
    using Base: get_world_counter
else
    import Core.Compiler: get_world_counter, get_world_counter as get_inference_world
end

function rule_backedge_holder end

function rule_backedge_holder_generator(world::UInt, source, self, ft::Type)
    @nospecialize

    code = Any[Core.Compiler.ReturnNode(world)]
    ci = Core.Compiler.create_fresh_codeinfo(rule_backedge_holder, source, world, Core.svec(Symbol("#self#"), :ft), code)

    edges = Any[]

    if ft == typeof(EnzymeRules.augmented_primal)
        sig = Tuple{typeof(EnzymeRules.augmented_primal), <:RevConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}
    elseif ft == typeof(EnzymeRules.forward)
        sig = Tuple{typeof(EnzymeRules.forward), <:FwdConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}
    else
        sig = Tuple{typeof(EnzymeRules.inactive), Vararg{Annotation}}
    end
    add_edge!(edges, sig)

    ci.edges = edges

    return ci
end

@eval Base.@assume_effects :removable :foldable :nothrow @inline function rule_backedge_holder(ft)
    # `@assume_effects` and `@inline` add their tags to the first `:meta` of the body. If that
    # is the `generated_only` meta, Julia 1.14.0-beta2 does not see it and uses the empty
    # fallback body (fixed by JuliaLang/julia#65531). This empty `:meta` takes the tags.
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, rule_backedge_holder_generator))
end

# A method table view that looks up everything in its field `table`.
abstract type WrappedMethodTableView <: Core.Compiler.MethodTableView end

# Concrete wrapper around an arbitrary `Core.Compiler.MethodTableView` so
# `EnzymeInterpreter{T}` stays a single non-MT-parameterized type (avoiding
# duplicate `Core.Compiler` / `Enzyme.Compiler` specializations per backend
# method-table view) while giving `Core.Compiler.findall` and `findsup` concrete
# return types. Without this, having >4 `MethodTableView` subtypes loaded (e.g.
# `GPUCompiler.MethodTableStack`, `CompilerCaching.StackedMethodTable`) causes
# `findall(sig, method_table(interp))` inside `Core.Compiler.find_union_split_method_matches`
# to infer as `Any`, turning `1:length(thismatches)` into `(:)(::Int, ::Real)` ->
# `promote` -> `Base.sametype_error` -> `Base.show(::IO, ::Type)` and invalidating
# `Core.Compiler` + `EnzymeInterpreter` on any `Base.show(::IO, ::Type{T})` definition.
struct EnzymeMethodTableView <: WrappedMethodTableView
    table::Core.Compiler.MethodTableView
end
EnzymeMethodTableView(view::EnzymeMethodTableView) = view

"""
    KernelRuleView(table, forward)

The methods a kernel sees (`table`), for the interpreter that infers a function whose derivative
is linked into that kernel (`KernelInterpreter`). Back-ends compile with GPUCompiler's
`GPUInterpreter`, whose type names its method table view. This view is what tells that
interpreter to leave the calls that have a rule alone, for forward or for reverse mode.
"""
struct KernelRuleView{V <: Core.Compiler.MethodTableView} <: WrappedMethodTableView
    table::V
    forward::Bool
end
const KernelInterpreter = GPUCompiler.GPUInterpreter{<:KernelRuleView}

Core.Compiler.isoverlayed(view::WrappedMethodTableView)::Bool =
    Core.Compiler.isoverlayed(view.table)::Bool

@static if VERSION >= v"1.14.0-DEV.3088"
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::WrappedMethodTableView;
            limit::Int = -1,
            include_ambiguous::Bool = false,
        )::Union{Nothing, Core.Compiler.MethodLookupResult}
        return Core.Compiler.findall(sig, view.table; limit, include_ambiguous)::Union{Nothing, Core.Compiler.MethodLookupResult}
    end
elseif HAS_INTEGRATED_CACHE
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::WrappedMethodTableView;
            limit::Int = -1,
        )::Union{Nothing, Core.Compiler.MethodLookupResult}
        return Core.Compiler.findall(sig, view.table; limit)::Union{Nothing, Core.Compiler.MethodLookupResult}
    end
else
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::WrappedMethodTableView;
            limit::Int = -1,
        )::Union{Nothing, Core.Compiler.MethodMatchResult}
        return Core.Compiler.findall(sig, view.table; limit)::Union{Nothing, Core.Compiler.MethodMatchResult}
    end
end

@static if HAS_INTEGRATED_CACHE
    function Core.Compiler.findsup(
            @nospecialize(sig::Type),
            view::WrappedMethodTableView,
        )::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange}
        return Core.Compiler.findsup(sig, view.table)::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange}
    end
else
    function Core.Compiler.findsup(
            @nospecialize(sig::Type),
            view::WrappedMethodTableView,
        )::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange, Bool}
        return Core.Compiler.findsup(sig, view.table)::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange, Bool}
    end
end

method_tables(view::WrappedMethodTableView) = method_tables(view.table)
@inline Enzyme.has_method(@nospecialize(sig::Type), world::UInt, view::WrappedMethodTableView) =
    Enzyme.has_method(sig, world, view.table)
@inline Enzyme.lookup_world(
    @nospecialize(sig::Type),
    world::UInt,
    view::WrappedMethodTableView,
    min_world::Ref{UInt},
    max_world::Ref{UInt},
) = Enzyme.lookup_world(sig, world, view.table, min_world, max_world)

@static if isdefined(GPUCompiler, :method_table_view_world)
    GPUCompiler.method_table_view_world(view::WrappedMethodTableView) =
        GPUCompiler.method_table_view_world(view.table)
end
@static if isdefined(GPUCompiler, :overlay_tables)
    GPUCompiler.overlay_tables(view::WrappedMethodTableView) =
        GPUCompiler.overlay_tables(view.table)
end

struct EnzymeInterpreter{T} <: AbstractInterpreter
    @static if HAS_INTEGRATED_CACHE
        token::Any
    else
        code_cache::CodeCache
    end
    method_table::EnzymeMethodTableView

    # Cache of inference results for this particular interpreter
    local_cache::@static if isdefined(Core.Compiler, :InferenceCache)
        Core.Compiler.InferenceCache
    else
        Vector{InferenceResult}
    end
    # The world age we're working inside of
    world::UInt

    # Parameters for inference and optimization
    inf_params::InferenceParams
    opt_params::OptimizationParams

    forward_rules::Bool
    reverse_rules::Bool
    inactive_rules::Bool
    broadcast_rewrite::Bool

    # When false, leave the check for within_autodiff to the handler.
    within_autodiff_rewrite::Bool

    handler::T
end

# Spin locks: an interpreter is also built in `thunk`'s generator, which may not switch tasks,
# and derivatives can compile beside each other (see `Compiler.cached_compilation`). Both are
# held only for the bookkeeping below.
const SigCacheLock = Threads.SpinLock()
const InterpreterLock = Threads.SpinLock()
# The signatures of a function's methods that match an argument type, by function, argument type
# and world. The first two are looked up by identity: a `Dict` would hash a function of unknown
# type, and a package with a method of `hash` for functions of its own then made Julia discard
# all code that builds an interpreter. An equal argument type written at another place in the code can
# get an entry of its own.
const RuleSignatures = Dict{UInt, Base.IdSet{Type}}
const SigCache = IdDict{Any, IdDict{Any, RuleSignatures}}()

function get_rule_signatures(@nospecialize(f), @nospecialize(TT::Type), world::UInt)
    lock(SigCacheLock)
    try
        return cached_rule_signatures!(f, TT, world)
    finally
        unlock(SigCacheLock)
    end
end

# With `SigCacheLock` held.
function cached_rule_signatures!(@nospecialize(f), @nospecialize(TT::Type), world::UInt)
    by_type = get(SigCache, f, nothing)
    if by_type === nothing
        by_type = IdDict{Any, RuleSignatures}()
        SigCache[f] = by_type
    end
    by_world = get(by_type, TT, nothing)
    if by_world === nothing
        by_world = RuleSignatures()
        by_type[TT] = by_world
    end
    known = get(by_world, world, nothing)
    known === nothing || return known

    signatures = Base.IdSet{Type}()
    for rule in Base._methods(f, TT, -1, world)::Vector
        push!(signatures, (rule::Core.MethodMatch).method.sig)
    end
    by_world[world] = signatures
    return signatures
end

# Whether the rules an interpreter uses (`nothing`: it uses none of this kind) are other than
# those the results in its cache were made with (`nothing`: none were yet).
rules_changed(rules, last) = rules !== nothing && last !== nothing && !rule_sigs_equal(rules, last)

function rule_sigs_equal(a, b)
    if length(a) != length(b)
        return false
    end
    for v in a
        if v in b
            continue
        end
        return false
    end
    return true
end

# Before Julia 1.11: for each private inference cache, the rules (forward, reverse, inactive)
# its results were made with.
const LastRuleWorlds = IdDict{Any, Any}()

function EnzymeInterpreter(
        cache_or_token,
        mt::Union{Nothing, Core.MethodTable, Core.Compiler.MethodTableView},
        world::UInt,
        forward_rules::Bool,
        reverse_rules::Bool,
        inactive_rules::Bool,
        broadcast_rewrite::Bool = true,
        within_autodiff_rewrite::Bool = true,
        handler = nothing
    )
    @assert world <= Base.get_world_counter()

    parms = @static if VERSION >= v"1.12.0-DEV.1017"
        InferenceParams(; max_tuple_splat = 512)
    else
        InferenceParams(; unoptimize_throw_blocks = false, max_tuple_splat = 512)
    end

    @static if HAS_INTEGRATED_CACHE

    else
        fwdrules = if forward_rules
            get_rule_signatures(EnzymeRules.forward, Tuple{<:FwdConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, world)
        else
            nothing
        end

        revrules = if reverse_rules
            get_rule_signatures(EnzymeRules.augmented_primal, Tuple{<:RevConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, world)
        else
            nothing
        end

        inarules = if inactive_rules
            get_rule_signatures(EnzymeRules.inactive, Tuple{Vararg{Any}}, world)
        else
            nothing
        end

        cache_or_token = cache_or_token::CodeCache
        # The inference results in the cache were made with the rules of `last`: they are
        # of no use with other rules. Each cache has its own `last`: the forward and the
        # reverse mode caches both depend on the `inactive` rules, and emptying the one
        # that asks first must not make the other look current.
        invalid = Base.@lock InterpreterLock begin
            last = get(LastRuleWorlds, cache_or_token, (nothing, nothing, nothing))
            LastRuleWorlds[cache_or_token] = (
                fwdrules === nothing ? last[1] : fwdrules,
                revrules === nothing ? last[2] : revrules,
                inarules === nothing ? last[3] : inarules,
            )
            rules_changed(fwdrules, last[1]) || rules_changed(revrules, last[2]) || rules_changed(inarules, last[3])
        end
        if invalid
            # Julia's codegen lock guards this cache, as it does GPUCompiler's inference into
            # it. It is taken outside the spin lock above, which a holder of the codegen lock
            # may itself take.
            ccall(:jl_typeinf_lock_begin, Cvoid, ())
            try
                Base.empty!(cache_or_token)
            finally
                ccall(:jl_typeinf_lock_end, Cvoid, ())
            end
        end
    end

    # accept a method table view as is, e.g. from `GPUCompiler.method_table_view`, which a
    # back-end may use to stack several method tables
    if mt === nothing
        mt = Core.Compiler.InternalMethodTable(world)
    elseif mt isa Core.MethodTable
        mt = Core.Compiler.OverlayMethodTable(world, mt)
    end
    mt = EnzymeMethodTableView(mt)

    return EnzymeInterpreter(
        cache_or_token,
        mt,

        # Initially empty cache
        (
            @static if isdefined(Core.Compiler, :InferenceCache)
                Core.Compiler.InferenceCache()
            else
                Vector{InferenceResult}()
            end
        ),

        # world age counter
        world,

        # parameters for inference and optimization
        parms,
        OptimizationParams(; max_tuple_splat = 512),
        forward_rules::Bool,
        reverse_rules::Bool,
        inactive_rules::Bool,
        broadcast_rewrite::Bool,
        within_autodiff_rewrite::Bool,
        handler
    )
end

EnzymeInterpreter(
    cache_or_token,
    mt::Union{Nothing, Core.MethodTable, Core.Compiler.MethodTableView},
    world::UInt,
    mode::API.CDerivativeMode,
    inactive_rules::Bool,
    broadcast_rewrite::Bool = true,
    within_autodiff_rewrite::Bool = true,
    handler = nothing
) = EnzymeInterpreter(cache_or_token, mt, world, mode == API.DEM_ForwardMode, mode == API.DEM_ReverseModeCombined || mode == API.DEM_ReverseModePrimal || mode == API.DEM_ReverseModeGradient, inactive_rules, broadcast_rewrite, within_autodiff_rewrite, handler)

function EnzymeInterpreter(
        interp::EnzymeInterpreter;
        cache_or_token = (
            @static if HAS_INTEGRATED_CACHE
                interp.token
            else
                interp.code_cache
            end
        ),
        mt = interp.method_table,
        local_cache = interp.local_cache,
        world = interp.world,
        inf_params = interp.inf_params,
        opt_params = interp.opt_params,
        forward_rules = interp.forward_rules,
        reverse_rules = interp.reverse_rules,
        inactive_rules = interp.inactive_rules,
        broadcast_rewrite = interp.broadcast_rewrite,
        within_autodiff_rewrite = interp.within_autodiff_rewrite,
        handler = interp.handler
    )
    return EnzymeInterpreter(
        cache_or_token,
        EnzymeMethodTableView(mt),
        local_cache,
        world,
        inf_params,
        opt_params,
        forward_rules,
        reverse_rules,
        inactive_rules,
        broadcast_rewrite,
        within_autodiff_rewrite,
        handler
    )
end

# The interpreters that leave the calls with a rule alone.
const RuleInterpreter = Union{EnzymeInterpreter, KernelInterpreter}
has_rules(@nospecialize(interp::EnzymeInterpreter)) = interp.forward_rules || interp.reverse_rules
has_rules(@nospecialize(interp::KernelInterpreter)) = true

Core.Compiler.InferenceParams(@nospecialize(interp::EnzymeInterpreter)) = interp.inf_params
Core.Compiler.OptimizationParams(@nospecialize(interp::EnzymeInterpreter)) = interp.opt_params
get_inference_world(@nospecialize(interp::EnzymeInterpreter)) = interp.world
Core.Compiler.get_inference_cache(@nospecialize(interp::EnzymeInterpreter)) = interp.local_cache

@static if HAS_INTEGRATED_CACHE
    Core.Compiler.cache_owner(@nospecialize(interp::EnzymeInterpreter)) = interp.token
else
    Core.Compiler.code_cache(@nospecialize(interp::EnzymeInterpreter)) =
        WorldView(interp.code_cache, interp.world)
end

# GPUCompiler 2.30 and later cap the code in a `CodeCache` (Julia 1.10) at a world just below
# `typemax(UInt)`, so that package images do not save it as code of the host. Such code holds
# until something it depends on changes, like code valid up to `typemax(UInt)`, and Julia 1.10
# only treats a bound of exactly `typemax(UInt)` that way. It matters where Enzyme infers in
# the generator of `thunk` or `primal_return_type` (see `misses_present_world`): inference took
# whatever calls capped code for code that had already been replaced.
@static if isdefined(GPUCompiler, :MAX_WORLD)
    uncapped_world(world::UInt)::UInt = world >= GPUCompiler.MAX_WORLD ? typemax(UInt) : world
else
    uncapped_world(world::UInt)::UInt = world
end

@static if !HAS_INTEGRATED_CACHE
    # On Julia 1.10 replacing a method runs its callbacks before clearing its backedges.
    # Adding a more specific method clears the affected backedges *first*. GPUCompiler
    # then expires the callee but cannot reach its callers. A method table edge for the
    # lookup notifies the caller while its own backedges are still intact.
    function track_method_edges!(cache::CodeCache, caller::MethodInstance, edges::Vector{Any})
        caller.def isa Method || return
        it = Core.Compiler.BackedgeIterator(edges)
        next = Core.Compiler.iterate(it)
        while next !== nothing
            edge, i = next
            next = Core.Compiler.iterate(it, i)
            mi = edge.caller
            mi isa MethodInstance || continue # already a method table edge
            # A generator may depend on a method that inference never visits.
            @static if !Enzyme.Compiler.HAS_GPUCOMPILER_2
                # GPUCompiler 1 stops at methods with no entry. An empty one suffices.
                get!(Vector{Core.CodeInstance}, cache.dict, mi)
            end
            GPUCompiler.add_codecache_callback!(cache, mi)
            # A concrete method signature cannot be specialized further. An explicit
            # invoke of the declared signature also keeps selecting that method.
            if mi.def isa Method && (Base.isdispatchtuple(mi.def.sig) || edge.sig === mi.def.sig)
                continue
            end
            sig = edge.sig === nothing ? mi.specTypes : edge.sig
            mt = ccall(:jl_method_table_for, Any, (Any,), sig)
            mt isa Core.MethodTable && EnzymeRules.add_mt_backedge!(caller, mt, sig)
        end
        return nothing
    end
end

"""
    misses_present_world()

Whether Julia's inference, started here, would take code that is valid up to the present
world for code that has already been replaced.

Julia keeps code that holds in the newest world for every later one, and follows what it
depends on through backedges. It tells such code by comparing its bound with the world
counter, which reads `typemax(UInt)` inside a generator, and Enzyme infers the primal in the
generators of `thunk` and `primal_return_type`. A callee can be bounded at the present world,
as the code of a generated function is when its generator says so. Inference then stored no
backedges for anything that calls it, and redefining another callee left the derivative of
the old code in use.

Not while a package image is written: code that holds an address of this process is bounded
at the present world there to keep it, and what calls it, out of the image (see
`Compiler.thunk_codeinfo`).
"""
function misses_present_world()
    return Base.get_world_counter() == typemax(UInt) && ccall(:jl_generating_output, Cint, ()) == 0
end

@static if VERSION < v"1.12-"
    # The bound of code that holds in the present world, as inference outside a generator
    # would widen it.
    function widened_world(bound::UInt)::UInt
        bound = uncapped_world(bound)
        if bound != typemax(UInt) && misses_present_world()
            present = Core.Intrinsics.atomic_pointerref(cglobal(:jl_world_counter, UInt), :acquire)
            bound >= present && return typemax(UInt)
        end
        return bound
    end

    # The last step before inference stores the backedges of `me` and caches its result, with
    # the worlds of its callees taken into account and without a constant that a rule replaces.
    function Core.Compiler.finish(me::Core.Compiler.InferenceState, interp::EnzymeInterpreter)
        worlds = me.valid_worlds
        me.valid_worlds = Core.Compiler.WorldRange(worlds.min_world, widened_world(worlds.max_world))
        preserve_rule_result!(me, interp)
        result = @invoke Core.Compiler.finish(
            me::Core.Compiler.InferenceState, interp::Core.Compiler.AbstractInterpreter,
        )
        @static if !HAS_INTEGRATED_CACHE
            # finish combines statement and generator dependencies in the first slot.
            if me.valid_worlds.max_world >= Base.get_world_counter()
                track_method_edges!(interp.code_cache, me.linfo, me.stmt_edges[1])
            end
        end
        return result
    end

    # What a call with constant arguments resolved to depends on more than the callee's own
    # code does. The edges are stored where the interpretation ends, so store them here when
    # only the bound kept Julia from doing so.
    function Core.Compiler.ir_abstract_constant_propagation(
            interp::EnzymeInterpreter, irsv::Core.Compiler.IRInterpretationState,
        )
        result = @invoke Core.Compiler.ir_abstract_constant_propagation(
            interp::Core.Compiler.AbstractInterpreter, irsv::Core.Compiler.IRInterpretationState,
        )
        bound = irsv.valid_worlds.max_world
        current = Base.get_world_counter()
        if current <= widened_world(bound)
            caller = Core.Compiler.frame_instance(irsv)
            @static if !HAS_INTEGRATED_CACHE
                track_method_edges!(interp.code_cache, caller, irsv.edges)
            end
            if bound < current
                Core.Compiler.store_backedges(caller, irsv.edges)
            end
        end
        return result
    end
end

# Even a noinline call can disappear if Julia uses the constant calling convention.
# A rule can give a constant floating-point result a nonzero derivative. Keep the
# result type, but withhold the value before inference caches it and tells callers.
function preserve_rule_result!(frame::InferenceState, @nospecialize(interp::RuleInterpreter))
    has_rules(interp) || return
    rt = frame.bestguess
    rt isa Core.Const && rt.val isa AbstractFloat || return
    kind = enzyme_call_kind(interp, simplify_kw(frame.linfo.specTypes))
    if kind === :frule || kind === :rrule
        frame.bestguess = Core.Compiler.widenconst(rt)
    end
    return nothing
end

# Before Julia 1.12 the method of `Core.Compiler.finish` above does this.
@static if !isdefined(Core.Compiler, :finishinfer!)
    function Core.Compiler.finish(me::Core.Compiler.InferenceState, interp::KernelInterpreter)
        preserve_rule_result!(me, interp)
        return @invoke Core.Compiler.finish(
            me::Core.Compiler.InferenceState, interp::GPUCompiler.GPUInterpreter,
        )
    end
elseif hasmethod(Core.Compiler.finishinfer!, Tuple{InferenceState, AbstractInterpreter, Int})
    function Core.Compiler.finishinfer!(frame::InferenceState, interp::EnzymeInterpreter, cycleid::Int)
        preserve_rule_result!(frame, interp)
        return @invoke Core.Compiler.finishinfer!(frame, interp::AbstractInterpreter, cycleid)
    end
    function Core.Compiler.finishinfer!(frame::InferenceState, interp::KernelInterpreter, cycleid::Int)
        preserve_rule_result!(frame, interp)
        return @invoke Core.Compiler.finishinfer!(frame, interp::GPUCompiler.GPUInterpreter, cycleid)
    end
else
    function Core.Compiler.finishinfer!(
            frame::InferenceState, interp::EnzymeInterpreter, cycleid::Int,
            opt_cache::Core.Compiler.IdDict{MethodInstance, Core.CodeInstance},
        )
        preserve_rule_result!(frame, interp)
        return @invoke Core.Compiler.finishinfer!(frame, interp::AbstractInterpreter, cycleid, opt_cache)
    end
    function Core.Compiler.finishinfer!(
            frame::InferenceState, interp::KernelInterpreter, cycleid::Int,
            opt_cache::Core.Compiler.IdDict{MethodInstance, Core.CodeInstance},
        )
        preserve_rule_result!(frame, interp)
        return @invoke Core.Compiler.finishinfer!(frame, interp::GPUCompiler.GPUInterpreter, cycleid, opt_cache)
    end
end

# No need to do any locking since we're not putting our results into the runtime cache
Core.Compiler.lock_mi_inference(@nospecialize(::EnzymeInterpreter), ::MethodInstance) = nothing
Core.Compiler.unlock_mi_inference(@nospecialize(::EnzymeInterpreter), ::MethodInstance) = nothing

Core.Compiler.may_optimize(@nospecialize(::EnzymeInterpreter)) = true
Core.Compiler.may_compress(@nospecialize(::EnzymeInterpreter)) = true
# Before Julia 1.12.0-DEV.1823, codegen looks up callees in our cache itself and
# re-infers discarded ones with NativeInterpreter (bypassing our interpreter).
# From 1.12.0-DEV.1823 onward, GPUCompiler/CompilerCaching recovers discarded
# non-inlineable sources by re-inferring them at top level with our interpreter,
# which avoids retaining cycle-limited inference trees (e.g. nested `_foldl_impl`).
Core.Compiler.may_discard_trees(@nospecialize(::EnzymeInterpreter)) = VERSION >= v"1.12.0-DEV.1823"
if isdefined(Core.Compiler, :verbose_stmt_inf)
    Core.Compiler.verbose_stmt_info(@nospecialize(::EnzymeInterpreter)) = false
end

Core.Compiler.method_table(@nospecialize(interp::EnzymeInterpreter)) = interp.method_table

function Core.Compiler.edge_matches_sv(
        interp::EnzymeInterpreter,
        frame::Core.Compiler.AbsIntState,
        method::Method,
        @nospecialize(sig),
        sparams::Core.SimpleVector,
        hardlimit::Bool,
        sv::Core.Compiler.AbsIntState,
    )
    matches = @invoke Core.Compiler.edge_matches_sv(
        interp::AbstractInterpreter,
        frame::Core.Compiler.AbsIntState,
        method::Method,
        sig::Any,
        sparams::Core.SimpleVector,
        hardlimit::Bool,
        sv::Core.Compiler.AbsIntState,
    )
    if matches && !hardlimit && !isdefined(method, :recursion_relation)
        previous = Core.Compiler.frame_instance(frame).specTypes
        # A higher-order method can recur for a different callable, e.g.
        # nested promote_op queries for an outer cell and its inner step.
        # Compare nominal types in fixed slots only: there are finitely many
        # in a world, even when type parameters or vararg lengths grow.
        args = Base.unwrap_unionall(sig).parameters::Core.SimpleVector
        prev = Base.unwrap_unionall(previous).parameters::Core.SimpleVector
        nfixed = min(method.nargs - method.isva, length(args), length(prev))
        for i in 2:nfixed
            a, b = args[i], prev[i]
            if a isa DataType && b isa DataType && a.name !== b.name && isconcretetype(a) && isconcretetype(b)
                return false
            end
        end
        @static if VERSION < v"1.11-"
            # Mutual recursion is normally limited against the unspecialized
            # method signature. This loses unchanged keyword argument types in
            # sum(sum, arrays), even as the array element type becomes simpler.
            # Compare with the earlier specialization, but use the current
            # caller as the source of types, as in Julia 1.12. A wrapper can
            # forward a different callable to the same generated method. Its
            # type is already in the caller, even if it wasn't in the earlier
            # call. The limiter still checks for growth along the edge.
            bounded = Core.Compiler.limit_type_size(
                sig, previous, Core.Compiler.frame_instance(sv).specTypes,
                InferenceParams(interp).tuple_complexity_limit_depth, length(prev),
            )
            bounded === sig && return false
        end
    end
    return matches
end

# Set in the task-local storage of a task while an `EnzymeInterpreter` infers on it. A
# generated `thunk` inferred there compiles its derivative in place instead of on its
# first call (see `Compiler.compiles_lazily`).
const IN_ENZYME_INFERENCE = :__enzyme_in_inference__

in_enzyme_inference() = get(task_local_storage(), IN_ENZYME_INFERENCE, false)::Bool

function Core.Compiler.typeinf(interp::EnzymeInterpreter, frame::InferenceState)
    tls = task_local_storage()
    outer = get(tls, IN_ENZYME_INFERENCE, false)::Bool
    tls[IN_ENZYME_INFERENCE] = true
    try
        @static if VERSION >= v"1.12-"
            misses_present_world() && return infer_in_present_world(interp, frame)
        end
        return infer_frame(interp, frame)
    finally
        tls[IN_ENZYME_INFERENCE] = outer
    end
end

@noinline function infer_frame(interp::EnzymeInterpreter, frame::InferenceState)
    return @invoke Core.Compiler.typeinf(interp::AbstractInterpreter, frame::InferenceState)
end

@static if VERSION >= v"1.12-"
    # Julia starts its own inference this way, also inside a generator: the call leaves the
    # generator until it returns, so the world counter reads the present world. It also enters
    # the compiler's world, which knows no `EnzymeInterpreter`, so go back to this one.
    function infer_in_present_world(interp::EnzymeInterpreter, frame::InferenceState)
        args = Any[Core._call_in_world, Base.tls_world_age(), infer_frame, interp, frame]
        return ccall(:jl_call_in_typeinf_world, Any, (Ptr{Any}, Cint), args, length(args))
    end
end

@static if !HAS_INTEGRATED_CACHE
    # Julia 1.10 reports every result of inference as newly inferred, whichever cache it went
    # to, and what is reported is what a package image holds: it would give a method of another
    # package the `CodeInstance` of this interpreter as its native code, in the image and in
    # every session that loads it. That code is not for Julia's JIT (see
    # `Compiler.invoke_codegen!`), and the code of a nested derivative holds the address of the
    # inner one. A world bound on it does not help: `cache_result!` widens a bound at the
    # current world to every later world.
    function Core.Compiler.cache_result!(interp::EnzymeInterpreter, result::InferenceResult)
        tracking = Core.Compiler.track_newly_inferred.x
        Core.Compiler.track_newly_inferred.x = false
        try
            return @invoke Core.Compiler.cache_result!(interp::AbstractInterpreter, result::InferenceResult)
        finally
            Core.Compiler.track_newly_inferred.x = tracking
        end
    end
end

@static if isdefined(Core.Compiler, :handle_task_call!)
    # On Julia 1.14, the inliner can add a third argument to a `Core._task` call: the
    # `CodeInstance` that the task invokes. The owner of that `CodeInstance` is the Enzyme
    # cache. Enzyme does not add its code to the JIT of Julia, thus the runtime cannot invoke
    # it, and the task fails with `Failed to invoke or compile external codeinst`.
    # Do not add the argument. The task then calls its function by dynamic dispatch.
    Core.Compiler.handle_task_call!(
        ::Core.Compiler.IRCode,
        ::Int,
        ::Expr,
        ::Core.Compiler.TaskCallInfo,
        ::Core.Compiler.InliningState{<:EnzymeInterpreter},
    ) = nothing
end

function is_alwaysinline_func(@nospecialize(TT))::Bool
    isa(TT, DataType) || return false
    @static if VERSION ≥ v"1.11-"
        if !isempty(TT.parameters) && TT.parameters[1] === typeof(Core.memoryref)
            return true
        end
    end
    return false
end

function is_primitive_func(@nospecialize(TT))::Bool
    isa(TT, DataType) || return false
    ft = TT.parameters[1]
    if ft == typeof(Enzyme.pmap)
        return true
    end
    match = Enzyme.Compiler.find_math_method(ft, TT.parameters[2:end])[1]
    if match !== nothing
        return true
    end

    # FIXME(@wsmoses): For which types should we not inline?
    if ft === typeof(Base.wait) ||
            ft === typeof(Base._wait) ||
            ft === typeof(Base.enq_work) ||
            ft === typeof(Base.Threads.threadid) ||
            ft == typeof(Base.Threads.nthreads) ||
            ft === typeof(Base.Threads.threading_run)
        return true
    end

    if ft isa DataType && ft.name.name == Symbol("#do_ccall") && string(ft.name.module) == "FunctionWrappers"
        return true
    end

    return false
end

function isKWCallSignature(@nospecialize(TT))::Bool
    return TT <: Tuple{typeof(Core.kwcall), Any, Any, Vararg}
end

function simplify_kw(@nospecialize(specTypes))
    if isKWCallSignature(specTypes)
        return Base.tuple_type_tail(Base.tuple_type_tail(specTypes))
    else
        return specTypes
    end
end

include("tfunc.jl")

import Core.Compiler: CallInfo

# A reverse rule can need concrete arguments even when the primal requests
# @nospecialize, as deepcopy does. In that case only reuse an inferred
# signature for isbits arguments, which carry no GC roots.
function can_reuse_inferred_invoke(mi::MethodInstance, @nospecialize(info::CallInfo))
    mi.def isa Method && Base.isdispatchtuple(mi.specTypes) || return false
    if (mi.def::Method).nospecialize != 0
        info isa NoInlineCallInfo && info.kind === :rrule && isbitstype(mi.specTypes) || return false
    end
    return Core.Compiler.validate_sparams(mi.sparam_vals)
end

@static if VERSION >= v"1.12-"
    # Julia can widen an argument (e.g. typeof(transpose) to Function) when
    # a call does not inline. If that target has no code in this interpreter's
    # cache, the invoke becomes dynamic even when the exact callee is available.
    function Core.Compiler.compileable_specialization(
            code::Core.CodeInstance, effects::Core.Compiler.Effects,
            et::Core.Compiler.InliningEdgeTracker, @nospecialize(info::CallInfo),
            state::Core.Compiler.InliningState{<:RuleInterpreter},
        )
        CC = Core.Compiler
        result = @invoke CC.compileable_specialization(
            code::Union{Core.CodeInstance, MethodInstance}, effects::CC.Effects,
            et::CC.InliningEdgeTracker, info::CallInfo, state::CC.InliningState,
        )
        if result isa CC.InvokeCase && result.invoke isa MethodInstance
            mi = code.def
            if mi isa MethodInstance && mi !== result.invoke && can_reuse_inferred_invoke(mi, info)
                cached = get(CC.code_cache(state), mi, nothing)
                if cached isa Core.CodeInstance
                    CC.add_inlining_edge!(et, cached)
                    return CC.InvokeCase(cached, effects, info)
                end
            end
        end
        return result
    end
elseif VERSION < v"1.11-"
    # The same widening on Julia 1.10. Its `compileable_specialization` takes
    # no inlining state, so the interpreter cannot overload it. Instead, the
    # three callers that hold the state and return its `InvokeCase` are
    # overloaded: each keeps the inferred MethodInstance as the invoke target
    # when this interpreter's cache holds its code. That MethodInstance is the
    # one `compileable_specialization` already recorded as the backedge.
    # (`handle_modifyfield!_call!`, the fourth caller, keeps Julia's target.)
    function keep_inferred_invoke(
            case, mi::MethodInstance, state::Core.Compiler.InliningState{<:RuleInterpreter},
        )
        CC = Core.Compiler
        if case isa CC.InvokeCase && case.invoke !== mi && can_reuse_inferred_invoke(mi, case.info)
            # On Julia 1.10, `Core.Compiler.get` is not `Base.get`.
            cached = CC.get(CC.code_cache(state), mi, nothing)
            if cached isa Core.CodeInstance && cached.inferred !== nothing
                return CC.InvokeCase(mi, case.effects, case.info)
            end
        end
        return case
    end

    function Core.Compiler.resolve_todo(
            mi::MethodInstance, result::Union{Core.MethodMatch, Core.Compiler.InferenceResult},
            argtypes::Vector{Any}, @nospecialize(info::CallInfo), flag::UInt8,
            state::Core.Compiler.InliningState{<:RuleInterpreter};
            invokesig::Union{Nothing, Vector{Any}} = nothing,
        )
        CC = Core.Compiler
        case = @invoke CC.resolve_todo(
            mi::MethodInstance, result::Union{Core.MethodMatch, CC.InferenceResult},
            argtypes::Vector{Any}, info::CallInfo, flag::UInt8, state::CC.InliningState;
            invokesig,
        )
        return keep_inferred_invoke(case, mi, state)
    end

    function Core.Compiler.semiconcrete_result_item(
            result::Core.Compiler.SemiConcreteResult, @nospecialize(info::CallInfo), flag::UInt8,
            state::Core.Compiler.InliningState{<:RuleInterpreter},
        )
        CC = Core.Compiler
        case = @invoke CC.semiconcrete_result_item(
            result::CC.SemiConcreteResult, info::CallInfo, flag::UInt8, state::CC.InliningState,
        )
        return keep_inferred_invoke(case, result.mi, state)
    end

    function Core.Compiler.concrete_result_item(
            result::Core.Compiler.ConcreteResult, @nospecialize(info::CallInfo),
            state::Core.Compiler.InliningState{<:RuleInterpreter};
            invokesig::Union{Nothing, Vector{Any}} = nothing,
        )
        CC = Core.Compiler
        case = @invoke CC.concrete_result_item(
            result::CC.ConcreteResult, info::CallInfo, state::CC.InliningState; invokesig,
        )
        return keep_inferred_invoke(case, result.mi, state)
    end
end

struct NoInlineCallInfo <: CallInfo
    info::CallInfo # wrapped call
    tt::Any # ::Type
    kind::Symbol
    # Since Julia 1.14, the inliner reads the field `edge` of the call info of a
    # `Core.invoke` call, as `InvokeCallInfo` has it. `abstract_call_known` gives this
    # call info to an `invoke(f, ci, args...)` that it analyzes as `f(args...)`. `nothing`
    # tells the inliner that the call has no CodeInstance that it must keep.
    edge::Nothing
    NoInlineCallInfo(@nospecialize(info::CallInfo), @nospecialize(tt), kind::Symbol) =
        new(info, tt, kind, nothing)
end
Core.Compiler.nsplit_impl(info::NoInlineCallInfo) = Core.Compiler.nsplit(info.info)
Core.Compiler.getsplit_impl(info::NoInlineCallInfo, idx::Int) =
    Core.Compiler.getsplit(info.info, idx)
Core.Compiler.getresult_impl(info::NoInlineCallInfo, idx::Int) =
    Core.Compiler.getresult(info.info, idx)
if VERSION >= v"1.12.0-DEV.1531"
    Core.Compiler.add_edges_impl(edges::Vector{Any}, info::NoInlineCallInfo) =
        Core.Compiler.add_edges!(edges, info.info)
end

# Info of a call that Enzyme infers as a call of `callee` instead of the function that the
# statement names (see `infer_replacement`). Inference cannot change the statement. The
# inliner can, so it names `callee` there first (see `handle_call!` below).
struct ReplacedCallInfo <: CallInfo
    info::CallInfo # the call of `callee`
    callee::Any
    edge::Nothing # as in `NoInlineCallInfo`
    ReplacedCallInfo(@nospecialize(info::CallInfo), @nospecialize(callee)) =
        new(info, callee, nothing)
end
Core.Compiler.nsplit_impl(info::ReplacedCallInfo) = Core.Compiler.nsplit(info.info)
Core.Compiler.getsplit_impl(info::ReplacedCallInfo, idx::Int) =
    Core.Compiler.getsplit(info.info, idx)
Core.Compiler.getresult_impl(info::ReplacedCallInfo, idx::Int) =
    Core.Compiler.getresult(info.info, idx)
if VERSION >= v"1.12.0-DEV.1531"
    Core.Compiler.add_edges_impl(edges::Vector{Any}, info::ReplacedCallInfo) =
        Core.Compiler.add_edges!(edges, info.info)
end

# Name the inferred callee in the statement before the inliner resolves the call. An inlined
# body does not use the callee, but every other outcome does: an `:invoke` passes it as the
# first argument, and Julia 1.13 refuses one of another type than the target's at run time
# ("Argument type mismatch in Expr(:invoke)"). A union split tests its type to select the
# branch. `state` is restricted to this interpreter so that the method does not invalidate
# the inliner of Julia itself.
function Core.Compiler.handle_call!(
        todo::Vector{Pair{Int, Any}}, ir::Core.Compiler.IRCode, idx::Int, stmt::Expr,
        info::ReplacedCallInfo, flag::typeof(Core.Compiler.IR_FLAG_NOINLINE),
        sig::Core.Compiler.Signature, state::Core.Compiler.InliningState{<:EnzymeInterpreter},
    )
    callee = info.callee
    stmt.args[1] = QuoteNode(callee)
    argtypes = copy(sig.argtypes)
    argtypes[1] = Core.Const(callee)
    replaced = Core.Compiler.Signature(callee, Core.Const(callee), argtypes)
    return Core.Compiler.handle_call!(todo, ir, idx, stmt, info.info, flag, replaced, state)
end


import .EnzymeRules: FwdConfig, RevConfig, Annotation
using Core.Compiler: ArgInfo, StmtInfo, AbsIntState

"""
    enzyme_call_kind(interp, specTypes) -> Union{Nothing, Symbol}

Say how Enzyme handles a call of the signature `specTypes`, or `nothing` when
it handles it like any other call:

- `:primitive`: Enzyme differentiates the call itself (`is_primitive_func`).
- `:inactive`, `:frule`, `:rrule`: the signature has a rule of that kind, and
  `interp` has that kind of rule enabled.

Always-inlined functions (`is_alwaysinline_func`) return `nothing` here so they
are never wrapped in `NoInlineCallInfo`; their inlining is ensured at the
callee's cost-model / optimization step so the tree is retained under
`may_discard_trees`.

Every place that decides whether a call needs Enzyme's handling asks this, so
that a call reaches the pipeline the same way whichever path inference took to
it: `FutureCallinfoByType` for an ordinary call, and `invoked_ci_needs_rule`
for `invoke(f, ci, args...)`.
"""
function enzyme_call_kind(@nospecialize(interp::EnzymeInterpreter), @nospecialize(specTypes))::Union{Nothing, Symbol}
    is_primitive_func(specTypes) && return :primitive
    is_alwaysinline_func(specTypes) && return nothing
    method_table = Core.Compiler.method_table(interp)
    if interp.inactive_rules && cached_is_inactive(specTypes, interp.world, method_table)
        return :inactive
    elseif interp.forward_rules && cached_has_frule(specTypes, interp.world, method_table)
        return :frule
    elseif interp.reverse_rules && cached_has_rrule(specTypes, interp.world, method_table)
        return :rrule
    end
    return nothing
end

# In a kernel only the rules matter: the back-end has its own versions of the functions that Enzyme
# differentiates itself, such as `sin`, and finds them after they are inlined.
function enzyme_call_kind(@nospecialize(interp::KernelInterpreter), @nospecialize(specTypes))::Union{Nothing, Symbol}
    view = interp.method_table_view
    cached_is_inactive(specTypes, interp.world, view) && return :inactive
    if view.forward
        cached_has_frule(specTypes, interp.world, view) && return :frule
    else
        cached_has_rrule(specTypes, interp.world, view) && return :rrule
    end
    return nothing
end

# Julia 1.14 (JuliaLang/julia commit 62ca97f6) adds a `vtypes` argument after
# `si` (or after `atype`) to `abstract_call`, `abstract_call_known` and
# `abstract_call_gf_by_type`. An override with the old signature is not called.
const HAS_CALL_VTYPES = hasmethod(
    Core.Compiler.abstract_call_known,
    Tuple{AbstractInterpreter, Any, ArgInfo, StmtInfo, Nothing, AbsIntState, Int},
)

@inline function invoke_abstract_call_known(
        interp::AbstractInterpreter, @nospecialize(f), arginfo::ArgInfo, si::StmtInfo,
        @nospecialize(vtypes), sv::AbsIntState, max_methods::Int
    )
    @static if HAS_CALL_VTYPES
        return Base.@invoke Core.Compiler.abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            vtypes::Union{Core.Compiler.VarTable, Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
    else
        return Base.@invoke Core.Compiler.abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            sv::AbsIntState,
            max_methods::Int,
        )
    end
end

@inline function call_abstract_call(
        interp::AbstractInterpreter, arginfo::ArgInfo, si::StmtInfo,
        @nospecialize(vtypes), sv::AbsIntState, max_methods::Int = typemin(Int)
    )
    @static if HAS_CALL_VTYPES
        return Core.Compiler.abstract_call(interp, arginfo, si, vtypes, sv, max_methods)
    else
        return Core.Compiler.abstract_call(interp, arginfo, si, sv, max_methods)
    end
end

# Records in the info of an inferred call which function replaced the callee.
struct ReplacedCallee
    callee::Any
end

function (replaced::ReplacedCallee)(ret::Core.Compiler.CallMeta, @nospecialize(interp::AbstractInterpreter), sv::AbsIntState)
    ret.info isa Core.Compiler.NoCallInfo && return ret
    info = ReplacedCallInfo(ret.info, replaced.callee)
    @static if hasfield(Core.Compiler.CallMeta, :refinements)
        return Core.Compiler.CallMeta(ret.rt, ret.exct, ret.effects, info, ret.refinements)
    elseif VERSION >= v"1.11-"
        return Core.Compiler.CallMeta(ret.rt, ret.exct, ret.effects, info)
    else
        return Core.Compiler.CallMeta(ret.rt, ret.effects, info)
    end
end

# Infer the call `arginfo` as a call of the singleton `callee` with the same arguments.
function infer_replacement(
        interp::AbstractInterpreter, @nospecialize(callee), arginfo::ArgInfo, si::StmtInfo,
        @nospecialize(vtypes), sv::AbsIntState, max_methods::Int
    )
    (; fargs, argtypes) = arginfo
    arginfo2 = ArgInfo(
        fargs === nothing ? nothing : Any[QuoteNode(callee), fargs[2:end]...],
        Any[Core.Const(callee), argtypes[2:end]...],
    )
    ret = invoke_abstract_call_known(interp, callee, arginfo2, si, vtypes, sv, max_methods)
    @static if isdefined(Core.Compiler, :Future) # if stackless inference
        return Core.Compiler.Future{Core.Compiler.CallMeta}(ReplacedCallee(callee), ret, interp, sv)
    else
        return ReplacedCallee(callee)(ret, interp, sv)
    end
end

struct FutureCallinfoByType
    atype::Any
end

@inline function (closure::FutureCallinfoByType)(ret::Core.Compiler.CallMeta, @nospecialize(interp::AbstractInterpreter), sv::AbsIntState)
    atype = closure.atype
    callinfo = ret.info

    kind = enzyme_call_kind(interp, simplify_kw(atype))
    if kind !== nothing
        callinfo = NoInlineCallInfo(callinfo, atype, kind)
    end
    @static if VERSION ≥ v"1.11-"
        return Core.Compiler.CallMeta(ret.rt, ret.exct, ret.effects, callinfo)
    else
        return Core.Compiler.CallMeta(ret.rt, ret.effects, callinfo)
    end
end

@static if HAS_CALL_VTYPES
    function Core.Compiler.abstract_call_gf_by_type(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            @nospecialize(atype),
            @nospecialize(vtypes::Union{Core.Compiler.VarTable, Nothing}),
            sv::AbsIntState,
            max_methods::Int,
        )
        request_product_inlining!(interp, atype, sv)
        ret = @invoke Core.Compiler.abstract_call_gf_by_type(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            atype::Any,
            vtypes::Union{Core.Compiler.VarTable, Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    end

    function Core.Compiler.abstract_call_gf_by_type(
            @nospecialize(interp::KernelInterpreter),
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            @nospecialize(atype),
            @nospecialize(vtypes::Union{Core.Compiler.VarTable, Nothing}),
            sv::AbsIntState,
            max_methods::Int,
        )
        ret = @invoke Core.Compiler.abstract_call_gf_by_type(
            interp::GPUCompiler.GPUInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            atype::Any,
            vtypes::Union{Core.Compiler.VarTable, Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    end
end

function Core.Compiler.abstract_call_gf_by_type(
        @nospecialize(interp::KernelInterpreter),
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(atype),
        sv::AbsIntState,
        max_methods::Int,
    )
    ret = @invoke Core.Compiler.abstract_call_gf_by_type(
        interp::GPUCompiler.GPUInterpreter,
        f::Any,
        arginfo::ArgInfo,
        si::StmtInfo,
        atype::Any,
        sv::AbsIntState,
        max_methods::Int,
    )
    @static if isdefined(Core.Compiler, :Future) # if stackless inference
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    else
        return FutureCallinfoByType(atype)(ret, interp, sv)
    end
end

function Core.Compiler.abstract_call_gf_by_type(
        @nospecialize(interp::EnzymeInterpreter),
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(atype),
        sv::AbsIntState,
        max_methods::Int,
    )
    request_product_inlining!(interp, atype, sv)
    ret = @invoke Core.Compiler.abstract_call_gf_by_type(
        interp::AbstractInterpreter,
        f::Any,
        arginfo::ArgInfo,
        si::StmtInfo,
        atype::Any,
        sv::AbsIntState,
        max_methods::Int,
    )

    if isdefined(Core.Compiler, :Future) # if stackless inference
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    end

    return FutureCallinfoByType(atype)(ret, interp, sv)
end


# Say if the compiler both understands `invoke(f, ci::CodeInstance, args...)` during
# inference (`InvokeCICallInfo`, Julia 1.12+) and lowers it to a direct `:invoke`
# (Julia 1.13+). The 1.12 inliner lowers only `Core.invoke` calls with an
# `InvokeCallInfo`, so there such calls stay runtime `invoke` calls.
const HAS_INVOKE_CI_LOWERING = VERSION >= v"1.13-"

@static if HAS_INVOKE_CI_LOWERING
    """
        invoked_ci_needs_rule(interp, ci::CodeInstance)::Bool

    Say if the signature `invoke(f, ci, args...)` targets needs Enzyme's own call
    handling: it is a primitive, or it has an inactive, forward or reverse rule
    under `interp` (see `enzyme_call_kind`). An always-inlined signature does
    not: the inliner gives it a body like any other call.
    """
    function invoked_ci_needs_rule(@nospecialize(interp::EnzymeInterpreter), ci::Core.CodeInstance)::Bool
        CC = Core.Compiler
        abi = @static if isdefined(Core.Compiler, :get_ci_abi)
            CC.get_ci_abi(ci)
        else
            CC.get_ci_mi(ci).specTypes
        end
        return enzyme_call_kind(interp, simplify_kw(abi)) !== nothing
    end
end

@static if VERSION >= v"1.11-"
    function force_inlineable(
            mi::MethodInstance,
            declared_inline::Bool,
            declared_noinline::Bool,
            @nospecialize(rt),
        )
        declared_noinline && return false
        isa(mi.def, Method) || return false
        sig = Base.unwrap_unionall(mi.specTypes)
        (isa(sig, DataType) && sig.name === Tuple.name) || return false
        is_alwaysinline_func(simplify_kw(sig)) || return false
        (declared_inline || rt !== Union{}) || return false
        return true
    end

    @static if isdefined(Core.Compiler, :compute_inlining_cost)
        # Julia 1.13+: mark `is_alwaysinline_func` callees cheap during cost
        # calculation so their IR is retained under `may_discard_trees` and
        # inlined normally (preserving call-site guards and const-prop).
        function Core.Compiler.inline_cost_model(
                @nospecialize(interp::EnzymeInterpreter),
                result::Core.Compiler.InferenceResult,
                inline_flag::UInt8,
                ir::Core.Compiler.IRCode,
            )
            if force_inlineable(
                    result.linfo,
                    inline_flag === Core.Compiler.SRC_FLAG_DECLARED_INLINE,
                    inline_flag === Core.Compiler.SRC_FLAG_DECLARED_NOINLINE,
                    Core.Compiler.widenslotwrapper(result.result),
                )
                return Core.Compiler.MIN_INLINE_COST
            end
            return @invoke Core.Compiler.inline_cost_model(
                interp::AbstractInterpreter,
                result::Core.Compiler.InferenceResult,
                inline_flag::UInt8,
                ir::Core.Compiler.IRCode,
            )
        end
    else
        # Julia 1.11-1.12: mark `is_alwaysinline_func` callees inlineable at
        # optimization finish so `maybe_compress_codeinfo` retains their IR
        # under `may_discard_trees` and the inliner inlines them normally.
        function Core.Compiler.finish(
                @nospecialize(interp::EnzymeInterpreter),
                opt::Core.Compiler.OptimizationState,
                ir::Core.Compiler.IRCode,
                caller::Core.Compiler.InferenceResult,
            )
            ret = @invoke Core.Compiler.finish(
                interp::AbstractInterpreter,
                opt::Core.Compiler.OptimizationState,
                ir::Core.Compiler.IRCode,
                caller::Core.Compiler.InferenceResult,
            )
            src = opt.src
            if src isa Core.CodeInfo && force_inlineable(
                    opt.linfo,
                    Core.Compiler.is_declared_inline(src),
                    Core.Compiler.is_declared_noinline(src),
                    Core.Compiler.widenslotwrapper(caller.result),
                )
                Core.Compiler.set_inlineable!(src, true)
            end
            return ret
        end
    end
end

let # overload `inlining_policy`
    @static if VERSION ≥ v"1.11.0-DEV.879"
        sigs_ex = :(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(src),
            @nospecialize(info::Core.Compiler.CallInfo),
            stmt_flag::UInt32,
        )
        args_ex = :(
            interp::AbstractInterpreter,
            src::Any,
            info::Core.Compiler.CallInfo,
            stmt_flag::UInt32,
        )
    else
        sigs_ex = :(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(src),
            @nospecialize(info::Core.Compiler.CallInfo),
            stmt_flag::UInt8,
            mi::MethodInstance,
            argtypes::Vector{Any},
        )
        args_ex = :(
            interp::AbstractInterpreter,
            src::Any,
            info::Core.Compiler.CallInfo,
            stmt_flag::UInt8,
            mi::MethodInstance,
            argtypes::Vector{Any},
        )
    end
    kernel_sigs_ex = Expr(:tuple, :(@nospecialize(interp::KernelInterpreter)), sigs_ex.args[2:end]...)
    kernel_args_ex = Expr(:tuple, :(interp::GPUCompiler.GPUInterpreter), args_ex.args[2:end]...)
    @static if isdefined(Core.Compiler, :inlining_policy)
        @eval function Core.Compiler.inlining_policy($(sigs_ex.args...))
            if info isa NoInlineCallInfo
                if info.kind === :primitive
                    @safe_debug "Blocking inlining for primitive func" info.tt
                elseif info.kind === :inactive
                    @safe_debug "Blocking inlining due to inactive rule" info.tt
                elseif info.kind === :frule
                    @safe_debug "Blocking inlining due to frule" info.tt
                else
                    @assert info.kind === :rrule
                    @safe_debug "Blocking inlining due to rrule" info.tt
                end
                return nothing
            end
            return @invoke Core.Compiler.inlining_policy($(args_ex.args...))
        end
        @eval function Core.Compiler.inlining_policy($(kernel_sigs_ex.args...))
            info isa NoInlineCallInfo && return nothing
            return @invoke Core.Compiler.inlining_policy($(kernel_args_ex.args...))
        end
    else
        @eval function Core.Compiler.src_inlining_policy($(sigs_ex.args...))
            if info isa NoInlineCallInfo
                if info.kind === :primitive
                    @safe_debug "Blocking inlining for primitive func" info.tt
                elseif info.kind === :inactive
                    @safe_debug "Blocking inlining due to inactive rule" info.tt
                elseif info.kind === :frule
                    @safe_debug "Blocking inlining due to frule" info.tt
                else
                    @assert info.kind === :rrule
                    @safe_debug "Blocking inlining due to rrule" info.tt
                end

                return false
            end
            return @invoke Core.Compiler.src_inlining_policy($(args_ex.args...))
        end
        @eval function Core.Compiler.src_inlining_policy($(kernel_sigs_ex.args...))
            info isa NoInlineCallInfo && return false
            return @invoke Core.Compiler.src_inlining_policy($(kernel_args_ex.args...))
        end
    end
end

import Core.Compiler:
    abstract_call,
    abstract_call_known,
    ArgInfo,
    StmtInfo,
    AbsIntState,
    get_max_methods,
    CallMeta,
    Effects,
    NoCallInfo,
    widenconst,
    MethodResultPure

@static if VERSION < v"1.11.0-"
else
    const UNSET_INLINE_METHOD = which(Base._unsetindex!, (MemoryRef,))

    # Base clears every word in an inline record containing GC references
    # with an atomic null-pointer store. That gives the numerical fields a
    # conflicting pointer type when the bounds check preserves their types.
    # Store the same bits at the same width and ordering, without imposing
    # a pointer type on the cleared storage.
    Base.@propagate_inbounds function clear_inline_record(a::MemoryRef)
        @boundscheck Base.memoryref(a, 1)
        # Keep the typed pointer visible to Enzyme. Inlining this loop into
        # _growat! can leave only an untyped data pointer once Julia has
        # removed the bounds checks. Julia does not inline `a.mem` or
        # `pointer(a)` in a branch that throws, and passes the memory of a
        # MemoryRef in a second hidden argument from 1.12 on. A derivative
        # inside another one cannot always pass the shadow of that, so read
        # the two fields without a call and pass them by themselves.
        @noinline clear_inline_words(getfield(a, :mem), Core.bitcast(Ptr{eltype(a)}, getfield(a, :ptr_or_offset)))
        return a
    end

    function clear_inline_words(mem::Memory{T}, element::Ptr{T}) where {T}
        GC.@preserve mem begin
            ptr = Ptr{UInt}(element)
            for offset in 0:sizeof(UInt):(Base.elsize(mem) - 1)
                Core.Intrinsics.atomic_pointerset(ptr + offset, zero(UInt), :monotonic)
            end
        end
        return nothing
    end

    function unset_inline_rewrite(interp, argtypes, sv)
        length(argtypes) == 2 || return nothing
        A = widenconst(argtypes[2])
        A isa DataType && isconcretetype(A) && A <: MemoryRef || return nothing
        T = eltype(A)
        T isa DataType && isconcretetype(T) && Base.allocatedinline(T) && !Base.datatype_pointerfree(T) || return nothing
        sig = Core.Compiler.argtypes_to_type(argtypes)
        return checked_method_rewrite(interp, Base._unsetindex!, sig, sv, (UNSET_INLINE_METHOD, clear_inline_record))
    end

    @inline function myunsafe_copyto!(dest::MemoryRef{T}, src::MemoryRef{T}, n) where {T}
        Base.@_terminates_globally_notaskstate_meta
        # if dest.length < n
        #     throw(BoundsError(dest, 1:n))
        # end
        # if src.length < n
        #     throw(BoundsError(src, 1:n))
        # end
        t1 = Base.@_gc_preserve_begin dest
        t2 = Base.@_gc_preserve_begin src
        Base.memmove(pointer(dest), pointer(src), n * Base.aligned_sizeof(T))
        Base.@_gc_preserve_end t2
        Base.@_gc_preserve_end t1
        return dest
    end
end


# julia> @btime Base.copyto!(dst, src);
#   668.438 ns (0 allocations: 0 bytes)

# inp = rand(2,3,4,5);
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v1(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v1(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v1(idx, dst, src)
# # 619.140 ns (0 allocations: 0 bytes)
#
# @btime lindex_v1(idx, dst, src2)
# # 153.258 ns (0 allocations: 0 bytes)

@generated function lindex_v1(idx::BC2, dest, src) where {BC2}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Expr[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]
        for i in 1:nloops
            sym = Symbol("lim_$i")
            push!(lims, sym)
            sidx = Symbol("idx_$i")
            push!(idxs, sidx)
            push!(
                exprs, quote
                    $sym = idx.indices[$i].stop
                end
            )
            if tot == :true
                tot = quote
                    $sym != 0
                end
            else
                tot = quote
                    $tot && ($sym != 0)
                end
            end
        end

        loops = quote
            @inbounds dest[$(idxs...)] = @inbounds Base.Broadcast._broadcast_getindex(src, Base.CartesianIndex($(idxs...)))
        end

        # for (sidx, lim) in zip(reverse(idxs), reverse(lims))
        for (sidx, lim) in zip(idxs, lims)
            loops = quote
                let $sidx = 0
                    @inbounds while true
                        $sidx += 1
                        $loops
                        if $sidx == $lim
                            break
                        end
                        $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing))  # Mark loop as SIMD loop
                    end
                end
            end
        end

        return quote
            Base.@_inline_meta
            $(exprs...)
            if $tot
                $loops
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end

# inp = rand(2,3,4,5);
# # inp = [2.0 3.0; 4.0 5.0; 7.0 9.0]
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v2(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v2(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v2(idx, dst, src)
# # 1.634 μs (0 allocations: 0 bytes)
#
# @btime lindex_v2(idx, dst, src2)
# # 1.617 μs (0 allocations: 0 bytes)
@inline linear_getindex(b::Base.Broadcast.Extruded, i::Int) = linear_getindex(b.x, i)
@inline linear_getindex(bc::Base.Broadcast.Broadcasted, i::Int) = bc.f(map(Base.Fix2(linear_getindex, i), bc.args)...)
@inline linear_getindex(a::AbstractArray, i::Int) = @inbounds a[i]
@inline linear_getindex(x::Number, i::Int) = x
@inline linear_getindex(x::Ref, i::Int) = x[]

@generated function lindex_v2(idx::BC2, dest, src, ::Val{Checked} = Val(true)) where {BC2, Checked}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Union{Expr, Symbol}[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]

        total = :1
        for i in 1:nloops
            sym = Symbol("lim_$i")
            push!(lims, sym)
            sidx = Symbol("idx_$i")
            push!(idxs, sidx)
            push!(
                exprs, quote
                    $sym = idx.indices[$i].stop
                end
            )
            if tot == :true
                tot = quote
                    $sym != 0
                end
                total = sym
            else
                tot = quote
                    $tot && ($sym != 0)
                end
                total = quote
                    $total * $sym
                end
            end
        end

        push!(
            exprs, quote
                total = $total
            end
        )

        lexprs = Expr[]

        if Checked
            for (lidx, lim) in zip(idxs, lims)
                push!(
                    lexprs, quote
                        $lidx = Base.urem_int(tmp, $lim) + 1
                        tmp = Base.udiv_int(tmp, $lim)
                    end
                )
            end
            get_expr = quote
                @inbounds Base.Broadcast._broadcast_getindex(src, Base.CartesianIndex($(idxs...)))
            end
        else
            get_expr = quote
                @inbounds linear_getindex(src, I + 1)
            end
        end

        return quote
            Base.@_inline_meta
            $(exprs...)
            if $tot
                let I = 0
                    @inbounds while true
                        let tmp = I
                            $(lexprs...)
                            @inbounds dest[I + 1] = $get_expr
                        end
                        I += 1
                        if I == total
                            break
                        end
                        $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing))  # Mark loop as SIMD loop
                    end
                end
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end


# inp = rand(2,3,4,5);
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v3(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v3(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v3(idx, dst, src)
# # 568.065 ns (0 allocations: 0 bytes)

# @btime lindex_v3(idx, dst, src2)
# # 23.906 ns (0 allocations: 0 bytes)
@generated function lindex_v3(idx::BC2, dest, src) where {BC2}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Union{Expr, Symbol}[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]

        condition = :true
        todo = Tuple{Type, Tuple}[(src, ())]

        function index(x, ::Tuple{})
            return x
        end

        function index(x, path)
            if path[1] isa Symbol
                return quote
                    $(index(x, Base.tail(path))).$(path[1])
                end
            else
                return quote
                    getindex($(index(x, Base.tail(path))), $(path[1]))
                end
            end
        end

        legal = true
        while length(todo) != 0
            cur, path = pop!(todo)
            if cur <: AbstractArray
                if condition == :true
                    condition = quote
                        idx.indices == axes($(index(:src, path)))
                    end
                else
                    condition = quote
                        $condition && idx.indices == axes($(index(:src, path)))
                    end
                end
                continue
            end
            if cur <: Base.Broadcast.Extruded
                if condition == :true
                    condition = quote
                        all(($(index(:src, path))).keeps)
                    end
                else
                    condition = quote
                        $condition && all(($(index(:src, path))).keeps)
                    end
                end
                push!(todo, (cur.parameters[1], (:x, path...)))
                continue
            end
            if cur == src && cur <: Base.Broadcast.Broadcasted
                for (i, v) in enumerate(cur.parameters[4].parameters)
                    push!(todo, (v, (i, :args, path...)))
                end
                continue
            end
            if cur <: AbstractFloat
                continue
            end
            legal = false
        end

        if legal
            return quote
                Base.@_inline_meta
                if $condition
                    lindex_v2(idx, dest, src, Val(false))
                else
                    lindex_v1(idx, dest, src)
                end
            end
        else
            return quote
                Base.@_inline_meta
                lindex_v1(idx, dest, src)
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end

# Override Base.copyto!(dest::AbstractArray, bc::Broadcasted{Nothing}) with
#  a form which provides better analysis of loop indices
@inline function override_bc_copyto!(dest::AbstractArray, bc::Base.Broadcast.Broadcasted{Nothing})
    axdest = Base.axes(dest)
    axbc = Base.axes(bc)
    axdest == axbc || Base.Broadcast.throwdm(axdest, axbc)

    if bc.args isa Tuple{AbstractArray}
        A = bc.args[1]
        if axdest == Base.axes(A)
            if bc.f === Base.identity
                Base.copyto!(dest, A)
                return dest
            end
        end
    end

    # Base copies an operand that may overlap `dest` (`unaliascopy`). Merging a `Const` operand
    # with its copy can give it an array-sized shadow on every call, also where nothing
    # overlaps. So plain operands are never copied: the result goes through a fresh array
    # where one of them overlaps, which also reads every operand before `dest` changes.
    if dest isa Union{Array, SubArray} && broadcast_plain_operands(bc)
        if broadcast_can_skip_unalias(dest, bc)
            return broadcast_copyto_loop!(dest, bc, Val(false))
        end
        # A call passes the array references of `bc` in a box on the stack, which Enzyme moves
        # to the heap where the caller is not inlined. With forced bounds checks most callers
        # are too large for that anyway, so this code becomes part of them. With default ones
        # it would itself make a small helper too large, and the tuple or struct of arrays
        # that the helper gets would be allocated instead. On Julia 1.10 a call made Reverse
        # allocate on every iteration of an outer loop.
        @static if VERSION < v"1.11-" || Base.JLOptions().check_bounds == 1
            return @inline broadcast_copyto_fresh!(dest, bc)
        else
            return @noinline broadcast_copyto_fresh!(dest, bc)
        end
    end
    # Let Base preprocess other broadcast arguments, including custom array types.
    @static if VERSION >= v"1.11-"
        return @noinline broadcast_copyto_loop!(dest, bc, Val(true))
    else
        return broadcast_copyto_loop!(dest, bc, Val(true))
    end
end

# Whether every operand is an array whose overlap with the destination Base's `mightalias`
# decides, or a number. Decided by the types alone.
@inline broadcast_plain_operands(bc::Base.Broadcast.Broadcasted) = broadcast_plain_operands(bc.args)
@inline broadcast_plain_operands(::Tuple{}) = true
@inline broadcast_plain_operands(args::Tuple) =
    broadcast_plain_operand(first(args)) && broadcast_plain_operands(Base.tail(args))
@inline broadcast_plain_operand(bc::Base.Broadcast.Broadcasted) = broadcast_plain_operands(bc)
broadcast_plain_operand(::Union{Array, SubArray, Number}) = true
broadcast_plain_operand(operand) = false

# Whether no operand but `dest` itself may overlap `dest`. One field of the tuple at a time: a
# loop over it would merge `Const` and active arrays.
@inline broadcast_can_skip_unalias(dest, bc::Base.Broadcast.Broadcasted) = broadcast_can_skip_unalias(dest, bc.args)
@inline broadcast_can_skip_unalias(dest, ::Tuple{}) = true
@inline broadcast_can_skip_unalias(dest, args::Tuple) =
    broadcast_can_skip_unalias(dest, first(args)) && broadcast_can_skip_unalias(dest, Base.tail(args))
@inline broadcast_can_skip_unalias(dest, src::Union{Array, SubArray}) =
    dest === src || !Base.mightalias(dest, src)
@inline broadcast_can_skip_unalias(dest, src::Number) = true

function broadcast_copyto_fresh!(dest, bc)
    fresh = similar(dest)
    broadcast_copyto_loop!(fresh, bc, Val(false))
    @inbounds for I in Base.eachindex(dest, fresh)
        dest[I] = fresh[I]
    end
    return dest
end

@inline function broadcast_copyto_loop!(dest, bc, ::Val{unalias}) where {unalias}
    src = Base.Broadcast.preprocess(unalias ? dest : nothing, bc)
    idx = Base.eachindex(src)
    @inline Enzyme.Compiler.Interpreter.lindex_v3(idx, dest, src)
    return dest
end

# Sum `f` over a tuple of concatenation operands. The overrides below are often
# inferred inside a reduction such as `reduce(vcat, xs; init)`. Base's `sum`
# would enter `mapfoldl_impl` again there, and inference widens that recursive
# call to `Any`, which makes the reduction's result type `Any`.
@inline concat_sum(f, ::Tuple{}) = 0
@inline concat_sum(f, arrays::Tuple) = f(first(arrays)) + concat_sum(f, Base.tail(arrays))

# Iterating over the vararg tuple in Base's dense-vector vcat joins constant
# and active arrays at the loop phi. Keep each copy tied to its tuple field.
@inline copy_vcat!(out, offset, ::Tuple{}) = out

@inline function copy_vcat!(out, offset, arrays::Tuple)
    a = first(arrays)
    n = length(a)
    @assert offset + n <= 1 + length(out) # Concurrent modification of arrays?
    Base.unsafe_copyto!(out, offset, a, 1, n)
    return copy_vcat!(out, offset + n, Base.tail(arrays))
end

@inline function override_vcat(arrays::Vector{T}...) where {T}
    out = Vector{T}(undef, concat_sum(length, arrays))
    return copy_vcat!(out, 1, arrays)
end

const DENSE_VCAT_METHOD = which(Base.vcat, Tuple{Vararg{Vector{T}}} where {T})

# A dynamic property read can wait until its consumer only for Base's
# projection of an existing immutable field. In particular a user method or
# derivative rule must still run at the original getter site.
plain_array_property(owner, name) = false
const DEFAULT_PROPERTY_METHOD = which(getproperty, Tuple{Any, Symbol})

function plain_property_rewrite(interp, argtypes, sv)
    length(argtypes) == 3 && DEFAULT_PROPERTY_METHOD.module === Base || return nothing
    owner = Core.Compiler.widenconst(argtypes[2])
    key = Core.Compiler.widenconst(argtypes[3])
    owner isa DataType && owner <: NamedTuple && isconcretetype(owner) || return nothing
    key isa DataType && key <: Val && isconcretetype(key) || return nothing
    name = only(key.parameters)
    name isa Symbol && hasfield(owner, name) || return nothing
    T = fieldtype(owner, name)
    T <: Array && isconcretetype(T) && isbitstype(eltype(T)) || return nothing
    return checked_method_rewrite(
        interp, getproperty, Tuple{typeof(getproperty), owner, Symbol}, sv,
        (DEFAULT_PROPERTY_METHOD, Returns(true)),
    )
end

include("concatenation.jl")
include("foreach.jl")
include("tuple_map.jl")
include("tuple_foldl.jl")
include("field_copies.jl")

# Whether the elements of a `Vector{T}` hold floating-point numbers beside references, such as those to arrays. The derivatives of
# the numbers are in the memory of the shadow, so they get lost when the elements move or a later element takes their place. The
# derivatives of what an element only refers to are in objects of their own.
# The reverse pass has to find the numbers without a look at the element, so a union that Julia stores inline may not hold one.
Base.@assume_effects :foldable function holds_references(@nospecialize(T))::Bool
    T isa DataType && isconcretetype(T) && Base.allocatedinline(T) && !isbitstype(T) || return false
    return inline_floats(T) == 1
end
# `types[i]`, for which Julia 1.10 makes an object of `i`
@inline type_at(types::Core.SimpleVector, i::Int) = GC.@preserve types unsafe_load(Ptr{Any}(pointer_from_objref(types)), i + 1)
# 0: none, 1: in fixed places, 2: also of another type or in a union
Base.@assume_effects :foldable function inline_floats(@nospecialize(T))::Int
    T isa Union && return max(inline_floats(T.a), inline_floats(T.b)) == 0 ? 0 : 2
    T <: Base.IEEEFloat && return 1
    T <: AbstractFloat && return 2
    T isa DataType || return 0
    found = 0
    # Julia 1.10 also asks this at run time, in a derivative that does not know the type: nothing here may dispatch or allocate.
    fields = Base.datatype_fieldtypes(T)
    for i in 1:length(fields)
        F = type_at(fields, i)
        F isa Type || continue
        Base.allocatedinline(F) && (found = max(found, inline_floats(F)))
    end
    return found
end

@static if VERSION >= v"1.11-"
    # A Julia method signature cannot restrict T in Vector{T} to numeric
    # isbits records. Keep ordinary rule lookup for vectors of references,
    # unions, and records with pointers, and for user-defined methods.
    struct RecordStorage{F} end
    @noinline (::RecordStorage{F})(v, n) where {F} = invoke(F, Tuple{Vector, Integer}, v, n)
    @noinline (::RecordStorage{F})(v, i, n) where {F} = invoke(F, Tuple{Vector, Integer, Integer}, v, i, n)
    # A call with keywords, sizehint!(v, n; first, shrink).
    @noinline (::RecordStorage{Core.kwcall})(kw, ::typeof(sizehint!), v, n) = invoke(sizehint!, Tuple{Vector, Integer}, v, n; kw...)

    const STORAGE_METHODS = (
        which(Base._growend!, (Vector, Integer)), which(Base._growbeg!, (Vector, Integer)),
        which(Base._growat!, (Vector, Integer, Integer)), which(Base._deleteend!, (Vector, Integer)),
        which(Base._deletebeg!, (Vector, Integer)), which(Base._deleteat!, (Vector, Integer, Integer)),
        which(sizehint!, (Vector, Integer)),
        which(Core.kwcall, (NamedTuple{(:first,), Tuple{Bool}}, typeof(sizehint!), Vector, Integer)),
    )

    # Bit 0 marks a floating field, bit 1 an integer or other plain data, such
    # as a Char, an enum or a raw pointer. A zero result rejects the whole
    # record, including unions and references.
    function storage_fields(@nospecialize(T))
        T isa DataType && isbitstype(T) || return 0
        T <: Base.IEEEFloat && return 1
        isprimitivetype(T) && return T <: AbstractFloat ? 0 : 2
        fields = 0
        for i in 1:fieldcount(T)
            F = fieldtype(T, i)
            F isa DataType && isbitstype(F) && sizeof(F) == 0 && continue
            component = storage_fields(F)
            component == 0 && return 0
            fields |= component
        end
        return fields
    end

    # Julia's general iterator copy and byte-wise memmove can lose the
    # distinction between integer and floating fields of the same size.
    # Give Enzyme typed element loads and stores for these two Base copies.
    const COPY_RECORD_VECTOR = which(copy, (Vector,))
    const COPY_RECORD_TUPLE = which(copyto!, (Vector, Int, Tuple, Int, Int))

    function copy_record_vector(x::Vector{T}) where {T}
        y = Vector{T}(undef, length(x))
        for i in eachindex(x)
            @inbounds y[i] = x[i]
        end
        return y
    end

    @generated function copy_record_tuple!(v, i, src::NTuple{N, T}, start, n) where {N, T}
        stores = Any[:(@inbounds v[i + $(j - 1)] = src[$j]) for j in 1:N]
        return quote
            last = i + n - 1
            i in eachindex(v) && last in eachindex(v) || throw(BoundsError(v, i:last))
            $(stores...)
            return v
        end
    end

    function record_storage_rewrite(interp, f, argtypes, sv)
        # After kwcall come the keywords and the function, then the vector.
        keywords = f === Core.kwcall
        keywords && (length(argtypes) == 5 && widenconst(argtypes[3]) === typeof(sizehint!) || return nothing)
        length(argtypes) >= 2 || return nothing
        A = widenconst(argtypes[keywords ? 4 : 2])
        A isa DataType && isconcretetype(A) && A <: Vector || return nothing
        T = eltype(A)
        T isa DataType && !isprimitivetype(T) || return nothing
        fields = storage_fields(T)
        isodd(fields) || holds_references(T) || return nothing
        # A loop that stores a raw pointer of a constant array would need runtime activity.
        (f === copy || f === copyto!) && holds_raw_pointer(T) && return nothing
        replacement = if f === copy
            fields == 3 && length(argtypes) == 2 || return nothing
            (COPY_RECORD_VECTOR, copy_record_vector)
        elseif f === copyto!
            fields == 3 && length(argtypes) == 6 && widenconst(argtypes[3]) === Int || return nothing
            items = widenconst(argtypes[4])
            items isa DataType && isconcretetype(items) && items <: Tuple{Vararg{T}} || return nothing
            n = fieldcount(items)
            1 <= n <= 16 && argtypes[5] === Core.Const(1) && argtypes[6] === Core.Const(n) || return nothing
            (COPY_RECORD_TUPLE, copy_record_tuple!)
        else
            keywords || length(argtypes) in (3, 4) || return nothing
            (STORAGE_METHODS, RecordStorage{f}())
        end
        sig = Core.Compiler.argtypes_to_type(argtypes)
        Base.isdispatchtuple(sig) || return nothing
        return checked_method_rewrite(interp, f, sig, sv, replacement)
    end
end

@static if VERSION >= v"1.13-"
    import LinearAlgebra: lmul!, rmul!
    const LMUL_SCALAR_METHOD = which(lmul!, Tuple{Number, AbstractArray})
    const RMUL_SCALAR_METHOD = which(rmul!, Tuple{AbstractArray, Number})

    # Only redirect isone(s) in these two methods. This keeps the library's
    # own loop even when lmul! or rmul! is the entry point of autodiff.
    function is_scaling_shortcut(sv::AbsIntState, argtypes)
        mi = Core.Compiler.frame_instance(sv)
        left = mi.def === LMUL_SCALAR_METHOD
        left || mi.def === RMUL_SCALAR_METHOD || return false
        length(argtypes) == 2 && !(argtypes[2] isa Core.Const) || return false
        widenconst(argtypes[2]) <: Base.IEEEFloat || return false
        Base.isdispatchtuple(mi.specTypes) || return false
        A = mi.specTypes.parameters[left ? 3 : 2]
        # As for concatenation, admit only Arrays and their ordinary wrappers.
        # An arbitrary AbstractArray need not even support writes at one.
        return concat_operand(A) && eltype(A) <: Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}
    end

    # Inference knows literal factors, but only the differentiation pass
    # knows whether a run-time factor is Const. See internal_rules/linalg.jl.
    @noinline skip_scaling(s) = isone(s)
end

include("scale_slopes.jl")
include("zero_factors.jl")
include("symmetric_outputs.jl")

# A boxed element of an array whose element type is abstract can be an immutable
# record with active fields, such as a `(Float64, Vector{Float64})` in a
# `Vector{Any}`. Its shadow in the shadow array is a record of the same type, but a
# dynamic callee (a run-time rule) takes such an argument's shadow as a `Ref` it
# accumulates into. Ordinary indexing therefore reads the element through a runtime
# call whose rules (`jl_genericmemoryref_aug`) hand out its shadow as a `Ref` and add
# that `Ref`'s value back into the shadow array's slot in the reverse pass.
const ARRAY_INDEX_METHOD = which(getindex, Tuple{Vector{Any}, Int})

@static if VERSION >= v"1.11-"
    const MEMORY_INDEX_METHOD = which(getindex, Tuple{Memory{Any}, Int})
    const BoxedIndexStorage = Union{Memory, Array}

    Base.@propagate_inbounds function boxed_memory_getindex(a::Memory{T}, i::Int) where {T}
        @boundscheck checkbounds(a, i)
        return ccall(:jl_genericmemoryref, Any, (Any, Csize_t), a, i - 1)::T
    end

    Base.@propagate_inbounds function boxed_memory_getindex(a::Array{T}, i::Int) where {T}
        @boundscheck checkbounds(a, i)
        ref = Core.memoryrefnew(getfield(a, :ref), i, false)
        return ccall(:jl_genericmemoryref, Any, (Any, Csize_t), ref.mem, Core.memoryrefoffset(ref) - 1)::T
    end
else
    const BoxedIndexStorage = Array

    # Julia 1.10 reads an element with the `arrayref` builtin, which codegen inlines
    # as a load; `jl_arrayref` is its runtime function, with a 0-based linear index.
    Base.@propagate_inbounds function boxed_memory_getindex(a::Array{T}, i::Int) where {T}
        @boundscheck checkbounds(a, i)
        return ccall(:jl_arrayref, Any, (Any, Csize_t), a, i - 1)::T
    end
end

function boxed_index_rewrite(interp, argtypes, sv)
    length(argtypes) == 3 && interp.reverse_rules || return nothing
    A = Core.Compiler.widenconst(argtypes[2])
    A isa DataType && isconcretetype(A) && A <: BoxedIndexStorage || return nothing
    T = eltype(A)
    !isconcretetype(T) && !Base.allocatedinline(T) || return nothing
    Core.Compiler.widenconst(argtypes[3]) === Int || return nothing
    sig = Core.Compiler.argtypes_to_type(argtypes)
    method = A <: Array ? ARRAY_INDEX_METHOD : MEMORY_INDEX_METHOD
    return checked_method_rewrite(interp, getindex, sig, sv, (method, boxed_memory_getindex))
end

concat_rewrite(interp::EnzymeInterpreter, f, argtypes, sv::AbsIntState) = nothing

function concat_rewrite(interp::EnzymeInterpreter, f::DenseConcatFunction, argtypes, sv::AbsIntState)
    length(argtypes) > 1 || return nothing
    if f === Core.kwcall
        length(argtypes) == 4 || return nothing
        Core.Compiler.widenconst(argtypes[3]) === typeof(Base.stack) || return nothing
    end
    sig = Core.Compiler.argtypes_to_type(argtypes)
    Base.isdispatchtuple(sig) || return nothing
    replacement = concat_replacement(f, sig)
    replacement === nothing && return nothing
    return checked_method_rewrite(interp, f, sig, sv, replacement)
end

# A replacement names the one method it reimplements, or a tuple of them.
replaces_method(method::Method, expected::Method) = method === expected
replaces_method(method::Method, expected::Tuple) = method in expected

function checked_method_rewrite(interp::EnzymeInterpreter, f, sig, sv::AbsIntState, replacement)
    return selects_method(interp, f, sig, sv, first(replacement)) ? last(replacement) : nothing
end

# Whether every call of `f` with the signature `sig` runs the method `expected`, or one of them, and no rule.
function selects_method(interp::EnzymeInterpreter, f, sig, sv::AbsIntState, expected)::Bool
    # Keep user rules and more-specific methods authoritative, and invalidate
    # rewritten callers when method selection changes.
    enzyme_call_kind(interp, simplify_kw(sig)) === nothing || return false

    result = Core.Compiler.findall(sig, Core.Compiler.method_table(interp); limit = 1)
    (result === nothing || result === missing) && return false
    @static if isdefined(Core.Compiler, :MethodMatchResult)
        matches = result.matches
    else
        matches = result
    end
    Core.Compiler.length(matches) == 1 || return false
    match = Core.Compiler.getindex(matches, 1)
    match.fully_covers && replaces_method(match.method, expected) || return false
    @static if isdefined(Core.Compiler, :add_mt_backedge!)
        Core.Compiler.add_mt_backedge!(sv, typeof(f).name.mt, sig)
        Core.Compiler.add_backedge!(sv, Core.Compiler.specialize_method(match))
    else
        info = Core.Compiler.MethodMatchInfo(matches, Core.methodtable, sig, true)
        Core.Compiler.add_edges!(sv.edges, info)
    end
    return true
end

# The methods with which Base materializes a dotted expression whose style is a `DefaultArrayStyle`.
const MATERIALIZE_METHOD = which(Base.materialize, Tuple{Base.Broadcast.Broadcasted})
const INSTANTIATE_METHOD = which(Base.Broadcast.instantiate, Tuple{Base.Broadcast.Broadcasted})
const BROADCAST_COPY_METHOD = which(copy, Tuple{Base.Broadcast.Broadcasted})
const BROADCAST_SIMILAR_METHOD = which(similar, Tuple{Base.Broadcast.Broadcasted, Type{Float64}})
const BROADCAST_SIMILAR_DIMS_METHODS = (
    which(similar, Tuple{Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1}}, Type{Float64}, Any}),
    which(similar, Tuple{Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1}}, Type{Bool}, Any}),
)
const BROADCAST_COPYTO_METHOD = which(copyto!, Tuple{AbstractArray, Base.Broadcast.Broadcasted})
const BROADCAST_COPYTO_LOOP_METHODS = (
    which(copyto!, Tuple{AbstractArray, Base.Broadcast.Broadcasted{Nothing}}),
    which(copyto!, Tuple{BitArray, Base.Broadcast.Broadcasted{Nothing}}),
)

# Whether Julia materializes a dotted expression of the type `BC` with elements `ElType` by Base's methods alone, which
# `OverrideBCMaterialize` stands for. Another method for one of these calls, such as a `copyto!` that hands the operands of one
# function to a library, or a rule for it has to run instead. The type of the axes is not known here. So this asks about
# all of them, and a method for only some axes also counts.
function materializes_by_base(interp::EnzymeInterpreter, @nospecialize(BC::Type), @nospecialize(ElType::Type), sv::AbsIntState)::Bool
    Style, _, F, Args = BC.parameters
    N = Style.parameters[1]
    N isa Int || return false
    Broadcasted = Base.Broadcast.Broadcasted
    Ready = Broadcasted{Style, <:Any, F, Args}
    Loop = Broadcasted{Nothing, <:Any, F, Args}
    Dest = broadcast_result_type(ElType, N)
    return selects_method(interp, Base.materialize, Tuple{typeof(Base.materialize), BC}, sv, MATERIALIZE_METHOD) &&
        selects_method(interp, Base.Broadcast.instantiate, Tuple{typeof(Base.Broadcast.instantiate), BC}, sv, INSTANTIATE_METHOD) &&
        selects_method(interp, copy, Tuple{typeof(copy), Ready}, sv, BROADCAST_COPY_METHOD) &&
        selects_method(interp, similar, Tuple{typeof(similar), Ready, Type{ElType}}, sv, BROADCAST_SIMILAR_METHOD) &&
        selects_method(interp, similar, Tuple{typeof(similar), Ready, Type{ElType}, Tuple}, sv, BROADCAST_SIMILAR_DIMS_METHODS) &&
        selects_method(interp, copyto!, Tuple{typeof(copyto!), Dest, Ready}, sv, BROADCAST_COPYTO_METHOD) &&
        selects_method(interp, copyto!, Tuple{typeof(copyto!), Dest, Loop}, sv, BROADCAST_COPYTO_LOOP_METHODS)
end

@generated function same_sized(x::Tuple)
    result = :true
    prev = nothing
    todo = Tuple{Expr, Type}[]
    for i in 1:length(x.parameters)
        push!(todo, (:(x[$i]), x.parameters[i]))
    end
    while length(todo) != 0
        expr, ty = pop!(todo)
        if ty <: Number || ty <: Base.RefValue
            continue
        end
        if ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}
            for i in 1:length(ty.parameters[4].parameters)
                push!(todo, (:($expr.args[$i]), ty.parameters[4].parameters[i]))
            end
            continue
        end
        @assert ty <: AbstractArray
        if prev == nothing
            prev = quote
                sz = size($expr)
            end
            continue
        end
        if result == :true
            result = quote
                sz == size($expr)
            end
        else
            result = quote
                $result && sz == size($expr)
            end
        end
    end
    if result == :true
        return quote
            Base.@_inline_meta
            true
        end
    end
    return quote
        Base.@_inline_meta
        $prev
        return $result
    end
end

@generated function first_array(x::Tuple)
    result = :true
    prev = nothing
    todo = Tuple{Expr, Type}[]
    for i in 1:length(x.parameters)
        push!(todo, (:(x[$i]), x.parameters[i]))
    end
    while length(todo) != 0
        expr, ty = pop!(todo)
        if ty <: Number || ty <: Base.RefValue
            continue
        end
        if ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}
            for i in 1:length(ty.parameters[4].parameters)
                push!(todo, (:($expr.args[$i]), ty.parameters[4].parameters[i]))
            end
            continue
        end
        @assert ty <: AbstractArray
        return quote
            Base.@_inline_meta
            $expr
        end
    end
    return quote
        Base.@_inline_meta
        throw(AssertionError("No array"))
    end
end


Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Union{Ref, AbstractArray{<:Any, 0}, Number}, I) = A[] # Scalar-likes can just ignore all indices
Base.@propagate_inbounds @inline overload_broadcast_getindex(::Ref{Type{T}}, I) where {T} = T
# Tuples are statically known to be singleton or vector-like
Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Tuple{Any}, I) = A[1]
Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Tuple, I) = error("unhandled") # A[I[1]]
Base.@propagate_inbounds @generated function overload_broadcast_getindex(bc::Base.Broadcast.Broadcasted, I)
    args = Expr[]
    for i in 1:length(bc.parameters[4].parameters)
        push!(args, Expr(:call, overload_broadcast_getindex, :(bc.args[$i]), :I))
    end
    expr = Expr(:call, Base.Broadcast._broadcast_getindex_evalf, :(bc.f), args...)
    return quote
        Base.@_inline_meta
        $expr
    end
end

Base.@propagate_inbounds @inline overload_broadcast_getindex(A, I) = @inbounds A[I]

# Return true if each of `argtypes[first:end]` is a subtype of `Array`.
function all_array_types(argtypes::Vector{Any}, first::Int)::Bool
    for i in first:length(argtypes)
        widenconst(argtypes[i]) <: Array || return false
    end
    return true
end

macro simdloop()
    return Expr(:loopinfo, Symbol("julia.simdloop"), nothing)
end

# The array that Base makes for the result of a dotted expression with one-based axes.
@inline broadcast_result_type(::Type{ElType}, N::Int) where {ElType} = ElType === Bool ? BitArray{N} : Array{ElType, N}

struct OverrideBCMaterialize{ElType}
end

@inline function (::OverrideBCMaterialize{ElType})(
        bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{N}}
    ) where {ElType, N}
    if bc.args isa Tuple{AbstractArray} && bc.f === Base.identity
        # Not for a range or a `Symmetric`, whose copy is not an array that can store any element.
        whole = copy(bc.args[1])
        whole isa broadcast_result_type(ElType, N) && return whole
    end
    dest = @inline similar(bc, ElType)
    if Base.has_offset_axes(dest)
        # Such as an OffsetArray. The loops below count from one.
        src = @inline Base.Broadcast.preprocess(nothing, bc)
        @inbounds @simd for I in Base.eachindex(src)
            dest[I] = src[I]
        end
        return dest
    elseif same_sized(bc.args)
        # dest = @inline similar(first_array(bc.args), ElType)
        @inbounds for I in 1:length(bc)
            val = overload_broadcast_getindex(bc, I)
            dest[I] = val
            @simdloop
        end
        return dest
    else
        # The existing code is rather slow for broadcast in practice: https://github.com/EnzymeAD/Enzyme.jl/issues/1434
        src = @inline Base.Broadcast.preprocess(nothing, bc)
        idx = Base.eachindex(src)
        @inline Enzyme.Compiler.Interpreter.lindex_v3(idx, dest, src)
        return dest
    end
end

@inline function override_bc_foldl(op, init, itr)
    # Unroll the while loop once; if init is known, the call to op may
    # be evaluated at compile time
    y = iterate(itr)
    y === nothing && return init
    v = op(init, y[1])

    if same_sized(itr.args)
        @inbounds for I in 2:length(itr)
            val = overload_broadcast_getindex(itr, I)
            v = op(v, val)
            @simdloop
        end
    else
        while true
            y = iterate(itr, y[2])
            y === nothing && break
            v = op(v, y[1])
        end
    end
    return v
end

const LinearArrayOrSubArray = Union{Array, SubArray{<:Any, <:Any, <:Array, <:Any, true}}

@inline function override_bc_mapreduceimpl(
        f, op, A::Base.AbstractArrayOrBroadcasted,
        ifirst::Integer, ilast::Integer, blksize::Int
    )
    if ifirst == ilast
        @inbounds a1 = A[ifirst]
        return Base.mapreduce_first(f, op, a1)
    else
        # sequential portion
        @inbounds a1 = A[ifirst]
        v = f(a1)
        for i in (ifirst + 1):ilast
            @inbounds ai = A[i]
            v = op(v, f(ai))
            @simdloop
        end
        return v
    end
end

# This shim stays `@inline` and its body lives in a separate, not-inlined function so that
# callers such as `Base._mapreduce_dim`, which only pass `f` along, stay small
# enough to inline. Otherwise they are compiled despecialized on `f::Function`
# and called dynamically (e.g. under `sum(log, x)`).
@inline override_bc_mapreduce(f, op, ::Base.IndexLinear, A::Base.AbstractArrayOrBroadcasted) =
    bc_mapreduce(f, op, A)

function bc_mapreduce(f::F, op::OP, A::Base.AbstractArrayOrBroadcasted) where {F, OP}
    inds = Base.LinearIndices(A)
    n = length(inds)
    if n == 0
        return Base.mapreduce_empty_iter(f, op, A, Base.IteratorEltype(A))
    elseif n == 1
        @inbounds a1 = A[first(inds)]
        return Base.mapreduce_first(f, op, a1)
    else
        @inbounds i = first(inds)
        @inbounds a1 = A[i]
        s = f(a1)
        while i < last(inds)
            @inbounds Ai = A[i += 1]
            s = op(s, f(Ai))
            @simdloop
        end
        return s
    end
end


struct MultiOp{Position, NumUsed, F1, F2}
    f1::F1
    f2::F2
end

@generated function (m::MultiOp{Position, NumUsed})(args::Vararg{Any, N}) where {N, Position, NumUsed}
    f2args = Union{Symbol, Expr}[]
    for i in Position:(Position + NumUsed)
        push!(f2args, :(args[$i]))
    end
    f1args = Union{Symbol, Expr}[]
    for i in 1:Position
        push!(f1args, :(args[$i]))
    end
    push!(
        f1args, quote
            f2($(f2args...))
        end
    )
    for i in (Position + NumUsed):N
        push!(f1args, :(args[$i]))
    end
    return quote
        Base.@_inline_meta
        f1($(f1args...))
    end
end

# Only rewrite broadcasts when inference knows a fixed list of argument types.
@inline function broadcast_argument_types(@nospecialize(Ty::Type))
    Ty isa DataType || return nothing
    argsT = Ty.parameters[4]
    argsT isa DataType || return nothing
    params = argsT.parameters::Core.SimpleVector
    !isempty(params) && Base.isvarargtype(params[end]) && return nothing
    return params
end

@inline function bc_or_array_or_number_ty(@nospecialize(Ty::Type), midnothing::Bool = true)::Bool
    if (midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}) ||
            (!midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
        params = broadcast_argument_types(Ty)
        params === nothing && return false
        for p in params
            bc_or_array_or_number_ty(p, midnothing) || return false
        end
        return true
    else
        return Ty <: AbstractArray || Ty <: Number || Ty <: Base.RefValue
    end
end

@inline function has_array(@nospecialize(Ty::Type), midnothing::Bool = true)::Bool
    if (midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}) ||
            (!midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
        params = broadcast_argument_types(Ty)
        params === nothing && return false
        for p in params
            has_array(p, midnothing) && return true
        end
        return false
    else
        return Ty <: AbstractArray
    end
end

@generated function isa_bc_or_array_or_number(x)::Bool
    res = bc_or_array_or_number_ty(x)
    return quote
        Base.@_inline_meta
        $res
    end
end

@inline function num_or_eltype(@nospecialize(Ty))::Type
    if Ty <: AbstractArray
        eltype(Ty)
    else
        return Ty
    end
end

# Element types of the broadcast arguments, queried strictly one after the other
# (Julia >= 1.12 only; the fields hold `Core.Compiler.Future{Type}`s).
#
# Querying a nested `Broadcasted` argument runs its function through
# `abstract_call`, which may push a new inference frame under `sv` and hand back
# a pending `Future`. Issuing the query for the next argument before that frame
# has finished leaves two live sibling frames under `sv`. Julia's own inference
# never does that: it waits for each edge before starting the next one. Since
# Julia 1.13 `merge_call_chain!` walks `cycle_parent` from the caller up to the
# frame that closes a cycle, and a sibling is not on that path, so a call from
# the second sibling back into the first fails with
# `TypeError: typeassert expected InferenceState, got Nothing`
# (broadcasting `g.(h.(x), k.(x))` where `k` calls `h`, e.g. in Comrade).
# Julia 1.12 silently mislabelled the cycle instead.
if VERSION < v"1.12"
    ## Computation of inferred result type, for empty and concretely inferred cases only
    ty_broadcast_getindex_eltype(state::NamedTuple, bc::Type{<:Base.Broadcast.Broadcasted}) = ty_combine_eltypes(state, bc.parameters[3], (bc.parameters[4].parameters...,))
    ty_broadcast_getindex_eltype(state::NamedTuple, A) = eltype(A)  # Tuple, Array, etc.

    ty_eltypes(state::NamedTuple, ::Tuple{}) = Tuple{}
    ty_eltypes(state::NamedTuple, t::Tuple{Any}) = Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]))
    ty_eltypes(state::NamedTuple, t::Tuple{Any, Any}) = Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]), ty_broadcast_getindex_eltype(state, t[2]))
    ty_eltypes(state::NamedTuple, t::Tuple) = (TT = ty_eltypes(state, Base.tail(t)); TT === Union{} ? Union{} : Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]), TT.parameters...))

    # Inferred eltype of result of broadcast(f, args...)
    function ty_combine_eltypes(state::NamedTuple, f, args::Tuple)
        (; interp, sv, max_methods) = state
        argT = ty_eltypes(state, args)
        argT === Union{} && return Union{}
        preprom = abstract_call(
            interp,
            ArgInfo(nothing, Any[f, argT.parameters...]),
            StmtInfo(true),
            sv,
            max_methods,
        )
        return Base.promote_typejoin_union(widenconst(preprom.rt))
    end
else
    mutable struct SequentialEltypes
        const state::NamedTuple
        const args::Tuple
        const eltypes::Vector{Any}
        const ret::Core.Compiler.Future{Type}
        pending::Core.Compiler.Future{Type}
    end

    function (se::SequentialEltypes)(interp, sv)
        while true
            isready(se.pending) || return false
            push!(se.eltypes, se.pending[])
            i = length(se.eltypes) + 1
            if i > length(se.args)
                se.ret[] = Iterators.TupleOrBottom(se.eltypes...)
                return true
            end
            se.pending = ty_broadcast_getindex_eltype(se.state, se.args[i])
        end
        return
    end

    ## Computation of inferred result type, for empty and concretely inferred cases only
    ty_broadcast_getindex_eltype(state::NamedTuple, bc::Type{<:Base.Broadcast.Broadcasted})::Core.Compiler.Future{Type} = ty_combine_eltypes(state, bc.parameters[3], (bc.parameters[4].parameters...,))
    ty_broadcast_getindex_eltype(state::NamedTuple, A)::Core.Compiler.Future{Type} = Core.Compiler.Future{Type}(eltype(A))  # Tuple, Array, etc.

    ty_eltypes(state::NamedTuple, ::Tuple{})::Core.Compiler.Future{Type} = Core.Compiler.Future{Type}(Tuple{})
    function ty_eltypes(state::NamedTuple, t::Tuple)::Core.Compiler.Future{Type}
        (; interp, sv) = state
        se = SequentialEltypes(
            state,
            t,
            Any[],
            Core.Compiler.Future{Type}(),
            ty_broadcast_getindex_eltype(state, t[1]),
        )
        se(interp, sv) || push!(sv.tasks, se)
        return se.ret
    end

    struct CombineEltypesContinuation
        ret::Core.Compiler.Future{Type}
        preprom::Core.Compiler.Future{CallMeta}
    end
    function (cec::CombineEltypesContinuation)(interp, sv)
        isready(cec.preprom) || return false
        retty = widenconst(cec.preprom[].rt)
        cec.ret[] = Base.promote_typejoin_union(retty)
        return true
    end

    struct CombineEltypes
        f::Any
        ret::Core.Compiler.Future{Type}
        argT::Core.Compiler.Future{Type}
        max_methods::Int
    end
    function (ce::CombineEltypes)(interp, sv)
        isready(ce.argT) || return false
        argT = ce.argT[]
        if argT === Union{}
            ce.ret[] = Union{}
            return true
        end
        params = (Base.unwrap_unionall(argT)::DataType).parameters::Core.SimpleVector
        preprom = call_abstract_call(
            interp,
            ArgInfo(nothing, Any[ce.f, params...]),
            StmtInfo(true, false),
            nothing,
            sv,
            ce.max_methods,
        )::Core.Compiler.Future{CallMeta}
        cont = CombineEltypesContinuation(ce.ret, preprom)
        cont(interp, sv) || push!(sv.tasks, cont)
        return true
    end

    # Inferred eltype of result of broadcast(f, args...)
    function ty_combine_eltypes(state::NamedTuple, f, args::Tuple)::Core.Compiler.Future{Type}
        (; interp, sv, max_methods) = state
        argT = ty_eltypes(state, args)
        ret = Core.Compiler.Future{Type}()
        finish = CombineEltypes(f, ret, argT, max_methods)
        finish(interp, sv) || push!(sv.tasks, finish)
        return ret
    end

    struct BroadcastRewriterContinuation
        ret::Core.Compiler.Future{CallMeta}
        retFuture::Core.Compiler.Future{CallMeta}
    end
    function (brc::BroadcastRewriterContinuation)(interp, sv)
        isready(brc.retFuture) || return false
        brc.ret[] = brc.retFuture[]
        return true
    end

    struct broadcast_rewriter
        ret::Core.Compiler.Future{CallMeta}
        ElType::Core.Compiler.Future{Type}
        si::StmtInfo
        vtypes::Any
        max_methods::Int
        f::Any
        arginfo::ArgInfo
    end
    function (bcr::broadcast_rewriter)(interp, sv)
        (; ret, ElType, si, vtypes, max_methods, f, arginfo) = bcr
        isready(ElType) || return false
        ElType = ElType[]
        retFuture = if ElType !== Union{} && Base.isconcretetype(ElType) &&
                materializes_by_base(interp, widenconst(arginfo.argtypes[2]), ElType, sv)
            fn2 = Enzyme.Compiler.Interpreter.OverrideBCMaterialize{ElType}()
            infer_replacement(interp, fn2, arginfo, si, vtypes, sv, max_methods)
        else
            if interp.handler !== nothing
                return interp.handler(interp, f, arginfo, si, sv, max_methods)
            end
            invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
        end::Core.Compiler.Future{CallMeta}

        cont = BroadcastRewriterContinuation(ret, retFuture)
        cont(interp, sv) || push!(sv.tasks, cont)
        return true
    end
end

struct FuncWrapperRewriter{Ret, ArgsT}
end

@inline function (fnwr::FuncWrapperRewriter{Ret, ArgsT})(f, args) where {Ret, ArgsT}
    closure = f.obj[]
    res = closure(args...)
    return res::Ret
end

@static if HAS_CALL_VTYPES
    function abstract_call_known(
            interp::EnzymeInterpreter,
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            @nospecialize(vtypes::Union{Core.Compiler.VarTable, Nothing}),
            sv::AbsIntState,
            max_methods::Int = get_max_methods(interp, f, sv),
        )
        return enzyme_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
    end
else
    function abstract_call_known(
            interp::EnzymeInterpreter,
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            sv::AbsIntState,
            max_methods::Int = get_max_methods(interp, f, sv),
        )
        return enzyme_abstract_call_known(interp, f, arginfo, si, nothing, sv, max_methods)
    end
end

# Whether `T` is a floating-point number, or a tuple or other record of plain bits with one.
function holds_float(@nospecialize(T))::Bool
    T <: Base.IEEEFloat && return true
    T isa DataType && isbitstype(T) || return false
    for i in 1:fieldcount(T)
        holds_float(fieldtype(T, i)) && return true
    end
    return false
end

# Where `a === 1.0` holds, inference reads the constant in place of `a`, whose derivative is then lost
# (repair `equality_branch_slopes`, src/compiler/float_equalities.jl). Keep only the type of `a`.
struct ForgetEqualNumber end

function (::ForgetEqualNumber)(ret::CallMeta, @nospecialize(interp::AbstractInterpreter), sv::AbsIntState)
    rt = ret.rt
    rt isa Core.Compiler.Conditional && rt.thentype isa Core.Const || return ret
    T = widenconst(rt.thentype)
    holds_float(T) || return ret
    @static if hasfield(Core.Compiler.Conditional, :isdefined)
        rt = Core.Compiler.Conditional(rt.slot, T, rt.elsetype; rt.isdefined)
    else
        rt = Core.Compiler.Conditional(rt.slot, T, rt.elsetype)
    end
    @static if hasfield(CallMeta, :refinements)
        return CallMeta(rt, ret.exct, ret.effects, ret.info, ret.refinements)
    elseif VERSION >= v"1.11-"
        return CallMeta(rt, ret.exct, ret.effects, ret.info)
    else
        return CallMeta(rt, ret.effects, ret.info)
    end
end

function enzyme_abstract_call_known(
        interp::EnzymeInterpreter{Handler},
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(vtypes),
        sv::AbsIntState,
        max_methods::Int,
    ) where {Handler}

    if f === (===)
        ret = invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
        @static if isdefined(Core.Compiler, :Future) # if stackless inference
            return Core.Compiler.Future{Core.Compiler.CallMeta}(ForgetEqualNumber(), ret, interp, sv)
        else
            return ForgetEqualNumber()(ret, interp, sv)
        end
    end

    (; fargs, argtypes) = arginfo

    @static if HAS_INVOKE_CI_LOWERING
        # `abstract_invoke` handles `invoke(f, ci::CodeInstance, args...)`. It skips
        # `abstract_call_gf_by_type`, so the call gets no rule marking. It also keeps
        # the given CodeInstance instead of the one Enzyme inferred, so the code is
        # emitted again, without the `enzymejl_mi` attributes the rule handlers read.
        # A rule defines the call's semantics whichever method the CodeInstance
        # pinned. Thus, when the signature has one, analyze the plain `f(args...)`.
        if f === Core.invoke && length(argtypes) >= 3
            citype = argtypes[3]
            if citype isa Core.Const && citype.val isa Core.CodeInstance &&
                    invoked_ci_needs_rule(interp, citype.val)
                argtypes′ = Core.Compiler.invoke_rewrite(argtypes)
                fargs′ = fargs === nothing ? nothing : Core.Compiler.invoke_rewrite(fargs)
                # `abstract_call` handles a known callee and one without a
                # singleton type, such as a callable struct or a closure
                # instance, alike. Both reach `abstract_call_gf_by_type`.
                return call_abstract_call(interp, ArgInfo(fargs′, argtypes′), si, vtypes, sv)
            end
        end
    end

    if interp.within_autodiff_rewrite && f === Enzyme.within_autodiff
        if length(argtypes) != 1
            @static if VERSION < v"1.11.0-"
                return CallMeta(Union{}, Effects(), NoCallInfo())
            elseif VERSION < v"1.12.0-"
                return CallMeta(Union{}, Union{}, Effects(), NoCallInfo())
            else
                return Core.Compiler.Future{Core.Compiler.CallMeta}(CallMeta(Union{}, Union{}, Effects(), NoCallInfo()))
            end
        end
        @static if VERSION < v"1.11.0-"
            return CallMeta(
                Core.Const(true),
                Core.Compiler.EFFECTS_TOTAL,
                MethodResultPure(),
            )
        elseif VERSION < v"1.12.0-"
            return CallMeta(
                Core.Const(true),
                Union{},
                Core.Compiler.EFFECTS_TOTAL,
                MethodResultPure(),
            )
        else
            return Core.Compiler.Future{Core.Compiler.CallMeta}(
                CallMeta(
                    Core.Const(true),
                    Union{},
                    Core.Compiler.EFFECTS_TOTAL,
                    MethodResultPure(),
                )
            )
        end
    end

    let ft = Core.Compiler.widenconst(argtypes[1])
        if ft isa DataType && ft.name.name == Symbol("#do_ccall") && string(ft.name.module) == "FunctionWrappers"
            ft2 = Core.Compiler.widenconst(argtypes[2])
            # The FunctionWrapper type may be only partially known during
            # abstract interpretation (a UnionAll), rewrite only fully
            # determined calls:
            if ft2 isa DataType && length(ft2.parameters) >= 2
                Ret = ft2.parameters[1]
                ArgsT = ft2.parameters[2]
                return infer_replacement(interp, FuncWrapperRewriter{Ret, ArgsT}(), arginfo, si, vtypes, sv, max_methods)
            end
        end
    end

    if interp.broadcast_rewrite
        @static if VERSION >= v"1.13-"
            if f === isone && is_scaling_shortcut(sv, argtypes)
                return infer_replacement(interp, skip_scaling, arginfo, si, vtypes, sv, max_methods)
            end
        end
        replacement = concat_rewrite(interp, f, argtypes, sv)
        if replacement === nothing
            replacement = scale_slope_rewrite(interp, f, argtypes, sv)
        end
        if replacement === nothing
            replacement = zero_factor_rewrite(interp, f, arginfo, sv)
        end
        if replacement === nothing
            replacement = symmetric_output_rewrite(interp, f, argtypes, sv)
        end
        if f === plain_array_property
            replacement = plain_property_rewrite(interp, argtypes, sv)
        end
        @static if VERSION >= v"1.11-"
            if replacement === nothing && interp.reverse_rules && (f isa Enzyme.ArrayStorageChange || f === copy || f === copyto! || f === Core.kwcall)
                replacement = record_storage_rewrite(interp, f, argtypes, sv)
            end
        end
        if replacement === nothing && f === getindex
            replacement = boxed_index_rewrite(interp, argtypes, sv)
        end
        @static if VERSION >= v"1.11-"
            if replacement === nothing && f === Base._unsetindex!
                replacement = unset_inline_rewrite(interp, argtypes, sv)
            end
        end
        if replacement === nothing
            replacement = foreach_rewrite(interp, f, argtypes, sv)
        end
        if replacement === nothing
            replacement = map_rewrite(interp, f, argtypes, sv)
        end
        if replacement === nothing && f === Base._foldl_impl
            replacement = tuple_foldl_rewrite(interp, argtypes, sv)
        end
        if replacement !== nothing
            return infer_replacement(interp, replacement, arginfo, si, vtypes, sv, max_methods)
        end
        @static if isdefined(Base, :_broadcast_preserving_zero_d)
            # Since Julia 1.14, `+` and `-` of `Array`s call `map`. The iterator of `map` holds
            # all the arrays. If one array is active and one is constant, Enzyme then
            # reports an EnzymeRuntimeActivityError. Use the broadcast implementation, as
            # Julia 1.13 does. Enzyme replaces that broadcast with its own loop.
            if f === Base._broadcast_preserving_zero_d && length(argtypes) >= 4 &&
                    all_array_types(argtypes, 3)

                return infer_replacement(interp, Base.broadcast_preserving_zero_d, arginfo, si, vtypes, sv, max_methods)
            end
        end
        if f === Base.copyto! && length(argtypes) == 3
            # Ideally we just override uses of the AbstractArray base class, but
            # I don't know how to override the method in base, without accidentally overriding
            # it for say CuArray or other users. For safety, we only override for Array
            if widenconst(argtypes[2]) <: Array &&
                    widenconst(argtypes[3]) <: Base.Broadcast.Broadcasted{Nothing}

                sig = Core.Compiler.argtypes_to_type(argtypes)
                if selects_method(interp, copyto!, sig, sv, BROADCAST_COPYTO_LOOP_METHODS)
                    return infer_replacement(interp, Enzyme.Compiler.Interpreter.override_bc_copyto!, arginfo, si, vtypes, sv, max_methods)
                end
            end
        end

        if f === Base.mapreduce_impl &&  length(argtypes) == 7
            if widenconst(argtypes[4]) <: LinearArrayOrSubArray &&
                    widenconst(argtypes[5]) <: Integer &&
                    widenconst(argtypes[6]) <: Integer &&
                    widenconst(argtypes[7]) <: Int
                return infer_replacement(interp, Enzyme.Compiler.Interpreter.override_bc_mapreduceimpl, arginfo, si, vtypes, sv, max_methods)
            end
        end

        if f === Base._mapreduce &&  length(argtypes) == 5
            if widenconst(argtypes[4]) <: Base.IndexLinear &&
                    widenconst(argtypes[5]) <: LinearArrayOrSubArray
                return infer_replacement(interp, Enzyme.Compiler.Interpreter.override_bc_mapreduce, arginfo, si, vtypes, sv, max_methods)
            end
        end

        if f === Base._foldl_impl &&  length(argtypes) == 4

            bcty = widenconst(argtypes[4])


            if widenconst(argtypes[3]) <: Base._InitialValue &&
                    Base.isconcretetype(bcty) && bcty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle} &&
                    bc_or_array_or_number_ty(bcty, false) && has_array(bcty, false) && ndims(bcty)::Int >= 2

                return infer_replacement(interp, Enzyme.Compiler.Interpreter.override_bc_foldl, arginfo, si, vtypes, sv, max_methods)
            end
        end
    end

    if f === unsafe_copyto! && (interp.forward_rules || interp.reverse_rules)
        replacement = field_copy_rewrite(interp, argtypes, sv)
        if replacement !== nothing
            return infer_replacement(interp, replacement, arginfo, si, vtypes, sv, max_methods)
        end
    end
    @static if VERSION < v"1.11-"
        if f === copy && interp.reverse_rules
            replacement = array_copy_rewrite(interp, argtypes, sv)
            if replacement !== nothing
                return infer_replacement(interp, replacement, arginfo, si, vtypes, sv, max_methods)
            end
        end
    end
    @static if VERSION < v"1.11.0-"
    else
        if f === Base.unsafe_copyto! && length(argtypes) == 4 &&
                widenconst(argtypes[2]) <: Base.MemoryRef &&
                widenconst(argtypes[3]) == widenconst(argtypes[2]) &&
                Base.allocatedinline(eltype(widenconst(argtypes[2]))) && Base.isbitstype(eltype(widenconst(argtypes[2])))

            return infer_replacement(interp, Enzyme.Compiler.Interpreter.myunsafe_copyto!, arginfo, si, vtypes, sv, max_methods)
        end
    end
    if interp.broadcast_rewrite && f === Base.materialize && length(argtypes) == 2
        bcty = widenconst(argtypes[2])
        # Base materializes a rank-zero broadcast as its scalar element.
        if Base.isconcretetype(bcty) && bcty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing} &&
                !(bcty <: Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) &&
                bc_or_array_or_number_ty(bcty) && has_array(bcty)
            ElType = ty_broadcast_getindex_eltype((; interp, sv, max_methods), bcty)
            if VERSION < v"1.12"
                if ElType !== Union{} && Base.isconcretetype(ElType) &&
                        materializes_by_base(interp, bcty, ElType, sv)
                    fn2 = Enzyme.Compiler.Interpreter.OverrideBCMaterialize{ElType}()
                    return infer_replacement(interp, fn2, arginfo, si, vtypes, sv, max_methods)
                end
            else
                ret = Core.Compiler.Future{Core.Compiler.CallMeta}()
                bcr = broadcast_rewriter(
                    ret,
                    ElType,
                    si,
                    vtypes,
                    max_methods,
                    f,
                    arginfo
                )
                bcr = bcr(interp, sv) || push!(sv.tasks, bcr)
                return ret
            end
        end
    end
    if interp.handler !== nothing
        return interp.handler(interp, f, arginfo, si, sv, max_methods)
    end

    return invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
end

"""
    codeinst_entry(ci::CodeInstance) -> (specptr, invoke)

Compile `ci` if needed and return its two entry points. `specptr` is the
specialized-signature entry, or `C_NULL` when `ci` only got a boxed
`jl_fptr_args` entry. `invoke` is the boxed `invoke(F, args, nargs, ci)`
entry, or `C_NULL` when `ci` could not be compiled.
"""
function codeinst_entry(ci::Core.CodeInstance)
    @static if VERSION >= v"1.12-"
        specsigflags = Ref{UInt8}(0)
        invoke = Ref{Ptr{Cvoid}}(C_NULL)
        specptr = Ref{Ptr{Cvoid}}(C_NULL)
        waitcompile = Cint(1)
        @ccall jl_read_codeinst_invoke(
            ci::Any, specsigflags::Ptr{UInt8}, invoke::Ptr{Ptr{Cvoid}},
            specptr::Ptr{Ptr{Cvoid}}, waitcompile::Cint
        )::Cvoid
        flags = specsigflags[]
        invokeptr = invoke[]
        specfptr = specptr[]
    else
        # `jl_compile_method_internal` (see `codeinst` in callconv.jl) returns
        # only after the JIT stored `specptr` and `invoke` and set bit 1 of
        # `specsigflags`, which says that both are final.
        invokeptr = @atomic :acquire ci.invoke
        specfptr = @atomic :acquire ci.specptr
        # Julia 1.10 names the flag `isspecsig`, 1.11 `specsigflags`. Both are
        # `Bool`, and only the latter is atomic.
        flags = @static if hasfield(Core.CodeInstance, :specsigflags)
            @atomic :acquire ci.specsigflags
        else
            ci.isspecsig
        end
    end
    # Bit 0 says that specptr is the specialized-signature entry, not a
    # jl_fptr_args entry.
    specialized = (flags & 0b1) != 0
    return (specialized ? specfptr : C_NULL, invokeptr)
end

end
