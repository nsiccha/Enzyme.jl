# Calls that Julia resolves at run time in the function of a custom rule (repair `rule_runtime_writes`).
#
# In differentiated code, the method that such a call reaches gets a derivative of its own when the program runs, and
# that has the checks of `Const` data (`hand_to_dispatch!`). No derivative is made of the function of a custom rule, so
# what a method wrote there into a `Const` array was not seen, and its derivative was lost without an error. Here the
# method is looked up when the derivative is compiled, from the types of what the call gets. Its code replaces the
# call, and the checks see what it does.

"""
    KnownArgument{v}

Stands for the type of an argument that is the literal `v`, in the signature of a `RuleCall`.
"""
struct KnownArgument{v} end

"""
    RuleCall{Sig, Invoked}()

Calls its first argument with the others, as a call that Julia resolves at run time does: it gets and returns objects of
any type. `Sig` has the types of all that it gets, `Any` for one that is not known, so that the method can be compiled
into it. `Invoked` is the signature given to `invoke`, or `Nothing` for an ordinary call.
"""
struct RuleCall{Sig <: Tuple, Invoked} end

@noinline function (::RuleCall{Sig, Invoked})(args::Vararg{Any, N}) where {Sig, Invoked, N}
    given = rule_arguments(Sig, args...)
    # The caller expects an object, also for a number.
    return Base.compilerbarrier(:type, call_in_rule(Invoked, first(given), Base.tail(given)...))
end

@inline call_in_rule(::Type{Nothing}, f::F, args::Vararg{Any, N}) where {F, N} = @inline f(args...)
@inline call_in_rule(::Type{Invoked}, f::F, args::Vararg{Any, N}) where {Invoked, F, N} = @inline invoke(f, Invoked, args...)

@inline rule_arguments(::Type{Tuple{}}) = ()
@inline rule_arguments(::Type{Sig}, @nospecialize(x), rest::Vararg{Any, N}) where {Sig <: Tuple, N} =
    (rule_argument(Base.tuple_type_head(Sig), x), rule_arguments(Base.tuple_type_tail(Sig), rest...)...)

@inline rule_argument(::Type{KnownArgument{v}}, @nospecialize(x)) where {v} = v
@inline rule_argument(::Type{Any}, @nospecialize(x)) = x
@inline rule_argument(::Type{T}, @nospecialize(x)) where {T} = x::T

# Builtins that read or write a part of an object, by the name of their function in Julia's runtime. Compiled code only
# calls that if it does not know the type of the object or which part it is.
const PART_BUILTINS = Dict{String, Core.Builtin}(
    "jl_f_" * rstrip(string(name), '!') => getfield(Core, name) for name in (
            :getfield, :setfield!, :swapfield!, :modifyfield!, :replacefield!, :setfieldonce!, :arrayref, :arrayset,
            :memoryrefget, :memoryrefset!, :memoryrefswap!, :memoryrefmodify!, :memoryrefreplace!, :memoryrefsetonce!,
        ) if isdefined(Core, name)
)

# The first operand of `call` that it hands to a method or to one of `PART_BUILTINS`, and that builtin, or `nothing`
# if `call` is no such call.
function rule_dispatch_operands(call::LLVM.CallInst)::Union{Nothing, Tuple{Int, Union{Nothing, Core.Builtin}}}
    is_dispatch(call) && return first(dynamic_call_operands(call)::Tuple{Int, Bool}), nothing
    builtin = get(PART_BUILTINS, runtime_callee_name(call), nothing)
    return builtin === nothing ? nothing : (3, builtin)
end

# Whether `call`, in the function of a custom rule, may write a number with a derivative into the object that it gets
# at `positions`, or return a part of it that the function goes on to use. With `beside`, one of these operands may
# hold such a number itself.
function may_change_in_rule(call::LLVM.CallInst, positions::Vector{Int}, beside::Bool)::Bool
    operands = rule_dispatch_operands(call)
    (operands === nothing || is_inactive_call(call) || writes_message(call)) && return false
    beside |= goes_on(call)
    for i in first(operands):length(call.arguments)
        beside && return true
        i in positions || (beside = may_bring_number(call.arguments[i]))
    end
    return beside
end

# Whether an operand of a call that Julia resolves at run time may hold or lead to a number with a derivative.
function may_bring_number(@nospecialize(val::LLVM.Value))::Bool
    enzyme_ctx = enzyme_context()
    known, object = absint(val, enzyme_ctx)
    if known
        object = unbind(object)
        return !(isbits(object) || isa(object, Union{Symbol, String, Type, Module, Core.MethodInstance}))
    end
    T = abs_typeof(val, enzyme_ctx)[2]
    return T === nothing || !(T <: Union{Integer, AbstractChar, Symbol, AbstractString, Type})
end

# Whether the function does more with the object `val` than to look at its type, load a number from it or return it.
function goes_on(@nospecialize(val::LLVM.Value))::Bool
    for u in val.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            goes_on(user) && return true
        elseif isa(user, LLVM.CallInst)
            called_function_name(user) == "julia.typeof" || return true
        elseif isa(user, LLVM.LoadInst)
            holds_pointer(user.value_type) && return true
        elseif !(isa(user, LLVM.ICmpInst) || isa(user, LLVM.RetInst))
            return true
        end
    end
    return false
end

# The type of the object that `val`, an operand of a call in the function of a custom rule, points to, `Any` if that is
# not known, and `Union{}` if nothing says.
function rule_operand_type(
        @nospecialize(val::LLVM.Value), enzyme_ctx::EnzymeContext, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Type
    known, object = absint(val, enzyme_ctx)
    known && return Core.Typeof(unbind(object))
    T = abs_typeof(val, enzyme_ctx)[2]
    T !== nothing && isconcretetype(T) && return T
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    val in seen && return Union{}
    push!(seen, val)
    sources = rule_operand_sources(val)
    isempty(sources) && return Any
    found = Union{}
    for source in sources
        S = rule_operand_type(source, enzyme_ctx, seen)
        S === Union{} && continue
        (found === Union{} || found === S) || return Any
        found = S
    end
    return found
end

# The values that `val` can be, or none if they are not all known.
function rule_operand_sources(@nospecialize(val::LLVM.Value))::Vector{LLVM.Value}
    sources = LLVM.Value[]
    if isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        append!(sources, merged_values(val))
    elseif isa(val, LLVM.Argument)
        fn = val.parent
        i = findfirst(==(val), collect(fn.parameters))::Int
        calls = LLVM.CallInst[]
        direct_call_sites!(calls, fn, fn.parent) || return sources
        for call in calls
            push!(sources, call.arguments[i])
        end
    elseif isa(val, LLVM.CallInst)
        fn = val.called_operand
        isa(fn, LLVM.Function) || return sources
        for bb in fn.blocks
            ret = bb.terminator
            isa(ret, LLVM.RetInst) && !isempty(ret.operands) && push!(sources, returned_source(val, fn, ret.operands[1]))
        end
    elseif isa(val, LLVM.LoadInst)
        holder, at = constant_field_pointer(val.operands[1])
        (is_stack_slot(holder) || is_fresh_object(holder)) || return sources
        for (offset, _, stored) in stored_values(holder, val.parent.parent.parent.datalayout)
            offset == at && push!(sources, stored)
        end
    end
    return sources
end

# What `fn` returns to `call`, as a value of the caller if that is an argument.
function returned_source(call::LLVM.CallInst, fn::LLVM.Function, @nospecialize(val::LLVM.Value))::LLVM.Value
    base = val
    while isa(base, LLVM.BitCastInst) || isa(base, LLVM.AddrSpaceCastInst)
        base = base.operands[1]
    end
    isa(base, LLVM.Argument) || return val
    return call.arguments[findfirst(==(base), collect(fn.parameters))::Int]
end

# The type of the `RuleCall` for `call`, or `nothing` if the method that it reaches is not known.
function rule_call_type(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Union{Nothing, Type}
    first, builtin = rule_dispatch_operands(call)::Tuple{Int, Union{Nothing, Core.Builtin}}
    args = call.arguments
    signature = Any[]
    types = Any[]
    if builtin !== nothing
        push!(signature, KnownArgument{builtin})
        push!(types, typeof(builtin))
    end
    for i in first:length(args)
        known, object = absint(args[i], enzyme_ctx)
        object = known ? unbind(object) : nothing
        if known && (isa(object, Symbol) || isbits(object))
            push!(signature, KnownArgument{object})
            push!(types, Core.Typeof(object))
        else
            T = rule_operand_type(args[i], enzyme_ctx)
            T === Union{} && return nothing
            push!(signature, T)
            push!(types, T)
        end
    end
    F = types[1]
    F === Any && return nothing
    # Without all types, a call of a builtin stays what it is.
    F <: Core.Builtin && return Any in types ? nothing : RuleCall{Tuple{signature...}, Nothing}
    F <: Core.OpaqueClosure && return nothing
    method = rule_method(Tuple{types...}, enzyme_ctx)
    invoked = invoked_instance(call, enzyme_ctx)
    if invoked !== nothing && method !== invoked.def
        # `invoke`, or a method that takes an argument of any type.
        spec = (Base.unwrap_unionall(invoked.specTypes)::DataType).parameters
        rule_method(invoked.specTypes, enzyme_ctx) === invoked.def || return nothing
        return RuleCall{Tuple{signature...}, Tuple{spec[2:end]...}}
    end
    return method === nothing ? nothing : RuleCall{Tuple{signature...}, Nothing}
end

# The only method that a call with the signature `types` can reach.
function rule_method(@nospecialize(types::Type), enzyme_ctx::EnzymeContext)::Union{Nothing, Method}
    lo, hi = Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(types, nothing, 1, enzyme_ctx.world, false, lo, hi, Ptr{Int32}(C_NULL))
    # There may be another one by now.
    (isa(matches, Vector) && length(matches) == 1 && hi[] == typemax(UInt)) || return nothing
    match = matches[1]::Core.MethodMatch
    match.fully_covers || return nothing
    add_method_set_edge!(enzyme_ctx.edges, types, enzyme_ctx.world, lo, hi)
    return match.method
end

# The method instance that `call` names, if it is a call of `jl_invoke`.
function invoked_instance(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Union{Nothing, Core.MethodInstance}
    called_function_name(call) == "julia.call2" || return nothing
    known, mi = absint(call.arguments[2], enzyme_ctx)
    mi = known ? unbind(mi) : nothing
    return isa(mi, Core.MethodInstance) ? mi : nothing
end

# Whether `fn` only runs in the function of a custom rule.
function runs_only_in_rules(fn::LLVM.Function, seen::Set{LLVM.Function} = Set{LLVM.Function}())::Bool
    (custom_rule_callee(fn) || fn in seen) && return true
    push!(seen, fn)
    callers = LLVM.Function[]
    (push_callers!(callers, fn) && !isempty(callers)) || return false
    for caller in callers
        runs_only_in_rules(caller, seen) || return false
    end
    return true
end

"""
    separate_rule_callees!(mod, calls)::Bool

Give the functions with a custom rule a copy of each function that has one of `calls`, or leads to one, and that
other code calls, too. The derivative is made from the body of such a function for the other code, where these calls
have rules of their own. Returns whether there is a new copy.
"""
function separate_rule_callees!(mod::LLVM.Module, calls::Vector{LLVM.CallInst})::Bool
    leads = Set{LLVM.Function}()
    todo = LLVM.Function[]
    for call in calls
        fn = call.parent.parent
        runs_only_in_rules(fn) || push!(todo, fn)
    end
    isempty(todo) && return false
    while !isempty(todo)
        fn = pop!(todo)
        (fn in leads || custom_rule_callee(fn)) && continue
        push!(leads, fn)
        push_callers!(todo, fn)
    end
    budget = READONLY_COPY_FLOOR
    recursive = Dict{LLVM.Function, Bool}()
    changed = false
    for rule in collect(LLVM.Function, mod.functions)
        (custom_rule_callee(rule) && !isempty(rule.blocks)) || continue
        for fn in functions_below(rule)
            (fn in leads && !runs_only_in_rules(fn)) || continue
            n = instruction_count(fn)
            (n > budget || calls_itself(fn, recursive)) && continue
            sites = LLVM.CallInst[]
            direct_call_sites!(sites, fn, mod)
            filter!(in_rules_only, sites)
            isempty(sites) && continue
            budget -= n
            # Both functions stay in the module, so its debug information is copied too.
            dup = LLVM.clone(fn; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
            dup.linkage = LLVM.Linkage.Internal
            withdraw_shared_callee!(dup, "a copy for the function of a custom rule")
            for site in sites
                site.called_function = dup
            end
            changed = true
        end
    end
    return changed
end

in_rules_only(call::LLVM.CallInst)::Bool = runs_only_in_rules(call.parent.parent)

# The functions with a body that `rule` reaches through direct calls, each after those that call it, unless they
# call each other.
function functions_below(rule::LLVM.Function)::Vector{LLVM.Function}
    done = LLVM.Function[]
    seen = Set{LLVM.Function}()
    todo = Tuple{LLVM.Function, Bool}[(rule, false)]
    while !isempty(todo)
        fn, visited = pop!(todo)
        if visited
            push!(done, fn)
            continue
        end
        fn in seen && continue
        push!(seen, fn)
        push!(todo, (fn, true))
        for bb in fn.blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            called = inst.called_operand
            isa(called, LLVM.Function) && !isempty(called.blocks) && !(called in seen) && push!(todo, (called, false))
        end
    end
    return reverse!(done)
end

# Whether the function of a custom rule in `mod` may have a call that Julia resolves at run time.
function dispatches_in_rule(mod::LLVM.Module)::Bool
    for name in ("julia.call", "julia.call2")
        haskey(mod.functions, name) || continue
        for u in mod.functions[name].uses
            call = u.user
            isa(call, LLVM.CallInst) && rule_dispatch_operands(call) !== nothing && may_run_in_rule(call.parent.parent) && return true
        end
    end
    return false
end

# How often the code of a method may itself lead to such calls.
const MAX_RULE_DISPATCH_ROUNDS = 8

"""
    resolve_rule_dispatches!(mod, primalf, args_activity, read_later, only_read_later, mode)

Replace the calls that Julia resolves at run time in the functions of custom rules by the code of the methods that they
reach, where these are known. This is for the calls that get an object of a `Const` argument that
`mark_constant_storage!` checks next, and may write to it or return a part of it (`may_change_in_rule`). The other
arguments are those of that function.
"""
function resolve_rule_dispatches!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE},
        read_later::Vector{Pair{Int, Tuple}}, only_read_later::Bool, mode::API.CDerivativeMode,
    )::Nothing
    dispatches_in_rule(mod) || return nothing
    constants = LLVM.Argument[]
    for (n, (p, act)) in enumerate(zip(primalf.parameters, args_activity))
        (act == API.DFT_CONSTANT && holds_pointer(p.value_type)) || continue
        only_read_later && isempty(read_places(read_later, n)) || push!(constants, p)
    end
    enzyme_ctx = enzyme_context()
    functions = Dict{Type, Union{Nothing, String}}()
    for _ in 1:MAX_RULE_DISPATCH_ROUNDS
        calls = rule_dispatches(primalf, constants)
        isempty(calls) && return nothing
        separate_rule_callees!(mod, calls) && (calls = rule_dispatches(primalf, constants))
        # Linking a module can merge functions of `mod`, so the calls are looked for again after that.
        emitted = false
        for call in calls
            T = in_rules_only(call) ? rule_call_type(call, enzyme_ctx) : nothing
            (T === nothing || haskey(functions, T)) && continue
            functions[T] = rule_call_function!(mode, mod, T, length(T.parameters[1].parameters))
            emitted = true
        end
        emitted && (calls = rule_dispatches(primalf, constants))
        replaced = false
        for call in calls
            T = in_rules_only(call) ? rule_call_type(call, enzyme_ctx) : nothing
            name = T === nothing ? nothing : get(functions, T, nothing)
            name === nothing && continue
            replaced |= call_directly!(call, mod.functions[name])
        end
        replaced || return nothing
    end
    return nothing
end

# The calls in question, in the order in which the walk meets them.
function rule_dispatches(primalf::LLVM.Function, constants::Vector{LLVM.Argument})::Vector{LLVM.CallInst}
    found = LLVM.CallInst[]
    summaries = StorageSummaries(true; rule_dispatches = found)
    for p in constants
        storage_use(LLVM.Value[p], primalf, nothing, summaries)
    end
    return unique!(found)
end

# The name of the function in `mod` that has the code of `T`, a `RuleCall` for `n` operands.
function rule_call_function!(mode::API.CDerivativeMode, mod::LLVM.Module, @nospecialize(T::Type), n::Int)::String
    enzyme_ctx = enzyme_context()
    nlinked = length(enzyme_ctx.modules_to_link)
    fn = nested_codegen!(mode, mod, T.instance, Tuple{ntuple(Returns(Any), n)...})
    name = fn.name
    # `nested_codegen!` records the module of the function that it emits last.
    length(enzyme_ctx.modules_to_link) > nlinked && link_split_existing!(mod, pop!(enzyme_ctx.modules_to_link))
    return name
end

# Call `fn`, the code of a `RuleCall`, in the place of `call`. Returns whether it takes and returns the same.
function call_directly!(call::LLVM.CallInst, fn::LLVM.Function)::Bool
    first, builtin = rule_dispatch_operands(call)::Tuple{Int, Union{Nothing, Core.Builtin}}
    params = LLVM.parameters(fn.function_type)
    args = LLVM.Value[]
    # `RuleCall` ignores an operand that it knows.
    builtin === nothing || push!(args, LLVM.null(call.value_type))
    for i in first:length(call.arguments)
        push!(args, call.arguments[i])
    end
    (fn.function_type.return_type == call.value_type && length(args) == length(params)) || return false
    for (arg, T) in zip(args, params)
        arg.value_type == T || return false
    end
    B = IRBuilder()
    position!(B, LLVM.before(call))
    B.debug_location = call.debug_location
    direct = call!(B, fn.function_type, fn, args)
    direct.callconv = fn.callconv
    dispose(B)
    replace_uses!(call, direct)
    erase!(call)
    return true
end
