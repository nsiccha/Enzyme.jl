# Calls that Julia resolves at run time in the function of a custom rule (repair `rule_runtime_writes`).
#
# In differentiated code, the method that such a call reaches gets a derivative of its own when the program runs, and
# that has the checks of `Const` data (`hand_to_dispatch!`). No derivative is made of the function of a custom rule, so
# what a method wrote there into a `Const` array was not seen, and its derivative was lost without an error. Here the
# method is looked up when the derivative is compiled, from the types of what the call gets. This is done in a copy of
# the module, where its code replaces the call (`resolve_rule_dispatches!`). The checks read the functions of custom rules
# there (`rule_body`). The code that runs still resolves its calls itself: a function can define a method and then call it.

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

# The most operands that a `RuleCall` takes. Julia leaves the types of up to 32 arguments open, and `rule_result` has two
# more.
const MAX_RULE_CALL_OPERANDS = 30

# Each number of operands has a method of its own. In one for all, Julia puts the operands into a tuple that it reads
# through its runtime, where the checks do not follow them.
for n in 1:MAX_RULE_CALL_OPERANDS
    given = [Symbol(:x, i) for i in 1:n]
    untyped = [:(@nospecialize($x)) for x in given]
    known = [:(rule_argument(fieldtype(Sig, $i), $(given[i]))) for i in 1:n]
    # What the method returns, with its type.
    @eval @inline function rule_result(::RuleCall{Sig, Invoked}, $(untyped...)) where {Sig, Invoked}
        return if Invoked === Nothing
            @inline $(known[1])($(known[2:end]...))
        else
            @inline invoke($(known[1]), Invoked, $(known[2:end]...))
        end
    end
    # The caller expects an object, also for a number.
    @eval @noinline (call::RuleCall)($(untyped...)) = Base.compilerbarrier(:type, @inline rule_result(call, $(given...)))
end

@inline rule_argument(::Type{KnownArgument{v}}, @nospecialize(x)) where {v} = v
@inline rule_argument(::Type{Any}, @nospecialize(x)) = x
@inline rule_argument(::Type{T}, @nospecialize(x)) where {T} = x::T

# Builtins that read or write a part of an object, or call a method, by the name of their function in Julia's runtime.
# Compiled code only calls that if it does not know a type, or which part or method it is. Since Julia 1.12, `arrayref`
# and `arrayset` are ordinary functions.
const RULE_BUILTINS = Dict{String, Core.Builtin}(
    "jl_f_" * rstrip(string(name), '!') => getfield(Core, name) for name in (
            :getfield, :setfield!, :swapfield!, :modifyfield!, :replacefield!, :setfieldonce!, :arrayref, :arrayset,
            :memoryrefget, :memoryrefset!, :memoryrefswap!, :memoryrefmodify!, :memoryrefreplace!, :memoryrefsetonce!,
            :invoke, :_apply_iterate,
        ) if isdefined(Core, name) && getfield(Core, name) isa Core.Builtin
)

# The first operand of `call` that it hands to a method or to one of `RULE_BUILTINS`, and that builtin, or `nothing`
# if `call` is no such call.
function rule_dispatch_operands(@nospecialize(call::LLVM.Value))::Union{Nothing, Tuple{Int, Union{Nothing, Core.Builtin}}}
    isa(call, LLVM.CallInst) || return nothing
    name = runtime_callee_name(call)
    # The method is that of another world, which is not known here.
    name in ("jl_f_invoke_in_world", "jl_f__call_in_world") && return nothing
    is_dispatch(call) && return first(dynamic_call_operands(call)::Tuple{Int, Bool}), nothing
    builtin = get(RULE_BUILTINS, name, nothing)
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
    R = rule_result_type(val, enzyme_ctx)
    # `Any` says nothing, but what the code returns may.
    R === nothing || R === Any || return R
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

# The type of what `val`, a call of the code of a `RuleCall`, returns, and `nothing` for anything else. That code does
# not say it.
function rule_result_type(@nospecialize(val::LLVM.Value), enzyme_ctx::EnzymeContext)::Union{Nothing, Type}
    (isa(val, LLVM.CallInst) && isa(val.called_operand, LLVM.Function)) || return nothing
    mi, _ = enzyme_custom_extract_mi(val.called_operand, false)
    mi === nothing && return nothing
    types = (Base.unwrap_unionall(mi.specTypes)::DataType).parameters
    types[1] <: RuleCall || return nothing
    return Core.Compiler.return_type(Tuple{typeof(rule_result), types...}, enzyme_ctx.world)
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
        ruled = custom_rule_callee(fn)
        for call in calls
            # A helper without a rule may get something else from the differentiated code.
            (ruled || may_run_in_rule(call.parent.parent)) && push!(sources, call.arguments[i])
        end
    elseif isa(val, LLVM.CallInst)
        fn = val.called_operand
        isa(fn, LLVM.Function) || return sources
        if fn.name in CAUGHT_EXCEPTION_READS
            return add_thrown_objects!(sources, val) ? sources : LLVM.Value[]
        end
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

# Add the objects that the error which `read` reads may be: those that the code in the `try`, or a function that it calls,
# throws itself. Returns whether these are all, as the runtime may throw others there, such as a `BoundsError`.
function add_thrown_objects!(objects::Vector{LLVM.Value}, read::LLVM.CallInst)::Bool
    seen = Set{LLVM.Function}()
    all = true
    for error in rule_errors(read.parent.parent)
        read in error.reads && (all &= add_thrown_objects!(objects, error.fn, error, seen))
    end
    return all
end

function add_thrown_objects!(
        objects::Vector{LLVM.Value}, fn::LLVM.Function, error::Union{Nothing, RuleError}, seen::Set{LLVM.Function},
    )::Bool
    all = true
    for bb in fn.blocks, call in bb.instructions
        (isa(call, LLVM.CallInst) && (error === nothing || is_in_try(error, call))) || continue
        callee = call.called_operand
        if public_runtime_name(called_function_name(call)) in ("jl_throw", "jl_rethrow_other")
            push!(objects, call.arguments[1])
        elseif runtime_callee_name(call) == "jl_f_throw"
            push!(objects, last(call.arguments))
        elseif isa(callee, LLVM.Function) && !isempty(callee.blocks)
            callee in seen && continue
            push!(seen, callee)
            all &= add_thrown_objects!(objects, callee, nothing, seen)
        elseif may_throw(call)
            all = false
        end
    end
    return all
end

# Add the objects that the code of the program throws and that `read` may read then, also in a `try` of a function that calls
# the one with `read`, as `current_exceptions()` gives these errors, too. Returns whether these are all.
function add_caught_objects!(objects::Vector{LLVM.Value}, read::LLVM.CallInst, seen::Set{LLVM.Function})::Bool
    fn = read.parent.parent
    all = true
    for error in rule_errors(fn, true)
        read in error.reads && (all &= add_thrown_objects!(objects, fn, error, Set{LLVM.Function}()))
    end
    # Nothing in the program calls the differentiated function.
    (fn in seen || isempty(fn.uses)) && return all
    push!(seen, fn)
    calls = LLVM.CallInst[]
    all &= direct_call_sites!(calls, fn, fn.parent)
    for call in calls
        all &= add_caught_objects!(objects, call, seen)
    end
    return all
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

# The types that operand `i` of `call`, whose type the code does not know, may have because it comes from a caught error: of
# what it is known to be in some cases, and of the errors that the program throws (`add_thrown_types!`). If it may be
# something else, such as a part of an error, they are also those of what the walk found in the error.
function types_from_error(found::RuleDispatches, call::LLVM.CallInst, i::Int, enzyme_ctx::EnzymeContext)::Vector{Type}
    types = Type[]
    add_possible_types!(types, call.arguments[i], enzyme_ctx, Set{LLVM.Value}()) && return types
    held = get(found.operands, (call, i), Type[])
    # An array and the memory that it has come together.
    return union!(types, length(held) > 1 ? filter(!has_elements_only, held) : held)
end

# Add the types that `val` may have. Returns whether it is nothing but what is known, or a caught error.
function add_possible_types!(
        types::Vector{Type}, @nospecialize(val::LLVM.Value), enzyme_ctx::EnzymeContext, seen::Set{LLVM.Value},
    )::Bool
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    val in seen && return true
    push!(seen, val)
    T = rule_operand_type(val, enzyme_ctx)
    if isconcretetype(T)
        T in types || push!(types, T)
        return true
    end
    reads = LLVM.CallInst[]
    # What a helper returns may be an error, or a part of one.
    returned = isa(val, LLVM.CallInst) && isa(val.called_operand, LLVM.Function) && !isempty(val.called_operand.blocks) &&
        !list_reads!(reads, val)
    if returned || isa(val, LLVM.Argument) || isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        sources = rule_operand_sources(val)
        known = !isempty(sources)
        for source in sources
            known &= add_possible_types!(types, source, enzyme_ctx, seen)
        end
        return known
    end
    # Nothing is known of the types of the list of errors and its entries.
    list_reads!(reads, val) && return true
    caught_reads!(reads, val) || return false
    add_thrown_types!(types, reads, enzyme_ctx)
    return true
end

# Add the types of the errors that the program throws and that the calls in `reads` may read, and `BoundsError` if Julia itself may
# throw one of these.
function add_thrown_types!(types::Vector{Type}, reads::Vector{LLVM.CallInst}, enzyme_ctx::EnzymeContext)::Nothing
    objects = LLVM.Value[]
    all = true
    for read in reads
        all &= add_caught_objects!(objects, read, Set{LLVM.Function}())
    end
    for object in objects
        T = abs_typeof(object, enzyme_ctx)[2]
        T !== nothing && isconcretetype(T) && !(T in types) && push!(types, T)
    end
    all || BoundsError in types || push!(types, BoundsError)
    return nothing
end

has_elements_only(@nospecialize(T::Type))::Bool = T <: Ptr || VERSION >= v"1.11-" && T <: Union{GenericMemory, GenericMemoryRef}

# The runtime functions that read a field by its number from an object whose type the code does not know.
const NUMBERED_FIELD_READS = ("jl_get_nth_field", "jl_get_nth_field_checked")

# Whether `val` is an error that the program caught, and not the list of these (`list_reads!`) or what an error holds. Adds the
# calls that read it.
function caught_reads!(
        reads::Vector{LLVM.CallInst}, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    val in seen && return false
    push!(seen, val)
    if isa(val, LLVM.CallInst) && called_function_name(val) in CAUGHT_EXCEPTION_READS
        push!(reads, val)
        return true
    end
    isa(val, LLVM.LoadInst) && list_reads!(reads, val.operands[1]) && return true
    operands = rule_dispatch_operands(val)
    if operands !== nothing
        # What a call that Julia resolves at run time takes out of the list, as in `first(current_exceptions()).exception`.
        for i in first(operands):length(val.arguments)
            list_reads!(reads, val.arguments[i]) && return true
        end
    end
    # The same in two steps, as in `err, trace = first(current_exceptions())`. A field of an error is no error.
    if isa(val, LLVM.CallInst) && public_runtime_name(called_function_name(val)) in NUMBERED_FIELD_READS
        entry = val.arguments[1]
        list_reads!(reads, entry) && return true
        return rule_dispatch_operands(entry) !== nothing && caught_reads!(reads, entry, seen)
    end
    found = false
    for source in rule_operand_sources(val)
        found |= caught_reads!(reads, source, seen)
    end
    return found
end

# The literal that operand `i` of `call` is, or `nothing`.
function known_operand(call::LLVM.CallInst, i::Int)
    i <= length(call.arguments) || return nothing
    known, object = absint(call.arguments[i], enzyme_context())
    return known ? unbind(object) : nothing
end

# Whether `val` is the list of all errors that are being handled, as `current_exceptions()` gives it, or an entry of it. An
# entry is a named tuple of an error and where it was thrown. Often, Julia does not know that type. Adds the calls that read
# the list.
function list_reads!(
        reads::Vector{LLVM.CallInst}, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    while true
        if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
                isa(val, LLVM.ExtractValueInst)
            val = val.operands[1]
        elseif isa(val, LLVM.LoadInst)
            holder, _ = constant_field_pointer(val.operands[1])
            T = abs_typeof(holder, enzyme_context())[2]
            # That is the error.
            T !== nothing && T <: NamedTuple && return false
            is_stack_slot(holder) && break
            val = val.operands[1]
        elseif isa(val, LLVM.CallInst) && public_runtime_name(called_function_name(val)) in ELEMENT_CALLS
            val = val.arguments[1]
        elseif isa(val, LLVM.CallInst) && called_function_name(val) == "julia.gc_loaded"
            val = val.arguments[2]
        else
            break
        end
    end
    val in seen && return false
    push!(seen, val)
    if isa(val, LLVM.CallInst) && isa(val.called_operand, LLVM.Function)
        callee = val.called_operand
        if callee.name in CAUGHT_STACK_READS || returns_exceptions(callee)
            push!(reads, val)
            return true
        end
    end
    found = false
    for source in rule_operand_sources(val)
        found |= list_reads!(reads, source, seen)
    end
    return found
end

# The most combinations of types that are tried for a call (`possible_calls`).
const MAX_POSSIBLE_CALLS = 32

# The type of the `RuleCall` for `call`, or `nothing` if the method that it reaches is not known. Adds the operands to `open`
# whose type the code does not know, each with its place in the signature, and to `signature` and `types` all of them.
function rule_call_type(
        call::LLVM.CallInst, enzyme_ctx::EnzymeContext, open::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[],
        signature::Vector{Any} = Any[], types::Vector{Any} = Any[],
    )::Union{Nothing, Type}
    first, builtin = rule_dispatch_operands(call)::Tuple{Int, Union{Nothing, Core.Builtin}}
    args = call.arguments
    length(args) - first + 2 > MAX_RULE_CALL_OPERANDS && return nothing
    if builtin !== nothing
        push!(signature, KnownArgument{builtin})
        push!(types, typeof(builtin))
    end
    for i in first:length(args)
        known, object = absint(args[i], enzyme_ctx)
        object = known ? unbind(object) : nothing
        if known && (isa(object, Union{Symbol, Type}) || isbits(object))
            push!(signature, KnownArgument{object})
            push!(types, Core.Typeof(object))
        else
            T = rule_operand_type(args[i], enzyme_ctx)
            T === Union{} && return nothing
            push!(signature, T)
            push!(types, T)
            # A builtin takes a part of any object by its number, but by name only of the right one.
            !isconcretetype(T) && (builtin === nothing || isa(known_operand(call, i + 1), Symbol)) && push!(open, (i, length(types)))
        end
    end
    return known_call_type(call, enzyme_ctx, signature, types)
end

# The types of the `RuleCall`s that `call`, one of `found`, may stand for with the `types_from_error` of its operands, if the
# method is not known without them. One with which the method always throws is none of them: `getproperty(err, :a)` only
# returns for an error with such a field. This is a guess, as an error may also be one that the program does not throw itself.
function possible_calls(
        call::LLVM.CallInst, enzyme_ctx::EnzymeContext, found::RuleDispatches,
    )::Vector{Type}
    calls = Type[]
    open = Tuple{Int, Int}[]
    signature = Any[]
    types = Any[]
    rule_call_type(call, enzyme_ctx, open, signature, types) === nothing || return calls
    places = Int[]
    choices = Vector{Type}[]
    for (i, place) in open
        from_error = Type[]
        for T in types_from_error(found, call, i, enzyme_ctx)
            T <: types[place] && push!(from_error, T)
        end
        isempty(from_error) && continue
        push!(places, place)
        push!(choices, from_error)
    end
    (isempty(places) || prod(length, choices) > MAX_POSSIBLE_CALLS) && return calls
    for chosen in Iterators.product(choices...)
        for (place, T) in zip(places, chosen)
            signature[place] = types[place] = T
        end
        C = known_call_type(call, enzyme_ctx, signature, types)
        C === nothing || C in calls || rule_call_result(C, enzyme_ctx) === Union{} || push!(calls, C)
    end
    return calls
end

# The same as `rule_call_type` with the `signature` and the `types` of all that `call` gets.
function known_call_type(
        call::LLVM.CallInst, enzyme_ctx::EnzymeContext, signature::Vector{Any}, types::Vector{Any},
    )::Union{Nothing, Type}
    F = types[1]
    F === Any && return nothing
    # Without all types, a call of a builtin stays what it is.
    if F <: Core.Builtin
        # `invoke` names the types itself.
        named = F === typeof(Core.invoke) && length(types) > 2 && types[2] !== Any && signature[3] <: KnownArgument
        return named || !(Any in types) ? RuleCall{Tuple{signature...}, Nothing} : nothing
    end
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

# The type of what the `RuleCall` of type `C` returns, `Union{}` if it always throws.
rule_call_result(@nospecialize(C::Type), enzyme_ctx::EnzymeContext)::Type = Core.Compiler.return_type(
    Tuple{typeof(rule_result), C, ntuple(Returns(Any), length(C.parameters[1].parameters))...}, enzyme_ctx.world,
)

# The only method that a call with the signature `types` can reach. The derivative is compiled again once there may be another.
function rule_method(@nospecialize(types::Type), enzyme_ctx::EnzymeContext)::Union{Nothing, Method}
    world = enzyme_ctx.world
    match = reached_method(types, world)
    match === nothing && return nothing
    add_method_set_edge!(enzyme_ctx.edges, types, world, Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt)))
    return match.method
end

# The method instance that `call` names, if it is a call of `jl_invoke`.
function invoked_instance(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Union{Nothing, Core.MethodInstance}
    called_function_name(call) == "julia.call2" || return nothing
    known, mi = absint(call.arguments[2], enzyme_ctx)
    mi = known ? unbind(mi) : nothing
    return isa(mi, Core.MethodInstance) ? mi : nothing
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

Give the checks that follow a copy of `mod` (`EnzymeContext.rule_bodies`), in which the calls that Julia resolves at run
time in the functions of custom rules are direct calls of the methods that they reach, where these are known. This is for
the calls that get an object of a `Const` argument that `mark_constant_storage!` checks, and may write to it or return a
part of it (`may_change_in_rule`). Without one, there is no copy. The other arguments are those of that function.
"""
function resolve_rule_dispatches!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE},
        read_later::Vector{Pair{Int, Tuple}}, only_read_later::Bool, mode::API.CDerivativeMode,
    )::Nothing
    dispatches_in_rule(mod) || return nothing
    constants = Int[]
    for (n, (p, act)) in enumerate(zip(primalf.parameters, args_activity))
        (act == API.DFT_CONSTANT && holds_pointer(p.value_type)) || continue
        only_read_later && isempty(read_places(read_later, n)) || push!(constants, n)
    end
    isempty(rule_dispatches(primalf, constants).calls) && return nothing
    enzyme_ctx = enzyme_context()
    # The copy is no part of what this compilation links.
    nested_cache = copy(enzyme_ctx.nested_cache)
    imported_thunks = copy(enzyme_ctx.imported_thunks)
    bodies = copy(mod)
    primal = bodies.functions[primalf.name]
    functions = Dict{Type, Union{Nothing, String}}()
    guessed = Dict{LLVM.CallInst, Vector{Type}}()
    for _ in 1:MAX_RULE_DISPATCH_ROUNDS
        changed = false
        found = rule_dispatches(primal, constants)
        for call in found.calls
            T = rule_call_type(call, enzyme_ctx)
            if T !== nothing
                fn = rule_call_function!(functions, mode, bodies, T)
                # The code of the method can itself have the same call, if Julia does not know the method there either.
                if fn !== nothing && call.parent.parent != fn && call_directly!(call, fn)
                    delete!(guessed, call)
                    changed = true
                end
                continue
            end
            for C in possible_calls(call, enzyme_ctx, found)
                known = get!(Vector{Type}, guessed, call)
                C in known && continue
                push!(known, C)
                fn = rule_call_function!(functions, mode, bodies, C)
                changed |= fn !== nothing && call.parent.parent != fn && call_directly!(call, fn; beside = true)
            end
        end
        changed || break
    end
    enzyme_ctx.nested_cache = nested_cache
    enzyme_ctx.imported_thunks = imported_thunks
    enzyme_ctx.rule_bodies = bodies
    return nothing
end

# The function whose body says what `fn` does in a custom rule (`resolve_rule_dispatches!`).
function rule_body(fn::LLVM.Function)::LLVM.Function
    bodies = enzyme_context().rule_bodies
    bodies === nothing && return fn
    functions = (bodies::LLVM.Module).functions
    # What came into the module after the copy was made is not there.
    return haskey(functions, fn.name) ? functions[fn.name] : fn
end

# The function whose body a walk with `summaries` reads for what `fn` does.
walked_body(fn::LLVM.Function, summaries::StorageSummaries)::LLVM.Function =
    summaries.pass == SECOND_PASS && has_own_shadows(fn) ? rule_body(fn) : fn

function forget_rule_bodies!(enzyme_ctx::EnzymeContext)::Nothing
    bodies = enzyme_ctx.rule_bodies
    bodies === nothing && return nothing
    enzyme_ctx.rule_bodies = nothing
    dispose(bodies::LLVM.Module)
    return nothing
end

# The calls in question, in the order in which the walk meets them.
function rule_dispatches(primalf::LLVM.Function, constants::Vector{Int})::RuleDispatches
    found = RuleDispatches()
    summaries = StorageSummaries(true; rule_dispatches = found)
    for n in constants
        empty!(found.held)
        storage_use(LLVM.Value[primalf.parameters[n]], primalf, nothing, summaries)
    end
    unique!(found.calls)
    return found
end

# The function in `mod` that has the code of the `RuleCall` of type `T`, or `nothing`. `functions` keeps the names.
function rule_call_function!(
        functions::Dict{Type, Union{Nothing, String}}, mode::API.CDerivativeMode, mod::LLVM.Module, @nospecialize(T::Type),
    )::Union{Nothing, LLVM.Function}
    haskey(functions, T) || (functions[T] = rule_call_function!(mode, mod, T, length(T.parameters[1].parameters)))
    name = functions[T]
    return name === nothing ? nothing : mod.functions[name]
end

# The name of the function in `mod` that has the code of `T`, a `RuleCall` for `n` operands, or `nothing` if Enzyme cannot
# compile it. The program only runs it if the rule does, and does not need it here.
function rule_call_function!(
        mode::API.CDerivativeMode, mod::LLVM.Module, @nospecialize(T::Type), n::Int,
    )::Union{Nothing, String}
    enzyme_ctx = enzyme_context()
    pending = enzyme_ctx.modules_to_link
    nlinked = length(pending)
    nested_cache = copy(enzyme_ctx.nested_cache)
    imported_thunks = copy(enzyme_ctx.imported_thunks)
    name = try
        nested_codegen!(mode, mod, T.instance, Tuple{ntuple(Returns(Any), n)...}).name
    catch err
        err isa InvalidIRError || rethrow()
        # What was made for it is not linked.
        enzyme_ctx.nested_cache = nested_cache
        enzyme_ctx.imported_thunks = imported_thunks
        nothing
    end
    # The module of that function is the last one, after those that its own code needs.
    while length(pending) > nlinked
        other = pop!(pending)
        if name === nothing
            dispose(other)
            continue
        end
        haskey(other.functions, name) && type_rule_operands!(other.functions[name], T)
        type_rule_memory!(other, enzyme_ctx)
        LLVM.link!(mod, other)
    end
    return name
end

# Tell the parameters of `fn`, the code of the `RuleCall` `T`, the types of the objects that they get. To Julia, each is
# an object of any type.
function type_rule_operands!(fn::LLVM.Function, @nospecialize(T::Type))::Nothing
    signature = (T.parameters[1]::DataType).parameters
    length(fn.parameters) == length(signature) || return nothing
    for (i, S) in enumerate(signature)
        isconcretetype(S) && !(S <: KnownArgument) || continue
        attributes = fn.parameter_attributes[i]
        push!(attributes, StringAttribute("enzymejl_parmtype", string(convert(UInt, unsafe_to_pointer(S)))))
        push!(attributes, StringAttribute("enzymejl_parmtype_ref", string(UInt(GPUCompiler.MUT_REF))))
    end
    return nothing
end

# Mark what the code in `mod` moves with its type, as in the differentiated code. On Julia 1.12, LLVM copies a number out
# of an object as an integer, and only the type of the memory says that it is one (`moves_number`).
function type_rule_memory!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Nothing
    dl = mod.datalayout
    for fn in mod.functions, bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.LoadInst) || isa(inst, LLVM.StoreInst)
            types = loadstore_entries(enzyme_ctx.world, inst, dl, enzyme_ctx)
            types === nothing || (inst.metadata["enzyme_truetype"] = fullmd_entries_to_md(types))
        elseif isa(inst, LLVM.CallInst) && is_block_copy(inst)
            types = copy_truetype(enzyme_ctx.world, inst, enzyme_ctx)
            types === nothing || (inst.metadata["enzyme_truetype"] = types)
            copy_without_derivative(enzyme_ctx.world, inst, enzyme_ctx) &&
                (inst.metadata[COPY_WITHOUT_DERIVATIVE] = MDNode(LLVM.Metadata[]))
        end
    end
    return nothing
end

# Call `fn`, the code of a `RuleCall`, in the place of `call`. Returns whether it takes and returns the same, or never returns.
# With `beside`, `call` stays: `fn` is only what it may call, so what both return goes on. What `call` reads, as it is not known,
# is then from before `fn` writes.
function call_directly!(call::LLVM.CallInst, fn::LLVM.Function; beside::Bool = false)::Bool
    first, builtin = rule_dispatch_operands(call)::Tuple{Int, Union{Nothing, Core.Builtin}}
    args = LLVM.Value[]
    # `RuleCall` ignores an operand that it knows.
    builtin === nothing || push!(args, LLVM.null(call.value_type))
    for i in first:length(call.arguments)
        push!(args, call.arguments[i])
    end
    never_returns = isa(fn.function_type.return_type, LLVM.VoidType)
    (never_returns ? matches_parameters(args, fn.function_type) : matches_call_signature(args, fn.function_type, call)) || return false
    B = IRBuilder()
    position!(B, LLVM.before(beside ? LLVM.next(call) : call))
    B.debug_location = call.debug_location
    direct = call!(B, fn.function_type, fn, args)
    direct.callconv = fn.callconv
    if beside && !never_returns
        either = select!(B, LLVM.UndefValue(LLVM.Int1Type()), direct, call)
        replace_uses!(call, either)
        either.operands[3] = call
    end
    dispose(B)
    beside && return true
    replace_uses!(call, never_returns ? LLVM.null(call.value_type) : direct)
    erase!(call)
    return true
end
