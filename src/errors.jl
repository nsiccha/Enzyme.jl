const VERBOSE_ERRORS = Ref(false)

"""
    EnzymeError

Common supertype for Enzyme-specific errors.

This type is made public so that downstream packages can add custom [error hints](https://docs.julialang.org/en/v1/base/base/#Base.Experimental.register_error_hint) for the most common exceptions thrown by Enzyme.
"""
abstract type EnzymeError <: Base.Exception end

abstract type CompilationException <: EnzymeError end

function pretty_print_mi(mi, io = stdout; digit_align_width = 1)
    spec = mi.specTypes.parameters
    ft = spec[1]
    arg_types_param = spec[2:end]
    f_is_function = false
    kwargs = []
    if ft === typeof(Core.kwcall) && length(arg_types_param) >= 2 && arg_types_param[1] <: NamedTuple
        ft = arg_types_param[2]
        kwt = arg_types_param[1]
        arg_types_param = arg_types_param[3:end]
        keys = kwt.parameters[1]::Tuple
        kwargs = Any[(keys[i], fieldtype(kwt, i)) for i in eachindex(keys)]
    end

    Base.show_signature_function(io, ft)
    Base.show_tuple_as_call(io, :function, Tuple{arg_types_param...}; hasfirst = false, kwargs = isempty(kwargs) ? nothing : kwargs)

    m = mi.def

    modulecolor = :light_black
    tv, decls, file, line = Base.arg_decl_parts(m)
    #if m.sig <: Tuple{Core.Builtin, Vararg}
    #    file = "none"
    #    line = 0
    #end

    if !(get(io, :compact, false)::Bool) # single-line mode
        println(io)
        digit_align_width += 4
    end

    # module & file, re-using function from errorshow.jl
    return Base.print_module_path_file(io, Base.parentmodule(m), string(file), line; modulecolor, digit_align_width)
end

using InteractiveUtils

function code_typed_helper(mi::Core.MethodInstance, world::UInt, mode::Enzyme.API.CDerivativeMode = Enzyme.API.DEM_ReverseModeCombined; interactive::Bool = false, kwargs...)
    CT = @static if VERSION >= v"1.11.0-DEV.1552"
        EnzymeCacheToken(
            (GPUCompiler.GLOBAL_METHOD_TABLE,),
            world,
            mode == API.DEM_ForwardMode,
            mode != API.DEM_ForwardMode,
            true
        )
    else
        if mode == API.DEM_ForwardMode
            GLOBAL_FWD_CACHE
        else
            GLOBAL_REV_CACHE
        end
    end

    interp = Enzyme.Compiler.Interpreter.EnzymeInterpreter(CT, nothing, world, mode, true)

    sig = mi.specTypes  # XXX: can we just use the method instance?
    return if interactive
        # call Cthulhu without introducing a dependency on Cthulhu
        mod = get(Base.loaded_modules, Cthulhu, nothing)
        mod === nothing && error("Interactive code reflection requires Cthulhu; please install and load this package first.")
        descend_code_typed = getfield(mod, :descend_code_typed)
        descend_code_typed(sig; interp, kwargs...)
    else
        Base.code_typed_by_type(sig; interp, kwargs...)
    end
end

struct EnzymeRuntimeException <: EnzymeError
    msg::Cstring
end

function Base.showerror(io::IO, ece::EnzymeRuntimeException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "EnzymeRuntimeException: Enzyme execution failed.\n")
    msg = Base.unsafe_string(ece.msg)
    return print(io, msg, '\n')
end

struct EnzymeRuntimeExceptionMI <: EnzymeError
    msg::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::EnzymeRuntimeExceptionMI; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::EnzymeRuntimeExceptionMI)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "EnzymeRuntimeException: Enzyme execution failed within\n")
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": catch this exception as `err` and call `code_typed(err)` to inspect the surrounding code.\n";
        color = :cyan,
    )
    println(io)
    msg = Base.unsafe_string(ece.msg)
    return print(io, msg, '\n')
end

abstract type CustomRuleError <: Base.Exception end

struct NonConstantKeywordArgException <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::NonConstantKeywordArgException; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::NonConstantKeywordArgException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "NonConstantKeywordArgException: Custom Rule for method was passed a differentiable keyword argument. Differentiable kwargs cannot currently be specified from within the rule system.\n")
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": Experimental utility Enzyme.EnzymeRules.inactive_kwarg will enable you to mark the keyword arguments as non-differentiable, if that is correct.";
        color = :cyan,
    )
    println(io)
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end

"""
    TypeArgumentRuleError

A custom rule has a `Const{Type{T}}` argument for a type argument `T`. On Julia 1.14 and
later, the annotation of a type argument is `Const{Core.TypeEgal{T}}`, and the rule does
not accept it. See `EnzymeCore.TypeEgal`.
"""
struct TypeArgumentRuleError <: CustomRuleError
    method::Method
    sig::Type
end

function Base.showerror(io::IO, ece::TypeArgumentRuleError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "TypeArgumentRuleError: the custom rule has a `Const{Type{T}}` argument for a type argument `T`.\n")
    print(io, "On Julia 1.14 and later, the annotation of a type argument is `Const{Core.TypeEgal{T}}`. The rule does not accept this annotation.\n")
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": In the rule, write `Const{EnzymeCore.TypeEgal{T}}` for a fixed type `T`. Write `Const{<:Type{T}}` if `T` is a type variable.";
        color = :cyan,
    )
    println(io)
    println(io)
    println(io, " rule: ", ece.method)
    return println(io, " call: ", ece.sig)
end

struct CallingConventionMismatchError{ST} <: CustomRuleError
    backtrace::ST
    mi::Core.MethodInstance
    world::UInt
end

function Base.showerror(io::IO, ece::CallingConventionMismatchError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "CallingConventionMismatchError: Enzyme hit an internal error trying to parse the julia calling convention definition for:\n")
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    println(io)
    if VERSION >= v"1.12"
        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": You are currently on Julia 1.12, which changed its calling convention. Tracking issue for Enzyme adapting to this new calling convention is https://github.com/EnzymeAD/Enzyme.jl/issues/2707.\n";
            color = :cyan,
        )
    else
        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
            color = :cyan,
        )
    end
    println(io)


    return if true || VERBOSE_ERRORS[]
        if ece.backtrace isa Cstring
            Base.println(io, Base.unsafe_string(ece.backtrace))
        else
            Base.println(io, ece.backtrace)
        end
    else
        print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
    end
end

InteractiveUtils.code_typed(ece::CallingConventionMismatchError; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

struct ForwardRuleReturnError{C, RT, fwd_RT} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::ForwardRuleReturnError; kwargs...) = code_typed_helper(ece.mi, ece.world, Enzyme.API.DEM_ForwardMode; kwargs...)

function Base.showerror(io::IO, ece::ForwardRuleReturnError{C, RT, fwd_RT}) where {C, RT, fwd_RT}
    ExpRT = EnzymeRules.forward_rule_return_type(C, RT)
    @assert ExpRT != fwd_RT
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end

    RealRt = eltype(RT)

    hint = nothing

    width = EnzymeRules.width(C)

    desc = if EnzymeRules.needs_primal(C) && EnzymeRules.needs_shadow(C)
        if width == 1
            if !(fwd_RT <: Duplicated)
                if fwd_RT <: BatchDuplicated
                    hint = "For width 1, the return type should be a Duplicated, not BatchDuplicated"
                elseif fwd_RT <: RealRt
                    hint = "Both primal and shadow need to be returned"
                else
                    hint = "Return type should be a Duplicated"
                end
            elseif eltype(fwd_RT) <: RealRt
                hint = "Expected the abstract type $RealRt for primal/shadow, you returned $(eltype(fwd_RT)). Even though $(eltype(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "The type within your Duplicated $(eltype(fwd_RT)) does not match the primal type $RealRt"
            end
        else
            if !(fwd_RT <: BatchDuplicated)
                if fwd_RT <: BatchDuplicated && EnzymeCore.batch_size(fwd_RT) != width
                    hint = "Mismatched batch size, expected batch size $width, found a BatchDuplicated of width $(EnzymeCore.batch_size(fwd_RT))"
                elseif fwd_RT <: Duplicated
                    hint = "For width $width, the return type should be a BatchDuplicated, not a Duplicated"
                elseif fwd_RT <: RealRt
                    hint = "Both primal and shadow need to be returned"
                else
                    hint = "Return type should be a BatchDuplicated"
                end
            elseif eltype(fwd_RT) <: RealRt
                hint = "Expected the abstract type $RealRt for primal/shadow, you returned $(eltype(fwd_RT)). Even though $(eltype(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "The type within your BatchDuplicated $(eltype(fwd_RT)) does not match the primal type $RealRt"
            end
        end
        "primal and shadow configuration"
    elseif EnzymeRules.needs_primal(C) && !EnzymeRules.needs_shadow(C)
        if fwd_RT <: BatchDuplicated || fwd_RT <: Duplicated
            hint = "Shadow was not requested, you should only return the primal"
        elseif fwd_RT <: (NTuple{N, <:RealRt} where {N})
            hint = "You appear to be returning a tuple of shadows, but only the primal was requested"
        elseif fwd_RT <: RealRt
            hint = "Expected the abstract type $RealRt for primal, you returned $fwd_RT. Even though $(fwd_RT) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
        else
            hint = "Your return type does not match the primal type $RealRt"
        end

        "primal-only configuration"
    elseif !EnzymeRules.needs_primal(C) && EnzymeRules.needs_shadow(C)
        if fwd_RT <: BatchDuplicated || fwd_RT <: Duplicated
            hint = "Primal was not requested, you should only return the shadow"
        elseif width == 1
            if fwd_RT <: (NTuple{N, <:RealRt} where {N})
                hint = "You look to be returning a tuple of shadows, when the batch size is 1"
            elseif fwd_RT <: RealRt
                hint = "Expected the abstract type $RealRt for shadow, you returned $fwd_RT. Even though $(fwd_RT) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "Your return type does not match the shadow type $RealRt"
            end
        else
            if !(fwd_RT <: NTuple)
                hint = "Configuration required batch size $width, which requires returning a tuple of shadows"
            elseif !(fwd_RT <: NTuple{width, <:Any})
                hint = "Did not return a tuple of shadows of the right size, expected a tuple of size $width"
            elseif eltype(fwd_RT) <: RealRt
                hint = "Expected the abstract type $RealRt for each shadow in the tuple to create $ExpRT, you returned $(eltype(fwd_RT)) as the eltype of your tuple ($fwd_RT). Even though $(eltype(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "Your return type does not match the batched shadow type $ExpRT"
            end
        end
        "shadow-only configuration"
    else
        @assert !EnzymeRules.needs_primal(C) && !EnzymeRules.needs_shadow(C)

        if fwd_RT <: BatchDuplicated || fwd_RT <: Duplicated
            hint = "Neither primal nor shadow were requested, you should return nothing, not both the primal and shadow"
        elseif fwd_RT <: (NTuple{N, <:RealRt} where {N})
            hint = "You appear to be returning a tuple of shadows, but neither primal nor shadow were requested"
        elseif fwd_RT <: RealRt && width == 1
            hint = "You appear to be returning a primal or shadow, but neither were requested"
        elseif fwd_RT <: RealRt
            hint = "You appear to be returning a primal, but it was not requested"
        else
            hint = "You should return nothing"
        end

        "neither primal nor shadow configuration"
    end

    print(io, "ForwardRuleReturnError: Incorrect return type for $desc of forward custom rule with width $width of a function which returned $(eltype(RealRt)):\n")
    print(io, "  found    : ", fwd_RT, "\n")
    print(io, "  expected : ", ExpRT, "\n")
    println(io)
    print(io, "For more information see `EnzymeRules.forward_rule_return_type`\n")
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": ", hint;
        color = :cyan,
    )
    println(io)
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
        color = :cyan,
    )
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end


struct AugmentedRuleReturnError{C, RT, aug_RT} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::AugmentedRuleReturnError; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::AugmentedRuleReturnError{C, RT, fwd_RT}) where {C, RT, fwd_RT}
    ExpRT = EnzymeRules.augmented_rule_return_type(C, RT, Any)
    @assert ExpRT != fwd_RT
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end

    width = EnzymeRules.width(C)

    RealRt = eltype(RT)

    primal_found = nothing
    shadow_found = nothing

    hint = nothing

    desc = if EnzymeRules.needs_primal(C) && EnzymeRules.needs_shadow(C)
        if !(fwd_RT <: EnzymeRules.AugmentedReturn)
            hint = "Return should be a struct of type EnzymeRules.AugmentedReturn"
        elseif fwd_RT isa UnionAll && (fwd_RT.body isa UnionAll || fwd_RT.body.parameters[1] isa TypeVar || fwd_RT.body.parameters[2] isa TypeVar)
            hint = "Return is a UnionAll, not a concrete type, try explicitly returning a single value of type EnzymeRules.AugmentedReturn{PrimalType, ShadowType, CacheType} as follows\n  return EnzymeRules.augmented_rule_return_type(config, RA)(primal, shadow, cache)"
        elseif EnzymeRules.primal_type(fwd_RT) == Nothing
            hint = "Missing primal return"
        elseif EnzymeRules.shadow_type(fwd_RT) == Nothing
            hint = "Missing shadow return"
        elseif EnzymeRules.primal_type(fwd_RT) != RealRt
            if EnzymeRules.primal_type(fwd_RT) <: RealRt
                hint = "Expected the abstract type $RealRt for primal, you returned $(EnzymeRules.primal_type(fwd_RT)). Even though $(EnzymeRules.primal_type(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "Mismatched primal type $(EnzymeRules.primal_type(fwd_RT)), expected $RealRt"
            end
        elseif EnzymeRules.shadow_type(fwd_RT) != RealRt
            if width == 1
                if EnzymeRules.shadow_type(fwd_RT) <: RealRt
                    hint = "Expected the abstract type $RealRt for shadow, you returned $(EnzymeRules.shadow_type(fwd_RT)). Even though $(EnzymeRules.shadow_type(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                elseif EnzymeRules.shadow_type(fwd_RT) <: (NTuple{N, <:RealRt} where {N})
                    hint = "Batch size was 1, expected a single shadow, not a tuple of shadows."
                else
                    hint = "Mismatched shadow type $(EnzymeRules.shadow_type(fwd_RT)), expected $(EnzymeRules.shadow_type(ExpRT))."
                end
            else
                if EnzymeRules.shadow_type(fwd_RT) <: RealRt
                    hint = "Batch size was $width, expected a tuple of shadows, not a single shadow."
                elseif EnzymeRules.shadow_type(fwd_RT) <: (NTuple{N, <:RealRt} where {N})
                    hint = "Expected the abstract type $RealRt for the element shadow type (for a batched shadow type $(EnzymeRules.shadow_type(ExpRT))), you returned $(eltype(EnzymeRules.shadow_type(fwd_RT))) as the element shadow type (batched to become $(EnzymeRules.shadow_type(fwd_RT)). Even though $(eltype(EnzymeRules.shadow_type(fwd_RT))) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                else
                    hint = "Mismatched shadow type $(EnzymeRules.shadow_type(fwd_RT)), expected $(EnzymeRules.shadow_type(ExpRT))."
                end
            end
        end

        "primal and shadow configuration"
    elseif EnzymeRules.needs_primal(C) && !EnzymeRules.needs_shadow(C)
        if !(fwd_RT <: EnzymeRules.AugmentedReturn)
            hint = "Return should be a struct of type EnzymeRules.AugmentedReturn"
        elseif EnzymeRules.primal_type(fwd_RT) == Nothing
            hint = "Missing primal return"
        elseif EnzymeRules.shadow_type(fwd_RT) != Nothing
            hint = "Shadow return was not requested"
        elseif EnzymeRules.primal_type(fwd_RT) != RealRt
            if EnzymeRules.primal_type(fwd_RT) <: RealRt
                hint = "Expected the abstract type $RealRt for primal, you returned $(EnzymeRules.primal_type(fwd_RT)). Even though $(EnzymeRules.primal_type(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
            else
                hint = "Mismatched primal type $(EnzymeRules.primal_type(fwd_RT)), expected $RealRt"
            end
        end

        "primal-only configuration"
    elseif !EnzymeRules.needs_primal(C) && EnzymeRules.needs_shadow(C)

        if !(fwd_RT <: EnzymeRules.AugmentedReturn)
            hint = "Return should be a struct of type EnzymeRules.AugmentedReturn"
        elseif EnzymeRules.primal_type(fwd_RT) != Nothing
            hint = "Primal was not requested"
        elseif EnzymeRules.shadow_type(fwd_RT) != RealRt
            if width == 1
                if EnzymeRules.shadow_type(fwd_RT) <: RealRt
                    hint = "Expected the abstract type $RealRt for shadow, you returned $(EnzymeRules.shadow_type(fwd_RT)). Even though $(EnzymeRules.shadow_type(fwd_RT)) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                elseif EnzymeRules.shadow_type(fwd_RT) <: (NTuple{N, <:RealRt} where {N})
                    hint = "Batch size was 1, expected a single shadow, not a tuple of shadows."
                else
                    hint = "Mismatched shadow type $(EnzymeRules.shadow_type(fwd_RT)), expected $(EnzymeRules.shadow_type(ExpRT))."
                end
            else
                if EnzymeRules.shadow_type(fwd_RT) <: RealRt
                    hint = "Batch size was $width, expected a tuple of shadows, not a single shadow."
                elseif EnzymeRules.shadow_type(fwd_RT) <: (NTuple{N, <:RealRt} where {N})
                    hint = "Expected the abstract type $RealRt for the element shadow type (for a batched shadow type $(EnzymeRules.shadow_type(ExpRT))), you returned $(eltype(EnzymeRules.shadow_type(fwd_RT))) as the element shadow type (batched to become $(EnzymeRules.shadow_type(fwd_RT)). Even though $(eltype(EnzymeRules.shadow_type(fwd_RT))) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                else
                    hint = "Mismatched shadow type $(EnzymeRules.shadow_type(fwd_RT)), expected $(EnzymeRules.shadow_type(ExpRT))."
                end
            end
        end

        "shadow-only configuration"
    else
        if !(fwd_RT <: EnzymeRules.AugmentedReturn)
            hint = "Return should be a struct of type EnzymeRules.AugmentedReturn"
        elseif EnzymeRules.primal_type(fwd_RT) != Nothing
            hint = "Primal was not requested"
        elseif EnzymeRules.shadow_type(fwd_RT) != Nothing
            hint = "Shadow return was not requested"
        end

        @assert !EnzymeRules.needs_primal(C) && !EnzymeRules.needs_shadow(C)
        "neither primal nor shadow configuration"
    end

    print(io, "AugmentedRuleReturnError: Incorrect return type for $desc of augmented_primal custom rule with width $width of a function which returned $(eltype(RealRt)):\n")
    print(io, "  found    : ", fwd_RT, "\n")
    print(io, "  expected : ", ExpRT, "\n")
    println(io)
    print(io, "For more information see `EnzymeRules.augmented_rule_return_type`\n")
    println(io)
    if hint !== nothing
        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": ", hint;
            color = :cyan,
        )
        println(io)
    end
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
        color = :cyan,
    )
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end


struct ReverseRuleReturnError{C, ArgAct, rev_RT} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::ReverseRuleReturnError; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::ReverseRuleReturnError{C, ArgAct, rev_RT}) where {C, ArgAct, rev_RT}
    width = EnzymeRules.width(C)
    Tys = (
        A <: Active ? (width == 1 ? eltype(A) : NTuple{Int(width), eltype(A)}) : Nothing for A in ArgAct.parameters
    )
    ExpRT = Tuple{Tys...}
    @assert ExpRT != rev_RT
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end

    hint = nothing

    if !(rev_RT <: Tuple)
        hint = "Return type should be a tuple with one element for each argument"
    elseif length(rev_RT.parameters) != length(ExpRT.parameters)
        hint = "Returned tuple should have one result for each argument, had $(length(rev_RT.parameters)) elements, expected $(length(ExpRT.parameters))"
    else
        for i in 1:length(ArgAct.parameters)
            if ExpRT.parameters[i] == rev_RT.parameters[i]
                continue
            end
            if ExpRT.parameters[i] === Nothing
                hint = "Tuple return mismatch at index $i, argument of type $(ArgAct.parameters[i]) corresponds to return of nothing (only Active inputs have returns)"
                break
            end

            if rev_RT.parameters[i] === Nothing
                hint = "Tuple return mismatch at index $i, argument of type $(ArgAct.parameters[i]) corresponds to return of $(ExpRT.parameters[i]), found nothing (Active inputs have returns)"
                break
            end

            if width == 1

                if rev_RT.parameters[i] <: (NTuple{N, ExpRT.parameters[i]} where {N})
                    hint = "Tuple return mismatch at index $i, returned a tuple of results when expected just one of type $(ExpRT.parameters[i])."
                    break
                end

                if rev_RT.parameters[i] <: ExpRT.parameters[i]
                    hint = "Tuple return mismatch at index $i, expected the abstract type $(ExpRT.parameters[i]), you returned $(rev_RT.parameters[i]). Even though $(rev_RT.parameters[i]) <: $(ExpRT.parameters[i]), rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                    break
                end

            else

                if !(rev_RT.parameters[i] <: NTuple)
                    hint = "Tuple return mismatch at index $i, returned a single result of type $(rev_RT.parameters[i]) for a batched configuration of width $width, expected an inner tuple for each batch element."
                    break
                end

                if eltype(rev_RT.parameters[i]) <: eltype(ExpRT.parameters[i])
                    hint = "Tuple return mismatch at index $i, expected the abstract type $(eltype(ExpRT.parameters[i])) (here batched to form $(ExpRT.parameters[i])), you returned $(eltype(rev_RT.parameters[i])) (batched to form $(eltype(rev_RT.parameters[i]))). Even though $(eltype(rev_RT.parameters[i])) <: $(eltype(ExpRT.parameters[i])), rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
                    break
                end
            end

            hint = "Tuple return mismatch at index $i, argument of type $(ArgAct.parameters[i]) corresponds to returning type $(ExpRT.parameters[i]), you returned $(rev_RT.parameters[i])."
            break
        end
    end
    @assert hint !== nothing

    print(io, "ReverseRuleReturnError: Incorrect return type for reverse custom rule with width $(EnzymeRules.width(C)):\n")
    print(io, "  found    : ", rev_RT, "\n")
    print(io, "  expected : ", ExpRT, "\n")
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": ", hint;
        color = :cyan,
    )
    println(io)
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
        color = :cyan,
    )
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end

# `Dropped` is false when Enzyme cannot call the rule for such a return at all,
# and true when a number of the result received a derivative that is not zero
# and the rule's `reverse` method takes the return only as a type.
struct MixedReturnException{RT, Dropped} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::MixedReturnException; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::MixedReturnException{RT, Dropped}) where {RT, Dropped}
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    if Dropped
        print(io, "MixedReturnException: Custom Rule for method returns type $(RT), which holds numbers beside references. A number of this result received a derivative that is not zero, and the rule's `EnzymeRules.reverse` method takes the return only as a type, so it would drop that derivative.\n")
        println(io)
        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": add a method `EnzymeRules.reverse(config, func, dret::Active, tape, args...)` (a batch takes `dret::NTuple{N, <:Active}`). Its `dret.val` has the result's type: the references are the shadows `augmented_primal` returned, and the numbers are their derivatives.\n";
            color = :cyan,
        )
    else
        print(io, "MixedReturnException: Custom Rule for method returns type $(RT), which has mixed internal activity types. This is not presently supported.\n")
    end
    print(io, "See https://enzyme.mit.edu/julia/stable/faq/#Mixed-activity for more information.\n")
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
        color = :cyan,
    )
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end


struct UnionSretReturnException{RT} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::UnionSretReturnException; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::UnionSretReturnException{RT}) where {RT}
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "UnionSretReturnException: Custom Rule for method returns type $(RT), which is a union has an sret layout calling convention. This is not presently supported.\n")
    print(io, "Please open an issue if you hit this.")
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
        color = :cyan,
    )
    println(io)
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end

struct NonInferredActiveReturn <: CompilationException
    actualRetType::Type
    rettype::Type
end

function Base.showerror(io::IO, ece::NonInferredActiveReturn)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "NonInferredActiveReturn: Enzyme compilation failed.\n")
    println(io, " Called reverse-mode autodiff with return activity $(ece.rettype), which had a different setting of Base.allocatedinline from the actual return type $ece.actualRetType. This is not presently supported (but open an issue).")

    return if ece.actualRetType <: eltype(ece.rettype)
        newRT = if ece.rettype <: Active
            Active{ece.actualRetType}
        elseif ece.rettype <: MixedDuplicated
            MixedDuplicated{ece.actualRetType}
        elseif ece.rettype <: BatchMixedDuplicated
            BatchMixedDuplicated{ece.actualRetType, batch_size(ece.rettype)}
        else
            throw(AssertionError("Unexpected Activity $(ece.rettype)"))
        end

        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": You can avoid this error by explicitly setting the return activity as $newRT";
            color = :cyan,
        )
    end
end

struct NoDerivativeException <: CompilationException
    msg::String
    ir::Union{Nothing, String}
    bt::Union{Nothing, Vector{StackTraces.StackFrame}}
end

function Base.showerror(io::IO, ece::NoDerivativeException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "NoDerivativeException: Enzyme compilation failed.\n")
    if ece.ir !== nothing
        if VERBOSE_ERRORS[]
            print(io, "Current scope: \n")
            print(io, ece.ir)
        else
            print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
        end
    end
    if occursin("cannot handle unknown binary operator", ece.msg)
        for msg in split(ece.msg, '\n')
            if occursin("cannot handle unknown binary operator", msg)
                print('\n', msg, '\n')
            end
        end
    else
        print(io, '\n', ece.msg, '\n')
    end
    return if ece.bt !== nothing
        Base.show_backtrace(io, ece.bt)
        println(io)
    end
end

struct IllegalTypeAnalysisException <: CompilationException
    msg::String
    mi::Union{Nothing, Core.MethodInstance}
    world::Union{Nothing, UInt}
    sval::String
    ir::Union{Nothing, String}
    bt::Union{Nothing, Vector{StackTraces.StackFrame}}
end

function Base.showerror(io::IO, ece::IllegalTypeAnalysisException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.\n")
    if VERSION >= v"1.12" && VERSION < v"1.12.5"
        printstyled(io, "Hint:"; bold = true, color = :cyan)
        printstyled(
            io,
            ": You are using Julia $(VERSION) which is known as a source of this error. This will be fixed in Julia 1.12.5. Either use Julia 1.10, 1.11, or wait for Julia 1.12.5.\nTo track the release progress, see https://github.com/JuliaLang/julia/pull/60612.";
            color = :cyan,
        )
        print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
    else
        print(io, " This usually indicates the use of a Union type, which is not fully supported with Enzyme.API.strictAliasing set to true [the default].\n")
        print(io, " Ideally, remove the union (which will also make your code faster), or try setting Enzyme.API.strictAliasing!(false) before any autodiff call.\n")
        print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
        if ece.mi !== nothing
            print(io, "Failure within method:\n")
            println(io)
            pretty_print_mi(ece.mi, io)
            println(io)
            println(io)
            printstyled(io, "Hint"; bold = true, color = :cyan)
            printstyled(
                io,
                ": catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\nIf you have Cthulhu.jl loaded you can also use `code_typed(err; interactive = true)` to interactively introspect the code.\n";
                color = :cyan,
            )
        end
    end

    if VERBOSE_ERRORS[]
        if ece.ir !== nothing
            print(io, "Current scope: \n")
            print(io, ece.ir)
        end
        print(io, "\n Type analysis state: \n")
        write(io, ece.sval)
        print(io, '\n', ece.msg, '\n')
    end
    return if ece.bt !== nothing
        print(io, "\nCaused by:")
        Base.show_backtrace(io, ece.bt)
        println(io)
    end
end

function InteractiveUtils.code_typed(ece::IllegalTypeAnalysisException; kwargs...)
    mi = ece.mi
    if mi === nothing
        throw(AssertionError("code_typed(::IllegalTypeAnalysisException; interactive::Bool=false, kwargs...) not supported for error without mi"))
    end
    world = ece.world::UInt
    mode = Enzyme.API.DEM_ReverseModeCombined
    return code_typed_helper(ece.mi, ece.world; kwargs...)
end

struct IllegalFirstPointerException <: CompilationException
    msg::String
    ir::Union{Nothing, String}
    bt::Union{Nothing, Vector{StackTraces.StackFrame}}
end

function Base.showerror(io::IO, ece::IllegalFirstPointerException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "IllegalFirstPointerException: Enzyme compilation failed due to an internal error (first pointer exception).\n")
    print(io, " Please open an issue with the code to reproduce and full error log on github.com/EnzymeAD/Enzyme.jl\n")
    print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
    if VERBOSE_ERRORS[]
        if ece.ir !== nothing
            print(io, "Current scope: \n")
            print(io, ece.ir)
        end
    end
    print(io, '\n', ece.msg, '\n')
    return if ece.bt !== nothing
        Base.show_backtrace(io, ece.bt)
        println(io)
    end
end

struct EnzymeInternalError{MI, WT} <: CompilationException
    msg::String
    ir::Union{Nothing, String}
    bt::Union{Nothing, Vector{StackTraces.StackFrame}}
    mi::MI
    world::WT
end

function InteractiveUtils.code_typed(ece::EnzymeInternalError; interactive::Bool = false, kwargs...)
    mi = ece.mi
    if mi === nothing
        throw(AssertionError("code_typed(::EnzymeInternalError; interactive::Bool=false, kwargs...) not supported for error without mi"))
    end
    return code_typed_helper(ece.mi, ece.world; kwargs...)
end

function Base.showerror(io::IO, ece::EnzymeInternalError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "EnzymeInternalError: Enzyme compilation failed due to an internal error.\n")
    print(io, " Please open an issue with the code to reproduce and full error log on github.com/EnzymeAD/Enzyme.jl\n")
    print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
    if VERBOSE_ERRORS[]
        if ece.ir !== nothing
            print(io, "Current scope: \n")
            print(io, ece.ir)
        end
        print(io, '\n', ece.msg, '\n')
    else
        for msg in split(ece.msg, '\n')
            if occursin("Illegal replace ficticious phi for", msg)
                print('\n', msg, '\n')
            end
        end
    end

    if ece.mi !== nothing
        print(io, "Failure within method:\n")
        println(io)
        pretty_print_mi(ece.mi, io)
        println(io)
        println(io)

        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": catch this exception as `err` and call `code_typed(err)` to inspect the surrounding code.\n";
            color = :cyan,
        )
    end

    return if ece.bt !== nothing
        Base.show_backtrace(io, ece.bt)
        println(io)
    end

end

struct EnzymeMutabilityException <: EnzymeError
    msg::Cstring
end

struct EnzymeExceptionPayloadError <: EnzymeError end

function Base.showerror(io::IO, err::EnzymeExceptionPayloadError)
    return print(
        io, "Enzyme cannot differentiate floating-point data read from a caught exception. ",
        "Keep the value in a variable and read that variable in the catch block."
    )
end

# Enzyme cannot follow what a `try` changed before an exception.
struct EnzymeCaughtExceptionError <: EnzymeError
    # Whether Forward raised it.
    forward::Bool
end
EnzymeCaughtExceptionError() = EnzymeCaughtExceptionError(false)

function Base.showerror(io::IO, ece::EnzymeCaughtExceptionError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    if ece.forward
        print(
            io, "EnzymeCaughtExceptionError: Forward mode cannot compute this derivative. A `try` changed a",
            " variable or an array before an exception ended it, and Enzyme cannot tell which `catch` runs next.\n"
        )
    else
        print(
            io, "EnzymeCaughtExceptionError: Reverse mode cannot compute this gradient. A `try` changed a",
            " variable or an array before an exception ended it, and the result may depend on that change.",
            " Enzyme can undo such a change, but not if the exception came from inside a loop in the `try`,",
            " or from a function that had already changed the array itself.\n"
        )
    end
    printstyled(io, "Hint"; bold = true, color = :cyan)
    return printstyled(
        io, ": don't change in the `try` what the code after the exception uses. For example, compute",
        " `t = f(x)` in the `try` and add `t` after it.", ece.forward ? "" : " Or use `Forward`.", "\n"; color = :cyan,
    )
end

# `set_atomic_add(mode, false)` on a function that starts or waits for work on other threads
struct EnzymeAtomicAddError <: EnzymeError
    call::String
    mi::Core.MethodInstance
end

function Base.showerror(io::IO, ece::EnzymeAtomicAddError)
    return print(
        io, "EnzymeAtomicAddError: set_atomic_add(mode, false) was used, but ", ece.mi.specTypes,
        " starts or waits for work on other threads (it calls ", ece.call, "), so its shadow",
        " accumulation must be atomic. Use the default setting (nothing) or true for this",
        " function. The bodies of threaded loops and tasks and dynamically dispatched callees",
        " are compiled on their own and keep the default.\n"
    )
end

# `Timer(f, seconds)` with an `f` that has data with a derivative
struct EnzymeTimerCallbackError <: EnzymeError end

function Base.showerror(io::IO, ece::EnzymeTimerCallbackError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(
        io, "EnzymeTimerCallbackError: Enzyme cannot differentiate `Timer(f, seconds)` if `f` uses data with a",
        " derivative. Julia calls `f` later in a task of its own, and Enzyme cannot tell which code runs after it.\n"
    )
    printstyled(io, "Hint"; bold = true, color = :cyan)
    return printstyled(
        io, ": start the task yourself and wait for it, as in `t = Threads.@spawn (sleep(seconds); f())` and",
        " `wait(t)`.\n"; color = :cyan,
    )
end

# `Base.invoke_in_world(world, f, args...)` with a world from before Enzyme was loaded
struct EnzymeWorldAgeError <: EnzymeError
    world::UInt
    loaded::UInt
end

function Base.showerror(io::IO, ece::EnzymeWorldAgeError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(
        io, "EnzymeWorldAgeError: Enzyme cannot differentiate a function that `Base.invoke_in_world` calls in world ",
        ece.world, ", because Enzyme was loaded later, in world ", ece.loaded, ". The derivative has to run in the",
        " same world as the function, and Enzyme's own methods do not exist there.\n"
    )
    printstyled(io, "Hint"; bold = true, color = :cyan)
    return printstyled(io, ": load Enzyme before the code that records the world.\n"; color = :cyan)
end

function Base.showerror(io::IO, ece::EnzymeMutabilityException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    msg = Base.unsafe_string(ece.msg)
    return print(io, "EnzymeMutabilityException: ", msg, '\n')
end

struct EnzymeRuntimeActivityError{ST, MT, WT} <: EnzymeError
    msg::ST
    mi::MT
    world::WT
end

function Base.showerror(io::IO, ece::EnzymeRuntimeActivityError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    msg = if ece.msg isa Cstring
        Base.unsafe_string(ece.msg)
    else
        ece.msg
    end
    # Constant data used as temporary storage, data read through a constant name after it was
    # overwritten, or numbers stored through a caught error: runtime activity is no remedy, and
    # the message says what is (`constant_storage_message`, `overwritten_read_message`,
    # `caught_error_message`).
    if startswith(msg, CONSTANT_STORAGE_HEADLINE) || startswith(msg, OVERWRITTEN_READ_HEADLINE) ||
            startswith(msg, CAUGHT_ERROR_HEADLINE)
        print(io, "EnzymeRuntimeActivityError: ", msg, '\n')
        if ece.mi !== nothing
            print(io, "Failure within method:\n")
            println(io)
            pretty_print_mi(ece.mi, io)
            println(io)
        end
        return
    end
    println(io, "EnzymeRuntimeActivityError: Detected potential need for runtime activity.\n")
    println(io, "Constant memory is stored (or returned) to a differentiable variable and correctness cannot be guaranteed with static activity analysis.")
    println(
        io,
        "This might be due to the use of a constant variable as temporary storage for active memory (https://enzyme.mit.edu/julia/stable/faq/#faq-runtime-activity).",
    )
    println(
        io,
        "If Enzyme should be able to prove this use non-differentable, open an issue!",
    )
    println(io)
    println(io, "To work around this issue, either:")
    println(
        io,
        "   a) rewrite this variable to not be conditionally active (fastest performance, slower to setup), or",
    )
    println(
        io,
        "   b) set the Enzyme mode to turn on runtime activity (e.g. autodiff(set_runtime_activity(Reverse), ...) ). This will maintain correctness, but may slightly reduce performance.",
    )
    println(io)
    if ece.mi !== nothing
        print(io, "Failure within method:\n")
        println(io)
        pretty_print_mi(ece.mi, io)
        println(io)
        println(io)

        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": catch this exception as `err` and call `code_typed(err)` to inspect the surrounding code.\n";
            color = :cyan,
        )
    end
    println(io)
    return print(io, msg, '\n')
end

function InteractiveUtils.code_typed(ece::EnzymeRuntimeActivityError; interactive::Bool = false, kwargs...)
    mi = ece.mi
    if mi === nothing
        throw(AssertionError("code_typed(::EnzymeRuntimeActivityError; interactive::Bool=false, kwargs...) not supported for error without mi"))
    end
    return code_typed_helper(ece.mi, ece.world; kwargs...)
end

struct EnzymeNoTypeError{MT, WT} <: EnzymeError
    msg::Cstring
    mi::MT
    world::WT
end

function Base.showerror(io::IO, ece::EnzymeNoTypeError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "EnzymeNoTypeError: Enzyme cannot statically prove the type of a value being differentiated and risks a correctness error if it gets it wrong.\n")
    print(io, " Generally this shouldn't occur as Enzyme records type information from julia, but may be expected if you, for example, copy untyped data.\n")
    print(io, " or alternatively emit very large sized registers that exceed the maximum size of Enzyme's type analysis. If it seems reasonable to differentiate\n")
    print(io, " this code, open an issue! If the cause of the error is too large of a register, you can request Enzyme increase the size (https://enzyme.mit.edu/julia/dev/api/#Enzyme.API.maxtypeoffset!-Tuple{Any})\n")
    print(io, " or depth (https://enzyme.mit.edu/julia/dev/api/#Enzyme.API.maxtypedepth!-Tuple{Any}) of its type analysis.\n")
    print(io, " Alternatively, you can tell Enzyme to take its best guess from context with (https://enzyme.mit.edu/julia/dev/api/#Enzyme.API.looseTypeAnalysis!-Tuple{Any})\n")
    print(io, " All of these settings are global configurations that need to be set immediately after loading Enzyme, before any differentiation occurs.\n")
    print(io, " To toggle more information for debugging (needed for bug reports), set Enzyme.Compiler.VERBOSE_ERRORS[] = true (default false)\n")
    if VERBOSE_ERRORS[]
        msg = Base.unsafe_string(ece.msg)
        print(io, msg, '\n')
    end
    return if ece.mi !== nothing
        print(io, "Failure within method:\n")
        println(io)
        pretty_print_mi(ece.mi, io)
        println(io)
        println(io)
        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": catch this exception as `err` and call `code_typed(err)` to inspect the erroneous code.\n";
            color = :cyan,
        )
    end
end

function InteractiveUtils.code_typed(ece::EnzymeNoTypeError; interactive::Bool = false, kwargs...)
    mi = ece.mi
    if mi === nothing
        throw(AssertionError("code_typed(::EnzymeNoTypeError; interactive::Bool=false, kwargs...) not supported for error without mi"))
    end
    return code_typed_helper(ece.mi, ece.world; kwargs...)
end

struct EnzymeNoShadowError <: EnzymeError
    msg::Cstring
end

function Base.showerror(io::IO, ece::EnzymeNoShadowError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "EnzymeNoShadowError: Enzyme could not find shadow for value\n")
    msg = Base.unsafe_string(ece.msg)
    return print(io, msg, '\n')
end

struct EnzymeNoDerivativeError{MT, WT} <: EnzymeError
    msg::Cstring
    mi::MT
    world::WT
end

function InteractiveUtils.code_typed(ece::EnzymeNoDerivativeError; interactive::Bool = false, kwargs...)
    mi = ece.mi
    if mi === nothing
        throw(AssertionError("code_typed(::EnzymeNoDerivativeError; interactive::Bool=false, kwargs...) not supported for error without mi"))
    end
    return code_typed_helper(ece.mi, ece.world; kwargs...)
end

function Base.showerror(io::IO, ece::EnzymeNoDerivativeError)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    msg = Base.unsafe_string(ece.msg)
    print(io, "EnzymeNoDerivativeError: ", msg, '\n')

    return if ece.mi !== nothing
        print(io, "Failure within method:\n")
        println(io)
        pretty_print_mi(ece.mi, io)
        println(io)
        println(io)

        printstyled(io, "Hint"; bold = true, color = :cyan)
        printstyled(
            io,
            ": catch this exception as `err` and call `code_typed(err)` to inspect the surrounding code.\n";
            color = :cyan,
        )
    end
end

parent_scope(val::LLVM.Function, depth = 0) = depth == 0 ? val.parent : val
parent_scope(val::LLVM.Module, depth = 0) = val
parent_scope(@nospecialize(val::LLVM.Value), depth = 0) = parent_scope(val.parent, depth + 1)
parent_scope(val::LLVM.Argument, depth = 0) =
    parent_scope(val.parent, depth + 1)

# Runtime calls returning a new object that owns newly allocated element storage.
const FRESH_STORAGE_ALLOCATORS = (
    "jl_alloc_array_1d", "ijl_alloc_array_1d",
    "jl_alloc_array_2d", "ijl_alloc_array_2d",
    "jl_alloc_array_3d", "ijl_alloc_array_3d",
    "jl_new_array", "ijl_new_array",
    "jl_alloc_genericmemory", "ijl_alloc_genericmemory",
    "jl_alloc_genericmemory_unchecked", "ijl_alloc_genericmemory_unchecked",
)

const GC_OBJECT_ALLOCATORS = ("julia.gc_alloc_obj", "jl_gc_alloc_typed", "ijl_gc_alloc_typed")

function called_function_name(@nospecialize(inst::LLVM.Value))::String
    isa(inst, LLVM.CallInst) || return ""
    fn = inst.called_operand
    return isa(fn, LLVM.Function) ? fn.name : ""
end

# Whether `val` chooses between distances of data pointers from the start of their memory (`separate_data_distances!`).
function merges_data_distances(@nospecialize(val::LLVM.Value))::Bool
    seen, todo = Set{LLVM.Value}(), LLVM.Value[val]
    while !isempty(todo)
        val = pop!(todo)
        (isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)) && isa(val.value_type, LLVM.PointerType) && !(val in seen) || continue
        push!(seen, val)
        for user in val.users
            called_function_name(user) == DATA_AT_DISTANCE && return true
            push!(todo, user)
        end
    end
    return false
end

function is_array_type(@nospecialize(TT))::Bool
    TT isa DataType || return false
    @static if VERSION < v"1.11-"
        return TT <: Array
    else
        return TT <: Array || TT <: Memory
    end
end

@static if VERSION < v"1.11-"
else
    # Whether `mem` is memory allocated by the function being differentiated: a
    # fresh genericmemory allocation, one of a small constant length that Julia allocates
    # in place (`inline_memory_bytes`), the shared zero-length instance (which has no
    # elements), or a phi/select of such values. Memory reached through an
    # argument, a global or a loaded field is excluded.
    function is_fresh_memory(
            @nospecialize(mem::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, seen::Set{LLVM.Value}
        )::Bool
        mem, off = get_base_and_offset(mem; offsetAllowed = false)
        off == 0 || return false
        mem in seen && return true
        called_function_name(mem) in FRESH_STORAGE_ALLOCATORS && return true
        inline_memory_bytes(mem) === nothing || return true
        if isa(mem, LLVM.PHIInst)
            push!(seen, mem)
            for (v, _) in mem.incoming
                is_fresh_memory(v, enzyme_ctx, seen) || return false
            end
            return true
        end
        if isa(mem, LLVM.SelectInst)
            push!(seen, mem)
            return is_fresh_memory(mem.operands[2], enzyme_ctx, seen) &&
                is_fresh_memory(mem.operands[3], enzyme_ctx, seen)
        end
        legal, obj = absint(mem, enzyme_ctx)
        return legal && is_memory_instance(unbind(obj))
    end

    # Whether `call` is a constant-length memset/memcpy/memmove into `ptr`, a pointer
    # into the Array object `alloc`, that does not reach its `ref.mem` field at
    # offset `memoff`; for example the copy of a matrix's size tuple.
    function writes_beside_memory_field(
            call::LLVM.CallInst,
            ptr::LLVM.Value,
            alloc::LLVM.CallInst,
            memoff::Int,
        )::Bool
        nm = called_function_name(call)
        (
            startswith(nm, "llvm.memset.") || startswith(nm, "llvm.memcpy.") ||
                startswith(nm, "llvm.memmove.")
        ) || return false
        ops = call.operands
        ops[1] == ptr || return false
        len = ops[3]
        isa(len, LLVM.ConstantInt) || return false
        base, off = get_base_and_offset(ptr)
        base == alloc || return false
        return off >= memoff + sizeof(Ptr{Cvoid}) || off + convert(Int, len) <= memoff
    end

    # A bounds-error path can inspect a newly built Array before throwing. It
    # cannot replace the Array's memory when the argument is readonly, and a
    # noreturn call cannot let the Array escape into the differentiated path.
    function readonly_noreturn_use(call::LLVM.CallInst, array::LLVM.Value)::Bool
        callee = call.called_operand
        (isa(callee, LLVM.Function) && is_noreturn(callee)) || return false
        found = false
        for (idx, arg) in enumerate(call.operands)
            arg == array || continue
            idx <= length(callee.parameters) || return false
            any(is_readonly, collect(callee.parameter_attributes[idx])) || return false
            found = true
        end
        return found
    end

    # Whether the Array object allocated by `alloc` wraps memory allocated by the
    # function being differentiated: every store to its `ref.mem` field writes such
    # memory, and the object reaches no call that could store other memory there. With
    # `returned`, the function may also return the object (`returns_fresh_array`).
    function array_wrapper_owns_fresh_memory(
            alloc::LLVM.CallInst, enzyme_ctx::Union{EnzymeContext, Nothing},
            returned::Bool = false,
        )::Bool
        memoff = Int(fieldoffset(Vector{Float64}, 1) + fieldoffset(MemoryRef{Float64}, 2))
        found = false
        todo = LLVM.Value[alloc]
        seen = Set{LLVM.Value}()
        while !isempty(todo)
            cur = pop!(todo)
            cur in seen && continue
            push!(seen, cur)
            for u in cur.uses
                user = u.user
                if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                        isa(user, LLVM.GetElementPtrInst)
                    push!(todo, user)
                elseif isa(user, LLVM.StoreInst)
                    user.operands[1] == cur && return false
                    base, off = get_base_and_offset(user.operands[2])
                    base == alloc || return false
                    if off == memoff
                        is_fresh_memory(user.operands[1], enzyme_ctx, Set{LLVM.Value}()) || return false
                        found = true
                    end
                elseif isa(user, LLVM.CallInst) && writes_beside_memory_field(user, cur, alloc, memoff)
                    continue
                elseif isa(user, LLVM.CallInst) && readonly_noreturn_use(user, cur)
                    continue
                elseif returned && isa(user, LLVM.RetInst)
                    continue
                elseif !(isa(user, LLVM.LoadInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst))
                    return false
                end
            end
        end
        return found
    end

    # Whether the function stores the data pointer, and each of the `N` dimensions, of the
    # Array object allocated by `alloc`, and the values it stores to the object's `ref.mem`
    # field. Julia stores the whole header right after it allocates it. Where the function
    # reads a dimension nowhere, for instance because the optimizer forwarded its value,
    # optimization before differentiation removes that store. The same goes for the data
    # pointer where the function reaches the elements through the `Memory` only.
    function array_wrapper_stores(
            alloc::LLVM.CallInst, N::Int
        )::Tuple{Tuple{Bool, Vararg{Bool}}, Vector{LLVM.Value}}
        memoff = Int(fieldoffset(Vector{Float64}, 1) + fieldoffset(MemoryRef{Float64}, 2))
        sizeoff = Int(fieldoffset(Vector{Float64}, 2))
        offsets = Int[0]
        for d in 1:N
            push!(offsets, sizeoff + (d - 1) * sizeof(Int))
        end
        stored = fill(false, N + 1)
        memories = LLVM.Value[]
        dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(alloc))))
        todo = LLVM.Value[alloc]
        while !isempty(todo)
            cur = pop!(todo)
            for u in cur.uses
                user = u.user
                if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                        isa(user, LLVM.GetElementPtrInst)
                    push!(todo, user)
                    continue
                end
                written_pointer(user) == cur || continue
                base, off = get_base_and_offset(cur)
                base == alloc || continue
                nbytes = if isa(user, LLVM.StoreInst)
                    off == memoff && push!(memories, user.operands[1])
                    Int(LLVM.storage_size(dl, (user.operands[1]).value_type))
                else
                    len = user.operands[3]
                    isa(len, LLVM.ConstantInt) ? convert(Int, len) : 0
                end
                for (i, start) in enumerate(offsets)
                    off <= start && start + sizeof(Int) <= off + nbytes && (stored[i] = true)
                end
            end
        end
        return (stored...,)::Tuple{Bool, Vararg{Bool}}, memories
    end

    # Whether `val`'s block holds an active sibling PHI/select merging `base_mem`, which then
    # owns and GC-roots the shared zero-filled `Memory` shadow for a split `MemoryRef`'s
    # `(mem, ptr_or_offset)` pair.
    function has_sibling_memory_merge(
            gutils::GradientUtils, @nospecialize(val::LLVM.Value), @nospecialize(base_mem::LLVM.Value)
        )::Bool
        if isa(val, LLVM.PHIInst)
            for inst in LLVM.instructions(val.parent)
                isa(inst, LLVM.PHIInst) || break
                (inst === val || is_constant_value(gutils, inst)) && continue
                for (v, _) in inst.incoming
                    vbase, voff = get_base_and_offset(v; offsetAllowed = false)
                    voff == 0 && vbase == base_mem && return true
                end
            end
        elseif isa(val, LLVM.SelectInst)
            cond = val.operands[1]
            for inst in LLVM.instructions(val.parent)
                (isa(inst, LLVM.SelectInst) && inst !== val && !is_constant_value(gutils, inst)) || continue
                inst.operands[1] == cond || continue
                for op in (inst.operands[2], inst.operands[3])
                    vbase, voff = get_base_and_offset(op; offsetAllowed = false)
                    voff == 0 && vbase == base_mem && return true
                end
            end
        end
        return false
    end

    # When `cur` is the raw data pointer of a fresh bits-element `Memory`, loaded from it
    # (offset `sizeof(Int)`) or the address of data allocated in place, and an active sibling
    # PHI/select merges its owner beside `val`, return `(base_mem, MemT)` so the two halves of
    # the split `MemoryRef` share one zero-filled `Memory` shadow.
    function fresh_memory_data_load(
            gutils::GradientUtils, @nospecialize(cur::LLVM.Value), @nospecialize(val::LLVM.Value),
            enzyme_ctx::Union{EnzymeContext, Nothing},
        )
        ptrty = cur.value_type
        (isa(ptrty, LLVM.PointerType) && ptrty.addrspace == 0) || return nothing
        base = inline_memory_of_data(cur)
        if base === nothing
            isa(cur, LLVM.LoadInst) || return nothing
            base, off = get_base_and_offset(cur.operands[1])
            off == sizeof(Int) || return nothing
        end
        legal_m, MemT, _ = abs_typeof(base, enzyme_ctx, true)
        (legal_m && MemT isa DataType && MemT <: Memory && isbitstype(eltype(MemT))) || return nothing
        base_mem, off_mem = get_base_and_offset(base; offsetAllowed = false)
        (off_mem == 0 && is_fresh_memory(base_mem, enzyme_ctx, Set{LLVM.Value}())) || return nothing
        has_sibling_memory_merge(gutils, val, base_mem) || return nothing
        return (base_mem, MemT)
    end

    # The zero-filled shadow of a fresh `Memory` is made from it at run time
    # (`emit_zero_shadows!`), which reads its length. Store the length again after each
    # allocation that `mem`, a value of the original function, may come from
    # (`restore_memory_length!`): a phi or select of fresh `Memory` merges several. The
    # split reverse pass does not run those allocations, so it leaves them alone. It may
    # run one in place again. That `Memory` has a constant length, so what is stored is
    # right whether the pass allocates it or takes it from the tape.
    function restore_fresh_memory_lengths!(
            gutils::GradientUtils, @nospecialize(mem::LLVM.Value), @nospecialize(MemT),
            seen::Set{LLVM.Value} = Set{LLVM.Value}(),
        )::Nothing
        mem, off = get_base_and_offset(mem; offsetAllowed = false)
        (off == 0 && !(mem in seen)) || return nothing
        push!(seen, mem)
        if isa(mem, LLVM.PHIInst)
            for (v, _) in mem.incoming
                restore_fresh_memory_lengths!(gutils, v, MemT, seen)
            end
        elseif isa(mem, LLVM.SelectInst)
            restore_fresh_memory_lengths!(gutils, mem.operands[2], MemT, seen)
            restore_fresh_memory_lengths!(gutils, mem.operands[3], MemT, seen)
        elseif inline_memory_bytes(mem) !== nothing
            restore_inline_memory!(new_from_original(gutils, mem), eltype(MemT))
        elseif called_function_name(mem) in UNCHECKED_MEMORY_ALLOCATORS
            get_mode(gutils) == API.DEM_ReverseModeGradient && return nothing
            restore_memory_length!(new_from_original(gutils, mem), eltype(MemT))
        end
        return nothing
    end

    function load_memory_data_ptr!(
            B::LLVM.IRBuilder, @nospecialize(mem::LLVM.Value), @nospecialize(ptrty::LLVM.LLVMType),
            created::Vector{LLVM.Instruction},
        )::LLVM.Value
        derived = addrspacecast!(B, mem, LLVM.PointerType(LLVM.Int8Type(), Derived))
        isa(derived, LLVM.Instruction) && push!(created, derived)
        slot = inbounds_gep!(B, LLVM.Int8Type(), derived, [LLVM.ConstantInt(Int64(sizeof(Int)))])
        isa(slot, LLVM.Instruction) && push!(created, slot)
        ld = load!(B, ptrty, slot)
        isa(ld, LLVM.Instruction) && push!(created, ld)
        return ld
    end

    function emit_memory_data_ptr_shadows!(
            B::LLVM.IRBuilder, @nospecialize(shadow_mem::LLVM.Value), @nospecialize(ptrty::LLVM.LLVMType),
            width::Integer, created::Vector{LLVM.Instruction},
        )::LLVM.Value
        width == 1 && return load_memory_data_ptr!(B, shadow_mem, ptrty, created)
        res = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, ptrty)))
        for idx in 1:width
            lane = extract_value!(B, shadow_mem, idx - 1)
            isa(lane, LLVM.Instruction) && push!(created, lane)
            dp = load_memory_data_ptr!(B, lane, ptrty, created)
            res = insert_value!(B, res, dp, idx - 1)
            isa(res, LLVM.Instruction) && push!(created, res)
        end
        return res
    end
end

# Whether `call` is declared to return memory nothing else can reach, such as
# `copy`'s `jl_array_copy` or a function LLVM found returns what it allocates. An
# object allocated in place may be an Array header over memory that is not new, which
# `array_wrapper_owns_fresh_memory` decides.
function returns_new_memory(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    isa(fn, LLVM.Function) || return false
    fn.name in GC_OBJECT_ALLOCATORS && return false
    noalias = (LLVM.EnumAttribute(:noalias)).kind
    for attr in collect(fn.return_attributes)
        isa(attr, LLVM.EnumAttribute) && attr.kind == noalias && return true
    end
    return false
end

# Whether every value the function `fn` returns, an array of type `TT`, is newly allocated
# by it (`fresh_array_allocation`), as by a constructor such as `ones` that is not inlined.
# LLVM declares some of those to return new memory, but not all (`returns_new_memory`).
# The caller gets the whole array, so all of its header and its memory's length are stored.
function returns_fresh_array(
        fn::LLVM.Function,
        @nospecialize(TT),
        enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Value},
    )::Bool
    fn in seen && return false
    push!(seen, fn)
    fresh = false
    for block in fn.blocks
        term = block.terminator
        isa(term, LLVM.RetInst) || continue
        fresh = !isempty(term.operands) &&
            returns_fresh_value(term.operands[1], TT, enzyme_ctx, seen)
        fresh || break
    end
    delete!(seen, fn)
    return fresh
end

function returns_fresh_value(
        @nospecialize(v::LLVM.Value),
        @nospecialize(TT),
        enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Value},
    )::Bool
    while is_object_cast(v)
        v = v.operands[1]
    end
    if isa(v, LLVM.PHIInst)
        v in seen && return true
        push!(seen, v)
        for (x, _) in v.incoming
            returns_fresh_value(x, TT, enzyme_ctx, seen) || return false
        end
        return true
    elseif isa(v, LLVM.SelectInst)
        return returns_fresh_value(v.operands[2], TT, enzyme_ctx, seen) &&
            returns_fresh_value(v.operands[3], TT, enzyme_ctx, seen)
    end
    return fresh_array_allocation(v, TT, enzyme_ctx, seen) !== nothing
end

# When `cur`, an inactive tracked pointer to a Julia value of type `TT`, is (a cast
# of) a newly allocated array, return that allocation call; otherwise `nothing`.
# If its elements hold no references, a zero-filled array of the same shape is then
# a valid shadow for `cur`: nothing else can reach that shadow, and activity
# analysis found no active data stored into the primal. Elements that are
# references may alias other objects, so only an empty such array has that shadow.
# With `callers`, `cur` is returned by a function that `callers` holds, with its callers.
function fresh_array_allocation(
        @nospecialize(cur::LLVM.Value),
        @nospecialize(TT),
        enzyme_ctx::Union{EnzymeContext, Nothing},
        callers::Union{Nothing, Set{LLVM.Value}} = nothing,
    )::Union{Nothing, LLVM.Value}
    is_array_type(TT) || return nothing
    ty = cur.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || return nothing
    base, off = get_base_and_offset(cur; offsetAllowed = false)
    off == 0 || return nothing
    @static if VERSION >= v"1.11-"
        if TT <: Memory && is_fresh_memory(base, enzyme_ctx, Set{LLVM.Value}())
            return base
        end
    end
    isa(base, LLVM.CallInst) || return nothing
    nm = called_function_name(base)
    nm in FRESH_STORAGE_ALLOCATORS && return base
    returns_new_memory(base) && return base
    @static if VERSION >= v"1.11-"
        if nm in GC_OBJECT_ALLOCATORS && TT <: Array && isconcretetype(TT) &&
                array_wrapper_owns_fresh_memory(base, enzyme_ctx, callers !== nothing)
            return base
        end
    end
    fn = base.called_operand
    if isa(fn, LLVM.Function) && isconcretetype(TT) && returns_fresh_array(
            fn, TT, enzyme_ctx, callers === nothing ? Set{LLVM.Value}() : callers,
        )
        return base
    end
    return nothing
end

# Whether `v` casts a tracked pointer to another tracked pointer type, so that it
# points to the same Julia object.
is_object_cast(@nospecialize(v::LLVM.Value))::Bool = false
function is_object_cast(v::Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst})::Bool
    ty = (v.operands[1]).value_type
    return isa(ty, LLVM.PointerType) && ty.addrspace == Tracked
end

# Whether `cur` names a Julia object embedded in the compiled function. Later
# Julia versions load these objects from symbolic global slots instead of using
# literal addresses. Only accept globals that abstract interpretation resolves;
# a runtime read of a mutable global binding is not a literal object.
function literal_julia_object(
        @nospecialize(cur::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Bool
    ty = cur.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || return false
    object = cur
    while isa(cur, LLVM.BitCastInst) || isa(cur, LLVM.AddrSpaceCastInst)
        cur = cur.operands[1]
    end
    if isa(cur, LLVM.ConstantExpr) || isa(cur, LLVM.GlobalVariable) ||
            (isa(cur, LLVM.LoadInst) && isa(cur.operands[1], LLVM.GlobalVariable))
        legal, _ = absint(object, enzyme_ctx)
        return legal
    end
    return false
end

function literal_constant_data(
        gutils::GradientUtils,
        @nospecialize(cur::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Bool
    return literal_julia_object(cur, enzyme_ctx) && is_constant_value(gutils, cur)
end

# Whether `cur`, an inactive tracked pointer, is constant input data of the
# function being differentiated: a literal Julia object, a constant argument
# itself (looking through casts and field extractions), a value loaded from memory
# reached from one through casts, GEPs, field extractions, `julia.gc_loaded` and
# further loads (a closure's captured data is such memory), or a phi or select of
# such values only (on Julia
# 1.13, GVN's load PRE turns the `src` that Base's `unalias(dest, src)` returns
# into a phi of two loads of the same argument field). Such data has no shadow:
# activity analysis treats the root and every value loaded from it as
# constant, and a derivative that flows into it is discarded. When `cur` is stored
# into active memory, inserted into an active aggregate, returned as an active
# value, or merged with active values by a phi or select (`cond ? factors :
# copy(factors')` in `getproperty(::Cholesky, :L)`, or Base's `unalias`), a
# zero-filled copy of the object it points to is therefore a valid shadow: a
# derivative accumulated into that copy is discarded too, and active data written
# through the merged value is read back through the same copy. A load of a field
# that only holds constant data (`mark_constant_fields!`) is such data as well,
# where it reaches active memory other than such a field. So is a value read back
# from a stack slot that only holds such data (`constant_slot_load`).
function constant_argument_data(
        gutils::GradientUtils,
        @nospecialize(cur::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    ty = cur.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || return false
    while is_object_cast(cur) || isa(cur, LLVM.ExtractValueInst) || isa(cur, LLVM.FreezeInst)
        cur = cur.operands[1]
    end
    is_constant_field_load(cur) && return true
    literal_constant_data(gutils, cur, enzyme_ctx) && return true
    if isa(cur, LLVM.PHIInst)
        cur in seen && return true
        push!(seen, cur)
        for (v, _) in cur.incoming
            constant_argument_data(gutils, v, enzyme_ctx, seen) || return false
        end
        return true
    end
    if isa(cur, LLVM.SelectInst)
        cur in seen && return true
        push!(seen, cur)
        return constant_argument_data(gutils, cur.operands[2], enzyme_ctx, seen) &&
            constant_argument_data(gutils, cur.operands[3], enzyme_ctx, seen)
    end
    isa(cur, LLVM.Argument) && return is_constant_value(gutils, cur)
    # Reshaping an Array makes a new header over the same element storage.
    # Its contents therefore come from the source, just as for a load from it.
    if called_function_name(cur) in ("jl_reshape_array", "ijl_reshape_array")
        return constant_argument_data(gutils, cur.operands[2], enzyme_ctx, seen)
    end
    isa(cur, LLVM.LoadInst) || return false
    ptr = cur.operands[1]
    # The last load on the way to the root: what it reads is what the root holds.
    last_load = cur
    while !isa(ptr, LLVM.Argument)
        literal_constant_data(gutils, ptr, enzyme_ctx) && return true
        is_stack_slot(ptr) && return constant_slot_load(gutils, last_load, enzyme_ctx, seen)
        if isa(ptr, LLVM.PHIInst) || isa(ptr, LLVM.SelectInst)
            # A field can be read through a join of GC references. Its owner
            # comes from constant data only when every incoming reference does.
            return constant_argument_data(gutils, ptr, enzyme_ctx, seen)
        elseif isa(ptr, LLVM.LoadInst)
            last_load = ptr
            ptr = ptr.operands[1]
        elseif isa(ptr, LLVM.GetElementPtrInst) ||
                isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst) ||
                isa(ptr, LLVM.ExtractValueInst) || isa(ptr, LLVM.FreezeInst)
            ptr = ptr.operands[1]
        elseif called_function_name(ptr) in ("julia.gc_loaded", DATA_AT_DISTANCE)
            ptr = ptr.operands[2]
        else
            return false
        end
    end
    return is_constant_value(gutils, ptr)
end

# Whether `ptr` is a stack slot: an `alloca`, or the allocation libEnzyme replaces one
# with where the reverse pass may need it (`enzyme_fromstack`).
is_stack_slot(@nospecialize(ptr::LLVM.Value))::Bool =
    isa(ptr, LLVM.AllocaInst) || (isa(ptr, LLVM.CallInst) && haskey(ptr.metadata, "enzyme_fromstack"))

# Whether `ld`, a load from a stack slot, reads a field that only holds constant data:
# no code this walk does not see can write into the slot (`slot_field_accesses!`), and
# every write into the field stores such data or clears it. A vararg method stores its
# `Const` arguments into a tuple like this and reads them back past its safepoint,
# whose fences keep GVN from forwarding the stores. Whether the tuple survives depends
# on the size of the function, so without this the same read gets a copy in a small
# function and raises `EnzymeRuntimeActivityError` in a large one.
function constant_slot_load(
        gutils::GradientUtils,
        ld::LLVM.LoadInst,
        enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Value},
    )::Bool
    # Every check is required, so a load already on this walk adds nothing: one that
    # fails ends the walk, and one still in progress reads back what its field holds.
    ld in seen && return true
    push!(seen, ld)
    slot, offset = constant_field_pointer(ld.operands[1])
    # `getfield(nt, s)` of a `NamedTuple` passed by value, with a `Symbol` `s` that is
    # not a constant, reads the field at an index computed at run time from the slot
    # holding a copy of `nt` (`gep [2 x ptr], slot, 0, %i`). Such a load reads one of
    # the slot's fields, so it returns constant data when every field holds some.
    dynamic = !is_stack_slot(slot)
    if dynamic
        slot = dynamic_slot_base(slot)
        slot === nothing && return false
    end
    loads = Tuple{LLVM.LoadInst, Int}[]
    writes = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
    dl = slot.parent.parent.parent.datalayout
    # Even for a fixed field, another load may index the same slot at run time.
    # Collect those reads so the walk accepts them. A write or escape through
    # the indexed pointer still fails the walk.
    dynamic_loads = LLVM.LoadInst[]
    # Accesses on paths that end in `unreachable` cannot reach `ld` on another path.
    dead = guaranteed_unreachable(ld.parent.parent)
    ld.parent in dead && (dead = nothing)
    slot_field_accesses!(loads, writes, slot, 0, dl; dynamic_loads, dead) || return false
    dynamic && !(ld in dynamic_loads) && return false
    stored = false
    for (woff, len, val) in writes
        if dynamic
            # A cleared field holds null; any other write must store a pointer.
            val === false && continue
        else
            (woff < offset + sizeof(Int) && offset < woff + len) || continue
            if val === false
                # A zero `memset` or a stored zero constant that covers the field.
                (woff <= offset && offset + sizeof(Int) <= woff + len) || return false
                continue
            end
        end
        (val isa LLVM.Value && (dynamic || woff == offset) && len == sizeof(Int)) || return false
        constant_argument_data(gutils, val, enzyme_ctx, seen) || return false
        stored = true
    end
    return stored
end

# The stack slot that `ptr` points into through casts and `getelementptr`s, constant
# or not, or `nothing`.
function dynamic_slot_base(@nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.Value}
    while isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst) ||
            isa(ptr, LLVM.GetElementPtrInst)
        ptr = ptr.operands[1]
    end
    return is_stack_slot(ptr) ? ptr : nothing
end

# A boxed binding can supply its own shadow when its value cannot contain derivative
# data. Record the binding dependency in the same world that proved its value's type.
function inactive_binding_load(@nospecialize(value::LLVM.Value), ctx::EnzymeContext)::Bool
    @static if isdefined(Base, :lookup_binding_partition)
        value isa LLVM.CallInst || return false
        target = value.called_operand
        target isa LLVM.Function || return false
        target.name in ("jl_get_binding_value_seqcst", "ijl_get_binding_value_seqcst") || return false
        is_tracked_pointer(value.value_type) && length(value.arguments) == 1 || return false
        address = only(value.arguments)
        address isa LLVM.LoadInst || return false
        slot = only(address.operands)
        slot isa LLVM.GlobalVariable || return false
        found = julia_value_of_slot(slot, ctx)
        found === nothing && return false
        binding = something(found)
        binding isa Core.Binding || return false
        part = Base.lookup_binding_partition(ctx.world, binding)
        Base.binding_kind(part) == Base.PARTITION_KIND_CONST || return false
        guaranteed_const_nongen(Core.Typeof(Base.partition_restriction(part)), ctx.world) || return false
        push!(ctx.edges, binding)
        return true
    else
        return false
    end
end

# The shadow of an empty fresh array whose elements may hold references, called at
# run time from generated code: a non-empty one raises `err`, the runtime activity
# error that a mixed activity on it raised before.
function empty_array_shadow(prim, err::EnzymeRuntimeActivityError)
    isempty(prim) || throw(err)
    return make_zero(prim)
end

# Makes the shadow of a fresh Array whose header was not stored completely, as `make_zero`
# or `empty_array_shadow` would. `Stored` tells which parts were (`array_wrapper_stores`).
struct FreshArrayShadow{Stored} end
(::FreshArrayShadow{Stored})(prim::Array) where {Stored} =
    make_zero(complete_array(prim, Stored))
(::FreshArrayShadow{Stored})(prim::Array, err::EnzymeRuntimeActivityError) where {Stored} =
    empty_array_shadow(complete_array(prim, Stored), err)

# The shadow `f(prim, rest...)` of a constant value that a phi merges, called at run
# time only when control takes that value's edge (`taken`). On the other edges the
# phi never uses the value, so `prim` stands in for it and nothing is allocated.
shadow_if_taken(taken::Bool, f, prim, rest...) = taken ? f(prim, rest...) : prim

# Emit the run-time call `args` (`make_zero`, `empty_array_shadow` or a
# `FreshArrayShadow` applied to a fresh array or to constant argument data) returning a zero-filled object of the
# same shape, cast to `ty`.
function emit_zero_shadow!(
        B::LLVM.IRBuilder,
        callee::Union{LLVM.Function, Nothing},
        args::Vector{LLVM.Value},
        @nospecialize(ty::LLVM.LLVMType),
        created::Vector{LLVM.Instruction},
        location::Union{DILocation, Nothing},
    )::LLVM.Value
    res = if callee === nothing
        emit_apply_generic!(B, args)
    else
        call = LLVM.call!(B, callee.function_type, callee, args)
        call.callconv = callee.callconv
        copy_abi_attrs!(call, callee)
        if location === nothing && call.debug_location === nothing
            sp = B.insert_block.parent.subprogram
            sp === nothing || (call.debug_location = DILocation(0, 0, sp))
        end
        call
    end
    location === nothing || (res.debug_location = location)
    push!(created, res)
    if res.value_type != ty
        res = bitcast!(B, res, ty)
        if res isa LLVM.Instruction
            push!(created, res)
        end
    end
    return res
end

# The shadow emitted by `emit_zero_shadow!` for each of the `width` batch lanes, or
# `nothing` if it cannot be computed outside the initialization of a fresh object
# (`hoist_before_initialization!`). With an `i1` condition `taken`, the call runs
# only under that condition (`shadow_if_taken`). `f` makes the shadow, from `prim` and,
# if there is one, `err`.
function emit_zero_shadows!(
        B::LLVM.IRBuilder,
        mode::API.CDerivativeMode,
        @nospecialize(TT),
        @nospecialize(prim::LLVM.Value),
        err::Union{Nothing, EnzymeRuntimeActivityError},
        @nospecialize(ty::LLVM.LLVMType),
        width::Integer,
        created::Vector{LLVM.Instruction},
        @nospecialize(taken::Union{Nothing, LLVM.Value}) = nothing,
        @nospecialize(f) = err === nothing ? make_zero : empty_array_shadow,
    )::Union{Nothing, LLVM.Value}
    start = length(created) + 1
    # A phi's edge may end outside the inlined function that allocated its
    # array. Keep that allocation's inline chain, including across an ABI cast.
    location = prim isa LLVM.Instruction ? prim.debug_location : nothing
    callee = nothing
    if isconcretetype(TT) && (is_array_type(TT) || ismutabletype(TT))
        # Arrays and other mutable objects are passed and returned as tracked
        # objects. Keep the error boxed: its concrete struct layout varies with the
        # diagnostic's contents.
        tt = err === nothing ? Tuple{Bool, typeof(f), TT} :
            Tuple{Bool, typeof(f), TT, EnzymeRuntimeActivityError}
        mod = B.insert_block.parent.parent
        callee = nested_codegen!(mode, mod, shadow_if_taken, tt)
        # Otherwise call it through `jl_apply_generic`, as for any other type.
        zero_shadow_signature(callee, prim, err) || (callee = nothing)
    end
    if callee !== nothing
        flag = taken === nothing ? LLVM.ConstantInt(LLVM.Int8Type(), 1) :
            zext!(B, taken, LLVM.Int8Type())
        flag isa LLVM.Instruction && push!(created, flag)
        # On LLVM with typed pointers the primal may be a pointer to the
        # array header, while Julia passes the same object as a boxed value.
        paramty = callee.parameters[2].value_type
        if prim.value_type != paramty
            prim = bitcast!(B, prim, paramty)
            prim isa LLVM.Instruction && push!(created, prim)
        end
        args = LLVM.Value[flag, prim]
    else
        args = LLVM.Value[unsafe_to_llvm(B, f === make_zero ? make_zero_object : f), prim]
        if taken !== nothing
            flag = select!(B, taken, unsafe_to_llvm(B, true), unsafe_to_llvm(B, false))
            flag isa LLVM.Instruction && push!(created, flag)
            args = LLVM.Value[unsafe_to_llvm(B, shadow_if_taken), flag, args...]
        end
    end
    err === nothing || push!(args, unsafe_to_llvm(B, err))
    return emit_zero_shadow_calls!(B, callee, args, ty, width, created, start, location)
end

# Whether `callee`, `shadow_if_taken` compiled for a tracked object `prim`, takes
# the flag, `prim` (a pointer that a bitcast reaches) and, with `err`, the boxed
# error, and returns a tracked object.
function zero_shadow_signature(
        callee::LLVM.Function,
        @nospecialize(prim::LLVM.Value),
        err::Union{Nothing, EnzymeRuntimeActivityError},
    )::Bool
    params = callee.parameters
    length(params) == (err === nothing ? 2 : 3) || return false
    params[1].value_type == LLVM.Int8Type() || return false
    p = params[2].value_type
    q = prim.value_type
    p isa LLVM.PointerType && q isa LLVM.PointerType && p.addrspace == q.addrspace || return false
    err === nothing || is_tracked_pointer(params[3].value_type) || return false
    return is_tracked_pointer(LLVM.return_type(LLVM.function_type(callee)))
end

# Hoist the calls together with any instructions used to prepare their arguments.
# If they cannot run before object initialization, discard the whole sequence.
function emit_zero_shadow_calls!(
        B::LLVM.IRBuilder,
        callee::Union{LLVM.Function, Nothing},
        args::Vector{LLVM.Value},
        @nospecialize(ty::LLVM.LLVMType),
        width::Integer,
        created::Vector{LLVM.Instruction},
        start::Int = length(created) + 1,
        location::Union{DILocation, Nothing} = nothing,
    )::Union{Nothing, LLVM.Value}
    sres = if width == 1
        emit_zero_shadow!(B, callee, args, ty, created, location)
    else
        agg = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, ty)))
        for idx in 1:width
            res = emit_zero_shadow!(B, callee, args, ty, created, location)
            agg = insert_value!(B, agg, res, idx - 1)
            if agg isa LLVM.Instruction
                push!(created, agg)
            end
        end
        agg
    end
    emitted = created[start:end]
    hoist_before_initialization!(B, emitted) && return sres
    for inst in reverse(emitted)
        LLVM.API.LLVMInstructionEraseFromParent(inst)
    end
    resize!(created, start - 1)
    return nothing
end

@static if VERSION >= v"1.11-"
    # The shadow of `cur`, the raw data pointer of a fresh `Memory` (`fresh_memory_data_load`)
    # that the phi or select `val` merges: the data pointer of the zero-filled shadow that
    # the merge of its owner has or gets, made at `prevbb` where needed.
    function fresh_memory_data_shadow!(
            gutils::GradientUtils,
            @nospecialize(cur::LLVM.Value),
            @nospecialize(val::LLVM.Value),
            prevbb::LLVM.IRBuilder,
            b::LLVM.IRBuilder,
            width::Integer,
            created::Vector{LLVM.Instruction},
            enzyme_ctx::Union{EnzymeContext, Nothing},
        )::Union{Nothing, LLVM.Value}
        meminfo = fresh_memory_data_load(gutils, cur, val, enzyme_ctx)
        meminfo === nothing && return nothing
        base_mem, MemT = meminfo
        mode = get_mode(gutils)
        mkey = enzyme_ctx === nothing ? nothing :
            (prevbb.insert_block, val.parent, base_mem, mode, Int(width))
        shadow_mem = mkey === nothing ? nothing :
            get(enzyme_ctx.fresh_memory_shadows, mkey, nothing)
        if shadow_mem === nothing
            restore_fresh_memory_lengths!(gutils, base_mem, MemT)
            nmem = new_from_original(gutils, base_mem)
            shadow_mem = emit_zero_shadows!(
                prevbb, mode, MemT, nmem, nothing, base_mem.value_type, width, created,
                zero_shadow_condition(prevbb, b, gutils, val),
            )
            if shadow_mem !== nothing && mkey !== nothing
                enzyme_ctx.fresh_memory_shadows[mkey] = shadow_mem
            end
        end
        shadow_mem === nothing && return nothing
        return emit_memory_data_ptr_shadows!(prevbb, shadow_mem, cur.value_type, width, created)
    end
end

# A constant argument can arrive as an inline aggregate of references, rather
# than one tracked pointer. Box the whole value before making its zero copy so
# repeated references within it retain their aliasing. Copying fields separately
# would give two shadows to an array held in two fields.
function emit_aggregate_zero_shadows!(
        B::LLVM.IRBuilder,
        @nospecialize(TT::DataType),
        @nospecialize(prim::LLVM.Value),
        width::Integer,
        created::Vector{LLVM.Instruction},
        @nospecialize(taken::Union{Nothing, LLVM.Value}),
    )::Union{Nothing, LLVM.Value}
    ty = prim.value_type
    anchor = B.position.anchor
    previous = anchor == C_NULL ? LLVM.API.LLVMGetLastInstruction(B.insert_block) :
        LLVM.API.LLVMGetPreviousInstruction(anchor)
    boxed = emit_allocobj!(B, TT)
    ptr = bitcast!(B, boxed, LLVM.PointerType(ty, Tracked))
    ptr = addrspacecast!(B, ptr, LLVM.PointerType(ty, Derived))
    store!(B, prim, ptr)
    emit_writebarrier!(B, get_julia_inner_types(B, boxed, prim))

    args = LLVM.Value[unsafe_to_llvm(B, make_zero_object), boxed]
    if taken !== nothing
        flag = select!(B, taken, unsafe_to_llvm(B, true), unsafe_to_llvm(B, false))
        args = LLVM.Value[unsafe_to_llvm(B, shadow_if_taken), flag, args...]
    end
    result = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, ty)))
    for lane in 1:width
        shadow = emit_apply_generic!(B, args)
        ptr = bitcast!(B, shadow, LLVM.PointerType(ty, Tracked))
        ptr = addrspacecast!(B, ptr, LLVM.PointerType(ty, Derived))
        value = load!(B, ty, ptr)
        result = width == 1 ? value : insert_value!(B, result, value, lane - 1)
    end

    start = length(created) + 1
    ref = previous == C_NULL ? LLVM.API.LLVMGetFirstInstruction(B.insert_block) :
        LLVM.API.LLVMGetNextInstruction(previous)
    while ref != anchor
        inst = LLVM.Instruction(ref)
        push!(created, inst)
        ref = LLVM.API.LLVMGetNextInstruction(inst)
    end
    emitted = created[start:end]
    hoist_before_initialization!(B, emitted) && return result
    for inst in reverse(emitted)
        LLVM.API.LLVMInstructionEraseFromParent(inst)
    end
    resize!(created, start - 1)
    return nothing
end

# Only a value read directly from a Const argument (possibly a field of an inline
# argument) qualifies. An aggregate assembled from active and constant values
# must still be checked member by member.
function constant_aggregate_argument(gutils::GradientUtils, @nospecialize(cur::LLVM.Value))::Bool
    while isa(cur, LLVM.ExtractValueInst) || isa(cur, LLVM.FreezeInst)
        cur = cur.operands[1]
    end
    return isa(cur, LLVM.Argument) && is_constant_value(gutils, cur)
end

# Keep a batched shadow made only of constants alive until something uses it. Such a
# shadow is a constant array, and LLVM ends every link of a module by destroying the
# constant arrays in the context that have no use (`dropTriviallyDeadConstantArrays`).
# libEnzyme may hold the shadow of one operand without attaching it, as for a phi of
# a batched derivative, while this handler makes the shadow of the next one, which can
# compile and link a helper (`emit_zero_shadows!`). It also holds the placeholder shadow of
# an allocation (`julia_undef_value_for_type`) while the handler of a custom rule links that
# rule. A constant struct around the array is a use of it, and is not destroyed itself.
function keep_constant_shadow(@nospecialize(shadow::LLVM.Value))::Nothing
    isa(shadow, LLVM.ConstantArray) && LLVM.ConstantStruct(LLVM.Constant[shadow])
    return nothing
end

# Forget the shadows that the walk emitted for one incoming edge of a phi, from
# `created[first]` on. They sit at the end of that edge's block, which another
# block need not see, so an edge that meets the same value again emits its own. A
# phi the walk made stays: it sits where the phi it shadows does.
function forget_edge_shadows!(
        seen::Dict{LLVM.Value, LLVM.Value},
        created::Vector{LLVM.Instruction},
        first::Int,
    )::Nothing
    emitted = Set{LLVM.Value}()
    for i in first:length(created)
        isa(created[i], LLVM.PHIInst) || push!(emitted, created[i])
    end
    isempty(emitted) && return nothing
    for k in collect(keys(seen))
        seen[k] in emitted && delete!(seen, k)
    end
    return nothing
end

# The indices of the `insertvalue` or `extractvalue` `inst`.
function aggregate_indices(inst::Union{LLVM.InsertValueInst, LLVM.ExtractValueInst})::Vector{Cuint}
    inds = LLVM.API.LLVMGetIndices(inst.ref)
    return Cuint[unsafe_load(inds, i) for i in 1:LLVM.API.LLVMGetNumIndices(inst.ref)]
end

# Whether one of the index paths `a` and `b` starts with the other, so that the
# members they name overlap.
function paths_overlap(a::Vector{Cuint}, b::Vector{Cuint})::Bool
    for i in 1:min(length(a), length(b))
        a[i] == b[i] || return false
    end
    return true
end

# Julia can copy the data of a stack record whose references travel separately as
# GC roots. The words left for them in the data have no stores. When libEnzyme
# splits an aggregate copy into word loads and stores, it can take such a word
# for a constant reference stored beside active data.
#
# Follow the extracted member back to its load. Require a private stack slot
# with known accesses and no write to even one byte of the word.
function unwritten_slot_word(word::LLVM.ExtractValueInst)::Bool
    ty = word.value_type
    ty isa LLVM.IntegerType && LLVM.width(ty) == Sys.WORD_SIZE || return false
    path = aggregate_indices(word)
    record = word.operands[1]
    while record isa LLVM.InsertValueInst
        indices = aggregate_indices(record)
        if paths_overlap(path, indices)
            path == indices || return false
            ld = record.operands[2]
            ld isa LLVM.LoadInst && !ld.volatile && !LLVM.isatomic(ld) || return false
            slot, off = constant_field_pointer(ld.operands[1])
            slot isa LLVM.AllocaInst || return false
            accesses = SlotAccesses()
            dl = ld.parent.parent.parent.datalayout
            slot_field_accesses!(accesses.loads, accesses.writes, slot, 0, dl) || return false
            for (at, len, _) in accesses.writes
                at < off + sizeof(Int) && off < at + len && return false
            end
            return true
        end
        record = record.operands[1]
    end
    return false
end

# Where the member that `inst` inserts ends up in the value `fn` returns: its index
# path, or `nothing` unless the aggregate only passes through `insertvalue`s to a
# `ret` of `fn`.
function returned_member_path(inst::LLVM.InsertValueInst)::Union{Nothing, Vector{Cuint}}
    path = aggregate_indices(inst)
    cur = inst
    while true
        next = nothing
        for u in cur.uses
            user = u.user
            if isa(user, LLVM.RetInst)
                continue
            elseif isa(user, LLVM.InsertValueInst)
                next === nothing || return nothing
                if user.operands[1] != cur
                    path = vcat(aggregate_indices(user), path)
                end
                next = user
            else
                return nothing
            end
        end
        next === nothing && return path
        cur = next
    end
    return
end

# Whether `name` is the name of a reverse pass of the function `base`: libEnzyme
# names it `diffe`, the batch width if it is above one, then the function's name,
# and LLVM appends `.N` when that name is taken.
function is_reverse_pass_of(name::String, base::String)::Bool
    startswith(name, "diffe") || return false
    rest = lstrip(isdigit, chop(name; head = 5, tail = 0))
    return rest == base || startswith(rest, base * ".")
end

# Whether the member that `inst` inserts into the tape of an augmented forward pass
# is never read. Only the function's reverse pass reads the members of its tape; the
# functions in between keep the tape, or split it into its members, without looking
# at them. libEnzyme puts values on a tape that the reverse pass it then generates
# has no use for: the source of a `memmove` from constant data is one, since the
# reverse pass of that `memmove` only zeroes the shadow of the destination. When the
# outer pass of a nested derivative meets such a constant value in the otherwise
# active tape, its shadow is never read, so any value of the right type serves.
function tape_member_never_read(inst::LLVM.InsertValueInst)::Bool
    fn = inst.parent.parent
    name = fn.name
    if startswith(name, "preprocess_")
        name = chop(name; head = length("preprocess_"), tail = 0)
    end
    startswith(name, "augmented_") || return false
    base = chop(name; head = length("augmented_"), tail = 0)
    # `.N` tells apart the variants of one function. Which reverse pass belongs to
    # which is not recorded, so every variant with this tape type has to agree.
    dot = findlast('.', base)
    if dot !== nothing && all(isdigit, SubString(base, dot + 1))
        base = String(SubString(base, 1, dot - 1))
    else
        base = String(base)
    end
    path = returned_member_path(inst)
    path === nothing && return false
    tapety = LLVM.return_type(LLVM.function_type(fn))
    found = false
    for f in fn.parent.functions
        is_reverse_pass_of(f.name, base) || continue
        for param in f.parameters
            (param.name == "tapeArg" && param.value_type == tapety) || continue
            found = true
            for u in param.uses
                user = u.user
                isa(user, LLVM.ExtractValueInst) || return false
                paths_overlap(aggregate_indices(user), path) && return false
            end
        end
    end
    return found
end

# The member of `from` at the indices `path`.
function extract_path!(
        B::LLVM.IRBuilder,
        @nospecialize(from::LLVM.Value),
        path::Vector{Cuint},
        created::Vector{LLVM.Instruction},
    )::LLVM.Value
    for idx in path
        from = extract_value!(B, from, idx)
        isa(from, LLVM.Instruction) && push!(created, from)
    end
    return from
end

# The shadow of the `extractvalue` `cur`: the same member of `shadow`, the shadow of
# its aggregate, for each of the `width` batch lanes.
function extract_member_shadow!(
        B::LLVM.IRBuilder,
        @nospecialize(shadow::LLVM.Value),
        cur::LLVM.ExtractValueInst,
        width::Integer,
        created::Vector{LLVM.Instruction},
    )::LLVM.Value
    path = aggregate_indices(cur)
    width == 1 && return extract_path!(B, shadow, path, created)
    res = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, cur.value_type)))
    for lane in 1:width
        lanev = extract_value!(B, shadow, lane - 1)
        isa(lanev, LLVM.Instruction) && push!(created, lanev)
        res = insert_value!(B, res, extract_path!(B, lanev, path, created), lane - 1)
        isa(res, LLVM.Instruction) && push!(created, res)
    end
    return res
end

# `separate_data_distances!` replaces the distances by calls of these two functions. The first gives the distance of a data pointer
# from the start of the memory, in the type of a plain pointer. libEnzyme takes the second for a `julia.gc_loaded`, which returns
# its second operand: it gives the address at such a distance from the start.
const DISTANCE_FROM_START = "enzymejl_distance_from_start"
const DATA_AT_DISTANCE = "enzymejl_data_at_distance"

# Calls that neither allocate nor run the garbage collector, besides LLVM intrinsics.
const NONCOLLECTING_JULIA_CALLS = (
    "julia.gc_loaded", "julia.pointer_from_objref", "julia.typeof", "julia.get_pgcstack",
    OBJECT_WRITE_BARRIERS..., DISTANCE_FROM_START, DATA_AT_DISTANCE,
)

# Whether the instruction `inst` may run the garbage collector.
may_collect(@nospecialize(inst::LLVM.Instruction))::Bool = false
function may_collect(inst::LLVM.CallInst)::Bool
    nm = called_function_name(inst)
    return !(startswith(nm, "llvm.") || startswith(nm, COMPARED_FLOAT) || names_slot_mark(nm) || nm in NONCOLLECTING_JULIA_CALLS)
end

# The pointer that `inst` writes through: a store, or a memory intrinsic.
written_pointer(@nospecialize(inst::LLVM.Instruction)) = nothing
written_pointer(inst::LLVM.StoreInst) = inst.operands[2]
function written_pointer(inst::LLVM.CallInst)
    nm = called_function_name(inst)
    (
        startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.") ||
            startswith(nm, "llvm.memset.")
    ) || return nothing
    return inst.operands[1]
end

# A run-time call may run the garbage collector, so it must not execute between a GC
# object allocation and the stores that initialize the object: Julia emits no
# safepoint there, and the collector would scan the uninitialized fields. A shadow
# needed by such a store (for example the field of a struct boxed for a dynamic
# call) is emitted inside that window. Move the instructions `emitted` before the
# earliest allocation that precedes them in their block, with no call that may
# collect in between, and that is still written to after them. Return `false`
# (moving nothing) if an operand of `emitted` is computed after that allocation and
# cannot move with them (`hoistable_operand!`).
function hoist_before_initialization!(B::LLVM.IRBuilder, emitted::Vector{LLVM.Instruction})::Bool
    isempty(emitted) && return true
    written = Set{LLVM.Value}()
    ref = LLVM.API.LLVMGetNextInstruction(last(emitted))
    while ref != C_NULL
        inst = LLVM.Instruction(ref)
        ptr = written_pointer(inst)
        if ptr !== nothing
            push!(written, first(get_base_and_offset(ptr)))
        end
        ref = LLVM.API.LLVMGetNextInstruction(inst)
    end
    window = LLVM.Instruction[]
    earliest = 0
    ref = LLVM.API.LLVMGetPreviousInstruction(first(emitted))
    while ref != C_NULL
        inst = LLVM.Instruction(ref)
        if called_function_name(inst) in GC_OBJECT_ALLOCATORS
            inst in written && (earliest = length(window) + 1)
        elseif may_collect(inst)
            break
        end
        push!(window, inst)
        ref = LLVM.API.LLVMGetPreviousInstruction(inst)
    end
    earliest == 0 && return true
    later = Set{LLVM.Value}(view(window, 1:earliest))
    operands = LLVM.Instruction[]
    for inst in emitted, op in inst.operands
        hoistable_operand!(operands, op, later) || return false
    end
    for inst in operands
        API.moveBefore(inst, window[earliest], B)
    end
    for inst in emitted
        API.moveBefore(inst, window[earliest], B)
    end
    return true
end

# Whether `op` is available before the instructions `later`, or can be: Julia takes a
# field out of a struct passed by value right where it stores the field, so after it
# allocated the object. Such a member of a value, or a cast of it, touches no memory.
# Add to `operands` what has to move for it, in order.
function hoistable_operand!(
        operands::Vector{LLVM.Instruction},
        @nospecialize(op::LLVM.Value),
        later::Set{LLVM.Value},
    )::Bool
    (op in later && !(op in operands)) || return true
    op isa Union{LLVM.ExtractValueInst, LLVM.BitCastInst, LLVM.AddrSpaceCastInst} || return false
    hoistable_operand!(operands, op.operands[1], later) || return false
    push!(operands, op)
    return true
end

# How a mixed activity error describes the constant value `obj` of type `TT`.
function mixed_activity_value_description(
        legal::Bool,
        @nospecialize(obj),
        @nospecialize(obj0),
        @nospecialize(TT),
        world::Union{UInt, Nothing},
    )::String
    legal || return "Unknown object of type " * _safe_string(world, TT)
    # Printing in the requested world also gives a plain String for annotated strings.
    text = Enzyme._call_in_world(Enzyme._resolve_world(world), sprint, print, obj)::String
    sv = text * " of type " * _safe_string(world, TT)
    if obj0 isa Core.Binding
        sv = sv * " bound at " * _safe_string(world, obj0)
    end
    return sv
end

# The type tree of a Julia < 1.11 array of integers: a data pointer to integers, then
# the integer fields of the array header.
const INTEGER_ARRAY_TYPE_TREE = "{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Integer, " *
    join(("[-1,$(i)]:Integer" for i in 8:39), ", ") * "}"

# The message of the runtime activity error for the mixed activity at `val`, where
# `badval` describes the constant value `illegalVal`.
function mixed_activity_message(
        msg::String,
        badval::Union{Nothing, String},
        @nospecialize(illegalVal),
        @nospecialize(val),
        gutils::GradientUtils,
        @nospecialize(bt),
    )::String
    io = IOBuffer()
    print(io, msg)
    println(io)
    if badval !== nothing
        println(io, " Julia value causing error:  " * badval)
    else
        ttval = val
        if isa(ttval, LLVM.StoreInst)
            ttval = ttval.operands[1]
        end
        tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils, ttval))
        st = API.EnzymeTypeTreeToString(tt)
        print(io, "Type tree: ")
        println(io, Base.unsafe_string(st))
        API.EnzymeStringFree(st)
    end
    if illegalVal !== nothing
        println(io, " LLVM view of erring value:   " * string(illegalVal))
    end
    if bt !== nothing
        show_frames(io, bt)
    end
    return String(take!(io))
end

# The function containing the mixed activity site `val`, or `nothing`.
function mixed_activity_function(@nospecialize(val))::Union{Nothing, LLVM.Function}
    if isa(val, LLVM.Instruction)
        return val.parent.parent::LLVM.Function
    elseif isa(val, LLVM.Argument)
        return parent_scope(val)::LLVM.Function
    end
    return nothing
end

# The method instance (or `nothing`) and world of the function containing `val`.
function mixed_activity_method(@nospecialize(val))
    f = mixed_activity_function(val)
    f === nothing && return nothing, nothing
    mi, _ = enzyme_custom_extract_mi(f, false) #=error=#
    return mi, enzyme_world()
end

# The condition under which the constant value at the mixed activity site `val`
# reaches it, emitted with `B`; `nothing` if always. The runtime activity error, or
# the zero-filled shadow that replaces it, is needed only then. A constant incoming
# value of a phi only matters when control takes its edge: `B` is positioned
# before the terminator of the incoming block, which may branch elsewhere too.
mixed_activity_condition(B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(val)) = nothing
function mixed_activity_condition(B::LLVM.IRBuilder, gutils::GradientUtils, val::LLVM.PHIInst)
    term = B.insert_block.terminator
    dest = new_from_original(gutils, val.parent)
    # The augmented forward pass has already executed any throwing branch. When
    # restoring the tape, Enzyme removes edges to unreachable blocks from the
    # split reverse pass, and may discard their condition. Use the surviving edge
    # here too: retaining that condition would keep a fictitious phi alive.
    if get_mode(gutils) == API.DEM_ReverseModeGradient && term isa LLVM.BrInst && LLVM.isconditional(term)
        iftrue, iffalse = term.successors
        if iffalse.terminator isa LLVM.UnreachableInst
            return LLVM.ConstantInt(LLVM.Int1Type(), iftrue == dest)
        elseif iftrue.terminator isa LLVM.UnreachableInst
            return LLVM.ConstantInt(LLVM.Int1Type(), iffalse == dest)
        end
    end
    return edge_condition(B, term, dest)
end

# The condition under which a zero-filled shadow emitted with `B` is needed. Emitted
# with the mixed activity site's own builder `b`, it replaces the site's value and
# is needed only when that value reaches the site (`mixed_activity_condition`).
# Emitted elsewhere, for a value nested in the site's value, it is needed wherever
# that value is computed.
zero_shadow_condition(B::LLVM.IRBuilder, b::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(val)) =
    B === b ? mixed_activity_condition(B, gutils, val) : nothing

# The condition under which the terminator `term` branches to `dest`, emitted with
# `B`; `nothing` if always.
edge_condition(B::LLVM.IRBuilder, @nospecialize(term), @nospecialize(dest::LLVM.Value)) = nothing

function edge_condition(B::LLVM.IRBuilder, term::LLVM.BrInst, @nospecialize(dest::LLVM.Value))
    LLVM.isconditional(term) || return nothing
    iftrue, iffalse = term.successors
    iftrue == iffalse && return nothing
    cond = term.condition
    return iftrue == dest ? cond : not!(B, cond)
end

# A switch reaches `dest` through the cases that name it, or through the default
# when no other case matches.
function edge_condition(B::LLVM.IRBuilder, term::LLVM.SwitchInst, @nospecialize(dest::LLVM.Value))
    ops = term.operands
    val = ops[1]
    todefault = ops[2] == dest
    cond = nothing
    for i in 3:2:length(ops)
        (ops[i + 1] == dest) == todefault && continue
        if todefault
            c = icmp!(B, LLVM.IntPredicate.NE, val, ops[i])
            cond = cond === nothing ? c : and!(B, cond, c)
        else
            c = icmp!(B, LLVM.IntPredicate.EQ, val, ops[i])
            cond = cond === nothing ? c : or!(B, cond, c)
        end
    end
    return cond
end

function julia_error(
        cstr::Cstring,
        val::LLVM.API.LLVMValueRef,
        errtype::API.ErrorType,
        data::Ptr{Cvoid},
        data2::LLVM.API.LLVMValueRef,
        B::LLVM.API.LLVMBuilderRef,
    )::LLVM.API.LLVMValueRef
    msg = Base.unsafe_string(cstr)
    # Enzyme also reports from passes that run after the compilation is over (`post_optimize!`).
    enzyme_ctx = isassigned(ENZYME_CONTEXT) ? ENZYME_CONTEXT[] : nothing
    julia_error(msg, val, errtype, data, data2, B, enzyme_ctx)
end

# `enzyme_ctx` is the compilation that ran into the error, `nothing` once it is over.
function julia_error(
        msg::String,
        val::LLVM.API.LLVMValueRef,
        errtype::API.ErrorType,
        data::Ptr{Cvoid},
        data2::LLVM.API.LLVMValueRef,
        B::LLVM.API.LLVMBuilderRef,
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::LLVM.API.LLVMValueRef
    # The closures below capture `bt`, so without its type every use of it has an unknown one.
    bt::Union{Nothing, Vector{Base.StackTraces.StackFrame}} = nothing
    ir = nothing
    err_world = enzyme_ctx === nothing ? nothing : enzyme_ctx.world
    if val != C_NULL
        val = LLVM.Value(val)
        if isa(val, LLVM.Instruction)
            dbgval = val
            while dbgval.debug_location === nothing
                dbgval = dbgval.next
                dbgval === nothing && break
            end
            if dbgval !== nothing
                bt = instruction_backtrace(dbgval)
            end
        end
        if isa(val, LLVM.ConstantExpr)
            for u in val.users
                if isa(u, LLVM.Instruction)
                    bt = instruction_backtrace(u)
                    break
                end
            end
        elseif val isa LLVM.Function
            ir = val
        elseif val isa LLVM.GlobalVariable
            ir = val
        else
            ir = parent_scope(val)::LLVM.Function
        end
    end
    # `ir` holds the value whose IR is reported. It is converted to a string,
    # since when the error is printed the module might have been destroyed --
    # but only on the paths below that actually report it: printing a whole
    # function is expensive, and most calls here are recoverable warnings.
    irstr() = ir === nothing ? nothing : string(ir)::String

    if errtype == API.ET_NoDerivative
        if occursin("No create nofree of empty function", msg) ||
                occursin("No forward mode derivative found for", msg) ||
                occursin("No augmented forward pass", msg) ||
                occursin("No reverse pass found", msg) ||
                occursin("Runtime Activity not yet implemented for Forward-Mode BLAS", msg)
            ir = nothing
        end
        if B != C_NULL
            B = IRBuilder(B)
            msg2 = sprint() do io
                scope = irstr()
                if scope !== nothing
                    print(io, "Current scope: \n")
                    print(io, scope)
                end
                print(io, '\n', msg, '\n')
                if bt !== nothing
                    print(io, _safe_show_backtrace(err_world, bt))
                    println(io)
                end
            end
            if data2 != C_NULL
                data2 = LLVM.Value(data2)
                if data2.value_type != LLVM.IntType(1)
                    data2 = nothing
                end
            else
                data2 = nothing
            end

            mi = nothing
            world = nothing

            if isa(val, LLVM.Instruction)
                f = val.parent.parent::LLVM.Function
                mi, rt = enzyme_custom_extract_mi(
                    f,
                    false,
                ) #=error=#
                world = enzyme_world()
            elseif isa(val, LLVM.Argument)
                f = parent_scope(val)::LLVM.Function
                mi, rt = enzyme_custom_extract_mi(
                    f,
                    false,
                ) #=error=#
                world = enzyme_world()
            end
            if mi !== nothing
                emit_error(B, nothing, (msg2, mi, world), EnzymeNoDerivativeError{Core.MethodInstance, UInt}, data2)
            else
                emit_error(B, nothing, msg2, EnzymeNoDerivativeError{Nothing, Nothing}, data2)
            end

            return C_NULL
        end
        throw(NoDerivativeException(msg, irstr(), bt))
    elseif errtype == API.ET_NoShadow
        gutils = GradientUtils(API.EnzymeGradientUtilsRef(data))

        msgN = sprint() do io::IO
            if isa(val, LLVM.Argument)
                fn = parent_scope(val)::LLVM.Function
                scope = string(fn.name) * string(fn.function_type)
                print(io, "Current scope: \n")
                print(io, scope)
            end
            legal, obj = absint(val, enzyme_ctx)
            if legal
                obj0 = obj
                obj = unbind(obj)
                println(io, "\nValue of type: ", _safe_string(err_world, Core.Typeof(obj)))
                println(io, " of value    : ", _safe_string(err_world, obj))
                if obj0 isa Core.Binding
                    println(io, " binding     : ", _safe_string(err_world, obj0))
                end
                println(io)
            end
            if !isa(val, LLVM.Argument) && !isa(val, LLVM.GlobalVariable)
                print(io, "\n Inverted pointers: \n")
                ip = API.EnzymeGradientUtilsInvertedPointersToString(gutils::GradientUtils)
                sval = Base.unsafe_string(ip)
                write(io, sval)
                API.EnzymeStringFree(ip)
            end
            print(io, '\n', msg, '\n')
            if bt !== nothing
                print(io, "\nCaused by:")
                print(io, _safe_show_backtrace(err_world, bt))
                println(io)
            end
        end
        emit_error(IRBuilder(B), nothing, msgN, EnzymeNoShadowError)
        return LLVM.null(get_shadow_type(gutils, val.value_type)).ref
    elseif errtype == API.ET_IllegalTypeAnalysis
        ip = API.EnzymeTypeAnalyzerToString(API.EnzymeTypeAnalyzerRef(data))
        sval = Base.unsafe_string(ip)
        API.EnzymeStringFree(ip)

        mi = nothing
        world = nothing

        if isa(val, LLVM.Instruction)
            f = val.parent.parent::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        elseif isa(val, LLVM.Argument)
            f = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        end
        throw(IllegalTypeAnalysisException(msg, mi, world, sval::String, irstr(), bt))
    elseif errtype == API.ET_NoType
        @assert B != C_NULL
        # A derivative made for every caller of a callee to share is analyzed without what any
        # caller knows (`define_shared_callee!`), which can type what the callee alone does not.
        # The error below makes a derivative that throws whenever it runs: counted, it makes
        # `define_shared_callee!` decline the shared derivative once libEnzyme is done, and the
        # callee is differentiated with its caller. Thrown from here, the exception would leave
        # libEnzyme's handles on the functions it is making.
        if enzyme_ctx !== nothing && !isempty(enzyme_ctx.shared_in_progress)
            enzyme_ctx.shared_untyped += 1
        end
        B = IRBuilder(B)

        ip = API.EnzymeTypeAnalyzerToString(API.EnzymeTypeAnalyzerRef(data))
        sval = Base.unsafe_string(ip)
        API.EnzymeStringFree(ip)

        msg2 = sprint() do io::IO
            if !occursin("Cannot deduce single type of store", msg)
                scope = irstr()
                if scope !== nothing
                    print(io, "Current scope: \n")
                    print(io, scope)
                end
                print(io, "\n Type analysis state: \n")
                write(io, sval)
            end
            print(io, '\n', msg, '\n')
            if bt !== nothing
                print(io, "\nCaused by:")
                print(io, _safe_show_backtrace(err_world, bt))
                println(io)
            end
            pscope = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(pscope, false) #=error=#
            if mi !== nothing
                println(io, "within ", _safe_string(err_world, mi))
            end
        end

        mi = nothing
        world = nothing

        if isa(val, LLVM.Instruction)
            f = val.parent.parent::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        elseif isa(val, LLVM.Argument)
            f = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        end
        if mi !== nothing
            emit_error(B, nothing, (msg2, mi, world), EnzymeNoTypeError{Core.MethodInstance, UInt})
        else
            emit_error(B, nothing, msg2, EnzymeNoTypeError{Nothing, Nothing})
        end
        return C_NULL
    elseif errtype == API.ET_IllegalFirstPointer
        throw(IllegalFirstPointerException(msg, irstr(), bt))
    elseif errtype == API.ET_NoAccumulate
        world = nothing
        mi = nothing

        if isa(val, LLVM.Instruction)
            f = val.parent.parent::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        elseif isa(val, LLVM.Argument)
            f = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        end

        err = if mi !== nothing
            EnzymeInternalError{Core.MethodInstance, UInt}(msg, irstr(), bt, mi, world)
        else
            world = nothing
            EnzymeInternalError{Nothing, Nothing}(msg, irstr(), bt, mi, world)
        end
        throw(err)
    elseif errtype == API.ET_InternalError || errtype == API.ET_ShowInternalError
        world = nothing
        mi = nothing

        if isa(val, LLVM.Instruction)
            f = val.parent.parent::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        elseif isa(val, LLVM.Argument)
            f = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(
                f,
                false,
            ) #=error=#
            world = enzyme_world()
        end

        err = if mi !== nothing
            EnzymeInternalError{Core.MethodInstance, UInt}(msg, irstr(), bt, mi, world)
        else
            world = nothing
            EnzymeInternalError{Nothing, Nothing}(msg, irstr(), bt, mi, world)
        end

        if errtype == API.ET_InternalError
            throw(err)
        else
            Core.println(err)
        end
    elseif errtype == API.ET_GCRewrite
        data2 = LLVM.Value(data2)
        fn = data2.parent
        @static if VERSION < v"1.11"
            sretkind = :sret
            if occursin("Could not find use of stored value", msg) && length(fn.parameters) >= 1 && any(attr.kind == sretkind for attr in collect(fn.parameter_attributes[1]))
                return C_NULL
            end
        end
        msgN = sprint() do io::IO
            print(io, msg)
            println(io)
            println(io, "Fn = ", string(fn))
            println(io, "val = ", string(val))
            println(io, "arg = ", string(data2::LLVM.Argument))
            if data !== C_NULL
                println(io, "cur = ", string(LLVM.Value(LLVM.API.LLVMValueRef(data))))
            end
        end
        @safe_warn msgN
        return C_NULL
    elseif errtype == API.ET_TypeDepthExceeded
        msg2 = sprint() do io
            print(io, msg)
            println(io)

            if val != C_NULL
                println(io, val)
            end

            st = API.EnzymeTypeTreeToString(data)
            println(io, Base.unsafe_string(st))
            API.EnzymeStringFree(st)

            if bt !== nothing
                show_frames(io, bt)
            end
        end
        @safe_warn msg2
        return C_NULL
    elseif errtype == API.ET_IllegalReplaceFicticiousPHIs
        data2 = LLVM.Value(data2)
        msg2 = sprint() do io
            print(io, msg)
            println(io)
            println(io, string(data2.parent.parent))
            println(io, val)
            println(io, data2)
        end
        throw(EnzymeInternalError(msg2, irstr(), bt))
    elseif errtype == API.ET_MixedActivityError
        data2 = LLVM.Value(data2)
        badval = nothing
        gutils = GradientUtils(API.EnzymeGradientUtilsRef(data))
        # Ignore mismatched activity if phi/store of ghost
        seen = Dict{LLVM.Value, LLVM.Value}()
        illegal = false
        created = LLVM.Instruction[]
        world = enzyme_world()
        width = get_width(gutils)
        function make_batched(@nospecialize(cur::LLVM.Value), B::LLVM.IRBuilder)::LLVM.Value
            if width == 1
                return cur
            else
                shadowres = UndefValue(
                    LLVM.LLVMType(API.EnzymeGetShadowType(width, cur.value_type)),
                )
                for idx in 1:width
                    shadowres = insert_value!(B, shadowres, cur, idx - 1)
                    if isa(shadowres, LLVM.Instruction)
                        push!(created, shadowres)
                    end
                end
                keep_constant_shadow(shadowres)
                return shadowres
            end
        end

        illegalVal = nothing
        # The store and the read that make constant data temporary storage for
        # differentiated values (`constant_storage_misuse`), once one is found.
        storage_misuse = nothing
        mode = get_mode(gutils)
        # Positioned at the mixed activity site: for a phi, before the terminator of
        # the incoming block (`mixed_activity_condition`).
        b = IRBuilder(B)

        # A field that only holds constant data, and whose every load is inactive
        # (`mark_constant_fields!`): no derivative is read from or accumulated into
        # its shadow, so the primal serves, as for data that cannot hold derivatives.
        # The use of the data as temporary storage for differentiated values is still
        # refused: the primal holds no derivative of a value written into it.
        if isa(val, LLVM.StoreInst) && haskey(val.metadata, CONSTANT_FIELD_STORE)
            if !constant_store_misused(gutils, val, data2)
                return make_batched(new_from_original(gutils, data2), b).ref
            end
        end

        # An unwritten word has no reference to shadow. Leave the primal copy
        # alone and put a null word in its shadow.
        if val isa LLVM.StoreInst && data2 isa LLVM.ExtractValueInst &&
                val.operands[1] == data2 && unwritten_slot_word(data2)
            return make_batched(LLVM.null(data2.value_type), b).ref
        end

        if isa(val, LLVM.InsertValueInst) && tape_member_never_read(val)
            return make_batched(new_from_original(gutils, data2), b).ref
        end

        # The shadow of constant data starts where the data does.
        if merges_data_distances(val)
            return make_batched(new_from_original(gutils, data2), b).ref
        end

        # Whatever this handler returns from here, the active value may be the inactive
        # operand at run time (see `record_mixed_activity!`).
        record_mixed_activity!(b, val, data2, enzyme_ctx)

        function make_replacement(@nospecialize(cur::LLVM.Value), prevbb::LLVM.IRBuilder)::LLVM.Value
            ncur = new_from_original(gutils, cur)
            if cur in keys(seen)
                return seen[cur]
            end

            if mode == API.DEM_ForwardMode && enzyme_ctx !== nothing && inactive_binding_load(cur, enzyme_ctx)
                return make_batched(ncur, prevbb)
            end

            # A member of an active call result, such as an entry of the tape an
            # inner derivative returns, already has the shadow the callee's own
            # derivative put in that member of the result's shadow.
            if mode == API.DEM_ForwardMode && isa(cur, LLVM.ExtractValueInst)
                agg = cur.operands[1]
                if isa(agg, LLVM.CallInst) && !is_constant_value(gutils, agg)
                    shadowres = extract_member_shadow!(prevbb, invert_pointer(gutils, agg, prevbb), cur, width, created)
                    seen[cur] = shadowres
                    return shadowres
                end
            end

            if isa(cur, LLVM.LoadInst)
                larg, off = get_base_and_offset(cur.operands[1])
                if off == 0 && isa(larg, LLVM.AllocaInst)
                    legal = true
                    for u in larg.users
                        if isa(u, LLVM.LoadInst)
                            continue
                        end
                        if isa(u, LLVM.CallInst) && isa(u.called_operand, LLVM.Function)
                            intr = u.called_operand.intrinsic
                            if intr == LLVM.Intrinsic("llvm.lifetime.start") || intr == LLVM.Intrinsic("llvm.lifetime.end") || u.called_operand.name == "llvm.enzyme.lifetime_end" || u.called_operand.name ==
                                    "llvm.enzyme.lifetime_start"
                                continue
                            end
                        end
                        if isa(u, LLVM.StoreInst)
                            v = u.operands[1]
                            if v == larg
                                legal = false
                                break
                            end
                            if v isa ConstantInt && convert(BigInt, v) == -1
                                continue
                            end
                        end
                        legal = false
                        break
                    end
                    if legal
                        return make_batched(ncur, prevbb)
                    end
                end
            end
            @static if VERSION < v"1.11-"
            else
                if isa(cur, LLVM.ConstantExpr)
                    larg, off = get_base_and_offset(cur.operands[1]; inst = first(prevbb.insert_block.instructions))
                    legal2, obj = absint(larg, enzyme_ctx)
                    obj = unbind(obj)
                    if legal2 && is_memory_instance(obj)
                        return make_batched(ncur, prevbb)
                    end
                end

                # The address of data allocated in place has no Julia type.
                if inline_memory_of_data(cur) !== nothing
                    shadowres = fresh_memory_data_shadow!(
                        gutils, cur, val, prevbb, b, width, created, enzyme_ctx,
                    )
                    if shadowres !== nothing
                        seen[cur] = shadowres
                        return shadowres
                    end
                end

                if isa(cur, LLVM.LoadInst)
                    larg, off = get_base_and_offset(cur.operands[1]; inst = cur)
                    legal2, obj = absint(larg, enzyme_ctx)
                    obj = unbind(obj)
                    if legal2 && is_memory_instance(obj)
                        return make_batched(ncur, prevbb)
                    end
                    if isa(larg, LLVM.LoadInst)
                        legal2, obj = absint(larg, enzyme_ctx)
                        obj = unbind(obj)
                        if legal2 && is_memory_instance(obj)
                            return make_batched(ncur, prevbb)
                        end
                    end
                end
            end

            if isa(cur, LLVM.CallInst)
                _, callRT = enzyme_custom_extract_mi(cur, false)
                if callRT !== nothing && get_return_info(callRT)[2] === nothing && guaranteed_const_nongen(callRT, world)
                    return make_batched(ncur, prevbb)
                end
            end

            # The run-time `make_zero` needs no static type, which the walk's loads
            # (for instance a field of a struct stored inline in an array) may lack.
            constant_element = constant_argument_data(gutils, cur, enzyme_ctx)

            legal, TT, byref = abs_typeof(cur, enzyme_ctx, true)

            if legal
                if guaranteed_const_nongen(TT, world)
                    return make_batched(ncur, prevbb)
                end

                # Nested differentiation can leave an unused scalar result's type
                # tree unknown. An inactive, unboxed float still has a zero tangent,
                # including when it is an argument rather than an LLVM constant.
                if mode == API.DEM_ForwardMode && byref == GPUCompiler.BITS_VALUE &&
                        TT <: AbstractFloat && cur.value_type isa LLVM.FloatingPointType &&
                        is_constant_value(gutils, cur)
                    return make_batched(LLVM.null(cur.value_type), prevbb)
                end

                if byref == GPUCompiler.BITS_VALUE && TT isa DataType && isconcretetype(TT) &&
                        !ismutabletype(TT) && cur.value_type isa Union{LLVM.ArrayType, LLVM.StructType} &&
                        any_jltypes(cur.value_type) &&
                        cur.value_type == convert(LLVM.LLVMType, TT; allow_boxed = true) &&
                        constant_aggregate_argument(gutils, cur)
                    shadowres = emit_aggregate_zero_shadows!(
                        prevbb, TT, ncur, width, created,
                        zero_shadow_condition(prevbb, b, gutils, val),
                    )
                    if shadowres !== nothing
                        seen[cur] = shadowres
                        return shadowres
                    end
                end

                legal2, obj = absint(cur, enzyme_ctx)
                obj0 = obj
                # Only do so for the immediate operand/etc to a phi, since otherwise we will make multiple
                if legal2
                    obj = unbind(obj)
                    if is_memory_instance(obj) || (obj isa Core.SimpleVector && length(obj) == 0)
                        return make_batched(ncur, prevbb)
                    end
                    if active_reg(TT, world) == ActiveState &&
                            !(obj0 isa Core.Binding) &&
                            isa(cur.value_type, LLVM.PointerType) &&
                            LLVM.addrspace(cur.value_type) == Tracked &&
                            cur == data2
                        if width == 1
                            if mode == API.DEM_ForwardMode
                                instance = make_zero(obj)
                                return unsafe_to_llvm(prevbb, instance)
                            else
                                res = emit_allocobj!(prevbb, Base.RefValue{TT})
                                T_int8 = LLVM.Int8Type()
                                T_size_t = convert(LLVM.LLVMType, UInt)
                                LLVM.memset!(prevbb, bitcast!(prevbb, res, LLVM.PointerType(T_int8, 10)), LLVM.ConstantInt(T_int8, 0), LLVM.ConstantInt(T_size_t, Core.sizeof(TT)), 0)
                                push!(created, res)
                                return res
                            end
                        else
                            shadowres = UndefValue(
                                LLVM.LLVMType(API.EnzymeGetShadowType(width, cur.value_type)),
                            )
                            for idx in 1:width
                                res = if mode == API.DEM_ForwardMode
                                    instance = make_zero(obj)
                                    unsafe_to_llvm(prevbb, instance)
                                else
                                    sres = emit_allocobj!(prevbb, Base.RefValue{TT})
                                    T_int8 = LLVM.Int8Type()
                                    T_size_t = convert(LLVM.LLVMType, UInt)
                                    LLVM.memset!(prevbb, bitcast!(prevbb, sres, LLVM.PointerType(T_int8, 10)), LLVM.ConstantInt(T_int8, 0), LLVM.ConstantInt(T_size_t, Core.sizeof(TT)), 0)
                                    push!(created, sres)
                                    sres
                                end
                                shadowres = insert_value!(prevbb, shadowres, res, idx - 1)
                                if shadowres isa LLVM.Instruction
                                    push!(created, shadowres)
                                end
                            end
                            return shadowres
                        end
                    end

                end

                alloc = fresh_array_allocation(cur, TT, enzyme_ctx)
                if alloc !== nothing
                    mkey = @static if VERSION >= v"1.11-"
                        if TT <: Memory && enzyme_ctx !== nothing &&
                                isa(val, Union{LLVM.PHIInst, LLVM.SelectInst})
                            (prevbb.insert_block, val.parent, alloc, mode, Int(width))
                        else
                            nothing
                        end
                    else
                        nothing
                    end
                    if mkey !== nothing
                        cached = get(enzyme_ctx.fresh_memory_shadows, mkey, nothing)
                        if cached !== nothing
                            seen[cur] = cached
                            return cached
                        end
                    end
                    completed = nothing
                    @static if VERSION >= v"1.11-"
                        if TT <: Memory
                            restore_fresh_memory_lengths!(gutils, alloc, TT)
                        elseif called_function_name(alloc) in GC_OBJECT_ALLOCATORS
                            stored, memories = array_wrapper_stores(alloc, ndims(TT))
                            if !all(stored)
                                # The rest follows from the memory and its length.
                                for mem in memories
                                    restore_fresh_memory_lengths!(gutils, mem, Memory{eltype(TT)})
                                end
                                completed = FreshArrayShadow{stored}()
                            end
                        end
                    end
                    nalloc = new_from_original(gutils, alloc)
                    rterr = if isbitstype(eltype(TT))
                        nothing
                    else
                        rttext = mixed_activity_message(
                            msg,
                            mixed_activity_value_description(legal2, obj, obj0, TT, err_world),
                            cur,
                            val,
                            gutils,
                            bt,
                        )
                        rtmi, rtworld = mixed_activity_method(val)
                        if rtmi === nothing
                            EnzymeRuntimeActivityError(rttext, nothing, nothing)
                        else
                            EnzymeRuntimeActivityError(rttext, rtmi, rtworld)
                        end
                    end
                    shadowres = emit_zero_shadows!(
                        prevbb, mode, TT, nalloc, rterr, cur.value_type, width, created,
                        zero_shadow_condition(prevbb, b, gutils, val),
                        something(completed, rterr === nothing ? make_zero : empty_array_shadow),
                    )
                    if shadowres !== nothing
                        if mkey !== nothing
                            enzyme_ctx.fresh_memory_shadows[mkey] = shadowres
                        end
                        seen[cur] = shadowres
                        return shadowres
                    end
                end

                @static if VERSION >= v"1.11-"
                    shadowres = fresh_memory_data_shadow!(
                        gutils, cur, val, prevbb, b, width, created, enzyme_ctx,
                    )
                    if shadowres !== nothing
                        seen[cur] = shadowres
                        return shadowres
                    end
                end

                if !constant_element
                    badval = mixed_activity_value_description(legal2, obj, obj0, TT, err_world)
                    @assert !illegal
                    illegalVal = cur
                    illegal = true
                    return make_batched(ncur, prevbb)
                end
            end

            if constant_element
                # A zero copy is no shadow for constant data that the function
                # stores differentiated values into and reads back.
                site = mixed_activity_function(val)
                if site !== nothing
                    storage_misuse = constant_storage_misuse(gutils, cur, site)
                end
                if storage_misuse !== nothing
                    @assert !illegal
                    illegalVal = cur
                    illegal = true
                    return ncur
                end
                # A store into a write-only output can reuse the zero copy an
                # earlier call stored there (`reuse_retained_shadow`).
                shadowres = emit_reused_retained_shadow!(
                    prevbb, gutils, val, cur, width, created, enzyme_ctx,
                )
                if shadowres !== nothing
                    seen[cur] = shadowres
                    return shadowres
                end
                taken = zero_shadow_condition(prevbb, b, gutils, val)
                # Nor does a copy that the derivative only adds to have to be new (`unread_shadow`).
                shadowres = emit_unread_shadow!(
                    prevbb, gutils, val, cur, TT, width, created, taken, enzyme_ctx,
                )
                if shadowres === nothing
                    shadowres = emit_zero_shadows!(
                        prevbb, mode, TT, ncur, nothing, cur.value_type, width, created, taken,
                    )
                end
                if shadowres !== nothing
                    seen[cur] = shadowres
                    return shadowres
                end
                @assert !illegal
                illegalVal = cur
                illegal = true
                return ncur
            end

            if isa(cur, LLVM.PointerNull)
                return make_batched(ncur, prevbb)
            end
            if isa(cur, LLVM.UndefValue)
                return make_batched(ncur, prevbb)
            end
            if isa(cur, LLVM.PoisonValue)
                return make_batched(ncur, prevbb)
            end
            if isa(cur, LLVM.ConstantAggregateZero)
                return make_batched(ncur, prevbb)
            end
            if isa(cur, LLVM.ConstantAggregate)
                return make_batched(ncur, prevbb)
            end
            if isa(cur, LLVM.ConstantInt)
                if LLVM.isnull(cur)
                    return make_batched(ncur, prevbb)
                end
            end
            if isa(cur, LLVM.ConstantFP)
                return make_batched(ConstantFP(cur.value_type, 0), prevbb)
            end
            if isa(cur, LLVM.ConstantDataSequential)
                cvals = LLVM.Value[]
                changed = false
                for v in cur.elements
                    tmp = make_replacement(v, prevbb)
                    if illegal
                        return ncur
                    end
                    if v != tmp
                        changed = true
                    end
                    push!(cvals, tmp)
                end

                cur2 = if changed
                    @assert !illegal
                    illegalVal = cur
                    illegal = true
                    # TODO replace with correct insertions/splats
                    ncur
                else
                    make_batched(ncur, prevbb)
                end
                return cur2
            end
            if isa(cur, LLVM.ConstantInt)
                if cur.value_type.width <= sizeof(Int) * 8
                    return make_batched(ncur, prevbb)
                end
                if cur.value_type.width == sizeof(Int) * 8 &&
                        abs(convert(Int, cur)) < 10000
                    return make_batched(ncur, prevbb)
                end
                # if storing a constant int as a non-pointer, presume it is not a GC'd var and is safe
                # for activity state to mix
                if isa(val, LLVM.StoreInst)
                    val.operands[1] == cur &&
                        !isa(val.operands[1].value_type, LLVM.PointerType)
                    return make_batched(ncur, prevbb)
                end
            end

            if isa(cur, LLVM.SelectInst)
                lhs = make_replacement(cur.operands[2], prevbb)
                if illegal
                    return ncur
                end
                rhs = make_replacement(cur.operands[3], prevbb)
                if illegal
                    return ncur
                end
                if lhs == cur.operands[2] && rhs == cur.operands[3]
                    return make_batched(ncur, prevbb)
                end
                if width == 1
                    nv = select!(
                        prevbb,
                        new_from_original(gutils, cur.operands[1]),
                        lhs,
                        rhs,
                    )
                    push!(created, nv)
                    seen[cur] = nv
                    return nv
                else
                    shadowres = LLVM.UndefValue(lhs.value_type)
                    for idx in 1:width
                        shadowres = insert_value!(
                            prevbb,
                            shadowres,
                            select!(
                                prevbb,
                                new_from_original(gutils, cur.operands[1]),
                                extract_value!(prevbb, lhs, idx - 1),
                                extract_value!(prevbb, rhs, idx - 1),
                            ),
                            idx - 1,
                        )
                        if isa(shadowres, LLVM.Instruction)
                            push!(created, shadowres)
                        end
                    end
                    return shadowres
                end
            end

            if isa(cur, LLVM.InsertValueInst)
                B2 = IRBuilder()
                position!(B2, LLVM.after(ncur))

                lhs = make_replacement(cur.operands[1], B2)
                if illegal
                    return ncur
                end
                rhs = make_replacement(cur.operands[2], B2)
                if illegal
                    return ncur
                end
                if lhs == cur.operands[1] && rhs == cur.operands[2]
                    return make_batched(ncur, cur)
                end
                jinds = collect(Cuint, cur.indices)
                if width == 1
                    nv = API.EnzymeInsertValue(B2, lhs, rhs, jinds)
                    push!(created, nv)
                    seen[cur] = nv
                    return nv
                else
                    shadowres = lhs
                    for idx in 1:width
                        jindsv = copy(jinds)
                        pushfirst!(jindsv, idx - 1)
                        shadowres = API.EnzymeInsertValue(
                            B2,
                            shadowres,
                            extract_value!(B2, rhs, idx - 1),
                            jindsv,
                        )
                        if isa(shadowres, LLVM.Instruction)
                            push!(created, shadowres)
                        end
                    end
                    return shadowres
                end
            end

            # An integer, or a pointer to memory holding only integers such as a
            # reverse pass's cache of a loop's indices, carries no derivative. A load
            # of one is settled here: the walk below would judge the memory it reads.
            tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils::GradientUtils, cur))
            st = API.EnzymeTypeTreeToString(tt)
            st2 = Base.unsafe_string(st)
            API.EnzymeStringFree(st)
            if st2 == "{[-1]:Integer}" || st2 == "{[-1]:Pointer, [-1,-1]:Integer}" ||
                    st2 == INTEGER_ARRAY_TYPE_TREE
                return make_batched(ncur, prevbb)
            end

            if isa(cur, LLVM.LoadInst) || isa(cur, LLVM.BitCastInst) || isa(cur, LLVM.AddrSpaceCastInst) || (isa(cur, LLVM.GetElementPtrInst) && all(Base.Fix2(isa, LLVM.ConstantInt), cur.operands[2:end])) || (isa(cur, LLVM.ConstantExpr) &&  cur.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.GetElementPtr))
                lhs = make_replacement(cur.operands[1], prevbb)
                if illegal
                    return ncur
                end
                if lhs == ncur.operands[1]
                    return make_batched(ncur, prevbb)
                elseif width != 1 && isa(lhs, LLVM.InsertValueInst) && lhs.operands[2] == ncur.operands[1]
                    return make_batched(ncur, prevbb)
                end
            end

            if isa(cur, LLVM.PHIInst)
                Bphi = IRBuilder()
                position!(Bphi, LLVM.before(ncur))
                shadowty = LLVM.LLVMType(API.EnzymeGetShadowType(width, cur.value_type))
                phi2 = phi!(Bphi, shadowty, "tempphi" * cur.name)
                seen[cur] = phi2
                changed = false
                recsize = length(created) + 1
                for (v, bb) in cur.incoming
                    B2 = IRBuilder()
                    position!(B2, LLVM.before(new_from_original(gutils, last(bb.instructions))))
                    edge_start = length(created) + 1
                    tmp = make_replacement(v, B2)
                    if illegal
                        changed = true
                        break
                    end
                    @assert tmp.value_type == shadowty
                    if tmp != new_from_original(gutils, v) && v != cur
                        changed = true
                    end
                    push!(phi2.incoming, (tmp, new_from_original(gutils, bb)))
                    forget_edge_shadows!(seen, created, edge_start)
                end
                if !changed || illegal
                    erase!(phi2)
                    seen[cur] = ncur
                    plen = length(created)
                    for i in recsize:plen
                        u = created[i]
                        replace_uses!(u, LLVM.UndefValue(u.value_type))
                    end
                    for i in recsize:plen
                        u = created[i]
                        erase!(u)
                    end
                    for i in recsize:plen
                        pop!(created)
                    end
                    return illegal ? ncur : make_batched(ncur, prevbb)
                end
                push!(created, phi2)
                return phi2
            end

            if !illegal
                illegal = true
                illegalVal = cur
            end
            return ncur
        end

        replacement = make_replacement(data2, b)

        if !illegal
            keep_constant_shadow(replacement)
            return replacement.ref
        end
        for u in created
            replace_uses!(u, LLVM.UndefValue(u.value_type))
        end
        for u in created
            erase!(u)
        end
        if val isa LLVM.RetInst
            mi, rt = enzyme_custom_extract_mi(
                val.parent.parent::LLVM.Function,
                false,
            ) #=error=#
            if mi !== nothing && isghostty(rt)
                return C_NULL
            end
        end
        msg2 = if storage_misuse === nothing
            mixed_activity_message(msg, badval, illegalVal, val, gutils, bt)
        else
            constant_storage_message(illegalVal, storage_misuse[1], storage_misuse[2], bt)
        end
        mi, world = mixed_activity_method(val)
        cond = mixed_activity_condition(b, gutils, val)
        if storage_misuse !== nothing && val isa LLVM.SelectInst
            # A select, like a phi, can choose the active buffer. In that case
            # the call has derivative storage and must still run.
            test, yes, no = val.operands
            if (yes == data2)::Bool != (no == data2)::Bool && test.value_type == LLVM.Int1Type()
                selected = new_from_original(gutils, test)
                cond = yes == data2 ? selected : not!(b, selected)
            end
        end

        if mi !== nothing
            emit_error(b, nothing, (msg2, mi, world), EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt}, cond)
        else
            emit_error(b, nothing, msg2, EnzymeRuntimeActivityError{Cstring, Nothing, Nothing}, cond)
        end
        return C_NULL
    elseif errtype == API.ET_GetIndexError
        @assert B != C_NULL
        B = IRBuilder(B)
        msg5 = sprint() do io::IO
            print(io, "Enzyme internal error\n")
            print(io, msg, '\n')
            if bt !== nothing
                print(io, "\nCaused by:")
                show_frames(io, bt)
                println(io)
            end
        end
        emit_error(B, nothing, msg5)
        return C_NULL
    end
    throw(AssertionError("Unknown errtype"))
end

struct EnzymeNonScalarReturnException <: EnzymeError
    object
    extra::String
end

function Base.showerror(io::IO, ece::EnzymeNonScalarReturnException)
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    if Enzyme.Compiler.guaranteed_const(Core.Typeof(ece.object))
        println(io, "EnzymeNonScalarReturnException: Return type of active-returning differentiated function was not differentiable, found ", ece.object, " of type ", Core.Typeof(ece.object))
        println(io, "Either rewrite the autodiff call to return Const, or the function being differentiated to return an active type")
    else
        println(io, "EnzymeNonScalarReturnException: Return type of differentiated function was not a scalar as required, found ", ece.object, " of type ", Core.Typeof(ece.object))
        println(io, "If calling Enzyme.autodiff(Reverse, f, Active, ...), try Enzyme.autodiff_thunk(Reverse, f, Duplicated, ....)")
        println(io, "If calling Enzyme.gradient, try Enzyme.jacobian")
    end
    return if length(ece.extra) != 0
        print(io, ece.extra)
    end
end

struct ThunkCallError <: Exception
    thunk::Type
    fn::Type
    args::(NTuple{N, Type} where {N})
    correct::Type
    hint::String
end

function Base.showerror(io::IO, e::ThunkCallError)
    print(io, "ThunkCallError:\n")
    print(io, "  No method matching:\n    ")
    Base.show_signature_function(io, e.thunk)
    Base.show_tuple_as_call(io, :var"", Tuple{e.fn, e.args...}, hasfirst = false)
    println(io)
    println(io)
    print(io, "  Expected:\n    ")
    Base.show_signature_function(io, e.thunk)
    Base.show_tuple_as_call(io, :function, e.correct; hasfirst = false, kwargs = nothing)
    println(io)
    println(io)

    printstyled(io, "Hint"; bold = true, color = :cyan)
    return printstyled(
        io,
        ": " * e.hint * "\n",
        color = :cyan,
    )
end
