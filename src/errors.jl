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
            ": catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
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
            hint = "Expected the abstract type $RealRt for primal, you returned $(fwd_RT). Even though $(fwd_RT) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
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
                hint = "Expected the abstract type $RealRt for shadow, you returned $(fwd_RT). Even though $(fwd_RT) <: $RealRt, rules require an exact match (akin to how you cannot substitute Vector{Float64} in a method that takes a Vector{Real})."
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
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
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
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
        color = :cyan,
    )
    println(io)
    pretty_print_mi(ece.mi, io)
    println(io)
    return Base.println(io, Base.unsafe_string(ece.backtrace))
end

struct MixedReturnException{RT} <: CustomRuleError
    backtrace::Cstring
    mi::Core.MethodInstance
    world::UInt
end

InteractiveUtils.code_typed(ece::MixedReturnException; kwargs...) = code_typed_helper(ece.mi, ece.world; kwargs...)

function Base.showerror(io::IO, ece::MixedReturnException{RT}) where {RT}
    if isdefined(Base.Experimental, :show_error_hints)
        Base.Experimental.show_error_hints(io, ece)
    end
    print(io, "MixedReturnException: Custom Rule for method returns type $(RT), which has mixed internal activity types. This is not presently supported.\n")
    print(io, "See https://enzyme.mit.edu/julia/stable/faq/#Mixed-activity for more information.\n")
    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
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
        ": if the reason for the return type is unclear, you can catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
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
    println(io, " Called reverse-mode autodiff with return activity $(ece.rettype), which had a different setting of Base.allocatedinline from the actual return type $(ece.actualRetType). This is not presently supported (but open an issue).")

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
    msg = if ece.msg isa Cstring
        Base.unsafe_string(ece.msg)
    else
        ece.msg
    end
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
            ": catch this exception as `err` and call `code_typed(err)` to inspect the errornous code.\n";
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

# The name of the function that `inst` calls directly, or "" if `inst` is no such call.
function called_function_name(@nospecialize(inst::LLVM.Value))::String
    isa(inst, LLVM.CallInst) || return ""
    fn = inst.called_operand
    return isa(fn, LLVM.Function) ? fn.name : ""
end

# Whether the zero of an array with elements of type `T` depends on its size alone, and
# not on its elements.
function is_float_eltype(@nospecialize(T))::Bool
    return isbitstype(T) && (T <: AbstractFloat || T <: Complex{<:AbstractFloat})
end

function is_float_array_type(@nospecialize(TT))::Bool
    return TT isa DataType && TT <: Array && is_float_eltype(eltype(TT))
end

@static if VERSION < v"1.11-"
    # Runtime functions that return a new `Array` together with its own data.
    const ARRAY_ALLOCATORS = (
        "jl_alloc_array_1d", "ijl_alloc_array_1d",
        "jl_alloc_array_2d", "ijl_alloc_array_2d",
        "jl_alloc_array_3d", "ijl_alloc_array_3d",
        "jl_new_array", "ijl_new_array",
    )

    # The instructions that initialize the `Array` allocated by `alloc`, or `nothing` if
    # `alloc` is not the allocation of an `Array` with its own data. The runtime function
    # returns the `Array` complete.
    function array_initializers(
            alloc::LLVM.CallInst, ::Union{EnzymeContext, Nothing}
        )::Union{Nothing, Vector{LLVM.Instruction}}
        called_function_name(alloc) in ARRAY_ALLOCATORS || return nothing
        return LLVM.Instruction[]
    end
else
    # Functions that allocate an object for the code that follows to initialize.
    const OBJECT_ALLOCATORS = ("julia.gc_alloc_obj", "jl_gc_alloc_typed", "ijl_gc_alloc_typed")

    # Runtime functions that return a new `Memory` together with its own data.
    const MEMORY_ALLOCATORS = (
        "jl_alloc_genericmemory", "ijl_alloc_genericmemory",
        "jl_alloc_genericmemory_unchecked", "ijl_alloc_genericmemory_unchecked",
        "julia.gc_alloc_memory",
    )

    # Those that leave the length of the `Memory` to a store that follows the call. Julia
    # removes that store if nothing reads the length.
    const UNCHECKED_MEMORY_ALLOCATORS =
        ("jl_alloc_genericmemory_unchecked", "ijl_alloc_genericmemory_unchecked")

    # The offset of the `Memory` in an `Array`, and the size of the `MemoryRef` it is in.
    const ARRAY_MEMORY_OFFSET =
        Int(fieldoffset(Vector{Float64}, 1) + fieldoffset(MemoryRef{Float64}, 2))
    const ARRAY_REF_SIZE = sizeof(MemoryRef{Float64})

    # The offset of the data pointer in a `Memory`.
    const MEMORY_DATA_OFFSET = Int(fieldoffset(Memory{Float64}, 2))

    function is_float_memory_type(@nospecialize(TT))::Bool
        return TT isa DataType && TT <: Memory && is_float_eltype(eltype(TT))
    end

    # Whether `mem` is a `Memory` that the function being differentiated allocates, or the
    # empty instance of a `Memory` type, which has no elements.
    function is_fresh_memory(
            @nospecialize(mem::LLVM.Value),
            enzyme_ctx::Union{EnzymeContext, Nothing},
            seen::Set{LLVM.Value},
        )::Bool
        mem, _ = get_base_and_offset(mem; offsetAllowed = false)
        mem in seen && return true
        push!(seen, mem)
        called_function_name(mem) in MEMORY_ALLOCATORS && return true
        isa(mem, LLVM.CallInst) && is_inline_memory(mem) && return true
        if isa(mem, LLVM.PHIInst)
            for (v, _) in mem.incoming
                is_fresh_memory(v, enzyme_ctx, seen) || return false
            end
            return true
        end
        if isa(mem, LLVM.SelectInst)
            return is_fresh_memory(mem.operands[2], enzyme_ctx, seen) &&
                is_fresh_memory(mem.operands[3], enzyme_ctx, seen)
        end
        legal, obj = absint(mem, enzyme_ctx)
        return legal && is_memory_instance(unbind(obj))
    end

    # The stores into the object allocated by `alloc` that directly follow the allocation.
    function object_initializers(alloc::LLVM.CallInst)::Vector{LLVM.Instruction}
        inits = LLVM.Instruction[]
        ref = LLVM.API.LLVMGetNextInstruction(alloc)
        while ref != C_NULL
            inst = LLVM.Instruction(ref)
            if isa(inst, LLVM.StoreInst)
                first(get_base_and_offset(inst.operands[2])) == alloc || break
                push!(inits, inst)
            elseif !(
                    isa(inst, LLVM.BitCastInst) || isa(inst, LLVM.AddrSpaceCastInst) ||
                        isa(inst, LLVM.GetElementPtrInst) ||
                        called_function_name(inst) == "julia.pointer_from_objref"
                )
                break
            end
            ref = LLVM.API.LLVMGetNextInstruction(inst)
        end
        return inits
    end

    # Whether the stores that follow `alloc` make the object it allocates a `Memory` that
    # holds its own data, as Julia builds a small `Memory` of known length: they store
    # the length, and a data pointer that points into the object.
    function is_inline_memory(alloc::LLVM.CallInst)::Bool
        called_function_name(alloc) in OBJECT_ALLOCATORS || return false
        haslength = false
        hasdata = false
        for store in object_initializers(alloc)
            _, off = get_base_and_offset(store.operands[2])
            if off == 0
                haslength = true
            elseif off == MEMORY_DATA_OFFSET
                ptr, _ = get_base_and_offset(store.operands[1])
                called_function_name(ptr) == "julia.pointer_from_objref" || return false
                first(get_base_and_offset(ptr.operands[1])) == alloc || return false
                hasdata = true
            end
        end
        return haslength && hasdata
    end

    # The instructions that initialize the `Array` allocated by `alloc`, or `nothing` if
    # `alloc` is not the allocation of an `Array` with its own data. An `Array` is an
    # object that holds a `Memory`. Its initializing stores must write each of its bytes
    # once, and its `Memory` must be one the function being differentiated allocated:
    # the `Memory` of an argument or a global may hold active data that this function
    # cannot see.
    function array_initializers(
            alloc::LLVM.CallInst, enzyme_ctx::Union{EnzymeContext, Nothing}
        )::Union{Nothing, Vector{LLVM.Instruction}}
        called_function_name(alloc) in OBJECT_ALLOCATORS || return nothing
        size = alloc.operands[2]
        isa(size, LLVM.ConstantInt) || return nothing
        inits = object_initializers(alloc)
        dl = alloc.parent.parent.parent.datalayout
        written = Tuple{Int, Int}[]
        fresh = false
        for store in inits
            _, off = get_base_and_offset(store.operands[2])
            val = store.operands[1]
            push!(written, (off, off + LLVM.storage_size(dl, val.value_type)))
            if off == ARRAY_MEMORY_OFFSET
                is_fresh_memory(val, enzyme_ctx, Set{LLVM.Value}()) || return nothing
                fresh = true
            end
        end
        fresh || return nothing
        stop = 0
        for (lo, hi) in sort!(written)
            lo == stop || return nothing
            stop = hi
        end
        stop == convert(Int, size) || return nothing
        return inits
    end

    # When the inactive value `cur` is the data pointer or the `Memory` that an
    # initializing store puts into an array `fresh_array_allocation` accepts, return that
    # allocation and the offset of the store. The same goes for the data pointer of a
    # `Memory` that holds its own data. The array or `Memory` must be the only object
    # that holds `cur`: a value held by two arrays would get its shadow from one of them,
    # while the code around it may use the other.
    function fresh_array_field(
            @nospecialize(cur::LLVM.Value),
            gutils::GradientUtils,
            enzyme_ctx::Union{EnzymeContext, Nothing},
        )::Union{Nothing, Tuple{LLVM.CallInst, Int}}
        # The uses of a constant span every function of the module.
        isa(cur, LLVM.Instruction) || return nothing
        isa(cur.value_type, LLVM.PointerType) || return nothing
        store = nothing
        for use in cur.uses
            user = use.user
            (isa(user, LLVM.StoreInst) && user.operands[1] == cur) || continue
            store === nothing || return nothing
            store = user
        end
        store === nothing && return nothing
        alloc, off = get_base_and_offset(store.operands[2])
        isa(alloc, LLVM.CallInst) || return nothing
        legal, TT, _ = abs_typeof(alloc, enzyme_ctx, true)
        legal || return nothing
        holder = if is_float_array_type(TT) && 0 <= off < ARRAY_REF_SIZE
            fresh_array_allocation(alloc, TT, gutils, enzyme_ctx)
        elseif off == MEMORY_DATA_OFFSET && is_inline_memory(alloc)
            fresh_memory_allocation(alloc, TT, gutils, enzyme_ctx)
        else
            nothing
        end
        holder === nothing && return nothing
        store in object_initializers(alloc) || return nothing
        return (alloc, off)
    end
end

# Whether the call `user` of an array leaves the size of that array alone.
function call_keeps_array_size(user::LLVM.CallInst)::Bool
    fn = user.called_operand
    isa(fn, LLVM.Function) || return false
    # An error path: nothing that follows it uses the array.
    is_noreturn(fn) && return true
    return fn.name in ("llvm.julia.gc_preserve_begin", "julia.gc_preserve_begin")
end

# Whether Enzyme applies every change of the size of the array allocated by `alloc` to
# the shadow of that array as well. This holds for a change made through an active value
# the array has become part of (a phi or select). A change made through the inactive
# array itself would leave the shadow behind, so the array may only be read, be passed
# on to a phi or select, or be given to a call that keeps its size.
function array_size_is_mirrored(
        alloc::LLVM.CallInst, gutils::GradientUtils, inits::Vector{LLVM.Instruction}
    )::Bool
    todo = LLVM.Value[alloc]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        ptr = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        for use in ptr.uses
            user = use.user
            if isa(user, LLVM.LoadInst) || isa(user, LLVM.ICmpInst)
                continue
            elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                    isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
                is_constant_value(gutils, user) && push!(todo, user)
            elseif user in inits
                continue
            elseif isa(user, LLVM.CallInst) && call_keeps_array_size(user)
                continue
            else
                return false
            end
        end
    end
    return true
end

# When `cur`, an inactive value of the Julia type `TT`, is an array that the function
# being differentiated has just allocated, return the allocation; otherwise `nothing`.
#
# Such an array can be given a shadow: a zeroed array of the same size, which is what an
# active allocation gets. Activity analysis found the array inactive, so no active value
# is stored into it through any alias, and its shadow stays zero in forward mode and
# feeds nothing in reverse mode. An argument or a global is different: the analysis
# takes its inactivity as given and cannot see who else holds it.
function fresh_array_allocation(
        @nospecialize(cur::LLVM.Value),
        @nospecialize(TT),
        gutils::GradientUtils,
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Union{Nothing, LLVM.CallInst}
    is_float_array_type(TT) || return nothing
    alloc, off = get_base_and_offset(cur; offsetAllowed = false)
    (off == 0 && isa(alloc, LLVM.CallInst)) || return nothing
    inits = array_initializers(alloc, enzyme_ctx)
    inits === nothing && return nothing
    # Enzyme gives an active allocation a shadow of its own.
    is_constant_value(gutils, alloc) || return nothing
    # Only a `Vector` can be resized.
    if TT <: Vector && !array_size_is_mirrored(alloc, gutils, inits)
        return nothing
    end
    return alloc
end

@static if VERSION >= v"1.11-"
    # Whether an array that `fresh_array_allocation` accepts holds the `Memory` that `mem`
    # allocates, or the data pointer of that `Memory`.
    function memory_in_fresh_array(
            mem::LLVM.CallInst,
            gutils::GradientUtils,
            enzyme_ctx::Union{EnzymeContext, Nothing},
        )::Bool
        todo = LLVM.Value[mem]
        seen = Set{LLVM.Value}()
        while !isempty(todo)
            val = pop!(todo)
            val in seen && continue
            push!(seen, val)
            for use in val.uses
                user = use.user
                if isa(user, LLVM.StoreInst)
                    user.operands[1] == val || continue
                    obj, _ = get_base_and_offset(user.operands[2])
                    isa(obj, LLVM.CallInst) || continue
                    legal, TT, _ = abs_typeof(obj, enzyme_ctx, true)
                    legal || continue
                    fresh_array_allocation(obj, TT, gutils, enzyme_ctx) === nothing ||
                        return true
                elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                        isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) ||
                        isa(user, LLVM.SelectInst) ||
                        called_function_name(user) == "julia.pointer_from_objref"
                    push!(todo, user)
                elseif isa(user, LLVM.LoadInst)
                    # The data pointer.
                    isa(user.value_type, LLVM.PointerType) && push!(todo, user)
                end
            end
        end
        return false
    end

    # When `cur`, an inactive value of the Julia type `TT`, is a `Memory` that the function
    # being differentiated has just allocated, return the allocation; otherwise `nothing`.
    #
    # Julia can remove the array around a `Memory`, and the `Memory` then meets active
    # values on its own. It gets a shadow for the reason an array does. The `Memory` of
    # an array that `fresh_array_allocation` accepts is left to that array: the shadow of
    # the array holds the shadow of its `Memory`, and a second one would not match it.
    function fresh_memory_allocation(
            @nospecialize(cur::LLVM.Value),
            @nospecialize(TT),
            gutils::GradientUtils,
            enzyme_ctx::Union{EnzymeContext, Nothing},
        )::Union{Nothing, LLVM.CallInst}
        is_float_memory_type(TT) || return nothing
        alloc, off = get_base_and_offset(cur; offsetAllowed = false)
        (off == 0 && isa(alloc, LLVM.CallInst)) || return nothing
        if !(called_function_name(alloc) in MEMORY_ALLOCATORS || is_inline_memory(alloc))
            return nothing
        end
        # Enzyme gives an active allocation a shadow of its own.
        is_constant_value(gutils, alloc) || return nothing
        memory_in_fresh_array(alloc, gutils, enzyme_ctx) && return nothing
        return alloc
    end

    # When the inactive value `cur` is the data pointer that a load takes from a `Memory`
    # of floating-point numbers, return that `Memory`; otherwise `nothing`. The shadow of
    # the data pointer is the data pointer of the shadow of the `Memory`.
    function memory_of_data_pointer(
            @nospecialize(cur::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}
        )::Union{Nothing, LLVM.Value}
        (isa(cur, LLVM.LoadInst) && isa(cur.value_type, LLVM.PointerType)) || return nothing
        mem, off = get_base_and_offset(cur.operands[1])
        off == MEMORY_DATA_OFFSET || return nothing
        legal, TT, _ = abs_typeof(mem, enzyme_ctx, true)
        (legal && is_float_memory_type(TT)) || return nothing
        return mem
    end

    # Whether `narray` is complete after the `stores` stores that initialize it: `narray`
    # is what `alloc` allocates, an array or a `Memory`, in the function that Enzyme is
    # building. That function has the allocation and those of its stores that Enzyme
    # kept, or takes the finished result from the tape.
    function fresh_allocation_is_complete(
            alloc::LLVM.CallInst, narray::LLVM.Instruction, stores::Integer
        )::Bool
        name = called_function_name(alloc)
        if name in OBJECT_ALLOCATORS
            return called_function_name(narray) != name ||
                stores >= length(object_initializers(alloc))
        elseif name in UNCHECKED_MEMORY_ALLOCATORS
            for store in object_initializers(alloc)
                last(get_base_and_offset(store.operands[2])) == 0 && return true
            end
            return false
        end
        return true
    end
end

const FRESH_ARRAY_SHADOW = "enzymejl_fresh_array_shadow"

# Whether the instruction `def` is available where `B` inserts.
function is_available_at(def::LLVM.Instruction, B::LLVM.IRBuilder)::Bool
    # An instruction at `B` to ask the dominator tree about.
    probe = alloca!(B, LLVM.Int8Type())
    domtree = LLVM.DomTree(def.parent.parent)
    res = LLVM.dominates(domtree, def, probe)
    LLVM.dispose(domtree)
    erase!(probe)
    return res
end

# The shadows, one per batch lane, of the array or `Memory` that `alloc` allocates. They
# follow the allocation and the stores that initialize it, are created once, and are
# shared by every request, so that an array and what it holds get the same shadow
# wherever they merge with active values. They stay in place if the request they were
# created for fails.
#
# A shadow is `make_zero` of the finished array or `Memory`. A `Memory` may lack its
# length, though (see `UNCHECKED_MEMORY_ALLOCATORS`), so where its allocation is at hand
# the shadow is the one an active allocation gets: Enzyme's allocation handler calls
# the allocating function again and zeroes the result. Every instruction emitted for a
# shadow carries the metadata `FRESH_ARRAY_SHADOW` (see `retire_fresh_array_shadows!`).
#
# Return `nothing`, and emit nothing, if the shadows are not available at `B`. A request
# for what an array holds can come from a place that the array does not dominate.
function fresh_array_shadows!(
        B::LLVM.IRBuilder,
        gutils::GradientUtils,
        alloc::LLVM.CallInst,
        width::Integer,
    )::Union{Nothing, Vector{LLVM.Value}}
    # The allocation in the function that Enzyme is building. In the reverse pass of
    # split mode Enzyme repeats it, takes its result from the tape, or, if it needs
    # neither, leaves a placeholder phi.
    narray = new_from_original(gutils, alloc)
    (isa(narray, LLVM.Instruction) && !isa(narray, LLVM.PHIInst)) || return nothing
    # Whether the allocation handler can repeat the allocation.
    repeats = false
    @static if VERSION >= v"1.11-"
        name = called_function_name(alloc)
        repeats = name in MEMORY_ALLOCATORS && called_function_name(narray) == name
    end
    complete = narray
    stores = 0
    shadows = LLVM.Value[]
    ref = LLVM.API.LLVMGetNextInstruction(narray)
    while ref != C_NULL
        inst = LLVM.Instruction(ref)
        if isa(inst, LLVM.StoreInst)
            if first(get_base_and_offset(inst.operands[2])) == narray
                complete = inst
                stores += 1
            end
        elseif isa(inst, LLVM.CallInst)
            again = repeats && inst.called_operand == narray.called_operand
            if haskey(inst.metadata, FRESH_ARRAY_SHADOW)
                if again || narray in inst.operands
                    push!(shadows, inst)
                end
            elseif again
                # The next allocation of this kind. Its shadows follow it.
                break
            end
        end
        ref = LLVM.API.LLVMGetNextInstruction(inst)
    end
    if length(shadows) == width
        is_available_at(last(shadows), B) || return nothing
        return shadows
    end
    @static if VERSION >= v"1.11-"
        if !repeats && !fresh_allocation_is_complete(alloc, narray, stores)
            return nothing
        end
    end
    is_available_at(complete, B) || return nothing
    empty!(shadows)
    stop = LLVM.API.LLVMGetNextInstruction(complete)
    @dispose builder = LLVM.IRBuilder() begin
        position!(builder, LLVM.after(complete))
        for _ in 1:width
            shadow = if repeats
                args = LLVM.API.LLVMValueRef[]
                for arg in narray.arguments
                    push!(args, arg.ref)
                end
                LLVM.Instruction(
                    GC.@preserve args array_shadow_handler(
                        builder.ref, alloc.ref, Csize_t(length(args)), pointer(args),
                        gutils.ref,
                    )
                )
            else
                emit_apply_generic!(
                    builder, LLVM.Value[unsafe_to_llvm(builder, make_zero), narray]
                )
            end
            push!(shadows, shadow)
        end
    end
    ref = LLVM.API.LLVMGetNextInstruction(complete)
    while ref != stop
        inst = LLVM.Instruction(ref)
        inst.metadata[FRESH_ARRAY_SHADOW] = MDNode(LLVM.Metadata[])
        ref = LLVM.API.LLVMGetNextInstruction(inst)
    end
    return shadows
end

# In the reverse pass of split mode Enzyme keeps the values that it found it to need, and
# leaves a placeholder phi in place of every other one. It reports a placeholder that
# still has uses, as `phi` here, with the message `cause`.
#
# `fresh_array_shadows!` may have made a shadow before Enzyme dropped the array, or the
# size, that the shadow is made from. If that is all that uses `phi`, remove the shadows
# and return `true`: the array has no shadow in this function, so where the shadow was
# used the function raises the error that the array raised before it could get one.
# Otherwise change nothing and return `false`.
function retire_fresh_array_shadows!(phi::LLVM.PHIInst, cause::String, bt)::Bool
    todo = LLVM.Instruction[]
    for use in phi.uses
        user = use.user
        if !(isa(user, LLVM.Instruction) && haskey(user.metadata, FRESH_ARRAY_SHADOW))
            return false
        end
        push!(todo, user)
    end
    isempty(todo) && return false
    # What makes the shadows, and so cannot stay.
    dead = LLVM.Instruction[]
    while !isempty(todo)
        inst = pop!(todo)
        inst in dead && continue
        push!(dead, inst)
        for use in inst.uses
            user = use.user
            if isa(user, LLVM.Instruction) && haskey(user.metadata, FRESH_ARRAY_SHADOW)
                push!(todo, user)
            end
        end
    end
    io = IOBuffer()
    println(io, "Enzyme: Mismatched activity for an array that the function allocates")
    println(io, " The reverse pass of split mode has no shadow for the array: it does not keep a value that the shadow is made from")
    println(io, " " * first(split(cause, '\n')))
    if bt !== nothing
        Base.show_backtrace(io, bt)
    end
    msg = String(take!(io))
    mi, _ = enzyme_custom_extract_mi(phi.parent.parent::LLVM.Function, false) #=error=#
    world = mi === nothing ? nothing : enzyme_world()
    @dispose B = LLVM.IRBuilder() begin
        for inst in dead
            isa(inst.value_type, LLVM.VoidType) && continue
            seen = LLVM.Instruction[]
            for use in inst.uses
                user = use.user
                (user in dead || user in seen) && continue
                push!(seen, user)
                # The slot in which Enzyme keeps a value for the reverse pass. What reads
                # the slot follows a use that raises the error.
                if isa(user, LLVM.StoreInst) && haskey(user.metadata, LLVM.MD_invariant_group)
                    continue
                end
                ats = LLVM.Instruction[]
                if isa(user, LLVM.PHIInst)
                    for (v, bb) in user.incoming
                        v == inst && push!(ats, bb.terminator)
                    end
                else
                    push!(ats, user)
                end
                for at in ats
                    position!(B, LLVM.before(at))
                    if mi !== nothing
                        emit_error(
                            B, nothing, (msg, mi, world),
                            EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt},
                        )
                    else
                        emit_error(
                            B, nothing, msg,
                            EnzymeRuntimeActivityError{Cstring, Nothing, Nothing},
                        )
                    end
                end
            end
            replace_uses!(inst, LLVM.UndefValue(inst.value_type))
        end
    end
    for inst in dead
        erase!(inst)
    end
    return true
end

# The value of each batch lane of `val`.
function batch_lanes!(
        B::LLVM.IRBuilder,
        @nospecialize(val::LLVM.Value),
        width::Integer,
        created::Vector{LLVM.Instruction},
    )::Vector{LLVM.Value}
    width == 1 && return LLVM.Value[val]
    lanes = LLVM.Value[]
    for idx in 1:width
        push!(lanes, push_emitted!(created, extract_value!(B, val, idx - 1), val))
    end
    return lanes
end

# Record `val` in `created` if the builder emitted it. A builder that has nothing to do
# returns its `operand`.
function push_emitted!(
        created::Vector{LLVM.Instruction},
        @nospecialize(val::LLVM.Value),
        @nospecialize(operand::LLVM.Value),
    )::LLVM.Value
    if val != operand && isa(val, LLVM.Instruction)
        push!(created, val)
    end
    return val
end

# The replacement for an inactive value of type `ty` that is the array with the
# per-lane `shadows` (`offset === nothing`), or what that array holds at `offset`: the
# shadows themselves, or what they hold at `offset`.
function emit_fresh_array_replacement!(
        B::LLVM.IRBuilder,
        shadows::Vector{LLVM.Value},
        ty::LLVM.LLVMType,
        offset::Union{Nothing, Int},
        created::Vector{LLVM.Instruction},
    )::LLVM.Value
    T_int8 = LLVM.Int8Type()
    width = length(shadows)
    res = width == 1 ? nothing :
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, ty)))
    for (idx, shadow) in enumerate(shadows)
        if offset === nothing
            lane = push_emitted!(created, bitcast!(B, shadow, ty), shadow)
        else
            obj = addrspacecast!(B, shadow, LLVM.PointerType(T_int8, Derived))
            push!(created, obj)
            ptr = inbounds_gep!(B, T_int8, obj, LLVM.Value[LLVM.ConstantInt(offset)])
            push!(created, ptr)
            slot = pointercast!(B, ptr, LLVM.PointerType(ty, Derived))
            push_emitted!(created, slot, ptr)
            lane = load!(B, ty, slot)
            push!(created, lane)
        end
        if width == 1
            res = lane
        else
            res = insert_value!(B, res, lane, idx - 1)
            push!(created, res)
        end
    end
    return res
end

parent_scope(val::LLVM.Function, depth = 0) = depth == 0 ? val.parent : val
parent_scope(val::LLVM.Module, depth = 0) = val
parent_scope(@nospecialize(val::LLVM.Value), depth = 0) = parent_scope(val.parent, depth + 1)
parent_scope(val::LLVM.Argument, depth = 0) =
    parent_scope(val.parent, depth + 1)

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
    bt = nothing
    ir = nothing
    if val != C_NULL
        val = LLVM.Value(val)
        if isa(val, LLVM.Instruction)
            dbgval = val
            while dbgval.debug_location === nothing
                dbgval = dbgval.next
                dbgval === nothing && break
            end
            if dbgval !== nothing
                bt = GPUCompiler.backtrace(dbgval)
            end
        end
        if isa(val, LLVM.ConstantExpr)
            for u in val.users
                if isa(u, LLVM.Instruction)
                    bt = GPUCompiler.backtrace(u)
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
    irstr() = ir === nothing ? nothing : string(ir)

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
                    Base.show_backtrace(io, bt)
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
                println(io, "\nValue of type: ", Core.Typeof(obj))
                println(io, " of value    : ", obj)
                if obj0 isa Core.Binding
                    println(io, " binding     : ", obj0)
                end
                println(io)
            end
            if !isa(val, LLVM.Argument) && !isa(val, LLVM.GlobalVariable)
                print(io, "\n Inverted pointers: \n")
                ip = API.EnzymeGradientUtilsInvertedPointersToString(gutils)
                sval = Base.unsafe_string(ip)
                write(io, sval)
                API.EnzymeStringFree(ip)
            end
            print(io, '\n', msg, '\n')
            if bt !== nothing
                print(io, "\nCaused by:")
                Base.show_backtrace(io, bt)
                println(io)
            end
        end
        emit_error(IRBuilder(B), nothing, msgN, EnzymeNoShadowError)
        return LLVM.null(get_shadow_type(gutils, val.value_type)).ref
    elseif errtype == API.ET_IllegalTypeAnalysis
        data = API.EnzymeTypeAnalyzerRef(data)
        ip = API.EnzymeTypeAnalyzerToString(data)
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
        throw(IllegalTypeAnalysisException(msg, mi, world, sval, irstr(), bt))
    elseif errtype == API.ET_NoType
        @assert B != C_NULL
        B = IRBuilder(B)

        data = API.EnzymeTypeAnalyzerRef(data)
        ip = API.EnzymeTypeAnalyzerToString(data)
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
                Base.show_backtrace(io, bt)
                println(io)
            end
            pscope = parent_scope(val)::LLVM.Function
            mi, rt = enzyme_custom_extract_mi(pscope, false) #=error=#
            if mi !== nothing
                println(io, "within ", mi)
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
        if isa(val, LLVM.PHIInst) && occursin("Illegal replace ficticious phi for", msg) &&
                retire_fresh_array_shadows!(val, msg, bt)
            return C_NULL
        end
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
                data = LLVM.Value(LLVM.API.LLVMValueRef(data))
                println(io, "cur = ", string(data))
            end
        end
        GPUCompiler.@safe_warn msgN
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
                Base.show_backtrace(io, bt)
            end
        end
        GPUCompiler.@safe_warn msg2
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
                return shadowres
            end
        end

        illegalVal = nothing
        mode = get_mode(gutils)

        function make_replacement(@nospecialize(cur::LLVM.Value), prevbb::LLVM.IRBuilder)::LLVM.Value
            ncur = new_from_original(gutils, cur)
            if cur in keys(seen)
                return seen[cur]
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

            @static if VERSION >= v"1.11-"
                field = fresh_array_field(cur, gutils, enzyme_ctx)
                if field !== nothing
                    shadows = fresh_array_shadows!(prevbb, gutils, field[1], width)
                    if shadows !== nothing
                        return emit_fresh_array_replacement!(
                            prevbb, shadows, cur.value_type, field[2], created,
                        )
                    end
                end

                mem = memory_of_data_pointer(cur, enzyme_ctx)
                if mem !== nothing
                    shadow = make_replacement(mem, prevbb)
                    if illegal
                        return ncur
                    end
                    # A `Memory` that is its own shadow needs nothing new.
                    if width != 1 || shadow != new_from_original(gutils, mem)
                        return emit_fresh_array_replacement!(
                            prevbb, batch_lanes!(prevbb, shadow, width, created),
                            cur.value_type, MEMORY_DATA_OFFSET, created,
                        )
                    end
                end
            end

            if isa(cur, LLVM.CallInst)
                _, callRT = enzyme_custom_extract_mi(cur, false)
                if callRT !== nothing && get_return_info(callRT)[2] === nothing && guaranteed_const_nongen(callRT, world)
                    return make_batched(ncur, prevbb)
                end
            end

            legal, TT, byref = abs_typeof(cur, enzyme_ctx, true)

            if legal
                if guaranteed_const_nongen(TT, world)
                    return make_batched(ncur, prevbb)
                end

                fresh = fresh_array_allocation(cur, TT, gutils, enzyme_ctx)
                @static if VERSION >= v"1.11-"
                    if fresh === nothing
                        fresh = fresh_memory_allocation(cur, TT, gutils, enzyme_ctx)
                    end
                end
                if fresh !== nothing
                    shadows = fresh_array_shadows!(prevbb, gutils, fresh, width)
                    if shadows !== nothing
                        return emit_fresh_array_replacement!(
                            prevbb, shadows, cur.value_type, nothing, created,
                        )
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
                            (isa(cur, LLVM.ConstantExpr) || isa(cur, LLVM.GlobalVariable)) &&
                            cur == data2
                        if width == 1
                            if mode == API.DEM_ForwardMode
                                instance = make_zero(obj)
                                return unsafe_to_llvm(prevbb, instance)
                            else
                                res = emit_allocobj!(prevbb, Base.RefValue{TT})
                                T_int8 = LLVM.Int8Type()
                                T_size_t = convert(LLVM.LLVMType, UInt)
                                LLVM.memset!(prevbb, bitcast!(prevbb, res, LLVM.PointerType(T_int8, 10)), LLVM.ConstantInt(T_int8, 0), LLVM.ConstantInt(T_size_t, sizeof(TT)), 0)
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
                                    LLVM.memset!(prevbb, bitcast!(prevbb, sres, LLVM.PointerType(T_int8, 10)), LLVM.ConstantInt(T_int8, 0), LLVM.ConstantInt(T_size_t, sizeof(TT)), 0)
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

                badval = if legal2
                    sv = string(obj) * " of type" * " " * string(TT)
                    if obj0 isa Core.Binding
                        sv = sv * " binded at " * string(obj0)
                    end
                    sv
                else
                    "Unknown object of type" * " " * string(TT)
                end
                @assert !illegal
                illegalVal = cur
                illegal = true
                return make_batched(ncur, prevbb)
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

            tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils, cur))
            st = API.EnzymeTypeTreeToString(tt)
            st2 = Base.unsafe_string(st)
            API.EnzymeStringFree(st)
            if st2 == "{[-1]:Integer}"
                return make_batched(ncur, prevbb)
            end

            if !illegal
                illegal = true
                illegalVal = cur
            end
            return ncur
        end

        b = IRBuilder(B)
        replacement = make_replacement(data2, b)

        if !illegal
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
        msg2 = sprint() do io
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
                Base.show_backtrace(io, bt)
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
        mode = Enzyme.API.DEM_ReverseModeCombined

        if mi !== nothing
            emit_error(b, nothing, (msg2, mi, world), EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt})
        else
            emit_error(b, nothing, msg2, EnzymeRuntimeActivityError{Cstring, Nothing, Nothing})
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
                Base.show_backtrace(io, bt)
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
