struct RuntimeCallWrapper{F}
    f::F
end

# Builtins need a Julia entry point. A dynamically dispatched long-tuple map also
# needs an inner call so the interpreter can apply its method-checked rewrite.
# Other map methods must remain entry points: if the wrapper's inner call stays
# dynamic, differentiating it would enter the same wrapper again indefinitely.
@inline runtime_function(f, ::Type) = f
@inline runtime_function(f::Core.Builtin, ::Type) = RuntimeCallWrapper(f)
@inline function runtime_function(f::typeof(Base.map), ::Type{TT}) where {TT}
    return TT <: Tuple{Any, Base.Any32, Vararg{Base.Any32}} ? RuntimeCallWrapper(f) : f
end

# `deepcopy` of a `Const` argument: the copy is new data that nothing differentiated
# reaches. The runtime rules below make the copy and its zero shadow themselves when
# the hook returns this marker, as they do for a global read, and compile no
# derivative. Called as a function, the marker copies.
struct ConstantDeepcopy end
@inline (::ConstantDeepcopy)(x) = Base.deepcopy(x)

# The function a dynamically dispatched call compiles in Reverse mode, from the types
# `TT` of its arguments and their annotations `Annotated`. The augmented and the
# reverse pass must choose the same one.
@inline reverse_runtime_function(f, ::Type{TT}, ::Type{Annotated}) where {TT, Annotated} =
    runtime_function(f, TT)
@inline function reverse_runtime_function(
        f::typeof(Base.deepcopy),
        ::Type{TT},
        ::Type{Annotated},
    ) where {TT, Annotated}
    TT <: Tuple{Any} || return f
    return fieldtype(Annotated, 1) <: Const ? ConstantDeepcopy() : f
end

"""
    ReadonlyArg{Active}()

The activity `generic_setup` passes, instead of `Active::Bool`, for an operand of a
dynamic call that holds data of an argument the readonly check covers
(`readonly_operands`). The derivative of the method the call reaches is then
compiled with that check on the operand (`readonly_args`). The check follows the
operand's primal memory, so it applies whether or not the operand is
differentiable.
"""
struct ReadonlyArg{Active} end

"""
    ReadLaterArg{Active, Places}()

The activity `generic_setup` passes, instead of `Active::Bool`, for a constant operand of a
dynamic call through which the method may write into a `Const` argument that is read
after the call, at `Places` of the operand (`read_later_places`). The derivative of that
method then checks its stores there (`mark_constant_storage!`). An operand that is not constant
has it if data in it comes from an error that the program caught (`mark_caught_error_stores!`).
"""
struct ReadLaterArg{Active, Places} end

@inline is_active_arg(active::Bool) = active
@inline is_active_arg(::ReadonlyArg{Active}) where {Active} = Active
@inline is_active_arg(::ReadLaterArg{Active}) where {Active} = Active

@inline is_readonly_arg(@nospecialize(activity)) = activity isa ReadonlyArg

# The activity `generic_setup` passes for an operand.
function activity_value(
        B::LLVM.IRBuilder, active::Bool, readonly::Bool, @nospecialize(read_later::Union{Nothing, Tuple}) = nothing,
    )::LLVM.Value
    readonly && return unsafe_to_llvm(B, ReadonlyArg{active}())
    read_later === nothing && return unsafe_to_llvm(B, active)
    return unsafe_to_llvm(B, ReadLaterArg{active, read_later}())
end

"""
    readonly_args(activity::Tuple)

The `err_if_func_written` a dynamic call's rules compile the method it reaches
with: `Val(false)`, or one entry per operand, the function first: `true` for those
whose activity is `ReadonlyArg`, the places for `ReadLaterArg`, `false` for others.

It is computed from the type of `activity` alone, so inference knows the result
wherever it knows that type. The rules pass it to `thunk`, and when an outer
differentiation compiles a rule's body (nested AD through a dynamic call), the
thunk the body calls must be a constant there: only a call to a constant thunk
address is replaced by the thunk's code (`import_cached_autodiff!`), and a call
through any other pointer cannot be differentiated ("Did not have return index set
when differentiating function"). Computed from the values, `any` over a tuple
without a `ReadonlyArg` did not fold, so the result was
`Union{Val{(false, …)}, Val{false}}` and the thunk was picked at run time.
"""
@generated function readonly_args(activity::Tuple)
    params = activity.parameters
    flags = Vector{Union{Bool, Tuple}}(undef, length(params))
    for i in eachindex(params)
        flags[i] = params[i] <: ReadonlyArg ? true : params[i] <: ReadLaterArg ? params[i].parameters[2] : false
    end
    all(==(false), flags) && return :(Val(false))
    return :(Val($(Tuple(flags))))
end

# `readonly_args` for a splatting call (`_apply_iterate`), whose `nargs` arguments
# are not the operands: only the called function can be checked.
@inline readonly_callee(@nospecialize(activity), ::Val{nargs}) where {nargs} =
    is_readonly_arg(activity) ? Val((true, ntuple(Returns(false), Val(nargs))...)) : Val(false)

@generated function (w::RuntimeCallWrapper{F})(args::Vararg{Any, N}) where {F, N}
    cargs = Expr[]
    for i in 1:N
        push!(cargs, :(args[$i]))
    end
    cexp = Expr(:call, F.instance, cargs...)
    if F === typeof(Core.apply_type)
        cexp = :($cexp::Union{Type, Core.TypeofVararg, TypeVar})
    end
    return quote
        Base.@_inline_meta
        $cexp
    end
end

@generated function create_activity_wrapper(::Val{Width}, ::Val{atup}, ::Val{aref}, primarg::PT, shadowarg) where {Width, atup, aref, PT}
    if atup && aref != AnyState
        @assert PT !== DataType
        if aref == ActiveState
            return quote
                Base.@_inline_meta
                Active(primarg)
            end
        elseif aref == MixedState
            if Width == 1
                return quote
                    Base.@_inline_meta
                    MixedDuplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchMixedDuplicated(primarg, shadowarg)
                end
            end
        else
            if Width == 1
                return quote
                    Base.@_inline_meta
                    Duplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchDuplicated(primarg, shadowarg)
                end
            end
        end
    else
        return quote
            Base.@_inline_meta
            Const(primarg)
        end
    end
end

function setup_macro_wraps(
        forwardMode::Bool,
        N::Int,
        Width::Int,
        base = nothing,
        iterate = false;
        func = true,
        mixed_or_active = false,
        reverse = false,
    )
    primargs = Union{Symbol, Expr}[]
    shadowargs = Union{Symbol, Expr}[]
    batchshadowargs = Vector{Union{Symbol, Expr}}[]
    primtypes = Union{Symbol, Expr}[]
    allargs = Expr[]
    typeargs = Symbol[]
    dfns = Union{Symbol, Expr}[:df]
    base_idx = 1
    if func
        for w in 2:Width
            if base === nothing
                shad = Symbol("df_$w")
                t = Symbol("DF__$w*")
                e = :($shad::$t)
                push!(allargs, e)
                push!(typeargs, t)
            else
                shad = :($base[$base_idx])
                base_idx += 1
            end
            push!(dfns, shad)
        end
    end
    for i in 1:N
        if base === nothing
            prim = Symbol("primal_$i")
            t = Symbol("PT_$i")
            e = :($prim::$t)
            push!(allargs, e)
            push!(typeargs, t)
        else
            prim = :($base[$base_idx])
            base_idx += 1
        end
        t = :(Core.Typeof($prim))
        push!(primargs, prim)
        push!(primtypes, t)
        shadows = Union{Symbol, Expr}[]
        for w in 1:Width
            if base === nothing
                shad = Symbol("shadow_$(i)_$w")
                t = Symbol("ST_$(i)_$w")
                e = :($shad::$t)
                push!(allargs, e)
                push!(typeargs, t)
            else
                shad = :($base[$base_idx])
                base_idx += 1
            end
            push!(shadows, shad)
        end
        push!(batchshadowargs, shadows)
        if Width == 1
            push!(shadowargs, shadows[1])
        else
            push!(shadowargs, :(($(shadows...),)))
        end
    end
    @assert length(primargs) == N
    @assert length(primtypes) == N
    wrapped = Expr[]
    modbetween = Expr[:(MB[1])]
    active_refs = Expr[]
    for i in 1:N
        if iterate
            # `MB` has one entry per operand of `_apply_iterate` (`generic_setup`):
            # the function, then each splatted argument, so argument `i` has
            # `MB[i + 1]`. Each of its elements, an argument of the callee, gets it.
            push!(modbetween, :(ntuple(Returns(MB[$(i + 1)]), Val(length($(splat_operands_var(i)))))))
        end
        aref = Symbol("active_ref_$i")
        push!(active_refs, Expr(:(=), aref, Expr(:call, active_reg_nothrow, primtypes[i])))
        expr = if iterate
            if forwardMode
                dupexpr = if Width == 1
                    quote
                        iterate_unwrap_fwd_dup($(primargs[i]), $(shadowargs[i]))
                    end
                else
                    quote
                        iterate_unwrap_fwd_batchdup(
                            Val($Width),
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    end
                end
                :(
                    if is_active_arg(ActivityTup[$i + 1]) && !guaranteed_const($(primtypes[i]))
                        @assert $(primtypes[i]) !== DataType
                        $dupexpr
                    else
                        map(Const, $(primargs[i]))
                    end
                )
            else
                mixexpr = if Width == 1
                    quote
                        iterate_unwrap_augfwd_mix(
                            Val($reverse),
                            refs,
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    end
                else
                    quote
                        iterate_unwrap_augfwd_batchmix(
                            Val($reverse),
                            refs,
                            Val($Width),
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    end
                end
                dupexpr = if Width == 1
                    quote
                        iterate_unwrap_augfwd_dup(
                            Val($reverse),
                            refs,
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    end
                else
                    quote
                        iterate_unwrap_augfwd_batchdup(
                            Val($reverse),
                            refs,
                            Val($Width),
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    end
                end
                :(
                    if is_active_arg(ActivityTup[$i + 1]) && !guaranteed_const($(primtypes[i]))
                        @assert $(primtypes[i]) !== DataType
                        if $aref == ActiveState
                            iterate_unwrap_augfwd_act($(primargs[i])...)
                        elseif $aref == MixedState
                            $mixexpr
                        else
                            $dupexpr
                        end
                    else
                        map(Const, $(primargs[i]))
                    end
                )
            end
        else
            if forwardMode
                quote
                    if is_active_arg(ActivityTup[$i + 1]) && !guaranteed_const($(primtypes[i]))
                        $((Width == 1) ? :Duplicated : :BatchDuplicated)(
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    else
                        Const($(primargs[i]))
                    end
                end
            else
                Expr(:call, create_activity_wrapper, Val(Width), :(Val(is_active_arg(ActivityTup[$i + 1]))), :(Val($aref)), primargs[i], shadowargs[i])
            end
        end
        push!(wrapped, expr)
    end

    any_mixed = nothing
    for i in 1:N
        aref = Symbol("active_ref_$i")
        if mixed_or_active
            if any_mixed isa Nothing
                any_mixed = :($aref == MixedState || $aref == ActiveState)
            else
                any_mixed = :($any_mixed || $aref == MixedState || $aref == ActiveState)
            end
        else
            if any_mixed isa Nothing
                any_mixed = :($aref == MixedState)
            else
                any_mixed = :($any_mixed || $aref == MixedState)
            end
        end
    end
    if any_mixed isa Nothing
        any_mixed = false
    end
    push!(active_refs, Expr(:(=), :any_mixed, any_mixed))
    return primargs,
        shadowargs,
        primtypes,
        allargs,
        typeargs,
        wrapped,
        batchshadowargs,
        modbetween,
        active_refs,
        dfns
end

function module_lookup_aug_shadow(res::RT) where {RT}
    activity = active_reg_nothrow(RT)
    if activity == ActiveState || activity == MixedState
        return Ref{RT}(make_zero(res))
    end
    return make_zero(res)
end

"""
    MayReturn(f)

Calls `f`, a function that always throws, and could return as far as Julia's inference can tell.

Enzyme makes no derivative of a function that never returns. But a `catch` can read what such a function has changed
before it throws, and in Forward only its derivative changes the shadows.
"""
struct MayReturn{F}
    f::F
    MayReturn(f) = new{Core.Typeof(f)}(f)
end

@noinline function (m::MayReturn)(args::Vararg{Any, N})::Nothing where {N}
    Base.inferencebarrier(false)::Bool || m.f(args...)
    return nothing
end

may_return(fa::Const) = Const(MayReturn(fa.val))
may_return(fa::Duplicated) = Duplicated(MayReturn(fa.val), MayReturn(fa.dval))
may_return(fa::BatchDuplicated) = BatchDuplicated(MayReturn(fa.val), map(MayReturn, fa.dval))

# What Forward calls for `fa`, a callee with the return type `rt`: a `MayReturn` if it always throws and has an argument
# in which it can change something with a derivative.
@inline forward_callee(@nospecialize(rt::Type), fa::Annotation, args::Tuple) = fa
@inline forward_callee(::Type{Union{}}, fa::Union{Const, Duplicated, BatchDuplicated}, args::Tuple) = may_return(fa)
@inline forward_callee(::Type{Union{}}, fa::Const, args::Tuple{Vararg{Const}}) = fa

function body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)
    nnothing = Vector{Nothing}(undef, Width + 1)
    nres = Vector{Expr}(undef, Width + 1)
    fill!(nnothing, nothing)
    fill!(nres, :(res[1]))
    ModifiedBetween = Vector{Bool}(undef, N + 1)
    fill!(ModifiedBetween, false)
    ElTypes = Vector{Expr}(undef, N)
    Types = Vector{Expr}(undef, N)
    globalargs = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds ElTypes[i] = :(eltype(Core.Typeof(args[$i])))
        @inbounds Types[i] = :(Core.Typeof(args[$i]))
        @inbounds globalargs[i] = :(args[$i].val)
    end
    globalshadows = fill(:(RuntimeActivity ? gv : make_zero(gv)), Width)

    retres = if Width == 1
        :(return ReturnType((res[2], res[1])))
    else
        :(return ReturnType((res[2], res[1]...)))
    end
    dup = if Width == 1
        :(Duplicated(f, df))
    else
        :(BatchDuplicated(f, ($(dfns...),)))
    end
    dupty = if Width == 1
        :(Duplicated{FT})
    else
        :(BatchDuplicated{FT, $Width})
    end

    return quote
        args = ($(wrapped...),)
        if f isa typeof(Core.getglobal)
            # A module has no shadow. Read once, including the optional order,
            # and avoid recursively differentiating the builtin wrapper.
            gv = Core.getglobal($(globalargs...))
            return ReturnType((gv, $(globalshadows...)))
        end
        # TODO: Annotation of return value
        # tt0 = Tuple{$(primtypes...)}
        tt = Tuple{$(ElTypes...)}
        f = runtime_function(f, tt)
        tt′ = Tuple{$(Types...)}
        FT = Core.Typeof(f)
        rt0 = callee_primal_return_type(Forward, f, tt)

        dupClosure = is_active_arg(ActivityTup[1])
        if dupClosure && guaranteed_const(FT)
            dupClosure = false
        end

        fa = forward_callee(rt0, dupClosure ? $dup : Const(f), args)
        always_throws = fa.val isa MayReturn
        rt = always_throws ? Nothing : rt0
        annotation = guess_activity(rt, API.DEM_ForwardMode)

        if annotation <: DuplicatedNoNeed
            annotation = Duplicated{rt}
        end
        if $Width != 1
            if annotation <: Duplicated
                annotation = BatchDuplicated{rt, $Width}
            end
        end

        forward = callee_thunk(
            fa.val,
            Val(0),
            always_throws ? Core.Typeof(fa) : dupClosure ? $dupty : Const{FT},
            annotation,
            tt′,
            Val(API.DEM_ForwardMode),
            width,
            Val(($(ModifiedBetween...),)),
            Val(true),
            Val(false),
            FFIABI,
            readonly_args(ActivityTup),
            runtimeActivity,
            strongZero
        ) #=erriffuncwritten=#

        res = forward(fa, args...)

        if length(res) == 0
            return ReturnType(($(nnothing...),))
        end
        if annotation <: Const
            return ReturnType(($(nres...),))
        end

        $retres
    end
end

function func_runtime_generic_fwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, _, _, dfns = setup_macro_wraps(true, N, Width)
    body = body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)

    return quote
        function runtime_generic_fwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_fwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, _, _, _, dfns = setup_macro_wraps(true, N, Width, :allargs)
    return body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)
end

function body_runtime_generic_augfwd(N, Width, wrapped, primttypes, active_refs, dfns)
    nres = Vector{Symbol}(undef, Width + 1)
    fill!(nres, :origRet)
    nzeros = Vector{Expr}(undef, Width)
    fill!(nzeros, :(Ref(make_zero(origRet))))

    ElTypes = Vector{Expr}(undef, N)
    MakeTypes = Vector{Expr}(undef, N)
    Types = Vector{Symbol}(undef, N)
    MixedTypes = Vector{Expr}(undef, N)
    globalargs = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds globalargs[i] = :(args[$i].val)
        @inbounds ElTypes[i] = :(eltype($(Symbol("type_$i"))))
        @inbounds MakeTypes[i] = :($(Symbol("type_$i")) = Core.Typeof(args[$i]))
        @inbounds Types[i] = Symbol("type_$i")
        @inbounds MixedTypes[i] = :(
            $(Symbol("active_ref_$i") == MixedState) ? Ref($(Symbol("type_$i"))) :
                $(Symbol("type_$i"))
        )
    end
    globalshadows = fill(:(module_lookup_aug_shadow(gv)), Width)
    copyshadows = fill(:(module_lookup_aug_shadow(copied)), Width)

    ending = if Width == 1
        quote
            if annotation <: MixedDuplicated
                shadow_return = initShadow
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, shadow_return, tape))
            else
                shadow_return = nothing
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow, tape))
            end
        end
    else
        quote
            if annotation <: BatchMixedDuplicated
                shadow_return = (initShadow...,)
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow..., tape))
            else
                shadow_return = nothing
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow..., tape))
            end
        end
    end

    shadowretinit = if Width == 1
        :(Ref(make_zero(origRet)))
    else
        :(($(nzeros...),))
    end

    shadowretret = if Width == 1
        :(return ReturnType((origRet, shadow_return, tape)))
    else
        :(return ReturnType((origRet, shadow_return..., tape)))
    end

    dup = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated(f, df)
            else
                Duplicated(f, df)
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated(f, ($(dfns...),))
            else
                BatchDuplicated(f, ($(dfns...),))
            end
        end
    end
    dupty = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated{FT}
            else
                Duplicated{FT}
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated{FT, $Width}
            else
                BatchDuplicated{FT, $Width}
            end
        end
    end

    return quote
        f_unwrapped = f
        $(active_refs...)
        args = ($(wrapped...),)
        $(MakeTypes...)
        tt = Tuple{$(ElTypes...)}
        f = reverse_runtime_function(f, tt, Tuple{$(Types...)})
        if f isa ConstantDeepcopy
            copied = Base.deepcopy(args[1].val)
            tape = Tape{Nothing, Nothing, typeof(copied)}(nothing, nothing)
            return ReturnType((copied, $(copyshadows...), tape))
        end

        FT = Core.Typeof(f)
        dupClosure0 = if is_active_arg(ActivityTup[1])
            !guaranteed_const(FT)
        else
            false
        end


        internal_tape, origRet, initShadow, annotation = if f_unwrapped isa typeof(Core.getglobal)
            gv = Core.getglobal($(globalargs...))
            tape = Tape{Nothing, Nothing, typeof(gv)}(nothing, nothing)
            return ReturnType((gv, $(globalshadows...), tape))
        else

            rt = callee_primal_return_type(Reverse, f, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

            annotationA = if $Width != 1 && annotation0 <: Duplicated
                BatchDuplicated{rt, $Width}
            elseif $Width != 1 && annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, $Width}
            else
                annotation0
            end
            forward, adjoint = callee_runtime_thunk(
                f,
                Val(0),
                dupClosure0 ? $dupty : Const{FT},
                annotationA,
                Tuple{$(Types...)},
                Val(API.DEM_ReverseModePrimal),
                width,
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                readonly_args(ActivityTup),
                runtimeActivity,
                strongZero,
                calleeAtomicAdd,
            ) #=erriffuncwritten=#

            pass_output_seeds!()
            result = forward(dupClosure0 ? $dup : Const(f), args...)
            # A leaf without calls can have no entry wrapper.
            consume_output_seeds!()
            (result..., annotationA)
        end

        resT = typeof(origRet)
        if annotation <: Const
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType(($(nres...), tape))
        elseif annotation <: Active
            shadow_return = if Base.isconcretetype(rt)
                $shadowretinit
            else
                initShadow
            end
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            $shadowretret
        end

        $ending
    end
end

function func_runtime_generic_augfwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width)
    body = body_runtime_generic_augfwd(N, Width, wrapped, primtypes, active_refs, dfns)

    return quote
        function runtime_generic_augfwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                calleeAtomicAdd::Val{CalleeAtomicAdd},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            )::ReturnType where {ActivityTup, MB, CalleeAtomicAdd, ReturnType, RuntimeActivity, StrongZero, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_augfwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    )::ReturnType where {ActivityTup, MB, CalleeAtomicAdd, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs)
    return body_runtime_generic_augfwd(N, Width, wrapped, primtypes, active_refs, dfns)
end

function nonzero_active_data(x::T) where {T <: AbstractFloat}
    return x != zero(T)
end

nonzero_active_data(::T) where {T <: Base.RefValue} = false
nonzero_active_data(::T) where {T <: Array} = false
nonzero_active_data(::T) where {T <: Ptr} = false

function nonzero_active_data(x::T) where {T}
    if guaranteed_const(T)
        return false
    end
    if ismutable(x)
        return false
    end

    for f in fieldnames(T)
        xi = getfield(x, f)
        if nonzero_active_data(xi)
            return true
        end
    end
    return false
end

function body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primttypes,
        shadowargs,
        active_refs,
        dfns,
    )
    outs = Vector{Expr}(undef, N * Width)
    for i in 1:N
        for w in 1:Width
            expr = if Width == 1
                :(tup[$i])
            else
                :(tup[$i][$w])
            end
            shad = shadowargs[i][w]
            out = quote
                if tup[$i] === nothing
                elseif $shad isa Base.RefValue
                    if $Atomic
                        Compiler.recursive_accumulate($shad, Base.RefValue($expr), Val(true))
                    else
                        $shad[] = recursive_add($shad[], $expr)
                    end
                else
                    throw(
                        EnzymeNonScalarReturnException(
                            $shad, " tup[i]=" *
                                string(tup[$i]) *
                                " i=" *
                                string($i) *
                                " w=" *
                                string($w) *
                                " tup=" *
                                string(tup),
                        )
                    )
                end
            end
            @inbounds outs[(i - 1) * Width + w] = out
        end
    end
    shadow_ret = nothing
    if Width == 1
        shadowret = :(tape.shadow_return[])
    else
        shadowret = Vector{Expr}(undef, Width)
        for w in 1:Width
            @inbounds shadowret[w] = :(tape.shadow_return[$w][])
        end
        shadowret = :(($(shadowret...),))
    end

    ElTypes = Vector{Expr}(undef, N)
    MakeTypes = Vector{Expr}(undef, N)
    Types = Vector{Symbol}(undef, N)
    for i in 1:N
        @inbounds ElTypes[i] = :(eltype($(Symbol("type_$i"))))
        @inbounds MakeTypes[i] = :($(Symbol("type_$i")) = Core.Typeof(args[$i]))
        @inbounds Types[i] = Symbol("type_$i")
    end

    dup = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated(f, df)
            else
                Duplicated(f, df)
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated(f, ($(dfns...),))
            else
                BatchDuplicated(f, ($(dfns...),))
            end
        end
    end
    dupty = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated{FT}
            else
                Duplicated{FT}
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated{FT, $Width}
            else
                BatchDuplicated{FT, $Width}
            end
        end
    end

    return quote
        f_unwrapped = f
        if f_unwrapped isa typeof(Core.getglobal)
        else
            $(active_refs...)
            args = ($(wrapped...),)
            $(MakeTypes...)
            tt = Tuple{$(ElTypes...)}
            f = reverse_runtime_function(f, tt, Tuple{$(Types...)})
            f isa ConstantDeepcopy && return nothing

            FT = Core.Typeof(f)
            dupClosure0 = if is_active_arg(ActivityTup[1])
                !guaranteed_const(FT)
            else
                false
            end
            rt = callee_primal_return_type(Reverse, f, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

            annotation = if $Width != 1 && annotation0 <: Duplicated
                BatchDuplicated{rt, $Width}
            elseif $Width != 1 && annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, $Width}
            else
                annotation0
            end

            _, adjoint = callee_runtime_thunk(
                f,
                Val(0),
                dupClosure0 ? $dupty : Const{FT},
                annotation,
                Tuple{$(Types...)},
                Val(API.DEM_ReverseModePrimal),
                width,
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                readonly_args(ActivityTup),
                runtimeActivity,
                strongZero,
                calleeAtomicAdd,
            ) #=erriffuncwritten=#

            separate = before_callee(calleeAtomicAdd)
            growth_frame = pass_growth_frame!()
            tup =
            if annotation0 <: Active ||
                    annotation0 <: MixedDuplicated ||
                    annotation0 <: BatchMixedDuplicated
                adjoint(
                    dupClosure0 ? $dup : Const(f),
                    args...,
                    $shadowret,
                    tape.internal_tape,
                )[1]
            else
                adjoint(dupClosure0 ? $dup : Const(f), args..., tape.internal_tape)[1]
            end
            reclaim_growth_frame!(growth_frame)
            after_callee(calleeAtomicAdd, separate)

            $(outs...)
        end

        return nothing
    end
end

function func_runtime_generic_rev(N, Width, Atomic)
    _, _, primtypes, allargs, typeargs, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width)
    body =
        body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primtypes,
        batchshadowargs,
        active_refs,
        dfns,
    )

    return quote
        function runtime_generic_rev(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                calleeAtomicAdd::Val{CalleeAtomicAdd},
                atomic::Val{$Atomic},
                tape::TapeType,
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, MB, CalleeAtomicAdd, TapeType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_rev(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        atomic::Val{Atomic},
        tape::TapeType,
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, MB, CalleeAtomicAdd, RuntimeActivity, StrongZero, Width, Atomic, TapeType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs)
    return body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primtypes,
        batchshadowargs,
        active_refs,
        dfns,
    )
end

@inline concat() = ()
@inline concat(a) = a
@inline concat(a, b) = (a..., b...)
@inline concat(a, b, c...) = concat(concat(a, b), c...)

@inline iterate_unwrap_inner_fwd(x::Const) = (map(Const, x.val)...,)
@inline iterate_unwrap_inner_fwd(x::Duplicated) = (map(Duplicated, x.val, x.dval)...,)
@inline batch_dup_tuple(x, vals...) = BatchDuplicated(x, (vals...,))
@inline iterate_unwrap_inner_fwd(x::BatchDuplicated) =
    (map(batch_dup_tuple, x.val, x.dval...)...,)

@inline function iterate_unwrap_fwd(args...)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        iterate_unwrap_inner_fwd(args[i])
    end
end

@inline function iterate_unwrap_augfwd_act(args...)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        if guaranteed_const(Core.Typeof(arg))
            Const(arg)
        else
            Active(arg)
        end
    end
end

@inline function iterate_unwrap_fwd_dup(args, dargs)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        if guaranteed_const(ty)
            Const(arg)
        else
            Duplicated(arg, dargs[i])
        end
    end
end


@inline function iterate_unwrap_fwd_batchdup(::Val{Width}, args, dargs) where {Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        if guaranteed_const(ty)
            Const(arg)
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][i]
                end
            )
        end
    end
end

function push_if_not_ref(::Val{reverse}, vals, darg, ::Type{T2}) where {reverse, T2}
    if reverse
        return popfirst!(vals)
    else
        # A fresh box holds only this argument's register contributions. Mutable
        # fields keep sharing the container's shadow and accumulate in place.
        tmp = Base.RefValue{T2}(boxed_register_zero(darg))
        push!(vals, tmp)
        return tmp
    end
end

function push_if_not_ref(
        ::Val{reverse},
        vals,
        darg::Base.RefValue{T2},
        ::Type{T2},
    ) where {reverse, T2}
    return darg
end

struct PushInnerStruct{reverse, Vals}
    vals::Vals
end

@inline function (v::PushInnerStruct{reverse})(@nospecialize(arg), @nospecialize(darg)) where {reverse}
    ty = Core.Typeof(arg)
    actreg = active_reg_nothrow(ty)
    return if actreg == AnyState
        Const(arg)
    elseif actreg == ActiveState
        Active(arg)
    elseif actreg == MixedState
        darg = Base.inferencebarrier(darg)
        MixedDuplicated(
            arg,
            push_if_not_ref(Val(reverse), v.vals, darg, ty)::Base.RefValue{ty},
        )
    else
        Duplicated(arg, darg)
    end
end

@inline function iterate_unwrap_augfwd_dup(
        ::Val{reverse},
        vals,
        args,
        dargs,
    ) where {reverse}
    return map(PushInnerStruct{reverse, typeof(vals)}(vals), args, dargs)
end

@inline function iterate_unwrap_augfwd_batchdup(
        ::Val{reverse},
        vals,
        ::Val{Width},
        args,
        dargs,
    ) where {reverse, Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            BatchMixedDuplicated(
                arg,
                ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    darg = Base.inferencebarrier(dargs[j][i])
                    push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty}
                end,
            )
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][i]
                end
            )
        end
    end
end

@inline function iterate_unwrap_augfwd_mix(
        ::Val{reverse},
        vals,
        args,
        dargs0,
    ) where {reverse}
    dargs = dargs0[]
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            darg = Base.inferencebarrier(dargs[i])
            MixedDuplicated(
                arg,
                push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty},
            )
        else
            Duplicated(arg, dargs[i])
        end
    end
end

@inline function iterate_unwrap_augfwd_batchmix(
        ::Val{reverse},
        vals,
        ::Val{Width},
        args,
        dargs,
    ) where {reverse, Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            BatchMixedDuplicated(
                arg,
                ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    darg = Base.inferencebarrier(dargs[j][][i])
                    push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty}
                end,
            )
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][][i]
                end
            )
        end
    end
end

@inline function allFirst(::Val{Width}, res) where {Width}
    return ntuple(Returns(res[1]), Val(Width))
end

@inline function allSame(::Val{Width}, res) where {Width}
    return ntuple(Returns(res), Val(Width))
end

@inline function allZero(::Val{Width}, res) where {Width}
    return ntuple(Val(Width)) do i
        Base.@_inline_meta
        Ref(make_zero(res))
    end
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
function fwddiff_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{dupClosure0},
        ::Type{ReturnType},
        ::Type{FT},
        ::Type{tt′},
        f::FT,
        df::DF,
        args::Vararg{Annotation, Nargs},
    )::ReturnType where {RuntimeActivity, StrongZero, width, dupClosure0, ReturnType, FT, tt′, DF, Nargs}
    ReturnPrimal = Val(true)
    ModifiedBetween = Val(Enzyme.falses_from_args(Nargs + 1))

    dupClosure = is_active_arg(dupClosure0) && !guaranteed_const(FT)
    FA = dupClosure ? Duplicated{FT} : Const{FT}

    tt = Enzyme.vaEltypes(tt′)

    rt0 = callee_primal_return_type(Forward, f, tt)
    fa0 = if dupClosure
        if width == 1
            Duplicated(f, df)
        else
            BatchDuplicated(f, df)
        end
    else
        Const(f)
    end
    fa = forward_callee(rt0, fa0, args)
    always_throws = fa.val isa MayReturn
    rt = always_throws ? Nothing : rt0
    annotation0 = guess_activity(rt, API.DEM_ForwardMode)

    annotation = if width != 1
        if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
            BatchDuplicated{rt, width}
        else
            Const{rt}
        end
    else
        if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
            Duplicated{rt}
        else
            Const{rt}
        end
    end

    res = callee_thunk(
        fa.val,
        Val(0),
        always_throws ? Core.Typeof(fa) : FA,
        annotation,
        tt′,
        Val(API.DEM_ForwardMode),
        Val(width), #=Mode=#
        ModifiedBetween,
        ReturnPrimal,
        Val(false),
        FFIABI,
        readonly_callee(dupClosure0, Val(Nargs)),
        runtimeActivity,
        strongZero
    )(
        fa,
        args...,
    ) #=erriffuncwritten=#
    return if annotation <: Const
        ReturnType(allFirst(Val(width + 1), res))
    else
        if width == 1
            ReturnType((res[2], res[1]))
        else
            ReturnType((res[2], res[1]...))
        end
    end
end

# A splatting call `f(x...)` that runs as `Core._apply_iterate` is differentiated
# element by element: the rules above read the `i`th value of `x` as `x[i]`, for
# `i` in `1:length(x)`, and its shadow from the shadow of `x` at the same index.
# That holds for these types. Any other iterable (a `Base.Generator`, an iterator
# from `Base.Iterators`, a `Set`, a `String`) has no such index: its values are
# made by iterating it, a generator's by calling its closure, so they and their
# shadows exist only once it has been iterated.
splat_indexable(@nospecialize(T)) =
    T <: Union{Tuple, NamedTuple, AbstractArray, Core.SimpleVector}

# Such an argument is collected first, by a differentiated call of `splat_collect`
# with the argument's own activity, and the splat then reads the collected array
# and its shadow. The call is the splat's own iteration: `Core._apply_iterate`
# iterates each argument once, in order, as `collect` does, so a generator's
# closure is differentiated as the primal runs it.
#
# `collect` also serves an argument whose element type inference cannot name
# concretely. It widens its array when an element's type differs from the first's,
# as for a generator of `Float64` and `Float32` values, which it collects into a
# `Vector{AbstractFloat}`; Enzyme differentiates that copy (repair
# `boxed_array_elements`). A `Vector{Any}` filled by `push!` raised
# `IllegalTypeAnalysisException` for that generator.
splat_collect(x) = collect(x)

# The position of the primal of the `i`th splatted argument in `allargs` of the
# generated `runtime_iterate_*` methods (see `setup_macro_wraps`).
splat_primal_index(Width::Int, i::Int) = (Width - 1) + (i - 1) * (Width + 1) + 1

# The splatted arguments of a call, by position, that are collected first.
function splat_collected(N::Int, Width::Int, types)
    collected = Int[]
    for i in 1:N
        splat_indexable(types[splat_primal_index(Width, i)]) || push!(collected, i)
    end
    return collected
end

# Whether a collected argument's elements are modified between the augmented
# forward and the reverse pass: the rules cannot know who else holds an element a
# generator made (the call may return it), so each one may be.
function splat_collected_modbetween!(modbetween, collected)
    for i in collected
        modbetween[i + 1] = :(ntuple(Returns(true), Val(length($(splat_operands_var(i))))))
    end
    return modbetween
end

# The variable the `runtime_iterate_*` bodies bind the callee's operands made from
# the `i`th splatted argument to: its elements, each wrapped in its annotation.
splat_operands_var(i::Int) = Symbol("splat_operands_", i)

# The splatted arguments, by position, whose operands the augmented forward pass
# keeps on the tape for the reverse pass. The callee's adjoint takes its operands
# again, and an element passed by value, such as a `Float64` an `Active` holds, has
# no other copy: made again from the argument as the reverse pass finds it, after
# `v .= 0` following `f(v...)`, it read the overwritten values and returned a wrong
# gradient with no error. The call's `ModifiedBetween` cannot tell which arguments
# need this: it covers writes after the call, not those of the callee during it (a
# closure that captures `v`), and it is `true` for every operand of a call that any
# later write may reach. So every argument whose elements can change is
# kept: all but tuples, named tuples and `Core.SimpleVector`s. A collected argument
# is the rules' own array, which nothing else writes, so it is not kept either.
function splat_kept(N::Int, Width::Int, types, collected)
    kept = Int[]
    for i in 1:N
        i in collected && continue
        types[splat_primal_index(Width, i)] <: Union{Tuple, NamedTuple, Core.SimpleVector} && continue
        push!(kept, i)
    end
    return kept
end

# Where the tape of a `runtime_iterate_augfwd` call holds the kept operands: after
# the callee's tape, the `MixedDuplicated` shadows (`refs`) and, when any argument
# was collected, the collected arrays.
splat_kept_tape_index(collected) = isempty(collected) ? 3 : 4

# The code that binds `splat_operands_var(i)` for each splatted argument: from the
# argument (`wrapped[i]`, see `setup_macro_wraps`) or, in the reverse pass for a
# kept argument, from the tape. `refs` holds the `MixedDuplicated` shadows the
# augmented forward pass makes, in order, and the reverse pass takes them back in
# the same order; a kept argument's annotations hold their own, so in the augmented
# forward pass they go into a vector of their own, not into `refs`.
function splat_operands_exprs(N::Int, wrapped, kept; reverse::Bool, kept_index::Int = 0)
    exprs = Vector{Expr}(undef, N)
    for i in 1:N
        var = splat_operands_var(i)
        k = findfirst(==(i), kept)
        exprs[i] = if k === nothing
            :($var = $(wrapped[i]))
        elseif reverse
            :($var = tape[$kept_index][$k])
        else
            :(
                $var = let refs = Base.RefValue[]
                    $(wrapped[i])
                end
            )
        end
    end
    return exprs
end

# The callee's operands, all splatted arguments' in order (see `invoke_target_as_type`).
function splat_args_expr(N::Int)
    expanded = Vector{Expr}(undef, N)
    for i in 1:N
        expanded[i] = :($(splat_operands_var(i))...)
    end
    return :(invoke_target_as_type(f, $(expanded...)))
end

# The operands (primal, then `Width` shadows) of the `i`th splatted argument, as
# `expr` holds them.
function splat_operands(Width::Int, i::Int, expr)
    p = splat_primal_index(Width, i)
    operands = Vector{Expr}(undef, Width + 1)
    for m in 0:Width
        operands[m + 1] = :($expr[$(p + m)])
    end
    return operands
end

# Code that rebinds `allargs` so that each collected argument's primal and shadows
# are the collected array and its shadows. `sources[k]` is the expression whose
# value is the result for `collected[k]`: the primal, the `Width` shadows and, in
# Reverse, the tape of the collecting call. Returns the code and the variable each
# result is bound to.
function splat_collect_exprs(N::Int, Width::Int, collected, sources)
    exprs = Expr[]
    results = Symbol[]
    entries = Vector{Expr}(undef, (Width - 1) + N * (Width + 1))
    for j in eachindex(entries)
        entries[j] = :(allargs[$j])
    end
    for (k, i) in enumerate(collected)
        p = splat_primal_index(Width, i)
        res = Symbol("collected_", i)
        push!(exprs, :($res = $(sources[k])))
        for m in 0:Width
            entries[p + m] = :($res[$(m + 1)])
        end
        push!(results, res)
    end
    isempty(collected) || push!(exprs, :(allargs = ($(entries...),)))
    return exprs, results
end

# The collecting call of a splatted argument, in each mode: `splat_collect` with a
# constant callee (`false`) and the argument with the activity the splat gave it.
# Reverse uses the tape the augmented forward call returned, and accumulates into
# the argument's shadows what the splat accumulated into the collected array's. An
# inactive argument is collected without a derivative: the splat reads its values
# as `Const`, and its shadows are never read.
struct SplatCollectFwd{Act, RuntimeActivity, StrongZero, Width} end
struct SplatCollectAugfwd{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd} end
struct SplatCollectRev{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd, T}
    tape::T
end
@inline SplatCollectRev{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd}(
    tape::T,
) where {Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd, T} =
    SplatCollectRev{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd, T}(tape)

@inline function (::SplatCollectFwd{Act, RuntimeActivity, StrongZero, Width})(
        prim,
        shadows::Vararg{Any, Width},
    ) where {Act, RuntimeActivity, StrongZero, Width}
    if !is_active_arg(Act)
        collected = splat_collect(prim)
        return (collected, ntuple(Returns(collected), Val(Width))...)
    end
    return values(
        runtime_generic_fwd(
            Val{(false, Act)},
            Val(RuntimeActivity),
            Val(StrongZero),
            Val(Width),
            Val(AnyArray(1 + Width)),
            splat_collect,
            nothing,
            ntuple(Returns(nothing), Val(Width - 1))...,
            prim,
            shadows...,
        )
    )
end

@inline function (::SplatCollectAugfwd{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd})(
        prim,
        shadows::Vararg{Any, Width},
    ) where {Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd}
    if !is_active_arg(Act)
        collected = splat_collect(prim)
        return (collected, ntuple(Returns(collected), Val(Width))..., nothing)
    end
    return values(
        runtime_generic_augfwd(
            Val{(false, Act)},
            Val(RuntimeActivity),
            Val(StrongZero),
            Val(Width),
            Val(MB),
            Val(CalleeAtomicAdd),
            Val(AnyArray(2 + Width)),
            splat_collect,
            nothing,
            ntuple(Returns(nothing), Val(Width - 1))...,
            prim,
            shadows...,
        )
    )
end

@inline function (r::SplatCollectRev{Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd})(
        prim,
        shadows::Vararg{Any, Width},
    ) where {Act, RuntimeActivity, StrongZero, Width, MB, CalleeAtomicAdd}
    is_active_arg(Act) || return nothing
    runtime_generic_rev(
        Val{(false, Act)},
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(Width),
        Val(MB),
        Val(CalleeAtomicAdd),
        Val(false),
        r.tape,
        splat_collect,
        nothing,
        ntuple(Returns(nothing), Val(Width - 1))...,
        prim,
        shadows...,
    )
    return nothing
end

# Julia 1.12 and later accept a `Method` as the target of `invoke`. SparseArrays on
# Julia 1.14 uses this in `hcat`, `vcat` and `hvcat` for numbers. In the runtime iterate
# path, the target is a value of the abstract type `Method`. Thus the thunk for
# `RuntimeCallWrapper(invoke)` keeps a dynamic `jl_f_invoke` call, and Enzyme cannot
# differentiate it. This function replaces the `Method` with its signature type. A type
# target has a singleton type, thus inference resolves the `invoke` statically.
# The replacement occurs only if the lookup for the signature type gives the same
# `Method`. If not (for example, an overlay method), the `Method` stays.
@inline invoke_target_as_type(@nospecialize(f), args::Vararg{Any, N}) where {N} = args

@static if VERSION >= v"1.12.0-"
    @inline function invoke_target_as_type(
            ::typeof(Core.invoke),
            fa::Annotation,
            target::Annotation{Method},
            rest::Vararg{Any, N},
        ) where {N}
        m = target.val
        sig = Base.signature_type(fa.val, Base.tuple_type_tail(m.sig))
        found = ccall(:jl_gf_invoke_lookup, Any, (Any, Any, UInt), sig, nothing, Base.tls_world_age())
        if found === m
            return (fa, Const(Base.tuple_type_tail(m.sig)), rest...)
        end
        return (fa, target, rest...)
    end
end

function body_runtime_iterate_fwd(N, Width, wrapped, primtypes, active_refs; collect_exprs = Expr[])
    wrappedexexpand = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds wrappedexexpand[i] = :($(wrapped[i])...)
    end
    return quote
        $(collect_exprs...)
        $(active_refs...)
        args = invoke_target_as_type(f, $(wrappedexexpand...))
        tt′ = Enzyme.vaTypeof(args...)
        f = runtime_function(f, Enzyme.vaEltypes(tt′))
        FT = Core.Typeof(f)
        fwddiff_with_return(
            runtimeActivity,
            strongZero,
            Val($Width),
            Val(ActivityTup[1]),
            ReturnType,
            FT,
            tt′,
            f,
            df,
            args...,
        )::ReturnType
    end
end

function func_runtime_iterate_fwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(true, N, Width, nothing, true) #=iterate=#
    body = body_runtime_iterate_fwd(N, Width, wrapped, primtypes, active_refs)

    return quote
        function runtime_iterate_fwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_fwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(true, N, Width, :allargs, true) #=iterate=#
    collected = splat_collected(N, Width, allargs)
    sources = Vector{Expr}(undef, length(collected))
    for (k, i) in enumerate(collected)
        callee = SplatCollectFwd{ActivityTup[i + 1], RuntimeActivity, StrongZero, Width}()
        sources[k] = Expr(:call, callee, splat_operands(Width, i, :allargs)...)
    end
    collect_exprs, _ = splat_collect_exprs(N, Width, collected, sources)
    return body_runtime_iterate_fwd(N, Width, wrapped, primtypes, active_refs; collect_exprs)
end

@generated function primal_tuple(args::Vararg{Annotation, Nargs}) where {Nargs}
    expr = Vector{Expr}(undef, Nargs)
    for i in 1:Nargs
        @inbounds expr[i] = :(args[$i].val)
    end
    return quote
        Base.@_inline_meta
        ($(expr...),)
    end
end

@generated function shadow_tuple(
        ::Type{Ann},
        ::Val{1},
        args::Vararg{Annotation, Nargs},
    ) where {Ann, Nargs}
    expr = Vector{Expr}(undef, Nargs)
    for i in 1:Nargs
        @inbounds expr[i] = if args[i] <: Const
            :(args[$i].val)
        elseif args[i] <: Active
            :(Enzyme.make_zero(args[$i].val))
        elseif args[i] <: MixedDuplicated
            :(args[$i].dval[])
        else
            :(args[$i].dval)
        end
    end
    rval = :(($(expr...),))
    if Ann <: MixedDuplicated
        rval = :(Ref($rval))
    end
    return quote
        Base.@_inline_meta
        $rval
    end
end

@generated function shadow_tuple(
        ::Type{Ann},
        ::Val{width},
        args::Vararg{Annotation, Nargs},
    ) where {Ann, width, Nargs}
    wexpr = Vector{Expr}(undef, width)
    for w in 1:width
        expr = Vector{Expr}(undef, Nargs)
        for i in 1:Nargs
            @inbounds expr[i] = if args[i] <: Const
                :(args[$i].val)
            elseif args[i] <: Active
                :(Enzyme.make_zero(args[$i].val))
            elseif args[i] <: BatchMixedDuplicated
                :(args[$i].dval[$w][])
            else
                :(args[$i].dval[$w])
            end
        end
        rval = :(($(expr...),))
        if Ann <: BatchMixedDuplicated || Ann <: MixedDuplicated
            rval = :(Ref($rval))
        end
        @inbounds wexpr[w] = rval
    end

    return quote
        Base.@_inline_meta
        ($(wexpr...),)
    end
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
function augfwd_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        ::Val{width},
        ::Val{dupClosure0},
        ::Type{ReturnType},
        ::Val{ModifiedBetween0},
        ::Type{FT},
        ::Type{tt′},
        f::FT,
        df::DF,
        args::Vararg{Annotation, Nargs},
    )::ReturnType where {
        RuntimeActivity,
        StrongZero,
        CalleeAtomicAdd,
        width,
        dupClosure0,
        ReturnType,
        ModifiedBetween0,
        FT,
        tt′,
        DF,
        Nargs,
    }
    ReturnPrimal = Val(true)
    ModifiedBetween = Val(ModifiedBetween0)

    tt = Enzyme.vaEltypes(tt′)

    internal_tape, origRet, initShadow = if f != Base.tuple
        rt = callee_primal_return_type(Reverse, f, tt)
        annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

        annotation = if width != 1
            if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                BatchDuplicated{rt, width}
            elseif annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, width}
            elseif annotation0 <: Active
                Active{rt}
            else
                Const{rt}
            end
        else
            if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                Duplicated{rt}
            elseif annotation0 <: MixedDuplicated
                MixedDuplicated{rt}
            elseif annotation0 <: Active
                Active{rt}
            else
                Const{rt}
            end
        end

        dupClosure = is_active_arg(dupClosure0) && !guaranteed_const(FT)
        FA = dupClosure ? Duplicated{FT} : Const{FT}

        fa = if dupClosure
            if width == 1
                Duplicated(f, df)
            else
                BatchDuplicated(f, df)
            end
        else
            Const(f)
        end
        forward, adjoint = callee_runtime_thunk(
            f,
            Val(0),
            FA,
            annotation,
            tt′,
            Val(API.DEM_ReverseModePrimal),
            Val(width),
            ModifiedBetween,
            Val(true),
            Val(false),
            FFIABI,
            readonly_callee(dupClosure0, Val(Nargs)),
            runtimeActivity,
            strongZero,
            calleeAtomicAdd,
        ) #=erriffuncwritten=#
        pass_output_seeds!()
        result = forward(fa, args...)
        consume_output_seeds!()
        result
    else
        annotation0 = guess_activity(tt, API.DEM_ReverseModePrimal)
        nothing,
            primal_tuple(args...),
            annotation0 <: Active ? nothing : shadow_tuple(annotation0, Val(width), args...)
    end

    resT = typeof(origRet)

    if annotation0 <: Const
        shadow_return = nothing
        tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
            internal_tape,
            shadow_return,
        )
        return ReturnType((allSame(Val(width + 1), origRet)..., tape))
    elseif annotation0 <: Active
        shadow_return = if width == 1
            Ref(make_zero(origRet))
        else
            allZero(Val(width), origRet)
        end
        tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
            internal_tape,
            shadow_return,
        )
        if width == 1
            return ReturnType((origRet, shadow_return, tape))
        else
            return ReturnType((origRet, shadow_return..., tape))
        end
    end

    return if width == 1
        if annotation0 <: MixedDuplicated
            shadow_return = initShadow
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow, tape))
        else
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow, tape))
        end
    else
        if annotation0 <: MixedDuplicated
            shadow_return = initShadow
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow..., tape))
        else
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow..., tape))
        end
    end
end

function body_runtime_iterate_augfwd(
        N,
        Width,
        modbetween,
        wrapped,
        primtypes,
        active_refs;
        collect_exprs = Expr[],
        collect_results = Symbol[],
        kept = Int[],
    )
    operands = splat_operands_exprs(N, wrapped, kept; reverse = false)
    results = Vector{Expr}(undef, Width + 1)
    for i in 1:(Width + 1)
        results[i] = :(tmpvals[$i])
    end
    copyshadows = fill(:(module_lookup_aug_shadow(copied)), Width)
    # The reverse pass reads each collected argument's array, shadows and tape
    # (`splat_collect_exprs`) back from the third entry of the tape, and the kept
    # arguments' operands from the entry after (`splat_kept_tape_index`).
    tapetail = Any[:refs]
    isempty(collect_results) || push!(tapetail, :(($(collect_results...),)))
    if !isempty(kept)
        keptvars = Vector{Symbol}(undef, length(kept))
        for (k, i) in enumerate(kept)
            keptvars[k] = splat_operands_var(i)
        end
        push!(tapetail, :(($(keptvars...),)))
    end
    return quote
        $(collect_exprs...)
        refs = Base.RefValue[]
        $(active_refs...)
        $(operands...)
        args = $(splat_args_expr(N))
        tt′ = Enzyme.vaTypeof(args...)
        f = reverse_runtime_function(f, Enzyme.vaEltypes(tt′), tt′)
        if f isa ConstantDeepcopy
            copied = Base.deepcopy(args[1].val)
            tape = Tape{Nothing, Nothing, typeof(copied)}(nothing, nothing)
            return ReturnType((copied, $(copyshadows...), (tape, $(tapetail...))))
        end
        FT = Core.Typeof(f)
        tmpvals = augfwd_with_return(
            runtimeActivity,
            strongZero,
            calleeAtomicAdd,
            Val($Width),
            Val(ActivityTup[1]),
            ReturnType,
            Val($(Expr(:call, concat, modbetween...))),
            FT,
            tt′,
            f,
            df,
            args...,
        )::ReturnType
        ReturnType(($(results...), (tmpvals[$(Width + 2)], $(tapetail...))))
    end
end

function func_runtime_iterate_augfwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, nothing, true) #=iterate=#
    # The argument types are not known here: keep every argument's operands.
    body = body_runtime_iterate_augfwd(
        N, Width, modbetween, wrapped, primtypes, active_refs; kept = collect(1:N),
    )

    return quote
        function runtime_iterate_augfwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                calleeAtomicAdd::Val{CalleeAtomicAdd},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, MB, CalleeAtomicAdd, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_augfwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, MB, CalleeAtomicAdd, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    primargs, _, primtypes, _, _, wrapped, _, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs, true) #=iterate=#
    collected = splat_collected(N, Width, allargs)
    splat_collected_modbetween!(modbetween, collected)
    kept = splat_kept(N, Width, allargs, collected)
    sources = Vector{Expr}(undef, length(collected))
    for (k, i) in enumerate(collected)
        callee = SplatCollectAugfwd{
            ActivityTup[i + 1], RuntimeActivity, StrongZero, Width, (MB[1], MB[i + 1]), CalleeAtomicAdd,
        }()
        sources[k] = Expr(:call, callee, splat_operands(Width, i, :allargs)...)
    end
    collect_exprs, collect_results = splat_collect_exprs(N, Width, collected, sources)
    return body_runtime_iterate_augfwd(
        N,
        Width,
        modbetween,
        wrapped,
        primtypes,
        active_refs;
        collect_exprs,
        collect_results,
        kept,
    )
end

function add_into_vec!(val::Base.RefValue, expr, vec, idx_in_vec)
    val[] = recursive_add(val[], expr, identity, guaranteed_nonactive)
    return nothing
end

function add_into_vec!(val::T, expr, vec, idx_in_vec) where {T}
    if ismutable(vec)
        @inbounds vec[idx_in_vec] = recursive_add(val, expr, identity, guaranteed_nonactive)
    else
        error(
            "Enzyme Mutability Error: Cannot in place to immutable value vec[$idx_in_vec] = $val, vec=$vec",
        )
    end
    return nothing
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
@generated function rev_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        ::Val{width},
        ::Val{dupClosure0},
        ::Val{ModifiedBetween0},
        ::Val{lengths},
        ::Type{FT},
        ::Type{ttp},
        f::FT,
        df::DF,
        tape,
        shadowargs,
        args::Vararg{Annotation, Nargs},
    )::Nothing where {
        RuntimeActivity,
        StrongZero,
        CalleeAtomicAdd,
        width,
        dupClosure0,
        ModifiedBetween0,
        lengths,
        FT,
        ttp,
        DF,
        Nargs,
    }

    nontupexprs = Vector{Union{Symbol, Expr}}(undef, Nargs)
    for i in 1:Nargs
        @inbounds nontupexprs[i] = if args[i] <: Active || args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
            if width == 1
                :(tape.shadow_return[][$i])
            else
                mexprs = Vector{Expr}(undef, width)
                for w in 1:width
                    @inbounds mexprs[w] = :(tape.shadow_return[$w][][$i])
                end
                quote
                    ($(mexprs...),)
                end
            end
        else
            :nothing
        end
    end

    endexprs = Matrix{Expr}(undef, Nargs, width)
    for i in 1:Nargs
        for w in 1:width
            @inbounds endexprs[i, w] = if args[i] <: Active || args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
                expr = if args[i] <: Active || f <: typeof(Base.tuple)
                    if width == 1
                        :(tup[$i])
                    else
                        :(tup[$i][$w])
                    end
                elseif args[i] <: MixedDuplicated
                    :(args[$i].dval[])
                else  # args[i] <: BatchMixedDuplicated
                    :(args[$i].dval[$w][])
                end

                # The `Ref` the callee accumulated a `MixedDuplicated` element's shadow
                # into. The container's shadow may hold that very `Ref`: the shadow of a
                # boxed element, as in a `Vector{Any}` or in the `Core.SimpleVector`
                # Julia 1.12 and later pass in place of a splatted tuple (the optimizer's
                # `lift_apply_args!`), is a `Base.RefValue` box (`iterate_unwrap_augfwd_*`
                # passes it on, `push_if_not_ref`). Then the shadow is already in place.
                # Otherwise add the fresh box's register contributions: separate
                # splats, or two arguments from the same slot, have separate boxes.
                mixed_add = if args[i] <: Active || f <: typeof(Base.tuple)
                    quote
                        val = @inbounds vec[idx_in_vec]
                        add_into_vec!(Base.inferencebarrier(val), $expr, vec, idx_in_vec)
                    end
                else
                    dref = args[i] <: MixedDuplicated ? :(args[$i].dval) : :(args[$i].dval[$w])
                    quote
                        val = @inbounds vec[idx_in_vec]
                        if val !== $dref
                            add_into_vec!(Base.inferencebarrier(val), $expr, vec, idx_in_vec)
                        end
                    end
                end

                quote
                    idx_of_vec, idx_in_vec = $(lengths[i])
                    vec = @inbounds shadowargs[idx_of_vec][$w]
                    if vec isa Base.RefValue
                        vecld = vec[]
                        T = Core.Typeof(vecld)
                        @assert !(vecld isa Base.RefValue)
                        vec[] = recursive_index_add(T, vecld, Val(idx_in_vec), $expr)
                    elseif $(args[i] <: Active)
                        val = @inbounds vec[idx_in_vec]
                        add_into_vec!(Base.inferencebarrier(val), $expr, vec, idx_in_vec)
                    else  # args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
                        $mixed_add
                    end
                end
            else
                quote
                end
            end
        end
    end

    tgen = if FT == typeof(Base.tuple)
        :(tup = ($(nontupexprs...),))
    else
        annotation = if width != 1
            quote
                if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                    BatchDuplicated{rt, $width}
                elseif annotation0 <: MixedDuplicated
                    BatchMixedDuplicated{rt, $width}
                elseif annotation0 <: Active
                    Active{rt}
                else
                    Const{rt}
                end
            end
        else
            quote
                if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                    Duplicated{rt}
                elseif annotation0 <: MixedDuplicated
                    MixedDuplicated{rt}
                elseif annotation0 <: Active
                    Active{rt}
                else
                    Const{rt}
                end
            end
        end

        shadadj = if width == 1
            :(adjoint(fa, args..., tape.shadow_return[], tape.internal_tape)[1])
        else
            margs = Vector{Expr}(undef, width)
            for w in 1:width
                @inbounds margs[w] = :(tape.shadow_return[$w][])
            end
            :(adjoint(fa, args..., ($(margs...),), tape.internal_tape)[1])
        end

        tt = Enzyme.vaEltypes(ttp)

        quote
            ReturnPrimal = Val(true)
            ModifiedBetween = Val($ModifiedBetween0)

            dupClosure = is_active_arg($dupClosure0) && !guaranteed_const($FT)
            FA = dupClosure ? Duplicated{$FT} : Const{$FT}

            tt = $tt

            rt = callee_primal_return_type(Reverse, f, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)
            annotation = $annotation

            fa = if dupClosure
                $(width == 1 ? :Duplicated : :BatchDuplicated)(f, df)
            else
                Const(f)
            end
            forward, adjoint = callee_runtime_thunk(
                f,
                Val(0),
                FA,
                annotation,
                $ttp,
                Val(API.DEM_ReverseModePrimal),
                Val($width),
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                readonly_callee($dupClosure0, Val($Nargs)),
                runtimeActivity,
                strongZero,
                calleeAtomicAdd,
            ) #=erriffuncwritten=#

            separate = before_callee(calleeAtomicAdd)
            growth_frame = pass_growth_frame!()
            tup = if tape.shadow_return !== nothing
                $shadadj
            else
                adjoint(fa, args..., tape.internal_tape)[1]
            end
            reclaim_growth_frame!(growth_frame)
            after_callee(calleeAtomicAdd, separate)
        end
    end

    return quote
        $tgen
        $(endexprs...)
        nothing
    end
end

@generated function ntuple_pair(::Val{Len}, ::Val{i}) where {Len, i}
    mexprs = Vector{Expr}(undef, Len)
    for j in 1:Len
        @inbounds mexprs[j] = quote
            ($i, $j)
        end
    end
    return quote
        Base.@_inline_meta
        ($(mexprs...),)
    end
end

function body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        shadowargs,
        active_refs;
        collect_exprs = Expr[],
        uncollect_exprs = Expr[],
        kept = Int[],
        kept_index = 0,
    )
    shadow_ret = nothing
    if Width == 1
        shadowret = :(tape.shadow_return[])
    else
        shadowret = Expr[]
        for w in 1:Width
            push!(shadowret, :(tape.shadow_return[$w][]))
        end
        shadowret = :(($(shadowret...),))
    end

    operands = splat_operands_exprs(N, wrapped, kept; reverse = true, kept_index)
    lengths = Vector{Expr}(undef, N)
    for i in 1:N
        lengths[i] = quote
            ntuple_pair(Val(length($(splat_operands_var(i)))), Val($i))
        end
    end

    shadowsplat = Expr[]
    for s in shadowargs
        push!(shadowsplat, :(($(s...),)))
    end
    return quote
        (tape0, refs) = tape
        $(collect_exprs...)
        $(active_refs...)
        $(operands...)
        args = $(splat_args_expr(N))
        tt′ = Enzyme.vaTypeof(args...)
        f = reverse_runtime_function(f, Enzyme.vaEltypes(tt′), tt′)
        f isa ConstantDeepcopy && return nothing
        FT = Core.Typeof(f)
        rev_with_return(
            runtimeActivity,
            strongZero,
            calleeAtomicAdd,
            Val($Width),
            Val(ActivityTup[1]),
            Val($(Expr(:call, concat, modbetween...))),
            Val($(Expr(:call, concat, lengths...))),
            FT,
            tt′,
            f,
            df,
            tape0,
            ($(shadowsplat...),),
            args...,
        )
        $(uncollect_exprs...)
        return nothing
    end
end

function func_runtime_iterate_rev(N, Width)
    primargs,
        _,
        primtypes,
        allargs,
        typeargs,
        wrapped,
        batchshadowargs,
        modbetween,
        active_refs, dfns = setup_macro_wraps(false, N, Width, nothing, true; reverse = true) #=iterate=#
    # As `func_runtime_iterate_augfwd`, which keeps every argument's operands.
    body = body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        batchshadowargs,
        active_refs;
        kept = collect(1:N),
        kept_index = splat_kept_tape_index(()),
    )

    return quote
        function runtime_iterate_rev(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                calleeAtomicAdd::Val{CalleeAtomicAdd},
                tape::TapeType,
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, MB, CalleeAtomicAdd, TapeType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_rev(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        calleeAtomicAdd::Val{CalleeAtomicAdd},
        tape::TapeType,
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, MB, CalleeAtomicAdd, Width, TapeType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs, true; reverse = true) #=iterate=#
    collected = splat_collected(N, Width, allargs)
    splat_collected_modbetween!(modbetween, collected)
    kept = splat_kept(N, Width, allargs, collected)
    # The augmented forward pass collected these arguments and kept the results on
    # the tape: the splat is reversed into the collected arrays' shadows, then each
    # collecting call into the argument's own, last collected first.
    sources = Vector{Expr}(undef, length(collected))
    for k in eachindex(collected)
        sources[k] = :(tape[3][$k])
    end
    collect_exprs, collect_results = splat_collect_exprs(N, Width, collected, sources)
    isempty(collected) || pushfirst!(collect_exprs, :(uncollected = allargs))
    uncollect_exprs = Vector{Expr}(undef, length(collected))
    for k in eachindex(collected)
        i = collected[k]
        callee = SplatCollectRev{
            ActivityTup[i + 1], RuntimeActivity, StrongZero, Width, (MB[1], MB[i + 1]), CalleeAtomicAdd,
        }
        uncollect_exprs[length(collected) + 1 - k] = Expr(
            :call,
            Expr(:call, callee, :($(collect_results[k])[$(Width + 2)])),
            splat_operands(Width, i, :uncollected)...,
        )
    end
    return body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        batchshadowargs,
        active_refs;
        collect_exprs,
        uncollect_exprs,
        kept,
        kept_index = splat_kept_tape_index(collected),
    )
end

# Create specializations
if !(isdefined(Core, :GlobalMethods) || isdefined(Core, :methodtable)) # pre https://github.com/JuliaLang/julia/pull/58131
    set_fn_max_args(f) = setfield!(typeof(f).name.mt, :max_args, fieldtype(Core.MethodTable, :max_args)(512), :monotonic)
else
    set_fn_max_args(f) = setfield!(typeof(f).name, :max_args, fieldtype(Core.TypeName, :max_args)(512), :monotonic)
end
set_fn_max_args(runtime_generic_fwd)
set_fn_max_args(runtime_generic_augfwd)
set_fn_max_args(runtime_generic_rev)
set_fn_max_args(runtime_iterate_fwd)
set_fn_max_args(runtime_iterate_augfwd)
set_fn_max_args(runtime_iterate_rev)
# for (N, Width) in Iterators.product(0:30, 1:10)
#     eval(func_runtime_generic_fwd(N, Width))
#     eval(func_runtime_generic_augfwd(N, Width))
#     eval(func_runtime_generic_rev(N, Width))
#     eval(func_runtime_iterate_fwd(N, Width))
#     eval(func_runtime_iterate_augfwd(N, Width))
#     eval(func_runtime_iterate_rev(N, Width))
# end

# Whether `func` is one of the run-time rules that compile the reverse-mode derivative of a
# callee reached through dynamic dispatch.
differentiates_callee(@nospecialize(func)) =
    func === runtime_generic_augfwd || func === runtime_generic_rev ||
    func === runtime_iterate_augfwd || func === runtime_iterate_rev

# Whether `ptr` points into memory that only holds constant data: a constant
# argument passed by reference, or the object of a tracked pointer that is constant
# argument data (`constant_argument_data`), at any offset, also through the raw
# data pointers such an object holds. Activity analysis gives such memory no shadow
# of its own: the shadow of a pointer into it is the pointer itself.
function constant_argument_memory(gutils, @nospecialize(ptr::LLVM.Value), enzyme_ctx)::Bool
    while true
        ty = ptr.value_type
        if ptr isa LLVM.GetElementPtrInst
            ptr = ptr.operands[1]
        elseif ty isa LLVM.PointerType && ty.addrspace == Tracked
            constant_argument_data(gutils, ptr, enzyme_ctx) && return true
            # A slot that libEnzyme moved to the heap for the reverse pass
            # (`enzyme_fromstack`), as split mode does with `.innerparm`.
            while is_object_cast(ptr)
                ptr = ptr.operands[1]
            end
            return constant_argument_root(gutils, ptr)
        elseif ptr isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.LoadInst}
            ptr = ptr.operands[1]
        elseif called_function_name(ptr) in ("julia.gc_loaded", DATA_AT_DISTANCE)
            ptr = ptr.operands[2]
        else
            return constant_argument_root(gutils, ptr)
        end
    end
    return
end

# A constant argument passed by reference, as the function receives it or as the
# wrapper passes it on. `lower_convention` takes an argument the function receives
# by reference by value instead, copies it into a stack slot (`.innerparm`) and
# passes the slot to the function it inlines; it tags the slot `enzyme_inactive`
# when the argument is `Const`, and libEnzyme keeps the tag on the heap allocation
# that replaces the slot where the reverse pass needs it. Julia 1.10 then boxes a
# field of that argument, or the whole argument, for a dynamic call with one
# `memcpy` from the slot.
function constant_argument_root(gutils, @nospecialize(ptr::LLVM.Value))::Bool
    ptr isa LLVM.Argument && return is_constant_value(gutils, ptr)
    return is_stack_slot(ptr) && haskey(ptr.metadata, "enzyme_inactive")
end

# Julia boxes an inline immutable before a dynamic call. When the box is
# filled exclusively from a Const argument, the callee must see that argument
# as Const as well, including any abstract fields whose values contain floats.
# The payload may also be copied from inside a constant argument, such as an
# element of a tuple passed by reference: libEnzyme copies the shadow of that
# memory, which is the primal itself, into the shadow box, so a callee that saw
# the box as active would accumulate its derivatives into the constant data.
#
# If the value can have several types, Julia makes one box for each and merges them before
# the call. So `mul!(C, A, B)` does with a `Symmetric` matrix `B`: it wraps the matrix again,
# in a wrapper that depends on a `Char`.
function boxed_constant_argument(gutils, @nospecialize(box::LLVM.Value), call::LLVM.CallInst, enzyme_ctx)
    box isa LLVM.PHIInst || return boxed_constant_data(gutils, box, call, enzyme_ctx)
    for (value, _) in LLVM.incoming(box)
        is_constant_value(gutils, value) || boxed_constant_data(gutils, value, box, enzyme_ctx) || return false
    end
    return only_reads_box(box)
end

# Whether the program writes nothing into the merged boxes through `box`.
function only_reads_box(box::LLVM.PHIInst)::Bool
    addresses = LLVM.Value[box]
    while !isempty(addresses)
        address = pop!(addresses)
        for inst in address.users
            if inst isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst}
                push!(addresses, inst)
            elseif inst isa LLVM.CallInst
                fn = inst.called_operand
                address == box && !(fn isa LLVM.Function && LLVM.isintrinsic(fn)) || return false
            elseif !(inst isa LLVM.LoadInst)
                return false
            end
        end
    end
    return true
end

# Whether `inst` runs before `user`, a call in the block of `box` or the merge of `box` with others in a later block.
fills_box_before(inst::LLVM.Instruction, box::LLVM.Instruction, user::LLVM.Instruction)::Bool =
    inst.parent == box.parent && (user isa LLVM.PHIInst || comes_before(inst, user))

# Constants that lead to no memory
const PlainConstant = Union{
    LLVM.ConstantInt, LLVM.ConstantFP, LLVM.PointerNull, LLVM.ConstantAggregateZero, LLVM.UndefValue, LLVM.PoisonValue,
}

# Whether `value`, which fills a box, holds data of a `Const` argument (`true`) or nothing but plain constants (`false`).
# `nothing` if it can hold something else.
function constant_payload(gutils, @nospecialize(value::LLVM.Value), enzyme_ctx)::Union{Nothing, Bool}
    copied = false
    values = LLVM.Value[value]
    while !isempty(values)
        value = pop!(values)
        if value isa LLVM.InsertValueInst
            # Julia puts a new wrapper together from the fields of the argument.
            push!(values, value.operands[1], value.operands[2])
        elseif value isa LLVM.ExtractValueInst
            push!(values, value.operands[1])
        elseif value isa LLVM.LoadInst
            # Preprocessing may split the copy of the payload into a load and a store of each field.
            constant_argument_memory(gutils, value.operands[1], enzyme_ctx) || return nothing
            copied = true
        elseif value isa LLVM.Argument
            is_constant_value(gutils, value) || return nothing
            copied = true
        elseif !(value isa PlainConstant)
            return nothing
        end
    end
    return copied
end

function boxed_constant_data(gutils, @nospecialize(box::LLVM.Value), user::LLVM.Instruction, enzyme_ctx)
    called_function_name(box) == "julia.gc_alloc_obj" || return false
    known, T, _ = abs_typeof(box, enzyme_ctx)
    known && isconcretetype(T) && !ismutabletype(T) || return false
    (box.parent == user.parent) == (user isa LLVM.CallInst) || return false
    addresses = LLVM.Value[box]
    copied = false
    while !isempty(addresses)
        address = pop!(addresses)
        for inst in address.users
            if inst == user && address == box
                continue
            elseif inst isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst}
                inst.operands[1] == address || return false
                push!(addresses, inst)
            elseif inst isa LLVM.StoreInst && inst.operands[2] == address
                fills_box_before(inst, box, user) || return false
                payload = constant_payload(gutils, inst.operands[1], enzyme_ctx)
                payload === nothing && return false
                copied |= payload
            elseif inst isa LLVM.CallInst
                # Preprocessing may retain or re-form the full payload copy.
                pair = boxed_payload_copy(inst)
                pair === nothing && return false
                dst, src = pair
                dst == box && constant_argument_memory(gutils, src, enzyme_ctx) || return false
                fills_box_before(inst, box, user) || return false
                copied = true
            else
                return false
            end
        end
    end
    return copied
end

function generic_setup(
        orig,
        func,
        ReturnType,
        gutils,
        start,
        B::LLVM.IRBuilder,
        lookup,
        enzyme_ctx::EnzymeContext;
        sret = nothing,
        tape = nothing,
        firstconst = false,
        endcast = true,
        firstconst_after_tape = true,
        runtime_activity = true,
        strong_zero = true,
        # The value of a constant function to call, in place of an argument of `orig`.
        callee = nothing,
        # The index of the last argument of `orig` to pass.
        stop = lastindex(orig.arguments),
        # The world to call `func` in, a `UInt` object, if not the current one.
        world = nothing,
    )
    width = get_width(gutils)
    mode = get_mode(gutils)
    ops = @view orig.arguments[(start + firstconst):stop]
    ops_count = length(ops)

    T_int8 = LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    ActivityList = LLVM.Value[]

    @assert ops_count != 0
    fill_val = unsafe_to_llvm(B, nothing)

    vals = LLVM.Value[]

    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    if firstconst && !firstconst_after_tape
        val = new_from_original(gutils, orig.operands[start])
        if lookup
            val = lookup_value(gutils, val, B)
        end
        push!(vals, val)
    end

    # Operands holding data the readonly check left to the method this call reaches.
    readonly = readonly_operands(orig)
    # Those that lead to a `Const` argument that may be read after this call.
    later = read_later_operands(orig)

    if callee !== nothing
        push!(ActivityList, unsafe_to_llvm(B, false))
        push!(vals, callee)
        for _ in 1:width
            push!(vals, fill_val)
        end
    end

    for (i, op) in enumerate(ops)
        val = new_from_original(gutils, op)
        if lookup
            val = lookup_value(gutils, val, B)
        end

        push!(vals, val)

        inverted = nothing
        active = !is_constant_value(gutils, op) && !boxed_constant_argument(gutils, op, orig, enzyme_ctx)
        checked = (i + firstconst) in readonly

        if !active
            push!(ActivityList, activity_value(B, false, checked, read_later_places(later, i + firstconst)))
        else
            inverted = invert_pointer(gutils, op, B)
            if lookup
                inverted = lookup_value(gutils, inverted, B)
            end
            activity = activity_value(B, true, checked)
            # The method checks its stores into what comes from an error that the program caught, as nothing tells
            # whether that has a derivative (`mark_caught_error_stores!`).
            caught = caught_operand_share(orig, i + firstconst)
            if caught !== nothing
                share = new_from_original(gutils, caught)
                lookup && (share = lookup_value(gutils, share, B))
                noted = activity_value(B, true, checked, read_later_places(later, i + firstconst))
                partly = get_runtime_activity(gutils) ? noted : activity_value(B, true, checked, PARTLY_CAUGHT)
                some = icmp!(B, LLVM.IntPredicate.NE, share, LLVM.ConstantInt(share.value_type, NO_CAUGHT_DATA))
                only = icmp!(B, LLVM.IntPredicate.EQ, share, LLVM.ConstantInt(share.value_type, ONLY_CAUGHT_DATA))
                activity = select!(B, only, noted, select!(B, some, partly, activity))
            end
            if get_runtime_activity(gutils)
                inv_0 = if width == 1
                    inverted
                else
                    extract_value!(B, inverted, 0)
                end
                activity = select!(
                    B,
                    icmp!(B, LLVM.IntPredicate.NE, val, inv_0),
                    activity,
                    activity_value(B, false, checked, read_later_places(later, i + firstconst)),
                )
            end
            push!(ActivityList, activity)
        end

        for w in 1:width
            ev = fill_val
            if inverted !== nothing
                if width == 1
                    ev = inverted
                else
                    ev = extract_value!(B, inverted, w - 1)
                end
            end

            push!(vals, ev)
        end
    end
    @assert length(ActivityList) == ops_count + (callee !== nothing)

    if tape !== nothing
        if tape isa Vector
            for t in reverse(tape)
                pushfirst!(vals, t)
            end
        else
            pushfirst!(vals, tape)
        end
    else
        pushfirst!(vals, unsafe_to_llvm(B, Val(ReturnType)))
    end

    if firstconst && firstconst_after_tape
        val = new_from_original(gutils, orig.operands[start])
        if lookup
            val = lookup_value(gutils, val, B)
        end
        pushfirst!(vals, val)
    end

    if mode != API.DEM_ForwardMode
        uncacheable = get_uncacheable(gutils, orig)
        sret = false
        returnRoots = false

        ModifiedBetween = Bool[]
        if callee !== nothing
            push!(ModifiedBetween, false)
        end

        for idx in 1:(ops_count + firstconst)
            push!(ModifiedBetween, uncacheable[(start - 1) + idx] != 0)
        end
        if func === runtime_generic_rev || func === runtime_iterate_rev
            require_growth_frame!(LLVM.parent(LLVM.parent(B.insert_block)); dynamic = true)
        end
        if func == runtime_generic_rev
            pushfirst!(vals, unsafe_to_llvm(B, Val(get_atomic_add(gutils))))
        end
        if differentiates_callee(func)
            # The callee runs within this derivative: its own is compiled with the
            # `AtomicAdd` setting this compilation hands on (see `atomic_add_for`), not
            # with what `get_atomic_add` resolved it to here.
            pushfirst!(vals, unsafe_to_llvm(B, Val(enzyme_ctx.callee_atomic_add)))
        end
        pushfirst!(vals, unsafe_to_llvm(B, Val((ModifiedBetween...,))))
    end

    pushfirst!(vals, unsafe_to_llvm(B, Val(Int(width))))
    if strong_zero
        pushfirst!(vals, unsafe_to_llvm(B, Val(get_strong_zero(gutils))))
    end
    if runtime_activity
        pushfirst!(vals, unsafe_to_llvm(B, Val(get_runtime_activity(gutils))))
    end
    etup0 = emit_tuple!(B, ActivityList, enzyme_ctx)
    etup = emit_apply_type!(B, Base.Val, LLVM.Value[etup0], enzyme_ctx)
    if isa(etup, LLVM.Instruction)
        @assert length(collect(etup0.uses)) == 1
    end
    pushfirst!(vals, etup)

    pushfirst!(vals, unsafe_to_llvm(B, func))

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    for v in vals
        if v.value_type != T_prjlvalue
            if v.value_type isa LLVM.PointerType && v.value_type.addrspace == Tracked
                continue
            end
            throw(AssertionError("Illegal generic_setup, expected all arguments to by jlvaluet, found $(string(v)), within $(vals), orig=$(string(orig))"))
        end
    end

    cal = if world === nothing
        emit_apply_generic!(B, vals)
    else
        called = emit_call_in_world!(B, world, vals)
        called.metadata[RUNTIME_RULE_MD] = MDNode(LLVM.Metadata[MDString(String(nameof(func)))])
        called
    end

    debug_from_orig!(gutils, cal, orig)

    if tape === nothing && endcast
        llty = convert(LLVMType, ReturnType)
        cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
        cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
    end

    return cal
end

function common_generic_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)

    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

@register_fwd function generic_fwd(B, orig, gutils, normalR, shadowR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37
    common_generic_fwd(1, B, orig, gutils, normalR, shadowR)
end

function common_generic_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    record_unknown_result!(orig, gutils)

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    unsafe_store!(tapeR, tape.ref)

    if normalR != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

@register_aug function generic_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20

    if conv != 37
        emit_error(B, orig, "Unexpected calling conv, got $conv, for $(string(orig))")

        if !is_constant_value(gutils, orig)
            width = get_width(gutils)
            unsafe_store!(
                shadowR,
                UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))).ref,
            )
        end
        return false
    end

    common_generic_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

function common_generic_rev(offset, B, orig, gutils, tape)::Cvoid
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    @assert tape !== C_NULL
    width = get_width(gutils)
    generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset, B, true, enzyme_ctx; tape) #=start=#
    return nothing
end

@register_rev function generic_rev(B, orig, gutils, tape)::Cvoid
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20

    if conv != 37
        emit_error(B, orig, "Unexpected calling conv, got $conv, for $(string(orig))")
        return nothing
    end

    common_generic_rev(1, B, orig, gutils, tape)
    return nothing
end

# The world Enzyme was loaded in. Its own methods, such as `runtime_generic_fwd`, exist from there on.
const LOADED_WORLD = Ref{UInt}(0)

# The world in which `Base.invoke_in_world(world, f, args...)` calls `f` now.
function world_of_call(@nospecialize(world))::UInt
    called = min(world::UInt, Base.get_world_counter())
    called < LOADED_WORLD[] && throw(EnzymeWorldAgeError(called, LOADED_WORLD[]))
    return called
end

# The world in which `orig` calls its function, as a `UInt` object. `world` is the operand of
# `orig` that names it, or `nothing` if `orig` calls the function in the newest world.
#
# The rules for these calls find the method of the function, infer it and compile its derivative
# in the world they run in. So they have to run in the world of the call, not in the one of the
# caller, which may be older: the function may be redefined there, or not exist yet.
function emit_world_of_call!(B::LLVM.IRBuilder, gutils, @nospecialize(world::Union{Nothing, LLVM.Value}))::LLVM.Value
    world === nothing && return emit_newest_world!(B)
    return emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, world_of_call), new_from_original(gutils, world)])
end

function common_apply_latest_fwd(offset, B, orig, gutils, normalR, shadowR; world = nothing)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    mod = orig.parent.parent.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx;
        world = emit_world_of_call!(B, gutils, world),
    ) #=start=#

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_apply_latest_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR; world = nothing)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    record_unknown_result!(orig, gutils)

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))
    world = emit_world_of_call!(B, gutils, world)
    # sret = generic_setup(orig, runtime_apply_latest_augfwd, AnyArray(2+Int(width)), gutils, #=start=#offset+1, ctx, B, false)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx;
        world,
    ) #=start=#

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    # The reverse pass runs in the same world, so that it differentiates the method called here,
    # also if the function has been redefined in the meantime.
    pair = LLVM.UndefValue(LLVM.ArrayType(T_prjlvalue, 2))
    pair = insert_value!(B, pair, world, 0)
    pair = insert_value!(B, pair, tape, 1)
    unsafe_store!(tapeR, pair.ref)

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

function common_apply_latest_rev(offset, B, orig, gutils, tape)::Cvoid
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end
    if !is_constant_value(gutils, orig) || !is_constant_inst(gutils, orig)
        width = get_width(gutils)
        world = extract_value!(B, tape, 0)
        tape = extract_value!(B, tape, 1)
        generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset + 1, B, true, enzyme_ctx; tape, world) #=start=#
    end

    return nothing
end

@register_fwd function apply_latest_fwd(B, orig, gutils, normalR, shadowR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function apply_latest_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function apply_latest_rev(B, orig, gutils, tape)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_rev(1, B, orig, gutils, tape)
    return nothing
end

# `invoke_in_world(world, f, args...)` (`_call_in_world` before Julia 1.12) is
# `_call_latest` with the world in front.
@register_fwd function invoke_in_world_fwd(B, orig, gutils, normalR, shadowR)
    @assert orig.callconv == 37
    return common_apply_latest_fwd(2, B, orig, gutils, normalR, shadowR; world = orig.operands[2])
end

@register_aug function invoke_in_world_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    @assert orig.callconv == 37
    return common_apply_latest_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR; world = orig.operands[2])
end

@register_rev function invoke_in_world_rev(B, orig, gutils, tape)
    @assert orig.callconv == 37
    common_apply_latest_rev(2, B, orig, gutils, tape)
    return nothing
end

function common_apply_iterate_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    v, isiter = absint(orig.operands[offset + 1], enzyme_ctx)
    isiter = unbind(isiter)
    v2, istup = absint(orig.operands[offset + 2], enzyme_ctx)
    istup = unbind(istup)

    width = get_width(gutils)

    if v &&
            v2 &&
            isiter == Base.iterate &&
            istup == Base.tuple &&
            length(orig.operands) >= offset + 4
        origops = orig.arguments
        shadowins =
            [invert_pointer(gutils, origops[i], B) for i in (offset + 3):length(origops)]
        shadowres = if width == 1
            newops = LLVM.Value[]
            newvals = API.CValueType[]
            for (i, v) in enumerate(origops)
                if i >= offset + 3
                    shadowin2 = shadowins[i - offset - 3 + 1]
                    push!(newops, shadowin2)
                    push!(newvals, API.VT_Shadow)
                else
                    push!(newops, new_from_original(gutils, v))
                    push!(newvals, API.VT_Primal)
                end
            end
            cal = call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                newops,
                newvals,
                false,
            ) #=lookup=#
            cal.callconv = orig.callconv
            cal
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for j in 1:width
                newops = LLVM.Value[]
                newvals = API.CValueType[]
                for (i, v) in enumerate(origops)
                    if i >= offset + 3
                        shadowin2 = extract_value!(B, shadowins[i - offset - 3 + 1], j - 1)
                        push!(newops, shadowin2)
                        push!(newvals, API.VT_Shadow)
                    else
                        push!(newops, new_from_original(gutils, v))
                        push!(newvals, API.VT_Primal)
                    end
                end
                cal = call_samefunc_with_inverted_bundles!(
                    B,
                    gutils,
                    orig,
                    newops,
                    newvals,
                    false,
                ) #=lookup=#
                cal.callconv = orig.callconv
                shadow = insert_value!(B, shadow, cal, j - 1)
            end
            shadow
        end

        unsafe_store!(shadowR, shadowres.ref)
        return false
    end

    if v && isiter == Base.iterate
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

        sret = generic_setup(
            orig,
            runtime_iterate_fwd,
            AnyArray(1 + Int(width)),
            gutils,
            offset + 2,
            B,
            false,
            enzyme_ctx,
        ) #=start=#
        AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
        if unsafe_load(shadowR) != C_NULL
            if width == 1
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(1)],
                )
                shadow = LLVM.load!(B, T_prjlvalue, gep)
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
                shadow = LLVM.UndefValue(ST)
                for i in 1:width
                    gep = LLVM.inbounds_gep!(
                        B,
                        AT,
                        sret,
                        [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                    )
                    ld = LLVM.load!(B, T_prjlvalue, gep)
                    shadow = insert_value!(B, shadow, ld, i - 1)
                end
            end
            unsafe_store!(shadowR, shadow.ref)
        end

        if unsafe_load(normalR) != C_NULL
            normal = LLVM.load!(
                B,
                T_prjlvalue,
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
            )
            unsafe_store!(normalR, normal.ref)
        else
            # Delete the primal code
            ni = new_from_original(gutils, orig)
            erase_with_placeholder(gutils, ni, orig)
        end
        return false
    end

    emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_f__apply_iterate " *
            string((v, v2, isiter, istup, length(orig.operands), offset + 4)),
    )

    return false
end

function common_apply_iterate_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    record_unknown_result!(orig, gutils)

    v, isiter = absint(orig.operands[offset + 1], enzyme_ctx)
    v2, istup = absint(orig.operands[offset + 2], enzyme_ctx)
    isiter = unbind(isiter)
    istup = unbind(istup)

    width = get_width(gutils)

    if v && isiter == Base.iterate
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

        sret = generic_setup(
            orig,
            runtime_iterate_augfwd,
            AnyArray(2 + Int(width)),
            gutils,
            offset + 2,
            B,
            false,
            enzyme_ctx,
        ) #=start=#
        AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

        if unsafe_load(shadowR) != C_NULL
            if width == 1
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(1)],
                )
                shadow = LLVM.load!(B, T_prjlvalue, gep)
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
                shadow = LLVM.UndefValue(ST)
                for i in 1:width
                    gep = LLVM.inbounds_gep!(
                        B,
                        AT,
                        sret,
                        [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                    )
                    ld = LLVM.load!(B, T_prjlvalue, gep)
                    shadow = insert_value!(B, shadow, ld, i - 1)
                end
            end
            unsafe_store!(shadowR, shadow.ref)
        end

        tape = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(
                B,
                AT,
                sret,
                [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)],
            ),
        )
        unsafe_store!(tapeR, tape.ref)

        if normalR != C_NULL
            normal = LLVM.load!(
                B,
                T_prjlvalue,
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
            )
            unsafe_store!(normalR, normal.ref)
        else
            # Delete the primal code
            ni = new_from_original(gutils, orig)
            erase_with_placeholder(gutils, ni, orig)
        end
        return false
        return false
    end

    emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_f__apply_iterate " *
            string((v, v2, isiter, istup, length(orig.operands), offset + 4)),
    )

    unsafe_store!(
        shadowR,
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))).ref,
    )
    return false
end

function common_apply_iterate_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    @assert tape !== C_NULL
    width = get_width(gutils)
    generic_setup(orig, runtime_iterate_rev, Nothing, gutils, offset + 2, B, true, enzyme_ctx; tape) #=start=#
    return nothing
end

@register_fwd function apply_iterate_fwd(B, orig, gutils, normalR, shadowR)
    common_apply_iterate_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function apply_iterate_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_apply_iterate_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function apply_iterate_rev(B, orig, gutils, tape)
    common_apply_iterate_rev(1, B, orig, gutils, tape)
    return nothing
end

function common_invoke_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_invoke_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    record_unknown_result!(orig, gutils)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    conv = orig.callconv

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    unsafe_store!(tapeR, tape.ref)

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_invoke_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    width = get_width(gutils)
    generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset + 1, B, true, enzyme_ctx; tape) #=start=#

    return nothing
end

@register_fwd function invoke_fwd(B, orig, gutils, normalR, shadowR)
    common_invoke_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function invoke_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_invoke_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function invoke_rev(B, orig, gutils, tape)
    common_invoke_rev(1, B, orig, gutils, tape)
    return nothing
end
