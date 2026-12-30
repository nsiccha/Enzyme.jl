# Note all of these forward mode definitions do not support runtime activity as
# they do not keep the primal if shadow(x.y) == primal(x.y)
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Duplicated,
    )
    return deepcopy(x.dval)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    return ntuple(Val(N)) do _
        deepcopy(x.dval)
    end
end

# Deepcopy preserving the primal if runtime inactive
@inline function deepcopy_rtact(
        copied::RT,
        primal::RT,
        seen::Union{IdDict, Nothing},
        shadow::RT,
    )::RT where {RT}
    rt = Enzyme.Compiler.active_reg_nothrow(RT)
    return if rt == Enzyme.Compiler.ActiveState || rt == Enzyme.Compiler.AnyState
        if seen === nothing
            return Base.deepcopy(shadow)
        else
            return Base.deepcopy_internal(shadow, seen)
        end
    else
        if seen !== nothing && haskey(seen, shadow)
            return seen[shadow]
        end
        if primal === shadow
            if seen !== nothing
                seen[shadow] = copied
            end
            return copied
        end

        if RT <: Array
            newa = similar(primal, size(shadow))
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = newa
            for i in eachindex(shadow)
                @inbounds newa[i] = deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
            return newa
        elseif RT <: Tuple
            return ntuple(Val(length(shadow))) do i
                deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
        end

        nf = nfields(shadow)
        if nf == 0 || isbitstype(RT)
            return shadow
        end

        if ismutabletype(RT)
            new_shadow = ccall(:jl_new_struct_uninit, Any, (Any,), RT)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), new_shadow, i - 1, xi)
                    end
                end
            end
            return new_shadow
        else
            flds = Vector{Any}(undef, nf)
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        flds[i] = xi
                    else
                        nf = i - 1
                        break
                    end
                else
                    nf = i - 1
                    break
                end
            end
            new_shadow = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds, nf)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            return new_shadow
        end
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:Duplicated},
        x::Duplicated,
    )
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(primal, deepcopy_rtact(primal, x.val, nothing, x.dval))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:BatchDuplicated},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(
        primal, ntuple(Val(N)) do i
            deepcopy_rtact(primal, x.val, nothing, x.dval[i])
        end
    )
end

# A `Const` argument carries no shadow, but a `Duplicated` result may still be
# requested (e.g. via runtime-activity widening), so deepcopy the primal and
# pair it with a freshly zeroed shadow.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Const,
    )
    return Enzyme.make_zero(func.val(x.val))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::Const,
    )
    primal = func.val(x.val)
    return ntuple(Val(EnzymeRules.width(config))) do _
        Enzyme.make_zero(primal)
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:Duplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return Duplicated(primal, Enzyme.make_zero(primal))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return BatchDuplicated(
        primal, ntuple(Val(EnzymeRules.width(config))) do _
            Enzyme.make_zero(primal)
        end
    )
end

# Whether a value of type `T` holds differentiable numbers directly, alone (a `Float64`,
# a tuple of floats) or beside mutable data (a tuple of an array and a float). Such
# numbers are immutable, so their derivative cannot accumulate in the value itself.
@inline function deepcopy_holds_numbers(::Type{T}) where {T}
    state = Enzyme.Compiler.active_reg_nothrow(T)
    return state == Enzyme.Compiler.ActiveState || state == Enzyme.Compiler.MixedState
end

# The shadow of a deep copy `source`, whose declared type is `Declared`. Where that
# type is abstract the copy is passed boxed, and the shadow of a boxed value that holds
# differentiable numbers directly is a `Ref` box of the value's type: the derivative
# of those numbers accumulates in the box. That is also the shadow such an argument
# arrives with.
@inline function deepcopy_shadow(::Type{Declared}, source, copy_if_inactive) where {Declared}
    shadow = Enzyme.make_zero(source, copy_if_inactive)
    if !isconcretetype(Declared) && deepcopy_holds_numbers(typeof(source))
        return Ref(shadow)
    end
    return shadow
end

# One shadow per batch lane.
struct DeepcopyShadow{Declared, S, C}
    source::S
    copy_if_inactive::C
end
@inline (lane::DeepcopyShadow{Declared})(::Int) where {Declared} =
    deepcopy_shadow(Declared, lane.source, lane.copy_if_inactive)

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        x::Annotation{Ty},
    ) where {RT, Ty}
    primal = if EnzymeRules.needs_primal(config)
        func.val(x.val)
    else
        nothing
    end

    source = if EnzymeRules.needs_primal(config)
        primal
    else
        x.val
    end

    shadow = if EnzymeRules.needs_shadow(config)
        @assert !(x isa Active)
        copy_if_inactive = Val(!EnzymeRules.needs_primal(config))
        if EnzymeRules.width(config) == 1
            deepcopy_shadow(eltype(RT), source, copy_if_inactive)
        else
            ntuple(
                DeepcopyShadow{eltype(RT), typeof(source), typeof(copy_if_inactive)}(source, copy_if_inactive),
                Val(EnzymeRules.width(config)),
            )
        end
    else
        nothing
    end

    return EnzymeRules.augmented_rule_return_type(config, RT)(primal, shadow, shadow)
end


# What `deepcopy` copies element by element. Julia 1.11 and later have the tables of dictionaries in a `Memory`.
@static if VERSION < v"1.11-"
    const PlainMemory = Array
else
    const PlainMemory = Union{Array, Memory}
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: PlainMemory, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    if rtact && into === primal
        return (into, from)
    end
    if !haskey(seen, into)
        seen[into] = (into, from)
        for i in eachindex(from)
            isdefinto = isassigned(into, i)
            isdeffrom = isassigned(from, i)
            if isdefinto && isdeffrom
                tup = accumulate_into(into[i], seen, from[i], primal[i], Val(rtact))
                @inbounds into[i] = tup[1]
                @inbounds from[i] = tup[2]
            elseif !isdefinto && !isdeffrom
                continue
            else
                throw(AssertionError("Unimplemented accumulate_into for array elements at index $i of type $RT"))
            end
        end
    end
    return seen[into]
end

# Equal entries can be at different places in the tables of a dictionary and of its deep copy, so find each value by its
# key. A key has no derivative: the shadow has the keys of the dictionary itself.
@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: Union{Dict, IdDict}, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    if rtact && into === primal
        return (into, from)
    end
    if !haskey(seen, into)
        seen[into] = (into, from)
        for (k, added) in from
            if !haskey(primal, k) || !haskey(into, k)
                # The program put this entry into the copy later. Its derivative goes to what was put there.
                is_same_key(from, deepcopy(k), k) && continue
                throw(AssertionError("Unimplemented accumulate_into for a key of type $(typeof(k)) that differs from its deep copy, in $RT"))
            end
            tup = accumulate_into(into[k], seen, added, primal[k], Val(rtact))
            replace_value!(into, k, tup[1])
            replace_value!(from, k, tup[2])
        end
    end
    return seen[into]
end

is_same_key(::Dict, @nospecialize(a), @nospecialize(b))::Bool = isequal(a, b)
is_same_key(::IdDict, @nospecialize(a), @nospecialize(b))::Bool = a === b

# Set the value of a key that the dictionary has. This leaves the key itself and the places of all entries.
@inline function replace_value!(d::Dict, @nospecialize(k), @nospecialize(v))
    d.vals[Base.ht_keyindex(d, k)] = v
    return nothing
end
@inline function replace_value!(d::IdDict, @nospecialize(k), @nospecialize(v))
    # `setindex!` can move the entries after many deletions.
    ccall(:jl_eqtable_put, Any, (Any, Any, Any, Ptr{Cint}), d.ht, k, v, Ref{Cint}(0))
    return nothing
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: AbstractFloat, rtact}
    return (into + from, RT(0))
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
    )::Tuple{RT, RT} where {RT <: Tuple, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    res = ntuple(Val(length(into))) do i
        Base.@_inline_meta
        @inline accumulate_into(into[i], seen, from[i], primal[i], Val(rtact))
    end
    new_into = map(first, res)
    new_from = map(Base.Fix2(Base.getindex, 2), res)
    return (new_into, new_from)
end

@inline function accumulate_into(into::RT, seen::IdDict, from::RT, primal::RT, ::Val{rtact})::Tuple{RT, RT} where {RT, rtact}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    # With runtime activity, a shadow that is its primal marks an inactive value. An immutable value
    # has no identity: a zero shadow of a value that is zero itself is active.
    if rtact && ismutable(into) && into === primal
        return (into, from)
    end
    if ismutable(into)
        if !haskey(seen, into)
            seen[into] = (into, from)
            nf = fieldcount(RT)
            for i in 1:nf
                isdeffrom = isdefined(from, i)
                isdefinto = isdefined(into, i)
                if isdeffrom && isdefinto
                    xi_into = getfield(into, i)
                    xi_from = getfield(from, i)
                    xi_primal = getfield(primal, i)
                    tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val(rtact))
                    if Enzyme.Compiler.is_const_field(RT, i)
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), into, i - 1, tup[1])
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), from, i - 1, tup[2])
                    else
                        setfield!(into, i, tup[1])
                        setfield!(from, i, tup[2])
                    end
                elseif !isdeffrom && !isdefinto
                    continue
                else
                    throw(AssertionError("Unimplemented accumulate_into for type $RT"))
                end
            end
        end
        return seen[into]
    else
        nf = fieldcount(RT)
        flds_into = Vector{Any}(undef, nf)
        flds_from = Vector{Any}(undef, nf)
        nf_def = nf
        for i in 1:nf
            isdeffrom = isdefined(from, i)
            isdefinto = isdefined(into, i)
            if isdeffrom && isdefinto
                xi_into = getfield(into, i)
                xi_from = getfield(from, i)
                xi_primal = getfield(primal, i)
                tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val(rtact))
                flds_into[i] = tup[1]
                flds_from[i] = tup[2]
            elseif !isdeffrom && !isdefinto
                nf_def = i - 1
                break
            else
                throw(AssertionError("Unimplemented accumulate_into for type $RT"))
            end
        end
        new_into = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_into, nf_def)::RT
        new_from = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_from, nf_def)::RT
        return (new_into, new_from)
    end
end


# Add the derivative `from` of a deep copy to the shadow `into` of the copied value
# `primal`, and clear it.
@inline function accumulate_copy!(into::RT, from::RT, primal::RT, rtact::Val) where {RT}
    accumulate_into(into, IdDict(), from, primal, rtact)
    ismutabletype(RT) || move_untyped_numbers!(into, from, primal, rtact)
    return nothing
end

# Add the numbers in fields without a concrete type of the immutable shadow `from` to those of `into`,
# and clear them. Such a field cannot take another object, so change the number in its object, as the
# derivative of a read does. Two fields can share an object, so take one number after the other. An
# inactive value shares its objects with the primal, which must keep its numbers.
function move_untyped_numbers!(into::RT, from::RT, primal::RT, ::Val{rtact}) where {RT, rtact}
    (isbitstype(RT) || Compiler.guaranteed_const(RT)) && return nothing
    for i in 1:fieldcount(RT)
        isdefined(into, i) || break
        x = getfield(primal, i)
        if ismutable(x) || Compiler.guaranteed_const(Core.Typeof(x))
            continue
        elseif !isbits(x)
            move_untyped_numbers!(getfield(into, i), getfield(from, i), x, Val(rtact))
        elseif Compiler.make_zero_boxes(fieldtype(RT, i))
            object = untyped_number(into, i)
            inactive = rtact && object == untyped_number(primal, i)
            GC.@preserve into from move_number!(object, untyped_number(from, i), x, inactive)
        end
    end
    return nothing
end
@inline untyped_number(@nospecialize(obj), i::Int) = ccall(:jl_get_nth_field, Ptr{Cvoid}, (Any, Csize_t), obj, i - 1)
@noinline function move_number!(object::Ptr{Cvoid}, copied::Ptr{Cvoid}, primal::T, inactive::Bool) where {T}
    into, from = Ptr{T}(object), Ptr{T}(copied)
    res = accumulate_into(unsafe_load(into), IdDict(), unsafe_load(from), primal, Val(false))
    inactive || unsafe_store!(into, res[1])
    unsafe_store!(from, res[2])
    return nothing
end

# A boxed value that holds differentiable numbers directly: both shadows are `Ref`
# boxes of its type (see `deepcopy_shadow`), and the numbers are replaced in the boxes.
@inline function accumulate_copy!(
        into::Base.RefValue{RT},
        from::Base.RefValue{RT},
        primal::RT,
        rtact::Val,
    ) where {RT}
    res = accumulate_into(into[], IdDict(), from[], primal, rtact)
    into[] = res[1]
    from[] = res[2]
    return nothing
end

# With runtime activity, a shadow that is its primal marks an inactive argument: it
# has no shadow box, and the copy's derivative goes nowhere.
@inline function accumulate_copy!(
        into::RT,
        from::Base.RefValue{RT},
        primal::RT,
        rtact::Val{true},
    ) where {RT}
    @assert into === primal
    return nothing
end

# A value that holds differentiable numbers directly, copied by a rule compiled for its
# own type: the argument's shadow is a `Ref` box, and the copy's derivative `from` is a
# value of that type, with the derivatives of the copy's numbers in place (the
# `dret::Active` reverse methods below). Its mutable data accumulates in place, and
# its numbers are replaced in the box. This is not a method of `accumulate_copy!`: the
# shadow a rule returned holds no derivative of its numbers, and passing that one must
# stay an error.
@inline function accumulate_mixed_copy!(
        into::Base.RefValue{RT},
        from::RT,
        primal::RT,
        rtact::Val,
    ) where {RT}
    into[] = accumulate_into(into[], IdDict(), from, primal, rtact)[1]
    return nothing
end

@inline zero_active_derivative(x, ::Val{1}) = Enzyme.make_zero(x)
@inline zero_active_derivative(x, ::Val{W}) where {W} = ntuple(Returns(Enzyme.make_zero(x)), Val(W))

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        shadow,
        x::Annotation{Ty},
    ) where {RT, Ty}
    if x isa Active
        # The copy of this number is not differentiated (an `Active` copy takes the
        # method below), so nothing flows back through it. Julia 1.10 compiles a copy
        # of a bits value to a function that returns its argument, and a caller then
        # reads the argument in place of the copy.
        @assert !EnzymeRules.needs_shadow(config)
        return (zero_active_derivative(x.val, Val(EnzymeRules.width(config))),)
    end
    # A `Const` argument has no shadow. The copy got a zero shadow of its own, and the
    # derivative accumulated there is not that of anything differentiated.
    if EnzymeRules.needs_shadow(config) && !(x isa Const)
        rtact = Val(EnzymeRules.runtime_activity(config))
        if EnzymeRules.width(config) == 1
            accumulate_copy!(x.dval, shadow, x.val, rtact)
        else
            for i in 1:EnzymeRules.width(config)
                accumulate_copy!(x.dval[i], shadow[i], x.val, rtact)
            end
        end
    end

    return (nothing,)
end

# The copy of an active value.
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::Active,
        shadow,
        x::Active,
    )
    return (dret.val,)
end

# The copy of a value that holds numbers beside references, made by a rule compiled for
# the value's own type. Such a result is not `Active`, but its reverse rule receives
# the copy's derivative the same way: `dret.val` is the shadow `augmented_primal`
# returned, with the derivatives of the copy's numbers in place. Both go to the
# argument's shadow box.
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::Active{Ty},
        shadow,
        x::MixedDuplicated{Ty},
    ) where {Ty}
    accumulate_mixed_copy!(x.dval, dret.val, x.val, Val(EnzymeRules.runtime_activity(config)))
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::NTuple{N, Active{Ty}},
        shadow,
        x::BatchMixedDuplicated{Ty, N},
    ) where {Ty, N}
    rtact = Val(EnzymeRules.runtime_activity(config))
    for i in 1:N
        accumulate_mixed_copy!(x.dval[i], dret[i].val, x.val, rtact)
    end
    return (nothing,)
end

# Julia 1.11+ builds a reshaped Array by copying its MemoryRef fields into a new
# Array header. When the source is Const but the result is used with active data,
# the copied data pointer otherwise looks like an inactive value stored into an
# active object. Give the result an independent zero shadow, as for deepcopy of
# a Const argument; derivatives accumulated there must not reach the source.
#
# Enzyme picks a rule from the primal argument types alone, so the rule also
# receives active sources. Their shadow is the same reshape of the source
# shadow, which shares the source shadow's memory as the primal shares the
# source's, so derivatives reach the source without a reverse step. The integer
# dimensions carry no derivative, whatever their annotation (forward over
# reverse can pass them as `Duplicated`). Only the method that builds the new
# header is intercepted; reshapes that return the source itself, such as
# `reshape(v, Val(1))` in `view(v, i)`, stay native.
@static if VERSION >= v"1.11-"
    struct ConstReshapeZero{T}
        primal::T
    end
    (f::ConstReshapeZero)(::Int) = Enzyme.make_zero(f.primal)

    # With runtime activity, a shadow identical to its primal marks inactive
    # data, so the result keeps that marker.
    reshape_shadow(source, value, shadow, runtime_activity) =
        runtime_activity && shadow === source ? value : Base.reshape(shadow, size(value))

    struct ReshapeShadowLane{T, R, S}
        source::T
        value::R
        shadows::S
        runtime_activity::Bool
    end
    (f::ReshapeShadowLane)(i::Int) =
        reshape_shadow(f.source, f.value, f.shadows[i], f.runtime_activity)

    reshape_shadows(::Val{1}, a::Const, value, rta) = Enzyme.make_zero(value)
    reshape_shadows(::Val{W}, a::Const, value, rta) where {W} =
        ntuple(ConstReshapeZero(value), Val(W))
    reshape_shadows(::Val{1}, a::Union{Duplicated, DuplicatedNoNeed}, value, rta) =
        reshape_shadow(a.val, value, a.dval, rta)
    reshape_shadows(::Val{W}, a::Union{BatchDuplicated, BatchDuplicatedNoNeed}, value, rta) where {W} =
        ntuple(ReshapeShadowLane(a.val, value, a.dval, rta), Val(W))

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.reshape)},
            ::Type{RT},
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        ) where {RT}
        value = func.val(a.val, dims.val)
        shadow = if EnzymeRules.needs_shadow(config)
            reshape_shadows(
                Val(EnzymeRules.width(config)), a, value, EnzymeRules.runtime_activity(config)
            )
        else
            nothing
        end
        primal = EnzymeRules.needs_primal(config) ? value : nothing
        return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
    end

    function EnzymeRules.reverse(
            ::EnzymeRules.RevConfig,
            ::Const{typeof(Base.reshape)},
            dret,
            tape,
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        )
        return (nothing, nothing)
    end

    # Forward mode differentiating the body of the reverse rule, as in forward
    # over reverse, meets the same call and needs a forward rule for it.
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig,
            func::Const{typeof(Base.reshape)},
            ::Type{RT},
            a::Annotation{<:Array},
            dims::Annotation{<:Dims},
        ) where {RT}
        value = func.val(a.val, dims.val)
        EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? value : nothing
        shadow = reshape_shadows(
            Val(EnzymeRules.width(config)), a, value, EnzymeRules.runtime_activity(config)
        )
        EnzymeRules.needs_primal(config) || return shadow
        return EnzymeRules.forward_rule_return_type(config, RT)(value, shadow)
    end
end


@inline function pmap_fwd(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return @inbounds tapes[idx] = thunk(f, Const(idx), fargs...)[1]
end

@inline function pmap_fwd(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return unsafe_store!(tapes, thunk(f, Const(idx), fargs...)[1], idx)
end

# The mode in which the rules of `Enzyme.pmap` take the derivative of the loop body, with
# `AtomicAdd` as its setting for the accumulation into shadow memory.
@inline function pmap_body_mode(config::EnzymeRules.RevConfig, ::Val{AtomicAdd}) where {AtomicAdd}
    return ReverseModeSplit{
        false,
        false,
        EnzymeRules.runtime_activity(config),
        EnzymeRules.strong_zero(config),
        EnzymeRules.width(config),
        EnzymeRules.overwritten(config)[2:end],
        VERSION < v"1.11-" ? Enzyme.Compiler.PMapBodyABI : InlineABI,
        false,
        false,
        false,
        AtomicAdd,
    }()
end

# `Enzyme.pmap` runs its iterations on as many tasks as the process has threads, and each of
# them accumulates into the shadows of the loop's arguments. Whether they must do that
# atomically is decided where the loop runs, not where its derivative is compiled: the code
# of the body's derivative goes wherever the rule's value goes, so when a package image keeps
# it, it runs in another process than the one that compiled it, with another number of
# threads. The rules hold both derivatives of the body and take the atomic one with several
# threads, also where only one of them is in the default pool and the loop is a single task:
# a task that the loop's caller started may run beside it. With one thread the body
# accumulates plainly, unless it runs work on other threads itself (`InheritedPlainAdd`).
@inline pmap_runs_in_parallel() = Enzyme.Compiler.runs_several_threads()

function pmap_augmented(
        config2::ReverseModeSplit,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    tapes = if Enzyme.Compiler.any_jltypes(TapeType)
        Vector{TapeType}(undef, count.val)
    else
        Base.unsafe_convert(Ptr{TapeType}, Libc.malloc(sizeof(TapeType) * count.val))
    end

    Enzyme.pmap(pmap_fwd, count.val, tapes, fwd_thunk, body, args...)
    return tapes
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    tapes = if pmap_runs_in_parallel()
        pmap_augmented(pmap_body_mode(config, Val(true)), body, count, args...)
    else
        pmap_augmented(pmap_body_mode(config, Val(Enzyme.InheritedPlainAdd)), body, count, args...)
    end
    return EnzymeRules.AugmentedReturn(nothing, nothing, tapes)
end

# An iteration may start the reverse pass of a task that the loop's caller started, in a
# function below one that accumulates plainly. That pass ends before the loop does (see
# `Compiler.ReverseTeam`).
@inline function pmap_rev(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    thunk(f, Const(idx), fargs..., @inbounds tapes[idx])
    Enzyme.Compiler.settle_reverses()
    return nothing
end

@inline function pmap_rev(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    thunk(f, Const(idx), fargs..., unsafe_load(tapes, idx))
    Enzyme.Compiler.settle_reverses()
    return nothing
end

function pmap_reverse(
        config2::ReverseModeSplit,
        tapes,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    Enzyme.pmap(pmap_rev, count.val, tapes, rev_thunk, body, args...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    if !Enzyme.Compiler.any_jltypes(TapeType)
        Libc.free(tapes)
    end
    return nothing
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        tapes,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}
    # The same derivative of the body as the augmented primal ran: the number of threads of a
    # process does not change.
    if pmap_runs_in_parallel()
        pmap_reverse(pmap_body_mode(config, Val(true)), tapes, body, count, args...)
    else
        pmap_reverse(pmap_body_mode(config, Val(Enzyme.InheritedPlainAdd)), tapes, body, count, args...)
    end
    return ntuple(Returns(nothing), Val(2 + length(args)))
end

if isdefined(Base, :hvcat_fill!)
    # `hvcat_fill!(a, xs)` stores the numbers of the tuple `xs` row by row in `a` and returns `a`.
    # It has a rule because it reads `xs` at a runtime index, which is type unstable if the
    # elements differ in type, as in `(1, 2.0, 3, 4.0)`.

    const HvcatFloat = Union{AbstractFloat, Complex{<:AbstractFloat}}

    # Whether the rule knows the derivative of storing an `x::X` in an array of `T`.
    @inline function hvcat_stores(::Type{T}, ::Type{X}) where {T, X}
        Compiler.guaranteed_const(X) && return true
        isbitstype(T) && isbitstype(X) || return false
        return T === X || (T <: HvcatFloat && X <: HvcatFloat)
    end

    struct HvcatStores{T, XS <: Tuple} end
    @inline (::HvcatStores{T, XS})(k::Int) where {T, XS} = hvcat_stores(T, fieldtype(XS, k))

    # An element that the rule does not handle would otherwise lose its derivative.
    @inline function check_hvcat_stores(::Array{T}, inp::Annotation{XS}) where {T, XS <: Tuple}
        inp isa Const && return nothing
        inp isa Active && all(ntuple(HvcatStores{T, XS}(), Val(fieldcount(XS)))) && return nothing
        throw(
            ArgumentError(
                "Reverse cannot differentiate `hvcat_fill!(a, xs)`, which builds a matrix literal such as " *
                    "`[x y; z w]`, for elements $XS stored in an array of $T. It supports real and complex " *
                    "floating-point numbers, and other immutable numbers stored without a conversion."
            )
        )
    end

    @inline hvcat_zero(x::Union{Integer, HvcatFloat}) = zero(x)
    @inline hvcat_zero(x) = EnzymeCore.make_zero(x)

    # The derivative of an `x::X` from that of the element of `a` it was stored in. A real number
    # stored in a complex element moves only the real part.
    @inline function hvcat_adjoint(::Type{X}, d::T) where {X, T}
        X === T && return d
        return X <: Complex ? X(d) : X(real(d))
    end

    # The derivative of the `k`th element of `xs`, where `da` is the shadow of `a`, or `nothing` if
    # `a` is constant. The store overwrites the element of `a`, whose derivative becomes zero.
    struct HvcatAdjoint{XS <: Tuple, DA <: Union{Nothing, Array}}
        xs::XS
        da::DA
    end
    @inline (adjoint::HvcatAdjoint{<:Tuple, Nothing})(k::Int) = hvcat_zero(adjoint.xs[k])
    @inline function (adjoint::HvcatAdjoint{<:Tuple, <:Array})(k::Int)
        x, da = adjoint.xs[k], adjoint.da
        i, j = fldmod1(k, size(da, 2))
        l = i + (j - 1) * size(da, 1)
        d = da[l]
        da[l] = hvcat_zero(d)
        return Compiler.guaranteed_const(typeof(x)) ? hvcat_zero(x) : hvcat_adjoint(typeof(x), d)
    end

    @inline hvcat_adjoints(da, xs::Tuple) = ntuple(HvcatAdjoint(xs, da), Val(fieldcount(typeof(xs))))

    # The result of the reverse rule in one lane of a batch. With runtime activity, the primal
    # itself in place of the shadow marks a constant.
    struct HvcatLane{RuntimeActivity, O <: Annotation, I <: Annotation, S}
        out::O
        inp::I
        saved::S
    end
    @inline function (lane::HvcatLane{RuntimeActivity, O, I, S})(b::Int) where {RuntimeActivity, O, I, S}
        out, inp = lane.out, lane.inp
        da = O <: Const ? nothing : O <: BatchDuplicated ? out.dval[b] : out.dval
        if da === nothing || (RuntimeActivity && da === out.val)
            return I <: Active ? hvcat_adjoints(nothing, inp.val) : nothing
        elseif I <: Active
            return hvcat_adjoints(da, inp.val)
        end
        if S <: Tuple{Array, Vararg{Array}}
            copyto!(da, lane.saved[b])
            return nothing
        end
        for l in 1:fieldcount(typeof(inp.val))
            da[l] = hvcat_zero(da[l])
        end
        return nothing
    end

    # The zero shadow of `x` for an array of references. Derivatives are added in place, so each
    # entry needs memory of its own, but equal numbers can share one box.
    @noinline function hvcat_unshared_zero(x::X)::Any where {X}
        isbitstype(X) && !Compiler.guaranteed_const(X) || return EnzymeCore.make_zero(x)
        zero_x = Ref(hvcat_zero(x))
        return GC.@preserve zero_x ccall(:jl_new_bits, Any, (Any, Ptr{Cvoid}), X, Base.unsafe_convert(Ptr{X}, zero_x))
    end

    # Give the constants stored in `out`, whose elements are not plain bits, their zero shadows in
    # one lane. Return the references this replaces: they lead to the derivatives of the elements
    # that the constants overwrite, so the reverse rule puts them back.
    struct HvcatConstants{RuntimeActivity, O <: Annotation}
        out::O
    end
    @inline function (constants::HvcatConstants{RuntimeActivity, O})(b::Int) where {RuntimeActivity, O}
        a = constants.out.val
        da = O <: BatchDuplicated ? constants.out.dval[b] : constants.out.dval
        inactive = RuntimeActivity && da === a
        saved = if Base.allocatedinline(eltype(a))
            nothing
        elseif inactive
            similar(da, map(Returns(0), size(da))) # one tape type for all lanes
        else
            copy(da)
        end
        if !inactive
            for l in eachindex(a)
                da[l] = hvcat_unshared_zero(a[l])
            end
        end
        return saved
    end

    # The shadow of the result of `hvcat_fill!`, which is its destination `out`, if that is `Const`.
    # With runtime activity the primal itself marks a constant, which it is with constant elements.
    function constant_hvcat_shadow(config, out::Const, inp::Annotation)
        if inp isa Const && EnzymeRules.runtime_activity(config)
            EnzymeRules.width(config) == 1 && return out.val
            return ntuple(Returns(out.val), Val(EnzymeRules.width(config)))
        end
        msg = Compiler.CONSTANT_STORAGE_HEADLINE * "\n\n" *
            "The result of `hvcat_fill!(a, xs)` needs a derivative, but the destination `a` is constant. " *
            "Pass the argument holding `a` as `Duplicated(x, make_zero(x))` or allocate `a` inside the differentiated call."
        throw(Compiler.EnzymeRuntimeActivityError(msg, nothing, nothing))
    end

    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        out isa Const || check_hvcat_stores(out.val, inp)
        primal = if EnzymeRules.needs_primal(config)
            out.val
        else
            nothing
        end
        shadow = if EnzymeRules.needs_shadow(config)
            out isa Const ? constant_hvcat_shadow(config, out, inp) : out.dval
        else
            nothing
        end
        func.val(out.val, inp.val)
        saved = if inp isa Const && !(out isa Const) && !isbitstype(eltype(out.val))
            constants = HvcatConstants{EnzymeRules.runtime_activity(config), typeof(out)}(out)
            ntuple(constants, Val(EnzymeRules.width(config)))
        else
            nothing
        end
        return EnzymeRules.AugmentedReturn(primal, shadow, saved)
    end

    function EnzymeRules.reverse(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            saved,
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        lane = HvcatLane{EnzymeRules.runtime_activity(config), typeof(out), typeof(inp), typeof(saved)}(out, inp, saved)
        width = EnzymeRules.width(config)
        dinps = ntuple(lane, Val(width))
        inp isa Active || return (nothing, nothing)
        return (nothing, width == 1 ? dinps[1] : dinps)
    end
end

function EnzymeRules.forward(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    if EnzymeRules.needs_primal(config)
        return o
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    @assert !(o isa Active)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    primal = EnzymeRules.needs_primal(config) ? o.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? o.dval : nothing

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(Base.finalizer)}, dret, tape, f::Const, o)
    # No-op
    return (nothing, nothing)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        RT,
        prev::Annotation{T},
    ) where {T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            shadow = EnzymeCore.make_zero(prev.val)
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
            else
                return shadow
            end
        else
            shadows = ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadows)
            else
                return shadows
            end
        end
    else
        return primal
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        ::Type{RT},
        prev::Annotation{T},
    ) where {RT, T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    shadow = if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            EnzymeCore.make_zero(prev.val)
        else
            ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
        end
    else
        nothing
    end

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(EnzymeCore.make_zero)},
        dret,
        tape,
        prev::Annotation,
    )
    # The result can carry an Active seed (one per lane in a batch). None
    # of it flows back to the input, even for a number beside an array.
    if prev isa Active
        return (zero_active_derivative(prev.val, Val(EnzymeRules.width(config))),)
    end
    return (nothing,)
end

# Locks
#
# Taking or releasing a lock carries no derivative information, but the
# region it protects is replayed in the reverse sweep, so the reverse pass must
# hold the same lock over the same region.  The adjoint of `lock` is therefore
# `unlock` and the adjoint of `unlock` is `lock`; `trylock` releases in the
# reverse pass exactly when it acquired in the forward pass.  The shadow lock
# is never touched.
#
# The closure-taking `lock(f, l)` / `trylock(f, l)` methods are deliberately
# not matched, since `f` may be active; they reach these rules through the
# inner single-argument calls.

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    return EnzymeRules.needs_primal(config) ? acquired : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.lock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.unlock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.lock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    primal = EnzymeRules.needs_primal(config) ? acquired : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, acquired)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        tape::Bool,
        l::Annotation{<:Base.AbstractLock},
    )
    if tape
        Base.unlock(l.val)
    end
    return (nothing,)
end

# Base.sync_end
#
# In forward mode, `newtask_fwd` runs the primal and all shadow lanes in a single task, the one
# in `c.val`, so running `Base.sync_end(c.val)` suffices. The shadow tasks in the shadow
# channel(s) only hold the tangents of the results.
#
# In reverse mode, `newtask_augfwd` makes a primal task and a shadow whose task runs the reverse
# pass (with several lanes, that of the first lane, see `Compiler.LaneTask`), which `put!` pushes
# into the shadow channel(s). Running `Base.sync_end(c.val)` in the augmented primal drains
# `c.val` while leaving each shadow channel's `data` buffer intact (so preceding `put!`/`push!`
# reverse passes such as `jl_array_grow_end_rev` on Julia 1.10 also see the expected length).
#
# `sync_end` waits for every task, so its rule does what the rule of `wait` does for each of
# them: the augmented primal counts the wait, and the reverse pass starts the reverse pass of
# the task if this wait is the last one to be reversed (`Compiler.last_wait!`).

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    return nothing
end

# The shadow channel that holds the tasks of the reverse passes: the first lane's that is not
# the channel itself, which is how runtime activity marks an inactive one. The tasks of the
# other lanes stand for the same reverse passes.
synced_shadow(config, ::Const{Channel{Any}}) = nothing
function synced_shadow(config, c::Annotation{Channel{Any}})
    if EnzymeRules.width(config) == 1
        return EnzymeRules.runtime_activity(config) && c.dval === c.val ? nothing : c.dval
    end
    for dc in c.dval
        EnzymeRules.runtime_activity(config) && dc === c.val && continue
        return dc
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    dc = synced_shadow(config, c)
    if dc !== nothing
        for i in eachindex(dc.data)
            task = dc.data[i]
            task isa Task && Enzyme.Compiler.runtime_wait_aug(task)
        end
    end
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Const{Channel{Any}},
    )
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Annotation{Channel{Any}},
    )
    dc = synced_shadow(config, c)
    if dc !== nothing
        for i in length(dc.data):-1:1
            task = dc.data[i]
            task isa Task && Enzyme.Compiler.runtime_wait_rev(task)
        end
    end
    return (nothing,)
end
