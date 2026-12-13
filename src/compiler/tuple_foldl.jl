# Base unrolls _foldl_impl for up to 32 tuple fields. Beyond that it iterates
# at a run-time index. For a heterogeneous tuple the same boxed value can then
# be read as, e.g., both Bool and Float64, which type analysis cannot reconcile.
# Keep the reducing function (including Base's first-element handling) and
# the left-to-right order, but give each field its own statically typed read.
@generated function override_tuple_foldl(op, init, itr::Union{Tuple, NamedTuple})
    body = Expr(:block, :(acc = init))
    for i in 1:fieldcount(itr)
        push!(body.args, :(acc = op(acc, getfield(itr, $i))))
    end
    push!(body.args, :(return acc))
    return body
end

const TUPLE_FOLDL_METHOD = which(Base._foldl_impl, Tuple{Any, Any, Tuple})

function tuple_foldl_rewrite(interp::EnzymeInterpreter, argtypes, sv::AbsIntState)
    length(argtypes) == 4 || return nothing
    T = widenconst(argtypes[4])
    T <: Union{Tuple, NamedTuple} && isconcretetype(T) && fieldcount(T) > 32 || return nothing
    # Keep Base's compact loop when every field has the same type.
    first_type = fieldtype(T, 1)
    for i in 2:fieldcount(T)
        fieldtype(T, i) === first_type && continue
        sig = Core.Compiler.argtypes_to_type(argtypes)
        Base.isdispatchtuple(sig) || return nothing
        return checked_method_rewrite(interp, Base._foldl_impl, sig, sv, (TUPLE_FOLDL_METHOD, override_tuple_foldl))
    end
    return nothing
end
