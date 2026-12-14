import LLVM: refcheck
import GPUCompiler
LLVM.@checked struct GradientUtils
    ref::API.EnzymeGradientUtilsRef
end
Base.unsafe_convert(::Type{API.EnzymeGradientUtilsRef}, gutils::GradientUtils) = gutils.ref
LLVM.dispose(gutils::GradientUtils) = throw("Cannot free gutils")

function call_samefunc_with_inverted_bundles!(
        B::LLVM.IRBuilder,
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        args::Vector{<:LLVM.Value},
        valTys::Vector{API.CValueType},
        lookup::Bool,
    )
    @assert length(args) == length(valTys)
    return LLVM.Value(
        API.EnzymeGradientUtilsCallWithInvertedBundles(
            gutils,
            orig.called_operand,
            orig.called_type,
            args,
            length(args),
            orig,
            valTys,
            length(valTys),
            B,
            false,
        ),
    ) #=lookup=#
end

get_width(gutils::GradientUtils) = API.EnzymeGradientUtilsGetWidth(gutils)
get_mode(gutils::GradientUtils) = API.EnzymeGradientUtilsGetMode(gutils)
get_logic(gutils::GradientUtils) = API.EnzymeGradientUtilsGetLogic(gutils)
get_runtime_activity(gutils::GradientUtils) =
    API.EnzymeGradientUtilsGetRuntimeActivity(gutils)

get_strong_zero(gutils::GradientUtils) =
    API.EnzymeGradientUtilsGetStrongZero(gutils)

get_atomic_add(gutils::GradientUtils) =
    API.EnzymeGradientUtilsGetAtomicAdd(gutils)

function get_shadow_type(gutils::GradientUtils, T::LLVM.LLVMType)
    w = get_width(gutils)
    if w == 1
        return T
    else
        return LLVM.ArrayType(T, Int(w))
    end
end
function get_uncacheable(gutils::GradientUtils, orig::LLVM.CallInst)
    uncacheable = Vector{UInt8}(undef, length(orig.arguments))
    if get_mode(gutils) == API.DEM_ForwardMode
        fill!(uncacheable, 0)
        return uncacheable
    end
    if API.EnzymeGradientUtilsGetUncacheableArgs(
            gutils,
            orig,
            uncacheable,
            length(uncacheable),
        ) != 1
        fill!(uncacheable, 1)
    end
    return uncacheable
end

# A Julia object whose own bytes the store writes. A type inferred for a
# loaded pointer can describe its pointee without proving object identity.
# Only a boxed parameter or a GC allocation gives us the object itself.
function later_store_object(store::LLVM.StoreInst)
    value, dest = store.operands
    base, offset = get_base_and_offset(dest)
    ty = base.value_type
    ty isa LLVM.PointerType && ty.addrspace == Tracked || return nothing
    if base isa LLVM.Argument
        idx = findfirst(==(base), collect(base.parent.parameters))
        T, cc = enzyme_extract_parm_type(base.parent, idx, false)
        cc == GPUCompiler.MUT_REF || return nothing
    elseif is_fresh_object(base)
        known, T, _ = abs_typeof(base, enzyme_context())
        known || return nothing
    else
        return nothing
    end
    T isa DataType && isconcretetype(T) && ismutabletype(T) || return nothing
    # Runtime objects and array buffers can have storage outside their fields.
    (T <: Array || parentmodule(T) === Core || T.layout == C_NULL) && return nothing
    Base.datatype_fielddesc_type(T) == 3 && return nothing
    stored = value.value_type
    stored isa Union{LLVM.IntegerType, LLVM.FloatingPointType, LLVM.PointerType} || return nothing
    size = datatype_layoutsize(T)
    width = LLVM.storage_size(store.parent.parent.parent.datalayout, stored)
    0 <= offset <= size && width <= size - offset || return nothing
    if stored isa LLVM.PointerType
        # A raw pointer field, or a pointer written across field boundaries,
        # need not be GC reference storage.
        stored.addrspace == Tracked || return nothing
        desc = Base.DataTypeFieldDesc(T)
        for i in 1:fieldcount(T)
            fieldoffset(T, i) == offset && desc[i].isptr && return T
        end
        return nothing
    end
    return T
end

# The writes that follow a call and that its callee cannot see, in the form
# `later_writes_may_reach` takes: the kinds of inherited and opaque writes, and
# the local stores combined by each known object type they write.
const LaterWrites = Tuple{UInt8, Vector{Tuple{DataType, UInt8}}}

# The writes that follow a call (`subsequent_writes`) twice over. `all` counts
# every write, a write of differentiable data alone as any write. `nondifferentiable`
# sets aside the writes of differentiable data alone
# (`API.SubsequentWriteDifferentiable`), which cannot change memory reached from a
# constant argument of the calling function under `enzyme_const_args_disjoint`
# (`API.EnzymeGradientUtilsGetConstantOriginArgs`). The two are equal when the loaded
# libEnzyme does not tell such writes apart.
struct SubsequentWrites
    all::LaterWrites
    nondifferentiable::LaterWrites
end

# Keep the kind of inherited and opaque writes, and combine local stores to
# each known object type. A missing record retains the older kind-only proof.
function subsequent_writes(gutils::GradientUtils, orig::LLVM.CallInst)
    if get_mode(gutils) == API.DEM_ForwardMode
        none = (0x00, Tuple{DataType, UInt8}[])
        return SubsequentWrites(none, none)
    end
    writes = API.EnzymeGradientUtilsGetSubsequentStoreKinds(gutils, orig)
    if writes !== nothing
        remaining, stores, kinds = writes
        all = classify_later_stores(remaining, stores, nothing)
        differentiable = remaining & API.SubsequentWriteDifferentiable != 0x00 ||
            API.SubsequentWriteDifferentiable in kinds
        nondifferentiable = differentiable ?
            classify_later_stores(remaining & ~API.SubsequentWriteDifferentiable, stores, kinds) : all
        return SubsequentWrites(all, nondifferentiable)
    end
    writes = API.EnzymeGradientUtilsGetSubsequentStores(gutils, orig)
    if writes === nothing
        kind = API.EnzymeGradientUtilsGetSubsequentWrites(gutils, orig)
        only = (something(kind, API.SubsequentWriteAny), Tuple{DataType, UInt8}[])
        return SubsequentWrites(only, only)
    end
    remaining, stores = writes
    only = classify_later_stores(remaining, stores, nothing)
    return SubsequentWrites(only, only)
end

# The unclassified kinds `remaining` and the local `stores` as `LaterWrites`. With
# `kinds` (libEnzyme's kind of each store), a store of differentiable data alone is
# left out; without, every store counts by what it stores. A write of differentiable
# data alone in `remaining` counts as any write.
function classify_later_stores(
        remaining::UInt8, stores::AbstractVector,
        kinds::Union{Nothing, Vector{UInt8}},
    )::LaterWrites
    targets = Tuple{DataType, UInt8}[]
    if remaining & API.SubsequentWriteDifferentiable != 0x00
        remaining = API.SubsequentWriteAny
    end
    for (i, ref) in enumerate(stores)
        remaining & API.SubsequentWriteAny != 0 && break
        kinds !== nothing && kinds[i] == API.SubsequentWriteDifferentiable && continue
        ref == C_NULL && return API.SubsequentWriteAny, targets
        store = LLVM.Value(ref)
        store isa LLVM.StoreInst || return API.SubsequentWriteAny, targets
        kind = store.operands[1].value_type isa LLVM.PointerType ?
            API.SubsequentWritePointers : API.SubsequentWriteAny
        target = later_store_object(store)
        if target === nothing
            remaining |= kind
        elseif !((target, kind) in targets)
            push!(targets, (target, kind))
        end
    end
    return remaining, targets
end

erase_with_placeholder(
    gutils::GradientUtils,
    inst::LLVM.Instruction,
    orig::LLVM.Instruction,
    erase::Bool = true,
) = API.EnzymeGradientUtilsEraseWithPlaceholder(gutils, inst, orig, erase)
is_constant_value(gutils::GradientUtils, val::LLVM.Value) =
    API.EnzymeGradientUtilsIsConstantValue(gutils, val) != 0

is_constant_inst(gutils::GradientUtils, inst::LLVM.Instruction) =
    API.EnzymeGradientUtilsIsConstantInstruction(gutils, inst) != 0

new_from_original(gutils::GradientUtils, val::LLVM.Value) =
    LLVM.Value(API.EnzymeGradientUtilsNewFromOriginal(gutils, val))

lookup_value(gutils::GradientUtils, val::LLVM.Value, B::LLVM.IRBuilder) =
    LLVM.Value(API.EnzymeGradientUtilsLookup(gutils, val, B))

invert_pointer(gutils::GradientUtils, val::LLVM.Value, B::LLVM.IRBuilder) =
    LLVM.Value(API.EnzymeGradientUtilsInvertPointer(gutils, val, B))

function debug_from_orig!(
        gutils::GradientUtils,
        nval::LLVM.Instruction,
        oval::LLVM.Instruction,
    )
    API.EnzymeGradientUtilsSetDebugLocFromOriginal(gutils, nval, oval)
    return nothing
end

function add_reverse_block!(gutils::GradientUtils, block::LLVM.BasicBlock, name::String, forkCache::Bool = true, push::Bool = true)
    return LLVM.BasicBlock(API.EnzymeGradientUtilsAddReverseBlock(gutils, block, name, forkCache, push))
end

function set_reverse_block!(gutils::GradientUtils, block::LLVM.BasicBlock)
    return API.EnzymeGradientUtilsSetReverseBlock(gutils, block)
end

function get_or_insert_conditional_execute!(fn::LLVM.Function, forward_tys::Vector{LLVM.LLVMType}, name_key::String; force_run = false, need_result = true, preprocess = nothing, postprocess = nothing, postprocess_const = nothing, cmpidx::Int = 1)
    FT0 = fn.function_type
    ptys = copy(forward_tys)
    insert!(ptys, 1, ptys[cmpidx])

    void_rt = FT0.return_type == LLVM.VoidType() || !need_result
    extra_rt = !void_rt && postprocess_const === nothing
    if extra_rt
        insert!(ptys, 1, FT0.return_type)
    end
    FT = LLVM.FunctionType(need_result ? FT0.return_type : LLVM.VoidType(), ptys; vararg = LLVM.isvararg(FT0))
    mod = fn.parent
    newname = "julia.enzyme.conditionally_execute."
    if !need_result
        newname = newname * "noresult."
    end
    if force_run
        newname = newname * "forcerun."
    end
    if preprocess !== nothing
        newname = newname * ".po_$(preprocess)"
    end
    if postprocess !== nothing
        newname = newname * ".po_$(postprocess)"
    end
    if postprocess_const !== nothing
        newname = newname * ".poc_$(postprocess_const)"
    end
    if LLVM.isvararg(FT0)
        newname = newname * name_key * "."
    end
    newname = newname * fn.name
    cfn, _ = get_function!(mod, newname, FT)
    if isempty(cfn.blocks)
        cfn.linkage = LLVM.Linkage.Internal
        let builder = IRBuilder()
            entry = BasicBlock(cfn, "entry")
            good = BasicBlock(cfn, "good")
            bad = BasicBlock(cfn, "bad")
            position!(builder, LLVM.at_end(entry))
            parms = collect(cfn.parameters)

            rparms = parms[(2 + extra_rt):end]

            ppr = nothing

            if force_run
                if preprocess !== nothing
                    ppr = preprocess(builder, args)
                end
                res = call!(builder, FT0, fn, rparms)
                res.callconv = fn.callconv
            end

            cmp = icmp!(builder, LLVM.IntPredicate.NE, parms[1 + extra_rt], parms[1 + cmpidx + extra_rt])

            br!(builder, cmp, good, bad)
            position!(builder, LLVM.at_end(good))

            if !force_run
                if preprocess !== nothing
                    ppr = preprocess(builder, rparms)
                end
                res = call!(builder, FT0, fn, rparms)
                res.callconv = fn.callconv
            end
            if postprocess !== nothing
                postprocess(builder, res, rparms, ppr)
            end
            if void_rt
                ret!(builder)
            else
                ret!(builder, res)
            end

            position!(builder, LLVM.at_end(bad))
            if postprocess_const !== nothing
                postprocess_const(builder, res, rparms, ppr)
                if void_rt
                    ret!(builder)
                else
                    ret!(builder, res)
                end
            elseif void_rt
                ret!(builder)
            else
                ret!(builder, parms[1])
            end
        end
        push!(cfn.function_attributes, EnumAttribute(:alwaysinline))
    end
    return cfn
end

"""

Helper function for llvm-level rule generation. Will call the same function (and optional postprocessing),
if the argument at index `cmpidx` isn't active. This takes into account runtime activity as a reason
the value may not be active. 

If postprocess_const is set, the original function will always be called, but the postprocessing will be
conditionally gated as follows.

If the relevant input is active (and verified by runtime activity), 
    postprocess(B, result, args) will run as normal
Otherwise
    postprocess_const(B, result, args) will run
"""
function call_same_with_inverted_arg_if_active!(
        B::LLVM.IRBuilder,
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        args::Vector{<:LLVM.Value},
        valTys::Vector{API.CValueType},
        lookup::Bool,
        name_key::String;
        preprocess = nothing,
        postprocess = nothing,
        postprocess_const = nothing,
        force_run = postprocess_const !== nothing,
        cmpidx::Int = 1,
        movebefore = true,
        need_result = true
    )::Union{LLVM.Value, Nothing}
    @assert length(args) == length(valTys)
    origops = orig.arguments
    if !force_run && is_constant_value(gutils, origops[cmpidx])
        if !need_result
            return nothing
        else
            return new_from_original(gutils, orig)
        end
    end

    if !get_runtime_activity(gutils) || (!force_run && is_constant_value(gutils, origops[cmpidx]))
        ppr = nothing
        if preprocess !== nothing
            ppr = preprocess(B, args)
        end
        res = call_samefunc_with_inverted_bundles!(
            B,
            gutils,
            orig,
            args,
            valTys,
            lookup
        )
        res.callconv = orig.callconv
        debug_from_orig!(gutils, res, orig)

        if postprocess_const === nothing
            if postprocess !== nothing
                postprocess(B, res, args, ppr)
            end
        elseif is_constant_value(gutils, origops[cmpidx])
            postprocess_const(B, res, args, ppr)
        elseif postprocess !== nothing
            postprocess(B, res, args, ppr)
        end

        if !need_result
            return nothing
        else
            return res
        end
    end

    if cmpidx isa Int
        valTys = copy(valTys)
        @assert valTys[cmpidx] == API.VT_Shadow
        valTys[cmpidx] = API.VT_Both
    end
    args = collect(LLVM.Value, args)
    forward_tys = LLVM.LLVMType[a.value_type for a in args]
    insert!(args, 1, new_from_original(gutils, origops[cmpidx]))
    newval = nothing
    if orig.value_type != LLVM.VoidType() && postprocess_const === nothing && need_result
        newval = new_from_original(gutils, orig)
        insert!(args, 1, newval)
    end
    prefn = orig.called_operand::LLVM.Function
    condfn = get_or_insert_conditional_execute!(prefn, forward_tys, name_key; force_run, preprocess, postprocess, postprocess_const, need_result, cmpidx)

    res = LLVM.Value(
        API.EnzymeGradientUtilsCallWithInvertedBundles(
            gutils,
            condfn,
            condfn.function_type,
            args,
            length(args),
            orig,
            valTys,
            length(valTys),
            B,
            false,
        ),
    ) #=lookup=#
    res.callconv = orig.callconv

    debug_from_orig!(gutils, res, orig)
    if movebefore && newval !== nothing
        API.moveBefore(newval, res, B)
    end

    if !need_result
        return nothing
    else
        return res
    end
end


"""
Helper function for llvm-level rule generation. Will call call_same_with_inverted_arg_if_active with
corresponding extracted batches if width > 1, otherwise it will call it once.
"""
function batch_call_same_with_inverted_arg_if_active!(
        B::LLVM.IRBuilder,
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        args::Vector{<:LLVM.Value},
        valTys::Vector{API.CValueType},
        lookup::Bool,
        name_key::String;
        need_result = true,
        kwargs...
    )

    width = get_width(gutils)

    void_rt = orig.value_type == LLVM.VoidType()
    shadow = if !void_rt && need_result
        ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
        LLVM.UndefValue(ST)::LLVM.Value
    end


    for idx in 1:width
        args2 = args
        if width > 1
            args2 = collect(LLVM.Value, args)
            for i in 1:length(valTys)
                if valTys[i] == API.VT_Shadow
                    args2[i] = extract_value!(B, args2[i], idx - 1)
                end
            end
        end
        res = call_same_with_inverted_arg_if_active!(B, gutils, orig, args2, valTys, lookup, name_key; need_result, kwargs..., movebefore = idx == 1)
        if shadow === nothing
            continue
        end
        if width == 1
            shadow = res
        else
            shadow = insert_value!(B, shadow, res, idx - 1)
            if idx == 1
                norm = new_from_original(gutils, orig)
                if norm == res
                    API.moveBefore(norm, shadow, B)
                end
            end
        end
    end

    return shadow
end
