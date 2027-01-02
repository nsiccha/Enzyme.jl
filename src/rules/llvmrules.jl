# Home of the C-callable trampolines that enzyme-core calls back into.
#
# `@register_aug` and friends pair every rule with a `<rule>_cfunc` shim, and
# `register_llvm_rules` hands enzyme-core a `@cfunction` pointer to each of the
# 115 shims. A `@cfunction` target must be compiled eagerly, and the shims call
# their rule through an `@inline` boundary, so building them in `Compiler` drags
# every rule body through inference and codegen while the package precompiles.
# That is roughly 22 of the 33 seconds Enzyme spends precompiling its module
# body, and it buys very little: the rules are ordinary Julia functions that
# would be compiled on demand anyway, the first time a differentiation reaches
# one.
#
# Defining the shims here instead leaves the `@inline` unresolved, so only the
# shim itself is compiled ahead of time and each rule is compiled on first use,
# at full optimization, in `Compiler` where it is defined. The shims themselves
# are pure argument forwarding, so `optimize = 0` costs nothing measurable, and
# the extra dynamic dispatch is one per call enzyme-core hands to a rule.
module RuleTrampolines

    Base.Experimental.@compiler_options compile = min optimize = 0 infer = false

    import ...Enzyme
    import ...Compiler
    import ..LLVM
    import ..API
    import ..GradientUtils

end # module RuleTrampolines

macro register_aug(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)

    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                normalR::Ptr{LLVM.API.LLVMValueRef},
                shadowR::Ptr{LLVM.API.LLVMValueRef},
                tapeR::Ptr{LLVM.API.LLVMValueRef},
            )::UInt8
            return UInt8(
                Enzyme.invoke_callback(
                    Compiler.$name,
                    LLVM.IRBuilder(B),
                    LLVM.CallInst(OrigCI),
                    GradientUtils(gutils),
                    normalR,
                    shadowR,
                    tapeR,
                )::Bool,
            )
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_rev(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"

    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                tape::LLVM.API.LLVMValueRef,
            )::Cvoid
            Enzyme.invoke_callback(
                Compiler.$name,
                LLVM.IRBuilder(B),
                LLVM.CallInst(OrigCI),
                GradientUtils(gutils),
                tape == C_NULL ? nothing : LLVM.Value(tape),
            )
            return
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_fwd(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                normalR::Ptr{LLVM.API.LLVMValueRef},
                shadowR::Ptr{LLVM.API.LLVMValueRef},
            )::UInt8
            return UInt8(
                Enzyme.invoke_callback(
                    Compiler.$name,
                    LLVM.IRBuilder(B),
                    LLVM.CallInst(OrigCI),
                    GradientUtils(gutils),
                    normalR,
                    shadowR,
                )::Bool,
            )
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_diffuse(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                val::LLVM.API.LLVMValueRef,
                shadow::UInt8,
                mode::API.CDerivativeMode,
                useDefault::Ptr{UInt8},
            )::UInt8
            res = Enzyme.invoke_callback(
                Compiler.$name,
                LLVM.CallInst(OrigCI),
                GradientUtils(gutils),
                LLVM.Value(val),
                shadow != 0,
                mode,
            )::Tuple{Bool, Bool}
            unsafe_store!(useDefault, UInt8(res[2]))
            return UInt8(res[1])
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

include("customrules.jl")
include("jitrules.jl")
include("typeunstablerules.jl")
include("parallelrules.jl")

@register_fwd function jlcall_fwd(B, orig, gutils, normalR, shadowR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            return common_generic_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            return common_apply_latest_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        # `invoke_in_world(world, f, args...)`: the world comes before the function
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            return common_apply_latest_fwd(3, B, orig, gutils, normalR, shadowR; world = orig.operands[3])
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            return common_newstructv_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            return common_f_tuple_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if OPAQUE_CLOSURES_DIFFERENTIATED && in(name, ("ijl_new_opaque_closure_jlcall", "jl_new_opaque_closure_jlcall"))
            return common_new_opaque_closure_fwd(OPAQUE_CLOSURE_CAPTURES_OFFSET, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield", "ijl_f_getglobal", "jl_f_getglobal"))
            return common_jl_getfield_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            return common_setfield_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            return common_apply_iterate_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            return common_f_svec_ref_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return common_newtask_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            return common_finalizer_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in forward for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in forward for " * string(orig),
            EnzymeRuntimeException
        )
    end

    newo = new_from_original(gutils, orig)

    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        t_shadow = normal
        width = get_width(gutils)
        if width != 1
            t_shadow = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                t_shadow = insert_value!(B, t_shadow, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, t_shadow.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end

    return false
end

@register_aug function jlcall_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            return common_generic_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            return common_apply_latest_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        # `invoke_in_world(world, f, args...)`: the world comes before the function
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            return common_apply_latest_augfwd(3, B, orig, gutils, normalR, shadowR, tapeR; world = orig.operands[3])
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            return common_newstructv_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            return common_f_tuple_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if OPAQUE_CLOSURES_DIFFERENTIATED && in(name, ("ijl_new_opaque_closure_jlcall", "jl_new_opaque_closure_jlcall"))
            return common_new_opaque_closure_augfwd(OPAQUE_CLOSURE_CAPTURES_OFFSET, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield", "ijl_f_getglobal", "jl_f_getglobal"))
            return common_jl_getfield_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            return common_setfield_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            return common_apply_iterate_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            return common_f_svec_ref_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return common_newtask_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            return common_finalizer_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in aug_forward for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in aug_forward for " * string(orig),
            EnzymeRuntimeException
        )
    end

    newo = new_from_original(gutils, orig)

    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if unsafe_load(shadowR) != C_NULL
        t_shadow1 = if normal !== nothing
            normal
        else
            LLVM.null(orig.value_type)
        end
        t_shadow = t_shadow1
        width = get_width(gutils)
        if width != 1
            t_shadow = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, t_shadow1.value_type)),
            )
            for idx in 1:width
                t_shadow = insert_value!(B, t_shadow, t_shadow1, idx - 1)
            end
        end
        unsafe_store!(shadowR, t_shadow.ref)
    end

    return false
end

@register_rev function jlcall_rev(B, orig, gutils, tape)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            common_generic_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            common_apply_latest_rev(2, B, orig, gutils, tape)
            return nothing
        end
        # `invoke_in_world(world, f, args...)`: the world is on the tape
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            common_apply_latest_rev(3, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            common_newstructv_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            common_f_tuple_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if OPAQUE_CLOSURES_DIFFERENTIATED && in(name, ("ijl_new_opaque_closure_jlcall", "jl_new_opaque_closure_jlcall"))
            common_new_opaque_closure_rev(OPAQUE_CLOSURE_CAPTURES_OFFSET, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield", "ijl_f_getglobal", "jl_f_getglobal"))
            common_jl_getfield_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            common_setfield_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            common_apply_iterate_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            common_f_svec_ref_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return nothing
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            common_finalizer_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return nothing
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in reverse for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in reverse for " * string(orig),
            EnzymeRuntimeException
        )
    end

    return nothing
end

@register_diffuse function jlcall_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    if mode != API.DEM_ReverseModeGradient && mode != API.DEM_ReverseModeCombined
        return (false, true)
    end
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_f_getfield", "jl_f_getfield"))
            return common_jl_getfield_diffuse(2, orig, gutils, val, isshadow, mode)
        end
    end
    return (false, true)
end

@register_fwd function jlcall2_fwd(B, orig, gutils, normalR, shadowR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            return common_invoke_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return false
end

@register_aug function jlcall2_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            return common_invoke_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return false
end

@register_rev function jlcall2_rev(B, orig, gutils, tape)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            common_invoke_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return nothing
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return nothing
end


@register_fwd function noop_fwd(B, orig, gutils, normalR, shadowR)
    return true
end

@register_aug function noop_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return true
end

@register_fwd function constant_storage_fwd(B, orig, gutils, normalR, shadowR)
    check_constant_storage!(B, gutils, orig)
    return true
end

@register_aug function constant_storage_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    check_constant_storage!(B, gutils, orig)
    return true
end

@register_rev function constant_storage_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function overwritten_read_fwd(B, orig, gutils, normalR, shadowR)
    check_overwritten_reads!(B, gutils, orig)
    return true
end

@register_aug function overwritten_read_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    check_overwritten_reads!(B, gutils, orig)
    return true
end

@register_rev function overwritten_read_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function range_note_fwd(B, orig, gutils, normalR, shadowR)
    keep_range_note!(B, gutils, orig)
    return true
end

@register_aug function range_note_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    keep_range_note!(B, gutils, orig)
    return true
end

@register_rev function range_note_rev(B, orig, gutils, tape)
    drop_range_note!(gutils, orig)
    return nothing
end

# The reverse pass makes no notes, so the tape holds nothing for them.
@register_diffuse function range_note_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    return (false, false)
end

@register_aug function lost_update_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    raise_unknown_update!(B, orig)
    noted = note_lost_shadows!(B, gutils, orig)
    noted === nothing || unsafe_store!(tapeR, noted.ref)
    return true
end

@register_rev function lost_update_rev(B, orig, gutils, tape)
    check_lost_update!(B, gutils, orig, tape)
    return nothing
end

@register_diffuse function lost_update_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    # Of an object, the forward pass notes the shadow and compares it with the object, also that of a function which
    # another one calls. Only that of a number is read in the reverse pass.
    object = names_object(orig)
    pass = object ? API.DEM_ReverseModePrimal : API.DEM_ReverseModeGradient
    return ((mode == pass || mode == API.DEM_ReverseModeCombined) && (isshadow || object || get_runtime_activity(gutils)), false)
end

@register_fwd function lost_shadows_fwd(B, orig, gutils, normalR, shadowR)
    match_tangents!(B, gutils, orig, false)
    return true
end

@register_aug function lost_shadows_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    match_tangents!(B, gutils, orig, true)
    return true
end

@register_rev function lost_shadows_rev(B, orig, gutils, tape)
    return nothing
end

# The distance of a data pointer from the start of its memory (`separate_data_distances!`). The shadow is the distance between the
# shadows of the two addresses. The shadow of constant data starts where the data does.
@register_fwd function distance_from_start_fwd(B, orig, gutils, normalR, shadowR)
    (is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL) && return true
    start, data = orig.operands[1], orig.operands[2]
    width = get_width(gutils)
    if is_constant_value(gutils, start) || is_constant_value(gutils, data)
        distance = call_data_distance!(B, DISTANCE_FROM_START, new_from_original(gutils, start), new_from_original(gutils, data))
        unsafe_store!(shadowR, same_in_every_lane(B, distance, width).ref)
        return true
    end
    starts, datas = invert_pointer(gutils, start, B), invert_pointer(gutils, data, B)
    if width == 1
        shadow = call_data_distance!(B, DISTANCE_FROM_START, starts, datas)
    else
        shadow = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for lane in 1:width
            distance = call_data_distance!(B, DISTANCE_FROM_START, extract_value!(B, starts, lane - 1), extract_value!(B, datas, lane - 1))
            shadow = insert_value!(B, shadow, distance, lane - 1)
        end
    end
    unsafe_store!(shadowR, shadow.ref)
    return true
end

@register_aug function distance_from_start_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    distance_from_start_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function distance_from_start_rev(B, orig, gutils, tape)
    return nothing
end

# Only the forward pass computes distances.
@register_diffuse function distance_from_start_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    return (false, isshadow)
end

@register_rev function duplicate_rev(B, orig, gutils, tape)
    origops = orig.arguments
    ops = [new_from_original(gutils, o) for o in origops]

    shadowin = invert_pointer(gutils, origops[1], B)

    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin],
        [API.VT_Primal for _ in 1:length(origops)],
        true,
        "duplicate";
        need_result = false
    )

    return nothing
end

# The shadow of a copy of constant data (repair `constant_reference_copies`).
#
# A rule makes the shadow of a copy by running the copy again on the shadow of its source.
# Constant data has no shadow, so that copies the data itself. The numbers in the copy are
# then cleared, but not the references: those of a `Vector{Vector{Float64}}` lead to the
# inner arrays of the caller, where the reverse pass would accumulate adjoints and Forward
# would read tangents. Cleared to null, they crash the first read through the shadow. Each
# has to lead to a zero-filled copy of what it refers to.
#
# With runtime activity a shadow that is the primal marks data as inactive, so there the
# copied references stay.

@static if VERSION < v"1.11-"
    const ElementStorage = Array
else
    const ElementStorage = Union{Array, GenericMemory}
end

# Whether elements of type `T` are stored with references to other objects.
elements_hold_references(@nospecialize(T))::Bool = !(isbitstype(T) || Base.isbitsunion(T))

# Replace the references in the elements `first:(first + n - 1)` of the shadow `dst`, which
# lead to constant data, by references to zero-filled copies of that data. Elements that
# share an object share its copy.
function zero_copied_references!(dst::ElementStorage, first::Int, n::Int)::Nothing
    n > 0 || return nothing
    part = similar(dst, n)
    unsafe_copyto!(part, 1, dst, first, n)
    unsafe_copyto!(dst, first, make_zero(part), 1, n)
    return nothing
end
zero_copied_references!(dst::ElementStorage)::Nothing = zero_copied_references!(dst, 1, length(dst))

# The same for the `n` elements from `address` on.
zero_copied_references_at!(dst::ElementStorage, address::Int, n::Int)::Nothing =
    zero_copied_references!(dst, div(address - Int(pointer(dst)), Base.elsize(typeof(dst))) + 1, n)

# Clear the elements of `dst`, a shadow that holds a copy of constant data and whose element
# type is only known at run time.
function zero_copied_elements!(dst::ElementStorage, runtime_activity::Bool)::Nothing
    T = eltype(dst)
    if !elements_hold_references(T)
        GC.@preserve dst ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), pointer(dst), 0, sizeof(dst))
    elseif !(runtime_activity && !Base.allocatedinline(T))
        zero_copied_references!(dst)
    end
    return nothing
end

function post_copy_zero_references(B, callv, _, _)
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, zero_copied_references!), callv])
    return nothing
end

post_copy_keep_references(_, _, _, _) = nothing

function post_copy_zero_elements(B, callv, _, _)
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, zero_copied_elements!), callv, unsafe_to_llvm(B, false)])
    return nothing
end

function post_copy_zero_elements_runtime_activity(B, callv, _, _)
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, zero_copied_elements!), callv, unsafe_to_llvm(B, true)])
    return nothing
end

# How a rule clears the shadow of a copy of constant data that an `Array` or `Memory` of type
# `arty` holds. `clear_bytes` does it for elements without references.
function clear_constant_copy(gutils::GradientUtils, found::Bool, @nospecialize(arty), clear_bytes::Function)::Function
    runtime_activity = get_runtime_activity(gutils)
    if !found || !isconcretetype(arty)
        return runtime_activity ? post_copy_zero_elements_runtime_activity : post_copy_zero_elements
    end
    T = eltype(arty)
    elements_hold_references(T) || return clear_bytes
    # Data that no derivative can reach is its own shadow.
    guaranteed_const_nongen(T, enzyme_world()) && return post_copy_keep_references
    runtime_activity && !Base.allocatedinline(T) && return post_copy_keep_references
    return post_copy_zero_references
end

# After a runtime copy of references between arrays or memories, called with `args`: the
# shadow of the destination, the address of its first copied element there, the same two of
# the source, and the number of elements.
function post_reference_copy(B, _, args, _)
    address = args[2]
    T_int = LLVM.IntType(8 * sizeof(Int))
    isa(address.value_type, LLVM.PointerType) && (address = ptrtoint!(B, address, T_int))
    emit_apply_generic!(
        B, LLVM.Value[
            unsafe_to_llvm(B, zero_copied_references_at!), args[1],
            emit_box_int64!(B, address), emit_box_int64!(B, args[5]),
        ]
    )
    return nothing
end

function post_arraycopy_memset(B, callv, _, _)
    i8 = LLVM.IntType(8)
    algn = 0

    elSize = get_array_elsz(B, callv)
    elSize = LLVM.zext!(B, elSize, LLVM.IntType(8 * sizeof(Csize_t)))
    len = get_array_len(B, callv)
    length = LLVM.mul!(B, len, elSize)

    LLVM.memset!(
        B,
        get_array_data(B, callv),
        LLVM.ConstantInt(i8, 0, false),
        length,
        algn,
    )
    return nothing
end

@register_fwd function arraycopy_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)

    shadowres =
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))

    found, arty, byref = abs_typeof(origops[1], enzyme_ctx)

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin],
        [API.VT_Shadow],
        false,
        "arraycopy";
        postprocess_const = clear_constant_copy(gutils, found, arty, post_arraycopy_memset)
    )::LLVM.Value #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

# Optionally takes a length if requested
# If this is a memory, pass memoryptr=<underlying data>
function arraycopy_common(fwd, B, orig, @nospecialize(shadowsrc), gutils, @nospecialize(shadowdst), enzyme_ctx::EnzymeContext; len = nothing, memoryptr = nothing)
    memory = memoryptr != nothing
    primalsrc = shadowsrc
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    needsPrimal = needsPrimalP[] != 0
    needsShadow = needsShadowP[] != 0
    if !needsShadow
        return nothing
    end

    if !fwd
        shadowdst = invert_pointer(gutils, orig, B)
    end

    tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils, orig))
    mod = orig.parent.parent.parent
    dl = string(mod.datalayout)
    # memory stores the data pointer after a length
    if memory
        API.EnzymeTypeTreeLookupEq(tt, 2 * sizeof(Int), dl)
        API.EnzymeTypeTreeShiftIndiciesEq(tt, dl, sizeof(Int), sizeof(Int), 0)
    else
        API.EnzymeTypeTreeLookupEq(tt, sizeof(Int), dl)
    end
    data0!(tt)
    ct = API.EnzymeTypeTreeInner0(tt)

    if ct == API.DT_Unknown
        # analyzer = API.EnzymeGradientUtilsTypeAnalyzer(gutils)
        # ip = API.EnzymeTypeAnalyzerToString(analyzer)
        # sval = Base.unsafe_string(ip)
        # API.EnzymeStringFree(ip)
        emit_error(
            B,
            orig,
            "Enzyme: Unknown concrete type in arraycopy_common. tt: " * string(tt) * " " * string(orig) * " " * string(abs_typeof(orig, enzyme_ctx)),
        )
        return nothing
    end

    @assert ct != API.DT_Unknown
    ctx = orig.context
    secretty = API.EnzymeConcreteTypeIsFloat(ct)

    actualOp = new_from_original(gutils, shadowsrc)
    if fwd
        B0 = B
    elseif typeof(actualOp) <: LLVM.Argument
        B0 = LLVM.IRBuilder()
        position!(
            B0,
            LLVM.at_begin(new_from_original(gutils, orig.parent.parent.entry)),
        )
    else
        B0 = LLVM.IRBuilder()
        nextInst = actualOp.next
        while isa(nextInst, LLVM.PHIInst)
            nextInst = nextInst.next
        end
        if len != nothing
            nextInst = new_from_original(gutils, orig)
        end
        position!(B0, LLVM.before(nextInst))
    end

    elSize = if memory
        get_memory_elsz(B0, actualOp, enzyme_ctx)
    else
        get_array_elsz(B0, actualOp)
    end

    elSize = LLVM.zext!(B0, elSize, LLVM.IntType(8 * sizeof(Csize_t)))

    if len == nothing
        if memory
            len = get_memory_len(B0, actualOp, enzyme_ctx)
        else
            len = get_array_len(B0, actualOp)
        end
    elseif !fwd
        # len = lookup_value(gutils, len, B)
    end

    if memory
        length = LLVM.mul!(B0, len, elSize)
    else
        length = LLVM.mul!(B0, len, elSize)
    end

    isVolatile = LLVM.ConstantInt(LLVM.IntType(1), 0)

    # forward pass copy already done by underlying call
    allowForward = false
    intrinsic = LLVM.Intrinsic("llvm.memcpy").id

    if !fwd
        shadowdst = lookup_value(gutils, shadowdst, B)
    end


    lookup_src = true

    if memory
        if fwd
            lookup_src = false
            shadowsrc = invert_pointer(gutils, memoryptr, B)
            primalsrc = new_from_original(gutils, memoryptr)
        else
            shadowsrc = invert_pointer(gutils, shadowsrc, B)
            primalsrc = new_from_original(gutils, primalsrc)
            shadowsrc = lookup_value(gutils, shadowsrc, B)
            if get_runtime_activity(gutils)
                primalsrc = lookup_value(gutils, primalsrc, B)
            end
        end
    else
        shadowsrc = invert_pointer(gutils, shadowsrc, B)
        primalsrc = new_from_original(gutils, primalsrc)
        if !fwd
            shadowsrc = lookup_value(gutils, shadowsrc, B)
            if get_runtime_activity(gutils)
                primalsrc = lookup_value(gutils, primalsrc, B)
            end
        end
    end

    width = get_width(gutils)

    # Zero the copy in the forward pass.
    #   initshadow = 2.0
    #   dres = copy(initshadow) # 2.0
    #
    #   This needs to be inserted
    #   memset(dres, 0, ...)
    #
    #   # removed return res[1]
    #   dres[1] += differeturn
    #   dmemcpy aka initshadow += dres
    algn = 0
    i8 = LLVM.IntType(8)

    shadowsrcs = LLVM.Value[]
    shadowdsts = LLVM.Value[]

    # src already has done the lookup from the argument
    primalsrc0 = if get_runtime_activity(gutils)
        if lookup_src
            if memory
                # TODO this may not be at the same offset as the start of the copy, e.g. get_memory_data(src) != memoryptr
                get_memory_data(B, primalsrc)
            else
                get_array_data(B, primalsrc)
            end
        else
            inttoptr!(B, primalsrc, LLVM.PointerType(LLVM.IntType(8)))
        end
    else
        primalsrc
    end

    for i in 1:width

        evsrc = if width == 1
            shadowsrc
        else
            extract_value!(B, shadowsrc, i - 1)
        end
        evdst = if width == 1
            shadowdst
        else
            extract_value!(B, shadowdst, i - 1)
        end

        # src already has done the lookup from the argument
        shadowsrc0 = if lookup_src
            if memory
                # TODO this may not be at the same offset as the start of the copy, e.g. get_memory_data(src) != memoryptr
                get_memory_data(B, evsrc)
            else
                get_array_data(B, evsrc)
            end
        else
            inttoptr!(B, evsrc, LLVM.PointerType(LLVM.IntType(8)))
        end

        shadowdst0 = if memory
            get_memory_data(B, evdst)
        else
            get_array_data(B, evdst)
        end

        if fwd && secretty != nothing
            LLVM.memset!(B, shadowdst0, LLVM.ConstantInt(i8, 0, false), length, algn)
        end

        push!(shadowsrcs, shadowsrc0)
        push!(shadowdsts, shadowdst0)
    end

    for i in 1:width
        shadowsrc0 = shadowsrcs[i]
        shadowdst0 = shadowdsts[i]

        API.sub_transfer(
            gutils,
            fwd ? API.DEM_ReverseModePrimal : API.DEM_ReverseModeGradient,
            secretty,
            intrinsic,
            1,
            1,
            0,
            false,
            shadowdst0,
            nothing,
            false,
            shadowsrc0,
            primalsrc0,
            length,
            isVolatile,
            orig,
            allowForward,
            !fwd,
        ) #=shadowsLookedUp=#
    end

    return nothing
end

@register_aug function arraycopy_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end
    arraycopy_fwd(B, orig, gutils, normalR, shadowR)

    origops = orig.operands

    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        shadowres = LLVM.Value(unsafe_load(shadowR))
        numbers = numbers_in_new_copy(orig)
        if numbers === nothing
            copies_unknown_numbers(orig) && emit_unknown_numbers_error(B, orig)
            arraycopy_common(true, B, orig, origops[1], gutils, shadowres, enzyme_ctx)
        else
            clear_stored_numbers!(B, gutils, orig, shadowres, numbers, false)
        end
    end

    return false
end

@register_rev function arraycopy_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    origops = orig.operands
    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        numbers = numbers_in_new_copy(orig)
        numbers === nothing && (numbers = numbers_of_one_type(gutils, orig))
        if numbers === nothing
            arraycopy_common(false, B, orig, origops[1], gutils, nothing, enzyme_ctx)
        else
            give_new_copy!(B, gutils, orig, numbers, false)
        end
    end

    return nothing
end

function post_genericmemcpy_memset(B, callv, args, _)
    enzyme_ctx = enzyme_context()
    _, _, len = args

    elSize = get_memory_elsz(B, callv, enzyme_ctx)
    elSize = LLVM.zext!(B, elSize, LLVM.IntType(8 * sizeof(Csize_t)))
    length = LLVM.mul!(B, len, elSize)

    i8 = LLVM.IntType(8)
    algn = 0

    return LLVM.memset!(
        B,
        get_memory_data(B, callv),
        LLVM.ConstantInt(i8, 0, false),
        length,
        algn,
    )
end

@register_fwd function genericmemory_copy_slice_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)
    shadowdata = invert_pointer(gutils, origops[2], B)
    len = new_from_original(gutils, origops[3])


    found, arty, byref = abs_typeof(origops[1], enzyme_ctx)

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin, shadowdata, len],
        [API.VT_Shadow, API.VT_Shadow, API.VT_Primal],
        false,
        "genericmemory_copy_slice";
        postprocess_const = clear_constant_copy(gutils, found, arty, post_genericmemcpy_memset)
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function genericmemory_copy_slice_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end
    genericmemory_copy_slice_fwd(B, orig, gutils, normalR, shadowR)

    origops = orig.operands

    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        shadowres = LLVM.Value(unsafe_load(shadowR))

        numbers = numbers_in_new_copy(orig)
        if numbers === nothing
            copies_unknown_numbers(orig) && emit_unknown_numbers_error(B, orig)
            len = new_from_original(gutils, origops[3])
            memoryptr = origops[2]
            arraycopy_common(true, B, orig, origops[1], gutils, shadowres, enzyme_ctx; len, memoryptr)
        else
            clear_stored_numbers!(B, gutils, orig, shadowres, numbers, true)
        end
    end

    return false
end

@register_rev function genericmemory_copy_slice_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    origops = orig.operands
    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        numbers = numbers_in_new_copy(orig)
        if numbers === nothing
            len = new_from_original(gutils, origops[3])
            memoryptr = origops[2]
            arraycopy_common(false, B, orig, origops[1], gutils, nothing, enzyme_ctx; len, memoryptr)
        else
            give_new_copy!(B, gutils, orig, numbers, true)
        end
    end

    return nothing
end


@register_fwd function genericmemory_slice_fwd(B, orig, gutils, normalR, shadowR)
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)
    shadowdata = invert_pointer(gutils, origops[2], B)
    len = new_from_original(gutils, origops[3])

    i8 = LLVM.IntType(8)
    algn = 0

    shadowres =
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
    for idx in 1:width
        ev = if width == 1
            shadowin
        else
            extract_value!(B, shadowin, idx - 1)
        end
        ev2 = if width == 1
            shadowdata
        else
            extract_value!(B, shadowdata, idx - 1)
        end
        callv = call_samefunc_with_inverted_bundles!(
            B,
            gutils,
            orig,
            [ev, ev2, len],
            [API.VT_Shadow, API.VT_Shadow, API.VT_Primal],
            false,
        ) #=lookup=#
        if is_constant_value(gutils, origops[1])
            emit_error(B, orig, "ijl_genericmemory_slice memory argument (1st arg) was constant but return was active")
        end
        if is_constant_value(gutils, origops[2])
            emit_error(B, orig, "ijl_genericmemory_slice ptr argument (2nd arg) was constant but return was active")
        end
        if get_runtime_activity(gutils)
            prev = new_from_original(gutils, orig)
            callv = LLVM.select!(
                B,
                LLVM.icmp!(
                    B,
                    LLVM.IntPredicate.NE,
                    ev,
                    new_from_original(gutils, origops[1]),
                ),
                callv,
                prev,
            )
            if idx == 1
                API.moveBefore(prev, callv, B)
            end
        end
        shadowres = if width == 1
            callv
        else
            insert_value!(B, shadowres, callv, idx - 1)
        end
    end

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function genericmemory_slice_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return genericmemory_slice_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function genericmemory_slice_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function arrayreshape_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    if unsafe_load(shadowR) != C_NULL
        origops = orig.operands
        if is_constant_value(gutils, origops[2])
            emit_error(B, orig, "Enzyme: reshape array has active return, but inactive input")
        end

        width = get_width(gutils)

        shadowin = invert_pointer(gutils, origops[2], B)

        args = LLVM.Value[
            new_from_original(gutils, origops[1]),
            shadowin,
            new_from_original(gutils, origops[3]),
        ]

        shadowres = batch_call_same_with_inverted_arg_if_active!(
            B,
            gutils,
            orig,
            args,
            [API.VT_Primal, API.VT_Shadow, API.VT_Primal],
            false,
            "arrayreshape";
            cmpidx = 2
        ) #=lookup=#
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function arrayreshape_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    needed = unsafe_load(shadowR) != C_NULL
    constant = arrayreshape_fwd(B, orig, gutils, normalR, shadowR)
    @static if VERSION < v"1.11-"
        needed && !constant && mark_reshaped_shadows!(B, gutils, orig, LLVM.Value(unsafe_load(shadowR)))
    end
    return constant
end

@register_rev function arrayreshape_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function gcloaded_fwd(B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0)
        return true
    end

    origops = orig.operands
    if is_constant_value(gutils, origops[1])
        emit_error(B, orig, "Enzyme: gcloaded has active return, but inactive input(1)")
    end
    if is_constant_value(gutils, origops[2])
        emit_error(B, orig, "Enzyme: gcloaded has active return, but inactive input(2)")
    end

    width = get_width(gutils)

    shadowin1 = invert_pointer(gutils, origops[1], B)
    shadowin2 = invert_pointer(gutils, origops[2], B)
    args = LLVM.Value[
        shadowin1,
        shadowin2,
    ]
    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        [API.VT_Shadow, API.VT_Shadow],
        false,
        "gcloaded",
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)

    return false
end

@register_aug function gcloaded_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    gcloaded_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function gcloaded_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function boxfloat_fwd(B, orig, gutils, normalR, shadowR)
    width = get_width(gutils)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    flt = first(orig.operands).value_type
    shadowsin = LLVM.Value[invert_pointer(gutils, first(orig.operands), B)]
    if width == 1
        shadowres = LLVM.call!(B, orig.called_type, orig.called_operand, shadowsin)
        shadowres.callconv = orig.callconv
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            args = LLVM.Value[extract_value!(B, s, idx - 1) for s in shadowsin]
            tmp = LLVM.call!(B, orig.called_type, orig.called_operand, args)
            tmp.callconv = orig.callconv
            shadowres = insert_value!(B, shadowres, tmp, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function boxfloat_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    width = get_width(gutils)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    flt = first(orig.operands).value_type
    TT = tape_type(flt)

    if width == 1
        obj = emit_allocobj!(B, Base.RefValue{TT})
        o2 = bitcast!(B, obj, LLVM.PointerType(flt, obj.value_type.addrspace))
        store!(B, ConstantFP(flt, 0.0), o2)
        shadowres = obj
    else
        # Each lane's shadow is a box, so the batched shadow is an array of
        # the call's (boxed pointer) result type, not of the unboxed float.
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            obj = emit_allocobj!(B, Base.RefValue{TT})
            o2 = bitcast!(B, obj, LLVM.PointerType(flt, obj.value_type.addrspace))
            store!(B, ConstantFP(flt, 0.0), o2)
            shadowres = insert_value!(B, shadowres, obj, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function boxfloat_rev(B, orig, gutils, tape)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return nothing
    end

    width = get_width(gutils)
    ip = lookup_value(gutils, invert_pointer(gutils, orig, B), B)
    flt = first(orig.operands).value_type
    if width == 1
        ipc = bitcast!(B, ip, LLVM.PointerType(flt, orig.value_type.addrspace))
        ld = load!(B, flt, ipc)
        store!(B, ConstantFP(flt, 0.0), ipc)
        if !is_constant_value(gutils, first(orig.operands))
            API.EnzymeGradientUtilsAddToDiffe(gutils, first(orig.operands), ld, B, flt)
        end
    else
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, flt)))
        for idx in 1:width
            ipc = extract_value!(B, ip, idx - 1)
            ipc = bitcast!(B, ipc, LLVM.PointerType(flt, orig.value_type.addrspace))
            ld = load!(B, flt, ipc)
            store!(B, ConstantFP(flt, 0.0), ipc)
            shadowres = insert_value!(B, shadowres, ld, idx - 1)
        end
        if !is_constant_value(gutils, first(orig.operands))
            API.EnzymeGradientUtilsAddToDiffe(gutils, first(orig.operands), shadowres, B, flt)
        end
    end
    return nothing
end

@register_fwd function eqtableget_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig)
        return true
    end

    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_eqtable_get")

    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

function error_if_active(::Type{T}) where {T}
    areg = active_reg_nothrow(T)
    if areg == ActiveState || areg == MixedState
        throw(
            AssertionError("Found unhandled active variable in tuple splat, jl_eqtable $T"),
        )
    end
    return nothing
end

@register_aug function eqtableget_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return true
    end

    mode = get_mode(gutils)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)

    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        mode,
    )
    if needsShadowP[] == 0
        return false
    end

    mod = orig.parent.parent.parent

    width = get_width(gutils)

    origh, origkey, origdflt = orig.arguments

    if is_constant_value(gutils, origh)
        emit_error(
            B,
            orig,
            "Enzyme: Not yet implemented constant table in jl_eqtable_get " *
                string(origh) *
                " " *
                string(orig) *
                " result: " *
                string(absint(orig, enzyme_ctx)) *
                " " *
                string(abs_typeof(orig, enzyme_ctx, true)) *
                " dict: " *
                string(absint(origh, enzyme_ctx)) *
                " " *
                string(abs_typeof(origh, enzyme_ctx, true)) *
                " key " *
                string(absint(origkey, enzyme_ctx)) *
                " " *
                string(abs_typeof(origkey, enzyme_ctx, true)) *
                " dflt " *
                string(absint(origdflt, enzyme_ctx)) *
                " " *
                string(abs_typeof(origdflt, enzyme_ctx, true)),
        )
    end

    shadowh = invert_pointer(gutils, origh, B)

    shadowdflt = if is_constant_value(gutils, origdflt)
        shadowdflt2 = julia_error(
            "Mixed activity for default of jl_eqtable_get " *
                string(orig) *
                " " *
                string(origdflt),
            orig.ref,
            API.ET_MixedActivityError,
            gutils.ref,
            origdflt.ref,
            B.ref,
            enzyme_ctx,
        )
        if shadowdflt2 != C_NULL
            LLVM.Value(shadowdflt2)
        else
            nop = new_from_original(gutils, origdflt)
            if width == 1
                nop
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, nop.value_type))
                shadowm = LLVM.UndefValue(ST)
                for j in 1:width
                    shadowm = insert_value!(B, shadowm, nop, j - 1)
                end
                shadowm
            end
        end
    else
        invert_pointer(gutils, origdflt, B)
    end

    newvals = API.CValueType[API.VT_Shadow, API.VT_Primal, API.VT_Shadow]

    function post_err_if_active(B, cal, args)
        enzyme_ctx = enzyme_context()
        emit_apply_generic!(
            B,
            LLVM.Value[unsafe_to_llvm(B, error_if_active), emit_jltypeof!(B, cal, enzyme_ctx)],
        )
    end

    newops = LLVM.Value[
        shadowh,
        new_from_original(gutils, origkey),
        shadowdflt,
    ]
    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        newops,
        newvals,
        false,
        "eqtableget",
    )

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function eqtableget_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function eqtableput_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_eqtable_put")
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

function eqtable_shadow_active(B, args)
    enzyme_ctx = enzyme_context()
    _, _, shadowval, _ = args
    emit_apply_generic!(
        B,
        LLVM.Value[unsafe_to_llvm(B, error_if_active), emit_jltypeof!(B, shadowval, enzyme_ctx)],
    )
    return nothing
end

@register_aug function eqtableput_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)

    origh, origkey, origval, originserted = orig.arguments

    @assert !is_constant_value(gutils, origh)

    shadowh = invert_pointer(gutils, origh, B)
    shadowval = invert_pointer(gutils, origval, B)

    shadowval = if is_constant_value(gutils, origval)
        shadowdflt2 = julia_error(
            "Mixed activity for val of jl_eqtable_put " *
                string(orig) *
                " " *
                string(origval),
            orig.ref,
            API.ET_MixedActivityError,
            gutils.ref,
            origval.ref,
            B.ref,
            enzyme_ctx,
        )
        if shadowdflt2 != C_NULL
            LLVM.Value(shadowdflt2)
        else
            nop = new_from_original(gutils, origval)
            if width == 1
                nop
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, nop.value_type))
                shadowm = LLVM.UndefValue(ST)
                for j in 1:width
                    shadowm = insert_value!(B, shadowm, nop, j - 1)
                end
                shadowm
            end
        end
    else
        invert_pointer(gutils, origval, B)
    end

    mod = orig.parent.parent.parent

    newvals = API.CValueType[API.VT_Shadow, API.VT_Primal, API.VT_Shadow, API.VT_None]

    newops = LLVM.Value[
        shadowh,
        new_from_original(gutils, origkey),
        shadowval,
        LLVM.null(originserted.value_type),
    ]

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B, gutils, orig, newops, newvals, false, "eqtableput";
        preprocess = eqtable_shadow_active
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function eqtableput_rev(B, orig, gutils, tape)
    return nothing
end


@register_fwd function idtablerehash_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_idtable_rehash")

    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

@register_aug function idtablerehash_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_idtable_rehash",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

@register_rev function idtablerehash_rev(B, orig, gutils, tape)
    emit_error(B, orig, "Enzyme: Not yet implemented reverse for jl_idtable_rehash")
    return nothing
end

@register_fwd function jl_array_grow_end_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    args = LLVM.Value[shadowin]
    valTys = API.CValueType[API.VT_Shadow]
    # How many elements, and before that their position for the calls that take one.
    for op in orig.arguments[2:end]
        push!(args, new_from_original(gutils, op))
        push!(valTys, API.VT_Primal)
    end
    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        valTys,
        false,
        "array_grow_end";
        need_result = false
    ) #=lookup=#
    return false
end

function pre_shadow_array_grow!(B, args)
    anti, inc = args

    idx = get_array_nrows(B, anti)

    return idx
end

function post_shadow_array_grow!(B, _, args, pre)
    al = 0
    anti, inc = args

    idx = pre

    i8 = LLVM.IntType(8)

    elsz = zext!(B, get_array_elsz(B, anti), idx.value_type)
    off = mul!(B, idx, elsz)
    tot = mul!(B, inc, elsz)

    toset = get_array_data(B, anti)
    toset = gep!(B, i8, toset, LLVM.Value[off])
    return mcall = LLVM.memset!(B, toset, LLVM.ConstantInt(i8, 0, false), tot, al)

end

@static if VERSION < v"1.11-"
    # How the grow `orig` calls the helpers of src/rules/array_grow_storage.jl, decided the same
    # way in its augmented forward pass and its reverse pass. `nothing`: not at all, for a vector
    # whose element type is known and holds no numbers inline, or is a bits union, which the helpers
    # never move. Its type `T`: call
    # them compiled for `T`, with no run-time dispatch; `Vector` where the element type is not
    # known. `Any`: through `jl_apply_generic`, where an outer derivative may differentiate this
    # one (`enzyme_no_tape_arena`): that differentiates them where they run, rather than
    # compiling their derivatives whether a vector moves or not.
    function grown_shadow_relocation(B::LLVM.IRBuilder, orig::LLVM.CallInst, vector::LLVM.Value = orig.operands[1])
        found, P, _ = abs_typeof(vector, enzyme_context())
        T = grown_vector_type(found ? P : Any)
        T isa DataType && !isbitstype(eltype(T)) && !Interpreter.holds_references(eltype(T)) && return nothing
        mod = LLVM.parent(LLVM.parent(B.insert_block))
        haskey(LLVM.flags(mod), "enzyme_no_tape_arena") && return Any
        # An outer derivative that imports this one gets a variant that calls the helpers
        # dynamically (see `uses_tape_arena`): a batched forward rule has no valid layout for
        # an argument of the abstract type `Vector` (`BatchDuplicated{Vector, 2}`).
        found && P == T || mark_tracked_tape_pool!(mod, "enzyme_grown_shadow_slot")
        return T
    end

    # As `grown_shadow_relocation`, but also for vectors of nothing but references.
    function hinted_vector_type(B::LLVM.IRBuilder, orig::LLVM.CallInst)
        T = grown_shadow_relocation(B, orig)
        return T === nothing ? grown_vector_type(abs_typeof(orig.operands[1], enzyme_context())[2]) : T
    end

    # `orig` makes an array that shares the memory of another one, and `shadows` are its shadows. If it is a vector, it can get
    # memory of its own later (see `mark_reshaped_shadow!`).
    function mark_reshaped_shadows!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, shadows::LLVM.Value)
        # Enzyme has emitted an error, or the array is its own shadow.
        is_constant_value(gutils, orig.operands[2]) && return nothing
        found, P, _ = abs_typeof(orig, enzyme_context())
        found && typeintersect(P, Vector) === Union{} && return nothing
        if found && P isa DataType
            (isempty(all_number_places(eltype(P))) || Interpreter.holds_references(eltype(P))) && return nothing
        end
        T = grown_shadow_relocation(B, orig, orig)
        T === nothing && return nothing
        primal = new_from_original(gutils, orig)
        # The calls below read the new array. With runtime activity, it already comes before its shadow.
        get_runtime_activity(gutils) || API.moveBefore(primal, shadows, B)
        width = get_width(gutils)
        for lane in 1:width
            shadow = width == 1 ? shadows : extract_value!(B, shadows, lane - 1)
            grown_shadow_helper_call!(B, gutils, T, mark_reshaped_shadow!, Any[T, T], LLVM.Value[shadow, primal])
        end
        return nothing
    end

    # Before a deletion: let the shadow have memory of its own if it shares its memory (see `relocate_grown_shadow!`).
    own_shared_storage!(B, gutils, @nospecialize(T), shadow, primal, lane::Integer, earlier)::LLVM.Value = grown_shadow_helper_call!(
        B, gutils, T, relocate_grown_shadow!, Any[T, T, Int, Int, GrownShadowStorage],
        LLVM.Value[shadow, primal, LLVM.ConstantInt(Int64(0)), LLVM.ConstantInt(Int64(lane)), earlier],
    )

    # Before a deletion of `removed` elements: the shadow is as long as the primal and no longer holds derivatives for them.
    function hide_removed_seeds!(B, gutils, @nospecialize(T), shadow, primal, removed)
        if typeintersect(T, LegacyWorkspaceVector) !== Union{}
            grown_shadow_helper_call!(B, gutils, T, trim_workspace!, Any[T, T], LLVM.Value[shadow, primal])
        end
        if keeps_output_seeds(T)
            require_growth_frame!(LLVM.parent(LLVM.parent(B.insert_block)))
            grown_shadow_helper_call!(B, gutils, T, hides_seeds(T), Any[T, T, Int], LLVM.Value[shadow, primal, removed])
        end
        return nothing
    end

    # Whether the vector of `grown_shadow_relocation` can have elements for `save_deleted_elements`.
    saves_deleted_elements(@nospecialize(T))::Bool =
        T !== nothing && (T === Any || T === Vector || Interpreter.holds_references(eltype(T)))

    # The type of a vector that `jl_array_grow_end` grows, read from a place of type `T`. Only a
    # `Vector` grows, so the other types the place can hold do not matter: a vector read from a
    # `Ref{Union{Nothing, Vector{Float64}}}` is a `Vector{Float64}`. `Vector` where more than one
    # vector type is left.
    function grown_vector_type(@nospecialize(T::Type))::Type
        V = typeintersect(T, Vector)
        return V isa DataType ? V : Vector
    end

    # A slot such as Union{Vector{Float32}, Vector{Float64}} can leave
    # only Vector in the LLVM call's signature. Narrow the element type
    # before the seed helper indexes the vector, to avoid boxing each entry.
    # `F` is for vectors of numbers, `G` for those of other elements.
    struct SeedChange{F, G} end
    function (::SeedChange{F, G})(shadow, primal, n::Int) where {F, G}
        shadow === primal && return nothing
        if shadow isa Vector{Float64}
            F(shadow, nothing, n)
        elseif shadow isa Vector{Float32}
            F(shadow, nothing, n)
        elseif shadow isa Vector{Float16}
            F(shadow, nothing, n)
        else
            G(Base.inferencebarrier(shadow), n)
        end
        return nothing
    end
    hides_seeds(@nospecialize(T)) = T === Vector ? SeedChange{hide_output_seeds!, hide_record_seeds!}() : hide_output_seeds!
    restores_seeds(@nospecialize(T)) = T === Vector ? SeedChange{restore_output_seeds!, restore_record_seeds!}() : restore_output_seeds!

    # Whether the elements of the vector of `grown_shadow_relocation` can hold numbers. Its shadow can then hold derivatives before
    # the call, for the elements at the end of it.
    keeps_output_seeds(@nospecialize(T))::Bool = T !== nothing && !enzyme_context().without_growth_frame &&
        (T === Any || T === Vector || !isempty(all_number_places(eltype(T))))

    # An outer derivative differentiates a direct call of a helper with its forward rule
    # (src/rules/array_grow_storage.jl), which needs every parameter: keep dead-argument
    # elimination from dropping one the derivative passes as a constant (the first lane's
    # `NO_GROWN_SHADOW_STORAGE`). `nested_codegen!` returns a declaration; the definition it is
    # linked to later is in a module of `modules_to_link` and must carry the mark too.
    function preserve_grown_shadow_helper!(decl::LLVM.Function)
        mark_preserve_primal!(decl)
        name = LLVM.name(decl)
        for m in enzyme_context().modules_to_link
            haskey(LLVM.functions(m), name) && mark_preserve_primal!(LLVM.functions(m)[name])
        end
        return nothing
    end

    function mark_preserve_primal!(fn::LLVM.Function)
        if !haskey(fn.function_attributes, PRESERVEPRIMAL_ATTR_KIND)
            push!(fn.function_attributes, StringAttribute(PRESERVEPRIMAL_ATTR_KIND, "*"))
        end
        return nothing
    end

    # Call the helper `f` with `args` of the Julia types `types`: compiled for those types where
    # `T` (from `grown_shadow_relocation`) is a vector type and the compiled code takes each
    # argument as given, else through `jl_apply_generic`, with the integers boxed.
    function grown_shadow_helper_call!(
            B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(T), @nospecialize(f),
            types::Vector{Any}, args::Vector{LLVM.Value},
        )::LLVM.Value
        if T !== Any
            mod = LLVM.parent(LLVM.parent(B.insert_block))
            callee = nested_codegen!(get_mode(gutils), mod, f, Tuple{types...})
            preserve_grown_shadow_helper!(callee)
            params = callee.parameters
            fits = length(params) == length(args)
            if fits
                for (arg, param) in zip(args, params)
                    pt = param.value_type
                    at = arg.value_type
                    fits &= pt == at || is_tracked_pointer(pt) && is_tracked_pointer(at)
                end
            end
            if fits
                vals = LLVM.Value[]
                for (arg, param) in zip(args, params)
                    pt = param.value_type
                    push!(vals, arg.value_type == pt ? arg : bitcast!(B, arg, pt))
                end
                return call!(B, LLVM.function_type(callee), callee, vals)
            end
        end
        vals = LLVM.Value[unsafe_to_llvm(B, f)]
        for (arg, type) in zip(args, types)
            push!(
                vals, if type === Int
                    LLVM.width(arg.value_type::LLVM.IntegerType) == 32 ? emit_box_int32!(B, arg) :
                        emit_box_int64!(B, arg)
                else
                    arg
                end
            )
        end
        return emit_apply_generic!(B, vals)
    end
end

@register_aug function jl_array_grow_end_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    ctx = orig.context


    inc = new_from_original(gutils, orig.operands[2])

    @static if VERSION < v"1.11-"
        # A shadow that must move to grow moves here, keeping the storage the reverse code
        # before the grow addresses; the reverse of the grow moves it back
        # (src/rules/array_grow_storage.jl).
        T = grown_shadow_relocation(B, orig)
        if T !== nothing
            primal = new_from_original(gutils, orig.operands[1])
            moved = unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE)
            for idx in 1:width
                shadow = width == 1 ? shadowin : extract_value!(B, shadowin, idx - 1)
                moved = grown_shadow_helper_call!(
                    B, gutils, T, relocate_grown_shadow!, Any[T, T, Int, Int, GrownShadowStorage],
                    LLVM.Value[shadow, primal, inc, LLVM.ConstantInt(Int64(idx)), moved],
                )
            end
            unsafe_store!(tapeR, moved.ref)
        end
    end

    args = LLVM.Value[shadowin, inc]
    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        [API.VT_Shadow, API.VT_Primal],
        false,
        "array_grow_end";
        preprocess = pre_shadow_array_grow!,
        postprocess = post_shadow_array_grow!,
        need_result = false
    ) #=lookup=#

    @static if VERSION < v"1.11-"
        if keeps_output_seeds(T)
            restore = restores_seeds(T)
            for idx in 1:width
                shadow = width == 1 ? shadowin : extract_value!(B, shadowin, idx - 1)
                grown_shadow_helper_call!(
                    B, gutils, T, restore, Any[T, T, Int], LLVM.Value[shadow, primal, inc],
                )
            end
        end
    end

    return false
end

@register_rev function jl_array_grow_end_rev(B, orig, gutils, @nospecialize(tape))
    if !is_constant_value(gutils, orig.operands[1])

        width = get_width(gutils)

        called_value = orig.called_operand
        funcT = orig.called_type
        mod = orig.parent.parent.parent
        delF, fty = get_function!(mod, "jl_array_del_end", funcT)

        shadowin = invert_pointer(gutils, orig.operands[1], B)
        shadowin = lookup_value(gutils, shadowin, B)

        offset = new_from_original(gutils, orig.operands[2])
        offset = lookup_value(gutils, offset, B)

        fval = if get_runtime_activity(gutils)
            lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        else
            nothing
        end

        endB = nothing

        restore = LLVM.Value[]
        for idx in 1:width
            args = LLVM.Value[
                shadowin,
                offset,
            ]
            if width > 1
                args[1] = extract_value!(B, args[1], idx - 1)
            end

            if get_runtime_activity(gutils) && endB === nothing
                cond = icmp!(B, LLVM.IntPredicate.NE, fval, args[1])

                currentBlock = B.insert_block
                ogname = currentBlock.name

                nextB = add_reverse_block!(gutils, currentBlock, ogname * "_active")

                endB = add_reverse_block!(gutils, nextB, ogname * "_end", true, false)

                br!(B, cond, nextB, endB)

                position!(B, LLVM.at_end(nextB))
            end

            LLVM.call!(B, fty, delF, args)
            push!(restore, args[1])
        end

        @static if VERSION < v"1.11-"
            # Put a shadow the augmented forward moved back on its old storage, with the
            # retained elements' adjoints (src/rules/array_grow_storage.jl).
            if tape !== nothing
                T = grown_shadow_relocation(B, orig)
                for (idx, shadow) in enumerate(restore)
                    grown_shadow_helper_call!(
                        B, gutils, T === nothing ? Any : T, restore_grown_shadow!,
                        Any[T === nothing ? Any : T, Int, GrownShadowStorage],
                        LLVM.Value[shadow, LLVM.ConstantInt(Int64(idx)), tape],
                    )
                    if T !== nothing && typeintersect(T, LegacyWorkspaceVector) !== Union{} && !enzyme_context().without_growth_frame
                        require_growth_frame!(LLVM.parent(LLVM.parent(B.insert_block)))
                        primal = lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
                        grown_shadow_helper_call!(
                            B, gutils, T, track_workspace_length!, Any[T, T], LLVM.Value[shadow, primal],
                        )
                    end
                end
            end
        end

        if endB !== nothing
            br!(B, endB)
            set_reverse_block!(gutils, endB)
            position!(B, LLVM.at_end(endB))
            currentBlock = endB
        end
    end
    return nothing
end

@register_fwd function jl_array_del_end_fwd(B, orig, gutils, normalR, shadowR)
    jl_array_grow_end_fwd(B, orig, gutils, normalR, shadowR)
end

@register_aug function jl_array_del_end_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    @static if VERSION < v"1.11-"
        if !is_constant_value(gutils, orig.operands[1])
            T = grown_shadow_relocation(B, orig)
            saved = unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE)
            if T !== nothing
                shadows = invert_pointer(gutils, orig.operands[1], B)
                primal = new_from_original(gutils, orig.operands[1])
                for lane in 1:get_width(gutils)
                    shadow = get_width(gutils) == 1 ? shadows : extract_value!(B, shadows, lane - 1)
                    saved = own_shared_storage!(B, gutils, T, shadow, primal, lane, saved)
                    hide_removed_seeds!(B, gutils, T, shadow, primal, new_from_original(gutils, orig.operands[2]))
                end
            end
            if saves_deleted_elements(T)
                shadows = invert_pointer(gutils, orig.operands[1], B)
                primal, removed = new_from_original(gutils, orig.operands[1]), new_from_original(gutils, orig.operands[2])
                for lane in 1:get_width(gutils)
                    shadow = get_width(gutils) == 1 ? shadows : extract_value!(B, shadows, lane - 1)
                    saved = grown_shadow_helper_call!(
                        B, gutils, T, save_deleted_elements, Any[T, T, Int, Int, GrownShadowStorage],
                        LLVM.Value[shadow, primal, removed, LLVM.ConstantInt(Int64(lane)), saved],
                    )
                end
            end
            T === nothing || unsafe_store!(tapeR, saved.ref)
        end
    end
    jl_array_del_end_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function jl_array_del_end_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if !is_constant_value(gutils, orig.operands[1])
        width = get_width(gutils)
        origops = orig.arguments

        called_value = orig.called_operand
        funcT = orig.called_type
        mod = orig.parent.parent.parent
        delF, fty = get_function!(mod, "jl_array_grow_end", funcT)

        shadowin = invert_pointer(gutils, orig.operands[1], B)
        shadowin = lookup_value(gutils, shadowin, B)

        offset = new_from_original(gutils, orig.operands[2])
        offset = lookup_value(gutils, offset, B)

        # TODO get actual alignment
        algn = 0

        i8 = LLVM.IntType(8)

        fval = if get_runtime_activity(gutils)
            lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        else
            nothing
        end

        endB = nothing

        for idx in 1:width
            anti = if width == 1
                shadowin
            else
                extract_value!(B, shadowin, idx - 1)
            end

            if get_runtime_activity(gutils)
                cond = icmp!(B, LLVM.IntPredicate.NE, fval, anti)

                currentBlock = B.insert_block
                ogname = currentBlock.name

                nextB = add_reverse_block!(gutils, currentBlock, ogname * "_active")

                endB = add_reverse_block!(gutils, nextB, ogname * "_end", true, false)

                br!(B, cond, nextB, endB)

                position!(B, LLVM.at_end(nextB))
            end

            args = LLVM.Value[anti, offset]

            found, arty, byref = abs_typeof(origops[1], enzyme_ctx)
            # Read from the array, like its length: an array of arrays or of mutable objects holds references,
            # and the size of what they refer to is another one.
            elSize = LLVM.zext!(B, get_array_elsz(B, anti), LLVM.IntType(8 * sizeof(Csize_t)))
            len = get_array_len(B, anti)

            LLVM.call!(B, fty, delF, args)

            length = LLVM.mul!(B, len, elSize)

            if !found && !(eltype(arty) <: Base.IEEEFloat)
                bt = instruction_backtrace(orig)
                btstr = sprint() do io
                    print(io, "\nCaused by:")
                    show_frames(io, bt)
                end
                @safe_warn "TODO reverse jl_array_del_end zero-set used memset rather than runtime type of $((found, arty)) in $(string(origops[1])) $btstr"
            end
            toset = get_array_data(B, anti)
            toset = gep!(B, i8, toset, LLVM.Value[length])
            restored_bytes = LLVM.mul!(B, offset, elSize)
            LLVM.memset!(B, toset, LLVM.ConstantInt(i8, 0, false), restored_bytes, algn)

            @static if VERSION < v"1.11-"
                if tape !== nothing
                    T = grown_shadow_relocation(B, orig)
                    for restore! in (restore_deleted_elements!, restore_grown_shadow!)
                        restore! === restore_grown_shadow! || saves_deleted_elements(T) || continue
                        grown_shadow_helper_call!(
                            B, gutils, T, restore!, Any[T, Int, GrownShadowStorage],
                            LLVM.Value[anti, LLVM.ConstantInt(Int64(idx)), tape],
                        )
                    end
                end
            end

            if get_runtime_activity(gutils)
                br!(B, endB)
                set_reverse_block!(gutils, endB)
                position!(B, LLVM.at_end(endB))
                currentBlock = endB
            end
        end
    end
    return nothing
end

@static if VERSION < v"1.11-"
    # The rules of `jl_array_grow_beg`, `jl_array_grow_at`, `jl_array_del_beg` and `jl_array_del_at` (src/rules/array_shifts.jl).

    # How many elements stay in front of the place where `orig` adds or removes some, and how many it adds or removes.
    function shifted_range(gutils::GradientUtils, orig::LLVM.CallInst)
        ops = orig.arguments
        count = new_from_original(gutils, ops[end])
        first = length(ops) == 2 ? LLVM.ConstantInt(count.value_type, 0) : new_from_original(gutils, ops[2])
        return first, count
    end

    # As `grown_shadow_relocation`, but the type of the vector also if its elements hold no numbers: its references move, too.
    function shifted_vector_type(B::LLVM.IRBuilder, orig::LLVM.CallInst)
        T = grown_shadow_relocation(B, orig)
        T === nothing || return T, true
        found, P, _ = abs_typeof(orig.operands[1], enzyme_context())
        return grown_vector_type(found ? P : Any), false
    end

    # The shadow of each batch lane. In the reverse pass if `lookup` is set.
    function shifted_shadows(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst; lookup::Bool = false)
        shadow = invert_pointer(gutils, orig.operands[1], B)
        lookup && (shadow = lookup_value(gutils, shadow, B))
        width = get_width(gutils)
        width == 1 && return LLVM.Value[shadow]
        return LLVM.Value[extract_value!(B, shadow, lane - 1) for lane in 1:width]
    end

    @register_aug function jl_array_grow_shift_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
        is_constant_value(gutils, orig.operands[1]) && return true
        T, moves = shifted_vector_type(B, orig)
        primal = new_from_original(gutils, orig.operands[1])
        first, count = shifted_range(gutils, orig)
        moved = unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE)
        for (lane, shadow) in enumerate(shifted_shadows(B, gutils, orig))
            if moves
                moved = grown_shadow_helper_call!(
                    B, gutils, T, relocate_grown_shadow!, Any[T, T, Int, Int, GrownShadowStorage],
                    LLVM.Value[shadow, primal, count, LLVM.ConstantInt(Int64(lane)), moved],
                )
            end
            grown_shadow_helper_call!(
                B, gutils, T, open_shadow_gap!, Any[T, T, Int, Int], LLVM.Value[shadow, primal, first, count],
            )
            if moves && keeps_output_seeds(T)
                grown_shadow_helper_call!(B, gutils, T, restores_seeds(T), Any[T, T, Int], LLVM.Value[shadow, primal, count])
            end
        end
        # What the reverse pass gets must be the result of an instruction. References alone need no record.
        moves && unsafe_store!(tapeR, moved.ref)
        return false
    end

    @register_rev function jl_array_grow_shift_rev(B, orig, gutils, @nospecialize(tape))
        is_constant_value(gutils, orig.operands[1]) && return nothing
        T, moves = shifted_vector_type(B, orig)
        primal = lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        first, count = shifted_range(gutils, orig)
        first, count = lookup_value(gutils, first, B), lookup_value(gutils, count, B)
        moved = tape === nothing ? unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE) : tape
        for (lane, shadow) in enumerate(shifted_shadows(B, gutils, orig; lookup = true))
            grown_shadow_helper_call!(
                B, gutils, T, undo_shadow_gap!, Any[T, T, Int, Int, Int, GrownShadowStorage],
                LLVM.Value[shadow, primal, first, count, LLVM.ConstantInt(Int64(lane)), moved],
            )
            if moves && typeintersect(T, LegacyWorkspaceVector) !== Union{} && !enzyme_context().without_growth_frame
                require_growth_frame!(LLVM.parent(LLVM.parent(B.insert_block)))
                grown_shadow_helper_call!(B, gutils, T, track_workspace_length!, Any[T, T], LLVM.Value[shadow, primal])
            end
        end
        return nothing
    end

    @register_aug function jl_array_del_shift_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
        is_constant_value(gutils, orig.operands[1]) && return true
        T, moves = shifted_vector_type(B, orig)
        primal = new_from_original(gutils, orig.operands[1])
        first, count = shifted_range(gutils, orig)
        saved = unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE)
        for (lane, shadow) in enumerate(shifted_shadows(B, gutils, orig))
            if moves
                saved = own_shared_storage!(B, gutils, T, shadow, primal, lane, saved)
                hide_removed_seeds!(B, gutils, T, shadow, primal, count)
            end
            saved = grown_shadow_helper_call!(
                B, gutils, T, close_shadow_gap!, Any[T, T, Int, Int, Int, GrownShadowStorage],
                LLVM.Value[shadow, primal, first, count, LLVM.ConstantInt(Int64(lane)), saved],
            )
        end
        unsafe_store!(tapeR, saved.ref)
        return false
    end

    @register_rev function jl_array_del_shift_rev(B, orig, gutils, @nospecialize(tape))
        is_constant_value(gutils, orig.operands[1]) && return nothing
        T, _ = shifted_vector_type(B, orig)
        primal = lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        first, count = shifted_range(gutils, orig)
        first, count = lookup_value(gutils, first, B), lookup_value(gutils, count, B)
        saved = tape === nothing ? unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE) : tape
        for (lane, shadow) in enumerate(shifted_shadows(B, gutils, orig; lookup = true))
            grown_shadow_helper_call!(
                B, gutils, T, undo_closed_gap!, Any[T, T, Int, Int, Int, GrownShadowStorage],
                LLVM.Value[shadow, primal, first, count, LLVM.ConstantInt(Int64(lane)), saved],
            )
        end
        return nothing
    end
end

@register_fwd function jl_array_ptr_copy_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_inst(gutils, orig)
        return true
    end
    ops = orig.arguments

    args = LLVM.Value[]
    for a in ops[1:(end - 1)]
        v = invert_pointer(gutils, a, B)
        push!(args, v)
    end
    push!(args, new_from_original(gutils, ops[end]))
    valTys = API.CValueType[
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Primal,
    ]

    # The elements are references (`clear_constant_copy`).
    zero_references = is_constant_value(gutils, ops[3]) && !get_runtime_activity(gutils)
    batch_call_same_with_inverted_arg_if_active!(
        B, gutils, orig, args, valTys, false, "array_ptr_copy";
        need_result = false, postprocess = zero_references ? post_reference_copy : nothing
    ) #=lookup=#

    return false
end
@register_aug function jl_array_ptr_copy_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_array_ptr_copy_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_array_ptr_copy_rev(B, orig, gutils, tape)
    return nothing
end

"""
    zero_array_for_constant_data(B, orig, gutils)::Union{Nothing, LLVM.Value}

The derivative storage of the array that `orig`, a call of `jl_ptr_to_array`, puts around constant data, for
each of the batch lanes: an array of zeros. With the constant data for its storage, the derivative
would read the numbers there as derivatives, and the reverse pass would add to them.

`nothing` if the array can hold no derivative, or with runtime activity, where storage equal to the
primal marks the array as constant.
"""
function zero_array_for_constant_data(B::LLVM.IRBuilder, orig::LLVM.CallInst, gutils::GradientUtils)::Union{Nothing, LLVM.Value}
    get_runtime_activity(gutils) && return nothing
    legal, T = absint(orig.operands[1], enzyme_context())
    (legal && isa(T, DataType) && T <: Array && isconcretetype(T)) || (T = Array)
    guaranteed_const_nongen(T, enzyme_world()) && return nothing
    args = LLVM.Value[new_from_original(gutils, orig.operands[i]) for i in 1:4]
    # Julia frees the data together with the array of the function, not with this one.
    args[4] = LLVM.null(args[4].value_type)
    valTys = API.CValueType[API.VT_Primal, API.VT_Primal, API.VT_Primal, API.VT_Primal]
    wrapped = call_samefunc_with_inverted_bundles!(B, gutils, orig, args, valTys, false) #=lookup=#
    debug_from_orig!(gutils, wrapped, orig)
    wrapped.callconv = orig.callconv
    return emit_zero_shadows!(
        B, get_mode(gutils), T, wrapped, nothing, orig.value_type, get_width(gutils), LLVM.Instruction[],
    )
end

# The shadow of a value that is the same for each of `width` batch lanes.
function same_in_every_lane(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), width::Integer)::LLVM.Value
    width == 1 && return val
    lanes = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, val.value_type)))
    for idx in 1:width
        lanes = insert_value!(B, lanes, val, idx - 1)
    end
    return lanes
end

@register_fwd function jl_ptr_to_array_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    if unsafe_load(shadowR) != C_NULL
        width = get_width(gutils)
        shadowin = if is_constant_value(gutils, orig.operands[2])
            zeroed = zero_array_for_constant_data(B, orig, gutils)
            if zeroed !== nothing
                unsafe_store!(shadowR, zeroed.ref)
                return false
            end
            same_in_every_lane(B, new_from_original(gutils, orig.operands[2]), width)
        else
            invert_pointer(gutils, orig.operands[2], B)
        end

        valTys = API.CValueType[
            API.VT_Primal,
            API.VT_Shadow,
            API.VT_Primal,
            API.VT_Primal,
        ]

        args = LLVM.Value[
            new_from_original(gutils, orig.operands[1]),
            shadowin, # data
            new_from_original(gutils, orig.operands[3]),
            new_from_original(gutils, orig.operands[4]),
        ]

        shadowres = batch_call_same_with_inverted_arg_if_active!(B, gutils, orig, args, valTys, false, "ptr_to_array"; cmpidx = 2)::LLVM.Value

        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function jl_ptr_to_array_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    record_active_from_constant!(orig, orig.operands[2], gutils)
    jl_ptr_to_array_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_ptr_to_array_rev(B, orig, gutils, tape)
    return nothing
end

# Forward copies elements of constant data as if they were their own shadow. For elements of a union
# without references, such as `Union{Missing, Float64}`, that leaves the numbers of the data in the
# shadow of the copy, where the function would read them as derivatives. Clear them in the elements
# that a runtime copy with the arguments `args` has written. `numbers` tells where they are; with
# `nothing`, only the element does.
function clear_constant_numbers!(
        B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, numbers::Union{Nothing, StoredNumbers},
        args::Vector{LLVM.Value},
    )
    T_size = LLVM.IntType(8 * sizeof(Int))
    none = LLVM.ConstantInt(T_size, 0)
    mem, n = args[1], args[5]
    if get_runtime_activity(gutils)
        # A shadow that is the primal marks constant data.
        n = unless_own_shadow(B, new_from_original(gutils, orig.operands[1]), mem, n, none)
        if !is_constant_value(gutils, orig.operands[3])
            constant = icmp!(B, LLVM.IntPredicate.EQ, new_from_original(gutils, orig.operands[3]), args[3])
            n = select!(B, constant, n, none)
        end
    end
    position = new_from_original(gutils, orig.operands[2])
    if numbers !== nothing
        elements = runtime_elements(B, mem, position, numbers)
        call_stored_numbers_function!(B, :give_apart, numbers, elements, LLVM.null(elements.value_type), n, LLVM.Value[mem])
        return nothing
    end
    position.value_type isa LLVM.PointerType && (position = ptrtoint!(B, position, T_size))
    first = add!(B, position, LLVM.ConstantInt(T_size, 1))
    emit_apply_generic!(
        B, LLVM.Value[
            unsafe_to_llvm(B, zero_copied_references!), mem, emit_box_int64!(B, first), emit_box_int64!(B, n),
        ]
    )
    return nothing
end

@register_fwd function genericmemory_copyto_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    if is_constant_inst(gutils, orig)
        return true
    end
    width = get_width(gutils)

    legal, dest_ty, _ = abs_typeof(first(orig.operands), enzyme_ctx)
    zero_references = is_constant_value(gutils, orig.operands[3]) && legal &&
        clear_constant_copy(gutils, legal, dest_ty, post_genericmemcpy_memset) in
        (post_copy_zero_references, post_copy_zero_elements)
    # The runtime takes the index of an element of a bits union, not its address.
    indexed = legal && isconcretetype(dest_ty) && Base.isbitsunion(eltype(dest_ty))
    # The rule for Reverse keeps the numbers in the shadow of the destination.
    clear_numbers = indexed && get_mode(gutils) in (API.DEM_ForwardMode, API.DEM_ForwardModeSplit) &&
        (is_constant_value(gutils, orig.operands[3]) || get_runtime_activity(gutils)) &&
        !guaranteed_const_nongen(eltype(dest_ty), enzyme_world())
    numbers = clear_numbers ? stored_numbers(dest_ty, enzyme_world()) : nothing

    if !legal
        emit_error(B, orig, "Enzyme: could not deduce element type of value within generic_memory_copyto of " * string(first(orig.operands)) * " within " * string(orig))
    else
        dest_ty = Vector{Any}
    end

    ET = eltype(dest_ty)

    fn = orig.parent.parent
    world = enzyme_world()
    if !guaranteed_nonactive(ET, world)
        emit_error(B, orig, "Enzyme: element type $ET of generic_memory_copyto is potentially active ($reg) and not presently supported")
    end

    args = LLVM.Value[]
    for (i, a) in enumerate(@view orig.operands[1:4])
        v = if indexed && iseven(i)
            same_in_every_lane(B, new_from_original(gutils, a), width)
        else
            invert_pointer(gutils, a, B)
        end
        push!(args, v)
    end
    push!(args, new_from_original(gutils, orig.operands[5]))
    valTys = API.CValueType[
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Primal,
    ]

    if width == 1
        vargs = args
        cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, vargs, valTys, false) #=lookup=#
        debug_from_orig!(gutils, cal, orig)
        cal.callconv = orig.callconv
        zero_references && post_reference_copy(B, cal, vargs, nothing)
        clear_numbers && clear_constant_numbers!(B, gutils, orig, numbers, vargs)
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            vargs = LLVM.Value[]
            for a in args[1:(end - 1)]
                push!(vargs, extract_value!(B, a, idx - 1))
            end
            push!(vargs, args[end])
            cal =
                call_samefunc_with_inverted_bundles!(B, gutils, orig, vargs, valTys, false) #=lookup=#
            debug_from_orig!(gutils, cal, orig)
            cal.callconv = orig.callconv
            zero_references && post_reference_copy(B, cal, vargs, nothing)
            clear_numbers && clear_constant_numbers!(B, gutils, orig, numbers, vargs)
        end
    end

    return false
end
# The references of a shadow are copied like those of the primal. The numbers beside them are
# adjoints (`src/rules/copied_numbers.jl`).
@register_aug function genericmemory_copyto_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    is_constant_inst(gutils, orig) && return true
    numbers = numbers_copied_by(orig)
    numbers === nothing && emit_unknown_numbers_error(B, orig)
    if numbers === nothing || isempty(numbers.numbers)
        return genericmemory_copyto_fwd(B, orig, gutils, normalR, shadowR)
    end
    kept = keep_stored_numbers!(B, gutils, orig, numbers)
    genericmemory_copyto_fwd(B, orig, gutils, normalR, shadowR)
    put_stored_numbers!(B, kept, numbers)
    return false
end
@register_rev function genericmemory_copyto_rev(B, orig, gutils, tape)
    is_constant_inst(gutils, orig) && return nothing
    is_constant_value(gutils, orig.operands[1]) && return nothing
    numbers = numbers_copied_by(orig)
    (numbers === nothing || isempty(numbers.numbers)) && return nothing
    give_stored_numbers!(B, gutils, orig, numbers)
    return nothing
end

@register_fwd function jl_array_sizehint_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end
    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    if width == 1
        args = LLVM.Value[
            shadowin,
            new_from_original(gutils, orig.operands[2]),
        ]
        call_samefunc_with_inverted_bundles!(
            B,
            gutils,
            orig,
            args,
            [API.VT_Shadow, API.VT_Primal],
            false,
        ) #=lookup=#
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            args = LLVM.Value[
                extract_value!(B, shadowin, idx - 1),
                new_from_original(gutils, orig.operands[2]),
            ]
            call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                args,
                [API.VT_Shadow, API.VT_Primal],
                false,
            ) #=lookup=#
        end
    end
    return false
end

# In reverse mode the shadow keeps its storage. A size hint changes no element, while
# resizing the shadow can move it to new storage (it grows or shrinks the buffer), and the
# reverse code of what ran before the hint adds its adjoints into the storage it read then.
# A later grow of the shadow moves it when it needs room (`jl_array_grow_end_augfwd`).
#
# If the vector shares its memory with another array, as `vec(m)` does on Julia 1.10, the hint
# can give it memory of its own. A later store does not change the other array then, so the
# shadow needs its own memory, too.
@register_aug function jl_array_sizehint_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    is_constant_value(gutils, orig.operands[1]) && return true
    @static if VERSION < v"1.11-"
        T = hinted_vector_type(B, orig)
        shadows = invert_pointer(gutils, orig.operands[1], B)
        primal, hint = new_from_original(gutils, orig.operands[1]), new_from_original(gutils, orig.operands[2])
        saved = unsafe_to_llvm(B, NO_GROWN_SHADOW_STORAGE)
        for lane in 1:get_width(gutils)
            shadow = get_width(gutils) == 1 ? shadows : extract_value!(B, shadows, lane - 1)
            saved = grown_shadow_helper_call!(
                B, gutils, T, separate_hinted_shadow!, Any[T, T, Int, Int, GrownShadowStorage],
                LLVM.Value[shadow, primal, hint, LLVM.ConstantInt(Int64(lane)), saved],
            )
        end
        unsafe_store!(tapeR, saved.ref)
    end
    return false
end

@register_rev function jl_array_sizehint_rev(B, orig, gutils, @nospecialize(tape))
    @static if VERSION < v"1.11-"
        if tape !== nothing && !is_constant_value(gutils, orig.operands[1])
            T = hinted_vector_type(B, orig)
            shadows = lookup_value(gutils, invert_pointer(gutils, orig.operands[1], B), B)
            for lane in 1:get_width(gutils)
                shadow = get_width(gutils) == 1 ? shadows : extract_value!(B, shadows, lane - 1)
                grown_shadow_helper_call!(
                    B, gutils, T, restore_grown_shadow!, Any[T, Int, GrownShadowStorage],
                    LLVM.Value[shadow, LLVM.ConstantInt(Int64(lane)), tape],
                )
            end
        end
    end
    return nothing
end

@register_fwd function jl_unhandled_fwd(B, orig, gutils, normalR, shadowR)
    newo = new_from_original(gutils, orig)
    err = emit_error(B, orig, "Enzyme: unhandled forward for " * string(orig.called_operand))
    move!(newo, LLVM.before(err))
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing

    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        if width == 1
            shadowres = normal
        else
            position!(B, LLVM.after(normal))
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end
@register_aug function jl_unhandled_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_unhandled_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_unhandled_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function get_binding_or_error_fwd(B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    newo = new_from_original(gutils, orig)
    cmp = icmp!(B, LLVM.IntPredicate.NE, newo, LLVM.null(newo.value_type))

    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled forward for jl_get_binding_or_error",
        EnzymeRuntimeException,
        cmp
    )

    API.moveBefore(newo, cmp, B)

    if unsafe_load(shadowR) != C_NULL
        valTys = API.CValueType[]
        args = LLVM.Value[]
        for i in 1:(length(orig.operands) - 1)
            push!(valTys, API.VT_Primal)
            push!(args, new_from_original(gutils, orig.operands[i]))
        end
        normal = call_samefunc_with_inverted_bundles!(B, gutils, orig, args, valTys, false) #=lookup=#
        width = get_width(gutils)
        if width == 1
            shadowres = normal
        else
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function get_binding_or_error_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return get_binding_or_error_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function get_binding_or_error_rev(B, orig, gutils, tape)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return nothing
    end

    emit_error(B, orig, "Enzyme: unhandled reverse for jl_get_binding_or_error")
    return nothing
end

@register_fwd function finalizer_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled forward for jl_gc_add_finalizer_th or jl_gc_add_ptr_finalizer",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function finalizer_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled augmented forward for jl_gc_add_finalizer_th",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return false
end

@register_rev function finalizer_rev(B, orig, gutils, tape)
    # emit_error(B, orig, "Enzyme: unhandled reverse for jl_gc_add_finalizer_th")
    return nothing
end


@register_fwd function deferred_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "There is a known issue in GPUCompiler.jl which is preventing higher-order AD of this code.\nPlease see https://github.com/JuliaGPU/GPUCompiler.jl/issues/629 for more information and to alert the GPUCompiler authors of your use case and need.",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function deferred_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "There is a known issue in GPUCompiler.jl which is preventing higher-order AD of this code.\nPlease see https://github.com/JuliaGPU/GPUCompiler.jl/issues/629 for more information and to alert the GPUCompiler authors of your use case and need.",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return false
end

@register_rev function deferred_rev(B, orig, gutils, tape)
    return nothing
end


function register_handler!(variants, augfwd_handler, rev_handler, fwd_handler = nothing, diffuse_handler = nothing)
    for variant in variants
        if augfwd_handler !== nothing && rev_handler !== nothing
            API.EnzymeRegisterCallHandler(variant, augfwd_handler, rev_handler)
        end
        if fwd_handler !== nothing
            API.EnzymeRegisterFwdCallHandler(variant, fwd_handler)
        end
        if diffuse_handler !== nothing
            API.EnzymeRegisterDiffUseCallHandler(variant, diffuse_handler)
        end
    end
    return
end

macro augfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            )
        )
    )
end

macro revfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            Cvoid,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                LLVM.API.LLVMValueRef,
            )
        )
    )
end

macro fwdfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            )
        )
    )
end

macro diffusefunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                LLVM.API.LLVMValueRef,
                UInt8,
                API.CDerivativeMode,
                Ptr{UInt8},
            )
        )
    )
end

@noinline function register_llvm_rules()
    API.EnzymeRegisterDiffUseCallHandler(
        "enzyme_custom",
        @diffusefunc(enzyme_custom_diffuse)
    )
    register_handler!(
        ("julia.call",),
        @augfunc(jlcall_augfwd),
        @revfunc(jlcall_rev),
        @fwdfunc(jlcall_fwd),
        @diffusefunc(jlcall_diffuse),
    )
    register_handler!(
        ("julia.call2",),
        @augfunc(jlcall2_augfwd),
        @revfunc(jlcall2_rev),
        @fwdfunc(jlcall2_fwd),
    )
    register_handler!(
        ("jl_apply_generic", "ijl_apply_generic"),
        @augfunc(generic_augfwd),
        @revfunc(generic_rev),
        @fwdfunc(generic_fwd),
    )
    register_handler!(
        ("jl_invoke", "ijl_invoke", "jl_f_invoke"),
        @augfunc(invoke_augfwd),
        @revfunc(invoke_rev),
        @fwdfunc(invoke_fwd),
    )
    register_handler!(
        ("jl_f__apply_latest", "jl_f__call_latest", "jl_f_invokelatest"),
        @augfunc(apply_latest_augfwd),
        @revfunc(apply_latest_rev),
        @fwdfunc(apply_latest_fwd),
    )
    register_handler!(
        ("jl_f_invoke_in_world", "jl_f__call_in_world"),
        @augfunc(invoke_in_world_augfwd),
        @revfunc(invoke_in_world_rev),
        @fwdfunc(invoke_in_world_fwd),
    )
    register_handler!(
        ("jl_threadsfor",),
        @augfunc(threadsfor_augfwd),
        @revfunc(threadsfor_rev),
        @fwdfunc(threadsfor_fwd),
    )
    register_handler!(
        ("jl_new_task", "ijl_new_task"),
        @augfunc(newtask_augfwd),
        @revfunc(newtask_rev),
        @fwdfunc(newtask_fwd),
    )
    register_handler!(
        ("jl_set_task_threadpoolid", "ijl_set_task_threadpoolid"),
        @augfunc(set_task_tid_augfwd),
        @revfunc(set_task_tid_rev),
        @fwdfunc(set_task_tid_fwd),
    )
    register_handler!(
        ("jl_enq_work",),
        @augfunc(enq_work_augfwd),
        @revfunc(enq_work_rev),
        @fwdfunc(enq_work_fwd)
    )
    register_handler!(
        ("enzyme_custom",),
        @augfunc(enzyme_custom_augfwd),
        @revfunc(enzyme_custom_rev),
        @fwdfunc(enzyme_custom_fwd)
    )
    register_handler!(
        ("jl_wait",),
        @augfunc(wait_augfwd),
        @revfunc(wait_rev),
        @fwdfunc(wait_fwd),
    )
    register_handler!(
        (OVERWRITTEN_READ_CHECK,),
        @augfunc(overwritten_read_augfwd),
        @revfunc(overwritten_read_rev),
        @fwdfunc(overwritten_read_fwd),
    )
    register_handler!(
        (RANGE_NOTES, RANGE_NOTE_CALLS...),
        @augfunc(range_note_augfwd),
        @revfunc(range_note_rev),
        @fwdfunc(range_note_fwd),
        @diffusefunc(range_note_diffuse),
    )
    register_handler!(
        (DISTANCE_FROM_START,),
        @augfunc(distance_from_start_augfwd),
        @revfunc(distance_from_start_rev),
        @fwdfunc(distance_from_start_fwd),
        @diffusefunc(distance_from_start_diffuse),
    )
    register_handler!(
        (LOST_UPDATE_CHECK,),
        @augfunc(lost_update_augfwd),
        @revfunc(lost_update_rev),
        @fwdfunc(noop_fwd),
        @diffusefunc(lost_update_diffuse),
    )
    register_handler!(
        (LOST_SHADOWS,),
        @augfunc(lost_shadows_augfwd),
        @revfunc(lost_shadows_rev),
        @fwdfunc(lost_shadows_fwd),
    )
    register_handler!(
        (CONSTANT_STORAGE_CHECK,),
        @augfunc(constant_storage_augfwd),
        @revfunc(constant_storage_rev),
        @fwdfunc(constant_storage_fwd),
    )
    register_handler!(
        ("jl_", "jl_breakpoint"),
        @augfunc(noop_augfwd),
        @revfunc(duplicate_rev),
        @fwdfunc(noop_fwd),
    )
    register_handler!(
        ("jl_array_copy", "ijl_array_copy"),
        @augfunc(arraycopy_augfwd),
        @revfunc(arraycopy_rev),
        @fwdfunc(arraycopy_fwd),
    )
    register_handler!(
        ("jl_genericmemory_copy_slice", "ijl_genericmemory_copy_slice"),
        @augfunc(genericmemory_copy_slice_augfwd),
        @revfunc(genericmemory_copy_slice_rev),
        @fwdfunc(genericmemory_copy_slice_fwd),
    )
    register_handler!(
        ("jl_genericmemory_copyto", "ijl_genericmemory_copyto"),
        @augfunc(genericmemory_copyto_augfwd),
        @revfunc(genericmemory_copyto_rev),
        @fwdfunc(genericmemory_copyto_fwd),
    )
    register_handler!(
        ("jl_genericmemory_slice", "ijl_genericmemory_slice"),
        @augfunc(genericmemory_slice_augfwd),
        @revfunc(genericmemory_slice_rev),
        @fwdfunc(genericmemory_slice_fwd),
    )
    register_handler!(
        ("jl_reshape_array", "ijl_reshape_array"),
        @augfunc(arrayreshape_augfwd),
        @revfunc(arrayreshape_rev),
        @fwdfunc(arrayreshape_fwd),
    )
    register_handler!(
        ("jl_f_setfield", "ijl_f_setfield"),
        @augfunc(setfield_augfwd),
        @revfunc(setfield_rev),
        @fwdfunc(setfield_fwd),
    )
    register_handler!(
        ("jl_box_float32", "ijl_box_float32", "jl_box_float64", "ijl_box_float64"),
        @augfunc(boxfloat_augfwd),
        @revfunc(boxfloat_rev),
        @fwdfunc(boxfloat_fwd),
    )
    register_handler!(
        ("jl_f_tuple", "ijl_f_tuple"),
        @augfunc(f_tuple_augfwd),
        @revfunc(f_tuple_rev),
        @fwdfunc(f_tuple_fwd),
    )
    register_handler!(
        ("jl_eqtable_get", "ijl_eqtable_get"),
        @augfunc(eqtableget_augfwd),
        @revfunc(eqtableget_rev),
        @fwdfunc(eqtableget_fwd),
    )
    register_handler!(
        ("jl_eqtable_put", "ijl_eqtable_put"),
        @augfunc(eqtableput_augfwd),
        @revfunc(eqtableput_rev),
        @fwdfunc(eqtableput_fwd),
    )
    register_handler!(
        ("jl_idtable_rehash", "ijl_idtable_rehash"),
        @augfunc(idtablerehash_augfwd),
        @revfunc(idtablerehash_rev),
        @fwdfunc(idtablerehash_fwd),
    )
    register_handler!(
        ("jl_f__apply_iterate", "ijl_f__apply_iterate"),
        @augfunc(apply_iterate_augfwd),
        @revfunc(apply_iterate_rev),
        @fwdfunc(apply_iterate_fwd),
    )
    register_handler!(
        ("jl_f__svec_ref", "ijl_f__svec_ref"),
        @augfunc(f_svec_ref_augfwd),
        @revfunc(f_svec_ref_rev),
        @fwdfunc(f_svec_ref_fwd),
    )
    register_handler!(
        ("jl_new_structv", "ijl_new_structv"),
        @augfunc(new_structv_augfwd),
        @revfunc(new_structv_rev),
        @fwdfunc(new_structv_fwd),
    )
    register_handler!(
        ("jl_new_structt", "ijl_new_structt"),
        @augfunc(new_structt_augfwd),
        @revfunc(new_structt_rev),
        @fwdfunc(new_structt_fwd),
    )
    register_handler!(
        (
            "jl_get_binding_or_error", "ijl_get_binding_or_error",
            "jl_get_binding_value_seqcst", "ijl_get_binding_value_seqcst",
            "jl_eval_globalref", "ijl_eval_globalref",
        ),
        @augfunc(get_binding_or_error_augfwd),
        @revfunc(get_binding_or_error_rev),
        @fwdfunc(get_binding_or_error_fwd),
    )
    register_handler!(
        (
            "jl_gc_add_finalizer_th",
            "ijl_gc_add_finalizer_th",
            "jl_gc_add_ptr_finalizer",
            "ijl_gc_add_ptr_finalizer",
        ),
        @augfunc(finalizer_augfwd),
        @revfunc(finalizer_rev),
        @fwdfunc(finalizer_fwd),
    )
    register_handler!(
        ("deferred_codegen",),
        @augfunc(deferred_augfwd),
        @revfunc(deferred_rev),
        @fwdfunc(deferred_fwd),
    )
    register_handler!(
        ("jl_array_grow_end", "ijl_array_grow_end"),
        @augfunc(jl_array_grow_end_augfwd),
        @revfunc(jl_array_grow_end_rev),
        @fwdfunc(jl_array_grow_end_fwd),
    )
    register_handler!(
        ("jl_array_del_end", "ijl_array_del_end"),
        @augfunc(jl_array_del_end_augfwd),
        @revfunc(jl_array_del_end_rev),
        @fwdfunc(jl_array_del_end_fwd),
    )
    @static if VERSION < v"1.11-"
        register_handler!(
            ("jl_array_grow_beg", "ijl_array_grow_beg", "jl_array_grow_at", "ijl_array_grow_at"),
            @augfunc(jl_array_grow_shift_augfwd),
            @revfunc(jl_array_grow_shift_rev),
            @fwdfunc(jl_array_grow_end_fwd),
        )
        register_handler!(
            ("jl_array_del_beg", "ijl_array_del_beg", "jl_array_del_at", "ijl_array_del_at"),
            @augfunc(jl_array_del_shift_augfwd),
            @revfunc(jl_array_del_shift_rev),
            @fwdfunc(jl_array_del_end_fwd),
        )
    end
    register_handler!(
        ("jl_f_getfield", "ijl_f_getfield"),
        @augfunc(jl_getfield_augfwd),
        @revfunc(jl_getfield_rev),
        @fwdfunc(jl_getfield_fwd),
        @diffusefunc(jl_getfield_diffuse),
    )
    register_handler!(
        ("ijl_get_nth_field_checked", "jl_get_nth_field_checked"),
        @augfunc(jl_nthfield_augfwd),
        @revfunc(jl_nthfield_rev),
        @fwdfunc(jl_nthfield_fwd),
        @diffusefunc(jl_nthfield_diffuse),
    )
    # The element reads of `boxed_memory_getindex`: Julia 1.10 reads an `Array` with
    # `jl_arrayref`, later versions read its `Memory` with `jl_genericmemoryref`.
    # Both take the storage and a 0-based index.
    register_handler!(
        @static(VERSION >= v"1.11-" ? ("jl_genericmemoryref", "ijl_genericmemoryref") : ("jl_arrayref", "ijl_arrayref")),
        @augfunc(jl_genericmemoryref_aug),
        @revfunc(jl_genericmemoryref_rev),
        # Both indexed reads call their primal on each forward shadow.
        @fwdfunc(jl_nthfield_fwd),
    )
    register_handler!(
        ("jl_array_sizehint", "ijl_array_sizehint"),
        @augfunc(jl_array_sizehint_augfwd),
        @revfunc(jl_array_sizehint_rev),
        @fwdfunc(jl_array_sizehint_fwd),
    )
    register_handler!(
        ("jl_array_ptr_copy", "ijl_array_ptr_copy"),
        @augfunc(jl_array_ptr_copy_augfwd),
        @revfunc(jl_array_ptr_copy_rev),
        @fwdfunc(jl_array_ptr_copy_fwd),
    )
    register_handler!(
        ("jl_ptr_to_array_1d", "ijl_ptr_to_array_1d", "jl_ptr_to_array", "ijl_ptr_to_array"),
        @augfunc(jl_ptr_to_array_augfwd),
        @revfunc(jl_ptr_to_array_rev),
        @fwdfunc(jl_ptr_to_array_fwd),
    )
    return register_handler!(
        (),
        @augfunc(jl_unhandled_augfwd),
        @revfunc(jl_unhandled_rev),
        @fwdfunc(jl_unhandled_fwd),
    )
end

precompile(register_llvm_rules, ())
