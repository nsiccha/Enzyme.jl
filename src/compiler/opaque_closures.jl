# Opaque closures (`Base.Experimental.@opaque`).
#
# An opaque closure is a `Core.OpaqueClosure{A, R}` object. Its fields are the tuple of the
# values it captures, the world it was made in, its method (`source`), and two entry points.
# Each closure has a method of its own, so neither its type nor dispatch identifies the code
# it runs.
#
# Julia's codegen calls a closure whose type it knows through its `specptr` field. The callee
# receives the closure itself as its first argument (see `codegen_signature`). Enzyme cannot
# differentiate such an indirect call. On Julia 1.10, `rewrite_opaque_closure_calls!`
# retargets it to `opaque_closure_call`, which uses dynamic dispatch. Enzyme's run-time rules
# then differentiate the method of the closure they reach (see `opaque_closure_mi`,
# `callee_thunk`), with the closure as the annotated function. The shadow of a closure is a
# closure with the same method that captures the shadows of the captured values.

"""
    OPAQUE_CLOSURES_DIFFERENTIATED

Whether Enzyme differentiates opaque closures on this Julia. On Julia 1.11 and later,
[`rewrite_opaque_closure_calls!`](@ref) replaces calls through `specptr` with an error.
Calls that Julia has already inlined need no special handling.

From Julia 1.11 a closure's method is valid from no world (its `primary_world` is
`typemax(UInt)`, as it is never added to a method table), and GPUCompiler refuses to compile
it. On Julia 1.12, with that worked around, static Reverse returned a zero derivative for
the captured values in several cases of `test/opaque_closures.jl`, such as a closure built
in one function and called in another whose result is the closure's undeclared (`Any`)
return, and differentiating `collect` over a generator of a closure crashed.
"""
const OPAQUE_CLOSURES_DIFFERENTIATED = VERSION < v"1.11-"

"""
    opaque_closure_call(oc, args...)

Call the opaque closure `oc` with `args` by dynamic dispatch. `invokelatest` keeps the call
dynamic: Julia's optimizer would give an `inferencebarrier` the closure back, and codegen
would call it through `specptr` again.
[`rewrite_opaque_closure_calls!`](@ref) retargets the indirect calls Julia's codegen
emits for opaque closures here, so that Enzyme's run-time rules differentiate them. The
result has the closure's declared return type, so this function returns it as the
indirect call did.
"""
@noinline function opaque_closure_call(oc::Core.OpaqueClosure{A, R}, args::Vararg{Any, N}) where {A, R, N}
    return Base.invokelatest(oc, args...)::R
end

"""
    OPAQUE_CLOSURE_SPECPTR_OFFSET

The byte offset of the `specptr` field in a `Core.OpaqueClosure`, the entry point that
Julia's codegen calls a closure of a known type through.
"""
const OPAQUE_CLOSURE_SPECPTR_OFFSET = Int(fieldoffset(GenericOpaqueClosure, Base.fieldindex(GenericOpaqueClosure, :specptr)))

"""
    OPAQUE_CLOSURE_WORLD_OFFSET

The byte offset of the `world` field in a `Core.OpaqueClosure`, the first field after the
captured values.
"""
const OPAQUE_CLOSURE_WORLD_OFFSET = Int(fieldoffset(GenericOpaqueClosure, Base.fieldindex(GenericOpaqueClosure, :world)))

"""
    opaque_closure_at(T::Type, offset::Int) -> Union{Nothing, Tuple{DataType, Int}}

The type of the opaque closure that byte `offset` of a value of type `T` belongs to, and the
offset of that byte in the closure. The closure is `T` itself or a field of it stored inline,
at any depth. Return `nothing` if the byte is in no closure.
"""
function opaque_closure_at(@nospecialize(T::Type), offset::Int)::Union{Nothing, Tuple{DataType, Int}}
    while T isa DataType
        if T <: Core.OpaqueClosure
            (isconcretetype(T) && 0 <= offset < Core.sizeof(T)) || return nothing
            return (T, offset)
        end
        # Only a concrete type has a layout to look into.
        isconcretetype(T) || return nothing
        inner = nothing
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            (FT isa DataType && Base.allocatedinline(FT)) || continue
            start = Int(fieldoffset(T, i))
            if start <= offset < start + Core.sizeof(FT)
                inner = FT
                offset -= start
                break
            end
        end
        inner === nothing && return nothing
        T = inner
    end
    return nothing
end

"""
    inline_opaque_closure_type(T::Type, offset::Int) -> Union{Nothing, DataType}

The type of the opaque closure stored `offset` bytes into a value of type `T`: `T` itself, or
a field of it, stored inline, at any depth. Return `nothing` if no closure starts there.
"""
function inline_opaque_closure_type(@nospecialize(T::Type), offset::Int)::Union{Nothing, DataType}
    at = opaque_closure_at(T, offset)
    (at === nothing || at[2] != 0) && return nothing
    return at[1]
end

"""
    call_argument_is_swiftself(inst::LLVM.CallInst, i::Int) -> Bool

Whether the call `inst` passes its `i`th argument as `swiftself`: the task's gcstack, which
Julia 1.10's calling convention passes first.
"""
function call_argument_is_swiftself(inst::LLVM.CallInst, i::Int)::Bool
    for attr in collect(inst.argument_attributes[i])
        attr isa LLVM.EnumAttribute && attr.kind == swiftself_kind && return true
    end
    return false
end

"""
    opaque_closure_call_site(inst::LLVM.CallInst, enzyme_ctx) -> Union{Nothing, Tuple{Int, DataType}}

Recognize a call of an opaque closure as Julia's codegen emits it for a closure of a known
type: an indirect call through the `specptr` field of the closure, which passes the closure
first (after the gcstack). Julia 1.10 passes the closure the field is read from, 1.12 a copy
of it on the stack. The closure may be stored inline in another value, such as a field of
a struct. Return the position of that argument among the call's arguments and the type of
the closure, or `nothing` for any other call.
"""
function opaque_closure_call_site(inst::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Union{Nothing, Tuple{Int, DataType}}
    dest = inst.called_operand
    # The field holds an address, loaded as an integer.
    if dest isa LLVM.IntToPtrInst
        dest = dest.operands[1]
    end
    dest isa LLVM.LoadInst || return nothing
    base, offset = get_base_and_offset(dest.operands[1])
    # Even inside another value, the entry point is at least this far from the base.
    offset >= OPAQUE_CLOSURE_SPECPTR_OFFSET || return nothing
    legal, typ, _ = abs_typeof(base, enzyme_ctx)
    legal || return nothing
    at = opaque_closure_at(typ, offset)
    (at === nothing || at[2] != OPAQUE_CLOSURE_SPECPTR_OFFSET) && return nothing
    for (i, arg) in enumerate(inst.arguments)
        call_argument_is_swiftself(inst, i) && continue
        arg.value_type isa LLVM.PointerType || return nothing
        return (i, at[1])
    end
    return nothing
end

"""
    opaque_closure_roots!(B, fn, oc::LLVM.Value, OC::DataType) -> LLVM.Value

The inline roots of the closure `oc` points to, in a stack slot of `fn`, for a function that takes a closure of type
`OC` by reference (Julia 1.12+): an array of its tracked pointers, in the order of its
fields.
"""
function opaque_closure_roots!(B::LLVM.IRBuilder, fn::LLVM.Function, oc::LLVM.Value, OC::DataType)::LLVM.Value
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    tracked = Int[]
    for i in 1:fieldcount(OC)
        Base.allocatedinline(fieldtype(OC, i)) || push!(tracked, i)
    end
    AT = LLVM.ArrayType(T_prjlvalue, length(tracked))
    entry = IRBuilder()
    position!(entry, LLVM.before(first(LLVM.instructions(first(LLVM.blocks(fn))))))
    roots = alloca!(entry, AT, "opaque_closure.roots")
    dispose(entry)
    T_int8 = LLVM.Int8Type()
    base = pointercast!(B, oc, LLVM.PointerType(T_int8, Derived))
    for (k, i) in enumerate(tracked)
        field = inbounds_gep!(B, T_int8, base, LLVM.Value[LLVM.ConstantInt(Int(fieldoffset(OC, i)))])
        field = pointercast!(B, field, LLVM.PointerType(T_prjlvalue, Derived))
        val = load!(B, T_prjlvalue, field)
        slot = inbounds_gep!(B, AT, roots, LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(k - 1))])
        store!(B, val, slot)
    end
    return roots
end

"""
    opaque_closure_call_function!(mode, mod, OC::DataType) -> Union{Nothing, LLVM.Function}

The definition, in `mod`, of [`opaque_closure_call`](@ref) for a closure of type `OC` and the
argument types the closure declares. Return `nothing` for a closure with varargs, whose
calls Julia's codegen does not make through `specptr`.

The function is emitted with `nested_codegen!` and linked into `mod` at once: unlike a
rule, it is differentiated with the code that calls it.
"""
function opaque_closure_call_function!(mode::API.CDerivativeMode, mod::LLVM.Module, OC::DataType)::Union{Nothing, LLVM.Function}
    A = OC.parameters[1]
    (A isa DataType && A <: Tuple && !Base.isvatuple(A)) || return nothing
    enzyme_ctx = enzyme_context()
    nlinked = length(enzyme_ctx.modules_to_link)
    fn = nested_codegen!(mode, mod, opaque_closure_call, Tuple{OC, A.parameters...})
    if length(enzyme_ctx.modules_to_link) > nlinked
        # `nested_codegen!` records the module of the function it emits last.
        name = fn.name
        link_split_existing!(mod, pop!(enzyme_ctx.modules_to_link))
        fn = mod.functions[name]
    end
    return fn
end

"""
    opaque_closure_call_sites(mod, enzyme_ctx) -> Vector{Tuple{LLVM.CallInst, Int, DataType}}

Every call of an opaque closure in `mod` that [`opaque_closure_call_site`](@ref) recognizes,
with the position of the closure among its arguments and the closure's type.
"""
function opaque_closure_call_sites(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Vector{Tuple{LLVM.CallInst, Int, DataType}}
    sites = Tuple{LLVM.CallInst, Int, DataType}[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        site = opaque_closure_call_site(inst, enzyme_ctx)
        site === nothing && continue
        push!(sites, (inst, site...))
    end
    return sites
end

"""
    matches_call_signature(args, ftype, inst) -> Bool

Whether a call of a function of type `ftype` with `args` can replace the call `inst`: the
argument types are the parameter types, and the return types agree.
"""
matches_call_signature(args::Vector{LLVM.Value}, ftype::LLVM.FunctionType, inst::LLVM.CallInst)::Bool =
    matches_parameters(args, ftype) && ftype.return_type == inst.value_type

function matches_parameters(args::Vector{LLVM.Value}, ftype::LLVM.FunctionType)::Bool
    params = LLVM.parameters(ftype)
    length(args) == length(params) || return false
    for (arg, T) in zip(args, params)
        arg.value_type == T || return false
    end
    return true
end

"""
    function_method_instance(f::LLVM.Function) -> Union{Nothing, MethodInstance}

The method instance `f` was compiled from, as its `enzymejl_mi` attribute names it.
"""
function function_method_instance(f::LLVM.Function)::Union{Nothing, Core.MethodInstance}
    for attr in collect(LLVM.function_attributes(f))
        attr isa LLVM.StringAttribute || continue
        LLVM.kind(attr) == "enzymejl_mi" || continue
        return Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, parse(UInt, LLVM.value(attr))))::Core.MethodInstance
    end
    return nothing
end

"""
    type_opaque_closure_captures!(mod::LLVM.Module)

Give every load of the captured values in the method of an opaque closure their type. The
method receives the closure, whose `captures` field is declared `Any`, while the first
parameter of `mi.specTypes` is the type of the values it holds. The load is tagged as
`type_slot_field_loads!` tags one, so `abs_typeof` sees through it, for instance to
the type of a closure captured by another.
"""
function type_opaque_closure_captures!(mod::LLVM.Module)::Nothing
    for f in mod.functions
        isempty(LLVM.blocks(f)) && continue
        mi = function_method_instance(f)
        (mi === nothing || !is_opaque_closure_method(mi)) && continue
        captures = (mi.specTypes::DataType).parameters[1]
        tag = MDNode(
            LLVM.Metadata[
                MDString(string(convert(UInt, unsafe_to_pointer(captures)))),
                MDString(string(Int(GPUCompiler.BITS_REF))),
            ]
        )
        self = LLVM.parameters(f)[1 + Int(has_swiftself(f))]
        for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
            (inst isa LLVM.LoadInst && inst.value_type isa LLVM.PointerType) || continue
            haskey(LLVM.metadata(inst), SLOT_FIELD_TYPE) && continue
            base, offset = get_base_and_offset(inst.operands[1])
            (base == self && offset == 0) || continue
            LLVM.metadata(inst)[SLOT_FIELD_TYPE] = tag
        end
    end
    return nothing
end

"""
    rewrite_opaque_closure_calls!(mod::LLVM.Module, mode)

Find calls through an opaque closure's `specptr` field (see [`opaque_closure_call_site`](@ref)).
On Julia 1.11 and later, replace each with a throw of `EnzymeNoDerivativeError`.
On Julia 1.10, retarget each to [`opaque_closure_call`](@ref) for that closure type. That
function takes the arguments the indirect call passes, except that it takes the closure by
reference, as a function takes an immutable struct, rather than through the untyped pointer
the closure's own method receives.
"""
function rewrite_opaque_closure_calls!(mod::LLVM.Module, mode::API.CDerivativeMode)::Nothing
    enzyme_ctx = enzyme_context()
    if !OPAQUE_CLOSURES_DIFFERENTIATED
        # Passing the indirect call to libEnzyme can produce a derivative that
        # segfaults. Replace it before differentiation, but raise the error only
        # on paths that would execute the call.
        sites = opaque_closure_call_sites(mod, enzyme_ctx)
        isempty(sites) && return nothing
        cleared = Set{LLVM.Function}()
        @dispose B = LLVM.IRBuilder() begin
            for (inst, _, OC) in sites
                msg = "Enzyme supports differentiating calls to opaque closures on Julia 1.10 only. " *
                    "The called closure has type $(_safe_string(enzyme_world(), OC)). " *
                    "Use an ordinary function or closure instead."
                position!(B, LLVM.before(inst))
                emit_error(B, inst, msg, EnzymeNoDerivativeError{Nothing, Nothing})
                clear_nounwind!(inst.parent.parent, cleared)
                isempty(inst.uses) || replace_uses!(inst, LLVM.UndefValue(inst.value_type))
                erase!(inst)
            end
        end
        return nothing
    end

    # Emit the functions first: linking a module can merge functions of `mod`, which would
    # leave calls found before it dangling. An emitted function can itself call a closure of
    # another type, such as one its closure captures, so emit until no new type appears.
    functions = Dict{DataType, Union{Nothing, String}}()
    while true
        type_opaque_closure_captures!(mod)
        sites = opaque_closure_call_sites(mod, enzyme_ctx)
        emitted = false
        for site in sites
            OC = site[3]
            haskey(functions, OC) && continue
            fn = opaque_closure_call_function!(mode, mod, OC)
            functions[OC] = fn === nothing ? nothing : LLVM.name(fn)
            emitted = true
        end
        emitted || break
    end
    sites = opaque_closure_call_sites(mod, enzyme_ctx)
    for (inst, idx, OC) in sites
        name = get(functions, OC, nothing)
        name === nothing && continue
        fn = mod.functions[name]
        ftype = fn.function_type
        params = LLVM.parameters(ftype)
        B = IRBuilder()
        position!(B, LLVM.before(inst))
        args = LLVM.Value[]
        for (i, arg) in enumerate(inst.arguments)
            if i == idx
                push!(args, pointercast!(B, arg, params[length(args) + 1]))
                if inline_roots_type(OC) != 0
                    push!(args, pointercast!(B, opaque_closure_roots!(B, LLVM.parent(LLVM.parent(inst)), arg, OC), params[length(args) + 1]))
                end
            else
                push!(args, arg)
            end
        end
        matches_call_signature(args, ftype, inst) || throw(
            AssertionError(
                string(
                    "Enzyme: the call of an opaque closure does not match `opaque_closure_call` for its type\n",
                    "closure type = ", OC, "\ncall = ", string(inst), "\nopaque_closure_call = ", string(ftype),
                )
            )
        )
        call = call!(B, ftype, fn, args)
        call.callconv = fn.callconv
        for attr in collect(fn.return_attributes)
            is_abi_attribute(attr) && push!(call.return_attributes, attr)
        end
        for i in 1:length(params), attr in collect(fn.parameter_attributes[i])
            is_abi_attribute(attr) && push!(call.argument_attributes[i], attr)
        end
        md = LLVM.metadata(inst)
        if haskey(md, LLVM.MD_dbg)
            LLVM.metadata(call)[LLVM.MD_dbg] = md[LLVM.MD_dbg]
        end
        dispose(B)
        replace_uses!(inst, call)
        erase!(inst)
    end
    return nothing
end

"""
    opaque_closure_mi(oc::Core.OpaqueClosure, tt::Type{<:Tuple}) -> MethodInstance

The method of the opaque closure `oc`, specialized to the argument types `tt`. The method
takes the tuple of the values the closure captures where a function takes itself; the
code compiled for it takes the closure (see [`codegen_signature`](@ref)).
"""
function opaque_closure_mi(oc::Core.OpaqueClosure, @nospecialize(tt::Type))::Core.MethodInstance
    method = oc.source::Method
    sig = Tuple{Core.Typeof(oc.captures), (tt::DataType).parameters...}
    _, env = ccall(:jl_type_intersection_with_env, Any, (Any, Any), sig, method.sig)::Core.SimpleVector
    return Core.Compiler.specialize_method(method, sig, env)
end

"""
    OpaqueClosureResult

What Enzyme's run-time rules need of the method of an opaque closure, `value` (its thunks,
see [`callee_thunk`](@ref), or its return type, see [`callee_primal_return_type`](@ref)),
the world it was found in, and a `CodeInstance` that Julia invalidates when anything it was
found from changes (see [`track_validity`](@ref)).

`validity` only follows changes made after it was created. `newer` says that nothing was
defined between `world` and then, so that the result also holds for a caller in a later
world while `validity` holds; otherwise it holds for a caller in `world` only.
"""
struct OpaqueClosureResult
    value::Any
    world::UInt
    newer::Bool
    validity::Core.CodeInstance
end

"""
    OpaqueClosureResults

Results by method instance of the closure's method, and a type that says what else the result
depends on.
"""
const OpaqueClosureResults = Dict{Tuple{Core.MethodInstance, Type}, OpaqueClosureResult}

"""
    OPAQUE_CLOSURE_THUNKS

The thunks of the methods of opaque closures that Enzyme's run-time rules reached, by method
instance and the rest of what `thunk` takes (see [`callee_thunk`](@ref)). An ordinary callee's
derivative is kept by the code the generated `runtime_thunk` returns for the callee's type
(see [`LazyThunk`](@ref)), but the type of a closure does not say which method it runs.
"""
const OPAQUE_CLOSURE_THUNKS = OpaqueClosureResults()

"""
    OPAQUE_CLOSURE_RETURN_TYPES

The return types of the methods of opaque closures that Enzyme's run-time rules reached, by
method instance and the type of the mode (see [`callee_primal_return_type`](@ref)). For an
ordinary callee, the code the generated `primal_return_type` returns for its type keeps it.
"""
const OPAQUE_CLOSURE_RETURN_TYPES = OpaqueClosureResults()

# Guards both. Held for a dictionary operation only.
const OPAQUE_CLOSURE_RESULTS_LOCK = Threads.SpinLock()

"""
    opaque_closure_result_valid(cached::OpaqueClosureResult, world::UInt) -> Bool

Whether `cached` holds for a caller running in `world` (see [`OpaqueClosureResult`](@ref)).
"""
function opaque_closure_result_valid(cached::OpaqueClosureResult, world::UInt)::Bool
    world == cached.world || (cached.newer && cached.world < world) || return false
    return code_instance_max_world(cached.validity) == typemax(UInt)
end

"""
    opaque_closure_result(results::OpaqueClosureResults, key) -> Any

What `results` keeps under `key`, if it holds for the world the caller runs in (see
[`opaque_closure_result_valid`](@ref)), else `nothing`.
"""
function opaque_closure_result(results::OpaqueClosureResults, key::Tuple{Core.MethodInstance, Type})
    lock(OPAQUE_CLOSURE_RESULTS_LOCK)
    cached = try
        get(results, key, nothing)
    finally
        unlock(OPAQUE_CLOSURE_RESULTS_LOCK)
    end
    cached === nothing && return nothing
    opaque_closure_result_valid(cached, GPUCompiler.tls_world_age()) || return nothing
    return cached.value
end

"""
    keep_opaque_closure_result!(results::OpaqueClosureResults, key, value, world, edges, activity_deps = Any[])

Keep `value`, found in `world`, in `results` under `key` until one of `edges` is invalidated, or
one of the hook calls `activity_deps` changes (see [`track_validity`](@ref)).
Nothing is kept while a package image is written: thunks hold addresses that mean nothing to
the process that loads it.
"""
function keep_opaque_closure_result!(
        results::OpaqueClosureResults, key::Tuple{Core.MethodInstance, Type}, @nospecialize(value),
        world::UInt, edges::Vector{Any}, activity_deps::Vector{Any} = Any[],
    )::Nothing
    generating_output() && return nothing
    validity = track_validity(edges, activity_deps, world)
    # Already invalidated: find it again at the next call.
    validity === nothing && return nothing
    # Read after `validity` follows the edges: a definition from here on invalidates it.
    newer = Base.get_world_counter() == world
    lock(OPAQUE_CLOSURE_RESULTS_LOCK)
    try
        results[key] = OpaqueClosureResult(value, world, newer, validity)
    finally
        unlock(OPAQUE_CLOSURE_RESULTS_LOCK)
    end
    return nothing
end

function clear_opaque_closure_results!()::Nothing
    lock(OPAQUE_CLOSURE_RESULTS_LOCK)
    try
        empty!(OPAQUE_CLOSURE_THUNKS)
        empty!(OPAQUE_CLOSURE_RETURN_TYPES)
    finally
        unlock(OPAQUE_CLOSURE_RESULTS_LOCK)
    end
    return nothing
end

"""
    callee_primal_return_type(mode, f, tt)

The return type of `f(args...)` for arguments of the types `tt`, as Enzyme's run-time
rules infer it for a callee they reach by dynamic dispatch: `Compiler.primal_return_type`
for the type of `f`, and for an opaque closure, the return type of its own method (see
[`opaque_closure_mi`](@ref)), inferred at the first call and kept for the next ones (see
[`OPAQUE_CLOSURE_RETURN_TYPES`](@ref)).
"""
# `Core.Typeof`: a callee that is a type is dispatched on as `Type{T}`, not by its own type.
@inline callee_primal_return_type(mode::Mode, f, ::Type{TT}) where {TT} = primal_return_type(mode, Core.Typeof(f), TT)

@static if OPAQUE_CLOSURES_DIFFERENTIATED
    function callee_primal_return_type(mode::Mode, f::Core.OpaqueClosure, ::Type{TT})::Type where {TT}
        mi = opaque_closure_mi(f, TT)
        key = (mi, typeof(mode))
        kept = opaque_closure_result(OPAQUE_CLOSURE_RETURN_TYPES, key)
        kept === nothing || return kept
        world = GPUCompiler.tls_world_age()
        rt = primal_return_type_world(mode, world, mi)
        # The edge of the generated `primal_return_type` of an ordinary callee.
        keep_opaque_closure_result!(OPAQUE_CLOSURE_RETURN_TYPES, key, rt, world, add_edge!(Any[], mi))
        return rt
    end
end

"""
    opaque_closure_thunks!(key, mi, FA, A, TT, Mode, width, ModifiedBetween, ReturnPrimal,
                           ShadowInit, ABI, ErrIfFuncWritten, RuntimeActivity, StrongZero,
                           AtomicAdd) -> Any

`thunk` for the method instance `mi` of an opaque closure, kept in
[`OPAQUE_CLOSURE_THUNKS`](@ref) under `key` until what it was compiled from changes: `mi`
itself, the rules and declarations of inactivity (see [`add_rule_edges!`](@ref)), and the
edges of the compilation.
"""
@noinline function opaque_closure_thunks!(
        key::Tuple{Core.MethodInstance, Type},
        mi::Core.MethodInstance,
        @nospecialize(FA::Type),
        @nospecialize(A::Type),
        @nospecialize(TT::Type),
        Mode::API.CDerivativeMode,
        width::Int,
        @nospecialize(ModifiedBetween::(NTuple{N, Bool} where {N})),
        ReturnPrimal::Bool,
        ShadowInit::Bool,
        @nospecialize(ABI::Type),
        ErrIfFuncWritten::Union{Bool, Tuple},
        RuntimeActivity::Bool,
        StrongZero::Bool,
        AtomicAdd::AtomicAddSetting,
    )
    world = GPUCompiler.tls_world_age()
    edges = add_edge!(Any[], mi)
    activity_deps = Base.IdSet{Any}()
    ts_ctx = JuliaContext()
    ctx = context(ts_ctx)
    activate(ctx)
    thunks = try
        thunkbase(
            mi, nothing, FA, A, TT, Mode, width, ModifiedBetween, ReturnPrimal, ShadowInit, ABI,
            ErrIfFuncWritten, RuntimeActivity, StrongZero, AtomicAdd, edges;
            activity_deps,
        )
    finally
        deactivate(ctx)
        dispose(ts_ctx)
    end
    keep_opaque_closure_result!(OPAQUE_CLOSURE_THUNKS, key, thunks, world, add_rule_edges!(edges, Mode), collect(Any, activity_deps))
    return thunks
end

"""
    callee_thunk(f, fakeworld, fa, a, tt, mode, width, modifiedbetween, returnprimal,
                 shadowinit, abi, erriffuncwritten, runtimeactivity, strongzero[, atomicadd])

`thunk` for the callee `f` that one of Enzyme's run-time rules reached by dynamic
dispatch: compiled for the type of `f`, and for an opaque closure, for its own method (see
[`opaque_closure_mi`](@ref)), whatever other closures of its type run. The thunks of a
closure's method are compiled at its first call and kept for the next ones (see
[`OPAQUE_CLOSURE_THUNKS`](@ref)).
"""
@inline function callee_thunk(
        f, fakeworld::Val{0}, fa::Type{FA}, a::Type{A}, tt::Type{TT}, mode::Val, width::Val,
        modifiedbetween::Val, returnprimal::Val, shadowinit::Val, abi::Type{ABI},
        erriffuncwritten::Val, runtimeactivity::Val, strongzero::Val, atomicadd::Val = Val(nothing),
    ) where {FA, A, TT, ABI}
    return thunk(
        fakeworld, fa, a, tt, mode, width, modifiedbetween, returnprimal, shadowinit, abi,
        erriffuncwritten, runtimeactivity, strongzero, atomicadd,
    )
end

@static if OPAQUE_CLOSURES_DIFFERENTIATED
    function callee_thunk(
            f::Core.OpaqueClosure, fakeworld::Val{0}, fa::Type{FA}, a::Type{A}, tt::Type{TT},
            mode::Val, width::Val, modifiedbetween::Val, returnprimal::Val, shadowinit::Val,
            abi::Type{ABI}, erriffuncwritten::Val, runtimeactivity::Val, strongzero::Val,
            atomicadd::Val = Val(nothing),
        ) where {FA, A, TT, ABI}
        mi = opaque_closure_mi(f, primal_argument_types(tt))
        key = (
            mi,
            Tuple{
                FA, A, TT, typeof(mode), typeof(width), typeof(modifiedbetween),
                typeof(returnprimal), typeof(shadowinit), ABI, typeof(erriffuncwritten),
                typeof(runtimeactivity), typeof(strongzero), typeof(atomicadd),
            },
        )
        thunks = opaque_closure_result(OPAQUE_CLOSURE_THUNKS, key)
        if thunks === nothing
            thunks = opaque_closure_thunks!(
                key, mi, FA, A, TT, val_parameter(mode), val_parameter(width),
                val_parameter(modifiedbetween), val_parameter(returnprimal),
                val_parameter(shadowinit), ABI, val_parameter(erriffuncwritten),
                val_parameter(runtimeactivity), val_parameter(strongzero),
                val_parameter(atomicadd),
            )
        end
        # The caller is about to call the derivative (see `derivative_report`).
        return noted_thunks(thunks)
    end
end

val_parameter(::Val{X}) where {X} = X

# The types of the values of the annotated arguments `TT`, folded where `TT` is known:
# `callee_thunk` needs them at every call of a closure.
Base.@assume_effects :foldable primal_argument_types(::Type{TT}) where {TT <: Tuple} = Tuple{map(eltype, TT.parameters)...}

"""
    callee_runtime_thunk(f, fakeworld, fa, a, tt, mode, width, modifiedbetween, returnprimal,
                         shadowinit, abi, erriffuncwritten, runtimeactivity, strongzero[, atomicadd])

`runtime_thunk` for the callee `f`, like [`callee_thunk`](@ref).
"""
@inline function callee_runtime_thunk(
        f, fakeworld::Val{0}, fa::Type{FA}, a::Type{A}, tt::Type{TT}, mode::Val, width::Val,
        modifiedbetween::Val, returnprimal::Val, shadowinit::Val, abi::Type{ABI},
        erriffuncwritten::Val, runtimeactivity::Val, strongzero::Val, atomicadd::Val = Val(nothing),
    ) where {FA, A, TT, ABI}
    return runtime_thunk(
        fakeworld, fa, a, tt, mode, width, modifiedbetween, returnprimal, shadowinit, abi,
        erriffuncwritten, runtimeactivity, strongzero, atomicadd,
    )
end

@static if OPAQUE_CLOSURES_DIFFERENTIATED
    function callee_runtime_thunk(
            f::Core.OpaqueClosure, fakeworld::Val{0}, fa::Type{FA}, a::Type{A}, tt::Type{TT},
            mode::Val, width::Val, modifiedbetween::Val, returnprimal::Val, shadowinit::Val,
            abi::Type{ABI}, erriffuncwritten::Val, runtimeactivity::Val, strongzero::Val,
            atomicadd::Val = Val(nothing),
        ) where {FA, A, TT, ABI}
        return callee_thunk(
            f, fakeworld, fa, a, tt, mode, width, modifiedbetween, returnprimal, shadowinit, abi,
            erriffuncwritten, runtimeactivity, strongzero, atomicadd,
        )
    end
end

# Construction. Before Julia 1.12 a closure is made by `jl_new_opaque_closure_jlcall`, whose
# arguments are the closure's argument type, the bounds of its return type, its method and
# the values it captures. The rules below give it a shadow (see `opaque_closure_shadow`).

"""
    OPAQUE_CLOSURE_CAPTURES_OFFSET

The position of the argument before the first captured value of a `julia.call` of
`jl_new_opaque_closure_jlcall`: the callee, `F`, the argument type, the bounds of the
return type and the method come first.
"""
const OPAQUE_CLOSURE_CAPTURES_OFFSET = 6

"""
    opaque_closure_shadow(oc::Core.OpaqueClosure, captures) -> Core.OpaqueClosure

A closure with the method, world and entry points of `oc` that captures `captures`. With
the shadow of the values `oc` captures, it is the shadow of `oc`: the derivative of the
closure's method finds the shadow of each captured value where the method reads the value.
Reverse mode gives a tuple with active data a `RefValue` of the same layout (see
`body_construct_augfwd`), which the derivative accumulates into.
"""
function opaque_closure_shadow(oc::Core.OpaqueClosure, @nospecialize(captures))::Core.OpaqueClosure
    OC = typeof(oc)
    @assert fieldname(OC, 1) === :captures
    fields = Base.setindex(ntuple(Base.Fix1(getfield, oc), fieldcount(OC)), captures, 1)
    return ccall(:jl_new_structt, Any, (Any, Any), OC, fields)::Core.OpaqueClosure
end

"""
    forward_capture_shadow(active::Bool, primal, shadow)

The tangent of a value an opaque closure captures in forward mode: its `shadow` when it is
active, otherwise the value itself if its type is guaranteed constant and else a zero.
"""
function forward_capture_shadow(active::Bool, @nospecialize(primal), @nospecialize(shadow))
    active && return shadow
    guaranteed_const(Core.Typeof(primal)) && return primal
    return make_zero(primal)
end

"""
    opaque_closure_shadow_fwd(activity, oc, shadows...)

The forward-mode shadow of the closure `oc`, given for each captured value its shadow if
it is active (`activity`), and the value itself otherwise.
"""
function opaque_closure_shadow_fwd(::Val{Activity}, oc::Core.OpaqueClosure, shadows::Vararg{Any, N})::Core.OpaqueClosure where {Activity, N}
    captures = map(forward_capture_shadow, Activity, oc.captures, shadows)
    return opaque_closure_shadow(oc, captures)
end

"""
    opaque_closure_primal(gutils, orig, normalR) -> Tuple{LLVM.Value, LLVM.IRBuilder}

The closure the derivative's copy of the construction `orig` made, which the shadow takes
its method and entry points from, and a builder positioned after it: the builder a rule
receives emits before that copy. When the derivative does not use the primal closure
(`normalR` is null), the copy is still in place, and the shadow keeps it.
"""
function opaque_closure_primal(gutils, orig::LLVM.CallInst, normalR)::Tuple{LLVM.Value, LLVM.IRBuilder}
    normal = unsafe_load(normalR)
    primal = normal == C_NULL ? new_from_original(gutils, orig) : LLVM.Instruction(normal)
    B = IRBuilder()
    position!(B, LLVM.after(primal))
    return primal, B
end

"""
    opaque_closure_shadows!(B, gutils, primal, captures) -> LLVM.Value

The shadow of the closure `primal` (an `LLVM.Value` per lane of the batch) from the shadow
of its captured values: `captures` is one value, or with `width > 1` an `AnyArray` of one
per lane, as `runtime_tuple_augfwd` returns them.
"""
function opaque_closure_shadows!(B::LLVM.IRBuilder, gutils, primal::LLVM.Value, captures::LLVM.Value)::LLVM.Value
    width = get_width(gutils)
    fn = unsafe_to_llvm(B, opaque_closure_shadow)
    width == 1 && return emit_apply_generic!(B, LLVM.Value[fn, primal, captures])
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    AT = LLVM.ArrayType(T_prjlvalue, Int(width))
    llty = convert(LLVMType, AnyArray(Int(width)))
    cal = LLVM.addrspacecast!(B, captures, LLVM.PointerType(T_jlvalue, Derived))
    cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
    shadow = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, primal.value_type)))
    for i in 1:width
        gep = LLVM.inbounds_gep!(B, AT, cal, [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)])
        caps = LLVM.load!(B, T_prjlvalue, gep)
        shadow = insert_value!(B, shadow, emit_apply_generic!(B, LLVM.Value[fn, primal, caps]), i - 1)
    end
    return shadow
end

"""
    opaque_closure_same_shadow(gutils, primal) -> LLVM.Value

The shadow of a closure that captures nothing: the closure itself, in every lane.
"""
function opaque_closure_same_shadow(B::LLVM.IRBuilder, gutils, primal::LLVM.Value)::LLVM.Value
    width = get_width(gutils)
    width == 1 && return primal
    shadow = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, primal.value_type)))
    for i in 1:width
        shadow = insert_value!(B, shadow, primal, i - 1)
    end
    return shadow
end

function common_new_opaque_closure_fwd(offset, B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(gutils, orig, needsPrimalP, needsShadowP, get_mode(gutils))
    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end
    primal, Bafter = opaque_closure_primal(gutils, orig, normalR)
    ops = @view orig.arguments[(offset + 1):end]
    if isempty(ops)
        unsafe_store!(shadowR, opaque_closure_same_shadow(Bafter, gutils, primal).ref)
        dispose(Bafter)
        return false
    end
    width = get_width(gutils)
    activity = Bool[]
    shadows = LLVM.Value[]
    for op in ops
        active = !is_constant_value(gutils, op)
        push!(activity, active)
        push!(shadows, active ? invert_pointer(gutils, op, B) : new_from_original(gutils, op))
    end
    fn = unsafe_to_llvm(Bafter, opaque_closure_shadow_fwd)
    act = unsafe_to_llvm(Bafter, Val((activity...,)))
    shadow = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, primal.value_type)))
    for w in 1:width
        args = LLVM.Value[fn, act, primal]
        for (active, s) in zip(activity, shadows)
            push!(args, (active && width != 1) ? extract_value!(Bafter, s, w - 1) : s)
        end
        lane = emit_apply_generic!(Bafter, args)
        shadow = width == 1 ? lane : insert_value!(Bafter, shadow, lane, w - 1)
    end
    dispose(Bafter)
    unsafe_store!(shadowR, shadow.ref)
    return false
end

function common_new_opaque_closure_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)::Bool
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(gutils, orig, needsPrimalP, needsShadowP, get_mode(gutils))
    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end
    primal, Bafter = opaque_closure_primal(gutils, orig, normalR)
    if length(orig.arguments) <= offset
        unsafe_store!(shadowR, opaque_closure_same_shadow(Bafter, gutils, primal).ref)
        dispose(Bafter)
        return false
    end
    width = get_width(gutils)
    # The shadow of the captured values, as for the tuple `jl_new_opaque_closure` makes of them.
    captures = generic_setup(
        orig,
        runtime_tuple_augfwd,
        width == 1 ? Any : AnyArray(Int(width)),
        gutils,
        offset + 1,
        B,
        false, enzyme_ctx;
        endcast = false,
        runtime_activity = true,
        strong_zero = false
    )
    unsafe_store!(shadowR, opaque_closure_shadows!(Bafter, gutils, primal, captures).ref)
    dispose(Bafter)
    unsafe_store!(tapeR, captures.ref)
    return false
end

function common_new_opaque_closure_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(gutils, orig, needsPrimalP, needsShadowP, API.DEM_ReverseModePrimal)
    if needsShadowP[] == 0 || is_constant_value(gutils, orig) || length(orig.arguments) <= offset
        return nothing
    end
    @assert tape !== C_NULL
    width = get_width(gutils)
    tape2 = if width != 1
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
        AT = LLVM.ArrayType(T_prjlvalue, Int(width))
        llty = convert(LLVMType, AnyArray(Int(width)))
        cal = LLVM.addrspacecast!(B, tape, LLVM.PointerType(T_jlvalue, Derived))
        cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
        lanes = LLVM.Value[]
        for i in 1:width
            gep = LLVM.inbounds_gep!(B, AT, cal, [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)])
            push!(lanes, LLVM.load!(B, T_prjlvalue, gep))
        end
        lanes
    else
        tape
    end
    # Accumulate the shadow of the captured values into the shadow of the arguments.
    generic_setup(
        orig,
        runtime_tuple_rev,
        Nothing,
        gutils,
        offset + 1,
        B,
        true, enzyme_ctx;
        tape = tape2,
        runtime_activity = false,
        strong_zero = false
    )
    return nothing
end

"""
    keep_referenced_jlcall_wrappers!(mod::LLVM.Module)

Rename every `jfptr_*` function of `mod` that is still used, so that GPUCompiler's `irgen`
keeps it. For a `:specfunc` job, `irgen` erases each `jfptr_*` function by name whether or
not it is used. Julia 1.10's codegen uses one when it builds an opaque closure in place,
which it does once the closure's method has an inferred code instance: the closure's
`invoke` field is the `jfptr_` wrapper of that method. Erasing the wrapper leaves the
constant stored into the field pointing at freed memory, and the first pass that reads it
crashes. (Julia 1.12 names that wrapper `j1_*`, which `irgen` keeps.)
"""
function keep_referenced_jlcall_wrappers!(mod::LLVM.Module)::Nothing
    for f in collect(LLVM.functions(mod))
        name = LLVM.name(f)
        startswith(name, "jfptr_") || continue
        isempty(LLVM.uses(f)) && continue
        LLVM.name!(f, "enzyme_jlcall_" * name[(ncodeunits("jfptr_") + 1):end])
    end
    return nothing
end

@static if OPAQUE_CLOSURES_DIFFERENTIATED
    function GPUCompiler.compile_method_instance(job::CompilerJob{<:Any, <:AbstractEnzymeCompilerParams})
        # A dynamic call: Julia discards this method with GPUCompiler's when a package has methods that
        # match calls in there, as StaticArrays' for `cconvert` do.
        result = Base.inferencebarrier(invoke)(GPUCompiler.compile_method_instance, Tuple{CompilerJob}, job)::Tuple
        keep_referenced_jlcall_wrappers!(result[1]::LLVM.Module)
        return result
    end
end

"""
    constant_function_pointer(val::LLVM.Value) -> Bool

Whether `val` is a function, or a constant cast of one: the entry points Julia's codegen
stores into an opaque closure it builds in place.
"""
function constant_function_pointer(val::LLVM.Value)::Bool
    while val isa LLVM.ConstantExpr
        val.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.API.LLVMPtrToInt) || return false
        val = val.operands[1]
    end
    return val isa LLVM.Function
end

"""
    TASK_WORLD_AGE_OFFSET

The offset of the `world_age` field of a `jl_task_t` from its `gcstack` field, which is
what `julia.get_pgcstack` returns: the next word.
"""
const TASK_WORLD_AGE_OFFSET = sizeof(Ptr{Cvoid})

"""
    type_world_age_loads!(mod::LLVM.Module, ctx)

Give each load of the current task's world age in `mod` the type tree of an integer. Julia's
codegen stores that age into an opaque closure it builds in place, whose captured values
may be active. Such a closure can live in a stack slot that nothing types, and without a
type libEnzyme cannot tell the age from a pointer: it would report the store as one of a
constant into active memory.
"""
function type_world_age_loads!(mod::LLVM.Module, ctx)::Nothing
    haskey(LLVM.functions(mod), "julia.get_pgcstack") || return nothing
    md = nothing
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst || continue
        T = inst.value_type
        (T isa LLVM.IntegerType && LLVM.width(T) == 8 * sizeof(Int)) || continue
        haskey(LLVM.metadata(inst), "enzyme_type") && continue
        base, offset = get_base_and_offset(inst.operands[1])
        offset == TASK_WORLD_AGE_OFFSET || continue
        base isa LLVM.CallInst || continue
        callee = base.called_operand
        (callee isa LLVM.Function && LLVM.name(callee) == "julia.get_pgcstack") || continue
        if md === nothing
            tree = TypeTree(API.DT_Integer, -1, ctx)
            md = to_md(tree, ctx)
            LLVM.dispose(tree)
        end
        inst.metadata["enzyme_type"] = md
    end
    return nothing
end

"""
    mark_opaque_closure_fields!(mod::LLVM.Module, enzyme_ctx)

Give the shadow of each opaque closure that Julia's codegen builds in place in `mod` the
world, method and entry points of the primal closure, as [`opaque_closure_shadow`](@ref) does
for one the runtime builds. Only the captured values of a closure carry derivatives. A
store into another field of a closure gets `CONSTANT_FIELD_STORE`, so a constant stored
there (the world, the method) goes to the shadow as it is. An entry point is a function,
and libEnzyme counts every function as active and would give it a shadow function, a
derivative with another signature: the store takes it through a `freeze` marked inactive
instead. The tags hold until `strip_activity_inactive_md!`.
"""
function mark_opaque_closure_fields!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Nothing
    for f in mod.functions, bb in f.blocks, inst in collect(bb.instructions)
        inst isa LLVM.StoreInst || continue
        base, offset = get_base_and_offset(inst.operands[2])
        legal, typ, _ = abs_typeof(base, enzyme_ctx)
        legal || continue
        at = opaque_closure_at(typ, offset)
        at === nothing && continue
        # The captured values, and a store of the whole closure, which covers them.
        at[2] < OPAQUE_CLOSURE_WORLD_OFFSET && continue
        inst.metadata[CONSTANT_FIELD_STORE] = MDNode(LLVM.Metadata[])
        val = inst.operands[1]
        constant_function_pointer(val) || continue
        B = IRBuilder()
        position!(B, LLVM.before(inst))
        inactive = freeze!(B, val)
        inactive.metadata["enzyme_inactive_val"] = MDNode(LLVM.Metadata[])
        LLVM.API.LLVMSetOperand(inst, 0, inactive)
    end
    return nothing
end
