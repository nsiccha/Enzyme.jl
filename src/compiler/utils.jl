"""
    EmitTypeNames[] = true

Also write the printed Julia type next to each type Enzyme records in the IR (the
`enzymejl_parmtype_str` attribute, and the `enzymejl_source_type_<T>` and
`enzymejl_allocart_name` metadata). They help reading IR dumps.
"""
const EmitTypeNames = Ref(false)

@enum(
    AllocFnKindEnum,
    AFKE_Unknown = 0,
    AFKE_Alloc = 1,
    AFKE_Realloc = 2,
    AFKE_Free = 4,
    AFKE_Uninitialized = 8,
    AFKE_Zeroed = 16,
    AFKE_Aligned = 32,
)

struct AllocFnKind
    data::UInt32
    AllocFnKind() = new(0)
    AllocFnKind(x::UInt32) = new(x)
    AllocFnKind(x::AllocFnKindEnum) = new(UInt32(x))
end

function Base.:|(lhs::AllocFnKind, rhs::AllocFnKind)
    return AllocFnKind(UInt32(lhs.data) | UInt32(rhs.data))
end

# Memory effects, as encoded in the `memory` attribute on LLVM 16+, are handled with
# LLVM.jl's `MemoryEffects`, which knows the memory locations of each LLVM version.
set_readonly(effects::LLVM.MemoryEffects) = effects & LLVM.MemoryEffects(:read)

is_readonly(effects::LLVM.MemoryEffects) = effects.access in (:none, :read)
is_readnone(effects::LLVM.MemoryEffects) = effects.access == :none
is_writeonly(effects::LLVM.MemoryEffects) = effects.access in (:none, :write)

Base.@assume_effects :removable :foldable :nothrow is_noreturn(f::LLVM.Function)::Bool =
    haskey(f.function_attributes, :noreturn)

Base.@assume_effects :removable :foldable :nothrow is_nounwind(f::LLVM.Function)::Bool =
    haskey(f.function_attributes, :nounwind)

"""
    enzyme_math_name(f::LLVM.Function)::Union{Nothing, String}

The name under which Enzyme handles the calls of `f` itself, instead of differentiating
its body, or `nothing` for a function it differentiates: the value of the `enzyme_math`
attribute (`handleCustom`), such as a BLAS routine, a known function or `"enzyme_custom"`
for a custom rule (`custom_rule_callee`). No other attribute carries this.
"""
function enzyme_math_name(f::LLVM.Function)::Union{Nothing, String}
    attr = LLVM.API.LLVMGetStringAttributeAtIndex(
        f, reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeFunctionIndex),
        "enzyme_math", length("enzyme_math"),
    )
    attr == C_NULL && return nothing
    return LLVM.StringAttribute(attr).value
end

"""
    custom_rule_callee(f::LLVM.Value)::Bool

Whether `f` is a function whose derivative is a custom rule (`EnzymeRules`). Its body is
the primal alone: the rule may also read anything its arguments lead to, in either pass.
"""
custom_rule_callee(@nospecialize(f::LLVM.Value))::Bool =
    isa(f, LLVM.Function) && enzyme_math_name(f) == "enzyme_custom"

"""
    known_blas_routine(f::LLVM.Function)::Bool

Whether `f` is a BLAS or LAPACK routine libEnzyme handles itself
(`API.supports_blas_library_call`). Julia 1.12 and later declare a library routine that
Julia resolves at run time under a name of the call site
(`ejlstr\$dgemv_64_\$libblastrampoline.so.5`), and `enzyme_math_name` names the routine.
"""
known_blas_routine(f::LLVM.Function)::Bool =
    API.supports_blas_library_call(something(enzyme_math_name(f), f.name)) === true

# The attributes of argument `i` of `call`, those of the callee's parameter included. A vararg
# argument has no parameter, only the call's own attributes.
function call_argument_attributes(call::LLVM.CallInst, i::Int)::Vector{LLVM.Attribute}
    attrs = collect(call.argument_attributes[i])
    callee = call.called_operand
    if isa(callee, LLVM.Function) && i <= length(callee.parameters)
        append!(attrs, collect(callee.parameter_attributes[i]))
    end
    return attrs
end

"""
    clear_nounwind!(f::LLVM.Function, done = Set{LLVM.Function}())

Remove `nounwind` from `f`, from every call of `f`, and from each calling
function in turn, so that a throw inserted into `f` may unwind through its
callers. Share `done` across a batch of throws to visit common callers once.

Enzyme's preprocessing marks every call it differentiates `willreturn`, and
inlining a `nounwind` function marks the calls it inlines `nounwind`. A
`noreturn` throw that is also `nounwind` and `willreturn` can neither return,
unwind nor run forever, so LLVM treats it as unreachable and deletes it,
together with every path that leads to it.
"""
function clear_nounwind!(f::LLVM.Function, done::Set{LLVM.Function} = Set{LLVM.Function}())
    todo = LLVM.Function[f]
    while !isempty(todo)
        cur = pop!(todo)
        if cur in done
            continue
        end
        push!(done, cur)
        delete!(cur.function_attributes, :nounwind)
        for u in cur.uses
            call = u.user
            if !isa(call, LLVM.CallBase) || call.called_operand != cur
                continue
            end
            delete!(call.function_attributes, :nounwind)
            push!(todo, call.parent.parent)
        end
    end
    return nothing
end

"""
    is_float_data(ty::LLVM.LLVMType)::Bool

Whether a value of type `ty` is floating-point data (a float or a vector of
floats), which cannot refer to memory.
"""
is_float_data(::LLVM.LLVMType) = false
is_float_data(::LLVM.FloatingPointType) = true
is_float_data(ty::LLVM.VectorType) = is_float_data(ty.element_type)

"""
    is_inactive_operand(call, fn, val, world)::Bool

Whether `call` passes `val` only by reference (`BITS_REF` or `MUT_REF`) to
parameters of the Julia function `fn` whose declared type (`enzymejl_parmtype`)
cannot hold derivative data that a write could change (`active_reg` is
`ActiveState` or `AnyState`). Nothing `fn` does through `val` then writes
derivative data, whether or not its body can be inspected.
"""
function is_inactive_operand(call::LLVM.CallInst, fn::LLVM.Function, @nospecialize(val::LLVM.Value), world::UInt)::Bool
    found = false
    nparms = length(fn.parameters)
    for (i, op) in enumerate(call.arguments)
        op == val || continue
        i <= nparms || return false
        typ, byref = enzyme_extract_parm_type(fn, i, false)
        (typ === nothing || byref === nothing) && return false
        (byref == GPUCompiler.BITS_REF || byref == GPUCompiler.MUT_REF) || return false
        reg = active_reg(typ, world)
        (reg == ActiveState || reg == AnyState) || return false
        found = true
    end
    return found
end

# Whether a bundle keeps val alive. An unknown bundle using val prevents
# the proof. A rooted value can still occur in the regular arguments.
function rooted_call_operand(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Union{Bool, Nothing}
    rooted = false
    for bundle in call.operand_bundles
        val in bundle.inputs || continue
        bundle.tag == "jl_roots" || return nothing
        rooted = true
    end
    return rooted
end

"""
    is_readonly_call_operand(call, fn, val, world, enzyme_ctx)::Bool

Whether `call` only keeps `val` alive in a Julia GC root bundle, or passes it
as a noncaptured, readonly raw data pointer. Every argument position receiving
`val` must be `nocapture` and `readonly` (or `readnone`). The pointee's Julia
type must not hold references to derivative data: readonly on an array header
alone does not prevent writing through the data pointer loaded from it.
For pointer offsets and merges, every possible base must satisfy that proof.
"""
function is_readonly_call_operand(call::LLVM.CallInst, fn::LLVM.Function, @nospecialize(val::LLVM.Value), world::UInt, enzyme_ctx::EnzymeContext)::Bool
    call.called_operand == val && return false
    rooted = rooted_call_operand(call, val)
    rooted === nothing && return false
    found = false
    nparms = length(fn.parameters)
    for (i, op) in enumerate(call.arguments)
        op == val || continue
        i <= nparms || return false
        reads_only = false
        captures_nothing = false
        for attrs in (fn.parameter_attributes[i], call.argument_attributes[i])
            reads_only |= haskey(attrs, :readonly) || haskey(attrs, :readnone)
            captures_nothing |= any(is_nocapture_attr, attrs)
        end
        reads_only && captures_nothing || return false
        found = true
    end
    found || return rooted
    # Pointer offsets and merges need not retain one exact Julia type (a
    # runtime byte offset in Julia's BLAS wrappers, for example). Prove every
    # possible base instead. Follow no loads here: loading an inner pointer
    # needs its own type proof, not the type of the header it came from.
    todo = LLVM.Value[val]
    seen = Set{LLVM.Value}()
    found_base = false
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        if cur isa LLVM.GetElementPtrInst || cur isa LLVM.BitCastInst ||
                cur isa LLVM.AddrSpaceCastInst || cur isa LLVM.IntToPtrInst ||
                cur isa LLVM.PtrToIntInst
            push!(todo, cur.operands[1])
            continue
        elseif cur isa LLVM.PHIInst
            for (value, _) in cur.incoming
                push!(todo, value)
            end
            continue
        elseif cur isa LLVM.SelectInst
            push!(todo, cur.operands[2], cur.operands[3])
            continue
        end
        base, _ = get_base_and_offset(cur)
        legal, typ, byref = abs_typeof(base, enzyme_ctx)
        legal && byref == GPUCompiler.BITS_VALUE || return false
        (typ <: Ptr || typ <: Core.LLVMPtr) || return false
        reg = active_reg(ptreltype(typ), world)
        (reg == ActiveState || reg == AnyState) || return false
        found_base = true
    end
    return found_base
end

"""
    readonly_checked_params(primalf, TT, err_if_written, world)::Vector{LLVM.Value}

The parameters of `primalf` whose data the readonly check follows. `err_if_written`
is `true` for the function argument alone (`err_if_func_written`), or a tuple with
one entry per element of `TT.parameters`, the function first, as the rules of a
dynamic call request it (`src/rules/jitrules.jl`): `true`, `false`, or places that are
read later, which are not for this check (`ReadLaterArg`). Only arguments whose type can
hold derivative data (`DupState` / `MixedState`) are followed.
"""
function readonly_checked_params(primalf::LLVM.Function, @nospecialize(TT::Type), err_if_written::Union{Bool, Tuple}, world::UInt)::Vector{LLVM.Value}
    checked = LLVM.Value[]
    parms = collect(primalf.parameters)
    # Lowered parameters: `swiftself`, then one per argument that is not a ghost.
    idx = Int(has_swiftself(primalf))
    for (i, T) in enumerate(TT.parameters::Core.SimpleVector)
        source_typ = eltype(T)
        if isghostty(source_typ) || Core.Compiler.isconstType(source_typ)
            continue
        end
        idx += 1
        check = err_if_written isa Bool ? (i == 1 && err_if_written) : err_if_written[i] === true
        check || continue
        reg = active_reg(source_typ, world)
        if reg == DupState || reg == MixedState
            push!(checked, parms[idx])
        end
    end
    return checked
end

"""
    is_fresh_object(val::LLVM.Value)::Bool

Whether `val` is an object this function allocates (`julia.gc_alloc_obj`), such as
the box Julia makes of a value it passes to a dynamic call.
"""
function is_fresh_object(@nospecialize(val::LLVM.Value))::Bool
    isa(val, LLVM.CallInst) || return false
    fn = val.called_operand
    return isa(fn, LLVM.Function) && fn.name == "julia.gc_alloc_obj"
end

# The public `jl_` name of a function of Julia's runtime, which libjulia-internal exports as
# `ijl_`. Any other name is returned as it is.
public_runtime_name(name::String)::String =
    startswith(name, "ijl_") ? String(SubString(name, 2)) : name

# Builtins of Julia that write no memory their arguments refer to, by the name of the C function that
# implements them (`src/builtins.c` in Julia). They read their arguments, or put them into a new object, and
# what they return can hold the arguments (`tuple`, `svec`) or lead to their data (`getfield`, `memoryrefnew`).
# That a function is in `inactivefns` does not say this: it holds no derivative, but it can write.
const NONWRITING_BUILTINS = (
    "jl_f_tuple",
    "jl_f_svec",
    "jl_f_getfield",
    "jl_f__svec_ref",
    "jl_f_memoryrefnew",
    "jl_f_typeassert",
    "jl_f_isa",
    "jl_f_is",
    "jl_f_typeof",
    "jl_f_sizeof",
    "jl_f_nfields",
    "jl_f_isdefined",
    "jl_f_ifelse",
    # Questions about types. The last one finds the static parameters of a method that Julia inlined.
    "jl_f_issubtype",
    "jl_f_apply_type",
    "jl_f_fieldtype",
    "jl_f__typevar",
    "jl_f__compute_sparams",
)

# The same for functions of Julia's runtime that compiled code calls directly: `copy` of an `Array` before
# Julia 1.11, the test behind `x::T` and `x isa T` for a `T` that is not concrete, and `Base.donotdelete`.
const NONWRITING_RUNTIME_FUNCTIONS = ("jl_array_copy", "jl_subtype", "jl_f_donotdelete")

"""
    is_nonwriting_runtime_call(call::LLVM.CallInst)::Bool

Whether `call` reads its arguments, or builds a new object from them, but writes
no memory they refer to: a `julia.call` of one of the `NONWRITING_BUILTINS`, such as
`tuple`, `getfield` or `isa` (builtins take and return boxed values, as the code around
a dynamic call does), or a call of one of the `NONWRITING_RUNTIME_FUNCTIONS`.
"""
function is_nonwriting_runtime_call(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    isa(fn, LLVM.Function) || return false
    builtin = fn.name == "julia.call"
    if builtin
        fn = call.operands[1]
        isa(fn, LLVM.Function) || return false
    end
    nm = public_runtime_name(fn.name)
    return nm in (builtin ? NONWRITING_BUILTINS : NONWRITING_RUNTIME_FUNCTIONS)
end

"""
    local_memory_base(ptr::LLVM.Value)

The memory `ptr` points into, through GEPs and casts, when it belongs to the
function: a stack slot (`alloca`) or an object it allocates (`is_fresh_object`).
`nothing` otherwise.
"""
function local_memory_base(@nospecialize(ptr::LLVM.Value))
    base = ptr
    while isa(base, LLVM.BitCastInst) ||
            isa(base, LLVM.AddrSpaceCastInst) ||
            isa(base, LLVM.GetElementPtrInst)
        base = base.operands[1]
    end
    return (isa(base, LLVM.AllocaInst) || is_fresh_object(base)) ? base : nothing
end

"""
    is_pointerfree_copy(call::LLVM.CallInst, enzyme_ctx)::Bool

Whether a `memcpy` / `memmove` copies bytes of a Julia type that holds no
references and no raw pointers (`has_bits_refs`; `Base.datatype_pointerfree` holds
for a `Ptr`), known from the type either pointer points to. Such bytes cannot
refer to memory.
"""
function is_pointerfree_copy(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Bool
    for ptr in (call.operands[1], call.operands[2])
        base, _ = get_base_and_offset(ptr)
        legal, jTy, byref = abs_typeof(base, enzyme_ctx)
        legal || continue
        if byref == GPUCompiler.BITS_VALUE && jTy <: Ptr
            jTy = eltype(jTy)
        end
        if isa(jTy, DataType) && Base.isconcretetype(jTy) && Base.datatype_pointerfree(jTy) &&
                !has_bits_refs(jTy)
            return true
        end
    end
    return array_size_copy(call, enzyme_ctx)
end

"""
    array_size_copy(call::LLVM.CallInst, enzyme_ctx)::Bool

Whether the `memcpy` or `memmove` `call` copies nothing but bytes of the size of an
`Array`, which is a field of the array from Julia 1.11 on.
"""
function array_size_copy(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Bool
    @static if VERSION >= v"1.11-"
        # BLAS dimension errors copy A.size into a tuple in a LazyString.
        # Both whole objects hold references, but the copied dimensions cannot
        # alias the array's storage. Check the entire byte range of the source.
        count = call.operands[3]
        count isa LLVM.ConstantInt || return false
        base, offset = get_base_and_offset(call.operands[2])
        known, T, byref = abs_typeof(base, enzyme_ctx)
        known && byref == GPUCompiler.MUT_REF && isconcretetype(T) && T <: Array || return false
        first = Int(fieldoffset(T, Base.fieldindex(T, :size)))
        size = sizeof(fieldtype(T, :size))
        bytes = convert(Int, count)
        return first <= offset && 0 <= bytes <= size && offset - first <= size - bytes
    end
    return false
end

"""
    is_pointerfree_runtime_copy(call::LLVM.CallInst, val, enzyme_ctx)::Bool

Whether `call` is a Julia runtime copy of elements that hold no references and no raw
pointers (`isbitstype`, or a union of such types, without `has_bits_refs`), which
reads `val` and fills fresh memory with bytes: `jl_array_copy` (`copy` of an
`Array` before Julia 1.11), or
`jl_genericmemory_copyto` (`unsafe_copyto!` of `Memory` on Julia 1.11+, for an
element type Julia does not copy with a `memmove`, such as
`Union{Missing, Float64}`) with `val` among its source operands only. The element
type comes from the Julia type of the array or memory. Such bytes cannot refer to
memory, so nothing that writes the copy, or passes it on, reaches memory of the
argument; `is_pointerfree_copy` says the same of a `memcpy` / `memmove`.
"""
function is_pointerfree_runtime_copy(call::LLVM.CallInst, @nospecialize(val::LLVM.Value), enzyme_ctx::EnzymeContext)::Bool
    fn = call.called_operand
    isa(fn, LLVM.Function) || return false
    nm = public_runtime_name(fn.name)
    if nm == "jl_array_copy"
        legal, jTy, _ = abs_typeof(call, enzyme_ctx)
        (legal && isa(jTy, DataType) && jTy <: Array) || return false
    elseif nm == "jl_genericmemory_copyto"
        # (dest memory, dest data, src memory, src data, length)
        ops = call.arguments
        length(ops) == 5 || return false
        (val == ops[1] || val == ops[2]) && return false
        (val == ops[3] || val == ops[4]) || return false
        legal, jTy, _ = abs_typeof(ops[3], enzyme_ctx)
        @static if VERSION >= v"1.11-"
            (legal && isa(jTy, DataType) && jTy <: GenericMemory) || return false
        else
            return false
        end
    else
        return false
    end
    T = eltype(jTy)
    return (isbitstype(T) || Base.isbitsunion(T)) && !has_bits_refs(T)
end

"""
    is_throw_runtime_call(call::LLVM.CallInst)::Bool

Whether `call` is a Julia runtime function that throws what it receives (`jl_throw`,
`jl_rethrow_other`) or a `BoundsError` holding it (`jl_bounds_error_int`, …). It
writes nothing it receives, but a `catch` can read what it throws.
"""
function is_throw_runtime_call(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    isa(fn, LLVM.Function) || return false
    return public_runtime_name(fn.name) in (
        "jl_throw",
        "jl_rethrow_other",
        "jl_bounds_error",
        "jl_bounds_error_v",
        "jl_bounds_error_int",
        "jl_bounds_error_ints",
        "jl_bounds_error_tuple_int",
        "jl_bounds_error_unboxed_int",
    )
end

"""
    is_write_barrier(call::LLVM.CallInst)::Bool

Whether `call` is Julia's GC write barrier (`julia.write_barrier`), which tells the
collector that a reference was stored into an object. It writes no memory the program
reads: the store itself is a separate instruction.
"""
function is_write_barrier(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    return isa(fn, LLVM.Function) && fn.name == "julia.write_barrier"
end

# The runtime functions that read a caught exception.
const CAUGHT_EXCEPTION_READS = ("jl_current_exception", "ijl_current_exception", "jl_get_excstack", "ijl_get_excstack")

"""
    caught_exception_reads(mod::LLVM.Module)::Vector{LLVM.Value}

The calls in `mod` that read a caught exception: `jl_current_exception` (`catch e`)
and `jl_get_excstack` (`current_exceptions()`).
"""
function caught_exception_reads(mod::LLVM.Module)::Vector{LLVM.Value}
    reads = LLVM.Value[]
    fns = mod.functions
    for nm in CAUGHT_EXCEPTION_READS
        haskey(fns, nm) || continue
        for u in (fns[nm]).uses
            call = u.user
            if isa(call, LLVM.CallInst)
                push!(reads, call)
            end
        end
    end
    return reads
end

"""
    ReadonlyWalkState

What the walks of one readonly check share (`readonly_walk!`).

- `shared`: per callee called from several sites and parameter positions that
  receive the data, whether a walk of its body found a possible write and whether
  the data reached its `ret`.
- `caught`: the calls that read a caught exception, not yet followed.
- `thrown`: whether data may have been thrown, by a runtime call or by the method a
  dynamic call reaches. A `catch` can then read it, so `caught` is followed too.
- `recursive`: per function with a body, whether it can call itself through direct
  calls (`calls_itself`).
- `copy_budget`: how many more instructions copies of callees may add to the module
  (`readonly_callee_copy!`); `-1` until the first copy sets it.
"""
struct ReadonlyWalkState
    shared::Dict{Tuple{LLVM.Function, Vector{Int}}, Tuple{Bool, Bool}}
    caught::Vector{LLVM.Value}
    thrown::Base.RefValue{Bool}
    recursive::Dict{LLVM.Function, Bool}
    copy_budget::Base.RefValue{Int}
end
ReadonlyWalkState(mod::LLVM.Module) = ReadonlyWalkState(
    Dict{Tuple{LLVM.Function, Vector{Int}}, Tuple{Bool, Bool}}(), caught_exception_reads(mod), Ref(false),
    Dict{LLVM.Function, Bool}(), Ref(-1),
)

"""
    instruction_count(fn::LLVM.Function)::Int

The number of instructions in the body of `fn`.
"""
function instruction_count(fn::LLVM.Function)::Int
    n = 0
    for bb in fn.blocks
        for _ in bb.instructions
            n += 1
        end
    end
    return n
end

"""
    calls_itself(fn::LLVM.Function, recursive::Dict{LLVM.Function, Bool})::Bool

Whether `fn` can reach a call of itself through direct calls of functions with a
body: recursion, also through other functions. Cached in `recursive`.
"""
function calls_itself(fn::LLVM.Function, recursive::Dict{LLVM.Function, Bool})::Bool
    cached = get(recursive, fn, nothing)
    cached === nothing || return cached
    found = false
    todo = LLVM.Function[fn]
    seen = Set{LLVM.Function}(todo)
    while !found && !isempty(todo)
        cur = pop!(todo)
        for bb in cur.blocks, inst in bb.instructions
            isa(inst, LLVM.CallBase) || continue
            callee = inst.called_operand
            isa(callee, LLVM.Function) || continue
            if callee == fn
                found = true
                break
            end
            if !isempty(callee.blocks) && !(callee in seen)
                push!(seen, callee)
                push!(todo, callee)
            end
        end
    end
    recursive[fn] = found
    return found
end

"""
    READONLY_COPY_FLOOR

The fewest instructions copies of callees may add during one readonly check
(`readonly_callee_copy!`), however small the module.
"""
const READONLY_COPY_FLOOR = 10_000

"""
    readonly_callee_copy!(call, fn, state)::Union{Nothing, LLVM.Function}

Make `call` call a copy of `fn`, its callee, which no other call reaches, and return
the copy. The readonly walk gives a call the copy when `fn` has several call sites
and its body may write the data `call` passes: walked like a callee with one call
site, the copy gets each throw where it may write that data, so the throw fires on
the paths that reach the write, and other callers keep `fn` unchanged. The copy
computes what `fn` computes.

`nothing`, with nothing changed, when `fn` is not copied: when Enzyme handles its
calls by its name (`enzyme_math`, a custom derivative rule among them), since the copy
would not be that function; when `fn` can call itself (`calls_itself`), since each copy
would call `fn` again; and once the copies made during one check would add more
instructions than the module had when they began, or than `READONLY_COPY_FLOOR` in a
smaller module. That bounds the code a chain of shared callees, each copied for every
call of the one above, can add.
"""
function readonly_callee_copy!(call::LLVM.CallInst, fn::LLVM.Function, state::ReadonlyWalkState)::Union{Nothing, LLVM.Function}
    enzyme_math_name(fn) === nothing || return nothing
    calls_itself(fn, state.recursive) && return nothing
    if state.copy_budget[] < 0
        total = 0
        for f in LLVM.parent(fn).functions
            total += instruction_count(f)
        end
        state.copy_budget[] = max(total, READONLY_COPY_FLOOR)
    end
    n = instruction_count(fn)
    n <= state.copy_budget[] || return nothing
    state.copy_budget[] -= n
    # Both functions stay in the module, so its debug information is copied too.
    dup = LLVM.clone(fn; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    dup.linkage = LLVM.Linkage.Internal
    call.called_function = dup
    # The copy is this call's own: its derivative is no one else's (`mark_shared_callee!`).
    haskey(dup.function_attributes, SHARED_CALLEE_ATTR) && delete!(dup.function_attributes, SHARED_CALLEE_ATTR)
    # The `catch` blocks of the copy can read data thrown in it, like those of
    # the module that `state.caught` started with.
    for bb in dup.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        callee = inst.called_operand
        if isa(callee, LLVM.Function) && callee.name in CAUGHT_EXCEPTION_READS
            push!(state.caught, inst)
        end
    end
    return dup
end

const READONLY_OPERANDS_MD = "enzymejl_readonly_operands"

# On a call of a run-time rule through `Base.invoke_in_world`: the name of the rule. Julia lowers
# the call to one that takes its arguments from memory, so the derivative report cannot read the
# rule off the call itself.
const RUNTIME_RULE_MD = "enzymejl_runtime_rule"

"""
    dynamic_call_operands(call::LLVM.CallInst)

For a `julia.call` / `julia.call2` that dispatches at run time (`jl_apply_generic`,
`jl_invoke`, `invokelatest`, `invoke_in_world`, `_apply_iterate`), the index in
`arg_operands_view(call)` of the function it calls, the first of the operands the
dynamic-call rules (`generic_setup`, `src/rules/jitrules.jl`) pass on, and whether
the arguments after it are splatted (`_apply_iterate`). `nothing` for any other
call. The indices follow the handlers in `src/rules/llvmrules.jl`.
"""
function dynamic_call_operands(call::LLVM.CallInst)
    jlcall = call.called_operand
    isa(jlcall, LLVM.Function) || return nothing
    jlname = jlcall.name
    (jlname == "julia.call" || jlname == "julia.call2") || return nothing
    fn = call.operands[1]
    isa(fn, LLVM.Function) || return nothing
    nm = fn.name
    if jlname == "julia.call2"
        return nm in ("ijl_invoke", "jl_invoke") ? (3, false) : nothing
    end
    if nm in ("ijl_apply_generic", "jl_apply_generic")
        return (2, false)
    elseif nm in (
            "ijl_f__apply_latest",
            "ijl_f__call_latest",
            "ijl_f_invokelatest",
            "jl_f__apply_latest",
            "jl_f__call_latest",
            "jl_f_invokelatest",
        )
        return (3, false)
    elseif nm in ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world")
        return (4, false)
    elseif nm in ("ijl_f__apply_iterate", "jl_f__apply_iterate")
        return (4, true)
    end
    return nothing
end

"""
    readonly_operands(call::LLVM.Instruction)::Vector{Int}

The operands of a dynamic call whose data the readonly check left to the method
the call reaches (`defer_readonly_operand!`), numbered as the dynamic-call rules
see them: 1 is the called function, 2 its first argument.
"""
function readonly_operands(call::LLVM.Instruction)::Vector{Int}
    haskey(call.metadata, READONLY_OPERANDS_MD) || return Int[]
    mds = (call.metadata[READONLY_OPERANDS_MD]).operands[1]::MDString
    return Int[parse(Int, s) for s in split(Base.convert(String, mds), ",")]
end

# The operands of a dynamic call that lead to a `Const` argument that may be read after the call, with the
# places that are read.
const READ_LATER_OPERANDS_MD = "enzymejl_read_later_operands"

# With more places than this in one operand, all that is reached from a field of it counts as read if one of them
# is there. Each set of places has a derivative of its own.
const MAX_READ_LATER_PLACES = 32

"""
    read_later_operands(call::LLVM.Instruction)

The operands of `call` that lead to such an argument, numbered like `readonly_operands`, each with a place
in it that is read (`StoragePath`): the byte offsets of the pointers on the way, the byte in the last
block, and whether everything reached from there counts as read.
"""
function read_later_operands(call::LLVM.Instruction)::Vector{Tuple{Int, Vector{Int}, Int, Bool}}
    found = Tuple{Int, Vector{Int}, Int, Bool}[]
    haskey(call.metadata, READ_LATER_OPERANDS_MD) || return found
    text = Base.convert(String, (call.metadata[READ_LATER_OPERANDS_MD]).operands[1]::MDString)
    numbers = Int[parse(Int, s) for s in split(text, ",")]
    at = 1
    while at <= length(numbers)
        n = numbers[at + 3]
        push!(found, (numbers[at], numbers[(at + 4):(at + 3 + n)], numbers[at + 1], numbers[at + 2] == 1))
        at += 4 + n
    end
    return found
end

# Record on the dynamic call `call` that what `operands` has may be read after it (`read_later_operands`).
function note_read_later!(call::LLVM.CallInst, operands::Vector{Tuple{Int, Vector{Int}, Int, Bool}})::Nothing
    numbers = Int[]
    for (i, fields, offset, deep) in sort!(union!(read_later_operands(call), operands))
        push!(numbers, i, offset, deep, length(fields))
        append!(numbers, fields)
    end
    call.metadata[READ_LATER_OPERANDS_MD] = MDNode(LLVM.Metadata[MDString(join(numbers, ","))])
    return nothing
end

# The places in operand `i` among `operands` (`read_later_operands`) as a value that can be a type parameter,
# or `nothing` if there are none.
function read_later_places(operands::Vector{Tuple{Int, Vector{Int}, Int, Bool}}, i::Int)::Union{Nothing, Tuple}
    places = Tuple[]
    for (operand, fields, offset, deep) in operands
        operand == i && push!(places, (Tuple(fields), offset, deep))
    end
    isempty(places) && return nothing
    length(places) > MAX_READ_LATER_PLACES || return Tuple(places)
    for (k, (fields, _, _)) in enumerate(places)
        # The numbers of an array are behind its first field, so they stay apart from those of another array in a tuple.
        places[k] = (fields[1:min(1, length(fields))], typemin(Int), true)
    end
    return Tuple(unique!(places))
end

# A number for the places in `places` (`read_later_places`), for the name of a job. All types are known here:
# with `hash(places)`, a method for `>` in another package discarded the native code of the compiler.
function places_hash(@nospecialize(places::Tuple))::UInt
    h = UInt(0)
    for place in places
        fields, offset, deep = place::Tuple{Tuple, Int, Bool}
        for field in fields
            h = hash(field::Int, h)
        end
        h = hash(deep, hash(offset, hash(length(fields), h)))
    end
    return h
end

# Whether `inst` calls a method that is only known when the program runs, with each of its arguments on its own.
function is_dispatch(@nospecialize(inst::LLVM.Value))::Bool
    isa(inst, LLVM.CallInst) || return false
    found = dynamic_call_operands(inst)
    return found !== nothing && !last(found)
end

"""
    defer_readonly_operand!(call::LLVM.CallInst, val::LLVM.Value)::Bool

Whether the readonly check can leave `val`, an operand of `call`, to the method a
dynamic call reaches (`dynamic_call_operands`). It can when `val` is the called
function or, unless the arguments are splatted, one of its arguments. The
positions are then recorded on `call` (`readonly_operands`), and the rules of
`src/rules/jitrules.jl` compile the derivative of that method with the check on
them. What the call returns is followed like the other values the walk meets.
"""
function defer_readonly_operand!(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    dyn = dynamic_call_operands(call)
    dyn === nothing && return false
    first, splat = dyn
    positions = readonly_operands(call)
    for (i, op) in enumerate(call.arguments)
        op == val || continue
        (i < first || (splat && i != first)) && return false
        push!(positions, i - first + 1)
    end
    call.metadata[READONLY_OPERANDS_MD] =
        MDNode(LLVM.Metadata[MDString(join(sort!(unique!(positions)), ","))])
    return true
end

"""
    is_readonly(attr::LLVM.Attribute)::Bool

Whether `attr` on its own establishes that the function or argument position it
is attached to is only read from. That is `readonly` / `readnone`, and on LLVM
16+ a `memory` effect whose modref is read-only.
"""
Base.@assume_effects :removable :foldable :nothrow function is_readonly(attr::LLVM.Attribute)::Bool
    if attr.kind == :readonly
        return true
    end
    if attr.kind == :readnone
        return true
    end
    if attr.kind == :memory
        if is_readonly(LLVM.MemoryEffects(attr))
            return true
        end
    end
    return false
end

Base.@assume_effects :removable :foldable :nothrow function is_readonly(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    for attr in collect(f.function_attributes)
        if is_readonly(attr)
            return true
        end
    end
    return false
end

Base.@assume_effects :removable :foldable :nothrow function is_readnone(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    return is_readnone(LLVM.MemoryEffects(f.memory_effects))
end

Base.@assume_effects :removable :foldable :nothrow function is_writeonly(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    return is_writeonly(LLVM.MemoryEffects(f.memory_effects))
end

function set_readonly!(fn::LLVM.Function)
    # without a `memory` attribute (or on LLVM 15, one of the attributes it replaced),
    # a function may access any memory
    old = LLVM.MemoryEffects(fn.memory_effects)
    eff = set_readonly(old)
    fn.memory_effects = eff
    return old != eff
end

# declares a function for `get_function!`
struct FunctionDeclaration <: Function
    mod::LLVM.Module
    name::String
    FT::LLVM.FunctionType
    attrs::Vector{LLVM.Attribute}
    memory_effects::Union{Nothing, LLVM.MemoryEffects}
end

function (decl::FunctionDeclaration)()
    F = LLVM.Function(decl.mod, decl.name, decl.FT)
    append!(F.function_attributes, decl.attrs)
    if decl.memory_effects !== nothing
        F.memory_effects = decl.memory_effects
    end
    return F
end

function get_function!(
        mod::LLVM.Module,
        name::String,
        FT::LLVM.FunctionType,
        attrs::Vector{LLVM.Attribute} = LLVM.Attribute[];
        memory_effects::Union{Nothing, LLVM.MemoryEffects} = nothing,
    )
    # `get!` throws if another kind of global value already uses the name, where creating
    # the function would give it a different name
    F = get!(FunctionDeclaration(mod, name, FT, attrs, memory_effects), mod.functions, name)
    PT = LLVM.PointerType(FT)
    if F.value_type != PT
        F = LLVM.const_pointercast(F, PT)
    end
    return F, FT
end

function get_function!(@nospecialize(builderF), mod::LLVM.Module, name::String, attrs::Vector{LLVM.Attribute} = LLVM.Attribute[]; memory_effects::Union{Nothing, LLVM.MemoryEffects} = nothing)
    return get_function!(mod, name, builderF(), attrs; memory_effects)
end

T_ppjlvalue() = LLVM.PointerType(LLVM.PointerType(LLVM.StructType(LLVMType[])))

function declare_pgcstack!(mod::LLVM.Module)
    return get_function!(
        mod,
        "julia.get_pgcstack",
        LLVM.FunctionType(LLVM.PointerType(T_ppjlvalue())),
        LLVM.Attribute[StringAttribute("enzyme_inactive"), StringAttribute("enzyme_no_escaping_allocation")]
    )
end

function emit_pgcstack(B::LLVM.IRBuilder, name::String = "")
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    func, fty = declare_pgcstack!(mod)
    return call!(B, fty, func, LLVM.Value[], name)
end

function get_pgcstack(func::LLVM.Function)
    entry_bb = first(func.blocks)
    mod = func.parent
    pgcstack_func, _ = declare_pgcstack!(mod)

    # A @cfunction wrapper fetches its pgcstack with julia.get_pgcstack_or_new,
    # which adopts the calling thread when it is not a Julia thread yet. It has
    # to stay the first getter of the entry block: FinalLowerGC roots the GC
    # frame in whichever getter comes first, and a plain getter placed ahead of
    # the adopting one dereferences a NULL pgcstack on a foreign thread.
    if haskey(mod.functions, "julia.get_pgcstack_or_new")
        or_new = mod.functions["julia.get_pgcstack_or_new"]
        for I in entry_bb.instructions
            if I isa LLVM.CallInst && I.called_operand == or_new
                return I
            end
        end
    end

    for I in entry_bb.instructions
        if I isa LLVM.CallInst && I.called_operand == pgcstack_func
            return I
        end
    end
    return nothing
end

function reinsert_gcmarker!(func::LLVM.Function, @nospecialize(PB::Union{Nothing, LLVM.IRBuilder}) = nothing)
    for i in 1:length(func.parameters)
        for attr in collect(func.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return func.parameters[i]
                end
            end
        end
    end

    pgs = get_pgcstack(func)
    return if pgs isa Nothing
        entry_bb = first(func.blocks)
        if PB !== nothing &&
                (PB.insert_block.name == "allocsForInversion" || PB.insert_block == entry_bb)
            # emit it with the caller's builder, which we don't own
            emit_pgcstack(PB, "newly_emitted_pgc_stack")
        else
            @dispose B = IRBuilder() begin
                position!(B, LLVM.at_begin(entry_bb))
                emit_pgcstack(B, "newly_emitted_pgc_stack")
            end
        end
    else
        entry_bb = first(func.blocks)
        fst = first(entry_bb.instructions)
        if fst != pgs
            API.moveBefore(pgs, fst, PB isa Nothing ? C_NULL : PB.ref)
        end
        pgs
    end
end

# `offsetof(jl_task_t, gcstack)`, which is fixed for a build of Julia. Declaring it foldable
# lets inference turn the load into a constant.
Base.@assume_effects :foldable :nothrow task_gcstack_offset() = Int(unsafe_load(cglobal(:jl_task_gcstack_offset, Cint)))

"""
    current_pgcstack() -> Ptr{Cvoid}

Give the pgcstack of the running task, for an llvmcall that takes it as an argument (see
[`use_gcstack_arg!`](@ref)).

Julia computes `current_task()` from the pgcstack of the function that this is inlined into
(on 1.13 that is the `"gcstack"` argument of the function). So the function gets no
`julia.get_pgcstack` call from this. An llvmcall of `julia.get_pgcstack` would not do: Julia
inlines it where it is called, which is the problem that [`use_gcstack_arg!`](@ref) avoids.
"""
@inline current_pgcstack() = pointer_from_objref(current_task()) + task_gcstack_offset()

@static if isdefined(Base, :generating_output)
    import Base: generating_output
else
    # Julia 1.10 has no `Base.generating_output`.
    generating_output()::Bool = @ccall(jl_generating_output()::Cint) != 0
end

# Whether Julia's GC lowering (`getPGCstack` in `llvm-pass-helpers.cpp`) takes the pgcstack
# of a function from an argument with the `"gcstack"` attribute. Before 1.13 it only looks
# for a `julia.get_pgcstack` call in the entry block.
const gc_lowering_finds_gcstack_arg = VERSION >= v"1.13-"

"""
    use_gcstack_arg!(f::LLVM.Function, arg::LLVM.Argument)

Make the llvmcall `f` use its argument `arg` as the pgcstack of the code it inlines. The
caller gives this argument with [`current_pgcstack`](@ref), as a `Ptr{Cvoid}`.

Julia inlines an llvmcall into its caller, together with the `alwaysinline` functions that
the llvmcall calls. A `julia.get_pgcstack` call in that code thus goes into the middle of
the caller. On 1.13 the caller takes its pgcstack as its own `"gcstack"` argument. But the
GC lowering prefers a `julia.get_pgcstack` call in the entry block to that argument, and
pushes the GC frame of the caller only after the call. Then no safepoint before the call
has the roots of the caller.

Thus inline the `alwaysinline` functions into `f` here, and replace every
`julia.get_pgcstack` call in `f` with `arg`, as `LowerPTLS` does for a function that takes
its pgcstack as an argument.

`f` is not only inlined. The compiler of an image (a package image, or the output of
`juliac`) partitions the functions of a module to compile them in parallel, and gives `f`,
which is a function of its own until then, a partition of its own, where it is compiled as
a function: there the GC lowering must find the pgcstack of `f` by itself, or it leaves the
intrinsics of `f`, `julia.safepoint` among them, unlowered, and the image does not link.
From 1.13 the lowering finds an argument with the `"gcstack"` attribute, which `arg` gets.
Before, it only finds a `julia.get_pgcstack` call in the entry block: when compiling an
image on those versions, keep one there, and make the inlined code use it instead of `arg`.
That is the arrangement the paragraph above avoids, and it is fine on those versions: their
callers get their pgcstack from a call of their own in their entry block, which the lowering
finds first.
"""
function use_gcstack_arg!(f::LLVM.Function, arg::LLVM.Argument)
    mod = f.parent
    run!(AlwaysInlinerPass(), mod)
    if gc_lowering_finds_gcstack_arg
        for (i, p) in enumerate(f.parameters)
            if p == arg
                push!(f.parameter_attributes[i], StringAttribute("gcstack"))
                break
            end
        end
    end
    if !haskey(mod.functions, "julia.get_pgcstack")
        return
    end
    getter = mod.functions["julia.get_pgcstack"]
    calls = LLVM.CallInst[]
    for use in getter.uses
        call = use.user
        if call isa LLVM.CallInst && call.parent.parent == f
            push!(calls, call)
        end
    end
    if isempty(calls)
        return
    end
    T_pgcstack = getter.function_type.return_type
    pgcstack = @dispose B = IRBuilder() begin
        position!(B, LLVM.at_begin(f.entry))
        if !gc_lowering_finds_gcstack_arg && generating_output()
            call!(B, getter.function_type, getter, LLVM.Value[], "pgcstack")
        elseif arg.value_type isa LLVM.IntegerType
            # Before 1.12, a `Ptr{Cvoid}` is an integer in Julia's IR.
            inttoptr!(B, arg, T_pgcstack)
        else
            bitcast!(B, arg, T_pgcstack)
        end
    end
    for call in calls
        replace_uses!(call, pgcstack)
        erase!(call)
    end
    return
end

# The attributes Enzyme gives the pgcstack getters for its own analyses (`src/llvm/attributes.jl`):
# a call that reads no memory and returns. Julia declares them with none.
const PGCSTACK_GETTER_ATTRIBUTES = (:memory, :readnone, :nounwind, :nosync, :nofree, :willreturn)

# Marks the functions that Enzyme.jl builds for the derivative it is making, and then finds again by their name.
const HELPER = "enzymejl_helper"

# Give another name to the helpers of an inner derivative, whose code is a part of `mod`. LLVM has optimized it together with
# them. They can have another calling convention now, and LLVM drops a call that does not have the same. A constant that all
# calls there pass can also have replaced an argument. So the outer derivative needs helpers of its own.
function rename_inner_helpers!(mod::LLVM.Module)::Nothing
    inner = LLVM.Function[]
    for f in mod.functions
        haskey(f.function_attributes, HELPER) && push!(inner, f)
    end
    for f in inner
        # Some passes know what a helper does by the start of its name, see `is_storage_neutral_call`.
        f.name = string(f.name, ".inner")
    end
    return nothing
end

"""
    julia_pgcstack_getters!(mod::LLVM.Module)

Give the pgcstack getters of `mod`, the thunk of an `InlineABI` llvmcall, the form Julia's own
pipeline needs: Julia links the thunk into the caller of the llvmcall, optimizes it there, and
lowers its GC intrinsics.

`FinalLowerGC` (Julia 1.13) lowers `julia.gc_alloc_bytes` and `julia.safepoint` only in a
function whose entry block calls `julia.get_pgcstack`, or which takes its pgcstack as an
argument. In any other function they reach the JIT as they are, and the caller of the llvmcall
fails to link: `Symbols not found: [ julia.gc_alloc_bytes, julia.safepoint ]`. `LateLowerGC`
roots the values of no such function either.

`ReinsertGCMarkerPass` puts a getter at the start of each entry block, but Enzyme declares the
getter as a call that reads no memory and returns, so `InstCombine` moves a getter out of the
entry block into the one block that uses it, and drops one that nothing uses. `fixup_callconv!`
runs `InstCombine` after that pass, and Julia's pipeline runs it again. Hence give the getters
back Julia's declaration, which no pass moves or drops, and give each function that takes no
pgcstack argument one getter at the start of its entry block for all its uses.
"""
function julia_pgcstack_getters!(mod::LLVM.Module)
    getters = LLVM.Function[]
    for name in ("julia.get_pgcstack", "julia.get_pgcstack_or_new")
        haskey(mod.functions, name) || continue
        getter = mod.functions[name]
        push!(getters, getter)
        attributes = LLVM.function_attributes(getter)
        for kind in PGCSTACK_GETTER_ATTRIBUTES
            delete!(attributes, kind)
        end
    end
    calls = Dict{LLVM.Function, Vector{LLVM.CallInst}}()
    for getter in getters, use in LLVM.uses(getter)
        call = LLVM.user(use)
        call isa LLVM.CallInst && call.called_operand == getter || continue
        push!(get!(Vector{LLVM.CallInst}, calls, LLVM.parent(LLVM.parent(call))), call)
    end
    # Each function, also one whose getter `InstCombine` dropped: without a getter, Julia's GC
    # lowering roots none of its values either.
    for f in mod.functions
        LLVM.isdeclaration(f) && continue
        gcstack_arg_index(f) == 0 || continue
        # The getter that `reinsert_gcmarker!` keeps, or a new one, is first in the entry
        # block, so it comes before each use of the others.
        first_getter = reinsert_gcmarker!(f)
        adopts = LLVM.name(first_getter.called_operand) == "julia.get_pgcstack_or_new"
        for call in get(calls, f, LLVM.CallInst[])
            call == first_getter && continue
            # Only a getter that adopts the thread stands for one that does.
            LLVM.name(call.called_operand) == "julia.get_pgcstack_or_new" && !adopts && continue
            LLVM.replace_uses!(call, first_getter)
            LLVM.erase!(call)
        end
    end
    return
end

const swiftself_kind = :swiftself

Base.@assume_effects :removable :foldable :nothrow function has_swiftself(fn::LLVM.Function)::Bool
    for i in 1:length(fn.parameters)
        for attr in collect(fn.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return true
                end
            end
        end
    end
    return false
end

"""
    sret_operand_index(call::LLVM.CallBase) -> Union{Int, Nothing}

The index of the operand of `call` that has the `sret` attribute. Return `nothing` if no
operand has this attribute.
"""
function sret_operand_index(call::LLVM.CallBase)::Union{Int, Nothing}
    sretkind = LLVM.kind(LLVM.TypeAttribute("sret", LLVM.Int8Type()))
    for i in 1:length(LLVM.arguments(call))
        for attr in collect(call.argument_attributes[i])
            if attr isa LLVM.TypeAttribute && attr.kind == sretkind
                return i
            end
        end
    end
    return nothing
end

"""
    gcstack_arg_index(fn::LLVM.Function) -> Int

Give the index of the `pgcstack` parameter of `fn`, or `0` when `fn` has none.

Julia's codegen marks that parameter `swiftself` where the target supports the
swift calling convention, and turns the convention off where it does not
(`jl_codegen_output_t::use_swiftcc`, false on RISC-V). Julia 1.13 also gives
the parameter a `gcstack` string attribute, which `specsig` writes on every
version. Hence recognize either mark.
"""
Base.@assume_effects :removable :foldable :nothrow function gcstack_arg_index(fn::LLVM.Function)::Int
    for i in 1:length(fn.parameters)
        for attr in collect(fn.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return i
                end
            elseif attr isa LLVM.StringAttribute
                if attr.kind == "gcstack"
                    return i
                end
            end
        end
    end
    return 0
end

"""
    has_gcstack_arg(fn::LLVM.Function) -> Bool

Say if `fn` takes `pgcstack` as a parameter (see [`gcstack_arg_index`](@ref)).
"""
Base.@assume_effects :removable :foldable :nothrow has_gcstack_arg(fn::LLVM.Function)::Bool = gcstack_arg_index(fn) != 0

"""
    copy_metadata!(dst, src)

Attach every metadata node of the instruction `src`, except its debug location,
to `dst`.
"""
function copy_metadata!(dst::LLVM.Instruction, src::LLVM.Instruction)
    for (kind, md) in src.metadata
        kind == LLVM.MD_dbg && continue
        dst.metadata[kind] = md
    end
    return nothing
end

eraseInst(bb::LLVM.BasicBlock, @nospecialize(inst::LLVM.Instruction)) = erase!(inst)
eraseInst(bb::LLVM.Module, inst::LLVM.Function) = erase!(inst)
eraseInst(bb::LLVM.Module, inst::LLVM.GlobalVariable) = erase!(inst)

function unique_gcmarker!(func::LLVM.Function)
    entry_bb = first(func.blocks)
    pgcstack_func, _ = declare_pgcstack!(func.parent)

    found = LLVM.CallInst[]
    for I in entry_bb.instructions
        if I isa LLVM.CallInst && I.called_operand == pgcstack_func
            push!(found, I)
        end
    end
    if length(found) > 1
        for i in 2:length(found)
            LLVM.replace_uses!(found[i], found[1])
            eraseInst(entry_bb, found[i])
        end
    end
    return nothing
end

@inline AnonymousStruct(::Type{U}) where {U <: Tuple} =
    NamedTuple{index_names(length(U.parameters::Core.SimpleVector)), U}

# recursively compute the eltype type indexed by idx[0], idx[1], ...
Base.@assume_effects :removable :foldable :nothrow function recursive_eltype(@nospecialize(val::LLVM.Value), idxs::Vector{Cuint})::LLVM.LLVMType
    ty = val.value_type::LLVM.LLVMType
    for i in idxs
        if isa(ty, LLVM.ArrayType)
            ty = ty.element_type::LLVM.LLVMType
        else
            @assert isa(ty, LLVM.StructType)
            ty = ty.elements[i + 1]::LLVM.LLVMType
        end
    end
    return ty
end

# Fix calling convention within julia that Tuple{Float,Float} ->[2 x float] rather than {float, float}
# and that Bool -> i8, not i1
function calling_conv_fixup(
        builder::LLVM.IRBuilder,
        @nospecialize(val::LLVM.Value),
        @nospecialize(tape::LLVM.LLVMType),
        @nospecialize(prev::LLVM.Value) = LLVM.UndefValue(tape),
        lidxs::Vector{Cuint} = Cuint[],
        ridxs::Vector{Cuint} = Cuint[],
        emesg = nothing,
    )::LLVM.Value
    ctype = recursive_eltype(val, lidxs)
    if ctype == tape
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        if length(ridxs) == 0
            return val
        else
            return insert_value!(builder, prev, val, ridxs)
        end
    end

    if isa(tape, LLVM.StructType)
        if isa(ctype, LLVM.ArrayType)
            @assert ctype.length == length(tape.elements)
            for (i, ty) in enumerate(tape.elements)
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, ty, prev, ln, rn, emesg)
            end
            return prev
        end
        if isa(ctype, LLVM.StructType)
            @assert length(ctype.elements) == length(tape.elements)
            for (i, ty) in enumerate(tape.elements)
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, ty, prev, ln, rn, emesg)
            end
            return prev
        end
    elseif isa(tape, LLVM.ArrayType)
        if isa(ctype, LLVM.ArrayType)
            @assert ctype.length == tape.length
            for i in 1:tape.length
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, tape.element_type, prev, ln, rn, emesg)
            end
            return prev
        end
        if isa(ctype, LLVM.StructType)
            @assert length(ctype.elements) == tape.length
            for i in 1:tape.length
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, tape.element_type, prev, ln, rn, emesg)
            end
            return prev
        end
    end

    if isa(tape, LLVM.IntegerType) &&
            tape.width == 1 &&
            ctype.width != tape.width
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        val = trunc!(builder, val, tape)
        return if length(ridxs) != 0
            insert_value!(builder, prev, val, ridxs)
        else
            val
        end
    end
    if isa(tape, LLVM.PointerType) &&
            isa(ctype, LLVM.PointerType) &&
            tape.addrspace == ctype.addrspace
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        val = pointercast!(builder, val, tape)
        return if length(ridxs) != 0
            insert_value!(builder, prev, val, ridxs)
        else
            val
        end
    end
    if isa(ctype, LLVM.ArrayType) && ctype.length == 1 && ctype.element_type == tape
        lhs_n = copy(lidxs)
        push!(lhs_n, 0)
        return calling_conv_fixup(builder, val, tape, prev, lhs_n, ridxs, emesg)
    end


    msg2 = sprint() do io
        println(io, "Enzyme Internal Error: Illegal calling convention fixup")
        if emesg !== nothing
            emesg(io)
        end
        println(io, "ctype = ", ctype)
        println(io, "tape = ", tape)
        println(io, "val = ", string(val))
        println(io, "prev = ", string(prev))
        println(io, "lidxs = ", lidxs)
        println(io, "ridxs = ", ridxs)
        println(io, "tape_type(tape) = ", tape_type(tape))
        println(
            io,
            "convert(LLVMType, tape_type(tape)) = ",
            convert(LLVM.LLVMType, tape_type(tape); allow_boxed = true),
        )
    end
    throw(AssertionError(msg2))
end
