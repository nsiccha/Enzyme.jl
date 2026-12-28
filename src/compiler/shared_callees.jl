# Shared derivatives of `@noinline` callees (repair `shared_callee_derivatives`).
#
# Enzyme compiles every derivative as one LLVM module that holds the derivative of everything
# the differentiated function calls, so two functions that call the same expensive callee
# each paid for the derivative of that callee. Here the derivative of a callee that is
# declared `@noinline` is compiled once, and every later derivative calls its machine code.
#
# libEnzyme decides, call by call, in which form it needs the derivative of a callee: one
# function that runs the callee and its reverse pass together, or an augmented forward pass
# and a reverse pass that share a tape. It asks for that form through two callbacks (see
# `EnzymeExternalAugmented` in libEnzyme's `CApi.h`) for every function that carries the
# attribute `enzyme_external_derivative`, and with every setting the generated code depends
# on (`SharedCalleeKey`).
#
# The first compilation that is asked for a derivative makes it in its own module, from the
# code of the callee there, which no optimization has fitted to this caller
# (`mark_shared_callee!`), and without what libEnzyme knows of the call
# (`define_shared_callee!`). The functions are exported from the module, and once it is
# linked their addresses are published (`publish_defined_shared_callees!`). Every later
# compilation gets declarations of them, bound to those addresses like a natively called
# custom rule (`enzymejl_needs_restoration`). So the first caller compiles what it compiled
# before, and each later one saves differentiating the callee and compiling its derivative.
#
# What is not shared is differentiated with its caller, as before:
# - a callee whose body carries activity facts of its caller (`mark_constant_fields!`): the
#   shared derivative knows nothing about the caller's data;
# - a callee that writes derivatives into `Const` data, or puts it beside active data, where a
#   caller may read what was written (`constant_storage_misuse`): whether that is an error
#   depends on the caller;
# - a callee that returns through memory (`sret`) or with GC roots: `fixup_callconv!`
#   rewrites the signature of every derivative in a module, which callers by address cannot
#   follow;
# - a callee that calls itself, in the form with a tape, if it tapes anything: libEnzyme gives
#   such a function a tape it allocates, and only its own module knows the type;
# - forward mode, batches, other targets than the host, the inline ABI, derivatives compiled
#   while Julia writes a package image, derivatives compiled inside a generator, and
#   derivatives that another derivative may differentiate again (nested differentiation).

"""
    Enzyme.Compiler.SharedCalleeDerivatives

Whether a derivative calls the separately compiled derivatives of the functions it calls
that are declared `@noinline` (`true`, the default), or holds a derivative of its own for each
of them (`false`). It is read when a derivative is compiled; what is compiled already keeps
the form it has.

See also [`shared_callee_stats`](@ref).
"""
const SharedCalleeDerivatives = Ref(true)

# Rethrow what fails while a shared derivative is compiled, instead of differentiating the
# callee with its caller. For tests of the machinery.
const SharedCalleeStrict = Ref(false)

# The declaration of a shared derivative in a module that calls it by address.
const SHARED_CALLEE_DECL_ATTR = "enzymejl_shared_callee"
# The functions of a shared derivative in the module that defines them, and that module.
const SHARED_CALLEE_DEFINED_ATTR = "enzymejl_shared_callee_defined"
const SHARED_CALLEE_DEFINED_FLAG = "enzymejl_shared_callees_defined"
# On the augmented forward pass of one, there: the index of its tape in what it returns, or -1 if it
# returns nothing else, and the name of its reverse pass (`shared_tape_reader`).
const SHARED_CALLEE_TAPE_ATTR = "enzymejl_shared_callee_tape"
# A module that calls shared derivatives. Another derivative cannot differentiate it again.
const SHARED_CALLEE_FLAG = "enzymejl_shared_callees"

# Whether the libEnzyme that loaded has the callbacks (set by `__init__`).
const SHARED_CALLEES_SUPPORTED = Ref(false)
# Whether it tells which primals the reverse pass of a callee ignores (set by `__init__`).
const SHARED_CALLEES_KEY_IGNORED_PRIMALS = Ref(false)

# `false` in the task's storage around a compilation in `thunk`'s generator
# (`compile_without_waiting`) and one for reflection (`compile_unshared`). Not a scoped value:
# binding one asks the task's logger for
# its level on Julia 1.10, in the generator's world, where it may have no methods.
const SHARE_CALLEES_KEY = :enzyme_share_callee_derivatives

share_callees_here()::Bool = get(task_local_storage(), SHARE_CALLEES_KEY, true)::Bool

# libEnzyme's options that change the code it generates and that a session can set, beyond
# the ones `retention_conditions` reads.
const SHARED_CALLEE_OPTIONS = (
    :EnzymeCallerOwnedTapes,
    :EnzymeArenaCombinedCaches,
    :EnzymeConstOriginWrites,
    :EnzymeSanitizeDerivatives,
    :looseTypeAnalysis,
)

const SHARED_CALLEE_INTEGER_OPTIONS = (:MaxTypeOffset, :EnzymeMaxTypeDepth)

"""
    shared_callee_conditions()

The options of this process that the code of a derivative depends on: a shared derivative
is only called by derivatives compiled under the same ones.
"""
function shared_callee_conditions()::String
    io = IOBuffer()
    print(io, retention_conditions(), '|')
    for option in SHARED_CALLEE_OPTIONS
        ptr = API.optional_symbol(option)
        print(io, ptr == C_NULL ? -1 : Int(API.EnzymeGetCLBool(ptr)), ',')
    end
    for option in SHARED_CALLEE_INTEGER_OPTIONS
        ptr = API.optional_symbol(option)
        value = ptr == C_NULL ? -1 : ccall((:EnzymeGetCLInteger, API.libEnzyme), Int64, (Ptr{Cvoid},), ptr)
        print(io, value, ',')
    end
    return String(take!(io))
end

struct SharedCalleeDeclined <: Exception
    reason::String
end

Base.showerror(io::IO, err::SharedCalleeDeclined) = print(io, "no shared derivative: ", err.reason)

# The declared types of a callee that calls itself gave its augmented forward pass a tape of
# a type only its own module knows (`define_shared_callee!`). Without them, the same callee
# can get a tape a shared derivative carries, so `try_define_shared_callee!` makes it again.
struct SelfTapeWithDeclaredTypes <: Exception end

# What was thrown inside libEnzyme while it made a shared derivative: by `julia_error` or by
# a rule it called. The throw jumped over libEnzyme's own cleanup, which leaves its value
# handles on the functions the attempt added; deleting one of them aborts the process. The
# functions stay, and the error goes on to fail the compilation, as it would with no shared
# derivative (`try_define_shared_callee!`, `shared_callee_use`).
struct SharedCalleeUnwound <: Exception
    err::Any
end

Base.showerror(io::IO, err::SharedCalleeUnwound) = showerror(io, err.err)

"""
    SharedCalleeKey

Everything the code of a shared derivative depends on: the callee, the form (`split`: an
augmented forward pass with its reverse pass, otherwise one combined function), what
libEnzyme asked for at the call, the type of the callee in the caller's module, the
`set_atomic_add` setting the caller hands on to what it reaches through dynamic dispatch
(`shared_callee_setting`), the options of this process (`retention_conditions`), and whether
the caller's module carries `enzyme_const_args_disjoint` (`constArgsDisjoint`): there
libEnzyme may take a later write of differentiable data in the callee not to overwrite what
it read through a `Const` argument, which is right only for calls `autodiff` checked (see
`const_args_disjoint`), so such a derivative is never called from a module without the flag.

`subsequent_calls_may_write` is the kind of the writes that follow the call
(`shared_later_write_kind`). It keeps the kind of writes of differentiable data alone
(`API.SubsequentWriteDifferentiable`): from such writes the derivative need not keep what it
read through a `Const` argument, a custom rule's argument included. It also keeps
`API.SubsequentWritesDifferentiablePointers`, which says that every one of those writes goes
only through differentiable pointers, for a custom rule in the callee whose argument holds only
`Const` data.

`ignored_primals` marks the arguments whose primal the reverse pass of a `split` derivative never
reads (`API.EnzymeReverseIgnoresPrimalArguments`). libEnzyme finds them in the code the callee has
in the caller's module and passes an undefined value for them, so the derivative has to be one
made from code for which it found the same.
"""
struct SharedCalleeKey
    mi::Core.MethodInstance
    split::Bool
    retType::API.CDIFFE_TYPE
    constant_args::Vector{API.CDIFFE_TYPE}
    overwritten_args::Vector{UInt8}
    nowrite_shadows::Vector{UInt8}
    ignored_primals::Vector{UInt8}
    subsequent_calls_may_write::UInt8
    returnUsed::Bool
    shadowReturnUsed::Bool
    runtimeActivity::Bool
    strongZero::Bool
    atomicAdd::Bool
    callerProvidesStorage::Bool
    freeMemory::Bool
    signature::String
    setting::Union{AtomicAddSetting, ForSeveralThreads}
    conditions::String
    constArgsDisjoint::Bool
end

function Base.:(==)(a::SharedCalleeKey, b::SharedCalleeKey)
    return a.mi === b.mi && a.split == b.split && a.retType == b.retType &&
        a.returnUsed == b.returnUsed && a.shadowReturnUsed == b.shadowReturnUsed &&
        a.subsequent_calls_may_write == b.subsequent_calls_may_write &&
        a.runtimeActivity == b.runtimeActivity && a.strongZero == b.strongZero &&
        a.atomicAdd == b.atomicAdd && a.callerProvidesStorage == b.callerProvidesStorage &&
        a.freeMemory == b.freeMemory && a.constant_args == b.constant_args &&
        a.overwritten_args == b.overwritten_args && a.nowrite_shadows == b.nowrite_shadows &&
        a.ignored_primals == b.ignored_primals &&
        a.signature == b.signature && a.setting === b.setting && a.conditions == b.conditions &&
        a.constArgsDisjoint == b.constArgsDisjoint
end

# What tells most keys apart; `==` reads the rest.
function Base.hash(key::SharedCalleeKey, h::UInt)
    h = hash(objectid(key.mi), h)
    h = hash(key.split, h)
    h = hash(key.returnUsed, h)
    h = hash(key.constant_args, h)
    h = hash(key.overwritten_args, h)
    return h
end

"""
    SharedCalleeDerivative

A shared derivative, or why there is none (`reason`). `declarations` is the bitcode of a
module that declares `augmented` and `gradient`, bound to their addresses; a caller declares
them in its module (`import_shared_callee!`). `validity` is a `CodeInstance` that Julia invalidates with what the
derivative was compiled from (`track_validity`). `relied` says that the module it was compiled
in carries `enzyme_const_origin_relied`: a caching decision there, perhaps in this derivative,
relied on the check `autodiff` makes before a call, so every module that calls it needs that
check as well (`import_shared_callee!`). `mixed` says the same of `enzyme_mixed_activity`: code there,
perhaps in this derivative, may write active data into memory of a `Const` argument, so a module
that calls it must not rely on that check either (`record_mixed_activity!`). `reshaped_left` says
that a function there hands an array that `reshape` made of a constant one to its callers, which only read it
in that module. `growth_frame` says a caller must collect restored vector shadows until its
own reverse pass ends.
"""
struct SharedCalleeDerivative
    key::SharedCalleeKey
    world::UInt
    validity::Union{Nothing, Core.CodeInstance}
    reason::String
    augmented::String
    gradient::String
    declarations::Vector{UInt8}
    returns::NTuple{3, Int64}
    existed::NTuple{3, Bool}
    uses_arena::Bool
    edges::Vector{Any}
    activity_deps::Vector{Any}
    by_threads::Bool
    findings::Any
    relied::Bool
    mixed::Bool
    reshaped_left::Bool
    growth_frame::Bool
end

"""
    SharedCalleeUse

A shared derivative in the module of a compilation: the names of its functions there
(`augmented` is empty for a combined derivative), where the augmented forward pass returns
its tape, the callee's return value and the shadow of that value (`EnzymeExtractReturnInfo`),
and the published derivative they are declarations of. `entry` is `nothing` for a derivative
the compilation defines in its own module.
"""
struct SharedCalleeUse
    key::SharedCalleeKey
    augmented::String
    gradient::String
    returns::NTuple{3, Int64}
    existed::NTuple{3, Bool}
    uses_arena::Bool
    entry::Union{Nothing, SharedCalleeDerivative}
end

# A derivative a compilation defined in its module, until that module is linked: the types
# libEnzyme gave its functions, and the context of the compilation, which knows what it
# depends on.
struct DefinedSharedCallee
    use::SharedCalleeUse
    augmented_type::String
    gradient_type::String
    enzyme_ctx::EnzymeContext
end

mutable struct SharedCalleeCounts
    compiled::Int
    reused::Int
    declined::Dict{String, Int}
end

const SHARED_CALLEES = Dict{SharedCalleeKey, SharedCalleeDerivative}()
# Derivatives that a later one replaced: code compiled earlier may still call them.
const SHARED_CALLEES_REPLACED = SharedCalleeDerivative[]
# The shared derivative at each address the JIT gave out for one, for the report of what a
# derivative calls (`called_shared_callee`).
const SHARED_CALLEE_ADDRESSES = Dict{UInt, SharedCalleeDerivative}()
# The derivatives that compilations defined in modules that are not linked yet, by the name
# of the gradient.
const SHARED_CALLEES_DEFINED = Dict{String, DefinedSharedCallee}()
const SHARED_CALLEE_COUNTS = SharedCalleeCounts(0, 0, Dict{String, Int}())
const SHARED_CALLEE_ID = Threads.Atomic{Int}(0)
# Held for a dictionary operation only: compilations can run beside each other.
const SHARED_CALLEE_LOCK = Threads.SpinLock()

"""
    Enzyme.Compiler.shared_callee_stats()

How often this process compiled the derivative of a `@noinline` callee as a module of its
own (`compiled`), how often a derivative called one that was compiled already (`reused`),
and how often a callee was differentiated with its caller instead, by reason (`declined`).

See also [`SharedCalleeDerivatives`](@ref).
"""
function shared_callee_stats()
    lock(SHARED_CALLEE_LOCK)
    try
        counts = SHARED_CALLEE_COUNTS
        return (; compiled = counts.compiled, reused = counts.reused, declined = copy(counts.declined))
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
end

function shared_callee_at(address::UInt)::Union{Nothing, SharedCalleeDerivative}
    lock(SHARED_CALLEE_LOCK)
    try
        return get(SHARED_CALLEE_ADDRESSES, address, nothing)
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
end

function note_shared_callee_declined!(reason::String)::Nothing
    lock(SHARED_CALLEE_LOCK)
    try
        declined = SHARED_CALLEE_COUNTS.declined
        declined[reason] = get(declined, reason, 0) + 1
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
    return nothing
end

function clear_shared_callees!()::Nothing
    lock(SHARED_CALLEE_LOCK)
    try
        empty!(SHARED_CALLEES)
        empty!(SHARED_CALLEES_REPLACED)
        empty!(SHARED_CALLEE_ADDRESSES)
        empty!(SHARED_CALLEES_DEFINED)
        SHARED_CALLEE_COUNTS.compiled = 0
        SHARED_CALLEE_COUNTS.reused = 0
        empty!(SHARED_CALLEE_COUNTS.declined)
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
    return nothing
end

# Whether `entry` holds for a compilation in `world`. Without a `CodeInstance` to follow
# invalidations, it holds for the world it was made in.
function shared_callee_valid(entry::SharedCalleeDerivative, world::UInt)::Bool
    validity = entry.validity
    validity === nothing && return entry.world == world
    return entry.world <= world && code_instance_max_world(validity) == typemax(UInt)
end

function cached_shared_callee(key::SharedCalleeKey, world::UInt)::Union{Nothing, SharedCalleeDerivative}
    lock(SHARED_CALLEE_LOCK)
    try
        entry = get(SHARED_CALLEES, key, nothing)
        entry === nothing && return nothing
        return shared_callee_valid(entry, world) ? entry : nothing
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
end

# Keep `entry` for later compilations, unless one that still holds was published meanwhile.
function publish_shared_callee!(entry::SharedCalleeDerivative, world::UInt)::SharedCalleeDerivative
    lock(SHARED_CALLEE_LOCK)
    try
        published = get(SHARED_CALLEES, entry.key, nothing)
        if published !== nothing
            if shared_callee_valid(published, world)
                # Both were compiled from the same code: this compilation keeps its own.
                entry.reason == "" && push!(SHARED_CALLEES_REPLACED, entry)
                return entry
            end
            published.reason == "" && push!(SHARED_CALLEES_REPLACED, published)
        end
        SHARED_CALLEES[entry.key] = entry
        if entry.reason == ""
            SHARED_CALLEE_COUNTS.compiled += 1
        end
        return entry
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
end

"""
    shares_callee_derivatives(job, enzyme_ctx)

Whether the compilation of `job` may call shared derivatives of its callees.
"""
function shares_callee_derivatives(@nospecialize(job::CompilerJob), enzyme_ctx::EnzymeContext)::Bool
    (SharedCalleeDerivatives[] && SHARED_CALLEES_SUPPORTED[] && share_callees_here()) || return false
    params = job.config.params
    params isa EnzymeCompilerParams || return false
    params.run_enzyme || return false
    params.width == 1 || return false
    # A derivative compiled for inlining into its caller is never linked by itself.
    params.ABI <: InlineABI && return false
    params.mode in (API.DEM_ReverseModeCombined, API.DEM_ReverseModePrimal, API.DEM_ReverseModeGradient) || return false
    # What another derivative may differentiate again holds no calls by address.
    (job.config.toplevel && !enzyme_ctx.without_tape_arena) || return false
    (job.config.target::EnzymeTarget).target isa GPUCompiler.NativeCompilerTarget || return false
    generating_output() && return false
    Interpreter.in_enzyme_inference() && return false
    return true
end

"""
    mark_shared_callee!(state, llvmfn, mi, rettype, enzyme_ctx)

Let libEnzyme ask for a shared derivative of `llvmfn`, the code of `mi` in a module that
calls it, if `mi` is declared `@noinline` and has a signature a caller can share.
"""
function mark_shared_callee!(state::HandlerState, llvmfn::LLVM.Function, mi::Core.MethodInstance, @nospecialize(rettype::Type), enzyme_ctx::EnzymeContext)::Nothing
    enzyme_ctx.share_callees || return nothing
    llvmfn == state.primalf && return nothing
    isempty(LLVM.blocks(llvmfn)) && return nothing
    meth = mi.def
    (meth isa Method && Core.Compiler.is_declared_noinline(meth)) || return nothing
    (mi.specTypes isa DataType && Base.isconcretetype(mi.specTypes)) || return nothing
    # A shared derivative knows its arguments by their declared types only. Behind an opaque
    # pointer that leaves copies of words untyped, which libEnzyme takes for pointers and so
    # loses their derivative; the caller knows what it points to.
    any(opaque_pointer, mi.specTypes.parameters::Core.SimpleVector) && return nothing
    LLVM.isvararg(LLVM.function_type(llvmfn)) && return nothing
    _, sret, returnRoots = get_return_info(rettype)
    (sret === nothing && returnRoots === nothing) || return nothing
    linkage = LLVM.linkage(llvmfn)
    local_linkage = if linkage == LLVM.API.LLVMInternalLinkage
        "internal"
    elseif linkage == LLVM.API.LLVMPrivateLinkage
        "private"
    else
        return nothing
    end
    # Until `optimize!` is done with the module, the callee is external, like a function with
    # a rule: interprocedural optimization would otherwise fit it to this one caller, by
    # removing an argument that is a constant here or a return value that is unused here,
    # and its type would no longer be the one its shared derivative was compiled for.
    # `restore_shared_callee_linkage!` gives it its linkage back.
    push!(llvmfn.function_attributes, StringAttribute(SHARED_CALLEE_ATTR, local_linkage))
    push!(llvmfn.function_attributes, EnumAttribute(:noinline))
    LLVM.linkage!(llvmfn, LLVM.API.LLVMExternalLinkage)
    return nothing
end

# The value of `enzyme_preserve_primal` on a callee `mark_shared_callee!` marked, which tells
# it from the one a function with a rule has.
const SHARED_CALLEE_PRESERVE = "enzymejl_shared_callee"

"""
    restore_shared_callee_linkage!(mod)

Give the callees `mark_shared_callee!` marked the linkage they had: what follows `optimize!`
looks at the functions of the module as before, including the proof of constant fields,
which only follows callees that nothing outside the module can call.

Each of them also keeps the primal of every argument at its calls while libEnzyme
differentiates the module (`enzyme_preserve_primal`, until `strip_shared_callee_marks!`).
Being external, a marked callee kept the parameters that dead argument elimination removes
from a callee of one caller, and those it never reads are `readnone`. libEnzyme keeps no
primal of an argument its callee only writes, `readnone` included, yet passes it where it
moves the call into the reverse pass (a combined forward and reverse call): there it found
the placeholder of a value it had removed, and failed ("Illegal replace ficticious phi"),
or deleted the placeholder while it still held a handle to it (`AssertingReplacingVH`)
when that happened in a shared derivative. A callee whose mark is withdrawn later has
kept its parameters as well, and keeps the attribute.
"""
function restore_shared_callee_linkage!(mod::LLVM.Module)::Nothing
    for f in LLVM.functions(mod)
        for attr in collect(f.function_attributes)
            (attr isa LLVM.StringAttribute && attr.kind == SHARED_CALLEE_ATTR) || continue
            LLVM.linkage!(f, (attr::LLVM.StringAttribute).value == "private" ? LLVM.API.LLVMPrivateLinkage : LLVM.API.LLVMInternalLinkage)
            haskey(f.function_attributes, PRESERVEPRIMAL_ATTR_KIND) ||
                push!(f.function_attributes, StringAttribute(PRESERVEPRIMAL_ATTR_KIND, SHARED_CALLEE_PRESERVE))
        end
    end
    return nothing
end

is_shared_callee(f::LLVM.Function)::Bool = haskey(f.function_attributes, SHARED_CALLEE_ATTR)

"""
    withdraw_shared_callee!(f, reason)

Withdraw the mark of `mark_shared_callee!` from `f`, whose code a pass fitted to the function
being differentiated: libEnzyme differentiates it with its caller.
"""
function withdraw_shared_callee!(f::LLVM.Function, reason::String)::Nothing
    is_shared_callee(f) || return nothing
    delete!(f.function_attributes, SHARED_CALLEE_ATTR)
    note_shared_callee_declined!(reason)
    return nothing
end

# The same for `f` and every function that calls it: their derivatives contain the one of `f`.
function withdraw_shared_callers!(f::LLVM.Function, reason::String)::Nothing
    seen = Set{LLVM.Function}((f,))
    todo = LLVM.Function[f]
    while !isempty(todo)
        g = pop!(todo)
        withdraw_shared_callee!(g, reason)
        for u in g.uses
            isa(u.user, LLVM.Instruction) || continue
            caller = LLVM.parent(LLVM.parent(u.user))
            caller in seen && continue
            push!(seen, caller)
            push!(todo, caller)
        end
    end
    return nothing
end

# The marks mean nothing once the module is differentiated, and must not ask for shared
# derivatives where a later compilation imports its code. Nor may the primals
# `restore_shared_callee_linkage!` kept change what follows (`removeDeadArgs!`), wherever
# the attribute is now.
function strip_shared_callee_marks!(mod::LLVM.Module)::Nothing
    for f in LLVM.functions(mod)
        is_shared_callee(f) && delete!(f.function_attributes, SHARED_CALLEE_ATTR)
        attrs = f.function_attributes
        haskey(attrs, PRESERVEPRIMAL_ATTR_KIND) || continue
        for attr in collect(attrs)
            if attr isa LLVM.StringAttribute && attr.kind == PRESERVEPRIMAL_ATTR_KIND &&
                    attr.value == SHARED_CALLEE_PRESERVE
                delete!(attrs, PRESERVEPRIMAL_ATTR_KIND)
            end
        end
    end
    return nothing
end

# The kinds of metadata that mark code with facts of the function being differentiated.
struct CallerActivityKinds
    inactive::Cuint
    inactive_val::Cuint
    constant_field_store::Cuint
    constant_rule_args::Cuint
    reshape_source::Cuint
end

function CallerActivityKinds(mod::LLVM.Module)
    ctx = LLVM.context(mod)
    inactive = "enzyme_inactive"
    inactive_val = "enzyme_inactive_val"
    return CallerActivityKinds(
        LLVM.API.LLVMGetMDKindIDInContext(ctx, inactive, length(inactive)),
        LLVM.API.LLVMGetMDKindIDInContext(ctx, inactive_val, length(inactive_val)),
        LLVM.API.LLVMGetMDKindIDInContext(ctx, CONSTANT_FIELD_STORE, length(CONSTANT_FIELD_STORE)),
        LLVM.API.LLVMGetMDKindIDInContext(ctx, CONSTANT_RULE_ARGS, length(CONSTANT_RULE_ARGS)),
        LLVM.API.LLVMGetMDKindIDInContext(ctx, RESHAPE_SOURCE, length(RESHAPE_SOURCE)),
    )
end

function has_caller_activity(inst::LLVM.API.LLVMValueRef, kinds::CallerActivityKinds)::Bool
    LLVM.API.LLVMGetMetadata(inst, kinds.constant_field_store) != C_NULL && return true
    LLVM.API.LLVMGetMetadata(inst, kinds.constant_rule_args) != C_NULL && return true
    LLVM.API.LLVMGetMetadata(inst, kinds.reshape_source) != C_NULL && return true
    if LLVM.API.LLVMGetMetadata(inst, kinds.inactive_val) != C_NULL
        inactive_reason(LLVM.Instruction(inst).metadata["enzyme_inactive_val"]) == INACTIVE_CONSTANT_FIELD && return true
    end
    LLVM.API.LLVMGetMetadata(inst, kinds.inactive) != C_NULL || return false
    md = LLVM.Instruction(inst).metadata
    return inactive_reason(md["enzyme_inactive"]) in (INACTIVE_FROM_ACTIVITY, INACTIVE_CONSTANT_FIELD)
end

# Whether the code `f` runs in this module carries activity facts of the function being
# differentiated: `f` itself and what it calls here. `clean` holds the functions earlier
# walks found none in, so the walks of all callees of a module visit each function once.
# The instructions are read through the C API: a wrapper for each would cost more than the
# rest of the walk.
function carries_caller_activity(f::LLVM.Function, kinds::CallerActivityKinds, clean::Set{LLVM.API.LLVMValueRef})::Bool
    seen = Set{LLVM.API.LLVMValueRef}((f.ref,))
    todo = LLVM.API.LLVMValueRef[f.ref]
    while !isempty(todo)
        cur = pop!(todo)
        bb = LLVM.API.LLVMGetFirstBasicBlock(cur)
        while bb != C_NULL
            inst = LLVM.API.LLVMGetFirstInstruction(bb)
            while inst != C_NULL
                has_caller_activity(inst, kinds) && return true
                if LLVM.API.LLVMIsACallInst(inst) != C_NULL || LLVM.API.LLVMIsAInvokeInst(inst) != C_NULL
                    callee = LLVM.API.LLVMGetCalledValue(inst)
                    if LLVM.API.LLVMIsAFunction(callee) != C_NULL && LLVM.API.LLVMCountBasicBlocks(callee) != 0 &&
                            !(callee in seen) && !(callee in clean)
                        push!(seen, callee)
                        push!(todo, callee)
                    end
                end
                inst = LLVM.API.LLVMGetNextInstruction(inst)
            end
            bb = LLVM.API.LLVMGetNextBasicBlock(bb)
        end
    end
    union!(clean, seen)
    return false
end

"""
    keep_context_free_shared_callees!(mod)

Withdraw the mark of `mark_shared_callee!` from every callee whose code in `mod` carries
activity facts of the function being differentiated (`mark_constant_fields!`): the field of
an argument that only holds constant data here may hold active data at another call.
"""
function keep_context_free_shared_callees!(mod::LLVM.Module)::Nothing
    kinds = nothing
    clean = Set{LLVM.API.LLVMValueRef}()
    for f in LLVM.functions(mod)
        is_shared_callee(f) || continue
        if kinds === nothing
            kinds = CallerActivityKinds(mod)
        end
        if carries_caller_activity(f, kinds, clean)
            withdraw_shared_callee!(f, "its code depends on which data of its caller is constant")
        end
    end
    return nothing
end

const SHARED_CALLEE_ABI_ATTRS = (
    :zeroext, :signext, :inreg, :byval, :byref, :sret, :swiftself, :swifterror, :swiftasync,
    :nest, :inalloca, :preallocated,
)

is_abi_attribute(@nospecialize(attr::LLVM.Attribute))::Bool =
    !(attr isa LLVM.StringAttribute) && attr.kind in SHARED_CALLEE_ABI_ATTRS

"""
    annotate_shared_callee_calls!(mod)

Give every call of a shared derivative in `mod` the calling convention and the attributes
its declaration has that decide how arguments are passed, or say what it does with one
(`is_argument_mark`). `restore_lookups` replaces the declaration by an address, which carries
neither.
"""
function annotate_shared_callee_calls!(mod::LLVM.Module)::Nothing
    for f in LLVM.functions(mod)
        haskey(f.function_attributes, SHARED_CALLEE_DECL_ATTR) || continue
        cc = LLVM.callconv(f)
        nparams = length(LLVM.parameters(f))
        return_attrs = LLVM.Attribute[attr for attr in collect(f.return_attributes) if is_abi_attribute(attr)]
        for use in LLVM.uses(f)
            call = LLVM.user(use)
            (isa(call, LLVM.CallBase) && LLVM.called_operand(call) == f) || continue
            LLVM.callconv!(call, cc)
            for attr in return_attrs
                push!(call.return_attributes, attr)
            end
            for idx in 1:nparams, attr in collect(f.parameter_attributes[idx])
                is_abi_attribute(attr) || is_argument_mark(attr) || continue
                push!(call.argument_attributes[idx], attr)
            end
        end
    end
    return nothing
end

# Whether the declaration of a shared derivative has the attribute `attr` of a parameter of
# its code: one that decides how the argument is passed, one that says what the code does with it
# (`is_argument_mark`), or the one that marks the array of the GC roots of an argument (Julia
# 1.12+). `fix_decayaddr!` reads the size of that array from the callee, to pass a shadow of it
# that Enzyme keeps in an object of the heap. The other parameters it reads a size from are those
# of a return value, and a callee that has them is not shared (`mark_shared_callee!`).
is_declared_parameter_attribute(@nospecialize(attr::LLVM.Attribute))::Bool =
    is_abi_attribute(attr) || is_argument_mark(attr) ||
    (attr isa LLVM.StringAttribute && attr.kind == "enzymejl_rooted_typ")

# The module `declarations` of a `SharedCalleeDerivative`: `names` of `mod`, as declarations
# bound to the addresses the JIT gave their code.
function shared_callee_declarations(mod::LLVM.Module, names::Vector{Pair{String, Ptr{Cvoid}}})::Vector{UInt8}
    decls = LLVM.Module("enzymejl_shared_callee")
    try
        LLVM.triple!(decls, LLVM.triple(mod))
        LLVM.datalayout!(decls, LLVM.datalayout(mod))
        for (name, addr) in names
            f = LLVM.functions(mod)[name]
            decl = LLVM.Function(decls, name, LLVM.function_type(f))
            LLVM.callconv!(decl, LLVM.callconv(f))
            for attr in collect(f.return_attributes)
                is_abi_attribute(attr) && push!(decl.return_attributes, attr)
            end
            for idx in 1:length(LLVM.parameters(f)), attr in collect(f.parameter_attributes[idx])
                is_declared_parameter_attribute(attr) && push!(decl.parameter_attributes[idx], attr)
            end
            push!(decl.function_attributes, StringAttribute(SHARED_CALLEE_DECL_ATTR, ""))
            push!(decl.function_attributes, StringAttribute("enzymejl_needs_restoration", string(reinterpret(UInt, addr))))
        end
        return convert(Vector{UInt8}, decls)
    finally
        LLVM.dispose(decls)
    end
end

# Declare in `mod` the function that `decl` declares in a module of the same LLVM context.
function declare_shared_callee!(mod::LLVM.Module, decl::LLVM.Function)::LLVM.Function
    f = LLVM.Function(mod, LLVM.name(decl), LLVM.function_type(decl))
    LLVM.callconv!(f, LLVM.callconv(decl))
    for attr in collect(decl.function_attributes)
        push!(f.function_attributes, attr)
    end
    for attr in collect(decl.return_attributes)
        push!(f.return_attributes, attr)
    end
    for idx in 1:length(LLVM.parameters(decl)), attr in collect(decl.parameter_attributes[idx])
        push!(f.parameter_attributes[idx], attr)
    end
    return f
end

same_llvm_type(a::LLVM.LLVMType, b::LLVM.LLVMType)::Bool = a == b || string(a) == string(b)

# Whether `got` starts with the parameters libEnzyme gives a derivative of `fn` for
# `constant_args` (each parameter, followed by its shadow where it is duplicated), with
# `extra` further ones.
function shared_callee_parameters_match(fn::LLVM.Function, constant_args::Vector{API.CDIFFE_TYPE}, got::Vector{LLVM.LLVMType}, extra::UnitRange{Int})::Bool
    expected = LLVM.LLVMType[]
    for (i, T) in enumerate(LLVM.parameters(LLVM.function_type(fn)))
        push!(expected, T)
        if constant_args[i] == API.DFT_DUP_ARG || constant_args[i] == API.DFT_DUP_NONEED
            push!(expected, T)
        end
    end
    (length(got) - length(expected)) in extra || return false
    for i in 1:length(expected)
        same_llvm_type(got[i], expected[i]) || return false
    end
    return true
end

"""
    import_shared_callee!(fn, entry)

Declare the functions of the published derivative `entry` in the module of `fn`, the callee
they are the derivative of there, and note in the compilation's context that its module
calls them. Returns `nothing` if their types do not fit `fn`.
"""
function import_shared_callee!(fn::LLVM.Function, entry::SharedCalleeDerivative, enzyme_ctx::EnzymeContext)::Union{Nothing, SharedCalleeUse}
    mod = LLVM.parent(fn)
    key = entry.key
    if !haskey(LLVM.functions(mod), entry.gradient)
        # The linker would leave out a declaration that nothing uses yet.
        decls = parse(LLVM.Module, entry.declarations)
        try
            for decl in LLVM.functions(decls)
                declare_shared_callee!(mod, decl)
            end
        finally
            LLVM.dispose(decls)
        end
    end
    gradient = LLVM.functions(mod)[entry.gradient]
    differet = key.retType == API.DFT_OUT_DIFF ? 1 : 0
    fits = if entry.augmented == ""
        shared_callee_parameters_match(fn, key.constant_args, collect(LLVM.LLVMType, LLVM.parameters(LLVM.function_type(gradient))), differet:differet)
    else
        augmented = LLVM.functions(mod)[entry.augmented]
        arena = entry.uses_arena ? 1 : 0
        tape = entry.existed[1] ? 1 : 0
        shared_callee_parameters_match(fn, key.constant_args, collect(LLVM.LLVMType, LLVM.parameters(LLVM.function_type(augmented))), arena:arena) &&
            shared_callee_parameters_match(fn, key.constant_args, collect(LLVM.LLVMType, LLVM.parameters(LLVM.function_type(gradient))), (differet + tape):(differet + tape))
    end
    if !fits
        note_shared_callee_declined!("its derivative does not fit the callee's type in the caller")
        return nothing
    end
    append!(enzyme_ctx.edges, entry.edges)
    push!(enzyme_ctx.activity_deps, entry.activity_deps)
    enzyme_ctx.by_threads |= entry.by_threads
    # The published code can register a vector without running the
    # handler that originally required a frame in this caller's module.
    entry.growth_frame && require_growth_frame!(mod)
    # The derivative is right only for calls whose `Const` arguments share no memory with the
    # others (its key says this module carries `enzyme_const_args_disjoint`): `_link` then
    # keeps the check `autodiff` makes before each call of this module's derivative.
    entry.relied && record_const_origin_reliance!(mod)
    # Nothing of the callee is differentiated here, so no handler marks what it writes.
    if (entry.mixed || entry.reshaped_left) && needs_mixed_activity_mark(mod)
        if entry.mixed || writes_reshaped(fn, enzyme_ctx)
            mark_mixed_activity!(mod)
        else
            # A derivative made here may hand the array on to another module.
            mark_reshaped_constant_left!(mod)
        end
    end
    if !haskey(LLVM.flags(mod), SHARED_CALLEE_FLAG)
        LLVM.flags(mod)[SHARED_CALLEE_FLAG, LLVM.API.LLVMModuleFlagBehaviorWarning] =
            LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    return SharedCalleeUse(key, entry.augmented, entry.gradient, entry.returns, entry.existed, entry.uses_arena, entry)
end

# Whether a compiled module calls shared derivatives of its callees.
calls_shared_callees(mod::LLVM.Module)::Bool = haskey(LLVM.flags(mod), SHARED_CALLEE_FLAG)

# The name of a shared derivative of the callee `primal`: libEnzyme's own name for such a
# function, which is what tells a forward pass from a reverse pass and a combined derivative
# (`scanned_function`), with a number that makes it unique in the process.
shared_callee_name(prefix::String, primal::String, id::Int)::String =
    safe_name(string(prefix, primal, "_shared_", id))

function export_shared_callee!(f::LLVM.Function, name::String, role::String)::String
    LLVM.name!(f, name)
    LLVM.linkage!(f, LLVM.API.LLVMExternalLinkage)
    push!(f.function_attributes, StringAttribute(SHARED_CALLEE_DEFINED_ATTR, role))
    return string(LLVM.function_type(f))
end

"""
    declared_typetree(attrs, ctx) -> TypeTree

The type tree of the `enzyme_type` attribute among `attrs`, the attributes of a parameter or
the return of a function, as `set_module_types!` declared it from the Julia type; an empty
tree when there is none or it cannot be read back.
"""
function declared_typetree(attrs, ctx)::TypeTree
    for attr in collect(attrs)
        attr isa LLVM.StringAttribute || continue
        LLVM.kind(attr) == "enzyme_type" || continue
        tt = parse_typetree(LLVM.value(attr), ctx)
        tt === nothing || return tt
    end
    return TypeTree()
end

"""
    define_shared_callee!(fn, key, enzyme_ctx, declared)

Differentiate `fn`, the code of a callee in the module of the compilation in progress, in the
form and with the settings libEnzyme asked for at a call (`key`), for every derivative that
calls the callee to share. The functions stay in the module as libEnzyme returns them,
exported under names of their own.

They are made by a logic of their own, with nothing known of the arguments and the return
beyond their types, which `set_module_types!` put on the function (`declared_typetree`): the
logic that differentiates the caller would fit them to what it knows of this call. libEnzyme
reads those attributes only where the function is called, so the type information passed
here has to carry them: a scalar argument without one has no type in the callee, and a
`phi` of it with a loaded value cannot be typed (`EnzymeNoTypeError`).

With `declared = false` it is told nothing of them, as before those types were passed. That
is the second attempt for a callee that calls itself (`SelfTapeWithDeclaredTypes`): with the
declared types, libEnzyme can take the call to itself for the function it is making and give
it a tape of a type of its own, which no shared derivative carries, while without them it
makes the call a function of its own and the tape a plain one. On Julia 1.13 that is so for
`Base.mapreduce_impl`, which a sum over the columns of a matrix of more than 16 rows calls.
"""
function define_shared_callee!(fn::LLVM.Function, key::SharedCalleeKey, enzyme_ctx::EnzymeContext, declared::Bool)::SharedCalleeUse
    mod = LLVM.parent(fn)
    nparams = length(LLVM.parameters(fn))
    nparams == length(key.constant_args) || throw(SharedCalleeDeclined("libEnzyme asked for another number of arguments than it has"))
    ctx = LLVM.context(fn)
    parameter_attributes = LLVM.parameter_attributes(fn)
    args_typeInfo = Vector{TypeTree}(undef, nparams)
    for i in 1:nparams
        args_typeInfo[i] = declared ? declared_typetree(parameter_attributes[i], ctx) : TypeTree()
    end
    ret_typeInfo = declared ? declared_typetree(LLVM.return_attributes(fn), ctx) : TypeTree()
    untyped = enzyme_ctx.shared_untyped
    caller_checks = enzyme_ctx.shared_caller_checks
    args_known_values = API.IntList[API.IntList() for _ in 1:nparams]
    args_activity = key.constant_args
    width = 1
    augmented_primalf = nothing
    returns = (Int64(0), Int64(0), Int64(0))
    existed = (false, false, false)
    uses_arena = false
    local adjointf
    try
        LLVM.@dispose logic = Logic() begin
            TA = TypeAnalysis(logic)
            typeInfo = FnTypeInfo(ret_typeInfo, args_typeInfo, args_known_values)
            if key.split
                augmented = API.EnzymeCreateAugmentedPrimalForCaller(
                    logic, fn, key.retType, args_activity, TA, key.returnUsed,
                    key.shadowReturnUsed, typeInfo, key.subsequent_calls_may_write,
                    key.overwritten_args, key.nowrite_shadows, key.runtimeActivity, key.strongZero,
                    width, key.atomicAdd, key.callerProvidesStorage,
                )
                if API.EnzymeExtractUnderlyingTapeTypeFromAugmentation(augmented) != C_NULL
                    declared && throw(SelfTapeWithDeclaredTypes())
                    throw(SharedCalleeDeclined("it calls itself, and its tape has a type only its own module knows"))
                end
                augmented_primalf = LLVM.Function(API.EnzymeExtractFunctionFromAugmentation(augmented))
                tape = API.EnzymeExtractTapeTypeFromAugmentation(augmented)
                data = zeros(Int64, 3)
                found = zeros(UInt8, 3)
                API.EnzymeExtractReturnInfo(augmented, data, found)
                returns = (data[1], data[2], data[3])
                existed = (found[1] != 0, found[2] != 0, found[3] != 0)
                uses_arena = API.EnzymeAugmentationUsesCallerTapeArena(augmented)
                adjointf = LLVM.Function(
                    API.EnzymeCreatePrimalAndGradientForCaller(
                        logic, fn, key.retType, args_activity, TA, false, false,
                        API.DEM_ReverseModeGradient, key.runtimeActivity, key.strongZero, width,
                        key.freeMemory, tape, typeInfo, key.subsequent_calls_may_write,
                        key.overwritten_args, augmented, key.atomicAdd,
                    ),
                )
            else
                adjointf = LLVM.Function(
                    API.EnzymeCreatePrimalAndGradientForCaller(
                        logic, fn, key.retType, args_activity, TA, key.returnUsed,
                        key.shadowReturnUsed, API.DEM_ReverseModeCombined, key.runtimeActivity,
                        key.strongZero, width, key.freeMemory, C_NULL, typeInfo,
                        key.subsequent_calls_may_write, key.overwritten_args, C_NULL, key.atomicAdd,
                    ),
                )
            end
        end
    catch err
        # Our own refusals come after libEnzyme has returned, and its functions can go.
        (err isa SharedCalleeDeclined || err isa SelfTapeWithDeclaredTypes) && rethrow()
        throw(SharedCalleeUnwound(err))
    end
    # What libEnzyme could not type here gave the derivative a throw (`julia_error`); its
    # caller's analysis may type it.
    enzyme_ctx.shared_untyped > untyped &&
        throw(SharedCalleeDeclined("the types of its code cannot all be deduced without its caller"))
    enzyme_ctx.shared_caller_checks > caller_checks &&
        throw(SharedCalleeDeclined("whether it uses constant data as temporary storage depends on its caller"))
    id = Threads.atomic_add!(SHARED_CALLEE_ID, 1)
    primal = LLVM.name(fn)
    gradient = shared_callee_name("diffe", primal, id)
    gradient_type = export_shared_callee!(adjointf, gradient, "gradient")
    augmented_name = ""
    augmented_type = ""
    if augmented_primalf !== nothing
        augmented_name = shared_callee_name("augmented_", primal, id)
        augmented_type = export_shared_callee!(augmented_primalf, augmented_name, "augmented")
        existed[1] && push!(augmented_primalf.function_attributes, StringAttribute(SHARED_CALLEE_TAPE_ATTR, string(returns[1], ' ', gradient)))
    end
    if !haskey(LLVM.flags(mod), SHARED_CALLEE_DEFINED_FLAG)
        LLVM.flags(mod)[SHARED_CALLEE_DEFINED_FLAG, LLVM.API.LLVMModuleFlagBehaviorWarning] =
            LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    end
    use = SharedCalleeUse(key, augmented_name, gradient, returns, existed, uses_arena, nothing)
    lock(SHARED_CALLEE_LOCK)
    try
        SHARED_CALLEES_DEFINED[gradient] = DefinedSharedCallee(use, augmented_type, gradient_type, enzyme_ctx)
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
    return use
end

# The functions of `mod` after `last`, or all of them without one.
function functions_after(mod::LLVM.Module, last::LLVM.API.LLVMValueRef)::Vector{LLVM.Function}
    added = LLVM.Function[]
    ref = last == C_NULL ? LLVM.API.LLVMGetFirstFunction(mod) : LLVM.API.LLVMGetNextFunction(last)
    while ref != C_NULL
        push!(added, LLVM.Function(ref))
        ref = LLVM.API.LLVMGetNextFunction(ref)
    end
    return added
end

# The functions whose code uses `f`: those with an instruction that names it, by itself or in a
# constant, such as the initializer of a global variable. Read through the C API, as a wrapper
# for each use would cost more than the walk.
function functions_using(f::LLVM.Function)::Set{LLVM.API.LLVMValueRef}
    users = Set{LLVM.API.LLVMValueRef}()
    seen = Set{LLVM.API.LLVMValueRef}((f.ref,))
    todo = LLVM.API.LLVMValueRef[f.ref]
    while !isempty(todo)
        use = LLVM.API.LLVMGetFirstUse(pop!(todo))
        while use != C_NULL
            user = LLVM.API.LLVMGetUser(use)
            if LLVM.API.LLVMIsAInstruction(user) != C_NULL
                push!(users, LLVM.API.LLVMGetBasicBlockParent(LLVM.API.LLVMGetInstructionParent(user)))
            elseif LLVM.API.LLVMIsAFunction(user) != C_NULL
                push!(users, user)
            elseif !(user in seen)
                push!(seen, user)
                push!(todo, user)
            end
            use = LLVM.API.LLVMGetNextUse(use)
        end
    end
    return users
end

# The functions among `added` that the shared derivatives this compilation defined or declared
# consist of, with every function of `added` their code uses.
function shared_callee_functions(mod::LLVM.Module, added::Vector{LLVM.Function}, enzyme_ctx::EnzymeContext)::Set{LLVM.API.LLVMValueRef}
    refs = Set{LLVM.API.LLVMValueRef}()
    for f in added
        push!(refs, f.ref)
    end
    kept = Set{LLVM.API.LLVMValueRef}()
    todo = LLVM.API.LLVMValueRef[]
    functions = LLVM.functions(mod)
    for use in values(enzyme_ctx.shared_callees)
        for name in (use.gradient, use.augmented)
            name == "" && continue
            ref = functions[name].ref
            (ref in refs && !(ref in kept)) || continue
            push!(kept, ref)
            push!(todo, ref)
        end
    end
    isempty(todo) && return kept
    used = Dict{LLVM.API.LLVMValueRef, Vector{LLVM.API.LLVMValueRef}}()
    for f in added, user in functions_using(f)
        push!(get!(Vector{LLVM.API.LLVMValueRef}, used, user), f.ref)
    end
    while !isempty(todo)
        for ref in get(used, pop!(todo), LLVM.API.LLVMValueRef[])
            ref in kept && continue
            push!(kept, ref)
            push!(todo, ref)
        end
    end
    return kept
end

# Erase what an attempt to differentiate a callee left in the module when it was declined after
# libEnzyme returned: the functions it added, which nothing outside of them calls. The
# compilation goes on, and differentiates the callee with its caller. After a throw inside
# libEnzyme they stay (`SharedCalleeUnwound`).
#
# Among them can be the shared derivatives of what the callee calls. Those are finished, made
# by a logic of their own, and `shared_callee_use` gives them to whatever in this compilation
# asks for them next, such as the second attempt: they stay, with what they call. Erased, they
# were still found by their key, and the next request for one failed with a `KeyError`.
function erase_functions_after!(mod::LLVM.Module, last::LLVM.API.LLVMValueRef, enzyme_ctx::EnzymeContext)::Nothing
    added = functions_after(mod, last)
    kept = shared_callee_functions(mod, added, enzyme_ctx)
    for f in added
        f.ref in kept || LLVM.replace_uses!(f, LLVM.UndefValue(LLVM.value_type(f)))
    end
    for f in added
        f.ref in kept || LLVM.erase!(f)
    end
    return nothing
end

# Differentiate `fn` for every caller to share, first with the types declared for its
# arguments and then, for a callee whose call to itself those types give a tape no shared
# derivative carries, without them (`define_shared_callee!`). The second attempt is kept only
# where libEnzyme types all of its code, as the first.
function try_define_shared_callee!(fn::LLVM.Function, key::SharedCalleeKey, enzyme_ctx::EnzymeContext)::SharedCalleeUse
    mod = LLVM.parent(fn)
    last = LLVM.API.LLVMGetLastFunction(mod)
    untyped = enzyme_ctx.shared_untyped
    caller_checks = enzyme_ctx.shared_caller_checks
    push!(enzyme_ctx.shared_in_progress, key)
    return try
        try
            return define_shared_callee!(fn, key, enzyme_ctx, true)
        catch err
            # What it could not type is erased with it, and counts for no derivative around it.
            enzyme_ctx.shared_untyped = untyped
            enzyme_ctx.shared_caller_checks = caller_checks
            # What libEnzyme was making when a throw left it keeps its handles (`SharedCalleeUnwound`).
            err isa SharedCalleeUnwound || erase_functions_after!(mod, last, enzyme_ctx)
            err isa SelfTapeWithDeclaredTypes || rethrow()
        end
        try
            return define_shared_callee!(fn, key, enzyme_ctx, false)
        catch err
            enzyme_ctx.shared_untyped = untyped
            enzyme_ctx.shared_caller_checks = caller_checks
            err isa SharedCalleeUnwound || erase_functions_after!(mod, last, enzyme_ctx)
            rethrow()
        end
    finally
        pop!(enzyme_ctx.shared_in_progress)
    end
end

function shared_callee_address(jd, name::String)::Ptr{Cvoid}
    ptr = pointer(JIT.lookup(jd, name))
    ptr === C_NULL && throw(SharedCalleeDeclined("the JIT has no code for it"))
    return ptr
end

# The names of the functions that the function `root` of `mod` reaches through direct calls,
# itself included.
function reached_function_names(mod::LLVM.Module, root::String)::Set{String}
    names = Set{String}()
    haskey(LLVM.functions(mod), root) || return names
    first = LLVM.functions(mod)[root].ref
    seen = Set{LLVM.API.LLVMValueRef}((first,))
    todo = LLVM.API.LLVMValueRef[first]
    while !isempty(todo)
        cur = pop!(todo)
        push!(names, LLVM.name(LLVM.Function(cur)))
        bb = LLVM.API.LLVMGetFirstBasicBlock(cur)
        while bb != C_NULL
            inst = LLVM.API.LLVMGetFirstInstruction(bb)
            while inst != C_NULL
                if LLVM.API.LLVMIsACallInst(inst) != C_NULL || LLVM.API.LLVMIsAInvokeInst(inst) != C_NULL
                    callee = LLVM.API.LLVMGetCalledValue(inst)
                    if LLVM.API.LLVMIsAFunction(callee) != C_NULL && LLVM.API.LLVMCountBasicBlocks(callee) != 0 && !(callee in seen)
                        push!(seen, callee)
                        push!(todo, callee)
                    end
                end
                inst = LLVM.API.LLVMGetNextInstruction(inst)
            end
            bb = LLVM.API.LLVMGetNextBasicBlock(bb)
        end
    end
    return names
end

"""
    shared_callee_findings(mod, defined)

What each of the shared derivatives `defined` in `mod` calls, and what it calls in turn, for
the reports of the derivatives that will call it at its address: the findings of one copy of
the module that holds nothing but these derivatives, each given the ones in the code it
reaches. The copy and its scan are made once for all of them, so publishing costs a pass
over the module, however many derivatives it defines. `nothing` for each if the scan failed.
"""
function shared_callee_findings(mod::LLVM.Module, defined::Vector{DefinedSharedCallee})::Vector{Any}
    only = copy(mod)
    try
        kept = Set{String}()
        for d in defined
            push!(kept, d.use.gradient)
            d.use.augmented == "" || push!(kept, d.use.augmented)
        end
        for f in LLVM.functions(only)
            isempty(LLVM.blocks(f)) && continue
            if LLVM.name(f) in kept
                # In the copy they are what is entered from outside (`scan_derivative`).
                delete!(f.function_attributes, SHARED_CALLEE_DEFINED_ATTR)
            else
                LLVM.linkage!(f, LLVM.API.LLVMInternalLinkage)
            end
        end
        run!(GlobalDCEPass(), only)
        findings, _ = scanned_findings(only)
        result = Any[]
        for d in defined
            if findings === nothing
                push!(result, nothing)
                continue
            end
            reached = reached_function_names(only, d.use.gradient)
            d.use.augmented == "" || union!(reached, reached_function_names(only, d.use.augmented))
            push!(result, DerivativeFinding[f for f in findings if f.in_function in reached])
        end
        return result
    finally
        LLVM.dispose(only)
    end
end

function take_defined_shared_callee!(gradient::String)::Union{Nothing, DefinedSharedCallee}
    lock(SHARED_CALLEE_LOCK)
    try
        return pop!(SHARED_CALLEES_DEFINED, gradient, nothing)
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
end

# Publish the derivative `defined`, whose functions the JIT just compiled with `mod`.
function publish_defined_shared_callee!(mod::LLVM.Module, jd, defined::DefinedSharedCallee, world::UInt, validity::Union{Nothing, Core.CodeInstance}, edges::Vector{Any}, activity_deps::Vector{Any}, findings)::Nothing
    use = defined.use
    functions = LLVM.functions(mod)
    haskey(functions, use.gradient) && (use.augmented == "" || haskey(functions, use.augmented)) ||
        throw(SharedCalleeDeclined("optimization removed its derivative"))
    # `fixup_callconv!` gives a derivative that returns through memory another signature.
    if string(LLVM.function_type(functions[use.gradient])) != defined.gradient_type ||
            (use.augmented != "" && string(LLVM.function_type(functions[use.augmented])) != defined.augmented_type)
        throw(SharedCalleeDeclined("optimization changed the type of its derivative"))
    end
    names = Pair{String, Ptr{Cvoid}}[use.gradient => shared_callee_address(jd, use.gradient)]
    use.augmented == "" || push!(names, use.augmented => shared_callee_address(jd, use.augmented))
    declarations = shared_callee_declarations(mod, names)
    entry = SharedCalleeDerivative(
        use.key, world, validity, "", use.augmented, use.gradient, declarations, use.returns,
        use.existed, use.uses_arena, edges, activity_deps, defined.enzyme_ctx.by_threads, findings,
        haskey(LLVM.flags(mod), "enzyme_const_origin_relied"), haskey(LLVM.flags(mod), "enzyme_mixed_activity"),
        haskey(LLVM.flags(mod), "enzyme_reshaped_constant_left"), haskey(LLVM.flags(mod), "enzyme_growth_frame"),
    )
    lock(SHARED_CALLEE_LOCK)
    try
        for (_, addr) in names
            SHARED_CALLEE_ADDRESSES[reinterpret(UInt, addr)] = entry
        end
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
    publish_shared_callee!(entry, world)
    return nothing
end

"""
    publish_defined_shared_callees!(mod, jd, world)

Publish the derivatives of callees that the compilation of `mod` defined in it
(`define_shared_callee!`), now that the JIT compiled `mod` into `jd`: later compilations
call them at the addresses they have there.

What they depend on is followed together: the callees themselves, which Julia invalidates
with everything they call, what invalidates any derivative (rules, what is declared
inactive), and what the compilation that made them depends on. Redefining one of the
callees drops them all, and each is made again where it is next needed.
"""
function publish_defined_shared_callees!(mod::LLVM.Module, jd, world::UInt)::Nothing
    haskey(LLVM.flags(mod), SHARED_CALLEE_DEFINED_FLAG) || return nothing
    defined = DefinedSharedCallee[]
    for f in LLVM.functions(mod)
        isempty(LLVM.blocks(f)) && continue
        for attr in collect(f.function_attributes)
            (attr isa LLVM.StringAttribute && attr.kind == SHARED_CALLEE_DEFINED_ATTR && attr.value == "gradient") || continue
            taken = take_defined_shared_callee!(LLVM.name(f))
            taken === nothing || push!(defined, taken)
        end
    end
    isempty(defined) && return nothing
    try
        findings = shared_callee_findings(mod, defined)
        edges = add_rule_edges!(Any[], API.DEM_ReverseModeCombined)
        for d in defined
            add_edge!(edges, d.use.key.mi)
        end
        append!(edges, defined[1].enzyme_ctx.edges)
        activity_deps = flatten_activity_deps(defined[1].enzyme_ctx.activity_deps)
        validity = track_validity(edges, activity_deps, world)
        for (d, theirs) in zip(defined, findings)
            try
                publish_defined_shared_callee!(mod, jd, d, world, validity, edges, activity_deps, theirs)
            catch err
                err isa SharedCalleeDeclined || rethrow()
                note_shared_callee_declined!(err.reason)
            end
        end
    catch err
        err isa InterruptException && rethrow()
        SharedCalleeStrict[] && rethrow()
        note_shared_callee_declined!("publishing it failed: " * sprint(showerror, err))
    end
    return nothing
end

is_defined_shared_callee(f::LLVM.Function)::Bool = haskey(f.function_attributes, SHARED_CALLEE_DEFINED_ATTR)

"""
    shared_tape_reader(f)::Union{Nothing, Tuple{Vector{Cuint}, LLVM.Argument}}

Where the tape of `f` goes if `f` is the augmented forward pass of a shared derivative that this
module defines: the index path of the tape in what `f` returns, and the parameter of its reverse
pass that takes it. Other modules call the two by address, so what the reverse pass does with the
tape counts also where no caller in this module gets that far. One that throws after the forward
pass, such as for constant data used as temporary storage, has no call of the reverse pass, or one
that no tape of `f` reaches.
"""
function shared_tape_reader(f::LLVM.Function)::Union{Nothing, Tuple{Vector{Cuint}, LLVM.Argument}}
    for attr in collect(f.function_attributes)
        (attr isa LLVM.StringAttribute && attr.kind == SHARED_CALLEE_TAPE_ATTR) || continue
        # With an abstract string, split can call isequal on an unknown character.
        # A new comparison method would invalidate the reader and its callers up to enzyme!.
        index, gradient = split(attr.value::String, ' '; limit = 2)
        functions = LLVM.functions(LLVM.parent(f))
        haskey(functions, String(gradient)) || return nothing
        # libEnzyme appends the tape to the other parameters.
        tape = last(collect(LLVM.parameters(functions[String(gradient)])))
        return (index == "-1" ? Cuint[] : Cuint[parse(Cuint, index)], tape)
    end
    return nothing
end

# Why there is no shared derivative of `key`, kept until the callee or a rule changes.
function declined_shared_callee(key::SharedCalleeKey, world::UInt, reason::String)::SharedCalleeDerivative
    edges = add_edge!(Any[], key.mi)
    add_rule_edges!(edges, API.DEM_ReverseModeCombined)
    validity = track_validity(edges)
    return SharedCalleeDerivative(
        key, world, validity, reason, "", "", UInt8[], (0, 0, 0), (false, false, false),
        false, edges, Any[], false, nothing, false, false, false, false,
    )
end

"""
    compile_without_waiting(job, key)

`compile_and_publish(job, key)` in `thunk`'s generator (`cached_compilation` with
`may_wait = false`), which runs while Julia infers the caller of the derivative. No
derivatives of callees are shared there: following what one was compiled from takes a
function of its own to infer, which a generator may not ask for (`track_validity`).
"""
function compile_without_waiting(@nospecialize(job::CompilerJob), key::UInt)::CompileResult
    storage = task_local_storage()
    previous = get(storage, SHARE_CALLEES_KEY, true)
    storage[SHARE_CALLEES_KEY] = false
    try
        return compile_and_publish(job, key)
    finally
        storage[SHARE_CALLEES_KEY] = previous
    end
end

"""
    compile_unshared(job)

`GPUCompiler.compile_unhooked(:llvm, job)` with every callee differentiated in the module:
for reflection (`reflect`), which shows a derivative whole and links nothing, so a shared
derivative it defined would never get an address.
"""
function compile_unshared(@nospecialize(job::CompilerJob))
    storage = task_local_storage()
    previous = get(storage, SHARE_CALLEES_KEY, true)
    storage[SHARE_CALLEES_KEY] = false
    try
        return Base.inferencebarrier(GPUCompiler.compile_unhooked)(:llvm, job)::Tuple{LLVM.Module, Any}
    finally
        storage[SHARE_CALLEES_KEY] = previous
    end
end

function note_shared_callee_reused!()::Nothing
    lock(SHARED_CALLEE_LOCK)
    try
        SHARED_CALLEE_COUNTS.reused += 1
    finally
        unlock(SHARED_CALLEE_LOCK)
    end
    return nothing
end

"""
    shared_callee_use(fn, key, enzyme_ctx)

The shared derivative of `key` in the module of the compilation in progress: the one its
module holds already, a published one, or one it defines now from `fn`, the code of the
callee in the module. `nothing` if there is none: the callee is differentiated with its
caller.
"""
function shared_callee_use(fn::LLVM.Function, key::SharedCalleeKey, enzyme_ctx::EnzymeContext)::Union{Nothing, SharedCalleeUse}
    known = get(enzyme_ctx.shared_callees, key, nothing)
    known === nothing || return known::SharedCalleeUse
    world = enzyme_ctx.world
    entry = cached_shared_callee(key, world)
    use = if entry !== nothing
        if entry.reason != ""
            note_shared_callee_declined!(entry.reason)
            return nothing
        end
        imported = import_shared_callee!(fn, entry, enzyme_ctx)
        imported === nothing && return nothing
        note_shared_callee_reused!()
        imported
    else
        in_progress = enzyme_ctx.shared_in_progress
        # The logic that makes the derivative asks for it as well: this is the answer.
        (!isempty(in_progress) && in_progress[end]::SharedCalleeKey == key) && return nothing
        # A callee that reaches itself, directly or through others, is differentiated where
        # the cycle closes, with the function that calls it there.
        for other in in_progress
            if (other::SharedCalleeKey).mi === key.mi
                note_shared_callee_declined!("its own shared derivative is being made")
                return nothing
            end
        end
        try
            try_define_shared_callee!(fn, key, enzyme_ctx)
        catch err
            # Differentiated with its caller, the callee would be compiled in a module that still
            # holds what libEnzyme left: the error fails this compilation, and is not cached.
            err isa SharedCalleeUnwound && throw(err.err)
            err isa InterruptException && rethrow()
            reason = if err isa SharedCalleeDeclined
                err.reason
            elseif SharedCalleeStrict[]
                rethrow()
            else
                "differentiating it by itself failed: " * sprint(showerror, err)
            end
            publish_shared_callee!(declined_shared_callee(key, world, reason), world)
            note_shared_callee_declined!(reason)
            return nothing
        end
    end
    enzyme_ctx.shared_callees[key] = use
    use.augmented == "" || (enzyme_ctx.shared_augmented[use.augmented] = use)
    return use
end

# The kind of the writes that follow a call (libEnzyme's `subsequent_calls_may_write`) as a
# shared derivative of its callee uses it. libEnzyme hands an external derivative no access
# tags, and without them it counts a store with a TBAA tag (`SubsequentWriteTBAA`, 8) as any
# write (`normalizedWrites` in its `EnzymeLogic.cpp`); any write absorbs the other kinds.
# `SubsequentWritesDifferentiablePointers` is a property of all those writes, whatever their
# kinds, and stays.
function shared_later_write_kind(kind::UInt8)::UInt8
    property = kind & API.SubsequentWritesDifferentiablePointers
    kinds = kind & ~API.SubsequentWritesDifferentiablePointers
    kinds & (API.SubsequentWriteAny | API.SubsequentWriteTBAA) != 0x00 && return API.SubsequentWriteAny | property
    return kinds | property
end

# The `AtomicAdd` setting that the code of a shared derivative holds: the one it hands on to
# what it reaches through dynamic dispatch and to the bodies of threaded loops. A callee that
# inherits plain accumulation and one that also runs work in parallel have the same setting of
# their own, and with one thread both accumulate plainly, but they hand on different ones (see
# `atomic_add_for`).
function shared_callee_setting(enzyme_ctx::EnzymeContext)::Union{AtomicAddSetting, ForSeveralThreads}
    setting = enzyme_ctx.callee_atomic_add
    return enzyme_ctx.several_threads ? ForSeveralThreads(setting) : setting
end

# The key of the derivative libEnzyme asks for, or `nothing` where none is shared.
function shared_callee_key(
        fn::LLVM.Function, split::Bool, retType::API.CDIFFE_TYPE,
        constant_args::Ptr{API.CDIFFE_TYPE}, nargs::Csize_t, returnUsed::UInt8,
        shadowReturnUsed::UInt8, subsequent_calls_may_write::UInt8,
        overwritten_args::Ptr{UInt8}, nowrite_shadows::Ptr{UInt8}, nnowrite::Csize_t,
        runtimeActivity::UInt8, strongZero::UInt8, AtomicAdd::UInt8,
        callerProvidesStorage::UInt8, freeMemory::UInt8,
    )::Union{Nothing, SharedCalleeKey}
    isassigned(ENZYME_CONTEXT) || return nothing
    enzyme_ctx = enzyme_context()
    enzyme_ctx.share_callees || return nothing
    job = enzyme_ctx.job
    job isa CompilerJob || return nothing
    mi, _ = enzyme_custom_extract_mi(fn, false)
    mi isa Core.MethodInstance || return nothing
    if isempty(enzyme_ctx.shared_conditions)
        enzyme_ctx.shared_conditions = shared_callee_conditions()
    end
    # One entry per argument: libEnzyme reads an argument it has no entry for as one whose
    # shadow may be written.
    nowrite = zeros(UInt8, split ? nargs : 0)
    for i in 1:min(length(nowrite), nnowrite)
        nowrite[i] = unsafe_load(nowrite_shadows, i)
    end
    ignored = split && SHARED_CALLEES_KEY_IGNORED_PRIMALS[] ?
        API.EnzymeReverseIgnoresPrimalArguments(fn, nargs) : UInt8[]
    key = SharedCalleeKey(
        mi,
        split,
        retType,
        copy(unsafe_wrap(Array, constant_args, nargs)),
        copy(unsafe_wrap(Array, overwritten_args, nargs)),
        nowrite,
        ignored,
        shared_later_write_kind(subsequent_calls_may_write),
        returnUsed != 0,
        shadowReturnUsed != 0,
        runtimeActivity != 0,
        strongZero != 0,
        AtomicAdd != 0,
        callerProvidesStorage != 0,
        freeMemory != 0,
        string(LLVM.function_type(fn)),
        shared_callee_setting(enzyme_ctx),
        enzyme_ctx.shared_conditions,
        haskey(LLVM.flags(LLVM.parent(fn)), "enzyme_const_args_disjoint"),
    )
    return key
end

"""
    external_augmented(todiff, ...)

libEnzyme's `EnzymeExternalAugmented`: the shared augmented forward pass of `todiff` for one
call, declared in the module of `todiff` and described in `out`. Returns 0 where the callee
is differentiated with its caller.
"""
function external_augmented(
        todiff::LLVM.API.LLVMValueRef, retType::API.CDIFFE_TYPE,
        constant_args::Ptr{API.CDIFFE_TYPE}, nargs::Csize_t, returnUsed::UInt8,
        shadowReturnUsed::UInt8, subsequent_calls_may_write::UInt8,
        overwritten_args::Ptr{UInt8}, nowrite_shadows::Ptr{UInt8}, nnowrite::Csize_t,
        runtimeActivity::UInt8, strongZero::UInt8, width::Cuint, AtomicAdd::UInt8,
        callerProvidesStorage::UInt8, out::Ptr{API.CExternalAugmentedReturn},
    )::UInt8
    width == 1 || return 0x00
    fn = LLVM.Function(todiff)
    key = shared_callee_key(
        fn, true, retType, constant_args, nargs, returnUsed, shadowReturnUsed,
        subsequent_calls_may_write, overwritten_args, nowrite_shadows, nnowrite,
        runtimeActivity, strongZero, AtomicAdd, callerProvidesStorage, 0x01,
    )
    key === nothing && return 0x00
    use = shared_callee_use(fn, key, enzyme_context())
    use === nothing && return 0x00
    augmented = LLVM.functions(LLVM.parent(fn))[use.augmented]
    unsafe_store!(
        out,
        API.CExternalAugmentedReturn(
            augmented.ref, use.returns[1], use.returns[2], use.returns[3],
            use.existed[1], use.existed[2], use.existed[3], use.uses_arena,
        ),
    )
    return 0x01
end

"""
    external_gradient(todiff, ...)

libEnzyme's `EnzymeExternalGradient`: the reverse pass of the shared augmented forward pass
`augmented`, or, without one, the shared combined derivative of `todiff` for one call.
Returns null where the callee is differentiated with its caller.
"""
function external_gradient(
        todiff::LLVM.API.LLVMValueRef, retType::API.CDIFFE_TYPE,
        constant_args::Ptr{API.CDIFFE_TYPE}, nargs::Csize_t, returnUsed::UInt8,
        shadowReturnUsed::UInt8, mode::API.CDerivativeMode, subsequent_calls_may_write::UInt8,
        overwritten_args::Ptr{UInt8}, runtimeActivity::UInt8, strongZero::UInt8, width::Cuint,
        freeMemory::UInt8, AtomicAdd::UInt8, additionalType::LLVM.API.LLVMTypeRef,
        augmented::LLVM.API.LLVMValueRef,
    )::LLVM.API.LLVMValueRef
    width == 1 || return C_NULL
    fn = LLVM.Function(todiff)
    if augmented != C_NULL
        isassigned(ENZYME_CONTEXT) || return C_NULL
        use = get(enzyme_context().shared_augmented, LLVM.name(LLVM.Function(augmented)), nothing)
        use === nothing && return C_NULL
        use = use::SharedCalleeUse
        key = use.key
        # The reverse pass was compiled with the forward pass, for what libEnzyme asks of the
        # reverse pass of every call. Anything else has no shared code.
        if mode != API.DEM_ReverseModeGradient || returnUsed != 0 || shadowReturnUsed != 0 ||
                (freeMemory != 0) != key.freeMemory || retType != key.retType ||
                shared_later_write_kind(subsequent_calls_may_write) != key.subsequent_calls_may_write ||
                (runtimeActivity != 0) != key.runtimeActivity || (strongZero != 0) != key.strongZero ||
                (AtomicAdd != 0) != key.atomicAdd ||
                unsafe_wrap(Array, constant_args, nargs) != key.constant_args ||
                unsafe_wrap(Array, overwritten_args, nargs) != key.overwritten_args
            note_shared_callee_declined!("libEnzyme asked for a reverse pass other than the one compiled with its forward pass")
            return C_NULL
        end
        return LLVM.functions(LLVM.parent(fn))[use.gradient].ref
    end
    (mode == API.DEM_ReverseModeCombined && additionalType == C_NULL) || return C_NULL
    key = shared_callee_key(
        fn, false, retType, constant_args, nargs, returnUsed, shadowReturnUsed,
        subsequent_calls_may_write, overwritten_args, Ptr{UInt8}(C_NULL), Csize_t(0),
        runtimeActivity, strongZero, AtomicAdd, 0x00, freeMemory,
    )
    key === nothing && return C_NULL
    use = shared_callee_use(fn, key, enzyme_context())
    use === nothing && return C_NULL
    return LLVM.functions(LLVM.parent(fn))[use.gradient].ref
end

function register_shared_callees!()::Nothing
    SHARED_CALLEES_SUPPORTED[] = API.external_derivatives_supported()
    SHARED_CALLEES_SUPPORTED[] || return nothing
    SHARED_CALLEES_KEY_IGNORED_PRIMALS[] = API.ignored_primals_supported()
    SHARED_CALLEES_KEY_IGNORED_PRIMALS[] && API.EnzymeSetExternalKeysIgnoredPrimals(true)
    API.EnzymeSetExternalDerivativeProviders(
        Enzyme.@callback_cfunction(
            external_augmented,
            UInt8,
            (
                LLVM.API.LLVMValueRef, API.CDIFFE_TYPE, Ptr{API.CDIFFE_TYPE}, Csize_t, UInt8,
                UInt8, UInt8, Ptr{UInt8}, Ptr{UInt8}, Csize_t, UInt8, UInt8, Cuint, UInt8,
                UInt8, Ptr{API.CExternalAugmentedReturn},
            )
        ),
        Enzyme.@callback_cfunction(
            external_gradient,
            LLVM.API.LLVMValueRef,
            (
                LLVM.API.LLVMValueRef, API.CDIFFE_TYPE, Ptr{API.CDIFFE_TYPE}, Csize_t, UInt8,
                UInt8, API.CDerivativeMode, UInt8, Ptr{UInt8}, UInt8, UInt8, Cuint, UInt8,
                UInt8, LLVM.API.LLVMTypeRef, LLVM.API.LLVMValueRef,
            )
        ),
    )
    return nothing
end
