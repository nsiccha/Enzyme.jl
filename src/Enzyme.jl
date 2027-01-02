module Enzyme

import EnzymeCore

import EnzymeCore:
    Forward,
    ForwardWithPrimal,
    Reverse,
    ReverseWithPrimal,
    ReverseSplitNoPrimal,
    ReverseSplitWithPrimal,
    ReverseSplitModified,
    ReverseSplitWidth,
    Mode,
    ReverseMode,
    ReverseModeSplit,
    ForwardMode,
    ReverseHolomorphic,
    ReverseHolomorphicWithPrimal
export Forward,
    ForwardWithPrimal,
    Reverse,
    ReverseWithPrimal,
    ReverseSplitNoPrimal,
    ReverseSplitWithPrimal,
    ReverseSplitModified,
    ReverseSplitWidth,
    Mode,
    ReverseMode,
    ReverseModeSplit,
    ForwardMode,
    ReverseHolomorphic,
    ReverseHolomorphicWithPrimal

import EnzymeCore:
    Annotation,
    Const,
    Active,
    Duplicated,
    DuplicatedNoNeed,
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    ABI,
    DefaultABI,
    FFIABI,
    InlineABI,
    NonGenABI,
    set_err_if_func_written,
    clear_err_if_func_written,
    set_abi,
    set_runtime_activity,
    clear_runtime_activity,
    set_strong_zero,
    clear_strong_zero,
    set_atomic_add,
    within_autodiff,
    ignore_derivatives,
    WithPrimal,
    NoPrimal,
    needs_primal,
    runtime_activity,
    strong_zero,
    atomic_add
export Annotation,
    Const,
    Active,
    Duplicated,
    DuplicatedNoNeed,
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    DefaultABI,
    FFIABI,
    InlineABI,
    NonGenABI,
    set_err_if_func_written,
    clear_err_if_func_written,
    set_abi,
    set_runtime_activity,
    clear_runtime_activity,
    set_strong_zero,
    clear_strong_zero,
    set_atomic_add,
    WithPrimal,
    NoPrimal,
    within_autodiff,
    needs_primal,
    runtime_activity,
    strong_zero,
    atomic_add

import EnzymeCore: BatchDuplicatedFunc
export BatchDuplicatedFunc

import EnzymeCore: MixedDuplicated, BatchMixedDuplicated
export MixedDuplicated, BatchMixedDuplicated

import EnzymeCore: batch_size, get_func
export batch_size, get_func

import EnzymeCore:
    autodiff,
    autodiff_deferred,
    autodiff_thunk,
    autodiff_deferred_thunk,
    tape_type,
    make_zero,
    make_zero!,
    remake_zero!
export autodiff,
    autodiff_deferred,
    autodiff_thunk,
    autodiff_deferred_thunk,
    tape_type,
    make_zero,
    make_zero!,
    remake_zero!

export jacobian, gradient, gradient!, hvp, hvp!, hvp_and_gradient!
export batch_size, onehot, chunkedonehot
export WithGradient

using LinearAlgebra
import SparseArrays

import EnzymeCore: EnzymeRules
export EnzymeRules

# Independent code, must be loaded before "compiler.jl"
include("pmap.jl")

# `ProcessOnce(f)()` runs `f()` once per process. An image never carries that it ran.
#
# `__init__` is how a module sets itself up, but it is a root of a program that `juliac` trims,
# and it only runs when an image is loaded, not while a system image (which includes one that
# `juliac` builds) is being generated, when the generated functions of Enzyme already compile.
# So what an `__init__` cannot do there is set up when it is first used, like LLVM.jl does for
# its libraries (`LLVM.ensure_libraries`):
# - `API` and `Compiler.FFI` keep an `__init__`, which runs if Julia's code generator is
#   loaded (like GPUCompiler's), and are also set up on first use, for when it did not run.
# - `Compiler` and `Compiler.JIT` have none, since theirs would make the handlers the compiler
#   registers, and with them the compiler, part of every trimmed program. They are only set up
#   on first use (`Compiler.ensure_compiler_init!`).
@static if isdefined(Base, :OncePerProcess)
    const ProcessOnce = Base.OncePerProcess{Nothing}
else
    # Julia resets the `Ptr{Cvoid}` fields of a mutable struct to `C_NULL` when it serializes
    # an image.
    mutable struct ProcessOnce{F}
        @atomic initialized::Ptr{Cvoid}
        const lock::ReentrantLock
        const f::F
    end
    ProcessOnce(f::F) where {F} = ProcessOnce{F}(C_NULL, ReentrantLock(), f)

    @inline function (once::ProcessOnce)()
        (@atomic :acquire once.initialized) != C_NULL && return nothing
        return _run_once!(once)
    end

    @noinline function _run_once!(once::ProcessOnce)
        lock(once.lock)
        try
            if (@atomic :monotonic once.initialized) == C_NULL
                once.f()
                @atomic :release once.initialized = Ptr{Cvoid}(1)
            end
        finally
            unlock(once.lock)
        end
        return nothing
    end
end

# Whether Julia's code generator is loaded. A program that `juliac` trims has none, and then
# nothing can compile a derivative, so nothing needs the compiler set up.
has_codegen() = Base.libllvm_path() !== nothing

import GPUCompiler
import LLVM
using ScopedValues: ScopedValue, @with
include("api.jl")

Base.convert(::Type{API.CDerivativeMode}, ::ReverseMode) = API.DEM_ReverseModeCombined
Base.convert(::Type{API.CDerivativeMode}, ::ReverseModeSplit) = API.DEM_ReverseModeGradient
Base.convert(::Type{API.CDerivativeMode}, ::ForwardMode) = API.DEM_ForwardMode

function guess_activity end

"""
    InheritedPlainAdd

The `AtomicAdd` setting of a derivative that a caller compiled for plain accumulation
(`set_atomic_add(mode, false)`) reaches through dynamic dispatch. Such a callee accumulates
plainly too, unless it runs work on other threads itself: it is then compiled with the default,
where an explicit `false` is refused (see `Compiler.atomic_add_for`). It never appears in a mode.

The setting is the type itself, like an ABI. The compile cache is keyed by the hash of a job,
and the `objectid` of a job's parameters does not tell two singleton instances in one field
apart, so an instance would share a derivative with `nothing`.
"""
struct InheritedPlainAdd end

"""
    BelowPlainAdd

The `AtomicAdd` setting of what runs below a callee that got [`InheritedPlainAdd`](@ref) and
runs work on other threads: the functions that callee reaches through dynamic dispatch, and the
bodies of its threaded loops and tasks. It accumulates with the default. It also says that a
caller further up accumulates plainly, so the reverse pass of a task started here may not run
on once that caller continues (see `Compiler.ReverseTeam`). Like `InheritedPlainAdd`, it is the
type itself and never appears in a mode.
"""
struct BelowPlainAdd end

"""
    EnzymeContext

The state one differentiation of one module accumulates: the modules
`nested_codegen!` emitted and has yet to link, the edges the resulting
`CodeInstance` must depend on, the cache of already emitted nested
functions, the cached thunks already imported into one of those modules, and
the Julia values the module's global slots refer to and their addresses
(`julia_values` and `julia_slot_addrs`, keyed by the name of the slot; see
`Compiler.record_julia_values!`), and the Julia values Enzyme refers to by name
from the code it generates (`inserted_values`, keyed by the name of the `ejl_`
global without the prefix; see `insert_julia_value!`). `inserted_names` is the
inverse of `inserted_values` and compares the values with `===`. On GPUCompiler 2.x the
values of the slots are read straight from the relocation records of the
modules the compilation emitted (`relocations`), and `bakes` says whether the
back-end lets their host addresses into the code. `callee_atomic_add` is the
`AtomicAdd` setting the derivatives of the callees this compilation reaches
through dynamic dispatch are compiled with (see `Compiler.atomic_add_for`).
`several_threads` says that this compilation makes every choice the number of
threads decides as a process with several threads makes it, whatever the number
of the process compiling, and `by_threads` whether the number of threads
decided anything in the code of its module, the derivatives compiled on its
behalf and linked into it included (see `Compiler.ForSeveralThreads`).

A context belongs to a single `compile_unhooked` invocation, and holds the
world age that compilation runs in. It is not passed as an argument:
`compile_unhooked` binds it to the [`ENZYME_CONTEXT`](@ref) scoped value for
the duration of the compilation, and everything running under it -- the rule
handlers Enzyme calls back into, in particular -- reaches it with
[`enzyme_context`](@ref) and [`enzyme_world`](@ref). A nested compilation binds
its own context, which the outer one gets back when the nested compilation
returns.
"""
mutable struct EnzymeContext
    world::UInt
    modules_to_link::Vector{LLVM.Module}
    edges::Vector{Any}
    nested_cache::Dict{Core.MethodInstance, String}
    imported_thunks::Dict{Ptr{Cvoid}, String}
    julia_values::Dict{String, Any}
    julia_slot_addrs::Dict{String, Ptr{Cvoid}}
    inserted_values::Dict{String, Any}
    inserted_names::IdDict{Any, String}
    relocations::Vector{Any}
    bakes::Bool
    callee_atomic_add::Union{Bool, Nothing, Type{InheritedPlainAdd}, Type{BelowPlainAdd}}
    several_threads::Bool
    by_threads::Bool
    # Compile without libEnzyme's tape arena: another compilation is in progress, which may
    # differentiate what this one compiles again (repair `tape_arena`).
    without_tape_arena::Bool
    # This thunk is being built for import by another derivative.
    # A worker compiled inside a first-order derivative still needs its frame.
    without_growth_frame::Bool
    # Shared derivatives of `@noinline` callees (repair `shared_callee_derivatives`, see
    # `src/compiler/shared_callees.jl`): the job of this compilation (a `CompilerJob`),
    # whether it may call them, the ones its module calls or defines by what libEnzyme asked
    # for (`Compiler.SharedCalleeKey` to `Compiler.SharedCalleeUse`) and by the name of their
    # augmented forward pass, the keys of the shared derivatives it is making, the
    # options of the process the code depends on, once something asked for them, how
    # many values of a shared derivative in the making had no type (`ET_NoType`), and how many
    # checks of `Const` data in it depended on its callers (`constant_storage_misuse`).
    job::Any
    share_callees::Bool
    shared_callees::Dict{Any, Any}
    shared_augmented::Dict{String, Any}
    shared_in_progress::Vector{Any}
    shared_conditions::String
    shared_untyped::Int
    shared_caller_checks::Int
    # Compile-time read plan of the `Const` arguments for a derivative compiled with
    # `ConstArgsDisjoint` (see `src/compiler/const_args_disjoint.jl`).
    const_read_plan::Any
    # A copy of the module for the checks of `Const` data (an `LLVM.Module`), or `nothing`; see
    # `Compiler.resolve_rule_dispatches!`.
    rule_bodies::Any
    # Zero-filled `Memory` shadows shared between a split `MemoryRef`'s `mem` and `ptr_or_offset`
    # PHIs/selects on Julia 1.11+ (see `src/errors.jl`).
    # Its keys hold LLVM values, which are equal only when identical. An `IdDict` compares them without
    # calling `isequal`, to which packages add methods.
    fresh_memory_shadows::IdDict{Any, Any}
    # The `deps` of the activity results the compilation used, one vector per result; see
    # `Compiler.active_reg` and `Compiler.activity_deps`.
    activity_deps::Base.IdSet{Any}
    # The addresses of the objects in the code before LLVM optimizes it, in order. Before Julia 1.12 they are
    # numbers, and LLVM adds the offset of a field to them; see `Compiler.literal_object_at`.
    literal_objects::Vector{UInt}
    # For a derivative that is linked into a kernel, a `Compiler.KernelContext`: what the functions
    # that Enzyme adds to it are compiled with. `nothing` for the host.
    kernel::Any
    # The world age in which the compiler itself is running (as opposed to `world`, which
    # is the world of the user code being differentiated). Restored in C -> Julia
    # `@cfunction` callbacks so they stay in the compiler's world (e.g. a `FrozenWorld` or
    # a generator's `primary_world`) rather than jumping to the latest world.
    compiler_world::UInt
    # The `CompilerJob` of the primal, or `nothing` before it is known. `Compiler.emit_error`
    # reports errors in device code the way its back-end expects.
    primal_job::Union{Nothing, GPUCompiler.CompilerJob}
    # Memoized TypeTree table shared across compiler phases within one compilation
    # (keyed on `(ctx.ref, dl)` so switching LLVM contexts or data layouts resets it).
    typetree_seen::Any
    typetree_ctx::Ptr{Cvoid}
    typetree_dl::String
    EnzymeContext(world::Integer) = new(
        world,
        LLVM.Module[],
        Any[],
        Dict{Core.MethodInstance, String}(),
        Dict{Ptr{Cvoid}, String}(),
        Dict{String, Any}(),
        Dict{String, Ptr{Cvoid}}(),
        Dict{String, Any}(),
        IdDict{Any, String}(),
        Any[],
        true,
        nothing,
        false,
        false,
        false,
        false,
        nothing,
        false,
        Dict{Any, Any}(),
        Dict{String, Any}(),
        Any[],
        "",
        0,
        0,
        nothing,
        nothing,
        IdDict{Any, Any}(),
        Base.IdSet{Any}(),
        UInt[],
        nothing,
        ccall(:jl_get_tls_world_age, UInt, ()),
        nothing,
        nothing,
        C_NULL,
        ""
    )
end

"""
    ENZYME_CONTEXT

The [`EnzymeContext`](@ref) of the compilation running in the current dynamic
scope. Bound by `compile_unhooked`; read with [`enzyme_context`](@ref).
"""
const ENZYME_CONTEXT = ScopedValue{EnzymeContext}()

"""
    enzyme_context()

Return the [`EnzymeContext`](@ref) of the compilation running in the current
dynamic scope. It is an error to call this outside of a compilation.
"""
function enzyme_context()
    if !isassigned(ENZYME_CONTEXT)
        error("Enzyme: no EnzymeContext is active; this must be called during a compilation")
    end
    return ENZYME_CONTEXT[]
end

"""
    enzyme_world()

The world age the compilation running in the current dynamic scope was entered
with, that is, the world every method lookup Enzyme makes for it must use. It
is an error to call this outside of a compilation.
"""
enzyme_world()::UInt = enzyme_context().world

"""
    enzyme_world_if_active()

[`enzyme_world`](@ref), or `nothing` when no compilation is running in the
current dynamic scope. For code that must not fail when it cannot find a world,
such as the construction of an error message, and for the LLVM passes that run
after a compilation has already returned its module.
"""
function enzyme_world_if_active()::Union{Nothing, UInt}
    isassigned(ENZYME_CONTEXT) || return nothing
    return ENZYME_CONTEXT[].world
end

# Enzyme's C++ library calls Julia callbacks through `@cfunction`, which enters the
# latest world. Restore the world of the active compilation (`ENZYME_CONTEXT[].compiler_world`)
# so callbacks stay in the compiler's world (matching `LLVM.invoke_callback`).
# `Base.invoke_in_world` does not change the world in a generated function's generator,
# while entering a `@cfunction` still does, so use `Core._call_in_world_total` there.
# Routing the no-context fallback through `Base.invoke_in_world` at the current TLS world
# also prevents `@cfunction` from eagerly compiling the target or recording static backedges.
@inline function invoke_callback(f, args...)
    world = isassigned(ENZYME_CONTEXT) ?
        ENZYME_CONTEXT[].compiler_world :
        ccall(:jl_get_tls_world_age, UInt, ())
    if ccall(:jl_is_in_pure_context, Bool, ())
        return Core._call_in_world_total(world, f, args...)
    end
    return Base.invoke_in_world(world, f, args...)
end

# Build a C-callable `@cfunction` pointer whose thin zero-capture trampoline restores
# `ENZYME_CONTEXT[].compiler_world` via `invoke_callback` before entering `f`.
macro callback_cfunction(f, rt, argtypes)
    Meta.isexpr(argtypes, :tuple) || error("@callback_cfunction argument types must be a literal tuple")
    args = [Symbol(:arg_, i) for i in 1:length(argtypes.args)]
    typed_args = [:($(args[i])::$(argtypes.args[i])) for i in 1:length(args)]
    inv = GlobalRef(@__MODULE__, :invoke_callback)
    body = if rt === :Cvoid || rt === :Nothing
        quote
            $inv($f, $(args...))
            return nothing
        end
    else
        :(return $inv($f, $(args...))::$rt)
    end
    fn = Expr(:function, Expr(:tuple, typed_args...), body)
    return esc(Expr(:macrocall, GlobalRef(Base, Symbol("@cfunction")), __source__, fn, rt, argtypes))
end

# Like `Base.ntuple(f, ::Val{N})`, but narrows `N::Int` before `>= 0` so abstract
# `Val` calls do not pull a `>=(::Any, ::Int)` backedge invalidated by packages
# extending `Base.:(>=)` (e.g. ReverseDiff) on Julia < 1.14.
@inline function ntuple_val(f::F, ::Val{N}) where {F, N}
    n = N::Int
    (n >= 0) || throw(ArgumentError(LazyString("tuple length should be ≥ 0, got ", n)))
    return if @generated
        N isa Int && N >= 0 ?
            :(Base.Cartesian.@ntuple $N i -> f(i)) :
            :(throw(ArgumentError(LazyString("tuple length should be ≥ 0, got ", $N))))
    else
        ntuple(f, n)
    end
end

# These are defined before the compiler is included because a generator in it calls
# `vaEltypes` while it generates code (`rev_with_return` in src/rules/jitrules.jl). What a
# generator calls while it generates must be defined before its generated method.
# `jl_code_for_staged` runs a generator in the world its method was defined in. When Enzyme
# is loaded from source rather than from its package image (`--compiled-modules=existing`
# without a cache, `--compiled-modules=no`, a precompile that failed), a function defined
# after that method is, in that world, a const binding not defined yet. Julia 1.12 and
# later do not let a generator read such a binding, so it raised
# "UndefVarError: `vaEltypes` not defined in `Enzyme`". A package image gives every
# binding of the module the world it was loaded in, so the order matters only then.
# test/source_loaded.jl differentiates through the generators with Enzyme loaded from
# source.
@inline function vaTypeof(args::Vararg{Any, N}) where {N}
    return Tuple{
        (
            ntuple(Val(N)) do i
                Base.@_inline_meta
                Core.Typeof(args[i])
            end
        )...
    }
end

@inline function vaEltypeof(args::Vararg{Any, N}) where {N}
    return Tuple{
        (
            ntuple(Val(N)) do i
                Base.@_inline_meta
                eltype(Core.Typeof(args[i]))
            end
        )...
    }
end

@inline function vaEltypes(args::Type{Ty}) where {Ty <: Tuple}
    params = Ty.parameters::Core.SimpleVector
    return Tuple{
        (
            ntuple_val(Val(length(params))) do i
                Base.@_inline_meta
                eltype(params[i])
            end
        )...
    }
end

include("safe_logging.jl")
include("logic.jl")
include("analyses/type.jl")
include("typetree.jl")
include("gradientutils.jl")
include("utils.jl")
include("compiler.jl")

# The generator of `prevmethodinstance` (`methodinstance_generator`, src/utils.jl) looks a
# method up through `Compiler.primal_interp_world`, so the generated method comes after the
# compiler, in whose world its generator runs (see the note above `vaTypeof`). It still
# comes before `onehot_internal` (src/sugar.jl), whose generator calls it.
@eval function prevmethodinstance(mode, ft, tt)::Core.MethodInstance
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, methodinstance_generator))
end

include("internal_rules/core.jl")
include("internal_rules/inactive.jl")
include("internal_rules/linalg.jl")
include("internal_rules/ranges.jl")
include("internal_rules/sorting.jl")
include("internal_rules/array_storage.jl")
include("internal_rules/referring_storage.jl")
include("internal_rules/bigfloat.jl")
include("internal_rules/rand.jl")
include("internal_rules/math.jl")
include("internal_rules/complex.jl")
include("rules/provided_gradient.jl")
include("dogfood_repairs.jl")

import .Compiler: CompilationException
import .Compiler: derivative_report, DerivativeReport, ReportedDerivative, DerivativeFinding, DerivativeCallSite, call_chains

@inline function falses_from_args(N)
    return ntuple_val(Returns(false), Val(N))
end
@inline function trues_from_args(N)
    return ntuple_val(Returns(true), Val(N))
end

@inline function any_active(args::Vararg{Annotation, N}) where {N}
    return any(
        ntuple(Val(N)) do i
            Base.@_inline_meta
            arg = @inbounds args[i]
            if arg isa Active
                return true
            elseif arg isa MixedDuplicated
                return true
            elseif arg isa BatchMixedDuplicated
                return true
            else
                return false
            end
        end
    )
end

# The batch width fixed by an argument of type `T` (an annotation, or an annotation type
# passed as a value, whose `Core.Typeof` is `Type{A}`), or -1 if it fixes none.
@inline same_or_one_width(::Type) = -1
@inline same_or_one_width(::Type{<:BatchMixedDuplicated{<:Any, N}}) where {N} = N
@inline same_or_one_width(::Type{<:BatchDuplicatedFunc{<:Any, N}}) where {N} = N
@inline same_or_one_width(::Type{<:BatchDuplicated{<:Any, N}}) where {N} = N
@inline same_or_one_width(::Type{<:BatchDuplicatedNoNeed{<:Any, N}}) where {N} = N
@inline same_or_one_width(::Type{Type{A}}) where {A} = A isa DataType ? same_or_one_width(A) : -1

# The annotations Enzyme defines; `same_or_one_width` gives the width each of them fixes.
const SameOrOneEnzymeAnnotation = Union{
    Const, Active, Duplicated, DuplicatedNoNeed, MixedDuplicated, BatchDuplicated,
    BatchDuplicatedNoNeed, BatchDuplicatedFunc, BatchMixedDuplicated,
}

# Whether Enzyme alone defines the width a value of type `A` fixes: not when `A` is an
# annotation another package defines. That package may carry the width in a value and give
# it through its own `same_or_one_rec` method, as Reactant does for `StackedBatchDuplicated`
# (the size of the tangent's last dimension).
same_or_one_enzyme_width(::Type) = true
same_or_one_enzyme_width(::Type{<:Annotation}) = false
same_or_one_enzyme_width(::Type{<:SameOrOneEnzymeAnnotation}) = true

# Whether `same_or_one` can read the width an argument of type `T` fixes from `T` alone when
# it is generated: not for a type passed as a value of unknown identity (`DataType`,
# `UnionAll`, ...), and not for another package's annotation (or that annotation type passed
# as a value), since only the run-time fold calls that package's `same_or_one_rec` method.
# The generator runs in the world in which `same_or_one` was defined, so it would not see
# such a method, nor a method another package adds to this predicate.
same_or_one_known(::Type{T}) where {T} = same_or_one_enzyme_width(T)
same_or_one_known(::Type{<:Type}) = false
same_or_one_known(::Type{Type{A}}) where {A} = same_or_one_enzyme_width(A)

# Combines the width found so far with the next argument's (-1: none yet, -2: conflict).
@inline function same_or_one_helper(current, next)
    if next == -1 || current == next || current == -2
        return current
    elseif current == -1
        return next
    else
        return -2
    end
end

@inline function same_or_one_result(defaultVal, width)
    if width == -2
        error("Multiple distinct batch sizes")
    elseif width == -1
        return defaultVal
    else
        return width
    end
end

@inline same_or_one_rec(current) = current
@inline same_or_one_rec(current, arg, args...) =
    same_or_one_rec(same_or_one_helper(current, same_or_one_width(Core.Typeof(arg))), args...)

# The batch width shared by the arguments, or `defaultVal` if none is batched. It is read
# from the argument types when the method is generated: a recursion over the arguments
# stops inferring to a constant beyond about 33 of them on Julia 1.12, which would leave
# the width, and with it every thunk type, to run time. The arguments whose width the
# types do not give (`same_or_one_known`) are folded at run time, starting from the width
# the others fix.
@inline function same_or_one(defaultVal, args::Vararg{Any, N}) where {N}
    if @generated
        width = -1
        deferred = Expr[]
        for i in 1:(N::Int)
            if same_or_one_known(args[i])
                width = same_or_one_helper(width, same_or_one_width(args[i]))
            else
                push!(deferred, :(args[$i]))
            end
        end
        isempty(deferred) && return :(same_or_one_result(defaultVal, $width))
        return :(same_or_one_result(defaultVal, same_or_one_rec($width, $(deferred...))))
    else
        return same_or_one_result(defaultVal, same_or_one_rec(-1, args...))
    end
end


@inline function refn_seed(x::T) where {T}
    if T <: Complex
        return conj(x) / 2
    else
        return x
    end
end

@inline function imfn_seed(x::T) where {T}
    if T <: Complex
        return im * conj(x) / 2
    else
        return T(0)
    end
end

@inline function seed_complex_args(
        seen,
        seen2,
        args::Vararg{Annotation, Nargs},
    ) where {Nargs}
    return ntuple(Val(Nargs)) do i
        Base.@_inline_meta
        arg = args[i]
        if arg isa Const || arg isa Active
            arg
        elseif arg isa Duplicated || arg isa DuplicatedNoNeed
            RT = eltype(Core.Typeof(arg))
            BatchDuplicated(
                arg.val,
                (arg.dval, make_zero(RT, seen, arg.dval), make_zero(RT, seen2, arg.dval)),
            )
        else
            throw(
                ErrorException(
                    "Active Complex return does not yet support batching in combined reverse mode",
                ),
            )
        end
    end
end

@inline function fuse_complex_results(results, args::Vararg{Annotation, Nargs}) where {Nargs}
    return ntuple(Val(Nargs)) do i
        Base.@_inline_meta
        if args[i] isa Active
            Compiler.recursive_add(
                Compiler.recursive_add(results[1][i][1], results[1][i][2], refn_seed),
                results[1][i][3],
                imfn_seed,
            )
        else
            results[1][i]
        end
    end
end

"""
    autodiff(::ReverseMode, f, Activity, args::Annotation...)

Auto-differentiate function `f` at arguments `args` using reverse mode.

Limitations:

* `f` may only return a `Real` (of a built-in/primitive type) or `nothing`,
  not an array, struct, `BigFloat`, etc. To handle vector-valued return
  types, use a mutating `f!` that returns `nothing` and stores it's return
  value in one of the arguments, which must be wrapped in a
  [`Duplicated`](@ref).

`args` may be numbers, arrays, structs of numbers, structs of arrays and so
on. Enzyme will only differentiate in respect to arguments that are wrapped
in an [`Active`](@ref) (for arguments whose derivative result must be returned
rather than mutated in place, such as primitive types and structs thereof)
or [`Duplicated`](@ref) (for mutable arguments like arrays, `Ref`s and structs
thereof).

`Activity` is the Activity of the return value, it may be `Const` or `Active`.

Example:

```jldoctest
a = 4.2
b = [2.2, 3.3]; ∂f_∂b = zero(b)
c = 55; d = 9

f(a, b, c, d) = a * √(b[1]^2 + b[2]^2) + c^2 * d^2
∂f_∂a, _, _, ∂f_∂d = autodiff(Reverse, f, Active, Active(a), Duplicated(b, ∂f_∂b), Const(c), Active(d))[1]

# output

(3.966106403010388, nothing, nothing, 54450.0)
```

here, `autodiff` returns a tuple
``(\\partial f/\\partial a, \\partial f/\\partial d)``,
while ``\\partial f/\\partial b`` will be *added to* `∂f_∂b` (but not returned).
`c` will be treated as `Const(c)`.

One can also request the original returned value of the computation.

Example:

```jldoctest
Enzyme.autodiff(ReverseWithPrimal, x->x*x, Active(3.0))

# output

((6.0,), 9.0)
```

!!! note

    Enzyme gradients with respect to integer values are zero.
    [`Active`](@ref) will automatically convert plain integers to floating
    point values, but cannot do so for integer values in tuples and structs.
"""
@inline function autodiff(
        mode::ReverseMode{ReturnPrimal, RuntimeActivity, StrongZero, RABI, Holomorphic, ErrIfFuncWritten, AtomicAdd},
        f::FA,
        ::Type{A0},
        args::Vararg{Annotation, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A0 <: Annotation,
        ReturnPrimal,
        RuntimeActivity,
        StrongZero,
        RABI <: ABI,
        Holomorphic,
        Nargs,
        ErrIfFuncWritten,
    }
    tt′ = vaTypeof(args...)
    width = same_or_one(1, args...)
    if width == 0
        throw(ErrorException("Cannot differentiate with a batch size of 0"))
    end

    ModifiedBetweenT = falses_from_args(Nargs + 1)
    ModifiedBetween = Val(ModifiedBetweenT)

    tt = vaEltypeof(args...)

    FTy = Core.Typeof(f.val)

    rt, A = if A0 isa UnionAll
        rt0 = Compiler.primal_return_type(Reverse, FTy, tt)
        rt0, A0{rt0}
    else
        eltype(A0), A0
    end

    if A0 <: Active
        if (!allocatedinline(rt) || rt isa Union) && rt != Union{}
            forward, adjoint = autodiff_thunk(
                ReverseModeSplit{
                    ReturnPrimal,
                    #=ReturnShadow=# false,
                    RuntimeActivity,
                    StrongZero,
                    width,
                    ModifiedBetweenT,
                    RABI,
                    Holomorphic,
                    ErrIfFuncWritten,
                    #=ShadowInit=# true,
                    AtomicAdd,
                }(),
                FA,
                width == 1 ? Duplicated{rt} : BatchDuplicated{rt, width},
                (tt′).parameters...
            )
            res = splatcall(forward, (f,), args)
            tape = res[1]
            if ReturnPrimal
                return (splatcall(adjoint, (f,), args, (tape,))[1], res[2])
            else
                return splatcall(adjoint, (f,), args, (tape,))
            end
        end
    elseif A0 <: Duplicated ||
            A0 <: DuplicatedNoNeed ||
            A0 <: BatchDuplicated ||
            A0 <: BatchDuplicatedNoNeed ||
            A0 <: BatchDuplicatedFunc
        throw(ErrorException("Duplicated Returns not yet handled"))
    end

    opt_mi = if RABI <: NonGenABI
        my_methodinstance(Reverse, eltype(FA), tt)
    else
        Val(0)
    end

    if (A0 <: Active && rt <: Complex) && rt != Union{}
        if Holomorphic
            seen = IdDict()
            seen2 = IdDict()

            f = if f isa Const || f isa Active
                f
            elseif f isa Duplicated || f isa DuplicatedNoNeed
                BatchDuplicated(
                    f.val,
                    (
                        f.dval,
                        make_zero(typeof(f), seen, f.dval),
                        make_zero(typeof(f), seen2, f.dval),
                    ),
                )
            else
                throw(
                    ErrorException(
                        "Active Complex return does not yet support batching in combined reverse mode",
                    ),
                )
            end

            width = same_or_one(3, args...)
            args = splatcall(seed_complex_args, (seen, seen2), args)
            tt′ = vaTypeof(args...)

            thunk = Enzyme.Compiler.thunk(
                opt_mi,
                typeof(f),
                A,
                tt′,
                Val(API.DEM_ReverseModeCombined),
                Val(width),
                ModifiedBetween,
                Val(ReturnPrimal),
                Val(false),
                RABI,
                Val(ErrIfFuncWritten),
                Val(RuntimeActivity),
                Val(StrongZero),
                Val(AtomicAdd)
            ) #=ShadowInit=#

            results = splatcall(thunk, (f,), args, ((rt(0), rt(1), rt(im)),))

            # compute the correct complex derivative in reverse mode by propagating the conjugate return values
            # then subtracting twice the imaginary component to get the correct result

            for (k, v) in seen
                Compiler.recursive_accumulate(k, v, Val(false), refn_seed)
            end
            for (k, v) in seen2
                Compiler.recursive_accumulate(k, v, Val(false), imfn_seed)
            end

            fused = splatcall(fuse_complex_results, (results,), args)

            return (fused, results[2:end]...)
        end

        throw(
            ErrorException(
                "Reverse-mode Active Complex return is ambiguous and requires more information to specify the desired result. See https://enzyme.mit.edu/julia/stable/faq/#Complex-numbers for more details.",
            ),
        )
    end

    thunk = if Compiler.const_args_disjoint_candidate(FA, tt′, Val(RuntimeActivity), RABI) &&
            !within_autodiff() && Compiler.try_disjoint_derivative(f, args)
        # A derivative that may take a later write of differentiable data not to overwrite
        # memory read through a `Const` argument, right when that memory is not reachable from
        # another argument (repair `const_origin_writes`, see `Compiler.const_args_disjoint`).
        disjoint = Enzyme.Compiler.thunk(
            opt_mi,
            FA,
            A,
            tt′,
            Val(API.DEM_ReverseModeCombined),
            Val(width),
            ModifiedBetween,
            Val(ReturnPrimal),
            Val(false),
            RABI,
            Val(ErrIfFuncWritten),
            Val(RuntimeActivity),
            Val(StrongZero),
            Val(AtomicAdd),
            Val(true)
        ) #=ShadowInit=#
        if !Compiler.disjoint_derivative_applies(Ptr{Cvoid}(disjoint.adjoint), f, args)
            Enzyme.Compiler.thunk(
                opt_mi,
                FA,
                A,
                tt′,
                Val(API.DEM_ReverseModeCombined),
                Val(width),
                ModifiedBetween,
                Val(ReturnPrimal),
                Val(false),
                RABI,
                Val(ErrIfFuncWritten),
                Val(RuntimeActivity),
                Val(StrongZero),
                Val(AtomicAdd),
                Val(false)
            ) #=ShadowInit=#
        else
            disjoint
        end
    else
        Enzyme.Compiler.thunk(
            opt_mi,
            FA,
            A,
            tt′,
            Val(API.DEM_ReverseModeCombined),
            Val(width),
            ModifiedBetween,
            Val(ReturnPrimal),
            Val(false),
            RABI,
            Val(ErrIfFuncWritten),
            Val(RuntimeActivity),
            Val(StrongZero),
            Val(AtomicAdd)
        ) #=ShadowInit=#
    end

    if A0 <: Active
        return splatcall(thunk, (f,), args, (Compiler.default_adjoint(rt, Val(width)),))
    end
    return splatcall(thunk, (f,), args)
end

"""
    autodiff(mode::Mode, f, ::Type{A}, args::Annotation...)

Like [`autodiff`](@ref) but will try to extend f to an annotation, if needed.
"""
@inline function autodiff(
        mode::CMode,
        f::F,
        args::Vararg{Annotation, Nargs},
    ) where {F, CMode <: Mode, Nargs}
    return splatcall(autodiff, (EnzymeCore.set_err_if_func_written(mode), Const(f)), args)
end
@inline function autodiff(
        mode::CMode,
        f::F,
        ::Type{RT},
        args::Vararg{Annotation, Nargs},
    ) where {F, RT <: Annotation, CMode <: Mode, Nargs}
    return splatcall(autodiff, (EnzymeCore.set_err_if_func_written(mode), Const(f)), RT, args)
end

"""
    autodiff(mode::Mode, f, args...)

Like [`autodiff`](@ref) but will try to guess the activity of the return value.
"""
@inline function autodiff(
        mode::CMode,
        f::FA,
        args::Vararg{Annotation, Nargs},
    ) where {FA <: Annotation, CMode <: Mode, Nargs}
    tt = vaEltypeof(args...)
    rt = Compiler.primal_return_type(
        mode isa ForwardMode ? Forward : Reverse,
        eltype(FA),
        tt,
    )
    A = guess_activity(rt, mode)
    return splatcall(autodiff, (mode, f), A, args)
end

"""
    autodiff(::ForwardMode, f, Activity, args::Annotation...)

Auto-differentiate function `f` at arguments `args` using forward mode.

`args` may be numbers, arrays, structs of numbers, structs of arrays and so
on. Enzyme will only differentiate in respect to arguments that are wrapped
in a [`Duplicated`](@ref) or similar argument. Unlike reverse mode in
[`autodiff`](@ref), [`Active`](@ref) arguments are not allowed here, since
all derivative results of immutable objects will be returned and should
instead use [`Duplicated`](@ref) or variants like [`DuplicatedNoNeed`](@ref).

`Activity` is the Activity of the return value, it may be:
* `Const` if the return is not to be differentiated with respect to
* `Duplicated`, if the return is being differentiated with respect to
* `BatchDuplicated`, like `Duplicated`, but computing multiple derivatives
  at once. All batch sizes must be the same for all arguments.

Example returning both original return and derivative:

```jldoctest
f(x) = x*x
res, ∂f_∂x = autodiff(ForwardWithPrimal, f, Duplicated, Duplicated(3.14, 1.0))

# output

(6.28, 9.8596)
```

Example returning just the derivative:

```jldoctest
f(x) = x*x
∂f_∂x = autodiff(Forward, f, Duplicated, Duplicated(3.14, 1.0))

# output

(6.28,)
```
"""
@inline function autodiff(
        mode::ForwardMode{ReturnPrimal, RABI, ErrIfFuncWritten, RuntimeActivity, StrongZero},
        f::FA,
        ::Type{A},
        args::Vararg{Annotation, Nargs},
    ) where {
        FA <: Annotation,
        A <: Annotation,
    } where {ReturnPrimal, RABI <: ABI, Nargs, ErrIfFuncWritten, RuntimeActivity, StrongZero}
    if splatcall(any_active, args)
        throw(ErrorException("Active arguments not allowed in forward mode"))
    end
    tt′ = vaTypeof(args...)
    width = same_or_one(1, args...)
    if width == 0
        throw(ErrorException("Cannot differentiate with a batch size of 0"))
    end
    if A <: Active
        throw(ErrorException("Active Returns not allowed in forward mode"))
    end
    if A <: DuplicatedNoNeed || A <: BatchDuplicatedNoNeed
        throw(
            ErrorException(
                "`DuplicatedNoNeed` passed in as return activity for Forward Mode AD is no longer returning or avoiding the primal.\nPlease use autodiff(Forward, ...) or autodiff(ForwardWithPrimal, ...)",
            ),
        )
    end
    RT = if A <: Duplicated && width != 1
        if A isa UnionAll
            BatchDuplicated{T, width} where {T}
        else
            BatchDuplicated{eltype(A), width}
        end
    elseif A <: DuplicatedNoNeed && width != 1
        if A isa UnionAll
            BatchDuplicatedNoNeed{T, width} where {T}
        else
            BatchDuplicatedNoNeed{eltype(A), width}
        end
    else
        A
    end

    ModifiedBetween = Val(falses_from_args(Nargs + 1))

    tt = vaEltypeof(args...)

    opt_mi = if RABI <: NonGenABI
        my_methodinstance(Forward, eltype(FA), tt)
    else
        Val(0)
    end

    thunk = Enzyme.Compiler.thunk(
        opt_mi,
        FA,
        RT,
        tt′,
        Val(API.DEM_ForwardMode),
        Val(width), #=Mode=#
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(false),
        RABI,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero)
    ) #=ShadowInit=#
    return splatcall(thunk, (f,), args)
end

"""
    autodiff_deferred(::ReverseMode, f, Activity, args::Annotation...)

Same as [`autodiff`](@ref) but uses deferred compilation to support usage in GPU
code, as well as high-order differentiation.
"""
@inline function autodiff_deferred(
        mode::ReverseMode{ReturnPrimal, RuntimeActivity, StrongZero, RABI, Holomorphic, ErrIfFuncWritten, AtomicAdd},
        f::FA,
        ::Type{A},
        args::Vararg{Annotation, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A <: Annotation,
        ReturnPrimal,
        Nargs,
        RABI <: ABI,
        Holomorphic,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero,
    }
    tt′ = vaTypeof(args...)
    width = same_or_one(1, args...)
    if width == 0
        throw(ErrorException("Cannot differentiate with a batch size of 0"))
    end
    tt = vaEltypeof(args...)

    FTy = Core.Typeof(f.val)

    A2 = A

    if A isa UnionAll
        rt = Compiler.deferred_return_type(FTy, tt)
        A2 = A{rt}
        if rt == Union{}
            rt = Nothing
        end
    else
        @assert A isa DataType
        rt = eltype(A)
        if rt == Union{}
            throw(ErrorException("Return type inferred to be Union{}. Giving up."))
        end
    end


    ModifiedBetweenT = falses_from_args(Nargs + 1)
    ModifiedBetween = Val(ModifiedBetweenT)

    if A <: Active
        if (!allocatedinline(rt) || rt isa Union) && rt != Union{}
            rs = ReverseModeSplit{
                ReturnPrimal,
                #=ReturnShadow=# false,
                RuntimeActivity,
                StrongZero,
                width,
                ModifiedBetweenT,
                RABI,
                Holomorphic,
                ErrIfFuncWritten,
                #=ShadowInit=# true,
                AtomicAdd,
            }()
            rt_annotation = width == 1 ? Duplicated{rt} : BatchDuplicated{rt, width}
            TapeType = tape_type(
                rs, FA, rt_annotation,
                (tt′).parameters...
            )
            forward, adjoint = autodiff_deferred_thunk(
                rs,
                TapeType,
                FA,
                rt_annotation,
                (tt′).parameters...
            )
            res = splatcall(forward, (f,), args)
            tape = res[1]
            if ReturnPrimal
                return (splatcall(adjoint, (f,), args, (tape,))[1], res[2])
            else
                return splatcall(adjoint, (f,), args, (tape,))
            end
        end
    elseif A <: Duplicated ||
            A <: DuplicatedNoNeed ||
            A <: BatchDuplicated ||
            A <: BatchDuplicatedNoNeed ||
            A <: BatchDuplicatedFunc
        throw(ErrorException("Duplicated Returns not yet handled"))
    end

    if (A <: Active && rt <: Complex) && rt != Union{}
        if Holomorphic
            throw(
                ErrorException(
                    "Reverse-mode Active Holomorphic is not yet implemented in deferred codegen",
                ),
            )
        end

        throw(
            ErrorException(
                "Reverse-mode Active Complex return is ambiguous and requires more information to specify the desired result. See https://enzyme.mit.edu/julia/stable/faq/#Complex-numbers for more details.",
            ),
        )
    end

    adjoint_ptr = Compiler.deferred_codegen(
        FA,
        A2,
        tt′,
        Val(API.DEM_ReverseModeCombined),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(false),
        UnknownTapeType,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(AtomicAdd)
    ) #=ShadowInit=#

    thunk =
        Compiler.CombinedAdjointThunk{Ptr{Cvoid}, FA, A2, tt′, width, ReturnPrimal}(adjoint_ptr)
    if A <: Active
        return splatcall(thunk, (f,), args, (Compiler.default_adjoint(rt, Val(width)),))
    elseif A <: Duplicated ||
            A <: DuplicatedNoNeed ||
            A <: BatchDuplicated ||
            A <: BatchDuplicatedNoNeed
        throw(ErrorException("Duplicated Returns not yet handled"))
    end
    return splatcall(thunk, (f,), args)
end

"""
    autodiff_deferred(::ForwardMode, f, Activity, args::Annotation...)

Same as `autodiff(::ForwardMode, f, Activity, args...)` but uses deferred compilation to support usage in GPU
code, as well as high-order differentiation.
"""
@inline function autodiff_deferred(
        mode::ForwardMode{ReturnPrimal, RABI, ErrIfFuncWritten, RuntimeActivity, StrongZero},
        f::FA,
        ::Type{A},
        args::Vararg{Annotation, Nargs},
    ) where {
        ReturnPrimal,
        FA <: Annotation,
        A <: Annotation,
        Nargs,
        RABI <: ABI,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero,
    }
    if splatcall(any_active, args)
        throw(ErrorException("Active arguments not allowed in forward mode"))
    end
    tt′ = vaTypeof(args...)
    width = same_or_one(1, args...)
    if width == 0
        throw(ErrorException("Cannot differentiate with a batch size of 0"))
    end
    if A <: DuplicatedNoNeed || A <: BatchDuplicatedNoNeed
        throw(
            ErrorException(
                "Return activity `DuplicatedNoNeed` is no longer now returning or avoiding the primal is passed in for Forward Mode AD.\nPlease use autodiff(Forward, ...) or autodiff(ForwardWithPrimal, ...)",
            ),
        )
    end
    RT = if A <: Duplicated && width != 1
        if A isa UnionAll
            BatchDuplicated{T, width} where {T}
        else
            BatchDuplicated{eltype(A), width}
        end
    elseif A <: DuplicatedNoNeed && width != 1
        if A isa UnionAll
            BatchDuplicatedNoNeed{T, width} where {T}
        else
            BatchDuplicatedNoNeed{eltype(A), width}
        end
    else
        A
    end
    tt = vaEltypeof(args...)

    FT = Core.Typeof(f.val)

    if RT isa UnionAll
        rt = Compiler.deferred_return_type(FT, tt)
        if rt == Union{}
            rt = Nothing
        end
        rt = RT{rt}
    else
        @assert RT isa DataType
        rt = RT
    end

    if eltype(rt) == Union{}
        error("Return type inferred to be Union{}. Giving up.")
    end

    if RT <: Active
        throw(ErrorException("Active Returns not allowed in forward mode"))
    end

    ModifiedBetween = Val(falses_from_args(Nargs + 1))

    adjoint_ptr = Compiler.deferred_codegen(
        Core.Typeof(f),
        rt,
        tt′,
        Val(API.DEM_ForwardMode),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(false),
        UnknownTapeType,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero)
    ) #=ShadowInit=#
    thunk = Compiler.ForwardModeThunk{Ptr{Cvoid}, FA, rt, tt′, width, ReturnPrimal}(adjoint_ptr)
    return splatcall(thunk, (f,), args)
end

"""
    autodiff_thunk(::ReverseModeSplit, ftype, Activity, argtypes::Type{<:Annotation}...)

Provide the split forward and reverse pass functions for annotated function type
`ftype` when called with args of type `argtypes` when using reverse mode.

`Activity` is the Activity of the return value, it may be `Const`, `Active`,
or `Duplicated` (or its variants `DuplicatedNoNeed`, `BatchDuplicated`, and
`BatchDuplicatedNoNeed`).

The forward function will return a tape, the primal (or `nothing` if not requested),
and the shadow (or `nothing` if not a `Duplicated` variant), and tapes the corresponding
type arguments provided.

The reverse function will return the derivative of `Active` arguments, updating the `Duplicated`
arguments in place. The same arguments to the forward pass should be provided, followed by
the adjoint of the return (if the return is active), and finally the tape from the forward pass.

Example:

```jldoctest

A = [2.2]; ∂A = zero(A)
v = 3.3

function f(A, v)
    res = A[1] * v
    A[1] = 0
    res
end

forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(A)}, Active{typeof(v)})

tape, result, shadow_result  = forward(Const(f), Duplicated(A, ∂A), Active(v))
_, ∂v = reverse(Const(f), Duplicated(A, ∂A), Active(v), 1.0, tape)[1]

result, ∂v, ∂A

# output

(7.26, 2.2, [3.3])
```
"""
@inline function autodiff_thunk(
        mode::ReverseModeSplit{
            ReturnPrimal,
            ReturnShadow,
            RuntimeActivity,
            StrongZero,
            Width,
            ModifiedBetweenT,
            RABI,
            #=Holomorphic=# false,
            ErrIfFuncWritten,
            ShadowInit,
            AtomicAdd,
        },
        ::Type{FA},
        ::Type{A0},
        args::Vararg{Type{<:Annotation}, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A0 <: Annotation,
        ReturnPrimal,
        ReturnShadow,
        Width,
        ModifiedBetweenT,
        RABI <: ABI,
        Nargs,
        ErrIfFuncWritten,
        ShadowInit,
        RuntimeActivity,
        StrongZero,
    }
    width = if Width == 0
        w = same_or_one(1, args...)
        if w == 0
            throw(ErrorException("Cannot differentiate with a batch size of 0"))
        end
        w
    else
        Width
    end

    if ModifiedBetweenT === true
        ModifiedBetween = Val(trues_from_args(Nargs + 1))
    else
        ModifiedBetween = Val(ModifiedBetweenT)
    end

    tt = Tuple{map(eltype, args)...}

    A = if A0 isa UnionAll
        rt0 = Compiler.primal_return_type(Reverse, eltype(FA), tt)
        A0{rt0}
    else
        A0
    end

    tt′ = Tuple{args...}
    opt_mi = if RABI <: NonGenABI
        my_methodinstance(Reverse, eltype(FA), tt)
    else
        Val(0)
    end
    return Enzyme.Compiler.thunk(
        opt_mi,
        FA,
        A,
        tt′,
        Val(API.DEM_ReverseModeGradient),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(ShadowInit),
        RABI,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(AtomicAdd)
    ) #=ShadowInit=#
end

"""
    autodiff(::Function, ::Mode, args...)

Specialization of [`autodiff`](@ref) to handle do argument closures.
 
Example:

```jldoctest

autodiff(Reverse, Active(3.1)) do x
  return x*x
end

# output
((6.2,),)
```
"""
@inline function autodiff(
        f::Function,
        m::MMode,
        ::Type{A},
        args::Vararg{Annotation, Nargs},
    ) where {A <: Annotation, Nargs, MMode <: Mode}
    return splatcall(autodiff, (m, f), A, args)
end
@inline function autodiff(
        f::Function,
        m::MMode,
        args::Vararg{Annotation, Nargs},
    ) where {Nargs, MMode <: Mode}
    return splatcall(autodiff, (m, f), args)
end

"""
    autodiff_thunk(::ForwardMode, ftype, Activity, argtypes::Type{<:Annotation}...)

Provide the thunk forward mode function for annotated function type
`ftype` when called with args of type `argtypes`.

`Activity` is the Activity of the return value, it may be `Const` or `Duplicated`
(or its variants `DuplicatedNoNeed`, `BatchDuplicated`, and`BatchDuplicatedNoNeed`).

The forward function will return the shadow (or `nothing` if not a `Duplicated` variant)
and the primal (if requested).

Example returning both the return derivative and original return:

```jldoctest
a = 4.2
b = [2.2, 3.3]; ∂f_∂b = zero(b)
c = 55; d = 9

f(x) = x*x
forward = autodiff_thunk(ForwardWithPrimal, Const{typeof(f)}, Duplicated, Duplicated{Float64})
∂f_∂x, res = forward(Const(f), Duplicated(3.14, 1.0))

# output

(6.28, 9.8596)
```

Example returning just the derivative:

```jldoctest
a = 4.2
b = [2.2, 3.3]; ∂f_∂b = zero(b)
c = 55; d = 9

f(x) = x*x
forward = autodiff_thunk(Forward, Const{typeof(f)}, Duplicated, Duplicated{Float64})
∂f_∂x, = forward(Const(f), Duplicated(3.14, 1.0))

# output

(6.28,)
```
"""
@inline function autodiff_thunk(
        mode::ForwardMode{ReturnPrimal, RABI, ErrIfFuncWritten, RuntimeActivity, StrongZero},
        ::Type{FA},
        ::Type{A},
        args::Vararg{Type{<:Annotation}, Nargs},
    ) where {
        ReturnPrimal,
        FA <: Annotation,
        A <: Annotation,
        RABI <: ABI,
        Nargs,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero,
    }
    width = same_or_one(1, A, args...)
    if width == 0
        throw(ErrorException("Cannot differentiate with a batch size of 0"))
    end
    if A <: Active
        throw(ErrorException("Active Returns not allowed in forward mode"))
    end
    if A <: DuplicatedNoNeed || A <: BatchDuplicatedNoNeed
        throw(
            ErrorException(
                "Return activity `DuplicatedNoNeed` is no longer now returning or avoiding the primal is passed in for Forward Mode AD.\nPlease use autodiff(Forward, ...) or autodiff(ForwardWithPrimal, ...)",
            ),
        )
    end

    ModifiedBetween = Val(falses_from_args(Nargs + 1))

    tt = Tuple{map(eltype, args)...}

    tt′ = Tuple{args...}
    opt_mi = if RABI <: NonGenABI
        my_methodinstance(Forward, eltype(FA), tt)
    else
        Val(0)
    end
    return results = Enzyme.Compiler.thunk(
        opt_mi,
        FA,
        A,
        tt′,
        Val(API.DEM_ForwardMode),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(false),
        RABI === FFIABI ? Compiler.ForwardThunkABI : RABI,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero)
    ) #=ShadowInit=#
end

@inline function tape_type(
        mode::ReverseModeSplit{
            ReturnPrimal,
            ReturnShadow,
            RuntimeActivity,
            StrongZero,
            Width,
            ModifiedBetweenT,
            RABI,
            #=Holomorphic=# false,
            ErrIfFuncWritten,
            ShadowInit,
            AtomicAdd,
        },
        ::Type{FA},
        ::Type{A},
        args::Vararg{Type{<:Annotation}, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A <: Annotation,
        ReturnPrimal,
        ReturnShadow,
        Width,
        ModifiedBetweenT,
        RABI <: ABI,
        Nargs,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero,
        ShadowInit,
    }
    width = if Width == 0
        w = same_or_one(1, args...)
        if w == 0
            throw(ErrorException("Cannot differentiate with a batch size of 0"))
        end
        w
    else
        Width
    end

    if ModifiedBetweenT === true
        ModifiedBetween = Val(trues_from_args(Nargs + 1))
    else
        ModifiedBetween = Val(ModifiedBetweenT)
    end

    TT = Tuple{args...}

    primal_tt = Tuple{map(eltype, args)...}
    opt_mi = if RABI <: NonGenABI
        my_methodinstance(Forward, eltype(FA), primal_tt)
    else
        Val(0)
    end
    nondef = Enzyme.Compiler.thunk(
        opt_mi,
        FA,
        A,
        TT,
        Val(API.DEM_ReverseModeGradient),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(ShadowInit),
        RABI,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(AtomicAdd)
    )
    if nondef[1] isa Enzyme.Compiler.PrimalErrorThunk
        return Nothing
    else
        TapeType = EnzymeRules.tape_type(nondef[1])
        return TapeType
    end
end

const tape_cache = Dict{UInt, Type}()

const tape_cache_lock = ReentrantLock()

import .Compiler: remove_innerty, UnknownTapeType

@inline function tape_type(
        parent_job::Union{GPUCompiler.CompilerJob, Nothing},
        mode::ReverseModeSplit{
            ReturnPrimal,
            ReturnShadow,
            RuntimeActivity,
            StrongZero,
            Width,
            ModifiedBetweenT,
            RABI,
            #=Holomorphic=# false,
            #=ErrIfFuncWritten=# false,
            #=ShadowInit=# false,
            AtomicAdd,
        },
        ::Type{FA},
        ::Type{A},
        args::Vararg{Type{<:Annotation}, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A <: Annotation,
        ReturnPrimal,
        ReturnShadow,
        Width,
        ModifiedBetweenT,
        RABI <: ABI,
        Nargs,
        RuntimeActivity,
        StrongZero,
    }
    width = if Width == 0
        w = same_or_one(1, args...)
        if w == 0
            throw(ErrorException("Cannot differentiate with a batch size of 0"))
        end
        w
    else
        Width
    end

    if ModifiedBetweenT === true
        ModifiedBetween = trues_from_args(1 + length(args))
    else
        ModifiedBetween = ModifiedBetweenT
    end

    @assert ReturnShadow
    TT = Tuple{args...}

    primal_tt = Tuple{map(eltype, args)...}

    mi = my_methodinstance(parent_job === nothing ? Reverse : GPUCompiler.get_interpreter(parent_job), eltype(FA), primal_tt)

    target = Compiler.EnzymeTarget()
    params = Compiler.EnzymeCompilerParams(
        Tuple{FA, TT.parameters...},
        API.DEM_ReverseModeGradient,
        width,
        Compiler.remove_innerty(A),
        true,
        false,
        ModifiedBetweenT, #=abiwrap=#
        ReturnPrimal,
        false,
        Compiler.UnknownTapeType,
        RABI,
        false, #=errifwritte=#
        RuntimeActivity,
        StrongZero,
        AtomicAdd
    )

    if parent_job !== nothing
        target = GPUCompiler.nest_target(target, parent_job.config.target)
        params = GPUCompiler.nest_params(params, parent_job.config.params)
    end

    # With a parent job, the tape belongs to a derivative that the parent compiles as a deferred job
    # (`autodiff_deferred_thunk` in a kernel), i.e. not top-level: no target libraries are linked
    # before differentiation (on CUDA, libdevice's `__nv_*` bodies), so the tape type must come from
    # the same, non-top-level compilation.
    config = GPUCompiler.CompilerConfig(target, params; kernel = false, toplevel = parent_job === nothing)
    job = GPUCompiler.CompilerJob(mi, config)


    key = hash(parent_job, hash(job))

    # NOTE: no use of lock(::Function)/@lock/get! to keep stack traces clean
    lock(tape_cache_lock)

    return try
        obj = get(tape_cache, key, nothing)
        # If the tape is not cached, compile it
        if obj === nothing
            Compiler.ensure_compiler_init!()
            ts_ctx = Compiler.JuliaContext()
            ctx = Compiler.context(ts_ctx)
            Compiler.activate(ctx)
            try
                # only the tape type is needed, so dispose of the module we own
                mod, meta = GPUCompiler.compile(:llvm, job)
                LLVM.dispose(mod)
                obj = meta.TapeType
                tape_cache[key] = obj
                obj
            finally
                Compiler.deactivate(ctx)
                Compiler.dispose(ts_ctx)
            end
        else
            obj
        end
    finally
        unlock(tape_cache_lock)
    end
end

"""
    autodiff_deferred_thunk(::ReverseModeSplit, TapeType::Type, ftype::Type{<:Annotation}, Activity::Type{<:Annotation}, argtypes::Type{<:Annotation}...)

Provide the split forward and reverse pass functions for annotated function type
`ftype` when called with args of type `argtypes` when using reverse mode.

`Activity` is the Activity of the return value, it may be `Const`, `Active`,
or `Duplicated` (or its variants `DuplicatedNoNeed`, `BatchDuplicated`, and
`BatchDuplicatedNoNeed`).

The forward function will return a tape, the primal (or `nothing` if not requested),
and the shadow (or `nothing` if not a `Duplicated` variant), and tapes the corresponding
type arguments provided.

The reverse function will return the derivative of `Active` arguments, updating the `Duplicated`
arguments in place. The same arguments to the forward pass should be provided, followed by
the adjoint of the return (if the return is active), and finally the tape from the forward pass.

Example:

```jldoctest

A = [2.2]; ∂A = zero(A)
v = 3.3

function f(A, v)
    res = A[1] * v
    A[1] = 0
    res
end

TapeType = tape_type(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(A)}, Active{typeof(v)})
forward, reverse = autodiff_deferred_thunk(ReverseSplitWithPrimal, TapeType, Const{typeof(f)}, Active{Float64}, Duplicated{typeof(A)}, Active{typeof(v)})

tape, result, shadow_result  = forward(Const(f), Duplicated(A, ∂A), Active(v))
_, ∂v = reverse(Const(f), Duplicated(A, ∂A), Active(v), 1.0, tape)[1]

result, ∂v, ∂A

# output

(7.26, 2.2, [3.3])
```
"""
@inline function autodiff_deferred_thunk(
        mode::ReverseModeSplit{
            ReturnPrimal,
            ReturnShadow,
            RuntimeActivity,
            StrongZero,
            Width,
            ModifiedBetweenT,
            RABI,
            #=Holomorphic=# false,
            ErrIfFuncWritten,
            ShadowInit,
            AtomicAdd,
        },
        tt::Type{TapeType},
        fa::Type{FA},
        a2::Type{A2},
        args::Vararg{Type{<:Annotation}, Nargs},
    ) where {
        AtomicAdd,
        FA <: Annotation,
        A2 <: Annotation,
        TapeType,
        ReturnPrimal,
        ReturnShadow,
        Width,
        ModifiedBetweenT,
        RABI <: ABI,
        Nargs,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero,
        ShadowInit,
    }
    @assert RABI == FFIABI
    width = if Width == 0
        w = same_or_one(1, args...)
        if w == 0
            throw(ErrorException("Cannot differentiate with a batch size of 0"))
        end
        w
    else
        Width
    end

    if ModifiedBetweenT === true
        ModifiedBetween = Val(trues_from_args(Nargs + 1))
    else
        ModifiedBetween = Val(ModifiedBetweenT)
    end

    TT = Tuple{args...}

    rt = if A2 isa UnionAll
        primal_tt = Tuple{map(eltype, args)...}
        rt0 = Compiler.primal_return_type(Reverse, eltype(FA), primal_tt)
        A2{rt0}
    else
        A2
    end

    primal_ptr = Compiler.deferred_codegen(
        FA,
        rt,
        TT,
        Val(API.DEM_ReverseModePrimal),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(ShadowInit),
        TapeType,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(AtomicAdd)
    ) #=ShadowInit=#
    adjoint_ptr = Compiler.deferred_codegen(
        FA,
        rt,
        TT,
        Val(API.DEM_ReverseModeGradient),
        Val(width),
        ModifiedBetween,
        Val(ReturnPrimal),
        Val(false),
        TapeType,
        Val(ErrIfFuncWritten),
        Val(RuntimeActivity),
        Val(StrongZero),
        Val(AtomicAdd)
    ) #=ShadowInit=#

    RT = if A2 <: Duplicated && width != 1
        if A2 isa UnionAll
            BatchDuplicated{T, width} where {T}
        else
            BatchDuplicated{eltype(A2), width}
        end
    elseif A2 <: DuplicatedNoNeed && width != 1
        if A2 isa UnionAll
            BatchDuplicatedNoNeed{T, width} where {T}
        else
            BatchDuplicatedNoNeed{eltype(A2), width}
        end
    elseif A2 <: MixedDuplicated && width != 1
        if A2 isa UnionAll
            BatchMixedDuplicated{T, width} where {T}
        else
            BatchMixedDuplicated{eltype(A2), width}
        end
    else
        A2
    end

    aug_thunk =
        Compiler.AugmentedForwardThunk{Ptr{Cvoid}, FA, rt, TT, width, ReturnPrimal, TapeType}(
        primal_ptr,
    )
    adj_thunk = Compiler.AdjointThunk{Ptr{Cvoid}, FA, rt, TT, width, TapeType}(adjoint_ptr)
    return aug_thunk, adj_thunk
end

include("sugar.jl")

function _import_frule end # defined in EnzymeChainRulesCoreExt extension

"""
    import_frule(::fn, tys...)

Automatically import a `ChainRulesCore.frule` as a custom forward mode `EnzymeRule`. When called in batch mode, this
will end up calling the primal multiple times, which may result in incorrect behavior if the function mutates,
and slow code, always. Importing the rule from `ChainRules` is also likely to be slower than writing your own rule,
and may also be slower than not having a rule at all.

Use with caution.

Example:

```julia
Enzyme.@import_frule(typeof(Base.sort), Any);

x=[1.0, 2.0, 0.0]; dx=[0.1, 0.2, 0.3]; ddx = [0.01, 0.02, 0.03];

Enzyme.autodiff(Forward, sort, Duplicated, BatchDuplicated(x, (dx,ddx)))
Enzyme.autodiff(Forward, sort, DuplicatedNoNeed, BatchDuplicated(x, (dx,ddx)))
Enzyme.autodiff(Forward, sort, DuplicatedNoNeed, BatchDuplicated(x, (dx,)))
Enzyme.autodiff(Forward, sort, Duplicated, BatchDuplicated(x, (dx,)))

# output

(var"1" = [0.0, 1.0, 2.0], var"2" = (var"1" = [0.3, 0.1, 0.2], var"2" = [0.03, 0.01, 0.02]))
(var"1" = (var"1" = [0.3, 0.1, 0.2], var"2" = [0.03, 0.01, 0.02]),)
(var"1" = [0.3, 0.1, 0.2],)
(var"1" = [0.0, 1.0, 2.0], var"2" = [0.3, 0.1, 0.2])

```
"""
macro import_frule(args...)
    return _import_frule(args...)
end

function _import_rrule end # defined in EnzymeChainRulesCoreExt extension

"""
    import_rrule(::fn, tys...)

Automatically import a `ChainRules.rrule` as a custom reverse mode `EnzymeRule`. When called in batch mode, this
will end up calling the primal multiple times which results in slower code. This macro assumes that the underlying
function to be imported is read-only, and returns a `Duplicated` or `Const` object. This macro also assumes that the
inputs permit a `.+=` operation and that the output has a valid `Enzyme.make_zero` function defined. It also assumes
that `overwritten(x)` accurately describes if there is any non-preserved data from forward to reverse, not just
the outermost data structure being overwritten as provided by the specification.

Finally, this macro falls back to almost always caching all of the inputs, even if it may not be needed for the
derivative computation.

As a result, this auto importer is also likely to be slower than writing your own rule, and may also be slower
than not having a rule at all.

Use with caution.

```julia
Enzyme.@import_rrule(typeof(Base.sort), Any);
```
"""
macro import_rrule(args...)
    return _import_rrule(args...)
end

include("late_generated.jl")
include("precompile.jl")

function __init__()
    has_codegen() && Compiler.JIT.prepare_entry_points!()
    Compiler.LOADED_WORLD[] = Base.get_world_counter()
    Compiler.freeze_compiler_for_session!()
    warn_libenzyme_mismatch()
    return nothing
end

end # module
