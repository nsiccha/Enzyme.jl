# Before Julia's integrated cache (1.11), Enzyme's interpreter keeps what it infers in caches
# of its own (`GLOBAL_FWD_CACHE`, `GLOBAL_REV_CACHE`), which nothing else guards. GPUCompiler
# infers under Julia's codegen lock there, so inference that Enzyme starts itself takes that
# lock too: derivatives can compile beside each other (see `cached_compilation`). The lock is
# recursive; the task may already hold it.
@inline function lock_enzyme_inference()
    @static if !Interpreter.HAS_INTEGRATED_CACHE
        ccall(:jl_typeinf_lock_begin, Cvoid, ())
    end
    return nothing
end

@inline function unlock_enzyme_inference()
    @static if !Interpreter.HAS_INTEGRATED_CACHE
        ccall(:jl_typeinf_lock_end, Cvoid, ())
    end
    return nothing
end

@static if Base.isfieldatomic(Core.CodeInstance, :max_world)
    code_instance_max_world(ci::Core.CodeInstance) = getfield(ci, :max_world, :acquire)
else
    code_instance_max_world(ci::Core.CodeInstance) = ci.max_world
end

# A callee may already have changed even though the lookup of mi still holds.
# Backedges cover future changes, but cannot invalidate an older world's wrapper
# retroactively. Without inferred code we only know it is valid in that world.
# The caller holds the inference lock.
function bound_by_inference!(interp::Core.Compiler.AbstractInterpreter, mi::Core.MethodInstance, max_world::Base.RefValue{UInt})
    ci = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
    bound = ci === nothing ? Interpreter.get_inference_world(interp) : Interpreter.uncapped_world(code_instance_max_world(ci))
    max_world[] = min(max_world[], bound)
    return nothing
end

function _return_type_impl(
        interp::Core.Compiler.AbstractInterpreter,
        mi::Core.MethodInstance,
        max_world::Union{Nothing, Base.RefValue{UInt}},
    )::Type
    lock_enzyme_inference()
    try
        rt = @static if VERSION < v"1.11.0"
            code = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
            if code isa Core.CodeInstance
                code.rettype
            else
                result = Core.Compiler.InferenceResult(mi, Core.Compiler.typeinf_lattice(interp))
                Core.Compiler.typeinf(interp, result, :global)
                Core.Compiler.is_inferred(result) ? Core.Compiler.widenconst(Core.Compiler.ignorelimited(result.result)) : Any
            end
        else
            # A dynamic call: other packages' methods can discard Julia's own inference, and with a
            # static call the functions of the compiler that ask for a return type.
            something(Base.inferencebarrier(Core.Compiler.typeinf_type)(interp, mi)::Union{Nothing, Type}, Any)
        end

        if max_world !== nothing && Interpreter.get_inference_world(interp) < Base.get_world_counter()
            bound_by_inference!(interp, mi, max_world)
        end
        return rt
    finally
        unlock_enzyme_inference()
    end
end

function return_type(
        interp::Core.Compiler.AbstractInterpreter,
        mi::Core.MethodInstance,
        max_world::Union{Nothing, Base.RefValue{UInt}} = nothing,
    )::Type
    return Enzyme._invoke_current_world(_return_type_impl, interp, mi, max_world)::Type
end

"""
    native_return_type(world, mi)::Type

What `mi` returns in the code that Julia compiles. Julia's inference runs in a world of its own,
as for `Core.Compiler.return_type`. In a later world, the methods of loaded packages have
invalidated its code, and compiling that again took 5 s on Julia 1.12 and 1.13.
"""
function native_return_type(world::UInt, mi::Core.MethodInstance)::Type
    args = Any[
        Core.Compiler.typeinf_type, Core.Compiler.NativeInterpreter(world),
        mi.def::Method, mi.specTypes, mi.sparam_vals,
    ]
    rt = ccall(:jl_call_in_typeinf_world, Any, (Ptr{Any}, Cint), args, length(args))
    return something(rt::Union{Nothing, Type}, Any)
end

function primal_interp_world(
        @nospecialize(::ReverseMode),
        world::UInt
    )
    mode = Enzyme.API.DEM_ReverseModeCombined

    CT = @static if VERSION >= v"1.11.0-DEV.1552"
        EnzymeCacheToken(
            (GPUCompiler.GLOBAL_METHOD_TABLE,),
            world,
            false,
            true,
            true
        )
    else
        Enzyme.Compiler.GLOBAL_REV_CACHE
    end

    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(CT, nothing, world, mode, true)
end

function primal_interp_world(
        @nospecialize(::ForwardMode),
        world::UInt
    )
    mode = Enzyme.API.DEM_ForwardMode

    CT = @static if VERSION >= v"1.11.0-DEV.1552"
        EnzymeCacheToken(
            (GPUCompiler.GLOBAL_METHOD_TABLE,),
            world,
            true,
            false,
            true
        )
    else
        Enzyme.Compiler.GLOBAL_FWD_CACHE
    end

    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(CT, nothing, world, mode, true)
end

@inline primal_interp_world(
    @nospecialize(::ReverseModeSplit),
    world::UInt
) = primal_interp_world(Reverse, world)

function primal_return_type_world(
        @nospecialize(mode::Mode),
        world::UInt,
        @nospecialize(TT::Type),
    )::Type
    lock_enzyme_inference()
    try
        return Enzyme._invoke_current_world(Core.Compiler._return_type, primal_interp_world(mode, world), TT)::Type
    finally
        unlock_enzyme_inference()
    end
end

function primal_return_type_world(
        @nospecialize(mode::Mode),
        world::UInt,
        mi::Core.MethodInstance,
        max_world::Union{Nothing, Base.RefValue{UInt}} = nothing,
    )
    interp = primal_interp_world(mode, world)
    return return_type(interp, mi, max_world)
end

primal_return_type_world(
    @nospecialize(mode::Mode),
    world::UInt,
    @nospecialize(FT::Type),
    @nospecialize(TT::Type),
) = primal_return_type_world(mode, world, Tuple{FT, TT.parameters...})

function primal_return_type end

# Deferred calls are inferred in the compiler of their caller, including its device
# method table. A generated host-side query cannot see that table: for example, CUDA
# array reads have throwing CPU stubs. Julia's return_type intrinsic uses the current
# interpreter and keeps the inferred type available to the deferred job and its thunk.
@inline function deferred_return_type(::Type{F}, ::Type{TT}) where {F, TT <: Tuple}
    return Core.Compiler.return_type(Tuple{F, TT.parameters...})
end

function primal_return_type_generator(world::UInt, source, self, @nospecialize(mode::Type), @nospecialize(ft::Type), @nospecialize(tt::Type))
    @nospecialize
    @assert Core.Compiler.isType(ft) && Core.Compiler.isType(tt)
    @assert mode <: Mode
    mode = mode()
    ft = ft.parameters[1]
    tt = tt.parameters[1]

    # validation
    ft <: Core.Builtin &&
        error("$(GPUCompiler.unsafe_function_from_type(ft)) is not a generic function")

    # look up the method
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))

    mi = my_methodinstance(mode, ft, tt, world, min_world, max_world)

    slotnames = Core.svec(Symbol("#self#"), :mode, :ft, :tt)
    stub = Core.GeneratedFunctionStub(
        identity,
        slotnames,
        Core.svec(),
    )
    mi === nothing && return missing_method_body(stub, world, source, ft, tt, min_world, max_world)

    result = primal_return_type_world(mode, world, mi, max_world)
    code = Any[Core.Compiler.ReturnNode(result)]
    # create an empty CodeInfo to return the result
    ci = create_fresh_codeinfo(primal_return_type, source, world, slotnames, code)
    ci.max_world = max_world[]

    ci.edges = Any[]
    # XXX: setting this edge does not give us proper method invalidation, see
    #      JuliaLang/julia#34962 which demonstrates we also need to "call" the kernel.
    #      invoking `code_llvm` also does the necessary codegen, as does calling the
    #      underlying C methods -- which GPUCompiler does, so everything Just Works.
    add_edge!(ci.edges, mi)

    return ci
end

# The generated wrapper `primal_return_type` is defined in src/late_generated.jl; see the note there.
