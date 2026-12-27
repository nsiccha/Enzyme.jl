# The code that builds and prints an error message is large: `string`, `print`, `show` of a type
# and what they call. It runs only if the error is raised, and has no derivative. Compiled into
# the module of a derivative, it went through all of Enzyme's and LLVM's passes and the JIT, for
# every derivative again.
#
# A callee that never returns does not need its body there. What replaces the body boxes the
# arguments and calls the same method through `jl_invoke`. Julia then compiles the method once in a
# session, when the error is raised, or has it in a package image already. The callee gets the same
# mutable objects and equal copies of the immutable values, so it raises the same error, and
# writes what it writes before.

"""
    call_throwing_callees!(mod, job, meta, interp, enzyme_ctx)::Nothing

Replace the body of each callee in `mod` that never returns by a call of the same method through
`jl_invoke`, and erase the functions that only those bodies used. `mod` and `meta` are what
`emit_unresolved_llvm` returned for `job`.

These keep their body:

- the function of `job` itself,
- a callee that calls no other compiled function, which is about as small as its replacement,
- a callee that code in this module may call inside a `try`: what it wrote before the error is
  then read, and Enzyme has to see it,
- a callee that returns when it is not differentiated ([`within_autodiff`](@ref)),
- a callee with a custom rule, one from an overlay method table, and an opaque closure,
- every callee in code that runs without Julia's runtime, as on a GPU.
"""
function call_throwing_callees!(mod::LLVM.Module, @nospecialize(job::CompilerJob), meta, interp, enzyme_ctx::EnzymeContext)::Nothing
    GPUCompiler.uses_julia_runtime(job) || return nothing

    entry = (meta.entry::LLVM.Function).ref
    methods = Dict{LLVM.API.LLVMValueRef, Core.MethodInstance}()
    names = mod.functions
    for (mi, k) in meta.compiled
        name = GPUCompiler.safe_name(k.specfunc)
        haskey(names, name) || continue
        fn = names[name]
        isempty(fn.blocks) || (methods[fn.ref] = mi)
    end

    throwing = Set{LLVM.API.LLVMValueRef}()
    for (ref, mi) in methods
        ref == entry && continue
        is_throwing_method(LLVM.Function(ref), mi, interp, job.world) && push!(throwing, ref)
    end
    isempty(throwing) && return nothing

    used = Dict{LLVM.API.LLVMValueRef, Vector{LLVM.API.LLVMValueRef}}()
    for fn in names, user in functions_using(fn)
        push!(get!(Vector{LLVM.API.LLVMValueRef}, used, user), fn.ref)
    end
    for ref in collect(throwing)
        calls_compiled(ref, used, methods) || delete!(throwing, ref)
    end

    # What stays in the module, and what of it an exception handler may run.
    roots = LLVM.API.LLVMValueRef[]
    for fn in names
        isempty(fn.blocks) && continue
        internal = fn.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private)
        (fn.ref == entry || !(internal || haskey(methods, fn.ref))) && push!(roots, fn.ref)
    end
    kept = reached_functions(roots, used, throwing)
    handlers = LLVM.API.LLVMValueRef[]
    for ref in kept
        ref in throwing && continue
        enters_handler(ref, used) && push!(handlers, ref)
    end
    if !isempty(handlers)
        setdiff!(throwing, reached_functions(handlers, used, Set{LLVM.API.LLVMValueRef}()))
        kept = reached_functions(roots, used, throwing)
    end

    # Last, for as few as possible: Julia's own interpreter may not have inferred them yet.
    for ref in collect(throwing)
        ref in kept && !raises_natively(LLVM.Function(ref), methods[ref], job.world) && delete!(throwing, ref)
    end
    intersect!(throwing, kept)
    isempty(throwing) && return nothing
    kept = reached_functions(roots, used, throwing)

    unused = setdiff!(reached_functions(collect(throwing), used, Set{LLVM.API.LLVMValueRef}()), kept)
    for ref in throwing
        ref in kept && invoke_instead!(LLVM.Function(ref), methods[ref], enzyme_ctx)
    end
    erased = LLVM.Function[]
    for ref in unused
        fn = LLVM.Function(ref)
        isempty(fn.blocks) || push!(erased, fn)
    end
    for fn in erased
        LLVM.replace_uses!(fn, LLVM.UndefValue(LLVM.value_type(fn)))
    end
    for fn in erased
        LLVM.erase!(fn)
    end
    return nothing
end

# Whether `mi`, compiled to `fn`, is a method that never returns and that `jl_invoke` can call
# in its place.
function is_throwing_method(fn::LLVM.Function, mi::Core.MethodInstance, interp, world::UInt)::Bool
    method = mi.def
    method isa Method || return false
    # The derivative of a function, linked into this module to be differentiated again.
    haskey(fn.function_attributes, "enzymejl_mi") && return false
    return_type(interp, mi) === Union{} || return false
    isdefined(method, :external_mt) && return false
    is_opaque_closure_method(mi) && return false
    specTypes = Interpreter.simplify_kw(mi.specTypes)
    table = Core.Compiler.method_table(interp)
    cached_has_frule(specTypes, world, table) && return false
    cached_has_rrule(specTypes, world, table) && return false
    return takes_argument_array(fn) || passes_arguments_singly(fn, mi)
end

# Whether `fn` takes its arguments boxed, in an array, as `jl_invoke` does: `fn(f, args, nargs)`.
takes_argument_array(fn::LLVM.Function)::Bool = startswith(fn.name, "japi1") && length(fn.parameters) == 3

# Whether each argument of `mi` that is not a constant has parameters of `fn` of its own, as
# `boxed_argument!` expects.
function passes_arguments_singly(fn::LLVM.Function, mi::Core.MethodInstance)::Bool
    for prefix in ("japi1", "japi3", "jlcapi", "jfptr")
        startswith(fn.name, prefix) && return false
    end
    sig = mi.specTypes
    sig isa DataType || return false
    n = Int(has_gcstack_arg(fn))
    for T in sig.parameters
        T isa Type || return false
        kind = arg_kind(T)
        if kind === :ghost
            Core.Compiler.isconstType(T) || isdefined(T, :instance) || return false
        else
            n += 1
            kind === :byref && inline_roots_type(T) != 0 && (n += 1)
        end
    end
    return n == length(fn.parameters) && fn.function_type.return_type == LLVM.VoidType()
end

# `within_autodiff()` is `true` only in code that Enzyme compiles, so a method may raise an error
# there and return in the code that Julia compiles.
raises_natively(fn::LLVM.Function, mi::Core.MethodInstance, world::UInt)::Bool =
    return_type(Core.Compiler.NativeInterpreter(world), mi) === Union{}

function calls_compiled(
        ref::LLVM.API.LLVMValueRef,
        used::Dict{LLVM.API.LLVMValueRef, Vector{LLVM.API.LLVMValueRef}},
        methods::Dict{LLVM.API.LLVMValueRef, Core.MethodInstance},
    )::Bool
    for callee in get(used, ref, LLVM.API.LLVMValueRef[])
        callee != ref && haskey(methods, callee) && return true
    end
    return false
end

function enters_handler(ref::LLVM.API.LLVMValueRef, used::Dict{LLVM.API.LLVMValueRef, Vector{LLVM.API.LLVMValueRef}})::Bool
    for callee in get(used, ref, LLVM.API.LLVMValueRef[])
        is_exception_handler(LLVM.Function(callee)) && return true
    end
    return false
end

# The functions that `from` uses, directly or through others, `from` included. The bodies of
# `opaque` do not count.
function reached_functions(
        from::Vector{LLVM.API.LLVMValueRef},
        used::Dict{LLVM.API.LLVMValueRef, Vector{LLVM.API.LLVMValueRef}},
        opaque::Set{LLVM.API.LLVMValueRef},
    )::Set{LLVM.API.LLVMValueRef}
    reached = Set{LLVM.API.LLVMValueRef}(from)
    todo = copy(from)
    while !isempty(todo)
        ref = pop!(todo)
        ref in opaque && continue
        for callee in get(used, ref, LLVM.API.LLVMValueRef[])
            callee in reached && continue
            push!(reached, callee)
            push!(todo, callee)
        end
    end
    return reached
end

# Put a function in the place of `old` that calls `mi` through `jl_invoke`.
function invoke_instead!(old::LLVM.Function, mi::Core.MethodInstance, enzyme_ctx::EnzymeContext)::Nothing
    mod = LLVM.parent(old)
    name = old.name
    old.name = ""
    fn = LLVM.Function(mod, name, old.function_type)
    fn.linkage = old.linkage
    fn.callconv = old.callconv
    for attr in collect(old.function_attributes)
        push!(fn.function_attributes, attr)
    end
    for i in 1:length(old.parameters), attr in collect(old.parameter_attributes[i])
        push!(fn.parameter_attributes[i], attr)
    end
    # Inlined, the boxes and the call would be in the code that Enzyme differentiates.
    push!(fn.function_attributes, EnumAttribute(:noinline))
    push!(fn.function_attributes, EnumAttribute(:noreturn))
    push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
    push!(fn.function_attributes, StringAttribute("enzyme_ta_norecur"))

    LLVM.@dispose B = LLVM.IRBuilder() begin
        position!(B, LLVM.at_end(BasicBlock(fn, "entry")))
        reinsert_gcmarker!(fn, B)
        method = unsafe_to_llvm(B, mi; insert_name_if_not_exists = "throwing_callee", enzyme_ctx)
        if takes_argument_array(fn)
            invoke, invoke_ty = declare_invoke!(mod)
            call!(B, invoke_ty, invoke, LLVM.Value[fn.parameters[1], fn.parameters[2], fn.parameters[3], method])
        else
            args = LLVM.Value[method]
            i = 1 + Int(has_gcstack_arg(fn))
            for T in (mi.specTypes::DataType).parameters
                arg, i = boxed_argument!(B, fn, i, T, enzyme_ctx)
                push!(args, arg)
            end
            emit_invoke!(B, args)
        end
        unreachable!(B)
    end
    LLVM.replace_uses!(old, fn)
    LLVM.erase!(old)
    return nothing
end

# The argument of type `T` of `fn` as an object, and the index of the parameter after it. The
# argument starts at the parameter `i`, unless it is a constant, which has no parameter.
function boxed_argument!(B::LLVM.IRBuilder, fn::LLVM.Function, i::Int, @nospecialize(T::Type), enzyme_ctx::EnzymeContext)::Tuple{LLVM.Value, Int}
    kind = arg_kind(T)
    if kind === :ghost
        val = Core.Compiler.isconstType(T) ? T.parameters[1] : T.instance
        return unsafe_to_llvm(B, val; insert_name_if_not_exists = "throwing_callee_argument", enzyme_ctx), i
    end
    param = fn.parameters[i]
    kind === :boxed && return param, i + 1
    T === Bool && return emit_bool_box!(B, param), i + 1

    lty = convert(LLVMType, T)
    box = emit_allocobj!(B, T::DataType)
    data = addrspacecast!(B, box, LLVM.PointerType(LLVM.StructType(LLVMType[]), Derived))
    data = bitcast!(B, data, LLVM.PointerType(lty, Derived))
    # Julia aligns no field to more than this, whatever LLVM takes for its type.
    align = min(8, Int(Base.datatype_alignment(T)))
    if kind === :byval
        LLVM.alignment!(store!(B, param, data), align)
        return box, i + 1
    end
    param = bitcast!(B, param, LLVM.PointerType(lty, addrspace(param.value_type)))
    if inline_roots_type(T) != 0
        # The parameter after this one points to the references that the object holds.
        val = recombine_value_ptr!(B, lty, param, fn.parameters[i + 1])
        LLVM.alignment!(store!(B, val, data), align)
        return box, i + 2
    elseif any_jltypes(lty)
        val = load!(B, lty, param)
        LLVM.alignment!(val, align)
        LLVM.alignment!(store!(B, val, data), align)
    else
        LLVM.memcpy!(B, data, align, param, align, LLVM.ConstantInt(Int64(sizeof(T))))
    end
    return box, i + 1
end
