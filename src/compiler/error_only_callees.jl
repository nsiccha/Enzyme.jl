# The code that builds and prints an error message is large: `string`, `print`, `show` of a type
# and what they call. It runs only if the error is raised, and has no derivative. Compiled into
# the module of a derivative, it went through all of Enzyme's and LLVM's passes and the JIT, for
# every derivative again.
#
# A callee that runs only before an error does not need its body there. What replaces the body
# boxes the arguments and calls the same method through `jl_invoke`. Julia then compiles the method
# once in a session, when the error is raised, or has it in a package image already. The callee
# gets the same mutable objects and equal copies of the immutable values, so it raises the same
# error, and writes what it writes before.

const FunctionRef = LLVM.API.LLVMValueRef

"""
    invoke_error_only_callees!(mod, job, meta, interp, enzyme_ctx, tangents = false)::Nothing

Replace the body of each callee in `mod` that runs only before an error by a call of the same
method through `jl_invoke`, and erase the functions that only those bodies used. Such a callee
never returns, or is called only where the caller is certain to raise an error, such as `string`
in `throw(ArgumentError("got \$x"))`. Enzyme creates no derivative of either. `mod` and `meta` are
what `emit_unresolved_llvm` returned for `job`.

These keep their body:

- the function of `job` itself,
- a callee that calls no other compiled function, which is about as small as its replacement,
- a callee that code in this module may call inside a `try`: what it wrote before the error is
  then read, and Enzyme has to see it,
- with `tangents`, for a derivative in Forward, a callee with an argument in which it can change
  something that has a derivative: a `try` in another module may call this function,
- a callee that returns something else when it is not differentiated ([`within_autodiff`](@ref)),
- a callee with a custom rule, one from an overlay method table, and an opaque closure,
- every callee in code that runs without Julia's runtime, as on a GPU.
"""
function invoke_error_only_callees!(
        mod::LLVM.Module, @nospecialize(job::CompilerJob), meta, interp, enzyme_ctx::EnzymeContext, tangents::Bool = false,
    )::Nothing
    GPUCompiler.uses_julia_runtime(job) || return nothing

    entry = (meta.entry::LLVM.Function).ref
    search = ErrorOnlySearch(interp, job.world, tangents)
    names = mod.functions
    for (mi, k) in meta.compiled
        name = GPUCompiler.safe_name(k.specfunc)
        haskey(names, name) || continue
        fn = names[name]
        isempty(fn.blocks) || (search.methods[fn.ref] = mi)
    end
    for fn in names
        for user in functions_using(fn)
            push!(get!(Vector{FunctionRef}, search.used, user), fn.ref)
        end
    end
    for fn in names
        isempty(fn.blocks) && continue
        internal = fn.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private)
        (fn.ref == entry || !(internal || haskey(search.methods, fn.ref))) && push!(search.bodies, fn.ref)
    end

    # Process each retained body once. A later caller may need a body that an earlier caller
    # only used before an error. In that case put the callee on the worklist too.
    replaced = Set{FunctionRef}()
    handlers = FunctionRef[]
    todo = collect(search.bodies)
    while !isempty(todo)
        ref = pop!(todo)
        callees = get(search.used, ref, nothing)
        callees === nothing && continue
        if any(is_handler_ref, callees)
            push!(handlers, ref)
            continue
        end
        required = get(search.required, ref, nothing)
        for callee in callees
            callee in search.bodies && continue
            isempty(LLVM.Function(callee).blocks) && continue
            if callee in replaced
                (required !== nothing && callee in required) || continue
                delete!(replaced, callee)
            elseif runs_only_before_error(search, callee)
                push!(replaced, callee)
                continue
            end
            push!(search.bodies, callee)
            push!(todo, callee)
        end
    end
    # Every callee below a handler stays, even one shared with an uncaught error path.
    if !isempty(handlers)
        union!(search.bodies, reached_functions(handlers, search.used))
        setdiff!(replaced, search.bodies)
    end
    isempty(replaced) && return nothing

    unused = setdiff!(reached_functions(collect(replaced), search.used), search.bodies, replaced)
    # In the order of the module, not of the addresses in `replaced`, so that compiling the same
    # function again gives the same code.
    for fn in collect(names)
        fn.ref in replaced && invoke_instead!(fn, search.methods[fn.ref], method_return_type(search, fn.ref), enzyme_ctx)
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

# What `invoke_error_only_callees!` knows of a module: the method of each compiled function, the
# functions each function uses, the functions whose bodies stay and the blocks of them that end in
# an error, and the callees each new caller would need on a path that may return.
struct ErrorOnlySearch
    interp::Any
    world::UInt
    tangents::Bool
    methods::Dict{FunctionRef, Core.MethodInstance}
    used::Dict{FunctionRef, Vector{FunctionRef}}
    bodies::Set{FunctionRef}
    doomed::Dict{FunctionRef, Set{LLVM.BasicBlock}}
    required::Dict{FunctionRef, Set{FunctionRef}}
end
ErrorOnlySearch(@nospecialize(interp), world::UInt, tangents::Bool) = ErrorOnlySearch(
    interp, world, tangents, Dict{FunctionRef, Core.MethodInstance}(), Dict{FunctionRef, Vector{FunctionRef}}(), Set{FunctionRef}(),
    Dict{FunctionRef, Set{LLVM.BasicBlock}}(), Dict{FunctionRef, Set{FunctionRef}}(),
)

is_handler_ref(ref::FunctionRef) = is_exception_handler(LLVM.Function(ref))
method_return_type(search::ErrorOnlySearch, ref::FunctionRef)::Type = return_type(search.interp, search.methods[ref])

function runs_only_before_error(search::ErrorOnlySearch, ref::FunctionRef)::Bool
    haskey(search.methods, ref) || return false
    fn = LLVM.Function(ref)
    mi = search.methods[ref]
    method_return_type(search, ref) === Union{} || used_only_before_error(search, fn) || return false
    return is_invocable(search, fn, mi)
end

# Whether each use of `fn` in a body that stays is in a block that is certain to end in an error.
function used_only_before_error(search::ErrorOnlySearch, fn::LLVM.Function)::Bool
    for use in fn.uses
        user = use.user
        user isa LLVM.Instruction || return false
        block = LLVM.parent(user)
        caller = LLVM.parent(block)
        doomed = get(search.doomed, caller.ref, nothing)
        if doomed === nothing
            doomed = doomed_blocks(caller)
            search.doomed[caller.ref] = doomed
        end
        block in doomed && continue
        caller.ref in search.bodies && return false
        push!(get!(Set{FunctionRef}, search.required, caller.ref), fn.ref)
    end
    return true
end

# The blocks of `fn` from which every path ends in `unreachable`, as after a `throw`.
function doomed_blocks(fn::LLVM.Function)::Set{LLVM.BasicBlock}
    doomed = Set{LLVM.BasicBlock}()
    remaining = Dict{LLVM.BasicBlock, Int}()
    todo = LLVM.BasicBlock[]
    for bb in fn.blocks
        bb.terminator isa LLVM.UnreachableInst && push!(todo, bb)
    end
    while !isempty(todo)
        bb = pop!(todo)
        bb in doomed && continue
        push!(doomed, bb)
        for pred in bb.predecessors
            # Count edges, including repeated destinations of a switch. Checking all
            # successors again for every edge is quadratic in the number of cases.
            n = get(remaining, pred, 0)
            iszero(n) && (n = length(pred.terminator.successors))
            n -= 1
            remaining[pred] = n
            iszero(n) && push!(todo, pred)
        end
    end
    return doomed
end

# Whether `jl_invoke` can call the method `mi` in place of its body in `fn`, and that is worth it.
function is_invocable(search::ErrorOnlySearch, fn::LLVM.Function, mi::Core.MethodInstance)::Bool
    method = mi.def
    method isa Method || return false
    # The derivative of a function, linked into this module to be differentiated again.
    haskey(fn.function_attributes, "enzymejl_mi") && return false
    isdefined(method, :external_mt) && return false
    is_opaque_closure_method(mi) && return false
    calls_compiled(search, fn.ref) || return false
    takes_argument_array(fn) || passes_arguments_singly(fn, mi) || return false
    returns_object(fn) || fn.function_type.return_type == LLVM.VoidType() || return false
    specTypes = Interpreter.simplify_kw(mi.specTypes)
    table = Core.Compiler.method_table(search.interp)
    cached_has_frule(specTypes, search.world, table) && return false
    cached_has_rrule(specTypes, search.world, table) && return false
    # Enzyme makes no derivative of a function that an `inactive` rule names, such as those that print.
    search.tangents && can_change_derivatives(mi, search.world) && !cached_is_inactive(specTypes, search.world, table) && return false
    # `within_autodiff()` is `true` only in code that Enzyme compiles, so a method may raise an
    # error there and return in the code that Julia compiles.
    return native_return_type(search.world, mi) <: method_return_type(search, fn.ref)
end

function calls_compiled(search::ErrorOnlySearch, ref::FunctionRef)::Bool
    for callee in get(search.used, ref, FunctionRef[])
        callee != ref && haskey(search.methods, callee) && return true
    end
    return false
end

# Whether an argument of `mi` can lead to memory that has a derivative.
function can_change_derivatives(mi::Core.MethodInstance, world::UInt)::Bool
    sig = Base.unwrap_unionall(mi.specTypes)
    sig isa DataType || return true
    for T in sig.parameters
        T isa Type || return true
        isbitstype(T) || guaranteed_const_nongen(T, world) || return true
    end
    return false
end

returns_object(fn::LLVM.Function)::Bool =
    fn.function_type.return_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)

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
    return n == length(fn.parameters)
end

# The functions that `from` uses, directly or through others, `from` included.
function reached_functions(from::Vector{FunctionRef}, used::Dict{FunctionRef, Vector{FunctionRef}})::Set{FunctionRef}
    reached = Set{FunctionRef}(from)
    todo = copy(from)
    while !isempty(todo)
        for callee in get(used, pop!(todo), FunctionRef[])
            callee in reached && continue
            push!(reached, callee)
            push!(todo, callee)
        end
    end
    return reached
end

# Put a function in the place of `old` that calls `mi`, which returns an `RT`, through `jl_invoke`.
function invoke_instead!(old::LLVM.Function, mi::Core.MethodInstance, @nospecialize(RT::Type), enzyme_ctx::EnzymeContext)::Nothing
    mod = LLVM.parent(old)
    name = old.name
    old.name = ""
    fn = LLVM.Function(mod, name, old.function_type)
    fn.linkage = old.linkage
    fn.callconv = old.callconv
    for attr in collect(old.function_attributes)
        push!(fn.function_attributes, attr)
    end
    for attr in collect(old.return_attributes)
        push!(fn.return_attributes, attr)
    end
    for i in 1:length(old.parameters), attr in collect(old.parameter_attributes[i])
        push!(fn.parameter_attributes[i], attr)
    end
    # Inlined, the boxes and the call would be in the code that Enzyme differentiates.
    push!(fn.function_attributes, EnumAttribute(:noinline))
    push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
    push!(fn.function_attributes, StringAttribute("enzyme_ta_norecur"))

    LLVM.@dispose B = LLVM.IRBuilder() begin
        position!(B, LLVM.at_end(BasicBlock(fn, "entry")))
        reinsert_gcmarker!(fn, B)
        method = unsafe_to_llvm(B, mi; insert_name_if_not_exists = "error_only_callee", enzyme_ctx)
        if takes_argument_array(fn)
            invoke, invoke_ty = declare_invoke!(mod)
            result = call!(B, invoke_ty, invoke, LLVM.Value[fn.parameters[1], fn.parameters[2], fn.parameters[3], method])
        else
            args = LLVM.Value[method]
            i = 1 + Int(has_gcstack_arg(fn))
            for T in (mi.specTypes::DataType).parameters
                arg, i = boxed_argument!(B, fn, i, T, enzyme_ctx)
                push!(args, arg)
            end
            result = emit_invoke!(B, args)
        end
        # `jl_invoke` runs the method in the present world. A thunk that was kept while a function
        # that `mi` calls was redefined would take a result of another type for an `RT`.
        if RT === Union{}
            emit_typeassert!(B, result, RT, enzyme_ctx)
            unreachable!(B)
        elseif returns_object(fn)
            RT === Any || emit_typeassert!(B, result, RT, enzyme_ctx)
            ret!(B, result)
        else
            ret!(B)
        end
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
        return unsafe_to_llvm(B, val; insert_name_if_not_exists = "error_only_argument", enzyme_ctx), i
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
    param = bitcast!(B, param, LLVM.PointerType(lty, LLVM.addrspace(param.value_type)))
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
        LLVM.memcpy!(B, data, align, param, align, LLVM.ConstantInt(Int64(Core.sizeof(T))))
    end
    return box, i + 1
end
