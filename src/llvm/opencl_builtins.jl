# Derivatives of the OpenCL built-ins.
#
# A backend that compiles to SPIR-V (the `CPU` backend of KernelAbstractions 0.10, OpenCL.jl,
# oneAPI.jl) turns Base's math functions into calls of OpenCL built-ins: `sin(::Float64)` calls
# `_Z3sind`, the C++ name of `sin(double)`. libEnzyme knows the derivatives of these functions
# by their C names (`sin`, `sinf`). Its pass `preserve-nvvm` gives the math functions of CUDA
# (`__nv_sin`), AMD (`__ocml_sin_f64`) and Metal (`air.sin.f32`) these names, but not those of
# OpenCL. `mark_opencl_builtins!` does it for them before Enzyme runs.
#
# A derivative can call another math function by its C name, which a kernel does not have: that
# of `tanh` calls `cosh`. `call_opencl_builtins!` replaces these calls after Enzyme ran. LLVM's
# intrinsics (`llvm.cos.f64`) stay, since LLVM compiles them to OpenCL's functions itself.

"""
    opencl_math

The OpenCL built-ins that libEnzyme can differentiate, by their parameters: `T` is the
floating-point type of the function and `i` a 32-bit integer. Each pair is the name of the
built-in and the C name of the same function.
"""
const opencl_math = (
    "T" => (
        "acos" => "acos", "acosh" => "acosh", "asin" => "asin", "asinh" => "asinh",
        "atan" => "atan", "atanh" => "atanh", "cbrt" => "cbrt", "ceil" => "ceil",
        "cos" => "cos", "cosh" => "cosh", "cospi" => "cospi", "exp" => "exp",
        "exp2" => "exp2", "exp10" => "exp10", "expm1" => "expm1", "fabs" => "fabs",
        "floor" => "floor", "log" => "log", "log2" => "log2", "log10" => "log10",
        "log1p" => "log1p", "rint" => "rint", "round" => "round", "rsqrt" => "rsqrt",
        "sin" => "sin", "sinh" => "sinh", "sinpi" => "sinpi", "sqrt" => "sqrt",
        "tan" => "tan", "tanh" => "tanh", "trunc" => "trunc",
    ),
    "TT" => (
        "atan2" => "atan2", "copysign" => "copysign", "fdim" => "fdim", "fmax" => "fmax",
        "fmin" => "fmin", "fmod" => "fmod", "hypot" => "hypot", "powr" => "pow",
        "pow" => "pow", "remainder" => "remainder",
    ),
    "TTT" => ("mad" => "fma", "fma" => "fma"),
    "Ti" => ("ldexp" => "ldexp", "pown" => "powi"),
)

# The Itanium C++ name of the built-in `name` for the floating-point type that C++ mangles as `T`.
mangle_opencl_builtin(name::String, parameters::String, T::String) =
    string("_Z", ncodeunits(name), name, replace(parameters, "T" => T))

"""
    opencl_math_names

The C name of each OpenCL built-in in [`opencl_math`](@ref), by its mangled name. libEnzyme has
no names of its own for `Float16` and differentiates `sinf` in the type of the call.
"""
const opencl_math_names = let names = Dict{String, String}()
    for (parameters, builtins) in opencl_math, (name, math) in builtins
        for (T, suffix) in (("d", ""), ("f", "f"), ("Dh", "f"))
            names[mangle_opencl_builtin(name, parameters, T)] = math * suffix
        end
    end
    names
end

"""
    opencl_builtins

The OpenCL built-in and its parameters for each C name, with and without the suffix `f`. Where
two built-ins have one C name, it is the last of them in [`opencl_math`](@ref).
"""
const opencl_builtins = let by_math = Dict{String, Tuple{String, String}}()
    for (parameters, builtins) in opencl_math, (name, math) in builtins
        by_math[math] = by_math[math * "f"] = (name, parameters)
    end
    by_math
end

is_opencl_target(@nospecialize(target)) = target isa GPUCompiler.SPIRVCompilerTarget

"""
    mark_opencl_builtins!(mod::LLVM.Module)

Tell Enzyme which math function each OpenCL built-in that `mod` calls computes, and that it only
computes a number. `sincos`, which stores the cosine at an address, becomes one call of `sin` and
one of `cos`.
"""
function mark_opencl_builtins!(mod::LLVM.Module)
    split_opencl_sincos!(mod)
    for f in mod.functions
        isempty(f.blocks) || continue
        math = get(opencl_math_names, f.name, nothing)
        math === nothing && continue
        attributes = f.function_attributes
        push!(attributes, StringAttribute("enzyme_math", math))
        push!(attributes, StringAttribute("enzyme_shouldrecompute"))
        for attribute in (:willreturn, :nosync, :nofree, :nounwind)
            push!(attributes, EnumAttribute(attribute))
        end
        f.memory_effects = LLVM.MemoryEffects(:none)
    end
    return nothing
end

function split_opencl_sincos!(mod::LLVM.Module)
    for f in collect(mod.functions)
        isempty(f.blocks) || continue
        m = match(r"^_Z6sincos(d|f|Dh)P(?:U3AS\d+)?V?\1$", f.name)
        m === nothing && continue
        T = String(m.captures[1]::AbstractString)
        for call in called_directly(f)
            x, address = call.arguments
            fnty = LLVM.FunctionType(x.value_type, [x.value_type])
            sin, _ = get_function!(mod, mangle_opencl_builtin("sin", "T", T), fnty)
            cos, _ = get_function!(mod, mangle_opencl_builtin("cos", "T", T), fnty)
            LLVM.@dispose B = IRBuilder() begin
                position!(B, LLVM.before(call))
                B.debug_location = call.debug_location
                store!(B, call!(B, fnty, cos, [x]), address)
                replace_uses!(call, call!(B, fnty, sin, [x]))
            end
            erase!(call)
        end
        isempty(f.uses) && erase!(f)
    end
    return nothing
end

# The calls of `f`, also through a cast of its address to another function type.
function called_directly(f::LLVM.Value, calls::Vector{LLVM.CallInst} = LLVM.CallInst[])
    for use in f.uses
        user = use.user
        if user isa LLVM.CallInst
            user.called_operand == f && push!(calls, user)
        elseif user isa LLVM.ConstantExpr
            called_directly(user, calls)
        end
    end
    return calls
end

function opencl_type_name(@nospecialize(T::LLVM.LLVMType))
    T == LLVM.DoubleType() && return "d"
    T == LLVM.FloatType() && return "f"
    T == LLVM.HalfType() && return "Dh"
    T == LLVM.Int32Type() && return "i"
    return "?"
end

"""
    call_opencl_builtins!(mod::LLVM.Module)

Replace each call of a math function by its C name (`cosh`, `coshf`), which Enzyme put into a
derivative, with a call of the OpenCL built-in for the types of the call.
"""
function call_opencl_builtins!(mod::LLVM.Module)
    for f in collect(mod.functions)
        isempty(f.blocks) || continue
        builtin = get(opencl_builtins, f.name, nothing)
        builtin === nothing && continue
        name, parameters = builtin
        for call in called_directly(f)
            fnty = call.called_type
            T = opencl_type_name(fnty.return_type)
            types = join(map(opencl_type_name, fnty.parameters))
            T in ("d", "f", "Dh") && types == replace(parameters, "T" => T) || continue
            target, _ = get_function!(mod, mangle_opencl_builtin(name, parameters, T), fnty)
            LLVM.@dispose B = IRBuilder() begin
                position!(B, LLVM.before(call))
                B.debug_location = call.debug_location
                replace_uses!(call, call!(B, fnty, target, collect(LLVM.Value, call.arguments)))
            end
            erase!(call)
        end
        isempty(f.uses) && erase!(f)
    end
    return nothing
end
