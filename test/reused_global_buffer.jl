using Enzyme, Test

# A function that keeps a buffer in a global and allocates it in its first call.
#
# The buffer is either new, and then has derivative storage, or it is what the global holds, which has none.
# Enzyme raises for such a mix. On Julia 1.10 it took the value that the global had while the derivative was
# compiled for the one it has when the derivative runs. With `nothing` there, it saw no mix: the first
# gradient was right, and every later one wrong without an error.

const RGBError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct RGBUnset
    a::Vector{Float64}
    RGBUnset() = new()
end
mutable struct RGBAny
    a::Any
end

const RGB_REF = Ref{Union{Nothing, Vector{Float64}}}(nothing)
const RGB_READ = Ref{Union{Nothing, Vector{Float64}}}(nothing)
const RGB_UNSET = RGBUnset()
const RGB_ANY = RGBAny(nothing)
const RGB_CONSTANTS = Ref{Vector{Float64}}([2.0, 3.0, 4.0])

function rgb_fill!(h, x)
    for i in eachindex(x)
        h[i] = 2 * x[i]
    end
    return nothing
end
function rgb_ref(x)
    if RGB_REF[] === nothing
        RGB_REF[] = zeros(length(x))
    end
    rgb_fill!(RGB_REF[]::Vector{Float64}, x)
    return x[1]
end
function rgb_read(x)
    if RGB_READ[] === nothing
        RGB_READ[] = zeros(length(x))
    end
    h = RGB_READ[]::Vector{Float64}
    rgb_fill!(h, x)
    return h[1] + x[1]
end
function rgb_unset(x)
    isdefined(RGB_UNSET, :a) || (RGB_UNSET.a = zeros(length(x)))
    rgb_fill!(RGB_UNSET.a, x)
    return x[1]
end
function rgb_any(x)
    if RGB_ANY.a === nothing
        RGB_ANY.a = zeros(length(x))
    end
    rgb_fill!(RGB_ANY.a::Vector{Float64}, x)
    return x[1]
end

function rgb_gradient(::Val{:reverse}, f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    return dx
end
function rgb_gradient(::Val{:forward}, f, x)
    grad = zero(x)
    for k in eachindex(x)
        dx = zero(x)
        dx[k] = 1.0
        grad[k] = only(autodiff(Forward, Const(f), Duplicated(x, dx)))
    end
    return grad
end

# The gradient, or `nothing` if Enzyme raised.
function rgb_try(mode, f, x)
    return try
        rgb_gradient(mode, f, x)
    catch e
        e isa RGBError || rethrow()
        nothing
    end
end

@testset "$f ($mode)" for (f, first_element) in ((rgb_ref, 1.0), (rgb_read, 3.0), (rgb_unset, 1.0), (rgb_any, 1.0)),
        mode in (:reverse, :forward)

    for call in 1:3
        grad = rgb_try(Val(mode), f, [1.0, 2.0, 3.0])
        @test grad === nothing || grad == [first_element, 0.0, 0.0]
    end
end

# Constant data in a global that is set before the derivative is compiled, and changed after that.
function rgb_constants(x)
    c = RGB_CONSTANTS[]
    s = 0.0
    for i in eachindex(x)
        s += c[i] * x[i]
    end
    return s
end

@testset "Constant data in a global ($mode)" for mode in (:reverse, :forward)
    RGB_CONSTANTS[] = [2.0, 3.0, 4.0]
    @test rgb_gradient(Val(mode), rgb_constants, [1.0, 2.0, 3.0]) == [2.0, 3.0, 4.0]
    RGB_CONSTANTS[] = [5.0, 6.0, 7.0]
    @test rgb_gradient(Val(mode), rgb_constants, [1.0, 2.0, 3.0]) == [5.0, 6.0, 7.0]
end
