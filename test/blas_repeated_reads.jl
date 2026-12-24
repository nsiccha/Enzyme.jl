using Enzyme, LinearAlgebra, Test

# A BLAS routine that reads an array before and after the function changes it.
#
# Before Julia 1.12 a `Ptr` is an integer in a `ccall`. libEnzyme declares a BLAS routine with
# pointer parameters and says that it only accesses memory through them. A call that still passes
# integers has no such parameter, so LLVM took it to read nothing: it merged the second call with
# the first, and both the value and the derivative were wrong without an error.
# `pass_declared_pointers!` (src/compiler/validation.jl) makes those calls pass pointers.

function brr_double!(x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return nothing
end
brr_dotted(x) = (s = dot(x, x); x .= 2 .* x; s + dot(x, x))
brr_loop(x) = (s = dot(x, x); brr_double!(x); s + dot(x, x))
brr_one_element(x) = (s = dot(x, x); x[2] = 3 * x[2]; s + dot(x, x))
function brr_own_copy(x)
    y = 1.0 .* x
    s = dot(y, y)
    brr_double!(y)
    return s + dot(y, y)
end
function brr_other(x)
    y = 2 .* x
    s = dot(x, y)
    y .= y .* x
    return s * dot(x, y)
end
brr_complex(x) = (s = BLAS.dotc(x, x); x .= 2 .* x; real(s + BLAS.dotc(x, x)))
brr_norm(x) = (s = BLAS.nrm2(x); brr_double!(x); s + BLAS.nrm2(x))
brr_sum(x) = (s = BLAS.asum(x); brr_double!(x); s + BLAS.asum(x))
# The routine in between writes the array itself.
brr_scal(x) = (s = dot(x, x); BLAS.scal!(2.0, x); s + dot(x, x))
function brr_axpy(x)
    y = 1.0 .* x
    s = dot(y, x)
    BLAS.axpy!(2.0, x, y)
    return s + dot(y, x)
end
brr_matrix(n) = [1.0 / (i + j) + (i == j) for i in 1:n, j in 1:n]
function brr_gemv(x)
    A = brr_matrix(length(x))
    y = 1.0 .* x
    s = dot(y, y)
    BLAS.gemv!('N', 1.5, A, x, 0.5, y)
    return s + dot(y, y)
end
# The same call twice, with another factor and another input.
function brr_gemv_twice(x)
    A = brr_matrix(length(x))
    y, z = zero(x), zero(x)
    BLAS.gemv!('N', x[1], A, x, 0.0, y)
    brr_double!(x)
    BLAS.gemv!('N', x[1], A, x, 0.0, z)
    return dot(y, z)
end
function brr_gemm(x)
    A = brr_matrix(length(x))
    B, C = x * x', zero(A)
    BLAS.gemm!('N', 'N', 1.0, A, B, 0.0, C)
    s = C[1, 2]
    B .= 2 .* B
    BLAS.gemm!('N', 'N', 1.0, A, B, 0.0, C)
    return s + C[1, 2]
end
# Always right: the array changes in each step of the loop.
function brr_each_step(x)
    s = zero(eltype(x))
    for _ in 1:3
        s += dot(x, x)
        brr_double!(x)
    end
    return s
end

const BRR_PROGRAMS = (
    brr_dotted, brr_loop, brr_one_element, brr_own_copy, brr_other, brr_norm, brr_sum, brr_scal,
    brr_axpy, brr_gemv, brr_gemv_twice, brr_gemm, brr_each_step,
)

function brr_differences(f, x0)
    h = 1.0e-6
    grad = similar(x0)
    for k in eachindex(x0)
        up, down = copy(x0), copy(x0)
        up[k] += h
        down[k] -= h
        grad[k] = (f(up) - f(down)) / 2h
    end
    return grad
end

@testset "Value and derivative: $f, $n elements" for f in BRR_PROGRAMS, n in (3, 40)
    x0 = [0.5 + 0.1 * i + 0.2 * (i % 3) for i in 1:n]
    value, grad = f(copy(x0)), brr_differences(f, x0)

    x, dx = copy(x0), zero(x0)
    _, primal = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dx))
    @test primal ≈ value
    # `axpy!` hands the addresses to a function that is not inlined, as integers. libEnzyme takes
    # that function not to change `y`, and Reverse uses the new values of `y` for the first `dot`.
    @test dx ≈ grad rtol = 1.0e-6 broken = (f === brr_axpy && VERSION < v"1.12-")

    x, dx = copy(x0), zero(x0)
    dx[2] = 1.0
    tangent, primal = autodiff(ForwardWithPrimal, Const(f), Duplicated(x, dx))
    @test primal ≈ value
    @test tangent ≈ grad[2] rtol = 1.0e-6
end

@testset "Other element types: $T" for T in (Float32, ComplexF64)
    f = T <: Complex ? brr_complex : brr_dotted
    x0 = T[1, 2, 1.5]
    x, dx = copy(x0), zero(x0)
    _, primal = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dx))
    @test primal ≈ 36.25
    @test dx ≈ 10 .* x0
end
