using Enzyme, LinearAlgebra, Test

# BLAS rules with complex data (the c and z routines) that scale or clear an
# output's shadow.
#
# The rules of gemv, symv, spmv, gemm, symm, syrk and lacpy scale the shadow of
# their output by `beta` in Reverse mode, and the Forward rule of copy clears
# the destination's tangent when the source is constant. libEnzyme does both in
# one inlined helper, which writes zero for a zero scale instead of multiplying.
# That helper asserted a real element type, and a complex routine's element is
# the pair (re, im): the process aborted. Reverse mode reports complex routines
# as unsupported, but it still generates the rule after the report, so
# `BLAS.symv!` and `mul!` with a complex `Symmetric` matrix aborted where they
# used to raise `EnzymeNoDerivativeError`. Forward through a complex
# `BLAS.blascopy!` from a `Const` source aborted too. The routines that
# Enzyme.jl gives a fallback body (gemv, gemm, symm, syrk, hemv, copy) are
# differentiated through that body and never reach the rule.
#
# Each case below runs in its own child process, so an abort fails its own
# case and does not end the test run. A Reverse case must either match central
# differences in the real and imaginary parts of every input or raise
# `EnzymeNoDerivativeError`, whichever of the two it does today.

const CBO_CHILD = raw"""
using Enzyme, LinearAlgebra, Random
using LinearAlgebra: BLAS, LAPACK
using LinearAlgebra.BLAS: @blasfunc, libblastrampoline
BLAS.set_num_threads(1)

const CASE = ARGS[1]
const T = Dict("ComplexF64" => ComplexF64, "ComplexF32" => ComplexF32)[ARGS[2]]
const N = 4

for (fname, elty) in ((:zspmv_, :ComplexF64), (:cspmv_, :ComplexF32))
    @eval function cbo_spmv!(uplo, alpha::$elty, AP::Vector{$elty}, x::Vector{$elty}, beta::$elty, y::Vector{$elty})
        ccall(
            (@blasfunc($fname), libblastrampoline), Cvoid,
            (Ref{UInt8}, Ref{BLAS.BlasInt}, Ref{$elty}, Ptr{$elty}, Ptr{$elty}, Ref{BLAS.BlasInt}, Ref{$elty}, Ptr{$elty}, Ref{BLAS.BlasInt}, Clong),
            uplo, length(x), alpha, AP, x, 1, beta, y, 1, 1
        )
        return y
    end
end

# LAPACK.lacpy! exists from Julia 1.11 on, and Enzyme.jl has its own rule for
# it; the ccall reaches libEnzyme's rule on every version.
for (fname, elty) in ((:zlacpy_, :ComplexF64), (:clacpy_, :ComplexF32))
    @eval function cbo_lacpy!(B::Matrix{$elty}, A::Matrix{$elty}, uplo::Char)
        m, n = size(A)
        ccall(
            (@blasfunc($fname), LAPACK.liblapack), Cvoid,
            (Ref{UInt8}, Ref{BLAS.BlasInt}, Ref{BLAS.BlasInt}, Ptr{$elty}, Ref{BLAS.BlasInt}, Ptr{$elty}, Ref{BLAS.BlasInt}, Clong),
            uplo, m, n, A, max(1, stride(A, 2)), B, max(1, stride(B, 2)), 1
        )
        return B
    end
end

const alpha = T(0.7 - 0.3im)
const beta = T(0.4 + 0.2im)

# Each case: the sizes of its arguments, and the call, which writes the last one.
const CASES = Dict(
    "symv" => (((N, N), N, N), (A, x, y) -> BLAS.symv!('L', alpha, A, x, beta, y)),
    "symv_beta0" => (((N, N), N, N), (A, x, y) -> BLAS.symv!('L', alpha, A, x, zero(T), y)),
    "mul_symmetric" => (((N, N), N, N), (A, x, y) -> mul!(y, Symmetric(A, :L), x)),
    "mul_symmetric_matrix" => (((N, N), (N, N), (N, N)), (A, B, C) -> mul!(C, Symmetric(A, :L), B)),
    "mul_hermitian" => (((N, N), N, N), (A, x, y) -> mul!(y, Hermitian(A, :L), x)),
    "gemv" => (((N, N), N, N), (A, x, y) -> BLAS.gemv!('N', alpha, A, x, beta, y)),
    "spmv" => ((N * (N + 1) ÷ 2, N, N), (AP, x, y) -> cbo_spmv!('L', alpha, AP, x, beta, y)),
    "gemm" => (((N, N), (N, N), (N, N)), (A, B, C) -> BLAS.gemm!('N', 'N', alpha, A, B, beta, C)),
    "symm" => (((N, N), (N, N), (N, N)), (A, B, C) -> BLAS.symm!('L', 'L', alpha, A, B, beta, C)),
    "syrk" => (((N, N), (N, N)), (A, C) -> BLAS.syrk!('L', 'N', alpha, A, beta, C)),
    "lacpy_lower" => (((N, N), (N, N)), (A, B) -> cbo_lacpy!(B, A, 'L')),
    "lacpy_full" => (((N, N), (N, N)), (A, B) -> cbo_lacpy!(B, A, 'A')),
    "copy" => ((N, N), (x, y) -> BLAS.blascopy!(length(x), x, 1, y, 1)),
)

# The loss reads the output (the last argument) after the call.
function cbo_loss(f!::F, w, args...) where {F}
    f!(args...)
    out = args[end]
    s = zero(real(eltype(out)))
    @inbounds for i in eachindex(out)
        s += real(w[i] * out[i])
    end
    return s
end

function cbo_central(f!, w, inputs, k, i, h)
    plus = map(copy, inputs)
    minus = map(copy, inputs)
    plus[k][i] += h
    minus[k][i] -= h
    return (cbo_loss(f!, w, plus...) - cbo_loss(f!, w, minus...)) / (2 * abs(h))
end

function cbo_reverse(f!, sizes)
    Random.seed!(1)
    inputs = map(s -> randn(T, s...), sizes)
    w = randn(T, size(last(inputs)))
    h = real(T) === Float64 ? 1.0e-6 : 1.0f-2
    expected = map(enumerate(inputs)) do (k, a)
        return [cbo_central(f!, w, inputs, k, i, h) + im * cbo_central(f!, w, inputs, k, i, h * im) for i in eachindex(a)]
    end
    shadows = map(zero, inputs)
    try
        autodiff(Reverse, cbo_loss, Active, Const(f!), Const(w), map(Duplicated, map(copy, inputs), shadows)...)
    catch e
        e isa Enzyme.Compiler.EnzymeNoDerivativeError || rethrow()
        println(first(sprint(showerror, e), 300))
        return "REFUSED"
    end
    scale = maximum(g -> maximum(abs, g), expected)
    tol = (real(T) === Float64 ? 1.0e-6 : 5.0e-2) * max(1, scale)
    errors = map((s, g) -> maximum(abs, vec(s) .- g), shadows, expected)
    println("errors ", errors, " scale ", scale)
    return all(<=(tol), errors) ? "PASS" : "WRONG"
end

# Forward through copy from a constant source: the destination's tangent is
# overwritten with zero, even where it held NaN, and an active source's tangent
# is copied.
function cbo_forward_copy()
    Random.seed!(2)
    w = randn(T, N)
    f(x, y) = cbo_loss((x, y) -> BLAS.blascopy!(length(x), x, 1, y, 1), w, x, y)
    x = randn(T, N)
    y = randn(T, N)
    dy = fill(T(NaN), N)
    d = autodiff(Forward, f, Const(x), Duplicated(copy(y), dy))[1]
    dx = randn(T, N)
    d_active = autodiff(Forward, f, Duplicated(copy(x), dx), Duplicated(copy(y), fill(T(NaN), N)))[1]
    println("constant ", d, " ", dy, " active ", d_active)
    ok = d == 0 && all(iszero, dy) && isapprox(d_active, real(sum(w .* dx)); rtol = 1.0e-4)
    return ok ? "PASS" : "WRONG"
end

result = CASE == "forward_copy" ? cbo_forward_copy() : cbo_reverse(CASES[CASE][2], CASES[CASE][1])
println("RESULT ", result)
"""

# (case, element type, the results it may have). Every case of the list is
# checked on its own; spmv is a separate defect, see below.
const CBO_CASES = [
    ("symv", "ComplexF64", ("PASS", "REFUSED")),
    ("symv", "ComplexF32", ("PASS", "REFUSED")),
    ("symv_beta0", "ComplexF64", ("PASS", "REFUSED")),
    ("mul_symmetric", "ComplexF64", ("PASS", "REFUSED")),
    ("mul_symmetric", "ComplexF32", ("PASS", "REFUSED")),
    ("mul_symmetric_matrix", "ComplexF64", ("PASS",)),
    ("mul_hermitian", "ComplexF64", ("PASS",)),
    ("gemv", "ComplexF64", ("PASS",)),
    ("gemm", "ComplexF64", ("PASS",)),
    ("symm", "ComplexF64", ("PASS",)),
    ("syrk", "ComplexF64", ("PASS",)),
    ("copy", "ComplexF64", ("PASS",)),
    ("lacpy_lower", "ComplexF64", ("PASS", "REFUSED")),
    ("lacpy_full", "ComplexF64", ("PASS", "REFUSED")),
    ("forward_copy", "ComplexF64", ("PASS",)),
    ("forward_copy", "ComplexF32", ("PASS",)),
    ("spmv", "ComplexF64", ("PASS", "REFUSED")),
]

# Reverse of a complex spmv still fails, in older code of the same rule: on
# LLVM 15 (Julia 1.10) the process aborts, in the code that caches the packed
# matrix or in the update of its diagonal, and on later LLVM versions
# compilation fails with an internal error. It failed the same way before the
# helper existed.
const CBO_BROKEN = [("spmv", "ComplexF64")]

function cbo_run(case, T)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $CBO_CHILD $case $T`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
    timer = Timer(900) do _
        kill(proc, Base.SIGKILL)
    end
    wait(proc)
    close(timer)
    output = String(take!(out))
    results = filter(startswith("RESULT "), split(output, '\n'))
    return (; proc, output, result = isempty(results) ? "none" : chopprefix(last(results), "RESULT "))
end

@testset "Complex BLAS outputs: differentiated or refused, never an abort" begin
    runs = asyncmap(c -> cbo_run(c[1], c[2]), CBO_CASES; ntasks = 4)
    for ((case, T, allowed), child) in zip(CBO_CASES, runs)
        @testset "$case $T" begin
            ok = success(child.proc) && child.result in allowed
            if (case, T) in CBO_BROKEN
                @test_broken ok
            else
                @test ok
                ok || println(stderr, "Child output (", case, " ", T, ", result ", child.result, "):\n", child.output)
            end
        end
    end
end
