using Enzyme, LinearAlgebra, Test
import LLVM

# One buffer passed as both `Const` and `Duplicated`, with constants in one part of it.
#
# What the function stores through the `Duplicated` argument and reads back through the `Const` one has no
# derivative there, so such a call raises (test/overwritten_const_reads.jl). Whether it does so depends on which
# elements it stores and reads, which only the running function knows. The derivative notes both
# (src/compiler/stored_ranges.jl): it raises if they overlap, and otherwise the gradient is right.

const SRError = Enzyme.Compiler.EnzymeRuntimeActivityError

# The constants follow the first `before` elements of `buffer`.
struct SRPart
    buffer::Vector{Float64}
    before::Int
end
sr_part(c::SRPart, n) = view(c.buffer, (c.before + 1):(c.before + n))
sr_matrix(b, before, m, n) = reshape(view(b, (before + 1):(before + m * n)), m, n)
sr_points(n) = collect(range(0.3, 1.2; length = n))

# The derivatives with respect to the first four elements of the buffer. Where the constants are among them, they keep
# their values.
function sr_reference(f, n, before)
    h = 1.0e-6
    value(k, x) = (b = sr_points(n); c = before >= 4 ? b : copy(b); b[k] = x; f(SRPart(c, before), b))
    return [(value(k, sr_points(n)[k] + h) - value(k, sr_points(n)[k] - h)) / 2h for k in 1:min(n, 4)]
end
function sr_gradient(::ReverseMode, f, n, before)
    b = sr_points(n)
    shadow = zero(b)
    autodiff(Reverse, Const(f), Active, Const(SRPart(b, before)), Duplicated(b, shadow))
    return shadow[1:min(n, 4)]
end
function sr_gradient(::ForwardMode, f, n, before)
    return map(1:min(n, 4)) do k
        b = sr_points(n)
        shadow = zero(b)
        shadow[k] = 1
        only(autodiff(Forward, Const(f), Const(SRPart(b, before)), Duplicated(b, shadow)))
    end
end

# The gradient is right if the constants lie at one of the places `right`, and lost at one of `lost`.
function sr_check(f, n; right = (), lost = ())
    @testset "$f, $(mode isa ReverseMode ? "Reverse" : "Forward")" for mode in (Reverse, Forward)
        for before in right
            @test sr_gradient(mode, f, n, before) ≈ sr_reference(f, n, before) rtol = 1.0e-5 atol = 1.0e-7
        end
        for before in lost
            @test_throws SRError sr_gradient(mode, f, n, before)
        end
    end
    return nothing
end

# Single elements.
sr_element(c, b) = (b[5] = 2b[1]; b[6] = b[2] * b[5]; c.buffer[c.before + 1] * b[6])
# What is stored in `b[5]` is a constant.
sr_cleared(c, b) = (b[5] = 0.25; b[6] = 2b[1]; c.buffer[c.before + 1] * b[6] + b[2])
function sr_branch(c, b)
    if b[1] > 0
        b[5] = 2b[1]
    else
        b[6] = 2b[2]
    end
    return c.buffer[c.before + 1] * (b[1] + b[5] + b[6])
end
sr_copied(c, b) = (b[7] = 2b[1]; copyto!(b, 9, b, 7, 1); c.buffer[c.before + 1] * b[9])

# Loops, in which a note may be made for all steps at once.
function sr_in_place(c, b)
    for i in 1:3
        b[i] = c.buffer[c.before + i] * 1.5 + b[1]
    end
    return b[1] + b[2] + b[3]
end
function sr_shifted(c, b)
    @inbounds for i in 1:3
        b[i + 1] = b[i] * c.buffer[c.before + i] + 0.1
    end
    return b[4]
end
function sr_backwards(c, b)
    for i in 4:-1:1
        b[4 + i] = b[i] * c.buffer[c.before + i]
    end
    return b[5] * b[6] + b[7] * b[8]
end
function sr_steps(c, b)
    @inbounds for i in 1:2:5
        b[6 + i] = b[1] * b[i]
    end
    s = 0.0
    @inbounds for i in 1:2:5
        s += c.buffer[c.before + i] * b[6 + i]
    end
    return s
end
function sr_rows(c, b, n = 3)
    @inbounds for j in 1:n, i in 1:n
        t = 0.0
        for k in 1:n
            t += c.buffer[c.before + i + n * (k - 1)] * b[k]
        end
        b[n * n + i + n * (j - 1)] = t * b[j]
    end
    s = 0.0
    @inbounds for i in 1:(n * n)
        s += b[n * n + i]
    end
    return s
end

# Other functions, which may return the array or put it into an object.
@noinline function sr_total(c, n)
    s = 0.0
    for i in 1:n
        s += c.buffer[c.before + i]
    end
    return s
end
@noinline function sr_fill!(b, to, n)
    @inbounds for i in 1:n
        b[to + i] = 3 * b[i]
    end
    return b
end
@noinline sr_fill_view!(b, to, n) = (sr_fill!(b, to, n); view(b, (to + 1):(to + 4)))
@noinline sr_fill_both!(b, to, n) = (sr_fill_view!(b, to, n), n)
sr_factor(c, b) = (sr_fill!(b, 4, 2); b[1] * sr_total(c, 2))
sr_returned(c, b) = (y = sr_fill!(b, 4, 2); y[7] = y[5] * 3; c.buffer[c.before + 1] * b[7])
sr_returned_view(c, b) = (y = sr_fill_view!(b, 4, 2); y[3] = 3y[1]; c.buffer[c.before + 1] * b[7])
sr_returned_tuple(c, b) = ((y, n) = sr_fill_both!(b, 4, 2); y[3] = n * y[1]; c.buffer[c.before + 1] * b[7])
mutable struct SRKept
    array::Vector{Float64}
end
const SR_KEPT = SRKept(Float64[])
@noinline sr_keep!(kept, b) = (kept.array = b; nothing)
sr_kept(c, b) = (sr_keep!(SR_KEPT, b); SR_KEPT.array[7] = 2b[1]; c.buffer[c.before + 1] * b[7])
@noinline function sr_recursive!(c, b, k)
    k > 2 && return 0.0
    b[4 + k] = 2b[k]
    return c.buffer[c.before + k] * b[4 + k] + sr_recursive!(c, b, k + 1)
end
sr_recursive(c, b) = sr_recursive!(c, b, 1)
# Nothing in the reverse pass needs what the last call returns. libEnzyme may then run all of such a call there, where it
# would note too late what it reads.
@noinline function sr_dot(c, b, to, n)
    s = 0.0
    @inbounds for i in 1:n
        s += c.buffer[c.before + i] * b[to + i]
    end
    return s
end
@noinline sr_dot_further(c, b, to, n) = 2 * sr_dot(c, b, to, n) + 1
sr_last(c, b) = (sr_fill!(b, 4, 2); sr_dot(c, b, 4, 2))
sr_last_further(c, b) = (sr_fill!(b, 4, 2); b[2] + sr_dot_further(c, b, 4, 2))

# Arrays that change their size, so what is read may have moved.
sr_grown(c, b) = (b[7] = 2b[1]; push!(b, 1.0); s = c.buffer[c.before + 1] * b[7]; pop!(b); s)
sr_deleted(c, b) = (b[7] = 2b[1]; deleteat!(b, 5); s = c.buffer[c.before + 1] * b[6]; insert!(b, 5, 0.5); s)

# Broadcasts and the routines of BLAS.
function sr_broadcast(c, b)
    y = view(b, 5:7)
    y .= view(b, 1:3) .* sr_part(c, 3)
    for _ in 1:3
        y .= y .* 1.1 .+ sr_part(c, 3)
    end
    return sum(y)
end
function sr_gemv(c, b)
    A = sr_matrix(c.buffer, c.before, 3, 2)
    y = view(b, 17:3:23)
    mul!(y, A, view(b, 1:2))
    mul!(view(b, 24:25), A', y)
    return sum(abs2, y) + c.buffer[c.before + 6] * b[25]
end
function sr_gemm(c, b)
    A = sr_matrix(c.buffer, c.before, 3, 2)
    y = sr_matrix(b, 16, 2, 2)
    mul!(y, A', sr_matrix(b, 0, 3, 2), 1.5, 0.0)
    z = sr_matrix(b, 20, 3, 2)
    mul!(z, A, y)
    return sum(abs2, z) + A[1] * z[1]
end
function sr_vectors(c, b)
    v = sr_part(c, 4)
    y = view(b, 11:14)
    BLAS.axpy!(b[2], v, y)
    return BLAS.dot(v, y) * b[1] + BLAS.dot(4, y, 1, v, 1)
end
function sr_symmetric(c, b)
    A = sr_matrix(c.buffer, c.before, 2, 2)
    y = view(b, 21:22)
    BLAS.symv!('U', 1.0, A, view(b, 1:2), 0.0, y)
    M = sr_matrix(b, 22, 2, 2)
    BLAS.gemm!('N', 'T', b[2], A, A, 0.0, M)
    return y[1] * M[2] + y[2] * M[3]
end

# Stores through the `Const` argument, read back through the `Duplicated` one.
@noinline sr_put!(x, i, v) = (x[i] = v; nothing)
sr_back(c, b) = (c.buffer[c.before + 1] = 2b[1]; b[2] * b[7])
sr_back_call(c, b) = (sr_put!(c.buffer, c.before + 1, 3b[1]); b[2] * b[7])
sr_back_constant(c, b) = (c.buffer[c.before + 1] = 0.5; b[2] * b[1])
function sr_back_loop(c, b)
    for i in 1:4
        c.buffer[c.before + i] = i * b[1]
    end
    s = 0.0
    for i in 7:9
        s += b[i] * b[2]
    end
    return s
end
sr_back_gemv(c, b) = (mul!(sr_part(c, 2), sr_matrix(b, 0, 2, 2), view(b, 1:2)); b[2] * b[7])

@testset "Parts of one buffer" begin
    @testset "elements" begin
        sr_check(sr_element, 8; right = (2, 6), lost = (4, 5))
        sr_check(sr_cleared, 8; right = (4,), lost = (5,))
        sr_check(sr_branch, 8; right = (5,), lost = (4,))
        sr_check(sr_copied, 10; right = (1,), lost = (8,))
    end
    @testset "loops" begin
        sr_check(sr_in_place, 8; right = (4, 0))
        sr_check(sr_shifted, 8; right = (4, 1), lost = (0,))
        sr_check(sr_backwards, 12; right = (8, 0, 4), lost = (5,))
        sr_check(sr_steps, 18; right = (12, 0), lost = (6,))
        sr_check(sr_rows, 27; right = (18,), lost = (9,))
    end
    @testset "other functions" begin
        sr_check(sr_factor, 8; right = (2,), lost = (4,))
        sr_check(sr_returned, 8; right = (2,), lost = (6,))
        sr_check(sr_returned_view, 8; right = (2,), lost = (6,))
        sr_check(sr_returned_tuple, 8; right = (2,), lost = (6,))
        sr_check(sr_kept, 8; lost = (6,))
        sr_check(sr_recursive, 8; lost = (3,))
        sr_check(sr_last, 8; right = (2,), lost = (4,))
        sr_check(sr_last_further, 8; right = (2,), lost = (4,))
    end
    @testset "arrays that change their size" begin
        sr_check(sr_grown, 8; lost = (6,))
        # Julia 1.10 deletes an element in its runtime, which has no derivative.
        VERSION >= v"1.11" && sr_check(sr_deleted, 8; lost = (5,))
    end
    @testset "broadcasts and BLAS" begin
        sr_check(sr_broadcast, 12; right = (8,), lost = (4,))
        sr_check(sr_gemv, 40; right = (4, 30), lost = (11, 19))
        sr_check(sr_gemm, 30; right = (10, 6), lost = (11, 16))
        sr_check(sr_vectors, 30; right = (4, 14, 24), lost = (8, 12))
        sr_check(sr_symmetric, 30; right = (4, 16), lost = (18,))
    end
    @testset "stores through the constant" begin
        sr_check(sr_back, 30; right = (10,), lost = (6,))
        sr_check(sr_back_call, 30; right = (10,), lost = (6,))
        sr_check(sr_back_loop, 30; right = (10,), lost = (5,))
        # On Julia 1.10, the check for constant data that is used as temporary storage raises.
        sr_check(sr_back_gemv, 30; right = VERSION >= v"1.11" ? (10,) : (), lost = (6,))
        sr_check(sr_back_constant, 30; right = (6,))
    end
end

# When no memory is shared, nothing is noted, and the derivative runs as fast as without the notes: they are in a copy of
# it, so its loops, also those of the reverse pass, can use vector instructions.
function sr_exp!(y, c, x)
    for i in eachindex(y, c, x)
        @inbounds y[i] = exp(c[i]) * x[i]
    end
    s = 0.0
    for i in eachindex(y)
        @inbounds s += y[i] * c[i]
    end
    return s
end

@testset "Loops without notes, $(nameof(A)), $(nameof(V))" for (mode, A) in
        ((Enzyme.API.DEM_ForwardMode, Const), (Enzyme.API.DEM_ReverseModeCombined, Active)),
        V in (Vector{Float64}, typeof(view(zeros(4), 1:2)))
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(
            io, sr_exp!, A, Tuple{Duplicated{V}, Const{V}, Duplicated{Vector{Float64}}};
            mode, optimize = true, run_enzyme = true, debuginfo = :none, dump_module = true,
        )
    end
    functions = split(ir, "\ndefine ")
    copied = filter(f -> occursin(r"_noted\"?\(", first(split(f, '\n'))), functions)
    derivative = filter(f -> occursin(r"call [^\n]*_noted\"?\(", f), functions)
    @test length(copied) == length(derivative) == 1
    # `noted.end` is where a loop goes on after a note.
    @test occursin("noted.end", only(copied))
    @test !occursin("noted.end", only(derivative))
    # With `--check-bounds=yes`, `@inbounds` has no effect, and a loop with bounds checks uses no vector instructions, with
    # or without notes.
    if Base.JLOptions().check_bounds != 1
        @test occursin(r"fmul .*<\d+ x double>", only(derivative))
    end
end

# The derivative computes the range that a loop reads or stores before the loop. LLVM may leave values in the loop that
# are the same in each step, as with `--check-bounds=yes`.
const SR_LOOP = """
define i64 @sr_loop(i64 %n, i64 %at) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %end = call i64 @llvm.umin.i64(i64 %n, i64 8)
  %offset = shl i64 %end, 3
  %start = add i64 %offset, %at
  %place = add i64 %start, %i
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 10
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %place
}

declare i64 @llvm.umin.i64(i64, i64)
"""

@testset "A value that stays the same in a loop" begin
    LLVM.Context() do ctx
        LLVM.@dispose m = parse(LLVM.Module, SR_LOOP) B = LLVM.IRBuilder() begin
            entry, loop, _ = m.functions["sr_loop"].blocks
            named(name) = only(inst for inst in loop.instructions if inst.name == name)
            LLVM.position!(B, LLVM.before(entry.terminator))
            scope = Enzyme.Compiler.LoopBounds(Set([loop]), Enzyme.Compiler.CountedLoop[], B)
            @test Enzyme.Compiler.before_loop!(scope, named("place")) === nothing
            start = Enzyme.Compiler.before_loop!(scope, named("start"))
            @test start.parent == entry
            LLVM.verify(m)
            # The three values are computed once, however often they are asked for.
            @test Enzyme.Compiler.before_loop!(scope, named("offset")) == start.operands[1]
            @test length(collect(entry.instructions)) == 4
        end
    end
end
