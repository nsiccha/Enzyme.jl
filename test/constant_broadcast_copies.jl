using Enzyme, Test

# A `Const` array that a dotted expression combines with an active value.
#
# Broadcasting reads an operand `src` that is an array through Base's
# `dest === src ? src : unalias(dest, src)`, which copies `src` where the two may overlap. The
# constant-field proof (src/compiler/constant_fields.jl) rejected the merge of `src` and its
# copy, and LLVM puts `dest`, which is active, in the place of `src` where the two are equal.
# So the constant array got a zero-filled copy on every call, although it is only read and
# overlaps nothing. An element loop never did.
#
# What the proof now accepts must not turn an error or a right gradient into a wrong one where
# the array, or a copy of it, is temporary storage for differentiated values.

const CBCStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

# A lazy matrix over an active vector, which has no fast path in Enzyme's own `copyto!`.
struct CBCColumn{X} <: AbstractMatrix{Float64}
    x::X
end
Base.size(c::CBCColumn) = (length(c.x), 1)
Base.IndexStyle(::Type{<:CBCColumn}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(c::CBCColumn, i::Int) = c.x[i]

@noinline function cbc_fill!(a, x)
    for i in eachindex(a, x)
        a[i] = 2 * x[i]
    end
    return nothing
end
cbc_scaled!(out, W, a) = (out .= W .* a[1]; nothing)
cbc_column!(out, W, a) = (out .= W .* CBCColumn(a); nothing)
cbc_added!(out, W, a) = (out .+= W .* a[1]; nothing)
cbc_twice!(out, W, a) = (out .= W .* a[1] .+ W .* CBCColumn(a); nothing)

# The arrays as plain arguments, and beside each other in a tuple that is passed on.
cbc_apart(f!::F, x, W, a, out) where {F} = (cbc_fill!(a, x); fill!(out, 1); f!(out, W, a); sum(abs2, out))
@noinline cbc_unpack!(f!::F, t::T) where {F, T <: Tuple} = (f!(t[1], t[2], t[3]); nothing)
cbc_tuple(f!::F, x, W, a, out) where {F} = (cbc_fill!(a, x); fill!(out, 1); cbc_unpack!(f!, (out, W, a)); sum(abs2, out))

function cbc_grad!(dx, da, dout, loss::G, f!::F, x, W, a, out) where {G, F}
    fill!(dx, 0)
    fill!(da, 0)
    fill!(dout, 0)
    autodiff(Reverse, Const(loss), Active, Const(f!), Duplicated(x, dx), Const(W), Duplicated(a, da), Duplicated(out, dout))
    return nothing
end

# Bytes a warm call allocates.
function cbc_bytes(args::Vararg{Any, N}) where {N}
    cbc_grad!(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(cbc_grad!(args...)))
    end
    return best
end

function cbc_differences(loss, f!, x, W)
    h = 1.0e-5
    return map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        n = length(x)
        (loss(f!, up, deepcopy(W), zeros(n), zeros(n, 1)) - loss(f!, down, deepcopy(W), zeros(n), zeros(n, 1))) / 2h
    end
end

cbc_matrix(n) = reshape(cos.(1.0:n), n, 1)

@testset "Const matrix in a dotted expression: $f! $loss" for f! in (cbc_scaled!, cbc_column!, cbc_added!, cbc_twice!), loss in (cbc_apart, cbc_tuple)
    for n in (6, 300)
        x, W, a, out = sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1)
        W0 = copy(W)
        dx, da, dout = zero(x), zero(a), zero(out)
        @test cbc_bytes(dx, da, dout, loss, f!, x, W, a, out) == 0
        @test W == W0
        n == 6 && @test dx ≈ cbc_differences(loss, f!, x, W) rtol = 1.0e-6
    end
end

# Several constant matrices in one expression, and an array whose elements are arrays, of
# which Base's copy holds the same elements. Each costs what the element loop over the same
# arguments costs: Julia 1.10 allocates the tuple of matrices itself for the call.
cbc_three!(out, (P, Q, R), a) = (out .= P .* a[1] .+ Q .* CBCColumn(a) .+ R; nothing)
function cbc_three_loop!(out, (P, Q, R), a)
    for i in eachindex(out, P, Q, R)
        out[i] = P[i] * a[1] + Q[i] * a[i] + R[i]
    end
    return nothing
end
cbc_rows!(out, rows, a) = (out .= sum.(rows) .* a[1]; nothing)
function cbc_rows_loop!(out, rows, a)
    for i in eachindex(out, rows)
        out[i] = sum(rows[i]) * a[1]
    end
    return nothing
end

@testset "Several Const arrays in a dotted expression: $f!" for (f!, loop!, constant) in (
        (cbc_three!, cbc_three_loop!, n -> (cbc_matrix(n), 2 .* cbc_matrix(n), 3 .* cbc_matrix(n))),
        (cbc_rows!, cbc_rows_loop!, n -> reshape([cos.(i:(i + 2.0)) for i in 1:n], n, 1)),
    )
    for n in (6, 300)
        x, W, a, out = sin.(1.0:n), constant(n), zeros(n), zeros(n, 1)
        dx, da, dout = zero(x), zero(a), zero(out)
        looped = cbc_bytes(dx, da, dout, cbc_tuple, loop!, x, W, a, out)
        @test looped < 8 * 6
        @test cbc_bytes(dx, da, dout, cbc_tuple, f!, x, W, a, out) == looped
        n == 6 && @test dx ≈ cbc_differences(cbc_tuple, f!, x, W) rtol = 1.0e-6
    end
end

# The destination holds the same elements as the constant array, so Base does copy it.
cbc_overlap_apart(x, W, a, out) = (cbc_fill!(a, x); cbc_scaled!(out, W, a); sum(abs2, out))
cbc_overlap_tuple(x, W, a, out) = (cbc_fill!(a, x); cbc_unpack!(cbc_scaled!, (out, W, a)); sum(abs2, out))

@testset "Const matrix that overlaps the destination: $f" for f in (cbc_overlap_apart, cbc_overlap_tuple)
    n = 6
    x, W = sin.(1.0:n), cbc_matrix(n)
    out = reshape(vec(W), n, 1)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx), Const(W), Duplicated(zeros(n), zeros(n)), Duplicated(out, zero(out)))
    # out = W .* 2x[1]
    @test dx ≈ [i == 1 ? 8 * x[1] * sum(abs2, cbc_matrix(n)) : 0.0 for i in 1:n] rtol = 1.0e-10
end

# The array, or the copy the program merges with it, is temporary storage for differentiated
# values: the program is refused as before, and is not differentiated wrongly.
cbc_before!(out, W, a) = (cbc_fill!(W, a); out .= W .* a[1]; nothing)
cbc_after!(out, W, a) = (out .= W .* a[1]; cbc_fill!(W, out); out .= W .* a[2]; nothing)
function cbc_merged!(out, W, a)
    c = a[1] > -9 ? copy(W) : W
    cbc_fill!(c, a)
    out .= c .* a[1]
    return nothing
end

@testset "Const matrix used as temporary storage still raises: $f! $loss" for f! in (cbc_before!, cbc_after!, cbc_merged!), loss in (cbc_apart, cbc_tuple)
    n = 6
    x, a, out = sin.(1.0:n), zeros(n), zeros(n, 1)
    @test_throws CBCStorageError cbc_grad!(zero(x), zero(a), zero(out), loss, f!, x, cbc_matrix(n), a, out)
end

# A copy of its own that is written holds derivatives, whatever the array holds.
cbc_written!(out, W, a) = (c = copy(W); cbc_fill!(c, a); out .= c .* a[1] .+ W; nothing)

@testset "Written copy of a Const matrix keeps its derivative: $loss" for loss in (cbc_apart, cbc_tuple)
    n = 6
    x, W, a, out = sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1)
    dx = zero(x)
    cbc_grad!(dx, zero(a), zero(out), loss, cbc_written!, x, W, a, out)
    @test dx ≈ cbc_differences(loss, cbc_written!, x, W) rtol = 1.0e-6
end
