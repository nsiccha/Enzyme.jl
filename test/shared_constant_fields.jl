using Enzyme, LinearAlgebra, Test
using Enzyme: EnzymeRules

# A `Const` array that one call passes to a function whose other calls pass active data.
#
# `product!(out, args...)` collects its operands in a tuple, a stack slot that holds the
# constant matrix beside the active one. The constant-field proof
# (src/compiler/constant_fields.jl) asked about every call of the function at once, so a
# second call with an active matrix made it give the slot up for the first one too, and the
# constant matrix got a zero-filled copy on every call. The calls that pass constant data
# now get a copy of the function (`copy_for_constant_callers!`), for which the proof holds.
#
# What the copies prove must not turn an error or a right gradient into a wrong one where a
# `Const` array is temporary storage for differentiated values.

const SCFStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@inline scf_fits(out, A, B) = size(out) == (size(A, 1), size(B, 2))
@inline scf_step!(out, A, B) = scf_fits(out, A, B) ? mul!(out, A, B) : A * B
@noinline @generated scf_product!(out, args::Vararg{Any, N}) where {N} =
    :(scf_step!(out, $([:(getfield(args, $i)) for i in 1:N]...)))
scf_two(x, z, A, o1, o2) =
    sum(abs2, scf_product!(o1, A, transpose(x))) + sum(abs2, scf_product!(o2, z, transpose(x)))

# The same through two functions, each with a call for each activity.
@noinline scf_outer!(out, args::Vararg{Any, N}) where {N} = rmul!(scf_product!(out, args...), 2.0)
scf_nested(x, z, A, o1, o2) =
    sum(abs2, scf_outer!(o1, A, transpose(x))) + sum(abs2, scf_outer!(o2, z, transpose(x)))

# The operands in one tuple that is passed by reference.
@noinline scf_product_of!(out, t::Tuple) = scf_step!(out, t[1], t[2])
scf_tupled(x, z, A, o1, o2) =
    sum(abs2, scf_product_of!(o1, (A, transpose(x)))) + sum(abs2, scf_product_of!(o2, (z, transpose(x))))

function scf_grad!(dx, dz, d1, d2, f, x, z, A, o1, o2)
    fill!(dx, 0)
    fill!(dz, 0)
    fill!(d1, 0)
    fill!(d2, 0)
    autodiff(
        Reverse, Const(f), Active, Duplicated(x, dx), Duplicated(z, dz), Const(A),
        Duplicated(o1, d1), Duplicated(o2, d2)
    )
    return nothing
end

# Bytes a warm call allocates.
function scf_bytes(args...)
    scf_grad!(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(scf_grad!(args...)))
    end
    return best
end

@testset "Const matrix in a function another call gives an active one: $f" for (f, scale) in (
        (scf_two, 1), (scf_nested, 4), (scf_tupled, 1),
    )
    bytes = Int[]
    for m in (13, 103)
        A = [sin(i + 3j) for i in 1:m, j in 1:43]
        z = [cos(i - j) for i in 1:11, j in 1:43]
        x = [cos(2i + j) for i in 1:19, j in 1:43]
        A0 = copy(A)
        dx, dz, o1, o2 = zero(x), zero(z), zeros(m, 19), zeros(11, 19)
        d1, d2 = zero(o1), zero(o2)
        scf_grad!(dx, dz, d1, d2, f, x, z, A, o1, o2)
        @test dx ≈ 2 * scale * ((x * A') * A + (x * z') * z) rtol = 1.0e-10
        @test dz ≈ 2 * scale * (z * x') * x rtol = 1.0e-10
        @test A == A0
        push!(bytes, scf_bytes(dx, dz, d1, d2, f, x, z, A, o1, o2))
    end
    # No copy of `A`: what a warm call allocates does not depend on its size.
    @test bytes[1] == bytes[2]
end

# Two calls of one compiled function hold the constant array in different fields of a struct, so
# neither field is constant in both. Each call gets its own copy of the function.
struct SCFWeighted{W, E}
    weights::W
    entries::E
    scale::Float64
end
@noinline function scf_weighted(r::SCFWeighted)
    s = 0.0
    @inbounds for i in 1:length(r.entries)
        s += r.weights[i] * abs2(r.entries[i])
    end
    return s * r.scale
end
scf_swapped(c, u) = scf_weighted(SCFWeighted(c, u, 1.5)) + scf_weighted(SCFWeighted(u, c, 0.5))
# A third call has the constant array in both fields, and a fourth in neither.
scf_all_fields(c, u) =
    scf_swapped(c, u) + scf_weighted(SCFWeighted(c, c, 2.0)) * sum(u) + scf_weighted(SCFWeighted(u, u, 0.25))
# Through a function in between
@noinline scf_passed_on(r::SCFWeighted) = 2 * scf_weighted(r)
scf_swapped_twice(c, u) = scf_passed_on(SCFWeighted(c, u, 1.5)) + scf_passed_on(SCFWeighted(u, c, 0.5))


# Functions that call themselves, as the pairwise `mapreduce_impl` of Base does: a copy of one
# has to call itself, or it would go on in the original, which active data reaches too.
@noinline function scf_weighted_range(r::SCFWeighted, lo, hi)
    s = 0.0
    @inbounds for i in lo:hi
        s += r.weights[i] * abs2(r.entries[i])
    end
    return s * r.scale
end
@noinline function scf_halves(r::SCFWeighted, lo, hi)
    hi - lo < 256 && return scf_weighted_range(r, lo, hi)
    mid = (lo + hi) >> 1
    return scf_halves(r, lo, mid) + scf_halves(r, mid + 1, hi)
end
# The arrays as arguments, which the function itself puts into the struct
@noinline function scf_halves_of(a, b, scale, lo, hi)
    hi - lo < 256 && return scf_weighted_range(SCFWeighted(a, b, scale), lo, hi)
    mid = (lo + hi) >> 1
    return scf_halves_of(a, b, scale, lo, mid) + scf_halves_of(a, b, scale, mid + 1, hi)
end
# The same, where each of two functions leaves the halves to the other
@noinline function scf_halves_in_turn(a, b, scale, lo, hi)
    hi - lo < 256 && return scf_weighted_range(SCFWeighted(a, b, scale), lo, hi)
    mid = (lo + hi) >> 1
    return scf_halves_between(a, b, scale, lo, mid) + scf_halves_between(a, b, scale, mid + 1, hi)
end
@noinline function scf_halves_between(a, b, scale, lo, hi)
    hi - lo < 256 && return 1.0 * scf_weighted_range(SCFWeighted(a, b, scale), lo, hi)
    mid = (lo + hi) >> 1
    return scf_halves_in_turn(a, b, scale, lo, mid) + scf_halves_in_turn(a, b, scale, mid + 1, hi)
end
@inline scf_base_sum(a, b, scale) =
    Base.mapreduce_impl(i -> @inbounds(scale * a[i] * abs2(b[i])), +, eachindex(a), 1, length(a))
scf_recursive(c, u) =
    scf_halves(SCFWeighted(c, u, 1.5), 1, length(c)) + scf_halves(SCFWeighted(u, c, 0.5), 1, length(c))
scf_recursive_arguments(c, u) =
    scf_halves_of(c, u, 1.5, 1, length(c)) + scf_halves_of(u, c, 0.5, 1, length(c))
scf_recursive_in_turn(c, u) =
    scf_halves_in_turn(c, u, 1.5, 1, length(c)) + scf_halves_in_turn(u, c, 0.5, 1, length(c))
scf_recursive_base(c, u) = scf_base_sum(c, u, 1.5) + scf_base_sum(u, c, 0.5)
# Each call passes the two arrays on the other way round, so no copy of the function has only
# constant data in one field. The gradient has to stay right.
@noinline function scf_turning(r::SCFWeighted, n)
    s = scf_weighted_range(r, 1, length(r.entries))
    return n == 0 ? s : s + scf_turning(SCFWeighted(r.entries, r.weights, r.scale), n - 1)
end
scf_recursive_turning(c, u) = scf_turning(SCFWeighted(c, u, 1.0), 1) + scf_turning(SCFWeighted(u, c, 1.0), 1)
scf_recursive_turning_grad(c, u) = @. 4 * c * u + 2 * c^2

scf_swapped_grad(c, u) = @. 3 * c * u + 0.5 * c^2
scf_all_fields_grad(c, u) = scf_swapped_grad(c, u) .+ 2 * sum(c .^ 3) .+ 0.75 .* u .^ 2
scf_swapped_twice_grad(c, u) = 2 * scf_swapped_grad(c, u)

function scf_struct_grad!(du, f, c, u)
    fill!(du, 0)
    autodiff(Reverse, Const(f), Active, Const(c), Duplicated(u, du))
    return nothing
end
function scf_struct_bytes(args...)
    scf_struct_grad!(args...)
    return minimum(@allocated(scf_struct_grad!(args...)) for _ in 1:3)
end

# With `--check-bounds=yes`, the reverse pass keeps an object for each call of a recursive function.
# That takes far less than a copy of the array.
const SCF_FORCED_CHECKS = Base.JLOptions().check_bounds == 1

@testset "Const array in another field in each call: $f" for (f, grad) in (
        (scf_swapped, scf_swapped_grad), (scf_all_fields, scf_all_fields_grad),
        (scf_swapped_twice, scf_swapped_twice_grad), (scf_recursive, scf_swapped_grad),
        (scf_recursive_arguments, scf_swapped_grad), (scf_recursive_in_turn, scf_swapped_grad),
        (scf_recursive_base, scf_swapped_grad), (scf_recursive_turning, scf_recursive_turning_grad),
    )
    bytes = Int[]
    # `mapreduce_impl` splits a range of more than 1024 elements.
    for n in (10, 3000)
        c, u = [sin(3.0i) for i in 1:n], [cos(2.0i) for i in 1:n]
        c0, u0, du = copy(c), copy(u), zero(u)
        scf_struct_grad!(du, f, c, u)
        @test du ≈ grad(c, u)
        @test autodiff(Forward, Const(f), Const(c), Duplicated(u, fill(1.0, n)))[1] ≈ sum(grad(c, u))
        @test c == c0 && u == u0
        push!(bytes, scf_struct_bytes(du, f, c, u))
    end
    # No copy of `c`. The tape of two functions that call each other is an object for each call.
    if f === scf_recursive_in_turn || SCF_FORCED_CHECKS && f in (scf_recursive, scf_recursive_arguments)
        @test bytes[2] < bytes[1] + 3000 * sizeof(Float64)
    elseif f !== scf_recursive_turning
        @test bytes[1] == bytes[2]
    end
end

# Base's pairwise `mapreduce_impl` sums each column. The function it applies holds both matrices,
# and a second call of the loop, for an `X` of one column, holds them the other way round. That
# call never runs here, but the constant matrix got a zero-filled copy for each column. In the
# differentiated function itself there were none, so the two loops are in a function it calls.
struct SCFColumn
    data::Matrix{Float64}
    j::Int
end
@inline scf_own_column(b, j) = SCFColumn(b, j)
@inline scf_first_column(b, j) = SCFColumn(b, 1)
@inline scf_entry(c::SCFColumn, i) = @inbounds c.data[i, c.j]
@inline function scf_column_sums!(out, A, b, column::F) where {F}
    @inbounds for j in axes(A, 2)
        c = column(b, j)
        out[1, j] = Base.mapreduce_impl(i -> @inbounds(abs2(scf_entry(c, i) - A[i, j])), +, axes(A, 1), 1, size(A, 1))
    end
    return nothing
end
@noinline scf_one_shape!(out, X, m) = scf_column_sums!(out, X, m, scf_own_column)
@noinline scf_either_shape!(out, X, m) =
    size(X) == size(m) ? scf_column_sums!(out, X, m, scf_own_column) : scf_column_sums!(out, m, X, scf_first_column)
function scf_column_loss(sums!::F, out, X, m) where {F}
    sums!(out, X, m)
    return sum(sin, out)
end
function scf_column_grad!(sums!::F, dX, out, dout, X, m, ::Val{first}) where {F, first}
    fill!(dX, 0)
    fill!(dout, 0)
    first ? autodiff(Reverse, scf_column_loss, Active, Const(sums!), Duplicated(out, dout), Duplicated(X, dX), Const(m)) :
        autodiff(Reverse, scf_column_loss, Active, Const(sums!), Duplicated(out, dout), Const(X), Duplicated(m, dX))
    return nothing
end
function scf_column_bytes(args...)
    scf_column_grad!(args...)
    return minimum(@allocated(scf_column_grad!(args...)) for _ in 1:3)
end

@testset "Column sums with two matrices, derivative by the $(first ? "first" : "second")" for first in (true, false)
    for (n, k) in ((10, 7), (40, 40), (3000, 7))
        X, m = [sin(i * j) for i in 1:n, j in 1:k], [cos(i + 2j) for i in 1:n, j in 1:k]
        X0, m0 = copy(X), copy(m)
        bytes = Int[]
        for sums! in (scf_one_shape!, scf_either_shape!)
            dX, out, dout = zero(X), zeros(1, k), zeros(1, k)
            scf_column_grad!(sums!, dX, out, dout, X, m, Val(first))
            @test dX ≈ (first ? 2 : -2) .* (X .- m) .* cos.(sum(abs2, X .- m; dims = 1))
            @test X == X0 && m == m0
            push!(bytes, scf_column_bytes(sums!, dX, out, dout, X, m, Val(first)))
        end
        # No copy of the constant matrix, or of one of its columns, which takes 80 bytes or more. Where `mapreduce_impl` splits the
        # column, both have a tape. The choice of the shape can take up to 48 bytes, on Julia 1.12 or with forced bounds checks.
        @test bytes[1] <= bytes[2] <= bytes[1] + 64
    end
end

# The first operand is temporary storage: written with differentiated values, then read by a
# product. The fallback of `scf_step!` keeps the tuple, whose field the copies prove.
@noinline function scf_fill!(a, b)
    for i in eachindex(b)
        a[i] = 2 * b[i]
    end
    return nothing
end
@noinline @generated function scf_filled_here!(out, args::Vararg{Any, N}) where {N}
    return quote
        a, b = getfield(args, 1), getfield(args, 2)
        for i in eachindex(a)
            a[i] = 2 * b[i]
        end
        scf_step!(out, $([:(getfield(args, $i)) for i in 1:N]...))
    end
end
@noinline @generated scf_filled_there!(out, args::Vararg{Any, N}) where {N} = quote
    scf_fill!(getfield(args, 1), parent(getfield(args, 2)))
    scf_step!(out, $([:(getfield(args, $i)) for i in 1:N]...))
end
@noinline function scf_filled_tuple!(out, t::Tuple)
    scf_fill!(t[1], parent(t[2]))
    return scf_step!(out, t[1], t[2])
end
scf_scratch_here(x, z, A, o1, o2) =
    sum(abs2, scf_filled_here!(o1, A, transpose(x))) + sum(abs2, scf_filled_here!(o2, z, transpose(x)))
scf_scratch_there(x, z, A, o1, o2) =
    sum(abs2, scf_filled_there!(o1, A, transpose(x))) + sum(abs2, scf_filled_there!(o2, z, transpose(x)))
scf_scratch_tuple(x, z, A, o1, o2) =
    sum(abs2, scf_filled_tuple!(o1, (A, transpose(x)))) + sum(abs2, scf_filled_tuple!(o2, (z, transpose(x))))

function scf_scratch_grad(f)
    x = [cos(2i + j) for i in 1:9, j in 1:7]
    z = [cos(i - j) for i in 1:9, j in 1:7]
    A = [sin(i + 3j) for i in 1:9, j in 1:7]
    o1, o2, dx = zeros(9, 9), zeros(9, 9), zero(x)
    scf_grad!(dx, zero(z), zero(o1), zero(o2), f, x, z, A, o1, o2)
    return dx, x
end

# Decision 1bz5l37: such a program raises. Without the check on what the copies prove, all
# three lost the derivative that went through `A` with no error. From Julia 1.11 on the
# tuple of the first two is gone before the proof runs, with or without the copies, and `A`
# is a plain `Const` argument that the program writes (docs/src/faq.md, "Activity of
# temporary storage").
@testset "Const matrix used as temporary storage still raises: $f" for f in (
        scf_scratch_here, scf_scratch_there, scf_scratch_tuple,
    )
    (f === scf_scratch_tuple || VERSION < v"1.11-") && @test_throws SCFStorageError scf_scratch_grad(f)
end

# The matrix is filled where its `readonly` argument does not say so: through `vec`, whose
# `reshape` has a custom rule that returns a second array with the same elements, and by a
# function with a custom rule. The copy of the matrix holds the derivative of what is
# written, so it has to stay.
@noinline function scf_sum(a, b)
    s = 0.0
    for i in eachindex(b)
        s += a[i] * b[i]
    end
    return s
end
@noinline scf_vec_tuple(t::Tuple) = (scf_fill!(vec(t[1]), t[2]); scf_sum(t[1], t[2]))
scf_scratch_vec(x, z, A, o1, o2) = scf_vec_tuple((A, x)) + scf_vec_tuple((z, x))
@noinline function scf_rule_fill!(a, b)
    for i in eachindex(b)
        a[i] = 2 * b[i]
    end
    return nothing
end
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfigWidth{1}, f::Const{typeof(scf_rule_fill!)}, ::Type{<:Const}, a::Annotation, b::Annotation,
    )
    f.val(a.val, b.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(scf_rule_fill!)}, ::Type{<:Const}, tape, a::Annotation, b::Annotation,
    )
    if !(a isa Const) && !(b isa Const)
        b.dval .+= 2 .* a.dval
        fill!(a.dval, 0)
    end
    return (nothing, nothing)
end
@noinline scf_ruled(h) = (scf_rule_fill!(h[][1], h[][2]); scf_sum(h[][1], h[][2]))
scf_scratch_rule(x, z, A, o1, o2) = scf_ruled(Ref((A, x))) + scf_ruled(Ref((z, x)))
@noinline scf_ruled_args(args::Vararg{Any, N}) where {N} = scf_ruled(Ref(args))
scf_scratch_rule_args(x, z, A, o1, o2) = scf_ruled_args(A, x) + scf_ruled_args(z, x)

@testset "Const matrix filled by a custom rule keeps its derivative: $f" for f in (
        scf_scratch_vec, scf_scratch_rule, scf_scratch_rule_args,
    )
    dx, x = scf_scratch_grad(f)
    @test dx ≈ 8 * x rtol = 1.0e-10
end

# `copyto!` of the constant array's elements, as a concatenation into a buffer makes them: a
# `memmove` out of the array, which only reads it. The proof took it for a use that needs a
# shadow, so the array got a zero-filled copy on every call.
@noinline scf_copy!(out, off, a) = (copyto!(out, off + 1, a, 1, length(a)); nothing)
@noinline function scf_columns!(out, t::Tuple)
    scf_copy!(out, 0, t[1])
    scf_copy!(out, length(t[1]), t[2])
    return out
end
@noinline function scf_paired(out)
    n = length(out) ÷ 2
    s = 0.0
    for i in 1:n
        s += out[i] * out[n + i]
    end
    return s
end
# `o2` holds `2x`, so the gradient is twice what stands beside it.
scf_columns(x, z, A, o1, o2) = (scf_fill!(o2, x); scf_paired(scf_columns!(o1, (o2, A))))
# Active data takes the place of the constant array in a second call.
scf_columns_two(x, z, A, o1, o2) = scf_columns(x, z, A, o1, o2) + scf_paired(scf_columns!(o1, (o2, z)))
@noinline scf_columns_of!(out, h) = scf_columns!(out, h[])
scf_columns_ref(x, z, A, o1, o2) = (scf_fill!(o2, x); scf_paired(scf_columns_of!(o1, Ref((A, o2)))))

@testset "Const vector that copyto! reads: $f" for f in (scf_columns, scf_columns_two, scf_columns_ref)
    bytes = Int[]
    for n in (24, 1024)
        x, z, A = [sin(i) for i in 1:n], [cos(2i) for i in 1:n], [2 + cos(i) for i in 1:n]
        A0 = copy(A)
        dx, dz, o1, o2 = zero(x), zero(z), zeros(2n), zeros(n)
        d1, d2 = zero(o1), zero(o2)
        scf_grad!(dx, dz, d1, d2, f, x, z, A, o1, o2)
        beside = f === scf_columns_two ? A0 + z : A0
        @test dx ≈ 2 * beside rtol = 1.0e-10
        @test dz ≈ (f === scf_columns_two ? 2 * x : zero(x)) rtol = 1.0e-10
        # The array is its own shadow, so a derivative of the copy's source would show here.
        @test A == A0
        push!(bytes, scf_bytes(dx, dz, d1, d2, f, x, z, A, o1, o2))
        tangent = autodiff(
            Forward, Const(f), Duplicated(x, copy(z)), Const(z), Const(A),
            Duplicated(o1, zero(o1)), Duplicated(o2, zero(o2))
        )[1]
        @test tangent ≈ 2 * dot(beside, z) rtol = 1.0e-10
        @test A == A0
    end
    @test bytes[1] == bytes[2]
end

# The array holds differentiated values when `copyto!` reads it.
@noinline scf_columns_filled!(out, t::Tuple) = (scf_fill!(t[1], t[2]); scf_columns!(out, (t[2], t[1])))
@noinline scf_columns_copied!(out, t::Tuple) = (scf_copy!(t[1], 0, t[2]); scf_columns!(out, (t[2], t[1])))
scf_scratch_columns(x, z, A, o1, o2) = scf_paired(scf_columns_filled!(o1, (A, x)))
scf_scratch_columns_copied(x, z, A, o1, o2) = scf_paired(scf_columns_copied!(o1, (A, x)))
scf_scratch_columns_before(x, z, A, o1, o2) = (scf_fill!(A, x); scf_paired(scf_columns!(o1, (x, A))))

@testset "Const vector used as temporary storage of copyto! still raises: $f" for f in (
        scf_scratch_columns, scf_scratch_columns_copied, scf_scratch_columns_before,
    )
    x, z, A = [sin(i) for i in 1:24], [cos(2i) for i in 1:24], ones(24)
    o1, o2, dx = zeros(48), zeros(24), zero(x)
    @test_throws SCFStorageError scf_grad!(dx, zero(z), zero(o1), zero(o2), f, x, z, A, o1, o2)
end
