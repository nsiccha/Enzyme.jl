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

# A small function that gets the arrays in a tuple or a struct. It has to stay small enough for
# Julia to inline it, or its caller makes the tuple on the heap. Julia 1.10 and forced bounds
# checks make it too large.
cbc_step!(t) = (t[1] .= t[2] .* t[3][1]; nothing)
cbc_step_tuple!(out, W, a) = (cbc_step!((out, W, a)); nothing)
struct CBCHolder{O, M, A}
    out::O
    W::M
    a::A
end
cbc_step!(h::CBCHolder) = (h.out .= h.W .* h.a[1]; nothing)
cbc_step_struct!(out, W, a) = (cbc_step!(CBCHolder(out, W, a)); nothing)

@testset "Const matrix in a small function: $f! $loss" for f! in (cbc_step_tuple!, cbc_step_struct!), loss in (cbc_apart, cbc_tuple)
    n = 6
    x, W, a, out = sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1)
    dx, da, dout = zero(x), zero(a), zero(out)
    bytes = cbc_bytes(dx, da, dout, loss, f!, x, W, a, out)
    @test dx ≈ cbc_differences(loss, f!, x, W) rtol = 1.0e-6
    if VERSION >= v"1.11-" && Base.JLOptions().check_bounds != 1
        @test bytes == 0
    end
end

# `autodiff_thunk` and `autodiff_deferred` do not check that the `Const` arrays share no memory with
# the others. So `restore_unaliased_operands!` leaves a merge of the destination and a constant array
# as it is there. Base's check must leave none, whatever type the destination has
# (`hide_object_comparisons!`).
function cbc_split!(pair::P, args::Vararg{Any, N}) where {P, N}
    tape, _, _ = pair[1](args...)
    pair[2](args..., 1.0, tape)
    return nothing
end
cbc_deferred!(::Nothing, f, args::Vararg{Any, N}) where {N} = (autodiff_deferred(Reverse, f, Active, args...); nothing)
function cbc_least_bytes(grad!::G, pair::P, args::Vararg{Any, N}) where {G, P, N}
    grad!(pair, args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(grad!(pair, args...)))
    end
    return best
end
cbc_range!(out, W, a) = (out .= W .* a[1] .+ (1:length(a)); nothing)
cbc_adjoint!(out, W, a) = (out' .= W' .* a[1] .+ W'; nothing)

@testset "Const matrix in a dotted expression, $grad!: $f! $loss" for grad! in (cbc_split!, cbc_deferred!),
        f! in (cbc_scaled!, cbc_column!, cbc_added!, cbc_twice!, cbc_range!, cbc_adjoint!), loss in (cbc_apart, cbc_tuple)

    bytes = map((6, 300)) do n
        x, W, a, out = sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1)
        dx = zero(x)
        args = (Const(loss), Const(f!), Duplicated(x, dx), Const(W), Duplicated(a, zero(a)), Duplicated(out, zero(out)))
        pair = grad! === cbc_split! ?
            autodiff_thunk(ReverseSplitNoPrimal, typeof(args[1]), Active, map(typeof, Base.tail(args))...) : nothing
        grad!(pair, args...)
        n == 6 && @test dx ≈ cbc_differences(loss, f!, x, W) rtol = 1.0e-6
        cbc_least_bytes(grad!, pair, args...)
    end
    # Julia 1.10 allocates the returned tuple of `autodiff_deferred`.
    @test bytes[1] == bytes[2] < 8 * 6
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

# The matrix read through a view or as a vector. Enzyme's own broadcast code never copies an
# operand that is an array or a view, so no copy meets the matrix (`override_bc_copyto!`), and
# `vec` only makes another header for the same elements (`reshaped_array`).
cbc_viewed!(out, W, a) = (out .= view(W, :, 1:1) .* a[1]; nothing)
cbc_veced!(out, W, a) = (vec(out) .= vec(W) .* a; nothing)
cbc_view_added!(out, W, a) = (out .+= view(W, :, 1:1) .* a[1] .+ W; nothing)
cbc_vec_twice!(out, W, a) = (vec(out) .= vec(W) .* a .+ view(W, :, 1) .* a[1]; nothing)

@testset "View or vec of a Const matrix in a dotted expression: $f! $loss" for
    f! in (cbc_viewed!, cbc_veced!, cbc_view_added!, cbc_vec_twice!), loss in (cbc_apart, cbc_tuple)

    bytes = map((6, 300)) do n
        x, W, a, out = sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1)
        W0 = copy(W)
        dx, da, dout = zero(x), zero(a), zero(out)
        b = cbc_bytes(dx, da, dout, loss, f!, x, W, a, out)
        @test W == W0
        n == 6 && @test dx ≈ cbc_differences(loss, f!, x, W) rtol = 1.0e-6
        b
    end
    # `vec` allocates its headers.
    @test bytes[1] == bytes[2]
end

cbc_view_filled!(out, W, a) = (cbc_fill!(view(W, :, 1), a); out .= view(W, :, 1:1) .* a[1]; nothing)
cbc_vec_filled!(out, W, a) = (cbc_fill!(vec(W), a); vec(out) .= vec(W) .* a; nothing)
cbc_vec_assigned!(out, W, a) = (vec(W) .= 2 .* a; out .= W .* a[1]; nothing)
cbc_view_assigned!(out, W, a) = (view(W, :, 1) .= 2 .* a; vec(out) .= vec(W) .* a[1]; nothing)
function cbc_vec_loop!(out, W, a)
    cbc_fill!(vec(W), a)
    for i in eachindex(out)
        out[i] = W[i] * a[1]
    end
    return nothing
end
# libEnzyme takes a number for constant that is only stored in the constant matrix, if it looks at
# the store first. It still comes from `a`, also by way of a copy or of an array filled by a call.
cbc_column_plain!(out, W, a) = (view(W, :, 1) .= 2 .* a; out .= W .* a[1]; nothing)
cbc_column_reshaped!(out, W, a) = (view(W, :, 1) .= 2 .* a; out .= reshape(W, :, 1) .* a[1]; nothing)
function cbc_column_looped!(out, W, a)
    view(W, :, 1) .= 2 .* a
    for i in eachindex(out)
        out[i] = vec(W)[i] * a[1]
    end
    return nothing
end
cbc_column_copied!(out, W, a) = (c = copy(a); view(W, :, 1) .= 2 .* c; out .= W .* a[1]; nothing)
function cbc_column_held!(out, W, a)
    c = similar(a)
    cbc_fill!(c, a)
    for i in eachindex(c)
        W[i] = c[i]
    end
    out .= W .* a[1]
    return nothing
end
# The array of the function that the numbers go through, filled in several ways: by a loop,
# through a view, as one of two arrays, by a function with a rule, and by one that returns it.
@inline function cbc_column_through!(c, out, W, a)
    for i in eachindex(c)
        W[i] = c[i]
    end
    out .= W .* a[1]
    return nothing
end
function cbc_column_computed!(out, W, a)
    c = similar(a)
    for i in eachindex(c, a)
        c[i] = 2 * a[i]
    end
    return cbc_column_through!(c, out, W, a)
end
cbc_column_viewed!(out, W, a) = (c = similar(a); cbc_fill!(view(c, :), a); cbc_column_through!(c, out, W, a))
function cbc_column_chosen!(out, W, a)
    c = W[1] > 0 ? zeros(length(a)) : ones(length(a))
    cbc_fill!(c, a)
    return cbc_column_through!(c, out, W, a)
end
@noinline cbc_ruled_fill!(c, a) = (copyto!(c, a); nothing)
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfigWidth{1}, f::Const{typeof(cbc_ruled_fill!)}, ::Type{<:Const}, c, a,
    )
    f.val(c.val, a.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(cbc_ruled_fill!)}, ::Type{<:Const}, tape, c, a,
    )
    if !(c isa Const)
        a isa Const || (a.dval .+= c.dval)
        fill!(c.dval, 0)
    end
    return (nothing, nothing)
end
function EnzymeRules.forward(
        ::EnzymeRules.FwdConfigWidth{1}, f::Const{typeof(cbc_ruled_fill!)}, ::Type{<:Const}, c, a,
    )
    f.val(c.val, a.val)
    c isa Const || (a isa Const ? fill!(c.dval, 0) : copyto!(c.dval, a.dval))
    return nothing
end
cbc_column_ruled!(out, W, a) = (c = similar(a); cbc_ruled_fill!(c, a); cbc_column_through!(c, out, W, a))
# On Julia 1.10 the address of the first number copied is computed as an integer.
function cbc_column_shifted!(out, W, a)
    c = zeros(length(a))
    copyto!(c, 2, a, 2, length(a) - 1)
    return cbc_column_through!(c, out, W, a)
end
# Helpers that put active data into an array they return beside something else: a copy, through an
# address, and as references to arrays.
@noinline cbc_handed(a) = (copy(a), 1)
cbc_column_handed!(out, W, a) = cbc_column_through!(cbc_handed(a)[1], out, W, a)
@noinline function cbc_fill_address!(p, a)
    for i in eachindex(a)
        unsafe_store!(p, 2 * a[i], i)
    end
    return nothing
end
@noinline function cbc_addressed(a)
    c = similar(a)
    GC.@preserve c cbc_fill_address!(pointer(c), a)
    return c, 1
end
cbc_column_addressed!(out, W, a) = cbc_column_through!(cbc_addressed(a)[1], out, W, a)
@noinline cbc_boxed(xs) = (copyto!(similar(xs), xs), 1)
cbc_column_boxed!(out, W, a) = (W[1] = cbc_boxed([a])[1][1][1]; out .= W .* a[1]; nothing)
# Here a function that is only known when the program runs puts it there.
cbc_append!(c, a) = (append!(c, 2 .* a); nothing)
const CBC_APPEND = Ref{Any}(cbc_append!)
@noinline cbc_grown(a) = (c = Float64[]; CBC_APPEND[](c, a); (c, length(a)))
cbc_column_grown!(out, W, a) = cbc_column_through!(cbc_grown(a)[1], out, W, a)
cbc_put!(xs, a) = (push!(xs, 2 .* a); nothing)
const CBC_PUT = Ref{Any}(cbc_put!)
@noinline cbc_listed(a) = (xs = Vector{Float64}[]; CBC_PUT[](xs, a); (copyto!(similar(xs), xs), length(a)))
cbc_column_listed!(out, W, a) = (W[1] = cbc_listed(a)[1][1][1]; out .= W .* a[1]; nothing)
@noinline cbc_pair(a) = (2 .* a, 3 .* a)
cbc_column_paired!(out, W, a) = cbc_column_through!(cbc_pair(a)[1], out, W, a)
# The number is active, and a function that only reads the array gets it first.
@noinline cbc_check(c, y) = ((isfinite(c[1]) && y < 1.0e10) || error("too large"); nothing)
function cbc_column_checked!(out, W, a)
    c = fill(0.5, length(a))
    y = 2 * a[1]
    cbc_check(c, y)
    W[1] = c[1] - y
    out .= W .* a[1]
    return nothing
end
const CBC_COLUMN_SCRATCH = (
    cbc_column_plain!, cbc_column_reshaped!, cbc_column_looped!, cbc_column_copied!, cbc_column_held!,
    cbc_column_computed!, cbc_column_viewed!, cbc_column_chosen!, cbc_column_ruled!, cbc_column_paired!,
    cbc_column_checked!, cbc_column_shifted!, cbc_column_handed!, cbc_column_addressed!, cbc_column_boxed!,
    cbc_column_grown!, cbc_column_listed!,
)
# The caller, or the next call with the same tuple, reads what a call wrote through `vec`.
cbc_after(f!::F, x, W, a, out) where {F} = (cbc_fill!(a, x); cbc_unpack!(f!, (out, W, a)); sum(abs2, W))
@noinline cbc_write_vec!(t) = (cbc_fill!(vec(t[2]), t[3]); nothing)
@noinline cbc_read_vec!(t) = (vec(t[1]) .= vec(t[2]) .* t[3]; nothing)
cbc_two_calls(f!::F, x, W, a, out) where {F} = (
    cbc_fill!(a, x); t = (out, W, a); cbc_write_vec!(t); cbc_read_vec!(t); sum(abs2, out)
)

function cbc_forward(loss::G, f!::F, x, W, a, out) where {G, F}
    return only(autodiff(Forward, Const(loss), Const(f!), Duplicated(x, one.(x)), Const(W), Duplicated(a, zero(a)), Duplicated(out, zero(out))))
end

# A call that gets the matrix through one tuple, writes it through `vec` and reads it back uses
# one shadow for both, so its gradient is right. Any other read misses what was written.
const CBC_VEC_SCRATCH = (cbc_vec_filled!, cbc_vec_assigned!, cbc_vec_loop!)
const CBC_SCRATCH = [
    [(f!, loss) for f! in (cbc_view_filled!, cbc_view_assigned!) for loss in (cbc_apart, cbc_tuple, cbc_after)];
    [(f!, loss) for f! in CBC_VEC_SCRATCH for loss in (cbc_apart, cbc_after)];
    [(f!, loss) for f! in CBC_COLUMN_SCRATCH for loss in (cbc_apart, cbc_tuple)];
    (identity, cbc_two_calls)
]

@testset "Temporary storage through a view or vec raises: $f! $loss" for (f!, loss) in CBC_SCRATCH
    n = 6
    x, a, out = sin.(1.0:n), zeros(n), zeros(n, 1)
    @test_throws CBCStorageError cbc_grad!(zero(x), zero(a), zero(out), loss, f!, x, cbc_matrix(n), a, out)
    @test_throws CBCStorageError cbc_forward(loss, f!, x, cbc_matrix(n), a, out)
end

# What is written holds no derivative, though `a` is active: rounded numbers, signs, the length of `a`,
# numbers of the matrix itself, one of two constants, a value of an inactive type, and an array
# of the function or of a helper that holds constants, also if a copy of it gets active data.
cbc_column_rounded!(out, W, a) = (view(W, :, 1) .= floor.(4 .* a); out .= W .* a[1]; nothing)
cbc_column_signed!(out, W, a) = (view(W, :, 1) .= sign.(a); out .= W .* a[1]; nothing)
function cbc_column_counted!(out, W, a)
    c = [length(a) / i for i in eachindex(a)]
    return cbc_column_through!(c, out, W, a)
end
cbc_column_own!(out, W, a) = (view(W, :, 1) .= 2 .* view(W, :, 1); out .= W .* a[1]; nothing)
@noinline cbc_buffers(a) = (zero(a), fill(2.0, length(a)))
cbc_column_buffered!(out, W, a) = cbc_column_through!(cbc_buffers(a)[2], out, W, a)
@noinline function cbc_weights(a)
    w = Vector{Float64}(undef, 2)
    w[1] = 0.5
    w[2] = 0.25
    return w, length(a)
end
cbc_column_weighted!(out, W, a) = cbc_column_through!(cbc_weights(a)[1], out, W, a)
@noinline cbc_side(x) = x > 0 ? 1.0 : -1.0
cbc_column_sided!(out, W, a) = (W[1] = cbc_side(a[1]); out .= W .* a[1]; nothing)
struct CBCPhase
    v::Float64
end
EnzymeRules.inactive_type(::Type{CBCPhase}) = true
@noinline cbc_phase(x) = CBCPhase(x[1] > 0 ? round(x[2]) : x[2] - x[2])
cbc_column_phased!(out, W, a) = (W[1] = cbc_phase(a).v; out .= W .* a[1]; nothing)
function cbc_column_constant!(out, W, a)
    c = similar(a)
    cbc_fill!(c, view(W, :, 1))
    return cbc_column_through!(c, out, W, a)
end
function cbc_column_kept!(out, W, a)
    c = similar(a)
    cbc_fill!(c, view(W, :, 1))
    d = copy(c)
    cbc_fill!(d, a)
    cbc_column_through!(c, out, W, a)
    out[1] += d[2]
    return nothing
end
struct CBCPhases
    v::NTuple{4, Float64}
end
EnzymeRules.inactive_type(::Type{CBCPhases}) = true
@noinline cbc_phases(x) = CBCPhases((round(x[1]), x[2] - x[2], round(x[3]), 1.0))
cbc_column_phases!(out, W, a) = (p = cbc_phases(a); W[1] = p.v[1] + p.v[4]; out .= W .* a[1]; nothing)
# The active number goes where nothing reads it.
@noinline cbc_first(W) = W[1]
function cbc_column_moved!(out, W, a)
    y = W[2]
    W[3] = 2 * a[1]
    W[1] = y
    out[1] = cbc_first(W) * a[1]
    return nothing
end
const CBC_COLUMN_CONSTANT = (
    cbc_column_rounded!, cbc_column_own!, cbc_column_phased!, cbc_column_phases!, cbc_column_moved!,
    cbc_column_buffered!, cbc_column_weighted!,
    # Julia 1.10 refuses this.
    (VERSION >= v"1.11-" ? (cbc_column_signed!,) : ())...,
)

@testset "Numbers without a derivative in a Const matrix: $f!" for f! in CBC_COLUMN_CONSTANT
    loss = cbc_apart
    n = 6
    x, a, out = sin.(1.0:n), zeros(n), zeros(n, 1)
    dx = zero(x)
    cbc_grad!(dx, zero(a), zero(out), loss, f!, x, cbc_matrix(n), a, out)
    right = cbc_differences(loss, f!, x, cbc_matrix(n))
    @test dx ≈ right rtol = 1.0e-6
    @test cbc_forward(loss, f!, x, cbc_matrix(n), zeros(n), zeros(n, 1)) ≈ sum(right) rtol = 1.0e-6
end

# A rule can give a function a derivative that returns one of two constants.
@noinline cbc_step(x) = x > 0 ? 1.0 : 0.0
function EnzymeRules.forward(config::EnzymeRules.FwdConfigWidth{1}, ::Const{typeof(cbc_step)}, ::Type, x)
    y, dy = cbc_step(x.val), x isa Const ? 0.0 : x.dval
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    return EnzymeRules.needs_primal(config) ? Duplicated(y, dy) : dy
end
cbc_column_stepped!(out, W, a) = (W[1] = cbc_step(a[1]); out .= W .* a[1]; nothing)

@testset "Derivative from a rule in a Const matrix" begin
    n = 6
    @test_throws CBCStorageError cbc_forward(
        cbc_apart, cbc_column_stepped!, sin.(1.0:n), cbc_matrix(n), zeros(n), zeros(n, 1),
    )
end

# The same call again, and the matrix twice in one tuple: right or an error, never wrong.
function cbc_repeated(f!::F, x, W, a, out) where {F}
    cbc_fill!(a, x)
    for _ in 1:3
        cbc_unpack!(f!, (out, W, a))
    end
    return sum(abs2, out)
end
@noinline cbc_read_first!(t) = (s = sum(abs2, t[2]); cbc_fill!(vec(t[2]), t[3]); t[1][1] += s; nothing)
function cbc_carried(f!::F, x, W, a, out) where {F}
    cbc_fill!(a, x)
    fill!(out, 0)
    for _ in 1:3
        cbc_read_first!((out, W, a))
    end
    return sum(abs2, out)
end
@noinline cbc_twice_held!(t) = (cbc_fill!(vec(t[2]), t[3]); vec(t[1]) .= vec(t[4]) .* t[3]; nothing)
cbc_beside(f!::F, x, W, a, out) where {F} = (cbc_fill!(a, x); cbc_twice_held!((out, W, a, W)); sum(abs2, out))

function cbc_gradients(loss::G, f!::F) where {G, F}
    n = 6
    x, dx = sin.(1.0:n), zeros(n)
    cbc_grad!(dx, zeros(n), zeros(n, 1), loss, f!, x, cbc_matrix(n), zeros(n), zeros(n, 1))
    return dx, cbc_forward(loss, f!, x, cbc_matrix(n), zeros(n), zeros(n, 1)), cbc_differences(loss, f!, x, cbc_matrix(n))
end

@testset "Written through vec and read back in one call: $f!" for f! in CBC_VEC_SCRATCH
    reverse, forward, differences = cbc_gradients(cbc_tuple, f!)
    @test reverse ≈ differences rtol = 1.0e-6
    @test forward ≈ sum(differences) rtol = 1.0e-6
end

@testset "Written and read back, right or refused: $f! $loss" for (f!, loss) in (
        (cbc_vec_filled!, cbc_repeated), (identity, cbc_carried), (identity, cbc_beside),
        # Refused, as libEnzyme takes these numbers for active.
        (cbc_column_counted!, cbc_apart), (cbc_column_sided!, cbc_apart), (cbc_column_constant!, cbc_apart),
        (cbc_column_kept!, cbc_apart), (cbc_column_rounded!, cbc_tuple),
    )
    found = try
        cbc_gradients(loss, f!)
    catch err
        err
    end
    @test found isa CBCStorageError ||
        (isapprox(found[1], found[3]; rtol = 1.0e-6) && isapprox(found[2], sum(found[3]); rtol = 1.0e-6))
end

# A matrix that is only written through `vec` in a tuple loses no derivative.
cbc_vec_written!(out, W, a) = (cbc_fill!(vec(W), a); vec(out) .= a .* a[1]; nothing)

@testset "Const matrix only written through vec: $loss" for loss in (cbc_apart, cbc_tuple)
    n = 6
    x, a, out = sin.(1.0:n), zeros(n), zeros(n, 1)
    dx = zero(x)
    cbc_grad!(dx, zero(a), zero(out), loss, cbc_vec_written!, x, cbc_matrix(n), a, out)
    differences = cbc_differences(loss, cbc_vec_written!, x, cbc_matrix(n))
    @test dx ≈ differences rtol = 1.0e-6
    @test cbc_forward(loss, cbc_vec_written!, x, cbc_matrix(n), a, out) ≈ sum(differences) rtol = 1.0e-6
end

# An operand that shares memory with the destination is read before the destination changes.
cbc_reversed(x, w) = (a = 2 .* x; a .= view(a, length(a):-1:1) .* a .+ view(w, :, 1); sum(abs2, a))
cbc_shifted(x, w) = (a = 2 .* x; view(a, 2:length(a)) .= view(a, 1:(length(a) - 1)) .* w[1]; sum(abs2, a))
cbc_shared(x, w) = (a = reshape(2 .* x, :, 1); vec(a) .= view(a, length(a):-1:1) .+ w[2] .* vec(a); sum(abs2, a))

@testset "Operand that overlaps the destination: $f" for f in (cbc_reversed, cbc_shifted, cbc_shared)
    n, h = 6, 1.0e-5
    x, w = sin.(1.0:n), cbc_matrix(n)
    unit(i) = Float64[j == i for j in 1:n]
    differences = [(f(x .+ h .* unit(i), w) - f(x .- h .* unit(i), w)) / 2h for i in 1:n]
    dx = zero(x)
    _, primal = autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Const(w))
    @test primal == f(x, w)
    @test dx ≈ differences rtol = 1.0e-6
    @test [only(autodiff(Forward, f, Duplicated(x, unit(i)), Const(w))) for i in 1:n] ≈ differences rtol = 1.0e-6
    @test w == cbc_matrix(n)
end
