using Enzyme, LinearAlgebra, SparseArrays, Test
using Enzyme: EnzymeRules

# A custom rule that reads a `Const` argument's data in its reverse pass copies that data in
# its augmented pass when `overwritten(config)` says it may change in between. A later write
# of differentiable data into a `Duplicated` buffer cannot reach memory a `Const` argument
# leads to when no other argument reaches that memory, which `autodiff` checks before each
# call (repair `const_origin_rule_arguments`; test/const_origin_writes.jl covers libEnzyme's
# own caches). Enzyme's sparse `mul!` rule copied its `Const` matrix on every gradient.

# A struct of arrays, passed to the rule by reference as `SparseMatrixCSC` is.
struct RAWeights
    w::Vector{Float64}
    s::Vector{Float64}
end

const RA_FLAGS = Ref{Any}(nothing)
# The flags of every call, for code that calls the rule more than once.
const RA_ALL_FLAGS = Any[]

# y .= g.w .* g.s .* x
@noinline function ra_scale!(y::Vector{Float64}, g::RAWeights, x::Vector{Float64})
    @inbounds for i in eachindex(y)
        y[i] = g.w[i] * g.s[i] * x[i]
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        config, ::Const{typeof(ra_scale!)}, ::Type{<:Const}, y::Duplicated, g::Const, x::Duplicated,
    )
    RA_FLAGS[] = EnzymeRules.overwritten(config)
    push!(RA_ALL_FLAGS, EnzymeRules.overwritten(config))
    ra_scale!(y.val, g.val, x.val)
    saved = EnzymeRules.overwritten(config)[3] ? RAWeights(copy(g.val.w), copy(g.val.s)) : nothing
    return EnzymeRules.AugmentedReturn(nothing, nothing, saved)
end

function EnzymeRules.reverse(
        config, ::Const{typeof(ra_scale!)}, ::Type{<:Const}, saved, y::Duplicated, g::Const,
        x::Duplicated,
    )
    w = saved === nothing ? g.val : saved
    @inbounds for i in eachindex(y.val)
        x.dval[i] += w.w[i] * w.s[i] * y.dval[i]
        y.dval[i] = 0.0
    end
    return (nothing, nothing, nothing)
end

@noinline ra_step!(y, g, x) = (ra_scale!(y, g, x); y)

# The product, then a store of differentiable numbers into another `Duplicated` buffer.
@noinline function ra_fill!(y, z, g, x)
    ra_step!(y, g, x)
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

function ra_sq(z)
    s = 0.0
    @inbounds for i in eachindex(z)
        s += z[i]^2
    end
    return s
end

ra_loss(x, g, y, z) = (ra_fill!(y, z, g, x); ra_sq(z))

# The same, with a store of a constant into an integer counter after the product: that
# store goes through a constant pointer, and may write what the rule reads.
@noinline function ra_fill_count!(y, z, g, x, n)
    ra_step!(y, g, x)
    n[1] += 1
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

ra_loss_count(x, g, y, z, n) = (ra_fill_count!(y, z, g, x, n); ra_sq(z))

# The same, with a later write of a number into g.w through a pointer loaded from a tuple
# (or a vector of tuples) that also holds the active x: a pointer into a `Const` argument's
# memory that is not itself an argument.
@noinline function ra_poke_tuple!(t::Tuple)
    @inbounds t[1].w[1] = 5.0
    return nothing
end

@noinline function ra_poke_vector!(ts::Vector)
    @inbounds ts[1][1].w[1] = 5.0
    return nothing
end

@noinline function ra_fill_poke_tuple!(y, z, g, x)
    ra_step!(y, g, x)
    ra_poke_tuple!((g, x))
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

@noinline function ra_fill_poke_vector!(y, z, g, x)
    ra_step!(y, g, x)
    ra_poke_vector!([(g, x)])
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

ra_loss_poke_tuple(x, g, y, z) = (ra_fill_poke_tuple!(y, z, g, x); ra_sq(z))
ra_loss_poke_vector(x, g, y, z) = (ra_fill_poke_vector!(y, z, g, x); ra_sq(z))

# d/dx of sum((w .* s .* x .+ 0.1) .^ 2)
ra_reference(x, w, s) = 2 .* w .* s .* (w .* s .* x .+ 0.1)

function ra_gradient(f, x, g, extra...; mode = Reverse)
    n = length(x)
    y, z, dy, dz, dx = zeros(n), zeros(n), zeros(n), zeros(n), zero(x)
    Enzyme.autodiff(mode, f, Active, Duplicated(x, dx), Const(g), Duplicated(y, dy), Duplicated(z, dz), extra...)
    return dx
end

# A by-reference immutable read from a mutable object that the loop rewrites after each
# call: its bytes reach the rule's reverse pass from the tape, so only what it refers to
# could have changed, and here it refers to nothing.
mutable struct RAHolder
    t::NTuple{4, Float64}
end

# The flags of every call: the last call of the loop has no write after it.
const RA_TUPLE_FLAGS = Any[]

@noinline ra_tdot(t::NTuple{4, Float64}, x::Vector{Float64}) =
    t[1] * x[1] + t[2] * x[2] + t[3] * x[3] + t[4] * x[4]

function EnzymeRules.augmented_primal(
        config, ::Const{typeof(ra_tdot)}, ::Type{<:Active}, t::Const, x::Duplicated,
    )
    push!(RA_TUPLE_FLAGS, EnzymeRules.overwritten(config))
    primal = EnzymeRules.needs_primal(config) ? ra_tdot(t.val, x.val) : nothing
    saved = EnzymeRules.overwritten(config)[2] ? t.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, saved)
end

function EnzymeRules.reverse(
        config, ::Const{typeof(ra_tdot)}, dret::Active, saved, t::Const, x::Duplicated,
    )
    tv = saved === nothing ? t.val : saved
    for i in 1:4
        x.dval[i] += tv[i] * dret.val
    end
    return (nothing, nothing)
end

function ra_tloop(x, h)
    s = 0.0
    for k in 1:3
        h.t = (1.0 * k, 2.0 * k, 3.0 * k, 4.0 * k)
        s += ra_tdot(h.t, x)
    end
    return s
end

@testset "A custom rule's Const argument and later writes of differentiable data" begin
    n = 8
    x = collect(range(0.5, 1.5; length = n))
    w, s = collect(range(1.0, 2.0; length = n)), collect(range(0.3, 0.9; length = n))
    reference = ra_reference(x, w, s)

    @testset "not overwritten: the arrays a Const struct holds" begin
        RA_FLAGS[] = nothing
        @test ra_gradient(ra_loss, x, RAWeights(copy(w), copy(s))) ≈ reference
        @test !RA_FLAGS[][3]
    end

    @testset "overwritten: the Const struct holds the buffer written later" begin
        # g.w is z, which the function overwrites after the call: the check finds the
        # overlap and runs the ordinary derivative, which keeps the copy.
        y, z, dy, dz, dx = zeros(n), copy(w), zeros(n), zeros(n), zero(x)
        g = RAWeights(z, copy(s))
        RA_FLAGS[] = nothing
        Enzyme.autodiff(Reverse, ra_loss, Active, Duplicated(x, dx), Const(g), Duplicated(y, dy), Duplicated(z, dz))
        @test RA_FLAGS[][3]
        @test dx ≈ reference
    end

    @testset "overwritten: a later write of something other than differentiable data" begin
        RA_FLAGS[] = nothing
        @test ra_gradient(ra_loss_count, x, RAWeights(copy(w), copy(s)), Const([0])) ≈ reference
        @test RA_FLAGS[][3]
    end

    @testset "overwritten: a later write into the Const struct's array through a $(nameof(f))" for f in
        (ra_loss_poke_tuple, ra_loss_poke_vector)
        # The write goes through a pointer the tuple holds beside the active x; the gradient
        # needs the w the product read.
        g = RAWeights(copy(w), copy(s))
        RA_FLAGS[] = nothing
        @test ra_gradient(f, x, g) ≈ reference
        @test RA_FLAGS[][3]
        @test g.w[1] == 5.0
    end

    @testset "overwritten: runtime activity" begin
        RA_FLAGS[] = nothing
        @test ra_gradient(ra_loss, x, RAWeights(copy(w), copy(s)); mode = set_runtime_activity(Reverse)) ≈ reference
        @test RA_FLAGS[][3]
    end

    @testset "overwritten: split mode" begin
        g = RAWeights(copy(w), copy(s))
        y, z, dy, dz, dx = zeros(n), zeros(n), zeros(n), zeros(n), zero(x)
        fwd, rev = Enzyme.autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(ra_loss)}, Active,
            Duplicated{Vector{Float64}}, Const{RAWeights}, Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}},
        )
        RA_FLAGS[] = nothing
        tape, _, _ = fwd(Const(ra_loss), Duplicated(x, dx), Const(g), Duplicated(y, dy), Duplicated(z, dz))
        rev(Const(ra_loss), Duplicated(x, dx), Const(g), Duplicated(y, dy), Duplicated(z, dz), 1.0, tape)
        @test RA_FLAGS[][3]
        @test dx ≈ reference
    end

    @testset "a by-reference immutable rewritten after each call" begin
        x4 = [0.5, 1.0, 1.5, 2.0]
        dx4 = zero(x4)
        empty!(RA_TUPLE_FLAGS)
        Enzyme.autodiff(Reverse, ra_tloop, Active, Duplicated(x4, dx4), Const(RAHolder((0.0, 0.0, 0.0, 0.0))))
        @test dx4 ≈ [6.0, 12.0, 18.0, 24.0]
        @test length(RA_TUPLE_FLAGS) == 3
        @test !any(flags[2] for flags in RA_TUPLE_FLAGS)
    end
end

# Enzyme's sparse `mul!` rule with a `Const` matrix, reached through a `@noinline` step and
# followed by a write to a separate differentiable buffer.
@noinline ra_apply!(c, A, x) = (mul!(c, A, x); c)

@noinline function ra_sparse_step!(c1, c2, A, x)
    ra_apply!(c1, A, x)
    @inbounds for i in eachindex(c1, c2)
        c2[i] = c1[i] + 0.1
    end
    return nothing
end

ra_sparse_loss(x, A, c1, c2) = (ra_sparse_step!(c1, c2, A, x); ra_sq(c2))

function ra_sparse_gradient!(dx, x, A, c1, c2, d1, d2)
    fill!(dx, 0.0)
    fill!(d1, 0.0)
    fill!(d2, 0.0)
    Enzyme.autodiff(Reverse, ra_sparse_loss, Active, Duplicated(x, dx), Const(A), Duplicated(c1, d1), Duplicated(c2, d2))
    return nothing
end

@testset "Sparse mul! with a Const matrix and a later differentiable write" begin
    A = sparse([k <= d < k + 7 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
    x = collect(range(0.1, 1.0; length = 60))
    c1, c2, d1, d2, dx = zeros(40), zeros(40), zeros(40), zeros(40), zero(x)
    ra_sparse_gradient!(dx, x, A, c1, c2, d1, d2)
    @test dx ≈ A' * (2 .* (A * x .+ 0.1))
    ra_sparse_gradient!(dx, x, A, c1, c2, d1, d2)
    # No copy of the matrix (colptr, rowval and nzval) per gradient.
    @test (@allocated ra_sparse_gradient!(dx, x, A, c1, c2, d1, d2)) == 0

    @testset "the matrix's values are the buffer written later" begin
        # nzval is c2, which the step overwrites after the product: the ordinary derivative.
        B = SparseMatrixCSC(40, 40, collect(1:41), collect(1:40), zeros(40))
        z = collect(range(1.0, 2.0; length = 40))
        B.nzval .= z
        y, dy, dz, dx2 = zeros(40), zeros(40), zeros(40), zeros(40)
        x2 = collect(range(0.1, 1.0; length = 40))
        Enzyme.autodiff(Reverse, ra_sparse_loss, Active, Duplicated(x2, dx2), Const(B), Duplicated(y, dy), Duplicated(B.nzval, dz))
        @test dx2 ≈ 2 .* z .* (z .* x2 .+ 0.1)
    end
end

# The same shapes with the `Const` struct inline in a tuple beside the active x: the rule
# receives it as `Const` (repair `constant_rule_arguments`), and what the struct refers to is
# reached from a `Const` argument alone, which the check before each call covers.
@noinline function ra_tuple_fill!(caches::Tuple, ops::Tuple)
    ra_step!(caches[1], ops...)
    y, z = caches
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

ra_tuple_loss(x, g, y, z) = (ra_tuple_fill!((y, z), (g, x)); ra_sq(z))

# A write of a number into g.w through the tuple's own field after the product.
@noinline function ra_tuple_fill_poke!(caches::Tuple, ops::Tuple)
    ra_step!(caches[1], ops...)
    @inbounds ops[1].w[1] = 5.0
    y, z = caches
    @inbounds for i in eachindex(y, z)
        z[i] = y[i] + 0.1
    end
    return nothing
end

ra_tuple_loss_poke(x, g, y, z) = (ra_tuple_fill_poke!((y, z), (g, x)); ra_sq(z))

# Two products in a loop: the second call of the rule may write what the first one read.
@noinline function ra_tuple_loop!(caches::Tuple, ops::Tuple)
    y, z = caches
    fill!(z, 0.0)
    for k in 1:2
        ra_step!(y, ops...)
        @inbounds for i in eachindex(y, z)
            z[i] += k * (y[i] + 0.1)
        end
    end
    return nothing
end

ra_tuple_loop_loss(x, g, y, z) = (ra_tuple_loop!((y, z), (g, x)); ra_sq(z))

@noinline ra_sparse_tuple_step!(caches::Tuple, ops::Tuple) = (ra_sparse_step!(caches..., ops...); nothing)
ra_sparse_tuple_loss(x, A, c1, c2) = (ra_sparse_tuple_step!((c1, c2), (A, x)); ra_sq(c2))

@noinline function ra_sparse_tuple_fill!(caches::Tuple, ops::Tuple)
    ra_apply!(caches[1], ops...)
    c1, c2 = caches
    @inbounds for i in eachindex(c1, c2)
        c2[i] = c1[i] + 0.1
    end
    return nothing
end

ra_sparse_tuple_fill_loss(x, A, c1, c2) = (ra_sparse_tuple_fill!((c1, c2), (A, x)); ra_sq(c2))

function ra_sparse_tuple_gradient!(dx, x, A, c1, c2, d1, d2)
    fill!(dx, 0.0)
    fill!(d1, 0.0)
    fill!(d2, 0.0)
    Enzyme.autodiff(Reverse, ra_sparse_tuple_fill_loss, Active, Duplicated(x, dx), Const(A), Duplicated(c1, d1), Duplicated(c2, d2))
    return nothing
end

@testset "A Const struct inline in a tuple beside an active array" begin
    n = 8
    x = collect(range(0.5, 1.5; length = n))
    w, s = collect(range(1.0, 2.0; length = n)), collect(range(0.3, 0.9; length = n))
    reference = ra_reference(x, w, s)

    @testset "not overwritten" begin
        RA_FLAGS[] = nothing
        @test ra_gradient(ra_tuple_loss, x, RAWeights(copy(w), copy(s))) ≈ reference
        @test !RA_FLAGS[][3]
    end

    @testset "overwritten: the Const struct holds the buffer written later" begin
        y, z, dy, dz, dx = zeros(n), copy(w), zeros(n), zeros(n), zero(x)
        g = RAWeights(z, copy(s))
        RA_FLAGS[] = nothing
        Enzyme.autodiff(Reverse, ra_tuple_loss, Active, Duplicated(x, dx), Const(g), Duplicated(y, dy), Duplicated(z, dz))
        @test RA_FLAGS[][3]
        @test dx ≈ reference
    end

    @testset "overwritten: a later write through the tuple's field" begin
        g = RAWeights(copy(w), copy(s))
        RA_FLAGS[] = nothing
        @test ra_gradient(ra_tuple_loss_poke, x, g) ≈ reference
        @test RA_FLAGS[][3]
        @test g.w[1] == 5.0
    end

    @testset "two products in a loop" begin
        # d/dx of sum((3 (w s x + 0.1))^2)
        empty!(RA_ALL_FLAGS)
        @test ra_gradient(ra_tuple_loop_loss, x, RAWeights(copy(w), copy(s))) ≈ 9 .* reference
        # This rule declares nothing about what its primal writes (`rule_primal_writes`), so
        # for the first product its call in the next iteration may write the struct's arrays.
        @test any(flags -> flags[3], RA_ALL_FLAGS)
    end

    @testset "sparse mul!" begin
        A = sparse([k <= d < k + 7 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
        x60 = collect(range(0.1, 1.0; length = 60))
        c1, c2, d1, d2, dx = zeros(40), zeros(40), zeros(40), zeros(40), zero(x60)
        ra_sparse_tuple_gradient!(dx, x60, A, c1, c2, d1, d2)
        @test dx ≈ A' * (2 .* (A * x60 .+ 0.1))
        ra_sparse_tuple_gradient!(dx, x60, A, c1, c2, d1, d2)
        # Twice as many stored values, the same shape.
        A2 = sparse([k <= d < k + 14 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
        ra_sparse_tuple_gradient!(dx, x60, A2, c1, c2, d1, d2)
        @test dx ≈ A2' * (2 .* (A2 * x60 .+ 0.1))
        # No copy of the matrix: what a gradient allocates does not grow with it. Julia 1.12
        # keeps the array of the matrix's three references that it passes beside it for the
        # rule's reverse pass (32 bytes).
        small = @allocated ra_sparse_tuple_gradient!(dx, x60, A, c1, c2, d1, d2)
        large = @allocated ra_sparse_tuple_gradient!(dx, x60, A2, c1, c2, d1, d2)
        @test small == large
        @test small <= 32
    end
end

# The matrix reached from a vararg tuple of `Const` contexts, with `mul!` inline in the
# function `autodiff` calls, as ReactiveKernels calls a generated program. Julia 1.12 builds
# that tuple on the stack field by field and passes the matrix's bytes as a pointer into it,
# its sizes as integers beside the pointers.
function ra_sparse_contexts_loss(x, c, contexts::Vararg{Any, N}) where {N}
    bound = getfield(contexts, 1)
    mul!(c, bound.A, x, true, false)
    @inbounds for i in eachindex(c)
        c[i] = c[i] + 0.1
    end
    return ra_sq(c)
end

# The same, then a write that doubles the matrix's own values, which activity analysis holds
# constant: the product's rule must keep its copy of the matrix.
function ra_sparse_contexts_poke_loss(x, c, contexts::Vararg{Any, N}) where {N}
    bound = getfield(contexts, 1)
    mul!(c, bound.A, x, true, false)
    nz = bound.A.nzval
    @inbounds for i in eachindex(nz)
        nz[i] = 2 * nz[i]
    end
    @inbounds for i in eachindex(c)
        c[i] = c[i] + 0.1
    end
    return ra_sq(c)
end

function ra_sparse_contexts_gradient!(f, dx, x, c, dc, bound, cache)
    fill!(dx, 0.0)
    fill!(dc, 0.0)
    Enzyme.autodiff(Reverse, f, Active, Duplicated(x, dx), Duplicated(c, dc), Const(bound), Const(cache))
    return nothing
end

@testset "A Const matrix in a vararg tuple of constant contexts" begin
    A = sparse([k <= d < k + 7 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
    A2 = sparse([k <= d < k + 14 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
    x60 = collect(range(0.1, 1.0; length = 60))
    t, y = collect(range(0.0, 1.0; length = 40)), collect(range(1.0, 2.0; length = 40))
    cache = (zeros(3), zeros(3))
    c, dc, dx = zeros(40), zeros(40), zero(x60)
    bound, bound2 = (; t, A, y), (; t, A = A2, y)
    ra_sparse_contexts_gradient!(ra_sparse_contexts_loss, dx, x60, c, dc, bound, cache)
    @test dx ≈ A' * (2 .* (A * x60 .+ 0.1))
    ra_sparse_contexts_gradient!(ra_sparse_contexts_loss, dx, x60, c, dc, bound2, cache)
    @test dx ≈ A2' * (2 .* (A2 * x60 .+ 0.1))
    # No copy of the matrix: what a gradient allocates does not grow with it, and stays below
    # one copy of its values. On Julia 1.10 the call of the derivative boxes the tuples it is
    # passed (160 bytes).
    small = @allocated ra_sparse_contexts_gradient!(ra_sparse_contexts_loss, dx, x60, c, dc, bound, cache)
    large = @allocated ra_sparse_contexts_gradient!(ra_sparse_contexts_loss, dx, x60, c, dc, bound2, cache)
    @test small == large
    @test small < sizeof(A.nzval)

    @testset "overwritten: a later write into the matrix's values" begin
        B = copy(A)
        ra_sparse_contexts_gradient!(ra_sparse_contexts_poke_loss, dx, x60, c, dc, (; t, A = B, y), cache)
        @test B.nzval == 2 .* A.nzval
        @test dx ≈ A' * (2 .* (A * x60 .+ 0.1))
    end
end

# Enzyme's sparse `mul!` rule run again later in the gradient, as in a loop. SparseArrays'
# `mul!(C, A, B, α, β)` writes only the elements of `C` (`rule_primal_writes`), so a later
# product into an active array cannot overwrite the `Const` matrix an earlier one read.
@noinline function ra_sparse_loop!(c1, c2, A, x)
    fill!(c2, 0.0)
    for k in 1:2
        ra_apply!(c1, A, x)
        @inbounds for i in eachindex(c1, c2)
            c2[i] += k * (c1[i] + 0.1)
        end
    end
    return nothing
end

ra_sparse_loop_loss(x, A, c1, c2) = (ra_sparse_loop!(c1, c2, A, x); ra_sq(c2))

@noinline ra_sparse_tuple_loop!(caches::Tuple, ops::Tuple) = (ra_sparse_loop!(caches..., ops...); nothing)
ra_sparse_tuple_loop_loss(x, A, c1, c2) = (ra_sparse_tuple_loop!((c1, c2), (A, x)); ra_sq(c2))

function ra_sparse_loop_gradient!(f, dx, x, A, c1, c2, d1, d2)
    fill!(dx, 0.0)
    fill!(d1, 0.0)
    fill!(d2, 0.0)
    Enzyme.autodiff(Reverse, f, Active, Duplicated(x, dx), Const(A), Duplicated(c1, d1), Duplicated(c2, d2))
    return nothing
end

# The second product writes the matrix's own values, through `A.nzval`, which activity
# analysis holds constant: the first product's rule must keep its copy of `A`.
@noinline function ra_sparse_overwrite!(c1, c2, A, B, x)
    ra_apply!(c1, A, x)
    @inbounds for i in eachindex(c1, c2)
        c2[i] = c1[i] + 0.1
    end
    ra_apply!(A.nzval, B, x)
    return nothing
end

ra_sparse_overwrite_loss(x, A, B, c1, c2) = (ra_sparse_overwrite!(c1, c2, A, B, x); ra_sq(c2))

# The same through a merge of the matrix's values with another buffer. With a `Const`
# buffer the merge holds only constant data, and the first product's rule must keep its
# copy of `A`. With a `Duplicated` buffer the merge is a mixed-activity site that stores
# values carrying derivatives into the `Const` matrix and passes it to a call that may read
# them, which dogfood rejects (repair `const_storage_error`).
@noinline function ra_sparse_overwrite_merge!(c1, c2, c3, A, B, x, flag)
    ra_apply!(c1, A, x)
    @inbounds for i in eachindex(c1, c2)
        c2[i] = c1[i] + 0.1
    end
    ra_apply!(flag ? A.nzval : c3, B, x)
    return nothing
end

ra_sparse_overwrite_merge_loss(x, A, B, c1, c2, c3, flag) =
    (ra_sparse_overwrite_merge!(c1, c2, c3, A, B, x, flag); ra_sq(c2))

# Each iteration multiplies by another `Const` matrix. Julia passes both through the same
# stack slot (on 1.12 the slot of their inline references), refilled before each product
# with a different value, which must not count as leaving the slot unchanged: the first
# product's derivative must read the first matrix.
@noinline function ra_sparse_each!(c1, c2, Ms::Tuple, x)
    fill!(c2, 0.0)
    for k in 1:2
        ra_apply!(c1, Ms[k], x)
        @inbounds for i in eachindex(c1, c2)
            c2[i] += k * c1[i]
        end
    end
    return nothing
end

ra_sparse_each_loss(x, A, B, c1, c2) = (ra_sparse_each!(c1, c2, (A, B), x); ra_sq(c2))

@testset "Sparse mul! with a Const matrix run again later" begin
    A = sparse([k <= d < k + 7 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
    x = collect(range(0.1, 1.0; length = 60))
    # d/dx of sum((3 (A x + 0.1))^2)
    reference = 9 .* (A' * (2 .* (A * x .+ 0.1)))
    @test Enzyme.Compiler.rule_primal_writes(
        Tuple{typeof(mul!), Vector{Float64}, SparseMatrixCSC{Float64, Int}, Vector{Float64}, Bool, Bool},
    ) == (2,)

    # Twice as many stored values, the same shape.
    A2 = sparse([k <= d < k + 14 ? 1.0 + 0.01 * k : 0.0 for k in 1:40, d in 1:60])
    @testset "$(nameof(f))" for f in (ra_sparse_loop_loss, ra_sparse_tuple_loop_loss)
        c1, c2, d1, d2, dx = zeros(40), zeros(40), zeros(40), zeros(40), zero(x)
        ra_sparse_loop_gradient!(f, dx, x, A, c1, c2, d1, d2)
        @test dx ≈ reference
        ra_sparse_loop_gradient!(f, dx, x, A, c1, c2, d1, d2)
        ra_sparse_loop_gradient!(f, dx, x, A2, c1, c2, d1, d2)
        @test dx ≈ 9 .* (A2' * (2 .* (A2 * x .+ 0.1)))
        # No copy of the matrix in either product: what a gradient allocates (the loop's own
        # tape) does not grow with the matrix.
        small = @allocated ra_sparse_loop_gradient!(f, dx, x, A, c1, c2, d1, d2)
        large = @allocated ra_sparse_loop_gradient!(f, dx, x, A2, c1, c2, d1, d2)
        @test small == large
        @test small < sizeof(A.nzval)
    end

    nz = nnz(A)
    B = sparse([k <= d < k + 3 ? 0.5 : 0.0 for k in 1:nz, d in 1:60])
    # Before the second product overwrites them, the gradient reads the matrix's values.
    expected = A' * (2 .* (A * x .+ 0.1))

    @testset "the second product writes the matrix's values" begin
        A2 = copy(A)
        c1, c2, d1, d2, dx = zeros(40), zeros(40), zeros(40), zeros(40), zero(x)
        Enzyme.autodiff(
            Reverse, ra_sparse_overwrite_loss, Active, Duplicated(x, dx), Const(A2), Const(B),
            Duplicated(c1, d1), Duplicated(c2, d2),
        )
        @test A2.nzval ≈ B * x
        @test dx ≈ expected
    end

    @testset "the second product writes the matrix's values through a merge" begin
        A2 = copy(A)
        c1, c2, c3, d1, d2, d3, dx = zeros(40), zeros(40), zeros(nz), zeros(40), zeros(40), zeros(nz), zero(x)
        Enzyme.autodiff(
            Reverse, ra_sparse_overwrite_merge_loss, Active, Duplicated(x, dx), Const(A2), Const(B),
            Duplicated(c1, d1), Duplicated(c2, d2), Const(c3), Const(true),
        )
        @test A2.nzval ≈ B * x
        @test dx ≈ expected

        # A merge with an active buffer: the Const matrix is rejected as temporary storage.
        A2 = copy(A)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError Enzyme.autodiff(
            Reverse, ra_sparse_overwrite_merge_loss, Active, Duplicated(x, zero(x)), Const(A2), Const(B),
            Duplicated(c1, d1), Duplicated(c2, d2), Duplicated(c3, d3), Const(true),
        )
        # Passing the matrix with storage for its derivative recovers the gradient.
        A2 = copy(A)
        fill!(dx, 0.0)
        Enzyme.autodiff(
            Reverse, ra_sparse_overwrite_merge_loss, Active, Duplicated(x, dx),
            Duplicated(A2, Enzyme.make_zero(A2)), Const(B),
            Duplicated(c1, zeros(40)), Duplicated(c2, zeros(40)), Duplicated(c3, zeros(nz)), Const(true),
        )
        @test A2.nzval ≈ B * x
        @test dx ≈ expected
    end

    @testset "each product multiplies by another matrix" begin
        A3 = sparse([k <= d < k + 5 ? 0.5 + 0.02 * k : 0.0 for k in 1:40, d in 1:60])
        c1, c2, d1, d2, dx = zeros(40), zeros(40), zeros(40), zeros(40), zero(x)
        Enzyme.autodiff(
            Reverse, ra_sparse_each_loss, Active, Duplicated(x, dx), Const(A), Const(A3),
            Duplicated(c1, d1), Duplicated(c2, d2),
        )
        # d/dx of sum((A x + 2 A3 x)^2)
        @test dx ≈ (A + 2 * A3)' * (2 .* (A * x .+ 2 .* (A3 * x)))
    end
end

# A rule may read more of a `Const` argument than the primal does, here `derivs` in its
# reverse pass. The check before the call has to cover that memory too, although the
# compiled primal code never reads it.
struct RATable
    vals::Vector{Float64}
    derivs::Vector{Float64}
end

# The code that calls the rule loads both fields of the immutable table, to pass it on. It
# passes this one as it is, so nothing but the rule reads `derivs`.
mutable struct RAMutableTable
    vals::Vector{Float64}
    derivs::Vector{Float64}
end

@noinline ra_lookup(x::Float64, t) = @inbounds x * t.vals[1]

function EnzymeRules.augmented_primal(
        config, ::Const{typeof(ra_lookup)}, ::Type{<:Active}, x::Active, t::Const,
    )
    saved = EnzymeRules.overwritten(config)[3] ? copy(t.val.derivs) : nothing
    primal = EnzymeRules.needs_primal(config) ? ra_lookup(x.val, t.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, saved)
end

function EnzymeRules.reverse(
        config, ::Const{typeof(ra_lookup)}, dret::Active, saved, x::Active, t::Const,
    )
    derivs = saved === nothing ? t.val.derivs : saved
    return (dret.val * derivs[1], nothing)
end

@noinline function ra_lookup_loss(x, t, y)
    r = ra_lookup(x[1], t)
    @inbounds for i in eachindex(y)
        y[i] = 7.0 * x[1]
    end
    return r + y[1]
end

# The same, with the rule's call in a function that is not inlined.
@noinline ra_lookup_middle(x, t) = 1.0 * ra_lookup(x, t)
@noinline function ra_lookup_nested_loss(x, t, y)
    r = ra_lookup_middle(x[1], t)
    @inbounds for i in eachindex(y)
        y[i] = 7.0 * x[1]
    end
    return r + y[1]
end

# The same, with the rule's argument made in the differentiated code, in a stack slot.
ra_lookup_slot_loss(x, vals, derivs, y) = ra_lookup_loss(x, RATable(vals, derivs), y)

@testset "a rule's reverse pass reads what its primal does not" begin
    y = [2.0]
    # `derivs` or `vals` may be the buffer that the primal writes after the rule's call.
    for (vals, derivs) in (([2.0], [2.0]), (y, [2.0]), ([2.0], y))
        for (loss, consts) in (
                (ra_lookup_loss, (Const(RATable(vals, derivs)),)),
                (ra_lookup_loss, (Const(RAMutableTable(vals, derivs)),)),
                (ra_lookup_nested_loss, (Const(RAMutableTable(vals, derivs)),)),
                (ra_lookup_slot_loss, (Const(vals), Const(derivs))),
            )
            fill!(y, 2.0)
            dx = [0.0]
            Enzyme.autodiff(
                Reverse, loss, Active, Duplicated([3.0], dx), consts..., Duplicated(y, [0.0]),
            )
            # 2 from the rule and 7 from the store; the rule reads 21 for 2 after the store.
            @test dx == [9.0]
        end
    end
end
