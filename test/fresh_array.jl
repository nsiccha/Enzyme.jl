using Enzyme, Test

# An array that a function allocates and fills with constants is inactive. Where it meets
# an active array, as in `cond ? zeros(n) : x .* 2`, Enzyme needs a shadow for it. That
# raised an EnzymeRuntimeActivityError; the array now gets the zeroed shadow that an
# active allocation has.

fresh_empty(x, e) = sum(abs2, (e ? Float64[] : x .* 2.0))
fresh_literal(x, e) = sum(abs2, (e ? [1.0, 3.0, 5.0] : x .* 2.0) .+ x)
fresh_zeros(x, e) = sum(abs2, (e ? zeros(length(x)) : x .* 2.0) .+ x)
fresh_fill(x, e) = sum(abs2, (e ? fill(3.0, length(x)) : x .* 2.0) .+ x)
fresh_similar(x, e) = sum(abs2, (e ? fill!(similar(x), 1.5) : x .* 2.0) .+ x)
fresh_matrix(x, e) = sum(abs2, (e ? ones(length(x), length(x)) : x .* x') .+ x)
fresh_complex(x, e) = sum(abs2, (e ? ones(ComplexF64, length(x)) : complex.(x, x)) .+ x)
fresh_select(x, e) = sum(abs2, ifelse(e, ones(length(x)), x .* 2.0) .+ x)

# The gradients of the functions above at `x`, for `e == true` and `e == false`.
const FRESH_BRANCHES = (
    (fresh_empty, x -> zero(x), x -> 8.0 .* x),
    (fresh_literal, x -> 2.0 .* (x .+ [1.0, 3.0, 5.0]), x -> 18.0 .* x),
    (fresh_zeros, x -> 2.0 .* x, x -> 18.0 .* x),
    (fresh_fill, x -> 2.0 .* (x .+ 3.0), x -> 18.0 .* x),
    (fresh_similar, x -> 2.0 .* (x .+ 1.5), x -> 18.0 .* x),
    (
        fresh_matrix,
        x -> 2.0 .* length(x) .* (x .+ 1.0),
        x -> 2.0 .* x .* sum(abs2, x .+ 1.0) .+ 2.0 .* (x .+ 1.0) .* sum(abs2, x),
    ),
    (fresh_complex, x -> 2.0 .* (x .+ 1.0), x -> 10.0 .* x),
    (fresh_select, x -> 2.0 .* (x .+ 1.0), x -> 18.0 .* x),
)

function fresh_reverse(f, x, args...)
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(copy(x), dx), map(Const, args)...)
    return dx
end

function fresh_forward(f, x, args...)
    dxs = ntuple(i -> setindex!(zero(x), 1.0, i), length(x))
    res = autodiff(Forward, f, BatchDuplicated(copy(x), dxs), map(Const, args)...)[1]
    return collect(values(res))
end

function fresh_split(f, x, args...)
    dx = zero(x)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(x)},
        map(typeof ∘ Const, args)...,
    )
    tape, _, _ = fwd(Const(f), Duplicated(copy(x), dx), map(Const, args)...)
    rev(Const(f), Duplicated(copy(x), dx), map(Const, args)..., 1.0, tape)
    return dx
end

function fresh_forward_first(f, x, args...)
    dx = [1.0, 0.0, 0.0]
    return autodiff(Forward, f, Duplicated(copy(x), dx), map(Const, args)...)[1]
end

# Enzyme does not recognize every array that a function allocates. Whether it may leave
# the error in place for `f` differentiated by `mode`:
# - Without `--check-bounds=yes`, Julia 1.11 removes part of what initializes the array,
#   and merges its `Memory` behind a second phi. Enzyme gives neither a shadow.
# - With `--check-bounds=yes`, Julia 1.13 leaves the reverse pass of split mode without
#   the matrix that the shadow is made from.
function fresh_may_raise(f, mode)
    if v"1.11-" <= VERSION < v"1.12-"
        return f !== fresh_empty && f !== fresh_select
    end
    return VERSION >= v"1.13-" && f === fresh_matrix && mode === fresh_split
end

# What `mode` returns for the branch `e` of `f`, or `nothing` where Enzyme may leave the
# error in place and does.
function fresh_branch(mode, f, x, e)
    try
        return mode(f, x, e)
    catch err
        raised = err isa Enzyme.Compiler.EnzymeRuntimeActivityError
        (e && raised && fresh_may_raise(f, mode)) || rethrow()
        return nothing
    end
end

@testset "Fresh constant array in a branch" begin
    x = [1.0, 2.0, 4.0]
    @testset "$f" for (f, dtrue, dfalse) in FRESH_BRANCHES
        for (e, expected) in ((true, dtrue(x)), (false, dfalse(x)))
            for mode in (fresh_reverse, fresh_forward, fresh_split)
                res = fresh_branch(mode, f, x, e)
                @test res === nothing || res ≈ expected
            end
            res = fresh_branch(fresh_forward_first, f, x, e)
            @test res === nothing || res ≈ expected[1]
        end
    end
end

function fresh_carry(x, k)
    v = zeros(k == 0 ? 0 : length(x))
    for i in 1:k
        v = x .* Float64(i) .+ v
    end
    return sum(abs2, v)
end

@noinline fresh_step(x, v, i) = x .* Float64(i) .+ v

function fresh_carry_call(x, k)
    v = zeros(0)
    for i in 1:k
        v = fresh_step(x, i == 1 ? zeros(length(x)) : v, i)
    end
    return sum(abs2, v)
end

@testset "Fresh constant array carried into a loop" begin
    x = [1.0, 2.0, 4.0]
    for f in (fresh_carry, fresh_carry_call), k in (0, 1, 3)
        expected = 2.0 .* sum(1:k)^2 .* x
        @test fresh_reverse(f, x, k) ≈ expected
        @test fresh_forward(f, x, k) ≈ expected
        @test fresh_split(f, x, k) ≈ expected
    end
end

# An array that active data is stored into is active: Enzyme gives it a shadow of its
# own, which carries that data.
fresh_store_through(x, e) =
    (c = zeros(length(x)); v = e ? c : similar(x); v .= x .* 2.0; sum(abs2, c))
fresh_store_after(x, e) =
    (c = zeros(length(x)); v = e ? c : x .* 1.0; c .= x .* 3.0; sum(abs2, v))
fresh_push_through(x, e) = (v = e ? Float64[] : x .* 2.0; push!(v, x[1]); sum(abs2, v))

@noinline fresh_scale!(v, x) = (v .+= 3.0 .* x; nothing)
fresh_store_call(x, e) =
    (v = e ? zeros(length(x)) : x .* 2.0; fresh_scale!(v, x); sum(abs2, v))

# `v` and `w` are the same array if `e`. Growing it through `v` must grow the shadow
# that `w` reads.
function fresh_two_merges(x, e)
    c = zeros(2)
    v = e ? c : x .* 2.0
    w = e ? c : x .* 3.0
    for i in 1:40
        push!(v, Float64(i))
    end
    return sum(abs2, w) + w[end] * x[1]
end

@testset "Fresh array holding active data" begin
    x = [1.0, 2.0, 4.0]
    for (f, dtrue, dfalse) in (
            (fresh_store_through, 8.0 .* x, zero(x)),
            (fresh_store_after, 18.0 .* x, 2.0 .* x),
            (fresh_push_through, [2.0, 0.0, 0.0], 8.0 .* x .+ [2.0, 0.0, 0.0]),
            (fresh_store_call, 18.0 .* x, 50.0 .* x),
            (fresh_two_merges, [40.0, 0.0, 0.0], [30.0, 36.0, 75.0]),
        )
        for (e, expected) in ((true, dtrue), (false, dfalse))
            @test fresh_reverse(f, x, e) ≈ expected
            @test fresh_forward(f, x, e) ≈ expected
            @test fresh_split(f, x, e) ≈ expected
        end
    end
end

const FRESH_GLOBAL = [1.0, 2.0, 4.0]
fresh_argument(x, c, e) = sum(abs2, e ? c : x .* 2.0)
fresh_global(x, e) = sum(abs2, e ? FRESH_GLOBAL : x .* 2.0)

# Enzyme does not see this function resize `a`.
@noinline function fresh_grow!(a, n)
    m = length(a)
    resize!(a, n)
    for i in (m + 1):n
        a[i] = 1.0
    end
    return nothing
end
Enzyme.EnzymeRules.inactive(::typeof(fresh_grow!), args...) = nothing

function fresh_hidden_resize(x, e)
    c = zeros(2)
    v = e ? c : x .* 2.0
    fresh_grow!(c, 4)
    return sum(abs2, v) + v[end] * x[1]
end

@testset "Constant arrays that get no shadow" begin
    x = [1.0, 2.0, 4.0]
    c = [5.0, 6.0, 7.0]
    # Enzyme takes the inactivity of an argument or a global as given: something else may
    # hold it.
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError fresh_reverse(
        fresh_argument, x, c, true,
    )
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError fresh_reverse(fresh_global, x, true)
    # A shadow made apart from the array would keep its old size. Julia 1.11 and later
    # do not present this function to Enzyme as a merge of an inactive array.
    @static if VERSION < v"1.11-"
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError fresh_reverse(
            fresh_hidden_resize, x, true,
        )
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Forward, fresh_hidden_resize, Duplicated(copy(x), [1.0, 0.0, 0.0]),
            Const(true),
        )
    end

    dx = zero(x)
    autodiff(
        set_runtime_activity(Reverse), fresh_argument, Active, Duplicated(copy(x), dx),
        Const(c), Const(true),
    )
    @test dx == zero(x)
end
