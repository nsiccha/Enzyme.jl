using Enzyme, Test

# The derivative of a callee that is declared `@noinline` is compiled once, as a module of
# its own, and every derivative that calls the callee calls that code (repair
# `shared_callee_derivatives`). Before, each derivative held one of its own: two functions
# that call the same expensive callee each paid for differentiating it.
#
# Each case compares the gradient with shared derivatives against the same code compiled
# with `Enzyme.Compiler.SharedCalleeDerivatives[] = false`, and counts what was compiled.

const SC = Enzyme.Compiler
const SHARED = Enzyme.has_dogfood_repair(:shared_callee_derivatives) && SC.SHARED_CALLEES_SUPPORTED[]

# A failure to make a shared derivative is an error in this file, not a fallback. The other
# files of a test worker get the default back at the end.
SC.SharedCalleeStrict[] = true

shared_stats() = SC.shared_callee_stats()
ndeclined() = sum(values(shared_stats().declined); init = 0)

function without_sharing(f)
    SC.SharedCalleeDerivatives[] = false
    try
        return f()
    finally
        SC.SharedCalleeDerivatives[] = true
    end
end

reverse_gradient(f, x) = Enzyme.gradient(Reverse, f, x)[1]

function central(f, x; h = 1.0e-6)
    g = similar(x)
    for i in eachindex(x)
        up = copy(x); up[i] += h
        dn = copy(x); dn[i] -= h
        g[i] = (f(up) - f(dn)) / 2h
    end
    return g
end

const X4 = [0.1, 0.2, 0.3, 0.4]

# ---------------------------------------------------------------------------------------------
# One callee, several callers.

@noinline function sc_heavy(x)
    s = 0.0
    for k in 1:8
        s += log1p(exp(x[mod1(k, 4)] * 0.1k)) * sin(x[mod1(k + 1, 4)])^2 / (1 + x[mod1(k + 2, 4)]^2)
    end
    return s
end
# libEnzyme asks for the derivative of a call in the form its caller needs: the first two
# callers need the value of `sc_heavy` for their own derivative or not, and each later one is
# like one of them.
sc_f1(x) = sc_heavy(x) + x[1]
sc_f2(x) = sc_heavy(x) * x[2]
sc_f3(x) = 2 * sc_heavy(x) - x[3]^2
sc_f4(x) = sc_heavy(x) * x[4] + x[1]
# The same functions, for the comparison: a derivative that is compiled stays as it is.
sc_g1(x) = sc_heavy(x) + x[1]
sc_g2(x) = sc_heavy(x) * x[2]
sc_g3(x) = 2 * sc_heavy(x) - x[3]^2
sc_g4(x) = sc_heavy(x) * x[4] + x[1]

@testset "one callee, several callers" begin
    before = shared_stats()
    g1 = reverse_gradient(sc_f1, X4)
    g2 = reverse_gradient(sc_f2, X4)
    first = shared_stats()
    # Another world age: nothing the shared derivative was compiled from changed.
    @eval sc_unrelated() = 1
    g3 = Base.invokelatest(reverse_gradient, sc_f3, X4)
    g4 = Base.invokelatest(reverse_gradient, sc_f4, X4)
    after = shared_stats()
    @test g1 ≈ central(sc_f1, X4) rtol = 1.0e-6
    @test g2 ≈ central(sc_f2, X4) rtol = 1.0e-6
    @test g3 ≈ central(sc_f3, X4) rtol = 1.0e-6
    @test g4 ≈ central(sc_f4, X4) rtol = 1.0e-6
    plain = without_sharing() do
        map(f -> reverse_gradient(f, X4), (sc_g1, sc_g2, sc_g3, sc_g4))
    end
    @test shared_stats().compiled == after.compiled
    @test g1 ≈ plain[1] rtol = 1.0e-12
    @test g2 ≈ plain[2] rtol = 1.0e-12
    @test g3 ≈ plain[3] rtol = 1.0e-12
    @test g4 ≈ plain[4] rtol = 1.0e-12
    if SHARED
        @test 1 <= first.compiled - before.compiled <= 2
        @test after.compiled == first.compiled
        @test after.reused - first.reused == 2
        # The count is of the whole process, and other test files may have run in it.
        @test shared_stats().declined == before.declined
    else
        @test after.compiled == before.compiled
    end
end

@testset "a caller of a shared derivative allocates nothing" begin
    dx = zero(X4)
    autodiff(Reverse, sc_f1, Active, Duplicated(X4, dx))
    fill!(dx, 0)
    @test (@allocated autodiff(Reverse, sc_f1, Active, Duplicated(X4, dx))) == 0
    @test dx ≈ central(sc_f1, X4) rtol = 1.0e-6
end

# ---------------------------------------------------------------------------------------------
# The forms libEnzyme asks for.

# Define a caller three times: `name_first` compiles the shared derivatives it needs,
# `name_again` is the same code and compiles none, and `name_plain` is compiled without
# sharing.
macro thrice(def)
    name = def.args[1].args[1]
    out = Expr(:block)
    for tag in (:first, :again, :plain)
        copy = deepcopy(def)
        copy.args[1].args[1] = Symbol(name, :_, tag)
        push!(out.args, copy)
    end
    return esc(out)
end

# Called in a loop, with a result the reverse pass needs: an augmented forward pass and a
# reverse pass, with a tape per call.
@noinline sc_step(a, b) = sin(a * b) + a^2
@thrice function sc_chain(x)
    acc = x[1]
    for i in 2:length(x)
        acc = sc_step(acc, x[i]) * x[i]
    end
    return acc
end

# A loop in the callee whose reverse pass needs what each iteration computed: a cache, for
# one call and for calls in a loop.
@noinline function sc_loop(x, n)
    s = one(eltype(x))
    for i in 1:n
        s = s * x[mod1(i, length(x))] + cos(s)
    end
    return s
end
@thrice sc_loop_once(x) = sc_loop(x, 7) + x[1]
@thrice function sc_loop_many(x)
    t = 0.0
    for n in 2:5
        t += sc_loop(x, n) * x[2]
    end
    return t
end

# A callee that writes its argument, with a constant the caller knows.
@noinline function sc_scale!(y, x, c)
    for i in eachindex(y, x)
        y[i] = c * x[i]^2 + y[i]
    end
    return nothing
end
@thrice function sc_mutating(x)
    y = zero(x)
    sc_scale!(y, x, 3.0)
    sc_scale!(y, x, 0.5)
    return sum(abs2, y)
end
@thrice function sc_mutating_once(x)
    y = copy(x)
    sc_scale!(y, x, -1.5)
    return y[1] * y[end]
end

# Arguments of other kinds: a flag and integers, an immutable struct, a constant array.
@noinline sc_flags(a, flag::Bool, n::Int32, k::UInt8) = flag ? a^n + k : a * n - k
@thrice sc_flags_two(x) = sc_flags(x[1], x[2] > 0, Int32(3), 0x02) + sc_flags(x[2], x[1] > 1, Int32(2), 0x05)
@thrice sc_flags_one(x) = sc_flags(x[3], true, Int32(4), 0x01) * x[1]

struct ScPair
    a::Float64
    b::Float64
    n::Int
end
@noinline sc_pair(p::ScPair, w) = (p.a * w + p.b)^p.n
@thrice sc_pair_active(x) = sc_pair(ScPair(x[1], x[2], 2), x[3])
@thrice sc_pair_mixed(x) = sc_pair(ScPair(x[2], 1.5, 3), x[4]) + x[1]

const SC_WEIGHTS = [1.5, -0.5, 2.0, 0.25]
@noinline function sc_dot(w, x)
    s = 0.0
    for i in eachindex(w, x)
        s += w[i] * x[i]^2
    end
    return s
end
@thrice sc_const_array(x) = sc_dot(SC_WEIGHTS, x) + x[1]
@thrice sc_const_and_active(x) = sc_dot(x, x) * sc_dot(SC_WEIGHTS, x)

# A callee that returns an array.
@noinline sc_squares(x) = x .^ 2 .+ 1
@thrice sc_array_sum(x) = sum(sc_squares(x)) * x[1]
@thrice sc_array_index(x) = sc_squares(x)[2] + sc_squares(x)[3]

# A callable struct.
struct ScAffine
    slope::Float64
    offset::Float64
end
@noinline (f::ScAffine)(x) = f.slope * x^3 + f.offset
@thrice sc_callable(x) = ScAffine(x[1], x[2])(x[3])
@thrice sc_callable_mixed(x) = ScAffine(2.0, x[4])(x[1]) * x[2]

# A callee that calls another one.
@noinline sc_inner(a) = exp(a) / (1 + a^2)
@noinline sc_outer(a, b) = sc_inner(a * b) + sc_inner(a + b)
@thrice sc_nested(x) = sc_outer(x[1], x[2]) * x[3]
@thrice sc_nested_both(x) = sc_inner(x[4]) + sc_outer(x[2], x[3])

# A parameter the callee never reads. The view reaches `sc_total` as a pointer to the
# caller's stack and the roots of its arrays, and `sc_total` reads only the roots. Without
# sharing, dead argument elimination removes the pointer; a shared callee keeps its type, and
# the pointer is `readnone`. libEnzyme dropped the pointer from the caller, then passed it to
# the combined derivative of the call: "Illegal replace ficticious phi".
@noinline function sc_total(v)
    s = 0.0
    for a in v
        s += a * a
    end
    return s
end
const SC_ROWS = [2, 3, 4]
@thrice sc_view_total(x) = sc_total(Base.unsafe_view(x, SC_ROWS))

const SC_CASES = (
    :sc_chain, :sc_loop_once, :sc_loop_many, :sc_mutating, :sc_mutating_once, :sc_flags_two,
    :sc_flags_one, :sc_pair_active, :sc_pair_mixed, :sc_const_array, :sc_const_and_active,
    :sc_array_sum, :sc_array_index, :sc_callable, :sc_callable_mixed, :sc_nested, :sc_nested_both,
    :sc_view_total,
)

sc_variant(name::Symbol, tag::Symbol) = getfield(@__MODULE__, Symbol(name, :_, tag))

@testset "forms of a shared derivative: $name" for name in SC_CASES
    x = [0.7, 1.3, 0.4, 0.9]
    declined = ndeclined()
    before = shared_stats()
    first = reverse_gradient(sc_variant(name, :first), x)
    compiled = shared_stats()
    again = reverse_gradient(sc_variant(name, :again), x)
    after = shared_stats()
    plain = without_sharing() do
        reverse_gradient(sc_variant(name, :plain), x)
    end
    @test first ≈ central(sc_variant(name, :plain), x) rtol = 1.0e-5
    @test first ≈ plain rtol = 1.0e-12
    @test again == first
    if SHARED
        # The same code again compiles no derivative of a callee.
        @test after.compiled == compiled.compiled
        @test after.reused > compiled.reused
        @test ndeclined() == declined
    else
        @test after.compiled == before.compiled
    end
end

# The same call in a callee, with the rows a field of a `Const` argument, as in
# `test/const_element_store.jl`. With runtime activity both callees are shared, and libEnzyme
# deleted the placeholder in the shared derivative of `sc_rows_total` while it still held a
# handle to it: the process aborted (`AssertingReplacingVH`, Julia 1.12 and 1.13). Without,
# the proof of constant fields keeps `sc_rows_total` with its caller, but it has kept its
# parameters as well, and failed like `sc_view_total`.
struct ScRows
    rows::Vector{Int}
end
@noinline sc_rows_total(x, p) = sc_total(Base.unsafe_view(x, p.rows))
sc_rows_caller(x, p) = sc_rows_total(x, p)

@testset "a parameter the callee never reads, in a callee: $(runtime ? "runtime activity" : "static activity")" for runtime in (true, false)
    p = ScRows([2, 3, 5])
    x = [0.5, 1.0, 1.5, 2.0, 2.5]
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse, runtime), sc_rows_caller, Active, Duplicated(x, dx), Const(p))
    @test dx == [0.0, 2.0, 3.0, 0.0, 5.0]
end

# An argument whose arrays Julia passes as a separate array of GC roots (1.12 and later): the
# element of a vector, an immutable that holds an array. Where the caller is differentiated
# with a tape, the shadow of that roots array is an object of the heap, and a call takes it
# through a copy on the stack. The type of the copy is on the parameter of the callee, and the
# declaration of a shared derivative did not have it: "did not have sret when expected". The
# last argument gives each function below its own code of `sc_fill_totals!`, which calls the
# one shared derivative of `sc_column_total`.
struct ScColumns{A}
    data::A
    rows::Int
end
@noinline function sc_column_total(c::ScColumns, j)
    s = 0.0
    for i in ((j - 1) * c.rows + 1):(j * c.rows)
        s += c.data[i] * c.data[i]
    end
    return s
end
@noinline function sc_fill_totals!(out, columns, ::Val)
    for j in eachindex(out, columns)
        out[j] += sc_column_total(columns[j], j)
    end
    return nothing
end
function sc_totals(x, tag::Val)
    out = zeros(2)
    sc_fill_totals!(out, [ScColumns(x, 24), ScColumns(x, 24)], tag)
    return out[1] * out[2]
end
sc_roots_shadow_first(x) = sc_totals(x, Val(:first))
sc_roots_shadow_again(x) = sc_totals(x, Val(:again))
sc_roots_shadow_plain(x) = sc_totals(x, Val(:plain))

# `sum(W; dims = 1)` over columns of more than 16 rows calls `Base.mapreduce_impl`, which is
# declared `@noinline`, for each column. With `W` a reshaped view, every derivative of such a
# sum after the first failed in the same way on Julia 1.12 and 1.13.0.
# `Base.mapreduce_impl` calls itself. On Julia 1.13 the types declared for its arguments give
# its augmented forward pass a tape of a type of its own, so it is shared only through the
# second attempt without them (`try_define_shared_callee!`, repair `shared_callee_self_tape`).
sc_matrix(x) = reshape(view(x, 1:48), 24, 2)
@thrice sc_column_sum(x) = sum(sc_matrix(x); dims = 1)[2]
@thrice sc_column_sum_vec(x) = vec(sum(sc_matrix(x); dims = 1))[2] * x[1]

@testset "an argument with a separate array of roots: $name" for name in (:sc_roots_shadow, :sc_column_sum, :sc_column_sum_vec)
    x = [0.3 + 0.1 * sin(i) for i in 1:48]
    first = reverse_gradient(sc_variant(name, :first), x)
    compiled = shared_stats()
    again = reverse_gradient(sc_variant(name, :again), x)
    after = shared_stats()
    plain = without_sharing() do
        reverse_gradient(sc_variant(name, :plain), x)
    end
    @test first ≈ central(sc_variant(name, :plain), x) rtol = 1.0e-5
    @test first ≈ plain rtol = 1.0e-12
    @test again == first
    # Where Julia has no such array, `Base.mapreduce_impl` is not always shared.
    if SHARED && VERSION >= v"1.12"
        @test after.reused > compiled.reused
    end
end

# A shared derivative is made without its caller: libEnzyme knows of the callee's arguments
# and return only what it is told, and it reads the types `set_module_types!` puts on a
# function only where the function is called. It was told nothing, so a scalar argument had
# no type in the callee, and `i > 0 ? p[i] : f` merged it with an element of an array into
# a value nothing could type: every Reverse derivative that called the shared derivative
# threw `EnzymeNoTypeError` ("Cannot deduce type of phi"), while the same callee
# differentiated with its caller was right (repair `shared_callee_declared_types`).
@noinline sc_pick(p, i, f) = i > 0 ? p[i] : f
@thrice sc_pick_blas(u, i, P, w) = (p = exp.(u); a = sc_pick(p, i, 0.0); (P * (a .* w))[1])
@thrice sc_pick_scaled(u, i, P, w) = (p = exp.(u); sc_pick(p, i, 0.0) * u[2])
@thrice sc_pick_active(u, i, P, w) = (p = exp.(u); sc_pick(p, i, u[3]) * u[2])

function sc_pick_gradient(f, u, i, P, w)
    du = zero(u)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(u), du), Const(i), Const(P), Const(w))
    return du
end

function sc_pick_expected(name, u, i, P, w)
    name === :sc_pick_blas && return i > 0 ? [exp(u[1]) * sum(P[1, :] .* w), 0, 0] : zeros(3)
    name === :sc_pick_scaled && return i > 0 ? [exp(u[1]) * u[2], exp(u[1]), 0] : zeros(3)
    return i > 0 ? [exp(u[1]) * u[2], exp(u[1]), 0] : [0, u[3], u[2]]
end

@testset "a scalar argument merged with an element of an array: $name" for name in (:sc_pick_blas, :sc_pick_scaled, :sc_pick_active)
    u = [-2.5, 0.2, 0.3]
    P = [sin(0.3i * j) for i in 1:4, j in 1:2]
    w = [0.3, 0.7]
    declined = ndeclined()
    before = shared_stats()
    first = [sc_pick_gradient(sc_variant(name, :first), u, i, P, w) for i in (1, 0)]
    compiled = shared_stats()
    again = [sc_pick_gradient(sc_variant(name, :again), u, i, P, w) for i in (1, 0)]
    plain = without_sharing() do
        [sc_pick_gradient(sc_variant(name, :plain), u, i, P, w) for i in (1, 0)]
    end
    @test first[1] ≈ sc_pick_expected(name, u, 1, P, w) rtol = 1.0e-12
    @test first[2] ≈ sc_pick_expected(name, u, 0, P, w) rtol = 1.0e-12
    @test again == first
    @test plain ≈ first rtol = 1.0e-12
    if SHARED
        # The derivatives called a shared derivative of `sc_pick`: none was declined.
        @test compiled.compiled + compiled.reused > before.compiled + before.reused
        @test ndeclined() == declined
    end
end

# A callee that calls itself around another callee. While libEnzyme makes the shared derivative
# of the outer one, it asks for that of the inner one, which is defined, or declared, in the same
# module. An attempt at the outer one that was given up (`SelfTapeWithDeclaredTypes`, or a
# decline) erased every function the module got since it began, the inner derivative among them,
# which was still found by its key: whatever asked for it next failed with `KeyError: key
# "augmented_julia_..._shared_0" not found` (repair `shared_callee_in_recursion`).
@noinline function sc_square!(out, x, ::Val)
    for j in eachindex(out, x)
        @inbounds out[j] = x[j]^2
    end
    return nothing
end
@noinline function sc_square_rows!(rows, x, i, tag::Val)
    i > length(rows) && return nothing
    sc_square!(rows[i], x, tag)
    sc_square_rows!(rows, x, i + 1, tag)
    return nothing
end
# Two levels of such callees.
@noinline function sc_square_blocks!(blocks, x, i, tag::Val)
    i > length(blocks) && return nothing
    sc_square_rows!(blocks[i], x, 1, tag)
    sc_square_blocks!(blocks, x, i + 1, tag)
    return nothing
end
# Two callees that call each other around it.
@noinline function sc_square_even!(rows, x, i, tag::Val)
    i > length(rows) && return nothing
    sc_square!(rows[i], x, tag)
    sc_square_odd!(rows, x, i + 1, tag)
    return nothing
end
@noinline function sc_square_odd!(rows, x, i, tag::Val)
    i > length(rows) && return nothing
    sc_square!(rows[i], x, tag)
    sc_square_even!(rows, x, i + 1, tag)
    return nothing
end
sc_in_recursion(x, rows, tag) = (sc_square_rows!(rows, x, 1, tag); sum(sum, rows))
sc_in_two_recursions(x, rows, tag) = (sc_square_blocks!((rows, rows), x, 1, tag); sum(sum, rows))
sc_in_mutual_recursion(x, rows, tag) = (sc_square_even!(rows, x, 1, tag); sum(sum, rows))
sc_outside_recursion(x, rows, tag) = (sc_square!(rows[1], x, tag); sum(rows[1]))

function sc_rows_gradient(f, x, tag)
    dx = zero(x)
    rows = [zero(x), zero(x)]
    res = autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Duplicated(rows, map(zero, rows)), Const(tag))
    return dx, res[2]
end

@testset "a callee that calls itself around another callee: $name" for (name, f, other) in (
        (:one, sc_in_recursion, sc_in_mutual_recursion),
        (:two, sc_in_two_recursions, sc_in_mutual_recursion),
        (:mutual, sc_in_mutual_recursion, sc_in_recursion),
    )
    x = [1.0, 2.0]
    expected = ([4.0, 8.0], 10.0)
    # Each tag gives the callees code of their own: with this one, nothing is shared yet.
    @test sc_rows_gradient(f, x, Val((name, :first))) == expected
    # With this one, other gradients compiled the shared derivative of `sc_square!` before, in
    # both forms, and `f` declares it at its address.
    tag = Val((name, :after))
    @test sc_rows_gradient(sc_outside_recursion, x, tag) == ([2.0, 4.0], 5.0)
    @test sc_rows_gradient(other, x, tag) == expected
    before = shared_stats()
    @test sc_rows_gradient(f, x, tag) == expected
    SHARED && @test shared_stats().reused > before.reused
    plain = without_sharing() do
        sc_rows_gradient(f, x, Val((name, :plain)))
    end
    @test plain == expected
end

# The first derivative that needs one of a callee raises before it calls it: the callee writes active
# numbers into a constant array, which the caller reads. So no caller in its module hands the tape of the
# callee's augmented forward pass to the callee's reverse pass. What that reads from the tape counted as
# unread, so the forward pass kept `nothing` instead of the index list of the view, and the next
# caller, which got the same shared derivative, read the size of the list from there and crashed
# (repair `shared_callee_before_error`).
@noinline function sc_fill_view!(v, x, ::Val)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return nothing
end
@noinline sc_fill_listed!(a, x, tag::Val) = (sc_fill_view!(view(vec(a), [1, 2]), x, tag); nothing)
# Two levels of such callees.
@noinline sc_fill_twice!(a, x, tag::Val) = (sc_fill_listed!(a, x, tag); sc_fill_listed!(a, x, tag); nothing)
@noinline sc_read(a) = a[1]
sc_raises(fill!, a, x, tag) = (fill!(a, x, tag); sc_read(a) * x[2])
sc_goes_on(fill!, a, x, tag) = (fill!(a, x, tag); x[1] * x[2])
# The error is in a helper with a forward and a reverse pass of its own. Its forward pass never
# returns, while the reverse pass of the caller still calls that of the helper.
@noinline sc_raises_there(fill!, a, x, tag) = (fill!(a, x, tag); sc_read(a) * x[2])
@noinline sc_goes_on_there(fill!, a, x, tag) = (fill!(a, x, tag); x[1] * x[2])
sc_raises_inside(fill!, a, x, tag) = (s = sc_raises_there(fill!, a, x, tag); x[1] = s; s * x[2])
sc_goes_on_inside(fill!, a, x, tag) = (s = sc_goes_on_there(fill!, a, x, tag); x[1] = s; s * x[2])

sc_combined(f, args...) = autodiff(Reverse, f, Active, args...)
# Forward and reverse pass are functions of their own.
function sc_split(f, args...)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, _, _ = forward(Const(f), args...)
    return reverse(Const(f), args..., 1.0, tape)
end

@testset "a caller that raises, $name: $fill!" for fill! in (sc_fill_listed!, sc_fill_twice!),
        (name, raises, goes_on, gradient, expected) in (
            (:combined, sc_raises, sc_goes_on, sc_combined, [2.0, 1.5, 0.0]),
            (:inside, sc_raises_inside, sc_goes_on_inside, sc_combined, [4.0, 6.0, 0.0]),
            (:split, sc_raises, sc_goes_on, sc_split, [2.0, 1.5, 0.0]),
        )
    tag = Val((nameof(fill!), name))
    a = ones(2, 2)
    x = [1.5, 2.0, 3.0]
    dx = zero(x)
    filled = copy(a)
    fill!(filled, x, tag)
    @test_throws SC.EnzymeRuntimeActivityError gradient(
        raises, Const(fill!), Const(copy(a)), Duplicated(copy(x), copy(dx)), Const(tag),
    )
    gradient(goes_on, Const(fill!), Const(a), Duplicated(x, dx), Const(tag))
    @test dx == expected
    @test a == filled
end

# The two functions of a shared derivative, as the module has them that defines it. The forward pass
# returns the reference to a record, such as a view, beside a number in its tape. No function there
# passes the tape on, as where the caller raises between the two. `read` is what the reverse pass
# does with the reference. A second function stores one into a cache it takes from its own tape.
function sc_tape_module(read, typed)
    ref = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    derived(T) = typed ? "$T addrspace(11)*" : "ptr addrspace(11)"
    tape = "{ $ref, i64 }"
    marks(role) = "\"enzymejl_shared_callee_defined\"=\"$role\""
    return """
    define internal $tape @forward($ref %record, i64 %n) $(marks("augmented")) \"enzymejl_shared_callee_tape\"=\"-1 reverse\" {
      %held = insertvalue $tape undef, $ref %record, 0
      %tape = insertvalue $tape %held, i64 %n, 1
      ret $tape %tape
    }
    define internal i64 @reverse($tape %tape) $(marks("gradient")) {
      %record = extractvalue $tape %tape, 0
      %n = extractvalue $tape %tape, 1
      $(read ? "%address = addrspacecast $ref %record to $(derived("{}"))" : "")
      $(read && typed ? "%size = bitcast $(derived("{}")) %address to $(derived("i64"))" : "")
      $(read ? "%list = load i64, $(derived("i64")) $(typed ? "%size" : "%address"), align 8" : "")
      ret i64 $(read ? "%list" : "%n")
    }
    define internal void @keep($tape %tape, $ref %record) $(marks("gradient")) {
      %cache = extractvalue $tape %tape, 0
      %address = addrspacecast $ref %cache to $(derived("{}"))
      $(typed ? "%slot = bitcast $(derived("{}")) %address to $(derived(ref))" : "")
      store $ref %record, $(derived(ref)) $(typed ? "%slot" : "%address"), align 8
      ret void
    }
    """
end

# Whether the module's code leaves the reference that the forward pass returns unread, and whether
# the caches are known that `@keep` stores one into.
function sc_tape_unread(read)
    return SC.LLVM.Context() do ctx
        mod = parse(SC.LLVM.Module, sc_tape_module(read, SC.LLVM.supports_typed_pointers(ctx)))
        try
            SC.LLVM.verify(mod)
            held = first(mod.functions["forward"].entry.instructions)
            store = only(i for i in mod.functions["keep"].entry.instructions if i isa SC.LLVM.StoreInst)
            unread = SC.reference_unread(SC.ReferenceHolder[(held, Cuint[0], nothing)])
            known = SC.hold_in_caches!(SC.ReferenceHolder[], store.operands[2], 0, nothing, mod.datalayout)
            return (; unread, known)
        finally
            SC.LLVM.dispose(mod)
        end
    end
end

# The gradients above no longer get to the code that decides this (repair
# `shared_callee_before_error`): a callee that makes a view of constant data is not shared, nor is
# one that notes which bytes it stores.
@testset "the tape of a shared derivative that no caller passes on" begin
    # Other modules call the two functions, so what the reverse pass reads has to stay in the tape.
    @test sc_tape_unread(true) == (; unread = false, known = false)
    @test sc_tape_unread(false) == (; unread = true, known = false)
end

# A declined callee without a recursion. The copy goes through pointers to a union, and only the caller
# knows which of its types the data has, so the shared derivative of this callee is declined once
# libEnzyme has made it, and the callee is differentiated with its caller, which asks for the
# derivative of `sc_square!` again. (A callee that takes a `Ptr{Cvoid}` is not shared at all.)
# The result leaves the copied values out: whether a derivative passes through such pointers is
# not what this tests.
const SCEither = Union{Float64, Int64}
@noinline function sc_square_and_copy!(out, x, dst::Ptr{SCEither}, src::Ptr{SCEither}, n, tag::Val)
    sc_square!(out, x, tag)
    ccall(:memcpy, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), dst, src, n)
    return nothing
end
function sc_around_declined(x, rows, tag)
    out, copied = rows
    GC.@preserve x copied begin
        sc_square_and_copy!(out, x, Ptr{SCEither}(pointer(copied)), Ptr{SCEither}(pointer(x)), sizeof(x), tag)
    end
    return sum(out)
end

@testset "a declined callee around another callee" begin
    x = [1.0, 2.0]
    expected = ([2.0, 4.0], 5.0)
    declined = ndeclined()
    @test sc_rows_gradient(sc_around_declined, x, Val(:first)) == expected
    SHARED && @test ndeclined() > declined
    plain = without_sharing() do
        sc_rows_gradient(sc_around_declined, x, Val(:plain))
    end
    @test plain == expected
end

# ---------------------------------------------------------------------------------------------
# What is not shared computes what it did.

# A callee that calls itself.
@noinline sc_power(a, n) = n == 0 ? one(a) : a * sc_power(a, n - 1)
sc_recursive_a(x) = sc_power(x[1], 3) + x[2]
function sc_recursive_b(x)
    t = 0.0
    for n in 1:3
        t += sc_power(x[2], n) * x[1]
    end
    return t
end

# Two callees that call each other.
@noinline sc_even(a, n) = n == 0 ? a : sin(sc_odd(a, n - 1))
@noinline sc_odd(a, n) = n == 0 ? a^2 : cos(sc_even(a, n - 1)) * a
sc_mutual_a(x) = sc_even(x[1], 4) + x[2]
sc_mutual_b(x) = sc_odd(x[2], 3) * x[1]

# A callee that returns a struct through memory.
@noinline sc_three(a, b) = (a * b, a + b, a - b^2)
function sc_tuple_a(x)
    p, q, r = sc_three(x[1], x[2])
    return p * q + r
end
function sc_tuple_b(x)
    p, q, r = sc_three(x[3], x[4])
    return p - q * r
end

# A callee with a rule.
@noinline sc_ruled(a) = a^2
function Enzyme.EnzymeRules.augmented_primal(config::Enzyme.EnzymeRules.RevConfigWidth{1}, func::Const{typeof(sc_ruled)}, ::Type{<:Active}, a::Active)
    primal = Enzyme.EnzymeRules.needs_primal(config) ? func.val(a.val) : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
function Enzyme.EnzymeRules.reverse(config::Enzyme.EnzymeRules.RevConfigWidth{1}, func::Const{typeof(sc_ruled)}, dret::Active, tape, a::Active)
    # Not the derivative of `a^2`: the rule is what must run.
    return (100 * dret.val,)
end
sc_ruled_a(x) = sc_ruled(x[1]) + x[2]
@noinline sc_calls_ruled(a, b) = sc_ruled(a) * b
sc_ruled_b(x) = sc_calls_ruled(x[1], x[2]) + x[3]
sc_ruled_c(x) = sc_calls_ruled(x[2], x[3]) * x[1]

@testset "what is not shared" begin
    x = [0.7, 1.3, 0.4, 0.9]
    for f in (sc_recursive_a, sc_recursive_b, sc_mutual_a, sc_mutual_b, sc_tuple_a, sc_tuple_b)
        @test reverse_gradient(f, x) ≈ central(f, x) rtol = 1.0e-5
    end
    @test reverse_gradient(sc_ruled_a, x) ≈ [100.0, 1.0, 0.0, 0.0]
    @test reverse_gradient(sc_ruled_b, x) ≈ [100 * x[2], x[1]^2, 1.0, 0.0]
    @test reverse_gradient(sc_ruled_c, x) ≈ [x[2]^2 * x[3], 100 * x[3] * x[1], x[2]^2 * x[1], 0.0]
end

# A read of a Float64 array as Float32 has no legal type. In a callee of a shared callee, type
# analysis fails inside libEnzyme while it is making the derivative of the shared callee, and
# the throw leaves libEnzyme's value handles on what it was making. The error fails the
# compilation, as it does without shared derivatives, and the process goes on; erasing what
# libEnzyme was making aborted it (`AssertingReplacingVH`, todo 1h62pb9). Nothing is cached:
# the next attempt fails the same way.
@noinline function sc_pun_read(v::Vector{Float64})
    s = unsafe_load(Ptr{Float32}(pointer(v)))
    return Float64(s) + v[1] * v[1]
end
@noinline sc_over_pun_read(v) = sc_pun_read(v) * v[1]
sc_calls_pun_read(v) = sc_over_pun_read(v) + 1.0

@noinline sc_after_failure(v) = v[1]^2 * v[2]
sc_calls_after_failure(v) = sc_after_failure(v) + v[2]

@testset "a type analysis that fails inside a shared derivative: $(strict ? "strict" : "fallback")" for strict in (true, false)
    SC.SharedCalleeStrict[] = strict
    try
        declined = ndeclined()
        @test_throws SC.IllegalTypeAnalysisException Enzyme.autodiff(
            Reverse, sc_calls_pun_read, Active, Duplicated([3.0], [0.0])
        )
        @test ndeclined() == declined
    finally
        SC.SharedCalleeStrict[] = true
    end
    @test reverse_gradient(sc_calls_after_failure, [3.0, 2.0]) ≈ [12.0, 10.0]
end

# ---------------------------------------------------------------------------------------------
# A shared derivative follows the code it was compiled from.

@noinline sc_redefined(a) = a^2
sc_calls_redefined(x) = sc_redefined(x[1]) + x[2]
sc_calls_redefined2(x) = sc_redefined(x[2]) * x[1]

@noinline sc_base(a) = 2a
@noinline sc_over_base(a) = sc_base(a)^2
sc_calls_over_base(x) = sc_over_base(x[1]) + x[2]

@noinline sc_later_rule(a) = a^3
@noinline sc_over_later_rule(a) = sc_later_rule(a) + a
sc_calls_later_rule(x) = sc_over_later_rule(x[1]) * x[2]

@testset "invalidation" begin
    x = [0.7, 1.3, 0.4, 0.9]
    @test reverse_gradient(sc_calls_redefined, x) ≈ [2 * x[1], 1.0, 0.0, 0.0]
    @eval @noinline sc_redefined(a) = a^3
    @test Base.invokelatest(reverse_gradient, sc_calls_redefined, x) ≈ [3 * x[1]^2, 1.0, 0.0, 0.0]
    @test Base.invokelatest(reverse_gradient, sc_calls_redefined2, x) ≈ [x[2]^3, 3 * x[2]^2 * x[1], 0.0, 0.0]

    # The callee of a shared callee changes.
    @test reverse_gradient(sc_calls_over_base, x) ≈ [8 * x[1], 1.0, 0.0, 0.0]
    @eval @noinline sc_base(a) = 3a
    @test Base.invokelatest(reverse_gradient, sc_calls_over_base, x) ≈ [18 * x[1], 1.0, 0.0, 0.0]

    # A rule appears for a function a shared callee calls.
    @test reverse_gradient(sc_calls_later_rule, x) ≈ [(3 * x[1]^2 + 1) * x[2], x[1]^3 + x[1], 0.0, 0.0]
    @eval begin
        function Enzyme.EnzymeRules.augmented_primal(config::Enzyme.EnzymeRules.RevConfigWidth{1}, func::Const{typeof(sc_later_rule)}, ::Type{<:Active}, a::Active)
            primal = Enzyme.EnzymeRules.needs_primal(config) ? func.val(a.val) : nothing
            return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
        end
        function Enzyme.EnzymeRules.reverse(config::Enzyme.EnzymeRules.RevConfigWidth{1}, func::Const{typeof(sc_later_rule)}, dret::Active, tape, a::Active)
            return (10 * dret.val,)
        end
    end
    @test Base.invokelatest(reverse_gradient, sc_calls_later_rule, x) ≈ [11 * x[2], x[1]^3 + x[1], 0.0, 0.0]
end

# ---------------------------------------------------------------------------------------------
# Other ways to differentiate a function that calls a shared callee.

@noinline sc_cube(a) = a^3 + sin(a)
sc_poly(x) = sc_cube(x[1]) * x[2] + sc_cube(x[2])
sc_scalar(a) = sc_cube(a) * a

@testset "other modes and forms" begin
    x = [0.7, 1.3]
    expected = [(3 * x[1]^2 + cos(x[1])) * x[2], x[1]^3 + sin(x[1]) + 3 * x[2]^2 + cos(x[2])]
    @test reverse_gradient(sc_poly, x) ≈ expected

    # Forward mode differentiates the callee with its caller.
    @test Enzyme.gradient(Forward, sc_poly, x)[1] ≈ expected

    # Split mode.
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(sc_poly)}, Active, Duplicated{Vector{Float64}})
    dx = zero(x)
    tape, primal, _ = forward(Const(sc_poly), Duplicated(x, dx))
    reverse(Const(sc_poly), Duplicated(x, dx), 1.0, tape)
    @test primal ≈ sc_poly(x)
    @test dx ≈ expected

    # Runtime activity.
    @test Enzyme.gradient(set_runtime_activity(Reverse), sc_poly, x)[1] ≈ expected

    # The primal with the gradient.
    res = Enzyme.gradient(ReverseWithPrimal, sc_poly, x)
    @test res.val ≈ sc_poly(x)
    @test res.derivs[1] ≈ expected

    # A batch of seeds.
    dxs = (zero(x), zero(x))
    @test_nowarn autodiff(Forward, sc_poly, BatchDuplicated(x, ([1.0, 0.0], [0.0, 1.0])))

    # A second derivative: the inner derivative is differentiated again, so it holds no
    # call by address.
    d2(a) = autodiff(Forward, b -> autodiff(Reverse, sc_scalar, Active, Active(b))[1][1], Duplicated(a, 1.0))[1]
    a = 0.7
    @test d2(a) ≈ 12 * a^2 + 2 * cos(a) - a * sin(a) rtol = 1.0e-10
end

# ---------------------------------------------------------------------------------------------
# `Enzyme.derivative_report` lists what a derivative calls, whichever module holds the code.

const SC_UNTYPED = Any[2.5]
# The global is untyped: Julia dispatches `+` and `*` at run time.
@noinline sc_dispatches(a) = sin(a) * (SC_UNTYPED[1] + 1)
sc_reported(x) = sc_dispatches(x[1]) + x[2]
sc_reported_again(x) = sc_dispatches(x[2]) + x[1]
sc_reported_plain(x) = sc_dispatches(x[1]) + x[2]

report_findings(report) = [f for d in report.derivatives for f in something(d.findings, [])]

@testset "the report of a caller holds what a shared derivative calls" begin
    x = [0.7, 1.3]
    shared = Enzyme.derivative_report() do
        @test reverse_gradient(sc_reported, x) ≈ [3.5 * cos(x[1]), 1.0]
    end
    plain = without_sharing() do
        Enzyme.derivative_report() do
            @test reverse_gradient(sc_reported_plain, x) ≈ [3.5 * cos(x[1]), 1.0]
        end
    end
    kinds(report) = sort!(unique!(Symbol[f.kind for f in report_findings(report)]))
    @test all(d -> d.findings !== nothing, shared.derivatives)
    @test kinds(shared) == kinds(plain)
    @test !isempty(kinds(shared))
    # The call of the shared derivative itself is no finding.
    @test !any(f -> occursin("_shared_", f.callee) || occursin("unknown address", f.callee), report_findings(shared))

    # A second caller calls the derivative at its address. Its report holds the same calls,
    # and their lines go on to the caller's own.
    again = Enzyme.derivative_report() do
        @test reverse_gradient(sc_reported_again, x) ≈ [1.0, 3.5 * cos(x[2])]
    end
    @test kinds(again) == kinds(shared)
    in_callee(report) = [f for f in report_findings(report) if any(frame -> frame.func === :sc_dispatches, f.frames)]
    @test !isempty(in_callee(shared))
    @test length(in_callee(again)) == length(in_callee(shared))
    @test all(f -> last(f.frames).func === :sc_reported, in_callee(shared))
    @test all(f -> last(f.frames).func === :sc_reported_again, in_callee(again))
end

# ---------------------------------------------------------------------------------------------
# Reflection shows a derivative whole, also where a compiled one calls shared code.

@testset "reflection holds the derivative of the callee" begin
    reverse_gradient(sc_f1, X4)
    before = shared_stats()
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(io, sc_f1, Active, Tuple{Duplicated{Vector{Float64}}}; dump_module = true)
    end
    @test occursin(r"define [^\n]*@(diffe|augmented_)julia_sc_heavy", ir)
    @test !occursin("_shared_", ir)
    @test shared_stats() == before
end

@testset "several tasks compile at once" begin
    x = [0.7, 1.3, 0.4, 0.9]
    fs = [@eval(x -> sc_heavy(x) * $(Float64(i)) + x[$(mod1(i, 4))]) for i in 1:8]
    results = Vector{Vector{Float64}}(undef, length(fs))
    @sync for (i, f) in enumerate(fs)
        Threads.@spawn results[$i] = Base.invokelatest(reverse_gradient, $f, x)
    end
    base = reverse_gradient(sc_heavy, x)
    for i in eachindex(fs)
        e = zeros(4); e[mod1(i, 4)] = 1
        @test results[i] ≈ base .* i .+ e
    end
end

SC.SharedCalleeStrict[] = false
