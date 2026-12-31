using Enzyme, LinearAlgebra, SparseArrays, Test

# `insert!`, `pushfirst!`, `popfirst!`, `deleteat!` and the like put elements in front of others or take some away there. On Julia
# 1.10, the runtime of Julia does that, for which Enzyme had no rules: it stopped with an `EnzymeNoDerivativeError`.
struct ASCounted
    k::Int
    x::Float64
end
struct ASNamed
    w::Float64
    v::Vector{Float64}
end
function as_change!(v, op, a)
    if op == 1
        insert!(v, 2, a)
    elseif op == 2
        pushfirst!(v, a)
    elseif op == 3
        popfirst!(v)
    elseif op == 4
        deleteat!(v, 2)
    elseif op == 5
        deleteat!(v, 1:2)
    elseif op == 6
        prepend!(v, [a, a])
    elseif op == 7
        splice!(v, 2:3, [a])
    elseif op == 8
        insert!(v, length(v), a)
    elseif op == 9
        deleteat!(v, length(v) - 1)
    else
        # The vector needs new memory several times.
        for _ in 1:40
            pushfirst!(v, a)
            insert!(v, 3, a)
        end
        for _ in 1:39
            popfirst!(v)
            deleteat!(v, 2)
        end
    end
    return v
end
const AS_CHANGES = 1:10

function as_numbers(x, op)
    v = as_change!(copy(x), op, x[2])
    s = 0.0
    for i in eachindex(v)
        s += i * v[i]^2
    end
    return s
end
# The type of the vector is only known when the program runs.
function as_untyped(x, op)
    r = Ref{Any}(copy(x))
    as_change!(r[], op, x[2])
    s = 0.0
    for (i, a) in enumerate(r[]::Vector{Float64})
        s += i * a^2
    end
    return s
end
function as_complex(x, op)
    v = as_change!([complex(a, 2a) for a in x], op, complex(x[2], x[3]))
    s = 0.0
    for (i, z) in enumerate(v)
        s += i * real(z)^2 + imag(z)^2
    end
    return s
end
function as_counted(x, op)
    v = as_change!([ASCounted(i, x[i]) for i in eachindex(x)], op, ASCounted(7, x[2]))
    s = 0.0
    for (i, r) in enumerate(v)
        s += i * r.k * r.x^2
    end
    return s
end
function as_named(x, op)
    v = as_change!([ASNamed(a, [a, 2.0]) for a in x], op, ASNamed(x[2], [x[3]]))
    s = 0.0
    for (i, r) in enumerate(v)
        s += i * r.w^2 + r.v[1]^2
    end
    return s
end
function as_vectors(x, op)
    v = as_change!([[x[1]], [x[2], x[3]], [x[4]], [x[5]]], op, [x[2]])
    s = 0.0
    for (i, a) in enumerate(v), b in a
        s += i * b^2
    end
    return s
end
# The vectors are read before and after the change, too.
function as_before(x, op)
    v = copy(x)
    s = v[1] * v[2] * v[5]
    as_change!(v, op, x[2])
    v[2] *= v[1]
    return s + v[2] * v[end]
end

const AS_X = [3.0, 1.0, 4.0, 2.0, 5.0]
# Exact up to rounding for a function of degree two
function as_slopes(f, x, h = 0.5)
    slope(i) = (a = copy(x); b = copy(x); a[i] += h; b[i] -= h; (f(a) - f(b)) / 2h)
    return map(slope, eachindex(x))
end
as_unit(i, n) = Float64.((1:n) .== i)

@testset "$f, change $op" for f in (as_numbers, as_untyped, as_complex, as_counted, as_named, as_vectors, as_before), op in AS_CHANGES
    degree_two = f !== as_before
    want = as_slopes(x -> f(x, op), AS_X, degree_two ? 0.5 : 1.0e-4)
    right(g) = isapprox(g, want; rtol = degree_two ? 1.0e-12 : 1.0e-6)
    d = zero(AS_X)
    autodiff(Reverse, f, Active, Duplicated(copy(AS_X), d), Const(op))
    @test right(d)
    d1, d2 = zero(AS_X), ones(5)
    autodiff(set_runtime_activity(Reverse), f, Active, BatchDuplicated(copy(AS_X), (d1, d2)), Const(op))
    @test right(d1) && right(d2 .- 1)
    @test right([only(autodiff(Forward, f, Duplicated(copy(AS_X), as_unit(i, 5)), Const(op))) for i in 1:5])
    columns = ntuple(i -> as_unit(i, 5), 5)
    @test right(collect(only(autodiff(Forward, f, BatchDuplicated(copy(AS_X), columns), Const(op)))))
end

as_gradient(f, x, op, mode = Reverse) = (d = zero(x); autodiff(mode, f, Active, Duplicated(x, d), Const(op)); d)
@testset "Forward over Reverse of $f, change $op" for f in (as_numbers, as_untyped), op in AS_CHANGES
    t = [1.0, -0.5, 0.25, 2.0, 0.75]
    want = as_gradient(f, AS_X + t, op) - as_gradient(f, copy(AS_X), op)
    # From Julia 1.11 on, `insert!` stops with an `EnzymeRuntimeActivityError` here if the type of the vector is unknown (Enzyme
    # todo 1ktlryx).
    forward, reverse = VERSION >= v"1.11-" && f === as_untyped && op in (1, 8, 10) ?
        (set_runtime_activity(Forward), set_runtime_activity(Reverse)) : (Forward, Reverse)
    @test only(autodiff(forward, as_gradient, Const(f), Duplicated(copy(AS_X), t), Const(op), Const(reverse))) ≈ want
end

# The tape of such a copy holds nothing but addresses. The outer derivative needs a tangent for each.
as_weighted_squares(v) = (
    s = zero(eltype(v)); for i in eachindex(v)
        s += i * v[i]^2
    end; s
)
as_copied(x, op) = (r = Ref{Any}(copy(x)); copyto!(r[], 1, [x[2], x[2]], 1, 2); as_weighted_squares(r[]::Vector{Float64}))
as_appended(x, op) = (r = Ref{Any}(copy(x)); append!(r[], [x[2], x[2]]); as_weighted_squares(r[]::Vector{Float64}))
@testset "Forward over Reverse of $f, whose vector has an unknown type" for f in (as_copied, as_appended)
    t = [1.0, -0.5, 0.25, 2.0, 0.75]
    want = as_gradient(f, AS_X + t, 1) - as_gradient(f, copy(AS_X), 1)
    @test only(autodiff(Forward, as_gradient, Const(f), Duplicated(copy(AS_X), t), Const(1))) ≈ want
    d1, d2 = only(autodiff(Forward, as_gradient, Const(f), BatchDuplicated(copy(AS_X), (t, 2t)), Const(1)))
    @test d1 ≈ want && d2 ≈ 2 * want
end

# The rules run in the program's loops. A call that Julia resolves at run time would cost more than the change of the vector.
function as_queue(x, make)
    v = [make(x[1]), make(x[2])]
    s = 0.0
    for i in eachindex(x)
        insert!(v, 2, make(x[i]))
        pushfirst!(v, make(x[i]))
        deleteat!(v, 3)
        s += i * as_number(popfirst!(v))^2
    end
    return s + as_number(v[end])
end
as_number(a::Float64) = a
as_number(a::ComplexF64) = real(a) * imag(a)
as_number(a::ASNamed) = a.w * a.v[1]
as_plain(a) = a
as_pair(a) = complex(a, 2 * a)
as_record(a) = ASNamed(a, [a])
@testset "a change in a loop dispatches nothing at run time, $make" for make in (as_plain, as_pair, as_record)
    d = zero(AS_X)
    report = Enzyme.derivative_report() do
        autodiff(Reverse, as_queue, Active, Duplicated(copy(AS_X), d), Const(make))
    end
    @test d ≈ as_slopes(x -> as_queue(x, make), AS_X, 1.0e-4) rtol = 1.0e-6
    found = [f for r in report.derivatives for f in something(r.findings, []) if !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback)]
    # From Julia 1.11 on, other rules apply.
    VERSION < v"1.11-" && @test isempty(found)
end

# The caller's vector changes. Its shadow has the derivatives at the old positions, and those that the caller put there belong to
# the elements of the changed vector.
as_change_only!(v, op, a) = (as_change!(v, op, a); nothing)
@testset "derivatives known before, change $op" for op in AS_CHANGES
    changed = as_change!(collect(1:5), op, 0)
    seeds = [10.0, 20.0, 30.0, 40.0, 50.0]
    want = [sum(i -> changed[i] == k ? seeds[i] : 0.0, 1:min(5, length(changed))) for k in 1:5]
    v, d = copy(AS_X), copy(seeds)
    da = only(autodiff(Reverse, as_change_only!, Const, Duplicated(v, d), Const(op), Active(6.0)))[3]
    @test d[1:5] == want
    @test da == sum(i -> changed[i] == 0 ? seeds[i] : 0.0, 1:min(5, length(changed)))
end

# Julia multiplies a row by a symmetric sparse matrix with `insert!`.
as_product(x, Z) = (Matrix(reshape(x, 1, :)) * Z)[1, 2]
@testset "a row times a symmetric sparse matrix, second number $second" for second in (2.0, Inf)
    Z = Symmetric(sparse([1, 2, 2, 1, 7], [1, 1, 2, 2, 7], [2.0, -1.0, 0.0, 4.0, -1.0], 7, 7))
    x = collect(1.0:7.0)
    x[2] = second
    d = zero(x)
    old = copy(nonzeros(parent(Z)))
    autodiff(Reverse, as_product, Active, Duplicated(x, d), Const(Z))
    @test d == Z[:, 2] == [4.0; zeros(6)]
    @test nonzeros(parent(Z)) == old
end

# A vector and a matrix share their memory until the vector changes its length. On Julia 1.10, Julia then gives the vector memory of
# its own, and the derivatives of its elements were lost without an error, also for `push!`, `pop!` and `resize!`.
function as_resize!(v, op, a)
    if op == 1
        pop!(v)
    elseif op == 2
        push!(v, a)
    elseif op == 3
        resize!(v, 2)
    elseif op == 4
        popfirst!(v)
    elseif op == 5
        deleteat!(v, 2)
    elseif op == 6
        insert!(v, 2, a)
    elseif op == 7
        pushfirst!(v, a)
    elseif op == 8
        sizehint!(v, 40)
        push!(v, a)
        pop!(v)
        insert!(v, 3, a)
    elseif op == 9
        # Without a new element, Julia 1.10 gives the vector memory of its own, too.
        prepend!(v, similar(v, 0))
        v[1] = a
    else
        sizehint!(v, 40)
        v[1] = a
    end
    return v
end
as_value(a::Float64) = a
as_value(a::ASCounted) = a.k * a.x
as_value(a::ASNamed) = a.w * a.v[1]
as_value(a::Vector{Float64}) = a[1]
as_make(::Type{Float64}, i, a) = 1.0 * a
as_make(::Type{ASCounted}, i, a) = ASCounted(i, a)
as_make(::Type{ASNamed}, i, a) = ASNamed(a, [2.0])
as_make(::Type{Vector{Float64}}, i, a) = [a]
# Both arrays are read before and after the change.
function as_shared(x, op, ::Type{T}) where {T}
    m = reshape(T[as_make(T, i, x[i]) for i in eachindex(x)], 1, :)
    v = vec(m)
    s = as_value(v[1]) * as_value(m[2])
    as_resize!(v, op, as_make(T, 7, x[2]))
    for i in eachindex(v)
        s += i * as_value(v[i])^2
    end
    for i in axes(m, 2)
        s += i^2 * as_value(m[1, i])^2
    end
    return s
end
# The caller passes the matrix.
function as_given(m, op)
    v = vec(m)
    as_resize!(v, op, 2.0)
    return sum(i * v[i]^2 for i in eachindex(v))
end
@testset "memory shared by a matrix and a vector, $T, change $op" for T in (Float64, ASCounted, ASNamed, Vector{Float64}), op in 1:10
    # From Julia 1.11 on, the memory stays shared, and an element with references that the vector gives up is gone from the matrix, too.
    VERSION >= v"1.11-" && op in (1, 3, 4, 5) && !isbitstype(T) && continue
    want = as_slopes(x -> as_shared(x, op, T), AS_X)
    for mode in (Reverse, set_runtime_activity(Reverse))
        d = zero(AS_X)
        autodiff(mode, as_shared, Active, Duplicated(copy(AS_X), d), Const(op), Const(T))
        @test d ≈ want
        d1, d2 = zero(AS_X), zero(AS_X)
        autodiff(mode, as_shared, Active, BatchDuplicated(copy(AS_X), (d1, d2)), Const(op), Const(T))
        @test d1 ≈ want && d2 ≈ want
    end
    @test [only(autodiff(Forward, as_shared, Duplicated(copy(AS_X), as_unit(i, 5)), Const(op), Const(T))) for i in 1:5] ≈ want
end
@testset "the matrix is an argument, change $op" for op in 1:10
    m = reshape(copy(AS_X), 1, :)
    d = zero(m)
    autodiff(Reverse, as_given, Active, Duplicated(m, d), Const(op))
    @test vec(d) ≈ as_slopes(x -> as_given(reshape(copy(x), 1, :), op), AS_X)
    # From Julia 1.11 on, the change itself can move elements in the matrix.
    alone = reshape(copy(AS_X), 1, :)
    as_given(alone, op)
    @test m == alone
end

# The caller passes derivatives in the shadow. They belong to the array that it knows: to the matrix if the function makes the
# vector, else to the vector.
as_weighted(::Type{Float64}, w) = w
as_weighted(::Type{ComplexF64}, w) = complex(w, 2w)
as_weighted(::Type{ASCounted}, w) = ASCounted(3, w)
as_weighted(::Type{ASNamed}, w) = ASNamed(w, [w])
as_weight(a::Float64) = a
as_weight(a::ComplexF64) = imag(a) == 2 * real(a) ? real(a) : NaN
as_weight(a::ASCounted) = a.x
as_weight(a::ASNamed) = a.w
as_twice(a::Float64) = 2 * a
as_twice(a::ComplexF64) = 2 * a
as_twice(a::ASCounted) = ASCounted(a.k, 2 * a.x)
@noinline as_resize_called!(v, op, a) = (as_resize!(v, op, a); v[1] = v[2]; nothing)
function as_matrix_out!(m, op, a, called)
    v = vec(m)
    if called
        as_resize_called!(v, op, a[1])
    else
        as_resize!(v, op, a[1])
        v[1] = v[2]
    end
    s = v[1]
    for i in eachindex(m)
        m[i] = as_twice(m[i])
    end
    m[1] = s
    return nothing
end
function as_vector_out!(v, op, a)
    as_resize!(v, op, a[1])
    for i in eachindex(v)
        v[i] = as_twice(v[i])
    end
    return nothing
end
# The functions are linear, so their values for the unit vectors are the derivatives.
function as_output(f, ::Type{T}, x, a, op, called...) where {T}
    m = reshape(T[as_weighted(T, w) for w in x], 1, :)
    v = f === as_vector_out! ? vec(m) : m
    f(v, op, T[as_weighted(T, a)], called...)
    return as_weight.(vec(v)[1:min(5, end)])
end
@testset "derivatives known before in shared memory, $T, change $op" for T in (Float64, ComplexF64, ASCounted), op in 1:10
    make(ws) = T[as_weighted(T, w) for w in ws]
    seeds = [10.0, 20.0, 30.0, 40.0, 50.0]
    for (f, called) in ((as_matrix_out!, (false,)), (as_matrix_out!, (true,)), (as_vector_out!, ()))
        # From Julia 1.11 on, Reverse takes the derivatives of the matrix for those of the vector (Enzyme todo 17o8op8).
        VERSION >= v"1.11-" && f === as_matrix_out! && continue
        slope(x, a) = (out = as_output(f, T, x, a, op, called...); sum(seeds[1:length(out)] .* out))
        m, d, da = reshape(make(AS_X), 1, :), reshape(make(seeds), 1, :), make(zeros(1))
        v, dv = f === as_vector_out! ? (vec(m), vec(d)) : (m, d)
        autodiff(Reverse, f, Const, Duplicated(v, dv), Const(op), Duplicated(make([6.0]), da), Const.(called)...)
        @test as_weight.(vec(dv)[1:5]) == [slope(as_unit(k, 5), 0.0) for k in 1:5]
        @test as_weight(da[1]) == slope(zeros(5), 1.0)
    end
end
@static if VERSION < v"1.11-"
    @testset "references beside derivatives known before in shared memory" begin
        d = reshape([ASNamed(w, [0.0]) for w in AS_X], 1, :)
        m = reshape([ASNamed(w, [1.0]) for w in AS_X], 1, :)
        @test_throws "Enzyme cannot tell to which array" autodiff(Reverse, as_change_only!, Const, Duplicated(vec(m), vec(d)), Const(1), Const(ASNamed(1.0, [1.0])))
    end
end

# A wrong position raises Julia's error.
@testset "wrong positions in $(nameof(typeof(mode)))" for mode in (Reverse, Forward)
    as_far(x) = (v = copy(x); insert!(v, 9, x[1]); v[1])
    as_none(x) = (v = x[1:0]; popfirst!(v))
    @test_throws BoundsError autodiff(mode, as_far, Duplicated(copy(AS_X), zeros(5)))
    @test_throws ArgumentError autodiff(mode, as_none, Duplicated(copy(AS_X), zeros(5)))
end

# The same for elements that hold numbers. A function that takes elements at the front and puts others at the end needs what the
# shadow has there.
function as_queue!(v, a, rounds)
    for _ in 1:rounds
        popfirst!(v)
        push!(v, a)
    end
    return nothing
end
# The new element comes from the caller, too.
as_change_first!(v, op, a) = (as_change!(v, op, a[1]); nothing)
as_queue_first!(v, a, rounds) = as_queue!(v, a[1], rounds)
@testset "derivatives known before in a vector of $T" for T in (ComplexF64, ASCounted, ASNamed)
    make(ws) = T[as_weighted(T, w) for w in ws]
    seeds = [10.0, 20.0, 30.0, 40.0, 50.0]
    for op in AS_CHANGES
        changed = as_change!(collect(1:5), op, 0)
        want = [sum(i -> changed[i] == k ? seeds[i] : 0.0, 1:min(5, length(changed))) for k in 1:5]
        d, da = make(seeds), make(zeros(1))
        autodiff(Reverse, as_change_first!, Const, Duplicated(make(AS_X), d), Const(op), Duplicated(make([6.0]), da))
        @test as_weight.(d[1:5]) == want
        @test as_weight(da[1]) == sum(i -> changed[i] == 0 ? seeds[i] : 0.0, 1:min(5, length(changed)))
    end
    for rounds in 1:7
        d, da = make(seeds), make(zeros(1))
        autodiff(Reverse, as_queue_first!, Const, Duplicated(make(AS_X), d), Duplicated(make([6.0]), da), Const(rounds))
        @test as_weight.(d) == [zeros(min(rounds, 5)); seeds[1:max(0, 5 - rounds)]]
        @test as_weight(da[1]) == sum(seeds[max(1, 6 - rounds):5])
    end
end

# A weight can be zero and its own derivative not, if the derivative is differentiated again. Each function has only some of the
# operations: with all of them in one, the derivative of its derivative takes minutes to compile. So does the one of `splice!`
# alone from Julia 1.11 on, if the elements hold arrays.
function as_change_some!(v, ::Val{ops}, op, a) where {ops}
    if op == ops[1]
        @inline as_change!(v, ops[1], a[1])
    elseif op == ops[2]
        @inline as_change!(v, ops[2], a[1])
    else
        @inline as_change!(v, last(ops), a[1])
    end
    return nothing
end
as_groups(T) = VERSION >= v"1.11-" && T === ASNamed ? ((1, 2, 3), (4, 5, 6), (8, 9)) : ((1, 2, 3), (4, 5, 6), (7, 8, 9))
as_reverse_only!(f, v, d, some, op, a, da) =
    (autodiff(Reverse, f, Const, Duplicated(v, d), Const(some), Const(op), Duplicated(a, da)); nothing)
function as_test_zero_weights(f, mode, T, some, op)
    make(ws) = T[as_weighted(T, w) for w in ws]
    seeds = [10.0, 20.0, 30.0, 40.0, 50.0]
    changed = as_change!(collect(1:5), op, 0)
    want = [sum(i -> changed[i] == k ? seeds[i] : 0.0, 1:min(5, length(changed))) for k in 1:5]
    t, ta = make(seeds), make(zeros(1))
    autodiff(
        mode, as_reverse_only!, Const, Const(f), Duplicated(make(AS_X), make(zeros(5))), Duplicated(make(zeros(5)), t), Const(some),
        Const(op), Duplicated(make([6.0]), make(zeros(1))), Duplicated(make(zeros(1)), ta),
    )
    @test as_weight.(t[1:5]) == want
    @test as_weight(ta[1]) == sum(i -> changed[i] == 0 ? seeds[i] : 0.0, 1:min(5, length(changed)))
    return nothing
end
@testset "derivatives of weights that are zero in a vector of $T, changes $ops" for T in (Float64, ComplexF64, ASCounted, ASNamed), ops in as_groups(T)
    for mode in (Forward, set_runtime_activity(Forward)), op in ops
        as_test_zero_weights(as_change_some!, mode, T, Val(ops), op)
    end
end

# Only one branch of the reverse pass needs the length of the vector, and reads it from the tape there. The outer derivative has to
# know that this is an integer.
function as_length_in_branch!(v, _, op, a)
    if op == 8
        insert!(v, length(v), a[1])
    else
        for _ in 1:4
            popfirst!(v)
            deleteat!(v, 2)
        end
    end
    return nothing
end
@testset "a length that one branch reads from the tape, $T" for T in (ComplexF64, ASCounted, ASNamed)
    as_test_zero_weights(as_length_in_branch!, Forward, T, nothing, 8)
end

# An array of more than one dimension has its size where a vector of shared memory has the owner of it.
as_cube(x) = (
    r = Ref{Any}(vcat(x, x[1:3])); a = reshape(r[], 2, 2, 2); s = 0.0; for i in 1:8
        s += i * (a[i]::Float64)^2
    end; s
)
@testset "an array of three dimensions and unknown type" begin
    d = zero(AS_X)
    autodiff(Reverse, as_cube, Active, Duplicated(copy(AS_X), d))
    @test d ≈ as_slopes(as_cube, AS_X)
end

# Each element is one of several plain types, which Julia 1.10 keeps in another place.
as_missing(x) = (v = Union{Missing, Float64}[x[1], missing, x[2]]; popfirst!(v); v[2]::Float64)
@testset "elements of several plain types" begin
    d = zeros(5)
    @static if VERSION < v"1.11-"
        @test_throws "Union{Missing, Float64}" autodiff(Reverse, as_missing, Active, Duplicated(copy(AS_X), d))
    end
end
