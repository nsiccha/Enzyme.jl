using Enzyme, LinearAlgebra, SparseArrays, Test

# A function stores numbers that depend on the active input in an array of `Const` data, and a
# function with a custom rule reads them there, such as `\` or `mul!`. The rule gets the array without
# a shadow, so the derivative was lost without an error.

const RuleReadError = Enzyme.Compiler.EnzymeRuntimeActivityError

crr_matrix() = [4.0 1.0; 1.0 3.0]
crr_buffers() = (;
    A = crr_matrix(), b = zeros(2), o = zeros(2), W = zeros(2, 2),
    S = sparse(crr_matrix()), F = lu(crr_matrix()), C = cholesky(crr_matrix()),
)

# Solves and products read what the function itself stored.
crr_solve(t, x) = (t.b .= 2 .* x; y = t.A \ t.b; y[1] * y[2])
crr_solve_inplace(t, x) = (t.b .= 2 .* x; ldiv!(t.F, t.b); t.b[1] * t.b[2])
crr_solve_into(t, x) = (t.b .= 2 .* x; y = similar(x); ldiv!(y, t.F, t.b); y[1] * y[2])
crr_solve_cholesky(t, x) = (t.b .= 2 .* x; y = t.C \ t.b; y[1] * y[2])
crr_sparse_product(t, x) = (t.b .= 2 .* x; y = similar(x); mul!(y, t.S, t.b); y[1] * y[2])
crr_dense_product(t, x) = (t.b .= 2 .* x; y = similar(x); mul!(y, t.A, t.b); y[1] * y[2])
crr_dot(t, x) = (t.b .= 2 .* x; dot(t.b, t.b))
crr_matrix_filled(t, x) = (t.W .= [2 * x[1] 0.0; 0.0 3 * x[2]]; y = t.W \ x; y[1] + y[2] * x[1])
crr_factorized(t, x) = (t.W .= [2 + x[1] 0.0; 0.0 3 + x[2]]; logdet(cholesky(Symmetric(t.W))))

# The function with a rule stores them.
crr_product_stored(t, x) = (mul!(t.b, t.S, x); t.b[1] * t.b[2])
crr_product_returned(t, x) = (y = mul!(t.b, t.S, x); y[1] * y[2])
function crr_product_selected(t, d, x, use_constant)
    y = mul!(use_constant ? t.b : d, t.S, x)
    return y[1] * y[2]
end
function crr_product_destination(t, d, x, use_constant)
    y = use_constant ? t.b : d
    mul!(y, t.S, x)
    return y[1] * y[2]
end
function crr_product_field(t, d, x, use_constant)
    mul!(use_constant ? t.b : d, t.S, x)
    return t.b[1] * t.b[2]
end
function crr_product_unread(t, d, x, use_constant)
    mul!(use_constant ? t.b : d, t.S, x)
    return x[1] * x[2]
end
@noinline function crr_product_in_helper(y, S, x)
    mul!(y, S, x)
    return y[1] * y[2]
end
crr_product_passed(t, d, x, use_constant) = crr_product_in_helper(use_constant ? t.b : d, t.S, x)
@noinline function crr_product_write!(a, b, S, x, choose_first)
    mul!(choose_first ? a : b, S, x)
    return nothing
end
function crr_product_first(t, d, x, use_constant)
    crr_product_write!(t.b, d, t.S, x, use_constant)
    return t.b[1] * t.b[2]
end
function crr_product_second(t, d, x, use_constant)
    crr_product_write!(d, t.b, t.S, x, !use_constant)
    return t.b[1] * t.b[2]
end
function crr_product_both(t, d, x, use_constant)
    y = use_constant ? t.b : d
    z = use_constant ? t.o : x
    mul!(y, t.S, z)
    return y[1] * y[2] + x[1] * x[2]
end
crr_dense_stored(t, x) = (mul!(t.b, t.A, x); t.b[1] * t.b[2])
crr_solve_stored(t, x) = (ldiv!(t.b, t.F, x); t.b[1] * t.b[2])
crr_product_solved(t, x) = (mul!(t.b, t.S, x); y = t.A \ t.b; y[1] * y[2])

# Helpers do both.
@noinline crr_fill!(t, x) = (t.b .= 2 .* x; nothing)
@noinline crr_solve_there(t) = t.A \ t.b
crr_helpers(t, x) = (crr_fill!(t, x); y = crr_solve_there(t); y[1] * y[2])
crr_deeper(t, x) = crr_helpers((; w = t, k = 1).w, x)

# Nothing is lost.
crr_only_filled(t, x) = (t.b .= 2 .* x; y = t.A \ t.o; x[1] * x[2] + y[1])
crr_only_result(t, x) = (y = t.A \ x; t.b .= y; y[1] * y[2])
crr_only_stored(t, x) = (mul!(t.b, t.S, x); x[1] * x[2])
crr_constant_product(t, x) = (t.o[1] = 1.0; y = mul!(t.b, t.S, t.o); y[1] * x[1])
crr_overwritten(t, x) = (t.b .= 2 .* x; mul!(t.b, t.S, t.o); x[1] * x[2])
crr_overwritten_dense(t, x) = (t.b .= 2 .* x; mul!(t.b, t.A, t.o); x[1] * x[2])
function crr_overwritten_rounds(t, x)
    s = 0.0
    for k in 1:2
        mul!(t.b, t.S, t.o)
        s += (1 + t.b[1]) * x[k]
    end
    return s
end

# Functions with a rule of their own: `a[1] * s`, with the array itself or from the tuple.
crr_array(a::Vector) = a
crr_array(t) = t.b
crr_times(a, s) = crr_array(a)[1] * s
# Not just `a`: a call of a function that always returns its argument is replaced by the argument.
crr_same(a) = isempty(a) ? zero(a) : a
crr_times_same(a, s) = crr_same(a)[1] * s
const CrrTimes = Union{typeof(crr_times), typeof(crr_times_same)}

const CrrSingle = Union{EnzymeRules.FwdConfigWidth{1}, EnzymeRules.RevConfigWidth{1}}
crr_tangent(::CrrSingle, k, ds) = k * ds
crr_tangent(config, k, ds) = map(Base.Fix1(*, k), ds)
crr_seed(dret::Active) = dret.val
crr_seed(dret::Tuple) = map(crr_seed, dret)
crr_seed(dret::Float64) = dret
function crr_forward(config, p, ds)
    EnzymeRules.needs_primal(config) || return ds
    return EnzymeRules.width(config) == 1 ? Duplicated(p, ds) : BatchDuplicated(p, ds)
end
crr_augmented(config, p, tape) = EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? p : nothing, nothing, tape)
crr_no_tangent(::CrrSingle) = 0.0
crr_no_tangent(config) = ntuple(Returns(0.0), Val(EnzymeRules.width(config)))

EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, f::Const{<:CrrTimes}, ::Type, a::Annotation, s::Annotation) =
    crr_augmented(config, f.val(a.val, s.val), crr_array(a.val)[1])
EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{<:CrrTimes}, dret, k, ::Annotation, ::Annotation) =
    (nothing, crr_tangent(config, k, crr_seed(dret)))
EnzymeRules.forward(config::EnzymeRules.FwdConfig, f::Const{<:CrrTimes}, ::Type, a::Annotation, s::Annotation) =
    crr_forward(config, f.val(a.val, s.val), crr_tangent(config, crr_array(a.val)[1], s.dval))

# One that stores.
crr_put!(a, s) = (a[1] = s; nothing)
EnzymeRules.augmented_primal(::EnzymeRules.RevConfig, f::Const{typeof(crr_put!)}, ::Type, a::Annotation, s::Annotation) =
    (f.val(a.val, s.val); EnzymeRules.AugmentedReturn(nothing, nothing, nothing))
EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{typeof(crr_put!)}, dret, tape, ::Annotation, s::Annotation) =
    (nothing, isa(s, Const) ? nothing : crr_no_tangent(config))
EnzymeRules.forward(::EnzymeRules.FwdConfig, f::Const{typeof(crr_put!)}, ::Type, a::Annotation, s::Annotation) = (f.val(a.val, s.val); nothing)

# Ones that return an array of the data with a shadow of its own.
crr_first(t) = t.b
crr_second(t) = t.o
crr_third(t) = t.W
const CrrHands = Union{typeof(crr_first), typeof(crr_second), typeof(crr_third), typeof(crr_same)}
crr_shadow(::CrrSingle, a) = zero(a)
crr_shadow(config, a) = map(zero, ntuple(Returns(a), Val(EnzymeRules.width(config))))
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, f::Const{<:CrrHands}, ::Type, c::Annotation)
    p = f.val(c.val)
    shadow = EnzymeRules.needs_shadow(config) ? crr_shadow(config, p) : nothing
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? p : nothing, shadow, nothing)
end
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{<:CrrHands}, ::Type, tape, ::Annotation) = (nothing,)
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, f::Const{<:CrrHands}, ::Type, c::Annotation)
    p = f.val(c.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? p : nothing
    return crr_forward(config, p, crr_shadow(config, p))
end

# Ones that use an array of the data as scratch memory of their own: each is `s` times a number, or its square.
crr_scratch_quad(t, s) = (t.b[1] = s; t.b[2] = 2 * s; t.b[1] * t.b[2])
crr_scratch_solve(t, s) = (t.b .= s .* (1.0, 2.0); y = t.A \ t.b; y[1] + y[2])
crr_scratch_sum(t, s) = (t.b[1] = s; t.b[2] = 2 * s; sum(t.b))
crr_scratch_dot(t, s) = (t.b .= s .* (1.0, 2.0); c = [1.0, 3.0]; dot(t.b, c))
# This one also reads the caller's number before overwriting it.
crr_replace(t, s) = (old = t.b[1]; t.b[1] = s; old * s)
const CrrScratch = Union{typeof(crr_scratch_quad), typeof(crr_scratch_solve), typeof(crr_scratch_sum), typeof(crr_scratch_dot), typeof(crr_replace)}
crr_slope(f, t, s) = f(t, 1.0)
crr_slope(::typeof(crr_scratch_quad), t, s) = 4 * s
crr_slope(::typeof(crr_replace), t, s) = t.b[1]
EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, f::Const{<:CrrScratch}, ::Type, t::Annotation, s::Annotation) =
    (k = crr_slope(f.val, t.val, s.val); crr_augmented(config, f.val(t.val, s.val), k))
EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{<:CrrScratch}, dret, k, ::Annotation, ::Annotation) =
    (nothing, crr_tangent(config, k, crr_seed(dret)))
EnzymeRules.forward(config::EnzymeRules.FwdConfig, f::Const{<:CrrScratch}, ::Type, t::Annotation, s::Annotation) =
    (k = crr_slope(f.val, t.val, s.val); crr_forward(config, f.val(t.val, s.val), crr_tangent(config, k, s.dval)))

crr_read(t, x) = (t.b[1] = x[1]; crr_times(t.b, x[2]))
crr_read_tuple(t, x) = (t.b[1] = x[1]; crr_times(t, x[2]))
crr_read_before_replace(t, x) = (t.b[1] = x[1]; crr_replace(t, x[2]))
crr_replace_constant(t, x) = (t.b[1] = 0.25; crr_replace(t, x[2]))
crr_read_nested(t, x) = (t.b[1] = x[1]; crr_times_same(t.b, x[2]))
crr_stored(t, x) = (crr_put!(t.b, x[1]); t.b[1] * x[2])
crr_stored_view(t, x) = (crr_put!(view(t.b, 1:2), x[1]); t.b[1] * x[2])
@noinline crr_vector(t) = t.b
@noinline crr_put_there!(a, s) = (crr_put!(a, s); nothing)
crr_stored_returned(t, x) = (crr_put_there!(crr_vector(t), x[1]); t.b[1] * x[2])
crr_stored_vec(t, x) = (crr_put_there!(vec(t.W), x[1]); t.W[1] * x[2])
@noinline crr_put_third!(q, s) = (crr_put!(q[3], s); nothing)
crr_stored_third(t, x) = (crr_put_third!((t, 1, t.b), x[1]); t.b[1] * x[2])

# The array comes from a function with a rule.
@noinline crr_copy!(o, a) = (o .= a; nothing)
crr_copied(t, x) = (a = crr_first(t); a .= x; crr_copy!(t.o, a); s = crr_second(t); s[1] * s[2])
@noinline crr_copy_look!(o, a) = (o .= a; crr_same(a)[1] > 1.0e9 && error("large"); nothing)
crr_copied_looked(t, x) = (a = crr_first(t); a .= x; crr_copy_look!(t.o, a); s = crr_second(t); s[1] * s[2])
@noinline crr_read_both(t, s) = (a = crr_second(t); crr_times(t.b, s) + a[1] * a[2])
crr_second_read(t, x) = (t.o .= 2 .* x; crr_read_both(t, x[2]))
@noinline crr_put_both!(t, s) = (a = crr_second(t); a[1] = s; crr_put!(t.b, s); nothing)
crr_second_stored(t, x) = (crr_put_both!(t, x[1]); t.o[1] * x[2])
@noinline crr_put_read!(v, w, s) = (v[1] = s; crr_times(w, s))
crr_through_view(t, x) = (r = crr_put_read!(view(vec(crr_third(t)), 1:2), t.o, x[1]); r + t.W[1] * x[2])
crr_given_view(t, x) = (r = crr_put_read!(view(crr_first(t), 1:2), t.o, x[1]); r + t.b[1] * x[2])
crr_given_vec(t, x) = (r = crr_put_read!(vec(crr_third(t)), t.o, x[1]); r + t.W[1] * x[2])
@noinline crr_put_beside(q, s, z) = (q[1].b[1] = s; crr_same(q[3])[1] * z)
crr_beside(t, x) = crr_put_beside((t, 1, t.b), x[1], x[2])
@noinline crr_read_second(q, z) = crr_second(q[1])[1] * z + length(q[3])
crr_second_filled(t, x) = (t.o .= x; crr_read_second((t, 1, t.b), x[2]))
crr_second_twice(t, x) = (t.o .= x; crr_read_second((t, 1, t.o), x[2]))
@noinline crr_copy_second(q, z) = (y = zeros(2); copyto!(y, crr_second(q[1])); y[1] * z + length(q[3]))
crr_second_copied(t, x) = (t.o .= x; crr_copy_second((t, 1, t.o), x[2]))
crr_pair_copied(t, x) = (t.o .= x; crr_copy_second((t, 1, t.b), x[2]))
crr_copied_whole(t, x) = (t.o .= x; y = copy(crr_second(t)); y[1] * x[2])
@noinline crr_times_second(q, z) = crr_times(q[1].o, z) + length(q[3])
crr_second_given(t, x) = (crr_second(t)[1] = x[1]; crr_times_second((t, 1, t.o), x[2]))
@noinline crr_two_ways(v, t, s) = v[1] * s + crr_third(t)[1] * s
crr_vec_and_rule(t, x) = (v = vec(t.W); v .= x[1]; crr_two_ways(v, t, x[2]))
@noinline crr_put_vec(q, s, z) = (q[1].W[1] = s; crr_same(q[3])[1] * z)
crr_vec_beside(t, x) = crr_put_vec((t, 1, vec(t.W)), x[1], x[2])

# Nothing is lost: another array is read, a constant is stored, or it is scratch memory of the function with a rule.
crr_read_other(t, x) = (t.b[1] = x[1]; crr_times(t.o, x[2]) + x[1] * x[2])
crr_view_unread(t, x) = crr_put_read!(view(crr_first(t), 1:2), t.o, x[1]) + x[1] * x[2]
crr_copied_other(t, x) = (t.b .= x; y = copy(crr_second(t)); (y[1] + 2) * x[2])
@noinline crr_set!(v, s) = (v[1] = s; nothing)
crr_view_constant(t, x) = (crr_set!(view(vec(crr_third(t)), 1:2), 2.0); t.W[1] * x[2] + x[1])
@noinline crr_read_two(q, s) = crr_times(q[1], s) + crr_times(q[2], s)
crr_read_then_filled(t, x) = (r = crr_read_two((t.o, t.o), x[1]); t.o .= x; r + x[2])
crr_stored_constant(t, x) = (crr_put!(t.b, 0.5); t.b[1] * x[2] + x[1])
crr_quad_twice(t, x) = crr_scratch_quad(t, x[1]) + crr_scratch_quad(t, x[2])
function crr_quad_rounds(t, x)
    s = 0.0
    for k in 1:2
        s += crr_scratch_quad(t, x[k])
    end
    return s
end
@noinline crr_quad_there(t, s) = crr_scratch_quad(t, s)
crr_quad_helper(t, x) = crr_quad_there(t, x[1]) + crr_quad_there(t, x[2])
crr_solve_twice(t, x) = crr_scratch_solve(t, x[1]) + crr_scratch_solve(t, x[2])
crr_sum_twice(t, x) = crr_scratch_sum(t, x[1]) + crr_scratch_sum(t, x[2])
crr_dot_twice(t, x) = crr_scratch_dot(t, x[1]) + crr_scratch_dot(t, x[2])

function crr_difference(f, x)
    dx = zero(x)
    h = 1.0e-6
    for i in eachindex(x)
        up = copy(x)
        down = copy(x)
        up[i] += h
        down[i] -= h
        dx[i] = (f(crr_buffers(), up) - f(crr_buffers(), down)) / 2h
    end
    return dx
end
function crr_reverse(f, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(crr_buffers()), Duplicated(copy(x), dx))
    return dx
end
crr_directional(f, x) = only(autodiff(Forward, f, Const(crr_buffers()), Duplicated(copy(x), ones(2))))
function crr_batched(f, x)
    dx = (zero(x), zero(x))
    autodiff(Reverse, f, Active, Const(crr_buffers()), BatchDuplicated(copy(x), dx))
    return dx
end
crr_batched_directional(f, x) =
    collect(only(autodiff(Forward, f, Const(crr_buffers()), BatchDuplicated(copy(x), ([1.0, 0.0], [0.0, 1.0])))))

# Whether the gradient that `g` computes is right, or `g` raises instead.
crr_right_or_raises(g, expected) = try
    all(isapprox.(g(), expected; rtol = 1.0e-6))
catch err
    err isa RuleReadError || rethrow()
    true
end

@testset "functions with a rule that read Const data" begin
    x = [0.3, 0.7]
    @testset "$f raises" for f in (
            crr_solve, crr_solve_inplace, crr_solve_into, crr_solve_cholesky, crr_sparse_product, crr_dense_product,
            crr_dot, crr_matrix_filled, crr_factorized,
            crr_product_stored, crr_product_returned, crr_dense_stored, crr_solve_stored, crr_product_solved, crr_helpers, crr_deeper,
            crr_read, crr_read_tuple, crr_read_nested, crr_stored, crr_stored_view, crr_stored_returned,
            crr_read_before_replace,
            crr_stored_vec, crr_stored_third,
            crr_copied, crr_copied_looked, crr_second_read, crr_second_stored, crr_through_view, crr_given_view,
            crr_given_vec, crr_beside, crr_second_filled,
            crr_second_twice, crr_second_copied, crr_pair_copied, crr_copied_whole, crr_second_given, crr_vec_and_rule, crr_vec_beside,
        )
        @test_throws RuleReadError crr_reverse(f, x)
        @test_throws RuleReadError crr_directional(f, x)
        @test_throws RuleReadError crr_batched(f, x)
        @test_throws RuleReadError crr_batched_directional(f, x)
    end
    # On Julia 1.10 and 1.11 the helper gets the two arrays through one pointer. What a function with a rule
    # does with them is not compared with the store after it there, and that raises.
    later_filled = VERSION < v"1.12-" ? () : (crr_read_then_filled,)
    @testset "$f keeps differentiating" for f in (
            crr_only_filled, crr_only_result, crr_only_stored, crr_constant_product, crr_overwritten, crr_overwritten_dense, crr_overwritten_rounds,
            crr_read_other, crr_copied_other, crr_view_unread, crr_stored_constant, crr_quad_twice, crr_quad_rounds, crr_quad_helper,
            crr_replace_constant,
            crr_sum_twice, crr_dot_twice, later_filled...,
        )
        expected = crr_difference(f, x)
        @test crr_reverse(f, x) ≈ expected rtol = 1.0e-6
        @test crr_directional(f, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), crr_batched(f, x))
        @test crr_batched_directional(f, x) ≈ expected rtol = 1.0e-6
    end
    @testset "The returned sparse product shares the destination's shadow" begin
        t = (; b = zeros(2), S = sparse(crr_matrix()))
        expected = crr_difference(crr_product_returned, x)
        dx = zero(x)
        autodiff(Reverse, crr_product_returned, Active, Duplicated(t, Enzyme.make_zero(t)), Duplicated(copy(x), dx))
        @test dx ≈ expected rtol = 1.0e-6
        batch = (zero(x), zero(x))
        dt = (Enzyme.make_zero(t), Enzyme.make_zero(t))
        autodiff(Reverse, crr_product_returned, Active, BatchDuplicated(t, dt), BatchDuplicated(copy(x), batch))
        @test all(≈(expected; rtol = 1.0e-6), batch)
    end
    @testset "Sparse product with a destination chosen at run time" begin
        expected = crr_difference(crr_product_returned, x)
        @testset "$f, width $n, constant $use_constant, $mode" for
            f in (
                    crr_product_selected, crr_product_destination, crr_product_field, crr_product_unread,
                    crr_product_passed, crr_product_first, crr_product_second,
                ),
                n in (1, 2), use_constant in (true, false), mode in (Reverse, Enzyme.set_runtime_activity(Reverse))
            t = crr_buffers()
            d = zero(x)
            dx = (zero(x), zero(x))
            dest = n == 1 ? Duplicated(d, zero(d)) : BatchDuplicated(d, (zero(d), zero(d)))
            input = n == 1 ? Duplicated(copy(x), dx[1]) : BatchDuplicated(copy(x), dx)
            if use_constant && f !== crr_product_unread
                @test_throws RuleReadError autodiff(mode, f, Active, Const(t), dest, input, Const(use_constant))
            else
                autodiff(mode, f, Active, Const(t), dest, input, Const(use_constant))
                @test (use_constant ? t.b : d) ≈ t.S * x
                want = if f in (crr_product_field, crr_product_first, crr_product_second)
                    zero(x)
                elseif f === crr_product_unread
                    reverse(x)
                else
                    expected
                end
                for i in 1:n
                    @test dx[i] ≈ want rtol = 1.0e-6
                end
            end
        end
        mode = Enzyme.set_runtime_activity(Reverse)
        # If both choices are constant, only the last term needs a derivative.
        @testset "Both selected, width $n, constant $use_constant" for n in (1, 2), use_constant in (true, false)
            t = crr_buffers()
            t.o .= [1.0, 2.0]
            d = zero(x)
            dx = (zero(x), zero(x))
            dest = n == 1 ? Duplicated(d, zero(d)) : BatchDuplicated(d, (zero(d), zero(d)))
            input = n == 1 ? Duplicated(copy(x), dx[1]) : BatchDuplicated(copy(x), dx)
            autodiff(mode, crr_product_both, Active, Const(t), dest, input, Const(use_constant))
            @test (use_constant ? t.b : d) ≈ t.S * (use_constant ? t.o : x)
            want = use_constant ? reverse(x) : expected + reverse(x)
            for i in 1:n
                @test dx[i] ≈ want rtol = 1.0e-6
            end
        end
        @test_throws RuleReadError autodiff(mode, crr_product_stored, Active, Const(crr_buffers()), Duplicated(copy(x), zero(x)))
        @test_throws RuleReadError autodiff(mode, crr_product_stored, Active, Const(crr_buffers()), BatchDuplicated(copy(x), (zero(x), zero(x))))
    end
    # Enzyme cannot always tell that these lose nothing. On Julia 1.10 it does not see that the second solve
    # fills the array again before it reads it, and on 1.12 it does not look at what the helper stores through
    # a view of `vec` in a plain reverse pass. It may refuse them, but not give a wrong gradient.
    @testset "$f is right or raises" for f in (crr_solve_twice, crr_view_constant)
        expected = crr_difference(f, x)
        @test crr_right_or_raises(() -> crr_reverse(f, x), expected)
        @test crr_right_or_raises(() -> crr_directional(f, x), sum(expected))
        @test crr_right_or_raises(() -> first(crr_batched(f, x)), expected)
        @test crr_right_or_raises(() -> last(crr_batched(f, x)), expected)
        @test crr_right_or_raises(() -> crr_batched_directional(f, x), expected)
    end
end
