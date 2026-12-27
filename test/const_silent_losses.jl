using Enzyme, Test

# More ways in which a function puts numbers that depend on the active input into `Const` data and
# reads them back, which lost their derivative without an error: it moves them within the array
# itself, puts an active array into a field of an object, writes them as bits, or writes them through
# a view with a list of indices.

const SilentLossError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline function csl_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end

# The function itself moves a number that it stored to another place of the array.
function csl_shifted(v, x)
    v[1] = x[1]
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    return v[2]
end
function csl_shifted_twice(v, x)
    v[1] = x[1]
    for _ in 1:2, i in length(v):-1:2
        v[i] = v[i - 1]
    end
    return v[3]
end
csl_copied(v, x) = (v[1] = x[1]; copyto!(v, 2, v, 1, 2); v[2])
csl_reversed(v, x) = (v[1] = x[1]; reverse!(v); v[3])
csl_summed(v, x) = (v[1] = x[1]; cumsum!(v, v); v[3])

# Nothing that is read comes from an active number.
function csl_scaled(v, x)
    v[1] = x[1]
    for i in eachindex(v)
        v[i] *= 0.5
    end
    return x[2]^2
end
csl_scaled_other(v, x) = (v[1] = x[1]; v[3] *= 0.5; v[3] * x[2])
function csl_moved_first(v, x)
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    s = v[2] * x[2]
    v[1] = x[1]
    return s
end
function csl_moved_unread(v, x)
    v[1] = x[1]
    for i in length(v):-1:2
        v[i] = 0.5 * v[i - 1]
    end
    return x[2]^2
end

# An active array goes into a field of the object and is read from there.
mutable struct CslBuffers
    a::Vector{Float64}
    b::Vector{Float64}
end
@noinline csl_put!(c, x) = (c.a = x; nothing)
@noinline csl_put_copy!(c, x) = (c.a = 2 .* x; nothing)
@noinline csl_put_zeros!(c, x) = (c.a = zeros(length(x)); nothing)
@noinline csl_triple!(b, a) = (
    for i in eachindex(a)
        b[i] = 3 * a[i]
    end; nothing
)
csl_put_read(c, x) = (csl_put!(c, x); csl_sum(c.a, x))
csl_put_copy_read(c, x) = (csl_put_copy!(c, x); csl_sum(c.a, x))
csl_put_used(c, x) = (csl_put!(c, x); csl_triple!(c.b, c.a); csl_sum(c.b, x))
csl_put_own(c, x) = (csl_triple!(c.b, x); c.a = c.b; csl_sum(c.a, x))

csl_put_unread(c, x) = (csl_put!(c, x); csl_sum(c.b, x))
csl_put_constant(c, x) = (csl_put_zeros!(c, x); csl_sum(c.a, x))
csl_put_length(c, x) = (csl_put!(c, x); length(c.a) * x[1])

# A helper that gets something active puts a constant array into the object.
mutable struct CslCounted
    a::Vector{Float64}
    b::Vector{Float64}
    n::Int
end
@noinline csl_load!(c, w, x) = (c.a = copy(w); c.n = length(x); nothing)
@noinline csl_load_same!(c, w, x) = (c.a = w; c.n = length(x); nothing)
@noinline csl_load_doubled!(c, w, x) = (c.a = 2 .* w; c.n = length(x); nothing)
@noinline csl_prefix(w, x) = w[1:min(length(w), length(x))]
@noinline csl_load_prefix!(c, w, x) = (c.a = csl_prefix(w, x); nothing)
csl_loaded_prefix(c, w, x) = (csl_load_prefix!(c, w, x); csl_sum(c.a, x))
@noinline csl_refresh!(c, x) = (c.a = 2 .* c.b; c.n = length(x); nothing)
csl_loaded(c, w, x) = (csl_load!(c, w, x); csl_sum(c.a, x))
csl_loaded_same(c, w, x) = (csl_load_same!(c, w, x); csl_sum(c.a, x))
csl_loaded_doubled(c, w, x) = (csl_load_doubled!(c, w, x); csl_sum(c.a, x))
csl_loaded_active(c, w, x) = (csl_load_doubled!(c, x, w); csl_sum(c.a, x))
csl_refreshed(c, x) = (csl_refresh!(c, x); csl_sum(c.a, x))

# The sign of a number is stored as a `Bool`.
@noinline csl_mask!(m, x) = (
    for i in eachindex(m)
        m[i] = signbit(x[i] - 0.5)
    end; nothing
)
csl_masked(m, x) = (csl_mask!(m, x); sum(abs2, x) * count(copy(m)))

# `flipsign` changes the bits of a number, so LLVM loads and stores it as an integer.
@noinline csl_flip!(W, x) = (view(W, :, 1) .= flipsign.(x, -1.0); nothing)
@noinline csl_flip_into!(y, W) = (y .= flipsign.(view(W, :, 1), -1.0); nothing)
@noinline csl_double!(W, x) = (view(W, :, 1) .= 2 .* x; nothing)
csl_flipped(W, x) = (csl_flip!(W, x); csl_sum(W, x))
csl_read_flipped(W, x) = (csl_double!(W, x); y = zero(x); csl_flip_into!(y, W); csl_sum(y, x))
csl_flipped_unread(W, x) = (csl_flip!(W, x); sum(abs2, x))
csl_flipped_constant(W, x) = (y = zero(x); csl_flip_into!(y, W); csl_sum(y, x))
@noinline csl_flip_own!(W) = (W .= flipsign.(W, -1.0); nothing)
csl_flipped_own(W, x) = (csl_flip_own!(W); csl_sum(W, x))

# A view with a list of indices holds that list beside the array.
@noinline csl_fill!(v, x) = (
    for i in eachindex(v)
        v[i] = 2 * x[mod1(i, length(x))]
    end; nothing
)
@noinline csl_fill_listed!(a, x) = (csl_fill!(view(vec(a), [1, 2]), x); nothing)
@noinline csl_fill_given!(a, x, list) = (csl_fill!(view(vec(a), list), x); nothing)
csl_listed(a, x) = (csl_fill_listed!(a, x); csl_sum(a, x))
csl_listed_given(a, x) = (csl_fill_given!(a, x, [1, 3]); csl_sum(a, x))
csl_listed_unread(a, x) = (csl_fill_listed!(a, x); sum(abs2, x))
@noinline csl_sum_listed(a, x) = csl_sum(view(vec(a), [1, 2]), x)
csl_listed_constant(a, x) = csl_sum_listed(a, x)

# A round of a loop leaves numbers for a later one, which reads them through a view of its own.
function csl_first_round(a, x)
    s = 0.0
    for k in 1:2
        v = view(vec(a), 1:2)
        k == 1 && csl_fill!(v, x)
        s += csl_sum(v, x)
    end
    return s
end
function csl_read_then_fill(a, x)
    s = 0.0
    for k in 1:2
        v = vec(a)
        s += csl_sum(v, x)
        csl_fill!(view(v, 1:2), x)
    end
    return s
end
function csl_read_then_fill_many(a, x)
    s = 0.0
    for k in 1:length(a)
        v = view(vec(a), 1:2)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end

# Each round reads what no other one wrote, or what it wrote itself.
function csl_own_place(a, x)
    s = 0.0
    for k in 1:3
        v = view(vec(a), k:k)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
function csl_own_place_many(a, x)
    s = 0.0
    for k in 1:length(a)
        v = view(vec(a), k:k)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
@noinline csl_next!(n) = (n[] += 1; nothing)
function csl_counted_place(a, x)
    s = 0.0
    n = Ref(0)
    for k in 1:length(a)
        csl_next!(n)
        v = view(vec(a), n[]:n[])
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
@noinline csl_zero!(v) = (fill!(v, 0.0); nothing)
function csl_filled_each(a, x)
    s = 0.0
    for k in 1:3
        v = view(vec(a), 1:3)
        isodd(k) ? csl_fill!(v, x) : csl_zero!(v)
        s += csl_sum(v, x)
    end
    return s
end

function csl_cleared_after(a, x)
    s = 0.0
    for k in 1:2
        v = view(vec(a), 1:2)
        s += csl_sum(v, x)
        csl_fill!(v, x)
        s += csl_sum(v, x)
        csl_zero!(v)
    end
    return s
end
function csl_cleared_whole(a, x)
    s = 0.0
    for k in 1:2
        v = view(vec(a), 1:2)
        fill!(a, 0.0)
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
function csl_apart(a, x)
    s = 0.0
    for k in 1:3
        v = vec(a)
        s += csl_sum(view(v, 2:3), x)
        csl_fill!(view(v, 1:1), x)
    end
    return s
end

# A helper that makes an array of constants, and moves them within it or to new memory.
@noinline csl_pushed(x) = (c = Float64[]; push!(c, 0.5); push!(c, 0.25); (c, length(x)))
@noinline csl_pushed_first(x) = (c = [0.5, 0.25]; pushfirst!(c, 2.0); (c, length(x)))
@noinline csl_inserted(x) = (c = [0.5, 0.25]; insert!(c, 2, 2.0); (c, length(x)))
@noinline csl_popped_first(x) = (c = [0.5, 0.25, 2.0]; popfirst!(c); (c, length(x)))
@noinline csl_deleted(x) = (c = [0.5, 0.25, 2.0]; deleteat!(c, 2); (c, length(x)))
@noinline csl_copied_list(x) = (c = [[0.5, 0.25]]; (copyto!(similar(c), c)[1], length(x)))
# These helpers put an active number there.
@noinline csl_copied_list_active(x) = (c = [[0.5, 2 * x[1]]]; (copyto!(similar(c), c)[1], length(x)))
@noinline csl_pushed_active(x) = (c = Float64[]; push!(c, 0.5); push!(c, 2 * x[1]); (c, length(x)))
@noinline csl_pushed_first_active(x) = (c = [0.5, 2 * x[1]]; pushfirst!(c, 2.0); (c, length(x)))
@noinline csl_chosen(x, own) = (c = fill(0.5, length(x)); copyto!(c, own ? c : x); (c, length(x)))
csl_chosen_active(x) = csl_chosen(x, length(x) > 5)
function csl_through(make, W, x)
    c = make(x)[1]
    for i in eachindex(c)
        W[i] = c[i]
    end
    return csl_sum(W, x)
end
csl_from_pushed(W, x) = csl_through(csl_pushed, W, x)
csl_from_pushed_first(W, x) = csl_through(csl_pushed_first, W, x)
csl_from_inserted(W, x) = csl_through(csl_inserted, W, x)
csl_from_popped_first(W, x) = csl_through(csl_popped_first, W, x)
csl_from_deleted(W, x) = csl_through(csl_deleted, W, x)
csl_from_copied_list(W, x) = csl_through(csl_copied_list, W, x)
csl_from_chosen_active(W, x) = csl_through(csl_chosen_active, W, x)
csl_from_copied_list_active(W, x) = csl_through(csl_copied_list_active, W, x)
csl_from_pushed_active(W, x) = csl_through(csl_pushed_active, W, x)
csl_from_pushed_first_active(W, x) = csl_through(csl_pushed_first_active, W, x)

# An array in a tuple or struct that is passed by value.
struct CslTwo
    a::Vector{Float64}
    s::Float64
    b::Vector{Float64}
end
@noinline csl_shift!(v) = (v[2] = v[1]; nothing)
@noinline csl_second(o) = o.b
csl_tuple_shifted(t, x) = (t[1][1] = x[1]; csl_shift!(t[1]); t[1][2])
csl_tuple_moved(t, x) = csl_shifted(t[1], x)
@noinline csl_count!(n, k) = (n[k] += 1.0; nothing)
csl_tuple_counted(t, x) = (t[1][1] = x[1]; csl_count!(t[1], length(x) - 1); t[1][2] * x[2])
# Here what is written through a view is read through the same array.
csl_same_view(t, x) = (v = view(vec(t[2]), 1:2); csl_fill!(v, x); csl_sum(v, x))
# Each `vec` makes an array with a shadow of its own, so the second one does not see that of the first.
csl_two_vecs(t, x) = (csl_fill!(vec(t[2]), x); csl_sum(vec(t[2]), x))
csl_view_then_vec(t, x) = (csl_fill!(view(vec(t[2]), 1:2), x); csl_sum(vec(t[2]), x))
csl_two_views(t, x) = (csl_fill!(view(vec(t[2]), 1:2), x); csl_sum(view(vec(t[2]), 1:2), x))
function csl_vec_left(t, x)
    s = 0.0
    for _ in 1:2
        v = vec(t[2])
        s += csl_sum(v, x)
        csl_fill!(v, x)
    end
    return s
end
# The helper gets that array itself, and makes the view.
@noinline csl_fill_part!(a, x) = (csl_fill!(view(vec(a), 1:2), x); nothing)
csl_part_filled(t, x) = (csl_fill_part!(reshape(t[2], 1, 9), x); csl_sum(vec(t[2]), x))
# The same two helpers deep.
@noinline csl_fill_inner!(v, x) = (csl_fill!(view(vec(parent(v)), 1:2), x); nothing)
@noinline csl_fill_outer!(a, x) = (csl_fill_inner!(view(reshape(a, 3, 3), :, 1), x); nothing)
csl_filled_two_deep(t, x) = (csl_fill_outer!(vec(t[2]), x); csl_sum(vec(t[2]), x))
# The helper gets a view of such an array and the array of the tuple itself.
@noinline csl_fill_and_read!(v, a, x) = (csl_fill!(v, x); csl_sum(a, x))
csl_view_and_array(t, x) = csl_fill_and_read!(view(vec(t[2]), 1:2), t[2], x)
# The helper gets the tuple and, behind it, one of its arrays again.
@noinline csl_put_behind!(q, s) = (q[3][1] = 2 * q[1][2][1] * s; nothing)
csl_array_behind(t, x) = (csl_put_behind!((t, 1, t[2]), x[1]); csl_sum(t[2], x))
csl_array_behind_unread(t, x) = (csl_put_behind!((t, 1, t[2]), x[1]); csl_sum(t[1], x))
# The helper itself reads there what it wrote into the array of the tuple, or the other way round.
@noinline csl_put_read_behind!(q, x) = (q[1][2][1] = 2 * x[1]; csl_sum(q[3], x))
csl_read_behind(t, x) = csl_put_read_behind!((t, 1, t[2]), x)
# The same in a helper of the helper.
@noinline csl_pass_behind!(q, x) = 1.0 * csl_put_read_behind!(q, x)
csl_read_deeper(t, x) = csl_pass_behind!((t, 1, t[2]), x)
@noinline csl_put_behind_read!(q, x) = (q[3][1] = 2 * x[1]; csl_sum(q[1][2], x))
csl_read_beside(t, x) = csl_put_behind_read!((t, 1, t[2]), x)
@noinline csl_put_apart!(q, t, s) = (t[2][1] = s; q[3][1])
csl_read_apart(t, x) = csl_put_apart!((t, 1, t[2]), t, x[1]) * x[2]
# A pair of the first array beside the tuple: the helper writes into the second one.
@noinline csl_put_second!(q, t, s) = (t[2][1] = 2 * q[1][1] * s; nothing)
csl_second_read(t, x) = (csl_put_second!((t[1], t[1]), t, x[1]); csl_sum(t[2], x))
csl_first_read(t, x) = (csl_put_second!((t[1], t[1]), t, x[1]); csl_sum(t[1], x))
# The pointer behind the tuple comes from a helper.
@noinline csl_second_of(t) = t[2]
@noinline csl_scale_behind(q, s) = q[3][1] * s
csl_behind_returned(t, x) = (t[2][1] = x[1]; csl_scale_behind((t, 1, csl_second_of(t)), x[2]))
@noinline csl_first_of(t) = t[1]
csl_behind_later(t, x) =
    (t[2][1] = x[1]; csl_scale_behind((t, 1, csl_first_of((csl_second_of(t), t[1]))), x[2]))
# The helper calls itself, or gets a view beside the pair.
@noinline csl_count_down!(q, s, n) = n == 0 ? 0.0 : (r = q[3][1]; q[1][2][1] = s; r + csl_count_down!(q, s, n - 1))
csl_read_recursive(t, x) = csl_count_down!((t, 1, t[2]), x[1], 2) * x[2]
@noinline csl_put_view!(q, v, s) = (v[1] = 2 * q[1][1] * s; nothing)
csl_view_second_read(t, x) = (csl_put_view!((t[1], t[1]), view(t[2], :, 1), x[1]); csl_sum(t[2], x))
csl_view_first_read(t, x) = (csl_put_view!((t[1], t[1]), view(t[2], :, 1), x[1]); csl_sum(t[1], x))
# It copies what the pointer leads to.
@noinline csl_scale_copied(q, s) = copy(q[3])[1] * s
csl_behind_copied(t, x) = (t[2][1] = x[1]; csl_scale_copied((t, 1, t[2]), x[2]))
# It reads first, or what it stores through the pointer is constant.
@noinline csl_read_put!(q, t, s) = (r = t[2][1]; q[3][1] = s; r)
csl_read_before(t, x) = csl_read_put!((t, 1, t[2]), t, x[1]) * x[2]
@noinline csl_put_constant!(q, x) = (q[3][1] = 2 * q[3][2]; s = csl_sum(q[1][2], x); q[1][1][1] = x[1]; s)
csl_constant_behind(t, x) = csl_put_constant!((t, 1, t[2]), x)
@noinline csl_put_both!(q, x) = (q[3][1] = 2 * q[3][2]; q[1][1][1] = x[1]; nothing)
@noinline csl_put_both_read!(q, x) = (csl_put_both!(q, x); csl_sum(q[1][2], x))
csl_constant_deeper(t, x) = csl_put_both_read!((t, 1, t[2]), x)
# It stores through a copy of the list that the tuple holds, and reads through the pointer.
@noinline csl_put_copied!(q, x) = (c = copy(q[1][2]); c[1][1] = x[1]; q[3][1][1] * x[2])
csl_copied_beside(t, x) = csl_put_copied!((t, 1, t[2]), x)
# The helper hands on the inner array itself, or a function with a rule gets the other one.
@noinline csl_put_in!(p, x) = (p[1][1] = x[1]; nothing)
@noinline csl_put_in_read!(q, x) = (csl_put_in!(q[1][2], x); q[3][1] * x[2])
csl_inner_beside(t, x) = csl_put_in_read!((t, 1, t[2][1]), x)
csl_ruled(a, s) = a[1] * s
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(csl_ruled)}, ::Type, a::Annotation, s::Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? csl_ruled(a.val, s.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, a.val[1])
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(csl_ruled)}, dret, tape, a::Annotation, s::Annotation,
    )
    width = EnzymeRules.width(config)
    ds = width == 1 ? tape * dret.val : map(Base.Fix1(*, tape), dret.val)
    return (nothing, ds)
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(csl_ruled)}, ::Type, a::Annotation, s::Annotation,
    )
    ds = EnzymeRules.width(config) == 1 ? a.val[1] * s.dval : map(Base.Fix1(*, a.val[1]), s.dval)
    EnzymeRules.needs_primal(config) || return ds
    primal = csl_ruled(a.val, s.val)
    return EnzymeRules.width(config) == 1 ? Duplicated(primal, ds) : BatchDuplicated(primal, ds)
end
csl_behind_with_rule(t, x) = (csl_put_behind!((t, 1, t[2]), x[1]); csl_sum(t[2], x) * csl_ruled(t[1], x[2]))
# A function with a rule returns the array that the caller filled, with a shadow of its own. The helper that
# calls it also gets two pointers to the other array.
csl_ruled_first(t) = t[1]
csl_ruled_chosen(t) = t[3][1] > 1 ? t[1] : t[2]
# Not just `a`: a call of a function that always returns its argument is replaced by the argument.
csl_ruled_same(a) = isempty(a) ? zero(a) : a
const CslRuledPart = Union{typeof(csl_ruled_first), typeof(csl_ruled_chosen), typeof(csl_ruled_same)}
csl_ruled_zero(a::Array) = zero(a)
csl_ruled_zero(a::Base.RefValue) = Ref(zero(a[]))
csl_ruled_shadow(config, a) =
    EnzymeRules.width(config) == 1 ? csl_ruled_zero(a) : map(csl_ruled_zero, ntuple(Returns(a), Val(EnzymeRules.width(config))))
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, f::Const{<:CslRuledPart}, ::Type, t::Annotation,
    )
    a = f.val(t.val)
    shadow = EnzymeRules.needs_shadow(config) ? csl_ruled_shadow(config, a) : nothing
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? a : nothing, shadow, nothing)
end
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{<:CslRuledPart}, ::Type, tape, ::Annotation) = (nothing,)
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, f::Const{<:CslRuledPart}, ::Type, t::Annotation,
    )
    a = f.val(t.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? a : nothing
    shadow = csl_ruled_shadow(config, a)
    EnzymeRules.needs_primal(config) || return shadow
    return EnzymeRules.width(config) == 1 ? Duplicated(a, shadow) : BatchDuplicated(a, shadow)
end
@noinline csl_read_ruled(q, s) = csl_ruled_first(q[1])[1] * s + length(q[3])
csl_ruled_beside(t, x) = (t[1] .= x; csl_read_ruled((t, 1, t[2]), x[2]))
@noinline csl_read_ruled_alone(t, s) = csl_ruled_first(t)[1] * s
csl_ruled_alone(t, x) = (t[1] .= x; csl_read_ruled_alone(t, x[2]))
@noinline csl_fill_ruled(a, x) = (a .= x; csl_ruled_same(a)[1] * x[2])
csl_ruled_array(t, x) = csl_fill_ruled(t[1], x)
# The same compiled function can return either field. The derivative is lost only
# when the rule chooses the field that the caller wrote.
csl_two_refs() = (Ref(0.5), Ref(0.25), [0.0])
csl_written_ref() = (Ref(0.5), Ref(0.25), [2.0])
csl_two_arrays() = ([0.5], [0.25], [0.0])
csl_written_array() = ([0.5], [0.25], [2.0])
csl_ruled_ref(t, x) = (t[1][] = x[1]; csl_ruled_chosen(t)[] * x[2])
csl_ruled_vector(t, x) = (t[1][1] = x[1]; csl_ruled_chosen(t)[1] * x[2])
# A helper moves what the caller wrote another way within the view it gets, and reads it.
@noinline csl_shift_read(v, s) = (v[2] = v[1]; v[2] * s)
csl_moved_in_view(t, x) = (t[2][1] = x[1]; csl_shift_read(view(vec(t[2]), 1:2), x[2]))
@noinline csl_shift_there(v, s) = (csl_shift!(v); v[2] * s)
csl_moved_there(t, x) = (t[2][1] = x[1]; csl_shift_there(view(vec(t[2]), 1:2), x[2]))
# Two helpers move it on, one after the other.
@noinline csl_shift_on!(v) = (v[3] = v[2]; nothing)
csl_moved_on(t, x) = (t[2][1] = x[1]; v = view(vec(t[2]), 1:3); csl_shift!(v); csl_shift_on!(v); v[3] * x[2])
# What it moves on is written through the same array.
csl_moved_in_same(t, x) = (v = vec(t[2]); v[1] = x[1]; csl_shift_there(view(v, 1:2), x[2]))
# A number written through one array, moved within a second one and read there.
csl_moved_in_vec(t, x) = (t[2][1] = x[1]; v = vec(t[2]); v[2] = v[1]; v[2] * x[2])
csl_moved_in_second(t, x) = (a = vec(t[2]); a[1] = x[1]; b = vec(t[2]); b[2] = b[1]; b[2] * x[2])
# It writes through one of two pointers to an array and moves the number on through the other, itself or in
# one more helper.
@noinline csl_put_and_move!(q, x) = (q[1][2][1] = x[1]; q[3][2] = q[3][1]; q[1][2][2] * x[2])
csl_moved_beside(t, x) = csl_put_and_move!((t, 1, t[2]), x)
@noinline csl_put_then_move!(q, s) = (q[1][2][1] = s; q[3][2] = q[3][1]; nothing)
@noinline csl_put_then_read(q, x) = (csl_put_then_move!(q, x[1]); q[1][2][2] * x[2])
csl_moved_below(t, x) = csl_put_then_read((t, 1, t[2]), x)
# It moves numbers in another array than the one it writes into.
@noinline csl_put_move_other!(q, s) = (q[3][1] = s; q[1][1][2] = q[1][1][1]; nothing)
csl_moved_other(t, x) = (csl_put_move_other!((t, 1, t[2]), x[1]); t[2][1] * x[2])
# The same as `csl_moved_beside`, if a branch picks the array that it writes into.
@noinline csl_pick_and_move!(q, w, c, s) = ((c ? q[3] : w)[1] = s; q[2][2] = q[2][1]; nothing)
@noinline csl_pick_then_read(q, w, c, x) = (csl_pick_and_move!((q[1][1], q[1][2], q[3]), w, c, x[1]); q[1][2][2] * x[2])
csl_moved_picked(t, w, x) = csl_pick_then_read((t, 1, t[2]), w, x[2] > 0, x)
# A number that moves within an array of the same round. If the number of rounds is fixed, LLVM may write
# them out one after the other, and the check does not see that each writes its own array first.
csl_moved_in_two_rounds(t, x) = csl_moved_in_rounds(t, x, Val(2))
csl_moved_in_rounds(t, x) = csl_moved_in_rounds(t, x, length(x) - 1)
csl_rounds(n::Int) = n
csl_rounds(::Val{N}) where {N} = N
@inline function csl_moved_in_rounds(t, x, n)
    s = 0.0
    for k in 1:csl_rounds(n)
        v = vec(t[2])
        v[1] = x[k]
        csl_shift!(view(v, 1:2))
        s += v[2] * x[3]
    end
    return s
end
# What moves within one such array is lost for a read through another one, too.
csl_vec_shifted(t, x) = (v = vec(t[2]); v[1] = x[1]; csl_shift!(v); vec(t[2])[2] * x[2])
# Of what the helper writes, the caller reads only a constant.
@noinline function csl_constant_beside_view(t, x)
    t[1][1] = 2 * t[1][3]
    v = view(vec(t[2]), 1:2)
    csl_fill!(v, x)
    return csl_sum(v, x)
end
csl_constant_beside(t, x) = csl_constant_beside_view(t, x) * t[1][1]
csl_same_header(t, x) = (v = vec(t[2]); csl_fill!(view(v, 1:2), x); csl_sum(view(v, 1:3), x))
@noinline csl_view_in(t, x) = (v = view(vec(t[2]), 1:2); csl_fill!(v, x); csl_sum(v, x))
csl_view_twice(t, x) = csl_view_in(t, x) + 2 * csl_view_in(t, x)
@noinline csl_view_prior(t, x) = (v = view(vec(t[2]), 1:2); s = csl_sum(v, x); csl_fill!(v, x); s)
csl_view_prior_twice(t, x) = csl_view_prior(t, x) + 2 * csl_view_prior(t, x)
@noinline function csl_view_both(t, x)
    v = view(vec(t[2]), 1:2)
    s = csl_sum(v, x)
    csl_fill!(v, x)
    return s + csl_sum(v, x)
end
csl_view_both_twice(t, x) = csl_view_both(t, x) + 2 * csl_view_both(t, x)
@noinline csl_header_of(t, x) = (v = vec(t[2]); csl_fill!(view(v, 1:2), x); v)
csl_view_returned(t, x) = csl_sum(csl_header_of(t, x), x)
csl_tuple_viewed(t, x) = (csl_fill!(view(vec(t[2]), 1:2), x); csl_sum(t[2], x))
# The list of indices is in the same object. Julia may put a copy of it into the view.
csl_own_list(p, x) = (csl_fill!(view(vec(p.a), p.list), x); csl_sum(p.a, x))
csl_own_list_unread(p, x) = (csl_fill!(view(vec(p.a), p.list), x); sum(abs2, x))
csl_two_returned(o, x) = (csl_fill!(csl_second(o), x); csl_sum(o.b, x) * o.s)
csl_two_filled(o, x) = (csl_fill!(o.b, x); csl_sum(o.b, x) * o.s)
# Each number goes to the next place, by way of a variable.
@noinline csl_rotate!(v) = (
    p = v[1]; for i in 2:length(v)
        q = v[i]
        v[i] = p
        p = q
    end; nothing
)
# The sum in the inner loop is a number of the same round, not one from another place.
csl_summed_within(v, x) = (
    v[1] = x[1]; for j in eachindex(v)
        s = v[j]
        for k in eachindex(x)
            s += 0.5 * k
        end
        v[j] = s
    end; v[2] * x[2]
)
csl_rotated(v, x) = (v[2] = x[1]; csl_rotate!(v); v[3])
csl_tuple_rotated(t, x) = (t[1][2] = x[1]; csl_rotate!(t[1]); t[1][3])
csl_tuple_put(t, x) = (csl_put!(t[1], x); csl_sum(t[1].a, x))
csl_tuple_shift_unread(t, x) = (t[1][1] = x[1]; csl_shift!(t[1]); x[2]^2)
csl_tuple_shift_constant(t, x) = (csl_shift!(t[1]); t[1][2] * x[1])
csl_two_read(o, x) = csl_sum(csl_second(o), x) * o.s

# Two functions that call each other, one of which writes and the other reads.
@noinline csl_write_turn!(v, x, n) = n == 0 ? 0.0 : (csl_fill!(v, x); csl_read_turn!(v, x, n - 1))
@noinline csl_read_turn!(v, x, n) = n == 0 ? 0.0 : csl_sum(v, x) + csl_write_turn!(v, x, n - 1)
csl_turns(v, x) = csl_write_turn!(v, x, 3)
csl_read_turns(v, x) = csl_read_turn!(v, x, 3)
@noinline csl_one(v, n) = n == 0 ? v : csl_other(v, n - 1)
@noinline csl_other(v, n) = n == 0 ? v : csl_one(v, n - 1)
csl_turns_returned(v, x) = (w = csl_one(v, 3); csl_fill!(w, x); csl_sum(v, x))
csl_turns_unwritten(v, x) = csl_sum(csl_other(v, 3), x)

csl_held_buffers() = (csl_buffers(),)
csl_tuple() = ([0.5, 0.25, 0.125], csl_matrix())
csl_nested_tuple() = ([0.5, 0.25, 0.125], ([0.5, 0.25], [0.125, 1.0]))
csl_nested() = ([0.5, 0.25, 0.125], [[0.5, 0.25], [0.125, 1.0]])
csl_with_list() = (; a = csl_matrix(), list = [1, 2])
csl_two() = CslTwo([0.5, 0.25, 0.125], 1.5, [0.75, 0.375, 0.25])
csl_vector() = [0.5, 0.25, 0.125]
csl_matrix() = [sin(i + j) for i in 1:3, j in 1:3]
csl_buffers() = CslBuffers(ones(3), ones(3))
csl_counted() = CslCounted(ones(3), [0.5, 0.25, 0.125], 0)
csl_mask() = fill(false, 3)

function csl_difference(f, make, x)
    h = 1.0e-6
    return map(eachindex(x)) do i
        d = [h * (j == i) for j in eachindex(x)]
        (f(make(), x .+ d) - f(make(), x .- d)) / 2h
    end
end
function csl_reverse(f, make, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Const(make()), Duplicated(copy(x), dx))
    return dx
end
csl_forward(f, make, x) = only(autodiff(Forward, f, Const(make()), Duplicated(copy(x), ones(length(x)))))
function csl_batched(f, make, x)
    dxs = (zero(x), zero(x))
    autodiff(Reverse, f, Active, Const(make()), BatchDuplicated(copy(x), dxs))
    return dxs
end
csl_batched_forward(f, make, x) =
    only(autodiff(Forward, f, Const(make()), BatchDuplicated(copy(x), (ones(length(x)), ones(length(x))))))

# A helper moves the number it stored within the array, and also stores a constant into the other one.
@noinline csl_put_moved!(q, s) = (q[1][1] = s; q[2][1] = 2 * q[2][2]; q[1][2] = q[1][1]; nothing)
csl_moved_by_helper(t, x) = (csl_put_moved!(t, x[1]); t[1][2] * x[2])
# The helper stores into an array of the tuple, or into another one, whichever a branch picks.
@noinline csl_copy_scaled!(a, b, s) = (b[1] = a[1] * s; nothing)
@noinline csl_put_either!(q, w, c, s) = (csl_copy_scaled!(q[1], c ? q[2] : w, s); nothing)
csl_either(t, w, x) = (csl_put_either!((t[2], t[1]), w, x[2] > 0, x[1]); t[1][1] * x[2])

@testset "Const data that keeps active numbers" begin
    x = [0.3, 0.7, 1.1]

    # Enzyme has no derivative for these functions of the array library on Julia 1.10.
    grown_active = VERSION < v"1.11-" ? () : ((csl_from_pushed_first_active, csl_matrix),)
    grown = VERSION < v"1.11-" ? () : (
            (csl_from_pushed_first, csl_matrix), (csl_from_popped_first, csl_matrix), (csl_from_deleted, csl_matrix),
        )

    @testset "$f raises" for (f, make) in (
            (csl_shifted, csl_vector), (csl_shifted_twice, csl_vector), (csl_copied, csl_vector),
            (csl_reversed, csl_vector), (csl_summed, csl_vector),
            (csl_put_read, csl_buffers), (csl_put_copy_read, csl_buffers), (csl_put_used, csl_buffers),
            (csl_put_own, csl_buffers),
            (csl_flipped, csl_matrix), (csl_read_flipped, csl_matrix),
            (csl_listed, csl_matrix), (csl_listed_given, csl_matrix),
            (csl_first_round, csl_matrix), (csl_read_then_fill, csl_matrix), (csl_read_then_fill_many, csl_matrix),
            (csl_from_pushed_active, csl_matrix), grown_active...,
            (csl_from_chosen_active, csl_matrix), (csl_from_copied_list_active, csl_matrix),
            (csl_tuple_shifted, csl_tuple), (csl_tuple_moved, csl_tuple), (csl_tuple_viewed, csl_tuple),
            (csl_two_vecs, csl_tuple), (csl_vec_left, csl_tuple), (csl_own_list, csl_with_list),
            (csl_view_then_vec, csl_tuple), (csl_two_views, csl_tuple),
            (csl_view_prior_twice, csl_tuple), (csl_view_both_twice, csl_tuple),
            (csl_part_filled, csl_tuple), (csl_vec_shifted, csl_tuple), (csl_filled_two_deep, csl_tuple),
            (csl_view_and_array, csl_tuple), (csl_array_behind, csl_tuple), (csl_read_behind, csl_tuple),
            (csl_read_deeper, csl_tuple), (csl_read_beside, csl_tuple), (csl_read_apart, csl_tuple), (csl_second_read, csl_tuple),
            (csl_behind_returned, csl_tuple), (csl_behind_later, csl_tuple), (csl_read_recursive, csl_tuple),
            (csl_view_second_read, csl_tuple), (csl_behind_copied, csl_tuple), (csl_moved_in_view, csl_tuple),
            (csl_copied_beside, csl_nested), (csl_moved_there, csl_tuple), (csl_moved_on, csl_tuple),
            (csl_inner_beside, csl_nested_tuple), (csl_behind_with_rule, csl_tuple),
            (csl_ruled_beside, csl_tuple), (csl_ruled_alone, csl_tuple), (csl_ruled_array, csl_tuple),
            (csl_ruled_ref, csl_written_ref), (csl_ruled_vector, csl_written_array),
            (csl_moved_in_vec, csl_tuple), (csl_moved_in_second, csl_tuple), (csl_moved_by_helper, csl_tuple),
            (csl_moved_beside, csl_tuple), (csl_moved_below, csl_tuple),
            (csl_moved_other, csl_tuple),
            (csl_rotated, csl_vector), (csl_tuple_rotated, csl_tuple), (csl_tuple_put, csl_held_buffers),
            (csl_two_returned, csl_two), (csl_two_filled, csl_two),
            (csl_turns, csl_vector), (csl_read_turns, csl_vector), (csl_turns_returned, csl_vector),
        )
        @test_throws SilentLossError csl_reverse(f, make, x)
        @test_throws SilentLossError csl_forward(f, make, x)
        @test_throws SilentLossError csl_batched(f, make, x)
        @test_throws SilentLossError csl_batched_forward(f, make, x)
    end

    # On Julia 1.10 the check cannot tell the header that `vec` makes from the array and raises, and it
    # does not see that a copied list of arrays holds constant ones only.
    rounds = VERSION < v"1.11-" ? () : (
            (csl_own_place, csl_matrix), (csl_own_place_many, csl_matrix), (csl_counted_place, csl_matrix),
            (csl_filled_each, csl_matrix),
            (csl_cleared_after, csl_matrix), (csl_cleared_whole, csl_matrix), (csl_apart, csl_matrix),
            (csl_same_view, csl_tuple), (csl_same_header, csl_tuple), (csl_view_twice, csl_tuple),
            (csl_view_returned, csl_tuple), (csl_constant_beside, csl_tuple), (csl_moved_in_rounds, csl_tuple),
            (csl_moved_in_same, csl_tuple),
            (csl_from_copied_list, csl_matrix),
        )
    # Julia 1.10 and 1.11 pass the tuple of a helper through a pointer. If the tuple holds an array twice and the
    # helper moves numbers, that raises there, though what it moves is constant.
    told_apart = VERSION < v"1.12-" ? () : ((csl_constant_behind, csl_tuple), (csl_constant_deeper, csl_tuple))
    @testset "$f keeps differentiating" for (f, make) in (
            (csl_scaled, csl_vector), (csl_scaled_other, csl_vector), (csl_summed_within, csl_vector),
            (csl_moved_first, csl_vector), (csl_moved_unread, csl_vector),
            (csl_put_unread, csl_buffers), (csl_put_constant, csl_buffers), (csl_put_length, csl_buffers),
            (csl_flipped_unread, csl_matrix), (csl_flipped_constant, csl_matrix), (csl_flipped_own, csl_matrix),
            (csl_listed_unread, csl_matrix), (csl_listed_constant, csl_matrix), rounds...,
            (csl_from_pushed, csl_matrix), (csl_from_inserted, csl_matrix), grown...,
            (csl_tuple_shift_unread, csl_tuple), (csl_tuple_shift_constant, csl_tuple), (csl_two_read, csl_two),
            (csl_turns_unwritten, csl_vector), (csl_array_behind_unread, csl_tuple),
            (csl_own_list_unread, csl_with_list), (csl_first_read, csl_tuple),
            (csl_view_first_read, csl_tuple), (csl_read_before, csl_tuple), told_apart...,
            (csl_refreshed, csl_counted), (csl_masked, csl_mask), (csl_tuple_counted, csl_tuple),
            (csl_ruled_ref, csl_two_refs), (csl_ruled_vector, csl_two_arrays),
        )
        expected = csl_difference(f, make, x)
        @test csl_reverse(f, make, x) ≈ expected rtol = 1.0e-6
        @test csl_forward(f, make, x) ≈ sum(expected) rtol = 1.0e-6
        @test all(≈(expected; rtol = 1.0e-6), csl_batched(f, make, x))
        @test all(≈(sum(expected); rtol = 1.0e-6), csl_batched_forward(f, make, x))
    end

    # This loses nothing, and whether Enzyme can tell depends on how LLVM writes the loop, which differs with
    # `--check-bounds=yes`. It may refuse the function, but not give a wrong gradient.
    @testset "csl_moved_in_two_rounds is right or raises" begin
        expected = csl_difference(csl_moved_in_two_rounds, csl_tuple, x)
        for (g, want) in (
                (csl_reverse, expected), (csl_forward, sum(expected)),
                (first ∘ csl_batched, expected), (last ∘ csl_batched, expected),
                (first ∘ csl_batched_forward, sum(expected)), (last ∘ csl_batched_forward, sum(expected)),
            )
            @test try
                all(isapprox.(g(csl_moved_in_two_rounds, csl_tuple, x), want; rtol = 1.0e-6))
            catch err
                err isa SilentLossError || rethrow()
                true
            end
        end
    end

    # Of two constant arguments, one gives what is put into the other.
    w = [0.5, 0.25, 0.125]
    @testset "$f keeps differentiating" for f in (
            csl_loaded, csl_loaded_same, csl_loaded_doubled, csl_loaded_prefix,
        )
        expected = csl_difference((c, x) -> f(c, w, x), csl_counted, x)
        dx = zero(x)
        autodiff(Reverse, f, Active, Const(csl_counted()), Const(w), Duplicated(copy(x), dx))
        @test dx ≈ expected rtol = 1.0e-6
        d = only(autodiff(Forward, f, Const(csl_counted()), Const(w), Duplicated(copy(x), ones(3))))
        @test d ≈ sum(expected) rtol = 1.0e-6
    end
    @test_throws SilentLossError autodiff(
        Reverse, csl_loaded_active, Active, Const(csl_counted()), Const(w), Duplicated(copy(x), zero(x)),
    )
    @test_throws SilentLossError autodiff(
        Forward, csl_loaded_active, Const(csl_counted()), Const(w), Duplicated(copy(x), ones(3)),
    )

    for (f, other) in ((csl_either, w), (csl_moved_picked, csl_matrix()))
        @test_throws SilentLossError autodiff(
            Reverse, f, Active, Const(csl_tuple()), Const(other), Duplicated(copy(x), zero(x)),
        )
        @test_throws SilentLossError autodiff(
            Forward, f, Const(csl_tuple()), Const(other), Duplicated(copy(x), ones(3)),
        )
    end
end
