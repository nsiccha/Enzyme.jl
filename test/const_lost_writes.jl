using Enzyme, Test
using Enzyme: EnzymeRules

# A function writes numbers that depend on the active input into a `Const` array through another
# object that holds the array, and then reads the array itself. The derivative of these numbers was
# lost without an error where the array came back from a call in an object that is no memory, where
# a callee put it into an object or an array of its caller, where a function that calls itself reads
# it in the next call, where a custom rule returns either the array or another one, and where the
# function that writes is only known when the program runs.

const LostWriteError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct ClwHolder
    v::Vector{Float64}
end
mutable struct ClwBox
    v::Vector{Float64}
end

# Functions with a custom rule that hand on the array they get.
clw_only(a) = a
clw_either(a) = isempty(a) ? zeros(3) : a
clw_holder(a) = ClwHolder(a)
clw_vector(a) = [a]
# In these, Julia 1.12 loads the address of the new elements from the memory that it made for them.
clw_vector_or(a) = isempty(a) ? [zero(a)] : [a]
clw_vector_of_vector(a) = isempty(a) ? [[zero(a)]] : [[a]]
clw_repeated(a) = isempty(a) ? [zero(a) for _ in 1:40] : [a for _ in 1:40]
const ClwHand = Union{
    typeof(clw_only), typeof(clw_either), typeof(clw_holder), typeof(clw_vector), typeof(clw_vector_or),
    typeof(clw_vector_of_vector), typeof(clw_repeated),
}
clw_shadow(f, a::Const) = f.val(zero(a.val))
clw_shadow(f, a) = f.val(a.dval)
function EnzymeRules.forward(config::EnzymeRules.FwdConfigWidth{1}, f::Const{<:ClwHand}, ::Type, a::Annotation)
    primal = f.val(a.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? primal : nothing
    return EnzymeRules.needs_primal(config) ? Duplicated(primal, clw_shadow(f, a)) : clw_shadow(f, a)
end
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, f::Const{<:ClwHand}, ::Type, a::Annotation)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? f.val(a.val) : nothing,
        EnzymeRules.needs_shadow(config) ? clw_shadow(f, a) : nothing, nothing,
    )
end
EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{<:ClwHand}, ::Type, ::Nothing, ::Annotation) = (nothing,)

# The array comes back in an object that is no memory, or in a vector.
clw_in_holder(a, x) = (h = clw_holder(a); h.v[1] = 2 * x[1]; a[1] * x[2])
clw_in_vector(a, x) = (h = clw_vector(a); h[1][1] = 2 * x[1]; a[1] * x[2])
clw_in_vector_or(a, x) = (h = clw_vector_or(a); h[1][1] = 2 * x[1]; a[1] * x[2])
clw_in_vector_of_vector(a, x) = (h = clw_vector_of_vector(a); h[1][1][1] = 2 * x[1]; a[1] * x[2])
clw_in_repeated(a, x) = (h = clw_repeated(a); h[7][1] = 2 * x[1]; a[1] * x[2])
clw_read_in_vector_or(a, x) = (h = clw_vector_or(a); h[1][2] * x[1] * x[2])
clw_read_in_repeated(a, x) = (h = clw_repeated(a); h[7][2] * x[1] * x[2])
@noinline clw_plain_holder(a) = ClwHolder(a)
@noinline clw_fill!(v, s) = (v[1] = 2 * s; nothing)
clw_in_plain_holder(a, x) = (h = clw_plain_holder(a); clw_fill!(h.v, x[1]); a[1] * x[2])

# A callee puts the array into an object of its caller.
@noinline clw_put!(d, a) = (d.v = a; nothing)
@noinline clw_move!(d, h) = (d.v = h.v; nothing)
@noinline clw_box(a) = ClwBox(a)
clw_put_write(a, x) = (d = ClwBox(copy(x)); clw_put!(d, a); d.v[1] = 2 * x[1]; a[1] * x[2])
clw_moved_write(a, x) = (d = ClwBox(copy(x)); clw_move!(d, clw_box(a)); d.v[1] = 2 * x[1]; a[1] * x[2])

# A function that calls itself reads the array in the next call.
@noinline function clw_down(t, x, n)
    n == 0 && return t.a[1] * x[2]
    clw_only(t.a)[1] = 2 * x[1]
    return clw_down(t, x, n - 1)
end
clw_next_call(t, x) = clw_down(t, x, 2)
@noinline function clw_down_either(t, x, n)
    n == 0 && return t.a[1] * x[2]
    clw_either(t.a)[1] = 2 * x[1]
    return clw_down_either(t, x, n - 1)
end
clw_next_call_either(t, x) = clw_down_either(t, x, 2)

# The rule may return the array or another one.
clw_one_of_two(t, x) = (clw_either(t.a)[1] = 2 * x[1]; t.a[1] * x[2])
@noinline clw_read(t, x) = t.a[1] * x[2]
clw_read_in_helper(t, x) = (clw_either(t.a)[1] = 2 * x[1]; clw_read(t, x))

# The function that writes is only known when the program runs.
@noinline clw_write!(a::Vector{Float64}, s) = (a[1] = 2 * s; nothing)
@noinline clw_write!(t::NamedTuple, s) = (t.a[1] = 2 * s; nothing)
@noinline clw_look(a, s) = a[1] * s
const CLW_WRITE = Ref{Any}(clw_write!)
const CLW_LOOK = Ref{Any}(clw_look)
clw_dispatch(a, x) = (CLW_WRITE[](a, x[1]); a[1] * x[2])
clw_dispatch_latest(a, x) = (Base.invokelatest(clw_write!, a, x[1]); a[1] * x[2])
clw_dispatch_field(t, x) = (CLW_WRITE[](t.a, x[1]); t.a[1] * x[2])
clw_dispatch_tuple(t, x) = (CLW_WRITE[](t, x[1]); t.a[1] * x[2])
@noinline clw_call_write!(a, s) = (CLW_WRITE[](a, s); nothing)
clw_dispatch_in_helper(a, x) = (clw_call_write!(a, x[1]); a[1] * x[2])
@noinline clw_nested!(a::Vector{Float64}, s) = (CLW_WRITE[](a, s); nothing)
const CLW_NESTED = Ref{Any}(clw_nested!)
clw_dispatch_twice(a, x) = (CLW_NESTED[](a, x[1]); a[1] * x[2])

# Nothing is lost here: the array is not read after the write, or something else is written.
clw_unread(a, x) = (h = clw_holder(a); h.v[1] = 2 * x[1]; x[1] * x[2])
clw_only_read(a, x) = (h = clw_holder(a); h.v[2] * x[1] * x[2] + a[2] * x[1])
clw_read_in_vector(a, x) = (h = clw_vector(a); h[1][2] * x[1] * x[2])
clw_put_read(a, x) = (d = ClwBox(copy(x)); clw_put!(d, a); d.v[2] * x[1] * x[2])
clw_read_before(a, x) = (h = clw_holder(a); r = a[1] * x[2]; h.v[1] = 2 * x[1]; r)
@noinline function clw_up(t, x, n)
    n == 0 && return 0.0
    r = t.a[1] * x[2]
    s = clw_up(t, x, n - 1)
    clw_only(t.a)[1] = 2 * x[1]
    return r + s
end
clw_read_first(t, x) = clw_up(t, x, 1)
@noinline function clw_down_other(t, x, n)
    n == 0 && return t.a[1] * x[2]
    clw_either(t.b)[1] = 2 * x[1]
    return clw_down_other(t, x, n - 1)
end
clw_other_array(t, x) = clw_down_other(t, x, 2)
clw_other_of_two(t, x) = (clw_either(t.b)[1] = 2 * x[1]; t.a[1] * x[2])

clw_dispatch_unread(a, x) = (CLW_WRITE[](a, x[1]); x[1] * x[2])
clw_dispatch_read(a, x) = (s = CLW_LOOK[](a, x[1])::Float64; s * x[2] + a[1] * x[1])
clw_dispatch_after(a, x) = (r = a[1] * x[2]; CLW_WRITE[](a, x[1]); r)
clw_dispatch_loop(a, x) = (
    for i in 1:2
        CLW_WRITE[](a, x[i])
    end; x[1] * x[2]
)
@noinline clw_write_second!(a, b, s) = (b[1] = a[1] * s; nothing)
const CLW_WRITE_SECOND = Ref{Any}(clw_write_second!)
clw_dispatch_other(t, x) = (CLW_WRITE_SECOND[](t.a, t.b, x[1]); t.a[1] * x[2])
clw_dispatch_second(t, x) = (CLW_WRITE_SECOND[](t.b, t.a, x[1]); t.a[1] * x[2])
# Only the place that is written counts, in a tuple and in an array.
@noinline clw_write_b!(t, s) = (t.b[1] = 2 * s; nothing)
@noinline clw_write_last!(a, s) = (a[2] = 2 * s; nothing)
const CLW_WRITE_B = Ref{Any}(clw_write_b!)
const CLW_WRITE_LAST = Ref{Any}(clw_write_last!)
@noinline clw_call_write_b!(t, s) = (CLW_WRITE_B[](t, s); nothing)
@noinline clw_call_write_last!(t, s) = (CLW_WRITE_LAST[](t.a, s); nothing)
clw_dispatch_b_read_a(t, x) = (CLW_WRITE_B[](t, x[1]); t.a[1] * x[2])
clw_dispatch_b_read_b(t, x) = (CLW_WRITE_B[](t, x[1]); t.b[1] * x[2])
clw_dispatch_last_read_first(a, x) = (CLW_WRITE_LAST[](a, x[1]); a[1] * x[2])
clw_dispatch_last_read_last(a, x) = (CLW_WRITE_LAST[](a, x[1]); a[2] * x[2])
clw_helper_b_read_a(t, x) = (clw_call_write_b!(t, x[1]); t.a[1] * x[2])
clw_helper_b_read_b(t, x) = (clw_call_write_b!(t, x[1]); t.b[1] * x[2])
clw_helper_last_read_first(t, x) = (clw_call_write_last!(t, x[1]); t.a[1] * x[2])
clw_helper_last_read_last(t, x) = (clw_call_write_last!(t, x[1]); t.a[2] * x[2])
# More places are read later than are kept apart (`MAX_READ_LATER_PLACES`).
@generated function clw_sum_first(t::NamedTuple{names}) where {names}
    return Expr(:call, :+, (:(t.$name[1] + t.$name[2]) for name in names if name !== :b)...)
end
clw_dispatch_b_read_many(t, x) = (CLW_WRITE_B[](t, x[1]); clw_sum_first(t) * x[2])
clw_dispatch_b_read_all(t, x) = (CLW_WRITE_B[](t, x[1]); (clw_sum_first(t) - 80 + t.b[1]) * x[2])
# A helper gets the tuple by its address, and copies it at once into an object that it makes.
mutable struct ClwTupleBox{T}
    t::T
end
@noinline clw_store_in_box!(b, s) = (b.t.b[1] = 2 * s; nothing)
@noinline clw_box_and_store!(t, s) = (clw_store_in_box!(ClwTupleBox(t), s); nothing)
clw_boxed_read_a(t, x) = (clw_box_and_store!(t, x[1]); t.a[1] * x[2])
clw_boxed_read_b(t, x) = (clw_box_and_store!(t, x[1]); t.b[1] * x[2])
clw_dispatch_both(a, x) = (clw_call_write!([0.0], x[1]); a[1] * x[2])

clw_array() = [0.5, 1.25, 2.0]
clw_two() = (; a = [0.5, 1.25, 2.0], b = [2.0])
clw_many() = (; b = [2.0], (Symbol(:a, i) => [0.5, 1.5] for i in 1:40)...)
clw_fields() = (; a = [0.5, 1.25, 2.0], b = Float64[])

function clw_reverse(f, how, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, how, Duplicated(copy(x), dx))
    return dx
end
clw_forward(f, how, x) = only(autodiff(Forward, Const(f), how, Duplicated(copy(x), [1.0, 0.0])))
clw_given(a) = Duplicated(a, Enzyme.make_zero(a))

@testset "Writes into Const arrays that are lost: $f" for (f, make) in (
        (clw_in_holder, clw_array), (clw_in_vector, clw_array), (clw_in_plain_holder, clw_array),
        (clw_in_vector_or, clw_array), (clw_in_vector_of_vector, clw_array), (clw_in_repeated, clw_array),
        (clw_put_write, clw_array), (clw_moved_write, clw_array),
        (clw_next_call, clw_fields), (clw_next_call_either, clw_fields),
        (clw_one_of_two, clw_fields), (clw_read_in_helper, clw_fields),
        (clw_dispatch, clw_array), (clw_dispatch_latest, clw_array), (clw_dispatch_field, clw_fields),
        (clw_dispatch_tuple, clw_fields), (clw_dispatch_in_helper, clw_array), (clw_dispatch_twice, clw_array),
        (clw_dispatch_second, clw_two),
        (clw_dispatch_b_read_b, clw_two), (clw_dispatch_last_read_last, clw_array),
        (clw_helper_b_read_b, clw_two), (clw_helper_last_read_last, clw_two), (clw_boxed_read_b, clw_two),
        (clw_dispatch_b_read_all, clw_many),
    )
    x = [0.5, 1.5]
    @test_throws LostWriteError clw_reverse(f, Const(make()), x)
    @test_throws LostWriteError clw_forward(f, Const(make()), x)
    @test clw_reverse(f, clw_given(make()), x) ≈ [2 * x[2], 2 * x[1]]
end

@testset "Const arrays that lose nothing: $f" for (f, make, want) in (
        (clw_unread, clw_array, [1.5, 0.5]), (clw_only_read, clw_array, [1.25 * 1.5 + 1.25, 1.25 * 0.5]),
        (clw_read_in_vector, clw_array, [1.25 * 1.5, 1.25 * 0.5]), (clw_put_read, clw_array, [1.25 * 1.5, 1.25 * 0.5]),
        (clw_read_in_vector_or, clw_array, [1.25 * 1.5, 1.25 * 0.5]), (clw_read_in_repeated, clw_array, [1.25 * 1.5, 1.25 * 0.5]),
        (clw_read_before, clw_array, [0.0, 0.5]), (clw_read_first, clw_fields, [0.0, 0.5]),
        (clw_other_array, clw_fields, [0.0, 0.5]), (clw_other_of_two, clw_fields, [0.0, 0.5]),
        (clw_dispatch_unread, clw_array, [1.5, 0.5]), (clw_dispatch_read, clw_array, [0.5 * 1.5 + 0.5, 0.5 * 0.5]),
        (clw_dispatch_after, clw_array, [0.0, 0.5]), (clw_dispatch_loop, clw_array, [1.5, 0.5]),
        (clw_dispatch_both, clw_array, [0.0, 0.5]), (clw_dispatch_other, clw_two, [0.0, 0.5]),
        (clw_dispatch_b_read_a, clw_two, [0.0, 0.5]), (clw_dispatch_last_read_first, clw_array, [0.0, 0.5]),
        (clw_helper_b_read_a, clw_two, [0.0, 0.5]), (clw_helper_last_read_first, clw_two, [0.0, 0.5]),
        (clw_boxed_read_a, clw_two, [0.0, 0.5]), (clw_dispatch_b_read_many, clw_many, [0.0, 80.0]),
    )
    x = [0.5, 1.5]
    @test clw_reverse(f, Const(make()), x) ≈ want
    @test clw_forward(f, Const(make()), x) ≈ want[1]
end
