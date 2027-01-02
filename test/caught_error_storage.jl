using Enzyme, LinearAlgebra, Test

# An error can hold data of the function that threw it, such as the array in a `BoundsError`. Enzyme has no
# derivative for what a `catch` block reads from its error, and lost that of numbers stored there without an error.
struct CESError <: Exception
    b::Vector{Float64}
end
mutable struct CESNumber <: Exception
    v::Float64
end
@noinline ces_get(b, i) = b[i]
@noinline ces_throw(b) = throw(CESError(b))
@noinline ces_throw_number(m) = throw(m)
@noinline ces_put!(b, v) = (b[1] = v; nothing)
@noinline ces_solve(y) = y > 0.5 ? throw(DomainError(y, "too large")) : 2y
@noinline ces_log(io, e, v) = (print(io, e, " ", v); nothing)

# These store `x[1]` in `b` through the error, and then read it from `b`.
ces_typed(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = x[1]
    end; b[1] * x[1]
)
ces_dynamic(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        e.a[1] = x[1]
    end; b[1] * x[1]
)
ces_helper(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        ces_put!(e.a::Vector{Float64}, x[1])
    end; b[1] * x[1]
)
ces_own(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        (e::CESError).b[1] = x[1]
    end; b[1] * x[1]
)
ces_number(x) = (
    m = CESNumber(3.0); try
        ces_throw_number(m)
    catch e
        (e::CESNumber).v = x[1]
    end; m.v * x[1]
)
ces_copyto(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        copyto!(e.a::Vector{Float64}, x)
    end; b[1] * x[1]
)
ces_broadcast(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64}) .= 2 .* x
    end; b[1] * x[1]
)
ces_view(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        v = view(e.a, 1:1)
        v[1] = x[1]
    end; b[1] * x[1]
)
# The store comes after the `catch` block.
ces_after(x) = (
    b = [3.0, 4.0]; r = try
        ces_get(b, 5)
    catch e
        e
    end; (r.a::Vector{Float64})[1] = x[1]; b[1] * x[1]
)
ces_kept(x) = (
    b = [3.0, 4.0]; r = Ref{Any}(); try
        ces_get(b, 5)
    catch e
        r[] = e
    end; (r[].a::Vector{Float64})[1] = x[1]; b[1] * x[1]
)
ces_chosen(x) = (
    b = [3.0, 4.0]; c = zeros(2); a = try
        ces_get(b, 5)
        c
    catch e
        e.a::Vector{Float64}
    end; a[1] = x[1]; b[1] * x[1]
)
@noinline ces_catcher!(b, v) = (
    try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = v
    end; nothing
)
ces_below(x) = (b = [3.0, 4.0]; ces_catcher!(b, x[1]); b[1] * x[1])

# The same with other errors, helpers and ways to write.
struct CESTwo <: Exception
    p::Vector{Float64}
    q::Vector{Float64}
end
mutable struct CESReport
    err::Any
    work::Vector{Float64}
end
@noinline ces_find(b, i) = i == -7 ? error("no") : b[i]
@noinline ces_throw_two(p, q) = isempty(p) ? error("no") : throw(CESTwo(p, q))
@noinline ces_second(p, q) = q
@noinline ces_pick!(e, c, v) = (a = v > 0.3 ? (e.a::Vector{Float64}) : c; a[1] = v; nothing)
@noinline ces_double(e::CESError) = 2 .* e.b
@noinline ces_diagonal(b) = Diagonal(2 .* b)
@noinline ces_report(e, w) = CESReport(e, w)
const CES_SECOND = Ref{Any}(ces_second)
ces_second_array(x) = (
    p = [3.0, 4.0]; q = [5.0, 6.0]; try
        ces_throw_two(p, q)
    catch e
        (CES_SECOND[]((e::CESTwo).p, e.q)::Vector{Float64})[1] = x[1]
    end; q[1] * x[1]
)
ces_picked(x) = (
    b = [3.0, 4.0]; c = zeros(2); try
        ces_find(b, 5)
    catch e
        ces_pick!(e, c, x[1])
    end; b[1] * x[1]
)
ces_mixed(x) = (
    b = [3.0, 4.0]; d = [5.0, 6.0]; r = Ref{Any}(); try
        ces_find(b, 5)
    catch e
        r[] = e
    end; try
        ces_find(d, 5)
    catch e2
        a = x[1] > 0.3 ? (r[].a::Vector{Float64}) : (e2.a::Vector{Float64})
        a[1] = x[1]
    end; b[1] * x[1]
)
ces_axpy(x) = (
    b = [3.0, 4.0]; try
        ces_find(b, 5)
    catch e
        BLAS.axpy!(2.0, x, e.a::Vector{Float64})
    end; b[1] * x[1]
)
ces_grown(x) = (
    b = [3.0, 4.0]; try
        ces_find(b, 5)
    catch e
        push!(e.a::Vector{Float64}, x[1])
    end; b[3] * x[1]
)
# Through a pointer to its elements, a view, a function that calls a method, and an empty array that grows.
const CES_SET = Ref{Any}((a, v) -> (a[1] = v; nothing))
@noinline ces_pass!(a, v) = (CES_SET[](a, v); nothing)
mutable struct CESPointer
    p::Ptr{Float64}
end
@noinline ces_pointer(a) = CESPointer(pointer(a))
const CES_POINTER = Ref{Any}(ces_pointer)
ces_boxed_pointer(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        GC.@preserve b unsafe_store!(pointer(e.a)::Ptr{Float64}, x[1])
    end; b[1] * x[1]
)
ces_pointer_copy(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        GC.@preserve b x unsafe_copyto!(pointer(e.a)::Ptr{Float64}, pointer(x), 2)
    end; b[1] * x[1]
)
ces_pointer_field(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        GC.@preserve b unsafe_store!((CES_POINTER[](e.a)::CESPointer).p, x[1])
    end; b[1] * x[1]
)
ces_view_dynamic(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        CES_SET[](view(e.a::Vector{Float64}, 1:1), x[1])
    end; b[1] * x[1]
)
ces_adjoint_dynamic(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        CES_SET[]((e.a::Vector{Float64})', x[1])
    end; b[1] * x[1]
)
ces_passed_on(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        ces_pass!(e.a::Vector{Float64}, x[1])
    end; b[1] * x[1]
)
ces_from_empty(x) = (
    b = Float64[]; try
        ces_get(b, 5)
    catch e
        push!(e.a, x[1])
    end; b[1] * x[1]
)
ces_mapped(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        map!(v -> v * x[1], e.a, e.a)
    end; b[1] * x[1]
)
ces_scaled(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        e.a .*= x[1]
    end; b[1] * x[1]
)
# Together with other arrays: keyword arguments and a closure.
@noinline ces_put_from!(; a, v) = (a[1] = v[1]; nothing)
@noinline ces_run(f) = (f(); nothing)
const CES_RUN = Ref{Any}(ces_run)
ces_keywords(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        ces_put_from!(; a = e.a, v = x)
    end; b[1] * x[1]
)
ces_do_block(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        ces_run() do
            e.a[1] = x[1]
        end
    end; b[1] * x[1]
)
ces_do_block_dynamic(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        a = e.a::Vector{Float64}
        CES_RUN[]() do
            a[1] = x[1]
        end
    end; b[1] * x[1]
)
# The error holds what is called, or that is made from its array: a closure or a struct with the array.
struct CESCallback <: Exception
    f::Any
end
struct CESSetter
    a::Vector{Float64}
end
(s::CESSetter)(v) = (s.a[1] = v; nothing)
@noinline ces_throw_callback(f) = throw(CESCallback(f))
@noinline ces_setter(a) = v -> (a[1] = v; nothing)
const CES_SETTER = Ref{Any}(ces_setter)
ces_called_struct(x) = (
    b = [3.0, 4.0]; try
        ces_throw_callback(CESSetter(b))
    catch e
        e.f(x[1])
    end; b[1] * x[1]
)
ces_called_closure(x) = (
    b = [3.0, 4.0]; try
        ces_throw_callback(v -> (b[1] = v; nothing))
    catch e
        e.f(x[1])
    end; b[1] * x[1]
)
ces_called_made(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        CES_SETTER[](e.a)(x[1])
    end; b[1] * x[1]
)
# A helper puts a number or an array into a list, or into a field that holds anything.
@noinline ces_put_any!(l, v) = (l[1] = v; nothing)
ces_put_number(x) = (
    l = Any[3.0, 4.0]; try
        ces_get(l, 5)
    catch e
        ces_put_any!(e.a::Vector{Any}, x[1])
    end; (l[1]::Float64) * x[1]
)
ces_put_array(x) = (
    l = [[3.0], [4.0]]; try
        ces_get(l, 5)
    catch e
        ces_put_any!(e.a::Vector{Vector{Float64}}, 2 .* x)
    end; l[1][1] * x[1]
)
mutable struct CESField
    a::Any
end
@noinline ces_bound(m) = throw(BoundsError(m, 1))
@noinline ces_put_field!(m, v) = (m.a = v; nothing)
ces_put_in_field(x) = (
    m = CESField(3.0); try
        ces_bound(m)
    catch e
        ces_put_field!(e.a::CESField, x[1])
    end; (m.a::Float64) * x[1]
)
# A helper that others call as well gets its array from a function that it hands a tuple.
@noinline ces_first_of(t) = t[1]
@noinline ces_through_tuple!(c, b, v) = (
    try
        ces_get(b, 5)
    catch e
        ces_first_of((e.a::Vector{Float64}, 1, 2.0))[1] = v
    end; c[1] = 2.0; nothing
)
ces_after_tuple(x) = (
    b = [3.0, 4.0]; d = [5.0, 6.0]; f = [7.0, 8.0]; ces_first_of((f, 2, 3.0))[2] = 1.0; try
        ces_get(d, 5)
    catch e
        ces_through_tuple!(e.a::Vector{Float64}, b, x[1])
    end; ces_through_tuple!(d, f, 1.0); b[1] * x[1]
)
mutable struct CESAtomic
    @atomic v::Float64
end
ces_atomic_swap(x) = (
    m = CESAtomic(3.0); try
        ces_bound(m)
    catch e
        @atomicswap (e.a::CESAtomic).v = x[1]
    end; (@atomic m.v) * x[1]
)
ces_atomic_add(x) = (
    m = CESAtomic(3.0); try
        ces_bound(m)
    catch e
        @atomic (e.a::CESAtomic).v += x[1]
    end; (@atomic m.v) * x[1]
)
const CES_LOST = (
    ces_typed, ces_dynamic, ces_helper, ces_own, ces_number, ces_copyto, ces_broadcast, ces_view, ces_after, ces_kept,
    ces_chosen, ces_below, ces_second_array, ces_picked, ces_mixed, ces_axpy, ces_grown, ces_boxed_pointer,
    ces_pointer_copy, ces_pointer_field, ces_view_dynamic, ces_adjoint_dynamic, ces_passed_on, ces_from_empty, ces_mapped,
    ces_scaled, ces_called_struct, ces_called_closure, ces_called_made,
    ces_put_number, ces_put_array, ces_put_in_field, ces_after_tuple, ces_atomic_swap, ces_atomic_add,
)
struct CESNode
    a::Any
    b::Any
end
const CES_LOST_WITH_OTHERS = (ces_keywords, ces_do_block, ces_do_block_dynamic)

# No number with a derivative goes through the error, or the program never gets there.
ces_read(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        s = (e.a::Vector{Float64})[2]
    end; s * x[1]
)
ces_copy(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        c = copy(e.a::Vector{Float64})
        c[1] = x[1]
        s = c[1] * c[2]
    end; s
)
ces_copy_dynamic(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_get(b, 5)
    catch e
        c = copy(e.a)
        c[1] = x[1]
        s = (c[1] * c[2])::Float64
    end; s
)
ces_other(x) = (
    b = [3.0, 4.0]; c = zeros(2); try
        ces_get(b, 5)
    catch e
        c[1] = x[1]
        c[2] = (e.a::Vector{Float64})[2]
    end; c[1] * c[2]
)
ces_not_thrown(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 1)
    catch e
        (e.a::Vector{Float64})[1] = x[1]
    end; b[1] * x[1]
)
ces_other_chosen(x) = (
    b = [3.0, 4.0]; c = zeros(2); a = try
        ces_get(b, 1)
        c
    catch e
        e.a::Vector{Float64}
    end; a[1] = x[1]; c[1] * x[2]
)
ces_fallback(x) = (
    r = try
        ces_solve(x[1])
    catch e
        e isa DomainError || rethrow()
        3 * x[1]
    end; r * x[2]
)
ces_rethrow(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 1)
    catch e
        rethrow()
    end; b[1] = x[1]; b[1] * x[1]
)
# What is written to is not part of the error.
ces_not_picked(x) = (
    b = [3.0, 4.0]; c = zeros(2); try
        ces_find(b, 5)
    catch e
        ces_pick!(e, c, 0.1 * x[1])
    end; c[1] * x[2]
)
ces_new_array(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_throw(b)
    catch e
        e isa CESError || rethrow()
        c = ces_double(e)
        c[1] = x[1]
        s = c[1] * c[2]
    end; s
)
ces_wrapped(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_throw(b)
    catch e
        D = ces_diagonal((e::CESError).b)
        D.diag[1] = x[1]
        s = D.diag[1] * D.diag[2]
    end; s
)
ces_with_report(x) = (
    w = zeros(2); b = [3.0, 4.0]; s = 0.0; try
        ces_find(b, 5)
    catch e
        r = ces_report(e, w)
        r.work[1] = x[1]
        s = r.work[1] * x[2]
    end; s
)
ces_grown_copy(x) = (
    b = [3.0, 4.0]; s = 0.0; try
        ces_find(b, 5)
    catch e
        c = copy(e.a)::Vector{Float64}
        push!(c, x[1])
        s = c[1] * c[3]
    end; s
)
# No error is thrown. Another array grows with the same function of Julia as the one in the `catch` block.
ces_other_grown(x) = (
    b = [3.0, 4.0]; out = Float64[]; for k in 1:3
        push!(out, k * x[1])
    end; try
        ces_find(b, 1)
    catch e
        c = copy(e.a)::Vector{Float64}
        push!(c, 1.0)
        print(devnull, c)
    end; out[2] * x[2]
)
ces_grown_with_constant(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; b[3] * x[1]
)
# The length and the elements of an array that grew are read after the `catch`. An array made in the function itself
# can change through the error, or in the function that throws.
ces_length_after_growth(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; length(b) * x[1]
)
ces_sum_after_growth(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; sum(b) * x[1]
)
@noinline ces_grow_and_throw(b) = (push!(b, 7.0); throw(CESError(b)))
ces_grown_by_callee(x) = (
    b = [3.0, 4.0]; try
        ces_grow_and_throw(b)
    catch
    end; b[3] * x[1]
)
# What a dynamic call gets holds the error and numbers with a derivative: a tuple, keyword arguments, or many arrays.
@noinline ces_get_or_stop(b, i) = i == -7 ? error("no") : b[i]
@noinline ces_second_product(t) = t[2][1] * t[2][2]
ces_error_and_numbers(x) = (
    b = [3.0, 4.0]; w = 2 .* x; s = 0.0; try
        ces_get_or_stop(b, 5)
    catch e
        s = ces_second_product((e, w))::Float64
    end; s
)
@noinline ces_keyword_product(; err, w) = w[1] * w[2]
ces_error_in_keyword(x) = (
    b = [3.0, 4.0]; w = 2 .* x; s = 0.0; try
        ces_get_or_stop(b, 5)
    catch e
        s = ces_keyword_product(; err = e, w)::Float64
    end; s
)
@noinline ces_many(e, x) = [[k * x[1]] for k in 1:10_050]
@noinline ces_first_two(l) = l[1][1] + l[2][1]
const CES_MANY = Ref{Any}(ces_many)
const CES_FIRST_TWO = Ref{Any}(ces_first_two)
ces_many_arrays(x) = (
    s = 0.0; try
        ces_get([3.0, 4.0], 5)
    catch e
        s = CES_FIRST_TWO[](CES_MANY[](e, x))::Float64
    end; s
)
# The error holds the array with the derivative, which the program gets back from a method.
@noinline ces_given_back(e, y) = (e isa CESError || rethrow(); y)
const CES_GIVEN_BACK = Ref{Any}(ces_given_back)
const CES_SQUARES = Ref{Any}(y -> sum(abs2, y))
ces_recovered(x) = (
    y = 2 .* x; s = 0.0; try
        ces_throw(y)
    catch e
        s = CES_SQUARES[](CES_GIVEN_BACK[](e, y))::Float64
    end; s
)
# A copy from the error replaces the array only in some rounds of the loop.
ces_replaced_in_loop(x) = (
    b = [3.0, 4.0]; d = zeros(2); a = d; for k in 1:4
        try
            ces_get_or_stop(b, k)
        catch e
            c = copy(e.a)::Vector{Float64}
            a = k == 3 ? c : a
        end
        a[1] += k * x[1]
        a[2] += x[2]
    end; a[1] * a[2] + d[1] * d[2]
)
# A function with a `try` returns an array, and its caller writes there. The array is none of the error.
@noinline ces_twice(e, b) = (e isa BoundsError || rethrow(); 2 .* b)
@noinline ces_or_twice(b, i) =
try
    ces_get_or_stop(b, i)
    b
catch e
    ces_twice(e, b)
end
@noinline ces_or_error(b, i) =
try
    ces_get_or_stop(b, i)
    b
catch e
    e.a::Vector{Float64}
end
ces_new_returned(x) = (b = [3.0, 4.0]; y = ces_or_twice(b, 5); y[1] = x[1]; y[1] * y[2] * x[2])
ces_same_returned(x) = (b = [3.0, 4.0]; a = ces_or_error(b, 1); a[1] = x[1]; b[1] * x[1])
# A method gets the array of the error and an empty list of the program, which grows.
@noinline ces_pair(a, o) = (a, o)
@noinline ces_collect!(t, v) = (push!(t[2], v); nothing)
const CES_PAIR = Ref{Any}(ces_pair)
const CES_COLLECT = Ref{Any}(ces_collect!)
ces_collected(x) = (
    b = [3.0, 4.0]; o = Float64[]; try
        ces_get(b, 5)
    catch e
        CES_COLLECT[](CES_PAIR[](e.a, o), x[1])
    end; o[1] * x[2]
)
# Functions that are not inlined repair an array that the error holds as well.
@noinline ces_repair!(e, y, v) = (y[1] = 3 * v; nothing)
const CES_REPAIR = Ref{Any}(ces_repair!)
ces_repaired(x) = (
    y = 2 .* x; try
        ces_throw(y)
    catch e
        ces_repair!(e, y, x[1])
        CES_REPAIR[](e, y, y[1] * x[2])
    end; sum(abs2, y)
)
# A function writes into a copy of the array of the error in one call, and in another into the array of the program, which
# the error holds, too.
ces_copy_and_own(x) = (
    y = 2 .* x; s = 0.0; try
        ces_get(y, 5)
    catch e
        c = copy(e.a)::Vector{Float64}
        ces_put!(c, x[1])
        ces_put!(y, x[2])
        s = y[1] * y[2]
    end; s
)
ces_copy_and_own_grown(x) = (
    y = 2 .* x; s = 0.0; try
        ces_get(y, 5)
    catch e
        c = copy(e.a)::Vector{Float64}
        append!(c, x)
        append!(y, x)
        s = y[1] * y[3]
    end; s
)
ces_copy_and_own_nested(x) = (
    y = 2 .* x; b = [3.0, 4.0]; s = 0.0; try
        ces_get(y, 5)
    catch
        try
            ces_get(b, 5)
        catch e
            c = copy(e.a)::Vector{Float64}
            ces_put!(c, x[1])
            ces_put!(y, x[2])
            s = y[1] * y[2] * c[1]
        end
    end; s
)
@noinline ces_guarded(b, v) =
try
    ces_get(b, 5)
catch e
    c = copy(e.a)::Vector{Float64}
    ces_put!(c, v)
    c[1] * c[2]
end
ces_copy_below(x) = (
    y = 2 .* x; try
        ces_get(y, 5)
    catch
        ces_put!(y, ces_guarded([3.0, 4.0], x[1]))
    end; y[1] * y[2]
)
# A function that writes into a copy calls itself.
@noinline ces_count_down!(a, v, n) = (a[1] = v; n == 0 ? nothing : ces_count_down!(a, 2 * v, n - 1))
ces_copy_recursive(x) = (
    y = 2 .* x; s = 0.0; try
        ces_get(y, 5)
    catch e
        c = copy(e.a)::Vector{Float64}
        ces_count_down!(c, x[1], 2)
        ces_count_down!(y, x[2], 1)
        s = y[1] * y[2] * c[1]
    end; s
)
# The function that is differentiated calls itself with a copy.
function ces_calls_itself(y, v, n)
    n == 0 && (y[1] = v; return y[1] * y[2])
    s = 0.0
    try
        ces_get(y, 5)
    catch
        try
            ces_get([3.0, 4.0], 5)
        catch e
            c = copy(e.a)::Vector{Float64}
            s = ces_calls_itself(c, v, n - 1)
            y[1] = v * s
        end
    end
    return y[1] * y[2] + s
end
ces_calls_itself(x) = ces_calls_itself(2 .* x, x[2], 1)
# An atomic counter is no number that has a derivative.
mutable struct CESCounter
    @atomic n::Int
end
ces_counted(x) = (
    c = CESCounter(0); y = zeros(2); try
        ces_bound(c)
    catch e
        @atomic (e.a::CESCounter).n += 1
        y[1] = x[1]
    end; y[1] * x[2] + (@atomic c.n)
)
ces_exchanged(x) = (
    c = CESCounter(0); y = zeros(2); n = [3, 4]; try
        ces_bound(c)
    catch e
        @atomicswap (e.a::CESCounter).n = n[x[1] > 0 ? 1 : 2]
        y[1] = x[1]
    end; y[1] * x[2] * (@atomic c.n)
)
# A helper that gets a number too, and writes text or an integer through the error, which can hold no derivative.
const CES_NAMES = ["ccc", "dddd"]
@noinline ces_note_beside!(l, y, note, v) = (l[1] = note; y[1] = v; nothing)
ces_notes_text(x) = (
    l = ["a", "bb"]; y = zeros(1); try
        ces_get(l, 5)
    catch e
        ces_note_beside!(e.a::Vector{String}, y, CES_NAMES[x[1] > 0 ? 1 : 2], x[1])
    end; y[1] * x[2] * length(l[1])
)
ces_notes_integers(x) = (
    l = [[1], [2]]; y = zeros(1); try
        ces_get(l, 5)
    catch e
        ces_note_beside!(e.a::Vector{Vector{Int}}, y, [3, 4], x[1])
    end; y[1] * x[2] * l[1][1]
)
mutable struct CESState
    @atomic n::Int
    note::String
    y::Vector{Float64}
end
@noinline ces_note_state!(m, note, v) = (m.note = note; 2 * v)
@noinline ces_count_state!(m, v) = (@atomic m.n += 1; 2 * v)
ces_notes_in_state(x) = (
    m = CESState(0, "", [x[1]]); r = 0.0; try
        ces_bound(m)
    catch e
        r = ces_note_state!(e.a::CESState, CES_NAMES[x[1] > 0 ? 1 : 2], x[2])
    end; r * m.y[1] * length(m.note)
)
ces_counts_in_state(x) = (
    m = CESState(0, "", [x[1]]); r = 0.0; try
        ces_bound(m)
    catch e
        r = ces_count_state!(e.a::CESState, x[2])
    end; r * m.y[1] * (@atomic m.n)
)
# The function that throws only reads a list of anything, with a call of Julia's runtime.
ces_kept_in_list(x) = (
    l = Any[x[1], 4.0]; try
        ces_get(l, 5)
    catch
    end; (l[1]::Float64) * x[1]
)
ces_replaced_in_list(x) = (
    l = Any[3.0, 4.0]; try
        ces_get(l, 5)
    catch
        l[1] = x[1]
    end; (l[1]::Float64) * x[1]
)
const CES_RIGHT = (
    ces_read, ces_copy, ces_copy_dynamic, ces_other, ces_not_thrown, ces_other_chosen, ces_fallback, ces_rethrow,
    ces_not_picked, ces_new_array, ces_wrapped, ces_with_report, ces_grown_copy, ces_other_grown, ces_grown_with_constant,
    ces_error_and_numbers, ces_many_arrays, ces_recovered, ces_replaced_in_loop, ces_new_returned, ces_same_returned,
    ces_collected, ces_repaired, ces_copy_and_own, ces_copy_and_own_grown, ces_copy_and_own_nested, ces_copy_below,
    ces_copy_recursive, ces_calls_itself, ces_counted, ces_notes_text, ces_notes_integers, ces_notes_in_state,
    ces_counts_in_state, ces_length_after_growth, ces_sum_after_growth, ces_grown_by_callee,
    ces_kept_in_list, ces_replaced_in_list,
    # libEnzyme cannot differentiate this exchange on Julia 1.10.
    (VERSION >= v"1.11" ? (ces_exchanged,) : ())...,
)
# With runtime activity only: the plain modes refuse them for another reason on some versions of Julia.
ces_constant(x) = (
    b = [3.0, 4.0]; try
        ces_get(b, 5)
    catch e
        (e.a::Vector{Float64})[1] = 7.0
    end; b[1] * x[1]
)
ces_message(x) = (
    b = [3.0, 4.0]; n = 0; try
        ces_get(b, 5)
    catch e
        n = length(sprint(showerror, e))
    end; b[1] * x[1] + 0 * n
)
ces_logged(x) = (
    io = IOBuffer(); try
        ces_solve(x[1])
    catch e
        ces_log(io, e, x[1])
    end; x[1] * x[2] + 0 * position(io)
)
ces_constants_in_list(x) = (
    l = Any[3.0, 4.0]; try
        ces_get(l, 5)
    catch
    end; (l[1]::Float64) * x[1]
)
const CES_RIGHT_WITH_RUNTIME_ACTIVITY = (ces_constant, ces_message, ces_logged, ces_constants_in_list)

function ces_differences(f, x)
    d = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        d[i] = (f(up) - f(down)) / 2.0e-6
    end
    return d
end
function ces_gradient(mode, f, x)
    dx = zero(x)
    autodiff(mode, Const(f), Active, Duplicated(copy(x), dx))
    return dx
end
# Two gradients at once, with the seeds 1 and 3.
ces_into!(out, f, x) = (out[] = f(x); nothing)
function ces_gradients(mode, f, x)
    dx = (zero(x), zero(x))
    out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(3.0)))
    autodiff(mode, Const(ces_into!), Const, out, Const(f), BatchDuplicated(copy(x), dx))
    return dx
end
ces_forward(mode, f, x, dx) = autodiff(mode, Const(f), Duplicated, Duplicated(copy(x), dx))[1]

const CES_REVERSE = (Reverse, set_runtime_activity(Reverse))
const CES_FORWARD = (Forward, set_runtime_activity(Forward))
const CES_RAISES = Enzyme.Compiler.EnzymeRuntimeActivityError
const CES_CAUGHT = Enzyme.Compiler.EnzymeCaughtExceptionError

# An atomic addition also reads the number that the error has, which raises first on some versions of Julia.
const CES_READS_OR_RAISES = Union{CES_RAISES, Enzyme.Compiler.EnzymeExceptionPayloadError}

@testset "A number stored through a caught error: $f" for f in CES_LOST
    x = [0.6, 1.3]
    raised = f === ces_atomic_add ? CES_READS_OR_RAISES : CES_RAISES
    for mode in CES_REVERSE
        @test_throws raised ces_gradient(mode, f, x)
        @test_throws raised ces_gradients(mode, f, x)
    end
    for mode in CES_FORWARD
        @test_throws raised ces_forward(mode, f, x, [1.0, 0.0])
    end
end

function ces_check(f, reverse, forward)
    x = [0.6, 1.3]
    want = ces_differences(f, x)
    for mode in reverse
        @test ces_gradient(mode, f, x) ≈ want rtol = 1.0e-6 atol = 1.0e-9
        dx = ces_gradients(mode, f, x)
        @test dx[1] ≈ want rtol = 1.0e-6 atol = 1.0e-9
        @test dx[2] ≈ 3 .* want rtol = 1.0e-6 atol = 1.0e-9
    end
    for mode in forward
        @test ces_forward(mode, f, x, [1.0, 0.0]) ≈ want[1] rtol = 1.0e-6 atol = 1.0e-9
        @test ces_forward(mode, f, x, [0.0, 1.0]) ≈ want[2] rtol = 1.0e-6 atol = 1.0e-9
    end
    return
end

@testset "A program that catches an error: $f" for f in CES_RIGHT
    ces_check(f, CES_REVERSE, CES_FORWARD)
end

# An array that grows through the error, or in the function that throws, and is read after the `catch`. Reverse once
# read the length and the elements from before the `try` where the array was made in the function itself.
mutable struct CESHolder
    w::Vector{Float64}
end
ces_grow!(b) = (
    try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; nothing
)
ces_made_length(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; length(b) * x^2
)
ces_made_sum(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; sum(b) * x^2
)
ces_made_last(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; b[3] * x^2
)
ces_made_changed(x) = (
    b = [3.0, 4.0]; try
        ces_throw(b)
    catch e
        (e::CESError).b[2] = 9.0
    end; b[2] * x^2
)
ces_made_grown_by_callee(x) = (
    b = [3.0, 4.0]; try
        ces_grow_and_throw(b)
    catch
    end; b[3] * x^2
)
ces_made_in_field(x) = (
    h = CESHolder([3.0, 4.0]); try
        ces_throw(h.w)
    catch e
        push!((e::CESError).b, 7.0)
    end; sum(h.w) * x^2
)
ces_made_either(x) = (
    b = x > 0 ? [3.0, 4.0] : [1.0]; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; sum(b) * x^2
)
@noinline ces_grown_argument(b) = (ces_grow!(b); length(b) * b[3])
ces_made_by_caller(x) = ces_grown_argument([3.0, 4.0]) * x^2
ces_store!(o, f, y) = (o[] = f(y[]); nothing)
ces_slope(f, x) = autodiff(Reverse, f, Active, Active(x))[1][1]

@testset "An array that changed through the error: $f" for (f, factor, twice) in (
        (ces_made_length, 3.0, true), (ces_made_sum, 14.0, true), (ces_made_last, 7.0, true),
        (ces_made_in_field, 14.0, true), (ces_made_either, 14.0, true), (ces_made_grown_by_callee, 7.0, true),
        # Not differentiated twice: from Julia 1.12 on that raises an error, also without a change of the array's length.
        (ces_made_changed, 9.0, false), (ces_made_by_caller, 21.0, false),
    )
    x = 0.7
    for mode in (ReverseWithPrimal, set_runtime_activity(ReverseWithPrimal))
        found = autodiff(mode, f, Active, Active(x))
        @test found[2] ≈ factor * x^2
        @test found[1][1] ≈ 2 * factor * x
    end
    out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(2.0)))
    y = BatchDuplicated(Ref(x), (Ref(0.0), Ref(0.0)))
    autodiff(Reverse, ces_store!, Const, out, Const(f), y)
    @test y.dval[1][] ≈ 2 * factor * x
    @test y.dval[2][] ≈ 4 * factor * x
    twice && @test autodiff(Forward, ces_slope, Const(f), Duplicated(x, 1.0))[1] ≈ 2 * factor
end

# An active array made in the function, in which the `catch` overwrites an element with a constant. The first one reads
# the array through a second variable afterwards: Reverse once kept the derivative of the overwritten element.
@noinline ces_fail(k) = k > 1 ? throw(ArgumentError("k")) : nothing
EnzymeRules.inactive(::typeof(ces_fail), args...) = nothing
@noinline ces_put_constant!(w) = (w[2] = 1.5; nothing)
ces_overwritten_alias(x, k) = (
    w = [x, x]; v = w; try
        ces_fail(k)
    catch
        w[2] = 1.5
    end; sum(v)
)
function ces_overwritten_second(x, k)
    v = [x, x]
    w = v
    try
        ces_fail(k)
        return 2x
    catch
        w[2] = 1.5
    end
    return sum(v)
end
ces_overwritten_three(x, k) = (
    u = [x, x]; v = u; w = u; try
        ces_fail(k)
    catch
        w[2] = 1.5
    end; u[1] * v[2] + v[1]
)
ces_overwritten(x, k) = (
    w = [x, 2x]; try
        ces_fail(k)
    catch
        w[2] = 1.5
    end; w[1] * w[2]
)
ces_overwritten_by_callee(x, k) = (
    w = [x, 2x]; try
        ces_fail(k)
    catch
        ces_put_constant!(w)
    end; w[1] * w[2]
)
ces_overwritten_in_loop(x, k) = (
    w = [x, x]; for i in 1:2
        try
            ces_fail(k)
        catch
            w[i] = 1.5
        end
    end; w[1] + 3w[2]
)
ces_store!(o, f, y, k) = (o[] = f(y[], k); nothing)

@testset "A constant overwrites an element of an array made here: $f" for (f, kept, overwritten) in (
        (ces_overwritten_alias, 2.0, 1.0), (ces_overwritten_second, 2.0, 1.0), (ces_overwritten_three, 2.4, 2.5),
        (ces_overwritten, 2.8, 1.5), (ces_overwritten_by_callee, 2.8, 1.5), (ces_overwritten_in_loop, 4.0, 0.0),
    )
    for (k, want) in ((1, kept), (5, overwritten))
        for mode in (ReverseWithPrimal, set_runtime_activity(ReverseWithPrimal))
            found = autodiff(mode, f, Active, Active(0.7), Const(k))
            @test found[2] ≈ f(0.7, k)
            @test found[1][1] ≈ want
        end
        out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(2.0)))
        y = BatchDuplicated(Ref(0.7), (Ref(0.0), Ref(0.0)))
        autodiff(Reverse, ces_store!, Const, out, Const(f), y, Const(k))
        @test y.dval[1][] ≈ want
        @test y.dval[2][] ≈ 2 * want
    end
end

# The array comes out of a list that the function is given, and is read from there again afterwards.
ces_overwritten_in_list(ws, k) = (
    w = ws[1]; try
        ces_fail(k)
    catch
        w[2] = 1.5
    end; sum(ws[1])
)

@testset "A constant overwrites an element of an array in a list" begin
    for (k, want) in ((1, [1.0, 1.0]), (5, [1.0, 0.0])), mode in CES_REVERSE
        dws = [zeros(2)]
        autodiff(mode, ces_overwritten_in_list, Active, Duplicated([[0.7, 0.7]], dws), Const(k))
        @test dws[1] ≈ want
    end
end

# The array is an argument of the inner derivative and is made in the function around it, or comes out of a struct.
struct CESMade
    w::Vector{Float64}
    s::Float64
end
@noinline ces_make(x) = CESMade([3.0, 4.0], x)
ces_from_struct(x) = (
    m = ces_make(x); b = m.w; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; length(b) * m.s^2
)
ces_grown_length(b, x) = (
    try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; length(b) * x^2
)
ces_grown_slope(x) = autodiff(Reverse, ces_grown_length, Active, Const([3.0, 4.0]), Active(x))[1][2]

# The struct comes from a function with a rule, whose code the derivative of the derivative inlines.
struct CESTwoMade
    w::Vector{Float64}
    v::Vector{Float64}
end
ces_make_with_rule(x) = CESTwoMade([x, 4.0], [x])
function EnzymeRules.augmented_primal(config, ::Const{typeof(ces_make_with_rule)}, ::Type{<:Annotation}, x::Active)
    shadow = CESTwoMade(zeros(2), zeros(1))
    primal = EnzymeRules.needs_primal(config) ? ces_make_with_rule(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, EnzymeRules.needs_shadow(config) ? shadow : nothing, shadow)
end
function EnzymeRules.reverse(config, ::Const{typeof(ces_make_with_rule)}, ::Type{<:Annotation}, tape, x::Active)
    return (tape.w[1] + tape.v[1],)
end
ces_from_rule(x) = (
    m = ces_make_with_rule(x); b = m.w; try
        ces_throw(b)
    catch e
        push!((e::CESError).b, 7.0)
    end; sum(b) * x^2
)

@testset "An array that grew in an inner derivative" begin
    @test ces_grown_slope(0.7) ≈ 4.2
    @test autodiff(Forward, ces_grown_slope, Duplicated(0.7, 1.0))[1] ≈ 6
    @test autodiff(Reverse, ces_grown_slope, Active, Active(0.7))[1][1] ≈ 6
    @test ces_slope(ces_from_struct, 0.7) ≈ 4.2
    @test autodiff(Forward, ces_slope, Const(ces_from_struct), Duplicated(0.7, 1.0))[1] ≈ 6
    @test ces_slope(ces_from_rule, 0.7) ≈ 3 * 0.7^2 + 22 * 0.7
    @test autodiff(Forward, ces_slope, Const(ces_from_rule), Duplicated(0.7, 1.0))[1] ≈ 6 * 0.7 + 22
end

# A called function changes the length of an active array, or replaces a field, and then throws. The reverse pass once
# read and wrote beyond the end of the derivative, or gave the derivative of only one factor. Now the value is right if
# what the function stored can only be a constant, and otherwise there is an error.
struct CESAnyError <: Exception
    b::Any
end
mutable struct CESVectorField
    w::Vector{Float64}
end
@noinline ces_push_and_throw(b, v) = (push!(b, v); throw(CESAnyError(b)))
@noinline ces_push_and_fail(b, v) = (push!(b, v); error("no"))
@noinline ces_push_scaled(b, v) = (push!(b, 2v + 1); throw(CESAnyError(b)))
@noinline ces_push_first(b) = (push!(b, b[1]); throw(CESAnyError(b)))
@noinline ces_resize_and_throw(b, n) = (resize!(b, n); throw(CESAnyError(b)))
@noinline ces_pop_and_throw(b) = (pop!(b); throw(CESAnyError(b)))
@noinline ces_empty_and_throw(b) = (empty!(b); throw(CESAnyError(b)))
@noinline ces_pushfirst_and_throw(b) = (pushfirst!(b, 7.0); throw(CESAnyError(b)))
@noinline ces_double_and_throw(b) = (append!(b, b); throw(CESAnyError(b)))
@noinline ces_overwrite_and_throw(b) = (b[2] = 7.0; throw(CESAnyError(b)))
@noinline ces_fill_and_throw(d, v) = (
    for i in 1:40
        d[i] = v
    end; throw(CESAnyError(d))
)
@noinline ces_swap_and_throw(h, n) = (h.w = fill(2.0, n); throw(CESAnyError(h)))
macro ces_try(call)
    return esc(
        :(
            try
                $call
            catch
            end
        )
    )
end

ces_shape_constant(x) = (b = [3.0, 4.0]; @ces_try(ces_push_and_throw(b, 7.0)); b[3] * x^2)
ces_shape_scaled(x) = (b = [3.0, 4.0]; @ces_try(ces_push_scaled(b, 3.0)); b[3] * x^2)
ces_shape_length(x) = (b = [x, 4.0]; @ces_try(ces_push_and_throw(b, 7.0)); length(b) * x^2)
ces_shape_error(x) = (b = [x, 4.0]; @ces_try(ces_push_and_fail(b, 7.0)); length(b) * x^2)
ces_shape_same(x) = (b = [x, 4.0]; @ces_try(ces_overwrite_and_throw(b)); length(b) * x^2)
ces_shape_before(x) = (b = [x, 4.0]; y = b[1]^2; @ces_try(ces_push_and_throw(b, 7.0)); y * length(b))
ces_shape_loop(x) = (
    b = [x, 4.0]; s = 0.0; for _ in 1:5
        @ces_try(ces_push_and_throw(b, 7.0)); s += length(b) * x
    end; s
)
ces_shape_refilled(x) = (b = [3.0, 4.0]; @ces_try(ces_resize_and_throw(b, 3)); b[3] = x; b[3] * x)
ces_shape_popped(x) = (b = [3.0, 4.0]; @ces_try(ces_pop_and_throw(b)); push!(b, x); b[2] * x)
ces_shape_emptied(x) = (b = [3.0, 4.0]; @ces_try(ces_empty_and_throw(b)); push!(b, x); b[1] * x)

ces_shape_pushed(x) = (b = [3.0, 4.0]; @ces_try(ces_push_and_throw(b, x)); b[3] * x)
ces_shape_computed(x) = (b = [3.0, 4.0]; @ces_try(ces_push_scaled(b, x)); b[3] * x)
ces_shape_copied(x) = (b = [x, 4.0]; @ces_try(ces_push_first(b)); b[3] * x)
ces_shape_moved(x) = (b = [x, 5.0]; @ces_try(ces_pushfirst_and_throw(b)); b[2] * x)
ces_shape_doubled(x) = (b = [x, 4.0]; @ces_try(ces_double_and_throw(b)); b[3] * x)
ces_shape_list(x) = (l = [[1.0]]; w = [x]; @ces_try(ces_push_and_throw(l, w)); l[2][1] * x)
ces_shape_dict(x) = (d = Dict(1 => 2.0); @ces_try(ces_fill_and_throw(d, x)); d[33] * x)
ces_shape_dict_after(x) = (d = Dict(1 => 2.0); @ces_try(ces_fill_and_throw(d, 1.0)); d[33] = x; d[33] * x)
ces_shape_swapped(x) = (h = CESVectorField([x, x]); @ces_try(ces_swap_and_throw(h, 9)); h.w[9] * x^2)

@testset "A called function changes the length and throws: $f" for (f, first_want, second_want) in (
        (ces_shape_constant, 9.8, 14.0), (ces_shape_scaled, 9.8, 14.0), (ces_shape_length, 4.2, 6.0), (ces_shape_error, 4.2, 6.0),
        (ces_shape_same, 2.8, 4.0), (ces_shape_before, 4.2, 6.0), (ces_shape_loop, 25.0, 0.0), (ces_shape_refilled, 1.4, nothing),
        (ces_shape_popped, 1.4, nothing), (ces_shape_emptied, 1.4, nothing),
    )
    for mode in CES_REVERSE
        @test autodiff(mode, f, Active, Active(0.7))[1][1] ≈ first_want
    end
    second_want === nothing && continue
    @test autodiff(Forward, ces_slope, Const(f), Duplicated(0.7, 1.0))[1] ≈ second_want atol = 1.0e-12
    # LLVM once dropped the end of this derivative, and the program ran on into other code.
    second = try
        autodiff(Reverse, ces_slope, Active, Const(f), Active(0.7))[1][2]
    catch err
        err
    end
    @test second isa CES_CAUGHT || isapprox(second, second_want; atol = 1.0e-12)
end

@testset "A called function changes the length and throws, not supported: $f" for f in (
        ces_shape_pushed, ces_shape_computed, ces_shape_copied, ces_shape_moved, ces_shape_doubled, ces_shape_list,
        ces_shape_dict, ces_shape_dict_after, ces_shape_swapped,
    )
    for mode in CES_REVERSE
        @test_throws CES_CAUGHT autodiff(mode, f, Active, Active(0.7))
    end
end

@testset "A function that calls itself, differentiated directly" begin
    want = ces_differences(z -> ces_calls_itself([z[1], z[2]], z[3], 1), [1.2, 2.6, 1.3])
    for mode in CES_REVERSE
        y = [1.2, 2.6]
        dy = zero(y)
        found = autodiff(mode, Const(ces_calls_itself), Active, Duplicated(y, dy), Active(1.3), Const(1))
        @test [dy; found[1][2]] ≈ want rtol = 1.0e-6 atol = 1.0e-9
    end
    for mode in CES_FORWARD
        found = autodiff(mode, Const(ces_calls_itself), Duplicated, Duplicated([1.2, 2.6], [0.0, 1.0]), Duplicated(1.3, 1.0), Const(1))
        @test found[1] ≈ want[2] + want[3] rtol = 1.0e-6
    end
end

@testset "The program differentiates while it handles an error" begin
    x = [0.6, 1.3]
    scaled!(x) = (s = ces_guarded([3.0, 4.0], x[1]); ces_put!(x, x[1] * x[2]); s * x[1])
    want = ces_gradient(Reverse, scaled!, x)
    for mode in CES_REVERSE
        dx = zero(x)
        y = copy(x)
        try
            ces_get(y, 5)
        catch
            autodiff(mode, Const(scaled!), Active, Duplicated(y, dx))
        end
        @test dx == want
        @test dx ≈ ces_differences(scaled!, x)
    end
end

# Several gradients at once stop with a `TypeError` on some versions of Julia if a call gets an error, or what is read from
# it, as a keyword argument or in a closure.
@testset "A caught error as a keyword argument, or in a closure" begin
    x = [0.6, 1.3]
    for f in CES_LOST_WITH_OTHERS
        for mode in CES_REVERSE
            @test_throws CES_RAISES ces_gradient(mode, f, x)
        end
        for mode in CES_FORWARD
            @test_throws CES_RAISES ces_forward(mode, f, x, [1.0, 0.0])
        end
    end
    want = ces_differences(ces_error_in_keyword, x)
    for mode in CES_REVERSE
        @test ces_gradient(mode, ces_error_in_keyword, x) ≈ want rtol = 1.0e-6
    end
    for mode in CES_FORWARD
        @test ces_forward(mode, ces_error_in_keyword, x, [1.0, 0.0]) ≈ want[1] rtol = 1.0e-6
    end
end

@testset "A program that catches an error, with runtime activity: $f" for f in CES_RIGHT_WITH_RUNTIME_ACTIVITY
    ces_check(f, CES_REVERSE[2:2], CES_FORWARD[2:2])
end

@testset "How much of an operand comes from a caught error" begin
    share = Enzyme.Compiler.caught_share
    none, some, only = Enzyme.Compiler.NO_CAUGHT_DATA, Enzyme.Compiler.SOME_CAUGHT_DATA, Enzyme.Compiler.ONLY_CAUGHT_DATA
    a = [1.0, 2.0]
    err = BoundsError(a, 5)
    for operand in (err, a, reshape(a, 1, 2), (a, 5), (a, "text"), view(a, 1:1), Diagonal(a))
        @test share(err, operand) == only
    end
    for operand in (copy(a), 5, "text", Float64[], (1, "text"), Float64, Any[copy(a)])
        @test share(err, operand) == none
    end
    for operand in ((err, [3.0]), Any[a], (a, Float64[]), (; a, v = [3.0]))
        @test share(err, operand) == some
    end
    @test share((err, [3.0]), (a, 5)) == only
    @test share(CESError(a), a) == only
    empty = Float64[]
    @test share(BoundsError(empty, 1), empty) == only
    many = [[1.0] for _ in 1:20_000]
    @test share(BoundsError(many), many) == only
    @test share(BoundsError(many), many[end]) == only
    @test share(BoundsError(many), copy(many)) == some
    @test share(BoundsError(many), a) == none
    current = Enzyme.Compiler.current_errors
    @test share(current, a) == none
    try
        throw(err)
    catch
        @test share(current, a) == only
        @test share(current, copy(a)) == none
    end
    @test share(current, a) == none
end

@testset "Whether a caught error leads to an array" begin
    holds = Enzyme.Compiler.holds_memory_of
    a = [1.0, 2.0]
    err = BoundsError(a, 5)
    @test holds(err, a)
    @test holds(err, reshape(a, 1, 2))
    @test holds(BoundsError(reshape(a, 1, 2), 5), a)
    @test holds(BoundsError(view(a, 2:2), 5), a)
    @test holds(BoundsError(Any[1, a]), a)
    @test !holds(err, copy(a))
    @test !holds(err, Float64[])
    many = [[1.0] for _ in 1:20_000]
    @test holds(BoundsError(many), many[end])
    @test !holds(BoundsError(many), a)
    @test holds(err, pointer(a, 2))
    @test holds(err, CESPointer(pointer(a)))
    @test !holds(err, CESPointer(pointer(many[1])))
    @static VERSION >= v"1.11" && @test holds(err, a.ref)
    # Shared parts must not make the search long: each level has twice as many as the one below.
    shared = CESNode(a, "end")
    for _ in 1:60
        shared = CESNode(shared, shared)
    end
    found = holds(shared, a), holds(shared, many[1]), Enzyme.Compiler.caught_share(shared, a)
    @test found == (true, false, Enzyme.Compiler.ONLY_CAUGHT_DATA)
    partly = Vector{Vector{Float64}}(undef, 3)
    partly[2] = a
    @test holds(BoundsError(partly), a)
    @test !holds(BoundsError(partly), many[1])
    m = CESNumber(1.0)
    @test holds(m, m)
    @test holds(CompositeException(Any[err, m]), m)
    @test !holds(err, m)
    failed = try
        wait(Threads.@spawn throw(err))
    catch e
        e
    end
    @test holds(failed, a)
    @test !holds(failed, m)
end

@testset "What memory a caught error leads to" begin
    leads = Enzyme.Compiler.leads_to_address
    address(v, i) = Int(pointer(v, i))
    a = [1.0, 2.0]
    b = [3.0, 4.0]
    err = BoundsError(a, 5)
    @test leads(err, address(a, 1))
    @test leads(err, address(a, 2) + 7)
    @test !leads(err, address(a, 1) - 1)
    @test !leads(err, address(b, 1))
    @test !leads(err, address(copy(a), 1))
    @test leads(BoundsError(Any[1, a]), address(a, 1))
    @test leads(BoundsError(view(a, 1:1)), address(a, 1))
    m = CESNumber(1.0)
    @test leads(m, Int(pointer_from_objref(m)))
    @test !leads(m, Int(pointer_from_objref(m)) + sizeof(m))
    # An empty array that can still grow.
    grown = sizehint!(Float64[], 4)
    push!(grown, 1.0)
    @test leads(BoundsError(grown), address(grown, 1))
end

# The derivative runs the search for the memory, which allocates: no address of numbers may look like an object then.
@testset "Garbage is collected while the derivative searches: $f" for f in (ces_grown_copy, ces_not_picked, ces_with_report)
    for _ in 1:20
        GC.gc(false)
        dx = zeros(2)
        for _ in 1:50
            autodiff(Reverse, Const(f), Active, Duplicated([0.6, 1.3], dx))
        end
        @test all(isfinite, dx)
    end
end
