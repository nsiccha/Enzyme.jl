# A function stores a number in a global array or in a `Const` argument and then always throws, and the program catches the
# exception. Enzyme once left such code out, and with it the error for a number that is read from constant memory: the
# derivative was lost without one. It must raise as it does without the exception, and only if the program reads the number.
using Enzyme, Test

const CCS_ARRAY = [1.0]
const CCS_LOG = Tuple{Int, Float64}[]
const CCS_COUNT = [0.0]
const CCS_INT = [0]
const CCS_ANY = Any[nothing]

@noinline ccs_stop() = throw(ErrorException("no"))

# Stores in a global array.
@noinline ccs_put(x) = (CCS_ARRAY[1] = x; ccs_stop())
@noinline ccs_put_far(k, x) = (k > 1 && ccs_put(x); nothing)
@noinline ccs_put_any(x) = (CCS_ANY[1] = x; ccs_stop())
ccs_read(x, k) = (
    (
        try
            ccs_put(x)
        catch
        end
    ); CCS_ARRAY[1] * x
)
ccs_inline(x, k) = (
    (
        try
            CCS_ARRAY[1] = x; ccs_stop()
        catch
        end
    ); CCS_ARRAY[1] * x
)
ccs_far(x, k) = (
    (
        try
            ccs_put_far(k, x)
        catch
        end
    ); CCS_ARRAY[1] * x
)
ccs_loop(x, k) = (
    (
        try
            for i in 1:k
                i > 2 && ccs_put(x * i)
            end
        catch
        end
    ); CCS_ARRAY[1] * x
)
ccs_any(x, k) = (
    (
        try
            ccs_put_any(x)
        catch
        end
    ); (CCS_ANY[1]::Float64) * x
)

# The function that stores gets the global array as an argument, or the number is in a new object.
mutable struct CCSPart
    v::Float64
end
const CCS_DICT = Dict(1 => 1.0)
const CCS_PAIR = [1.0, 2.0]
@noinline ccs_set_first(v, a) = (v[1] = a; nothing)
@noinline ccs_put_through(x) = (ccs_set_first(CCS_ARRAY, x); ccs_stop())
@noinline ccs_put_dict(x) = (CCS_DICT[1] = x; ccs_stop())
@noinline ccs_put_copy(x) = (copyto!(CCS_PAIR, [x, 2x]); ccs_stop())
@noinline ccs_put_vector(x) = (CCS_ANY[1] = [x, 2x]; ccs_stop())
@noinline ccs_fill(p, x) = (p.v = 5x; ccs_stop())
@noinline ccs_put_part(x) = (p = CCSPart(0.0); CCS_ANY[1] = p; ccs_fill(p, x))
ccs_through(x, k) = (
    (
        try
            ccs_put_through(x)
        catch
        end
    ); CCS_ARRAY[1] * x
)
ccs_dict(x, k) = (
    (
        try
            ccs_put_dict(x)
        catch
        end
    ); CCS_DICT[1] * x
)
ccs_copy(x, k) = (
    (
        try
            ccs_put_copy(x)
        catch
        end
    ); CCS_PAIR[2] * x
)
ccs_vector(x, k) = (
    (
        try
            ccs_put_vector(x)
        catch
        end
    ); (CCS_ANY[1]::Vector{Float64})[1] * x
)
ccs_global_part(x, k) = (
    (
        try
            ccs_put_part(x)
        catch
        end
    ); (CCS_ANY[1]::CCSPart).v * x
)

# Nothing reads these numbers, or they have no derivative.
@noinline ccs_put_zeros() = (CCS_ANY[1] = zeros(3); ccs_stop())
@noinline ccs_put_error(x) = (e = DomainError(x); CCS_ANY[1] = e; throw(e))
ccs_dict_unread(x, k) = (
    (
        try
            ccs_put_dict(x)
        catch
        end
    ); 2x
)
ccs_vector_unread(x, k) = (
    (
        try
            ccs_put_vector(x)
        catch
        end
    ); 2x
)
ccs_part_unread(x, k) = (
    (
        try
            ccs_put_part(x)
        catch
        end
    ); 2x
)
ccs_zeros(x, k) = (
    (
        try
            ccs_put_zeros()
        catch
        end
    ); (CCS_ANY[1]::Vector{Float64})[1] * x + 2x
)
ccs_error_unread(x, k) = (
    (
        try
            ccs_put_error(x)
        catch
        end
    ); 2x
)
@noinline ccs_note(k, x) = (push!(CCS_LOG, (k, x)); throw(DomainError(x)))
@noinline ccs_count() = (CCS_COUNT[1] += 1.0; ccs_stop())
@noinline ccs_put_int(x) = (CCS_INT[1] = round(Int, x); ccs_stop())
ccs_unread(x, k) = (
    (
        try
            ccs_put(x)
        catch
        end
    ); 2x
)
ccs_log(x, k) = (
    (
        try
            ccs_note(k, x)
        catch
        end
    ); 2x
)
ccs_log_length(x, k) = (
    (
        try
            ccs_note(k, x)
        catch
        end
    ); 2x + length(CCS_LOG) * 0.0
)
ccs_any_unread(x, k) = (
    (
        try
            ccs_put_any(x)
        catch
        end
    ); 2x
)
ccs_counter(x, k) = (
    (
        try
            ccs_count()
        catch
        end
    ); 2x + 0 * CCS_COUNT[1]
)
ccs_clock(x, k) = (
    (
        try
            CCS_ARRAY[1] = time(); ccs_stop()
        catch
        end
    ); 2x + 0 * length(CCS_ARRAY)
)
ccs_int(x, k) = (
    (
        try
            ccs_put_int(x)
        catch
        end
    ); CCS_INT[1] * x
)

# Stores in a `Const` argument.
@noinline ccs_set(d, a) = (d[1] = a; ccs_stop())
@noinline ccs_set_deep(d, a) = (ccs_set(d, a); nothing)
@noinline ccs_set_number(d) = (d[1] = 5.0; ccs_stop())
ccs_arg_read(x, k, d) = (
    (
        try
            ccs_set(d, x)
        catch
        end
    ); d[1]
)
ccs_arg_deep(x, k, d) = (
    (
        try
            ccs_set_deep(d, 3x)
        catch
        end
    ); d[1] * x
)
ccs_arg_loop(x, k, d) = (
    (
        try
            for i in 1:k
                i > 2 && ccs_set(d, x * i)
            end
        catch
        end
    ); d[1] * x
)
# The array is in another object that the differentiated function makes.
@noinline ccs_set_ref(h, x) = (h[][1] = x; ccs_stop())
@noinline ccs_set_tuple(t, x) = (t[1][1] = x; ccs_stop())
@noinline ccs_set_list(l, x) = (l[2][1] = x; ccs_stop())
ccs_arg_ref(x, k, d) = (
    h = Ref(d); (
        try
            ccs_set_ref(h, x)
        catch
        end
    ); d[1] * x
)
ccs_arg_tuple(x, k, d) = (
    t = (d, k); (
        try
            ccs_set_tuple(t, x)
        catch
        end
    ); d[1] * x
)
ccs_arg_list(x, k, d) = (
    l = [[1.0], d]; (
        try
            ccs_set_list(l, x)
        catch
        end
    ); d[1] * x
)
ccs_arg_view(x, k, d) = (
    v = view(d, 1:2); (
        try
            ccs_set(v, x)
        catch
        end
    ); d[1] * x
)
ccs_arg_unread(x, k, d) = (
    (
        try
            ccs_set(d, x)
        catch
        end
    ); 2x
)
ccs_arg_other(x, k, d) = (
    (
        try
            ccs_set(d, x)
        catch
        end
    ); d[2] * x
)
ccs_arg_number(x, k, d) = (
    (
        try
            ccs_set_number(d)
        catch
        end
    ); d[1] * x
)
ccs_arg_reset(x, k, d) = (
    (
        try
            ccs_set(d, x)
        catch
        end
    ); d[1] = 2.0; d[1] * x
)

function ccs_reset!()
    CCS_ARRAY[1], CCS_COUNT[1], CCS_INT[1], CCS_ANY[1] = 1.0, 0.0, 0, nothing
    CCS_DICT[1], CCS_PAIR[1], CCS_PAIR[2] = 1.0, 1.0, 2.0
    return empty!(CCS_LOG)
end

function ccs_reverse(mode, f, k, rest...)
    ccs_reset!()
    return autodiff(mode, f, Active, Active(0.7), Const(k), map(Const, rest)...)[1][1]
end

function ccs_forward(mode, f, k, rest...)
    ccs_reset!()
    return autodiff(mode, f, Duplicated(0.7, 1.0), Const(k), map(Const, rest)...)[1]
end

@testset "A number is read from a global array: $f" for f in (
        ccs_read, ccs_inline, ccs_far, ccs_loop, ccs_any, ccs_through, ccs_dict, ccs_copy, ccs_vector, ccs_global_part,
    )
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_reverse(Reverse, f, 5)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_forward(Forward, f, 5)
end

@testset "Nothing differentiated is read from a global array: $f" for (f, want) in (
        (ccs_unread, 2.0), (ccs_log, 2.0), (ccs_log_length, 2.0), (ccs_any_unread, 2.0), (ccs_counter, 2.0), (ccs_clock, 2.0), (ccs_int, 1.0),
        (ccs_dict_unread, 2.0), (ccs_vector_unread, 2.0), (ccs_part_unread, 2.0), (ccs_zeros, 2.0), (ccs_error_unread, 2.0),
    )
    @test ccs_reverse(Reverse, f, 5) ≈ want
    @test ccs_forward(Forward, f, 5) ≈ want
end

@testset "A number is read from a Const argument: $f" for f in (
        ccs_arg_read, ccs_arg_deep, ccs_arg_loop, ccs_arg_ref, ccs_arg_tuple, ccs_arg_list, ccs_arg_view,
    )
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_reverse(Reverse, f, 5, [1.0, 2.0])
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_forward(Forward, f, 5, [1.0, 2.0])
end

@testset "Nothing differentiated is read from a Const argument: $f" for (f, want) in (
        (ccs_arg_unread, 2.0), (ccs_arg_other, 2.0), (ccs_arg_number, 5.0), (ccs_arg_reset, 2.0),
    )
    @test ccs_reverse(Reverse, f, 5, [1.0, 2.0]) ≈ want
    @test ccs_forward(Forward, f, 5, [1.0, 2.0]) ≈ want
end

# A new array in a `Const` array of any type.
@noinline ccs_set_box(d, x) = (d[1] = [x, 2x]; ccs_stop())
ccs_arg_box(x, k, d) = (
    (
        try
            ccs_set_box(d, x)
        catch
        end
    ); (d[1]::Vector{Float64})[1] * x
)
@testset "A number is read from an array in a Const argument" begin
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_reverse(Reverse, ccs_arg_box, 5, Any[nothing, 1])
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ccs_forward(Forward, ccs_arg_box, 5, Any[nothing, 1])
end

# Programs without such a number, which Enzyme must not refuse or stop at.
# The loop makes the object that it preserves, and may throw there. A new way out of the loop has no end for that part.
@noinline ccs_pair(x, i) = [x * i, x]
@noinline function ccs_keep_each(w, x)
    for i in eachindex(w)
        u = ccs_pair(x, i)
        GC.@preserve u begin
            p = pointer(u)
            unsafe_load(p) > 100 && throw(ArgumentError("big"))
            w[i] = unsafe_load(p) * unsafe_load(p, 2)
        end
    end
    return nothing
end
ccs_keep(x, k) = (
    w = zeros(3); (
        try
            ccs_keep_each(w, x)
        catch
        end
    ); sum(w) * x
)
# An atomic exchange has no derivative, and a new object needs none.
mutable struct CCSCell
    @atomic v::Float64
end
@noinline ccs_swap_in(c, x) = (@atomicswap(c.v = x); ccs_stop())
ccs_swap(x, k) = (
    c = CCSCell(1.0); (
        try
            ccs_swap_in(c, x)
        catch
        end
    ); 2x
)
# A store at an address that the code has as a number, with the number 1.0 before it.
const CCS_BUFFER = [1.0, 2.0, 3.0]
const CCS_POINTER = pointer(CCS_BUFFER, 2)
@noinline ccs_stop_if(k) = (k > 3 && ccs_stop(); nothing)
ccs_pointer(x, k) = (
    (
        try
            unsafe_store!(CCS_POINTER, 3.0 * k); ccs_stop_if(k)
        catch
        end
    ); unsafe_load(CCS_POINTER) * x
)
@testset "Reverse is as it was: $f" for (f, want) in ((ccs_keep, 6 * 3 * 0.7^2), (ccs_swap, 2.0), (ccs_pointer, 15.0))
    @test ccs_reverse(Reverse, f, 5) ≈ want
end
@testset "Forward is as it was: $f" for (f, want) in ((ccs_keep, 6 * 3 * 0.7^2), (ccs_pointer, 15.0))
    @test ccs_forward(Forward, f, 5) ≈ want
end

# A new object that a function has put into an older one before the code throws.
struct CCSBox
    a::Float64
    p::CCSPart
    b::Int
end
@noinline ccs_hold(p) = Any[p]
@noinline ccs_hold_twice(p) = Any[ccs_hold(p)]
@noinline ccs_hold_ref(p) = Ref{Any}(p)
@noinline ccs_hold_struct(p) = CCSBox(1.0, p, 2)
@noinline ccs_same(p) = p
ccs_part(held::Vector{Any}) = ccs_part(held[1])
ccs_part(held::Base.RefValue{Any}) = ccs_part(held[])
ccs_part(held::CCSBox) = held.p
ccs_part(held::CCSPart) = held
@noinline function ccs_hold_new(hold, l, x)
    p = CCSPart(0.0)
    l[1] = hold(p)
    return ccs_fill(p, x)
end
function ccs_held(hold, x)
    l = Any[nothing]
    try
        ccs_hold_new(hold, l, x)
    catch
    end
    return ccs_part(l)::CCSPart
end
ccs_held_number(hold::H, x) where {H} = ccs_held(hold, x).v * x

@testset "Forward keeps a write to a new object that $hold returned" for hold in (
        ccs_hold, ccs_hold_twice, ccs_hold_ref, ccs_hold_struct, ccs_same,
    )
    @test autodiff(Forward, ccs_held_number, Const(hold), Duplicated(0.7, 1.0))[1] ≈ 7.0
end
