using Enzyme, Test

# libEnzyme takes an array that a function makes for active once a call gets it, whatever is in it. On
# Julia 1.10, `copyto!` is such a call. The check for numbers that lose their derivative in a `Const`
# array took that answer as it was, and raised although only constants went into the array.
@noinline cfc_put!(a, v) = (a[1] = v; nothing)
@noinline cfc_first!(a, b) = (a[1] = b[1]; nothing)
@noinline cfc_all!(a, b) = (
    for i in eachindex(b)
        a[i] = b[i]
    end; nothing
)
@noinline cfc_twice!(a, b) = (a[1] = 2 * b[1]; nothing)
@noinline cfc_double!(c, b) = (
    for i in eachindex(b)
        c[i] = 2 * b[i]
    end; nothing
)
const CFC_FIRST = Ref{Any}(cfc_first!)
# These keep the array, so that it can be written to from elsewhere.
const CFC_KEPT = Ref{Vector{Float64}}()
@noinline cfc_keep!(b) = (CFC_KEPT[] = b; nothing)
@noinline cfc_keep_below!(b) = (b[2] = 6.0; cfc_keep!(b); nothing)
const CFC_KEEP = Ref{Any}(cfc_keep!)
@noinline cfc_hand!(b) = (CFC_KEEP[](b); nothing)
@noinline cfc_put_kept!(v) = (CFC_KEPT[][1] = v; nothing)
struct CFCHolder
    b::Vector{Float64}
end
# With forced bounds checks, Julia 1.12 also puts the array into an object for the error of an index.
@noinline cfc_put_at!(b, i, v) = (b[i] = v; nothing)
struct CFCError <: Exception
    b::Vector{Float64}
end
@noinline cfc_put_or_throw!(b, i) = (i > 2 && throw(CFCError(b)); b[1] = 5.0; nothing)

# Only constants go into `a`.
cfc_one(x, a) = (copyto!(a, 1, [3.0], 1, 1); a[1] * x[1])
cfc_two(x, a) = (copyto!(a, 1, [3.0, 4.0], 1, 2); a[1] * x[1] + a[2] * x[2])
cfc_literal(x, a) = (copyto!(a, [3.0, 4.0]); a[1] * x[1] + a[2] * x[2])
cfc_count(x, a) = (copyto!(a, 1, [3.0, 4.0], 1, length(x)); a[1] * x[1] + a[2] * x[2])
cfc_zeros(x, a) = (b = zeros(4); b[2] = 5.0; copyto!(a, 1, b, 1, 4); a[2] * x[2])
cfc_dots(x, a) = (a .= [3.0, 4.0, 5.0, 6.0]; a[1] * x[1] + a[4] * x[2])
cfc_view(x, a) = (copyto!(view(a, 1:2), [3.0, 4.0]); a[2] * x[2])
cfc_number(x, a) = (cfc_put!(a, 3.0); a[1] * x[1])
cfc_helper(x, a) = (cfc_first!(a, [3.0]); a[1] * x[1])
cfc_helper_all(x, a) = (cfc_all!(a, [3.0, 4.0]); a[2] * x[1])
cfc_helper_twice(x, a) = (cfc_twice!(a, [3.0]); a[1] * x[1])
cfc_filled(x, a) = (b = zeros(4); fill!(b, 5.0); a .= b; a[2] * x[2])
cfc_choice(x, a) = (b = x[1] > 0 ? [5.0, 6.0] : [3.0, 4.0]; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_loop(x, a) = (
    b = zeros(4); for i in 1:4
        b[i] = 2.0 * i
    end; copyto!(a, b); a[3] * x[2]
)
cfc_computed(x, a) = (b = [1.0, 2.0, 3.0, 4.0]; a .= 2 .* b .+ 1; a[3] * x[2])
cfc_computed_long(x, a) = (b = ones(length(a)); b[3] = 4.0; a .= 2 .* b .+ 1; a[3] * x[2])
cfc_other_copy(x, a) = (b = [1.0, 2.0, 3.0, 4.0]; c = copy(b); c[3] = x[1]; a .= 2 .* b; a[3] * x[2] + c[3])
cfc_put(x, a) = (b = zeros(2); cfc_put!(b, 5.0); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_double(x, a) = (b = [3.0, 4.0]; c = zeros(2); cfc_double!(c, b); copyto!(a, 1, c, 1, 2); a[1] * x[1])
cfc_sin(x, a) = (b = [1.0, 2.0, 3.0, 4.0]; a .= sin.(b); a[3] * x[2])
cfc_sum(x, a) = (b = [1.0, 2.0, 3.0, 4.0]; a .= b .* 2 .+ sum(b); a[1] * x[1] + a[4] * x[2])
cfc_not_thrown(x, a) = (b = [3.0, 4.0]; cfc_put_or_throw!(b, 1); copyto!(a, 1, b, 1, 2); a[1] * x[1])
# Nothing reads the error here.
cfc_ignored(x, a) = (
    b = [3.0, 4.0]; try
        cfc_put_at!(b, 5, 1.0)
    catch
    end; copyto!(a, 1, b, 1, 2); a[1] * x[1]
)
const CFC_RIGHT = (
    cfc_one, cfc_two, cfc_literal, cfc_count, cfc_zeros, cfc_dots, cfc_view, cfc_number, cfc_helper, cfc_helper_all,
    cfc_helper_twice, cfc_filled, cfc_choice, cfc_loop, cfc_computed,
    cfc_computed_long, cfc_other_copy, cfc_put, cfc_double, cfc_sin,
    cfc_sum, cfc_not_thrown, cfc_ignored,
)

# A number that depends on `x` goes into `a`, also on a detour through the array that is copied.
cfc_lost(x, a) = (copyto!(a, 1, x, 1, 2); a[1] * x[1] + a[2] * x[2])
cfc_lost_helper(x, a) = (cfc_first!(a, x); a[1] * x[1])
cfc_lost_made(x, a) = (cfc_first!(a, [2 * x[1]]); a[1] * x[1])
cfc_lost_beside(x, a) = (copyto!(a, 1, [3.0, x[1]], 1, 2); a[1] * x[1] + a[2] * x[2])
cfc_lost_list(x, a) = (b = [3.0]; c = [b]; c[1][1] = x[1]; copyto!(a, 1, b, 1, 1); a[1] * x[1])
cfc_lost_copied_list(x, a) = (b = [3.0, 4.0]; c = [b, b]; copy(c)[2][1] = x[1]; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_filled(x, a) = (b = zeros(2); cfc_first!(b, x); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_unknown(x, a) = (b = zeros(2); CFC_FIRST[](b, x); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_dots(x, a) = (b = 2 .* x; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_copy(x, a) = (b = copy(x); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_later(x, a) = (
    b = [3.0, 4.0]; s = 0.0; for k in 1:2
        copyto!(a, 1, b, 1, 2); s += a[1] * x[1]; b[1] = x[2]
    end; s
)
cfc_lost_ccall(x, a) = (
    b = [3.0, 4.0];
    GC.@preserve b x ccall(:memcpy, Ptr{Cvoid}, (Ptr{Float64}, Ptr{Float64}, Csize_t), b, x, 8);
    copyto!(a, 1, b, 1, 2); a[1] * x[1]
)
cfc_lost_ref(x, a) = (b = [3.0, 4.0]; h = Ref(b); h[][1] = x[1]; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_struct(x, a) = (b = [3.0, 4.0]; h = CFCHolder(b); cfc_first!(h.b, x); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_view(x, a) = (b = [3.0, 4.0]; v = view(b, 1:1); v[1] = x[1]; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_grown(x, a) = (b = [3.0]; push!(b, x[1]); copyto!(a, 1, b, 1, 2); a[2] * x[1])
cfc_lost_choice(x, a) = (b = x[1] > 0 ? copy(x) : [3.0, 4.0]; copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_computed(x, a) = (b = [1.0, 2.0, x[1], 4.0]; a .= 2 .* b .+ 1; a[3] * x[2])
cfc_lost_computed_copy(x, a) = (b = [1.0, 2.0, 3.0, 4.0]; c = copy(b); c[3] = x[1]; a .= 2 .* c; a[3] * x[2])
cfc_lost_put(x, a) = (b = zeros(2); cfc_put!(b, x[1]); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_double(x, a) = (b = [3.0, x[1]]; c = zeros(2); cfc_double!(c, b); copyto!(a, 1, c, 1, 2); a[2] * x[1])
cfc_lost_sin(x, a) = (b = [1.0, 2.0, x[1], 4.0]; a .= sin.(b); a[3] * x[2])
cfc_lost_kept(x, a) = (b = [3.0, 4.0]; cfc_keep!(b); cfc_put_kept!(x[1]); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_kept_below(x, a) = (b = [3.0, 4.0]; cfc_keep_below!(b); cfc_put_kept!(x[1]); copyto!(a, 1, b, 1, 2); a[1] * x[1])
cfc_lost_handed(x, a) = (b = [3.0, 4.0]; cfc_hand!(b); cfc_put_kept!(x[1]); copyto!(a, 1, b, 1, 2); a[1] * x[1])
# The error of an index names the array, and the program that catches it writes there.
cfc_lost_caught(x, a) = (
    b = [3.0, 4.0]; try
        cfc_put_at!(b, 5, 1.0)
    catch e
        (e.a::Vector{Float64})[1] = x[1]
    end; copyto!(a, 1, b, 1, 2); a[1] * x[1]
)
const CFC_LOST = (
    cfc_lost, cfc_lost_helper, cfc_lost_made, cfc_lost_beside, cfc_lost_list, cfc_lost_copied_list, cfc_lost_filled,
    cfc_lost_unknown, cfc_lost_dots, cfc_lost_copy, cfc_lost_later, cfc_lost_ccall, cfc_lost_ref, cfc_lost_struct,
    cfc_lost_view, cfc_lost_grown, cfc_lost_choice, cfc_lost_computed, cfc_lost_computed_copy,
    cfc_lost_put, cfc_lost_double, cfc_lost_sin, cfc_lost_kept, cfc_lost_kept_below, cfc_lost_handed,
    cfc_lost_caught,
)

# Here LLVM may give the number to the read of `a` directly. Then nothing is lost.
cfc_seen_computed_list(x, a) = (b = [3.0, 4.0]; c = [b, b]; d = copy(c); d[2][1] = x[1]; a[1:2] .= 2 .* b; a[1] * x[1])
cfc_seen_list_number(x, a) = (b = [3.0, 4.0]; c = [b, b]; d = copy(c); d[2][1] = x[1]; a[1] = 2 * b[1]; a[1] * x[1])
const CFC_RIGHT_OR_RAISES = (cfc_seen_computed_list, cfc_seen_list_number)

cfc_array() = [0.5, 0.25, 0.75, 1.5]
cfc_both!(y, f, x, a) = (y[1] = f(x, a); y[2] = 3 * y[1]; nothing)
function cfc_gradient(f, x, a)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(x), dx), a)
    return dx
end
function cfc_gradients(f, x, a)
    dx = (zero(x), zero(x))
    autodiff(
        Reverse, cfc_both!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), Const(f),
        BatchDuplicated(copy(x), dx), a,
    )
    return dx
end
cfc_forward(f, x, dx, a) = autodiff(Forward, Const(f), Duplicated(copy(x), dx), a)[1]
function cfc_differences(f, x)
    h = 1.0e-4
    return map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(up, cfc_array()) - f(down, cfc_array())) / (2 * h)
    end
end

@testset "Constants in a Const array: $f" for f in CFC_RIGHT
    x = [0.6, 1.3]
    want = cfc_differences(f, x)
    @test cfc_gradient(f, x, Const(cfc_array())) ≈ want rtol = 1.0e-6
    dx = cfc_gradients(f, x, Const(cfc_array()))
    @test dx[1] ≈ want rtol = 1.0e-6
    @test dx[2] ≈ 3 .* want rtol = 1.0e-6
    @test cfc_forward(f, x, [1.0, 0.0], Const(cfc_array())) ≈ want[1] rtol = 1.0e-6 atol = 1.0e-12
    @test cfc_forward(f, x, [0.0, 1.0], Const(cfc_array())) ≈ want[2] rtol = 1.0e-6 atol = 1.0e-12
end

@testset "A number lost in a Const array: $f" for f in CFC_LOST
    x = [0.6, 1.3]
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError cfc_gradient(f, x, Const(cfc_array()))
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError cfc_gradients(f, x, Const(cfc_array()))
end

@testset "A number that a Const array may lose: $f" for f in CFC_RIGHT_OR_RAISES
    x = [0.6, 1.3]
    want = cfc_differences(f, x)
    got = try
        cfc_gradient(f, x, Const(cfc_array()))
    catch e
        e isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        want
    end
    @test got ≈ want rtol = 1.0e-6
end
