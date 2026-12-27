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
const CFC_FIRST = Ref{Any}(cfc_first!)
struct CFCHolder
    b::Vector{Float64}
end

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
const CFC_RIGHT = (
    cfc_one, cfc_two, cfc_literal, cfc_count, cfc_zeros, cfc_dots, cfc_view, cfc_number, cfc_helper, cfc_helper_all,
    cfc_helper_twice, cfc_filled, cfc_choice, cfc_loop, cfc_computed,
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
const CFC_LOST = (
    cfc_lost, cfc_lost_helper, cfc_lost_made, cfc_lost_beside, cfc_lost_list, cfc_lost_copied_list, cfc_lost_filled,
    cfc_lost_unknown, cfc_lost_dots, cfc_lost_copy, cfc_lost_later, cfc_lost_ccall, cfc_lost_ref, cfc_lost_struct,
    cfc_lost_view, cfc_lost_grown, cfc_lost_choice,
)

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
