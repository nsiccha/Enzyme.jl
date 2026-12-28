using Enzyme, Test

# LLVM copies a single element of an array, or a block of up to eight bytes, as an integer. The check
# for numbers that lose their derivative in a `Const` array took such an integer for no number, so
# these programs returned zeros without an error.
@noinline ce_get(a, i) = a[i]
@noinline ce_put!(a, i, v) = (a[i] = v; nothing)
@noinline ce_copy!(a, i, x) = (copyto!(a, i, x, 1, 1); nothing)
ce_one(x, a) = (copyto!(a, 2, x, 1, 1); a[2])
ce_end(x, a) = (copyto!(a, length(a), x, 1, 1); a[length(a)])
ce_unsafe(x, a) = (unsafe_copyto!(a, 2, x, 1, 1); a[2])
ce_helper(x, a) = (ce_copy!(a, 2, x); ce_get(a, 2) * x[2])
ce_new(x, a) = (copyto!(a, 1, [x[1]], 1, 1); a[1])
ce_new_twice(x, a) = (b = [x[1]]; c = [0.0]; copyto!(c, 1, b, 1, 1); copyto!(a, 1, c, 1, 1); a[1])
ce_within(x, a) = (a[1] = x[1]; copyto!(a, 3, a, 1, 1); a[3])
ce_out(x, a) = (a[2] = x[1]; b = [0.0]; copyto!(b, 1, a, 2, 1); b[1] * x[2])
ce_rounds(x, a) = (
    s = 0.0; for k in 1:(length(a) - 1)
        s += a[k]; copyto!(a, k + 1, x, 1, 1)
    end; s
)
ce_rounds_within(x, a) = (
    a[1] = x[1]; for k in 1:(length(a) - 1)
        copyto!(a, k + 1, a, k, 1)
    end; a[end]
)
ce_rounds_out(x, a) = (
    b = zeros(3); for k in 1:3
        copyto!(b, k, a, k, 1); a[k + 1] = x[1] * k
    end; sum(b)
)
# A round of a loop leaves a number for a later one, through a function, a view or an index.
ce_loop_index(x, a) = (
    a[1] = x[1]; for i in 2:length(a)
        a[i] = a[i - 1] * x[2]
    end; a[end]
)
ce_loop_function(x, a) = (
    ce_put!(a, 1, x[1]); for i in 2:length(a)
        ce_put!(a, i, ce_get(a, i - 1) * x[2])
    end; ce_get(a, length(a))
)
ce_loop_next(x, a) = (
    s = 0.0; for i in 1:(length(a) - 1)
        s += ce_get(a, i); ce_put!(a, i + 1, x[1] * i)
    end; s
)
ce_loop_back(x, a) = (
    s = 0.0; n = length(a); for i in 1:n
        s += a[n + 1 - i]; a[i] = x[1] * i
    end; s
)
ce_loop_view(x, a) = (
    s = 0.0; for k in 1:(length(a) - 1)
        v = view(a, k:(k + 1)); s += v[1]; v[2] = x[1] * k
    end; s
)

# These do not lose anything.
ce_constant(x, a) = (copyto!(a, 1, [3.0], 1, 1); a[1] * x[1])
ce_moved_constant(x, a) = (copyto!(a, 3, a, 1, 1); a[3] * x[1])
ce_unread(x, a) = (copyto!(a, 1, x, 1, 1); a[2] * x[2])
ce_read_only(x, a) = (b = [0.0]; copyto!(b, 1, a, 2, 1); b[1] * x[1])
ce_read_before(x, a) = (y = a[2] * x[1]; copyto!(a, 2, x, 2, 1); y)
ce_bits(x, a) = reinterpret(UInt64, a[1]) == reinterpret(UInt64, a[2]) ? x[1] : 2 * x[1]
ce_loop_constant(x, a) = (
    s = 0.0; for k in 1:(length(a) - 1)
        s += a[k] * x[1]; copyto!(a, k + 1, a, k, 1)
    end; s
)
ce_loop_filled(x, a) = (
    s = 0.0; for i in 2:length(a)
        a[i] = a[i - 1] + 1.0; s += a[i] * x[1]
    end; s
)
ce_loop_unread(x, a) = (
    for i in eachindex(a)
        a[i] = x[1] * i
    end; x[2]
)

const CE_LOST = (
    ce_one, ce_end, ce_unsafe, ce_helper, ce_new, ce_new_twice, ce_within, ce_out, ce_rounds, ce_rounds_within,
    ce_rounds_out, ce_loop_function, ce_loop_next, ce_loop_back, ce_loop_view, ce_loop_index,
)
const CE_RIGHT = (
    ce_constant, ce_moved_constant, ce_unread, ce_read_only, ce_read_before, ce_bits, ce_loop_constant, ce_loop_filled,
    ce_loop_unread,
)

ce_array() = [0.5, 0.25, 0.75, 1.5]
ce_two!(y, f, x, a) = (y[1] = f(x, a); y[2] = 3 * y[1]; nothing)
function ce_gradient(f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(x), dx), Const(ce_array()))
    return dx
end
function ce_gradients(f, x)
    dx = (zero(x), zero(x))
    autodiff(
        Reverse, ce_two!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), Const(f),
        BatchDuplicated(copy(x), dx), Const(ce_array()),
    )
    return dx
end

@testset "A copied element loses its derivative: $f" for f in CE_LOST
    x = [0.6, 1.3]
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ce_gradient(f, x)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError ce_gradients(f, x)
end
@testset "A copied element loses nothing: $f" for f in CE_RIGHT
    x = [0.6, 1.3]
    want = map(1:2) do i
        h = 1.0e-4
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(up, ce_array()) - f(down, ce_array())) / (2 * h)
    end
    @test ce_gradient(f, x) ≈ want rtol = 1.0e-6
    dx = ce_gradients(f, x)
    @test dx[1] ≈ want rtol = 1.0e-6
    @test dx[2] ≈ 3 .* want rtol = 1.0e-6
end

# Elements of other sizes, and an array inside a `Const` tuple.
ce_typed(x, a) = (b = similar(a, 2); fill!(b, zero(eltype(a))); b[1] = convert(eltype(a), x[1]); copyto!(a, 2, b, 1, 1); Float64(abs2(a[2])))
ce_field(x, t) = (copyto!(t.b, 2, x, 1, 1); t.b[2] * t.k)
ce_field_constant(x, t) = (copyto!(t.b, 2, t.c, 1, 1); t.b[2] * x[1])
@testset "A copied element of type $T" for T in (Float32, Float16, ComplexF32, ComplexF64)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, ce_typed, Active, Duplicated([0.6, 1.3], [0.0, 0.0]), Const(ones(T, 3)))
end
@testset "A copied element in an array of a Const tuple" begin
    t() = (; b = [1.0, 2.0], c = [3.0, 4.0], k = 2)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, ce_field, Active, Duplicated([0.6, 1.3], [0.0, 0.0]), Const(t()))
    dx = [0.0, 0.0]
    autodiff(Reverse, ce_field_constant, Active, Duplicated([0.6, 1.3], dx), Const(t()))
    @test dx == [3.0, 0.0]
end

# Integers that are not the bits of a number stay without a derivative.
ce_integers(x, k) = (copyto!(k, 2, [length(x)], 1, 1); k[2] * x[1])
struct CEPair
    n::Int32
    w::Float32
end
ce_pair(x, p) = (copyto!(p, 2, p, 1, 1); p[2].w * p[2].n * x[1])
@testset "Copied elements that hold no number of the input" begin
    dx = [0.0, 0.0]
    autodiff(Reverse, ce_integers, Active, Duplicated([0.6, 1.3], dx), Const([1, 5]))
    @test dx == [2.0, 0.0]
    dx = [0.0, 0.0]
    autodiff(Reverse, ce_pair, Active, Duplicated([0.6, 1.3], dx), Const([CEPair(2, 3), CEPair(1, 1)]))
    @test dx == [6.0, 0.0]
end
