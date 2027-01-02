using Enzyme, Test

# Julia's runtime copies an array whose elements hold references, with the numbers beside them.
# Reverse copied the shadows in the same way and did nothing in the reverse pass, so the numbers
# in the copy kept their derivative (`copy`, `push!`, `vcat` and slices on Julia 1.11 and later,
# `copy` on Julia 1.10).

struct CopiedPair
    w::Float64
    v::Vector{Float64}
end
# The reference comes first, and the numbers are of two types.
struct CopiedLast
    v::Vector{Float64}
    a::Float32
    w::Float64
end
# Numbers inside a field, beside data without a derivative.
struct CopiedNested
    p::CopiedPair
    k::Int
    z::ComplexF64
    maybe::Union{Nothing, Float64}
end

csn_make(::Type{CopiedPair}, w, v) = CopiedPair(w, v)
csn_make(::Type{CopiedLast}, w, v) = CopiedLast(v, Float32(w), w)
csn_make(::Type{CopiedNested}, w, v) = CopiedNested(CopiedPair(w, v), 3, complex(w, 2 * w), w)
csn_make(::Type{Tuple{Float64, Vector{Float64}}}, w, v) = (w, v)
csn_number(p::CopiedPair) = p.w
csn_number(p::CopiedLast) = p.w * p.a
csn_number(p::CopiedNested) = (m = p.maybe; p.p.w * real(p.z) + imag(p.z) + (m === nothing ? 0.0 : m))
csn_number(p::Tuple) = p[1]
csn_vector(p::Union{CopiedPair, CopiedLast}) = p.v
csn_vector(p::CopiedNested) = p.p.v
csn_vector(p::Tuple) = p[2]
const CSN_TYPES = (CopiedPair, CopiedLast, CopiedNested, Tuple{Float64, Vector{Float64}})

@noinline csn_array(::Type{T}, x) where {T} = T[csn_make(T, k * x[1], [x[2], k * x[1]]) for k in 1:3]
@noinline function csn_total(b)
    s = 0.0
    for (i, p) in enumerate(b)
        s += i * csn_number(p)^2 + csn_number(p) * csn_vector(p)[1] * csn_vector(p)[2]
    end
    return s
end

# `c` is a constant array of the same structs.
csn_copy(T, c, x) = csn_total(copy(csn_array(T, x)))
csn_dynamic(T, c, x) = csn_total(copy(Ref{Any}(csn_array(T, x))[]))::Float64
function csn_both(T, c, x)
    b = csn_array(T, x)
    d = copy(b)
    b[1] = csn_make(T, x[2], x)
    csn_vector(d[2])[1] = 3 * x[1]
    return csn_total(b) + 2 * csn_total(d)
end
function csn_push(T, c, x)
    b = T[]
    for k in 1:9
        push!(b, csn_make(T, k * x[1], x))
    end
    return csn_total(b)
end
csn_append(T, c, x) = csn_total(append!(csn_array(T, x), csn_array(T, 2 .* x)))
csn_vcat(T, c, x) = csn_total(vcat(csn_array(T, x), csn_array(T, 2 .* x)))
csn_slice(T, c, x) = csn_total(csn_array(T, x)[2:3])
csn_down(T, c, x) = (b = csn_array(T, x); copyto!(b, 1, b, 2, 2); csn_total(b))
csn_up(T, c, x) = (b = csn_array(T, x); copyto!(b, 2, b, 1, 2); csn_total(b))
function csn_loop(T, c, x)
    b = csn_array(T, x)
    s = 0.0
    for k in 1:3
        b = copy(b)
        b[k] = csn_make(T, csn_vector(b[k])[2] * x[2], csn_vector(b[k]))
        s += csn_total(b)
    end
    return s
end
function csn_unassigned(T, c, x)
    b = Vector{T}(undef, 3)
    b[2] = csn_make(T, x[1], x)
    d = copy(b)
    return isassigned(d, 1) ? 0.0 : csn_total((d[2],))
end
csn_constant(T, c, x) = csn_total(copy(c)) * x[1]
csn_constant_mixed(T, c, x) = (b = copy(c); b[1] = csn_make(T, x[1], [x[2], 1.0]); csn_total(b) * x[2])
csn_constant_append(T, c, x) = csn_total(append!(csn_array(T, x), c))

const CSN_X = [0.6, 1.3]
csn_constant_array(::Type{T}) where {T} = T[csn_make(T, 0.5 * k, [0.7, 0.2 * k]) for k in 1:3]
function csn_difference(f, T, x)
    return map(eachindex(x)) do i
        # Large enough for the `Float32` in one of the structs.
        h = 1.0e-3
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(T, csn_constant_array(T), up) - f(T, csn_constant_array(T), down)) / (2 * h)
    end
end
function csn_reverse(mode, f, T, x)
    dx = zero(x)
    autodiff(mode, Const(f), Active, Const(T), Const(csn_constant_array(T)), Duplicated(copy(x), dx))
    return dx
end
csn_two!(y, f, T, c, x) = (y[1] = f(T, c, x); y[2] = 3 * y[1]; nothing)
function csn_batched(f, T, x)
    dx = (zero(x), zero(x))
    autodiff(
        Reverse, Const(csn_two!), Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), Const(f), Const(T),
        Const(csn_constant_array(T)), BatchDuplicated(copy(x), dx),
    )
    return dx
end
csn_forward(f, T, x) =
    [only(autodiff(Forward, Const(f), Const(T), Const(csn_constant_array(T)), Duplicated(copy(x), Float64[i == j for j in eachindex(x)]))) for i in eachindex(x)]

const CSN_PROGRAMS = (
    csn_copy, csn_dynamic, csn_both, csn_push, csn_append, csn_vcat, csn_slice, csn_down, csn_up, csn_loop,
    csn_unassigned, csn_constant, csn_constant_mixed,
    # Julia 1.10 copies `c` with a loop, whose derivative raises EnzymeRuntimeActivityError.
    (VERSION >= v"1.11" ? (csn_constant_append,) : ())...,
)

@testset "Copies of $T: $f" for T in CSN_TYPES, f in CSN_PROGRAMS
    want = csn_difference(f, T, CSN_X)
    @test csn_reverse(Reverse, f, T, CSN_X) ≈ want rtol = 1.0e-3
    # Every program, but not each with every type: these take time to compile.
    if T === CopiedLast || f in (csn_copy, csn_push)
        @test csn_reverse(set_runtime_activity(Reverse), f, T, CSN_X) ≈ want rtol = 1.0e-3
        first_direction, second = csn_batched(f, T, CSN_X)
        @test first_direction ≈ want rtol = 1.0e-3
        @test second ≈ 3 .* want rtol = 1.0e-3
        @test csn_forward(f, T, CSN_X) ≈ want rtol = 1.0e-3
    end
end

# Structs without a number, and numbers without a reference, are copied as before.
csn_names(x) = (
    b = [(k, "ab") for k in 1:3]; s = 0.0; for (k, n) in copy(b)
        s += k * ncodeunits(n) * x[1]
    end; s
)
csn_plain(x) = (
    b = [(k * x[1], k) for k in 1:3]; s = 0.0; for (w, k) in vcat(b, copy(b))
        s += w * k
    end; s
)
csn_grown(x) = (
    b = Float64[]; for k in 1:9
        push!(b, k * x[1])
    end; sum(copy(b))
)
@testset "Copies of other elements" begin
    for (f, want) in ((csn_names, 12.0), (csn_plain, 28.0), (csn_grown, 45.0))
        dx = [0.0]
        autodiff(Reverse, f, Active, Duplicated([0.5], dx))
        @test dx == [want]
    end
end

# A union of a number and a type without data. The runtime takes an index here, not an address.
csn_missing(x) = (
    b = Union{Missing, Float64}[x[1], missing, x[2]]; s = 0.0; for p in copy(b)
        s += p === missing ? 0.0 : p^2
    end; s
)
csn_missing!(y, x) = (y[1] = csn_missing(x); y[2] = 3 * y[1]; nothing)
# The type does not tell which elements of the copy are numbers.
struct CopiedEither
    w::Union{Int, Float64}
    v::Vector{Float64}
end
csn_either(x) = (
    b = [CopiedEither(x[1], x), CopiedEither(3, x)]; s = 0.0; for p in copy(b)
        w = p.w; w isa Float64 && (s += w * p.v[2])
    end; s
)
@testset "Copies of unions" begin
    if VERSION >= v"1.13"
        dx = [0.0, 0.0]
        autodiff(Reverse, csn_missing, Active, Duplicated([0.5, 1.5], dx))
        @test dx ≈ [1.0, 3.0]
        dx = ([0.0, 0.0], [0.0, 0.0])
        autodiff(Reverse, csn_missing!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), BatchDuplicated([0.5, 1.5], dx))
        @test dx[1] ≈ [1.0, 3.0]
        @test dx[2] ≈ [3.0, 9.0]
    end
    @test_throws "the type does not tell" autodiff(Reverse, csn_either, Active, Duplicated([0.5, 1.5], [0.0, 0.0]))
end

# Arrays of the caller, with derivatives in both.
csn_into!(d, s) = (copyto!(d, s); nothing)
csn_part!(d, s) = (copyto!(d, 2, s, 1, 2); nothing)
csn_inside!(d) = (copyto!(d, 2, d, 1, 2); nothing)
csn_pick!(d, s, x) = (copyto!(d, s); x[1] * csn_number(d[2]))
csn_structs(w...) = [CopiedPair(k, [10.0 * k]) for k in w]
csn_numbers(b) = [p.w for p in b]
csn_vectors(b) = [p.v[1] for p in b]

# Julia 1.10 ends in libEnzyme on a `copyto!` between two of these arrays.
VERSION >= v"1.11" && @testset "Arrays of the caller, $mode" for mode in (Reverse, set_runtime_activity(Reverse))
    d, s = csn_structs(1, 2, 3), csn_structs(7, 8, 9)
    dd, ds = csn_structs(5, 6, 7), csn_structs(100, 200, 300)
    vectors = [p.v for p in ds]
    autodiff(mode, csn_into!, Const, Duplicated(d, dd), Duplicated(s, ds))
    @test csn_numbers(d) == [7, 8, 9]
    @test csn_numbers(dd) == [0, 0, 0]
    @test csn_numbers(ds) == [105, 206, 307]
    # The references of the shadow follow those of the primal.
    @test all(dd[k].v === vectors[k] for k in 1:3)

    dd, ds = csn_structs(5, 6, 7), csn_structs(100, 200, 300)
    autodiff(mode, csn_part!, Const, Duplicated(csn_structs(1, 2, 3), dd), Duplicated(s, ds))
    @test csn_numbers(dd) == [5, 0, 0]
    @test csn_numbers(ds) == [106, 207, 300]

    dd = csn_structs(5, 6, 7)
    autodiff(mode, csn_inside!, Const, Duplicated(csn_structs(1, 2, 3), dd))
    @test csn_numbers(dd) == [11, 7, 0]

    dd, ds = (csn_structs(5, 6, 7), csn_structs(50, 60, 70)), (csn_structs(1, 1, 1), csn_structs(2, 2, 2))
    autodiff(mode, csn_into!, Const, BatchDuplicated(csn_structs(1, 2, 3), dd), BatchDuplicated(s, ds))
    @test csn_numbers.(dd) == ([0, 0, 0], [0, 0, 0])
    @test csn_numbers.(ds) == ([6, 7, 8], [52, 62, 72])

    dd = csn_structs(5, 6, 7)
    autodiff(mode, csn_into!, Const, Duplicated(csn_structs(1, 2, 3), dd), Const(s))
    @test csn_numbers(dd) == [0, 0, 0]
    @test (csn_numbers(s), csn_vectors(s)) == ([7, 8, 9], [70, 80, 90])
end

VERSION >= v"1.11" && @testset "Arrays that are their own shadow" begin
    mode = set_runtime_activity(Reverse)
    d, dd, s, dx = csn_structs(1, 2, 3), csn_structs(0, 0, 0), csn_structs(7, 8, 9), [0.0]
    autodiff(mode, csn_pick!, Active, Duplicated(d, dd), Duplicated(s, s), Duplicated([2.0], dx))
    @test (csn_numbers(d), csn_numbers(dd), dx) == ([7, 8, 9], [0, 0, 0], [8])
    @test (csn_numbers(s), csn_vectors(s)) == ([7, 8, 9], [70, 80, 90])
    d, ds, dx = csn_structs(1, 2, 3), csn_structs(0, 0, 0), [0.0]
    autodiff(mode, csn_pick!, Active, Duplicated(d, d), Duplicated(s, ds), Duplicated([2.0], dx))
    @test (csn_numbers(d), csn_vectors(d), dx) == ([7, 8, 9], [70, 80, 90], [8])
    @test csn_numbers(s) == [7, 8, 9]
end

# Forward over Reverse differentiates what the rule adds.
csn_cubes(x) = (
    s = 0.0; for p in copy([CopiedPair(x[k], [x[k]]) for k in 1:3])
        s += p.w^3 + p.v[1]^3
    end; s
)
function csn_grown_cubes(x)
    b = CopiedPair[]
    for k in 1:3, _ in 1:3
        push!(b, CopiedPair(x[k], x))
    end
    s = 0.0
    for p in b
        s += p.w^3
    end
    return s
end
csn_gradient(f, x) = (dx = zero(x); autodiff_deferred(Reverse, Const(f), Active, Duplicated(x, dx)); dx)
@testset "Second derivatives: $f" for (f, factor) in ((csn_cubes, 12.0), (csn_grown_cubes, 18.0))
    x, direction = [1.0, 2.0, 3.0], [1.0, 0.5, 0.0]
    @test only(autodiff(Forward, csn_gradient, Const(f), Duplicated(x, direction))) ≈ factor .* x .* direction
end

# Reverse over Reverse, too. The outer derivative called the function that adds the numbers for the inner one, but LLVM had
# fitted that to its calls there. Julia then crashed, or the program raised a `BoundsError`.
@noinline csn_line(::Type{T}, x, n) where {T} = (
    b = T[]; for k in 1:n
        push!(b, csn_make(T, k * x, [1.0, 1.0]))
    end; b
)
@noinline csn_sum(b) = (
    s = 0.0; for p in b
        s += csn_number(p)
    end; s
)
csn_copied_line(T, x, n) = csn_sum(copy(csn_line(T, x, n)))
csn_copied_three(T, x, n) = (a = csn_line(T, x, n); b = copy(a); csn_number(b[1])^2 + csn_number(b[2])^2 + csn_number(b[3])^2)
csn_line_slope(f, T, x, n) = autodiff(Reverse, f, Active, Const(T), Active(x), Const(n))[1][2]
# The outer function copies more elements than the inner one, or fewer.
csn_line_twice(f, T, x, n, more) = csn_copied_three(T, x, more) * csn_line_slope(f, T, x, n)
@testset "Reverse over Reverse through copies of $n and $more $T: $f" for
    T in CSN_TYPES, f in (csn_copied_line, csn_copied_three), (n, more) in ((3, 3), (3, 10), (10, 3))
    # Some of the numbers are `Float32`, so a smaller step is less exact.
    nudge = 1.0e-3
    want = (csn_line_twice(f, T, 0.7 + nudge, n, more) - csn_line_twice(f, T, 0.7 - nudge, n, more)) / 2nudge
    found = try
        autodiff(Reverse, csn_line_twice, Active, Const(f), Const(T), Active(0.7), Const(n), Const(more))[1][3]
    catch err
        err
    end
    if found isa Union{Enzyme.Compiler.EnzymeNoTypeError, Enzyme.Compiler.EnzymeNoDerivativeError}
        # Enzyme does not differentiate Julia 1.10's code for new references a second time, and not every type of element.
        @test VERSION < v"1.11-" || !(T in (CopiedPair, CopiedLast))
    else
        @test found ≈ want rtol = 1.0e-3
    end
end

# The function that Julia 1.11 calls for `copy` of an array.
@static if VERSION >= v"1.11"
    function csn_runtime_slice(m::Memory{T}, first, n) where {T}
        r = memoryref(m, first)
        return ccall(:jl_genericmemory_copy_slice, Ref{Memory{T}}, (Any, Ptr{Cvoid}, Int), r.mem, r.ptr_or_offset, n)
    end
    function csn_sliced(x)
        m = Memory{CopiedPair}(undef, 3)
        for k in 1:3
            m[k] = CopiedPair(k * x[1], [x[2]])
        end
        s = m[2].w
        for p in csn_runtime_slice(m, 2, 2)
            s += p.w * p.v[1]
        end
        return s
    end
    @testset "Slices of a Memory" begin
        dx = [0.0, 0.0]
        autodiff(Reverse, csn_sliced, Active, Duplicated([0.5, 1.5], dx))
        @test dx ≈ [2 + 5 * 1.5, 5 * 0.5]
    end
end

# Plain numbers. On Julia 1.10 the reverse pass read the length of the original where that array
# was made, not where it was copied, so what `push!` had added kept its derivative.
cgn_push(x) = (b = Float64[]; push!(b, x[1]); sum(copy(b)) * x[2])
cgn_push_many(x) = (
    b = Float64[]; for k in 1:9
        push!(b, k * x[1])
    end; sum(abs2, copy(b)) * x[2]
)
cgn_started(x) = (b = [x[1], 2 * x[1]]; push!(b, 3 * x[1]); sum(copy(b)) * x[2])
cgn_append(x) = (b = [x[1]]; append!(b, x); sum(copy(b)) * x[2])
cgn_resize(x) = (b = [x[1]]; resize!(b, 3); b[2] = b[3] = x[1]; sum(copy(b)) * x[2])
cgn_pop(x) = (b = [x[1], 2 * x[1], 3 * x[1]]; pop!(b); sum(copy(b)) * x[2])
cgn_single(x) = (b = Float32[]; push!(b, x[1]); push!(b, x[2]); sum(abs2, copy(b)))
cgn_complex(x) = (b = ComplexF64[]; push!(b, complex(x[1], x[2])); sum(abs2, copy(b)))
# One of the two arrays changes its length after the copy.
cgn_original_later(x) = (b = [x[1]]; c = copy(b); push!(b, x[2]); push!(b, x[1]); sum(abs2, c) * sum(b))
cgn_copy_later(x) = (b = [x[1]]; c = copy(b); push!(c, x[2]); sum(abs2, c) * sum(b))
cgn_copy_shorter(x) = (b = [x[1], x[2]]; c = copy(b); y = pop!(c); sum(abs2, c) * y)
@noinline cgn_inner(x, k) = (b = Float64[]; push!(b, k * x[1]); c = copy(b); push!(b, x[2]); sum(abs2, c) * sum(b))
cgn_called(x) = cgn_inner(x, 1) * cgn_inner(x, 2)
cgn_loop(x) = (
    b = Float64[]; s = 0.0; for k in 1:4
        push!(b, k * x[1]); s += sum(abs2, copy(b)) * x[2]
    end; s
)
cgn_dynamic(x) = Base.inferencebarrier(cgn_inner)(x, 3)::Float64
cgn_two!(y, f, x) = (y[1] = f(x); y[2] = 3 * y[1]; nothing)
@testset "Copies of a grown array: $f" for f in (
        cgn_push, cgn_push_many, cgn_started, cgn_append, cgn_resize, cgn_pop, cgn_single, cgn_complex, cgn_original_later,
        cgn_copy_later, cgn_copy_shorter, cgn_called, cgn_loop, cgn_dynamic,
    )
    x = [0.6, 1.3]
    want = map(1:2) do i
        h = 1.0e-3
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2 * h)
    end
    for mode in (Reverse, set_runtime_activity(Reverse))
        dx = zero(x)
        autodiff(mode, Const(f), Active, Duplicated(copy(x), dx))
        @test dx ≈ want rtol = 1.0e-3
    end
    dx = (zero(x), zero(x))
    autodiff(Reverse, cgn_two!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), Const(f), BatchDuplicated(copy(x), dx))
    @test dx[1] ≈ want rtol = 1.0e-3
    @test dx[2] ≈ 3 .* want rtol = 1.0e-3
end
