using Enzyme, Test

# A vector whose length changed after it was made. Before Julia 1.11 the reverse of `pop!` took the
# length the vector was made with for its present one. So it cleared the derivative of another
# element than the one it brought back, or wrote past the end of the vector, over the object that
# lies behind it. `copy` cleared as many elements as the original once had.
sv_pop(x) = (b = [x[1], 2 * x[1], 3 * x[1]]; pop!(b); sum(abs2, b) * x[2])
sv_pop_used(x) = (b = [x[1], 2 * x[1], 3 * x[1]]; y = pop!(b); sum(abs2, b) * x[2] + y^2)
sv_pop_twice(x) = (b = [x[1], 2 * x[1], 3 * x[1]]; y = pop!(b) * pop!(b); sum(abs2, b) * x[2] + y)
sv_push_pop(x) = (b = [x[1], 2 * x[1]]; push!(b, 3 * x[1]); push!(b, 4 * x[1]); pop!(b); sum(abs2, b) * x[2])
sv_pop_push(x) = (b = [x[1], 2 * x[1], 3 * x[1]]; y = pop!(b); push!(b, y * x[2]); push!(b, y); sum(abs2, b))
sv_push_pop_loop(x) = (
    b = [x[1]]; for k in 1:9
        push!(b, k * x[2])
    end; s = 0.0; for _ in 1:4
        s += pop!(b) * sum(abs2, b)
    end; s
)
sv_shrink(x) = (b = [x[1], x[2], 3 * x[1], 4 * x[2], 5 * x[1]]; resize!(b, 2); sum(abs2, b))
sv_grow_shrink(x) = (b = [x[1]]; append!(b, x); append!(b, x); resize!(b, 3); sum(abs2, b) * x[1])
sv_empty(x) = (b = [x[1], x[2], 3 * x[1]]; s = sum(abs2, b); empty!(b); push!(b, x[2]); s * b[1])
sv_single(x) = (b = Float32[x[1], 2 * x[1]]; push!(b, x[2]); push!(b, x[1]); pop!(b); Float64(sum(abs2, b)))
sv_complex(x) = (b = [complex(x[1], x[2])]; push!(b, 2 * b[1]); push!(b, 3 * b[1]); pop!(b); sum(abs2, b))
sv_pop_copy(x) = (b = [x[1], 2 * x[1], 3 * x[1], 4 * x[1], 5 * x[1]]; pop!(b); pop!(b); sum(abs2, copy(b)) * x[2])
sv_push_copy(x) = (b = [x[1]]; push!(b, x[2]); push!(b, 2 * x[1]); sum(abs2, copy(b)) * x[2])
@noinline sv_inner(b, x) = (y = pop!(b); sum(abs2, b) * y * x[2])
sv_called(x) = (b = [x[1], 2 * x[1]]; push!(b, 3 * x[1]); push!(b, x[2]); sv_inner(b, x))
sv_references(x) = (b = [[x[1]], [x[2]], [2 * x[1]]]; y = pop!(b); (b[1][1] + 3 * b[2][1]) * y[1])
sv_references_unused(x) = (b = [[x[1]], [x[2]], [2 * x[1]]]; pop!(b); (b[1][1] + 3 * b[2][1]) * x[1])
sv_references_shrink(x) = (b = [[x[1]], [x[2]], [2 * x[1]]]; y = b[3]; resize!(b, 1); b[1][1] * y[1] * x[2])
sv_references_empty(x) = (b = [[x[1]], [x[2]]]; s = b[1][1] * b[2][1]; empty!(b); push!(b, [x[1]]); s * b[1][1])
sv_references_loop(x) = (
    b = [[x[1]]]; for k in 1:5
        push!(b, [k * x[2]])
    end; s = 0.0; for k in 1:4
        s += k * pop!(b)[1] * b[1][1]
    end; s
)
mutable struct sv_Three
    a::Float64
    b::Float64
    c::Float64
end
sv_objects(x) = (b = [sv_Three(x[1], x[2], k * x[1]) for k in 1:4]; y = pop!(b); resize!(b, 2); b[2].c * y.b + b[1].a)

const SV_PROGRAMS = (
    sv_pop, sv_pop_used, sv_pop_twice, sv_push_pop, sv_pop_push, sv_push_pop_loop, sv_shrink, sv_grow_shrink, sv_empty,
    sv_single, sv_complex, sv_pop_copy, sv_push_copy, sv_called, sv_references, sv_references_unused,
    sv_references_shrink, sv_references_empty, sv_references_loop, sv_objects,
)

sv_two!(y, f, x) = (y[1] = f(x); y[2] = 3 * y[1]; nothing)
function sv_gradient(mode, f, x)
    dx = zero(x)
    autodiff(mode, Const(f), Active, Duplicated(copy(x), dx))
    return dx
end
function sv_gradients(f, x)
    dx = (zero(x), zero(x))
    autodiff(Reverse, sv_two!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])), Const(f), BatchDuplicated(copy(x), dx))
    return dx
end

@testset "A vector with another length than it was made with: $f" for f in SV_PROGRAMS
    x = [0.6, 1.3]
    want = map(1:2) do i
        h = 1.0e-3
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2 * h)
    end
    @test sv_gradient(Reverse, f, x) ≈ want rtol = 1.0e-3
    @test sv_gradient(set_runtime_activity(Reverse), f, x) ≈ want rtol = 1.0e-3
    dx = sv_gradients(f, x)
    @test dx[1] ≈ want rtol = 1.0e-3
    @test dx[2] ≈ 3 .* want rtol = 1.0e-3
end

# What was written past the end of a vector stopped Julia with a segmentation fault or "GC error
# (probable corruption)" in a later garbage collection. Every size of the vectors here leaves
# another number of unused bytes behind it.
sv_sized(x, ::Val{N}) where {N} = (b = collect(ntuple(k -> k * x[1], Val(N))); pop!(b); pop!(b); sum(abs2, copy(b)) * x[2])
function sv_repeat(::Val{N}, times) where {N}
    x = [0.6, 1.3]
    want = [2 * x[1] * x[2], x[1]^2] .* sum(abs2, 1:(N - 2); init = 0)
    kept = Any[]
    right = true
    for i in 1:times
        dx = zero(x)
        autodiff(Reverse, sv_sized, Active, Duplicated(x, dx), Const(Val(N)))
        right &= dx ≈ want
        push!(kept, dx, Ref(i), Vector{Any}(undef, i % 5))
        i % 50 == 0 && GC.gc(false)
    end
    GC.gc()
    return right
end
@testset "Nothing is written past the end of a shortened vector of $N" for N in 2:9
    @test sv_repeat(Val(N), 200)
end

# The reverse of `pop!`, `resize!` and `empty!` brings the removed elements of the derivative back and
# clears them. Where the elements are references, it took the size of what they refer to for theirs, and
# cleared memory behind the vector. Here the vector has spare memory, and every word of it holds a mark.
sv_value(p::Vector{Float64}) = p[1]
sv_value(p::sv_Three) = p.a
sv_value(p::Tuple) = p[1]
sv_value(p::Float64) = p
sv_remove!(b, ::Val{:pop}) = (pop!(b); nothing)
sv_remove!(b, ::Val{:resize}) = (resize!(b, 2); nothing)
sv_remove!(b, ::Val{:empty}) = (empty!(b); nothing)
sv_read_remove!(b, x, how) = (s = sv_value(b[1]) * x[1]; sv_remove!(b, how); s)
sv_read_remove_two!(y, b, x, how) = (y[1] = sv_read_remove!(b, x, how); y[2] = 3 * y[1]; nothing)
const SV_MARK = 0x5a5a5a5a5a5a5a5a
const SV_SPARE = 512
sv_words(b) = SV_SPARE * Base.elsize(b) ÷ sizeof(UInt64)
function sv_marked(b)
    first = length(b) * Base.elsize(b) ÷ sizeof(UInt64) + 1
    sizehint!(b, SV_SPARE)
    GC.@preserve b for k in first:sv_words(b)
        unsafe_store!(Ptr{UInt64}(pointer(b)), SV_MARK, k)
    end
    return b, first
end
sv_keeps_marks(b, first) =
    GC.@preserve b all(k -> unsafe_load(Ptr{UInt64}(pointer(b)), k) == SV_MARK, first:sv_words(b))
sv_elements(::Type{Vector{Float64}}, v) = [[v] for _ in 1:4]
sv_elements(::Type{sv_Three}, v) = [sv_Three(v, v, v) for _ in 1:4]
sv_elements(::Type{Tuple{Float64, Vector{Float64}}}, v) = [(v, [v]) for _ in 1:4]
sv_elements(::Type{Float64}, v) = [v for _ in 1:4]

# From Julia 1.11 on, the garbage collector reads the spare memory, too, so it cannot hold marks. A
# vector is shortened without this rule there.
VERSION < v"1.11-" && @testset "Only the removed elements are cleared: $T $how" for T in
        (Vector{Float64}, sv_Three, Tuple{Float64, Vector{Float64}}, Float64), how in (:pop, :resize, :empty)
    @testset "$mode" for mode in (Reverse, set_runtime_activity(Reverse))
        db, first = sv_marked(sv_elements(T, 0.0))
        x, dx = [0.6], [0.0]
        autodiff(mode, sv_read_remove!, Active, Duplicated(sv_elements(T, 2.0), db), Duplicated(x, dx), Const(Val(how)))
        @test dx ≈ [2.0]
        # Nothing is left in the vector after `empty!`.
        @test how === :empty || sv_value(db[1]) ≈ 0.6
        @test sv_keeps_marks(db, first)
    end
    @testset "two gradients" begin
        marked = (sv_marked(sv_elements(T, 0.0)), sv_marked(sv_elements(T, 0.0)))
        dx = ([0.0], [0.0])
        autodiff(
            Reverse, sv_read_remove_two!, Const, BatchDuplicated(zeros(2), ([1.0, 0.0], [0.0, 1.0])),
            BatchDuplicated(sv_elements(T, 2.0), map(first, marked)), BatchDuplicated([0.6], dx), Const(Val(how)),
        )
        @test dx[1] ≈ [2.0]
        @test dx[2] ≈ [6.0]
        @test all(m -> sv_keeps_marks(m...), marked)
    end
end
