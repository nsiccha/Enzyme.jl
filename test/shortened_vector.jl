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

const SV_PROGRAMS = (
    sv_pop, sv_pop_used, sv_pop_twice, sv_push_pop, sv_pop_push, sv_push_pop_loop, sv_shrink, sv_grow_shrink, sv_empty,
    sv_single, sv_complex, sv_pop_copy, sv_push_copy, sv_called, sv_references,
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
