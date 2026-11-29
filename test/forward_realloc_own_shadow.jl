using Enzyme, Test

# Forward over Reverse (a Hessian-vector product) of a function whose reverse pass keeps an
# integer cache that grows with `realloc`.
#
# Base copies `eta[:, j]` of a reshaped view with the generic `_unsafe_getindex!` loop, which
# has an early exit, so its reverse pass caches the loop's index in a buffer it grows as the
# loop runs: `malloc(16)`, then `realloc(buffer, 32)`, and so on. `_unsafe_getindex` is not
# inlined, so the buffer leaves its augmented forward pass in the tape. For a short column of
# known length LLVM unrolls the loop.
#
# In the outer Forward pass the first buffer holds integers only and is therefore its own
# shadow, while the grown buffer, which the tape returns, has a shadow. libEnzyme's Forward
# rule for `realloc` reallocated the shadow of the old buffer, which here is the old buffer
# itself, right after the primal call had reallocated it. Whenever the primal call had moved
# the buffer, the second call freed it again: glibc aborts with `double free or corruption`
# or `free(): double free detected in tcache 2`, and the process then hangs in Julia's signal
# handler.
#
# The children below run such products and compare them with closed forms and with central
# differences of the gradient. Before each product they free every other one of a run of small
# `malloc` chunks, so that the cache's first buffer has an occupied neighbour and `realloc` has
# to move it.

const FORWARD_REALLOC_CHILD = raw"""
using Enzyme

# Leave free 32-byte chunks whose neighbours are in use, so that a small buffer allocated
# next cannot grow in place.
function fr_fragment_small_chunks()
    chunks = [Libc.malloc(16) for _ in 1:256]
    for i in 129:2:256
        Libc.free(chunks[i])
        chunks[i] = C_NULL
    end
    return chunks
end
fr_release(chunks) = foreach(Libc.free, chunks)

# A column of `rows` entries, with `rows` known to the compiler.
for rows in (2, 3, 4, 5, 8)
    @eval function $(Symbol(:fr_column_, rows))(u, scale, who)
        eta = reshape(view(u, 1:$(2rows)), $rows, 2)
        total = 0.0
        for j in who
            total += sum(exp.(scale .* eta[:, j]))
        end
        return total
    end
end

# The same with the number of rows only known at run time.
function fr_column_dynamic(u, scale, who, rows)
    eta = reshape(view(u, 1:(2rows)), rows, 2)
    total = 0.0
    for j in who
        total += sum(exp.(scale .* eta[:, j]))
    end
    return total
end

# The reported cell: a 2x2 matrix product of a reshaped column.
function fr_products(u, scale, who)
    eta = reshape(view(u, 1:8), 4, 2)
    total = 0.0
    for j in who
        E = reshape(exp.(scale .* eta[:, j]), 2, 2)
        total += sum(E * E)
    end
    return total
end

function fr_gradient(f::F, u, contexts::Vararg{Any, N}) where {F, N}
    du = zero(u)
    autodiff(Reverse, Const(f), Active, Duplicated(u, du), map(Const, contexts)...)
    return du
end

function fr_hvp(f::F, u, v, contexts::Vararg{Any, N}) where {F, N}
    chunks = fr_fragment_small_chunks()
    product = autodiff(
        Forward, Const(fr_gradient), Const(f), Duplicated(copy(u), copy(v)),
        map(Const, contexts)...,
    )[1]
    fr_release(chunks)
    return product
end

function fr_central(f::F, u, v, contexts::Vararg{Any, N}) where {F, N}
    h = 1.0e-5
    return (fr_gradient(f, u .+ h .* v, contexts...) .- fr_gradient(f, u .- h .* v, contexts...)) ./ (2h)
end

# sum over the cells of sum(exp.(scale .* column)) has a diagonal Hessian.
function fr_column_expected(u, v, scale, who, rows)
    expected = zero(u)
    for j in who, i in 1:rows
        k = (j - 1) * rows + i
        expected[k] += scale^2 * exp(scale * u[k]) * v[k]
    end
    return expected
end

scale = 0.8
who = [1, 2, 1, 2, 2]
right = 0
total = 0
for rows in (2, 3, 4, 5, 8)
    u = [0.1 * sin(3.0 * k) + 0.05 * k for k in 1:(2rows + 3)]
    v = [cos(1.7 * k) for k in 1:(2rows + 3)]
    expected = fr_column_expected(u, v, scale, who, rows)
    f = getfield(Main, Symbol(:fr_column_, rows))
    for round in 1:3
        global total += 2
        global right += isapprox(fr_hvp(f, u, v, scale, who), expected; rtol = 1.0e-12, atol = 1.0e-14)
        global right += isapprox(fr_hvp(fr_column_dynamic, u, v, scale, who, rows), expected; rtol = 1.0e-12, atol = 1.0e-14)
    end
end
u = [0.1, -0.2, 0.3, 0.05, 0.5, 0.7, 0.2, 0.9]
v = collect(range(-1.0, 1.0; length = 8))
for round in 1:3
    global total += 1
    global right += isapprox(fr_hvp(fr_products, u, v, scale, who), fr_central(fr_products, u, v, scale, who); rtol = 1.0e-6)
end
GC.gc(true)
println("DONE ", right, " ", total)
"""

@testset "Forward over Reverse grows the integer cache of a column slice once" begin
    for round in 1:2
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $FORWARD_REALLOC_CHILD`
        out = IOBuffer()
        proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
        # An aborted child hangs in Julia's signal handler: glibc still holds its heap lock.
        timer = Timer(900) do _
            kill(proc, Base.SIGKILL)
        end
        wait(proc)
        close(timer)
        output = String(take!(out))
        done = filter(startswith("DONE "), split(output, '\n'))
        @test success(proc)
        @test done == ["DONE 33 33"]
        if !success(proc) || done != ["DONE 33 33"]
            println(stderr, "Child output (round ", round, "):\n", output)
        end
    end
end
