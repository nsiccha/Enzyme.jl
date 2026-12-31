using Enzyme, Libdl, Test

# The reverse pass caches each inner loop's trip count in an integer buffer.
# That buffer is constant in the outer forward pass, but still needs freeing.
function variable_trip_sum(x)
    total = 0.0
    for xi in x
        s = 0.0
        j = 0
        while j < 20 && s < 0.7
            s = 0.9s + sin(xi + 0.1s)
            j += 1
        end
        total += s
    end
    return total
end

function variable_trip_gradient!(g, x)
    fill!(g, 0.0)
    autodiff(Reverse, Const(variable_trip_sum), Active, Duplicated(x, g))
    return nothing
end

function variable_trip_hvp!(h, g, x, v)
    fill!(h, 0.0)
    autodiff(Forward, Const(variable_trip_gradient!), Duplicated(g, h), Duplicated(x, v))
    return nothing
end

# Native loop caches are not counted by Julia's allocation counter. On glibc,
# mallinfo2 reports bytes still in use even after Julia's garbage collector ran.
struct LoopCacheMallInfo
    arena::Csize_t
    ordblks::Csize_t
    smblks::Csize_t
    hblks::Csize_t
    hblkhd::Csize_t
    usmblks::Csize_t
    fsmblks::Csize_t
    uordblks::Csize_t
    fordblks::Csize_t
    keepcost::Csize_t
end

function loop_cache_live_bytes(mallinfo2)
    GC.gc(true)
    GC.gc(true)
    info = ccall(mallinfo2, LoopCacheMallInfo, ())
    return Int(info.uordblks + info.hblkhd)
end

function loop_cache_growth(mallinfo2, count, hvp!::F, args::Vararg{Any, N}) where {F, N}
    hvp!(args...)
    before = loop_cache_live_bytes(mallinfo2)
    for _ in 1:count
        hvp!(args...)
    end
    return loop_cache_live_bytes(mallinfo2) - before
end

@testset "Forward over Reverse releases constant loop caches" begin
    if VERSION >= v"1.12-"
        # Julia 1.12 and 1.13 already reject this kernel before measuring memory:
        # the outer Forward pass differentiates an untyped memoryref byte offset.
        # Tracked with Enzyme todo 14jm2ow; both old and repaired libraries fail.
        # The native LLVM regression covers the free itself on every backend.
        @test_skip VERSION < v"1.12-"
    else
        for x in (Float64[], [-0.2], [0.1, 0.2, 0.5, 0.9], collect(range(0.1, 0.5; length = 72)))
            v = cos.(x)
            g, h = zero(x), zero(x)
            variable_trip_hvp!(h, g, x, v)
            plus, minus = zero(x), zero(x)
            step = 1.0e-5
            variable_trip_gradient!(plus, x .+ step .* v)
            variable_trip_gradient!(minus, x .- step .* v)
            @test all(isfinite, g)
            @test h ≈ (plus .- minus) ./ (2step) rtol = 1.0e-6 atol = 1.0e-7
        end

        libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
        mallinfo2 = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
        if mallinfo2 != C_NULL
            x = collect(range(0.1, 0.5; length = 72))
            v = cos.(x)
            g, h = zero(x), zero(x)
            # Compile the measurement itself before checking two independent batches.
            loop_cache_growth(mallinfo2, 1, variable_trip_hvp!, h, g, x, v)
            for _ in 1:2
                # The bug retains about 1.2 MB per batch. Allow small unrelated
                # allocator bookkeeping, but not a cache per evaluation.
                @test loop_cache_growth(mallinfo2, 2000, variable_trip_hvp!, h, g, x, v) < 65536
            end
        else
            @test_skip mallinfo2 != C_NULL
        end
        libc == C_NULL || Libdl.dlclose(libc)
    end
end

# The search inside the loop makes Reverse cache a variable number of
# entries per row. Forward can duplicate the buffers even when the table
# holding their addresses is constant.
@inline function row_position(rows, row)
    k = findfirst(==(row), rows)
    k === nothing && throw(BoundsError(rows, row))
    return k
end

function interval_value(a, b)
    a = max(min(a, 30.0), -30.0)
    b = max(min(b, 30.0), -30.0)
    return b <= a ? -1.0 : a > 0 ? log1p(exp(-a)) - b : log1p(exp(b)) + a
end

function row_sum(x, rows)
    total = 0.0
    for row in rows
        total += interval_value(-30.0, 0.3 - x[row_position(rows, row)])
    end
    return total
end

function row_gradient!(g, x, rows)
    fill!(g, 0.0)
    autodiff(Reverse, Const(row_sum), Active, Duplicated(x, g), Const(rows))
    return nothing
end

function row_hvp!(h, g, x, v, rows)
    for direction in h
        fill!(direction, 0.0)
    end
    autodiff(Forward, Const(row_gradient!), BatchDuplicated(g, h), BatchDuplicated(x, v), Const(rows))
    return nothing
end

@testset "Forward over Reverse releases each direction's packed buffers" begin
    libc = Sys.islinux() ? Libdl.dlopen_e("libc.so.6") : C_NULL
    mallinfo2 = libc == C_NULL ? C_NULL : Libdl.dlsym_e(libc, :mallinfo2)
    for n in (7, 42), width in (1, 4)
        rows = collect(n:-1:1)
        x = collect(range(0.31, 0.97; length = n))
        g = zero(x)
        h = ntuple(_ -> zero(x), width)
        v = ntuple(k -> cos.(k .* x), width)
        row_hvp!(h, g, x, v, rows)
        # All rows are in the smooth log1p branch.
        z = exp.(x .- 0.3)
        @test g ≈ -1 ./ (1 .+ z)
        for k in 1:width
            @test h[k] ≈ v[k] .* z ./ (1 .+ z) .^ 2
        end
        if n == 42 && mallinfo2 != C_NULL
            loop_cache_growth(mallinfo2, 1, row_hvp!, h, g, x, v, rows)
            for _ in 1:2
                # One leaked direction alone retained over 1 MiB per batch.
                @test loop_cache_growth(mallinfo2, 128, row_hvp!, h, g, x, v, rows) < 65536
            end
        end
    end
    libc == C_NULL || Libdl.dlclose(libc)
end

# Reverse saves the indices before the inner loop overwrites them. A separate
# initial allocation for the remembered size of that integer buffer could be
# inactive even though Forward needed a shadow of its loop-carried pointer.
function counted_index_sum(x, groups)
    total = 0.0
    @inbounds for ids in groups
        for j in eachindex(ids)
            k = ids[j]
            total += x[k]^3
            ids[j] = k % length(x) + 1
        end
    end
    return total
end

function counted_index_gradient!(g, x, groups)
    fill!(g, 0.0)
    autodiff(Reverse, Const(counted_index_sum), Active, Duplicated(x, g), Const(groups))
    return nothing
end

@testset "Forward over Reverse with a size hint for a counted index buffer" begin
    x = collect(0.1:0.1:0.9)
    v = ntuple(k -> cos.(k .* x), 4)
    # Grow past a remembered size, then use less than the previous call.
    for groups in ([[3, 5], [2, 3, 7]], [[3], Int[], [2, 3, 7], collect(1:9)], [[5, 5]])
        counts = zeros(Int, length(x))
        for ids in groups, i in ids
            counts[i] += 1
        end
        g = zero(x)
        h = ntuple(_ -> zero(x), 4)
        autodiff(Forward, Const(counted_index_gradient!), BatchDuplicated(g, h), BatchDuplicated(x, v), Const(groups))
        @test g ≈ 3 .* counts .* x .^ 2
        for k in 1:4
            @test h[k] ≈ 6 .* counts .* x .* v[k]
        end
    end
end
