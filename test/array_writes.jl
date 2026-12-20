using Enzyme, Random, Test
import LLVM

const AW = Enzyme.Compiler

# A read-only call alone cannot justify forwarding a tuple field. Check
# the stores directly, before Julia can optimize away the local slot.
@testset "Copies of array references" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        ptr = typed ? "$obj*" : "ptr"
        store = "store $obj %x, $ptr %slot"
        for (setup, ok) in (
                (store, true),
                ("$store\nstore $obj %y, $ptr %slot", false),
                ("$store\ncall void @escape($ptr %slot)", false),
                ("$store\n%prior = load $obj, $ptr %slot", false),
                ("br i1 %cond, label %set, label %join\nset: $store\nbr label %join\njoin:", false),
            )
            ir = """
            declare void @read($ptr nocapture readonly)
            declare void @escape($ptr)
            define void @copy($obj %x, $obj %y, i1 %cond) {
            entry:
                %slot = alloca $obj
                $setup
                call void @read($ptr %slot)
                ret void
            }
            """
            LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                f = mod.functions["copy"]
                slot = first(first(f.blocks).instructions)
                call = only(collect(mod.functions["read"].uses)).user
                LLVM.@dispose tree = LLVM.DomTree(f) begin
                    found = AW.array_slot_value(slot, 0, call, tree)
                    @test found == (ok ? f.parameters[1] : nothing)
                end
            end
        end
    end
end

function read_block!(work, values, axes_to_read)
    order, cols = axes_to_read
    @inbounds for j in cols, i in eachindex(order)
        work[i, j] = values[order[i], j]
    end
    return nothing
end

# Pass the index vector and a computed range together. The range is local
# even when the vector came from the caller's checked inputs.
@noinline function read_rows!(work, values, order)
    cols = axes(values, 2)
    size(work) == (length(order), length(cols)) || throw(DimensionMismatch())
    for i in order
        1 <= i <= size(values, 1) || throw(BoundsError(values, i))
    end
    read_block!(work, values, (order, cols))
    return nothing
end

@noinline function combine!(out, work, basis, weights)
    @inbounds for j in axes(out, 2)
        w = weights[j]
        for i in axes(out, 1)
            out[i, j] = basis[i, j] * (work[i, j] * w)
        end
    end
    return nothing
end

@noinline function add_rows!(sums, a)
    @inbounds for j in axes(a, 2), i in axes(a, 1)
        sums[i] += a[i, j]
    end
    return nothing
end

@noinline function sum_rows!(sums, a)
    fill!(sums, 0.0)
    add_rows!(sums, a)
    return nothing
end

function row_loss(values, weights, data, scratch)
    work, out, sums = scratch[1][], scratch[2][], scratch[3][]
    read_rows!(work, values, data.order)
    combine!(out, work, data.basis, weights)
    sum_rows!(sums, out)
    loss = 0.0
    @inbounds for r in sums
        loss += r * r
    end
    return loss
end

function check_row_loss()
    rng = Xoshiro(196)
    n, m, k = 2000, 64, 37
    a = randn(rng, n, m)
    idx = rand(rng, 1:k, n)
    v, w = randn(rng, k, m), randn(rng, m)
    work, out, sums = similar(a), similar(a), zeros(n)
    scratch = (Ref(work), Ref(out), Ref(sums))
    for alias in (:none, :basis, :indices, :work, :none)
        rand!(rng, idx, 1:k)
        randn!(rng, a)
        randn!(rng, v)
        randn!(rng, w)
        rows = vec(sum(a .* (v[idx, :] .* transpose(w)); dims = 2))
        dv, dw = zero(v), zero(w)
        for j in 1:m, i in 1:n
            dv[idx[i], j] += 2 * rows[i] * a[i, j] * w[j]
            dw[j] += 2 * rows[i] * a[i, j] * v[idx[i], j]
        end
        # Keep the annotation types fixed. The reduction can overwrite the
        # first column of the basis or the entire index vector. In-place
        # multiplication can also overwrite the work array independently.
        GC.@preserve a out begin
            scratch[1][] = alias == :work ? out : work
            scratch[3][] = alias == :basis ? unsafe_wrap(Vector{Float64}, pointer(a), n) : sums
            order = if alias == :indices
                copyto!(unsafe_wrap(Vector{Int}, Ptr{Int}(pointer(out)), n), idx)
            else
                idx
            end
            data = (basis = a, order = order)
            x, y = Duplicated(v, zero(v)), Duplicated(w, zero(w))
            cache = Duplicated(scratch, Enzyme.make_zero(scratch))
            _, loss = autodiff(ReverseWithPrimal, row_loss, Active, x, y, Const(data), cache)
            @test loss ≈ sum(abs2, rows)
            @test x.dval ≈ dv
            @test y.dval ≈ dw
            alias == :indices && @test order != idx
            alias == :basis && @test a[:, 1] ≈ rows
            if alias == :none && VERSION < v"1.11-" && Sys.WORD_SIZE == 64
                # Only the work array needs a matrix-sized tape. An unknown
                # write in the reduction costs another block for the basis.
                # Losing the vector's origin costs a block of input offsets.
                @test 0 < AW.tape_pool_stats().bytes < 2 * sizeof(a)
            end
        end
        AW.tape_pool_limit!(0)
        AW.tape_pool_limit!(64 << 20)
    end
    return nothing
end

@noinline clear_rows!(x) = fill!(x, 0.0)

@noinline function finish_rows!(work, other, scale)
    fill!(work, scale)
    clear_rows!(other)
    return nothing
end

function overwrite_loss(scale, x, work, other)
    result = 0.0
    @inbounds for i in eachindex(x)
        result += x[i] * scale
    end
    finish_rows!(work, other, scale)
    return result + sum(work)
end

@testset "Array writes through nested calls" begin
    old = AW.tape_pool_limit!(0)
    try
        AW.tape_pool_limit!(64 << 20)
        check_row_loss()
    finally
        AW.tape_pool_limit!(0)
        AW.tape_pool_limit!(old)
    end

    # Disjointness from the active input says nothing about two Const
    # arguments. The second destination of finish_rows! can overwrite x.
    for alias in (false, true, false)
        x = Float64[2, 3, 5]
        other = alias ? x : copy(x)
        work = zeros(3)
        args = (Active(4.0), Const(x), Duplicated(work, zero(work)), Const(other))
        grads, result = autodiff(ReverseWithPrimal, overwrite_loss, Active, args...)
        @test result == 52.0
        @test grads[1] == 13.0
        @test iszero(other)
        @test iszero(x) == alias
    end
end
