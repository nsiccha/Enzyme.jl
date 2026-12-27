using Enzyme, Test

function sum_squares(v)
    s = zero(eltype(v))
    for x in v
        s += x * x
    end
    return s
end

# Keep both call boundaries. In particular, appending a vector could work
# in a helper while losing earlier iterations when the caller owned the loop.
@noinline function grow_in_helper!(v, k, n, ::Val{op}) where {op}
    for i in 1:n
        if op === :tuple
            append!(v, (k * i, k))
        elseif op === :singleton
            append!(v, (k * i,))
        elseif op === :pair
            push!(v, k * i, k)
        elseif op === :vector
            append!(v, [k * i, k])
        elseif op === :generator
            append!(v, (k * j for j in (i, 1)))
        elseif op === :separate
            push!(v, k * i)
            push!(v, k)
        elseif op === :resize
            m = length(v)
            resize!(v, m + 2)
            v[m + 1] = k * i
            v[m + 2] = k
        elseif op === :pushfirst
            pushfirst!(v, k * i, k)
        elseif op === :prepend
            prepend!(v, (k * i, k))
        elseif op === :insert
            insert!(v, i, k * i)
            insert!(v, i + 1, k)
        elseif op === :insert_third
            insert!(v, 1 + div(length(v), 3), k * i)
            insert!(v, 1 + div(length(v), 3), k)
        elseif op === :literal
            append!(v, (k * i, k * (i + 1)))
        else
            error("Unknown operation")
        end
    end
    return sum_squares(v)
end

function grow(k::T, n, how::Val{op}) where {T, op}
    v = op === :literal ? T[1, 0, 0] : T[]
    if op === :local_vector
        for i in 1:n
            append!(v, [k * i, k])
        end
    elseif op === :hint_front || op === :hint_end
        sizehint!(v, 2n; first = op === :hint_front)
        for i in 1:n
            pushfirst!(v, k * i, k)
        end
    elseif op === :hint_prepend
        sizehint!(v, 2n; first = true)
        for i in 1:n
            prepend!(v, (k * i, k))
        end
    elseif op === :hint_insert
        sizehint!(v, 2n)
        for i in 1:n
            insert!(v, i, k * i)
            insert!(v, i + 1, k)
        end
    elseif op === :single_front
        for i in 1:n
            pushfirst!(v, k * i)
            pushfirst!(v, k)
        end
    elseif op === :local_tuple || op === :hint
        op === :hint && sizehint!(v, 2n)
        for i in 1:n
            append!(v, (k * i, k))
        end
    elseif op === :once || op === :undef
        v = op === :once ? resize!(v, 2n) : Vector{T}(undef, 2n)
        for i in 1:n
            v[2i - 1] = k * i
            v[2i] = k
        end
    elseif op === :kept
        v = [k, 2k, 3k]
        resize!(v, n + 3)
        for i in 1:n
            v[3 + i] = k
        end
    else
        return grow_in_helper!(v, k, n, how)
    end
    return sum_squares(v)
end

grow_from_input(x, n, how) = grow(x[1], n, how)

function append_each(x)
    v = eltype(x)[]
    for xi in x
        append!(v, (xi, one(xi)))
    end
    return sum_squares(v)
end

# These objectives are quadratic. A large, exactly representable step
# keeps the centered difference accurate even in Float32.
@testset "Reverse through vector growth, $T" for T in (Float64, Float32)
    h = T(0.125)
    k = T(0.7)
    # Before Julia 1.11 front and middle growth call separate C runtime
    # functions. The MemoryRef rules only apply to Julia's implementations.
    shifted = VERSION >= v"1.11-" ? (
            :pushfirst, :prepend, :insert, :insert_third, :hint_front,
            :hint_end, :hint_prepend, :hint_insert, :single_front,
        ) : ()
    @testset "$op" for op in (
            :tuple, :singleton, :pair, :vector, :generator, :separate, :resize,
            :literal, :local_vector, :local_tuple, :hint, :once, :undef, :kept, shifted...,
        )
        how = Val(op)
        for n in (1, 2, 5, 15, 16, 20)
            expected = (grow(k + h, n, how) - grow(k - h, n, how)) / (2h)
            if op === :literal
                @test expected ≈ 2k * (sum(abs2, 1:n) + sum(abs2, 2:(n + 1)))
            end
            g = autodiff(Reverse, grow, Active, Active(k), Const(n), Const(how))[1][1]
            @test g ≈ expected
            dx1, dx2 = T[1], T[-3]
            autodiff(Reverse, grow_from_input, Active, BatchDuplicated(T[k], (dx1, dx2)), Const(n), Const(how))
            @test only(dx1) ≈ 1 + expected
            @test only(dx2) ≈ -3 + expected
        end
    end

    x = T[0.5, 1.5, 2.5, 3.5, 4.5]
    expected = similar(x)
    for i in eachindex(x)
        lo, hi = copy(x), copy(x)
        lo[i] -= h
        hi[i] += h
        expected[i] = (append_each(hi) - append_each(lo)) / (2h)
    end
    dx = zero(x)
    autodiff(Reverse, append_each, Active, Duplicated(x, dx))
    @test dx ≈ expected
    dx1, dx2 = zero(x), zero(x)
    autodiff(Reverse, append_each, Active, BatchDuplicated(x, (dx1, dx2)))
    @test dx1 ≈ expected
    @test dx2 ≈ expected
end

@static if VERSION >= v"1.11-"
    function insert_and_sum!(v, k, ::Val{op}) where {op}
        if op === :push
            push!(v, k)
        elseif op === :front
            pushfirst!(v, k)
        else
            insert!(v, op, k)
        end
        return sum_squares(v)
    end

    # Start at either end of a larger Memory. Growth can shift elements
    # through overlapping ranges, or move them without allocating.
    function at_offset(values, offset)
        mem = zeros(eltype(values), 32).ref.mem
        v = Base.wrap(Array, Base.memoryref(mem, offset), length(values))
        return copyto!(v, values)
    end

    @testset "Insertion restores the caller's seeded shadow" begin
        for (op, offset) in ((:push, 27), (:front, 1), (:front, 7), (2, 7), (5, 1), (3, 27))
            values = collect(1.0:6.0)
            seeds = collect(11.0:16.0)
            x, dx = at_offset(values, offset), at_offset(seeds, offset)
            before = dx.ref
            g = autodiff(Reverse, insert_and_sum!, Active, Duplicated(x, dx), Active(4.0), Const(Val(op)))
            @test g[1][2] ≈ 8.0
            @test dx.ref === before
            @test dx ≈ seeds .+ 2 .* values
            @test length(x) == 7
        end
    end
end
