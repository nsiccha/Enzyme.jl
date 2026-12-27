using Enzyme, Test

# After a push! changes v.ref, the next iteration must read the new Memory.
# With plain adds, GVN reused the primal's original Memory across the loop.
@noinline function append_and_sum!(v, k, n)
    for i in 1:n
        push!(v, k * i)
    end
    s = zero(k)
    for x in v
        s += x * x
    end
    return s
end
used_once(k, n) = append_and_sum!([one(k), zero(k), zero(k)], k, n)
derivative(k, n) = autodiff(Reverse, used_once, Active, Active(k), Const(n))[1][1]

@testset "Reverse reloads vector storage after push!, $T" for T in (Float64, Float32)
    k = T(0.7)
    for n in (1, 2, 20)
        @test derivative(k, n) ≈ 2k * sum(abs2, 1:n)
    end

    # Julia 1.12 threw on the second push!. On 1.13 the gradient was right
    # at 20, but growing the storage every time used tens of MiB. Fail before
    # trying 50 in that case, since that could exhaust the worker's memory.
    bytes = @allocated derivative(k, 20)
    @test bytes < 1024^2
    if bytes < 1024^2
        @test derivative(k, 50) ≈ 2k * sum(abs2, 1:50)
    end
end

@noinline function append_pairs!(v, k, n)
    for i in 1:n
        append!(v, (k * i, k * (i + 1)))
    end
    s = zero(k)
    for x in v
        s += x * x
    end
    return s
end

pairs_from_literal(k, n) = append_pairs!([one(k), zero(k), zero(k)], k, n)

@testset "Reverse keeps contributions from before the last append!" begin
    k = 0.7
    for n in (15, 16, 20)
        g = autodiff(Reverse, pairs_from_literal, Active, Active(k), Const(n))[1][1]
        @test g ≈ 2k * (sum(abs2, 1:n) + sum(abs2, 2:(n + 1)))
    end
end
