using Enzyme, Test

# Every pass of these loops makes new arrays whose lengths come from the arrays
# of the pass before. The reverse pass makes the arrays again and holds those of
# one pass at a time, so it must not read a length of the previous pass from
# them. With bounds checks the lengths stay in memory (Pkg.test turns them on),
# and a wrong one made the reverse pass write past the end of an array.

function appended(a, b)
    n = length(a)
    out = Vector{Float64}(undef, n + 1)
    for i in 1:n
        @inbounds out[i] = a[i]
    end
    @inbounds out[n + 1] = b
    return out
end

# The vector keeps its length: the first entry leaves, a new one is appended.
function shifted(q, y)
    x = copy(q)
    for t in eachindex(y)
        x = appended(x[2:end], q[1] * y[t])
    end
    return sum(x)
end

# The vector grows by one entry in each pass.
function grown(q, y)
    x = copy(q)
    for t in eachindex(y)
        x = appended(x[1:end], x[end] * q[1] * y[t])
    end
    return sum(abs2, x)
end

# The vector gets shorter by one entry in each pass.
function shortened(q, y)
    x = copy(q)
    for t in eachindex(y)
        x = appended(x[3:end], x[1] * x[2] * y[t])
    end
    return sum(abs2, x)
end

# Leave freed objects of many sizes behind for the reverse pass to reuse.
function churn()
    for k in 0:48, _ in 1:50
        zeros(UInt8, 8k)
    end
    return GC.gc(false)
end

function forward_gradient(f, q, y)
    return map(eachindex(q)) do i
        dq = zero(q)
        dq[i] = 1
        only(autodiff(Forward, Const(f), Duplicated(q, dq), Const(y)))
    end
end

@testset "Lengths carried from one pass of a loop to the next: $f" for f in (shifted, grown, shortened)
    for n in 6:7, steps in 0:4
        q = [0.7, 0.2, -0.1, 0.4, 1.3, -0.6, 0.9][1:n]
        y = [0.5, 0.3, -0.8, 1.1][1:steps]
        original = copy(q)
        expected = forward_gradient(f, q, y)
        for _ in 1:5
            dq = zero(q)
            _, value = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(q, dq), Const(y))
            @test value ≈ f(q, y)
            @test dq ≈ expected
            @test q == original
            churn()
        end

        forward, reverse = autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(f)}, Active,
            Duplicated{Vector{Float64}}, Const{Vector{Float64}},
        )
        dq = zero(q)
        tape, value, _ = forward(Const(f), Duplicated(q, dq), Const(y))
        churn()
        reverse(Const(f), Duplicated(q, dq), Const(y), 1.0, tape)
        @test value ≈ f(q, y)
        @test dq ≈ expected
        @test q == original
    end
end

@testset "The reported gradient" begin
    q = [0.7, 0.2, -0.1]
    for _ in 1:20
        dq = zero(q)
        autodiff(Reverse, Const(shifted), Active, Duplicated(q, dq), Const([0.5, 0.3]))
        @test dq ≈ [0.8, 0.0, 1.0]
        churn()
    end
end
