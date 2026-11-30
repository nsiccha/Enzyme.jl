using Enzyme, Test

# Loops in which a later iteration overwrites an array element that an earlier
# iteration read.
#
# Where nothing overwrites what a load read, the reverse pass reads the array
# again instead of keeping the value. To decide that, libEnzyme asks whether a
# later write can reach the memory the load read. It asked alias analysis about
# the two addresses as a single iteration computes them. `a[i]` and `a[i - 1]`
# never overlap within one iteration, so the answer was "no", although the
# store of iteration `i + 1` overwrites exactly what iteration `i` loaded. The
# reverse pass then found the overwritten values: `shifted!` below returned a
# zero derivative for every element but the last, without an error.
#
# With the repair `cross_iteration_overwrites` (upstream's pull request
# EnzymeAD/Enzyme#3589) libEnzyme asks about the whole array whenever both
# addresses depend on a value that changes from one iteration to the next, and
# compares the two address sequences across iterations.

# Each iteration reads an element and then clears the one before it, which the
# previous iteration read.
function shifted!(a::Vector{Float64}, q::Float64)
    s = 0.0
    for i in 2:length(a)
        x = a[i]
        s += x * x * q
        a[i - 1] = 0.0
    end
    return s
end

# The same without bounds checks.
function shifted_inbounds!(a::Vector{Float64}, q::Float64)
    s = 0.0
    @inbounds for i in 2:length(a)
        x = a[i]
        s += x * x * q
        a[i - 1] = 0.0
    end
    return s
end

# A block of `width` elements is replaced by the squares of the block after
# it, block by block, so each outer iteration overwrites what the one before
# it read.
function squares_ahead!(a::Vector{Float64}, width::Int, blocks::Int)
    for i in 0:(blocks - 1), j in 1:width
        v = a[(i + 1) * width + j]
        a[i * width + j] = v * v
    end
    return sum(a)
end

# The mirror image: each iteration reads the element the previous one wrote,
# and nothing overwrites what was read.
function running_kept!(a::Vector{Float64}, q::Float64)
    s = 0.0
    for i in 2:length(a)
        a[i] = a[i - 1] * q
        s += a[i] * a[i]
    end
    return s
end

@testset "A later iteration overwrites what an earlier one read" begin
    @testset "$(nameof(f))" for f in (shifted!, shifted_inbounds!)
        for n in 1:7, q in (0.8, -1.25)
            a0 = [0.5 + 0.25 * i * (-1)^i for i in 1:n]
            a = copy(a0)
            da = zero(a)
            (_, dq), value = autodiff(ReverseWithPrimal, f, Active, Duplicated(a, da), Active(q))
            @test value ≈ q * sum(abs2, a0[2:end]; init = 0.0) rtol = 1.0e-12
            @test dq ≈ sum(abs2, a0[2:end]; init = 0.0) rtol = 1.0e-12 atol = 1.0e-14
            @test da ≈ [i == 1 ? 0.0 : 2 * a0[i] * q for i in 1:n] rtol = 1.0e-12 atol = 1.0e-14
            b = copy(a0)
            @test autodiff(Forward, f, Duplicated(b, zero(b)), Duplicated(q, 1.0))[1] ≈
                sum(abs2, a0[2:end]; init = 0.0) rtol = 1.0e-12 atol = 1.0e-14
        end
    end
    @testset "squares_ahead!" begin
        for width in 1:4, blocks in 0:3
            n = (blocks + 1) * width
            a0 = collect(1.0:n)
            a = copy(a0)
            da = zero(a)
            _, value = autodiff(ReverseWithPrimal, squares_ahead!, Active, Duplicated(a, da), Const(width), Const(blocks))
            # Every block but the first is squared into the block before it; the last one also stays.
            @test value ≈ sum(abs2, a0[(width + 1):end]; init = 0.0) + sum(a0[(blocks * width + 1):end]) rtol = 1.0e-12
            expected = [i <= width && blocks > 0 ? 0.0 : 2 * a0[i] for i in 1:n]
            expected[(blocks * width + 1):end] .= blocks > 0 ? 2 .* a0[(blocks * width + 1):end] .+ 1 : 1.0
            @test da ≈ expected rtol = 1.0e-12 atol = 1.0e-14
        end
    end
end

@testset "A recurrence whose array stays" begin
    for n in 1:7, q in (0.8, -1.25)
        a = zeros(n)
        a[1] = 1.5
        da = zero(a)
        dq = autodiff(Reverse, running_kept!, Active, Duplicated(a, da), Active(q))[1][2]
        @test dq ≈ sum(2 * 1.5^2 * (i - 1) * q^(2 * i - 3) for i in 2:n; init = 0.0) rtol = 1.0e-12 atol = 1.0e-14
        @test da[1] ≈ sum(2 * 1.5 * q^(2 * i - 2) for i in 2:n; init = 0.0) rtol = 1.0e-12 atol = 1.0e-14
    end
end
