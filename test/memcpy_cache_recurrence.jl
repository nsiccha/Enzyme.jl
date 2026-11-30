using Enzyme, Test

# A loop that fills an array from its own earlier elements, `a[i] = a[i - 1] * q`.
#
# When the reverse pass needs the value of a load whose address advances by the
# load's size each iteration, libEnzyme can cache all of them at once: one
# `memcpy` ahead of the loop copies the whole range the loop will read. That copy
# holds the array as it was before the loop, so it is only right when no
# iteration writes what a later iteration reads.
#
# libEnzyme checked that by asking whether the loop's writes can reach the
# load's own address, and two addresses are compared as one iteration computes
# them. `a[i]` and `a[i - 1]` never overlap within an iteration, so a recurrence
# passed the check, although the element one iteration stores is the element the
# next one loads. The reverse pass then read the array as it was before the
# loop, and every derivative term that passed through a value the loop had
# computed was lost, without an error: on Julia 1.10 `running!` and `seeded!`
# below returned 3.6 for a derivative of 12.63168.
#
# It takes an array that is overwritten or freed before the reverse pass, so
# that the loaded values have to be cached, and a load that is still in the loop
# when Enzyme runs: where LLVM can, it carries the previous element in a
# register instead.
#
# With the repair `memcpy_cache_recurrence` the check covers every iteration:
# it asks about the whole array the load reads from. A loop that writes another
# array, or another type, keeps the single copy.

# While `i <= seeds` an element is its predecessor times `q`, afterwards zero.
# The store to `a[1]` at the end overwrites what the loop read first.
function seeded!(a::Vector{Float64}, seeds::Int, q::Float64)
    s = 0.0
    @inbounds for i in 2:length(a)
        v = 0.0
        if i <= seeds
            v = a[i - 1] * q
        end
        a[i] = v
        s += v * v
    end
    @inbounds a[1] = 1.0
    return s
end

# The same recurrence with bounds checks.
function seeded_checked!(a::Vector{Float64}, seeds::Int, q::Float64)
    s = 0.0
    for i in 2:length(a)
        v = 0.0
        if i <= seeds
            v = a[i - 1] * q
        end
        a[i] = v
        s += v * v
    end
    a[1] = 1.0
    return s
end

# Every element up to `seeds` is its predecessor times `q`, with bounds checks.
function running!(a::Vector{Float64}, seeds::Int, q::Float64)
    s = 0.0
    for i in 2:min(length(a), seeds)
        a[i] = a[i - 1] * q
        s += a[i] * a[i]
    end
    a[1] = 1.0
    return s
end

# The same without bounds checks.
function running_inbounds!(a::Vector{Float64}, seeds::Int, q::Float64)
    s = 0.0
    @inbounds for i in 2:min(length(a), seeds)
        a[i] = a[i - 1] * q
        s += a[i] * a[i]
    end
    @inbounds a[1] = 1.0
    return s
end

# The recurrence runs on a buffer a helper makes, and its values are copied out.
@noinline zeroed(n) = zeros(n)
@noinline function seeded_buffer!(result::Vector{Float64}, a::Vector{Float64}, seeds::Int, q::Float64)
    out = zeroed(length(a))
    out[1] = a[1]
    for i in 2:length(a)
        if i <= seeds
            out[i] = out[i - 1] * q
        else
            out[i] = 0.0
        end
    end
    for i in eachindex(out)
        result[i] = out[i]
    end
    return nothing
end
function seeded_buffer(a::Vector{Float64}, seeds::Int, q::Float64)
    result = zeros(length(a))
    seeded_buffer!(result, a, seeds, q)
    s = 0.0
    for i in 2:length(a)
        s += result[i] * result[i]
    end
    return s
end

# sum over i in 2:min(n, seeds) of (a1 * q^(i - 1))^2
recurrence_value(a1, n, seeds, q) = sum((a1 * q^(i - 1))^2 for i in 2:min(n, seeds); init = 0.0)
recurrence_dq(a1, n, seeds, q) = sum(2 * a1^2 * (i - 1) * q^(2 * i - 3) for i in 2:min(n, seeds); init = 0.0)
recurrence_da1(a1, n, seeds, q) = sum(2 * a1 * q^(2 * i - 2) for i in 2:min(n, seeds); init = 0.0)

# A loop that reads one array and writes integers through another argument,
# which the compiler cannot tell from the first by its address. The integers
# cannot be the doubles the load reads, in any iteration, so this loop keeps
# its single copy (libEnzyme's own test checks that it does).
function reads_while_counting!(a::Vector{Float64}, counts::Vector{Int}, q::Float64)
    s = 0.0
    @inbounds for i in eachindex(a)
        counts[i] = i
        s += a[i] * a[i] * q
    end
    @inbounds a[1] = 1.0
    return s
end

@testset "A recurrence over an array caches what each iteration reads" begin
    @testset "$(nameof(f))" for f in (seeded!, seeded_checked!, running!, running_inbounds!, seeded_buffer)
        for n in 1:7, seeds in 0:8, q in (0.8, -1.25)
            a1 = 1.5
            a = zeros(n)
            a[1] = a1
            da = zero(a)
            (_, _, dq), value = autodiff(ReverseWithPrimal, f, Active, Duplicated(a, da), Const(seeds), Active(q))
            @test value ≈ recurrence_value(a1, n, seeds, q) rtol = 1.0e-12
            @test dq ≈ recurrence_dq(a1, n, seeds, q) rtol = 1.0e-12 atol = 1.0e-14
            @test da[1] ≈ recurrence_da1(a1, n, seeds, q) rtol = 1.0e-12 atol = 1.0e-14
            @test all(iszero, da[2:end])
            b = zeros(n)
            b[1] = a1
            @test autodiff(Forward, f, Duplicated(b, zero(b)), Const(seeds), Duplicated(q, 1.0))[1] ≈
                recurrence_dq(a1, n, seeds, q) rtol = 1.0e-12 atol = 1.0e-14
        end
    end
end

@testset "A loop that writes another type" begin
    a = [0.5, -1.5, 2.0, 0.25]
    da = zero(a)
    q = 0.75
    dq = autodiff(Reverse, reads_while_counting!, Active, Duplicated(copy(a), da), Const(zeros(Int, 4)), Active(q))[1][3]
    @test dq ≈ sum(abs2, a) rtol = 1.0e-12
    @test da ≈ 2 .* a .* q rtol = 1.0e-12
end
