using Enzyme, Test

# Reverse through a recursive quicksort shaped like std::sort's: a median of three moved
# to the front, an unguarded Hoare partition whose two scans run until they meet a
# sentinel, and recursion on the right part inside a loop over the left part. The first
# argument of each recursive call is where the last left scan stopped, so the reverse
# rebuilds it from the scan's trip count at the partition's last round. Both loops' trip
# counts are only known at their exits; libEnzyme read the scan's at the round the
# partition's reverse counter held, which is not set before that loop's reverse runs.
# That crashed, or gave wrong gradients, from the first size that recurses. Sorting
# indices by keys it only compares leaves the partition wholly inactive; libEnzyme then
# read the scan's trip count at the partition's first round, and the reverse crashed
# once a call ran four rounds of its outer loop (n = 1003 here).

# The elements compared: the vector's own values, or the keys its integers index.
@inline less(v::Vector{Float64}, ::Nothing, i, j) = @inbounds v[i] < v[j]
@inline less(p::Vector{Int}, keys, i, j) = @inbounds keys[p[i]] < keys[p[j]]

@inline function swap!(v, i, j)
    @inbounds v[i], v[j] = v[j], v[i]
    return nothing
end

@inline function median_to_first!(v, keys, r, a, b, c)
    if less(v, keys, a, b)
        if less(v, keys, b, c)
            swap!(v, r, b)
        elseif less(v, keys, a, c)
            swap!(v, r, c)
        else
            swap!(v, r, a)
        end
    elseif less(v, keys, a, c)
        swap!(v, r, a)
    elseif less(v, keys, b, c)
        swap!(v, r, c)
    else
        swap!(v, r, b)
    end
    return nothing
end

@inline function partition!(v, keys, first, last, pivot)
    while true
        while less(v, keys, first, pivot)
            first += 1
        end
        last -= 1
        while less(v, keys, pivot, last)
            last -= 1
        end
        first < last || break
        swap!(v, first, last)
        first += 1
    end
    return first
end

# Partitions v[first:last-1] down to runs of at most 16 elements, as std::sort does
# before its final insertion sort.
function quicksort!(v, keys, first, last, depth)
    while last - first > 16
        depth == 0 && return nothing
        depth -= 1
        mid = first + (last - first) ÷ 2
        median_to_first!(v, keys, first, first + 1, mid, last - 1)
        cut = partition!(v, keys, first + 1, last, first)
        quicksort!(v, keys, cut, last, depth)
        last = cut
    end
    return nothing
end

weight(i) = Float64(i % 7 + 1)

# The doubles themselves, sorted in place, each weighted by where it ends up.
function sorted_values_loss(x)
    quicksort!(x, nothing, 1, length(x) + 1, 64)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += weight(i) * x[i]
    end
    return s
end

# Indices sorted by active keys, then the keys read through them.
function sorted_indices_loss(x)
    p = collect(1:length(x))
    quicksort!(p, x, 1, length(p) + 1, 64)
    s = 0.0
    @inbounds for j in eachindex(p)
        s += weight(j) * x[p[j]]
    end
    return s
end

scrambled(n) = [Float64((i * 7919) % n) for i in 0:(n - 1)]

@testset "Reverse through a recursive quicksort" begin
    @testset "sorting the active values, n = $n" for n in (7, 17, 200, 1003)
        x0 = scrambled(n)
        x = copy(x0)
        dx = zero(x)
        autodiff(Reverse, sorted_values_loss, Active, Duplicated(x, dx))
        @test sort(x) == sort(x0)
        # The values are 0:n-1, so value v ends at position[v + 1].
        position = zeros(Int, n)
        for (i, v) in enumerate(x)
            position[Int(v) + 1] = i
        end
        @test dx == [weight(position[Int(v) + 1]) for v in x0]
    end
    @testset "sorting indices by active keys, n = $n" for n in (7, 17, 200, 1003)
        x0 = scrambled(n)
        x = copy(x0)
        dx = zero(x)
        p = collect(1:n)
        quicksort!(p, x0, 1, n + 1, 64)
        autodiff(Reverse, sorted_indices_loss, Active, Duplicated(x, dx))
        @test x == x0
        expected = zeros(n)
        for (j, k) in enumerate(p)
            expected[k] = weight(j)
        end
        @test dx == expected
        @test sorted_indices_loss(copy(x0)) == sum(weight(j) * x0[k] for (j, k) in enumerate(p))
    end
end
