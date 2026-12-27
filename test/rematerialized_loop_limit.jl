using Enzyme, LinearAlgebra, Test

# A record that lives for one iteration of an outer loop, such as the view of a
# column and its size, is rebuilt by the reverse pass instead of being stored. A
# value read from it holds only within that iteration. libEnzyme used to read the
# length of an inner loop from such a stack slot before the outer loop, where no
# iteration had written it, and sized the inner loop's cache from what the stack
# held. The forward pass then wrote past the end of that cache.
#
# Registered Enzyme.jl 0.13.233 with stock `Enzyme_jll` 0.0.320 on Julia 1.12.7
# gave the largest entry's derivative to another row in every column but the
# first, without an error, and crashed Julia under `--check-bounds=yes` (Enzyme
# snag `registered-enzym-b182d925`). The dot product or the maximum alone was
# right. The repair is `rematerialized_loop_limit`: without it this file gives
# wrong derivatives or ends in a segmentation fault on Julia 1.12.

function dot_and_maximum(A, a)
    s = 0.0
    for j in axes(A, 2)
        c = view(A, :, j)
        s += dot(c, a) + maximum(c)
    end
    return s
end

# How a broadcast over the columns reads them. The second call used to crash.
function dot_and_maximum_eachcol(A, a)
    columns = eachcol(A)
    s = 0.0
    for j in 1:length(columns)
        c = Base.Broadcast._broadcast_getindex(columns, CartesianIndex(j))
        s += dot(c, a) + maximum(c)
    end
    return s
end

@testset "Largest entry of each column beside a dot product: $f" for f in (dot_and_maximum, dot_and_maximum_eachcol)
    # Whole numbers, so every derivative is exact. `maximum` treats an empty, a
    # one-element, a short and a long column differently. No column has a tie, and
    # the largest entry moves between columns.
    for (m, n) in ((5, 4), (5, 3), (4, 60), (1, 3), (2, 1), (5, 1), (16, 5), (70, 3))
        A = [Float64(mod(11i + 3j, m)) for i in 1:m, j in 1:n]
        # A `Vector`, not a range: with a range this passes without the repair.
        a = [10.0i for i in 1:m]
        expected = [a[i] + (i == argmax(view(A, :, j))) for i in 1:m, j in 1:n]
        for _ in 1:2
            dA = zero(A)
            autodiff(Reverse, Const(f), Active, Duplicated(A, dA), Const(a))
            @test dA == expected
        end
    end
end
