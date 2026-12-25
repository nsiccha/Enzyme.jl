using Enzyme, Test

# `stack` of an array and a number keeps both in one variable: a pointer to the object, and a byte
# with the index of its type. The branches that test the byte read the object as an array or as a
# number, and Enzyme found both layouts in it and raised `IllegalTypeAnalysisException`.

sub_first(x) = sum(abs2, stack((fill(x[1]), x[2])))
sub_second(x) = sum(abs2, stack((x[1], fill(x[2]))))
sub_dims(x) = sum(abs2, stack((fill(x[1]), x[2]); dims = 1))
sub_three(x) = (s = stack((fill(x[1]), x[2], fill(x[1] * x[2]))); s[1] * s[2] + s[3]^2)

# The same with the loop in the program, for a vector and with a write after the reads.
function sub_loop!(out, items)
    next = iterate(items)
    i = 0
    while next !== nothing
        item, state = next
        i += 1
        out[i] = item isa Float64 ? 2item : item[1]
        next = iterate(items, state)
    end
    return out
end
function sub_mixed(x)
    out = zeros(eltype(x), 3)
    sub_loop!(out, (x, x[2], [x[1] * x[2]]))
    return out[1] * out[2] + out[3]
end

sub_forward(f, x, k) = only(autodiff(Forward, Const(f), Duplicated(copy(x), Float64.(eachindex(x) .== k))))
function sub_reverse(f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(x), dx))
    return dx
end

@testset "A variable that holds an array or a number" begin
    x = [1.5, 2.5]
    a, b = x
    wants = (
        (sub_first, 2x), (sub_second, 2x), (sub_dims, 2x),
        (sub_three, [b + 2a * b^2, a + 2a^2 * b]),
        (sub_mixed, [2b + b, 2a + a]),
    )
    @testset "$f" for (f, want) in wants
        @test sub_reverse(f, x) ≈ want
        @test [sub_forward(f, x, k) for k in 1:2] ≈ want
        @test only(autodiff(Forward, Const(f), BatchDuplicated(copy(x), ([1.0, 0.0], [0.0, 1.0])))) |> collect ≈ want
    end
end
