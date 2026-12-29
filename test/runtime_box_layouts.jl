using Enzyme, Test

# If the input type is unknown, reduce_first can return a widened integer
# or the original object. Reading the latter as a float must not change
# the layout of an integer box on a different branch.
hidden_square(x, i) = Base.inferencebarrier(x[i] * x[i])

function first_after_add(x)
    value = Base.add_sum(hidden_square(x, 1), hidden_square(x, 2))
    return Base.reduce_first(Base.add_sum, value)::Float64
end

function first_from_array(x)
    a = Any[x[1] * x[1]]
    return Base.reduce_first(Base.add_sum, a[1])::Float64
end

sum_of_squares(x) = sum(Any[hidden_square(x, i) for i in eachindex(x)])::Float64

@testset "Integer widening and boxed floating-point values" begin
    for (f, n) in (
            (first_after_add, 2),
            (first_from_array, 1),
            (sum_of_squares, 1),
            (sum_of_squares, 3),
            (sum_of_squares, 40),
        )
        x = sin.(1:n)
        original = copy(x)
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
        @test dx ≈ 2 .* original
        @test x == original
        @test f(x) ≈ sum(abs2, original)
    end
end
