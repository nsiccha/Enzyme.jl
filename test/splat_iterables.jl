using Enzyme, Test

# A splat `f(x...)` whose arguments' lengths inference does not know runs as
# `Core._apply_iterate`, which Enzyme differentiates at run time element by element.
# Its rules read the `i`th value of a splatted argument as `x[i]`. A generator, or any
# other iterable without that index, raised `MethodError: no method matching getindex`,
# and a generator whose closure captures only arrays was differentiated through its
# shadow generator: the shadow of each element was a fresh array the gradient was
# accumulated into and then lost, so Reverse returned zero without an error. Such an
# argument is now collected by a differentiated call first.

const SPLAT_K = 3
const SPLAT_X = [1.0, 2.0, 3.0]
const SPLAT_V = [0.3, 0.5, 0.7]

# A generator of arrays from a closure that captures an array (the shadow generator
# case), and the reporter's shape: two generators from closures that capture a float
# and an array, splatted into `hcat`.
splat_hcat_scaled(x, k) = sum(hcat((x .* j for j in 1:k)...))
function splat_hcat_harmonics(w, x, k)
    B = hcat((cos.((w * j) .* x) for j in 1:k)..., (sin.((w * j) .* x) for j in 1:k)...)
    return sum(abs2, B .+ 0.5)
end
# d/dw and d/dx of `splat_hcat_harmonics`: each term contributes j*x*(cos - sin) at w*j*x.
function harmonics_gradient(w, x, k)
    dw = 0.0
    dx = zero(x)
    for j in 1:k, i in eachindex(x)
        t = w * j * x[i]
        dw += j * x[i] * (cos(t) - sin(t))
        dx[i] += w * j * (cos(t) - sin(t))
    end
    return dw, dx
end

# A generator whose closure captures only a float: the generator itself is active.
splat_scaled_sum(w, k) = +((w * j for j in 1:k)..., 0.0)

# A generator splatted beside an array and a tuple in one call.
splat_beside(x, k) = sum(abs2, vcat(x, (x .* j for j in 1:k)..., (x[1], 2.0)...))
beside_gradient(x, k) = 2 .* x .* (1 + sum(abs2, 1:k)) .+ [2x[1], 0.0, 0.0]

# A tuple made from a generator, then used, and the arrays it holds changed after the
# splat that made them.
function splat_tuple_product(x, k)
    t = tuple((x[1] * j for j in 1:k)...)
    return sum(t) * x[2]
end
function splat_changed_after(x)
    t = tuple((x .* j for j in 1:2)...)
    t[1] .*= 2
    return sum(t[1]) + sum(t[2])
end

# Other iterables: lazy maps, zips, filters, a number and a string.
splat_lazy(x, k) = +(Iterators.map(abs2, x)..., 0.0) + *((a * b for (a, b) in zip(x, 1:k))...)
lazy_gradient(x) = 2 .* x .+ 6 .* [x[2] * x[3], x[1] * x[3], x[1] * x[2]]
splat_filtered(x) = +(Iterators.filter(>(1.5), x)..., 0.0)
splat_number_string(w) = +(w..., 1.0) * length(string("ab"...))

# A generator that captures nothing makes constant data, which the splat reads as `Const`.
splat_constant_generator(x, k) = sum(abs2, hcat(x, (ones(3) .* j for j in 1:k)...))

# Numbers splatted where inference does not know their type, so the splat runs.
splat_dynamic_number(w) = (+(Base.inferencebarrier(w)..., Base.inferencebarrier(2.0)...))::Float64

# A generator of tuples that mix an active float and an integer.
splat_tuples(x, k) = sum(first, vcat(((x[j], j) for j in 1:k)...))

# The reporter's kernel: the basis is data (an empty array), and only the scale after
# it is differentiated.
function splat_data_basis(a, w0, k)
    xs = zeros(0)
    B = hcat((cos.((w0 * j) .* xs) for j in 1:k)..., (sin.((w0 * j) .* xs) for j in 1:k)...)
    return a * (size(B, 2) + 1.0)
end

# A generator of `Float64` and `Float32` values. Enzyme cannot differentiate iterating
# it, splatted or not (`sum(collect(...))` raises IllegalTypeAnalysisException too). The
# splat must not abort the process, which collecting it into a widened array did.
splat_mixed_types(w, k) = +((isodd(j) ? w * j : Float32(w) * j for j in 1:k)...)

@testset "Splatted generators and other iterables" begin
    x, k, v = SPLAT_X, SPLAT_K, SPLAT_V
    triangle = k * (k + 1) / 2

    @testset "Generator of arrays whose closure captures an array" begin
        dx = zero(x)
        autodiff(Reverse, splat_hcat_scaled, Active, Duplicated(x, dx), Const(k))
        @test dx ≈ fill(triangle, 3)
        @test autodiff(Forward, splat_hcat_scaled, Duplicated(x, [1.0, 0.0, 0.0]), Const(k))[1] ≈ triangle
        dx1, dx2 = zero(x), zero(x)
        autodiff(Reverse, splat_hcat_scaled, Active, BatchDuplicated(x, (dx1, dx2)), Const(k))
        @test dx1 ≈ fill(triangle, 3)
        @test dx2 ≈ fill(triangle, 3)
    end

    @testset "Two generators whose closures capture a float and an array" begin
        w = 0.7
        dw, dx_want = harmonics_gradient(w, x, k)
        dx = zero(x)
        r = autodiff(Reverse, splat_hcat_harmonics, Active, Active(w), Duplicated(x, dx), Const(k))
        @test r[1][1] ≈ dw
        @test dx ≈ dx_want
        @test autodiff(Forward, splat_hcat_harmonics, Duplicated(w, 1.0), Const(x), Const(k))[1] ≈ dw
        @test autodiff(Forward, splat_hcat_harmonics, Const(w), Duplicated(x, v), Const(k))[1] ≈ sum(dx_want .* v)
        r = autodiff(Forward, splat_hcat_harmonics, BatchDuplicated(w, (1.0, 2.0)), Const(x), Const(k))
        @test r[1][1] ≈ dw
        @test r[1][2] ≈ 2dw
        dx1, dx2 = zero(x), zero(x)
        autodiff(Reverse, splat_hcat_harmonics, Active, Const(w), BatchDuplicated(x, (dx1, dx2)), Const(k))
        @test dx1 ≈ dx_want
        @test dx2 ≈ dx_want
        dx = zero(x)
        r = autodiff(
            set_runtime_activity(Reverse), splat_hcat_harmonics, Active, Active(w), Duplicated(x, dx), Const(k),
        )
        @test r[1][1] ≈ dw
        @test dx ≈ dx_want
    end

    @testset "Generator whose closure captures only a float" begin
        @test autodiff(Reverse, splat_scaled_sum, Active, Active(0.7), Const(k))[1][1] ≈ triangle
        @test autodiff(Forward, splat_scaled_sum, Duplicated(0.7, 1.0), Const(k))[1] ≈ triangle
    end

    @testset "Generator beside an array and a tuple" begin
        dx = zero(x)
        autodiff(Reverse, splat_beside, Active, Duplicated(x, dx), Const(k))
        @test dx ≈ beside_gradient(x, k)
        @test autodiff(Forward, splat_beside, Duplicated(x, v), Const(k))[1] ≈ sum(beside_gradient(x, k) .* v)
    end

    @testset "Tuples made from a generator" begin
        dx = zero(x)
        autodiff(Reverse, splat_tuple_product, Active, Duplicated(x, dx), Const(k))
        @test dx ≈ [x[2] * triangle, x[1] * triangle, 0.0]
        dx = zero(x)
        autodiff(Reverse, splat_changed_after, Active, Duplicated(x, dx))
        @test dx ≈ fill(4.0, 3)
        @test autodiff(Forward, splat_changed_after, Duplicated(x, v))[1] ≈ 4 * sum(v)
    end

    @testset "Lazy maps, zips, filters, numbers and strings" begin
        dx = zero(x)
        autodiff(Reverse, splat_lazy, Active, Duplicated(x, dx), Const(k))
        @test dx ≈ lazy_gradient(x)
        @test autodiff(Forward, splat_lazy, Duplicated(x, v), Const(k))[1] ≈ sum(lazy_gradient(x) .* v)
        dx = zero(x)
        autodiff(Reverse, splat_filtered, Active, Duplicated(x, dx))
        @test dx == [0.0, 1.0, 1.0]
        @test autodiff(Reverse, splat_number_string, Active, Active(0.7))[1][1] ≈ 2.0
        @test autodiff(Forward, splat_number_string, Duplicated(0.7, 1.0))[1] ≈ 2.0
    end

    @testset "Generator of constant data" begin
        dx = zero(x)
        autodiff(Reverse, splat_constant_generator, Active, Duplicated(x, dx), Const(k))
        @test dx ≈ 2 .* x
        @test autodiff(Forward, splat_constant_generator, Duplicated(x, v), Const(k))[1] ≈ 2 * sum(x .* v)
    end

    @testset "Numbers splatted at run time" begin
        @test autodiff(Reverse, splat_dynamic_number, Active, Active(0.7))[1][1] ≈ 1.0
        @test autodiff(Forward, splat_dynamic_number, Duplicated(0.7, 1.0))[1] ≈ 1.0
    end

    @testset "Generator of tuples with an active float and an integer" begin
        dx = zero(x)
        autodiff(Reverse, splat_tuples, Active, Duplicated(x, dx), Const(k))
        @test dx == ones(3)
        @test autodiff(Forward, splat_tuples, Duplicated(x, v), Const(k))[1] ≈ sum(v)
    end

    @testset "A basis of data before a differentiated scale" begin
        r = autodiff(Reverse, splat_data_basis, Active, Active(0.7), Active(2.0), Const(k))
        @test r[1][1] ≈ 2k + 1
        @test r[1][2] == 0.0
    end

    @testset "Generator of Float64 and Float32 values raises instead of aborting" begin
        want = 1.0 + 2.0 + 3.0 + 4.0
        for mode in (Reverse, Forward)
            result = try
                if mode === Reverse
                    autodiff(Reverse, splat_mixed_types, Active, Active(0.7), Const(4))[1][1]
                else
                    autodiff(Forward, splat_mixed_types, Duplicated(0.7, 1.0), Const(4))[1]
                end
            catch e
                e
            end
            @test result isa Enzyme.Compiler.IllegalTypeAnalysisException || result ≈ want
        end
    end
end
