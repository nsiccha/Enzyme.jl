using Enzyme, Test

# A call that inference splits over two methods, one returning `Float64` and one `Float32`,
# returns `Union{Float32, Float64}` unboxed: both members share one payload slot, which
# each path writes or reads as its own type. libEnzyme's type analysis does not tell the
# paths apart, so the slot held a `float` and a `double` at once and Reverse raised
# `IllegalTypeAnalysisException`. With 4 or more methods inference gives `Any`, the result
# is boxed, and Reverse always worked.
@noinline sufr_later(x, ::Val{1}) = 1 * x
@noinline sufr_later(x, ::Val{2}) = Float32(20 * x)
sufr_mid(x, n) = sufr_later(x, Val(n))
sufr_f(x) = sufr_mid(x[1], 2)
@noinline sufr_outer(x, n) = sufr_mid(x, n) + zero(x)
sufr_g(x) = sufr_outer(x[1], 2)

function sufr_grad(h)
    dx = [0.0]
    r = autodiff(ReverseWithPrimal, Const(h), Active, Duplicated([3.0], dx))
    return r[2], dx[1]
end

@testset "Reverse through a call split over a Float64 and a Float32 method" begin
    if VERSION >= v"1.13-"
        # Julia 1.13 inlines `sufr_mid`, so the slot is a stack slot of one function. GVN
        # reads it as a `Float64` on the `Float32` path, where only the `Float32` operand
        # of the select on the same type test is used.
        @test sufr_grad(sufr_g) === (60.0, 20.0)
        @test sufr_grad(sufr_f) === (60.0f0, 20.0)
    else
        # Julia 1.10 to 1.12 keep `sufr_mid` a call, so the slot is its union return
        # buffer: `sufr_mid` writes it and the caller reads it (todo 1xh6do1).
        @test_broken sufr_grad(sufr_g) === (60.0, 20.0)
        @test_broken sufr_grad(sufr_f) === (60.0f0, 20.0)
    end
end
