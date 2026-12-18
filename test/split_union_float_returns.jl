using Enzyme, Test

# A call that inference splits over two methods, one returning `Float64` and one `Float32`,
# returns `Union{Float32, Float64}` unboxed: both members share one payload slot, which
# each path writes or reads as its own type. libEnzyme's type analysis does not tell the
# paths apart, so the slot held a `float` and a `double` at once and Reverse raised
# `IllegalTypeAnalysisException`. With 4 or more methods inference gives `Any`, the result
# is boxed, and Reverse always worked.
#
# Julia 1.13 inlines `sufr_mid`, so the slot is a stack slot of one function, which GVN
# reads as a `Float64` on the `Float32` path. Julia 1.10 to 1.12 keep `sufr_mid` a call, so
# the slot is its union return buffer, which `sufr_mid` writes and the caller reads; Julia
# 1.10 also returns the result boxed where `sufr_mid` falls back to dynamic dispatch.
# Repair `split_union_float_returns`.
@noinline sufr_later(x, ::Val{1}) = 1 * x
@noinline sufr_later(x, ::Val{2}) = Float32(20 * x)
sufr_mid(x, n) = sufr_later(x, Val(n))
sufr_f(x) = sufr_mid(x[1], 2)
@noinline sufr_outer(x, n) = sufr_mid(x, n) + zero(x)
sufr_g(x) = sufr_outer(x[1], 2)
sufr_g1(x) = sufr_outer(x[1], 1)

# Three members, each with its own layout.
@noinline sufr_later3(x, ::Val{1}) = 1 * x
@noinline sufr_later3(x, ::Val{2}) = Float32(20 * x)
@noinline sufr_later3(x, ::Val{3}) = Float16(2 * x)
sufr_mid3(x, n) = sufr_later3(x, Val(n))
@noinline sufr_outer3(x, n) = sufr_mid3(x, n) + zero(x)
sufr_f3(x) = sufr_mid3(x[1], 3)
sufr_g3(x) = sufr_outer3(x[1], 3)
sufr_g32(x) = sufr_outer3(x[1], 2)

# Members of one size, `Float64` and `Int64`: LLVM merges their stores into the slot into
# one store of a `double`, into which the `Int64` is bit cast.
@noinline sufr_later_int(x, ::Val{1}) = 1 * x
@noinline sufr_later_int(x, ::Val{2}) = unsafe_trunc(Int, 20 * x)
sufr_mid_int(x, n) = sufr_later_int(x, Val(n))
@noinline sufr_outer_int(x, n) = sufr_mid_int(x, n) + zero(x)
sufr_g_int(x) = sufr_outer_int(x[1], 2)
sufr_g_int1(x) = sufr_outer_int(x[1], 1)

function sufr_grad(h)
    dx = [0.0]
    r = autodiff(ReverseWithPrimal, Const(h), Active, Duplicated([3.0], dx))
    return r[2], dx[1]
end

@testset "Reverse through a call split over a Float64 and a Float32 method" begin
    @test sufr_grad(sufr_g) === (60.0, 20.0)
    @test sufr_grad(sufr_f) === (60.0f0, 20.0)
    @test sufr_grad(sufr_g1) === (3.0, 1.0)
end

@testset "Reverse through a call split over three float methods" begin
    @test sufr_grad(sufr_g3) === (6.0, 2.0)
    @test sufr_grad(sufr_g32) === (60.0, 20.0)
    @test sufr_grad(sufr_f3) === (Float16(6.0), 2.0)
end

@testset "Reverse through a call split over a Float64 and an Int64 method" begin
    @test sufr_grad(sufr_g_int) === (60.0, 0.0)
    @test sufr_grad(sufr_g_int1) === (3.0, 1.0)
end
