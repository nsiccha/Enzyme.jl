using Enzyme, LinearAlgebra, Test

scale_left!(x, s) = lmul!(s, x)
scale_right!(x, s) = rmul!(x, s)

scale_vector(f, s) = sum(f([2.0, 3.0], s))
scale_matrix(f, s) = sum(f([2.0 1.0; 3.0 4.0], s))
scale_complex(f, s) = imag(sum(f([1.0 + 2.0im, 2.0 - 3.0im], s)))

function scale_view(f, s)
    x = [2.0, 9.0, 3.0]
    f(view(x, 1:2:3), s)
    return sum(x)
end

function normalized_first(f, x)
    a = [x[1], x[2]]
    f(a, inv(sum(a)))
    return a[1]
end

@testset "Scalar scaling with $f" for f in (scale_left!, scale_right!)
    for (loss, slope) in ((scale_vector, 5.0), (scale_matrix, 10.0), (scale_view, 5.0), (scale_complex, -1.0))
        for s in (1.0, 1.5, 0.0)
            grad, value = autodiff(ReverseWithPrimal, loss, Active, Const(f), Active(s))
            @test value == loss(f, s)
            @test grad[2] == slope
            @test autodiff(Forward, loss, Const(f), Duplicated(s, 1.0))[1] == slope
        end
    end

    # Both the array and the factor depend on x, including at sum(x) == 1.
    x = [0.6, 0.4]
    @test Enzyme.gradient(Reverse, normalized_first, Const(f), x)[2] ≈ [0.4, -0.6]
    @test autodiff(Forward, normalized_first, Const(f), Duplicated(x, [0.0, 1.0]))[1] ≈ -0.6
end

@testset "Differentiate the scaling methods directly" begin
    for f in (lmul!, rmul!)
        x = Float32[2, 3]
        dx = Float32[4, 5]
        a = Duplicated(x, dx)
        s = Duplicated(1.0f0, 2.0f0)
        if f === lmul!
            autodiff(Forward, f, Const, s, a)
        else
            autodiff(Forward, f, Const, a, s)
        end
        @test x == Float32[2, 3]
        @test dx == Float32[8, 11]
    end
end

@static if VERSION >= v"1.13-"
    @testset "Keep the shortcut for a constant scale with $f" for f in (scale_left!, scale_right!)
        # Multiplying a signaling NaN by one would quiet it. Skipping the
        # loop preserves the original bits in both the array and its shadow.
        bits = 0x7ff0000000000001
        for mode in (Forward, Reverse)
            x = [reinterpret(Float64, bits), 2.0]
            dx = copy(x)
            autodiff(mode, f, Const, Duplicated(x, dx), Const(1.0))
            @test reinterpret(UInt64, x[1]) == bits
            @test reinterpret(UInt64, dx[1]) == bits
            autodiff(mode, f, Const, Duplicated(x, dx), Const(3.0))
            @test x[2] == dx[2] == 6.0
        end
    end
end

scale_branch(s, x) = isone(s) ? 2x : 3x
scale_readonly(x, s) = x * first(lmul!(s, 2.0:4.0))

@testset "An ordinary isone branch is unchanged" begin
    @test autodiff(Reverse, scale_branch, Active, Active(1.0), Active(4.0))[1][2] == 2.0
    @test autodiff(Forward, scale_branch, Duplicated(1.0, 1.0), Duplicated(4.0, 1.0))[1] == 2.0
    @static if VERSION >= v"1.13-"
        # A range cannot be written to. A constant unit scale must still skip it.
        @test autodiff(Forward, scale_readonly, Duplicated(3.0, 1.0), Const(1.0))[1] == 2.0
    end
end
