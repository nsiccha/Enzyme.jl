using Enzyme, Test

# A function that returns a record of an array and a number, such as
# `Tuple{Vector{Float64}, Float64}`, writes it into a buffer its caller passes (`sret`).
# Called in a loop, the buffer is moved to the garbage-collected heap, and since nothing
# in the forward pass reads its shadow, libEnzyme creates that shadow in the reverse pass
# only. In the augmented forward pass the shadow is libEnzyme's undefined value,
# `nothing`, and the augmented call receives it as the buffer of its shadow return.
#
# `fix_decayaddr!` copies such a buffer in before the call and back after it, with a write
# barrier for its reference. Through `nothing` that read sixteen bytes of the system image
# after it and ran the barrier on the first word as an object: a segmentation fault in
# the first derivative (snag cdar-fixed-frame-290795f7). Repair `undefined_shadow_sret`.

@noinline array_and_first(x, n) = (zeros(eltype(x), n), x[1])
@noinline first_and_array(x, n) = (x[1], zeros(eltype(x), n))

# The caller must not be inlined into the loop, and must allocate after the call.
@noinline function scaled_first(x, n)
    a = last(array_and_first(x, n))
    scale = zeros(1)
    scale[1] = 1.0
    return a * scale[1]
end

@noinline function swapped_scaled_first(x, n)
    a = first(first_and_array(x, n))
    scale = zeros(1)
    scale[1] = 2.0
    return a * scale[1]
end

function looped(f, x, n, m)
    s = 0.0
    for _ in 1:m
        s += f(x, n)
    end
    return s
end

@testset "Shadow buffer of a returned record that only the reverse pass creates" begin
    @testset "$f, $m iterations" for (f, slope) in ((scaled_first, 1.0), (swapped_scaled_first, 2.0)), m in (1, 3)
        x = [0.3, 0.2]
        dx = zero(x)
        Enzyme.autodiff(Reverse, looped, Active, Const(f), Duplicated(x, dx), Const(3), Const(m))
        @test dx == [m * slope, 0.0]

        @test Enzyme.gradient(Reverse, looped, Const(f), x, Const(3), Const(m))[2] == [m * slope, 0.0]

        # The undefined shadow of a batch is a constant array of `nothing`.
        dxs = (zero(x), zero(x))
        Enzyme.autodiff(Reverse, looped, Active, Const(f), BatchDuplicated(x, dxs), Const(3), Const(m))
        @test dxs[1] == [m * slope, 0.0]
        @test dxs[2] == [m * slope, 0.0]
    end
end
