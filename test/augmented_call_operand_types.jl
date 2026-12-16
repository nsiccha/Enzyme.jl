using Enzyme, Test

# The callee overwrites what it read, so the reverse pass needs a tape from its
# augmented forward pass. The adjoint of a select or a floating-point cast of its
# result used to take its type from the augmented call, which returns the tape,
# and LLVM verification aborted the process (repair augmented_call_operand_types).
# The bounds check between the call and the select or cast is part of the case.
@noinline function product_clear!(x)
    v = x[1] * x[2]
    x[1] = zero(eltype(x))
    x[2] = zero(eltype(x))
    return v
end

function selected_product(x, mask)
    v = product_clear!(x)
    length(x) == 0 && throw(ArgumentError("empty input"))
    return ifelse(mask, zero(v), v)
end

function widened_product(x)
    v = product_clear!(x)
    length(x) == 0 && throw(ArgumentError("empty input"))
    return Float64(v)
end

@testset "Select of an augmented call's result" begin
    for mask in (false, true)
        x = [2.0, 3.0]
        dx = zeros(2)
        autodiff(Reverse, selected_product, Active, Duplicated(x, dx), Const(mask))
        @test dx == (mask ? [0.0, 0.0] : [3.0, 2.0])
    end
end

@testset "Cast of an augmented call's result" begin
    x = Float32[2, 3]
    dx = zeros(Float32, 2)
    autodiff(Reverse, widened_product, Active, Duplicated(x, dx))
    @test dx == Float32[3, 2]
end
