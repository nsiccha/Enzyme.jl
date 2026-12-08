using Enzyme, LinearAlgebra, Test

# Zeroing memory that came from an active argument overwrites its adjoint and its
# tangent, so the derivative of every zeroed entry is zero. On Julia 1.10, LLVM turns
# a loop that zeroes a range of a `Float64` array without bounds checks, `fill!(B, 0.0)`
# and `B .= 0.0` into a `memset` before Enzyme differentiates the code. Where the
# `memset` was a function's only access to that memory, activity analysis took the
# pointer to it for constant and no pass zeroed its shadow: the zeroed entries kept
# the derivative of the values they replaced (dogfood repair `memset_zeroes_shadow`).
# `tril!`, which Julia does not inline, is such a function. Julia 1.12 and 1.13 give
# Enzyme these loops as stores, so every test here passes there without the repair.

# Weights as constant globals, one per shape.
const MS_W23 = [1.0 2.0 3.0; 4.0 5.0 6.0]
const MS_W32 = [1.0 2.0; 3.0 4.0; 5.0 6.0]
const MS_W33 = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
ms_weights(A) = size(A) == (2, 3) ? MS_W23 : size(A) == (3, 2) ? MS_W32 : MS_W33

ms_tril_sum(A, k) = sum(tril(A, k))
ms_triu_sum(A, k) = sum(triu(A, k))
ms_tril0_sum(A) = sum(tril(A))
ms_triu0_sum(A) = sum(triu(A))
ms_tril_w23(A, k) = sum(MS_W23 .* tril(A, k))
ms_tril_w32(A, k) = sum(MS_W32 .* tril(A, k))
ms_tril_w33(A, k) = sum(MS_W33 .* tril(A, k))
ms_triu_w23(A, k) = sum(MS_W23 .* triu(A, k))
ms_triu_w32(A, k) = sum(MS_W32 .* triu(A, k))
ms_triu_w33(A, k) = sum(MS_W33 .* triu(A, k))
ms_tril_literal(A) = sum([1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0] .* tril(A))
ms_tril_const(A, w, k) = sum(w .* tril(A, k))
ms_triu_const(A, w, k) = sum(w .* triu(A, k))
ms_tril!_sum(A, w, k) = (B = copy(A); tril!(B, k); sum(w .* B))
ms_triu!_sum(A, w, k) = (B = copy(A); triu!(B, k); sum(w .* B))

function ms_weighted(lower, A)
    if size(A) == (2, 3)
        return lower ? ms_tril_w23 : ms_triu_w23
    elseif size(A) == (3, 2)
        return lower ? ms_tril_w32 : ms_triu_w32
    else
        return lower ? ms_tril_w33 : ms_triu_w33
    end
end

# Callees Julia does not inline whose only access to an array's data zeroes it.
@noinline function ms_zero_head!(B, n)
    @inbounds for i in 1:n
        B[i] = 0.0
    end
    return B
end
@noinline ms_fill_zero!(B) = fill!(B, 0.0)
@noinline ms_broadcast_zero!(B) = (B .= 0.0; B)
@noinline ms_tril_callee!(B, k) = tril!(B, k)
ms_zero_head_copy(A, n) = sum(ms_zero_head!(copy(A), n))
ms_zero_head_inplace(A, n) = (ms_zero_head!(A, n); sum(A))
ms_fill_zero_plus(A) = sum(MS_W33 .* (ms_fill_zero!(copy(A)) .+ A))
ms_broadcast_zero_plus(A) = sum(MS_W33 .* (ms_broadcast_zero!(copy(A)) .+ A))
ms_tril_callee_sum(A, k) = sum(MS_W33 .* ms_tril_callee!(copy(A), k))

function ms_reverse(f, A, args...)
    dA = zero(A)
    autodiff(Reverse, f, Active, Duplicated(copy(A), dA), args...)
    return dA
end

# The derivative along each unit direction, gathered into a gradient.
function ms_forward(f, A, args...)
    g = zero(A)
    for i in eachindex(A)
        dA = zero(A)
        dA[i] = 1.0
        g[i] = only(autodiff(Forward, f, Duplicated(copy(A), dA), args...))
    end
    return g
end

@testset "Derivatives through tril, triu and their in-place forms" begin
    for (m, n) in ((3, 3), (2, 3), (3, 2))
        A = reshape(collect(range(0.5, 2.0; length = m * n)), m, n)
        W = ms_weights(A)
        for k in (-m - 1):(n + 1)
            lower = tril(ones(m, n), k)
            upper = triu(ones(m, n), k)
            for mode in (ms_reverse, ms_forward)
                @test mode(ms_tril_sum, A, Const(k)) == lower
                @test mode(ms_triu_sum, A, Const(k)) == upper
                @test mode(ms_weighted(true, A), A, Const(k)) == W .* lower
                @test mode(ms_weighted(false, A), A, Const(k)) == W .* upper
                @test mode(ms_tril_const, A, Const(W), Const(k)) == W .* lower
                @test mode(ms_triu_const, A, Const(W), Const(k)) == W .* upper
                @test mode(ms_tril!_sum, A, Const(W), Const(k)) == W .* lower
                @test mode(ms_triu!_sum, A, Const(W), Const(k)) == W .* upper
            end
        end
        for mode in (ms_reverse, ms_forward)
            @test mode(ms_tril0_sum, A) == tril(ones(m, n))
            @test mode(ms_triu0_sum, A) == triu(ones(m, n))
        end
    end
    A = [2.0 0.5 0.25; 0.5 1.5 0.75; 0.25 0.75 1.0]
    for mode in (ms_reverse, ms_forward)
        @test mode(ms_tril_literal, A) == tril(MS_W33)
    end
end

@testset "Callees that zero all or part of an array" begin
    v = [2.0, 0.5, 0.1, 0.7]
    for n in 0:4
        kept = [i <= n ? 0.0 : 1.0 for i in 1:4]
        for mode in (ms_reverse, ms_forward)
            @test mode(ms_zero_head_copy, v, Const(n)) == kept
            @test mode(ms_zero_head_inplace, v, Const(n)) == kept
        end
    end
    A = [2.0 0.5 0.25; 0.5 1.5 0.75; 0.25 0.75 1.0]
    for mode in (ms_reverse, ms_forward)
        @test mode(ms_fill_zero_plus, A) == MS_W33
        @test mode(ms_broadcast_zero_plus, A) == MS_W33
        for k in -4:4
            @test mode(ms_tril_callee_sum, A, Const(k)) == MS_W33 .* tril(ones(3, 3), k)
        end
    end
end
