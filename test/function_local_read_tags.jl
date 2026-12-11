using Enzyme, StaticArrays, Test

# An immutable value is constant during the callee, but Julia can construct
# successive values in the same caller stack slot. The reverse pass must keep
# the value read by each call when that slot is reused in the loop.
@noinline flrt_step_return(p, s) = p * s
@noinline flrt_step_sum(p, s) = sum(p * s)

function flrt_recurrence(x, ::Val{N}, ::Val{K}, nsteps) where {N, K}
    p = SMatrix{N, N}(
        ntuple(N * N) do k
            i = mod1(k, N)
            j = (k - 1) ÷ N + 1
            i == j ? exp(-0.03 * i * x) : (i == j + 1 ? 0.04 * x : 0.0)
        end
    )
    state = zero(SVector{N, Float64})
    total = 0.0
    for t in 1:nsteps
        state = p * state
        if t % 4 == 1
            state = setindex(state, state[1] + 2.0, 1)
        elseif K == 1
            total += flrt_step_sum(p, state)
        elseif K == 2
            state = flrt_step_return(p, state)
            total += sum(state)
        else
            state = flrt_step_return(p, state)
            total += state[2]
        end
    end
    return total
end

@testset "Function-local immutable read tags" begin
    # Three elements reproduce the reused argument slot on Julia 1.10;
    # four elements also cover the neighboring aggregate lowering.
    for n in (3, 4), k in 1:3, nsteps in (0, 1, 13)
        x = 1.7
        g = first(
            only(
                Enzyme.autodiff(
                    Reverse, flrt_recurrence, Active, Active(x),
                    Const(Val(n)), Const(Val(k)), Const(nsteps)
                )
            )
        )
        h = 1.0e-5
        fd = (
            flrt_recurrence(x + h, Val(n), Val(k), nsteps) -
                flrt_recurrence(x - h, Val(n), Val(k), nsteps)
        ) / (2h)
        @test isapprox(g, fd; rtol = 1.0e-6, atol = 1.0e-8)
    end
end
