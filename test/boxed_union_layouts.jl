using Enzyme, Test

# A concrete wrapper of a union-valued record has a different inline layout on
# each arm. Julia tags its fresh boxes with literal type addresses, and copies
# the selected record into the wrapper after switching on the record's type.
# This is the construction AbstractFFTs.irfft uses for FFTA's scaled plans.
struct LayoutPlan{N, T}
    buffers::NTuple{N, Vector{T}}
    sizes::NTuple{N, Int}
end
struct LayoutScaledPlan{P, T}
    plan::P
    scale::T
end

@noinline function layout_plan(n, ::Type{T}) where {T}
    if iseven(n)
        return LayoutPlan((zeros(T, n),), (n,))
    else
        return LayoutPlan((zeros(T, n), zeros(T, n)), (n, n))
    end
end

@noinline function layout_plan(n, x::Vector)
    if iseven(n)
        return LayoutPlan((x,), (n,))
    else
        return LayoutPlan((x, x), (n, n))
    end
end

@noinline layout_scaled_plan(n, ::Type{T}) where {T} = LayoutScaledPlan(layout_plan(n, T), one(T) / n)
@noinline layout_scaled_plan(n, x::Vector, scale) = LayoutScaledPlan(layout_plan(n, x), scale)

function layout_loss(x, n)
    p = layout_scaled_plan(n, eltype(x))
    # Accessing both fields repeats a type check after the first arms rejoin.
    return p.scale * (sum(x) + sum(p.plan.buffers[1]))
end

function active_layout_loss(x, n, scale)
    p = layout_scaled_plan(n, x, scale)
    return p.scale * sum(p.plan.buffers[1])
end

@testset "Boxes with different inline layouts at type-dispatch joins" begin
    for T in (Float32, Float64), n in (1, 2, 7, 8)
        x = T[1, 2, 3]
        dx = fill(T(0.25), length(x))
        autodiff(Reverse, Const(layout_loss), Active, Duplicated(x, dx), Const(n))
        @test dx ≈ fill(T(0.25) + one(T) / n, length(x))
        @test x == T[1, 2, 3]

        dx .= T(0.25)
        scale = T(0.75)
        derivs, primal = autodiff(
            ReverseWithPrimal, Const(active_layout_loss), Active,
            Duplicated(x, dx), Const(n), Active(scale),
        )
        @test primal == scale * sum(x)
        @test derivs[3] == sum(x)
        @test dx == fill(T(0.25) + scale, length(x))
        @test x == T[1, 2, 3]

        tangent = only(
            autodiff(
                Forward, Const(active_layout_loss), Duplicated,
                Duplicated(x, ones(T, length(x))), Const(n), Duplicated(scale, T(2)),
            )
        )
        @test tangent ≈ scale * length(x) + T(2) * sum(x)
    end
end
