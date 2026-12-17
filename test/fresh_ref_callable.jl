using Enzyme, Test

# A callable stored in a fresh `Ref{Any}` and called through it. Julia 1.13.4 sets the
# reference's field with a release store, which alias analysis also counts as a read. That
# store let libEnzyme find the stored callable inactive while it was still deciding whether the
# reference itself is active. It then found the reference active but the pointer the store
# writes through inactive, so the derivative allocated the reference's shadow without storing
# the callable into it, and Reverse crashed on the empty shadow. Forward crashed at the same
# call.
function fresh_ref_sumsq(x)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += x[i]^2
    end
    return s
end

struct FreshRefCallee{C} end
(::FreshRefCallee)(x) = fresh_ref_sumsq(x)

struct FreshRefScaled
    k::Float64
end
(c::FreshRefScaled)(x) = c.k * fresh_ref_sumsq(x)

fresh_ref_call(x, f) = f[](x)::Float64

fresh_ref_singleton(x) = fresh_ref_call(x, Ref{Any}(FreshRefCallee{:top}()))
fresh_ref_field(x) = fresh_ref_call(x, Ref{Any}(FreshRefScaled(3.0)))
fresh_ref_function(x) = fresh_ref_call(x, Ref{Any}(fresh_ref_sumsq))

# The same allocation inside a callee that is itself reached through a dynamic call.
struct FreshRefMiddle{C} end
(::FreshRefMiddle{C})(x) where {C} = fresh_ref_call(x, Ref{Any}(FreshRefCallee{C}()))

@testset "Callable in a fresh Ref{Any}" begin
    x = collect(1.0:10.0)
    v = [i == 3 ? 1.0 : 0.0 for i in eachindex(x)]   # Forward along the third element
    for (f, k) in ((fresh_ref_singleton, 1.0), (fresh_ref_field, 3.0), (fresh_ref_function, 1.0))
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
        @test dx ≈ 2k .* x
        @test autodiff(Forward, Const(f), Duplicated(x, v))[1] ≈ 2k * x[3]
    end

    dx = zero(x)
    autodiff(Reverse, Const(FreshRefMiddle{:direct}()), Active, Duplicated(x, dx))
    @test dx ≈ 2 .* x
    @test autodiff(Forward, Const(FreshRefMiddle{:direct}()), Duplicated(x, v))[1] ≈ 2 * x[3]

    dx = zero(x)
    autodiff(
        Reverse, Const(fresh_ref_call), Active, Duplicated(x, dx),
        Const(Ref{Any}(FreshRefMiddle{:nested}()))
    )
    @test dx ≈ 2 .* x
end
