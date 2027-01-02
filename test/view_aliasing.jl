using Enzyme, Test

module ViewAliasing

    # Julia copies the pair of views into the stack tuple `args`. The two addresses
    # passed to mightalias are distinct even when the views overlap.
    @noinline function collected(args::Vararg{Any, N}) where {N}
        pair = getfield(args, 1)
        return Base.mightalias(pair[2], pair[1]) ? 1.0 : 100.0
    end

    @noinline positional(pair) = Base.mightalias(pair[2], pair[1]) ? 1.0 : 100.0

    function weighted_sum(check::F, x, indices) where {F}
        y = 1.0 .* x
        pair = (view(y, indices), view(y, 1:2))
        return check(pair) * sum(y)
    end

end

@testset "Overlapping and disjoint views in a tuple" begin
    for check in (ViewAliasing.collected, ViewAliasing.positional)
        for (indices, scale) in ((1:3, 1.0), (3:4, 100.0))
            # At a zero sum only the derivative distinguishes the two branches.
            for x in ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, -1.0, -2.0])
                f = ViewAliasing.weighted_sum
                expected = f(check, x, indices)
                @test expected == scale * sum(x)
                dx = zero(x)
                _, value = autodiff(
                    ReverseWithPrimal, f, Active, Const(check), Duplicated(x, dx), Const(indices),
                )
                @test value == expected
                @test dx == fill(scale, length(x))
                direction = [1.0, -2.0, 3.0, 4.0]
                tangent, primal = autodiff(
                    ForwardWithPrimal, f, Const(check), Duplicated(x, direction), Const(indices),
                )
                @test primal == expected
                @test tangent == scale * sum(direction)
            end
        end
    end
end

module ArrayReplacedInLoop

    struct Permuted <: AbstractVector{Float64}
        x::Vector{Float64}
        p::Vector{Int}
    end
    Base.size(v::Permuted) = size(v.p)
    Base.IndexStyle(::Type{Permuted}) = IndexLinear()
    Base.dataids(v::Permuted) = (Base.dataids(v.x)..., Base.dataids(v.p)...)
    Base.unaliascopy(v::Permuted) = Permuted(copy(v.x), copy(v.p))
    Base.@propagate_inbounds function Base.getindex(v::Permuted, k::Int)
        @boundscheck checkbounds(v.p, k)
        return @inbounds v.x[v.p[k]]
    end

    @noinline fill_array!(dest, bc) = Base.Broadcast.materialize!(dest, bc)

    # Each pass asks whether the new array overlaps `v`, then replaces `v`.
    function weighted_sum(x, w, n, p)
        v = copy(x)
        for _ in 1:n
            checkbounds(v, p)
            bc = Base.Broadcast.instantiate(Base.broadcasted(+, Permuted(v, p), 1.0))
            v = fill_array!(similar(bc, Float64), bc)
        end
        return sum(w .* v)
    end

end

# An overlap check repeated in the reverse pass sees the array of a later loop pass.
# On Julia 1.10 with the jl_mightalias tag, that ended the process (signal 11).
@testset "Overlap check of an array that the loop replaces" begin
    x, w, p = [1.0, 2.0, 3.5], [0.5, -1.0, 2.0], [2, 3, 1]
    f = ArrayReplacedInLoop.weighted_sum
    for n in (2, 1, 3, 4)
        v, slope = copy(x), copy(w)
        for _ in 1:n
            v = v[p] .+ 1
            slope = slope[invperm(p)]
        end
        dx, dw = zero(x), zero(w)
        _, value = autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Const(w), Const(n), Const(p))
        @test value == sum(w .* v)
        @test dx == slope
        _, value = autodiff(ReverseWithPrimal, f, Active, Const(x), Duplicated(w, dw), Const(n), Const(p))
        @test value == sum(w .* v)
        @test dw == v
    end
end
