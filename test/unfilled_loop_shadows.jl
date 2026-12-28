using Enzyme, Test

# A loop makes an object in each round and hands it to a function. The reverse pass made the
# shadow of that object again and added to it without filling it with zeros first, so whatever
# the memory held before became part of the gradient. `uls_dirty` leaves large numbers there.
mutable struct UlsNode
    v::Float64
    w::Float64
    p::Vector{Float64}
end
mutable struct UlsLate
    p::Vector{Float64}
    v::Float64
    w::Float64
end
@noinline uls_value(n) = n.v * n.w * n.p[1]
function uls_node(x)
    s = 0.0
    for i in eachindex(x)
        s += uls_value(UlsNode(2 * x[i], x[i], x))
    end
    return s
end
function uls_late(x)
    s = 0.0
    for i in eachindex(x)
        s += uls_value(UlsLate(x, 2 * x[i], x[i]))
    end
    return s
end

@noinline function uls_dirty()
    keep = Any[]
    for _ in 1:20000
        push!(keep, UlsNode(1.0e3, 1.0e3, Float64[]), UlsLate(Float64[], 1.0e3, 1.0e3))
    end
    return length(keep)
end

const ULS_X = [1.5, 2.0, 0.5, 3.0]
# The sum of `2 * x[i]^2 * x[1]`.
const ULS_EXPECTED = [4 * ULS_X[i] * ULS_X[1] + (i == 1 ? 2 * sum(abs2, ULS_X) : 0.0) for i in 1:4]

function uls_combined(f)
    dx = zero(ULS_X)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(ULS_X), dx))
    return dx
end
function uls_split(f)
    x, dx = copy(ULS_X), zero(ULS_X)
    forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}})
    tape, _, _ = forward(Const(f), Duplicated(x, dx))
    reverse(Const(f), Duplicated(x, dx), 1.0, tape)
    return dx
end

@testset "An object made in a loop, in memory that held numbers: $f, $gradient" for f in (uls_node, uls_late),
        gradient in (uls_combined, uls_split)
    wrong = 0
    for k in 1:200
        if k % 20 == 1
            uls_dirty()
            GC.gc(false)
        end
        wrong += !isapprox(gradient(f), ULS_EXPECTED; rtol = 1.0e-10)
    end
    @test wrong == 0
end
