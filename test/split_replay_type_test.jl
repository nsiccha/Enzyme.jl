using Enzyme, LinearAlgebra, Test

# `c .* Diagonal(u)` is a `Diagonal` for a finite `c` and a `Matrix` otherwise,
# which Julia 1.10 only learns when the program runs. The loop therefore makes
# an object in each iteration and tests its type to index it.
#
# With `autodiff_thunk`, or if the loop is in a function that is called and not
# inlined, the reverse pass first replays the control flow of the forward pass,
# and makes the object again only later, for the iteration it is differentiating.
# The replay tests the type too. Before the dogfood libEnzyme repair it tested an
# undefined pointer there, as libEnzyme only looked for reads of the object's
# fields: the reverse pass stopped with an `EnzymeRuntimeException` for
# `last_entry`, and ended Julia with a segmentation fault for `last_stored`.

function last_entry(u, x)
    s = 0.0
    for c in x
        E = c .* Diagonal(u)
        s += E[end, end]
    end
    return s
end

function last_stored(u, x)
    s = 0.0
    for c in x
        E = c .* Diagonal(u)
        s += E isa Diagonal ? E.diag[end] : E[end, end]
    end
    return s
end

function every_entry(u, x)
    s = 0.0
    for c in x
        E = c .* Diagonal(u)
        s += sum(E)^2
    end
    return s
end

@noinline called_entry(u, x) = last_entry(u, x)
squared_call(u, x) = called_entry(u, x)^2

function split_gradient(f, u, x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active,
        Duplicated{Vector{Float64}}, Const{Vector{Float64}}
    )
    du = zero(u)
    tape, primal, _ = forward(Const(f), Duplicated(u, du), Const(x))
    reverse(Const(f), Duplicated(u, du), Const(x), 1.0, tape)
    return primal, du
end

function combined_gradient(f, u, x)
    du = zero(u)
    _, primal = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(u, du), Const(x))
    return primal, du
end

@testset "a type tested in the replay of the forward pass" begin
    u = [1.0, 2.0]
    for x in ([3.0], [3.0, 4.0], Float64[])
        total = sum(x; init = 0.0)
        squares = sum(abs2, x; init = 0.0)
        for (f, primal, gradient) in (
                (last_entry, 2 * total, [0.0, total]),
                (last_stored, 2 * total, [0.0, total]),
                (every_entry, 9 * squares, [6 * squares, 6 * squares]),
                (squared_call, 4 * total^2, [0.0, 4 * total^2]),
            )
            for differentiate in (split_gradient, combined_gradient)
                value, du = differentiate(f, copy(u), x)
                @test value ≈ primal
                @test du ≈ gradient
            end
        end
    end
end
