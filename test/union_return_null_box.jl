using Enzyme, Test

# A function that returns a Union whose members are all stored unboxed returns a null box
# pointer beside its type index on every path, and the caller selects between that box and
# the buffer holding the value. libEnzyme proves a field of a call's result constant when every
# return path yields the same constant (repair `constant_return_fields`). For the box pointer
# that proof left a constant pointer meeting the active buffer at the select, which has no
# shadow, and Reverse raised EnzymeRuntimeActivityError. Only fields that hold no pointer are
# proven constant now.

@noinline nb_square_or_nothing(x, i) = i > 0 ? x[i]^2 : nothing

nb_something(x) = something(nb_square_or_nothing(x, 2), 0.0) + something(nb_square_or_nothing(x, 0), 1.0)

const NB_EVENTS = [Bool[true, false, true], Bool[false, true, true], Bool[true, true, false]]

# Base's `_foldl_impl` returns `Union{Base._InitialValue, Float64}` for each inner sum.
nb_nested_exp(mat) = sum(
    sum(
        sum(ev[j] ? exp(mat[j, k]) : exp(-mat[j, k]) for j in eachindex(ev))
            for k in axes(mat, 2)
    ) for ev in NB_EVENTS
)

function nb_nested_exp_gradient(p)
    return sum(
        [ev[j] ? exp(p[j, k]) : -exp(-p[j, k]) for j in axes(p, 1), k in axes(p, 2)]
            for ev in NB_EVENTS
    )
end

@testset "Reverse through a call that returns an unboxed Union" begin
    @test only(gradient(Reverse, nb_something, [1.0, 2.0])) ≈ [0.0, 4.0]

    # A nested generator sum over a closure.
    p = [-0.4 0.3; 0.2 -0.7; 0.8 0.1]
    g = zero(p)
    autodiff(Reverse, nb_nested_exp, Active, Duplicated(copy(p), g))
    @test g ≈ nb_nested_exp_gradient(p)
end
