using Enzyme, Test

# From Julia 1.12 on, an array of constant length can live on the stack, and one `memset` clears it. libEnzyme clears the
# integers and the numbers of its shadow in parts. Each part had the alignment of the whole, which stopped the processor if a
# struct has two or more integers in a row.

cla_copy(p) = (v = [(p[i], i, i) for i in 1:6]; w = copy(v); sum(first, w))
cla_slice(p) = (v = [(p[i], i, i) for i in 1:6]; w = v[1:end]; w[1][1] * w[2][1])
cla_no_copy(p) = (v = [(p[i], i, i) for i in 1:6]; v[1][1] * v[2][1])
cla_two_numbers(p) = (v = [(p[i], p[i], i) for i in 1:6]; w = copy(v); w[1][1] * w[2][2])
cla_only_numbers(p) = (v = [(p[i], p[i], p[i]) for i in 1:6]; w = copy(v); w[1][1] * w[2][3])
cla_three_integers(p) = (v = [(p[i], i, i, i) for i in 1:6]; w = copy(v); w[1][1] * w[2][1])
cla_two_elements(p) = (v = [(p[i], i, i) for i in 1:2]; w = copy(v); w[1][1] * w[2][1])
cla_integers_first(p) = (v = [(i, i, p[i]) for i in 1:6]; w = copy(v); w[1][3] * w[2][3])
function cla_loop(p)
    v = Vector{Tuple{Float64, Int, Int}}(undef, 6)
    for i in 1:6
        v[i] = (p[i], i, i)
    end
    w = copy(v)
    return w[1][1] * w[2][1]
end
function cla_squares(p)
    v = [(p[i], i, i) for i in 1:6]
    w = copy(v)
    s = 0.0
    for i in 1:6
        s += i * w[i][1]^2
    end
    return s
end
const CLA_INPUT = [3.0, 6.0, 2.0, 5.0, 1.0, 4.0]
@testset "$f" for (f, want) in (
        (cla_copy, ones(6)), (cla_slice, [6.0; 3.0; zeros(4)]), (cla_no_copy, [6.0; 3.0; zeros(4)]), (cla_two_numbers, [6.0; 3.0; zeros(4)]),
        (cla_only_numbers, [6.0; 3.0; zeros(4)]), (cla_three_integers, [6.0; 3.0; zeros(4)]), (cla_two_elements, [6.0; 3.0; zeros(4)]),
        (cla_integers_first, [6.0; 3.0; zeros(4)]), (cla_loop, [6.0; 3.0; zeros(4)]), (cla_squares, 2 .* (1:6) .* CLA_INPUT),
    )
    d = zeros(6)
    autodiff(Reverse, f, Active, Duplicated(copy(CLA_INPUT), d))
    @test d == want
    d, e = zeros(6), zeros(6)
    autodiff(Reverse, f, Active, BatchDuplicated(copy(CLA_INPUT), (d, e)))
    @test d == e == want
    @test only(autodiff(Forward, f, Duplicated(copy(CLA_INPUT), collect(1.0:6.0)))) ≈ sum(want .* (1:6))
end
