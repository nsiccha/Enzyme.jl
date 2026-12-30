using Enzyme, Test

# With several shadows, a rule of libEnzyme looks up the shadow of a value while it goes through the shadows of another. That
# can replace and erase a value which the rule still uses for the next shadow, and Julia ended while it compiled.

struct RBSTwo
    x::Float64
    h::Float64
end
struct RBSThree
    x::Float64
    h::Float64
    g::Float64
end
struct RBSFour
    x::Float64
    h::Float64
    g::Float64
    f::Float64
end
@noinline rbs_better(a, b) = a.x > b.x ? a : b
rbs_reduce(v) = (b = reduce(rbs_better, v); b.x * b.h)
function rbs_loop(v)
    b = rbs_better(v[1], v[2])
    i = 2
    while i < length(v)
        i += 1
        b = rbs_better(b, v[i])
    end
    return b.x * b.h
end
rbs_make(T, k) = T(ntuple(i -> Float64(k + i), fieldcount(T))...)
rbs_zero(T) = T(ntuple(Returns(0.0), fieldcount(T))...)
@testset "$f, $T, $n elements" for f in (rbs_reduce, rbs_loop), T in (RBSTwo, RBSThree, RBSFour), n in (4, 20)
    v = [rbs_make(T, k) for k in [1, 7, 3, 2, 0, 6, 5, 4, 1, 2, 3, 0, 1, 6, 4, 3, 2, 5, 0, 1][1:n]]
    # The best element is `v[2]`, with x = 8 and h = 9.
    want = [i == 2 ? T(9.0, 8.0, ntuple(Returns(0.0), fieldcount(T) - 2)...) : rbs_zero(T) for i in 1:n]
    d, e = [rbs_zero(T) for _ in 1:n], [rbs_zero(T) for _ in 1:n]
    autodiff(Reverse, f, Active, BatchDuplicated(v, (d, e)))
    @test d == e == want
    d = [rbs_zero(T) for _ in 1:n]
    autodiff(Reverse, f, Active, Duplicated(v, d))
    @test d == want
end
