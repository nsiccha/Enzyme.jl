using Enzyme, Test

# Julia stores a tuple of `Core.VecElement` as one LLVM vector.
const VectorOf{N} = NTuple{N, Core.VecElement{Float64}}

vector_values(v::VectorOf{N}) where {N} = ntuple(i -> v[i].value, Val(N))
vector_of(t::NTuple{N, Float64}) where {N} = ntuple(i -> Core.VecElement(t[i]), Val(N))

@inline load_vector(::Val{N}, W, i) where {N} =
    vector_values(GC.@preserve W unsafe_load(Ptr{VectorOf{N}}(pointer(W, i))))
@inline function store_vector!(x, i, t::NTuple{N, Float64}) where {N}
    GC.@preserve x unsafe_store!(Ptr{VectorOf{N}}(pointer(x, i)), vector_of(t))
    return nothing
end

mutable struct VectorTapeHolder
    a::Vector{Float64}
    n::Int
end

vector_tape_array(p::Vector{Float64}) = p
vector_tape_array(p::Ref) = p[]
vector_tape_array(p::VectorTapeHolder) = p.a

# Overwrites each part of `x` it has read, so the reverse pass needs the vectors read from `p`.
function vector_tape_loss(p, x, ::Val{N}) where {N}
    W = vector_tape_array(p)
    for j in 1:3, i in 3:-1:1
        k = (j - 1) * N + i
        store_vector!(x, k, load_vector(Val(N), W, k + 1) .* load_vector(Val(N), x, k))
    end
    s = 0.0
    for v in x
        s += v * v
    end
    return s
end

# A result that holds a vector next to a reference.
@noinline function vector_result(x, ::Val{N}) where {N}
    v = load_vector(Val(N), x, 1)
    return (vector_of(v .* v), x, length(x))
end
function vector_result_loss(x, n::Val)
    v, y, m = vector_result(x, n)
    return sum(vector_values(v)) * m + y[1]
end

# A rule that keeps a vector next to an array for its reverse pass.
@noinline vector_rule_sum(x, ::Val{N}) where {N} = sum(abs2, view(x, 1:N))
function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig, func::Const{typeof(vector_rule_sum)}, ::Type{<:Active},
        x::Duplicated, n::Const{Val{N}},
    ) where {N}
    primal = Enzyme.EnzymeRules.needs_primal(config) ? func.val(x.val, n.val) : nothing
    kept = (vector_of(ntuple(i -> x.val[i], Val(N))), copy(x.val))
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, kept)
end
function Enzyme.EnzymeRules.reverse(
        ::Enzyme.EnzymeRules.RevConfig, ::Const{typeof(vector_rule_sum)}, dret::Active, tape,
        x::Duplicated, ::Const{Val{N}},
    ) where {N}
    v, y = tape
    for i in 1:N
        x.dval[i] += (v[i].value + y[i]) * dret.val
    end
    return (nothing, nothing)
end
function vector_rule_loss(x, n)
    s = vector_rule_sum(x, n)
    x .= 0
    return s
end

function split_gradient(f, x, args...)
    dx = zero(x)
    x = copy(x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, typeof(args[1]), Duplicated{typeof(x)},
        map(typeof, Base.tail(args))...,
    )
    rest = Base.tail(args)
    tape, value, _ = forward(Const(f), args[1], Duplicated(x, dx), rest...)
    reverse(Const(f), args[1], Duplicated(x, dx), rest..., 1.0, tape)
    return value, dx
end

function combined_gradient(f, x, args...)
    dx = zero(x)
    x = copy(x)
    _, value = autodiff(ReverseWithPrimal, Const(f), Active, args[1], Duplicated(x, dx), Base.tail(args)...)
    return value, dx
end

@testset "Split Reverse keeps a vector of $N in its tape" for N in (2, 4, 8)
    n = Val(N)
    x = collect(range(0.5, 1.5; length = 3N + 4))
    W = collect(range(0.8, 1.3; length = 3N + 4))
    @testset "$(nameof(typeof(p)))" for p in (W, Ref(W), VectorTapeHolder(W, 1))
        value = vector_tape_loss(p, copy(x), n)
        expected = combined_gradient(vector_tape_loss, x, Const(p), Const(n))
        @test first(expected) ≈ value
        # The loss is a sum of squares of products that are linear in each input.
        step = 1.0e-6
        for i in eachindex(x)
            up, down = copy(x), copy(x)
            up[i] += step
            down[i] -= step
            slope = (vector_tape_loss(p, up, n) - vector_tape_loss(p, down, n)) / 2step
            @test last(expected)[i] ≈ slope rtol = 1.0e-6
        end
        split = split_gradient(vector_tape_loss, x, Const(p), Const(n))
        @test first(split) ≈ value
        @test last(split) ≈ last(expected)
    end
end

@testset "A result holds a vector of $N next to a reference" for N in (2, 4, 8)
    x = collect(range(0.5, 1.5; length = N + 3))
    expected = [i <= N ? 2 * x[i] * length(x) : 0.0 for i in eachindex(x)]
    expected[1] += 1
    value = vector_result_loss(x, Val(N))
    for mode in (ReverseWithPrimal, set_abi(ReverseWithPrimal, InlineABI))
        dx = zero(x)
        _, primal = autodiff(mode, Const(vector_result_loss), Active, Duplicated(x, dx), Const(Val(N)))
        @test primal ≈ value
        @test dx ≈ expected
    end

    # The function's own result, in split mode and in Forward.
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(vector_result)}, Const, Duplicated{typeof(x)}, Const{Val{N}},
    )
    dx = zero(x)
    tape, primal, _ = forward(Const(vector_result), Duplicated(x, dx), Const(Val(N)))
    @test primal === vector_result(x, Val(N))
    reverse(Const(vector_result), Duplicated(x, dx), Const(Val(N)), tape)
    @test iszero(dx)

    tangent, primal = autodiff(
        ForwardWithPrimal, Const(vector_result), Duplicated, Duplicated(x, one.(x)), Const(Val(N)),
    )
    @test primal === vector_result(x, Val(N))
    @test collect(vector_values(tangent[1])) ≈ 2 .* x[1:N]
    @test tangent[2] == one.(x)
end

@testset "A rule keeps a vector of $N next to an array" for N in (2, 4, 8)
    x = collect(range(0.5, 1.5; length = N + 1))
    expected = [i <= N ? 2 * x[i] : 0.0 for i in eachindex(x)]
    dx = zero(x)
    autodiff(Reverse, Const(vector_rule_loss), Active, Duplicated(copy(x), dx), Const(Val(N)))
    @test dx ≈ expected
end
