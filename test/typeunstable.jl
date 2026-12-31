using Enzyme, Test
using LinearAlgebra, SparseArrays

@eval construct_splatnew(T, fields) = $(Expr(:splatnew, :T, :fields))

struct ActivePair
    x::Float32
    y::Float64
end

function toactivepair(x, y)
    tup = Base.inferencebarrier((x, y))
    pair = construct_splatnew(ActivePair, tup)
    return (pair.x * pair.y)::Float64
end

struct VectorPair
    x::Vector{Float32}
    y::Vector{Float64}
end


function tovectorpair(x, y)
    tup = Base.inferencebarrier((x, y))
    pair = construct_splatnew(VectorPair, tup)
    return (pair.x[1] * pair.y[1])::Float64
end


function toactivepair!(res, x, y)
    tup = Base.inferencebarrier((x[1], y[1]))
    pair = construct_splatnew(ActivePair, tup)
    res[] = (pair.x * pair.y)::Float64
    return nothing
end

function tovectorpair!(res, x, y)
    tup = Base.inferencebarrier((x, y))
    pair = construct_splatnew(VectorPair, tup)
    res[] = (pair.x[1] * pair.y[1])::Float64
    return nothing
end

@testset "Reverse Unstable newstructt" begin
    res = Enzyme.autodiff(Reverse, toactivepair, Active(2.7f0), Active(3.1))
    @test res[1][1] ≈ 3.1f0
    @test res[1][2] ≈ 2.700000047683716

    x = Float32[2.7f0]
    dx = Float32[0.0f0]
    y = Float64[3.1]
    dy = Float64[0.0]

    Enzyme.autodiff(Reverse, tovectorpair, Duplicated(x, dx), Duplicated(y, dy))
    @test dx[1] ≈ 3.1f0
    @test dy[1] ≈ 2.700000047683716

    x = Float32[2.7f0]
    dx = Float32[0.0f0]
    dx2 = Float32[0.0f0]
    y = Float64[3.1]
    dy = Float64[0.0]
    dy2 = Float64[0.0]

    res = Ref(0.0)
    dres = Ref(1.0)
    dres2 = Ref(3.0)

    Enzyme.autodiff(Reverse, toactivepair!, BatchDuplicated(res, (dres, dres2)), BatchDuplicated(x, (dx, dx2)), BatchDuplicated(y, (dy, dy2)))

    @test dx[1] ≈ 3.1f0
    @test dy[1] ≈ 2.700000047683716

    @test dx2[1] ≈ 3.1f0 * 3
    @test dy2[1] ≈ 2.700000047683716 * 3


    x = Float32[2.7f0]
    dx = Float32[0.0f0]
    dx2 = Float32[0.0f0]
    y = Float64[3.1]
    dy = Float64[0.0]
    dy2 = Float64[0.0]

    res = Ref(0.0)
    dres = Ref(1.0)
    dres2 = Ref(3.0)

    Enzyme.autodiff(Reverse, tovectorpair!, BatchDuplicated(res, (dres, dres2)), BatchDuplicated(x, (dx, dx2)), BatchDuplicated(y, (dy, dy2)))

    @test dx[1] ≈ 3.1f0
    @test dy[1] ≈ 2.700000047683716

    @test dx2[1] ≈ 3.1f0 * 3
    @test dy2[1] ≈ 2.700000047683716 * 3

end

@testset "Forward Unstable newstructt" begin
    res = Enzyme.autodiff(Forward, toactivepair, Duplicated(2.7f0, 2.0f0), Duplicated(3.1, 3.0))
    @test res[1] ≈ 2.7f0 * 3.0 + 2.0f0 * 3.1
    res = Enzyme.autodiff(Forward, toactivepair, BatchDuplicated(2.7f0, (2.0f0, 5.0f0)), BatchDuplicated(3.1, (3.0, 7.0)))
    @test res[1][1] ≈ 2.7f0 * 3.0 + 2.0f0 * 3.1
    @test res[1][2] ≈ 2.7f0 * 7.0 + 5.0f0 * 3.1
end

struct InsFwdNormal1{T <: Real}
    σ::T
end

struct InsFwdNormal2{T <: Real}
    σ::T
end

insfwdlogpdf(d, x) = d.σ

function insfwdfunc(x)
    dists = [InsFwdNormal1{Float64}(1.0), InsFwdNormal2{Float64}(1.0)]
    return sum(Base.Fix2(insfwdlogpdf, x), dists)
end

@testset "Forward Batch Constant insertion" begin
    res = Enzyme.gradient(Enzyme.Forward, insfwdfunc, [0.5, 0.7])[1]
    @test res ≈ [0.0, 0.0]
end

function use(x)
    return use(x[1]) * use(x[2])
end
function use(x::Vector{Float64})
    return @inbounds x[1]
end
function tupq(x, y)
    res = (Base.inferencebarrier(x), y)
    return use(res)::Float64
end

@testset "Static Activity Tuple Construction" begin
    x = [2.0]
    y = [3.0]
    dy = [0.0]

    Enzyme.autodiff(Reverse, tupq, Const(x), Duplicated(y, dy))
    @test x == [2.0]
    @test y == [3.0]
    @test dy ≈ [2.0]

    dy1, dy2 = [0.0], [0.0]
    Enzyme.autodiff(Reverse, tupq, Const(x), BatchDuplicated(y, (dy1, dy2)))
    @test dy1 ≈ [2.0]
    @test dy2 ≈ [2.0]
    @test x == [2.0]

    x = [2.0]
    y = [3.0]
    dy = [0.0]
    Enzyme.autodiff(set_runtime_activity(Reverse), tupq, Const(x), Duplicated(y, dy))

    @test x ≈ [2.0]
    @test y ≈ [3.0]
    @test dy ≈ [2.0]
end

usef(t) = t[1] * t[2]
tupf(a, b) = usef((Base.inferencebarrier(a), b))::Float64

scale_copy(W, M, B) = (y = copy(B); y .*= M[1, 1]; y)
splat_call(f, xs...) = f(xs...)

@testset "Forward Tuple Construction with a constant element" begin
    # Without runtime activity, the shadow of a constant element of a boxed tuple was
    # its primal, which code reading it back took as its tangent.
    x = [2.0]
    y = [3.0]
    @test autodiff(Forward, tupq, Const(x), Duplicated(y, [5.0]))[1] ≈ 10.0
    res = autodiff(Forward, tupq, Const(x), BatchDuplicated(y, ([5.0], [7.0])))[1]
    @test res[1] ≈ 10.0
    @test res[2] ≈ 14.0
    @test autodiff(set_runtime_activity(Forward), tupq, Const(x), Duplicated(y, [5.0]))[1] ≈ 10.0
    @test autodiff(Forward, tupq, Duplicated(x, [1.0]), Duplicated(y, [5.0]))[1] ≈ 13.0
    @test x == [2.0]
    @test y == [3.0]

    @test autodiff(Forward, tupf, Const(2.0), Duplicated(3.0, 5.0))[1] ≈ 10.0

    # A type in the varargs makes Julia box the vararg tuple: the tangent of copy(B)
    # started from B's values.
    M = [3.5 0.2; 0.4 3.2]
    B = [0.3, -0.7]
    dM = [1.0 0.0; 0.0 0.0]
    @testset for W in (Vector, Matrix)
        @test autodiff(
            Forward, splat_call, Duplicated, Const(scale_copy), Const(W),
            Duplicated(M, dM), Const(B)
        )[1] ≈ B
    end
    res = autodiff(
        Forward, splat_call, BatchDuplicated, Const(scale_copy), Const(Vector),
        BatchDuplicated(M, (dM, 2 .* dM)), Const(B)
    )[1]
    @test res[1] ≈ B
    @test res[2] ≈ 2 .* B
    @test B == [0.3, -0.7]
end

@noinline function setone(rany)
    rany[] = 1.0
    return nothing
end

function typeunstable_constant_shadow()
    rany = Ref{Any}()
    setone(rany)
    return rany[]
end

@testset "Zero type unstable shadow" begin
    fwd, _ = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(typeunstable_constant_shadow)}, Active{Float64})
    _, _, shad = fwd(Const(typeunstable_constant_shadow))
end

kwcallee(x; saveat) = x + saveat # callee takes a keyword argument
typeunstable_kwloss(x, r) = kwcallee(x; saveat = r[])

@testset "Inactive argument to new struct" begin
    @test Enzyme.gradient(Enzyme.Reverse, typeunstable_kwloss, 2.7, Enzyme.Const(Base.RefValue{Any}(3.1)))[1] ≈ 1.0
end

@noinline newstruct_runtime_any()::Any = Base.inferencebarrier(Ref(1.0))

mutable struct NewstructConstField{T}
    v::Float64
    inner::T
end

function newstruct_const_active_field(x)
    w = NewstructConstField(0.0, newstruct_runtime_any())
    w.v = sum(abs2, x)
    return w.v
end

@testset "Runtime newstruct with constant active-typed field" begin
    g = Enzyme.gradient(
        set_runtime_activity(Reverse), newstruct_const_active_field, [3.0, 1.0]
    )[1]
    @test g ≈ [6.0, 2.0]
end

@noinline mutwrap_runtime_any()::Any = Base.inferencebarrier(Ref(1.0))

mutable struct MutWrapGeneric{T}
    v::Float64
    inner::T
end

@noinline mutwrap_use(w, x) = w.v * @inbounds x[1]

function mutwrap_generic_call(x)
    w = MutWrapGeneric(0.0, mutwrap_runtime_any())
    w.v = x[2]
    f = Base.inferencebarrier(mutwrap_use)
    return (f(w, x))::Float64
end

@testset "Mutable runtime newstruct shadow passed to generic call" begin
    g = Enzyme.gradient(
        set_runtime_activity(Reverse), mutwrap_generic_call, [3.0, 5.0]
    )[1]
    @test g ≈ [5.0, 3.0]
end

# ODEProblem-shaped immutable struct, parameterized by `iip`.
struct Prob3246{iip, U, T, P}
    u0::U      # inactive array
    tspan::T   # inactive isbits tuple
    p::P       # active array
end
Prob3246{iip}(u0, tspan, p) where {iip} =
    Prob3246{iip, typeof(u0), typeof(tspan), typeof(p)}(u0, tspan, p)

@noinline build_3246(u0, tspan, p, flag) = Prob3246{flag}(u0, tspan, p)

function loss_3246(p, flag)
    return sum(abs2, build_3246([1.0, 2.0], (0.0, 1.0), p, flag).p)
end

@testset "Issue 3246 HVP with runtime activity" begin
    RA_R = Enzyme.set_runtime_activity(Enzyme.Reverse)
    RA_F = Enzyme.set_runtime_activity(Enzyme.Forward)

    FLAG = Ref(true)
    runtime_iip() = FLAG[]

    grad(x) = Enzyme.gradient(RA_R, p -> loss_3246(p, runtime_iip()), x)[1]

    x0 = [1.0, 2.0, 3.0]
    v = [1.0, 0.0, 0.0]

    res = Enzyme.autodiff(RA_F, Enzyme.Const(grad), Enzyme.Duplicated(x0, v))
    @test res[1] ≈ [2.0, 0.0, 0.0]
end

struct TypeUnstableGetfieldBox{T1, T2}
    a::T1
    b::T2
end

@noinline function getfield_unstable_fn(x, idx)
    box = TypeUnstableGetfieldBox(1.0, x)
    val = getfield(box, idx)
    return val[1] * val[2]
end

@testset "Forward type-unstable getfield" begin
    idx = Base.inferencebarrier(2)
    res = Enzyme.autodiff(set_runtime_activity(Forward), getfield_unstable_fn, Duplicated([2.0, 3.0], [1.0, 0.0]), Const(idx))
    @test res[1] ≈ 3.0
end

struct MiniProblem3280{U, P, K}
    u0::U
    tspan::Tuple{Float64, Float64}
    p::P
    kwargs::K
end

function loss_3280(p)
    prob = MiniProblem3280([1.0], (0.0, 1.0), p, pairs((;)))
    active_field = Enzyme.Compiler.idx_jl_getfield_aug(
        Val(NamedTuple{(1,)}), prob, Val{2}, Val(false)
    )
    return sum(abs2, active_field)
end

@testset "idx_jl_getfield_aug calling convention (Issue 3280 reproducer)" begin
    p = [0.5]
    dp = zero(p)
    Enzyme.autodiff(
        set_runtime_activity(Reverse), Enzyme.Const(loss_3280), Enzyme.Active,
        Enzyme.Duplicated(p, dp)
    )
    @test dp ≈ [1.0]
end

mutable struct SetpropertyBox
    x::Vector{Float64}
end

function loss_setproperty_mwe(x)
    box = SetpropertyBox(zeros(length(x)))
    setproperty!(Base.inferencebarrier(box), Base.inferencebarrier(:x), x)
    return sum(abs2, box.x)
end

@testset "Forward type-unstable setproperty! with runtime activity" begin
    @test Enzyme.autodiff(
        Enzyme.Forward,
        Enzyme.Const(loss_setproperty_mwe),
        Enzyme.Duplicated([0.5], [1.0]),
    ) == (1.0,)

    @test Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Forward),
        Enzyme.Const(loss_setproperty_mwe),
        Enzyme.Duplicated([0.5], [1.0]),
    ) == (1.0,)
end

# Issue 3555: `setfield!(obj, fld, val)` returns `val`, so the shadow of a
# type-unstable `setproperty!` whose return value is used must be the shadow of
# `val`, not the primal result.  Returning the primal made width 1 silently
# wrong and, at width >= 2, built the `[N x ptr]` shadow out of the primal call
# before that call was emitted ("Instruction does not dominate all uses").
mutable struct SetpropertyRetBox3555
    u::Vector{Float64}
    t::Float64
end

@noinline setit_3555!(b::SetpropertyRetBox3555, name::Symbol, v) = setproperty!(b, name, v)

function loss_3555(v::Vector{Float64})
    b = SetpropertyRetBox3555(zeros(length(v)), 0.0)
    r = setit_3555!(b, :u, v)  # r === v
    return sum(r) + sum(b.u)   # == 2 * sum(v)
end

@testset "Issue 3555 forward type-unstable setproperty! with used return" begin
    v = [1.0, 2.0]

    @test Enzyme.autodiff(
        Enzyme.Forward,
        Enzyme.Const(loss_3555),
        Enzyme.Duplicated(copy(v), [1.0, 0.0]),
    )[1] ≈ 2.0

    @test Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Forward),
        Enzyme.Const(loss_3555),
        Enzyme.Duplicated(copy(v), [1.0, 0.0]),
    )[1] ≈ 2.0

    res = Enzyme.autodiff(
        Enzyme.Forward,
        Enzyme.Const(loss_3555),
        Enzyme.BatchDuplicated(copy(v), ([1.0, 0.0], [0.0, 1.0])),
    )[1]
    @test res[1] ≈ 2.0
    @test res[2] ≈ 2.0

    dv = zeros(2)
    Enzyme.autodiff(Reverse, Enzyme.Const(loss_3555), Active, Duplicated(copy(v), dv))
    @test dv ≈ [2.0, 2.0]

    dv1 = zeros(2)
    dv2 = zeros(2)
    Enzyme.autodiff(
        Reverse, Enzyme.Const(loss_3555), Active, BatchDuplicated(copy(v), (dv1, dv2))
    )
    @test dv1 ≈ [2.0, 2.0]
    @test dv2 ≈ [2.0, 2.0]
end

function loss_3555_retonly(v::Vector{Float64})
    b = SetpropertyRetBox3555(zeros(length(v)), 0.0)
    r = setit_3555!(b, :u, v)
    return sum(r)
end

@noinline function setit_3555_inner!(b::SetpropertyRetBox3555, name::Symbol, v)
    r = setproperty!(b, name, v)
    return sum(r)::Float64
end

function loss_3555_inner(v::Vector{Float64})
    b = SetpropertyRetBox3555(zeros(length(v)), 0.0)
    return setit_3555_inner!(b, :u, v)
end

@testset "Issue 3555 reverse type-unstable setproperty! with used return" begin
    v = [1.0, 2.0]

    @test Enzyme.autodiff(
        Enzyme.Forward,
        Enzyme.Const(loss_3555_retonly),
        Enzyme.Duplicated(copy(v), [1.0, 0.0]),
    )[1] ≈ 1.0

    dv = zeros(2)
    Enzyme.autodiff(
        Reverse, Enzyme.Const(loss_3555_retonly), Active, Duplicated(copy(v), dv)
    )
    @test dv ≈ [1.0, 1.0]

    dv = zeros(2)
    Enzyme.autodiff(
        Reverse, Enzyme.Const(loss_3555_inner), Active, Duplicated(copy(v), dv)
    )
    @test dv ≈ [1.0, 1.0]
end

# Issue 3425: an `Active` return whose inferred type is abstract routes combined
# reverse mode through the split (augmented forward + adjoint) path.  For a batched
# call the return annotation handed to that path must carry the batch width,
# otherwise the caller-side ABI reserves a single shadow slot while the generated
# adjoint writes `width` of them, smashing the caller's gcframe.
@noinline unstable_tuple_3425(p) = Base.inferencebarrier((p[1], p[2]))
unstable_batch_3425(p) = (y = unstable_tuple_3425(p); y[1]^2 + y[2]^2)

@testset "Issue 3425 batched abstract active return" begin
    p = [1.0, 2.0]
    for width in 1:3
        dps = Tuple([zero(p) for _ in 1:width])
        arg = width == 1 ? Duplicated(p, dps[1]) : BatchDuplicated(p, dps)
        Enzyme.autodiff(Reverse, unstable_batch_3425, Active, arg)
        for dp in dps
            @test dp ≈ [2.0, 4.0]
        end
    end
end

batched_uninferred_target(x) = (2 .* x,)
batched_uninferred_return(x) = Base.invokelatest(batched_uninferred_target, x)

@testset "Batched forward concrete annotation with uninferred return" begin
    x = [1.0, 2.0]
    dx1 = ones(2)
    dx2 = fill(3.0, 2)
    return_activity = BatchDuplicated{Tuple{Vector{Float64}}, 2}
    result = Enzyme.autodiff(
        Enzyme.set_runtime_activity(Forward), Const(batched_uninferred_return),
        return_activity, BatchDuplicated(x, (dx1, dx2))
    )
    @test result[1][1][1] == [2.0, 2.0]
    @test result[1][2][1] == [6.0, 6.0]
end

mutable struct RTSetfieldSeedBox
    v::Any
end

# The runtime setfield rules run when jl_f_setfield is differentiated directly,
# e.g. inside setproperty!(::RefValue{Float64}, ::Symbol, ::Any) once that call
# is not routed through the runtime-generic path. The shadow field is the
# adjoint slot of the stored value: it may already hold a seed from the caller,
# which only the reverse rule may consume and clear.
@testset "Runtime setfield keeps the shadow seed" begin
    aug = Enzyme.Compiler.rt_jl_setfield_aug
    rev = Enzyme.Compiler.rt_jl_setfield_rev

    dout = Ref(1.0)
    dval = Ref(0.0)
    aug(dout, :x, Val(false), 4.0, dval)
    @test dout[] == 1.0
    rev(dout, :x, Val(false), 4.0, dval)
    @test dval[] == 1.0
    @test dout[] == 0.0

    # A constant store lets nothing flow, but still overwrites the slot.
    dout = Ref(1.0)
    aug(dout, :x, Val(true), 4.0, nothing)
    @test dout[] == 1.0
    rev(dout, :x, Val(true), 4.0, nothing)
    @test dout[] == 0.0

    # An untyped field only needs a fresh zero when it holds another type.
    dbox = RTSetfieldSeedBox(nothing)
    aug(dbox, :v, Val(false), 4.0, Ref(0.0))
    @test dbox.v === 0.0
    dbox = RTSetfieldSeedBox(2.0)
    aug(dbox, :v, Val(false), 4.0, Ref(0.0))
    @test dbox.v === 2.0

    # That fresh zero is what the reverse of a later read of the field
    # accumulates into: rt_jl_getfield_rev takes the activity of the slot from
    # the type of the value it currently holds, so a slot still holding the
    # previous `nothing` would drop the adjoint and leave nothing for the
    # store's reverse to pass on.
    getrev = Enzyme.Compiler.rt_jl_getfield_rev
    dbox = RTSetfieldSeedBox(nothing)
    dval = Ref(0.0)
    aug(dbox, :v, Val(false), 4.0, dval)
    getrev(dbox, Ref(1.0), Val{:v}, Val(false))
    @test dbox.v === 1.0
    rev(dbox, :v, Val(false), 4.0, dval)
    @test dval[] == 1.0
    @test dbox.v === 0.0
end

sum_log(x) = sum(log, x)

function sum_log_gradient!(dx, x)
    Enzyme.autodiff(Reverse, sum_log, Active, Duplicated(x, dx))
    return nothing
end

@testset "Function argument passed through mapreduce" begin
    # `sum(log, x)` passes `log` through `Base._mapreduce_dim`, which must inline,
    # otherwise it is invoked despecialized on `log::Function`, dynamically.
    x = [0.5, 2.0, 4.0]
    dx = zero(x)
    sum_log_gradient!(dx, x)
    @test dx ≈ 1 ./ x
    @test (@allocated sum_log_gradient!(dx, x)) == 0
end

struct SavedScoreInputs
    data::Vector{Float64}
    scale::Any
    offset::Float64
end

struct SavedScoreCall
    inputs::SavedScoreInputs
    score::Any
end

@noinline saved_score(t::SavedScoreInputs, x) = (t.scale * x + t.data[1] * x + t.offset)::Float64
(f::SavedScoreCall)(x) = f.score(f.inputs, x[1])::Float64

function score_with_active_fields(x, score)
    t = SavedScoreInputs(x, 2.0, x[1])
    return score[](t, x[1])::Float64
end

@testset "Boxing captured fields at a dynamic call" begin
    x = [0.4]
    dx = zero(x)
    inputs = SavedScoreInputs([3.0], 2.0, 1.0)
    f = SavedScoreCall(inputs, saved_score)
    _, value = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dx))
    @test value ≈ 3.0
    @test dx ≈ [5.0]
    @test inputs.data == [3.0]

    # The same record has active fields when constructed from the input.
    dx .= 0.0
    _, value = autodiff(ReverseWithPrimal, Const(score_with_active_fields), Active, Duplicated(x, dx), Const(Ref{Any}(saved_score)))
    @test value ≈ 1.36
    @test dx ≈ [3.8]
end

struct BatchColumn
    values::Vector{Float64}
end

struct BatchScore{N}
    weights::Vector{Float64}
    columns::NTuple{N, BatchColumn}
end

struct BatchNode{F}
    f::F
end

struct BatchDensity{B}
    batches::B
end

@noinline function batch_score(arrays, s::BatchScore)
    r = arrays[1][1]
    total = 0.0
    for i in eachindex(s.weights)
        total += s.weights[i] * abs2(s.columns[1].values[i] - r * s.columns[end].values[i])
    end
    return total
end

# The first node's function is a `UnionAll`, so its result, and with it the call to
# `batch_score`, is dispatched at run time. Julia boxes the record of constant columns
# for that call with one copy from inside the tuple, which is passed by reference.
@noinline function evaluate_batches(batches::Tuple, x)
    arrays = (batches[1].f(x),)
    return batch_score(arrays, batches[3])::Float64
end

batch_density(d::BatchDensity, x) = evaluate_batches(d.batches, x)

batch_record() = BatchScore([0.5, 0.25, 2.0], (BatchColumn([1.0, -2.0, 0.5]), BatchColumn([0.3, 0.7, -1.1])))

@testset "Boxing a constant record copied from inside a tuple at a dynamic call" begin
    d = BatchDensity((BatchNode{UnionAll}(Vector), batch_record(), batch_record()))
    x = [0.3, 0.2]
    dx = zero(x)
    _, value = autodiff(ReverseWithPrimal, batch_density, Active, Const(d), Duplicated(x, dx))
    s = batch_record()
    w, a, b = s.weights, s.columns[1].values, s.columns[2].values
    @test value ≈ sum(w .* abs2.(a .- x[1] .* b))
    @test dx ≈ [sum(-2 .* w .* b .* (a .- x[1] .* b)), 0.0]
    # The callee saw the box as active, with the constant columns as their own shadow,
    # and accumulated its derivatives into them.
    @test d.batches[3].weights == w
    @test d.batches[3].columns[1].values == a
    @test d.batches[3].columns[2].values == b
end

# A value of one of several wrapper types, more than Julia splits a call for. It makes a box for each wrapper and merges them.
struct ChoiceData
    k::Int
    weights::Vector{Float64}
end
struct ChoiceWrapper{S}
    data::ChoiceData
    place::Int32
end
@noinline choice_sum(w::ChoiceWrapper{S}, x) where {S} = S * sum(w.data.weights[i] * x[i]^2 for i in 1:(w.data.k + w.place))
choice_wrap(d, c) =
    c == 1 ? ChoiceWrapper{1}(d, Int32(1)) : c == 2 ? ChoiceWrapper{2}(d, Int32(1)) : c == 3 ? ChoiceWrapper{3}(d, Int32(0)) :
    c == 4 ? ChoiceWrapper{4}(d, Int32(1)) : ChoiceWrapper{5}(d, Int32(0))
@noinline choice_objective(d::ChoiceData, x, c) = choice_sum(choice_wrap(d, c), x)::Float64

@testset "Merged boxes of a constant record at a dynamic call, wrapper $c" for c in 1:5
    d = ChoiceData(1, [2.0, 3.0])
    x = [0.5, -1.5]
    want = 2c .* d.weights .* x .* [1, c in (3, 5) ? 0 : 1]
    dx = zero(x)
    autodiff(Reverse, choice_objective, Active, Const(d), Duplicated(x, dx), Const(c))
    @test dx == want
    @test d.weights == [2.0, 3.0]
    dx1, dx2 = zero(x), zero(x)
    autodiff(Reverse, choice_objective, Active, Const(d), BatchDuplicated(x, (dx1, dx2)), Const(c))
    @test dx1 == want && dx2 == want
    @test d.weights == [2.0, 3.0]
    @test only(autodiff(Forward, choice_objective, Const(d), Duplicated(x, [1.0, 2.0]), Const(c))) == want[1] + 2 * want[2]
    # The record can have a derivative, too.
    dd, dx = ChoiceData(1, zeros(2)), zero(x)
    autodiff(Reverse, choice_objective, Active, Duplicated(d, dd), Duplicated(x, dx), Const(c))
    @test dx == want
    @test dd.weights == c .* x .^ 2 .* [1, c in (3, 5) ? 0 : 1]
end

# `mul!` wraps a constant symmetric matrix again before it calls the general product.
choice_product(x, Z) = (C = view(zeros(1, 3), :, :); mul!(C, reshape(x, 1, :), Z); C[1, 2])
@testset "A row times a constant $W of a sparse matrix" for W in (Symmetric, Hermitian)
    Z = W(sparse([1, 1, 2, 3], [1, 2, 2, 3], [2.0, 4.0, 3.0, -1.0]))
    x = [1.0, 2.0, 3.0]
    dx = zero(x)
    autodiff(Reverse, choice_product, Active, Duplicated(x, dx), Const(Z))
    @test dx == [4.0, 3.0, 0.0]
    @test nonzeros(parent(Z)) == [2.0, 4.0, 3.0, -1.0]
end

struct SlotScale
    k::Int
    weights::Vector{Float64}
end

# Receives its argument by reference, so the stack slot that holds the `Const`
# argument below is kept in memory rather than split into registers.
@noinline slot_scale(s::SlotScale, x) = s.weights[s.k] * x[s.k]

struct SlotCurves
    midpoint::Vector{Float64}
    kappa::Vector{Float64}
end

struct SlotChain
    scale::SlotScale
    curves::SlotCurves
end

@noinline function slot_walk(curves::SlotCurves, x, s)
    total = 0.0
    for i in eachindex(x)
        total += (s * curves.midpoint[i] - x[i])^2 + curves.kappa[i] * x[i]
    end
    return total
end

# `inferencebarrier` makes the call to `slot_walk` dynamic, and Julia boxes
# `c.curves` for it with one copy from the stack slot that holds the `Const`
# argument `c` (`.innerparm`).
slot_objective(c::SlotChain, x) =
    slot_walk(c.curves, x, Base.inferencebarrier(slot_scale(c.scale, x)))::Float64

slot_chain() = SlotChain(SlotScale(1, [2.0]), SlotCurves([-3.0, -2.0, -1.0], [0.1, 0.2, 0.3]))

@testset "Boxing a field of a Const argument from its stack slot at a dynamic call" begin
    x = [0.3, -0.2, 0.7]
    m, k = slot_chain().curves.midpoint, slot_chain().curves.kappa
    s = 2.0 * x[1]
    r = s .* m .- x
    value = sum(abs2, r) + sum(k .* x)
    grad = 2 .* (-r) .+ k
    grad[1] += 2 * 2.0 * sum(r .* m)
    unchanged(c) = c.curves.midpoint == m && c.curves.kappa == k && c.scale.weights == [2.0]

    # The callee saw the box as active, with the constant curves as their own
    # shadow: Reverse added its derivatives into them and Forward took their
    # values as tangents.
    c = slot_chain()
    dx = zero(x)
    _, v = autodiff(ReverseWithPrimal, slot_objective, Active, Const(c), Duplicated(x, dx))
    @test v ≈ value
    @test dx ≈ grad
    @test unchanged(c)

    c = slot_chain()
    dx1, dx2 = zero(x), zero(x)
    autodiff(Reverse, slot_objective, Active, Const(c), BatchDuplicated(x, (dx1, dx2)))
    @test dx1 ≈ grad
    @test dx2 ≈ grad
    @test unchanged(c)

    # Split mode moves the stack slot to the heap for the reverse pass.
    c = slot_chain()
    dx = zero(x)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(slot_objective)}, Active,
        Const{SlotChain}, Duplicated{Vector{Float64}},
    )
    tape, v, _ = fwd(Const(slot_objective), Const(c), Duplicated(x, dx))
    rev(Const(slot_objective), Const(c), Duplicated(x, dx), 1.0, tape)
    @test v ≈ value
    @test dx ≈ grad
    @test unchanged(c)

    c = slot_chain()
    @test autodiff(Forward, slot_objective, Const(c), Duplicated(x, [1.0, 0.0, 0.0]))[1] ≈ grad[1]
    @test unchanged(c)

    c = slot_chain()
    d = autodiff(Forward, slot_objective, Const(c), BatchDuplicated(x, ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])))[1]
    @test d[1] ≈ grad[1]
    @test d[2] ≈ grad[2]
    @test unchanged(c)
end

struct Box4266
    u::Vector{Float64}
    n::Int
end

mutable struct Mut4266
    x::Float64
    y::Int
end

mutable struct MutAny4266
    x::Float64
    y::Any
end

struct ActiveBox4266
    x::Float64
    n::Int
end

struct AnyBox4266
    x::Any
    n::Int
end

@noinline get_field_4266(s, name) = getfield(s, name)

# Whether `x` is a `T` or holds one in a field, like a tape does: a tape with
# garbage collected values is a `NamedTuple`.
tape_holds_4266(x, ::Type{T}) where {T} =
    x isa T || any(i -> isdefined(x, i) && tape_holds_4266(getfield(x, i), T), 1:nfields(x))

@noinline function getfield_gc_box_4266(x::Vector{Float64}, s::Symbol)
    b = Box4266(2.0 .* x, 1)
    return getfield(b, s)
end

@noinline function nthfield_gc_box_4266(x::Vector{Float64}, i::Int)
    b = Box4266(2.0 .* x, 1)
    return getfield(b, i)
end

const FIELD_4266 = Ref{Any}(:u)
const MUT_FIELD_4266 = Ref{Any}(:x)

function getproperty_gc_box_4266(x::Vector{Float64})
    b = Box4266(2.0 .* x, 1)
    y = getproperty(b, FIELD_4266[])::Vector{Float64}
    return sum(y)
end

function get_boxed_struct_4266(x::Vector{Float64})
    return sum(get_field_4266(Box4266(2.0 .* x, 1), FIELD_4266[])::Vector{Float64})
end

function get_active_box_4266(x::Float64)
    return (get_field_4266(ActiveBox4266(2.0 * x, 1), MUT_FIELD_4266[])::Float64) * 3.0
end

function get_any_box_4266(x::Vector{Float64})
    return sum(get_field_4266(AnyBox4266(2.0 .* x, 1), MUT_FIELD_4266[])::Vector{Float64})
end

function get_any_box_float_4266(x::Float64)
    return (get_field_4266(AnyBox4266(2.0 * x, 1), MUT_FIELD_4266[])::Float64) * 3.0
end

function get_const_obj_4266(x::Float64, cm::Mut4266, sym::Symbol)
    return x * (get_field_4266(cm, sym)::Float64)
end

@noinline get_through_4266(s, name) = get_field_4266(s, name)
function get_both_4266(read_field, x, a, b, name)
    return x * (read_field(a, name)::Float64) * (read_field(b, name)::Float64)
end

@noinline function get_mut_load_4266(arr::Vector{Mut4266}, name)
    m = arr[1]
    arr[1] = Mut4266(0.0, 0)
    return getfield(m, name)
end

@noinline function get_mut_any_load_4266(arr::Vector{MutAny4266}, name)
    m = arr[1]
    arr[1] = MutAny4266(0.0, nothing)
    return getfield(m, name)
end

function call_mut_load_4266(arr::Vector{Mut4266})
    return (get_mut_load_4266(arr, MUT_FIELD_4266[])::Float64) * 3.0
end

@noinline function store_mut_load_4266!(out::Vector{Any}, arr::Vector{Mut4266}, name)
    m = arr[1]
    arr[1] = Mut4266(0.0, 0)
    out[1] = getfield(m, name)
    return nothing
end

function call_store_mut_load_4266(arr::Vector{Mut4266})
    out = Vector{Any}(undef, 1)
    store_mut_load_4266!(out, arr, MUT_FIELD_4266[])
    return (out[1]::Float64) * 2.5
end

@noinline function get_union_4266(cond::Bool, arr::Vector{Mut4266}, x::Vector{Float64}, name)
    obj = if cond
        m = arr[1]
        arr[1] = Mut4266(0.0, 0)
        m
    else
        Box4266(2.0 .* x, 1)
    end
    return getfield(obj, name)
end

@testset "Issue 4266 getfield/nthfield reverse rules and diffuse" begin
    x = [1.0, 2.0, 3.0]

    dx = zero(x)
    fwd, rev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(getfield_gc_box_4266)},
        Duplicated,
        Duplicated{Vector{Float64}},
        Const{Symbol},
    )
    tape, prim, shad = fwd(Const(getfield_gc_box_4266), Duplicated(x, dx), Const(:u))
    @test prim == [2.0, 4.0, 6.0]
    shad .= 1.0
    rev(Const(getfield_gc_box_4266), Duplicated(x, dx), Const(:u), tape)
    @test dx ≈ [2.0, 2.0, 2.0]

    dx = zero(x)
    fwd2, rev2 = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(nthfield_gc_box_4266)},
        Duplicated,
        Duplicated{Vector{Float64}},
        Const{Int},
    )
    tape2, prim2, shad2 = fwd2(Const(nthfield_gc_box_4266), Duplicated(x, dx), Const(1))
    @test prim2 == [2.0, 4.0, 6.0]
    shad2 .= 1.0
    rev2(Const(nthfield_gc_box_4266), Duplicated(x, dx), Const(1), tape2)
    @test dx ≈ [2.0, 2.0, 2.0]

    dx = zero(x)
    Enzyme.autodiff(Reverse, getproperty_gc_box_4266, Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 2.0, 2.0]

    dx = zero(x)
    Enzyme.autodiff(Reverse, get_boxed_struct_4266, Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 2.0, 2.0]

    # Statically non-active struct fields skip the reverse getfield call and tape
    # (preserving Enzyme#4104: the GC box shadow is not kept for reverse).
    gfwd, grev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(get_field_4266)},
        Duplicated,
        Duplicated{Box4266},
        Const{Symbol},
    )
    sb = Box4266(copy(x), 1)
    dsb = Box4266(zero(x), 0)
    gtape, gprim, gshad = gfwd(Const(get_field_4266), Duplicated(sb, dsb), Const(:u))
    @test gprim === sb.u
    @test gshad === dsb.u
    @test !tape_holds_4266(gtape, Box4266)
    gshad .= 1.0
    grev(Const(get_field_4266), Duplicated(sb, dsb), Const(:u), gtape)
    @test dsb.u ≈ [1.0, 1.0, 1.0]

    # Active-field immutable box and two-field Any-typed GC box (both Vector and Float64)
    @test Enzyme.autodiff(Reverse, get_active_box_4266, Active, Active(4.0))[1][1] ≈ 6.0
    dx = zero(x)
    Enzyme.autodiff(Reverse, get_any_box_4266, Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 2.0, 2.0]
    @test Enzyme.autodiff(Reverse, get_any_box_float_4266, Active, Active(4.0))[1][1] ≈ 6.0

    # Overwritten load with active field: diffuse must cache the loaded shadow
    m0 = Mut4266(2.0, 1)
    dm0 = Mut4266(0.0, 0)
    arr = [m0]
    darr = [dm0]
    Enzyme.autodiff(Reverse, call_mut_load_4266, Active, Duplicated(arr, darr))
    @test dm0.x ≈ 3.0

    m0 = Mut4266(2.0, 1)
    dm0 = Mut4266(0.0, 0)
    arr = [m0]
    darr = [dm0]
    Enzyme.autodiff(Reverse, call_store_mut_load_4266, Active, Duplicated(arr, darr))
    @test dm0.x ≈ 2.5

    m0 = Mut4266(2.0, 1)
    dm0 = Mut4266(0.0, 0)
    arr = [m0]
    darr = [dm0]
    mfwd, mrev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(get_mut_load_4266)},
        Duplicated,
        Duplicated{Vector{Mut4266}},
        Const{Int},
    )
    mtape, mprim, mshad = mfwd(Const(get_mut_load_4266), Duplicated(arr, darr), Const(1))
    @test mprim == 2.0
    mshad[] = 4.0
    mrev(Const(get_mut_load_4266), Duplicated(arr, darr), Const(1), mtape)
    @test dm0.x ≈ 4.0

    # Union of non-active GC box and active overwritten-load mutable struct
    ufwd, urev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(get_union_4266)},
        Duplicated,
        Const{Bool},
        Duplicated{Vector{Mut4266}},
        Duplicated{Vector{Float64}},
        Const{Symbol},
    )
    m0 = Mut4266(5.0, 1)
    dm0 = Mut4266(0.0, 0)
    dx = zero(x)
    utape1, uprim1, ushad1 = ufwd(Const(get_union_4266), Const(true), Duplicated([m0], [dm0]), Duplicated(x, dx), Const(:x))
    @test uprim1 == 5.0
    ushad1[] = 7.0
    urev(Const(get_union_4266), Const(true), Duplicated([m0], [dm0]), Duplicated(x, dx), Const(:x), utape1)
    @test dm0.x ≈ 7.0
    @test dx == [0.0, 0.0, 0.0]

    m0 = Mut4266(5.0, 1)
    dm0 = Mut4266(0.0, 0)
    dx = zero(x)
    utape2, uprim2, ushad2 = ufwd(Const(get_union_4266), Const(false), Duplicated([m0], [dm0]), Duplicated(x, dx), Const(:u))
    @test uprim2 == [2.0, 4.0, 6.0]
    ushad2 .= 1.0
    urev(Const(get_union_4266), Const(false), Duplicated([m0], [dm0]), Duplicated(x, dx), Const(:u), utape2)
    @test dx ≈ [2.0, 2.0, 2.0]
    @test dm0.x == 0.0

    # Constant object skips reverse safely (two-field struct so getfield stays dynamic)
    cfwd, crev = Enzyme.autodiff_thunk(
        set_runtime_activity(ReverseSplitWithPrimal),
        Const{typeof(get_field_4266)},
        Duplicated,
        Const{MutAny4266},
        Const{Symbol},
    )
    cm_any = MutAny4266(2.0, nothing)
    ctape, cprim, cshad = cfwd(Const(get_field_4266), Const(cm_any), Const(:x))
    @test cprim == 2.0
    @test !tape_holds_4266(ctape, MutAny4266)
    crev(Const(get_field_4266), Const(cm_any), Const(:x), ctape)
    @test cm_any.x == 2.0

    cm = Mut4266(2.5, 1)
    @test Enzyme.autodiff(Reverse, get_const_obj_4266, Active, Active(3.0), Const(cm), Const(:x))[1][1] ≈ 2.5

    # The same reader needs a shadow at just one of its two calls.
    for read_field in (get_field_4266, get_through_4266)
        m = Mut4266(4.0, 1)
        dm = Mut4266(1.0, 0)
        dxs = autodiff(
            Reverse, get_both_4266, Active, Const(read_field), Active(3.0), Const(cm), Duplicated(m, dm), Const(:x),
        )[1]
        @test dxs[2] == 2.5 * 4.0
        @test dm.x == 1.0 + 3.0 * 2.5
        @test cm.x == 2.5 && m.x == 4.0
    end

    # Batched split mode (non-active box and active overwritten load)
    dx1 = zero(x)
    dx2 = zero(x)
    bfwd, brev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(getfield_gc_box_4266)},
        BatchDuplicated,
        BatchDuplicated{Vector{Float64}, 2},
        Const{Symbol},
    )
    btape, bprim, bshad = bfwd(
        Const(getfield_gc_box_4266),
        BatchDuplicated(x, (dx1, dx2)),
        Const(:u),
    )
    @test bprim == [2.0, 4.0, 6.0]
    bshad[1] .= 1.0
    bshad[2] .= 3.0
    brev(Const(getfield_gc_box_4266), BatchDuplicated(x, (dx1, dx2)), Const(:u), btape)
    @test dx1 ≈ [2.0, 2.0, 2.0]
    @test dx2 ≈ [6.0, 6.0, 6.0]

    m0 = MutAny4266(2.0, nothing)
    dm1 = MutAny4266(0.0, nothing)
    dm2 = MutAny4266(0.0, nothing)
    bmfwd, bmrev = Enzyme.autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(get_mut_any_load_4266)},
        BatchDuplicated,
        BatchDuplicated{Vector{MutAny4266}, 2},
        Const{Symbol},
    )
    bmtape, bmprim, bmshad = bmfwd(
        Const(get_mut_any_load_4266),
        BatchDuplicated([m0], ([dm1], [dm2])),
        Const(:x),
    )
    @test bmprim == 2.0
    bmshad[1][] = 1.5
    bmshad[2][] = 4.5
    bmrev(
        Const(get_mut_any_load_4266),
        BatchDuplicated([m0], ([dm1], [dm2])),
        Const(:x),
        bmtape,
    )
    @test dm1.x ≈ 1.5
    @test dm2.x ≈ 4.5
end
