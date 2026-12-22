using Enzyme, Test
using InteractiveUtils: code_llvm
using Enzyme: Compiler

# A large inline argument of a derivative called by its address goes to it by pointer
# (src/compiler/by_pointer_arguments.jl). The derivative must see the value the caller passed,
# and a call must not cost instructions for each word of a record that the derivative does not
# read.

# Only plain data, with padding and fields of several sizes.
struct ByPtrPlain
    scale::Float64
    flag::Bool
    small::Int32
    unused::NTuple{40, Float64}
    table::NTuple{8, Float64}
    range::UnitRange{Int}
end
(c::ByPtrPlain)(x) = c.flag ? c.scale * x * x * c.table[c.small] * length(c.range) : zero(x)
byptr_plain(s = 1.5) =
    ByPtrPlain(s, true, Int32(3), ntuple(Float64, 40), ntuple(i -> 2.0 * i, 8), 2:3)

# References between plain fields.
struct ByPtrRefs
    scale::Float64
    weights::Vector{Float64}
    flag::Bool
    unused::NTuple{40, Float64}
    name::String
    nested::Tuple{Vector{Float64}, Int32, Matrix{Float64}}
    choice::Union{Int32, Float64}
end
function (c::ByPtrRefs)(x)
    s = zero(x)
    for w in c.weights
        s += w * x * x
    end
    return c.scale * s * c.nested[1][1] * c.nested[3][end] * (c.choice isa Float64 ? 2.0 : 0.0)
end
byptr_refs(s = 1.5, w = [1.0, 2.0]) =
    ByPtrRefs(s, w, true, ntuple(Float64, 40), "name", (w .+ 1, Int32(7), fill(3.0, 2, 2)), 0.5)
# 1.5 * (1 + 2) x^2 * 2 * 3 * 2 = 54 x^2

# Julia boxes a record with a reference that may be left unset.
struct ByPtrUnset
    scale::Float64
    unused::NTuple{40, Float64}
    never::Vector{Float64}
    ByPtrUnset(s) = new(s, ntuple(Float64, 40))
end
(c::ByPtrUnset)(x) = c.scale * x * x

# A field that LLVM aligns to more than a word.
struct ByPtrWide
    scale::Float64
    lanes::NTuple{4, VecElement{Float64}}
    unused::NTuple{40, Float64}
    big::Int128
end
(c::ByPtrWide)(x) = c.scale * x * x * c.lanes[2].value * Float64(c.big)
byptr_wide() = ByPtrWide(1.5, map(VecElement, (1.0, 2.0, 3.0, 4.0)), ntuple(Float64, 40), Int128(5))

mutable struct ByPtrHolder{C}
    c::C
end

# References of several types between numbers, also in an array of pairs. Each has a weight of its
# own in `byptr_weighted`, so that no two can be taken for each other.
struct ByPtrFields
    a::Vector{Float64}
    s::Float64
    pairs::NTuple{3, Tuple{Vector{Float64}, Float64}}
    unused::NTuple{20, Float64}
    m::Matrix{Float64}
end
byptr_fields(k) = ByPtrFields(
    [k], 2k, ntuple(i -> ([k * (i + 1)], 10.0 * k * i), 3), ntuple(Float64, 20), fill(100k, 1, 1)
)
byptr_weighted(c::ByPtrFields) =
    c.a[1] + 3 * c.s + 5 * c.pairs[1][1][1] + 7 * c.pairs[1][2] + 11 * c.pairs[2][1][1] +
    13 * c.pairs[2][2] + 17 * c.pairs[3][1][1] + 19 * c.pairs[3][2] + 23 * c.m[1]
byptr_weighted_cube(c, x) = byptr_weighted(c) * x^3
byptr_two_records(c, x, d) = byptr_weighted(c) * x + 1000 * byptr_weighted(d) * x * x

# `R` references and `P` numbers. The derivative reads each reference after a call that may
# collect garbage, so something has to keep all of them alive until then.
struct ByPtrMany{R, P}
    refs::NTuple{R, Vector{Float64}}
    numbers::NTuple{P, Float64}
end
byptr_many(::Val{R}, ::Val{P}) where {R, P} =
    ByPtrMany{R, P}(ntuple(i -> fill(Float64(i), 8), Val(R)), ntuple(Float64, Val(P)))
@inline byptr_sum(::Tuple{}) = 0.0
@inline byptr_sum(t::Tuple) = first(t)[1] + 100 * first(t)[end] + byptr_sum(Base.tail(t))

# Reads `c` after overwriting the memory the caller took it from.
function byptr_overwrites(c, h, x)
    y = c.scale * x
    h.c = byptr_plain(100.0)
    return y * c.scale * c.table[1]
end

byptr_gc() = (GC.gc(); nothing)
Enzyme.EnzymeRules.inactive(::typeof(byptr_gc)) = nothing
# The caller keeps no reference to what the record holds.
function byptr_collects(c, x)
    y = c.weights[1] * x
    byptr_gc()
    junk = [fill(-1.0, 2) for _ in 1:100]
    return y * c.nested[1][2] * c.weights[2] + 0.0 * junk[1][1]
end

function byptr_collects_many(c, x)
    byptr_gc()
    junk = [fill(-1.0, 8) for _ in 1:300]
    return x * byptr_sum(c.refs) * c.numbers[2] + 0.0 * junk[1][1]
end
# When the derivative runs, its arguments are all that is left of the record that `h` held.
@noinline function byptr_taken(h, blank, x)
    c = h.c
    h.c = blank
    return autodiff(Reverse, byptr_collects_many, Active, Const(c), Active(x))[1][2]
end
@noinline byptr_refill!(h::ByPtrHolder{ByPtrMany{R, P}}) where {R, P} =
    (h.c = byptr_many(Val(R), Val(P)); nothing)

@noinline byptr_touch(v, x) = @inbounds v[1] * x
@inline byptr_touch_all(::Tuple{}, x) = 0.0
@inline byptr_touch_all(t::Tuple, x) = byptr_touch(first(t), x) + byptr_touch_all(Base.tail(t), x)
byptr_touches(c, x) = byptr_touch_all(c.refs, x) * c.numbers[end]
@noinline byptr_touches_gradient(c::C, x) where {C} =
    autodiff(Reverse, byptr_touches, Active, Const(c), Active(x))[1][2]

byptr_dot(c, d) = c.scale * d.scale + c.table[2] * d.table[2]

@noinline byptr_gradient(c::C, x) where {C} = autodiff(Reverse, Const(c), Active, Active(x))[1][1]
@noinline function byptr_gradients(c::C, n) where {C}
    s = 0.0
    for i in 1:n
        s += byptr_gradient(c, Float64(i))
    end
    return s
end
@noinline byptr_held(h) = byptr_gradient(h.c, 2.0)
# Behind a call with concrete types, so that a boxed result does not count.
@noinline byptr_allocated(f::F, args::Vararg{Any, N}) where {F, N} = @allocated f(args...)

# Derivatives prepared at top level, which take their records by pointer, called in functions that
# are differentiated: the outer derivative goes through the slot and the wrapper.
byptr_cube(c, x) = c.scale * x^3
const BYPTR_PLAIN = byptr_plain()
const BYPTR_REFS = byptr_refs()
byptr_split(::Type{A}) where {A} =
    autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(byptr_cube)}, Active, A, Active{Float64})
const BYPTR_CONST_PLAIN = byptr_split(Const{ByPtrPlain})
const BYPTR_CONST_REFS = byptr_split(Const{ByPtrRefs})
const BYPTR_ACTIVE = byptr_split(Active{ByPtrPlain})
const BYPTR_FORWARD =
    autodiff_thunk(Forward, Const{typeof(byptr_cube)}, Duplicated, Duplicated{ByPtrPlain}, Duplicated{Float64})
function byptr_prepared(thunks, c, x)
    tape, _, _ = thunks[1](Const(byptr_cube), c, Active(x))
    return thunks[2](Const(byptr_cube), c, Active(x), 1.0, tape)[1]
end
const BYPTR_WEIGHTED = byptr_weighted(byptr_fields(1.0))
byptr_prepared_plain(x) = byptr_prepared(BYPTR_CONST_PLAIN, Const(BYPTR_PLAIN), x)[2]
byptr_prepared_refs(x) = byptr_prepared(BYPTR_CONST_REFS, Const(BYPTR_REFS), x)[2]
const BYPTR_CONST_FIELDS =
    autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(byptr_weighted_cube)}, Active, Const{ByPtrFields}, Active{Float64})
# The arrays that the record refers to depend on `x`: 3 * weighted(1) * x^3.
function byptr_prepared_fields(x)
    c = Const(byptr_fields(x))
    tape, _, _ = BYPTR_CONST_FIELDS[1](Const(byptr_weighted_cube), c, Active(x))
    return BYPTR_CONST_FIELDS[2](Const(byptr_weighted_cube), c, Active(x), 1.0, tape)[1][2]
end
function byptr_prepared_active(x)
    dc, dx = byptr_prepared(BYPTR_ACTIVE, Active(byptr_plain(x)), x)
    return dc.scale + dx
end
byptr_prepared_forward(x) =
    BYPTR_FORWARD(Const(byptr_cube), Duplicated(byptr_plain(x), byptr_plain(1.0)), Duplicated(x, 1.0))[1]

@testset "which arguments go by pointer" begin
    takes = Compiler.by_pointer_argument
    @test takes(ByPtrPlain)
    @test takes(ByPtrWide)
    @test takes(ByPtrRefs) == Compiler.STORES_REFERENCES
    @test takes(NTuple{Compiler.BY_POINTER_MIN_SIZE ÷ 8, Float64})
    @test !takes(NTuple{Compiler.BY_POINTER_MIN_SIZE ÷ 8 - 1, Float64})
    # The references a record holds are passed by value in either case, so only the rest counts.
    @test !takes(NTuple{31, Vector{Float64}})
    words = Compiler.BY_POINTER_MIN_SIZE ÷ 8
    @test !takes(ByPtrMany{31, words - 1})
    @test takes(ByPtrMany{31, words}) == Compiler.STORES_REFERENCES
    @test takes(ByPtrFields) == Compiler.STORES_REFERENCES
    # Passed as a reference already, or without a layout.
    for T in (ByPtrUnset, Vector{Float64}, Base.RefValue{ByPtrPlain}, Any, Float64, Tuple{Vararg{Float64}}, Union{Int, ByPtrPlain})
        @test !takes(T)
    end
end

@testset "$(nameof(typeof(c)))" for (c, k) in ((byptr_plain(), 18.0), (byptr_refs(), 54.0), (byptr_wide(), 15.0))
    f = c
    @test f(2.0) == 4k
    @testset "Reverse" begin
        @test autodiff(Reverse, Const(f), Active, Active(2.0))[1][1] == 4k
        @test autodiff(ReverseWithPrimal, Const(f), Active, Active(2.0)) == ((4k,), 4k)
        @test autodiff(set_runtime_activity(Reverse), Const(f), Active, Active(2.0))[1][1] == 4k
        @test autodiff_deferred(Reverse, Const(f), Active, Active(2.0))[1][1] == 4k
        @test autodiff(set_abi(Reverse, InlineABI), Const(f), Active, Active(2.0))[1][1] == 4k
        # As an argument, beside others.
        call(a, c, x) = a * c(x)
        @test autodiff(Reverse, call, Active, Const(3.0), Const(c), Active(2.0))[1][3] == 12k
        @test autodiff(Reverse, call, Active, Active(3.0), Const(c), Active(2.0))[1] == (4k, nothing, 12k)
        @test byptr_held(ByPtrHolder(c)) == 4k
    end
    @testset "Forward" begin
        @test autodiff(Forward, Const(f), Duplicated(2.0, 1.0)) == (4k,)
        @test autodiff(ForwardWithPrimal, Const(f), Duplicated(2.0, 1.0)) == (4k, 4k)
        @test values(autodiff(Forward, Const(f), BatchDuplicated(2.0, (1.0, 2.0)))[1]) == (4k, 8k)
    end
    @testset "Split" begin
        fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Active{Float64})
        tape, y, _ = fwd(Const(f), Active(2.0))
        @test y == 4k
        @test rev(Const(f), Active(2.0), 1.0, tape)[1][1] == 4k
    end
    @testset "Nested" begin
        inner(c, x) = autodiff(Reverse, Const(c), Active, Active(x))[1][1]
        inner_deferred(c, x) = autodiff_deferred(Reverse, Const(c), Active, Active(x))[1][1]
        inner_forward(c, x) = autodiff(Forward, Const(c), Duplicated(x, 1.0))[1]
        for g in (inner, inner_deferred, inner_forward)
            @test g(c, 2.0) == 4k
            @test autodiff(Forward, g, Const(c), Duplicated(2.0, 1.0))[1] == 2k
            @test autodiff(Reverse, g, Active, Const(c), Active(2.0))[1][2] == 2k
        end
    end
    @testset "Dynamic call" begin
        fs = Any[c]
        dynamic(fs, x) = fs[1](x)::Float64
        @test autodiff(Reverse, dynamic, Active, Const(fs), Active(2.0))[1][2] == 4k
    end
end

@testset "a batch of one" begin
    # Its shadow is passed as a tuple, whatever the tuple holds, by the caller and in the wrapper.
    for A in (BatchDuplicated, BatchDuplicatedNoNeed), T in (Vector{Float64}, ByPtrPlain)
        @test Compiler.shadow_argument_type(A{T, 1}, T, 1) === Tuple{T}
    end
    @test Compiler.shadow_argument_type(Duplicated{ByPtrPlain}, ByPtrPlain, 1) === ByPtrPlain
    # A large record beside a batch of one reference, and in a batch of one itself.
    for c in (byptr_plain(), byptr_refs())
        k = autodiff(Reverse, Const(c), Active, Active(1.0))[1][1]
        first_times(x, c) = c(x[1])
        @test Enzyme.gradient(Forward, first_times, [2.0], Const(c))[1] == [2k]
        @test only(autodiff(Forward, first_times, BatchDuplicated([2.0], ([1.0],)), Const(c))[1]) == 2k
    end
    a, b = byptr_plain(2.0), byptr_plain(3.0)
    @test only(autodiff(Forward, byptr_dot, BatchDuplicated(a, (b,)), Const(b))[1]) == 25.0
end

@testset "an outer derivative of a prepared one" begin
    @test BYPTR_CONST_PLAIN[1] isa Compiler.AugmentedForwardThunk{Compiler.ByPointerEntry}
    @test BYPTR_FORWARD isa Compiler.ForwardModeThunk{Compiler.ByPointerEntry}
    # The first two are 4.5x^2; the next two, where the record's scale is x, are x^3 + 3x^3.
    @testset "$f" for (f, y, dy) in (
            (byptr_prepared_plain, 18.0, 18.0), (byptr_prepared_refs, 18.0, 18.0),
            (byptr_prepared_active, 32.0, 48.0), (byptr_prepared_forward, 32.0, 48.0),
            (byptr_prepared_fields, 24 * BYPTR_WEIGHTED, 36 * BYPTR_WEIGHTED),
        )
        @test f(2.0) == y
        @test autodiff(Reverse, f, Active, Active(2.0))[1][1] == dy
        @test autodiff(Forward, f, Duplicated(2.0, 1.0))[1] == dy
    end
end

@testset "a record that is boxed" begin
    @test autodiff(Reverse, Const(ByPtrUnset(1.5)), Active, Active(2.0))[1][1] == 6.0
end

@testset "differentiable records" begin
    a, b = byptr_plain(2.0), byptr_plain(3.0)
    # Active: a record comes back.
    da, db = autodiff(Reverse, byptr_dot, Active, Active(a), Active(b))[1]
    @test (da.scale, db.scale) == (3.0, 2.0)
    @test (da.table[2], db.table[2]) == (4.0, 4.0)
    @test all(iszero, da.unused)
    @test autodiff(Reverse, byptr_dot, Active, Const(a), Active(b))[1][2].scale == 2.0
    # Forward: the shadow is a record as well.
    @test autodiff(Forward, byptr_dot, Duplicated(a, b), Const(b))[1] == 3.0 * 3.0 + 4.0 * 4.0
    @test autodiff(Forward, byptr_dot, Duplicated(a, b), Duplicated(b, a))[1] ==
        3.0 * 3.0 + 4.0 * 4.0 + 2.0 * 2.0 + 4.0 * 4.0
    @test values(autodiff(Forward, byptr_dot, BatchDuplicated(a, (a, b)), Const(b))[1]) == (22.0, 25.0)
    # Neither the record nor its shadow is large, but the batch of shadows is.
    t = ntuple(Float64, 8)
    @test !Compiler.by_pointer_argument(typeof(t))
    @test Compiler.by_pointer_argument(NTuple{3, typeof(t)})
    @test values(autodiff(Forward, t -> t[1] * t[8], BatchDuplicated(t, (t, t, t)))[1]) == (16.0, 16.0, 16.0)

    # A record that holds the memory to accumulate into.
    c = byptr_refs()
    dc = Enzyme.make_zero(c)
    autodiff(Reverse, (c, x) -> c.weights[1] * x + c.weights[2] * x * x, Active, Duplicated(c, dc), Active(3.0))
    @test dc.weights == [3.0, 9.0]
    autodiff(Reverse, Duplicated(c, dc), Active, Const(2.0))
    @test dc.weights == [3.0, 9.0] .+ 1.5 * 4 * 2 * 3 * 2
    # Both kinds of memory at once.
    dm = Ref(Enzyme.make_zero(c))
    autodiff(Reverse, (c, x) -> c.scale * c.weights[1] * x, Active, MixedDuplicated(c, dm), Active(3.0))
    @test dm[].scale == 3.0
    @test dm[].weights == [4.5, 0.0]
end

@testset "a record is a value" begin
    h = ByPtrHolder(byptr_plain(2.0))
    # y = scale * x * scale * 2 with the scale the caller read, not the one stored since
    @test autodiff(Reverse, byptr_overwrites, Active, Const(h.c), Const(h), Active(3.0))[1][3] == 8.0
    @test h.c.scale == 100.0
    @test byptr_held(h) == 4800.0
end

@testset "each reference goes to its own field" begin
    k = BYPTR_WEIGHTED
    a, b, c = byptr_fields(1.0), byptr_fields(2.0), byptr_fields(3.0)
    @test autodiff(Reverse, byptr_weighted_cube, Active, Const(a), Active(2.0))[1][2] ≈ 12k
    @test autodiff(Reverse, byptr_two_records, Active, Const(a), Active(2.0), Const(b))[1][2] ≈ 8001k
    # The shadow holds references of its own, and a batch of shadows several sets of them.
    @test autodiff(Forward, byptr_weighted_cube, Duplicated(a, c), Const(2.0))[1] ≈ 24k
    @test collect(values(autodiff(Forward, byptr_weighted_cube, BatchDuplicated(a, (b, c)), Const(2.0))[1])) ≈ [16k, 24k]
    da = Enzyme.make_zero(a)
    autodiff(Reverse, byptr_weighted, Active, Duplicated(ByPtrHolder(a).c, da)) # numbers have no shadow to go to
    @test (da.a, da.pairs[1][1], da.pairs[2][1], da.pairs[3][1], da.m) == ([1.0], [5.0], [11.0], [17.0], fill(23.0, 1, 1))
end

@testset "references stay alive" begin
    for i in 1:20
        # y = 1 * x * 3 * 2
        g = autodiff(Reverse, byptr_collects, Active, Const(byptr_refs()), Active(Float64(i)))
        @test g[1][2] == 6.0
    end
    @testset "$R references" for R in (6, 31)
        blank = ByPtrMany{R, 24}(ntuple(Returns(zeros(8)), Val(R)), ntuple(Float64, Val(24)))
        h = ByPtrHolder(blank)
        for i in 1:20
            byptr_refill!(h)
            @test byptr_taken(h, blank, Float64(i)) == 2 * 101 * sum(1:R)
        end
    end
end

# The size of the largest GC frame in `ir`, in slots: what a call stores to keep references alive.
byptr_frame(ir) = maximum(m -> parse(Int, m[1]), eachmatch(r"%\S*gcframe\S* = alloca \[(\d+) x", ir); init = 0)
function byptr_derivative_ir(f, args...)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Compiler.DumpPostOpt[] = true
            try
                Base.invokelatest(f, args...)
            finally
                Compiler.DumpPostOpt[] = false
            end
        end
        close(io)
        return read(path, String)
    finally
        rm(path; force = true)
    end
end

@testset "references are not rooted again" begin
    # 31 references that the caller of `byptr_touches_gradient` keeps alive. Loaded from the slot,
    # they had 31 more slots in the frame of the derivative, and 31 in that of its caller.
    c = byptr_many(Val(31), Val(24))
    ir = byptr_derivative_ir(byptr_touches_gradient, c, 2.0)
    @test occursin("byptr_touch", ir)
    @test byptr_frame(ir) < 31
    @test byptr_touches_gradient(c, 2.0) == sum(1:31) * 24.0
    caller = sprint(io -> code_llvm(io, byptr_touches_gradient, Tuple{typeof(c), Float64}; debuginfo = :none))
    @test byptr_frame(caller) < 31
end

@testset "cost of a call" begin
    for c in (byptr_plain(), byptr_refs(), byptr_wide())
        byptr_gradients(c, 10)
        byptr_allocated(byptr_gradients, c, 10)
        @test byptr_allocated(byptr_gradients, c, 10) == 0
        h = ByPtrHolder(c)
        byptr_held(h)
        byptr_allocated(byptr_held, h)
        @test byptr_allocated(byptr_held, h) == 0
    end
    # The caller copies the record as a whole. Passed by value, each of its 51 words had a
    # load and a store there.
    ir = sprint(io -> code_llvm(io, byptr_gradient, Tuple{ByPtrPlain, Float64}; debuginfo = :none, optimize = true))
    @test occursin("memcpy", ir)
    @test count("load ", ir) < 25
end
