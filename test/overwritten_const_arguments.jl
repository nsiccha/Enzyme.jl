using Enzyme, Test

# A function that stores something in an array without a derivative and reads it back under another name.
#
# The array is a `Const` argument, or it is in a global, and the function has it a second time: as another
# argument, `Const` or `Duplicated`, or from the global. What it stores through the name without a derivative
# has none, so the gradient lost that part without an error. The derivative now raises if the two are the same
# array (src/compiler/overwritten_reads.jl). See test/overwritten_global_reads.jl and
# test/overwritten_global_buffers.jl for a `Const` array that a global also holds, and for a global alone.

const OCAError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct OCABox
    a::Vector{Float64}
    n::Int
end
mutable struct OCAHolder
    a::Vector{Float64}
end
struct OCAModel
    first::OCAHolder
    second::OCAHolder
end
const OCA_BUFFER = zeros(3)

function oca_fill!(y, x)
    for i in eachindex(x)
        y[i] = 2 * x[i]
    end
    return nothing
end
@noinline oca_fill_called!(y, x) = oca_fill!(y, x)
function oca_squares(y)
    s = 0.0
    for i in eachindex(y)
        s += y[i]^2
    end
    return s
end

oca_arrays(a, b, x) = (oca_fill!(a, x); oca_squares(b))
oca_called(a, b, x) = (oca_fill_called!(a, x); oca_squares(b))
oca_box(a, b, x) = (oca_fill!(a.a, x); oca_squares(b))
oca_in_box(a, b, x) = (oca_fill!(a, x); oca_squares(b.a))
oca_deep(a, b, x) = (oca_fill!(a.second.a, x); oca_squares(b))
oca_both_deep(a, b, x) = (oca_fill!(a.second.a, x); oca_squares(b.first.a))
oca_view(a, b, x) = (oca_fill!(a, x); oca_squares(b))
oca_read_first(a, b, x) = (s = oca_squares(b); oca_fill!(a, x); s * x[1])

oca_model(v) = OCAModel(OCAHolder(zeros(3)), OCAHolder(v))
oca_model_first(v) = OCAModel(OCAHolder(v), OCAHolder(zeros(3)))
# The function, how it gets the array that it writes and the one that it reads.
const OCA_ARGUMENTS = (
    (oca_arrays, identity, identity), (oca_called, identity, identity),
    (oca_box, v -> OCABox(v, 1), identity), (oca_box, OCAHolder, identity),
    (oca_in_box, identity, v -> OCABox(v, 1)), (oca_in_box, identity, OCAHolder),
    (oca_deep, oca_model, identity), (oca_both_deep, oca_model, oca_model_first),
    (oca_view, v -> view(v, 1:3), identity),
)

oca_x() = [1.1, 0.7, 1.3]
oca_shadowed(v) = Duplicated(v, Enzyme.make_zero(v))
const OCA_MODES = (:reverse, :thunk, :forward)

function oca_gradient(::Val{:reverse}, f, args...)
    x = oca_x()
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, args..., Duplicated(x, dx))
    return dx
end
function oca_gradient(::Val{:thunk}, f, args...)
    x = oca_x()
    given = (args..., Duplicated(x, zero(x)))
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, given)...)
    tape = forward(Const(f), given...)[1]
    reverse(Const(f), given..., 1.0, tape)
    return last(given).dval
end
function oca_gradient(::Val{:forward}, f, args...)
    x = oca_x()
    return [only(autodiff(Forward, Const(f), args..., Duplicated(x, Float64.(eachindex(x) .== k)))) for k in eachindex(x)]
end

@testset "$f, stored through a Const argument ($mode, read through $reader)" for (f, stored, read) in OCA_ARGUMENTS,
        reader in (Const, oca_shadowed), mode in OCA_MODES

    v = zeros(3)
    @test_throws OCAError oca_gradient(Val(mode), f, Const(stored(v)), reader(read(v)))
    # Two arrays: what is stored is not read.
    @test iszero(oca_gradient(Val(mode), f, Const(stored(zeros(3))), reader(read(ones(3)))))
end

# One argument is the array of the global.
oca_to_argument(a, x) = (oca_fill!(a, x); oca_squares(OCA_BUFFER))
oca_to_global(a, x) = (oca_fill!(OCA_BUFFER, x); oca_squares(a))
oca_to_box(a, x) = (oca_fill!(a.a, x); oca_squares(OCA_BUFFER))
oca_from_box(a, x) = (oca_fill!(OCA_BUFFER, x); oca_squares(a.a))
const OCA_GLOBAL = (
    (oca_to_argument, identity), (oca_to_global, identity), (oca_to_box, v -> OCABox(v, 1)), (oca_to_box, OCAHolder),
    (oca_from_box, v -> OCABox(v, 1)), (oca_from_box, OCAHolder),
)
@testset "$f, with the array of a global as $given argument ($mode)" for (f, make) in OCA_GLOBAL,
        given in (Const, oca_shadowed), mode in OCA_MODES

    fill!(OCA_BUFFER, 0)
    @test_throws OCAError oca_gradient(Val(mode), f, given(make(OCA_BUFFER)))
    fill!(OCA_BUFFER, 0)
    @test iszero(oca_gradient(Val(mode), f, given(make(ones(3)))))
end

# Only the `Duplicated` argument is stored and read, or everything is read before.
oca_only_argument(a, x) = (oca_fill!(a, x); oca_squares(a))
oca_global_first(a, x) = (s = oca_squares(OCA_BUFFER); oca_fill!(a, x); s * x[1])
@testset "Nothing is lost ($mode)" for mode in OCA_MODES
    x = oca_x()
    fill!(OCA_BUFFER, 0)
    @test oca_gradient(Val(mode), oca_only_argument, oca_shadowed(OCA_BUFFER)) ≈ 8 .* x
    if mode != :forward
        # Each run stores into the array, so only the first of several has these numbers.
        fill!(OCA_BUFFER, 1)
        @test oca_gradient(Val(mode), oca_global_first, oca_shadowed(OCA_BUFFER)) ≈ [3.0, 0.0, 0.0]
        v = ones(3)
        @test oca_gradient(Val(mode), oca_read_first, Const(v), oca_shadowed(v)) ≈ [3.0, 0.0, 0.0]
        v = ones(3)
        @test oca_gradient(Val(mode), oca_read_first, Const(v), Const(v)) ≈ [3.0, 0.0, 0.0]
    end
end

function oca_message(f, args...)
    return try
        oca_gradient(Val(:reverse), f, args...)
        ""
    catch e
        e isa OCAError || rethrow()
        sprint(showerror, e)
    end
end
@testset "The error says which arrays are the same" begin
    v = zeros(3)
    @test occursin("Two arguments given as `Const` share memory", oca_message(oca_arrays, Const(v), Const(v)))
    @test occursin(
        "through the first, which has no derivative, and may read them through the second",
        oca_message(oca_arrays, Const(v), oca_shadowed(v)),
    )
    text = oca_message(oca_to_argument, oca_shadowed(OCA_BUFFER))
    @test occursin("An argument given as `Duplicated` shares memory with an array that the function has from a global", text)
    @test occursin("through the argument and may read them from the global", text)
    text = oca_message(oca_to_global, oca_shadowed(OCA_BUFFER))
    @test occursin("in the array of the global and may read them through the argument", text)
end
