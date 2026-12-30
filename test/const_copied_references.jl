using Enzyme, Test

# copyto! replaces the references in w. The numbers read through them either belong to
# the objects it copied or are themselves behind another reference.
mutable struct CopyBox{T}
    value::T
end
mutable struct CopyRecord
    n::Int
    m::Int
    value::Vector{Float64}
end
contents(v::Vector) = v
contents(o::Union{CopyBox, CopyRecord}) = o.value

function copied_total(w, v)
    copyto!(w, v)
    s = 0.0
    for o in w
        s += sum(abs2, contents(o))
    end
    return s
end

@testset "References copied into a Const array and read back" begin
    for (v, expected) in (
            ([[1.0, 2.0], [3.0]], [[2.0, 4.0], [6.0]]),
            ([CopyBox([1.0, 2.0]), CopyBox([3.0])], [[2.0, 4.0], [6.0]]),
            ([CopyBox(1.0), CopyBox(3.0)], [2.0, 6.0]),
            ([CopyRecord(1, 2, [1.0]), CopyRecord(3, 4, [2.0])], [[2.0], [4.0]]),
        )
        @testset "$(eltype(v))" begin
            err = try
                autodiff(Reverse, Const(copied_total), Active, Const(make_zero(v)), Duplicated(v, make_zero(v)))
                nothing
            catch e
                e
            end
            @test err isa Enzyme.Compiler.EnzymeRuntimeActivityError
            @test occursin("Constant data is used as temporary storage for differentiated values", sprint(showerror, err))
            w, dv = make_zero(v), make_zero(v)
            autodiff(Reverse, Const(copied_total), Active, Duplicated(w, make_zero(w)), Duplicated(v, dv))
            @test contents.(dv) == expected
        end
    end
end

function moved_total(w, v)
    GC.@preserve w v Base.memmove(pointer(w), pointer(v), length(v) * sizeof(Ptr{Cvoid}))
    return sum(abs2, w[1]) + sum(abs2, w[2])
end
@testset "A byte copy of references" begin
    v = [[1.0, 2.0], [3.0]]
    # Keep the referents alive throughout. The raw write has no GC write barrier.
    GC.@preserve v begin
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Reverse, moved_total, Active, Const(make_zero(v)), Duplicated(v, make_zero(v)),
        )
    end
end

function copied_lengths(w, v, x)
    copyto!(w, v)
    return ncodeunits(w[1]) * x[1] + ncodeunits(w[2]) * x[2]
end
function unread_copy(w, v)
    # A second write still does not read the references copied into w.
    copyto!(w, v)
    copyto!(w, v)
    return sum(abs2, v[1])
end
function copied_constants(w, v, x)
    copyto!(w, v)
    return w[1][1] * x[1] + w[2][1] * x[2]
end
function filled_copy(w, v)
    c = copy(w)
    copyto!(c, v)
    return sum(abs2, c[1]) + sum(abs2, w[2])
end

# Copying the pair of numbers leaves the reference in the same object alone.
mutable struct CopyFields
    pair::NTuple{2, Float64}
    other::Vector{Float64}
end
@noinline copy_pair!(w, v) = (w.pair = v.pair; nothing)
function read_other(w, v)
    copy_pair!(w, v)
    return w.other[1] * v.pair[1]
end

@testset "Copies that lose no derivatives" begin
    w = ["", ""]
    dx = zeros(2)
    autodiff(Reverse, copied_lengths, Active, Const(w), Const(["ab", "cat"]), Duplicated([1.0, 2.0], dx))
    @test w == ["ab", "cat"]
    @test dx == [2.0, 3.0]

    v = [[1.0, 2.0], [3.0]]
    dx = zeros(2)
    autodiff(Reverse, copied_constants, Active, Const(make_zero(v)), Const(v), Duplicated([1.0, 2.0], dx))
    @test dx == [1.0, 3.0]

    dv = make_zero(v)
    autodiff(Reverse, unread_copy, Active, Const(make_zero(v)), Duplicated(v, dv))
    @test dv == [[2.0, 4.0], [0.0]]

    dv = make_zero(v)
    autodiff(Reverse, filled_copy, Active, Const(make_zero(v)), Duplicated(v, dv))
    @test dv == [[2.0, 4.0], [0.0]]

    a = CopyFields((2.0, 3.0), [1.0])
    da = make_zero(a)
    autodiff(Reverse, read_other, Active, Const(CopyFields((0.0, 0.0), [7.0])), Duplicated(a, da))
    @test da.pair == (7.0, 0.0)
end
