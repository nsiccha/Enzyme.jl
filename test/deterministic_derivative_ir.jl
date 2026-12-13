using Enzyme, Test

# libEnzyme used to visit blocks and instructions in containers ordered by their
# heap addresses and to emit code in that order; among other things a branch cache
# numbered its targets that way (dogfood repair `deterministic_derivative_ir`). Every
# derivative a Julia session compiles is built from objects at new addresses, so
# byte-identical functions compiled one after the other got different derivatives:
# other `store i8` cache tags and reverse `switch` layouts right after Enzyme, and
# after optimization different code, which ran up to 6% apart in speed. On Julia
# 1.10.12 with Enzyme_jll's library, 8 copies of `fourway_copy` gave 6 and 7 different
# derivatives in two runs. With the repair every copy gives the same one.

const DETERMINISTIC_IR = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:deterministic_derivative_ir)

const NCOPIES = 6

# Names of one length: a name's length is part of names derived from it, such as
# `_Z13fourway_copy...` for a global the derivative loads.
fourway_name(k) = Symbol(:fourway_copy, lpad(k, 2, '0'))

# Four arms meet in one block inside a loop.
for k in 1:(2 * NCOPIES)
    @eval @noinline function $(fourway_name(k))(x::Vector{Float64}, d::Vector{Float64})
        s = 0.0
        @inbounds for i in eachindex(d)
            v = x[1] * d[i]
            if d[i] > 1.0
                s += v
            elseif d[i] < -1.0
                s += v * v
            elseif d[i] == 0.0
                s += x[2]
            else
                s -= v * x[2]
            end
        end
        return s
    end
end

const FOURWAY_D = [2.0, -3.0, 0.0, 0.5, 1.5, -0.2, 0.0, -2.0]

function fourway_expected(x, d)
    g = zeros(2)
    for di in d
        if di > 1.0
            g[1] += di
        elseif di < -1.0
            g[1] += 2 * x[1] * di^2
        elseif di == 0.0
            g[2] += 1
        else
            g[1] -= di * x[2]
            g[2] -= x[1] * di
        end
    end
    return g
end

const FOURWAY_TYPES = Tuple{Duplicated{Vector{Float64}}, Const{Vector{Float64}}}

# The derivative module of one copy, with the copy's number and the counters Julia
# appends to names taken out, any literal address replaced, and comments dropped
# (their padding follows the length of a block's name). The counters are session-wide:
# with bounds checks on, Julia 1.12 compiles `julia_throw_boundserror_973` for one copy
# and `julia_throw_boundserror_1770` for the next, and loads `"-Core.BoundsError#975"`.
function fourway_ir(f; second_stage)
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(
            io, f, Active, FOURWAY_TYPES;
            dump_module = true, second_stage, debuginfo = :none
        )
    end
    ir = replace(ir, r"fourway_copy\d+(?:_\d+)*" => "fourway_copy")
    ir = replace(ir, r"\b(j|julia)_(\w+?)_\d+\b" => s"\1_\2_N")
    ir = replace(ir, r"#\d+\"" => "#N\"")
    ir = replace(ir, r"[ \t]*;[^\n]*" => "")
    return replace(ir, r"\b\d{10,}\b" => "ADDRESS")
end

fourway_copies(range) = [getfield(@__MODULE__, fourway_name(k)) for k in range]

function fourway_gradient(f)
    x = [0.7, 1.3]
    dx = zeros(2)
    autodiff(Reverse, f, Active, Duplicated(x, dx), Const(copy(FOURWAY_D)))
    return dx
end

function fourway_compare()
    # The reverse pass decides which arm each iteration took from the recomputed
    # comparisons: one module per stage for all copies.
    for second_stage in (false, true)
        irs = [fourway_ir(f; second_stage) for f in fourway_copies(1:NCOPIES)]
        @test occursin("switch i8", first(irs))
        @test allequal(irs)
    end

    # Without that, the choice is cached once per iteration: four predecessors
    # store their target's number, which the reverse pass switches on.
    option = cglobal((:EnzymeRecomputeBranchPredicates, Enzyme.API.libEnzyme))
    previous = Enzyme.API.EnzymeGetCLBool(option)
    Enzyme.API.EnzymeSetCLBool(:EnzymeRecomputeBranchPredicates, 0)
    try
        for second_stage in (false, true)
            irs = [fourway_ir(f; second_stage) for f in fourway_copies((NCOPIES + 1):(2 * NCOPIES))]
            second_stage || @test count(r"store i8 [0-3], ", first(irs)) >= 4
            @test allequal(irs)
        end
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymeRecomputeBranchPredicates, previous)
    end
    return nothing
end

@testset "Identical functions get identical derivatives" begin
    expected = fourway_expected([0.7, 1.3], FOURWAY_D)
    for f in fourway_copies(1:(2 * NCOPIES))
        @test fourway_gradient(f) ≈ expected rtol = 1.0e-14
    end
    if DETERMINISTIC_IR
        fourway_compare()
    else
        # Enzyme_jll's library: the derivatives may differ, by chance.
        @test_skip false
    end
end
