using Enzyme, Test

# The augmented primal of a split Reverse derivative stores the packed ragged
# caches of one element type and loop nest as records of one growing buffer
# with one offset table, as a combined derivative does (repair
# `split_cache_groups`). Its tape carries the group's table once for each cache
# in it; the reverse pass reads each cache as its field of the records and
# frees each group once. Each case compares the split gradient with the
# combined one, and with that of the same code compiled with split grouping
# off, and with central differences. Primal values may differ in the last bit:
# LLVM may fuse or order the arithmetic differently in each derivative.

const SPLIT_GROUPED = Enzyme.has_dogfood_repair(:split_cache_groups)

function with_split_ungrouped(f)
    Enzyme.API.EnzymeSetCLBool(:EnzymeGroupSplitCaches, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymeGroupSplitCaches, true)
    end
end

# Per event a fresh table filled in one inner loop, then a walk over the
# event's steps with a three-state carry and a running total. Several Float64
# values are cached per inner iteration, and the Float32 ones form a second
# group in the same nest.
for name in (:split_walk, :split_walk_ungrouped)
    @eval function $name(x, steps, dts, y)
        total = 0.0
        k1 = exp(x[1]); ka = exp(x[2]); q = exp(x[3])
        @inbounds for g in eachindex(steps)
            dt = dts[g]; st = steps[g]; yg = y[g]
            P = Vector{NTuple{4, Float64}}(undef, length(dt))
            for i in eachindex(dt)
                a = exp(-k1 * dt[i]); b = exp(-ka * dt[i])
                c = Float32(exp(-q * dt[i]))
                P[i] = (a, b, ka * (a - b), Float64(c * c))
            end
            s = (0.0, 0.0)
            for j in eachindex(st)
                p = P[st[j]]
                w = Float32(sin(s[1] + p[4]))
                s = (p[1] * s[1] + p[3] * s[2] + 1.0, p[2] * s[2] + Float64(w * w))
                total += (s[1] - yg[j])^2 + s[2] * p[4]
            end
        end
        return total
    end
end

function split_data(events, tables)
    G = length(events)
    dts = [Float64[0.5 + 0.25 * i + 0.1 * g for i in 1:tables[g]] for g in 1:G]
    steps = [Int[1 + (g * j) % max(tables[g], 1) for j in 1:events[g]] for g in 1:G]
    y = [Float64[0.5 + 0.25 * cos(g * j) for j in 1:events[g]] for g in 1:G]
    return (steps, dts, y)
end

function combined_gradient(f, x, data)
    dx = zero(x)
    _, value = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), map(Const, data)...)
    return value, dx
end

function split_gradient(f, x, data)
    args = (Duplicated(copy(x), zero(x)), map(Const, data)...)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, value, _ = fwd(Const(f), args...)
    rev(Const(f), args..., 1.0, tape)
    return value, args[1].dval
end

# Events of differing sizes, empty events, no events, and a jump that crosses
# several capacity doublings at once.
const SPLIT_CASES = (
    ([8, 8], [3, 4]),
    ([1, 0, 5, 33, 2], [1, 1, 2, 4, 3]),
    (Int[], Int[]),
    ([0, 0, 0], [0, 2, 0]),
    ([2, 257, 1, 0, 9], [2, 3, 1, 1, 5]),
)

@testset "Split cache groups: gradients" begin
    x = [log(0.1), log(1.0), log(0.3)]
    direction = [0.3, -0.7, 0.5]
    for (events, tables) in SPLIT_CASES
        data = split_data(events, tables)
        value, g = split_gradient(split_walk, x, data)
        @test value ≈ split_walk(x, data...) rtol = 1.0e-14
        ref_value, ref = combined_gradient(split_walk, x, data)
        @test value ≈ ref_value rtol = 1.0e-14
        @test g ≈ ref rtol = 1.0e-12 atol = 1.0e-12
        if SPLIT_GROUPED
            apart_value, apart = with_split_ungrouped(() -> split_gradient(split_walk_ungrouped, x, data))
            @test value ≈ apart_value rtol = 1.0e-14
            @test g ≈ apart rtol = 1.0e-12 atol = 1.0e-12
        end
        # The walk rounds through Float32, so its value moves in steps of
        # about 2^-24 relative: at h = 1e-6 central differences are off by up
        # to 1.4%, and at 1e-3 by at most 1.5e-5 in these cases, where the
        # same walk without the roundings agrees to 2e-6.
        h = 1.0e-3
        fd = (split_walk(x .+ h .* direction, data...) - split_walk(x .- h .* direction, data...)) / 2h
        @test sum(g .* direction) ≈ fd rtol = 1.0e-4 atol = 1.0e-8
    end
end

# One augmented call, its tape kept while another augmented call of the same
# derivative runs, and both reversed afterwards in the other order: each tape
# owns its groups.
@testset "Split cache groups: interleaved tapes" begin
    x = [log(0.2), log(0.7), log(0.4)]
    d1 = split_data([3, 17, 0], [2, 5, 1])
    d2 = split_data([40, 1], [6, 1])
    args1 = (Duplicated(copy(x), zero(x)), map(Const, d1)...)
    args2 = (Duplicated(copy(x), zero(x)), map(Const, d2)...)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(split_walk)}, Active, map(typeof, args1)...)
    tape1, v1, _ = fwd(Const(split_walk), args1...)
    tape2, v2, _ = fwd(Const(split_walk), args2...)
    rev(Const(split_walk), args2..., 1.0, tape2)
    rev(Const(split_walk), args1..., 1.0, tape1)
    for (args, data, v) in ((args1, d1, v1), (args2, d2, v2))
        ref_value, ref = combined_gradient(split_walk, x, data)
        @test v ≈ ref_value rtol = 1.0e-14
        @test args[1].dval ≈ ref rtol = 1.0e-12 atol = 1.0e-12
    end
end

# The reverse of copyto! replaces a temporary packed cache with the one
# on the tape. Its final free still reads the temporary buffer's pointer
# until the compiler removes that free.
function repeated_block_copy(x, n)
    y = copy(x)
    for k in 2:n
        copyto!(y, 1:(k - 1), 2:k, y, 2:k, 1:(k - 1))
    end
    return sum(abs2, y)
end

@testset "Replacing a local packed cache with a tape during copyto!" begin
    x = [sin(i * j) for i in 1:6, j in 1:6]
    g = zero(x)
    autodiff(Reverse, Const(repeated_block_copy), Active, Duplicated(x, g), Const(6))
    # Apply the same copies to linear indices to count where each element ends up.
    source = collect(LinearIndices(x))
    for k in 2:6
        source[1:(k - 1), 2:k] = source[2:k, 1:(k - 1)]
    end
    expected = zero(x)
    for i in source
        expected[i] += 2x[i]
    end
    @test g ≈ expected
end

function augmented_allocation_sites(f, argtypes)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(io, f, Active, argtypes; raw = true, dump_module = true, debuginfo = :none, mode = Enzyme.API.DEM_ReverseModePrimal)
    ir = String(take!(io))
    return count(r"call[^\n]*@malloc\(", ir)
end

if SPLIT_GROUPED
    @testset "Split cache groups: one table per group in the augmented primal" begin
        data = split_data([8, 8], [3, 4])
        argtypes = Tuple{Duplicated{Vector{Float64}}, map(d -> Const{typeof(d)}, data)...}
        grouped = augmented_allocation_sites(split_walk, argtypes)
        apart = with_split_ungrouped(() -> augmented_allocation_sites(split_walk_ungrouped, argtypes))
        @test grouped < apart
    end
end
