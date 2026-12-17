using Enzyme, LinearAlgebra, Test

# A Reverse derivative stores the values a loop nest overwrites in one packed
# buffer per level, which starts every call empty and doubles as it fills,
# copying what it holds each time. A gradient called again and again repeated
# that growth on every call. With the repair `packed_cache_size_hints` each
# buffer remembers, in a global of the derivative's module, the most elements
# an earlier call stored in it, and a later call allocates that many where the
# nest is entered. Only the allocation's size depends on earlier calls, never
# what the buffer holds: every case compares the derivative with the same code
# compiled with the hints off, bitwise, over calls whose sizes grow, shrink and
# grow past what was remembered.

const HINTS = Enzyme.has_dogfood_repair(:packed_cache_size_hints)

function without_hints(f)
    Enzyme.API.EnzymeSetCLBool(:EnzymePackedCacheSizeHints, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(:EnzymePackedCacheSizeHints, true)
    end
end

function split_gradient(f, x, consts...)
    args = (Duplicated(copy(x), zero(x)), map(Const, consts)...)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, value, _ = fwd(Const(f), args...)
    rev(Const(f), args..., one(value), tape)
    return value, args[1].dval
end

function combined_gradient(f, x, consts...)
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), map(Const, consts)...)
    return result[2], dx
end

# Counted loops whose trip counts grow with the outer index: the Cholesky
# factors of `H` blocks of size `K`, written over `P` as they are computed
# and read back by the later columns, so each value read is cached.
for name in (:block_cholesky, :block_cholesky_nohint)
    @eval function $name(P, H, K)
        s = zero(eltype(P))
        @inbounds for h in 1:H
            o = (h - 1) * K * K
            for j in 1:K
                t = P[o + (j - 1) * K + j]
                for k in 1:(j - 1)
                    t -= P[o + (k - 1) * K + j]^2
                end
                d = sqrt(t)
                P[o + (j - 1) * K + j] = d
                s += log(d)
                for i in (j + 1):K
                    u = P[o + (j - 1) * K + i]
                    for k in 1:(j - 1)
                        u -= P[o + (k - 1) * K + i] * P[o + (k - 1) * K + j]
                    end
                    P[o + (j - 1) * K + i] = u / d
                end
            end
        end
        return s
    end
end

function blocks(H, K)
    P = zeros(H * K * K)
    for h in 1:H, j in 1:K, i in 1:K
        q = 0.1 + 0.03 * h
        P[(h - 1) * K * K + (j - 1) * K + i] = i == j ? K + 1.0 + q^2 : 0.3 * q / (1 + abs(i - j))
    end
    return P
end

# An inner loop that also leaves when a square is large: its trip count is only
# known when it exits.
for name in (:scan_rows, :scan_rows_nohint)
    @eval function $name(x, lengths, stop)
        total = zero(eltype(x))
        @inbounds for i in eachindex(lengths)
            j = 1
            while j <= lengths[i]
                v = x[j]
                sq = v * v
                x[j] = sq
                total += sq * sin(v)
                sq > stop && break
                j += 1
            end
        end
        return total
    end
end

# An outer loop that stops at a row of length zero, around a counted loop. The
# length of `lengths` bounds it, so its rows are reserved where it is entered,
# more of them than a call that stops early uses.
for name in (:rows_until, :rows_until_nohint)
    @eval function $name(x, lengths)
        total = zero(eltype(x))
        i = 1
        @inbounds while i <= length(lengths) && lengths[i] != 0
            for j in 1:lengths[i]
                v = x[j]
                sq = v * v
                x[j] = sq
                total += sq * sin(v)
            end
            i += 1
        end
        return total
    end
end

# Sizes that grow, shrink, grow past everything before and repeat.
const CHOLESKY_SIZES = [(2, 3), (5, 8), (1, 2), (7, 11), (7, 11), (3, 4)]
const SCAN_LENGTHS = [[1, 3], [4, 4, 4, 4, 4, 4], [2], fill(6, 40), fill(6, 40), [5, 1, 5]]
const UNTIL_LENGTHS = [
    [2, 3, 0, 4], [3, 3, 3, 3, 3, 3, 3], [1, 0], vcat(fill(4, 50), 0, fill(4, 10)), fill(4, 80), [4, 4],
]

scan_x() = collect(0.5 .+ (1:8) ./ 20)

# Each case: the function, its copy compiled without the hints, and the
# arguments of successive calls.
cases() = [
    ("counted", block_cholesky, block_cholesky_nohint, [(blocks(H, K), H, K) for (H, K) in CHOLESKY_SIZES]),
    ("dynamic inner loop", scan_rows, scan_rows_nohint, [(scan_x(), l, 0.9) for l in SCAN_LENGTHS]),
    ("dynamic outer loop", rows_until, rows_until_nohint, [(scan_x(), l) for l in UNTIL_LENGTHS]),
]

if HINTS
    @testset "Packed cache size hints: gradients as without them" begin
        for (name, f, f_nohint, calls) in cases(), gradient in (combined_gradient, split_gradient)
            @testset "$name, $gradient" begin
                for args in calls
                    value, g = gradient(f, args...)
                    value_nohint, g_nohint = without_hints(() -> gradient(f_nohint, args...))
                    @test value === value_nohint
                    @test g == g_nohint
                    @test all(isfinite, g)
                end
            end
        end
    end

    @testset "Packed cache size hints: a sum of logs of the diagonal" begin
        # d/dP of sum(log(diag(chol(P)))), the log-determinant's half, is inv(P)/2
        # on the lower triangle's diagonal and inv(P) below it, for each block.
        H, K = 3, 5
        P = blocks(H, K)
        _, g = combined_gradient(block_cholesky, P, H, K)
        for h in 1:H
            o = (h - 1) * K * K
            A = reshape(P[(o + 1):(o + K * K)], K, K)
            S = Matrix{Float64}(undef, K, K)
            for j in 1:K, i in 1:K
                S[i, j] = A[max(i, j), min(i, j)]
            end
            Ainv = inv(S)
            for j in 1:K, i in j:K
                expected = i == j ? Ainv[i, i] / 2 : Ainv[i, j]
                @test g[o + (j - 1) * K + i] ≈ expected rtol = 1.0e-10
            end
        end
    end

    @testset "Packed cache size hints: concurrent calls" begin
        # The remembered counts are read and raised by every call at once; each
        # result must still be the one a call alone gets.
        calls = [(scan_x(), l) for l in UNTIL_LENGTHS]
        expected = [without_hints(() -> combined_gradient(rows_until_nohint, args...)) for args in calls]
        tasks = [Threads.@spawn combined_gradient(rows_until, calls[i]...) for _ in 1:8 for i in eachindex(calls)]
        results = fetch.(tasks)
        @test all(results[k] == expected[mod1(k, length(calls))] for k in eachindex(results))
    end

    function module_ir(f, argtypes)
        io = IOBuffer()
        Enzyme.Compiler.enzyme_code_llvm(io, f, Active, argtypes; raw = true, dump_module = true, debuginfo = :none)
        return String(take!(io))
    end

    @testset "Packed cache size hints: one global per buffer, none without them" begin
        argtypes = Tuple{Duplicated{Vector{Float64}}, Const{Int}, Const{Int}}
        ir = module_ir(block_cholesky, argtypes)
        hints = [m.captures[1] for m in eachmatch(r"^(@\S*sizehint\S*) = internal global i64 0"m, ir)]
        @test !isempty(hints)
        # The function that raises a hint is always inlined, so the module shows
        # the raise as an atomic store to the hint's global.
        for hint in hints
            @test occursin(Regex("load atomic i64, \\S+ \\Q$hint\\E monotonic"), ir)
            @test occursin(Regex("store atomic i64 \\S+, \\S+ \\Q$hint\\E monotonic"), ir)
        end
        ir = without_hints(() -> module_ir(block_cholesky_nohint, argtypes))
        @test !occursin("sizehint", ir)
    end
end
