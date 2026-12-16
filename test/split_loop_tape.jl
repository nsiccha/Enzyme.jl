using Enzyme, Test

# A call in a loop is differentiated in two functions (split mode): the augmented pass runs
# the call and writes a tape, and the reverse pass reads it. Two things made loops in them
# slow that are fast where the same code is inlined into the differentiated function:
#
# - a value that a loop carries from one iteration to the next, and that is only used after
#   the loop, was taped in every iteration, in a buffer grown with `realloc`. It is taped
#   once for each entry of the loop;
# - the tape leaves the function that writes it, so LLVM could not tell it from the arrays
#   the loop reads and writes, and did not vectorize the loop.

# Whether each column of `idx` counts up by one, a flag that every iteration updates. `x[j]`
# counts if column `j` does.
@noinline function slt_runs(x, idx)
    s = 0.0
    @inbounds for j in axes(idx, 2)
        first = idx[1, j] - 1
        good = true
        for i in axes(idx, 1)
            good &= idx[i, j] == first + i
        end
        if good
            s += x[j] * x[j]
        end
    end
    return s
end

# The column's smallest entry is the index of the element that counts.
@noinline function slt_minimum(x, idx)
    s = 0.0
    @inbounds for j in axes(idx, 2)
        m = typemax(Int)
        for i in axes(idx, 1)
            m = min(m, idx[i, j])
        end
        s += x[m] * x[j]
    end
    return s
end

# The slot of each entry of the column's first row in `keys`, by a search whose number of
# iterations is not known at its start.
@noinline function slt_search(x, idx, keys)
    s = 0.0
    @inbounds for j in axes(idx, 2)
        lo, n = 0, length(keys)
        while n > 0
            half = n >>> 1
            if keys[lo + half + 1] < idx[1, j]
                lo += half + 1
                n -= half + 1
            else
                n = half
            end
        end
        s += x[lo + 1] * x[lo + 1]
    end
    return s
end

# The last value of a sum that a loop runs up, used in a product.
@noinline function slt_partial(x, idx)
    s = 0.0
    @inbounds for j in axes(idx, 2)
        t = 0.0
        for i in axes(idx, 1)
            t += x[idx[i, j]]
        end
        s += t * t
    end
    return s
end

# A running product down the columns of `buf`, which the next call writes again.
@noinline function slt_scan!(buf, x, idx)
    m, n = size(idx)
    @inbounds for j in 1:n
        o = idx[1, j] - 1
        for i in 1:m
            a = 1 - x[o + i]
            buf[(j - 1) * m + i] = j == 1 ? a : buf[(j - 2) * m + i] * a
        end
    end
    s = 0.0
    @inbounds for k in eachindex(buf)
        s += buf[k]
    end
    return s
end

function slt_cells(f::F, x, cells, args...) where {F}
    s = 0.0
    for idx in cells
        s += f(x, idx, args...)
    end
    return s
end
function slt_cells!(buf, x, cells)
    s = 0.0
    for idx in cells
        s += slt_scan!(buf, x, idx)
    end
    return s
end

# A flag and a running minimum of a single loop, used after it.
function slt_flag(x, idx)
    good = true
    @inbounds for i in eachindex(idx)
        good &= idx[i] == i
    end
    return good ? x[1] * x[2] : 0.0
end
function slt_smallest(x, idx)
    m = typemax(Int)
    @inbounds for i in eachindex(idx)
        m = min(m, idx[i])
    end
    return @inbounds x[m] * x[1]
end

# The optimized module of the derivative that the call compiles: the code that runs. Plain
# shadow accumulation, as with one thread, since atomic updates do not vectorize.
function slt_running_ir(f, args...)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            Enzyme.Compiler.DumpPostOpt[] = true
            try
                autodiff(set_atomic_add(Reverse, false), f, Active, args...)
            finally
                Enzyme.Compiler.DumpPostOpt[] = false
            end
        end
        flush(io)
        return read(path, String)
    finally
        close(io)
        rm(path; force = true)
    end
end

# The definitions in `ir` whose name starts with `prefix`.
function slt_definitions(ir, prefix)
    defs = String[]
    for part in split(ir, "\ndefine ")[2:end]
        header = first(split(part, '\n'))
        occursin(Regex("@\"?" * prefix), header) && push!(defs, first(split(part, "\n}")))
    end
    return defs
end

@testset "Loops of a call differentiated in split mode" begin
    x = [0.3 + 0.1 * sin(0.7i) for i in 1:64]
    up = [i + j for i in 1:24, j in 1:5]
    broken = copy(up)
    broken[9, 2] += 1
    broken[24, 4] -= 3
    cells = [up, broken, up .+ 3]

    # `f` of one cell at a time, where the call is not in a loop.
    function one_by_one(f, args...)
        dx = zero(x)
        for idx in cells
            autodiff(Reverse, f, Active, Duplicated(x, dx), Const(idx), map(Const, args)...)
        end
        return dx
    end

    keys = collect(2:2:40)
    for (f, args) in ((slt_runs, ()), (slt_minimum, ()), (slt_search, (keys,)), (slt_partial, ()))
        @testset "$f" begin
            dx = zero(x)
            autodiff(
                Reverse, Const(slt_cells), Active,
                Const(f), Duplicated(x, dx), Const(cells), map(Const, args)...,
            )
            @test dx ≈ one_by_one(f, args...) rtol = 1.0e-13
            fd = map(eachindex(x)) do i
                h = 1.0e-5
                hi, lo = copy(x), copy(x)
                hi[i] += h
                lo[i] -= h
                (slt_cells(f, hi, cells, args...) - slt_cells(f, lo, cells, args...)) / 2h
            end
            @test dx ≈ fd rtol = 1.0e-8
        end
    end

    # The tape holds the last value of the flag or the minimum, not a buffer of them.
    @testset "the tape of $f" for f in (slt_flag, slt_smallest)
        T = Enzyme.tape_type(
            ReverseSplitModified(ReverseSplitNoPrimal, Val((false, false, false))),
            Const{typeof(f)}, Active, Duplicated{Vector{Float64}}, Const{Vector{Int}},
        )
        @test !any(S -> S <: Union{Ptr, Core.LLVMPtr}, fieldtypes(T))
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(collect(1:40)))
        @test dx[1:2] ≈ (f === slt_flag ? [x[2], x[1]] : [2x[1], 0])
        @test iszero(dx[3:end])
    end

    @testset "a loop that writes the tape" begin
        buf = zeros(24, 5)
        dbuf, dx = zero(buf), zero(x)
        runs = [up, up .+ 3, up .+ 20]
        autodiff(
            Reverse, Const(slt_cells!), Active,
            Duplicated(buf, dbuf), Duplicated(x, dx), Const(runs),
        )
        @test iszero(dbuf)
        rx = zero(x)
        for idx in runs
            autodiff(Reverse, slt_scan!, Active, Duplicated(zero(buf), zero(buf)), Duplicated(x, rx), Const(idx))
        end
        @test dx ≈ rx rtol = 1.0e-14

        if Base.JLOptions().check_bounds != 1
            ir = slt_running_ir(
                Const(slt_cells!), Duplicated(buf, dbuf), Duplicated(x, dx), Const(runs),
            )
            # Only the loop of the running product multiplies: the augmented pass writes the
            # product and tapes its factors, and the reverse pass adds to both shadows. From
            # Julia 1.11 on, the reverse loop loads the data pointers of the shadows again in
            # every iteration, also where the call is inlined, and is not vectorized.
            prefixes = VERSION < v"1.11-" ?
                ("augmented_julia_slt_scan", "diffejulia_slt_scan") :
                ("augmented_julia_slt_scan",)
            for prefix in prefixes
                defs = slt_definitions(ir, prefix)
                @test !isempty(defs)
                @test all(occursin(r"fmul [^<\n]*<\d+ x double>", def) for def in defs)
            end
        end
    end
end
