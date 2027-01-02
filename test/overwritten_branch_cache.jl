using Enzyme, Test

# The reverse of a block that several paths merge in branches to the reverse of
# the path the forward pass took. Where the branch conditions cannot be computed
# again, libEnzyme records the choice: each predecessor of the merge stores its
# index into a cache, one slot per loop iteration, before its terminator.
#
# A predecessor that either jumps to the merge or goes on to a later arm stores
# its index on both paths, and the later arm then stores another index into the
# same slot. The reverse pass must read the last one. libEnzyme tagged all of
# these stores, and the load, with one `!invariant.group`, which tells LLVM that
# every load and store through one pointer carries the same value. LLVM could
# then take the first store for the value of the slot. It did so where the
# address of the load and of that store became the same value, as in a first
# reverse iteration that loop unrolling peels off: the derivative of that one
# iteration followed the wrong arm, without an error, and only for some loop
# lengths and some target CPUs.
#
# With the repair `overwritten_branch_cache` such a cache carries no invariant
# group. A cache that each iteration stores once keeps it.

const OVERWRITE_REPAIRED = Enzyme.has_dogfood_repair(:overwritten_branch_cache)

# The first two conditions' blocks branch either to the merge or on to a later
# arm. `k[i]` is read on some paths only, so the choice of arm is cached.
function early_arms(x, k, s)
    acc = 0.0
    @inbounds for i in eachindex(x)
        t = x[i] * s
        v = if t < 0.0
            t
        elseif k[i] == 0
            t * t
        elseif t < 33.0
            exp(t)
        else
            t * t * t
        end
        acc += v
    end
    return acc
end

function early_arms_derivative(x, k, s)
    d = 0.0
    for i in eachindex(x)
        t = x[i] * s
        d += t < 0.0 ? x[i] : k[i] == 0 ? 2 * t * x[i] : t < 33.0 ? exp(t) * x[i] : 3 * t^2 * x[i]
    end
    return d
end

# Every arm is a call Julia does not inline, so each predecessor of the merge
# branches to the merge only, and each iteration stores one index.
@noinline arm_a(t) = 2 * t
@noinline arm_b(t) = t * t
@noinline arm_c(t) = exp(t)
@noinline arm_d(t) = t * t * t

function late_arms(x, k, s)
    acc = 0.0
    @inbounds for i in eachindex(x)
        t = x[i] * s
        v = if t < 0.0
            arm_a(t)
        elseif k[i] == 0
            arm_b(t)
        elseif t < 33.0
            arm_c(t)
        else
            arm_d(t)
        end
        acc += v
    end
    return acc
end

function late_arms_derivative(x, k, s)
    d = 0.0
    for i in eachindex(x)
        t = x[i] * s
        d += t < 0.0 ? 2 * x[i] : k[i] == 0 ? 2 * t * x[i] : t < 33.0 ? exp(t) * x[i] : 3 * t^2 * x[i]
    end
    return d
end

# Each of the four arms is the last one for some length.
const ARM_X = [-1.0, 0.5, 2.0, 40.0, 0.25, -3.0, 1.5, 50.0, 0.75, 2.5, 35.0]
const ARM_K = [1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1]
const ARM_TYPES = Tuple{Const{Vector{Float64}}, Const{Vector{Int}}, Active{Float64}}

# The stores of a branch index or flag into a cache, in the derivative as
# libEnzyme leaves it, before LLVM optimizes it again.
# Before upstream Enzyme #4374 each predecessor stored a constant literal;
# from #4374 onward predecessor indices are merged via a PHI in ctx and stored
# once per cache slot.
function branch_cache_stores(f)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active, ARM_TYPES;
        raw = true, dump_module = true, second_stage = false, debuginfo = :none
    )
    lines = split(String(take!(io)), '\n')
    const_stores = filter(contains(r"store i(1|8) (\d+|true|false), "), lines)
    phi_stores = filter(contains(r"store i(1|8) %[^,]+, "), lines)
    phis = filter(contains(r"phi i(1|8) "), lines)
    return (
        total = length(const_stores),
        tagged = count(contains("!invariant.group"), const_stores),
        phis = length(phis),
        phi_total = length(phi_stores),
        phi_tagged = count(contains("!invariant.group"), phi_stores),
    )
end

@testset "Arms that a block reaches directly or through a later block" begin
    for (f, derivative) in ((early_arms, early_arms_derivative), (late_arms, late_arms_derivative))
        for n in 0:length(ARM_X), s in (1.0, 0.9)
            x = ARM_X[1:n]
            k = ARM_K[1:n]
            expected = derivative(x, k, s)
            @test autodiff(Reverse, f, Active, Const(x), Const(k), Active(s))[1][3] ≈ expected rtol = 1.0e-12
            (_, _, gradient), primal = autodiff(ReverseWithPrimal, f, Active, Const(x), Const(k), Active(s))
            @test gradient ≈ expected rtol = 1.0e-12
            @test primal == f(x, k, s)
            @test autodiff(set_runtime_activity(Reverse), f, Active, Const(x), Const(k), Active(s))[1][3] ≈ expected rtol = 1.0e-12
            @test autodiff(Forward, f, Const(x), Const(k), Duplicated(s, 1.0))[1] ≈ expected rtol = 1.0e-12
        end
    end
end

@testset "A cache slot stored more than once carries no invariant group" begin
    early = branch_cache_stores(early_arms)
    late = branch_cache_stores(late_arms)
    if early.total == 0 && late.total == 0
        # Upstream Enzyme #4374 merges predecessor indices via a PHI in ctx and
        # issues a single store per cache slot per iteration, so no cache slot is
        # overwritten by multiple predecessors.
        @test early.phis >= 1
        @test early.phi_total >= 1
        @test late.phis >= 1
        @test late.phi_total >= 1
        if Base.libllvm_version < v"18" &&
                Enzyme.has_dogfood_repair(:reused_local_variables)
            @test early.phi_tagged == 0
            @test late.phi_tagged == 0
        else
            @test early.phi_tagged == early.phi_total
            @test late.phi_tagged == late.phi_total
        end
    else
        # The choice of arm is cached, by more than one block.
        @test early.total >= 3
        if OVERWRITE_REPAIRED
            @test early.tagged == 0
        end
        # Where each iteration stores one index the group holds and stays. Before
        # LLVM 18, libEnzyme sets none (repair `reused_local_variables`).
        @test late.total >= 3
        if Base.libllvm_version < v"18" &&
                Enzyme.has_dogfood_repair(:reused_local_variables)
            @test late.tagged == 0
        else
            @test late.tagged > 0
        end
    end
end

# A plain-Julia program that this fold made wrong on a host that does not unroll
# the loops above. It merges a sorted copy of each input into two buffers that it
# swaps after every input, and sorts an input only when it is not sorted already.
# With registered Enzyme.jl 0.13.225 and stock `Enzyme_jll` 0.0.318 (0.0.312 too),
# Julia 1.10.12 on a host LLVM names `generic`, static Reverse returned a zero
# gradient for an unsorted input, without an error; runtime activity was right
# (Enzyme snag `enzyme-jl-revers-8d9f08c6`). Under registered Enzyme.jl, libEnzyme
# `1d733454` gives zero and `7eda089c`, which adds `overwritten_branch_cache`, the
# right gradient.
#
# Enzyme.jl hides the defect from a library without the repair as well: on LLVM
# 15 through 23 `strip_unsafe_load_invariant_groups!` takes the group off the
# cache's loads before every GVN (repair `gvn_erased_invariant_group_load`), and
# with that pass switched off the stock library returned zero again. So here the
# check fails only when both are missing.
function merge_sorted!(rv, a, b)
    i, j = 1, 1
    for k in 1:(length(a) + length(b))
        if j > length(b) || (i <= length(a) && !isless(b[j], a[i]))
            rv[k] = a[i]
            i += 1
        else
            rv[k] = b[j]
            j += 1
        end
    end
    return rv
end

function combine2(a1, a2)
    total = length(a1) + length(a2)
    sorted, scratch = Vector{Float64}(undef, total), Vector{Float64}(undef, total)
    n = 0
    for a in (a1, a2)
        b = issorted(a) ? a : sort(a)
        merge_sorted!(scratch, view(sorted, 1:n), b)
        n += length(b)
        sorted, scratch = scratch, sorted
    end
    return sorted
end

function combine_va(args::Vararg{Any, N}) where {N}
    total = sum(length, args; init = 0)
    sorted, scratch = Vector{Float64}(undef, total), Vector{Float64}(undef, total)
    n = 0
    for a in args
        b = issorted(a) ? a : sort(a)
        merge_sorted!(scratch, view(sorted, 1:n), b)
        n += length(b)
        sorted, scratch = scratch, sorted
    end
    return view(sorted, 1:n)
end

function unique_adjacent(x)
    rv = eltype(x)[]
    for v in x
        (isempty(rv) || v != last(rv)) && push!(rv, v)
    end
    return rv
end

# The shape the snag was met in: the sorted union of a constant and the input.
@noinline combine_unique(args...) = unique_adjacent(combine_va(args...))

sumsq_combine_after(x) = sum(abs2, combine2(x, [0.5]))
sumsq_combine_before(x) = sum(abs2, combine2([0.5], x))
sumsq_combine_twice(x) = sum(abs2, combine2(x, 2 .* x))
sumsq_combine_unique(x) = sum(abs2, combine_unique([0.5], x))

@testset "A merge of sorted copies into swapped buffers" begin
    # No entry equals 0.5 or twice another: `unique_adjacent` keeps one of two
    # equal values, and the sum jumps there.
    x = [0.7, 1.5, -0.25]
    cases = (
        (sumsq_combine_after, 2), (sumsq_combine_before, 2),
        # No constant input: not a question of mixed activity.
        (sumsq_combine_twice, 10),
        (sumsq_combine_unique, 2),
    )
    for (f, scale) in cases
        @test Enzyme.gradient(Reverse, f, x)[1] ≈ scale .* x
        # Sorted already: the input itself flows into the merge, not a copy.
        @test Enzyme.gradient(Reverse, f, sort(x))[1] ≈ scale .* sort(x)
    end
end
