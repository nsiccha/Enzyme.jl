using Enzyme, Test
using Enzyme: EnzymeRules

# Where a call is differentiated in two functions (split mode), the reverse pass of the callee
# was passed the primal of every argument, so a number computed for the call was taped, whether
# or not that reverse pass reads it. A function that calls itself allocates its tape, so passing
# a sum on to a call of itself cost one allocation in every call: Base's pairwise `cumsum` does.

# c[lo:hi] = s .+ cumsum(v[lo:hi]); returns sum(v[lo:hi]). The sum passed on is only added to.
@noinline function icp_prefix!(c, v, s, lo, hi)
    if hi - lo < 8
        t = 0.0
        for i in lo:hi
            t += @inbounds v[i]
            @inbounds c[i] = s + t
        end
        return t
    end
    mid = (lo + hi) >> 1
    a = icp_prefix!(c, v, s, lo, mid)
    b = icp_prefix!(c, v, s + a, mid + 1, hi)
    return a + b
end

# The same through two functions that call each other, which also scale what they pass on. Such
# functions still tape the tapes of each other's calls, but no number.
@noinline function icp_mutual_a!(c, v, s, lo, hi)
    if hi - lo < 4
        for i in lo:hi
            @inbounds c[i] = s - v[i]
        end
        return @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_mutual_b!(c, v, 0.5 * s, lo, mid)
    return a + icp_mutual_b!(c, v, s - a, mid + 1, hi)
end
@noinline function icp_mutual_b!(c, v, s, lo, hi)
    a = icp_mutual_a!(c, v, s, lo, hi)
    return muladd(2.0, a, -s)
end

# Functions whose reverse pass reads the number passed on, each in another way.
@noinline function icp_square!(c, v, s, lo, hi)
    if hi - lo < 4
        for i in lo:hi
            @inbounds c[i] = (s + v[i])^2
        end
        return @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_square!(c, v, s, lo, mid)
    return a + icp_square!(c, v, s + a, mid + 1, hi)
end
@noinline function icp_divide!(c, v, s, lo, hi)
    if hi - lo < 4
        for i in lo:hi
            s /= 1.5 + @inbounds v[i]
        end
        @inbounds c[lo] = s
        return @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_divide!(c, v, s, lo, mid)
    return a + icp_divide!(c, v, s + a, mid + 1, hi)
end
@noinline function icp_branch!(c, v, s, lo, hi)
    if hi - lo < 4
        for i in lo:hi
            @inbounds c[i] = s + v[i] > 0.1 ? 3.0 * v[i] : s
        end
        return @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_branch!(c, v, s, lo, mid)
    return a + icp_branch!(c, v, s + a, mid + 1, hi)
end
# The number goes through memory that the function allocates, and is read back.
@noinline function icp_memory!(c, v, s, lo, hi)
    if hi - lo < 4
        r = Ref(s)
        for i in lo:hi
            r[] += @inbounds v[i]
            @inbounds c[i] = r[] * r[]
        end
        return @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_memory!(c, v, s, lo, mid)
    return a + icp_memory!(c, v, s + a, mid + 1, hi)
end
# What the call returns holds the number, and the caller squares it.
@noinline function icp_returned!(c, v, s, lo, hi)
    if hi - lo < 4
        @inbounds c[lo] = s
        return s + @inbounds v[lo]
    end
    mid = (lo + hi) >> 1
    a = icp_returned!(c, v, s, lo, mid)
    b = icp_returned!(c, v, s + a, mid + 1, hi)
    return 0.1 * (b * b)
end

const ICP_NEEDED = (icp_square!, icp_divide!, icp_branch!, icp_memory!, icp_returned!)

struct IcpRun{F}
    f::F
end
(r::IcpRun)(c, v) = (r.f(c, v, 0.3, 1, length(v)); nothing)
icp_cumsum!(c, v) = (cumsum!(c, v); nothing)

# A callee that does not call itself, in a loop: the numbers passed to it took a buffer.
@noinline function icp_shift!(c, i, s)
    @inbounds c[i] += s
    return nothing
end
function icp_loop!(c, v)
    for i in eachindex(v)
        icp_shift!(c, i, @inbounds(v[i]) + 1.0)
    end
    return nothing
end

icp_input(n) = [0.2 * sin(i) for i in 1:n]
icp_seed(n) = [cos(0.7 * i) for i in 1:n]

icp_reverse!(mode, f::F, c, dc, v, dv) where {F} =
    (autodiff(mode, Const(f), Const, Duplicated(c, dc), Duplicated(v, dv)); nothing)

function icp_gradient(f::F, n; mode = Reverse) where {F}
    v = icp_input(n)
    dv = zero(v)
    icp_reverse!(mode, f, zero(v), icp_seed(n), v, dv)
    return dv
end

function icp_value(f::F, v, w) where {F}
    c = zero(v)
    f(c, v)
    return sum(w .* c)
end

# Compare every component where the gradient is known. For the other functions, use
# directional differences so the number of primal evaluations stays independent of n.
function icp_check_gradient(f::F, dv) where {F}
    n = length(dv)
    w = icp_seed(n)
    if f === icp_cumsum! || f === IcpRun(icp_prefix!)
        @test dv ≈ reverse(cumsum(reverse(w)))
        return nothing
    elseif f === icp_loop!
        @test dv ≈ w
        return nothing
    end
    v = icp_input(n)
    h = 1.0e-6
    for d in (ones(n), [sin(0.37 * i) for i in 1:n], [cos(1.13 * i) for i in 1:n])
        hi = icp_value(f, v .+ h .* d, w)
        lo = icp_value(f, v .- h .* d, w)
        @test sum(dv .* d) ≈ (hi - lo) / (2h) rtol = 1.0e-6 atol = 1.0e-8
    end
    return nothing
end

icp_tape(f, args...) = EnzymeRules.tape_type(
    first(autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, args...))
)

icp_tapes_number(T) = T <: AbstractFloat || (isconcretetype(T) && any(icp_tapes_number, fieldtypes(T)))

icp_bytes(f::F, c, dc, v, dv) where {F} = @allocated icp_reverse!(Reverse, f, c, dc, v, dv)
function icp_allocated(f::F, n) where {F}
    v = icp_input(n)
    c, dc, dv = zero(v), icp_seed(n), zero(v)
    icp_bytes(f, c, dc, v, dv)
    fill!(c, 0)
    fill!(dv, 0)
    copyto!(dc, icp_seed(n))
    return icp_bytes(f, c, dc, v, dv)
end

const ICP_SIGNATURE =
    (Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}, Active{Float64}, Const{Int}, Const{Int})

@testset "a primal no reverse pass reads is not taped" begin
    @test Enzyme.has_dogfood_repair(:ignored_call_primals)
    @test Enzyme.Compiler.SHARED_CALLEES_KEY_IGNORED_PRIMALS[]
    @test icp_tape(icp_prefix!, ICP_SIGNATURE...) === Nothing
    @test !icp_tapes_number(icp_tape(icp_mutual_a!, ICP_SIGNATURE...))
    @test icp_tape(Base._accumulate_pairwise!, Const{typeof(Base.add_sum)}, ICP_SIGNATURE...) === Nothing
    for f in (IcpRun(icp_prefix!), icp_cumsum!, icp_loop!)
        for n in (5, 50, 300, 1000, 10_000)
            @test icp_allocated(f, n) == 0
        end
    end
end

@testset "a primal a reverse pass reads is taped" begin
    for f in ICP_NEEDED
        @test icp_tapes_number(icp_tape(f, ICP_SIGNATURE...))
    end
end

@testset "gradients" begin
    fs = (IcpRun(icp_prefix!), IcpRun(icp_mutual_a!), icp_cumsum!, icp_loop!, map(IcpRun, ICP_NEEDED)...)
    for f in fs, n in (3, 30, 300)
        dv = icp_gradient(f, n)
        icp_check_gradient(f, dv)
        @test icp_gradient(f, n; mode = set_runtime_activity(Reverse)) ≈ dv
    end
    # Keep Base's pairwise evaluation order, including its rounding.
    v = icp_input(10_000)
    c, dv, seed = zero(v), zero(v), icp_seed(length(v))
    expected = cumsum(v)
    icp_reverse!(Reverse, icp_cumsum!, c, copy(seed), v, dv)
    @test c == expected
    @test dv ≈ reverse(cumsum(reverse(seed)))

    # Check both directions, including the loop that divides its running value.
    for f in fs
        v, n = icp_input(40), 40
        dvs = (zero(v), zero(v))
        autodiff(
            Reverse, Const(f), Const, BatchDuplicated(zero(v), (icp_seed(n), 2 .* icp_seed(n))),
            BatchDuplicated(v, dvs)
        )
        @test dvs[1] ≈ icp_gradient(f, n)
        @test dvs[2] ≈ 2 .* dvs[1]
    end
end

# Two functions that call the same callee call one derivative of it, made from the code the callee
# has where it is differentiated first. `S` only makes the callers of each setting functions of
# their own, so that their derivatives are compiled with that setting.
struct IcpCallerA{S} end
function (::IcpCallerA)(c, v)
    icp_prefix!(c, v, v[1] * v[2], 1, length(v))
    icp_square!(c, v, c[2], 2, length(v))
    return nothing
end
struct IcpCallerB{S} end
function (::IcpCallerB)(c, v)
    icp_square!(c, v, 2.0 * v[3], 1, length(v))
    icp_prefix!(c, v, c[1], 3, length(v))
    c .*= 2
    return nothing
end

function icp_shared_count()
    stats = Enzyme.Compiler.shared_callee_stats()
    return stats.compiled + stats.reused
end

@testset "shared derivatives of callees: $shared" for shared in (true, false)
    before = Enzyme.Compiler.SharedCalleeDerivatives[]
    Enzyme.Compiler.SharedCalleeDerivatives[] = shared
    try
        count = icp_shared_count()
        for (f, n) in ((IcpCallerA{shared}(), 60), (IcpCallerB{shared}(), 60), (IcpCallerA{shared}(), 61))
            icp_check_gradient(f, icp_gradient(f, n))
        end
        supported = Enzyme.Compiler.SHARED_CALLEES_SUPPORTED[]
        @test (icp_shared_count() > count) == (shared && supported)
    finally
        Enzyme.Compiler.SharedCalleeDerivatives[] = before
    end
end
