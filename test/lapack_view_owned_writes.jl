using Enzyme, LinearAlgebra, Test

# A non-inlined stage reads x. A later non-inlined call allocates L, fills it
# from x and factors blocks of it in place with LAPACK through
# `reshape(view(L, r), K, K)`. The factorization writes only through the data
# pointer of L, which it loads from the parent field of the view it receives,
# and L is new, so nothing after the stage overwrites x and the stage rereads
# x in its reverse pass instead of taping it. The pointer is two loads deep in
# the view (parent, then data): with repair `owned_view_writes` libEnzyme
# follows such paths into argument memory, also through the stack slot that
# holds the reshaped view, and through a fill that writes the same array
# first. Before it, the whole later call counted as an unknown write.

@noinline function owned_view_distance(x, w)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += w[i] * x[i]^2
    end
    return s
end

@noinline function owned_view_fill!(L, x, K)
    n = length(x)
    @inbounds for g in 1:(length(L) ÷ (K * K))
        m = (g - 1) * K * K
        for j in 1:K, i in j:K
            L[m + (j - 1) * K + i] += (i == j ? K + 1.0 : 0.0) +
                0.1 * x[mod1((g - 1) * K + i, n)] * x[mod1((g - 1) * K + j, n)]
        end
    end
    return L
end

@noinline function owned_view_factor!(L, K)
    for g in 1:(length(L) ÷ (K * K))
        m = (g - 1) * K * K
        _, info = LAPACK.potrf!('L', reshape(view(L, (m + 1):(m + K * K)), K, K))
        if info > 0
            for j in 1:K
                L[m + (j - 1) * K + j] = NaN
            end
        end
    end
    return L
end

@noinline function owned_view_factors(x, K, G)
    L = zeros(G * K * K)
    owned_view_fill!(L, x, K)
    owned_view_factor!(L, K)
    return L
end

const owned_view_K = 3
const owned_view_G = 4

function owned_view_logdet(L)
    K = owned_view_K
    s = 0.0
    for g in 0:(owned_view_G - 1), j in 1:K
        s += log(L[g * K * K + (j - 1) * K + j])
    end
    return s
end

function owned_view_loss(x, w)
    d = owned_view_distance(x, w)
    return d + owned_view_logdet(owned_view_factors(x, owned_view_K, owned_view_G))
end

# The same factorization into an array the caller passes in, which the stage
# read first: the factorization does overwrite what the stage read, so the
# stage must tape it.
function borrowed_view_loss(x, w, L)
    d = owned_view_distance(L, w)
    owned_view_fill!(L, x, owned_view_K)
    owned_view_factor!(L, owned_view_K)
    return d + owned_view_logdet(L)
end

const owned_view_writes = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:owned_view_writes)

owned_view_ir(f, argtypes) = sprint() do io
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active, argtypes;
        dump_module = true, second_stage = false, debuginfo = :none
    )
end

# The stage has no tape if its augmented forward pass returns nothing, or if
# libEnzyme differentiates it in one pass, without an augmented forward pass.
const tape_free_owned_view_distance =
    r"define[^\n]*void @augmented_julia_owned_view_distance_"
rereads_owned_view_distance(ir) = occursin(tape_free_owned_view_distance, ir) ||
    (
    !occursin(r"define[^\n]*@augmented_julia_owned_view_distance_", ir) &&
        occursin(r"define[^\n]*@diffejulia_owned_view_distance_", ir)
)

function central_difference(f, x, k; h = 1.0e-6)
    xp = copy(x)
    xp[k] += h
    xm = copy(x)
    xm[k] -= h
    return (f(xp) - f(xm)) / 2h
end

@testset "LAPACK factorization of a view into a new array" begin
    x = collect(range(0.1, 0.9; length = 10))
    w = collect(range(0.5, 1.5; length = 10))
    dx = zero(x)
    autodiff(Reverse, owned_view_loss, Active, Duplicated(x, dx), Const(w))
    for k in eachindex(x)
        @test dx[k] ≈ central_difference(y -> owned_view_loss(y, w), x, k) rtol = 1.0e-6
    end
    ir = owned_view_ir(owned_view_loss, Tuple{Duplicated{Vector{Float64}}, Const{Vector{Float64}}})
    if VERSION < v"1.11-"
        @test rereads_owned_view_distance(ir) broken = !owned_view_writes
    else
        @test_skip rereads_owned_view_distance(ir)
    end
end

@testset "LAPACK factorization of a view into an argument read before" begin
    x = collect(range(0.1, 0.9; length = 10))
    w = collect(range(0.5, 1.5; length = 36))
    L0 = [0.01 * sin(i) for i in 1:36]
    loss(y, L) = borrowed_view_loss(y, w, copy(L))
    dx, dL = zero(x), zero(L0)
    L = copy(L0)
    autodiff(Reverse, borrowed_view_loss, Active, Duplicated(x, dx), Const(w), Duplicated(L, dL))
    for k in eachindex(x)
        @test dx[k] ≈ central_difference(y -> loss(y, L0), x, k) rtol = 1.0e-6
    end
    for k in eachindex(L0)
        @test dL[k] ≈ central_difference(M -> loss(x, M), L0, k) rtol = 1.0e-5 atol = 1.0e-8
    end
end
