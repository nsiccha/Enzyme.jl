using Enzyme, Test

# On Julia 1.10, `max(x, 0.0)` and `min(x, 0.0)` test the sign bit of `x`, and
# `ifelse(c, x, 0.0)` selects on another condition: each is a `select` between a
# float and the constant 0.0, which type analysis types as "may be anything". When
# the result is stored into an array whose element type type analysis has also
# lost, here one read from a vararg tuple of `Ref` slots after a large isbits pack,
# as in ReactiveKernels' non-allocating kernel calls, libEnzyme printed `Cannot
# deduce type of store ... assumed {[-1]:Float@double}` (`float_select_types`).
# The gradients were already right.

function relu_into!(dest, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = max(a[i] - b[i], 0.0)
    end
    return nothing
end
function negpart_into!(dest, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = min(a[i] - b[i], 0.0)
    end
    return nothing
end
function gated_into!(dest, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = ifelse(b[i] > 0.0, a[i], 0.0)
    end
    return nothing
end

# The trailing vararg is a tuple of cache slots; an isbits pack precedes it.
struct SlotKernel{F}
    f::F
end
function (k::SlotKernel)(a::Vector{Float64}, contexts::Vararg{Any, N}) where {N}
    caches = getfield(contexts, N)
    pack = getfield(contexts, 1)
    b = getfield(contexts, 2)
    k.f(caches[pack[1]][], a, b)
    return nothing
end

# Compile and run the derivative, returning the gradients in `a` and `b` and what
# compilation printed to stderr.
function slot_gradient(f, a, b, w)
    n = length(a)
    da, db = zero(a), zero(b)
    caches = (Ref(zeros(n)), Ref(zeros(n)), Ref(zeros(n)))
    dcaches = (Ref(zeros(n)), Ref(copy(w)), Ref(zeros(n)))
    pack = (2, ntuple(Float64, 40)...)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            autodiff(
                Reverse, Const(SlotKernel(f)), Const, Duplicated(a, da), Const(pack),
                Duplicated(b, db), Duplicated(caches, dcaches)
            )
        end
        flush(io)
        return da, db, read(path, String), caches[2][]
    finally
        close(io)
        rm(path; force = true)
    end
end

@testset "float select against zero stored into a reloaded slot" begin
    a = [0.3, -1.0, 2.0, 0.6, -0.2]
    b = [0.1, 0.4, -1.0, 0.5, 0.3]
    w = [1.0, 2.0, 3.0, 4.0, 5.0]
    d = a .- b
    for (f, primal, da_ref, db_ref) in (
            (relu_into!, max.(d, 0.0), w .* (d .> 0), -w .* (d .> 0)),
            (negpart_into!, min.(d, 0.0), w .* (d .< 0), -w .* (d .< 0)),
            (gated_into!, ifelse.(b .> 0.0, a, 0.0), w .* (b .> 0.0), zero(w)),
        )
        da, db, log, out = slot_gradient(f, copy(a), copy(b), w)
        @test out == primal
        @test da ≈ da_ref
        @test db ≈ db_ref
        @test !occursin("Cannot deduce type of store", log)
    end
end
