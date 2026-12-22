using Enzyme, LinearAlgebra, Test

# A `Const` array beside active data in an object on the heap.
#
# `Ref((A, transpose(x)))` passed to a function that is not inlined stays a heap object,
# which holds the constant `A` beside the active `x`. The constant-field proof
# (src/compiler/constant_fields.jl) followed stack slots only, so the mixed-activity
# handler gave `A` a zero-filled copy on every call, however little of it was needed. The
# proof now follows an object the function allocates while nothing else can reach it.
#
# The object must not hide the use of a `Const` array as temporary storage for
# differentiated values (test/const_temporary_storage.jl), nor active data that reaches
# the same field, nor an object that escapes.

const HCFStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline hcf_product!(out, held) = mul!(out, held[][1], held[][2])
hcf_ref(x, A, out) = sum(abs2, hcf_product!(out, Ref((A, transpose(x)))))

mutable struct HCFHeld{A, X}
    a::A
    x::X
end
@noinline function hcf_read(h)
    s = 0.0
    for i in eachindex(h.x)
        s += h.a[i] * h.x[i]
    end
    return s
end
hcf_mutable(x, A, u) = u * hcf_read(HCFHeld(A, x))
# The field holds `Const` data on one branch and active data on the other.
function hcf_swapped(x, A, u)
    h = HCFHeld(A, x)
    u > 0.5 && (h.a = x)
    return u * hcf_read(h)
end
const HCF_SINK = Ref{Any}(nothing)
function hcf_escaping(x, A, u)
    h = HCFHeld(A, x)
    HCF_SINK[] = h
    return u * hcf_read(h)
end

# `A` filled with differentiated values and read back, directly or through the object.
@noinline function hcf_fill!(a, x)
    for i in eachindex(a)
        a[i] = 2 * x[i]
    end
    return nothing
end
function hcf_scratch(x, A, u)
    hcf_fill!(A, x)
    return u * hcf_read(HCFHeld(A, x))
end
@noinline function hcf_fill_read(h, u)
    a, x = h[]
    for i in eachindex(a)
        a[i] = u * x[i]
    end
    s = 0.0
    for i in eachindex(h[][1])
        s += h[][1][i]^2
    end
    return s
end
hcf_scratch_inside(x, A, u) = hcf_fill_read(Ref((A, x)), u)

# A pointer read from a stack tuple and stored into an object: written on the way, or not.
@noinline function hcf_tuple_written(t::Tuple, u)
    a, x = t
    for i in eachindex(a)
        a[i] = u * x[i]
    end
    return hcf_read(HCFHeld(a, x))
end
hcf_scratch_tuple(x, A, u) = hcf_tuple_written((A, x), u)
@noinline hcf_tuple_read(t::Tuple, u) = u * hcf_read(HCFHeld(t[1], t[2]))
hcf_tuple(x, A, u) = hcf_tuple_read((A, x), u)

function hcf_grad!(dx, f, x, consts...)
    fill!(dx, 0)
    autodiff(Reverse, f, Active, Duplicated(x, dx), map(Const, consts)...)
    return dx
end
function hcf_product_grad!(dx, dout, x, A, out)
    fill!(dx, 0)
    fill!(dout, 0)
    autodiff(Reverse, hcf_ref, Active, Duplicated(x, dx), Const(A), Duplicated(out, dout))
    return dx
end

# Bytes a warm call allocates.
function hcf_bytes(f, args...)
    f(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(f(args...)))
    end
    return best
end

@testset "Const matrix beside active data in a Ref" begin
    bytes = Int[]
    for m in (13, 103)
        A = [sin(i + 2j) for i in 1:m, j in 1:7]
        x = [cos(3i - j) for i in 1:5, j in 1:7]
        A0 = copy(A)
        dx, out, dout = zero(x), zeros(m, 5), zeros(m, 5)
        @test hcf_product_grad!(dx, dout, x, A, out) ≈ 2 * (x * A') * A rtol = 1.0e-10
        @test A == A0
        push!(bytes, hcf_bytes(hcf_product_grad!, dx, dout, x, A, out))
    end
    # No copy of `A`: what a warm call allocates does not depend on its size. On Julia 1.12
    # the proof does not follow `A` through all of `mul!`, from a stack tuple either.
    if VERSION < v"1.11-"
        @test bytes[1] == bytes[2]
    end
end

# Bytes of a warm call at n = 3, which the same call at n = 400 has to match.
const HCF_SMALL = Dict{Any, Int}()

@testset "Const vector in a mutable object, n = $n" for n in (3, 400)
    x = [0.1 + cos(3i) for i in 1:n]
    A = [1.0 + sin(i) for i in 1:n]
    A0, dx = copy(A), zero(x)
    @test hcf_grad!(dx, hcf_mutable, x, A, 0.7) ≈ 0.7 .* A rtol = 1.0e-10
    @test hcf_grad!(dx, hcf_tuple, x, A, 0.7) ≈ 0.7 .* A rtol = 1.0e-10
    for f in (hcf_mutable, hcf_tuple)
        bytes = hcf_bytes(hcf_grad!, dx, f, x, A, 0.7)
        @test bytes == get!(HCF_SMALL, f, bytes)
    end
    # Active data in the same field keeps its derivative.
    @test hcf_grad!(dx, hcf_swapped, x, A, 0.7) ≈ 1.4 .* x rtol = 1.0e-10
    @test hcf_grad!(dx, hcf_swapped, x, A, 0.3) ≈ 0.3 .* A rtol = 1.0e-10
    # Other code can reach the object.
    @test hcf_grad!(dx, hcf_escaping, x, A, 0.7) ≈ 0.7 .* A rtol = 1.0e-10
    @test HCF_SINK[].a === A
    @test A == A0
end

@testset "Const data used as temporary storage is still not taken as read-only" begin
    x = [0.1 + cos(3i) for i in 1:50]
    dx = zero(x)
    @test_throws HCFStorageError hcf_grad!(dx, hcf_scratch, x, ones(50), 0.7)
    @test hcf_grad!(dx, hcf_scratch_inside, x, ones(50), 0.7) ≈ 2 * 0.7^2 .* x rtol = 1.0e-10
end
