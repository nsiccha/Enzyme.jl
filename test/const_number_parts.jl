# Repair `const_number_parts`: a value with several numbers in it can go into an array at once. LLVM writes a `ComplexF32`, or an
# immutable object of two four-byte fields, as one integer. Reverse compared only where such a write and a later read begin. A
# read of the second number begins elsewhere, so Enzyme missed that it reads what was written to a `Const` array, and the
# derivative was 0 without an error.
using Enzyme, Test

const CNPStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct CNPTwo
    u::Float32
    v::Float32
end
struct CNPCounted
    n::Int32
    v::Float32
end
struct CNPHalves
    a::Float16
    b::Float16
    c::Float16
    d::Float16
end
struct CNPFour
    a::Float32
    b::Float32
    c::Float32
    d::Float32
end
struct CNPWide
    u::Float64
    v::Float64
end
mutable struct CNPCell{T}
    v::T
end

@noinline cnp_put!(x::Array, p) = (x[1] = p; nothing)
@noinline cnp_put!(c::CNPCell, p) = (c.v = p; nothing)
cnp_get(x::Array) = x[1]
cnp_get(c::CNPCell) = c.v

# What makes the value from `a`, and what reads `a` from it.
cnp_imag(a) = ComplexF32(1, a)
cnp_real(a) = ComplexF32(a, 1)
cnp_second(a) = CNPTwo(1, a)
cnp_counted(a) = CNPCounted(1, a)
cnp_third(a) = CNPHalves(1, 1, a, 1)
cnp_fourth(a) = CNPFour(1, 1, 1, a)
cnp_wide(a) = CNPWide(1, a)
cnp_pair(a) = (1.0f0, a)
const CNP_VALUES = (
    (cnp_imag, imag, Float32), (cnp_real, real, Float32), (cnp_second, p -> p.v, Float32), (cnp_counted, p -> p.v, Float32),
    (cnp_third, p -> p.c, Float16), (cnp_fourth, p -> p.d, Float32), (cnp_wide, p -> p.v, Float64), (cnp_pair, last, Float32),
)

cnp_program(a, x, make, part) = (cnp_put!(x, make(a)); 2 * part(cnp_get(x)))

@testset "$make into $(nameof(typeof(x)))" for (make, part, T) in CNP_VALUES, x in ([make(zero(T))], CNPCell(make(zero(T))))
    @test_throws CNPStorageError autodiff(Reverse, Const(cnp_program), Active, Active(T(1.5)), Const(x), Const(make), Const(part))
    # With a shadow, the gradient is right.
    shadow = Duplicated(x, Enzyme.make_zero(x))
    @test autodiff(Reverse, Const(cnp_program), Active, Active(T(1.5)), shadow, Const(make), Const(part))[1][1] == 2
end

# Of what these write, nothing with a derivative is read.
cnp_writes(a, x) = (cnp_put!(x, CNPTwo(1, a)); 2a)
cnp_reads_other(a, x) = (cnp_put!(x, CNPTwo(1, a)); 2a * x[2].v)
cnp_reads_before(a, x) = (v = x[1].v; cnp_put!(x, CNPTwo(1, a)); 2a * v)
cnp_reads_count(a, x) = (cnp_put!(x, CNPCounted(3, a)); 2a * x[1].n)
@testset "$f" for (f, x, slope) in (
        (cnp_writes, [CNPTwo(0, 0)], 2), (cnp_reads_other, [CNPTwo(0, 0), CNPTwo(3, 4)], 8),
        (cnp_reads_before, [CNPTwo(3, 4)], 8), (cnp_reads_count, [CNPCounted(0, 0)], 6),
    )
    @test autodiff(Reverse, Const(f), Active, Active(1.5f0), Const(x))[1][1] == slope
end
