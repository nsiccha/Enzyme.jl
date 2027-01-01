using Enzyme, Test

# Julia keeps a number that is known before a `try` and used after it in a stack slot, as an integer. Where such a
# number was stored in an array of `Const` data, its derivative was lost without an error.

const CSTStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline cst_get(x, i) = x[i]
function cst_in_catch(d, a)
    try
        cst_get(d, 10)
    catch
        fill!(d, a)
    end
    return sum(d)
end
@noinline cst_in_callee(d, a) = cst_in_catch(d, a)
# The number is computed after the `try`. The error for it was raised without end on Julia 1.10, as the function begins
# with the `try`.
function cst_computed(d, a)
    try
        cst_get(d, 10)
    catch
        fill!(d, 2a)
    end
    return sum(d)
end
function cst_after(d, a)
    try
        cst_get(d, 10)
    catch
    end
    d[1] = a
    return sum(d)
end
function cst_two_numbers(d, a)
    b = 2a
    try
        cst_get(d, 10)
    catch
        d[1], d[2] = a, b
    end
    return sum(d)
end
function cst_single(d, a)
    s = Float32(a)
    try
        cst_get(d, 10)
    catch
        fill!(d, s)
    end
    return sum(d)
end
function cst_complex(d, a)
    z = complex(a, 2a)
    try
        cst_get(d, 10)
    catch
        fill!(d, z)
    end
    return real(sum(d)) + imag(sum(d))
end
function cst_complex_single(d, a)
    z = ComplexF32(a, 2a)
    try
        cst_get(d, 10)
    catch
        fill!(d, z)
    end
    return real(sum(d)) + imag(sum(d))
end
# Only one of two places that the pair comes from has a derivative.
function cst_complex_merged(d, a)
    z, w = complex(a, 2a), complex(1.0, 1.0)
    try
        cst_get(d, 10)
    catch
        w = z
    end
    d[1] = w
    return real(sum(d)) + imag(sum(d))
end
# A number beside an integer.
function cst_pair(d, a)
    t = (length(d), a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[2]
    end
    return sum(d) + t[1]
end
# A function that is not inlined returns the numbers, in a register or in memory.
@noinline cst_make_single(a) = ComplexF32(a, 2a)
@noinline cst_make_double(a) = complex(a, 2a)
@noinline cst_make_pair(a) = (1, a)
function cst_returned_single(d, a)
    z = cst_make_single(a)
    try
        cst_get(d, 10)
    catch
        fill!(d, z)
    end
    return real(sum(d)) + imag(sum(d))
end
function cst_returned_double(d, a)
    z = cst_make_double(a)
    try
        cst_get(d, 10)
    catch
        fill!(d, z)
    end
    return real(sum(d)) + imag(sum(d))
end
function cst_returned_pair(d, a)
    t = cst_make_pair(a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[2]
    end
    return sum(d) + t[1]
end
# One of two numbers that fit into one integer.
function cst_second_single(d, a)
    z = ComplexF32(a, 2a)
    try
        cst_get(d, 10)
    catch
        fill!(d, imag(z))
    end
    return sum(d)
end
# The slot holds a constant first, which Julia copies there.
function cst_constant_first(d, a)
    z = complex(0.0, 0.0)
    try
        z = complex(a, 2a)
        cst_get(d, 10)
    catch
        d[1] = z
    end
    return real(sum(d)) + imag(sum(d))
end
# The number comes from an array of the function, or of one that is not inlined.
function cst_own_element(d, a)
    z = [complex(a, 2a), complex(2a, a)][2]
    try
        cst_get(d, 10)
    catch
        d[1] = z
    end
    return real(sum(d)) + imag(sum(d))
end
@noinline cst_make_array(a) = [complex(a, 2a), complex(2a, a)]
function cst_returned_element(d, a)
    z = cst_make_array(a)[2]
    try
        cst_get(d, 10)
    catch
        d[1] = z
    end
    return real(sum(d)) + imag(sum(d))
end
# One of two short numbers, of which only the type of the array is known.
@noinline cst_make_triples(a) = [(Float32(a), Float32(2a), a), (Float32(2a), Float32(a), 3a)]
function cst_short_element(d, a)
    t = cst_make_triples(a)[2]
    try
        cst_get(d, 10)
    catch
        d[1] = t[2]
    end
    return sum(d) * t[3]
end
# The array is read before the `try`, and the number is used after it.
function cst_read_before(d, a)
    fill!(d, a)
    s = d[1]
    try
        cst_get(d, 10)
    catch
    end
    return 3 * s
end

# A number that does not depend on the active input may be stored, and so may one that nothing reads.
function cst_constant(d, a)
    s = length(d) / 2
    try
        cst_get(d, 10)
    catch
        fill!(d, s)
    end
    return a * sum(d)
end
# So may an integer beside a number.
function cst_integer(d, a)
    t = (length(d), a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[1]
    end
    return sum(d) * t[2]
end
function cst_returned_integer(d, a)
    t = cst_make_pair(a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[1]
    end
    return sum(d) * t[2]
end
# The integer and a number share eight bytes.
function cst_short_integer(d, a)
    t = (Int32(length(d)), Float32(a), a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[1]
    end
    return sum(d) * (t[2] + t[3])
end
function cst_unsigned_integer(d, a)
    t = (UInt32(length(d)), Float32(a), a)
    try
        cst_get(d, 10)
    catch
        d[1] = t[1]
    end
    return sum(d) * (t[2] + t[3])
end
function cst_element_integer(d, a)
    t = [(1, a), (2, 2a)][2]
    try
        cst_get(d, 10)
    catch
        d[1] = t[1]
    end
    return sum(d) * t[2]
end
function cst_unread(d, a)
    try
        cst_get(d, 10)
    catch
        fill!(d, a)
    end
    return a
end

cst_call(f, q, d) = q[1] * f(d, q[2])
cst_data(f) = [10.0, 20.0, 30.0]
cst_data(::Union{typeof(cst_single), typeof(cst_second_single), typeof(cst_short_element)}) = Float32[10, 20, 30]
cst_data(
    ::Union{
        typeof(cst_complex), typeof(cst_complex_merged), typeof(cst_returned_double), typeof(cst_constant_first),
        typeof(cst_own_element), typeof(cst_returned_element),
    }
) = ComplexF64[10, 20, 30]
cst_data(::Union{typeof(cst_complex_single), typeof(cst_returned_single)}) = ComplexF32[10, 20, 30]

@testset "Active, kept across a `try` ($f)" for f in (
        cst_in_catch, cst_in_callee, cst_computed, cst_after, cst_two_numbers, cst_single, cst_complex, cst_complex_single,
        cst_complex_merged, cst_pair, cst_returned_single, cst_returned_double, cst_returned_pair, cst_second_single, cst_constant_first,
        cst_own_element, cst_returned_element, cst_short_element, cst_read_before,
    )
    q, dq = [1.5, 0.5, -1.0], zeros(3)
    @test_throws CSTStorageError autodiff(Reverse, Const(cst_call), Active, Const(f), Duplicated(q, dq), Const(cst_data(f)))
    # With a shadow for the array, the derivative is right.
    d = cst_data(f)
    fill!(dq, 0.0)
    autodiff(Reverse, Const(cst_call), Active, Const(f), Duplicated(q, dq), Duplicated(d, zero(d)))
    h = 1 / 1024
    up, down = f(cst_data(f), 0.5 + h), f(cst_data(f), 0.5 - h)
    @test dq ≈ [f(cst_data(f), 0.5), 1.5 * (up - down) / 2h, 0.0]
end

@testset "Constant or unread ($f)" for (f, want, types) in (
        (cst_constant, [2.25, 6.75, 0.0], (Float64,)), (cst_integer, [26.5, 79.5, 0.0], (Float64, Int)),
        (cst_returned_integer, [25.5, 76.5, 0.0], (Float64, Int)), (cst_short_integer, [53.0, 159.0, 0.0], (Float64, Int32)),
        (cst_unsigned_integer, [53.0, 159.0, 0.0], (Float64, UInt32, UInt64)),
        (cst_element_integer, [52.0, 156.0, 0.0], (Float64, Int)), (cst_unread, [0.5, 1.5, 0.0], (Float64,)),
    )
    for T in types
        q, dq = [1.5, 0.5, -1.0], zeros(3)
        autodiff(Reverse, Const(cst_call), Active, Const(f), Duplicated(q, dq), Const(T[10, 20, 30]))
        @test dq == want
    end
end
