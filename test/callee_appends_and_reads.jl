using Enzyme, Test

# A function makes an array and hands it to one function that both appends to it and reads it.
# Where the result is used again, Reverse differentiates the function in two halves. The first
# half moves the shadow of the array to larger storage. libEnzyme made the shadow anew for the
# second half on the original storage. The gradient was zero, or the second half
# wrote past the end of that storage, and Julia's garbage collector crashed later.
@noinline function append_and_sum!(v, k, n)
    for i in 1:n
        push!(v, k * i)
    end
    s = zero(k)
    for x in v
        s += x * x
    end
    return s
end
@noinline appended(k, n) = append_and_sum!([one(k), zero(k), zero(k)], k, n)

used_again(k, n) = appended(k, n)^2
function used_again_in_loop(k, n)
    s = zero(k)
    for i in 1:4
        s += appended(k * i, n)^2
    end
    return s
end
# Not differentiated in halves, so its shadow was never made anew.
used_once(k, n) = append_and_sum!([one(k), zero(k), zero(k)], k, n)

# With one Julia thread in all, as in a worker of the test runner, Enzyme adds to a derivative
# without atomics. Reverse of `used_once` is then broken from Julia 1.12 on, whichever libEnzyme
# is used (Enzyme todo 1cg4njs). On 1.12 the second append raises "Vector has invalid state", but
# not with bounds checks. On 1.13, 50 appends allocate until memory runs out, so they are skipped.
const ONE_THREAD = Threads.nthreads(:default) + Threads.nthreads(:interactive) == 1
const SECOND_APPEND_BROKEN = ONE_THREAD && v"1.12-" <= VERSION < v"1.13-" && Base.JLOptions().check_bounds != 1
const MANY_APPENDS_SKIPPED = ONE_THREAD && VERSION >= v"1.13-"

# `appended(k, n)` is 1 + c k^2, where c sums the squares up to n.
squares(n) = sum(abs2, 1:n; init = 0)
d_used_again(k, n) = 4 * squares(n) * k * (1 + squares(n) * k^2)

@testset "A callee appends to a new array and reads it, $T" for T in (Float64, Float32)
    k = T(0.7)
    @testset "$n elements" for n in (0, 1, 2, 50)
        @test autodiff(Reverse, used_again, Active, Active(k), Const(n))[1][1] ≈ d_used_again(k, n)
        @test autodiff(Reverse, used_again_in_loop, Active, Active(k), Const(n))[1][1] ≈
            sum(i -> i * d_used_again(k * i, n), 1:4)
        if n > 2 && MANY_APPENDS_SKIPPED
            @test_skip autodiff(Reverse, used_once, Active, Active(k), Const(n))[1][1] ≈ 2 * squares(n) * k
        else
            @test autodiff(Reverse, used_once, Active, Active(k), Const(n))[1][1] ≈ 2 * squares(n) * k broken = n > 1 && SECOND_APPEND_BROKEN
        end
    end
end

# The program that crashed the garbage collector gave the right gradient. The number
# past the end was the header of the next object, which is almost zero as a `Float64`. The second
# half added to it and then cleared it. Here every free cell of that size has a live object
# behind it whose header is compared.
@noinline function append_one!(v::Vector{Float64}, k::Float64)
    push!(v, k)
    s = 0.0
    @inbounds for i in eachindex(v)
        s += (v[i] + i) * k
    end
    return s * s
end
@noinline append_to_literal(k) = append_one!([1.0, 0.0, 0.0], k)
literal_used_again(k) = append_to_literal(k) * k

# The object that holds the numbers of `v`.
@static if VERSION >= v"1.11-"
    storage(v::Vector) = v.ref.mem
else
    storage(v::Vector) = v
end
function header(object)
    return GC.@preserve object unsafe_load(Ptr{UInt}(pointer_from_objref(object)) - sizeof(UInt))
end

@noinline function every_second_storage(n)
    all = [storage(Vector{Float64}(undef, 3)) for _ in 1:(2 * n)]
    return all[1:2:end]
end

function repeated_gradient(f, k, n)
    g = 0.0
    for _ in 1:n
        g = autodiff(Reverse, f, Active, Active(k))[1][1]
    end
    return g
end

@testset "The reverse stays inside the storage of a literal" begin
    repeated_gradient(literal_used_again, 1.5, 2)
    kept = every_second_storage(2000)
    GC.gc()
    enabled = GC.enable(false)
    g, intact = try
        before = map(header, kept)
        # Enough gradients to use up the other free cells of this size as well.
        result = repeated_gradient(literal_used_again, 1.5, 200_000)
        (result, map(header, kept) == before)
    finally
        GC.enable(enabled)
    end
    @test intact
    s, ds = 11 * 1.5 + 1.5^2, 11 + 2 * 1.5
    @test g ≈ 2 * s * ds * 1.5 + s^2
end
