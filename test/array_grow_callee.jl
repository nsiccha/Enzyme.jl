using Enzyme, Test

# Reverse through a vector that a function of its own grows (repair
# `array_grow_callee_shadow_address`).
#
# Before Julia 1.11 a vector's data pointer lives in its header, and push! moves the vector to
# new storage once its capacity runs out. Each function below fills `p` through its data
# pointer and then hands it to `agc_pack!`, which Julia does not inline and which grows it past
# its capacity. The functions are differentiated in split mode, because their callers use `x`
# after the call. The reverse of the stores into `p` ran after `agc_pack!`'s reverse had put
# the shadow back on the storage it had before the grows and freed the storage the grows had
# moved it to. Their shadow pointer was reloaded at the start of the reverse pass, so it named
# that freed storage. `agc_read` took the adjoints of `p[1]` and `p[2]` from freed memory, and
# `agc_const` (constant first elements, the time span of an ODE solve) zeroed glibc's free-list
# pointers there. The process then aborted in a later malloc or free ("free(): chunks in
# smallbin corrupted", "malloc(): unaligned tcache chunk detected").
#
# Two functions, `agc_untyped_read` and `agc_untyped_push`, call one that Julia only finds when the
# program runs. On Julia 1.10 the derivatives of `p[1]` and `p[2]` were lost there: libEnzyme did not
# count such a call as one that may grow the vector (repair `array_grow_dynamic_shadow_address`).
#
# A child runs the gradients, so that an abort fails this test instead of ending the test
# process.

const ARRAY_GROW_CALLEE_CHILD = raw"""
using Enzyme

# Grows p by x, one push! at a time.
@noinline function agc_pack!(p, x)
    for v in x
        push!(p, v)
    end
    return nothing
end

# sum_i i p_i^2 for p = [x[1], x[2], x...].
@noinline function agc_read(x)
    p = [x[1], x[2]]
    agc_pack!(p, x)
    s = zero(eltype(x))
    for i in eachindex(p)
        s += i * p[i]^2
    end
    return s
end

# sum_i i p_i^2 for p = [0, 1, x...].
@noinline function agc_const(x)
    p = [zero(eltype(x)), one(eltype(x))]
    agc_pack!(p, x)
    s = zero(eltype(x))
    for i in eachindex(p)
        s += i * p[i]^2
    end
    return s
end

# As agc_read, for a vector whose type Julia does not know where the function gets it.
@noinline agc_untyped(r::Base.RefValue{Any}) = r[]
@noinline function agc_untyped_read(x)
    p = [x[1], x[2]]
    agc_pack!(agc_untyped(Ref{Any}(p)), x)
    s = zero(eltype(x))
    for i in eachindex(p)
        s += i * p[i]^2
    end
    return s
end
@noinline function agc_untyped_push(x)
    p = [x[1], x[2]]
    r = Ref{Any}(p)
    for v in x
        push!(agc_untyped(r), v)
    end
    s = zero(eltype(x))
    for i in eachindex(p)
        s += i * p[i]^2
    end
    return s
end

agc_scaled_read(x) = agc_read(x) * x[4]
agc_scaled_const(x) = agc_const(x) * x[4]
agc_scaled_untyped_read(x) = agc_untyped_read(x) * x[4]
agc_scaled_untyped_push(x) = agc_untyped_push(x) * x[4]

# The gradient of f(x) * x[4], where f's own gradient is g and its value s.
function agc_want(f, x)
    p = f === agc_const ? [zero(eltype(x)), one(eltype(x)), x...] : [x[1], x[2], x...]
    s = sum(i -> i * p[i]^2, eachindex(p))
    g = [2 * (j + 2) * x[j] for j in eachindex(x)]
    if f !== agc_const
        g[1] += 2 * x[1]
        g[2] += 4 * x[2]
    end
    g .*= x[4]
    g[4] += s
    return g
end

# 2 elements grow to 13: the vector moves twice.
x = collect(range(0.1, 1.1; length = 11))
for (scaled, f) in (
        (agc_scaled_read, agc_read), (agc_scaled_const, agc_const),
        (agc_scaled_untyped_read, agc_untyped_read), (agc_scaled_untyped_push, agc_untyped_push),
    )
    want = agc_want(f, x)
    for round in 1:20
        dx = zero(x)
        result = try
            Enzyme.autodiff(Reverse, scaled, Active, Duplicated(copy(x), dx))
            isapprox(dx, want; rtol = 1e-12) ? "exact" : "wrong $dx, expected $want"
        catch err
            string(nameof(typeof(err)))
        end
        println("RESULT ", nameof(f), " ", round, " ", result)
        flush(stdout)
    end
end
println("DONE")
"""

# A function that only reads a vector of vectors and then grows another vector, which may be
# the first as far as alias analysis knows, either itself (`agc_read_push`) or through
# `agc_pack!` (`agc_read_pack`). The forward pass reads the derivative vector's data pointer
# twice: as one, and as the address the tape keeps. libEnzyme's load forwarding replaced the
# second read by a cast of the first, and Julia's GC verifier stopped the process at compile
# time ("Illegal address space cast involving loaded ptr").
const ARRAY_GROW_READ_ONLY_CHILD = raw"""
using Enzyme

@noinline function agc_pack!(p, x)
    for v in x
        push!(p, v)
    end
    return nothing
end

@noinline function agc_read_pack(vs, w, x)
    a = vs[1]
    b = vs[2]
    agc_pack!(w, x)
    return sum(abs2, a) + 3 * sum(abs2, b)
end

@noinline function agc_read_push(vs, w, x)
    a = vs[1]
    b = vs[2]
    for v in x
        push!(w, v)
    end
    return sum(abs2, a) + 3 * sum(abs2, b)
end

# (x1^2 + x2^2 + 3 x3^2) x4 + x11
function agc_scaled(f, x)
    vs = [[x[1], x[2]], [x[3]]]
    w = [x[1], x[2]]
    return f(vs, w, x) * x[4] + w[end]
end

f = ARGS[1] == "agc_read_pack" ? agc_read_pack : agc_read_push
x = collect(range(0.1, 1.1; length = 11))
want = zero(x)
want[1:4] = [2 * x[1] * x[4], 2 * x[2] * x[4], 6 * x[3] * x[4], x[1]^2 + x[2]^2 + 3 * x[3]^2]
want[11] = 1
for round in 1:20
    dx = zero(x)
    Enzyme.autodiff(Reverse, agc_scaled, Active, Const(f), Duplicated(copy(x), dx))
    result = isapprox(dx, want; rtol = 1e-12) ? "exact" : "wrong $dx, expected $want"
    println("RESULT ", nameof(f), " ", round, " ", result)
    flush(stdout)
end
println("DONE")
"""

# Runs `code` with `args` in a child process and checks the lines it printed.
function test_array_grow_child(code, args, expected)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code $args`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
    # An aborted child can hang in Julia's signal handler while glibc holds its heap lock.
    timer = Timer(900) do _
        kill(proc, Base.SIGKILL)
    end
    wait(proc)
    close(timer)
    output = String(take!(out))
    results = filter(startswith("RESULT "), split(output, '\n'))
    @test success(proc)
    @test results == expected
    @test any(==("DONE"), split(output, '\n'))
    if results != expected
        println(stderr, "Child output:\n", output)
    end
    return nothing
end

@testset "Reverse through a vector a callee grows" begin
    expected = ["RESULT $f $round exact" for f in (:agc_read, :agc_const, :agc_untyped_read, :agc_untyped_push) for round in 1:20]
    test_array_grow_child(ARRAY_GROW_CALLEE_CHILD, String[], expected)
end

@testset "Reverse through a read-only vector beside one that grows: $f" for f in ("agc_read_pack", "agc_read_push")
    test_array_grow_child(ARRAY_GROW_READ_ONLY_CHILD, [f], ["RESULT $f $round exact" for round in 1:20])
end
