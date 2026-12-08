using Enzyme, Test

# Reverse of a function whose `Libc.free` frees a pointer merged from two `Libc.malloc`
# allocations (repair `free_of_merged_allocations`).
#
# Each function below allocates its scratch array on one of two paths, so the `Libc.free` at
# the end frees a phi of two allocations. libEnzyme decided for each allocation on its own
# whether that free stays in the forward pass. The allocation the reverse pass does not need
# kept it there, while the one the reverse pass reads was kept for the reverse pass: the
# reverse pass read it after the forward pass had freed it, and freed it again at the end.
# Julia 1.12 and 1.13 aborted with glibc's `free(): double free detected in tcache 2`. Since
# the repair neither allocation is rematerialized: the forward free is removed, and each
# allocation is freed once, after the reverse pass.
#
# The children run the gradients, so that an abort fails this test instead of ending the
# test process.

const FREE_OF_MERGED_CHILD = raw"""
using Enzyme

# sum_l x[l]^3, through a copy of the squares that the reverse pass reads.
@noinline function fm_squares(x::Vector{Float64}, n::Int)
    if n > 0
        w = Ptr{Float64}(Libc.malloc(n * 8))
        @inbounds for i in 1:n
            unsafe_store!(w, x[i] * x[i], i)
        end
        s = 0.0
        @inbounds for i in 1:n
            s += unsafe_load(w, i) * x[i]
        end
    else
        w = Ptr{Float64}(Libc.malloc(8))
        s = 0.0
    end
    Libc.free(w)
    return s
end

# sum_l 2 x[n+1-l] x[l]: a copy of 2x read through an index array k, which the reverse pass
# reads and which is allocated on one of two paths.
@noinline function fm_indexed(x::Vector{Float64}, n::Int)
    v = Ptr{Float64}(Libc.malloc(n * 8))
    @inbounds for i in 1:n
        unsafe_store!(v, 2 * x[i], i)
    end
    if n > 0
        k = Ptr{Int}(Libc.malloc(n * 8))
        @inbounds for i in 1:n
            unsafe_store!(k, n + 1 - i, i)
        end
        s = 0.0
        @inbounds for i in 1:n
            s += unsafe_load(v, unsafe_load(k, i)) * x[i]
        end
    else
        k = Ptr{Int}(Libc.malloc(8))
        s = 0.0
    end
    Libc.free(v)
    Libc.free(k)
    return s
end

x = [0.5, 1.5, -2.0, 3.0]
for (f, want) in ((fm_squares, 3 .* x .^ 2), (fm_indexed, 4 .* reverse(x)))
    for round in 1:3
        dx = zero(x)
        result = try
            Enzyme.autodiff(Reverse, f, Active, Duplicated(x, dx), Const(4))
            dx == want ? "exact" : "wrong $dx, expected $want"
        catch err
            string(nameof(typeof(err)))
        end
        println("RESULT ", nameof(f), " ", round, " ", result)
        flush(stdout)
    end
end
println("DONE")
"""

@testset "Reverse frees a merged pair of Libc.malloc allocations once" begin
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $FREE_OF_MERGED_CHILD`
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
    expected = ["RESULT $f $round exact" for f in (:fm_squares, :fm_indexed) for round in 1:3]
    @static if VERSION < v"1.11-"
        # Julia 1.10 passes the pointer to `free` as an integer (`call void @free(i64 %p)`),
        # and type analysis stops earlier, with `IllegalTypeAnalysisException`: a separate
        # defect, also for a single allocation freed directly (todo `14484bn`).
        @test_broken results == expected
    else
        @test success(proc)
        @test results == expected
        @test any(==("DONE"), split(output, '\n'))
    end
    if results != expected
        println(stderr, "Child output:\n", output)
    end
end
