using Enzyme, Test

# The exit depends on values loaded from x, with no counter or array-length
# bound. Each visited value is overwritten, so reverse mode must cache it.
for name in (:unbounded_walk, :unbounded_walk_old)
    @eval function $name(x, stop)
        total = zero(eltype(x))
        i = 1
        @inbounds while x[i] < stop
            v = x[i]
            x[i] = v * v
            total += v * v * sin(v)
            i += 1
        end
        return total
    end
end

const HAS_UNBOUNDED_START = Enzyme.has_dogfood_repair(:unbounded_cache_start)

function set_unbounded_initial_iterations(n)
    lib = Enzyme.API.libEnzyme
    handle = Enzyme.API.Libdl.dlopen(lib)
    ptr = Enzyme.API.Libdl.dlsym(handle, :EnzymeUnboundedCacheInitialIterations)
    return ccall((:EnzymeSetCLInteger, Enzyme.API.libEnzyme), Cvoid, (Ptr{Cvoid}, Int64), ptr, n)
end

function old_unbounded_call(f, args...)
    set_unbounded_initial_iterations(0)
    try
        return f(args...)
    finally
        set_unbounded_initial_iterations(16)
    end
end

function combined_unbounded(f, x, stop)
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), Const(stop))
    return result[2], dx
end

function split_unbounded(f, x, stop)
    arg = Duplicated(copy(x), zero(x))
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, typeof(arg), Const{typeof(stop)})
    tape, value, _ = fwd(Const(f), arg, Const(stop))
    rev(Const(f), arg, Const(stop), one(value), tape)
    return value, arg.dval
end

@testset "Unbounded caches: initial capacity and subsequent growth" begin
    for T in (Float32, Float64)
        x = T(0.2) .+ T.(0:20000) ./ T(64)
        for n in (0, 1, 2, 15, 16, 17, 31, 32, 33, 128, 20000)
            stop = x[n + 1] - T(1 / 128)
            expected = zero(x)
            for i in 1:n
                expected[i] = 2x[i] * sin(x[i]) + x[i]^2 * cos(x[i])
            end
            for gradient in (combined_unbounded, split_unbounded)
                value, g = gradient(unbounded_walk, x, stop)
                @test value == unbounded_walk(copy(x), stop)
                @test g ≈ expected
                @test all(iszero, view(g, (n + 1):length(g)))
                if HAS_UNBOUNDED_START
                    @test (value, g) == old_unbounded_call(gradient, unbounded_walk_old, x, stop)
                end
            end
        end
    end
end

function unbounded_gradient(x, stop)
    return last(combined_unbounded(unbounded_walk, x, stop))
end

function unbounded_gradient_old(x, stop)
    return last(combined_unbounded(unbounded_walk_old, x, stop))
end

function unbounded_hvp(f, x, direction, stop)
    return only(autodiff(Forward, f, Duplicated(x, direction), Const(stop)))
end

@testset "Unbounded caches: Forward over Reverse across growth" begin
    x = collect(0.2 .+ (0:128) ./ 64)
    direction = cos.(1:129)
    for n in (0, 1, 16, 17, 128)
        stop = x[n + 1] - 1 / 128
        hvp = unbounded_hvp(unbounded_gradient, x, direction, stop)
        expected = zero(x)
        for i in 1:n
            expected[i] = ((2 - x[i]^2) * sin(x[i]) + 4x[i] * cos(x[i])) * direction[i]
        end
        @test hvp ≈ expected
        if HAS_UNBOUNDED_START
            @test hvp == old_unbounded_call(unbounded_hvp, unbounded_gradient_old, x, direction, stop)
        end
    end
end
