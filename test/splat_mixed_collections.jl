using Enzyme, Test

# Run-time splats `f(xs...)` (`Core._apply_iterate`, differentiated by
# `runtime_iterate_augfwd` and `runtime_iterate_rev`) of collections of different kinds
# in one call.

const SMC_X = [2.0, 3.0, 4.0]

# The gradient by central differences, for functions of `(x, k)`.
function smc_fd(f, x = SMC_X)
    h = 1.0e-6
    return [(f(x .+ h .* (1:3 .== j), 3) - f(x .- h .* (1:3 .== j), 3)) / 2h for j in 1:3]
end

function smc_reverse(f, x = SMC_X)
    x = copy(x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(x, dx), Const(length(x)))
    return dx
end

function smc_batch_reverse(f, x = SMC_X)
    x = copy(x)
    dx1 = zero(x)
    dx2 = zero(x)
    autodiff(Reverse, f, Active, BatchDuplicated(x, (dx1, dx2)), Const(length(x)))
    return dx1, dx2
end

smc_forward(f, x = SMC_X) =
    [only(autodiff(Forward, f, Duplicated(copy(x), Float64.(1:3 .== j)), Const(3))) for j in 1:3]

# A `Vector{Float64}` and a `Vector{Vector{Float64}}` splatted together. Inference
# cannot tell which elements go where, so the call returns `Union{Float64,
# Vector{Float64}}`, and Reverse with an `Active` return runs split. The shadow of the
# splat's result comes from the array `runtime_iterate_augfwd` returns, which the
# rewrite of a union return into a `Ref` box (`rewrite_union_returns_as_ref`) did not
# know: it raised "Enzyme Internal Error (rewrite_union_returns_as_ref[2])".
smc_sc(s, a) = s * prod(a)
smc_sc_swapped(a, s) = s * prod(a)
smc_two_splats(x, k) = (u = [1.0]; vs = [x[1:k]]; smc_sc(u..., vs...))
smc_two_splats_active(x, k) = (u = [x[1]]; vs = [x[1:k]]; smc_sc(u..., vs...))
smc_two_splats_swapped(x, k) = (u = [x[1]]; vs = [x[1:k]]; smc_sc_swapped(vs..., u...))
function smc_two_splats_overwritten(x, k)
    u = [1.0]
    a = x[1:k]
    vs = [a]
    r = smc_sc(u..., vs...)
    a .= 0.0
    return r
end
# Floats of a tuple, and a tuple of an array and a float, after an array of arrays.
smc_g3(a, b, c) = sum(a) * b * c
smc_float_tuple(x, k) = (ts = [x[1:k]]; us = (x[1], x[2]); smc_g3(ts..., us...))
smc_g4(a, b, c) = sum(a) * sum(b) * c
smc_mixed_tuple(x, k) = (ts = [x[1:k]]; us = (2 .* x[1:k], x[2]); smc_g4(ts..., us...))
# The same union result from a dynamic call (`runtime_generic_augfwd`).
smc_dynamic(x, k) = (a = Any[x[1:k]][1]; smc_sc(x[1], a)::Union{Float64, Vector{Float64}})

@testset "Reverse through a splat whose result is a union with a float" begin
    for f in (
            smc_two_splats, smc_two_splats_active, smc_two_splats_swapped,
            smc_two_splats_overwritten, smc_float_tuple, smc_mixed_tuple, smc_dynamic,
        )
        @test smc_reverse(f) ≈ smc_fd(f) rtol = 1.0e-6
        @test smc_forward(f) ≈ smc_fd(f) rtol = 1.0e-6
    end
    @test smc_reverse(smc_two_splats) ≈ [12.0, 8.0, 6.0]
    @test smc_reverse(smc_two_splats_active) ≈ [48.0, 16.0, 12.0]
    dx1, dx2 = smc_batch_reverse(smc_two_splats_active)
    @test dx1 ≈ [48.0, 16.0, 12.0]
    @test dx2 ≈ [48.0, 16.0, 12.0]
end

# An array of `(Float64, Vector{Float64})` tuples beside a tuple of them. From Julia
# 1.12 the optimizer passes each tuple argument of `Core._apply_iterate` as a
# `Core.SimpleVector` of its elements (`lift_apply_args!`). Each element's shadow in
# it is a `Base.RefValue` box the callee accumulates into, and the reverse pass then
# stored the box's value back into the `Core.SimpleVector`, which has no `setindex!`:
# it raised a `MethodError`.
smc_t2(a, b) = a[1] * sum(a[2]) + b[1] * sum(b[2])
smc_t4(a, b, c, d) = smc_t2(a, b) + smc_t2(c, d)
smc_ts(x, k) = [(x[1], x[1:k]), (x[2], 2 .* x[1:k])]
@noinline smc_us(x, k) = ((x[3], 3 .* x[1:k]), (x[1], x[1:k] .^ 2))
smc_array_then_tuple(x, k) =
    (ts = smc_ts(x, k); us = ((x[3], 3 .* x[1:k]), (x[1], x[1:k] .^ 2)); smc_t4(ts..., us...))
smc_tuple_then_array(x, k) =
    (ts = smc_ts(x, k); us = ((x[3], 3 .* x[1:k]), (x[1], x[1:k] .^ 2)); smc_t4(us..., ts...))
smc_noinline_tuple(x, k) = (ts = smc_ts(x, k); us = smc_us(x, k); smc_t4(ts..., us...))
function smc_tuple_overwritten(x, k)
    ts = smc_ts(x, k)
    us = ((x[3], 3 .* x[1:k]), (x[1], x[1:k] .^ 2))
    r = smc_t4(ts..., us...)
    ts[1] = (0.0, zeros(k))
    return r
end
smc_floats_after_floats(x, k) = (ts = [x[3]]; us = (x[1], x[2]); *(ts..., us...))
# d/dx of the forms above (each the same sum of four products), by hand, with
# S = sum(x) and Q = sum(abs2, x): x1 * S + x2 * 2S + x3 * 3S + x1 * Q.
function smc_tuple_gradient(x)
    S = sum(x)
    Q = sum(abs2, x)
    d1 = S + x[1] + 2x[2] + 3x[3] + Q + 2x[1]^2
    d2 = x[1] + 2S + 2x[2] + 3x[3] + 2x[1] * x[2]
    d3 = x[1] + 2x[2] + 3S + 3x[3] + 2x[1] * x[3]
    return [d1, d2, d3]
end
# Boxed elements whose shadows the caller made, read from a `Vector{Any}` and splatted
# through a tuple. Julia 1.10 builds the `Tuple{Any, Any}` with a run-time rule.
function smc_any_elements(vany, x, k)
    ts = smc_ts(x, k)
    us = (vany[1], vany[2])
    return smc_t4(ts..., us...)
end

@testset "Reverse through a splat of a tuple of float and array pairs" begin
    expected = smc_tuple_gradient(SMC_X)
    for f in (smc_array_then_tuple, smc_tuple_then_array, smc_noinline_tuple, smc_tuple_overwritten)
        @test smc_reverse(f) ≈ expected
        @test smc_forward(f) ≈ expected
        dx1, dx2 = smc_batch_reverse(f)
        @test dx1 ≈ expected
        @test dx2 ≈ expected
    end
    @test smc_reverse(smc_floats_after_floats) ≈ [12.0, 8.0, 6.0]

    vany = Any[(4.0, [2.0, 3.0, 4.0]), (2.0, [4.0, 9.0, 16.0])]
    dvany = make_zero(vany)
    x = copy(SMC_X)
    dx = zero(x)
    autodiff(Reverse, smc_any_elements, Active, Duplicated(vany, dvany), Duplicated(x, dx), Const(3))
    @test dvany[1][1] ≈ 9.0
    @test dvany[1][2] ≈ [4.0, 4.0, 4.0]
    @test dvany[2][1] ≈ 29.0
    @test dvany[2][2] ≈ [2.0, 2.0, 2.0]
    @test dx ≈ [17.0, 26.0, 8.0]
end

# Each use of a plain mixed element gets a separate shadow box. Its scalar
# contribution must be added back; replacing the slot loses earlier reverse
# contributions, while copying a nonzero scalar into each box counts it twice.
smc_single(v) = smc_t2(v...)
smc_twice(v) = smc_t2(v...) + smc_t2(v...)
smc_repeated_arguments(v) = smc_t4(v..., v...)
smc_weighted_last(v) = smc_t2(v...) + 3 * smc_t2(v...)
smc_weighted_first(v) = 3 * smc_t2(v...) + smc_t2(v...)
smc_splat_then_reads(v) = smc_t2(v...) + smc_t2(v[1], v[2])
smc_reads_then_splat(v) = smc_t2(v[1], v[2]) + smc_t2(v...)
smc_tuple_twice(v) = (a = (v...,); b = (v...,); smc_t4(a..., b...))

function smc_seeded_shadow(v, seed)
    dv = make_zero(v)
    for i in eachindex(dv)
        dv[i] = (seed * i, fill(seed * (i + 2), length(v[i][2])))
    end
    return dv
end

function smc_check_accumulated(dv, buffers, seed, weight)
    for (i, scalar, array) in ((1, 9.0, 4.0), (2, 29.0, 2.0))
        @test dv[i][1] == seed * i + weight * scalar
        @test dv[i][2] == fill(seed * (i + 2) + weight * array, 3)
        @test dv[i][2] === buffers[i]
    end
    return nothing
end

@testset "Mixed splat elements accumulate every use" begin
    for boxed in (false, true)
        v = [(4.0, [2.0, 3.0, 4.0]), (2.0, [4.0, 9.0, 16.0])]
        boxed && (v = Any[v...])
        original = deepcopy(v)
        for (f, weight) in (
                (smc_single, 1), (smc_twice, 2), (smc_repeated_arguments, 2),
                (smc_weighted_last, 4), (smc_weighted_first, 4),
                (smc_splat_then_reads, 2), (smc_reads_then_splat, 2),
                (smc_tuple_twice, 2),
            )
            @testset "$f boxed=$boxed" begin
                for seed in (0.0, 7.0)
                    dv = smc_seeded_shadow(v, seed)
                    buffers = (dv[1][2], dv[2][2])
                    autodiff(Reverse, f, Active, Duplicated(v, dv))
                    smc_check_accumulated(dv, buffers, seed, weight)
                    @test v == original
                end

                dv1 = smc_seeded_shadow(v, 5.0)
                dv2 = smc_seeded_shadow(v, 11.0)
                buffers1 = (dv1[1][2], dv1[2][2])
                buffers2 = (dv2[1][2], dv2[2][2])
                autodiff(Reverse, f, Active, BatchDuplicated(v, (dv1, dv2)))
                smc_check_accumulated(dv1, buffers1, 5.0, weight)
                smc_check_accumulated(dv2, buffers2, 11.0, weight)
                @test v == original
            end
        end
        for f in (smc_twice, smc_repeated_arguments)
            dv = make_zero(v)
            dv[1] = (1.0, dv[1][2])
            dv[2] = (1.0, dv[2][2])
            @test only(autodiff(Forward, f, Duplicated(v, dv))) == 76.0
        end
    end
end
