using Enzyme, Test

# A loop whose trip count is only known when it exits appends the values its
# reverse needs to the packed buffers of its loop nest (repair
# `packed_dynamic_caches`), one buffer per element type, and each buffer
# reserves the elements of one more iteration where the loop begins one. A
# value the loop carries from one iteration to the next (a step size, a running
# state) is defined above those reserves. Where the loop also cached a value of
# another type (an index, a branch decision) before the carried one, the
# carried value was stored before its own buffer's reserve, through the address
# the buffer had before that iteration: none in the loop's first iteration, so
# the derivative ended in a segmentation fault, and one iteration short where
# the buffer was about to grow. With the repair `packed_carried_values` it is
# stored after its buffer's reserve. Every case compares the derivative with
# exact values or with forward mode, which keeps no caches, and with the same
# code compiled with the caches ungrouped, unpacked, and read through their
# table.

const PACKED = Enzyme.has_dogfood_repair(:packed_dynamic_caches)

function with_option_off(f, option)
    Enzyme.API.EnzymeSetCLBool(option, false)
    try
        return f()
    finally
        Enzyme.API.EnzymeSetCLBool(option, true)
    end
end

const VARIANTS = (
    (:_ungrouped, :EnzymeGroupPackedCaches),
    (:_unpacked, :EnzymePackDynamicCaches),
    (:_table_reads, :EnzymePackedReverseEntry),
)

# Counted rows around a loop that also leaves when a product is large. Each
# cell overwrites its element and its index, so both are cached, and the state
# `t` is carried from cell to cell.
for suffix in (Symbol(""), first.(VARIANTS)...)
    @eval function $(Symbol(:carried_rows, suffix))(x, y, ks, lengths, stop)
        total = zero(eltype(x))
        @inbounds for i in eachindex(lengths)
            t = one(eltype(x))
            j = 1
            while true
                total += t * t
                v = x[j]
                k = ks[j]
                ks[j] = k % 4 + 1
                sq = y[k] * v
                x[j] = sq
                t += sq
                (sq > stop || j >= lengths[i]) && break
                j += 1
            end
        end
        return total
    end
end

function rows_combined(f, x, y, ks, lengths, stop)
    dx, dy = zero(x), zero(y)
    result = autodiff(
        ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), Duplicated(copy(y), dy),
        Const(copy(ks)), Const(lengths), Const(stop)
    )
    return result[2], dx, dy
end

function rows_split(f, x, y, ks, lengths, stop)
    args = (
        Duplicated(copy(x), zero(x)), Duplicated(copy(y), zero(y)),
        Const(copy(ks)), Const(lengths), Const(stop),
    )
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, value, _ = fwd(Const(f), args...)
    rev(Const(f), args..., one(value), tape)
    return value, args[1].dval, args[2].dval
end

@testset "Packed carried values: exact gradients" begin
    for T in (Float64, Float32)
        # Rows of 20 and 3 cells, and no product exceeds the stop value. Cell j
        # of the first row multiplies x[j] by y[1], of the second by y[2], and
        # adds the product to the state, which starts at 1 in each row. The
        # result is the sum of the squared states: t = 1 + (j - 1) y1 in the
        # first row and 1 + (j - 1) y1 y2 in the second, at x = 1. The first
        # row runs past the 16 elements a buffer starts with.
        x, y, ks = ones(T, 20), ones(T, 4), ones(Int, 20)
        lengths = [20, 3]
        dx = T[420 - q * (q + 1) for q in 1:20]
        dx[1] += 10
        dx[2] += 6
        dy = T[5336, 16, 0, 0]
        for gradient in (rows_combined, rows_split)
            @test gradient(carried_rows, x, y, ks, lengths, T(100)) == (T(2884), dx, dy)
        end
        if PACKED
            for (suffix, option) in VARIANTS
                f = getfield(@__MODULE__, Symbol(:carried_rows, suffix))
                u = with_option_off(() -> rows_combined(f, x, y, ks, lengths, T(100)), option)
                @test u == (T(2884), dx, dy)
            end
        end
        # The first row ends at its third cell, whose product 4 exceeds 3; the
        # second row multiplies its two cells by their next factor.
        x = T[1, 1, 2, 1, 1]
        y = T[1, 2, 1, 1]
        ks = [1, 1, 2, 1, 1]
        lengths = [5, 2]
        value, gx, gy = rows_combined(carried_rows, x, y, ks, lengths, T(3))
        @test value == carried_rows(copy(x), copy(y), copy(ks), lengths, T(3))
        @test (value, gx, gy) == rows_split(carried_rows, x, y, ks, lengths, T(3))
        if PACKED
            for (suffix, option) in VARIANTS
                f = getfield(@__MODULE__, Symbol(:carried_rows, suffix))
                u = with_option_off(() -> rows_combined(f, x, y, ks, lengths, T(3)), option)
                @test u == (value, gx, gy)
            end
        end
    end
end

# The shape of the report: every pass of an outer `while` loop retries a step
# until it is accepted. A try multiplies the element by the next factor and is
# accepted once the product is at most `tol`. After `attempts` tries the inner
# loop records a status and ends both loops through the same flag. The state
# `t` is carried from try to try.
for suffix in (Symbol(""), first.(VARIANTS)...)
    @eval function $(Symbol(:retried_steps, suffix))(x, y, ks, tol, attempts, status)
        total = zero(eltype(x))
        done = false
        i = 0
        @inbounds while !done
            i += 1
            t = one(eltype(x))
            tries = 0
            while true
                total += t * t
                v = x[i]
                k = ks[i]
                ks[i] = k % 4 + 1
                sq = y[k] * v
                x[i] = sq
                t += sq
                tries += 1
                sq <= tol && break
                if tries >= attempts
                    status[] = 9
                    done = true
                    break
                end
            end
            i >= length(x) && (done = true)
        end
        return total
    end
end

function steps_reverse(f, x, y, ks, tol, attempts)
    dx, dy, status = zero(x), zero(y), Ref(0)
    result = autodiff(
        ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), Duplicated(copy(y), dy),
        Const(copy(ks)), Const(tol), Const(attempts), Const(status)
    )
    return result[2], dx, dy, status[]
end

function steps_forward(f, x, y, ks, tol, attempts, vx, vy)
    status = Ref(0)
    derivative, value = autodiff(
        ForwardWithPrimal, f, Duplicated(copy(x), copy(vx)), Duplicated(copy(y), copy(vy)),
        Const(copy(ks)), Const(tol), Const(attempts), Const(status)
    )
    return value, derivative, status[]
end

@testset "Packed carried values: a retry loop that can give up" begin
    for T in (Float64, Float32)
        x = T[8, 0.5, 3, 40, 1.5, 100, 2]
        y = T[0.5, 0.75, 0.25, 0.9]
        ks = [1, 2, 3, 4, 1, 3, 2]
        vx = T[0.3, -0.7, 0.5, 0.1, -0.2, 0.4, 1]
        vy = T[1, -0.5, 0.25, 0.6]
        rtol = T === Float32 ? 1.0e-5 : 1.0e-12
        # With 500 tries every step is accepted, after 23 tries in all (the
        # fourth step takes 8), which is past the 16 elements a buffer starts
        # with. With 5 the fourth step gives up, and with 1 the first.
        for (attempts, given_up) in ((500, false), (5, true), (1, true))
            value, dx, dy, status = steps_reverse(retried_steps, x, y, ks, T(1), attempts)
            @test status == (given_up ? 9 : 0)
            fvalue, derivative, fstatus = steps_forward(retried_steps, x, y, ks, T(1), attempts, vx, vy)
            @test (value, status) == (fvalue, fstatus)
            @test sum(dx .* vx) + sum(dy .* vy) ≈ derivative rtol = rtol
            if PACKED
                for (suffix, option) in VARIANTS
                    f = getfield(@__MODULE__, Symbol(:retried_steps, suffix))
                    u = with_option_off(() -> steps_reverse(f, x, y, ks, T(1), attempts), option)
                    @test u == (value, dx, dy, status)
                end
            end
        end
    end
end
