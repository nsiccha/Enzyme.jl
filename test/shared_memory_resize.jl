using Enzyme, Test

# From Julia 1.11 on, `reshape(w, 2, 1)` and `w` share their memory, and `popfirst!(w)` only moves the start of `w`.
# Reverse left the start of the shadow of `w` where it was. The derivative of `m[1]` then ended up in the wrong
# element of `w`, without an error.
@static if VERSION >= v"1.11-"
    # Each changes `w` and returns a number that it read.
    function smr_popfirst!(w, x)
        w[1] += x
        return popfirst!(w)
    end
    function smr_popfirst_twice!(w, x)
        w[2] *= x
        return popfirst!(w) * popfirst!(w)
    end
    function smr_deleteat!(w, x)
        w[3] += x
        deleteat!(w, 2)
        return w[2] * x
    end
    function smr_deleteat_end!(w, x)
        w[5] += x
        deleteat!(w, 5)
        return w[4] * x
    end
    smr_popat!(w, x) = popat!(w, 2) * x
    function smr_pop!(w, x)
        w[6] += x
        return pop!(w)
    end
    # The memory has room for another number after `popfirst!`.
    function smr_replace_first!(w, x)
        popfirst!(w)
        pushfirst!(w, x)
        return w[2]
    end
    function smr_insert!(w, x)
        popfirst!(w)
        insert!(w, 2, 3x)
        return w[1] + w[3]
    end
    # The array moves to new memory.
    function smr_grow!(w, x)
        w[1] += x
        for i in 1:20
            push!(w, i * x)
        end
        return w[1] * w[end]
    end
    function smr_grow_front!(w, x)
        for i in 1:20
            pushfirst!(w, i * x)
        end
        return w[1] * w[end]
    end
    function smr_queue!(w, x)
        s = 0.0
        while length(w) > 1
            s += popfirst!(w)^2
            w[1] *= x
        end
        return s
    end
    @noinline smr_call!(f!, w, x) = f!(w, x)

    const SMR_WEIGHTS = [0.3, -0.7, 1.1, 0.4, -1.3, 0.9]
    function smr_other_array(w, x, f!, call)
        m = reshape(w, 2, :)
        s = call ? smr_call!(f!, w, x) : f!(w, x)
        for i in eachindex(m)
            s += SMR_WEIGHTS[i] * m[i]^2
        end
        for i in eachindex(w)
            s += sin(i) * w[i]
        end
        return s
    end
    # The other array is read before the change too, and the vector is made here.
    function smr_inside(v, x, f!, call)
        w = copy(v)
        m = reshape(w, 3, 2)
        s = m[2] * m[5]
        s += call ? smr_call!(f!, w, x) : f!(w, x)
        return s + m[1] * m[4] + m[6]
    end

    function smr_differences(g, z)
        return map(eachindex(z)) do i
            above, below = copy(z), copy(z)
            above[i] += 1.0e-6
            below[i] -= 1.0e-6
            return (g(above) - g(below)) / 2.0e-6
        end
    end

    @testset "another array shares the memory: $f!, called=$call" for f! in (
                smr_popfirst!, smr_popfirst_twice!, smr_deleteat!, smr_deleteat_end!, smr_popat!, smr_pop!,
                smr_replace_first!, smr_insert!, smr_grow!, smr_grow_front!, smr_queue!,
            ), call in (false, true)
        z = [0.6, 1.1, 1.7, 0.4, 0.9, 2.1, 1.3]
        for g in (smr_other_array, smr_inside)
            want = smr_differences(z -> g(z[1:6], z[7], f!, call), z)
            for mode in (Reverse, ReverseWithPrimal, set_runtime_activity(Reverse))
                w, dw = z[1:6], zeros(6)
                start = dw.ref
                r = autodiff(mode, g, Active, Duplicated(w, dw), Active(z[7]), Const(f!), Const(call))
                @test vcat(dw[1:6], r[1][2]) ≈ want rtol = 1.0e-6
                # The caller's shadow is where it was, unless `w` has moved to larger memory.
                length(w) <= 6 && @test dw.ref === start
            end
            dws = (zeros(6), zeros(6))
            r = autodiff(Reverse, g, Active, BatchDuplicated(z[1:6], dws), Active(z[7]), Const(f!), Const(call))
            for i in 1:2
                @test vcat(dws[i][1:6], r[1][2][i]) ≈ want rtol = 1.0e-6
            end
            ddir = [0.2, -0.4, 0.7, 1.3, -0.6, 0.5, 0.8]
            @test only(autodiff(Forward, g, Duplicated(z[1:6], ddir[1:6]), Duplicated(z[7], ddir[7]), Const(f!), Const(call))) ≈
                sum(want .* ddir) rtol = 1.0e-6
        end
    end

    # Only the derivative needs the numbers here, not the reverse pass, so libEnzyme could run the forward part of a call
    # in the reverse pass, when the shadow already holds derivatives.
    @noinline smr_drop_first!(w) = (popfirst!(w); nothing)
    const SMR_DROP = Ref{Any}(popfirst!)
    @noinline smr_drop_at_run_time!(w) = (SMR_DROP[](w); nothing)
    @noinline smr_drop_below!(w) = (smr_drop_first!(w); nothing)
    @noinline smr_drop_below_at_run_time!(w) = (smr_drop_at_run_time!(w); nothing)
    # Nothing reads `w` after the call, not even its start or its length.
    function smr_old_start(w, drop!)
        first = w.ref
        drop!(w)
        return 3.0 * @inbounds(first[])
    end
    function smr_linear(w, drop!)
        m = reshape(w, 2, :)
        drop!(w)
        return 3.0 * m[1] + 5.0 * m[2] + 7.0 * w[1]
    end
    # `push!` moves the vector to the front of its memory.
    function smr_move_to_front(w, drop!)
        m = reshape(w, 2, :)
        for _ in 1:6
            drop!(w)
        end
        push!(w, 1.0)
        return 3.0 * m[7] + 2.0 * w[1]
    end
    # The new memory of `push!` has a slot before the start of the vector that nothing has set.
    function smr_push_after_drop(w, drop!)
        drop!(w)
        push!(w, 1.0)
        m = reshape(w, length(w), 1)
        drop!(w)
        return 3.0 * m[1] + w[1]
    end
    function smr_room_at_front(w, drop!)
        sizehint!(w, 24; first = true)
        m = reshape(w, 2, :)
        pushfirst!(w, 0.5)
        w[2] = 7.0
        drop!(w)
        return 3.0 * m[1] + 2.0 * m[2] + w[1]
    end
    @testset "$f, $drop!" for f in (smr_old_start, smr_linear, smr_move_to_front, smr_push_after_drop, smr_room_at_front),
            drop! in (
                popfirst!, smr_drop_first!, smr_drop_at_run_time!, smr_drop_below!, smr_drop_below_at_run_time!,
            )
        z = collect(1.0:8.0)
        want = smr_differences(z -> f(copy(z), drop!), z)
        for mode in (Reverse, set_runtime_activity(Reverse))
            dw = zeros(8)
            autodiff(mode, f, Active, Duplicated(copy(z), dw), Const(drop!))
            @test dw[1:8] ≈ want rtol = 1.0e-6
        end
    end

    # The forward and the reverse part in two calls. The caller writes seeds between the two, at the positions that the
    # forward part left.
    @testset "split mode, $f!" for f! in (smr_popfirst!, smr_deleteat!, smr_replace_first!)
        no_value(w, x, f!) = (f!(w, x); nothing)
        z = [0.6, 1.1, 1.7, 0.4, 0.9, 2.1, 1.3]
        fwd, rev = autodiff_thunk(
            ReverseSplitNoPrimal, Const{typeof(no_value)}, Const, Duplicated{Vector{Float64}}, Active{Float64}, Const{typeof(f!)},
        )
        w, dw = z[1:6], zeros(6)
        tape, = fwd(Const(no_value), Duplicated(w, dw), Active(z[7]), Const(f!))
        seeds = SMR_WEIGHTS[1:length(w)]
        dw[1:length(w)] .= seeds
        r = rev(Const(no_value), Duplicated(w, dw), Active(z[7]), Const(f!), tape)
        want = smr_differences(z) do z
            v = z[1:6]
            f!(v, z[7])
            return sum(seeds .* v)
        end
        @test vcat(dw[1:6], r[1][2]) ≈ want rtol = 1.0e-6
    end
end
