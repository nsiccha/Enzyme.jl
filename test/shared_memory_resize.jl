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

    # The elements can also be complex numbers, or tuples and structs of floating-point numbers.
    struct SMRPoint
        a::Float64
        b::Float32
    end
    smr_parts(z::ComplexF64) = (real(z), imag(z))
    smr_parts(p::SMRPoint) = (p.a, Float64(p.b))
    smr_parts(t::Tuple) = t
    smr_make(::Type{ComplexF64}, a, b) = ComplexF64(a, b)
    smr_make(::Type{SMRPoint}, a, b) = SMRPoint(a, b)
    smr_make(::Type{Tuple{Float64, Float64}}, a, b) = (a, b)
    smr_number(x) = 2 * smr_parts(x)[1] - 3 * smr_parts(x)[2]
    smr_vector(T, z) = [smr_make(T, z[2i - 1], z[2i]) for i in 1:(length(z) ÷ 2)]

    smr_remove_first!(w, y) = (popfirst!(w); nothing)
    smr_remove_second!(w, y) = (deleteat!(w, 2); nothing)
    smr_put_second!(w, y) = (popfirst!(w); insert!(w, 2, y); nothing)
    function smr_grow_records!(w, y)
        for _ in 1:8
            push!(w, y)
        end
        return nothing
    end
    smr_front_records!(w, y) = (pushfirst!(w, y); pushfirst!(w, y); nothing)
    function smr_records(w, y, f!, call)
        m = reshape(w, 2, :)
        s = smr_number(m[2])^2
        call ? smr_call!(f!, w, y) : f!(w, y)
        for i in eachindex(m)
            s += i * smr_number(m[i])^2
        end
        for i in eachindex(w)
            s += sin(i) * smr_number(w[i])
        end
        return s
    end
    @testset "another array shares the memory: $T, $f!, called=$call" for T in (ComplexF64, SMRPoint, Tuple{Float64, Float64}),
            f! in (smr_remove_first!, smr_remove_second!, smr_put_second!, smr_grow_records!, smr_front_records!), call in (false, true)
        z = [0.5, 1.0, 1.75, 0.25, -0.5, 2.0, 0.75, -1.0, 1.25, -1.5]
        # The function is quadratic, so a wide step gives the exact slope also for Float32.
        want = map(eachindex(z)) do i
            above, below = copy(z), copy(z)
            above[i] += 0.25
            below[i] -= 0.25
            g(z) = smr_records(smr_vector(T, z[1:8]), only(smr_vector(T, z[9:10])), f!, call)
            return (g(above) - g(below)) / 0.5
        end
        for mode in (Reverse, set_runtime_activity(Reverse))
            dw = smr_vector(T, zeros(8))
            r = autodiff(mode, smr_records, Active, Duplicated(smr_vector(T, z[1:8]), dw), Active(only(smr_vector(T, z[9:10]))), Const(f!), Const(call))
            @test collect(Iterators.flatten(smr_parts.([dw[1:4]; r[1][2]]))) ≈ want rtol = 1.0e-6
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

    # An empty vector can still get new memory, and then no longer shares it.
    function smr_refill!(w, x, first)
        m = reshape(w, 3, 1)
        s = m[1] * x
        empty!(w)
        sizehint!(w, 3; first)
        push!(w, x)
        push!(w, 2x)
        return s + 5.0 * m[1] + 7.0 * w[1] * w[2]
    end
    @testset "sizehint! of an empty vector, reserved memory $reserved and $shadow_reserved, first=$first" for (reserved, shadow_reserved, first) in
        ((3, 3, false), (3, 3, true), (20, 20, false), (3, 20, true))
        vector(z, n) = resize!([z; fill(7.0, n - length(z))], length(z))
        z = [1.1, 0.7, 1.7, 0.9]
        f(z) = smr_refill!(vector(z[1:3], reserved), z[4], first)
        dw = vector(zeros(3), shadow_reserved)
        r = autodiff(Reverse, smr_refill!, Active, Duplicated(vector(z[1:3], reserved), dw), Active(z[4]), Const(first))
        @test vcat(dw[1:3], r[1][2]) ≈ smr_differences(f, z) rtol = 1.0e-6
    end

    # What the shadow has in its reserved memory does not matter.
    @testset "reserved memory of the shadow, $f!" for f! in (smr_popfirst!, smr_replace_first!, smr_insert!, smr_grow!, smr_queue!)
        reserve(z) = resize!([z; fill(7.0, 6)], 6)
        z = [0.6, 1.1, 1.7, 0.4, 0.9, 2.1, 1.3]
        want = smr_differences(z -> smr_other_array(reserve(z[1:6]), z[7], f!, false), z)
        dw = reserve(zeros(6))
        r = autodiff(Reverse, smr_other_array, Active, Duplicated(reserve(z[1:6]), dw), Active(z[7]), Const(f!), Const(false))
        @test vcat(dw[1:6], r[1][2]) ≈ want rtol = 1.0e-6
    end

    # `push!` moves a vector without free places behind it to the front of its memory. The shadow has some, so it could stay.
    function smr_store_after_move(w)
        m = reshape(w, 1, :)
        foreach(_ -> popfirst!(w), 1:6)
        m[3] = 2w[2]
        push!(w, w[1])
        return m[3] * w[1] + 5w[3]
    end
    function smr_read_after_move(w)
        m = reshape(w, 1, :)
        foreach(_ -> popfirst!(w), 1:6)
        push!(w, w[1])
        return m[7] * w[2] + 5 * m[3] * m[1]
    end
    @testset "only the vector moves inside its memory, room $room, split $split, $f" for room in (0, 3, 40), split in (false, true),
            f in (smr_store_after_move, smr_read_after_move)
        w, d = [2.0, 3.0, 5.0, 7.0, 1.5, 0.5, 1.0, 2.0], zeros(8)
        room == 0 || sizehint!(d, 8 + room)
        if split
            forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}})
            tape = forward(Const(f), Duplicated(copy(w), d))[1]
            reverse(Const(f), Duplicated(copy(w), d), 1.0, tape)
        else
            autodiff(Reverse, f, Active, Duplicated(copy(w), d))
        end
        @test d[1:8] ≈ smr_differences(f ∘ copy, w) rtol = 1.0e-6
    end

    # The caller's seeds belong to the final positions. A derivative by the seeds does too, also where they are zero.
    # The shadow has free places where the vector has none, so only the vector needs a new memory. A store into it must not take the
    # derivatives of the other array.
    function smr_store_after_growth(w)
        m = reshape(w, 1, :)
        push!(w, w[1])
        w[2] = 0.0
        return m[2]^2 + 3 * w[1] + 5 * w[5]
    end
    function smr_drop_after_growth(w)
        m = reshape(w, 1, :)
        push!(w, w[1])
        popfirst!(w)
        return m[1] * w[1] + m[2]^2
    end
    @testset "a new memory only for the vector, room $front and $back, weight $weight, $f" for (front, back) in ((0, 0), (0, 3), (3, 0), (3, 3)),
            weight in (0.0, 1.0), (f, want) in (
                (smr_store_after_growth, weight == 0 ? [3 + 5, 6, 0, 0] : [3 + 5 + 1, 6, 1, 1]),
                (smr_drop_after_growth, weight == 0 ? [3, 2 + 6, 0, 0] : [3 + 1, 2 + 6 + 1, 1, 0] .+ [0, 0, 0, 1]),
            )
        w, d = [2.0, 3.0, 5.0, 7.0], fill(weight, 4)
        foreach(_ -> pushfirst!(d, 0.0), 1:front)
        foreach(_ -> push!(d, 0.0), 1:back)
        foreach(_ -> pop!(d), 1:back)
        foreach(_ -> popfirst!(d), 1:front)
        autodiff(Reverse, f, Active, Duplicated(w, d))
        @test d[1:4] == want
    end

    @testset "derivatives by the seeds, all $seed, $f!" for seed in (0.0, 1.0), (f!, back, forth) in (
                (w -> (popfirst!(w); nothing), [0.0, 1.0, 2.0, 3.0], [10.0, 100.0, 0.0, 0.0]),
                (w -> (deleteat!(w, 2); nothing), [1.0, 0.0, 2.0, 3.0], [1.0, 100.0, 0.0, 0.0]),
            )
        smr_pullback!(w, dw) = (autodiff(Reverse, f!, Const, Duplicated(w, dw)); nothing)
        seeds, dseeds = fill(seed, 4), [1.0, 2.0, 3.0, 4.0]
        autodiff(Forward, smr_pullback!, Duplicated(ones(4), zeros(4)), Duplicated(seeds, dseeds))
        @test dseeds == back
        # Reverse over Reverse loses a weight for the last element, with or without another array.
        weights = [1.0, 10.0, 100.0, 0.0]
        autodiff(Reverse, smr_pullback!, Const, Duplicated(ones(4), zeros(4)), Duplicated(fill(seed, 4), weights))
        @test weights == forth
    end

    # Julia resolves `popfirst!` when the program runs, and the reverse part in split mode still finds the first number.
    @noinline smr_untyped(r::Base.RefValue{Any}) = r[]
    smr_number(x) = first(x)
    function smr_untyped_popfirst!(w)
        r = Ref{Any}(w)
        a = smr_number(w[1])^2
        popfirst!(smr_untyped(r))
        return a * smr_number(w[1])
    end
    @testset "popfirst! of an untyped vector, elements $T, split $split" for T in (Float64, NTuple{2, Float64}, Tuple{Float64, Int}), split in (false, true)
        make(x) = T === Float64 ? x : T((x, 0))
        w, dw = make.([2.0, 3.0, 5.0]), make.([0.0, 0.0, 0.0])
        if split
            fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(smr_untyped_popfirst!)}, Active, Duplicated{Vector{T}})
            tape, = fwd(Const(smr_untyped_popfirst!), Duplicated(w, dw))
            rev(Const(smr_untyped_popfirst!), Duplicated(w, dw), 1.0, tape)
        else
            autodiff(Reverse, smr_untyped_popfirst!, Active, Duplicated(w, dw))
        end
        @test smr_number.(dw) == [12, 4, 0]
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

    # A vector and a matrix in one memory. The vector starts `front` places later and has room for `room` more elements.
    function smr_sharing(xs, front, room)
        v = copy(xs)
        room == 0 || sizehint!(v, length(xs) + room)
        m = reshape(v, 1, :)
        for _ in 1:front
            popfirst!(v)
        end
        return v, m
    end
    # `push!` moves the vector to the start of the memory, over `m[k]`. Then its shadow must not take the place that
    # holds the derivative of `m[k]`.
    function smr_result_beside!(w, m, k)
        for _ in 1:6
            popfirst!(w)
        end
        push!(w, w[1])
        m[k] = 3 * w[3 - k]
        return nothing
    end
    @testset "a derivative of the other array, start $front, m[$k], $(room) more for the shadow, split $split" for (front, k) in ((1, 1), (2, 1), (2, 2), (4, 2)),
            room in (0, 3, 40), split in (false, true)
        n = front + 8
        w, m = smr_sharing(collect(1.0:n), front, 0)
        d, dm = smr_sharing([i == k ? 1.0 : 0.0 for i in 1:n], front, room)
        if split
            forward, reverse = autodiff_thunk(
                ReverseSplitNoPrimal, Const{typeof(smr_result_beside!)}, Const, Duplicated{Vector{Float64}}, Duplicated{Matrix{Float64}}, Const{Int},
            )
            tape = forward(Const(smr_result_beside!), Duplicated(w, d), Duplicated(m, dm), Const(k))[1]
            reverse(Const(smr_result_beside!), Duplicated(w, d), Duplicated(m, dm), Const(k), tape)
        else
            autodiff(Reverse, smr_result_beside!, Const, Duplicated(w, d), Duplicated(m, dm), Const(k))
        end
        @test vec(dm)[1:n] == [i == front + 9 - k ? 3.0 : 0.0 for i in 1:n]
    end

    # Only the vector has room at its end, so only its shadow moves.
    function smr_only_shadow_moves!(w, m)
        for _ in 1:7
            popfirst!(w)
        end
        push!(w, 0.0)
        m[2] = 2 * m[1]
        return nothing
    end
    @testset "a derivative of the other array, $room more for the vector" for room in (1, 40)
        w, m = smr_sharing(collect(1.0:10.0), 2, room)
        d, dm = smr_sharing([i == 2 ? 1.0 : 0.0 for i in 1:10], 2, 0)
        autodiff(Reverse, smr_only_shadow_moves!, Const, Duplicated(w, d), Duplicated(m, dm))
        @test vec(dm)[1:10] == [i == 1 ? 2.0 : 0.0 for i in 1:10]
    end

    # Two vectors with memory of their own, whose shadows lie one after the other in one memory.
    function smr_drain(w)
        for _ in 1:6
            popfirst!(w)
        end
        push!(w, w[1])
        return w[1] * w[2] + 5 * w[3]
    end
    smr_two(a, w) = a[1] * a[8] * smr_drain(w)
    @testset "shadows in one memory, start $front, derivatives from before $old" for front in (0, 4), old in (0.0, 1.0)
        w, _ = smr_sharing(collect(1.0:(8 + front)), front, 0)
        x, a = copy(w), ones(8)
        mem = fill!(Memory{Float64}(undef, 60), 0.0)
        da, d = Base.wrap(Array, memoryref(mem, 1), (8,)), Base.wrap(Array, memoryref(mem, 9), (8,))
        fill!(da, old)
        autodiff(Reverse, smr_two, Active, Duplicated(a, da), Duplicated(w, d))
        @test da == [(i in (1, 8) ? x[7] * x[8] + 5 * x[7] : 0.0) + old for i in 1:8]
        @test d == [i == 7 ? x[8] + 5 : i == 8 ? x[7] : 0.0 for i in 1:8]
    end

    # Behind the end of a shadow there can be anything: the caller has removed elements, or Julia has not set the memory.
    smr_squares(w) = sum(abs2, w)
    smr_insert(w) = (m = reshape(w, 1, :); insert!(w, 4, w[1] * 0 + 0.5); m[1] = 3 * w[2]; w[1])
    function smr_rest!(w, d, how)
        if how === :pop
            autodiff(Reverse, smr_squares, Active, Duplicated(w, d))
            pop!(w)
            pop!(d)
        elseif how === :resize
            autodiff(Reverse, smr_squares, Active, Duplicated(w, d))
            resize!(w, 4)
            resize!(d, 4)
        else
            # As fresh memory can be.
            pop!(w)
            sizehint!(w, 20)
            pop!(d)
            sizehint!(d, 20)
            for i in 5:length(d.ref.mem)
                d.ref.mem[i] = convert(eltype(d), 0.7)
            end
        end
        return fill!(d, 0)
    end
    @testset "leftovers behind the end after $how, $T, split $split" for how in (:pop, :resize, :sizehint), T in (Float64, Float32), split in (false, true)
        w = T[1.3, 0.7, 2.1, 0.9, 0.3]
        d = smr_rest!(w, zeros(T, 5), how)
        if split
            forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(smr_insert)}, Active, Duplicated{Vector{T}})
            tape = forward(Const(smr_insert), Duplicated(w, d))[1]
            reverse(Const(smr_insert), Duplicated(w, d), one(T), tape)
        else
            autodiff(Reverse, smr_insert, Active, Duplicated(w, d))
        end
        @test d[1:4] == T[0, 3, 0, 0]
    end
    @testset "leftovers behind the end of one of two shadows" begin
        w = [1.3, 0.7, 2.1, 0.9, 0.3]
        d = smr_rest!(w, zeros(5), :pop)
        e = zeros(4)
        sizehint!(e, 5)
        autodiff(Reverse, smr_insert, Active, BatchDuplicated(w, (d, e)))
        @test d[1:4] == e[1:4] == [0.0, 3.0, 0.0, 0.0]
    end
end
