using Enzyme, Test

# `sizehint!(v, n; first, shrink)` for vectors of complex numbers and of structs with numbers. The seeds of the last
# elements and the derivatives of what was read before must survive the change of the memory.

@static if VERSION >= v"1.11-"
    struct HintedPair
        a::Float64
        b::Float64
    end
    struct HintedCount
        a::Float64
        n::Int
    end
    hinted(::Type{T}, x) where {T <: Number} = T(x)
    hinted(::Type{HintedPair}, x) = HintedPair(x, 2x)
    hinted(::Type{HintedCount}, x) = HintedCount(x, 7)
    # The number that carries the seed of an element
    seed_of(x::Number) = real(x)
    seed_of(x) = x.a
    clear_seed(::Type{T}) where {T} = hinted(T, 0.0)

    hint_push!(w, y, first, shrink) = (sizehint!(w, 9; first, shrink); push!(w, y); nothing)
    hint_pop_push!(w, y, first, shrink) = (sizehint!(w, 9; first, shrink); pop!(w); push!(w, y); nothing)
    hint_popfirst_push!(w, y, first, shrink) = (sizehint!(w, 9; first, shrink); popfirst!(w); push!(w, y); nothing)
    function hint_four_steps!(w, y, first, shrink)
        sizehint!(w, 9; first, shrink)
        pushfirst!(w, y)
        popfirst!(w)
        popfirst!(w)
        push!(w, y)
        return nothing
    end
    pop_hint_push!(w, y, first, shrink) = (pop!(w); sizehint!(w, 9; first, shrink); push!(w, y); nothing)

    @testset "A seed for an element added after sizehint!, $T, $change, first = $first, shrink = $shrink" for T in (Float64, ComplexF64, HintedPair, HintedCount),
            change in (hint_push!, hint_pop_push!, hint_popfirst_push!, hint_four_steps!, pop_hint_push!), first in (false, true), shrink in (false, true)

        inputs = [1.0, 2.0, 3.0, 4.0]
        final = hinted.(T, inputs)
        change(final, hinted(T, 5.0), first, shrink)
        # Each final element is one of the inputs, so its seed belongs there.
        seeds = [10.0, 100.0, 1000.0, 10000.0]
        want = zeros(5)
        for (i, x) in enumerate(final)
            i <= 4 && (want[round(Int, seed_of(x))] += seeds[i])
        end
        dw = hinted.(T, seeds)
        dy = Ref(hinted(T, 0.0))
        autodiff(Reverse, (w, y, first, shrink) -> change(w, y[], first, shrink), Const, Duplicated(hinted.(T, inputs), dw), Duplicated(Ref(hinted(T, 5.0)), dy), Const(first), Const(shrink))
        @test seed_of(dy[]) == want[5]
        @test [seed_of(dw[i]) for i in 1:4] == want[1:4]

        dws = (hinted.(T, seeds), hinted.(T, 2 .* seeds))
        dys = (Ref(hinted(T, 0.0)), Ref(hinted(T, 0.0)))
        autodiff(Reverse, (w, y, first, shrink) -> change(w, y[], first, shrink), Const, BatchDuplicated(hinted.(T, inputs), dws), BatchDuplicated(Ref(hinted(T, 5.0)), dys), Const(first), Const(shrink))
        for (k, d, e) in ((1, dws[1], dys[1]), (2, dws[2], dys[2]))
            @test seed_of(e[]) == k * want[5]
            @test [seed_of(d[i]) for i in 1:4] == k .* want[1:4]
        end
    end

    function read_around_hint(w, n, first, shrink)
        before = seed_of(w[1]) * seed_of(w[2])
        sizehint!(w, n; first, shrink)
        return before + 2 * seed_of(w[1]) + seed_of(w[end])^2
    end

    @testset "Reads around sizehint!, $T, $room elements of room, first = $first, shrink = $shrink" for T in (Float64, ComplexF64, HintedPair, HintedCount),
            room in (0, 16), first in (false, true), shrink in (false, true)

        for n in (0, 4, 100)
            inputs = resize!(hinted.(T, collect(1.0:(4 + room))), 4)
            dw = resize!(fill(clear_seed(T), 4 + room), 4)
            autodiff(Reverse, read_around_hint, Active, Duplicated(copy(inputs), copy(dw)), Const(n), Const(first), Const(shrink))
            w = resize!(hinted.(T, collect(1.0:(4 + room))), 4)
            autodiff(Reverse, read_around_hint, Active, Duplicated(w, dw), Const(n), Const(first), Const(shrink))
            @test seed_of.(dw) == [4.0, 1.0, 0.0, 8.0]
            @test seed_of.(w) == 1:4
            T === HintedPair && @test all(x -> x.b == 0, dw)
            lanes = ntuple(_ -> resize!(fill(clear_seed(T), 4 + room), 4), 2)
            w = resize!(hinted.(T, collect(1.0:(4 + room))), 4)
            autodiff(Reverse, read_around_hint, Active, BatchDuplicated(w, lanes), Const(n), Const(first), Const(shrink))
            @test all(d -> seed_of.(d) == [4.0, 1.0, 0.0, 8.0], lanes)
        end
    end

    hint_result(w, n) = sum(seed_of, sizehint!(w, n; first = true))
    @testset "The vector that sizehint! returns, $T" for T in (ComplexF64, HintedPair, HintedCount)
        for n in (2, 50)
            w, dw = hinted.(T, [1.0, 2.0, 3.0]), fill(clear_seed(T), 3)
            autodiff(Reverse, hint_result, Active, Duplicated(w, dw), Const(n))
            @test seed_of.(dw) == ones(3)
        end
    end

    # Another array shares the memory behind the vector. The shadow of the vector gets longer after Reverse, and must
    # leave the derivative of that array alone.
    function shared_memory(z)
        m = reshape(copy(z), 2, 2)
        w = vec(m)
        pop!(w)
        return w, m
    end
    function front_room(z)
        w = similar(z, length(z) + 8)
        fill!(w, z[1])
        copyto!(w, 9, z, 1, length(z))
        for _ in 1:8
            popfirst!(w)
        end
        return w
    end
    grow_front(w, m, x) = (pushfirst!(w, x[]); 2 * seed_of(m[1]) + 3 * seed_of(m[4]) + seed_of(w[2]) * seed_of(w[1]))
    grow_end(w, m, x) = (push!(w, x[]); 2 * seed_of(m[1]) + 3 * seed_of(m[4]) + seed_of(w[4]))
    grow_local(w, x) = (v = vec(reshape(w, 1, :)); push!(v, x); 2 * seed_of(w[1]) + 3 * seed_of(w[2]))

    @testset "A shadow that gets longer leaves other arrays alone, $T" for T in (Float32, Float64, ComplexF64, HintedPair, HintedCount)
        make(x) = hinted.(T, x)
        for (f, dm_want, dx_want) in ((grow_front, [7, 0, 0, 3], 1), (grow_end, [2, 0, 0, 0], 4))
            w, m = shared_memory(make([1.0, 2.0, 3.0, 4.0]))
            dw, dm = shared_memory(fill(clear_seed(T), 4))
            x, dx = Ref(hinted(T, 5.0)), Ref(clear_seed(T))
            autodiff(Reverse, f, Active, Duplicated(w, dw), Duplicated(m, dm), Duplicated(x, dx))
            @test seed_of.(vec(dm)) == dm_want
            @test seed_of(dx[]) == dx_want
            @test seed_of.(dw) == [dm_want[1:3]; 0]
        end
        w, dw = front_room(make([5.0, 6.0, 7.0])), front_room(fill(clear_seed(T), 3))
        autodiff(Reverse, grow_local, Active, Duplicated(w, dw), Const(hinted(T, 1.0)))
        @test seed_of.(dw) == [2, 3, 0]
        lanes = ntuple(_ -> front_room(fill(clear_seed(T), 3)), 2)
        autodiff(Reverse, grow_local, Active, BatchDuplicated(front_room(make([5.0, 6.0, 7.0])), lanes), Const(hinted(T, 1.0)))
        @test all(d -> seed_of.(d) == [2, 3, 0], lanes)
    end
end
