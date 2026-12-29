using Enzyme, Test

# Reverse makes the shadow of a vector longer if the function made the vector longer. The memory behind the shadow can belong to
# another shadow, and that keeps its derivatives.

@static if VERSION >= v"1.11-"
    struct GrownPair
        a::Float64
        b::Float64
    end
    struct GrownCount
        a::Float64
        n::Int
    end
    struct GrownRecord
        a::Float64
        v::Vector{Float64}
    end
    grown(::Type{T}, x) where {T <: Number} = T(x)
    grown(::Type{GrownPair}, x) = GrownPair(x, 2x)
    grown(::Type{GrownCount}, x) = GrownCount(x, 7)
    grown(::Type{GrownRecord}, x) = GrownRecord(x, [2x])
    # The number of an element that carries the derivative
    number_of(x::Number) = real(x)
    number_of(x) = x.a
    zero_of(::Type{T}) where {T} = grown(T, 0.0)

    function shared_memory(z)
        m = reshape(copy(z), 2, 2)
        w = vec(m)
        # `pop!` would also take the references of the last element of `m`.
        setfield!(w, :size, (3,))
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
    grow_front(w, m, x) = (pushfirst!(w, x[]); 2 * number_of(m[1]) + 3 * number_of(m[4]) + number_of(w[2]) * number_of(w[1]))
    grow_end(w, m, x) = (push!(w, x[]); 2 * number_of(m[1]) + 3 * number_of(m[4]) + number_of(w[4]))
    grow_local(w, x) = (v = vec(reshape(w, 1, :)); push!(v, x); 2 * number_of(w[1]) + 3 * number_of(w[2]))

    grow_and_reserve(w, m, x) = (push!(w, x[]); sizehint!(w, 40); 2 * number_of(m[1]) + 3 * number_of(m[4]) + number_of(w[4]))
    # The result needs `x` only if `w` and `m` share their memory.
    store_in_shared(w, m, x) = (w[1] = x[]; number_of(m[1])^2)

    @testset "The shadows share their memory after the call as the arrays do, $T, $f" for
        T in (Float32, Float64, ComplexF64, GrownPair, GrownCount, GrownRecord), f in (grow_front, grow_end, grow_and_reserve)
        w, m = shared_memory(grown.(T, [1.0, 2.0, 3.0, 4.0]))
        dw, dm = shared_memory(fill(zero_of(T), 4))
        for _ in 1:3
            autodiff(Reverse, f, Active, Duplicated(w, dw), Duplicated(m, dm), Duplicated(Ref(grown(T, 5.0)), Ref(zero_of(T))))
            @test length(dw) == length(w)
            @test (dw.ref.mem === dm.ref.mem) == (w.ref.mem === m.ref.mem)
            dx = Ref(zero_of(T))
            fill!(dw, zero_of(T))
            fill!(dm, zero_of(T))
            autodiff(Reverse, store_in_shared, Active, Duplicated(w, dw), Duplicated(m, dm), Duplicated(Ref(grown(T, 5.0)), dx))
            @test number_of(dx[]) == (w.ref.mem === m.ref.mem ? 10 : 0)
        end
    end

    # The new element refers to the array of `x`. That of `m` in the same memory has the derivative of what it held before.
    read_and_grow(w, m, x) = (s = 3 * number_of(m[4]); push!(w, x[]); s + number_of(w[4]) * w[4].v[1] + 5 * m[1].v[1])
    @testset "New elements with references stay in the memory of the shadow, $lanes shadows" for lanes in (1, 2)
        w, m = shared_memory(grown.(GrownRecord, [1.0, 2.0, 3.0, 4.0]))
        shadows = ntuple(_ -> shared_memory(grown.(GrownRecord, zeros(4))), lanes)
        x, dxs = Ref(GrownRecord(5.0, [7.0])), ntuple(_ -> Ref(GrownRecord(0.0, [0.0])), lanes)
        dws, dms = first.(shadows), last.(shadows)
        places = map(dw -> dw.ref, dws)
        if lanes == 1
            autodiff(Reverse, read_and_grow, Active, Duplicated(w, dws[1]), Duplicated(m, dms[1]), Duplicated(x, dxs[1]))
        else
            autodiff(Reverse, read_and_grow, Active, BatchDuplicated(w, dws), BatchDuplicated(m, dms), BatchDuplicated(x, dxs))
        end
        for (dw, dm, dx, place) in zip(dws, dms, dxs, places)
            @test dw.ref === place
            @test length(dw) == 4
            @test [e.a for e in dm] == [0 0; 0 3]
            @test (dx[].a, dx[].v) == (7, [5])
            @test dw[4].v === dm[4].v === dx[].v
            @test dw[1].v === dm[1].v == [5]
        end
    end

    push_one(w, x) = (push!(w, x[]); number_of(w[end])^2)
    push_five(w, x) = (empty!(w); foreach(_ -> push!(w, x[]), 1:5); sum(e -> number_of(e)^2, w))
    @testset "The memory of the shadow does not grow with each call, $T, $lanes shadows" for T in (Float64, GrownPair, GrownCount, GrownRecord), lanes in (1, 2)
        for (f, want) in ((push_one, 4), (push_five, 20))
            w, dws = [grown(T, 1.0)], ntuple(_ -> [zero_of(T)], lanes)
            for _ in 1:40
                x, dxs = Ref(grown(T, 2.0)), ntuple(_ -> Ref(zero_of(T)), lanes)
                if lanes == 1
                    autodiff(Reverse, f, Active, Duplicated(w, dws[1]), Duplicated(x, dxs[1]))
                else
                    autodiff(Reverse, f, Active, BatchDuplicated(w, dws), BatchDuplicated(x, dxs))
                end
                @test all(dx -> number_of(dx[]) == want, dxs)
                resize!(w, 1)
                foreach(dw -> resize!(dw, 1), dws)
            end
            @test all(dw -> length(dw.ref.mem) <= 40, dws)
        end
    end

    @testset "A shadow that gets longer leaves other arrays alone, $T" for
        T in (Float32, Float64, ComplexF64, GrownPair, GrownCount, GrownRecord)
        make(x) = grown.(T, x)
        for (f, dm_want, dx_want) in ((grow_front, [7, 0, 0, 3], 1), (grow_end, [2, 0, 0, 0], 4))
            w, m = shared_memory(make([1.0, 2.0, 3.0, 4.0]))
            dw, dm = shared_memory(fill(zero_of(T), 4))
            x, dx = Ref(grown(T, 5.0)), Ref(zero_of(T))
            autodiff(Reverse, f, Active, Duplicated(w, dw), Duplicated(m, dm), Duplicated(x, dx))
            @test number_of.(vec(dm)) == dm_want
            @test number_of(dx[]) == dx_want
            @test number_of.(dw) == [dm_want[1:3]; 0]
        end
        # Vectors that share memory and hold structs with an integer are not covered (`shared_memory_resize`).
        T === GrownCount && continue
        w, dw = front_room(make([5.0, 6.0, 7.0])), front_room(fill(zero_of(T), 3))
        autodiff(Reverse, grow_local, Active, Duplicated(w, dw), Const(grown(T, 1.0)))
        @test number_of.(dw) == [2, 3, 0]
        lanes = ntuple(_ -> front_room(fill(zero_of(T), 3)), 2)
        autodiff(Reverse, grow_local, Active, BatchDuplicated(front_room(make([5.0, 6.0, 7.0])), lanes), Const(grown(T, 1.0)))
        @test all(d -> number_of.(d) == [2, 3, 0], lanes)
    end
end
