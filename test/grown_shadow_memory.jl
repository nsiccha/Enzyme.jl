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
    grown(::Type{T}, x) where {T <: Number} = T(x)
    grown(::Type{GrownPair}, x) = GrownPair(x, 2x)
    grown(::Type{GrownCount}, x) = GrownCount(x, 7)
    # The number of an element that carries the derivative
    number_of(x::Number) = real(x)
    number_of(x) = x.a
    zero_of(::Type{T}) where {T} = grown(T, 0.0)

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
    grow_front(w, m, x) = (pushfirst!(w, x[]); 2 * number_of(m[1]) + 3 * number_of(m[4]) + number_of(w[2]) * number_of(w[1]))
    grow_end(w, m, x) = (push!(w, x[]); 2 * number_of(m[1]) + 3 * number_of(m[4]) + number_of(w[4]))
    grow_local(w, x) = (v = vec(reshape(w, 1, :)); push!(v, x); 2 * number_of(w[1]) + 3 * number_of(w[2]))

    @testset "A shadow that gets longer leaves other arrays alone, $T" for T in (Float32, Float64, ComplexF64, GrownPair, GrownCount)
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
