using Enzyme, Test, LinearAlgebra, Random

const RESIZE_SYSTEM = [2.0 1.0 0.0; 0.5 3.0 1.0; 0.0 1.0 4.0]

function solve_resize(x)
    y = RESIZE_SYSTEM \ x
    resize!(y, 2)
    return sum(y)
end

scale2!(v) = (v .*= 2; nothing)
function EnzymeRules.augmented_primal(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(scale2!)}, ::Type{<:Const}, v::Duplicated)
    scale2!(v.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(scale2!)}, ::Type{<:Const}, tape, v::Duplicated)
    scale2!(v.dval)
    return (nothing,)
end
function user_resize(x)
    y = copy(x)
    scale2!(y)
    push!(y, 0.0)
    pop!(y)
    return y[1] + y[2]
end

@testset "Reverse rules see the shadow at the time of the call" begin
    x = [1.0, 2.0, 3.0]
    @test only(Enzyme.gradient(Reverse, solve_resize, x)) ≈ [0.45, 0.2, -0.05]
    @test only(Enzyme.gradient(Reverse, user_resize, x)) ≈ [2.0, 2.0, 0.0]
end

@static if VERSION >= v"1.11-"
    function replace_element!(v, ::Val{op}) where {op}
        if op === :front
            a = popfirst!(v)
            pushfirst!(v, 2a)
        elseif op === :middle
            a = popat!(v, 2)
            insert!(v, 2, 2a)
        elseif op === :end
            a = pop!(v)
            push!(v, 2a)
        elseif op === :pop_insert
            # Reversing the insertion moves v[3]'s adjoint to v[2]. Leaving a
            # copy there counts it again when the pop restores the third slot.
            a = pop!(v)
            insert!(v, 2, v[1] - v[2])
            return sum(abs2, v) + abs2(a)
        elseif op === :push
            push!(v, v[1])
        elseif op === :popfirst
            a = popfirst!(v)
            return sum(abs2, v) + a
        end
        return sum(abs2, v)
    end

    # Generate valid indices outside the differentiated function. Each replay
    # follows the same operations on the original and the perturbed inputs.
    function changes(rng, n, steps)
        ops = Tuple{Int, Int}[]
        for _ in 1:steps
            op = n == 0 ? rand(rng, (1, 3, 5, 7, 8)) : rand(rng, 1:9)
            i = 0
            if op in (1, 3, 5)
                i = rand(rng, 1:(n + 1))
                n += 1
            elseif op in (2, 4, 6)
                i = rand(rng, 1:n)
                n -= 1
            elseif op == 7
                n = i = rand(rng, 0:9)
            elseif op == 8
                n += 2
            else
                n = 0
            end
            push!(ops, (op, i))
        end
        return ops
    end

    function replay!(v, ops)
        a, b = v[1], v[2]
        s = zero(a)
        for (op, i) in ops
            if op == 1
                push!(v, a)
            elseif op == 2
                s += abs2(pop!(v))
            elseif op == 3
                pushfirst!(v, b)
            elseif op == 4
                s += abs2(popfirst!(v))
            elseif op == 5
                insert!(v, i, a - b)
            elseif op == 6
                s += abs2(popat!(v, i))
            elseif op == 7
                n = length(v)
                resize!(v, i)
                for j in (n + 1):i
                    v[j] = a + b
                end
            elseif op == 8
                append!(v, (a, b))
            else
                empty!(v)
            end
        end
        for x in v
            s += abs2(x)
        end
        return s
    end

    function resize_outputs!(out, f, v, ops)
        out[1] = f(v, ops)
        out[2] = 3 * out[1]
        return nothing
    end

    function buffer(x, reserve)
        reserve || return copy(x)
        mem = Memory{eltype(x)}(undef, 128)
        return copyto!(Base.wrap(Array, Base.memoryref(mem, 49), length(x)), x)
    end

    function check_resize(f, x::Vector{T}, ops, reserve) where {T}
        h = T(0.125)
        want = similar(x)
        for i in eachindex(x)
            lo, hi = copy(x), copy(x)
            lo[i] -= h
            hi[i] += h
            want[i] = (f(hi, ops) - f(lo, ops)) / (2h)
        end

        dx = buffer(zero(x), reserve)
        first = buffer(zero(x), reserve)
        second = buffer(zero(x), reserve)
        before = (dx.ref, first.ref, second.ref)
        autodiff(Reverse, f, Active, Duplicated(buffer(x, reserve), dx), Const(ops))
        out = BatchDuplicated(zeros(T, 2), (T[1, 0], T[0, 1]))
        autodiff(Reverse, resize_outputs!, Const, out, Const(f), BatchDuplicated(buffer(x, reserve), (first, second)), Const(ops))
        for (lane, ref, expected) in zip((dx, first, second), before, (want, want, 3 .* want))
            @test lane.ref === ref
            @test length(lane) == length(x)
            @test lane ≈ expected
        end
        return nothing
    end

    @testset "Caller-owned vector, $T" for T in (Float64, Float32)
        @testset "$op" for op in (:front, :middle, :end, :pop_insert, :push, :popfirst)
            for reserve in (false, true)
                check_resize(replace_element!, T[0.6, 1.3, 1.1], Val(op), reserve)
            end
        end
        # The operations are linear and the objective quadratic. Dyadic
        # values and a dyadic step keep Float32 differences exact.
        rng = Xoshiro(0x000671df)
        @testset "sequence $j" for j in 1:300
            ops = changes(rng, 3, 24)
            for reserve in (false, true)
                check_resize(replay!, T[0.5, 1.25, 2], ops, reserve)
            end
        end
    end
end
