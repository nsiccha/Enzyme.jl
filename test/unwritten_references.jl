using Enzyme, Test

# An object with a reference that nothing reads back.
#
# LLVM deleted the store of such a reference: in the function itself on Julia 1.10, and in its
# derivatives also on Julia 1.12. The garbage collector does read it. It followed whatever the memory
# held before, and Julia crashed.

mutable struct URHolder
    c::Vector{Float64}
    n::Int
end
mutable struct URUnset
    c::Vector{Float64}
    n::Int
    URUnset(n) = (h = new(); h.n = n; h)
end
struct URPair
    a::Vector{Float64}
    b::Any
end
mutable struct URNested
    flag::Bool
    pair::URPair
    n::Int
end

# Nothing here reads the references of `h`, but the collector runs while `h` is in use.
@noinline function ur_collect!(h)
    h.n += 1
    GC.gc(false)
    return nothing
end
@noinline ur_touch!(h) = (h.n += 1; nothing)

ur_holder(x) = (h = URHolder(x, 1); ur_collect!(h); h.n * x[1])
ur_unset(x) = (h = URUnset(1); ur_collect!(h); h.n * x[1])
ur_nested(x) = (h = URNested(true, URPair(x, "s"), 1); ur_collect!(h); h.n * x[1])
function ur_loop(x)
    s = 0.0
    for i in 1:3
        h = URHolder(x, i)
        ur_collect!(h)
        s += h.n * x[i]
    end
    return s
end
# One reference is read back, the other isn't.
ur_mixed(x) = (h = URNested(true, URPair(x, "s"), 1); ur_collect!(h); h.n * h.pair.a[1])

ur_kept(x) = (h = URHolder(x, 1); ur_touch!(h); h.n * x[1])

# Leave memory of the size of these objects behind that holds other things than references.
ur_garbage() = sum(length, [fill(0x0123456789abcdef, i % 4 + 1) for i in 1:2000])

@testset "A collection while the object is in use: $f" for (f, expected) in (
        (ur_holder, [2.0, 0.0, 0.0]),
        (ur_unset, [2.0, 0.0, 0.0]),
        (ur_nested, [2.0, 0.0, 0.0]),
        (ur_loop, [2.0, 3.0, 4.0]),
        (ur_mixed, [2.0, 0.0, 0.0]),
    )
    x = [1.5, 2.5, 3.5]
    for _ in 1:20
        ur_garbage()
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
        @test dx == expected
        ur_garbage()
        @test only(autodiff(Forward, Const(f), Duplicated(x, [1.0, 0.0, 0.0]))) == expected[1]
    end
end

# The first word of each object in the tape: a reference to `x` or to its derivative, or null.
function ur_words!(words, tape)
    if tape isa Union{URHolder, URUnset}
        push!(words, unsafe_load(Ptr{Ptr{Cvoid}}(pointer_from_objref(tape))))
    elseif tape isa Union{Tuple, NamedTuple}
        foreach(t -> ur_words!(words, t), tape)
    end
    return words
end

@testset "An object kept between the two passes" begin
    x = [1.5, 2.5, 3.5]
    forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(ur_kept)}, Active, Duplicated{Vector{Float64}})
    for _ in 1:20
        ur_garbage()
        dx = zero(x)
        tape, _, _ = forward(Const(ur_kept), Duplicated(x, dx))
        words = ur_words!(Ptr{Cvoid}[], tape)
        @test words ⊆ (C_NULL, pointer_from_objref(x), pointer_from_objref(dx))
        GC.gc(false)
        reverse(Const(ur_kept), Duplicated(x, dx), 1.0, tape)
        @test dx == [2.0, 0.0, 0.0]
    end
end

@testset "No allocations are added" begin
    x = [1.5, 2.5, 3.5]
    dx = zero(x)
    gradient!(dx, x) = (autodiff(Reverse, Const(ur_kept), Active, Duplicated(x, dx)); nothing)
    gradient!(dx, x)
    # The object and its derivative.
    @test (@allocated gradient!(dx, x)) <= 64
end
