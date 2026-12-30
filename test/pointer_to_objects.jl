# A `Ptr{T}` with a mutable `T` can point to the fields of a `T`, as `unsafe_load` reads it, or to the references
# that an array of them stores.
using Enzyme, LLVM, SparseArrays, Test

mutable struct PTONumbers
    x::Float64
    y::Float64
end

mutable struct PTOCounted
    n::Int
    x::Float64
    y::Float64
end

mutable struct PTONode
    x::Float64
    next::Ptr{PTONode}
    y::Float64
end

mutable struct PTOOne
    x::Float64
end

struct PTOPlain
    x::Float64
    y::Float64
end

struct PTOHandle{T}
    p::Ptr{T}
end

pto_use(o, x) = o.x * x[1] + o.y^2 * x[2]
@noinline pto_called(o, x) = pto_use(o, x)

pto_direct(p, x) = pto_use(unsafe_load(p), x)
pto_passed(p, x) = pto_called(unsafe_load(p), x)
pto_second(p, x) = pto_use(unsafe_load(p, 2), x)
pto_held(h, x) = pto_called(unsafe_load(h.p), x)

function pto_walk(p, x)
    s = 0.0
    while p != C_NULL
        o = unsafe_load(p)
        s += pto_use(o, x)
        p = o.next
    end
    return s
end

# The bytes of `count` objects of the type `T` with the fields `x = 3` and `y = 4`, and zeros for their shadow.
function pto_memory(::Type{T}, count::Int) where {T}
    words = sizeof(T) ÷ 8
    fields = zeros(words * count)
    for i in 0:(count - 1)
        fields[i * words + fieldoffset(T, Base.fieldindex(T, :x)) ÷ 8 + 1] = 3.0
        fields[i * words + fieldoffset(T, Base.fieldindex(T, :y)) ÷ 8 + 1] = 4.0
    end
    return fields, zeros(words * count)
end

function pto_gradient(f::F, ::Type{T}, wrap::W, at::Int) where {F, T, W}
    fields, dfields = pto_memory(T, 2)
    x, dx = [2.0, 5.0], zeros(2)
    GC.@preserve fields dfields begin
        p, dp = wrap(Ptr{T}(pointer(fields))), wrap(Ptr{T}(pointer(dfields)))
        autodiff(Reverse, Const(f), Active, Duplicated(p, dp), Duplicated(x, dx))
    end
    first = (at - 1) * (sizeof(T) ÷ 8) + 1
    return dx, dfields[first + fieldoffset(T, Base.fieldindex(T, :x)) ÷ 8], dfields[first + fieldoffset(T, Base.fieldindex(T, :y)) ÷ 8]
end

@testset "fields of a $T read with unsafe_load" for T in (PTOPlain, PTONumbers, PTOCounted, PTONode)
    @test pto_gradient(pto_direct, T, identity, 1) == ([3.0, 16.0], 2.0, 40.0)
    @test pto_gradient(pto_passed, T, identity, 1) == ([3.0, 16.0], 2.0, 40.0)
    @test pto_gradient(pto_second, T, identity, 2) == ([3.0, 16.0], 2.0, 40.0)
    @test pto_gradient(pto_held, T, PTOHandle, 1) == ([3.0, 16.0], 2.0, 40.0)
end

@noinline pto_one(o, x) = o.x^2 * x[1]
pto_only_field(p, x) = pto_one(unsafe_load(p), x)
pto_count(p, x) = (o = unsafe_load(p); o.n * o.x * x[o.n - 5])

@testset "a single field, and an integer field" begin
    one, done = PTOOne(3.0), PTOOne(0.0)
    counted, dcounted = PTOCounted(7, 3.0, 4.0), PTOCounted(0, 0.0, 0.0)
    x, dx, dz = [2.0, 5.0], zeros(2), zeros(2)
    GC.@preserve one done counted dcounted begin
        p, dp = Ptr{PTOOne}(pointer_from_objref(one)), Ptr{PTOOne}(pointer_from_objref(done))
        autodiff(Reverse, Const(pto_only_field), Active, Duplicated(p, dp), Duplicated(x, dx))
        q, dq = Ptr{PTOCounted}(pointer_from_objref(counted)), Ptr{PTOCounted}(pointer_from_objref(dcounted))
        autodiff(Reverse, Const(pto_count), Active, Duplicated(q, dq), Duplicated(x, dz))
    end
    @test (dx, done.x) == ([9.0, 0.0], 12.0)
    @test (dz, dcounted.x, dcounted.y) == ([0.0, 21.0], 35.0, 0.0)
end

@testset "a list linked by pointers" begin
    a, b = PTONode(3.0, C_NULL, 4.0), PTONode(1.0, C_NULL, 2.0)
    da, db = PTONode(0.0, C_NULL, 0.0), PTONode(0.0, C_NULL, 0.0)
    x, dx = [2.0, 5.0], zeros(2)
    GC.@preserve a b da db begin
        a.next, da.next = pointer_from_objref(b), pointer_from_objref(db)
        p, dp = Ptr{PTONode}(pointer_from_objref(a)), Ptr{PTONode}(pointer_from_objref(da))
        autodiff(Reverse, Const(pto_walk), Active, Duplicated(p, dp), Duplicated(x, dx))
    end
    @test dx == [4.0, 20.0]
    @test (da.x, da.y, db.x, db.y) == (2.0, 40.0, 2.0, 20.0)
end

# The derivative of `f(p, x)` for the numbers 3 and 4 behind `p` and `x = [2, 5]`.
function pto_numbers(f::F, mode, ret, seed) where {F}
    m, dm, x, dx = [3.0, 4.0], copy(seed), [2.0, 5.0], zeros(2)
    GC.@preserve m dm begin
        p, dp = Ptr{PTONumbers}(pointer(m)), Ptr{PTONumbers}(pointer(dm))
        autodiff(mode, Const(f), ret, Duplicated(p, dp), Duplicated(x, dx))
    end
    return dx, dm
end

@noinline pto_make(x) = PTONumbers(x[1]^2, x[2])
pto_store(p, x) = (unsafe_store!(p, PTONumbers(x[1]^2, x[2])); nothing)
pto_store_read(p, x) = (unsafe_store!(p, PTONumbers(x[1]^2, x[2])); o = unsafe_load(p); 3 * o.x + o.y^2)
pto_store_called(p, x) = (unsafe_store!(p, pto_make(x)); pto_called(unsafe_load(p), x))

@testset "an object written with unsafe_store!" begin
    @test pto_numbers(pto_store, Reverse, Const, [10.0, 1.0]) == ([40.0, 1.0], [0.0, 0.0])
    @test pto_numbers(pto_store_read, Reverse, Active, zeros(2)) == ([12.0, 10.0], [0.0, 0.0])
    @test pto_numbers(pto_store_called, Reverse, Active, zeros(2)) == ([12.0, 75.0], [0.0, 0.0])
end

@testset "other modes: $f" for f in (pto_direct, pto_passed)
    @test pto_numbers(f, set_runtime_activity(Reverse), Active, zeros(2)) == ([3.0, 16.0], [2.0, 40.0])
    m, d1, d2, x, dx = [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [2.0, 5.0], zeros(2)
    GC.@preserve m d1 d2 begin
        p, dp1, dp2 = Ptr{PTONumbers}(pointer(m)), Ptr{PTONumbers}(pointer(d1)), Ptr{PTONumbers}(pointer(d2))
        @test autodiff(Forward, Const(f), Duplicated(p, dp2), Duplicated(x, [1.0, 0.0])) == (43.0,)
        two = autodiff(Forward, Const(f), BatchDuplicated(p, (dp1, dp2)), BatchDuplicated(x, (zeros(2), zeros(2))))
        @test values(only(two)) == (2.0, 40.0)
        autodiff(Reverse, Const(f), Active, Const(p), Duplicated(x, dx))
        @test dx == [3.0, 16.0]
    end
end

mutable struct PTOArrayFirst
    a::Vector{Float64}
    s::Float64
end

mutable struct PTONumberFirst
    s::Float64
    a::Vector{Float64}
end

pto_array(o, x) = o.a[1]^2 * x[1] + o.s * x[2]
@noinline pto_array_called(o, x) = pto_array(o, x)
pto_array_direct(p, x) = pto_array(unsafe_load(p), x)
pto_array_passed(p, x) = pto_array_called(unsafe_load(p), x)

@testset "an object with an array: $f" for f in (pto_array_direct, pto_array_passed)
    a, da, b, db = [3.0], [0.0], [3.0], [0.0]
    for (o, d, array) in (
            (PTOArrayFirst(a, 4.0), PTOArrayFirst(da, 0.0), da), (PTONumberFirst(4.0, b), PTONumberFirst(0.0, db), db),
        )
        x, dx = [2.0, 5.0], zeros(2)
        GC.@preserve o d begin
            p, dp = Ptr{typeof(o)}(pointer_from_objref(o)), Ptr{typeof(o)}(pointer_from_objref(d))
            autodiff(Reverse, Const(f), Active, Duplicated(p, dp), Duplicated(x, dx))
        end
        @test (dx, array, d.s) == ([9.0, 4.0], [12.0], 5.0)
    end
end

mutable struct PTOIntegerFirst
    n::Int
    x::Float64
    y::Float64
end

# Two references are as long as its integers, which have no derivative.
mutable struct PTOIntegersFirst
    n::Int
    m::Int
    x::Float64
    y::Float64
end

@noinline pto_copy_one(to, from) = (unsafe_copyto!(to, from, 1); nothing)
@noinline pto_copy_two(to, from) = (unsafe_copyto!(to, from, 2); nothing)
@noinline pto_copy_many(to, from, n) = (unsafe_copyto!(to, from, n); nothing)
pto_copied_one(w, v, x) = (GC.@preserve w v pto_copy_one(pointer(w), pointer(v)); pto_called(w[1], x))
pto_copied_two(w, v, x) = (GC.@preserve w v pto_copy_two(pointer(w), pointer(v)); pto_called(w[1], x))
pto_copied_many(w, v, x) = (GC.@preserve w v pto_copy_many(pointer(w), pointer(v), length(v)); pto_called(w[1], x))
pto_copied_here(w, v, x) = (GC.@preserve w v unsafe_copyto!(pointer(w), pointer(v), 1); pto_called(w[1], x))

function pto_refused(run::F) where {F}
    try
        run()
    catch e
        e isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        return true
    end
    return false
end

# `unsafe_copyto!` between pointers to mutable objects copies references, also if both pointers are arguments and nothing
# shows that. Reverse stopped with an error, or lost the gradient of the objects if it copied one reference to a `Const`.
@testset "copied references: $f, $(nameof(typeof(make(0.0))))" for f in (pto_copied_one, pto_copied_two, pto_copied_many, pto_copied_here),
        make in (x -> PTONumbers(x, x + 1), x -> PTOIntegerFirst(7, x, x + 1), x -> PTOIntegersFirst(7, 8, x, x + 1))
    for constant in (false, true)
        v, dv = [make(3.0), make(6.0)], [make(0.0), make(0.0)]
        w, dw = [make(1.0), make(1.0)], [make(0.0), make(0.0)]
        foreach(d -> (d.x = d.y = 0.0), dv)
        x, dx = [2.0, 5.0], zeros(2)
        to = constant ? Const(w) : Duplicated(w, dw)
        run() = (autodiff(Reverse, Const(f), Active, to, Duplicated(v, dv), Duplicated(x, dx)); (dx, dv[1].x, dv[1].y))
        if !constant
            @test run() == ([3.0, 16.0], 2.0, 40.0)
        elseif VERSION < v"1.11-" && f !== pto_copied_here
            # Julia 1.10 passes a pointer to a called function as an integer. What that function stores in a `Const` array
            # through it goes unnoticed, and the gradient is lost.
            @test_broken pto_refused(run)
        else
            # A `Const` array cannot keep the derivative of what is copied into it, which Reverse has to say.
            @test pto_refused(run)
        end
    end
end

@noinline pto_any_array(p, x) = pto_array(unsafe_load(Ptr{Any}(p))::PTOArrayFirst, x)
@noinline pto_any_vector(p, x) = (a = unsafe_load(Ptr{Any}(p))::Vector{Float64}; a[1]^2 * x[1] + a[2] * x[2])
@noinline pto_raw_vector(p, x) = (a = unsafe_pointer_to_objref(unsafe_load(Ptr{Ptr{Cvoid}}(p)))::Vector{Float64}; a[1]^2 * x[1] + a[2] * x[2])

@testset "a reference to an array, read through an argument" begin
    for (f, v, dv, derivative) in (
            (pto_any_array, [PTOArrayFirst([3.0], 4.0)], [PTOArrayFirst([0.0], 0.0)], d -> [d.a[1], d.s]),
            (pto_any_vector, [[3.0, 4.0]], [[0.0, 0.0]], identity), (pto_raw_vector, [[3.0, 4.0]], [[0.0, 0.0]], identity),
        )
        x, dx = [2.0, 5.0], zeros(2)
        GC.@preserve v dv autodiff(Reverse, Const(f), Active, Duplicated(pointer(v), pointer(dv)), Duplicated(x, dx))
        @test (dx, derivative(dv[1])) == ([9.0, 4.0], [12.0, 5.0])
    end
end

@noinline pto_referenced(p, x) = pto_use(unsafe_pointer_to_objref(unsafe_load(Ptr{Ptr{Cvoid}}(p)))::PTONumbers, x)
pto_storage(v, x) = GC.@preserve v pto_referenced(pointer(v), x)
@noinline pto_loaded(p, x) = pto_use(unsafe_load(Ptr{Any}(p))::PTONumbers, x)
pto_storage_any(v, x) = GC.@preserve v pto_loaded(pointer(v), x)

@testset "references read from an array through its pointer: $f" for f in (pto_storage, pto_storage_any)
    v, dv = [PTONumbers(3.0, 4.0)], [PTONumbers(0.0, 0.0)]
    x, dx = [2.0, 5.0], zeros(2)
    autodiff(Reverse, Const(f), Active, Duplicated(v, dv), Duplicated(x, dx))
    @test dx == [3.0, 16.0]
    @test (dv[1].x, dv[1].y) == (2.0, 40.0)
end

function pto_typetree(@nospecialize(T))
    layout = string(LLVM.DataLayout(LLVM.JITTargetMachine()))
    return LLVM.Context(ctx -> string(Enzyme.typetree(T, ctx, layout)))
end

@testset "what is known of the memory behind a pointer" begin
    @test pto_typetree(Ptr{PTOPlain}) == "{[-1]:Pointer, [-1,-1]:Float@double}"
    @test pto_typetree(Ptr{PTONumbers}) == "{[-1]:Pointer}"
    # an array of them still holds references
    storage = VERSION < v"1.11-" ? Vector{PTONumbers} : Memory{PTONumbers}
    @test occursin("-1,-1]:Float@double", pto_typetree(storage))
    @static if Base.USE_GPL_LIBS
        # no array holds references to the structures of CHOLMOD
        dense = SparseArrays.LibSuiteSparse.cholmod_dense_struct
        @test !Enzyme.is_ambiguous_pointee(dense)
        @test pto_typetree(Ptr{dense}) != "{[-1]:Pointer}"
    end
end
