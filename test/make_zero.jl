module MakeZeroTests

using Enzyme
using StaticArrays
using Test

# Universal getters/setters for built-in and custom containers/wrappers
getx(w::Base.RefValue) = w[]
getx(w::Core.Box) = w.contents
getx(w) = first(w)
gety(w) = last(w)

setx!(w::Base.RefValue, x) = (w[] = x)
setx!(w::Core.Box, x) = (w.contents = x)
setx!(w, x) = (w[begin] = x)
sety!(w, y) = (w[end] = y)

# non-isbits MArray doesn't support setindex!, so requires a little hack
function setx!(w::MArray{S, T}, x) where {S, T}
    if isbitstype(T)
        w[begin] = x
    else
        w.data = (x, Base.tail(w.data)...)
    end
    return x
end

function sety!(w::MArray{S, T}, y) where {S, T}
    if isbitstype(T)
        w[end] = y
    else
        w.data = (Base.front(w.data)..., y)
    end
    return y
end

struct Empty end

mutable struct MutableEmpty end

Base.:(==)(::MutableEmpty, ::MutableEmpty) = true

struct Wrapper{T}
    x::T
end

Base.:(==)(a::Wrapper, b::Wrapper) = (a === b) || (a.x == b.x)
getx(a::Wrapper) = a.x

mutable struct MutableWrapper{T}
    x::T
end

Base.:(==)(a::MutableWrapper, b::MutableWrapper) = (a === b) || (a.x == b.x)

getx(a::MutableWrapper) = a.x
setx!(a::MutableWrapper, x) = (a.x = x)

struct DualWrapper{Tx, Ty}
    x::Tx
    y::Ty
end

DualWrapper{T}(x::T, y) where {T} = DualWrapper{T, typeof(y)}(x, y)

function Base.:(==)(a::DualWrapper, b::DualWrapper)
    return (a === b) || ((a.x == b.x) && (a.y == b.y))
end

getx(a::DualWrapper) = a.x
gety(a::DualWrapper) = a.y

mutable struct MutableDualWrapper{Tx, Ty}
    x::Tx
    y::Ty
end

MutableDualWrapper{T}(x::T, y) where {T} = MutableDualWrapper{T, typeof(y)}(x, y)

function Base.:(==)(a::MutableDualWrapper, b::MutableDualWrapper)
    return (a === b) || ((a.x == b.x) && (a.y == b.y))
end

getx(a::MutableDualWrapper) = a.x
gety(a::MutableDualWrapper) = a.y

setx!(a::MutableDualWrapper, x) = (a.x = x)
sety!(a::MutableDualWrapper, y) = (a.y = y)

struct Incomplete{T}
    s::String
    x::Float64
    w::T
    z  # not initialized
    Incomplete(s, x, w) = new{typeof(w)}(s, x, w)
end

function Base.:(==)(a::Incomplete, b::Incomplete)
    (a === b) && return true
    ((a.s == b.s) && (a.x == b.x) && (a.w == b.w)) || return false
    if isdefined(a, :z) && isdefined(b, :z)
        (a.z == b.z) || return false
    elseif isdefined(a, :z) || isdefined(b, :z)
        return false
    end
    return true
end

mutable struct MutableIncomplete{T}
    s::String
    const x::Float64
    y::Float64
    z  # not initialized
    w::T
    function MutableIncomplete(s, x, y, w)
        ret = new{typeof(w)}(s, x, y)
        ret.w = w
        return ret
    end
end

function Base.:(==)(a::MutableIncomplete, b::MutableIncomplete)
    (a === b) && return true
    if (a.s != b.s) || (a.x != b.x) || (a.y != b.y) || (a.w != b.w)
        return false
    end
    if isdefined(a, :z) && isdefined(b, :z)
        (a.z == b.z) || return false
    elseif isdefined(a, :z) || isdefined(b, :z)
        return false
    end
    return true
end

mutable struct CustomVector{T} <: AbstractVector{T}
    data::Vector{T}
end

Base.:(==)(a::CustomVector, b::CustomVector) = (a === b) || (a.data == b.data)

function Enzyme.EnzymeCore.make_zero(
        ::Type{CV}, seen::IdDict, prev::CV, ::Val{copy_if_inactive}
    ) where {CV <: CustomVector{<:AbstractFloat}, copy_if_inactive}
    @info "make_zero(::CustomVector)"
    if haskey(seen, prev)
        return seen[prev]
    end
    new = CustomVector(zero(prev.data))::CV
    seen[prev] = new
    return new
end

function Enzyme.EnzymeCore.make_zero!(prev::CustomVector{<:AbstractFloat}, seen)::Nothing
    @info "make_zero!(::CustomVector)"
    if !isnothing(seen)
        if prev in seen
            return nothing
        end
        push!(seen, prev)
    end
    fill!(prev.data, false)
    return nothing
end

function Enzyme.EnzymeCore.make_zero!(prev::CustomVector{<:AbstractFloat})
    return Enzyme.EnzymeCore.make_zero!(prev, nothing)
end

function Enzyme.EnzymeCore.remake_zero!(prev::CustomVector{<:AbstractFloat}, seen)::Nothing
    @info "make_zero!(::CustomVector)"
    if !isnothing(seen)
        if prev in seen
            return nothing
        end
        push!(seen, prev)
    end
    fill!(prev.data, false)
    return nothing
end

function Enzyme.EnzymeCore.remake_zero!(prev::CustomVector{<:AbstractFloat})
    return Enzyme.EnzymeCore.remake_zero!(prev, nothing)
end

struct WithIO{F}  # issue 2091
    v::Vector{Float64}
    callback::F
    function WithIO(v, io)
        callback() = println(io, "hello")
        return new{typeof(callback)}(v, callback)
    end
end

mutable struct AtomicAccumulator
    @atomic x::Float64
    @atomic n::Int
    v::Vector{Float64}
end

struct LockedData
    lock::ReentrantLock
    data::Vector{Float64}
end

# Run `f()` while another task holds `l`; that task keeps `[1.0]` in its
# task-local storage, so a test can check that make_zero left it alone.
function with_lock_held_elsewhere(f, l)
    started = Base.Event()
    release = Base.Event()
    holder = Threads.@spawn begin
        task_local_storage(:make_zero_test, [1.0])
        lock(l)
        notify(started)
        wait(release)
        unlock(l)
    end
    wait(started)
    try
        return f(holder)
    finally
        notify(release)
        wait(holder)
    end
end

macro test_noerr(expr)
    return quote
        @test_nowarn try
            # catch errors to get failed test instead of "exception outside of a @test"
            $(esc(expr))
        catch e
            showerror(stderr, e)
        end
    end
end

const scalartypes = [Float32, ComplexF32, Float64, ComplexF64]

const inactivetup = ("a", Empty(), MutableEmpty())
const inactivearr = [inactivetup]

const wrappers = [
    (name = "Tuple{X}", f = tuple, N = 1, mutable = false, typed = true),
    (name = "@NamedTuple{x::X}", f = (NamedTuple{(:x,)} ∘ tuple), N = 1, mutable = false, typed = true),
    (name = "struct{X}", f = Wrapper, N = 1, mutable = false, typed = true),

    (name = "@NamedTuple{x}", f = (@NamedTuple{x} ∘ tuple), N = 1, mutable = false, typed = false),
    (name = "struct{Any}", f = Wrapper{Any}, N = 1, mutable = false, typed = false),

    (name = "Array{X}", f = (x -> [x]), N = 1, mutable = true, typed = true),
    (name = "Base.RefValue{X}", f = Ref, N = 1, mutable = true, typed = true),
    (name = "mutable struct{X}", f = MutableWrapper, N = 1, mutable = true, typed = true),

    (name = "Array{Any}", f = (x -> Any[x]), N = 1, mutable = true, typed = false),
    (name = "Base.RefValue{Any}", f = Ref{Any}, N = 1, mutable = true, typed = false),
    (name = "Core.Box", f = Core.Box, N = 1, mutable = true, typed = false),
    (name = "mutable struct{Any}", f = MutableWrapper{Any}, N = 1, mutable = true, typed = false),

    (name = "Tuple{X,Y}", f = tuple, N = 2, mutable = false, typed = true),
    (name = "@NamedTuple{x::X,y::Y}", f = (NamedTuple{(:x, :y)} ∘ tuple), N = 2, mutable = false, typed = true),
    (name = "struct{X,Y}", f = DualWrapper, N = 2, mutable = false, typed = true),

    (name = "@NamedTuple{x,y::Y}", f = ((x, y) -> @NamedTuple{x, y::typeof(y)}((x, y))), N = 2, mutable = false, typed = :partial),
    (name = "struct{Any,Y}", f = DualWrapper{Any}, N = 2, mutable = false, typed = :partial),

    (name = "@NamedTuple{x,y}", f = @NamedTuple{x, y} ∘ tuple, N = 2, mutable = false, typed = false),
    (name = "struct{Any}", f = DualWrapper{Any, Any}, N = 2, mutable = false, typed = false),

    (name = "mutable struct{X,Y}", f = MutableDualWrapper, N = 2, mutable = true, typed = true),

    (name = "Array{promote_type(X,Y)}", f = ((x, y) -> [x, y]), N = 2, mutable = true, typed = :promoted),
    (name = "mutable struct{Any,Y}", f = MutableDualWrapper{Any}, N = 2, mutable = true, typed = :partial),

    (name = "Array{Any}", f = ((x, y) -> Any[x, y]), N = 2, mutable = true, typed = false),
    (name = "mutable struct{Any,Any}", f = MutableDualWrapper{Any, Any}, N = 2, mutable = true, typed = false),

    # StaticArrays extension
    (name = "SVector{1,X}", f = SVector{1} ∘ tuple, N = 1, mutable = false, typed = true),
    (name = "SVector{1,Any}", f = SVector{1, Any} ∘ tuple, N = 1, mutable = false, typed = false),
    (name = "MVector{1,X}", f = MVector{1} ∘ tuple, N = 1, mutable = true, typed = true),
    (name = "MVector{1,Any}", f = MVector{1, Any} ∘ tuple, N = 1, mutable = true, typed = false),
    (name = "SVector{2,promote_type(X,Y)}", f = SVector{2} ∘ tuple, N = 2, mutable = false, typed = :promoted),
    (name = "SVector{2,Any}", f = SVector{2, Any} ∘ tuple, N = 2, mutable = false, typed = false),
    (name = "MVector{2,promote_type(X,Y)}", f = MVector{2} ∘ tuple, N = 2, mutable = true, typed = :promoted),
    (name = "MVector{2,Any}", f = MVector{2, Any} ∘ tuple, N = 2, mutable = true, typed = false),
]

@static if VERSION < v"1.11-"
else
    _memory(x::Vector) = Memory{eltype(x)}(x)
    push!(
        wrappers,
        (name = "Memory{X}", f = (x -> _memory([x])), N = 1, mutable = true, typed = true),
        (name = "Memory{Any}", f = (x -> _memory(Any[x])), N = 1, mutable = true, typed = false),
        (name = "Memory{promote_type(X,Y)}", f = ((x, y) -> _memory([x, y])), N = 2, mutable = true, typed = :promoted),
        (name = "Memory{Any}", f = ((x, y) -> _memory(Any[x, y])), N = 2, mutable = true, typed = false),
    )
end

function test_make_zero()
    @testset "scalars" begin
        @testset "$T" for T in scalartypes
            x = oneunit(T)
            x_makez = make_zero(x)
            @test typeof(x_makez) === T  # correct type
            @test x_makez == zero(T)     # correct value
            @test x == oneunit(T)        # no mutation of original (relevant for BigFloat)
        end
    end
    @testset "nested types" begin
        @testset "$T in $(wrapper.name)" for
            T in scalartypes, wrapper in filter(w -> (w.N == 1), wrappers)
            x = oneunit(T)
            w = wrapper.f(x)
            w_makez = make_zero(w)
            @test typeof(w_makez) === typeof(w)  # correct type
            @test typeof(getx(w_makez)) === T    # correct type
            @test getx(w_makez) == zero(T)       # correct value
            @test getx(w) === x                  # no mutation of original
            @test x == oneunit(T)                # no mutation of original (relevant for BigFloat)
            @testset "doubly included in $(dualwrapper.name)" for
                dualwrapper in filter(w -> (w.N == 2), wrappers)
                w_inner = wrapper.f(x)
                d_outer = dualwrapper.f(w_inner, w_inner)
                d_outer_makez = make_zero(d_outer)
                @test typeof(d_outer_makez) === typeof(d_outer)        # correct type
                @test typeof(getx(d_outer_makez)) === typeof(w_inner)  # correct type
                @test typeof(getx(getx(d_outer_makez))) === T          # correct type
                @test getx(d_outer_makez) === gety(d_outer_makez)      # correct topology
                @test getx(getx(d_outer_makez)) == zero(T)             # correct value
                @test getx(d_outer) === gety(d_outer)                  # no mutation of original
                @test getx(d_outer) === w_inner                        # no mutation of original
                @test getx(w_inner) === x                              # no mutation of original
                @test x == oneunit(T)                                  # no mutation of original (relevant for BigFloat)
                d_inner = dualwrapper.f(x, x)
                w_outer = wrapper.f(d_inner)
                w_outer_makez = make_zero(w_outer)
                @test typeof(w_outer_makez) === typeof(w_outer)               # correct type
                @test typeof(getx(w_outer_makez)) === typeof(d_inner)         # correct type
                @test typeof(getx(getx(w_outer_makez))) === T                 # correct type
                @test getx(getx(w_outer_makez)) == gety(getx(w_outer_makez))  # correct topology
                @test getx(getx(w_outer_makez)) == zero(T)                    # correct value
                @test getx(w_outer) === d_inner                               # no mutation of original
                @test getx(d_inner) === gety(d_inner)                         # no mutation of original
                @test getx(d_inner) === x                                     # no mutation of original
                @test x == oneunit(T)                                         # no mutation of original (relevant for BigFloat)
                if wrapper.mutable && !dualwrapper.mutable
                    # some code paths can only be hit with three layers of wrapping:
                    # mutable(immutable(mutable(scalar)))
                    @testset "all wrapped in $(outerwrapper.name)" for
                        outerwrapper in filter(w -> ((w.N == 1) && w.mutable), wrappers)
                        w_inner = wrapper.f(x)
                        d_middle = dualwrapper.f(w_inner, w_inner)
                        w_outer = outerwrapper.f(d_middle)
                        w_outer_makez = make_zero(w_outer)
                        @test typeof(w_outer_makez) === typeof(w_outer)                 # correct type
                        @test typeof(getx(w_outer_makez)) === typeof(d_middle)          # correct type
                        @test typeof(getx(getx(w_outer_makez))) === typeof(w_inner)     # correct type
                        @test typeof(getx(getx(getx(w_outer_makez)))) === T             # correct type
                        @test getx(getx(w_outer_makez)) === gety(getx(w_outer_makez))   # correct topology
                        @test getx(getx(getx(w_outer_makez))) == zero(T)                # correct value
                        @test getx(w_outer) === d_middle                                # no mutation of original
                        @test getx(d_middle) === gety(d_middle)                         # no mutation of original
                        @test getx(d_middle) === w_inner                                # no mutation of original
                        @test getx(w_inner) === x                                       # no mutation of original
                        @test x == oneunit(T)                                           # no mutation of original (relevant for BigFloat)
                    end
                end
            end
        end
    end
    @testset "inactive" begin
        @testset "in $(wrapper.name)" for wrapper in wrappers
            if wrapper.N == 1
                w = wrapper.f(inactivearr)
                w_makez = make_zero(w)
                if wrapper.typed == true
                    @test w_makez === w               # preserved wrapper identity if guaranteed const
                end
                @test typeof(w_makez) === typeof(w)   # correct type
                @test getx(w_makez) === inactivearr   # preserved identity
                @test inactivearr[1] === inactivetup  # preserved value
                @test getx(w) === inactivearr         # no mutation of original
            else  # wrapper.N == 2
                @testset "multiple references" begin
                    w = wrapper.f(inactivearr, inactivearr)
                    w_makez = make_zero(w)
                    if wrapper.typed == true
                        @test w_makez === w                # preserved wrapper identity if guaranteed const
                    end
                    @test typeof(w_makez) === typeof(w)    # correct type
                    @test getx(w_makez) === gety(w_makez)  # preserved topology
                    @test getx(w_makez) === inactivearr    # preserved identity
                    @test inactivearr[1] === inactivetup   # preserved value
                    @test getx(w) === gety(w)              # no mutation of original
                    @test getx(w) === inactivearr          # no mutation of original
                end
                @testset "alongside active" begin
                    a = [1.0]
                    w = wrapper.f(a, inactivearr)
                    w_makez = make_zero(w)
                    @test typeof(w_makez) === typeof(w)        # correct type
                    @test typeof(getx(w_makez)) === typeof(a)  # correct type
                    @test getx(w_makez) == [0.0]               # correct value
                    @test gety(w_makez) === inactivearr        # preserved inactive identity
                    @test inactivearr[1] === inactivetup       # preserved inactive value
                    @test getx(w) === a                        # no mutation of original
                    @test a[1] === 1.0                         # no mutation of original
                    @test gety(w) === inactivearr              # no mutation of original
                    if wrapper.typed == :partial
                        # above: untyped active   / typed inactive
                        # below: untyped inactive / typed active
                        w = wrapper.f(inactivearr, a)
                        w_makez = make_zero(w)
                        @test typeof(w_makez) === typeof(w)        # correct type
                        @test getx(w_makez) === inactivearr        # preserved inactive identity
                        @test inactivearr[1] === inactivetup       # preserved inactive value
                        @test typeof(gety(w_makez)) === typeof(a)  # correct type
                        @test gety(w_makez) == [0.0]               # correct value
                        @test getx(w) === inactivearr              # no mutation of original
                        @test gety(w) === a                        # no mutation of original
                        @test a[1] === 1.0                         # no mutation of original
                    end
                end
            end
        end
        @testset "copy_if_inactive $value" for (value, args) in [
                ("unspecified", ()),
                ("= false", (Val(false),)),
                ("= true", (Val(true),)),
            ]
            a = [1.0]
            w = Any[a, inactivearr, inactivearr]
            w_makez = make_zero(w, args...)
            @test typeof(w_makez) === typeof(w)                  # correct type
            @test typeof(w_makez[1]) === typeof(a)               # correct type
            @test w_makez[1] == [0.0]                            # correct value
            @test w_makez[2] === w_makez[3]                      # correct topology (topology should propagate even when copy_if_inactive = Val(true))
            @test w[1] === a                                     # no mutation of original
            @test a[1] === 1.0                                   # no mutation of original
            @test w[2] === w[3]                                  # no mutation of original
            @test w[2] === inactivearr                           # no mutation of original
            @test inactivearr[1] === inactivetup                 # no mutation of original
            if args == (Val(true),)
                @test typeof(w_makez[2]) === typeof(inactivearr)  # correct type
                @test w_makez[2] == inactivearr                   # correct value
                @test w_makez[2][1] !== inactivetup               # correct identity
            else
                @test w_makez[2] === inactivearr                  # correct value/type/identity
            end
        end
    end
    @testset "heterogeneous containers" begin
        scalars, scalarsz = oneunit.(scalartypes), zero.(scalartypes)
        wraps, wrapsz = Wrapper.(scalars), Wrapper.(scalarsz)
        mwraps, mwrapsz = MutableWrapper.(scalars), MutableWrapper.(scalarsz)
        items = (inactivetup..., scalars..., wraps..., mwraps...)
        itemsz = (inactivetup..., scalarsz..., wrapsz..., mwrapsz...)
        labels = Symbol.("i" .* string.(1:length(items)))
        @testset "$name" for (name, c, cz) in [
                ("Tuple", Tuple(items), Tuple(itemsz)),
                ("NamedTuple", NamedTuple(labels .=> items), NamedTuple(labels .=> itemsz)),
                ("Array", collect(items), collect(itemsz)),
            ]
            c_makez = make_zero(c)
            @test typeof(c_makez) === typeof(c)                                     # correct type
            @test all(typeof(czj) === typeof(cj) for (czj, cj) in zip(c_makez, c))  # correct type
            @test c_makez == cz                                                     # correct value
            @test all(czj === inj for (czj, inj) in zip(c_makez, inactivetup))      # preserved inactive identities
            @test all(cj === itj for (cj, itj) in zip(c, items))                    # no mutation of original
            @test all(m.x == oneunit(m.x) for m in mwraps)                          # no mutation of original
        end
    end
    @testset "circular references" begin
        @testset "$(wrapper.name)" for wrapper in (
                filter(w -> (w.mutable && (w.typed in (:partial, false))), wrappers)
            )
            a = [1.0]
            if wrapper.N == 1
                w = wrapper.f(nothing)
                setx!(w, (w, a))
            else
                w = wrapper.f(nothing, a)
                setx!(w, w)
            end
            w_makez = @test_noerr make_zero(w)
            if wrapper.N == 1
                xz, yz = getx(w_makez)
                x, y = getx(w)
            else
                xz, yz = getx(w_makez), gety(w_makez)
                x, y = getx(w), gety(w)
            end
            @test typeof(w_makez) === typeof(w)  # correct type
            @test typeof(xz) === typeof(w)       # correct type
            @test typeof(yz) === typeof(a)       # correct type
            @test xz === w_makez                 # correct self-reference
            @test yz == [0.0]                    # correct value
            @test x === w                        # no mutation of original
            @test y === a                        # no mutation of original
            @test a[1] === 1.0                   # no mutation of original
        end
    end
    @testset "bring your own IdDict" begin
        a = [1.0]
        seen = IdDict()
        a_makez = make_zero(typeof(a), seen, a)
        @test typeof(a_makez) === typeof(a)  # correct type
        @test a_makez == [0.0]               # correct value
        @test a[1] === 1.0                   # no mutation of original
        @test haskey(seen, a)                # original added to IdDict
        @test seen[a] === a_makez            # original points to zeroed value
    end
    @testset "custom leaf type" begin
        a = [1.0]
        v = CustomVector(a)
        # include optional arg Val(false) to avoid calling the custom method directly;
        # it should still be invoked
        v_makez = @test_logs (:info, "make_zero(::CustomVector)") make_zero(v, Val(false))
        @test typeof(v_makez) === typeof(v)       # correct type
        @test typeof(v_makez.data) === typeof(a)  # correct type
        @test v_makez == CustomVector([0.0])      # correct value
        @test v.data === a                        # no mutation of original
        @test a[1] === 1.0                        # no mutation of original
    end
    @testset "undefined fields/unassigned elements" begin
        @testset "array w inactive/active/mutable/unassigned" begin
            a = [1.0]
            values = ("a", 1.0, a)
            arr = Vector{Any}(undef, 4)
            arr[1:3] .= values
            arr_makez = make_zero(arr)
            @views begin
                @test typeof(arr_makez) === typeof(arr)                  # correct type
                @test all(typeof.(arr_makez[1:3]) .=== typeof.(values))  # correct type
                @test arr_makez[1:3] == ["a", 0.0, [0.0]]                # correct value
                @test !isassigned(arr_makez, 4)                          # propagated undefined
                @test all(arr[1:3] .=== values)                          # no mutation of original
                @test !isassigned(arr, 4)                                # no mutation of original
                @test a[1] === 1.0                                       # no mutation of original
            end
        end
        @testset "struct w inactive/active/mutable/undefined" begin
            a = [1.0]
            incomplete = Incomplete("a", 1.0, a)
            incomplete_makez = make_zero(incomplete)
            @test typeof(incomplete_makez) === typeof(incomplete)  # correct type
            @test typeof(incomplete_makez.w) === typeof(a)         # correct type
            @test incomplete_makez == Incomplete("a", 0.0, [0.0])  # correct value, propagated undefined
            @test a[1] === 1.0                                     # no mutation of original
        end
        @testset "mutable struct w inactive/const active/active/mutable/undefined" begin
            a = [1.0]
            incomplete = MutableIncomplete("a", #=const=# 1.0, 1.0, a)
            incomplete_makez = make_zero(incomplete)
            @test typeof(incomplete_makez) === typeof(incomplete)              # correct type
            @test typeof(incomplete_makez.w) === typeof(a)                     # correct type
            @test incomplete_makez == MutableIncomplete("a", 0.0, 0.0, [0.0])  # correct value, propagated undefined
            @test incomplete == MutableIncomplete("a", 1.0, 1.0, a)            # no mutation of original
            @test incomplete.w === a                                           # no mutation of original
            @test a[1] === 1.0                                                 # no mutation of original
        end
    end
    @testset "containing IO" begin  # issue #2091
        f = WithIO([1.0, 2.0], stdout)
        df = @test_noerr make_zero(f)
        @test df.v == [0.0, 0.0]
        @test df.callback === f.callback
    end
    @testset "Dict and inactive mutable aliasing" begin
        d = Dict{Any, Any}()
        sizehint!(d, 16)
        d_makez = make_zero(d)
        @test d.slots !== d_makez.slots
        d[1] = 2.0
        @test isempty(d_makez)

        k = [1.0] # mutable key to verify original key is preserved
        d2 = Dict{Any, Any}(k => [3.0, 4.0])
        d2_makez = make_zero(d2)
        @test d2.slots !== d2_makez.slots
        @test d2_makez[k] == [0.0, 0.0]
        @test d2_makez[k] !== d2[k]
        @test first(keys(d2_makez)) === k
    end
    @testset "@atomic fields" begin
        a = AtomicAccumulator(3.0, 7, [1.0, 2.0])
        a_makez = make_zero(a)
        @test a_makez !== a
        @test (@atomic a_makez.x) === 0.0
        @test (@atomic a_makez.n) === 7
        @test a_makez.v == [0.0, 0.0]
        @test (@atomic a.x) === 3.0  # no mutation of original
        @test a.v == [1.0, 2.0]      # no mutation of original
        c = Channel{Float64}(2)
        put!(c, 1.5)
        @test make_zero(c).data == [0.0]
        @test take!(c) === 1.5
    end
    @testset "locks, tasks and bindings" begin
        d = LockedData(ReentrantLock(), [1.0, 2.0])
        d_makez = make_zero(d)
        @test d_makez.lock !== d.lock
        @test !islocked(d_makez.lock)
        @test d_makez.data == [0.0, 0.0]
        # The owner of a held lock is shared, not copied: a copied `Task` crashes the GC.
        with_lock_held_elsewhere(d.lock) do holder
            d_makez = make_zero(d)
            @test (@atomic d_makez.lock.locked_by) === holder
            GC.gc()
        end
        @test !islocked(d.lock)
        t = @task nothing
        @test make_zero(t) === t
        @test make_zero(t, Val(true)) === t
        @test make_zero((t, [1.0]))[1] === t
        tasks = [make_zero(t) for _ in 1:200]
        GC.gc(true)
        @test all(z -> z === t, tasks)
        cond = Threads.Condition()
        @test make_zero(cond).lock !== cond.lock
        g = GlobalRef(Base, :sin)
        @test make_zero(g) === g
        @test make_zero(g).binding === g.binding
        ex = Expr(:call, g, 1.5)
        ex_makez = make_zero(ex)
        @test ex_makez.args[1] === g
        @test ex_makez.args[2] === 0.0
        @test ex.args[2] === 1.5  # no mutation of original
    end
    return nothing
end

function test_make_zero!(make_zero! = Enzyme.make_zero!)
    @testset "nested types" begin
        @testset "$T in $(wrapper.name)" for
            T in scalartypes, wrapper in filter(w -> (w.N == 1), wrappers)
            x = oneunit(T)
            if wrapper.mutable
                w = wrapper.f(x)
                make_zero!(w)
                @test typeof(getx(w)) === T  # preserved type
                @test getx(w) == zero(T)     # correct value
                @test x == oneunit(T)        # no mutation of scalar (relevant for BigFloat)
            end
            @testset "doubly included in $(dualwrapper.name)" for dualwrapper in (
                    filter(w -> ((w.N == 2) && (w.mutable || wrapper.mutable)), wrappers)
                )
                w_inner = wrapper.f(x)
                d_outer = dualwrapper.f(w_inner, w_inner)
                make_zero!(d_outer)
                @test typeof(getx(d_outer)) === typeof(w_inner)  # preserved type
                @test typeof(getx(getx(d_outer))) === T          # preserved type
                @test getx(getx(d_outer)) == zero(T)             # correct value
                @test getx(d_outer) === gety(d_outer)            # preserved topology
                @test x == oneunit(T)                            # no mutation of scalar (relevant for BigFloat)
                if wrapper.mutable
                    @test getx(d_outer) === w_inner              # preserved identity
                end
                d_inner = dualwrapper.f(x, x)
                w_outer = wrapper.f(d_inner)
                make_zero!(w_outer)
                @test typeof(getx(w_outer)) === typeof(d_inner)    # preserved type
                @test typeof(getx(getx(w_outer))) === T            # preserved type
                @test getx(getx(w_outer)) == zero(T)               # correct value
                @test getx(getx(w_outer)) === gety(getx(w_outer))  # preserved topology
                @test x == oneunit(T)                              # no mutation of scalar (relevant for BigFloat)
                if dualwrapper.mutable
                    @test getx(w_outer) === d_inner                # preserved identity
                end
                if wrapper.mutable && !dualwrapper.mutable
                    # some code paths can only be hit with three layers of wrapping:
                    # mutable(immutable(mutable(scalar)))
                    @assert !dualwrapper.mutable  # sanity check
                    @testset "all wrapped in $(outerwrapper.name)" for
                        outerwrapper in filter(w -> ((w.N == 1) && w.mutable), wrappers)
                        w_inner = wrapper.f(x)
                        d_middle = dualwrapper.f(w_inner, w_inner)
                        w_outer = outerwrapper.f(d_middle)
                        make_zero!(w_outer)
                        @test typeof(getx(w_outer)) === typeof(d_middle)       # preserved type
                        @test typeof(getx(getx(w_outer))) === typeof(w_inner)  # preserved type
                        @test typeof(getx(getx(getx(w_outer)))) === T          # preserved type
                        @test getx(getx(getx(w_outer))) == zero(T)             # correct value
                        @test getx(getx(w_outer)) === gety(getx(w_outer))      # preserved topology
                        @test getx(getx(w_outer)) === w_inner                  # preserved identity
                        @test x == oneunit(T)                                  # no mutation of scalar (relevant for BigFloat)
                    end
                end
            end
        end
    end
    @testset "inactive" begin
        @testset "in $(wrapper.name)" for
            wrapper in filter(w -> (w.mutable || (w.typed == true)), wrappers)
            if wrapper.N == 1
                w = wrapper.f(inactivearr)
                make_zero!(w)
                @test getx(w) === inactivearr         # preserved identity
                @test inactivearr[1] === inactivetup  # preserved value
            else  # wrapper.N == 2
                @testset "multiple references" begin
                    w = wrapper.f(inactivearr, inactivearr)
                    make_zero!(w)
                    @test getx(w) === gety(w)             # preserved topology
                    @test getx(w) === inactivearr         # preserved identity
                    @test inactivearr[1] === inactivetup  # preserved value
                end
                @testset "alongside active" begin
                    a = [1.0]
                    w = wrapper.f(a, inactivearr)
                    make_zero!(w)
                    @test getx(w) === a                   # preserved identity
                    @test a[1] === 0.0                    # correct value
                    @test gety(w) === inactivearr         # preserved inactive identity
                    @test inactivearr[1] === inactivetup  # preserved inactive value
                end
            end
        end
    end
    @testset "heterogeneous containers" begin
        mwraps = MutableWrapper.(oneunit.(scalartypes))
        mwrapsz = MutableWrapper.(zero.(scalartypes))
        items = (inactivetup..., mwraps...)
        itemsz = (inactivetup..., mwrapsz...)
        labels = Symbol.("i" .* string.(1:length(items)))
        @testset "$name" for (name, c, cz) in [
                ("Tuple", Tuple(items), Tuple(itemsz)),
                ("NamedTuple", NamedTuple(labels .=> items), NamedTuple(labels .=> itemsz)),
                ("Array", collect(items), collect(itemsz)),
            ]
            make_zero!(c)
            @test all(cj === itj for (cj, itj) in zip(c, items))  # preserved identities
            @test c == cz                                         # correct value
        end
    end
    @testset "circular references" begin
        @testset "$(wrapper.name)" for wrapper in (
                filter(w -> (w.mutable && (w.typed in (:partial, false))), wrappers)
            )
            a = [1.0]
            if wrapper.N == 1
                w = wrapper.f(nothing)
                setx!(w, (w, a))
            else
                w = wrapper.f(nothing, a)
                setx!(w, w)
            end
            @test_noerr make_zero!(w)
            if wrapper.N == 1
                x, y = getx(w)
            else
                x, y = getx(w), gety(w)
            end
            @test x === w       # preserved self-referential identity
            @test y === a       # preserved identity
            @test a[1] === 0.0  # correct value
        end
    end
    @testset "bring your own IdSet" begin
        a = [1.0]
        seen = Base.IdSet()
        make_zero!(a, seen)
        @test a[1] === 0.0  # correct value
        @test (a in seen)   # object added to IdSet
    end
    @testset "custom leaf type" begin
        a = [1.0]
        v = CustomVector(a)
        # bringing own IdSet to avoid calling the custom method directly;
        # it should still be invoked
        @test_logs (:info, "make_zero!(::CustomVector)") make_zero!(v, Base.IdSet())
        @test v.data === a           # preserved identity
        @test a[1] === 0.0           # correct value
    end
    @testset "undefined fields/unassigned elements" begin
        @testset "array w inactive/active/mutable/unassigned" begin
            a = [1.0]
            values = ("a", 1.0, a)
            arr = Vector{Any}(undef, 4)
            arr[1:3] .= values
            make_zero!(arr)
            @views begin
                @test all(typeof.(arr[1:3]) .=== typeof.(values))  # preserved types
                @test arr[1:3] == ["a", 0.0, [0.0]]                # correct value
                @test arr[3] === a                                 # preserved identity
                @test !isassigned(arr, 4)                          # preserved unassigned
            end
        end
        @testset "struct w inactive/active/mutable/undefined" begin
            a = [1.0]
            incompletearr = [Incomplete("a", 1.0, a)]
            make_zero!(incompletearr)
            @test incompletearr == [Incomplete("a", 0.0, [0.0])]  # correct value, preserved undefined
            @test incompletearr[1].w === a                        # preserved identity
        end
        @testset "mutable struct w inactive/const active/active/mutable/undefined" begin
            a = [1.0]
            incomplete = MutableIncomplete("a", #=const=# 1.0, 1.0, a)
            make_zero!(incomplete)
            @test incomplete == MutableIncomplete("a", 0.0, 0.0, [0.0])  # correct value, preserved undefined
            @test incomplete.w === a                                     # preserved identity
        end
        @testset "Array{Tuple{struct w undefined}} (issue #1935)" begin
            # old implementation triggered #1935
            # new implementation would work regardless due to limited use of justActive
            a = [1.0]
            incomplete = Incomplete("a", 1.0, a)
            incompletetuparr = [(incomplete,)]
            make_zero!(incompletetuparr)
            @test typeof(incompletetuparr[1]) === typeof((incomplete,))  # preserved type
            @test incompletetuparr == [(Incomplete("a", 0.0, [0.0]),)]   # correct value
            @test incompletetuparr[1][1].w === a                         # preserved identity
        end
    end
    if make_zero! == Enzyme.make_zero!
        @testset "active/mixed type error" begin
            @test_throws ArgumentError make_zero!((1.0,))
            @test_throws ArgumentError make_zero!((1.0, [1.0]))
            @test_throws ArgumentError make_zero!((Incomplete("a", 1.0, 1.0im),))  # issue #1935
        end
    end
    @testset "containing IO" begin  # issue #2091
        f = WithIO([1.0, 2.0], stdout)
        fwrapped = [f]
        @test_noerr make_zero!(fwrapped)
        @test fwrapped[1] === f
        @test fwrapped[1].v == [0.0, 0.0]
    end
    @testset "@atomic fields" begin
        a = AtomicAccumulator(3.0, 7, [1.0, 2.0])
        make_zero!(a)
        @test (@atomic a.x) === 0.0
        @test (@atomic a.n) === 7
        @test a.v == [0.0, 0.0]
    end
    @testset "locks, tasks and bindings" begin
        # A held lock's owner keeps its task-local storage: the task is not zeroed.
        d = LockedData(ReentrantLock(), [1.0, 2.0])
        with_lock_held_elsewhere(d.lock) do holder
            dwrapped = [d]
            make_zero!(dwrapped)
            @test dwrapped[1].lock === d.lock
            @test dwrapped[1].data == [0.0, 0.0]
            @test (@atomic d.lock.locked_by) === holder
            @test holder.storage[:make_zero_test] == [1.0]
        end
        t = @task nothing
        @test make_zero!(t) === nothing
        twrapped = Any[t, [1.0]]
        make_zero!(twrapped)
        @test twrapped[1] === t
        @test twrapped[2] == [0.0]
        g = GlobalRef(Base, :sin)
        gwrapped = Any[g, [1.0]]
        make_zero!(gwrapped)
        @test gwrapped[1] === g
        @test gwrapped[2] == [0.0]
    end
    return nothing
end

function test_remake_zero!()
    test_make_zero!(Enzyme.remake_zero!)

    return @testset "Immutable" begin
        x = (0.0, [4.5])
        Enzyme.remake_zero!(x)
        @test x[1] == 0.0
        @test x[2][1] == 0.0

        x = (2.0, [4.5])
        Enzyme.remake_zero!(x)
        @test x[1] == 2.0
        @test x[2][1] == 0.0
    end
end
@testset "make_zero" test_make_zero()
@testset "make_zero!" test_make_zero!()
@testset "remake_zero!" test_remake_zero!()

@testset "make_zero preserves Type{T} fields of named tuples" begin
    for T in (Int, Vector, Union{Int, Float64})
        x = NamedTuple{(:T,), Tuple{Type{T}}}((T,))
        @test @inferred(make_zero(x)) === x
        @test make_zero(x, Val(true)) === x
    end

    v = [1.0]
    x = @NamedTuple{x::Vector{Float64}, T::Type{Int}, alias::Any}((v, Int, v))
    z = @inferred make_zero(x)
    @test typeof(z) === typeof(x)
    @test z.T === Int
    @test z.x == [0.0]
    @test z.x === z.alias && z.x !== v
    @test v == [1.0]
end

# `make_zero(x)` of a tuple, named tuple or `Ref` of floating-point numbers,
# integers, and arrays and `Ref`s of floating-point numbers makes no `seen`
# table; `make_zero!(x)` and `remake_zero!(x)` of one make no `seen` set.
general_make_zero(x) = Enzyme.EnzymeCore.make_zero(Core.Typeof(x), IdDict(), x, Val(false))

# Equal values of equal types, compared field by field (a `RefValue` has no `==`).
function same_structure(a, b)
    typeof(a) === typeof(b) || return false
    a isa Array && return size(a) == size(b) && all(i -> same_structure(a[i], b[i]), eachindex(a))
    a isa Base.RefValue && return same_structure(a[], b[])
    (a isa Number || a isa Nothing || a isa Symbol || a isa String) && return isequal(a, b)
    return all(i -> same_structure(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

# The Arrays and `Ref`s a value holds, at any depth of tuples and named tuples,
# except arrays of integers, which a shadow shares with the primal.
leaves(x::Union{Tuple, NamedTuple}) = mapreduce(leaves, vcat, values(x); init = Any[])
leaves(x::Union{Array, Base.RefValue}) = Any[x]
leaves(::Array{<:Integer}) = Any[]
leaves(x) = Any[]

hand_shadow(p) = (zero(p[1]), Ref(zero(p[2][])), Ref(zero(p[3][])))
allocated_make_zero(x) = @allocated make_zero(x)
allocated_make_zero!(x) = @allocated Enzyme.make_zero!(x)
allocated_remake_zero!(x) = @allocated Enzyme.remake_zero!(x)
allocated_hand_shadow(x) = @allocated hand_shadow(x)
allocated_general_make_zero(x) = @allocated general_make_zero(x)
point_loss(p) = sum(p[1]) * p[2][] + p[3][]

struct VectorAndScalar
    v::Vector{Float64}
    s::Float64
end

square_first(x) = abs2(first(x))
@noinline sum_first(xs) = sum(square_first, xs; init = 0.0)
@inline allocate_empty_tuples(xs) = similar(xs, 0)
empty_or_input(xs, fresh) = sum_first(fresh ? similar(xs, 0) : xs)
filled_or_input(xs, fresh) = sum_first(fresh ? fill((2.0, 3.0), length(xs)) : xs)

function empty_across_safepoint(xs, fresh)
    buf = if fresh
        empty = allocate_empty_tuples(xs)
        GC.safepoint()
        empty
    else
        xs
    end
    return sum_first(buf)
end

struct OffsetScalar
    value::Float64
end

# This scalar represents zero by 1.0. Its array shadow must use its own rule.
Enzyme.EnzymeCore.make_zero(::Type{OffsetScalar}, ::IdDict, ::OffsetScalar, ::Val) = OffsetScalar(1.0)

@testset "Zero shadows for arrays of tuples" begin
    xs = [(2.0, 7.0), (3.0, 8.0)]
    triples = [(2.0, 7.0, 1.0), (3.0, 8.0, 2.0)]
    cases = (
        (empty_or_input, [2.0, 3.0], [4.0, 6.0]),
        (empty_or_input, xs, [(4.0, 0.0), (6.0, 0.0)]),
        (empty_across_safepoint, triples, [(4.0, 0.0, 0.0), (6.0, 0.0, 0.0)]),
        (filled_or_input, xs, [(4.0, 0.0), (6.0, 0.0)]),
    )
    for (f, x, active_gradient) in cases, fresh in (false, true)
        dx = make_zero(x)
        report = Enzyme.derivative_report() do
            autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Const(fresh))
        end
        @test report.value[2] == f(x, fresh)
        @test dx == (fresh ? general_make_zero(x) : active_gradient)
        derivative = only(d for d in report.derivatives if d.func === typeof(f))
        findings = filter(derivative.findings) do finding
            !finding.throw_only && finding.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box)
        end
        @test isempty(findings)
        if f === empty_across_safepoint && fresh
            # Follow the allocation of the shadow through the generated helper
            # to the inlined source of the original empty array.
            @test any(derivative.findings) do finding
                finding.kind === :gc_allocation && !finding.throw_only &&
                    any(s -> s.func === :make_zero, finding.frames) &&
                    any(s -> s.func === :allocate_empty_tuples, finding.frames)
            end
        end
    end

    # Zero the active fields, retaining each element's own inactive fields.
    mixed = [(tag = i, data = (Float32(i), ComplexF64(i, i))) for i in 1:2, j in 1:3]
    shadow = @inferred make_zero(mixed)
    @test shadow !== mixed
    @test shadow == general_make_zero(mixed)
    @test shadow == [(tag = i, data = (0.0f0, 0.0im)) for i in 1:2, j in 1:3]
    @test make_zero(mixed, Val(true)) == shadow
    inactive = [(1, false)]
    @test make_zero(inactive) === inactive
    @test make_zero(inactive, Val(true)) !== inactive
    @test make_zero([(OffsetScalar(7.0), 2.5)]) == [(OffsetScalar(1.0), 0.0)]

    # The array itself may be shared, and so may its elements' references.
    a, b = make_zero((xs, xs))
    @test a === b && a !== xs
    r = Ref(3.0)
    refs = make_zero([(1, r), (2, r)])
    @test refs[1][2] === refs[2][2] && refs[1][2] !== r
    @test refs[1][2][] == 0.0
end

@testset "make_zero of a small point skips the seen table" begin
    v = [1.0, 2.0, 3.0]
    w = [4.0f0]
    r = Ref(0.5)
    c = Ref(1.0 + 2.0im)
    point = (v, Ref(0.5), Ref(0.7))
    flat = [
        point, r, c, (), (1.0,), (v,), (v, w), (v, 2, true, nothing),
        (a = v, b = r, n = 3), ((v, 1.0f0), (x = Ref(2.0f0), y = (c,))),
        (Float16(1), ComplexF32(1, 2), [ComplexF64(1, 2)], zeros(2, 3)),
        ntuple(i -> Ref(Float64(i)), 32),
    ]
    aliased = [(v, v), (r, r), (a = r, b = (r,)), (v, r, w, r, v)]
    general = [
        ([1.0], [[1.0, 2.0]]), ([1.0], VectorAndScalar([2.0], 3.0)),
        ([1.0], [1, 2]), ([1.0], "a"), (Ref{Any}(1.0),), Ref([1.0]),
        ntuple(i -> Ref(Float64(i)), 33), ntuple(Float64, 40),
    ]
    @testset "the same shadow as with a table: $(typeof(x))" for x in vcat(flat, aliased, general)
        z = make_zero(x)
        @test same_structure(z, general_make_zero(x))
        @test all(iszero, Iterators.flatten(l isa Base.RefValue ? (l[],) : l for l in leaves(z)))
        # every array or Ref that can hold derivatives is new
        @test all(l -> all(m -> m !== l, leaves(z)), leaves(x))
    end
    @testset "one object, one shadow" begin
        z = make_zero((v, v))
        @test z[1] === z[2] && z[1] !== v
        z = make_zero((a = r, b = (r,)))
        @test z.a === z.b[1] && z.a !== r
        z = make_zero((v, r, w, r, v))
        @test z[1] === z[5] && z[2] === z[4] && z[1] !== z[3]
        z = make_zero(point)
        @test z[2] !== z[3]
        for k in (32, 33)  # the most the pairwise check takes, and one more (the table)
            z = make_zero(ntuple(Returns(r), k))
            @test all(s -> s === z[1], z) && z[1] !== r
        end
    end
    @testset "inferred" begin
        @test @inferred(make_zero(point)) isa typeof(point)
        @test @inferred(make_zero(r)) isa typeof(r)
        @test @inferred(make_zero((a = v, b = r))) isa NamedTuple{(:a, :b), Tuple{typeof(v), typeof(r)}}
        for x in (point, ([1.0], [[1.0, 2.0]]), (1.0, [1.0], Ref(2.0f0)))
            @test @inferred(Enzyme.EnzymeCore.make_zero(typeof(x), IdDict(), x, Val(false))) isa typeof(x)
        end
        # Each field of a tuple of up to 32 dispatches statically, so a number in a
        # long tuple costs no allocation (a dynamic call returned it boxed).
        long = (ntuple(Float64, 15)..., [[1.0]])
        short = (1.0, [[1.0]])
        allocated_general_make_zero(long); allocated_general_make_zero(short)
        @test allocated_general_make_zero(long) == allocated_general_make_zero(short)
    end
    @testset "a tuple type with an abstract field" begin
        z = Enzyme.EnzymeCore.make_zero(Tuple{Real, Vector{Float64}}, IdDict(), (1.0, [2.0]), Val(false))
        @test z isa Tuple{Float64, Vector{Float64}} && z[1] == 0.0 && z[2] == [0.0]
    end
    @testset "allocations" begin
        allocated_make_zero(point); allocated_hand_shadow(point)
        @test allocated_make_zero(point) == allocated_hand_shadow(point)
        g = hand_shadow(point)
        allocated_make_zero!(g); allocated_remake_zero!(g)
        for zero! in (Enzyme.make_zero!, Enzyme.remake_zero!)
            g[1] .= 1.0; g[2][] = 2.0; g[3][] = 3.0
            zero!(g)
            @test all(iszero, g[1]) && iszero(g[2][]) && iszero(g[3][])
        end
        @test allocated_make_zero!(g) == 0
        @test allocated_remake_zero!(g) == 0
    end
    @testset "in place" begin
        x = (a = [1.0, 2.0], b = (Ref(3.0f0), 4, [ComplexF64(5, 6)]))
        Enzyme.make_zero!(x)
        @test x.a == [0.0, 0.0] && x.b[1][] == 0 && x.b[2] == 4 && x.b[3] == [0.0im]
        # a number in an immutable position cannot be zeroed in place, as before
        @test_throws ArgumentError Enzyme.make_zero!(([1.0], 1.0))
        y = ([1.0], 1.0)
        Enzyme.remake_zero!(y)
        @test y[1] == [0.0] && y[2] == 1.0
    end
    @testset "Enzyme.gradient of a tuple point" begin
        @test same_structure(
            Enzyme.gradient(Reverse, point_loss, point),
            (([0.5, 0.5, 0.5], Ref(6.0), Ref(1.0)),),
        )
    end
end

# Forward-mode differentiability of `jl_field_isdefined_checked`, the bookkeeping
# builtin make_zero emits for the `isdefined(prev, i)` field walk when recursing
# through undef-able / abstract fields. It showed up as `EnzymeNoDerivativeError`
# when nesting forward-over-reverse — see EnzymeAD/Enzyme.jl#3135.
mutable struct MaybeUndefField
    a::Float64
    b::Any
end
function isdefined_field_walk(x)
    m = MaybeUndefField(x, x)
    s = 0.0
    for i in 1:nfields(m)
        if isdefined(m, i)  # runtime index -> jl_field_isdefined_checked
            s += x
        end
    end
    return s
end

@static if VERSION >= v"1.11-"
    struct MemoryRefWrapper{T}
        ref::MemoryRef{T}
        len::Int
    end

    @testset "make_zero of MemoryRef" begin
        v = [1.0, 2.0, 3.0, 4.0]
        for ref in (v.ref, Base.memoryref(v.ref.mem, 3))
            z = make_zero(ref)
            @test z.mem !== ref.mem
            @test all(iszero, z.mem)
            @test Base.memoryrefoffset(z) == Base.memoryrefoffset(ref)
            # the shadow points into the shadow memory, not into the primal data
            @test pointer(z) == pointer(z.mem, Base.memoryrefoffset(ref))
            @test pointer(z) != pointer(ref)
            z[] = 5.0
            @test v == [1.0, 2.0, 3.0, 4.0]
        end

        # inside a struct, with the Memory shared with another field
        w = (MemoryRefWrapper(v.ref, 4), v.ref.mem)
        z = make_zero(w)
        @test z[1].ref.mem === z[2]
        @test pointer(z[1].ref) == pointer(z[2])

        # empty memory (empty `Memory` instances are shared singletons)
        e = Float64[]
        z = make_zero(e.ref)
        @test length(z.mem) == 0
        @test pointer(z) == pointer(z.mem)

        # MemoryRef of a non-isbits element type stores an offset, not a pointer
        a = Any[1.0, [2.0]]
        za = make_zero(Base.memoryref(a.ref.mem, 2))
        @test za.mem !== a.ref.mem
        @test za[] == [0.0]
        @test a[2] == [2.0]
    end
end

# Issue #4244: make_zero of a Core.SimpleVector splatted through reverse mode
svec_hasmethod_pick(f, x) = hasmethod(f, Tuple{Int, Integer}) ? x : 2x
svec_hasmethod_closure(x) = svec_hasmethod_pick(Base.inferencebarrier((i, y) -> x), x)

@testset "make_zero of Core.SimpleVector" begin
    @test make_zero(Core.svec()) === Core.svec()

    z = make_zero(Core.svec(1.0, 2.0))
    @test z isa Core.SimpleVector
    @test length(z) == 2
    @test z == Core.svec(0.0, 0.0)

    a = [1.0, 2.0]
    sv = Core.svec(a, a, 3.0, Int)
    dsv = make_zero(sv)
    @test dsv isa Core.SimpleVector
    @test length(dsv) == 4
    @test dsv[1] == [0.0, 0.0]
    @test dsv[1] === dsv[2]
    @test dsv[1] !== a
    @test dsv[3] === 0.0
    @test dsv[4] === Int
    @test a == [1.0, 2.0]

    ia = [1, 2]
    sv_ia = Core.svec(ia)
    @test make_zero(sv_ia, Val(false))[1] === ia
    dsv_copy = make_zero(sv_ia, Val(true))
    @test dsv_copy[1] !== ia
    @test dsv_copy[1] == ia

    @test Enzyme.autodiff(set_runtime_activity(Reverse), svec_hasmethod_closure, Active, Active(3.0)) == ((1.0,),)
end

@testset "forward inactivity of make_zero shadow-init builtins" begin
    # both fields defined -> s = 2x, derivative 2
    @test Enzyme.autodiff(Forward, isdefined_field_walk, Duplicated(2.0, 1.0)) == (2.0,)
end

# A callable that holds an `Expr` with a `GlobalRef`, as a RuntimeGeneratedFunction
# does. Its shadow, made with `make_zero` by the run-time rule for `invokelatest`,
# shares the global's binding.
struct WithBody
    body::Expr
    w::Vector{Float64}
end
(c::WithBody)(x) = sum(c.w .* x .* x)

@testset "Reverse through invokelatest of a callable holding a GlobalRef" begin
    c = WithBody(Expr(:call, GlobalRef(Base, :sin), 1.5), [3.0, 4.0])
    x = [1.0, 2.0]
    dx = zero(x)
    Enzyme.autodiff(Reverse, y -> Base.invokelatest(c, y), Active, Duplicated(x, dx))
    @test dx == [6.0, 16.0]
end

# Struct types that only a value holds, so that `make_zero` meets them at run time.
module ManyStructs
    using Enzyme
    const N = 40
    for i in 1:N
        @eval struct $(Symbol(:Leaf, i))
            v::Vector{Float64}
            s::Float64
        end
        @eval mutable struct $(Symbol(:Node, i))
            const name::Symbol
            leaf::$(Symbol(:Leaf, i))
            @atomic count::Float64
            next::Any
            unset::Vector{Float64}
            $(Symbol(:Node, i))(leaf, next) = new(:node, leaf, 1.0, next)
        end
    end
    node(i, next) = getfield(ManyStructs, Symbol(:Node, i))(getfield(ManyStructs, Symbol(:Leaf, i))([1.0, 2.0], 3.0), next)
    chain() = foldl((next, i) -> node(i, next), 1:N; init = nothing)

    # A field and an element with a method of its own.
    struct Custom
        x::Float64
    end
    Enzyme.EnzymeCore.make_zero(::Type{Custom}, seen::IdDict, ::Custom, ::Val{C} = Val(false)) where {C} = Custom(-1.0)
    struct Empty end
    struct Holder
        a::Any
        b::Any
        c::Any
    end
end

@testset "struct types met at run time share one compiled make_zero" begin
    first_node = ManyStructs.chain()
    last_node = first_node
    while last_node.next !== nothing
        last_node = last_node.next
    end
    last_node.next = first_node
    for copy_if_inactive in (Val(false), Val(true))
        shadow = make_zero(Any[first_node], copy_if_inactive)[1]
        x, dx = first_node, shadow
        for _ in 1:ManyStructs.N
            @test typeof(dx) === typeof(x) && dx !== x
            @test dx.name === :node && !isdefined(dx, :unset)
            @test dx.leaf.v == [0.0, 0.0] && dx.leaf.s === 0.0 && x.leaf.v == [1.0, 2.0]
            @test (@atomic dx.count) === 0.0 && (@atomic x.count) === 1.0
            x, dx = x.next, dx.next
        end
        @test dx === shadow
    end
    # Without the shared method there is one compiled method for each of the 80 types.
    own = [m.specTypes for g in methods(make_zero) for m in Base.specializations(g) if m isa Core.MethodInstance && occursin("ManyStructs", string(m.specTypes))]
    @test isempty(own)

    # A method for a type still takes over, wherever the value is found.
    inside = ManyStructs.Holder(ManyStructs.Custom(1.0), Any[ManyStructs.Custom(2.0)], (ManyStructs.Custom(3.0), 1.0))
    dinside = make_zero(Any[inside])[1]
    @test dinside.a === ManyStructs.Custom(-1.0) && dinside.b[1] === ManyStructs.Custom(-1.0)
    @test dinside.c === (ManyStructs.Custom(-1.0), 0.0)
    # Values without a derivative are shared, or copied when asked for.
    ints = [1, 2]
    plain = ManyStructs.Holder(ManyStructs.Empty(), ints, Any[:a, true, nothing, 1, "a"])
    dplain = make_zero(Any[plain])[1]
    @test dplain.a === ManyStructs.Empty() && dplain.b === ints
    @test dplain.c == Any[:a, true, nothing, 1, "a"] && dplain.c !== plain.c
    copied = make_zero(Any[plain], Val(true))[1]
    @test copied.b == ints && copied.b !== ints
    # The value has to be of the type.
    @test_throws MethodError make_zero(ManyStructs.Empty, IdDict(), 1)
    @test_throws MethodError make_zero(ManyStructs.Holder, IdDict(), first_node)
end

end  # module MakeZeroTests
