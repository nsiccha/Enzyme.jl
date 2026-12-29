using Enzyme, Test

# LLVM keeps the arrays of `SamLink` on the stack, where they have no owner. After the `if`, it merges the
# address of `l.h.w` from both paths. Enzyme split such an address into the owner, `null`, and an offset
# that is right for the primal only, so the contribution of `l.h.w[1]` was lost on Julia 1.12.
struct SamHolder
    w::Vector{Float64}
    a::Float64
end
mutable struct SamObject
    w::Vector{Float64}
    a::Float64
end
mutable struct SamLink
    h::SamHolder
    any::Any
end
mutable struct SamTwo
    a::Vector{Float64}
    d::Dict{Int, Vector{Float64}}
end

@noinline function sam_unread(x, s, h, o, vv, q)
    l = SamLink(SamHolder([3x, 0.2], x), [5x, 0.2])
    s += (l.any::Vector{Float64})[1]
    isempty(vv) || (vv[1] = [7x, x])
    return s + l.h.w[1] + (l.any::Vector{Float64})[1] * 0 + h.w[1] * 0 + o.w[1] * 0 + q.a[1] + q.d[1][2]
end
@noinline function sam_read_twice(x, s, h, o, vv, q)
    l = SamLink(SamHolder([3x, 0.2], x), [5x, 0.2])
    s += (l.any::Vector{Float64})[1]
    isempty(vv) || (vv[1] = [7x, x])
    return s + l.h.w[1] + (l.any::Vector{Float64})[1] + h.w[1] * 0 + o.w[1] * 0 + q.a[1] + q.d[1][2]
end
@noinline function sam_all(x, s, h, o, vv, q)
    l = SamLink(SamHolder([3x, 0.2], x), [5x, 0.2])
    s += (l.any::Vector{Float64})[1]
    isempty(vv) || (vv[1] = [7x, x])
    return s + l.h.w[1] + (l.any::Vector{Float64})[1] * 0 + h.w[1] + o.w[1] + q.a[1] + q.d[1][2]
end

function sam_call(g::G, x, h) where {G}
    u = [11x, 13x]
    q = SamTwo(u, Dict(1 => u, 2 => [x, 0.7]))
    return g(x, 23x, h, SamObject([17x, 0.8], 1.1), [[19x, 0.6], [x, 1.2]], q)
end

@testset "the address of a stack array after a branch: $g" for (g, slope, dw) in (
        (sam_unread, 55.0, 0.0), (sam_read_twice, 60.0, 0.0), (sam_all, 72.0, 1.0),
    )
    h = SamHolder([1.7, 0.4], 1.3)
    dh = SamHolder([0.0, 0.0], 0.0)
    (_, dx, _), value = autodiff(ReverseWithPrimal, sam_call, Active, Const(g), Active(0.7), Duplicated(h, dh))
    @test value ≈ sam_call(g, 0.7, h)
    @test dx ≈ slope
    @test dh.w == [dw, 0.0]
    @test autodiff(Forward, sam_call, Const(g), Duplicated(0.7, 1.0), Const(h))[1] ≈ slope
end

# One path reads an array without an owner, the other an argument, or LLVM chose one of two such addresses with a
# `select` before the merge.
mutable struct SamBuffer
    d::NTuple{2, Float64}
end
sam_put!(m::SamBuffer, v) = GC.@preserve m unsafe_store!(Ptr{Float64}(pointer_from_objref(m)), v, 1)
sam_take(m::SamBuffer) = GC.@preserve m unsafe_load(Ptr{Float64}(pointer_from_objref(m)), 1)
mutable struct SamPair{T}
    a::T
    b::T
end
sam_buffer(x) = SamBuffer((x, x))

# Reading the fields in the loop keeps the objects on the heap until LLVM runs.
function sam_with_argument(x, w, c)
    a = [3x, 0.2]
    r = SamPair(SamPair(sam_buffer(x), sam_buffer(x)), SamPair(sam_buffer(x), sam_buffer(x)))
    t = 0.0
    for i in 1:2
        t += sam_take(getfield(getfield(r, i), i))
    end
    if c > 1
        w[1] = x * w[2]
        s = a[1]
        sam_put!(r.a.a, 2x)
    else
        w[2] = x * x
        s = w[1]
        sam_put!(r.a.a, 3x)
    end
    return s * w[1] + w[2] * sam_take(r.a.a) + t
end

sam_keep(x) = Core.compilerbarrier(:const, x)
function sam_with_select(x, w, c)
    @inbounds begin
        a = [3x, 0.2]
        b = [x, 5x]
        r = sam_keep(SamPair(sam_keep(sam_buffer(x)), sam_buffer(x)))
        s = 0.0
        w[1] += x
        if c > 1
            p = a[1]
            sam_put!(r.a, 2x)
        else
            p = b[2]
            sam_put!(r.a, 4x)
        end
        for i in 1:20
            w[1] += p * x
            s += p * i
            if i % 3 == c
                w[2] += p
                p = a[(i & 1) + 1]
                sam_put!(r.a, 2x)
            else
                w[2] *= 0.5
                p = b[(i & 1) + 1]
                sam_put!(r.a, 3x)
            end
        end
        return s * w[1] + w[2] * sam_take(r.a)
    end
end

# Julia declares that the owner of an address is never null. LLVM then deleted the branch that takes the array without an
# owner: a wrong value and gradient without an error.
mutable struct SamInner
    m::SamBuffer
end
mutable struct SamOuter
    r::SamInner
end
@noinline sam_heap(x) = [x, 2x]
function sam_with_heap(x, w, c)
    @inbounds begin
        a = [3x, 0.2x]
        b = sam_heap(x)
        r = sam_keep(SamOuter(sam_keep(SamInner(sam_keep(sam_buffer(x))))))
        s = 0.0
        p = a[1]
        for i in 1:5
            w[1] += p * x
            s += p * p * i
            if i % 3 == c
                w[2] += p
                p = a[(i & 1) + 1]
                sam_put!(r.r.m, 2x)
            else
                w[2] *= 0.5
                p = b[(i & 1) + 1]
                sam_put!(r.r.m, 3x)
            end
        end
        return s * w[1] + w[2] * sam_take(r.r.m)
    end
end

@testset "a stack array beside another address: $f, $c, runtime activity: $active" for
    f in (sam_with_argument, sam_with_select, sam_with_heap), c in 1:3, active in (false, true)
    mode(m) = active ? set_runtime_activity(m) : m
    start() = [1.7, 0.4]
    h = 1.0e-5
    slope = (f(0.7 + h, start(), c) - f(0.7 - h, start(), c)) / 2h
    w, after = start(), start()
    expected = f(0.7, after, c)
    (dx, _, _), value = autodiff(mode(ReverseWithPrimal), f, Active, Active(0.7), Duplicated(w, [0.0, 0.0]), Const(c))
    @test value ≈ expected
    @test w ≈ after
    @test dx ≈ slope rtol = 1.0e-6
    w = start()
    @test autodiff(mode(Forward), f, Duplicated(0.7, 1.0), Duplicated(w, [0.0, 0.0]), Const(c))[1] ≈ slope rtol = 1.0e-6
    @test w ≈ after
end

# The owner of an address can itself be a merge with null. Such an address must be split too: Enzyme otherwise replaced
# the block by an error, also for the paths that have an owner. I know no Julia program for which LLVM writes this.
if VERSION >= v"1.12"
    @testset "an owner that is a merge with null: $owner" for owner in (
            "select i1 %c, ptr addrspace(10) null, ptr addrspace(10) %m",
            "freeze ptr addrspace(10) %n",
        )
        ir = """
        declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr)
        define double @f(i1 %b, i1 %c, ptr addrspace(10) %m, ptr %d, ptr %e) {
        top:
          %n = select i1 %c, ptr addrspace(10) null, ptr addrspace(10) %m
          %o = $owner
          br i1 %b, label %x, label %y
        x:
          %g = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %o, ptr %d)
          br label %z
        y:
          %h = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %e)
          br label %z
        z:
          %p = phi ptr addrspace(13) [ %g, %x ], [ %h, %y ]
          %v = load double, ptr addrspace(13) %p
          ret double %v
        }"""
        Enzyme.LLVM.Context() do ctx
            mod = parse(Enzyme.LLVM.Module, ir)
            Enzyme.Compiler.nodecayed_phis!(mod)
            result = string(Enzyme.LLVM.functions(mod)["f"])
            @test occursin(r"phi ptr addrspace\(10\) \[ %o, %x \], \[ %m, %y \]", result)
            @test occursin(r"phi ptr \[ %d, %x \], \[ %e, %y \]", result)
            @test !occursin("unreachable", result)
        end
    end
end
