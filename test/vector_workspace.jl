using Enzyme, Test

mutable struct Workspace
    buffer::Vector{Float64}
end
contents(v::Vector) = v
contents(w::Workspace) = w.buffer

function use_buffer!(w, x, ::Val{op}) where {op}
    v = contents(w)
    if op === :append
        empty!(v)
        append!(v, x)
    elseif op === :push
        empty!(v)
        for xi in x
            push!(v, xi)
        end
    else
        if op === :resize || length(v) < length(x)
            resize!(v, length(x))
        end
        for i in eachindex(x)
            v[i] = x[i]
        end
    end
    return sum(abs2, v)
end

function check_workspace(op, wrap, batch)
    w, dw, other = wrap(Float64[]), wrap(Float64[]), wrap(Float64[])
    sizes = op === :guarded ? (3, 3, 3, 4, 50, 1000, 1000) : (3, 3, 4, 17, 5, 21, 1000, 1000)
    for n in sizes
        x = collect(1.0:n) ./ n
        dx, dx2 = zero(x), zero(x)
        initial = length(contents(w))
        # Never try a second call with a short shadow. A write through an
        # address recomputed from its header could go past the allocation.
        @assert length(contents(dw)) >= initial
        if batch
            @assert length(contents(other)) >= initial
            autodiff(
                Reverse, use_buffer!, Active, BatchDuplicated(w, (dw, other)),
                BatchDuplicated(x, (dx, dx2)), Const(Val(op)),
            )
            @test dx2 ≈ 2 .* x
        else
            autodiff(Reverse, use_buffer!, Active, Duplicated(w, dw), Duplicated(x, dx), Const(Val(op)))
        end
        @test dx ≈ 2 .* x
        @test contents(w) == x
        for lane in (batch ? (dw, other) : (dw,))
            dv = contents(lane)
            @test length(dv) == max(initial, n)
            @test iszero(dv)
            @static if VERSION >= v"1.11-"
                # A subsequent refill can expose the capacity the derivative
                # reserved beyond the end of the vector.
                @test all(iszero, dv.ref.mem)
            end
        end
    end
    return
end

@testset "Repeated use of a growing buffer" begin
    for op in (:resize, :guarded, :push, :append), wrap in (identity, Workspace), batch in (false, true)
        check_workspace(op, wrap, batch)
    end
end

# The splatted call reads and grows the same caller-owned vector.
append_self!(v) = (append!(v, v...); nothing)
function grow_by_splat!(v)
    initial = v[1] * v[2]
    append!(v, v...)
    return initial + sum(abs2, v)
end
function grow_by_call!(v, action)
    initial = v[1] * v[2]
    action[](v)
    return initial + sum(abs2, v)
end
@testset "A callee grows the caller's vector" begin
    for (f, args) in ((grow_by_splat!, ()), (grow_by_call!, (Const(Ref{Any}(append_self!)),)))
        for batched in (false, true)
            v = [0.5, 1.25, 2.0]
            grads = batched ? (zero(v), zero(v)) : (zero(v),)
            av = batched ? BatchDuplicated(v, grads) : Duplicated(v, only(grads))
            autodiff(Reverse, f, Active, av, args...)
            @test v == [0.5, 1.25, 2.0, 0.5, 1.25, 2.0]
            for dv in grads
                @test dv ≈ [3.25, 5.5, 8.0, 0.0, 0.0, 0.0]
            end
        end
    end
end

function fill_child!(b, x, i)
    resize!(b, length(x))
    for j in eachindex(x)
        b[j] = i * x[j]
    end
    return nothing
end
function child!(b, x, i)
    fetch(Threads.@spawn fill_child!(b, x, i))
    return nothing
end
function grow_in_tasks!(buffers, x, ::Val{op}) where {op}
    if op === :threads
        Threads.@threads for i in eachindex(buffers)
            fill_child!(buffers[i], x, i)
        end
    else
        for i in eachindex(buffers)
            b = buffers[i]
            task = if op === :nested
                Threads.@spawn child!(b, x, i)
            else
                Threads.@spawn fill_child!(b, x, i)
            end
            fetch(task)
        end
    end
    s = 0.0
    for b in buffers, v in b
        s += v * v
    end
    return s
end

@testset "Child tasks growing separate buffers" for op in (:threads, :spawn, :nested)
    buffers = [Float64[], Float64[]]
    shadows = [Float64[], Float64[]]
    for n in (3, 3, 7, 5, 50, 1000, 1000)
        x = collect(1.0:n) ./ n
        dx = zero(x)
        initial = length.(buffers)
        @assert all(initial .<= length.(shadows))
        autodiff(Reverse, grow_in_tasks!, Active, Duplicated(buffers, shadows), Duplicated(x, dx), Const(Val(op)))
        @test dx ≈ 10 .* x
        @test all(length.(buffers) .== n)
        @test length.(shadows) == max.(initial, n)
        @test all(iszero, shadows)
    end
end

grow_once!(w, x) = use_buffer!(w, x, Val(:resize))
current_frame() = get(task_local_storage(), Enzyme.Compiler.GROWTH_FRAME_KEY, nothing)

@testset "Split calls need no pending list between passes" begin
    T = Duplicated{Vector{Float64}}
    f = Const(grow_once!)
    fw, rev = autodiff_thunk(ReverseSplitWithPrimal, typeof(f), Active, T, T)
    w = [Duplicated(Float64[], Float64[]) for j in 1:3]
    x = [Duplicated(collect(1.0:j), zeros(j)) for j in 1:3]
    first_tape = first(fw(f, w[1], x[1]))
    fw(f, w[2], x[2])
    last_tape = first(fw(f, w[3], x[3]))
    GC.gc(false)
    @test current_frame() === nothing
    rev(f, w[1], x[1], 2.0, first_tape)
    @test current_frame() === nothing
    @test w[1].dval == zeros(1)
    @test x[1].dval == [4.0]
    @test iszero(x[2].dval) && iszero(x[3].dval)
    rev(f, w[3], x[3], 1.0, last_tape)
    @test current_frame() === nothing
    @test w[3].dval == zeros(3)
    @test x[3].dval == 2 .* x[3].val
end

function maybe_throw!(b, x, flag)
    push!(b, x)
    flag && throw(ArgumentError("after push"))
    return sum(abs2, b)
end

@testset "A nested call restores the outer list, including on an exception" begin
    C = Enzyme.Compiler
    C.begin_growth_frame!()
    original = current_frame()
    a, b = [3.0], [3.0]
    try
        for _ in 1:128
            C.remember_grown_vector!(a, 9)
            C.remember_grown_vector!(b, 2)
        end
        @test original.first.next.next === nothing
        @test_throws ArgumentError autodiff(Reverse, maybe_throw!, Active, Duplicated([0.0], [0.0]), Active(2.0), Const(true))
        @test current_frame() === original
        dw = [0.0]
        g = autodiff(Reverse, maybe_throw!, Active, Duplicated([0.0], dw), Active(2.0), Const(false))
        @test g[1][2] ≈ 4.0
        @test dw == zeros(2)
        @test current_frame() === original
        @test a == b == [3.0]
    finally
        C.finish_growth_frame!()
    end
    @test a == [3.0; zeros(8)]
    @test b == [3.0, 0.0]
    @test current_frame() === nothing
end
