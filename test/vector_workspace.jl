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

# A call can change the length more than once. Only the lengths on entry
# and on return count, not a longer one in between.
function resize_in_steps!(v, lengths, a)
    s = sum(abs2, v)
    for n in lengths
        resize!(v, n)
        for i in 1:n
            v[i] = i * a
        end
        s += sum(abs2, v)
    end
    return s
end

@testset "The shadow is as long as the vector on entry or on return, whichever is longer" begin
    a = 0.25
    for (start, lengths) in (
                (8, Int[]), (8, [5]), (5, [8]), (8, [5, 8]), (5, [8, 5]),
                (5, [40, 5]), (8, [5, 3]), (5, [8, 11]), (1, [20, 5]),
            ), batch in (false, true)
        initial = collect(1.0:start)
        final = isempty(lengths) ? start : last(lengths)
        v = copy(initial)
        lanes = batch ? (zeros(start), zeros(start)) : (zeros(start),)
        av = batch ? BatchDuplicated(v, lanes) : Duplicated(v, only(lanes))
        g = autodiff(Reverse, resize_in_steps!, Active, av, Const(lengths), Active(a))[1][3]
        slope = 2a * sum(n -> sum(abs2, 1:n), lengths; init = 0)
        @test all(≈(slope), g)
        @test length(v) == final
        for dv in lanes
            @test dv == [2 .* initial; zeros(max(final - start, 0))]
        end
    end
end

@static if VERSION < v"1.11-"
    workspace_pair(::Type{Complex{T}}, a, b) where {T} = complex(a, b)
    workspace_pair(::Type{Tuple{T, T}}, a, b) where {T} = (a, b)

    function fill_records!(v::Vector{T}, x) where {T}
        length(v) == 8 || resize!(v, 8)
        s = zero(x[1])
        for i in eachindex(v)
            v[i] = workspace_pair(T, i * x[1], x[1])
            s += abs2(getfield(v[i], 1)) + abs2(getfield(v[i], 2))
        end
        return s
    end

    function grow_records!(v, peak, n)
        a = v[1]
        resize!(v, peak)
        for i in 2:peak
            v[i] = a
        end
        resize!(v, n)
        s = 0.0
        for z in v
            s += getfield(z, 1) + 2 * getfield(z, 2)
        end
        return s
    end

    @testset "Reusing a grown $T buffer on Julia 1.10" for F in (Float16, Float32, Float64), T in (Complex{F}, NTuple{2, F})
        z = workspace_pair(T, zero(F), zero(F))
        mark = workspace_pair(T, F(777), F(777))
        for batch in (false, true)
            # Keep the markers inside reserved storage even if the first
            # call fails to extend a shadow. Never reuse a short shadow.
            v = fill(z, 5)
            da = resize!(fill(mark, 64), 5)
            db = resize!(fill(mark, 64), 5)
            lanes = batch ? (da, db) : (da,)
            x = F[0.25]
            for _ in 1:2
                for dv in lanes
                    @assert length(dv) == length(v)
                    fill!(dv, z)
                end
                dx, dx2 = zero(x), zero(x)
                if batch
                    autodiff(Reverse, fill_records!, Active, BatchDuplicated(v, lanes), BatchDuplicated(x, (dx, dx2)))
                    @test dx2 == F[106]
                else
                    autodiff(Reverse, fill_records!, Active, Duplicated(v, da), Duplicated(x, dx))
                end
                # 2x * sum(i^2 + 1 for i in 1:8) at x = 1/4.
                @test dx == F[106]
                for dv in lanes
                    @test dv == fill(z, 8)
                end
            end
            for dv in lanes
                # The eight live entries fit in the reserved capacity above.
                @test resize!(dv, 64)[9:64] == fill(mark, 56)
            end

            # Grow beyond the original allocation and then shrink. Only
            # the input and final lengths matter, never the temporary peak.
            for (initial, n) in ((1, 5), (8, 5))
                v = fill(mark, initial)
                da, db = fill(z, initial), fill(z, initial)
                if batch
                    autodiff(Reverse, grow_records!, Active, BatchDuplicated(v, (da, db)), Const(20), Const(n))
                else
                    autodiff(Reverse, grow_records!, Active, Duplicated(v, da), Const(20), Const(n))
                end
                expected = fill(z, max(initial, n))
                expected[1] = workspace_pair(T, F(n), F(2n))
                @test da == expected
                batch && @test db == expected
                # If the vector shrank, the next growth starts with an
                # eight-entry shadow for a five-entry vector.
                if initial > n
                    fill!(da, z)
                    fill!(db, z)
                    if batch
                        autodiff(Reverse, grow_records!, Active, BatchDuplicated(v, (da, db)), Const(20), Const(8))
                    else
                        autodiff(Reverse, grow_records!, Active, Duplicated(v, da), Const(20), Const(8))
                    end
                    expected[1] = workspace_pair(T, F(8), F(16))
                    @test da == expected
                    batch && @test db == expected
                end
            end
        end
    end
end

# The return contains both a GC root and inline data. Reverse must
# deliver both through its wrapper while extending the gradient buffer.
function grow_with_record!(b, y, x)
    push!(b, x)
    y[1] = 2 * last(b)
    return (b, x, length(b))
end

@testset "A growing workspace and a return with a GC root" begin
    b, db = Float64[], Float64[]
    y, dy = zeros(1), [3.0]
    grads, result = autodiff(
        ReverseWithPrimal, grow_with_record!, Const, Duplicated(b, db), Duplicated(y, dy), Active(1.25),
    )
    @test result === (b, 1.25, 1)
    @test grads[3] == 6.0
    @test db == [0.0]
    @test iszero(dy)
end

# The second caller can import the first caller's derivative of the
# helper. The imported adjoint still restores the original storage and
# relies on its caller to extend the gradient buffer at the end.
@noinline function fill_shared_buffer!(w, x)
    for xi in x
        push!(w, xi)
    end
    return nothing
end
function shared_buffer_loss(w, x)
    fill_shared_buffer!(w, x)
    return sum(abs2, w)
end
function scaled_shared_buffer_loss(w, x)
    fill_shared_buffer!(w, x)
    return 3 * sum(abs2, w)
end

@testset "Two gradients share a callee that grows the caller's buffer" begin
    x = collect(1.0:11.0)
    for (f, scale) in ((shared_buffer_loss, 1), (scaled_shared_buffer_loss, 3))
        w, dw, dx = Float64[], Float64[], zero(x)
        autodiff(Reverse, f, Active, Duplicated(w, dw), Duplicated(x, dx))
        @test w == x
        @test dw == zero(x)
        @test dx ≈ 2scale .* x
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

# Julia 1.13 no longer accepts a call as a ccall library expression.
module WorkspaceLibrary
    const calls = Ref(0)
    function name()
        calls[] += 1
        return Base.libm_name
    end
end
@static if VERSION < v"1.13-"
    store_cosine!(b, a) = (push!(b, a); nothing)
    function computed_library_loss(b, x, action)
        a = ccall((:cos, WorkspaceLibrary.name()), Float64, (Float64,), x)
        action[](b, a)
        return last(b)^2
    end

    @testset "A computed library and a dynamic callee that grows the buffer" begin
        b, db = Float64[], Float64[]
        action = Const(Ref{Any}(store_cosine!))
        for x in (0.25, 0.75)
            @assert length(b) == length(db)
            dx = autodiff(Reverse, computed_library_loss, Active, Duplicated(b, db), Active(x), action)[1][2]
            @test dx ≈ -2 * cos(x) * sin(x)
            @test last(b) ≈ cos(x)
            @test db == zero(b)
            @test WorkspaceLibrary.calls[] == 1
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

# The parent still has writes to undo on the old storage after the
# child's adjoint has finished. Growing the shadow in the child can
# discard those writes or make the parent use a stale pointer.
function add_entries!(b, x)
    for j in eachindex(x)
        push!(b, b[1] * x[j] + b[end])
    end
    return nothing
end
function nested_entries!(b, x)
    wait(Threads.@spawn add_entries!(b, x))
    return nothing
end
function grow_in_rounds(x, ::Val{nested}) where {nested}
    b = Float64[]
    push!(b, 2x[1])
    for r in eachindex(x)
        push!(b, x[r] * b[end])
        if nested
            wait(Threads.@spawn nested_entries!(b, x))
        else
            wait(Threads.@spawn add_entries!(b, x))
        end
        b[1] += x[r] * b[2]
    end
    return sum(abs2, b)
end

function finish_buffer!(b, x)
    for j in eachindex(x)
        push!(b, b[1] * x[j] + b[2])
    end
    return nothing
end
function grow_in_parallel!(buffers, x, ::Val{threaded}) where {threaded}
    for i in eachindex(buffers)
        b = buffers[i]
        empty!(b)
        push!(b, i * x[1])
        push!(b, x[2] * b[1])
    end
    if threaded
        Threads.@threads for i in eachindex(buffers)
            finish_buffer!(buffers[i], x)
        end
    else
        first, second = buffers
        a = Threads.@spawn finish_buffer!(first, x)
        btask = Threads.@spawn finish_buffer!(second, x)
        wait(a)
        wait(btask)
    end
    s = 0.0
    for b in buffers, v in b
        s += v * v
    end
    return s
end

function workspace_fd(f, x)
    h = 1.0e-6
    g = similar(x)
    for i in eachindex(x)
        a, b = copy(x), copy(x)
        a[i] += h
        b[i] -= h
        g[i] = (f(a) - f(b)) / (2h)
    end
    return g
end

@testset "The parent and its tasks grow the same vectors" begin
    x = [0.5, 1.25, 0.8]
    for nested in (false, true)
        want = workspace_fd(v -> grow_in_rounds(v, Val(nested)), x)
        for batched in (false, true)
            grads = batched ? (zero(x), zero(x)) : (zero(x),)
            ax = batched ? BatchDuplicated(x, grads) : Duplicated(x, only(grads))
            autodiff(Reverse, grow_in_rounds, Active, ax, Const(Val(nested)))
            for dx in grads
                @test dx ≈ want rtol = 1.0e-6
            end
        end
    end
    for threaded in (false, true)
        want = workspace_fd(v -> grow_in_parallel!([Float64[], Float64[]], v, Val(threaded)), x)
        for batched in (false, true)
            buffers = [Float64[], Float64[]]
            shadows = batched ? (zero.(buffers), zero.(buffers)) : (zero.(buffers),)
            ab = batched ? BatchDuplicated(buffers, shadows) : Duplicated(buffers, only(shadows))
            for _ in 1:5
                @assert all(length.(lane) == length.(buffers) for lane in shadows)
                grads = batched ? (zero(x), zero(x)) : (zero(x),)
                ax = batched ? BatchDuplicated(x, grads) : Duplicated(x, only(grads))
                autodiff(Reverse, grow_in_parallel!, Active, ab, ax, Const(Val(threaded)))
                @test length.(buffers) == [5, 5]
                for (dx, lane) in zip(grads, shadows)
                    @test dx ≈ want rtol = 1.0e-6
                    @test length.(lane) == [5, 5]
                    @test all(iszero, lane)
                end
            end
        end
    end
end

grow_once!(w, x) = use_buffer!(w, x, Val(:resize))
current_frame() = get(task_local_storage(), Enzyme.Compiler.GROWTH_FRAME_KEY, nothing)

workspace_sum_squares(x) = sum(abs2, x)

@testset "Growth wrappers keep the adjoint's signature" begin
    C = Enzyme.Compiler
    T = Duplicated{Vector{Float64}}
    # A growing buffer needs the guard. A split adjoint that calls out
    # without growing anything only consumes its caller's marker.
    for (f, args) in ((grow_once!, Tuple{T, T}), (workspace_sum_squares, Tuple{T}))
        C.JuliaContext() do ctx
            entry, mod = C.reflect(f, Active, args; mode = Enzyme.API.DEM_ReverseModePrimal, second_stage = false)
            @test length(entry.parameters) > Int(C.has_swiftself(entry))
            mismatches = String[]
            for fn in mod.functions
                isempty(fn.parameters) && continue
                mi = C.function_method_instance(fn)
                mi === nothing && continue
                mi.specTypes in (
                    Tuple{typeof(C.guarded_growth!)}, Tuple{typeof(C.unguarded_growth!)},
                    Tuple{typeof(C.guarded_augmentation!)}, Tuple{typeof(C.unguarded_augmentation!)},
                ) || continue
                length(fn.parameters) == Int(C.has_swiftself(fn)) || push!(mismatches, fn.name)
            end
            @test isempty(mismatches)
        end
    end
end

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
    @test_throws ErrorException C.remember_grown_vector!(Float64[], 1)
    previous = C.begin_growth_frame!()
    a, b = [3.0], [3.0]
    try
        @test current_frame() isa C.GrowthActive
        C.remember_grown_vector!(a, 9)
        @test current_frame().next === current_frame()
        for _ in 1:128
            C.remember_grown_vector!(a, 9)
            C.remember_grown_vector!(b, 2)
        end
        original = current_frame()
        @test original.next !== original
        @test original.next.next === original
        @test_throws ArgumentError autodiff(Reverse, maybe_throw!, Active, Duplicated([0.0], [0.0]), Active(2.0), Const(true))
        @test current_frame() === original
        dw = [0.0]
        g = autodiff(Reverse, maybe_throw!, Active, Duplicated([0.0], dw), Active(2.0), Const(false))
        @test g[1][2] ≈ 4.0
        @test dw == zeros(2)
        @test current_frame() === original
        @test a == b == [3.0]
    finally
        C.finish_growth_frame!(previous)
    end
    @test a == [3.0; zeros(8)]
    @test b == [3.0, 0.0]
    @test current_frame() === nothing
end

# The dynamic call and the task both run an adjoint with no growth of its
# own. A derivative started inside its rule must finish before the rule
# reuses its buffer, even while the parent is still running.
using Enzyme: EnzymeRules
workspace_loss(x) = sum(abs2, x)
function EnzymeRules.augmented_primal(config, ::Const{typeof(workspace_loss)}, ::Type{<:Active}, x::Duplicated)
    primal = EnzymeRules.needs_primal(config) ? workspace_loss(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, copy(x.val))
end
function EnzymeRules.reverse(config, ::Const{typeof(workspace_loss)}, dret::Active, tape, x::Duplicated)
    w, dw, dx = Float64[], Float64[], zero(tape)
    for _ in 1:2
        fill!(dx, 0.0)
        autodiff(Reverse, Const(grow_once!), Active, Duplicated(w, dw), Duplicated(tape, dx))
        @assert length(dw) == length(w) == length(tape)
    end
    x.dval .+= dret.val .* dx
    return (nothing,)
end
@noinline call_loss(x) = workspace_loss(x)
const runtime_loss = Ref{Any}(call_loss)
dynamic_loss(x) = runtime_loss[](x)::Float64
spawned_loss(x) = fetch(Threads.@spawn call_loss(x))::Float64

@testset "Independent derivative inside a rule" for f in (call_loss, dynamic_loss, spawned_loss)
    x = [0.5, 1.25, 2.0]
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    @test dx ≈ 2 .* x
    @test current_frame() === nothing
end

function fill_values!(y, x)
    for xi in x
        push!(y, 2xi)
    end
    return nothing
end
clear_values!(y) = (empty!(y); nothing)
const runtime_clear = Ref{Any}(clear_values!)
const runtime_fill = Ref{Any}(fill_values!)
function in_parts!(y, x, ::Val{op}) where {op}
    if op === :task_clear
        wait(Threads.@spawn clear_values!(y))
    elseif op === :dynamic_clear
        runtime_clear[](y)
    else
        empty!(y)
    end
    if op === :task_fill
        wait(Threads.@spawn fill_values!(y, x))
    elseif op === :dynamic_fill
        runtime_fill[](y, x)
    else
        fill_values!(y, x)
    end
    return nothing
end

@testset "A refill across the caller and its callee" for op in (:dynamic_clear, :dynamic_fill, :task_clear, :task_fill)
    x = [0.5, 1.25, 2.0]
    dx, dy = zero(x), [1.0, 10.0, 100.0]
    autodiff(Reverse, in_parts!, Const, Duplicated(zero(x), dy), Duplicated(x, dx), Const(Val(op)))
    @test dx == [2.0, 20.0, 200.0]
    @test iszero(dy)
    @test current_frame() === nothing
end

@testset "An independent split derivative uses its own seeds" begin
    C = Enzyme.Compiler
    T = Duplicated{Vector{Float64}}
    f = Const(in_parts!)
    op = Const(Val(:direct))
    fw, rev = autodiff_thunk(ReverseSplitNoPrimal, typeof(f), Const, T, T, typeof(op))
    y = Duplicated(zeros(3), zeros(3))
    x = Duplicated([0.5, 1.25, 2.0], zeros(3))
    previous = C.begin_growth_frame!()
    try
        for input in ([1.0, 10.0, 100.0], [7.0, 13.0, 17.0], zeros(3))
            copyto!(y.dval, input)
            fill!(x.dval, 0)
            tape = first(fw(f, y, x, op))
            @test current_frame() isa C.GrowthActive
            rev(f, y, x, op, tape)
            @test x.dval == 2 .* input
            @test iszero(y.dval)
        end
    finally
        C.finish_growth_frame!(previous)
    end
    @test current_frame() === nothing
end

function threaded_refill!(a, b, x, y, ::Val{op}) where {op}
    if op === :nested
        first = Threads.@spawn begin
            wait(
                Threads.@spawn begin
                    empty!(a)
                    nothing
                end
            )
            nothing
        end
        second = Threads.@spawn begin
            empty!(b)
            nothing
        end
        wait(second)
        wait(first)
    elseif op === :threads
        Threads.@threads for i in 1:2
            if i == 1
                empty!(a)
            else
                empty!(b)
            end
        end
    else
        empty!(a)
        empty!(b)
    end
    if op === :fill
        Threads.@threads for i in 1:2
            if i == 1
                fill_values!(a, x)
            else
                fill_values!(b, y)
            end
        end
    else
        fill_values!(a, x)
        fill_values!(b, y)
    end
    return nothing
end
@testset "Concurrent and nested refills" begin
    @test Enzyme.Compiler.guaranteed_const(Union{Nothing, Enzyme.Compiler.OutputSeeds})
    for op in (:threads, :fill, :nested)
        x = [0.5, 1.25, 2.0]
        y = reverse(x)
        sa = [1.0, 10.0, 100.0]
        sb = [7.0, 13.0, 17.0]
        dx, dy = zero(x), zero(y)
        a, b = Duplicated(zero(x), copy(sa)), Duplicated(zero(y), copy(sb))
        autodiff(Reverse, threaded_refill!, Const, a, b, Duplicated(x, dx), Duplicated(y, dy), Const(Val(op)))
        @test (dx, dy) == (2 .* sa, 2 .* sb)
        @test iszero(a.dval) && iszero(b.dval)
        @test current_frame() === nothing
        lanes = (zero(x), zero(x))
        other = (zero(y), zero(y))
        aa = BatchDuplicated(zero(x), (copy(sa), copy(sb)))
        bb = BatchDuplicated(zero(y), (-sb, -sa))
        autodiff(Reverse, threaded_refill!, Const, aa, bb, BatchDuplicated(x, lanes), BatchDuplicated(y, other), Const(Val(op)))
        @test lanes == (2 .* sa, 2 .* sb)
        @test other == (-2 .* sb, -2 .* sa)
        @test all(iszero, aa.dval) && all(iszero, bb.dval)
        @test current_frame() === nothing
    end
end

function many_small_vectors(x)
    s = 0.0
    for v in x
        b = Float64[]
        push!(b, v)
        push!(b, 2v)
        push!(b, b[1] * v)
        s += b[1] * b[2] + b[3]
    end
    return s
end

@testset "Distinct vectors and repeated growth" begin
    C = Enzyme.Compiler
    a = [Float64[] for _ in 1:16000]
    previous = C.begin_growth_frame!()
    try
        for v in a
            C.remember_grown_vector!(v, 3)
            C.remember_grown_vector!(v, 3)
        end
        entry = current_frame()
        for _ in eachindex(a)
            entry = entry.next
        end
        @test entry === current_frame()
        # A child can contribute the same vector again. Its parent still
        # needs the original storage until it finishes its own adjoint.
        C.collect_task_growth!(C.PendingGrowth(first(a), 3))
        @test all(isempty, a)
    finally
        C.finish_growth_frame!(previous)
    end
    @test all(==(zeros(3)), a)
    for n in (100, length(a))
        x = collect(1.0:n)
        dx = zero(x)
        autodiff(Reverse, Const(many_small_vectors), Active, Duplicated(x, dx))
        @test dx == 6 .* x
        @test current_frame() === nothing
    end
end
