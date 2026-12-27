using Enzyme, Test

const OPC = Enzyme.Compiler

@noinline function fill_slot!(slot::Base.RefValue{Vector{Float64}}, x, y)
    z = slot[]
    @inbounds for i in eachindex(z, x, y)
        z[i] = x[i] * y[i]
    end
    return z
end

function slot_total(x, y, slots)
    z = fill_slot!(slots[1], x, y)
    s = 0.0
    @inbounds for v in z
        s += v * v
    end
    return s
end

function slot_gradient(x, dx, y, slots, dslots)
    fill!(dx, 0)
    autodiff(Reverse, slot_total, Active, Duplicated(x, dx), Const(y), Duplicated(slots, dslots))
    return dx
end

@testset "Compare a buffer in a Ref without a general object walk" begin
    x, y = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    dx = zero(x)
    slots, dslots = (Ref(zero(x)),), (Ref(zero(x)),)
    report = Enzyme.derivative_report() do
        slot_gradient(x, dx, y, slots, dslots)
    end
    @test dx == 2 .* x .* y .^ 2
    @test !isempty(report.derivatives)
    for d in report.derivatives
        @test d.findings !== nothing
        for f in d.findings
            f.throw_only && continue
            @test f.callee != "enzyme_overwrites_behind"
            @test f.kind ∉ (:dynamic_dispatch, :enzyme_runtime_fallback)
        end
    end
    @test (@allocated slot_gradient(x, dx, y, slots, dslots)) == 0

    # The same compiled derivative must check the current buffer, even for
    # two different array headers with just part of their data in common.
    slots[1][] = y
    @test_throws OPC.EnzymeRuntimeActivityError slot_gradient(x, dx, y, slots, dslots)
    data = collect(1.0:6.0)
    GC.@preserve data begin
        a = unsafe_wrap(Array, pointer(data), 3)
        slots[1][] = unsafe_wrap(Array, pointer(data, 3), 3)
        @test_throws OPC.EnzymeRuntimeActivityError slot_gradient(x, dx, a, slots, dslots)
        slots[1][] = unsafe_wrap(Array, pointer(data, 4), 3)
        @test slot_gradient(x, dx, a, slots, dslots) == 2 .* x .* a .^ 2
    end
end

mutable struct ArraySlots
    a::Vector{Float64}
    b::Vector{Float64}
end

@testset "Compare only the array fields selected by the plan" begin
    plan = OPC.BuildReadNode()
    b = plan.children[Int(fieldoffset(ArraySlots, 2))] = OPC.BuildReadNode()
    b.used = true
    @test OPC.plain_array_fields(ArraySlots, plan, false, 2) == [2]
    @test OPC.plain_array_fields(ArraySlots, plan, true, 2) === nothing
    data = b.children[0] = OPC.BuildReadNode()
    data.written = true
    @test OPC.plain_array_fields(ArraySlots, plan, true, 2) == [2]
    plan.all = true
    @test OPC.plain_array_fields(ArraySlots, plan, true, 2) == [1, 2]
    @test OPC.plain_array_fields(ArraySlots, plan, true, 1) === nothing
    @test OPC.plain_array_fields(Base.RefValue{Any}, plan, false, 2) === nothing
    @test OPC.plain_array_fields(Base.RefValue{Vector{Vector{Float64}}}, plan, false, 2) === nothing
    @test !OPC.array_field_overlap(Ref{Vector{Float64}}(), Val(1), UInt(0), typemax(UInt))
    @test !OPC.array_field_overlap(Ref(Float64[]), Val(1), UInt(0), typemax(UInt))
end

# After each store, only the readers still to come can lose a derivative.
function interleaved_objects(x, r, w)
    w[1][1][1] = x[1]
    a = w[1][1][1] * r[1][1][1]
    w[2][1][1] = 2 * x[1]
    b = w[2][1][1] * r[2][1][1]
    w[3][1][1] = 3 * x[1]
    c = w[3][1][1] * r[3][1][1]
    return a + b + c
end

function object_gradient(x, dx, r, w, dw)
    dx[1] = 0.0
    autodiff(Reverse, Const(interleaved_objects), Active, Duplicated(x, dx), Const(r), Duplicated(w, dw))
    return dx[1]
end

@testset "Only the pairs with a late read share a check" begin
    x, dx = [2.0], [0.0]
    r = ([[1.0]], [[3.0]], [[5.0]])
    w = ([[0.0]], [[0.0]], [[0.0]])
    dw = make_zero(w)
    @test object_gradient(x, dx, r, w, dw) == 22
    @test (@allocated object_gradient(x, dx, r, w, dw)) == 0
    messages = Dict{Int, String}()
    for i in 1:3, j in 1:3
        # A different outer vector with the same inner array.
        input = Base.setindex(r, [w[j][1]], i)
        if i >= j
            err = try
                object_gradient(x, dx, input, w, dw)
            catch e
                e
            end
            @test err isa OPC.EnzymeRuntimeActivityError
            message = sprint(showerror, err)
            @test occursin(" A store: ", message)
            @test occursin(" The read: ", message)
            @test get!(messages, i, message) == message
        else
            w[j][1][1] = r[i][1][1]
            @test object_gradient(x, dx, input, w, dw) == 22
        end
    end
    @test length(unique(values(messages))) == 3
    @test object_gradient(x, dx, r, w, dw) == 22
end

@testset "A plan missed a write but still describes reads" begin
    root = OPC.BuildReadNode()
    root.used = true
    @test OPC.plan_behind(root, -1, true).all
    @test !OPC.plan_behind(root, -1, false).all
end

@testset "Writer runs, gaps and touching half-open ranges" begin
    readers = [OPC.ArgumentArray(OPC.FROM_CONST, i, -1, Nothing, true, nothing) for i in 1:2]
    writers = [OPC.ArgumentArray(OPC.FROM_DUPLICATED, i, -1, Nothing, true, nothing) for i in 3:7]
    pairs = OPC.LatePair[
        (readers[i], writers[j], OPC.NO_LATE_READS) for (i, j) in ((1, 1), (1, 2), (1, 4), (1, 5), (2, 3))
    ]
    words = OPC.object_pair_words(pairs, readers, writers)
    @test words[6:end] == [1, 2, 4, 5, 3, 3]
    objects = OPC.DisjointCheck.ObjectRanges()
    # Reader 1 overlaps writer 3 (unpaired) and ends where writer 2 starts.
    push!(objects.entries, (10, 20, 2), (4, 8, 3), (10, 5, -1))
    GC.@preserve words begin
        @test OPC.overlapping_reader!(objects, pointer(words), 5) == 0
        push!(objects.entries, (5, 3, -2))
        @test OPC.overlapping_reader!(objects, pointer(words), 5) == 2
        push!(objects.entries, (1, 6, 5))
        @test OPC.overlapping_reader!(objects, pointer(words), 5) == 1
        @test OPC.first_reader(pointer(words), 2, 3) == 2
    end
end
