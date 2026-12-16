using Enzyme, Test

const IC = Enzyme.Compiler

# Give the check a specific set of loads independent of which loads Julia
# retains in the primal. Compare it with the walk over the same read plan.
function inline_plan(f, args, root)
    node = IC.compile_read_node(root, Ref(UInt32(0)))
    nodes = Union{Nothing, IC.ConstReadNode}[node, nothing]
    return IC.ConstReadPlan(nodes, Tuple{typeof(f), typeof(args[1])})
end

function check_inline_read(f, buf, root, expected)
    args = (Duplicated(buf, deepcopy(buf)),)
    plan = inline_plan(f, args, root)
    @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
    @test IC.inline_planned_disjoint(f, args, plan.read_mask) == expected
    return @test (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
end

@testset "Only the ranges selected by this derivative's read plan" begin
    a, b = [1.0, 2.0], [3.0, 4.0]
    data = (; tag = 1, pair = (a, b), meta = Ref{Any}(b))
    f = Const(data)
    root = IC.BuildReadNode()
    offset = fieldoffset(typeof(data), 2) + fieldoffset(typeof(data.pair), 2)
    root.children[offset] = IC.BuildReadNode()
    check_inline_read(f, a, root, true)
    check_inline_read(f, b, root, false)
    check_inline_read(f, view(b, 2:2), root, false)
    @test !IC.inline_planned_disjoint(f, (Duplicated(copy(a), zero(a)),), nothing)
    cell = Ref(1.0)
    scratch = (b, cell)
    whole = IC.BuildReadNode()
    whole.all = true
    check_inline_read(Const(cell), scratch, whole, false)
    check_inline_read(Const(Ref(1.0)), scratch, whole, true)
    GC.@preserve b begin
        tail = unsafe_wrap(Vector{Float64}, pointer(b, 2), 1)
        check_inline_read(f, tail, root, false)
    end
    args = (Duplicated(b, zero(b)),)
    root.children[fieldoffset(typeof(data), 3)] = IC.BuildReadNode()
    @test inline_plan(f, args, root).inline_signature === nothing
    root.all = true
    @test inline_plan(f, args, root).inline_signature === nothing
    root = IC.BuildReadNode()
    root.elements = IC.BuildReadNode()
    @test inline_plan(f, args, root).inline_signature === nothing
    root = IC.BuildReadNode()
    push!(root.ptrints, 0)
    @test inline_plan(Const((pointer(b), a)), args, root).inline_signature === nothing
    @test inline_plan(f, (Duplicated(Ref{Any}(b), Ref{Any}(zero(b))),), root).inline_signature === nothing
    many = ntuple(Returns(a), IC.INLINE_READ_MAX_FIELDS + 1)
    @test inline_plan(Const((many, Ref(0))), args, root).inline_signature === nothing
end

@testset "A scratch slot can acquire or drop an alias between calls" begin
    a, b = [1.0], [2.0]
    slot = Ref{Vector{Float64}}()
    buf = (nothing, slot, nothing)
    args = (Duplicated(buf, deepcopy(buf)),)
    f = Const((a, Ref{Any}(b)))
    root = IC.BuildReadNode()
    root.children[0] = IC.BuildReadNode()
    plan = inline_plan(f, args, root)
    @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
    ptr = Ptr{Cvoid}(UInt(72))
    IC.record_const_read_plan!(ptr, plan)
    @test IC.disjoint_derivative_applies(ptr, f, args)
    for array in (b, a, copy(a))
        slot[] = array
        expected = array !== a
        @test IC.disjoint_derivative_applies(ptr, f, args) == expected
        @test (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
        @test IC.inline_planned_disjoint(Const(a), args, nothing) == expected
    end
    @test !IC.inline_planned_disjoint(Const(slot), args, nothing)
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
end

@testset "An overlap in an unread field still consults the plan" begin
    a, b = [1.0], [2.0]
    f = Const((a, b, Ref(0)))
    root = IC.BuildReadNode()
    root.children[0] = IC.BuildReadNode()
    args = (Duplicated(b, zero(b)),)
    @test IC.inline_planned_disjoint(f, (Duplicated(copy(b), zero(b)),), nothing)
    @test !IC.inline_planned_disjoint(f, args, nothing)
    ptr = Ptr{Cvoid}(UInt(56))
    IC.record_const_read_plan!(ptr, inline_plan(f, args, root))
    @test IC.disjoint_derivative_applies(ptr, f, args)
    @test !IC.disjoint_derivative_applies(ptr, f, (Duplicated(a, zero(a)),))
end

# End-to-end: a later write can overwrite a coefficient the reverse loop needs.
struct InlineCoefficients
    x::Vector{Float64}
    y::Vector{Float64}
    metadata::Base.RefValue{Int}
end

function (c::InlineCoefficients)(u, buf)
    d = u[1]
    s = 0.0
    @inbounds for i in eachindex(c.y)
        z = c.y[i] - d - c.x[i]
        s += -0.5 * z * z
    end
    buf[1] = s
    return buf[1] - 0.5 * d * d
end

function inline_gradient!(f, args)
    args[1].dval[1] = 0.0
    fill!(args[2].dval, 0.0)
    autodiff(Reverse, f, Active, args...)
    return args[1].dval[1]
end

@testset "Reuse the same derivative with different buffers" begin
    c = InlineCoefficients([1.0, 2.0], [5.0, 7.0], Ref(0))
    f = Const(c)
    point = Duplicated([2.0], [0.0])
    args = (point, Duplicated(zeros(2), zeros(2)))
    @test !IC.plain_annotations(f, args)
    before = Set(keys(@atomic :acquire IC.CONST_READ_PLANS.plans))
    @test inline_gradient!(f, args) == 3.0
    plans = @atomic :acquire IC.CONST_READ_PLANS.plans
    ptr = only(setdiff(keys(plans), before))
    @test plans[ptr].inline_signature === Tuple{typeof(f), typeof(args)}
    @test IC.disjoint_derivative_applies(ptr, f, args)
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    alias = (point, Duplicated(c.y, zeros(2)))
    @test !IC.disjoint_derivative_applies(ptr, f, alias)
    @test inline_gradient!(f, alias) == 3.0
    @test c.y[1] == -6.5
    @test IC.disjoint_derivative_applies(ptr, f, args)
end
