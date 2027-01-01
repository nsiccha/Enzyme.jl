using Enzyme, LinearAlgebra, Test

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
    meta = root.children[fieldoffset(typeof(data), 3)] = IC.BuildReadNode()
    check_inline_read(f, a, root, true)
    check_inline_read(f, b, root, false)
    meta.children[0] = IC.BuildReadNode()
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
end

# What a prepared kernel records about how it was built: many fields, none of them read.
struct BuildStep
    name::Symbol
    op::Any
    inputs::Tuple{Vararg{Symbol}}
    cost::Float64
end

# The plan of a derivative that reads the pointers at these byte offsets of `f.val`.
function offsets_plan(f, args, offsets)
    root = IC.BuildReadNode()
    for offset in offsets
        root.children[offset] = IC.BuildReadNode()
    end
    return root, inline_plan(f, args, root)
end

@testset "Sparse read masks and current scratch storage" begin
    arrays = Tuple([Float64(i)] for i in 1:64)
    f = Const((arrays, Ref{Any}(nothing)))
    slot = Ref([0.0])
    args = (Duplicated(slot, deepcopy(slot)),)
    @test !IC.plain_annotations(f, args)
    @test !IC.inline_planned_disjoint(f, args, nothing)
    ptr = Ptr{Cvoid}(UInt(120))
    for selected in ((), (1, 2), (8, 9, 64), (1, 64), (63, 64), 1:64)
        offsets = [(i - 1) * sizeof(Int) for i in selected]
        _, plan = offsets_plan(f, args, offsets)
        @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
        IC.record_const_read_plan!(ptr, plan)
        for i in eachindex(arrays)
            slot[] = arrays[i]
            expected = !(i in selected)
            @test IC.disjoint_derivative_applies(ptr, f, args) == expected
            @test (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
        end
        slot[] = copy(arrays[64])
        @test IC.disjoint_derivative_applies(ptr, f, args)
        @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    end

    # The plan and a decision to always use the ordinary derivative must
    # remain distinct even at addresses differing only in the top bit.
    other = Ptr{Cvoid}(UInt(ptr) ⊻ (UInt(1) << (8 * sizeof(UInt) - 1)))
    IC.no_disjoint_check!(other)
    snapshot = IC.disjoint_checks()
    IC.record_disjoint_answer!(ptr, false)
    @test snapshot[UInt(ptr)] isa IC.ConstReadPlan
    @test !IC.needs_disjoint_check(ptr)
    @test !IC.disjoint_derivative_applies(ptr, f, args)
    @test IC.disjoint_derivative_applies(other, f, args)
end

@testset "Fields the derivative never reads do not use up the limits" begin
    a, b = [1.0, 2.0], [3.0, 4.0]
    steps = ntuple(i -> BuildStep(:step, b, (:x,), 1.0), 100)
    @test 4 * length(steps) > IC.INLINE_READ_MAX_FIELDS
    for data in ((; a, steps), (; steps, a))
        f = Const(data)
        at = Int(fieldoffset(typeof(data), findfirst(==(:a), keys(data))))
        root, _ = offsets_plan(f, (Duplicated(a, zero(a)),), (at,))
        check_inline_read(f, copy(a), root, true)
        check_inline_read(f, a, root, false)
        # Only the steps lead to `b`.
        check_inline_read(f, b, root, true)
        args = (Duplicated(a, zero(a)),)
        op = Int(fieldoffset(typeof(data), findfirst(==(:steps), keys(data))) + fieldoffset(BuildStep, 2))
        @test offsets_plan(f, args, (at, op))[2].inline_signature === nothing
        _, plan = offsets_plan(f, args, (at,))
        ptr = Ptr{Cvoid}(UInt(104))
        IC.record_const_read_plan!(ptr, plan)
        @test !IC.disjoint_derivative_applies(ptr, f, args)
        @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    end
end

@testset "A read past the listed ranges takes the walk" begin
    a = [1.0]
    arrays = ntuple(i -> [Float64(i)], IC.INLINE_READ_MAX_RANGES + 2)
    f = Const(arrays)
    room = IC.INLINE_READ_MAX_RANGES
    # However many arrays the other arguments hold.
    for buf in (a, ntuple(i -> [Float64(i)], 7))
        args = (Duplicated(buf, deepcopy(buf)),)
        @test length(IC.inline_read_layout(Core.svec(typeof(f), typeof(args[1])), false).consts) == room
        last_listed, _ = offsets_plan(f, args, ((room - 1) * sizeof(Int),))
        check_inline_read(f, buf, last_listed, true)
        alias = buf isa Tuple ? (arrays[room], Base.tail(buf)...) : arrays[room]
        check_inline_read(f, alias, last_listed, false)
        # The next array is not listed, so only the walk sees that the buffer is it.
        args = (Duplicated(alias, deepcopy(alias)),)
        _, plan = offsets_plan(f, args, (room * sizeof(Int),))
        @test plan.inline_signature === nothing
        @test IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT
        alias = buf isa Tuple ? (arrays[room + 1], Base.tail(buf)...) : arrays[room + 1]
        args = (Duplicated(alias, deepcopy(alias)),)
        @test IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_SHARED
    end
    # An argument that must be covered in full is refused past its limit, and each `Const`
    # argument is listed on its own.
    x = [1.0]
    root = IC.BuildReadNode()
    root.children[0] = IC.BuildReadNode()
    many = ntuple(i -> [Float64(i)], IC.INLINE_READ_MAX_FIELDS)
    @test inline_plan(Const((x, :name)), (Duplicated(many, deepcopy(many)),), root).inline_signature === nothing
    steps = ntuple(i -> BuildStep(:step, x, (:x,), 1.0), 100)
    f, second = Const((x, steps)), Const((a, steps))
    nodes = Union{Nothing, IC.ConstReadNode}[IC.compile_read_node(root, Ref(UInt32(0))) for _ in 1:3]
    nodes[2] = nothing
    for (buf, expected) in (([1.0], true), (x, false), (a, false))
        args = (Duplicated(buf, zero(buf)), second)
        plan = IC.ConstReadPlan(nodes, Tuple{typeof(f), typeof(args[1]), typeof(second)})
        @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
        @test IC.inline_planned_disjoint(f, args, plan.read_mask) == expected
        @test (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
    end
end

@testset "Cost of a Const walk over many small arrays" begin
    x = zeros(5)
    args = (Duplicated(x, zero(x)),)
    rows = [zeros(5) for _ in 1:150]
    small = Const(rows)
    few = Const(rows[1:4])
    large = Const([zeros(128) for _ in eachindex(rows)])
    # The only pointer loaded through the outer array is its data pointer,
    # then the elements. The inner arrays hold no references.
    root = IC.BuildReadNode()
    data = IC.BuildReadNode()
    root.children[0] = data
    data.elements = IC.BuildReadNode()
    plan = inline_plan(small, args, root)
    @test plan.follow_mask != 0
    budget = IC.DISJOINT_CHECK_MAX_VISITS
    @test IC.walk_args_disjointness(few, args, budget, plan) == IC.WALK_DISJOINT
    @test IC.walk_args_disjointness(small, args, budget, plan) == IC.WALK_TOO_LARGE
    @test IC.disjoint_walks().consts.visits < budget
    @test IC.const_args_disjoint(small, args)
    @test IC.walk_args_disjointness(small, args, budget) == IC.WALK_TOO_LARGE
    @test IC.walk_args_disjointness(small, args, typemax(Int), plan) == IC.WALK_DISJOINT
    @test IC.walk_args_disjointness(large, args, budget, plan) == IC.WALK_DISJOINT
    # Visit order must not matter when a large buffer follows the small ones.
    saved = rows[end]
    rows[end] = zeros(8192)
    @test IC.walk_args_disjointness(small, args, budget, plan) == IC.WALK_DISJOINT
    rows[end] = saved

    ptr = Ptr{Cvoid}(UInt(120))
    IC.record_const_read_plan!(ptr, plan)
    @test IC.disjoint_derivative_applies(ptr, large, args)
    rows[end] = x
    @test !IC.const_args_disjoint(small, args)
    @test !IC.disjoint_derivative_applies(ptr, small, args)
    @test IC.needs_disjoint_check(ptr)
    rows[end] = saved
    @test !IC.disjoint_derivative_applies(ptr, small, args)
    @test !IC.needs_disjoint_check(ptr)
    @test !IC.disjoint_derivative_applies(ptr, few, args)
    @test (@allocated IC.disjoint_derivative_applies(ptr, small, args)) == 0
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

mutable struct ScratchRecord
    tape::Vector{Float64}
    mask::Vector{UInt64}
    keep::Bool
end

mutable struct NestedScratch
    const pair::Tuple{Vector{Float64}, Int}
    inner::ScratchRecord
    NestedScratch(pair) = new(pair)
end

@testset "A scratch record counts with the arrays it holds now" begin
    a, b, m = [1.0], [2.0], UInt64[3]
    record = ScratchRecord([0.0], UInt64[0], true)
    nested = NestedScratch(([0.0], 1))
    f = Const((a, m, b, Ref{Any}(b)))
    root = IC.BuildReadNode()
    root.children[0] = IC.BuildReadNode()
    root.children[sizeof(Int)] = IC.BuildReadNode()
    for buf in ((nothing, nested), (nothing, record))
        args = (Duplicated(buf, deepcopy(buf)),)
        plan = inline_plan(f, args, root)
        @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
        agrees(expected) =
            IC.inline_planned_disjoint(f, args, plan.read_mask) == expected &&
            (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
        # In the first round `nested.inner` is still undefined here.
        @test agrees(true)
        nested.inner = record
        for (tape, mask, expected) in (
                (a, UInt64[0], false), ([0.0], m, false), (b, UInt64[0], true), ([0.0], UInt64[0], true),
            )
            record.tape, record.mask = tape, mask
            @test agrees(expected)
        end
        ptr = Ptr{Cvoid}(UInt(88))
        IC.record_const_read_plan!(ptr, plan)
        @test IC.disjoint_derivative_applies(ptr, f, args)
        @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    end
    # A field whose type does not name the memory it reaches leaves the answer to the walk.
    for buf in (Ref{Any}(b), Ref{Union{Nothing, Vector{Float64}}}(b), Ref(Any[b]), Ref(pointer(b)))
        @test inline_plan(f, (Duplicated(buf, deepcopy(buf)),), root).inline_signature === nothing
    end
end

mutable struct ConstBox{T}
    const value::T
end

# A plan that loads the pointer at offset 0 of `f.val`, a box here, and reads through it what
# `change!` adds to the node of the box.
function boxed_plan(f, args, change!)
    root = IC.BuildReadNode()
    box = root.children[0] = IC.BuildReadNode()
    change!(box)
    return inline_plan(f, args, root)
end

@testset "A Const box counts with its own bytes unless the plan reads a pointer in it" begin
    a = [1.0]
    box = ConstBox((; scale = 2.0, n = 1, data = a))
    f = Const((box, :unread))
    # The array in the box is never read, so it may be the buffer the derivative writes.
    for (buf, expected) in ((copy(a), true), (a, true), (box, false), ((ConstBox(box.value), 1), true))
        args = (Duplicated(buf, deepcopy(buf)),)
        # Loading the integer field is no read of a pointer: the box has no raw pointer field.
        for change! in (identity, node -> push!(node.ptrints, 8), node -> (node.any_ptrint = true))
            plan = boxed_plan(f, args, change!)
            @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
            @test IC.inline_planned_disjoint(f, args, plan.read_mask) == expected
            @test (IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT) == expected
        end
    end
    args = (Duplicated(a, zero(a)),)
    for change! in (
            node -> (node.children[16] = IC.BuildReadNode()),
            node -> (node.elements = IC.BuildReadNode()),
            node -> (node.all = true),
        )
        plan = boxed_plan(f, args, change!)
        @test plan.follow_mask != 0
        @test !IC.followed_apart(f, args, plan.follow_mask)
        @test IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_SHARED
        @test IC.followed_apart(f, (Duplicated(copy(a), zero(a)),), plan.follow_mask)
    end
    # Julia before 1.12 loads a `Ptr` field as an integer. The walk cannot tell what it points at.
    raw = Const((ConstBox(pointer(a)), :unread))
    for change! in (node -> push!(node.ptrints, 0), node -> (node.any_ptrint = true))
        plan = boxed_plan(raw, args, change!)
        @test plan.inline_signature === nothing
        @test IC.walk_args_disjointness(raw, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_SHARED
    end
    # The walk reads these by rules of their own.
    for value in (Any[a], Union{Nothing, Vector{Float64}}[a], [pointer(a)], current_task())
        @test boxed_plan(Const((value, :unread)), args, identity).inline_signature === nothing
    end
end

struct TwoArrays
    a::Vector{Float64}
    b::Matrix{Float64}
    name::Symbol
end
TwoArrays() = TwoArrays([1.0], ones(1, 1), :two)
mutable struct ListHolder
    n::Int
    list::Vector{TwoArrays}
    ListHolder(n) = new(n)
    ListHolder(n, list) = new(n, list)
end
struct Branch
    x::Vector{Float64}
    kids::Vector{Branch}
end
mutable struct Ring
    x::Vector{Float64}
    next::Ring
    Ring(x) = (r = new(x); r.next = r; r)
end

# Whether the check holds, and did so without a walk, which would count its visits anew.
function applies_without_walk(ptr, f, args)
    walks = IC.disjoint_walks()
    walks.others.visits = walks.consts.visits = -1
    return IC.disjoint_derivative_applies(ptr, f, args) && walks.others.visits == walks.consts.visits == -1
end

allocated_by_check(ptr, f, args) = @allocated IC.disjoint_derivative_applies(ptr, f, args)

# A plan that reads all behind the pointer at `offset` of `f.val`, or at an unknown offset.
function reading_plan(f, args, offset)
    root = IC.BuildReadNode()
    node = IC.BuildReadNode()
    node.all = true
    offset === nothing ? (root.elements = node) : (root.children[offset] = node)
    return inline_plan(f, args, root)
end

@testset "Arrays behind other objects are compared without a walk" begin
    a = [1.0]
    pair = TwoArrays()
    apart = (Duplicated((copy(a), Ref([0.0])), (copy(a), Ref([0.0]))),)
    ptr = Ptr{Cvoid}(UInt(136))
    undefined = Vector{Vector{Float64}}(undef, 3)
    undefined[2] = a
    for (value, shared) in (
            ([pair], pair.a), ([TwoArrays(), pair], pair.a), (TwoArrays[], nothing), ([a, a], a), (undefined, a),
            (ListHolder(1), nothing), (ListHolder(1, [pair]), pair.a), ([ListHolder(1, [TwoArrays(), pair])], pair.a),
            ([Branch([0.0], [Branch([1.0], Branch[]), Branch(a, Branch[])])], a), ([view(a, 1:1)], a),
            ([(1, (; name = "a", x = a, r = Ref(1)))], a), ([[[a]]], a),
        )
        # Beside a field that no check can see through, but which the derivative does not read.
        f = Const((a, value, Ref{Any}(a)))
        plan = reading_plan(f, apart, sizeof(Int))
        @test plan.inline_signature === Tuple{typeof(f), typeof(apart)}
        @test plan.follow_mask != 0
        IC.record_const_read_plan!(ptr, plan)
        @test applies_without_walk(ptr, f, apart)
        allocated_by_check(ptr, f, apart)
        @test allocated_by_check(ptr, f, apart) == 0
        @test IC.walk_args_disjointness(f, apart, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_DISJOINT
        shared === nothing && continue
        for buf in ((shared, Ref([0.0])), ([0.0], Ref(shared)))
            args = (Duplicated(buf, deepcopy(buf)),)
            @test !IC.disjoint_derivative_applies(ptr, f, args)
            @test IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_SHARED
        end
        # The derivative does not read the first field, which holds `a` too.
        shared === a || @test applies_without_walk(ptr, f, (Duplicated((a, Ref([0.0])), (zero(a), Ref([0.0]))),))
    end
    # The objects of the list count as well as what they lead to.
    holder = ListHolder(1, [pair])
    f = Const((a, [holder]))
    args = (Duplicated((holder, 1), (deepcopy(holder), 1)),)
    plan = reading_plan(f, args, sizeof(Int))
    @test !IC.followed_apart(f, args, plan.follow_mask)
    @test IC.walk_args_disjointness(f, args, IC.DISJOINT_CHECK_MAX_VISITS, plan) == IC.WALK_SHARED
    # A read at an offset that only a run knows is one of all that the argument holds.
    list = Const((a, copy(a), [pair]))
    for (buf, expected) in (([0.0], true), (a, false), (pair.a, false))
        args = (Duplicated((buf, Ref([0.0])), deepcopy((buf, Ref([0.0])))),)
        plan = reading_plan(list, args, nothing)
        @test plan.follow_mask != 0
        IC.record_const_read_plan!(ptr, plan)
        @test IC.disjoint_derivative_applies(ptr, list, args) == expected
        expected && @test applies_without_walk(ptr, list, args)
    end
    # These types do not tell what they lead to.
    for value in (Any[a], [(a, pointer(a))], [Ref{Any}(a)], Union{Nothing, Vector{Float64}}[a], [ntuple(Returns(a), 65)])
        @test reading_plan(Const((a, value)), apart, sizeof(Int)).inline_signature === nothing
    end
end

# The numbers of arrays on both sides, around the number of pairs up to which each has code of its own.
@testset "Many written arrays are compared without a walk" begin
    limit = IC.PLAIN_DISJOINT_INLINE_PAIRS
    ptr = Ptr{Cvoid}(UInt(168))
    for (n, m) in ((16, 7), (16, 8), (40, 4), (64, 4))
        arrays = ntuple(i -> [Float64(i), 0.0], n)
        # The last is not read, and the field beside them is one that no check can see through.
        f = Const((arrays, [0.0], Ref{Any}(nothing)))
        slots = ntuple(i -> Ref([0.0]), m)
        x = [1.0]
        args = (Duplicated(slots, deepcopy(slots)), Duplicated(x, zero(x)))
        written = 2m + 1
        @test (n * written > limit) == ((n, m) != (16, 7))
        nodes = Union{Nothing, IC.ConstReadNode}[nothing, nothing, nothing]
        root = IC.BuildReadNode()
        for i in 1:n
            root.children[(i - 1) * sizeof(Int)] = IC.BuildReadNode()
        end
        nodes[1] = IC.compile_read_node(root, Ref(UInt32(0)))
        plan = IC.ConstReadPlan(nodes, Tuple{typeof(f), map(typeof, args)...})
        @test plan.inline_signature === Tuple{typeof(f), typeof(args)}
        IC.record_const_read_plan!(ptr, plan)
        @test applies_without_walk(ptr, f, args)
        allocated_by_check(ptr, f, args)
        @test allocated_by_check(ptr, f, args) == 0
        # Every array the plan reads against every slot, and against the vector that is an argument.
        found = true
        for array in arrays
            for slot in slots
                own = slot[]
                slot[] = array
                found &= !IC.inline_planned_disjoint(f, args, plan.read_mask)
                slot[] = own
            end
            found &= !IC.inline_planned_disjoint(f, (args[1], Duplicated(array, zero(array))), plan.read_mask)
        end
        @test found
        @test applies_without_walk(ptr, f, args)
        for (shared, expected) in (
                (arrays[1], false), (arrays[n], false), (view(arrays[n], 2:2), false), (Float64[], true), (f.val[2], true),
            )
            beside = (args[1], Duplicated(shared, deepcopy(shared)))
            again = IC.ConstReadPlan(nodes, Tuple{typeof(f), map(typeof, beside)...})
            @test IC.inline_planned_disjoint(f, beside, again.read_mask) == expected
            @test (IC.walk_args_disjointness(f, beside, typemax(Int), again) == IC.WALK_DISJOINT) == expected
        end
    end
    # Arrays alone, which need no plan.
    consts, others = ntuple(i -> [Float64(i)], 20), ntuple(i -> [Float64(i)], 20)
    f = Const(consts)
    @test IC.plain_annotations(f, (Duplicated(others, deepcopy(others)),))
    @test IC.const_args_disjoint(f, (Duplicated(others, deepcopy(others)),))
    @test all(1:20) do i
        buf = Base.setindex(others, consts[21 - i], i)
        !IC.const_args_disjoint(f, (Duplicated(buf, deepcopy(buf)),))
    end
    # A list of structs of arrays beside them.
    pair = TwoArrays()
    f = Const((consts, [TwoArrays(), pair], Ref{Any}(nothing)))
    args = (Duplicated((others, Ref([0.0])), deepcopy((others, Ref([0.0])))),)
    plan = reading_plan(f, args, 20 * sizeof(Int))
    @test plan.follow_mask != 0
    IC.record_const_read_plan!(ptr, plan)
    @test applies_without_walk(ptr, f, args)
    allocated_by_check(ptr, f, args)
    @test allocated_by_check(ptr, f, args) == 0
    args[1].val[2][] = pair.a
    @test !IC.disjoint_derivative_applies(ptr, f, args)
end

@testset "The walk decides on long lists" begin
    x = [0.0]
    args = (Duplicated(x, zero(x)),)
    ptr = Ptr{Cvoid}(UInt(152))
    limit = IC.DISJOINT_CHECK_SHORT_WALK
    lists(n) = Const([(zeros(100), zeros(100)) for _ in 1:n])
    few, many = lists((limit - 1) ÷ 2), lists((limit - 1) ÷ 2 + 1)
    root = IC.BuildReadNode()
    root.all = true
    plan = inline_plan(few, args, root)
    IC.record_const_read_plan!(ptr, plan)
    @test applies_without_walk(ptr, few, args)
    @test !IC.followed_apart(many, args, plan.follow_mask)
    @test IC.disjoint_derivative_applies(ptr, many, args)
    @test !IC.disjoint_derivative_applies(ptr, many, (Duplicated(many.val[end][2], zeros(100)),))
    # A cycle and a chain end, whatever their length.
    ring, chain = Const(Ring([1.0])), Ring([1.0])
    for _ in 1:(2 * limit)
        link = Ring([1.0])
        link.next = chain
        chain = link
    end
    plan = inline_plan(ring, args, root)
    for f in (ring, Const(chain))
        @test !IC.followed_apart(f, args, plan.follow_mask)
        @test IC.walk_args_disjointness(f, args, typemax(Int), plan) == IC.WALK_DISJOINT
    end
    if VERSION >= v"1.11"
        # Memory the array has kept for more elements does not count as elements.
        grown = push!(sizehint!(Vector{Float64}[], limit ÷ 2), [1.0])
        f = Const(grown)
        IC.record_const_read_plan!(ptr, inline_plan(f, args, root))
        @test applies_without_walk(ptr, f, args)
    end
end

@testset "Boxes the derivative never reads do not force the walk" begin
    a = [1.0]
    f = Const((a, ntuple(i -> Ref{Any}(i), IC.INLINE_READ_MAX_RANGES)...))
    buf = ntuple(i -> [Float64(i)], 7)
    args = (Duplicated(buf, deepcopy(buf)),)
    root = IC.BuildReadNode()
    root.children[0] = IC.BuildReadNode()
    check_inline_read(f, buf, root, true)
    check_inline_read(f, (a, Base.tail(buf)...), root, false)
    root.children[sizeof(Int)] = IC.BuildReadNode()
    @test inline_plan(f, args, root).inline_signature === nothing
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
    before = keys(IC.disjoint_checks())
    @test inline_gradient!(f, args) == 3.0
    ptr = Ptr{Cvoid}(only(setdiff(keys(IC.disjoint_checks()), before)))
    @test IC.disjoint_check(ptr).inline_signature === Tuple{typeof(f), typeof(args)}
    @test IC.disjoint_derivative_applies(ptr, f, args)
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    alias = (point, Duplicated(c.y, zeros(2)))
    @test !IC.disjoint_derivative_applies(ptr, f, alias)
    @test inline_gradient!(f, alias) == 3.0
    @test c.y[1] == -6.5
    @test IC.disjoint_derivative_applies(ptr, f, args)
end

# The same coefficients in a list, as in a fit that keeps the arrays of a second one.
struct ListedCoefficients
    parts::Vector{InlineCoefficients}
end
(c::ListedCoefficients)(u, buf) = c.parts[1](u, buf)

@testset "Coefficients in an array of structs" begin
    c, other = InlineCoefficients([1.0, 2.0], [5.0, 7.0], Ref(0)), InlineCoefficients([0.0], [0.0], Ref(0))
    f = Const(ListedCoefficients([c, other]))
    point = Duplicated([2.0], [0.0])
    args = (point, Duplicated(zeros(2), zeros(2)))
    before = keys(IC.disjoint_checks())
    @test inline_gradient!(f, args) == 3.0
    ptr = Ptr{Cvoid}(only(setdiff(keys(IC.disjoint_checks()), before)))
    @test IC.disjoint_check(ptr).follow_mask != 0
    @test applies_without_walk(ptr, f, args)
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    for shared in (other.y, c.y)
        alias = (point, Duplicated(shared, zero(shared)))
        @test !IC.disjoint_derivative_applies(ptr, f, alias)
        @test inline_gradient!(f, alias) == 3.0
        @test shared[1] == -6.5
        @test (c.y[1] == -6.5) == (shared === c.y)
    end
    @test applies_without_walk(ptr, f, args)
end

# As above, with the buffer in a scratch record and a coefficient in a box held by `c`.
struct BoxedCoefficients{T}
    x::Vector{Float64}
    y::Vector{Float64}
    box::ConstBox{T}
end

function (c::BoxedCoefficients)(u, slot)
    d = u[1]
    tape = slot.tape
    s = 0.0
    @inbounds for i in eachindex(c.y)
        z = c.y[i] - d - c.x[i]
        s += -c.box.value.scale * z * z
    end
    tape[1] = s
    return tape[1] - 0.5 * d * d
end

function record_gradient!(f, point, slot)
    point.dval[1] = 0.0
    fill!(slot.dval.tape, 0.0)
    autodiff(Reverse, f, Active, point, slot)
    return point.dval[1]
end

@testset "A scratch record and a boxed Const beside arrays the derivative rereads" begin
    c = BoxedCoefficients([1.0, 2.0], [5.0, 7.0], ConstBox((; scale = 0.5, name = :half)))
    f = Const(c)
    point = Duplicated([2.0], [0.0])
    slot = Duplicated(ScratchRecord(zeros(2), UInt64[], true), ScratchRecord(zeros(2), UInt64[], true))
    before = keys(IC.disjoint_checks())
    @test record_gradient!(f, point, slot) == 3.0
    ptr = Ptr{Cvoid}(only(setdiff(keys(IC.disjoint_checks()), before)))
    @test IC.disjoint_check(ptr).inline_signature === Tuple{typeof(f), Tuple{typeof(point), typeof(slot)}}
    @test IC.disjoint_derivative_applies(ptr, f, (point, slot))
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, (point, slot))) == 0
    # The same record, now holding the array the derivative rereads.
    scratch = slot.val.tape
    slot.val.tape = c.y
    @test !IC.disjoint_derivative_applies(ptr, f, (point, slot))
    @test record_gradient!(f, point, slot) == 3.0
    @test c.y[1] == -6.5
    slot.val.tape = scratch
    @test IC.disjoint_derivative_applies(ptr, f, (point, slot))
end

# Products with many constant matrices, each stored in one of several slots that a later step overwrites.
struct ManyMatrices{N}
    matrices::NTuple{N, Matrix{Float64}}
    note::Any
end
@noinline store_product!(y, X, u) = mul!(y, X, u)
@generated function (c::ManyMatrices{N})(u, slots::NTuple{M, Base.RefValue{Vector{Float64}}}) where {N, M}
    steps = (
        quote
            y = slots[$(mod1(k, M))][]
            store_product!(y, c.matrices[$k], u)
            s += y[1]
            y .= u .* s
        end for k in 1:N
    )
    return Expr(:block, :(s = 0.0), steps..., :s)
end

function slots_gradient!(f, u, slots)
    fill!(u.dval, 0.0)
    foreach(slot -> fill!(slot[], 0.0), slots.dval)
    autodiff(Reverse, f, Active, u, slots)
    return copy(u.dval)
end

@testset "A gradient that reads many matrices and writes many vectors" begin
    matrices = ntuple(k -> [0.1k 0.2; 0.3 0.4], 16)
    f = Const(ManyMatrices(matrices, "a note"))
    u = Duplicated([1.0, 2.0], zeros(2))
    buffers = ntuple(_ -> Ref(zeros(2)), 8)
    slots = Duplicated(buffers, deepcopy(buffers))
    # Each product adds its first element, the first row of its matrix times `u`.
    expected = [sum(X -> X[1, 1], matrices), sum(X -> X[1, 2], matrices)]
    before = keys(IC.disjoint_checks())
    @test slots_gradient!(f, u, slots) ≈ expected
    ptr = Ptr{Cvoid}(only(setdiff(keys(IC.disjoint_checks()), before)))
    @test IC.disjoint_check(ptr).inline_signature === Tuple{typeof(f), typeof((u, slots))}
    @test applies_without_walk(ptr, f, (u, slots))
    # The second step writes a slot that holds the first column of the first matrix, which the first step
    # has read by then. The reverse of that step needs the matrix as it was.
    shared = Const(ManyMatrices((copy(matrices[1]), Base.tail(matrices)...), "a note"))
    own = buffers[2][]
    GC.@preserve shared begin
        buffers[2][] = unsafe_wrap(Array, pointer(shared.val.matrices[1]), 2)
        @test !IC.disjoint_derivative_applies(ptr, shared, (u, slots))
        @test slots_gradient!(shared, u, slots) ≈ expected
        @test shared.val.matrices[1] != matrices[1]
        buffers[2][] = own
    end
    @test applies_without_walk(ptr, f, (u, slots))
    @test slots_gradient!(f, u, slots) ≈ expected
end

# As `InlineCoefficients`, beside a record of how the callable was built.
struct BuiltCoefficients{S}
    c::InlineCoefficients
    steps::S
end
(b::BuiltCoefficients)(u, buf) = b.c(u, buf)

@testset "A callable that carries its build record" begin
    c = InlineCoefficients([1.0, 2.0], [5.0, 7.0], Ref(0))
    f = Const(BuiltCoefficients(c, ntuple(i -> BuildStep(:step, c.x, (:x,), 1.0), 100)))
    point = Duplicated([2.0], [0.0])
    args = (point, Duplicated(zeros(2), zeros(2)))
    before = keys(IC.disjoint_checks())
    @test inline_gradient!(f, args) == 3.0
    ptr = Ptr{Cvoid}(only(setdiff(keys(IC.disjoint_checks()), before)))
    @test IC.disjoint_check(ptr).inline_signature === Tuple{typeof(f), typeof(args)}
    @test IC.disjoint_derivative_applies(ptr, f, args)
    @test (@allocated IC.disjoint_derivative_applies(ptr, f, args)) == 0
    alias = (point, Duplicated(c.y, zeros(2)))
    @test !IC.disjoint_derivative_applies(ptr, f, alias)
    @test inline_gradient!(f, alias) == 3.0
    @test c.y[1] == -6.5
end

# The check of the arguments that are not `Const`, before the derivative is compiled, runs once.
mutable struct OnceBox
    x::Any
    y::Vector{Float64}
    OnceBox() = new()
    OnceBox(x) = new(x, [1.0])
end
struct OnceRows{T}
    rows::Vector{T}
end

@testset "The check made once reads types at run time" begin
    shared = [1.0]
    values = Any[
        1.0, :a, "a", nothing, [1.0], [[1.0], [2.0]], Any[1, "a", [1.0]], Ref(1), Ref{Any}([1.0]), (1, [1.0]), (; a = Ref(1)),
        OnceBox(), OnceBox(OnceBox([2.0])), Dict(:a => [1.0]), Vector{Vector{Float64}}(undef, 3), reshape(Any[Ref(i) for i in 1:24], 2, 3, 4),
        Union{Nothing, Vector{Float64}}[nothing, [1.0]], [missing, 1], [(1, C_NULL)], [C_NULL, Ptr{Cvoid}(8)], C_NULL, Ptr{Cvoid}(8),
        view([Ref(1)], 1:1), big(1.0), Task(() -> 1), [shared, shared], 1:3, x -> x, OnceRows([Ref(1.0), Ref(2.0)]),
    ]
    push!(values, foldl((x, _) -> Ref{Any}(x), 1:(IC.DISJOINT_WALK_MAX_DEPTH + 1); init = 1))
    VERSION >= v"1.11" && append!(values, Any[Memory{Float64}(undef, 2), Memory{Any}(undef, 2), Vector{Any}(undef, 2).ref, resize!([[1.0], [2.0]], 1)])
    VERSION >= v"1.11" && append!(values, Any[AtomicMemory{Float64}(undef, 2), AtomicMemory{Any}(undef, 2), Ref{Any}(AtomicMemory{Float64}(undef, 2)), [AtomicMemory{Int}(undef, 1)]])
    for x in values, budget in (1, 3, IC.DISJOINT_CHECK_MAX_VISITS)
        a, b = IC.reset!(IC.DisjointWalk(), nothing, budget), IC.reset!(IC.DisjointWalk(), nothing, budget)
        IC.walk!(a, x)
        IC.count_visits!(b, x)
        @test (a.unknown, a.oversize, a.visits, a.depth) == (b.unknown, b.oversize, b.visits, b.depth)
    end
    f = Const(sum)
    rows = OnceRows([Ref{Any}(1.0) for _ in 1:IC.DISJOINT_CHECK_MAX_VISITS])
    few = OnceRows([Ref{Any}(1.0)])
    @test !IC.first_disjoint_trial!(IC.DisjointTrial(nothing), f, (Duplicated(rows, rows), Const([1.0])))
    @test IC.first_disjoint_trial!(IC.DisjointTrial(nothing), f, (Duplicated(few, few), Const(rows)))
    reached = [mi.specTypes.parameters[3] for m in methods(IC.walk_value!) for mi in Base.specializations(m) if mi isa Core.MethodInstance]
    @test !(typeof(rows) in reached)
end

# An `AtomicMemory` is memory the walk does not read: its elements can carry a lock. The check
# answers that the arguments may share storage, and the call runs the ordinary derivative.
@static if VERSION >= v"1.11"
    struct AtomicHolder
        m::Any
        v::Vector{Float64}
    end

    @noinline function atomic_holder_finish!(z, y)
        s = 0.0
        for i in eachindex(z, y)
            z[i] = 2 * y[i]
            s += z[i] * y[i]
        end
        return s
    end

    atomic_holder_kernel(x, X, y, z) = (mul!(y, X, x.v); atomic_holder_finish!(z, y))

    @testset "A Const argument beside an argument that holds an AtomicMemory" begin
        X = [sin(0.37i + 1.3j) for i in 1:2000, j in 1:20]
        expected = 4 * (X' * (X * ones(20)))
        for (m, dm) in ((Ref(1.0), Ref(0.0)), (AtomicMemory{Float64}(undef, 2), AtomicMemory{Float64}(undef, 2)), (AtomicMemory{Any}(undef, 2), AtomicMemory{Any}(undef, 2)))
            x, dx = AtomicHolder(m, ones(20)), AtomicHolder(dm, zeros(20))
            # Storage of its own, and still not disjoint for the check where it cannot read.
            @test IC.const_args_disjoint(Const(sum), (Duplicated(x, dx), Const(X))) == (m isa Ref)
            y, dy, z, dz = zeros(2000), zeros(2000), zeros(2000), zeros(2000)
            autodiff(Reverse, atomic_holder_kernel, Active, Duplicated(x, dx), Const(X), Duplicated(y, dy), Duplicated(z, dz))
            @test dx.v ≈ expected
        end
    end
end
