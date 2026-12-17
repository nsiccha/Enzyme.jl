using Enzyme, EnzymeCore, LinearAlgebra, SparseArrays, Test
using EnzymeCore.EnzymeRules
import LLVM

@testset "Custom rule reads select field classes by location" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i8*" : "ptr"
        mod = parse(LLVM.Module, "declare void @rule($ptr, $ptr, $ptr)")
        f = mod.functions["rule"]
        a, b, c = f.parameters
        cf = Enzyme.Compiler.ConstantFields(f, Set{LLVM.Value}())
        for field in ((a, 16), (b, 0), (a, 0), (a, 8), (b, 8))
            cf.field_parent[field] = field
        end
        Enzyme.Compiler.constant_field_union!(cf, (a, 16), (b, 0))
        offsets = Enzyme.Compiler.rule_field_offsets(cf)
        regions = Tuple{LLVM.Value, Int, Int}[]
        for reads in (
                (), ((a, 8, 8),), ((c, 0, 8),), ((a, 1, 8),), ((a, 17, 24),),
                ((a, 0, 8), (a, 8, 16)), ((a, 0, 15), (a, 7, 17)),
                ((b, 0, 8),), ((a, 16, 24), (b, 0, 16)),
            )
            append!(empty!(regions), reads)
            # Compare with the original scan, including aliases across roots.
            expected = Set{Enzyme.Compiler.ConstantField}()
            for field in keys(cf.field_parent), (root, lo, hi) in regions
                if field[1] == root && lo <= field[2] < hi
                    push!(expected, Enzyme.Compiler.constant_field_find(cf, field))
                end
            end
            @test Enzyme.Compiler.rule_region_classes(cf, offsets, regions) == expected
        end
    end
end

@testset "Adjacent and overlapping custom rule arguments" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        slot = typed ? "$obj*" : "ptr"
        ty = UInt(pointer_from_objref(Tuple{Vector{Float64}}))
        attrs = "nocapture readonly \"enzymejl_parmtype\"=\"$ty\""
        for width in (8, 16)
            # The first argument reads the constant field. When the second
            # read also spans the active field, both must keep their shadows.
            mod = parse(
                LLVM.Module, """
                declare void @rule($slot $attrs "enzyme_pointee_size"="8",
                                   $slot $attrs "enzyme_pointee_size"="$width") "enzyme_math"="enzyme_custom"
                define void @caller($obj %data, $obj %active) {
                  %a = alloca $obj, i64 2
                  %b = getelementptr $obj, $slot %a, i64 1
                  store $obj %data, $slot %a
                  store $obj %active, $slot %b
                  call void @rule($slot %a, $slot $(width == 8 ? "%b" : "%a"))
                  ret void
                }
                """
            )
            f = mod.functions["caller"]
            acts = Enzyme.API.CDIFFE_TYPE[Enzyme.API.DFT_CONSTANT, Enzyme.API.DFT_DUP_ARG]
            Enzyme.Compiler.mark_constant_fields!(mod, f, acts)
            LLVM.verify(mod)
            call = only(i for i in only(f.blocks).instructions if i isa LLVM.CallInst)
            @test Enzyme.Compiler.constant_rule_argument(call, 1) == (width == 8)
            @test !Enzyme.Compiler.constant_rule_argument(call, 2)
        end
    end
end

# A custom rule that takes an immutable holding arrays, such as Enzyme's own rule for
# `mul!(C, A::SparseMatrixCSC, B)`, receives it by reference. When that immutable sits
# inline in a tuple beside active arrays, as a `Const` matrix does in `(c, A, x)`, the
# rule gets a pointer into the tuple's stack slot. The constant-field proof took that
# call for an escape of the whole slot, so every `Const` array stored into the slot got
# a zero-filled copy (`make_zero`) as its shadow, and the rule received the matrix as
# `Duplicated` and computed a derivative for it that nobody reads: 16 us and 38,656 bytes
# per gradient instead of 1 us and none for a 170 x 295 band matrix (Julia 1.10).
#
# Now the call reads the argument's bytes. When every one of them holds constant data,
# the rule receives the argument as `Const`, as it does when the matrix is passed on its
# own. A field holding active data, or a merge of constant and active data, keeps its
# shadow, and the rule then receives the argument with one.
#
# Julia 1.12+ passes such an argument in two operands, its data and an array of its
# inline roots. Julia 1.13 passes a pointer into the tuple's own roots, which also hold
# the active arrays, where 1.12 passes a copy. There the rule received the matrix as
# `Duplicated` with the matrix's own arrays as its shadow, and wrote the matrix's
# derivative into the `Const` matrix: the gradient came out 26.6 times too large and
# grew with every call (snag julia-1-13-const-b02682c5).

sparse_band(m, n, w) = sparse([k <= d < k + w ? 1.0 : 0.0 for k in 1:m, d in 1:n])
function rule_sq(y)
    s = 0.0
    @inbounds for i in eachindex(y)
        s += y[i]^2
    end
    return s
end

@noinline rule_step_plain!(c, A, x) = (mul!(c, A, x); c)
rule_loss_plain(x, A, c) = rule_sq(rule_step_plain!(c, A, x))
# One tuple holds the buffer, the matrix and the input.
@noinline rule_step_tuple!(args::Tuple) = (mul!(args[1], args[2], args[3]); args[1])
rule_loss_tuple(x, A, c) = rule_sq(rule_step_tuple!((c, A, x)))
# A tuple of buffers and a tuple of operands, splatted through two non-inlined levels.
@noinline rule_apply!(c, A, x) = (mul!(c, A, x); c)
@noinline rule_fill!(caches::Tuple, i, ops::Tuple) = rule_apply!(caches[i], ops...)
rule_loss_split(x, A, c) = rule_sq(rule_fill!((c,), 1, (A, x)))

function sparse_rule_gradient!(dx, dc, loss, x, A, c)
    fill!(dx, 0)
    fill!(dc, 0)
    autodiff(Reverse, loss, Active, Duplicated(x, dx), Const(A), Duplicated(c, dc))
    return dx
end

@testset "Const sparse matrix in a tuple with active arrays reaches mul!'s rule as Const" begin
    A = sparse_band(170, 295, 7)
    A0 = copy(A)
    x = exp.(0.3 .+ 0.2 .* collect(range(0.0, 1.0; length = 295)))
    want = 2 .* (A' * (A * x))
    c = zeros(170)
    dc = zeros(170)
    plain = copy(sparse_rule_gradient!(zero(x), dc, rule_loss_plain, x, A, c))
    @test plain ≈ want rtol = 1.0e-12
    for loss in (rule_loss_tuple, rule_loss_split)
        dx = zero(x)
        @test sparse_rule_gradient!(dx, dc, loss, x, A, c) == plain
        @test A == A0
        # No zero-filled copy of the matrix and no derivative for it: the gradient
        # allocates what the plain call does.
        grad() = sparse_rule_gradient!(dx, dc, loss, x, A, c)
        plain_grad() = sparse_rule_gradient!(dx, dc, rule_loss_plain, x, A, c)
        grad()
        plain_grad()
        @test minimum(_ -> @allocated(grad()), 1:3) <= minimum(_ -> @allocated(plain_grad()), 1:3) + 64
    end

    # Forward mode differentiates `mul!` itself rather than calling the rule; the
    # tuple shapes still give the same derivative.
    seed = [cos(i) for i in eachindex(x)]
    want_fwd = dot(2 .* (A * x), A * seed)
    for loss in (rule_loss_plain, rule_loss_tuple, rule_loss_split)
        @test autodiff(Forward, loss, Duplicated(x, seed), Const(A), Duplicated(c, dc))[1] ≈ want_fwd rtol = 1.0e-12
    end
    @test A == A0
end

# Rebuild an immutable from inputs instead of passing the whole record through.
# In a vararg call the table shares a slot with the active vector. Both passes
# of the rule must agree on which arguments carry derivatives.
struct RuleTable{M}
    coefficients::Vector{Float64}
    index::M
end
const RULE_INDEX = Dict((0.5, 1.0) => 1)
const TABLE_SEEN = Type[]

@noinline table_product(t, x) = t.coefficients[1] * x
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, func::Const{typeof(table_product)}, ::Type{<:Active},
        t::Annotation{<:RuleTable}, x::Active,
    )
    push!(TABLE_SEEN, typeof(t))
    y = EnzymeRules.needs_primal(config) ? func.val(t.val, x.val) : nothing
    return EnzymeRules.AugmentedReturn(y, nothing, t.val.coefficients[1])
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(table_product)}, dy::Active, coefficient,
        t::Annotation{<:RuleTable}, x::Active,
    )
    push!(TABLE_SEEN, typeof(t))
    if t isa Duplicated
        t.dval.coefficients[1] += x.val * dy.val
    end
    return (nothing, coefficient * dy.val)
end

@noinline table_plain(t, x) = table_product(t, x[1])
@noinline table_packed(args::Vararg{Any, N}) where {N} = table_product(args[1], args[2][1])
function table_loss(x, data, step)
    index = data.index === nothing ? RULE_INDEX : data.index
    return step(RuleTable(data.coefficients, index), x)
end
table_pick(x, pick, v, w) = table_packed(RuleTable(pick ? v : w, RULE_INDEX), x)

@testset "Constant metadata in a custom rule argument" begin
    for index in ([2], 2, (2, 3, 5, 7, 11, 13), copy(RULE_INDEX), nothing)
        for step in (table_plain, table_packed)
            x = [4.0]
            dx = zero(x)
            data = (; coefficients = [3.0], index)
            saved = deepcopy((x, data, RULE_INDEX))
            empty!(TABLE_SEEN)
            autodiff(Reverse, table_loss, Active, Duplicated(x, dx), Const(data), Const(step))
            @test length(TABLE_SEEN) == 2 && all(T <: Const for T in TABLE_SEEN)
            @test dx == [3.0]
            @test (x, data, RULE_INDEX) == saved
        end
    end

    # A literal index must not hide an active alternative for the coefficients.
    for pick in (true, false)
        x, v, w = [4.0], [3.0], [5.0]
        dx, dw = zero(x), zero(w)
        empty!(TABLE_SEEN)
        autodiff(Reverse, table_pick, Active, Duplicated(x, dx), Const(pick), Const(v), Duplicated(w, dw))
        @test length(TABLE_SEEN) == 2 && all(T <: Duplicated for T in TABLE_SEEN)
        @test dx == (pick ? v : w)
        @test dw == (pick ? zero(w) : x)
        @test v == [3.0]
    end
end

# A user rule on an immutable that holds an array and a number. It records the
# annotation it receives.
struct Scaled
    v::Vector{Float64}
    s::Float64
end
@noinline function scaled_axpy!(out::Vector{Float64}, h::Scaled)
    @inbounds for i in eachindex(out, h.v)
        out[i] += h.s * h.v[i]
    end
    return nothing
end

const SCALED_SEEN = Type[]

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, func::Const{typeof(scaled_axpy!)}, ::Type{<:Const},
        out::Duplicated, h::Annotation{Scaled},
    )
    push!(SCALED_SEEN, typeof(h))
    func.val(out.val, h.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, func::Const{typeof(scaled_axpy!)}, ::Type{<:Const}, tape,
        out::Duplicated, h::Annotation{Scaled},
    )
    if h isa MixedDuplicated
        d = h.dval[]
        d.v .+= h.val.s .* out.dval
        h.dval[] = Scaled(d.v, d.s + dot(h.val.v, out.dval))
    elseif h isa Duplicated
        h.dval.v .+= h.val.s .* out.dval
    end
    return (nothing, nothing)
end

@noinline scaled_step!(args::Tuple) = (scaled_axpy!(args[1], args[2]); args[1])
function scaled_dot(out, x)
    s = 0.0
    @inbounds for i in eachindex(out, x)
        s += out[i] * x[i]
    end
    return s
end

# `v` constant and a literal scale: every byte of `Scaled` is constant data.
scaled_const(x, v, out) = scaled_dot(scaled_step!((out, Scaled(v, 2.0))), x)
# An active scale beside the constant array.
scaled_active_s(x, s, v, out) = scaled_dot(scaled_step!((out, Scaled(v, s))), x)
# An active array.
scaled_active_v(x, v, out) = scaled_dot(scaled_step!((out, Scaled(v, 2.0))), x)
# A constant or an active array, picked at run time.
scaled_picked(x, pick, v, w, out) = scaled_dot(scaled_step!((out, Scaled(pick ? v : w, 2.0))), x)

# Julia 1.12 passes `Scaled` to the rule in two operands, its data and an array of its
# inline roots (`Enzyme.Compiler.inline_roots_type`). There these tuple shapes raise
# `CallingConventionMismatchError`, on the unmodified dogfood too: todo `1vi4gor`.
const SCALED_SPLIT = VERSION > v"1.12-"

if SCALED_SPLIT
    @testset "A rule on an immutable split into data and roots, from a tuple beside active arrays" begin
        x = [sin(i) for i in 1:8]
        v = [cos(3i) for i in 1:8]
        @test_broken try
            autodiff(Reverse, scaled_const, Active, Duplicated(x, zero(x)), Const(v), Duplicated(zeros(8), zeros(8)))
            true
        catch e
            e isa Enzyme.Compiler.CallingConventionMismatchError || rethrow()
            false
        end

        # A constant array beside an active number: the number's derivative arrives, and
        # the array's never lands in the array itself. On Julia 1.13 the rule got the
        # constant array as its own shadow here, so `ds` came out wrong and `v` changed.
        v0 = copy(v)
        for _ in 1:2
            empty!(SCALED_SEEN)
            dx = zero(x)
            _, ds, _, _ = autodiff(Reverse, scaled_active_s, Active, Duplicated(x, dx), Active(1.5), Const(v), Duplicated(zeros(8), zeros(8)))[1]
            @test !isempty(SCALED_SEEN) && all(!=(Const{Scaled}), SCALED_SEEN)
            @test ds ≈ dot(v0, x)
            @test dx ≈ 1.5 .* v0
            @test v == v0
        end
    end
else
    @testset "A rule receives an immutable of constant data beside active arrays as Const" begin
        n = 64
        x = [sin(i) for i in 1:n]
        v = [cos(3i) for i in 1:n]
        w = [sin(5i) / 2 for i in 1:n]
        v0 = copy(v)
        out = zeros(n)
        dout = zeros(n)
        dx = zero(x)

        empty!(SCALED_SEEN)
        fill!(out, 0)
        fill!(dout, 0)
        autodiff(Reverse, scaled_const, Active, Duplicated(x, dx), Const(v), Duplicated(out, dout))
        @test SCALED_SEEN == [Const{Scaled}]
        @test dx ≈ 2 .* v
        @test v == v0
        run_const() = (fill!(out, 0); fill!(dout, 0); fill!(dx, 0); autodiff(Reverse, scaled_const, Active, Duplicated(x, dx), Const(v), Duplicated(out, dout)))
        run_const()
        # No zero-filled copy of `v`.
        @test minimum(_ -> @allocated(run_const()), 1:3) < sizeof(v) ÷ 4

        # An active number in the bytes the rule reads: the argument keeps its shadow, and
        # the number's derivative arrives.
        empty!(SCALED_SEEN)
        fill!(out, 0)
        fill!(dout, 0)
        fill!(dx, 0)
        _, ds, _, _ = autodiff(Reverse, scaled_active_s, Active, Duplicated(x, dx), Active(1.5), Const(v), Duplicated(out, dout))[1]
        @test !isempty(SCALED_SEEN) && all(!=(Const{Scaled}), SCALED_SEEN)
        @test ds ≈ dot(v, x)
        @test dx ≈ 1.5 .* v

        # An active array in those bytes.
        empty!(SCALED_SEEN)
        fill!(out, 0)
        fill!(dout, 0)
        fill!(dx, 0)
        dv = zero(v)
        autodiff(Reverse, scaled_active_v, Active, Duplicated(x, dx), Duplicated(v, dv), Duplicated(out, dout))
        @test !isempty(SCALED_SEEN) && all(!=(Const{Scaled}), SCALED_SEEN)
        @test dv ≈ 2 .* x
        @test dx ≈ 2 .* v

        # A merge of constant and active arrays in those bytes.
        for pick in (true, false)
            empty!(SCALED_SEEN)
            fill!(out, 0)
            fill!(dout, 0)
            fill!(dx, 0)
            dw = zero(w)
            autodiff(Reverse, scaled_picked, Active, Duplicated(x, dx), Const(pick), Const(v), Duplicated(w, dw), Duplicated(out, dout))
            @test !isempty(SCALED_SEEN) && all(!=(Const{Scaled}), SCALED_SEEN)
            @test dx ≈ 2 .* (pick ? v : w)
            @test dw ≈ (pick ? zero(w) : 2 .* x)
        end
        @test v == v0
    end
end

# A rule's `Const` argument and a `Const` record share the stack slot of a vararg
# tuple. A helper reads a field of the record at a nonzero offset, through a pointer
# into that slot that Julia compares with null before the load. That comparison is
# not an access: the rule receives its argument as `Const` wherever the field sits
# (snag static-reverse-p-f8bca74b).
struct OffsetModel
    a::Vector{Float64}
    b::Vector{Float64}
end
const OFFSET_SEEN = Type[]
offset_grad(m, x) = [-m.a[i] * x[i] + m.b[i] for i in eachindex(x)]
@noinline offset_value(x, m) = sum(i -> -m.a[i] * x[i]^2 / 2 + m.b[i] * x[i], eachindex(x))

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(offset_value)}, ::Type{<:Active},
        x::Duplicated, m::Annotation{OffsetModel},
    )
    push!(OFFSET_SEEN, typeof(m))
    y = EnzymeRules.needs_primal(config) ? offset_value(x.val, m.val) : nothing
    return EnzymeRules.AugmentedReturn(y, nothing, nothing)
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(offset_value)}, dy::Active, tape,
        x::Duplicated, m::Annotation{OffsetModel},
    )
    push!(OFFSET_SEEN, typeof(m))
    x.dval .+= dy.val .* offset_grad(m.val, x.val)
    if m isa Duplicated
        m.dval.a .-= dy.val .* x.val .^ 2 ./ 2
        m.dval.b .+= dy.val .* x.val
    end
    return (nothing, nothing)
end

@noinline function offset_tanh(D, y)
    out = zeros(D.n)
    for i in 1:D.n
        out[i] = tanh(y[i])
    end
    return out
end
function offset_program(caches, q, m, D)
    f = offset_tanh(D, q)
    x = Base.materialize!(caches[2][], Base.Broadcast.broadcasted(+, q, 0.001 * sum(f)))
    return offset_value(x, m)
end
struct OffsetCall end
@generated function (::OffsetCall)(q, contexts::Vararg{Any, N}) where {N}
    args = (:(getfield(contexts, $i)) for i in 1:(N - 1))
    return :(offset_program(getfield(contexts, $N), q, $(args...)))
end

@testset "A Const rule argument beside a Const record read at an offset, in one vararg slot" begin
    d = 6
    q = collect(range(-0.5, 0.5; length = d))
    model = OffsetModel(0.5 .+ (1:d) ./ d, sin.(1:d) ./ 4)
    saved = deepcopy(model)
    x = q .+ 0.001 * sum(tanh.(q))
    g = offset_grad(model, x)
    expected = g .+ 0.001 .* sech.(q) .^ 2 .* sum(g)
    for D in ((; n = d, m = d), (; m = d, n = d), (; m = d, n = d, k = d))
        dq = zero(q)
        empty!(OFFSET_SEEN)
        autodiff(
            Reverse, Const(OffsetCall()), Active, Duplicated(q, dq), Const(model), Const(D),
            Duplicated((nothing, Ref(zeros(d))), (nothing, Ref(zeros(d)))),
        )
        @test length(OFFSET_SEEN) == 2 && all(==(Const{OffsetModel}), OFFSET_SEEN)
        @test dq ≈ expected
        @test model.a == saved.a && model.b == saved.b
    end

    # An active model in the same slot keeps its shadow and gets its derivative.
    dq = zero(q)
    dmodel = OffsetModel(zeros(d), zeros(d))
    empty!(OFFSET_SEEN)
    autodiff(
        Reverse, Const(OffsetCall()), Active, Duplicated(q, dq), Duplicated(model, dmodel),
        Const((; m = d, n = d)), Duplicated((nothing, Ref(zeros(d))), (nothing, Ref(zeros(d)))),
    )
    @test length(OFFSET_SEEN) == 2 && all(==(Duplicated{OffsetModel}), OFFSET_SEEN)
    @test dq ≈ expected
    @test dmodel.a ≈ -x .^ 2 ./ 2
    @test dmodel.b ≈ x
end
