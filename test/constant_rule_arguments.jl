using Enzyme, LinearAlgebra, SparseArrays, Test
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
# inline roots (`Enzyme.Compiler.inline_roots_type`). libEnzyme finds the data constant when
# the number is a literal, and the roots active when they lie in the tuple's array of roots,
# which also holds the active arrays. That raised `CallingConventionMismatchError`.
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
    # the number's derivative arrives. The array's never lands in the array itself: on
    # Julia 1.13 the rule got the constant array as its own shadow here, so `ds` came out
    # wrong and `v` changed.
    for _ in 1:2
        empty!(SCALED_SEEN)
        fill!(out, 0)
        fill!(dout, 0)
        fill!(dx, 0)
        _, ds, _, _ = autodiff(Reverse, scaled_active_s, Active, Duplicated(x, dx), Active(1.5), Const(v), Duplicated(out, dout))[1]
        @test !isempty(SCALED_SEEN) && all(!=(Const{Scaled}), SCALED_SEEN)
        @test ds ≈ dot(v0, x)
        @test dx ≈ 1.5 .* v0
        @test v == v0
    end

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

# A callable with a rule, such as a kernel with a derivative of its own, holds a number
# beside its references, and a broadcast keeps it in a record with the active array. The
# rule takes it only as `Const`.
struct NumberedRule{D, P}
    data::D
    plain::P
end
@noinline (r::NumberedRule)(x::Float64) = sin(x) + 0 * length(r.data)
const NUMBERED_SEEN = Type[]
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, r::Const{<:NumberedRule}, ::Type, x::Annotation{Float64})
    push!(NUMBERED_SEEN, typeof(r))
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? r.val(x.val) : nothing, nothing, cos(x.val))
end
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{<:NumberedRule}, dret::Active, tape, ::Active) = (dret.val * tape,)
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{<:NumberedRule}, dret, tape, ::Const) = (nothing,)

const NUMBERED = NumberedRule([1.0], 1.0)
const NUMBERED_NESTED = NumberedRule((Dict(:a => 1), NumberedRule([:a], 2.0)), 3.0f0)
# Julia copies numbers that lie side by side in a literal with one `memcpy`.
const NUMBERED_BLOCK = NumberedRule([1.0], (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
const NUMBERED_MIXED = NumberedRule(([1.0], [:a]), (a = 1.0, b = 2, c = 3.0f0, d = (true, 4.0)))
const NUMBERED_BETWEEN = NumberedRule([1.0], (1.0 + 2.0im, "abc", 3.0, 4))
@noinline numbered_first(args::Tuple) = args[1](args[2][1])
@noinline numbered_dot(args::Tuple) = scaled_dot(args[3], args[1].(args[2]))
numbered_call(x, w, r) = numbered_first((r, x))
numbered_tuple(x, w, r) = numbered_dot((r, x, w))
numbered_plain(x, w, r) = scaled_dot(w, r.(x))
numbered_literal(x, w) = numbered_dot((NUMBERED, x, w))
numbered_nested(x, w) = numbered_dot((NUMBERED_NESTED, x, w))
numbered_block(x, w) = numbered_dot((NUMBERED_BLOCK, x, w))
numbered_mixed(x, w) = numbered_dot((NUMBERED_MIXED, x, w))
numbered_between(x, w) = numbered_dot((NUMBERED_BETWEEN, x, w))
numbered_built(x, w, v) = numbered_dot((NumberedRule(v, 2.0), x, w))

@testset "A constant callable that holds a number and references, beside an active array" begin
    x = [0.0, 1.0, 2.0]
    w = [4.0, 1.0, 1.0]
    for r in (
                NUMBERED, NUMBERED_NESTED, NUMBERED_BLOCK, NUMBERED_MIXED, NUMBERED_BETWEEN,
                NumberedRule([1.0], 1), NumberedRule([1.0], nothing),
            ),
            f in (numbered_call, numbered_tuple, numbered_plain)
        empty!(NUMBERED_SEEN)
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(w), Const(r))
        @test !isempty(NUMBERED_SEEN) && all(==(Const{typeof(r)}), NUMBERED_SEEN)
        @test dx ≈ (f === numbered_call ? [1.0, 0.0, 0.0] : w .* cos.(x))
    end
    for f in (numbered_literal, numbered_nested, numbered_block, numbered_mixed, numbered_between)
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(w))
        @test dx ≈ w .* cos.(x)
    end
    dx = zero(x)
    autodiff(Reverse, numbered_built, Active, Duplicated(x, dx), Const(w), Const([1.0]))
    @test dx ≈ w .* cos.(x)
    @test NUMBERED.data == NUMBERED_BLOCK.data == [1.0]
end

# A callable built around a `Const` array and several literal numbers, which Julia copies from
# data of the module. Its rule takes every annotation.
struct BuiltRule{P}
    data::Vector{Float64}
    plain::P
end
@noinline (r::BuiltRule)(x::Float64) = sin(x) + 0 * length(r.data)
const BUILT_SEEN = Type[]
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, r::Annotation{<:BuiltRule}, ::Type, x::Annotation{Float64})
    push!(BUILT_SEEN, typeof(r))
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? r.val(x.val) : nothing, nothing, cos(x.val))
end
EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Annotation{<:BuiltRule}, dret::Active, tape, ::Active) = (dret.val * tape,)

built_block(x, w, v) = numbered_dot((BuiltRule(v, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)), x, w))
built_mixed(x, w, v) = numbered_dot((BuiltRule(v, (1.0, 2, 3.0f0, (true, 4.0))), x, w))

@testset "A callable built around a constant array and several literal numbers" begin
    x = [0.0, 1.0, 2.0]
    w = [4.0, 1.0, 1.0]
    v = [1.0]
    for f in (built_block, built_mixed)
        empty!(BUILT_SEEN)
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(w), Const(v))
        @test dx ≈ w .* cos.(x)
        @test v == [1.0]
        # Julia 1.12 builds the record in memory of its own and copies it whole. The proof does
        # not follow a copy from one stack slot to another, so the rule gets a shadow it does
        # not need.
        @test !isempty(BUILT_SEEN) && all(T -> T <: Const, BUILT_SEEN) broken = v"1.12-" <= VERSION < v"1.13-"
    end
end

# An immutable with a size beside its number and array, and a rule that takes every
# annotation of it. It records the shadows it receives.
struct Sized
    v::Vector{Float64}
    n::Int
    s::Float64
end
@noinline function sized_axpy!(out::Vector{Float64}, h::Sized)
    @inbounds for i in 1:h.n
        out[i] += h.s * h.v[i]
    end
    return nothing
end

const SIZED_SEEN = Any[]
sized_shadows(::Const) = ()
sized_shadows(h::Duplicated) = (h.dval,)
sized_shadows(h::BatchDuplicated) = h.dval
sized_shadows(h::MixedDuplicated) = (h.dval[],)
sized_shadows(h::BatchMixedDuplicated) = map(getindex, h.dval)
sized_lanes(out::Duplicated) = (out.dval,)
sized_lanes(out::BatchDuplicated) = out.dval
sized_add!(::Annotation, i, s) = nothing
sized_add!(h::MixedDuplicated, i, s) = (d = h.dval[]; h.dval[] = Sized(d.v, d.n, d.s + s); nothing)
sized_add!(h::BatchMixedDuplicated, i, s) = (d = h.dval[i][]; h.dval[i][] = Sized(d.v, d.n, d.s + s); nothing)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, func::Const{typeof(sized_axpy!)}, ::Type{<:Const},
        out::Annotation, h::Annotation{Sized},
    )
    func.val(out.val, h.val)
    for (dout, dh) in zip(sized_lanes(out), sized_shadows(h))
        push!(SIZED_SEEN, (dh.n, dh.s))
        dout .+= h.val.s .* dh.v .+ dh.s .* h.val.v
    end
    return nothing
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, func::Const{typeof(sized_axpy!)}, ::Type{<:Const},
        out::Annotation, h::Annotation{Sized},
    )
    func.val(out.val, h.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, func::Const{typeof(sized_axpy!)}, ::Type{<:Const}, tape,
        out::Annotation, h::Annotation{Sized},
    )
    for (i, dh) in enumerate(sized_shadows(h))
        push!(SIZED_SEEN, (dh.n, dh.s))
        dout = sized_lanes(out)[i]
        dh.v .+= h.val.s .* dout
        sized_add!(h, i, dot(h.val.v, dout))
    end
    return (nothing, nothing)
end

@noinline sized_step!(args::Tuple) = (sized_axpy!(args[1], args[2]); args[1])
sized_literal(x, v, out) = scaled_dot(sized_step!((out, Sized(v, length(v), 2.0))), x)
# A constant number that is computed, not stored: `v` may be constant or active.
sized_computed(x, v, k, out) = scaled_dot(sized_step!((out, Sized(v, length(v), 2 * k[1]))), x)
# The rule runs in a loop that overwrites its argument, so its data is kept for the reverse pass.
function sized_loop(x, v, k, out)
    for i in eachindex(k)
        sized_step!((out, Sized(v, length(v), k[i])))
    end
    return scaled_dot(out, x)
end

@testset "A constant number beside an active array has a zero in the shadow the rule receives" begin
    x = [sin(i) for i in 1:8]
    v = [cos(3i) for i in 1:8]
    v0 = copy(v)
    seen_zero() = !isempty(SIZED_SEEN) && all(==((8, 0.0)), SIZED_SEEN)
    fresh() = Duplicated(zeros(8), zeros(8))

    for (f, args, slope) in (
            (sized_literal, (), 2.0), (sized_computed, (Const([1.5]),), 3.0),
            (sized_loop, (Const([1.0, 2.0, 4.0]),), 7.0),
        )
        dx, dv = zero(x), zero(v)
        empty!(SIZED_SEEN)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Duplicated(v, dv), args..., fresh())
        @test seen_zero()
        @test dx ≈ slope .* v
        @test dv ≈ slope .* x

        # The array is constant too: it is never its own shadow.
        dx = zero(x)
        autodiff(Reverse, f, Active, Duplicated(x, dx), Const(v), args..., fresh())
        @test dx ≈ slope .* v0
        @test v == v0

        # Two lanes.
        dxs, dvs = (zero(x), zero(x)), (zero(v), zero(v))
        empty!(SIZED_SEEN)
        autodiff(
            Reverse, f, Active, BatchDuplicated(x, dxs), BatchDuplicated(v, dvs), args...,
            BatchDuplicated(zeros(8), (zeros(8), zeros(8))),
        )
        @test seen_zero()
        @test all(≈(slope .* v), dxs) && all(≈(slope .* x), dvs)

        # Forward: `d(slope * dot(v, x))` along `v`.
        tangent = [1.0 / i for i in 1:8]
        empty!(SIZED_SEEN)
        d = autodiff(Forward, f, Duplicated(x, zero(x)), Duplicated(v, tangent), args..., fresh())[1]
        @test seen_zero()
        @test d ≈ slope * dot(tangent, x)
        empty!(SIZED_SEEN)
        ds = autodiff(
            Forward, f, BatchDuplicated(x, (zero(x), zero(x))), BatchDuplicated(v, (tangent, 2 .* tangent)), args...,
            BatchDuplicated(zeros(8), (zeros(8), zeros(8))),
        )[1]
        @test seen_zero()
        @test ds[1] ≈ slope * dot(tangent, x) && ds[2] ≈ 2 * slope * dot(tangent, x)
    end
end

# A rule that is given no annotation for an argument, because its number is active and its
# array is constant. Enzyme says so. It went on with the arguments before that one, and for
# the first argument, the function, that was a `BoundsError` that named neither.
@noinline (h::Scaled)(x::Float64) = h.s * h.v[1] * x
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, h::Annotation{Scaled}, ::Type, x::Annotation{Float64})
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? h.val(x.val) : nothing, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, h::Annotation{Scaled}, dret::Active, tape, x::Annotation{Float64})
    if h isa MixedDuplicated
        d = h.dval[]
        d.v[1] += dret.val * h.val.s * x.val
        h.dval[] = Scaled(d.v, d.s + dret.val * h.val.v[1] * x.val)
    end
    return (x isa Active ? dret.val * h.val.s * h.val.v[1] : nothing,)
end
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, h::Annotation{Scaled}, ::Type{<:Duplicated}, x::Annotation{Float64})
    ds = h isa Const ? 0.0 : h.dval.s
    dx = x isa Const ? 0.0 : x.dval
    return Duplicated(h.val(x.val), ds * h.val.v[1] * x.val + h.val.s * h.val.v[1] * dx)
end
scaled_call(s, x, v) = Scaled(v, s)(x)

@testset "A rule argument that has no annotation is reported" begin
    v = [3.0]
    for (result, expected) in (
            (() -> autodiff(Reverse, scaled_call, Active, Active(2.0), Active(5.0), Const(v))[1][1:2], (15.0, 6.0)),
            (() -> autodiff(ForwardWithPrimal, scaled_call, Duplicated(2.0, 1.0), Const(5.0), Const(v)), (15.0, 30.0)),
        )
        got = try
            result()
        catch err
            err
        end
        # Whether Enzyme finds the two parts of the argument different depends on the Julia version.
        if got isa Exception
            @test got isa Enzyme.Compiler.EnzymeRuntimeActivityError
        else
            @test all(got .≈ expected)
        end
    end
    @test v == [3.0]

    # With runtime activity the callable has a shadow, and its rule takes only a `Const`. The error
    # names the missing method. Where the callable was not counted among the arguments, it was an
    # `AssertionError` about the type of the tape.
    x = [0.0, 1.0, 2.0]
    for r in (NUMBERED, NumberedRule([1.0], nothing))
        @test_throws MethodError autodiff(
            set_runtime_activity(Reverse), numbered_call, Active, Duplicated(x, zero(x)), Const(x), Const(r),
        )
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

# The function of a rule can call a method that is only known when the program runs. LLVM then
# does not mark the array argument `nocapture`, and the constant-field proof has to look at that
# call itself. If Julia infers that the method reached changes nothing, the rule receives the
# array as `Const`, as it does without a tuple.
const UNKNOWN_SEEN = Pair{Symbol, Type}[]
@noinline unknown_total(x, a) = a * sum(x)
@noinline unknown_reads(x, a) = a * sum(x) + 0 * Base.inferencebarrier(length)(x)::Int
@noinline unknown_length(x) = Base.inferencebarrier(length)(x)::Int
@noinline unknown_helper(x, a) = a * sum(x) + 0 * unknown_length(x)
@noinline unknown_drops(x, a) = (Base.inferencebarrier(length)(x); a * sum(x))
@noinline unknown_tests(x, a) = Base.inferencebarrier(length)(x) isa Int ? a * sum(x) : 0.0
@noinline unknown_compares(x, a) = (Base.inferencebarrier(length)(x) == 3 || error("length"); a * sum(x))
@noinline unknown_reads_returned(x, a) = a * sum(Base.inferencebarrier(identity)(x)::Vector{Float64})
@noinline unknown_converts(x, a) = a * sum(x) + 0 * Int(Base.inferencebarrier(length)(x))::Int
# This one needs no such call. It keeps the array in a tuple beside the number, and a function that
# is not inlined reads the tuple by reference, as a broadcast does with its arrays.
@noinline kept_product(h) = h[1] * sum(h[2])
@noinline unknown_keeps(x, a) = kept_product((a, x))
# This call also gets the number, but it changes nothing either.
@noinline unknown_multiplies(x, a) = Base.inferencebarrier(*)(a, Base.inferencebarrier(sum)(x))::Float64
# The array of these can get the number: from the call, through what the call returns, through a
# tuple, or from one tuple to another. The method can also find the number or leave the array
# where the call does not show it.
@noinline unknown_fills(x, a) = (Base.inferencebarrier(fill!)(x, a); a)
@noinline unknown_returns(x, a) = (y = Base.inferencebarrier(identity)(x)::Vector{Float64}; fill!(y, a); a)
@noinline kept_fill!(h) = (fill!(h[2], h[1]); h[1])
@noinline unknown_fills_kept(x, a) = kept_fill!((a, x))
@noinline kept_copy!(h, k) = (Base.inferencebarrier(copyto!)(h[2], k[2]); nothing)
@noinline function unknown_copies_kept(x, a)
    y = fill(a, length(x))
    kept_copy!((1.0, x), (2.0, y))
    kept_copy!((2.0, y), (1.0, x))
    return a
end
const UNKNOWN_STATE = Ref(0.0)
unknown_fill_state!(x) = fill!(x, UNKNOWN_STATE[])
@noinline unknown_fills_state(x, a) = (UNKNOWN_STATE[] = a; Base.inferencebarrier(unknown_fill_state!)(x); a)
const UNKNOWN_SAVED = Ref(Float64[])
unknown_save!(x) = (UNKNOWN_SAVED[] = x; nothing)
@noinline unknown_fills_saved(x, a) = (Base.inferencebarrier(unknown_save!)(x); fill!(UNKNOWN_SAVED[], a); a)
# The type that this one gets is only known at run time, and has a method of its own.
const UNKNOWN_TYPE = Ref{DataType}(Float64)
unknown_by_type!(x, T) = length(x)
unknown_by_type!(x, ::Type{Float64}) = fill!(x, UNKNOWN_STATE[])
@noinline unknown_fills_by_type(x, a) = (UNKNOWN_STATE[] = a; Base.inferencebarrier(unknown_by_type!)(x, UNKNOWN_TYPE[]); a)
# Julia infers nothing for a method of this module, and its entry for it does not say so.
module UnknownUninferred
    Base.Experimental.@compiler_options infer = false
    import ..UNKNOWN_STATE
    fill_state!(x) = fill!(x, UNKNOWN_STATE[])
end
@noinline unknown_fills_uninferred(x, a) = (UNKNOWN_STATE[] = a; Base.inferencebarrier(UnknownUninferred.fill_state!)(x); a)
# These methods change nothing, but they give the array to the caller: in an error, or as a number.
@noinline function unknown_fills_caught(x, a)
    try
        Base.inferencebarrier(getindex)(x, 10)
    catch err
        fill!((err::BoundsError).a::Vector{Float64}, a)
    end
    return a
end
@noinline function unknown_fills_address(x, a)
    address, = Base.inferencebarrier(Base.dataids)(x)::Tuple{UInt}
    GC.@preserve x for i in 1:3
        unsafe_store!(Ptr{Float64}(address), a, i)
    end
    return a
end
# The method of the first one is replaced below, and so is the one that the method of the second calls.
unknown_replaced!(x) = length(x)
@noinline unknown_later(x, a) = (UNKNOWN_STATE[] = a; Base.inferencebarrier(unknown_replaced!)(x); a)
@noinline unknown_inner!(x) = length(x)
unknown_calls_inner!(x) = unknown_inner!(x)
@noinline unknown_later_inner(x, a) = (UNKNOWN_STATE[] = a; Base.inferencebarrier(unknown_calls_inner!)(x); a)
# This one passes two values to the call, both from the array.
@noinline unknown_last(x, a) = a * sum(x) + 0 * Base.inferencebarrier(getindex)(x, Base.inferencebarrier(length)(x))::Float64
const UnknownReads = Union{
    typeof(unknown_total), typeof(unknown_reads), typeof(unknown_helper), typeof(unknown_drops),
    typeof(unknown_tests), typeof(unknown_compares), typeof(unknown_reads_returned),
    typeof(unknown_converts), typeof(unknown_keeps), typeof(unknown_last),
    typeof(unknown_multiplies),
}
const UnknownWrites = Union{
    typeof(unknown_fills), typeof(unknown_returns), typeof(unknown_fills_kept), typeof(unknown_copies_kept),
    typeof(unknown_fills_state), typeof(unknown_fills_saved), typeof(unknown_later),
    typeof(unknown_fills_by_type), typeof(unknown_fills_uninferred), typeof(unknown_fills_caught),
    typeof(unknown_fills_address), typeof(unknown_later_inner),
}

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, f::Const{<:Union{UnknownReads, UnknownWrites}},
        ::Type{<:Active}, x::Annotation, a::Active,
    )
    push!(UNKNOWN_SEEN, nameof(f.val) => typeof(x))
    tape = sum(x.val)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, tape)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{<:UnknownReads}, dret::Active, total, x::Annotation, a::Active,
    )
    x isa Const || (x.dval .+= dret.val * a.val)
    return (nothing, dret.val * total)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{<:UnknownWrites}, dret::Active, _, x::Annotation, a::Active,
    )
    da = dret.val
    if !(x isa Const)
        da += sum(x.dval)
        fill!(x.dval, 0.0)
    end
    return (nothing, da)
end

@noinline unknown_before(f, t) = unknown_total(t[1], t[2][1]) + f(t[1], t[2][2])
@noinline unknown_after(f, t) = (r = f(t[1], t[2][2]); r + unknown_total(t[1], t[2][1]))
@noinline unknown_object(f, h) = unknown_after(f, h[])
@noinline unknown_both(f, t) = (r = f(t[1], t[2][1]); r + f(t[2], t[2][2]))

@testset "A rule whose function calls an unknown method, or keeps its array in a tuple" begin
    data = [10.0, 20.0, 30.0]
    reads = (
        unknown_reads, unknown_helper, unknown_drops, unknown_tests, unknown_compares, unknown_reads_returned,
        unknown_converts, unknown_keeps, unknown_last, unknown_multiplies,
    )
    @testset "$f only reads, $order" for f in reads, order in (unknown_before, unknown_after, unknown_object)
        g = (q, d) -> order(f, order === unknown_object ? Ref((d, q)) : (d, q))
        q, dq, d = [1.5, 0.5, -1.0], zeros(3), copy(data)
        empty!(UNKNOWN_SEEN)
        autodiff(Reverse, Const(g), Active, Duplicated(q, dq), Const(d))
        @test dq ≈ [60.0, 60.0, 0.0]
        @test d == data
        @test sort!(unique(first.(UNKNOWN_SEEN))) == sort!([:unknown_total, nameof(f)])
        @test all(==(Const{Vector{Float64}}) ∘ last, UNKNOWN_SEEN)
    end
    # Whether the rule is also called on an active array does not matter.
    @testset "$f on a constant and on an active array" for f in (unknown_reads, unknown_keeps)
        g = (q, d) -> unknown_both(f, (d, q))
        q, dq = [1.5, 0.5, -1.0], zeros(3)
        empty!(UNKNOWN_SEEN)
        autodiff(Reverse, Const(g), Active, Duplicated(q, dq), Const(copy(data)))
        @test dq ≈ [60.5, 1.5, 0.5]
        @test last.(UNKNOWN_SEEN) == [Const{Vector{Float64}}, Duplicated{Vector{Float64}}]
    end
    # The array holds `q[2]` where it is read again, so the derivative is lost without a shadow.
    @testset "$f may write" for f in (
            unknown_fills, unknown_returns, unknown_fills_state, unknown_fills_saved, unknown_fills_by_type,
            unknown_fills_uninferred, unknown_fills_caught, unknown_fills_address,
        )
        g = (q, d) -> unknown_after(f, (d, q))
        q, dq = [1.5, 0.5, -1.0], zeros(3)
        empty!(UNKNOWN_SEEN)
        autodiff(Reverse, Const(g), Active, Duplicated(q, dq), Const(copy(data)))
        @test dq ≈ [1.5, 1.0 + 3 * 1.5, 0.0]
        @test all(==(Duplicated{Vector{Float64}}) ∘ last, UNKNOWN_SEEN)
    end
    # Enzyme refuses some functions that write through the array in a tuple.
    @testset "$f is right or refused" for f in (unknown_fills_kept, unknown_copies_kept)
        g = (q, d) -> unknown_after(f, (d, q))
        q, dq = [1.5, 0.5, -1.0], zeros(3)
        empty!(UNKNOWN_SEEN)
        refused = try
            autodiff(Reverse, Const(g), Active, Duplicated(q, dq), Const(copy(data)))
            false
        catch err
            err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
            true
        end
        if refused
            @test isempty(UNKNOWN_SEEN)
        else
            @test dq ≈ [1.5, 1.0 + 3 * 1.5, 0.0]
            @test all(==(Duplicated{Vector{Float64}}) ∘ last, UNKNOWN_SEEN)
        end
    end
    @testset "A function shared with differentiated code" begin
        g = (q, d) -> unknown_after(unknown_helper, (d, q)) * (unknown_length(d) / 3)
        dq = zeros(3)
        autodiff(Reverse, Const(g), Active, Duplicated([1.5, 0.5, -1.0], dq), Const(copy(data)))
        @test dq ≈ [60.0, 60.0, 0.0]
    end
    @testset "$f after $replaced writes" for (f, replaced) in (
            unknown_later => :unknown_replaced!, unknown_later_inner => :unknown_inner!,
        )
        g = (q, d) -> unknown_after(f, (d, q))
        for (seen, want) in (Const => [60.0, 1.0, 0.0], Duplicated => [1.5, 1.0 + 3 * 1.5, 0.0])
            dq = zeros(3)
            empty!(UNKNOWN_SEEN)
            Base.invokelatest(
                autodiff, Reverse, Const(g), Active, Duplicated([1.5, 0.5, -1.0], dq), Const(copy(data))
            )
            @test dq ≈ want
            @test all(==(seen{Vector{Float64}}) ∘ last, UNKNOWN_SEEN)
            @eval $replaced(x) = unknown_fill_state!(x)
        end
    end
end
