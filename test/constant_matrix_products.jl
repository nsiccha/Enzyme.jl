using Enzyme, LinearAlgebra, Test
using Enzyme.EnzymeRules
import LLVM

# `mul!` with a `Const` matrix read from a tuple or an object that also holds active data.
#
# On Julia 1.12 the constant-field proof (src/compiler/constant_fields.jl) gave up on such a
# matrix three times: `mul!` hands it to a BLAS routine declared under the name of the call
# site (`ejlstr$dgemm_64_$libblastrampoline.so.5`), copies its size with a `memcpy`, and
# reads both factors of a small product through one function, which one call passes the
# constant matrix and another the active one. The matrix then got a zero-filled copy on
# every call.
#
# These uses only count as safe while nothing is written through the matrix's pointer, and
# the use of a `Const` matrix as temporary storage for differentiated values is still
# checked where the matrix is stored: there a gradient has to be right or refused.

const CMPStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@testset "Merges of pointers from one source" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        slot = typed ? "$obj*" : "ptr"
        at(v) = typed ? "bitcast $obj $v to $obj addrspace(10)*" : "bitcast ptr addrspace(10) $v to ptr addrspace(10)"
        ref = typed ? "$obj addrspace(10)*" : "ptr addrspace(10)"
        mod = parse(
            LLVM.Module, """
            define void @f($obj %a, $obj %b, $slot %s, i1 %c) {
            top:
              %pa = $(at("%a"))
              %pb = $(at("%b"))
              %a1 = load $obj, $ref %pa
              %a2 = load $obj, $ref %pa
              %b1 = load $obj, $ref %pb
              %s2 = getelementptr $obj, $slot %s, i64 1
              %f1 = load $obj, $slot %s
              %f2 = load $obj, $slot %s2
              br i1 %c, label %l, label %r
            l:
              br label %m
            r:
              br label %m
            m:
              %same = phi $obj [ %a1, %l ], [ %a2, %r ]
              %direct = phi $obj [ %a, %l ], [ %a2, %r ]
              %null = phi $obj [ %a1, %l ], [ null, %r ]
              %mixed = phi $obj [ %a1, %l ], [ %b1, %r ]
              %fields = phi $obj [ %f1, %l ], [ %f2, %r ]
              %nested = phi $obj [ %a1, %l ], [ %f1, %r ]
              %sel = select i1 %c, $obj %same, $obj %a2
              %selmixed = select i1 %c, $obj %same, $obj %mixed
              ret void
            }
            """
        )
        f = mod.functions["f"]
        named = Dict{String, LLVM.Value}(LLVM.name(i) => i for bb in f.blocks for i in bb.instructions)
        a, b = f.parameters
        one_source(merge, visited...) = Enzyme.Compiler.merges_one_source(named[merge], Set{LLVM.Value}(visited))
        # `a` points into constant data, here because a call passed it such a pointer.
        for merge in ("same", "direct", "null", "sel")
            @test one_source(merge, a)
        end
        # Another parameter can be active where `a` is constant, also when one call passes
        # constant data for both.
        for merge in ("mixed", "selmixed")
            @test !one_source(merge, a)
            @test !one_source(merge, a, b)
        end
        # Two fields of one slot: the first was found constant, the second need not be, and
        # both are read from the same slot.
        @test !one_source("fields", named["f1"])
        @test !one_source("fields", named["f1"], named["f2"])
        @test !one_source("nested", a, named["f1"])
        # Nothing is known about the source.
        @test !one_source("same")
    end
end

cmp_product(out, a, x) = (mul!(out, a, x); sum(abs2, out))
@noinline function cmp_sum(a, x)
    s = 0.0
    for i in eachindex(a)
        s += a[i] * x[mod1(i, length(x))]
    end
    return s
end
@noinline function cmp_fill!(a, x)
    for i in eachindex(a)
        a[i] = 2 * x[mod1(i, length(x))]
    end
    return nothing
end

# The matrix is only read.
@noinline cmp_read_tuple(out, t::Tuple) = cmp_product(out, t[1], transpose(t[2]))
cmp_tuple(x, A, out) = cmp_read_tuple(out, (A, x))
@noinline cmp_read_ref(out, h) = cmp_product(out, h[][1], transpose(h[][2]))
cmp_ref(x, A, out) = cmp_read_ref(out, Ref((A, x)))

# The matrix is temporary storage: filled first, then read through a tuple, an object, or an
# object made from a tuple.
cmp_filled_tuple(x, A, out) = (cmp_fill!(A, x); cmp_read_tuple(out, (A, x)))
cmp_filled_ref(x, A, out) = (cmp_fill!(A, x); cmp_read_ref(out, Ref((A, x))))
@noinline cmp_rewrap(out, t::Tuple) = cmp_read_ref(out, Ref((t[1], t[2])))
cmp_filled_rewrapped(x, A, out) = (cmp_fill!(A, x); cmp_rewrap(out, (A, x)))
@noinline cmp_sum_ref(h) = cmp_sum(h[][1], h[][2])
@noinline cmp_sum_rewrap(t::Tuple) = cmp_sum_ref(Ref((t[1], t[2])))
cmp_filled_rewrapped_sum(x, A, out) = (cmp_fill!(A, x); cmp_sum_rewrap((A, x)))
# Filled through the tuple or the object, by a loop or by `mul!`.
@noinline cmp_fill_tuple(out, t::Tuple) = (cmp_fill!(t[1], t[2]); cmp_product(out, t[1], transpose(t[2])))
cmp_inside_tuple(x, A, out) = cmp_fill_tuple(out, (A, x))
@noinline cmp_fill_ref(out, h) = (cmp_fill!(h[][1], h[][2]); cmp_product(out, h[][1], transpose(h[][2])))
cmp_inside_ref(x, A, out) = cmp_fill_ref(out, Ref((A, x)))
@noinline cmp_mul_mul(out, t::Tuple) = (mul!(t[1], t[2]', t[2]); cmp_product(out, t[1], transpose(t[2])))
cmp_inside_mul(x, A, out) = cmp_mul_mul(out, (A, x))
# Filled through an alias: a view, another field, another argument, or `vec`, whose
# `reshape` is a custom rule that returns a second array with the same elements.
@noinline cmp_view(out, t::Tuple) = (cmp_fill!(view(t[1], :, :), t[2]); cmp_product(out, t[1], transpose(t[2])))
cmp_alias_view(x, A, out) = cmp_view(out, (A, x))
@noinline cmp_field(out, t::Tuple) = (cmp_fill!(t[2], t[3]); cmp_product(out, t[1], transpose(t[3])))
cmp_alias_field(x, A, out) = cmp_field(out, (A, A, x))
@noinline cmp_arg(out, t::Tuple, b) = (cmp_fill!(b, t[2]); cmp_product(out, t[1], transpose(t[2])))
cmp_alias_arg(x, A, out) = cmp_arg(out, (A, x), A)
@noinline cmp_vec_tuple(out, t::Tuple) = (cmp_fill!(vec(t[1]), t[2]); cmp_product(out, t[1], transpose(t[2])))
cmp_alias_vec_tuple(x, A, out) = cmp_vec_tuple(out, (A, x))
@noinline cmp_vec_ref(out, h) = (cmp_fill!(vec(h[][1]), h[][2]); cmp_product(out, h[][1], transpose(h[][2])))
cmp_alias_vec_ref(x, A, out) = cmp_vec_ref(out, Ref((A, x)))
@noinline cmp_vec_sum_ref(h) = (cmp_fill!(vec(h[][1]), h[][2]); cmp_sum(h[][1], h[][2]))
cmp_alias_vec_sum_ref(x, A, out) = cmp_vec_sum_ref(Ref((A, x)))
@noinline cmp_vec_view_ref(h) = (cmp_fill!(view(vec(h[][1]), :), h[][2]); cmp_sum(h[][1], h[][2]))
cmp_alias_vec_view_ref(x, A, out) = cmp_vec_view_ref(Ref((A, x)))
@noinline cmp_vec_sum_tuple(t::Tuple) = (cmp_fill!(vec(t[1]), t[2]); cmp_sum(t[1], t[2]))
cmp_alias_vec_sum_tuple(x, A, out) = cmp_vec_sum_tuple((A, x))

# The second array that `vec` returns is only read.
@noinline cmp_vec_read(t::Tuple) = cmp_sum(vec(t[1]), t[2])
cmp_vec_tuple_read(x, A, out) = cmp_vec_read((A, x))

# One function that gets constant data from one call and active data from another, in the
# same position.
@noinline cmp_pair(out, a, b) = (mul!(out, a, b); sum(abs2, out))
@noinline cmp_both(out, t::Tuple) = cmp_pair(out, t[1], t[2]) + cmp_pair(out, t[2], t[1])
cmp_swapped(x, A, out) = cmp_both(out, (A, x))
@noinline cmp_all(out, t::Tuple) =
    cmp_pair(out, t[1], t[1]) + cmp_pair(out, t[1], t[2]) + cmp_pair(out, t[2], t[2])
cmp_shared(x, A, out) = cmp_all(out, (A, x))
@noinline function cmp_pick(a, b, first)
    m = first ? a : b
    s = 0.0
    for j in axes(m, 2), i in axes(m, 1)
        s += m[i, j]^2
    end
    return s
end
@noinline cmp_picks(t::Tuple, first) =
    cmp_pick(t[1], t[1], first) + cmp_pick(t[1], t[2], first) + cmp_pick(t[2], t[1], first)
cmp_picked(x, A, out) = cmp_picks((A, x), out[1] < 1)

function cmp_grad!(dx, dout, f, x, A, out)
    fill!(dx, 0)
    fill!(dout, 0)
    autodiff(Reverse, f, Active, Duplicated(x, dx), Const(A), Duplicated(out, dout))
    return dx
end
function cmp_reference(f, x, A, out)
    g = zero(x)
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        g[i] = (f(up, copy(A), copy(out)) - f(down, copy(A), copy(out))) / 2.0e-6
    end
    return g
end
cmp_data(m, k, n) = ([cos(3i - j) for i in 1:n, j in 1:k], [sin(i + 2j) for i in 1:m, j in 1:k], zeros(m, n))
function cmp_right(f, m, k, n)
    x, A, out = cmp_data(m, k, n)
    want = cmp_reference(f, x, A, out)
    return isapprox(cmp_grad!(zero(x), zero(out), f, x, copy(A), copy(out)), want; rtol = 1.0e-5)
end
function cmp_right_or_refused(f, m, k, n)
    return try
        cmp_right(f, m, k, n)
    catch err
        err isa CMPStorageError || rethrow()
        true
    end
end
function cmp_bytes(f, m, k, n)
    x, A, out = cmp_data(m, k, n)
    dx, dout = zero(x), zero(out)
    cmp_grad!(dx, dout, f, x, A, out)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(cmp_grad!(dx, dout, f, x, A, out)))
    end
    return best
end

@testset "No copy of a Const matrix that mul! only reads: $f" for f in (cmp_tuple, cmp_ref)
    for (m, k, n) in ((13, 7, 5), (103, 7, 5), (7, 7, 7), (3, 3, 3), (2, 2, 2))
        @test cmp_right(f, m, k, n)
    end
    small, large = cmp_bytes(f, 13, 7, 5), cmp_bytes(f, 103, 7, 5)
    @test small == large
    @test large < 13 * 7 * sizeof(Float64)
end

@testset "Const matrix as temporary storage: $f, n = $n" for n in (7, 3), f in (
            cmp_filled_ref, cmp_filled_rewrapped, cmp_filled_rewrapped_sum, cmp_inside_ref, cmp_inside_mul,
            cmp_alias_vec_tuple, cmp_alias_vec_ref, cmp_alias_vec_sum_ref, cmp_alias_vec_view_ref,
        )
    @test cmp_right_or_refused(f, n, n, n)
end
# Written through a stack tuple, which shares the matrix itself as its shadow.
@testset "Const matrix as temporary storage in a tuple: $f, n = $n" for n in (7, 3), f in (
            cmp_filled_tuple, cmp_inside_tuple, cmp_alias_view, cmp_alias_field, cmp_alias_arg,
        )
    @test cmp_right_or_refused(f, n, n, n)
end
# Overwritten with numbers that carry no derivative, then read, and written but never read:
# neither loses one.
@noinline cmp_refill(out, t::Tuple) = (fill!(t[1], 1.5); cmp_product(out, t[1], transpose(t[2])))
cmp_refilled(x, A, out) = cmp_refill(out, (A, x))
@noinline cmp_only_fill(t::Tuple) = (cmp_fill!(t[1], t[2]); sum(abs2, t[2]))
cmp_only_filled(x, A, out) = cmp_only_fill((A, x))
@testset "Const matrix overwritten in a tuple without losing a derivative: $f" for f in (
        cmp_refilled, cmp_only_filled,
    )
    @test cmp_right(f, 7, 7, 7)
end
# Julia copies the tuple for every call it is passed to. Whether one of the calls writes into
# the matrix is decided for all copies together.
@noinline cmp_often_read(t::Tuple) = cmp_sum(t[1], t[2])
@noinline cmp_often_filled(t::Tuple) = (cmp_fill!(t[1], t[2]); cmp_sum(t[1], t[2]))
cmp_passed_often(x, A, out) = (t = (A, x); cmp_often_read(t) + cmp_read_tuple(out, t) + cmp_often_read(t))
cmp_filled_between(x, A, out) = (t = (A, x); cmp_often_read(t) + cmp_often_filled(t) + cmp_often_read(t))
@testset "Const matrix in a tuple that several calls get" begin
    @test cmp_right(cmp_passed_often, 13, 7, 5)
    @test cmp_bytes(cmp_passed_often, 13, 7, 5) == cmp_bytes(cmp_passed_often, 103, 7, 5)
    @test cmp_right_or_refused(cmp_filled_between, 7, 7, 7)
end
@testset "Const matrix beside vec of a tuple's field" begin
    @test cmp_right(cmp_alias_vec_sum_tuple, 7, 7, 7)
    @test cmp_right(cmp_vec_tuple_read, 13, 7, 5)
    # One zero-filled copy, no more: from Julia 1.11 on the rule of `reshape` gives its result
    # one, and before that the matrix goes into a runtime call without a rule.
    added = cmp_bytes(cmp_vec_tuple_read, 103, 7, 5) - cmp_bytes(cmp_vec_tuple_read, 13, 7, 5)
    @test added < 1.5 * sizeof(zeros(103 - 13, 7))
end

@testset "Constant data from one call and active data from another: $f, n = $n" for n in (7, 3, 2), f in (
            cmp_swapped, cmp_shared, cmp_picked,
        )
    @test cmp_right(f, n, n, n)
end

# A custom rule that writes the elements of its array argument, or only reads them, given
# the array itself or a record that holds it. Julia marks the argument `nocapture` and
# `readonly` in both, since neither writes the array's header.
struct CMPRecord{M}
    a::M
    k::Int
end
cmp_elements(a) = a
cmp_elements(r::CMPRecord) = r.a
@noinline function cmp_rule_fill!(w, x)
    a = cmp_elements(w)
    @inbounds for i in 1:length(a)
        a[i] = 2 * x[(i - 1) & 7 + 1]
    end
    return nothing
end
@noinline function cmp_rule_dot(w, x)
    a = cmp_elements(w)
    s = 0.0
    @inbounds for i in 1:length(a)
        s += a[i] * x[(i - 1) & 7 + 1]
    end
    return s
end
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfigWidth{1}, f::Const{typeof(cmp_rule_fill!)}, ::Type{<:Const}, w::Annotation, x::Annotation,
    )
    f.val(w.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(cmp_rule_fill!)}, ::Type{<:Const}, tape, w::Annotation, x::Annotation,
    )
    if !(w isa Const) && !(x isa Const)
        d = cmp_elements(w.dval)
        for i in eachindex(d)
            x.dval[(i - 1) & 7 + 1] += 2 * d[i]
            d[i] = 0
        end
    end
    return (nothing, nothing)
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, f::Const{typeof(cmp_rule_dot)}, ::Type{<:Active}, w::Annotation, x::Annotation,
    )
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? f.val(w.val, x.val) : nothing, nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(cmp_rule_dot)}, dret::Active, tape, w::Annotation, x::Annotation,
    )
    a = cmp_elements(w.val)
    for i in eachindex(a)
        x isa Const || (x.dval[(i - 1) & 7 + 1] += dret.val * a[i])
        w isa Const || (cmp_elements(w.dval)[i] += dret.val * x.val[(i - 1) & 7 + 1])
    end
    return (nothing, nothing)
end
@noinline cmp_rule_written(h) = (cmp_rule_fill!(h[][1], h[][2]); cmp_sum(cmp_elements(h[][1]), h[][2]))
cmp_rule_array(x, A, out) = cmp_rule_written(Ref((A, x)))
cmp_rule_record(x, A, out) = cmp_rule_written(Ref((CMPRecord(A, 1), x)))
@noinline cmp_rule_written_tuple(t::Tuple) = (cmp_rule_fill!(t[1], t[2]); cmp_sum(cmp_elements(t[1]), t[2]))
cmp_rule_tuple(x, A, out) = cmp_rule_written_tuple((A, x))
@noinline cmp_rule_read(h) = cmp_rule_dot(h[][1], h[][2])
cmp_rule_read_array(x, A, out) = cmp_rule_read(Ref((A, x)))
cmp_rule_read_record(x, A, out) = cmp_rule_read(Ref((CMPRecord(A, 1), x)))

@testset "Const matrix that a custom rule writes: $f" for f in (cmp_rule_array, cmp_rule_record, cmp_rule_tuple)
    @test cmp_right_or_refused(f, 7, 7, 7)
end
# A custom rule whose result holds the matrix, with a zero shadow for constant data.
mutable struct CMPHolder{M}
    a::M
end
@noinline cmp_rule_hold(w) = CMPHolder(cmp_elements(w))
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, f::Const{typeof(cmp_rule_hold)}, ::Type{RT}, w::Annotation,
    ) where {RT}
    held = f.val(w.val)
    shadow = EnzymeRules.needs_shadow(config) ? (w isa Const ? Enzyme.make_zero(held) : f.val(w.dval)) : nothing
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? held : nothing, shadow, nothing)
end
EnzymeRules.reverse(
    ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(cmp_rule_hold)}, dret, tape, w::Annotation,
) = (nothing,)
@noinline cmp_held_write(r::CMPRecord, x) = (cmp_fill!(cmp_rule_hold(r).a, x); cmp_sum(r.a, x))
@noinline cmp_held_tuple(t::Tuple) = cmp_held_write(CMPRecord(t[1], 1), t[2])
cmp_rule_held(x, A, out) = cmp_held_tuple((A, x))
@noinline cmp_held_read(r::CMPRecord, x) = cmp_sum(cmp_rule_hold(r).a, x)
@noinline cmp_held_read_tuple(t::Tuple) = cmp_held_read(CMPRecord(t[1], 1), t[2])
cmp_rule_held_read(x, A, out) = cmp_held_read_tuple((A, x))

@testset "Const matrix in the result of a custom rule" begin
    @test cmp_right_or_refused(cmp_rule_held, 7, 7, 7)
    @test cmp_right(cmp_rule_held_read, 7, 7, 7)
end
@testset "Const matrix that a custom rule only reads" begin
    for f in (cmp_rule_read_array, cmp_rule_read_record)
        @test cmp_right(f, 13, 7, 5)
        @test cmp_right(f, 103, 7, 5)
    end
    @test cmp_bytes(cmp_rule_read_array, 13, 7, 5) == cmp_bytes(cmp_rule_read_array, 103, 7, 5)
end
