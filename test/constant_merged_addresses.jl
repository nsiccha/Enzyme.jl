using Enzyme, LLVM, Test

# A `Const` array beside active views in a struct, where LLVM merges addresses of the struct's
# fields.
#
# Code that checks for overlap before it fills a buffer reads a field on several branches.
# LLVM duplicates a branch, computes the address of the same field on each side and joins the
# two in a phi (`phi [slot + 16], [slot + 16]`), and it can turn `c ? s.a : s.b` into one load
# through a select of two addresses. The constant-field proof gave up every field of a struct
# with such a merge, so Reverse made a zero-filled copy of the constant array on every call,
# although it is only read (snag const-slot-self-0d3818e5). See `constant_field_merge_base!`
# in src/compiler/constant_fields.jl.
#
# What the proof now accepts must not turn an error or a right gradient into a wrong one where
# the array is temporary storage for differentiated values.

const CFMStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct CFMLazy{A, X, B}         # `a' .+ x .* b'`
    a::A
    x::X
    b::B
end
@inline cfm_apart(d, v) = !Base.mightalias(d, v)
@inline function cfm_cells!(d, l)
    m, n = size(d)
    for j in 1:n
        aj, bj = l.a[j], l.b[j]
        @inbounds for i in 1:m
            d[(j - 1) * m + i] = aj + l.x[i] * bj
        end
    end
    return d
end
@noinline cfm_unchecked!(d, l) = cfm_cells!(d, l)
@noinline function cfm_all_checked!(d, l)
    ok = length(l.a) == size(d, 2) && cfm_apart(d, l.a) && length(l.x) == size(d, 1) &&
        cfm_apart(d, l.x) && length(l.b) == size(d, 2) && cfm_apart(d, l.b)
    return ok ? cfm_cells!(d, l) : d
end
@noinline cfm_x_then_b!(d, l) =
    cfm_apart(d, l.x) && length(l.b) == size(d, 2) && cfm_apart(d, l.b) ? cfm_cells!(d, l) : d
@noinline cfm_a_then_b!(d, l) =
    cfm_apart(d, l.a) && length(l.b) == size(d, 2) && cfm_apart(d, l.b) ? cfm_cells!(d, l) : d
@noinline cfm_no_lengths!(d, l) =
    cfm_apart(d, l.a) && cfm_apart(d, l.x) && cfm_apart(d, l.b) ? cfm_cells!(d, l) : d

cfm_loss(u, f!::F, x, out) where {F} = sum(abs2, f!(out, CFMLazy(view(u, 1:2), x, view(u, 3:4))))

function cfm_grad!(du, dout, u, f!::F, x, out) where {F}
    fill!(du, 0)
    fill!(dout, 0)
    autodiff(Reverse, Const(cfm_loss), Active, Duplicated(u, du), Const(f!), Const(x), Duplicated(out, dout))
    return nothing
end

# Bytes a warm call allocates.
function cfm_bytes(g!::G, args::Vararg{Any, N}) where {G, N}
    g!(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(g!(args...)))
    end
    return best
end

function cfm_expected(u, x)
    R = 2 .* (u[1:2]' .+ x .* u[3:4]')
    return vcat(vec(sum(R; dims = 1)), vec(sum(x .* R; dims = 1)))
end

@testset "Const vector beside views whose overlap is checked: $f!" for f! in (
        cfm_unchecked!, cfm_all_checked!, cfm_x_then_b!, cfm_a_then_b!, cfm_no_lengths!,
    )
    for n in (5, 50)
        u, x, out = [0.3, -0.2, 0.7, 1.1], collect(range(-1.0, 1.0; length = n)), zeros(n, 2)
        x0 = copy(x)
        du, dout = zero(u), zero(out)
        @test cfm_bytes(cfm_grad!, du, dout, u, f!, x, out) == 0
        @test du ≈ cfm_expected(u, x) rtol = 1.0e-10
        @test x == x0
        # Forward gives the same derivative.
        fwd = autodiff(
            Forward, Const(cfm_loss), Duplicated(u, [1.0, 0.0, 0.0, 0.0]), Const(f!), Const(x),
            Duplicated(out, zero(out)),
        )
        @test only(fwd) ≈ cfm_expected(u, x)[1] rtol = 1.0e-10
    end
end

# The array is temporary storage for differentiated values: the program is refused with and
# without the checks that make LLVM merge the addresses, and is not differentiated wrongly.
@inline function cfm_through_x!(d, l)
    @inbounds for i in eachindex(l.x)
        l.x[i] = l.a[1] * i + l.b[2]
    end
    @inbounds for j in axes(d, 2), i in axes(d, 1)
        d[i, j] = l.x[i] * l.b[j]
    end
    return d
end
@noinline cfm_storage!(d, l) = cfm_through_x!(d, l)
@noinline cfm_storage_x_then_b!(d, l) =
    cfm_apart(d, l.x) && length(l.b) == size(d, 2) && cfm_apart(d, l.b) ? cfm_through_x!(d, l) : d
@noinline function cfm_storage_all_checked!(d, l)
    ok = length(l.a) == size(d, 2) && cfm_apart(d, l.a) && length(l.x) == size(d, 1) &&
        cfm_apart(d, l.x) && length(l.b) == size(d, 2) && cfm_apart(d, l.b)
    return ok ? cfm_through_x!(d, l) : d
end

@testset "Const vector used as temporary storage still raises: $f!" for f! in (
        cfm_storage!, cfm_storage_x_then_b!, cfm_storage_all_checked!,
    )
    u, out = [0.3, -0.2, 0.7, 1.1], zeros(5, 2)
    @test_throws CFMStorageError cfm_grad!(zero(u), zero(out), u, f!, ones(5), out)
end

# One array passed as both `Const` and `Duplicated` keeps the derivative that flows through
# the `Duplicated` argument.
@testset "One array as Const and Duplicated: $f!" for f! in (cfm_unchecked!, cfm_all_checked!, cfm_x_then_b!)
    u, out = [0.3, -0.2, 0.7, 1.1], zeros(4, 2)
    du = zero(u)
    cfm_grad!(du, zero(out), u, f!, u, out)
    @test du ≈ cfm_expected(u, u) rtol = 1.0e-10
end

# `c ? s.p : s.q` with two active fields, beside a `Const` one, and with two `Const` ones.
struct CFMThree{P, Q}
    p::P
    q::P
    r::Q
end
@noinline function cfm_pick(s, k)
    v = k > 2 ? s.p : s.q
    t = 0.0
    @inbounds for i in eachindex(v, s.r)
        t += v[i] * s.r[i]
    end
    return t
end
cfm_pick_active(u, k, x, y) = cfm_pick(CFMThree(u, y, x), k)^2
cfm_pick_const(u, k, x, y) = cfm_pick(CFMThree(x, y, u), k)^2
cfm_pick_both(u, k, x, y) = cfm_pick(CFMThree(u, 2 .* u, x), k)^2

function cfm_pick_grad!(du, f::F, u, k, x, y) where {F}
    fill!(du, 0)
    autodiff(Reverse, Const(f), Active, Duplicated(u, du), Const(k), Const(x), Const(y))
    return nothing
end

@testset "One of two fields picked at run time: k = $k" for k in (1, 5)
    for n in (4, 400)
        u, x, y = sin.(1.0:n), cos.(1.0:n), cos.(2.0:(n + 1.0))
        du = zero(u)
        @test cfm_bytes(cfm_pick_grad!, du, cfm_pick_const, u, k, x, y) == 0
        v = k > 2 ? x : y
        @test du ≈ 2 * sum(v .* u) .* v rtol = 1.0e-10
        cfm_pick_grad!(du, cfm_pick_both, u, k, x, y)
        c = k > 2 ? 1 : 2
        @test du ≈ 2 * c^2 * sum(u .* x) .* x rtol = 1.0e-10
    end
end

# The proof on IR of these shapes, whatever Julia and LLVM make of the programs above.
# `@kernel_<name>(active, base, other, c, n)` stores `base` (`Const`) at 0, `active` at 8 and
# `other` (`Const`) at 16 of a slot, reads each of the three arrays, and then loads through a
# merge of addresses.
function merge_ir(typed::Bool)
    obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    objp = typed ? "{} addrspace(10)**" : "ptr"
    data = typed ? "double addrspace(13)*" : "ptr addrspace(13)"
    datap = typed ? "double addrspace(13)* addrspace(11)*" : "ptr addrspace(11)"
    slot = "[3 x $obj]"
    slotp = typed ? "$slot*" : "ptr"
    # Reads the first element of the array at the address `p`.
    element(p, id) = """
      %v$id = load $obj, $objp $p, align 8
      %va$id = addrspacecast $obj %v$id to $datap
      %vd$id = load $data, $datap %va$id, align 8
      %x$id = load double, $data %vd$id, align 8
    """
    read(p) = element(p, "") * "  ret double %x\n"
    kernel(name, body) = """
    define double @kernel_$name($obj %active, $obj %base, $obj %other, i1 %c, i64 %n) {
    top:
      %slot = alloca $slot, align 8
      %s0 = getelementptr inbounds $slot, $slotp %slot, i64 0, i64 0
      %s1 = getelementptr inbounds $slot, $slotp %slot, i64 0, i64 1
      %s2 = getelementptr inbounds $slot, $slotp %slot, i64 0, i64 2
      store $obj %base, $objp %s0, align 8
      store $obj %active, $objp %s1, align 8
      store $obj %other, $objp %s2, align 8
    $(prod(element("%s$i", "$i") for i in 0:2))
    $body
    }
    """
    join_sides(a, b) = """
      br i1 %c, label %left, label %right
    left:
      %l = getelementptr inbounds $slot, $slotp %slot, i64 0, i64 $a
      br label %join
    right:
      %r = getelementptr inbounds $slot, $slotp %slot, i64 0, i64 $b
      br label %join
    join:
      %p = phi $objp [ %l, %left ], [ %r, %right ]
    """
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    declare $objp @elsewhere()

    define internal double @reader($objp %q) {
    top:
    $(read("%q"))
    }

    ; Both sides are one address.
    $(kernel("same_constant", join_sides(0, 0) * read("%p")))
    $(kernel("same_active", join_sides(1, 1) * read("%p")))
    ; Two fields.
    $(kernel("two_constant", join_sides(0, 2) * read("%p")))
    $(kernel("constant_and_active", join_sides(0, 1) * read("%p")))
    $(kernel("select", "  %p = select i1 %c, $objp %s0, $objp %s2\n" * read("%p")))
    ; A merge of merges.
    $(kernel("nested", join_sides(0, 0) * "  %o = select i1 %c, $objp %p, $objp %s2\n" * read("%o")))
    ; Passed on to a function.
    $(
        kernel(
            "passed", join_sides(0, 2) * """
                      %x = call double @reader($objp %p)
                      ret double %x
                """
        )
    )
    ; The other side is memory the proof does not follow.
    $(
        kernel(
            "elsewhere", """
                  %e = call $objp @elsewhere()
                  %p = select i1 %c, $objp %s0, $objp %e
            """ * read("%p")
        )
    )
    ; A loop that moves the address.
    $(
        kernel(
            "moving", """
                  br label %loop
                loop:
                  %p = phi $objp [ %s0, %top ], [ %next, %loop ]
                  %i = phi i64 [ 0, %top ], [ %i1, %loop ]
                  %i1 = add i64 %i, 1
                  %next = getelementptr inbounds $obj, $objp %p, i64 1
                  %done = icmp eq i64 %i1, %n
                  br i1 %done, label %exit, label %loop
                exit:
            """ * read("%p")
        )
    )
    ; A loop that keeps it.
    $(
        kernel(
            "kept", """
                  br label %loop
                loop:
                  %p = phi $objp [ %s0, %top ], [ %p, %loop ]
                  %i = phi i64 [ 0, %top ], [ %i1, %loop ]
                  %i1 = add i64 %i, 1
                  %done = icmp eq i64 %i1, %n
                  br i1 %done, label %exit, label %loop
                exit:
            """ * read("%p")
        )
    )
    ; An active pointer is stored through the merge.
    $(
        kernel(
            "stored", join_sides(0, 2) * """
                      store $obj %active, $objp %p, align 8
                """ * read("%s0")
        )
    )
    ; The array is written.
    $(
        kernel(
            "written", join_sides(0, 0) * """
                      %w = load $obj, $objp %p, align 8
                      %wa = addrspacecast $obj %w to $datap
                      %wd = load $data, $datap %wa, align 8
                      store double 1.0, $data %wd, align 8
                """ * read("%s0")
        )
    )
    """
end

# Which of the stores of `base`, `active` and `other` into the slot the proof tags as stores of
# constant data (`CONSTANT_FIELD_STORE`) in `@kernel_<name>`.
function merge_tagged(mod, name)
    f = mod.functions["kernel_$name"]
    act = Enzyme.API.CDIFFE_TYPE[
        Enzyme.API.DFT_DUP_ARG, Enzyme.API.DFT_CONSTANT, Enzyme.API.DFT_CONSTANT,
        Enzyme.API.DFT_CONSTANT, Enzyme.API.DFT_CONSTANT,
    ]
    Enzyme.Compiler.mark_constant_fields!(mod, f, act)
    stores = [inst for inst in first(f.blocks).instructions if isa(inst, LLVM.StoreInst)]
    return Tuple(haskey(st.metadata, Enzyme.Compiler.CONSTANT_FIELD_STORE) for st in stores[1:3])
end

@testset "Constant fields of a slot whose addresses are merged" begin
    @testset "typed pointers: $typed" for typed in (true, false)
        LLVM.Context() do ctx
            typed == LLVM.supports_typed_pointers(ctx) || return
            # Each kernel in a module of its own: the proof tags the shared reader.
            @testset "$name" for (name, base, other) in (
                    ("same_constant", true, true), ("same_active", true, true),
                    ("two_constant", true, true), ("constant_and_active", false, true),
                    ("select", true, true), ("nested", true, true), ("passed", true, true),
                    ("elsewhere", false, false), ("moving", false, false), ("kept", true, true),
                    ("stored", false, false), ("written", false, true),
                )
                mod = parse(LLVM.Module, merge_ir(typed))
                @test LLVM.verify(mod) === nothing
                @test merge_tagged(mod, name) == (base, false, other)
                @test LLVM.verify(mod) === nothing
            end
        end
    end
end
