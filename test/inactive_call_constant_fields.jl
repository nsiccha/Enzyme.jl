using Enzyme, LLVM, Test
using Enzyme: EnzymeRules

# A `Const` array beside active data in a struct, whose pointer also reaches a call
# Enzyme never differentiates.
#
# A ReactiveKernels cell factor differentiates a vararg callable with `Const`
# contexts. The callable keeps its contexts in a stack slot, which survives because an
# inline tuple of one context is passed by reference to an error path, and reads the
# `Const` packed point back from the slot past its safepoint. It checks the length of
# that point with a function that has an `EnzymeRules.inactive` rule, then reads an
# overlay of the point and its active coordinates, and passes a `view` of the overlay
# to a function Julia does not inline. The view's stack slot holds the overlay's
# `Const` array, so Enzyme needs a shadow for it there. The constant-field proof gives
# the field the array itself as its shadow once it shows that the field only holds
# constant data that is only read. The call to the input check, a function outside the
# module, made it give the field up, although libEnzyme never differentiates that call
# and the pointer does not outlive it. Static Reverse then made a zero-filled copy of
# the whole packed point on every call (snag first-order-reve-a2566acf). See
# `inactive_call_arguments` in src/compiler/constant_fields.jl.
#
# Whether Julia keeps that slot depends on how it optimizes the whole callable, so the
# first testset runs the proof on IR of that shape; the second checks derivatives of a
# Julia function that calls such a check.

# `@kernel_<name>(active, base, n)`: `base` (`Const`) goes into a tuple slot, is read
# back past a fence, passed to `@<callee>`, and stored beside `active` into a view's
# slot that an internal function reads. `@<slot_callee>` receives the view's slot itself.
function inactive_call_ir(typed::Bool)
    obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    objp = typed ? "{} addrspace(10)**" : "ptr"
    data = typed ? "double addrspace(13)*" : "ptr addrspace(13)"
    datap = typed ? "double addrspace(13)* addrspace(11)*" : "ptr addrspace(11)"
    tuple = "{ $obj, i64 }"
    view = "{ $obj, $obj }"
    tuplep = typed ? "$tuple*" : "ptr"
    viewp = typed ? "$view*" : "ptr"
    viewp11 = typed ? "$view addrspace(11)*" : "ptr addrspace(11)"
    objp11 = typed ? "{} addrspace(10)* addrspace(11)*" : "ptr addrspace(11)"
    kernel(name, callee, slot_callee = nothing) = """
    define double @kernel_$name($obj %active, $obj %base, i64 %n) {
    top:
      %tuple = alloca $tuple, align 8
      %view = alloca $view, align 8
      %tb = getelementptr inbounds $tuple, $tuplep %tuple, i64 0, i32 0
      store $obj %base, $objp %tb, align 8
      fence syncscope("singlethread") seq_cst
      %b = load atomic $obj, $objp %tb unordered, align 8
      $(callee === nothing ? "" : "call void @$callee($obj %b, i64 %n)")
      %v0 = getelementptr inbounds $view, $viewp %view, i64 0, i32 0
      store $obj %b, $objp %v0, align 8
      %v1 = getelementptr inbounds $view, $viewp %view, i64 0, i32 1
      store $obj %active, $objp %v1, align 8
      $(slot_callee === nothing ? "" : "call void @$slot_callee($viewp %view)")
      %vc = addrspacecast $viewp %view to $viewp11
      %r = call double @reader($viewp11 %vc)
      ret double %r
    }
    """
    return """
    source_filename = "start"
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    target triple = "x86_64-linux-gnu"

    ; The `enz_noop` of an `EnzymeRules.inactive` rule.
    declare void @check($obj nocapture readonly, i64) #0
    ; The same rule on a function that keeps its argument.
    declare void @keep($obj readonly, i64) #0
    ; A call libEnzyme differentiates.
    declare void @plain($obj nocapture readonly, i64)
    ; The same rule on functions that receive the slot: one only reads it, one may store
    ; another pointer into it.
    declare void @read_slot($viewp nocapture readonly) #0
    declare void @write_slot($viewp nocapture) #0

    define internal double @reader($viewp11 nocapture readonly %v) {
    top:
      %bp = getelementptr inbounds $view, $viewp11 %v, i64 0, i32 0
      %b = load atomic $obj, $objp11 %bp unordered, align 8
      %bs = addrspacecast $obj %b to $datap
      %bd = load $data, $datap %bs, align 8
      %x = load double, $data %bd, align 8
      %ap = getelementptr inbounds $view, $viewp11 %v, i64 0, i32 1
      %a = load atomic $obj, $objp11 %ap unordered, align 8
      %as = addrspacecast $obj %a to $datap
      %ad = load $data, $datap %as, align 8
      %y = load double, $data %ad, align 8
      %r = fmul double %x, %y
      ret double %r
    }

    $(kernel("checked", "check"))
    $(kernel("kept", "keep"))
    $(kernel("plain", "plain"))
    $(kernel("unchecked", nothing))
    $(kernel("slot_read", nothing, "read_slot"))
    $(kernel("slot_written", nothing, "write_slot"))

    attributes #0 = { "enzyme_inactive" "enzyme_math"="enz_noop" }
    """
end

# Whether the store of `base` into the view's slot is tagged as a constant field
# (`CONSTANT_FIELD_STORE`), after the proof ran on `@kernel_<name>`.
function inactive_call_tagged(mod, name)
    f = mod.functions["kernel_$name"]
    act = Enzyme.API.CDIFFE_TYPE[Enzyme.API.DFT_DUP_ARG, Enzyme.API.DFT_CONSTANT, Enzyme.API.DFT_CONSTANT]
    Enzyme.Compiler.mark_constant_fields!(mod, f, act)
    stores = [inst for bb in f.blocks for inst in bb.instructions if isa(inst, LLVM.StoreInst)]
    base_store = only(st for st in stores if st.operands[1] isa LLVM.LoadInst)
    return haskey(base_store.metadata, Enzyme.Compiler.CONSTANT_FIELD_STORE)
end

@testset "Constant fields whose pointer reaches a call Enzyme does not differentiate" begin
    @testset "typed pointers: $typed" for typed in (true, false)
        LLVM.Context() do ctx
            typed == LLVM.supports_typed_pointers(ctx) || return
            # Each kernel in a module of its own: the proof tags the shared reader.
            for (name, want) in (
                    ("checked", true), ("unchecked", true), ("kept", false), ("plain", false),
                    ("slot_read", true), ("slot_written", false),
                )
                mod = parse(LLVM.Module, inactive_call_ir(typed))
                @test LLVM.verify(mod) === nothing
                @test inactive_call_tagged(mod, name) == want
                @test LLVM.verify(mod) === nothing
            end
        end
    end
end

struct ICOverlay{B, A, I} <: AbstractVector{Float64}
    base::B
    active::A
    slots::I
end
Base.size(p::ICOverlay) = size(p.base)
Base.IndexStyle(::Type{<:ICOverlay}) = IndexLinear()
@inline function Base.getindex(p::ICOverlay, j::Int)
    @boundscheck checkbounds(p.base, j)
    s = @inbounds p.slots[j]
    return iszero(s) ? @inbounds(p.base[j]) : @inbounds(p.active[s])
end

# Reads only the length of the packed point.
@noinline function ic_check(base::Vector{Float64}, n::Int)
    length(base) == n || throw(DimensionMismatch("a packed point of length $(length(base)), not $n"))
    return nothing
end
EnzymeRules.inactive(::typeof(ic_check), args...) = nothing

# Keeps the packed point, so the pointer outlives the call.
const IC_KEPT = Ref{Any}(nothing)
@noinline function ic_keep(base::Vector{Float64}, n::Int)
    length(base) == n || throw(DimensionMismatch("a packed point of length $(length(base)), not $n"))
    IC_KEPT[] = base
    return nothing
end
EnzymeRules.inactive(::typeof(ic_keep), args...) = nothing

@noinline function ic_window(v)
    s = 0.0
    for x in v
        s += x * x
    end
    return s
end

struct ICCall{K} end
ic_guard(::ICCall{:checked}, base, n) = ic_check(base, n)
ic_guard(::ICCall{:kept}, base, n) = ic_keep(base, n)
ic_guard(::ICCall{:unchecked}, base, n) = nothing
function (c::ICCall)(u, contexts::Vararg{Any, N}) where {N}
    base, slots, rows, n = contexts
    ic_guard(c, base, n)
    p = ICOverlay(base, u, slots)
    return p[1] * p[2] + ic_window(view(p, rows))
end

function ic_reverse(mode, c, u, base, slots, rows)
    du = zero(u)
    autodiff(mode, Const(c), Active, Duplicated(u, du), Const(base), Const(slots), Const(rows), Const(length(base)))
    return du
end

# Bytes a warm gradient allocates.
function ic_alloc(c, u, base, slots, rows)
    ic_reverse(Reverse, c, u, base, slots, rows)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(ic_reverse(Reverse, c, u, base, slots, rows)))
    end
    return best
end

@testset "Derivatives through a call Enzyme does not differentiate" begin
    T = 10_000
    base = collect(0.001 .* (1:T))
    slots = zeros(Int32, T)
    for (k, j) in enumerate((1, 2, 7, 9, 4000))
        slots[j] = k
    end
    u = [0.5, -1.5, 2.0, 0.25, 3.0]
    base0, slots0 = copy(base), copy(slots)
    # Rows read from the active coordinates only, and rows that also read `base`.
    @testset "$(K), rows $(rows)" for K in (:checked, :kept, :unchecked), rows in ([7, 9, 4000], [7, 8, 4000])
        c = ICCall{K}()
        want = ic_reverse(set_runtime_activity(Reverse), c, u, base, slots, rows)
        @test want[1] == u[2] && want[2] == u[1]
        @test want[3] == 2 * u[3]
        @test want[5] == 2 * u[5]
        @test ic_reverse(Reverse, c, u, base, slots, rows) == want
        @test base == base0 && slots == slots0
        n = length(base)
        @test autodiff(ReverseWithPrimal, Const(c), Active, Duplicated(u, zero(u)), Const(base), Const(slots), Const(rows), Const(n))[2] ≈ c(u, base, slots, rows, n)
        v = collect(range(0.5, 1.5; length = length(u)))
        @test autodiff(Forward, Const(c), Duplicated(u, v), Const(base), Const(slots), Const(rows), Const(n))[1] ≈ sum(want .* v)
        d1, d2 = zero(u), zero(u)
        autodiff(Reverse, Const(c), Active, BatchDuplicated(u, (d1, d2)), Const(base), Const(slots), Const(rows), Const(n))
        @test d1 == want && d2 == want
        fwd, rev = autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(c)}, Active, Duplicated{typeof(u)},
            Const{typeof(base)}, Const{typeof(slots)}, Const{typeof(rows)}, Const{Int},
        )
        ds = zero(u)
        tape, prim, _ = fwd(Const(c), Duplicated(u, ds), Const(base), Const(slots), Const(rows), Const(n))
        rev(Const(c), Duplicated(u, ds), Const(base), Const(slots), Const(rows), Const(n), 1.0, tape)
        @test ds == want
        @test prim ≈ c(u, base, slots, rows, n)
        @test base == base0 && slots == slots0
        if K !== :kept
            # No copy of `base` per call: runtime activity makes none either.
            @test ic_alloc(c, u, base, slots, rows) < sizeof(base) ÷ 10
        end
    end
    # The check still runs in the derivative.
    @test_throws DimensionMismatch autodiff(
        Reverse, Const(ICCall{:checked}()), Active, Duplicated(u, zero(u)),
        Const(base), Const(slots), Const([7]), Const(T + 1),
    )
end
