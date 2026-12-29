using Enzyme, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# A method that is not inlined and collects its operands with `args::Vararg` copies each view among
# them into the tuple `args`, a stack slot. Where the address of that view goes to a call, such as
# `copy(args[1])` on a branch, the reverse pass needs the slot, and it and its shadow were made
# Julia objects on Julia 1.10: 128 bytes per call. The function reads the view it was passed instead
# (repair `argument_copies`).

module ArgumentCopies

    fits(c, A) = axes(c) == axes(A)
    @inline function fill_from!(c, A)
        for i in eachindex(c, A)
            @inbounds c[i] = A[i]
        end
        return c
    end
    @inline function multiply!(c, A, B)
        for i in eachindex(c, A, B)
            @inbounds c[i] = A[i] * B[i]
        end
        return c
    end
    @inline function scale!(c, A, r)
        for i in eachindex(c, A)
            @inbounds c[i] = A[i] * r
        end
        return c
    end
    function total(r)
        s = 0.0
        for i in eachindex(r)
            @inbounds s += r[i]^2
        end
        return s
    end

    # Each copies `A` into `c`, or returns another array if `c` does not fit.
    @noinline function collected(c, args::Vararg{Any, N}) where {N}
        A = args[1]
        return fits(c, A) ? fill_from!(c, A) : copy(A)
    end
    @noinline positional(c, A) = fits(c, A) ? fill_from!(c, A) : copy(A)
    @noinline function collected_product(c, args::Vararg{Any, N}) where {N}
        A, B = args
        return fits(c, A) ? multiply!(c, A, B) : copy(A) .* copy(B)
    end
    @noinline positional_product(c, A, B) = fits(c, A) ? multiply!(c, A, B) : copy(A) .* copy(B)
    @noinline function collected_scaled(c, args::Vararg{Any, N}) where {N}
        A, r = args
        return fits(c, A) ? scale!(c, A, r) : copy(A) .* r
    end
    @noinline positional_scaled(c, A, r) = fits(c, A) ? scale!(c, A, r) : copy(A) .* r

    # Writes to its second operand on the way.
    @noinline function collected_scratch(c, args::Vararg{Any, N}) where {N}
        A, W = args
        fits(c, A) || return copy(A) .+ copy(W)
        fill_from!(W, A)
        return fill_from!(c, W)
    end
    @noinline function positional_scratch(c, A, W)
        fits(c, A) || return copy(A) .+ copy(W)
        fill_from!(W, A)
        return fill_from!(c, W)
    end
    scratch(f::F, X, c, W) where {F} = total(f(c, columns(X), columns(W)))

    columns(X) = view(X, :, 1:2)
    rows(X) = view(X, 1:2, :)
    later_columns(X) = view(X, :, 2:3)

    @noinline function take_rows!(out, x, indices)
        rows, cols = indices
        k = 0
        for j in 1:length(cols), i in eachindex(rows)
            @inbounds out[k += 1] = x[rows[i], j]
        end
        return out
    end
    @noinline gather_rows!(out, x, rows) = take_rows!(out, x, Base.to_indices(x, (rows, :)))
    row_sum!(out, x, rows) = sum(abs2, gather_rows!(out, x, rows))

    # Each passes the first two fields of its argument on as a record of its own. That record ends
    # in padding, and there the argument has its next number, `s`.
    struct Head{A, B}
        x::A
        a::B
    end
    struct Whole{A, B, C}
        x::A
        a::B
        s::C
    end
    @inline function misfit(x::AbstractVector, a)
        r = 0.0
        @inbounds for e in x
            r += abs2(Float64(e) - Float64(a))
        end
        return r
    end
    @inline misfit(x::Number, a) = abs2(Float64(x) - Float64(a))
    @noinline misfit(p::Tuple) = misfit(p[1], p[2])
    @noinline misfit(p::Head) = misfit(p.x, p.a)
    head(t::Tuple) = (t[1], t[2])
    head(t::Whole) = Head(t.x, t.a)
    last_number(t::Tuple) = t[3]
    last_number(t::Whole) = t.s
    @noinline function added(t)
        l = log(last_number(t))
        p = misfit(head(t))
        return oftype(l, p) - l
    end
    @noinline multiplied(t) = misfit(head(t)) * Float64(last_number(t)) + log(Float64(last_number(t)))
    @noinline function on_one_path(t)
        l = log(last_number(t))
        return misfit(head(t)) > 0 ? -l : last_number(t)^2
    end

    one(f::F, part::P) where {F, P} = (X, c) -> total(f(c, part(X)))
    product(f::F, part::P, other::Q) where {F, P, Q} = (X, c) -> total(f(c, part(X), other(X)))
    scaled(f::F, part::P) where {F, P} = (X, c) -> total(f(c, part(X), 1.5))
    # A view per iteration, each of which the reverse pass needs again.
    function looped(f::F) where {F}
        return function (X, c)
            s = 0.0
            for j in 1:(size(X, 2) - 1)
                s += j * total(f(c, view(X, :, j:(j + 1))))
            end
            return s
        end
    end

end # module

const AC = ArgumentCopies

function ac_gradient!(f::F, X, dX, c, dc) where {F}
    Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(X, dX), Duplicated(c, dc))
    return nothing
end
ac_bytes(f::F, args::Vararg{Any, N}) where {F, N} = @allocated ac_gradient!(f, args...)

# The bytes a warm gradient allocates, over several gradients that must all be right.
function ac_check(f::F, c) where {F}
    X = [sin(1.0 * i + 3.0 * j) for i in 1:5, j in 1:4]
    expected = map(eachindex(X)) do i
        up, down = copy(X), copy(X)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        (f(up, copy(c)) - f(down, copy(c))) / 2.0e-6
    end
    dX, dc = zero(X), zero(c)
    bytes = 0
    for _ in 1:3
        fill!(dX, 0.0)
        fill!(dc, 0.0)
        bytes = ac_bytes(f, X, dX, c, dc)
        @test vec(dX) ≈ expected rtol = 1.0e-6
    end
    return bytes
end

@testset "the repair is registered" begin
    @test Enzyme.has_dogfood_repair(:argument_copies)
    @test Enzyme.has_dogfood_repair(:partial_argument_copies)
end

# On Julia 1.12 and 1.13 the second word of the index tuple comes from size(x, 2).
# Passing both sizes of x as the tuple made the first size conflict with the
# pointer to the row indices, which Julia passes separately.
@testset "Reverse through rows of a reshaped view" begin
    raw = collect(0.0:7.0)
    draw = zero(raw)
    x = reshape(view(raw, 2:7), 3, 2)
    dx = reshape(view(draw, 2:7), 3, 2)
    rows = [3, 1, 3, 2]
    out = zeros(4, 2)
    Enzyme.autodiff(Reverse, AC.row_sum!, Active, Duplicated(out, zero(out)), Duplicated(x, dx), Const(rows))
    @test out == x[rows, :]
    @test draw == [0, 2, 4, 12, 8, 10, 24, 0]
    @test raw == collect(0.0:7.0)
end

# Only the bytes before the padding are copied into the record that is passed on. With the address
# of the whole argument in its place, the callee had the number `s` in its padding, and the slope of
# `s` was 0 without an error, or Reverse stopped.
@testset "a number behind the part that is passed on keeps its slope" begin
    number(x) = x isa AbstractFloat ? Active(x) : Const(x)
    # The slopes of `f` at (x, a, s) in all that is active, beside the exact ones.
    function check(f::F, wrap::W, x, a, s; constant = false) where {F, W}
        g(x, a, s) = f(wrap(x, a, s))
        misfit = sum(abs2, Float64.(x) .- Float64(a))
        weight, last = f === AC.added ? (1.0, -1 / Float64(s)) :
            f === AC.multiplied ? (Float64(s), misfit + 1 / Float64(s)) : (0.0, -1 / Float64(s))
        dx = 2 * weight .* (Float64.(x) .- Float64(a))
        shadow = x isa Vector ? zero(x) : nothing
        first = x isa Vector ? (constant ? Const(copy(x)) : Duplicated(copy(x), shadow)) : number(x)
        slopes = Enzyme.autodiff(Reverse, Const(g), Active, first, number(a), number(s))[1]
        tolerance = 8 * max(eps(typeof(s)), eps(Float32))
        @test slopes[3] ≈ last rtol = tolerance
        a isa AbstractFloat && @test slopes[2] ≈ -sum(dx) rtol = tolerance atol = tolerance
        x isa Vector && !constant && @test shadow ≈ dx rtol = tolerance
        x isa AbstractFloat && @test slopes[1] ≈ dx rtol = tolerance
        return nothing
    end
    tuple3(x, a, s) = (x, a, s)
    @testset "$f" for f in (AC.added, AC.multiplied, AC.on_one_path)
        x = Float32[0.1, -0.2, 0.3, 1.4]
        @testset "an array first, $T" for T in (Float32, Float64)
            check(f, tuple3, T.(x), T(0.3), T(1.5))
            check(f, tuple3, T.(x), T(0.3), T(1.5); constant = true)
        end
        @testset "a struct" begin
            check(f, AC.Whole, x, 0.3f0, 1.5f0)
        end
        @testset "a number first: $(typeof(first))" for first in (2, 2.0)
            check(f, tuple3, first, 0.3f0, 1.5f0)
        end
        @testset "$(typeof(a)) in the middle" for a in (Int32(3), true)
            check(f, tuple3, x, a, 1.5f0)
        end
        @testset "$(typeof(s)) last" for s in (Float16(1.5), 1.5)
            check(f, tuple3, x, 0.3f0, s)
        end
    end
end

@testset "a warm gradient does not allocate a copy of a view" begin
    @testset "$f" for f in (AC.collected, AC.positional)
        @test ac_check(AC.one(f, AC.columns), zeros(5, 2)) == 0
        @test ac_check(AC.one(f, AC.rows), zeros(2, 4)) == 0
        @test ac_check(AC.one(f, identity), zeros(5, 4)) == 0
        @test ac_check(AC.looped(f), zeros(5, 2)) == 0
    end
    @testset "$f" for f in (AC.collected_product, AC.positional_product)
        # Two views, the same one twice, and a view beside an array.
        @test ac_check(AC.product(f, AC.columns, AC.later_columns), zeros(5, 2)) == 0
        @test ac_check(AC.product(f, AC.columns, AC.columns), zeros(5, 2)) == 0
    end
    @testset "$f" for f in (AC.collected_scaled, AC.positional_scaled)
        @test ac_check(AC.scaled(f, AC.columns), zeros(5, 2)) == 0
    end
end

@testset "the gradient is right where the call is made" begin
    # A buffer of the wrong size.
    short = zeros(1, 1)
    @testset "$f" for f in (AC.collected, AC.positional)
        ac_check(AC.one(f, AC.columns), short)
        ac_check(AC.one(f, AC.rows), short)
        ac_check(AC.looped(f), short)
    end
    ac_check(AC.product(AC.collected_product, AC.columns, AC.later_columns), short)
    ac_check(AC.scaled(AC.collected_scaled, AC.columns), short)
end

# What an active value is stored into cannot be `Const`. The error must not get lost where the
# method reads the array from its argument.
@testset "a constant operand that is written to raises its error" begin
    X = [sin(1.0 * i + 3.0 * j) for i in 1:5, j in 1:4]
    c = zeros(5, 2)
    gradient!(f, W) = Enzyme.autodiff(
        Reverse, Const(AC.scratch), Active, Const(f), Duplicated(X, zero(X)), Duplicated(c, zero(c)), W,
    )
    @testset "$f" for f in (AC.collected_scratch, AC.positional_scratch)
        @test_throws Compiler.EnzymeRuntimeActivityError gradient!(f, Const(zero(X)))
        dX = zero(X)
        Enzyme.autodiff(
            Reverse, Const(AC.scratch), Active, Const(f), Duplicated(X, dX), Duplicated(c, zero(c)),
            Duplicated(zero(X), zero(X)),
        )
        @test dX == [j <= 2 ? 2 * X[i, j] : 0.0 for i in 1:5, j in 1:4]
    end
end

# The pass on small modules: which copies it drops, and which slots are left.

const AC_TYPED_POINTERS = LLVM.version() < v"17"
ac_pointer(pointee, space = 0) =
    (AC_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (AC_TYPED_POINTERS ? "*" : "")
ac_suffix(space) = AC_TYPED_POINTERS ? "p$(space)i8" : "p$space"

const AC_OBJECT = ac_pointer("{}", 10)
const AC_RECORD = "{ $AC_OBJECT, double, i64 }"
const AC_FIELDS = (AC_OBJECT, "double", "i64")
const AC_REFERENCE = ac_pointer(AC_RECORD, 11)
const AC_BYREF = "nocapture noundef nonnull readonly align 8 dereferenceable(24) " *
    "\"enzymejl_parmtype_ref\"=\"$(UInt(Compiler.GPUCompiler.BITS_REF))\" \"enzyme_pointee_size\"=\"24\""

# Copies the fields of the argument `from` into the element `at` of the slot.
function ac_copy(from, at; fields = 0:2, source = identity)
    return join(
        map(fields) do i
            T = AC_FIELDS[i + 1]
            """
            %$from.from.$i = getelementptr inbounds $AC_RECORD, $AC_REFERENCE %$from, i64 0, i32 $(source(i))
            %$from.value.$i = load $T, $(ac_pointer(T, 11)) %$from.from.$i, align 8
            store $T %$from.value.$i, $(ac_pointer(T)) %field.$at.$i, align 8
            """
        end,
    )
end

# `f` copies its argument `a` into a slot for two records, and its argument `b` behind it if
# `second` does. Then it calls `use` and returns a number from the slot.
function ac_module(;
        attributes = AC_BYREF, first = ac_copy("a", 0), second = "", between = "",
        use = "call void @reads($AC_REFERENCE nocapture readonly %passed)",
        load = "%read = load double, $(ac_pointer("double")) %field.0.1, align 8\nret double %read",
    )
    i8, i8_11 = ac_pointer("i8"), ac_pointer("i8", 11)
    bytes(name, value, T, space) = AC_TYPED_POINTERS ? "%$name = bitcast $T %$value to $(ac_pointer("i8", space))" :
        "%$name = getelementptr i8, $T %$value, i64 0"
    slot = "[2 x $AC_RECORD]"
    fields = join(
        "%field.$at.$i = getelementptr inbounds $slot, $(ac_pointer(slot)) %slot, i64 0, i64 $at, i32 $i\n" for at in 0:1 for i in 0:2
    )
    return """
    declare void @reads($AC_REFERENCE nocapture readonly "enzyme_pointee_size"="24")
    declare void @reads_stack($(ac_pointer(AC_RECORD)) nocapture readonly "enzyme_pointee_size"="24")
    declare void @reads_on($AC_REFERENCE nocapture readonly)
    declare void @reads_number($(ac_pointer("double", 11)) nocapture readonly "enzyme_pointee_size"="8")
    declare void @writes($AC_REFERENCE nocapture "enzyme_pointee_size"="24")
    declare void @keeps($AC_REFERENCE readonly "enzyme_pointee_size"="24")
    declare void @throws($AC_REFERENCE nocapture readonly "enzyme_pointee_size"="24") noreturn
    declare void @llvm.memcpy.$(ac_suffix(0)).$(ac_suffix(11)).i64($i8, $i8_11, i64, i1)
    declare void @llvm.memcpy.$(ac_suffix(0)).$(ac_suffix(0)).i64($i8, $i8, i64, i1)

    define double @f($AC_REFERENCE $attributes %a, $AC_REFERENCE $AC_BYREF %b, double %y, i64 %n, i1 %flag) {
    top:
      %slot = alloca $slot, align 8
      %out = alloca [24 x i8], align 8
      $fields
      %record = getelementptr inbounds $slot, $(ac_pointer(slot)) %slot, i64 0, i64 0
      %other = getelementptr inbounds $slot, $(ac_pointer(slot)) %slot, i64 0, i64 1
      %passed = addrspacecast $(ac_pointer(AC_RECORD)) %record to $AC_REFERENCE
      %passed.b = addrspacecast $(ac_pointer(AC_RECORD)) %other to $AC_REFERENCE
      %passed.number = addrspacecast $(ac_pointer("double")) %field.0.1 to $(ac_pointer("double", 11))
      $(bytes("bytes", "record", ac_pointer(AC_RECORD), 0))
      $(bytes("bytes.a", "a", AC_REFERENCE, 11))
      $(bytes("bytes.out", "out", ac_pointer("[24 x i8]"), 0))
      $first
      $second
      $between
      $use
      $load
    }
    """
end

# How many copies the pass drops, and whether the slot is left. What it leaves must be valid, and
# read the number from the argument if the slot is gone.
function ac_run(; kwargs...)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ac_module(; kwargs...))
        try
            dropped = Compiler.read_argument_copies!(mod)
            LLVM.verify(mod)
            slot = any(inst -> inst isa LLVM.AllocaInst && inst.name == "slot", mod.functions["f"].entry.instructions)
            return (; dropped, slot), string(mod)
        finally
            LLVM.dispose(mod)
        end
    end
end
ac_drops(; kwargs...) = first(ac_run(; kwargs...)) == (; dropped = 1, slot = false)
ac_keeps(; kwargs...) = first(ac_run(; kwargs...)) == (; dropped = 0, slot = true)

ac_memcpy(to, from, space, len) = "call void @llvm.memcpy.$(ac_suffix(0)).$(ac_suffix(space)).i64(" *
    "$(ac_pointer("i8")) align 8 %$to, $(ac_pointer("i8", space)) align 8 %$from, i64 $len, i1 false)"

@testset "a copy of an argument whose address goes to a call is dropped" begin
    @test ac_drops()
    # Copied as a whole.
    @test ac_drops(; first = ac_memcpy("bytes", "bytes.a", 11, 24))
    # A part of it goes to the call.
    @test ac_drops(; use = "call void @reads_number($(ac_pointer("double", 11)) %passed.number)")
    # And a part is copied on.
    @test ac_drops(; between = ac_memcpy("bytes.out", "bytes", 0, 16))
    # On one path only, and on another to a call that does not return.
    @test ac_drops(;
        between = """
        br i1 %flag, label %error, label %go
        error:
          call void @throws($AC_REFERENCE %passed)
          unreachable
        go:
        """,
    )
    # Each of two operands.
    both = "call void @reads($AC_REFERENCE %passed)\ncall void @reads($AC_REFERENCE %passed.b)"
    @test first(ac_run(; second = ac_copy("b", 1), use = both)) == (; dropped = 2, slot = false)
    # Next to something else in the same slot.
    number = "store double %y, $(ac_pointer("double")) %field.1.1, align 8"
    load = "%read = load double, $(ac_pointer("double")) %field.1.1, align 8\nret double %read"
    @test first(ac_run(; second = number, load)) == (; dropped = 1, slot = true)
end

@testset "a call may read just the part copied into the slot" begin
    middle = ac_copy("a", 0; fields = 1:1)
    @test ac_drops(; first = middle, use = "call void @reads_number($(ac_pointer("double", 11)) %passed.number)")
    @test ac_keeps(; first = middle)
    @test ac_keeps(; first = ac_copy("a", 0; fields = 1:2))
    @test ac_keeps(; first = ac_copy("a", 0; fields = 0:1))
    @test ac_keeps(; first = ac_copy("a", 0; fields = (0, 2)), load = "ret double %y")
    @test ac_drops(; first = ac_copy("a", 0; fields = (2, 1, 0)))
end

@testset "the call is not promised more than the argument has" begin
    # The slot has 48 bytes from there on, the argument 24.
    result, ir = ac_run(; use = "call void @reads($AC_REFERENCE nocapture readonly align 16 dereferenceable(48) %passed)")
    @test result == (; dropped = 1, slot = false)
    @test !occursin("dereferenceable(48)", ir) && !occursin("align 16", ir)
    @test occursin(r"call void @reads\(.*dereferenceable\(24\)", ir)
end

@testset "a slot that may hold something else stays" begin
    # A field is written again, or comes from another place in the argument.
    @test ac_keeps(; between = "store double %y, $(ac_pointer("double")) %field.0.1, align 8")
    @test ac_keeps(; first = ac_copy("a", 0; fields = 0:1) * "store i64 %n, $(ac_pointer("i64")) %field.0.2, align 8")
    # At a place that is not known.
    @test ac_keeps(;
        between = """
        %somewhere = getelementptr i8, $(ac_pointer("i8")) %bytes, i64 %n
        store i8 1, $(ac_pointer("i8")) %somewhere
        """,
    )
    # The call may write to it, or keep its address.
    @test ac_keeps(; use = "call void @writes($AC_REFERENCE %passed)")
    @test ac_keeps(; use = "call void @keeps($AC_REFERENCE %passed)")
    # It may read on past the copy, to the end of the slot.
    @test ac_keeps(; use = "call void @reads_on($AC_REFERENCE %passed)")
    # The call takes an address of the stack.
    @test ac_keeps(; use = "call void @reads_stack($(ac_pointer(AC_RECORD)) %record)")
    # A volatile load.
    @test ac_keeps(; load = "%read = load volatile double, $(ac_pointer("double")) %field.0.1, align 8\nret double %read")
end

@testset "a slot stays if Julia does not say that the argument is immutable" begin
    @test ac_keeps(; attributes = "nocapture readonly align 8 dereferenceable(24) \"enzyme_pointee_size\"=\"24\"")
    @test ac_keeps(; attributes = replace(AC_BYREF, "readonly " => ""))
    @test ac_keeps(; attributes = replace(AC_BYREF, "parmtype_ref\"=\"$(UInt(Compiler.GPUCompiler.BITS_REF))\"" => "parmtype_ref\"=\"$(UInt(Compiler.GPUCompiler.MUT_REF))\""))
end

@testset "a slot that LLVM takes apart itself stays" begin
    @test ac_keeps(; use = "")
    # Its address only goes to a call that does not return.
    @test ac_keeps(;
        use = """
        br i1 %flag, label %error, label %go
        error:
          call void @throws($AC_REFERENCE %passed)
          unreachable
        go:
        """,
    )
end
