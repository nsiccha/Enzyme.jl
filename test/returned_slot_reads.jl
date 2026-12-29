using Enzyme, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# A function that returns a struct writes it into a stack slot of its caller. Where the reverse pass
# needs a field, it read the field from that slot again, so the slot and its shadow became Julia
# objects, allocated on each call. `copyto!(dest, view(a, inds))` copies the view if it may overlap
# `dest`, and allocated both objects also where it does not (repair `returned_slot_reads`).

module ReturnedSlotReads

    using Enzyme

    gather!(out, a, inds) = (copyto!(out, view(a, inds)); out)
    gathered(a, inds, out) = sum(gather!(out, a, inds))
    squared(a, inds, out) = (@noinline gather!(out, a, inds); sum(abs2, out))

    # The view overlaps its destination, so Julia copies it first.
    function reversed(a, w, out)
        copyto!(out, a)
        copyto!(out, view(out, length(out):-1:1))
        s = 0.0
        for i in eachindex(out, w)
            s += w[i] * out[i]^2
        end
        return s
    end

    # A struct of this module, on a branch or not.
    struct Pair
        a::Vector{Float64}
        b::Vector{Float64}
        n::Int
    end
    @noinline swap(p::Pair) = Pair(p.b, p.a, p.n - 1)
    @noinline function dot!(out, p::Pair)
        for i in 1:p.n
            out[i] = p.a[i] * p.a[i] * p.b[i]
        end
        return nothing
    end
    @noinline function branched!(out, p::Pair, flag)
        dot!(out, flag ? swap(p) : p)
        return nothing
    end
    branched(a, b, out, flag) = (fill!(out, 0.0); branched!(out, Pair(a, b, length(a)), flag); sum(out))

    # A struct with an array that is constant, one that is not, and an active number.
    struct Mixed
        c::Vector{Float64}
        d::Vector{Float64}
        s::Float64
    end
    @noinline scaled(m::Mixed, x) = Mixed(m.c, m.d, m.s * x)
    function mixed(c, d, s, flag)
        m = Mixed(c, d, s)
        flag && (m = scaled(m, s))
        return m.s * m.c[1] * m.d[1]^2 + m.d[2]
    end
    # Only the number is used, and the reverse pass needs none of the values in the slot.
    number_only(c, s) = scaled(Mixed(c, c, s), 2.0).s

    # One with a pointer.
    struct Raw
        a::Vector{Float64}
        p::Ptr{Float64}
        n::Int
    end

    # The reverse pass computes addresses and a factor from the integers of the returned struct.
    struct Window
        a::Vector{Float64}
        n::Int
        lo::Int
    end
    @noinline narrow(w::Window) = Window(w.a, w.n - 1, w.lo + 1)
    @noinline function energy(w::Window, flag)
        q = flag ? narrow(w) : w
        a, i, n = q.a, q.lo, q.n
        return a[i]^3 * a[i + 1]^2 + a[2i - 1]^2 * a[n - i]^3 + a[n * i - n * (i - 1)]^4 * (n * i + 7)
    end
    windowed(x, flag) = x[1] * energy(Window(x, length(x), 1), flag)

    function whole_gradient(x, f, flag)
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx), Const(flag))
        return dx
    end
    function split_gradient(x, f::F, flag) where {F}
        dx = zero(x)
        fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{F}, Active, Duplicated{Vector{Float64}}, Const{Bool})
        tape, _, _ = fwd(Const(f), Duplicated(x, dx), Const(flag))
        rev(Const(f), Duplicated(x, dx), Const(flag), 1.0, tape)
        return dx
    end

end # module

const RSR = ReturnedSlotReads

function rsr_gradient!(f::F, args::Vararg{Any, N}) where {F, N}
    autodiff(Reverse, Const(f), Active, args...)
    return nothing
end
rsr_bytes(f::F, args::Vararg{Any, N}) where {F, N} = @allocated rsr_gradient!(f, args...)

@testset "the repair is registered" begin
    @test Enzyme.has_dogfood_repair(:returned_slot_reads)
end

@testset "a warm gradient through copyto! of a view does not allocate" begin
    @testset "$f, $rows rows" for f in (RSR.gathered, RSR.squared), rows in (3, 200)
        a = [0.11, 0.2, 0.3, 0.4]
        inds = [mod1(i + j, 4) for i in 1:rows, j in 0:1]
        da = zero(a)
        out, dout = zeros(rows, 2), zeros(rows, 2)
        expected = [count(==(k), inds) * (f === RSR.gathered ? 1.0 : 2 * a[k]) for k in eachindex(a)]
        for _ in 1:3
            fill!(da, 0.0)
            fill!(dout, 0.0)
            rsr_gradient!(f, Duplicated(a, da), Const(inds), Duplicated(out, dout))
            @test da ≈ expected
        end
        rsr_bytes(f, Duplicated(a, da), Const(inds), Duplicated(out, dout))
        fill!(dout, 0.0)
        @test rsr_bytes(f, Duplicated(a, da), Const(inds), Duplicated(out, dout)) == 0
    end
end

@testset "the gradient is right where the view overlaps its destination" begin
    a, w = [1.0, -2.0, 3.0, 5.0], [0.5, 2.0, -1.0, 3.0]
    for _ in 1:3
        da = zero(a)
        rsr_gradient!(RSR.reversed, Duplicated(a, da), Const(w), Duplicated(zeros(4), zeros(4)))
        @test da ≈ 2 .* reverse(w) .* a
    end
end

@testset "a struct that a call returns on one of two branches" begin
    a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    for flag in (false, true)
        da, db = zero(a), zero(b)
        out, dout = zeros(3), zeros(3)
        for _ in 1:3
            foreach(Base.Fix2(fill!, 0.0), (da, db, dout))
            rsr_gradient!(RSR.branched, Duplicated(a, da), Duplicated(b, db), Duplicated(out, dout), Const(flag))
            # The swapped struct is one element shorter.
            on = flag ? [1.0, 1.0, 0.0] : ones(3)
            @test da ≈ (flag ? on .* b .^ 2 : 2 .* a .* b)
            @test db ≈ (flag ? on .* 2 .* b .* a : a .^ 2)
        end
        rsr_bytes(RSR.branched, Duplicated(a, da), Duplicated(b, db), Duplicated(out, dout), Const(flag))
        foreach(Base.Fix2(fill!, 0.0), (da, db, dout))
        @test rsr_bytes(RSR.branched, Duplicated(a, da), Duplicated(b, db), Duplicated(out, dout), Const(flag)) == 0
    end
end

@testset "a returned struct with constant and active fields" begin
    c, d = [3.0, 1.0], [2.0, 5.0]
    @testset "flag = $flag" for flag in (false, true)
        s = 1.5
        factor, slope = flag ? (s^2, 2s) : (s, 1.0)
        for _ in 1:3
            dd = zero(d)
            ds = autodiff(Reverse, Const(RSR.mixed), Active, Const(c), Duplicated(d, dd), Active(s), Const(flag))[1][3]
            @test ds ≈ slope * c[1] * d[1]^2
            @test dd ≈ [2 * factor * c[1] * d[1], 1.0]
        end
        @test c == [3.0, 1.0]
    end
end

# libEnzyme drops a slot that nothing needs. The added call may then not use it either ("Illegal replace
# ficticious phi", an `EnzymeInternalError`).
@testset "a returned struct of which only a number is used" begin
    c, s = [3.0, 1.0], 1.5
    @test autodiff(Reverse, RSR.number_only, Active, Const(c), Active(s))[1][2] == 2.0
    ds, value = autodiff(ReverseWithPrimal, RSR.number_only, Active, Const(c), Active(s))
    @test ds[2] == 2.0 && value == 3.0
    dc = zero(c)
    @test autodiff(Reverse, RSR.number_only, Active, Duplicated(c, dc), Active(s))[1][2] == 2.0
    @test iszero(dc)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(RSR.number_only)}, Active, Const{Vector{Float64}}, Active{Float64}
    )
    tape, primal, _ = fwd(Const(RSR.number_only), Const(c), Active(s))
    @test primal == 3.0
    @test rev(Const(RSR.number_only), Const(c), Active(s), 1.0, tape)[1][2] == 2.0
end

# An outer derivative that imports one compiled before takes a field that comes from the tape for active, and
# has no derivative of the arithmetic with it. It gets one compiled without the marks.
@testset "Forward over a stored $gradient, flag = $flag" for gradient in (RSR.whole_gradient, RSR.split_gradient), flag in (false, true)
    x, v = [0.7, 1.1, 1.3, 0.4, 0.9, 1.2], [1.0, -0.5, 0.25, 2.0, -1.0, 0.75]
    h = 1.0e-5
    slope = (gradient(x .+ h .* v, RSR.windowed, flag) .- gradient(x .- h .* v, RSR.windowed, flag)) ./ 2h
    @test gradient(x, RSR.windowed, flag) ≈ RSR.whole_gradient(x, RSR.windowed, flag)
    for mode in (Forward, set_runtime_activity(Forward))
        @test only(autodiff(mode, Const(gradient), Duplicated(x, v), Const(RSR.windowed), Const(flag))) ≈ slope rtol = 1.0e-7
    end
end

# The pass on small modules: which loads it marks.

const RSR_TYPED_POINTERS = LLVM.version() < v"17"
rsr_pointer(pointee, space = 0) =
    (RSR_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (RSR_TYPED_POINTERS ? "*" : "")

const RSR_OBJECT = rsr_pointer("{}", 10)
const RSR_ADDRESS = rsr_pointer("i8")
const RSR_RECORD = "{ $RSR_OBJECT, i64, $RSR_ADDRESS }"
const RSR_SLOT = rsr_pointer(RSR_RECORD)
const RSR_CALLEE = rsr_pointer("void ($RSR_SLOT)")

# What the compiler puts on a function that returns a value of the type `T`.
rsr_returns(T) = "\"enzymejl_rt\"=\"$(UInt(pointer_from_objref(T)))\""

# `f` calls a function that returns a struct in a slot, and reads the slot at `load`.
function rsr_module(;
        attributes = rsr_returns(RSR.Pair),
        fill = "call void @returns($RSR_SLOT sret($RSR_RECORD) %slot)",
        load = "%read = load $RSR_OBJECT, $(rsr_pointer(RSR_OBJECT)) %field\nret void",
    )
    return """
    declare void @returns($RSR_SLOT sret($RSR_RECORD)) $attributes
    declare void @writes($RSR_SLOT)
    declare void @reads($RSR_SLOT nocapture readonly)
    declare void @throws($RSR_SLOT) noreturn

    define void @f(i1 %flag, i64 %n, $RSR_CALLEE %unknown) {
    top:
      %slot = alloca $RSR_RECORD
      %field = getelementptr inbounds $RSR_RECORD, $RSR_SLOT %slot, i64 0, i32 0
      %number = getelementptr inbounds $RSR_RECORD, $RSR_SLOT %slot, i64 0, i32 1
      %address = getelementptr inbounds $RSR_RECORD, $RSR_SLOT %slot, i64 0, i32 2
      $fill
      $load
    }
    """
end

# How many loads the pass marks. Each mark follows a load and gets the slot. Removing the marks leaves the
# other instructions.
function rsr_marks(; kwargs...)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, rsr_module(; kwargs...))
        try
            instructions(m) = sum(bb -> length(collect(bb.instructions)), m.functions["f"].blocks)
            before = instructions(mod)
            changed = Compiler.mark_returned_slot_reads!(mod)
            LLVM.verify(mod)
            marks = 0
            for bb in mod.functions["f"].blocks
                insts = collect(bb.instructions)
                for (i, inst) in enumerate(insts)
                    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function || continue
                    inst.called_operand.name == Compiler.RETURNED_SLOT_READ || continue
                    marks += 1
                    slot, before_mark = only(inst.arguments), insts[i - 1]
                    if slot isa LLVM.BitCastInst
                        @test slot == before_mark
                        slot, before_mark = only(slot.operands), insts[i - 2]
                    end
                    @test slot isa LLVM.AllocaInst
                    @test before_mark isa LLVM.LoadInst
                    # `hoist_before_initialization!` looks for an allocation past the mark.
                    @test !Compiler.may_collect(inst)
                end
            end
            @test changed == (marks > 0)
            Compiler.unmark_returned_slot_reads!(mod)
            # An outer derivative imports another one.
            @test Compiler.uses_tape_arena(mod) == changed
            LLVM.verify(mod)
            @test !haskey(mod.functions, Compiler.RETURNED_SLOT_READ)
            # Typed pointers leave a cast without uses for each mark.
            @test instructions(mod) == before + (RSR_TYPED_POINTERS ? marks : 0)
            return marks
        finally
            LLVM.dispose(mod)
        end
    end
end

const RSR_READ_NUMBER = "%size = load i64, $(rsr_pointer("i64")) %number"

@testset "loads of a returned struct are marked" begin
    @test rsr_marks() == 1
    @test rsr_marks(; load = "%read = load $RSR_OBJECT, $(rsr_pointer(RSR_OBJECT)) %field\n$RSR_READ_NUMBER\nret void") == 2
    # A call on a path that ends in an error may get the slot.
    @test rsr_marks(;
        load = """
        br i1 %flag, label %error, label %go
        error:
          call void @throws($RSR_SLOT %slot)
          unreachable
        go:
          $RSR_READ_NUMBER
          ret void
        """,
    ) == 1
end

@testset "other loads are not marked" begin
    # The slot does not hold what a call returned, or another call gets it.
    @test rsr_marks(; fill = "store i64 %n, $(rsr_pointer("i64")) %number") == 0
    @test rsr_marks(; fill = "call void @writes($RSR_SLOT %slot)") == 0
    @test rsr_marks(; load = "$RSR_READ_NUMBER\ncall void @reads($RSR_SLOT %slot)\nret void") == 0
    # The function is not known, or not one of Julia's.
    @test rsr_marks(; fill = "call void %unknown($RSR_SLOT sret($RSR_RECORD) %slot)") == 0
    @test rsr_marks(; attributes = "") == 0
    # A loop reads it.
    @test rsr_marks(;
        load = """
        br label %loop
        loop:
          %i = phi i64 [ 0, %top ], [ %next, %loop ]
          $RSR_READ_NUMBER
          %next = add i64 %i, 1
          %more = icmp slt i64 %next, %size
          br i1 %more, label %loop, label %done
        done:
          ret void
        """,
    ) == 0
    # A field is an address: only the slot holds the object that it points into.
    @test rsr_marks(; load = "$RSR_READ_NUMBER\n%data = load $RSR_ADDRESS, $(rsr_pointer(RSR_ADDRESS)) %address\nret void") == 0
    @test rsr_marks(; load = "%all = load $RSR_RECORD, $RSR_SLOT %slot\nret void") == 0
    # Julia 1.10 holds a `Ptr` in an integer.
    @test rsr_marks(; attributes = rsr_returns(RSR.Raw), load = "$RSR_READ_NUMBER\nret void") == 0
    @test Compiler.holds_raw_pointer(Union{Tuple{Int, RSR.Raw}, Int})
    @test !Compiler.holds_raw_pointer(Tuple{RSR.Pair, Ref{Ptr{Int}}, Char})
end
