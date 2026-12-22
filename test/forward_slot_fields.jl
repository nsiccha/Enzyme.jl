using Enzyme, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# A method that is not inlined and collects its operands with `args::Vararg` builds their tuple in
# a stack slot. A bounds check gives the address of an operand in it to `throw_boundserror`, and
# then LLVM neither took the slot apart nor forwarded its fields across the safepoint at the entry
# of the method. The reverse pass read a number among the operands again from the slot, which was
# made a Julia object for that: one per call (repair `forwarded_slot_fields`).

module ForwardSlotFields

    # A broadcast as an array, whose bounds check gives its address to the error.
    struct Lazy{B} <: AbstractVector{Float64}
        bc::B
    end
    Base.size(a::Lazy) = (length(only(axes(a.bc))),)
    @inline Base.getindex(a::Lazy, i::Int) = (@boundscheck checkbounds(a, i); @inbounds a.bc[CartesianIndex(i)])
    lazy(op::O, x, y) where {O} = Lazy(Base.Broadcast.instantiate(Base.broadcasted(op, x, y)))

    # The operands as a tuple that is indexed by constants only.
    operands(n) = [:(getfield(args, $i)) for i in 1:n]
    @noinline @generated collected!(f!::F, out, args::Vararg{Any, N}) where {F, N} = :(f!(out, $(operands(N)...)); nothing)
    @noinline positional!(f!::F, out, a, b) where {F} = (f!(out, a, b); nothing)

    @inline function gather!(out, a, idx)
        for i in eachindex(out, idx)
            out[i] = a[idx[i]]
        end
        return nothing
    end
    # The reverse pass reads the elements of an operand, and those of the array in another.
    @inline function weighted!(out, a, w)
        for i in eachindex(out, w)
            out[i] = a[i] * w[i]
        end
        return nothing
    end

    # What the reverse pass needs of the lazy array: a number, two numbers, an array.
    divided(x, r, w) = lazy(/, view(x, r), 2.0)
    shifted(x, r, w) = Lazy(Base.Broadcast.instantiate(Base.broadcasted(/, Base.broadcasted(-, view(x, r), 0.1), w[1])))
    scaled(x, r, w) = lazy(*, view(x, r), w)

    function total(x, rows, w, second, call!::C, f!::F, operand::O) where {C, F, O}
        s = 0.0
        n = length(w)
        for i in eachindex(rows)
            call!(f!, rows[i], operand(x, ((i - 1) * n + 1):(i * n), w), second)
            for v in rows[i]
                s += sin(v)
            end
        end
        return s
    end

end # module

const FSF = ForwardSlotFields

function fsf_gradient!(x, dx, rows, drows, w, second, call!::C, f!::F, operand::O) where {C, F, O}
    Enzyme.autodiff(
        ReverseWithPrimal, FSF.total, Active, Duplicated(x, dx), Duplicated(rows, drows), Const(w), Const(second),
        Const(call!), Const(f!), Const(operand),
    )
    return nothing
end
fsf_bytes(args::Vararg{Any, N}) where {N} = @allocated fsf_gradient!(args...)

# The bytes a warm gradient allocates, over several gradients that must all be right.
function fsf_check(call!::C, f!::F, operand::O, second, m) where {C, F, O}
    n = length(second)
    x = [0.3 + 0.01 * i for i in 1:(m * n)]
    rows = [zeros(n) for _ in 1:m]
    w = [1.5 + 0.1 * i for i in 1:n]
    dx = zero(x)
    drows = map(zero, rows)
    value(y) = FSF.total(y, map(copy, rows), w, second, call!, f!, operand)
    expected = map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        (value(up) - value(down)) / 2.0e-6
    end
    bytes = 0
    for _ in 1:3
        fill!(dx, 0.0)
        foreach(Base.Fix2(fill!, 0.0), drows)
        bytes = fsf_bytes(x, dx, rows, drows, w, second, call!, f!, operand)
        @test dx ≈ expected rtol = 1.0e-6
    end
    return bytes
end

@testset "the repair is registered" begin
    @test Enzyme.has_dogfood_repair(:forwarded_slot_fields)
end

@testset "a warm gradient does not allocate the operand tuple" begin
    @testset "$call!, $operand, $m rows" for call! in (FSF.collected!, FSF.positional!),
            operand in (FSF.divided, FSF.shifted, FSF.scaled), m in (3, 23)
        @test fsf_check(call!, FSF.gather!, operand, collect(7:-1:1), m) == 0
        @test fsf_check(call!, FSF.weighted!, operand, collect(0.5:1.0:6.5), m) == 0
    end
end

@testset "an index out of bounds still raises its error" begin
    x = collect(0.1:0.1:0.6)
    rows = [zeros(3), zeros(3)]
    gradient!(idx) = fsf_gradient!(
        x, zero(x), rows, map(zero, rows), [2.0, 3.0, 4.0], idx, FSF.collected!, FSF.gather!, FSF.shifted,
    )
    gradient!([3, 2, 1])
    err = try
        gradient!([3, 4, 1])
        nothing
    catch e
        e
    end
    @test err isa BoundsError
    # The error holds the operand as it was passed.
    @test err.a isa FSF.Lazy && err.a == (x[1:3] .- 0.1) ./ 2.0
    @test err.i == (4,)
end

# The pass on small modules: which loads get the stored value.

const FSF_TYPED_POINTERS = LLVM.version() < v"17"
fsf_pointer(pointee, space = 0) =
    (FSF_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (FSF_TYPED_POINTERS ? "*" : "")

const FSF_OBJECT = fsf_pointer("{}", 10)
const FSF_RECORD = "{ $FSF_OBJECT, double, i64 }"
const FSF_SLOT = fsf_pointer(FSF_RECORD)
const FSF_DOUBLE = fsf_pointer("double")
const FSF_FIELD = fsf_pointer(FSF_OBJECT)
const FSF_INTEGER = fsf_pointer("i64")

# `f` stores two fields into a slot, runs `between`, and reads a field at `load` (by default the
# number behind a fence).
function fsf_module(;
        before = "", between = "fence syncscope(\"singlethread\") seq_cst",
        load = "%read = load double, $FSF_DOUBLE %number\nret double %read",
    )
    bytes = FSF_TYPED_POINTERS ? "%bytes = bitcast $FSF_SLOT %slot to i8*" : "%bytes = getelementptr i8, ptr %slot, i64 0"
    i8 = fsf_pointer("i8")
    return """
    declare void @reads($FSF_SLOT nocapture readonly)
    declare void @writes($FSF_SLOT nocapture)
    declare void @keeps($FSF_SLOT readonly)
    declare void @throws($FSF_SLOT) noreturn
    declare i32 @julia.except_enter() returns_twice
    declare void @takes($FSF_OBJECT)
    declare i64 @takes_integer(i64)
    @kept = external global i64
    declare void @llvm.memset.$(FSF_TYPED_POINTERS ? "p0i8" : "p0").i64($i8, i8, i64, i1)

    define double @f($FSF_OBJECT %object, double %x, double %y, i1 %flag, i64 %n) {
    top:
      %slot = alloca $FSF_RECORD
      %field = getelementptr inbounds $FSF_RECORD, $FSF_SLOT %slot, i64 0, i32 0
      %number = getelementptr inbounds $FSF_RECORD, $FSF_SLOT %slot, i64 0, i32 1
      %index = getelementptr inbounds $FSF_RECORD, $FSF_SLOT %slot, i64 0, i32 2
      $bytes
      $before
      store $FSF_OBJECT %object, $FSF_FIELD %field
      store double %x, $FSF_DOUBLE %number
      $between
      $load
    }
    """
end

# How many loads the pass replaces, and how many are left.
function fsf_run(; kwargs...)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, fsf_module(; kwargs...))
        try
            forwarded = Compiler.forward_slot_fields!(mod)
            LLVM.verify(mod)
            loads = 0
            for bb in mod.functions["f"].blocks, inst in bb.instructions
                loads += inst isa LLVM.LoadInst
            end
            return (; forwarded, loads)
        finally
            LLVM.dispose(mod)
        end
    end
end
fsf_forwards(; kwargs...) = fsf_run(; kwargs...) == (; forwarded = 1, loads = 0)
fsf_keeps(; kwargs...) = fsf_run(; kwargs...) == (; forwarded = 0, loads = 1)

const FSF_MEMSET = "call void @llvm.memset.$(FSF_TYPED_POINTERS ? "p0i8" : "p0").i64($(fsf_pointer("i8")) %bytes, i8 0, i64 24, i1 false)"

@testset "a load gets what the function stored in its slot" begin
    @test fsf_forwards()
    # An integer that is an index or is calculated with.
    @test fsf_forwards(;
        load = """
        store i64 %n, $FSF_INTEGER %index
        %read = load i64, $FSF_INTEGER %index
        %next = add i64 %read, 1
        %result = sitofp i64 %next to double
        ret double %result
        """,
    )
    @test fsf_forwards(; between = "call void @reads($FSF_SLOT %slot)")
    # Zeroed first, or written twice in a row.
    @test fsf_forwards(; before = FSF_MEMSET)
    @test fsf_forwards(; before = "store double %y, $FSF_DOUBLE %number")
    # On a path that ends in an error.
    @test fsf_forwards(;
        between = """
        br i1 %flag, label %error, label %go
        error:
          call void @throws($FSF_SLOT %slot)
          unreachable
        go:
        """,
    )
end

# A `Const` array in the tuple that the function writes to has to raise its error
# (test/shared_constant_fields.jl), which it does because of the load.
@testset "a load of a reference or an address stays" begin
    @test fsf_keeps(;
        load = """
        %read = load atomic $FSF_OBJECT, $FSF_FIELD %field unordered, align 8
        call void @takes($FSF_OBJECT %read)
        ret double %x
        """,
    )
    @testset "$use" for use in (
            "%address = inttoptr i64 %sum to $FSF_DOUBLE\nstore double %x, $FSF_DOUBLE %address",
            "%taken = call i64 @takes_integer(i64 %sum)", "store i64 %sum, $FSF_INTEGER @kept",
        )
        @test fsf_keeps(;
            load = """
            store i64 %n, $FSF_INTEGER %index
            %read = load i64, $FSF_INTEGER %index
            %sum = add i64 %read, 8
            $use
            ret double %x
            """,
        )
    end
end

@testset "a load of what may have changed stays" begin
    # Written again after the store: always, on one path, or in an earlier iteration of a loop.
    @test fsf_keeps(; between = FSF_MEMSET)
    @test fsf_keeps(;
        between = """
        br i1 %flag, label %again, label %go
        again:
          store double %y, $FSF_DOUBLE %number
          br label %go
        go:
        """,
    )
    @test fsf_keeps(;
        between = "br label %loop\nloop:\n%i = phi i64 [ 0, %top ], [ %next, %loop ]",
        load = """
        %read = load double, $FSF_DOUBLE %number
        %sum = fadd double %read, %y
        store double %sum, $FSF_DOUBLE %number
        %next = add i64 %i, 1
        %more = icmp slt i64 %next, %n
        br i1 %more, label %loop, label %done
        done:
          ret double %sum
        """,
    )
    # Another part of the field, or a place that is not known.
    @test fsf_keeps(;
        between = """
        %inside = getelementptr i8, $(fsf_pointer("i8")) %bytes, i64 12
        store i8 1, $(fsf_pointer("i8")) %inside
        """,
    )
    @test fsf_keeps(;
        between = """
        %somewhere = getelementptr i8, $(fsf_pointer("i8")) %bytes, i64 %n
        store i8 1, $(fsf_pointer("i8")) %somewhere
        """,
    )
    # A call that may write to the slot, or keep its address.
    @test fsf_keeps(; between = "call void @writes($FSF_SLOT %slot)")
    @test fsf_keeps(; between = "call void @keeps($FSF_SLOT %slot)")
    # Only one path has a store.
    @test fsf_keeps(;
        before = "br i1 %flag, label %fill, label %go\nfill:",
        between = "br label %go\ngo:",
    )
    # A volatile load.
    @test fsf_keeps(; load = "%read = load volatile double, $FSF_DOUBLE %number\nret double %read")
    # The function catches the error of a call that has the address, and reads the slot then.
    @test fsf_keeps(;
        between = """
        %entered = call i32 @julia.except_enter()
        %normal = icmp eq i32 %entered, 0
        br i1 %normal, label %try, label %caught
        try:
          call void @throws($FSF_SLOT %slot)
          unreachable
        caught:
        """,
    )
end
