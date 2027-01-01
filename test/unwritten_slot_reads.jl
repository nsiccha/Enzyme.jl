using Enzyme, LLVM, Test

# A loop builds a struct in a stack slot in each round, and only errors read it. LLVM moves the stores to
# the errors and reads the slot once before the loop, where nothing has written it. Behind the fences of
# Julia's safepoint, that read stayed. A slot without a Julia type then gave the merge of the read and the
# stored number no type: `EnzymeNoTypeError` ("Cannot deduce type of phi").
#
# Julia leaves a slot untyped where LLVM uses one for two structs of the same size, which takes a large
# function (ReactiveKernels' chain of eight broadcasts). So the first test writes the IR directly. A
# `volatile` read keeps the slot, and the branch in `row` keeps LLVM from moving the merge into `short`.
usr_ptr(T) = VERSION >= v"1.12" ? "ptr" : "$T*"

const USR_LOOP = let slot = usr_ptr("[2 x i64]"), number = usr_ptr("double"), word = usr_ptr("i64")
    """
    declare void @abort() noreturn
    define void @fail($number nocapture readonly %p) noinline noreturn {
      %a = load volatile double, $number %p, align 8
      call void @abort()
      unreachable
    }
    define double @entry(double %x, i64 %n, i64 %limit) {
    top:
      %slot = alloca [2 x i64], align 8
      fence syncscope("singlethread") seq_cst
      %first = bitcast $slot %slot to $number
      %second = getelementptr inbounds [2 x i64], $slot %slot, i64 0, i64 1
      %last = bitcast $word %second to $number
      %some = icmp sgt i64 %n, 0
      br i1 %some, label %before, label %done
    before:
      %left = load double, $number %last, align 8
      br label %row
    row:
      %held = phi double [ %left, %before ], [ %x, %next ]
      %i = phi i64 [ 1, %before ], [ %i1, %next ]
      %s = phi double [ 0.0, %before ], [ %s1, %next ]
      %bit = and i64 %i, 1
      %odd = icmp eq i64 %bit, 1
      br i1 %odd, label %plain, label %kept
    plain:
      store double %s, $number %first, align 8
      br label %check
    kept:
      store volatile double %s, $number %first, align 8
      br label %check
    check:
      %sum = load volatile double, $number %first, align 8
      %within = icmp sle i64 %i, %limit
      br i1 %within, label %column, label %short
    short:
      store double %held, $number %last, align 8
      call void @fail($number %first)
      unreachable
    column:
      %j = phi i64 [ 1, %check ], [ %j1, %column ]
      %t = phi double [ %sum, %check ], [ %s1, %column ]
      %f = sitofp i64 %j to double
      %p = fmul double %x, %f
      %q = fmul double %p, %x
      %s1 = fadd double %t, %q
      %j1 = add i64 %j, 1
      %inside = icmp slt i64 %j, %i
      br i1 %inside, label %column, label %next
    next:
      %i1 = add i64 %i, 1
      %more = icmp slt i64 %i, %n
      br i1 %more, label %row, label %done
    done:
      %r = phi double [ 0.0, %top ], [ %s1, %next ]
      ret double %r
    }
    """
end

# x^2 times the sum of 1:i for each i in 1:n
usr_rounds(x, n, limit) = Base.llvmcall((USR_LOOP, "entry"), Float64, Tuple{Float64, Int64, Int64}, x, n, limit)

@testset "A slot that only errors read" begin
    @test usr_rounds(0.5, Int64(3), Int64(9)) == 2.5
    @test autodiff(Reverse, usr_rounds, Active, Active(0.5), Const(Int64(3)), Const(Int64(9)))[1][1] ≈ 10.0
    @test autodiff(set_runtime_activity(Reverse), usr_rounds, Active, Active(0.5), Const(Int64(3)), Const(Int64(9)))[1][1] ≈ 10.0
    @test autodiff(Forward, usr_rounds, Duplicated(0.5, 1.0), Const(Int64(3)), Const(Int64(9)))[1] ≈ 10.0
end

struct UsrRecord
    c::Float64
    v::Vector{Float64}
    a::Float64
    n::Int
end

@noinline usr_fail(r, i) = throw(DomainError((r, i)))

function usr_rows(x, rows, y)
    b = @inbounds x[1]
    m = length(y)
    s = 0.0
    for i in eachindex(rows)
        row = @inbounds rows[i]
        n = length(row)
        (n == m || n == 1) || throw(DimensionMismatch(LazyString("lengths ", n, " and ", m)))
        r = UsrRecord(@inbounds(y[1]) + i, y, b, m)
        for j in eachindex(y)
            j <= n || n == 1 || usr_fail(r, j)
            s += abs2(@inbounds(y[j]) - b * @inbounds(row[n == 1 ? 1 : j]))
        end
    end
    return s
end

@testset "A record for an error, built in each round" begin
    rows = [[0.5, 1.0, 1.5], [2.0], [0.25, 0.5, 0.75]]
    y = [1.0, 2.0, 3.0]
    expected = sum(sum(@. -2 * row * (y - 0.7 * row)) for row in rows)
    dx = [0.0]
    autodiff(Reverse, usr_rows, Active, Duplicated([0.7], dx), Const(rows), Const(y))
    @test dx[1] ≈ expected
    @test autodiff(Forward, usr_rows, Duplicated([0.7], [1.0]), Const(rows), Const(y))[1] ≈ expected
    @test_throws DimensionMismatch autodiff(Reverse, usr_rows, Active, Duplicated([0.7], [0.0]), Const([[1.0, 2.0]]), Const(y))
end

# The number of loads named `read` that the pass leaves in a function with `body`.
function usr_reads_left(body::String)
    slot, number, byte = usr_ptr("[4 x i64]"), usr_ptr("double"), usr_ptr("i8")
    ir = """
    declare void @look($number nocapture readonly)
    declare void @keep($number)
    declare void @throw() noreturn
    declare i32 @julia.except_enter() returns_twice
    define double @f(double %x, i64 %n, i1 %c, $(usr_ptr(number)) %place) {
    top:
      %slot = alloca [4 x i64], align 8
      %bytes = bitcast $slot %slot to $byte
      %p0 = bitcast $slot %slot to $number
      %b1 = getelementptr inbounds i8, $byte %bytes, i64 8
      %p1 = bitcast $byte %b1 to $number
      %bn = getelementptr inbounds i8, $byte %bytes, i64 %n
      %pn = bitcast $byte %bn to $number
      %b12 = getelementptr inbounds i8, $byte %bytes, i64 12
      %p12 = bitcast $byte %b12 to $number
    $(replace(body, "NUMBER" => number))
    }
    """
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        reads = count(startswith(i.name, "read") for b in f.blocks for i in b.instructions if i isa LLVM.LoadInst)
        @test reads == 1
        changed = Enzyme.Compiler.drop_unwritten_slot_reads!(f)
        LLVM.verify(mod)
        left = count(startswith(i.name, "read") for b in f.blocks for i in b.instructions if i isa LLVM.LoadInst)
        @test changed == (left < reads)
        left
    end
end

# `before` runs before the read of bytes 8:15, `inside` in each round after it, and `last` at the end.
usr_loop(; before = "", inside = "", last = "", read = "load double") = """
      $before
      br label %pre
    pre:
      %read = $read, NUMBER %p1, align 8
      br label %loop
    loop:
      %i = phi i64 [ 0, %pre ], [ %i1, %loop ]
      $inside
      %i1 = add i64 %i, 1
      %more = icmp slt i64 %i1, %n
      br i1 %more, label %loop, label %out
    out:
      $last
      ret double %read
"""

@testset "Which reads find nothing" begin
    store(p) = "store double %x, NUMBER $p, align 8"
    # Nothing writes the slot, or only later.
    @test usr_reads_left(usr_loop()) == 0
    @test usr_reads_left(usr_loop(inside = store("%p1"))) == 0
    @test usr_reads_left(usr_loop(inside = "call void @keep(NUMBER %p0)")) == 0
    @test usr_reads_left(usr_loop(before = "fence syncscope(\"singlethread\") seq_cst", last = store("%pn"))) == 0
    # Other bytes are written before, or the slot is only looked at.
    @test usr_reads_left(usr_loop(before = store("%p0"))) == 0
    @test usr_reads_left(usr_loop(before = "call void @look(NUMBER %p0)", last = store("%p1"))) == 0
    # The bytes may have been written: all of them, some, at an index known only at run time, or by a call.
    @test usr_reads_left(usr_loop(before = store("%p1"))) == 1
    @test usr_reads_left(usr_loop(before = "store double %x, NUMBER %p12, align 4")) == 1
    @test usr_reads_left(usr_loop(before = store("%pn"))) == 1
    @test usr_reads_left(usr_loop(before = "call void @keep(NUMBER %p0)")) == 1
    @test usr_reads_left(usr_loop(before = "store NUMBER %p0, $(usr_ptr("NUMBER")) %place, align 8")) == 1
    @test usr_reads_left(usr_loop(read = "load volatile double")) == 1

    # The round before may have written them, in a branch or after the read.
    @test usr_reads_left(
        """
          br label %loop
        loop:
          %i = phi i64 [ 0, %top ], [ %i1, %next ]
          %read = load double, NUMBER %p1, align 8
          br i1 %c, label %write, label %next
        write:
          store double %x, NUMBER %p1, align 8
          br label %next
        next:
          %i1 = add i64 %i, 1
          %more = icmp slt i64 %i1, %n
          br i1 %more, label %loop, label %out
        out:
          ret double %read
        """
    ) == 1

    # A `catch` finds what the `try` wrote, although no branch leads there from the throw.
    handled(name) = """
          %thrown = call i32 @julia.except_enter()
          %zero = icmp eq i32 %thrown, 0
          br i1 %zero, label %body, label %handler
        body:
          store double %x, NUMBER $name, align 8
          call void @throw()
          unreachable
        handler:
          %read = load double, NUMBER %p1, align 8
          ret double %read
    """
    @test usr_reads_left(handled("%p1")) == 1
    @test usr_reads_left(handled("%p0")) == 0
end
