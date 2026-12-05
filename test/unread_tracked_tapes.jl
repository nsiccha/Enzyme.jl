using Enzyme, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# A Reverse cache of Julia references is a Julia object with one slot per iteration. One that
# nothing reads goes, with the stores into it; one that is read stays (repair
# `unread_tracked_tapes`).

const UTT_TYPED_POINTERS = LLVM.version() < v"17"
utt_pointer(pointee, space = 0) =
    (UTT_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (UTT_TYPED_POINTERS ? "*" : "")

const UTT_OBJECT = utt_pointer("{}", 10)
const UTT_SLOT = utt_pointer(UTT_OBJECT, 10)
const UTT_TASK = utt_pointer(utt_pointer("{}"))

# The IR of a function that fills the cache `%tape` with `%value` and then runs `after`.
function utt_module(after::String; outer::Bool = false, fill = "store $UTT_OBJECT %value, $UTT_SLOT %slot")
    as_slots(object, name) = UTT_TYPED_POINTERS ? "%$name = bitcast $UTT_OBJECT %$object to $UTT_SLOT" :
        "%$name = getelementptr i8, $UTT_OBJECT %$object, i64 0"
    alloc = "call noalias nonnull $UTT_OBJECT @julia.gc_alloc_obj($UTT_TASK %task, i64 %bytes, $UTT_OBJECT %tag), !enzyme_cache_alloc !0"
    nested = outer ? """
          %outer = $alloc
          $(as_slots("outer", "outer_slots"))
          store $UTT_OBJECT %tape, $UTT_SLOT %outer_slots
          call void ($UTT_OBJECT, ...) @julia.write_barrier($UTT_OBJECT %outer, $UTT_OBJECT %tape)
        """ : ""
    return """
    declare $UTT_OBJECT @julia.gc_alloc_obj($UTT_TASK, i64, $UTT_OBJECT)
    declare $UTT_OBJECT @julia.enzyme.ntuple_type($UTT_OBJECT, i64)
    declare void @julia.write_barrier($UTT_OBJECT, ...)
    declare void @read_tape($UTT_OBJECT)
    declare void @julia.enzyme.tracked_tape_free($UTT_OBJECT)

    define $UTT_OBJECT @sweeps($UTT_TASK %task, i64 %n, $UTT_OBJECT %value, $UTT_OBJECT %type) {
    entry:
      %bytes = mul i64 %n, 8
      %tag = call $UTT_OBJECT @julia.enzyme.ntuple_type($UTT_OBJECT %type, i64 %n)
      %tape = $alloc
      $(as_slots("tape", "slots"))
      $nested
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %next, %loop ]
      %slot = getelementptr inbounds $UTT_OBJECT, $UTT_SLOT %slots, i64 %i
      $fill
      call void ($UTT_OBJECT, ...) @julia.write_barrier($UTT_OBJECT %tape, $UTT_OBJECT %value)
      %next = add i64 %i, 1
      %done = icmp eq i64 %next, %n
      br i1 %done, label %reverse, label %loop
    reverse:
      $after
    }
    !0 = distinct !{}
    """
end

# The number of caches left, whether the pass said it removed one, and the calls left.
function utt_run(ir::String)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ir)
        try
            f = mod.functions["sweeps"]
            changed = Compiler.remove_unread_tracked_tapes!(f)
            LLVM.verify(mod)
            names = String[]
            for bb in f.blocks, inst in bb.instructions
                inst isa LLVM.CallInst && push!(names, inst.called_operand.name)
            end
            return (; changed, caches = count(==("julia.gc_alloc_obj"), names), names)
        finally
            LLVM.dispose(mod)
        end
    end
end

@testset "which caches go" begin
    result = utt_run(utt_module("ret $UTT_OBJECT %value"))
    @test result.changed
    @test isempty(result.names)

    # A cache held only by another unread one goes with it.
    result = utt_run(utt_module("ret $UTT_OBJECT %value"; outer = true))
    @test result.changed
    @test isempty(result.names)

    for after in (
            "%read = load $UTT_OBJECT, $UTT_SLOT %slots\n ret $UTT_OBJECT %read",
            "call void @read_tape($UTT_OBJECT %tape)\n ret $UTT_OBJECT %value",
            "ret $UTT_OBJECT %tape",
        )
        result = utt_run(utt_module(after))
        @test !result.changed
        @test result.caches == 1
    end
    # An outer cache goes, the inner one that is read stays.
    result = utt_run(utt_module("call void @read_tape($UTT_OBJECT %tape)\n ret $UTT_OBJECT %value"; outer = true))
    @test result.changed
    @test result.caches == 1
    # An outer cache read only to release the inner one goes, and then the inner one.
    release = "%held = load $UTT_OBJECT, $UTT_SLOT %outer_slots\n call void @julia.enzyme.tracked_tape_free($UTT_OBJECT %held)"
    result = utt_run(utt_module("$release\n ret $UTT_OBJECT %value"; outer = true))
    @test result.changed
    @test isempty(result.names)
    # Both stay where the inner one is read.
    result = utt_run(utt_module("$release\n call void @read_tape($UTT_OBJECT %held)\n ret $UTT_OBJECT %value"; outer = true))
    @test !result.changed
    @test result.caches == 2
    # Volatile stores stay.
    result = utt_run(utt_module("ret $UTT_OBJECT %value"; fill = "store volatile $UTT_OBJECT %value, $UTT_SLOT %slot"))
    @test !result.changed
    @test result.caches == 1
end

mutable struct UTTBuffers
    scratch::Vector{Float64}
    out::Vector{Vector{Float64}}
end

# Fills and reuses one vector per row. `rows[i]` and `cache.scratch` are saved per row, and the
# reverse sweep needs neither.
function utt_nested!(cache, u, rows)
    for i in CartesianIndices(axes(rows))
        row = Base.Broadcast._broadcast_getindex(rows, i)
        bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(sin, Base.Broadcast.broadcasted(*, u[1], row)))
        value = axes(cache.scratch) == axes(bc) ? Base.Broadcast.materialize!(cache.scratch, bc) : Base.Broadcast.materialize(bc)
        cache.scratch = value
        result = cache.out
        if isassigned(result, i) && axes(result[i]) == axes(value)
            copyto!(result[i], value)
        else
            result[i] = copy(value)
        end
    end
    total = 0.0
    for row in cache.out, x in row
        total += x
    end
    return total
end

function utt_gradient!(cache, dcache, u, du, rows)
    fill!(du, 0)
    Enzyme.autodiff(ReverseWithPrimal, utt_nested!, Active, Duplicated(cache, dcache), Duplicated(u, du), Const(rows))
    return nothing
end

utt_expected(u, rows) = sum(sum(x * cos(u[1] * x) for x in row) for row in rows)

@testset "a reverse pass over reused buffers" begin
    # Equal lengths reuse every buffer; unequal ones replace `scratch` and the rows of `out`.
    for lengths in ([3, 3, 3, 3], [2, 3, 2, 3], [3], Int[], fill(5, 100))
        rows = [collect(range(0.2; step = 0.1, length = n)) for n in lengths]
        u = [0.7]
        du = zero(u)
        for gc in (false, true)
            cache = UTTBuffers(zeros(3), map(zero, rows))
            dcache = Enzyme.make_zero(cache)
            utt_gradient!(cache, dcache, u, du, rows)
            gc && GC.gc()
            utt_gradient!(cache, dcache, u, du, rows)
            @test du[1] ≈ (isempty(rows) ? 0.0 : utt_expected(u, rows))
        end
    end

    rows = [collect(0.2:0.1:0.4) for _ in 1:4]
    u = [0.7]
    du = zero(u)
    cache = UTTBuffers(zeros(3), map(zero, rows))
    dcache = Enzyme.make_zero(cache)
    utt_gradient!(cache, dcache, u, du, rows)
    utt_gradient!(cache, dcache, u, du, rows)
    bytes = @allocated utt_gradient!(cache, dcache, u, du, rows)
    @show bytes
    # Ten caches of four references (480 bytes) without the repair on Julia 1.10.
    VERSION < v"1.11" && @test bytes <= 384
end
