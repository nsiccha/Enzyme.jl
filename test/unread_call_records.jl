using Enzyme, Test
using Enzyme: Compiler
using Enzyme.Compiler: LLVM

# Julia passes a `view` to a call by reference, in a stack slot of the caller. In Reverse the
# augmented forward pass of a function that does so made that record and its shadow Julia objects
# and returned them in its tape, also where nothing reads them there. They stay on the stack then
# (repair `unread_call_records`).

module UnreadCallRecords

    using Enzyme

    # Collects while a record on the stack holds the only reference to an array, and takes the memory
    # of arrays of that size that are free. Only on demand: finite differences need no collection.
    const COLLECTS = Ref(false)
    function collect_and_reuse(n)
        COLLECTS[] || return 0
        GC.gc(false)
        kept = [fill(NaN, n) for _ in 1:500]
        return length(kept)
    end
    Enzyme.EnzymeRules.inactive(::typeof(collect_and_reuse), args...) = nothing

    @noinline function gather!(out, x, idx)
        @inbounds for j in eachindex(idx, out)
            out[j] = x[idx[j]]^2
        end
        return nothing
    end
    @noinline function gather_linear!(out, x, idx)
        @inbounds for j in eachindex(idx, out)
            out[j] = 3 * x[idx[j]]
        end
        return nothing
    end
    @noinline function gather_collecting!(out, x, idx)
        collect_and_reuse(length(parent(x)))
        @inbounds for j in eachindex(idx, out)
            out[j] = x[idx[j]]^2
        end
        return nothing
    end
    @noinline function gather_two!(out, a, b, idx)
        @inbounds for j in eachindex(idx, out)
            out[j] = a[idx[j]] * b[idx[j]]
        end
        return nothing
    end
    @noinline function gather_sum(x, idx)
        s = 0.0
        @inbounds for j in eachindex(idx)
            s += x[idx[j]]^2
        end
        return s
    end

    struct Fields
        a::Vector{Float64}
        k::Int
        b::Vector{Float64}
    end
    @noinline function gather_fields!(out, t::Fields, idx)
        @inbounds for j in eachindex(idx, out)
            out[j] = t.a[idx[j]]^2 + t.k * t.b[idx[j]]
        end
        return nothing
    end

    part(x, n, i) = view(x, ((i - 1) * n + 1):(i * n))

    @noinline function rows_view!(rows, x, idx)
        for i in eachindex(rows)
            gather!(rows[i], part(x, length(idx), i), idx)
        end
        return nothing
    end
    @noinline function rows_linear!(rows, x, idx)
        for i in eachindex(rows)
            gather_linear!(rows[i], part(x, length(idx), i), idx)
        end
        return nothing
    end
    @noinline function rows_two!(rows, x, idx)
        n = length(idx)
        for i in eachindex(rows)
            gather_two!(rows[i], part(x, n, i), part(x, n, 1), idx)
        end
        return nothing
    end
    # A record with two references.
    @noinline function rows_indices!(rows, x, idx)
        for i in eachindex(rows)
            gather!(rows[i], view(x, idx), 1:length(idx))
        end
        return nothing
    end
    @noinline function rows_fields!(rows, x, idx)
        for i in eachindex(rows)
            gather_fields!(rows[i], Fields(x, i, x), idx)
        end
        return nothing
    end
    # Either of two records, and a call on one path only.
    @noinline function rows_either!(rows, x, idx)
        n = length(idx)
        for i in eachindex(rows)
            v = isodd(i) ? part(x, n, 1) : part(x, n, 2)
            gather!(rows[i], v, idx)
        end
        return nothing
    end
    @noinline function rows_some!(rows, x, idx)
        n = length(idx)
        for i in eachindex(rows)
            if x[i] > 0.08
                gather!(rows[i], part(x, n, i), idx)
            else
                fill!(rows[i], x[i])
            end
        end
        return nothing
    end
    @noinline function rows_sum!(rows, x, idx)
        for i in eachindex(rows)
            rows[i][1] = gather_sum(part(x, length(idx), i), idx)
        end
        return nothing
    end
    # Only the record refers to the array of the view.
    @noinline function rows_fresh!(rows, x, idx)
        n = length(idx)
        for i in eachindex(rows)
            gather_collecting!(rows[i], view(x .* 2.0, ((i - 1) * n + 1):(i * n)), idx)
        end
        return nothing
    end
    @noinline rows_deep!(rows, x, idx) = (rows_view!(rows, x, idx); nothing)

    function total(rows)
        s = 0.0
        for r in rows, v in r
            s += sin(v)
        end
        return s
    end

    for rows in (
            :rows_view!, :rows_linear!, :rows_two!, :rows_indices!, :rows_fields!, :rows_either!, :rows_some!,
            :rows_sum!, :rows_fresh!, :rows_deep!,
        )
        @eval $(Symbol(:loss_, rows))(x, rows, idx) = ($rows(rows, x, idx); total(rows))
    end

    loss_inlined_outer(x, rows, idx) = (@inline(rows_view!(rows, x, idx)); total(rows))

    # The tape of the call goes through a cache of the caller. The number of calls is not known.
    function loss_repeated(x, rows, idx)
        s = 0.0
        while s < 20.0
            rows_view!(rows, x, idx)
            s += 5.0 + total(rows)
        end
        return s
    end

    # A second caller of functions whose derivatives another gradient has compiled.
    @noinline function other_rows!(rows, x, idx)
        for i in eachindex(rows)
            gather!(rows[i], part(x, length(idx), i), idx)
            rows[i] .*= 2.0
        end
        return nothing
    end
    loss_other(x, rows, idx) = (other_rows!(rows, x, idx); total(rows))
    loss_other_again(x, rows, idx) = (rows_view!(rows, x, idx); 2.0 * total(rows))

end # module

const UCR = UnreadCallRecords

ucr_gradient!(f::F, x, dx, rows, drows, idx) where {F} =
    (Enzyme.autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx), Duplicated(rows, drows), Const(idx)); nothing)
ucr_bytes(f::F, x, dx, rows, drows, idx) where {F} = @allocated ucr_gradient!(f, x, dx, rows, drows, idx)

function ucr_differences(f, x, rows, idx)
    d = similar(x)
    for i in eachindex(x)
        y = copy(x)
        y[i] = x[i] + 1.0e-6
        up = f(y, rows, idx)
        y[i] = x[i] - 1.0e-6
        d[i] = (up - f(y, rows, idx)) / 2.0e-6
    end
    return d
end

# The bytes a warm gradient of `f` allocates, over several gradients that must all be right.
function ucr_check(f, n)
    x = [0.04 * i / n for i in 1:(3n)]
    rows = [zeros(n) for _ in 1:3]
    idx = [1; n:-1:2]
    dx = zero(x)
    drows = map(zero, rows)
    expected = ucr_differences(f, x, rows, idx)
    bytes = 0
    UCR.COLLECTS[] = true
    try
        for _ in 1:3
            fill!(dx, 0.0)
            foreach(Base.Fix2(fill!, 0.0), drows)
            bytes = ucr_bytes(f, x, dx, rows, drows, idx)
            @test dx ≈ expected rtol = 1.0e-6
        end
    finally
        UCR.COLLECTS[] = false
    end
    return bytes
end

@testset "the repair is registered" begin
    @test Enzyme.has_dogfood_repair(:unread_call_records)
end

@testset "a warm gradient allocates no call record" begin
    @testset "$f, $n" for f in (
                UCR.loss_rows_view!, UCR.loss_rows_linear!, UCR.loss_rows_two!, UCR.loss_rows_indices!,
                UCR.loss_rows_fields!, UCR.loss_rows_either!, UCR.loss_rows_some!, UCR.loss_rows_sum!,
                UCR.loss_rows_deep!, UCR.loss_inlined_outer, UCR.loss_repeated, UCR.loss_other,
                UCR.loss_other_again,
            ), n in (3, 23)
        @test ucr_check(f, n) == 0
    end
end

@testset "a record on the stack keeps what it refers to alive" begin
    ucr_check(UCR.loss_rows_fresh!, 5)
    ucr_check(UCR.loss_rows_fresh!, 40)
end

# The pass on small modules: which records go to the stack.

const UCR_TYPED_POINTERS = LLVM.version() < v"17"
ucr_pointer(pointee, space = 0) =
    (UCR_TYPED_POINTERS ? pointee : "ptr") * (space == 0 ? "" : " addrspace($space)") *
    (UCR_TYPED_POINTERS ? "*" : "")

const UCR_OBJECT = ucr_pointer("{}", 10)
const UCR_RECORD = "{ $UCR_OBJECT, i64 }"
const UCR_REFERENCE = ucr_pointer(UCR_RECORD, 10)
const UCR_ADDRESS = ucr_pointer(UCR_RECORD, 11)
const UCR_FIELD = ucr_pointer(UCR_OBJECT, 11)
const UCR_TASK = ucr_pointer(ucr_pointer("{}"))
const UCR_TAPE = "{ $UCR_OBJECT, i64 }"

struct UCRRecord
    parent::Any
    offset::Int
end

# A type tag as a module compiled for a package image has it: a name in place of the address.
const UCR_NAMED_TAG = "@\"ejl_inserted\$3\""

# `forward` makes a record, gives its address to `borrow` and returns it in its tape. `gradient`
# gives the tape to `reverse`. The keywords replace parts of this.
function ucr_module(;
        linkage = "internal", tag = pointer_from_objref(UCRRecord), before = "", forward = "", callee = "ret void",
        caller = "", reverse = "ret i64 %count",
        tag_value = "addrspacecast ($(ucr_pointer("{}")) inttoptr (i64 $(UInt(tag)) to $(ucr_pointer("{}"))) to $UCR_OBJECT)",
    )
    cast(value, to) = UCR_TYPED_POINTERS ? "bitcast $UCR_OBJECT %$value to $to" : "getelementptr i8, $UCR_OBJECT %$value, i64 0"
    return """
    @kept = external global $UCR_OBJECT
    $UCR_NAMED_TAG = external addrspace(10) global {}
    declare $UCR_OBJECT @julia.gc_alloc_obj($UCR_TASK, i64, $UCR_OBJECT)
    declare void @julia.write_barrier($UCR_OBJECT, ...)
    declare void @unknown($UCR_ADDRESS)
    declare void @known($UCR_ADDRESS "enzymejl_borrowed_address")
    declare void @takes($UCR_OBJECT)
    declare void @ignores($UCR_OBJECT "enzymejl_unread_argument")

    define internal void @borrow($UCR_ADDRESS %address, $UCR_OBJECT %other) {
      %field = getelementptr inbounds $UCR_RECORD, $UCR_ADDRESS %address, i64 0, i32 0
      %parent = load $UCR_OBJECT, $UCR_FIELD %field
      $callee
    }

    define $linkage $UCR_TAPE @forward($UCR_TASK %task, $UCR_OBJECT %parent, i64 %n) {
      %record = call noalias nonnull $UCR_OBJECT @julia.gc_alloc_obj($UCR_TASK %task, i64 16, $UCR_OBJECT $tag_value)
      %fields = $(cast("record", UCR_REFERENCE))
      %address = addrspacecast $UCR_REFERENCE %fields to $UCR_ADDRESS
      %field = getelementptr $UCR_RECORD, $UCR_ADDRESS %address, i64 0, i32 0
      store $UCR_OBJECT %parent, $UCR_FIELD %field
      call void ($UCR_OBJECT, ...) @julia.write_barrier($UCR_OBJECT %record, $UCR_OBJECT %parent)
      $before
      tail call void @borrow($UCR_ADDRESS %address, $UCR_OBJECT %parent)
      $forward
      %held = insertvalue $UCR_TAPE undef, $UCR_OBJECT %record, 0
      %tape = insertvalue $UCR_TAPE %held, i64 %n, 1
      ret $UCR_TAPE %tape
    }

    define internal i64 @reverse($UCR_TAPE %tape) {
      %count = extractvalue $UCR_TAPE %tape, 1
      $reverse
    }

    define i64 @gradient($UCR_TASK %task, $UCR_OBJECT %parent, i64 %n) {
      %tape = call $UCR_TAPE @forward($UCR_TASK %task, $UCR_OBJECT %parent, i64 %n)
      $caller
      %result = call i64 @reverse($UCR_TAPE %tape)
      ret i64 %result
    }
    """
end

# Whether the record went to the stack, and then what `forward` has.
function ucr_run(; names = nothing, kwargs...)
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ucr_module(; kwargs...))
        try
            changed = Compiler.stack_unread_call_records!(mod, names)
            LLVM.verify(mod)
            slots = 0
            objects = 0
            barriers = 0
            tail_calls = 0
            loose = 0
            for bb in mod.functions["forward"].blocks, inst in bb.instructions
                slots += inst isa LLVM.AllocaInst
                loose += inst isa LLVM.GetElementPtrInst && !inst.inbounds
                inst isa LLVM.CallInst || continue
                objects += inst.called_operand.name == "julia.gc_alloc_obj"
                barriers += inst.called_operand.name == "julia.write_barrier"
                tail_calls += inst.tailcall
            end
            return (; changed, slots, objects, barriers, tail_calls, loose)
        finally
            LLVM.dispose(mod)
        end
    end
end

const UCR_MOVED = (; changed = true, slots = 1, objects = 0, barriers = 0, tail_calls = 0, loose = 0)

ucr_moves(; kwargs...) = ucr_run(; kwargs...) == UCR_MOVED
function ucr_stays(; kwargs...)
    result = ucr_run(; kwargs...)
    return !result.changed && result.objects == 1 && result.slots == 0
end

@testset "a record goes to the stack where nothing reads it in the tape" begin
    # Neither the callee nor the reverse pass keeps it. The stack slot takes no barrier, a call that
    # reads it is no `tail` call, and the GC lowering finds it from the store of the reference.
    @test ucr_moves()
    @test ucr_moves(; before = "call void @known($UCR_ADDRESS %address)")
    @test ucr_moves(; caller = "%held = extractvalue $UCR_TAPE %tape, 0\ncall void @ignores($UCR_OBJECT %held)")
    # A test for NULL reads no more than `nothing` answers too.
    @test ucr_moves(;
        reverse = """
        %held = extractvalue $UCR_TAPE %tape, 0
        %isnull = icmp eq $UCR_OBJECT %held, null
        %flag = zext i1 %isnull to i64
        ret i64 %flag
        """,
    )
end

@testset "a record of a type that is only named goes to the stack too" begin
    # What the writer of a package image says the name stands for decides.
    named(T) = (; tag_value = UCR_NAMED_TAG, names = Dict{String, Any}("ejl_inserted\$3" => T))
    @test ucr_moves(; named(UCRRecord)...)
    @test ucr_stays(; named(Base.RefValue{Tuple{Any, Int}})...)
    @test ucr_stays(; named(:no_type)...)
end

@testset "a record that something may read stays an object" begin
    held = "%held = extractvalue $UCR_TAPE %tape, 0\n"
    slot(name) = UCR_TYPED_POINTERS ? "%$name = bitcast $UCR_OBJECT %held to $(ucr_pointer("i64", 10))\n" :
        "%$name = getelementptr i64, $UCR_OBJECT %held, i64 0\n"
    # The reverse pass, or the caller, reads it.
    @test ucr_stays(; reverse = held * slot("slot") * "%read = load i64, $(ucr_pointer("i64", 10)) %slot\nret i64 %read")
    @test ucr_stays(; caller = held * "store $UCR_OBJECT %held, $(ucr_pointer(UCR_OBJECT)) @kept")
    @test ucr_stays(; caller = held * "call void @takes($UCR_OBJECT %held)")
    # Which of two records it is.
    @test ucr_stays(; caller = held * "%same = icmp eq $UCR_OBJECT %held, %parent")
    # Another module may read the tape.
    @test ucr_stays(; linkage = "")
    # The record itself, or its address, outlives the call in another way.
    @test ucr_stays(; forward = "store $UCR_OBJECT %record, $(ucr_pointer(UCR_OBJECT)) @kept")
    @test ucr_stays(; before = "call void @unknown($UCR_ADDRESS %address)")
    @test ucr_stays(; callee = "%number = ptrtoint $UCR_ADDRESS %address to i64\nret void")
    # A callee that stores a reference into it, which only the GC's scan of the object would find.
    @test ucr_stays(; callee = "store $UCR_OBJECT %other, $UCR_FIELD %field\nret void")
    # A reference stored where the GC lowering cannot tell that it is in the slot.
    @test ucr_stays(;
        before = """
        %somewhere = getelementptr $UCR_RECORD, $UCR_ADDRESS %address, i64 %n, i32 0
        store $UCR_OBJECT %parent, $UCR_FIELD %somewhere
        """,
    )
    # An object with an identity.
    @test ucr_stays(; tag = pointer_from_objref(Base.RefValue{Tuple{Any, Int}}))
end
