using Enzyme, LLVM, Test

# A helper receives a pointer to a record containing a pointer. Its writes
# through the loaded pointer can alias other arguments, but not the record
# itself if the caller only passes the record's address here.
function stack_call_ir(
        ctx; linkage = "private", alias = :none, escape = false, external = false,
        capture = :none, twice = false, order = "unordered", volatile = false,
        mutate = false, attrs = "",
    )
    typed = LLVM.supports_typed_pointers(ctx)
    obj = typed ? "double addrspace(10)*" : "ptr addrspace(10)"
    record = "{ $obj, double }"
    slot = typed ? "$record*" : "ptr"
    addr = typed ? "$record addrspace(11)*" : "ptr addrspace(11)"
    field = typed ? "$obj addrspace(11)*" : "ptr addrspace(11)"
    scalar = typed ? "double addrspace(11)*" : "ptr addrspace(11)"
    out = typed ? "$addr*" : "ptr"
    helper = typed ? "void ($addr, $addr, $obj, i64)*" : "ptr"
    first_arg = external ? "%other" : "%arg"
    second_arg = alias === :direct ? "%arg" : alias === :derived ? "%alias" : "%other"
    invoke = "call void @update($addr $first_arg, $addr $second_arg, $obj %replacement, i64 %n)"
    return """
    @saved = global $addr null
    declare void @take($addr)
    $(escape ? "@escaped = global $helper @update" : "")
    define $linkage void @update($addr %record, $addr %other, $obj %replacement, i64 %n) $attrs {
    entry:
      %field = getelementptr inbounds $record, $addr %record, i32 0, i32 0
      %scalar = getelementptr inbounds $record, $addr %record, i32 0, i32 1
      br label %loop
    loop:
      %i = phi i64 [0, %entry], [%next, %loop]
      %base = load atomic $(volatile ? "volatile " : "")$obj, $field %field $order, align 8
      %p = getelementptr double, $obj %base, i64 %i
      store double 1.0, $obj %p
      store double 2.0, $scalar %scalar
      $(capture == :callee ? "call void @take($addr %record)" : "")
      $(mutate ? "store $obj %replacement, $field %field" : "")
      %next = add i64 %i, 1
      %more = icmp ult i64 %next, %n
      br i1 %more, label %loop, label %exit
    exit:
      ret void
    }
    define void @caller($record %value, $addr %other, $obj %replacement, i64 %n) {
      %local = alloca $record
      store $record %value, $slot %local
      %arg = addrspacecast $slot %local to $addr
      %alias = getelementptr $record, $addr %arg, i32 0
      $(capture == :store ? "store $addr %arg, $out @saved" : "")
      $(capture == :caller ? "call void @take($addr %arg)" : "")
      $(twice ? invoke : "")
      $invoke
      ret void
    }
    """
end

function stack_argument_test(; apply = true, kwargs...)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, stack_call_ir(ctx; kwargs...))
        LLVM.verify(mod)
        changed = apply && Enzyme.Compiler.mark_private_stack_arguments!(mod)
        f = mod.functions["update"]
        @test haskey(f.parameter_attributes[1], :noalias) == changed
        @test !haskey(f.parameter_attributes[2], :noalias)
        if apply
            @test !Enzyme.Compiler.mark_private_stack_arguments!(mod)
        end
        LLVM.PassBuilder() do pb
            LLVM.add!(pb, LLVM.AAManager()) do aam
                LLVM.add!(aam, LLVM.BasicAA())
            end
            LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
                LLVM.add!(fpm, LLVM.LoopPassManager(use_memory_ssa = true)) do lpm
                    LLVM.add!(lpm, LLVM.LICMPass())
                end
            end
            LLVM.run!(pb, mod)
        end
        LLVM.verify(mod)
        load = only(i for block in f.blocks for i in block.instructions if i isa LLVM.LoadInst)
        return (changed, load.parent.name, load.ordering, load.volatile)
    end
end

@testset "Hoisting a pointer from a private stack argument preserves its ordering" begin
    unordered = LLVM.AtomicOrdering.Unordered
    @test stack_argument_test(; apply = false) == (false, "loop", unordered, false)
    @test stack_argument_test() == (true, "entry", unordered, false)
    @test stack_argument_test(; volatile = true) == (true, "loop", unordered, true)
    @test stack_argument_test(; order = "acquire") == (true, "loop", LLVM.AtomicOrdering.Acquire, false)
    @test stack_argument_test(; mutate = true) == (true, "loop", unordered, false)
    for args in (
            (; alias = :direct), (; alias = :derived), (; external = true), (; escape = true),
            (; twice = true), (; capture = :store), (; capture = :caller), (; capture = :callee),
            (; linkage = ""), (; attrs = "noinline optnone"),
        )
        @test !first(stack_argument_test(; args...))
    end
end

# A separate helper reads a gathered array and a scalar from one record.
# Repeated indexes must accumulate, including into a nonzero shadow.
@noinline function record_sum(record, indexes)
    t = 0.0
    @inbounds for i in indexes
        t += record.scale * record.x[i]
    end
    return t
end

sum_rows(x, scale, indexes) = record_sum((; x, scale), indexes)

@testset "Gather into a field of a local record" begin
    before = Enzyme.Compiler.SharedCalleeDerivatives[]
    Enzyme.Compiler.SharedCalleeDerivatives[] = false
    try
        x = [2.0, -4.0, 7.0]
        for indexes in (Int[], [3], [3, 1, 3, 3])
            dx = ones(3)
            grad, value = autodiff(
                ReverseWithPrimal, Const(sum_rows), Active, Duplicated(x, dx), Active(0.5), Const(indexes),
            )
            @test value == 0.5 * sum(x[indexes])
            @test grad[2] == sum(x[indexes])
            @test dx == [1 + 0.5 * count(==(i), indexes) for i in eachindex(x)]
        end

        # Also check that the pass is wired into the derivative pipeline
        # on the Julia version and bounds setting that exposed the cost.
        if VERSION < v"1.11" && Base.JLOptions().check_bounds != 1
            io = IOBuffer()
            Enzyme.Compiler.enzyme_code_llvm(
                io, sum_rows, Active,
                Tuple{Duplicated{Vector{Float64}}, Active{Float64}, Const{Vector{Int}}};
                returnPrimal = true, debuginfo = :none, dump_module = true,
            )
            @test occursin(r"(?m)^define private .*@diffejulia_record_sum_[^\n]*\bnoalias\b", String(take!(io)))
        end
    finally
        Enzyme.Compiler.SharedCalleeDerivatives[] = before
    end
end
