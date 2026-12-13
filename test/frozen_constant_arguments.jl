using Enzyme, LLVM, Test

# LLVM can freeze a by-value Const record before extracting its pointer fields.
# That must not erase the origin of a pointer stored beside active data.

function frozen_record_ir(typed, shape)
    obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    objp = typed ? "{} addrspace(10)**" : "ptr"
    data = typed ? "double addrspace(11)*" : "ptr addrspace(11)"
    record = "{ $obj, i64 }"
    slot = "{ $obj, $obj }"
    slotp = typed ? "$slot*" : "ptr"
    extract = if shape == :record
        "%frozen = freeze $record %record\n%b = extractvalue $record %frozen, 0"
    elseif shape == :pointer
        "%field = extractvalue $record %record, 0\n%b = freeze $obj %field"
    elseif shape == :mixed
        "%mixed = insertvalue $record %record, $obj %active, 0\n%frozen = freeze $record %mixed\n%b = extractvalue $record %frozen, 0"
    else
        "%b = extractvalue $record %record, 0"
    end
    return """
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
    define double @f($record %record, $obj %active) {
      $extract
      %slot = alloca $slot, align 8
      %p0 = getelementptr inbounds $slot, $slotp %slot, i64 0, i32 0
      %p1 = getelementptr inbounds $slot, $slotp %slot, i64 0, i32 1
      store $obj %b, $objp %p0, align 8
      store $obj %active, $objp %p1, align 8
      %reload = load $obj, $objp %p0, align 8
      %other = load $obj, $objp %p1, align 8
      %bp = addrspacecast $obj %reload to $data
      %ap = addrspacecast $obj %other to $data
      %x = load double, $data %bp, align 8
      %y = load double, $data %ap, align 8
      %out = fmul double %x, %y
      ret double %out
    }
    """
end

function frozen_record_tags(shape, constant)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, frozen_record_ir(LLVM.supports_typed_pointers(ctx), shape))
        @test LLVM.verify(mod) === nothing
        f = mod.functions["f"]
        activity = Enzyme.API.CDIFFE_TYPE[
            constant ? Enzyme.API.DFT_CONSTANT : Enzyme.API.DFT_DUP_ARG,
            Enzyme.API.DFT_DUP_ARG,
        ]
        Enzyme.Compiler.mark_constant_fields!(mod, f, activity)
        @test LLVM.verify(mod) === nothing
        tags = Dict{String, Bool}()
        for bb in f.blocks, inst in bb.instructions
            if inst isa LLVM.StoreInst
                tags[inst.operands[1].name] = haskey(inst.metadata, Enzyme.Compiler.CONSTANT_FIELD_STORE)
            elseif inst isa LLVM.LoadInst && inst.name in ("reload", "other")
                tags[inst.name] = Enzyme.Compiler.is_constant_field_load(inst)
            end
        end
        return tags
    end
end

@testset "Frozen constant arguments keep their field activity" begin
    for shape in (:plain, :record, :pointer, :mixed), constant in (true, false)
        @testset "$shape, constant=$constant" begin
            tags = frozen_record_tags(shape, constant)
            @test tags["b"] == (constant && shape != :mixed)
            @test tags["reload"] == (constant && shape != :mixed)
            @test !tags["active"]
            @test !tags["other"]
        end
    end
end
