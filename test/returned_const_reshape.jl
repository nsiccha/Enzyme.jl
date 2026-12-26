using Enzyme, Test
using Enzyme.Compiler: LLVM

# The result of a reshape is a new array header. Returning that header does
# not make its contents active, but every call must agree on their activity.
function returned_reshape_marks(kind)
    ptr = Base.libllvm_version.major < 16 ? "double*" : "ptr"
    linkage = kind == :external ? "" : "internal"
    source = kind == :mixed ? "%active" : "%constant"
    record = "{ $ptr, i64 }"
    via = ptr == "ptr" ? "ptr %b" : "$record* %address"
    cast = ptr == "ptr" ? "" : "%address = bitcast $ptr %b to $record*"
    use = if kind == :write
        "store double 0.0, $ptr %b"
    elseif kind == :aggregate
        """
        $cast
        %record = load $record, $via
        %element = extractvalue $record %record, 0
        store double 0.0, $ptr %element
        """
    elseif kind == :inactive
        "call void @write($ptr %b)"
    else
        ""
    end
    result = kind == :other ? """
            br i1 %c, label %first, label %second
          first:
            ret $ptr %shape
          second:
            ret $ptr %out
        """ : "ret $ptr %shape"
    ir = """
    declare $ptr @ijl_reshape_array($ptr, $ptr, $ptr)
    declare void @write($ptr nocapture) "enzyme_inactive"
    define $linkage $ptr @helper($ptr %in, $ptr %out, i1 %c) {
      %shape = call $ptr @ijl_reshape_array($ptr null, $ptr %in, $ptr null)
      store double 1.0, $ptr %out
      $result
    }
    define double @f($ptr %constant, $ptr %active, i1 %condition) {
      %a = call $ptr @helper($ptr %constant, $ptr %active, i1 %condition)
      %b = call $ptr @helper($ptr $source, $ptr %active, i1 %condition)
      $use
      %x = load double, $ptr %a
      %y = load double, $ptr %b
      %s = fadd double %x, %y
      ret double %s
    }
    """
    return LLVM.Context() do _
        mod = parse(LLVM.Module, ir)
        try
            LLVM.verify(mod)
            f = mod.functions["f"]
            act = Enzyme.API.CDIFFE_TYPE[Enzyme.API.DFT_CONSTANT, Enzyme.API.DFT_DUP_ARG, Enzyme.API.DFT_CONSTANT]
            Enzyme.Compiler.mark_constant_fields!(mod, f, act)
            shape = first(first(mod.functions["helper"].blocks).instructions)
            calls = [u.user for u in mod.functions["helper"].uses]
            @test length(calls) == 2
            @test haskey(shape.metadata, "enzyme_inactive") == (kind == :read)
            kinds = Enzyme.Compiler.CallerActivityKinds(mod)
            for call in calls
                @test !haskey(call.metadata, "enzyme_inactive")
                @test haskey(call.metadata, "enzyme_inactive_val") == (kind == :read)
                @test Enzyme.Compiler.has_caller_activity(call.ref, kinds) == (kind == :read)
            end
            Enzyme.Compiler.strip_activity_inactive_md!(mod)
            for call in calls
                @test !haskey(call.metadata, "enzyme_inactive_val")
                @test !Enzyme.Compiler.has_caller_activity(call.ref, kinds)
            end
            LLVM.verify(mod)
        finally
            LLVM.dispose(mod)
        end
    end
end

@noinline function rcr_matrix!(data, out, x)
    out[1] = x[1]^2
    return reshape(data[2], 2, 2)
end

function rcr_product(data, out, x)
    matrix = rcr_matrix!(data, out, x)
    return matrix[1, 2] * out[1]
end

@testset "A helper returns a reshaped constant array" begin
    for kind in (:read, :mixed, :write, :other, :external, :aggregate, :inactive)
        @testset "$kind" begin
            returned_reshape_marks(kind)
        end
    end
    @testset "An active write by the same helper" begin
        data = (zeros(4), [1.0, 2.0, 3.0, 4.0])
        x = [2.0]
        dx = zero(x)
        autodiff(Reverse, rcr_product, Active, Const(data), Duplicated(zeros(1), zeros(1)), Duplicated(x, dx))
        @test dx == [12.0]
        @test only(autodiff(Forward, rcr_product, Const(data), Duplicated(zeros(1), zeros(1)), Duplicated(x, [1.0]))) == 12.0
        ddata = Enzyme.make_zero(data)
        fill!(dx, 0)
        autodiff(Reverse, rcr_product, Active, Duplicated(data, ddata), Duplicated(zeros(1), zeros(1)), Duplicated(x, dx))
        @test dx == [12.0]
        @test ddata == (zeros(4), [0.0, 0.0, 4.0, 0.0])
    end
end
