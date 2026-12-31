using Enzyme, Test
using Enzyme.Compiler: LLVM

# The result of a reshape is a new array header. Returning that header does
# not make its contents active, but every call must agree on their activity.
function returned_reshape_marks(kind)
    ptr = Base.libllvm_version.major < 16 ? "double*" : "ptr"
    linkage = kind == :external ? "" : "internal"
    source = kind == :mixed ? "%active" : "%constant"
    read_only = kind in (:read, :field)
    if kind == :field
        storage = ptr == "ptr" ? "ptr" : "$ptr*"
        base = ptr == "ptr" ? "%in" : "%tuple"
        convert_base = ptr == "ptr" ? "" : "%tuple = bitcast $ptr %in to $storage"
        field = """
            $convert_base
            %slot = getelementptr inbounds $ptr, $storage $base, i64 1
            %array = load atomic $ptr, $storage %slot unordered, align 8
        """
        array = "%array"
    else
        field = ""
        array = "%in"
    end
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
    target datalayout = "e-p:64:64"
    declare $ptr @ijl_reshape_array($ptr, $ptr, $ptr)
    declare void @write($ptr nocapture) "enzyme_inactive"
    define $linkage $ptr @helper($ptr %in, $ptr %out, i1 %c) {
      $field
      %shape = call $ptr @ijl_reshape_array($ptr null, $ptr $array, $ptr null)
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
            shape = only(mod.functions["ijl_reshape_array"].uses).user
            calls = [u.user for u in mod.functions["helper"].uses]
            @test length(calls) == 2
            @test haskey(shape.metadata, "enzyme_inactive") == read_only
            tag = Enzyme.Compiler.RESHAPE_SOURCE
            @test haskey(shape.metadata, tag) == read_only
            if read_only
                @test [convert(String, s) for s in shape.metadata[tag].operands] == ["2", "3"]
            end
            kinds = Enzyme.Compiler.CallerActivityKinds(mod)
            for (i, call) in enumerate(calls)
                @test !haskey(call.metadata, "enzyme_inactive")
                @test haskey(call.metadata, "enzyme_inactive_val") == read_only
                @test haskey(call.metadata, tag) == read_only
                if read_only
                    expected = kind == :field ? ["1", "3", "8"] : ["1", "3"]
                    @test [convert(String, s) for s in call.metadata[tag].operands] == expected
                    # Either mark by itself prevents sharing. Leave one of each to strip.
                    delete!(call.metadata, i == 1 ? "enzyme_inactive_val" : tag)
                end
                @test Enzyme.Compiler.has_caller_activity(call.ref, kinds) == read_only
            end
            Enzyme.Compiler.strip_activity_inactive_md!(mod)
            @test !haskey(shape.metadata, tag)
            for call in calls
                @test !haskey(call.metadata, tag)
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

@noinline function rcr_copy_and_reshape(a)
    v = copy(a)
    return v, reshape(v, (3, 1))
end

rcr_constant_copy(q, w) = sum(q .* first(rcr_copy_and_reshape(w)))
rcr_active_copy(q, w) = sum(last(rcr_copy_and_reshape(q .* w)))

@testset "A helper returns a reshaped constant array" begin
    @testset "A copy and a reshape sharing its storage" begin
        # Reverse needs to know that Julia 1.10's jl_reshape_array keeps the
        # storage alive even when the caller uses only the unreshaped copy.
        q = [1.0, 0.5, 2.0]
        w = [1.5, 4.0, 1.2]
        saved_q, saved_w = copy(q), copy(w)
        for f in (rcr_constant_copy, rcr_active_copy)
            dq = zero(q)
            autodiff(Reverse, f, Active, Duplicated(q, dq), Const(w))
            @test dq ≈ saved_w
            @test q == saved_q
            @test w == saved_w
        end
    end
    for kind in (:read, :field, :mixed, :write, :other, :external, :aggregate, :inactive)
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
