using Enzyme, Test, SparseArrays
using Enzyme.Compiler: LLVM

# Unlike a dense view, a view of this vector takes Base's tuple loop in
# _typed_vcat!. The view's offset is added to the loop index before the
# sparse lookup. An untyped offset can make Reverse reject that integer add.
struct GatheredVector <: AbstractVector{Float64}
    base::Vector{Float64}
    values::Vector{Float64}
    slots::SparseVector{Int32, Int}
end

Base.size(v::GatheredVector) = size(v.base)
Base.IndexStyle(::Type{GatheredVector}) = IndexLinear()
@inline function Base.getindex(v::GatheredVector, i::Int)
    @boundscheck checkbounds(v.base, i)
    k = @inbounds v.slots[i]
    return iszero(k) ? @inbounds(v.base[i]) : @inbounds(v.values[k])
end

function gathered_loss(x, base, slots)
    v = GatheredVector(base, x, slots)
    return sum(abs2, vcat(view(v, 2:4), exp.(view(v, 5:6))))
end

@testset "Reverse through a view and a dense vector" begin
    base = collect(1.0:6.0)
    slots = sparsevec([2, 4, 5, 6], Int32[2, 1, 3, 2], 6)
    x = [0.2, -0.3, 0.1]
    dx = zero(x)
    report = Enzyme.derivative_report() do
        autodiff(Reverse, gathered_loss, Active, Duplicated(x, dx), Const(base), Const(slots))
    end
    @test !isempty(report.derivatives)
    for d in report.derivatives
        @test d.findings !== nothing
        @test isempty(
            [
                f.callee for f in d.findings if !f.throw_only &&
                    f.callee in ("runtime_idx_jl_getfield_aug", "jl_box_int64", "jl_box_int32")
            ]
        )
    end
    @test dx ≈ [2x[1], 2x[2] + 2exp(2x[2]), 2exp(2x[3])]
    @test base == collect(1.0:6.0)
    @test x == [0.2, -0.3, 0.1]
end

# Exercise the layout proof independently of whether Julia inlines the
# tuple loop or LLVM recovers the offset type from later uses of the index.
function tuple_field_layouts(parts, branch)
    tracked = LLVM.supports_typed_pointers(LLVM.context()) ? "{} addrspace(10)*" : "ptr addrspace(10)"
    word = "i$(Sys.WORD_SIZE)"
    tag = Enzyme.Compiler.type_test_tag(typeof(parts[1]))
    other = Enzyme.Compiler.type_test_tag(typeof(parts[2]))
    test = if branch === :switch || branch === :shared
        dest = branch === :shared ? "a" : "b"
        "switch $word %tag, label %fail [ $word $tag, label %a $word $other, label %$dest ]"
    elseif branch === :ne
        "%cmp = icmp ne $word $tag, %tag\n br i1 %cmp, label %b, label %a"
    else
        value = branch === :unknown ? 12345 : tag
        "%cmp = icmp eq $word %tag, $value\n br i1 %cmp, label %a, label %b"
    end
    mod = parse(
        LLVM.Module, """
        @ejl_inserted\$1 = external addrspace(10) global {}
        declare $tracked @ijl_get_nth_field_checked($tracked, $word)
        declare $tracked @julia.typeof($tracked)
        define $tracked @pick($word %index) {
        entry:
            %field = call "enzyme_type"="{[-1]:Pointer}" $tracked @ijl_get_nth_field_checked($tracked @ejl_inserted\$1, $word %index)
            %type = call $tracked @julia.typeof($tracked %field)
            %tag = ptrtoint $tracked %type to $word
            $test
        a:
            ret $tracked %field
        b:
            ret $tracked %field
        fail:
            unreachable
        }
        """
    )
    ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
    ctx.inserted_values["inserted\$1"] = parts
    Enzyme.Compiler.narrow_tuple_fields!(mod, ctx)
    LLVM.verify(mod)
    layouts = Dict{String, String}()
    for bb in mod.functions["pick"].blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        for attr in collect(inst.return_attributes)
            attr isa LLVM.StringAttribute && LLVM.kind(attr) == "enzyme_type" || continue
            layouts[bb.name] = LLVM.value(attr)
        end
    end
    return layouts
end

@testset "Only the matching tuple field read gets the boxed layout" begin
    LLVM.Context() do _
        parts = (head = view([1.0, 2.0], 2:2), tail = [3.0])
        offset = fieldoffset(typeof(parts.head), 3)
        for branch in (:switch, :eq, :ne, :shared, :unknown)
            layouts = tuple_field_layouts(parts, branch)
            @test layouts["entry"] == "{[-1]:Pointer}"
            if branch in (:shared, :unknown)
                @test layouts["a"] == layouts["entry"]
            else
                @test occursin("[-1,$offset]:Integer", layouts["a"])
                if branch === :switch
                    @test occursin("Float@double", layouts["b"])
                else
                    @test layouts["b"] == layouts["entry"]
                end
            end
        end
    end
end

# Select either field with the same compiled derivative. The two lanes must
# keep their own shadows, including the offset of the aliased view.
@noinline function tuple_field_loss(x, i)
    parts = (head = view(x, 2:3), tail = x)
    return sum(abs2, getfield(parts, i))
end

@testset "Batched Reverse reads the selected shadow tuple field" begin
    x = [2.0, 3.0, 4.0]
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(tuple_field_loss)}, Active,
        BatchDuplicated{Vector{Float64}, 2}, Const{Int},
    )
    for i in 1:2
        dx, dy = zero(x), zero(x)
        args = (Const(tuple_field_loss), BatchDuplicated(x, (dx, dy)), Const(i))
        tape, value, _ = fwd(args...)
        @test value == tuple_field_loss(x, i)
        rev(args..., (1.0, -2.0), tape)
        expected = i == 1 ? [0.0, 6.0, 8.0] : 2 .* x
        @test dx == expected
        @test dy == -2 .* expected
    end
end
