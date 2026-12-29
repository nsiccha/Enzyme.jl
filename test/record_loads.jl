using Enzyme, LLVM, LinearAlgebra, Test

# A record that holds a number and an array. A Float16 or Float32 field is
# followed by padding before the array pointer.
struct NumberAndArray{T, A}
    x::T
    a::A
end

@static if VERSION >= v"1.11-"
    # Base clears the floating field with a null pointer store. This gave
    # Enzyme two types for one location on front deletion and, with
    # --check-bounds=yes, on insertion.
    function edit_record(t, ::Val{op}) where {op}
        w = [NumberAndArray(t, zeros(2, 2)), NumberAndArray(2t, zeros(2, 2))]
        if op === :insert
            insert!(w, 2, NumberAndArray(4t, zeros(2, 2)))
            return w[2].x
        elseif op === :pop
            return pop!(w).x
        elseif op === :popfirst
            return popfirst!(w).x
        elseif op === :delete
            deleteat!(w, 1)
        elseif op === :resize
            resize!(w, 1)
        elseif op === :pushfirst
            pushfirst!(w, NumberAndArray(4t, zeros(2, 2)))
        end
        return w[1].x
    end

    @testset "Clearing an inline record with a number and a reference" begin
        for (op, d) in ((:insert, 4), (:pop, 2), (:popfirst, 1), (:delete, 2), (:resize, 1), (:pushfirst, 4))
            edit = Const(Val(op))
            @test autodiff(Reverse, edit_record, Active, Active(0.35), edit)[1][1] == d
            @test only(autodiff(Forward, edit_record, Duplicated(0.35, 1.0), edit)) == d
        end
    end
end

# Each copies its record argument whole into its result, which Julia 1.10 emits
# as one load of the whole record.
@noinline nest(r, D) = NumberAndArray(r, D)
@noinline pair(r) = (r, 1)
@noinline inner_number(r) = r.x.x
@noinline function copy_elements!(w, v)
    for i in eachindex(v, w)
        @inbounds w[i] = v[i]
    end
    return w
end

copy_through(t, D) = inner_number(nest(NumberAndArray(t, D), D))
copy_into_tuple(t, D) = pair(NumberAndArray(t, D))[1].x
copy_vector(t, D) = copy_elements!(
    Vector{NumberAndArray{typeof(t), typeof(D)}}(undef, 2),
    [NumberAndArray(t, D), NumberAndArray(2t, D)],
)[2].x

@testset "Reverse through a copy of a record holding a number and an array" begin
    for T in (Float16, Float32, Float64)
        D = T[0 0; 1 0]
        t = T(0.35)
        for (f, d) in ((copy_through, 1), (copy_into_tuple, 1), (copy_vector, 2))
            # Integer-load annotations preserve the number's type even when
            # Julia copies it together with its padding in one integer load.
            @test autodiff(Reverse, f, Active, Active(t), Const(D))[1][1] == d
            @test autodiff(set_runtime_activity(Reverse), f, Active, Active(t), Const(D))[1][1] == d
            dD = zero(D)
            res = autodiff(ReverseWithPrimal, f, Active, Active(t), Duplicated(D, dD))
            @test res[1][1] == d
            @test res[2] == f(t, D)
            @test all(iszero, dD)
            @test autodiff(Forward, f, Duplicated(t, one(t)), Const(D))[1] == d
        end
        fwd, rev = autodiff_thunk(
            ReverseSplitWithPrimal, Const{typeof(copy_through)}, Active, Active{T}, Const{Matrix{T}},
        )
        tape, primal, _ = fwd(Const(copy_through), Active(t), Const(D))
        @test primal == t
        @test rev(Const(copy_through), Active(t), Const(D), one(T), tape)[1][1] == 1
    end
end

@testset "Split mode of a call whose record argument and result are mixed" begin
    D = Float32[0 0; 1 0]
    r = NumberAndArray(0.35f0, copy(D))
    dr = Ref(NumberAndArray(0.0f0, zero(D)))
    RT = NumberAndArray{typeof(r), Matrix{Float32}}
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(nest)}, MixedDuplicated{RT},
        MixedDuplicated{typeof(r)}, Const{Matrix{Float32}},
    )
    tape, primal, shadow = fwd(Const(nest), MixedDuplicated(r, dr), Const(D))
    @test primal.x === r
    seed = NumberAndArray(NumberAndArray(1.5f0, shadow[].x.a), shadow[].a)
    rev(Const(nest), MixedDuplicated(r, dr), Const(D), seed, tape)
    @test dr[].x == 1.5f0
end

# The case this was reported from: arrays read from non-const globals make each
# broadcast a call Enzyme differentiates at run time, and `t .* D` nested in a
# second broadcast is a `Broadcasted` record that the outer one holds whole.
real_base = Float32[4 0; 1 9]
real_step = Float32[0 0; 1 0]
complex_base = ComplexF32[4 0; 1 + 2im 9]
complex_step = ComplexF32[0 0; 1 0]

@testset "Reverse through a nested broadcast of non-const globals" begin
    for f in (
            t -> (real_base .+ t .* real_step)[2, 1],
            t -> (t .* real_step .* 1.0f0)[2, 1],
            t -> real((complex_base .+ t .* complex_step)[2, 1]),
        )
        @test autodiff(Forward, Const(f), Duplicated(0.35f0, 1.0f0))[1] == 1
        @test autodiff(Reverse, Const(f), Active, Active(0.35f0))[1][1] == 1
    end
    hermitian_entry = t -> real(Matrix(Hermitian(complex_base .+ t .* complex_step, :L))[1, 2])
    @test autodiff(Forward, Const(hermitian_entry), Duplicated(0.35f0, 1.0f0))[1] == 1
    @test autodiff(Reverse, Const(hermitian_entry), Active, Active(0.35f0))[1][1] == 1
    ib = Base.inferencebarrier
    nested_tuple = t -> ib(x -> x[2][1].x)(ib(tuple)(1, ib(tuple)(NumberAndArray(t, real_step), 2)))
    @test autodiff(Reverse, Const(nested_tuple), Active, Active(0.35f0))[1][1] == 1
end

@noinline nest_unsplit(r, D) = NumberAndArray(r, D)
copy_unsplit(t, D) = inner_number(nest_unsplit(NumberAndArray(t, D), D))

@testset "Whole-record derivatives without splitting the load" begin
    # Integer-load annotations also carry the adjoint through Julia 1.10's
    # whole-record load when the explicit splitting pass is disabled.
    previous = Enzyme.Compiler.SplitRecordLoads[]
    try
        Enzyme.Compiler.SplitRecordLoads[] = false
        d = autodiff(Reverse, copy_unsplit, Active, Active(0.35f0), Const(Float32[0 0; 1 0]))[1][1]
        @test d == 1
    finally
        Enzyme.Compiler.SplitRecordLoads[] = previous
    end
end

@testset "split_record_loads! on IR" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        obj = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        p0(T) = typed ? "$T*" : "ptr"
        p11(T) = typed ? "$T addrspace(11)*" : "ptr addrspace(11)"
        mixed = "{ float, $obj }"
        nested = "{ $mixed, double }"
        ir = """
        target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
        target triple = "x86_64-linux-gnu"

        define void @mixed($(p0(mixed)) %dst, $(p11(mixed)) %src) {
        top:
          %v = load $mixed, $(p11(mixed)) %src, align 8, !tbaa !0
          store $mixed %v, $(p0(mixed)) %dst, align 8
          ret void
        }

        define void @nested($(p0(nested)) %dst, $(p11(nested)) %src) {
        top:
          %v = load $nested, $(p11(nested)) %src, align 8
          store $nested %v, $(p0(nested)) %dst, align 8
          ret void
        }

        define void @untouched($(p0("[2 x double]")) %a, $(p0("{ double, i64 }")) %b, $(p0(mixed)) %c) {
        top:
          %floats = load [2 x double], $(p0("[2 x double]")) %a, align 8
          %numbers = load { double, i64 }, $(p0("{ double, i64 }")) %b, align 8
          %volatile = load volatile $mixed, $(p0(mixed)) %c, align 8
          ret void
        }

        !0 = !{!1, !1, i64 0}
        !1 = !{!"jtbaa_const", !2, i64 0}
        !2 = !{!"jtbaa"}
        """
        mod = parse(LLVM.Module, ir)
        Enzyme.Compiler.split_record_loads!(mod)
        @test LLVM.verify(mod) === nothing

        loads(f) = [inst for bb in LLVM.blocks(f) for inst in LLVM.instructions(bb) if inst isa LLVM.LoadInst]
        fns = LLVM.functions(mod)

        mixed_loads = loads(fns["mixed"])
        @test length(mixed_loads) == 2
        @test mixed_loads[1].value_type isa LLVM.FloatingPointType
        @test LLVM.alignment(mixed_loads[1]) == 8 && LLVM.alignment(mixed_loads[2]) == 8
        @test all(l -> haskey(l.metadata, "tbaa"), mixed_loads)

        nested_loads = loads(fns["nested"])
        @test length(nested_loads) == 3
        @test [LLVM.alignment(l) for l in nested_loads] == [8, 8, 8]

        untouched = loads(fns["untouched"])
        @test length(untouched) == 3
        @test all(l -> l.value_type isa Union{LLVM.StructType, LLVM.ArrayType}, untouched)
    end
end
