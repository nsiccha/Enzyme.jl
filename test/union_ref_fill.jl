using Enzyme, Test
using Enzyme.Compiler: LLVM, GPUCompiler

struct EmptyBuffer end

struct FloatPayload
    index::Int64
    value::Float64
end

struct IntegerPayload
    index::Int64
    value::Int64
end

function union_payload_load_type(T; offset = 8, byref = GPUCompiler.MUT_REF)
    return LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ptr = typed ? "i8*" : "ptr"
        loadptr = typed ? "double*" : "ptr"
        cast = typed ? "%typed = bitcast i8* %field to double*" : ""
        address = typed ? "%typed" : "%field"
        attrs = "\"enzymejl_parmtype\"=\"$(UInt(Enzyme.Compiler.unsafe_to_pointer(T)))\" " *
            "\"enzymejl_parmtype_ref\"=\"$(UInt(byref))\""
        GC.@preserve T begin
            mod = parse(
                LLVM.Module, """
                target datalayout = "e-p:64:64"
                define double @load_payload($ptr $attrs %data) {
                    %field = getelementptr i8, $ptr %data, i64 $offset
                    $cast
                    %value = load double, $loadptr $address
                    ret double %value
                }
                """
            )
            try
                LLVM.verify(mod)
                fn = mod.functions["load_payload"]
                # Typing a data load must not narrow the boxed value itself.
                @test Enzyme.Compiler.abs_typeof(first(fn.parameters), nothing) == (true, T, byref)
                load = only(inst for bb in fn.blocks for inst in bb.instructions if inst isa LLVM.LoadInst)
                return Enzyme.Compiler.abs_typeof(load, nothing)
            finally
                LLVM.dispose(mod)
            end
        end
    end
end

@testset "Boxed union payload inference" begin
    for byref in (GPUCompiler.MUT_REF, GPUCompiler.BITS_REF)
        for U in (FloatPayload, Union{Nothing, FloatPayload}, Union{Missing, EmptyBuffer, FloatPayload})
            @test union_payload_load_type(U; byref) == (true, Float64, GPUCompiler.BITS_VALUE)
        end
        for U in (
                Union{Nothing, FloatPayload, IntegerPayload},
                Union{Nothing, FloatPayload, AbstractVector},
                Union{Nothing, FloatPayload, Type{Int}},
                Union{Nothing, Missing, EmptyBuffer},
            )
            @test !first(union_payload_load_type(U; byref))
        end
        # A type-tag load precedes the payload, and may refer to any union arm.
        @test !first(union_payload_load_type(Union{Nothing, FloatPayload}; offset = -8, byref))
    end
    # Loading a boxed union from a raw pointer slot may still yield `nothing`;
    # it is not a load from the union object's payload.
    @test !first(union_payload_load_type(Ptr{Union{Nothing, Base.RefValue{Float64}}}; byref = GPUCompiler.BITS_VALUE))
end

function union_buffer_square(x, slot)
    out = slot[]
    if out === nothing || out === missing || out isa EmptyBuffer
        return zero(x[1])
    end
    fill!(out, one(eltype(out)))
    out[2] = x[1]^2
    return out[2]
end

function union_buffer_store_square(x, slot)
    out = slot[]
    out[1] = one(eltype(out))
    out[2] = x[1]^2
    return out[2]
end

function union_reference_fill_square(x, slot)
    out = fill!(slot[], 1.0)
    out[2] = x[1]^2
    return out[2]
end

# LLVM turns a zero fill into `llvm.memset`; without the payload layout, Julia
# 1.10 stopped with `EnzymeNoTypeError` (`Cannot deduce type of memset`)
# instead of returning a wrong gradient.
function union_reference_zero_fill_square(x, slot)
    out = fill!(slot[], 0.0)
    out[2] = x[1]^2
    return out[2]
end

@testset "Union reference fill gradient: $(nameof(f)), shadow seed $seed" for f in (union_reference_fill_square, union_reference_zero_fill_square), seed in (0.0, 3.0)
    x = [0.1]
    dx = zero(x)
    slot = Ref{Union{Nothing, Vector{Float64}}}(zeros(2))
    shadow = make_zero(slot)
    # A nonzero seed is a derivative on the buffer's final contents: it adds to
    # the gradient through `out[2]`, and the fill must still clear the
    # derivative of the overwritten values.
    fill!(shadow[], seed)
    result = autodiff(
        ReverseWithPrimal, f, Active,
        Duplicated(x, dx), Duplicated(slot, shadow),
    )
    @test result[2] == x[1]^2
    @test dx == [2x[1] * (1 + seed)]
    @test shadow[] == zeros(2)
end

@testset "Fill through a boxed union reference" begin
    for T in (Float32, Float64), dims in ((2,), (2, 2))
        A = typeof(zeros(T, dims))
        for U in (A, Union{Nothing, A}, Union{Missing, A}, Union{Nothing, Missing, EmptyBuffer, A})
            x = T[0.125]
            dx = zero(x)
            slot = Ref{U}(zeros(T, dims))
            shadow = make_zero(slot)
            for call in 1:2
                fill!(dx, zero(T))
                # A nonzero seed checks that a constant fill clears the old
                # buffer's derivative as well as avoiding new contributions.
                fill!(shadow[], T(3))
                result = autodiff(
                    ReverseWithPrimal, union_buffer_square, Active,
                    Duplicated(x, dx), Duplicated(slot, shadow),
                )
                @test result[2] == x[1]^2
                @test dx == T[2x[1] * 4]
                @test shadow[] == zeros(T, dims)
                @test x == T[0.125]
            end
            fill!(dx, zero(T))
            fill!(shadow[], zero(T))
            result = autodiff(
                ReverseWithPrimal, union_buffer_square, Active,
                Duplicated(x, dx), Duplicated(slot, shadow),
            )
            @test result[2] == x[1]^2
            @test dx == T[2x[1]]
            @test shadow[] == zeros(T, dims)

            fill!(dx, zero(T))
            result = autodiff(
                ReverseWithPrimal, union_buffer_store_square, Active,
                Duplicated(x, dx), Duplicated(slot, shadow),
            )
            @test result[2] == x[1]^2
            @test dx == T[2x[1]]
            @test shadow[] == zeros(T, dims)

            fill!(dx, T(0.5))
            fill!(shadow[], T(3))
            tangent, primal = autodiff(
                ForwardWithPrimal, union_buffer_square, Duplicated,
                Duplicated(x, dx), Duplicated(slot, shadow),
            )
            expected_shadow = zeros(T, dims)
            expected_shadow[2] = x[1]
            @test primal == x[1]^2
            @test tangent == x[1]
            @test shadow[] == expected_shadow
            @test dx == T[0.5]
        end
        for absent in (nothing, missing, EmptyBuffer())
            U = Union{typeof(absent), A}
            slot = Ref{U}(absent)
            shadow = Ref{U}(absent)
            x = T[0.125]
            dx = zero(x)
            result = autodiff(
                ReverseWithPrimal, union_buffer_square, Active,
                Duplicated(x, dx), Duplicated(slot, shadow),
            )
            @test result[2] == zero(T)
            @test dx == zero(x)
            @test slot[] === absent
            @test shadow[] === absent
        end
    end
end
