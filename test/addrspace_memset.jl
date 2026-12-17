using Enzyme, Test
using Enzyme: LLVM

# `f` fills part of a `[4 x double]` slot through a pointer in address space 11 that is a
# cast of a pointer to another type, and reads an element.
function memset_module(; length_type = "i64", dest = "cast")
    typed = LLVM.supports_typed_pointers(LLVM.context())
    ptr(T, AS = 0) = string(typed ? T : "ptr", AS == 0 ? "" : " addrspace($AS)", typed ? "*" : "")
    memset = "@llvm.memset.p11$(typed ? "i8" : "").$length_type"
    return parse(
        LLVM.Module, """
        declare void $memset($(ptr("i8", 11)) nocapture writeonly, i8, $length_type, i1 immarg)

        define double @f(i1 %c) {
        top:
          %a = alloca [4 x double], align 8
          %b = alloca [4 x double], align 8
          %a11 = addrspacecast $(ptr("[4 x double]")) %a to $(ptr("[4 x double]", 11))
          %b11 = addrspacecast $(ptr("[4 x double]")) %b to $(ptr("[4 x double]", 11))
          %either = select i1 %c, $(ptr("[4 x double]", 11)) %a11, $(ptr("[4 x double]", 11)) %b11
          %second = getelementptr [4 x double], $(ptr("[4 x double]", 11)) %a11, i64 0, i64 1
          %cast = bitcast $(ptr("[4 x double]", 11)) %a11 to $(ptr("i8", 11))
          %castselect = bitcast $(ptr("[4 x double]", 11)) %either to $(ptr("i8", 11))
          %castgep = bitcast $(ptr("double", 11)) %second to $(ptr("i8", 11))
          call void $memset($(ptr("i8", 11)) align 8 %$dest, i8 0, $length_type 24, i1 false), !kept !0
          %p = getelementptr [4 x double], $(ptr("[4 x double]")) %a, i64 0, i64 1
          %v = load double, $(ptr("double")) %p, align 8
          ret double %v
        }

        !0 = !{}
        """
    )
end

function propagate_addrspaces!(mod::LLVM.Module)
    LLVM.@dispose pb = LLVM.PassBuilder() begin
        LLVM.register!(pb, Enzyme.Compiler.IndexCastMemsetDestsPass())
        LLVM.register!(pb, Enzyme.Compiler.RestoreMemsetLengthTypesPass())
        LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
            Enzyme.Compiler.add_propagate_addrspaces!(fpm)
        end
        LLVM.run!(pb, mod)
    end
    return mod
end

memsets(mod) = [
    inst for bb in mod.functions["f"].blocks for inst in bb.instructions
        if Enzyme.Compiler.is_memset(inst)
]

@testset "Memset in address space 11: $dest, $length_type" for
    dest in ("cast", "castselect", "castgep"), length_type in ("i64", "i32")
    LLVM.Context() do ctx
        mod = propagate_addrspaces!(memset_module(; dest, length_type))
        @test LLVM.verify(mod) === nothing
        memset = only(memsets(mod))
        # The slot is addressed directly, and the call is otherwise the one it was.
        @test memset.operands[1].value_type.addrspace == 0
        @test memset.called_type.parameters[3] == memset.operands[3].value_type
        @test string(memset.operands[3].value_type) == length_type
        @test convert(Int, memset.operands[3]) == 24
        @test haskey(memset.metadata, "kept")
        LLVM.dispose(mod)
    end
end

# The shadow of a vector that a callee may grow is addressed by a pointer saved as an
# `i8*`. The reverse pass zeroes it where the literal stored its zeros, through a pointer
# in address space 13 that is a cast of an offset into the saved one. That memset crashed
# the compiler on Julia 1.10.
@noinline function grow_weighted!(v::Vector{Float64}, k::Float64)
    push!(v, k)
    s = 0.0
    @inbounds for i in eachindex(v)
        s += (v[i] + i) * k
    end
    return s * s
end
@noinline grow_literal(k) = grow_weighted!([1.0, 0.0, 0.0], k)
grow_nested(k) = grow_literal(k) * k

# The sum in `grow_weighted!`: the literal sums to 1 and the four indices to 10.
grow_weighted_sum(k) = 11k + k^2

@testset "Zeroed shadow of a literal that a callee grows" begin
    k = 1.5
    s, ds = grow_weighted_sum(k), 11 + 2k
    @test grow_literal(k) ≈ s^2
    @test gradient(Reverse, grow_literal, k)[1] ≈ 2s * ds
    @test gradient(Reverse, grow_nested, k)[1] ≈ 2s * ds * k + s^2

    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(grow_literal)}, Active, Active{Float64}
    )
    tape, primal, _ = forward(Const(grow_literal), Active(k))
    @test primal ≈ s^2
    @test reverse(Const(grow_literal), Active(k), 1.0, tape)[1][1] ≈ 2s * ds
end
