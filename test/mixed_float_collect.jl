using Enzyme, LLVM, Test

# A generator that yields `Float64` values at odd positions and `Float32` values at even
# ones. `collect` starts a `Vector{Float64}` and, at the first `Float32`, widens it to a
# `Vector{AbstractFloat}` (`Base.setindex_widen_up_to`), which holds both kinds of boxes.
# Type analysis must not merge the layouts of those boxes: on Julia 1.10 that merge
# aborted the process (`Performed illegal ConcreteType::orIn`). Julia 1.10 also stores
# each new `Float64` box's value as the two 32-bit halves of its bits, which neither
# type analysis nor Forward mode could handle until they were stored whole again.
mixed_float_gen(w, k) = (isodd(j) ? w * j : Float32(w) * j for j in 1:k)

# The callee is hidden from inference, so `collect` is differentiated at run time.
dynamic_collect_sum(w) = sum(Base.inferencebarrier(collect)(mixed_float_gen(w, 4)))
static_collect_sum(w) = sum(collect(mixed_float_gen(w, 4)))

# Boxes of both float types stored into one `Vector{Any}`, then read back.
function boxed_mixed_sum(w)
    values = Any[]
    for j in 1:4
        push!(values, isodd(j) ? w * j : Float32(w) * j)
    end
    return sum(values)::Float64
end

# The derivative, or the exception Enzyme raises where it cannot type a union.
function derivative_or_illegal(mode, f)
    try
        return mode === Reverse ? autodiff(Reverse, f, Active, Active(0.7))[1][1] :
            autodiff(Forward, f, Duplicated(0.7, 1.0))[1]
    catch e
        e isa Enzyme.Compiler.IllegalTypeAnalysisException || rethrow()
        return e
    end
end

@testset "Collect of a generator of Float64 and Float32 values" begin
    want = 1.0 + 2.0 + 3.0 + 4.0
    @testset "dynamic collect" begin
        @test isapprox(dynamic_collect_sum(0.7), 7.0; rtol = 1.0e-6)
        @test autodiff(Reverse, dynamic_collect_sum, Active, Active(0.7))[1][1] ≈ want
        @test autodiff(Forward, dynamic_collect_sum, Duplicated(0.7, 1.0))[1] ≈ want
    end
    # These two pass through a `Union{Float64, Float32}` that type analysis does not
    # always resolve: they must give the derivative or raise, never abort the process
    # (todo 1pszhc5 tracks giving the derivative).
    for f in (static_collect_sum, boxed_mixed_sum)
        @testset "$f" begin
            @test isapprox(f(0.7), 7.0; rtol = 1.0e-6)
            for mode in (Reverse, Forward)
                result = derivative_or_illegal(mode, f)
                @test result isa Enzyme.Compiler.IllegalTypeAnalysisException || result ≈ want
            end
        end
    end
end

# The two 32-bit halves of the bits of `%v`, stored to `%dst` and `%dst + high_offset`,
# the high half first if `high_first`, with the IR `between` between the two stores
# (`PTR` in it names the pointer type).
function split_float_store_ir(typed::Bool; high_first = false, between = "", high_offset = 4)
    p = typed ? "i8*" : "ptr"
    lo_cast = typed ? "%lo.ptr = bitcast i8* %dst to i32*" : ""
    hi_cast = typed ? "%hi.ptr = bitcast i8* %hi.addr to i32*" : ""
    lo_store = "store i32 %lo, $(typed ? "i32* %lo.ptr" : "ptr %dst"), align 8"
    hi_store = "store i32 %hi, $(typed ? "i32* %hi.ptr" : "ptr %hi.addr"), align 4"
    first, second = high_first ? (hi_store, lo_store) : (lo_store, hi_store)
    return """
    define void @halves(double %v, $p %dst, $p %other) {
      %bits = bitcast double %v to i64
      %lo = trunc i64 %bits to i32
      %shift = lshr i64 %bits, 32
      %hi = trunc i64 %shift to i32
      $lo_cast
      %hi.addr = getelementptr inbounds i8, $p %dst, i64 $high_offset
      $hi_cast
      $first
      $(replace(between, "PTR" => p))
      $second
      ret void
    }
    """
end

# The stores of `@halves` after `merge_split_float_stores!`, as (value type, base, offset).
function merged_float_stores(; kwargs...)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, split_float_store_ir(LLVM.supports_typed_pointers(ctx); kwargs...))
        Enzyme.Compiler.merge_split_float_stores!(mod)
        LLVM.verify(mod)
        f = LLVM.functions(mod)["halves"]
        dst = LLVM.parameters(f)[2]
        stores = Any[]
        shifts = 0
        for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
            inst isa LLVM.LShrInst && (shifts += 1)
            inst isa LLVM.StoreInst || continue
            base, offset = Enzyme.Compiler.get_base_and_offset(inst.operands[2])
            push!(stores, (LLVM.value_type(inst.operands[1]) isa LLVM.DoubleType, base == dst, offset))
        end
        (; stores, shifts)
    end
end

@testset "A Float64 stored as the two halves of its bits is stored whole" begin
    for high_first in (false, true)
        r = merged_float_stores(; high_first)
        @test r.stores == [(true, true, 0)]
        @test r.shifts == 0
    end
    # A load between the two stores could read the first half alone.
    r = merged_float_stores(; between = "%x = load i8, PTR %other")
    @test r.stores == [(false, true, 0), (false, true, 4)]
    # Halves that are not adjacent are two values, not one.
    r = merged_float_stores(; high_offset = 8)
    @test r.stores == [(false, true, 0), (false, true, 8)]
end
