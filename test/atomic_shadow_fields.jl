using Enzyme, Test
using Enzyme.EnzymeRules
using Enzyme.Compiler: LLVM

# The only use of this shadow after initialization is an atomic addition.
asf_pick(t) = t.b[1] > 1 ? t.r : t.q
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(asf_pick)}, ::Type, t::Const,
    )
    primal = EnzymeRules.needs_primal(config) ? asf_pick(t.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? Ref(0.0) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end
EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(asf_pick)}, ::Type, ::Nothing, ::Const) = (nothing,)
asf_ref(t, x) = asf_pick(t)[] * x[2]
asf_written(t, x) = (t.r[] = x[1]; asf_pick(t)[] * x[2])

# The reverse rule reads the first field of the shadow but never the second.
# Both fields need a slot when the allocation is split.
mutable struct ASFPair
    first::Float64
    second::Float64
end
asf_pair(x) = ASFPair(x[1], 0.25)
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(asf_pair)}, ::Type, x::Duplicated,
    )
    primal = EnzymeRules.needs_primal(config) ? asf_pair(x.val) : nothing
    shadow = ASFPair(0.0, 0.0)
    return EnzymeRules.AugmentedReturn(primal, EnzymeRules.needs_shadow(config) ? shadow : nothing, shadow)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(asf_pair)}, ::Type, shadow::ASFPair, x::Duplicated,
    )
    x.dval[1] += shadow.first
    return (nothing,)
end
asf_fields(x) = (p = asf_pair(x); 3 * p.first + p.second * x[2])

@testset "Atomic updates of local shadows" begin
    for atomic in (false, true)
        mode = set_atomic_add(Reverse, atomic)
        x = [0.5, 1.5]
        for f in (asf_ref, asf_written)
            t = (; b = zeros(2), r = Ref(0.0), q = Ref(0.25))
            dx = zero(x)
            autodiff(mode, f, Active, Const(t), Duplicated(x, dx))
            @test dx == [0.0, 0.25]
        end
        dx = zero(x)
        autodiff(mode, asf_fields, Active, Duplicated(x, dx))
        @test dx == [3.0, 0.25]
    end
end

@testset "AllocOpt sees a read at the offset of each local atomic update" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i64*" : "ptr"
        mod = parse(
            LLVM.Module, """
            declare $ptr @julia.gc_alloc_obj()
            define void @updates($ptr %external) {
                %base = call $ptr @julia.gc_alloc_obj()
                %field = getelementptr i64, $ptr %base, i64 1
                %a = atomicrmw add $ptr %field, i64 1 monotonic, align 8
                %b = cmpxchg $ptr %base, i64 0, i64 1 acq_rel acquire, align 8
                %c = atomicrmw add $ptr %external, i64 1 monotonic, align 8
                ret void
            }
            """
        )
        fn = mod.functions["updates"]
        before = string(fn)
        @test Enzyme.Compiler.stash_gc_alloc_types!(fn) == (VERSION < v"1.13-")
        @test LLVM.verify(mod) === nothing
        if VERSION < v"1.13-"
            reads = [i for i in LLVM.entry(fn).instructions if i isa LLVM.LoadInst]
            @test [i.operands[1].name for i in reads] == ["field", "base"]
            @test all(i.ordering == LLVM.AtomicOrdering.Unordered && i.alignment == 8 for i in reads)
        else
            @test string(fn) == before
        end
    end
end
