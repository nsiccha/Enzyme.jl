using Enzyme, Test
import LLVM

const OAP = Enzyme.Compiler

# Keep the branch in the IR. If the reader is the first writer, the read never
# runs. If it is the second writer, the very same read can lose a derivative.
@testset "Which writer can rule out a late read" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        data = typed ? "double*" : "ptr"
        obj = typed ? "double**" : "ptr"
        ir = """
        define double @conditional($obj %r, $obj %a, $obj %b, double %x) {
        entry:
            %p = load $data, $obj %a
            store double %x, $data %p
            %q = load $data, $obj %b
            store double %x, $data %q
            %same = icmp eq $obj %r, %a
            br i1 %same, label %skip, label %take
        take:
            %s = load $data, $obj %r
            %v = load double, $data %s
            ret double %v
        skip:
            ret double %x
        }
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            fn = mod.functions["conditional"]
            r = OAP.ArgumentArray(OAP.FROM_CONST, 1, -1, Vector{Float64}, true, nothing)
            a, b = [OAP.ArgumentArray(OAP.FROM_DUPLICATED, i, -1, Vector{Float64}, true, nothing) for i in 2:3]
            cache = OAP.ArrayAccessCache(OAP.ArrayWalk(true, false))
            @test OAP.late_reads(cache, fn, r, a, nothing).kind == OAP.READS_FIRST_IN_ONE
            @test OAP.late_reads(cache, fn, r, b, nothing).kind == OAP.LATE_READ
            @test length(cache.reads) == 1
            @test length(cache.writes) == 2
            facts = cache.walk.facts[fn]
            @test OAP.one_array_blocks!(fn, facts, true, r, b) === facts.branches[true].run
            @test length(OAP.one_array_blocks!(fn, facts, true, r, a)) == 2
            # A caller checking one batch need not supply its own cache.
            pairs = OAP.late_pairs(fn, [r], [a, b], nothing)
            @test pairs == [(r, w, OAP.late_reads(cache, fn, r, w, nothing)) for w in (a, b)]
        end
    end
end

function read_after_stores(x, r, w)
    w[1][1] = x[1]
    w[2][1] = 2 * x[1]
    w[3][1] = 3 * x[1]
    a = r[1] === w[1] ? x[1] : r[1][1]
    return a * w[1][1] + r[2][1] * w[2][1] + r[3][1] * w[3][1]
end

function array_pair_gradient(x, dx, r, w, dw)
    dx[1] = 0.0
    autodiff(Reverse, Const(read_after_stores), Active, Duplicated(x, dx), Const(r), Duplicated(w, dw))
    return dx[1]
end

@testset "Direct fields and shared storage" begin
    x, dx = [2.0], [0.0]
    r = ([1.0], [3.0], [5.0])
    w = ([0.0], [0.0], [0.0])
    dw = make_zero(w)
    @test array_pair_gradient(x, dx, r, w, dw) == 22
    for i in 1:3, j in 1:3
        input = Base.setindex(r, w[j], i)
        if i == j == 1
            @test array_pair_gradient(x, dx, input, w, dw) == 25
        else
            @test_throws OAP.EnzymeRuntimeActivityError array_pair_gradient(x, dx, input, w, dw)
        end
    end
    # Another array with the same data and sizes takes the read branch.
    GC.@preserve w begin
        other = unsafe_wrap(Array, pointer(w[1]), size(w[1]))
        input = Base.setindex(r, other, 1)
        @test_throws OAP.EnzymeRuntimeActivityError array_pair_gradient(x, dx, input, w, dw)
    end
    @test array_pair_gradient(x, dx, r, w, dw) == 22
end
