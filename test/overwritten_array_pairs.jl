using Enzyme, Test
import LLVM

const OAP = Enzyme.Compiler

@testset "Grouped errors keep each reader's instructions" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i64*" : "ptr"
        # A multiline switch, an unnamed argument, a quoted name and metadata
        # all precede the unnamed loads. The pairs are in reverse print order.
        ir = IOBuffer()
        println(
            ir, """
            declare void @change($ptr)
            define void @other($ptr %p) {
                store i64 0, $ptr %p, !tag !1
                ret void
            }
            define void @accesses($ptr %0, i64 %i) {
            entry:
                switch i64 %i, label %done [ i64 0, label %body ]
            body:
                call void @change($ptr %0)
                %"named read" = load i64, $ptr %0, !tag !0"""
        )
        for i in 1:64
            println(ir, "    store i64 $i, $ptr %0")
            println(ir, "    %$i = load i64, $ptr %0")
        end
        println(ir, "    br label %done\ndone:\n    ret void\n}\n!0 = !{i32 42}\n!1 = !{i32 43}")
        LLVM.@dispose mod = parse(LLVM.Module, String(take!(ir))) begin
            LLVM.verify(mod)
            fn = mod.functions["accesses"]
            inst = collect(fn.blocks[2].instructions)
            writer = OAP.ArgumentArray(OAP.FROM_DUPLICATED, 1, -1, Nothing, true, nothing)
            pairs = OAP.LatePair[]
            for i in 65:-1:1
                reader = OAP.ArgumentArray(OAP.FROM_CONST, i, -1, Nothing, true, nothing)
                push!(pairs, (reader, writer, OAP.LateReads(OAP.LATE_READ, inst[2i], inst[2i - 1])))
            end
            text = OAP.overwrite_text(fn, pairs)
            @test length(text) == 130
            # The preceding function can change the number of the metadata node.
            named = only(filter(contains("named read"), split(string(fn), '\n')))
            @test occursin("!tag !", named)
            for pair in pairs
                found = last(pair)
                expected = found.read == inst[2] ? named : string(found.read)
                @test text[found.read] == expected
                @test text[found.write] == string(found.write)
                message = OAP.overwritten_read_message(found, OAP.pair_origin(pair), true, text)
                @test endswith(message, " A store:   $(string(found.write))\n The read:  $expected\n")
            end
            repeated = fill(first(pairs), 64)
            small = OAP.overwrite_text(fn, repeated)
            @test isempty(small)
            for pair in repeated
                OAP.overwritten_read_message(last(pair), OAP.pair_origin(pair), false, small)
            end
            @test length(small) == 2
        end
    end
end

@testset "Readers share the search for writes but keep their own order" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        data = typed ? "double*" : "ptr"
        obj = typed ? "double**" : "ptr"
        ir = """
        define double @ordered($obj %r, $obj %a, $obj %b, $obj %unused, double %x) {
        entry:
            %s = load $data, $obj %r
            %early = load double, $data %s
            %p = load $data, $obj %a
            store double %x, $data %p
            %again = load double, $data %p
            %q = load $data, $obj %b
            %late = load double, $data %q
            %sum = fadd double %early, %again
            %total = fadd double %sum, %late
            ret double %total
        }
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            fn = mod.functions["ordered"]
            r, a, b, unused = [OAP.ArgumentArray(OAP.FROM_CONST, i, -1, Vector{Float64}, true, nothing) for i in 1:4]
            facts = Dict{LLVM.Function, OAP.OffsetFacts}()
            group = OAP.WriterGroup(fn, nothing, [a, b], false, false, facts)
            @test !OAP.may_read_late(group, [unused])
            @test group.writes === nothing
            @test !OAP.may_read_late(group, [r])
            first_writes = group.writes
            @test length(first_writes.accesses) == 1
            @test isempty(first_writes.roots.sure)
            @test OAP.may_read_late(group, [b])
            @test group.writes === first_writes
            @test !OAP.may_read_late(group, [r])
            # A caught error can let a read run after a write even when the
            # ordinary control flow would rule that out.
            caught = OAP.WriterGroup(fn, nothing, [a, b], false, true, facts)
            @test OAP.may_read_late(caught, [r])
            unwritten = OAP.WriterGroup(fn, nothing, [b], false, false, facts)
            @test !OAP.may_read_late(unwritten, [r])
            no_writes = unwritten.writes
            @test isempty(no_writes.accesses)
            @test !OAP.may_read_late(unwritten, [a])
            @test unwritten.writes === no_writes
            # Each Const reader excludes itself. The two subsets have equal length
            # but only [a] contains a store. Neither order may hide b's late read.
            for readers in ([r, a, b], [b, a, r])
                pairs = OAP.late_pairs(fn, readers, [a, b], nothing)
                @test length(pairs) == 1
                @test only(pairs)[1:2] == (b, a)
                @test only(pairs)[3].kind == OAP.LATE_READ
            end
        end
    end
end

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
            @test OAP.one_array_blocks!(fn, facts, true, r, b) === facts.branches[(true, 0)].run
            @test length(OAP.one_array_blocks!(fn, facts, true, r, a)) == 2
            # A caller checking one batch need not supply its own cache.
            pairs = OAP.late_pairs(fn, [r], [a, b], nothing)
            @test pairs == [(r, w, OAP.late_reads(cache, fn, r, w, nothing)) for w in (a, b)]
        end
    end
end

# The array that the store goes to lies in a tuple. Its address is the smaller one of two elements.
@testset "A store at the minimum of two addresses" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        data = typed ? "double*" : "ptr"
        obj = typed ? "double**" : "ptr"
        tup = typed ? "double***" : "ptr"
        @testset "$use" for (use, lost) in ("store double %x, $data %s" => true, "%bound = icmp eq i64 %m, 0" => false)
            ir = """
            declare i64 @llvm.umin.i64(i64, i64)
            define double @chosen($tup %t, $obj %c, double %x) {
                %a = load $obj, $tup %t
                %p = load $data, $obj %a
                %q = getelementptr double, $data %p, i64 1
                %pi = ptrtoint $data %p to i64
                %qi = ptrtoint $data %q to i64
                %m = call i64 @llvm.umin.i64(i64 %pi, i64 %qi)
                $(lost ? "%s = inttoptr i64 %m to $data" : "")
                $use
                %r = load $data, $obj %c
                %v = load double, $data %r
                ret double %v
            }
            """
            LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                fn = mod.functions["chosen"]
                w = OAP.ArgumentArray(OAP.FROM_DUPLICATED, 1, 0, Vector{Float64}, true, nothing)
                r = OAP.ArgumentArray(OAP.FROM_CONST, 2, -1, Vector{Float64}, true, nothing)
                @test !OAP.escape_counts(w)
                @test isempty(OAP.late_pairs(fn, [r], [w], nothing)) == !lost
            end
        end
    end
end

@testset "Indexed accesses keep instruction order across fields" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        data = typed ? "double*" : "ptr"
        obj = typed ? "double**" : "ptr"
        fields = typed ? "double***" : "ptr"
        for n in (2, 32)
            ir = IOBuffer()
            println(ir, "define double @fields($fields %r, double %x) {\nentry:")
            previous = "%x"
            for i in 1:n
                println(
                    ir, """
                        %at$i = getelementptr $obj, $fields %r, i64 $(i - 1)
                        %a$i = load $obj, $fields %at$i
                        %p$i = load $data, $obj %a$i
                        %q$i = getelementptr double, $data %p$i, i64 1
                        store double %x, $data %p$i
                        %early$i = load double, $data %q$i
                        %late$i = load double, $data %p$i
                        %pair$i = fadd double %early$i, %late$i
                        %sum$i = fadd double $previous, %pair$i
                        br label %next$i
                    next$i:"""
                )
                previous = "%sum$i"
            end
            println(ir, "    ret double %sum$n\n}")
            LLVM.@dispose mod = parse(LLVM.Module, String(take!(ir))) begin
                LLVM.verify(mod)
                fn = mod.functions["fields"]
                index = OAP.ArrayAccessIndex(fn)
                cache = OAP.ArrayAccessCache(OAP.ArrayWalk(true, false), index)
                for i in n:-1:1, writes in (true, false)
                    array = OAP.ArgumentArray(OAP.FROM_CONST, 1, (i - 1) * sizeof(Int), Vector{Float64}, true, nothing)
                    actual = OAP.array_accesses!(cache, fn, array, writes, nothing)
                    full = OAP.ArrayAccesses(fn, OAP.ArrayRoots(array), writes, nothing, OAP.ArrayWalk(true, false))
                    @test actual.accesses == full.accesses
                    @test length(actual.accesses) == (writes ? 1 : 2)
                    # The load of the data pointer, the store and both reads.
                    @test length(OAP.access_candidates(index, actual.name)) == 4
                end
                @test length(index.loads[fn.parameters[1]]) == n
            end
        end
    end
end

@testset "A variable field and multiple paths to one call" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        data = typed ? "double*" : "ptr"
        obj = typed ? "double**" : "ptr"
        fields = typed ? "double***" : "ptr"
        ir = """
        declare double @consume($data, $data)
        define double @pick($fields %r, i64 %i) {
            %at = getelementptr $obj, $fields %r, i64 %i
            %a = load $obj, $fields %at
            %p = load $data, $obj %a
            %v = call double @consume($data %p, $data %p)
            ret double %v
        }
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            LLVM.verify(mod)
            fn = mod.functions["pick"]
            index = OAP.ArrayAccessIndex(fn)
            for at in (0, sizeof(Int))
                roots = OAP.ArrayRoots(OAP.ArgumentArray(OAP.FROM_CONST, 1, at, Vector{Float64}, true, nothing))
                full = OAP.ArrayAccesses(fn, roots, false, nothing, OAP.ArrayWalk(true, false))
                actual = OAP.ArrayAccesses(fn, roots, false, nothing, OAP.ArrayWalk(true, false), index)
                @test index.loads[fn.parameters[1]] === nothing
                @test actual.accesses == full.accesses
                @test first(actual.accesses).inst isa LLVM.CallInst
                ids = OAP.access_candidates(index, actual.name)
                @test issorted(ids) && allunique(ids)
            end
        end
    end
end

@testset "A callee can read a global without an argument" begin
    LLVM.Context() do ctx
        data = LLVM.supports_typed_pointers(ctx) ? "double*" : "ptr"
        obj = LLVM.supports_typed_pointers(ctx) ? "double**" : "ptr"
        ir = """
        @buffer = external global $data
        define double @get() {
            %p = load $data, $obj @buffer
            %v = load double, $data %p
            ret double %v
        }
        define double @caller(i1 %b) {
            br i1 %b, label %error, label %ok
        error:
            %a = call double @get()
            unreachable
        ok:
            %c = call double @get()
            ret double %c
        }
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            LLVM.verify(mod)
            fn, callee = mod.functions["caller"], mod.functions["get"]
            buffer = mod.globals["buffer"]
            array = OAP.GlobalArray((buffer, Tuple{Int, DataType}[]))
            array.objects[callee] = LLVM.Value[buffer]
            push!(array.users, fn, callee)
            roots = OAP.ArrayRoots([array])
            index = OAP.ArrayAccessIndex(fn)
            for catches in (false, true)
                full = OAP.ArrayAccesses(fn, roots, false, nothing, OAP.ArrayWalk(true, catches))
                actual = OAP.ArrayAccesses(fn, roots, false, nothing, OAP.ArrayWalk(true, catches), index)
                @test actual.accesses == full.accesses
                @test length(actual.accesses) == (catches ? 2 : 1)
            end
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
