# Julia 1.12 passes the arrays of a broadcast whose operands may overlap in a stack slot of their own. It clears the slot
# at the start of the function and fills it in the branch for overlapping operands. If strict aliasing is off, what that
# branch stores does not say what the function cleared.
using Enzyme, Test
using Enzyme: LLVM

# The broadcasts one after the other
function halve_and_add_twice(x, start, a, b)
    a .= 0.5 .* start .+ x
    b .= 0.5 .* a .+ x
    return sum(b)
end

# The same in a loop, whose second broadcast reads what the first one wrote
function halve_and_add(x, start, a, b)
    state = start
    for out in (a, b)
        out .= 0.5 .* state .+ x
        state = out
    end
    return sum(state)
end

function buffers(; shared)
    a = zeros(4)
    return a, shared ? vec(reshape(a, 2, 2)) : zeros(4)
end

# With forced bounds checks the broadcast is inlined and there is no such slot. The loop then fails for another reason:
# the array that `sum` reads comes out of the tuple without a type. So `runtests.jl` runs this file without them.
const programs = Base.JLOptions().check_bounds == 1 ? (halve_and_add_twice,) : (halve_and_add_twice, halve_and_add)

@testset "Without strict aliasing" begin
    Enzyme.API.strictAliasing!(false)
    try
        # Only buffers that share memory take the branch that fills the slot.
        @testset "$f, $Activity start, shared = $shared" for f in programs, Activity in (Const, Duplicated), shared in (false, true)
            x, dx = [0.5, 1.5, 2.5, 3.5], zeros(4)
            start, dstart = [1.0, 2.0, 3.0, 4.0], zeros(4)
            (a, b), (da, db) = buffers(; shared), buffers(; shared)
            @test Base.mightalias(a, b) == shared
            first_array = Activity === Const ? Const(start) : Duplicated(start, dstart)
            autodiff(Reverse, f, Active, Duplicated(x, dx), first_array, Duplicated(a, da), Duplicated(b, db))
            @test b == 0.25 .* start .+ 1.5 .* x
            @test dx == fill(1.5, 4)
            @test dstart == fill(Activity === Const ? 0.0 : 0.25, 4)
            @test start == [1.0, 2.0, 3.0, 4.0]
            @test iszero(da) && iszero(db)
        end
    finally
        Enzyme.API.strictAliasing!(true)
    end
end

# Whether clearing `bytes` bytes from byte `offset` of a slot declared as `declared(reference)` clears only references.
function clears_references(declared, offset, bytes)
    return LLVM.Context() do _
        typed = LLVM.supports_typed_pointers(LLVM.context())
        reference = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        slot = declared(reference)
        ptr(T) = typed ? "$T*" : "ptr"
        LLVM.@dispose mod = parse(
            LLVM.Module, """
            define void @f() {
              %slot = alloca $slot, align 8
              %bytes = bitcast $(ptr(slot)) %slot to $(ptr("i8"))
              %at = getelementptr inbounds i8, $(ptr("i8")) %bytes, i64 $offset
              ret void
            }
            """
        ) begin
            at = collect(first(mod.functions["f"].blocks).instructions)[3]
            Enzyme.Compiler.covers_only_references(at, bytes, mod.datalayout)
        end
    end
end

@testset "Slots declared to hold references" begin
    pair(reference) = "[2 x $reference]"
    @test clears_references(identity, 0, 8)
    @test clears_references(pair, 0, 16)
    @test clears_references(pair, 8, 8)
    @test clears_references(reference -> "[1 x [2 x $reference]]", 0, 16)
    # Past the end, and not at the start of a reference.
    @test !clears_references(pair, 8, 16)
    @test !clears_references(pair, 4, 8)
    # Other data, also beside a reference.
    @test !clears_references(Returns("[2 x i64]"), 0, 16)
    @test !clears_references(reference -> "{ $reference, double }", 0, 16)
end
