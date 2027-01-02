using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# The code tests whether an object is a `Matrix`, and hands it to a function that takes one if so. The objects that it can
# be are merged in several steps, so that the `Diagonal` is the only new object that a PHI merges itself.
@noinline tm_dense(E::Matrix, x) = (
    s = 0.0; for j in axes(E, 2), i in axes(E, 1)
        s += 3.0 * E[i, j] * x[j]
    end; s
)
tm_either(E::Matrix, x) = tm_dense(E, x)
tm_either(E::Diagonal, x) = (
    s = 0.0; for j in eachindex(E.diag)
        s += 19.0 * E.diag[j] * x[j]
    end; s
)

const TM_SEEN = Ref(0)
@noinline tm_note(n) = (TM_SEEN[] += n; nothing)
@noinline tm_fresh(u, c) = c .* (u * u')

# For Julia, `E` is a `Diagonal` or a `Matrix`. LLVM finds that `n & 0` is 0, so that it is a `Diagonal`, and the call for a
# `Matrix` never runs.
tm_only(u, x, n) = tm_either(Diagonal(u) .+ Float64(n & 0), x)
# The same if `x[1]` is zero, and a `Matrix` if not.
function tm_new(u, x, n)
    if iszero(x[1])
        E = Diagonal(u) .+ Float64(n & 0)
        tm_note(1)
    else
        M = x[2] > 3 ? tm_fresh(u, 2.0) : tm_fresh(u, 5.0)
        tm_note(1)
        E = M
    end
    return tm_either(E, x)
end
# The matrices are read from an array.
function tm_read(u, x, n, h)
    if iszero(x[1])
        E = Diagonal(u) .+ Float64(n & 0)
        tm_note(1)
    else
        M = h[n]
        tm_note(1)
        E = M
    end
    return tm_either(E, x)
end
tm_read(u, x, n) = tm_read(u, x, n, [u * u', 2.0 .* (u * u')])
function tm_loop(u, x, n)
    s = 0.0
    for t in x
        s += tm_new(u, [t, 4.0], n)
    end
    return s
end

# Here `E` can also be `nothing`, so that LLVM knows of one of the three types only that the object never has it.
tm_either(::Nothing, x) = 5.0 * x[2]
tm_maybe(u, x, n) = tm_either(iszero(x[1]) ? nothing : Diagonal(u) .+ Float64(n & 0), x)

tm_u() = [1.0, 2.0]
function tm_gradient(::Val{:reverse}, f, x)
    du = zeros(2)
    autodiff(Reverse, Const(f), Active, Duplicated(tm_u(), du), Const(x), Const(1))
    return du
end
function tm_gradient(::Val{:thunk}, f, x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}, Const{typeof(x)}, Const{Int},
    )
    du = zeros(2)
    u = Duplicated(tm_u(), du)
    tape = forward(Const(f), u, Const(x), Const(1))[1]
    reverse(Const(f), u, Const(x), Const(1), 1.0, tape)
    return du
end
tm_gradient(::Val{:forward}, f, x) =
    [autodiff(Forward, Const(f), Duplicated(tm_u(), Float64.(1:2 .== i)), Const(x), Const(1))[1] for i in 1:2]

# On Julia 1.10, LLVM makes one `switch` of the tests for both types.
@testset "a tested object of two types passed on as one" begin
    @testset "$f $x $mode" for (f, x, right) in (
                (tm_only, [3.0, 4.0], [57.0, 76.0]),
                (tm_new, [0.0, 4.0], [0.0, 76.0]), (tm_new, [1.0, 4.0], [72.0, 126.0]), (tm_new, [1.0, 2.0], [120.0, 165.0]),
                (tm_read, [0.0, 4.0], [0.0, 76.0]), (tm_read, [1.0, 4.0], [36.0, 63.0]),
                (tm_loop, [0.0, 4.0], [144.0, 220.0]), (tm_loop, [1.0, 2.0], [168.0, 258.0]),
                (tm_maybe, [0.0, 4.0], [0.0, 0.0]), (tm_maybe, [1.0, 4.0], [19.0, 76.0]),
            ), mode in (:reverse, :thunk, :forward)
        @test tm_gradient(Val(mode), f, x) ≈ right
    end
end

# `@jl_nothing`, `@jl_true`, `%unknown` and a second merge meet in `%object`, whose type is tested. `%again` merges what the
# branches pass on.
function tm_fixture()
    typed = LLVM.supports_typed_pointers(LLVM.context())
    tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    derived = typed ? "{} addrspace(11)*" : "ptr addrspace(11)"
    return parse(
        LLVM.Module, """
        @jl_nothing = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @jl_false = external addrspace(10) global {}
        @jl_bool_type = external addrspace(10) global {}
        declare $tracked @julia.typeof($tracked)
        declare void @take($tracked)
        declare void @look($derived)
        define $tracked @test($tracked %unknown, i64 %which, i1 %c) {
        entry:
            switch i64 %which, label %a [ i64 1, label %b i64 2, label %d ]
        a:
            br label %merge
        b:
            %flags = select i1 %c, $tracked @jl_true, $tracked @jl_false
            br label %merge
        d:
            br label %merge
        merge:
            %object = phi $tracked [ @jl_nothing, %a ], [ %flags, %b ], [ %unknown, %d ]
            call void @take($tracked %object)
            %tag = call $tracked @julia.typeof($tracked %object)
            %is = icmp eq $tracked %tag, @jl_bool_type
            br i1 %is, label %yes, label %no
        yes:
            call void @take($tracked %object)
            %cast = addrspacecast $tracked %object to $derived
            call void @look($derived %cast)
            br label %join
        no:
            call void @take($tracked %object)
            br label %join
        join:
            %again = phi $tracked [ %object, %yes ], [ %object, %no ]
            call void @take($tracked %object)
            ret $tracked %again
        }
        """
    )
end

@testset "each reader gets the objects that the test leaves" begin
    LLVM.Context() do _
        mod = tm_fixture()
        # The calls in both branches and both inputs of `%again`.
        @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == 4
        LLVM.verify(mod)
        insts = Dict(inst.name => inst for bb in mod.functions["test"].blocks for inst in bb.instructions if !isempty(inst.name))
        blocks = Dict(bb.name => bb for bb in mod.functions["test"].blocks)
        object = insts["object"]
        taken(name) = only(
            inst.operands[1] for inst in blocks[name].instructions if
                inst isa LLVM.CallInst && inst.called_operand.name == "take"
        )
        inputs(phi) = [value isa LLVM.Constant && LLVM.isnull(value) ? nothing : value for (value, _) in phi.incoming]
        # Outside of the branches, and for a cast, nothing changes.
        @test taken("merge") == object && taken("join") == object
        @test insts["cast"].operands[1] == object
        @test inputs(taken("yes")) == [nothing, insts["flags"], mod.functions["test"].parameters[1]]
        @test inputs(taken("no")) == [mod.globals["jl_nothing"], nothing, mod.functions["test"].parameters[1]]
        # One PHI per set of objects.
        @test [value for (value, _) in insts["again"].incoming] == [taken("yes"), taken("no")]
        # There is nothing left to do.
        @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == 0
    end
end

# The same where LLVM has made one `switch` of several tests, whose cases are the tags of the types: the address, or a small
# number for some. `%two` runs for a `Nothing` and for an empty tuple.
function tm_switch(cases)
    typed = LLVM.supports_typed_pointers(LLVM.context())
    tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    return parse(
        LLVM.Module, """
        @jl_nothing = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @jl_emptytuple = external addrspace(10) global {}
        declare $tracked @julia.typeof($tracked)
        declare void @take($tracked)
        define void @test($tracked %unknown, i64 %which) {
        entry:
            switch i64 %which, label %a [ i64 1, label %b i64 2, label %c i64 3, label %d ]
        a:
            br label %merge
        b:
            br label %merge
        c:
            br label %merge
        d:
            br label %merge
        merge:
            %object = phi $tracked [ @jl_nothing, %a ], [ @jl_true, %b ], [ @jl_emptytuple, %c ], [ %unknown, %d ]
            %tag = call $tracked @julia.typeof($tracked %object)
            %address = ptrtoint $tracked %tag to i64
            switch i64 %address, label %neither [ $(join(("i64 $tag, label %$block" for (tag, block) in cases), " ")) ]
        one:
            call void @take($tracked %object)
            br label %join
        two:
            call void @take($tracked %object)
            br label %join
        neither:
            call void @take($tracked %object)
            br label %join
        join:
            call void @take($tracked %object)
            ret void
        }
        """
    )
end

@testset "each reader gets the objects that a switch leaves" begin
    tag(T) = Enzyme.Compiler.type_test_tag(T)
    # The compilation knows the addresses of the objects that the code held before LLVM changed it.
    function context(types...)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        append!(enzyme_ctx.literal_objects, sort!(UInt[UInt(Enzyme.unsafe_to_pointer(T)) for T in types]))
        return enzyme_ctx
    end
    every = ["jl_nothing", "jl_true", "jl_emptytuple", "unknown"]
    function taken(mod, name)
        block = only(bb for bb in mod.functions["test"].blocks if bb.name == name)
        passed = first(inst for inst in block.instructions if inst isa LLVM.CallInst).operands[1]
        return String[value.name for (value, _) in passed.incoming if !(value isa LLVM.Constant && LLVM.isnull(value))]
    end
    cases = [(tag(Bool), "one"), (tag(Nothing), "two"), (tag(Tuple{}), "two")]
    LLVM.Context() do _
        mod = tm_switch(cases)
        @test Enzyme.Compiler.narrow_tested_merges!(mod, context(Bool, Nothing, Tuple{})) == 3
        LLVM.verify(mod)
        @test taken(mod, "one") == ["jl_true", "unknown"]
        @test taken(mod, "two") == ["jl_nothing", "jl_emptytuple", "unknown"]
        @test taken(mod, "neither") == ["unknown"]
        @test taken(mod, "join") == every

        # A case can go where the code goes for all other types. That block is left with the types of the other cases excluded.
        mod = tm_switch([(tag(Bool), "neither"), (tag(Nothing), "two"), (tag(Float64), "one")])
        @test Enzyme.Compiler.narrow_tested_merges!(mod, context(Bool, Nothing, Float64)) == 3
        LLVM.verify(mod)
        @test taken(mod, "one") == ["unknown"]
        @test taken(mod, "two") == ["jl_nothing", "unknown"]
        @test taken(mod, "neither") == ["jl_true", "jl_emptytuple", "unknown"]

        # There is no object at the address 4112, and nothing reads it. Any object may reach the block of that case.
        mod = tm_switch([(tag(Bool), "one"), (tag(Nothing), "two"), (4112, "two")])
        @test Enzyme.Compiler.narrow_tested_merges!(mod, context(Bool, Nothing)) == 2
        LLVM.verify(mod)
        @test taken(mod, "one") == ["jl_true", "unknown"]
        @test taken(mod, "two") == every
        @test taken(mod, "neither") == ["jl_emptytuple", "unknown"]
    end
end

# libEnzyme keeps the layouts of merged objects apart if it finds new objects of two types among them, or one and the result
# of another call. The merge stays as it is then: with fewer objects, libEnzyme would give the layout of a `Float64` to
# `%x`, say, which the code reads as an integer elsewhere (`test/runtime_box_layouts.jl`).
const TM_OBJECTS = (;
    int = "call TRACKED @ijl_box_int64(i64 1)", uint = "call TRACKED @ijl_box_uint64(i64 1)",
    float = "call TRACKED @julia.gc_alloc_obj(PLAIN null, i64 8, TRACKED @jl_float64_type)",
    bool = "call TRACKED @julia.gc_alloc_obj(PLAIN null, i64 8, TRACKED @jl_bool_type)",
    address = "call TRACKED @julia.gc_alloc_obj(PLAIN null, i64 8, TRACKED inttoptr (i64 4096 to TRACKED))",
    open = "call TRACKED @julia.gc_alloc_obj(PLAIN null, i64 8, TRACKED %unknown)",
    result = "call TRACKED @make()", other = "select i1 %c, TRACKED %unknown, TRACKED @jl_true",
)
function tm_merge(x, y)
    typed = LLVM.supports_typed_pointers(LLVM.context())
    ir = """
    @jl_true = external addrspace(10) global {}
    @jl_nothing = external addrspace(10) global {}
    @jl_bool_type = external addrspace(10) global {}
    @jl_float64_type = external addrspace(10) global {}
    declare TRACKED @julia.typeof(TRACKED)
    declare TRACKED @julia.gc_alloc_obj(PLAIN, i64, TRACKED)
    declare TRACKED @ijl_box_int64(i64)
    declare TRACKED @ijl_box_uint64(i64)
    declare TRACKED @make()
    declare void @take(TRACKED)
    define void @test(TRACKED %unknown, i64 %which, i1 %c) {
    entry:
        switch i64 %which, label %a [ i64 1, label %b i64 2, label %d ]
    a:
        br label %merge
    b:
        %x = $(TM_OBJECTS[x])
        br label %merge
    d:
        %y = $(TM_OBJECTS[y])
        br label %merge
    merge:
        %object = phi TRACKED [ @jl_nothing, %a ], [ %x, %b ], [ %y, %d ]
        %tag = call TRACKED @julia.typeof(TRACKED %object)
        %is = icmp eq TRACKED %tag, @jl_bool_type
        br i1 %is, label %yes, label %no
    yes:
        call void @take(TRACKED %object)
        br label %no
    no:
        ret void
    }
    """
    return parse(
        LLVM.Module,
        replace(ir, "TRACKED" => typed ? "{} addrspace(10)*" : "ptr addrspace(10)", "PLAIN" => typed ? "{}*" : "ptr"),
    )
end

@testset "objects that libEnzyme keeps apart: $x and $y" for (x, y, apart) in (
        (:int, :uint, true), (:int, :result, true), (:result, :uint, true), (:float, :result, true), (:float, :bool, true),
        (:float, :int, true), (:address, :result, true), (:address, :float, true), (:open, :float, true),
        (:int, :int, false), (:int, :other, false), (:float, :other, false), (:result, :other, false), (:open, :result, false),
    )
    LLVM.Context() do _
        mod = tm_merge(x, y)
        phi = only(inst for bb in mod.functions["test"].blocks for inst in bb.instructions if inst isa LLVM.PHIInst)
        @test Enzyme.Compiler.keeps_layouts_apart(phi) == apart
        # `nothing` is not a `Bool`, so a merge that is not kept apart loses it, unless the test never succeeds, as for
        # integers only. There is no object at the made-up address.
        narrowed = apart || (x, y) == (:int, :int) ? 0 : 1
        x === :address || @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == narrowed
        LLVM.verify(mod)
    end
end

# `Float64` is an object of type `DataType`, which Enzyme knows as a `Type{Float64}`. `DataType` is not a subtype of that.
@testset "an object that is a type" begin
    LLVM.Context() do _
        typed = LLVM.supports_typed_pointers(LLVM.context())
        ir = """
        @jl_float64_type = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @jl_datatype_type = external addrspace(10) global {}
        declare TRACKED @julia.typeof(TRACKED)
        declare void @take(TRACKED)
        define void @test(TRACKED %unknown, i64 %which) {
        entry:
            switch i64 %which, label %a [ i64 1, label %b i64 2, label %d ]
        a:
            br label %merge
        b:
            br label %merge
        d:
            br label %merge
        merge:
            %object = phi TRACKED [ @jl_float64_type, %a ], [ @jl_true, %b ], [ %unknown, %d ]
            %tag = call TRACKED @julia.typeof(TRACKED %object)
            %is = icmp eq TRACKED %tag, @jl_datatype_type
            br i1 %is, label %yes, label %no
        yes:
            call void @take(TRACKED %object)
            br label %no
        no:
            ret void
        }
        """
        mod = parse(LLVM.Module, replace(ir, "TRACKED" => typed ? "{} addrspace(10)*" : "ptr addrspace(10)"))
        @test Enzyme.Compiler.narrow_tested_merges!(mod, nothing) == 1
        LLVM.verify(mod)
        passed = only(use.user for use in mod.functions["take"].uses).operands[1]
        inputs = [value for (value, _) in passed.incoming]
        # `true` is the only one that is not a type.
        @test inputs == [mod.globals["jl_float64_type"], LLVM.null(passed.value_type), mod.functions["test"].parameters[1]]
    end
end
