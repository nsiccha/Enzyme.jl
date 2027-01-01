using Enzyme, LinearAlgebra, Test
using Enzyme.Compiler: LLVM

# `c .* Diagonal(u)` is a `Diagonal`, or a `Matrix` if `c` is not finite, or for `.+` if `c` is not zero. Julia tests
# for the `Matrix` only, and takes the value for a `Diagonal` if the test fails.
function rot_loop(u, x)
    s = 0.0
    for c in x
        E = c .* Diagonal(u)
        s += E[end, end]
    end
    return s
end
# The same with a `Matrix` written out, which shows what is right for an infinite `c`.
function rot_loop_dense(u, x)
    s = 0.0
    for c in x
        E = c .* [u[1] 0.0; 0.0 u[2]]
        s += E[end, end]
    end
    return s
end

rot_kind(::Diagonal) = 19.0
rot_kind(::Matrix) = 3.0
rot_corners(E, x) = rot_kind(E) * (E[1, 1] * x[1] + E[end, end] * x[2])
rot_shifted(u, x) = rot_corners(Diagonal(u) .+ x[1], x)

struct ROTField
    a::Union{Diagonal{Float64, Vector{Float64}}, Matrix{Float64}}
end
@noinline rot_make(u, c) = iszero(c) ? Diagonal(2.0 .* u) : u * u'
rot_field(u, x) = rot_corners(ROTField(rot_make(u, x[1])).a, x)

@noinline rot_make_three(u, c) =
    c == 0 ? Diagonal(2.0 .* u) : c == 1 ? u * u' : UpperTriangular(u * u')
function rot_three(u, x)
    E = rot_make_three(u, x[1])
    return E[end, end] * x[2]
end

rot_u() = [1.0, 2.0]
function rot_gradient(::Val{:reverse}, f, x)
    du = zeros(2)
    autodiff(Reverse, Const(f), Active, Duplicated(rot_u(), du), Const(x))
    return du
end
function rot_gradient(::Val{:thunk}, f, x)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}, Const{typeof(x)},
    )
    du = zeros(2)
    u = Duplicated(rot_u(), du)
    tape = forward(Const(f), u, Const(x))[1]
    reverse(Const(f), u, Const(x), 1.0, tape)
    return du
end
rot_gradient(::Val{:forward}, f, x) =
    [autodiff(Forward, Const(f), Duplicated(rot_u(), Float64.(1:2 .== i)), Const(x))[1] for i in 1:2]

# On Julia 1.10, split mode stops with an error for `rot_loop`, whatever the factors are. Combined mode gives the right result.
rot_modes(f) = f === rot_loop && VERSION < v"1.11-" ? (:reverse, :forward) : (:reverse, :thunk, :forward)

@testset "one of two types is left after a failed check" begin
    @testset "$f $x $mode" for (f, x, right) in (
                (rot_loop, [3.0, 4.0], [0.0, 7.0]),
                (rot_shifted, [0.0, 4.0], [0.0, 76.0]), (rot_shifted, [1.0, 4.0], [3.0, 12.0]),
                (rot_field, [0.0, 3.0], [0.0, 114.0]), (rot_field, [1.0, 3.0], [6.0, 36.0]),
                (rot_three, [0.0, 3.0], [0.0, 6.0]), (rot_three, [1.0, 3.0], [0.0, 12.0]),
                (rot_three, [2.0, 3.0], [0.0, 12.0]),
            ), mode in rot_modes(f)
        @test rot_gradient(Val(mode), f, x) ≈ right
    end
    @testset "infinite factor $mode" for mode in rot_modes(rot_loop)
        x = [Inf, 4.0]
        @test isequal(rot_gradient(Val(mode), rot_loop, x), rot_gradient(Val(mode), rot_loop_dense, x))
    end
end

# `%object` merges `objects`. `%neither` runs where it is not of any of the types `excluded`, `%joined` in any case.
function rot_fixture(objects, excluded)
    typed = LLVM.supports_typed_pointers(LLVM.context())
    tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    place = typed ? "i64 addrspace(11)*" : "ptr addrspace(11)"
    load(name) = "%$name.d = addrspacecast $tracked %object to $place\n    %$name = load i64, $place %$name.d"
    inputs = join(("[ $object, %from$i ]" for (i, object) in enumerate(objects)), ", ")
    cases = join(("i64 $i, label %from$i" for i in 2:length(objects)), " ")
    froms = join(("from$i:\n    br label %merge" for i in eachindex(objects)), "\n")
    tests = join(
        (
            """
            test$i:
                %is$i = icmp eq $tracked %tag, $T
                br i1 %is$i, label %join, label %test$(i + 1)
            """ for (i, T) in enumerate(excluded)
        ), "\n"
    )
    names = unique(Iterators.filter(startswith("@"), Iterators.flatten((objects, excluded))))
    return parse(
        LLVM.Module, """
        $(join(("$name = external addrspace(10) global {}" for name in names), "\n"))
        declare $tracked @julia.typeof($tracked)
        define void @test($tracked %unknown, i64 %which) {
        entry:
            switch i64 %which, label %from1 [ $cases ]
        $froms
        merge:
            %object = phi $tracked $inputs
            %tag = call $tracked @julia.typeof($tracked %object)
            br label %test1
        $tests
        test$(length(excluded) + 1):
            $(load("neither"))
            br label %join
        join:
            $(load("joined"))
            ret void
        }
        """
    )
end

@testset "what failed checks leave: $objects without $excluded" for (objects, excluded, left) in (
        (("@jl_nothing", "@jl_true"), ("@jl_bool_type",), Nothing),
        (("@jl_true", "@jl_nothing", "@jl_false"), ("@jl_nothing_type",), Bool),
        # A check for a type that the object never has excludes nothing.
        (("@jl_true", "@jl_false"), ("@jl_nothing_type",), Bool),
        (("@jl_nothing", "@jl_true"), ("@jl_float64_type",), nothing),
        (("@jl_nothing", "@jl_true", "@jl_emptytuple"), ("@jl_bool_type",), nothing),
        (("@jl_nothing", "@jl_true", "@jl_emptytuple"), ("@jl_bool_type", "@jl_nothing_type"), Tuple{}),
        # Any type may be left if one of the objects has an unknown one.
        (("@jl_nothing", "@jl_true", "%unknown"), ("@jl_bool_type",), nothing),
        # The code where no type is left never runs.
        (("@jl_true", "@jl_false"), ("@jl_bool_type",), nothing),
    )
    LLVM.Context() do _
        mod = rot_fixture(objects, excluded)
        insts = Dict(inst.name => inst for bb in mod.functions["test"].blocks for inst in bb.instructions)
        tested(name) = Enzyme.Compiler.tested_type(insts["object"], insts[name], nothing)
        @test tested("neither") === left
        @test tested("joined") === nothing
    end
end

# The same where LLVM has made one `switch` of the tests: `%both` runs for a `Bool` and for an empty tuple.
@testset "what a switch leaves" begin
    LLVM.Context() do _
        typed = LLVM.supports_typed_pointers(LLVM.context())
        tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        place = typed ? "i64 addrspace(11)*" : "ptr addrspace(11)"
        tag(T) = Enzyme.Compiler.type_test_tag(T)
        load(name) = "%$name.d = addrspacecast $tracked %object to $place\n    %$name = load i64, $place %$name.d"
        mod = parse(
            LLVM.Module, """
            @jl_nothing = external addrspace(10) global {}
            @jl_true = external addrspace(10) global {}
            @jl_emptytuple = external addrspace(10) global {}
            declare $tracked @julia.typeof($tracked)
            define void @test(i1 %c, i1 %d) {
            entry:
                %first = select i1 %c, $tracked @jl_nothing, $tracked @jl_true
                %object = select i1 %d, $tracked %first, $tracked @jl_emptytuple
                %tag = call $tracked @julia.typeof($tracked %object)
                %address = ptrtoint $tracked %tag to i64
                switch i64 %address, label %default [ i64 $(tag(Float64)), label %one i64 $(tag(Bool)), label %two i64 $(tag(Tuple{})), label %two ]
            one:
                $(load("passed"))
                ret void
            two:
                $(load("both"))
                ret void
            default:
                $(load("neither"))
                ret void
            }
            """
        )
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        append!(enzyme_ctx.literal_objects, sort!([UInt(Enzyme.unsafe_to_pointer(T)) for T in (Float64, Bool, Tuple{})]))
        insts = Dict(inst.name => inst for bb in mod.functions["test"].blocks for inst in bb.instructions)
        tested(name) = Enzyme.Compiler.tested_type(insts["object"], insts[name], enzyme_ctx)
        @test tested("passed") === Float64
        @test tested("both") === nothing
        @test tested("neither") === Nothing
    end
end

# A loop that goes on with the same object adds no type to it. One that goes on with an object read from it does, as the
# type of that one would rest on itself.
@testset "what a failed check leaves in a loop ($next)" for (next, left) in (("%object", Nothing), ("%read", nothing))
    LLVM.Context() do _
        typed = LLVM.supports_typed_pointers(LLVM.context())
        tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        place = typed ? "{} addrspace(10)* addrspace(11)*" : "ptr addrspace(11)"
        mod = parse(
            LLVM.Module, """
            @jl_nothing = external addrspace(10) global {}
            @jl_true = external addrspace(10) global {}
            @jl_bool_type = external addrspace(10) global {}
            declare $tracked @julia.typeof($tracked)
            define void @test(i1 %c) {
            entry:
                %first = select i1 %c, $tracked @jl_nothing, $tracked @jl_true
                br label %loop
            loop:
                %object = phi $tracked [ %first, %entry ], [ $next, %other ]
                %tag = call $tracked @julia.typeof($tracked %object)
                %is = icmp eq $tracked %tag, @jl_bool_type
                br i1 %is, label %done, label %other
            other:
                %read.d = addrspacecast $tracked %object to $place
                %read = load $tracked, $place %read.d
                br i1 %c, label %loop, label %done
            done:
                ret void
            }
            """
        )
        insts = Dict(inst.name => inst for bb in mod.functions["test"].blocks for inst in bb.instructions)
        @test Enzyme.Compiler.tested_type(insts["object"], insts["read"], nothing) === left
    end
end
