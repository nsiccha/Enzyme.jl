using Enzyme, Test
using Enzyme.Compiler: LLVM

# Use known Julia globals as leaves, so this fixture exercises the same
# abstract interpreter as compiled Julia IR without dereferencing fake objects.
function type_test_fixture(; first = "@jl_nothing", second = "@jl_true", target = UInt(0x00012345), predicate = "eq", swapped = false, bits = Sys.WORD_SIZE, chain = 0)
    tracked = LLVM.supports_typed_pointers(LLVM.context()) ? "{} addrspace(10)*" : "ptr addrspace(10)"
    casts = IOBuffer()
    source = "%selected"
    for i in 1:chain
        println(casts, "%chain$i = select i1 %choose, $tracked $source, $tracked $first")
        source = "%chain$i"
    end
    lhs, rhs = swapped ? (string(target), "%tagint") : ("%tagint", string(target))
    return parse(
        LLVM.Module, """
        @jl_nothing = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @jl_false = external addrspace(10) global {}
        declare $tracked @julia.typeof($tracked)
        define i1 @test(i1 %choose, i1 %again, $tracked %unknown) {
        entry:
            br label %loop
        loop:
            %held = phi $tracked [ $first, %entry ], [ %selected, %loop ]
            %selected = select i1 %choose, $tracked %held, $tracked $second
            br i1 %again, label %loop, label %exit
        exit:
            $(String(take!(casts)))
            %tag = call $tracked @julia.typeof($tracked $source)
            %tagint = ptrtoint $tracked %tag to i$bits
            %test = icmp $predicate i$bits $lhs, $rhs
            ret i1 %test
        }
        """
    )
end

function folded_type_test_result(mod)
    for bb in (mod.functions["test"]).blocks, inst in bb.instructions
        inst isa LLVM.RetInst || continue
        value = inst.operands[1]
        return value isa LLVM.ConstantInt ? convert(Bool, value) : nothing
    end
    return nothing
end

@testset "Exact type tests through PHI/select cycles" begin
    LLVM.Context() do ctx
        # These tags come directly from the object headers, independently of
        # the compiler helper under test. Julia's small tags are not addresses.
        nothing_tag = unsafe_load(unsafe_load(cglobal(:jl_nothing, Ptr{UInt})) - sizeof(UInt)) & ~UInt(15)
        bool_tag = unsafe_load(unsafe_load(cglobal(:jl_true, Ptr{UInt})) - sizeof(UInt)) & ~UInt(15)
        @test Enzyme.Compiler.type_test_tag(Nothing) == nothing_tag
        @test Enzyme.Compiler.type_test_tag(Bool) == bool_tag
        @test Enzyme.Compiler.type_test_tag(Vector{Float64}) == UInt(Enzyme.unsafe_to_pointer(Vector{Float64}))

        for predicate in ("eq", "ne"), swapped in (false, true)
            # No input can have this address; it must never be dereferenced.
            mod = type_test_fixture(; predicate, swapped)
            @test Enzyme.Compiler.fold_type_tests!(mod, nothing) == 1
            @test folded_type_test_result(mod) === (predicate == "ne")
            LLVM.verify(mod)

            mod = type_test_fixture(; first = "@jl_false", second = "@jl_true", target = bool_tag, predicate, swapped)
            @test Enzyme.Compiler.fold_type_tests!(mod, nothing) == 1
            @test folded_type_test_result(mod) === (predicate == "eq")
            LLVM.verify(mod)
        end

        # A genuine mixed answer and an unknown leaf must retain the check.
        for options in ((; target = nothing_tag), (; second = "%unknown"), (; predicate = "ult"), (; bits = 8, target = UInt(3)), (; chain = 130))
            mod = type_test_fixture(; options...)
            @test Enzyme.Compiler.fold_type_tests!(mod, nothing) == 0
            @test folded_type_test_result(mod) === nothing
            LLVM.verify(mod)
        end
    end
end

# From Julia 1.12 on, a type test compares addresses. LLVM drops the conversions of both to integers,
# but not where Enzyme hid the comparison from it: the type is then a load below a `ptrtoint`.
# The object is an array, whose tag is the address of its type on every version. That of `nothing` is
# a small number from Julia 1.13 on.
function converted_type_test(wanted; bits = Sys.WORD_SIZE, second = "@ejl_array", predicate = "eq", swapped = false)
    typed = LLVM.supports_typed_pointers(LLVM.context())
    tracked = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
    plain, slot = typed ? ("{}*", "{}**") : ("ptr", "ptr")
    lhs, rhs = swapped ? ("%typeint", "%tagint") : ("%tagint", "%typeint")
    return parse(
        LLVM.Module, """
        @ejl_array = external addrspace(10) global {}
        @ejl_wanted = external addrspace(10) global {}
        @jl_true = external addrspace(10) global {}
        @type_slot = external global $plain
        declare $tracked @julia.typeof($tracked)
        define i1 @test(i1 %choose, $tracked %unknown) {
            %object = select i1 %choose, $tracked @ejl_array, $tracked $second
            %tag = call $tracked @julia.typeof($tracked %object)
            %tagint = ptrtoint $tracked %tag to i$bits
            %type = load $plain, $slot @type_slot
            %typeint = $(replace(wanted, "TRACKED" => tracked, "PLAIN" => plain)) to i$bits
            %test = icmp $predicate i$bits $lhs, $rhs
            ret i1 %test
        }
        """
    )
end

# A compilation that knows the array, and the type that the test asks for unless it is `nothing`.
function converted_type_test_context(@nospecialize(T))
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
    enzyme_ctx.inserted_values["array"] = [1.0]
    T === nothing && return enzyme_ctx
    enzyme_ctx.inserted_values["wanted"] = T
    enzyme_ctx.julia_values["type_slot"] = T
    return enzyme_ctx
end

@testset "Exact type tests of two addresses converted to integers" begin
    LLVM.Context() do ctx
        for predicate in ("eq", "ne"), swapped in (false, true),
                wanted in ("ptrtoint PLAIN %type", "ptrtoint TRACKED @ejl_wanted"), T in (Vector{Float64}, Float64)
            mod = converted_type_test(wanted; predicate, swapped)
            @test Enzyme.Compiler.fold_type_tests!(mod, converted_type_test_context(T)) == 1
            @test folded_type_test_result(mod) === ((T === Vector{Float64}) == (predicate == "eq"))
            LLVM.verify(mod)
        end

        # An unknown type, a genuine mixed answer, an unknown object and a truncated address retain the check.
        for (options, T) in (
                ((;), nothing), ((; second = "@jl_true"), Vector{Float64}),
                ((; second = "%unknown"), Vector{Float64}), ((; bits = 8), Vector{Float64}),
            )
            mod = converted_type_test("ptrtoint PLAIN %type"; options...)
            @test Enzyme.Compiler.fold_type_tests!(mod, converted_type_test_context(T)) == 0
            @test folded_type_test_result(mod) === nothing
            LLVM.verify(mod)
        end
    end
end

# LLVM takes the type of an object from where it is made, so that the test compares two types. `%object` is a tag that the
# code does not know, and `@jl_any_type` is not the type of any object.
@testset "comparison of two known types: $left $predicate $right" for (left, right, same) in (
            ("@jl_float64_type", "@jl_float64_type", true), ("@jl_float64_type", "@jl_bool_type", false),
            ("@jl_float64_type", "%object", nothing), ("%object", "@jl_bool_type", nothing),
            ("@jl_float64_type", "@unknown", nothing), ("@jl_float64_type", "@jl_any_type", nothing),
        ), predicate in ("eq", "ne")
    LLVM.Context() do _
        typed = LLVM.supports_typed_pointers(LLVM.context())
        tracked, derived, plain = typed ? ("{} addrspace(10)*", "{} addrspace(11)*", "{}*") :
            ("ptr addrspace(10)", "ptr addrspace(11)", "ptr")
        names = unique(filter(startswith("@"), [left, right]))
        mod = parse(
            LLVM.Module, """
            $(join(("$name = external addrspace(10) global {}" for name in names), "\n"))
            declare $plain @julia.pointer_from_objref($derived)
            define i1 @test($tracked %object) {
            entry:
                %a = addrspacecast $tracked $left to $derived
                %b = addrspacecast $tracked $right to $derived
                %left = call $plain @julia.pointer_from_objref($derived %a)
                %right = call $plain @julia.pointer_from_objref($derived %b)
                %test = icmp $predicate $plain %left, %right
                ret i1 %test
            }
            """
        )
        @test Enzyme.Compiler.fold_type_tests!(mod, nothing) == (same === nothing ? 0 : 1)
        @test folded_type_test_result(mod) === (same === nothing ? nothing : same == (predicate == "eq"))
        LLVM.verify(mod)
    end
end
