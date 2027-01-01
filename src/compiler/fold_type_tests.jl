# Strip only casts that preserve the complete type tag. In particular, a
# truncated ptrtoint is not an exact type comparison.
function type_test_operand(@nospecialize(v::LLVM.Value))
    for _ in 1:32
        if v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            v = v.operands[1]
        elseif v isa LLVM.PtrToIntInst && v.value_type == LLVM.IntType(Sys.WORD_SIZE)
            v = v.operands[1]
        elseif v isa LLVM.CallInst && v.called_operand isa LLVM.Function &&
                v.called_operand.name == "julia.pointer_from_objref"
            v = first(v.arguments)
        else
            return v
        end
    end
    return nothing
end

# Read an address without interpreting it as a Julia object: an arbitrary
# pointer compared with typeof need not point to a valid object at all.
function type_test_constant(@nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})
    for _ in 1:32
        if v isa LLVM.ConstantInt
            v.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
            return convert(UInt, v)
        elseif v isa LLVM.PointerNull
            return UInt(0)
        elseif v isa LLVM.PtrToIntInst || v isa LLVM.ConstantExpr && v.opcode == LLVM.Opcode.PtrToInt
            # LLVM drops the conversions of both addresses only where it sees the comparison.
            v.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
            v = v.operands[1]
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            v = v.operands[1]
        elseif v isa LLVM.ConstantExpr && v.opcode in
                (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.IntToPtr)
            v = v.operands[1]
        elseif v isa LLVM.GlobalVariable
            found = named_global(v, inserted_values(enzyme_ctx))
            found === nothing && return nothing
            T = something(found)
            return T isa Type ? UInt(unsafe_to_pointer(T)) : nothing
        elseif v isa LLVM.LoadInst && v.operands[1] isa LLVM.GlobalVariable
            found = julia_value_of_slot(v.operands[1], enzyme_ctx)
            found === nothing && return nothing
            T = something(found)
            return T isa Type ? UInt(unsafe_to_pointer(T)) : nothing
        else
            return nothing
        end
    end
    return nothing
end

# julia.typeof produces the GC header tag, which is a small integer for some
# built-in types and the datatype address otherwise. Do not confuse that tag
# with the datatype pointer returned by the Julia-level typeof function.
function type_test_tag(@nospecialize(T::Type))
    address = UInt(unsafe_to_pointer(T))
    small_types = Ptr{UInt}(cglobal(:jl_small_typeof))
    for tag in 0:(JL_MAX_TAGS - 1)
        if unsafe_load(small_types, (tag << 4) ÷ sizeof(UInt) + 1) == address
            return UInt(tag << 4)
        end
    end
    return address
end

# A loop may carry several concrete types through a cycle of PHIs and selects.
# An exact type test is constant only when every leaf gives the same answer.
# Unknown leaves, conflicting answers and exhausted budgets preserve the test.
function constant_type_test(@nospecialize(root::LLVM.Value), target::UInt, enzyme_ctx::Union{EnzymeContext, Nothing})
    todo = LLVM.Value[root]
    seen = Set{LLVM.Value}()
    result = nothing
    budget = 256
    while !isempty(todo)
        v = pop!(todo)
        v in seen && continue
        push!(seen, v)
        if v isa LLVM.PHIInst
            budget -= length(v.incoming)
            budget >= 0 || return nothing
            for (value, _) in v.incoming
                push!(todo, value)
            end
        elseif v isa LLVM.SelectInst
            budget -= 2
            budget >= 0 || return nothing
            push!(todo, v.operands[2], v.operands[3])
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            budget -= 1
            budget >= 0 || return nothing
            push!(todo, v.operands[1])
        else
            legal, T, _ = abs_typeof(v, enzyme_ctx)
            legal && isconcretetype(T) || return nothing
            answer = type_test_tag(T) == target
            result === nothing || result == answer || return nothing
            result = answer
        end
    end
    return result
end

# Whether two types that are compared are the same, or `nothing` if they are not both known. Once LLVM sees where an
# object is made, it takes the type from there, and compares it with the one that the code tests for. It knows neither of
# the two addresses.
function constant_type_comparison(
        @nospecialize(lhs::LLVM.Value), @nospecialize(rhs::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Union{Nothing, Bool}
    lhs.value_type isa LLVM.PointerType || lhs.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
    a = type_test_operand(lhs)
    a isa LLVM.Value || return nothing
    S = tested_with(a, enzyme_ctx)
    S === nothing && return nothing
    b = type_test_operand(rhs)
    b isa LLVM.Value || return nothing
    T = tested_with(b, enzyme_ctx)
    return T === nothing ? nothing : S === T
end

# Remove impossible type arms before Enzyme's path-insensitive type analysis
# combines their incompatible object layouts with the reachable ones.
function fold_type_tests!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})
    changed = 0
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.ICmpInst || continue
        pred = LLVM.API.LLVMGetICmpPredicate(inst)
        pred in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || continue
        lhs, rhs = inst.operands
        same = constant_type_comparison(lhs, rhs, enzyme_ctx)
        if same !== nothing
            replace_uses!(inst, LLVM.ConstantInt(pred == LLVM.IntPredicate.EQ ? same : !same))
            changed += 1
            continue
        end
        for (value, constant) in ((lhs, rhs), (rhs, lhs))
            value = type_test_operand(value)
            value isa LLVM.CallInst || continue
            callee = value.called_operand
            callee isa LLVM.Function && callee.name == "julia.typeof" || continue
            target = type_test_constant(constant, enzyme_ctx)
            target === nothing && continue
            answer = constant_type_test(first(value.arguments), target, enzyme_ctx)
            answer === nothing && continue
            replace_uses!(inst, LLVM.ConstantInt(pred == LLVM.IntPredicate.EQ ? answer : !answer))
            changed += 1
            break
        end
    end
    if changed > 0
        run!(SimplifyCFGPass(), mod)
    end
    return changed
end

# The concrete type that a tag is compared with, if it comes from a global of the module.
function tested_with(@nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    while v isa LLVM.ConstantExpr && v.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.PtrToInt)
        v = v.operands[1]
    end
    found = v isa LLVM.GlobalVariable ? named_global(v, inserted_values(enzyme_ctx)) :
        v isa LLVM.LoadInst && v.operands[1] isa LLVM.GlobalVariable ? julia_value_of_slot(v.operands[1], enzyme_ctx) : nothing
    found === nothing && return nothing
    T = something(found)
    return T isa DataType && isconcretetype(T) ? T : nothing
end

# A comparison of the type of an object with `type`, and what it gives if they are the same.
struct TypeTest
    compare::LLVM.ICmpInst
    equal::Bool
    type::DataType
end

# The tests of the type of `object` (`julia.typeof`) against a concrete type.
function type_tests(@nospecialize(object::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Vector{TypeTest}
    tests = TypeTest[]
    todo = LLVM.Value[]
    for u in object.uses
        call = u.user
        call isa LLVM.CallInst && call.called_operand isa LLVM.Function && call.called_operand.name == "julia.typeof" && push!(todo, call)
    end
    while !isempty(todo)
        tag = pop!(todo)
        for u in tag.uses
            user = u.user
            if user isa LLVM.ICmpInst
                pred = LLVM.API.LLVMGetICmpPredicate(user)
                pred in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || continue
                lhs, rhs = user.operands
                T = tested_with(lhs == tag ? rhs : lhs, enzyme_ctx)
                T === nothing || push!(tests, TypeTest(user, pred == LLVM.IntPredicate.EQ, T))
            elseif type_test_operand(user) == type_test_operand(tag)
                push!(todo, user)
            end
        end
    end
    return tests
end

# The type that `object` has where `inst` runs, as the tests of its type before it tell.
#
# A test that has succeeded names the type. LLVM may merge objects of which the code has only an abstract type,
# such as those of an abstract field, and the test is then all that tells it.
#
# A test that has failed excludes one. If Julia knows that a value is a `Matrix` or a `Diagonal`, as `c .* Diagonal(u)`
# is, it tests for one of them only, and takes the value for the other if the test fails. See `remaining_type`.
#
# `seen` holds the instructions whose type is being determined, as for `abs_typeof`.
function tested_type(
        @nospecialize(object::LLVM.Value), inst::LLVM.Instruction, enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Instruction} = Set{LLVM.Instruction}(),
    )::Union{Nothing, DataType}
    excluded = DataType[]
    for test in type_tests(object, enzyme_ctx)
        runs_after_test(test.compare, test.equal, inst.parent) && return test.type
        runs_after_test(test.compare, !test.equal, inst.parent) && push!(excluded, test.type)
    end
    return isempty(excluded) ? nothing : remaining_type(object, excluded, enzyme_ctx, seen)
end

# The types that `object` can have, as a `Union`, or `Any` if they are not known. `object` can merge others (PHIs and
# selects), and has the type of one of them, which `abs_typeof` has to give: that of a call that returns a `Matrix` or a
# `Diagonal` is a `Union` of both. `seen` holds the instructions whose type is being determined, as for `abs_typeof`.
function possible_types(
        @nospecialize(object::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Instruction} = Set{LLVM.Instruction}(),
    )::Type
    # The type of `object` would rest on itself, as where a loop goes on with an object that it reads from this one.
    object in seen && return Any
    merged = copy(seen)
    object isa LLVM.Instruction && push!(merged, object)
    todo = LLVM.Value[object]
    sources = LLVM.Value[]
    budget = 256
    while !isempty(todo)
        v = pop!(todo)
        if v isa LLVM.PHIInst
            inputs = LLVM.Value[value for (value, _) in v.incoming]
        elseif v isa LLVM.SelectInst
            inputs = LLVM.Value[v.operands[2], v.operands[3]]
        elseif v isa LLVM.BitCastInst || v isa LLVM.AddrSpaceCastInst
            inputs = LLVM.Value[v.operands[1]]
        else
            v in sources || push!(sources, v)
            continue
        end
        budget -= length(inputs)
        budget >= 0 || return Any
        for value in inputs
            if value isa Union{LLVM.PHIInst, LLVM.SelectInst}
                value in merged && continue
                push!(merged, value)
            end
            push!(todo, value)
        end
    end
    found = Union{}
    for v in sources
        legal, T, _ = abs_typeof(v, enzyme_ctx, true, merged)
        legal || return Any
        found = Union{found, T}
    end
    return found
end

# The one type that `object` can have if it has none of the types `excluded`, or `nothing` if several are left or not
# all are known. See `possible_types`.
function remaining_type(
        @nospecialize(object::LLVM.Value), excluded::Vector{DataType}, enzyme_ctx::Union{EnzymeContext, Nothing},
        seen::Set{LLVM.Instruction},
    )::Union{Nothing, DataType}
    found = nothing
    for T in Base.uniontypes(possible_types(object, enzyme_ctx, seen))
        T isa DataType && isconcretetype(T) || return nothing
        T in excluded && continue
        found === nothing || return nothing
        found = T
    end
    return found
end

# Whether `block` only runs after a branch in which the condition `test` was `answer`. `tree` is the dominator tree of
# the function, if there is one already.
function runs_after_test(
        test::LLVM.ICmpInst, answer::Bool, block::LLVM.BasicBlock, tree::Union{Nothing, LLVM.DomTree} = nothing,
    )::Bool
    for u in test.uses
        branch = u.user
        branch isa LLVM.BrInst && LLVM.isconditional(branch) || continue
        taken, other = answer ? branch.successors : reverse(collect(branch.successors))
        # Otherwise one can also reach that block without the test.
        taken != other && count(Returns(true), Iterators.take(taken.predecessors, 2)) == 1 || continue
        taken == block && return true
        after = if tree === nothing
            @dispose own = LLVM.DomTree(block.parent) begin
                LLVM.dominates(own, taken, block)
            end
        else
            LLVM.dominates(tree, taken, block)
        end
        after && return true
    end
    return false
end

# What names the type of a new object in libEnzyme (`juliaAllocationType`): the type of an allocation if that is a constant,
# or the function that boxes a number. `nothing` for any other value.
function allocation_type(@nospecialize(value::LLVM.Value))::Union{Nothing, LLVM.Value}
    name = called_function_name(value)
    isempty(name) && return nothing
    args = value.arguments
    length(args) == 1 && (startswith(name, "jl_box_") || startswith(name, "ijl_box_")) && return value.called_operand
    name == "julia.gc_alloc_obj" && length(args) == 3 || return nothing
    tag = args[3]
    while tag isa LLVM.ConstantExpr && tag.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
        tag = tag.operands[1]
    end
    tag isa LLVM.GlobalVariable && return tag
    # Julia's JIT also puts the address of the type into the code.
    tag isa LLVM.ConstantExpr && tag.opcode == LLVM.Opcode.IntToPtr || return nothing
    address = tag.operands[1]
    return address isa LLVM.ConstantInt && !LLVM.isnull(address) ? address : nothing
end

# Whether libEnzyme keeps the layouts of the objects that `phi` merges apart (`mayJoinDistinctJuliaBoxes`). It does if it
# finds new objects of two types among them, or one and the result of another call. It does not look at what other merges
# or loads give. This has to be the same rule: for any other `phi`, libEnzyme gives the layout that a reader finds to all
# objects, and after `narrowed_phi!` to fewer. Here it gives it to none of them, and would then give it to some.
function keeps_layouts_apart(phi::LLVM.PHIInst)::Bool
    allocated = nothing
    unknown = false
    for (value, _) in phi.incoming
        type = allocation_type(value)
        if type === nothing
            unknown |= value isa LLVM.CallBase
            continue
        end
        allocated === nothing || allocated == type || return true
        allocated = type
    end
    return allocated !== nothing && unknown
end

# Whether an object of which Enzyme knows that it is a `T` can have the concrete type `tested`. An object that is a type
# itself, such as `Float64`, has the type `DataType`, and Enzyme knows it as a `Type{Float64}`.
function may_have_type(@nospecialize(T::Type), tested::DataType)::Bool
    return tested <: T || tested <: Type && typeintersect(T, Type) !== Union{}
end

# Which objects that a PHI merges can be there where `block` runs, as far as `tests` of the type of the PHI tell. `types`
# are those of the objects (`possible_types`).
function possible_inputs(
        types::Vector{Type}, tests::Vector{TypeTest}, block::LLVM.BasicBlock, tree::LLVM.DomTree,
    )::Vector{Bool}
    possible = fill(true, length(types))
    for test in tests
        if runs_after_test(test.compare, test.equal, block, tree)
            for (i, T) in enumerate(types)
                possible[i] &= may_have_type(T, test.type)
            end
        elseif runs_after_test(test.compare, !test.equal, block, tree)
            for (i, T) in enumerate(types)
                possible[i] &= test.type !== T
            end
        end
    end
    return possible
end

# The PHI of the `possible` inputs of `phi`. The others are never there for who reads it, and null is safe for the garbage
# collector to visit.
function narrowed_phi!(phi::LLVM.PHIInst, possible::Vector{Bool})::LLVM.PHIInst
    @dispose builder = IRBuilder() begin
        position!(builder, LLVM.before(phi))
        narrowed = phi!(builder, phi.value_type, "phi.tested")
        for (i, (value, block)) in enumerate(phi.incoming)
            push!(narrowed.incoming, (possible[i] ? value : LLVM.null(phi.value_type), block))
        end
        return narrowed
    end
end

function narrow_tested_merge!(phi::LLVM.PHIInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Int
    keeps_layouts_apart(phi) && return 0
    tests = type_tests(phi, enzyme_ctx)
    isempty(tests) && return 0
    types = Type[possible_types(value, enzyme_ctx) for (value, _) in phi.incoming]
    changed = 0
    narrowed = Dict{Vector{Bool}, LLVM.PHIInst}()
    @dispose tree = LLVM.DomTree(phi.parent.parent) begin
        for use in collect(phi.uses)
            user = use.user
            # libEnzyme keeps what a branch finds through a cast to itself, and the others find no layout.
            user isa Union{LLVM.AddrSpaceCastInst, LLVM.BitCastInst, LLVM.ICmpInst} && continue
            user isa LLVM.CallInst && called_function_name(user) == "julia.typeof" && continue
            for index in 1:length(user.operands)
                user.operands[index] == phi || continue
                # A PHI reads its operand at the end of the block that it comes from.
                block = user isa LLVM.PHIInst ? user.incoming[index][2] : user.parent
                possible = possible_inputs(types, tests, block, tree)
                any(possible) && !all(possible) || continue
                own = get(narrowed, possible, nothing)
                if own === nothing
                    own = narrowed[possible] = narrowed_phi!(phi, possible)
                end
                LLVM.API.LLVMSetOperand(user, index - 1, own)
                changed += 1
            end
        end
    end
    return changed
end

"""
    narrow_tested_merges!(mod::LLVM.Module, enzyme_ctx)::Int

Where the code tests the type of an object that is one of several, and then passes it on as an object of that type, pass on
a PHI of those that can have it. Returns the number of operands it replaced.

libEnzyme finds one layout for a value. It takes that of an object that is passed on, to a function that takes a `Matrix`,
say, back to all the objects that are merged in it. If one of them is a `Diagonal`, it raised
`IllegalTypeAnalysisException`.
"""
function narrow_tested_merges!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})::Int
    haskey(mod.functions, "julia.typeof") || return 0
    merges, seen = LLVM.PHIInst[], Set{LLVM.PHIInst}()
    for use in mod.functions["julia.typeof"].uses
        call = use.user
        call isa LLVM.CallInst || continue
        object = call.operands[1]
        object isa LLVM.PHIInst && !(object in seen) || continue
        push!(seen, object)
        push!(merges, object)
    end
    changed = 0
    for phi in merges
        changed += narrow_tested_merge!(phi, enzyme_ctx)
    end
    return changed
end
