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
            legal, T, cc = abs_typeof(v, enzyme_ctx)
            # A plain value here is an address that `unsafe_pointer_to_objref` makes an object of. Its type, such as
            # `Ptr{Nothing}` or `UInt`, is not that of the object.
            legal && isconcretetype(T) && cc != GPUCompiler.BITS_VALUE || return nothing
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

# Whether the case `value` of a `switch` over the type `tag` is the one that is taken, or `nothing` if that is not known.
# LLVM may know the type from where it sees the object made, see `constant_type_comparison`.
function constant_type_case(@nospecialize(tag::LLVM.Value), value::UInt, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, Bool}
    if tag isa LLVM.CallInst && called_function_name(tag) == "julia.typeof"
        return constant_type_test(first(tag.arguments), value, enzyme_ctx)
    end
    T = tested_with(tag, enzyme_ctx)
    return T === nothing ? nothing : value == UInt(unsafe_to_pointer(T)) || value == type_test_tag(T)
end

# LLVM makes one `switch` of several tests of the type of an object. Take the cases out that are never taken, or go to the
# one that always is. Returns whether it changed anything.
function fold_type_switch!(inst::LLVM.SwitchInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    condition = inst.operands[1]
    condition isa LLVM.ConstantInt && return false
    condition.value_type == LLVM.IntType(Sys.WORD_SIZE) || return false
    tag = type_test_operand(condition)
    tag isa LLVM.Value || return false
    impossible = Int[]
    for (i, value) in enumerate(inst.case_values)
        answer = constant_type_case(tag, convert(UInt, value), enzyme_ctx)
        if answer === true
            inst.operands[1] = value
            return true
        end
        answer === false && push!(impossible, i)
    end
    isempty(impossible) && return false
    remove_cases!(inst, impossible)
    return true
end

# Replace `inst` by a `switch` without the cases `impossible`.
function remove_cases!(inst::LLVM.SwitchInst, impossible::Vector{Int})::Nothing
    from = inst.parent
    cases = collect(inst.cases)
    @dispose builder = IRBuilder() begin
        position!(builder, LLVM.before(inst))
        kept = switch!(builder, inst.operands[1], inst.default_dest, length(cases) - length(impossible))
        for (i, case) in enumerate(cases)
            i in impossible || push!(kept.cases, case)
        end
    end
    LLVM.erase!(inst)
    for i in impossible
        remove_incoming!(cases[i][2], from)
    end
    return nothing
end

# Take one branch from `from` out of the PHIs of `block`. They have one input per branch, also if several come from `from`.
function remove_incoming!(block::LLVM.BasicBlock, from::LLVM.BasicBlock)::Nothing
    for phi in leading_phis(block)
        incoming = collect(phi.incoming)
        for (i, (_, source)) in enumerate(incoming)
            source == from || continue
            deleteat!(incoming, i)
            break
        end
        if isempty(incoming)
            # Nothing branches to `block` any more.
            replace_uses!(phi, LLVM.UndefValue(phi.value_type))
        else
            @dispose builder = IRBuilder() begin
                position!(builder, LLVM.before(phi))
                left = phi!(builder, phi.value_type, phi.name)
                append!(left.incoming, incoming)
                replace_uses!(phi, left)
            end
        end
        LLVM.erase!(phi)
    end
    return nothing
end

# Remove impossible type arms before Enzyme's path-insensitive type analysis
# combines their incompatible object layouts with the reachable ones.
function fold_type_tests!(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing})
    changed = 0
    for f in mod.functions, bb in f.blocks
        term = bb.terminator
        term isa LLVM.SwitchInst && fold_type_switch!(term, enzyme_ctx) && (changed += 1)
    end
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

# The object that has the address `v` in the code, or the type that has the small tag `v`. Nothing is read from an address
# of which the compilation does not know that an object is there.
function object_of_address(v::LLVM.ConstantInt, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Some{Any}, Nothing}
    v.value_type == LLVM.IntType(Sys.WORD_SIZE) || return nothing
    address = convert(UInt, v)
    address < FIRST_OBJECT_ADDRESS && return small_typeof(address)
    is_known_address(v, enzyme_ctx) || return nothing
    return Some{Any}(Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, address)))
end

# The concrete type that a tag is compared with, if it comes from a global of the module, or if the code holds its address, as
# on Julia 1.10.
function tested_with(@nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    while v isa LLVM.ConstantExpr &&
            v.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.PtrToInt, LLVM.Opcode.IntToPtr)
        v = v.operands[1]
    end
    found = v isa LLVM.GlobalVariable ? named_global(v, inserted_values(enzyme_ctx)) :
        v isa LLVM.LoadInst && v.operands[1] isa LLVM.GlobalVariable ? julia_value_of_slot(v.operands[1], enzyme_ctx) :
        v isa LLVM.ConstantInt ? object_of_address(v, enzyme_ctx) : nothing
    found === nothing && return nothing
    T = something(found)
    return T isa DataType && isconcretetype(T) ? T : nothing
end

# What a branch on the type of an object tells where `block` has run: the object has one of the concrete types `types` if
# `passed`, and none of them if not.
struct TypeTest
    block::LLVM.BasicBlock
    passed::Bool
    types::Vector{DataType}
end

# Add what the branch `term` tells. It goes to `cases[i]` if the object has the type `types[i]`, which is `nothing` if that
# type is not known, and to `default` if it has none of them.
function add_type_tests!(
        tests::Vector{TypeTest}, term::LLVM.Instruction, types::Vector{Union{Nothing, DataType}},
        cases::Vector{LLVM.BasicBlock}, default::LLVM.BasicBlock,
    )::Nothing
    for block in unique!(collect(LLVM.BasicBlock, term.successors))
        # Otherwise one can also reach that block without the test.
        only_after(block, term.parent) || continue
        passed = block != default
        # Several cases can go to one block, and some to `default`, which only the types of the others are excluded in then.
        told = DataType[]
        known = true
        for (T, case) in zip(types, cases)
            (case == block) == passed || continue
            T === nothing ? (known = false) : push!(told, T)
        end
        isempty(told) || passed && !known || push!(tests, TypeTest(block, passed, told))
    end
    return nothing
end

# Whether all branches to `block` come from `from`.
function only_after(block::LLVM.BasicBlock, from::LLVM.BasicBlock)::Bool
    for source in block.predecessors
        source == from || return false
    end
    return true
end

# What the tests of the type of `object` (`julia.typeof`) against concrete types tell. LLVM can make one `switch` of several.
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
                T === nothing && continue
                for v in user.uses
                    branch = v.user
                    branch isa LLVM.BrInst && LLVM.isconditional(branch) || continue
                    same, other = branch.successors
                    pred == LLVM.IntPredicate.EQ || ((same, other) = (other, same))
                    add_type_tests!(tests, branch, Union{Nothing, DataType}[T], LLVM.BasicBlock[same], other)
                end
            elseif user isa LLVM.SwitchInst
                types = Union{Nothing, DataType}[tested_with(value, enzyme_ctx) for value in user.case_values]
                add_type_tests!(tests, user, types, LLVM.BasicBlock[block for (_, block) in user.cases], user.default_dest)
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
        runs_after_test(test, inst.parent) || continue
        test.passed || append!(excluded, test.types)
        # A `switch` can go to one place for several types, which names none.
        test.passed && length(test.types) == 1 && return only(test.types)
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
        legal, T, cc = abs_typeof(v, enzyme_ctx, true, merged)
        # The type of an address is not that of the object there, see `constant_type_test`.
        legal && cc != GPUCompiler.BITS_VALUE || return Any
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

# Whether `block` only runs after the branch that `test` tells of. `tree` is the dominator tree of the function, if there is
# one already.
function runs_after_test(test::TypeTest, block::LLVM.BasicBlock, tree::Union{Nothing, LLVM.DomTree} = nothing)::Bool
    test.block == block && return true
    tree === nothing || return LLVM.dominates(tree, test.block, block)
    @dispose own = LLVM.DomTree(block.parent) begin
        return LLVM.dominates(own, test.block, block)
    end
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

function may_have_type(@nospecialize(T::Type), tested::Vector{DataType})::Bool
    for S in tested
        may_have_type(T, S) && return true
    end
    return false
end

# Which objects that a PHI merges can be there where `block` runs, as far as `tests` of the type of the PHI tell. `types`
# are those of the objects (`possible_types`).
function possible_inputs(
        types::Vector{Type}, tests::Vector{TypeTest}, block::LLVM.BasicBlock, tree::LLVM.DomTree,
    )::Vector{Bool}
    possible = fill(true, length(types))
    for test in tests
        runs_after_test(test, block, tree) || continue
        for (i, T) in enumerate(types)
            possible[i] &= test.passed ? may_have_type(T, test.types) : !(T in test.types)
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
