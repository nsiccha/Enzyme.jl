# The box of a variable that holds an array or a number, say.
#
# Julia keeps such a variable as a pointer to an object and a byte: the index of its type among the
# plain types of the `Union`, 0 for any other type, and the bit 0x80 if the value is in the object.
# Where the code tests that index, each branch reads the object as its own type. libEnzyme finds one
# layout for a value, so it found both in the same object and raised `IllegalTypeAnalysisException`.
#
# It keeps the layouts of an object apart where the branches test the object's own type
# (`julia.typeof`). So `separate_union_boxes!` adds such a test in front of each read in a branch
# that only the index was tested for. The code reads the object there, so it is one, and its type is
# never null: the test only tells libEnzyme that the branches are about the object's type.

# How many merges to look through for an index, a type or an object.
const UNION_MERGE_DEPTH = 3

# Whether `v` is the index byte of a value in an object, or the type of an object, or merges such.
function is_union_index(@nospecialize(v::LLVM.Value), depth::Int = UNION_MERGE_DEPTH)::Bool
    v = type_test_operand(v)
    if v isa LLVM.ConstantInt
        return v.value_type == LLVM.Int8Type() && convert(UInt, v) & 0x80 != 0
    elseif v isa LLVM.CallInst
        return called_function_name(v) == "julia.typeof"
    end
    depth > 0 || return false
    if v isa LLVM.PHIInst
        for (value, _) in v.incoming
            is_union_index(value, depth - 1) && return true
        end
    elseif v isa LLVM.SelectInst
        return is_union_index(v.operands[2], depth - 1) || is_union_index(v.operands[3], depth - 1)
    elseif v isa LLVM.Instruction && v.opcode == LLVM.Opcode.Or
        return is_union_index(v.operands[1], depth - 1) || is_union_index(v.operands[2], depth - 1)
    end
    return false
end

# The merged index or type that the condition `cond` compares with a constant, or `nothing`.
function tested_union_index(@nospecialize(cond::LLVM.Value))::Union{Nothing, LLVM.PHIInst, LLVM.SelectInst}
    cond isa LLVM.ICmpInst || return nothing
    LLVM.API.LLVMGetICmpPredicate(cond) in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || return nothing
    for value in cond.operands
        index = type_test_operand(value)
        if index isa LLVM.Instruction && index.opcode == LLVM.Opcode.And
            index = index.operands[1]
        end
        (index isa LLVM.PHIInst || index isa LLVM.SelectInst) && is_union_index(index) && return index
    end
    return nothing
end

# Add the blocks in which `v` is merged.
function add_merge_blocks!(blocks::Set{LLVM.BasicBlock}, @nospecialize(v::LLVM.Value), depth::Int = UNION_MERGE_DEPTH)::Nothing
    v isa LLVM.PHIInst || v isa LLVM.SelectInst || return
    push!(blocks, v.parent)
    depth > 0 || return
    if v isa LLVM.PHIInst
        for (value, _) in v.incoming
            add_merge_blocks!(blocks, value, depth - 1)
        end
    else
        add_merge_blocks!(blocks, v.operands[2], depth - 1)
        add_merge_blocks!(blocks, v.operands[3], depth - 1)
    end
    return
end

# Whether the object `box` is chosen where the index `index` is: both are merged in one block.
function merged_with(@nospecialize(box::LLVM.Value), @nospecialize(index::LLVM.Value))::Bool
    blocks, others = Set{LLVM.BasicBlock}(), Set{LLVM.BasicBlock}()
    add_merge_blocks!(blocks, box)
    add_merge_blocks!(others, index)
    return !isdisjoint(blocks, others)
end

# A read of an object: the instruction, the casts and offsets that lead from the object to the
# address it reads, and whether it reads the start of the object as a number.
struct BoxRead
    inst::LLVM.Instruction
    path::Vector{LLVM.Instruction}
    plain::Bool
end
is_plain(read::BoxRead) = read.plain

# Whether the call `call` takes `object` as an object that is there: not null, or of a known size.
function takes_object(call::LLVM.CallInst, @nospecialize(object::LLVM.Value))::Bool
    kinds = (EnumAttribute(:nonnull).kind, EnumAttribute("dereferenceable", 1).kind)
    for (i, arg) in enumerate(call.arguments)
        arg == object || continue
        for attr in call_argument_attributes(call, i)
            attr isa LLVM.EnumAttribute && attr.kind in kinds && return true
        end
    end
    return false
end

# `path` followed by `inst`. Not `vcat`, which reaches generic array code that other packages' methods of
# `similar` discard together with its callers.
function add_step(path::Vector{LLVM.Instruction}, @nospecialize(inst::LLVM.Instruction))::Vector{LLVM.Instruction}
    longer = copy(path)
    push!(longer, inst)
    return longer
end

function box_reads(@nospecialize(box::LLVM.Value))::Vector{BoxRead}
    reads = BoxRead[]
    todo = Tuple{LLVM.Value, Vector{LLVM.Instruction}}[(box, LLVM.Instruction[])]
    while !isempty(todo)
        value, path = pop!(todo)
        atstart = !any(Base.Fix2(isa, LLVM.GetElementPtrInst), path)
        for u in value.uses
            user = u.user
            if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
                    user isa LLVM.GetElementPtrInst && user.operands[1] == value
                push!(todo, (user, add_step(path, user)))
            elseif user isa LLVM.LoadInst
                push!(reads, BoxRead(user, path, atstart && !(user.value_type isa LLVM.PointerType)))
            elseif user isa LLVM.CallInst
                name = called_function_name(user)
                if name == "julia.pointer_from_objref"
                    push!(todo, (user, add_step(path, user)))
                    continue
                end
                if startswith(name, "llvm.memcpy") || startswith(name, "llvm.memmove")
                    user.arguments[2] == value && push!(reads, BoxRead(user, path, atstart))
                elseif isempty(path) && takes_object(user, value) && !startswith(name, "julia.")
                    push!(reads, BoxRead(user, path, false))
                end
            end
        end
    end
    return reads
end

# The branches that test an index, each with the number of the way taken, that lead to `bb`.
function union_arms(tree::LLVM.DomTree, branches::Vector{LLVM.BrInst}, bb::LLVM.BasicBlock)::Vector{Tuple{Int, Int}}
    arms = Tuple{Int, Int}[]
    for (i, branch) in enumerate(branches), (way, arm) in enumerate(branch.successors)
        # Otherwise one can also reach that block without the test.
        count(Returns(true), Iterators.take(arm.predecessors, 2)) == 1 || continue
        LLVM.dominates(tree, arm, bb) && push!(arms, (i, way))
    end
    return arms
end

# Whether at most one of two blocks runs in a round, as they are on different ways of a branch.
function are_apart(a::Vector{Tuple{Int, Int}}, b::Vector{Tuple{Int, Int}})::Bool
    for (i, way) in a, (j, other) in b
        i == j && way != other && return true
    end
    return false
end

# The reads of `box` that lie on different ways of a branch on its index and find another layout there.
function conflicting_reads(@nospecialize(box::LLVM.Value), branches::Vector{LLVM.BrInst}, tree::LLVM.DomTree)::Vector{BoxRead}
    own = LLVM.BrInst[]
    for branch in branches
        index = tested_union_index(branch.condition)
        index !== nothing && merged_with(box, index) && push!(own, branch)
    end
    isempty(own) && return BoxRead[]
    reads = box_reads(box)
    any(is_plain, reads) || return BoxRead[]
    arms = Vector{Tuple{Int, Int}}[]
    for read in reads
        push!(arms, union_arms(tree, own, read.inst.parent))
    end
    found = BoxRead[]
    for (i, read) in enumerate(reads)
        for (j, other) in enumerate(reads)
            if (read.plain || other.plain) && are_apart(arms[i], arms[j])
                push!(found, read)
                break
            end
        end
    end
    return found
end

# Test the type of `box` in front of `reads`, all in one block, and read through casts of their own there.
function test_type_before!(@nospecialize(box::LLVM.Value), reads::Vector{BoxRead}, typeof_fn::LLVM.Function)::Nothing
    first_read = nothing
    for inst in reads[1].inst.parent.instructions, read in reads
        if read.inst == inst
            first_read = inst
            @goto found
        end
    end
    @label found
    first_read === nothing && return
    @dispose B = LLVM.IRBuilder() begin
        position!(B, LLVM.before(first_read))
        tag = call!(B, typeof_fn.function_type, typeof_fn, LLVM.Value[box])
        never = icmp!(B, LLVM.IntPredicate.EQ, tag, LLVM.null(tag.value_type))
        stop = LLVM.split_block_and_insert_if_then!(never, first_read; unreachable = true)
        position!(B, LLVM.before(stop))
        # libEnzyme takes the branch for an assumption, and the test away, if that block has no error.
        emit_error(B, nothing, "Enzyme: an object that the code reads has no type")
        for read in reads
            isempty(read.path) && continue
            position!(B, LLVM.before(read.inst))
            value = box
            for step in read.path
                own = LLVM.Instruction(LLVM.API.LLVMInstructionClone(step))
                own.operands[1] = value
                LLVM.API.LLVMInsertIntoBuilderWithName(B, own, "")
                value = own
            end
            for i in 1:length(read.inst.operands)
                read.inst.operands[i] == read.path[end] && (read.inst.operands[i] = value)
            end
        end
    end
    return
end

"""
    separate_union_boxes!(mod::LLVM.Module)::Int

Test the type of an object where a branch on the index of its `Union` reads it and another branch
finds another layout in it. Returns the number of tests.
"""
function separate_union_boxes!(mod::LLVM.Module)::Int
    haskey(mod.functions, "julia.typeof") || return 0
    typeof_fn = mod.functions["julia.typeof"]
    changed = 0
    for f in mod.functions
        branches = LLVM.BrInst[]
        boxes = LLVM.Value[]
        for bb in f.blocks, inst in bb.instructions
            if inst isa LLVM.BrInst
                LLVM.isconditional(inst) && tested_union_index(inst.condition) !== nothing && push!(branches, inst)
            elseif inst isa LLVM.PHIInst || inst isa LLVM.SelectInst
                T = inst.value_type
                T isa LLVM.PointerType && T.addrspace == Tracked && push!(boxes, inst)
            end
        end
        isempty(branches) && continue
        found = Tuple{LLVM.Value, Vector{BoxRead}}[]
        @dispose tree = LLVM.DomTree(f) begin
            for box in boxes
                places = Dict{LLVM.BasicBlock, Vector{BoxRead}}()
                for read in conflicting_reads(box, branches, tree)
                    bb = read.inst.parent
                    if !haskey(places, bb)
                        places[bb] = BoxRead[]
                        push!(found, (box, places[bb]))
                    end
                    push!(places[bb], read)
                end
            end
        end
        # A test moves the rest of its block, so another box's reads there are found by their
        # instructions and not by the block.
        for (box, reads) in found
            test_type_before!(box, reads, typeof_fn)
            changed += 1
        end
    end
    return changed
end
