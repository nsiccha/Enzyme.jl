# Julia enters a `try` with `julia.except_enter` or `setjmp`, which returns a second time when something
# below it throws. In LLVM's CFG the `catch` block therefore follows the call that entered the
# `try`, not the call that threw. The reverse pass goes back along the CFG: from the `catch`
# straight to the code before the `try`. It never undid what the `try` did before the exception,
# so the gradient missed it.
#
# `exception_edges!` gives a call that may throw a handler of its own, which branches to the
# `catch`. The `catch` block then follows the part of the `try` that ran.
#
# Two kinds of exceptions remain. A throw from inside a loop would need an exit from the middle of
# it. That makes the number of iterations unknown, and the reverse pass slow even if nothing is
# thrown. And a called function that throws leaves no record of what it did. There the reverse
# pass raises an error if the derivative depends on something that the `try` changed.
#
# In both modes Enzyme leaves out the derivative of code that always ends in a throw. The
# handlers also make that code matter to it.

const HANDLER_POPS = (
    "jl_pop_handler", "ijl_pop_handler", "jl_pop_handler_noexcept", "ijl_pop_handler_noexcept",
)

# Functions of the runtime that end or observe a handler, or never throw.
const NEVER_THROWS = (
    HANDLER_POPS..., EXCEPTION_HANDLER_PUSHES..., "jl_restore_excstack", "ijl_restore_excstack", "jl_excstack_state",
    "ijl_excstack_state", "jl_current_exception", "ijl_current_exception", "julia.except_enter",
    "julia.safepoint", "julia.write_barrier", "julia.get_pgcstack", "julia.pointer_from_objref",
    "julia.gc_alloc_obj", "julia.gc_loaded", "julia.typeof",
    # Named like intrinsics, but LLVM does not know them.
    "llvm.julia.gc_preserve_begin", "llvm.julia.gc_preserve_end",
)

# Functions of the runtime that change what Julia 1.10 puts back when it leaves a handler: the locks
# of the runtime that the thread holds, and whether the collector may run beside it. In a handler of
# its own, `jl_iolock_begin` would lose the lock that it took. No error of the program comes from
# them. A handler also puts back whether signals wait, but Julia compiles those calls inline.
const CHANGES_HANDLER_STATE = (
    "jl_iolock_begin", "jl_iolock_end",
    "jl_gc_safe_enter", "jl_gc_safe_leave", "jl_gc_unsafe_enter", "jl_gc_unsafe_leave",
)

# Julia 1.13 sets up the handler on the stack and calls setjmp directly. Match
# the two calls by the buffer they share. A C setjmp alone does not enter a try.
function handler_setup(buffer::LLVM.AllocaInst)::Union{Nothing, LLVM.CallInst}
    for use in buffer.uses
        setup = use.user
        isa(setup, LLVM.CallInst) && called_function_name(setup) in EXCEPTION_HANDLER_PUSHES || continue
        length(setup.arguments) == 2 && setup.arguments[2] == buffer && return setup
    end
    return nothing
end

function is_handler_entry(call::LLVM.CallInst)::Bool
    name = called_function_name(call)
    name == "julia.except_enter" && return true
    name in EXCEPTION_HANDLER_ENTRIES && !isempty(call.arguments) || return false
    buffer = call.arguments[1]
    return isa(buffer, LLVM.AllocaInst) && handler_setup(buffer) !== nothing
end

function handler_entries(mod::LLVM.Module)::Vector{LLVM.CallInst}
    enters = LLVM.CallInst[]
    for name in EXCEPTION_HANDLER_ENTRIES
        haskey(mod.functions, name) || continue
        entry = mod.functions[name]
        for use in entry.uses
            call = use.user
            isa(call, LLVM.CallInst) && call.called_operand == entry && is_handler_entry(call) && push!(enters, call)
        end
    end
    return enters
end

# A `try`: the call that entered it, the block it begins with, and the block of its `catch`.
struct TryRegion
    enter::LLVM.CallInst
    body::LLVM.BasicBlock
    handler::LLVM.BasicBlock
    # The `try`s inside it, and those around it.
    inside::Vector{TryRegion}
    around::Vector{TryRegion}
end

# The branch on the result of `enter`, as Julia writes it: zero enters the `try`.
function try_region(enter::LLVM.CallInst)::Union{Nothing, TryRegion}
    term = enter.parent.terminator
    isa(term, LLVM.BrInst) && LLVM.isconditional(term) || return nothing
    test = term.condition
    isa(test, LLVM.ICmpInst) || return nothing
    status, zero = test.operands
    isa(zero, LLVM.ConstantInt) && convert(Int, zero) == 0 || return nothing
    if isa(status, LLVM.ExtractValueInst)
        status = status.operands[1]
    end
    status == enter || return nothing
    body, handler = term.successors
    if test.predicate == LLVM.IntPredicate.NE
        body, handler = handler, body
    elseif test.predicate != LLVM.IntPredicate.EQ
        return nothing
    end
    return TryRegion(enter, body, handler, TryRegion[], TryRegion[])
end

# Functions of Julia itself that never throw with this many arguments, or any number of them for -1. Julia can
# call them as it does any function of unknown type.
const BUILTINS_WITHOUT_THROW = (("jl_f_tuple", -1), ("jl_f_is", 2), ("jl_f_typeof", 1), ("jl_f_nfields", 1))
# Those that only throw. Julia 1.12 and later call the second one where no method fits.
const BUILTINS_THAT_THROW = ("jl_f_throw", "jl_f_throw_methoderror")

# The name of the function that the runtime calls with boxed arguments in `call`, or "".
function runtime_callee_name(call::LLVM.CallInst)::String
    called_function_name(call) == "julia.call" || return ""
    callee = call.arguments[1]
    return isa(callee, LLVM.Function) ? public_runtime_name(callee.name) : ""
end

function may_throw(call::LLVM.CallInst)::Bool
    runs_program(call) || return false
    public_runtime_name(called_function_name(call)) in CHANGES_HANDLER_STATE && return false
    builtin = runtime_callee_name(call)
    for (name, count) in BUILTINS_WITHOUT_THROW
        # Before them are the function to call and the object of the builtin.
        builtin == name && count in (-1, length(call.arguments) - 2) && return false
    end
    callee = call.called_operand
    isa(callee, LLVM.Function) && haskey(callee.function_attributes, :nounwind) && return false
    nounwind = EnumAttribute(:nounwind).kind
    for attr in callsite_function_attributes(call)
        isa(attr, LLVM.EnumAttribute) && attr.kind == nounwind && return false
    end
    return true
end

# Whether `call` may change memory of the program, as neither the runtime's own functions nor
# intrinsics do, other than those that copy.
writes_memory(call::LLVM.CallInst)::Bool =
    runs_program(call) && !is_nonwriting_runtime_call(call) && !(runtime_callee_name(call) in BUILTINS_THAT_THROW)

# Whether `call` runs more than an intrinsic or a function of the runtime for exceptions and memory.
function runs_program(call::LLVM.CallInst)::Bool
    callee = call.called_operand
    isa(callee, LLVM.InlineAsm) && return false
    return !isa(callee, LLVM.Function) || !(LLVM.isintrinsic(callee) || callee.name in NEVER_THROWS || is_handler_entry(call))
end

## One entry for each `try`

# The block that `bb` only leads to, if LLVM made it to split an edge, or `bb` itself.
function edge_target(bb::LLVM.BasicBlock)::LLVM.BasicBlock
    while is_edge_block(bb)
        bb = only(bb.terminator.successors)
    end
    return bb
end

function is_edge_block(bb::LLVM.BasicBlock)::Bool
    term = bb.terminator
    isa(term, LLVM.BrInst) && !LLVM.isconditional(term) && length(bb.predecessors) == 1 || return false
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) || inst == term || return false
    end
    return true
end

# LLVM copies the head of a loop to the block before the loop. Where it enters a `try`, two calls of
# `julia.except_enter` then lead to one `try` and one `catch`, with a PHI for all that differs. Make them
# one call again. Otherwise a handler in that `try` could not tell which of them it stands in for.
function join_entries!(regions::Vector{TryRegion})::Vector{TryRegion}
    groups = Vector{TryRegion}[]
    for region in regions
        found = false
        for group in groups
            first(group).enter.parent.parent == region.enter.parent.parent || continue
            edge_target(first(group).body) == edge_target(region.body) || continue
            edge_target(first(group).handler) == edge_target(region.handler) || continue
            push!(group, region)
            found = true
            break
        end
        found || push!(groups, TryRegion[region])
    end
    joined = TryRegion[]
    for group in groups
        one = length(group) == 1 ? nothing : join_entries_of!(group)
        if one !== nothing
            push!(joined, one)
            continue
        end
        for region in group
            push!(joined, try_region(region.enter)::TryRegion)
        end
    end
    return joined
end

# The instructions that a block runs from `enter` on.
function entry_tail(enter::LLVM.CallInst)::Vector{LLVM.Instruction}
    tail = LLVM.Instruction[]
    for inst in enter.parent.instructions
        (inst == enter || !isempty(tail)) && push!(tail, inst)
    end
    return tail
end

# What `inst`, an instruction of an `entry_tail`, is: the call, the test of its result, the branch, or
# the member of its result with that index. `nothing` for any other instruction.
function entry_part(inst::LLVM.Instruction, enter::LLVM.CallInst)::Union{Nothing, Symbol, Int}
    inst == enter && return :enter
    inst == enter.parent.terminator && return :branch
    inst == enter.parent.terminator.condition && return :test
    isa(inst, LLVM.ExtractValueInst) && inst.operands[1] == enter || return nothing
    return Int(only(value_indices(inst)))
end

function join_entries_of!(group::Vector{TryRegion})::Union{Nothing, TryRegion}
    model = first(group).enter
    parts = Dict{LLVM.Value, Union{Symbol, Int}}()
    edge_target(first(group).body) == edge_target(first(group).handler) && return nothing
    for region in group
        enter = region.enter
        collect(LLVM.Value, enter.arguments) == collect(LLVM.Value, model.arguments) || return nothing
        enter.parent.terminator.condition.predicate == LLVM.IntPredicate.EQ || return nothing
        for inst in entry_tail(enter)
            part = entry_part(inst, enter)
            part === nothing && return nothing
            parts[inst] = part
        end
    end
    for region in group, bb in (region.body, region.handler)
        drop_edge_blocks!(region.enter.parent, bb)
    end
    body, handler = model.parent.terminator.successors
    from = LLVM.BasicBlock[region.enter.parent for region in group]
    joins_phis(body, from, parts) && joins_phis(handler, from, parts) && only_joined_uses(parts) || return nothing

    fn = model.parent.parent
    join = LLVM.BasicBlock(fn, "enters")
    B = LLVM.IRBuilder()
    position!(B, LLVM.at_end(join))
    # What the entries hand on differently, before anything else in the block.
    merged = Dict{LLVM.PHIInst, LLVM.Value}()
    phis = append!(leading_phis(body), leading_phis(handler))
    for phi in phis
        values = incoming_from(phi, from)
        haskey(parts, first(values)) && continue
        merged[phi] = first(values)
        allequal(values) && continue
        own = phi!(B, phi.value_type, phi.name)
        append!(own.incoming, collect(zip(values, from)))
        merged[phi] = own
    end
    enter = LLVM.Instruction(LLVM.API.LLVMInstructionClone(model))
    LLVM.API.LLVMInsertIntoBuilder(B, enter)
    new = Dict{Union{Symbol, Int}, LLVM.Value}(:enter => enter)
    status = enter
    if !isa(enter.value_type, LLVM.IntegerType)
        status = new[0] = extract_value!(B, enter, 0)
        new[1] = extract_value!(B, enter, 1)
    end
    new[:test] = icmp!(B, LLVM.IntPredicate.EQ, status, LLVM.null(status.value_type))
    br!(B, new[:test], body, handler)
    for phi in phis
        part = get(parts, first(incoming_from(phi, from)), nothing)
        value = part === nothing ? merged[phi] : new[part]
        rest = Tuple{LLVM.Value, LLVM.BasicBlock}[(v, pred) for (v, pred) in phi.incoming if !(pred in from)]
        if !isempty(rest)
            moved = phi!(phi_builder(phi), phi.value_type)
            append!(moved.incoming, push!(rest, (value, join)))
            value = moved
        end
        replace_uses!(phi, value)
        # One entry can hand on what the other one got from `phi`.
        for other in keys(merged)
            merged[other] == phi && (merged[other] = value)
        end
        LLVM.erase!(phi)
    end
    for region in group
        bb = region.enter.parent
        tail = entry_tail(region.enter)
        loop = haskey(last(tail).metadata, "llvm.loop") ? last(tail).metadata["llvm.loop"] : nothing
        foreach(LLVM.erase!, reverse!(tail))
        position!(B, LLVM.at_end(bb))
        jump = br!(B, join)
        loop === nothing || (jump.metadata["llvm.loop"] = loop)
    end
    dispose(B)
    return TryRegion(enter, body, handler, TryRegion[], TryRegion[])
end

# Let `pred` branch straight to the `edge_target` of its successor `bb`.
function drop_edge_blocks!(pred::LLVM.BasicBlock, bb::LLVM.BasicBlock)::Nothing
    while is_edge_block(bb)
        next = only(bb.terminator.successors)
        for phi in collect(bb.instructions)
            isa(phi, LLVM.PHIInst) || break
            replace_uses!(phi, first(only(phi.incoming)))
            LLVM.erase!(phi)
        end
        for phi in collect(next.instructions)
            isa(phi, LLVM.PHIInst) || break
            moved = phi!(phi_builder(phi), phi.value_type)
            append!(moved.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(v, from == bb ? pred : from) for (v, from) in phi.incoming])
            replace_uses!(phi, moved)
            LLVM.erase!(phi)
        end
        successors = pred.terminator.successors
        for i in 1:length(successors)
            successors[i] == bb && (successors[i] = next)
        end
        LLVM.API.LLVMDeleteBasicBlock(bb)
        bb = next
    end
    return nothing
end

function leading_phis(bb::LLVM.BasicBlock)::Vector{LLVM.PHIInst}
    phis = LLVM.PHIInst[]
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) || break
        push!(phis, inst)
    end
    return phis
end

incoming_from(phi::LLVM.PHIInst, blocks::Vector{LLVM.BasicBlock})::Vector{LLVM.Value} =
    LLVM.Value[incoming_value(phi, bb) for bb in blocks]

# Whether each PHI of `bb` takes from all of the blocks `from` the same one of `parts`, or none.
function joins_phis(bb::LLVM.BasicBlock, from::Vector{LLVM.BasicBlock}, parts::Dict{LLVM.Value, Union{Symbol, Int}})::Bool
    for phi in bb.instructions
        isa(phi, LLVM.PHIInst) || break
        allequal(Union{Nothing, Symbol, Int}[get(parts, value, nothing) for value in incoming_from(phi, from)]) || return false
    end
    return true
end

# Whether nothing uses one of `parts` but the others in its block, and the PHIs that the block leads to.
function only_joined_uses(parts::Dict{LLVM.Value, Union{Symbol, Int}})::Bool
    for part in keys(parts), use in part.uses
        user = use.user
        haskey(parts, user) && continue
        isa(user, LLVM.PHIInst) || return false
        for (value, pred) in user.incoming
            value == part && !(pred == part.parent && user.parent in pred.terminator.successors) && return false
        end
    end
    return true
end

## Which blocks a `try` has

# How many handlers `call` pops, zero for any other call.
function popped_handlers(call::LLVM.CallInst)::Int
    called_function_name(call) in HANDLER_POPS || return 0
    count = last(call.arguments)
    return isa(count, LLVM.ConstantInt) ? convert(Int, count) : typemax(Int32)
end

# The blocks of a `try`, each with the number of handlers entered since, itself included, where
# the block begins. The blocks of inner `try`s are among them, and so are their `catch`es.
function handler_depths(region::TryRegion)::Dict{LLVM.BasicBlock, Int}
    depths = Dict{LLVM.BasicBlock, Int}(region.body => 1)
    todo = LLVM.BasicBlock[region.body]
    while !isempty(todo)
        bb = pop!(todo)
        depth = depths[bb]
        for inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            is_handler_entry(inst) && (depth += 1)
            depth -= popped_handlers(inst)
            depth <= 0 && break
        end
        depth <= 0 && continue
        for succ in bb.terminator.successors
            # An exit that this pass adds to the `try` goes to its `catch`.
            (haskey(depths, succ) || succ == region.handler) && continue
            depths[succ] = depth
            push!(todo, succ)
        end
    end
    return depths
end

# Whether `inst` is in the `try` with the blocks `depths`, or in a `try` inside it.
function is_inside(depths::Dict{LLVM.BasicBlock, Int}, inst::LLVM.Instruction)::Bool
    depth = get(depths, inst.parent, 0)
    for other in inst.parent.instructions
        (depth <= 0 || other == inst) && break
        isa(other, LLVM.CallInst) || continue
        is_handler_entry(other) && (depth += 1)
        depth -= popped_handlers(other)
    end
    return depth > 0
end

# The blocks of `fn` that never reach a `ret`.
function dead_ends(fn::LLVM.Function)::Set{LLVM.BasicBlock}
    dead = Set{LLVM.BasicBlock}(fn.blocks)
    todo = LLVM.BasicBlock[bb for bb in fn.blocks if isa(bb.terminator, LLVM.RetInst)]
    while !isempty(todo)
        bb = pop!(todo)
        bb in dead || continue
        delete!(dead, bb)
        append!(todo, bb.predecessors)
    end
    return dead
end

## What a `try` may have changed

# An address: `value` itself, or with `inside` a reference in the memory at `value`, at that byte or anywhere. If
# it is `deep`, also all that one can reach from it.
struct Address
    value::LLVM.Value
    inside::Int
    deep::Bool
end

const ITSELF = -1
const ANYWHERE = -2

Address(@nospecialize(value::LLVM.Value), deep::Bool)::Address = Address(value, ITSELF, deep)

# Arguments of a function, by their position, or 0 for all, each with an `inside` as in a deep `Address`.
const ArgumentParts = Vector{Tuple{Int, Int}}

# Which parts of the arguments of a function to find: behind which it may write (`:written`), and that a number
# (`:numbers`), a number that depends on more than its arguments (`:computed`) or in place of a reference
# (`:replaced`), which it may return (`:returned`), or which it may put in the memory for a result, at a position and a
# byte (`:result`). And the arguments from which it computes numbers that it puts anywhere (`:given`), and those that it
# may put into an older object (`:kept`), with `ANYWHERE` for what it has loaded from one. Also behind which it may put a
# number or an object that holds one (`:shown`), and all arguments if it may put one into a global array (`:global`).
const PartsKey = Tuple{Symbol, LLVM.Function, Int, Int}

# What the pass knows of the functions that a `try` calls.
struct KnownFunctions
    parts::Dict{PartsKey, ArgumentParts}
    # Those that it is looking at, and whether one of them led back to itself.
    open::Vector{PartsKey}
    cyclic::Base.RefValue{Bool}
    # What `stored_references` found, for as long as the code does not change.
    stored::Dict{Address, Vector{Address}}
    # Those that start a task or wait for one, also through what they call.
    tasks::Set{LLVM.Function}
end

KnownFunctions(mod::LLVM.Module)::KnownFunctions = KnownFunctions(
    Dict{PartsKey, ArgumentParts}(), PartsKey[], Ref(false), Dict{Address, Vector{Address}}(), functions_with_tasks(mod),
)

# Whether `fn` is the function of Julia that starts a task, or the one that waits for a task.
function starts_or_waits(fn::LLVM.Function)::Bool
    haskey(fn.function_attributes, "enzyme_math") || return false
    return (fn.function_attributes["enzyme_math"]::LLVM.StringAttribute).value in ("jl_enq_work", "jl_wait")
end

# The functions of `mod` that start a task or wait for one. If such a call throws, or something else before the
# `catch` whose way back leaves it out, no reverse pass undoes what the task did. The reverse of starting the task
# would even wait for ever for that of the task, which the reverse of waiting starts (`runtime_enq_work_rev`).
function functions_with_tasks(mod::LLVM.Module)::Set{LLVM.Function}
    found, todo = Set{LLVM.Function}(), LLVM.Function[]
    for fn in mod.functions
        starts_or_waits(fn) && push!(todo, fn)
    end
    while !isempty(todo)
        fn = pop!(todo)
        fn in found && continue
        push!(found, fn)
        for use in fn.uses
            call = use.user
            isa(call, LLVM.CallInst) && call.called_operand == fn && push!(todo, call.parent.parent)
        end
    end
    return found
end

function known_parts!(known::KnownFunctions, key::PartsKey)::ArgumentParts
    if haskey(known.parts, key)
        known.cyclic[] |= key in known.open
        return known.parts[key]
    end
    parts = known.parts[key] = Tuple{Int, Int}[]
    push!(known.open, key)
    union!(parts, look_for_parts(known, key))
    pop!(known.open)
    if isempty(known.open) && known.cyclic[]
        # A function in a cycle was read before all was known of the others. Repeat until nothing is new.
        while add_parts!(known)
        end
        known.cyclic[] = false
        # The keys come in any order. The derivative must be the same every time.
        for found in values(known.parts)
            sort!(found)
        end
    end
    return parts
end

function add_parts!(known::KnownFunctions)::Bool
    count, added = length(known.parts), false
    for key in collect(PartsKey, keys(known.parts))
        parts = known.parts[key]
        before = length(parts)
        push!(known.open, key)
        union!(parts, look_for_parts(known, key))
        pop!(known.open)
        added |= length(parts) > before
    end
    return added || length(known.parts) > count
end

# Most functions here lead back to `known_parts!`. In such a circle, Julia 1.10 can infer that a function always returns
# `true` although it does not, and then leaves the other branch out. So hide the way back.
look_for_parts(known::KnownFunctions, key::PartsKey)::ArgumentParts = Base.inferencebarrier(find_parts)(known, key)::ArgumentParts

function find_parts(known::KnownFunctions, key::PartsKey)::ArgumentParts
    what, fn, i, inside = key
    what == :returned && return find_returned(known, fn)
    what == :given && return find_given(known, fn)
    what == :kept && return find_kept(known, fn)
    what == :global && return find_global_stores(known, fn)
    what == :result || return find_written(known, fn, what)
    return find_result(known, fn, i, inside)
end

# The values that the addresses `todo` are computed or loaded from: arguments, objects, calls and constants.
function address_sources(todo::Vector{Address}, known::KnownFunctions)::Vector{Address}
    sources, seen = Address[], Set{Address}()
    while !isempty(todo)
        address = pop!(todo)
        address in seen && continue
        push!(seen, address)
        from = address_origins(address, known)
        isempty(from) ? push!(sources, address) : append!(todo, from)
    end
    return sources
end

# What `address` is computed or loaded from, one step back.
function address_origins(address::Address, known::KnownFunctions)::Vector{Address}
    val, deep = address.value, address.deep
    address.inside == ITSELF || return reference_origins(address, known)
    if isa(val, LLVM.PHIInst)
        return Address[Address(from, deep) for (from, _) in val.incoming]
    elseif isa(val, LLVM.SelectInst)
        return Address[Address(val.operands[2], deep), Address(val.operands[3], deep)]
    elseif isa(val, LLVM.LoadInst)
        return Address[Address(val.operands[1], 0, deep)]
    elseif isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
            isa(val, LLVM.ExtractValueInst) || isa(val, LLVM.IntToPtrInst) || isa(val, LLVM.PtrToIntInst)
        return Address[Address(val.operands[1], deep)]
    elseif isa(val, LLVM.Instruction) && val.opcode in (LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.InsertValue)
        # Julia 1.10 computes with a `Ptr` as an integer.
        return Address[Address(val.operands[1], deep), Address(val.operands[2], deep)]
    elseif isa(val, LLVM.Instruction) && val.opcode == LLVM.Opcode.Freeze
        return Address[Address(val.operands[1], deep)]
    elseif is_address_call(val)
        return Address[Address(last(val.arguments), deep)]
    elseif isa(val, LLVM.CallInst)
        found = makes_new_object(val) ? Address[] : returned_origins(val, known)
        # A copy of an array of objects refers to the same ones.
        deep && called_function_name(val) in ARRAY_COPIES && may_refer(val) && push!(found, Address(val.arguments[1], true))
        # Also what the program puts in the object later.
        deep && is_tracked_reference(val) && append!(found, stored_references(val, ANYWHERE, true, known))
        return found
    end
    return Address[]
end

const ARRAY_COPIES = ("jl_array_copy", "ijl_array_copy")

# Whether `val` is a call that returns the address in its last argument.
is_address_call(@nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.CallInst) && called_function_name(val) in (DATA_ADDRESS_CALLS..., "julia.pointer_from_objref")

# What the reference `address.inside` the memory at `address.value` comes from.
function reference_origins(address::Address, known::KnownFunctions)::Vector{Address}
    base, offset = get_base_and_offset(address.value)
    inside, deep = address.inside == ANYWHERE ? ANYWHERE : address.inside + offset, address.deep
    # A loop can move the address on and on.
    0 <= inside < 1024 || (inside = ANYWHERE)
    if isa(base, LLVM.AllocaInst)
        return stored_references(base, inside, deep, known)
    elseif makes_new_object(base)
        found = stored_references(base, inside, deep, known)
        # The runtime itself puts the address of its data in an array.
        return isempty(found) ? Address[Address(base, true)] : found
    elseif isa(base, LLVM.PHIInst)
        return Address[Address(from, inside, deep) for (from, _) in base.incoming]
    elseif isa(base, LLVM.SelectInst)
        return Address[Address(base.operands[2], inside, deep), Address(base.operands[3], inside, deep)]
    elseif isa(base, LLVM.GetElementPtrInst)
        return Address[Address(base.operands[1], ANYWHERE, deep)]
    elseif called_function_name(base) == DATA_AT_DISTANCE
        return Address[Address(base.arguments[2], ANYWHERE, deep)]
    elseif is_address_call(base)
        return Address[Address(last(base.arguments), inside, deep)]
    elseif isa(base, LLVM.Argument) && is_passed_by_reference(base)
        return base == address.value ? Address[] : Address[Address(base, inside, deep)]
    end
    # A part of an object leads to all of it.
    return Address[Address(base, true)]
end

# The parts of the arguments of `call` that lead to what it returns.
function returned_origins(call::LLVM.CallInst, known::KnownFunctions)::Vector{Address}
    is_address(call) || return Address[]
    if called_function_name(call) in ARRAY_RESHAPES
        return length(call.arguments) == 3 ? Address[Address(call.arguments[2], true)] : Address[]
    end
    isa(call.called_operand, LLVM.InlineAsm) && return Address[]
    callee = call.called_operand
    return argument_addresses(call, isa(callee, LLVM.Function) ? known_parts!(known, (:returned, callee, 0, 0)) : [(0, ITSELF)])
end

# The addresses that `parts` of the arguments of `call` stand for.
function argument_addresses(call::LLVM.CallInst, parts::ArgumentParts)::Vector{Address}
    found = Address[]
    callee = call.called_operand
    blas = isa(callee, LLVM.Function) && isempty(callee.blocks) && known_blas_routine(callee)
    for (i, arg) in enumerate(call.arguments), (position, inside) in parts
        position in (0, i) && (is_address(arg) || takes_pointer(callee, i)) || continue
        attrs = call_argument_attributes(call, i)
        # What BLAS only reads is marked. Elsewhere, such a mark says nothing about what the memory refers to.
        (any(is_result_slot_attr, attrs) || blas && any(is_readonly, attrs)) && continue
        if inside != ITSELF
            push!(found, Address(arg, inside, true))
        elseif isa(callee, LLVM.Function) && i <= length(callee.parameters) && passed_type(callee, i) !== nothing
            # A call never changes what Julia passes by reference, only what that refers to.
            push!(found, Address(arg, ANYWHERE, true))
        else
            push!(found, Address(arg, true))
            is_tracked_reference(arg) || push!(found, Address(arg, ANYWHERE, true))
        end
    end
    return found
end

function argument_parts(sources::Vector{Address})::ArgumentParts
    return Tuple{Int, Int}[(LLVM.index(a.value), a.inside == ANYWHERE ? ITSELF : a.inside) for a in sources if isa(a.value, LLVM.Argument)]
end

# The parts of the arguments of `fn` that it may return, alone or in a new object.
function find_returned(known::KnownFunctions, fn::LLVM.Function)::ArgumentParts
    isempty(fn.blocks) && return [(0, ITSELF)]
    returned = Tuple{Int, Int}[]
    for bb in fn.blocks
        isa(bb.terminator, LLVM.RetInst) || continue
        for val in bb.terminator.operands
            union!(returned, argument_parts(address_sources(Address[Address(val, true)], known)))
        end
    end
    return returned
end

# The parts of the arguments of `fn` that it may put in its memory for a result, the parameter `i`.
function find_result(known::KnownFunctions, fn::LLVM.Function, i::Int, inside::Int)::ArgumentParts
    isempty(fn.blocks) && return [(0, ITSELF)]
    result, others = fn.parameters[i], Address[]
    for source in address_sources(copy(stored_references(result, inside, true, known)), known)
        source.value == result || push!(others, source)
    end
    return argument_parts(others)
end

# Whether a value of the type `T` can hold an address.
function may_hold_address(T::LLVM.LLVMType)::Bool
    isa(T, LLVM.PointerType) && return true
    (isa(T, LLVM.ArrayType) || isa(T, LLVM.VectorType)) && return may_hold_address(T.element_type)
    isa(T, LLVM.StructType) || return false
    for E in collect(T.elements)
        may_hold_address(E) && return true
    end
    return false
end

# Whether `val` is an address, or an aggregate that can hold one. On Julia 1.10, a `Ptr` is an integer.
function is_address(@nospecialize(val::LLVM.Value))::Bool
    may_hold_address(val.value_type) && return true
    isa(val.value_type, LLVM.IntegerType) && val.value_type.width == 8 * sizeof(Int) || return false
    seen, todo = Set{LLVM.Value}(), LLVM.Value[val]
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        if isa(val, LLVM.PtrToIntInst)
            return true
        elseif isa(val, LLVM.Argument)
            takes_pointer(val.parent, LLVM.index(val)) && return true
        elseif isa(val, LLVM.LoadInst) || isa(val, LLVM.CallInst)
            found, T, _ = abs_typeof(val, enzyme_context())
            found && T <: Ptr && return true
        elseif isa(val, LLVM.PHIInst)
            append!(todo, LLVM.Value[from for (from, _) in val.incoming])
        elseif isa(val, LLVM.SelectInst)
            push!(todo, val.operands[2], val.operands[3])
        elseif isa(val, LLVM.Instruction) && val.opcode in (LLVM.Opcode.Add, LLVM.Opcode.Sub)
            push!(todo, val.operands[1], val.operands[2])
        end
    end
    return false
end

# Whether the parameter `i` of `callee` is a `Ptr`, which is an integer on Julia 1.10.
function takes_pointer(@nospecialize(callee::LLVM.Value), i::Int)::Bool
    isa(callee, LLVM.Function) && i <= length(callee.parameters) || return false
    T, _ = enzyme_extract_parm_type(callee, i, false)
    return isa(T, Type) && T <: Ptr
end

# The type of the memory that the parameter `i` of `fn` points to, if that is a struct or a tuple that Julia
# passes by reference, or the array of its references that Julia 1.12 and later pass next to it.
function passed_type(fn::LLVM.Function, i::Int)::Union{Nothing, LLVM.LLVMType}
    param = fn.parameters[i]
    isa(param.value_type, LLVM.PointerType) && !is_tracked_reference(param) || return nothing
    rooted = custom_rule_rooted_type(fn, i)
    rooted === nothing || return LLVM.ArrayType(tracked_reference_type(), inline_roots_type(rooted))
    T, cc = enzyme_extract_parm_type(fn, i, false)
    return isa(T, Type) && cc == GPUCompiler.BITS_REF ? convert(LLVM.LLVMType, T)::LLVM.LLVMType : nothing
end

is_passed_by_reference(arg::LLVM.Argument)::Bool = passed_type(arg.parent, LLVM.index(arg)) !== nothing

# Functions of Julia's runtime that return an element or a field, in a new object if it is stored inline.
const ELEMENT_READS = ("jl_arrayref", "jl_genericmemoryref", "jl_get_nth_field_checked")

# Whether `store` puts a new handler in the task, as compiled code does from Julia 1.11 on.
function sets_handler(store::LLVM.StoreInst)::Bool
    value = store.operands[1]
    isa(value, LLVM.AllocaInst) && return handler_setup(value) !== nothing
    return isa(value, LLVM.ExtractValueInst) && isa(value.operands[1], LLVM.CallInst) &&
        called_function_name(value.operands[1]) == "julia.except_enter"
end

# The addresses that `inst` may write to, with `on_throw` only if it may then still throw. Nothing that `written_addresses`
# calls may call this method, for the reason at `look_for_parts`.
function written_addresses(inst::LLVM.Instruction, known::KnownFunctions, on_throw::Bool)::Vector{Address}
    if on_throw && isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function)
        fn = inst.called_operand
        !isempty(fn.blocks) && writes_only_on_return(known, fn) && return Address[]
    end
    return written_addresses(inst, known)
end

function written_addresses(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Address}
    if isa(inst, LLVM.StoreInst)
        return sets_handler(inst) ? Address[] : Address[Address(inst.operands[2], false)]
    end
    isa(inst, Union{LLVM.AtomicRMWInst, LLVM.AtomicCmpXchgInst}) && return Address[Address(inst.operands[1], false)]
    isa(inst, LLVM.CallInst) || return Address[]
    name = called_function_name(inst)
    startswith(name, "llvm.mem") && return Address[Address(inst.arguments[1], false)]
    # Only some of the elements of a vector.
    (startswith(name, "llvm.masked.") && inst.value_type == LLVM.VoidType()) && return Address[Address(inst.arguments[2], false)]
    (writes_memory(inst) && root_path_may_write(inst)) || return Address[]
    # Julia 1.10 reshapes an array by making a header that shares its data. A later
    # store through the new header still reaches the data (see `returned_origins`).
    name in ARRAY_RESHAPES && return Address[]
    public_runtime_name(name) in ELEMENT_READS && return Address[]
    makes_exception(inst) && return Address[]
    has_no_method(inst) && return Address[]
    callee = inst.called_operand
    isa(callee, LLVM.Function) || return argument_addresses(inst, [(0, ITSELF)])
    return argument_addresses(inst, known_parts!(known, (:written, callee, 0, 0)))
end

# Whether Julia is constructing an exception without changing its arguments.
# In particular, `Base.throw_boundserror` passes the array to `BoundsError`.
function makes_exception(call::LLVM.CallInst)::Bool
    operands = dynamic_call_operands(call)
    operands === nothing && return false
    index, splat = operands
    splat && return false
    found, F = absint(call.arguments[index], enzyme_context())
    found || return false
    F = Base.unwrap_unionall(unbind(F))
    (isa(F, DataType) && F <: Exception) || return false
    # A user can also add methods to a type defined in Base.
    called_function_name(call) == "julia.call2" || return false
    found, mi = absint(call.arguments[2], enzyme_context())
    found && isa(mi, Core.MethodInstance) || return false
    if F === BoundsError && mi.def isa Method && mi.def.module in (Core, Base)
        return true
    end
    return is_effect_free_method(mi)
end

# Whether no method fits `call`, which then throws a `MethodError` before it runs anything. Julia 1.12 and
# later call `Core.throw_methoderror` instead.
function has_no_method(call::LLVM.CallInst)::Bool
    VERSION < v"1.12-" && runtime_callee_name(call) == "jl_apply_generic" || return false
    args = call.arguments
    found, F = absint(args[2], enzyme_context())
    found || return false
    F = unbind(F)
    # Julia finds the code of these without a method.
    (isa(F, Core.Builtin) || isa(F, Core.OpaqueClosure)) && return false
    types = Any[Core.Typeof(F)]
    for i in 3:length(args)
        found, T, _ = abs_typeof(args[i], enzyme_context())
        found || return false
        push!(types, T)
    end
    signature = Tuple{types...}
    lo, hi = Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(signature, nothing, -1, enzyme_world(), false, lo, hi, Ptr{Int32}(C_NULL))
    # There may be one by now.
    (isa(matches, Vector) && isempty(matches) && hi[] == typemax(UInt)) || return false
    # Compile again once there is one.
    add_method_set_edge!(enzyme_context().edges, signature, enzyme_world(), lo, hi)
    return true
end

# Whether Julia has inferred that `mi` changes nothing that existed before the call.
function is_effect_free_method(mi::Core.MethodInstance)::Bool
    ci = inferred_code_instance(mi, enzyme_world())
    return ci !== nothing && Core.Compiler.is_effect_free(Core.Compiler.decode_effects(ci.ipo_purity_bits))
end

# What Julia inferred for `mi` in `world`, if it did. It also stores entries without effects, for
# code that it did not infer, among others. Their bits are zero, which would decode as the effects
# of a method that changes nothing. A method without any effect has other bits.
function inferred_code_instance(mi::Core.MethodInstance, world::UInt)::Union{Nothing, Core.CodeInstance}
    isdefined(mi, :cache) || return nothing
    ci = mi.cache
    while true
        if (!hasfield(Core.CodeInstance, :owner) || ci.owner === nothing) && ci.ipo_purity_bits != 0 &&
                ci.min_world <= world <= code_instance_max_world(ci)
            return ci
        end
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
    return
end

# A throwing call can lose only the writes that precede its exception. For instance,
# `copyto!` checks both ranges before it moves any data. Keep counting the move when
# the call returns and a *later* call throws. Only discard a write here if a straight
# path from it to a return contains no further call that could throw.
function writes_only_on_return(known::KnownFunctions, fn::LLVM.Function)::Bool
    for bb in fn.blocks, inst in bb.instructions
        writes_arguments(inst, known) && !returns_after_write(inst) && return false
    end
    return true
end

function returns_after_write(inst::LLVM.Instruction)::Bool
    seen = Set{LLVM.BasicBlock}()
    while true
        if isa(inst, LLVM.RetInst)
            return true
        elseif isa(inst, LLVM.BrInst) && !LLVM.isconditional(inst)
            bb = only(inst.successors)
            bb in seen && return false
            push!(seen, bb)
            inst = first(bb.instructions)
        else
            isa(inst, LLVM.CallInst) && may_throw(inst) && return false
            next = LLVM.next(inst)
            next === nothing && return false
            inst = next
        end
    end
    return
end

writes_arguments(inst::LLVM.Instruction, known::KnownFunctions)::Bool =
    !isempty(argument_parts(address_sources(written_addresses(inst, known), known)))

function find_written(known::KnownFunctions, fn::LLVM.Function, what::Symbol)::ArgumentParts
    haskey(fn.function_attributes, "enzyme_inactive") && return Tuple{Int, Int}[]
    # Those that only throw write nothing of the program.
    isempty(fn.blocks) && return is_noreturn(fn) ? Tuple{Int, Int}[] : [(0, ITSELF)]
    written = Tuple{Int, Int}[]
    for bb in fn.blocks, inst in bb.instructions
        found = what == :written ? written_addresses(inst, known) :
            what == :numbers ? number_addresses(inst, known) :
            what == :shown ? shown_addresses(inst, known) :
            what == :computed ? computed_addresses(inst, known) : replaced_addresses(inst, known)
        union!(written, argument_parts(address_sources(found, known)))
    end
    return written
end

# Whether a load reads the slot `slot` in one of `blocks`.
function reads_slot(@nospecialize(slot::LLVM.Value), blocks::Set{LLVM.BasicBlock})::Bool
    todo = LLVM.Value[slot]
    while !isempty(todo)
        for use in pop!(todo).uses
            user = use.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, user)
            elseif isa(user, LLVM.Instruction) && !isa(user, LLVM.StoreInst)
                is_slot_mark(user) && continue
                user.parent in blocks && return true
            end
        end
    end
    return false
end

# Whether `inst` only marks where a slot is in use, or what it is for a debugger. LLVM adds the kind of the
# address to some of the names, as in `llvm.lifetime.end.p0`.
function is_slot_mark(@nospecialize(inst::LLVM.Value))::Bool
    name = called_function_name(inst)
    return startswith(name, "llvm.lifetime.") || startswith(name, "llvm.dbg.")
end

# Memory that the code after an exception may read: the object `base`, or `offset` bytes behind the
# address `base` a value of the type `type`, a float or a reference to an object. With the type `void`,
# memory that the pass cannot name (see `unknown_place`).
struct ChangedPlace
    base::LLVM.Value
    offset::Int
    type::Union{Nothing, LLVM.LLVMType}
end

# The objects from before a call, or a `try`, that code there may have put into another one, and whether there can be more.
struct OlderObjects
    named::Vector{LLVM.Value}
    unnamed::Bool
end
OlderObjects()::OlderObjects = OlderObjects(LLVM.Value[], false)

# For the `offset` of an object: raise too if a reference in it can have been replaced, by the type of the object.
const OR_REPLACED = -1

# Nothing can check what was changed there, so the reverse pass raises whenever the exception happened.
unknown_place()::ChangedPlace = ChangedPlace(LLVM.ConstantInt(LLVM.Int1Type(), 1), 0, LLVM.VoidType())

# What the pass knows of one `try`.
struct TryAnalysis
    region::TryRegion
    depths::Dict{LLVM.BasicBlock, Int}
    dead::Set{LLVM.BasicBlock}
    # What control may reach from the `catch`, or from that of a `try` around this one.
    after::Set{LLVM.BasicBlock}
    # The blocks of each `try` inside this one, and its `catch`.
    inner::Vector{Pair{Dict{LLVM.BasicBlock, Int}, LLVM.BasicBlock}}
    # See `reached_blocks`.
    reached::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}
    tree::LLVM.DomTree
    known::KnownFunctions
    # The blocks where a call can get no handler because another `try` leads to them too.
    without_handler::Set{LLVM.BasicBlock}
    # See `comes_from_try`.
    made::Dict{LLVM.Value, Bool}
end

function TryAnalysis(region::TryRegion, known::KnownFunctions, regions::Vector{TryRegion})
    fn = region.enter.parent.parent
    inner = Pair{Dict{LLVM.BasicBlock, Int}, LLVM.BasicBlock}[handler_depths(other) => other.handler for other in region.inside]
    todo = LLVM.BasicBlock[region.handler]
    for other in region.around
        push!(todo, other.handler)
    end
    after = Set{LLVM.BasicBlock}(todo)
    while !isempty(todo)
        for succ in pop!(todo).terminator.successors
            succ in after && continue
            push!(after, succ)
            push!(todo, succ)
        end
    end
    depths = handler_depths(region)
    return TryAnalysis(
        region, depths, dead_ends(fn), after, inner,
        Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}(), LLVM.DomTree(fn), known,
        without_handler(region, depths, regions), Dict{LLVM.Value, Bool}(),
    )
end

function without_handler(region::TryRegion, depths::Dict{LLVM.BasicBlock, Int}, regions::Vector{TryRegion})::Set{LLVM.BasicBlock}
    blocks = Set{LLVM.BasicBlock}(keys(depths))
    shared = Set{LLVM.BasicBlock}()
    for other in regions
        (other === region || other in region.inside || other in region.around) && continue
        other.enter.parent.parent == region.enter.parent.parent || continue
        union!(shared, intersect(blocks, keys(handler_depths(other))))
    end
    return shared
end

# LLVM can copy the entry of a loop. The task pointer and its handler field
# must both be available where we want to install the nested handler.
function can_install_handler(t::TryAnalysis, call::LLVM.CallInst)::Bool
    call.parent in t.without_handler && return false
    VERSION < v"1.11-" && return true
    enter = t.region.enter
    address = handler_address(enter)
    address !== nothing && is_available(t, address, call) || return false
    called_function_name(enter) == "julia.except_enter" && return true
    setup = handler_setup(enter.arguments[1]::LLVM.AllocaInst)::LLVM.CallInst
    return is_available(t, setup.arguments[1], call)
end

# The blocks that control can reach from the end of `bb` without leaving the `try`, also through an
# exception that a `try` inside this one catches.
function reached_blocks(t::TryAnalysis, bb::LLVM.BasicBlock)::Set{LLVM.BasicBlock}
    haskey(t.reached, bb) && return t.reached[bb]
    reached = t.reached[bb] = Set{LLVM.BasicBlock}()
    todo = LLVM.BasicBlock[bb]
    while !isempty(todo)
        from = pop!(todo)
        next = collect(LLVM.BasicBlock, from.terminator.successors)
        for (blocks, handler) in t.inner
            haskey(blocks, from) && push!(next, handler)
        end
        for succ in next
            (haskey(t.depths, succ) && !(succ in reached)) || continue
            push!(reached, succ)
            push!(todo, succ)
        end
    end
    return reached
end

# The places that `inst` may change and that the code after an exception may read. They are named by
# values that are available at `at`.
function changed_places(t::TryAnalysis, inst::LLVM.Instruction, at::LLVM.Instruction, on_throw::Bool = false)::Vector{ChangedPlace}
    places = ChangedPlace[]
    for address in written_addresses(inst, t.known, on_throw)
        base, offset = get_base_and_offset(address.value)
        type = isa(inst, LLVM.StoreInst) ? inst.operands[1].value_type : nothing
        if address.inside == ITSELF && (isa(base, LLVM.AllocaInst) || (type !== nothing && isa(base, LLVM.Argument) && !is_tracked_reference(base)))
            add_memory!(places, t, base, offset, type)
        else
            add_objects!(places, t, address, at)
        end
    end
    if isa(inst, LLVM.CallInst)
        add_lost_references!(places, t, inst, at)
        callee = inst.called_operand
        isa(callee, LLVM.Function) && callee in t.known.tasks && push!(places, unknown_place())
    end
    return unique!(places)
end

# Add the reference `inside` the memory of the argument `arg`, which Julia passes by reference, or all of them.
function add_references!(places::Vector{ChangedPlace}, arg::LLVM.Argument, inside::Int)::Nothing
    fn = arg.parent
    any(is_result_slot_attr, collect(fn.parameter_attributes[LLVM.index(arg)])) && return nothing
    T, _ = enzyme_extract_parm_type(fn, LLVM.index(arg), false)
    # Julia 1.12 and later pass the references next to such a value, and not in it.
    isa(T, Type) && inline_roots_type(T) != 0 && return nothing
    found = ChangedPlace[]
    add_scalars!(found, arg, 0, passed_type(fn, LLVM.index(arg))::LLVM.LLVMType, fn.parent.datalayout)
    for place in found
        place.type == tracked_reference_type() && inside in (ANYWHERE, place.offset) && push!(places, place)
    end
    return nothing
end

# Add the floats and references of a value of the type `type` that is stored `offset` bytes behind
# `base`. Without a type, all those of the slot `base`.
function add_memory!(places::Vector{ChangedPlace}, t::TryAnalysis, @nospecialize(base::LLVM.Value), offset::Int, type::Union{Nothing, LLVM.LLVMType})::Nothing
    if isa(base, LLVM.AllocaInst)
        # A slot made in the `try` ends with it.
        instruction_dominates(t.tree, base, t.region.enter) && reads_slot(base, t.after) || return nothing
        if type === nothing
            offset, type = 0, slot_layout(base)
        end
        type = floats_in(type)
    else
        # Typed, as in `TrySlots`: `collect` of an unknown type calls conversions that any package can add.
        arg = base::LLVM.Argument
        any(is_result_slot_attr, collect(arg.parent.parameter_attributes[LLVM.index(arg)])) && return nothing
    end
    type === nothing || add_scalars!(places, base, offset, type, t.region.enter.parent.parent.parent.datalayout)
    return nothing
end

# The type of what the slot `slot` holds: that of the struct that a call takes from it, or its own.
function slot_layout(slot::LLVM.AllocaInst)::LLVM.LLVMType
    own = slot.allocated_type
    isa(own, LLVM.ArrayType) && isa(own.element_type, LLVM.IntegerType) || return own
    dl = slot.parent.parent.parent.datalayout
    for use in slot.uses
        call = use.user
        isa(call, LLVM.CallInst) && isa(call.called_operand, LLVM.Function) || continue
        for i in 1:min(length(call.arguments), length(call.called_operand.parameters))
            call.arguments[i] == slot || continue
            type = passed_type(call.called_operand, i)
            type !== nothing && LLVM.abi_size(dl, type) == LLVM.abi_size(dl, own) && return type
        end
    end
    return own
end

# Julia 1.12 and later make the slot of a `Float64` or of a struct of integers. The derivative of what is an
# integer in the program is zero.
function floats_in(type::LLVM.LLVMType)::LLVM.LLVMType
    if isa(type, LLVM.IntegerType)
        type.width == 64 && return LLVM.DoubleType()
        type.width == 32 && return LLVM.FloatType()
        type.width == 16 && return LLVM.HalfType()
    elseif isa(type, LLVM.ArrayType) && isa(type.element_type, LLVM.IntegerType)
        bytes = Int(type.length) * (Int(type.element_type.width) ÷ 8)
        bytes % 8 == 0 && return LLVM.ArrayType(LLVM.DoubleType(), bytes ÷ 8)
        bytes % 4 == 0 && return LLVM.ArrayType(LLVM.FloatType(), bytes ÷ 4)
        bytes % 2 == 0 && return LLVM.ArrayType(LLVM.HalfType(), bytes ÷ 2)
    end
    return type
end

function add_scalars!(places::Vector{ChangedPlace}, base::LLVM.Value, offset::Int, type::LLVM.LLVMType, dl::LLVM.DataLayout)::Nothing
    if isa(type, LLVM.FloatingPointType) || type == tracked_reference_type()
        push!(places, ChangedPlace(base, offset, type))
    elseif isa(type, LLVM.StructType)
        for (i, T) in enumerate(collect(type.elements))
            add_scalars!(places, base, offset + LLVM.offsetof(dl, type, i), T, dl)
        end
    elseif isa(type, LLVM.ArrayType) || isa(type, LLVM.VectorType)
        T = type.element_type
        for i in 1:Int(type.length)
            add_scalars!(places, base, offset + (i - 1) * Int(LLVM.abi_size(dl, T)), T, dl)
        end
    end
    return nothing
end

# Add the objects that lead to `address` and that are available at `at`, the nearest ones, or an unknown place
# if not all are known.
function add_objects!(places::Vector{ChangedPlace}, t::TryAnalysis, address::Address, at::LLVM.Instruction)::Nothing
    seen, todo = Set{Address}(), Address[address]
    # Whether one way back came to an end.
    ends = false
    while !isempty(todo)
        address = pop!(todo)
        address in seen && continue
        push!(seen, address)
        val = address.value
        if isa(val, LLVM.Constant)
            ends |= isa(val.value_type, LLVM.PointerType)
            continue
        end
        base = first(get_base_and_offset(val))
        if address.inside == ITSELF
            if is_tracked_reference(val) && is_available(t, val, at)
                push!(places, ChangedPlace(val, 0, nothing))
                ends = true
                # If nothing needs the shadow of an object that the `try` made, the reverse pass may have an empty
                # one. What that object refers to can be older, and must be checked too.
                comes_from_try(t, val) || continue
            elseif isa(val, LLVM.AllocaInst)
                add_memory!(places, t, val, 0, nothing)
                ends = true
                continue
            end
        elseif isa(base, LLVM.AllocaInst)
            # What the slot refers to. The code after the exception may know it from elsewhere.
            add_memory!(places, t, base, 0, nothing)
            ends = true
        elseif isa(base, LLVM.Argument) && is_passed_by_reference(base)
            offset = last(get_base_and_offset(val))
            add_references!(places, base, address.inside == ANYWHERE ? ANYWHERE : address.inside + offset)
            ends = true
            continue
        elseif !address.deep && has_own_data(base) && is_available(t, base, at)
            # The data of this array, which may be allocated in one of several branches before the `try`.
            push!(places, ChangedPlace(base, 0, nothing))
            ends = true
            continue
        end
        origins = address_origins(address, t.known)
        append!(todo, origins)
        if address.inside == ITSELF && isa(val, LLVM.CallInst) && !is_address_call(val)
            # What a call before the `try` returned is not left out if it has no name here, as memory of C.
            is_made_in_try(t, val) || called_function_name(val) in OWN_MEMORY || push!(places, unknown_place())
            # What a new object refers to is looked at too.
            ends |= makes_new_object(val)
        end
        isempty(origins) || continue
        if isa(val, LLVM.CallInst) || isa(base, LLVM.AllocaInst) || isa(val, LLVM.Argument) && is_result_slot(val)
            # A new object, memory of the runtime, a slot that refers to nothing older, or the memory for a result,
            # which the `catch` fills anew.
            ends = true
        elseif is_address(val)
            push!(places, unknown_place())
            ends = true
        end
    end
    ends || push!(places, unknown_place())
    return nothing
end

# Calls that return memory of the runtime itself, which holds nothing of the program.
const OWN_MEMORY = (
    "julia.get_pgcstack", "julia.get_pgcstack_or_new", "jl_get_pgcstack", "julia.ptls_states", "jl_get_ptls_states",
    "jl_get_current_task", "ijl_get_current_task",
)

is_result_slot(arg::LLVM.Argument)::Bool =
    any(is_result_slot_attr, collect(arg.parent.parameter_attributes[LLVM.index(arg)]))

# The function that `call` runs may both change the numbers in `places` and replace a reference in an object that is
# older than the `try`. After it threw, that object may no longer lead to the numbers. Raise then, or if only the
# value itself tells its type, let the reverse pass decide.
function add_lost_references!(places::Vector{ChangedPlace}, t::TryAnalysis, call::LLVM.CallInst, at::LLVM.Instruction)::Nothing
    may_lose_numbers(t, places, at) && !isempty(number_addresses(call, t.known)) || return nothing
    append!(places, replaced_in_older_objects(t, call, at))
    return nothing
end

# Whether one of `places`, named by values that are available at `at`, leads to its numbers by references that code
# may replace.
function may_lose_numbers(t::TryAnalysis, places::Vector{ChangedPlace}, at::LLVM.Instruction)::Bool
    for place in places
        is_unknown(place) && return true
        if place.type === nothing
            # The `catch` loads this object anew, and may find another one.
            isa(place.base, LLVM.Instruction) && !instruction_dominates(t.tree, place.base, at) && return true
            known, T, _ = abs_typeof(place.base, enzyme_context())
        elseif place.type == tracked_reference_type()
            known, T = referred_type(place)
        else
            continue
        end
        (!known || may_lose_reference(T, 0)) && return true
    end
    return false
end

# Whether the type of the object that the variable `place` holds is known, and that type.
function referred_type(place::ChangedPlace)::Tuple{Bool, Type}
    arg = place.base
    isa(arg, LLVM.Argument) || return (false, Any)
    T, _ = enzyme_extract_parm_type(arg.parent, LLVM.index(arg), false)
    at = place.offset
    while isa(T, DataType) && isconcretetype(T)
        i = 0
        for j in 1:fieldcount(T)
            Int(fieldoffset(T, j)) <= at && Core.sizeof(T) > 0 && (i = j)
        end
        i == 0 && return (false, Any)
        at -= Int(fieldoffset(T, i))
        F = fieldtype(T, i)
        isa(F, Type) && Base.allocatedinline(F) || return (at == 0 && isa(F, DataType) && isconcretetype(F)) ? (true, F) : (false, Any)
        T = F
    end
    return (false, Any)
end

# What to check because `inst` may replace a reference to numbers in an object that is older than the `try`: that
# object, if it is available at `at` and only its value tells its type, or an unknown place.
function replaced_in_older_objects(t::TryAnalysis, inst::LLVM.Instruction, at::LLVM.Instruction)::Vector{ChangedPlace}
    found, seen, todo = ChangedPlace[], Set{Address}(), Address[]
    for address in replaced_addresses(inst, t.known)
        # A store replaces one in this object, and a call maybe in any that it can reach from here.
        push!(todo, isa(inst, LLVM.StoreInst) ? owner(address) : address)
    end
    while !isempty(todo)
        address = pop!(todo)
        address in seen && continue
        push!(seen, address)
        val = address.value
        isa(val, LLVM.Constant) && continue
        if address.inside == ITSELF && is_tracked_reference(val)
            known, T, _ = abs_typeof(val, enzyme_context())
            known && !may_lose_reference(T, 0) && continue
            older = isa(val, LLVM.CallInst) && !is_address_call(val) && !is_made_in_try(t, val)
            if older || is_available(t, val, t.region.enter)
                (known || !is_available(t, val, at)) && return ChangedPlace[unknown_place()]
                push!(found, ChangedPlace(val, OR_REPLACED, nothing))
                continue
            end
        end
        origins = address_origins(address, t.known)
        append!(todo, origins)
        # An object or a variable of the `try` itself ends the trail.
        (!isempty(origins) || isa(first(get_base_and_offset(val)), Union{LLVM.AllocaInst, LLVM.CallInst})) && continue
        if isa(val, LLVM.Argument)
            is_result_slot(val) && continue
            T, _ = enzyme_extract_parm_type(val.parent, LLVM.index(val), false)
            isa(T, Type) && !may_lose_reference(T, 0) && continue
        end
        is_address(val) && return ChangedPlace[unknown_place()]
    end
    return found
end

# Functions of C that make an array longer. They move what it holds and lose nothing.
const GROWS_AN_ARRAY = (
    "jl_array_grow_beg", "jl_array_grow_end", "jl_array_grow_at", "jl_array_sizehint", "jl_array_ptr_1d_push",
    "jl_array_ptr_1d_append",
)

# The addresses where `inst` may replace a reference. Not those of an array itself, which gets new memory as it
# grows.
function replaced_addresses(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Address}
    if isa(inst, LLVM.StoreInst)
        may_hold_address(inst.operands[1].value_type) || clears_reference(inst) || return Address[]
        is_array(first(get_base_and_offset(inst.operands[2]))) && return Address[]
        return written_addresses(inst, known)
    end
    isa(inst, LLVM.CallInst) || return written_addresses(inst, known)
    callee = inst.called_operand
    if isa(callee, LLVM.Function)
        public_runtime_name(callee.name) in GROWS_AN_ARRAY && return Address[]
        isempty(callee.blocks) || return argument_addresses(inst, known_parts!(known, (:replaced, callee, 0, 0)))
    end
    return written_addresses(inst, known)
end

# Whether `store` may take a reference out of an array, as `delete!` does with the integer 0 on Julia 1.10.
function clears_reference(store::LLVM.StoreInst)::Bool
    value = store.operands[1]
    isa(value, LLVM.ConstantInt) && LLVM.width(value.value_type) == 8 * sizeof(Int) || return false
    return LLVM.isatomic(store) && convert(Int, value) == 0
end

# The addresses where `inst` may change a number.
function number_addresses(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Address}
    if isa(inst, LLVM.StoreInst)
        # Not the length of an array.
        may_hold_address(inst.operands[1].value_type) && return Address[]
        is_array(first(get_base_and_offset(inst.operands[2]))) && return Address[]
    elseif isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function)
        callee = inst.called_operand
        public_runtime_name(callee.name) in GROWS_AN_ARRAY && return Address[]
        if !isempty(callee.blocks)
            writes_memory(inst) || return Address[]
            return argument_addresses(inst, known_parts!(known, (:numbers, callee, 0, 0)))
        end
    end
    return written_addresses(inst, known)
end

# The operations on numbers whose result is a constant if those numbers are.
const NUMBER_OPERATIONS = (
    LLVM.Opcode.FAdd, LLVM.Opcode.FSub, LLVM.Opcode.FMul, LLVM.Opcode.FDiv, LLVM.Opcode.FNeg, LLVM.Opcode.FPExt,
    LLVM.Opcode.FPTrunc, LLVM.Opcode.SIToFP, LLVM.Opcode.UIToFP, LLVM.Opcode.BitCast, LLVM.Opcode.Select, LLVM.Opcode.PHI,
)

# Add what the number `value` is computed from, other than constants, to `sources`.
function add_number_sources!(sources::Vector{LLVM.Value}, @nospecialize(value::LLVM.Value))::Nothing
    seen, todo = Set{LLVM.Value}(), LLVM.Value[value]
    while !isempty(todo)
        val = pop!(todo)
        (isa(val, LLVM.Constant) || val in seen) && continue
        push!(seen, val)
        if isa(val, LLVM.PHIInst)
            append!(todo, LLVM.Value[from for (from, _) in val.incoming])
        elseif isa(val, LLVM.Instruction) && val.opcode in NUMBER_OPERATIONS
            append!(todo, collect(LLVM.Value, val.operands))
        else
            push!(sources, val)
        end
    end
    return nothing
end

# What the numbers that `inst` stores, or that the function it calls computes only from its arguments and stores, are
# computed from.
function stored_number_sources(inst::LLVM.Instruction, known::KnownFunctions)::Vector{LLVM.Value}
    sources = LLVM.Value[]
    if isa(inst, LLVM.StoreInst)
        may_hold_address(inst.operands[1].value_type) || add_number_sources!(sources, inst.operands[1])
    elseif isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function) && !isempty(inst.called_operand.blocks)
        for (i, _) in known_parts!(known, (:given, inst.called_operand, 0, 0))
            add_number_sources!(sources, inst.arguments[i])
        end
    end
    return sources
end

function find_given(known::KnownFunctions, fn::LLVM.Function)::ArgumentParts
    given = Tuple{Int, Int}[]
    for bb in fn.blocks, inst in bb.instructions, source in stored_number_sources(inst, known)
        isa(source, LLVM.Argument) && union!(given, [(Int(LLVM.index(source)), ITSELF)])
    end
    return given
end

function has_other_source(sources::Vector{LLVM.Value})::Bool
    for source in sources
        isa(source, LLVM.Argument) || return true
    end
    return false
end

# The addresses where `inst` may put a number that is computed from more than constants and arguments, or a reference
# to one. An array that only gets longer at its end has none there yet.
function computed_addresses(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Address}
    if isa(inst, LLVM.StoreInst)
        value = inst.operands[1]
        may_hold_address(value.value_type) && return written_addresses(inst, known)
        # Nor is the length of an array one.
        is_array(first(get_base_and_offset(inst.operands[2]))) && return Address[]
        has_other_source(stored_number_sources(inst, known)) || return Address[]
    elseif isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function)
        callee = inst.called_operand
        (startswith(callee.name, "llvm.memset.") || only_grows_at_end(callee)) && return Address[]
        if !isempty(callee.blocks)
            writes_memory(inst) || return Address[]
            what = has_other_source(stored_number_sources(inst, known)) ? :numbers : :computed
            return argument_addresses(inst, known_parts!(known, (what, callee, 0, 0)))
        end
    end
    return written_addresses(inst, known)
end

# Whether `inst` may put a number that is not a constant in memory that it did not make itself.
puts_computed_numbers(inst::LLVM.Instruction, known::KnownFunctions)::Bool =
    !isempty(stored_number_sources(inst, known)) || !isempty(computed_addresses(inst, known))

# Whether `fn` is the function of Julia that makes a vector longer at its end, or one that only makes room, also in a `Dict`.
# These keep the place of the elements.
function only_grows_at_end(fn::LLVM.Function)::Bool
    @static if VERSION >= v"1.11-"
        mi = first(enzyme_custom_extract_mi(fn, false))
        isa(mi, Core.MethodInstance) || return false
        F = Base.unwrap_unionall(mi.specTypes).parameters[1]
        return F === typeof(Base._growend!) || F === typeof(sizehint!) && mi.def.module === Base
    else
        return public_runtime_name(fn.name) in ("jl_array_grow_end", "jl_array_sizehint")
    end
end

function is_array(@nospecialize(val::LLVM.Value))::Bool
    is_tracked_reference(val) || return false
    found, T, _ = abs_typeof(val, enzyme_context())
    return found && T <: Array
end

# Whether `val` is an array or the memory of one, so that an address loaded from it is that of its elements.
function has_own_data(@nospecialize(val::LLVM.Value))::Bool
    is_tracked_reference(val) || return false
    found, T, _ = abs_typeof(val, enzyme_context())
    return found && isa(T, DataType) && stored_type(T) !== nothing
end

# Whether code may replace a reference to numbers in what a value of the type `T` leads to.
function may_lose_reference(@nospecialize(T::Type), depth::Int)::Bool
    isa(T, DataType) && isconcretetype(T) && depth < 5 || return true
    T <: Union{Type, Module, Symbol, String, Core.MethodInstance} && return false
    E = stored_type(T)
    E === nothing || return is_or_has_address(E) && leads_to_number(E, depth + 1)
    has_address(T) || return false
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        ismutabletype(T) && is_or_has_address(F) && leads_to_number(F, depth + 1) && return true
        may_lose_reference(F, depth + 1) && return true
    end
    return false
end

# Whether a value of the type `T` can hold a float or lead to one.
function leads_to_number(@nospecialize(T), depth::Int)::Bool
    isa(T, Union) && return leads_to_number(T.a, depth) || leads_to_number(T.b, depth)
    isa(T, Type) || return true
    T <: Union{AbstractString, Type, Module, Symbol, Core.MethodInstance} && return false
    isa(T, DataType) && isconcretetype(T) && depth < 5 || return true
    T <: AbstractFloat && return true
    T <: Ptr && return leads_to_number(T.parameters[1], depth + 1)
    E = stored_type(T)
    E === nothing || return leads_to_number(E, depth + 1)
    for i in 1:fieldcount(T)
        leads_to_number(fieldtype(T, i), depth + 1) && return true
    end
    return false
end

# The type of the elements of an array type, without a call of `eltype`, which any package can extend.
function stored_type(@nospecialize(T::DataType))
    T <: Array && return T.parameters[1]
    @static if VERSION >= v"1.11-"
        T <: GenericMemory && return T.parameters[2]
    end
    return nothing
end

# Whether the `try` itself, and not the code before it, has the instruction `inst`.
is_made_in_try(t::TryAnalysis, inst::LLVM.Instruction)::Bool =
    haskey(t.depths, inst.parent) && !instruction_dominates(t.tree, inst, t.region.enter)

# Whether the object `val` can be one that the `try` made, or a part of one.
function comes_from_try(t::TryAnalysis, @nospecialize(val::LLVM.Value))::Bool
    haskey(t.made, val) && return t.made[val]
    return t.made[val] = finds_object_of_try(t, val)
end

function finds_object_of_try(t::TryAnalysis, @nospecialize(val::LLVM.Value))::Bool
    is_available(t, val, t.region.enter) && return false
    seen, todo = Set{Address}(), Address[Address(val, false)]
    while !isempty(todo)
        address = pop!(todo)
        address in seen && continue
        push!(seen, address)
        from = address.value
        isa(from, LLVM.CallInst) && !is_address_call(from) && !instruction_dominates(t.tree, from, t.region.enter) && return true
        append!(todo, address_origins(address, t.known))
    end
    return false
end

# The address that `ptr` is a part of.
function address_root(@nospecialize(ptr::LLVM.Value))::LLVM.Value
    while isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst) || isa(ptr, LLVM.GetElementPtrInst)
        ptr = ptr.operands[1]
    end
    return ptr
end

# The addresses that are stored in the slot or the object `memory`, at the byte `inside` or anywhere. Do not
# change the result: it is kept for the next time.
function stored_references(@nospecialize(memory::LLVM.Value), inside::Int, deep::Bool, known::KnownFunctions)::Vector{Address}
    key = Address(memory, inside, deep)
    haskey(known.stored, key) && return known.stored[key]
    found = find_stored_references(memory, inside, deep, known)
    # Not all is known yet of functions that call each other.
    known.cyclic[] || (known.stored[key] = found)
    return found
end

function find_stored_references(@nospecialize(memory::LLVM.Value), inside::Int, deep::Bool, known::KnownFunctions)::Vector{Address}
    found, seen, todo = Address[], Set{LLVM.Value}(), LLVM.Value[memory]
    while !isempty(todo)
        ptr = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        base, offset = get_base_and_offset(ptr)
        # Where in what is stored at `ptr` the reference is. A negative number is before it.
        anywhere = base != memory || inside == ANYWHERE
        part = anywhere ? ANYWHERE : inside - offset
        for use in ptr.uses
            user = use.user
            if isa(user, LLVM.StoreInst)
                value = user.operands[1]
                user.operands[2] == ptr && is_address(value) || continue
                anywhere || 0 <= part < Int(LLVM.abi_size(user.parent.parent.parent.datalayout, value.value_type)) || continue
                push!(found, Address(value, deep))
            elseif is_address_call(user)
                last(user.arguments) == ptr && push!(todo, user)
            elseif isa(user, LLVM.CallInst)
                (anywhere || part >= 0) && append!(found, copied_references(user, ptr, part, deep, memory, known))
            elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                user.operands[1] == ptr && push!(todo, user)
            elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || isa(user, LLVM.PtrToIntInst) || isa(user, LLVM.IntToPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.Instruction) && user.opcode in (LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Freeze)
                # Julia 1.10 computes with a `Ptr` as an integer.
                push!(todo, user)
            elseif isa(user, LLVM.LoadInst) && !isa(memory, LLVM.AllocaInst) && isa(user.value_type, LLVM.PointerType)
                # The elements of an array, or with `deep`, what is stored in an object that this one refers to.
                (deep || !is_tracked_reference(user)) && push!(todo, user)
            end
        end
    end
    return found
end

# The addresses that `call` may store in `memory`, to a part of which its argument `ptr` points: a copy, the
# result of a call, or for an object, anything else that the call has.
function copied_references(
        call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), part::Int, deep::Bool, @nospecialize(memory::LLVM.Value),
        known::KnownFunctions,
    )::Vector{Address}
    args = collect(call.arguments)
    if startswith(called_function_name(call), "llvm.mem")
        args[1] == ptr && isa(args[2].value_type, LLVM.PointerType) || return Address[]
        # What an array of numbers refers to is its own memory, not a part of what is copied there.
        first(get_base_and_offset(ptr)) == memory && is_array(memory) || may_refer(memory) || return Address[]
        if isa(args[3], LLVM.ConstantInt)
            part < convert(Int, args[3]) || return Address[]
        else
            part = ANYWHERE
        end
        return Address[Address(args[2], part, deep)]
    end
    i = findfirst(==(ptr), args)
    i === nothing && return Address[]
    if any(is_result_slot_attr, call_argument_attributes(call, i))
        callee = call.called_operand
        has_parameter = isa(callee, LLVM.Function) && i <= length(callee.parameters)
        return argument_addresses(call, has_parameter ? known_parts!(known, (:result, callee, i, part)) : [(0, ITSELF)])
    end
    isa(memory, LLVM.AllocaInst) && return Address[]
    may_refer(memory) && ptr in LLVM.Value[a.value for a in written_addresses(call, known)] || return Address[]
    # It may also store what it makes itself, which is only known as a part of the object.
    found = Address[Address(memory, true)]
    for address in argument_addresses(call, [(0, ITSELF)])
        address.value == ptr || push!(found, address)
    end
    return found
end

# Whether the object `memory` can refer to others, as an array of numbers can not.
function may_refer(@nospecialize(memory::LLVM.Value))::Bool
    found, T, _ = abs_typeof(memory, enzyme_context())
    found && isa(T, DataType) && isconcretetype(T) || return true
    E = stored_type(T)
    return E === nothing ? has_address(T) : is_or_has_address(E)
end

# Whether an element or a field of the type `T` is a reference, also to an object that only holds numbers, or has one
# or a `Ptr` in it.
is_or_has_address(@nospecialize(T))::Bool = !Base.allocatedinline(T) || has_address(T)

# Whether a value of the type `T` holds a reference or a `Ptr`.
function has_address(@nospecialize(T))::Bool
    isa(T, Union) && return has_address(T.a) || has_address(T.b)
    isa(T, DataType) && isconcretetype(T) && Base.datatype_pointerfree(T) || return true
    T <: Ptr && return true
    for i in 1:fieldcount(T)
        has_address(fieldtype(T, i)) && return true
    end
    return false
end

# Whether `val` has a value at `at`, or, for the start of the `try`, `rebuild!` can load it there.
function is_available(t::TryAnalysis, @nospecialize(val::LLVM.Value), at::LLVM.Instruction)::Bool
    isa(val, LLVM.Instruction) || return true
    instruction_dominates(t.tree, val, at) && return true
    at == t.region.enter || return false
    if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        return is_available(t, val.operands[1], at)
    elseif isa(val, LLVM.LoadInst)
        # A field of an object that is known to have it, whatever the `try` tests first.
        base, offset = get_base_and_offset(val.operands[1])
        return is_tracked_reference(val) && is_tracked_reference(base) && offset >= 0 &&
            offset + sizeof(Int) <= object_bytes(base, t.known) && is_available(t, base, at)
    end
    return false
end

# How many bytes the object `ref` is known to have, wherever it comes from.
function object_bytes(@nospecialize(ref::LLVM.Value), known::KnownFunctions)::Int
    bytes, seen, todo = typemax(Int), Set{LLVM.Value}(), LLVM.Value[ref]
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        marked = marked_bytes(val)
        if marked > 0
            bytes = min(bytes, marked)
        elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst) || isa(val, LLVM.BitCastInst)
            append!(todo, LLVM.Value[from.value for from in address_origins(Address(val, false), known)])
        elseif isa(val, LLVM.LoadInst) && isa(address_root(val.operands[1]), LLVM.AllocaInst)
            # What is copied to the slot is not the object itself, and has no such mark.
            append!(todo, LLVM.Value[from.value for from in address_origins(Address(val.operands[1], 0, false), known)])
        elseif !(isa(val, LLVM.Constant) && LLVM.isnull(val))
            return 0
        end
    end
    return bytes == typemax(Int) ? 0 : bytes
end

# How many bytes the argument or load `ref` is marked to have, or 0.
function marked_bytes(@nospecialize(ref::LLVM.Value))::Int
    if isa(ref, LLVM.Argument)
        for attr in collect(ref.parent.parameter_attributes[LLVM.index(ref)])
            isa(attr, LLVM.EnumAttribute) && attr.kind == EnumAttribute("dereferenceable", 1).kind && return Int(attr.value)
        end
    elseif isa(ref, LLVM.LoadInst)
        for kind in ("dereferenceable", "dereferenceable_or_null")
            haskey(ref.metadata, kind) || continue
            return convert(Int, LLVM.Value(only(ref.metadata[kind].operands)))
        end
    end
    return 0
end

# `val`, which is available at the start of the `try`, for code in the `catch` that only an exception from this entry
# reaches. Another entry of the same `try`, as in an unrolled loop, can lead to the `catch` without `val`.
function value_in_catch(t::TryAnalysis, @nospecialize(val::LLVM.Value))::LLVM.Value
    handler, entry = t.region.handler, t.region.enter.parent
    isa(val, LLVM.Instruction) || return val
    instruction_dominates(t.tree, val, first(handler.instructions)) && return val
    none = LLVM.null(val.value_type)
    for phi in handler.instructions
        isa(phi, LLVM.PHIInst) || break
        phi.value_type == val.value_type || continue
        found = true
        for (value, from) in phi.incoming
            found &= value == (from == entry ? val : none)
        end
        found && return phi
    end
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(first(handler.instructions)))
    phi = phi!(B, val.value_type)
    for pred in handler.predecessors
        push!(phi.incoming, (pred == entry ? val : none, pred))
    end
    dispose(B)
    return phi
end

# The value of `val`, which `is_available` at the start of the `try`, for the `catch`, loaded anew if need be.
function rebuild!(B::LLVM.IRBuilder, t::TryAnalysis, @nospecialize(val::LLVM.Value))::LLVM.Value
    (isa(val, LLVM.Instruction) && !instruction_dominates(t.tree, val, t.region.enter)) || return value_in_catch(t, val)
    from = rebuild!(B, t, isa(val, LLVM.LoadInst) ? first(get_base_and_offset(val.operands[1])) : val.operands[1])
    isa(val, LLVM.BitCastInst) && return bitcast!(B, from, val.value_type)
    isa(val, LLVM.AddrSpaceCastInst) && return addrspacecast!(B, from, val.value_type)
    offset = last(get_base_and_offset(val.operands[1]))
    byte = LLVM.Int8Type()
    ptr = gep!(B, byte, bitcast!(B, from, LLVM.PointerType(byte, Tracked)), LLVM.Value[LLVM.ConstantInt(offset)])
    ptr = bitcast!(B, addrspacecast!(B, ptr, LLVM.PointerType(byte, Derived)), LLVM.PointerType(val.value_type, Derived))
    return load!(B, val.value_type, ptr)
end

tracked_reference_type()::LLVM.LLVMType = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)

is_tracked_reference(@nospecialize(val::LLVM.Value))::Bool =
    (T = val.value_type; isa(T, LLVM.PointerType) && T.addrspace == Tracked)

# Whether an exit at the throw in `bb` would be one more exit of a loop.
function leaves_loop(t::TryAnalysis, bb::LLVM.BasicBlock)::Bool
    bb in reached_blocks(t, bb) && return true
    bb in t.dead || return false
    seen, todo = Set{LLVM.BasicBlock}((bb,)), LLVM.BasicBlock[bb]
    while !isempty(todo)
        for pred in pop!(todo).predecessors
            (haskey(t.depths, pred) && !(pred in seen)) || continue
            push!(seen, pred)
            if pred in t.dead
                push!(todo, pred)
            elseif pred in reached_blocks(t, pred)
                return true
            end
        end
    end
    return false
end

# The calls that end what `token`, a call of `gc_preserve_begin`, preserves. LLVM can copy the one that
# Julia wrote.
function preserve_ends(token::LLVM.CallInst)::Vector{LLVM.CallInst}
    stops = LLVM.CallInst[]
    for use in token.uses
        user = use.user
        isa(user, LLVM.CallInst) && called_function_name(user) == "llvm.julia.gc_preserve_end" && push!(stops, user)
    end
    return stops
end

# The calls of `gc_preserve_begin` in the `try` of `region` whose objects are preserved at `call`. What
# begins before the `try` ends after the `catch` too. One with several ends counts after them too: the
# reverse pass needs the place where all of them meet, and an exit before it leaves none.
function preserves_at(tree::LLVM.DomTree, region::TryRegion, call::LLVM.CallInst)::Vector{LLVM.CallInst}
    tokens = LLVM.CallInst[]
    mod = call.parent.parent.parent
    haskey(mod.functions, "llvm.julia.gc_preserve_begin") || return tokens
    for use in mod.functions["llvm.julia.gc_preserve_begin"].uses
        token = use.user
        isa(token, LLVM.CallInst) && token.parent.parent == call.parent.parent || continue
        instruction_dominates(tree, token, call) && !instruction_dominates(tree, token, region.enter) || continue
        stops = preserve_ends(token)
        isempty(stops) && continue
        length(stops) == 1 && instruction_dominates(tree, only(stops), call) && continue
        push!(tokens, token)
    end
    return tokens
end

# Whether an exit at `call` would leave between the begin and the end of a `GC.@preserve` that other
# paths end too, or that has several ends, so that `renew_preserves!` cannot help.
splits_preserve(t::TryAnalysis, call::LLVM.CallInst)::Bool =
    !all(PreserveEndsAfter(t.tree, call), preserves_at(t.tree, t.region, call))

struct PreserveEndsAfter
    tree::LLVM.DomTree
    call::LLVM.CallInst
end
function (p::PreserveEndsAfter)(token::LLVM.CallInst)::Bool
    stops = preserve_ends(token)
    return length(stops) == 1 && instruction_dominates(p.tree, p.call, only(stops))
end

# End what is preserved at `call` before it, and begin again right after. An exit between the two
# leaves nothing open, which the reverse pass could not close. An end that other paths reach too keeps
# its begin: only Forward adds an exit there (see `splits_preserve`), and it closes nothing.
function renew_preserves!(call::LLVM.CallInst, region::TryRegion)::Vector{LLVM.CallInst}
    fn = call.parent.parent
    haskey(fn.parent.functions, "llvm.julia.gc_preserve_begin") || return LLVM.CallInst[]
    tree = LLVM.DomTree(fn)
    tokens = filter!(PreserveEndsAfter(tree, call), preserves_at(tree, region, call))
    dispose(tree)
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(call))
    stops = LLVM.CallInst[only(preserve_ends(token)) for token in tokens]
    for stop in stops
        LLVM.API.LLVMInsertIntoBuilder(B, LLVM.API.LLVMInstructionClone(stop))
    end
    fresh = LLVM.CallInst[]
    for (token, stop) in zip(tokens, stops)
        again = LLVM.Instruction(LLVM.API.LLVMInstructionClone(token))
        LLVM.API.LLVMInsertIntoBuilder(B, again)
        LLVM.API.LLVMSetOperand(stop, 0, again)
        push!(fresh, again)
    end
    return fresh
end

# The parts of the arguments of `fn` that it may put into an older object.
function find_kept(known::KnownFunctions, fn::LLVM.Function)::ArgumentParts
    parts, places = Tuple{Int, Int}[], Dict{LLVM.Value, LLVM.Value}()
    for bb in fn.blocks, inst in bb.instructions
        moves_references(inst, known) && push!(parts, (0, ANYWHERE))
        for (val, loaded) in kept_sources(inst, known)
            if isa(val, LLVM.Argument)
                push!(parts, (LLVM.index(val), loaded ? ANYWHERE : ITSELF))
            elseif isa(inst, LLVM.StoreInst) && isa(val, LLVM.CallInst) && !loaded
                # Two places for one new object: each would get a shadow of its own.
                get!(places, val, inst.operands[2]) == inst.operands[2] || push!(parts, (0, ANYWHERE))
            end
        end
    end
    return unique!(parts)
end

# The values that `inst` may put into an object that is older than its function, each with whether it is only a part of the
# value, or what a call returns that got it.
function kept_sources(inst::LLVM.Instruction, known::KnownFunctions)::Vector{Tuple{LLVM.Value, Bool}}
    todo = Tuple{Address, Bool}[]
    if isa(inst, LLVM.StoreInst)
        if may_hold_address(inst.operands[1].value_type)
            is_from_argument(replaced_addresses(inst, known), known) && push!(todo, (Address(inst.operands[1], true), false))
        end
    elseif isa(inst, LLVM.CallInst)
        for (i, inside) in kept_parts(inst, known)
            i == 0 || append!(todo, kept_argument(inst.arguments[i], inside))
        end
    end
    return whole_sources(todo, known)
end

# The parts of its arguments that `call` may put into an older object. A vector that gets longer at its end does so with its
# own memory, and each element keeps its place.
function kept_parts(call::LLVM.CallInst, known::KnownFunctions)::ArgumentParts
    callee = call.called_operand
    (isa(callee, LLVM.Function) && !isempty(callee.blocks) && !only_grows_at_end(callee)) || return Tuple{Int, Int}[]
    return known_parts!(known, (:kept, callee, 0, 0))
end

# Whether one of `addresses` leads to an argument, but for the memory where a function puts its result.
function is_from_argument(addresses::Vector{Address}, known::KnownFunctions)::Bool
    for address in address_sources(addresses, known)
        base = first(get_base_and_offset(address.value))
        isa(base, LLVM.Argument) && !is_result_slot(base) && return true
    end
    return false
end

# Functions of the runtime that move or copy the elements of an array.
const MOVES_ELEMENTS = (
    "jl_array_grow_beg", "jl_array_grow_at", "jl_array_del_beg", "jl_array_del_at", "jl_array_ptr_copy",
    "jl_genericmemory_copyto",
)

# Whether `inst` moves or copies references in an array that is older than its function. Nothing tells afterwards which
# shadow belongs to which of them.
function moves_references(inst::LLVM.Instruction, known::KnownFunctions)::Bool
    isa(inst, LLVM.CallInst) || return false
    isa(inst.called_operand, LLVM.Function) && public_runtime_name(inst.called_operand.name) in MOVES_ELEMENTS || return false
    for arg in inst.arguments
        isa(arg.value_type, LLVM.PointerType) || continue
        if is_tracked_reference(arg)
            found, T, _ = abs_typeof(arg, enzyme_context())
            found && isa(T, DataType) && stored_type(T) !== nothing && !has_references(stored_type(T)) && continue
        end
        is_from_argument(Address[Address(arg, true)], known) && return true
    end
    return false
end

# What an argument `arg` stands for of which a function keeps the part `inside`: itself, or what Julia passes in memory of
# the caller.
function kept_argument(arg::LLVM.Value, inside::Int)::Vector{Tuple{Address, Bool}}
    is_tracked_reference(arg) && return Tuple{Address, Bool}[(Address(arg, true), inside != ITSELF)]
    return Tuple{Address, Bool}[(Address(arg, ANYWHERE, true), false)]
end

# As `address_sources`, but tell the objects themselves from what is only loaded from them.
function whole_sources(todo::Vector{Tuple{Address, Bool}}, known::KnownFunctions)::Vector{Tuple{LLVM.Value, Bool}}
    sources, seen = Tuple{LLVM.Value, Bool}[], Set{Tuple{Address, Bool}}()
    while !isempty(todo)
        step = pop!(todo)
        step in seen && continue
        push!(seen, step)
        address, loaded = step
        val = address.value
        base = first(get_base_and_offset(val))
        from = address_origins(address, known)
        if isempty(from) || address.inside == ITSELF && makes_new_object(val)
            push!(sources, (base, loaded || address.inside != ITSELF))
        end
        for next in from
            # `address_origins` names the whole object where a part of it is loaded, and all that a call has got.
            part = address.inside == ITSELF ? isa(val, LLVM.CallInst) && !is_address_call(val) && !makes_new_object(val) :
                next.value == base && !makes_new_object(base)
            part |= isa(val, LLVM.CallInst) && called_function_name(val) in ARRAY_COPIES
            push!(todo, (next, loaded || part))
        end
    end
    return sources
end

# The arguments of `call` that it may put into an object.
function older_objects(call::LLVM.CallInst, known::KnownFunctions)::OlderObjects
    named, unnamed = LLVM.Value[], moves_references(call, known)
    for (i, inside) in kept_parts(call, known)
        if i == 0 || inside != ITSELF && is_tracked_reference(call.arguments[i])
            unnamed = true
        elseif is_tracked_reference(call.arguments[i])
            call.arguments[i] in named || push!(named, call.arguments[i])
        else
            for (val, loaded) in whole_sources(kept_argument(call.arguments[i], inside), known)
                isa(val, LLVM.Constant) && continue
                if loaded || !is_tracked_reference(val)
                    unnamed = true
                else
                    val in named || push!(named, val)
                end
            end
        end
    end
    return OlderObjects(named, unnamed)
end

# The same for all calls of a `try`, named by values that are available in its `catch`, where `B` adds code.
function older_objects(B::LLVM.IRBuilder, t::TryAnalysis)::OlderObjects
    places, unnamed = ChangedPlace[], false
    for bb in t.region.enter.parent.parent.blocks
        haskey(t.depths, bb) || continue
        for inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            older = older_objects(inst, t.known)
            unnamed |= older.unnamed
            for arg in older.named
                add_objects!(places, t, Address(arg, false), t.region.enter)
            end
        end
    end
    named = LLVM.Value[]
    for place in unique!(places)
        place.type === nothing && !is_unknown(place) ? push!(named, rebuild!(B, t, place.base)) : (unnamed = true)
    end
    # With an abstract element type, unique! can depend on iteration of an arbitrary
    # dictionary's keys. Extending iterate then invalidates the whole compiler.
    return OlderObjects(unique(named), unnamed)
end

# The calls of a `try` that get a handler of their own, and what the reverse pass must check:
# after a call, what that call changed itself, and after any other exception, what the `try` did.
struct ThrowingCalls
    calls::Vector{Pair{LLVM.CallInst, Vector{ChangedPlace}}}
    others::Vector{ChangedPlace}
    # The calls whose exceptions Forward cannot follow.
    lost::Vector{LLVM.CallInst}
    # The calls that change something and then always throw. Forward differentiates one only if the program goes on after it.
    writers::Vector{LLVM.CallInst}
end

# Whether the `try` may put a number that is not a constant in memory that is older than this instruction of it.
function puts_computed_numbers(t::TryAnalysis)::Bool
    for bb in keys(t.depths), inst in bb.instructions
        puts_computed_numbers(inst, t.known) && return true
    end
    return false
end

function throwing_calls(t::TryAnalysis, forward::Bool)::ThrowingCalls
    found = ThrowingCalls(Pair{LLVM.CallInst, Vector{ChangedPlace}}[], ChangedPlace[], LLVM.CallInst[], LLVM.CallInst[])
    # In the order of the function, so that the derivative is the same every time.
    blocks = LLVM.BasicBlock[bb for bb in t.region.enter.parent.parent.blocks if haskey(t.depths, bb)]
    # What each block may change.
    changes = Dict{LLVM.BasicBlock, Vector{ChangedPlace}}()
    replaced, numbers = ChangedPlace[], false
    # The blocks that store a number in a global array, which no place names.
    globals = Set{LLVM.BasicBlock}()
    for bb in blocks, inst in bb.instructions
        stores_in_global(inst, t.known) && push!(globals, bb)
        places = changed_places(t, inst, t.region.enter)
        isempty(places) && continue
        append!(get!(Vector{ChangedPlace}, changes, bb), places)
        # As in `add_lost_references!`, for numbers that one call changes and a reference that another replaces.
        union!(replaced, replaced_in_older_objects(t, inst, t.region.enter))
        numbers = numbers || may_lose_numbers(t, places, t.region.enter) && !isempty(number_addresses(inst, t.known))
    end
    lost = numbers ? replaced : ChangedPlace[]
    # The calls with nothing changed before them: those that change something themselves, and those that do not.
    first_changes, harmless = LLVM.CallInst[], LLVM.CallInst[]
    # Whether an exception can get no handler of its own.
    shared = false
    for bb in blocks
        depth = t.depths[bb]
        before, stored = ChangedPlace[], false
        for from in blocks
            haskey(changes, from) && bb in reached_blocks(t, from) && append!(before, changes[from])
            stored = stored || from in globals && bb in reached_blocks(t, from)
        end
        for inst in bb.instructions
            if isa(inst, LLVM.CallInst)
                is_handler_entry(inst) && (depth += 1)
                depth -= popped_handlers(inst)
                depth <= 0 && break
                if depth == 1 && may_throw(inst)
                    # The return value may be unused in Reverse, but whether the call throws
                    # selects the path. Don't move it past the pop of its handler.
                    forward || push!(inst.function_attributes, StringAttribute("enzyme_split_reverse"))
                    if forward
                        # Next to the program, only the code that always throws is missing.
                        if ends_block(inst)
                            writes = !isempty(changed_places(t, inst, t.region.enter, true)) || stores_in_global(inst, t.known)
                            if !writes && isempty(before) && !stored
                                # The `catch` finds everything as it was.
                            elseif can_install_handler(t, inst)
                                push!(found.calls, inst => ChangedPlace[])
                                writes && push!(found.writers, inst)
                            else
                                push!(found.lost, inst)
                            end
                        end
                    elseif !can_install_handler(t, inst) || leaves_loop(t, bb) || splits_preserve(t, inst)
                        shared = true
                        union!(found.others, before, changed_places(t, inst, t.region.enter, true))
                        isempty(before) || union!(found.others, lost)
                    elseif ends_block(inst) && (stored || shows_numbers(inst, t.known))
                        # Without a handler, its block never reaches a `ret`, and Enzyme does not see these stores.
                        push!(found.calls, inst => changed_places(t, inst, inst, true))
                        shows_numbers(inst, t.known) && push!(found.writers, inst)
                    elseif isempty(before)
                        push!(isempty(changed_places(t, inst, t.region.enter, true)) ? harmless : first_changes, inst)
                    else
                        push!(found.calls, inst => changed_places(t, inst, inst, true))
                    end
                end
            end
            append!(before, changed_places(t, inst, t.region.enter))
            stored = stored || stores_in_global(inst, t.known)
        end
    end
    # What a later call changed does not matter after such an exception, as from a test of the arguments. A handler
    # keeps the two apart, and none is needed if all exceptions without one are alike.
    if !isempty(found.others)
        append!(found.calls, Pair{LLVM.CallInst, Vector{ChangedPlace}}[inst => ChangedPlace[] for inst in harmless])
    end
    if shared || !isempty(harmless) || length(first_changes) > 1
        append!(found.calls, Pair{LLVM.CallInst, Vector{ChangedPlace}}[inst => changed_places(t, inst, inst, true) for inst in first_changes])
    elseif !isempty(first_changes)
        union!(found.others, changed_places(t, only(first_changes), t.region.enter, true))
    end
    return found
end

# The object that `address` is in, as far back as one can tell without looking at other stores.
function owner(address::Address)::Address
    address.inside == ITSELF || return Address(address.value, address.inside, false)
    val = first(get_base_and_offset(address.value))
    while !is_tracked_reference(val)
        if isa(val, LLVM.LoadInst) || isa(val, LLVM.GetElementPtrInst)
            val = first(get_base_and_offset(val.operands[1]))
        elseif isa(val, LLVM.CallInst) && called_function_name(val) == "julia.gc_loaded"
            val = first(get_base_and_offset(val.arguments[1]))
        else
            break
        end
    end
    return Address(val, false)
end

# Where Julia 1.11 and later store the current handler: the address that the `try` of `enter`
# stores its own to.
function handler_address(enter::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    if called_function_name(enter) != "julia.except_enter"
        return handler_store_address(enter.arguments[1])
    end
    for use in enter.uses
        value = use.user
        isa(value, LLVM.ExtractValueInst) || continue
        address = handler_store_address(value)
        address === nothing || return address
    end
    return nothing
end

function handler_store_address(value::LLVM.Value)::Union{Nothing, LLVM.Value}
    for inner in value.uses
        store = inner.user
        isa(store, LLVM.StoreInst) && store.operands[1] == value && return store.operands[2]
    end
    return nothing
end

# Pop one handler, as Julia does after a `try` that threw (`threw`) or did not.
function pop_handler!(B::LLVM.IRBuilder, enter::LLVM.CallInst, threw::Bool)::LLVM.CallInst
    mod = enter.parent.parent.parent
    prefix = haskey(mod.functions, "jl_pop_handler") ? "jl" : "ijl"
    @static if VERSION < v"1.11-"
        name = "$(prefix)_pop_handler"
        args = LLVM.Value[LLVM.ConstantInt(Int32(1))]
    else
        name = threw ? "$(prefix)_pop_handler" : "$(prefix)_pop_handler_noexcept"
        args = LLVM.Value[enter.arguments[1], LLVM.ConstantInt(Int32(1))]
    end
    FT = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[LLVM.value_type(arg) for arg in args])
    pop, _ = get_function!(
        mod, name, FT, LLVM.Attribute[
            StringAttribute("enzyme_inactive"), StringAttribute("enzyme_no_escaping_allocation"),
            EnumAttribute(:nofree),
        ],
    )
    return call!(B, FT, pop, args)
end

# Give the nested handler its own jump buffer, preserving the target's size and
# alignment. Reusing the outer buffer would replace the catch we must resume.
function new_handler_buffer!(B::LLVM.IRBuilder, enter::LLVM.CallInst, head::LLVM.BasicBlock)::Tuple{LLVM.CallInst, LLVM.AllocaInst}
    old = enter.arguments[1]::LLVM.AllocaInst
    setup = handler_setup(old)::LLVM.CallInst
    position!(B, LLVM.at_begin(head.parent.entry))
    buffer = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old))::LLVM.AllocaInst
    LLVM.API.LLVMInsertIntoBuilderWithName(B, buffer, "handler_buffer")
    position!(B, LLVM.at_end(head))
    push = LLVM.Instruction(LLVM.API.LLVMInstructionClone(setup))::LLVM.CallInst
    push.arguments[2] = buffer
    LLVM.API.LLVMInsertIntoBuilder(B, push)
    return push, buffer
end

# Give `call`, which is in the `try` of `region`, a handler of its own that goes on to the
# `catch` of `region`. The reverse pass checks the `places` that `call` itself may have changed.
# `before` is the block after which the `catch` runs for any other exception.
# Returns the entry of that handler and the block that branches to the `catch`.
function add_exception_edge!(
        call::LLVM.CallInst, region::TryRegion, places::Vector{ChangedPlace}, computed::Bool, older::OlderObjects,
    )::Tuple{LLVM.CallInst, LLVM.BasicBlock}
    enter = region.enter
    fn = call.parent.parent
    head = call.parent
    loc = call.debug_location
    address = VERSION >= v"1.11-" ? handler_address(enter)::LLVM.Value : nothing
    # LLVM has nothing after a call that never returns, but Enzyme adds its errors in the middle of a
    # block. What follows there must leave the handler too, as `handler_depths` counts along it.
    goes_on = !isa(LLVM.Instruction(LLVM.API.LLVMGetNextInstruction(call)), LLVM.UnreachableInst)
    fresh = renew_preserves!(call, region)
    calls = LLVM.split_block!(isempty(fresh) ? call : first(fresh), "calls")
    lands = LLVM.BasicBlock(fn, "lands")
    B = LLVM.IRBuilder()

    LLVM.API.LLVMInstructionEraseFromParent(head.terminator)
    own = LLVM.Instruction(LLVM.API.LLVMInstructionClone(enter))::LLVM.CallInst
    setup = enter
    if called_function_name(enter) != "julia.except_enter"
        setup, handler = new_handler_buffer!(B, enter, head)
        own.arguments[1] = handler
    end
    position!(B, LLVM.at_end(head))
    LLVM.API.LLVMInsertIntoBuilderWithName(B, own, "own_handler")
    own.debug_location = loc
    status = own
    if !isa(own.value_type, LLVM.IntegerType)
        status = extract_value!(B, own, 0)
        handler = extract_value!(B, own, 1)
    end
    br!(B, icmp!(B, LLVM.IntPredicate.EQ, status, LLVM.null(status.value_type)), calls, lands)

    if address !== nothing
        position!(B, LLVM.before(call))
        store!(B, handler, address)
    end
    if goes_on
        position!(B, LLVM.after(call))
        pop_handler!(B, setup, false).debug_location = loc
    end

    position!(B, LLVM.at_end(lands))
    pop_handler!(B, setup, true).debug_location = loc
    mark_lost_updates!(B, places, computed, false, older)
    br!(B, region.handler)
    add_incoming_like!(region.handler, enter.parent, lands)
    return own, lands
end

# Let the PHIs of `bb` take from `added` what they take from `pred`.
function add_incoming_like!(bb::LLVM.BasicBlock, pred::LLVM.BasicBlock, added::LLVM.BasicBlock)::Nothing
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) || break
        for (value, from) in collect(inst.incoming)
            from == pred || continue
            push!(inst.incoming, (value, added))
            break
        end
    end
    return nothing
end

# Whether the operand `i` of `user` runs where only the `try` of `region` leads to, or in the block
# that enters it.
function is_before_catch(tree::LLVM.DomTree, region::TryRegion, user::LLVM.Instruction, i::Int)::Bool
    bb = operand_use_block(user, i)
    (bb == region.enter.parent || bb == region.body) && return true
    return instruction_dominates(tree, first(region.body.instructions), bb.terminator)
end

# After the `catch`, a program may ask whether the `try` threw, as a `finally` does. LLVM answers that
# with the result of `region.enter`: its first return means no. But the `catch` now also follows the
# blocks in `lands`, which run after that first return. Give the result, and what the entering block
# computes from it, the values there that a throw gives them.
function update_entry_result!(region::TryRegion, lands::Vector{Tuple{LLVM.CallInst, LLVM.BasicBlock}})::Nothing
    isempty(lands) && return nothing
    enter = region.enter
    results = LLVM.Instruction[]
    for inst in enter.parent.instructions
        inst.value_type == LLVM.VoidType() && continue
        inst == enter || any(in(results), inst.operands) || continue
        push!(results, inst)
    end
    fn = enter.parent.parent
    tree = LLVM.DomTree(fn)
    later = Tuple{LLVM.Instruction, LLVM.Instruction, Int}[]
    for result in results, user in unique(LLVM.Instruction[u.user for u in result.uses]), (i, op) in enumerate(user.operands)
        op == result && !is_before_catch(tree, region, user, i) && push!(later, (result, user, i))
    end
    dispose(tree)
    isempty(later) && return nothing

    B = LLVM.IRBuilder()
    slots = Dict{LLVM.Instruction, LLVM.Value}()
    for (result, _, _) in later
        haskey(slots, result) && continue
        position!(B, LLVM.at_begin(fn.entry))
        slots[result] = alloca!(B, result.value_type, "entered")
        position!(B, LLVM.after(result))
        store!(B, result, slots[result])
    end
    for (own, bb) in lands
        position!(B, LLVM.before(bb.terminator))
        thrown = Dict{LLVM.Value, LLVM.Value}(enter => own)
        for result in results
            if result != enter
                again = LLVM.Instruction(LLVM.API.LLVMInstructionClone(result))
                LLVM.API.LLVMInsertIntoBuilder(B, again)
                for (i, op) in enumerate(result.operands)
                    haskey(thrown, op) && LLVM.API.LLVMSetOperand(again, i - 1, thrown[op])
                end
                thrown[result] = again
            end
            haskey(slots, result) && store!(B, thrown[result], slots[result])
        end
    end
    for (result, user, i) in later
        position!(B, LLVM.before(isa(user, LLVM.PHIInst) ? operand_use_block(user, i).terminator : user))
        LLVM.API.LLVMSetOperand(user, i - 1, load!(B, result.value_type, slots[result]))
    end
    dispose(B)
    # Turn the slots into PHIs.
    run!(PromotePass(), fn)
    return nothing
end

## The check of what the reverse pass cannot undo

is_unknown(place::ChangedPlace)::Bool = place.type == LLVM.VoidType()

# A call of this function asks the reverse pass to raise if the shadow of its argument is not zero: that
# of the float at an address, with a zero as a second argument, or that of an object. After an object there are three flags:
# whether to raise also if it may have lost a reference, whether what is new in it can be more than constants, and whether
# it may refer now to an older object that is not named. After these, the older objects that it may refer to now. With a
# constant alone, always raise, and without an argument too, but already in the forward pass.
const LOST_UPDATE_CHECK = "julia.enzyme.lost_update_check"

# With `inside`, only the reverse pass raises, since the handler of the `try` would take an error from here. `computed` is whether what is new in the
# `places` can be more than constants.
function mark_lost_updates!(
        B::LLVM.IRBuilder, places::Vector{ChangedPlace}, computed::Bool, inside::Bool = false, older::OlderObjects = OlderObjects(),
    )::Nothing
    isempty(places) && return nothing
    # Variadic, so that it takes a pointer of any type.
    check, FT = get_function!(
        B.insert_block.parent.parent, LOST_UPDATE_CHECK, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[]; vararg = true),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), only_inaccessible_memory()],
    )
    if any(is_unknown, places)
        call!(B, FT, check, inside ? LLVM.Value[unknown_place().base] : LLVM.Value[])
        return nothing
    end
    for place in places
        if place.type !== nothing && place.type != tracked_reference_type()
            call!(B, FT, check, LLVM.Value[variable_address!(B, place), LLVM.null(place.type)])
            continue
        end
        object = place.type === nothing ? place.base : object_now!(B, place)
        bool, replaced = LLVM.Int1Type(), place.type === nothing && place.offset == OR_REPLACED
        arguments = LLVM.Value[object]
        for flag in (replaced, computed, older.unnamed)
            push!(arguments, LLVM.ConstantInt(bool, flag ? 1 : 0))
        end
        for other in older.named
            other == object || push!(arguments, other)
        end
        call!(B, FT, check, arguments)
    end
    return nothing
end

function variable_address!(B::LLVM.IRBuilder, place::ChangedPlace)::LLVM.Value
    space = place.base.value_type.addrspace
    byte = LLVM.Int8Type()
    ptr = bitcast!(B, place.base, LLVM.PointerType(byte, space))
    ptr = gep!(B, byte, ptr, LLVM.Value[LLVM.ConstantInt(place.offset)])
    return bitcast!(B, ptr, LLVM.PointerType(place.type, space))
end

# The object that the variable `place` holds now. The `catch` of Julia 1.13 clears its variables later.
function object_now!(B::LLVM.IRBuilder, place::ChangedPlace)::LLVM.Value
    object = load!(B, place.type, variable_address!(B, place))
    # As Julia does: a slot has not kept its value from before the `try`.
    object.volatile = true
    return object
end

# Check the `places` where an exception reaches the `catch` that no handler of `add_exception_edge!` took. Returns the
# branches to these checks, whose condition `follow_other_exceptions!` sets.
function mark_other_exceptions!(t::TryAnalysis, places::Vector{ChangedPlace})::Vector{LLVM.BrInst}
    branches = LLVM.BrInst[]
    isempty(places) && return branches
    computed = puts_computed_numbers(t)
    handler = t.region.handler
    first_inst, left = first_non_phi(handler), after_pop(handler)
    if left === nothing || any(is_unknown, places)
        places = ChangedPlace[unknown_place()]
    end
    # The variables first: Julia 1.10 reads them before it leaves the handler, and the reverse pass has to check them
    # after it has undone that. Of the objects, the shadows are noted, which allocates. Only where the handler is gone
    # does Julia know again which objects are in use.
    T = tracked_reference_type()
    variables, objects = ChangedPlace[], ChangedPlace[]
    for p in places
        push!((is_unknown(p) ? left !== nothing : p.type === nothing) ? objects : variables, p)
    end
    B = LLVM.IRBuilder()
    after = left === nothing ? nothing : LLVM.split_block!(left, "caught")
    # The objects that variables hold.
    found = ChangedPlace[]
    if !isempty(variables)
        rest = LLVM.split_block!(first_inst, "leaves")
        checks = LLVM.BasicBlock(handler.parent, "checks")
        push!(branches, branch_to!(B, handler, checks, rest))
        position!(B, LLVM.at_end(checks))
        held = LLVM.Value[]
        for p in variables
            place = is_unknown(p) ? p : ChangedPlace(rebuild!(B, t, p.base), p.offset, p.type)
            p.type == T ? push!(held, object_now!(B, place)) : mark_lost_updates!(B, ChangedPlace[place], computed, true)
        end
        br!(B, rest)
        position!(B, LLVM.before(first(rest.instructions)))
        for object in held
            now = phi!(B, T)
            append!(now.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(object, checks), (LLVM.null(T), handler)])
            push!(found, ChangedPlace(now, 0, nothing))
        end
    end
    if !isempty(objects) || !isempty(found)
        leaves = (after::LLVM.BasicBlock).predecessors
        notes = LLVM.BasicBlock(handler.parent, "notes")
        push!(branches, branch_to!(B, only(leaves), notes, after))
        position!(B, LLVM.at_end(notes))
        append!(found, ChangedPlace[is_unknown(p) ? p : ChangedPlace(rebuild!(B, t, p.base), p.offset, p.type) for p in objects])
        mark_lost_updates!(B, found, computed, false, older_objects(B, t))
        br!(B, after)
    end
    dispose(B)
    return branches
end

# Let `from`, which goes on in `rest`, branch to `checks` or `rest`.
function branch_to!(B::LLVM.IRBuilder, from::LLVM.BasicBlock, checks::LLVM.BasicBlock, rest::LLVM.BasicBlock)::LLVM.BrInst
    LLVM.API.LLVMInstructionEraseFromParent(from.terminator)
    position!(B, LLVM.at_end(from))
    return br!(B, LLVM.ConstantInt(LLVM.Int1Type(), 1), checks, rest)
end

# The instruction after the one that leaves the handler in the `catch` that begins with `handler`.
function after_pop(handler::LLVM.BasicBlock)::Union{Nothing, LLVM.Instruction}
    block = handler
    while true
        popped = false
        for inst in block.instructions
            popped && return inst
            popped = isa(inst, LLVM.CallInst) && popped_handlers(inst) > 0
        end
        # Behind the checks for another entry of the same `try`, as in an unrolled loop.
        successors = block.terminator.successors
        length(successors) == 2 || return nothing
        checks, rest = successors
        next = checks.terminator.successors
        (length(next) == 1 && first(next) == rest) || return nothing
        block = rest
    end
    return
end

# Let `branches` lead to the checks only after an exception that comes from the entry of `region`: not one that a
# handler of `add_exception_edge!` took, nor one from another entry of the same `try`.
function follow_other_exceptions!(region::TryRegion, branches::Vector{LLVM.BrInst})::Nothing
    isempty(branches) && return nothing
    predecessors = region.handler.predecessors
    length(predecessors) == 1 && return nothing
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(first(region.handler.instructions)))
    int = LLVM.Int1Type()
    others = phi!(B, int, "others")
    for pred in predecessors
        push!(others.incoming, (LLVM.ConstantInt(int, pred == region.enter.parent ? 1 : 0), pred))
    end
    for branch in branches
        LLVM.API.LLVMSetCondition(branch, others)
    end
    dispose(B)
    return nothing
end

phi_builder(phi::LLVM.PHIInst)::LLVM.IRBuilder = (B = LLVM.IRBuilder(); position!(B, LLVM.before(phi)); B)

# Whether `orig`, a call of `LOST_UPDATE_CHECK`, names an object, and whether to raise too if that may have lost a
# reference.
names_object(orig::LLVM.CallInst)::Bool = length(orig.arguments) >= 4
may_have_replaced(orig::LLVM.CallInst)::Bool = convert(Bool, orig.arguments[2]::LLVM.ConstantInt)

# Where the exception reaches the `catch`, note which shadows with numbers the shadow of the object that `orig` names
# leads to. The program may replace the references to them before the reverse pass comes back here. Also give the
# shadow the shape that the object has now (`match_shape!`).
function note_lost_shadows!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    names_object(orig) || return nothing
    ptr = orig.arguments[1]
    is_constant_value(gutils, ptr) && return nothing
    T = tracked_reference_type()
    note, FT = get_function!(
        B.insert_block.parent.parent, LOST_SHADOWS, LLVM.FunctionType(T, [T, T, T, LLVM.Int64Type()]),
        LLVM.Attribute[EnumAttribute(:nofree), StringAttribute("enzyme_inactive")],
    )
    none, runtime = unsafe_to_llvm(B, nothing), get_runtime_activity(gutils)
    noted, flags = none, runtime ? NOTE_RUNTIME : 0
    convert(Bool, orig.arguments[3]::LLVM.ConstantInt) && (flags |= NOTE_COMPUTED)
    convert(Bool, orig.arguments[4]::LLVM.ConstantInt) && (flags |= NOTE_UNNAMED)
    # The object itself last: its shadow may get those of the others.
    objects = LLVM.Value[orig.arguments[i] for i in 5:length(orig.arguments) if !is_constant_value(gutils, orig.arguments[i])]
    push!(objects, ptr)
    width = get_width(gutils)
    for object in objects
        data, shadows = new_from_original(gutils, object), invert_pointer(gutils, object, B)
        for i in 1:width
            shadow = width == 1 ? shadows : extract_value!(B, shadows, i - 1)
            # With runtime activity, the shadow of constant data is the data itself, also inside an object.
            skipped = icmp!(B, LLVM.IntPredicate.EQ, shadow, runtime ? data : LLVM.null(shadow.value_type))
            x, own = select!(B, skipped, none, bitcast!(B, shadow, T)), select!(B, skipped, none, bitcast!(B, data, T))
            all_flags = LLVM.ConstantInt(flags | (object == ptr ? 0 : NOTE_OLDER) | Int(i) * NOTE_LANE)
            noted = call!(B, FT, note, LLVM.Value[x, own, noted, all_flags])
        end
    end
    return noted
end

# If `orig` does not name what the `try` changed, always raise, and do so where the exception reaches the `catch`. The
# shadow of what changed may no longer fit it, and the code after the `catch` could write behind its end. If the handler of
# the `try` takes this error, the `catch` of the program has begun once more before the check there raises it again.
function raise_unknown_update!(B::LLVM.IRBuilder, orig::LLVM.CallInst)::Nothing
    isempty(orig.arguments) && call_lost_update_check!(B, raise_unknown_change, LLVM.ConstantInt(LLVM.Int1Type(), 1))
    return nothing
end

# In the reverse pass, raise if what comes later in the program depends on the memory that `orig`,
# a call of `LOST_UPDATE_CHECK`, names. For an object, `noted` is what `note_lost_shadows!` returned.
function check_lost_update!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, @nospecialize(noted::Union{Nothing, LLVM.Value}))::Nothing
    # `raise_unknown_update!` has raised in the forward pass.
    isempty(orig.arguments) && return nothing
    ptr = orig.arguments[1]
    if isa(ptr, LLVM.ConstantInt)
        call_lost_update_check!(B, raise_lost_update, ptr)
        return nothing
    end
    is_constant_value(gutils, ptr) && return nothing
    if names_object(orig)
        call_lost_update_check!(B, raise_lost_update, noted::LLVM.Value, may_have_replaced(orig))
        return nothing
    end
    shadows = lookup_value(gutils, invert_pointer(gutils, ptr, B), B)
    type = orig.arguments[2].value_type
    width = get_width(gutils)
    for i in 1:width
        shadow = width == 1 ? shadows : extract_value!(B, shadows, i - 1)
        value = load!(B, type, shadow)
        call_lost_update_check!(B, raise_lost_update, fcmp!(B, LLVM.RealPredicate.UNE, value, LLVM.null(type)))
    end
    return nothing
end

# Call `raise` if `given` is a set flag, or if it is what `note_lost_shadows!` noted and a derivative depends on that,
# with `replaced` also if the object may have lost a reference. The branch is in a function of its own, as the
# reverse pass goes on in the block of `B`.
function call_lost_update_check!(B::LLVM.IRBuilder, @nospecialize(raise), given::LLVM.Value, replaced::Bool = false)::Nothing
    mod = B.insert_block.parent.parent
    # Typed: joining strings of an unknown type calls methods that any package can extend, see `TrySlots`.
    raiser = String(invoke(nameof, Tuple{Function}, raise)::Symbol)
    T = given.value_type
    name = string("enzymejl_", raiser, isa(T, LLVM.PointerType) ? "_object" : "", replaced ? "_replaced" : "")
    FT = LLVM.FunctionType(LLVM.VoidType(), [T])
    if !haskey(mod.functions, name)
        fn = LLVM.Function(mod, name, FT)
        fn.linkage = LLVM.Linkage.Internal
        push!(fn.function_attributes, StringAttribute(HELPER))
        push!(fn.function_attributes, EnumAttribute(:noinline))
        push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
        inner = LLVM.IRBuilder()
        entry, raises, done = LLVM.BasicBlock(fn, "entry"), LLVM.BasicBlock(fn, "raises"), LLVM.BasicBlock(fn, "done")
        position!(inner, LLVM.at_end(entry))
        reinsert_gcmarker!(fn, inner)
        flag = first(fn.parameters)
        if isa(T, LLVM.PointerType)
            search, search_ty = get_function!(
                mod, LOST_DERIVATIVE, LLVM.FunctionType(LLVM.Int64Type(), [T]),
                LLVM.Attribute[
                    EnumAttribute(:nofree), StringAttribute("enzyme_inactive"),
                    StringAttribute("enzyme_no_escaping_allocation"),
                ],
            )
            found = call!(inner, search_ty, search, LLVM.Value[flag])
            int = LLVM.Int64Type()
            flag = replaced ? icmp!(inner, LLVM.IntPredicate.NE, found, LLVM.ConstantInt(int, 0)) :
                icmp!(inner, LLVM.IntPredicate.EQ, found, LLVM.ConstantInt(int, 1))
        end
        br!(inner, flag, raises, done)
        position!(inner, LLVM.at_end(raises))
        emit_apply_generic!(inner, LLVM.Value[unsafe_to_llvm(inner, raise)])
        unreachable!(inner)
        position!(inner, LLVM.at_end(done))
        ret!(inner)
        dispose(inner)
    end
    call!(B, FT, mod.functions[name], LLVM.Value[given])
    return nothing
end

raise_lost_update()::Union{} = throw(EnzymeCaughtExceptionError())
raise_lost_forward()::Union{} = throw(EnzymeCaughtExceptionError(true))

# The same where the exception reaches the `catch`. If that is an error of Enzyme, it says more about the program.
function raise_unknown_change()::Union{}
    caught = exception_stack(current_task())
    !isempty(caught) && is_enzyme_error(first(caught)) && raise_swallowed_error(first(caught))
    return raise_lost_update()
end

# In a derivative of a derivative, the shadow `x` that a call `orig` of `LOST_SHADOWS` changes can have a shadow, too.
# Give that one the same shape. The inner reverse pass undoes both changes. The outer one would need them again: with
# `reverse`, the inner one raises instead if there is a change (`lost_derivative`). An error raised here could end in the
# `catch` of the program.
function match_tangents!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, reverse::Bool)::Nothing
    x = orig.arguments[1]
    noted = new_from_original(gutils, orig)
    position!(B, LLVM.after(noted))
    if is_constant_value(gutils, x)
        # Nothing in the code tells that this shadow can lead to an older one, which can have a derivative.
        none, flags = unsafe_to_llvm(B, nothing), unsafe_to_llvm(B, Val(NOTE_LINKS))
        emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, match_tangent!), none, none, noted, flags])
        return nothing
    end
    own, tangents = new_from_original(gutils, x), invert_pointer(gutils, x, B)
    width = get_width(gutils)
    for i in 1:width
        tangent = width == 1 ? tangents : extract_value!(B, tangents, i - 1)
        flags = convert(Int, orig.arguments[4]::LLVM.ConstantInt) + Int(i) * NOTE_TANGENT_LANE
        reverse && (flags |= NOTE_REVERSE)
        emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, match_tangent!), tangent, own, noted, unsafe_to_llvm(B, Val(flags))])
    end
    return nothing
end

function match_tangent!(@nospecialize(tangent), @nospecialize(x), @nospecialize(noted), ::Val{flags})::Nothing where {flags}
    (tangent === x && flags & NOTE_LINKS == 0) || lost_shadows(tangent, x, noted, flags)
    return nothing
end

const LOST_SHADOWS = "enzyme_lost_shadows"
const LOST_DERIVATIVE = "enzyme_lost_derivative"

# The shadows that a `try` lost.
mutable struct LostShadows
    # The objects and arrays that hold numbers themselves.
    const holders::Vector{Any}
    # Whether a reference to numbers may be missing, by the type of the object.
    may_lose::Bool
    # Which of the `NOTE_` flags are set.
    const flags::Int
    # What `match_shape!` changed in the shadows.
    const changes::Vector{ShapeChange}
    # Older objects that a changed one may refer to now, and their shadows, with the lane of a batch.
    const older::Vector{Tuple{Int, Any, Any}}
    # Whether a changed object may refer to an older one that the derivative could not name.
    unnamed::Bool
    # Whether an outer reverse pass differentiates this one, and whether an outer derivative takes a shadow for a constant,
    # which is wrong if that got the shadow of an older object.
    nested::Bool
    nested_links::Bool
    linked::Bool
end
LostShadows(flags::Int)::LostShadows = LostShadows(Any[], false, flags, ShapeChange[], Tuple{Int, Any, Any}[], false, false, false, false)

# With runtime activity, the shadow of constant data is the data itself.
const NOTE_RUNTIME = 1
# Data that got longer or was replaced can hold more there than constants.
const NOTE_COMPUTED = 2
# A changed object may refer to an older one that the derivative could not name.
const NOTE_UNNAMED = 4
# This object did not change, but a changed one may refer to it now.
const NOTE_OLDER = 8
# This is the shadow of a shadow, for an outer reverse pass.
const NOTE_REVERSE = 16
const NOTE_LINKS = 32
# The rest of the flags counts the lanes, also those of an outer derivative.
const NOTE_LANE = 1 << 8
const NOTE_TANGENT_LANE = 1 << 24

# Add what the shadow `x` of `data` leads to now to `noted`, or to a new note. With `nothing` for `data`, the shape of `x`
# stays as it is. The derivative calls this by name.
function lost_shadows(@nospecialize(x), @nospecialize(data), @nospecialize(noted), flags::Int = 0)::LostShadows
    lost = isa(noted, LostShadows) ? noted : LostShadows(flags)
    try
        note_shadows!(lost, x, data, flags)
    catch
        # In a derivative, a `catch` of the program can take this error. The reverse pass raises one instead.
        flags == 0 && rethrow()
        lost.unnamed = true
    end
    return lost
end

function note_shadows!(lost::LostShadows, @nospecialize(x), @nospecialize(data), flags::Int)::Nothing
    lost.nested_links |= flags & NOTE_LINKS != 0
    x === nothing && return nothing
    lost.unnamed |= flags & NOTE_UNNAMED != 0
    lost.nested |= flags & NOTE_REVERSE != 0
    if flags & NOTE_OLDER != 0
        data === nothing || push!(lost.older, (flags ÷ NOTE_LANE, data, x))
        return nothing
    end
    lost.may_lose |= may_lose_reference(typeof(x), 0)
    todo = Any[]
    add_pair!(todo, flags & NOTE_RUNTIME == 0 ? nothing : data, x)
    add_holders!(lost, todo)
    data === nothing || add_holders!(lost, match_shape!(lost, x, data, flags))
    return nothing
end

# Add the objects and arrays that hold numbers and that the shadows in `todo` lead to. Behind each shadow there is what
# it is the shadow of, or `nothing`.
function add_holders!(lost::LostShadows, todo::Vector{Any})::Nothing
    seen = Base.IdSet{Any}()
    # The objects themselves, and never copies of them: the reverse pass changes them later.
    while !isempty(todo)
        object, own = pop!(todo), pop!(todo)
        T = typeof(object)
        T <: Union{Type, Module, Symbol, String, Task, Core.MethodInstance} && continue
        if T === ShadowSlot
            push!(lost.holders, object)
            continue
        end
        if ismutabletype(T)
            object in seen && continue
            push!(seen, object)
        end
        E = stored_type(T)
        if E === nothing
            (T <: DenseArray || has_own_number(T)) && push!(lost.holders, object)
            T <: DenseArray || add_fields!(todo, object, own)
        elseif T <: Array && VERSION >= v"1.11-"
            # All of its memory, which other arrays may share.
            push!(todo, isa(own, T) ? array_memory(own) : nothing, array_memory(object))
        else
            has_own_number(E) && push!(lost.holders, object)
            has_references(E) && add_elements!(todo, object, own, E)
        end
    end
    return nothing
end

# Whether a value of the type `T` itself has a float or a `Ptr` to one in it, not behind a reference.
function has_own_number(@nospecialize(T))::Bool
    isa(T, Union) && return has_own_number(T.a) || has_own_number(T.b)
    isa(T, DataType) && isconcretetype(T) || return false
    T <: AbstractFloat && return true
    # Nothing knows how much memory there is behind it.
    T <: Ptr && return has_own_number(T.parameters[1])
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        Base.allocatedinline(F) && has_own_number(F) && return true
    end
    return false
end

has_references(@nospecialize(T))::Bool =
    !Base.allocatedinline(T) || isa(T, DataType) && !Base.datatype_pointerfree(T)

array_memory(@nospecialize(array)) = getfield(getfield(array, :ref), :mem)

function add_fields!(todo::Vector{Any}, @nospecialize(object), @nospecialize(own))::Nothing
    T = typeof(object)
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        has_references(F) && is_field_defined(object, i) || continue
        data = isa(own, T) && is_field_defined(own, i) ? read_field(own, i) : nothing
        x = read_field(object, i)
        add_shadow!(todo, x, data, F)
        Base.allocatedinline(F) || !ismutabletype(T) || add_slot!(todo, object, i, x)
    end
    return nothing
end

function add_elements!(todo::Vector{Any}, @nospecialize(array), @nospecialize(own), @nospecialize(E))::Nothing
    is_plain_array(array) || return nothing
    for i in 1:(length(array)::Int)
        isassigned(array, i)::Bool || continue
        data = isa(own, typeof(array)) && isassigned(own, i)::Bool ? own[i] : nothing
        x = array[i]
        add_shadow!(todo, x, data, E)
        Base.allocatedinline(E) || add_slot!(todo, array, i, x)
    end
    return nothing
end

# Add the shadow `x` of `data`, both from a field or an element of the type `F`.
function add_shadow!(todo::Vector{Any}, @nospecialize(x), @nospecialize(data), @nospecialize(F))::Nothing
    Base.allocatedinline(F) && return add_fields!(todo, x, data)
    # Constant data. Not one that is only equal, as the shadow of a boxed number can be to that number.
    ismutable(x) && x === data && return nothing
    add_pair!(todo, data, x)
    return nothing
end

# Not one whose elements only an atomic operation reads.
@static if VERSION >= v"1.11-"
    is_plain_array(@nospecialize(x))::Bool = isa(x, Memory)
else
    is_plain_array(@nospecialize(x))::Bool = isa(x, Array)
end

is_field_defined(@nospecialize(x), i::Int)::Bool =
    Base.isfieldatomic(typeof(x), i) ? isdefined(x, i, :monotonic) : isdefined(x, i)
read_field(@nospecialize(x), i::Int) = Base.isfieldatomic(typeof(x), i) ? getfield(x, i, :monotonic) : getfield(x, i)

# 1 if one of the shadows in `noted` holds a derivative, 2 if a reference to one may be missing, or 0. If none holds
# one, the shadows get back the shape they had before the exception. The derivative calls this by name.
function lost_derivative(@nospecialize(noted))::Int
    lost = noted::LostShadows
    (lost.unnamed || lost.nested && !isempty(lost.changes) || lost.nested_links && lost.linked) && return 1
    move_back!(lost.changes)
    lost.flags & NOTE_COMPUTED == 0 && drop_new_elements!(lost.changes)
    for holder in lost.holders
        is_nonzero(holder)::Bool && return 1
    end
    undo_shape!(lost.changes)
    return lost.may_lose ? 2 : 0
end

# Whether a float in `x` itself, not behind a reference, is not zero.
is_nonzero(x::AbstractFloat)::Bool = !iszero(x)
is_nonzero(x::Ptr)::Bool = x != C_NULL && has_own_number(typeof(x))
is_nonzero(x::ShadowSlot)::Bool = has_part(x.object, x.place) && is_nonzero(read_part(x.object, x.place))
function is_nonzero(@nospecialize(x))::Bool
    T = typeof(x)
    stored_type(T) === nothing || return !is_plain_array(x) || has_nonzero(x)::Bool
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        Base.allocatedinline(F) && has_own_number(F) && is_field_defined(x, i) && is_nonzero(read_field(x, i))::Bool && return true
    end
    return false
end
is_nonzero(x::DenseArray)::Bool = has_nonzero(x)
@static if VERSION < v"1.11-"
    is_nonzero(x::Array)::Bool = has_nonzero(x)
end

function has_nonzero(x::DenseArray)::Bool
    for i in eachindex(x)
        isassigned(x, i) && is_nonzero(x[i]) && return true
    end
    return false
end

## Both passes together

"""
    exception_edges!(mod::LLVM.Module, forward::Bool, called_in_try::Bool)::Nothing

Give the calls of each `try` in `mod` that may throw a handler of their own, which branches to the
`catch`. In Reverse, the reverse pass then undoes what the `try` did before the exception.
In Forward, Enzyme then differentiates the code that always ends in a throw, with `called_in_try` also
in the functions that no `try` in `mod` calls.
"""
function exception_edges!(mod::LLVM.Module, forward::Bool, called_in_try::Bool)::Nothing
    enters = handler_entries(mod)
    (isempty(enters) && !called_in_try) && return nothing
    known = KnownFunctions(mod)
    regions = TryRegion[]
    for enter in enters
        region = try_region(enter)
        region === nothing || push!(regions, region)
    end
    # From the inside out: an exception that an inner `catch` throws again takes what the inner `try`
    # did to the outer `catch`.
    regions = inner_first!(join_entries!(regions))
    forward && (regions = split_shared_ends!(regions))
    exposed, seen = Set{LLVM.Function}(), Set{LLVM.Function}()
    for region in regions
        # The one before has changed the code.
        empty!(known.stored)
        t = TryAnalysis(region, known, regions)
        found = throwing_calls(t, forward)
        others = mark_other_exceptions!(t, found.others)
        dispose(t.tree)
        # Before the calls get blocks of their own, which `t` does not know.
        expose_writes_before_throws!(exposed, t, seen, forward)
        lands = Tuple{LLVM.CallInst, LLVM.BasicBlock}[]
        for (call, places) in found.calls
            call in found.writers && go_on_to_catch!(call, region)
            push!(lands, add_exception_edge!(call, region, places, puts_computed_numbers(call, known), older_objects(call, known)))
        end
        follow_other_exceptions!(region, others)
        update_entry_result!(region, lands)
        for call in found.lost
            B = LLVM.IRBuilder()
            position!(B, LLVM.before(call))
            call_lost_update_check!(B, raise_lost_forward, LLVM.ConstantInt(LLVM.Int1Type(), 1))
            dispose(B)
        end
    end
    if called_in_try
        empty!(known.stored)
        expose_writes_before_throws!(exposed, mod, known, seen)
    end
    # Last, since a `try` further out asks which calls never return. What the `exposed` functions write before they throw
    # now matters to all that call them.
    isempty(exposed) || forget_writes_before_throws!(collect(LLVM.Function, exposed), exposed)
    return nothing
end

# Let the block of `call`, which always throws, go on to the `catch` of `region`. It never does, but Enzyme leaves out the
# derivative of a block that ends there.
function go_on_to_catch!(call::LLVM.CallInst, region::TryRegion)::Nothing
    bb = call.parent
    stop = bb.terminator
    isa(stop, LLVM.UnreachableInst) || return nothing
    # Julia puts a trap after a call that it cannot name. LLVM would take the new branch away again.
    for inst in collect(LLVM.Instruction, bb.instructions)
        called_function_name(inst) == "llvm.trap" && LLVM.erase!(inst)
    end
    add_incoming_like!(region.handler, region.enter.parent, bb)
    B = LLVM.IRBuilder()
    position!(B, LLVM.before(stop))
    br!(B, region.handler)
    dispose(B)
    LLVM.API.LLVMInstructionEraseFromParent(stop)
    return nothing
end

# Find out which of `regions` are inside which, and return each before those around it.
function inner_first!(regions::Vector{TryRegion})::Vector{TryRegion}
    for region in regions
        depths = handler_depths(region)
        for other in regions
            other !== region && other.enter.parent.parent == region.enter.parent.parent && is_inside(depths, other.enter) || continue
            push!(region.inside, other)
            push!(other.around, region)
        end
    end
    return sort(regions; by = nesting_depth, rev = true)
end

nesting_depth(region::TryRegion)::Int = length(region.around)

# Whether nothing of the program runs after `inst`, a call that always throws. LLVM can remove what follows such a call
# without marking the function.
function ends_block(inst::LLVM.Instruction)::Bool
    isa(inst, LLVM.CallInst) || return false
    never_returns(inst) && return true
    (may_throw(inst) && isa(inst.parent.terminator, LLVM.UnreachableInst)) || return false
    next = LLVM.next(inst)
    while next !== nothing
        isa(next, LLVM.CallInst) && may_throw(next) && return false
        next = LLVM.next(next)
    end
    return true
end

# LLVM lets several `try`s end in one block if they end in the same call that never returns, as the copies of an unrolled
# loop do. The exceptions of such a call have several `catch`es. Give each its own block again, and return the new regions.
function split_shared_ends!(regions::Vector{TryRegion})::Vector{TryRegion}
    shared = Set{LLVM.BasicBlock}()
    for region in regions
        for bb in without_handler(region, handler_depths(region), regions)
            isa(bb.terminator, LLVM.UnreachableInst) && any(ends_block, bb.instructions) && push!(shared, bb)
        end
    end
    isempty(shared) && return regions
    enters = LLVM.CallInst[region.enter for region in regions]
    for fn in unique(LLVM.Function[enter.parent.parent for enter in enters]), bb in collect(fn.blocks)
        bb in shared && tail_duplicate_block!(bb)
    end
    # A `try` can begin with such a block.
    return inner_first!(TryRegion[try_region(enter)::TryRegion for enter in enters])
end

# In the functions that a `try` calls, except those in `seen`, give code that throws a path to a `ret`: Enzyme leaves out
# the derivative of a block that never reaches one. That matters for what the function has written to its arguments, and
# for what the `try` did before the call. Whether the code always throws may only show later, as for `k > 1` once LLVM has
# put in a constant for `k`. Adds the functions that write to their arguments to `exposed`.
#
# Reverse needs this only for numbers that end up in constant memory, so that the checks for such stores see them. It asks
# for other changes in the `catch` (`mark_lost_updates!`).
function expose_writes_before_throws!(exposed::Set{LLVM.Function}, t::TryAnalysis, seen::Set{LLVM.Function}, forward::Bool)::Nothing
    return expose_writes_before_throws!(exposed, LLVM.BasicBlock[bb for bb in keys(t.depths)], t.known, seen, forward)
end

# The same for the functions that the blocks `todo` call.
function expose_writes_before_throws!(exposed::Set{LLVM.Function}, todo::Vector{LLVM.BasicBlock}, known::KnownFunctions, seen::Set{LLVM.Function}, forward::Bool = true)::Nothing
    while !isempty(todo)
        for inst in pop!(todo).instructions
            isa(inst, LLVM.CallInst) || continue
            fn = inst.called_operand
            (isa(fn, LLVM.Function) && !(fn in seen)) || continue
            # Another call of `fn` may have other arguments.
            forward || isempty(fn.blocks) || shows_numbers(inst, known) || continue
            push!(seen, fn)
            isempty(fn.blocks) && continue
            writes = writes_arguments(fn, known) || stores_in_global(fn, known)
            # The calls of a function that is known to throw always get a handler, if anything was written before.
            writes || !is_noreturn(fn) || continue
            append!(todo, fn.blocks)
            if forward
                add_return_paths!(exposed, fn, known, false, writes)
            elseif add_paths_after_numbers!(fn, known) && writes
                push!(exposed, fn)
            end
        end
    end
    return nothing
end

# The same for the functions of `mod` that no `try` there calls. One in another module may: a call that Julia dispatches
# at run time, and the loop of a `Threads.@threads`, get a derivative of their own.
function expose_writes_before_throws!(exposed::Set{LLVM.Function}, mod::LLVM.Module, known::KnownFunctions, seen::Set{LLVM.Function})::Nothing
    for fn in collect(LLVM.Function, mod.functions)
        (isempty(fn.blocks) || fn in seen) && continue
        (has_throwing_block(fn) && writes_for_caller(fn, known)) || continue
        push!(seen, fn)
        todo = collect(LLVM.BasicBlock, fn.blocks)
        add_return_paths!(exposed, fn, known, true, true) || continue
        expose_writes_before_throws!(exposed, todo, known, seen)
    end
    return nothing
end

function has_throwing_block(fn::LLVM.Function)::Bool
    for bb in fn.blocks
        isa(bb.terminator, LLVM.UnreachableInst) && return true
    end
    return false
end

# Whether `fn` writes to its arguments. Nobody can read the result of a call that threw.
function writes_for_caller(fn::LLVM.Function, known::KnownFunctions)::Bool
    for (i, _) in known_parts!(known, (:written, fn, 0, 0))
        is_result(fn, i) || return true
    end
    return false
end

# Whether the parameter `i` of `fn` is memory of the caller for the result, or for the references in it.
function is_result(fn::LLVM.Function, i::Int)::Bool
    return i != 0 && any(is_result_slot_attr, collect(fn.parameter_attributes[i]))
end

writes_arguments(fn::LLVM.Function, known::KnownFunctions)::Bool = !isempty(known_parts!(known, (:written, fn, 0, 0)))

# Give the code of `fn` that throws paths to a `ret`, with `after_writes` only where `fn` may have written something
# before. Code that does nothing but build the error gets its path at the start, so Enzyme still leaves it out: it needs no
# derivative, and may have none. Return whether there is a new path, even if it exposes no new writes.
function add_return_paths!(exposed::Set{LLVM.Function}, fn::LLVM.Function, known::KnownFunctions, after_writes::Bool, writes::Bool)::Bool
    dead = dead_ends(fn)
    isempty(dead) && return false
    writing = LLVM.BasicBlock[bb for bb in fn.blocks if writes_visibly(bb, dead, known)]
    # A write on a path that already returned is already in the memory effects of the
    # function. Keep those effects if all we bypass is the construction of an error.
    # In particular, losing readonly on the closure that grows an array can make
    # Enzyme treat an append to a constant log as a write to active memory.
    exposes_write = writes && (is_noreturn(fn) || !isdisjoint(dead, writing))
    add_return_paths!(fn, known, dead, writing, after_writes) || return false
    exposes_write && push!(exposed, fn)
    return true
end

# The same for Reverse, which only needs to see where `fn` shows a number (`shows_numbers`) and then always throws. Other
# paths, such as for a bounds check in a loop, would only make the reverse pass slower.
function add_paths_after_numbers!(fn::LLVM.Function, known::KnownFunctions)::Bool
    dead = dead_ends(fn)
    writing = LLVM.BasicBlock[bb for bb in fn.blocks if bb in dead && shows_numbers(bb, known)]
    return !isempty(writing) && add_return_paths!(fn, known, dead, writing, true)
end

function shows_numbers(bb::LLVM.BasicBlock, known::KnownFunctions)::Bool
    for inst in bb.instructions
        shows_numbers(inst, known) && return true
    end
    return false
end

# The same, where the blocks `dead` never return and the blocks `todo` write something.
function add_return_paths!(fn::LLVM.Function, known::KnownFunctions, dead::Set{LLVM.BasicBlock}, todo::Vector{LLVM.BasicBlock}, after_writes::Bool)::Bool
    # The blocks that a write may come before, and those that never return but may still write.
    after, before = after_writes ? reached_blocks(todo) : Set{LLVM.BasicBlock}(fn.blocks), Set{LLVM.BasicBlock}()
    while !isempty(todo)
        bb = pop!(todo)
        (bb in dead && !(bb in before)) || continue
        push!(before, bb)
        append!(todo, bb.predecessors)
    end
    # A new path splits a block, so find all places first.
    places = LLVM.Instruction[]
    for bb in fn.blocks
        (bb in dead && bb in after) || continue
        if bb in before
            isa(bb.terminator, LLVM.UnreachableInst) && push!(places, start_of_throw(bb, known))
        elseif bb == fn.entry || starts_error(bb, dead, before)
            push!(places, first_of_program(bb))
        end
    end
    isempty(places) && return false
    result = unused_result(fn)
    for at in places
        add_return_path!(at, result)
    end
    return true
end

# What a path that the program never takes returns from `fn`. If `fn` returns a union, that has a type index that `fn` also
# returns elsewhere. With another one, Enzyme would keep the callers' tests for a union in a box, which `fn` never returns
# (`fold_union_tag_tests!`).
function unused_result(fn::LLVM.Function)::Union{LLVM.Value, Nothing}
    T = fn.function_type.return_type
    T == LLVM.VoidType() && return nothing
    (T isa LLVM.StructType && union_slot_parameter(fn) !== nothing) || return LLVM.null(T)
    for bb in fn.blocks
        stop = bb.terminator
        isa(stop, LLVM.RetInst) || continue
        indices = finite_select_values(stop.operands[1], (Cuint(1),))
        indices === nothing || return LLVM.ConstantStruct(T, LLVM.Constant[LLVM.null(T.elements[1]), first(indices)])
    end
    return LLVM.null(T)
end

# Whether one can come to `bb`, which only builds an error, from other code.
function starts_error(bb::LLVM.BasicBlock, dead::Set{LLVM.BasicBlock}, before::Set{LLVM.BasicBlock})::Bool
    for other in bb.predecessors
        (other in dead && !(other in before)) || return true
    end
    return false
end

# The first instruction of `bb` that can go to another block.
function first_of_program(bb::LLVM.BasicBlock)::LLVM.Instruction
    for inst in bb.instructions
        (isa(inst, LLVM.PHIInst) || belongs_to_entry(inst)) || return inst
    end
    return bb.terminator
end

# `from` and the blocks that one can reach from there.
function reached_blocks(from::Vector{LLVM.BasicBlock})::Set{LLVM.BasicBlock}
    reached, todo = Set{LLVM.BasicBlock}(), copy(from)
    while !isempty(todo)
        bb = pop!(todo)
        bb in reached && continue
        push!(reached, bb)
        append!(todo, bb.terminator.successors)
    end
    return reached
end

# Whether `address` is only in the slot or the object of `address.value`. A reference in there can lead to an older object,
# such as an array that a closure has captured.
is_object_itself(address::Address)::Bool = address.inside == ITSELF && !address.deep

# Whether `bb` writes to anything but the stack and objects that only the code in the blocks `dead`, which never return, has.
function writes_visibly(bb::LLVM.BasicBlock, dead::Set{LLVM.BasicBlock}, known::KnownFunctions)::Bool
    for inst in bb.instructions
        (writes_older_memory(inst, known) || stores_in_global(inst, known)) && return true
        for address in written_addresses(inst, known)
            holder = pointed_memory(address.value)
            isa(holder, LLVM.AllocaInst) || holder.parent in dead && !is_published(holder, known) || return true
        end
    end
    return false
end

# Whether `inst` writes to anything but the stack and new objects.
function writes_older_memory(inst::LLVM.Instruction, known::KnownFunctions)::Bool
    for address in written_addresses(inst, known)
        is_object_itself(address) || return true
        holder = pointed_memory(address.value)
        isa(holder, LLVM.AllocaInst) || is_fresh_object(holder) || return true
    end
    return false
end

# Whether an older object may refer to `made`, a new object or the result of a call. The code may store it there, also as a
# part of another new object, or pass it to a function that writes to an older one. A call that never returns does not count:
# nothing here writes to the object after that.
function is_published(@nospecialize(made::LLVM.Value), known::KnownFunctions)::Bool
    seen, todo = Set{LLVM.Value}(), LLVM.Value[made]
    while !isempty(todo)
        ptr = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        for use in ptr.uses
            user = use.user
            if isa(user, LLVM.StoreInst)
                user.operands[1] == ptr || continue
                holder = pointed_memory(user.operands[2])
                isa(holder, LLVM.AllocaInst) || is_fresh_object(holder) || return true
                push!(todo, holder)
            elseif is_address_call(user) || is_address_step(user) || isa(user, LLVM.LoadInst) && isa(user.value_type, LLVM.PointerType)
                push!(todo, user)
            elseif isa(user, LLVM.CallInst)
                ends_block(user) && continue
                writes_older_memory(user, known) && return true
                append!(todo, holders_after(user, ptr, known))
            end
        end
    end
    return false
end

# The new objects and slots that lead to `ptr`, an argument of `call`, after that call: what it returns, its memory for a result,
# and where it copies `ptr` to.
function holders_after(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), known::KnownFunctions)::Vector{LLVM.Value}
    if is_block_copy(call)
        return call.arguments[2] == ptr ? LLVM.Value[pointed_memory(call.arguments[1])] : LLVM.Value[]
    end
    found = LLVM.Value[]
    for address in returned_origins(call, known)
        address.value == ptr && push!(found, call)
    end
    callee = call.called_operand
    isa(callee, LLVM.Function) && !isempty(callee.blocks) || return found
    for (i, arg) in enumerate(call.arguments)
        any(is_result_slot_attr, call_argument_attributes(call, i)) || continue
        for (position, _) in known_parts!(known, (:result, callee, i, ANYWHERE))
            (position == 0 || call.arguments[position] == ptr) && push!(found, pointed_memory(arg))
        end
    end
    return found
end

# Whether `inst` computes an address from another or picks one of several.
function is_address_step(@nospecialize(inst::LLVM.Value))::Bool
    isa(inst, Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst, LLVM.PHIInst, LLVM.SelectInst}) && return true
    isa(inst, Union{LLVM.PtrToIntInst, LLVM.IntToPtrInst, LLVM.InsertValueInst, LLVM.ExtractValueInst}) && return true
    return isa(inst, LLVM.Instruction) && inst.opcode in (LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Freeze)
end

# Whether `inst` writes to an object that the function has made, or got from a call, and has put into an older one.
function writes_published(inst::LLVM.Instruction, known::KnownFunctions)::Bool
    for source in address_sources(written_addresses(inst, known), known)
        isa(source.value, LLVM.CallInst) && is_published(source.value, known) && return true
    end
    return false
end

# Where the block of `at` starts to do nothing but build the error that it throws at `at`: from there on, it only writes to
# objects that it makes there. This needs no derivative. And the error can name an array, as Julia 1.12 does with a
# `GenericMemoryRef` if bounds checks are forced. In a block that returns, that would look as if the array went elsewhere.
function start_of_error(at::LLVM.Instruction, known::KnownFunctions)::LLVM.Instruction
    before = LLVM.Instruction[]
    for inst in at.parent.instructions
        inst == at && break
        push!(before, inst)
    end
    start, holders = at, Set{LLVM.Instruction}()
    for inst in Iterators.reverse(before)
        (isa(inst, LLVM.PHIInst) || belongs_to_entry(inst)) && break
        stores_in_global(inst, known) && return start
        for address in written_addresses(inst, known)
            holder = pointed_memory(address.value)
            (is_object_itself(address) && is_fresh_object(holder) && holder.parent == inst.parent) || return start
            push!(holders, holder)
        end
        delete!(holders, inst)
        isempty(holders) && (start = inst)
    end
    return start
end

# Whether `inst` has to stay in the first block of its function.
belongs_to_entry(inst::LLVM.Instruction)::Bool =
    isa(inst, LLVM.AllocaInst) || isa(inst, LLVM.CallInst) && called_function_name(inst) in OWN_MEMORY

# Where to branch around the call in `bb` that never returns. LLVM removes a `ret` right after such a call. If the call
# writes to the arguments itself, or to a new object in one of them, it gets such a path too, so branch after it.
# Otherwise branch before the code that builds the error.
function start_of_throw(bb::LLVM.BasicBlock, known::KnownFunctions)::LLVM.Instruction
    at = bb.terminator
    for inst in bb.instructions
        ends_block(inst) && !writes_arguments(inst, known) && !writes_published(inst, known) && !stores_in_global(inst, known) || continue
        at = inst
        break
    end
    return start_of_error(at, known)
end

# Branch around the code from `at` on, to a `ret` of `result`, on a flag that is never set.
function add_return_path!(at::LLVM.Instruction, result::Union{LLVM.Value, Nothing})::Nothing
    bb = at.parent
    fn = bb.parent
    B = LLVM.IRBuilder()
    byte = LLVM.Int8Type()
    position!(B, LLVM.at_begin(fn.entry))
    flag = alloca!(B, byte, "returns")
    throws = LLVM.split_block!(at, "throws")
    returns = LLVM.BasicBlock(fn, "returns")
    LLVM.API.LLVMInstructionEraseFromParent(bb.terminator)
    position!(B, LLVM.at_end(bb))
    # Volatile, so that LLVM doesn't know the answer.
    store!(B, LLVM.ConstantInt(byte, 0), flag).volatile = true
    test = load!(B, byte, flag)
    test.volatile = true
    br!(B, icmp!(B, LLVM.IntPredicate.EQ, test, LLVM.ConstantInt(byte, 0)), throws, returns)
    position!(B, LLVM.at_end(returns))
    result === nothing ? ret!(B) : ret!(B, result)
    return nothing
end

function writes_arguments(bb::LLVM.BasicBlock, known::KnownFunctions)::Bool
    for inst in bb.instructions
        writes_arguments(inst, known) && return true
    end
    return false
end

# Remove the calls of `mark_lost_updates!` from the derivative and from the primal.
function unmark_lost_updates!(mod::LLVM.Module)::Nothing
    haskey(mod.functions, LOST_UPDATE_CHECK) || return nothing
    fn = mod.functions[LOST_UPDATE_CHECK]
    for u in collect(fn.uses)
        LLVM.erase!(u.user)
    end
    LLVM.erase!(fn)
    return nothing
end

## Many handlers in one function

# With so many handlers, the reverse pass has as many entries, and a value that they share has an incoming value
# for each. LLVM's SLP vectorizer compares these in pairs, over and over: on Julia 1.10, 100 calls in a `try` that
# each follow a change of an array took it a minute.
const MANY_HANDLERS = 16
const SLP_SKIP = "enzymejl_slp_skip"

function has_many_handlers(fn::LLVM.Function)::Bool
    count = 0
    for enter in handler_entries(fn.parent)
        count += enter.parent.parent == fn
    end
    return count > MANY_HANDLERS
end

# Mark `fn` so that the SLP vectorizer leaves it alone, until `restore_after_slp!`.
function skip_slp!(fn::LLVM.Function)::Bool
    attrs = fn.function_attributes
    haskey(attrs, :noimplicitfloat) && return false
    has_many_handlers(fn) || return false
    push!(attrs, EnumAttribute(:noimplicitfloat))
    push!(attrs, StringAttribute(SLP_SKIP))
    return true
end

function restore_after_slp!(fn::LLVM.Function)::Bool
    attrs = fn.function_attributes
    haskey(attrs, SLP_SKIP) || return false
    delete!(attrs, :noimplicitfloat)
    delete!(attrs, SLP_SKIP)
    return true
end

SkipSLPPass() = FunctionPass("enzyme_skip_slp", skip_slp!)
RestoreAfterSLPPass() = FunctionPass("enzyme_restore_after_slp", restore_after_slp!)
