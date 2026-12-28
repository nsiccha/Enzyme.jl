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

# Functions of Julia itself that never throw, which it can call as it does any function of unknown type.
const BUILTINS_WITHOUT_THROW = ("jl_f_tuple", "jl_f_is", "jl_f_typeof", "jl_f_nfields")

function may_throw(call::LLVM.CallInst)::Bool
    runs_program(call) || return false
    callee = call.called_operand
    if called_function_name(call) == "julia.call"
        builtin = call.arguments[1]
        isa(builtin, LLVM.Function) && public_runtime_name(builtin.name) in BUILTINS_WITHOUT_THROW && return false
    end
    isa(callee, LLVM.Function) && haskey(callee.function_attributes, :nounwind) && return false
    nounwind = EnumAttribute(:nounwind).kind
    for attr in callsite_function_attributes(call)
        isa(attr, LLVM.EnumAttribute) && attr.kind == nounwind && return false
    end
    return true
end

# Whether `call` may change memory of the program, as neither the runtime's own functions nor
# intrinsics do, other than those that copy.
writes_memory(call::LLVM.CallInst)::Bool = runs_program(call) && !is_nonwriting_runtime_call(call)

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

# Which parts of the arguments of a function to find: behind which it may write (`:written`), which it may return
# (`:returned`), or which it may put in the memory for a result, at a position and a byte (`:result`).
const PartsKey = Tuple{Symbol, LLVM.Function, Int, Int}

# What the pass knows of the functions that a `try` calls.
struct KnownFunctions
    parts::Dict{PartsKey, ArgumentParts}
    # Those that it is looking at, and whether one of them led back to itself.
    open::Vector{PartsKey}
    cyclic::Base.RefValue{Bool}
end

KnownFunctions()::KnownFunctions = KnownFunctions(Dict{PartsKey, ArgumentParts}(), PartsKey[], Ref(false))

function known_parts!(known::KnownFunctions, key::PartsKey)::ArgumentParts
    if haskey(known.parts, key)
        known.cyclic[] |= key in known.open
        return known.parts[key]
    end
    parts = known.parts[key] = Tuple{Int, Int}[]
    push!(known.open, key)
    union!(parts, find_parts(known, key))
    pop!(known.open)
    if isempty(known.open) && known.cyclic[]
        # A function in a cycle was read before all was known of the others. Repeat until nothing is new.
        known.cyclic[] = false
        while add_parts!(known)
        end
    end
    return parts
end

function add_parts!(known::KnownFunctions)::Bool
    added = false
    for key in collect(PartsKey, keys(known.parts))
        parts = known.parts[key]
        before = length(parts)
        union!(parts, find_parts(known, key))
        added |= length(parts) > before
    end
    return added
end

function find_parts(known::KnownFunctions, key::PartsKey)::ArgumentParts
    what, fn, i, inside = key
    what == :written && return find_written(known, fn)
    what == :returned && return find_returned(known, fn)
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
    elseif makes_new_object(val)
        return deep ? stored_references(val, ANYWHERE, true, known) : Address[]
    elseif isa(val, LLVM.CallInst)
        return returned_origins(val, known)
    end
    return Address[]
end

# Whether `val` is a call that returns the address in its last argument.
is_address_call(@nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.CallInst) && called_function_name(val) in ("julia.gc_loaded", "julia.pointer_from_objref")

# What the reference `address.inside` the memory at `address.value` comes from.
function reference_origins(address::Address, known::KnownFunctions)::Vector{Address}
    base, offset = get_base_and_offset(address.value)
    inside, deep = address.inside == ANYWHERE ? ANYWHERE : address.inside + offset, address.deep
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
    may_hold_address(call.value_type) || return Address[]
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
        position in (0, i) && is_address(arg) || continue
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
    result = fn.parameters[i]
    sources = address_sources(stored_references(result, inside, true, known), known)
    return argument_parts(Address[a for a in sources if a.value != result])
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
            T, _ = enzyme_extract_parm_type(val.parent, LLVM.index(val), false)
            isa(T, Type) && T <: Ptr && return true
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

# The addresses that `inst` may write to.
function written_addresses(inst::LLVM.Instruction, known::KnownFunctions, on_throw::Bool = false)::Vector{Address}
    if isa(inst, LLVM.StoreInst)
        # Julia 1.11 and later store the new handler in the task.
        value = inst.operands[1]
        handler = isa(value, LLVM.ExtractValueInst) && isa(value.operands[1], LLVM.CallInst) &&
            called_function_name(value.operands[1]) == "julia.except_enter"
        handler |= isa(value, LLVM.AllocaInst) && handler_setup(value) !== nothing
        return handler ? Address[] : Address[Address(inst.operands[2], false)]
    end
    isa(inst, LLVM.CallInst) || return Address[]
    startswith(called_function_name(inst), "llvm.mem") && return Address[Address(inst.arguments[1], false)]
    (writes_memory(inst) && root_path_may_write(inst)) || return Address[]
    # Julia 1.10 reshapes an array by making a header that shares its data. A later
    # store through the new header still reaches the data (see `returned_origins`).
    called_function_name(inst) in ARRAY_RESHAPES && return Address[]
    makes_exception(inst) && return Address[]
    callee = inst.called_operand
    isa(callee, LLVM.Function) || return argument_addresses(inst, [(0, ITSELF)])
    on_throw && !isempty(callee.blocks) && writes_only_on_return(known, callee) && return Address[]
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

# Whether Julia has inferred that `mi` changes nothing that existed before the call.
function is_effect_free_method(mi::Core.MethodInstance)::Bool
    isdefined(mi, :cache) || return false
    world = enzyme_world()
    ci = mi.cache
    while true
        if (!hasfield(Core.CodeInstance, :owner) || ci.owner === nothing) &&
                ci.min_world <= world <= code_instance_max_world(ci)
            return Core.Compiler.is_effect_free(Core.Compiler.decode_effects(ci.ipo_purity_bits))
        end
        isdefined(ci, :next) || return false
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

function find_written(known::KnownFunctions, fn::LLVM.Function)::ArgumentParts
    haskey(fn.function_attributes, "enzyme_inactive") && return Tuple{Int, Int}[]
    # Those that only throw write nothing of the program.
    isempty(fn.blocks) && return is_noreturn(fn) ? Tuple{Int, Int}[] : [(0, ITSELF)]
    written = Tuple{Int, Int}[]
    for bb in fn.blocks, inst in bb.instructions
        union!(written, argument_parts(address_sources(written_addresses(inst, known), known)))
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
# memory behind `base` of unknown size, which nothing can check.
struct ChangedPlace
    base::LLVM.Value
    offset::Int
    type::Union{Nothing, LLVM.LLVMType}
end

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
        without_handler(region, depths, regions),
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
            # A float behind an address that no object is known for.
            isempty(places) && isa(type, LLVM.FloatingPointType) && add_unknown!(places, t, address)
        end
    end
    return places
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
        slot = base.allocated_type
        if type === nothing
            offset, type = 0, slot
        elseif isa(type, LLVM.IntegerType) && slot == type
            # Julia 1.12 makes the slot of a `Float64` an `i64`.
            type = float_of_size(type)
        end
    else
        # Typed, as in `TrySlots`: `collect` of an unknown type calls conversions that any package can add.
        arg = base::LLVM.Argument
        any(is_result_slot_attr, collect(arg.parent.parameter_attributes[LLVM.index(arg)])) && return nothing
    end
    type === nothing || add_scalars!(places, base, offset, type, t.region.enter.parent.parent.parent.datalayout)
    return nothing
end

function float_of_size(type::LLVM.IntegerType)::Union{Nothing, LLVM.LLVMType}
    type.width == 64 && return LLVM.DoubleType()
    type.width == 32 && return LLVM.FloatType()
    return nothing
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

# The objects that lead to `address` and that are available at `at`, the nearest ones.
function add_objects!(places::Vector{ChangedPlace}, t::TryAnalysis, address::Address, at::LLVM.Instruction)::Nothing
    seen, todo = Set{Address}(), Address[address]
    while !isempty(todo)
        address = pop!(todo)
        address in seen && continue
        push!(seen, address)
        val = address.value
        isa(val, LLVM.Constant) && continue
        base = first(get_base_and_offset(val))
        if address.inside == ITSELF
            if is_tracked_reference(val) && is_available(t, val, at)
                push!(places, ChangedPlace(val, 0, nothing))
                # If nothing needs the shadow of an object that the `try` made, the reverse pass may have an empty
                # one. What that object refers to can be older, and must be checked too.
                comes_from_try(t, val) || continue
            elseif isa(val, LLVM.AllocaInst)
                add_memory!(places, t, val, 0, nothing)
                continue
            end
        elseif isa(base, LLVM.AllocaInst)
            # What the slot refers to. The code after the exception may know it from elsewhere.
            add_memory!(places, t, base, 0, nothing)
        elseif isa(base, LLVM.Argument) && is_passed_by_reference(base)
            offset = last(get_base_and_offset(val))
            add_references!(places, base, address.inside == ANYWHERE ? ANYWHERE : address.inside + offset)
            continue
        end
        append!(todo, address_origins(address, t.known))
    end
    return nothing
end

# Whether the object `val` can be one that the `try` made, or a part of one.
function comes_from_try(t::TryAnalysis, @nospecialize(val::LLVM.Value))::Bool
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

# The addresses that are stored in the slot or the object `memory`, at the byte `inside` or anywhere.
function stored_references(@nospecialize(memory::LLVM.Value), inside::Int, deep::Bool, known::KnownFunctions)::Vector{Address}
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
            elseif isa(user, LLVM.LoadInst) && !isa(memory, LLVM.AllocaInst) && !is_tracked_reference(user) &&
                    isa(user.value_type, LLVM.PointerType)
                # The elements of an array.
                push!(todo, user)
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
    T <: DenseArray && return !isbitstype(eltype(T))
    return !Base.datatype_pointerfree(T)
end

function add_unknown!(places::Vector{ChangedPlace}, t::TryAnalysis, address::Address)::Nothing
    for source in address_sources(Address[address], t.known)
        from = source.value
        # An integer added to the address, or memory that the `try` allocates.
        is_available(t, from, t.region.enter) && isa(from.value_type, LLVM.PointerType) || continue
        isa(from, LLVM.Constant) || push!(places, ChangedPlace(from, 0, LLVM.VoidType()))
    end
    return nothing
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

# The value of `val`, which `is_available` at the start of the `try`, loaded anew if need be.
function rebuild!(B::LLVM.IRBuilder, t::TryAnalysis, @nospecialize(val::LLVM.Value))::LLVM.Value
    (isa(val, LLVM.Instruction) && !instruction_dominates(t.tree, val, t.region.enter)) || return val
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

# The calls of a `try` that get a handler of their own, and what the reverse pass must check:
# after a call, what that call changed itself, and after any other exception, what the `try` did.
struct ThrowingCalls
    calls::Vector{Pair{LLVM.CallInst, Vector{ChangedPlace}}}
    others::Set{ChangedPlace}
    # The calls whose exceptions Forward cannot follow.
    lost::Vector{LLVM.CallInst}
end

function throwing_calls(t::TryAnalysis, forward::Bool)::ThrowingCalls
    found = ThrowingCalls(Pair{LLVM.CallInst, Vector{ChangedPlace}}[], Set{ChangedPlace}(), LLVM.CallInst[])
    # In the order of the function, so that the derivative is the same every time.
    blocks = LLVM.BasicBlock[bb for bb in t.region.enter.parent.parent.blocks if haskey(t.depths, bb)]
    # What each block may change.
    changes = Dict{LLVM.BasicBlock, Vector{ChangedPlace}}()
    for bb in blocks, inst in bb.instructions
        places = changed_places(t, inst, t.region.enter)
        isempty(places) || append!(get!(Vector{ChangedPlace}, changes, bb), places)
    end
    for bb in blocks
        depth = t.depths[bb]
        before = ChangedPlace[]
        for (from, places) in changes
            bb in reached_blocks(t, from) && append!(before, places)
        end
        for inst in bb.instructions
            if isa(inst, LLVM.CallInst)
                is_handler_entry(inst) && (depth += 1)
                depth -= popped_handlers(inst)
                depth <= 0 && break
                if depth == 1 && may_throw(inst)
                    if forward
                        # Next to the program, only the code that always throws is missing.
                        isempty(before) || !never_returns(inst) ||
                            (can_install_handler(t, inst) ? push!(found.calls, inst => ChangedPlace[]) : push!(found.lost, inst))
                    elseif isempty(before) || !can_install_handler(t, inst) || leaves_loop(t, bb) || splits_preserve(t, inst)
                        union!(found.others, before, changed_places(t, inst, t.region.enter, true))
                    else
                        push!(found.calls, inst => changed_places(t, inst, inst, true))
                    end
                end
            end
            append!(before, changed_places(t, inst, t.region.enter))
        end
    end
    return found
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
        call::LLVM.CallInst, region::TryRegion, places::Vector{ChangedPlace}, before::LLVM.BasicBlock,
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
    mark_lost_updates!(B, places)
    br!(B, region.handler)
    add_incoming_like!(region.handler, before, lands)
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
# of an object, or, with a zero as a second argument, that of the float at an address.
const LOST_UPDATE_CHECK = "julia.enzyme.lost_update_check"

function mark_lost_updates!(B::LLVM.IRBuilder, places)::Nothing
    all(is_unknown, places) && return nothing
    # Variadic, so that it takes a pointer of any type.
    check, FT = get_function!(
        B.insert_block.parent.parent, LOST_UPDATE_CHECK, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[]; vararg = true),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), only_inaccessible_memory()],
    )
    for place in places
        is_unknown(place) && continue
        args = LLVM.Value[place.base]
        if place.type !== nothing
            space = place.base.value_type.addrspace
            byte = LLVM.Int8Type()
            ptr = bitcast!(B, place.base, LLVM.PointerType(byte, space))
            ptr = gep!(B, byte, ptr, LLVM.Value[LLVM.ConstantInt(place.offset)])
            ptr = bitcast!(B, ptr, LLVM.PointerType(place.type, space))
            if place.type == tracked_reference_type()
                # The object that is there now. The `catch` of Julia 1.13 clears the slots of its variables.
                object = load!(B, place.type, ptr)
                # As Julia does: a slot has not kept its value from before the `try`.
                object.volatile = true
                args = LLVM.Value[object]
            else
                args = LLVM.Value[ptr, LLVM.null(place.type)]
            end
        end
        call!(B, FT, check, args)
    end
    return nothing
end

# Check the `places` where an exception reaches the `catch` from the start of the `try`.
# Returns the block after which the `catch` then runs.
function mark_other_exceptions!(t::TryAnalysis, places::Set{ChangedPlace})::LLVM.BasicBlock
    region = t.region
    from = region.enter.parent
    all(is_unknown, places) && return from
    checks = LLVM.BasicBlock(from.parent, "checks")
    B = LLVM.IRBuilder()
    position!(B, LLVM.at_end(checks))
    mark_lost_updates!(B, ChangedPlace[ChangedPlace(rebuild!(B, t, p.base), p.offset, p.type) for p in places])
    br!(B, region.handler)
    successors = from.terminator.successors
    for i in 1:length(successors)
        successors[i] == region.handler && (successors[i] = checks)
    end
    for inst in region.handler.instructions
        isa(inst, LLVM.PHIInst) || break
        incoming = collect(inst.incoming)
        moved = LLVM.phi!(phi_builder(inst), inst.value_type)
        append!(moved.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(v, bb == from ? checks : bb) for (v, bb) in incoming])
        replace_uses!(inst, moved)
        LLVM.erase!(inst)
    end
    return checks
end

phi_builder(phi::LLVM.PHIInst)::LLVM.IRBuilder = (B = LLVM.IRBuilder(); position!(B, LLVM.before(phi)); B)

# In the reverse pass, raise if what comes later in the program depends on the memory that `orig`,
# a call of `LOST_UPDATE_CHECK`, names.
function check_lost_update!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    ptr = orig.arguments[1]
    is_constant_value(gutils, ptr) && return nothing
    shadows = lookup_value(gutils, invert_pointer(gutils, ptr, B), B)
    width = get_width(gutils)
    for i in 1:width
        shadow = width == 1 ? shadows : extract_value!(B, shadows, i - 1)
        if length(orig.arguments) == 1
            # With runtime activity, the shadow of constant data is the data itself.
            data = get_runtime_activity(gutils) ? lookup_value(gutils, new_from_original(gutils, ptr), B) :
                LLVM.null(shadow.value_type)
            call_lost_update_check!(B, raise_lost_update, shadow, data)
            continue
        end
        type = orig.arguments[2].value_type
        value = load!(B, type, shadow)
        changed = fcmp!(B, LLVM.RealPredicate.UNE, value, LLVM.null(type))
        call_lost_update_check!(B, raise_lost_update, changed, changed)
    end
    return nothing
end

# Call `raise`, if `shadow` is a set flag, or with `shadow` if it is an object other than `skipped`. The
# branch is in a function of its own, as the reverse pass goes on in the block of `B`.
function call_lost_update_check!(B::LLVM.IRBuilder, @nospecialize(raise), shadow::LLVM.Value, skipped::LLVM.Value)::Nothing
    mod = B.insert_block.parent.parent
    # Typed: joining strings of an unknown type calls methods that any package can extend, see `TrySlots`.
    raiser = String(invoke(nameof, Tuple{Function}, raise)::Symbol)
    name = string("enzymejl_", raiser, isa(shadow.value_type, LLVM.PointerType) ? "_object" : "")
    T = shadow.value_type
    if isa(T, LLVM.PointerType)
        # Julia 1.10 has a pointer type for each kind of object, and one function takes them all.
        T = tracked_reference_type()
        shadow, skipped = bitcast!(B, shadow, T), bitcast!(B, skipped, T)
    end
    FT = LLVM.FunctionType(LLVM.VoidType(), [T, T])
    if !haskey(mod.functions, name)
        fn = LLVM.Function(mod, name, FT)
        fn.linkage = LLVM.Linkage.Internal
        push!(fn.function_attributes, EnumAttribute(:noinline))
        push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
        inner = LLVM.IRBuilder()
        entry, raises, done = LLVM.BasicBlock(fn, "entry"), LLVM.BasicBlock(fn, "raises"), LLVM.BasicBlock(fn, "done")
        position!(inner, LLVM.at_end(entry))
        reinsert_gcmarker!(fn, inner)
        given, known = fn.parameters
        if isa(T, LLVM.PointerType)
            # The search looks up no method unless it finds a derivative: see `swallowed_error`.
            other = LLVM.BasicBlock(fn, "other")
            br!(inner, icmp!(inner, LLVM.IntPredicate.NE, given, known), other, done)
            position!(inner, LLVM.at_end(other))
            search, search_ty = get_function!(
                mod, LOST_DERIVATIVE, LLVM.FunctionType(LLVM.Int64Type(), [T]),
                LLVM.Attribute[
                    EnumAttribute(:nofree), StringAttribute("enzyme_inactive"),
                    StringAttribute("enzyme_no_escaping_allocation"),
                ],
            )
            found = call!(inner, search_ty, search, LLVM.Value[given])
            given = icmp!(inner, LLVM.IntPredicate.NE, found, LLVM.ConstantInt(LLVM.Int64Type(), 0))
        end
        br!(inner, given, raises, done)
        position!(inner, LLVM.at_end(raises))
        emit_apply_generic!(inner, LLVM.Value[unsafe_to_llvm(inner, raise)])
        unreachable!(inner)
        position!(inner, LLVM.at_end(done))
        ret!(inner)
        dispose(inner)
    end
    call!(B, FT, mod.functions[name], LLVM.Value[shadow, skipped])
    return nothing
end

raise_lost_update()::Union{} = throw(EnzymeCaughtExceptionError())
raise_lost_forward()::Union{} = throw(EnzymeCaughtExceptionError(true))

# Whether the shadow of an object that a `try` lost holds a derivative. The derivative calls this by name.
lost_derivative(@nospecialize(shadow))::Int = Int(holds_derivative(shadow, Base.IdSet{Any}())::Bool)
const LOST_DERIVATIVE = "enzyme_lost_derivative"

# Whether a float that one can reach from the shadow `x` is not zero.
holds_derivative(x::AbstractFloat, seen::Base.IdSet{Any})::Bool = !iszero(x)
holds_derivative(x::Complex, seen::Base.IdSet{Any})::Bool = holds_derivative(real(x), seen) || holds_derivative(imag(x), seen)
holds_derivative(x::Union{Type, Module, Symbol, String, Task, Core.MethodInstance}, seen::Base.IdSet{Any})::Bool = false

function holds_derivative(@nospecialize(x), seen::Base.IdSet{Any})::Bool
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    end
    for i in 1:Base.nfields(x)
        isdefined(x, i) && holds_derivative(getfield(x, i), seen) && return true
    end
    return false
end

function holds_derivative(x::DenseArray, seen::Base.IdSet{Any})::Bool
    x in seen && return false
    push!(seen, x)
    for i in eachindex(x)
        isassigned(x, i) && holds_derivative(x[i], seen) && return true
    end
    return false
end

## Both passes together

"""
    exception_edges!(mod::LLVM.Module, forward::Bool)::Nothing

Give the calls of each `try` in `mod` that may throw a handler of their own, which branches to the
`catch`. In Reverse, the reverse pass then undoes what the `try` did before the exception.
In Forward, Enzyme then differentiates the code that always ends in a throw.
"""
function exception_edges!(mod::LLVM.Module, forward::Bool)::Nothing
    enters = handler_entries(mod)
    isempty(enters) && return nothing
    known = KnownFunctions()
    regions = TryRegion[]
    for enter in enters
        region = try_region(enter)
        region === nothing || push!(regions, region)
    end
    # From the inside out: an exception that an inner `catch` throws again takes what the inner `try`
    # did to the outer `catch`.
    regions = inner_first!(join_entries!(regions))
    for region in regions
        t = TryAnalysis(region, known, regions)
        found = throwing_calls(t, forward)
        before = mark_other_exceptions!(t, found.others)
        dispose(t.tree)
        lands = Tuple{LLVM.CallInst, LLVM.BasicBlock}[]
        for (call, places) in found.calls
            push!(lands, add_exception_edge!(call, region, places, before))
        end
        update_entry_result!(region, lands)
        for call in found.lost
            B = LLVM.IRBuilder()
            position!(B, LLVM.before(call))
            call_lost_update_check!(B, raise_lost_forward, LLVM.ConstantInt(LLVM.Int1Type(), 1), LLVM.ConstantInt(LLVM.Int1Type(), 1))
            dispose(B)
        end
        forward && expose_writes_before_throws!(t)
    end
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

# In the functions that a `try` calls, give code that writes to the arguments and always throws a path
# to a `ret`. Enzyme leaves out the derivative of a block that never reaches one.
function expose_writes_before_throws!(t::TryAnalysis)::Nothing
    seen, todo = Set{LLVM.Function}(), LLVM.BasicBlock[bb for bb in keys(t.depths)]
    while !isempty(todo)
        for inst in pop!(todo).instructions
            isa(inst, LLVM.CallInst) || continue
            fn = inst.called_operand
            (isa(fn, LLVM.Function) && !(fn in seen)) || continue
            push!(seen, fn)
            (isempty(fn.blocks) || isempty(known_parts!(t.known, (:written, fn, 0, 0)))) && continue
            append!(todo, fn.blocks)
            writers = LLVM.BasicBlock[bb for bb in dead_ends(fn) if writes_arguments(bb, t.known)]
            reached = Set{LLVM.BasicBlock}(writers)
            while !isempty(writers)
                bb = pop!(writers)
                for succ in bb.terminator.successors
                    succ in reached && continue
                    push!(reached, succ)
                    push!(writers, succ)
                end
                isa(bb.terminator, LLVM.UnreachableInst) && add_return_path!(bb)
            end
        end
    end
    return nothing
end

# Branch around the call in `bb` that never returns, to a `ret`, on a flag that is never set. LLVM
# removes a `ret` right after such a call.
function add_return_path!(bb::LLVM.BasicBlock)::Nothing
    fn = bb.parent
    at = bb.terminator
    for inst in bb.instructions
        isa(inst, LLVM.CallInst) && never_returns(inst) || continue
        at = inst
        break
    end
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
    T = fn.function_type.return_type
    T == LLVM.VoidType() ? ret!(B) : ret!(B, LLVM.null(T))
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
