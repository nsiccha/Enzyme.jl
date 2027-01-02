# Errors that the program fetches with `current_exceptions()` (repair `fetched_exception_reads`).
#
# An error has no derivative, so a number that the program reads from a caught one raises (`check_caught_reads!`). But that only
# follows what a `catch` gets. A helper that fetches the error itself often gets nothing with a derivative. Then no derivative is
# made of it, and that of the number was lost without an error. The checks here are plain code, which runs there, too.
#
# What a program reads may come from an error in one call and from elsewhere in the next, such as what a function returns that
# gives the value or the error. Only a test at run time knows then. It raises if the value is a number from an error, or an
# array of some. After that it only has to find the errors themselves, which their type tells (`is_fetched_error`).

const FROM_ERROR = 0x01
const FROM_ELSEWHERE = 0x02
const ALL_OFFSETS = 0:typemax(Int)

"""
    FetchedErrorWalk

What `check_fetched_reads!` found: where the program has the list of caught errors, one of them or a part of one. The values in
`held` are such a part, or point to memory that has some at the offsets there. Those in `mixed` can have something else, too.
The functions in `returning` return a part. `copies` has those made of helpers that the rest of the program calls, too, and
`todo` the functions to look at. A number is read by the instructions in `reads`, from the value there, and the ones in
`handed` hand on a value that may be one. Those in `merged` put one where the program can also put something else.
"""
struct FetchedErrorWalk
    mod::LLVM.Module
    primalf::LLVM.Function
    held::Dict{LLVM.Value, Vector{UnitRange{Int}}}
    mixed::Set{LLVM.Value}
    returning::Set{LLVM.Function}
    copies::Dict{LLVM.Function, LLVM.Function}
    todo::Vector{LLVM.Function}
    reads::Dict{LLVM.Instruction, LLVM.Value}
    handed::Set{Tuple{LLVM.Instruction, LLVM.Value}}
    merged::Set{Tuple{LLVM.Instruction, LLVM.Value}}
end

# Check each number that the program reads from what `current_exceptions()` returns. Adds the functions with a check to `checked`.
function check_fetched_reads!(mod::LLVM.Module, primalf::LLVM.Function, checked::Set{LLVM.Function})::Nothing
    walk = FetchedErrorWalk(
        mod, primalf, Dict{LLVM.Value, Vector{UnitRange{Int}}}(), Set{LLVM.Value}(), Set{LLVM.Function}(),
        Dict{LLVM.Function, LLVM.Function}(), LLVM.Function[], Dict{LLVM.Instruction, LLVM.Value}(),
        Set{Tuple{LLVM.Instruction, LLVM.Value}}(), Set{Tuple{LLVM.Instruction, LLVM.Value}}(),
    )
    for read in runtime_functions(mod, CAUGHT_STACK_READS), u in read.uses
        isa(u.user, LLVM.CallInst) || continue
        fn = u.user.parent.parent
        returns_exceptions(fn) && note_fetching_function!(walk, fn)
    end
    while !isempty(walk.todo)
        follow_fetched!(walk, pop!(walk.todo))
    end
    # Only now each function has all the callers that hand it a part of an error.
    for inst in collect(keys(walk.reads))
        reads_number(inst) && is_number_reported(inst, guaranteed_unreachable(inst.parent.parent), Set{LLVM.Value}()) &&
            delete!(walk.reads, inst)
    end
    note_mixed!(walk)
    isempty(walk.reads) && isempty(walk.handed) && isempty(walk.merged) && return nothing
    flags = Dict{LLVM.Value, LLVM.Value}()
    kept = Set{LLVM.Function}()
    @dispose builder = LLVM.IRBuilder() begin
        for (inst, val) in walk.reads
            flag = from_fetched(walk, val) ? fetched_flag!(walk, builder, val, flags) : memory_flag(walk, val)
            position!(builder, LLVM.before(inst))
            call_lost_update_check!(builder, raise_caught_read, flag)
            push!(checked, inst.parent.parent)
            keep_raising_calls!(inst.parent.parent, kept)
        end
        for (sites, check) in ((walk.handed, check_fetched_part), (walk.merged, check_merged_part)), (inst, val) in sites
            flag = fetched_flag!(walk, builder, val, flags)
            position!(builder, LLVM.before(inst))
            call_part_check!(builder, flag, val, check)
            push!(checked, inst.parent.parent)
            keep_raising_calls!(inst.parent.parent, kept)
        end
    end
    return nothing
end

# LLVM and Enzyme drop a call if the program does not need its result and the function only reads. But `fn` can raise now, so
# remove what says so from `fn` and from each function that calls it. Those in `done` have that behind them.
function keep_raising_calls!(fn::LLVM.Function, done::Set{LLVM.Function})::Nothing
    clear_nounwind!(fn)
    todo = LLVM.Function[fn]
    while !isempty(todo)
        cur = pop!(todo)
        cur in done && continue
        push!(done, cur)
        forget_only_reads!(cur.function_attributes)
        for u in cur.uses
            call = u.user
            isa(call, LLVM.CallBase) && call.called_operand == cur || continue
            forget_only_reads!(call.function_attributes)
            push!(todo, call.parent.parent)
        end
    end
    return nothing
end

function forget_only_reads!(attrs)::Nothing
    for kind in (:readonly, :readnone, :memory, "enzyme_ReadOnlyOrThrow", "enzyme_LocalReadOnlyOrThrow")
        haskey(attrs, kind) && delete!(attrs, kind)
    end
    return nothing
end

# Note the calls of `fn`, a method of `current_exceptions` or one that it calls.
function note_fetching_function!(walk::FetchedErrorWalk, fn::LLVM.Function)::Nothing
    fn in walk.returning && return nothing
    push!(walk.returning, fn)
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, walk.mod)
    for call in calls
        caller = call.parent.parent
        returns_exceptions(caller) ? note_fetching_function!(walk, caller) : note_result!(walk, call, fn)
    end
    return nothing
end

# Note that `val` is a part of a fetched error, or points to memory that has some at the offsets in `range`.
function note_held!(walk::FetchedErrorWalk, @nospecialize(val::LLVM.Value), range::UnitRange{Int})::Nothing
    ranges = get(walk.held, val, nothing)
    if ranges === nothing
        walk.held[val] = UnitRange{Int}[range]
    else
        for known in ranges
            issubset(range, known) && return nothing
        end
        push!(ranges, range)
    end
    push!(walk.todo, isa(val, LLVM.Argument) ? val.parent : val.parent.parent)
    return nothing
end

# Note what `call` gets from `fn`, which it calls.
function note_result!(walk::FetchedErrorWalk, call::LLVM.CallInst, fn::LLVM.Function)::Nothing
    if returns_exceptions(fn)
        fn in walk.returning || return nothing
        for holder in error_holders(call)
            note_held!(walk, holder, ALL_OFFSETS)
        end
        return nothing
    end
    fn in walk.returning && note_held!(walk, call, ALL_OFFSETS)
    for (i, param) in enumerate(fn.parameters)
        is_result_slot(param) && haskey(walk.held, param) || continue
        holder, at = constant_field_pointer(call.arguments[i])
        is_result_memory(holder) || continue
        for range in walk.held[param]
            note_held!(walk, holder, moved_range(range, at))
        end
    end
    return nothing
end

is_result_memory(@nospecialize(holder::LLVM.Value))::Bool =
    is_stack_slot(holder) || is_fresh_object(holder) || isa(holder, LLVM.Argument) && is_result_slot(holder)

moved_range(range::UnitRange{Int}, by::Int)::UnitRange{Int} =
    (first(range) + by):(last(range) == typemax(Int) ? typemax(Int) : last(range) + by)

# Note what `fn` does with the errors that it gets.
function follow_fetched!(walk::FetchedErrorWalk, fn::LLVM.Function)::Nothing
    runs_inactive(fn, Set{LLVM.Function}()) && return nothing
    for bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.RetInst)
            !isempty(inst.operands) && holds_pointer(inst.operands[1].value_type) && from_fetched(walk, inst.operands[1]) &&
                push!(walk.returning, fn)
        elseif isa(inst, LLVM.StoreInst)
            note_fetched_store!(walk, inst)
        elseif reads_number(inst)
            from_fetched(walk, inst) && (walk.reads[inst] = inst)
        elseif isa(inst, LLVM.CallInst)
            follow_fetched_call!(walk, inst)
        end
    end
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, walk.mod)
    for call in calls
        note_result!(walk, call, fn)
    end
    return nothing
end

# Whether the user declared that nothing in `fn` has a derivative, or in all functions that call it.
function runs_inactive(fn::LLVM.Function, seen::Set{LLVM.Function})::Bool
    (fn in seen || is_declared_inactive(fn)) && return true
    push!(seen, fn)
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, fn.parent) || return false
    for call in calls
        runs_inactive(call.parent.parent, seen) || return false
    end
    return true
end

# Enzyme also marks functions as inactive that get and return nothing with a derivative. Those have no `enzyme_math` name.
is_declared_inactive(fn::LLVM.Function)::Bool =
    haskey(fn.function_attributes, "enzyme_inactive") && haskey(fn.function_attributes, "enzyme_math")

# Note where `store` puts a part of a fetched error.
function note_fetched_store!(walk::FetchedErrorWalk, store::LLVM.StoreInst)::Nothing
    val, ptr = store.operands
    holds_pointer(val.value_type) && from_fetched(walk, val) || return nothing
    holder, at = constant_field_pointer(ptr)
    if is_result_memory(holder)
        note_held!(walk, holder, at:(at + Int(LLVM.storage_size(walk.mod.datalayout, val.value_type)) - 1))
    else
        # Such as an array that gets the error with `push!`.
        for memory in made_memories(walk, pointed_object(ptr))
            note_held!(walk, memory, ALL_OFFSETS)
        end
    end
    return nothing
end

# Whether `inst` loads a number, or makes one of the bits that it loaded.
reads_number(@nospecialize(inst::LLVM.Value))::Bool =
    isa(inst, LLVM.LoadInst) ? holds_float(inst.value_type) || loads_number_bits(inst) :
    isa(inst, LLVM.BitCastInst) && is_float_data(inst.value_type) && isa(inst.operands[1].value_type, LLVM.IntegerType)

# Whether the program only compares the number `val`, or hands it to functions that write a text about it. The blocks in `dead`
# never return.
function is_number_reported(@nospecialize(val::LLVM.Value), dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        # A whole number that it is rounded to has no derivative.
        (user.parent in dead || isa(user, Union{LLVM.FCmpInst, LLVM.ICmpInst, LLVM.FPToSIInst, LLVM.FPToUIInst})) && continue
        if isa(user, LLVM.StoreInst)
            # Such as the box of a number, which a function of an unknown type gets.
            holder, _ = constant_field_pointer(user.operands[2])
            (is_stack_slot(holder) || is_fresh_object(holder)) && !is_loaded_from(holder) &&
                only_reported(holder, true, dead, Set{LLVM.Value}()) || return false
        elseif isa(user, LLVM.CallInst)
            writes_message(user) || makes_number(user) && is_number_reported(user, dead, seen) || return false
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || is_arithmetic(user) ||
                isa(user, LLVM.InsertValueInst) || isa(user, LLVM.ExtractValueInst)
            is_number_reported(user, dead, seen) || return false
        elseif isa(user, LLVM.RetInst)
            calls = LLVM.CallInst[]
            fn = user.parent.parent
            direct_call_sites!(calls, fn, fn.parent) || return false
            for call in calls
                is_number_reported(call, guaranteed_unreachable(call.parent.parent), seen) || return false
            end
        else
            return false
        end
    end
    return true
end

const NUMBER_OPERATIONS = (
    LLVM.Opcode.FAdd, LLVM.Opcode.FSub, LLVM.Opcode.FMul, LLVM.Opcode.FDiv, LLVM.Opcode.FRem, LLVM.Opcode.FNeg,
    LLVM.Opcode.FPExt, LLVM.Opcode.FPTrunc,
)

is_arithmetic(inst::LLVM.Instruction)::Bool = inst.opcode in NUMBER_OPERATIONS

# Whether `call` only makes a number of others, with a function of LLVM such as `llvm.fabs`, or one of a mathematics library.
function makes_number(call::LLVM.CallInst)::Bool
    callee = call.called_operand
    return is_float_data(call.value_type) && isa(callee, LLVM.Function) &&
        (startswith(callee.name, "llvm.") || is_number_function(callee))
end

# Whether the function loads something from the memory that `ptr` points into, which may be a number.
function is_loaded_from(@nospecialize(ptr::LLVM.Value))::Bool
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.LoadInst) && !holds_pointer(user.value_type) && return true
        (isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)) &&
            is_loaded_from(user) && return true
    end
    return false
end

function follow_fetched_call!(walk::FetchedErrorWalk, call::LLVM.CallInst)::Nothing
    callee = call.called_operand
    has_body = isa(callee, LLVM.Function) && !isempty(callee.blocks)
    (has_body ? is_declared_inactive(callee) : is_inactive_call(call)) && return nothing
    writes_message(call) && return nothing
    is_block_copy(call) && return follow_fetched_copy!(walk, call)
    operands = rule_dispatch_operands(call)
    if operands !== nothing
        asks_about_object(call) && return nothing
        for i in first(operands):length(call.arguments)
            arg = call.arguments[i]
            arg.value_type == object_type() && from_fetched(walk, arg) && push!(walk.handed, (call, arg))
        end
        return nothing
    end
    has_body || return note_foreign_reads!(walk, call)
    returns_exceptions(callee) && return nothing
    if custom_rule_callee(callee)
        for arg in call.arguments
            if arg.value_type == object_type()
                from_fetched(walk, arg) && push!(walk.handed, (call, arg))
            elseif !isempty(held_parts(walk, arg))
                note_read_memory!(walk, call, arg)
            end
        end
        return nothing
    end
    passed = Vector{UnitRange{Int}}[]
    for arg in call.arguments
        push!(passed, held_parts(walk, arg))
    end
    all(isempty, passed) && return nothing
    callee = fetched_callee!(walk, call)
    for (i, ranges) in enumerate(passed)
        i <= length(callee.parameters) || break
        for range in ranges
            note_held!(walk, callee.parameters[i], range)
        end
    end
    return note_result!(walk, call, callee)
end

# The offsets from `ptr` at which there is a part of a fetched error. All if `ptr` is one itself.
function held_parts(walk::FetchedErrorWalk, @nospecialize(ptr::LLVM.Value))::Vector{UnitRange{Int}}
    ranges = UnitRange{Int}[]
    isa(ptr.value_type, LLVM.PointerType) || return ranges
    from_fetched(walk, ptr) && return push!(ranges, ALL_OFFSETS)
    holder, at = constant_field_pointer(ptr)
    for range in get(walk.held, holder, UnitRange{Int}[])
        last(range) >= at && push!(ranges, max(first(range) - at, 0):last(moved_range(range, -at)))
    end
    return ranges
end

# The function that `call` of a helper with a fetched error should call. If the program calls the helper elsewhere, too, that is
# a copy: what the helper reads there is no part of an error.
function fetched_callee!(walk::FetchedErrorWalk, call::LLVM.CallInst)::LLVM.Function
    fn = call.called_operand::LLVM.Function
    fn in values(walk.copies) && return fn
    if !haskey(walk.copies, fn)
        calls = LLVM.CallInst[]
        # The program calls `primalf` from outside, too.
        fn != walk.primalf && direct_call_sites!(calls, fn, walk.mod) && length(calls) == 1 && return fn
        copied = walk.copies[fn] = copy_checked_callee(fn, "a check of what comes from a fetched error is only for one caller")
        # The walk of a function that it calls may be done.
        for bb in copied.blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function) && note_result!(walk, inst, inst.called_operand)
        end
        push!(walk.todo, copied)
    end
    copied = walk.copies[fn]
    call.called_function = copied
    return copied
end

# Note where `copy` puts a part of a fetched error, such as an immutable error that the function returns, or a part of an array
# that it only wants to print.
function follow_fetched_copy!(walk::FetchedErrorWalk, copy::LLVM.CallInst)::Nothing
    from = copy.arguments[2]
    ranges = held_parts(walk, from)
    isempty(ranges) && return nothing
    holder, at = constant_field_pointer(copy.arguments[1])
    size = copied_bytes(copy)
    if is_result_memory(holder)
        for range in ranges
            part = moved_range(range, at)
            size === nothing || (part = first(part):min(last(part), at + size - 1))
            isempty(part) || note_held!(walk, holder, part)
        end
    else
        made = made_memories(walk, addressed_object(copy.arguments[1]))
        for memory in made
            note_held!(walk, memory, ALL_OFFSETS)
        end
        isempty(made) && note_read_memory!(walk, copy, from)
    end
    return nothing
end

# The memory that the function makes which `object` can be, or the array that the function makes and that has it. Julia 1.12 makes
# none for an empty array, but takes that which all such arrays share. None if it can also be something else.
function made_memories(
        walk::FetchedErrorWalk, object::Union{Nothing, LLVM.Value}, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Vector{LLVM.Value}
    made = LLVM.Value[]
    object === nothing && return made
    todo = LLVM.Value[object]
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        if isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
            append!(todo, merged_values(val))
        elseif is_made_memory(val)
            push!(made, val)
        elseif isa(val, LLVM.LoadInst)
            array = pointed_object(val.operands[1])
            array !== nothing && owns_memory(walk, array, seen) || return empty!(made)
            push!(made, array)
        elseif !is_shared_empty(val)
            return empty!(made)
        end
    end
    return made
end

# Whether the function makes the array `val`, and all the memory that it puts there itself. Else the array can share it with
# another one, such as the result of `reshape`.
function owns_memory(walk::FetchedErrorWalk, val::LLVM.Value, seen::Set{LLVM.Value})::Bool
    is_fresh_object(val) || return false
    for entry in slot_entries(walk, val)
        entry.copied && return false
        entry.from.value_type == object_type() && !(entry.from in seen) || continue
        is_shared_empty(entry.from) || !isempty(made_memories(walk, entry.from, seen)) || return false
    end
    return true
end

# Whether `val` is the memory that all empty arrays of a type share, or an address in it.
function is_shared_empty(@nospecialize(val::LLVM.Value))::Bool
    isa(val, LLVM.Constant) || return false
    while isa(val, LLVM.ConstantExpr) && val.opcode in (LLVM.Opcode.GetElementPtr, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.BitCast)
        val = val.operands[1]
    end
    known, object = absint(val, enzyme_context())
    return known && is_memory_object(object) && isempty(object)
end

# Functions that compare an object, or ask for its type or size or for a part of it (`PART_FUNCTIONS`). What they return has no
# derivative, or is followed itself.
const OBJECT_QUERIES = (
    length, size, axes, ndims, eltype, isempty, keys, eachindex, typeof, isa, nameof, ===, ==, !=, <, <=, >, >=, isequal, isless,
    isnan, isfinite, isinf, iszero, isone, signbit,
)

# Whether `call` calls one of these by a method that Julia looks up at run time.
function asks_about_object(call::LLVM.CallInst)::Bool
    reads_part(call) && runtime_callee_name(call) != "jl_apply_generic" && return true
    operands = dynamic_call_operands(call)
    operands === nothing && return false
    known, fn = absint(call.arguments[first(operands)], enzyme_context())
    known || return false
    for f in PART_FUNCTIONS
        fn === f && return true
    end
    for f in OBJECT_QUERIES
        fn === f && return true
    end
    return false
end

# Note that `inst` reads the memory at `ptr`, which is a part of a fetched error. Often only the array there knows if it has numbers.
function note_read_memory!(walk::FetchedErrorWalk, inst::LLVM.CallInst, ptr::LLVM.Value)::Nothing
    haskey(inst.metadata, COPY_WITHOUT_DERIVATIVE) && return nothing
    parts = listed_parts(inst)
    if isempty(parts)
        object = addressed_object(ptr)
        object === nothing || push!(walk.handed, (inst, object))
    elseif holds_number_at(parts, 0, typemax(Int), false)
        walk.reads[inst] = ptr
    end
    return nothing
end

# Note the memory of a fetched error that `call` may read, a call of code from outside of Julia, such as BLAS.
function note_foreign_reads!(walk::FetchedErrorWalk, call::LLVM.CallInst)::Nothing
    name = public_runtime_name(called_function_name(call))
    (startswith(name, "jl_") || startswith(name, "julia.") || startswith(name, "llvm.")) && return nothing
    for arg in call.arguments
        ty = arg.value_type
        (isa(ty, LLVM.PointerType) ? ty != object_type() : is_integer_address(arg)) || continue
        isempty(held_parts(walk, arg)) && !from_fetched(walk, arg) || note_read_memory!(walk, call, arg)
    end
    return nothing
end

# Whether the integer `val` is an address. Julia 1.10 hands a `Ptr` to other code as one.
function is_integer_address(@nospecialize(val::LLVM.Value))::Bool
    isa(val, LLVM.PtrToIntInst) && return true
    isa(val, LLVM.LoadInst) && return constant_field_pointer(val.operands[1])[2] == 0
    return is_sum(val) && (is_integer_address(val.operands[1]) || is_integer_address(val.operands[2]))
end

is_sum(@nospecialize(val::LLVM.Value))::Bool = isa(val, LLVM.Instruction) && val.opcode in (LLVM.Opcode.Add, LLVM.Opcode.Sub)

# As `pointed_object`, but `val` may be an address that Julia computed as an integer.
function addressed_object(@nospecialize(val::LLVM.Value))::Union{Nothing, LLVM.Value}
    if isa(val.value_type, LLVM.PointerType)
        object = pointed_object(val)
        object === nothing || return object
        val = first(constant_field_pointer(val))
        while isa(val, LLVM.GetElementPtrInst)
            val = first(constant_field_pointer(val.operands[1]))
        end
    end
    if isa(val, LLVM.IntToPtrInst) || isa(val, LLVM.PtrToIntInst)
        return addressed_object(val.operands[1])
    elseif isa(val, LLVM.LoadInst) && isa(val.value_type, LLVM.IntegerType)
        return pointed_object(val.operands[1])
    elseif is_sum(val)
        object = addressed_object(val.operands[1])
        return object === nothing ? addressed_object(val.operands[2]) : object
    end
    return nothing
end

# What the function puts into `range` of a stack slot or of an object that it made: the value, or where it copies it from.
struct SlotEntry
    inst::LLVM.Instruction
    from::LLVM.Value
    range::UnitRange{Int}
    copied::Bool
end

slot_entries(walk::FetchedErrorWalk, slot::LLVM.Value)::Vector{SlotEntry} =
    add_slot_entries!(SlotEntry[], slot, 0, walk.mod.datalayout)

function add_slot_entries!(
        entries::Vector{SlotEntry}, @nospecialize(ptr::LLVM.Value), offset::Int, dl::LLVM.DataLayout,
    )::Vector{SlotEntry}
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            add_slot_entries!(entries, user, offset, dl)
        elseif isa(user, LLVM.GetElementPtrInst)
            by = constant_gep_offset(user)
            by === nothing || add_slot_entries!(entries, user, offset + by, dl)
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr
            val = user.operands[1]
            push!(entries, SlotEntry(user, val, offset:(offset + Int(LLVM.storage_size(dl, val.value_type)) - 1), false))
        elseif isa(user, LLVM.CallInst) && is_block_copy(user) && user.arguments[1] == ptr
            size = copied_bytes(user)
            push!(entries, SlotEntry(user, user.arguments[2], offset:(size === nothing ? typemax(Int) : offset + size - 1), true))
        end
    end
    return entries
end

from_fetched(walk::FetchedErrorWalk, @nospecialize(val::LLVM.Value))::Bool = fetched_kind(walk, val) & FROM_ERROR != 0

# Whether `val` is the list of errors, one of them or a part of one, or points into that (`FROM_ERROR`), or something else
# (`FROM_ELSEWHERE`). It can be both, but 0 if the walk already met it, and for null.
function fetched_kind(walk::FetchedErrorWalk, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())::UInt8
    ranges = get(walk.held, val, nothing)
    ranges !== nothing && ALL_OFFSETS in ranges && return held_kind(walk, val)
    val in seen && return 0x00
    push!(seen, val)
    if is_same_part(val)
        return fetched_kind(walk, val.operands[1], seen)
    elseif isa(val, LLVM.LoadInst)
        holder, at = constant_field_pointer(val.operands[1])
        loaded = at:(at + Int(LLVM.storage_size(walk.mod.datalayout, val.value_type)) - 1)
        for range in get(walk.held, holder, UnitRange{Int}[])
            isempty(intersect(range, loaded)) || return held_kind(walk, holder)
        end
        return is_result_memory(holder) ? FROM_ELSEWHERE : fetched_kind(walk, val.operands[1], seen)
    elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        kind = 0x00
        for part in merged_values(val)
            kind |= fetched_kind(walk, part, seen)
        end
        return kind
    elseif isa(val, LLVM.InsertValueInst)
        kind = fetched_kind(walk, val.operands[1], seen)
        return holds_pointer(val.operands[2].value_type) ? kind | fetched_kind(walk, val.operands[2], seen) : kind
    elseif is_sum(val)
        kind = fetched_kind(walk, val.operands[1], seen)
        return kind & FROM_ERROR != 0 ? kind : fetched_kind(walk, val.operands[2], seen)
    elseif isa(val, LLVM.CallInst)
        met = false
        for arg in part_sources(val)
            kind = fetched_kind(walk, arg, seen)
            kind & FROM_ERROR != 0 && return kind
            met |= kind == 0x00
        end
        met && return 0x00
    elseif isa(val, LLVM.Constant)
        (isa(val, LLVM.UndefValue) || isa(val, LLVM.PoisonValue) || LLVM.isnull(val) || is_shared_empty(val)) && return 0x00
    end
    return FROM_ELSEWHERE
end

held_kind(walk::FetchedErrorWalk, holder::LLVM.Value)::UInt8 = holder in walk.mixed ? FROM_ERROR | FROM_ELSEWHERE : FROM_ERROR

# Whether `val` is its first operand in another form, or points into the same object.
is_same_part(@nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
    isa(val, LLVM.ExtractValueInst) || isa(val, LLVM.FreezeInst) || isa(val, LLVM.IntToPtrInst) || isa(val, LLVM.PtrToIntInst)

# The functions of Julia that put objects into a new tuple or struct.
const OBJECT_BUILDERS = ("jl_f_tuple", "jl_new_structv")

# The arguments of `call` of which it may return a part or a copy, or an address in one.
function part_sources(call::LLVM.CallInst)::Vector{LLVM.Value}
    sources = LLVM.Value[]
    name = called_function_name(call)
    inside = pointer_into(call)
    if inside !== nothing
        push!(sources, inside)
        # The address may come from memory that is no object.
        name == "julia.gc_loaded" && push!(sources, call.arguments[1])
        return sources
    end
    if runtime_callee_name(call) in OBJECT_BUILDERS
        return append!(sources, call.arguments[3:end])
    elseif rule_dispatch_operands(call) !== nothing || name in BUILTIN_CALLS
        reads_part(call) && asks_about_object(call) || return sources
    elseif !(reads_part(call) || name in ARRAY_COPIES || public_runtime_name(name) == "jl_reshape_array" || is_address_call(call))
        return sources
    end
    for arg in call.arguments
        isa(arg, LLVM.Constant) || !isa(arg.value_type, LLVM.PointerType) || push!(sources, arg)
    end
    return sources
end

# Find the values that can be something else than a part of an error, and check where a part gets there.
function note_mixed!(walk::FetchedErrorWalk)::Nothing
    found = true
    while found
        found = false
        for val in keys(walk.held)
            val in walk.mixed && continue
            if is_made_memory(val) && is_written_elsewhere(val)
                push!(walk.mixed, val)
                found = true
                continue
            end
            for (_, from) in held_sources(walk, val)
                (haskey(walk.held, from) ? held_kind(walk, from) : fetched_kind(walk, from)) & FROM_ELSEWHERE == 0 && continue
                push!(walk.mixed, val)
                found = true
                break
            end
        end
    end
    for val in walk.mixed, (inst, from) in held_sources(walk, val)
        from_fetched(walk, from) || continue
        if isa(inst, LLVM.CallInst) && is_block_copy(inst)
            # After a copy of several references, such as those to the arrays in a struct, nothing tells where they come from.
            any(holds_reference, listed_parts(inst)) ? (walk.reads[inst] = from) : note_read_memory!(walk, inst, from)
        elseif has_objects(from.value_type)
            push!(walk.merged, (inst, from))
        end
    end
    return nothing
end

holds_reference(part::Tuple{String, Int})::Bool = startswith(first(part), "Pointer")

# What a value in `walk.held` can be, or what the program puts into the memory there, each with the instruction that does.
function held_sources(walk::FetchedErrorWalk, val::LLVM.Value)::Vector{Tuple{LLVM.Instruction, LLVM.Value}}
    sources = Tuple{LLVM.Instruction, LLVM.Value}[]
    fn = isa(val, LLVM.Argument) ? val.parent : val.parent.parent
    ranges = walk.held[val]
    if isa(val, LLVM.Argument) && !is_result_slot(val)
        calls = LLVM.CallInst[]
        direct_call_sites!(calls, fn, walk.mod)
        for call in calls
            arg = call.arguments[LLVM.index(val)]
            # The memory that it points to, if that only has some parts.
            push!(sources, (call, ALL_OFFSETS in ranges ? arg : held_memory(walk, arg)))
        end
    elseif isa(val, LLVM.CallInst) && !is_made_memory(val) && !is_stack_slot(val)
        callee = val.called_operand
        isa(callee, LLVM.Function) && !returns_exceptions(callee) || return sources
        for bb in callee.blocks
            ret = bb.terminator
            isa(ret, LLVM.RetInst) && push!(sources, (ret, ret.operands[1]))
        end
    else
        for entry in slot_entries(walk, val)
            for range in ranges
                isempty(intersect(range, entry.range)) && continue
                push!(sources, (entry.inst, entry.copied ? held_memory(walk, entry.from) : entry.from))
                break
            end
        end
        # What a function that the program calls puts there.
        for u in val.uses
            call = u.user
            isa(call, LLVM.CallInst) && differentiates_body(call.called_operand) || continue
            for (i, param) in enumerate(call.called_operand.parameters)
                call.arguments[i] == val && is_result_slot(param) && (param in walk.mixed || !haskey(walk.held, param)) &&
                    push!(sources, (call, param))
            end
        end
        is_made_memory(val) || return sources
        for bb in fn.blocks, inst in bb.instructions
            if isa(inst, LLVM.StoreInst)
                first(constant_field_pointer(inst.operands[2])) != val && pointed_object(inst.operands[2]) == val &&
                    push!(sources, (inst, inst.operands[1]))
            elseif isa(inst, LLVM.CallInst) && is_block_copy(inst)
                first(constant_field_pointer(inst.arguments[1])) != val && addressed_object(inst.arguments[1]) == val &&
                    push!(sources, (inst, inst.arguments[2]))
            end
        end
    end
    return sources
end

# Whether other code may write into `memory`, which the function makes: a call gets it, or memory that the function did not make.
function is_written_elsewhere(memory::LLVM.Value)::Bool
    todo = LLVM.Value[memory]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        ptr = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.StoreInst)
                user.operands[1] == ptr || continue
                holder = pointed_object(user.operands[2])
                holder !== nothing && is_fresh_object(holder) || return true
                push!(todo, holder)
            elseif isa(user, LLVM.CallInst)
                if pointer_into(user) == ptr || runtime_callee_name(user) in OBJECT_BUILDERS
                    push!(todo, user)
                elseif may_write_into(user, ptr)
                    return true
                end
            elseif is_same_part(user) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) ||
                    isa(user, LLVM.LoadInst) && isa(user.value_type, LLVM.PointerType) && user.value_type != object_type()
                # A pointer that is no object is the address of the elements.
                push!(todo, user)
            end
        end
    end
    return false
end

# Whether `call` may write something else into the memory at `ptr` than what the walk sees: block copies. That a function only reads
# the object `ptr` says nothing of the elements, if it is an array.
function may_write_into(call::LLVM.CallInst, ptr::LLVM.Value)::Bool
    is_block_copy(call) && return false
    callee = call.called_operand
    if isa(callee, LLVM.Function) && !isempty(callee.blocks)
        # A function that the user declared inactive can still fill an array.
        mi, _ = enzyme_custom_extract_mi(callee, false)
        isa(mi, Core.MethodInstance) && is_message_method(mi) && return false
        attrs = callee.function_attributes
        (is_readonly(callee) || is_marked_readonly(attrs) || haskey(attrs, :noreturn)) && return false
        ptr.value_type == object_type() && return ptr in call.arguments
        for (i, arg) in enumerate(call.arguments)
            arg == ptr && i <= length(callee.parameters) || continue
            haskey(callee.parameter_attributes[i], :readonly) || haskey(callee.parameter_attributes[i], :readnone) || return true
        end
        return false
    end
    writes_message(call) && return false
    name = public_runtime_name(called_function_name(call))
    # Such as `setfield!`.
    (dynamic_call_operands(call) !== nothing || name in BUILTIN_CALLS) && return !asks_about_object(call)
    name in REFERENCE_COPIES && return true
    return !(startswith(name, "jl_") || startswith(name, "julia.") || startswith(name, "llvm."))
end

# The stack slot or object that `ptr` points into if the walk knows what it has, or `ptr`.
function held_memory(walk::FetchedErrorWalk, @nospecialize(ptr::LLVM.Value))::LLVM.Value
    holder, _ = constant_field_pointer(ptr)
    return haskey(walk.held, holder) ? holder : ptr
end

# An `i1` that says whether the memory at `ptr` has a part of a fetched error, which it only has at some offsets. It is false if
# the memory can have something else, too: `note_mixed!` checks what gets there.
function memory_flag(walk::FetchedErrorWalk, ptr::LLVM.Value)::LLVM.Value
    holder = held_memory(walk, ptr)
    return LLVM.ConstantInt(LLVM.Int1Type(), haskey(walk.held, holder) && !(holder in walk.mixed))
end

# An `i1` that says whether `val` comes from a fetched error in this run.
function fetched_flag!(
        walk::FetchedErrorWalk, B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), flags::Dict{LLVM.Value, LLVM.Value},
    )::LLVM.Value
    i1 = LLVM.Int1Type()
    kind = fetched_kind(walk, val)
    kind == FROM_ERROR | FROM_ELSEWHERE || return LLVM.ConstantInt(i1, kind == FROM_ERROR)
    haskey(flags, val) && return flags[val]
    if isa(val, LLVM.PHIInst)
        position!(B, LLVM.before(first(val.parent.instructions)))
        flag = flags[val] = phi!(B, i1)
        incoming = Tuple{LLVM.Value, LLVM.BasicBlock}[]
        for (part, bb) in val.incoming
            push!(incoming, (fetched_flag!(walk, B, part, flags), bb))
        end
        append!(flag.incoming, incoming)
        return flag
    elseif isa(val, LLVM.SelectInst)
        chosen = fetched_flag!(walk, B, val.operands[2], flags)
        other = fetched_flag!(walk, B, val.operands[3], flags)
        position!(B, LLVM.after(val))
        flag = select!(B, val.operands[1], chosen, other)
    elseif is_tested_object(walk, val)
        if isa(val, LLVM.Argument)
            at = first(first(val.parent.blocks).instructions)
            while isa(at, LLVM.AllocaInst)
                at = LLVM.Instruction(LLVM.API.LLVMGetNextInstruction(at))
            end
            position!(B, LLVM.before(at))
        else
            position!(B, LLVM.after(val))
        end
        flag = LLVM.ConstantInt(i1, 0)
        for object in held_objects(B, val)
            found = call_origin_test!(B, origin_test!(walk.mod, FETCHED_ERROR, is_fetched_error), LLVM.Value[object, object])
            flag = or!(B, flag, found)
        end
    elseif is_same_part(val) || isa(val, LLVM.LoadInst)
        flag = fetched_flag!(walk, B, val.operands[1], flags)
    elseif isa(val, LLVM.InsertValueInst) || is_sum(val)
        flag = fetched_flag!(walk, B, val.operands[1], flags)
        other = fetched_flag!(walk, B, val.operands[2], flags)
        position!(B, LLVM.after(val))
        flag = or!(B, flag, other)
    else
        flag = LLVM.ConstantInt(i1, 0)
        sources = isa(val, LLVM.CallInst) ? part_sources(val) : LLVM.Value[]
        for arg in sources
            from_fetched(walk, arg) || continue
            other = fetched_flag!(walk, B, arg, flags)
            # The operands of an `or` have to come before it.
            position!(B, LLVM.before(val))
            flag = or!(B, flag, other)
        end
    end
    return flags[val] = flag
end

# Whether the type of the object `val` has to tell if it is a fetched error: it is the argument or the result of a call, or
# comes from memory, which can have something else, too.
function is_tested_object(walk::FetchedErrorWalk, @nospecialize(val::LLVM.Value))::Bool
    has_objects(val.value_type) || return false
    # What the function puts into memory that it makes is checked there (`note_mixed!`), and the memory may have no value yet.
    val in walk.mixed && return !is_made_memory(val)
    objects = LLVM.Value[]
    if isa(val, LLVM.LoadInst)
        holder, _ = constant_field_pointer(val.operands[1])
        holder in walk.mixed && !(ALL_OFFSETS in walk.held[holder]) && return true
        object = pointed_object(val.operands[1])
        object === nothing || push!(objects, object)
    elseif isa(val, LLVM.CallInst)
        append!(objects, part_sources(val))
    end
    for object in objects, memory in made_memories(walk, object)
        memory in walk.mixed && return true
    end
    return false
end

# Whether `ty` is that of a `Union` that a function returns: the object or the address of a plain value, and the type index.
is_boxed_union(@nospecialize(ty::LLVM.LLVMType))::Bool =
    isa(ty, LLVM.StructType) && length(ty.elements) == 2 && ty.elements[1] == object_type() && ty.elements[2] == LLVM.Int8Type()

# Whether `ty` is that of an object, or of a small struct or tuple with some that a function returns by value.
function has_objects(@nospecialize(ty::LLVM.LLVMType))::Bool
    isa(ty, LLVM.ArrayType) && return has_objects(ty.element_type)
    isa(ty, LLVM.StructType) || return ty == object_type()
    for member in ty.elements
        has_objects(member) && return true
    end
    return false
end

# The objects in `val`. That of a returned `Union` is null if it has a plain value.
held_objects(B::LLVM.IRBuilder, val::LLVM.Value)::Vector{LLVM.Value} = add_held_objects!(LLVM.Value[], B, val)

function add_held_objects!(objects::Vector{LLVM.Value}, B::LLVM.IRBuilder, val::LLVM.Value)::Vector{LLVM.Value}
    ty = val.value_type
    if ty == object_type()
        push!(objects, val)
    elseif is_boxed_union(ty)
        i8 = LLVM.Int8Type()
        box = and!(B, extract_value!(B, val, 1), LLVM.ConstantInt(i8, 0x80))
        push!(objects, select!(B, icmp!(B, LLVM.IntPredicate.NE, box, LLVM.ConstantInt(i8, 0)), extract_value!(B, val, 0), no_object()))
    elseif has_objects(ty)
        for i in 1:(isa(ty, LLVM.ArrayType) ? Int(ty.length) : length(ty.elements))
            has_objects(isa(ty, LLVM.ArrayType) ? ty.element_type : ty.elements[i]) || continue
            add_held_objects!(objects, B, extract_value!(B, val, i - 1))
        end
    end
    return objects
end

const FETCHED_ERROR = "enzymejl_fetched_error"

# Whether `part` is an error, a list of `current_exceptions()` or an entry of one, or an array or its memory with one.
function is_fetched_error(@nospecialize(part), @nospecialize(_))::Bool
    is_error_object(part) && return true
    (isa(part, Array) || is_memory_object(part)) && !isbitstype(eltype(part)) || return false
    for i in eachindex(part)
        isassigned(part, i) && is_error_object(part[i]) && return true
    end
    return false
end

is_error_object(@nospecialize(part))::Bool =
    isa(part, Exception) || isa(part, Base.ExceptionStack) || isa(part, NamedTuple{(:exception, :backtrace)}) ||
    isa(part, Vector{Union{Ptr{Nothing}, Base.InterpreterIP}})

# Call `check` for `part`, of which the code does not know the type, if `flag` is true.
function call_part_check!(B::LLVM.IRBuilder, flag::LLVM.Value, part::LLVM.Value, @nospecialize(check))::Nothing
    mod = B.insert_block.parent.parent
    name = string("enzymejl_", String(invoke(nameof, Tuple{Function}, check)::Symbol))
    FT = LLVM.FunctionType(LLVM.VoidType(), [LLVM.Int1Type(), object_type()])
    if !haskey(mod.functions, name)
        fn = LLVM.Function(mod, name, FT)
        fn.linkage = LLVM.Linkage.Internal
        push!(fn.function_attributes, EnumAttribute(:noinline))
        push!(fn.function_attributes, StringAttribute("enzyme_inactive"))
        entry, checks, done = LLVM.BasicBlock(fn, "entry"), LLVM.BasicBlock(fn, "checks"), LLVM.BasicBlock(fn, "done")
        @dispose inner = LLVM.IRBuilder() begin
            position!(inner, LLVM.at_end(entry))
            reinsert_gcmarker!(fn, inner)
            given, object = fn.parameters
            br!(inner, and!(inner, given, icmp!(inner, LLVM.IntPredicate.NE, object, no_object())), checks, done)
            position!(inner, LLVM.at_end(checks))
            emit_apply_generic!(inner, LLVM.Value[unsafe_to_llvm(inner, check), object])
            br!(inner, done)
            position!(inner, LLVM.at_end(done))
            ret!(inner)
        end
    end
    for object in held_objects(B, part)
        call!(B, FT, mod.functions[name], LLVM.Value[flag, object])
    end
    return nothing
end

# Raise if `part`, which a function gets that is only known now, is a number or an array of numbers that a fetched error held. The
# error itself may go to any function, such as one that logs it.
function check_fetched_part(@nospecialize(part))::Nothing
    T = typeof(part)
    E = stored_type(T)
    (T <: AbstractFloat || E !== nothing && has_own_number(E) || E === nothing && !(T <: Exception) && isbitstype(T) && has_own_number(T)) &&
        raise_caught_read()
    return nothing
end

# The same where `part` gets to a place that can also have something else. After that, only an error can be told from it.
function check_merged_part(@nospecialize(part))::Nothing
    check_fetched_part(part)
    !is_fetched_error(part, nothing) && holds_or_leads_to_numbers(typeof(part)) && raise_caught_read()
    return nothing
end
