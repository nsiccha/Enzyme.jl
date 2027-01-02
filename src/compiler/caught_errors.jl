# Numbers with a derivative that a program stores through an error that it caught (repair
# `caught_error_storage`).
#
# An error can hold data of the function that threw it: a `BoundsError` has the array that was indexed.
# The error has no shadow, so Enzyme takes what a `catch` block reads from it for constant, and a dynamic
# call that gets the error, such as `e.a` with `e::Any`, returns a shadow that nothing else uses. The
# derivative of a number that is stored there was lost without an error, although the function may read
# the same array under another name.

"""
    CaughtErrorWalk

What `mark_caught_error_stores!` has found in `mod` for `primalf`, the function to differentiate.

- `todo`: values to follow.
- `origins`: the values that may point into what an error leads to. Each has its origin, an object that leads to
  that memory and is available where the value is: the error, or a value of this function of which only libEnzyme
  can say whether it has a shadow, such as an argument (`own`). `nothing`: there is no such object, so what
  libEnzyme says about the value itself decides.
- `own`: the values that are their own origin, other than the errors.
- `given`: the constant arguments of the function to differentiate that a dynamic call says come from an error.
- `noted`: the other arguments of which such a call says it (`ONLY_CAUGHT_DATA`), and what is taken from one that is
  no object, such as the array in a view.
- `holders`: memory of the program that has such a value in it, such as a stack slot.
- `held`: the values that are stored in such memory.
- `merges`: phis and selects among the values, each with the one that merges the origins.
- `stores`: the instructions that may write there, each with the pointer.
- `operands`: the dynamic calls that get such a value, or an object that holds one, such as a view, each with the
  index of the argument. The object that is called counts as one, as a closure holds what it captures.
- `copies`: the copies of functions for the calls that hand them such a value, and `budget`: how many instructions
  further ones may have (`caught_callee!`).
"""
struct CaughtErrorWalk
    mod::LLVM.Module
    primalf::LLVM.Function
    todo::Vector{LLVM.Value}
    origins::Dict{LLVM.Value, Union{Nothing, LLVM.Value}}
    own::Set{LLVM.Value}
    given::Set{LLVM.Value}
    noted::Set{LLVM.Value}
    holders::Set{LLVM.Value}
    held::Dict{LLVM.Value, Vector{LLVM.Value}}
    merges::Vector{Tuple{LLVM.Instruction, LLVM.Instruction}}
    stores::Vector{Tuple{LLVM.Instruction, LLVM.Value}}
    operands::Vector{Tuple{LLVM.CallInst, Int}}
    copies::Dict{LLVM.Function, LLVM.Function}
    budget::Base.RefValue{Int}
end
CaughtErrorWalk(mod::LLVM.Module, primalf::LLVM.Function) = CaughtErrorWalk(
    mod, primalf, LLVM.Value[], Dict{LLVM.Value, Union{Nothing, LLVM.Value}}(), Set{LLVM.Value}(), Set{LLVM.Value}(), Set{LLVM.Value}(),
    Set{LLVM.Value}(), Dict{LLVM.Value, Vector{LLVM.Value}}(), Tuple{LLVM.Instruction, LLVM.Instruction}[], Tuple{LLVM.Instruction, LLVM.Value}[],
    Tuple{LLVM.CallInst, Int}[], Dict{LLVM.Function, LLVM.Function}(), Ref(-1),
)

object_type()::LLVM.PointerType = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
no_object()::LLVM.Constant = LLVM.null(object_type())

# Runtime functions that `julia.call` calls to write into the object that they get first.
const OBJECT_WRITERS = (
    "jl_f_setfield", "jl_f_swapfield", "jl_f_modifyfield", "jl_f_replacefield", "jl_f_setfieldonce", "jl_f_arrayset",
    "jl_f_memoryrefset", "jl_f_memoryrefswap", "jl_f_memoryrefmodify", "jl_f_memoryrefreplace", "jl_f_memoryrefsetonce",
)

function follow_caught!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(origin::Union{Nothing, LLVM.Value}),
    )::Nothing
    holds_pointer(val.value_type) || return nothing
    origin === nothing && val.value_type == object_type() && (origin = val)
    if haskey(walk.origins, val)
        origin_rank(walk, val, origin) > origin_rank(walk, val, walk.origins[val]) || return nothing
        delete!(walk.own, val)
    end
    origin == val && push!(walk.own, val)
    walk.origins[val] = origin
    push!(walk.todo, val)
    return nothing
end

function follow_error!(walk::CaughtErrorWalk, error::LLVM.Instruction)::Nothing
    walk.origins[error] = error
    push!(walk.todo, error)
    return nothing
end

# The function that `call` calls, which gets something that may come from an error: a copy that only such calls call,
# if others call it, too. Nothing in the function tells one from the other: a helper may write into a copy of an array
# in one call and into an array of the program, which the error holds as well, in another.
function caught_callee!(walk::CaughtErrorWalk, call::LLVM.CallInst)::LLVM.Function
    fn = call.called_operand::LLVM.Function
    if fn in values(walk.copies)
        follow_returned!(walk, call, fn)
        return fn
    end
    copied = get(walk.copies, fn, nothing)
    if copied === nothing
        calls = LLVM.CallInst[]
        # The program calls `primalf` from outside, too.
        fn != walk.primalf && direct_call_sites!(calls, fn, walk.mod) && length(calls) == 1 && return fn
        if walk.budget[] < 0
            walk.budget[] = max(sum(instruction_count, walk.mod.functions; init = 0), READONLY_COPY_FLOOR)
        end
        size = instruction_count(fn)
        size > walk.budget[] && return fn
        walk.budget[] -= size
        copied = walk.copies[fn] = copy_caught_callee!(walk, fn)
    end
    call.called_function = copied
    follow_returned!(walk, call, copied)
    return copied
end

# Follow what `call` gets from `called`, a function whose walk may be done.
function follow_returned!(walk::CaughtErrorWalk, call::LLVM.CallInst, called::LLVM.Function)::Nothing
    for (i, param) in enumerate(called.parameters)
        param in walk.holders && follow_holder!(walk, call.arguments[i])
    end
    for block in called.blocks
        ret = block.terminator
        isa(ret, LLVM.RetInst) && length(ret.operands) == 1 && haskey(walk.origins, ret.operands[1]) &&
            follow_caught!(walk, call, nothing)
    end
    return nothing
end

# A copy of `fn` that gets checks which its other callers do not need. So the copy cannot be shared, for that `reason`.
function copy_checked_callee(fn::LLVM.Function, reason::String)::LLVM.Function
    # Both functions stay in the module, so its debug information is copied too.
    copied = LLVM.clone(fn; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    copied.linkage = LLVM.Linkage.Internal
    withdraw_shared_callee!(copied, reason)
    return copied
end

function copy_caught_callee!(walk::CaughtErrorWalk, fn::LLVM.Function)::LLVM.Function
    copied = copy_checked_callee(fn, "a check of what comes from a caught error needs the activity of its caller")
    # The walk of `fn` may have begun.
    merged = LLVM.Instruction[]
    for block in copied.blocks, inst in block.instructions
        is_merged_origin(inst) && push!(merged, inst)
    end
    for inst in merged
        LLVM.replace_uses!(inst, no_object())
        LLVM.erase!(inst)
    end
    for read in caught_exception_reads(walk.mod)
        read.parent.parent == copied && follow_error!(walk, read)
    end
    # So may the walk of a function that it calls be done.
    for block in copied.blocks, inst in block.instructions
        isa(inst, LLVM.CallInst) && differentiates_body(inst.called_operand) && follow_returned!(walk, inst, inst.called_operand)
    end
    return copied
end

# An origin that is found later replaces one that says less: none, or a value of which only libEnzyme can say
# whether it has a shadow.
function origin_rank(walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(origin::Union{Nothing, LLVM.Value}))::Int
    origin === nothing && return 0
    return origin == val || origin in walk.own ? 1 : 2
end

# Follow `val`, a pointer that was converted to an integer.
function follow_address!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(origin::Union{Nothing, LLVM.Value}),
    )::Nothing
    haskey(walk.origins, val) && (origin === nothing || walk.origins[val] !== nothing) && return nothing
    walk.origins[val] = origin
    for u in val.uses
        user = u.user
        if isa(user, LLVM.IntToPtrInst)
            follow_caught!(walk, user, origin)
        elseif isa(user, LLVM.CallInst) && differentiates_body(user.called_operand)
            called = caught_callee!(walk, user)
            for (i, op) in enumerate(user.arguments)
                op == val && i <= length(called.parameters) && follow_address!(walk, called.parameters[i], nothing)
            end
        end
        isa(user, LLVM.CallInst) && writes_address(user, val) && add_caught_store!(walk, user, val)
    end
    return nothing
end

function follow_holder!(walk::CaughtErrorWalk, @nospecialize(ptr::LLVM.Value))::Nothing
    base = first(constant_field_pointer(ptr))
    base in walk.holders && return nothing
    push!(walk.holders, base)
    haskey(walk.origins, base) || push!(walk.todo, base)
    if isa(base, LLVM.LoadInst)
        follow_slot_holders!(walk, base.operands[1])
    elseif isa(base, LLVM.PHIInst)
        for (val, _) in base.incoming
            isa(val, LLVM.Constant) || follow_holder!(walk, val)
        end
    elseif isa(base, LLVM.Argument)
        # The function returns it in memory of its caller.
        fn = base.parent
        i = findfirst(==(base), collect(fn.parameters))::Int
        for u in fn.uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == fn && follow_holder!(walk, call.arguments[i])
        end
    end
    return nothing
end

# The holder is in a stack slot, where Julia puts a variable that is used in a `try` and after it. All that is
# stored there and loaded from there may be the holder.
function follow_slot_holders!(walk::CaughtErrorWalk, @nospecialize(slot::LLVM.Value))::Nothing
    isa(slot, LLVM.AllocaInst) || return nothing
    for u in slot.uses
        user = u.user
        if isa(user, LLVM.LoadInst)
            holds_pointer(user.value_type) && follow_holder!(walk, user)
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == slot
            val = user.operands[1]
            holds_pointer(val.value_type) && !isa(val, LLVM.Constant) && follow_holder!(walk, val)
        end
    end
    return nothing
end

"""
    mark_caught_error_stores!(mod, primalf, args_activity, read_later, runtime_activity)::Nothing

Ask for a check of every store through an error that code in `mod` caught, right before it. The handler
of the check (`check_caught_error_store!`) has the activity analysis: it raises if the number has a
derivative, when the program gets there. A dynamic call says that what it gets from the error may be
read later (`note_read_later!`), so the method that it reaches checks its stores: `read_later` has the parameters
of `primalf` for which such a call has said it, as for `mark_constant_storage!`. libEnzyme may take such an operand
for active, as it does with all that an earlier dynamic call returned. It stays active then, and the call says it if all
the arrays and mutable objects in the operand are part of the error (`caught_operand_share`). If only some are, the method
looks up each one that it writes to: with runtime activity, those of the error have no shadow. Without, it compares them
with the errors that the program handles at the moment (`PARTLY_CAUGHT`).
"""
function mark_caught_error_stores!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE}, read_later::Vector{Pair{Int, Tuple}},
        runtime_activity::Bool,
    )::Nothing
    walk = CaughtErrorWalk(mod, primalf)
    for read in caught_exception_reads(mod)
        follow_error!(walk, read)
    end
    for (n, places) in read_later
        param = primalf.parameters[n]
        constant = args_activity[n] == API.DFT_CONSTANT
        (constant || args_activity[n] == API.DFT_DUP_ARG) || continue
        if places == PARTLY_CAUGHT
            if isa(param.value_type, LLVM.PointerType) && param.value_type != object_type()
                follow_holder!(walk, param)
            else
                follow_caught!(walk, param, nothing)
            end
            continue
        end
        # Such a call says that all that the argument leads to may be read.
        ((), ANY_OFFSET, true) in places || continue
        if param.value_type != object_type()
            # `mark_constant_storage!` checks a constant one.
            constant && continue
            if isa(param.value_type, LLVM.PointerType)
                note_holder!(walk, param)
            else
                push!(walk.noted, param)
                follow_caught!(walk, param, nothing)
            end
            continue
        end
        follow_caught!(walk, param, nothing)
        push!(constant ? walk.given : walk.noted, param)
    end
    while !isempty(walk.todo)
        val = pop!(walk.todo)
        # The walk adds uses of its own.
        for user in LLVM.Value[u.user for u in val.uses]
            haskey(walk.origins, val) ? follow_caught_use!(walk, val, user, walk.origins[val]) : follow_holder_use!(walk, val, user)
        end
    end
    isempty(walk.noted) || add_noted_loads!(walk)
    set_merged_origins!(walk)
    add_callers_stores!(walk)
    checked = Set{LLVM.Function}()
    # The walk can copy a helper that catches exceptions of its own.
    check_caught_reads!(caught_exception_reads(mod), checked)
    check_fetched_reads!(mod, primalf, checked)
    if !isempty(walk.stores) || !isempty(walk.operands)
        check, fty = constant_storage_check!(mod)
        i32 = LLVM.Int32Type()
        builder = IRBuilder()
        for (call, i) in walk.operands
            ptr = call.arguments[i]
            n = i - first(dynamic_call_operands(call)) + 1
            note_read_later!(call, Tuple{Int, Vector{Int}, Int, Bool}[(n, Int[], ANY_OFFSET, true)])
            push!(checked, call.parent.parent)
            position!(builder, LLVM.before(call))
            origins = operand_origins(walk, builder, call, ptr, runtime_activity)
            isempty(origins) && continue
            share = nothing
            for origin in origins
                found = origin == ptr ? ConstantInt(LLVM.Int64Type(), ONLY_CAUGHT_DATA) :
                    call_origin_test!(builder, origin_test!(walk.mod, CAUGHT_SHARE, caught_share), LLVM.Value[origin, ptr])
                share = share === nothing ? found :
                    select!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntUGT, found, share), found, share)
            end
            call!(builder, fty, check, LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT_OPERAND), share, ConstantInt(i32, n)])
        end
        for (store, ptr) in walk.stores
            args = LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT)]
            origin = walk.origins[ptr]
            object = pointed_object(ptr)
            # One search for all that the program writes into an array, where it gets the array.
            object !== nothing && get(walk.origins, object, nothing) === nothing && (object = nothing)
            object === nothing || (origin = walk.origins[object])
            if origin !== nothing
                status = comes_from(walk.noted, origin) ? NOTED_ARGUMENT : comes_from(walk.given, origin) ? GIVEN_ARGUMENT :
                    origin == object && isa(object, LLVM.Argument) && object.parent != primalf ? CHECKED_BY_CALLER : 0
                push!(args, origin, ConstantInt(i32, status))
                object === nothing || push!(args, object)
            end
            position!(builder, LLVM.before(store))
            call!(builder, fty, check, args)
            push!(checked, store.parent.parent)
        end
        dispose(builder)
    end
    drop_unused_origins!(walk)
    isempty(checked) || withdraw_checked_callees!(checked, primalf)
    return nothing
end

raise_caught_read()::Union{} = throw(EnzymeExceptionPayloadError())

# A BoundsError can name an array built from literals. Look for such an
# array passed to a call in the try. At the load we still have to check
# that the exception really holds this array.
function constant_error_array(read::LLVM.CallInst)::Union{Nothing, LLVM.CallInst}
    public_runtime_name(called_function_name(read)) == "jl_current_exception" || return nothing
    f = read.parent.parent
    entries = handler_entries(f.parent)
    length(entries) == 1 || return nothing
    region = try_region(only(entries))
    region !== nothing && region.handler == read.parent || return nothing
    for inst in region.body.instructions
        isa(inst, LLVM.CallInst) || continue
        popped_handlers(inst) > 0 && break
        may_throw(inst) || continue
        for arg in inst.arguments
            isa(arg, LLVM.CallInst) && arg.value_type == object_type() && is_made_memory(arg) || continue
            arg.parent == first(f.blocks) || continue
            return filled_with_literals(arg) ? arg : nothing
        end
    end
    return nothing
end

# As in made_of_constants, but before libEnzyme can tell us the activity of
# a source. A store in the catch through another name for the array matters
# too, so follow all its uses.
function filled_with_literals(obj::LLVM.CallInst)::Bool
    walk = ConstantMemory(LLVM.Value[], Set{LLVM.Value}(), LLVM.Value[obj], Set{LLVM.Value}((obj,)), true, false, false)
    while !isempty(walk.memory) || !isempty(walk.sources)
        length(walk.met) + length(walk.reached) <= MAX_CONSTANT_SOURCES || return false
        if !isempty(walk.memory)
            gets_known_uses!(walk, pop!(walk.memory)) || return false
        else
            value = pop!(walk.sources)
            isa(value, LLVM.Constant) && !holds_pointer(value.value_type) && continue
            base = pointed_memory(value)
            is_made_memory(base) || return false
            add_memory!(walk, base)
        end
    end
    return !(walk.copied && walk.elements_hold)
end

# Julia 1.10 can dispatch e.a at run time even when the catch asserts
# the array type and loads an element directly from the result.
function reads_caught_field(@nospecialize(inst::LLVM.Value), @nospecialize(obj::LLVM.Value))::Bool
    isa(inst, LLVM.CallInst) || return false
    name = called_function_name(inst)
    args = inst.arguments
    name in NTH_FIELD_CALLS && return first(args) == obj
    name in GETFIELD_CALLS && return length(args) >= 3 && args[2] == obj
    name in BUILTIN_CALLS && length(args) >= 4 && args[3] == obj || return false
    isa(args[1], LLVM.Function) && args[1].name in GETFIELD_CALLS && return true
    dynamic_call_operands(inst) == (2, false) || return false
    known, fn = absint(args[2], enzyme_context())
    return known && fn === getproperty
end

# jl_current_exception has no shadow. Follow field reads and element
# addresses to the load of the number, which may be after the end of
# the catch. Other calls can return a copy or unrelated data.
function check_caught_reads!(reads::Vector{LLVM.Value}, checked::Set{LLVM.Function})::Nothing
    isempty(reads) && return nothing
    array = length(reads) == 1 ? constant_error_array(only(reads)) : nothing
    seen = Set{LLVM.Value}()
    @dispose builder = LLVM.IRBuilder() begin
        while !isempty(reads)
            ptr = pop!(reads)
            ptr in seen && continue
            push!(seen, ptr)
            for use in ptr.uses
                user = use.user
                if isa(user, LLVM.LoadInst) || isa(user, LLVM.BitCastInst)
                    if is_float_data(user.value_type) || moves_number(user) ||
                            isa(user.value_type, LLVM.IntegerType) && loads_number_bits(user)
                        position!(builder, LLVM.before(user))
                        object = array === nothing ? nothing : pointed_object(ptr)
                        lost = object === nothing ? LLVM.ConstantInt(LLVM.Int1Type(), 1) :
                            icmp!(builder, LLVM.IntPredicate.NE, object, array)
                        call_lost_update_check!(builder, raise_caught_read, lost)
                        push!(checked, user.parent.parent)
                    elseif isa(user.value_type, LLVM.PointerType) || isa(user.value_type, LLVM.IntegerType)
                        # Julia can load the bits of a number as an integer.
                        # Wait for the cast, since the field can be an integer too.
                        push!(reads, user)
                    end
                elseif isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.IntToPtrInst) ||
                        isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr ||
                        is_address_call(user) && last(user.arguments) == ptr || reads_caught_field(user, ptr)
                    push!(reads, user)
                end
            end
        end
    end
    return nothing
end

# What a check of a store says of the origin (`mark_caught_error_stores!`): whether it may be one of `walk.given` or
# one of `walk.noted`, or is an argument into which the function writes itself. The check of each call that may get
# such an argument from an error covers that, and it knows the error.
const GIVEN_ARGUMENT = 1
const NOTED_ARGUMENT = 2
const CHECKED_BY_CALLER = 3

# The object into which `ptr` points, or into the elements of which, or `nothing` if that is not known.
function pointed_object(@nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.Value}
    cur = ptr
    for _ in 1:MAX_MEMORY_DEPTH
        base = first(constant_field_pointer(cur))
        while isa(base, LLVM.GetElementPtrInst)
            base = first(constant_field_pointer(base.operands[1]))
        end
        if base.value_type == object_type()
            return isa(base, LLVM.Instruction) || isa(base, LLVM.Argument) ? base : nothing
        end
        if isa(base, LLVM.CallInst)
            next = pointer_into(base)
            next === nothing && return nothing
            if called_function_name(base) == "julia.gc_loaded"
                # The address may come from memory that is no object, and the `Memory` that has the elements is there, too.
                object = pointed_object(next)
                owner = base.arguments[1]
                return object === nothing && !isa(owner, LLVM.Constant) && owner.value_type == object_type() ? owner : object
            end
            cur = next
        elseif isa(base, LLVM.LoadInst)
            cur = base.operands[1]
        else
            return nothing
        end
    end
    return nothing
end

# Whether `origin` is one of `roots`, or may be.
function comes_from(roots::Set{LLVM.Value}, @nospecialize(origin::LLVM.Value))::Bool
    met = Set{LLVM.Value}()
    todo = LLVM.Value[origin]
    while !isempty(todo)
        cur = pop!(todo)
        cur in met && continue
        push!(met, cur)
        cur in roots && return true
        is_merged_origin(cur) && append!(todo, choices(cur))
    end
    return false
end

# Follow what is loaded from `ptr`, memory that holds the fields of a noted argument.
function note_holder!(walk::CaughtErrorWalk, @nospecialize(ptr::LLVM.Value))::Nothing
    push!(walk.noted, first(constant_field_pointer(ptr)))
    follow_holder!(walk, ptr)
    return nothing
end

# Add what is loaded from a stack slot that only gets noted values there. The next field may hold another array.
function add_noted_loads!(walk::CaughtErrorWalk)::Nothing
    for val in collect(walk.own)
        is_noted(walk, val, 0) && push!(walk.noted, val)
    end
    return nothing
end

function is_noted(walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), depth::Int)::Bool
    val in walk.noted && return true
    (isa(val, LLVM.LoadInst) && depth < MAX_MEMORY_DEPTH) || return false
    slot, off = constant_field_pointer(val.operands[1])
    (is_stack_slot(slot) && off != ANY_OFFSET) || return false
    found = false
    todo = LLVM.Value[slot]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.StoreInst)
                (user.operands[2] == ptr && holds_pointer(user.operands[1].value_type)) || continue
                at = last(constant_field_pointer(ptr))
                at == ANY_OFFSET && return false
                at == off || continue
                is_noted(walk, user.operands[1], depth + 1) || return false
                found = true
            elseif isa(user, LLVM.CallInst)
                startswith(called_function_name(user), "llvm.memset.") || is_storage_neutral_call(called_function_name(user)) ||
                    only_reads(user, ptr) || return false
            end
        end
    end
    return found
end

# What `user` does with memory that holds a value of `walk.origins`.
function follow_holder_use!(walk::CaughtErrorWalk, @nospecialize(ptr::LLVM.Value), @nospecialize(user::LLVM.Value))::Nothing
    noted = first(constant_field_pointer(ptr)) in walk.noted
    if isa(user, LLVM.LoadInst)
        noted && user.value_type == object_type() && push!(walk.noted, user)
        follow_caught!(walk, user, nothing)
    elseif isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
        for u in user.uses
            follow_holder_use!(walk, user, u.user)
        end
    elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
        follow_holder!(walk, user)
    elseif isa(user, LLVM.StoreInst)
        user.operands[1] == ptr && follow_slot_holders!(walk, user.operands[2])
    elseif isa(user, LLVM.CallInst)
        called = user.called_operand
        if differentiates_body(called)
            called = caught_callee!(walk, user)
            for (i, op) in enumerate(user.arguments)
                op == ptr && i <= length(called.parameters) || continue
                noted ? note_holder!(walk, called.parameters[i]) : follow_holder!(walk, called.parameters[i])
            end
        elseif is_block_copy(user) && user.arguments[2] == ptr
            noted ? note_holder!(walk, user.arguments[1]) : follow_holder!(walk, user.arguments[1])
        elseif ptr.value_type == object_type()
            add_caught_operands!(walk, user, ptr)
        end
    end
    return nothing
end

function is_block_copy(call::LLVM.CallInst)::Bool
    name = called_function_name(call)
    return startswith(name, "llvm.memcpy.") || startswith(name, "llvm.memmove.")
end

# What `user` does with `val`, which has `origin` in `walk.origins`.
function follow_caught_use!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(user::LLVM.Value),
        @nospecialize(origin::Union{Nothing, LLVM.Value}),
    )::Nothing
    # A part of a noted argument that is no object, or memory that gets one.
    noted = origin === nothing && val in walk.noted
    if isa(user, LLVM.CallInst)
        follow_caught_call!(walk, val, user, origin)
    elseif isa(user, LLVM.StoreInst)
        if user.operands[1] == val
            held = get!(Vector{LLVM.Value}, walk.held, first(constant_field_pointer(user.operands[2])))
            val in held || push!(held, val)
            noted ? note_holder!(walk, user.operands[2]) : follow_holder!(walk, user.operands[2])
        end
        user.operands[2] == val && add_caught_store!(walk, user, val)
    elseif isa(user, LLVM.AtomicRMWInst) || isa(user, LLVM.AtomicCmpXchgInst)
        user.operands[1] == val && add_caught_store!(walk, user, val)
    elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
        merge_origins!(walk, user)
    elseif isa(user, LLVM.RetInst)
        fn = user.parent.parent
        for u in fn.uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == fn && follow_caught!(walk, call, nothing)
        end
    elseif isa(user, LLVM.PtrToIntInst) || (isa(user, LLVM.LoadInst) && is_loaded_address_word(user))
        # BLAS gets its arrays this way on Julia 1.10, and a pointer in an object is loaded so there.
        follow_address!(walk, user, origin)
    elseif isa(user, LLVM.Instruction)
        # A load, a cast, an address in it, a part of a tuple, or a tuple with it.
        noted && isa(user, LLVM.ExtractValueInst) && push!(walk.noted, user)
        follow_caught!(walk, user, origin)
    end
    return nothing
end

is_loaded_address_word(load::LLVM.LoadInst)::Bool =
    load.value_type == LLVM.Int64Type() && any(u -> isa(u.user, LLVM.IntToPtrInst), load.uses)

function add_caught_store!(walk::CaughtErrorWalk, store::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Nothing
    (store, ptr) in walk.stores || push!(walk.stores, (store, ptr))
    return nothing
end

# A function leaves what it writes through an argument with a shadow to its callers (`CHECKED_BY_CALLER`). Add each call
# that needs such a check: `writes_caught` can miss a write that the walk of the function has found, as the one of
# `setfield!` with a field name that is known only at run time.
function add_callers_stores!(walk::CaughtErrorWalk)::Nothing
    done = Set{LLVM.Argument}()
    i = 0
    # A call that this adds may be in a function that has callers of its own.
    while i < length(walk.stores)
        i += 1
        store, ptr = walk.stores[i]
        origin = walk.origins[ptr]
        (origin === nothing || !writes_number(store)) && continue
        fn = store.parent.parent
        fn == walk.primalf && continue
        for (n, param) in enumerate(fn.parameters)
            (param in walk.own && !(param in done) && comes_from(Set{LLVM.Value}((param,)), origin)) || continue
            push!(done, param)
            for u in fn.uses
                call = u.user
                isa(call, LLVM.CallInst) && call.called_operand == fn || continue
                op = call.arguments[n]
                haskey(walk.origins, op) && add_caught_store!(walk, call, op)
            end
        end
    end
    return nothing
end

# Whether `store` may write a number that has a derivative, or an object that can hold one.
function writes_number(store::LLVM.Instruction)::Bool
    isa(store, LLVM.CallInst) && return true
    val = stored_value(store)
    isa(val, LLVM.Constant) && return false
    holds_pointer(val.value_type) && return may_hold_number(val)
    # Nothing but its Julia type tells the bits of a number in an atomic exchange from an integer that it only moves.
    isa(store, LLVM.StoreInst) || return !counts_integers(store) && may_hold_number(val)
    return holds_float(val.value_type) || holds_float_bits(val) || moves_number(store)
end

# Whether `val`, or what it leads to, may hold a number that has a derivative. Text and arrays of integers can't.
function may_hold_number(@nospecialize(val::LLVM.Value))::Bool
    legal, T, _ = abs_typeof(val, enzyme_context())
    return !legal || active_reg(T, enzyme_world()) != AnyState
end

# Whether the atomic update `store` calculates with integers, as a counter does. Julia 1.10 calculates before an exchange.
function counts_integers(store::LLVM.Instruction)::Bool
    val = stored_value(store)
    isa(val, Union{LLVM.AddInst, LLVM.SubInst, LLVM.MulInst}) && return true
    return isa(store, LLVM.AtomicRMWInst) && isa(val.value_type, LLVM.IntegerType) && store.binop != LLVM.AtomicRMWBinOp.Xchg
end

# What `store`, which is no call, writes. An atomic exchange that compares has the number that it expects before it.
stored_value(store::LLVM.Instruction)::LLVM.Value =
    store.operands[isa(store, LLVM.StoreInst) ? 1 : isa(store, LLVM.AtomicCmpXchgInst) ? 3 : 2]

const CAUGHT_ORIGIN = "enzymejl_caught_origin"

# Whether `val` merges the origins of several values (`merge_origins!`).
is_merged_origin(@nospecialize(val::LLVM.Value))::Bool =
    (isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)) && haskey(val.metadata, CAUGHT_ORIGIN)

# Follow a phi or select, with one of the origins of what it chooses from. The operands of that are set once all
# origins are known (`set_merged_origins!`).
function merge_origins!(walk::CaughtErrorWalk, inst::LLVM.Instruction)::Nothing
    origin = get(walk.origins, inst, nothing)
    origin !== nothing && is_merged_origin(origin) && return nothing
    if all(val -> get(walk.origins, val, nothing) === nothing, choices(inst))
        return follow_caught!(walk, inst, nothing)
    end
    builder = IRBuilder()
    position!(builder, LLVM.before(inst))
    merged = isa(inst, LLVM.PHIInst) ? phi!(builder, object_type()) :
        LLVM.Instruction(LLVM.API.LLVMBuildSelect(builder, inst.operands[1], no_object(), no_object(), ""))
    dispose(builder)
    merged.metadata[CAUGHT_ORIGIN] = LLVM.MDNode(LLVM.Metadata[])
    # Only the checks use it, and they ask for the activity of what it is chosen from.
    merged.metadata["enzyme_inactive"] = LLVM.MDNode(LLVM.Metadata[])
    push!(walk.merges, (inst, merged))
    delete!(walk.own, inst)
    walk.origins[inst] = merged
    push!(walk.todo, inst)
    return nothing
end

function origin_of(walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value))::LLVM.Value
    origin = get(walk.origins, val, nothing)
    return origin === nothing ? no_object() : origin
end

function set_merged_origins!(walk::CaughtErrorWalk)::Nothing
    for (inst, merged) in walk.merges
        if isa(merged, LLVM.PHIInst)
            append!(merged.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(origin_of(walk, val), bb) for (val, bb) in inst.incoming])
        else
            merged.operands[2] = origin_of(walk, inst.operands[2])
            merged.operands[3] = origin_of(walk, inst.operands[3])
        end
    end
    return nothing
end

# Remove what only merges origins that no check asks for.
function drop_unused_origins!(walk::CaughtErrorWalk)::Nothing
    left = LLVM.Instruction[merged for (_, merged) in walk.merges]
    dropped = true
    while dropped
        dropped = false
        for i in length(left):-1:1
            all(u -> u.user == left[i], left[i].uses) || continue
            isempty(left[i].uses) || LLVM.replace_uses!(left[i], no_object())
            LLVM.erase!(left[i])
            deleteat!(left, i)
            dropped = true
        end
    end
    return nothing
end

function follow_caught_call!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), call::LLVM.CallInst, @nospecialize(origin::Union{Nothing, LLVM.Value}),
    )::Nothing
    called = call.called_operand
    name = called_function_name(call)
    is_storage_neutral_call(name) && return nothing
    if is_block_copy(call)
        call.arguments[2] == val && follow_holder!(walk, call.arguments[1])
        call.arguments[1] == val && add_caught_store!(walk, call, val)
        return nothing
    end
    if differentiates_body(called)
        called = caught_callee!(walk, call)
        for (i, op) in enumerate(call.arguments)
            op == val && i <= length(called.parameters) && follow_caught!(walk, called.parameters[i], nothing)
        end
    end
    add_caught_operands!(walk, call, val) || writes_caught(call, val) && add_caught_store!(walk, call, val)
    # What a call returns may be part of the error, or new.
    follow_caught!(walk, call, origin)
    return nothing
end

# Add the operands of `call` that are `val` if it is a dynamic call. Returns whether it is one.
function add_caught_operands!(walk::CaughtErrorWalk, call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    dispatched = dynamic_call_operands(call)
    dispatched === nothing && return false
    first_operand, iterated = dispatched
    iterated && return true
    for (i, op) in enumerate(call.arguments)
        op == val && i >= first_operand && !((call, i) in walk.operands) && push!(walk.operands, (call, i))
    end
    return true
end

# The origins of `ptr`, an operand of the dynamic call `call`, or of the values that are stored in it. What this function
# got from another one comes from an error if one of the `current_errors` leads to it.
function operand_origins(
        walk::CaughtErrorWalk, builder::LLVM.IRBuilder, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), runtime_activity::Bool,
    )::Vector{LLVM.Value}
    values = haskey(walk.origins, ptr) ? LLVM.Value[ptr] : get(walk.held, ptr, LLVM.Value[])
    origins = LLVM.Value[]
    for val in values
        origin = walk.origins[val]
        (origin === nothing || origin in origins) && continue
        if comes_from(walk.own, origin) && !comes_from(walk.noted, origin)
            # With runtime activity, it is its own shadow if it has none.
            runtime_activity && continue
            origin = unsafe_to_llvm(builder, current_errors)
            origin in origins && continue
        end
        push!(origins, origin)
    end
    ptr in values && return origins
    # The call need not come after each store.
    return @dispose tree = LLVM.DomTree(call.parent.parent) begin
        filter!(origin -> !isa(origin, LLVM.Instruction) || instruction_dominates(tree, origin, call), origins)
    end
end

# Whether `call` may write into what `val` points to.
function writes_caught(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    called = call.called_operand
    isa(called, LLVM.Function) || return false
    operands = call.arguments
    name = public_runtime_name(called.name)
    if name == "julia.call"
        runtime = operands[1]
        return isa(runtime, LLVM.Function) && public_runtime_name(runtime.name) in OBJECT_WRITERS && operands[3] == val
    end
    name in REFERENCE_COPIES && return operands[1] == val || operands[2] == val
    positions = Int[i for (i, op) in enumerate(operands) if op == val && i <= length(called.parameters)]
    if isempty(called.blocks)
        use = blas_operands(call, called, positions)
        return use !== nothing && use.writes
    end
    summaries = StorageSummaries(true)
    for i in positions
        (may_store_through(call, i, summaries) || may_put_through(call, i, summaries)) && return true
    end
    return false
end

# Whether the function that `call` calls may put a pointer that it gets into the memory behind its parameter `i`, such
# as an array or a boxed number into a list.
function may_put_through(call::LLVM.CallInst, i::Int, summaries::StorageSummaries)::Bool
    use = callee_storage_use(
        call.called_operand::LLVM.Function, Tuple{Int, StoragePath}[(i, object_path())], Tuple{Int, Int, StoragePath}[], summaries,
    )
    return use === nothing || !isempty(use.placed)
end

# Whether the object `origin` leads to the memory that `ptr`, an address or a pointer, points into
# (`leads_to_address`).
function leads_there!(builder::LLVM.IRBuilder, mod::LLVM.Module, @nospecialize(origin::LLVM.Value), @nospecialize(ptr::LLVM.Value))::LLVM.Value
    test = origin_test!(mod, LEADS_TO_ADDRESS, leads_to_address)
    return call_origin_test!(builder, test, LLVM.Value[origin, address_word!(builder, plain_pointer!(builder, ptr))])
end

# `ptr` as a pointer that may be converted to an integer, if it is an object or points into one.
function plain_pointer!(builder::LLVM.IRBuilder, @nospecialize(ptr::LLVM.Value))::LLVM.Value
    isa(ptr.value_type, LLVM.PointerType) && LLVM.addrspace(ptr.value_type) in (Tracked, Derived) || return ptr
    ptr = pointercast!(builder, ptr, LLVM.PointerType(LLVM.StructType(LLVMType[]), LLVM.addrspace(ptr.value_type)))
    LLVM.addrspace(ptr.value_type) == Tracked &&
        (ptr = addrspacecast!(builder, ptr, LLVM.PointerType(LLVM.StructType(LLVMType[]), Derived)))
    return emit_pointerfromobjref!(builder, ptr)
end

call_origin_test!(builder::LLVM.IRBuilder, test::LLVM.Function, args::Vector{LLVM.Value})::LLVM.Value =
    call!(builder, test.function_type, test, args)

# The places of an operand of a dynamic call (`ReadLaterArg`) of which only some data comes from an error.
const PARTLY_CAUGHT = (((), ANY_OFFSET, false),)

const LEADS_TO_ADDRESS = "enzymejl_leads_to_address"
const HOLDS_MEMORY_OF = "enzymejl_holds_memory_of"

# A function in `mod` that calls `f` with an object, unless that is null, and with another object or an address. It gives
# what `f` returns: a number for `caught_share`, else whether it is `true`.
function origin_test!(mod::LLVM.Module, name::String, f::Function)::LLVM.Function
    by_address, counts = name == LEADS_TO_ADDRESS, name == CAUGHT_SHARE
    result = counts ? LLVM.Int64Type() : LLVM.Int1Type()
    type = LLVM.FunctionType(result, [object_type(), by_address ? LLVM.Int64Type() : object_type()])
    haskey(mod.functions, name) && return mod.functions[name]
    test = LLVM.Function(mod, name, type)
    test.linkage = LLVM.Linkage.Internal
    push!(test.function_attributes, StringAttribute(HELPER))
    push!(test.function_attributes, EnumAttribute(:noinline))
    push!(test.function_attributes, StringAttribute("enzyme_inactive"))
    push!(test.function_attributes, StringAttribute("enzyme_no_escaping_allocation"))
    entry, search, done = BasicBlock(test, "entry"), BasicBlock(test, "search"), BasicBlock(test, "done")
    builder = LLVM.IRBuilder()
    position!(builder, LLVM.at_end(entry))
    reinsert_gcmarker!(test, builder)
    origin, other = test.parameters
    br!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, origin, no_object()), done, search)
    position!(builder, LLVM.at_end(search))
    by_address && (other = emit_box_int64!(builder, other))
    found = emit_apply_generic!(builder, LLVM.Value[unsafe_to_llvm(builder, f), origin, other])
    if counts
        number = pointercast!(builder, found, LLVM.PointerType(result, LLVM.addrspace(found.value_type)))
        ret!(builder, load!(builder, result, number))
    else
        ret!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, found, unsafe_to_llvm(builder, true)))
    end
    position!(builder, LLVM.at_end(done))
    ret!(builder, LLVM.ConstantInt(result, 0))
    LLVM.dispose(builder)
    return test
end

# How many objects such a test looks at in an error, and in what is compared with it.
const MAX_CAUGHT_OBJECTS = 1_000_000
const MAX_COMPARED_OBJECTS = 10_000

# Objects of which a program gets no address to write to.
leads_to_data(@nospecialize(obj))::Bool = !(isbits(obj) || holds_no_data(typeof(obj)) || obj isa Type)
# One comparison after the other is faster than `T <: Union{...}`.
holds_no_data(@nospecialize(T))::Bool =
    T === String || T === Symbol || T === Module || T === Method || T === Core.MethodInstance || T === Core.SimpleVector

"""
    ObjectSearch(root)

The objects that one can reach from `root`, one after the other (`next_object!`). `todo` keeps all of them, so no two
have the same address in `met`. Comparing immutable objects by what they hold would take too long if they share parts.
"""
mutable struct ObjectSearch
    const met::Set{Ptr{Cvoid}}
    const todo::Vector{Any}
    next::Int
end
function ObjectSearch(@nospecialize(root))
    root === current_errors && (root = current_errors())
    return ObjectSearch(Set{Ptr{Cvoid}}(), leads_to_data(root) ? Any[root] : Any[], 1)
end

# The errors that this task handles at the moment. A test that gets this function instead of an object looks there. Once
# the `catch` block is done, its error is no longer among them.
current_errors()::Vector{Any} =
    ccall(:jl_get_excstack, Any, (Any, Cint, Cint), current_task(), false, typemax(Cint))::Vector{Any}

# The next object that was not met, or `nothing` if there is none.
function next_object!(search::ObjectSearch)::Any
    while search.next <= length(search.todo)
        obj = search.todo[search.next]
        search.next += 1
        at = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), obj)
        at in search.met && continue
        push!(search.met, at)
        add_parts!(search.todo, obj)
        return obj
    end
    return nothing
end

# Add what the elements or the fields of `obj` hold to `todo`.
function add_parts!(todo::Vector{Any}, @nospecialize(obj))::Nothing
    if is_array_object(obj)
        T = typeof(obj).parameters[is_memory_object(obj) ? 2 : 1]
        (isbitstype(T) || holds_no_data(T) || Base.isbitsunion(T) || isempty(obj)) && return nothing
        if Base.allocatedinline(T)
            for i in eachindex(obj)
                isassigned(obj, i) && add_object!(todo, obj[i])
            end
        else
            GC.@preserve obj begin
                elements = Ptr{Ptr{Cvoid}}(pointer(obj))
                for i in 1:(length(obj)::Int)
                    at = unsafe_load(elements, i)
                    at == C_NULL || add_object!(todo, unsafe_pointer_to_objref(at))
                end
            end
        end
    elseif obj isa Task
        # A `TaskFailedException` holds the task.
        isdefined(obj, :result) && add_object!(todo, getfield(obj, :result))
    else
        for i in 1:Core.nfields(obj)
            isdefined(obj, i) && add_object!(todo, getfield(obj, i))
        end
    end
    return nothing
end

function add_object!(todo::Vector{Any}, @nospecialize(obj))::Nothing
    leads_to_data(obj) && push!(todo, obj)
    return nothing
end

# How much of the data that a dynamic call gets in an operand comes from an error (`caught_share`).
const NO_CAUGHT_DATA = 0
const SOME_CAUGHT_DATA = 1
const ONLY_CAUGHT_DATA = 2

"""
    caught_share(caught, operand)::Int

Whether `caught`, which comes from an error, leads to all the arrays and mutable objects to which `operand` leads, which a
dynamic call gets, to some of them or to none. If there are too many to tell, the answer is some.
"""
function caught_share(@nospecialize(caught), @nospecialize(operand))::Int
    # Most often it is a part of the error itself, which may be large.
    ismutable(operand) && is_near(caught, operand) && return ONLY_CAUGHT_DATA
    left = reached_data(operand)
    left === nothing && return SOME_CAUGHT_DATA
    isempty(left) && return NO_CAUGHT_DATA
    all_data = length(left)
    search = ObjectSearch(caught)
    for _ in 1:MAX_CAUGHT_OBJECTS
        obj = next_object!(search)
        obj === nothing && return length(left) < all_data ? SOME_CAUGHT_DATA : NO_CAUGHT_DATA
        delete!(left, data_address(obj))
        isempty(left) && return ONLY_CAUGHT_DATA
    end
    return SOME_CAUGHT_DATA
end

# Whether `obj`, a mutable object, is among the first that one can reach from `root`.
function is_near(@nospecialize(root), @nospecialize(obj))::Bool
    search = ObjectSearch(root)
    for _ in 1:20
        found = next_object!(search)
        found === nothing && return false
        found === obj && return leads_to_data(obj)
    end
    return false
end

# The addresses of the arrays and mutable objects that `root` leads to (`data_address`), or `nothing` if there are too
# many.
function reached_data(@nospecialize(root))::Union{Nothing, Set{Int}}
    data = Set{Int}()
    search = ObjectSearch(root)
    for _ in 1:MAX_COMPARED_OBJECTS
        obj = next_object!(search)
        if obj === nothing
            delete!(data, 0)
            return data
        end
        push!(data, data_address(obj))
    end
    return nothing
end

# The address of the elements of an array, which arrays of other shapes can share, or else that of the object. An
# immutable object, and the empty memory that all empty arrays of a type share, have none.
function data_address(@nospecialize(obj))::Int
    start, stop = element_range(obj)
    start < stop && return start
    is_memory_object(obj) && return 0
    return ismutable(obj) ? Int(pointer_from_objref(obj)) : 0
end

# Whether `address` is in the memory of an array or a mutable object that one can reach from `root`.
leads_to_address(@nospecialize(root), address::Int)::Bool = leads_to_places(root, Tuple{Int, Int}[(address, address + 1)])

"""
    holds_memory_of(root, target)::Bool

Whether one can reach `target` from `root`, or an array that shares elements with it, or what a pointer in it points to.
"""
function holds_memory_of(@nospecialize(root), @nospecialize(target))::Bool
    places = Tuple{Int, Int}[]
    add_places!(places, target)
    return leads_to_places(root, places)
end

function leads_to_places(@nospecialize(root), places::Vector{Tuple{Int, Int}})::Bool
    isempty(places) && return false
    search = ObjectSearch(root)
    for _ in 1:MAX_CAUGHT_OBJECTS
        obj = next_object!(search)
        obj === nothing && return false
        for (from, to) in (element_range(obj), object_range(obj)), (start, stop) in places
            from < stop && start < to && return true
        end
    end
    return true
end

# Add the memory that a function can write to with what it loads from `obj`: the object, its elements, and what a
# pointer in one of its fields points to. An object in a field is loaded as such, and looked up by itself.
function add_places!(places::Vector{Tuple{Int, Int}}, @nospecialize(obj))::Nothing
    for (start, stop) in (element_range(obj), object_range(obj))
        start < stop && push!(places, (start, stop))
    end
    is_array_object(obj) || add_pointers!(places, obj)
    return nothing
end

function add_pointers!(places::Vector{Tuple{Int, Int}}, @nospecialize(obj))::Nothing
    if obj isa Ptr
        obj == C_NULL || push!(places, (Int(obj), Int(obj) + 1))
    elseif @static VERSION < v"1.11-" ? false : obj isa GenericMemoryRef
        push!(places, element_range(obj.mem))
    else
        T = typeof(obj)
        for i in 1:Core.nfields(obj)
            Base.allocatedinline(fieldtype(T, i)) && isdefined(obj, i) && add_pointers!(places, getfield(obj, i))
        end
    end
    return nothing
end

# Whether `obj` is an `Array` or a `Memory`. Comparing the names is faster than `obj isa Array`.
is_array_object(@nospecialize(obj))::Bool = typeof(obj).name === Base.typename(Array) || is_memory_object(obj)
is_memory_object(@nospecialize(obj))::Bool =
    @static VERSION < v"1.11-" ? false : typeof(obj).name === Base.typename(GenericMemory)

# The first address of the elements of `obj` and the one after them, or two equal ones if it has none.
element_range(@nospecialize(obj))::Tuple{Int, Int} = is_array_object(obj) ? array_range(obj) : (0, 0)

# Compiled for each type of array, as a search asks for it often. From Julia 1.11 on, the memory of a `Vector` counts,
# into which it can still grow.
function array_range(array)::Tuple{Int, Int}
    data = @static VERSION < v"1.11-" ? array : array isa Array ? array.ref.mem : array
    isempty(data) && return 0, 0
    start = Int(pointer(data))
    return start, start + max(sizeof(data), 1)
end

# The first address of the fields of a mutable object, or of the header of an array, and the one after them.
function object_range(@nospecialize(obj))::Tuple{Int, Int}
    ismutable(obj) || return 0, 0
    start = Int(pointer_from_objref(obj))
    size = if is_memory_object(obj)
        2 * sizeof(Int)
    elseif VERSION < v"1.11-" && is_array_object(obj)
        5 * sizeof(Int)
    else
        sizeof(typeof(obj))
    end
    return start, start + max(size, 1)
end

# Whether `call` may write to the address `val`, an integer.
function writes_address(call::LLVM.CallInst, @nospecialize(val::LLVM.Value), depth::Int = 0)::Bool
    called = call.called_operand
    differentiates_body(called) || return writes_caught(call, val)
    depth < MAX_MEMORY_DEPTH || return true
    for (i, op) in enumerate(call.arguments)
        op == val && i <= length(called.parameters) || continue
        for u in called.parameters[i].uses
            user = u.user
            isa(user, LLVM.IntToPtrInst) && return true
            isa(user, LLVM.CallInst) && writes_address(user, called.parameters[i], depth + 1) && return true
        end
    end
    return false
end

# The share of operand `n` of the dynamic call `call` (`caught_share`), numbered as in `read_later_operands`. The shares
# of all its operands, and the tests that they come from, are between it and the dynamic call before it.
function caught_operand_share(call::LLVM.CallInst, n::Int)::Union{Nothing, LLVM.Value}
    inst = call.prev
    while inst !== nothing
        if isa(inst, LLVM.CallInst)
            dynamic_call_operands(inst) === nothing || return nothing
            called_function_name(inst) == CONSTANT_STORAGE_CHECK && storage_check_kind(inst) == CHECK_CAUGHT_OPERAND &&
                convert(Int, inst.arguments[4]::LLVM.ConstantInt) == n && return inst.arguments[3]
        end
        inst = inst.prev
    end
    return nothing
end

# The handler of a check that `mark_caught_error_stores!` put before a store. `orig` has the pointer, its origin,
# and whether that is an argument that a dynamic call has marked.
function check_caught_error_store!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    ptr = orig.arguments[1]
    store = checked_store(orig)
    store === nothing && return nothing
    if isa(store, LLVM.CallInst) && differentiates_body(store.called_operand) && is_constant_value(gutils, ptr)
        # The callee has checks of its own. It cannot tell what comes from an error if that has a shadow, as what a
        # dynamic call returns.
        return nothing
    end
    if length(orig.arguments) > 2
        origin = orig.arguments[3]
        status = convert(Int, orig.arguments[4]::LLVM.ConstantInt)
        status == CHECKED_BY_CALLER && !get_runtime_activity(gutils) && !is_constant_value(gutils, origin) && return nothing
        stores_active(gutils, store, ptr) || return nothing
        there = if status == NOTED_ARGUMENT && get_runtime_activity(gutils)
            lacks_shadow!(B, gutils, ptr)
        elseif length(orig.arguments) > 4
            is_part_of_origin!(B, gutils, origin, orig.arguments[5], status == NOTED_ARGUMENT)
        else
            without_shadow = status == NOTED_ARGUMENT ? new_from_original(gutils, origin) :
                origin_without_shadow!(B, gutils, origin, Dict{LLVM.Value, LLVM.Value}())
            leads_there!(B, B.insert_block.parent.parent, without_shadow, new_from_original(gutils, ptr))
        end
        message = status == GIVEN_ARGUMENT ? constant_storage_message(ptr, store, nothing, instruction_backtrace(store)) : caught_error_message(store)
        raise_overwritten_read!(B, orig, message, there)
        return nothing
    end
    always = is_constant_value(gutils, ptr)
    always || get_runtime_activity(gutils) || return nothing
    last = B.insert_block.terminator
    always && last !== nothing && haskey(last.metadata, RAISES_FOR_STORE) && return nothing
    stores_active(gutils, store, ptr) || return nothing
    message = caught_error_message(store)
    if always
        last === nothing || (last.metadata[RAISES_FOR_STORE] = LLVM.MDNode(LLVM.Metadata[]))
        raise_constant_storage!(B, orig, message)
    else
        raise_overwritten_read!(B, orig, message, lacks_shadow!(B, gutils, ptr))
    end
    return nothing
end

# Whether `origin` leads to the memory of `object` (`holds_memory_of`), and has no shadow itself unless `noted`. The
# search runs once, right after the function gets `object`, when its own shadow is not there yet.
function is_part_of_origin!(
        B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(origin::LLVM.Value), @nospecialize(object::LLVM.Value), noted::Bool,
    )::LLVM.Value
    target = new_from_original(gutils, object)
    if origin == object
        (noted || is_constant_value(gutils, origin)) && return LLVM.ConstantInt(LLVM.Int1Type(), true)
        get_runtime_activity(gutils) && return lacks_shadow!(B, gutils, origin)
    end
    builder = IRBuilder()
    position!(builder, after_definition(target))
    from = noted ? new_from_original(gutils, origin) : origin_without_shadow!(builder, gutils, origin, Dict{LLVM.Value, LLVM.Value}())
    found = holds_memory_of!(builder, from, target)
    dispose(builder)
    return found
end

# Call `holds_memory_of` with two objects at `builder`, or give what an earlier check of the same two got.
function holds_memory_of!(builder::LLVM.IRBuilder, @nospecialize(root::LLVM.Value), @nospecialize(target::LLVM.Value))::LLVM.Value
    test = origin_test!(builder.insert_block.parent.parent, HOLDS_MEMORY_OF, holds_memory_of)
    for u in target.uses
        call = u.user
        isa(call, LLVM.CallInst) && call.called_operand == test && call.parent == builder.insert_block &&
            call.arguments[1] == root && call.arguments[2] == target && return call
    end
    return call_origin_test!(builder, test, LLVM.Value[root, target])
end

# The place right after the function gets `val`.
function after_definition(@nospecialize(val::LLVM.Value))
    inst = isa(val, LLVM.Argument) ? first(val.parent.entry.instructions) : LLVM.next(val::LLVM.Instruction)
    while isa(inst, LLVM.PHIInst) || isa(inst, LLVM.AllocaInst)
        inst = LLVM.next(inst)
    end
    return LLVM.before(inst)
end

"""
    origin_without_shadow!(B, gutils, origin, merged)::LLVM.Value

The object `origin` in the derivative, or null if it has a shadow: what is stored there keeps its derivative
then. Without runtime activity, nothing tells whether the shadow of a value that this function got from another one
is that of an array of the program, or one that nothing uses. Then the `current_errors` stand for it.
`merged` has what stands for the merges that were met.
"""
function origin_without_shadow!(
        B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(origin::LLVM.Value), merged::Dict{LLVM.Value, LLVM.Value},
    )::LLVM.Value
    isa(origin, LLVM.Constant) && return origin
    known = get(merged, origin, nothing)
    known === nothing || return known
    if !is_merged_origin(origin)
        is_constant_value(gutils, origin) && return new_from_original(gutils, origin)
        get_runtime_activity(gutils) || return unsafe_to_llvm(B, current_errors)
        return select!(B, lacks_shadow!(B, gutils, origin), new_from_original(gutils, origin), no_object())
    end
    inst = new_from_original(gutils, origin)
    builder = IRBuilder()
    position!(builder, LLVM.before(inst))
    if isa(origin, LLVM.PHIInst)
        chosen = merged[origin] = phi!(builder, object_type())
        # Read again each time: what is put into a block may split it.
        for (i, val) in enumerate(choices(origin))
            block = inst.incoming[i][2]
            position!(builder, LLVM.before(block.terminator))
            taken = origin_without_shadow!(builder, gutils, val, merged)
            append!(chosen.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(taken, inst.incoming[i][2])])
        end
    else
        first_choice = origin_without_shadow!(builder, gutils, origin.operands[2], merged)
        second_choice = origin_without_shadow!(builder, gutils, origin.operands[3], merged)
        chosen = merged[origin] = select!(builder, inst.operands[1], first_choice, second_choice)
    end
    dispose(builder)
    return chosen
end

# With runtime activity, memory without a derivative is its own shadow.
function lacks_shadow!(B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(ptr::LLVM.Value))::LLVM.Value
    shadow = invert_pointer(gutils, ptr, B)
    get_width(gutils) == 1 || (shadow = extract_value!(B, shadow, 0))
    return LLVM.icmp!(B, LLVM.API.LLVMIntEQ, new_from_original(gutils, ptr), shadow)
end

# Whether `store` may put something with a derivative into what `ptr` points to.
function stores_active(gutils::GradientUtils, store::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Bool
    summaries = StorageSummaries(true; copies_only = true)
    isa(store, LLVM.CallInst) || return may_be_active(gutils, stored_value(store), summaries)
    for op in store.arguments
        op == ptr || isa(op, LLVM.Constant) || !may_be_active(gutils, op, summaries) || return true
    end
    return false
end

# The first line of the error, by which `showerror` tells it from a mixed activity that runtime activity could resolve.
const CAUGHT_ERROR_HEADLINE = "Function writes numbers with a derivative through an error that it caught."

function caught_error_message(store::LLVM.Instruction)::String
    io = IOBuffer()
    println(io, CAUGHT_ERROR_HEADLINE)
    println(io)
    println(
        io, "An error can hold data of the function that threw it, such as the array in the field `a` of a ",
        "`BoundsError`. Enzyme has no derivative for what a `catch` block reads from its error, so the ",
        "derivative of the numbers stored there would be lost.",
    )
    println(io)
    println(io, "Write to the array through the variable that holds it instead of through the error.")
    println(io)
    println(io, " The store: " * string(store))
    bt = instruction_backtrace(store)
    if bt !== nothing
        println(io)
        show_frames(io, bt)
    end
    return String(take!(io))
end
