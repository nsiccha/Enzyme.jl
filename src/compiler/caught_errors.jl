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

What `mark_caught_error_stores!` has found.

- `todo`: values to follow.
- `origins`: the values that may point into what an error leads to. Each has its origin, an object that leads to
  that memory and is available where the value is: the error, or a value of this function of which only libEnzyme
  can say whether it has a shadow, such as an argument (`own`). `nothing`: there is no such object, so what
  libEnzyme says about the value itself decides.
- `own`: the values that are their own origin, other than the errors.
- `given`: the constant arguments of the function to differentiate that a dynamic call says come from an error.
- `noted`: the other arguments of which such a call says it (`only_caught_data`), and what is taken from one that is
  no object, such as the array in a view.
- `holders`: memory of the program that has such a value in it, such as a stack slot.
- `merges`: phis and selects among the values, each with the one that merges the origins.
- `stores`: the instructions that may write there, each with the pointer.
- `operands`: the dynamic calls that get such a value, each with the index of the argument.
"""
struct CaughtErrorWalk
    mod::LLVM.Module
    todo::Vector{LLVM.Value}
    origins::Dict{LLVM.Value, Union{Nothing, LLVM.Value}}
    own::Set{LLVM.Value}
    given::Set{LLVM.Value}
    noted::Set{LLVM.Value}
    holders::Set{LLVM.Value}
    merges::Vector{Tuple{LLVM.Instruction, LLVM.Instruction}}
    stores::Vector{Tuple{LLVM.Instruction, LLVM.Value}}
    operands::Vector{Tuple{LLVM.CallInst, Int}}
end
CaughtErrorWalk(mod::LLVM.Module) = CaughtErrorWalk(
    mod, LLVM.Value[], Dict{LLVM.Value, Union{Nothing, LLVM.Value}}(), Set{LLVM.Value}(), Set{LLVM.Value}(), Set{LLVM.Value}(),
    Set{LLVM.Value}(), Tuple{LLVM.Instruction, LLVM.Instruction}[], Tuple{LLVM.Instruction, LLVM.Value}[],
    Tuple{LLVM.CallInst, Int}[],
)

object_type()::LLVM.PointerType = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
no_object()::LLVM.Constant = LLVM.null(object_type())

# Runtime functions that `julia.call` calls to write into the object that they get first.
const OBJECT_WRITERS = ("jl_f_setfield", "jl_f_swapfield", "jl_f_arrayset", "jl_f_memoryrefset", "jl_f_memoryrefswap")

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
            for (i, op) in enumerate(user.arguments)
                op == val && i <= length(user.called_operand.parameters) &&
                    follow_address!(walk, user.called_operand.parameters[i], nothing)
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
    mark_caught_error_stores!(mod, primalf, args_activity, read_later)::Nothing

Ask for a check of every store through an error that code in `mod` caught, right before it. The handler
of the check (`check_caught_error_store!`) has the activity analysis: it raises if the number has a
derivative, when the program gets there. A dynamic call says that what it gets from the error may be
read later (`note_read_later!`), so the method that it reaches checks its stores: `read_later` has the parameters
of `primalf` for which such a call has said it, as for `mark_constant_storage!`. libEnzyme may take such an operand
for active, as it does with all that an earlier dynamic call returned. It stays active then, and the call only says it
if all the arrays and mutable objects in the operand are part of the error (`caught_operand_flag`).
"""
function mark_caught_error_stores!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE}, read_later::Vector{Pair{Int, Tuple}},
    )::Nothing
    walk = CaughtErrorWalk(mod)
    for read in caught_exception_reads(mod)
        walk.origins[read] = read
        push!(walk.todo, read)
    end
    for (n, places) in read_later
        param = primalf.parameters[n]
        # Such a call says that all that the argument leads to may be read.
        constant = args_activity[n] == API.DFT_CONSTANT
        (constant || args_activity[n] == API.DFT_DUP_ARG) && ((), ANY_OFFSET, true) in places || continue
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
    checked = Set{LLVM.Function}()
    if !isempty(walk.stores) || !isempty(walk.operands)
        check, fty = constant_storage_check!(mod)
        i32 = LLVM.Int32Type()
        builder = IRBuilder()
        for (call, i) in walk.operands
            ptr = call.arguments[i]
            n = i - first(dynamic_call_operands(call)) + 1
            note_read_later!(call, Tuple{Int, Vector{Int}, Int, Bool}[(n, Int[], ANY_OFFSET, true)])
            push!(checked, call.parent.parent)
            origin = walk.origins[ptr]
            # What libEnzyme says about the argument decides.
            (origin === nothing || (comes_from(walk.own, origin) && !comes_from(walk.noted, origin))) && continue
            position!(builder, LLVM.before(call))
            flag = origin == ptr ? ConstantInt(LLVM.Int1Type(), true) :
                call_origin_test!(builder, origin_test!(walk.mod, ONLY_CAUGHT_DATA, only_caught_data), LLVM.Value[origin, ptr])
            call!(builder, fty, check, LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT_OPERAND), flag, ConstantInt(i32, n)])
        end
        for (store, ptr) in walk.stores
            args = LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT)]
            origin = walk.origins[ptr]
            object = pointed_object(ptr)
            # One search for all that the program writes into an array, where it gets the array.
            object !== nothing && get(walk.origins, object, nothing) === nothing && (object = nothing)
            object === nothing || (origin = walk.origins[object])
            if origin !== nothing
                status = comes_from(walk.noted, origin) ? NOTED_ARGUMENT : comes_from(walk.given, origin) ? GIVEN_ARGUMENT : 0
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

# What a check of a store says of the origin (`mark_caught_error_stores!`): whether it may be one of `walk.given` or
# one of `walk.noted`.
const GIVEN_ARGUMENT = 1
const NOTED_ARGUMENT = 2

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
            next = same_memory(base)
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
            for (i, op) in enumerate(user.arguments)
                op == ptr && i <= length(called.parameters) || continue
                noted ? note_holder!(walk, called.parameters[i]) : follow_holder!(walk, called.parameters[i])
            end
        elseif is_block_copy(user) && user.arguments[2] == ptr
            noted ? note_holder!(walk, user.arguments[1]) : follow_holder!(walk, user.arguments[1])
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
    elseif isa(user, LLVM.PtrToIntInst)
        # BLAS gets its arrays this way on Julia 1.10.
        follow_address!(walk, user, origin)
    elseif isa(user, LLVM.Instruction)
        # A load, a cast, an address in it, a part of a tuple, or a tuple with it.
        noted && isa(user, LLVM.ExtractValueInst) && push!(walk.noted, user)
        follow_caught!(walk, user, origin)
    end
    return nothing
end

function add_caught_store!(walk::CaughtErrorWalk, store::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Nothing
    (store, ptr) in walk.stores || push!(walk.stores, (store, ptr))
    return nothing
end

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
    body = differentiates_body(called)
    dispatched = dynamic_call_operands(call)
    for (i, op) in enumerate(call.arguments)
        op == val || continue
        if body
            i <= length(called.parameters) && follow_caught!(walk, called.parameters[i], nothing)
        elseif dispatched !== nothing && !last(dispatched) && i > first(dispatched)
            (call, i) in walk.operands || push!(walk.operands, (call, i))
        end
    end
    dispatched === nothing && writes_caught(call, val) && add_caught_store!(walk, call, val)
    # What a call returns may be part of the error, or new.
    follow_caught!(walk, call, origin)
    return nothing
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
        may_store_through(call, i, summaries) && return true
    end
    return false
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

const LEADS_TO_ADDRESS = "enzymejl_leads_to_address"
const HOLDS_MEMORY_OF = "enzymejl_holds_memory_of"

# A function in `mod` that calls `f` with an object, unless that is null, and with another object or an address.
function origin_test!(mod::LLVM.Module, name::String, f::Function)::LLVM.Function
    haskey(mod.functions, name) && return mod.functions[name]
    by_address = name == LEADS_TO_ADDRESS
    test = LLVM.Function(
        mod, name, LLVM.FunctionType(LLVM.Int1Type(), [object_type(), by_address ? LLVM.Int64Type() : object_type()]),
    )
    test.linkage = LLVM.Linkage.Internal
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
    ret!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, found, unsafe_to_llvm(builder, true)))
    position!(builder, LLVM.at_end(done))
    ret!(builder, LLVM.ConstantInt(LLVM.Int1Type(), false))
    LLVM.dispose(builder)
    return test
end

# How many objects such a test looks at in an error, and in what is compared with it.
const MAX_CAUGHT_OBJECTS = 1_000_000
const MAX_COMPARED_OBJECTS = 10_000

"""
    only_caught_data(caught, operand)::Bool

Whether `operand`, which a dynamic call gets, leads to an array or a mutable object, and `caught`, which comes from an
error, leads to all of them. If `operand` leads to anything else as well, or to more than `MAX_COMPARED_OBJECTS`, the
answer is no: a method may write active data there.
"""
function only_caught_data(@nospecialize(caught), @nospecialize(operand))::Bool
    leads_to_data(operand) || return false
    data = reached_data(operand, MAX_COMPARED_OBJECTS)
    (data === nothing || isempty(data)) && return false
    of_caught = reached_data(caught, MAX_CAUGHT_OBJECTS)
    return of_caught !== nothing && issubset(data, of_caught)
end

leads_to_data(@nospecialize(obj))::Bool =
    !(isbits(obj) || obj isa Union{Type, Module, Symbol, String, Method, Core.MethodInstance, Core.SimpleVector})

# The addresses of the arrays and mutable objects that `root` leads to, or `nothing` if there are more than `limit`.
function reached_data(@nospecialize(root), limit::Int)::Union{Nothing, Set{UInt}}
    data = Set{UInt}()
    met = Base.IdSet{Any}()
    todo = Any[root]
    while !isempty(todo)
        obj = pop!(todo)
        (leads_to_data(obj) && !(obj in met)) || continue
        length(met) < limit || return nothing
        push!(met, obj)
        if is_array_object(obj)
            add_array_data!(data, todo, obj)
            continue
        end
        ismutable(obj) && push!(data, UInt(pointer_from_objref(obj)))
        add_fields!(todo, obj)
    end
    return data
end

# Add what the fields of `obj` hold to `todo`. Of a task, that is its result: a `TaskFailedException` holds the task.
function add_fields!(todo::Vector{Any}, @nospecialize(obj))::Nothing
    if obj isa Task
        isdefined(obj, :result) && push!(todo, getfield(obj, :result))
        return nothing
    end
    for i in 1:Core.nfields(obj)
        isdefined(obj, i) && push!(todo, getfield(obj, i))
    end
    return nothing
end

function add_array_data!(data::Set{UInt}, todo::Vector{Any}, @nospecialize(array))::Nothing
    isempty(array) && return nothing
    # Arrays of other shapes can have the same data, on Julia 1.11 and later also from another element on.
    start = @static VERSION < v"1.11-" ? pointer(array) : pointer(array isa Array ? array.ref.mem : array)
    push!(data, UInt(start))
    (isbitstype(eltype(array)) || Base.isbitsunion(eltype(array))) && return nothing
    for i in eachindex(array)
        isassigned(array, i) && push!(todo, array[i])
    end
    return nothing
end

"""
    leads_to_address(root, address::Int)::Bool

Whether `address` is in the memory of an array or a mutable object that one can reach from `root`.
"""
function leads_to_address(@nospecialize(root), address::Int)::Bool
    met = Base.IdSet{Any}()
    todo = Any[root]
    while !isempty(todo)
        obj = pop!(todo)
        (leads_to_data(obj) && !(obj in met)) || continue
        length(met) < MAX_CAUGHT_OBJECTS || return true
        push!(met, obj)
        if is_array_object(obj)
            in_array(obj, address) && return true
            in_object(obj, address) && return true
            (isbitstype(eltype(obj)) || Base.isbitsunion(eltype(obj))) && continue
            for i in eachindex(obj)
                isassigned(obj, i) && push!(todo, obj[i])
            end
            continue
        end
        ismutable(obj) && in_object(obj, address) && return true
        add_fields!(todo, obj)
    end
    return false
end

"""
    holds_memory_of(root, target)::Bool

Whether one can reach `target` from `root`, or an array that shares elements with it.
"""
function holds_memory_of(@nospecialize(root), @nospecialize(target))::Bool
    start, stop = element_range(target)
    met = Base.IdSet{Any}()
    todo = Any[root]
    while !isempty(todo)
        obj = pop!(todo)
        (leads_to_data(obj) && !(obj in met)) || continue
        obj === target && return true
        length(met) < MAX_CAUGHT_OBJECTS || return true
        push!(met, obj)
        if is_array_object(obj)
            if start < stop
                from, to = element_range(obj)
                from < stop && start < to && return true
            end
            (isbitstype(eltype(obj)) || Base.isbitsunion(eltype(obj))) && continue
            for i in eachindex(obj)
                isassigned(obj, i) && push!(todo, obj[i])
            end
            continue
        end
        add_fields!(todo, obj)
    end
    return false
end

is_array_object(@nospecialize(obj))::Bool = obj isa Array || (@static VERSION < v"1.11-" ? false : obj isa GenericMemory)

# The first address of the elements of `obj` and the one after them, or two equal ones if it has none. From Julia 1.11
# on, the memory of a `Vector` counts, into which it can still grow.
function element_range(@nospecialize(obj))::Tuple{Int, Int}
    is_array_object(obj) || return 0, 0
    data = @static VERSION < v"1.11-" ? obj : obj isa Array ? obj.ref.mem : obj
    isempty(data) && return 0, 0
    start = Int(pointer(data))
    return start, start + max(sizeof(data), 1)
end

# Whether `address` is in the elements of `array`, or in the memory that a `Vector` can still grow into.
function in_array(@nospecialize(array), address::Int)::Bool
    start, stop = element_range(array)
    return start <= address < stop
end

# Whether `address` is in the fields of the mutable object `obj`, or in the header of an array.
function in_object(@nospecialize(obj), address::Int)::Bool
    start = Int(pointer_from_objref(obj))
    size = obj isa Array ? 5 * sizeof(Int) : (@static VERSION < v"1.11-" ? false : obj isa GenericMemory) ? 2 * sizeof(Int) : sizeof(typeof(obj))
    return start <= address < start + size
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

# The flag of operand `n` of the dynamic call `call` (`CaughtErrorWalk`), numbered as in `read_later_operands`.
function caught_operand_flag(call::LLVM.CallInst, n::Int)::Union{Nothing, LLVM.Value}
    inst = call.prev
    while isa(inst, LLVM.CallInst) && called_function_name(inst) == CONSTANT_STORAGE_CHECK
        storage_check_kind(inst) == CHECK_CAUGHT_OPERAND && convert(Int, inst.arguments[4]::LLVM.ConstantInt) == n &&
            return inst.arguments[3]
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
        status == NOTED_ARGUMENT || may_lack_shadow(gutils, origin) || return nothing
        stores_active(gutils, store, ptr) || return nothing
        there = if status == NOTED_ARGUMENT && get_runtime_activity(gutils)
            lacks_shadow!(B, gutils, ptr)
        elseif length(orig.arguments) > 4
            is_part_of_origin!(gutils, origin, orig.arguments[5], status == NOTED_ARGUMENT)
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

# Whether `origin` leads to `object`, or to an array that shares its elements (`holds_memory_of`), and has no shadow
# itself unless `noted`. The search runs once, right after the function gets `object`.
function is_part_of_origin!(
        gutils::GradientUtils, @nospecialize(origin::LLVM.Value), @nospecialize(object::LLVM.Value), noted::Bool,
    )::LLVM.Value
    target = new_from_original(gutils, object)
    builder = IRBuilder()
    position!(builder, after_definition(target))
    from = noted ? new_from_original(gutils, origin) : origin_without_shadow!(builder, gutils, origin, Dict{LLVM.Value, LLVM.Value}())
    found = if origin == object
        LLVM.icmp!(builder, LLVM.API.LLVMIntNE, from, no_object())
    else
        holds_memory_of!(builder, from, target)
    end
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

# Whether `origin`, or one of those it is chosen from, may have no shadow.
function may_lack_shadow(gutils::GradientUtils, @nospecialize(origin::LLVM.Value))::Bool
    met = Set{LLVM.Value}()
    todo = LLVM.Value[origin]
    while !isempty(todo)
        cur = pop!(todo)
        (cur in met || isa(cur, LLVM.Constant)) && continue
        push!(met, cur)
        if is_merged_origin(cur)
            append!(todo, choices(cur))
        elseif get_runtime_activity(gutils) || is_constant_value(gutils, cur)
            return true
        end
    end
    return false
end

"""
    origin_without_shadow!(B, gutils, origin, merged)::LLVM.Value

The object `origin` in the derivative, or null if it has a shadow: what is stored there keeps its derivative
then. `merged` has what stands for the merges that were met.
"""
function origin_without_shadow!(
        B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(origin::LLVM.Value), merged::Dict{LLVM.Value, LLVM.Value},
    )::LLVM.Value
    isa(origin, LLVM.Constant) && return origin
    known = get(merged, origin, nothing)
    known === nothing || return known
    if !is_merged_origin(origin)
        is_constant_value(gutils, origin) && return new_from_original(gutils, origin)
        get_runtime_activity(gutils) || return no_object()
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
    isa(store, LLVM.StoreInst) && return may_be_active(gutils, store.operands[1], summaries)
    for op in (isa(store, LLVM.CallInst) ? collect(LLVM.Value, store.arguments) : collect(LLVM.Value, store.operands))
        (op == ptr || isa(op, LLVM.Constant)) && continue
        may_be_active(gutils, op, summaries) && return true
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
