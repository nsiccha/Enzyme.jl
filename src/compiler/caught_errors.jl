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
- `flags`: the values that may be, or point into, what an error leads to. Each has a flag, an `i1` that is
  available where the value is and says whether it does when the program runs. `nothing`: not known, so what
  libEnzyme says about the value decides.
- `holders`: memory of the program that has such a value in it, such as a stack slot.
- `merges`: phis and selects among the values, each with the one that merges the flags.
- `tests`: the calls that compute a flag (`shares_caught_data`).
- `stores`: the instructions that may write there, each with the pointer.
- `operands`: the dynamic calls that get such a value, each with the index of the argument.
"""
struct CaughtErrorWalk
    mod::LLVM.Module
    todo::Vector{LLVM.Value}
    flags::Dict{LLVM.Value, Union{Nothing, LLVM.Value}}
    holders::Set{LLVM.Value}
    merges::Vector{Tuple{LLVM.Instruction, LLVM.Value}}
    tests::Vector{LLVM.Instruction}
    stores::Vector{Tuple{LLVM.Instruction, LLVM.Value}}
    operands::Vector{Tuple{LLVM.CallInst, Int}}
end
CaughtErrorWalk(mod::LLVM.Module) = CaughtErrorWalk(
    mod, LLVM.Value[], Dict{LLVM.Value, Union{Nothing, LLVM.Value}}(), Set{LLVM.Value}(),
    Tuple{LLVM.Instruction, LLVM.Value}[], LLVM.Instruction[], Tuple{LLVM.Instruction, LLVM.Value}[],
    Tuple{LLVM.CallInst, Int}[],
)

flag_constant(val::Bool)::LLVM.ConstantInt = LLVM.ConstantInt(LLVM.Int1Type(), val)

# Runtime functions that `julia.call` calls to write into the object that they get first.
const OBJECT_WRITERS = ("jl_f_setfield", "jl_f_swapfield", "jl_f_arrayset", "jl_f_memoryrefset", "jl_f_memoryrefswap")

function follow_caught!(walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(flag::Union{Nothing, LLVM.Value}))::Nothing
    holds_pointer(val.value_type) || return nothing
    # A flag that is found later replaces one that is not known.
    haskey(walk.flags, val) && (flag === nothing || walk.flags[val] !== nothing) && return nothing
    walk.flags[val] = flag
    push!(walk.todo, val)
    return nothing
end

function follow_holder!(walk::CaughtErrorWalk, @nospecialize(ptr::LLVM.Value))::Nothing
    base = first(constant_field_pointer(ptr))
    base in walk.holders && return nothing
    push!(walk.holders, base)
    haskey(walk.flags, base) || push!(walk.todo, base)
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
    mark_caught_error_stores!(mod::LLVM.Module, primalf::LLVM.Function)::Nothing

Ask for a check of every store through an error that code in `mod` caught, right before it. The handler
of the check (`check_caught_error_store!`) has the activity analysis: it raises if the number has a
derivative, when the program gets there. A dynamic call says that what it gets from the error may be
read later (`note_read_later!`) and gets it as constant (`caught_operand_flag`), so the method that it
reaches checks its stores.
"""
function mark_caught_error_stores!(mod::LLVM.Module, primalf::LLVM.Function)::Nothing
    walk = CaughtErrorWalk(mod)
    for read in caught_exception_reads(mod)
        follow_caught!(walk, read, flag_constant(true))
    end
    while !isempty(walk.todo)
        val = pop!(walk.todo)
        # The walk adds uses of its own.
        for user in LLVM.Value[u.user for u in val.uses]
            haskey(walk.flags, val) ? follow_caught_use!(walk, val, user, walk.flags[val]) : follow_holder_use!(walk, val, user)
        end
    end
    set_merged_flags!(walk)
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
            flag = walk.flags[ptr]
            flag === nothing && continue
            position!(builder, LLVM.before(call))
            call!(builder, fty, check, LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT_OPERAND), flag, ConstantInt(i32, n)])
        end
        for (store, ptr) in walk.stores
            args = LLVM.Value[ptr, ConstantInt(i32, CHECK_CAUGHT)]
            flag = walk.flags[ptr]
            flag === nothing || push!(args, flag)
            position!(builder, LLVM.before(store))
            call!(builder, fty, check, args)
            push!(checked, store.parent.parent)
        end
        dispose(builder)
    end
    drop_unused_flags!(walk)
    isempty(checked) || withdraw_checked_callees!(checked, primalf)
    return nothing
end

# What `user` does with memory that holds a value of `walk.flags`.
function follow_holder_use!(walk::CaughtErrorWalk, @nospecialize(ptr::LLVM.Value), @nospecialize(user::LLVM.Value))::Nothing
    if isa(user, LLVM.LoadInst)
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
                op == ptr && i <= length(called.parameters) && follow_holder!(walk, called.parameters[i])
            end
        elseif is_block_copy(user) && user.arguments[2] == ptr
            follow_holder!(walk, user.arguments[1])
        end
    end
    return nothing
end

function is_block_copy(call::LLVM.CallInst)::Bool
    name = called_function_name(call)
    return startswith(name, "llvm.memcpy.") || startswith(name, "llvm.memmove.")
end

# What `user` does with `val`, which has `flag` in `walk.flags`.
function follow_caught_use!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), @nospecialize(user::LLVM.Value),
        @nospecialize(flag::Union{Nothing, LLVM.Value}),
    )::Nothing
    if isa(user, LLVM.CallInst)
        follow_caught_call!(walk, val, user, flag)
    elseif isa(user, LLVM.StoreInst)
        user.operands[1] == val && follow_holder!(walk, user.operands[2])
        user.operands[2] == val && add_caught_store!(walk, user, val)
    elseif isa(user, LLVM.AtomicRMWInst) || isa(user, LLVM.AtomicCmpXchgInst)
        user.operands[1] == val && add_caught_store!(walk, user, val)
    elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
        merge_flags!(walk, user)
    elseif isa(user, LLVM.InsertValueInst) || isa(user, LLVM.InsertElementInst)
        # There may be other pointers beside it.
        follow_caught!(walk, user, nothing)
    elseif isa(user, LLVM.RetInst)
        fn = user.parent.parent
        for u in fn.uses
            call = u.user
            isa(call, LLVM.CallInst) && call.called_operand == fn && follow_caught!(walk, call, nothing)
        end
    elseif isa(user, LLVM.Instruction)
        # A load, a cast, an address in it, or a part of a tuple.
        follow_caught!(walk, user, flag)
    end
    return nothing
end

function add_caught_store!(walk::CaughtErrorWalk, store::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Nothing
    (store, ptr) in walk.stores || push!(walk.stores, (store, ptr))
    return nothing
end

# Follow a phi or select with a flag that says whether the value taken has one that holds. Its operands are set
# once all flags are known (`set_merged_flags!`).
function merge_flags!(walk::CaughtErrorWalk, inst::LLVM.Instruction)::Nothing
    get(walk.flags, inst, nothing) === nothing || return nothing
    builder = IRBuilder()
    position!(builder, LLVM.before(inst))
    flag = isa(inst, LLVM.PHIInst) ? phi!(builder, LLVM.Int1Type()) :
        select!(builder, inst.operands[1], flag_constant(false), flag_constant(false))
    dispose(builder)
    push!(walk.merges, (inst, flag))
    follow_caught!(walk, inst, flag)
    return nothing
end

function flag_of(walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value))::LLVM.Value
    flag = get(walk.flags, val, nothing)
    return flag === nothing ? flag_constant(false) : flag
end

function set_merged_flags!(walk::CaughtErrorWalk)::Nothing
    for (inst, flag) in walk.merges
        if isa(flag, LLVM.PHIInst)
            append!(flag.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(flag_of(walk, val), bb) for (val, bb) in inst.incoming])
        elseif isa(flag, LLVM.SelectInst)
            flag.operands[2] = flag_of(walk, inst.operands[2])
            flag.operands[3] = flag_of(walk, inst.operands[3])
        end
    end
    return nothing
end

# Remove what only flags use that nothing asks for. A test searches all that the error leads to.
function drop_unused_flags!(walk::CaughtErrorWalk)::Nothing
    left = LLVM.Instruction[walk.tests; LLVM.Instruction[flag for (_, flag) in walk.merges if isa(flag, LLVM.Instruction)]]
    dropped = true
    while dropped
        dropped = false
        for i in length(left):-1:1
            isempty(left[i].uses) || continue
            LLVM.erase!(left[i])
            deleteat!(left, i)
            dropped = true
        end
    end
    return nothing
end

function follow_caught_call!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), call::LLVM.CallInst, @nospecialize(flag::Union{Nothing, LLVM.Value}),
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
    # The callee does not know the flag.
    ((body && isa(flag, LLVM.Instruction)) || (!body && dispatched === nothing)) && writes_caught(call, val) &&
        add_caught_store!(walk, call, val)
    if flag !== nothing && is_tracked_object(val) && is_tracked_object(call)
        # What a call returns may be part of the error, or new.
        haskey(walk.flags, call) || follow_caught!(walk, call, sharing_flag!(walk, val, call, flag))
    else
        follow_caught!(walk, call, flag)
    end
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

# The flag of `result`, which the call `result` returned for `val` with `flag`.
function sharing_flag!(
        walk::CaughtErrorWalk, @nospecialize(val::LLVM.Value), result::LLVM.CallInst, @nospecialize(flag::LLVM.Value),
    )::LLVM.Value
    test = sharing_test!(walk.mod)
    builder = IRBuilder()
    position!(builder, LLVM.before(LLVM.next(result)))
    shares = call!(builder, test.function_type, test, LLVM.Value[flag, val, result])
    result.debug_location === nothing || (shares.debug_location = result.debug_location)
    dispose(builder)
    push!(walk.tests, shares)
    return shares
end

# A function in `mod` that calls `shares_caught_data` if its first argument holds.
function sharing_test!(mod::LLVM.Module)::LLVM.Function
    haskey(mod.functions, SHARES_CAUGHT_DATA) && return mod.functions[SHARES_CAUGHT_DATA]
    object = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    i1 = LLVM.Int1Type()
    test = LLVM.Function(mod, SHARES_CAUGHT_DATA, LLVM.FunctionType(i1, [i1, object, object]))
    test.linkage = LLVM.Linkage.Internal
    push!(test.function_attributes, EnumAttribute(:noinline))
    push!(test.function_attributes, StringAttribute("enzyme_inactive"))
    push!(test.function_attributes, StringAttribute("enzyme_no_escaping_allocation"))
    entry, search, done = BasicBlock(test, "entry"), BasicBlock(test, "search"), BasicBlock(test, "done")
    builder = LLVM.IRBuilder()
    position!(builder, LLVM.at_end(entry))
    reinsert_gcmarker!(test, builder)
    flag, val, result = test.parameters
    br!(builder, flag, search, done)
    position!(builder, LLVM.at_end(search))
    shares = emit_apply_generic!(builder, LLVM.Value[unsafe_to_llvm(builder, shares_caught_data), val, result])
    ret!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, shares, unsafe_to_llvm(builder, true)))
    position!(builder, LLVM.at_end(done))
    ret!(builder, flag_constant(false))
    LLVM.dispose(builder)
    return test
end

# How many objects `shares_caught_data` looks at on each side before it takes them for shared.
const MAX_CAUGHT_OBJECTS = 10_000

"""
    shares_caught_data(caught, result)::Bool

Whether one can reach the same array or mutable object from `caught`, which comes from an error, and from
`result`, which a call returned for it.
"""
function shares_caught_data(@nospecialize(caught), @nospecialize(result))::Bool
    leads_to_data(result) || return false
    of_result = reached_data(result)
    of_result === nothing && return true
    isempty(of_result) && return false
    of_caught = reached_data(caught)
    of_caught === nothing && return true
    return !isdisjoint(of_result, of_caught)
end

leads_to_data(@nospecialize(obj))::Bool =
    !(isbits(obj) || obj isa Union{Type, Module, Symbol, String, Method, Core.MethodInstance, Task, Core.SimpleVector})

# The addresses of the arrays and mutable objects that `root` leads to, or `nothing` if there are too many.
function reached_data(@nospecialize(root))::Union{Nothing, Set{UInt}}
    data = Set{UInt}()
    met = Base.IdSet{Any}()
    todo = Any[root]
    while !isempty(todo)
        obj = pop!(todo)
        (leads_to_data(obj) && !(obj in met)) || continue
        length(met) < MAX_CAUGHT_OBJECTS || return nothing
        push!(met, obj)
        if obj isa Array || (@static VERSION < v"1.11-" ? false : obj isa GenericMemory)
            add_array_data!(data, todo, obj)
            continue
        end
        ismutable(obj) && push!(data, UInt(pointer_from_objref(obj)))
        for i in 1:Core.nfields(obj)
            isdefined(obj, i) && push!(todo, getfield(obj, i))
        end
    end
    return data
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

# The handler of a check that `mark_caught_error_stores!` put before a store. `orig` has the pointer and its flag.
function check_caught_error_store!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    ptr = orig.arguments[1]
    flag = length(orig.arguments) > 2 ? orig.arguments[3] : nothing
    unknown = flag === nothing && !is_constant_value(gutils, ptr)
    unknown && !get_runtime_activity(gutils) && return nothing
    store = checked_store(orig)
    store === nothing && return nothing
    always = !unknown && (flag === nothing || isa(flag, LLVM.ConstantInt))
    last = B.insert_block.terminator
    always && last !== nothing && haskey(last.metadata, RAISES_FOR_STORE) && return nothing
    stores_active(gutils, store, ptr) || return nothing
    message = caught_error_message(store)
    if always
        last === nothing || (last.metadata[RAISES_FOR_STORE] = LLVM.MDNode(LLVM.Metadata[]))
        raise_constant_storage!(B, orig, message)
    else
        raise_overwritten_read!(B, orig, message, unknown ? lacks_shadow!(B, gutils, ptr) : new_from_original(gutils, flag))
    end
    return nothing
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
