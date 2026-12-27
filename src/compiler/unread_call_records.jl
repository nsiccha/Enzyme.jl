# The records a call takes by reference, back on the stack (repair `unread_call_records`).
#
# Julia passes an immutable such as a `view` by reference: the caller fills a stack slot, the
# record, and gives the callee its address. An augmented forward pass returns before the reverse
# pass runs, so libEnzyme makes each slot the reverse pass may need, and its shadow, a Julia object
# and returns both in the tape. Often the reverse pass turns out not to need them: that of the
# callee has what it reads in a tape of its own, and `removeDeadArgs!` drops the record from its
# arguments. Nothing reads the two members of the tape then, but they keep the records on the heap:
# LLVM does not take a member out of a tape, and Julia's `AllocOpt` moves no object to the stack
# that is passed to a call or that holds references among other fields. Each call of a function
# that passes a `view` on allocated two objects that way.
#
# Here such a record goes back to the stack, and the tape holds `nothing` in its place. The
# augmented forward pass then has the form it has where it is inlined into the derivative, where
# libEnzyme does this itself. As there, nothing the record refers to is a root for the record's
# sake once the forward pass is done: the reverse pass roots what it reads.

# Where a cache holds a reference: in the slots at `offset` (`tape_offset`), or with `inner`, in the
# smaller caches that those slots hold, at `inner`.
struct HeldReference
    offset::Tuple{Int, Int}
    inner::Union{Nothing, HeldReference}
end

nesting(::Nothing)::Int = 0
nesting(held::HeldReference)::Int = 1 + nesting(held.inner)

# A value that holds a reference in its member at the index path: the reference itself, or a cache
# that holds it.
const ReferenceHolder = Tuple{LLVM.Value, Vector{Cuint}, Union{Nothing, HeldReference}}

# On a parameter of a shared derivative (`shared_callees.jl`), whose code the module has that made
# it and no other, and on the argument of a call by address in those: the derivative does not read
# the argument (`reference_unread`), or only borrows that address (`borrowed_address`, also for a
# record with references). A shared derivative keeps the arguments it does not read, as its callers
# rely on its signature.
const UNREAD_ARGUMENT_ATTR = "enzymejl_unread_argument"
const BORROWED_ADDRESS_ATTR = "enzymejl_borrowed_address"

is_argument_mark(@nospecialize(attr::LLVM.Attribute))::Bool =
    attr isa LLVM.StringAttribute && (attr.kind == UNREAD_ARGUMENT_ATTR || attr.kind == BORROWED_ADDRESS_ATTR)

# Whether each argument of `call` that is `val` has the mark `kind`, there or on the declaration.
function marked_arguments(call::LLVM.CallInst, val::LLVM.Value, kind::String)::Bool
    call.called_operand != val && isempty(call.operand_bundles) || return false
    fn = call.called_operand
    for (i, arg) in enumerate(collect(call.arguments))
        arg == val || continue
        haskey(call.argument_attributes[i], kind) && continue
        fn isa LLVM.Function && i <= length(LLVM.parameters(fn)) && haskey(fn.parameter_attributes[i], kind) ||
            return false
    end
    return true
end

# Accepts the uses (`tape_uses`) of a value that holds a reference, `held` in the cache `cache` or
# the value itself, that do not read the reference. Whatever else takes the reference from there
# goes to `todo`.
struct ReferenceReads
    cache::LLVM.Value
    held::Union{Nothing, HeldReference}
    todo::Vector{ReferenceHolder}
end

# The caches that a store through `ptr` puts a value into, which itself holds the reference at
# `held`, are holders too. `at` is where in the value.
function hold_in_caches!(todo::Vector{ReferenceHolder}, @nospecialize(ptr::LLVM.Value), at::Int, held::Union{Nothing, HeldReference}, dl::LLVM.DataLayout)::Bool
    nesting(held) < TRACKED_TAPE_NESTING || return false
    caches = tape_sources(ptr; into = true)
    # None for a cache in the tape of a reverse pass that no caller in the module gets to.
    (caches === nothing || isempty(caches)) && return false
    for cache in caches
        offset = tape_offset(dl, ptr, cache)
        offset isa Tuple || return false
        push!(todo, (cache, Cuint[], HeldReference((offset[1] + at, offset[2]), held)))
    end
    return true
end

# The members of what `load` reads from the cache that may be the reference, or hold it, are
# holders.
function hold_loaded!(check::ReferenceReads, load::LLVM.LoadInst)::Bool
    load.volatile && return false
    dl = frame_layout(load)
    from = tape_offset(dl, LLVM.operands(load)[1], check.cache)
    from === :none && return true
    from isa Tuple || return false
    T = LLVM.value_type(load)
    size = Int(LLVM.storage_size(dl, T))
    slot = check.held.offset
    step = gcd(from[2], slot[2])
    at = slot[1] - from[1]
    step == 0 || (at = mod(at, step))
    # The end of a reference that starts before what is read.
    before = step == 0 ? at : at - step
    -sizeof(Ptr{Cvoid}) < before < 0 && return false
    while 0 <= at < size
        path = reference_path(dl, T, at)
        path === nothing && return false
        push!(check.todo, (load, path, check.held.inner))
        step == 0 && break
        at += step
    end
    return true
end

function tape_use(check::ReferenceReads, @nospecialize(user::LLVM.Value), @nospecialize(val::LLVM.Value), whole::Bool)::Bool
    # Whether `val` points into a cache. What is done to the cache, but for a load, reads nothing.
    cache = check.held !== nothing
    if user isa LLVM.LoadInst
        return cache && hold_loaded!(check, user)
    elseif user isa LLVM.StoreInst
        value, ptr = LLVM.operands(user)
        value == val || return cache
        return whole && !user.volatile && hold_in_caches!(check.todo, ptr, 0, check.held, frame_layout(user))
    elseif user isa LLVM.ICmpInst
        # `nothing` is no more NULL than the record.
        return cache || any(Base.Fix2(isa, LLVM.PointerNull), LLVM.operands(user))
    elseif user isa LLVM.CallInst
        marked_arguments(user, val, UNREAD_ARGUMENT_ATTR) && return true
        fn = user.called_operand
        fn isa LLVM.Function || return false
        if is_object_write_barrier(LLVM.name(fn))
            return cache || user.arguments[1] != val
        elseif !cache
            return false
        elseif is_tape_copy(user)
            user.arguments[1] == val && return true
            larger = tape_sources(user.arguments[1])
            (larger === nothing || isempty(larger)) && return false
            for to in larger
                push!(check.todo, (to, Cuint[], check.held))
            end
            return whole
        end
        return is_tracked_tape_free(user) || only_writes_tape(user, val)
    end
    return false
end

# An aggregate, such as the tape of a call, stored into a cache.
function tape_member_use(check::ReferenceReads, user::LLVM.Value, val::LLVM.Value, path::Vector{Cuint})::Bool
    user isa LLVM.StoreInst && !user.volatile && LLVM.operands(user)[1] == val || return false
    dl = frame_layout(user)
    at, _ = member_offset(dl, LLVM.value_type(val), path)
    return hold_in_caches!(check.todo, LLVM.operands(user)[2], at, check.held, dl)
end

"""
    reference_unread(holders::Vector{ReferenceHolder})::Bool

Whether nothing reads the reference that each of `holders` holds. It is followed through tapes, the
functions that pass them on (`tape_uses`), and the caches of the loops around a call, where another
reference could then take its place.
"""
function reference_unread(holders::Vector{ReferenceHolder})::Bool
    todo = copy(holders)
    seen = Set{ReferenceHolder}()
    while !isempty(todo)
        holder = pop!(todo)
        holder in seen && continue
        push!(seen, holder)
        val, path, held = holder
        tape_uses(ReferenceReads(val, held, todo), val; path) || return false
    end
    return true
end

# Whether the function `f` does nothing with its parameter `i`, a pointer, but pass it on to others
# that do nothing with it.
function parameter_unread(f::LLVM.Function, i::Int)::Bool
    haskey(f.parameter_attributes[i], UNREAD_ARGUMENT_ATTR) && return true
    LLVM.isdeclaration(f) && return false
    return reference_unread(ReferenceHolder[(LLVM.parameters(f)[i], Cuint[], nothing)])
end

# An object that a function allocates, and what `record_uses!` learns of its uses there.
struct CallRecord
    object::LLVM.CallInst
    # The type a stack slot for it has, and its size.
    type::LLVM.LLVMType
    size::Int
    # Whether it holds Julia references.
    references::Bool
    # The address computations at a constant offset into it.
    addresses::Vector{LLVM.GetElementPtrInst}
    # The calls that take its address.
    calls::Vector{LLVM.CallInst}
    # The values outside of the function's own use of it that hold the reference to it.
    holders::Vector{ReferenceHolder}
end

# What the type tag `tag` of an allocation stands for, or `nothing` if that is unknown. A module
# compiled for a package image has names where a session has addresses, and `names` holds their
# values (see `RetainedSymbols`).
function tagged_type(tag::LLVM.Value, names::Union{Nothing, Dict{String, Any}})
    if names !== nothing
        base, _ = get_base_and_offset(tag; offsetAllowed = false, inttoptr = true)
        base isa LLVM.GlobalVariable && haskey(names, base.name) && return names[base.name]
    end
    known, T = absint(tag, nothing, false, false, true)
    return known ? T : nothing
end

# `inst` as a `CallRecord`, or `nothing`: an object of a constant size and a known type that is not
# a cache of a loop.
function call_record(inst::LLVM.Instruction, names::Union{Nothing, Dict{String, Any}})::Union{Nothing, CallRecord}
    is_fresh_object(inst) && !haskey(LLVM.metadata(inst), "enzyme_cache_alloc") || return nothing
    _, bytes, tag = inst.arguments
    bytes isa LLVM.ConstantInt || return nothing
    T = tagged_type(tag, names)
    T isa DataType && isconcretetype(T) && !ismutabletype(T) || return nothing
    size = convert(Int, bytes)
    size > 0 && sizeof(T) == size || return nothing
    type = struct_to_llvm(T)
    Int(LLVM.API.LLVMABISizeOfType(frame_layout(inst), type)) == size || return nothing
    return CallRecord(
        inst, type, size, any_jltypes(type), LLVM.GetElementPtrInst[], LLVM.CallInst[], ReferenceHolder[],
    )
end

# Whether the pointer `ptr` is a Julia reference, not an address computed from one.
is_reference(@nospecialize(ptr::LLVM.Value))::Bool = LLVM.value_type(ptr).addrspace == Tracked

# Whether `value` holds a Julia reference that the GC must find: not a constant, such as the
# `nothing` that `zero_allocation` fills a record with.
needs_root(@nospecialize(value::LLVM.Value))::Bool = !(value isa LLVM.Constant) && any_jltypes(LLVM.value_type(value))

# Whether `call` is one of the LLVM intrinsics that only read or write the memory at `ptr`. One that
# copies into it is not, for a record with references: Julia's GC lowering roots a reference in a
# stack slot from the store that puts it there.
function only_accesses(call::LLVM.CallInst, ptr::LLVM.Value, references::Bool)::Bool
    name = LLVM.name(call.called_operand)
    startswith(name, "llvm.lifetime.") && return true
    startswith(name, "llvm.memset.") && return true
    startswith(name, "llvm.memcpy.") || startswith(name, "llvm.memmove.") || return false
    return !references || call.arguments[1] != ptr
end

# Whether `call` only borrows the address `ptr` of a record: no copy of the address is left when it
# returns, and with `references` it stores no reference there.
function borrows_address(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), references::Bool, seen::Set{LLVM.Value})::Bool
    call.called_operand != ptr && isempty(call.operand_bundles) || return false
    call.tailcall_kind == LLVM.TailCallKind.MustTail && return false
    fn = call.called_operand
    fn isa LLVM.Function && only_accesses(call, ptr, references) && return true
    callee = defined_callee(call)
    callee === nothing && return marked_arguments(call, ptr, BORROWED_ADDRESS_ATTR)
    for (i, arg) in enumerate(collect(call.arguments))
        arg == ptr || continue
        i <= length(LLVM.parameters(callee)) || return false
        borrowed_address(LLVM.parameters(callee)[i], references, seen) || return false
    end
    return true
end

# `borrows_address` for the function that takes the address as `param`.
function borrowed_address(param::LLVM.Value, references::Bool, seen::Set{LLVM.Value})::Bool
    todo = LLVM.Value[param]
    while !isempty(todo)
        ptr = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        for u in LLVM.uses(ptr)
            user = LLVM.user(u)
            if user isa LLVM.BitCastInst || user isa LLVM.GetElementPtrInst || user isa LLVM.PHIInst ||
                    user isa LLVM.SelectInst || user isa LLVM.AddrSpaceCastInst && !is_reference(user)
                push!(todo, user)
            elseif user isa LLVM.StoreInst
                value = LLVM.operands(user)[1]
                value == ptr && return false
                references && needs_root(value) && return false
            elseif user isa LLVM.CallInst
                borrows_address(user, ptr, references, seen) || return false
            elseif !(user isa LLVM.LoadInst || user isa LLVM.ICmpInst)
                return false
            end
        end
    end
    return true
end

# Mark what the shared derivatives `mod` defines do with their arguments, for the modules that call
# them later.
function mark_shared_arguments!(mod::LLVM.Module)::Bool
    changed = false
    for f in LLVM.functions(mod)
        is_defined_shared_callee(f) && !LLVM.isdeclaration(f) || continue
        for (i, param) in enumerate(LLVM.parameters(f))
            LLVM.value_type(param) isa LLVM.PointerType || continue
            attrs = f.parameter_attributes[i]
            if parameter_unread(f, i)
                push!(attrs, StringAttribute(UNREAD_ARGUMENT_ATTR, ""))
                changed = true
            end
            if !is_reference(param) && borrowed_address(param, true, Set{LLVM.Value}())
                push!(attrs, StringAttribute(BORROWED_ADDRESS_ATTR, ""))
                changed = true
            end
        end
    end
    return changed
end

is_entry_instruction(inst::LLVM.Instruction)::Bool = LLVM.parent(inst) == LLVM.entry(LLVM.parent(LLVM.parent(inst)))

"""
    record_uses!(record::CallRecord)::Bool

Whether the function that allocates `record` may have it in a stack slot, but for the references to
it in `record.holders`, which this fills. The function reads and writes the record, and calls borrow
its address (`borrows_address`). It stores a reference that needs a root into the record only at a
constant offset: there Julia's GC lowering finds the slot and roots the reference.
"""
function record_uses!(record::CallRecord)::Bool
    dl = frame_layout(record.object)
    # Each address of the record with its offset, `nothing` if that is not a constant.
    todo = Tuple{LLVM.Value, Union{Nothing, Int}}[(record.object, 0)]
    seen = Set{LLVM.Value}()
    borrowed = Set{LLVM.Value}()
    while !isempty(todo)
        ptr, offset = pop!(todo)
        ptr in seen && continue
        push!(seen, ptr)
        reference = is_reference(ptr)
        for u in LLVM.uses(ptr)
            user = LLVM.user(u)
            if user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst
                !reference && is_reference(user) && return false
                push!(todo, (user, offset))
            elseif user isa LLVM.GetElementPtrInst
                step = gep_offset(dl, user)
                at = offset === nothing || step === nothing || step[2] != 0 ? nothing : offset + step[1]
                at !== nothing && 0 <= at <= record.size ? push!(record.addresses, user) : (at = nothing)
                push!(todo, (user, at))
            elseif user isa LLVM.LoadInst
                user.volatile && return false
            elseif user isa LLVM.StoreInst
                user.volatile && return false
                value, address = LLVM.operands(user)
                if value == ptr
                    reference && offset == 0 && address != ptr || return false
                    if writes_frame(user)
                        loads = frame_loads(user, Cuint[]; across = true)
                        loads === nothing && return false
                        for (load, path) in loads
                            push!(record.holders, (load, path, nothing))
                        end
                    else
                        hold_in_caches!(record.holders, address, 0, nothing, dl) || return false
                    end
                elseif offset === nothing && needs_root(value)
                    return false
                end
            elseif user isa LLVM.InsertValueInst
                reference && offset == 0 || return false
                push!(record.holders, (user, value_indices(user), nothing))
            elseif user isa LLVM.PHIInst || user isa LLVM.SelectInst
                # An address from an earlier iteration would be that of the same slot.
                !reference && (user isa LLVM.SelectInst || is_entry_instruction(record.object)) || return false
                push!(todo, (user, nothing))
            elseif user isa LLVM.CallInst && reference
                fn = user.called_operand
                fn isa LLVM.Function && isempty(user.operand_bundles) || return false
                if is_object_write_barrier(LLVM.name(fn))
                    offset == 0 || return false
                else
                    startswith(LLVM.name(fn), "llvm.memset.") && only_writes_tape(user, ptr) || return false
                end
            elseif user isa LLVM.CallInst
                borrows_address(user, ptr, record.references, borrowed) || return false
                push!(record.calls, user)
            elseif !(user isa LLVM.ICmpInst && !reference)
                return false
            end
        end
    end
    return true
end

# Replace `from`, a reference to a record or an address computed from one, by `to`, the same address
# in a stack slot, in each of its uses that `record_uses!` accepts. What keeps the reference gets
# `none`.
function move_record!(from::LLVM.Instruction, to::LLVM.Value, none::LLVM.Value)
    todo = Tuple{LLVM.Instruction, LLVM.Value}[(from, to)]
    dead = LLVM.Instruction[]
    B = LLVM.IRBuilder()
    while !isempty(todo)
        from, to = pop!(todo)
        push!(dead, from)
        for user in LLVM.Value[LLVM.user(u) for u in LLVM.uses(from)]
            LLVM.position!(B, LLVM.before(user))
            if user isa LLVM.BitCastInst
                # Only typed pointers have casts of this kind.
                T = LLVM.PointerType(LLVM.value_type(user).element_type, LLVM.value_type(to).addrspace)
                push!(todo, (user, bitcast!(B, to, T)))
            elseif user isa LLVM.AddrSpaceCastInst
                LLVM.replace_uses!(user, addrspacecast!(B, to, LLVM.value_type(user)))
                push!(dead, user)
            elseif user isa LLVM.GetElementPtrInst
                indices = LLVM.Value[index for index in collect(LLVM.operands(user))[2:end]]
                moved = gep!(B, LLVM.source_element_type(user), to, indices)
                moved isa LLVM.GetElementPtrInst && (moved.inbounds = user.inbounds)
                push!(todo, (user, moved))
            elseif user isa LLVM.CallInst && is_object_write_barrier(LLVM.name(user.called_operand))
                # A stack slot takes no barrier.
                if user.arguments[1] == from
                    LLVM.erase!(user)
                else
                    replace_operand!(user, from, none)
                end
            elseif user isa LLVM.CallInst
                _, byte, bytes = user.arguments
                memset = LLVM.memset!(B, to, byte, bytes, 1)
                memset.debug_location = user.debug_location
                LLVM.erase!(user)
            elseif user isa LLVM.LoadInst || user isa LLVM.StoreInst && LLVM.operands(user)[1] != from
                replace_operand!(user, from, to)
            else
                replace_operand!(user, from, none)
            end
        end
    end
    for inst in Iterators.reverse(dead)
        LLVM.erase!(inst)
    end
    LLVM.dispose(B)
    return nothing
end

function replace_operand!(user::LLVM.Instruction, from::LLVM.Value, to::LLVM.Value)
    operands = LLVM.operands(user)
    if LLVM.value_type(to) != LLVM.value_type(from) && to isa LLVM.Constant
        to = LLVM.const_bitcast(to, LLVM.value_type(from))
    end
    for i in eachindex(operands)
        operands[i] == from && (operands[i] = to)
    end
    return nothing
end

# Give the function that allocates `record` a stack slot in its place.
function record_to_stack!(record::CallRecord)
    object = record.object
    for address in record.addresses
        address.inbounds = true
    end
    for call in record.calls
        # A call marked `tail` may not read the stack of its caller.
        call.tailcall && (call.tailcall = false)
    end
    f = LLVM.parent(LLVM.parent(object))
    B = LLVM.IRBuilder()
    LLVM.position!(B, LLVM.at_begin(LLVM.entry(f)))
    slot = alloca!(B, record.type, "call_record")
    # As the object's.
    slot.alignment = record.size > sizeof(Ptr{Cvoid}) ? 16 : sizeof(Ptr{Cvoid})
    from_type = LLVM.value_type(object)
    to = LLVM.value_type(slot)
    address = LLVM.isopaque(to) ? slot : bitcast!(B, slot, LLVM.PointerType(from_type.element_type, to.addrspace))
    LLVM.dispose(B)
    move_record!(object, address, unsafe_nothing_to_llvm(LLVM.parent(f)))
    return nothing
end

"""
    stack_unread_call_records!(mod::LLVM.Module, names = nothing)::Bool

Put each object back on the stack that a function of `mod` allocates for its own use and that of the
functions it calls (`record_uses!`), and otherwise only keeps where nothing reads it
(`reference_unread`): in a tape whose reverse pass does not need it. An object that is not kept
anywhere is left to `AllocOpt`. Also mark what the shared derivatives of `mod` do with their
arguments (`mark_shared_arguments!`). `names` holds the values of the names in a module compiled for
a package image (`tagged_type`).
"""
function stack_unread_call_records!(mod::LLVM.Module, names::Union{Nothing, Dict{String, Any}} = nothing)::Bool
    changed = false
    records = CallRecord[]
    for f in LLVM.functions(mod), bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
        record = call_record(inst, names)
        record === nothing || push!(records, record)
    end
    for record in records
        record_uses!(record) && !isempty(record.holders) && reference_unread(record.holders) || continue
        record_to_stack!(record)
        changed = true
    end
    return mark_shared_arguments!(mod) || changed
end

struct StackUnreadCallRecords
    names::Union{Nothing, Dict{String, Any}}
end
(pass::StackUnreadCallRecords)(mod::LLVM.Module)::Bool = stack_unread_call_records!(mod, pass.names)

StackUnreadCallRecordsPass(names::Union{Nothing, Dict{String, Any}} = nothing) =
    ModulePass("enzyme_stack_unread_call_records", StackUnreadCallRecords(names))
