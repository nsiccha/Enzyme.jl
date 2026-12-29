# Arrays of numbers that a function reaches through a global.
#
# What Enzyme reads from a global is constant, so it drops the derivative of what a function
# stores there. That loses a derivative if a `Const` argument is the same array and the function
# reads it afterwards. This file finds such arrays, for the check in `overwritten_reads.jl`.

"""
    GlobalArray(root, steps, objects, users, behind, shadowed)

An array of numbers that the code reaches from a global. `root` is an address in the code, and
each of `steps` leads on: it has the byte at which a reference is, counted from the address or in
the object reached last, and the type of the object that it refers to. Without steps, the array
itself is at `root`. A first step at `BINDING_VALUE` leads to what a global variable refers to, whose binding is at
`root`.

`objects` has the values that are the array, for each function, and `users` the functions that have
such a value or call one of `users`.

It may also stand for all arrays that one can reach from an object that holds some, such as a pool of buffers
(`holds_arrays`). `behind` then has the references that each function gets from there through a call.

Enzyme may give a reference that a call returns a derivative of its own. With `shadowed`, only that one value is
the array (`split_returned`).
"""
struct GlobalArray
    root::LLVM.Value
    steps::Vector{Tuple{Int, DataType}}
    objects::Dict{LLVM.Function, Vector{LLVM.Value}}
    users::Set{LLVM.Function}
    behind::Dict{LLVM.Function, Vector{LLVM.Value}}
    shadowed::Bool
end
GlobalArray((root, steps)::Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}) = GlobalArray(
    root, steps, Dict{LLVM.Function, Vector{LLVM.Value}}(), Set{LLVM.Function}(), Dict{LLVM.Function, Vector{LLVM.Value}}(), false,
)

# Julia 1.12 and later get the value of a global variable without a declared type from a function
# (`jl_get_binding_value_seqcst`), not from a byte of its binding.
const BINDING_VALUE = -1

# How many values the search for the way from a global to one object follows (`WaySearch`).
const MAX_WAY_VALUES = 256

# The address space of the address of an array's data.
const ARRAY_DATA = 13

is_literal_address(@nospecialize(val::LLVM.Value))::Bool = isa(val, LLVM.ConstantInt) || isa(val, LLVM.GlobalVariable)

# The type of the object to which the reference `load` refers, if it is known. For a reference at an
# address in the code, that can be the type of what is there now.
function referred_type(load::LLVM.LoadInst, @nospecialize(from::LLVM.Value), at::Int, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    if isa(from, LLVM.GlobalVariable) && at == 0
        # Julia 1.12 and later load the address of an object that is a constant.
        found = julia_value_of_slot(from, enzyme_ctx)
        found === nothing || return Core.Typeof(something(found))
    end
    load.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked) || return nothing
    legal, T, _ = abs_typeof(load, enzyme_ctx)
    legal && isa(T, DataType) && isconcretetype(T) && return T
    # The code may store another object there later, so `abs_typeof` does not say what is there now
    # (`reads_changing_memory`). What the check finds with this type is compared again when the code runs.
    isa(from, LLVM.ConstantInt) && is_known_address(from, enzyme_ctx) || return nothing
    object = convert(UInt, from)
    field = reference_type_at(type_of_object_at(object), at)
    field === nothing && return nothing
    T = something(field)
    isa(T, DataType) && isconcretetype(T) && return T
    held = unsafe_load(reinterpret(Ptr{Ptr{Cvoid}}, object + at))
    return held == C_NULL ? nothing : type_of_object_at(reinterpret(UInt, held))
end

# Addresses below this one are tags of types that Julia keeps in a table.
const FIRST_OBJECT_ADDRESS = UInt(4096)

# The alias tags of loads and stores in an object (`tbaa`), not in the memory of an array or behind a `Ptr`.
const OBJECT_TAGS = (
    "jtbaa_mutab", "jtbaa_immut", "jtbaa_binding", "jtbaa_arrayptr", "jtbaa_arraysize", "jtbaa_arraylen",
    "jtbaa_arrayflags", "jtbaa_arrayoffset", "jtbaa_arrayselbyte",
)

"""
    record_literal_objects!(enzyme_ctx, mod)

Record the addresses of the objects that the code of `mod` holds as numbers (`literal_object_at`). Julia 1.12 and
later give each object a name instead.

Call this before any pass of LLVM runs on `mod`. `InstCombine` adds the offset of a field to the address of its
object, and what is before a field is no type: it can be another reference, or a type that is not that of an object
there. The code of a derivative that `mod` contains is optimized already (`mark_optimized!`) and is left out.
"""
function record_literal_objects!(enzyme_ctx::EnzymeContext, mod::LLVM.Module)::Nothing
    VERSION < v"1.12-" || return nothing
    found, seen = Set{UInt}(enzyme_ctx.literal_objects), Set{LLVM.Value}()
    for fn in mod.functions
        haskey(fn.function_attributes, OPTIMIZED_ATTRIBUTE) && continue
        for bb in fn.blocks, inst in bb.instructions, op in inst.operands
            has_constants(op) || continue
            add_object_addresses!(found, op, seen)
            is_in_object(inst, op) || continue
            address = number_under(op)
            address === nothing || push!(found, address)
        end
    end
    copy!(enzyme_ctx.literal_objects, sort!(collect(found)))
    return nothing
end

const OPTIMIZED_ATTRIBUTE = "enzymejl_optimized"

# Mark the functions of a derivative that LLVM has optimized, for a derivative of it.
function mark_optimized!(mod::LLVM.Module)::Nothing
    VERSION < v"1.12-" || return nothing
    for fn in mod.functions
        (isempty(fn.blocks) || haskey(fn.function_attributes, OPTIMIZED_ATTRIBUTE)) && continue
        push!(fn.function_attributes, StringAttribute(OPTIMIZED_ATTRIBUTE))
    end
    return nothing
end

has_constants(@nospecialize(val::LLVM.Value))::Bool = isa(val, LLVM.ConstantExpr) || isa(val, LLVM.ConstantAggregate)

# Add the numbers in the constant `val` that its type, or that of a part of it, says to be objects.
function add_object_addresses!(found::Set{UInt}, val::LLVM.Constant, seen::Set{LLVM.Value})::Nothing
    val in seen && return nothing
    push!(seen, val)
    ty = val.value_type
    if isa(ty, LLVM.PointerType)
        # Julia writes an object as `{}*` first and then makes it a tracked pointer.
        is_object = LLVM.addrspace(ty) in (Tracked, Derived) || (!LLVM.isopaque(ty) && ty == LLVM.PointerType(LLVM.StructType(LLVMType[])))
        address = is_object ? number_under(val) : nothing
        address === nothing || push!(found, address)
    end
    for op in val.operands
        has_constants(op) && add_object_addresses!(found, op, seen)
    end
    return nothing
end

# Whether `ptr` is the address at which `inst` loads or stores in an object.
function is_in_object(inst::LLVM.Instruction, @nospecialize(ptr::LLVM.Value))::Bool
    if isa(inst, LLVM.StoreInst)
        inst.operands[2] == ptr || return false
    elseif !isa(inst, LLVM.LoadInst)
        (isa(inst, LLVM.CallInst) && is_memory_copy(inst)) || return false
    end
    haskey(inst.metadata, "tbaa") || return false
    tag = inst.metadata["tbaa"].operands[1]
    name = isa(tag, LLVM.MDNode) && !isempty(tag.operands) ? tag.operands[1] : nothing
    return isa(name, LLVM.MDString) && convert(String, name) in OBJECT_TAGS
end

# The number to which the constant address `val` adds the offset of a field.
function number_under(@nospecialize(val::LLVM.Value))::Union{Nothing, UInt}
    while isa(val, LLVM.ConstantExpr) &&
            val.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.IntToPtr, LLVM.Opcode.GetElementPtr)
        val = val.operands[1]
    end
    isa(val, LLVM.ConstantInt) || return nothing
    address = convert(UInt, val)
    return address < FIRST_OBJECT_ADDRESS ? nothing : address
end

# The address of the object in the code that has the byte at `address`, or `nothing` if there is none.
function literal_object_at(enzyme_ctx::Union{EnzymeContext, Nothing}, address::UInt)::Union{Nothing, UInt}
    enzyme_ctx === nothing && return nothing
    i = searchsortedlast(enzyme_ctx.literal_objects, address)
    i == 0 && return nothing
    object = enzyme_ctx.literal_objects[i]
    object == address && return object
    T = type_of_object_at(object)
    return isconcretetype(T) && !is_array_or_memory(T) && fieldcount(T) > 0 && address - object < Core.sizeof(T) ? object : nothing
end

# Whether an address in the code is that of an object, or of a reference to one, for sure.
is_known_address(root::LLVM.GlobalVariable, ::Union{EnzymeContext, Nothing})::Bool = true
function is_known_address(root::LLVM.ConstantInt, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    address = convert(UInt, root)
    return literal_object_at(enzyme_ctx, address) === address
end

type_of_object_at(address::UInt)::DataType = Core.Typeof(Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, address)))

# The type of the object at `root`, an address in the code, or `nothing` if the address of an object is there instead.
function literal_object_type(@nospecialize(root::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    isa(root, LLVM.ConstantInt) && return type_of_object_at(convert(UInt, root))
    julia_value_of_slot(root::LLVM.GlobalVariable, enzyme_ctx) === nothing || return nothing
    return type_unless_empty(root, enzyme_ctx)
end

# The type of the object with the address `val` in the code, or `nothing` if it is not known or a memory without
# elements. Julia has one such memory for all empty arrays of a type, which can neither hold numbers nor grow.
function type_unless_empty(@nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, DataType}
    legal, T, _ = abs_typeof(val, enzyme_ctx)
    (legal && isa(T, DataType)) || return nothing
    if T.name.name === :GenericMemory
        found, memory = absint(val, enzyme_ctx, false, true)
        found && iszero(length(memory)::Int) && return nothing
    end
    return T
end

is_array_or_memory(T::DataType)::Bool = T <: Array || T.name.name === :GenericMemory

# Whether a load may find a reference to an object at the byte `at` of `root`, an address in the code. The function
# may choose between objects of different types, and read a field only where it has the right one.
function may_refer_at(@nospecialize(root::LLVM.Value), at::Int, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    isa(root, LLVM.GlobalVariable) && julia_value_of_slot(root, enzyme_ctx) !== nothing && return at == 0
    T = literal_object_type(root, enzyme_ctx)
    return T !== nothing && !is_array_or_memory(T) && has_reference_at(T, at)
end

# A way from an address in the code to an object (`GlobalArray`): the address and the steps.
const GlobalWay = Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}

# The search for the ways to one object. `active` are the values that are being followed, so that the next object of
# a list ends the search in a loop, and `filled` the memory whose stores are being followed. It gives up after `left`
# more values.
struct WaySearch
    enzyme_ctx::Union{EnzymeContext, Nothing}
    active::Set{LLVM.Value}
    filled::Set{LLVM.Value}
    left::Base.RefValue{Int}
end
WaySearch(enzyme_ctx::Union{EnzymeContext, Nothing}) =
    WaySearch(enzyme_ctx, Set{LLVM.Value}(), Set{LLVM.Value}(), Ref(MAX_WAY_VALUES))

# The address `base` plus `bytes` plus each value in `terms` times its factor. `nodecayed_phis!` splits an address that
# depends on a branch into a base and an offset that both do, so the offset can only be known with the base.
struct WayAddress
    base::LLVM.Value
    bytes::Int
    terms::Vector{Tuple{LLVM.Value, Int}}
end

function WayAddress(
        @nospecialize(ptr::LLVM.Value), bytes::Int, terms::Vector{Tuple{LLVM.Value, Int}}, inst::LLVM.Instruction,
        search::WaySearch,
    )
    while true
        base, at = get_base_and_offset(ptr; inttoptr = true, inst)
        if isa(base, LLVM.ConstantInt)
            # The number may be the address of a field.
            address = convert(UInt, base)
            object = literal_object_at(search.enzyme_ctx, address)
            object === nothing || return WayAddress(LLVM.ConstantInt(base.value_type, object), bytes + at + Int(address - object), terms)
        end
        ptr = base
        bytes += at
        (isa(ptr, LLVM.GetElementPtrInst) && length(ptr.operands) == 2) || break
        size = LLVM.abi_size(inst.parent.parent.parent.datalayout, ptr.source_element_type)
        bytes += add_terms!(terms, ptr.operands[2], Int(size))
        ptr = ptr.operands[1]
    end
    return WayAddress(ptr, bytes, terms)
end

# Add `val` times `factor` to the sum of `terms` and the number that this returns.
function add_terms!(terms::Vector{Tuple{LLVM.Value, Int}}, @nospecialize(val::LLVM.Value), factor::Int)::Int
    isa(val, LLVM.ConstantInt) && return convert(Int, val) * factor
    op = isa(val, LLVM.Instruction) ? val.opcode : nothing
    if op == LLVM.Opcode.Add || op == LLVM.Opcode.Sub || op == LLVM.Opcode.Mul || op == LLVM.Opcode.Shl
        a, b = val.operands[1], val.operands[2]
        op == LLVM.Opcode.Add && return add_terms!(terms, a, factor) + add_terms!(terms, b, factor)
        op == LLVM.Opcode.Sub && return add_terms!(terms, a, factor) + add_terms!(terms, b, -factor)
        if isa(b, LLVM.ConstantInt)
            op == LLVM.Opcode.Mul && return add_terms!(terms, a, factor * convert(Int, b))
            op == LLVM.Opcode.Shl && 0 <= convert(Int, b) < 63 && return add_terms!(terms, a, factor << convert(Int, b))
        end
    end
    push!(terms, (val, factor))
    return 0
end

chosen_values(phi::LLVM.PHIInst)::Vector{LLVM.Value} = LLVM.Value[first(incoming) for incoming in phi.incoming]
chosen_values(select::LLVM.SelectInst)::Vector{LLVM.Value} = LLVM.Value[select.operands[2], select.operands[3]]

# Whether the choice `val` is the one with the same number as the choice `base`.
chosen_together(@nospecialize(val::LLVM.Value), base::LLVM.PHIInst)::Bool = isa(val, LLVM.PHIInst) && val.parent == base.parent
chosen_together(@nospecialize(val::LLVM.Value), base::LLVM.SelectInst)::Bool =
    isa(val, LLVM.SelectInst) && val.operands[1] == base.operands[1]

# The address with the `i`th value that its base may be.
function chosen_address(address::WayAddress, i::Int, inst::LLVM.Instruction, search::WaySearch)::WayAddress
    base = address.base::Union{LLVM.PHIInst, LLVM.SelectInst}
    bytes, terms = address.bytes, Tuple{LLVM.Value, Int}[]
    for (val, factor) in address.terms
        if chosen_together(val, base)
            bytes += add_terms!(terms, chosen_value(val, base, i), factor)
        else
            push!(terms, (val, factor))
        end
    end
    return WayAddress(chosen_values(base)[i], bytes, terms, inst, search)
end

chosen_value(select::LLVM.SelectInst, ::LLVM.SelectInst, i::Int)::LLVM.Value = select.operands[i + 1]
function chosen_value(phi::LLVM.PHIInst, base::LLVM.PHIInst, i::Int)::LLVM.Value
    _, from = base.incoming[i]
    for (val, bb) in phi.incoming
        bb == from && return val
    end
    error("a phi has no value for a predecessor of its block")
end

# The offsets that the address may have, or none if they are not known. Two terms may depend on each other, so each
# must then have a single value.
function possible_bytes(address::WayAddress)::Vector{Int}
    sums = Int[address.bytes]
    for (val, factor) in address.terms
        found = Set{Int}()
        add_constants!(found, val, Set{LLVM.Value}()) || return Int[]
        length(found) == 1 || length(address.terms) == 1 || return Int[]
        sums = Int[sum + factor * c for sum in sums for c in found]
    end
    return sort!(sums)
end

# Add the numbers that `val` may be. Returns `false` if it may be something else than a constant.
function add_constants!(found::Set{Int}, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    terms = Tuple{LLVM.Value, Int}[]
    bytes = add_terms!(terms, val, 1)
    if isempty(terms)
        push!(found, bytes)
        return true
    end
    length(terms) == 1 || return false
    choice, factor = only(terms)
    (isa(choice, LLVM.PHIInst) || isa(choice, LLVM.SelectInst)) || return false
    # What a loop adds to its own offset is not followed.
    choice in seen && return bytes == 0 && factor == 1
    push!(seen, choice)
    inner = Set{Int}()
    for v in chosen_values(choice)
        add_constants!(inner, v, seen) || return false
    end
    for c in inner
        push!(found, bytes + factor * c)
    end
    return true
end

# The declared type of the reference to another object that one of the type `T` has at the byte `at`, or `nothing` if
# there is no reference.
function reference_type_at(T::DataType, at::Int)::Union{Nothing, Some}
    (isconcretetype(T) && T.layout != C_NULL) || return nothing
    desc = Base.DataTypeFieldDesc(T)
    for i in 1:fieldcount(T)
        first_byte = Int(fieldoffset(T, i))
        F = fieldtype(T, i)
        if desc[i].isptr
            first_byte == at && return Some{Any}(F)
            continue
        end
        isa(F, DataType) && first_byte <= at < first_byte + Core.sizeof(F) && return reference_type_at(F, at - first_byte)
    end
    return nothing
end
has_reference_at(T::DataType, at::Int)::Bool = reference_type_at(T, at) !== nothing

# Where the memory at an address may be: at a byte of an object that a global leads to (`in_objects`), or in memory of
# the function that holds a reference to an object. That is one that a global leads to (`held`), or the object
# `references[i][1]`, which the instruction `references[i][2]` uses.
struct WayEnds
    in_objects::Vector{Tuple{GlobalWay, Int}}
    held::Vector{GlobalWay}
    references::Vector{Tuple{LLVM.Value, LLVM.Instruction}}
end
WayEnds() = WayEnds(Tuple{GlobalWay, Int}[], GlobalWay[], Tuple{LLVM.Value, LLVM.Instruction}[])

"""
    ways_from_global(load, search = WaySearch(enzyme_ctx))::Vector{GlobalWay}

The ways on which the reference `load` may be reached from an address in the code. There can be several, as the
function may choose between two objects, or get another one from each call. LLVM may also load a reference in each
branch and use either later. The last step has the type `Nothing` if the type of the object that `load` refers to
is not known. The elements of another array are no such way: whether it is long enough is only known where the
function checks that.
"""
function ways_from_global(load::LLVM.LoadInst, search::WaySearch)::Vector{GlobalWay}
    ends = WayEnds()
    add_way_ends!(ends, load.operands[1], 0, load, search)
    ways = ways_at_ends(ends, load, search)
    for (object, inst) in unique(ends.references)
        union!(ways, ways_to_object(object, inst, search))
    end
    return ways
end

is_binding_read(call::LLVM.CallInst)::Bool =
    isa(call.called_operand, LLVM.Function) && public_runtime_name(call.called_operand.name) == "jl_get_binding_value_seqcst"

# The ways to the value of the global variable that `call` reads. Its type is that of what the variable refers to now.
function ways_from_binding(call::LLVM.CallInst, search::WaySearch)::Vector{GlobalWay}
    ways = GlobalWay[]
    for (root, steps) in ways_to_object(call.arguments[1], call, search)
        isa(root, LLVM.GlobalVariable) && length(steps) == 1 || continue
        found = julia_value_of_slot(root, search.enzyme_ctx)
        (found !== nothing && isa(something(found), Core.Binding)) || continue
        push!(ways, (root, [(BINDING_VALUE, bound_type(something(found)))]))
    end
    return ways
end

# The type of the value of a global variable, or `Nothing` if it has none yet.
function bound_type(binding::Core.Binding)::DataType
    variable, world = binding.globalref, Base.get_world_counter()
    Base.invoke_in_world(world, isdefined, variable.mod, variable.name)::Bool || return Nothing
    return Core.Typeof(Base.invoke_in_world(world, getglobal, variable.mod, variable.name))
end

# The ways on which `load` gets a reference from an object that a global leads to, at one of `ends`.
function ways_at_ends(ends::WayEnds, load::LLVM.LoadInst, search::WaySearch)::Vector{GlobalWay}
    ways = unique(ends.held)
    for ((root, steps), at) in ends.in_objects
        if isempty(steps)
            may_refer_at(root, at, search.enzyme_ctx) || continue
            T = referred_type(load, root, at, search.enzyme_ctx)
        else
            _, S = last(steps)
            (is_array_or_memory(S) || S <: Ptr || !has_reference_at(S, at)) && continue
            T = referred_type(load, load.operands[1], at, search.enzyme_ctx)
        end
        if T === nothing
            load.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked) || continue
            T = Nothing
        end
        way = (root, [steps; (at, T)])
        way in ways || push!(ways, way)
    end
    return ways
end

# Add where the memory `offset` bytes after `ptr`, which `inst` uses, may be.
function add_way_ends!(
        ends::WayEnds, @nospecialize(ptr::LLVM.Value), offset::Int, inst::LLVM.Instruction, search::WaySearch,
    )::Nothing
    add_way_ends!(ends, WayAddress(ptr, offset, Tuple{LLVM.Value, Int}[], inst, search), inst, search)
    return nothing
end

function add_way_ends!(ends::WayEnds, address::WayAddress, inst::LLVM.Instruction, search::WaySearch)::Nothing
    from = address.base
    chosen = isa(from, LLVM.PHIInst) || isa(from, LLVM.SelectInst)
    if !chosen && !isempty(address.terms)
        for bytes in possible_bytes(address)
            add_way_ends!(ends, WayAddress(from, bytes, Tuple{LLVM.Value, Int}[]), inst, search)
        end
        return nothing
    end
    at = address.bytes
    if is_literal_address(from)
        is_known_address(from, search.enzyme_ctx) || return nothing
        push!(ends.in_objects, ((from, Tuple{Int, DataType}[]), at))
        return nothing
    end
    (from in search.active || search.left[] <= 0) && return nothing
    push!(search.active, from)
    search.left[] -= 1
    if chosen
        for i in 1:length(chosen_values(from))
            add_way_ends!(ends, chosen_address(address, i, inst, search), inst, search)
        end
    elseif isa(from, LLVM.AllocaInst) || is_fresh_object(from)
        add_held!(ends, from, at, search)
    elseif isa(from, LLVM.LoadInst)
        held = WayEnds()
        add_way_ends!(held, from.operands[1], 0, from, search)
        add_in_held!(ends, held, ways_at_ends(held, from, search), at, search)
    elseif isa(from, LLVM.CallInst)
        add_returned!(ends, from, at, search)
    elseif isa(from, LLVM.ExtractValueInst)
        held = WayEnds()
        add_in_value!(held, from.operands[1], value_offset_of(from), from, search)
        add_in_held!(ends, held, held.held, at, search)
    elseif isa(from, LLVM.Argument)
        add_given!(ends, from, at, search)
    end
    delete!(search.active, from)
    return nothing
end

# Add the byte `at` of each object to which `held` has a reference. `ways` lead to those from a global.
function add_in_held!(ends::WayEnds, held::WayEnds, ways::Vector{GlobalWay}, at::Int, search::WaySearch)::Nothing
    for way in unique(ways)
        push!(ends.in_objects, (way, at))
    end
    for (object, inst) in unique(held.references)
        add_way_ends!(ends, object, at, inst, search)
    end
    return nothing
end

# The ways to the object `val`, which `inst` uses.
function ways_to_object(@nospecialize(val::LLVM.Value), inst::LLVM.Instruction, search::WaySearch)::Vector{GlobalWay}
    ends = WayEnds()
    add_way_ends!(ends, val, 0, inst, search)
    # `unique!` would be compiled again, and with it all of Enzyme's compiler, when a package adds methods to `iterate`.
    return unique(GlobalWay[way for (way, at) in ends.in_objects if at == 0])
end

# The calls of the function that has the parameter `param`, with what they give for it.
function given_values(param::LLVM.Argument)::Vector{Tuple{LLVM.CallInst, LLVM.Value}}
    fn = param.parent
    position = findfirst(==(param), collect(LLVM.Value, fn.parameters))::Int
    found = Tuple{LLVM.CallInst, LLVM.Value}[]
    for u in fn.uses
        call = u.user
        (isa(call, LLVM.CallInst) && call.called_operand == fn) || continue
        push!(found, (call, call.arguments[position]))
    end
    return found
end

# Where the memory is that the calls of a function give it as `param`.
function add_given!(ends::WayEnds, param::LLVM.Argument, offset::Int, search::WaySearch)::Nothing
    for (call, given) in given_values(param)
        add_way_ends!(ends, given, offset, call, search)
    end
    return nothing
end

# The byte at which `inst` takes a part out of a struct, or puts one in.
function value_offset_of(inst::Union{LLVM.ExtractValueInst, LLVM.InsertValueInst})::Int
    indices = Int[Int(unsafe_load(LLVM.API.LLVMGetIndices(inst), k)) for k in 1:LLVM.API.LLVMGetNumIndices(inst)]
    off, _ = read_plan_aggregate_offset(inst.parent.parent.parent.datalayout, inst.operands[1].value_type, indices)
    return off
end

# Add the object whose reference `val`, a struct that `inst` uses, has at the byte `at`.
function add_in_value!(ends::WayEnds, @nospecialize(val::LLVM.Value), at::Int, inst::LLVM.Instruction, search::WaySearch)::Nothing
    ty = val.value_type
    if isa(ty, LLVM.PointerType)
        at == 0 && LLVM.addrspace(ty) == Tracked && push!(ends.references, (val, inst))
        return nothing
    end
    dl = inst.parent.parent.parent.datalayout
    if isa(val, LLVM.ConstantAggregate)
        for (k, part) in enumerate(val.operands)
            off, _ = read_plan_aggregate_offset(dl, ty, Int[k - 1])
            off <= at < off + Int(LLVM.abi_size(dl, part.value_type)) && add_in_value!(ends, part, at - off, inst, search)
        end
        return nothing
    end
    (isa(val, LLVM.Constant) || val in search.active || search.left[] <= 0) && return nothing
    push!(search.active, val)
    search.left[] -= 1
    if isa(val, LLVM.InsertValueInst)
        part, off = val.operands[2], value_offset_of(val)
        if off <= at < off + Int(LLVM.abi_size(dl, part.value_type))
            add_in_value!(ends, part, at - off, val, search)
        else
            add_in_value!(ends, val.operands[1], at, val, search)
        end
    elseif isa(val, LLVM.ExtractValueInst)
        add_in_value!(ends, val.operands[1], at + value_offset_of(val), val, search)
    elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        for choice in chosen_values(val)
            add_in_value!(ends, choice, at, val, search)
        end
    elseif isa(val, LLVM.LoadInst)
        add_from_place!(ends, val, at, search)
    elseif isa(val, LLVM.CallInst) && has_body(val)
        for ret in returns_of(val.called_operand::LLVM.Function)
            add_in_value!(ends, ret.operands[1], at, ret, search)
        end
    elseif isa(val, LLVM.Argument)
        for (call, given) in given_values(val)
            add_in_value!(ends, given, at, call, search)
        end
    end
    delete!(search.active, val)
    return nothing
end

# Add the object whose reference is at the byte `at` of the struct that `load` loads.
function add_from_place!(ends::WayEnds, load::LLVM.LoadInst, at::Int, search::WaySearch)::Nothing
    place = WayEnds()
    add_way_ends!(place, load.operands[1], at, load, search)
    append!(ends.held, place.held)
    append!(ends.references, place.references)
    for ((root, steps), byte) in place.in_objects
        S = isempty(steps) ? literal_object_type(root, search.enzyme_ctx) : last(last(steps))
        (S === nothing || is_array_or_memory(S) || S <: Ptr) && continue
        declared = reference_type_at(S, byte)
        declared === nothing && continue
        T = something(declared)
        push!(ends.held, (root, [steps; (byte, isa(T, DataType) && isconcretetype(T) ? T : Nothing)]))
    end
    return nothing
end

# The references that are put at the byte `at` of `slot`: local memory, an object that the function allocates, or
# the parameter for memory of the caller.
function add_held!(ends::WayEnds, @nospecialize(slot::LLVM.Value), at::Int, search::WaySearch)::Nothing
    slot in search.filled && return nothing
    push!(search.filled, slot)
    todo = Tuple{LLVM.Value, Int}[(slot, 0)]
    while !isempty(todo)
        cur, offset = pop!(todo)
        for u in cur.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, (user, offset))
            elseif isa(user, LLVM.GetElementPtrInst)
                moved = constant_gep_offset(user)
                moved === nothing || push!(todo, (user, offset + moved))
            elseif isa(user, LLVM.StoreInst) && user.operands[2] == cur
                val = user.operands[1]
                size = Int(LLVM.abi_size(user.parent.parent.parent.datalayout, val.value_type))
                offset <= at < offset + size && add_in_value!(ends, val, at - offset, user, search)
            elseif isa(user, LLVM.CallInst) && is_memory_copy(user)
                len = user.arguments[3]
                user.arguments[1] == cur || continue
                (at >= offset && (!isa(len, LLVM.ConstantInt) || at < offset + convert(Int, len))) || continue
                add_way_ends!(ends, user.arguments[2], at - offset, user, search)
            elseif isa(user, LLVM.CallInst) && at >= offset && has_body(user)
                callee = user.called_operand::LLVM.Function
                for (k, arg) in enumerate(user.arguments)
                    # Such as the struct that the function returns.
                    arg == cur && add_held!(ends, callee.parameters[k], at - offset, search)
                end
            end
        end
    end
    delete!(search.filled, slot)
    return nothing
end

function is_memory_copy(call::LLVM.CallInst)::Bool
    called = call.called_operand
    return isa(called, LLVM.Function) && (startswith(called.name, "llvm.memcpy") || startswith(called.name, "llvm.memmove"))
end

# The instructions with which `fn` returns a value.
function returns_of(fn::LLVM.Function)::Vector{LLVM.RetInst}
    found = LLVM.RetInst[]
    for bb in fn.blocks
        ret = bb.terminator
        isa(ret, LLVM.RetInst) && !isempty(ret.operands) && push!(found, ret)
    end
    return found
end

# What is at byte `at` of the object that `call` returns.
function add_returned!(ends::WayEnds, call::LLVM.CallInst, at::Int, search::WaySearch)::Nothing
    if is_binding_read(call)
        for way in ways_from_binding(call, search)
            push!(ends.in_objects, (way, at))
        end
    end
    has_body(call) || return nothing
    for ret in returns_of(call.called_operand::LLVM.Function)
        add_way_ends!(ends, ret.operands[1], at, ret, search)
    end
    return nothing
end

# The array types that the object at the end of `steps` may have. If its type is not known, as for a buffer that
# is not allocated yet, only an array of one of `types` matters.
function types_at_end(steps::Vector{Tuple{Int, DataType}}, types::Vector{DataType})::Vector{DataType}
    _, T = last(steps)
    T === Nothing && return types
    return is_number_array(T) ? DataType[T] : DataType[]
end

# The type of the array object at the address `ptr` in the code, from which `load` loads the address of
# its data, or which is given to a call.
function literal_array_type(
        @nospecialize(ptr::LLVM.Value), load::Union{Nothing, LLVM.LoadInst}, enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Union{Nothing, DataType}
    if load !== nothing && VERSION < v"1.11-"
        # Only an array has the address of its data at its start.
        LLVM.addrspace(load.value_type) == ARRAY_DATA || return nothing
        base, _ = get_base_and_offset(ptr; inttoptr = true, inst = load)
        isa(base, LLVM.ConstantInt) && is_known_address(base, enzyme_ctx) || return nothing
        return literal_object_type(base, enzyme_ctx)
    end
    ty = LLVM.PointerType(LLVM.StructType(LLVMType[]), LLVM.addrspace(ptr.value_type))
    (LLVM.addrspace(ptr.value_type) in (Tracked, Derived) && ptr.value_type == ty) || return nothing
    # The code also passes on the small tags that stand for some types (`small_typeof`).
    base, _ = get_base_and_offset(ptr; offsetAllowed = false, inttoptr = true)
    isa(base, LLVM.ConstantInt) && !is_known_address(base, enzyme_ctx) && return nothing
    return type_unless_empty(ptr, enzyme_ctx)
end

# Whether an object of type `T` holds arrays of numbers at places that the code may compute, as a pool of buffers does,
# or the values of a `Dict`.
function holds_arrays(T::DataType)::Bool
    (isconcretetype(T) && !is_number_array(T) && leads_to_numbers(T)) || return false
    is_array_or_memory(T) && return true
    return T <: Tuple && fieldcount(T) > 1 && allequal(fieldtypes(T)) && !Base.allocatedinline(fieldtype(T, 1))
end

# The type under which `global_arrays` lists an object of type `T`: `Nothing` stands for all arrays behind it.
function listed_type(T::Union{Nothing, DataType})::Union{Nothing, DataType}
    T === nothing && return nothing
    return is_number_array(T) ? T : holds_arrays(T) ? Nothing : nothing
end

"""
    global_arrays(mod, types, enzyme_ctx)::Vector{Tuple{DataType, GlobalArray}}

The arrays of numbers that the functions of `mod` reach from a global, with their types, and the objects that
hold such arrays, with the type `Nothing`. `types` are those of the arrays that they are compared with.
"""
function global_arrays(
        mod::LLVM.Module, types::Vector{DataType}, enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Vector{Tuple{DataType, GlobalArray}}
    found = Tuple{DataType, GlobalArray}[]
    known = Dict{GlobalWay, GlobalArray}()
    calls = Tuple{LLVM.Function, LLVM.CallInst}[]
    for fn in mod.functions, bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.LoadInst)
            isa(inst.value_type, LLVM.PointerType) || continue
            ways = ways_from_global(inst, WaySearch(enzyme_ctx))
            add_at_ways!(found, known, ways, types, fn, inst, enzyme_ctx)
            isempty(ways) || continue
            from, at = get_base_and_offset(inst.operands[1]; inttoptr = true, inst)
            if is_literal_address(from) && at == 0
                T = listed_type(literal_array_type(inst.operands[1], inst, enzyme_ctx))
                T === nothing || add_global_array!(found, known, T, (from, Tuple{Int, DataType}[]), fn, inst.operands[1])
            end
            add_literal_tuple!(found, known, fn, inst, WaySearch(enzyme_ctx))
        elseif isa(inst, LLVM.PHIInst) || isa(inst, LLVM.SelectInst)
            isa(inst.value_type, LLVM.PointerType) || continue
            for val in chosen_values(inst)
                add_chosen_array!(found, known, fn, inst, val, WaySearch(enzyme_ctx))
            end
        elseif isa(inst, LLVM.CallInst)
            has_body(inst) && push!(calls, (fn, inst))
            is_binding_read(inst) &&
                add_at_ways!(found, known, ways_from_binding(inst, WaySearch(enzyme_ctx)), types, fn, inst, enzyme_ctx)
            for arg in inst.arguments
                add_literal_array!(found, known, fn, inst, arg, enzyme_ctx)
            end
        elseif isa(inst, LLVM.StoreInst) || (isa(inst, LLVM.RetInst) && !isempty(inst.operands))
            add_literal_array!(found, known, fn, inst, inst.operands[1], enzyme_ctx)
        end
    end
    for (T, array) in found
        add_returned!(array.objects, calls)
        T === Nothing && add_behind!(array, calls)
        add_callers!(array.users, calls)
    end
    return found
end

# Add the arrays of numbers, and the objects that hold some, to which `ways` lead. `inst` gets the reference to them.
function add_at_ways!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{GlobalWay, GlobalArray}, ways::Vector{GlobalWay},
        types::Vector{DataType}, fn::LLVM.Function, inst::LLVM.Instruction, enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Nothing
    for (root, steps) in ways
        if isempty(steps)
            T = listed_type(literal_object_type(root, enzyme_ctx))
            T === nothing || add_global_array!(found, known, T, (root, steps), fn, inst)
            continue
        end
        at, S = last(steps)
        holds_arrays(S) && add_global_array!(found, known, Nothing, (root, steps), fn, inst)
        for T in types_at_end(steps, types)
            add_global_array!(found, known, T, (root, [steps[1:(end - 1)]; (at, T)]), fn, inst)
        end
    end
    return nothing
end

function add_global_array!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{GlobalWay, GlobalArray},
        T::DataType, way::GlobalWay, fn::LLVM.Function, @nospecialize(object::LLVM.Value),
    )::Nothing
    array = get(known, way, nothing)
    if array === nothing
        array = GlobalArray(way)
        known[way] = array
        push!(found, (T, array))
    end
    push!(array.users, fn)
    objects = get!(Vector{LLVM.Value}, array.objects, fn)
    object in objects || push!(objects, object)
    return nothing
end

# Add the array object `ptr`, which `inst` passes on, if it is at an address in the code.
function add_literal_array!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{GlobalWay, GlobalArray},
        fn::LLVM.Function, inst::LLVM.Instruction, @nospecialize(ptr::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Nothing
    (isa(ptr, LLVM.Constant) && isa(ptr.value_type, LLVM.PointerType)) || return nothing
    from, at = get_base_and_offset(ptr; inttoptr = true, inst)
    (at == 0 && is_literal_address(from)) || return nothing
    T = listed_type(literal_array_type(ptr, nothing, enzyme_ctx))
    T === nothing && return nothing
    return add_global_array!(found, known, T, (from, Tuple{Int, DataType}[]), fn, ptr)
end

# Add the tuple at an address in the code from which `load` gets one of the arrays, if the code computes which.
function add_literal_tuple!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{GlobalWay, GlobalArray},
        fn::LLVM.Function, load::LLVM.LoadInst, search::WaySearch,
    )::Nothing
    address = WayAddress(load.operands[1], 0, Tuple{LLVM.Value, Int}[], load, search)
    from = address.base
    (!isempty(address.terms) && is_literal_address(from) && is_known_address(from, search.enzyme_ctx)) || return nothing
    T = literal_object_type(from, search.enzyme_ctx)
    (T !== nothing && T <: Tuple && holds_arrays(T)) || return nothing
    # What is loaded is all that the function has from the tuple here.
    add_global_array!(found, known, Nothing, (from, Tuple{Int, DataType}[]), fn, from)
    array = known[(from, Tuple{Int, DataType}[])]
    add_value!(array.behind, fn, load)
    return nothing
end

# Add the array object that `choice`, a phi or a select, may be, if `val` is one at an address in the code.
function add_chosen_array!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{GlobalWay, GlobalArray},
        fn::LLVM.Function, choice::LLVM.Instruction, @nospecialize(val::LLVM.Value), search::WaySearch,
    )::Nothing
    isa(val, LLVM.Constant) || return nothing
    address = WayAddress(val, 0, Tuple{LLVM.Value, Int}[], choice, search)
    from = address.base
    (address.bytes == 0 && is_literal_address(from) && is_known_address(from, search.enzyme_ctx)) || return nothing
    T = listed_type(literal_object_type(from, search.enzyme_ctx))
    T === nothing && return nothing
    return add_global_array!(found, known, T, (from, Tuple{Int, DataType}[]), fn, choice)
end

# Whether `val` may be one of `objects`.
function may_be_object(@nospecialize(val::LLVM.Value), objects::Vector{LLVM.Value}, seen::Set{LLVM.Value} = Set{LLVM.Value}())::Bool
    val in objects && return true
    val in seen && return false
    push!(seen, val)
    if isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.BitCastInst)
        return may_be_object(val.operands[1], objects, seen)
    elseif isa(val, LLVM.SelectInst)
        return may_be_object(val.operands[2], objects, seen) || may_be_object(val.operands[3], objects, seen)
    elseif isa(val, LLVM.PHIInst)
        for (incoming, _) in val.incoming
            may_be_object(incoming, objects, seen) && return true
        end
    end
    return false
end

function may_return_object(fn::LLVM.Function, objects::Vector{LLVM.Value})::Bool
    for ret in returns_of(fn)
        may_be_object(ret.operands[1], objects) && return true
    end
    return false
end

# Where a function puts an array: a parameter, and the byte from the address that it is.
const ParameterPlace = Tuple{Int, Int}

# The parameter of `fn` to which `ptr` points at a known distance, or `nothing`.
function parameter_place(fn::LLVM.Function, @nospecialize(ptr::LLVM.Value), inst::LLVM.Instruction)::Union{Nothing, ParameterPlace}
    base, at = get_base_and_offset(ptr; inst)
    isa(base, LLVM.Argument) || return nothing
    for (i, parameter) in enumerate(fn.parameters)
        parameter == base && return (i, at)
    end
    return nothing
end

# Where `fn` stores one of `objects`.
function add_stored!(places::Vector{ParameterPlace}, fn::LLVM.Function, objects::Vector{LLVM.Value})::Bool
    before = length(places)
    for bb in fn.blocks, inst in bb.instructions
        (isa(inst, LLVM.StoreInst) && isa(inst.operands[1].value_type, LLVM.PointerType)) || continue
        place = parameter_place(fn, inst.operands[2], inst)
        (place === nothing || place in places) && continue
        may_be_object(inst.operands[1], objects) && push!(places, place)
    end
    return length(places) > before
end

# Add what `caller` loads from where `call` put the array. That may also be something else that was there before.
function add_loaded!(objects::Vector{LLVM.Value}, places::Vector{ParameterPlace}, caller::LLVM.Function, call::LLVM.CallInst)::Bool
    before = length(objects)
    for (i, off) in places
        i <= length(call.arguments) || continue
        base, from = get_base_and_offset(call.arguments[i]; inst = call)
        for bb in caller.blocks, inst in bb.instructions
            (isa(inst, LLVM.LoadInst) && isa(inst.value_type, LLVM.PointerType)) || continue
            loaded, at = get_base_and_offset(inst.operands[1]; inst)
            (loaded == base && at == from + off && !(inst in objects)) && push!(objects, inst)
        end
    end
    return length(objects) > before
end

# Add what a function has of the array from the functions that it calls: a call that may return it, and what is
# loaded from memory of the caller where the callee may put it, as for a struct that is returned. `calls` are pairs of
# a caller and a call.
function add_returned!(objects::Dict{LLVM.Function, Vector{LLVM.Value}}, calls::Vector{Tuple{LLVM.Function, LLVM.CallInst}})::Nothing
    places = Dict{LLVM.Function, Vector{ParameterPlace}}()
    for (fn, values) in objects
        add_stored!(get!(Vector{ParameterPlace}, places, fn), fn, values)
    end
    changed = true
    while changed
        changed = false
        for (caller, call) in calls
            callee = call.called_operand::LLVM.Function
            here = get(objects, caller, LLVM.Value[])
            before = length(here)
            returned = get(objects, callee, nothing)
            if returned !== nothing && isa(call.value_type, LLVM.PointerType) && !(call in here)
                may_return_object(callee, returned) && push!(here, call)
            end
            put = get(places, callee, nothing)
            if put !== nothing && !isempty(put)
                add_loaded!(here, put, caller, call)
                on = get!(Vector{ParameterPlace}, places, caller)
                for (i, off) in copy(put)
                    i <= length(call.arguments) || continue
                    place = parameter_place(caller, call.arguments[i], call)
                    place === nothing && continue
                    further = (place[1], place[2] + off)
                    further in on && continue
                    push!(on, further)
                    changed = true
                end
            end
            length(here) == before && continue
            objects[caller] = here
            add_stored!(get!(Vector{ParameterPlace}, places, caller), caller, here)
            changed = true
        end
    end
    return nothing
end

function add_value!(values::Dict{LLVM.Function, Vector{LLVM.Value}}, fn::LLVM.Function, @nospecialize(val::LLVM.Value))::Bool
    here = get!(Vector{LLVM.Value}, values, fn)
    val in here && return false
    push!(here, val)
    return true
end

# Instructions that give another pointer to the same place, or to one of several.
const SamePlaceStep = Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.PHIInst, LLVM.SelectInst}

# Whether the runtime function `name` returns one of the references in the table that it gets, as for an `IdDict`.
is_table_lookup(name::AbstractString)::Bool = public_runtime_name(name) == "jl_eqtable_get"

# Add the references that `fn` loads through `ptr`, which is an object, or points into it or to its elements, and
# through these references. `looked_up` gets those that a call takes from there.
function add_loaded_references!(
        loaded::Dict{LLVM.Function, Vector{LLVM.Value}}, looked_up::Dict{LLVM.Function, Vector{LLVM.Value}},
        fn::LLVM.Function, @nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Value},
    )::Nothing
    ptr in seen && return nothing
    push!(seen, ptr)
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.ConstantExpr)
            add_loaded_references!(loaded, looked_up, fn, user, seen)
            continue
        end
        # Other functions use the same address in the code.
        (isa(user, LLVM.Instruction) && user.parent.parent == fn) || continue
        if isa(user, LLVM.LoadInst) || isa(user, LLVM.ExtractValueInst)
            holds_pointer(user.value_type) || continue
            is_tracked_object(user) && add_value!(loaded, fn, user)
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            if is_table_lookup(nm) && user.arguments[1] == ptr
                add_value!(looked_up, fn, user)
                continue
            end
            nm in ARRAY_POINTER_CALLS || continue
        elseif !isa(user, SamePlaceStep) && !isa(user, LLVM.GetElementPtrInst)
            continue
        end
        add_loaded_references!(loaded, looked_up, fn, user, seen)
    end
    return nothing
end

# Add the references that a function gets from the object `array` through the functions that it calls: one returns an
# element of a pool, for example. The search for late reads follows all others from the object.
function add_behind!(array::GlobalArray, calls::Vector{Tuple{LLVM.Function, LLVM.CallInst}})::Nothing
    loaded = Dict{LLVM.Function, Vector{LLVM.Value}}()
    more = true
    while more
        more = false
        given = Dict{LLVM.Function, Vector{LLVM.Value}}()
        for values in (array.objects, array.behind), (fn, objects) in values
            seen = Set{LLVM.Value}()
            for object in objects
                add_loaded_references!(loaded, given, fn, object, seen)
            end
        end
        for values in (loaded, array.behind), (fn, objects) in values
            append!(get!(Vector{LLVM.Value}, given, fn), objects)
        end
        add_returned!(given, calls)
        for (fn, objects) in given, object in objects
            object in get(loaded, fn, ()) && continue
            more |= add_value!(array.behind, fn, object)
        end
    end
    return nothing
end

# Add the functions that call one of `users`, directly or not.
function add_callers!(users::Set{LLVM.Function}, calls::Vector{Tuple{LLVM.Function, LLVM.CallInst}})::Nothing
    count = -1
    while count != length(users)
        count = length(users)
        for (caller, call) in calls
            call.called_operand::LLVM.Function in users && push!(users, caller)
        end
    end
    return nothing
end

# `array` in `fn` without its values `own`, or with nothing but `own` if that is one value.
function without_values(array::GlobalArray, fn::LLVM.Function, own::Vector{LLVM.Value})::GlobalArray
    objects, behind = copy(array.objects), copy(array.behind)
    for values in (objects, behind)
        haskey(values, fn) && (values[fn] = filter(!in(own), values[fn]))
    end
    return GlobalArray(array.root, array.steps, objects, array.users, behind, false)
end
function only_value(array::GlobalArray, fn::LLVM.Function, own::LLVM.Value)::GlobalArray
    objects, behind = Dict{LLVM.Function, Vector{LLVM.Value}}(), Dict{LLVM.Function, Vector{LLVM.Value}}()
    (own in get(array.objects, fn, ()) ? objects : behind)[fn] = LLVM.Value[own]
    # In a loop, each step gets another derivative.
    return GlobalArray(array.root, array.steps, objects, Set{LLVM.Function}((fn,)), behind, !in_loop(own))
end

"""
    split_returned(array, fn, gutils)::Vector{GlobalArray}

`array` once for each reference to it that `fn` gets from a call and that has a derivative, and once for all others.
What `fn` stores through such a reference is only lost if it is read through another one.
"""
function split_returned(array::GlobalArray, fn::LLVM.Function, gutils::GradientUtils)::Vector{GlobalArray}
    own = LLVM.Value[]
    for values in (array.objects, array.behind), val in get(values, fn, ())
        isa(val, LLVM.CallInst) && !is_constant_value(gutils, val) && !(val in own) && push!(own, val)
    end
    isempty(own) && return GlobalArray[array]
    found = GlobalArray[without_values(array, fn, own)]
    for val in own
        push!(found, only_value(array, fn, val))
    end
    return found
end

# Where the object at `root`, an address in the code, is.
function root_place(root::LLVM.Value)::LLVM.Value
    i8 = LLVM.Int8Type()
    isa(root, LLVM.ConstantInt) && return LLVM.const_inttoptr(root, LLVM.PointerType(i8))
    return LLVM.const_pointercast(root, LLVM.PointerType(i8, LLVM.addrspace(root.value_type)))
end

# A new function in `mod` that returns the object to which the reference at a place refers, for `object_at!`. The
# derivative of a derivative does not follow it: the object may be a constant that LLVM finds, and libEnzyme cannot
# follow a constant that is chosen like this. LLVM adapts such a function to its calls, so no two places share one.
# With `bound`, the reference is to the binding of a global variable, and the object is the value of that.
function object_at_function!(mod::LLVM.Module, T::DataType, bound::Bool)::LLVM.Function
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    fn = LLVM.Function(mod, "enzymejl_object_at", LLVM.FunctionType(T_prjlvalue, LLVMType[LLVM.PointerType(T_prjlvalue, Derived)]))
    fn.linkage = LLVM.API.LLVMInternalLinkage
    for attribute in (
            EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:noinline), StringAttribute("enzyme_inactive"),
            StringAttribute("enzyme_no_escaping_allocation"),
        )
        push!(fn.function_attributes, attribute)
    end
    B = IRBuilder()
    position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
    typeof_fn, typeof_ty = get_function!(mod, "jl_typeof", LLVM.FunctionType(T_prjlvalue, LLVMType[T_prjlvalue]))
    none = unsafe_to_llvm(B, nothing)
    if bound
        T_pjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]))
        value_fn, value_ty = get_function!(mod, "jl_get_binding_value_seqcst", LLVM.FunctionType(T_prjlvalue, LLVMType[T_pjlvalue]))
        slot = LLVM.pointercast!(B, only(fn.parameters), LLVM.PointerType(T_pjlvalue, Derived))
        object = call!(B, value_ty, value_fn, LLVM.Value[LLVM.load!(B, T_pjlvalue, slot)])
    else
        object = LLVM.load!(B, T_prjlvalue, only(fn.parameters))
    end
    missing_object = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, object, LLVM.null(T_prjlvalue))
    object = LLVM.select!(B, missing_object, none, object)
    type = call!(B, typeof_ty, typeof_fn, LLVM.Value[object])
    expected = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, type, unsafe_to_llvm(B, T))
    LLVM.ret!(B, LLVM.select!(B, expected, object, none))
    LLVM.dispose(B)
    return fn
end

# The object to which the step `(at, T)` leads from `place`, and whether that has the type `T`. If not, or if the
# reference is missing, the object is `nothing`.
function object_at!(B::LLVM.IRBuilder, @nospecialize(place::LLVM.Value), (at, T)::Tuple{Int, DataType})::Tuple{LLVM.Value, LLVM.Value}
    bound = at == BINDING_VALUE
    fn = object_at_function!(B.insert_block.parent.parent, T, bound)
    bound || at == 0 || (place = LLVM.gep!(B, LLVM.Int8Type(), place, LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), at)]))
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    place = LLVM.pointercast!(B, place, LLVM.PointerType(T_prjlvalue, LLVM.addrspace(place.value_type)))
    LLVM.addrspace(place.value_type) == Derived ||
        (place = LLVM.addrspacecast!(B, place, LLVM.PointerType(T_prjlvalue, Derived)))
    object = call!(B, fn.function_type, fn, LLVM.Value[place])
    return object, LLVM.icmp!(B, LLVM.API.LLVMIntNE, object, unsafe_to_llvm(B, nothing))
end

# The place of the object to which `steps` lead from `root`. The first `bytes` of it can be read, and are zero if it
# is not there.
function reached_place!(
        B::LLVM.IRBuilder, @nospecialize(root::LLVM.Value), steps::AbstractVector{Tuple{Int, DataType}}, bytes::Int,
    )::LLVM.Value
    place = root_place(root)
    isempty(steps) && return place
    i64, i8 = LLVM.Int64Type(), LLVM.Int8Type()
    none = private_constant!(B.insert_block.parent.parent, LLVM.null(LLVM.ArrayType(i64, cld(bytes, sizeof(Int)))), "enzyme_no_object")
    none = LLVM.const_pointercast(none, LLVM.PointerType(i8))
    for step in steps
        object, expected = object_at!(B, place, step)
        reached = struct_ptr!(B, object, i8)
        place = LLVM.select!(B, expected, reached, LLVM.addrspacecast!(B, none, reached.value_type))
    end
    return place
end

# How many bytes of each object on the way of `array` its steps read.
function step_bytes(array::GlobalArray)::Int
    bytes = 0
    for (at, _) in array.steps
        bytes = max(bytes, at + sizeof(Int))
    end
    return bytes
end

"""
    global_array_words!(B, array, bytes)

The object of `array`, as words, reached again from its global. The first `bytes` of it can be read. They are zero if
a reference on the way is missing or refers to an object of another type than in the function: the
function may only set it later, or not use it.
"""
function global_array_words!(B::LLVM.IRBuilder, array::GlobalArray, bytes::Int)::LLVM.Value
    place = reached_place!(B, array.root, array.steps, max(bytes, step_bytes(array)))
    return LLVM.pointercast!(B, place, LLVM.PointerType(LLVM.Int64Type(), LLVM.addrspace(place.value_type)))
end

# The same for an object that holds arrays, as a reference. That is to `nothing` instead of zeros.
function global_object!(B::LLVM.IRBuilder, array::GlobalArray)::LLVM.Value
    if isempty(array.steps)
        place = root_place(array.root)
        T_jlvalue = LLVM.StructType(LLVMType[])
        place = LLVM.const_pointercast(place, LLVM.PointerType(T_jlvalue, LLVM.addrspace(place.value_type)))
        LLVM.addrspace(place.value_type) == Tracked && return place
        return LLVM.const_addrspacecast(place, LLVM.PointerType(T_jlvalue, Tracked))
    end
    place = reached_place!(B, array.root, view(array.steps, 1:(length(array.steps) - 1)), step_bytes(array))
    return first(object_at!(B, place, last(array.steps)))
end
