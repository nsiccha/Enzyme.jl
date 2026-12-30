# What a walk still has to visit of an object that its read plan lost.
#
# The planner (`read_plan_follow!`) loses an object when the code puts a reference to it where the planner does not
# follow it, such as in an array of such objects. It can then not tell which of the later reads are reads of that
# object, and the walk used to visit all that one can reach from there, on every call of the derivative. For a
# compiled model that also keeps the expressions it was made from, this took more time than the gradient.
#
# But the code only reaches an array behind an object by loading each reference on the way there, and what it loads
# from has a type. So a reference in an object of type `T` only counts if the code loads what is at that place of a `T`.
# This file collects those places, and makes the plan for a lost object from its type and these.

"""
    LoadedReferences

Where the code may load a reference to another object. `words` has, for each type of an object or of a part stored
inline in one, the first bytes of the words that the code loads there, or `nothing` for all of them. All places of the
subtypes of a type in `abstract` count, too. `anywhere` says that the code does not tell. So it is if it calls a function
whose code is not known: that one may find the object in a list to which both have access.
"""
mutable struct LoadedReferences
    const words::Dict{DataType, Union{Nothing, Set{Int}}}
    const abstract::Vector{Type}
    anywhere::Bool
end
LoadedReferences() = LoadedReferences(Dict{DataType, Union{Nothing, Set{Int}}}(), Type[], false)

# These places for one function, found once a plan has lost an object. `caught` is as in `MixedSiteWalk`.
mutable struct ReferenceSearch
    const caught::Dict{LLVM.Function, Bool}
    found::Union{Nothing, LoadedReferences}
end

function loaded_references!(search::ReferenceSearch, fn::LLVM.Function)::LoadedReferences
    found = search.found
    found === nothing || return found
    return search.found = loaded_references(fn, ReadPlanner(fn.parent, enzyme_context(), search.caught))
end

# Whether an object of this type is an array, or from Julia 1.11 on the memory of one.
holds_elements(T::DataType)::Bool = T <: Array || (is_memory_type(T) && T.parameters[1] === :not_atomic)
is_memory_ref(T::DataType)::Bool = T.name.name === :GenericMemoryRef

# Where such an object has the address of its elements.
elements_byte(T::DataType)::Int = T <: Array ? 0 : READ_PLAN_PTR_SIZE

# Whether no number with a derivative is behind an object of this type. A string of a type that is not Julia's own may hold
# anything.
has_no_numbers(@nospecialize(T))::Bool = T <: TYPES_WITHOUT_NUMBERS && !(T <: AbstractString && T !== String)

# Note that the code loads `bytes` bytes at byte `at` of an object of type `T`. A negative number is one that is not
# known.
function note_loaded!(loaded::LoadedReferences, @nospecialize(T), at::Int, bytes::Int)::Nothing
    if isa(T, Union)
        note_loaded!(loaded, T.a, at, bytes)
        note_loaded!(loaded, T.b, at, bytes)
    elseif isa(T, DataType) && isconcretetype(T)
        has_no_numbers(T) && return nothing
        words = get!(Set{Int}, loaded.words, T)
        if at < 0 || bytes < 0
            loaded.words[T] = nothing
        elseif words !== nothing
            for word in (at - at % READ_PLAN_PTR_SIZE):READ_PLAN_PTR_SIZE:(at + bytes - 1)
                push!(words, word)
            end
        end
    elseif T === Any || !isa(T, Type)
        loaded.anywhere = true
    else
        T in loaded.abstract || push!(loaded.abstract, T)
    end
    return nothing
end

# Note that the code may load anything that one can reach from an object of type `T`.
function note_all_loaded!(loaded::LoadedReferences, @nospecialize(T), seen::Vector{Any} = Any[])::Nothing
    loaded.anywhere && return nothing
    if isa(T, Union)
        note_all_loaded!(loaded, T.a, seen)
        note_all_loaded!(loaded, T.b, seen)
        return nothing
    end
    isa(T, Type) && has_no_numbers(T) && return nothing
    if !(isa(T, DataType) && isconcretetype(T))
        loaded.anywhere = true
        return nothing
    end
    (isbitstype(T) || T in seen) && return nothing
    push!(seen, T)
    note_loaded!(loaded, T, -1, -1)
    if T <: Array || is_memory_type(T) || is_memory_ref(T)
        note_all_loaded!(loaded, eltype(T), seen)
    else
        for S in fieldtypes(T)
            note_all_loaded!(loaded, S, seen)
        end
    end
    return nothing
end

function may_load(loaded::LoadedReferences, T::DataType, at::Int)::Bool
    if haskey(loaded.words, T)
        words = loaded.words[T]
        (words === nothing || at in words) && return true
    end
    return any(Base.Fix1(<:, T), loaded.abstract)
end

# The same for any place of the object.
may_load(loaded::LoadedReferences, T::DataType)::Bool = haskey(loaded.words, T) || any(Base.Fix1(<:, T), loaded.abstract)

"""
    loaded_references(fn, planner)::LoadedReferences

Where `fn` and the functions that it calls may load a reference to another object.
"""
function loaded_references(fn::LLVM.Function, planner::ReadPlanner)::LoadedReferences
    loaded = LoadedReferences()
    loaded.anywhere = gets_raw_pointer(fn)
    noted = takes_range_notes(fn.parent)
    seen = Set{LLVM.Function}((fn,))
    todo = LLVM.Function[fn]
    while !isempty(todo)
        cur = pop!(todo)
        # What only runs before an error that nobody catches reaches no later read.
        dead = guaranteed_unreachable(cur)
        isempty(dead) || uncaught_exception(cur, planner.walk) || empty!(dead)
        for bb in cur.blocks, inst in bb.instructions
            loaded.anywhere && return loaded
            bb in dead && continue
            if isa(inst, LLVM.LoadInst)
                may_load_reference(inst, planner) || continue
                bytes = Int(LLVM.storage_size(planner.dl, inst.value_type))
                raw = !is_reference_type(inst.value_type)
                raw && noted && only_noted_reads(inst) && continue
                objects = note_loaded_from!(loaded, inst.operands[1], bytes, raw, planner)
                raw && !are_headers(objects) && note_raw_address!(loaded, inst, planner)
            elseif isa(inst, LLVM.PtrToIntInst)
                # Whoever gets the address may load from there.
                never_pointer_again(planner.walk, inst, Set{LLVM.Value}()) || note_all_behind!(loaded, inst.operands[1], planner)
            elseif isa(inst, LLVM.CallInst)
                called = note_loaded_by_call!(loaded, inst, planner)
                (called === nothing || called in seen) && continue
                push!(seen, called)
                push!(todo, called)
            elseif isa(inst, LLVM.AtomicRMWInst) || isa(inst, LLVM.AtomicCmpXchgInst) || isa(inst, LLVM.InvokeInst)
                loaded.anywhere = true
            end
        end
    end
    return loaded
end

is_reference_type(@nospecialize(ty::LLVM.LLVMType))::Bool = isa(ty, LLVM.PointerType) && LLVM.addrspace(ty) in (Tracked, Derived)

# Whether a value of this type holds a pointer that the garbage collector does not know as a reference to an object.
function holds_raw_address(@nospecialize(ty::LLVM.LLVMType))::Bool
    isa(ty, LLVM.VectorType) && return holds_raw_address(ty.element_type)
    isa(ty, LLVM.ArrayType) && return holds_raw_address(read_plan_array_eltype(ty))
    isa(ty, LLVM.StructType) && return any(holds_raw_address, LLVM.elements(ty))
    return isa(ty, LLVM.PointerType) && !is_reference_type(ty)
end

# An address used only for the numeric loads checked by the range notes cannot lead
# to another object. In particular it tells us nothing about an unused array field.
function only_noted_reads(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        if isa(user, LLVM.LoadInst)
            haskey(user.metadata, NOTED_RAW_READ) || return false
        elseif isa(user, LLVM.CallInst)
            called_function_name(user) in (NOTE_READ_RANGE, RANGES_MEET) || return false
        elseif isa(user, LLVM.IntToPtrInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.GetElementPtrInst) ||
                isa(user, LLVM.AddrSpaceCastInst)
            only_noted_reads(user, seen) || return false
        elseif !isa(user, LLVM.ICmpInst)
            return false
        end
    end
    return true
end

# Whether the caller gives `fn` a raw pointer. It may lead to the numbers of any array.
function gets_raw_pointer(fn::LLVM.Function)::Bool
    for i in 1:length(fn.parameters)
        T, byref = enzyme_extract_parm_type(fn, i, false)
        T !== nothing && byref == GPUCompiler.BITS_VALUE && may_hold_raw_pointer(T, -1, -1) || continue
        takes_range_notes(fn.parent) && only_noted_reads(fn.parameters[i]) || return true
    end
    return false
end

# Whether one of the `bytes` bytes at byte `at` of an object of type `T` may belong to a raw pointer, other than the address
# of an array's elements. A negative number is one that is not known.
function may_hold_raw_pointer(@nospecialize(T), at::Int, bytes::Int)::Bool
    # The object is a type, from which Julia 1.11 loads the empty memory of a new array.
    T <: Type && return false
    isa(T, Union) && return may_hold_raw_pointer(T.a, at, bytes) || may_hold_raw_pointer(T.b, at, bytes)
    (isa(T, DataType) && isconcretetype(T)) || return true
    isprimitivetype(T) && return DisjointCheck.type_holds_refs(T)
    (T <: Array || is_memory_type(T) || is_memory_ref(T) || has_no_numbers(T)) && return false
    fieldcount(T) == 0 && return false
    T.layout == C_NULL && return true
    desc = Base.DataTypeFieldDesc(T)
    for i in 1:fieldcount(T)
        desc[i].isptr && continue
        from = Int(fieldoffset(T, i))
        known = at >= 0 && bytes >= 0
        known && (at + bytes <= from || from + Int(desc[i].size) <= at) && continue
        may_hold_raw_pointer(fieldtype(T, i), known && at >= from ? at - from : -1, bytes) && return true
    end
    return false
end

# Whether the elements of an array or at a pointer, which is of type `T`, may be raw pointers, or hold some.
leads_to_raw_pointers(@nospecialize(T))::Bool = Base.allocatedinline(eltype(T)) && may_hold_raw_pointer(eltype(T), -1, -1)

# Whether each of these places is that where an array has the address of its elements. This address leads to no more than the
# array, whose load counts. Where the code has an array or `nothing`, it only loads from the array.
function are_headers(objects::Vector{Tuple{Type, Int}})::Bool
    for (T, at) in objects
        isa(T, DataType) && isconcretetype(T) || return false
        isbitstype(T) && !may_hold_raw_pointer(T, -1, -1) && continue
        T <: Array || is_memory_type(T) || is_memory_ref(T) || return false
        at == (is_memory_type(T) ? READ_PLAN_PTR_SIZE : 0) || return false
        leads_to_raw_pointers(T) && return false
    end
    return !isempty(objects)
end

# Note where `load`, which gives an address and no reference, may lead. What the code loads from that address has no type.
#
# For a raw pointer that the caller has, `note_loaded_from!` sets `anywhere`. But the address may also be that of an object.
function note_raw_address!(loaded::LoadedReferences, load::LLVM.LoadInst, planner::ReadPlanner)::Nothing
    ptr, ty = load.operands[1], load.value_type
    # A variable of the program, or an object that the code names.
    isa(first(get_base_and_offset(ptr)), LLVM.Constant) && return nothing
    if isa(ty, LLVM.PointerType) || isa(ty, LLVM.IntegerType)
        legal, T, byref = abs_typeof(load, planner.walk.enzyme_ctx)
        if legal
            byref == GPUCompiler.BITS_VALUE || note_all_loaded!(loaded, T)
            return nothing
        end
    end
    # Whether an integer is an address, only its use tells.
    loaded.anywhere |= holds_raw_address(ty) && !holds_noted_address(ptr)
    return nothing
end

# Whether an address in the memory at `ptr` was noted before, or leads to no array of the caller. So it is on the stack in
# memory made for such an address, and in the state of the task.
function holds_noted_address(@nospecialize(ptr::LLVM.Value))::Bool
    base, _ = get_base_and_offset(ptr)
    isa(base, LLVM.AllocaInst) && return holds_raw_address(LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(base)))
    while isa(base, LLVM.LoadInst)
        base, _ = get_base_and_offset(base.operands[1])
    end
    return called_function_name(base) in OWN_MEMORY
end

# LLVM may copy a reference as an integer.
function may_load_reference(load::LLVM.LoadInst, planner::ReadPlanner)::Bool
    ty = load.value_type
    isa(ty, LLVM.VectorType) && return read_plan_holds_pointer_or_ptrint(ty)
    isa(ty, LLVM.IntegerType) && LLVM.width(ty) >= 8 * READ_PLAN_PTR_SIZE &&
        return !never_pointer_again(planner.walk, load, Set{LLVM.Value}())
    return read_plan_holds_pointer_or_ptrint(ty)
end

# Whether a function whose code is not here may run any Julia code, as `jl_f__apply_iterate` does.
runs_julia_code(nm::String)::Bool =
    nm in DYNAMIC_CALLS ||
    startswith(nm, r"julia_|jl_f_|jl_call|jl_invoke|jl_eval|jl_toplevel|jl_load|jl_finalize|jl_new_task|jl_enq_work|jl_switch|jl_yield|jl_process_events")

# Whether `fn` gets and returns numbers alone.
function gets_only_numbers(fn::LLVM.Function)::Bool
    ty = LLVM.function_type(fn)
    return !LLVM.isvararg(ty) && !holds_pointers(ty.return_type) && !any(holds_pointers, ty.parameters)
end

# Whether `fn`, a function with a custom rule, is `reshape` of an array whose elements hold no references. Enzyme's own rule for
# it, from Julia 1.11 on, loads no more from the array than the function does.
function reshapes_plain_data(fn::LLVM.Function)::Bool
    is_reshape(fn) || return false
    mi, _ = enzyme_custom_extract_mi(fn, false)
    T = Base.unwrap_unionall(mi.specTypes).parameters[2]
    return isa(T, DataType) && T <: Array && isconcretetype(T) && isbitstype(eltype(T))
end

# The type of the memory at `ptr` if the function makes it and holds its elements right behind it, as from Julia 1.11 on.
function made_memory_type(@nospecialize(ptr::LLVM.Value), planner::ReadPlanner)::Union{Nothing, DataType}
    base, offset = get_base_and_offset(ptr)
    offset == 0 && called_function_name(base) in GC_OBJECT_ALLOCATORS || return nothing
    legal, T, _ = abs_typeof(base, planner.walk.enzyme_ctx)
    return legal && isa(T, DataType) && isconcretetype(T) && is_memory_type(T) ? T : nothing
end

# Functions of C's mathematics libraries that Julia code calls, beside those in `known_math_names`.
const LIBRARY_MATH = (
    "acosh", "asinh", "atanh", "erf", "erfc", "erfcinv", "erfcx", "erfinv", "fabs", "hypot", "j0", "j1", "jn", "lgamma", "logb",
    "tgamma", "y0", "y1", "yn",
)

# Whether `called` is a function of a mathematics library. Its name has to tell, or the one in the attribute `enzyme_math`: Enzyme
# gives that attribute to other functions as well, and any other C function may call back into Julia code.
function is_number_function(called::LLVM.Function)::Bool
    isempty(called.blocks) && gets_only_numbers(called) || return false
    name = something(enzyme_math_name(called), called.name)
    return name in known_math_names || name in LIBRARY_MATH || (endswith(name, "f") && chop(name) in LIBRARY_MATH)
end

# C functions that run no other code.
const PLAIN_C_CALLS = ("calloc", "free", "malloc", "memchr", "memcmp", "realloc", "strlen")

function holds_pointers(@nospecialize(ty::LLVM.LLVMType))::Bool
    isa(ty, LLVM.VectorType) && return holds_pointers(ty.element_type)
    isa(ty, LLVM.ArrayType) && return holds_pointers(read_plan_array_eltype(ty))
    isa(ty, LLVM.StructType) && return any(holds_pointers, LLVM.elements(ty))
    return isa(ty, LLVM.PointerType)
end

# Note what `call` loads. If the code of the function that it calls tells that, return this function.
function note_loaded_by_call!(loaded::LoadedReferences, call::LLVM.CallInst, planner::ReadPlanner)::Union{Nothing, LLVM.Function}
    ends_primal(call, planner.walk) && return nothing
    called = call.called_operand
    if !isa(called, LLVM.Function)
        loaded.anywhere = true
        return nothing
    end
    nm = public_runtime_name(called.name)
    if (custom_rule_callee(called) && !gets_only_numbers(called) && !reshapes_plain_data(called)) ||
            enzyme_math_name(called) in parallel_enzyme_math
        # A rule may load anything from what it gets. Without a reference, as for `hypot`, the code of the function itself
        # tells. The code that a task or a threaded loop runs is not in the function that starts it.
        loaded.anywhere = true
        return nothing
    end
    # Enzyme's own marks load nothing, and BLAS and the functions of a mathematics library only numbers.
    (nm in (CONSTANT_STORAGE_CHECK, OVERWRITTEN_READ_CHECK) || nm in RANGE_NOTE_CALLS) && return nothing
    (is_blas_call(call) || is_number_function(called)) && return nothing
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        ctx = planner.walk.enzyme_ctx
        ctx !== nothing && is_pointerfree_copy(call, ctx) && return nothing
        copies_to_same_place(call, planner) && return nothing
        len = call.arguments[3]
        note_loaded_from!(loaded, call.arguments[2], isa(len, LLVM.ConstantInt) ? convert(Int, len) : -1, true, planner)
        note_copied_elements!(loaded, call, planner)
        return nothing
    end
    # These give an address in the object, whose loads count, or read only the type of the object or its address.
    (nm in DATA_ADDRESS_CALLS || nm in ("julia.typeof", DISTANCE_FROM_START)) && return nothing
    if nm == "julia.pointer_from_objref"
        T = made_memory_type(call.arguments[1], planner)
        if T === nothing
            # What the code loads from there on, it may load through raw pointers, which have no type.
            note_all_behind!(loaded, call.arguments[1], planner)
        else
            # The elements of a small memory are right behind it. This is how the code gets the address that it loads from others.
            note_loaded!(loaded, T, elements_byte(T), READ_PLAN_PTR_SIZE)
        end
        return nothing
    end
    # The code goes on with one of the elements, or with a copy of the array.
    if nm in ELEMENT_CALLS || nm in ARRAY_COPIES
        note_loaded_from!(loaded, call.arguments[1], -1, false, planner)
        return nothing
    end
    if nm == "jl_array_ptr_1d_append"
        note_loaded_from!(loaded, call.arguments[2], -1, false, planner)
        return nothing
    end
    (only_moves(called) || nm in ARRAY_RESIZES || nm in GC_OBJECT_ALLOCATORS || nm in FRESH_MEMORY_CALLS) && return nothing
    isempty(called.blocks) || LLVM.isvararg(LLVM.function_type(called)) || return called
    if runs_julia_code(nm)
        loaded.anywhere = true
        return nothing
    end
    of_runtime = startswith(nm, "jl_") || startswith(nm, "julia.")
    known = of_runtime || startswith(nm, "llvm.") || nm in PLAIN_C_CALLS
    for arg in call.arguments
        holds_pointers(arg.value_type) && !isa(arg, LLVM.Function) || continue
        # The planner knows the function if it does not lose the argument.
        known = true
        if isa(arg.value_type, LLVM.PointerType)
            node = BuildReadNode()
            planner.budget = READ_PLAN_MAX_STEPS
            read_plan_call!(planner, call, arg, node, 0, 0)
            node.all || continue
            of_runtime && note_all_behind!(loaded, arg, planner)
        end
        loaded.anywhere |= !of_runtime || !isa(arg.value_type, LLVM.PointerType)
    end
    # Another C function may call back into Julia code. Up to Julia 1.11 a pointer that it gets for that is a number here.
    loaded.anywhere |= !known
    return nothing
end

# Whether `call` copies a part of one object to the same place of another object of the same type. This follows no
# reference. If the code later loads one from the copy, that counts for this type and place, and so for the first object, too.
#
# This is only so where each such load tells the type of the object. Memory on the stack is no object, and the elements of
# an array may be loaded by their address alone.
function copies_to_same_place(call::LLVM.CallInst, planner::ReadPlanner)::Bool
    to, to_byte = constant_field_pointer(call.arguments[1])
    from, from_byte = constant_field_pointer(call.arguments[2])
    to_byte == from_byte && to_byte >= 0 || return false
    T = type_of_whole_object(to, planner)
    return T !== nothing && T === type_of_whole_object(from, planner)
end

# The type of the object that `ptr` refers to, if it is known and that object is no array.
function type_of_whole_object(@nospecialize(ptr::LLVM.Value), planner::ReadPlanner)::Union{Nothing, DataType}
    (isa(ptr, LLVM.Constant) || LLVM.addrspace(ptr.value_type) != Tracked) && return nothing
    legal, T, byref = abs_typeof(ptr, planner.walk.enzyme_ctx)
    legal && byref != GPUCompiler.BITS_VALUE && has_parts(T) && !holds_elements(T) || return nothing
    return T
end

# If `call` copies elements of an array to the stack, the code may load a reference from there as an address, which has no
# type. So all behind these elements counts, unless the memory on the stack is made for references. The memory for the
# result of a function is on the stack of its caller.
function note_copied_elements!(loaded::LoadedReferences, call::LLVM.CallInst, planner::ReadPlanner)::Nothing
    to, _ = get_base_and_offset(call.arguments[1])
    result = isa(to, LLVM.Argument) && is_result_slot(to)
    isa(to, LLVM.AllocaInst) || result || return nothing
    legal, T, byref = abs_typeof(first(get_base_and_offset(call.arguments[2])), planner.walk.enzyme_ctx)
    legal && byref == GPUCompiler.BITS_VALUE && T <: Ptr || return nothing
    if !result
        ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(to))
        holds_pointers(ty) && !holds_raw_address(ty) && return nothing
    end
    note_all_loaded!(loaded, eltype(T))
    return nothing
end

# Note that the code loads `bytes` bytes from `ptr`. With `raw`, what it gets may hold a raw pointer. That one may lead to the
# numbers of any array, also of one whose own object the code never loads from. Returns the places in the objects at `ptr`.
function note_loaded_from!(
        loaded::LoadedReferences, @nospecialize(ptr::LLVM.Value), bytes::Int, raw::Bool, planner::ReadPlanner,
    )::Vector{Tuple{Type, Int}}
    objects = Tuple{Type, Int}[]
    if !objects_at!(objects, ptr, 0, false, Dict{LLVM.Value, Int}(), planner)
        loaded.anywhere = true
        return objects
    end
    for (T, at) in objects
        note_loaded!(loaded, T, at, bytes)
        loaded.anywhere |= raw && may_hold_raw_pointer(T, at, bytes)
    end
    return objects
end

function note_all_behind!(loaded::LoadedReferences, @nospecialize(ptr::LLVM.Value), planner::ReadPlanner)::Nothing
    objects = Tuple{Type, Int}[]
    if !objects_at!(objects, ptr, 0, true, Dict{LLVM.Value, Int}(), planner)
        loaded.anywhere = true
        return nothing
    end
    for (T, _) in objects
        note_all_loaded!(loaded, T)
    end
    return nothing
end

# Whether the constant `ptr` is null or undefined, or the number that stands for the type of a small object. To look up the
# type of such an "object" would read memory that is not there.
function names_no_object(@nospecialize(ptr::LLVM.Value))::Bool
    isa(ptr, LLVM.Constant) || return false
    base, _ = get_base_and_offset(ptr; offsetAllowed = false, inttoptr = true)
    return isa(base, LLVM.PointerNull) || isa(base, LLVM.UndefValue) || isa(base, LLVM.PoisonValue) ||
        (isa(base, LLVM.ConstantInt) && convert(UInt, base) < RETAINED_FIRST_ADDRESS)
end

# Add the type of each object in which `ptr` may point to byte `at`, with that byte, or -1 if it is not known.
# Returns `false` if the type of an object is not known.
#
# Memory on the stack is no object: what a reference there refers to was loaded before. So was the address of an array's
# elements, from the array. With `behind`, the question is what one can reach from `ptr`, so that array counts, and what is
# on the stack is not known unless it holds no references.
function objects_at!(
        objects::Vector{Tuple{Type, Int}}, @nospecialize(ptr::LLVM.Value), at::Int, behind::Bool, seen::Dict{LLVM.Value, Int},
        planner::ReadPlanner,
    )::Bool
    while true
        if isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst)
            ptr = ptr.operands[1]
        elseif isa(ptr, LLVM.GetElementPtrInst)
            offset = at < 0 ? nothing : constant_gep_offset(ptr)
            at = offset === nothing || at + offset < 0 ? -1 : at + offset
            ptr = ptr.operands[1]
        elseif isa(ptr, LLVM.ConstantExpr) && ptr.opcode == LLVM.Opcode.GetElementPtr
            # A place in an object that the code names, such as the empty memory from Julia 1.11 on.
            offset = at < 0 ? nothing : LLVM.constant_offset(Int, ptr, planner.dl)
            at = offset === nothing || at + offset < 0 ? -1 : at + offset
            ptr = ptr.operands[1]
        elseif is_address_call(ptr)
            # The other argument of this call is a distance.
            called_function_name(ptr) == DATA_AT_DISTANCE && (at = -1)
            ptr = last(ptr.arguments)
        else
            break
        end
    end
    # The state of the task, and the type of an object, lead to no array of the caller.
    name = called_function_name(ptr)
    (name in OWN_MEMORY || name == "julia.typeof" || names_no_object(ptr)) && return true
    if isa(ptr, LLVM.AllocaInst)
        return !behind || !read_plan_holds_pointer_or_ptrint(LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(ptr)))
    end
    if isa(ptr, LLVM.PHIInst) || isa(ptr, LLVM.SelectInst)
        met = get(seen, ptr, nothing)
        (met == at || met == -1) && return true
        # A loop goes from one place in the object to the next.
        met === nothing || (at = -1)
        seen[ptr] = at
        for val in chosen_values(ptr)
            objects_at!(objects, val, at, behind, seen, planner) || return false
        end
        return true
    end
    if isa(ptr, LLVM.Argument) && haskey(ptr.parent.parameter_attributes[LLVM.index(ptr)], "enzymejl_rooted_typ")
        # References that the caller loaded, on its stack.
        return !behind
    end
    if !(LLVM.addrspace(ptr.value_type) in (Tracked, Derived))
        # The address of a variable of the program, or of a slot for an object that the code names.
        isa(ptr, LLVM.Constant) && return true
        if isa(ptr, LLVM.LoadInst)
            behind && return objects_at!(objects, ptr.operands[1], 0, true, seen, planner)
            legal, T, byref = abs_typeof(ptr, planner.walk.enzyme_ctx)
            legal || return true
            # The address of an object counts where the code loads it, but a raw pointer in this object may lead elsewhere.
            byref == GPUCompiler.BITS_VALUE || return !may_hold_raw_pointer(T, -1, -1)
            return !(T <: Ptr && leads_to_raw_pointers(T))
        end
    end
    legal, T, byref = abs_typeof(ptr, planner.walk.enzyme_ctx)
    legal || return false
    if byref == GPUCompiler.BITS_VALUE && T <: Ptr
        # The walk does not see through the raw pointers that the caller has, but what they lead to is loaded.
        behind ? push!(objects, (eltype(T), -1)) : leads_to_raw_pointers(T) && return false
    else
        push!(objects, (T, at))
    end
    return true
end

## The plan for a lost object

function read_all_plan()::BuildReadNode
    n = BuildReadNode()
    read_plan_give_up!(n)
    return n
end

# Whether one may reach a number with a derivative from an object of type `T`: in an array (`leads_to_numbers`), also in one
# whose elements hold references beside numbers, or in a mutable record that holds the number itself.
function holds_or_leads_to_numbers(@nospecialize(T), seen::Vector{Any} = Any[])::Bool
    isa(T, Union) && return holds_or_leads_to_numbers(T.a, seen) || holds_or_leads_to_numbers(T.b, seen)
    leads_to_numbers(T) && return true
    (isbitstype(T) || has_no_numbers(T) || T in seen) && return false
    (isa(T, DataType) && isconcretetype(T)) || return true
    push!(seen, T)
    (T <: Array || is_memory_type(T) || is_memory_ref(T)) &&
        return may_hold_float(eltype(T)) || holds_or_leads_to_numbers(eltype(T), seen)
    return (ismutabletype(T) && may_hold_float(T)) || any(Base.Fix2(holds_or_leads_to_numbers, seen), fieldtypes(T))
end

# The object that a reference of the type `T` refers to, if there is one.
type_but_nothing(@nospecialize(T)) = isa(T, Union) && T.a === Nothing ? T.b : isa(T, Union) && T.b === Nothing ? T.a : T

# Whether the plan for an object of this type can tell more than that all behind it counts.
has_parts(@nospecialize(T))::Bool = isa(T, DataType) && isconcretetype(T) &&
    (holds_elements(T) ? !isbitstype(eltype(T)) : !(is_memory_type(T) || is_memory_ref(T)))

# The plan for an object of type `T` from which the code loads references as in `loaded`. The types in `path` are those
# of the objects that lead there. `nodes` counts the parts of the plan.
function plan_from_type(@nospecialize(T), loaded::LoadedReferences, nodes::Base.RefValue{Int}, path::Vector{Any} = Any[])::BuildReadNode
    n = BuildReadNode()
    n.used = true
    holds_or_leads_to_numbers(T) || return n
    T = type_but_nothing(T)
    (nodes[] += 1) > READ_PLAN_MAX_NODES && return read_all_plan()
    has_parts(T) && !(T in path) || return read_all_plan()
    push!(path, T)
    if holds_elements(T)
        may_load(loaded, T) && add_loaded_elements!(n, T, loaded, nodes, path)
    else
        n.written = ismutabletype(T) && may_hold_float(T)
        add_loaded_fields!(n, Tuple{DataType, Int}[(T, 0)], loaded, nodes, path)
    end
    pop!(path)
    return n
end

function add_loaded_elements!(n::BuildReadNode, T::DataType, loaded::LoadedReferences, nodes::Base.RefValue{Int}, path::Vector{Any})::Nothing
    data = n.children[elements_byte(T)] = BuildReadNode()
    # A slot of such an array may count as a number (`stores_numbers`).
    data.used = data.written = true
    E = eltype(T)
    data.elements = Base.allocatedinline(E) ? read_all_plan() : plan_from_type(E, loaded, nodes, path)
    return nothing
end

# Add the references that the last of `parts` holds. Each of these is a part of the object, stored inline in the one
# before it, with the byte of the object where it begins.
function add_loaded_fields!(
        n::BuildReadNode, parts::Vector{Tuple{DataType, Int}}, loaded::LoadedReferences, nodes::Base.RefValue{Int}, path::Vector{Any},
    )::Nothing
    T, from = last(parts)
    desc = Base.DataTypeFieldDesc(T)
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        at = from + Int(fieldoffset(T, i))
        holds_or_leads_to_numbers(F) || continue
        if desc[i].isptr
            any_loaded = false
            for (S, start) in parts
                any_loaded |= may_load(loaded, S, at - start)
            end
            any_loaded && (n.children[at] = plan_from_type(F, loaded, nodes, path))
        elseif has_parts(F)
            push!(parts, (F, at))
            add_loaded_fields!(n, parts, loaded, nodes, path)
            pop!(parts)
        else
            n.children[at] = read_all_plan()
        end
    end
    return nothing
end

# Replace each part that `n`, the plan for an object of type `T`, lost by the plan that its type gives. Returns whether
# there was one.
function narrow_lost!(n::BuildReadNode, @nospecialize(T), search::ReferenceSearch, fn::LLVM.Function)::Bool
    T = type_but_nothing(T)
    has_parts(T) || return false
    narrowed = false
    if n.all
        loaded = loaded_references!(search, fn)
        loaded.anywhere && return false
        found = plan_from_type(T, loaded, Ref(0))
        found.all && return false
        narrowed = true
        n.all = false
        n.written = found.written
        for (at, child) in found.children
            n.children[at] = child
        end
    else
        for (at, child) in n.children
            if holds_elements(T) && at == elements_byte(T)
                narrowed |= narrow_elements!(child, eltype(T), search, fn)
            else
                F = reference_type_at(T, at)
                F === nothing || (narrowed |= narrow_lost!(child, something(F), search, fn))
            end
        end
    end
    return narrowed
end

# The same for the elements of an array, which are of type `E`.
function narrow_elements!(data::BuildReadNode, @nospecialize(E), search::ReferenceSearch, fn::LLVM.Function)::Bool
    Base.allocatedinline(E) && return false
    if data.all
        data.all = false
        data.written = true
        data.elements = read_all_plan()
    end
    elements = data.elements
    narrowed = elements !== nothing && narrow_lost!(elements, E, search, fn)
    for child in values(data.children)
        narrowed |= narrow_lost!(child, E, search, fn)
    end
    return narrowed
end
