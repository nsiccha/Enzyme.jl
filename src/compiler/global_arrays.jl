# Arrays of numbers that a function reaches through a global.
#
# What Enzyme reads from a global is constant, so it drops the derivative of what a function
# stores there. That loses a derivative if a `Const` argument is the same array and the function
# reads it afterwards. This file finds such arrays, for the check in `overwritten_reads.jl`.

"""
    GlobalArray(root, steps, objects, users)

An array of numbers that the code reaches from a global. `root` is an address in the code, and
each of `steps` leads on: it has the byte at which a reference is, counted from the address or in
the object reached last, and the type of the object that it refers to. Without steps, the array
itself is at `root`.

`objects` has the values that are the array, for each function, and `users` the functions that have
such a value or call one of `users`.
"""
struct GlobalArray
    root::LLVM.Value
    steps::Vector{Tuple{Int, DataType}}
    objects::Dict{LLVM.Function, Vector{LLVM.Value}}
    users::Set{LLVM.Function}
end

# A longer way than this is not followed.
const MAX_GLOBAL_STEPS = 8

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
    return legal && isa(T, DataType) && isconcretetype(T) ? T : nothing
end

# Whether the object at `from`, an address in the code, is an array or its memory. What a load reads there is then
# a reference to the memory, or an element.
function is_literal_array(@nospecialize(from::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    isa(from, LLVM.GlobalVariable) || return false
    # The address of an object may be there instead.
    julia_value_of_slot(from, enzyme_ctx) === nothing || return false
    legal, T, _ = abs_typeof(from, enzyme_ctx)
    return legal && isa(T, DataType) && (T <: Array || T.name.name === :GenericMemory)
end

"""
    steps_from_global(load, enzyme_ctx, depth = 0)

The address in the code from which the reference `load` is reached, and the steps to the object it
refers to (`GlobalArray`), or `nothing`. The last step has the type `Nothing` if the type of that object
is not known. The elements of another array are no such way: whether it is long enough is only known
where the function checks that.
"""
function steps_from_global(
        load::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing}, depth::Int = 0,
    )::Union{Nothing, Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}}
    from, at = get_base_and_offset(load.operands[1]; inttoptr = true, inst = load)
    if is_literal_address(from)
        is_literal_array(from, enzyme_ctx) && return nothing
        root, steps = from, Tuple{Int, DataType}[]
    else
        depth < MAX_GLOBAL_STEPS || return nothing
        before = if isa(from, LLVM.LoadInst)
            steps_from_global(from, enzyme_ctx, depth + 1)
        elseif isa(from, LLVM.CallInst)
            steps_to_returned(from, enzyme_ctx, depth + 1)
        end
        before === nothing && return nothing
        root, steps = before
        if isempty(steps)
            from = root
        else
            _, S = last(steps)
            (S === Nothing || S <: Array || S <: Ptr || S.name.name === :GenericMemory) && return nothing
        end
    end
    T = referred_type(load, from, at, enzyme_ctx)
    if T === nothing
        load.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked) || return nothing
        T = Nothing
    end
    push!(steps, (at, T))
    return root, steps
end

# The same for the object that `call` returns, if the function returns the same one everywhere. Without steps, the
# object itself is at the address.
function steps_to_returned(
        call::LLVM.CallInst, enzyme_ctx::Union{EnzymeContext, Nothing}, depth::Int,
    )::Union{Nothing, Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}}
    has_body(call) || return nothing
    way = nothing
    for bb in (call.called_operand::LLVM.Function).blocks
        ret = bb.terminator
        (isa(ret, LLVM.RetInst) && !isempty(ret.operands)) || continue
        from, at = get_base_and_offset(ret.operands[1]; inttoptr = true, inst = ret)
        at == 0 || return nothing
        this = if is_literal_address(from)
            (from, Tuple{Int, DataType}[])
        elseif isa(from, LLVM.LoadInst)
            steps_from_global(from, enzyme_ctx, depth + 1)
        elseif isa(from, LLVM.CallInst) && depth < MAX_GLOBAL_STEPS
            steps_to_returned(from, enzyme_ctx, depth + 1)
        end
        (this === nothing || (way !== nothing && way != this)) && return nothing
        way = this
    end
    return way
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
        isa(base, LLVM.ConstantInt) || return nothing
        return Core.Typeof(Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, convert(UInt, base))))
    end
    ty = LLVM.PointerType(LLVM.StructType(LLVMType[]), LLVM.addrspace(ptr.value_type))
    (LLVM.addrspace(ptr.value_type) in (Tracked, Derived) && ptr.value_type == ty) || return nothing
    legal, T, _ = abs_typeof(ptr, enzyme_ctx)
    return legal && isa(T, DataType) ? T : nothing
end

"""
    global_arrays(mod, types, enzyme_ctx)::Vector{Tuple{DataType, GlobalArray}}

The arrays of numbers that the functions of `mod` reach from a global, with their types. `types` are those
of the arrays that they are compared with.
"""
function global_arrays(
        mod::LLVM.Module, types::Vector{DataType}, enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Vector{Tuple{DataType, GlobalArray}}
    found = Tuple{DataType, GlobalArray}[]
    known = Dict{Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}, GlobalArray}()
    calls = Tuple{LLVM.Function, LLVM.CallInst}[]
    for fn in mod.functions, bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.LoadInst)
            isa(inst.value_type, LLVM.PointerType) || continue
            from, at = get_base_and_offset(inst.operands[1]; inttoptr = true, inst)
            (is_literal_address(from) || isa(from, LLVM.LoadInst) || isa(from, LLVM.CallInst)) || continue
            way = steps_from_global(inst, enzyme_ctx)
            if way !== nothing
                root, steps = way
                at, _ = last(steps)
                for T in types_at_end(steps, types)
                    add_global_array!(found, known, T, (root, [steps[1:(end - 1)]; (at, T)]), fn, inst)
                end
            elseif is_literal_address(from) && at == 0
                T = literal_array_type(inst.operands[1], inst, enzyme_ctx)
                T !== nothing && is_number_array(T) &&
                    add_global_array!(found, known, T, (from, Tuple{Int, DataType}[]), fn, inst.operands[1])
            end
        elseif isa(inst, LLVM.CallInst)
            has_body(inst) && push!(calls, (fn, inst))
            for arg in inst.arguments
                add_literal_array!(found, known, fn, inst, arg, enzyme_ctx)
            end
        elseif isa(inst, LLVM.StoreInst) || (isa(inst, LLVM.RetInst) && !isempty(inst.operands))
            add_literal_array!(found, known, fn, inst, inst.operands[1], enzyme_ctx)
        end
    end
    for (_, array) in found
        add_returned!(array.objects, calls)
        add_callers!(array.users, calls)
    end
    return found
end

function add_global_array!(
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}, GlobalArray},
        T::DataType, way::Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}, fn::LLVM.Function, @nospecialize(object::LLVM.Value),
    )::Nothing
    array = get(known, way, nothing)
    if array === nothing
        array = GlobalArray(way..., Dict{LLVM.Function, Vector{LLVM.Value}}(), Set{LLVM.Function}())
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
        found::Vector{Tuple{DataType, GlobalArray}}, known::Dict{Tuple{LLVM.Value, Vector{Tuple{Int, DataType}}}, GlobalArray},
        fn::LLVM.Function, inst::LLVM.Instruction, @nospecialize(ptr::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Nothing
    (isa(ptr, LLVM.Constant) && isa(ptr.value_type, LLVM.PointerType)) || return nothing
    from, at = get_base_and_offset(ptr; inttoptr = true, inst)
    (at == 0 && is_literal_address(from)) || return nothing
    T = literal_array_type(ptr, nothing, enzyme_ctx)
    (T !== nothing && is_number_array(T)) || return nothing
    return add_global_array!(found, known, T, (from, Tuple{Int, DataType}[]), fn, ptr)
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
    for bb in fn.blocks
        ret = bb.terminator
        isa(ret, LLVM.RetInst) && !isempty(ret.operands) && may_be_object(ret.operands[1], objects) && return true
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

"""
    global_array_words!(B, array, bytes)

The object of `array`, as words, reached again from its global. The first `bytes` of it can be read. They are zero if
a reference on the way is missing or refers to an object of another type than in the function: the
function may only set it later, or not use it.
"""
function global_array_words!(B::LLVM.IRBuilder, array::GlobalArray, bytes::Int)::LLVM.Value
    i64, i8 = LLVM.Int64Type(), LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    root = array.root
    place = isa(root, LLVM.ConstantInt) ? LLVM.const_inttoptr(root, LLVM.PointerType(i8)) :
        LLVM.const_pointercast(root, LLVM.PointerType(i8, LLVM.addrspace(root.value_type)))
    isempty(array.steps) && return LLVM.pointercast!(B, place, LLVM.PointerType(i64, LLVM.addrspace(place.value_type)))
    for (at, _) in array.steps
        bytes = max(bytes, at + sizeof(Int))
    end
    mod = B.insert_block.parent.parent
    none = private_constant!(mod, LLVM.null(LLVM.ArrayType(i64, cld(bytes, sizeof(Int)))), "enzyme_no_object")
    none = LLVM.const_pointercast(none, LLVM.PointerType(i8))
    typeof_fn, typeof_ty = get_function!(mod, "jl_typeof", LLVM.FunctionType(T_prjlvalue, LLVM.LLVMType[T_prjlvalue]))
    nothing_object = unsafe_to_llvm(B, nothing)
    for (at, T) in array.steps
        at == 0 || (place = LLVM.gep!(B, i8, place, LLVM.Value[LLVM.ConstantInt(i64, at)]))
        object = LLVM.load!(B, T_prjlvalue, LLVM.pointercast!(B, place, LLVM.PointerType(T_prjlvalue, LLVM.addrspace(place.value_type))))
        missing_object = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, object, LLVM.null(T_prjlvalue))
        object = LLVM.select!(B, missing_object, nothing_object, object)
        type = call!(B, typeof_ty, typeof_fn, LLVM.Value[object])
        expected = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, type, unsafe_to_llvm(B, T))
        reached = struct_ptr!(B, object, i8)
        place = LLVM.select!(B, expected, reached, LLVM.addrspacecast!(B, none, reached.value_type))
    end
    return LLVM.pointercast!(B, place, LLVM.PointerType(i64, LLVM.addrspace(place.value_type)))
end
