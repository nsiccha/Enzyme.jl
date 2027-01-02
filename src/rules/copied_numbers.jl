# The derivatives of numbers that Julia's runtime copies together with references (repair
# `copied_struct_numbers`).
#
# Julia copies an array whose elements hold references with a call of its runtime
# (`jl_genericmemory_copyto`, and `jl_array_copy` before 1.11). For
#
#     struct P; w::Float64; v::Vector{Float64}; end
#
# such a call copies the numbers `w` as well. A shadow holds two kinds of data then: the
# references lead to the shadows of what they refer to, and have to be copied when the primal's
# are. The numbers are adjoints. The augmented forward pass must leave them alone, since the
# caller may pass a destination with adjoints in it, and the reverse pass must add those of the
# copy to those of the original and clear them in the copy.
#
# The rules find the numbers from the element type. The functions they call are built in LLVM
# IR, one for each layout, so an outer derivative differentiates them like any other code.

# Where the elements of an array or memory hold numbers with a derivative: the distance between
# two elements, and the offset and the type of each number in one.
struct StoredNumbers
    stride::Int
    numbers::Vector{Tuple{Int, DataType}}
    # The runtime takes the index of an element of a bits union, not its address.
    indexed::Bool
end

"""
    stored_numbers(arty, world)::Union{Nothing, StoredNumbers}

The numbers with a derivative that the elements of an `Array` or `Memory` of type `arty` store
inline. `nothing` if the type does not tell: it is not concrete, or an element holds a union
of which several members take up space, so that only the selector tells what the bytes are.
"""
function stored_numbers(@nospecialize(arty), world::UInt)::Union{Nothing, StoredNumbers}
    isconcretetype(arty) || return nothing
    T = eltype(arty)
    numbers = Tuple{Int, DataType}[]
    collect_stored_numbers!(numbers, T, 0, world) || return nothing
    return StoredNumbers(Base.elsize(arty), numbers, Base.isbitsunion(T))
end

function collect_stored_numbers!(numbers::Vector{Tuple{Int, DataType}}, @nospecialize(T), offset::Int, world::UInt)::Bool
    # A reference, or data no derivative can reach, whose shadow is a copy of it.
    (Base.allocatedinline(T) && !guaranteed_const_nongen(T, world)) || return true
    if T isa Union
        members = Any[]
        for member in Base.uniontypes(T)
            sizeof(member) > 0 && push!(members, member)
        end
        length(members) == 1 && return collect_stored_numbers!(numbers, members[1], offset, world)
        found = Tuple{Int, DataType}[]
        for member in members
            collect_stored_numbers!(found, member, 0, world) || return false
        end
        return isempty(found)
    elseif isprimitivetype(T)
        T <: AbstractFloat || return true
        T <: Base.IEEEFloat || return false
        push!(numbers, (offset, T))
        return true
    end
    for i in 1:fieldcount(T)
        collect_stored_numbers!(numbers, fieldtype(T, i), offset + Int(fieldoffset(T, i)), world) || return false
    end
    return true
end

# The address of the number of type `F` at `offset` in element `index` from `elements` on. It counts
# in numbers, not in bytes: with typed pointers, LLVM only vectorizes a loop over addresses that a
# `getelementptr` of the number's own type gives.
function stored_number_address!(
        B::LLVM.IRBuilder, @nospecialize(elements::LLVM.Value), @nospecialize(index::LLVM.Value),
        stride::Int, offset::Int, F::DataType,
    )
    T_size = index.value_type
    size = sizeof(F)
    @assert stride % size == 0 && offset % size == 0
    T = convert(LLVMType, F)
    numbers = bitcast!(B, elements, LLVM.PointerType(T, elements.value_type.addrspace))
    stride == size || (index = mul!(B, index, LLVM.ConstantInt(T_size, stride ÷ size)))
    offset == 0 || (index = add!(B, index, LLVM.ConstantInt(T_size, offset ÷ size)))
    return inbounds_gep!(B, T, numbers, LLVM.Value[index])
end

function load_stored_number!(B::LLVM.IRBuilder, @nospecialize(T::LLVM.LLVMType), @nospecialize(address::LLVM.Value), alignment::Int)
    value = load!(B, T, address)
    value.alignment = alignment
    return value
end

function store_stored_number!(B::LLVM.IRBuilder, @nospecialize(value::LLVM.Value), @nospecialize(address::LLVM.Value), alignment::Int)
    store = store!(B, value, address)
    store.alignment = alignment
    return store
end

# The bytes of a number that `keep_stored_numbers!` puts aside.
const KEPT_NUMBER_SIZE = 8

"""
    stored_numbers_function!(mod, kind, numbers, T_elements)::LLVM.Function

The function of `mod` that does one of these for `n` elements that hold `numbers`. A pointer to
elements is of type `T_elements`.

- `:keep`: `f(elements, kept, n)` copies the numbers of the elements to `kept`.
- `:put`: `f(elements, kept, n)` copies them back.
- `:give`: `f(copy, original, n)` adds the numbers of the elements `copy` to those of
  `original` and clears them in `copy`. If `original` is null, it only clears them.

- `:give_apart`: the same for elements that do not overlap.

`:give` is the adjoint of a copy like that of `memmove`: `copy` and `original` may overlap. The
elements then go in the opposite order of one in which a loop could copy them.
"""
function stored_numbers_function!(
        mod::LLVM.Module, kind::Symbol, numbers::StoredNumbers, @nospecialize(T_elements::LLVM.LLVMType),
    )::LLVM.Function
    T_int8 = LLVM.Int8Type()
    T_size = LLVM.IntType(8 * sizeof(Int))
    gives = kind === :give || kind === :give_apart
    T_other = gives ? T_elements : LLVM.PointerType(T_int8)
    FT = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_elements, T_other, T_size])
    name = string("enzymejl_", kind, "_numbers.", T_elements.addrspace, ".", numbers.stride)
    for (offset, T) in numbers.numbers
        name = string(name, ".", offset, "_", 8 * sizeof(T))
    end
    if haskey(mod.functions, name)
        f = mod.functions[name]
        f.function_type == FT && return f
    end

    f = LLVM.Function(mod, name, FT)
    f.linkage = LLVM.Linkage.Internal
    push!(f.function_attributes, StringAttribute(HELPER))
    push!(f.function_attributes, EnumAttribute(:nounwind))
    push!(f.function_attributes, EnumAttribute(:nofree))
    # GC lowering takes a call that only accesses its arguments for no safepoint, which is right.
    f.memory_effects = LLVM.MemoryEffects(argmem = :readwrite)
    for i in 1:2
        push!(f.parameter_attributes[i], nocapture_attr())
        kind === :give || push!(f.parameter_attributes[i], EnumAttribute(:noalias))
    end

    @dispose builder = IRBuilder() begin
        entry = BasicBlock(f, "entry")
        start = BasicBlock(f, "start")
        loop = BasicBlock(f, "loop")
        clear = gives ? BasicBlock(f, "clear") : nothing
        exit = BasicBlock(f, "exit")
        elements, other, n = collect(f.parameters)
        zero_size, one_size = LLVM.ConstantInt(T_size, 0), LLVM.ConstantInt(T_size, 1)

        position!(builder, LLVM.at_end(entry))
        br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, n, zero_size), exit, start)

        position!(builder, LLVM.at_end(start))
        down = kind === :give ? icmp!(builder, LLVM.IntPredicate.ULT, elements, other) : nothing
        last = sub!(builder, n, one_size)
        if clear === nothing
            br!(builder, loop)
        else
            br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, other, LLVM.null(T_other)), clear, loop)
        end

        for block in (loop, clear)
            block === nothing && continue
            position!(builder, LLVM.at_end(block))
            i = LLVM.phi!(builder, T_size)
            index = block === loop && down !== nothing ? select!(builder, down, sub!(builder, last, i), i) : i
            for (k, (offset, F)) in enumerate(numbers.numbers)
                T = convert(LLVMType, F)
                alignment = min(sizeof(F), sizeof(Int))
                element = stored_number_address!(builder, elements, index, numbers.stride, offset, F)
                if gives
                    value = load_stored_number!(builder, T, element, alignment)
                    cleared = store_stored_number!(builder, LLVM.null(T), element, alignment)
                    # An outer derivative cannot see what the zero is: where there is no original, nothing reads the number.
                    cleared.metadata["enzyme_truetype"] = fullmd_entries_to_md([(Enzyme.typetree_primitive(F), 0)])
                    block === loop || continue
                    original = stored_number_address!(builder, other, index, numbers.stride, offset, F)
                    sum = fadd!(builder, load_stored_number!(builder, T, original, alignment), value)
                    store_stored_number!(builder, sum, original, alignment)
                else
                    kept = stored_number_address!(
                        builder, other, index, KEPT_NUMBER_SIZE * length(numbers.numbers), KEPT_NUMBER_SIZE * (k - 1), F
                    )
                    from, into = kind === :keep ? (element, kept) : (kept, element)
                    store_stored_number!(builder, load_stored_number!(builder, T, from, alignment), into, alignment)
                end
            end
            next = add!(builder, i, one_size)
            append!(i.incoming, [(zero_size, start), (next, block)])
            br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, next, n), exit, block)
        end

        position!(builder, LLVM.at_end(exit))
        ret!(builder)
    end
    return f
end

# Call the function above. `roots` own the elements, which only raw pointers may lead to.
function call_stored_numbers_function!(
        B::LLVM.IRBuilder, kind::Symbol, numbers::StoredNumbers, @nospecialize(elements::LLVM.Value),
        @nospecialize(other::LLVM.Value), @nospecialize(n::LLVM.Value), roots::Vector{LLVM.Value},
    )
    f = stored_numbers_function!(B.insert_block.parent.parent, kind, numbers, elements.value_type)
    bundles = isempty(roots) ? LLVM.OperandBundle[] : [LLVM.OperandBundle("jl_roots", roots)]
    call!(B, f.function_type, f, LLVM.Value[elements, other, n], bundles)
    return nothing
end

# The pointer to the elements that the runtime takes as the memory `mem` and `position`.
function runtime_elements(B::LLVM.IRBuilder, @nospecialize(mem::LLVM.Value), @nospecialize(position::LLVM.Value), numbers::StoredNumbers)
    T_int8 = LLVM.Int8Type()
    T_size = LLVM.IntType(8 * sizeof(Int))
    if numbers.indexed
        position.value_type isa LLVM.PointerType && (position = ptrtoint!(B, position, T_size))
        data = bitcast!(B, get_memory_data(B, mem), LLVM.PointerType(T_int8))
        return inbounds_gep!(B, T_int8, data, LLVM.Value[mul!(B, position, LLVM.ConstantInt(T_size, numbers.stride))])
    end
    position.value_type isa LLVM.PointerType && return bitcast!(B, position, LLVM.PointerType(T_int8))
    return inttoptr!(B, position, LLVM.PointerType(T_int8))
end

# `value` where the shadow is not the primal itself, which marks constant data with runtime
# activity, else `constant`.
function unless_own_shadow(
        B::LLVM.IRBuilder, @nospecialize(primal::Union{Nothing, LLVM.Value}), @nospecialize(shadow::LLVM.Value),
        @nospecialize(value::LLVM.Value), @nospecialize(constant::LLVM.Value),
    )
    primal === nothing && return value
    return select!(B, icmp!(B, LLVM.IntPredicate.EQ, primal, shadow), constant, value)
end

lane_value(B::LLVM.IRBuilder, @nospecialize(shadow::LLVM.Value), width::Int, idx::Int) =
    width == 1 ? shadow : extract_value!(B, shadow, idx - 1)

# Where the runtime finds the elements of a shadow memory: an address for each lane, or an index
# that is the primal's.
function shadow_positions(
        B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(position::LLVM.Value), numbers::StoredNumbers, reverse::Bool,
    )
    value = numbers.indexed ? new_from_original(gutils, position) : invert_pointer(gutils, position, B)
    return reverse ? lookup_value(gutils, value, B) : value
end
lane_position(B::LLVM.IRBuilder, @nospecialize(positions::LLVM.Value), width::Int, idx::Int, numbers::StoredNumbers) =
    numbers.indexed ? positions : lane_value(B, positions, width, idx)

# What `jl_genericmemory_copyto` copies: `StoredNumbers`, or `nothing` as `stored_numbers`.
function numbers_copied_by(orig::LLVM.CallInst)::Union{Nothing, StoredNumbers}
    legal, arty, _ = abs_typeof(orig.operands[1], enzyme_context())
    return legal ? stored_numbers(arty, enzyme_world()) : nothing
end

function emit_unknown_numbers_error(B::LLVM.IRBuilder, orig::LLVM.CallInst)
    _, arty, _ = abs_typeof(orig.operands[1], enzyme_context())
    emit_error(
        B, orig, string(
            "Enzyme: cannot differentiate a copy of the elements of ", arty, " in Reverse mode: the type does not tell ",
            "where an element holds numbers. An array whose elements hold a union of several types with data, such as ",
            "Union{Int, Float64}, can be copied with a loop over its elements"
        )
    )
    return nothing
end

# Before a rule copies the elements `position` of the shadow memory `mem` over: put the numbers
# they hold aside, for each lane. Returns what `put_stored_numbers!` takes.
function keep_stored_numbers!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, numbers::StoredNumbers)
    width = Int(get_width(gutils))
    T_size = LLVM.IntType(8 * sizeof(Int))
    mems = invert_pointer(gutils, orig.operands[1], B)
    positions = shadow_positions(B, gutils, orig.operands[2], numbers, false)
    n = new_from_original(gutils, orig.operands[5])
    primal = get_runtime_activity(gutils) ? new_from_original(gutils, orig.operands[1]) : nothing
    mod = B.insert_block.parent.parent
    T_ptr8 = LLVM.PointerType(LLVM.Int8Type())
    malloc, malloc_FT = get_function!(mod, "malloc", LLVM.FunctionType(T_ptr8, LLVM.LLVMType[T_size]))
    size = mul!(B, n, LLVM.ConstantInt(T_size, KEPT_NUMBER_SIZE * length(numbers.numbers)))
    kept = NTuple{4, LLVM.Value}[]
    for idx in 1:width
        mem = lane_value(B, mems, width, idx)
        elements = runtime_elements(B, mem, lane_position(B, positions, width, idx, numbers), numbers)
        count = unless_own_shadow(B, primal, mem, n, LLVM.ConstantInt(T_size, 0))
        buffer = call!(B, malloc_FT, malloc, LLVM.Value[size])
        call_stored_numbers_function!(B, :keep, numbers, elements, buffer, count, LLVM.Value[mem])
        push!(kept, (mem, elements, buffer, count))
    end
    return kept
end

function put_stored_numbers!(B::LLVM.IRBuilder, kept::Vector{NTuple{4, LLVM.Value}}, numbers::StoredNumbers)
    mod = B.insert_block.parent.parent
    T_ptr8 = LLVM.PointerType(LLVM.Int8Type())
    free, free_FT = get_function!(mod, "free", LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_ptr8]))
    for (mem, elements, buffer, count) in kept
        call_stored_numbers_function!(B, :put, numbers, elements, buffer, count, LLVM.Value[mem])
        call!(B, free_FT, free, LLVM.Value[buffer])
    end
    return nothing
end

# The reverse pass of `jl_genericmemory_copyto`.
function give_stored_numbers!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, numbers::StoredNumbers)
    width = Int(get_width(gutils))
    T_size = LLVM.IntType(8 * sizeof(Int))
    active = !is_constant_value(gutils, orig.operands[3]) && (numbers.indexed || !is_constant_value(gutils, orig.operands[4]))
    runtime_activity = get_runtime_activity(gutils)
    mems = lookup_value(gutils, invert_pointer(gutils, orig.operands[1], B), B)
    positions = shadow_positions(B, gutils, orig.operands[2], numbers, true)
    n = lookup_value(gutils, new_from_original(gutils, orig.operands[5]), B)
    primal = runtime_activity ? lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B) : nothing
    if active
        source_mems = lookup_value(gutils, invert_pointer(gutils, orig.operands[3], B), B)
        source_positions = shadow_positions(B, gutils, orig.operands[4], numbers, true)
        source = runtime_activity ? lookup_value(gutils, new_from_original(gutils, orig.operands[3]), B) : nothing
    end
    for idx in 1:width
        mem = lane_value(B, mems, width, idx)
        elements = runtime_elements(B, mem, lane_position(B, positions, width, idx, numbers), numbers)
        roots = LLVM.Value[mem]
        original = LLVM.null(elements.value_type)
        if active
            source_mem = lane_value(B, source_mems, width, idx)
            push!(roots, source_mem)
            source_elements = runtime_elements(B, source_mem, lane_position(B, source_positions, width, idx, numbers), numbers)
            original = unless_own_shadow(B, source, source_mem, source_elements, original)
        end
        count = unless_own_shadow(B, primal, mem, n, LLVM.ConstantInt(T_size, 0))
        call_stored_numbers_function!(B, :give, numbers, elements, original, count, roots)
    end
    return nothing
end

# A copy that the runtime makes in new storage: `jl_array_copy` (`copy` before Julia 1.11) and
# `jl_genericmemory_copy_slice` (1.11). The rules make the shadow of such a copy even where the
# original is its own shadow, so the two never share storage.

# The type of the array that `orig` copies, or `nothing`. A branch or a loop can have chosen the array, and a loop can copy its
# own copy again.
function copied_array_type(orig::LLVM.CallInst)::Union{Nothing, DataType}
    found = nothing
    todo, seen = LLVM.Value[orig.operands[1]], Set{LLVM.Value}()
    while !isempty(todo)
        val = pop!(todo)
        val in seen && continue
        push!(seen, val)
        if val isa LLVM.PHIInst
            for (value, _) in val.incoming
                push!(todo, value)
            end
        elseif val isa LLVM.SelectInst
            push!(todo, val.operands[2], val.operands[3])
        elseif val isa LLVM.CallInst && called_function_name(val) in ("jl_array_copy", "ijl_array_copy")
            push!(todo, val.operands[1])
        elseif !(val isa Union{LLVM.UndefValue, LLVM.PoisonValue})
            legal, T, _ = abs_typeof(val, enzyme_context())
            legal && T isa DataType && isconcretetype(T) && (found === nothing || found === T) || return nothing
            found = T
        end
    end
    return found
end

"""
    numbers_in_new_copy(orig)::Union{Nothing, StoredNumbers}

The numbers in the elements that `orig` copies, if they lie beside data of another type or in a
union. `nothing` for other elements, which `arraycopy_common` treats as one kind of data all through.
"""
function numbers_in_new_copy(orig::LLVM.CallInst)::Union{Nothing, StoredNumbers}
    arty = copied_array_type(orig)
    arty === nothing && return nothing
    T = eltype(arty)
    isbitstype(T) && !Interpreter.holds_mixed_numbers(T) && return nothing
    numbers = stored_numbers(arty, enzyme_world())
    return numbers === nothing || isempty(numbers.numbers) ? nothing : numbers
end

# Whether `orig` copies elements that hold references, and numbers in places the type does not tell.
function copies_unknown_numbers(orig::LLVM.CallInst)::Bool
    arty = copied_array_type(orig)
    (arty !== nothing && elements_hold_references(eltype(arty))) || return false
    return stored_numbers(arty, enzyme_world()) === nothing
end

"""
    numbers_of_one_type(orig)::Union{Nothing, StoredNumbers}

The numbers that `orig`, a `jl_array_copy`, copies, if type analysis finds that the array holds
nothing but numbers of one type. They count as elements of their own here.
"""
function numbers_of_one_type(gutils::GradientUtils, orig::LLVM.CallInst)::Union{Nothing, StoredNumbers}
    tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils, orig))
    API.EnzymeTypeTreeLookupEq(tt, sizeof(Int), string(orig.parent.parent.parent.datalayout))
    data0!(tt)
    ct = API.EnzymeTypeTreeInner0(tt)
    T = ct == API.DT_Double ? Float64 : ct == API.DT_Float ? Float32 : ct == API.DT_Half ? Float16 : nothing
    return T === nothing ? nothing : StoredNumbers(sizeof(T), [(0, T)], false)
end

# The pointer to the first element of an array or memory.
function first_element(B::LLVM.IRBuilder, @nospecialize(storage::LLVM.Value), memory::Bool)
    data = memory ? get_memory_data(B, storage) : get_array_data(B, storage)
    return bitcast!(B, data, LLVM.PointerType(LLVM.Int8Type(), data.value_type.addrspace))
end

# Clear the numbers in the new shadow `copies` of a copy, which holds those of the shadow it was
# made from.
function clear_stored_numbers!(
        B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, @nospecialize(copies::LLVM.Value),
        numbers::StoredNumbers, memory::Bool,
    )
    width = Int(get_width(gutils))
    for idx in 1:width
        copy = lane_value(B, copies, width, idx)
        elements = first_element(B, copy, memory)
        n = memory ? new_from_original(gutils, orig.operands[3]) : get_array_len(B, copy)
        call_stored_numbers_function!(B, :give_apart, numbers, elements, LLVM.null(elements.value_type), n, LLVM.Value[copy])
    end
    return nothing
end

# Whether the derivative has a shadow of what `orig` returns.
function needs_shadow(gutils::GradientUtils, orig::LLVM.CallInst)::Bool
    primal, shadow = Ref{UInt8}(0), Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(gutils, orig, primal, shadow, API.DEM_ReverseModePrimal)
    return shadow[] != 0
end

# The reverse pass of such a copy.
function give_new_copy!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, numbers::StoredNumbers, memory::Bool)
    needs_shadow(gutils, orig) || return nothing
    width = Int(get_width(gutils))
    T_size = LLVM.IntType(8 * sizeof(Int))
    copies = lookup_value(gutils, invert_pointer(gutils, orig, B), B)
    originals = lookup_value(gutils, invert_pointer(gutils, orig.operands[1], B), B)
    source = get_runtime_activity(gutils) ? lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B) : nothing
    if memory
        positions = shadow_positions(B, gutils, orig.operands[2], numbers, true)
        len = lookup_value(gutils, new_from_original(gutils, orig.operands[3]), B)
    end
    for idx in 1:width
        copy = lane_value(B, copies, width, idx)
        original = lane_value(B, originals, width, idx)
        elements = first_element(B, copy, memory)
        original_elements, n = if memory
            runtime_elements(B, original, lane_position(B, positions, width, idx, numbers), numbers), len
        else
            # The reverse of whatever changed the copy's length has restored it. The original's
            # may have been another one than it is now, or was where that array was made.
            size = mul!(B, get_array_len(B, copy), zext!(B, get_array_elsz(B, copy), T_size))
            first_element(B, original, false), udiv!(B, size, LLVM.ConstantInt(T_size, numbers.stride))
        end
        original_elements = unless_own_shadow(B, source, original, original_elements, LLVM.null(elements.value_type))
        call_stored_numbers_function!(B, :give_apart, numbers, elements, original_elements, n, LLVM.Value[copy, original])
    end
    return nothing
end
