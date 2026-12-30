# Which part of an array a function stores through one name before it reads through another.
#
# `overwritten_reads.jl` raises where a `Const` and a `Duplicated` argument share memory and the
# function may read through the first what it stored through the second. Often the two only have the
# buffer in common: a constant lies in one part of it, and what the function computes goes to another.
# Then nothing is lost, but only the running function knows where both parts are.
#
# So the derivative notes the bytes that are stored through the `Duplicated` argument, compares what is
# read through the `Const` one with them, and raises before it returns or goes on to the reverse pass.
# The same goes for what has a derivative and is stored through the `Const` argument.
# `add_range_notes!` puts calls that ask for this into the function, and into copies of its callees,
# before it is differentiated. The address of the notes is an integer that all of them take, 0 while no
# arrays share memory. After the differentiation, `place_range_notes!` replaces the calls by what they stand
# for, also in functions that are called as they are.
#
# A loop gets its calls before it if the bytes that it reaches can be computed there (`value_bounds`).
#
# The derivative for separate arrays needs no notes for those arrays (`relies_on_separate_arrays!`).
# A raw pointer may still read from any of them, including from the middle of one.

# What the notes say about the reads of a pair.
const READ_LOST = UInt(1)
const READ_LATER = UInt(2)

# How many separate ranges are kept for each array that is written.
const RANGES_PER_WRITER = 16
# With more pairs of arrays, the derivative compares the whole arrays. So it does in further callees.
const MAX_NOTED_PAIRS = 64
const MAX_NOTED_CALLEES = 32
# With more comparisons in one loop, it notes each access.
const MAX_LOOP_COMPARISONS = 32

"""
    RangeLayout(readers, writers, pairs)

What the notes hold, as words:

- where each of `readers` and `writers` begins and ends;
- for each of `pairs`, a reader and a writer, whether it shares memory, whether a read was lost (`READ_LOST`) or may come
  at any time (`READ_LATER`), and the address of the message about it;
- for each writer, where the ranges begin and end that were stored (`note_stored_range`).

The last pair may be (0, 0) for reads through raw pointers. It has no array headers. Its
stores use one extra set of ranges, after the writers with known headers.
"""
struct RangeLayout
    readers::Vector{ArgumentArray}
    writers::Vector{ArgumentArray}
    pairs::Vector{Tuple{Int, Int}}
end
array_word(layout::RangeLayout, i::Int, writes::Bool)::Int = 2 * (i - 1 + (writes ? length(layout.readers) : 0))
pair_word(layout::RangeLayout, k::Int)::Int = 2 * (length(layout.readers) + length(layout.writers)) + 3 * (k - 1)
ranges_word(layout::RangeLayout, writer::Int)::Int =
    pair_word(layout, length(layout.pairs) + 1) + 2 * RANGES_PER_WRITER * (writer == 0 ? length(layout.writers) : writer - 1)

# Whether the bytes that a function stores and reads can be compared for this pair.
is_noted_pair(pair::LatePair)::Bool = pair[3].kind == LATE_READ && !has_object(pair) &&
    (pair[1].source, pair[2].source) in ((FROM_CONST, FROM_DUPLICATED), (FROM_DUPLICATED, FROM_CONST))

function RangeLayout(pairs::Vector{LatePair})
    layout = RangeLayout(ArgumentArray[], ArgumentArray[], Tuple{Int, Int}[])
    for (reader, writer, _) in pairs
        i = array_number!(layout.readers, reader)
        j = array_number!(layout.writers, writer)
        push!(layout.pairs, (i, j))
    end
    return layout
end
function array_number!(arrays::Vector{ArgumentArray}, array::ArgumentArray)::Int
    i = findfirst(==(array), arrays)
    i === nothing || return i
    push!(arrays, array)
    return length(arrays)
end

# The layout as operands of the call that gives the address of the notes: how many arrays are read and written,
# the place of each in the arguments, and the numbers of each pair.
function layout_operands(layout::RangeLayout)::Vector{LLVM.Value}
    words = Int[length(layout.readers), length(layout.writers)]
    for array in Iterators.flatten((layout.readers, layout.writers))
        push!(words, array.position, array.at)
    end
    for (i, j) in layout.pairs
        push!(words, i, j)
    end
    return LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), word) for word in words]
end

# The pairs that the notes given by `call` are about, by the places of their arrays, in order.
const PlacePair = NTuple{4, Int}
const RAW_POINTER_PAIR = (0, 0, 0, 0)
place_pair(pair::LatePair)::PlacePair = (pair[1].position, pair[1].at, pair[2].position, pair[2].at)
function noted_places(call::LLVM.CallInst)::Vector{PlacePair}
    words = Int[convert(Int, op::LLVM.ConstantInt) for op in Iterators.drop(call.arguments, 1)]
    readers, writers = words[1], words[2]
    found = PlacePair[]
    for at in (3 + 2 * (readers + writers)):2:length(words)
        if words[at] == 0
            push!(found, RAW_POINTER_PAIR)
            continue
        end
        r, w = 1 + 2 * words[at], 1 + 2 * (readers + words[at + 1])
        push!(found, (words[r], words[r + 1], words[w], words[w + 1]))
    end
    return found
end

## Where a loop reads or writes

const ValueBounds = Union{Nothing, Tuple{LLVM.Value, LLVM.Value}}

# The loop `blocks`, and `loops`, it and those in it. With a `builder`, the bounds are computed before it; without
# one, only whether they can be. `moved` and `bounds` are what is known already.
struct LoopBounds
    blocks::Set{LLVM.BasicBlock}
    loops::Vector{CountedLoop}
    builder::Union{Nothing, LLVM.IRBuilder}
    moved::Dict{LLVM.Value, Union{Nothing, LLVM.Value}}
    bounds::Dict{LLVM.Value, ValueBounds}
end
LoopBounds(blocks::Set{LLVM.BasicBlock}, loops::Vector{CountedLoop}, builder::Union{Nothing, LLVM.IRBuilder}) =
    LoopBounds(blocks, loops, builder, Dict{LLVM.Value, Union{Nothing, LLVM.Value}}(), Dict{LLVM.Value, ValueBounds}())

is_outside(scope::LoopBounds, @nospecialize(v::LLVM.Value))::Bool = !isa(v, LLVM.Instruction) || !(v.parent in scope.blocks)

# `v`, which is the same in all steps of the loop, computed before it. `nothing` if that is not known.
function before_loop!(scope::LoopBounds, @nospecialize(v::LLVM.Value))::Union{Nothing, LLVM.Value}
    is_outside(scope, v) && return v
    haskey(scope.moved, v) && return scope.moved[v]
    # A phi, a load or a call may give another value in each step.
    scope.moved[v] = nothing
    is_call = isa(v, LLVM.CallInst)
    (v.opcode in PURE_OPCODES || (is_call && called_function_name(v) in PURE_INDEX_CALLS)) || return nothing
    ops = is_call ? collect(LLVM.Value, v.arguments) : collect(LLVM.Value, v.operands)
    moved = LLVM.Value[]
    for op in ops
        before = before_loop!(scope, op)
        before === nothing && return nothing
        push!(moved, before)
    end
    B = scope.builder
    B === nothing && return scope.moved[v] = v
    twin = copy(v)
    LLVM.API.LLVMInsertIntoBuilder(B, twin)
    for (i, op) in enumerate(moved)
        twin.operands[i] = op
    end
    return scope.moved[v] = twin
end

# What gives the same for the same operands, and cannot fail.
const PURE_OPCODES = (
    LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Mul, LLVM.Opcode.Shl, LLVM.Opcode.LShr, LLVM.Opcode.AShr,
    LLVM.Opcode.And, LLVM.Opcode.Or, LLVM.Opcode.Xor, LLVM.Opcode.ICmp, LLVM.Opcode.Select, LLVM.Opcode.GetElementPtr,
    LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.ZExt, LLVM.Opcode.SExt, LLVM.Opcode.Trunc,
    LLVM.Opcode.ExtractValue,
)
const PURE_INDEX_CALLS = ("llvm.smax.i64", "llvm.smin.i64", "llvm.umax.i64", "llvm.umin.i64", "julia.gc_loaded")

# One of the functions of the builder, or without one a stand-in.
function computed!(op::F, scope::LoopBounds, a::LLVM.Value, b::LLVM.Value)::LLVM.Value where {F}
    B = scope.builder
    return B === nothing ? a : op(B, a, b)
end
smaller!(B::LLVM.IRBuilder, a::LLVM.Value, b::LLVM.Value)::LLVM.Value =
    LLVM.select!(B, LLVM.icmp!(B, LLVM.API.LLVMIntSLT, a, b), a, b)
larger!(B::LLVM.IRBuilder, a::LLVM.Value, b::LLVM.Value)::LLVM.Value =
    LLVM.select!(B, LLVM.icmp!(B, LLVM.API.LLVMIntSLT, a, b), b, a)

function either_bounds!(scope::LoopBounds, a::ValueBounds, b::ValueBounds)::ValueBounds
    (a === nothing || b === nothing) && return nothing
    return computed!(smaller!, scope, a[1], b[1]), computed!(larger!, scope, a[2], b[2])
end

"""
    value_bounds(scope, v)::ValueBounds

The smallest and the largest value that the 64-bit integer `v` may have in the loop. `nothing` if they are not
known before it.
"""
function value_bounds(scope::LoopBounds, @nospecialize(v::LLVM.Value))::ValueBounds
    v.value_type == LLVM.Int64Type() || return nothing
    before = before_loop!(scope, v)
    before === nothing || return before, before
    haskey(scope.bounds, v) && return scope.bounds[v]
    scope.bounds[v] = nothing
    return scope.bounds[v] = varying_bounds(scope, v)
end

# The same for a value that may differ in each step.
function varying_bounds(scope::LoopBounds, @nospecialize(v::LLVM.Value))::ValueBounds
    if isa(v, LLVM.PHIInst)
        i = findfirst(Base.Fix2(is_header, v.parent), scope.loops)
        i === nothing || return counter_bounds(scope, scope.loops[i], v)
        found = nothing
        for (k, (way, _)) in enumerate(v.incoming)
            bounds = value_bounds(scope, way)
            bounds === nothing && return nothing
            found = k == 1 ? bounds : either_bounds!(scope, found, bounds)
        end
        return found
    elseif isa(v, LLVM.SelectInst)
        return either_bounds!(scope, value_bounds(scope, v.operands[2]), value_bounds(scope, v.operands[3]))
    elseif isa(v, LLVM.CallInst)
        nm = called_function_name(v)
        nm in ("llvm.smax.i64", "llvm.smin.i64") || return nothing
        a, b = value_bounds(scope, v.arguments[1]), value_bounds(scope, v.arguments[2])
        (a === nothing || b === nothing) && return nothing
        nm == "llvm.smin.i64" && return computed!(smaller!, scope, a[1], b[1]), computed!(smaller!, scope, a[2], b[2])
        return computed!(larger!, scope, a[1], b[1]), computed!(larger!, scope, a[2], b[2])
    end
    op = v.opcode
    op == LLVM.Opcode.Freeze && return value_bounds(scope, v.operands[1])
    op in (LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Mul, LLVM.Opcode.Shl) || return nothing
    a, b = value_bounds(scope, v.operands[1]), value_bounds(scope, v.operands[2])
    (a === nothing || b === nothing) && return nothing
    if op == LLVM.Opcode.Add
        return computed!(LLVM.add!, scope, a[1], b[1]), computed!(LLVM.add!, scope, a[2], b[2])
    elseif op == LLVM.Opcode.Sub
        return computed!(LLVM.sub!, scope, a[1], b[2]), computed!(LLVM.sub!, scope, a[2], b[1])
    elseif op == LLVM.Opcode.Shl
        isa(v.operands[2], LLVM.ConstantInt) || return nothing
        return computed!(LLVM.shl!, scope, a[1], b[1]), computed!(LLVM.shl!, scope, a[2], b[1])
    end
    found = nothing
    for x in a, y in b
        product = computed!(LLVM.mul!, scope, x, y)
        found = found === nothing ? (product, product) : either_bounds!(scope, found, (product, product))
    end
    return found
end

# The same for the counter `phi` of `loop`, which leaves at its latch where the counter reaches an end.
function counter_bounds(scope::LoopBounds, loop::CountedLoop, phi::LLVM.PHIInst)::ValueBounds
    start = next = nothing
    for (way, bb) in phi.incoming
        if bb == loop.latch
            next = way
        else
            start === nothing || return nothing
            start = way
        end
    end
    (start === nothing || !isa(next, LLVM.Instruction)) && return nothing
    next.opcode == LLVM.Opcode.Add && next.operands[1] == phi && isa(next.operands[2], LLVM.ConstantInt) || return nothing
    step = convert(Int, next.operands[2])
    branch = loop.latch.terminator
    (isa(branch, LLVM.BrInst) && length(branch.successors) == 2) || return nothing
    cond = branch.condition
    isa(cond, LLVM.ICmpInst) || return nothing
    goes_on = branch.successors[1] == loop.header
    differ = cond.predicate == (goes_on ? LLVM.API.LLVMIntNE : LLVM.API.LLVMIntEQ)
    below = cond.predicate == (goes_on ? LLVM.API.LLVMIntSLT : LLVM.API.LLVMIntSGE)
    (differ || (below && step > 0)) || return nothing
    a, b = cond.operands[1], cond.operands[2]
    differ && (b == phi || b == next) && ((a, b) = (b, a))
    (a == phi || a == next) || return nothing
    first_values = value_bounds(scope, start)
    ends = value_bounds(scope, b)
    (first_values === nothing || ends === nothing) && return nothing
    # The counter of the last step is the end, or one step before it if the next one is compared. With
    # `<`, it may be less.
    past = (a == next ? step : 0) - (below ? step - 1 : 0)
    i64 = LLVM.Int64Type()
    lowest = computed!(LLVM.sub!, scope, ends[1], LLVM.ConstantInt(i64, past))
    highest = computed!(LLVM.sub!, scope, ends[2], LLVM.ConstantInt(i64, past))
    below && (highest = computed!(larger!, scope, first_values[2], highest))
    return step > 0 ? (first_values[1], highest) : (lowest, first_values[2])
end

"""
    pointer_bounds(scope, ptr, bytes)

A pointer that the loop has from before it, and the first byte and the end of what it reaches from there with
`bytes` at `ptr`. `nothing` if they are not known before the loop.
"""
function pointer_bounds(
        scope::LoopBounds, @nospecialize(ptr::LLVM.Value), @nospecialize(bytes::LLVM.Value),
    )::Union{Nothing, Tuple{LLVM.Value, LLVM.Value, LLVM.Value}}
    size = value_bounds(scope, bytes)
    size === nothing && return nothing
    i64 = LLVM.Int64Type()
    low = high = LLVM.ConstantInt(i64, 0)::LLVM.Value
    while true
        base = before_loop!(scope, ptr)
        base === nothing || return base, low, computed!(LLVM.add!, scope, high, size[2])
        if isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst)
            ptr = ptr.operands[1]
            continue
        end
        isa(ptr, LLVM.GetElementPtrInst) || return nothing
        at = constant_gep_offset(ptr)
        if at !== nothing
            offset = LLVM.ConstantInt(i64, at)::LLVM.Value
            low, high = computed!(LLVM.add!, scope, low, offset), computed!(LLVM.add!, scope, high, offset)
        else
            length(ptr.operands) == 2 || return nothing
            index = value_bounds(scope, ptr.operands[2])
            index === nothing && return nothing
            element = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
            step = LLVM.ConstantInt(i64, Int(LLVM.abi_size(ptr.parent.parent.parent.datalayout, element)))
            low = computed!(LLVM.add!, scope, low, computed!(LLVM.mul!, scope, index[1], step))
            high = computed!(LLVM.add!, scope, high, computed!(LLVM.mul!, scope, index[2], step))
        end
        ptr = ptr.operands[1]
    end
    return nothing
end

## Which instructions read and write

# When an instruction reads: before it stores anything, also after that, or at any time from then on.
const READ_BEFORE_STORES = 0x00
const READ_AFTER_STORES = 0x01
const READ_FROM_NOW_ON = 0x02

# `inst` reads elements of the array `number`, or writes some, `bytes` at `ptr`, or any of them without a `ptr`.
struct RangeSite
    inst::LLVM.Instruction
    number::Int
    writes::Bool
    ptr::Union{Nothing, LLVM.Value}
    bytes::Union{Nothing, LLVM.Value}
    when::UInt8
end
RangeSite(inst::LLVM.Instruction, number::Int, writes::Bool, ptr::Union{Nothing, LLVM.Value} = nothing, bytes::Union{Nothing, LLVM.Value} = nothing) =
    RangeSite(inst, number, writes, ptr, bytes, READ_BEFORE_STORES)

const NOTED_RAW_READ = "enzymejl_raw_read"

# Julia marks unsafe_load with the data tag. The address itself can have come
# from an integer. No reference need lead from its argument to the array it reads.
function raw_pointer_load(inst::LLVM.LoadInst, parameters::Dict{LLVM.Argument, Bool})::Bool
    ptr = inst.operands[1]
    LLVM.addrspace(ptr.value_type) == 0 && is_float_data(inst.value_type) || return false
    if haskey(inst.metadata, "tbaa")
        ops = inst.metadata["tbaa"].operands
        return length(ops) >= 2 && md_node_name(ops[2]) == "jtbaa_data"
    end
    # fixup_metadata! strips the tag from loads through pointer arguments.
    # The original Ptr type still distinguishes them from by-reference arguments.
    while isa(ptr, LLVM.GetElementPtrInst) || isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst)
        ptr = ptr.operands[1]
    end
    isa(ptr, LLVM.Argument) || return false
    # Look up the types once per function, only if a load needs them.
    if isempty(parameters)
        for (i, arg) in enumerate(ptr.parent.parameters)
            T, byref = enzyme_extract_parm_type(ptr.parent, i, false)
            parameters[arg] = T !== nothing && byref == GPUCompiler.BITS_VALUE && T <: Ptr
        end
    end
    return parameters[ptr]
end

# The functions that may read through a raw pointer, including callers. Only if the
# notes cover every writer may the object search disregard these loads.
mutable struct RawPointerReads
    const readers::Set{LLVM.Function}
    const writers::ArrayRoots
    const escapes::Bool
    const loads::Vector{LLVM.LoadInst}
    covered::Bool
end

function raw_pointer_reads(fn::LLVM.Function, writers::Vector{ArgumentArray})::Union{Nothing, RawPointerReads}
    isempty(writers) && return nothing
    readers = Set{LLVM.Function}()
    seen = Set{LLVM.Function}((fn,))
    todo = LLVM.Function[fn]
    while !isempty(todo)
        f = pop!(todo)
        parameters = Dict{LLVM.Argument, Bool}()
        for bb in f.blocks, inst in bb.instructions
            if isa(inst, LLVM.LoadInst) && raw_pointer_load(inst, parameters)
                push!(readers, f)
            elseif isa(inst, LLVM.CallInst)
                called = inst.called_operand
                differentiates_body(called) && !(called in seen) || continue
                push!(seen, called)
                push!(todo, called)
            end
        end
    end
    isempty(readers) && return nothing
    append!(todo, readers)
    while !isempty(todo)
        called = pop!(todo)
        for use in called.uses
            call = use.user
            isa(call, LLVM.CallInst) && call.called_operand == called || continue
            caller = call.parent.parent
            caller in seen && !(caller in readers) || continue
            push!(readers, caller)
            push!(todo, caller)
        end
    end
    roots, escapes = ArrayRoots(writers), any(escape_counts, writers)
    walk = ArrayWalk(true, may_catch_errors(fn); escapes)
    name = NamedArray(fn, roots, walk.summaries)
    isempty(array_accesses(fn, name, true, nothing, walk)) && return nothing
    return RawPointerReads(readers, roots, escapes, LLVM.LoadInst[], true)
end

# State of `note_stored_ranges!`. `stores` counts the stores that got a number. The function may read an array in
# `late_readers` at any time after some instruction. `constant_walk` is the walk for stores through `Const` arguments.
mutable struct RangeWalk
    const layout::RangeLayout
    const walk::ArrayWalk
    const constant_walk::ArrayWalk
    const calls::Dict{String, LLVM.Function}
    const active::Set{LLVM.Function}
    const late_readers::Set{Int}
    const recursive::Dict{LLVM.Function, Bool}
    callees::Int
    stores::Int
end

# A call into a body that gets the notes, too, with what it gets of each array that is read and of each that is written.
# `handed` are, for each of them, the parameters into which the callee may put a reference to the array: the caller follows it
# there.
struct NotedCall
    call::LLVM.CallInst
    readers::Vector{ArrayRoots}
    writers::Vector{ArrayRoots}
    handed::Vector{Vector{Int}}
end
function NotedCall(
        call::LLVM.CallInst, readers::Vector{NamedArray}, writers::Vector{NamedArray}, handed::Vector{Vector{Int}},
    )
    fn = call.parent.parent
    return NotedCall(
        call, ArrayRoots[callee_roots(call, name) for name in readers], ArrayRoots[callee_roots(call, name) for name in writers],
        Vector{Int}[followed_arguments(fn, call, name, given) for (name, given) in zip([readers; writers], handed)],
    )
end

const NOTED_STORE = "enzymejl_noted_store"
# The third operand of `NOTE_STORED_RANGE` in the derivative of the function that stores.
const STORE_HAS_DERIVATIVE = -1

function range_call!(rw::RangeWalk, B::LLVM.IRBuilder, name::String, args::Vector{LLVM.Value})::LLVM.CallInst
    callee = rw.calls[name]
    return call!(B, callee.function_type, callee, args)
end

# Note that the elements at `place`, a pointer with its first byte and end, or the word of a whole array, are stored
# or read. With a second word, the array only counts if it may be read from some time on (`NOTE_LATE_READS`).
function note_access!(
        rw::RangeWalk, B::LLVM.IRBuilder, notes::LLVM.Value, site::RangeSite, place::Vector{LLVM.Value}, id::Int = 0,
    )::Nothing
    i64 = LLVM.Int64Type()
    if site.writes
        writer = LLVM.ConstantInt(i64, ranges_word(rw.layout, site.number))
        range_call!(rw, B, NOTE_STORED_RANGE, LLVM.Value[notes, writer, LLVM.ConstantInt(i64, id), place...])
        return nothing
    end
    for (k, (reader, writer)) in enumerate(rw.layout.pairs)
        reader == site.number || continue
        if site.when == READ_FROM_NOW_ON
            range_call!(rw, B, NOTE_LATE_READS, LLVM.Value[notes, LLVM.ConstantInt(i64, pair_word(rw.layout, k))])
            continue
        end
        words = (pair_word(rw.layout, k), ranges_word(rw.layout, writer))
        call = range_call!(rw, B, NOTE_READ_RANGE, LLVM.Value[notes, LLVM.ConstantInt(i64, words[1]), LLVM.ConstantInt(i64, words[2]), place...])
        if reader == 0
            call.metadata[NOTED_RAW_READ] = LLVM.MDNode(LLVM.Metadata[])
        end
    end
    return nothing
end

whole_array(rw::RangeWalk, site::RangeSite)::Vector{LLVM.Value} =
    LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), array_word(rw.layout, site.number, site.writes))]

stores_through_constant(rw::RangeWalk, writer::Int)::Bool = writer != 0 && rw.layout.writers[writer].source == FROM_CONST

# A number for the store of `site`, by which the derivative finds out whether what it stores has one (`is_noted_active`).
# Through a `Const` argument, only stores are noted that have one (`DerivedValues`). The activity analysis calls them constant,
# so the function that has them may run as it is.
function store_number!(rw::RangeWalk, site::RangeSite)::Int
    site.writes && stores_through_constant(rw, site.number) && return STORE_HAS_DERIVATIVE
    (site.writes && isa(site.inst, LLVM.StoreInst)) || return 0
    if haskey(site.inst.metadata, NOTED_STORE)
        return convert(Int, LLVM.Value(only(site.inst.metadata[NOTED_STORE].operands)))
    end
    id = rw.stores += 1
    site.inst.metadata[NOTED_STORE] = LLVM.MDNode(LLVM.Metadata[LLVM.Metadata(LLVM.ConstantInt(LLVM.Int64Type(), id))])
    return id
end

# Whether what the store with this number stores in `fn` has a derivative.
function is_noted_active(gutils::GradientUtils, fn::LLVM.Function, id::Int)::Bool
    for bb in fn.blocks, inst in bb.instructions
        isa(inst, LLVM.StoreInst) && haskey(inst.metadata, NOTED_STORE) || continue
        convert(Int, LLVM.Value(only(inst.metadata[NOTED_STORE].operands))) == id || continue
        return !is_constant_value(gutils, inst.operands[1])
    end
    return true
end

"""
    note_stored_ranges!(rw, fn, notes, readers, writers, derived)

Put calls into `fn` that note which bytes it stores through the parameters `writers` and which it reads through
`readers`, one entry for each array of `rw.layout`, with those that the caller follows in `handed` (`NotedCall`). A callee that does so is replaced by a copy that takes `notes`,
too. Where neither can tell the bytes, the whole array counts. `derived` are the values in `fn` that may have a derivative.
"""
function note_stored_ranges!(
        rw::RangeWalk, fn::LLVM.Function, notes::LLVM.Value, readers::Vector{ArrayRoots}, writers::Vector{ArrayRoots},
        derived::DerivedValues, handed::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:(length(readers) + length(writers))];
        raw::Union{Nothing, RawPointerReads} = nothing,
    )::Nothing
    push!(rw.active, fn)
    in_readers = NamedArray[NamedArray(fn, roots, rw.walk.summaries) for roots in readers]
    in_writers = NamedArray[NamedArray(fn, roots, rw.walk.summaries) for roots in writers]
    # All of `fn` is looked at before it changes.
    sites = RangeSite[]
    inner = NotedCall[]
    entered = Dict{LLVM.Instruction, Bool}()
    for (writes, names) in ((false, in_readers), (true, in_writers)), (i, name) in enumerate(names)
        # The last writer groups all differentiated arrays for the raw reads.
        grouped = writes && i > length(rw.layout.writers)
        constant = writes && !grouped && stores_through_constant(rw, i)
        writes && !grouped && add_moves!(sites, fn, name, i)
        for access in array_accesses(fn, name, writes, constant ? derived : nothing, constant ? rw.constant_walk : rw.walk)
            # Nothing stores through what the differentiated function returns before it ends.
            writes && length(rw.active) == 1 && is_only_returned(access) && continue
            access.later && is_handed_back(fn, access.inst, handed[writes ? length(in_readers) + i : i]) && continue
            add_range_sites!(rw, sites, inner, entered, access, grouped ? 0 : i, writes, in_readers, in_writers, handed, raw)
        end
    end
    if raw !== nothing
        # A callee can read through a pointer without getting any array.
        dl = fn.parent.datalayout
        parameters = Dict{LLVM.Argument, Bool}()
        for bb in fn.blocks, inst in bb.instructions
            if isa(inst, LLVM.LoadInst) && raw_pointer_load(inst, parameters)
                bytes = LLVM.ConstantInt(LLVM.Int64Type(), Int(LLVM.storage_size(dl, inst.value_type)))
                push!(sites, RangeSite(inst, 0, false, inst.operands[1], bytes))
                push!(raw.loads, inst)
            elseif isa(inst, LLVM.CallInst) && inst.called_operand in raw.readers && !haskey(entered, inst)
                if takes_notes!(rw, inst)
                    push!(inner, NotedCall(inst, in_readers, in_writers, handed))
                else
                    raw.covered = false
                end
            elseif isa(inst, LLVM.CallInst) && only_moves(inst) && any(Base.Fix1(reaches_array, last(in_writers)), inst.arguments)
                raw.covered = false
            end
        end
    end
    place_notes!(rw, fn, notes, sites, LLVM.BasicBlock[one.call.parent for one in inner])
    for one in inner
        given = derived_arguments(derived, one.call)
        copied = pass_notes!(one.call, notes)
        in_copy = callee_activity(derived, copied, push!(given, false), rw.constant_walk)
        note_stored_ranges!(rw, copied, last(copied.parameters), one.readers, one.writers, in_copy, one.handed; raw)
    end
    delete!(rw.active, fn)
    return nothing
end

# Whether `val` is one of the parameters `numbers` of `fn`.
function is_one_of(fn::LLVM.Function, @nospecialize(val::LLVM.Value), numbers::Vector{Int})::Bool
    for i in numbers
        fn.parameters[i] == val && return true
    end
    return false
end

# Whether `inst` puts a reference into one of the parameters `handed` of `fn`, as into the place for what it returns.
function is_handed_back(fn::LLVM.Function, inst::LLVM.Instruction, handed::Vector{Int})::Bool
    if isa(inst, LLVM.StoreInst)
        into = inst.operands[2]
    elseif startswith(called_function_name(inst), "llvm.memcpy.")
        into = inst.arguments[1]
    else
        return false
    end
    base, _ = constant_field_pointer(into)
    return is_one_of(fn, base, handed)
end

# The arguments of `call` that point to memory in which the search follows references to `name`, or in which the caller of `fn`
# does so, `handed`.
function followed_arguments(fn::LLVM.Function, call::LLVM.CallInst, name::NamedArray, handed::Vector{Int})::Vector{Int}
    found = Int[]
    for (i, op) in enumerate(call.arguments)
        isa(op.value_type, LLVM.PointerType) || continue
        base, _ = constant_field_pointer(op)
        (haskey(name.slots, base) || is_one_of(fn, base, handed)) && push!(found, i)
    end
    return found
end

# Add the calls that move elements within the array `name`, as when one of them is deleted. Such a call stores what was
# in the array before, so other searches do not count it.
function add_moves!(sites::Vector{RangeSite}, fn::LLVM.Function, name::NamedArray, number::Int)::Nothing
    for bb in fn.blocks, inst in bb.instructions
        (isa(inst, LLVM.CallInst) && only_moves(inst)) || continue
        any(Base.Fix1(reaches_array, name), inst.arguments) && push!(sites, RangeSite(inst, number, true))
    end
    return nothing
end

function add_range_sites!(
        rw::RangeWalk, sites::Vector{RangeSite}, inner::Vector{NotedCall}, entered::Dict{LLVM.Instruction, Bool},
        access::ArrayAccess, number::Int, writes::Bool, readers::Vector{NamedArray}, writers::Vector{NamedArray},
        handed::Vector{Vector{Int}}, raw::Union{Nothing, RawPointerReads},
    )::Nothing
    inst = access.inst
    i64 = LLVM.Int64Type()
    if access.ptr !== nothing
        push!(sites, RangeSite(inst, number, writes, access.ptr, LLVM.ConstantInt(i64, access.bytes)))
        return nothing
    end
    if isa(inst, LLVM.CallInst)
        nm = called_function_name(inst)
        if !access.later && (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) && inst.arguments[3].value_type == i64
            push!(sites, RangeSite(inst, number, writes, inst.arguments[writes ? 1 : 2], inst.arguments[3]))
            return nothing
        end
        name = number == 0 ? last(writers) : (writes ? writers : readers)[number]
        !access.later && add_blas_sites!(sites, inst, name, number, writes) && return nothing
        # The notes in a copy of the callee say when it reads and writes.
        if !haskey(entered, inst)
            entered[inst] = takes_notes!(rw, inst)
            entered[inst] && push!(inner, NotedCall(inst, readers, writers, handed))
        end
        entered[inst] && return nothing
    end
    if number == 0
        # With no array header there is no whole-array range to use instead.
        raw.covered = false
        return nothing
    end
    if access.later && !writes
        push!(rw.late_readers, number)
        push!(sites, RangeSite(inst, number, writes, nothing, nothing, READ_FROM_NOW_ON))
        return nothing
    end
    push!(sites, RangeSite(inst, number, writes))
    # A function that is not followed may read what it stored. One that Julia looks up when it runs has a derivative
    # that checks this itself.
    writes || !isa(inst, LLVM.CallInst) || is_blas_call(inst) || dynamic_call_operands(inst) !== nothing ||
        push!(sites, RangeSite(inst, number, writes, nothing, nothing, READ_AFTER_STORES))
    return nothing
end

# Whether the callee of `call` is copied to take the notes.
function takes_notes!(rw::RangeWalk, call::LLVM.CallInst)::Bool
    called = call.called_operand
    (differentiates_body(called) && !(called in rw.active) && !calls_itself(called, rw.recursive)) || return false
    (LLVM.isvararg(called.function_type) || rw.callees >= MAX_NOTED_CALLEES) && return false
    haskey(called.function_attributes, "enzyme_inactive") && return false
    rw.callees += 1
    return true
end

# Make `call` call a copy of its callee that takes the address of the notes as one more parameter.
function pass_notes!(call::LLVM.CallInst, notes::LLVM.Value)::LLVM.Function
    fn = call.called_operand::LLVM.Function
    i64 = LLVM.Int64Type()
    ty = fn.function_type
    copied = LLVM.Function(fn.parent, fn.name * ".noted", LLVM.FunctionType(ty.return_type, LLVM.LLVMType[ty.parameters..., i64]))
    value_map = Dict{LLVM.Value, LLVM.Value}()
    for (old, new) in zip(fn.parameters, copied.parameters)
        value_map[old] = new
        new.name = old.name
    end
    # Both functions stay in the module, so its debug information is copied too.
    LLVM.clone_into!(copied, fn; value_map, changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    copied.linkage = LLVM.Linkage.Internal
    copied.callconv = fn.callconv
    withdraw_shared_callee!(copied, "the notes about stored ranges belong to one call")
    last(copied.parameters).name = "notes"
    n = length(copied.parameters)
    for attr in (
            StringAttribute("enzymejl_parmtype", string(convert(UInt, unsafe_to_pointer(Int)))),
            StringAttribute("enzymejl_parmtype_ref", string(UInt(GPUCompiler.BITS_VALUE))),
            StringAttribute("enzyme_type", "{[-1]:Integer}"), StringAttribute("enzyme_inactive"),
        )
        push!(copied.parameter_attributes[n], attr)
    end
    B = IRBuilder()
    position!(B, LLVM.before(call))
    given = call!(B, copied.function_type, copied, LLVM.Value[call.arguments..., notes], collect(call.operand_bundles))
    given.callconv = call.callconv
    append!(given.function_attributes, collect(call.function_attributes))
    # libEnzyme may run all of a call in the reverse pass, if nothing needs its result before. What it stores and reads
    # would then be noted after the function has looked for lost reads, or not at all (`drop_range_note!`).
    push!(given.function_attributes, StringAttribute("enzyme_split_reverse"))
    append!(given.return_attributes, collect(call.return_attributes))
    for i in 1:length(call.arguments)
        append!(given.argument_attributes[i], collect(call.argument_attributes[i]))
    end
    API.EnzymeCopyMetadata(given, call)
    location = call.debug_location
    location === nothing || (given.debug_location = location)
    forget_memory_effects!(copied.function_attributes)
    forget_memory_effects!(given.function_attributes)
    LLVM.dispose(B)
    LLVM.replace_uses!(call, given)
    name = call.name
    LLVM.erase!(call)
    given.value_type == LLVM.VoidType() || (given.name = name)
    return copied
end

# The notes are written, too.
function forget_memory_effects!(attrs)::Nothing
    for attr in collect(attrs)
        isa(attr, EnumAttribute) && attr.kind in MEMORY_EFFECTS && delete!(attrs, attr)
    end
    return nothing
end
const MEMORY_EFFECTS = (
    :readnone, :readonly, :writeonly, :argmemonly, :inaccessiblememonly, :inaccessiblemem_or_argmemonly, :memory, :speculatable,
)

## What a BLAS routine reaches

# One size of an array that a routine gets: its operand `size`, or `other` if the first letter in its operand `letter`
# is not `is`.
struct BlasSize
    size::Int
    letter::Int
    is::Char
    other::Int
end
BlasSize(size::Int) = BlasSize(size, 0, ' ', size)
transposed(letter::Int, size::Int, other::Int)::BlasSize = BlasSize(size, letter, 'N', other)
on_left(letter::Int, size::Int, other::Int)::BlasSize = BlasSize(size, letter, 'L', other)

# An operand `at` that is a vector of `rows` elements, `step` apart, or with `columns` a matrix whose columns are
# `step` elements apart.
struct BlasArray
    at::Int
    step::Int
    rows::BlasSize
    columns::Union{Nothing, BlasSize}
end
blas_vector(at::Int, step::Int, count::Union{Int, BlasSize})::BlasArray =
    BlasArray(at, step, isa(count, Int) ? BlasSize(count) : count, nothing)
blas_matrix(at::Int, step::Int, rows::Union{Int, BlasSize}, columns::Union{Int, BlasSize})::BlasArray =
    BlasArray(at, step, isa(rows, Int) ? BlasSize(rows) : rows, isa(columns, Int) ? BlasSize(columns) : columns)

# The arrays of the routines that `LinearAlgebra` calls for products and sums, as Fortran takes them.
const BLAS_ARRAYS = Dict{String, Vector{BlasArray}}(
    "dot" => [blas_vector(2, 3, 1), blas_vector(4, 5, 1)],
    "nrm2" => [blas_vector(2, 3, 1)],
    "asum" => [blas_vector(2, 3, 1)],
    "copy" => [blas_vector(2, 3, 1), blas_vector(4, 5, 1)],
    "swap" => [blas_vector(2, 3, 1), blas_vector(4, 5, 1)],
    "scal" => [blas_vector(3, 4, 1)],
    "axpy" => [blas_vector(3, 4, 1), blas_vector(5, 6, 1)],
    "ger" => [blas_vector(4, 5, 1), blas_vector(6, 7, 2), blas_matrix(8, 9, 1, 2)],
    "gemv" => [blas_matrix(5, 6, 2, 3), blas_vector(7, 8, transposed(1, 3, 2)), blas_vector(10, 11, transposed(1, 2, 3))],
    "symv" => [blas_matrix(4, 5, 2, 2), blas_vector(6, 7, 2), blas_vector(9, 10, 2)],
    "trmv" => [blas_matrix(5, 6, 4, 4), blas_vector(7, 8, 4)],
    "trsv" => [blas_matrix(5, 6, 4, 4), blas_vector(7, 8, 4)],
    "gemm" => [
        blas_matrix(7, 8, transposed(1, 3, 5), transposed(1, 5, 3)),
        blas_matrix(9, 10, transposed(2, 5, 4), transposed(2, 4, 5)), blas_matrix(12, 13, 3, 4),
    ],
    "symm" => [blas_matrix(6, 7, on_left(1, 3, 4), on_left(1, 3, 4)), blas_matrix(8, 9, 3, 4), blas_matrix(11, 12, 3, 4)],
    "syrk" => [blas_matrix(6, 7, transposed(2, 3, 4), transposed(2, 4, 3)), blas_matrix(9, 10, 3, 3)],
    "trmm" => [blas_matrix(8, 9, on_left(1, 5, 6), on_left(1, 5, 6)), blas_matrix(10, 11, 5, 6)],
    "trsm" => [blas_matrix(8, 9, on_left(1, 5, 6), on_left(1, 5, 6)), blas_matrix(10, 11, 5, 6)],
)
const BLAS_ELEMENT_BYTES = Dict{Char, Int}('s' => 4, 'd' => 8, 'c' => 8, 'z' => 16)

# The arrays that `call` gives to the BLAS routine it calls, the bytes of an element, and the type of a size. `nothing`
# if it is not in `BLAS_ARRAYS`.
function blas_arrays(call::LLVM.CallInst)::Union{Nothing, Tuple{Vector{BlasArray}, Int, LLVM.LLVMType}}
    is_blas_call(call) || return nothing
    fn = call.called_operand::LLVM.Function
    name = something(enzyme_math_name(fn), fn.name)
    # The functions of C take sizes and letters as they are, and those for matrices one operand more.
    of_c = startswith(name, "cblas_")
    of_c && (name = name[7:end])
    wide = endswith(name, "64_")
    name = rstrip(wide ? name[1:(end - 3)] : name, '_')
    (isempty(name) || !haskey(BLAS_ELEMENT_BYTES, first(name))) && return nothing
    arrays = get(BLAS_ARRAYS, name[2:end], nothing)
    (arrays === nothing || (of_c && any(has_columns, arrays))) && return nothing
    maximum(needed_operands, arrays) <= length(call.arguments) || return nothing
    return arrays, BLAS_ELEMENT_BYTES[first(name)], wide ? LLVM.Int64Type() : LLVM.Int32Type()
end
has_columns(array::BlasArray)::Bool = array.columns !== nothing
needed_operands(array::BlasArray)::Int = max(array.at, array.step)

# The number or letter that the operand `op` of a routine is or points to.
function blas_operand!(B::LLVM.IRBuilder, @nospecialize(op::LLVM.Value), ty::LLVM.LLVMType)::LLVM.Value
    isa(op.value_type, LLVM.PointerType) || return op
    return LLVM.load!(B, ty, LLVM.pointercast!(B, op, LLVM.PointerType(ty, LLVM.addrspace(op.value_type))))
end
function blas_size!(B::LLVM.IRBuilder, call::LLVM.CallInst, size::BlasSize, ty::LLVM.LLVMType)::LLVM.Value
    i8, i64 = LLVM.Int8Type(), LLVM.Int64Type()
    given = LLVM.sext!(B, blas_operand!(B, call.arguments[size.size], ty), i64)
    size.letter == 0 && return given
    letter = blas_operand!(B, call.arguments[size.letter], i8)
    letter.value_type == i8 || (letter = LLVM.trunc!(B, letter, i8))
    # Either case will do.
    letter = LLVM.and!(B, letter, LLVM.ConstantInt(i8, 0xdf))
    other = LLVM.sext!(B, blas_operand!(B, call.arguments[size.other], ty), i64)
    return LLVM.select!(B, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, letter, LLVM.ConstantInt(i8, Int(size.is))), given, other)
end

# How many bytes the routine reaches from the pointer it gets for `array`.
function blas_bytes!(B::LLVM.IRBuilder, call::LLVM.CallInst, array::BlasArray, element::Int, ty::LLVM.LLVMType)::LLVM.Value
    i64 = LLVM.Int64Type()
    none, one = LLVM.ConstantInt(i64, 0), LLVM.ConstantInt(i64, 1)
    rows = blas_size!(B, call, array.rows, ty)
    step = LLVM.sext!(B, blas_operand!(B, call.arguments[array.step], ty), i64)
    # A vector may be walked from its end.
    step = LLVM.select!(B, LLVM.icmp!(B, LLVM.API.LLVMIntSLT, step, none), LLVM.sub!(B, none, step), step)
    columns = array.columns
    count, last_one = columns === nothing ? (rows, one) : (blas_size!(B, call, columns, ty), rows)
    reached = LLVM.add!(B, LLVM.mul!(B, LLVM.sub!(B, count, one), step), last_one)
    empty = LLVM.or!(B, LLVM.icmp!(B, LLVM.API.LLVMIntSLT, rows, one), LLVM.icmp!(B, LLVM.API.LLVMIntSLT, count, one))
    return LLVM.mul!(B, LLVM.select!(B, empty, none, reached), LLVM.ConstantInt(i64, element))
end

# Add what the BLAS routine that `call` calls reads or writes through `name`. `false` if that is not known.
function add_blas_sites!(
        sites::Vector{RangeSite}, call::LLVM.CallInst, name::NamedArray, number::Int, writes::Bool,
    )::Bool
    known = blas_arrays(call)
    known === nothing && return false
    arrays, element, ty = known
    given = Int[array.at for array in arrays]
    reached = false
    for (i, op) in enumerate(call.arguments)
        reaches_array(name, op) || continue
        i in given || return false
        reached = true
    end
    fn = call.called_operand::LLVM.Function
    # An address may also come as an integer.
    reached || return false
    B = IRBuilder()
    position!(B, LLVM.before(call))
    for array in arrays
        op = call.arguments[array.at]
        output = !is_readonly_parameter(call, fn, array.at)
        (reaches_array(name, op) && (output || !writes)) || continue
        bytes = blas_bytes!(B, call, array, element, ty)
        push!(sites, RangeSite(call, number, writes, op, bytes))
        (writes || output) && continue
        # Where an input overlaps an output, the routine may read what it stored. One for vectors does not if they
        # are the same.
        same = nothing
        if !any(has_columns, arrays)
            for other in arrays
                is_readonly_parameter(call, fn, other.at) && continue
                equal = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, op, call.arguments[other.at])
                same = same === nothing ? equal : LLVM.or!(B, same, equal)
            end
        end
        same === nothing || (bytes = LLVM.select!(B, same, LLVM.ConstantInt(LLVM.Int64Type(), 0), bytes))
        push!(sites, RangeSite(call, number, writes, op, bytes, READ_AFTER_STORES))
    end
    LLVM.dispose(B)
    return true
end

## Where the notes are made

# Whether a loop can only be left where one of `loops`, it and those in it, ends, or for an error.
function leaves_at_latches(blocks::Set{LLVM.BasicBlock}, loops::Vector{CountedLoop}, dead::Set{LLVM.BasicBlock})::Bool
    for bb in blocks, next in bb.terminator.successors
        next in blocks || next in dead || any(Base.Fix2(is_latch, bb), loops) || return false
    end
    return true
end
is_latch(loop::CountedLoop, bb::LLVM.BasicBlock)::Bool = loop.latch == bb

is_header(loop::CountedLoop, bb::LLVM.BasicBlock)::Bool = loop.header == bb

# Put the calls for `sites` into `fn`, for a loop before it if that says the same. `calls` are the blocks with calls of
# functions that make notes themselves.
function place_notes!(
        rw::RangeWalk, fn::LLVM.Function, notes::LLVM.Value, sites::Vector{RangeSite}, calls::Vector{LLVM.BasicBlock},
    )::Nothing
    isempty(sites) && return nothing
    loops, reducible = counted_loops(fn)
    # Where the note for each site goes.
    given = LLVM.Value[notes for _ in sites]
    left = trues(length(sites))
    if reducible && allunique(LLVM.BasicBlock[l.header for l in loops])
        dead = guaranteed_unreachable(fn)
        # Outer loops come first.
        for loop in loops
            # An outer loop has placed the notes of all sites in it or of none.
            inside = Int[i for (i, site) in enumerate(sites) if left[i] && site.inst.parent in loop.blocks]
            (isempty(inside) || any(in(loop.blocks), calls)) && continue
            before = loop_preheader(loop.header, loop.blocks)
            before === nothing && continue
            nested = CountedLoop[inner for inner in loops if inner.header in loop.blocks]
            leaves_at_latches(loop.blocks, nested, dead) || continue
            scope = LoopBounds(loop.blocks, nested, nothing)
            each = note_loop!(rw, notes, sites[inside], scope, before)
            each === nothing && continue
            for i in inside
                given[i], left[i] = each, false
            end
        end
    end
    B = IRBuilder()
    for when in (READ_BEFORE_STORES, READ_AFTER_STORES, READ_FROM_NOW_ON), (site, to) in zip(sites, given)
        (site.when == when && !isa(to, LLVM.ConstantInt)) || continue
        position_at!(B, site.inst)
        ptr, bytes = site.ptr, site.bytes
        place = ptr === nothing ? whole_array(rw, site) :
            LLVM.Value[ptr, LLVM.ConstantInt(LLVM.Int64Type(), 0), bytes::LLVM.Value]
        note_access!(rw, B, to, site, place, store_number!(rw, site))
    end
    LLVM.dispose(B)
    return nothing
end

# Before `inst`, or where instructions can stand after it if it is a phi.
function position_at!(B::LLVM.IRBuilder, inst::LLVM.Instruction)::Nothing
    while isa(inst, LLVM.PHIInst)
        inst = LLVM.next(inst)::LLVM.Instruction
    end
    position!(B, LLVM.before(inst))
    return nothing
end

const PlaceBounds = Tuple{LLVM.Value, LLVM.Value, LLVM.Value}

"""
    note_loop!(rw, notes, sites, scope, before)::Union{Nothing, LLVM.Value}

Note what `sites`, all accesses of a loop, reach in all of its steps, at the end of `before`. `nothing` if that is not
known there. One note for all steps does not tell whether a step reads what an earlier one stored. So nothing is noted
there if the loop reads and stores in one range, and the result is what each access notes then: the address of the
notes in that case, or 0.
"""
function note_loop!(
        rw::RangeWalk, notes::LLVM.Value, sites::Vector{RangeSite}, scope::LoopBounds, before::LLVM.BasicBlock,
    )::Union{Nothing, LLVM.Value}
    for site in sites
        ptr, bytes = site.ptr, site.bytes
        (ptr === nothing || bytes === nothing) && return nothing
        pointer_bounds(scope, ptr, bytes) === nothing && return nothing
    end
    compared = Tuple{Int, Int, Int}[]
    for (k, (reader, writer)) in enumerate(rw.layout.pairs), (i, r) in enumerate(sites), (j, w) in enumerate(sites)
        r.writes || !w.writes || r.number != reader || w.number != writer || push!(compared, (k, i, j))
    end
    length(compared) > MAX_LOOP_COMPARISONS && return nothing
    i64 = LLVM.Int64Type()
    B = IRBuilder()
    position!(B, LLVM.before(before.terminator))
    scope = LoopBounds(scope.blocks, scope.loops, B)
    places = PlaceBounds[pointer_bounds(scope, site.ptr, site.bytes)::PlaceBounds for site in sites]
    each = LLVM.ConstantInt(i64, 0)::LLVM.Value
    at_once = notes
    if !isempty(compared)
        meet = nothing
        for (k, i, j) in compared
            pair = LLVM.ConstantInt(i64, pair_word(rw.layout, k))
            found = range_call!(rw, B, RANGES_MEET, LLVM.Value[notes, pair, places[i]..., places[j]...])
            meet = meet === nothing ? found : LLVM.or!(B, meet, found)
        end
        meet = LLVM.icmp!(B, LLVM.API.LLVMIntNE, meet::LLVM.Value, each)
        at_once = LLVM.select!(B, meet, each, notes)
        each = LLVM.select!(B, meet, notes, each)
    end
    for (site, place) in zip(sites, places)
        note_access!(rw, B, at_once, site, LLVM.Value[place...], store_number!(rw, site))
    end
    LLVM.dispose(B)
    return each
end

"""
    add_range_notes!(mod, fn, constants, shadoweds, given, builder, raw)

Make `fn` note the bytes read and stored for the pairs in `late_pairs`. For `raw`, compare
loads through pointers with stores through any differentiated array. A pointer can
already point into an array, so it has no extent to compare at entry. `builder` is right
after the call that asks for the check of the arguments (`mark_overwritten_reads!`).
"""
function add_range_notes!(
        mod::LLVM.Module, fn::LLVM.Function, constants::Vector{ArgumentArray}, shadoweds::Vector{ArgumentArray},
        given::Vector{Bool}, builder::LLVM.IRBuilder, raw::Union{Nothing, RawPointerReads},
    )::Nothing
    separate = is_for_separate_arrays(mod)
    separate && raw === nothing && return nothing
    # What the notes do cannot be differentiated. So a derivative that is differentiated again compares whole arrays
    # (`takes_range_notes`).
    haskey(LLVM.flags(mod), "enzyme_no_tape_arena") && return nothing
    constants, shadoweds = filter(!is_behind_object, constants), filter(!is_behind_object, shadoweds)
    derived = DerivedValues(fn, given)
    pairs = LatePair[]
    if !separate
        append!(pairs, late_pairs(fn, constants, shadoweds, nothing))
        append!(pairs, late_pairs(fn, shadoweds, constants, derived))
        filter!(is_noted_pair, pairs)
        length(pairs) > MAX_NOTED_PAIRS && empty!(pairs)
    end
    isempty(pairs) && raw === nothing && return nothing
    i64 = LLVM.Int64Type()
    layout = RangeLayout(pairs)
    raw === nothing || push!(layout.pairs, (0, 0))
    haskey(LLVM.flags(mod), RANGE_NOTES_FLAG) || (
        LLVM.flags(mod)[RANGE_NOTES_FLAG, LLVM.API.LLVMModuleFlagBehaviorWarning] = LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    )
    attrs = LLVM.Attribute[
        EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nofree), only_inaccessible_memory(),
        # libEnzyme saves a record passed to a function that might store into the arrays in it. The notes do not.
        StringAttribute("enzyme_inactive"), StringAttribute("enzyme_ReadOnlyOrThrow"),
    ]
    calls = Dict{String, LLVM.Function}()
    for name in (RANGE_NOTES, RANGE_NOTE_CALLS...)
        gives = name == RANGE_NOTES || name == RANGES_MEET
        ty = LLVM.FunctionType(gives ? i64 : LLVM.VoidType(), LLVM.LLVMType[i64]; vararg = true)
        calls[name], _ = get_function!(mod, name, ty, attrs)
        gives && push!(calls[name].return_attributes, StringAttribute("enzyme_type", "{[-1]:Integer}"))
    end
    # The reverse pass gets no notes. Doing the call again gives it 0 (`drop_range_note!`), so the tape holds no address.
    push!(calls[RANGE_NOTES].function_attributes, StringAttribute("enzyme_shouldrecompute"))
    catches = may_catch_errors(fn)
    escapes = any(escape_counts, layout.writers) || (raw !== nothing && raw.escapes)
    walk = ArrayWalk(true, catches; escapes)
    rw = RangeWalk(layout, walk, ArrayWalk(true, catches; escapes = false), calls, Set{LLVM.Function}(), Set{Int}(), Dict{LLVM.Function, Bool}(), 0, 0)
    notes = range_call!(rw, builder, RANGE_NOTES, LLVM.Value[LLVM.ConstantInt(i64, 0); layout_operands(layout)])
    writers = map(ArrayRoots, layout.writers)
    raw === nothing || push!(writers, raw.writers)
    note_stored_ranges!(rw, fn, notes, map(ArrayRoots, layout.readers), writers, derived; raw)
    if raw !== nothing && raw.covered
        for load in raw.loads
            load.metadata[NOTED_RAW_READ] = LLVM.MDNode(LLVM.Metadata[])
        end
    end
    B = IRBuilder()
    for bb in fn.blocks
        isa(bb.terminator, LLVM.RetInst) || continue
        position!(B, LLVM.before(bb.terminator))
        for number in sort!(collect(rw.late_readers))
            site = RangeSite(bb.terminator, number, false)
            note_access!(rw, B, notes, site, [whole_array(rw, site); LLVM.ConstantInt(i64, 1)])
        end
        range_call!(
            rw, B, RAISE_LOST_READS,
            LLVM.Value[notes, LLVM.ConstantInt(i64, pair_word(layout, 1)), LLVM.ConstantInt(i64, length(layout.pairs))],
        )
    end
    LLVM.dispose(B)
    return nothing
end

## In the derivative

# Module flag of a derivative that notes which elements are stored and read. One that imports its code to differentiate
# it again gets it compiled without them (`uses_tape_arena`).
const RANGE_NOTES_FLAG = "enzyme_range_notes"
takes_range_notes(mod::LLVM.Module)::Bool = haskey(LLVM.flags(mod), RANGE_NOTES_FLAG)

# Whether the derivative is the one for arguments that share no memory.
is_for_separate_arrays(mod::LLVM.Module)::Bool = haskey(LLVM.flags(mod), "enzyme_const_args_disjoint")

# Module flag of such a derivative that would lose some of the derivative if an array shared memory with another.
# `autodiff` looks at the arguments of each call then (`_link`).
const SEPARATE_ARRAYS_FLAG = "enzyme_separate_arrays"

# Remove from `pairs` those that need no comparison because `autodiff` runs this derivative only for arrays that share
# no memory.
function relies_on_separate_arrays!(mod::LLVM.Module, pairs::Vector{LatePair})::Nothing
    (is_for_separate_arrays(mod) && any(is_noted_pair, pairs)) || return nothing
    filter!(!is_noted_pair, pairs)
    haskey(LLVM.flags(mod), SEPARATE_ARRAYS_FLAG) || (
        LLVM.flags(mod)[SEPARATE_ARRAYS_FLAG, LLVM.API.LLVMModuleFlagBehaviorWarning] = LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    )
    return nothing
end

# Remove from `pairs` those that notes are about, and start these notes: each pair shares memory or not, and where the
# arrays lie. `check` is the call that asks for the check of the arguments.
function start_range_notes!(
        B::LLVM.IRBuilder, gutils::GradientUtils, check::LLVM.CallInst, pairs::Vector{LatePair}, text::OverwriteText,
    )::Nothing
    call = LLVM.next(check)
    (isa(call, LLVM.CallInst) && called_function_name(call) == RANGE_NOTES) || return nothing
    places = noted_places(call)
    i64 = LLVM.Int64Type()
    fn = check.parent.parent
    arrays = convert(Int, call.arguments[2]::LLVM.ConstantInt) + convert(Int, call.arguments[3]::LLVM.ConstantInt)
    writers = convert(Int, call.arguments[3]::LLVM.ConstantInt)
    raw = last(places) == RAW_POINTER_PAIR
    count = 2 * arrays + 3 * length(places) + 2 * RANGES_PER_WRITER * (writers + raw)
    ty = LLVM.ArrayType(i64, count)
    values = Pair{Int, LLVM.Value}[]
    enabled = nothing
    if raw
        at = 2 * arrays + 3 * (length(places) - 1)
        message = globalstring_ptr!(
            B, OVERWRITTEN_READ_HEADLINE * "\n\nA raw pointer without a shadow reads a value stored through a differentiated argument. " *
                "Use the same shadow for both references to the data.", "enz_exception",
        )
        push!(values, at => LLVM.ConstantInt(i64, 1), at + 2 => LLVM.ptrtoint!(B, message, i64))
        enabled = LLVM.ConstantInt(true)
    end
    left = LatePair[]
    for pair in pairs
        k = is_noted_pair(pair) ? findfirst(==(place_pair(pair)), places) : nothing
        if k === nothing
            push!(left, pair)
            continue
        end
        reader, writer, found = pair
        given_a, given_b = given_argument(gutils, fn, reader), given_argument(gutils, fn, writer)
        a = argument_array!(B, given_a, reader, fn.parent.datalayout)
        b = argument_array!(B, given_b, writer, fn.parent.datalayout)
        overlap = views_overlap!(B, gutils, arrays_overlap!(B, a, reader, b, writer, LATE_READ), given_a, reader, given_b, writer)
        message = globalstring_ptr!(B, overwritten_read_message(found, pair_origin(pair), false, text), "enz_exception")
        shares = LLVM.zext!(B, overlap, i64)
        at = 2 * arrays + 3 * (k - 1)
        numbers = Int[convert(Int, call.arguments[3 + 2 * arrays + 2 * (k - 1) + side]::LLVM.ConstantInt) for side in 1:2]
        numbers[2] += arrays - writers
        push!(values, at => shares, at + 2 => LLVM.ptrtoint!(B, message, i64))
        for (number, val, array) in ((numbers[1], a, reader), (numbers[2], b, writer))
            start, stop, _ = array_extent!(B, val, array)
            push!(values, 2 * (number - 1) => start, 2 * (number - 1) + 1 => stop)
        end
        enabled = enabled === nothing ? overlap : LLVM.or!(B, enabled, overlap)
    end
    enabled === nothing && return nothing
    append!(empty!(pairs), left)
    words = entry_alloca!(B, ty)
    address = LLVM.select!(B, enabled, LLVM.ptrtoint!(B, words, i64), LLVM.ConstantInt(i64, 0))
    clear, fty = get_function!(
        B.insert_block.parent.parent, CLEAR_RANGE_NOTES, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[i64, i64]),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nofree), StringAttribute("enzyme_inactive")],
    )
    call!(B, fty, clear, LLVM.Value[address, LLVM.ConstantInt(i64, sizeof(Int) * count)])
    for (word, val) in values
        LLVM.store!(B, val, inbounds_gep!(B, ty, words, LLVM.Value[LLVM.ConstantInt(i64, 0), LLVM.ConstantInt(i64, word)]))
    end
    (new_from_original(gutils, call)::LLVM.CallInst).arguments[1] = address
    return nothing
end

# What `orig`, one of `RANGE_NOTE_CALLS`, asks for in the derivative.
function keep_range_note!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    i64 = LLVM.Int64Type()
    name = called_function_name(orig)
    if name == NOTE_STORED_RANGE
        id = convert(Int, orig.arguments[3]::LLVM.ConstantInt)
        id == STORE_HAS_DERIVATIVE && return nothing
        id == 0 || is_noted_active(gutils, orig.parent.parent, id) || return nothing
        (new_from_original(gutils, orig)::LLVM.CallInst).arguments[3] = LLVM.ConstantInt(i64, STORE_HAS_DERIVATIVE)
    elseif name == NOTE_READ_RANGE && haskey(orig.metadata, NOTED_RAW_READ)
        # A pointer with its own shadow already carries the derivative. With runtime
        # activity the pointer can be chosen between a Const and a Duplicated.
        ptr = orig.arguments[4]
        if !is_constant_value(gutils, ptr)
            call = new_from_original(gutils, orig)::LLVM.CallInst
            zero = LLVM.ConstantInt(i64, 0)
            call.arguments[1] = get_runtime_activity(gutils) ? LLVM.select!(B, lacks_shadow!(B, gutils, ptr), call.arguments[1], zero) : zero
        end
    elseif name == RAISE_LOST_READS
        note_moved_arrays!(B, gutils, orig)
        given = LLVM.Value[new_from_original(gutils, orig.arguments[1]), orig.arguments[2], orig.arguments[3]]
        find, fty = get_function!(
            B.insert_block.parent.parent, FIND_LOST_READ, LLVM.FunctionType(i64, LLVM.LLVMType[i64, i64, i64]),
            LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nofree), StringAttribute("enzyme_inactive")],
        )
        message = call!(B, fty, find, given)
        lost = LLVM.icmp!(B, LLVM.API.LLVMIntNE, message, LLVM.ConstantInt(i64, 0))
        raise_overwritten_read!(B, orig, LLVM.inttoptr!(B, message, LLVM.PointerType(LLVM.Int8Type())), lost)
    end
    return nothing
end

# Where the arrays lie at the end of the function. If one has moved or changed its size since the start, what was noted
# about it says nothing. `orig` is the call of `RAISE_LOST_READS`.
function note_moved_arrays!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    fn = orig.parent.parent
    may_resize_arrays(fn) || return nothing
    i64 = LLVM.Int64Type()
    call = orig.arguments[1]::LLVM.CallInst
    readers, writers = convert(Int, call.arguments[2]::LLVM.ConstantInt), convert(Int, call.arguments[3]::LLVM.ConstantInt)
    note, fty = get_function!(
        B.insert_block.parent.parent, NOTE_MOVED_ARRAY, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[i64, i64, i64, i64, i64]),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nofree), StringAttribute("enzyme_inactive")],
    )
    first_pair = 3 + 2 * (readers + writers)
    for number in 1:(readers + writers)
        writes = number > readers
        position = convert(Int, call.arguments[2 * number + 2]::LLVM.ConstantInt)
        at = convert(Int, call.arguments[2 * number + 3]::LLVM.ConstantInt)
        # Only a vector can change its size, but an object may hold another array now.
        array = only(a for a in argument_arrays(fn, position, FROM_CONST) if a.at == at)
        val = argument_array!(B, given_argument(gutils, fn, array), array, fn.parent.datalayout)
        start, stop, _ = array_extent!(B, val, array)
        for k in 1:((length(call.arguments) - first_pair) ÷ 2)
            side = convert(Int, call.arguments[first_pair + 2 * (k - 1) + (writes ? 2 : 1)]::LLVM.ConstantInt)
            side == (writes ? number - readers : number) || continue
            pair = 2 * (readers + writers) + 3 * (k - 1)
            args = LLVM.Value[
                new_from_original(gutils, call), LLVM.ConstantInt(i64, pair), LLVM.ConstantInt(i64, 2 * (number - 1)), start, stop,
            ]
            call!(B, fty, note, args)
        end
    end
    return nothing
end

# The reverse pass of a split derivative runs after the notes are gone.
function drop_range_note!(gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    get_mode(gutils) == API.DEM_ReverseModeGradient || return nothing
    (new_from_original(gutils, orig)::LLVM.CallInst).arguments[1] = LLVM.ConstantInt(LLVM.Int64Type(), 0)
    return nothing
end

## What the derivative runs

"""
    note_stored_range(ranges, start, stop)

Add the bytes from address `start` to before `stop` to `ranges`, `RANGES_PER_WRITER` pairs of such addresses, or zeros
for those that are not used yet. If all are used, the nearest one grows, so together they may hold more than was stored,
never less.
"""
function note_stored_range(ranges::Ptr{UInt}, start::UInt, stop::UInt)::Nothing
    start < stop || return nothing
    nearest, gap = 0, typemax(UInt)
    for k in 1:RANGES_PER_WRITER
        low, high = unsafe_load(ranges, 2k - 1), unsafe_load(ranges, 2k)
        if high == 0
            # Not used yet, like all after it.
            unsafe_store!(ranges, start, 2k - 1)
            unsafe_store!(ranges, stop, 2k)
            return nothing
        end
        between = start > high ? start - high : low > stop ? low - stop : UInt(0)
        if between < gap
            nearest, gap = k, between
            between == 0 && break
        end
    end
    unsafe_store!(ranges, min(start, unsafe_load(ranges, 2nearest - 1)), 2nearest - 1)
    unsafe_store!(ranges, max(stop, unsafe_load(ranges, 2nearest)), 2nearest)
    return nothing
end

# Mark `pair` as lost if its arrays share memory and the bytes from `start` to before `stop` are in `ranges`.
function note_read_range(pair::Ptr{UInt}, ranges::Ptr{UInt}, start::UInt, stop::UInt)::Nothing
    (unsafe_load(pair) == 0 || start >= stop) && return nothing
    for k in 1:RANGES_PER_WRITER
        low, high = unsafe_load(ranges, 2k - 1), unsafe_load(ranges, 2k)
        high == 0 && return nothing
        if start < high && low < stop
            unsafe_store!(pair, READ_LOST, 2)
            return nothing
        end
    end
    return nothing
end

# Mark `pair` as lost if its arrays share memory and one of them, which was at `before`, now is from `start` to `stop`.
function note_moved_array(pair::Ptr{UInt}, before::Ptr{UInt}, start::UInt, stop::UInt)::Nothing
    unsafe_load(pair) == 0 && return nothing
    unsafe_load(before) == start && unsafe_load(before, 2) == stop || unsafe_store!(pair, READ_LOST, 2)
    return nothing
end

# Mark `pair` as one whose array the function may read at any time from now on.
function note_late_reads(pair::Ptr{UInt})::Nothing
    unsafe_load(pair, 2) == READ_LOST || unsafe_store!(pair, READ_LATER, 2)
    return nothing
end

# The address of the message about the first of `count` pairs of which a read was lost, or 0.
function find_lost_read(pairs::Ptr{UInt}, count::Int)::UInt
    for k in 1:count
        unsafe_load(pairs, 3k - 1) == READ_LOST && return unsafe_load(pairs, 3k)
    end
    return UInt(0)
end

# The address `ptr` as an integer. Julia does not allow a pointer to the data of an array to be converted.
function address_word!(B::LLVM.IRBuilder, @nospecialize(ptr::LLVM.Value))::LLVM.Value
    i64 = LLVM.Int64Type()
    isa(ptr.value_type, LLVM.PointerType) || return ptr
    LLVM.addrspace(ptr.value_type) == 0 && return LLVM.ptrtoint!(B, ptr, i64)
    # The slot is one for an integer: Julia's garbage collector takes what is in one for such a pointer for an object.
    slot = entry_alloca!(B, i64)
    LLVM.store!(B, ptr, LLVM.pointercast!(B, slot, LLVM.PointerType(ptr.value_type)))
    return LLVM.load!(B, i64, slot)
end

# A pointer to word `at` of the notes at the address `notes`.
function note_word!(B::LLVM.IRBuilder, notes::LLVM.Value, @nospecialize(at::LLVM.Value))::LLVM.Value
    i64 = LLVM.Int64Type()
    return LLVM.gep!(B, i64, LLVM.inttoptr!(B, notes, LLVM.PointerType(i64)), LLVM.Value[at])
end

# The first address and the end of what the operands of a note say from `at` on.
function range_words!(B::LLVM.IRBuilder, notes::LLVM.Value, args::Vector{LLVM.Value}, at::Int)::Tuple{LLVM.Value, LLVM.Value}
    i64 = LLVM.Int64Type()
    if length(args) == at
        return LLVM.load!(B, i64, note_word!(B, notes, args[at])),
            LLVM.load!(B, i64, note_word!(B, notes, LLVM.const_add(args[at], LLVM.ConstantInt(i64, 1))))
    end
    address = address_word!(B, args[at])
    return LLVM.add!(B, address, args[at + 1]), LLVM.add!(B, address, args[at + 2])
end

function call_note_function!(
        B::LLVM.IRBuilder, mode::API.CDerivativeMode, @nospecialize(f), @nospecialize(tt::Type), args::Vector{LLVM.Value},
    )::LLVM.Value
    callee = nested_codegen!(mode, B.insert_block.parent.parent, f, tt)
    return call_with_addresses!(B, callee, args)
end

# Write what `call` stands for, where the notes are.
function write_range_note!(B::LLVM.IRBuilder, mode::API.CDerivativeMode, call::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    i64 = LLVM.Int64Type()
    args = collect(LLVM.Value, call.arguments)
    notes, name = args[1], called_function_name(call)
    if name == FIND_LOST_READ
        return call_note_function!(B, mode, find_lost_read, Tuple{Ptr{UInt}, Int}, LLVM.Value[note_word!(B, notes, args[2]), args[3]])
    elseif name == RANGES_MEET
        start_a, stop_a = range_words!(B, notes, args[1:5], 3)
        start_b, stop_b = range_words!(B, notes, args, 6)
        meet = LLVM.and!(
            B, LLVM.icmp!(B, LLVM.API.LLVMIntULT, start_a, stop_b), LLVM.icmp!(B, LLVM.API.LLVMIntULT, start_b, stop_a),
        )
        return LLVM.select!(B, meet, LLVM.load!(B, i64, note_word!(B, notes, args[2])), LLVM.ConstantInt(i64, 0))
    end
    if name == CLEAR_RANGE_NOTES
        words = LLVM.inttoptr!(B, notes, LLVM.PointerType(LLVM.Int8Type()))
        LLVM.memset!(B, words, LLVM.ConstantInt(LLVM.Int8Type(), 0), args[2], sizeof(Int))
        return nothing
    elseif name == NOTE_MOVED_ARRAY
        call_note_function!(
            B, mode, note_moved_array, Tuple{Ptr{UInt}, Ptr{UInt}, UInt, UInt},
            LLVM.Value[note_word!(B, notes, args[2]), note_word!(B, notes, args[3]), args[4], args[5]],
        )
        return nothing
    end
    if name == NOTE_LATE_READS
        call_note_function!(B, mode, note_late_reads, Tuple{Ptr{UInt}}, LLVM.Value[note_word!(B, notes, args[2])])
        return nothing
    end
    # Whether the array only counts if it may be read from some time on.
    if_late = name == NOTE_READ_RANGE && length(args) == 5
    if_late && pop!(args)
    start, stop = range_words!(B, notes, args, 4)
    if if_late
        state = LLVM.load!(B, i64, note_word!(B, notes, LLVM.const_add(args[2], LLVM.ConstantInt(i64, 1))))
        start = LLVM.select!(B, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, state, LLVM.ConstantInt(i64, Int(READ_LATER))), start, stop)
    end
    if name == NOTE_STORED_RANGE
        call_note_function!(
            B, mode, note_stored_range, Tuple{Ptr{UInt}, UInt, UInt}, LLVM.Value[note_word!(B, notes, args[2]), start, stop],
        )
    else
        call_note_function!(
            B, mode, note_read_range, Tuple{Ptr{UInt}, Ptr{UInt}, UInt, UInt},
            LLVM.Value[note_word!(B, notes, args[2]), note_word!(B, notes, args[3]), start, stop],
        )
    end
    return nothing
end

# What a loop may note. `RAISE_LOST_READS` comes at the end of a function.
const LOOP_NOTE_CALLS = (NOTE_STORED_RANGE, NOTE_READ_RANGE, NOTE_LATE_READS, RANGES_MEET)

# Whether `call`, one of `RANGE_NOTE_CALLS`, does nothing. A function that is not differentiated stores nothing with a
# derivative.
function is_without_effect(call::LLVM.CallInst)::Bool
    notes = call.arguments[1]
    (isa(notes, LLVM.ConstantInt) || isa(notes, LLVM.UndefValue)) && return true
    name = called_function_name(call)
    return name == RAISE_LOST_READS ||
        (name == NOTE_STORED_RANGE && convert(Int, call.arguments[3]::LLVM.ConstantInt) != STORE_HAS_DERIVATIVE)
end

# Where the address that `call` gets comes from: the parameter of its function, or the call that gives it. The address
# may be replaced by 0 on the way (`note_loop!`).
function notes_source(call::LLVM.CallInst)::Union{Nothing, LLVM.Argument, LLVM.CallInst}
    notes = call.arguments[1]
    while isa(notes, LLVM.SelectInst)
        notes = isa(notes.operands[2], LLVM.ConstantInt) ? notes.operands[3] : notes.operands[2]
    end
    isa(notes, LLVM.Argument) && return notes
    return isa(notes, LLVM.CallInst) && called_function_name(notes) == RANGE_NOTES ? notes : nothing
end

"""
    split_noted_functions!(mod)

Move the notes of each function in `mod` with a loop to a copy of it, which it calls if there is something to note. Then
it runs as fast as without them if not: a test in each step of a loop would keep the loop from using vector instructions,
and one before it can make LLVM allocate the memory for saved values in two places.
"""
function split_noted_functions!(mod::LLVM.Module)::Nothing
    sources = LLVM.Value[]
    for name in LOOP_NOTE_CALLS
        haskey(mod.functions, name) || continue
        for u in mod.functions[name].uses
            call = u.user::LLVM.CallInst
            is_without_effect(call) && continue
            source = notes_source(call)
            source === nothing || source in sources || push!(sources, source)
        end
    end
    for source in sources
        fn = isa(source, LLVM.Argument) ? source.parent : source.parent.parent
        loops, reducible = counted_loops(fn)
        (reducible && isempty(loops)) || split_noted_function!(fn, source)
    end
    return nothing
end

function split_noted_function!(fn::LLVM.Function, @nospecialize(source::LLVM.Value))::Nothing
    i64 = LLVM.Int64Type()
    none = LLVM.ConstantInt(i64, 0)
    if isa(source, LLVM.CallInst)
        address = source.arguments[1]
        # The address of the notes if arrays share memory, else 0 (`start_range_notes!`).
        isa(address, LLVM.SelectInst) || return nothing
        first_after = source
    else
        first_after = first(fn.entry.instructions)
        while isa(first_after, LLVM.AllocaInst)
            first_after = LLVM.next(first_after)
        end
    end
    may_run_twice(first_after) || return nothing
    # Both functions stay in the module, so its debug information is copied too.
    copied = LLVM.clone(fn; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    copied.name = fn.name * "_noted"
    copied.linkage = LLVM.Linkage.Internal
    withdraw_shared_callee!(copied, "the notes about stored ranges belong to one call")
    for kind in (:alwaysinline, :inlinehint)
        haskey(copied.function_attributes, kind) && delete!(copied.function_attributes, kind)
    end
    append!(copied.function_attributes, LLVM.Attribute[EnumAttribute(:noinline), EnumAttribute(:cold), EnumAttribute(:optsize)])

    before = first_after.parent
    before == fn.entry && move_slots_before!(first_after)
    rest = LLVM.split_block!(first_after, "unnoted")
    noted = LLVM.BasicBlock(fn, "noted")
    LLVM.erase!(before.terminator)
    B = IRBuilder()
    position!(B, LLVM.at_end(noted))
    # A call from a function with debug information to another one with it needs a place in the source.
    subprogram = fn.subprogram
    subprogram === nothing || (B.debug_location = DILocation(0, 0, subprogram))
    call = call!(B, copied.function_type, copied, collect(LLVM.Value, fn.parameters))
    call.callconv = copied.callconv
    append!(call.return_attributes, collect(copied.return_attributes))
    for i in 1:length(fn.parameters)
        append!(call.argument_attributes[i], collect(copied.parameter_attributes[i]))
    end
    call.value_type == LLVM.VoidType() ? LLVM.ret!(B) : LLVM.ret!(B, call)
    position!(B, LLVM.at_end(before))
    if isa(source, LLVM.CallInst)
        address = source.arguments[1]::LLVM.SelectInst
        LLVM.br!(B, address.operands[1], noted, rest)
        LLVM.replace_uses!(address, none)
    else
        LLVM.replace_uses!(source, none)
        call.arguments[source_number(fn, source)] = source
        LLVM.br!(B, LLVM.icmp!(B, LLVM.API.LLVMIntNE, source, none), noted, rest)
    end
    LLVM.dispose(B)
    return nothing
end

source_number(fn::LLVM.Function, source::LLVM.Argument)::Int = findfirst(==(source), collect(LLVM.Value, fn.parameters))::Int

# Whether what the function runs before `inst` may run once more: it writes to the stack at most.
function may_run_twice(inst::LLVM.Instruction)::Bool
    todo = LLVM.BasicBlock[inst.parent]
    seen = Set{LLVM.BasicBlock}(todo)
    while !isempty(todo)
        bb = pop!(todo)
        for other in bb.instructions
            other == inst && break
            writes_stack_only(other) || return false
        end
        for before in LLVM.predecessors(bb)
            before == inst.parent && return false
            before in seen && continue
            push!(seen, before)
            push!(todo, before)
        end
    end
    return true
end

function writes_stack_only(inst::LLVM.Instruction)::Bool
    LLVM.may_have_side_effects(inst) || return true
    if isa(inst, LLVM.StoreInst)
        return isa(first(get_base_and_offset(inst.operands[2])), LLVM.AllocaInst)
    end
    isa(inst, LLVM.CallInst) || return false
    callee = inst.called_operand
    isa(callee, LLVM.Function) && haskey(callee.function_attributes, COMPARES_VIEWS) && return true
    name = called_function_name(inst)
    startswith(name, "llvm.memset.") && return isa(first(get_base_and_offset(inst.arguments[1])), LLVM.AllocaInst)
    # The two checks have done their work where the derivative was made. `unmark_constant_storage!` removes them next.
    name in (CLEAR_RANGE_NOTES, OVERWRITTEN_READ_CHECK, CONSTANT_STORAGE_CHECK, "llvm.assume") && return true
    return startswith(name, "llvm.lifetime.") || startswith(name, "llvm.dbg.")
end

# Move the stack slots of fixed size after `inst` in the first block of the function to before it: anywhere else, a slot
# is taken from the stack each time.
function move_slots_before!(inst::LLVM.Instruction)::Nothing
    B = IRBuilder()
    position!(B, LLVM.before(inst))
    slot = LLVM.next(inst)
    while slot !== nothing
        after = LLVM.next(slot)
        if isa(slot, LLVM.AllocaInst) && isa(slot.operands[1], LLVM.ConstantInt)
            LLVM.API.LLVMInstructionRemoveFromParent(slot)
            LLVM.API.LLVMInsertIntoBuilder(B, slot)
        end
        slot = after
    end
    LLVM.dispose(B)
    return nothing
end

"""
    place_range_notes!(mod, mode)

Replace the calls of `add_range_notes!` by what they stand for, which runs only where the address of the notes is not 0.
A function that is not differentiated stores nothing with a derivative.
"""
function place_range_notes!(mod::LLVM.Module, mode::API.CDerivativeMode)::Nothing
    split_noted_functions!(mod)
    if haskey(mod.functions, RANGE_NOTES)
        for u in collect(mod.functions[RANGE_NOTES].uses)
            call = u.user::LLVM.CallInst
            LLVM.replace_uses!(call, call.arguments[1])
            LLVM.erase!(call)
        end
        LLVM.erase!(mod.functions[RANGE_NOTES])
    end
    # First, what decides whether a loop notes each step.
    if haskey(mod.functions, RANGES_MEET)
        unnoted = LLVM.Function[]
        for u in collect(mod.functions[RANGES_MEET].uses)
            call = u.user::LLVM.CallInst
            is_without_effect(call) || continue
            push!(unnoted, call.parent.parent)
            place_range_note!(mode, call)
        end
        for fn in unique!(unnoted)
            run!(InstSimplifyPass(), fn)
        end
    end
    for name in (RANGE_NOTE_CALLS..., CLEAR_RANGE_NOTES, NOTE_MOVED_ARRAY, FIND_LOST_READ)
        haskey(mod.functions, name) || continue
        for u in collect(mod.functions[name].uses)
            place_range_note!(mode, u.user::LLVM.CallInst)
        end
        LLVM.erase!(mod.functions[name])
    end
    return nothing
end

function place_range_note!(mode::API.CDerivativeMode, call::LLVM.CallInst)::Nothing
    i64 = LLVM.Int64Type()
    none = LLVM.ConstantInt(i64, 0)
    name = called_function_name(call)
    notes = call.arguments[1]
    if is_without_effect(call)
        call.value_type == i64 && LLVM.replace_uses!(call, none)
        LLVM.erase!(call)
        return nothing
    end
    before = call.parent
    rest = LLVM.split_block!(call, "noted.end")
    noted = LLVM.BasicBlock(before.parent, "noted")
    LLVM.erase!(before.terminator)
    location = call.debug_location
    B = IRBuilder()
    position!(B, LLVM.at_end(before))
    location === nothing || (B.debug_location = location)
    LLVM.br!(B, LLVM.icmp!(B, LLVM.API.LLVMIntNE, notes, none), noted, rest)
    position!(B, LLVM.at_end(noted))
    found = write_range_note!(B, mode, call)
    LLVM.br!(B, rest)
    if found !== nothing
        position!(B, LLVM.before(first(rest.instructions)))
        result = LLVM.phi!(B, i64)
        append!(result.incoming, Tuple{LLVM.Value, LLVM.BasicBlock}[(none, before), (found, noted)])
        LLVM.replace_uses!(call, result)
    end
    LLVM.dispose(B)
    LLVM.erase!(call)
    return nothing
end
