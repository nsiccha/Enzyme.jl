# Julia keeps a value that is a `Float32` or a `Float64` in one place of eight bytes, next to a
# tag that says which of the two it is. LLVM takes that place apart: the bits of a `Float64`
# cross a merge as one integer, as two integer halves, or in a stack slot that another path
# fills with a `Float32`, and they are put together again where the program reads them. Type
# analysis gives each value and each place in memory one type, whatever path led there, so it
# finds the bits to be both and stops.
#
# `split_mixed_float_payloads!` gives such a read a value of its own type. It describes the
# bits it reads as runs of bits of other values, follows the runs through the merges they came
# from, one incoming edge at a time, and leaves out the edges that cannot lead to this read. The
# remaining edges each have to deliver a number of the type that is read; a PHI of that type then
# takes the place of the integers. Nothing changes where one of them does not.
#
# What rules an edge out are the branches the read lies behind. In a running total
# (`t = 0.0f0; for a in x; t += f(a); end`) no branch on the way to the read chose the member: the
# tag is a PHI of the same loop header. A test of the tag says something about the value the tag
# has on each edge, so the facts are carried across each edge together with the bits.

# --- Runs of bits -----------------------------------------------------------------------

const FLOAT_BITS_UNDEF = 0x00
const FLOAT_BITS_CONSTANT = 0x01
# `len` bits of an SSA value, from bit `from`.
const FLOAT_BITS_VALUE = 0x02
# `len` bits, from bit `from`, of what a stack slot holds on entry to `block`.
const FLOAT_BITS_SLOT = 0x03

struct FloatBits
    kind::UInt8
    source::Union{Nothing, LLVM.Value}
    block::Union{Nothing, LLVM.BasicBlock}
    from::Int
    len::Int
    bits::UInt64
end

undef_float_bits(len::Int) = FloatBits(FLOAT_BITS_UNDEF, nothing, nothing, 0, len, UInt64(0))
constant_float_bits(bits::UInt64, len::Int) =
    FloatBits(FLOAT_BITS_CONSTANT, nothing, nothing, 0, len, bits & low_bits(len))
value_float_bits(@nospecialize(value::LLVM.Value), from::Int, len::Int) =
    FloatBits(FLOAT_BITS_VALUE, value, nothing, from, len, UInt64(0))
slot_float_bits(slot::LLVM.AllocaInst, block::LLVM.BasicBlock, from::Int, len::Int) =
    FloatBits(FLOAT_BITS_SLOT, slot, block, from, len, UInt64(0))

low_bits(len::Int)::UInt64 = len >= 64 ? typemax(UInt64) : (UInt64(1) << len) - UInt64(1)

function same_float_bits(a::FloatBits, b::FloatBits)::Bool
    return a.kind == b.kind && a.from == b.from && a.len == b.len && a.bits == b.bits &&
        a.source === b.source && a.block === b.block
end

function same_float_bits(a::Vector{FloatBits}, b::Vector{FloatBits})::Bool
    length(a) == length(b) || return false
    for i in 1:length(a)
        same_float_bits(a[i], b[i]) || return false
    end
    return true
end

# The `len` bits of `run` from its bit `skip`.
function part_of_float_bits(run::FloatBits, skip::Int, len::Int)::FloatBits
    run.kind == FLOAT_BITS_UNDEF && return undef_float_bits(len)
    run.kind == FLOAT_BITS_CONSTANT && return constant_float_bits(run.bits >> skip, len)
    return FloatBits(run.kind, run.source, run.block, run.from + skip, len, UInt64(0))
end

# Append `run`, joined with the run before it where the two continue each other.
function push_float_bits!(out::Vector{FloatBits}, run::FloatBits)::Nothing
    run.len == 0 && return nothing
    if !isempty(out)
        last_run = out[end]
        len = last_run.len + run.len
        if last_run.kind == run.kind
            if run.kind == FLOAT_BITS_UNDEF
                out[end] = undef_float_bits(len)
                return nothing
            elseif run.kind == FLOAT_BITS_CONSTANT && len <= 64
                out[end] = constant_float_bits(last_run.bits | (run.bits << last_run.len), len)
                return nothing
            elseif run.kind != FLOAT_BITS_CONSTANT && run.source === last_run.source &&
                    run.block === last_run.block && run.from == last_run.from + last_run.len
                out[end] = FloatBits(run.kind, run.source, run.block, last_run.from, len, UInt64(0))
                return nothing
            end
        end
    end
    push!(out, run)
    return nothing
end

# The width of a scalar whose bits a payload can hold, or 0.
function float_bits_width(@nospecialize(ty::LLVM.LLVMType))::Int
    ty isa LLVM.IntegerType && return Int(ty.width)
    ty isa LLVM.DoubleType && return 64
    ty isa LLVM.FloatType && return 32
    (ty isa LLVM.HalfType || ty isa LLVM.BFloatType) && return 16
    return 0
end

is_payload_float(@nospecialize(ty::LLVM.LLVMType))::Bool = ty isa LLVM.FloatingPointType && float_bits_width(ty) != 0

# --- The function being repaired --------------------------------------------------------

# A test the program has passed: `value` is what the leaf gives (`holds`), or not. `steps` leads
# from the leaf to the tested value: pairs of an expression and its one leaf, outermost first.
# With `others` it says less: this is so, or one of them is.
struct FloatTagFact
    leaf::LLVM.Value
    steps::Vector{Tuple{LLVM.Value, LLVM.Value}}
    value::LLVM.ConstantInt
    holds::Bool
    others::Vector{FloatTagFact}
end

FloatTagFact(leaf, steps, value, holds) = FloatTagFact(leaf, steps, value, holds, FloatTagFact[])

# A load, a store or a lifetime marker (`len` 0) of a stack slot; offset and length in bits.
struct FloatSlotAccess
    inst::LLVM.Instruction
    slot::LLVM.AllocaInst
    offset::Int
    len::Int
end

const FLOAT_PLAN_VALUE = 0x00
# The read is not reached this way.
const FLOAT_PLAN_EXCLUDED = 0x01
# Bits of an integer, from bit `at`.
const FLOAT_PLAN_SLICE = 0x02
# Read the memory that the integer load `value` read again, from bit `at`, as a float.
const FLOAT_PLAN_LOAD = 0x03
# The merge with index `at`.
const FLOAT_PLAN_MERGE = 0x04
# A select on `value` between the two arms.
const FLOAT_PLAN_SELECT = 0x05

struct FloatPlan
    kind::UInt8
    value::Union{Nothing, LLVM.Value}
    at::Int
    arms::Union{Nothing, Tuple{FloatPlan, FloatPlan}}
    # Whether planning left out a way here that delivers something else than this type.
    mixed::Bool
end

FloatPlan(kind::UInt8, value, at::Int = 0) = FloatPlan(kind, value, at, nothing, false)

mutable struct FloatMerge
    const block::LLVM.BasicBlock
    const type::LLVM.LLVMType
    const bits::Vector{FloatBits}
    const facts::Vector{FloatTagFact}
    const incoming::Vector{Tuple{LLVM.BasicBlock, FloatPlan}}
    mixed::Bool
    failed::Bool
    phi::Union{Nothing, LLVM.PHIInst}
end

mutable struct MixedFloats
    const tree::LLVM.DomTree
    const reachable::Set{LLVM.BasicBlock}
    # The other blocks. A PHI has an entry for each of their edges too.
    const unreached::Vector{LLVM.BasicBlock}
    const predecessors::Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}
    # The accesses of the slots that hold more than one type, in the order of each block.
    const accesses::Dict{LLVM.BasicBlock, Vector{FloatSlotAccess}}
    const slot_loads::Dict{LLVM.LoadInst, FloatSlotAccess}
    # Floats read from bits that may be another type's, and the PHIs and selects they reach.
    const suspects::Set{LLVM.Value}
    # Those of them that read memory which holds more than one type.
    const memory_reads::Set{LLVM.Value}
    # The facts that hold in every block its key dominates.
    const anchors::Vector{Tuple{LLVM.BasicBlock, Vector{FloatTagFact}}}
    const block_facts::Dict{LLVM.BasicBlock, Vector{FloatTagFact}}
    const merges::Vector{FloatMerge}
    # The bits that an integer PHI or select can have.
    const possible_bits::Dict{LLVM.Value, UInt64}
    # What is left of the work allowed for the current read.
    budget::Int
    # How many merges there may be once it is planned.
    merge_limit::Int
    # Whether the bits just followed came through a slot or a mask: what carries them there may be a
    # part of a number, which has no type.
    in_parts::Bool
    # The type indexes that a call can return.
    const domains::Dict{LLVM.Value, Union{Nothing, Vector{LLVM.ConstantInt}}}
    # Set while elements are copied: such bits may be read as a float only where that is their type.
    const copies::Union{Nothing, EnzymeContext}
end

function MixedFloats(tree::LLVM.DomTree, reachable, predecessors, accesses, slot_loads, domains, copies = nothing)
    unreached = LLVM.BasicBlock[]
    for bb in first(reachable).parent.blocks
        bb in reachable || push!(unreached, bb)
    end
    return MixedFloats(
        tree, reachable, unreached, predecessors, accesses, slot_loads, Set{LLVM.Value}(), Set{LLVM.Value}(),
        Tuple{LLVM.BasicBlock, Vector{FloatTagFact}}[], Dict{LLVM.BasicBlock, Vector{FloatTagFact}}(),
        FloatMerge[], Dict{LLVM.Value, UInt64}(), 0, 0, false, domains, copies,
    )
end

# Allow the work for another read or store.
function allow_float_work!(cx::MixedFloats)::Nothing
    cx.budget = 20_000
    cx.merge_limit = length(cx.merges) + 1024
    return nothing
end

function float_predecessors(cx::MixedFloats, block::LLVM.BasicBlock)::Vector{LLVM.BasicBlock}
    return get(cx.predecessors, block, LLVM.BasicBlock[])
end

strictly_above(cx::MixedFloats, above::LLVM.BasicBlock, block::LLVM.BasicBlock)::Bool =
    above != block && conditioned_block_dominates(cx.tree, above, block)

# Whether `value` is the same at the end of a predecessor of `merge` as below `merge`: it is
# computed before the last entry into `merge`, and not again after it.
function carried_across(cx::MixedFloats, @nospecialize(value::LLVM.Value), merge::LLVM.BasicBlock)::Bool
    return !(value isa LLVM.Instruction) || strictly_above(cx, value.parent, merge)
end

# A PHI or a select to look behind.
function splits_float_bits(cx::MixedFloats, @nospecialize(value))::Bool
    value isa LLVM.PHIInst || value isa LLVM.SelectInst || return false
    return value.value_type isa LLVM.IntegerType || value in cx.suspects
end

function phi_value_from(phi::LLVM.PHIInst, pred::LLVM.BasicBlock)::Union{Nothing, LLVM.Value}
    for (value, block) in phi.incoming
        block == pred && return value
    end
    return nothing
end

# --- What a value's bits are ------------------------------------------------------------

function constant_shift(@nospecialize(value::LLVM.Instruction), width::Int)::Int
    amount = value.operands[2]
    amount isa LLVM.ConstantInt && width <= 64 || return -1
    shift = convert(UInt64, amount)
    return shift < width ? Int(shift) : -1
end

# Append the `len` bits of `value` from its bit `from`, lowest first.
function float_bits!(out::Vector{FloatBits}, cx::MixedFloats, @nospecialize(value::LLVM.Value), from::Int, len::Int, depth::Int = 16)::Nothing
    len == 0 && return nothing
    if value isa LLVM.UndefValue || value isa LLVM.PoisonValue
        return push_float_bits!(out, undef_float_bits(len))
    end
    width = float_bits_width(value.value_type)
    if 0 < width <= 64
        if value isa LLVM.ConstantInt
            return push_float_bits!(out, constant_float_bits(convert(UInt64, value) >> from, len))
        elseif value isa LLVM.ConstantFP
            number = LLVM.const_bitcast(value, LLVM.IntType(width))::LLVM.ConstantInt
            return push_float_bits!(out, constant_float_bits(convert(UInt64, number) >> from, len))
        end
    end
    if depth > 0 && width > 0 && value isa LLVM.Instruction
        if value isa LLVM.BitCastInst
            input = value.operands[1]
            float_bits_width(input.value_type) == width && return float_bits!(out, cx, input, from, len, depth - 1)
        elseif value isa LLVM.TruncInst
            return float_bits!(out, cx, value.operands[1], from, len, depth - 1)
        elseif value isa LLVM.ZExtInst
            input = value.operands[1]
            live = clamp(float_bits_width(input.value_type) - from, 0, len)
            float_bits!(out, cx, input, from, live, depth - 1)
            return zero_float_bits!(out, len - live)
        elseif value isa LLVM.LShrInst
            shift = constant_shift(value, width)
            if shift >= 0
                live = clamp(width - shift - from, 0, len)
                float_bits!(out, cx, value.operands[1], from + shift, live, depth - 1)
                return zero_float_bits!(out, len - live)
            end
        elseif value isa LLVM.ShlInst
            shift = constant_shift(value, width)
            if shift >= 0
                dead = clamp(shift - from, 0, len)
                zero_float_bits!(out, dead)
                return float_bits!(out, cx, value.operands[1], from + dead - shift, len - dead, depth - 1)
            end
        elseif value isa LLVM.AndInst && width <= 64
            masked_float_bits!(out, cx, value, from, len, depth) && return nothing
        elseif value isa LLVM.OrInst && width <= 64
            left, right = FloatBits[], FloatBits[]
            float_bits!(left, cx, value.operands[1], from, len, depth - 1)
            float_bits!(right, cx, value.operands[2], from, len, depth - 1)
            joined = joined_float_bits(left, right)
            if joined !== nothing
                for run in joined
                    push_float_bits!(out, run)
                end
                return nothing
            end
        elseif value isa LLVM.LoadInst && haskey(cx.slot_loads, value)
            access = cx.slot_loads[value]
            return slot_content!(out, cx, access.slot, access.offset + from, len, value.parent, value, depth - 1)
        end
    end
    if (value isa LLVM.PHIInst || value isa LLVM.SelectInst) && value.value_type isa LLVM.IntegerType && 0 < width <= 64
        # The upper half of a `Float64` is a PHI of integers whose lower half is zero on each edge.
        possible = get(cx.possible_bits, value, nothing)
        if possible === nothing
            possible = possible_bits(value, width, 8)
            cx.possible_bits[value] = possible
        end
        at = from
        while at < from + len
            set, stop = run_of_mask(possible, at, from + len)
            push_float_bits!(out, set ? value_float_bits(value, at, stop - at) : constant_float_bits(UInt64(0), stop - at))
            at = stop
        end
        return nothing
    end
    return push_float_bits!(out, value_float_bits(value, from, len))
end

# Whether bit `at` of `mask` is set, and where the run of bits like it ends, at most at `limit`.
function run_of_mask(mask::UInt64, at::Int, limit::Int)::Tuple{Bool, Int}
    set = isodd(mask >> at)
    stop = at + 1
    while stop < limit && isodd(mask >> stop) == set
        stop += 1
    end
    return set, stop
end

# The bits that may be set in `value`, an integer of `width` bits. A PHI that leads back to itself
# may have any: `depth` ends the search.
function possible_bits(@nospecialize(value::LLVM.Value), width::Int, depth::Int)::UInt64
    all_bits = low_bits(width)
    0 < width <= 64 || return all_bits
    (value isa LLVM.UndefValue || value isa LLVM.PoisonValue) && return UInt64(0)
    value isa LLVM.ConstantInt && return convert(UInt64, value)
    depth > 0 || return all_bits
    if value isa LLVM.PHIInst
        found = UInt64(0)
        for (incoming, _) in value.incoming
            found |= possible_bits(incoming, width, depth - 1)
            found == all_bits && break
        end
        return found
    elseif value isa LLVM.SelectInst
        return possible_bits(value.operands[2], width, depth - 1) | possible_bits(value.operands[3], width, depth - 1)
    elseif value isa LLVM.AndInst
        return possible_bits(value.operands[1], width, depth - 1) & possible_bits(value.operands[2], width, depth - 1)
    elseif value isa LLVM.OrInst
        return possible_bits(value.operands[1], width, depth - 1) | possible_bits(value.operands[2], width, depth - 1)
    elseif value isa LLVM.ZExtInst
        input = value.operands[1]
        return possible_bits(input, float_bits_width(input.value_type), depth - 1)
    elseif value isa LLVM.ShlInst
        shift = constant_shift(value, width)
        shift >= 0 && return (possible_bits(value.operands[1], width, depth - 1) << shift) & all_bits
    elseif value isa LLVM.LShrInst
        shift = constant_shift(value, width)
        shift >= 0 && return possible_bits(value.operands[1], width, depth - 1) >> shift
    end
    return all_bits
end

function zero_float_bits!(out::Vector{FloatBits}, len::Int)::Nothing
    while len > 0
        part = min(len, 64)
        push_float_bits!(out, constant_float_bits(UInt64(0), part))
        len -= part
    end
    return nothing
end

function masked_float_bits!(out::Vector{FloatBits}, cx::MixedFloats, value::LLVM.AndInst, from::Int, len::Int, depth::Int)::Bool
    input, mask = value.operands[1], value.operands[2]
    if input isa LLVM.ConstantInt
        input, mask = mask, input
    end
    mask isa LLVM.ConstantInt || return false
    cx.in_parts = true
    kept = convert(UInt64, mask)
    at = from
    while at < from + len
        set, stop = run_of_mask(kept, at, from + len)
        if set
            float_bits!(out, cx, input, at, stop - at, depth - 1)
        else
            zero_float_bits!(out, stop - at)
        end
        at = stop
    end
    return true
end

known_zero(run::FloatBits)::Bool =
    run.kind == FLOAT_BITS_UNDEF || (run.kind == FLOAT_BITS_CONSTANT && run.bits == 0)

# The bits of `left | right` where at most one of the two has a bit, or `nothing`. An undefined
# bit counts as zero, one of the values it may take.
function joined_float_bits(left::Vector{FloatBits}, right::Vector{FloatBits})::Union{Nothing, Vector{FloatBits}}
    out = FloatBits[]
    i = j = 1
    skip_left = skip_right = 0
    while i <= length(left) && j <= length(right)
        len = min(left[i].len - skip_left, right[j].len - skip_right)
        a = part_of_float_bits(left[i], skip_left, len)
        b = part_of_float_bits(right[j], skip_right, len)
        if known_zero(a)
            push_float_bits!(out, b)
        elseif known_zero(b)
            push_float_bits!(out, a)
        elseif a.kind == FLOAT_BITS_CONSTANT && b.kind == FLOAT_BITS_CONSTANT
            push_float_bits!(out, constant_float_bits(a.bits | b.bits, len))
        else
            return nothing
        end
        skip_left += len
        skip_right += len
        if skip_left == left[i].len
            i += 1
            skip_left = 0
        end
        if skip_right == right[j].len
            j += 1
            skip_right = 0
        end
    end
    return out
end

# Append what `slot` holds, `len` bits from bit `from`, before `inst` in `block`, or at the end of
# `block` if `inst` is `nothing`.
function slot_content!(out::Vector{FloatBits}, cx::MixedFloats, slot::LLVM.AllocaInst, from::Int, len::Int, block::LLVM.BasicBlock, @nospecialize(inst::Union{Nothing, LLVM.Instruction}), depth::Int)::Nothing
    len == 0 && return nothing
    cx.in_parts = true
    for _ in 1:64
        accesses = get(cx.accesses, block, nothing)
        if accesses !== nothing
            before = inst === nothing
            for index in length(accesses):-1:1
                access = accesses[index]
                if !before
                    before = access.inst == inst
                    continue
                end
                access.slot == slot && !(access.inst isa LLVM.LoadInst) || continue
                # Nothing is known of the content outside the slot's lifetime.
                access.len == 0 && return push_float_bits!(out, undef_float_bits(len))
                first_bit = max(from, access.offset)
                stop = min(from + len, access.offset + access.len)
                first_bit < stop || continue
                slot_content!(out, cx, slot, from, first_bit - from, block, access.inst, depth)
                float_bits!(out, cx, access.inst.operands[1], first_bit - access.offset, stop - first_bit, max(depth, 0))
                return slot_content!(out, cx, slot, stop, from + len - stop, block, access.inst, depth)
            end
        end
        preds = float_predecessors(cx, block)
        isempty(preds) && return push_float_bits!(out, undef_float_bits(len))
        length(preds) == 1 || break
        block, inst = preds[1], nothing
    end
    return push_float_bits!(out, slot_float_bits(slot, block, from, len))
end

# The bits at the end of `pred` that `bits` are below `merge`, entered from `pred`.
function float_bits_across(cx::MixedFloats, bits::Vector{FloatBits}, merge::LLVM.BasicBlock, pred::LLVM.BasicBlock)::Vector{FloatBits}
    out = FloatBits[]
    for run in bits
        source = run.source
        if run.kind == FLOAT_BITS_SLOT && run.block == merge
            slot_content!(out, cx, source::LLVM.AllocaInst, run.from, run.len, pred, nothing, 16)
        elseif run.kind == FLOAT_BITS_VALUE && source isa LLVM.PHIInst && source.parent == merge
            float_bits!(out, cx, phi_value_from(source, pred)::LLVM.Value, run.from, run.len)
        else
            push_float_bits!(out, run)
        end
    end
    return out
end

# The bits that `bits` are where `condition` is `taken`.
function float_bits_selected(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(condition::LLVM.Value), taken::Bool)::Vector{FloatBits}
    out = FloatBits[]
    for run in bits
        source = run.source
        if run.kind == FLOAT_BITS_VALUE && source isa LLVM.SelectInst && source.operands[1] == condition && splits_float_bits(cx, source)
            float_bits!(out, cx, source.operands[taken ? 2 : 3], run.from, run.len)
        else
            push_float_bits!(out, run)
        end
    end
    return out
end

# --- What the branches say --------------------------------------------------------------

function same_float_fact(a::FloatTagFact, b::FloatTagFact)::Bool
    a.leaf === b.leaf && a.value === b.value && a.holds == b.holds || return false
    return same_fact_steps(a, b) && same_float_facts(a.others, b.others)
end

function same_fact_steps(a::FloatTagFact, b::FloatTagFact)::Bool
    length(a.steps) == length(b.steps) || return false
    for i in 1:length(a.steps)
        a.steps[i][1] === b.steps[i][1] || return false
    end
    return true
end

function has_float_fact(facts::Vector{FloatTagFact}, fact::FloatTagFact)::Bool
    for other in facts
        same_float_fact(other, fact) && return true
    end
    return false
end

function push_float_fact!(facts::Vector{FloatTagFact}, fact::FloatTagFact)::Nothing
    # A Boolean that is not one value is the other.
    if isempty(fact.steps) && !fact.holds && fact.leaf.value_type == LLVM.Int1Type()
        fact = FloatTagFact(fact.leaf, fact.steps, LLVM.ConstantInt(!convert(Bool, fact.value)), true, fact.others)
    end
    has_float_fact(facts, fact) || push!(facts, fact)
    return nothing
end

# The value that `call`, its maximum or minimum with a constant, is if it is `value`; `nothing` if the
# constant may be `value` instead. LLVM 20 switches on `smax(tag, 0)`.
function bounded_float_tag(call::LLVM.CallInst, value::LLVM.ConstantInt)::Union{Nothing, LLVM.Value}
    callee = call.called_operand
    callee isa LLVM.Function && LLVM.isintrinsic(callee) || return nothing
    name = callee.name
    largest = startswith(name, "llvm.smax.") || startswith(name, "llvm.umax.")
    largest || startswith(name, "llvm.smin.") || startswith(name, "llvm.umin.") || return nothing
    float_bits_width(value.value_type) in 1:64 || return nothing
    tag, bound = call.arguments[1], call.arguments[2]
    tag isa LLVM.ConstantInt && ((tag, bound) = (bound, tag))
    bound isa LLVM.ConstantInt || return nothing
    if startswith(name, "llvm.s")
        a, b = convert(Int64, value), convert(Int64, bound)
        return (largest ? a > b : a < b) ? tag : nothing
    end
    mask = low_bits(float_bits_width(value.value_type))
    c, d = convert(UInt64, value) & mask, convert(UInt64, bound) & mask
    return (largest ? c > d : c < d) ? tag : nothing
end

# Whether LLVM knows that `inst` drops only zeros (`trunc nuw`, which LLVM 19 introduced).
function keeps_all_bits(inst::LLVM.TruncInst)::Bool
    @static if LLVM.version() >= v"19"
        return LLVM.API.LLVMGetNUW(inst) != 0
    else
        return false
    end
end

# Add what follows from `tested` being `value` (`holds`), or not being it. Returns whether that is
# possible at all. A part of a test that says nothing about a single value is left out.
function learn_float_fact!(facts::Vector{FloatTagFact}, @nospecialize(tested::LLVM.Value), value::LLVM.ConstantInt, holds::Bool, depth::Int = 8)::Bool
    tested isa LLVM.ConstantInt && return (tested == value) == holds
    if depth > 0 && tested.value_type == LLVM.Int1Type()
        taken = convert(Bool, value) == holds
        yes = LLVM.ConstantInt(true)
        if tested isa LLVM.XorInst
            for (index, other) in ((1, 2), (2, 1))
                flip = tested.operands[index]
                flip isa LLVM.ConstantInt || continue
                return learn_float_fact!(facts, tested.operands[other], yes, taken != convert(Bool, flip), depth - 1)
            end
        elseif (tested isa LLVM.AndInst && taken) || (tested isa LLVM.OrInst && !taken)
            # The other outcome says nothing about the parts, only that it is not this one.
            push_float_fact!(facts, FloatTagFact(tested, Tuple{LLVM.Value, LLVM.Value}[], LLVM.ConstantInt(taken), true))
            return learn_float_fact!(facts, tested.operands[1], yes, taken, depth - 1) &&
                learn_float_fact!(facts, tested.operands[2], yes, taken, depth - 1)
        elseif (tested isa LLVM.AndInst || tested isa LLVM.OrInst) && select_condition_leaf(tested) === nothing
            # At least one of the parts came out like this.
            push_float_fact!(facts, FloatTagFact(tested, Tuple{LLVM.Value, LLVM.Value}[], LLVM.ConstantInt(taken), true))
            parts = FloatTagFact[]
            learn_float_parts!(parts, tested, taken, depth) || return true
            isempty(parts) && return false
            push_float_fact!(facts, either_float_fact(parts))
            return true
        elseif tested isa LLVM.SelectInst && tested.operands[taken ? 3 : 2] == LLVM.ConstantInt(!taken)
            # `a && b` or `a || b`, written so that `b` may be undefined where `a` decides.
            push_float_fact!(facts, FloatTagFact(tested, Tuple{LLVM.Value, LLVM.Value}[], LLVM.ConstantInt(taken), true))
            return learn_float_fact!(facts, tested.operands[1], yes, taken, depth - 1) &&
                learn_float_fact!(facts, tested.operands[taken ? 2 : 3], yes, taken, depth - 1)
        elseif tested isa LLVM.ICmpInst
            predicate = LLVM.API.LLVMGetICmpPredicate(tested)
            other = tested.operands[2]
            if other isa LLVM.ConstantInt && (predicate == LLVM.API.LLVMIntEQ || predicate == LLVM.API.LLVMIntNE)
                return learn_float_fact!(facts, tested.operands[1], other, taken == (predicate == LLVM.API.LLVMIntEQ), depth - 1)
            end
        end
    end
    if depth > 0 && tested isa LLVM.AddInst
        # Julia counts the types of a union from 1 and stores a type index that starts at 0.
        width = float_bits_width(tested.value_type)
        for (index, other) in ((1, 2), (2, 1))
            step = tested.operands[index]
            step isa LLVM.ConstantInt && 0 < width <= 64 || continue
            before = (convert(UInt64, value) - convert(UInt64, step)) & low_bits(width)
            return learn_float_fact!(facts, tested.operands[other], LLVM.ConstantInt(tested.value_type, before), holds, depth - 1)
        end
    end
    if depth > 0 && tested isa LLVM.CallInst
        bounded = bounded_float_tag(tested, value)
        bounded === nothing || return learn_float_fact!(facts, bounded, value, holds, depth - 1)
    end
    if depth > 0 && tested isa LLVM.ZExtInst && float_bits_width(tested.value_type) <= 64
        input = tested.operands[1]
        width = float_bits_width(input.value_type)
        if width > 0
            bits = convert(UInt64, value)
            bits & ~low_bits(width) == 0 || return !holds
            return learn_float_fact!(facts, input, LLVM.ConstantInt(input.value_type, bits), holds, depth - 1)
        end
    end
    if depth > 0 && tested isa LLVM.TruncInst && keeps_all_bits(tested)
        input = tested.operands[1]
        kept = float_bits_width(tested.value_type)
        if 0 < kept && float_bits_width(input.value_type) in 1:64
            bits = convert(UInt64, value) & low_bits(kept)
            # Of two values, not being one is being the other.
            kept == 1 && !holds && return learn_float_fact!(facts, input, LLVM.ConstantInt(input.value_type, 1 - bits), true, depth - 1)
            return learn_float_fact!(facts, input, LLVM.ConstantInt(input.value_type, bits), holds, depth - 1)
        end
    end
    leaf = something(select_condition_leaf(tested), tested)
    steps = Tuple{LLVM.Value, LLVM.Value}[]
    leaf == tested || push!(steps, (tested, leaf))
    push_float_fact!(facts, FloatTagFact(leaf, steps, value, holds))
    return true
end

# The one fact that says that at least one of `parts` is so.
function either_float_fact(parts::Vector{FloatTagFact})::FloatTagFact
    first_part = parts[1]
    return FloatTagFact(first_part.leaf, first_part.steps, first_part.value, first_part.holds, parts[2:end])
end

# The parts of `fact`, each without the others.
function float_fact_parts(fact::FloatTagFact)::Vector{FloatTagFact}
    parts = FloatTagFact[FloatTagFact(fact.leaf, fact.steps, fact.value, fact.holds)]
    append!(parts, fact.others)
    return parts
end

# Collect what may have made the joined test `tested` come out as `taken`: one fact for each of its
# parts that can. Returns whether that says anything: not if a part always comes out like this.
function learn_float_parts!(parts::Vector{FloatTagFact}, @nospecialize(tested::LLVM.Value), taken::Bool, depth::Int)::Bool
    if depth > 0 && (taken ? tested isa LLVM.OrInst : tested isa LLVM.AndInst)
        return learn_float_parts!(parts, tested.operands[1], taken, depth - 1) &&
            learn_float_parts!(parts, tested.operands[2], taken, depth - 1)
    end
    learned = FloatTagFact[]
    learn_float_fact!(learned, tested, LLVM.ConstantInt(true), taken, depth) || return true
    # Of several facts that hold together, one alone is true as well.
    for fact in learned
        isempty(fact.others) || continue
        push!(parts, fact)
        return true
    end
    return false
end

# Whether `fact` is true where its leaf is `constant`, if that can be computed.
function float_fact_at(fact::FloatTagFact, constant::LLVM.ConstantInt)::Union{Nothing, Bool}
    current = constant
    for index in length(fact.steps):-1:1
        expression, leaf = fact.steps[index]
        result = evaluate_select_condition(expression, leaf, current)
        result isa LLVM.ConstantInt || return nothing
        current = result
    end
    return (current == fact.value) == fact.holds
end

# Whether `a` pins its leaf to a value for which `b` is `outcome`.
function pins_float_fact(a::FloatTagFact, b::FloatTagFact, outcome::Bool)::Bool
    a.leaf === b.leaf && isempty(a.steps) && a.holds || return false
    return float_fact_at(b, a.value) === outcome
end

# Whether two facts without alternatives exclude each other.
function float_facts_exclude(a::FloatTagFact, b::FloatTagFact)::Bool
    a.leaf === b.leaf || return false
    pins_float_fact(a, b, false) && return true
    pins_float_fact(b, a, false) && return true
    same_fact_steps(a, b) || return false
    return a.value === b.value ? a.holds != b.holds : a.holds && b.holds
end

# Whether two of the facts exclude each other.
function float_facts_conflict(facts::Vector{FloatTagFact})::Bool
    for i in 1:length(facts)
        isempty(facts[i].others) || continue
        for j in 1:(i - 1)
            isempty(facts[j].others) && float_facts_exclude(facts[i], facts[j]) && return true
        end
    end
    return false
end

# Drop the alternatives that the other facts rule out. One that is left alone is so, and may rule
# out more. Returns whether every fact keeps one.
function settle_float_facts!(facts::Vector{FloatTagFact})::Bool
    index = 1
    while index <= length(facts)
        fact = facts[index]
        index += 1
        isempty(fact.others) && continue
        parts = float_fact_parts(fact)
        left = FloatTagFact[]
        settled = false
        for part in parts
            excluded = false
            for other in facts
                isempty(other.others) || continue
                excluded |= float_facts_exclude(part, other)
                settled |= same_float_fact(part, other) || pins_float_fact(other, part, true)
            end
            excluded || push!(left, part)
        end
        if settled
            index -= 1
            deleteat!(facts, index)
        elseif length(left) < length(parts)
            isempty(left) && return false
            deleteat!(facts, index - 1)
            push_float_fact!(facts, either_float_fact(left))
            index = 1
        end
    end
    return true
end

# Add what the edge from `pred` to `block` says. Returns whether it can be taken.
function learn_float_edge!(facts::Vector{FloatTagFact}, pred::LLVM.BasicBlock, block::LLVM.BasicBlock)::Bool
    term = pred.terminator
    if term isa LLVM.BrInst && LLVM.isconditional(term)
        taken, other = term.successors
        taken == other && return true
        return learn_float_fact!(facts, term.condition, LLVM.ConstantInt(true), taken == block)
    elseif term isa LLVM.SwitchInst
        tested = term.operands[1]
        hits = 0
        hit = nothing
        for (value, target) in term.cases
            target == block || continue
            hits += 1
            hit = value
        end
        if term.default_dest == block
            hits == 0 && length(term.cases) <= 8 || return true
            for (value, _) in term.cases
                learn_float_fact!(facts, tested, value, false) || return false
            end
        elseif hits == 1
            return learn_float_fact!(facts, tested, hit::LLVM.ConstantInt, true)
        end
    end
    return true
end

# Tests of a returned type index joined with other tests may say nothing about any one of them until
# the index is known. It is one of those the call can return: add what holds for each of these.
function split_on_returned_tags!(cx::MixedFloats, facts::Vector{FloatTagFact})
    tags = LLVM.Value[]
    for fact in facts
        isempty(fact.others) && continue
        for part in float_fact_parts(fact)
            part.leaf isa LLVM.ExtractValueInst && !(part.leaf in tags) && push!(tags, part.leaf)
        end
    end
    for tag in tags
        domain = union_tag_domain!(cx.domains, tag)
        (domain === nothing || length(domain) > 8) && continue
        common = nothing
        for index in domain
            known = copy(facts)
            push_float_fact!(known, FloatTagFact(tag, Tuple{LLVM.Value, LLVM.Value}[], index, true))
            settle_float_facts!(known) && !float_facts_conflict(known) || continue
            if common === nothing
                common = known
            else
                for at in length(common):-1:1
                    has_float_fact(known, common[at]) || deleteat!(common, at)
                end
            end
        end
        common === nothing && continue
        for fact in common
            push_float_fact!(facts, fact)
        end
        settle_float_facts!(facts)
    end
    return nothing
end

# The facts that hold wherever `block` runs.
function float_facts_in(cx::MixedFloats, block::LLVM.BasicBlock)::Vector{FloatTagFact}
    known = get(cx.block_facts, block, nothing)
    known === nothing || return known
    facts = FloatTagFact[]
    for (anchor, learned) in cx.anchors
        conditioned_block_dominates(cx.tree, anchor, block) || continue
        for fact in learned
            has_float_fact(facts, fact) || push!(facts, fact)
        end
    end
    settle_float_facts!(facts)
    split_on_returned_tags!(cx, facts)
    cx.block_facts[block] = facts
    return facts
end

# Whether all that `fact` is about is known at the end of the blocks that enter `merge`.
function float_fact_enters(cx::MixedFloats, fact::FloatTagFact, merge::LLVM.BasicBlock)::Bool
    leaf = fact.leaf
    (leaf isa LLVM.PHIInst && leaf.parent == merge) || carried_across(cx, leaf, merge) || return false
    for other in fact.others
        float_fact_enters(cx, other, merge) || return false
    end
    return true
end

# Add what `fact`, which holds below `merge` and has no alternatives, says at the end of `pred`.
# Returns whether it can be so if `merge` was entered from there.
function carry_float_fact!(out::Vector{FloatTagFact}, fact::FloatTagFact, merge::LLVM.BasicBlock, pred::LLVM.BasicBlock)::Bool
    leaf = fact.leaf
    if !(leaf isa LLVM.PHIInst && leaf.parent == merge)
        push_float_fact!(out, fact)
        return true
    end
    value = phi_value_from(leaf, pred)::LLVM.Value
    value isa LLVM.ConstantInt && return float_fact_at(fact, value) !== false
    isempty(fact.steps) && return learn_float_fact!(out, value, fact.value, fact.holds)
    if length(fact.steps) < 4
        below = something(select_condition_leaf(value), value)
        steps = copy(fact.steps)
        below == value || push!(steps, (value, below))
        push_float_fact!(out, FloatTagFact(below, steps, fact.value, fact.holds))
    end
    return true
end

# What `facts`, which hold below `merge`, say at the end of `pred`, together with what holds there,
# or `nothing` if `merge` was not entered from `pred`.
function float_facts_across(cx::MixedFloats, facts::Vector{FloatTagFact}, merge::LLVM.BasicBlock, pred::LLVM.BasicBlock)::Union{Nothing, Vector{FloatTagFact}}
    out = copy(float_facts_in(cx, pred))
    learn_float_edge!(out, pred, merge) || return nothing
    for fact in facts
        float_fact_enters(cx, fact, merge) || continue
        if isempty(fact.others)
            carry_float_fact!(out, fact, merge, pred) || return nothing
            continue
        end
        left = FloatTagFact[]
        open = false
        for part in float_fact_parts(fact)
            carried = FloatTagFact[]
            carry_float_fact!(carried, part, merge, pred) || continue
            # A part that says nothing here may be so.
            alone = nothing
            for other in carried
                alone === nothing && isempty(other.others) && (alone = other)
            end
            alone === nothing ? (open = true) : push!(left, alone)
        end
        open && continue
        isempty(left) && return nothing
        push_float_fact!(out, either_float_fact(left))
    end
    settle_float_facts!(out) || return nothing
    return float_facts_conflict(out) ? nothing : out
end

# The last block above where `facts` hold whose PHIs they are about.
function last_float_merge(cx::MixedFloats, facts::Vector{FloatTagFact})::Union{Nothing, LLVM.BasicBlock}
    merge = nothing
    for fact in facts, part in float_fact_parts(fact)
        leaf = part.leaf
        leaf isa LLVM.PHIInst || continue
        if merge === nothing || strictly_above(cx, merge, leaf.parent)
            merge = leaf.parent
        end
    end
    return merge
end

# Whether the program can be where `facts` hold. Tags that were chosen together exclude each other
# only once they are read on the same edge, so follow the edges back from the merges they come from.
# A place reached again with the same facts, as around a loop, leads nowhere new: if every way back
# ends in a contradiction or in such a place, the program never started on any of them.
function float_facts_possible(cx::MixedFloats, facts::Vector{FloatTagFact})::Bool
    float_facts_conflict(facts) && return false
    todo = Vector{FloatTagFact}[facts]
    seen = Tuple{LLVM.BasicBlock, Vector{FloatTagFact}}[]
    while !isempty(todo)
        current = pop!(todo)
        merge = last_float_merge(cx, current)
        merge === nothing && return true
        known = false
        for (block, others) in seen
            known |= block == merge && same_float_facts(others, current)
        end
        known && continue
        length(seen) < 64 || return true
        push!(seen, (merge, current))
        for pred in float_predecessors(cx, merge)
            cx.budget -= 1
            cx.budget > 0 || return true
            across = float_facts_across(cx, current, merge, pred)
            across === nothing || push!(todo, across)
        end
    end
    return false
end

# --- Planning a value of one type -------------------------------------------------------

# Whether `bits` are something else than one value of type `ty`, a zero, or undefined.
function unlike_float(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType))::Bool
    for run in bits
        known_zero(run) && continue
        run.kind == FLOAT_BITS_VALUE || return true
        source = run.source::LLVM.Value
        source.value_type == ty && length(bits) == 1 && !splits_float_bits(cx, source) || return true
    end
    return false
end

# Whether the address of `slot` is only used to read, write or compare it here: no pointer that is
# loaded or returned by a call leads there.
function address_stays_here(slot::LLVM.AllocaInst)::Bool
    todo = LLVM.Value[slot]
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        value = pop!(todo)
        for use in value.uses
            user = use.user
            if user isa Union{LLVM.BitCastInst, LLVM.AddrSpaceCastInst, LLVM.GetElementPtrInst}
                user in seen || push!(todo, user)
                push!(seen, user)
            elseif user isa LLVM.StoreInst
                user.operands[1] == value && return false
            elseif user isa LLVM.CallInst
                callee = user.called_operand
                is_lifetime_marker(user) || (callee isa LLVM.Function && startswith(callee.name, "llvm.mem")) || return false
            else
                user isa LLVM.LoadInst || user isa LLVM.ICmpInst || return false
            end
        end
    end
    return true
end

# Whether the memory read at `address` may be gone after `inst`: the end, or a new start, of the life
# of the stack slot it may be in, or the point up to which Julia keeps the objects it may be in.
function may_end_float_memory(@nospecialize(inst::LLVM.Instruction), @nospecialize(address::LLVM.Value))::Bool
    inst isa LLVM.CallInst || return false
    callee = inst.called_operand
    callee isa LLVM.Function || return false
    root = first(get_base_and_offset(address))
    callee.name == "llvm.julia.gc_preserve_end" && return !(root isa LLVM.AllocaInst)
    is_lifetime_marker(inst) || return false
    # What the caller passes, or a global, is not on this function's stack.
    (root isa LLVM.Argument || root isa LLVM.GlobalVariable) && return false
    arguments = inst.arguments
    slot = first(get_base_and_offset(arguments[length(arguments)]))
    slot isa LLVM.AllocaInst || return true
    return slot == root || !(root isa LLVM.AllocaInst || address_stays_here(slot))
end

# The memory `inst` can be read from again before `stop` in `block`, or at the end of `block`:
# every path from it goes there directly, and on the way the memory stays in place and nothing
# writes to memory but stores to stack slots that nothing else can address.
function can_read_again(cx::MixedFloats, inst::LLVM.LoadInst, block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}))::Bool
    ref = LLVM.API.LLVMGetPreviousInstruction(stop === nothing ? block.terminator : stop)
    for _ in 1:512
        if ref == C_NULL
            preds = float_predecessors(cx, block)
            length(preds) == 1 || return false
            block = preds[1]
            ref = LLVM.API.LLVMGetPreviousInstruction(block.terminator)
            continue
        end
        current = LLVM.Instruction(ref)
        current == inst && return true
        may_end_float_memory(current, inst.operands[1]) && return false
        root_path_may_write(current) && !is_float_slot_access(cx, current) && return false
        ref = LLVM.API.LLVMGetPreviousInstruction(current)
    end
    return false
end

function is_float_slot_access(cx::MixedFloats, @nospecialize(inst::LLVM.Instruction))::Bool
    for access in get(cx.accesses, inst.parent, FloatSlotAccess[])
        access.inst == inst && return true
    end
    return false
end

# The integer load whose memory holds all of `bits`, one after the other, and the bit it starts
# at. LLVM reads the lower half of a `Float64` where both members are read, and the upper half
# only where the tag asks for it.
function float_reload(cx::MixedFloats, bits::Vector{FloatBits}, block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}))::Union{Nothing, Tuple{LLVM.LoadInst, Int}}
    head = nothing
    base = nothing
    next = 0
    for run in bits
        source = run.source
        run.kind == FLOAT_BITS_VALUE && source isa LLVM.LoadInst || return nothing
        source.value_type isa LLVM.IntegerType && !source.volatile && !LLVM.isatomic(source) || return nothing
        # The stores to a slot are followed where its content is, not walked past here.
        haskey(cx.slot_loads, source) && return nothing
        iszero(run.from % 8) && iszero(run.len % 8) && iszero(float_bits_width(source.value_type) % 8) || return nothing
        address = source.operands[1]
        root, offset = get_base_and_offset(address; addrcast = false)
        start = 8 * offset + run.from
        if head === nothing
            head, base = source, root
        else
            root == base && start == next && address.value_type.addrspace == head.operands[1].value_type.addrspace || return nothing
        end
        next = start + run.len
        can_read_again(cx, source, block, stop) || return nothing
    end
    return head === nothing ? nothing : (head, bits[1].from)
end

function plan_float_leaf(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType), block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}), facts::Vector{FloatTagFact})::Union{Nothing, FloatPlan}
    if length(bits) == 1 && bits[1].kind == FLOAT_BITS_VALUE
        source = bits[1].source::LLVM.Value
        source.value_type == ty && return FloatPlan(FLOAT_PLAN_VALUE, source)
    end
    reload = float_reload(cx, bits, block, stop)
    if reload !== nothing && (cx.copies === nothing || copied_bits_have_type(cx, bits, ty, facts))
        return FloatPlan(FLOAT_PLAN_LOAD, reload[1], reload[2])
    end
    if length(bits) == 1 && bits[1].kind == FLOAT_BITS_VALUE
        source = bits[1].source::LLVM.Value
        source.value_type isa LLVM.IntegerType && !splits_float_bits(cx, source) &&
            return FloatPlan(FLOAT_PLAN_SLICE, source, bits[1].from)
    end
    return nothing
end

# A constant of type `ty` with these bits, if they are all known; undefined bits count as zero.
function constant_float(bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType))::Union{Nothing, LLVM.Value}
    result = UInt64(0)
    at = 0
    defined = false
    for run in bits
        run.kind == FLOAT_BITS_UNDEF || run.kind == FLOAT_BITS_CONSTANT || return nothing
        defined |= run.kind == FLOAT_BITS_CONSTANT
        result |= run.bits << at
        at += run.len
    end
    defined || return LLVM.UndefValue(ty)
    # LLVM.jl's constructor from bits, and `bitpattern`, compute with a width of unknown type: a package
    # with a method for `!=` would discard the compiler's code with theirs. LLVM folds this cast.
    return LLVM.const_bitcast(LLVM.ConstantInt(LLVM.IntType(float_bits_width(ty)), result), ty)::LLVM.ConstantFP
end

# The closest block at or above `block` that several edges enter, if every path to `block` passes it.
function float_merge_above(cx::MixedFloats, block::LLVM.BasicBlock)::Union{Nothing, LLVM.BasicBlock}
    for _ in 1:64
        preds = float_predecessors(cx, block)
        isempty(preds) && return nothing
        length(preds) == 1 || return block
        block = preds[1]
    end
    return nothing
end

# Plan a value of type `ty` with these bits before `stop` in `block`, or at the end of `block`, where
# `facts` hold.
function plan_float(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType), block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}), facts::Vector{FloatTagFact}, depth::Int)::Union{Nothing, FloatPlan}
    cx.budget -= 1
    cx.budget > 0 && depth > 0 || return nothing
    constant = constant_float(bits, ty)
    constant === nothing || return FloatPlan(FLOAT_PLAN_VALUE, constant)
    merge = nothing
    for run in bits
        source = run.source
        if run.kind == FLOAT_BITS_VALUE && source isa LLVM.SelectInst && splits_float_bits(cx, source) &&
                (source.operands[1]).value_type == LLVM.Int1Type()
            return plan_float_select(cx, bits, source.operands[1], ty, block, stop, facts, depth)
        end
        from = run.kind == FLOAT_BITS_SLOT ? run.block :
            run.kind == FLOAT_BITS_VALUE && source isa LLVM.PHIInst && splits_float_bits(cx, source) ? source.parent : nothing
        from === nothing && continue
        # Of the merges the bits come from, look behind the last one first.
        if merge === nothing || strictly_above(cx, merge, from)
            merge = from
        end
    end
    plan = merge === nothing ? plan_float_leaf(cx, bits, ty, block, stop, facts) :
        plan_float_merge(cx, bits, merge, ty, facts, depth)
    # Bits of a loaded integer are better read again as a float where the tag is known.
    sliced = plan !== nothing && plan.kind == FLOAT_PLAN_SLICE && plan.value isa LLVM.LoadInst
    plan === nothing || sliced || return plan
    # What rules an edge out may be known only on each side of a later merge.
    above = float_merge_above(cx, block)
    (above === nothing || above == merge) && return plan
    sliced || return plan_float_merge(cx, bits, above, ty, facts, depth)
    # Each branch in between may double the ways to plan the same slice: give up on it early.
    before = length(cx.merges)
    left = cx.budget
    cx.budget = min(left, 1_000)
    allowed = cx.budget
    better = plan_float_merge(cx, bits, above, ty, facts, depth)
    cx.budget += left - allowed
    better !== nothing && !float_plan_sliced(cx, better, Set{Int}()) && return better
    resize!(cx.merges, before)
    return plan
end

# Whether some way of the plan still takes the bits of a loaded integer.
function float_plan_sliced(cx::MixedFloats, plan::FloatPlan, seen::Set{Int})::Bool
    plan.kind == FLOAT_PLAN_SLICE && return plan.value isa LLVM.LoadInst
    if plan.kind == FLOAT_PLAN_SELECT
        first_arm, second_arm = plan.arms::Tuple{FloatPlan, FloatPlan}
        return float_plan_sliced(cx, first_arm, seen) || float_plan_sliced(cx, second_arm, seen)
    elseif plan.kind == FLOAT_PLAN_MERGE && !(plan.at in seen)
        push!(seen, plan.at)
        for (_, incoming) in cx.merges[plan.at].incoming
            float_plan_sliced(cx, incoming, seen) && return true
        end
    end
    return false
end

function plan_float_select(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(condition::LLVM.Value), @nospecialize(ty::LLVM.LLVMType), block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}), facts::Vector{FloatTagFact}, depth::Int)::Union{Nothing, FloatPlan}
    plans = FloatPlan[]
    mixed = false
    for taken in (true, false)
        cx.in_parts = false
        arm = float_bits_selected(cx, bits, condition, taken)
        mixed |= cx.in_parts
        known = copy(facts)
        if learn_float_fact!(known, condition, LLVM.ConstantInt(true), taken) && float_facts_possible(cx, known)
            plan = plan_float(cx, arm, ty, block, stop, known, depth - 1)
            plan === nothing && return nothing
            push!(plans, plan)
        else
            mixed |= unlike_float(cx, arm, ty)
        end
    end
    isempty(plans) && return FloatPlan(FLOAT_PLAN_EXCLUDED, nothing)
    if length(plans) == 1
        only_plan = plans[1]
        return FloatPlan(only_plan.kind, only_plan.value, only_plan.at, only_plan.arms, only_plan.mixed || mixed)
    end
    return FloatPlan(FLOAT_PLAN_SELECT, condition, 0, (plans[1], plans[2]), mixed)
end

function same_float_facts(a::Vector{FloatTagFact}, b::Vector{FloatTagFact})::Bool
    length(a) == length(b) || return false
    for fact in a
        has_float_fact(b, fact) || return false
    end
    return true
end

function plan_float_merge(cx::MixedFloats, bits::Vector{FloatBits}, merge::LLVM.BasicBlock, @nospecialize(ty::LLVM.LLVMType), facts::Vector{FloatTagFact}, depth::Int)::Union{Nothing, FloatPlan}
    for run in bits
        if run.kind == FLOAT_BITS_SLOT
            run.block == merge || strictly_above(cx, run.block::LLVM.BasicBlock, merge) || return nothing
        elseif run.kind == FLOAT_BITS_VALUE
            source = run.source::LLVM.Value
            (source isa LLVM.PHIInst && source.parent == merge) || carried_across(cx, source, merge) || return nothing
        end
    end
    # Keep what the read adds to what holds in the merge anyway: reads that know the same of it
    # share one PHI, and a loop comes back to the PHI it started from.
    always = float_facts_in(cx, merge)
    added = FloatTagFact[]
    for fact in facts
        float_fact_enters(cx, fact, merge) || continue
        has_float_fact(always, fact) || push!(added, fact)
    end
    for (index, other) in enumerate(cx.merges)
        other.block == merge && other.type == ty && same_float_bits(other.bits, bits) && same_float_facts(other.facts, added) || continue
        return other.failed ? nothing : FloatPlan(FLOAT_PLAN_MERGE, nothing, index)
    end
    length(cx.merges) < cx.merge_limit || return nothing
    # A float in several pieces has no type in any of the integers that carry it.
    planned = FloatMerge(merge, ty, bits, added, Tuple{LLVM.BasicBlock, FloatPlan}[], length(bits) > 1, false, nothing)
    push!(cx.merges, planned)
    index = length(cx.merges)
    entered = false
    for pred in float_predecessors(cx, merge)
        cx.in_parts = false
        below = float_bits_across(cx, bits, merge, pred)
        planned.mixed |= cx.in_parts
        across = float_facts_across(cx, facts, merge, pred)
        if across === nothing || !float_facts_possible(cx, across)
            planned.mixed |= unlike_float(cx, below, ty)
            push!(planned.incoming, (pred, FloatPlan(FLOAT_PLAN_EXCLUDED, nothing)))
            continue
        end
        plan = plan_float(cx, below, ty, pred, nothing, across, depth - 1)
        if plan === nothing
            # Plans made since then may lead back to this one.
            resize!(cx.merges, index)
            planned.failed = true
            return nothing
        end
        entered |= plan.kind != FLOAT_PLAN_EXCLUDED
        push!(planned.incoming, (pred, plan))
    end
    return entered ? FloatPlan(FLOAT_PLAN_MERGE, nothing, index) : FloatPlan(FLOAT_PLAN_EXCLUDED, nothing)
end

# Whether the plan is needed: it leaves out a way that delivers another type, or it joins pieces.
function float_plan_mixed(cx::MixedFloats, plan::FloatPlan, seen::Set{Int})::Bool
    plan.mixed && return true
    if plan.kind == FLOAT_PLAN_SELECT
        first_arm, second_arm = plan.arms::Tuple{FloatPlan, FloatPlan}
        return float_plan_mixed(cx, first_arm, seen) || float_plan_mixed(cx, second_arm, seen)
    elseif plan.kind == FLOAT_PLAN_MERGE && !(plan.at in seen)
        push!(seen, plan.at)
        merge = cx.merges[plan.at]
        merge.mixed && return true
        for (_, incoming) in merge.incoming
            float_plan_mixed(cx, incoming, seen) && return true
        end
    end
    return false
end

# --- Writing it down --------------------------------------------------------------------

function position_float!(builder::IRBuilder, block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}))
    position!(builder, LLVM.before(stop === nothing ? block.terminator : stop))
    return nothing
end

function emit_float!(builder::IRBuilder, cx::MixedFloats, plan::FloatPlan, @nospecialize(ty::LLVM.LLVMType), block::LLVM.BasicBlock, @nospecialize(stop::Union{Nothing, LLVM.Instruction}))::LLVM.Value
    plan.kind == FLOAT_PLAN_VALUE && return plan.value::LLVM.Value
    plan.kind == FLOAT_PLAN_EXCLUDED && return LLVM.UndefValue(ty)
    plan.kind == FLOAT_PLAN_MERGE && return emit_float_merge!(builder, cx, cx.merges[plan.at])
    if plan.kind == FLOAT_PLAN_SELECT
        first_arm, second_arm = plan.arms::Tuple{FloatPlan, FloatPlan}
        a = emit_float!(builder, cx, first_arm, ty, block, stop)
        b = emit_float!(builder, cx, second_arm, ty, block, stop)
        position_float!(builder, block, stop)
        return select!(builder, plan.value::LLVM.Value, a, b)
    end
    position_float!(builder, block, stop)
    source = plan.value::LLVM.Value
    if plan.kind == FLOAT_PLAN_LOAD
        address = source.operands[1]
        space = address.value_type.addrspace
        bytes = plan.at ÷ 8
        if bytes != 0
            byte = LLVM.Int8Type()
            address = bitcast!(builder, address, LLVM.PointerType(byte, space))
            address = gep!(builder, byte, address, LLVM.Value[LLVM.ConstantInt(bytes)])
        end
        address = bitcast!(builder, address, LLVM.PointerType(ty, space))
        number = load!(builder, ty, address, "float.reload")
        LLVM.alignment!(number, bytes == 0 ? LLVM.alignment(source) : 1)
        for kind in ("tbaa", "alias.scope", "noalias")
            haskey(source.metadata, kind) && (number.metadata[kind] = source.metadata[kind])
        end
        return number
    end
    if plan.at != 0
        source = lshr!(builder, source, LLVM.ConstantInt(source.value_type, plan.at))
    end
    width = float_bits_width(ty)
    if float_bits_width(source.value_type) != width
        source = trunc!(builder, source, LLVM.IntType(width))
    end
    return bitcast!(builder, source, ty)
end

function emit_float_merge!(builder::IRBuilder, cx::MixedFloats, merge::FloatMerge)::LLVM.Value
    merge.phi === nothing || return merge.phi::LLVM.PHIInst
    position!(builder, LLVM.before(first(merge.block.instructions)))
    phi = phi!(builder, merge.type, "float.edge")
    merge.phi = phi
    for (pred, plan) in merge.incoming
        value = emit_float!(builder, cx, plan, merge.type, pred, nothing)
        # A PHI has one entry per edge, and a switch can have several to one block.
        for successor in pred.terminator.successors
            successor == merge.block && push!(phi.incoming, (value, pred))
        end
    end
    for pred in cx.unreached, successor in pred.terminator.successors
        successor == merge.block && push!(phi.incoming, (LLVM.UndefValue(merge.type), pred))
    end
    return phi
end

# --- Finding the reads ------------------------------------------------------------------

function is_lifetime_marker(@nospecialize(inst))::Bool
    inst isa LLVM.CallInst || return false
    callee = inst.called_operand
    callee isa LLVM.Function && LLVM.isintrinsic(callee) || return false
    return callee.intrinsic == LLVM.Intrinsic("llvm.lifetime.start") || callee.intrinsic == LLVM.Intrinsic("llvm.lifetime.end")
end

# The address that `ptr` is where it can be read: Julia selects between the slot of a union and the box
# that may hold it instead, and that box is null where the union is never boxed.
function readable_arm(@nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.Value}
    ptr isa LLVM.SelectInst && ptr.value_type.addrspace == 0 || return nothing
    _, yes, no = ptr.operands
    yes isa LLVM.PointerNull && return no
    no isa LLVM.PointerNull && return yes
    return nothing
end

# Whether `ptr` is the address of a stack slot, or of one where it can be read.
function addresses_float_slot(@nospecialize(ptr::LLVM.Value))::Bool
    ptr = pointer_cast_source(ptr)
    arm = readable_arm(ptr)
    return (arm === nothing ? ptr : pointer_cast_source(arm)) isa LLVM.AllocaInst
end

# The accesses of `slot` if they are all loads and stores of numbers, of more than one type and at
# least one of them a float, at constant places, and nothing else can address it.
function mixed_slot_accesses(slot::LLVM.AllocaInst)::Union{Nothing, Vector{FloatSlotAccess}}
    accesses = FloatSlotAccess[]
    types = LLVM.LLVMType[]
    todo = Tuple{LLVM.Value, Int}[(slot, 0)]
    while !isempty(todo)
        address, offset = pop!(todo)
        for use in address.uses
            user = use.user
            if user isa LLVM.LoadInst || user isa LLVM.StoreInst
                (user.volatile || LLVM.isatomic(user)) && return nothing
                user isa LLVM.StoreInst && user.operands[1] == address && return nothing
                ty = user isa LLVM.LoadInst ? user.value_type : (user.operands[1]).value_type
                width = float_bits_width(ty)
                0 < width <= 64 && iszero(width % 8) || return nothing
                ty in types || push!(types, ty)
                push!(accesses, FloatSlotAccess(user, slot, 8 * offset, width))
            elseif user isa LLVM.BitCastInst || readable_arm(user) == address
                push!(todo, (user, offset))
            elseif user isa LLVM.GetElementPtrInst
                root, place = get_base_and_offset(user; addrcast = false)
                root == slot && place >= 0 || return nothing
                push!(todo, (user, place))
            elseif is_lifetime_marker(user)
                push!(accesses, FloatSlotAccess(user, slot, 0, 0))
            else
                return nothing
            end
            length(accesses) <= 1024 || return nothing
        end
    end
    return length(types) >= 2 && any(is_payload_float, types) ? accesses : nothing
end

# Whether the function moves the bits of floats of two types: only then can one place hold both.
function moves_two_float_types(fn::LLVM.Function)::Bool
    found = nothing
    for bb in fn.blocks, inst in bb.instructions
        ty = nothing
        if inst isa LLVM.BitCastInst && number_bitcast(inst)
            ty = inst.value_type isa LLVM.IntegerType ? (inst.operands[1]).value_type : inst.value_type
        elseif inst isa LLVM.LoadInst
            is_payload_float(inst.value_type) && addresses_float_slot(inst.operands[1]) && (ty = inst.value_type)
        elseif inst isa LLVM.StoreInst
            stored = (inst.operands[1]).value_type
            is_payload_float(stored) && addresses_float_slot(inst.operands[2]) && (ty = stored)
        end
        ty === nothing && continue
        found === nothing || found == ty || return true
        found = ty
    end
    return false
end

function reachable_blocks!(reachable::Set{LLVM.BasicBlock}, predecessors, fn::LLVM.Function)
    todo = LLVM.BasicBlock[first(fn.blocks)]
    push!(reachable, todo[1])
    while !isempty(todo)
        block = pop!(todo)
        for successor in block.terminator.successors
            preds = get!(predecessors, successor, LLVM.BasicBlock[])
            block in preds || push!(preds, block)
            successor in reachable && continue
            push!(reachable, successor)
            push!(todo, successor)
        end
    end
    return nothing
end

# Whether anything but one branch depends on `tested` or on a value it is computed from: it then says
# something about another branch, select or merge. Most bounds checks do not.
function float_test_reused(@nospecialize(tested::LLVM.Value), depth::Int = 6)::Bool
    tested isa LLVM.PHIInst && return true
    tested isa LLVM.Instruction || return false
    count = 0
    for _ in tested.uses
        count += 1
        count >= 2 && return true
    end
    follow = select_condition_expression(tested) || tested isa LLVM.AddInst || tested isa LLVM.CallInst ||
        (tested isa LLVM.SelectInst && tested.value_type == LLVM.Int1Type())
    depth > 0 && follow || return false
    for operand in tested.operands
        float_bits_width(operand.value_type) in 1:32 && float_test_reused(operand, depth - 1) && return true
    end
    return false
end

is_byte_fact(fact::FloatTagFact)::Bool = fact.leaf.value_type == LLVM.Int8Type()

# Record, for each block that one edge alone enters, what that edge says about the values tested, if
# something else depends on them as well. Where elements are copied, also what it says about bytes.
function record_float_facts!(cx::MixedFloats, fn::LLVM.Function)
    for bb in fn.blocks
        bb in cx.reachable || continue
        preds = float_predecessors(cx, bb)
        length(preds) == 1 || continue
        term = preds[1].terminator
        tested = term isa LLVM.BrInst && LLVM.isconditional(term) ? term.condition :
            term isa LLVM.SwitchInst ? term.operands[1] : nothing
        tested === nothing && continue
        reused = float_test_reused(tested)
        reused || cx.copies !== nothing || continue
        facts = FloatTagFact[]
        learn_float_edge!(facts, preds[1], bb)
        reused || filter!(is_byte_fact, facts)
        isempty(facts) || push!(cx.anchors, (bb, facts))
    end
    return nothing
end

# Record the floats read from the bits of a merge, a select or a mixed slot, and the PHIs and selects
# they reach. Return them in program order, those they reach last, and the number of reads
# restored to a single load.
function record_float_suspects!(cx::MixedFloats, fn::LLVM.Function)::Tuple{Vector{LLVM.Value}, Int}
    order = LLVM.Value[]
    rejoined = 0
    # The integer loads, each with the first type of float it is read as, the reads of each load,
    # and the loads that are read as another type as well.
    read_as = Dict{LLVM.LoadInst, LLVM.LLVMType}()
    reads = Tuple{LLVM.LoadInst, LLVM.Value}[]
    read_twice = Set{LLVM.LoadInst}()
    for bb in fn.blocks
        bb in cx.reachable || continue
        for inst in bb.instructions
            if inst isa LLVM.BitCastInst && is_payload_float(inst.value_type) && number_bitcast(inst)
                bits = FloatBits[]
                float_bits!(bits, cx, inst, 0, float_bits_width(inst.value_type))
                suspect = length(bits) > 1
                for run in bits
                    source = run.source
                    suspect |= run.kind == FLOAT_BITS_SLOT || source isa LLVM.PHIInst || source isa LLVM.SelectInst
                    # The bits of the other type, which LLVM may compute before the tag is tested.
                    suspect |= source isa LLVM.Value && is_payload_float(source.value_type) && source.value_type != inst.value_type
                    source isa LLVM.LoadInst || continue
                    # A choice of Float32 or Float64 can rejoin two halves of the double
                    # (or), or discard the upper bits of a previous iteration (trunc).
                    # In either case one run covering the original load in order means
                    # the cast can use it directly. No second read, and no derivative
                    # for half a double or for the unused bits carried around the loop.
                    input = inst.operands[1]
                    if input isa Union{LLVM.OrInst, LLVM.TruncInst} && length(bits) == 1 && run.kind == FLOAT_BITS_VALUE &&
                            run.from == 0 && source.value_type == input.value_type
                        LLVM.API.LLVMSetOperand(inst, 0, source)
                        rejoined += 1
                    end
                    push!(reads, (source, inst))
                    get!(read_as, source, inst.value_type) == inst.value_type || push!(read_twice, source)
                end
                suspect || continue
            else
                inst isa LLVM.LoadInst && is_payload_float(inst.value_type) && haskey(cx.slot_loads, inst) || continue
                push!(cx.memory_reads, inst)
            end
            push!(cx.suspects, inst)
            push!(order, inst)
        end
    end
    for (load, inst) in reads
        load in read_twice || continue
        push!(cx.memory_reads, inst)
        inst in cx.suspects && continue
        push!(cx.suspects, inst)
        push!(order, inst)
    end
    index = 0
    while index < length(order)
        index += 1
        for use in order[index].uses
            user = use.user
            user isa LLVM.PHIInst || user isa LLVM.SelectInst || continue
            user in cx.suspects && continue
            push!(cx.suspects, user)
            push!(order, user)
        end
    end
    return order, rejoined
end

# What holds where `user`, which reads `read`, has an effect, or `nothing` if it never has one. LLVM
# converts a member, or adds it, before the select or the branch that decides whether the result is
# used. A product is not looked through: its derivative multiplies by the member, used or not.
function float_facts_of_use(cx::MixedFloats, @nospecialize(read::LLVM.Value), user::LLVM.Instruction)::Union{Nothing, Vector{FloatTagFact}}
    facts = float_facts_in(cx, user.parent)
    value = read
    for _ in 1:4
        if user isa LLVM.SelectInst
            condition, yes, no = user.operands
            (yes == value) != (no == value) && condition != value && condition.value_type == LLVM.Int1Type() || return facts
            facts = copy(facts)
            return learn_float_fact!(facts, condition, LLVM.ConstantInt(true), yes == value) ? facts : nothing
        elseif user isa LLVM.PHIInst
            from = nothing
            for (incoming, pred) in user.incoming
                incoming == value || continue
                from === nothing || return facts
                from = pred
            end
            from === nothing && return facts
            from in cx.reachable || return nothing
            across = copy(facts)
            for fact in float_facts_in(cx, from)
                push_float_fact!(across, fact)
            end
            return learn_float_edge!(across, from, user.parent) ? across : nothing
        end
        user isa Union{LLVM.FPExtInst, LLVM.FPTruncInst, LLVM.FNegInst, LLVM.FAddInst, LLVM.FSubInst} || return facts
        uses = collect(user.uses)
        length(uses) == 1 || return facts
        value = user
        user = uses[1].user::LLVM.Instruction
    end
    return facts
end

# Plan a value of type `ty` with these bits for `stop` in `block`, where `facts` hold.
function plan_float_use(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType), block::LLVM.BasicBlock, stop::LLVM.Instruction, facts::Vector{FloatTagFact})::Union{Nothing, FloatPlan}
    plan = plan_float(cx, bits, ty, block, stop, facts, 48)
    plan === nothing || return plan
    # LLVM may keep a block that no way around a loop leads to.
    allow_float_work!(cx)
    return float_facts_possible(cx, facts) ? nothing : FloatPlan(FLOAT_PLAN_EXCLUDED, nothing)
end

# Whether every input fits the requested type, and whether any input proves it. A constant
# reconstructed from bits fits every type of its width. A back edge adds no evidence either.
function float_plan_sources(cx::MixedFloats, plan::FloatPlan, seen::Set{Int}, loads::Bool = false)::Tuple{Bool, Bool}
    plan.kind == FLOAT_PLAN_VALUE && return (true, !(plan.value isa LLVM.Constant))
    plan.kind == FLOAT_PLAN_EXCLUDED && return (true, false)
    loads && plan.kind == FLOAT_PLAN_LOAD && return (true, true)
    if plan.kind == FLOAT_PLAN_SELECT
        first_arm, second_arm = plan.arms::Tuple{FloatPlan, FloatPlan}
        valid, first_float = float_plan_sources(cx, first_arm, seen, loads)
        valid || return (false, false)
        valid, second_float = float_plan_sources(cx, second_arm, seen, loads)
        return (valid, first_float || second_float)
    elseif plan.kind == FLOAT_PLAN_MERGE
        plan.at in seen && return (true, false)
        push!(seen, plan.at)
        has_float = false
        for (_, incoming) in cx.merges[plan.at].incoming
            valid, typed = float_plan_sources(cx, incoming, seen, loads)
            valid || return (false, false)
            has_float |= typed
        end
        return (true, has_float)
    end
    return (false, false)
end

# LLVM also stores a member as the integer with its bits. Give each such store of a value that may
# be of either type the bits of the float that the branches before it prove it is.
function split_mixed_float_stores!(builder::IRBuilder, cx::MixedFloats, fn::LLVM.Function)::Int
    stores = LLVM.StoreInst[]
    for bb in fn.blocks
        bb in cx.reachable || continue
        for inst in bb.instructions
            inst isa LLVM.StoreInst && !is_float_slot_access(cx, inst) && push!(stores, inst)
        end
    end
    changed = 0
    for store in stores
        stored = store.operands[1]
        stored.value_type isa LLVM.IntegerType || continue
        width = float_bits_width(stored.value_type)
        ty = width == 16 ? LLVM.HalfType() : width == 32 ? LLVM.FloatType() : width == 64 ? LLVM.DoubleType() : nothing
        ty === nothing && continue
        allow_float_work!(cx)
        bits = FloatBits[]
        float_bits!(bits, cx, stored, 0, width)
        unlike_float(cx, bits, ty) && constant_float(bits, ty) === nothing || continue
        block = store.parent
        plan = plan_float_use(cx, bits, ty, block, store, float_facts_in(cx, block))
        plan === nothing && continue
        # A store that is never reached has no effect on the memory, only on its type.
        if plan.kind != FLOAT_PLAN_EXCLUDED
            float_plan_mixed(cx, plan, Set{Int}()) || continue
            # An integer index such as a PHI of 1 and 2 also has several runs of bits:
            # the changing low bits and the known zeros. Require a float on some path.
            valid, has_float = float_plan_sources(cx, plan, Set{Int}())
            valid && has_float || continue
        end
        value = emit_float!(builder, cx, plan, ty, block, store)
        position!(builder, LLVM.before(store))
        LLVM.API.LLVMSetOperand(store, 0, bitcast!(builder, value, stored.value_type))
        changed += 1
    end
    return changed
end

function split_mixed_float_reads!(cx::MixedFloats, fn::LLVM.Function)::Int
    order, changed = record_float_suspects!(cx, fn)
    record_float_facts!(cx, fn)
    @dispose builder = IRBuilder() begin
        for read in order, use in collect(read.uses)
            user = use.user
            user isa LLVM.Instruction && !(user in cx.suspects) || continue
            block = user.parent::LLVM.BasicBlock
            block in cx.reachable || continue
            # The integers this gives are followed from where they are read as floats again.
            user isa LLVM.BitCastInst && user.value_type isa LLVM.IntegerType && continue
            ty = read.value_type
            allow_float_work!(cx)
            bits = FloatBits[]
            float_bits!(bits, cx, read, 0, float_bits_width(ty))
            facts = float_facts_of_use(cx, read, user)
            facts === nothing && continue
            plan = plan_float_use(cx, bits, ty, block, user, facts)
            plan === nothing && continue
            # Taking the same bits of a loaded integer once more would change nothing.
            again = read in cx.memory_reads && !float_plan_sliced(cx, plan, Set{Int}())
            needed = again || float_plan_mixed(cx, plan, Set{Int}()) ||
                (plan.kind == FLOAT_PLAN_EXCLUDED && unlike_float(cx, bits, ty))
            needed || continue
            value = emit_float!(builder, cx, plan, ty, block, user)
            for index in 1:length(user.operands)
                user.operands[index] == read || continue
                LLVM.API.LLVMSetOperand(user, index - 1, value)
                changed += 1
            end
        end
        changed += split_mixed_float_stores!(builder, cx, fn)
    end
    return changed
end

# Remove the slots that are only written now, from `slots` as well. Type analysis would still find
# two types in them. Returns whether there were any.
function erase_written_float_slots!(fn::LLVM.Function, slots::Set{LLVM.AllocaInst})::Bool
    written = Vector{LLVM.Instruction}[]
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.AllocaInst && inst in slots || continue
        users = LLVM.Instruction[inst]
        index = 0
        read = false
        while index < length(users)
            index += 1
            users[index] isa LLVM.StoreInst && continue
            for use in users[index].uses
                read |= use.user isa LLVM.LoadInst
                use.user in users || push!(users, use.user)
            end
        end
        read || push!(written, users)
    end
    for users in written
        delete!(slots, users[1])
        while !isempty(users)
            progress = false
            for index in length(users):-1:1
                isempty(users[index].uses) || continue
                LLVM.erase!(users[index])
                deleteat!(users, index)
                progress = true
            end
            progress || break
        end
    end
    return !isempty(written)
end

# LLVM 20 joins two flags before it tests them. Test each of them, and join the outcomes: the low bit
# of `a & b` or `a | b` is that of the low bits of `a` and `b`.
function test_joined_flags_apart!(fn::LLVM.Function)
    joined = LLVM.TruncInst[]
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.TruncInst && inst.value_type == LLVM.Int1Type() && push!(joined, inst)
    end
    @dispose builder = IRBuilder() begin
        while !isempty(joined)
            inst = pop!(joined)
            flags = inst.operands[1]
            flags isa LLVM.AndInst || flags isa LLVM.OrInst || continue
            a, b = flags.operands
            # Joined with a constant, or with itself, it is a test of one flag.
            (a isa LLVM.ConstantInt || b isa LLVM.ConstantInt || a == b) && continue
            position!(builder, LLVM.before(inst))
            first_flag = trunc!(builder, a, LLVM.Int1Type())
            second_flag = trunc!(builder, b, LLVM.Int1Type())
            both = flags isa LLVM.AndInst ? and!(builder, first_flag, second_flag) : or!(builder, first_flag, second_flag)
            LLVM.replace_uses!(inst, both)
            LLVM.erase!(inst)
            first_flag isa LLVM.TruncInst && push!(joined, first_flag)
            second_flag isa LLVM.TruncInst && push!(joined, second_flag)
        end
    end
    return nothing
end

# --- Tests of a returned type index -----------------------------------------------------

# The part of the joined test `condition` of `block` that tests a returned type index, if the other
# part never changes the outcome there: it follows from this one.
function deciding_tag_test(cx::MixedFloats, @nospecialize(condition::LLVM.Value), block::LLVM.BasicBlock, slots)::Union{Nothing, LLVM.Value}
    joined = condition isa LLVM.AndInst
    joined || condition isa LLVM.OrInst || return nothing
    condition.value_type == LLVM.Int1Type() || return nothing
    a, b = condition.operands
    yes = LLVM.ConstantInt(true)
    for (test, other) in ((a, b), (b, a))
        union_tag_leaf(test, slots) === nothing && continue
        # The other part matters where this one alone would come out as `joined`, and it does not.
        facts = copy(float_facts_in(cx, block))
        allow_float_work!(cx)
        possible = learn_float_fact!(facts, test, yes, joined) && learn_float_fact!(facts, other, yes, !joined) &&
            settle_float_facts!(facts) && float_facts_possible(cx, facts)
        possible || return test
    end
    return nothing
end

# Julia joins the test of a returned type index with one of the running total's type. Where the index
# alone decides, as the types of the total exclude each other, test the index alone: each read of the
# returned union then follows a test that names its member.
function test_returned_tags_alone!(fn::LLVM.Function, slots, domains)::Int
    calls = false
    for bb in fn.blocks, inst in bb.instructions
        calls |= inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function && haskey(slots, inst.called_operand)
    end
    calls || return 0
    test_joined_flags_apart!(fn)
    branches = LLVM.BrInst[]
    for bb in fn.blocks
        term = bb.terminator
        term isa LLVM.BrInst && LLVM.isconditional(term) || continue
        condition = term.condition
        condition isa LLVM.AndInst || condition isa LLVM.OrInst || continue
        a, b = condition.operands
        (union_tag_leaf(a, slots) === nothing) == (union_tag_leaf(b, slots) === nothing) || push!(branches, term)
    end
    isempty(branches) && return 0
    reachable = Set{LLVM.BasicBlock}()
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    reachable_blocks!(reachable, predecessors, fn)
    tree = LLVM.DomTree(fn)
    accesses = Dict{LLVM.BasicBlock, Vector{FloatSlotAccess}}()
    cx = MixedFloats(tree, reachable, predecessors, accesses, Dict{LLVM.LoadInst, FloatSlotAccess}(), domains)
    record_float_facts!(cx, fn)
    changed = 0
    for branch in branches
        branch.parent in reachable || continue
        test = deciding_tag_test(cx, branch.condition, branch.parent, slots)
        test === nothing && continue
        branch.condition = test
        changed += 1
    end
    dispose(tree)
    return changed
end

function split_mixed_float_payloads!(fn::LLVM.Function)::Int
    moves_two_float_types(fn) || return 0
    test_joined_flags_apart!(fn)
    # Every edge between two blocks that have others gets a block, where a member can be read from
    # memory on that edge alone.
    run!(BreakCriticalEdgesPass(), fn)
    reachable = Set{LLVM.BasicBlock}()
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    reachable_blocks!(reachable, predecessors, fn)
    slots = Set{LLVM.AllocaInst}()
    found = Dict{LLVM.Instruction, FloatSlotAccess}()
    slot_loads = Dict{LLVM.LoadInst, FloatSlotAccess}()
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.AllocaInst || continue
        accesses = mixed_slot_accesses(inst)
        accesses === nothing && continue
        push!(slots, inst)
        for access in accesses
            found[access.inst] = access
            access.inst isa LLVM.LoadInst && (slot_loads[access.inst] = access)
        end
    end
    ordered = Dict{LLVM.BasicBlock, Vector{FloatSlotAccess}}()
    if !isempty(found)
        for bb in fn.blocks, inst in bb.instructions
            haskey(found, inst) && push!(get!(ordered, bb, FloatSlotAccess[]), found[inst])
        end
    end
    tree = LLVM.DomTree(fn)
    domains = Dict{LLVM.Value, Union{Nothing, Vector{LLVM.ConstantInt}}}()
    cx = MixedFloats(tree, reachable, predecessors, ordered, slot_loads, domains)
    changed = split_mixed_float_reads!(cx, fn)
    dispose(tree)
    if changed != 0
        # The integer PHIs of a loop use each other: only their lack of an effect shows they are dead.
        # They may be all that reads one slot and all that is written to the next.
        run!(ADCEPass(), fn)
        while erase_written_float_slots!(fn, slots)
            run!(ADCEPass(), fn)
        end
    end
    return changed
end

# --- Arrays that hold both --------------------------------------------------------------

# The arrays (each an object and an offset into it) that a data pointer `data` may be loaded from: one
# for a load, several for a merge of loads on several paths. `nothing` if it may be something else.
function arrays_of_data(@nospecialize(data::LLVM.Value))::Union{Nothing, Vector{Tuple{LLVM.Value, Int}}}
    arrays = Tuple{LLVM.Value, Int}[]
    todo = LLVM.Value[data]
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        value = pop!(todo)
        if value isa LLVM.PHIInst && length(seen) <= 64
            for (incoming, _) in value.incoming
                incoming in seen && continue
                push!(seen, incoming)
                push!(todo, incoming)
            end
            continue
        end
        value isa LLVM.LoadInst && !value.volatile && !LLVM.isatomic(value) || return nothing
        from = get_base_and_offset(value.operands[1])
        from in arrays || push!(arrays, from)
    end
    return arrays
end

# The array whose data pointer `data` is. A merge of loads from several objects, such as an array's
# memory that each path has loaded for itself, stands for its own array. `nothing` if `data` is
# something else.
function array_of_data(@nospecialize(data::LLVM.Value))::Union{Nothing, Tuple{LLVM.Value, Int}}
    arrays = arrays_of_data(data)
    (arrays === nothing || isempty(arrays)) && return nothing
    return length(arrays) == 1 ? arrays[1] : (data, 0)
end

# Whether `array` stands for a merge of data pointers. An object that is itself a merge has an address
# space of its own.
is_merged_array(array::Tuple{LLVM.Value, Int}) = array[1] isa LLVM.PHIInst && !(array[1].value_type.addrspace in (10, 11, 12))

# The array whose element or data `address` is, computed through casts and indexing, if the elements
# may be of several bits types. In any other array two types of float in one place are the same bytes
# read as both, which has no derivative.
function union_array_of(@nospecialize(address::LLVM.Value), enzyme_ctx::EnzymeContext)::Union{Nothing, Tuple{LLVM.Value, Int}}
    while address isa LLVM.GetElementPtrInst || address isa LLVM.BitCastInst
        address = address.operands[1]
    end
    T = boxed_storage_type(address, enzyme_ctx)
    T === nothing && return nothing
    eltype(T) isa Union && Base.isbitsunion(eltype(T)) || return nothing
    return array_of_data(address isa LLVM.CallInst ? address.arguments[2] : address)
end

# The elements of an array that may be floats of several types. Nothing here may be of a type unknown
# to Julia: a package that adds methods to `==` or `convert` would then discard the compiler's code.
struct UnionFloatElements
    # By the byte that says which member an element is: the type of a float, `Int8Type()` for all
    # members that are integers, or `nothing` for a member that is neither.
    members::Vector{Union{Nothing, LLVM.LLVMType}}
    # The bytes from one element to the next.
    size::Int
end

# The elements of the array that `address` points into. `nothing` if it does not point into one, or
# if at most one type of float is among them.
function union_float_elements(@nospecialize(address::LLVM.Value), enzyme_ctx::EnzymeContext)::Union{Nothing, UnionFloatElements}
    address.value_type isa LLVM.PointerType && address.value_type.addrspace == 13 || return nothing
    union_array_of(address, enzyme_ctx) === nothing && return nothing
    while address isa LLVM.GetElementPtrInst || address isa LLVM.BitCastInst
        address = address.operands[1]
    end
    T = boxed_storage_type(address, enzyme_ctx)
    found = UnionSlotMembers(Any[], Union{Nothing, LLVM.LLVMType}[], true, false)
    for_each_uniontype_small(found, eltype(T))
    elements = UnionFloatElements(Union{Nothing, LLVM.LLVMType}[], Base.elsize(T)::Int)
    floats = 0
    for (member, layout) in zip(found.types, found.layouts)
        if layout !== nothing && is_payload_float(layout)
            push!(elements.members, layout)
            floats += 1
        else
            push!(elements.members, isprimitivetype(member) && !(member <: AbstractFloat) ? LLVM.Int8Type() : nothing)
        end
    end
    return floats >= 2 ? elements : nothing
end

# Add `scale` times `index` to the sum `terms` of values with their factors. Returns the constant part.
function add_index_terms!(terms::Dict{LLVM.Value, Int}, @nospecialize(index::LLVM.Value), scale::Int, depth::Int = 4)::Int
    index isa LLVM.ConstantInt && return scale * convert(Int, index)
    if index isa LLVM.AddInst && depth > 0
        return add_index_terms!(terms, index.operands[1], scale, depth - 1) + add_index_terms!(terms, index.operands[2], scale, depth - 1)
    elseif index isa LLVM.ShlInst && index.operands[2] isa LLVM.ConstantInt && depth > 0
        return add_index_terms!(terms, index.operands[1], scale << convert(Int, index.operands[2]), depth - 1)
    end
    terms[index] = get(terms, index, 0) + scale
    return 0
end

# How many bytes `address` is from the data pointer it is computed from: `terms` and the constant that
# is returned. `nothing` if that cannot be told.
function address_terms!(terms::Dict{LLVM.Value, Int}, @nospecialize(address::LLVM.Value), dl)::Union{Nothing, Int}
    fixed = 0
    while address isa LLVM.GetElementPtrInst || address isa LLVM.BitCastInst
        if address isa LLVM.GetElementPtrInst
            ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(address))
            for at in 2:length(address.operands)
                if at > 2
                    ty isa LLVM.ArrayType || return nothing
                    ty = ty.element_type
                end
                fixed += add_index_terms!(terms, address.operands[at], Int(LLVM.abi_size(dl, ty)))
            end
        end
        address = address.operands[1]
    end
    return fixed
end

# Whether `value` is a size that `object`, an array or its memory, records: a field of it, or on Julia
# 1.10 the difference of two.
function array_size_field(@nospecialize(value::LLVM.Value), @nospecialize(object::LLVM.Value), depth::Int = 4)::Bool
    if value isa LLVM.LoadInst
        return value.value_type isa LLVM.IntegerType && !value.volatile && get_base_and_offset(value.operands[1])[1] == object
    end
    depth > 0 || return false
    if value isa LLVM.ZExtInst || value isa LLVM.SExtInst
        return array_size_field(value.operands[1], object, depth - 1)
    elseif value isa LLVM.SubInst
        return array_size_field(value.operands[1], object, depth - 1) && array_size_field(value.operands[2], object, depth - 1)
    elseif value isa LLVM.PHIInst
        for (incoming, _) in value.incoming
            array_size_field(incoming, object, depth - 1) || return false
        end
        return true
    end
    return false
end

# Whether `value` is a size of `array`, as `array_of_data` tells it. Where that is a merge of data
# pointers from several objects, the size must come with them: merged in the same block, and on each
# path a size of the array there.
function is_array_size(@nospecialize(value::LLVM.Value), array::Tuple{LLVM.Value, Int}, depth::Int = 4)::Bool
    data = array[1]
    is_merged_array(array) || return array_size_field(value, data)
    depth > 0 && value isa LLVM.PHIInst && data isa LLVM.PHIInst || return false
    (value.parent::LLVM.BasicBlock) == (data.parent::LLVM.BasicBlock) || return false
    for (incoming, from) in data.incoming
        size = nothing
        for (candidate, block) in value.incoming
            block == from && (size = candidate)
        end
        size === nothing && return false
        incoming == data && size == value && continue
        source = array_of_data(incoming)
        source !== nothing && is_array_size(size, source, depth - 1) || return false
    end
    return true
end

# The length that the function itself gives a new array memory `object`, whose first field it is.
function stored_array_length(@nospecialize(object::LLVM.Value))::Union{Nothing, LLVM.Value}
    called_function_name(object) in UNCHECKED_MEMORY_ALLOCATORS || return nothing
    found = nothing
    todo = LLVM.Value[object]
    seen = 0
    while !isempty(todo)
        pointer = pop!(todo)
        for use in pointer.uses
            (seen += 1) > 256 && return nothing
            user = use.user
            if user isa LLVM.AddrSpaceCastInst || user isa LLVM.BitCastInst
                push!(todo, user)
            elseif user isa LLVM.StoreInst && user.operands[2] == pointer
                found === nothing || return nothing
                found = user.operands[1]
            end
        end
    end
    return found !== nothing && found.value_type == LLVM.Int64Type() ? found : nothing
end

# Whether the byte that `of_tag` and `tag_at` count to belongs to the element `of_element` and
# `element_at` count to, once the bytes of all elements, `of_length` and `length_at`, are taken off.
function counts_same_element(of_tag, tag_at::Int, of_element, element_at::Int, of_length, length_at::Int, size::Int)::Bool
    (tag_at - length_at) * size == element_at || return false
    for terms in (of_tag, of_element, of_length), index in keys(terms)
        (get(of_tag, index, 0) - get(of_length, index, 0)) * size == get(of_element, index, 0) || return false
    end
    return true
end

# Whether `tag` is the address of the byte that says which member the element at `address` is, in an
# array with elements of `size` bytes: the bytes follow the elements, one for each.
function tags_element(@nospecialize(tag::LLVM.Value), @nospecialize(address::LLVM.Value), size::Int, enzyme_ctx::EnzymeContext, dl)::Bool
    tag.value_type isa LLVM.PointerType && tag.value_type.addrspace == 13 || return false
    array = union_array_of(address, enzyme_ctx)
    array === nothing && return false
    union_array_of(tag, enzyme_ctx) == array || return false
    of_tag, of_element = Dict{LLVM.Value, Int}(), Dict{LLVM.Value, Int}()
    tag_at, element_at = address_terms!(of_tag, tag, dl), address_terms!(of_element, address, dl)
    (tag_at === nothing || element_at === nothing) && return false
    stored = stored_array_length(array[1])
    if stored !== nothing
        of_length = Dict{LLVM.Value, Int}()
        length_at = add_index_terms!(of_length, stored, size)
        counts_same_element(of_tag, tag_at, of_element, element_at, of_length, length_at, size) && return true
    end
    tag_at * size == element_at || return false
    for (index, scale) in of_element
        haskey(of_tag, index) && of_tag[index] * size == scale || return false
        delete!(of_tag, index)
    end
    # What is left must be the elements before the first of the bytes, or this is the byte of another
    # element. On Julia 1.10, an array may start with unused elements, each with a byte: a field of 32
    # bits says how many.
    elements = false
    for (index, scale) in of_tag
        is_array_size(index, array) || return false
        if scale == size
            elements && return false
            elements = true
        else
            scale == 1 && (index isa LLVM.SExtInst || index isa LLVM.ZExtInst) || return false
        end
    end
    return elements
end

# Whether `address`, in an array with elements that may be floats of several types, is that of a whole
# element.
function starts_element(@nospecialize(address::LLVM.Value), enzyme_ctx::EnzymeContext, dl)::Bool
    elements = union_float_elements(address, enzyme_ctx)
    elements === nothing && return true
    terms = Dict{LLVM.Value, Int}()
    fixed = address_terms!(terms, address, dl)
    fixed !== nothing && iszero(fixed % elements.size) || return false
    for (index, scale) in terms
        is_multiple_of(index, elements.size, scale) || iszero(scale % elements.size) || return false
    end
    return true
end

# The member that `store` writes, as the byte stored beside it in the same block says.
function stored_float_member(store::LLVM.StoreInst, elements::UnionFloatElements, enzyme_ctx::EnzymeContext, dl)::Union{Nothing, LLVM.LLVMType}
    members = elements.members
    found = nothing
    for inst in store.parent.instructions
        inst isa LLVM.StoreInst && (inst.operands[1]).value_type == LLVM.Int8Type() || continue
        tags_element(inst.operands[2], store.operands[2], elements.size, enzyme_ctx, dl) || continue
        tag = inst.operands[1]
        tag isa LLVM.ConstantInt || return nothing
        index = convert(Int, tag) + 1
        index in 1:length(members) || return nothing
        member = members[index]
        member === nothing && return nothing
        found === nothing || found == member || return nothing
        found = member
    end
    return found
end

# The member that `load` reads, as far as `facts` about the byte read beside it say.
function loaded_float_member(cx::MixedFloats, load::LLVM.LoadInst, facts::Vector{FloatTagFact}, enzyme_ctx::EnzymeContext, dl)::Union{Nothing, LLVM.LLVMType}
    elements = union_float_elements(load.operands[1], enzyme_ctx)
    elements === nothing && return nothing
    for fact in facts
        tag = fact.leaf
        tag isa LLVM.LoadInst && tag.value_type == LLVM.Int8Type() || continue
        tags_element(tag.operands[1], load.operands[1], elements.size, enzyme_ctx, dl) || continue
        can_read_again(cx, tag, load.parent, load) || can_read_again(cx, load, tag.parent, tag) || continue
        found = nothing
        for (index, member) in enumerate(elements.members)
            constant = LLVM.ConstantInt(LLVM.Int8Type(), index - 1)
            possible = true
            for other in facts
                possible &= other.leaf !== tag || !isempty(other.others) || float_fact_at(other, constant) !== false
            end
            possible || continue
            member === nothing && return nothing
            found === nothing || found == member || return nothing
            found = member
        end
        return found
    end
    return nothing
end

# Whether these bits, all of them loaded, are the whole of a float of type `ty`.
function copied_bits_have_type(cx::MixedFloats, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType), facts::Vector{FloatTagFact})::Bool
    enzyme_ctx = cx.copies::EnzymeContext
    source = bits[1].source::LLVM.LoadInst
    bits[1].from == 0 || return false
    if union_float_elements(source.operands[1], enzyme_ctx) !== nothing
        member = loaded_float_member(cx, source, facts, enzyme_ctx, LLVM.datalayout(source.parent.parent.parent))
        return member !== nothing && member == ty
    end
    # No byte is known to say what other memory holds. A part of a number is not one itself.
    for run in bits
        run.from == 0 && run.len == float_bits_width((run.source::LLVM.Value).value_type) || return false
    end
    return true
end

# Whether an instruction only moves, joins or chooses between the bits of its operands.
function carries_float_bits(@nospecialize(value::LLVM.Value))::Bool
    return value isa LLVM.SelectInst || value isa LLVM.BitCastInst || value isa LLVM.TruncInst || value isa LLVM.ZExtInst ||
        value isa LLVM.OrInst || value isa LLVM.AndInst || value isa LLVM.ShlInst || value isa LLVM.LShrInst
end

# The operands of such an instruction whose bits it passes on.
float_bit_inputs(value::LLVM.Instruction) = value isa LLVM.SelectInst ? value.operands[2:3] : value.operands

# Where in its block the number that `store` stores can be read as a float: after what its bits are
# computed from, and before the next write to memory, which may be to the element they come from.
function copied_float_place(store::LLVM.StoreInst)::LLVM.Instruction
    needed = Set{LLVM.Instruction}()
    todo = LLVM.Value[store.operands[1]]
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        value = pop!(todo)
        value isa LLVM.Instruction && value.parent == store.parent && !(value isa LLVM.PHIInst) || continue
        if !carries_float_bits(value)
            push!(needed, value)
            continue
        end
        if value isa LLVM.SelectInst
            condition = value.operands[1]
            condition isa LLVM.Instruction && condition.parent == store.parent && push!(needed, condition)
        end
        for input in float_bit_inputs(value)
            input in seen && continue
            push!(seen, input)
            push!(todo, input)
        end
    end
    stop = nothing
    for inst in store.parent.instructions
        inst == store && break
        if inst in needed
            stop = nothing
        elseif stop === nothing && root_path_may_write(inst)
            stop = inst
        end
    end
    return stop === nothing ? store : stop
end

# Whether an integer is, on some path, computed from an element that may be a float of several types.
function reads_float_element(@nospecialize(value::LLVM.Value), enzyme_ctx::EnzymeContext)::Bool
    todo = LLVM.Value[value]
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        value = pop!(todo)
        if value isa LLVM.LoadInst
            # A byte says which type an element is.
            float_bits_width(value.value_type) >= 16 && union_float_elements(value.operands[1], enzyme_ctx) !== nothing && return true
        elseif carries_float_bits(value) || value isa LLVM.PHIInst || value isa LLVM.FreezeInst
            for input in (value isa LLVM.PHIInst || value isa LLVM.FreezeInst ? value.operands : float_bit_inputs(value))
                input isa LLVM.Instruction && input.value_type isa LLVM.IntegerType && !(input in seen) || continue
                # Without following them all there is no telling.
                length(seen) < 256 || return true
                push!(seen, input)
                push!(todo, input)
            end
        end
    end
    return false
end

# The bits of floats that `store` copies as an integer to or from such an array. A store of a constant
# copies none.
function copied_element_bits(cx::MixedFloats, store::LLVM.StoreInst, enzyme_ctx::EnzymeContext)::Union{Nothing, Vector{FloatBits}}
    stored = store.operands[1]
    stored.value_type isa LLVM.IntegerType && float_bits_width(stored.value_type) in (16, 32, 64) || return nothing
    bits = FloatBits[]
    float_bits!(bits, cx, stored, 0, float_bits_width(stored.value_type))
    if length(bits) == 1 && bits[1].kind == FLOAT_BITS_VALUE
        # A float whose bits are stored as an integer has a type.
        source = bits[1].source::LLVM.Value
        is_payload_float(source.value_type) && bits[1].len == float_bits_width(source.value_type) && return nothing
    end
    for run in bits
        (run.kind == FLOAT_BITS_CONSTANT || run.kind == FLOAT_BITS_UNDEF) && continue
        union_float_elements(store.operands[2], enzyme_ctx) === nothing || return bits
        return reads_float_element(stored, enzyme_ctx) ? bits : nothing
    end
    return nothing
end

# Julia copies an element of such an array as the integer with its bits, on a path of its own for each
# type. Without a type for it, Enzyme takes the copy for a pointer and loses its derivative. Read and
# store it as the float it is. Returns the number of copies this can be done for, and does it if
# `change`, and the number of those whose type is not known.
function split_float_element_copies!(fn::LLVM.Function, enzyme_ctx::EnzymeContext, change::Bool)::Tuple{Int, Int}
    touches = false
    for bb in fn.blocks, inst in bb.instructions
        address = inst isa LLVM.LoadInst ? inst.operands[1] : inst isa LLVM.StoreInst ? inst.operands[2] : continue
        ty = inst isa LLVM.LoadInst ? inst.value_type : (inst.operands[1]).value_type
        ty isa LLVM.IntegerType && float_bits_width(ty) in (16, 32, 64) || continue
        touches |= union_float_elements(address, enzyme_ctx) !== nothing
        touches && break
    end
    touches || return 0, 0
    run!(BreakCriticalEdgesPass(), fn)
    dl = LLVM.datalayout(fn.parent)
    reachable = Set{LLVM.BasicBlock}()
    predecessors = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    reachable_blocks!(reachable, predecessors, fn)
    tree = LLVM.DomTree(fn)
    accesses = Dict{LLVM.BasicBlock, Vector{FloatSlotAccess}}()
    domains = Dict{LLVM.Value, Union{Nothing, Vector{LLVM.ConstantInt}}}()
    cx = MixedFloats(tree, reachable, predecessors, accesses, Dict{LLVM.LoadInst, FloatSlotAccess}(), domains, enzyme_ctx)
    record_float_facts!(cx, fn)
    left = 0
    copies = Tuple{LLVM.StoreInst, Vector{FloatBits}}[]
    for bb in fn.blocks
        bb in reachable || continue
        for inst in bb.instructions
            inst isa LLVM.StoreInst || continue
            bits = copied_element_bits(cx, inst, enzyme_ctx)
            bits === nothing && continue
            if inst.volatile || LLVM.isatomic(inst)
                left += 1
            else
                push!(copies, (inst, bits))
            end
        end
    end
    found = 0
    copied = Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}()
    types = Union{Nothing, LLVM.LLVMType}[]
    for (store, bits) in copies
        push!(types, copied_element_type(cx, store, bits, enzyme_ctx, dl))
    end
    places = float_types_elsewhere(fn, copies, types, enzyme_ctx)
    @dispose builder = IRBuilder() begin
        for ((store, bits), ty) in zip(copies, types)
            ty isa LLVM.IntegerType && continue
            plan = nothing
            if ty !== nothing && has_one_float_type(store, ty, enzyme_ctx) && !shares_float_place(places, store, enzyme_ctx)
                plan = plan_element_copy(cx, store, bits, ty)
            end
            if plan === nothing
                left += 1
                continue
            end
            found += 1
            if change
                type_element_copy!(builder, cx, store, plan, ty)
            else
                add_copied_type!(copied, store.operands[2], ty, enzyme_ctx)
                add_planned_types!(copied, cx, plan, Set{Int}(), ty, enzyme_ctx)
            end
        end
    end
    dispose(tree)
    if !isempty(copied)
        accesses = float_element_accesses!(copied, fn, enzyme_ctx)
        # The copies would only add types that then share an address.
        can_separate_elements(fn, accesses, copied, enzyme_ctx) || return 0, left + found
    end
    change && found != 0 && run!(ADCEPass(), fn)
    return found, left
end

# Count a float of type `ty` at `address` among those of its array.
function add_copied_type!(types::Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}, @nospecialize(address::LLVM.Value), @nospecialize(ty::LLVM.LLVMType), enzyme_ctx::EnzymeContext)
    union_float_elements(address, enzyme_ctx) === nothing && return
    array = union_array_of(address, enzyme_ctx)
    array === nothing || push!(get!(Set{LLVM.LLVMType}, types, array), ty)
    return
end

# The type of the element that `store` copies: that of a float, an integer type for a member that is an
# integer, which needs none, or `nothing` where it is not known.
function copied_element_type(cx::MixedFloats, store::LLVM.StoreInst, bits::Vector{FloatBits}, enzyme_ctx::EnzymeContext, dl)::Union{Nothing, LLVM.LLVMType}
    elements = union_float_elements(store.operands[2], enzyme_ctx)
    elements === nothing || return stored_float_member(store, elements, enzyme_ctx, dl)
    source = bits[1].source
    source isa LLVM.LoadInst || return nothing
    return loaded_float_member(cx, source, float_facts_in(cx, store.parent), enzyme_ctx, dl)
end

# The types of float that reach each place in memory that is not an element of such an array, once
# the copies have theirs. One place with two of them stops Enzyme.
function float_types_elsewhere(fn::LLVM.Function, copies, types::Vector{Union{Nothing, LLVM.LLVMType}}, enzyme_ctx::EnzymeContext)
    places = Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}()
    for ((store, _), ty) in zip(copies, types)
        ty !== nothing && is_payload_float(ty) && union_float_elements(store.operands[2], enzyme_ctx) === nothing || continue
        push!(get!(Set{LLVM.LLVMType}, places, get_base_and_offset(store.operands[2])), ty)
    end
    isempty(places) && return places
    for bb in fn.blocks, inst in bb.instructions
        address = inst isa LLVM.LoadInst ? inst.operands[1] : inst isa LLVM.StoreInst ? inst.operands[2] : continue
        ty = inst isa LLVM.LoadInst ? inst.value_type : (inst.operands[1]).value_type
        is_payload_float(ty) || continue
        place = get_base_and_offset(address)
        haskey(places, place) && push!(places[place], ty)
    end
    return places
end

function shares_float_place(places, store::LLVM.StoreInst, enzyme_ctx::EnzymeContext)::Bool
    isempty(places) && return false
    union_float_elements(store.operands[2], enzyme_ctx) === nothing || return false
    return length(places[get_base_and_offset(store.operands[2])]) > 1
end

# Whether the place that `store` copies a float of type `ty` to is known not to be a field that holds
# another type at other times: an element of an array, or a stack slot that only this function uses.
function has_one_float_type(store::LLVM.StoreInst, @nospecialize(ty::LLVM.LLVMType), enzyme_ctx::EnzymeContext)::Bool
    address = store.operands[2]
    union_float_elements(address, enzyme_ctx) === nothing || return true
    slot = get_base_and_offset(address)[1]
    slot isa LLVM.AllocaInst && return address_stays_here(slot)
    while address isa LLVM.GetElementPtrInst || address isa LLVM.BitCastInst
        address = address.operands[1]
    end
    T = boxed_storage_type(address, enzyme_ctx)
    T === nothing && return false
    E = eltype(T)
    return E isa DataType && (E === Float16 || E === Float32 || E === Float64) && (convert(LLVMType, E)::LLVM.LLVMType) == ty
end

# How to read the number that `store` copies as the float of type `ty` that it is. `nothing` if that
# cannot be proven.
function plan_element_copy(cx::MixedFloats, store::LLVM.StoreInst, bits::Vector{FloatBits}, @nospecialize(ty::LLVM.LLVMType))::Union{Nothing, FloatPlan}
    block = store.parent
    float_bits_width(ty) == float_bits_width((store.operands[1]).value_type) || return nothing
    allow_float_work!(cx)
    plan = plan_float_use(cx, bits, ty, block, copied_float_place(store), float_facts_in(cx, block))
    plan === nothing && return nothing
    # The element's tag already proves its type, even for a constant.
    valid, _ = float_plan_sources(cx, plan, Set{Int}(), true)
    return valid ? plan : nothing
end

# Read the number that `store` copies as `plan` says, and store it as the float of type `ty` it is.
function type_element_copy!(builder::IRBuilder, cx::MixedFloats, store::LLVM.StoreInst, plan::FloatPlan, @nospecialize(ty::LLVM.LLVMType))
    value = emit_float!(builder, cx, plan, ty, store.parent, copied_float_place(store))
    if value isa LLVM.Instruction && !haskey(value.metadata, "enzyme_type")
        # Nothing else tells Enzyme so where a number is only copied.
        ctx = LLVM.context()
        tree = TypeTree(floating_point_concrete_type(ty), -1, ctx)
        value.metadata["enzyme_type"] = to_md(tree, ctx)
        LLVM.dispose(tree)
    end
    position!(builder, LLVM.before(store))
    LLVM.API.LLVMSetOperand(store, 0, bitcast!(builder, value, (store.operands[1]).value_type))
    type_union_slot_access!(builder, store, ty)
    return
end

# Count the floats of type `ty` that `plan` reads again among those of their arrays.
function add_planned_types!(types::Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}, cx::MixedFloats, plan::FloatPlan, seen::Set{Int}, @nospecialize(ty::LLVM.LLVMType), enzyme_ctx::EnzymeContext)
    if plan.kind == FLOAT_PLAN_LOAD
        add_copied_type!(types, (plan.value::LLVM.LoadInst).operands[1], ty, enzyme_ctx)
    elseif plan.kind == FLOAT_PLAN_SELECT
        for arm in plan.arms::Tuple{FloatPlan, FloatPlan}
            add_planned_types!(types, cx, arm, seen, ty, enzyme_ctx)
        end
    elseif plan.kind == FLOAT_PLAN_MERGE && !(plan.at in seen)
        push!(seen, plan.at)
        for (_, incoming) in cx.merges[plan.at].incoming
            add_planned_types!(types, cx, incoming, seen, ty, enzyme_ctx)
        end
    end
    return
end

# `value`, an address in an array or its data pointer, computed again for the elements of type `ty`,
# from its own loads of the data pointer.
function address_for_float!(copies::Dict{Tuple{LLVM.Value, LLVM.LLVMType}, LLVM.Value}, builder::IRBuilder, @nospecialize(value::LLVM.Value), @nospecialize(ty::LLVM.LLVMType))::LLVM.Value
    key = (value, ty)
    haskey(copies, key) && return copies[key]
    inst = value::LLVM.Instruction
    copied = LLVM.Instruction(LLVM.API.LLVMInstructionClone(inst))
    position!(builder, LLVM.before(inst))
    LLVM.API.LLVMInsertIntoBuilderWithName(builder, copied, "float.address")
    # Known before its operands are: a merge in a loop may lead back to itself.
    copies[key] = copied
    inst isa LLVM.LoadInst && return copied
    operands = inst isa LLVM.PHIInst ? (1:length(inst.operands)) : inst isa LLVM.CallInst ? (2:2) : (1:1)
    for index in operands
        LLVM.API.LLVMSetOperand(copied, index - 1, address_for_float!(copies, builder, inst.operands[index], ty))
    end
    return copied
end

# Whether a float is still put together from narrower integers loaded from an array of such a union.
# libEnzyme gives each part the type of the whole, and Reverse ends the process at a load that is
# smaller than its type. As long as the elements share an address, it reports their two types instead.
function joins_loaded_parts(fn::LLVM.Function, enzyme_ctx::EnzymeContext)::Bool
    todo = Tuple{LLVM.Value, Int}[]
    seen = Set{Tuple{LLVM.Value, Int}}()
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.BitCastInst && is_payload_float(inst.value_type) && number_bitcast(inst) || continue
        push!(todo, (inst.operands[1], float_bits_width(inst.value_type)))
    end
    while !isempty(todo)
        value, width = pop!(todo)
        value isa LLVM.Instruction && !((value, width) in seen) || continue
        push!(seen, (value, width))
        if value isa LLVM.LoadInst
            float_bits_width(value.value_type) < width || continue
            union_array_of(value.operands[1], enzyme_ctx) === nothing || return true
        elseif value isa Union{LLVM.PHIInst, LLVM.SelectInst, LLVM.OrInst, LLVM.AndInst, LLVM.ShlInst, LLVM.ZExtInst, LLVM.FreezeInst}
            for operand in value.operands
                push!(todo, (operand, width))
            end
        end
    end
    return false
end

# An array of `Union{Float32, Float64}` stores the elements of both types from the same addresses on.
# Type analysis follows an address back to the data pointer it was computed from, and from there to
# every other element. Two data pointers loaded from one array may have different types for it, so
# load one for each type of element. Returns the number of accesses it gave another address.
function separate_float_elements!(fn::LLVM.Function, enzyme_ctx::EnzymeContext)::Int
    types = Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}()
    accesses = float_element_accesses!(types, fn, enzyme_ctx)
    can_separate_elements(fn, accesses, types, enzyme_ctx) || return 0
    changed = 0
    copies = Dict{Tuple{LLVM.Value, LLVM.LLVMType}, LLVM.Value}()
    @dispose builder = IRBuilder() begin
        for (inst, ty, array) in accesses
            length(types[array]) > 1 || continue
            index = inst isa LLVM.LoadInst ? 1 : 2
            LLVM.API.LLVMSetOperand(inst, index - 1, address_for_float!(copies, builder, inst.operands[index], ty))
            changed += 1
        end
    end
    return changed
end

# The reads and writes of floats in arrays of such unions, each with its type and its array. Adds the
# types to those of the array in `types`.
function float_element_accesses!(types::Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}, fn::LLVM.Function, enzyme_ctx::EnzymeContext)
    accesses = Tuple{LLVM.Instruction, LLVM.LLVMType, Tuple{LLVM.Value, Int}}[]
    for bb in fn.blocks, inst in bb.instructions
        if inst isa LLVM.LoadInst
            ty, address = inst.value_type, inst.operands[1]
        elseif inst isa LLVM.StoreInst
            ty, address = (inst.operands[1]).value_type, inst.operands[2]
        else
            continue
        end
        is_payload_float(ty) && address.value_type.addrspace == 13 || continue
        array = union_array_of(address, enzyme_ctx)
        array === nothing && continue
        push!(accesses, (inst, ty, array))
        push!(get!(Set{LLVM.LLVMType}, types, array), ty)
    end
    join_merged_arrays!(types)
    return accesses
end

# The arrays that `array` is a merge of: of their data pointers, or of the objects that hold them.
function merged_arrays(array::Tuple{LLVM.Value, Int})::Vector{Tuple{LLVM.Value, Int}}
    object, offset = array
    sources = is_merged_array(array) ? arrays_of_data(object) : nothing
    sources === nothing || return sources
    sources = Tuple{LLVM.Value, Int}[]
    if object isa LLVM.PHIInst
        for (incoming, _) in object.incoming
            base, at = get_base_and_offset(incoming)
            push!(sources, (base, at + offset))
        end
    elseif object isa LLVM.SelectInst
        for incoming in object.operands[2:3]
            base, at = get_base_and_offset(incoming)
            push!(sources, (base, at + offset))
        end
    end
    return sources
end

# How many arrays of one function are told apart.
const FLOAT_ARRAYS_LIMIT = 256

# Give a merged data pointer and the arrays it may come from all of their types: libEnzyme passes the
# type of what a merge points to on to each of its inputs. Stops at the limit, which an address that
# moves on in a loop reaches: it is another one each time.
function join_merged_arrays!(types::Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}})
    changed = true
    while changed && length(types) <= FLOAT_ARRAYS_LIMIT
        changed = false
        for array in collect(keys(types))
            for source in merged_arrays(array)
                found = get!(Set{LLVM.LLVMType}, types, source)
                found == types[array] && continue
                union!(found, types[array])
                union!(types[array], found)
                changed = true
            end
        end
    end
    return
end

# Whether the arrays with more than one type in `types` can have a data pointer for each.
function can_separate_elements(fn::LLVM.Function, accesses, types::Dict{Tuple{LLVM.Value, Int}, Set{LLVM.LLVMType}}, enzyme_ctx::EnzymeContext)::Bool
    length(types) <= FLOAT_ARRAYS_LIMIT || return false
    mixed = false
    for found in values(types)
        mixed |= length(found) > 1
    end
    mixed || return true
    joins_loaded_parts(fn, enzyme_ctx) && return false
    # A float in the middle of an element is a part of another number.
    dl = LLVM.datalayout(fn.parent)
    for (inst, _, array) in accesses
        length(types[array]) > 1 || continue
        starts_element(inst isa LLVM.LoadInst ? inst.operands[1] : inst.operands[2], enzyme_ctx, dl) || return false
    end
    return true
end

# Julia 1.11 and later zero the elements of a new array of such a union with a `memset` through the
# data pointer, which has no type of its own once each type of element has another. Reverse asks
# whether the zeros replace differentiable numbers. They do not where the array was allocated just
# before and nothing has stored an element yet: say that they are not numbers. Returns how many.
function mark_new_union_elements!(fn::LLVM.Function, enzyme_ctx::EnzymeContext)::Int
    marked = 0
    for bb in fn.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        callee isa LLVM.Function && LLVM.isintrinsic(callee) && callee.intrinsic == LLVM.Intrinsic("llvm.memset") || continue
        haskey(inst.metadata, "enzyme_truetype") && continue
        data, byte = inst.arguments[1], inst.arguments[2]
        byte isa LLVM.ConstantInt && iszero(convert(Int, byte)) && data isa LLVM.LoadInst || continue
        array, _ = get_base_and_offset(data.operands[1])
        called_function_name(array) in UNCHECKED_MEMORY_ALLOCATORS || continue
        known, T, _ = abs_typeof(array, enzyme_ctx, true)
        known && isconcretetype(T) && eltype(T) isa Union && Base.isbitsunion(eltype(T)) || continue
        new_float_elements(inst, array) || continue
        inst.metadata["enzyme_truetype"] = fullmd_entries_to_md([(API.DT_Integer, 0)])
        marked += 1
    end
    return marked
end

# Whether nothing between the allocation `array` and `inst`, later in the same block, may write to
# memory but stores to the fields of the array object itself.
function new_float_elements(inst::LLVM.CallInst, array::LLVM.Instruction)::Bool
    ref = LLVM.API.LLVMGetPreviousInstruction(inst)
    while ref != C_NULL
        current = LLVM.Instruction(ref)
        current == array && return true
        if root_path_may_write(current)
            current isa LLVM.StoreInst || return false
            get_base_and_offset(current.operands[2])[1] == array || return false
        end
        ref = LLVM.API.LLVMGetPreviousInstruction(current)
    end
    return false
end

"""
    split_mixed_float_payloads!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Int

Give each read of a value that may be a `Float32` or a `Float64` a value of the type it is read
as, where the branches before the read prove which of the two it is, and the elements of an array
of both one data pointer per type. An element that is only copied is read and stored as the float it
is; where that cannot be proven for every copy, arrays and copies stay as they are. Returns the
number of operands it replaced (repair `mixed_float_payloads`).
"""
function split_mixed_float_payloads!(mod::LLVM.Module, enzyme_ctx::EnzymeContext)::Int
    changed = 0
    copies = 0
    left = 0
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed += split_mixed_float_payloads!(fn)
        copied, untyped = split_float_element_copies!(fn, enzyme_ctx, false)
        copies += copied
        left += untyped
    end
    # A copy without a type loses its derivative, and Enzyme reports only some of them. As long as the
    # elements share an address, it reports the two types it finds there, if they are used. Giving
    # some of the copies a type would add to those, also where no derivative is asked for.
    left == 0 || return changed
    if copies != 0
        for fn in mod.functions
            isempty(fn.blocks) && continue
            copied, untyped = split_float_element_copies!(fn, enzyme_ctx, true)
            changed += copied
            left += untyped
        end
        # Where a copy could not be read as planned after all, Enzyme must still find both types.
        left == 0 || return changed
    end
    for fn in mod.functions
        isempty(fn.blocks) && continue
        separated = separate_float_elements!(fn, enzyme_ctx)
        separated == 0 || mark_new_union_elements!(fn, enzyme_ctx)
        changed += separated
    end
    return changed
end
