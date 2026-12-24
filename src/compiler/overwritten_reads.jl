# Whether a function reads each element of an array before it overwrites it.
#
# One array can be `Const` under one name and `Duplicated` under another. What the function
# stores through the second name carries a derivative that a later read through the first
# loses. A read that comes before the store of its element loses nothing. This file proves
# that for loops: it writes the byte offset of an access as a polynomial in the steps of the
# loops around it and the sizes of the array, and compares the two.

# What stands in an offset: a loop's step, counted from 0, a size of the array, a value that is
# the same in the whole call, or one that may differ in each step of a loop.
const LOOP_STEP = 0x01
const ARRAY_SIZE = 0x02
const FIXED_VALUE = 0x03
const STEP_VALUE = 0x04
const OffsetSymbol = Tuple{UInt8, Int}

# A sum of products of symbols, each product with its factor. It wraps like `i64`.
const Offset = Dict{Vector{OffsetSymbol}, Int}

struct CountedLoop
    header::LLVM.BasicBlock
    latch::LLVM.BasicBlock
    blocks::Set{LLVM.BasicBlock}
end

"""
    OffsetScope(fn, arrays, sizes_fixed)

What the offsets in `fn` are relative to. `arrays` are names of one array: a size read
through any of them is the same number. `loops` are the loops of `fn`, outer ones first, and
`unknowns` the values that no rule describes. `sizes_fixed` says that nothing resizes the
array while `fn` runs (`may_resize_arrays`). `reducible` is `false` if `fn` has a cycle that is no natural loop.
"""
struct OffsetScope
    arrays::Vector{LLVM.Value}
    loops::Vector{CountedLoop}
    unknowns::Vector{LLVM.Value}
    sizes_fixed::Bool
    reducible::Bool
end

function OffsetScope(fn::LLVM.Function, arrays::Vector{LLVM.Value}, sizes_fixed::Bool)
    loops, reducible = counted_loops(fn)
    return OffsetScope(arrays, loops, LLVM.Value[], sizes_fixed, reducible)
end

fewer_blocks(a::CountedLoop, b::CountedLoop)::Bool = length(a.blocks) < length(b.blocks)

# The natural loops of `fn`, outer ones first, and whether they are all its cycles.
function counted_loops(fn::LLVM.Function)::Tuple{Vector{CountedLoop}, Bool}
    loops = CountedLoop[]
    reducible = true
    LLVM.@dispose tree = LLVM.DomTree(fn) begin
        # Depth first. An edge to a block on the current path closes a cycle.
        on_path = Dict{LLVM.BasicBlock, Bool}(fn.entry => true)
        path = Tuple{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}[(fn.entry, collect(LLVM.BasicBlock, fn.entry.terminator.successors))]
        while !isempty(path)
            bb, left = last(path)
            if isempty(left)
                on_path[bb] = false
                pop!(path)
                continue
            end
            next = pop!(left)
            state = get(on_path, next, nothing)
            if state === nothing
                on_path[next] = true
                push!(path, (next, collect(LLVM.BasicBlock, next.terminator.successors)))
            elseif state
                if LLVM.dominates(tree, next, bb)
                    push!(loops, CountedLoop(next, bb, natural_loop(next, bb)))
                else
                    reducible = false
                end
            end
        end
    end
    sort!(loops; lt = fewer_blocks, rev = true)
    return loops, reducible
end

# Runtime functions that change the size of an array (Julia 1.10).
const ARRAY_RESIZES = (
    "jl_array_grow_beg", "jl_array_grow_end", "jl_array_grow_at", "jl_array_del_beg",
    "jl_array_del_end", "jl_array_del_at", "jl_array_ptr_1d_push", "jl_array_ptr_1d_append",
)
# Runtime functions that can run any Julia code.
const DYNAMIC_CALLS = ("julia.call", "julia.call2", "jl_apply_generic", "jl_invoke", "jl_apply")

"""
    may_resize_arrays(fn)::Bool

Whether `fn`, or a function that it calls, may change the size of an array that it did not
allocate. From Julia 1.11 on that is a store into the array object, which looks like one into
any other object. What only runs before an error does not count.
"""
function may_resize_arrays(fn::LLVM.Function, seen::Set{LLVM.Function} = Set{LLVM.Function}())::Bool
    fn in seen && return false
    push!(seen, fn)
    dead = guaranteed_unreachable(fn)
    for bb in fn.blocks
        bb in dead && continue
        for inst in bb.instructions
            if isa(inst, LLVM.StoreInst)
                isa(inst.operands[1].value_type, LLVM.FloatingPointType) && continue
                in_older_object(inst.operands[2]) && return true
            elseif isa(inst, LLVM.CallInst)
                callee = inst.called_operand
                isa(callee, LLVM.InlineAsm) && continue
                isa(callee, LLVM.Function) || return true
                if !isempty(callee.blocks)
                    may_resize_arrays(callee, seen) && return true
                    continue
                end
                name = public_runtime_name(callee.name)
                name in ARRAY_RESIZES && return true
                name in DYNAMIC_CALLS && !is_nonwriting_runtime_call(inst) && return true
                (startswith(name, "llvm.memcpy.") || startswith(name, "llvm.memmove.")) &&
                    in_older_object(inst.arguments[1]) && return true
            end
        end
    end
    return false
end

# Whether `ptr` points into an object itself, rather than the data of an array or the stack, and
# the object is not one that the function allocates.
function in_older_object(@nospecialize(ptr::LLVM.Value))::Bool
    base = strip_casts(ptr)
    while isa(base, LLVM.GetElementPtrInst)
        base = strip_casts(base.operands[1])
    end
    return LLVM.addrspace(base.value_type) == Tracked && !makes_new_object(base)
end

## Arithmetic

constant_offset(n::Int)::Offset = n == 0 ? Offset() : Offset(OffsetSymbol[] => n)
symbol_offset(s::OffsetSymbol)::Offset = Offset(OffsetSymbol[s] => 1)

function add_term!(to::Offset, product::Vector{OffsetSymbol}, factor::Int)::Offset
    sum = get(to, product, 0) + factor
    if sum == 0
        delete!(to, product)
    else
        to[product] = sum
    end
    return to
end

function plus(a::Offset, b::Offset, factor::Int = 1)::Offset
    sum = copy(a)
    for (product, n) in b
        add_term!(sum, product, factor * n)
    end
    return sum
end

function times(a::Offset, b::Offset)::Offset
    result = Offset()
    for (p, n) in a, (q, m) in b
        add_term!(result, sort!(vcat(p, q)), n * m)
    end
    return result
end

times(n::Int, a::Offset)::Offset = plus(Offset(), a, n)

function constant_part(a::Offset)::Union{Nothing, Int}
    isempty(a) && return 0
    length(a) == 1 || return nothing
    return get(a, OffsetSymbol[], nothing)
end

# Whether `a` is the same number in the whole call.
function is_fixed(a::Offset)::Bool
    for product in keys(a), (kind, _) in product
        (kind == LOOP_STEP || kind == STEP_VALUE) && return false
    end
    return true
end

# Whether `a >= 0` for all sizes of at least 1: an array without elements has no accesses.
function is_nonnegative(a::Offset)::Bool
    shifted = Offset()
    for (product, n) in a
        part = constant_offset(n)
        for s in product
            s[1] == ARRAY_SIZE || return false
            part = times(part, Offset(OffsetSymbol[s] => 1, OffsetSymbol[] => 1))
        end
        shifted = plus(shifted, part)
    end
    for n in values(shifted)
        n < 0 && return false
    end
    return true
end

is_below(a::Offset, b::Offset)::Bool = is_nonnegative(plus(plus(b, a, -1), constant_offset(-1)))

# `a` as a sum over loop steps: the factor of each step, and the rest. `nothing` if two steps
# are multiplied.
function split_steps(a::Offset)::Union{Nothing, Tuple{Dict{Int, Offset}, Offset}}
    factors = Dict{Int, Offset}()
    rest = Offset()
    for (product, n) in a
        step = 0
        others = OffsetSymbol[]
        for s in product
            if s[1] != LOOP_STEP
                push!(others, s)
            elseif step == 0
                step = s[2]
            else
                return nothing
            end
        end
        if step == 0
            rest[product] = n
        else
            add_term!(get!(Offset, factors, step), others, n)
        end
    end
    return factors, rest
end

## Offsets of values

function innermost_loop(scope::OffsetScope, bb::LLVM.BasicBlock)::Int
    for i in length(scope.loops):-1:1
        bb in scope.loops[i].blocks && return i
    end
    return 0
end

function loop_with_header(scope::OffsetScope, bb::LLVM.BasicBlock)::Int
    for (i, l) in enumerate(scope.loops)
        l.header == bb && return i
    end
    return 0
end

function unknown_offset(scope::OffsetScope, @nospecialize(v::LLVM.Value))::Offset
    i = findfirst(==(v), scope.unknowns)
    if i === nothing
        push!(scope.unknowns, v)
        i = length(scope.unknowns)
    end
    varies = isa(v, LLVM.Instruction) && innermost_loop(scope, v.parent) != 0
    return symbol_offset((varies ? STEP_VALUE : FIXED_VALUE, i))
end

function strip_casts(@nospecialize(v::LLVM.Value))::LLVM.Value
    while isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst)
        v = v.operands[1]
    end
    return v
end

# What `v` adds to the loop counter `phi`, if it is the same on every path to it.
function counter_step(
        scope::OffsetScope, @nospecialize(v::LLVM.Value), phi::LLVM.PHIInst, depth::Int = 0,
    )::Union{Nothing, Int}
    (isa(v, LLVM.Instruction) && depth < 6) || return nothing
    if isa(v, LLVM.PHIInst)
        loop_with_header(scope, v.parent) == 0 || return nothing
        step = nothing
        for (way, _) in v.incoming
            n = counter_step(scope, way, phi, depth + 1)
            (n === nothing || (step !== nothing && n != step)) && return nothing
            step = n
        end
        return step
    end
    v.opcode == LLVM.Opcode.Add && v.operands[1] == phi && isa(v.operands[2], LLVM.ConstantInt) || return nothing
    return convert(Int, v.operands[2])
end

# A loop counter in terms of the loop's step.
function counter_offset(scope::OffsetScope, phi::LLVM.PHIInst, depth::Int)::Union{Nothing, Offset}
    i = loop_with_header(scope, phi.parent)
    i == 0 && return nothing
    start = step = nothing
    for (v, bb) in phi.incoming
        if bb == scope.loops[i].latch
            step = counter_step(scope, v, phi)
            step === nothing && return nothing
        else
            start === nothing || return nothing
            start = v
        end
    end
    (start === nothing || step === nothing) && return nothing
    return plus(value_offset(scope, start, depth + 1), symbol_offset((LOOP_STEP, i)), step)
end

# Broadcasting reads element 1 of an array of length 1 and element `i` of any other. In a loop
# over that length both are element `i`.
function broadcast_index(scope::OffsetScope, v::LLVM.SelectInst, depth::Int)::Union{Nothing, Offset}
    cond = v.operands[1]
    isa(cond, LLVM.ICmpInst) && cond.predicate in (LLVM.API.LLVMIntEQ, LLVM.API.LLVMIntNE) || return nothing
    isa(cond.operands[2], LLVM.ConstantInt) && convert(Int, cond.operands[2]) == 1 || return nothing
    one = value_offset(scope, v.operands[2], depth + 1)
    many = value_offset(scope, v.operands[3], depth + 1)
    if cond.predicate == LLVM.API.LLVMIntNE
        one, many = many, one
    end
    split = split_steps(many)
    (split === nothing || length(split[1]) != 1) && return nothing
    n = iterations(scope, only(keys(split[1])))
    (n !== nothing && split[2] == one && n == value_offset(scope, cond.operands[1], depth + 1)) || return nothing
    return many
end

# The first byte of an array object that holds a size; data and flags come before.
const FIRST_SIZE_BYTE = VERSION < v"1.11-" ? 8 : 16

function value_offset(scope::OffsetScope, @nospecialize(v::LLVM.Value), depth::Int = 0)::Offset
    # Narrower integers wrap elsewhere.
    v.value_type == LLVM.Int64Type() || return unknown_offset(scope, v)
    isa(v, LLVM.ConstantInt) && return constant_offset(convert(Int, v))
    (isa(v, LLVM.Instruction) && depth <= 24) || return unknown_offset(scope, v)
    found = nothing
    if isa(v, LLVM.PHIInst)
        found = counter_offset(scope, v, depth)
        if found === nothing && loop_with_header(scope, v.parent) == 0
            for (i, (way, _)) in enumerate(v.incoming)
                offset = value_offset(scope, way, depth + 8)
                i == 1 && (found = offset)
                offset == found && continue
                found = nothing
                break
            end
        end
    elseif isa(v, LLVM.LoadInst)
        root, offset = pointer_place(scope, v.operands[1], depth + 1)
        at = offset === nothing ? nothing : constant_part(offset)
        if at !== nothing && at >= FIRST_SIZE_BYTE && scope.sizes_fixed && root in scope.arrays
            found = symbol_offset((ARRAY_SIZE, at))
        end
    elseif isa(v, LLVM.SelectInst)
        found = broadcast_index(scope, v, depth)
    else
        op = v.opcode
        if op == LLVM.Opcode.Freeze
            return value_offset(scope, v.operands[1], depth + 1)
        elseif op in (LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Mul, LLVM.Opcode.Shl)
            a = value_offset(scope, v.operands[1], depth + 1)
            b = value_offset(scope, v.operands[2], depth + 1)
            op == LLVM.Opcode.Add && return plus(a, b)
            op == LLVM.Opcode.Sub && return plus(a, b, -1)
            op == LLVM.Opcode.Mul && return times(a, b)
            shift = constant_part(b)
            shift !== nothing && 0 <= shift < 63 && return times(1 << shift, a)
        end
    end
    return found === nothing ? unknown_offset(scope, v) : found
end

# The pointer that `ptr` is computed from, and its byte offset there if it is known.
function pointer_place(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value), depth::Int = 0,
    )::Tuple{LLVM.Value, Union{Nothing, Offset}}
    ptr = strip_casts(ptr)
    offset = Offset()
    while isa(ptr, LLVM.GetElementPtrInst)
        at = constant_gep_offset(ptr)
        if at !== nothing
            offset = plus(offset, constant_offset(at))
        else
            length(ptr.operands) == 2 || return ptr, nothing
            element = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
            size = Int(LLVM.abi_size(LLVM.parent(LLVM.parent(ptr.parent)).datalayout, element))
            offset = plus(offset, value_offset(scope, ptr.operands[2], depth + 1), size)
        end
        ptr = strip_casts(ptr.operands[1])
    end
    return ptr, offset
end

# Before Julia 1.11 these return an array with memory of its own. A later array object can wrap
# memory that others hold.
const NEW_ARRAY_CALLS = (
    "jl_alloc_array_1d", "jl_alloc_array_2d", "jl_alloc_array_3d",
    "ijl_alloc_array_1d", "ijl_alloc_array_2d", "ijl_alloc_array_3d",
)

"""
    element_place(scope, ptr)

The array whose data `ptr` points into, one of `scope.arrays` or one that the function
allocates, and the byte offset in the data. `nothing` if either is unknown: such an access
may reach any element.
"""
function element_place(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value),
    )::Union{Nothing, Tuple{LLVM.Value, Offset}}
    base, offset = pointer_place(scope, ptr)
    offset === nothing && return nothing
    if isa(base, LLVM.CallInst) && called_function_name(base) == "julia.gc_loaded"
        base, more = pointer_place(scope, base.arguments[2])
        more === nothing && return nothing
        offset = plus(offset, more)
    end
    isa(base, LLVM.LoadInst) || return nothing
    array, at = pointer_place(scope, base.operands[1])
    (at !== nothing && isempty(at)) || return nothing
    known = array in scope.arrays || (isa(array, LLVM.CallInst) && called_function_name(array) in NEW_ARRAY_CALLS)
    return known ? (array, offset) : nothing
end

## Iterations

# The iterations of loop `i` if it leaves when `counter` equals `bound`.
function iterations_to(scope::OffsetScope, i::Int, bound::Offset, counter::Offset)::Union{Nothing, Offset}
    left = plus(bound, counter, -1)
    step = OffsetSymbol[(LOOP_STEP, i)]
    factor = -get(left, step, 0)
    abs(factor) == 1 || return nothing
    delete!(left, step)
    for product in keys(left)
        step[1] in product && return nothing
    end
    return plus(constant_offset(1), left, factor)
end

# The values that the end of a range may have.
function range_ends!(ends::Vector{LLVM.Value}, @nospecialize(v::LLVM.Value), depth::Int = 0)::Vector{LLVM.Value}
    if depth <= 4
        if isa(v, LLVM.SelectInst)
            range_ends!(ends, v.operands[2], depth + 1)
            return range_ends!(ends, v.operands[3], depth + 1)
        elseif isa(v, LLVM.CallInst)
            if called_function_name(v) in ("llvm.smax.i64", "llvm.smin.i64", "llvm.umax.i64", "llvm.umin.i64")
                range_ends!(ends, v.arguments[1], depth + 1)
                return range_ends!(ends, v.arguments[2], depth + 1)
            end
        elseif isa(v, LLVM.Instruction) && v.opcode == LLVM.Opcode.Freeze
            return range_ends!(ends, v.operands[1], depth + 1)
        end
    end
    return push!(ends, v)
end

# The iterations of loop `i`, which leaves at its latch where its counter reaches a bound.
function iterations(scope::OffsetScope, i::Int)::Union{Nothing, Offset}
    branch = scope.loops[i].latch.terminator
    (isa(branch, LLVM.BrInst) && length(branch.successors) == 2) || return nothing
    cond = branch.condition
    isa(cond, LLVM.ICmpInst) && cond.predicate in (LLVM.API.LLVMIntEQ, LLVM.API.LLVMIntNE) || return nothing
    for (counter, bound) in ((cond.operands[1], cond.operands[2]), (cond.operands[2], cond.operands[1]))
        at = value_offset(scope, counter)
        n = iterations_to(scope, i, value_offset(scope, bound), at)
        n === nothing && continue
        # Julia gives an empty range an end before its start. Where the loop runs, its range has
        # elements, so that end is not the one.
        found = nothing
        for v in range_ends!(LLVM.Value[], bound)
            m = iterations_to(scope, i, value_offset(scope, v), at)
            m === nothing && return n
            fixed = constant_part(m)
            fixed !== nothing && fixed <= 0 && continue
            found !== nothing && found != m && return n
            found = m
        end
        return found === nothing ? n : found
    end
    return nothing
end

# A number of iterations that loop `i` never exceeds, the same in all steps of the loops around it.
function most_iterations(scope::OffsetScope, i::Int, depth::Int = 0)::Union{Nothing, Offset}
    n = iterations(scope, i)
    (n === nothing || depth > 4) && return nothing
    split = split_steps(n)
    split === nothing && return nothing
    factors, most = split
    for (outer, factor) in factors
        is_nonnegative(times(-1, factor)) && continue
        is_nonnegative(factor) || return nothing
        m = most_iterations(scope, outer, depth + 1)
        m === nothing && return nothing
        most = plus(most, times(factor, plus(m, constant_offset(-1))))
    end
    return is_fixed(most) ? most : nothing
end

# The smallest and the largest value of `rest` plus the steps with their factors, without those
# in `skip`.
function offset_range(
        scope::OffsetScope, factors::Dict{Int, Offset}, rest::Offset, skip::Vector{Int} = Int[],
    )::Union{Nothing, Tuple{Offset, Offset}}
    low = high = rest
    for (i, factor) in factors
        i in skip && continue
        n = most_iterations(scope, i)
        n === nothing && return nothing
        far = times(factor, plus(n, constant_offset(-1)))
        if is_nonnegative(factor)
            high = plus(high, far)
        elseif is_nonnegative(times(-1, factor))
            low = plus(low, far)
        else
            return nothing
        end
    end
    return is_fixed(low) && is_fixed(high) ? (low, high) : nothing
end

## The proof

function ranges_apart(a::Tuple{Offset, Offset}, b::Tuple{Offset, Offset}, bytes::Int)::Bool
    last_byte = constant_offset(bytes - 1)
    return is_below(plus(a[2], last_byte), b[1]) || is_below(plus(b[2], last_byte), a[1])
end

# The range of `offset` within a column of `size` elements, or `nothing` if it may leave the column.
function range_in_column(
        scope::OffsetScope, offset::Offset, size::OffsetSymbol, bytes::Int,
    )::Union{Nothing, Tuple{Offset, Offset}}
    within = Offset()
    for (product, n) in offset
        if !(size in product)
            within[product] = n
        elseif n % bytes != 0
            return nothing
        end
    end
    split = split_steps(within)
    split === nothing && return nothing
    range = offset_range(scope, split...)
    range === nothing && return nothing
    is_nonnegative(range[1]) || return nothing
    is_below(plus(range[2], constant_offset(bytes - 1)), Offset(OffsetSymbol[size] => bytes)) || return nothing
    return range
end

# Whether the two offsets are in different rows in all steps.
function rows_apart(scope::OffsetScope, a::Offset, b::Offset, bytes::Int)::Bool
    sizes = OffsetSymbol[]
    for offset in (a, b), product in keys(offset), s in product
        s[1] == ARRAY_SIZE && !(s in sizes) && push!(sizes, s)
    end
    for size in sizes
        in_a = range_in_column(scope, a, size, bytes)
        in_a === nothing && continue
        in_b = range_in_column(scope, b, size, bytes)
        in_b === nothing && continue
        ranges_apart(in_a, in_b, bytes) && return true
    end
    return false
end

# How many steps of each loop before a read its element was written, if `distance` is the
# offset written less the one read in the same step. `nothing` if that is not unique.
function steps_since_write(
        distance::Offset, factors::Vector{Offset}, most::Vector{Union{Nothing, Offset}},
    )::Union{Nothing, Vector{Int}}
    steps = zeros(Int, length(factors))
    for (product, n) in distance
        found = false
        for (i, factor) in enumerate(factors)
            length(factor) == 1 || return nothing
            by, m = only(factor)
            (by == product && n % m == 0) || continue
            steps[i] = n ÷ m
            found = true
            break
        end
        found || return nothing
    end
    # The steps of the smaller loops together stay below one step of the next.
    order = sort_by_size(factors)
    for k in 2:length(order)
        small, large = order[k - 1], order[k]
        (length(factors[small]) == 1 && length(factors[large]) == 1) || return nothing
        (by, n), (over, m) = only(factors[small]), only(factors[large])
        reach = times(Offset(by => abs(n)), plus(most[small], constant_offset(abs(steps[small]))))
        is_nonnegative(plus(Offset(over => abs(m)), reach, -1)) || return nothing
    end
    return steps
end

function offset_size(a::Offset)::Tuple{Int, Int}
    degree = total = 0
    for (product, n) in a
        degree = max(degree, length(product))
        total += abs(n)
    end
    return degree, total
end

function sort_by_size(factors::Vector{Offset})::Vector{Int}
    sizes = Tuple{Int, Int}[]
    for factor in factors
        push!(sizes, offset_size(factor))
    end
    return sortperm(sizes)
end

"""
    reads_before_write(scope, read, write, read_at, write_at, bytes)::Bool

Whether no run of `read`, at the offset `read_at` of an array, sees what `write` stored at
`write_at` in the same array. Both access at most `bytes` bytes. `false` means that it is not
proved. The caller has checked that both offsets are in the same array
(`element_place`) and that `read` may follow `write` at all (`may_follow`).
"""
function reads_before_write(
        scope::OffsetScope, read::LLVM.Instruction, write::LLVM.Instruction,
        read_at::Offset, write_at::Offset, bytes::Int,
    )::Bool
    scope.reducible || return false
    reads, writes = split_steps(read_at), split_steps(write_at)
    (reads === nothing || writes === nothing) && return false
    all_read, all_written = offset_range(scope, reads...), offset_range(scope, writes...)
    all_read !== nothing && all_written !== nothing && ranges_apart(all_read, all_written, bytes) && return true
    rows_apart(scope, read_at, write_at, bytes) && return true

    # The loops around both. Each moves both offsets by the same amount.
    common = Int[]
    factors = Offset[]
    # `nothing` for a loop whose iterations are not known.
    most = Union{Nothing, Offset}[]
    for (i, l) in enumerate(scope.loops)
        (read.parent in l.blocks && write.parent in l.blocks) || continue
        factor = get(Offset, writes[1], i)
        factor == get(Offset, reads[1], i) || return false
        push!(common, i)
        push!(factors, factor)
        push!(most, most_iterations(scope, i))
    end
    in_read = offset_range(scope, reads..., common)
    in_written = offset_range(scope, writes..., common)
    (in_read === nothing || in_written === nothing) && return false
    # Written less read, in one step of the common loops.
    low, high = plus(in_written[1], in_read[2], -1), plus(in_written[2], in_read[1], -1)
    reads_first = read.parent == write.parent && comes_before(read, write)
    counted = !any(isnothing, most)
    if low == high && !isempty(common) && counted
        steps = steps_since_write(low, factors, most)
        if steps !== nothing
            for n in steps
                n == 0 || return n < 0
            end
            return reads_first
        end
    end
    last_byte = constant_offset(bytes - 1)
    same = isempty(low) && isempty(high)
    apart = is_below(last_byte, low) || is_below(high, times(-1, last_byte))
    (apart || (same && reads_first)) || return false
    isempty(common) && return true
    for factor in factors
        isempty(factor) && return false
    end
    if all(is_nonnegative, factors)
        # What an earlier step wrote is behind everything that this one reads.
        behind = true
        reach = Offset()
        for k in length(common):-1:1
            behind &= is_below(plus(high, last_byte), plus(factors[k], reach, -1))
            n = most[k]
            if n === nothing
                behind &= k == 1
                break
            end
            reach = plus(reach, times(factors[k], plus(n, constant_offset(-1))))
        end
        behind && return true
        # Further apart than all steps together can bridge.
        bridged = plus(reach, last_byte)
        counted && (is_below(bridged, low) || is_below(high, times(-1, bridged))) && return true
    end
    # The same element in no other step, whatever the order of the loops.
    same || return false
    order = sort_by_size(factors)
    for k in 2:length(order)
        small, large = order[k - 1], order[k]
        n = most[small]
        n === nothing && return false
        is_nonnegative(plus(factors[large], times(n, factors[small]), -1)) || return false
    end
    return true
end
