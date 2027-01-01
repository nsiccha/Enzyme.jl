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

# What a function reaches through one name of an array (`storage_use`): `paths` are the
# pointers into it, and `slots` the memory that holds such pointers. The function also reaches it
# through `globals`, as may those that it calls. With `behind`, the array stands for all that one can
# reach from an object (`ArgumentArray`).
struct NamedArray
    use::StorageUse
    paths::Dict{LLVM.Value, StoragePath}
    slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}
    globals::Vector{GlobalArray}
    behind::Bool
end

# `a` and `b` are equal in every block that the function only reaches by going from `from` to `to`.
struct EqualValues
    a::LLVM.Value
    b::LLVM.Value
    from::LLVM.BasicBlock
    to::LLVM.BasicBlock
end

"""
    OffsetScope(facts, arrays, sizes_fixed, dims = 0)

What the offsets in `fn` are relative to.

- `arrays` are names of one array, some of which may stand for another array on some paths.
- `sure` are arguments that are the array itself, and `sure_held` places in what other arguments
  point to that hold it: a size read through any of these is the same number (`is_the_array`).
- `either` and `either_held` are the same for arguments that are the array itself or an array that
  shares nothing with it, such as a copy (`array_or_other`). `names` are what the function reaches
  through each name of the array.
- `sizes` are integer arguments that are a size of the array, given by the byte where the array
  object has it, and `sizes_held` places in what other arguments point to that hold one.
- `sizes_fixed` says that nothing resizes the array while `fn` runs (`may_resize_arrays`).
- `dims` is the number of dimensions that both arrays are known to have, or 0 if unknown.
- `equal` is what branches tell, used where all of `blocks` only run after them; `others` keeps
  the blocks that `fn` reaches without such a branch.
- `loops` are the loops of `fn`, outer ones first. `reducible` is `false` if `fn` has a cycle that
  is no natural loop.
- `asked` records which arguments and fields a branch proof consulted, when building the
  index for the one-array search (`blocks_for_one_array`).
- `unknowns` are the values that no rule describes.
- `picked` maps a block to the way into it that offsets are asked for (`element_offsets`).
"""
struct OffsetScope
    arrays::Vector{LLVM.Value}
    loops::Vector{CountedLoop}
    unknowns::Vector{LLVM.Value}
    sizes_fixed::Bool
    dims::Int
    reducible::Bool
    picked::Dict{LLVM.BasicBlock, Int}
    asked::Union{Nothing, Set{Tuple{LLVM.Value, Int}}}
    sure::Set{LLVM.Value}
    sure_held::Set{Tuple{LLVM.Value, Int}}
    either::Set{LLVM.Value}
    either_held::Set{Tuple{LLVM.Value, Int}}
    names::Vector{NamedArray}
    sizes::Dict{LLVM.Value, Int}
    sizes_held::Dict{Tuple{LLVM.Value, Int}, Int}
    equal::Vector{EqualValues}
    blocks::Vector{LLVM.BasicBlock}
    others::Dict{Tuple{LLVM.BasicBlock, LLVM.BasicBlock}, Set{LLVM.BasicBlock}}
end

# The blocks reachable without assuming any two arguments are one array, and the branch
# conditions whose proofs consulted each argument or field.
const ArrayConditions = Dict{Tuple{LLVM.Value, Int}, Vector{Tuple{LLVM.Value, Union{Nothing, Bool}}}}
struct OneArrayBranches
    run::Set{LLVM.BasicBlock}
    conditions::ArrayConditions
end

# These facts are independent of the two names being compared. Cache reachability after a
# block and without an edge lazily. Neither answer uses assumptions about the arrays.
struct OffsetFacts
    loops::Vector{CountedLoop}
    reducible::Bool
    equal::Vector{EqualValues}
    after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}
    others::Dict{Tuple{LLVM.BasicBlock, LLVM.BasicBlock}, Set{LLVM.BasicBlock}}
    branches::Dict{Tuple{Bool, Int}, OneArrayBranches}
end
function OffsetFacts(fn::LLVM.Function)
    loops, reducible = counted_loops(fn)
    return OffsetFacts(
        loops, reducible, equal_values(fn), fieldtype(OffsetFacts, :after)(), fieldtype(OffsetFacts, :others)(),
        fieldtype(OffsetFacts, :branches)(),
    )
end

function OffsetScope(facts::OffsetFacts, arrays::Vector{LLVM.Value}, sizes_fixed::Bool, dims::Int = 0, asked = nothing)
    return OffsetScope(
        arrays, facts.loops, LLVM.Value[], sizes_fixed, dims, facts.reducible, Dict{LLVM.BasicBlock, Int}(),
        asked, Set{LLVM.Value}(), Set{Tuple{LLVM.Value, Int}}(), Set{LLVM.Value}(), Set{Tuple{LLVM.Value, Int}}(),
        NamedArray[], Dict{LLVM.Value, Int}(), Dict{Tuple{LLVM.Value, Int}, Int}(), facts.equal, LLVM.BasicBlock[], facts.others,
    )
end

# What the branches of `fn` tell about equal integers.
function equal_values(fn::LLVM.Function)::Vector{EqualValues}
    found = EqualValues[]
    for bb in fn.blocks
        term = bb.terminator
        (isa(term, LLVM.BrInst) && LLVM.isconditional(term)) || continue
        yes, no = term.successors[1], term.successors[2]
        yes == no && continue
        for (next, holds) in ((yes, true), (no, false))
            for (a, b) in equal_operands!(Tuple{LLVM.Value, LLVM.Value}[], term.condition, holds)
                push!(found, EqualValues(a, b, bb, next))
            end
        end
    end
    return found
end

# Add the pairs of integers that are equal if the condition `v` is `holds`.
function equal_operands!(
        pairs::Vector{Tuple{LLVM.Value, LLVM.Value}}, @nospecialize(v::LLVM.Value), holds::Bool, depth::Int = 0,
    )::Vector{Tuple{LLVM.Value, LLVM.Value}}
    (isa(v, LLVM.Instruction) && depth < 8) || return pairs
    if isa(v, LLVM.ICmpInst)
        a, b = v.operands[1], v.operands[2]
        v.predicate == (holds ? LLVM.API.LLVMIntEQ : LLVM.API.LLVMIntNE) && a.value_type == LLVM.Int64Type() &&
            push!(pairs, (a, b))
        return pairs
    end
    op = v.opcode
    if op == LLVM.Opcode.Freeze
        equal_operands!(pairs, v.operands[1], holds, depth + 1)
    elseif op == (holds ? LLVM.Opcode.And : LLVM.Opcode.Or)
        equal_operands!(pairs, v.operands[1], holds, depth + 1)
        equal_operands!(pairs, v.operands[2], holds, depth + 1)
    elseif op == LLVM.Opcode.Select
        # `a && b` is `select a, b, false`, and `a || b` is `select a, true, b`.
        decided, other = holds ? (v.operands[3], v.operands[2]) : (v.operands[2], v.operands[3])
        if isa(decided, LLVM.ConstantInt) && (convert(Int, decided) != 0) != holds
            equal_operands!(pairs, v.operands[1], holds, depth + 1)
            equal_operands!(pairs, other, holds, depth + 1)
        end
    end
    return pairs
end

# The blocks that `fn` can reach without going from `from` to `to`.
function blocks_without_edge(fn::LLVM.Function, from::LLVM.BasicBlock, to::LLVM.BasicBlock)::Set{LLVM.BasicBlock}
    seen = Set{LLVM.BasicBlock}((fn.entry,))
    todo = LLVM.BasicBlock[fn.entry]
    while !isempty(todo)
        bb = pop!(todo)
        for next in bb.terminator.successors
            ((bb == from && next == to) || next in seen) && continue
            push!(seen, next)
            push!(todo, next)
        end
    end
    return seen
end

function blocks_without_edge(scope::OffsetScope, from::LLVM.BasicBlock, to::LLVM.BasicBlock)::Set{LLVM.BasicBlock}
    others = get(scope.others, (from, to), nothing)
    if others === nothing
        others = blocks_without_edge(from.parent, from, to)
        scope.others[(from, to)] = others
    end
    return others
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
const ARRAY_GROWTH = (
    "jl_array_grow_beg", "jl_array_grow_end", "jl_array_grow_at", "jl_array_ptr_1d_push", "jl_array_ptr_1d_append",
)
const ARRAY_RESIZES = (ARRAY_GROWTH..., "jl_array_del_beg", "jl_array_del_end", "jl_array_del_at")
# libEnzyme moves some stack slots to the heap and clears them there (`zero_allocation`).
is_zero_fill(name::String)::Bool = startswith(name, "zeroType.")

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
    is_zero_fill(fn.name) && return false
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

"""
    may_catch_errors(fn)::Bool

Whether `fn`, or a function that it calls, may go on after an error. What only runs before an
error that leaves `fn` does not count, as the code that puts together the error's message.
"""
function may_catch_errors(fn::LLVM.Function, seen::Set{LLVM.Function} = Set{LLVM.Function}())::Bool
    fn in seen && return false
    push!(seen, fn)
    resumes_after_exception(fn) && return true
    dead = guaranteed_unreachable(fn)
    for bb in fn.blocks
        bb in dead && continue
        for inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            callee = inst.called_operand
            isa(callee, LLVM.Function) && !isempty(callee.blocks) || continue
            may_catch_errors(callee, seen) && return true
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

# The tuple or object passed by value that `v` is a part of, and the byte in it where `v` begins.
function value_field(@nospecialize(v::LLVM.Value))::Tuple{LLVM.Value, Int}
    at = 0
    while isa(v, LLVM.ExtractValueInst) || isa(v, LLVM.FreezeInst)
        whole = v.operands[1]
        if isa(v, LLVM.ExtractValueInst)
            dl = v.parent.parent.parent.datalayout
            off, _ = read_plan_aggregate_offset(dl, whole.value_type, read_plan_extract_indices(v))
            at += off
        end
        v = whole
    end
    return v, at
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

# LLVM can take the first iteration out of a broadcast loop. The remaining loop starts at
# element 2 and runs only if the dimension is not 1. Both names of the array have the same size.
function excludes_singleton(scope::OffsetScope, v::LLVM.SelectInst, @nospecialize(size::LLVM.Value))::Bool
    scope.dims > 0 && size.value_type == LLVM.Int64Type() || return false
    at = known_size(scope, size, 0; direct = true)
    at === nothing && return false
    # On Julia 1.10 the word that holds a matrix's column count holds a vector's capacity.
    at in array_size_byte(1, scope.dims):sizeof(Int):array_size_byte(scope.dims, scope.dims) || return false
    for fact in scope.equal
        isa(fact.b, LLVM.ConstantInt) && convert(Int, fact.b) == 1 || continue
        branch = fact.from.terminator
        # The opposite edge of a compound condition need not imply inequality.
        isa(branch.condition, LLVM.ICmpInst) || continue
        known_size(scope, fact.a, 0; direct = true) == at || continue
        yes, no = branch.successors[1], branch.successors[2]
        other = fact.to == yes ? no : yes
        v.parent in blocks_without_edge(scope, fact.from, other) || return true
    end
    return false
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
    # Other steps of the loop may have come another way.
    picked = copy(scope.picked)
    empty!(scope.picked)
    n = iterations(scope, only(keys(split[1])))
    Base.merge!(scope.picked, picked)
    if n !== nothing && split[2] == one && n == value_offset(scope, cond.operands[1], depth + 1)
        return many
    end
    return excludes_singleton(scope, v, cond.operands[1]) ? many : nothing
end

# Only membership of parameters and their fields can change between the branch proof
# without assumptions and the one with two names of an array.
function sure_array(scope::OffsetScope, @nospecialize(base::LLVM.Value), at::Union{Nothing, Int} = nothing)::Bool
    if scope.asked !== nothing && isa(base, LLVM.Argument)
        push!(scope.asked, (base, at === nothing ? ARGUMENT_ITSELF : at))
    end
    return at === nothing ? base in scope.sure : (base, at) in scope.sure_held
end

"""
    is_the_array(scope, v)::Bool

Whether `v` is the array of `scope` whichever way the function came, and not another array that
may have other sizes.
"""
function is_the_array(
        scope::OffsetScope, @nospecialize(v::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    v = strip_casts(v)
    (sure_array(scope, v) || v in seen) && return true
    push!(seen, v)
    if isa(v, LLVM.PHIInst)
        way = get(scope.picked, v.parent, 0)
        way == 0 || return is_the_array(scope, v.incoming[way][1], seen)
        for (from, _) in v.incoming
            is_the_array(scope, from, seen) || return false
        end
        return true
    elseif isa(v, LLVM.SelectInst)
        return is_the_array(scope, v.operands[2], seen) && is_the_array(scope, v.operands[3], seen)
    elseif isa(v, LLVM.LoadInst)
        return holds_the_array(scope, v.operands[1], 0, seen)
    elseif isa(v, LLVM.ExtractValueInst)
        return sure_array(scope, value_field(v)...)
    elseif isa(v, LLVM.CallInst) && called_function_name(v) == "julia.pointer_from_objref"
        return is_the_array(scope, v.arguments[1], seen)
    end
    return false
end

# Whether `path` leads to a copy of the array that has the numbers in memory of its own.
numbers_in_copy(path::StoragePath)::Bool = path.copy != 0 && !path.deep && path.own >= max(1, length(path.fields))

# Whether the array object `v` is neither the array nor one that has the same numbers, as the
# result of `reshape`. From Julia 1.11 that is a new object that holds the memory of the array.
function is_other_array(name::NamedArray, @nospecialize(v::LLVM.Value))::Bool
    for val in (v, strip_casts(v))
        path = get(name.paths, val, nothing)
        path === nothing || numbers_in_copy(path) || return false
        for (_, held) in get(name.slots, val, ())
            numbers_in_copy(held) || return false
        end
    end
    return true
end

"""
    array_or_other(scope, v)::Bool

Whether `v` is the array of `scope` or an array that shares no memory with it, whichever way the
function came. An array made by `reshape` is neither: it has the numbers of the array and other
sizes.
"""
function array_or_other(
        scope::OffsetScope, @nospecialize(v::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    is_the_array(scope, v) && return true
    v = strip_casts(v)
    (v in scope.either || v in seen) && return true
    push!(seen, v)
    if isa(v, LLVM.PHIInst)
        for (from, _) in v.incoming
            array_or_other(scope, from, seen) || return false
        end
        return true
    elseif isa(v, LLVM.SelectInst)
        return array_or_other(scope, v.operands[2], seen) && array_or_other(scope, v.operands[3], seen)
    elseif isa(v, LLVM.LoadInst) && holds_array_or_other(scope, v.operands[1], 0, seen)
        return true
    elseif isa(v, LLVM.ExtractValueInst) && value_field(v) in scope.either_held
        return true
    end
    for name in scope.names
        is_other_array(name, v) || return false
    end
    return true
end

# The same for what the memory at byte `at` of `ptr` holds.
function holds_array_or_other(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value), at::Int, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    base, more = constant_place(scope, ptr)
    more === nothing && return false
    is_stack_slot(base) || return (base, at + more) in scope.either_held || sure_array(scope, base, at + more)
    return only_stores_array(scope, base, at + more, seen, true)
end

# The pointer that `ptr` is computed from, and its byte offset there if it is a constant.
function constant_place(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value),
    )::Tuple{LLVM.Value, Union{Nothing, Int}}
    base, offset = pointer_place(scope, ptr)
    return base, offset === nothing ? nothing : constant_part(offset)
end

# An access through `array` only reaches the array of `scope` if `array` is that array. Take it to
# be, with the sizes of the array, and give what to undo (`forget_array!`). A value in a loop may
# be another array in the next step.
function take_as_array!(scope::OffsetScope, array::LLVM.Value)::Vector{Tuple{LLVM.Value, Int}}
    taken = Tuple{LLVM.Value, Int}[]
    is_the_array(scope, array) && return taken
    (isa(array, LLVM.Instruction) && innermost_loop(scope, array.parent) != 0) && return taken
    array_or_other(scope, array) || return taken
    push!(scope.sure, array)
    push!(taken, (array, -1))
    if isa(array, LLVM.LoadInst)
        base, at = constant_place(scope, array.operands[1])
        # Every load from there gives the same array.
        if at !== nothing && (base, at) in scope.either_held
            push!(scope.sure_held, (base, at))
            push!(taken, (base, at))
        end
    end
    return taken
end

function forget_array!(scope::OffsetScope, taken::Vector{Tuple{LLVM.Value, Int}})::Nothing
    for (val, at) in taken
        at < 0 ? delete!(scope.sure, val) : delete!(scope.sure_held, (val, at))
    end
    return nothing
end

# Whether the memory at byte `at` of `ptr` never holds anything but the array.
function holds_the_array(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value), at::Int, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    base, more = constant_place(scope, ptr)
    more === nothing && return false
    is_stack_slot(base) || return sure_array(scope, base, at + more)
    return only_stores_array(scope, base, at + more, seen)
end

# Whether all that is written to the pointer at byte `at` of the stack slot `slot` is the array, or
# with `other` the array or one that shares nothing with it. Julia 1.12 clears a slot before it is
# set, and no array is read from a cleared one.
function only_stores_array(
        scope::OffsetScope, slot::LLVM.Instruction, at::Int, seen::Set{LLVM.Value}, other::Bool = false,
    )::Bool
    stores = slot_stores(slot)
    stores === nothing && return false
    dl = LLVM.parent(LLVM.parent(slot.parent)).datalayout
    stored = false
    for (off, val) in stores.values
        (off < at + sizeof(Int) && at < off + Int(LLVM.abi_size(dl, val.value_type))) || continue
        if read_plan_is_aggregate(val.value_type)
            base, from = value_field(val)
            sure_array(scope, base, from + at - off) ||
                (other && (base, from + at - off) in scope.either_held) || return false
            stored = true
            continue
        end
        (off == at && isa(val.value_type, LLVM.PointerType)) || return false
        (other ? array_or_other(scope, val, seen) : is_the_array(scope, val, seen)) || return false
        stored = true
    end
    return stored
end

# What a function stores in a stack slot, with the byte where each value goes, and the bytes that it
# clears.
struct SlotStores
    values::Vector{Tuple{Int, LLVM.Value}}
    cleared::Vector{UnitRange{Int}}
end

# What the function stores in the stack slot `slot`, also by copying from another slot; `nothing` if
# more may be written there. The reverse pass moves slots to the heap (`is_stack_slot`).
function slot_stores(slot::LLVM.Instruction, depth::Int = 0)::Union{Nothing, SlotStores}
    stores = SlotStores(Tuple{Int, LLVM.Value}[], UnitRange{Int}[])
    todo = Tuple{LLVM.Value, Int}[(slot, 0)]
    while !isempty(todo)
        ptr, off = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, (user, off))
            elseif isa(user, LLVM.GetElementPtrInst)
                more = constant_gep_offset(user)
                more === nothing && return nothing
                push!(todo, (user, off + more))
            elseif isa(user, LLVM.StoreInst)
                val = user.operands[1]
                val == ptr && return nothing
                if stores_zero_word(user) || no_tape(val)
                    push!(stores.cleared, off:(off + sizeof(Int) - 1))
                else
                    push!(stores.values, (off, val))
                end
            elseif isa(user, LLVM.CallInst)
                nm = called_function_name(user)
                (is_storage_neutral_call(nm) || public_runtime_name(nm) in OBJECT_ID_CALLS) && continue
                if (startswith(nm, "llvm.memset.") || is_zero_fill(nm)) && length(user.arguments) >= 3
                    byte, len = user.arguments[2], user.arguments[3]
                    (isa(byte, LLVM.ConstantInt) && isa(len, LLVM.ConstantInt) && convert(Int, byte) == 0) || return nothing
                    push!(stores.cleared, off:(off + convert(Int, len) - 1))
                    continue
                elseif (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) && user.arguments[1] == ptr
                    (depth < 3 && add_copied_stores!(stores, user, off, depth)) || return nothing
                    continue
                end
                called = user.called_operand
                isa(called, LLVM.Function) || return nothing
                for (i, op) in enumerate(user.arguments)
                    op == ptr || continue
                    (i <= length(called.parameters) && is_readonly_parameter(user, called, i)) || return nothing
                end
            elseif !isa(user, LLVM.LoadInst)
                return nothing
            end
        end
    end
    return stores
end

# Add what `copy`, a `memcpy` to byte `to` of a slot, takes from another slot. `false` if that is not
# known.
function add_copied_stores!(stores::SlotStores, copy::LLVM.CallInst, to::Int, depth::Int)::Bool
    from, start = constant_field_pointer(copy.arguments[2])
    len = copy.arguments[3]
    (is_stack_slot(from) && isa(len, LLVM.ConstantInt)) || return false
    copied = slot_stores(from, depth + 1)
    copied === nothing && return false
    range = start:(start + convert(Int, len) - 1)
    for bytes in copied.cleared
        both = intersect(bytes, range)
        isempty(both) || push!(stores.cleared, both .+ (to - start))
    end
    dl = LLVM.parent(LLVM.parent(copy.parent)).datalayout
    for (off, val) in copied.values
        bytes = off:(off + Int(LLVM.abi_size(dl, val.value_type)) - 1)
        isempty(intersect(bytes, range)) && continue
        issubset(bytes, range) || return false
        push!(stores.values, (to + off - start, val))
    end
    return true
end

# The byte at which the array object has the size that `v` is, or `nothing`.
function size_byte(scope::OffsetScope, @nospecialize(v::LLVM.Value))::Union{Nothing, Int}
    v.value_type == LLVM.Int64Type() || return nothing
    offset = value_offset(scope, v)
    length(offset) == 1 || return nothing
    product, factor = first(offset)
    return factor == 1 && length(product) == 1 && product[1][1] == ARRAY_SIZE ? product[1][2] : nothing
end

# What an earlier branch tells about `v`: that it is a size of the array.
function equal_size(scope::OffsetScope, @nospecialize(v::LLVM.Value), depth::Int)::Union{Nothing, Offset}
    # Another step of a loop may have another value, and no such branch.
    (isa(v, LLVM.Instruction) && innermost_loop(scope, v.parent) != 0) && return nothing
    isempty(scope.blocks) && return nothing
    for fact in scope.equal
        (v == fact.a || v == fact.b) || continue
        at = known_size(scope, v == fact.a ? fact.b : fact.a, depth + 1)
        at === nothing && continue
        others = blocks_without_edge(scope, fact.from, fact.to)
        any(in(others), scope.blocks) || return symbol_offset((ARRAY_SIZE, at))
    end
    return nothing
end

# The byte at which the array object has the size that `v` reads from it or was given.
# A guard outside a loop must hold independently of the path picked for an access in the loop.
function known_size(scope::OffsetScope, @nospecialize(v::LLVM.Value), depth::Int; direct::Bool = false)::Union{Nothing, Int}
    scope.sizes_fixed || return nothing
    haskey(scope.sizes, v) && return scope.sizes[v]
    (isa(v, LLVM.LoadInst) && depth <= 24) || return nothing
    if direct
        root, at = constant_field_pointer(v.operands[1])
    else
        root, offset = pointer_place(scope, v.operands[1], depth + 1)
        at = offset === nothing ? nothing : constant_part(offset)
        at === nothing && return nothing
    end
    haskey(scope.sizes_held, (root, at)) && return scope.sizes_held[(root, at)]
    return at >= FIRST_SIZE_BYTE && (direct ? sure_array(scope, root) : is_the_array(scope, root)) ? at : nothing
end

# The first byte of an array object that holds a size; data and flags come before.
const FIRST_SIZE_BYTE = VERSION < v"1.11-" ? 8 : 16

function value_offset(scope::OffsetScope, @nospecialize(v::LLVM.Value), depth::Int = 0)::Offset
    # Narrower integers wrap elsewhere.
    v.value_type == LLVM.Int64Type() || return unknown_offset(scope, v)
    isa(v, LLVM.ConstantInt) && return constant_offset(convert(Int, v))
    at = known_size(scope, v, depth)
    at === nothing || return symbol_offset((ARRAY_SIZE, at))
    (isa(v, LLVM.Instruction) && depth <= 24) || return unknown_offset(scope, v)
    found = nothing
    if isa(v, LLVM.PHIInst)
        way = get(scope.picked, v.parent, 0)
        way == 0 || return value_offset(scope, v.incoming[way][1], depth + 1)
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
    found === nothing && (found = equal_size(scope, v, depth))
    return found === nothing ? unknown_offset(scope, v) : found
end

# The pointer that `ptr` is computed from, and its byte offset there if it is known.
function pointer_place(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value), depth::Int = 0,
    )::Tuple{LLVM.Value, Union{Nothing, Offset}}
    ptr = strip_casts(ptr)
    offset = Offset()
    while true
        if isa(ptr, LLVM.PHIInst) && haskey(scope.picked, ptr.parent)
            ptr = strip_casts(ptr.incoming[scope.picked[ptr.parent]][1])
            continue
        end
        isa(ptr, LLVM.GetElementPtrInst) || break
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

# The choice between arrays, or between their data, that decides which array `ptr` points into.
function array_choice(scope::OffsetScope, @nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.PHIInst}
    base, _ = pointer_place(scope, ptr)
    if isa(base, LLVM.CallInst) && called_function_name(base) == "julia.gc_loaded"
        base, _ = pointer_place(scope, base.arguments[2])
    end
    if isa(base, LLVM.LoadInst)
        base, _ = pointer_place(scope, base.operands[1])
    end
    return isa(base, LLVM.PHIInst) && loop_with_header(scope, base.parent) == 0 ? base : nothing
end

# The offset `at` in the data of `array`, which holds if `array` is the array (`take_as_array!`).
struct PlacedOffset
    array::LLVM.Value
    at::Offset
end

is_same_place(a::PlacedOffset, b::PlacedOffset)::Bool = a.array == b.array && a.at == b.at

"""
    element_offsets(scope, ptr, name)::Union{Nothing, Vector{PlacedOffset}}

The byte offsets that `ptr` may have in the data of the array (`element_place`); `nothing` if one
is unknown. Where the function picks the array, as broadcasting picks between it and a copy, it
may pick the offset with it, so each way into that block gives an offset. A way on which it picks
an array with other numbers than `name` reaches (`is_other_array`) gives none.

An offset holds for every run of the access that came that way. Runs in other steps may have come
another way, so how often a loop runs must not depend on the way (`broadcast_index`).
"""
function element_offsets(
        scope::OffsetScope, @nospecialize(ptr::LLVM.Value), name::NamedArray, depth::Int = 0,
    )::Union{Nothing, Vector{PlacedOffset}}
    choice = depth < 8 ? array_choice(scope, ptr) : nothing
    if choice === nothing
        place = element_place(scope, ptr)
        (place !== nothing && place[1] in scope.arrays) || return nothing
        taken = take_as_array!(scope, place[1])
        if !isempty(taken)
            place = element_place(scope, ptr)::Tuple{LLVM.Value, Offset}
            forget_array!(scope, taken)
        end
        return PlacedOffset[PlacedOffset(place...)]
    end
    found = PlacedOffset[]
    for (i, (way, _)) in enumerate(choice.incoming)
        is_other_array(name, way) && continue
        scope.picked[choice.parent] = i
        offsets = element_offsets(scope, ptr, name, depth + 1)
        delete!(scope.picked, choice.parent)
        (offsets === nothing || length(found) > 64) && return nothing
        for offset in offsets
            any(Base.Fix1(is_same_place, offset), found) || push!(found, offset)
        end
    end
    return found
end

## Iterations

# Whether `symbol` may change while loop `i` runs.
function varies_in_loop(scope::OffsetScope, i::Int, symbol::OffsetSymbol)::Bool
    kind, k = symbol
    kind == LOOP_STEP && return scope.loops[k].header in scope.loops[i].blocks
    return kind == STEP_VALUE && (scope.unknowns[k]::LLVM.Instruction).parent in scope.loops[i].blocks
end

# The iterations of loop `i` if it leaves when `counter` equals `bound`.
function iterations_to(scope::OffsetScope, i::Int, bound::Offset, counter::Offset)::Union{Nothing, Offset}
    left = plus(bound, counter, -1)
    step = OffsetSymbol[(LOOP_STEP, i)]
    factor = -get(left, step, 0)
    abs(factor) == 1 || return nothing
    delete!(left, step)
    for product in keys(left), symbol in product
        varies_in_loop(scope, i, symbol) && return nothing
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
    # It goes on where the two differ.
    branch.successors[cond.predicate == LLVM.API.LLVMIntEQ ? 2 : 1] == scope.loops[i].header || return nothing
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

# `factor` without its sign if each step of the loop moves an access of `bytes` bytes to others.
function moved_bytes(factor::Offset, bytes::Int)::Union{Nothing, Offset}
    for moved in (factor, times(-1, factor))
        is_nonnegative(plus(moved, constant_offset(-bytes))) && return moved
    end
    return nothing
end

# How many steps of each loop before a read its element was written, if `distance` is the
# offset written less the one read in the same step. `nothing` if that is not unique.
function steps_since_write(
        distance::Offset, factors::Vector{Offset}, most::Vector{Union{Nothing, Offset}}, bytes::Int,
    )::Union{Nothing, Vector{Int}}
    # A loop that does not move the offsets reaches the same element in every step.
    for factor in factors
        (length(factor) == 1 && moved_bytes(factor, bytes) !== nothing) || return nothing
    end
    steps = zeros(Int, length(factors))
    for (product, n) in distance
        found = false
        for (i, factor) in enumerate(factors)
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

# Whether `write` never runs before `read` in one step of the loops around both, of which `inner` is
# the innermost (0 if there is none).
function runs_first(scope::OffsetScope, read::LLVM.Instruction, write::LLVM.Instruction, inner::Int)::Bool
    read.parent == write.parent && return comes_before(read, write)
    inner == 0 && return false
    header = scope.loops[inner].header
    seen = Set{LLVM.BasicBlock}()
    todo = LLVM.BasicBlock[write.parent]
    while !isempty(todo)
        for bb in pop!(todo).terminator.successors
            # The next step starts at the header.
            (bb == header || bb in seen) && continue
            bb == read.parent && return false
            push!(seen, bb)
            push!(todo, bb)
        end
    end
    return true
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
        # The offsets have to move by the same amount in every step.
        is_fixed(factor) || return false
        push!(common, i)
        push!(factors, factor)
        push!(most, most_iterations(scope, i))
    end
    in_read = offset_range(scope, reads..., common)
    in_written = offset_range(scope, writes..., common)
    (in_read === nothing || in_written === nothing) && return false
    # Written less read, in one step of the common loops.
    low, high = plus(in_written[1], in_read[2], -1), plus(in_written[2], in_read[1], -1)
    reads_first = runs_first(scope, read, write, isempty(common) ? 0 : last(common))
    counted = !any(isnothing, most)
    if low == high && !isempty(common) && counted
        steps = steps_since_write(low, factors, most, bytes)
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
    (apart || reads_first) || return false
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
    moved = Offset[]
    for factor in factors
        by = moved_bytes(factor, bytes)
        by === nothing && return false
        push!(moved, by)
    end
    order = sort_by_size(moved)
    for k in 2:length(order)
        small, large = order[k - 1], order[k]
        n = most[small]
        n === nothing && return false
        is_nonnegative(plus(moved[large], times(n, moved[small]), -1)) || return false
    end
    return true
end

## What a function does with an array under each of two names

# No read through the `Const` name may follow a store through the other. All that may are proved
# to read each element first, if both names have the same data and sizes, or if they are one array
# object. Or some may see what was stored.
const NO_LATE_READ = 0x00
const READS_FIRST = 0x01
const READS_FIRST_IN_ONE = 0x02
const LATE_READ = 0x03

struct LateReads
    kind::UInt8
    read::Union{Nothing, LLVM.Instruction}
    write::Union{Nothing, LLVM.Instruction}
end
const NO_LATE_READS = LateReads(NO_LATE_READ, nothing, nothing)

# Where a function has an array from: an argument given as `Const` or as `Duplicated`, or a global. Only the
# second has a derivative.
@enum ArraySource FROM_CONST FROM_DUPLICATED FROM_GLOBAL

"""
    ArgumentArray(source, position, at, T, fixed, view, reached = nothing)

An array of numbers of type `T` that the caller of the differentiated function has given: its
argument `position` (`ARGUMENT_ITSELF`), or one that this argument, a tuple or an object, refers
to at byte `at`. `fixed` says that nothing can put another array in that place. `view` is the type
of the view that is there, if the array is the parent of one. An array that the function has from
a global instead is `reached`, and has no position.

For arrays reached through another object (`arrays_behind_objects.jl`), the search for
late reads takes that object for the array. Keep its type in `T` for a concrete mutable
record, and `Nothing` otherwise. Only directly accessible arrays have an array type here.
"""
struct ArgumentArray
    source::ArraySource
    position::Int
    at::Int
    T::DataType
    fixed::Bool
    view::Union{Nothing, DataType}
    reached::Union{Nothing, GlobalArray}
end
ArgumentArray(source::ArraySource, position::Int, at::Int, T::DataType, fixed::Bool, view::Union{Nothing, DataType}) =
    ArgumentArray(source, position, at, T, fixed, view, nothing)
const ARGUMENT_ITSELF = -1
is_behind_object(array::ArgumentArray)::Bool = !(array.T <: Array)

# The parameters of a function that point into an array, with where each points, and those that
# point to memory holding such pointers (`callee_storage_use`). `sure` and `sure_held` are those of
# them that are the array object itself on every path (`is_the_array`), `either` and `either_held`
# those that may also be an array that shares nothing with it (`array_or_other`). The function may also
# reach the array through `globals`. `behind` is as in `NamedArray`.
struct ArrayRoots
    direct::Vector{Tuple{Int, StoragePath}}
    held::Vector{Tuple{Int, Int, StoragePath}}
    sure::Vector{Int}
    sure_held::Vector{Tuple{Int, Int}}
    either::Vector{Int}
    either_held::Vector{Tuple{Int, Int}}
    globals::Vector{GlobalArray}
    behind::Bool
end
ArrayRoots(globals::Vector{GlobalArray} = GlobalArray[], behind::Bool = false) = ArrayRoots(
    Tuple{Int, StoragePath}[], Tuple{Int, Int, StoragePath}[], Int[], Tuple{Int, Int}[], Int[], Tuple{Int, Int}[], globals, behind,
)
function ArrayRoots(array::ArgumentArray)
    reached = array.reached
    reached === nothing || return ArrayRoots(GlobalArray[reached], is_behind_object(array))
    roots = ArrayRoots(GlobalArray[], is_behind_object(array))
    if array.at == ARGUMENT_ITSELF
        push!(roots.direct, (array.position, object_path()))
        push!(roots.sure, array.position)
    else
        push!(roots.held, (array.position, array.at, object_path()))
        array.fixed && push!(roots.sure_held, (array.position, array.at))
    end
    return roots
end

# Any of `arrays`, none of them for sure.
function ArrayRoots(arrays::Vector{ArgumentArray})
    roots = ArrayRoots(GlobalArray[], any(is_behind_object, arrays))
    for array in arrays
        one = ArrayRoots(array)
        append!(roots.direct, one.direct)
        append!(roots.held, one.held)
        append!(roots.globals, one.globals)
    end
    return roots
end

# The parameters of a function that are sizes of the array, and those that point to memory holding
# sizes, with the byte there and the byte at which the array object has the size.
struct SizeRoots
    direct::Vector{Tuple{Int, Int}}
    held::Vector{Tuple{Int, Int, Int}}
end
SizeRoots() = SizeRoots(Tuple{Int, Int}[], Tuple{Int, Int, Int}[])

# Whether only one store writes to the word at byte `at`, and nothing clears it: a size may be zero.
function stored_once(dl::LLVM.DataLayout, stores::SlotStores, at::Int)::Bool
    for bytes in stores.cleared
        isempty(intersect(bytes, at:(at + sizeof(Int) - 1))) || return false
    end
    n = 0
    for (off, val) in stores.values
        n += off < at + sizeof(Int) && at < off + Int(LLVM.abi_size(dl, val.value_type))
    end
    return n == 1
end

# How the parameters of the callee of `call` give it sizes of the array.
function callee_sizes(call::LLVM.CallInst, scope::OffsetScope)::SizeRoots
    called = call.called_operand::LLVM.Function
    dl = called.parent.datalayout
    roots = SizeRoots()
    for (i, op) in enumerate(call.arguments)
        i <= length(called.parameters) || continue
        if !isa(op.value_type, LLVM.PointerType)
            at = size_byte(scope, op)
            at === nothing || push!(roots.direct, (i, at))
            continue
        end
        is_readonly_parameter(call, called, i) || continue
        base, from = constant_field_pointer(op)
        is_stack_slot(base) || continue
        stores = slot_stores(base)
        stores === nothing && continue
        for (off, val) in stores.values
            at = size_byte(scope, val)
            (at !== nothing && stored_once(dl, stores, off)) && push!(roots.held, (i, off - from, at))
        end
    end
    return roots
end

# Whether `fn` cannot reach the array.
function reaches_nothing(fn::LLVM.Function, roots::ArrayRoots)::Bool
    for array in roots.globals
        fn in array.users && return false
    end
    return isempty(roots.direct) && isempty(roots.held)
end

# What tells whether a stored value may carry a derivative (`may_be_active`).
const ActivitySource = Union{Nothing, GradientUtils, DerivedValues}

"""
    ArrayWalk(sizes_fixed, catches)

State of a search for late reads (`late_reads`). `sizes_fixed` says that nothing resizes the
array and `catches` that code may go on after an exception. `escapes` says that a reference to the array which the
code hands on to where the search does not follow it, as to a call by run-time dispatch or an object, may be used for
a store. That holds for a `Duplicated` array (`escape_counts`). For others, only stores that the code shows count: most
code hands on a global array, or one of a model, to read it. `one` restricts reads in the differentiated
function when a recursive call reaches it again under the one-array assumption. `active` are the functions
being searched further up, and `known` tells which callees read, or with `true` write, elements that they
reach through some parameters, and when. `derived` are the values in the callees that may depend on an
argument with a derivative. Only `facts` can be shared across walks with different policies.
"""
struct ArrayWalk
    summaries::StorageSummaries
    sizes_fixed::Bool
    dims::Int
    catches::Bool
    facts::Dict{LLVM.Function, OffsetFacts}
    one::Union{Nothing, Tuple{LLVM.Function, Set{LLVM.BasicBlock}}}
    active::Set{LLVM.Function}
    known::Dict{Tuple{LLVM.Function, Vector{Tuple{Int, StoragePath}}, Vector{Tuple{Int, Int, StoragePath}}, Vector{GlobalArray}, Bool, Bool, Vector{Bool}, Bool}, UInt8}
    derived::Dict{Tuple{LLVM.Function, Vector{Bool}}, DerivedValues}
    from_globals::Bool
    escapes::Bool
end
ArrayWalk(
    sizes_fixed::Bool, catches::Bool; from_globals::Bool = false, escapes::Bool = true,
    facts::Dict{LLVM.Function, OffsetFacts} = Dict{LLVM.Function, OffsetFacts}(), dims::Int = 0,
) = ArrayWalk(
    StorageSummaries(true; choices = true), sizes_fixed, dims, catches, facts, nothing, Set{LLVM.Function}(),
    fieldtype(ArrayWalk, :known)(), fieldtype(ArrayWalk, :derived)(), from_globals, escapes,
)

function offset_facts!(walk::ArrayWalk, fn::LLVM.Function)::OffsetFacts
    haskey(walk.facts, fn) || (walk.facts[fn] = OffsetFacts(fn))
    return walk.facts[fn]
end

# The instructions that can access an array through a value, in function order.
# Share only facts about the unmodified function. Whether a use really accesses
# elements still depends on the paths, activity and escape policy of this walk.
struct ArrayAccessIndex
    dead::Set{LLVM.BasicBlock}
    loads::SlotLoadCache
    instructions::Vector{LLVM.Instruction}
    through::Dict{LLVM.Value, Vector{Int}}
    through_slot::Dict{LLVM.Value, Vector{Int}}
end

function ArrayAccessIndex(fn::LLVM.Function)
    instructions = LLVM.Instruction[]
    through = Dict{LLVM.Value, Vector{Int}}()
    through_slot = Dict{LLVM.Value, Vector{Int}}()
    for bb in fn.blocks, inst in bb.instructions
        i = length(instructions) + 1
        if isa(inst, LLVM.LoadInst) || isa(inst, LLVM.PtrToIntInst)
            push!(get!(Vector{Int}, through, inst.operands[1]), i)
        elseif isa(inst, LLVM.StoreInst)
            push!(get!(Vector{Int}, through, inst.operands[2]), i)
        elseif isa(inst, LLVM.CallInst)
            # A callee can reach a global without receiving it as an argument.
            called = inst.called_operand
            isa(called, LLVM.Function) && push!(get!(Vector{Int}, through, called), i)
            for op in inst.arguments
                push!(get!(Vector{Int}, through, op), i)
                # callee_roots also follows pointers passed as integers, and
                # reaches_array looks through a constant offset from a slot.
                if isa(op, LLVM.PtrToIntInst)
                    push!(get!(Vector{Int}, through, op.operands[1]), i)
                end
                base, _ = constant_field_pointer(op)
                push!(get!(Vector{Int}, through_slot, base), i)
            end
        else
            continue
        end
        push!(instructions, inst)
    end
    return ArrayAccessIndex(guaranteed_unreachable(fn), SlotLoadCache(), instructions, through, through_slot)
end

function access_candidates(index::ArrayAccessIndex, name::NamedArray)::Vector{Int}
    ids = Int[]
    for ptr in keys(name.paths)
        append!(ids, get(index.through, ptr, ()))
    end
    for slot in keys(name.slots)
        append!(ids, get(index.through_slot, slot, ()))
    end
    for array in name.globals, fn in array.users
        append!(ids, get(index.through, fn, ()))
    end
    # Calls can be reached in more than one way. The first witness must
    # still be the same one as in the full scan, regardless of dictionary order.
    return unique!(sort!(ids))
end

function NamedArray(
        fn::LLVM.Function, roots::ArrayRoots, summaries::StorageSummaries, follows_return::Bool = false,
        index::Union{Nothing, ArrayAccessIndex} = nothing,
    )
    direct = Tuple{LLVM.Value, StoragePath}[]
    for (i, path) in roots.direct
        param = fn.parameters[i]
        if isa(param.value_type, LLVM.IntegerType)
            for ptr in pointers_from_address(param)
                push!(direct, (ptr, ptr.operands[1] == param ? path : whole_block(path)))
            end
        else
            push!(direct, (param, path))
        end
    end
    held = Tuple{LLVM.Value, Int, StoragePath}[]
    for (i, at, path) in roots.held
        push!(held, (fn.parameters[i], at, path))
    end
    for array in roots.globals
        for object in get(array.objects, fn, ())
            push!(direct, (object, object_path()))
        end
        # Something in the object, at a place that is not known.
        for object in get(array.behind, fn, ())
            push!(direct, (object, StoragePath(Int[], ANY_OFFSET, true)))
        end
    end
    paths = Dict{LLVM.Value, StoragePath}()
    slots = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    dead = index === nothing ? guaranteed_unreachable(fn) : index.dead
    loads = index === nothing ? nothing : index.loads
    use = storage_use(direct, held, fn, nothing, summaries, paths, false, slots, follows_return, dead, loads)
    return NamedArray(use, paths, slots, roots.globals, roots.behind)
end

# Whether `ptr` may lead to the numbers of the array, not only to those of a copy.
function reaches_numbers(name::NamedArray, @nospecialize(ptr::LLVM.Value))::Bool
    path = get(name.paths, ptr, nothing)
    return path !== nothing && !numbers_in_copy(path)
end

# The same for the elements only: a number at `ptr` is not a size of the array.
function reaches_elements(name::NamedArray, @nospecialize(ptr::LLVM.Value))::Bool
    path = get(name.paths, ptr, nothing)
    return path !== nothing && in_elements(name, path) && !numbers_in_copy(path)
end

function has_body(call::LLVM.CallInst)::Bool
    called = call.called_operand
    return isa(called, LLVM.Function) && !isempty(called.blocks)
end

# Calls that compute a number from the address of an array object.
const OBJECT_ID_CALLS = ("jl_object_id", "jl_object_id_")

# Calls that only give another pointer to the array, which the walk follows.
const ARRAY_POINTER_CALLS = ("julia.gc_loaded", "julia.pointer_from_objref", DATA_AT_DISTANCE, ARRAY_RESHAPES...)

# Whether `fn` is the C function that compares two pieces of memory, as `==` does for arrays of integers, also under
# the name of a call site (`known_blas_routine`). It stores nothing, and how they compare has no derivative.
compares_memory(fn::LLVM.Function)::Bool =
    isempty(fn.blocks) && something(enzyme_math_name(fn), fn.name) in ("memcmp", "_platform_memcmp")

# A function that calls itself with the next object of a list would reach ever longer paths. No array of
# numbers has a path of this length.
const MAX_CALLEE_PATH = 8

# `path`, or all that lies below its first blocks if it is longer than `MAX_CALLEE_PATH`.
bounded_path(path::StoragePath)::StoragePath = length(path.fields) <= MAX_CALLEE_PATH ? path :
    StoragePath(path, path.fields[1:MAX_CALLEE_PATH], ANY_OFFSET, true)

# How the parameters of the callee of `call` reach the array. Without `scope`, none is sure.
function callee_roots(
        call::LLVM.CallInst, name::NamedArray, scope::Union{Nothing, OffsetScope} = nothing,
    )::ArrayRoots
    called = call.called_operand::LLVM.Function
    roots = ArrayRoots(name.globals, name.behind)
    for (i, op) in enumerate(call.arguments)
        i <= length(called.parameters) || continue
        path = get(name.paths, passes_address(call, i) ? op.operands[1] : op, nothing)
        path === nothing || numbers_in_copy(path) || push!(roots.direct, (i, bounded_path(path)))
        base, off = constant_field_pointer(op)
        haskey(name.paths, base) && continue
        inside = get(name.slots, base, nothing)
        inside === nothing && continue
        for (at, held_path) in inside
            numbers_in_copy(held_path) && continue
            (at == ANY_OFFSET || at >= off) && push!(roots.held, (i, offset_from(at, off), bounded_path(held_path)))
        end
    end
    scope === nothing && return roots
    for (i, _) in roots.direct
        if is_the_array(scope, call.arguments[i])
            push!(roots.sure, i)
        elseif array_or_other(scope, call.arguments[i])
            push!(roots.either, i)
        end
    end
    for (i, at, _) in roots.held
        at == ANY_OFFSET && continue
        if holds_the_array(scope, call.arguments[i], at)
            push!(roots.sure_held, (i, at))
        elseif holds_array_or_other(scope, call.arguments[i], at)
            push!(roots.either_held, (i, at))
        end
    end
    return roots
end

# A load or store of elements at `ptr`, or a call that reads or writes some (`nothing`). With
# `later`, it may happen at any time after `inst`.
struct ArrayAccess
    inst::LLVM.Instruction
    ptr::Union{Nothing, LLVM.Value}
    bytes::Int
    later::Bool
end
ArrayAccess(inst::LLVM.Instruction, later::Bool = false) = ArrayAccess(inst, nothing, 0, later)

# Whether only comparisons and conversions to integers use the number `val`, or what is
# computed from it. They have no derivative. With `kept_in`, it may also be stored in that array.
function only_compared(
        @nospecialize(val::LLVM.Value), kept_in::Union{Nothing, NamedArray} = nothing, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        (isa(user, LLVM.FCmpInst) || isa(user, LLVM.ICmpInst) || isa(user, LLVM.FPToSIInst) || isa(user, LLVM.FPToUIInst)) && continue
        kept_in !== nothing && isa(user, LLVM.StoreInst) && user.operands[2] != val &&
            reaches_elements(kept_in, user.operands[2]) && continue
        (isa(user, FloatStep) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)) || return false
        only_compared(user, kept_in, seen) || return false
    end
    return true
end

# When a call reads or writes elements of an array: never, while it runs, or also at any later time.
const NOT_ACCESSED = 0x00
const DURING_CALL = 0x01
const ANY_LATER_TIME = 0x02
# While the callee is searched, and once the search met it again in a recursive call.
const IN_SEARCH = 0x03
const MET_IN_SEARCH = 0x04

# Whether only numbers are read from the object at `ptr`, as from the box of the number that a
# call through run-time dispatch returns, or its type.
function only_numbers_read(@nospecialize(ptr::LLVM.Value), depth::Int = 0)::Bool
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.LoadInst)
            holds_pointer(user.value_type) && return false
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            (depth < 6 && only_numbers_read(user, depth + 1)) || return false
        elseif isa(user, LLVM.CallInst)
            is_storage_neutral_call(called_function_name(user)) || return false
        elseif !isa(user, LLVM.ICmpInst)
            return false
        end
    end
    return true
end

# Whether `call`, which gets the array and has no body, may return the array or something that
# holds it, and the walk does not follow that.
function may_return_array(call::LLVM.CallInst, name::NamedArray)::Bool
    holds_pointer(call.value_type) || return false
    (haskey(name.paths, call) || haskey(name.slots, call)) && return false
    return !only_numbers_read(call)
end

# Whether `path` leads to elements of an array of numbers. The array object holds sizes and, from
# Julia 1.11 on, a reference to a memory object, which has its length and the address of its data.
function in_elements(path::StoragePath)::Bool
    path.deep && return true
    isempty(path.fields) && return false
    return VERSION < v"1.11-" || path.fields != [sizeof(Int)]
end

# The same through `name`. If that stands for all that one can reach from an object, only the numbers
# in the object itself are no elements of an array.
in_elements(name::NamedArray, path::StoragePath)::Bool =
    name.behind ? path.deep || !isempty(path.fields) : in_elements(path)

# Whether `load` may read a number with a derivative from what one can reach from an object, not a
# reference or a size: LLVM may load a number as an integer to store it elsewhere.
function may_load_number(load::LLVM.LoadInst)::Bool
    ty = load.value_type
    holds_float(ty) && return true
    holds_pointer(ty) && return false
    for u in load.uses
        user = u.user
        isa(user, LLVM.StoreInst) && user.operands[1] == load && return true
        isa(user, LLVM.BitCastInst) && holds_float(user.value_type) && return true
    end
    return false
end

# Whether `copy` may take references from what one can reach from an object to a place that the walk
# does not follow.
function copies_references(copy::LLVM.CallInst, name::NamedArray)::Bool
    path = get(name.paths, copy.arguments[2], nothing)
    (path === nothing || numbers_in_copy(path)) && return false
    into, _ = constant_field_pointer(copy.arguments[1])
    (haskey(name.slots, into) || haskey(name.paths, into)) && return false
    return reads_copied_references(copy, enzyme_context())
end

# Whether what `copy` takes from the array object itself includes how to reach the elements.
function copies_reference(copy::LLVM.CallInst, name::NamedArray)::Bool
    path = get(name.paths, copy.arguments[2], nothing)
    (path === nothing || numbers_in_copy(path) || in_elements(path)) && return false
    isempty(path.fields) && 0 <= path.offset && path.offset >= FIRST_SIZE_BYTE && return false
    into, _ = constant_field_pointer(copy.arguments[1])
    return !haskey(name.slots, into)
end

# Whether `call` stores in nothing that its arguments lead to, so not in the array of `name` either. The author of a
# rule declares that with `EnzymeRules.has_readonly_rule`, also for a function with calls that this search cannot
# follow. Such a function still stores what it returns in memory of the caller.
function only_reads_arguments(call::LLVM.CallInst, name::NamedArray)::Bool
    fn = call.called_operand
    is_marked_readonly(call.function_attributes) || (isa(fn, LLVM.Function) && is_marked_readonly(fn.function_attributes)) || return false
    for (i, arg) in enumerate(call.arguments)
        any(is_result_slot_attr, call_argument_attributes(call, i)) && reaches_array(name, arg) && return false
    end
    return true
end
# The references in an argument are marked like those in a result, but the function only reads them.
is_result_slot_attr(attr::LLVM.Attribute)::Bool = is_sret_like_attr(attr) && attr.kind != "enzymejl_rooted_typ"
is_marked_readonly(attrs)::Bool = haskey(attrs, "enzyme_ReadOnlyOrThrow") || haskey(attrs, "enzyme_LocalReadOnlyOrThrow")

# The arguments through which `call` may read elements, or with `writes` store some. Where Julia's runtime copies
# elements without references, it only reads the source and only stores in the destination. References lead from the
# copy to the same arrays, so both sides count for those.
function accessed_arguments(call::LLVM.CallInst, writes::Bool)::UnitRange{Int}
    arguments = call.arguments
    all = 1:length(arguments)
    @static if VERSION >= v"1.11-"
        public_runtime_name(called_function_name(call)) == "jl_genericmemory_copyto" && length(all) == 5 || return all
        for memory in (arguments[3], arguments[1])
            known, T, _ = abs_typeof(memory, enzyme_context())
            known && T isa DataType && T <: GenericMemory && isconcretetype(T) || continue
            return isbitstype(eltype(T)) || Base.isbitsunion(eltype(T)) ? (writes ? (1:2) : (3:4)) : all
        end
    end
    return all
end

# When `call` reads elements of the array through `name`, or with `writes` stores some that may
# carry a derivative.
function call_accesses(
        call::LLVM.CallInst, name::NamedArray, writes::Bool, activity::ActivitySource, walk::ArrayWalk,
    )::UInt8
    nm = called_function_name(call)
    (is_storage_neutral_call(nm) || startswith(nm, "llvm.memset.") || nm in ARRAY_POINTER_CALLS) && return NOT_ACCESSED
    (is_zero_fill(nm) || public_runtime_name(nm) in OBJECT_ID_CALLS || public_runtime_name(nm) == "jl_typeof") && return NOT_ACCESSED
    # Whether what happens where the search does not follow a reference counts (`ArrayWalk`).
    hidden = !writes || walk.escapes
    # What stays in a table or vector that makes room is found where the function stores or reads it.
    (writes || walk.from_globals) && only_moves(call) && return NOT_ACCESSED
    # The function may still get the array back from the call and store in it then.
    writes && only_reads_arguments(call, name) && !(hidden && may_return_array(call, name)) && return NOT_ACCESSED
    # Which arguments bring something with a derivative, if that is known.
    given = isa(activity, DerivedValues) ? derived_arguments(activity, call) : Bool[]
    writes && isa(activity, DerivedValues) && !any(given) && return NOT_ACCESSED
    # Neither what such a call reads nor what it stores has a derivative.
    is_inactive_call(call) && !(hidden && may_return_array(call, name)) && return NOT_ACCESSED
    # What is read from the element counts where that is read.
    public_runtime_name(nm) in ELEMENT_CALLS && return NOT_ACCESSED
    is_table_lookup(nm) && haskey(name.paths, call) && return NOT_ACCESSED
    # Puts something in a table, and returns the table.
    !writes && walk.from_globals && public_runtime_name(nm) == "jl_eqtable_put" && return NOT_ACCESSED
    # What is read or written through the new array counts where that happens.
    public_runtime_name(nm) in ARRAY_WRAPS && haskey(name.paths, call) && return NOT_ACCESSED
    # Such a call only moves elements of the array, as when a function adds to a log.
    walk.from_globals && public_runtime_name(nm) in ARRAY_RESIZES && return NOT_ACCESSED
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        hidden && (name.behind ? copies_references(call, name) : copies_reference(call, name)) && return ANY_LATER_TIME
        path = get(name.paths, call.arguments[writes ? 1 : 2], nothing)
        return path !== nothing && in_elements(name, path) && !numbers_in_copy(path) ? DURING_CALL : NOT_ACCESSED
    end
    called = call.called_operand
    if isa(called, LLVM.Function) && !isempty(called.blocks)
        roots = callee_roots(call, name)
        reaches_nothing(called, roots) && return NOT_ACCESSED
        # Returning a read-only reshape does not let the callee read its elements later
        # when this walk follows the header in the caller. Count the actual uses there.
        # Calls of the same function can differ in which results the caller follows.
        follows_return = haskey(name.slots, call) && haskey(call.metadata, RESHAPE_SOURCE)
        key = (called, roots.direct, roots.held, roots.globals, roots.behind, writes, given, follows_return)
        known = get(walk.known, key, nothing)
        if known !== nothing
            known < IN_SEARCH && return known
            # What this call does is what the search for the function finds elsewhere.
            walk.known[key] = MET_IN_SEARCH
            return NOT_ACCESSED
        end
        walk.known[key] = IN_SEARCH
        inner = NamedArray(called, roots, walk.summaries, follows_return)
        inside = array_accesses(called, inner, writes, callee_activity(activity, called, given, walk), walk)
        when = isempty(inside) ? NOT_ACCESSED : any(is_later, inside) ? ANY_LATER_TIME : DURING_CALL
        # What was found for functions that call this one again relied on less.
        walk.known[key] == MET_IN_SEARCH && filter!(Base.Fix1(is_as_late, when), walk.known)
        return walk.known[key] = when
    end
    lookup = dynamic_call_operands(call)
    if lookup !== nothing
        when = lookup_accesses(call, name, writes, hidden, first(lookup))
        when === nothing || return when
    end
    taken = reached = false
    arguments = call.arguments
    for i in accessed_arguments(call, writes)
        reaches_array(name, arguments[i]) || continue
        reached = true
        writes && isa(called, LLVM.Function) && i <= length(called.parameters) &&
            is_readonly_parameter(call, called, i) && continue
        taken = true
    end
    hidden && reached && may_return_array(call, name) && return ANY_LATER_TIME
    return taken && !(writes && is_nonwriting_runtime_call(call)) ? DURING_CALL : NOT_ACCESSED
end

# The functions in which LinearAlgebra computes `mul!(C, A, B, α, β)`. Where the type of the scales depends on their
# values (`MulAddMul`), as on Julia 1.10, it looks up their methods at run time.
const PRODUCT_FUNCTIONS = Tuple(
    Any[
        getfield(LinearAlgebra, name) for name in (
                :_mul!, :generic_mul!, :generic_matvecmul!, :generic_matmatmul!, :_generic_matvecmul!,
                :_generic_matmatmul!, :_triscale!,
            ) if isdefined(LinearAlgebra, name)
    ]
)

# Functions of Julia that store in their first argument and only read the others.
const STORE_IN_FIRST = (
    setindex!, copyto!, copy!, fill!, push!, pushfirst!, append!, prepend!, insert!, Base.materialize!,
    Base.unsafe_copyto!, Base.unsafe_setindex!, PRODUCT_FUNCTIONS...,
)

# Functions of Julia that only read an array of numbers, and never return the array itself.
const RETURN_ANOTHER = (
    sum, prod, maximum, minimum, extrema, length, size, axes, eachindex, getindex, copy, similar, *, +, -, /, \,
    LinearAlgebra.dot, LinearAlgebra.norm, isempty, all, any, count, isequal, ==,
)

# The same for a call for which Julia looks up the method at run time, with the function as argument `at`. That gets a
# derivative of its own then, with the same check, but the two do not know of each other. Only the name tells what the
# function does: one that ends in `!` stores in its arguments. `nothing` if the call may do anything with the array.
function lookup_accesses(
        call::LLVM.CallInst, name::NamedArray, writes::Bool, hidden::Bool, at::Int,
    )::Union{Nothing, UInt8}
    operands = call.arguments
    known, f = absint(operands[at], enzyme_context())
    f = known ? unbind(f) : nothing
    in_first = length(operands) > at && reaches_array(name, operands[at + 1])
    in_others = any(Base.Fix1(reaches_array, name), Iterators.drop(operands, at + 1))
    if any(Base.Fix1(===, f), STORE_IN_FIRST)
        writes && return in_first ? DURING_CALL : NOT_ACCESSED
        in_others && return DURING_CALL
        # Such a function returns the array.
        return in_first && may_return_array(call, name) ? ANY_LATER_TIME : NOT_ACCESSED
    end
    if !writes && !name.behind && any(Base.Fix1(===, f), RETURN_ANOTHER) &&
            (length(operands) > at + 1 || !(f === (+) || f === (*)))
        return in_first || in_others ? DURING_CALL : NOT_ACCESSED
    end
    hidden && return nothing
    # A package may name its callable types itself, and loading it would discard this function's native code. Ask Base.
    stores = isa(f, Function) && endswith(String(invoke(nameof, Tuple{Function}, f)), '!')
    return stores && (in_first || in_others) ? DURING_CALL : NOT_ACCESSED
end

# What tells whether values in `called` may carry a derivative, if a call gives it the arguments that `given` marks
# with one.
callee_activity(::Union{Nothing, GradientUtils}, ::LLVM.Function, ::Vector{Bool}, ::ArrayWalk)::Nothing = nothing
function callee_activity(::DerivedValues, called::LLVM.Function, given::Vector{Bool}, walk::ArrayWalk)::DerivedValues
    key = (called, given)
    haskey(walk.derived, key) || (walk.derived[key] = DerivedValues(called, given))
    return walk.derived[key]
end

# Functions of Base that move what a vector or a table holds, to make room for more or to close a gap.
const MOVES_CONTENTS = (
    "rehash!", "_growend!", "_growend_internal!", "_growbeg!", "_growat!", "_deleteend!", "_deletebeg!", "_deleteat!", "sizehint!",
)

# Whether `call` only moves what an object of Base holds within that object.
function only_moves(call::LLVM.CallInst)::Bool
    fn = call.called_operand
    return isa(fn, LLVM.Function) && only_moves(fn)
end

function only_moves(fn::LLVM.Function)::Bool
    public_runtime_name(fn.name) == "jl_idtable_rehash" && return true
    mi, _ = enzyme_custom_extract_mi(fn, false)
    (isa(mi, Core.MethodInstance) && isa(mi.def, Method) && parentmodule(mi.def) === Base) || return false
    # Some of them do the work in a closure, such as `#_growend!##0`. Without `split`: a package that adds
    # methods to `similar` or `==` makes Julia compile that again, and with it all of Enzyme's compiler.
    name = lstrip(String((mi.def::Method).name), '#')
    for moves in MOVES_CONTENTS
        n = ncodeunits(moves)
        startswith(name, moves) && (ncodeunits(name) == n || codeunit(name, n + 1) == UInt8('#')) && return true
    end
    return false
end

is_later(access::ArrayAccess)::Bool = access.later

# The number of the array through which `path` leads if a call in `fn`, which runs once, put that array around the
# memory (`wrapping_array`); 0 otherwise.
function wrapper_number(path::StoragePath, fn::LLVM.Function, summaries::StorageSummaries)::Int
    # A pointer to the object or a wrapper, or to one of several wrappers, has `ANY_COPY`.
    (path.copy > 0 && path.own >= 0) || return 0
    for ((maker, _), number) in summaries.copies
        number == path.copy && isa(maker, LLVM.CallInst) && maker.parent.parent == fn &&
            public_runtime_name(called_function_name(maker)) in ARRAY_WRAPS && return number
    end
    return 0
end

# The same for all elements that `access` in `fn` reads or writes through `name`.
function wrapper_number(access::ArrayAccess, name::NamedArray, fn::LLVM.Function, summaries::StorageSummaries)::Int
    access.later && return 0
    access.ptr === nothing || return wrapper_number(name.paths[access.ptr], fn, summaries)
    call = access.inst
    isa(call, LLVM.CallInst) || return 0
    called = call.called_operand
    # The callee may have the array from a global, too.
    (isa(called, LLVM.Function) && reaches_nothing(called, ArrayRoots(name.globals, name.behind))) || return 0
    number = 0
    for op in call.arguments
        reaches_array(name, op) || continue
        # Memory that holds the wrapper may hold the array itself, too.
        path = get(name.paths, op, nothing)
        path === nothing && return 0
        one = wrapper_number(path, fn, summaries)
        (one == 0 || (number != 0 && number != one)) && return 0
        number = one
    end
    return number
end

# Whether what `write` stores and `read` reads goes through one array that the function put around the memory. That
# has derivative storage of its own, so nothing is lost.
function in_one_wrapper(
        read::ArrayAccess, reader::NamedArray, write::ArrayAccess, writer::NamedArray, fn::LLVM.Function,
        summaries::StorageSummaries,
    )::Bool
    number = wrapper_number(write, writer, fn, summaries)
    return number != 0 && number == wrapper_number(read, reader, fn, summaries)
end
is_as_late(when::UInt8, entry::Pair)::Bool = last(entry) >= when

# Whether `op` is a pointer to the array or its elements, or to memory that holds one.
function reaches_array(name::NamedArray, @nospecialize(op::LLVM.Value))::Bool
    reaches_numbers(name, op) && return true
    base, _ = constant_field_pointer(op)
    for (_, path) in get(name.slots, base, ())
        numbers_in_copy(path) || return true
    end
    return false
end

# Apply the same tests to a full scan and to an indexed search.
@inline function record_array_access!(
        found::Vector{ArrayAccess}, @nospecialize(inst::LLVM.Instruction), name::NamedArray, writes::Bool,
        activity::ActivitySource, walk::ArrayWalk, kept_in::Union{Nothing, NamedArray}, dead::Set{LLVM.BasicBlock}, dl::LLVM.DataLayout,
    )::Nothing
    if isa(inst, LLVM.LoadInst)
        (!writes && reaches_elements(name, inst.operands[1])) || return nothing
        (only_compared(inst, kept_in) || (name.behind && !may_load_number(inst))) && return nothing
        push!(found, ArrayAccess(inst, inst.operands[1], Int(LLVM.abi_size(dl, inst.value_type)), false))
    elseif isa(inst, LLVM.StoreInst)
        val, ptr = inst.operands[1], inst.operands[2]
        (writes && reaches_elements(name, ptr)) || return nothing
        # A constant leaves nothing to lose.
        may_be_active(activity, val) || return nothing
        push!(found, ArrayAccess(inst, ptr, Int(LLVM.abi_size(dl, val.value_type)), false))
    elseif isa(inst, LLVM.CallInst)
        when = call_accesses(inst, name, writes, activity, walk)
        when == NOT_ACCESSED || push!(found, ArrayAccess(inst, when == ANY_LATER_TIME))
    elseif isa(inst, LLVM.PtrToIntInst) && reaches_numbers(name, inst.operands[1])
        # An address may also be the key of a table.
        seen = Set{LLVM.Value}()
        address_uses!(found, inst, name, dead, seen) ||
            (writes && !walk.escapes && !chosen_address_used(seen, name, dead)) ||
            push!(found, ArrayAccess(inst, true))
    end
    return nothing
end

function array_accesses(
        fn::LLVM.Function, name::NamedArray, writes::Bool, activity::ActivitySource,
        walk::ArrayWalk, index::Union{Nothing, ArrayAccessIndex} = nothing,
    )::Vector{ArrayAccess}
    found = ArrayAccess[]
    # What runs before an error loses nothing, unless the error is caught.
    dead = walk.catches ? Set{LLVM.BasicBlock}() : index === nothing ? guaranteed_unreachable(fn) : index.dead
    dl = fn.parent.datalayout
    # What a function reads from an array in a global and stores there again, as in a sum or a log, is no more lost
    # than before.
    kept_in = walk.from_globals ? name : nothing
    if index === nothing
        for bb in fn.blocks
            bb in dead && continue
            for inst in bb.instructions
                record_array_access!(found, inst, name, writes, activity, walk, kept_in, dead, dl)
            end
        end
    else
        for i in access_candidates(index, name)
            inst = index.instructions[i]
            inst.parent in dead && continue
            record_array_access!(found, inst, name, writes, activity, walk, kept_in, dead, dl)
        end
    end
    writes && !walk.escapes && return found
    for (_, inst) in name.use.lost
        # Every address and every call was looked at above.
        (isa(inst, LLVM.PtrToIntInst) || inst.parent in dead) && continue
        public_runtime_name(called_function_name(inst)) in OBJECT_ID_CALLS && continue
        (isa(inst, LLVM.CallInst) && has_body(inst)) && continue
        push!(found, ArrayAccess(inst, true))
    end
    return found
end

# Add the calls that get the address `val`, an integer: routines such as those of BLAS, which use
# it during the call. An address that is only compared, as in a check whether two arrays
# overlap, gives no access. Nor does a number computed from it that is only compared, as
# the end of a loop into which LLVM moves a check of its bounds. What happens in the blocks
# `dead` does not count: there the number is the index that the error shows. `false` if the
# address may be used otherwise.
function address_uses!(
        found::Vector{ArrayAccess}, val::LLVM.Instruction, name::NamedArray, dead::Set{LLVM.BasicBlock},
        seen::Set{LLVM.Value},
    )::Bool
    val in seen && return true
    push!(seen, val)
    known = true
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) && user.parent in dead && continue
        (isa(user, LLVM.ICmpInst) || is_distance(name, user)) && continue
        if computes_number(user)
            known &= address_uses!(found, user, name, dead, seen)
        elseif isa(user, LLVM.CallInst)
            called = user.called_operand
            if !(isa(called, LLVM.Function) && isempty(called.blocks))
                # The search goes on in the callee (`callee_roots`).
                for (i, op) in enumerate(user.arguments)
                    op != val || passes_address(user, i) || (known = false)
                end
                continue
            end
            # LLVM cannot mark an address that Julia 1.10 passes as an integer as only read.
            compares_memory(called) && continue
            # The index of an element, computed from its address.
            public_runtime_name(called.name) in ELEMENT_CALLS && continue
            # The index that an error shows, where a `catch` may take that error.
            public_runtime_name(called.name) == "jl_bounds_error_int" && continue
            # An array that wraps the memory.
            is_wrapped_by(user, val) && haskey(name.paths, user) && continue
            holds_pointer(user.value_type) ? (known = false) : push!(found, ArrayAccess(user))
        else
            known = false
        end
    end
    return known
end

# Whether a minimum or maximum among `seen`, the numbers computed from an address (`address_uses!`), may be
# used as an address. The stores through a pointer made of one are not found otherwise: the walk that follows
# computed addresses to pointers (`pointers_from_address`) does not go through a call.
function chosen_address_used(seen::Set{LLVM.Value}, name::NamedArray, dead::Set{LLVM.BasicBlock})::Bool
    for val in seen
        isa(val, LLVM.CallInst) || continue
        address_uses!(ArrayAccess[], val, name, dead, Set{LLVM.Value}()) || return true
    end
    return false
end

# Whether `user` computes an integer from others, or takes one of them, and does nothing else.
function computes_number(@nospecialize(user::LLVM.Value))::Bool
    isa(user, LLVM.Instruction) || return false
    (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || user.opcode in NUMBER_OPCODES) && return true
    isa(user, LLVM.CallInst) || return false
    nm = called_function_name(user)
    return any(Base.Fix1(startswith, nm), NUMBER_CALLS)
end
const NUMBER_OPCODES = (
    LLVM.Opcode.Add, LLVM.Opcode.Sub, LLVM.Opcode.Mul, LLVM.Opcode.UDiv, LLVM.Opcode.SDiv, LLVM.Opcode.Shl,
    LLVM.Opcode.LShr, LLVM.Opcode.AShr, LLVM.Opcode.And, LLVM.Opcode.Or, LLVM.Opcode.Xor, LLVM.Opcode.ZExt,
    LLVM.Opcode.SExt, LLVM.Opcode.Trunc, LLVM.Opcode.Freeze,
)
const NUMBER_CALLS = ("llvm.umin.", "llvm.umax.", "llvm.smin.", "llvm.smax.", "llvm.usub.sat.")

# Whether `call` gives a function the address of a pointer as an integer, as Julia 1.10 does for a `Ptr`, and the function
# only makes a pointer of it again.
function passes_address(call::LLVM.CallInst, i::Int)::Bool
    isa(call.arguments[i], LLVM.PtrToIntInst) || return false
    called = call.called_operand
    (isa(called, LLVM.Function) && !isempty(called.blocks) && i <= length(called.parameters)) || return false
    return becomes_pointer(called.parameters[i], Set{LLVM.Value}())
end
function becomes_pointer(@nospecialize(address::LLVM.Value), seen::Set{LLVM.Value})::Bool
    address in seen && return true
    push!(seen, address)
    for u in address.uses
        user = u.user
        (isa(user, LLVM.IntToPtrInst) || isa(user, LLVM.ICmpInst)) && continue
        (isa(user, AddressStep) && becomes_pointer(user, seen)) || return false
    end
    return true
end

# Whether `val` is how far apart two addresses in the array are, from which Julia 1.12 computes an index, or how far behind the
# start of its memory an array starts (`data_distance!`).
is_distance(name::NamedArray, @nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.SubInst) && (haskey(val.metadata, DATA_DISTANCE) || all(Base.Fix1(is_address_in, name), val.operands))
is_address_in(name::NamedArray, @nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.PtrToIntInst) && reaches_numbers(name, val.operands[1])

# The values in `fn` that are the array object itself, under either name.
function array_objects(names::NamedArray...)::Vector{LLVM.Value}
    objects = LLVM.Value[]
    for name in names, (val, path) in name.paths
        (path.deep || !isempty(path.fields) || path.offset != 0) && continue
        # In a phi of the array and a copy, `copy` is that of the latter.
        (numbers_in_copy(path) || path.own < 0) && continue
        object = strip_casts(val)
        (haskey(name.paths, object) && !(object in objects)) && push!(objects, object)
    end
    return objects
end

is_run(run::Set{LLVM.BasicBlock}, access::ArrayAccess)::Bool = access.inst.parent in run

# What the condition `v` is if all arguments in `scope.sure` are one array object; `nothing` if that
# does not tell.
function known_condition(scope::OffsetScope, @nospecialize(v::LLVM.Value), depth::Int = 0)::Union{Nothing, Bool}
    v.value_type == LLVM.Int1Type() || return nothing
    isa(v, LLVM.ConstantInt) && return convert(Int, v) != 0
    (isa(v, LLVM.Instruction) && depth < 8) || return nothing
    if isa(v, LLVM.ICmpInst)
        v.predicate in (LLVM.API.LLVMIntEQ, LLVM.API.LLVMIntNE) || return nothing
        a, b = v.operands[1], v.operands[2]
        same = if isa(a.value_type, LLVM.PointerType)
            is_the_array(scope, a) && is_the_array(scope, b)
        else
            a.value_type == LLVM.Int64Type() && value_offset(scope, a) == value_offset(scope, b)
        end
        return same ? v.predicate == LLVM.API.LLVMIntEQ : nothing
    end
    op = v.opcode
    op == LLVM.Opcode.Freeze && return known_condition(scope, v.operands[1], depth + 1)
    if op == LLVM.Opcode.And || op == LLVM.Opcode.Or
        # The value that decides the result alone.
        decides = op == LLVM.Opcode.Or
        a = known_condition(scope, v.operands[1], depth + 1)
        b = known_condition(scope, v.operands[2], depth + 1)
        (a === decides || b === decides) && return decides
        return a === nothing || b === nothing ? nothing : !decides
    elseif op == LLVM.Opcode.Select
        cond = known_condition(scope, v.operands[1], depth + 1)
        return cond === nothing ? nothing : known_condition(scope, v.operands[cond ? 2 : 3], depth + 1)
    end
    return nothing
end

# Broadcasting copies an array that shares memory with the destination unless it is the
# destination. Which reads may run can therefore change if both names are one array object.
function blocks_for_one_array(
        fn::LLVM.Function, scope::OffsetScope, conditions::Union{Nothing, ArrayConditions} = nothing,
    )::Set{LLVM.BasicBlock}
    run = Set{LLVM.BasicBlock}((fn.entry,))
    todo = LLVM.BasicBlock[fn.entry]
    while !isempty(todo)
        term = pop!(todo).terminator
        next = collect(LLVM.BasicBlock, term.successors)
        if isa(term, LLVM.BrInst) && length(next) == 2 && scope.reducible
            # Unknown symbols are local to the comparison. In particular a later branch
            # need not look up its symbols in all the earlier ones.
            empty!(scope.unknowns)
            cond = known_condition(scope, term.condition)
            if conditions !== nothing
                for place in scope.asked
                    push!(get!(valtype(ArrayConditions), conditions, place), (term.condition, cond))
                end
                empty!(scope.asked)
            end
            cond === nothing || (next = next[cond ? (1:1) : (2:2)])
        end
        for bb in next
            bb in run && continue
            push!(run, bb)
            push!(todo, bb)
        end
    end
    return run
end

# Evaluate the branches once with neither name known. If a proof changes, it must have
# asked about at least one of the two places: until the first different answer it follows
# the very same steps. Recheck those conditions with BOTH names known. A changed answer
# can expose new blocks and new conditions, so then use the full search.
function one_array_blocks!(
        fn::LLVM.Function, facts::OffsetFacts, sizes_fixed::Bool, reader::ArgumentArray, writer::ArgumentArray, dims::Int = 0,
    )::Set{LLVM.BasicBlock}
    # What the branches tell can also rest on the number of dimensions (`excludes_singleton`).
    key = (sizes_fixed, dims)
    if !haskey(facts.branches, key)
        conditions = ArrayConditions()
        scope = OffsetScope(facts, LLVM.Value[], sizes_fixed, dims, Set{Tuple{LLVM.Value, Int}}())
        run = blocks_for_one_array(fn, scope, conditions)
        facts.branches[key] = OneArrayBranches(run, conditions)
    end
    plan = facts.branches[key]
    places = ((fn.parameters[reader.position], reader.at), (fn.parameters[writer.position], writer.at))
    (haskey(plan.conditions, places[1]) || haskey(plan.conditions, places[2])) || return plan.run
    scope = OffsetScope(facts, LLVM.Value[], sizes_fixed, dims)
    for (param, at) in places
        at == ARGUMENT_ITSELF ? push!(scope.sure, param) : push!(scope.sure_held, (param, at))
    end
    for place in places, (condition, old) in get(plan.conditions, place, ())
        empty!(scope.unknowns)
        known_condition(scope, condition) === old || return blocks_for_one_array(fn, scope)
    end
    return plan.run
end

"""
    late_reads(fn, reader, writer, activity, walk)::LateReads

Whether `fn` may read elements of an array through the parameters `reader` after it stored
something with a derivative there through the parameters `writer`, if both are names of one
array. `activity` tells which stored values carry a derivative; without it, all but those
computed from constants may. For an array without a derivative, these are the `DerivedValues`.
"""
function late_reads(
        fn::LLVM.Function, reader::ArrayRoots, writer::ArrayRoots, activity::ActivitySource,
        walk::ArrayWalk, sizes::SizeRoots = SizeRoots(),
    )::LateReads
    in_reader = NamedArray(fn, reader, walk.summaries)
    reads = array_accesses(fn, in_reader, false, activity, walk)
    if walk.one !== nothing && first(walk.one) == fn
        filter!(Base.Fix1(is_run, last(walk.one)), reads)
    end
    isempty(reads) && return NO_LATE_READS
    in_writer = NamedArray(fn, writer, walk.summaries)
    writes = array_accesses(fn, in_writer, true, activity, walk)
    # Nothing stores through what the differentiated function returns before it ends.
    isempty(walk.active) && filter!(!is_only_returned, writes)
    isempty(writes) && return NO_LATE_READS
    # A recursive call may do anything the function does, in any order.
    fn in walk.active && return LateReads(LATE_READ, first(reads).inst, first(writes).inst)
    return compare_accesses(
        fn, reader, writer, activity, walk, sizes, in_reader, in_writer, reads, writes,
        offset_facts!(walk, fn),
    )
end

function compare_accesses(
        fn::LLVM.Function, reader::ArrayRoots, writer::ArrayRoots, activity::ActivitySource, walk::ArrayWalk,
        sizes::SizeRoots, in_reader::NamedArray, in_writer::NamedArray, reads::Vector{ArrayAccess}, writes::Vector{ArrayAccess},
        facts::OffsetFacts,
    )::LateReads
    push!(walk.active, fn)
    scope = OffsetScope(facts, array_objects(in_reader, in_writer), walk.sizes_fixed, walk.dims)
    push!(scope.names, in_reader, in_writer)
    for roots in (reader, writer)
        for i in roots.either
            push!(scope.either, fn.parameters[i])
        end
        for (i, at) in roots.either_held
            push!(scope.either_held, (fn.parameters[i], at))
        end
        for i in roots.sure
            push!(scope.sure, fn.parameters[i])
        end
        for (i, at) in roots.sure_held
            push!(scope.sure_held, (fn.parameters[i], at))
        end
    end
    for (i, at) in sizes.direct
        scope.sizes[fn.parameters[i]] = at
    end
    for (i, off, at) in sizes.held
        scope.sizes_held[(fn.parameters[i], off)] = at
    end
    found = NO_LATE_READS
    for w in writes, r in reads
        kind = LATE_READ
        empty!(scope.blocks)
        push!(scope.blocks, r.inst.parent, w.inst.parent)
        in_one_wrapper(r, in_reader, w, in_writer, fn, walk.summaries) && continue
        if r.later || w.later || walk.catches
        elseif r.inst == w.inst
            call = r.inst::LLVM.CallInst
            kind = call_late_reads(call, in_reader, in_writer, activity, walk, scope)
        elseif !may_follow(r.inst, w.inst, facts.after)
            continue
        elseif !walk.sizes_fixed
            # Taking the first element off an array moves the others.
        elseif r.ptr !== nothing && w.ptr !== nothing
            read_at = element_offsets(scope, r.ptr, in_reader)
            write_at = element_offsets(scope, w.ptr, in_writer)
            if read_at !== nothing && write_at !== nothing
                kind = READS_FIRST
                for a in read_at, b in write_at
                    taken = append!(take_as_array!(scope, a.array), take_as_array!(scope, b.array))
                    reads_before_write(scope, r.inst, w.inst, a.at, b.at, max(r.bytes, w.bytes)) || (kind = LATE_READ)
                    forget_array!(scope, taken)
                end
            end
        end
        kind > found.kind && (found = LateReads(kind, r.inst, w.inst))
        kind == LATE_READ && break
    end
    delete!(walk.active, fn)
    return found
end

# Whether `access` is that the function puts a reference to the array in what it returns.
is_only_returned(access::ArrayAccess)::Bool = access.later && is_only_returned(access.inst)
function is_only_returned(inst::LLVM.Instruction)::Bool
    isa(inst, LLVM.RetInst) && return true
    isa(inst, LLVM.InsertValueInst) || return false
    for use in inst.uses
        user = use.user
        (isa(user, LLVM.Instruction) && is_only_returned(user)) || return false
    end
    return true
end

# The same for one call that both reads and writes the array.
function call_late_reads(
        call::LLVM.CallInst, reader::NamedArray, writer::NamedArray, activity::ActivitySource, walk::ArrayWalk,
        scope::OffsetScope,
    )::UInt8
    # The next step of a loop reads what this one wrote.
    in_loop(call) && return LATE_READ
    nm = called_function_name(call)
    # Copies the array to itself.
    (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) && return NO_LATE_READ
    # A BLAS routine reads what an output array held before it stores its result there.
    is_blas_call(call) && return NO_LATE_READ
    # The derivative of the function that Julia looks up checks that itself.
    dynamic_call_operands(call) === nothing || return NO_LATE_READ
    called = call.called_operand
    (isa(called, LLVM.Function) && !isempty(called.blocks)) || return LATE_READ
    given = isa(activity, DerivedValues) ? derived_arguments(activity, call) : Bool[]
    return late_reads(
        called, callee_roots(call, reader, scope), callee_roots(call, writer, scope),
        callee_activity(activity, called, given, walk), walk, callee_sizes(call, scope),
    ).kind
end

## The check in the derivative

is_number_array(@nospecialize(T))::Bool =
    isa(T, DataType) && T <: Array && isbitstype(eltype(T)) && sizeof(eltype(T))::Int != 0

is_tracked_object(@nospecialize(val::LLVM.Value))::Bool =
    isa(val.value_type, LLVM.PointerType) && LLVM.addrspace(val.value_type) == Tracked

# The arrays of numbers that parameter `i` is or refers to in one of its fields, at any depth of
# tuples and objects stored inline, and all arrays behind another object to which it refers.
function argument_arrays(fn::LLVM.Function, i::Int, source::ArraySource)::Vector{ArgumentArray}
    found = ArgumentArray[]
    T, _ = enzyme_extract_parm_type(fn, i, false)
    @static if VERSION < v"1.11-"
        # It keeps a shadow and its old storage alive. The helpers of src/rules/array_grow_storage.jl put back what they read there,
        # in a shadow as in each of its tangents.
        T === GrownShadowStorage && return found
    end
    if is_number_array(T)
        push!(found, ArgumentArray(source, i, ARGUMENT_ITSELF, T, true, nothing))
    elseif isa(T, DataType) && isconcretetype(T)
        if T <: Array
            leads_to_numbers(T) && push!(found, ArgumentArray(source, i, ARGUMENT_ITSELF, Nothing, true, nothing))
        else
            add_field_arrays!(found, source, i, T, 0, true)
        end
    elseif leads_to_numbers(T) && is_tracked_object(fn.parameters[i])
        push!(found, ArgumentArray(source, i, ARGUMENT_ITSELF, Nothing, true, nothing))
    end
    return found
end

function add_field_arrays!(
        found::Vector{ArgumentArray}, source::ArraySource, i::Int, T::DataType, from::Int, fixed::Bool,
    )::Nothing
    for field in 1:fieldcount(T)
        S = typed_fieldtype(T, field)
        at = from + Int(fieldoffset(T, field))
        kept = fixed && (!ismutabletype(T) || isconst(T, field))
        if is_number_array(S)
            # The parent comes first in a view.
            push!(found, ArgumentArray(source, i, at, S, kept, T <: SubArray ? T : nothing))
        elseif isa(S, DataType) && isconcretetype(S) && Base.allocatedinline(S)
            add_field_arrays!(found, source, i, S, at, kept)
        elseif !Base.allocatedinline(S) && leads_to_numbers(S)
            holder = isconcretetype(S) && ismutabletype(S) && !(S <: Array) ? S : Nothing
            push!(found, ArgumentArray(source, i, at, holder, kept, nothing))
        end
    end
    return nothing
end

# The arrays of numbers that the functions of `mod` have from a global. If the type of one is not known, as for a
# buffer that is not allocated yet, it may be that of one of the `arguments`, or a vector of numbers.
function arrays_from_globals(mod::LLVM.Module, arguments::Vector{ArgumentArray})::Vector{ArgumentArray}
    types = DataType[array.T for array in arguments if !is_behind_object(array)]
    found = ArgumentArray[]
    for (T, reached) in global_arrays(mod, unique!(push!(types, Vector{Float64})), enzyme_context())
        (T === Nothing || may_hold_float(eltype(T))) &&
            push!(found, ArgumentArray(FROM_GLOBAL, 0, ARGUMENT_ITSELF, T, false, nothing, reached))
    end
    return found
end

# Whether arrays of these types can share memory. Behind an object, only numbers with a derivative count.
function same_numbers(a::ArgumentArray, b::ArgumentArray)::Bool
    (is_behind_object(a) || is_behind_object(b)) && return holds_numbers(a) && holds_numbers(b)
    return eltype(a.T) === eltype(b.T) || (a.at == ARGUMENT_ITSELF && b.at == ARGUMENT_ITSELF)
end
# Whether a store that the search does not see counts for `array` (`ArrayWalk`): only if the caller has given the array
# itself, or a view of it, as `Duplicated`. An object can hold many arrays, and most code only reads those.
escape_counts(array::ArgumentArray)::Bool =
    array.source == FROM_DUPLICATED && !is_behind_object(array) && (array.at == ARGUMENT_ITSELF || array.view !== nothing)
holds_numbers(array::ArgumentArray)::Bool = is_behind_object(array) || may_hold_float(eltype(array.T))

# Whether something with a derivative that is stored through `writer` could be lost to a read through `reader`. The
# check of `Const` storage (`const_storage.jl`) looks at one `Const` name for both.
may_lose(reader::ArgumentArray, writer::ArgumentArray)::Bool =
    !(reader === writer && (reader.source == FROM_CONST || is_shadowed(reader.reached))) && same_numbers(reader, writer)
is_shadowed(::Nothing)::Bool = false
is_shadowed(array::GlobalArray)::Bool = array.shadowed

# A pair of arrays of which the function may read elements through the first after it stored some
# through the second, with what `late_reads` found.
const LatePair = Tuple{ArgumentArray, ArgumentArray, LateReads}
has_object(pair::LatePair)::Bool = is_behind_object(pair[1]) || is_behind_object(pair[2])

# Find the accesses through each name once per walk, with a common numbering of copies
# and wrappers. The order and the proofs about offsets still depend on both names.
struct ArrayAccesses
    roots::ArrayRoots
    name::NamedArray
    accesses::Vector{ArrayAccess}
end

# Top-level accesses only. A pointer returned by a callee can still be used by its caller.
function ArrayAccesses(
        fn::LLVM.Function, roots::ArrayRoots, writes::Bool, activity::ActivitySource, walk::ArrayWalk,
        index::Union{Nothing, ArrayAccessIndex} = nothing,
    )
    name = NamedArray(fn, roots, walk.summaries, false, index)
    accesses = array_accesses(fn, name, writes, activity, walk, index)
    writes && filter!(!is_only_returned, accesses)
    return ArrayAccesses(roots, name, accesses)
end

struct ArrayAccessCache
    walk::ArrayWalk
    index::Union{Nothing, ArrayAccessIndex}
    reads::Dict{ArgumentArray, ArrayAccesses}
    writes::Dict{ArgumentArray, ArrayAccesses}
end
ArrayAccessCache(walk::ArrayWalk, index::Union{Nothing, ArrayAccessIndex} = nothing) =
    ArrayAccessCache(walk, index, Dict{ArgumentArray, ArrayAccesses}(), Dict{ArgumentArray, ArrayAccesses}())

function array_accesses!(
        cache::ArrayAccessCache, fn::LLVM.Function, array::ArgumentArray, writes::Bool, activity::ActivitySource,
    )::ArrayAccesses
    saved = writes ? cache.writes : cache.reads
    prior = get(saved, array, nothing)
    prior === nothing || return prior
    return saved[array] = ArrayAccesses(fn, ArrayRoots(array), writes, activity, cache.walk, cache.index)
end

function late_reads(
        cache::ArrayAccessCache, fn::LLVM.Function, reader::ArgumentArray, writer::ArgumentArray, activity::ActivitySource,
    )::LateReads
    a = array_accesses!(cache, fn, reader, false, activity)
    isempty(a.accesses) && return NO_LATE_READS
    b = array_accesses!(cache, fn, writer, true, activity)
    isempty(b.accesses) && return NO_LATE_READS
    walk = cache.walk
    facts = offset_facts!(walk, fn)
    found = compare_accesses(
        fn, a.roots, b.roots, activity, walk, SizeRoots(), a.name, b.name, a.accesses, b.accesses, facts,
    )
    (found.kind == LATE_READ && reader.fixed && writer.fixed) || return found
    # Two distinct objects can hold the same array. The check compares all three kinds
    # alike here, so there is no second search assuming one object.
    reader !== writer && is_behind_object(reader) && is_behind_object(writer) && return found

    run = one_array_blocks!(fn, facts, walk.sizes_fixed, reader, writer, walk.dims)
    # The same read still witnesses the loss unless its block went away, or the proof
    # descends into a call that can reach this function again.
    found.read != found.write && found.read.parent in run && return found
    # Never filter the cached vector in place: the next writer has different branches.
    reads = filter(Base.Fix1(is_run, run), a.accesses)
    if !isempty(reads)
        restricted = ArrayWalk(
            walk.summaries, walk.sizes_fixed, walk.dims, walk.catches, walk.facts, (fn, run), walk.active,
            walk.known, walk.derived, walk.from_globals, walk.escapes,
        )
        in_one = compare_accesses(
            fn, a.roots, b.roots, activity, restricted, SizeRoots(), a.name, b.name, reads, b.accesses, facts,
        )
        in_one.kind == LATE_READ && return in_one
    end
    return LateReads(READS_FIRST_IN_ONE, found.read, found.write)
end

# The first search treats a group of possible writers as one array. Keep their accesses
# with the walk that numbered the copies and wrappers. The function, activity and source
# of the reads are fixed for the batch. The list of writers also determines escape handling.
mutable struct WriterGroup
    fn::LLVM.Function
    activity::ActivitySource
    writers::Vector{ArgumentArray}
    walk::ArrayWalk
    writes::Union{Nothing, ArrayAccesses}
end
function WriterGroup(
        fn::LLVM.Function, activity::ActivitySource, writers::Vector{ArgumentArray},
        from_globals::Bool, catches::Bool, facts::Dict{LLVM.Function, OffsetFacts},
    )
    walk = ArrayWalk(false, catches; from_globals, escapes = any(escape_counts, writers), facts)
    return WriterGroup(fn, activity, writers, walk, nothing)
end

function may_read_late(
        group::WriterGroup, readers::Vector{ArgumentArray}, index::Union{Nothing, ArrayAccessIndex} = nothing,
    )::Bool
    fn, activity, walk = group.fn, group.activity, group.walk
    # Even a single reader is only a possible name here. ArrayRoots(reader) would
    # additionally tell the comparison that it is the array for sure.
    a = ArrayAccesses(fn, ArrayRoots(readers), false, activity, walk, index)
    isempty(a.accesses) && return false
    b = group.writes
    if b === nothing
        b = group.writes = ArrayAccesses(fn, ArrayRoots(group.writers), true, activity, walk, index)
    end
    isempty(b.accesses) && return false
    return compare_accesses(
        fn, a.roots, b.roots, activity, walk, SizeRoots(), a.name, b.name, a.accesses, b.accesses, offset_facts!(walk, fn),
    ).kind != NO_LATE_READ
end

# The pairs that the derivative has to compare. There can be many arrays, so all of them are taken
# for one first, which finds more late reads.
function late_pairs(
        fn::LLVM.Function, readers::Vector{ArgumentArray}, writers::Vector{ArgumentArray}, activity::ActivitySource,
        facts::Dict{LLVM.Function, OffsetFacts} = Dict{LLVM.Function, OffsetFacts}(),
    )::Vector{LatePair}
    pairs = LatePair[]
    (isempty(readers) || isempty(writers)) && return pairs
    catches = may_catch_errors(fn)
    from_globals = first(readers).source == FROM_GLOBAL
    all_writers = WriterGroup(fn, activity, writers, from_globals, catches, facts)
    may_read_late(all_writers, readers) || return pairs
    # Activity and the source of the reads are fixed for this batch. Whether a store
    # through an escaped pointer counts, whether sizes are fixed and the number of dimensions
    # that both arrays have can vary by pair.
    # Only index a function after the first search has found possible losses.
    # All groups and policies inspect the same instructions in this batch.
    index = ArrayAccessIndex(fn)
    resizes = may_resize_arrays(fn)
    caches = Dict{Tuple{Bool, Bool, Int}, ArrayAccessCache}()
    # Keep only the last subset alongside the whole group. When each Const reader
    # excludes itself, retaining all those nearly identical lists would take quadratic space.
    subset = all_writers
    for reader in readers
        others = filter(Base.Fix1(may_lose, reader), writers)
        isempty(others) && continue
        group = all_writers
        if length(others) != length(writers)
            others == subset.writers || (subset = WriterGroup(fn, activity, others, from_globals, catches, facts))
            group = subset
        end
        may_read_late(group, ArgumentArray[reader], index) || continue
        for writer in others
            # Only a vector can change its size.
            sizes_fixed = !resizes || (
                !is_behind_object(reader) && !is_behind_object(writer) && ndims(reader.T)::Int > 1 && ndims(writer.T)::Int > 1
            )
            escapes = escape_counts(writer)
            dims = reader.T === writer.T && !is_behind_object(reader) ? ndims(reader.T)::Int : 0
            key = (sizes_fixed, escapes, dims)
            if !haskey(caches, key)
                walk = ArrayWalk(sizes_fixed, catches; from_globals, escapes, facts, dims)
                caches[key] = ArrayAccessCache(walk, index)
            end
            found = late_reads(caches[key], fn, reader, writer, activity)
            # A number of a buffer from a pool that is read first is not read from another buffer of it later.
            found.kind == NO_LATE_READ || (reader === writer && is_behind_object(reader) && found.kind != LATE_READ) ||
                push!(pairs, (reader, writer, found))
        end
    end
    return pairs
end

# Whether `fn` may read elements of one of `readers`, which have one source, after it stored some of one of `writers`.
function may_read_late(
        fn::LLVM.Function, readers::Vector{ArgumentArray}, writers::Vector{ArgumentArray},
        facts::Dict{LLVM.Function, OffsetFacts}, activity::ActivitySource = nothing, catches::Union{Nothing, Bool} = nothing,
    )::Bool
    (isempty(readers) || isempty(writers)) && return false
    group = WriterGroup(
        fn, activity, writers, first(readers).source == FROM_GLOBAL, catches === nothing ? may_catch_errors(fn) : catches, facts,
    )
    return may_read_late(group, readers)
end

# The arrays that a function has, by their source.
struct ArraysBySource
    constants::Vector{ArgumentArray}
    shadoweds::Vector{ArgumentArray}
    globals::Vector{ArgumentArray}
end
function ArraysBySource(mod::LLVM.Module, constants::Vector{ArgumentArray}, shadoweds::Vector{ArgumentArray})
    return ArraysBySource(constants, shadoweds, arrays_from_globals(mod, [constants; shadoweds]))
end
without_derivative(arrays::ArraysBySource)::Vector{ArgumentArray} = [arrays.constants; arrays.globals]

# Whether `fn` may store something with a derivative in an array without one and read elements of an array after it.
function may_lose_without_derivative(fn::LLVM.Function, arrays::ArraysBySource, facts::Dict{LLVM.Function, OffsetFacts})::Bool
    writers = without_derivative(arrays)
    return may_read_late(fn, arrays.constants, writers, facts) || may_read_late(fn, arrays.shadoweds, writers, facts) ||
        may_read_late(fn, arrays.globals, writers, facts)
end
function may_lose_derivative(fn::LLVM.Function, arrays::ArraysBySource)::Bool
    facts = Dict{LLVM.Function, OffsetFacts}()
    return may_read_late(fn, arrays.constants, arrays.shadoweds, facts) ||
        may_read_late(fn, arrays.globals, arrays.shadoweds, facts) || may_lose_without_derivative(fn, arrays, facts)
end

# All pairs of them that lose a derivative if they share memory. A `Duplicated` array keeps what is stored and read
# through such arguments. The activity analysis calls a value constant that is only stored in an array without a
# derivative, so `DerivedValues` decides about those.
function late_pairs(fn::LLVM.Function, arrays::ArraysBySource, gutils::GradientUtils)::Vector{LatePair}
    globals = ArgumentArray[]
    for array in arrays.globals, reached in split_returned(array.reached::GlobalArray, fn, gutils)
        push!(globals, ArgumentArray(FROM_GLOBAL, 0, ARGUMENT_ITSELF, array.T, false, nothing, reached))
    end
    arrays = ArraysBySource(arrays.constants, arrays.shadoweds, globals)
    facts = Dict{LLVM.Function, OffsetFacts}()
    pairs = late_pairs(fn, arrays.constants, arrays.shadoweds, gutils, facts)
    append!(pairs, late_pairs(fn, arrays.globals, arrays.shadoweds, gutils, facts))
    may_lose_without_derivative(fn, arrays, facts) || return pairs
    derived = DerivedValues(fn, gutils)
    writers = without_derivative(arrays)
    for readers in (arrays.constants, arrays.shadoweds, arrays.globals)
        append!(pairs, late_pairs(fn, readers, writers, derived, facts))
    end
    return pairs
end

"""
    mark_overwritten_reads!(mod, primalf, args_activity)

Ask for a check of the arguments of `primalf` if it may read elements of an array through one of them
after it stored something with a derivative there through another one (`late_reads`), and one of the two is
`Const`. If both are the same array, the derivative of what was stored is lost. Only the values of the arguments
tell whether they are. The array may also be one that a tuple, a view, an object or a callable refers to
(`argument_arrays`). An array that the function has from a global has no derivative either, so the same goes for
these (`arrays_from_globals`), also if the function reads them back from the global.

A call of `OVERWRITTEN_READ_CHECK` at the start of `primalf`, with the number of `Const` arguments
before all of them, gives its handler (`check_overwritten_reads!`) the activity analysis. So does
the derivative that `autodiff` runs for arguments that share no memory: it compares only what that
derivative relies on being apart (`disjoint_derivative_applies`), often nothing.

If the arguments share memory, the running derivative tells whether something is lost (`add_range_notes!`).
"""
function mark_overwritten_reads!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE},
    )::Nothing
    constants, shadoweds = ArgumentArray[], ArgumentArray[]
    readers, writers = LLVM.Value[], LLVM.Value[]
    for (i, activity) in enumerate(args_activity)
        shadowed = activity == API.DFT_DUP_ARG || activity == API.DFT_DUP_NONEED
        (shadowed || activity == API.DFT_CONSTANT) || continue
        arrays = argument_arrays(primalf, i, shadowed ? FROM_DUPLICATED : FROM_CONST)
        isempty(arrays) && continue
        append!(shadowed ? shadoweds : constants, arrays)
        push!(shadowed ? writers : readers, primalf.parameters[i])
    end
    raw = raw_pointer_reads(primalf, shadoweds)
    raw === nothing && !may_lose_derivative(primalf, ArraysBySource(mod, constants, shadoweds)) && return nothing
    check, fty = get_function!(
        mod, OVERWRITTEN_READ_CHECK, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[]; vararg = true),
        LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), only_inaccessible_memory()],
    )
    builder = IRBuilder()
    for inst in primalf.entry.instructions
        isa(inst, LLVM.AllocaInst) && continue
        position!(builder, LLVM.before(inst))
        break
    end
    call!(builder, fty, check, LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), length(readers)); readers; writers])
    given = Bool[activity != API.DFT_CONSTANT for activity in args_activity]
    add_range_notes!(mod, primalf, constants, shadoweds, given, builder, raw)
    LLVM.dispose(builder)
    return nothing
end

# Where an array object keeps the size of dimension `d`.
array_size_byte(d::Int, dims::Int)::Int =
    VERSION < v"1.11-" ? (dims == 1 ? 8 : 24 + 8 * (d - 1)) : 16 + 8 * (d - 1)

# The object `val` that `array` describes, as words. The field of an argument can be without an array.
# The words are zero then, as for one without elements at address 0, which shares no memory.
function array_words!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), array::ArgumentArray)::LLVM.Value
    i64 = LLVM.Int64Type()
    reached = array.reached
    reached === nothing ||
        return global_array_words!(B, reached, array_size_byte(ndims(array.T), ndims(array.T)) + sizeof(Int))
    words = struct_ptr!(B, val, i64)
    array.at == ARGUMENT_ITSELF && return words
    dims = ndims(array.T)
    zeros = LLVM.ArrayType(i64, array_size_byte(dims, dims) ÷ sizeof(Int) + 1)
    none = private_constant!(B.insert_block.parent.parent, LLVM.null(zeros), "enzyme_no_array")
    none = LLVM.const_pointercast(none, LLVM.PointerType(i64))
    given = LLVM.icmp!(B, LLVM.API.LLVMIntNE, val, LLVM.null(val.value_type))
    return LLVM.select!(B, given, words, LLVM.addrspacecast!(B, none, words.value_type))
end

# The number at byte `at` of an array object: a size, or at 0 the address of its data. Julia does
# not allow a pointer to the data to be converted.
function load_array_word!(B::LLVM.IRBuilder, @nospecialize(words::LLVM.Value), at::Int)::LLVM.Value
    i64 = LLVM.Int64Type()
    at == 0 || (words = inbounds_gep!(B, i64, words, LLVM.Value[LLVM.ConstantInt(i64, at ÷ 8)]))
    return LLVM.load!(B, i64, words)
end

# The array of the derivative's argument `arg` that `array` describes.
argument_array!(B::LLVM.IRBuilder, @nospecialize(arg::LLVM.Value), array::ArgumentArray, dl::LLVM.DataLayout)::LLVM.Value =
    array.at == ARGUMENT_ITSELF ? arg : load_argument_array!(B, arg, array.at, dl)

# The argument of the derivative that belongs to `array`. One from a global has none, and is reached again
# where its words are read (`array_words!`).
given_argument(gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray)::LLVM.Value =
    array.reached === nothing ? new_from_original(gutils, fn.parameters[array.position]) :
    LLVM.null(LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked))

# The array that the argument `arg` refers to at byte `at`.
function load_argument_array!(
        B::LLVM.IRBuilder, @nospecialize(arg::LLVM.Value), at::Int, dl::LLVM.DataLayout,
    )::LLVM.Value
    ty = arg.value_type
    if isa(ty, LLVM.PointerType)
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        i8 = LLVM.Int8Type()
        bytes = bitcast!(B, arg, LLVM.PointerType(i8, LLVM.addrspace(ty)))
        place = LLVM.gep!(B, i8, bytes, LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), at)])
        return load!(B, T_prjlvalue, bitcast!(B, place, LLVM.PointerType(T_prjlvalue, LLVM.addrspace(ty))))
    end
    while !isa(ty, LLVM.PointerType)
        # The field in which that byte is.
        index = 0
        from, inner = read_plan_aggregate_offset(dl, ty, Int[index])
        while at >= from + Int(LLVM.abi_size(dl, inner))
            index += 1
            from, inner = read_plan_aggregate_offset(dl, ty, Int[index])
        end
        arg = extract_value!(B, arg, index)
        at -= from
        ty = inner
    end
    return arg
end

# The addresses at which the elements of an array begin and end, and its sizes.
function array_extent!(
        B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), array::ArgumentArray,
    )::Tuple{LLVM.Value, LLVM.Value, Vector{LLVM.Value}}
    words = array_words!(B, val, array)
    start = load_array_word!(B, words, 0)
    bytes = LLVM.ConstantInt(LLVM.Int64Type(), Base.elsize(array.T))
    sizes = LLVM.Value[]
    dims = ndims(array.T)::Int
    for d in 1:dims
        push!(sizes, load_array_word!(B, words, array_size_byte(d, dims)))
        bytes = LLVM.mul!(B, bytes, last(sizes))
    end
    return start, LLVM.add!(B, start, bytes), sizes
end

# Where the arrays of a pair are from: the one that is read and the one that is written.
const PairOrigin = Tuple{ArraySource, ArraySource}
pair_origin(pair::LatePair)::PairOrigin = (pair[1].source, pair[2].source)

# What `late_reads` allows for arrays of different types is nothing.
overlap_kind(reader::ArgumentArray, writer::ArgumentArray, found::LateReads)::UInt8 =
    is_behind_object(reader) || is_behind_object(writer) || reader.T === writer.T ? found.kind : LATE_READ

# Whether the address `ptr` lies in the elements of `val`, the array that `array` describes. Compared as pointers, as
# Julia does not allow a pointer to the data of an array to be converted.
function lies_in_array!(
        B::LLVM.IRBuilder, @nospecialize(ptr::LLVM.Value), @nospecialize(val::LLVM.Value), array::ArgumentArray,
    )::LLVM.Value
    ty = ptr.value_type
    words = array_words!(B, val, array)
    from = LLVM.load!(B, ty, LLVM.pointercast!(B, words, LLVM.PointerType(ty, LLVM.addrspace(words.value_type))))
    dims = ndims(array.T)::Int
    bytes = LLVM.ConstantInt(LLVM.Int64Type(), Base.elsize(array.T))
    for d in 1:dims
        bytes = LLVM.mul!(B, bytes, load_array_word!(B, words, array_size_byte(d, dims)))
    end
    i8 = LLVM.Int8Type()
    start = LLVM.pointercast!(B, from, LLVM.PointerType(i8, LLVM.addrspace(ty)))
    stop = LLVM.pointercast!(B, LLVM.gep!(B, i8, start, LLVM.Value[bytes]), ty)
    return LLVM.and!(
        B, LLVM.icmp!(B, LLVM.API.LLVMIntULE, from, ptr), LLVM.icmp!(B, LLVM.API.LLVMIntULT, ptr, stop),
    )
end

# Whether the elements of the arrays `a` and `b` overlap in a way that `kind` (`LateReads`) does not
# allow: with the same data and sizes, or as one array object, they may.
function arrays_overlap!(
        B::LLVM.IRBuilder, @nospecialize(a::LLVM.Value), reader::ArgumentArray,
        @nospecialize(b::LLVM.Value), writer::ArgumentArray, kind::UInt8,
    )::LLVM.Value
    start_a, end_a, sizes_a = array_extent!(B, a, reader)
    start_b, end_b, sizes_b = array_extent!(B, b, writer)
    overlap = LLVM.and!(
        B, LLVM.icmp!(B, LLVM.API.LLVMIntULT, start_a, end_b), LLVM.icmp!(B, LLVM.API.LLVMIntULT, start_b, end_a),
    )
    kind == LATE_READ && return overlap
    kind == READS_FIRST_IN_ONE && return LLVM.and!(B, overlap, LLVM.icmp!(B, LLVM.API.LLVMIntNE, a, b))
    same = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, start_a, start_b)
    for (m, n) in zip(sizes_a, sizes_b)
        same = LLVM.and!(B, same, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, m, n))
    end
    return LLVM.and!(B, overlap, LLVM.not!(B, same))
end

# The same for many pairs. `table` has a row for each array, those that are read first, and is stored
# by columns: where the elements begin and end, the address of the array object, and its sizes, 0
# for a dimension that it does not have. `kinds` has the kind of each pair, `NO_LATE_READ` for one that
# may overlap. The result is the number of the first array that is read and shares memory, or 0.
function first_overwritten(table::Ptr{UInt}, columns::Int, kinds::Ptr{UInt8}, readers::Int, writers::Int)::Int
    rows = readers + writers
    # Often no array that is read lies between those that are written.
    lowest, highest = typemax(UInt), typemin(UInt)
    for j in (readers + 1):rows
        # One without elements shares nothing.
        unsafe_load(table, j) == unsafe_load(table, rows + j) && continue
        lowest = min(lowest, unsafe_load(table, j))
        highest = max(highest, unsafe_load(table, rows + j))
    end
    for i in 1:readers
        start, stop = unsafe_load(table, i), unsafe_load(table, rows + i)
        (start < highest && lowest < stop) || continue
        overlap = false
        @simd for j in (readers + 1):rows
            overlap |= (start < unsafe_load(table, rows + j)) & (unsafe_load(table, j) < stop)
        end
        overlap || continue
        for j in 1:writers
            other = readers + j
            kind = unsafe_load(kinds, writers * (i - 1) + j)
            (kind != NO_LATE_READ && start < unsafe_load(table, rows + other) && unsafe_load(table, other) < stop) || continue
            kind == LATE_READ && return i
            # One array object, or the same data and sizes.
            compared = kind == READS_FIRST_IN_ONE ? (2:2) : (0:(columns - 1))
            for column in compared
                (kind == READS_FIRST && column == 2) && continue
                unsafe_load(table, rows * column + i) == unsafe_load(table, rows * column + other) || return i
            end
        end
    end
    return 0
end

# A derivative of the derivative that makes this call.
EnzymeRules.inactive(::typeof(first_overwritten), args...) = true

# How many pairs are compared one by one. Each adds a branch, and with hundreds of them LLVM takes
# seconds.
const PAIRS_WITHOUT_TABLE = 4

# Where the elements of an array begin and end, the address of the array object, and its sizes.
function array_row!(B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray)::Vector{LLVM.Value}
    val = argument_array!(B, given_argument(gutils, fn, array), array, fn.parent.datalayout)
    start, stop, sizes = array_extent!(B, val, array)
    object = emit_pointerfromobjref!(B, struct_ptr!(B, val, LLVM.StructType(LLVMType[])))
    return LLVM.Value[start, stop, LLVM.ptrtoint!(B, object, LLVM.Int64Type()), sizes...]
end

# One check in one function. Different fields of a tuple start from the same parameter, and
# the answer to whether a throw can be caught depends only on the function that throws.
# Keep the planner's search budget and visited nodes local to each root.
struct ObjectPlans
    caught::Dict{LLVM.Function, Bool}
    roots::Dict{Union{Int, GlobalArray}, BuildReadNode}
    emitted::Dict{Tuple{ArgumentArray, Bool}, Tuple{LLVM.Value, LLVM.Value}}
    # For the objects that a plan lost (`narrow_lost!`).
    references::ReferenceSearch
end
function ObjectPlans()
    caught = Dict{LLVM.Function, Bool}()
    return ObjectPlans(caught, fieldtype(ObjectPlans, 2)(), fieldtype(ObjectPlans, 3)(), ReferenceSearch(caught, nothing))
end

function object_plan!(plans::ObjectPlans, fn::LLVM.Function, array::ArgumentArray)::BuildReadNode
    reached = array.reached
    key = reached === nothing ? array.position : reached
    root = get(plans.roots, key, nothing)
    root === nothing || return root
    planner = ReadPlanner(fn.parent, enzyme_context(), plans.caught)
    if reached === nothing
        root = BuildReadNode()
        read_plan_follow!(planner, fn.parameters[array.position], root, 0, 0)
    else
        root = object_plan(reached, planner)
    end
    return plans.roots[key] = root
end

# The part of that plan for what is behind `array` (`plan_behind`).
function plan_behind!(plans::ObjectPlans, fn::LLVM.Function, array::ArgumentArray, writes::Bool)::BuildReadNode
    behind = plan_behind(object_plan!(plans, fn, array), array.at, writes)
    array.reached === nothing || return behind
    T, _ = enzyme_extract_parm_type(fn, array.position, false)
    if array.at >= 0
        isa(T, DataType) || return behind
        found = reference_type_at(T, array.at)
        found === nothing && return behind
        T = something(found)
    else
        # The plan itself, which the next question needs as it is.
        found = behind
        behind = BuildReadNode()
        read_plan_merge_build!(behind, found, 0)
    end
    # The search for late reads found an array there. If the types tell of none, they do not tell enough.
    narrow_lost!(behind, T, plans.references, fn) && !writes_somewhere(behind) && return read_all_plan()
    return behind
end

# Whether the code can change the length of the vector it gets from this global.
function may_grow_vector(array::GlobalArray)::Bool
    for (fn, objects) in array.objects, bb in fn.blocks, inst in bb.instructions
        if VERSION < v"1.11-"
            isa(inst, LLVM.CallInst) || continue
            public_runtime_name(called_function_name(inst)) in ARRAY_GROWTH || continue
            may_be_object(inst.arguments[1], objects) && return true
        elseif isa(inst, LLVM.StoreInst) && inst.operands[1].value_type == LLVM.Int64Type()
            # Julia writes the new length into the vector itself. A store to an
            # element goes through the data pointer and cannot change the length.
            base, at = constant_field_pointer(inst.operands[2])
            at == array_size_byte(1, 1) && may_be_object(base, objects) && return true
        end
    end
    return false
end

# The object of `array`, which stands for the arrays behind it, and the plan of the walk to them (`plan_behind`).
function object_and_plan!(
        B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray, writes::Bool, plans::ObjectPlans,
    )::Tuple{LLVM.Value, LLVM.Value}
    pair = get(plans.emitted, (array, writes), nothing)
    pair === nothing || return pair
    i64 = LLVM.Int64Type()
    words = Int[]
    behind = plan_behind!(plans, fn, array, writes)
    add_plan_words!(words, behind, writes)
    reached = array.reached
    writes && reached !== nothing && may_grow_vector(reached) && (words[1] |= PLAN_MAY_GROW)
    given = LLVM.ConstantArray(i64, [LLVM.ConstantInt(i64, word) for word in words])
    plan = private_constant!(B.insert_block.parent.parent, given, "enzyme_read_plan")
    return plans.emitted[(array, writes)] = (array_holder!(B, gutils, fn, array), plan)
end

function array_holder!(B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray)::LLVM.Value
    reached = array.reached
    reached === nothing || return global_object!(B, reached)
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    object = argument_array!(B, new_from_original(gutils, fn.parameters[array.position]), array, fn.parent.datalayout)
    object = LLVM.pointercast!(B, object, T_prjlvalue)
    # A field may be without an object.
    missing_object = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, object, LLVM.null(T_prjlvalue))
    return LLVM.select!(B, missing_object, unsafe_to_llvm(B, nothing), object)
end

# A call from the derivative to `name`, an entry point that walks objects and says whether it found shared memory.
function call_object_walk!(B::LLVM.IRBuilder, name::String, args::Vector{LLVM.Value})::LLVM.Value
    i64 = LLVM.Int64Type()
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
    given = LLVM.Value[]
    for arg in args
        ty = arg.value_type
        if isa(ty, LLVM.PointerType)
            arg = LLVM.pointercast!(B, arg, LLVM.addrspace(ty) == Tracked ? T_prjlvalue : LLVM.PointerType(i64))
        end
        push!(given, arg)
    end
    callee, callee_ty = get_function!(
        B.insert_block.parent.parent, name, LLVM.FunctionType(i64, LLVMType[arg.value_type for arg in given]),
        LLVM.Attribute[StringAttribute("enzyme_inactive"), StringAttribute("enzyme_no_escaping_allocation")],
    )
    call = call!(B, callee_ty, callee, given)
    return LLVM.icmp!(B, LLVM.API.LLVMIntNE, call, LLVM.ConstantInt(i64, 0))
end

# A small, fixed set of plain array fields that the walk would compare, or
# nothing if it needs the general walk. In particular, a mutable record with
# inline numbers can contribute its own bytes as well as its fields.
function plain_array_fields(T::DataType, plan::BuildReadNode, writes::Bool, limit::Int)
    (fieldcount(T) > INLINE_READ_MAX_FIELDS || may_hold_float(T) || plan.elements !== nothing) && return nothing
    fields = Int[]
    for i in 1:fieldcount(T)
        S = fieldtype(T, i)
        DisjointCheck.type_holds_refs(S) || continue
        (is_number_array(S) && DisjointCheck.plain_memory(S) && !Base.isfieldatomic(T, i)) || return nothing
        may_hold_float(eltype(S)) || continue
        if !plan.all
            child = get(plan.children, Int(fieldoffset(T, i)), nothing)
            child === nothing && continue
            # A write through the data pointer counts on both array layouts.
            # Leave other paths (including a write through Memory) to the walk.
            if writes && !child.all
                data = get(child.children, 0, nothing)
                (data !== nothing && (data.all || data.written)) || return nothing
            end
        end
        push!(fields, i)
        length(fields) > limit && return nothing
    end
    return isempty(fields) ? nothing : fields
end

# The object itself can be missing (array_holder!), as can its array field.
# Use the same backing storage as the walk, including the whole Memory on Julia 1.11+.
@inline function array_field_range(object, ::Val{I})::Tuple{UInt, UInt} where {I}
    (object === nothing || !isdefined(object, I)) && return (UInt(0), UInt(0))
    return DisjointCheck.plain_range(getfield(object, I))
end
@inline array_field_overlap(object, field::Val, start::UInt, stop::UInt) =
    DisjointCheck.ranges_overlap(array_field_range(object, field), (start, stop))

# The same for any of `count` other arrays. `known` has where the elements of each begin and end.
function array_field_overlap(object, field::Val, known::Ptr{UInt}, count::Int)
    start, stop = array_field_range(object, field)
    # One without elements shares nothing.
    start < stop || return false
    overlap = false
    @simd for k in 1:count
        other, other_stop = unsafe_load(known, 2k - 1), unsafe_load(known, 2k)
        overlap |= (other < other_stop) & (start < other_stop) & (other < stop)
    end
    return overlap
end
EnzymeRules.inactive(::typeof(array_field_overlap), args...) = true

# Whether one of these `fields` of the object of `array` shares memory with an array that `pairs` has beside it. A few
# are compared one by one, more of them in a loop over a table.
function array_fields_overlap!(
        B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray, writes::Bool,
        pairs::Vector{LatePair}, fields::Vector{Int},
    )::LLVM.Value
    object = array_holder!(B, gutils, fn, array)
    words = LLVM.Value[]
    for (reader, writer, _) in pairs
        other = writes ? reader : writer
        val = argument_array!(B, given_argument(gutils, fn, other), other, fn.parent.datalayout)
        start, stop, _ = array_extent!(B, val, other)
        push!(words, start, stop)
    end
    one_by_one = length(pairs) * length(fields) <= PAIRS_WITHOUT_TABLE
    others = one_by_one ? Vector{LLVM.Value}[words[k:(k + 1)] for k in 1:2:length(words)] :
        Vector{LLVM.Value}[[word_table!(B, words), LLVM.ConstantInt(LLVM.Int64Type(), length(pairs))]]
    mode = get_mode(gutils)
    lost = LLVM.ConstantInt(false)
    for i in fields
        tt = one_by_one ? Tuple{Union{Nothing, array.T}, Val{i}, UInt, UInt} : Tuple{Union{Nothing, array.T}, Val{i}, Ptr{UInt}, Int}
        mi = my_methodinstance(mode == API.DEM_ForwardMode ? Forward : Reverse, typeof(array_field_overlap), tt, enzyme_world())
        callee = nested_codegen!(mode, fn.parent, mi, true)
        push!(callee.function_attributes, StringAttribute("enzyme_inactive"))
        for args in others
            call = call_with_addresses!(B, callee, LLVM.Value[object, args...])
            lost = LLVM.or!(B, lost, LLVM.icmp!(B, LLVM.API.LLVMIntNE, call, LLVM.null(call.value_type)))
        end
    end
    return lost
end

# Whether an array behind the object of `array` shares memory with one that `pairs` has beside it, which the
# function reads if `writes` is set, and else writes (`overwrites_behind`).
function overwritten_behind!(
        B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, array::ArgumentArray, writes::Bool, pairs::Vector{LatePair},
        plans::ObjectPlans,
    )::LLVM.Value
    if array.T !== Nothing
        behind = plan_behind!(plans, fn, array, writes)
        fields = plain_array_fields(array.T, behind, writes, PAIRS_WITHOUT_TABLE)
        fields === nothing || return array_fields_overlap!(B, gutils, fn, array, writes, pairs, fields)
    end
    i64 = LLVM.Int64Type()
    words = LLVM.Value[]
    for (reader, writer, found) in pairs
        row = array_row!(B, gutils, fn, writes ? reader : writer)
        kind = overlap_kind(reader, writer, found)
        append!(words, row[1:3])
        push!(words, LLVM.ConstantInt(i64, Int(kind)), LLVM.ConstantInt(i64, length(row) - 3))
        append!(words, row[4:end])
    end
    known = word_table!(B, words)
    object, plan = object_and_plan!(B, gutils, fn, array, writes, plans)
    args = LLVM.Value[object, plan, LLVM.ConstantInt(i64, Int(writes)), known, LLVM.ConstantInt(i64, length(pairs))]
    return call_object_walk!(B, OVERWRITES_BEHIND, args)
end

# The same if both arrays are behind an object (`overwrites_between`).
function overwritten_between!(
        B::LLVM.IRBuilder, reader::Tuple{LLVM.Value, LLVM.Value}, writer::Tuple{LLVM.Value, LLVM.Value},
    )::LLVM.Value
    args = LLVM.Value[reader..., writer...]
    return call_object_walk!(B, OVERWRITES_BETWEEN, args)
end

function array_numbers(arrays::Vector{ArgumentArray})::Dict{ArgumentArray, Int}
    numbers = Dict{ArgumentArray, Int}()
    for (j, array) in enumerate(arrays)
        numbers[array] = j
    end
    return numbers
end

# The number of the array in `readers` that shares memory with one that `pairs` has beside it, or 0.
function first_overwritten!(
        B::LLVM.IRBuilder, gutils::GradientUtils, fn::LLVM.Function, pairs::Vector{LatePair}, readers::Vector{ArgumentArray},
    )::LLVM.Value
    i64, i8 = LLVM.Int64Type(), LLVM.Int8Type()
    writers = unique!(ArgumentArray[pair[2] for pair in pairs])
    rows = [readers; writers]
    columns = 3
    for array in rows
        columns = max(columns, 3 + ndims(array.T))
    end
    kinds = fill(NO_LATE_READ, length(readers) * length(writers))
    reader_index, writer_index = array_numbers(readers), array_numbers(writers)
    for (reader, writer, found) in pairs
        at = length(writers) * (reader_index[reader] - 1) + writer_index[writer]
        kinds[at] = overlap_kind(reader, writer, found)
    end
    words = fill!(Vector{LLVM.Value}(undef, columns * length(rows)), LLVM.ConstantInt(i64, 0))
    for (row, array) in enumerate(rows), (column, word) in enumerate(array_row!(B, gutils, fn, array))
        words[length(rows) * (column - 1) + row] = word
    end
    table = word_table!(B, words)
    mod = B.insert_block.parent.parent
    given = private_constant!(mod, LLVM.ConstantArray(i8, [LLVM.ConstantInt(i8, kind) for kind in kinds]), "enzyme_late_reads")
    callee = nested_codegen!(get_mode(gutils), mod, first_overwritten, Tuple{Ptr{UInt}, Int, Ptr{UInt8}, Int, Int})
    push!(callee.function_attributes, StringAttribute("enzyme_inactive"))
    args = LLVM.Value[
        table, LLVM.ConstantInt(i64, columns), given, LLVM.ConstantInt(i64, length(readers)), LLVM.ConstantInt(i64, length(writers)),
    ]
    return call_with_addresses!(B, callee, args)
end

function private_constant!(mod::LLVM.Module, val::LLVM.Constant, name::String)::LLVM.GlobalVariable
    kept = LLVM.GlobalVariable(mod, val.value_type, name)
    kept.initializer = val
    kept.linkage = LLVM.Linkage.Private
    kept.constant = true
    return kept
end

# A stack slot of the function into which `B` writes.
function entry_alloca!(B::LLVM.IRBuilder, ty::LLVM.LLVMType)::LLVM.Value
    builder = IRBuilder()
    position!(builder, LLVM.before(first(B.insert_block.parent.entry.instructions)))
    slot = LLVM.alloca!(builder, ty)
    LLVM.dispose(builder)
    return slot
end

# A table on the stack of the integers `words`, some of which are addresses. Its type says that a word can be
# either, or a derivative of this derivative would find that a table of integers holds pointers.
function word_table!(B::LLVM.IRBuilder, words::Vector{LLVM.Value})::LLVM.Value
    i64 = LLVM.Int64Type()
    ty = LLVM.ArrayType(i64, length(words))
    table = entry_alloca!(B, ty)
    ctx = LLVM.context(ty)
    types, either = TypeTree(API.DT_Pointer, ctx), TypeTree(API.DT_Anything, ctx)
    only!(either, -1)
    merge!(types, either)
    only!(types, -1)
    table.metadata["enzyme_type"] = to_md(types, ctx)
    for (k, word) in enumerate(words)
        LLVM.store!(B, word, inbounds_gep!(B, ty, table, LLVM.Value[LLVM.ConstantInt(i64, 0), LLVM.ConstantInt(i64, k - 1)]))
    end
    return table
end

# Call the compiled Julia function `callee`, which takes a `Ptr` as a pointer or as an integer.
function call_with_addresses!(B::LLVM.IRBuilder, callee::LLVM.Function, args::Vector{LLVM.Value})::LLVM.Value
    given = LLVM.Value[]
    @assert length(callee.parameters) == length(args)
    for (arg, param) in zip(args, callee.parameters)
        ty = param.value_type
        if isa(arg.value_type, LLVM.PointerType)
            arg = isa(ty, LLVM.IntegerType) ? LLVM.ptrtoint!(B, arg, ty) : LLVM.pointercast!(B, arg, ty)
        end
        push!(given, arg)
    end
    call = call!(B, callee.function_type, callee, given)
    call.callconv = callee.callconv
    copy_abi_attrs!(call, callee)
    # LLVM wants a location for a call that it can inline into a function that has one.
    if call.debug_location === nothing
        sp = B.insert_block.parent.subprogram
        sp === nothing || (call.debug_location = DILocation(0, 0, sp))
    end
    return call
end

# Whether the views at these addresses have an element in common, as far as their indices tell.
# `overlap` says whether their parents share memory.
function views_overlap(overlap::Bool, a::Ptr{A}, b::Ptr{B})::Bool where {A <: SubArray, B <: SubArray}
    overlap || return false
    v, w = unsafe_load(a), unsafe_load(b)
    (isempty(v) || isempty(w)) && return false
    p, q = parent(v), parent(w)
    if pointer(p) == pointer(q) && size(p) == size(q)
        apart(parentindices(v), parentindices(w)) && return false
    end
    first_v, last_v = element_bounds(v)
    first_w, last_w = element_bounds(w)
    return first_v <= last_w && first_w <= last_v
end

# A derivative of the derivative that makes this call.
EnzymeRules.inactive(::typeof(views_overlap), args...) = true

const ViewIndex = Union{Int, AbstractRange{Int}}

# Whether views with these indices of one array are apart in some dimension.
apart(::Tuple{}, ::Tuple{})::Bool = false
apart(v::Tuple, w::Tuple)::Bool =
    length(v) == length(w) && (indices_apart(first(v), first(w)) || apart(Base.tail(v), Base.tail(w)))
indices_apart(i::Int, j::Int)::Bool = i != j
indices_apart(i::Int, j::AbstractRange{Int})::Bool = !(i in j)
indices_apart(i::AbstractRange{Int}, j::Int)::Bool = !(j in i)
indices_apart(i::AbstractRange{Int}, j::AbstractRange{Int})::Bool = isempty(intersect(i, j))
indices_apart(i, j)::Bool = false

# The addresses of the first and the last element of a view, or of its parent if other indices than
# numbers and ranges pick them.
function element_bounds(v::SubArray)::Tuple{UInt, UInt}
    p, indices = parent(v), parentindices(v)
    start = UInt(pointer(p))
    low, high = index_bounds(indices, size(p), 1, length(p))
    return start + (low - 1) * Base.elsize(p), start + (high - 1) * Base.elsize(p)
end
function index_bounds(indices::Tuple{Vararg{ViewIndex}}, dims::Dims, step::Int, ::Int)::Tuple{Int, Int}
    isempty(indices) && return 1, 1
    i = first(indices)
    low, high = minmax(first(i), last(i))
    rest = isempty(dims) ? () : Base.tail(dims)
    next = isempty(dims) ? step : step * first(dims)
    low_rest, high_rest = index_bounds(Base.tail(indices), rest, next, 0)
    return (low - 1) * step + low_rest, (high - 1) * step + high_rest
end
index_bounds(::Tuple, ::Dims, ::Int, len::Int)::Tuple{Int, Int} = (1, len)

# The address, on the stack, of a copy of the view that `array` describes in the argument `arg`.
function view_address!(B::LLVM.IRBuilder, @nospecialize(arg::LLVM.Value), array::ArgumentArray)::LLVM.Value
    i8 = LLVM.Int8Type()
    at = LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), array.at)]
    val = arg
    if isa(arg.value_type, LLVM.PointerType)
        ty = convert(LLVM.LLVMType, array.view)
        place = LLVM.inbounds_gep!(B, i8, struct_ptr!(B, arg, i8), at)
        val = LLVM.load!(B, ty, LLVM.pointercast!(B, place, LLVM.PointerType(ty, Derived)))
        at = LLVM.Value[]
    end
    slot = entry_alloca!(B, val.value_type)
    LLVM.store!(B, val, slot)
    bytes = LLVM.pointercast!(B, slot, LLVM.PointerType(i8))
    return isempty(at) ? bytes : LLVM.inbounds_gep!(B, i8, bytes, at)
end

# On `views_overlap`, which only reads what it gets: a function may call it twice (`may_run_twice`).
const COMPARES_VIEWS = "enzymejl_compares_views"

# `overlap`, unless both arrays are parents of views that have no element in common.
function views_overlap!(
        B::LLVM.IRBuilder, gutils::GradientUtils, @nospecialize(overlap::LLVM.Value),
        @nospecialize(constant::LLVM.Value), reader::ArgumentArray,
        @nospecialize(shadowed::LLVM.Value), writer::ArgumentArray,
    )::LLVM.Value
    (reader.view === nothing || writer.view === nothing) && return overlap
    mod = B.insert_block.parent.parent
    callee = nested_codegen!(get_mode(gutils), mod, views_overlap, Tuple{Bool, Ptr{reader.view}, Ptr{writer.view}})
    push!(callee.function_attributes, StringAttribute("enzyme_inactive"))
    push!(callee.function_attributes, StringAttribute(COMPARES_VIEWS))
    args = LLVM.Value[
        zext!(B, overlap, LLVM.Int8Type()), view_address!(B, constant, reader), view_address!(B, shadowed, writer),
    ]
    call = call_with_addresses!(B, callee, args)
    return LLVM.icmp!(B, LLVM.API.LLVMIntNE, call, LLVM.null(call.value_type))
end

const OVERWRITTEN_READ_HEADLINE = "The derivative of values stored in an array would be lost."

# Printing an instruction separately makes LLVM number the whole function again.
# For a batch, walk the instructions and LLVM's print of the function in the same
# order. Keep only the lines we need, keyed by instruction (even two identical
# stores can belong to different readers). The original function stays fixed
# while we build the checks in the derivative. Metadata references then use
# the numbers in the printed function, which can differ from a standalone print.
const OverwriteText = Dict{LLVM.Instruction, String}
const MIN_BATCHED_INSTRUCTIONS = 64

# LLVM starts an instruction with two spaces and a result or an opcode. Block
# labels, debug records and continuations (e.g. switch cases and the closing
# bracket, or the destinations of an invoke) do not start this way.
function starts_instruction(line::SubString{String})::Bool
    ncodeunits(line) >= 3 && startswith(line, "  ") || return false
    return line[3] == '%' || 'a' <= line[3] <= 'z'
end

function overwrite_text(fn::LLVM.Function, pairs::Vector{LatePair})::OverwriteText
    text = OverwriteText()
    # Printing every operand in the function costs more than a few slot walks.
    2 * length(pairs) < MIN_BATCHED_INSTRUCTIONS && return text
    for (_, _, found) in pairs
        text[found.read::LLVM.Instruction] = ""
        text[found.write::LLVM.Instruction] = ""
    end
    length(text) < MIN_BATCHED_INSTRUCTIONS && return empty!(text)
    lines = Iterators.filter(starts_instruction, eachsplit(string(fn), '\n'))
    next = iterate(lines)
    for block in fn.blocks, inst in block.instructions
        # If the printer's layout changes, discard the entire index.
        next === nothing && return empty!(text)
        line, state = next
        # The usual witnesses fit on one line. Keep the standalone printer for
        # other uses of an escaped pointer, which can span several lines.
        if haskey(text, inst) && isa(inst, Union{LLVM.LoadInst, LLVM.StoreInst, LLVM.CallInst, LLVM.PtrToIntInst})
            text[inst] = String(line)
        end
        next = iterate(lines, state)
    end
    next === nothing || empty!(text)
    return text
end

function overwrite_instruction(text::OverwriteText, @nospecialize(inst::LLVM.Instruction))::String
    line = get(text, inst, "")
    isempty(line) || return line
    return text[inst] = string(inst)
end

# With `one_of_many`, the array that is read may share memory with another one than that of the store.
function overwritten_read_message(
        found::LateReads, origin::PairOrigin, one_of_many::Bool = false, text::OverwriteText = OverwriteText(),
    )::String
    io = IOBuffer()
    println(io, OVERWRITTEN_READ_HEADLINE)
    println(io)
    reader, writer = origin
    stores = "The function stores values that depend on a differentiated input "
    if reader == FROM_GLOBAL && writer == FROM_GLOBAL
        println(
            io, stores, "in an array that it has from a global, and may read them back from there. ",
            "An array in a global has no derivative.",
        )
        println(io)
        println(
            io, "Pass the array to the function as `Duplicated` and use it only through that argument, ",
            "or allocate it in the function.",
        )
    elseif reader == FROM_GLOBAL || writer == FROM_GLOBAL
        constant = FROM_CONST in origin
        given = constant ? "`Const`" : "`Duplicated`"
        println(
            io, "An argument given as ", given, " shares memory with an array that the function has from a global. ", stores,
            writer == FROM_GLOBAL ? "in the array of the global and may read them through the argument. " :
                "through the argument and may read them from the global. ",
            constant ? "Neither has a derivative." : "The array in the global has no derivative.",
        )
        println(io)
        println(
            io, constant ? "Pass the array as `Duplicated` and use it" : "Use the array", " only through the argument, ",
            "or pass a copy as the ", given, " argument.",
        )
    elseif reader == FROM_CONST && writer == FROM_CONST
        println(
            io, "Two arguments given as `Const` share memory. ", stores,
            "through one and may read them through the other. Neither has a derivative.",
        )
        println(io)
        println(io, "Pass the array as `Duplicated` with the same shadow in both places, or pass two different arrays.")
    else
        println(
            io, "Two arguments share memory, one given as `Const` and one as `Duplicated`. ", stores,
            writer == FROM_CONST ? "through the first, which has no derivative, and may read them through the second." :
                "through the second and may read them through the first, which has no derivative.",
        )
        println(io)
        println(
            io, "Pass the array as `Duplicated` with the same shadow in both places, ",
            "or pass a copy as the `Const` argument.",
        )
    end
    println(io)
    println(io, one_of_many ? " A store:   " : " The store: ", overwrite_instruction(text, found.write))
    println(io, " The read:  ", overwrite_instruction(text, found.read))
    return String(take!(io))
end

# Raise in the derivative if two of the arguments of `orig`, a call of `OVERWRITTEN_READ_CHECK`,
# share memory in a way that loses a derivative, or one of them and an array from a global.
function check_overwritten_reads!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    fn = orig.parent.parent
    params = collect(LLVM.Value, fn.parameters)
    constants, shadoweds = ArgumentArray[], ArgumentArray[]
    count = convert(Int, orig.arguments[1]::LLVM.ConstantInt)
    for k in 2:length(orig.arguments)
        arg = orig.arguments[k]
        constant = k <= count + 1
        is_constant_value(gutils, arg) == constant || continue
        source = constant ? FROM_CONST : FROM_DUPLICATED
        append!(constant ? constants : shadoweds, argument_arrays(fn, findfirst(==(arg), params)::Int, source))
    end
    pairs = late_pairs(fn, ArraysBySource(fn.parent, constants, shadoweds), gutils)
    relies_on_separate_arrays!(fn.parent, pairs)
    text = overwrite_text(fn, pairs)
    raise_behind_objects!(B, gutils, orig, filter(has_object, pairs), text)
    filter!(!has_object, pairs)
    start_range_notes!(B, gutils, orig, pairs, text)
    many = Dict{PairOrigin, Vector{LatePair}}()
    for pair in pairs
        reader, writer, found = pair
        if length(pairs) > PAIRS_WITHOUT_TABLE && (reader.view === nothing || writer.view === nothing)
            push!(get!(Vector{LatePair}, many, pair_origin(pair)), pair)
            continue
        end
        given_a, given_b = given_argument(gutils, fn, reader), given_argument(gutils, fn, writer)
        a = argument_array!(B, given_a, reader, fn.parent.datalayout)
        b = argument_array!(B, given_b, writer, fn.parent.datalayout)
        overlap = arrays_overlap!(B, a, reader, b, writer, overlap_kind(reader, writer, found))
        overlap = views_overlap!(B, gutils, overlap, given_a, reader, given_b, writer)
        raise_overwritten_read!(B, orig, overwritten_read_message(found, pair_origin(pair), false, text), overlap)
    end
    for origin in sort!(collect(keys(many)))
        check_many_pairs!(B, gutils, orig, many[origin], origin, text)
    end
    return nothing
end

# The pairs whose reader (`side` 1) or writer (2) is behind another object, and the other array is not. Those with the
# same object and origin stand together.
function pairs_of_objects(pairs::Vector{LatePair}, side::Int)::Vector{Vector{LatePair}}
    found = Vector{LatePair}[]
    for pair in pairs
        is_behind_object(pair[side]) && !is_behind_object(pair[3 - side]) || continue
        k = 1
        while k <= length(found)
            other = first(found[k])
            other[side] == pair[side] && pair_origin(other) == pair_origin(pair) && break
            k += 1
        end
        k <= length(found) ? push!(found[k], pair) : push!(found, LatePair[pair])
    end
    return found
end

# The pairs of one origin are in reader order. Store runs of writer indices, inclusive,
# for each reader. In particular, if the function alternates stores with reads, the
# growing prefix of writers for each reader takes two words. Never add a pair for a
# read that can only happen before its store.
function object_pair_words(pairs::Vector{LatePair}, readers::Vector{ArgumentArray}, writers::Vector{ArgumentArray})::Vector{Int}
    numbers = array_numbers(writers)
    words = Vector{Int}(undef, 3 + length(readers))
    words[1], words[2] = -length(readers), length(writers)
    k = 1
    for (i, reader) in enumerate(readers)
        words[2 + i] = length(words) + 1
        while k <= length(pairs) && pairs[k][1] == reader
            j = numbers[pairs[k][2]]
            if length(words) >= words[2 + i] && last(words) + 1 == j
                words[end] = j
            else
                push!(words, j, j)
            end
            k += 1
        end
    end
    @assert k > length(pairs)
    words[3 + length(readers)] = length(words) + 1
    return words
end

# The first object on either side is passed directly, just as for one pair. For
# more pairs, the first pointer gives the constant list of pairs. The other gives
# a stack table of (object, plan) rows, writers first. Its unused first word gets
# the index of the first reader to report. Keep every object live across the call.
function object_tables!(
        B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, plans::ObjectPlans, pairs::Vector{LatePair},
        readers::Vector{ArgumentArray},
    )::LLVM.Value
    writers = unique!(ArgumentArray[pair[2] for pair in pairs])
    i64 = LLVM.Int64Type()
    words = object_pair_words(pairs, readers, writers)
    given = LLVM.ConstantArray(i64, [LLVM.ConstantInt(i64, word) for word in words])
    lists = private_constant!(B.insert_block.parent.parent, given, "enzyme_object_pairs")
    roots, rows = LLVM.Value[], LLVM.Value[]
    for writes in (true, false)
        for (i, array) in enumerate(writes ? writers : readers)
            object, plan = object_and_plan!(B, gutils, orig.parent.parent, array, writes, plans)
            push!(roots, object)
            address = if i == 1
                LLVM.ConstantInt(i64, 0)
            else
                ptr = emit_pointerfromobjref!(B, struct_ptr!(B, object, LLVM.StructType(LLVMType[])))
                LLVM.ptrtoint!(B, ptr, i64)
            end
            push!(rows, address, LLVM.ptrtoint!(B, plan, i64))
        end
    end
    table = word_table!(B, rows)
    token = emit_gc_preserve_begin(B, roots)
    overwritten_between!(B, (roots[length(writers) + 1], lists), (first(roots), table))
    emit_gc_preserve_end(B, token)
    return LLVM.load!(B, i64, LLVM.pointercast!(B, table, LLVM.PointerType(i64)))
end

# The same for pairs of which one array or both are behind another object.
function raise_behind_objects!(
        B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, pairs::Vector{LatePair}, text::OverwriteText,
    )::Nothing
    isempty(pairs) && return nothing
    fn = orig.parent.parent
    plans = ObjectPlans()
    groups = Dict{PairOrigin, Vector{LatePair}}()
    for pair in pairs
        reader, writer, _ = pair
        is_behind_object(reader) && is_behind_object(writer) || continue
        push!(get!(Vector{LatePair}, groups, pair_origin(pair)), pair)
    end
    for origin in sort!(collect(keys(groups)))
        group = groups[origin]
        if length(group) > 1
            readers = unique!(ArgumentArray[pair[1] for pair in group])
            lost = object_tables!(B, gutils, orig, plans, group, readers)
            raise_many_pairs!(B, orig, group, origin, lost, text)
            continue
        end
        reader, writer, found = only(group)
        message = overwritten_read_message(found, origin, false, text)
        a = object_and_plan!(B, gutils, fn, reader, false, plans)
        b = object_and_plan!(B, gutils, fn, writer, true, plans)
        raise_overwritten_read!(B, orig, message, overwritten_between!(B, a, b))
    end
    # One walk for each object, along what the function reads there or what it writes.
    for side in (1, 2)
        for beside in pairs_of_objects(pairs, side)
            array, origin = first(beside)[side], pair_origin(first(beside))
            lost = overwritten_behind!(B, gutils, fn, array, side == 2, beside, plans)
            message = overwritten_read_message(last(first(beside)), origin, length(beside) > 1, text)
            raise_overwritten_read!(B, orig, message, lost)
        end
    end
    return nothing
end

# The same for many pairs of one origin at once.
function check_many_pairs!(
        B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst, many::Vector{LatePair}, origin::PairOrigin, text::OverwriteText,
    )::Nothing
    readers = unique!(ArgumentArray[pair[1] for pair in many])
    lost = first_overwritten!(B, gutils, orig.parent.parent, many, readers)
    return raise_many_pairs!(B, orig, many, origin, lost, text)
end

function raise_many_pairs!(
        B::LLVM.IRBuilder, orig::LLVM.CallInst, many::Vector{LatePair}, origin::PairOrigin, @nospecialize(lost::LLVM.Value), text::OverwriteText,
    )::Nothing
    # The first is never raised. The pairs of one reader stand together.
    messages = LLVM.Constant[]
    for (k, (reader, _, found)) in enumerate(many)
        (k > 1 && many[k - 1][1] == reader) && continue
        push!(messages, globalstring_ptr!(B, overwritten_read_message(found, origin, true, text), "enz_exception"))
    end
    pushfirst!(messages, first(messages))
    # A dynamic call, for the reason given in `julia_undef_value_for_type`.
    all_messages = Base.inferencebarrier(LLVM.ConstantArray)(first(messages).value_type, messages)::LLVM.Constant
    table = private_constant!(B.insert_block.parent.parent, all_messages, "enzyme_late_read_messages")
    place = inbounds_gep!(B, all_messages.value_type, table, LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), 0), lost])
    message = LLVM.load!(B, first(messages).value_type, place)
    raise_overwritten_read!(B, orig, message, LLVM.icmp!(B, LLVM.API.LLVMIntNE, lost, LLVM.ConstantInt(LLVM.Int64Type(), 0)))
    return nothing
end

function raise_overwritten_read!(
        B::LLVM.IRBuilder, orig::LLVM.CallInst, @nospecialize(message::Union{String, LLVM.Value}), @nospecialize(cond::LLVM.Value),
    )::Nothing
    mi, world = mixed_activity_method(orig)
    if mi === nothing
        emit_error(B, nothing, message, EnzymeRuntimeActivityError{Cstring, Nothing, Nothing}, cond)
    else
        emit_error(B, nothing, (message, mi, world), EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt}, cond)
    end
    return nothing
end
