# Constant data used as temporary storage for differentiated values (repair
# `const_storage_error`).
#
# Where constant data meets active data, the mixed activity handler gives it a
# zero-filled copy as its shadow (`constant_argument_data`, `src/errors.jl`). That
# is right while the function only reads the data, or only writes it. It is wrong
# when the function stores values that depend on a differentiated input into the
# data and reads them back: every site gets a copy of its own, and a read that is
# no such site reads the primal, so the stores go into one copy and the reads come
# from another, or from none. The derivative of the stored values is then lost
# with no error (Julia 1.10 merges one loaded array twice, as the object and as
# its array header, and gave `0.0`).
#
# `Const(x)` states that nothing reached from `x` holds such a value, so this use
# is the caller's mistake (Enzyme's FAQ, "Activity of temporary storage"). The
# handler raises the `EnzymeRuntimeActivityError` registered Enzyme raises at the
# site instead of making the copy; `constant_storage_misuse` finds the use.

# An offset that is not known when compiling.
const ANY_OFFSET = typemin(Int)

"""
    StoragePath

Where a pointer points, relative to an object. `fields` are the offsets of the
pointers loaded on the way from the object to one block of memory (none for the
object itself, `[0]` for the element data of a Julia 1.10 array), and `offset` is
the offset in that block; either may be `ANY_OFFSET`. With `deep`, the pointer may
point into that block or any block reached from it.
"""
struct StoragePath
    fields::Vector{Int}
    offset::Int
    deep::Bool
end

same_path(a::StoragePath, b::StoragePath)::Bool =
    a.deep == b.deep && a.offset == b.offset && a.fields == b.fields

offsets_overlap(a::Int, b::Int)::Bool = a == b || a == ANY_OFFSET || b == ANY_OFFSET
add_offsets(a::Int, b::Int)::Int = (a == ANY_OFFSET || b == ANY_OFFSET) ? ANY_OFFSET : a + b

# Whether the blocks `fields` leads to start with the blocks `prefix` leads to.
function starts_with(fields::Vector{Int}, prefix::Vector{Int})::Bool
    length(prefix) <= length(fields) || return false
    for i in eachindex(prefix)
        offsets_overlap(fields[i], prefix[i]) || return false
    end
    return true
end

# Whether an access at `a` and one at `b` may touch the same bytes.
function may_overlap(a::StoragePath, b::StoragePath)::Bool
    if a.deep
        return starts_with(b.fields, a.fields) || (b.deep && starts_with(a.fields, b.fields))
    elseif b.deep
        return starts_with(a.fields, b.fields)
    end
    return length(a.fields) == length(b.fields) && starts_with(a.fields, b.fields) &&
        offsets_overlap(a.offset, b.offset)
end

# The path of a pointer that two different paths lead to (a phi, a loop).
function merge_paths(a::StoragePath, b::StoragePath)::StoragePath
    same_path(a, b) && return a
    if !a.deep && !b.deep && length(a.fields) == length(b.fields)
        fields = Int[a.fields[i] == b.fields[i] ? a.fields[i] : ANY_OFFSET for i in eachindex(a.fields)]
        return StoragePath(fields, a.offset == b.offset ? a.offset : ANY_OFFSET, false)
    end
    n = 0
    while n < min(length(a.fields), length(b.fields)) && a.fields[n + 1] == b.fields[n + 1]
        n += 1
    end
    return StoragePath(a.fields[1:n], ANY_OFFSET, true)
end

# The path `rel`, which is relative to the block and offset `base` points to.
function extend_path(base::StoragePath, rel::StoragePath)::StoragePath
    base.deep && return base
    if isempty(rel.fields)
        rel.deep && return StoragePath(base.fields, ANY_OFFSET, true)
        return StoragePath(base.fields, add_offsets(base.offset, rel.offset), false)
    end
    fields = vcat(base.fields, add_offsets(base.offset, rel.fields[1]), rel.fields[2:end])
    return StoragePath(fields, rel.offset, rel.deep)
end

# The block a pointer at `path` points into and every block reached from it.
below(path::StoragePath)::StoragePath = StoragePath(path.fields, ANY_OFFSET, true)

"""
    StorageUse

What a function does with one object: `stores` are the places it stores
floating-point data to, `reads` those it reads or hands to code that may read
them, each with one instruction that does so. `loads` are the reads that are
certain: a load of floating-point data, a copy out of the object, and an operand
that a routine without a body is declared to only read. `returned` is where a
pointer it returns points, if it returns one into the object.
"""
struct StorageUse
    stores::Vector{Tuple{StoragePath, LLVM.Instruction}}
    reads::Vector{Tuple{StoragePath, LLVM.Instruction}}
    loads::Vector{Tuple{StoragePath, LLVM.Instruction}}
    returned::Union{Nothing, StoragePath}
end

StorageUse() = StorageUse(
    Tuple{StoragePath, LLVM.Instruction}[], Tuple{StoragePath, LLVM.Instruction}[],
    Tuple{StoragePath, LLVM.Instruction}[], nothing,
)

# The block of memory a pointer at `path` points into, at any offset.
whole_block(path::StoragePath)::StoragePath = StoragePath(path.fields, ANY_OFFSET, path.deep)

# More places than this are recorded as one: anywhere in the object.
const MAX_STORAGE_PLACES = 32

function record_access!(
        accesses::Vector{Tuple{StoragePath, LLVM.Instruction}}, path::StoragePath, inst::LLVM.Instruction,
    )::Nothing
    for (known, _) in accesses
        same_path(known, path) && return nothing
    end
    push!(accesses, (path, inst))
    if length(accesses) > MAX_STORAGE_PLACES
        first_inst = accesses[1][2]
        empty!(accesses)
        push!(accesses, (StoragePath(Int[], ANY_OFFSET, true), first_inst))
    end
    return nothing
end

"""
    holds_float(ty::LLVM.LLVMType)::Bool

Whether a value of type `ty` is floating-point data or an aggregate holding some.
"""
holds_float(@nospecialize(ty::LLVM.LLVMType))::Bool = is_float_data(ty)
holds_float(ty::LLVM.ArrayType)::Bool = holds_float(read_plan_array_eltype(ty))
function holds_float(ty::LLVM.StructType)::Bool
    for elty in ty.elements
        holds_float(elty) && return true
    end
    return false
end

# Calls that take a pointer without reading or writing what it points to.
const STORAGE_NEUTRAL_CALLS = (
    "julia.write_barrier", "julia.write_barrier_binding", "julia.typeof",
    "llvm.julia.gc_preserve_begin", "llvm.julia.gc_preserve_end",
    "julia.gc_preserve_begin", "julia.gc_preserve_end",
)

# Whether a call of the function named `nm` neither reads nor writes the memory its
# pointer operands point to.
function is_storage_neutral_call(nm::String)::Bool
    nm in STORAGE_NEUTRAL_CALLS && return true
    return startswith(nm, "llvm.lifetime.") || startswith(nm, "llvm.dbg.") ||
        startswith(nm, "llvm.assume") || startswith(nm, "llvm.invariant.") ||
        startswith(nm, "llvm.experimental.noalias.scope") ||
        startswith(nm, "llvm.enzyme.lifetime")
end

# Whether the declaration of `fn` or the call says that parameter `i` is only read.
function is_readonly_parameter(call::LLVM.CallInst, fn::LLVM.Function, i::Int)::Bool
    for attrs in (fn.parameter_attributes[i], call.argument_attributes[i])
        (haskey(attrs, :readonly) || haskey(attrs, :readnone)) && return true
    end
    return false
end

"""
    BlasOperands

How a BLAS or LAPACK routine that libEnzyme knows uses the operands of one call
that point to the object: `reads` if one of them is an input, `writes` if one is an
output.
"""
struct BlasOperands
    reads::Bool
    writes::Bool
end

"""
    blas_operands(call, fn, positions)::Union{Nothing, BlasOperands}

How `fn`, a function without a body, uses its operands at `positions`, if it is a
BLAS or LAPACK routine libEnzyme knows (`nothing` otherwise). libEnzyme marks the
pointer parameters that such a routine only reads as `readonly`, which leaves its
outputs unmarked; a declaration that marks no parameter says nothing about any of
them. Julia 1.12 and later declare a library routine that Julia resolves at run time
under a name of the call site (`ejlstr\$dgemv_64_\$libblastrampoline.so.5`), and its
`enzyme_math` attribute names the routine.
"""
function blas_operands(call::LLVM.CallInst, fn::LLVM.Function, positions::Vector{Int})::Union{Nothing, BlasOperands}
    routine = enzyme_math_name(fn)
    API.supports_blas_library_call(routine === nothing ? LLVM.name(fn) : routine) === true || return nothing
    nparms = length(fn.parameters)
    last(positions) <= nparms || return nothing
    marked = false
    for i in 1:nparms
        if is_readonly_parameter(call, fn, i)
            marked = true
            break
        end
    end
    marked || return nothing
    reads = false
    writes = false
    for i in positions
        if is_readonly_parameter(call, fn, i)
            reads = true
        else
            writes = true
        end
    end
    return BlasOperands(reads, writes)
end

# Whether an operand of `call` other than those at `positions` is active, so that
# what the callee computes from its other operands and stores may depend on a
# differentiated input.
function has_other_active_operand(gutils::GradientUtils, call::LLVM.CallInst, positions::Vector{Int})::Bool
    for (i, op) in enumerate(call.arguments)
        i in positions && continue
        is_constant_value(gutils, op) || return true
    end
    return false
end

"""
    storage_use(roots, fn, gutils, summaries)::StorageUse

Follow the pointers `roots` to one object through the function `fn`. Casts,
`getelementptr`s, phis and selects point into the same block of memory, and a
pointer loaded from it points to a block reached from it (an array's element
data, an object it refers to); a `StoragePath` says which.

- A store of floating-point data is recorded in `stores`, and so is a `memcpy`
  or `memmove` into the object. With `gutils`, the activity analysis of `fn`,
  only a stored value or a copied source that may be active counts.
- A load of floating-point data is recorded in `reads`. So is every use this
  walk cannot follow, since the code behind it may read what the pointer reaches:
  a copy out of the object, a call into code without a body, a pointer that is
  stored other than back into the field it was loaded from (`stored_back`), and an
  address that may become a pointer again (`never_pointer_again`). The reads that
  are certain are recorded in `loads` too.
- A callee with a body is summarized once per parameter (`summaries`), without
  activity: its stores count when the call has another operand that is active.
  What it stores then need not depend on that operand, so this may count a store
  of constant data.
- A call without a body counts as a read, unless it is a BLAS or LAPACK routine
  libEnzyme knows (`blas_operands`): that reads its inputs, and stores into an
  output when another operand is active.
- Moving a block to new memory is no read (`relocates_block!`): a copy of the
  block a field points to, from where it points, into memory whose pointer the
  function then stores into that field. Every value stays in the object at the
  place it was, so the copy loses no derivative; a read of the moved values reads
  the object and is recorded where it happens. This is how a Julia 1.13 vector
  grows (`resize!`, `push!`, `append!`, `copy!` to another length), and so are
  Julia 1.10's runtime calls that grow or shrink a vector at its end
  (`ARRAY_RELOCATIONS`).

Code on a path that ends in `unreachable` (a bounds error) is ignored. What any
other call without a body writes is not seen, and neither is a store through a
pointer this walk has lost (one read back from other memory). `paths` receives
where each pointer the walk met points.
"""
function storage_use(
        roots::Vector{LLVM.Value},
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::Dict{Tuple{LLVM.Function, Int}, StorageUse},
        paths::Dict{LLVM.Value, StoragePath} = Dict{LLVM.Value, StoragePath}(),
    )::StorageUse
    use = StorageUse()
    returned = nothing
    dead = guaranteed_unreachable(fn)
    todo = LLVM.Value[]
    # Copies out of the start of a block, and pointers into the object stored
    # somewhere, decided once every pointer is known.
    moves = Tuple{StoragePath, LLVM.Instruction}[]
    stored_pointers = Tuple{StoragePath, LLVM.Instruction}[]
    for root in roots
        reach!(paths, todo, root, StoragePath(Int[], 0, false))
    end
    while !isempty(todo)
        cur = pop!(todo)
        path = paths[cur]
        for u in cur.uses
            user = u.user
            if isa(user, LLVM.ConstantExpr)
                # A cast or an offset of a literal object.
                reach!(paths, todo, user, user.opcode == LLVM.Opcode.GetElementPtr ? below(path) : path)
                continue
            end
            isa(user, LLVM.Instruction) || continue
            bb = user.parent
            (bb.parent == fn && !(bb in dead)) || continue
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                    isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || isa(user, LLVM.FreezeInst)
                reach!(paths, todo, user, path)
            elseif isa(user, LLVM.GetElementPtrInst)
                user.operands[1] == cur || continue
                off = something(constant_gep_offset(user), ANY_OFFSET)
                moved = path.deep ? path : StoragePath(path.fields, add_offsets(path.offset, off), false)
                reach!(paths, todo, user, moved)
            elseif isa(user, LLVM.LoadInst) || isa(user, LLVM.ExtractValueInst)
                # An argument passed by value uses extractvalue for the same
                # field that a by-reference callee loads from its parameter.
                # Keep the byte offset so neighbouring fields remain distinct.
                at = path
                if isa(user, LLVM.ExtractValueInst) && !path.deep
                    off, _ = read_plan_aggregate_offset(
                        fn.parent.datalayout, cur.value_type, read_plan_extract_indices(user),
                    )
                    at = StoragePath(path.fields, add_offsets(path.offset, off), false)
                end
                ty = user.value_type
                if isa(ty, LLVM.PointerType)
                    loaded = at.deep ? at : StoragePath(vcat(at.fields, at.offset), 0, false)
                    reach!(paths, todo, user, loaded)
                elseif read_plan_is_aggregate(ty) && holds_pointer(ty)
                    reach!(paths, todo, user, at)
                end
                if holds_float(ty)
                    record_access!(use.reads, at, user)
                    record_access!(use.loads, at, user)
                end
            elseif isa(user, LLVM.StoreInst)
                stored = user.operands[1]
                if stored == cur
                    # Julia passes a by-value argument on by reference by
                    # spilling its fields to the corresponding stack offsets.
                    # One use can read the field directly while another reads
                    # the spill through a callee's parameter.
                    if isa(cur, LLVM.ExtractValueInst) && isa(cur.value_type, LLVM.PointerType) &&
                            !path.deep && !isempty(path.fields)
                        slot, off = constant_field_pointer(user.operands[2])
                        if is_stack_slot(slot) && off == last(path.fields)
                            reach!(paths, todo, slot, StoragePath(path.fields[1:(end - 1)], 0, false))
                            continue
                        end
                    end
                    # Decided once every pointer is known (`stored_back`).
                    push!(stored_pointers, (path, user))
                elseif holds_float(stored.value_type) &&
                        (gutils === nothing || !is_constant_value(gutils, stored))
                    record_access!(use.stores, path, user)
                end
            elseif isa(user, LLVM.RetInst)
                returned = returned === nothing ? path : merge_paths(returned, path)
            elseif isa(user, LLVM.ICmpInst)
                # Comparing the pointer reads nothing.
            elseif isa(user, LLVM.PtrToIntInst)
                # An address that only gives a byte offset or a comparison (Julia
                # 1.12's bounds check of a `MemoryRef`) reads nothing.
                never_pointer_again(user, Set{LLVM.Value}()) || record_access!(use.reads, below(path), user)
            elseif isa(user, LLVM.CallInst)
                call_storage_use!(use, moves, paths, todo, user, cur, path, gutils, summaries)
            else
                record_access!(use.reads, below(path), user)
            end
        end
    end
    relocating = Set{LLVM.Instruction}()
    for (at, move) in moves
        relocates_block!(relocating, move, at, paths, dead) && continue
        record_access!(use.reads, below(at), move)
        record_access!(use.loads, whole_block(at), move)
    end
    for (at, store) in stored_pointers
        (store in relocating || stored_back(store, at, paths)) && continue
        record_access!(use.reads, below(at), store)
    end
    return StorageUse(use.stores, use.reads, use.loads, returned)
end

# Whether `store` puts a pointer that points to `at` back into the field it was
# loaded from. Loading that field again gives the pointer at the same place, so the
# walk does not lose it.
function stored_back(store::LLVM.Instruction, at::StoragePath, paths::Dict{LLVM.Value, StoragePath})::Bool
    (at.deep || at.offset != 0 || isempty(at.fields)) && return false
    into = get(paths, store.operands[2], nothing)
    into === nothing && return false
    return same_path(into, StoragePath(at.fields[1:(end - 1)], last(at.fields), false))
end

# Julia 1.10's runtime calls that grow or shrink a vector at its end, or move it to
# memory of another size. They move the elements to the new memory at the same
# index and read them for nothing else.
const ARRAY_RELOCATIONS = (
    "jl_array_grow_end", "ijl_array_grow_end", "jl_array_del_end", "ijl_array_del_end",
    "jl_array_sizehint", "ijl_array_sizehint",
)

# `val` and the casts of the value it is a cast of.
function cast_equivalents(@nospecialize(val::LLVM.Value))::Vector{LLVM.Value}
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    found = LLVM.Value[val]
    i = 1
    while i <= length(found)
        for u in found[i].uses
            user = u.user
            if (isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)) && !(user in found)
                push!(found, user)
            end
        end
        i += 1
    end
    return found
end

# Whether every use of `val`, an address, only compares it or computes an offset.
function only_compared(@nospecialize(val::LLVM.Value), dead::Set{LLVM.BasicBlock})::Bool
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        if isa(user, LLVM.ICmpInst)
            continue
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}()) || return false
        elseif isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            user.operands[1] == val || return false
            only_compared(user, dead) || return false
        else
            return false
        end
    end
    return true
end

"""
    relocates_block!(relocating, move, at, paths, dead)::Bool

Whether `move`, a `memcpy` or `memmove` out of the object starting at `at`, moves
the block a field of the object points to: `at` is where that field points (offset
0 in the block it loads), and the function stores the copy's destination into the
same field. The destination is used for nothing else but comparisons, so the moved
values are reached only through the field, at the place they had. A Julia 1.13
vector grows this way (`_growend_internal!`): its data pointer is loaded from the
vector, the elements are copied to the new memory, and the pointer to the new memory
is stored where the old one was. Julia 1.11 and 1.12 do this in a closure that
receives the vector and its data pointer in separate arguments; a summary follows one
argument, so there the copy still counts as a read. The stores of the destination
are added to `relocating`: the pointer they store is the moved block, not one the
walk loses.
"""
function relocates_block!(
        relocating::Set{LLVM.Instruction},
        move::LLVM.Instruction,
        at::StoragePath,
        paths::Dict{LLVM.Value, StoragePath},
        dead::Set{LLVM.BasicBlock},
    )::Bool
    (at.deep || at.offset != 0 || isempty(at.fields) || last(at.fields) == ANY_OFFSET) && return false
    field = StoragePath(at.fields[1:(end - 1)], last(at.fields), false)
    stores = LLVM.Instruction[]
    for dest in cast_equivalents(move.operands[1])
        for u in dest.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            (user.parent in dead || user == move) && continue
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                # Itself one of the destination's casts.
                continue
            elseif isa(user, LLVM.StoreInst) && user.operands[1] == dest
                into = get(paths, user.operands[2], nothing)
                (into !== nothing && same_path(into, field)) || return false
                push!(stores, user)
            elseif isa(user, LLVM.ICmpInst)
                continue
            elseif isa(user, LLVM.PtrToIntInst)
                never_pointer_again(user, Set{LLVM.Value}()) || return false
            elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == dest
                only_compared(user, dead) || return false
            else
                return false
            end
        end
    end
    isempty(stores) && return false
    union!(relocating, stores)
    return true
end

# Record that `val` points to `path`, and walk it (again) if that is news.
function reach!(
        paths::Dict{LLVM.Value, StoragePath}, todo::Vector{LLVM.Value},
        @nospecialize(val::LLVM.Value), path::StoragePath,
    )::Nothing
    known = get(paths, val, nothing)
    if known !== nothing
        path = merge_paths(known, path)
        same_path(known, path) && return nothing
    end
    paths[val] = path
    push!(todo, val)
    return nothing
end

# What the call `user` does with the object through its operand `cur`, which
# points to `path` (see `storage_use`).
function call_storage_use!(
        use::StorageUse,
        moves::Vector{Tuple{StoragePath, LLVM.Instruction}},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        user::LLVM.CallInst,
        @nospecialize(cur::LLVM.Value),
        path::StoragePath,
        gutils::Union{Nothing, GradientUtils},
        summaries::Dict{Tuple{LLVM.Function, Int}, StorageUse},
    )::Nothing
    nm = called_function_name(user)
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        if user.operands[1] == cur &&
                (gutils === nothing || !is_constant_value(gutils, user.operands[2]))
            record_access!(use.stores, whole_block(path), user)
        end
        if user.operands[2] == cur
            if user.operands[1] != cur && !path.deep && path.offset == 0 && !isempty(path.fields)
                # Possibly the move of the block to new memory (`relocates_block!`).
                push!(moves, (path, user))
            else
                record_access!(use.reads, below(path), user)
                record_access!(use.loads, whole_block(path), user)
            end
        end
        return nothing
    end
    # A `memset` stores constant bytes, which carry no derivative.
    (startswith(nm, "llvm.memset.") || is_storage_neutral_call(nm)) && return nothing
    # Julia 1.10 grows a vector at its end in the runtime: it moves the elements, and
    # a read of them afterwards reads the vector.
    if nm in ARRAY_RELOCATIONS && !isempty(user.arguments) && first(user.arguments) == cur
        return nothing
    end
    if nm == "julia.gc_loaded" || nm == "julia.pointer_from_objref"
        reach!(paths, todo, user, path)
        return nothing
    end
    called = user.called_operand
    positions = Int[]
    for (i, op) in enumerate(user.arguments)
        op == cur && push!(positions, i)
    end
    if isempty(positions)
        # Kept alive in a GC root bundle only, unless it is what is called.
        called == cur && record_access!(use.reads, below(path), user)
        return nothing
    end
    active = gutils === nothing || has_other_active_operand(gutils, user, positions)
    if !(isa(called, LLVM.Function) && !isempty(called.blocks) && last(positions) <= length(called.parameters))
        blas = isa(called, LLVM.Function) ? blas_operands(user, called, positions) : nothing
        if blas === nothing
            # Code without a body may read what the pointer reaches.
            record_access!(use.reads, below(path), user)
            return nothing
        end
        # A BLAS routine reads its inputs. It computes an output from its other
        # operands and reads the output only before writing it (`beta * y`), so that
        # read never sees what the call stores.
        if blas.reads
            record_access!(use.reads, whole_block(path), user)
            record_access!(use.loads, whole_block(path), user)
        end
        blas.writes && active && record_access!(use.stores, whole_block(path), user)
        return nothing
    end
    for i in positions
        inner = parameter_storage_use(called, i, summaries)
        if active
            for (rel, _) in inner.stores
                record_access!(use.stores, extend_path(path, rel), user)
            end
        end
        for (rel, _) in inner.reads
            record_access!(use.reads, extend_path(path, rel), user)
        end
        for (rel, _) in inner.loads
            record_access!(use.loads, extend_path(path, rel), user)
        end
        if inner.returned !== nothing && isa(user.value_type, LLVM.PointerType)
            reach!(paths, todo, user, extend_path(path, inner.returned))
        end
    end
    return nothing
end

"""
    parameter_storage_use(fn, position, summaries)::StorageUse

What `fn` does with the object its parameter number `position` points to
(`storage_use` without activity), computed once per parameter.
"""
function parameter_storage_use(
        fn::LLVM.Function,
        position::Int,
        summaries::Dict{Tuple{LLVM.Function, Int}, StorageUse},
    )::StorageUse
    key = (fn, position)
    found = get(summaries, key, nothing)
    found === nothing || return found
    # A recursive call met during this walk adds nothing the walk does not find.
    summaries[key] = StorageUse()
    use = storage_use(LLVM.Value[fn.parameters[position]], fn, nothing, summaries)
    summaries[key] = use
    return use
end

"""
    same_place_loads(ld::LLVM.LoadInst)::Vector{LLVM.Value}

`ld` and the other loads in its function that read the same place: the same base
pointer at the same constant offset, as the same type. A field read twice gives
the same object both times unless something is stored there in between.
"""
function same_place_loads(ld::LLVM.LoadInst)::Vector{LLVM.Value}
    loads = LLVM.Value[ld]
    fn = ld.parent.parent
    base, offset = get_base_and_offset(ld.operands[1]; inst = ld)
    todo = LLVM.Value[base]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        for u in cur.uses
            user = u.user
            if isa(user, LLVM.ConstantExpr)
                push!(todo, user)
                continue
            end
            (isa(user, LLVM.Instruction) && user.parent.parent == fn) || continue
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, user)
            elseif isa(user, LLVM.GetElementPtrInst)
                user.operands[1] == cur && push!(todo, user)
            elseif isa(user, LLVM.LoadInst) && user != ld && user.value_type == ld.value_type
                other, at = get_base_and_offset(user.operands[1]; inst = user)
                other == base && at == offset && push!(loads, user)
            end
        end
    end
    return loads
end

"""
    storage_roots(cur::LLVM.Value)::Vector{LLVM.Value}

The values that may point to the object the tracked pointer `cur` points to: `cur`
without its casts, what a phi or select it is merges, and for a load every load of
the same place.
"""
function storage_roots(@nospecialize(cur::LLVM.Value))::Vector{LLVM.Value}
    roots = LLVM.Value[]
    todo = LLVM.Value[cur]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        v = pop!(todo)
        while is_object_cast(v)
            v = v.operands[1]
        end
        v in seen && continue
        push!(seen, v)
        if isa(v, LLVM.PHIInst)
            push!(roots, v)
            for (incoming, _) in v.incoming
                push!(todo, incoming)
            end
        elseif isa(v, LLVM.SelectInst)
            push!(roots, v)
            push!(todo, v.operands[2], v.operands[3])
        elseif isa(v, LLVM.LoadInst)
            append!(roots, same_place_loads(v))
        else
            push!(roots, v)
        end
    end
    return roots
end

# How many functions up the chain of callers a read of the stored values is looked for.
const MAX_CALLER_DEPTH = 4

"""
    caller_read(fn, position, stores, summaries, seen, depth)

A load, in a function that calls `fn` or in what that function calls, of a place
that `stores` write: `stores` are relative to the object that parameter number
`position` of `fn` points to. Only reads that are certain count (`StorageUse`'s
`loads`): a caller that hands the object to code without a body need not read
what was stored. A caller that passes its own parameter on is followed to its
callers, `MAX_CALLER_DEPTH` functions up. Returns such a store and such a read,
or `nothing`.
"""
function caller_read(
        fn::LLVM.Function,
        position::Int,
        stores::Vector{Tuple{StoragePath, LLVM.Instruction}},
        summaries::Dict{Tuple{LLVM.Function, Int}, StorageUse},
        seen::Set{LLVM.Argument},
        depth::Int,
    )::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}
    # libEnzyme differentiates a preprocess_ copy. The direct calls are
    # normally uses of its original, possibly through a constant cast.
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, fn.parent)
    for call in calls
        operands = call.arguments
        position <= length(operands) || continue
        caller = call.parent.parent
        # The object the caller passes, and where in it the parameter points.
        operand, offset = get_base_and_offset(operands[position]; inst = call)
        passed = stores
        if offset != 0
            inside = StoragePath(Int[], offset, false)
            passed = Tuple{StoragePath, LLVM.Instruction}[
                (extend_path(inside, written), store) for (written, store) in stores
            ]
        end
        use = storage_use(storage_roots(operand), caller, nothing, summaries)
        for (written, store) in passed, (read_at, read) in use.loads
            may_overlap(written, read_at) && return (store, read)
        end
        (isa(operand, LLVM.Argument) && depth < MAX_CALLER_DEPTH && !(operand in seen)) || continue
        push!(seen, operand)
        at = findfirst(==(operand), collect(caller.parameters))
        at === nothing && continue
        found = caller_read(caller, at, passed, summaries, seen, depth + 1)
        found === nothing || return found
    end
    return nothing
end

"""
    constant_storage_misuse(gutils, cur, fn)::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}

Whether `fn`, the function `gutils` differentiates, uses the constant object
`cur` points to as temporary storage for differentiated values: it may store
floating-point data that depends on a differentiated input into the object, and
read that place or hand it to code that may. Returns such a store and such a
read, or `nothing`. A zero-filled copy is no valid shadow of such an object.

When that finds stores only and the object is reached from one of the parameters
of `fn`, the read may go another way from that parameter: `fn` hands it to a
function that fetches the object again, or a function that calls `fn` does
(`caller_read`). There only a read that is certain counts.
"""
function constant_storage_misuse(
        gutils::GradientUtils,
        @nospecialize(cur::LLVM.Value),
        fn::LLVM.Function,
    )::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}
    summaries = Dict{Tuple{LLVM.Function, Int}, StorageUse}()
    roots = storage_roots(cur)
    use = storage_use(roots, fn, gutils, summaries)
    for (written, store) in use.stores, (read_at, read) in use.reads
        may_overlap(written, read_at) && return (store, read)
    end
    isempty(use.stores) && return nothing
    arg = constant_data_argument(cur)
    arg === nothing && return nothing
    position = findfirst(==(arg), collect(fn.parameters))
    position === nothing && return nothing
    # Where the object is, seen from the parameter it is reached from.
    paths = Dict{LLVM.Value, StoragePath}()
    held = storage_use(LLVM.Value[arg], fn, nothing, summaries, paths)
    place = nothing
    for root in roots
        found = get(paths, root, nothing)
        found === nothing && continue
        place = place === nothing ? found : merge_paths(place, found)
    end
    place === nothing && return nothing
    stores = Tuple{StoragePath, LLVM.Instruction}[
        (extend_path(place, written), store) for (written, store) in use.stores
    ]
    for (written, store) in stores, (read_at, read) in held.loads
        may_overlap(written, read_at) && return (store, read)
    end
    seen = Set{LLVM.Argument}((arg,))
    return caller_read(fn, position, stores, summaries, seen, 1)
end

# Forward can reload a field from the stack copy of a by-value argument
# where Reverse uses the original extractvalue. Follow the reload back to
# its source only if all writes of the pointer agree on the source.
function storage_load_source(ld::LLVM.LoadInst)::Union{Nothing, LLVM.Value}
    ptr = ld.operands[1]
    slot, off = constant_field_pointer(ptr)
    is_stack_slot(slot) || return ptr
    loads = Tuple{LLVM.LoadInst, Int}[]
    writes = Tuple{Int, Int, Union{Nothing, Bool, LLVM.Value}}[]
    fn = ld.parent.parent
    slot_field_accesses!(loads, writes, slot, 0, fn.parent.datalayout; dead = guaranteed_unreachable(fn)) || return nothing
    source = nothing
    for (at, len, val) in writes
        at < off + sizeof(Int) && off < at + len || continue
        val === false && continue
        (at == off && len == sizeof(Int) && val isa LLVM.Value) || return nothing
        (source === nothing || source == val) || return nothing
        source = val
    end
    return source
end

"""
    constant_data_argument(cur::LLVM.Value)::Union{Nothing, LLVM.Argument}

The argument that the constant data `cur` was read from, following the walk of
`constant_argument_data` (the first value a phi or select merges), or `nothing`
for a literal object or a global.
"""
function constant_data_argument(@nospecialize(cur::LLVM.Value))::Union{Nothing, LLVM.Argument}
    seen = Set{LLVM.Value}()
    while !(cur in seen)
        push!(seen, cur)
        if isa(cur, LLVM.Argument)
            return cur
        elseif isa(cur, LLVM.LoadInst)
            cur = storage_load_source(cur)
            cur === nothing && return nothing
        elseif isa(cur, LLVM.BitCastInst) || isa(cur, LLVM.AddrSpaceCastInst) || isa(cur, LLVM.FreezeInst) ||
                isa(cur, LLVM.ExtractValueInst) || isa(cur, LLVM.GetElementPtrInst)
            cur = cur.operands[1]
        elseif isa(cur, LLVM.PHIInst)
            isempty(cur.incoming) && return nothing
            cur = first(cur.incoming)[1]
        elseif isa(cur, LLVM.SelectInst) || called_function_name(cur) == "julia.gc_loaded" ||
                called_function_name(cur) in ("jl_reshape_array", "ijl_reshape_array")
            cur = cur.operands[2]
        else
            return nothing
        end
    end
    return nothing
end

"""
    describe_constant_argument(arg::LLVM.Argument)::String

How an error names the argument `arg` of a compiled Julia method: its name in the
method's source where that is known, and its Julia type.
"""
function describe_constant_argument(arg::LLVM.Argument)::String
    fn = parent_scope(arg)::LLVM.Function
    idx = findfirst(==(arg), collect(fn.parameters))
    idx === nothing && return "a constant argument"
    typ, _ = enzyme_extract_parm_type(fn, idx, false)
    typ === nothing && return "a constant argument"
    # Each parameter that carries a Julia type is one argument that is no ghost.
    nth = 0
    for i in 1:idx
        enzyme_extract_parm_type(fn, i, false)[1] === nothing || (nth += 1)
    end
    mi, _ = enzyme_custom_extract_mi(fn, false)
    name = nothing
    if mi !== nothing && isa(mi.def, Method)
        names = Base.method_argnames(mi.def)
        sig = mi.specTypes.parameters
        if length(names) == length(sig)
            counted = 0
            for (argname, T) in zip(names, sig)
                (isghostty(T) || Core.Compiler.isconstType(T)) && continue
                counted += 1
                if counted == nth
                    name = argname
                    break
                end
            end
        end
    end
    if name === nothing || name === Symbol("")
        return "a constant argument of type `" * string(typ) * "`"
    elseif name === Symbol("#self#")
        return "the function itself, of type `" * string(typ) * "`"
    end
    return "the constant argument `" * string(name) * "::" * string(typ) * "`"
end

# The first line of the error for constant data used as temporary storage, by which
# `showerror` tells it from a mixed activity that runtime activity could resolve.
const CONSTANT_STORAGE_HEADLINE =
    "Constant data is used as temporary storage for differentiated values."

"""
    constant_storage_message(cur, store, read, bt)::String

The message of the `EnzymeRuntimeActivityError` raised for the constant object
`cur`, into which `store` stores a value that depends on a differentiated input
and which `read` reads.
"""
function constant_storage_message(
        @nospecialize(cur::LLVM.Value),
        store::LLVM.Instruction,
        read::LLVM.Instruction,
        @nospecialize(bt),
    )::String
    io = IOBuffer()
    println(io, CONSTANT_STORAGE_HEADLINE)
    println(io)
    arg = constant_data_argument(cur)
    holder = arg === nothing ? "a global or literal object" : describe_constant_argument(arg)
    reader = read.parent.parent == store.parent.parent ? "a read in this function" :
        "a read in a caller"
    println(
        io, "This function may write values that depend on a differentiated input to ",
        holder, ". The same storage may supply ", reader,
        ". Separate zero shadows can lose the derivative of the stored values.",
    )
    println(io)
    println(
        io, "Pass the object holding the buffer as `Duplicated(x, make_zero(x))` instead of ",
        "`Const(x)`, or allocate the buffer inside the differentiated call. ",
        "Runtime activity can still give an incorrect derivative here.",
    )
    println(io, "See https://enzyme.mit.edu/julia/stable/faq/#Activity-of-temporary-storage")
    println(io)
    println(io, " LLVM view of the constant data: " * string(cur))
    println(io, " A store into it:                " * string(store))
    println(io, " A read of it:                   " * string(read))
    if bt !== nothing
        Base.show_backtrace(io, bt)
    end
    return String(take!(io))
end
