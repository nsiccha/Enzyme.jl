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

A copy of an array of arrays has a block of its own that refers to the same inner arrays.
Such a copy of the object, or of a block of it, gets the path of what it copies, with `copy`
saying which copy it is (`copy_tag`) and `own` how many `fields` lead to its own block: only
what lies below that block belongs to the object. The shadow of a copy refers to zero-filled
arrays of its own (`zero_copied_references!`, `src/rules/llvmrules.jl`), so the derivative
of a value stored through one copy is only lost if it is read some other way. `copy` is 0
for the object itself and `ANY_COPY` for one of several copies.

The object itself gets such a shadow, too, where a function puts it into memory beside active
data: a zero-filled one for that memory alone. `copy` then says which memory it was reached
through (`beside_active`), and `own` is `BESIDE_ACTIVE`, as every block belongs to the object.
It is `BESIDE_IN_ROUNDS` for a header that a call returns in each round of a loop, with one
`copy` for all of them.

`own` is `IN_RESHAPED` or less, with `copy` 0, for what is reached through an array that `reshape`
or `vec` made of an array in a tuple or an object passed by value (`StorageSummaries.copies_only`).
Each such array has a shadow of its own if active data is written through it, so `own` says which
one it is (`reshaped_header`) and whether the function that made it, or got it from a call, put it
into other memory, such as a view of it (`in_view`).

`own` is `IN_ERROR`, with `copy` 0, for what the code of a custom rule reaches through an error that it caught, if that
may hold numbers beside the object (`reach_caught_errors!`).

A pointer to other memory that holds such a pointer has the path of the latter, and `via` has
the offset where that memory holds it. With more offsets there is more memory on the way: an
object in an object, or the elements of an array.
"""
struct StoragePath
    fields::Vector{Int}
    offset::Int
    deep::Bool
    copy::Int
    own::Int
    via::Vector{Int}
end

# `own` of a pointer into an object that was reached through memory beside active data.
const BESIDE_ACTIVE = -1
const BESIDE_IN_ROUNDS = -2
const IN_RESHAPED = -3
# The same as `BESIDE_ACTIVE`, for a pointer that goes through no shadow (`copy` 0).
const IN_ERROR = BESIDE_ACTIVE

# The `via` of a pointer into the object. Never changed.
const NO_MEMORY = Int[]

# With more memory than this on the way, a pointer into the object is not followed. That is enough for three lists in
# one another. From Julia 1.11 on, the way to an element of an array may lead through its memory.
const MAX_MEMORY_DEPTH = VERSION < v"1.11-" ? 6 : 9

StoragePath(fields::Vector{Int}, offset::Int, deep::Bool, copy::Int, own::Int) =
    StoragePath(fields, offset, deep, copy, own, NO_MEMORY)
StoragePath(fields::Vector{Int}, offset::Int, deep::Bool) = StoragePath(fields, offset, deep, 0, 0)

# `path`, reached through the memory that `via` says.
with_via(path::StoragePath, via::Vector{Int})::StoragePath =
    path.via == via ? path : StoragePath(path.fields, path.offset, path.deep, path.copy, path.own, via)

# `path`, reached through copy `copy`.
with_copy(path::StoragePath, copy::Int)::StoragePath =
    StoragePath(path.fields, path.offset, path.deep, copy, path.own, path.via)

# Another place reached through the same copy as `path`.
StoragePath(path::StoragePath, fields::Vector{Int}, offset::Int, deep::Bool) =
    StoragePath(fields, offset, deep, path.copy, path.own)

# Not known which copy, so none is the same.
const ANY_COPY = -1

same_path(a::StoragePath, b::StoragePath)::Bool =
    a.deep == b.deep && a.offset == b.offset && a.fields == b.fields && a.copy == b.copy && a.own == b.own &&
    a.via == b.via

# Whether `path` points into the block a copy has of its own.
in_own_block(path::StoragePath)::Bool = path.copy != 0 && !path.deep && length(path.fields) <= path.own

# Whether `path` goes through a caught error that may hold numbers, too.
in_error(path::StoragePath)::Bool = path.copy == 0 && path.own == IN_ERROR

# Whether `path` goes through an array that `reshape` made.
in_reshaped(path::StoragePath)::Bool = path.copy == 0 && path.own <= IN_RESHAPED

# The `own` of a path through array `header`, or through one of several if that is 0.
reshaped_own(header::Int, viewed::Bool)::Int = IN_RESHAPED - 2 * header - viewed

# The number of the array that `path` goes through (`copy_tag`), or 0 if that is not known.
reshaped_header(path::StoragePath)::Int = (IN_RESHAPED - path.own) ÷ 2

# Whether that array was reached through other memory.
in_view(path::StoragePath)::Bool = isodd(IN_RESHAPED - path.own)

# `path` with another `own`.
with_own(path::StoragePath, own::Int)::StoragePath =
    path.own == own ? path : StoragePath(path.fields, path.offset, path.deep, path.copy, own, path.via)

# `path`, a place in the object itself, reached through array `header`, which `reshape` makes. If it
# makes that of another such array, both have one shadow.
through_reshaped(path::StoragePath, header::Int)::StoragePath =
    in_reshaped(path) || in_error(path) ? path : with_own(path, reshaped_own(max(header, 0), false))

# `path`, reached through other memory that holds such an array.
through_view(path::StoragePath)::StoragePath =
    in_reshaped(path) ? with_own(path, reshaped_own(reshaped_header(path), true)) : path

# The `own` of a path that may be `a` or `b`, both through such arrays.
function merge_reshaped(a::StoragePath, b::StoragePath)::Int
    header = reshaped_header(a)
    return reshaped_own(header == reshaped_header(b) ? header : 0, in_view(a) && in_view(b))
end

# Whether what is written at `written` without a copy is kept for a read at `read_at`, as both go
# through one array that `reshape` made. With `several` calls of the function, each makes its own.
# A view uses its parent's shadow. Two different known parents have different shadows,
# even if the arrays refer to the same memory. Where the parent is unknown, the write
# through a view may be a fresh fill on every call.
function kept_in_reshaped(written::StoragePath, read_at::StoragePath, several::Bool = false)::Bool
    in_reshaped(written) && in_reshaped(read_at) || return false
    a, b = reshaped_header(written), reshaped_header(read_at)
    in_view(written) && return a == 0 || b == 0 || a == b
    return !several && a != 0 && a == b
end

# Paths are part of the keys of `StorageSummaries`.
Base.:(==)(a::StoragePath, b::StoragePath) = same_path(a, b)
Base.hash(p::StoragePath, h::UInt) =
    hash(p.fields, hash(p.offset, hash(p.deep, hash(p.copy, hash(p.own, hash(p.via, hash(:StoragePath, h)))))))

# Where a pointer to the object itself points.
object_path()::StoragePath = StoragePath(Int[], 0, false)
# The same, reached through a caught error.
error_path()::StoragePath = StoragePath(Int[], 0, false, 0, IN_ERROR)

offsets_overlap(a::Int, b::Int)::Bool = a == b || a == ANY_OFFSET || b == ANY_OFFSET
add_offsets(a::Int, b::Int)::Int = (a == ANY_OFFSET || b == ANY_OFFSET) ? ANY_OFFSET : a + b
# How far the byte `at` of some memory is behind its byte `from`, which is known.
offset_from(at::Int, from::Int)::Int = at == ANY_OFFSET ? ANY_OFFSET : at - from

# Whether the blocks `fields` leads to start with the blocks `prefix` leads to.
function starts_with(fields::Vector{Int}, prefix::Vector{Int})::Bool
    length(prefix) <= length(fields) || return false
    for i in eachindex(prefix)
        offsets_overlap(fields[i], prefix[i]) || return false
    end
    return true
end

# Whether a read at `read_at` may touch bytes that were written at `written` through a different
# shadow. Two rounds of a loop have different ones, too. That counts for what is written through
# the header that a round gets, but not for what is written through a view of it (`leave_round`).
may_overlap(written::StoragePath, read_at::StoragePath)::Bool =
    !(written.copy > 0 && written.copy == read_at.copy && written.own != BESIDE_IN_ROUNDS) &&
    same_place(written, read_at)

# Whether an access at `a` and one at `b` may touch the same bytes.
function same_place(a::StoragePath, b::StoragePath)::Bool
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
    copy = a.copy == b.copy ? a.copy : ANY_COPY
    own = in_reshaped(a) && in_reshaped(b) ? merge_reshaped(a, b) :
        in_reshaped(a) == in_reshaped(b) ? min(a.own, b.own) : max(a.own, b.own)
    if !a.deep && !b.deep && length(a.fields) == length(b.fields)
        fields = Int[a.fields[i] == b.fields[i] ? a.fields[i] : ANY_OFFSET for i in eachindex(a.fields)]
        return StoragePath(fields, a.offset == b.offset ? a.offset : ANY_OFFSET, false, copy, own)
    end
    n = 0
    while n < min(length(a.fields), length(b.fields)) && a.fields[n + 1] == b.fields[n + 1]
        n += 1
    end
    return StoragePath(a.fields[1:n], ANY_OFFSET, true, copy, own)
end

# `fields` followed by `offset`. Not `vcat`: SparseArrays' method for these arguments reaches
# generic array code, which other packages' methods of `similar` discard together with its callers.
function add_field(fields::Vector{Int}, offset::Int)::Vector{Int}
    longer = copy(fields)
    push!(longer, offset)
    return longer
end

# The path `rel`, which is relative to the block and offset `base` points to, in the same
# copy unless it names another.
extend_path(base::StoragePath, rel::StoragePath)::StoragePath = with_via(extend_object_path(base, rel), rel.via)
function extend_object_path(base::StoragePath, rel::StoragePath)::StoragePath
    same = rel.copy == 0 || (rel.copy > 0 && rel.copy == base.copy)
    copy = same ? base.copy : rel.copy
    base.deep && !same && return StoragePath(base.fields, base.offset, true, ANY_COPY, 0)
    own = if in_reshaped(rel) && base.copy == 0
        # An array made of another such array has the shadow of that one.
        in_reshaped(base) ? reshaped_own(reshaped_header(base), in_view(base) || in_view(rel)) : rel.own
    elseif in_error(rel) && base.copy == 0
        # The callee caught the error.
        IN_ERROR
    else
        same ? base.own : length(base.fields) + rel.own
    end
    base.deep && return with_own(base, own)
    if isempty(rel.fields)
        rel.deep && return StoragePath(base.fields, ANY_OFFSET, true, copy, own)
        return StoragePath(base.fields, add_offsets(base.offset, rel.offset), false, copy, own)
    end
    fields = add_field(base.fields, add_offsets(base.offset, rel.fields[1]))
    append!(fields, @view(rel.fields[2:end]))
    return StoragePath(fields, rel.offset, rel.deep, copy, own)
end

# The block a pointer at `path` points into and every block reached from it.
below(path::StoragePath)::StoragePath = StoragePath(path, path.fields, ANY_OFFSET, true)

# The address loaded from a pointer field.
loaded_pointer(at::StoragePath)::StoragePath = at.deep ? at : StoragePath(at, add_field(at.fields, at.offset), 0, false)

# Everything reached through the pointer stored at byte `off` of `at`.
function through_pointer(at::StoragePath, off::Int = 0)::StoragePath
    return at.deep ? at : StoragePath(at, add_field(at.fields, add_offsets(at.offset, off)), ANY_OFFSET, true)
end

"""
    StorageAccesses(per_block, latest)

Places in an object that a function accesses, each with an instruction that does so: one
for each place or, with `per_block`, one for each place and basic block, the first in the
block or the last (`latest`). For stores without a copy, `repeats` keeps later stores in the
block: a check may be about the second (`all_accesses`). For a view of a reshape, it also
keeps earlier reads: a fill may come between two reads (`note_refilled_view!`).
"""
struct StorageAccesses <: AbstractVector{Tuple{StoragePath, LLVM.Instruction}}
    found::Vector{Tuple{StoragePath, LLVM.Instruction}}
    repeats::Vector{Tuple{StoragePath, LLVM.Instruction}}
    known_repeats::Set{Tuple{StoragePath, LLVM.Instruction}}
    per_block::Bool
    latest::Bool
end
StorageAccesses(per_block::Bool, latest::Bool) = StorageAccesses(
    Tuple{StoragePath, LLVM.Instruction}[], Tuple{StoragePath, LLVM.Instruction}[],
    Set{Tuple{StoragePath, LLVM.Instruction}}(), per_block, latest,
)
Base.size(accesses::StorageAccesses) = size(accesses.found)
Base.getindex(accesses::StorageAccesses, i::Int) = accesses.found[i]
all_accesses(accesses::StorageAccesses)::Vector{Tuple{StoragePath, LLVM.Instruction}} =
    vcat(accesses.found, accesses.repeats)

"""
    StorageUse

What a function does with one object: `stores` are the places it stores
floating-point data to, `reads` those it reads or hands to code that may read
them, each with one instruction that does so. `loads` are the reads that are
certain: a load of floating-point data, a copy out of the object, and an operand
that a routine without a body is declared to only read. `returned` is where a
pointer it returns points, if it returns one into the object. `outputs` are the
pointers into the object that a callee stores into memory one of its parameters
points to, for its caller to follow (`hold_pointer!`): the parameter's position, the
byte offset there, where the pointer points and the instruction that stores it.
`returned_held` are the ones in memory it returns a pointer to, such as an array that
shares the elements, each with its byte offset there and where it points.

The last two are for `StorageSummaries.direct`. `lost` are the `reads` through a pointer the
walk loses, which may happen at any later time. `misused` has a store and a read that may
see what it stored, if there are any (`find_misuse!`).

`placed` are the pointers and blocks that a summary finds stored into the object which lead to
parameters of the function: where they go, the instruction, these parameters, and whether the function or one it
calls reads that afterwards. The caller knows whether one of them is active (`add_placed!`).

The next three are for `StorageSummaries.copies_only`. `writers` are the stores that can only go
into the object itself, not into another one or a copy (`add_writers!`): each with 0, with
`THROUGH_VIEW` for a call that gets a view of an array that `reshape` made, or with
the position of the parameter through which the body it calls stores, and whether what it
stores into, or that parameter, is the root itself and not a block reached from it. A call that gets the
object's pointers in a stack slot has that position and `IN_SLOT`, and one that may also store into something
else through one of its operands has `UNCHECKED`, or `RETURNED_BUFFER` if that operand can be checked
by comparing the array, or the parent of a view, that it is. If nothing further down checks all that a call stores through
such a slot, it has `UNCHECKED_BELOW`, and `unchecked` has the places of these stores for each such parameter,
also if there are none. `late` are
the stores that a read may see without a copy, each with whether the read is outside the call, and
whether it may see what the store writes through a view of an array that `reshape` made (`in_view`).
`late_at` has the places where such a store leaves what is read.
`late_within` are stores in the callee of a call that only this function can tell are such ones: the
call, the position of the parameter they go through, the store there and the place, relative to that parameter,
and the same about a view.
`moved` has the calls that move numbers within a block of the object, each from where to where, and
whether the callee reads what it moved: that
reads what a store left if what it moves is read later (`add_moved_reads!`). `reread_moves` are the moves
of the function whose numbers it reads, which it leaves to the caller.

`handed` are what calls store that get no active operand but the shadow of the object behind
some memory (the numbers of its copies): they hand on what was stored there before, if they read
it (`add_handed!`). `handed_reads` is what these calls read. With `StorageSummaries.direct`, they
are what calls store that get no active operand but the object itself, and `fed_back` tells from
where to where numbers move that only go back into the same block (`only_fed_back`): a call that
moves numbers within the object hands them on, too. The last entry of `handed` are the places
whose numbers moved to where the call stores (`moved_into`). `reread` are the places that
the function or one it calls moves a number to and reads afterwards, and `called_reread` has them
for each call. `dispatched` has, for each dynamic call that `StorageSummaries.dispatched` looks for, its
operands that lead to the object, numbered like `readonly_operands`: each with the place in what the operand
points to where the pointer into the object is, and with where that leads. For a call of a function with a
body that makes such a call, it has the same about the arguments.
"""
struct StorageUse
    stores::StorageAccesses
    reads::StorageAccesses
    loads::StorageAccesses
    returned::Union{Nothing, StoragePath}
    outputs::Vector{Tuple{Int, Int, StoragePath, LLVM.Instruction}}
    returned_held::Vector{Tuple{Int, StoragePath}}
    lost::StorageAccesses
    misused::Vector{Tuple{LLVM.Instruction, LLVM.Instruction}}
    writers::Vector{Tuple{LLVM.Instruction, Int, Bool}}
    unchecked::Dict{Tuple{LLVM.Instruction, Int}, Vector{StoragePath}}
    late::Dict{LLVM.Instruction, Tuple{Bool, Bool}}
    late_at::Dict{LLVM.Instruction, Vector{StoragePath}}
    late_within::Vector{Tuple{LLVM.CallInst, Int, LLVM.Instruction, StoragePath, Bool}}
    handed::Vector{Tuple{LLVM.CallInst, Vector{Int}, StoragePath, Vector{StoragePath}}}
    handed_reads::Dict{LLVM.CallInst, Vector{StoragePath}}
    fed_back::Vector{Tuple{StoragePath, StoragePath}}
    reread::Vector{StoragePath}
    called_reread::Vector{Tuple{LLVM.CallInst, StoragePath}}
    moved::Vector{Tuple{LLVM.CallInst, StoragePath, StoragePath, Bool}}
    reread_moves::Vector{Tuple{StoragePath, StoragePath}}
    placed::Vector{Tuple{StoragePath, LLVM.Instruction, Vector{Int}, Bool}}
    dispatched::Dict{LLVM.CallInst, Vector{Tuple{Int, StoragePath, StoragePath}}}
end

StorageUse(direct::Bool = false) = StorageUse(
    StorageAccesses(direct, false), StorageAccesses(direct, true), StorageAccesses(direct, true),
    nothing, Tuple{Int, Int, StoragePath, LLVM.Instruction}[], Tuple{Int, StoragePath}[],
    StorageAccesses(false, false), Tuple{LLVM.Instruction, LLVM.Instruction}[],
    Tuple{LLVM.Instruction, Int, Bool}[], Dict{Tuple{LLVM.Instruction, Int}, Vector{StoragePath}}(),
    Dict{LLVM.Instruction, Tuple{Bool, Bool}}(), Dict{LLVM.Instruction, Vector{StoragePath}}(), Tuple{LLVM.CallInst, Int, LLVM.Instruction, StoragePath, Bool}[],
    Tuple{LLVM.CallInst, Vector{Int}, StoragePath, Vector{StoragePath}}[],
    Dict{LLVM.CallInst, Vector{StoragePath}}(), Tuple{StoragePath, StoragePath}[],
    StoragePath[], Tuple{LLVM.CallInst, StoragePath}[], Tuple{LLVM.CallInst, StoragePath, StoragePath, Bool}[],
    Tuple{StoragePath, StoragePath}[],
    Tuple{StoragePath, LLVM.Instruction, Vector{Int}, Bool}[],
    Dict{LLVM.CallInst, Vector{Tuple{Int, StoragePath, StoragePath}}}(),
)

# What a walk does with a call of a function with a custom rule (`StorageSummaries`): the same as
# with any other call, nothing at all, only follow the pointers that it returns or puts into
# memory, or all but that. The rule gets the object without a shadow, so a number that the function
# itself reads there or leaves there loses its derivative, as where `\` solves with it. Only the
# last kind of walk sees that; the others look for what is lost beside the rule or through its result.
const RULES_FOLLOWED = 0
const RULES_SKIPPED = 1
const RULE_RESULTS = 2
const RULE_BODIES = 3
# In the body of a function with a custom rule, for a walk with `RULE_RESULTS` or `RULE_BODIES`, or one with
# `RULES_FOLLOWED` that looks at more than copies. The derivative is not made from that body, so an object that it makes
# holds the array whatever else is in there (`follows_holder`).
const IN_RULE = 4

# A callee and what it gets of an object: parameters that point to it, and ones that point to memory
# which holds such a pointer.
const StorageUseKey =
    Tuple{LLVM.Function, Vector{Tuple{Int, StoragePath}}, Vector{Tuple{Int, Int, StoragePath}}}

# What callees do with an object (`StorageSummaries`).
const KnownStorageUses = Dict{StorageUseKey, StorageUse}

"""
    OpenSummaries

The callees that are being summarized (`callee_storage_use`), one called by the other. One that
is called again before its summary is done counts as doing nothing there, which holds for itself, as
its summary has the rest, but not for the callees between the two calls. `place` has the place of
each open summary, and `rests_on` the first place whose missing summary each of them met.
`provisional` are the summaries that are done and rest on an open one, with its place.
"""
struct OpenSummaries
    place::Dict{StorageUseKey, Int}
    rests_on::Vector{Int}
    provisional::Dict{StorageUseKey, Int}
end
OpenSummaries() = OpenSummaries(Dict{StorageUseKey, Int}(), Int[], Dict{StorageUseKey, Int}())

# Whether the summary that is being made met one that is not done.
rests_on_open(open::OpenSummaries)::Bool = !isempty(open.rests_on) && open.rests_on[end] < length(open.rests_on)

# Where the values of a function come from (`comes_from_active`): `active` are values known to
# come from active data, and `constant` those looked at without finding any, in that `order`.
# While a question is open, the answer for the latter may rest on a value that is still looked
# at. The other fields are for the walks of memory that the function makes: `filled` says
# whether active data may go into an object that a callee makes (`leads_to_active`). `walked` has the
# pointers into the objects for which such a question is open: data that comes from one of them, or
# goes there, is looked at in its own walk (`in_walked`). `met_walked` says that an answer rests on
# that, so that it does not hold for another object. `leading` has the parameters that the result of a
# callee may lead to (`leading_operands`), and `catches` whether the program may go on after an error, once
# that is known (`goes_on_after_error`).
struct ActiveOrigins
    active::Set{LLVM.Value}
    constant::Set{LLVM.Value}
    order::Vector{LLVM.Value}
    known::KnownStorageUses
    open::OpenSummaries
    recursive::Set{LLVM.Function}
    copies::Dict{Tuple{LLVM.Value, Int}, Int}
    filled::Dict{LLVM.Value, Bool}
    walked::Vector{Dict{LLVM.Value, StoragePath}}
    met_walked::Base.RefValue{Bool}
    leading::Dict{LLVM.Function, Vector{Int}}
    catches::Base.RefValue{Union{Nothing, Bool}}
end
ActiveOrigins() = ActiveOrigins(
    Set{LLVM.Value}(), Set{LLVM.Value}(), LLVM.Value[], KnownStorageUses(), OpenSummaries(), Set{LLVM.Function}(),
    Dict{Tuple{LLVM.Value, Int}, Int}(), Dict{LLVM.Value, Bool}(), Dict{LLVM.Value, StoragePath}[], Ref(false),
    Dict{LLVM.Function, Vector{Int}}(), Ref{Union{Nothing, Bool}}(nothing),
)

# Whether `ptr` points into an object that is walked already to see where numbers come from.
function in_walked(origins::Union{Nothing, ActiveOrigins}, @nospecialize(ptr::LLVM.Value))::Bool
    origins === nothing && return false
    for paths in origins.walked
        haskey(paths, ptr) || continue
        origins.met_walked[] = true
        return true
    end
    return false
end

# Two walks look for what the function of a custom rule writes into an array that the rule gets as constant. The first one
# sees neither what goes through a call that Julia resolves at run time nor what goes through an error that the function
# catches. If there may be any, the second one sees both (`has_second_pass`). If the array has a shadow beside active
# data, the second walk follows that (`headers`), as the rule gets it: nothing is lost that is read from the shadow that
# it was written to. A walk that is the only one sees what goes through such an error.
const ONLY_PASS = 0
const FIRST_PASS = 1
const SECOND_PASS = 2

"""
    RuleDispatches

What a walk finds for `resolve_rule_dispatches!`: the `calls` in the functions of custom rules that Julia resolves at run time.
`held` are the types of the walked object and of its parts which an error may hold that the program catches, and `operands` has
those that an operand of a call may have for that reason. The operand may also be something else around the object, such as a
tuple with it. The code may not know the type, as the field of a `BoundsError` can be anything.
"""
struct RuleDispatches
    calls::Vector{LLVM.CallInst}
    held::Vector{Type}
    operands::Dict{Tuple{LLVM.CallInst, Int}, Vector{Type}}
end
RuleDispatches() = RuleDispatches(LLVM.CallInst[], Type[], Dict{Tuple{LLVM.CallInst, Int}, Vector{Type}}())

"""
    StorageSummaries

What callees do with the object (`callee_storage_use`), by callee, the parameters
that point into the object with where each points, and the parameters that point to
memory holding pointers into the object, with the byte offset and place of each.

`direct` says that the walk is for an object that has no shadow because the differentiated
function gets it as a `Const` argument (`check_constant_storage!`). It then follows the
object into memory that holds nothing active (`follows_holder`). Memory that does hold something
active has a shadow, in which the object gets a zero-filled copy: the walk that knows what is
active follows it there as such a copy (`has_shadow_beside`), any other leaves it out. Such an
object loses a derivative only if a read may see what a store left (`find_misuse!`), so this
walk also keeps the order of the accesses. `open` are the summaries not done yet, and `recursive` the
functions met again while they were summarized, and `copies` numbers the copies (`copy_tag`).
With `copies_only`, only what goes through a copy of a block of the object is `misused`, and
the other stores that a read may see are `late`. A custom rule decides which shadow a function
returns for a constant argument, so numbers written there may be read back through it. `rules`
says what a walk does with a call of such a function (`has_own_shadows`): `RULES_FOLLOWED`,
`RULES_SKIPPED`, `RULE_RESULTS` or `RULE_BODIES`. A walk that met one says so in `met_rule`; then
other walks look for the `late` stores (`add_rule_stores!`). `bodies` are the summaries for what such
a function does with `RULE_BODIES`: no derivative is made of its body, so every call there counts.

`headers` says to follow the object also into other headers around its memory, as `vec` and
`reshape` make them: the array the runtime returns on Julia 1.10, and an object that holds
nothing else (`follows_holder`). `direct` walks do. Any other walk with `headers` also follows
it into an object that holds active data (`beside_active`). One that meets such a header or
object and does not follow it notes that in `met_header`, and counts it as a read. `one_slot` are
the calls into a body in the walked function itself that get the object through one pointer
in memory and no other way, so that whatever they do with it goes through one shadow.
`refilled` maps each header that a call fills before reading its view to the header in the callee.
`constant_slots` keeps the answers of `brings_only_object` for the pointers known at the time,
and `rounds` which instructions LLVM repeated when it unrolled a loop (`loop_rounds`).

`origins` keeps where values come from (`comes_from_active`). `direct` walks have it, and so
does the walk that looks for what is put into memory the function makes (`filled_from_active`).

`choices` says to follow memory that holds pointers into the object also where a branch or a loop
chooses between it and other memory, and where a tuple or an object passed by value is copied to
the stack. A store of such a pointer into an object with other names then counts as a read
(`has_other_names`).

With `dispatched`, the only stores are the dynamic calls that get the object and may get an active
number: what the method does with them is not known here (`hand_to_dispatch!`). `StorageUse.late_at` then
has the places that are read, not those where the store leaves something.

`rule_dispatches` gets the calls in the functions of custom rules that Julia resolves at run time and that may write to
the object, or return a part of it (`resolve_rule_dispatches!`). `pass` says whether the walk sees what these functions
write through such calls and through errors that they catch (`FIRST_PASS`). `readers` keeps what `caught_readers` finds.
"""
struct StorageSummaries
    known::KnownStorageUses
    open::OpenSummaries
    direct::Bool
    recursive::Set{LLVM.Function}
    copies::Dict{Tuple{LLVM.Value, Int}, Int}
    refilled::Dict{Int, Int}
    copies_only::Bool
    rules::Int
    met_rule::Base.RefValue{Bool}
    headers::Bool
    met_header::Base.RefValue{Bool}
    one_slot::Set{LLVM.Instruction}
    constant_slots::Dict{LLVM.Value, Tuple{Int, Bool}}
    rounds::Dict{LLVM.Function, Dict{LLVM.Instruction, LLVM.Instruction}}
    origins::Union{Nothing, ActiveOrigins}
    choices::Bool
    bodies::Union{Nothing, StorageSummaries}
    dispatched::Bool
    rule_dispatches::Union{Nothing, RuleDispatches}
    pass::Int
    readers::Dict{LLVM.API.LLVMModuleRef, Set{LLVM.Function}}
end
StorageSummaries(
    direct::Bool = false; copies_only::Bool = false, rules::Int = RULES_FOLLOWED, headers::Bool = direct,
    copies::Dict{Tuple{LLVM.Value, Int}, Int} = Dict{Tuple{LLVM.Value, Int}, Int}(), choices::Bool = false,
    dispatched::Bool = false, rule_dispatches::Union{Nothing, RuleDispatches} = nothing, pass::Int = ONLY_PASS,
) = StorageSummaries(
    KnownStorageUses(), OpenSummaries(), direct, Set{LLVM.Function}(), copies, Dict{Int, Int}(),
    copies_only, rules, Ref(false), headers, Ref(false), Set{LLVM.Instruction}(), Dict{LLVM.Value, Tuple{Int, Bool}}(),
    Dict{LLVM.Function, Dict{LLVM.Instruction, LLVM.Instruction}}(), direct ? ActiveOrigins() : nothing, choices,
    rules == RULE_BODIES || rules == RULE_RESULTS || (rules == RULES_FOLLOWED && direct && !copies_only) ?
        StorageSummaries(direct; copies_only, headers, copies, choices, rules = IN_RULE, rule_dispatches, pass) : nothing,
    dispatched, rule_dispatches, pass, Dict{LLVM.API.LLVMModuleRef, Set{LLVM.Function}}(),
)

# The summaries for a walk of memory that the function makes (`filled_from_active`). They share
# what such walks found in callees.
origin_summaries(summaries::StorageSummaries, origins::ActiveOrigins)::StorageSummaries = StorageSummaries(
    origins.known, origins.open, false, origins.recursive, origins.copies, Dict{Int, Int}(), false, RULES_FOLLOWED, Ref(false), true, Ref(false),
    Set{LLVM.Instruction}(), Dict{LLVM.Value, Tuple{Int, Bool}}(), summaries.rounds, origins, false, nothing, false, nothing, summaries.pass,
    summaries.readers,
)

# Whether a read at `read_at` may miss what was stored at `written` (`StorageSummaries`).
may_miss(summaries::StorageSummaries, written::StoragePath, read_at::StoragePath)::Bool =
    may_overlap(written, read_at) && (!summaries.copies_only || written.copy != 0 || read_at.copy != 0)

# Whether `inst` may run more than once in one call of its function.
function in_loop(inst::LLVM.Instruction)::Bool
    seen = Set{LLVM.BasicBlock}()
    todo = LLVM.BasicBlock[inst.parent]
    while !isempty(todo)
        for bb in pop!(todo).terminator.successors
            bb == inst.parent && return true
            bb in seen && continue
            push!(seen, bb)
            push!(todo, bb)
        end
    end
    return false
end

# The metadata that tells which instructions are the same one of different rounds of a loop.
const LOOP_ROUND = "enzymejl_loop_round"

"""
    mark_loop_rounds!(fn::LLVM.Function)::Bool

Give each call and each store of a pointer in a loop of `fn` a metadata node of its own. When
LLVM unrolls the loop, the copies of an instruction share the node (`loop_rounds`). Without it,
the storage check could not tell the rounds of an unrolled loop from separate statements. The node
of a call that gets the same places in each round has an operand (`same_places`).
"""
function mark_loop_rounds!(fn::LLVM.Function)::Bool
    changed = false
    isempty(fn.blocks) && return false
    @dispose tree = LLVM.DomTree(fn) begin
        for latch in fn.blocks, header in latch.terminator.successors
            LLVM.dominates(tree, header, latch) || continue
            for bb in natural_loop(header, latch), inst in bb.instructions
                isa(inst, LLVM.CallInst) || (isa(inst, LLVM.StoreInst) && holds_pointer(inst.operands[1].value_type)) || continue
                # A copy that an inner loop left has the node already.
                haskey(inst.metadata, LOOP_ROUND) && continue
                fixed = isa(inst, LLVM.CallInst) && !gets_varying_place(inst)
                said = fixed ? LLVM.Metadata[LLVM.MDString("same places")] : LLVM.Metadata[]
                inst.metadata[LOOP_ROUND] = LLVM.MDNode(said; distinct = true)
                changed = true
            end
        end
    end
    return changed
end

MarkLoopRoundsPass() = FunctionPass("enzyme_mark_loop_rounds", mark_loop_rounds!)

# How many values `gets_varying_place` looks at.
const MAX_PLACE_STEPS = 256

# Whether an address or an integer that `call` gets may be another one in the next round of a loop,
# as the range of `view(v, k:(k + 1))` is. Memory that the function makes counts with what it puts
# there, and any other but the header of an array of numbers counts as varying.
function gets_varying_place(call::LLVM.CallInst)::Bool
    seen = Set{LLVM.Value}((call,))
    todo = collect(LLVM.Value, call.arguments)
    while !isempty(todo)
        val = pop!(todo)
        (val in seen || is_float_data(val.value_type)) && continue
        # Nearly every call in a loop is asked about.
        length(seen) < MAX_PLACE_STEPS || return true
        push!(seen, val)
        if isa(val, LLVM.GlobalVariable)
            LLVM.API.LLVMIsGlobalConstant(val) == 0 && return true
        elseif isa(val, LLVM.Constant)
            isa(val, LLVM.ConstantExpr) && append!(todo, val.operands)
        elseif isa(val, LLVM.Argument)
            isa(val.value_type, LLVM.PointerType) && !points_to_numbers(val) && return true
        elseif isa(val, LLVM.AllocaInst) || is_fresh_object(val)
            add_memory_contents!(todo, val, seen) || return true
        elseif isa(val, LLVM.CallInst)
            # A function that computes an integer may use a counter or random numbers.
            nm = called_function_name(val)
            (holds_pointer(val.value_type) || startswith(nm, "llvm.") || startswith(nm, "julia.")) || return true
            append!(todo, val.arguments)
        elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.FPToSIInst) || isa(val, LLVM.FPToUIInst) ||
                !isa(val, LLVM.Instruction) || isa(val, LLVM.AtomicRMWInst) || isa(val, LLVM.AtomicCmpXchgInst)
            return true
        else
            append!(todo, val.operands)
        end
    end
    return false
end

# Whether `param` is an array of numbers.
function points_to_numbers(param::LLVM.Argument)::Bool
    fn = param.parent
    ty, _ = enzyme_extract_parm_type(fn, findfirst(==(param), collect(fn.parameters))::Int, false)
    return ty isa Type && ty <: Array{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}
end

# Add to `todo` what the function puts into the memory `made`. Returns whether all of that is known.
function add_memory_contents!(todo::Vector{LLVM.Value}, made::LLVM.Instruction, seen::Set{LLVM.Value})::Bool
    pointers = LLVM.Value[made]
    met = Set{LLVM.Value}(pointers)
    while !isempty(pointers)
        ptr = pop!(pointers)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                user in met && continue
                push!(met, user)
                push!(pointers, user)
                isa(user, LLVM.GetElementPtrInst) && append!(todo, collect(LLVM.Value, user.operands)[2:end])
            elseif isa(user, LLVM.StoreInst)
                push!(todo, user.operands[1])
            elseif isa(user, LLVM.CallInst)
                user in seen && continue
                nm = called_function_name(user)
                (is_storage_neutral_call(nm) || startswith(nm, "llvm.memset.")) && continue
                called = user.called_operand
                isa(called, LLVM.Function) || return false
                if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
                    user.operands[1] in met && push!(todo, user.operands[2])
                    continue
                end
                for (i, op) in enumerate(user.arguments)
                    op in met || continue
                    (i <= length(called.parameters) && is_readonly_parameter(user, called, i)) || return false
                end
            elseif !(isa(user, LLVM.LoadInst) || isa(user, LLVM.ICmpInst))
                return false
            end
        end
    end
    return true
end

# Whether `inst`, which accesses the object at `path`, touches the same places of it in each round
# of a loop.
function same_places(inst::LLVM.Instruction, path::StoragePath)::Bool
    isa(inst, LLVM.CallInst) || return known_place(path)
    return haskey(inst.metadata, LOOP_ROUND) && !isempty(collect(LLVM.operands(inst.metadata[LOOP_ROUND]::LLVM.MDNode)))
end

# The instructions of `fn` that LLVM repeated when it unrolled a loop, each with the first of its
# copies. Inlining a function twice repeats its instructions as well, but gives each copy a
# position of its own in the source.
function loop_rounds(fn::LLVM.Function)::Dict{LLVM.Instruction, LLVM.Instruction}
    first_of = Dict{Tuple{LLVM.API.LLVMMetadataRef, LLVM.API.LLVMMetadataRef}, LLVM.Instruction}()
    rounds = Dict{LLVM.Instruction, LLVM.Instruction}()
    for bb in fn.blocks, inst in bb.instructions
        (isa(inst, LLVM.CallInst) || isa(inst, LLVM.StoreInst)) && haskey(inst.metadata, LOOP_ROUND) || continue
        at = inst.debug_location
        at === nothing && continue
        original = get!(first_of, (inst.metadata[LOOP_ROUND].ref, at.ref), inst)
        original == inst && continue
        rounds[original] = original
        rounds[inst] = original
    end
    return rounds
end

function loop_rounds(summaries::StorageSummaries, fn::LLVM.Function)::Dict{LLVM.Instruction, LLVM.Instruction}
    known = get(summaries.rounds, fn, nothing)
    known === nothing || return known
    return summaries.rounds[fn] = loop_rounds(fn)
end

# Whether `inst` runs, or has a copy that runs, in more than one round of a loop.
in_rounds(summaries::StorageSummaries, inst::LLVM.Instruction)::Bool =
    in_loop(inst) || haskey(loop_rounds(summaries, inst.parent.parent), inst)

# `inst`, or the instruction that stands for it and its copies in the other rounds of a loop.
first_round(summaries::StorageSummaries, inst::LLVM.Instruction)::LLVM.Instruction =
    get(loop_rounds(summaries, inst.parent.parent), inst, inst)

# The number of the copy that `inst` makes or, if `inst` calls a function that makes copy
# `inner`, of that copy as the caller sees it. In a loop, `inst` makes several, unless `rounds`
# is false: then they count as one, also if LLVM unrolled the loop.
function copy_tag(summaries::StorageSummaries, inst::LLVM.Instruction, inner::Int = 0; rounds::Bool = true)::Int
    (inner == ANY_COPY || rounds && in_loop(inst)) && return ANY_COPY
    rounds || (inst = first_round(summaries, inst))
    return get!(summaries.copies, (inst, inner), length(summaries.copies) + 1)
end

# Whether `inst` makes copy `copy`, so that nothing it receives holds that copy yet.
function makes_copy(summaries::StorageSummaries, inst::LLVM.Instruction, copy::Int)::Bool
    copy > 0 || return false
    original = shares_rounds(summaries) ? first_round(summaries, inst) : inst
    for ((maker, _), tag) in summaries.copies
        tag == copy && (maker == inst || maker == original) && return true
    end
    return false
end

# Give `store`, which puts the object into memory at a place where `known` says it already is,
# the number of the stores that put it there, if at most one of all these runs. LLVM makes two
# such stores of one: on Julia 1.10 `[a, b]` stores `a` in a branch for each way to find the
# owner of the elements.
function share_store_tag!(summaries::StorageSummaries, store::LLVM.StoreInst, known::StoragePath)::Nothing
    (known.copy > 0 && !haskey(summaries.copies, (store, 0)) && !(shares_rounds(summaries) ? in_rounds(summaries, store) : in_loop(store))) || return nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for ((maker, _), tag) in summaries.copies
        tag == known.copy || continue
        (isa(maker, LLVM.StoreInst) && maker.parent.parent == store.parent.parent) || return nothing
        maker.operands[1] == store.operands[1] || return nothing
        (may_follow(store, maker, after) || may_follow(maker, store, after)) && return nothing
    end
    summaries.copies[(store, 0)] = known.copy
    return nothing
end

# What says that the copy, or the array made by `reshape`, that `path` goes through is the caller's
# (`path_in_caller`).
passed_number(path::StoragePath)::Int =
    in_reshaped(path) ? reshaped_own(reshaped_header(path), false) : path.copy

# `path`, found in the function that `call` calls, as the caller sees it. The copies in
# `passed` are the caller's own.
function path_in_caller(
        summaries::StorageSummaries, call::LLVM.CallInst, path::StoragePath, passed::Vector{Int},
    )::StoragePath
    if in_reshaped(path)
        header = reshaped_header(path)
        (header == 0 || passed_number(path) in passed) && return path
        return with_own(path, reshaped_own(max(copy_tag(summaries, call, header), 0), in_view(path)))
    end
    (path.copy == 0 || path.copy in passed) && return path
    copy = copy_tag(summaries, call, path.copy; rounds = path.own != BESIDE_ACTIVE || !shares_rounds(summaries))
    return StoragePath(path.fields, path.offset, path.deep, copy, path.own, path.via)
end

# `path`, a block of the object, in the copy of that block which `inst` makes.
function copied_block(summaries::StorageSummaries, inst::LLVM.Instruction, path::StoragePath)::StoragePath
    copy = copy_tag(summaries, inst)
    # A function that calls itself with its copy makes another one of the same number.
    copy == path.copy && (copy = ANY_COPY)
    return StoragePath(path.fields, path.offset, path.deep, copy, path.deep ? 0 : length(path.fields))
end

# `path`, a place in the object itself, as reached through the memory beside active data that
# `inst` puts it into, or that the call `inst` returns.
function beside_active(summaries::StorageSummaries, inst::LLVM.Instruction, path::StoragePath)::StoragePath
    shared = shares_rounds(summaries)
    # With a `via`, the call returns a view of a header.
    header = isa(inst, LLVM.CallInst) && isempty(path.via)
    own = shared && header && in_rounds(summaries, inst) ? BESIDE_IN_ROUNDS : BESIDE_ACTIVE
    return StoragePath(path.fields, path.offset, path.deep, copy_tag(summaries, inst; rounds = !shared), own, path.via)
end

# `path` as reached through a view of the header that a round of a loop gets. Most loops write
# and read a view of their own in each round, as in
# `for k in 1:n; v = view(vec(a), k:(k + 1)); fill!(v, x); s += sum(v); end`, which loses nothing.
# So the views of all rounds count as one (`shares_rounds`). What one round leaves for a later one,
# to be read through a view or header made there, is found where each round goes to the same places
# (`add_left_rounds!`), and is lost without an error elsewhere.
leave_round(path::StoragePath)::StoragePath = path.own == BESIDE_IN_ROUNDS ?
    StoragePath(path.fields, path.offset, path.deep, path.copy, BESIDE_ACTIVE, path.via) : path

# Whether the shadows that an object without a shadow gets beside active data in the rounds of a
# loop (`has_shadow_beside`) have one number.
shares_rounds(summaries::StorageSummaries)::Bool = summaries.direct && !summaries.copies_only

# The block of memory a pointer at `path` points into, at any offset.
whole_block(path::StoragePath)::StoragePath = StoragePath(path, path.fields, ANY_OFFSET, path.deep)

# With more places than this, any other is recorded as anywhere in the field of the object that
# leads to it.
const MAX_STORAGE_PLACES = 32

function record_access!(accesses::StorageAccesses, path::StoragePath, inst::LLVM.Instruction)::Nothing
    in_own_block(path) && return nothing
    found = accesses.found
    length(found) >= MAX_STORAGE_PLACES && (path = in_same_field(path))
    for (i, (known, other)) in enumerate(found)
        same_path(known, path) || continue
        accesses.per_block || return nothing
        other.parent == inst.parent || continue
        other == inst && return nothing
        if comes_before(other, inst) == accesses.latest
            found[i] = (path, inst)
            inst = other
        end
        path.copy != 0 && return nothing
        accesses.latest && !(in_reshaped(path) && in_view(path)) && return nothing
        if !((path, inst) in accesses.known_repeats)
            push!(accesses.known_repeats, (path, inst))
            push!(accesses.repeats, (path, inst))
        end
        return nothing
    end
    push!(found, (path, inst))
    return nothing
end

# A value with more numbers than this counts as anywhere in its block of memory.
const MAX_NUMBER_PARTS = 16

# The places of the numbers that `inst` loads or stores at `path`, in a value of type `ty`. A value of several parts can go
# at once, as one integer if it is small, such as a `ComplexF32`. Other code may use one of the parts, at a place of its own.
function part_places(path::StoragePath, inst::LLVM.Instruction, @nospecialize(ty::LLVM.LLVMType))::Vector{StoragePath}
    (path.deep || path.offset == ANY_OFFSET || isa(ty, LLVM.FloatingPointType)) && return StoragePath[path]
    offsets = number_offsets(inst, ty)
    length(offsets) > MAX_NUMBER_PARTS && return StoragePath[whole_block(path)]
    places = StoragePath[]
    for at in offsets
        push!(places, StoragePath(path, path.fields, path.offset + at, false))
    end
    return places
end

# How far the numbers in a value of type `ty` that `inst` loads or stores are behind its first byte.
function number_offsets(inst::LLVM.Instruction, @nospecialize(ty::LLVM.LLVMType))::Vector{Int}
    dl = inst.parent.parent.parent.datalayout
    offsets = Int[]
    add_number_offsets!(offsets, dl, ty, 0)
    stop = Int(LLVM.storage_size(dl, ty))
    parts = isa(inst, LLVM.LoadInst) ? loaded_parts(inst) : listed_parts(inst)
    for (i, (name, at)) in enumerate(parts)
        startswith(name, "Float@") || continue
        # There may be several numbers in a part.
        next = i < length(parts) ? min(parts[i + 1][2], stop) : stop
        append!(offsets, at:float_bytes(name):(next - 1))
    end
    # Nothing says where they are.
    isempty(offsets) && append!(offsets, 0:sizeof(Float16):(stop - 1))
    return sort!(unique!(offsets))
end

function add_number_offsets!(offsets::Vector{Int}, dl::LLVM.DataLayout, @nospecialize(ty::LLVM.LLVMType), at::Int)::Nothing
    if isa(ty, LLVM.StructType)
        for (i, member) in enumerate(ty.elements)
            add_number_offsets!(offsets, dl, member, at + Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i - 1)))
        end
    elseif isa(ty, LLVM.ArrayType) || isa(ty, LLVM.VectorType)
        member = ty.element_type
        for i in 0:(Int(ty.length) - 1)
            length(offsets) > MAX_NUMBER_PARTS && break
            add_number_offsets!(offsets, dl, member, at + i * Int(LLVM.abi_size(dl, member)))
        end
    elseif isa(ty, LLVM.FloatingPointType)
        push!(offsets, at)
    end
    return nothing
end

# From where to where the numbers go that `load` reads at `from` and `store` puts at `to`, perhaps after a computation.
function moved_places(
        load::LLVM.LoadInst, from::StoragePath, store::LLVM.StoreInst, to::StoragePath,
    )::Vector{Tuple{StoragePath, StoragePath}}
    sources = part_places(from, load, load.value_type)
    targets = part_places(to, store, store.operands[1].value_type)
    same = store.operands[1] == load && length(sources) == length(targets)
    moves = Tuple{StoragePath, StoragePath}[]
    for (i, source) in enumerate(sources), (j, target) in enumerate(targets)
        same && i != j || push!(moves, (source, target))
    end
    return moves
end

# Any place in the field of the object that `path` goes through, or in the object's own block,
# reached through the same copy as `path`.
in_same_field(path::StoragePath)::StoragePath =
    StoragePath(path.fields[1:min(1, end)], ANY_OFFSET, path.deep || !isempty(path.fields), path.copy, path.own)

# Record that `inst` gives a pointer to `path` to code the walk does not follow.
function record_lost!(use::StorageUse, path::StoragePath, inst::LLVM.Instruction)::Nothing
    record_access!(use.reads, path, inst)
    # One instruction is kept for each place. A conversion to an address may be harmless
    # (`address_uses!`), so any other comes before it.
    if !isa(inst, LLVM.PtrToIntInst)
        for (i, (known, other)) in enumerate(use.lost.found)
            (isa(other, LLVM.PtrToIntInst) && same_path(known, path)) || continue
            use.lost.found[i] = (path, inst)
            return nothing
        end
    end
    record_access!(use.lost, path, inst)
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

# A call of this function asks for a check of a `Const` argument (`mark_constant_storage!`).
const CONSTANT_STORAGE_CHECK = "julia.enzyme.constant_storage_check"

# A call of this function asks for a check of a `Const` and a `Duplicated` argument that may be
# one array (`mark_overwritten_reads!`).
const OVERWRITTEN_READ_CHECK = "julia.enzyme.overwritten_read_check"

# Calls that note which bytes of such an array the function stores and reads (`add_range_notes!`), with their operands.
# (address, what the notes are about...): gives the address, which `start_range_notes!` puts in.
const RANGE_NOTES = "julia.enzyme.range_notes"
# (notes, writer, number of the store, pointer, first byte, end) or (notes, writer, 0, array)
const NOTE_STORED_RANGE = "julia.enzyme.note_stored_range"
# (notes, pair, writer, pointer, first byte, end) or (notes, pair, writer, array)
const NOTE_READ_RANGE = "julia.enzyme.note_read_range"
# (notes, pair, pointer, first byte, end, pointer, first byte, end): 1 if the pair shares memory and the two overlap
const RANGES_MEET = "julia.enzyme.ranges_meet"
# (notes, pairs, number of pairs)
const RAISE_LOST_READS = "julia.enzyme.raise_lost_reads"
# (notes, pair): the function may read the array at any time from now on
const NOTE_LATE_READS = "julia.enzyme.note_late_reads"
# (notes, bytes): there is nothing in the notes yet
const CLEAR_RANGE_NOTES = "julia.enzyme.clear_range_notes"
# (notes, pair, array, first address, end): where an array of the pair lies at the end of the function
const NOTE_MOVED_ARRAY = "julia.enzyme.note_moved_array"
# The operands of `RAISE_LOST_READS`: gives the address of the message, or 0
const FIND_LOST_READ = "julia.enzyme.find_lost_read"
const RANGE_NOTE_CALLS = (NOTE_STORED_RANGE, NOTE_READ_RANGE, NOTE_LATE_READS, RANGES_MEET, RAISE_LOST_READS)

# (object, object): how much of the data of the second is part of the first, a caught error (`caught_share`)
const CAUGHT_SHARE = "enzymejl_caught_share"

# Calls that take a pointer without reading or writing what it points to.
const STORAGE_NEUTRAL_CALLS = (
    "julia.write_barrier", "julia.write_barrier_binding", "julia.typeof",
    "llvm.julia.gc_preserve_begin", "llvm.julia.gc_preserve_end",
    "julia.gc_preserve_begin", "julia.gc_preserve_end",
    CONSTANT_STORAGE_CHECK, OVERWRITTEN_READ_CHECK, RANGE_NOTES, RANGE_NOTE_CALLS..., DISTANCE_FROM_START,
)

# Whether a call of the function named `nm` neither reads nor writes the memory its
# pointer operands point to.
function is_storage_neutral_call(nm::String)::Bool
    # That of an inner derivative has more after it, see `rename_inner_helpers!`.
    (nm in STORAGE_NEUTRAL_CALLS || startswith(nm, CAUGHT_SHARE)) && return true
    return startswith(nm, "llvm.lifetime.") || startswith(nm, "llvm.dbg.") ||
        startswith(nm, "llvm.assume") || startswith(nm, "llvm.invariant.") ||
        startswith(nm, "llvm.experimental.noalias.scope") ||
        startswith(nm, "llvm.enzyme.lifetime") || names_slot_mark(nm)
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
BLAS or LAPACK routine libEnzyme knows (`known_blas_routine`; `nothing` otherwise).
libEnzyme marks the pointer parameters that such a routine only reads as `readonly`,
which leaves its outputs unmarked; a declaration that marks no parameter says nothing
about any of them.
"""
function blas_operands(call::LLVM.CallInst, fn::LLVM.Function, positions::Vector{Int})::Union{Nothing, BlasOperands}
    known_blas_routine(fn) || return nothing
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

# Whether `val` may depend on a differentiated input. A summary has no activity analysis:
# there everything may but a number written in the code. A literal address may lead to
# anything.
#
# libEnzyme also calls a value constant if nothing needs its derivative. That holds for a number
# that is only stored in constant memory, but whether libEnzyme sees it depends on the order in
# which it looks at the function. For an object without a shadow such a store is what this looks
# for, so there it matters where the number comes from (`comes_from_active`). And it takes an array of
# constants for active once a call gets it (`made_of_constants`).
function may_be_active(gutils::GradientUtils, @nospecialize(val::LLVM.Value), summaries::StorageSummaries)::Bool
    origins = summaries.origins
    if origins === nothing
        return !is_constant_value(gutils, val) && !lacks_derivative(val)
    end
    looked_at = length(origins.order)
    comes_from_active(gutils, val, summaries, origins) || return false
    push!(origins.active, val)
    # What was looked at since then may lead to the same active data.
    while length(origins.order) > looked_at
        delete!(origins.constant, pop!(origins.order))
    end
    return true
end
may_be_active(::Nothing, @nospecialize(val::LLVM.Value), ::StorageSummaries)::Bool = may_be_active(nothing, val)

# The same without a walk: only what libEnzyme says, or what the number is computed from.
may_be_active(gutils::GradientUtils, @nospecialize(val::LLVM.Value))::Bool = !is_constant_value(gutils, val)
may_be_active(::Nothing, @nospecialize(val::LLVM.Value))::Bool =
    isa(val.value_type, LLVM.PointerType) || !from_constants(val, Set{LLVM.Value}())

# Whether `val` is a number without a derivative though libEnzyme takes it for active: it does so
# for the sign of an active number, depending on the order in which it looks at the function.
lacks_derivative(@nospecialize(val::LLVM.Value))::Bool =
    !holds_pointer(val.value_type) && from_constants(val, Set{LLVM.Value}())

"""
    comes_from_active(gutils, val, summaries, origins)::Bool

Whether the number `val`, or what the pointer `val` leads to, is computed from a value that
libEnzyme takes for active: through steps that compute numbers, loads, calls that get such a
value, and memory that the function makes and fills (`filled_from_active`). An argument is
what the caller says, and of anything else libEnzyme's answer stands, but for memory that only
constants are put into (`made_of_constants`).
"""
function comes_from_active(
        gutils::GradientUtils, @nospecialize(val::LLVM.Value), summaries::StorageSummaries, origins::ActiveOrigins,
    )::Bool
    todo = LLVM.Value[val]
    # Memory that the function makes. Walking it takes longest, so that comes last.
    made = LLVM.Instruction[]
    while !isempty(todo) || !isempty(made)
        if isempty(todo)
            memory = pop!(made)
            filled_from_active(gutils, memory, summaries, origins) || continue
            push!(origins.active, memory)
            return true
        end
        cur = pop!(todo)
        holds_pointer(cur.value_type) || !isa(cur, LLVM.Constant) || continue
        cur in origins.active && return true
        cur in origins.constant && continue
        push!(origins.constant, cur)
        push!(origins.order, cur)
        if !is_constant_value(gutils, cur)
            lacks_derivative(cur) || made_of_constants(gutils, cur, summaries, origins) || return true
            continue
        end
        (isa(cur, LLVM.Instruction) && !has_no_derivative(cur)) || continue
        operands = isa(cur, LLVM.CallInst) ? cur.arguments : isa(cur, LLVM.IntToPtrInst) ? addressed_by(cur) : cur.operands
        for op in operands
            # No need to walk any memory then.
            op in origins.active && return true
        end
        # An integer matters for the bits that it gives a number (`holds_float_bits`).
        from_bits = holds_bits(cur.value_type) && (isa(cur, BitStep) || isa(cur, LLVM.ExtractValueInst) || isa(cur, LLVM.InsertValueInst)) ||
            isa(cur, LLVM.BitCastInst) && is_float_data(cur.value_type)
        for op in (from_bits && isa(cur, BitStep) ? bit_operands(cur) : operands)
            (from_bits || holds_pointer(op.value_type) || holds_float(op.value_type)) && push!(todo, op)
        end
        # A call that returns the pointer it got makes no memory.
        makes = isa(cur, LLVM.AllocaInst) ||
            (isa(cur, LLVM.CallInst) && holds_pointer(cur.value_type) && pointer_into(cur) === nothing)
        makes && push!(made, cur)
    end
    return false
end

# Whether active data is put into the memory that `made`, a stack slot or an object that the
# function makes or gets from a call, holds or leads to.
function filled_from_active(
        gutils::GradientUtils, made::LLVM.Instruction, summaries::StorageSummaries, origins::ActiveOrigins,
    )::Bool
    use = storage_use(LLVM.Value[made], made.parent.parent, gutils, origin_summaries(summaries, origins))
    return !isempty(use.stores)
end

# What `made_of_constants` has met: `sources` are the values still to look at, from which numbers or
# pointers come, and `memory` the pointers into memory that the function makes whose uses are still to
# look at. `catches` says whether the program may go on after an error (`goes_on_after_error`), `copied` that what
# such memory holds goes elsewhere, and `elements_hold` that the elements of an array may be pointers.
mutable struct ConstantMemory
    const sources::Vector{LLVM.Value}
    const met::Set{LLVM.Value}
    const memory::Vector{LLVM.Value}
    const reached::Set{LLVM.Value}
    const catches::Bool
    copied::Bool
    elements_hold::Bool
end

# How many values `made_of_constants` looks at before libEnzyme's answer stands.
const MAX_CONSTANT_SOURCES = 1024

"""
    made_of_constants(gutils, val, summaries, origins)::Bool

Whether `val`, which libEnzyme takes for active, has no derivative: it only comes from memory that the
function makes, and all that is ever put there is constant. libEnzyme does not see that once a call
gets such memory, as in `copyto!(a, [3.0, 4.0])` on Julia 1.10. Each use of the memory has to be one of
those known here. With any other one, such as a call of code without a body, libEnzyme's answer stands.
"""
function made_of_constants(
        gutils::GradientUtils, @nospecialize(val::LLVM.Value), summaries::StorageSummaries, origins::ActiveOrigins,
    )::Bool
    isa(val, LLVM.Instruction) || return false
    walk = ConstantMemory(
        LLVM.Value[val], Set{LLVM.Value}((val,)), LLVM.Value[], Set{LLVM.Value}(),
        goes_on_after_error(origins, val.parent.parent.parent), false, false,
    )
    while true
        length(walk.met) + length(walk.reached) > MAX_CONSTANT_SOURCES && return false
        if !isempty(walk.sources)
            is_constant_source!(walk, pop!(walk.sources), gutils, summaries, origins) || return false
        elseif !isempty(walk.memory)
            gets_known_uses!(walk, pop!(walk.memory)) || return false
        else
            # Another pointer to what the elements refer to is not followed. A write through a caught error
            # that names the memory raises where it happens (`mark_caught_error_stores!`).
            return !(walk.copied && walk.elements_hold)
        end
    end
    return
end

# Whether a function of `mod` may go on after an error, and so read what was written before a `throw`.
function goes_on_after_error(origins::ActiveOrigins, mod::LLVM.Module)::Bool
    known = origins.catches[]
    known === nothing || return known
    return origins.catches[] = goes_on_after_error(mod)
end

function goes_on_after_error(mod::LLVM.Module)::Bool
    # Most programs have no handler at all.
    fns = mod.functions
    found = false
    for names in (EXCEPTION_HANDLER_PUSHES, EXCEPTION_HANDLER_ENTRIES), nm in names
        found |= haskey(fns, nm) && !isempty(fns[nm].uses)
    end
    found || return false
    for fn in fns
        !isempty(fn.blocks) && resumes_after_exception(fn) && return true
    end
    return false
end

# Whether `inst` is in a block that ends in a `throw`.
before_throw(inst::LLVM.Instruction)::Bool = isa(inst.parent.terminator, LLVM.UnreachableInst)

# Whether `call` is what throws: the last call of such a block. It may name its arguments in the error, but
# writes nothing.
throws_error(call::LLVM.CallInst)::Bool = before_throw(call) && LLVM.next(call) == call.parent.terminator

function add_source!(walk::ConstantMemory, @nospecialize(val::LLVM.Value))::Nothing
    val in walk.met && return nothing
    push!(walk.met, val)
    push!(walk.sources, val)
    return nothing
end

function add_memory!(walk::ConstantMemory, @nospecialize(ptr::LLVM.Value))::Nothing
    ptr in walk.reached && return nothing
    push!(walk.reached, ptr)
    push!(walk.memory, ptr)
    return nothing
end

# Whether `cur` may be constant, given that what is added to `walk` is.
function is_constant_source!(
        walk::ConstantMemory, @nospecialize(cur::LLVM.Value), gutils::GradientUtils, summaries::StorageSummaries,
        origins::ActiveOrigins,
    )::Bool
    if is_constant_value(gutils, cur)
        return isa(cur, LLVM.Constant) || !comes_from_active(gutils, cur, summaries, origins)
    end
    lacks_derivative(cur) && return true
    isa(cur, LLVM.Instruction) || return false
    has_no_derivative(cur) && return true
    if isa(cur, LLVM.LoadInst) || isa(cur, LLVM.GetElementPtrInst) || isa(cur, LLVM.BitCastInst) ||
            isa(cur, LLVM.AddrSpaceCastInst) || isa(cur, LLVM.ExtractValueInst)
        add_source!(walk, cur.operands[1])
    elseif isa(cur, LLVM.PHIInst) || isa(cur, LLVM.SelectInst)
        foreach_source!(walk, choices(cur))
    elseif isa(cur, FloatStep) || isa(cur, LLVM.InsertValueInst)
        foreach_source!(walk, cur.operands)
    elseif isa(cur, BitStep)
        foreach_source!(walk, bit_operands(cur))
    elseif isa(cur, LLVM.IntToPtrInst)
        from = addressed_by(cur)
        foreach_source!(walk, from)
        return !isempty(from)
    elseif is_stack_slot(cur) || is_made_memory(cur)
        add_memory!(walk, cur)
    elseif isa(cur, LLVM.CallInst)
        same = pointer_into(cur)
        if same !== nothing
            add_source!(walk, same)
        elseif copies_array(cur)
            add_source!(walk, cur.arguments[1])
            add_memory!(walk, cur)
        elseif is_float_intrinsic(cur) || is_known_math(cur)
            foreach_source!(walk, cur.arguments)
        else
            return false
        end
    else
        return false
    end
    return true
end

function foreach_source!(walk::ConstantMemory, vals)::Nothing
    for val in vals
        add_source!(walk, val)
    end
    return nothing
end

# Whether `call` is one of a function such as `sin`, which gives a number for its arguments and does nothing else.
is_known_math(call::LLVM.CallInst)::Bool = isa(call.called_operand, LLVM.Function) &&
    enzyme_math_name(call.called_operand) !== nothing && !holds_pointer(call.value_type)

copies_array(call::LLVM.CallInst)::Bool = public_runtime_name(called_function_name(call)) == "jl_array_copy"

# The memory that `ptr` points into, as far as no pointer has to be loaded for it.
function pointed_memory(@nospecialize(ptr::LLVM.Value))::LLVM.Value
    while true
        if isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst) || isa(ptr, LLVM.GetElementPtrInst)
            ptr = ptr.operands[1]
        else
            same = isa(ptr, LLVM.CallInst) ? pointer_into(ptr) : nothing
            same === nothing && return ptr
            ptr = same
        end
    end
    return
end

# Whether each use of `ptr`, a pointer into memory that the function makes, is known. What is put there
# is added to the sources of `walk`, and another pointer into such memory to its `memory`.
function gets_known_uses!(walk::ConstantMemory, @nospecialize(ptr::LLVM.Value))::Bool
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        (isa(user, LLVM.ICmpInst) || isa(user, LLVM.RetInst)) && continue
        if isa(user, LLVM.LoadInst)
            holds_pointer(user.value_type) && add_memory!(walk, user)
        elseif isa(user, LLVM.StoreInst)
            stored, address = user.operands
            address == ptr && add_source!(walk, stored)
            if holds_pointer(stored.value_type)
                # The pointer can be loaded again wherever that memory is known.
                holder = pointed_memory(address)
                header = is_stack_slot(holder) || is_fresh_object(holder)
                header || holder in walk.reached || return false
                add_memory!(walk, holder)
                header || (walk.elements_hold = true)
            end
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst) ||
                isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || isa(user, LLVM.InsertValueInst)
            add_memory!(walk, user)
        elseif isa(user, LLVM.ExtractValueInst)
            holds_pointer(user.value_type) && add_memory!(walk, user)
        elseif isa(user, LLVM.PtrToIntInst)
            follows_address!(walk, user) || return false
        elseif !(isa(user, LLVM.CallInst) && known_call!(walk, user, ptr))
            return false
        end
    end
    return true
end

# The same for `address`, the address of such memory as an integer.
function follows_address!(walk::ConstantMemory, address::LLVM.Instruction)::Bool
    seen = Set{LLVM.Value}((address,))
    todo = LLVM.Value[address]
    while !isempty(todo)
        for u in pop!(todo).uses
            user = u.user
            (user in seen || isa(user, LLVM.ICmpInst)) && continue
            push!(seen, user)
            # The distance between two places in such memory.
            isa(user, LLVM.SubInst) && all(address_integer, user.operands) && continue
            if isa(user, LLVM.IntToPtrInst)
                add_memory!(walk, user)
            elseif isa(user, AddressStep)
                push!(todo, user)
            else
                return false
            end
        end
    end
    return true
end

# The same for `call`, which gets `ptr`.
function known_call!(walk::ConstantMemory, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    (call.called_operand == ptr || rooted_call_operand(call, ptr) === nothing) && return false
    ptr in call.arguments || return true
    nm = called_function_name(call)
    is_storage_neutral_call(nm) && return true
    # An error such as a bounds error names the array. What comes before it is seen by nobody if no one goes on.
    throws_error(call) && return true
    !walk.catches && !startswith(nm, "llvm.") && before_throw(call) && return true
    if pointer_into(call) !== nothing
        add_memory!(walk, call)
        return true
    elseif startswith(nm, "llvm.memset.") || is_zero_fill(nm)
        return isa(call.arguments[2], LLVM.Constant)
    elseif startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        call.arguments[1] == ptr && add_source!(walk, call.arguments[2])
        if call.arguments[2] == ptr
            # The pointers in an object itself are other ones than those in the elements of an array.
            from = pointed_memory(ptr)
            (is_stack_slot(from) || is_fresh_object(from) && !has_plain_elements(from)) && return false
            walk.copied = true
        end
        return true
    elseif before_throw(call) && is_inactive_call(call)
        # Such as one for the text of the error.
        return true
    elseif copies_array(call) || only_reads(call, ptr, Set{LLVM.Argument}(), walk.catches)
        walk.copied = true
        holds_pointer(call.value_type) && !copies_array(call) && may_return(call, ptr) && add_memory!(walk, call)
        return true
    end
    # What a function fills the memory with comes from its other arguments, or from what they point to.
    called = call.called_operand
    (differentiates_body(called) && length(call.arguments) <= length(called.parameters)) || return false
    for (i, op) in enumerate(call.arguments)
        if op == ptr
            only_gets_numbers(walk, called.parameters[i], Set{LLVM.Argument}()) || return false
        elseif !(isa(op, LLVM.Constant) || haskey(called.parameter_attributes[i], :swiftself))
            add_source!(walk, op)
        end
    end
    holds_pointer(call.value_type) && add_memory!(walk, call)
    return true
end

# Whether a function only reads the memory that its parameter `param` leads to, puts numbers there and
# returns pointers into it. It may not put a pointer there or store one from there anywhere, such as in a
# global variable, or hand one to code that is not known: then others could write there, too.
function only_gets_numbers(walk::ConstantMemory, param::LLVM.Argument, seen::Set{LLVM.Argument})::Bool
    param in seen && return true
    push!(seen, param)
    pointers = Set{LLVM.Value}((param,))
    todo = LLVM.Value[param]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            (isa(user, LLVM.ICmpInst) || isa(user, LLVM.RetInst)) && continue
            if isa(user, LLVM.StoreInst)
                # Also if it is `ptr` that is stored.
                holds_pointer(user.operands[1].value_type) || continue
                holder = thrown_object(user)
                holder === nothing && return false
                holder in pointers && continue
                push!(pointers, holder)
                push!(todo, holder)
                continue
            elseif isa(user, LLVM.PtrToIntInst)
                only_computed_with(user, Set{LLVM.Value}()) || return false
            elseif isa(user, LLVM.CallInst)
                pointer_into(user) !== nothing || only_hands_numbers(walk, user, ptr, seen) || return false
            elseif !(
                    isa(user, LLVM.LoadInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                        isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) ||
                        isa(user, LLVM.InsertValueInst) || isa(user, LLVM.ExtractValueInst)
                )
                return false
            end
            (holds_pointer(user.value_type) && !(user in pointers)) || continue
            push!(pointers, user)
            push!(todo, user)
        end
    end
    return true
end

# The object that `store` fills if its block makes it and then throws an error, or `nothing`. With forced
# bounds checks, Julia 1.12 makes a `GenericMemoryRef` this way, to name in the error the place that was read.
function thrown_object(store::LLVM.StoreInst)::Union{Nothing, LLVM.CallInst}
    isa(store.parent.terminator, LLVM.UnreachableInst) || return nothing
    holder = pointed_memory(store.operands[2])
    return is_fresh_object(holder) && holder.parent == store.parent ? holder : nothing
end

# The same for `call`, which gets `ptr` in such a function.
function only_hands_numbers(
        walk::ConstantMemory, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Argument},
    )::Bool
    (call.called_operand == ptr || rooted_call_operand(call, ptr) === nothing) && return false
    ptr in call.arguments || return true
    nm = called_function_name(call)
    (is_storage_neutral_call(nm) || startswith(nm, "llvm.memset.") || is_zero_fill(nm)) && return true
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        return is_pointerfree_copy(call, enzyme_context())
    end
    before_throw(call) && (!walk.catches || throws_error(call) || is_inactive_call(call)) && return true
    only_reads(call, ptr, Set{LLVM.Argument}(), walk.catches) && return true
    called = call.called_operand
    (differentiates_body(called) && length(call.arguments) <= length(called.parameters)) || return false
    for (i, op) in enumerate(call.arguments)
        op == ptr && (only_gets_numbers(walk, called.parameters[i], seen) || return false)
    end
    return true
end

# Whether the object `made` is a `Memory` whose elements hold no pointers. From Julia 1.12 on, a small
# array gets its memory this way, and only the elements of a `Memory` are ever copied out of it.
function has_plain_elements(made::LLVM.CallInst)::Bool
    @static if VERSION >= v"1.11-"
        legal, T, _ = abs_typeof(made, enzyme_context())
        (legal && isa(T, DataType) && isconcretetype(T) && T <: GenericMemory) || return false
        E = eltype(T)
        return (isbitstype(E) || Base.isbitsunion(E)) && !has_bits_refs(E)
    else
        return false
    end
end

# The runtime calls that make an array or its memory.
const ARRAY_ALLOCATIONS = (
    "jl_alloc_array_1d", "jl_alloc_array_2d", "jl_alloc_array_3d", "jl_alloc_genericmemory",
    "jl_alloc_genericmemory_unchecked",
)

# Whether `val` is an object or an array that the function makes.
is_made_memory(@nospecialize(val::LLVM.Value))::Bool = is_fresh_object(val) ||
    isa(val, LLVM.CallInst) && public_runtime_name(called_function_name(val)) in ARRAY_ALLOCATIONS

# Whether `ptr`, a value of a callee, may lead to active data. Not if it leads to an object that
# the callee makes and puts no such data into, or to one that the code names: empty memory is
# one. Without activity, all that the callee gets counts as active.
function leads_to_active(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, summaries::StorageSummaries,
        origins::ActiveOrigins,
    )::Bool
    todo = LLVM.Value[ptr]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        root, _ = memory_root(pop!(todo), paths)
        (root in seen || isa(root, LLVM.Constant)) && continue
        push!(seen, root)
        if haskey(paths, root) || in_walked(origins, root)
            # The object that is walked has what it holds already, but not what else a choice may give.
            root = behind_steps(root)
            (isa(root, LLVM.PHIInst) || isa(root, LLVM.SelectInst)) || continue
            push!(seen, root)
        end
        if isa(root, LLVM.PHIInst)
            for (incoming, _) in root.incoming
                push!(todo, incoming)
            end
        elseif isa(root, LLVM.SelectInst)
            push!(todo, root.operands[2], root.operands[3])
        elseif isa(root, LLVM.CallInst) &&
                (is_fresh_object(root) || public_runtime_name(called_function_name(root)) in ARRAY_ALLOCATIONS)
            if !haskey(origins.filled, root)
                # Until the walk is done, an object that leads back to itself counts as filled.
                origins.filled[root] = true
                met = origins.met_walked[]
                origins.met_walked[] = false
                push!(origins.walked, paths)
                use = storage_use(LLVM.Value[root], root.parent.parent, nothing, origin_summaries(summaries, origins))
                pop!(origins.walked)
                # Code that the walk does not see may write through a lost pointer.
                filled = !isempty(use.stores) || !isempty(use.lost)
                # Kept unless it rests on that object or on a summary that is not done.
                kept = !origins.met_walked[] && !rests_on_open(origins.open)
                kept ? (origins.filled[root] = filled) : delete!(origins.filled, root)
                origins.met_walked[] |= met
                filled && return true
                continue
            end
            origins.filled[root] && return true
        else
            return true
        end
    end
    return false
end

# The pointer that `ptr` comes from in steps of casts, offsets and loads.
function behind_steps(@nospecialize(ptr::LLVM.Value))::LLVM.Value
    while true
        if isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst) || isa(ptr, LLVM.GetElementPtrInst) ||
                isa(ptr, LLVM.LoadInst)
            ptr = ptr.operands[1]
        else
            same = isa(ptr, LLVM.CallInst) ? pointer_into(ptr) : nothing
            same === nothing && return ptr
            ptr = same
        end
    end
    return
end

# Whether `ptr`, a pointer into the object, may be one into something else: it comes from one of
# several pointers, such as two arrays, of which another one does not lead to the object. Every
# pointer into the object is known.
function comes_from_other(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Bool
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[behind_steps(ptr)]
    while !isempty(todo)
        cur = pop!(todo)
        (isa(cur, LLVM.PHIInst) || isa(cur, LLVM.SelectInst)) && !(cur in seen) || continue
        push!(seen, cur)
        for chosen in choices(cur)
            isa(chosen, LLVM.Constant) && continue
            behind = behind_steps(chosen)
            if isa(behind, LLVM.PHIInst) || isa(behind, LLVM.SelectInst)
                push!(todo, behind)
            elseif !(
                    haskey(paths, chosen) || haskey(slots, constant_field_pointer(chosen)[1]) ||
                        haskey(paths, behind) || haskey(slots, behind)
                )
                return true
            end
        end
    end
    return false
end

# Whether the struct `agg` only keeps what it refers to alive during calls (`jl_roots`), besides uses in the blocks `dead`.
function only_keeps_alive(dead::Set{LLVM.BasicBlock}, agg::LLVM.InsertValueInst)::Bool
    for u in agg.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        if isa(user, LLVM.CallInst)
            (rooted_call_operand(user, agg) === true && !(agg in user.arguments)) || return false
        else
            (isa(user, LLVM.InsertValueInst) && only_keeps_alive(dead, user)) || return false
        end
    end
    return true
end

# Steps from one address, an integer, to another.
const AddressStep = Union{
    LLVM.AddInst, LLVM.SubInst, LLVM.AndInst, LLVM.OrInst, LLVM.PHIInst, LLVM.SelectInst, LLVM.FreezeInst,
}

# The pointers whose addresses `ptr` is computed from, as Julia 1.10 does for `copyto!` with an
# offset.
function addressed_by(ptr::LLVM.IntToPtrInst)::Vector{LLVM.Value}
    found = LLVM.Value[]
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[ptr.operands[1]]
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        isa(cur, LLVM.PtrToIntInst) && push!(found, cur.operands[1])
        isa(cur, AddressStep) && append!(todo, cur.operands)
    end
    return found
end

# The pointers computed from `address`, an integer.
function pointers_from_address(@nospecialize(address::LLVM.Value))::Vector{LLVM.Value}
    found = LLVM.Value[]
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[address]
    while !isempty(todo)
        for u in pop!(todo).uses
            user = u.user
            user in seen && continue
            push!(seen, user)
            isa(user, LLVM.IntToPtrInst) && push!(found, user)
            isa(user, AddressStep) && push!(todo, user)
        end
    end
    return found
end

# Intrinsics that round a number. The result has a zero derivative.
const ROUNDING_INTRINSICS = (
    "llvm.floor.", "llvm.ceil.", "llvm.trunc.", "llvm.rint.", "llvm.nearbyint.", "llvm.round.", "llvm.roundeven.",
)

# Whether the result of `inst` has no derivative, whatever it is computed from: that is said of
# it, of the function it calls or of the type of the result (`EnzymeRules.inactive`,
# `EnzymeRules.inactive_type`), or it is a rounded number, a sign or one of several constants. A
# rule can give the function that returns those a derivative.
function has_no_derivative(inst::LLVM.Instruction)::Bool
    (haskey(inst.metadata, "enzyme_inactive") || haskey(inst.metadata, "enzyme_inactive_val")) && return true
    isa(inst, LLVM.SelectInst) && return chooses_sign(inst)
    isa(inst, LLVM.CallInst) || return false
    (is_inactive_call(inst) || haskey(inst.return_attributes, "enzyme_inactive")) && return true
    fn = inst.called_operand
    isa(fn, LLVM.Function) || return false
    haskey(fn.return_attributes, "enzyme_inactive") && return true
    for prefix in ROUNDING_INTRINSICS
        startswith(fn.name, prefix) && return true
    end
    (differentiates_body(fn) && !holds_pointer(inst.value_type)) || return false
    for bb in fn.blocks
        term = bb.terminator
        isa(term, LLVM.RetInst) || continue
        from_constants(term.operands[1], Set{LLVM.Value}()) || return false
    end
    return true
end

# Whether `inst` chooses the sign of a number as Julia's `sign` does: one constant where the
# number is less than zero, another where it is greater, and the number itself where it is
# neither. LLVM writes a comparison as the set of its outcomes: 1 for equal, 2 for greater, 4 for
# less and 8 for not a number.
function chooses_sign(inst::LLVM.SelectInst)::Bool
    left = 2 | 4
    compared = LLVM.Value[]
    cur = inst
    while isa(cur, LLVM.SelectInst)
        test, chosen, other = cur.operands
        isa(test, LLVM.FCmpInst) || return false
        number, zero = test.operands
        outcomes = Int(test.predicate)
        if isa(number, LLVM.Constant)
            number, zero = zero, number
            outcomes = (outcomes & (1 | 8)) | ((outcomes & 2) << 1) | ((outcomes & 4) >> 1)
        end
        (isa(zero, LLVM.Constant) && LLVM.isnull(zero)) || return false
        if isa(chosen, LLVM.Constant)
            left &= ~outcomes
            cur = other
        elseif isa(other, LLVM.Constant)
            left &= outcomes
            cur = chosen
        else
            return false
        end
        push!(compared, number)
    end
    return left == 0 && all(==(cur), compared)
end

function is_inactive_call(call::LLVM.CallInst)::Bool
    haskey(call.function_attributes, "enzyme_inactive") && return true
    fn = call.called_operand
    return isa(fn, LLVM.Function) && haskey(fn.function_attributes, "enzyme_inactive")
end

# Whether what `call` stores through its operands at `positions` has no derivative: the function
# is inactive, or the type of what they point to is, such as that of a result it returns there.
function stores_no_derivative(call::LLVM.CallInst, positions::Vector{Int})::Bool
    is_inactive_call(call) && return true
    fn = call.called_operand
    isa(fn, LLVM.Function) || return false
    for i in positions
        i <= length(fn.parameters) || return false
        haskey(fn.parameter_attributes[i], "enzyme_inactive") ||
            haskey(call.argument_attributes[i], "enzyme_inactive") || return false
    end
    return !isempty(positions)
end

# Whether `val` is a number written in the code, the sign of a number, or computed from such numbers
# and integers.
function from_constants(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    (isa(val, LLVM.Constant) || isa(val, LLVM.SIToFPInst) || isa(val, LLVM.UIToFPInst) || val in seen) && return true
    isa(val, LLVM.SelectInst) && chooses_sign(val) && return true
    bits = holds_bits(val.value_type)
    (bits ? isa(val, BitStep) || isa(val, LLVM.BitCastInst) : isa(val, FloatStep)) || return false
    push!(seen, val)
    for op in (bits ? bit_operands(val) : val.operands)
        (bits || holds_float(op.value_type)) && (from_constants(op, seen) || return false)
    end
    return true
end

# Whether an operand of `call` other than those at `positions` may be active, so that
# what the callee computes from its other operands and stores may depend on a
# differentiated input.
function has_other_active_operand(
        gutils::Union{Nothing, GradientUtils}, call::LLVM.CallInst, positions::Vector{Int}, summaries::StorageSummaries,
    )::Bool
    # The walk of memory that the function makes only asks where numbers come from.
    summaries.origins !== nothing && !summaries.direct && stores_no_derivative(call, positions) && return false
    for (i, op) in enumerate(call.arguments)
        i in positions && continue
        may_be_active(gutils, op, summaries) && return true
    end
    return false
end

# Repeated walks of different fields of the same argument. Only cache the simple
# case where slot_uses! just follows pointer loads at known, disjoint offsets.
# Keep the use-list order within a field, since it sets the order of the worklist.
const FieldLoads = Dict{Int, Vector{LLVM.Instruction}}
const SlotLoadCache = Dict{LLVM.Value, Union{Nothing, FieldLoads}}

function index_field_loads!(
        loads::FieldLoads, @nospecialize(ptr::LLVM.Value), offset::Int, dl::LLVM.DataLayout, dead::Set{LLVM.BasicBlock},
    )::Bool
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.Instruction) || continue
        user.parent in dead && continue
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            index_field_loads!(loads, user, offset, dl, dead) || return false
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            off === nothing && return false
            index_field_loads!(loads, user, offset + off, dl, dead) || return false
        elseif isa(user, LLVM.LoadInst) || isa(user, LLVM.ExtractValueInst)
            ty = user.value_type
            isa(ty, LLVM.PointerType) || return false
            at = offset
            if isa(user, LLVM.ExtractValueInst)
                off, _ = read_plan_aggregate_offset(dl, ptr.value_type, read_plan_extract_indices(user))
                at += off
                LLVM.abi_size(dl, ty) == sizeof(Int) || return false
            else
                LLVM.storage_size(dl, ty) == sizeof(Int) || return false
            end
            iszero(rem(at, sizeof(Int))) || return false
            push!(get!(Vector{LLVM.Instruction}, loads, at), user)
        else
            return false
        end
    end
    return true
end

function follow_field_loads!(
        cache::SlotLoadCache, paths::Dict{LLVM.Value, StoragePath}, todo::Vector{LLVM.Value}, slot::LLVM.Argument,
        held::Vector{Tuple{Int, StoragePath}}, dl::LLVM.DataLayout, dead::Set{LLVM.BasicBlock},
    )::Bool
    length(held) == 1 || return false
    at, path = only(held)
    (at != ANY_OFFSET && iszero(rem(at, sizeof(Int))) && isempty(path.via)) || return false
    if !haskey(cache, slot)
        loads = FieldLoads()
        cache[slot] = index_field_loads!(loads, slot, 0, dl, dead) ? loads : nothing
    end
    by_offset = cache[slot]
    by_offset === nothing && return false
    for user in get(by_offset, at, ())
        reach!(paths, todo, user, path)
    end
    return true
end

"""
    storage_use(roots, fn, gutils, summaries[, paths])::StorageUse
    storage_use(roots, held_roots, fn, gutils, summaries, paths, summary, slots, follows_return[, dead, loads])::StorageUse

Follow the pointers `roots` to one object through the function `fn`. Casts,
`getelementptr`s, phis and selects point into the same block of memory, and a
pointer loaded from it points to a block reached from it (an array's element
data, an object it refers to); a `StoragePath` says which. The first form starts
every root at the object itself; the second takes where each root points, and
`held_roots`, values pointing to memory that holds pointers into the object, each
with the byte offset of one such pointer and where it points.

- A store of floating-point data is recorded in `stores`, and so is a `memcpy`
  or `memmove` into the object. Only a stored value or a copied source that may be
  active counts, by the activity analysis of `fn` in `gutils` or, in a summary, by
  not being a number written in the code (`may_be_active`).
- A load of floating-point data is recorded in `reads`. So is every use this
  walk cannot follow, since the code behind it may read what the pointer reaches:
  a copy out of the object, a call into code without a body, a pointer that is
  stored other than back into the field it was loaded from (`stored_back`), and an
  address that may become a pointer again (`never_pointer_again`). The reads that
  are certain are recorded in `loads` too.
- A callee with a body is summarized once per parameter that points into the
  object (`summaries`), without activity: its stores count when the call has
  another operand that may be active. What it stores then need not depend on that
  operand, so this may count a store of constant data.
- A pointer stored into a stack slot is followed through the slot
  (`follow_slots!`): a load of it gives it back, and a callee that receives the
  slot is summarized with what the slot holds, together with every other operand
  that points into the object (`body_call_use!`). Julia passes an immutable
  argument this way, by reference to a copy on the stack, and from Julia 1.12 it
  passes the objects such an argument refers to in a second array. Any other use
  of the slot counts as a read of each pointer it holds.
- With `summaries.headers`, an object that `fn` allocates and that holds nothing else but
  numbers without a derivative is followed in the same way (`follows_holder`), also by the
  caller if `fn` returns it (`returned_held`). With `summaries.direct`, that goes for a stack
  slot too. In any other walk it goes for an object that holds active data as well, where the
  object has a shadow of its own (`beside_active`).
- In a summary (`summary`), a pointer stored into memory that a parameter points
  to is recorded in `outputs`, and one stored into memory that `fn` returns in
  `returned_held`, for the caller to follow (`hold_pointer!`, `apply_callee_use!`).
  When checking a callee for late reads, `follows_return` says the caller already
  follows the returned header. Other ways the pointer can escape still count.
- A call without a body counts as a read, unless it is a BLAS or LAPACK routine
  libEnzyme knows (`blas_operands`): that reads its inputs, and stores into an
  output when another operand is active.
- Moving a block to new memory is no read (`relocates_block!`): a copy of the
  block a field points to, from where it points, into memory whose pointer the
  function then stores into that field. Every value stays in the object at the
  place it was, so the copy loses no derivative; a read of the moved values reads
  the object and is recorded where it happens. This is how a vector grows
  (`resize!`, `push!`, `append!`, `copy!` to another length) on Julia 1.11 to
  1.13, which on 1.11 and 1.12 does it in a closure that receives the vector in a
  stack slot, and so are Julia 1.10's runtime calls that grow or shrink a vector
  at its end (`ARRAY_RELOCATIONS`).

Code on a path that ends in `unreachable` (a bounds error) is ignored, but in the code of
a custom rule, what a `catch` reads from the error may point into the object
(`reach_caught_errors!`), a store before such an error counts (`add_stores_before_throws!`),
and a call there that Julia resolves at run time has a body if its method is known (`rule_body`). What any
other call without a body writes is not seen, and neither is a store through a
pointer this walk has lost (one read back from other memory). `paths` receives
where each pointer the walk met points, and `slots` the memory that holds pointers into the
object, at a byte offset each (`follow_slots!`): stack slots of `fn`, and the `held_roots`.
"""
function storage_use(
        roots::Vector{LLVM.Value},
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        paths::Dict{LLVM.Value, StoragePath} = Dict{LLVM.Value, StoragePath}(),
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}} = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(),
    )::StorageUse
    placed = Tuple{LLVM.Value, StoragePath}[]
    for root in roots
        push!(placed, (root, object_path()))
    end
    return storage_use(placed, Tuple{LLVM.Value, Int, StoragePath}[], fn, gutils, summaries, paths, false, slots)
end

function storage_use(
        roots::Vector{Tuple{LLVM.Value, StoragePath}},
        held_roots::Vector{Tuple{LLVM.Value, Int, StoragePath}},
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        paths::Dict{LLVM.Value, StoragePath},
        summary::Bool,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}} = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(),
        follows_return::Bool = false,
        dead::Set{LLVM.BasicBlock} = guaranteed_unreachable(fn),
        loads::Union{Nothing, SlotLoadCache} = nothing;
        # Only summaries are made of a function in the code of a custom rule.
        errors::Vector{RuleError} = gutils === nothing && summaries.pass != FIRST_PASS ?
            rule_errors(fn, summaries.rule_dispatches !== nothing) : RuleError[],
    )::StorageUse
    use = StorageUse(summaries.headers)
    returned = nothing
    by_address = LLVM.Instruction[]
    address_walk = nothing
    todo = LLVM.Value[]
    # Copies out of the start of a block, and pointers into the object stored
    # somewhere, decided once every pointer is known.
    moves = Tuple{StoragePath, LLVM.Instruction}[]
    stored_pointers = Tuple{StoragePath, LLVM.Instruction}[]
    # Pointers into the object that go into memory of `fn`, when `summaries.direct` or
    # reached through a copy.
    held_pointers = Tuple{StoragePath, LLVM.Instruction}[]
    # The objects among that memory that hold active data too, unless `summaries.direct`.
    mixed = Set{LLVM.Value}()
    # Stores of a pointer that may be active into the object.
    placed_pointers = Tuple{StoragePath, LLVM.StoreInst}[]
    # In a walk that asks where numbers come from, the copies into the object, each with its place
    # and what it copies from. Decided once every pointer is known.
    copied_blocks = Tuple{StoragePath, LLVM.Instruction, LLVM.Value}[]
    # Loads of data from the object, when `summaries.direct`.
    data_loads = LLVM.LoadInst[]
    # What the stack slots get that an argument passed by value is spilled to, and the pointers
    # into them whose loads get other data stored there (`loads_other_data`).
    # Blocks of the object, such as a tuple, that go into memory of the function, each with its size, and that memory.
    held_blocks = Tuple{StoragePath, LLVM.CallInst, Int}[]
    block_slots = Set{LLVM.Value}()
    spilled = Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}()
    passed_over = Tuple{LLVM.LoadInst, LLVM.Value}[]
    beside = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    # Calls into a body that receive a pointer into the object, summarized once the
    # walk settles (`body_call_use!`), together with any memory in `slots` they receive.
    calls = LLVM.CallInst[]
    for (root, path) in roots
        reach!(paths, todo, root, path)
    end
    for (slot, at, path) in held_roots
        hold!(slots, slot, at, path)
        reach_caught_errors!(use, slots, paths, todo, errors, slot, path, fn, gutils, summaries, summary)
    end
    # Following a slot can reach more pointers, and walking those can fill more slots.
    while true
        while !isempty(todo)
            cur = pop!(todo)
            path = paths[cur]
            reach_caught_errors!(use, slots, paths, todo, errors, cur, path, fn, gutils, summaries, summary)
            for u in cur.uses
                user = u.user
                if isa(user, LLVM.ConstantExpr)
                    # A cast or an offset of a literal object.
                    if user.opcode == LLVM.Opcode.GetElementPtr && !path.deep
                        user.operands[1] == cur || continue
                        off = something(LLVM.constant_offset(Int, user, fn.parent.datalayout), ANY_OFFSET)
                        moved = StoragePath(path, path.fields, add_offsets(path.offset, off), false)
                        reach!(paths, todo, user, moved)
                    else
                        reach!(paths, todo, user, path)
                    end
                    continue
                end
                isa(user, LLVM.Instruction) || continue
                bb = user.parent
                (bb.parent == fn && !(bb in dead)) || continue
                if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.IntToPtrInst) ||
                        isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) || isa(user, LLVM.FreezeInst)
                    reach!(paths, todo, user, path)
                elseif isa(user, LLVM.GetElementPtrInst)
                    user.operands[1] == cur || continue
                    off = something(constant_gep_offset(user), ANY_OFFSET)
                    moved = path.deep ? path : StoragePath(path, path.fields, add_offsets(path.offset, off), false)
                    reach!(paths, todo, user, moved)
                elseif isa(user, LLVM.LoadInst) && loads_beside_object(spilled, user, paths)
                    reach!(paths, todo, user, pointer_beside_object(spilled, user, paths)::StoragePath)
                elseif isa(user, LLVM.LoadInst) && loads_other_data(spilled, user, paths, fn.parent.datalayout)
                    (user, cur) in passed_over || push!(passed_over, (user, cur))
                elseif isa(user, LLVM.LoadInst) || isa(user, LLVM.ExtractValueInst)
                    # An argument passed by value uses extractvalue for the same
                    # field that a by-reference callee loads from its parameter.
                    # Keep the byte offset so neighbouring fields remain distinct.
                    at = path
                    if isa(user, LLVM.ExtractValueInst) && !path.deep
                        off, _ = read_plan_aggregate_offset(
                            fn.parent.datalayout, cur.value_type, read_plan_extract_indices(user),
                        )
                        at = StoragePath(path, path.fields, add_offsets(path.offset, off), false)
                    end
                    ty = user.value_type
                    if isa(ty, LLVM.PointerType)
                        reach!(paths, todo, user, loaded_pointer(at))
                    elseif ty isa LLVM.IntegerType && LLVM.width(ty) == 8 * sizeof(Int)
                        # Julia 1.10 and 1.13 can load a Ptr as an integer and cast it back at unsafe_load.
                        for u in user.uses
                            ptr = u.user
                            ptr isa LLVM.IntToPtrInst || continue
                            reach!(paths, todo, ptr, loaded_pointer(at))
                        end
                    elseif read_plan_is_aggregate(ty) && holds_pointer(ty)
                        reach!(paths, todo, user, at)
                    end
                    bits = isa(ty, LLVM.IntegerType) && isa(user, LLVM.LoadInst) &&
                        (taken_as_float(user) || haskey(user.metadata, COPIED_ADDRESS))
                    if summaries.direct && isa(user, LLVM.LoadInst) && (bits || is_float_data(ty))
                        # Decided once every pointer is known (`only_fed_back`).
                        push!(data_loads, user)
                    elseif bits || holds_float(ty)
                        for place in part_places(at, user, ty)
                            record_access!(use.reads, place, user)
                            record_access!(use.loads, place, user)
                        end
                    end
                elseif isa(user, LLVM.StoreInst)
                    stored = user.operands[1]
                    if stored == cur
                        slot, off = constant_field_pointer(user.operands[2])
                        # Julia passes a by-value argument on by reference by
                        # spilling its fields to the corresponding stack offsets.
                        # One use can read the field directly while another reads
                        # the spill through a callee's parameter. The slot may be a
                        # larger tuple, such as one of all arguments, with other data
                        # beside the argument (`loads_other_data`).
                        if isa(cur, LLVM.ExtractValueInst) && isa(cur.value_type, LLVM.PointerType) &&
                                !path.deep && !isempty(path.fields) && is_stack_slot(slot) &&
                                off == last(path.fields) && !holds_roots(slot)
                            haskey(spilled, slot) || (spilled[slot] = stored_values(slot, fn.parent.datalayout))
                            reach!(paths, todo, slot, StoragePath(path, path.fields[1:(end - 1)], 0, false))
                            continue
                        end
                        if read_plan_is_aggregate(cur.value_type) && !path.deep && is_stack_slot(slot) &&
                                off == path.offset
                            # The whole argument at once.
                            haskey(spilled, slot) || (spilled[slot] = stored_values(slot, fn.parent.datalayout))
                            reach!(paths, todo, slot, StoragePath(path, path.fields, 0, false))
                            continue
                        end
                        if isa(cur.value_type, LLVM.PointerType) && !haskey(paths, slot) &&
                                (haskey(slots, slot) && !is_loaded_address(slot) || (!summaries.direct && is_stack_slot(slot)))
                            # Followed through the slot (`follow_slots!`). The elements of an array may be reached through
                            # another load of their address, so the array has to hold the pointer (`put_pointer!`).
                            hold_pointer!(use, slots, paths, user, user.operands[2], 0, path, fn, summaries, summary)
                            continue
                        end
                        if isa(cur.value_type, LLVM.PointerType) && !haskey(paths, slot)
                            fresh = is_fresh_object(slot) ||
                                (summaries.direct && in_followed_memory(user.operands[2], slot, paths, summaries, summary))
                            followed = fresh || (!summaries.direct && in_known_memory(user.operands[2], paths))
                            if (followed && summaries.headers) ||
                                    ((summaries.direct || path.copy != 0) && (fresh || is_stack_slot(slot)))
                                # Decided once every pointer is known (`follows_holder`).
                                push!(held_pointers, (path, user))
                                continue
                            end
                            followed && (summaries.met_header[] = true)
                        end
                        # Decided once every pointer is known (`stored_back`).
                        push!(stored_pointers, (path, user))
                    elseif isa(stored, LLVM.LoadInst) && haskey(stored.metadata, COPIED_ADDRESS)
                        # As for a memcpy, ask about the memory the word came from. The integer itself
                        # can be marked inactive even when it holds the address of differentiated data.
                        source = stored.operands[1]
                        if gutils === nothing && asks_for_origins(summaries)
                            push!(copied_blocks, (path, user, source))
                        elseif may_be_active(gutils, source, summaries)
                            for place in part_places(path, user, stored.value_type)
                                record_copy!(use, path, user, place)
                            end
                        end
                    elseif (
                            holds_float(stored.value_type) || moves_number(user) || holds_float_bits(stored) ||
                                moves_from_error(stored, paths) || (summaries.rules == IN_RULE && fills_float_array(user))
                        ) && may_be_active(gutils, stored, summaries)
                        for place in part_places(path, user, stored.value_type)
                            record_access!(use.stores, place, user)
                        end
                    elseif summaries.headers && holds_pointer(stored.value_type) && !isa(stored, LLVM.Constant) &&
                            !(summaries.direct && in_made_memory(user.operands[2])) &&
                            may_be_active(gutils, stored, summaries)
                        # Decided once every pointer is known.
                        push!(placed_pointers, (path, user))
                    end
                elseif isa(user, LLVM.RetInst)
                    returned = returned === nothing ? path : merge_paths(returned, path)
                elseif isa(user, LLVM.ICmpInst)
                    # Comparing the pointer reads nothing.
                elseif isa(user, LLVM.PtrToIntInst)
                    # Julia 1.10 passes a Ptr as an integer. The callee casts its argument
                    # back to a pointer, so its loads and stores still use this same path.
                    if only_passed_to_bodies(user)
                        reach!(paths, todo, user, path)
                        continue
                    end
                    # An address that only gives a byte offset or a comparison (Julia
                    # 1.12's bounds check of a `MemoryRef`) reads nothing.
                    address_walk === nothing && !isempty(dead) && (address_walk = MixedSiteWalk(fn.parent))
                    (never_pointer_again(address_walk, user, Set{LLVM.Value}()) || only_copied_from(user)) && continue
                    only_wrapped!(paths, todo, user, path, summaries) && continue
                    record_lost!(use, below(path), user)
                    if summaries.origins !== nothing && !summaries.direct
                        # What is stored through it counts (`filled_from_active`).
                        for ptr in pointers_from_address(user)
                            reach!(paths, todo, ptr, whole_block(path))
                        end
                    end
                elseif isa(user, LLVM.InsertValueInst) && (aggregate_only_used_in(dead, user) || only_keeps_alive(dead, user))
                    # Packed for the error of a bounds check, which is not differentiated.
                elseif isa(user, LLVM.InsertValueInst) && summaries.direct && isa(cur.value_type, LLVM.PointerType)
                    # Followed through the tuple or the object that it is put into (`follow_slots!`).
                    hold!(slots, user, inserted_offset(user), path)
                elseif isa(user, LLVM.CallInst) && returns_error_into(errors, user, cur)
                    # The call that reads a caught error puts it there (`error_holders`).
                elseif isa(user, LLVM.CallInst)
                    if summaries.direct && path.copy == 0 && !path.deep && path.offset != ANY_OFFSET
                        size = copied_block(user, cur, dead)
                        size == 0 || push!(held_blocks, (path, user, size))
                    end
                    if gutils === nothing && asks_for_origins(summaries)
                        source = copied_into(user, cur)
                        source === nothing || push!(copied_blocks, (path, user, source))
                    end
                    call_storage_use!(use, moves, calls, slots, paths, todo, user, cur, path, gutils, dead, summaries, summary)
                    # A `catch` in the code of a custom rule may get the object from its error this way.
                    gutils === nothing && reads_part(user) && reads_part_in_rule(errors, user, cur) &&
                        reach!(paths, todo, user, below(path))
                else
                    record_lost!(use, below(path), user)
                end
            end
        end
        for (path, store) in held_pointers
            base, at = constant_field_pointer(store.operands[2])
            if path.copy == 0 && !(base in mixed) && (is_fresh_object(base) || is_stack_slot(base) || !summaries.direct)
                if follows_holder(base, paths, gutils, summaries, summary)
                    hold!(slots, base, at, path)
                elseif has_shadow_beside(gutils, summaries)
                    hold!(slots, base, at, beside_active(summaries, store, path))
                end
            else
                # No zero-filled copy, whose check would decide, is made of what a copy refers to.
                put_pointer!(use, slots, paths, store, store.operands[2], 0, path, fn, gutils, summaries, summary)
            end
        end
        for (path, copy, size) in held_blocks
            hold_block!(slots, block_slots, paths, path, copy, size, gutils, summaries, summary)
        end
        follow_slots!(
            use, slots, block_slots, calls, paths, todo, fn, gutils, summaries, dead, summary, follows_return, by_address, loads, errors,
        )
        walk_passed_over!(todo, passed_over, spilled, paths, fn.parent.datalayout)
        walk_beside_object!(todo, beside, spilled, paths)
        isempty(todo) || continue
        # Every pointer is known, but for those in objects that hold active data too, and those in the memory of
        # an array that were put there through the address of its elements.
        settled = !connect_memories!(use, slots, paths, todo, by_address)
        for (path, store) in (summaries.direct ? () : held_pointers)
            base, _ = constant_field_pointer(store.operands[2])
            (path.copy != 0 || base in mixed || follows_holder(base, paths, gutils, summaries, summary)) && continue
            push!(mixed, base)
            settled = false
        end
        settled && break
    end
    relocating = Set{LLVM.Instruction}()
    for (at, move) in moves
        (relocates_block!(relocating, move, at, paths, dead) || copies_no_derivative(move)) && continue
        record_access!(use.reads, below(at), move)
        record_access!(use.loads, whole_block(at), move)
    end
    for (at, store) in stored_pointers
        (store in relocating || stored_back(store, at, paths)) && continue
        put_beside_object(store, paths, fn.parent.datalayout) && continue
        # What is reached through a pointer that the object holds to itself is followed: from Julia
        # 1.12 on, small memory of a constant length has its data pointer stored by the program.
        asks_for_origins(summaries) &&
            (
            haskey(paths, constant_field_pointer(store.operands[2])[1]) ||
                in_walked(summaries.origins, constant_field_pointer(store.operands[2])[1])
        ) && continue
        if isa(store.operands[1].value_type, LLVM.PointerType)
            hold_pointer!(use, slots, paths, store, store.operands[2], 0, at, fn, summaries, summary)
        else
            # An aggregate that holds pointers into the object.
            record_lost!(use, below(at), store)
        end
    end
    for (at, copy, source) in copied_blocks
        # What moves within the object is there already.
        (haskey(paths, source) || in_walked(summaries.origins, source)) && !comes_from_other(source, paths, slots) &&
            continue
        leads_to_active(source, paths, summaries, summaries.origins::ActiveOrigins) || continue
        # The caller knows what the function gets to copy from.
        from = summary ? leading_parameters(source, fn, paths, summaries.origins::ActiveOrigins) : Int[]
        for written in (copy isa LLVM.StoreInst ? part_places(at, copy, copy.operands[1].value_type) : (whole_block(at),))
            record_copy!(use, at, copy, written, isempty(from) ? nothing : from)
        end
    end
    for (at, store) in placed_pointers
        put = store.operands[1]
        haskey(paths, put) && !comes_from_other(put, paths, slots) && continue
        # A local variable can be either a buffer loaded before the replacement or the
        # replacement itself. Reading that variable does not reload the stored pointer.
        !summary && summaries.direct && summaries.copies_only && !at.deep && at.copy == 0 &&
            unread_replacement(store) && continue
        # What is read through the new pointer is not the object's, but its derivative is as lost.
        into = through_pointer(at)
        if gutils === nothing && summaries.direct
            # Without activity, only what the function gets may be active.
            from = leading_parameters(put, fn, paths, summaries.origins::ActiveOrigins)
            isempty(from) && continue
            # What goes through no copy is checked right before the store (`add_writers!`).
            if summary && !summaries.copies_only
                push!(use.placed, (into, store, from, false))
                continue
            end
        elseif gutils === nothing && summaries.origins === nothing
            # Only what the function gets may be active, not an array it makes.
            isa(memory_root(put, paths)[1], LLVM.Argument) || continue
            # Nor does it count to put that into an object the function makes, such as a view: the
            # derivative of this function checks that, with activity.
            in_made_memory(store.operands[2]) && continue
        elseif gutils === nothing
            leads_to_active(put, paths, summaries, summaries.origins::ActiveOrigins) || continue
        end
        record_access!(use.stores, into, store)
    end
    # A call of the function within itself may pass its arguments on in another order.
    summary && fn in summaries.recursive && lead_to_all!(use, fn)
    add_handed!(use, summaries)
    for val in (summary && summaries.headers && !isempty(slots) ? returned_values(fn) : ())
        base, off = constant_field_pointer(val)
        for (at, path) in get(slots, base, ())
            (at == ANY_OFFSET || at >= off) && push!(use.returned_held, (offset_from(at, off), path))
        end
    end
    if summaries.direct
        moving = Tuple{StoragePath, LLVM.StoreInst}[]
        carried = Tuple{LLVM.LoadInst, StoragePath, LLVM.StoreInst, StoragePath}[]
        for load in unique(data_loads)
            at = paths[load.operands[1]]
            into = Tuple{StoragePath, LLVM.StoreInst}[]
            if only_fed_back(load, at, paths, dead, Set{LLVM.Value}(), into)
                for (to, store) in into
                    # What goes back to where it was is in the object at that place already.
                    moves_away = load.operands[1] != store.operands[2] || leaves_round(load, store)
                    for (source, target) in moved_places(load, at, store, to)
                        (moves_away || !summaries.copies_only) && record_move!(use.fed_back, source, target)
                        moves_away && push!(carried, (load, source, store, target))
                        push!(moving, (target, store))
                    end
                end
                continue
            end
            for place in part_places(at, load, load.value_type)
                record_access!(use.reads, place, load)
                record_access!(use.loads, place, load)
            end
        end
        summaries.dispatched && keep_dispatched!(use.stores)
        if summaries.copies_only
            add_moved_reads!(use, carried, summary, summary && fn in summaries.recursive)
        elseif gutils !== nothing
            # A summary counts each store of a number that it loads.
            add_carried!(use, carried)
        end
        find_misuse!(use, summary && fn in summaries.recursive, summaries)
        summaries.pass == SECOND_PASS && !summaries.copies_only && isempty(use.misused) && add_refilled_slots!(use, slots, gutils, summaries)
        has_shadow_beside(gutils, summaries) && isempty(use.misused) && add_left_rounds!(use, paths, slots, summaries)
        (summary && !summaries.copies_only) && add_reread!(use, moving, fn in summaries.recursive, summaries)
        summary && note_placed_reads!(use, fn in summaries.recursive, summaries)
        summaries.copies_only && add_writers!(use, paths, slots, summaries)
    end
    summaries.rule_dispatches === nothing || note_fetching_dispatches!(summaries, fn, errors, paths, slots)
    return StorageUse(
        use.stores, use.reads, use.loads, returned, use.outputs, use.returned_held, use.lost, use.misused,
        use.writers, use.unchecked, use.late, use.late_at, use.late_within, use.handed, use.handed_reads, use.fed_back, use.reread,
        use.called_reread, use.moved, use.reread_moves,
        use.placed, use.dispatched,
    )
end

# Whether a by-value argument only gives a slot for a new buffer and the function
# never reads it back. Follow all extractions, including duplicates. A load in a loop
# may see a previous iteration's replacement. Leave escapes and callers to the full check.
function unread_replacement(store::LLVM.StoreInst)::Bool
    put = store.operands[1]
    (is_fresh_object(put) || isa(put, LLVM.CallInst) && public_runtime_name(called_function_name(put)) in ARRAY_ALLOCATIONS) || return false
    slot, _ = constant_field_pointer(store.operands[2])
    isa(slot, LLVM.ExtractValueInst) || return false
    arg = slot.operands[1]
    isa(arg, LLVM.Argument) || return false
    # A second holder could read the very same reference through another argument.
    # Limit the proof to one reference to a numeric buffer and other inputs that
    # cannot contain that reference.
    for (i, param) in enumerate(arg.parent.parameters)
        holds_pointer(param.value_type) || continue
        T, _ = enzyme_extract_parm_type(arg.parent, i, false)
        if param == arg
            (T isa DataType && isconcretetype(T) && fieldcount(T) == 1) || return false
            R = fieldtype(T, 1)
            (R isa DataType && R <: Base.RefValue) || return false
            for S in Base.uniontypes(fieldtype(R, 1))
                (S === Nothing || is_number_array(S)) || return false
            end
        elseif !is_number_array(T)
            return false
        end
    end
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    todo = LLVM.Value[arg]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.ExtractValueInst) || isa(user, LLVM.BitCastInst) ||
                    isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.LoadInst)
                may_follow(user, store, after) && return false
            elseif isa(user, LLVM.ICmpInst)
                # Julia 1.10 checks that the reference is not null.
                continue
            elseif user != store && !(isa(user, LLVM.CallInst) && is_storage_neutral_call(called_function_name(user)))
                return false
            end
        end
    end
    return true
end

# Let the pointers in `use.placed` lead to every parameter of `fn`.
function lead_to_all!(use::StorageUse, fn::LLVM.Function)::Nothing
    for (i, (at, store, _, read)) in enumerate(use.placed)
        use.placed[i] = (at, store, collect(1:length(fn.parameters)), read)
    end
    return nothing
end

# Note in `use.placed` which of these pointers the function may read afterwards.
function note_placed_reads!(use::StorageUse, any_order::Bool, summaries::StorageSummaries)::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (i, (at, store, from, read)) in enumerate(use.placed)
        read = read || reread_later(use, at, store, any_order, summaries, after)
        use.placed[i] = (at, store, from, read)
    end
    return nothing
end

# Whether the function loses the derivative of numbers in the object if it gets active data.
may_misuse(use::StorageUse)::Bool = !isempty(use.misused) || any(last, use.placed)

"""
    add_placed!(use, call, at, from, read, own, paths, fn, gutils, summaries, summary)

The callee of `call` stores a pointer into the object, at the place `at`, which leads to its
parameters `from`, and reads it afterwards if `read`. Count that as a store of `call` if one of the
operands for them may be active, or leave it to the caller of `fn` in a summary. `own` are the
positions of the operands that are the object itself. A walk that asks where numbers come from
(`asks_for_origins`) also looks at what `fn` makes and hands over (`leads_to_active`).
"""
function add_placed!(
        use::StorageUse, call::LLVM.CallInst, at::StoragePath, from::Vector{Int}, read::Bool, own::Vector{Int},
        paths::Dict{LLVM.Value, StoragePath}, fn::LLVM.Function, gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries, summary::Bool,
    )::Nothing
    active = false
    leading = Int[]
    for i in from
        i in own && continue
        if gutils === nothing
            asks_for_origins(summaries) &&
                !leads_to_active(call.arguments[i], paths, summaries, summaries.origins::ActiveOrigins) && continue
            active |= asks_for_origins(summaries)
            union!(leading, leading_parameters(call.arguments[i], fn, paths, summaries.origins::ActiveOrigins))
        else
            active |= may_be_active(gutils, call.arguments[i], summaries)
        end
    end
    if summary && !isempty(leading)
        push!(use.placed, (at, call, leading, read))
        return nothing
    end
    (active || !isempty(leading)) || return nothing
    record_access!(use.stores, at, call)
    read && push!(use.misused, (call, call))
    return nothing
end

"""
    leading_parameters(ptr, fn, paths, origins)::Vector{Int}

The parameters of `fn` that `ptr` may lead to, or that give the numbers and pointers in the memory
it points to: that of `c.a = 2 .* x` leads to `x`. The object that is walked (`paths`) is none of
them, and neither is what has no derivative, such as a length or a list of indices.
"""
function leading_parameters(
        @nospecialize(ptr::LLVM.Value), fn::LLVM.Function, paths::Dict{LLVM.Value, StoragePath},
        origins::ActiveOrigins,
    )::Vector{Int}
    found = Int[]
    params = collect(LLVM.Value, fn.parameters)
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[ptr]
    while !isempty(todo)
        cur = pop!(todo)
        (cur in seen || isa(cur, LLVM.Constant)) && continue
        push!(seen, cur)
        if haskey(paths, cur)
            # The other pointers that a choice may give count.
            chosen = behind_steps(cur)
            (isa(chosen, LLVM.PHIInst) || isa(chosen, LLVM.SelectInst)) && append!(todo, choices(chosen))
            continue
        end
        if isa(cur, LLVM.Argument)
            position = findfirst(==(cur), params)::Int
            # Julia passes its task that way.
            haskey(fn.parameter_attributes[position], :swiftself) && continue
            carries_no_derivative(cur) || push!(found, position)
            continue
        end
        (isa(cur, LLVM.Instruction) && !has_no_derivative(cur)) || continue
        if isa(cur, LLVM.IntToPtrInst)
            append!(todo, addressed_by(cur))
            continue
        end
        if is_fresh_object(cur)
            add_put_values!(todo, cur)
            continue
        end
        from_bits = holds_bits(cur.value_type) || isa(cur, LLVM.BitCastInst)
        ops = isa(cur, LLVM.CallInst) ? leading_operands(cur, origins) : isa(cur, BitStep) ? bit_operands(cur) : cur.operands
        for op in ops
            (from_bits || holds_pointer(op.value_type) || holds_float(op.value_type)) && push!(todo, op)
        end
        made = isa(cur, LLVM.AllocaInst) ||
            (
            isa(cur, LLVM.CallInst) && holds_pointer(cur.value_type) && pointer_into(cur) === nothing &&
                called_function_name(cur) != "julia.get_pgcstack"
        )
        made && add_put_values!(todo, cur)
    end
    return found
end

# The operands of `call` that its result may lead to. That of a function that only asks for the
# length of an array does not lead to the array.
function leading_operands(call::LLVM.CallInst, origins::ActiveOrigins)::Vector{LLVM.Value}
    args = collect(LLVM.Value, call.arguments)
    called = call.called_operand
    differentiates_body(called) || return args
    positions = get(origins.leading, called, nothing)
    if positions === nothing
        # The answer for a call of the function within itself.
        origins.leading[called] = collect(1:length(called.parameters))
        positions = Int[]
        for val in returned_values(called)
            union!(positions, leading_parameters(val, called, Dict{LLVM.Value, StoragePath}(), origins))
        end
        origins.leading[called] = positions
    end
    return LLVM.Value[args[i] for i in positions if i <= length(args)]
end

# Add to `todo` the numbers and pointers that the function puts into `made`, memory that it makes or
# gets from a call, and into what that holds, such as the elements of an array.
function add_put_values!(todo::Vector{LLVM.Value}, made::LLVM.Instruction)::Nothing
    pointers = LLVM.Value[made]
    met = Set{LLVM.Value}(pointers)
    reached = LLVM.Value[]
    while !isempty(pointers)
        ptr = pop!(pointers)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.StoreInst)
                stored = user.operands[1]
                if user.operands[2] == ptr
                    (
                        holds_pointer(stored.value_type) || holds_float(stored.value_type) || holds_float_bits(stored) ||
                            moves_number(user)
                    ) && push!(todo, stored)
                elseif in_made_memory(user.operands[2])
                    # What is reached through that memory, such as a view, is reached through `made`.
                    push!(reached, constant_field_pointer(user.operands[2])[1])
                end
            elseif isa(user, LLVM.CallInst)
                nm = called_function_name(user)
                if pointer_into(user) !== nothing
                    push!(reached, user)
                elseif startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
                    user.arguments[1] == ptr && push!(todo, user.arguments[2])
                elseif !(is_storage_neutral_call(nm) || startswith(nm, "llvm.memset.") || only_reads(user, ptr))
                    for op in user.arguments
                        (holds_pointer(op.value_type) || holds_float(op.value_type)) && push!(todo, op)
                    end
                end
            elseif isa(user, LLVM.PtrToIntInst)
                append!(reached, pointers_from_address(user))
            elseif isa(user, LLVM.Instruction) && holds_pointer(user.value_type)
                push!(reached, user)
            end
        end
        for next in reached
            next in met && continue
            push!(met, next)
            push!(pointers, next)
        end
        empty!(reached)
    end
    return nothing
end

# Whether the walk only asks where the numbers in memory that the function makes come from.
asks_for_origins(summaries::StorageSummaries)::Bool = summaries.origins !== nothing && !summaries.direct

# What `call` copies from, if it copies a block of memory or references to where `ptr` points, and what it copies may
# have a derivative.
function copied_into(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.Value}
    nm = called_function_name(call)
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        return call.arguments[1] == ptr && !copies_no_derivative(call) ? call.arguments[2] : nothing
    end
    public_runtime_name(nm) in REFERENCE_COPIES || return nothing
    return (call.arguments[1] == ptr || call.arguments[2] == ptr) ? call.arguments[3] : nothing
end

# Whether `ptr` points into a stack slot or an object that its function makes. A walk may take that
# for the object itself, such as a view of it or a tuple with its fields.
function in_made_memory(@nospecialize(ptr::LLVM.Value))::Bool
    base, _ = constant_field_pointer(ptr)
    return is_fresh_object(base) || is_stack_slot(base)
end

# Add the stores in `use.handed` whose call may read what another store left in the same shadow
# or, for an object without one, in the object.
function add_handed!(use::StorageUse, summaries::StorageSummaries)::Nothing
    todo = copy(use.handed)
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    again = true
    while again
        again = false
        for i in reverse(eachindex(todo))
            (call, copies, at, moved) = todo[i]
            reads_stored(use, call, copies, moved, after) || continue
            record_access!(use.stores, at, call)
            for (other, read_at) in use.called_reread
                (other == call && isempty(use.misused)) || continue
                may_miss(summaries, at, read_at) && push!(use.misused, (call, call))
            end
            deleteat!(todo, i)
            again = true
        end
    end
    return nothing
end

# Add the stores in `carried` that may put a number at another place of the object which a store in
# `use` left there. `carried` has the load of the number, from where, the store, and to where.
function add_carried!(
        use::StorageUse, carried::Vector{Tuple{LLVM.LoadInst, StoragePath, LLVM.StoreInst, StoragePath}},
    )::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    again = true
    while again
        again = false
        for i in reverse(eachindex(carried))
            (load, from, store, to) = carried[i]
            loads_stored(use, load, from, after) || continue
            record_access!(use.stores, to, store)
            deleteat!(carried, i)
            again = true
        end
    end
    return nothing
end

# Whether all that `use` stores where a move takes a number from, `from`, goes through the same array
# that `reshape` made. What moves the number then also stores it in the shadow of that array, and
# a read through another one shows that this is lost.
function moves_in_reshaped(use::StorageUse, from::StoragePath)::Bool
    in_reshaped(from) || return false
    for (written, _) in all_accesses(use.stores)
        may_overlap(written, from) || continue
        in_reshaped(written) && reshaped_header(written) == reshaped_header(from) || return false
    end
    return true
end

# Count what moves a number within a block of the object as a read of the place it comes from, if
# the place it goes to may be read later: the instructions in `carried` (`add_carried!`) and the calls
# in `use.moved`. With `any_order` nothing is known of the order. For a move within an array that
# `reshape` made, a `summary` leaves that to the caller, which may have stored there another way
# (`use.reread_moves`).
function add_moved_reads!(
        use::StorageUse, carried::Vector{Tuple{LLVM.LoadInst, StoragePath, LLVM.StoreInst, StoragePath}},
        summary::Bool, any_order::Bool,
    )::Nothing
    # The last entry says whether what is moved is read, as far as is known.
    moves = Tuple{LLVM.Instruction, StoragePath, LLVM.Instruction, StoragePath, Bool}[]
    for (reader, from, writer, to) in carried
        push!(moves, (reader, from, writer, to, false))
    end
    for (call, from, to, read) in use.moved
        push!(moves, (call, from, call, to, read))
    end
    within = Bool[moves_in_reshaped(use, move[2]) for move in moves]
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    reads = all_accesses(use.reads)
    again = true
    while again
        again = false
        for i in reverse(eachindex(moves))
            (reader, from, writer, to, read) = moves[i]
            (read || read_later(reads, to, writer, any_order, after)) || continue
            push!(reads, (from, reader))
            if !within[i]
                record_access!(use.reads, from, reader)
            elseif summary
                record_move!(use.reread_moves, from, to)
            end
            deleteat!(moves, i)
            deleteat!(within, i)
            again = true
        end
    end
    return nothing
end

# Whether one of `reads` may see what `writer` puts into the place `at`.
function read_later(
        reads::Vector{Tuple{StoragePath, LLVM.Instruction}}, at::StoragePath, writer::LLVM.Instruction, any_order::Bool,
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    for (read_at, read) in reads
        may_overlap(at, read_at) && (any_order || may_follow(read, writer, after)) && return true
    end
    return false
end

# Whether `load`, from the place `from` in the object, may get what a store in `use` left there.
function loads_stored(
        use::StorageUse, load::LLVM.LoadInst, from::StoragePath, after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    for (written, store) in all_accesses(use.stores)
        may_overlap(written, from) && may_follow(load, store, after) && return true
    end
    return false
end

# Whether `call` may read what a store before it left in one of the shadows `copies`, or in the
# object itself if that is one of them (0), at one of the places `moved` or where it reads
# numbers that can go into any of its stores.
function reads_stored(
        use::StorageUse, call::LLVM.CallInst, copies::Vector{Int}, moved::Vector{StoragePath},
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    for (written, store) in use.stores
        (store == call || (written.copy == 0 && !(0 in copies))) && continue
        (written.copy in copies || written.copy == ANY_COPY || ANY_COPY in copies) || continue
        may_follow(call, store, after) || continue
        for places in (get(use.handed_reads, call, ()), moved), read_at in places
            same_place(written, read_at) && return true
        end
    end
    return false
end

# Fill `use.reread`. `moving` are the stores that move a number within a block, each with the
# place it goes to. With `any_order` nothing is known of the order.
function add_reread!(
        use::StorageUse, moving::Vector{Tuple{StoragePath, LLVM.StoreInst}}, any_order::Bool, summaries::StorageSummaries,
    )::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (at, store) in moving
        reread_later(use, at, store, any_order, summaries, after) && add_place!(use.reread, at)
    end
    for (call, _, at, moved) in use.handed
        isempty(moved) && continue
        reread_later(use, at, call, any_order, summaries, after) && add_place!(use.reread, at)
    end
    for (_, at) in use.called_reread
        add_place!(use.reread, at)
    end
    return nothing
end

# Whether what `store` leaves at `written` may be read afterwards, but not by `store` itself.
function reread_later(
        use::StorageUse, written::StoragePath, @nospecialize(store::LLVM.Instruction), any_order::Bool,
        summaries::StorageSummaries, after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    for (accesses, at_any_time) in ((use.lost, true), (use.reads, any_order)), (read_at, read) in accesses
        may_miss(summaries, written, read_at) || continue
        (at_any_time || may_follow(read, store, after)) && return true
    end
    return false
end

function add_place!(places::Vector{StoragePath}, at::StoragePath)::Nothing
    in_own_block(at) && return nothing
    length(places) >= MAX_STORAGE_PLACES && (at = in_same_field(at))
    at in places || push!(places, at)
    return nothing
end

# Forget what an earlier visit of `call` found that it hands on.
function forget_handed!(use::StorageUse, call::LLVM.CallInst)::Nothing
    for i in reverse(eachindex(use.handed))
        use.handed[i][1] == call && deleteat!(use.handed, i)
    end
    delete!(use.handed_reads, call)
    for i in reverse(eachindex(use.moved))
        use.moved[i][1] == call && deleteat!(use.moved, i)
    end
    for i in reverse(eachindex(use.placed))
        use.placed[i][2] == call && deleteat!(use.placed, i)
    end
    for i in reverse(eachindex(use.called_reread))
        use.called_reread[i][1] == call && deleteat!(use.called_reread, i)
    end
    return nothing
end

# Steps that compute floating-point data from their operands and nothing else.
const FloatStep = Union{
    LLVM.FNegInst, LLVM.FAddInst, LLVM.FSubInst, LLVM.FMulInst, LLVM.FDivInst, LLVM.FRemInst,
    LLVM.FPTruncInst, LLVM.FPExtInst, LLVM.PHIInst, LLVM.SelectInst, LLVM.FreezeInst,
    LLVM.InsertElementInst, LLVM.ExtractElementInst, LLVM.ShuffleVectorInst,
}

# Steps that compute an integer from the bits of others.
const BitStep = Union{
    LLVM.XorInst, LLVM.AndInst, LLVM.OrInst, LLVM.ShlInst, LLVM.LShrInst, LLVM.TruncInst, LLVM.ZExtInst,
    LLVM.PHIInst, LLVM.SelectInst, LLVM.FreezeInst,
}

# The operands of a `BitStep` whose bits go into its result.
bit_operands(step::LLVM.Instruction)::Vector{LLVM.Value} =
    isa(step, LLVM.SelectInst) ? LLVM.Value[step.operands[2], step.operands[3]] : collect(LLVM.Value, step.operands)

# Whether `step` flips the bit that is the sign of a number of that size, as `flipsign` does.
function flips_sign(step::LLVM.Instruction)::Bool
    isa(step, LLVM.XorInst) || return false
    width = LLVM.width(step.value_type)
    width in (16, 32, 64) || return false
    for op in step.operands
        isa(op, LLVM.ConstantInt) || continue
        bits = convert(UInt64, op) & (typemax(UInt64) >> (64 - width))
        bits == UInt64(1) << (width - 1) && return true
    end
    return false
end

# Whether `inst`, a load or store of an integer, moves a number: LLVM copies a single element of an
# array this way. The Julia layout of the memory gives the type (`loadstore_entries`).
moves_number(@nospecialize(inst::LLVM.Value))::Bool =
    (isa(inst, LLVM.LoadInst) || isa(inst, LLVM.StoreInst)) && holds_number_at(listed_parts(inst), 0, typemax(Int), false)

# The name of the type and the first byte of each part of what `inst` moves, if `loadstore_entries` or `copy_truetype`
# found them.
function listed_parts(inst::LLVM.Instruction)::Vector{Tuple{String, Int}}
    parts = Tuple{String, Int}[]
    haskey(inst.metadata, "enzyme_truetype") || return parts
    entries = metadata_operands(inst.metadata["enzyme_truetype"])
    for i in 1:2:(length(entries) - 1)
        add_part_type!(parts, entries[i], entries[i + 1])
    end
    return parts
end

# The same for what `load` reads, which may only have a type tree: after its own name, a byte and the tree of what is
# there, for each part.
function loaded_parts(load::LLVM.LoadInst)::Vector{Tuple{String, Int}}
    parts = listed_parts(load)
    isempty(parts) && haskey(load.metadata, "enzyme_type") || return parts
    entries = metadata_operands(load.metadata["enzyme_type"])
    for i in 2:2:(length(entries) - 1)
        tree = metadata_operands(entries[i + 1])
        isempty(tree) || add_part_type!(parts, first(tree), entries[i])
    end
    return parts
end

# As `moves_number`, but also for a load of which Enzyme only knows the type tree, as often on Julia 1.12.
loads_number_bits(@nospecialize(inst::LLVM.Value))::Bool =
    isa(inst, LLVM.LoadInst) && holds_number_at(loaded_parts(inst), 0, typemax(Int), false)

metadata_operands(@nospecialize(md))::Vector{Any} = isa(md, LLVM.MDNode) ? collect(Any, md.operands) : Any[]

# In a type tree, the byte -1 stands for all bytes.
function add_part_type!(parts::Vector{Tuple{String, Int}}, @nospecialize(name), @nospecialize(at))::Nothing
    isa(name, LLVM.MDString) && isa(at, LLVM.ConstantAsMetadata) || return nothing
    push!(parts, (convert(String, name), max(convert(Int, LLVM.Value(at)), 0)))
    return nothing
end

# Whether one of `parts` has a number in the `size` bytes at `from`. With `whole`, these have to hold all of the number.
function holds_number_at(parts::Vector{Tuple{String, Int}}, from::Int, size::Int, whole::Bool)::Bool
    for (i, (name, at)) in enumerate(parts)
        startswith(name, "Float@") || continue
        next = i < length(parts) ? parts[i + 1][2] : typemax(Int)
        if whole
            # There may be several numbers in a part.
            len = float_bytes(name)
            start = at + len * cld(max(from - at, 0), len)
            start + len <= next && start + len - from <= size && return true
        else
            (at - from >= size || at < next <= from) || return true
        end
    end
    return false
end

# Whether `parts` say that all of the `size` bytes at `from` are those of integers.
function holds_integer_at(parts::Vector{Tuple{String, Int}}, from::Int, size::Int)::Bool
    length(parts) == 1 && return first(parts) == ("Integer", 0)
    for at in from:(from + size - 1)
        ("Integer", at) in parts || return false
    end
    return true
end

function float_bytes(name::String)::Int
    endswith(name, "@double") && return 8
    endswith(name, "@float") && return 4
    return endswith(name, "@half") || endswith(name, "@bf16") ? 2 : 16
end

# Whether `ty` is an integer or an array of integers. Julia 1.12 loads the two parts of a `ComplexF64` or of a tuple
# `(1, 2.0)` at once, as two integers.
holds_bits(@nospecialize(ty::LLVM.LLVMType))::Bool =
    isa(ty, LLVM.IntegerType) || isa(ty, LLVM.ArrayType) && isa(ty.element_type, LLVM.IntegerType)

# What `holds_float_bits` still has to look at and what it has met: a value, the first byte and the number of bytes of it that
# count, and whether they were shifted. For a pointer, they are bytes of the memory there. `looked` counts the steps.
mutable struct NumberSearch
    const todo::Vector{Tuple{LLVM.Value, Int, Int, Bool}}
    const seen::Set{Tuple{LLVM.Value, Int, Int, Bool}}
    const dl::LLVM.DataLayout
    looked::Int
end

# After that many steps, `holds_float_bits` takes the integer for a number.
const MAX_NUMBER_STEPS = 1024

# Whether the integer `val` has the bits of a number: LLVM loads and stores a number as an integer
# where its bits are only copied or changed. What is left of one number after a shift, such as its
# sign, is none, but one of several numbers is. The same for an array of integers, if one of them has.
function holds_float_bits(@nospecialize(val::LLVM.Value))::Bool
    (isa(val, LLVM.Instruction) && holds_bits(val.value_type)) || return false
    part = isa(val.value_type, LLVM.ArrayType) ? val.value_type.element_type : val.value_type
    LLVM.width(part) in (16, 32, 64, 128) || return false
    dl = val.parent.parent.parent.datalayout
    first_step = (val, 0, Int(LLVM.storage_size(dl, val.value_type)), false)
    search = NumberSearch([first_step], Set{Tuple{LLVM.Value, Int, Int, Bool}}(), dl, 0)
    while !isempty(search.todo)
        cur, from, size, shifted = step = pop!(search.todo)
        step in search.seen && continue
        push!(search.seen, step)
        (search.looked += 1) > MAX_NUMBER_STEPS && return true
        if isa(cur.value_type, LLVM.PointerType)
            (isa(cur, LLVM.Instruction) || isa(cur, LLVM.Argument)) && gets_number!(search, cur, from, size, shifted) && return true
            continue
        end
        (holds_bits(cur.value_type) && isa(cur, LLVM.Instruction)) || continue
        if isa(cur, LLVM.BitCastInst)
            holds_number_at(dl, cur.operands[1].value_type, from, size, shifted) && return true
        elseif isa(cur, LLVM.ExtractValueInst)
            whole = cur.operands[1]
            at, _ = read_plan_aggregate_offset(dl, whole.value_type, read_plan_extract_indices(cur))
            push!(search.todo, (whole, at + from, size, shifted))
        elseif isa(cur, LLVM.InsertValueInst)
            whole, part = cur.operands
            at, _ = member_offset(dl, whole.value_type, value_indices(cur))
            len = Int(LLVM.storage_size(dl, part.value_type))
            add_part!(search, part, at, len, from, size, shifted)
            # Of the other value, what `part` does not replace.
            from < at && push!(search.todo, (whole, from, min(size, at - from), shifted))
            rest = max(from, at + len)
            rest < from + size && push!(search.todo, (whole, rest, from + size - rest, shifted))
        elseif isa(cur, LLVM.LoadInst)
            parts = loaded_parts(cur)
            holds_number_at(parts, from, size, shifted) && return true
            holds_integer_at(parts, from, size) && continue
            # Julia keeps a number in a stack slot, as an integer, that is used after a `try` and known before it.
            memory, at = constant_field_pointer(cur.operands[1])
            push!(search.todo, (memory, at + from, size, shifted))
        elseif isa(cur, BitStep)
            flips_sign(cur) && !shifted && return true
            shifted |= isa(cur, LLVM.LShrInst) || isa(cur, LLVM.TruncInst)
            add_operand_bits!(search, cur, from, size, shifted)
        end
    end
    return false
end

# Look at what the `size` bytes at `from` get from `part`, which has the `len` bytes at `at`.
function add_part!(
        search::NumberSearch, @nospecialize(part::LLVM.Value), at::Int, len::Int, from::Int, size::Int, shifted::Bool,
    )::Nothing
    start, stop = max(from, at), min(from + size, at + len)
    start < stop && push!(search.todo, (part, start - at, stop - start, shifted))
    return nothing
end

# Look at what the `size` bytes at `from` of what `step` computes get from its operands.
function add_operand_bits!(search::NumberSearch, step::LLVM.Instruction, from::Int, size::Int, shifted::Bool)::Nothing
    if !(isa(step, LLVM.LShrInst) || isa(step, LLVM.ShlInst))
        low, high = masked_bytes(step)
        for op in bit_operands(step)
            stop = min(high, Int(LLVM.storage_size(search.dl, op.value_type)), from + size)
            start = max(low, from)
            start < stop && push!(search.todo, (op, start, stop - start, shifted))
        end
        return nothing
    end
    op, amount = step.operands
    if isa(amount, LLVM.ConstantInt)
        by = isa(step, LLVM.LShrInst) ? convert(Int, amount) : -convert(Int, amount)
        low, high = max(8 * from + by, 0), min(8 * (from + size) + by, Int(LLVM.width(op.value_type)))
        # A number that has lost a bit is none.
        start, stop = shifted ? (cld(low, 8), fld(high, 8)) : (fld(low, 8), cld(high, 8))
        start < stop && push!(search.todo, (op, start, stop - start, shifted))
        return nothing
    end
    # A shift by an unknown number of bits leaves only a part of a number as large as the integer.
    len = Int(LLVM.storage_size(search.dl, op.value_type)) - Int(shifted)
    for start in 0:Int(shifted)
        len > 0 && push!(search.todo, (op, start, len, shifted))
    end
    return nothing
end

# The bytes that `step` keeps if it is an `and` with a constant: LLVM widens a part of an integer with one.
function masked_bytes(step::LLVM.Instruction)::Tuple{Int, Int}
    if isa(step, LLVM.AndInst) && LLVM.width(step.value_type) <= 64
        for op in step.operands
            isa(op, LLVM.ConstantInt) || continue
            mask = convert(UInt64, op)
            return trailing_zeros(mask) ÷ 8, cld(64 - leading_zeros(mask), 8)
        end
    end
    return 0, typemax(Int)
end

# Whether a value of type `ty` has a number in the `size` bytes at `from`. After a shift, only a whole number counts.
function holds_number_at(dl::LLVM.DataLayout, @nospecialize(ty::LLVM.LLVMType), from::Int, size::Int, shifted::Bool)::Bool
    if isa(ty, LLVM.StructType)
        for (i, member) in enumerate(ty.elements)
            at = Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i - 1))
            holds_number_at(dl, member, from - at, size, shifted) && return true
        end
        return false
    elseif isa(ty, LLVM.ArrayType) || isa(ty, LLVM.VectorType)
        member = ty.element_type
        stride = Int(LLVM.abi_size(dl, member))
        stride == 0 && return false
        for i in max(fld(from, stride), 0):min(fld(from + size - 1, stride), Int(ty.length) - 1)
            holds_number_at(dl, member, from - i * stride, size, shifted) && return true
        end
        return false
    end
    isa(ty, LLVM.FloatingPointType) || return false
    len = Int(LLVM.storage_size(dl, ty))
    return shifted ? from <= 0 && len <= from + size : from < len && from + size > 0
end

# Whether the function puts a number into the `size` bytes at `from` of the memory at `ptr`, such as a stack slot. What it
# stores there as integers, or copies from other memory, is looked at next.
function gets_number!(search::NumberSearch, @nospecialize(ptr::LLVM.Value), from::Int, size::Int, shifted::Bool)::Bool
    dl = search.dl
    for u in ptr.uses
        (search.looked += 1) > MAX_NUMBER_STEPS && return true
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            gets_number!(search, user, from, size, shifted) && return true
        elseif isa(user, LLVM.GetElementPtrInst)
            offset = constant_gep_offset(user)
            offset === nothing || gets_number!(search, user, from - offset, size, shifted) && return true
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr
            stored = user.operands[1]
            holds_number_at(dl, stored.value_type, from, size, shifted) && return true
            add_part!(search, stored, 0, Int(LLVM.storage_size(dl, stored.value_type)), from, size, shifted)
        elseif isa(user, LLVM.CallInst) && is_block_copy(user)
            user.arguments[1] == ptr || continue
            len = user.arguments[3]
            start, stop = max(from, 0), isa(len, LLVM.ConstantInt) ? min(from + size, convert(Int, len)) : from + size
            start < stop || continue
            holds_number_at(listed_parts(user), start, stop - start, shifted) && return true
            memory, at = constant_field_pointer(user.arguments[2])
            push!(search.todo, (memory, at + start, stop - start, shifted))
        elseif isa(user, LLVM.CallInst)
            ty = returned_type(user, ptr)
            ty === nothing || holds_number_at(dl, ty, from, size, shifted) && return true
        end
    end
    return false
end

# The type of what `call` returns in the memory at `ptr`, or `nothing`.
function returned_type(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Union{Nothing, LLVM.LLVMType}
    fn = call.called_operand
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        for attr in call_argument_attributes(call, i)
            ty = sret_attr_type(attr)
            if ty === nothing && is_string_attr(attr, "enzyme_sret") && isa(fn, LLVM.Function) && i <= length(fn.parameters)
                ty = sret_ty(fn, i, nothing, false)
            end
            ty === nothing || return ty
        end
    end
    return nothing
end

# Whether the integer `val` is taken for the bits of a number (`holds_float_bits`).
function taken_as_float(@nospecialize(val::LLVM.Value))::Bool
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[val]
    while !isempty(todo)
        cur = pop!(todo)
        (isa(cur.value_type, LLVM.IntegerType) && !(cur in seen)) || continue
        push!(seen, cur)
        for u in cur.uses
            user = u.user
            isa(user, LLVM.BitCastInst) && is_float_data(user.value_type) && return true
            isa(user, LLVM.StoreInst) && (moves_number(user) || moves_number(val)) && return true
            isa(user, BitStep) || continue
            flips_sign(user) && return true
            push!(todo, user)
        end
    end
    return false
end

# Whether `val`, computed from data loaded from the object at `at`, only goes back into the
# block it came from, as in `a[i] += x`. Unless something else reads that block, no such
# value leaves the object, and neither does a derivative. A comparison has no derivative.
# If `at` only says roughly where the data is, a read of what goes back is recorded there too.
# `stored` gets the stores that put it back, each with the place it goes to.
function only_fed_back(
        @nospecialize(val::LLVM.Value), at::StoragePath, paths::Dict{LLVM.Value, StoragePath},
        dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value},
        stored::Vector{Tuple{StoragePath, LLVM.StoreInst}},
    )::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        (user.parent in dead || isa(user, LLVM.FCmpInst) || isa(user, LLVM.ICmpInst)) && continue
        if isa(user, LLVM.StoreInst)
            into = get(paths, user.operands[2], nothing)
            (into !== nothing && same_path(whole_block(into), whole_block(at))) || return false
            push!(stored, (into, user))
        elseif isa(user, FloatStep) || isa(user, BitStep) || is_float_intrinsic(user) ||
                (isa(user, LLVM.BitCastInst) && !holds_pointer(user.value_type))
            only_fed_back(user, at, paths, dead, seen, stored) || return false
        else
            return false
        end
    end
    return true
end

# Whether a number that `load` reads may go through a phi into what `store` stores, so that it may be
# from an earlier round of a loop, in which the same address was another one. Such a phi is at the
# start of a loop that computes the address again. The phi of an inner loop, as in `s = v[j]; for k in
# 1:n; s += w[k]; end; v[j] = s`, comes after the address and has a number of the same round.
function leaves_round(load::LLVM.LoadInst, store::LLVM.StoreInst)::Bool
    address = load.operands[1]
    isa(address, LLVM.Instruction) || return false
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[store.operands[1]]
    while !isempty(todo)
        cur = pop!(todo)
        (isa(cur, LLVM.Instruction) && !(cur in seen)) || continue
        push!(seen, cur)
        isa(cur, LLVM.PHIInst) && may_follow(address, cur, after) && computed_from(cur, load) &&
            !comes_after_block(cur, address) && return true
        (isa(cur, LLVM.LoadInst) || isa(cur, LLVM.CallInst) && !is_float_intrinsic(cur)) && continue
        append!(todo, cur.operands)
    end
    return false
end

# Whether every way to the block of `later` goes through the block of `earlier`, another one.
function comes_after_block(later::LLVM.Instruction, earlier::LLVM.Instruction)::Bool
    later.parent == earlier.parent && return false
    @dispose tree = LLVM.DomTree(later.parent.parent) begin
        return LLVM.dominates(tree, earlier.parent, later.parent)
    end
end

# Whether the number `val` is computed from what `load` reads.
function computed_from(val::LLVM.Instruction, load::LLVM.LoadInst)::Bool
    seen = Set{LLVM.Value}()
    todo = LLVM.Value[val]
    while !isempty(todo)
        cur = pop!(todo)
        cur == load && return true
        (isa(cur, LLVM.Instruction) && !(cur in seen)) || continue
        push!(seen, cur)
        (isa(cur, LLVM.LoadInst) || isa(cur, LLVM.CallInst) && !is_float_intrinsic(cur)) && continue
        append!(todo, cur.operands)
    end
    return false
end

# Add to `moves` that numbers move from the place `from` to the place `to`.
function record_move!(moves::Vector{Tuple{StoragePath, StoragePath}}, from::StoragePath, to::StoragePath)::Nothing
    (in_own_block(from) || in_own_block(to)) && return nothing
    length(moves) >= MAX_STORAGE_PLACES && ((from, to) = (in_same_field(from), in_same_field(to)))
    for (known_from, known_to) in moves
        same_path(known_from, from) && same_path(known_to, to) && return nothing
    end
    push!(moves, (from, to))
    return nothing
end

# The places whose numbers `moves` puts into the place `at`, also by way of other places.
function moved_into(moves::Vector{Tuple{StoragePath, StoragePath}}, at::StoragePath)::Vector{StoragePath}
    found = StoragePath[]
    used = falses(length(moves))
    todo = StoragePath[at]
    while !isempty(todo)
        place = pop!(todo)
        for (i, (from, to)) in enumerate(moves)
            (used[i] || !same_place(to, place)) && continue
            used[i] = true
            push!(found, from)
            push!(todo, from)
        end
    end
    return found
end

# Whether `inst` calls an LLVM intrinsic that computes a number from numbers, such as `fma`.
function is_float_intrinsic(inst::LLVM.Instruction)::Bool
    (startswith(called_function_name(inst), "llvm.") && is_float_data(inst.value_type)) || return false
    for op in inst.arguments
        holds_pointer(op.value_type) && return false
    end
    return true
end

"""
    find_misuse!(use, any_order, summaries)

Put a store and a read that may see what it stored into `use.misused`, unless one is there
from a callee (`apply_callee_use!`), and with `summaries.copies_only` all stores that a read may
see without a copy into `use.late`. A read that always comes before the store sees the
data the caller passed, which is constant. With `any_order` nothing is known of the order.
"""
function find_misuse!(use::StorageUse, any_order::Bool, summaries::StorageSummaries)::Nothing
    stores = summaries.copies_only ? all_accesses(use.stores) : use.stores.found
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (reads, at_any_time) in ((use.lost, true), (use.reads, any_order))
        for (written, store) in stores, (read_at, read) in reads
            isempty(use.misused) || summaries.copies_only || return nothing
            may_overlap(written, read_at) || continue
            at_any_time || may_follow(read, store, after) || continue
            if may_miss(summaries, written, read_at)
                isempty(use.misused) && push!(use.misused, (store, read))
            elseif !kept_in_reshaped(written, read_at, any_order)
                !at_any_time && refills_view(summaries, written, store, read_at, read) && continue
                add_late!(use, store, true, in_reshaped(written) && in_view(written), summaries.dispatched ? read_at : written)
            end
        end
    end
    return nothing
end

# Whether the function may store a pointer after `call` where `held` says that the memory `slot` holds the object, or
# copy something into that memory.
function filled_after(
        @nospecialize(slot::LLVM.Value), held::Vector{Tuple{Int, StoragePath}}, call::LLVM.CallInst,
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    todo = LLVM.Value[slot]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.StoreInst)
                (user.operands[2] == ptr && holds_pointer(user.operands[1].value_type)) || continue
                _, off = constant_field_pointer(ptr)
                for (at, _) in held
                    offsets_overlap(at, off) && may_follow(user, call, after) && return true
                end
            elseif isa(user, LLVM.CallInst) && user != call && startswith(called_function_name(user), "llvm.mem")
                user.operands[1] == ptr && may_follow(user, call, after) && return true
            end
        end
    end
    return false
end

# Put a call that stores into the object through a stack slot and one that reads it through the same slot into
# `use.misused`, if the slot is filled again after the first one: `for i in 1:2; t = (d, q[i]); fill_first!(t); s += sum_first(t); end`.
# Each time, the object gets another shadow there beside the active data, and the slot holds only the last one. So what
# one round leaves for the next is lost, and the derivative of a call may find the shadow of a later round. Other walks
# count these shadows as one (`shares_rounds`).
function add_refilled_slots!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries,
    )::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (slot, held) in slots
        is_stack_slot(slot) || continue
        users = LLVM.CallInst[]
        calls_with!(users, slot)
        inners = StorageUse[]
        for call in users
            push!(inners, use_through_slot(call, slot, held, summaries))
        end
        for (writer, stores) in zip(users, inners)
            isempty(stores.stores.found) && continue
            has_other_active_operand(gutils, writer, Int[], summaries) || continue
            filled_after(slot, held, writer, after) || continue
            for (reader, reads) in zip(users, inners), (written, _) in stores.stores.found
                for (read_at, _) in Iterators.flatten((reads.reads, reads.lost))
                    may_overlap(written, read_at) || continue
                    push!(use.misused, (writer, reader))
                    return nothing
                end
            end
        end
    end
    return nothing
end

# Add the calls of functions with a body that get a pointer into the memory `slot` to `calls`.
function calls_with!(calls::Vector{LLVM.CallInst}, @nospecialize(slot::LLVM.Value))::Nothing
    todo = LLVM.Value[slot]
    while !isempty(todo)
        for u in pop!(todo).uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.CallInst)
                called = user.called_operand
                isa(called, LLVM.Function) && !isempty(called.blocks) && !(user in calls) && push!(calls, user)
            end
        end
    end
    return nothing
end

# What `call` does with the object that it gets through the memory `slot` alone, which holds it as `held` says.
function use_through_slot(
        call::LLVM.CallInst, @nospecialize(slot::LLVM.Value), held::Vector{Tuple{Int, StoragePath}}, summaries::StorageSummaries,
    )::StorageUse
    called = call.called_operand::LLVM.Function
    passed = Tuple{Int, Int, StoragePath}[]
    for (i, op) in enumerate(call.arguments)
        i <= length(called.parameters) || continue
        base, off = constant_field_pointer(op)
        base == slot || continue
        for (at, path) in held
            (at == ANY_OFFSET || at >= off) || continue
            push!(passed, (i, offset_from(at, off), StoragePath(path.fields, path.offset, path.deep)))
        end
    end
    isempty(passed) && return StorageUse()
    within = has_own_shadows(called) && summaries.bodies !== nothing ? summaries.bodies : summaries
    inner = callee_storage_use(called, Tuple{Int, StoragePath}[], passed, within)
    # Summarized already, further up, where the walk counts the object as lost.
    return inner === nothing ? StorageUse() : inner
end

# Two calls can each make a view of a fresh reshape, fill it and read it. The
# second call then reads its own numbers. Match the same local header and
# arguments, so a call with a different range cannot hide a lost derivative.
function refills_view(
        summaries::StorageSummaries, written::StoragePath, store::LLVM.Instruction,
        read_at::StoragePath, read::LLVM.Instruction,
    )::Bool
    (in_reshaped(written) && in_view(written) && in_reshaped(read_at) && in_view(read_at)) || return false
    (store isa LLVM.CallInst && read isa LLVM.CallInst && store != read) || return false
    header = reshaped_header(read_at)
    inner = get(summaries.refilled, header, 0)
    inner > 0 && get(summaries.copies, (read, inner), 0) == header || return false
    get(summaries.copies, (store, inner), 0) == reshaped_header(written) || return false
    return store.called_operand == read.called_operand && store.arguments == read.arguments
end

# Put a store in a round of a loop and a read in a later one into `use.misused`, if both go through
# views of the object made in their rounds, and the later round may write nothing through its view
# before that read, as in `for k in 1:2; v = vec(a); s += sum(v); fill!(view(v, 1:2), x[k]); end`.
# Only if both surely touch the same places in each round (`same_places`, `same_way`), and if nothing
# else may write into the object in between: `for k in 1:2; v = vec(a); fill!(v, 0); …` loses nothing.
function add_left_rounds!(
        use::StorageUse, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    stores = all_accesses(use.stores)
    makers = Dict{Int, Vector{LLVM.Instruction}}()
    guards = Dict{LLVM.Instruction, Union{Nothing, Set{LLVM.BasicBlock}}}()
    writers = others = nothing
    left = MAX_ROUND_PAIRS
    for (written, store) in stores, (read_at, read) in all_accesses(use.reads)
        (written.copy > 0 && written.copy == read_at.copy && read != store && same_place(written, read_at)) || continue
        (same_places(store, written) && same_places(read, read_at)) || continue
        (known_place(written) && known_place(read_at)) ||
            same_way(store, read, written.copy, paths, slots, summaries) || continue
        if writers === nothing
            writers = writers_into(paths, slots)
            others = copy(writers)
            for (_, active) in stores
                delete!(others, active)
            end
        end
        read in writers && continue
        found = get(makers, written.copy, nothing)
        if found === nothing
            found = makers[written.copy] = round_makers(summaries, store.parent.parent, written.copy)
            for maker in found
                delete!(others, maker)
            end
        end
        for maker in found
            may_follow(maker, store, after) && may_follow(read, maker, after) || continue
            (left -= 1) < 0 && return nothing
            (runs_between(store, maker, others) || runs_between(maker, read, others)) && continue
            haskey(guards, maker) || (guards[maker] = writing_loops(maker, writers))
            closed = guards[maker]
            closed === nothing && continue
            runs_after(maker, read, writers, closed) || continue
            push!(use.misused, (store, read))
            return nothing
        end
    end
    return nothing
end

# How many pairs of a store and a read in the rounds of loops are looked at in one function. An
# unrolled loop has one for each two of its rounds.
const MAX_ROUND_PAIRS = 64

# Whether `path` says which bytes of the object it is.
known_place(path::StoragePath)::Bool = !path.deep && path.offset != ANY_OFFSET && !(ANY_OFFSET in path.fields)

# Whether `store` and `read` get at copy `copy` of the object through the same memory, such as one
# view, or one of them through an array that the view of the other one is made of: then the places
# that they touch overlap. Two views of one array may be of different places.
function same_way(
        store::LLVM.Instruction, read::LLVM.Instruction, copy::Int, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Bool
    to = ways_into(store, copy, paths, slots, summaries)
    from = ways_into(read, copy, paths, slots, summaries)
    for a in to, b in from
        (a == b || holds_way(a, b, summaries) || holds_way(b, a, summaries)) && return true
    end
    return false
end

# The memory that `inst` gets which leads to copy `copy` of the object. An object that a round of a
# loop makes stands for those of the other rounds.
function ways_into(
        inst::LLVM.Instruction, copy::Int, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Vector{LLVM.Value}
    found = LLVM.Value[]
    called = isa(inst, LLVM.CallInst) ? inst.called_operand : nothing
    ops = collect(LLVM.Value, isa(inst, LLVM.CallInst) ? inst.arguments : inst.operands)
    for (i, op) in enumerate(ops)
        isa(op.value_type, LLVM.PointerType) || continue
        base, _ = constant_field_pointer(op)
        path = get(paths, op, nothing)
        leads = path !== nothing && path.copy == copy
        for (_, held) in get(slots, base, ())
            leads |= held.copy == copy
        end
        leads || continue
        push!(found, in_first_round(base, summaries))
        if i > 1 && isa(called, LLVM.Function) && i <= length(called.parameters) && gets_roots(called, i)
            # Each call has memory of its own for these pointers, but not for the view they belong to.
            push!(found, in_first_round(constant_field_pointer(ops[i - 1])[1], summaries))
        end
    end
    return found
end

in_first_round(@nospecialize(base::LLVM.Value), summaries::StorageSummaries)::LLVM.Value =
    isa(base, LLVM.CallInst) ? first_round(summaries, base) : base

# Whether the function stores the pointer `held` in the memory `holder`.
function holds_way(@nospecialize(holder::LLVM.Value), @nospecialize(held::LLVM.Value), summaries::StorageSummaries)::Bool
    todo = LLVM.Value[holder]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr && isa(user.operands[1].value_type, LLVM.PointerType)
                base, _ = constant_field_pointer(user.operands[1])
                in_first_round(base, summaries) == held && return true
            end
        end
    end
    return false
end

# Whether one of `others` may run after `from` and before `to`, each time without the other one of
# these two in between.
function runs_between(from::LLVM.Instruction, to::LLVM.Instruction, others::Set{LLVM.Instruction})::Bool
    before = Set{LLVM.Instruction}((from,))
    for other in met_until(from, to, others)
        runs_after(other, to, before, Set{LLVM.BasicBlock}()) && return true
    end
    return false
end

# Those of `others` that may run after `from` without `to` in between.
function met_until(from::LLVM.Instruction, to::LLVM.Instruction, others::Set{LLVM.Instruction})::Vector{LLVM.Instruction}
    found = LLVM.Instruction[]
    started = false
    for next in from.parent.instructions
        started && next == to && return found
        started && next in others && push!(found, next)
        started |= next == from
    end
    seen = Set{LLVM.BasicBlock}()
    todo = collect(LLVM.BasicBlock, from.parent.terminator.successors)
    while !isempty(todo)
        bb = pop!(todo)
        bb in seen && continue
        push!(seen, bb)
        stopped = false
        for next in bb.instructions
            if next == to || next == from
                stopped = true
                break
            end
            next in others && !(next in found) && push!(found, next)
        end
        stopped || append!(todo, bb.terminator.successors)
    end
    return found
end

# The instructions of `fn` that make copy `copy`: the copies of one instruction that LLVM left in
# the rounds of an unrolled loop, or one instruction in a loop.
function round_makers(summaries::StorageSummaries, fn::LLVM.Function, copy::Int)::Vector{LLVM.Instruction}
    makers = LLVM.Instruction[]
    for ((maker, _), tag) in summaries.copies
        (tag == copy && isa(maker, LLVM.Instruction) && maker.parent.parent == fn) || continue
        maker in makers || push!(makers, maker)
        maker_round = first_round(summaries, maker)
        for (other, original) in loop_rounds(summaries, fn)
            (original == maker_round && !(other in makers)) && push!(makers, other)
        end
    end
    return makers
end

# The instructions that may write into the object or a copy of it.
function writers_into(
        paths::Dict{LLVM.Value, StoragePath}, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Set{LLVM.Instruction}
    writers = Set{LLVM.Instruction}()
    todo = collect(LLVM.Value, keys(slots))
    # Memory that holds a pointer into the object, such as a view.
    holders = Set{LLVM.Value}(todo)
    append!(todo, keys(paths))
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        ptr = pop!(todo)
        holder = ptr in holders
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                holder && push!(holders, user)
                user in seen || push!(todo, user)
                push!(seen, user)
            elseif isa(user, LLVM.StoreInst)
                (holder || holds_pointer(user.operands[1].value_type)) || push!(writers, user)
            elseif isa(user, LLVM.CallInst)
                holder && startswith(called_function_name(user), "llvm.mem") && continue
                is_storage_neutral_call(called_function_name(user)) || only_reads(user, ptr) || push!(writers, user)
            end
        end
    end
    return writers
end

# The blocks before the loops that contain one of `writers` but not `maker`, or `nothing` if one of
# these loops can be reached in several ways. Such a loop counts as run: the test before it may only
# ask whether it has any rounds.
function writing_loops(maker::LLVM.Instruction, writers::Set{LLVM.Instruction})::Union{Nothing, Set{LLVM.BasicBlock}}
    fn = maker.parent.parent
    closed = Set{LLVM.BasicBlock}()
    @dispose tree = LLVM.DomTree(fn) begin
        for latch in fn.blocks, header in latch.terminator.successors
            LLVM.dominates(tree, header, latch) || continue
            blocks = natural_loop(header, latch)
            maker.parent in blocks && continue
            any_in(writers, blocks) || continue
            guard = loop_guard(header, blocks)
            guard === nothing && return nothing
            push!(closed, guard)
        end
    end
    return closed
end

# Whether `later` may run after `inst` without any of `stops` in between, and without leaving one of
# the blocks `closed`.
function runs_after(
        inst::LLVM.Instruction, later::LLVM.Instruction, stops::Set{LLVM.Instruction}, closed::Set{LLVM.BasicBlock},
    )::Bool
    started = false
    for next in inst.parent.instructions
        started && next == later && return true
        started && next in stops && return false
        started |= next == inst
    end
    inst.parent in closed && return false
    seen = Set{LLVM.BasicBlock}()
    todo = collect(LLVM.BasicBlock, inst.parent.terminator.successors)
    while !isempty(todo)
        bb = pop!(todo)
        bb in seen && continue
        push!(seen, bb)
        stopped = bb in closed
        for next in bb.instructions
            next == later && return true
            if next in stops || next == inst
                stopped = true
                break
            end
        end
        stopped || append!(todo, bb.terminator.successors)
    end
    return false
end

function any_in(insts::Set{LLVM.Instruction}, blocks::Set{LLVM.BasicBlock})::Bool
    for inst in insts
        inst.parent in blocks && return true
    end
    return false
end

# The last block with a choice before the loop `blocks`, if there is one way to the loop.
function loop_guard(header::LLVM.BasicBlock, blocks::Set{LLVM.BasicBlock})::Union{Nothing, LLVM.BasicBlock}
    outside = LLVM.BasicBlock[bb for bb in LLVM.predecessors(header) if !(bb in blocks)]
    while length(outside) == 1
        bb = only(outside)
        length(bb.terminator.successors) > 1 && return bb
        outside = collect(LLVM.BasicBlock, LLVM.predecessors(bb))
    end
    return nothing
end

function add_late!(use::StorageUse, store::LLVM.Instruction, outside::Bool, viewed::Bool, written::StoragePath)::Nothing
    known = get(use.late, store, (false, false))
    use.late[store] = (outside || known[1], viewed || known[2])
    places = get!(Vector{StoragePath}, use.late_at, store)
    written in places || push!(places, written)
    return nothing
end

# In `StorageUse.writers`, for a call that stores through a view of an array that `reshape` made.
const THROUGH_VIEW = -1
# There, for a call that gets the object's own pointers in a stack slot, as Julia passes a tuple from
# 1.12 on. The callee checks what it stores through that parameter, but only if libEnzyme takes the slot
# for constant. If not, the call is checked.
const IN_SLOT = -2
# There, for a call that may store through an operand that can also lead elsewhere. Neither the call nor the
# callee is checked for that store.
const UNCHECKED = -3
# There, for a call that gets the object's pointers in a stack slot, if nothing in the callee checks some of what it
# stores through them (`StorageUse.unchecked`). The call is checked if one of these stores is lost.
const UNCHECKED_BELOW = -4
# A possible write into an array that a helper returned, or through the parent of a view it returned. Keep this
# separate from UNCHECKED since another operand of the same call may still need a check.
const RETURNED_BUFFER = -5

# Whether the stack slot that `op` points to holds nothing but pointers that the function got in its
# arguments or loaded from there.
function holds_given(@nospecialize(op::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, dl::LLVM.DataLayout)::Bool
    slot, _ = constant_field_pointer(op)
    is_stack_slot(slot) || return false
    given = false
    for (_, _, val) in stored_values(slot, dl)
        holds_pointer(val.value_type) || continue
        path = get(paths, val, nothing)
        (path !== nothing && path.copy == 0 && !path.deep && !in_reshaped(path) && from_argument(val)) || return false
        given = true
    end
    return given
end

# Whether `val` is an argument, a part of one, or was loaded from what one points to.
function from_argument(@nospecialize(val::LLVM.Value))::Bool
    while !isa(val, LLVM.Argument)
        base, _ = constant_field_pointer(val)
        if isa(base, LLVM.LoadInst) || isa(base, LLVM.ExtractValueInst)
            val = base.operands[1]
        elseif base == val
            return false
        else
            val = base
        end
    end
    return true
end

# Whether all pointers into the object that the memory `op` points to holds go through such arrays.
function holds_view(@nospecialize(op::LLVM.Value), slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}})::Bool
    base, _ = constant_field_pointer(op)
    held = get(slots, base, nothing)
    held === nothing && return false
    for (_, path) in held
        in_reshaped(path) && in_view(path) || return false
    end
    return true
end

# Whether libEnzyme differentiates the body of `fn`: it has one, and no rule.
differentiates_body(@nospecialize(fn::LLVM.Value))::Bool =
    isa(fn, LLVM.Function) && !isempty(fn.blocks) && !haskey(fn.function_attributes, "enzyme_math")

# Drop the stores that are neither a dynamic call nor a call of a function with a body, whose stores are such calls.
function keep_dispatched!(stores::StorageAccesses)::Nothing
    for accesses in (stores.found, stores.repeats), i in length(accesses):-1:1
        store = accesses[i][2]
        is_dispatch(store) || isa(store, LLVM.CallInst) && differentiates_body(store.called_operand) || deleteat!(accesses, i)
    end
    return nothing
end

# Record that the method that the dynamic call `call` reaches may store into what is `below` the pointer into the
# object at `path`, which `call` gets at `positions`, if it gets anything that may be active. That pointer is at
# `from` in what these operands point to.
function hand_to_dispatch!(
        use::StorageUse, call::LLVM.CallInst, positions::Vector{Int}, path::StoragePath,
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, from::StoragePath = object_path(),
    )::Nothing
    first, _ = dynamic_call_operands(call)::Tuple{Int, Bool}
    # Not the operands in front, which say what is called.
    passed = Int[i - first + 1 for i in positions if i >= first]
    (isempty(passed) || !has_other_active_operand(gutils, call, positions, summaries)) && return nothing
    known = get!(Vector{Tuple{Int, StoragePath, StoragePath}}, use.dispatched, call)
    for i in passed
        (i, from, path) in known || push!(known, (i, from, path))
    end
    record_access!(use.stores, below(path), call)
    return nothing
end

# Where memory that holds the pointer `path` at byte `at` has that pointer.
place_in_memory(at::Int, path::StoragePath)::StoragePath =
    at == ANY_OFFSET ? below(object_path()) : StoragePath(pushfirst!(copy(path.via), at), 0, false)

# Record in `use.dispatched` where argument `i` of `call`, which is `op`, leads: to `path` or, if it is memory, to
# what that holds.
function note_operand!(
        use::StorageUse, call::LLVM.CallInst, i::Int, @nospecialize(op::LLVM.Value), path::Union{Nothing, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Nothing
    known = get!(Vector{Tuple{Int, StoragePath, StoragePath}}, use.dispatched, call)
    if path !== nothing
        entry = (i, object_path(), path)
        entry in known || push!(known, entry)
    end
    for (_, at, held) in held_through(i, op, slots)
        entry = (i, place_in_memory(at, held), held)
        entry in known || push!(known, entry)
    end
    return nothing
end

# The same for the dynamic calls that get the memory `slot`, such as the box of a tuple, which holds `held`.
function hand_slot_to_dispatch!(
        use::StorageUse, @nospecialize(slot::LLVM.Value), held::Vector{Tuple{Int, StoragePath}},
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, dead::Set{LLVM.BasicBlock},
    )::Nothing
    todo = LLVM.Value[slot]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
                push!(todo, user)
            elseif isa(user, LLVM.CallInst) && !(user.parent in dead)
                positions = Int[]
                for (i, op) in enumerate(user.arguments)
                    op == ptr && push!(positions, i)
                end
                isempty(positions) && continue
                note_rule_dispatch!(summaries, user, positions, true)
                (summaries.dispatched && is_dispatch(user)) || continue
                for (at, path) in held
                    hand_to_dispatch!(use, user, positions, path, gutils, summaries, place_in_memory(at, path))
                end
            end
        end
    end
    return nothing
end

# Record in `summaries.rule_dispatches` that `call` gets the object at `positions`, or memory that holds it `beside` other
# data.
function note_rule_dispatch!(summaries::StorageSummaries, call::LLVM.CallInst, positions::Vector{Int}, beside::Bool)::Nothing
    found = summaries.rule_dispatches
    (found !== nothing && summaries.rules == IN_RULE && may_change_in_rule(call, positions, beside)) && push!(found.calls, call)
    return nothing
end

# Record that the operands of `call` at `positions` lead to the object, which may come from an error that the program caught.
function note_held_types!(summaries::StorageSummaries, call::LLVM.CallInst, positions::Vector{Int})::Nothing
    found = summaries.rule_dispatches
    (found === nothing || isempty(found.held)) && return nothing
    for i in positions
        union!(get!(Vector{Type}, found.operands, (call, i)), found.held)
    end
    return nothing
end

# Record the type of the object that `val` points to, which a caught error may hold.
function note_held_type!(summaries::StorageSummaries, @nospecialize(val::LLVM.Value))::Nothing
    found = summaries.rule_dispatches
    found === nothing && return nothing
    T = abs_typeof(val, enzyme_context())[2]
    T !== nothing && isconcretetype(T) && !(T in found.held) && push!(found.held, T)
    return nothing
end

# Whether each argument through which the dynamic call `call` gets a pointer into the object leads there in any case.
function only_dispatches_object(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Bool
    for op in call.arguments
        isa(op.value_type, LLVM.PointerType) || continue
        if haskey(paths, op)
            only_in_object(op, paths, slots, summaries, Set{LLVM.Value}()) || return false
        elseif haskey(slots, first(constant_field_pointer(op)))
            in_own_memory(op, paths, slots, summaries, Set{LLVM.Value}()) || return false
        end
    end
    return true
end

# Fill `use.writers`.
function add_writers!(
        use::StorageUse, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Nothing
    known = Set{Tuple{LLVM.Instruction, Int, Bool}}(use.writers)
    for (written, store) in all_accesses(use.stores)
        written.copy == 0 || continue
        if summaries.dispatched && is_dispatch(store)
            only_dispatches_object(store, paths, slots, summaries) && add_writer!(use, known, (store, 0, false))
            continue
        end
        in_body = isa(store, LLVM.CallInst) && differentiates_body(store.called_operand)
        ops = isa(store, LLVM.CallInst) ? collect(store.arguments) : LLVM.Value[store.operands[2]]
        certain = false
        for (i, op) in enumerate(ops)
            path = get(paths, op, nothing)
            in_body && summaries.dispatched && note_operand!(use, store, i, op, path, slots)
            if in_body && path === nothing && writes_through(store, i, op, slots, summaries)
                if !in_own_memory(op, paths, slots, summaries, Set{LLVM.Value}())
                    position = UNCHECKED
                    if returned_parent_type(store, i, summaries) !== nothing
                        held = held_through(i, op, slots)
                        # The comparison covers the parent, not e.g. an array of indices.
                        all_parent = true
                        for (_, offset, _) in held
                            offset == 0 || (all_parent = false)
                        end
                        all_parent && (position = RETURNED_BUFFER)
                    end
                    add_writer!(use, known, (store, position, false))
                elseif holds_given(op, paths, store.parent.parent.parent.datalayout)
                    add_writer!(use, known, (store, i, true))
                    add_writer!(use, known, (store, IN_SLOT, false))
                    haskey(use.unchecked, (store, i)) ||
                        (use.unchecked[(store, i)] = unchecked_below(store, i, op, slots, summaries))
                    isempty(use.unchecked[(store, i)]) || add_writer!(use, known, (store, UNCHECKED_BELOW, false))
                else
                    # An array header or a view made here. In the callee it is no argument to check.
                    add_writer!(use, known, (store, holds_view(op, slots) ? THROUGH_VIEW : 0, false))
                end
            end
            # The derivative is not made from the body of a function with a rule, so its call is checked.
            bodies = summaries.bodies
            path === nothing && bodies !== nothing && summaries.rules == RULE_BODIES && calls_ruled(store) &&
                writes_through(store, i, op, slots, bodies) &&
                in_own_memory(op, paths, slots, summaries, Set{LLVM.Value}()) && add_writer!(use, known, (store, 0, false))
            (path !== nothing && path.copy == 0) || continue
            certain = only_in_object(op, paths, slots, summaries, Set{LLVM.Value}())
            in_body && !certain && may_store_through(store, i, summaries) &&
                add_writer!(use, known, (store, returned_array_type(store, i, summaries) === nothing ? UNCHECKED : RETURNED_BUFFER, false))
            if in_body && certain && (from_body(op) || summaries.rules == RULE_RESULTS && from_rule(op))
                # libEnzyme may not take what a call returns for constant in the callee, where
                # the argument it comes from is out of sight.
                add_writer!(use, known, (store, 0, false))
            elseif in_body
                certain && i <= length(store.called_operand.parameters) &&
                    add_writer!(use, known, (store, i, in_root(path)))
            elseif !certain
                break
            end
        end
        certain && !in_body && add_writer!(use, known, (store, 0, in_root(written)))
        # It may go into another array, such as one that a custom rule returns in some cases (`check_address!`).
        certain || !isa(store, LLVM.StoreInst) || add_writer!(use, known, (store, UNCHECKED, false))
    end
    return nothing
end

function add_writer!(
        use::StorageUse, known::Set{Tuple{LLVM.Instruction, Int, Bool}}, writer::Tuple{LLVM.Instruction, Int, Bool},
    )::Nothing
    writer in known && return nothing
    push!(known, writer)
    push!(use.writers, writer)
    return nothing
end

# Whether `val` points into what a call into a body returned.
function from_body(@nospecialize(val::LLVM.Value))::Bool
    base, _ = constant_field_pointer(val)
    return isa(base, LLVM.CallInst) && differentiates_body(base.called_operand)
end

# Whether `val` was reached through what a function with a custom rule returned. The array that `vec`
# makes of it on Julia 1.10 (`ARRAY_RESHAPES`) has the same shadow.
function from_rule(@nospecialize(val::LLVM.Value))::Bool
    base, _ = constant_field_pointer(val)
    while true
        if isa(base, LLVM.LoadInst)
            base, _ = constant_field_pointer(base.operands[1])
        elseif isa(base, LLVM.CallInst) && called_function_name(base) in ARRAY_RESHAPES && length(base.arguments) == 3
            base, _ = constant_field_pointer(base.arguments[2])
        else
            break
        end
    end
    return isa(base, LLVM.CallInst) && isa(base.called_operand, LLVM.Function) && has_own_shadows(base.called_operand)
end

# Whether `path` is in the root of the walk itself: no pointer was loaded on the way.
in_root(path::StoragePath)::Bool = isempty(path.fields) && !path.deep

# Whether `val`, which may point into the object, cannot point anywhere else: a phi or a
# select can also give another buffer. The check of mixed activity sees which one it is when
# the derivative runs.
function only_in_object(
        @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Bool
    val in seen && return true
    # Only `given_object` finds such an argument for `seen`.
    isa(val, LLVM.Argument) && !haskey(paths, val) && return false
    push!(seen, val)
    (isa(val, LLVM.PointerNull) || isa(val, LLVM.UndefValue)) && return true
    haskey(paths, val) || return false
    if isa(val, LLVM.PHIInst)
        for (incoming, _) in val.incoming
            only_in_object(incoming, paths, slots, summaries, seen) || return false
        end
        return true
    elseif isa(val, LLVM.SelectInst)
        return only_in_object(val.operands[2], paths, slots, summaries, seen) && only_in_object(val.operands[3], paths, slots, summaries, seen)
    elseif isa(val, LLVM.CallInst)
        isa(val.called_operand, LLVM.Function) || return false
        isempty(val.called_operand.blocks) || return returns_only_object(val, paths, slots, summaries, seen)
        # The other pointers it gets are a type and the size.
        called_function_name(val) in ARRAY_RESHAPES &&
            return only_in_object(val.arguments[2], paths, slots, summaries, seen)
        for op in val.arguments
            isa(op.value_type, LLVM.PointerType) && (only_in_object(op, paths, slots, summaries, seen) || return false)
        end
        return true
    elseif isa(val, LLVM.LoadInst) || isa(val, LLVM.GetElementPtrInst) || isa(val, LLVM.BitCastInst) ||
            isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.ExtractValueInst) || isa(val, LLVM.FreezeInst)
        if isa(val, LLVM.LoadInst)
            ptr = val.operands[1]
            base, _ = constant_field_pointer(ptr)
            # A helper can return a view of either the argument or its own allocation.
            # The slot that holds the returned reference is not itself part of the argument.
            # Do not revisit it as such after stores_only_object has marked it seen.
            is_stack_slot(base) && haskey(slots, base) && !haskey(paths, base) &&
                return in_own_memory(ptr, paths, slots, summaries, seen)
            in_own_memory(ptr, paths, slots, summaries, seen) && return true
        end
        return only_in_object(val.operands[1], paths, slots, summaries, seen)
    end
    # An argument, or the stack slot such an argument was put into.
    return isa(val, LLVM.Argument) || is_stack_slot(val)
end

# What is stored into the stack slot `slot`: the byte offset, the length and the value of each
# store. Empty if something else may be put there, such as by a call that gets the slot.
function stored_values(@nospecialize(slot::LLVM.Value), dl::LLVM.DataLayout)::Vector{Tuple{Int, Int, LLVM.Value}}
    stored = Tuple{Int, Int, LLVM.Value}[]
    add_stored_values!(stored, slot, 0, dl) || empty!(stored)
    return stored
end

# Add what is stored through `ptr`, which points to byte `offset` of a stack slot. Returns whether
# that is all that this pointer puts there.
function add_stored_values!(
        stored::Vector{Tuple{Int, Int, LLVM.Value}}, @nospecialize(ptr::LLVM.Value), offset::Int, dl::LLVM.DataLayout,
    )::Bool
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            add_stored_values!(stored, user, offset, dl) || return false
        elseif isa(user, LLVM.GetElementPtrInst)
            off = constant_gep_offset(user)
            if off === nothing
                is_only_loaded(user) || return false
            else
                add_stored_values!(stored, user, offset + off, dl) || return false
            end
        elseif isa(user, LLVM.StoreInst)
            val = user.operands[1]
            val == ptr && return false
            push!(stored, (offset, Int(LLVM.storage_size(dl, val.value_type)), val))
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            is_storage_neutral_call(nm) && continue
            # Clearing the slot stores no pointer.
            (startswith(nm, "llvm.memset.") || haskey(user.metadata, "enzyme_zerostack")) && continue
            called = user.called_operand
            isa(called, LLVM.Function) || return false
            for (i, op) in enumerate(user.arguments)
                op == ptr || continue
                i <= length(called.parameters) && is_readonly_parameter(user, called, i) || return false
            end
        elseif !(isa(user, LLVM.LoadInst) || isa(user, LLVM.ICmpInst))
            return false
        end
    end
    return true
end

# Whether nothing is done with the pointer `ptr` but loading from it.
function is_only_loaded(@nospecialize(ptr::LLVM.Value))::Bool
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.LoadInst) && continue
        (isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)) &&
            is_only_loaded(user) || return false
    end
    return true
end

# The pointers into the object that are `stored` in a stack slot beside the object, an argument passed
# by value that is spilled there: such as `t[2]` in a slot for `(t, 1, t[2])`. Each with its byte
# offset and where it points.
function pointers_beside_object(
        stored::Vector{Tuple{Int, Int, LLVM.Value}}, @nospecialize(slot::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
    )::Vector{Tuple{Int, StoragePath}}
    found = Tuple{Int, StoragePath}[]
    whole = get(paths, slot, nothing)
    (!isempty(stored) && whole !== nothing && same_path(whole, object_path()) && loads_pointers(slot)) || return found
    for (at, _, val) in stored
        isa(val.value_type, LLVM.PointerType) || continue
        to = get(paths, val, nothing)
        (to === nothing || to.copy != 0) && continue
        i = findfirst(==(at) ∘ first, found)
        i === nothing ? push!(found, (at, to)) : (found[i] = (at, merge_paths(found[i][2], to)))
    end
    # A pointer at its own place is part of the object.
    for i in length(found):-1:1
        at, to = found[i]
        !to.deep && to.offset == 0 && to.fields == [at] && deleteat!(found, i)
    end
    return found
end

# Whether what the stack slot behind `ptr` holds is only read by loads of one pointer or a number at a
# known place, and by calls into a body.
function loads_pointers(@nospecialize(ptr::LLVM.Value))::Bool
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            loads_pointers(user) || return false
        elseif isa(user, LLVM.GetElementPtrInst)
            (constant_gep_offset(user) !== nothing && loads_pointers(user)) || return false
        elseif isa(user, LLVM.LoadInst)
            (isa(user.value_type, LLVM.PointerType) || !holds_pointer(user.value_type)) || return false
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            is_storage_neutral_call(nm) || startswith(nm, "llvm.memset.") || haskey(user.metadata, "enzyme_zerostack") ||
                differentiates_body(user.called_operand) || return false
        elseif !(isa(user, LLVM.StoreInst) || isa(user, LLVM.ICmpInst))
            return false
        end
    end
    return true
end

# The same for the slot that `op`, an operand of a call, points to.
function pointers_beside_object(
        @nospecialize(op::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, dl::LLVM.DataLayout,
    )::Vector{Tuple{Int, StoragePath}}
    slot, _ = constant_field_pointer(op)
    (is_stack_slot(slot) && haskey(paths, slot)) || return Tuple{Int, StoragePath}[]
    return pointers_beside_object(stored_values(slot, dl), slot, paths)
end

# Walk the slots in `spilled` again beside whose object more is `known` now: a call that gets one was
# summarized without that.
function walk_beside_object!(
        todo::Vector{LLVM.Value}, known::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        spilled::Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}, paths::Dict{LLVM.Value, StoragePath},
    )::Nothing
    for (slot, stored) in spilled
        beside = pointers_beside_object(stored, slot, paths)
        beside == get(known, slot, ()) && continue
        isempty(beside) && !haskey(known, slot) && continue
        known[slot] = beside
        add_derived!(todo, slot, paths)
    end
    return nothing
end

# Add `ptr` and the pointers in `paths` that are casts of it or point into the same memory to `todo`.
function add_derived!(
        todo::Vector{LLVM.Value}, @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
    )::Nothing
    haskey(paths, ptr) || return nothing
    ptr in todo || push!(todo, ptr)
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            add_derived!(todo, user, paths)
        end
    end
    return nothing
end

# Where the pointer that `ld` loads from a slot in `spilled` leads, if it is one of these.
function pointer_beside_object(
        spilled::Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}, ld::LLVM.LoadInst, paths::Dict{LLVM.Value, StoragePath},
    )::Union{Nothing, StoragePath}
    (isempty(spilled) || !isa(ld.value_type, LLVM.PointerType)) && return nothing
    slot, offset = constant_field_pointer(ld.operands[1])
    haskey(spilled, slot) || return nothing
    for (at, to) in pointers_beside_object(spilled[slot], slot, paths)
        at == offset && return to
    end
    return nothing
end

loads_beside_object(
    spilled::Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}, ld::LLVM.LoadInst, paths::Dict{LLVM.Value, StoragePath},
)::Bool = pointer_beside_object(spilled, ld, paths) !== nothing

# Whether `store` puts such a pointer into such a slot. Then its loads there are followed, and what a
# call that gets the slot does with it is found in `through_beside`.
function put_beside_object(store::LLVM.StoreInst, paths::Dict{LLVM.Value, StoragePath}, dl::LLVM.DataLayout)::Bool
    _, offset = constant_field_pointer(store.operands[2])
    for (at, _) in pointers_beside_object(store.operands[2], paths, dl)
        at == offset && return true
    end
    return false
end

# Whether each place in `inner`, the summary of what a callee does with the object, is known well enough
# to tell what it reaches through the pointers that lie `beside` it (`through_beside`).
function tells_beside(inner::StorageUse, beside::Vector{Tuple{Int, StoragePath}})::Bool
    for accesses in (inner.stores, inner.reads, inner.loads, inner.lost), (at, _) in all_accesses(accesses)
        tells_beside(at, beside) || return false
    end
    inner.returned === nothing || tells_beside(inner.returned, beside) || return false
    for (_, at) in inner.returned_held
        tells_beside(at, beside) || return false
    end
    for (_, _, at, _) in inner.outputs
        tells_beside(at, beside) || return false
    end
    return true
end
function tells_beside(at::StoragePath, beside::Vector{Tuple{Int, StoragePath}})::Bool
    isempty(at.fields) && return true
    at.fields[1] == ANY_OFFSET && return false
    at.copy == 0 && return true
    for (offset, _) in beside
        at.fields[1] == offset && return false
    end
    return true
end

# The pointers beside the object in the slot that `op` points to, an operand of `call`, if what the callee
# does through them can be told from its summary `inner`. If not, or if it calls itself, what they
# point to counts as lost there. So it does if a function with a custom rule may read it and the walk leaves
# that out. It also does if the callee moves numbers within the object: what it stores through these pointers
# is followed, but a number that it stores through one of two pointers to an array and moves on through the
# other is not compared with what it reads (`late_beside!`).
function followed_beside!(
        use::StorageUse, call::LLVM.CallInst, @nospecialize(op::LLVM.Value), inner::StorageUse,
        paths::Dict{LLVM.Value, StoragePath}, summaries::StorageSummaries, dl::LLVM.DataLayout,
    )::Vector{Tuple{Int, StoragePath}}
    beside = pointers_beside_object(op, paths, dl)
    isempty(beside) && return beside
    called = call.called_operand::LLVM.Function
    bodies = summaries.bodies
    told = tells_beside(inner, beside) && !(called in summaries.recursive) &&
        !(bodies !== nothing && walked_body(called, bodies) in bodies.recursive) &&
        (summaries.rules in (RULES_FOLLOWED, RULE_BODIES, IN_RULE) || !reaches_rule(called))
    told && isempty(inner.fed_back) && return beside
    lose_beside!(use, call, beside)
    return told ? beside : Tuple{Int, StoragePath}[]
end

# Whether `fn` or a function that it calls calls one with a custom rule (`has_own_shadows`).
function reaches_rule(fn::LLVM.Function)::Bool
    seen = Set{LLVM.Function}((fn,))
    todo = LLVM.Function[fn]
    while !isempty(todo)
        cur = pop!(todo)
        has_own_shadows(cur) && return true
        for bb in cur.blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            called = inst.called_operand
            (isa(called, LLVM.Function) && !(called in seen)) || continue
            push!(seen, called)
            push!(todo, called)
        end
    end
    return false
end

function lose_beside!(use::StorageUse, call::LLVM.CallInst, beside::Vector{Tuple{Int, StoragePath}})::Nothing
    for (_, to) in beside
        record_lost!(use, below(to), call)
    end
    return nothing
end

# The place `at`, which a callee reaches from the object, or from a pointer that lies `beside` it.
function through_beside(at::StoragePath, beside::Vector{Tuple{Int, StoragePath}})::StoragePath
    (isempty(beside) || at.copy != 0 || isempty(at.fields)) && return at
    for (offset, to) in beside
        at.fields[1] == offset && return extend_path(to, with_via(StoragePath(at, at.fields[2:end], at.offset, at.deep), at.via))
    end
    return at
end

# Whether `ld` loads from a part of a stack slot in `spilled` where only values were stored that
# do not point into the object, as far as `paths` says yet.
function loads_other_data(
        spilled::Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}, ld::LLVM.LoadInst,
        paths::Dict{LLVM.Value, StoragePath}, dl::LLVM.DataLayout,
    )::Bool
    isempty(spilled) && return false
    slot, offset = constant_field_pointer(ld.operands[1])
    haskey(spilled, slot) || return false
    len = Int(LLVM.storage_size(dl, ld.value_type))
    other = false
    for (at, size, val) in spilled[slot]
        (at < offset + len && offset < at + size) || continue
        while true
            haskey(paths, val) && return false
            isa(val, LLVM.ExtractValueInst) || break
            val = val.operands[1]
        end
        other |= !isa(val, LLVM.Constant)
    end
    return other
end

# What a load in `passed_over` gets may turn out to point into the object while the walk goes on.
# Then its pointer is walked again.
function walk_passed_over!(
        todo::Vector{LLVM.Value}, passed_over::Vector{Tuple{LLVM.LoadInst, LLVM.Value}},
        spilled::Dict{LLVM.Value, Vector{Tuple{Int, Int, LLVM.Value}}}, paths::Dict{LLVM.Value, StoragePath},
        dl::LLVM.DataLayout,
    )::Nothing
    for i in length(passed_over):-1:1
        ld, ptr = passed_over[i]
        loads_other_data(spilled, ld, paths, dl) && continue
        deleteat!(passed_over, i)
        ptr in todo || push!(todo, ptr)
    end
    return nothing
end

# The parameters of the function that `call` calls which point into the object.
function given_parameters(call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath})::Vector{LLVM.Value}
    given = LLVM.Value[]
    for (param, op) in zip((call.called_operand::LLVM.Function).parameters, call.arguments)
        haskey(paths, op) && push!(given, param)
    end
    return given
end

# Whether `call`, a call into a body, can only return a pointer into the object it gets, such as
# the array that a helper returns after `vec` of it, or the one that it takes from a tuple.
function returns_only_object(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Bool
    called = call.called_operand::LLVM.Function
    gets = given_object(call, 0, paths, slots, summaries, seen)
    gets === nothing && return false
    given, given_memory, known = gets
    # A call of the function within itself returns what the other ways to return give.
    called in seen && return true
    push!(seen, called)
    union!(seen, known)
    inner = Dict{LLVM.Value, StoragePath}()
    summaries = without_writers(summaries)
    held = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    storage_use(given, given_memory, called, nothing, summaries, inner, false, held)
    values = returned_values(called)
    only = !isempty(values)
    for val in values
        only = only && only_in_object(val, inner, held, summaries, seen)
    end
    delete!(seen, called)
    setdiff!(seen, known)
    return only
end

# Whether `ptr` points to memory that this function or one it calls made, such as the array that
# `reshape` returns or a view, and that holds a pointer into the object, and no other pointer or
# number.
function in_own_memory(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Bool
    isa(ptr.value_type, LLVM.PointerType) || return false
    base, _ = constant_field_pointer(ptr)
    haskey(slots, base) || return false
    todo = LLVM.Value[base]
    met = Set{LLVM.Value}(todo)
    while !isempty(todo)
        memory = pop!(todo)
        # Memory that the function gets, which `given_object` has looked at.
        isa(memory, LLVM.Argument) && memory in seen && continue
        (is_stack_slot(memory) || is_own_object(memory, paths, slots, summaries, 0, seen)) || return false
        holds_only_object(memory, paths, Set{LLVM.Value}(), slots, summaries.direct) || return false
        stores_only_object(memory, paths, slots, summaries, seen) || return false
        # A view holds the array that `vec` made.
        add_held_memory!(todo, met, memory, paths, slots)
    end
    return true
end

# `known`, where the pointer `at` bytes into the memory `slot` leads, as `call` finds it there. The rounds
# of a loop that LLVM unrolled put an array that `reshape` made for each of them there, one after the other, and
# `known` stands for all of them. `nothing` if what was stored last is no pointer into the object, or
# is not known to be one yet: then the walk looks at `call` again.
function held_by_call(
        call::LLVM.CallInst, @nospecialize(slot::LLVM.Value), at::Int, known::StoragePath, fn::LLVM.Function,
        paths::Dict{LLVM.Value, StoragePath}, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Union{Nothing, StoragePath}
    (in_reshaped(known) && at != ANY_OFFSET && is_stack_slot(slot)) || return known
    stored = last_stored(call, slot, at, fn.parent.datalayout)
    stored === nothing && return known
    haskey(paths, stored) && isempty(known.via) && return paths[stored]
    holder, from = constant_field_pointer(stored)
    from == ANY_OFFSET && return known
    for (inside, path) in get(slots, holder, ())
        (inside == ANY_OFFSET || 0 <= from <= inside) || continue
        via = pushfirst!(copy(path.via), offset_from(inside, from))
        via == known.via && return in_other_memory(with_via(path, via), fn, slots)
    end
    return nothing
end

# The pointer that the block of `inst` stored last before it `at` bytes into the stack slot `slot`, or `nothing`
# if there is none, or if something else may have been put there since.
function last_stored(
        inst::LLVM.Instruction, @nospecialize(slot::LLVM.Value), at::Int, dl::LLVM.DataLayout,
    )::Union{Nothing, LLVM.Value}
    isempty(stored_values(slot, dl)) && return nothing
    last = nothing
    for cur in inst.parent.instructions
        cur == inst && return last
        isa(cur, LLVM.StoreInst) || continue
        base, offset = constant_field_pointer(cur.operands[2])
        base == slot || continue
        val = cur.operands[1]
        size = Int(LLVM.storage_size(dl, val.value_type))
        if offset == at && isa(val.value_type, LLVM.PointerType)
            last = val
        elseif offset == ANY_OFFSET || (offset < at + sizeof(Ptr{Cvoid}) && at < offset + size)
            last = nothing
        end
    end
    return nothing
end

# Add to `todo` the memory in `slots` whose address is stored in the memory `holder`.
function add_held_memory!(
        todo::Vector{LLVM.Value}, met::Set{LLVM.Value}, @nospecialize(holder::LLVM.Value),
        paths::Dict{LLVM.Value, StoragePath}, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Nothing
    for u in holder.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            add_held_memory!(todo, met, user, paths, slots)
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == holder
            stored = user.operands[1]
            (isa(stored.value_type, LLVM.PointerType) && !haskey(paths, stored)) || continue
            held, _ = constant_field_pointer(stored)
            (haskey(slots, held) && !(held in met)) || continue
            push!(met, held)
            push!(todo, held)
        end
    end
    return nothing
end

# Whether `val` is an object made in this function, or in one that it calls and that returns it,
# around the data of the object: the array that `reshape` returns, which has a rule from Julia
# 1.11 on, is one.
function is_own_object(
        @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        depth::Int, seen::Set{LLVM.Value},
    )::Bool
    is_fresh_object(val) && return holds_only_object(val, paths, Set{LLVM.Value}(), slots, summaries.direct)
    reshaped = reshaped_array(val)
    if reshaped !== nothing
        source = reshaped.source
        haskey(paths, source) && return only_in_object(source, paths, slots, summaries, seen)
        return in_own_memory(source, paths, slots, summaries, seen)
    end
    (isa(val, LLVM.CallInst) && differentiates_body(val.called_operand) && depth < MAX_CALLER_DEPTH) || return false
    called = val.called_operand::LLVM.Function
    given = given_parameters(val, paths)
    # A function that is asked about already, further up, returns what it gets from itself.
    (isempty(given) || called in seen) && return false
    push!(seen, called)
    inner = Dict{LLVM.Value, StoragePath}()
    summaries = without_writers(summaries)
    held = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    storage_use(given, called, nothing, summaries, inner, held)
    values = returned_values(called)
    own = !isempty(values)
    for returned in values
        base, _ = constant_field_pointer(returned)
        own = own && is_own_object(base, inner, held, summaries, depth + 1, seen)
    end
    delete!(seen, called)
    return own
end

# For a walk that only asks where pointers lead: filling `writers` again would ask the same.
without_writers(summaries::StorageSummaries)::StorageSummaries =
    summaries.copies_only ? StorageSummaries(true; summaries.rules, summaries.pass) : summaries

# Whether the body that `call` calls may store through its parameter number `i`.
function may_store_through(call::LLVM.CallInst, i::Int, summaries::StorageSummaries)::Bool
    called = call.called_operand::LLVM.Function
    i <= length(called.parameters) || return true
    use = callee_storage_use(called, Tuple{Int, StoragePath}[(i, object_path())], Tuple{Int, Int, StoragePath}[], summaries)
    return use === nothing || !isempty(use.stores)
end

# The places of what `call` stores into the object through its operand `op`, number `i`, that is not checked
# where it happens (`add_late_stores!`), as it may go through another argument instead.
function unchecked_below(
        call::LLVM.CallInst, i::Int, @nospecialize(op::LLVM.Value),
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Vector{StoragePath}
    called = call.called_operand::LLVM.Function
    use = callee_storage_use(called, Tuple{Int, StoragePath}[], held_through(i, op, slots), summaries)
    given = callee_storage_use(called, Tuple{Int, StoragePath}[(i, object_path())], Tuple{Int, Int, StoragePath}[], summaries)
    (use === nothing || given === nothing) && return StoragePath[below(object_path())]
    places = StoragePath[]
    checked = Dict{LLVM.Instruction, Bool}()
    for (written, store) in all_accesses(use.stores)
        written.copy == 0 || continue
        haskey(checked, store) ||
            (checked[store] = checks_store(called.parameters[i], given, store, summaries, Set{Tuple{LLVM.Function, Int}}()))
        checked[store] || written in places || push!(places, written)
    end
    return places
end

# Whether `store`, which a function does with the parameter that `use` is about, is checked there or in a
# function that it calls. `seen` are the parameters asked about on the way: a no for one is a no for `store`.
function checks_store(
        param::LLVM.Argument, use::StorageUse, store::LLVM.Instruction, summaries::StorageSummaries, seen::Set{Tuple{LLVM.Function, Int}},
    )::Bool
    checked = false
    for (writer, position, _) in use.writers
        (writer == store && position != IN_SLOT) || continue
        position == UNCHECKED && return false
        if position == RETURNED_BUFFER
            # A caller that packs the references in a stack slot can leave
            # this write to the callee only if it can check every field.
            found = false
            for (at, inst) in all_accesses(use.stores)
                (inst == store && at.copy == 0) || continue
                itself_type(param) === nothing && view_buffer_field(param, at) === nothing && return false
                found = true
            end
            found || return false
        end
        # What goes through a stack slot is settled at the call (`UNCHECKED_BELOW`).
        position <= 0 || haskey(use.unchecked, (store, position)) ||
            checks_through(store, position, summaries, seen) || return false
        checked = true
    end
    return checked
end

# The same for all that `call` stores through its parameter number `i`.
function checks_through(
        call::LLVM.CallInst, i::Int, summaries::StorageSummaries, seen::Set{Tuple{LLVM.Function, Int}},
    )::Bool
    called = call.called_operand::LLVM.Function
    (called, i) in seen && return true
    push!(seen, (called, i))
    use = callee_storage_use(called, Tuple{Int, StoragePath}[(i, object_path())], Tuple{Int, Int, StoragePath}[], summaries)
    use === nothing && return false
    asked = Set{LLVM.Instruction}()
    for (written, store) in all_accesses(use.stores)
        (written.copy == 0 && !(store in asked)) || continue
        push!(asked, store)
        checks_store(called.parameters[i], use, store, summaries, seen) || return false
    end
    return true
end

# The places `places`, and those that the function `use` is about moves a number there from.
function with_sources(use::StorageUse, places::Vector{StoragePath})::Vector{StoragePath}
    found = copy(places)
    for place in places, from in moved_into(use.fed_back, place)
        from in found || push!(found, from)
    end
    return found
end

# Where a function that `use` is about may leave a number that is read at one of `places`: there, where it moves such a
# number from, and what it does with the object out of sight, which may read it at any time.
function lost_places(use::StorageUse, places::Vector{StoragePath})::Vector{StoragePath}
    found = with_sources(use, places)
    for (at, _) in use.lost
        at in found || push!(found, at)
    end
    return found
end

# Whether one of the places `lost` may be one that no function further down checks for `call`.
function loses_unchecked(use::StorageUse, call::LLVM.CallInst, lost::Vector{StoragePath})::Bool
    for i in eachindex(call.arguments)
        haskey(use.unchecked, (call, i)) || continue
        for place in use.unchecked[(call, i)], other in lost
            same_place(place, other) && return true
        end
    end
    return false
end

# The pointers into the object in the memory that operand `op` of a call, number `i`, points to, as
# `callee_storage_use` gets them.
function held_through(
        i::Int, @nospecialize(op::LLVM.Value), slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Vector{Tuple{Int, Int, StoragePath}}
    base, off = constant_field_pointer(op)
    held = Tuple{Int, Int, StoragePath}[]
    for (at, path) in get(slots, base, ())
        (at == ANY_OFFSET || at >= off) && push!(held, (i, offset_from(at, off), path))
    end
    return held
end

# Whether `call` may store into the object through its operand `op`, number `i`, which points to
# memory that holds pointers into it.
function writes_through(
        call::LLVM.CallInst, i::Int, @nospecialize(op::LLVM.Value),
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Bool
    called = call.called_operand::LLVM.Function
    i <= length(called.parameters) || return false
    held = held_through(i, op, slots)
    isempty(held) && return false
    use = callee_storage_use(called, Tuple{Int, StoragePath}[], held, summaries)
    return use === nothing || !isempty(use.stores)
end

# The number of the operand through which `call` gets `ptr` as memory for what the function
# returns, or 0: that is the first (`sret`), or the second, for the references in the value
# (`enzymejl_returnRoots`). From Julia 1.13 on, a function that gets such a value reads the
# references from there.
function result_memory(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Int
    fn = call.called_operand
    isa(fn, LLVM.Function) || return 0
    for i in 1:min(2, length(call.arguments), length(fn.parameters))
        call.arguments[i] == ptr || continue
        attrs = fn.parameter_attributes[i]
        # The references in an argument are marked, too (`enzymejl_rooted_typ`), and are no result.
        filled = haskey(attrs, "enzymejl_returnRoots") ||
            i == 1 && !gets_roots(fn, i) && any(is_sret_like_attr, collect(attrs))
        filled && return i
    end
    return 0
end

# Whether no pointer that the memory `ptr` holds or was made from may be to another buffer.
function stores_only_object(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Bool
    ptr in seen && return true
    push!(seen, ptr)
    if isa(ptr, LLVM.CallInst) && !is_fresh_object(ptr)
        for op in ptr.arguments
            haskey(paths, op) && !only_in_object(op, paths, slots, summaries, seen) && return false
        end
    end
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            stores_only_object(user, paths, slots, summaries, seen) || return false
        elseif isa(user, LLVM.StoreInst)
            stored = user.operands[1]
            (stored != ptr && haskey(paths, stored)) || continue
            # No derivative is stored through a list of indices, wherever that is.
            made_inactive(stored) && continue
            only_in_object(stored, paths, slots, summaries, seen) || return false
        elseif isa(user, LLVM.CallInst) && result_memory(user, ptr) != 0
            fills_only_with_object(user, result_memory(user, ptr), paths, slots, summaries, seen) || return false
        elseif isa(user, LLVM.CallInst) && startswith(called_function_name(user), "llvm.mem") && user.operands[1] == ptr
            source, _ = constant_field_pointer(user.operands[2])
            is_stack_slot(source) && !stores_only_object(source, paths, slots, summaries, seen) && return false
        end
    end
    return true
end

# Whether every pointer that `call` puts into the memory for its result that it gets as operand
# `i` (`result_memory`) is one into the object it gets, as in a function that returns a view of
# its argument.
function fills_only_with_object(
        call::LLVM.CallInst, i::Int, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Bool
    called = call.called_operand::LLVM.Function
    (differentiates_body(called) && !(called in seen)) || return false
    gets = given_object(call, i, paths, slots, summaries, seen)
    gets === nothing && return false
    given, given_memory, known = gets
    push!(seen, called)
    union!(seen, known)
    inner = Dict{LLVM.Value, StoragePath}()
    summaries = without_writers(summaries)
    held = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    storage_use(given, given_memory, called, nothing, summaries, inner, false, held)
    result = called.parameters[i]
    only = (i == 1 ? holds_only_object(result, inner) : holds_object_apart(result, inner)) &&
        stores_only_object(result, inner, held, summaries, seen)
    delete!(seen, called)
    setdiff!(seen, known)
    return only
end

# The parameters of the function that `call` calls which point into the object and those that point
# to memory which holds such a pointer, but for number `skip`, and of the latter those whose memory
# holds no other pointer in the same place. `nothing` if there are none, or if one of the first may
# point elsewhere.
function given_object(
        call::LLVM.CallInst, skip::Int, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
        seen::Set{LLVM.Value},
    )::Union{Nothing, Tuple{Vector{Tuple{LLVM.Value, StoragePath}}, Vector{Tuple{LLVM.Value, Int, StoragePath}}, Vector{LLVM.Value}}}
    called = call.called_operand::LLVM.Function
    direct, reached = reaching_operands(call, paths, slots, summaries)
    given = Tuple{LLVM.Value, StoragePath}[]
    for (j, _) in direct
        only_in_object(call.arguments[j], paths, slots, summaries, seen) || return nothing
        push!(given, (called.parameters[j], object_path()))
    end
    # A tuple or an object that holds the array is passed as memory. If that may hold another
    # array in the same place, what `call` takes from there may be either.
    given_memory = Tuple{LLVM.Value, Int, StoragePath}[]
    known = LLVM.Value[]
    looked_at = Set{Int}()
    inside = call.parent.parent in seen
    for (j, at, _) in reached
        j == skip && continue
        push!(given_memory, (called.parameters[j], at, object_path()))
        j in looked_at && continue
        push!(looked_at, j)
        memory, _ = constant_field_pointer(call.arguments[j])
        # What an argument of this function holds is up to its callers. One of them asks if this
        # is `inside` another such walk.
        clean = isa(memory, LLVM.Argument) ? !inside || memory in seen :
            holds_object_apart(memory, paths) && stores_only_object(memory, paths, slots, summaries, seen)
        clean && push!(known, called.parameters[j])
    end
    isempty(given) && isempty(given_memory) && return nothing
    return given, given_memory, known
end

# Whether no place of the memory `ptr` gets both a pointer in `paths` and another one. A view of
# an array can also refer to a vector of indices, and an object can hold a number beside an
# array: these are elsewhere.
function holds_object_apart(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    ptr in seen && return true
    push!(seen, ptr)
    places = Dict{Int, Bool}()
    todo = LLVM.Value[ptr]
    while !isempty(todo)
        cur = pop!(todo)
        for u in cur.uses
            user = u.user
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
                push!(todo, user)
            elseif isa(user, LLVM.StoreInst)
                stored = user.operands[1]
                (stored == cur || isa(stored, LLVM.Constant) || !holds_pointer(stored.value_type)) && continue
                base, at = constant_field_pointer(user.operands[2])
                in_object = haskey(paths, stored)
                (base == ptr && get!(places, at, in_object) == in_object) || return false
            elseif isa(user, LLVM.CallInst) && user.operands[1] == cur
                nm = called_function_name(user)
                (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) || continue
                source, _ = constant_field_pointer(user.operands[2])
                isa(source, LLVM.Argument) || is_stack_slot(source) && holds_object_apart(source, paths, seen) || return false
            end
        end
    end
    return true
end

# Whether `later` may run after `earlier` in the same call of their function. `after` keeps
# the blocks that may run after a block.
function may_follow(
        later::LLVM.Instruction, earlier::LLVM.Instruction,
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    from = earlier.parent
    later != earlier && later.parent == from && comes_before(earlier, later) && return true
    reached = get(after, from, nothing)
    if reached === nothing
        reached = Set{LLVM.BasicBlock}()
        todo = LLVM.BasicBlock[from]
        while !isempty(todo)
            for bb in pop!(todo).terminator.successors
                bb in reached && continue
                push!(reached, bb)
                push!(todo, bb)
            end
        end
        after[from] = reached
    end
    return later.parent in reached
end

# A block of an object with more pointers than this is not followed into other memory.
const MAX_BLOCK_POINTERS = 64

# The size of the block that `copy`, a `memcpy` or `memmove`, takes from `ptr` if it may hold pointers, or 0.
function copied_block(copy::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), dead::Set{LLVM.BasicBlock})::Int
    nm = called_function_name(copy)
    startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.") || return 0
    (copy.operands[2] == ptr && isa(copy.arguments[3], LLVM.ConstantInt)) || return 0
    size = convert(Int, copy.arguments[3])
    sizeof(Int) <= size <= MAX_BLOCK_POINTERS * sizeof(Int) || return 0
    return copies_integers(copy, dead, Set{LLVM.Value}()) ? 0 : size
end

# Pairs of kinds and byte offsets from the Julia layout of what `copy` moves (`memtransfer_truetype`).
function copy_entries(copy::LLVM.CallInst)
    haskey(copy.metadata, "enzyme_truetype") || return ()
    types = copy.metadata["enzyme_truetype"]
    return types isa LLVM.MDNode ? types.operands : ()
end

# Whether that layout says that the word at byte `at` is no pointer, such as the size of an array.
function moves_no_pointer(copy::LLVM.CallInst, at::Int)::Bool
    entries = copy_entries(copy)
    for i in 1:2:(length(entries) - 1)
        kind, offset = entries[i], entries[i + 1]
        (isa(kind, LLVM.MDString) && isa(offset, LLVM.ConstantAsMetadata)) || return false
        convert(Int, LLVM.Value(offset)::LLVM.ConstantInt) == at || continue
        name = convert(String, kind)
        return name == "Integer" || startswith(name, "Float@")
    end
    return false
end

# Record in `slots` that the memory that `copy` fills holds what the object has in the `size` bytes at `path`. A helper
# gets a tuple by its address, and copies it at once into an object that it makes. What of it is no pointer is not
# followed from there.
function hold_block!(
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, block_slots::Set{LLVM.Value},
        paths::Dict{LLVM.Value, StoragePath}, path::StoragePath, copy::LLVM.CallInst, size::Int,
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, summary::Bool,
    )::Nothing
    base, at = constant_field_pointer(copy.operands[1])
    (is_fresh_object(base) || is_stack_slot(base)) && !haskey(paths, base) && at != ANY_OFFSET || return nothing
    follows = follows_holder(base, paths, gutils, summaries, summary)
    follows || has_shadow_beside(gutils, summaries) || return nothing
    only_blocks = !haskey(slots, base)
    for word in 0:sizeof(Int):(size - sizeof(Int))
        # A size read from the copy is no read of the elements.
        moves_no_pointer(copy, word) && continue
        only_blocks && push!(block_slots, base)
        field = StoragePath(path, add_field(path.fields, path.offset + word), 0, false)
        hold!(slots, base, at + word, follows ? field : beside_active(summaries, copy, field))
    end
    return nothing
end

# Whether a walk follows the pointers into the object that `fn` stores in memory `base` as
# pointers to the object itself: a stack slot, or an object it allocates, such as the second
# array that `reshape` builds around the same elements (from Julia 1.11 on it is a function
# that does so). If `base` holds active data too, it has a shadow, and so does the object in
# there: what is written and read through `base` keeps its derivative. A summary has no
# activity analysis and asks whether `base` may hold anything but the object and numbers that
# carry no derivative. For an object without a shadow (`StorageSummaries.direct`), all of them
# are followed before there is an activity analysis (`mark_constant_storage!`). Any other walk
# follows the rest, and objects that `fn` gets, as memory where the object has a shadow of its
# own (`beside_active`).
# Without a shadow, `gutils` tells whether the object goes into memory with one: then this holds
# (`has_shadow_beside`), and the walk follows it there in the same way. With `copies_only` a walk
# has to find the stores again that are checked right before they happen. `slots` is given for the
# address of a header, which libEnzyme takes for active if `reshape` made it, and so the view or the
# list of pointers that it is put into. The same holds for what a function with a custom rule returns,
# which a walk with `RULE_RESULTS` follows.
function follows_holder(
        @nospecialize(base::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, summary::Bool,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}} = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(),
    )::Bool
    summaries.direct || return is_fresh_object(base) && holds_only_object(base, paths)
    summaries.rules == IN_RULE && return is_stack_slot(base) || is_made_memory(base)
    if gutils !== nothing
        is_constant_value(gutils, base) && return true
        summaries.copies_only && (!isempty(slots) || summaries.rules == RULE_RESULTS) || return false
    end
    return (gutils === nothing && !summary) || holds_only_object(base, paths, Set{LLVM.Value}(), slots, true)
end

# Whether a walk for an object without a shadow follows it also into active memory that the
# function makes, such as a view that it writes active data through. The object gets a
# zero-filled shadow there (`beside_active`): what is written through that memory is lost for a
# read that goes another way, and not for one through the same memory.
has_shadow_beside(gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries)::Bool =
    summaries.direct && !summaries.copies_only && gutils !== nothing

# Whether everything stored in the memory `ptr` is a pointer in `paths` or an integer, or
# comes from a stack slot of which this holds or from an argument that can carry no
# derivative: `reshape` copies the size of its result from one or the other. The address of an
# object in `slots` that the function makes, or gets from a call, is one such pointer, too: a
# view refers to the header that `vec` made. So is the header in a view that a caller made (`is_viewed_header`).
# With `blocks`, for an object without a shadow, so is a block that is copied out of the object (`hold_block!`).
function holds_only_object(
        @nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        seen::Set{LLVM.Value} = Set{LLVM.Value}(),
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}} = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(),
        blocks::Bool = false,
    )::Bool
    ptr in seen && return true
    push!(seen, ptr)
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            holds_only_object(user, paths, seen, slots, blocks) || return false
        elseif isa(user, LLVM.LoadInst) && is_element_pointer(user, paths)
            # The elements of an array that the function makes.
            holds_only_object(user, paths, seen, slots, blocks) || return false
        elseif isa(user, LLVM.StoreInst)
            stored = user.operands[1]
            (stored == ptr || isa(stored, LLVM.Constant) || haskey(paths, stored)) && continue
            # The memory of an array has the address of its own elements.
            first(memory_root(stored, paths)) == first(memory_root(ptr, paths)) && is_made_memory(first(memory_root(ptr, paths))) &&
                isa(stored.value_type, LLVM.PointerType) && !isa(stored, LLVM.LoadInst) && continue
            if !isempty(slots) && isa(stored.value_type, LLVM.PointerType)
                made, _ = constant_field_pointer(stored)
                haskey(slots, made) &&
                    (
                    isa(made, LLVM.CallInst) || is_stack_slot(made) || is_viewed_header(made, slots[made]) ||
                        isa(made, LLVM.LoadInst) && is_element_pointer(made, paths)
                ) && continue
            end
            (holds_pointer(stored.value_type) || holds_float(stored.value_type)) && !made_inactive(stored) && return false
        elseif isa(user, LLVM.CallInst) && pointer_into(user) == ptr
            holds_only_object(user, paths, seen, slots, blocks) || return false
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) && user.operands[1] == ptr || continue
            source, _ = constant_field_pointer(user.operands[2])
            isa(source, LLVM.Argument) && carries_no_derivative(source) && continue
            blocks && haskey(paths, user.operands[2]) && continue
            (is_stack_slot(source) && holds_only_object(source, paths, seen, slots, blocks)) || return false
        end
    end
    return true
end

# Whether `load` gives the address of the elements of an array or of memory that the function makes. Small memory of
# a constant length is an object in which the function stores that address, and Julia 1.12 may read it back.
function is_element_pointer(load::LLVM.LoadInst, paths::Dict{LLVM.Value, StoragePath})::Bool
    isa(load.value_type, LLVM.PointerType) && !is_tracked_object(load) || return false
    root, offsets = memory_root(load.operands[1], paths)
    length(offsets) == 1 && is_made_memory(root) || return false
    return !is_fresh_object(root) || holds_own_address(root, root, offsets[1], paths) === true
end

# Whether all pointers that are stored `at` bytes into the object `root` through `ptr` point into the object itself, or
# `nothing` if there are none.
function holds_own_address(
        @nospecialize(ptr::LLVM.Value), root::LLVM.CallInst, at::Int, paths::Dict{LLVM.Value, StoragePath},
    )::Union{Nothing, Bool}
    found = nothing
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            own = holds_own_address(user, root, at, paths)
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr
            base, off = constant_field_pointer(ptr)
            (base == root && off == at) || continue
            stored = user.operands[1]
            own = isa(stored.value_type, LLVM.PointerType) && !isa(stored, LLVM.LoadInst) &&
                first(memory_root(stored, paths)) == root
        else
            continue
        end
        own === false && return false
        own === nothing || (found = own)
    end
    return found
end

# Whether `made`, memory that holds the pointers `held`, is the header of an array that `reshape` made, loaded
# from a view that the function got: it holds nothing else than those. The view itself may hold active data.
function is_viewed_header(@nospecialize(made::LLVM.Value), held::Vector{Tuple{Int, StoragePath}})::Bool
    isa(made, LLVM.LoadInst) && isa(choice_behind(made), LLVM.Argument) || return false
    for (_, path) in held
        isempty(path.via) && in_reshaped(path) && in_view(path) || return false
    end
    return !isempty(held)
end

# Whether the pointer `val` leads only to what the function makes, gets or reads from an object that
# carries no derivative, such as the list of indices of a view.
function made_inactive(@nospecialize(val::LLVM.Value))::Bool
    isa(val.value_type, LLVM.PointerType) || return false
    for root in storage_roots(val)
        (isa(root, LLVM.PHIInst) || isa(root, LLVM.SelectInst) || isa(root, LLVM.Constant)) && continue
        isa(root, LLVM.Argument) && carries_no_derivative(root) && continue
        (isa(root, LLVM.Instruction) && has_no_derivative(root)) || return false
    end
    return true
end

# Whether the Julia type of `param` can carry no derivative, such as a tuple or an array of
# integers.
function carries_no_derivative(param::LLVM.Argument)::Bool
    fn = param.parent
    ty, _ = enzyme_extract_parm_type(fn, findfirst(==(param), collect(fn.parameters))::Int, false)
    return ty isa Type && active_reg(ty, enzyme_world()) == AnyState
end

# Record that memory `slot` holds a pointer into the object, `at` bytes into it, that
# points to `path`. Returns whether that is news.
function hold!(
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        @nospecialize(slot::LLVM.Value), at::Int, path::StoragePath,
    )::Bool
    held = get!(Vector{Tuple{Int, StoragePath}}, slots, slot)
    for (i, (known_at, known)) in enumerate(held)
        (known_at == at && known.via == path.via) || continue
        merged = with_via(merge_paths(known, path), path.via)
        same_path(merged, known) && return false
        held[i] = (at, merged)
        return true
    end
    push!(held, (at, path))
    return true
end

"""
    hold_pointer!(use, slots, paths, inst, addr, off, path, fn, summaries, summary)::Bool

`inst` puts a pointer into the object, which points to `path`, `off` bytes past
`addr`. A stack slot of `fn`, an object that holds a copy, or memory a parameter points to
that already holds such pointers (`storage_use`'s `held_roots`), holds it then
(`follow_slots!`); in a summary (`summary`), memory that a parameter of `fn` points to
holds it for the caller (`outputs`). Code this walk does not see may read through a pointer stored anywhere
else, so that counts as a read. Returns whether a slot holds a pointer it did not.
"""
function hold_pointer!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        inst::LLVM.Instruction,
        @nospecialize(addr::LLVM.Value),
        off::Int,
        path::StoragePath,
        fn::LLVM.Function,
        summaries::StorageSummaries,
        summary::Bool,
    )::Bool
    base, at = constant_field_pointer(addr)
    at = add_offsets(at, off)
    if haskey(paths, base)
        # Into the object itself.
        record_lost!(use, below(path), inst)
        return false
    end
    if summaries.choices && path.copy == 0 && has_other_names(base)
        record_lost!(use, below(path), inst)
        return false
    end
    # What a copy of the object refers to is followed through any object `fn` gets from a
    # call, such as the array it was copied into, or from its caller.
    slot = is_stack_slot(base) || haskey(slots, base) ||
        (path.copy != 0 && (isa(base, LLVM.CallInst) || isa(base, LLVM.Argument) || is_choice(base)))
    changed = slot && hold!(slots, base, at, path)
    if summary && isa(base, LLVM.Argument)
        position = findfirst(==(base), collect(fn.parameters))
        if position !== nothing
            for (known_position, known_at, known, _) in use.outputs
                known_position == position && known_at == at && same_path(known, path) && return changed
            end
            push!(use.outputs, (position, at, path, inst))
            return changed
        end
    end
    slot && return changed
    record_lost!(use, below(path), inst)
    return false
end

# Whether the function may also reach the object `base` points to some other way: it did not make
# the object itself, or a branch chose between several. An argument that points to no such object
# is a stack slot of the caller, which only that argument points to.
function has_other_names(@nospecialize(base::LLVM.Value))::Bool
    (is_stack_slot(base) || is_fresh_object(base)) && return false
    ty = base.value_type
    return !(isa(base, LLVM.Argument) && isa(ty, LLVM.PointerType) && LLVM.addrspace(ty) != Tracked)
end

"""
    follow_slots!(use, slots, block_slots, calls, paths, todo, fn, gutils, summaries, dead, summary, follows_return, by_address, loads, errors)

Follow the pointers into the object that the memory in `slots` holds
(`slot_uses!`): a load of one gives it back, and a callee with a body that receives
the memory is walked with it (`body_call_use!`), as is each call in `calls`, a call
into a body that receives a pointer into the object; `calls` is emptied. A use that
may read the pointers some other way counts as a read of each. `by_address` receives the loads
of the memory of an array of which `slots` only knows by its address what it holds, and the calls that
read an element from such memory (`connect_memories!`).
"""
function follow_slots!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        block_slots::Set{LLVM.Value},
        calls::Vector{LLVM.CallInst},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        dead::Set{LLVM.BasicBlock},
        summary::Bool,
        follows_return::Bool,
        by_address::Vector{LLVM.Instruction},
        loads::Union{Nothing, SlotLoadCache},
        errors::Vector{RuleError},
    )::Nothing
    dl = fn.parent.datalayout
    # What puts pointers from that memory, or its address, elsewhere (`follow_memory!`).
    moved = summaries.headers ? Tuple{LLVM.Instruction, Int}[] : nothing
    chosen = summaries.choices ? Tuple{LLVM.Instruction, Int}[] : nothing
    # A callee can store pointers into another slot it receives, which then needs
    # following too.
    changed = true
    while changed
        changed = false
        receiving = LLVM.CallInst[]
        for slot in collect(keys(slots))
            held = slots[slot]
            loads !== nothing && isa(slot, LLVM.Argument) && follow_field_loads!(loads, paths, todo, slot, held, dl, dead) && continue
            unseen = slot_uses!(
                paths, todo, receiving, moved, chosen, fn, slot, 0, held, dl, dead, follows_return || (summary && summaries.headers),
            )
            for (inst, from) in something(chosen, ())
                changed |= hold_chosen!(slots, inst, from, held, dl)
            end
            chosen === nothing || empty!(chosen)
            for (inst, from) in something(moved, ())
                if isa(inst, LLVM.CallInst) && reads_reference(inst)
                    changed |= follow_element!(use, slots, paths, todo, inst, from, held, by_address)
                    continue
                elseif isa(inst, LLVM.CallInst) && copies_elements(inst)
                    changed |= follow_copied_elements!(use, slots, paths, inst, from, held, fn, gutils, summaries, summary)
                    continue
                end
                changed |= follow_memory!(use, slots, paths, inst, from, held, fn, gutils, summaries, summary)
                isa(inst, LLVM.LoadInst) && !(inst in by_address) && !holds_only_references(slot) &&
                    known_by_address(held, from) && push!(by_address, inst)
            end
            moved === nothing || empty!(moved)
            (summaries.dispatched || summaries.rule_dispatches !== nothing) &&
                hand_slot_to_dispatch!(use, slot, held, gutils, summaries, dead)
            (unseen === nothing || summaries.dispatched && is_dispatch(unseen)) && continue
            # A second walk follows these (`follow_memory!`).
            (
                isa(unseen, LLVM.StoreInst) || startswith(called_function_name(unseen), "llvm.mem") ||
                    (isa(unseen, LLVM.LoadInst) && loads_element_address(unseen))
            ) && (summaries.met_header[] = true)
            for (_, path) in held
                # Of a block, the copy is a read already, and a pointer that is passed on is read there.
                slot in block_slots ? record_access!(use.reads, below(path), unseen) : record_lost!(use, below(path), unseen)
            end
        end
        append!(receiving, calls)
        empty!(calls)
        for call in unique(receiving)
            changed |= body_call_use!(use, slots, paths, todo, call, fn, gutils, summaries, dead, summary, errors)
        end
    end
    return nothing
end

# Record that `inst` holds the pointers `held` lists from byte `from` on, or if it stores a tuple or
# an object passed by value, that the stack slot does. Returns whether that is news.
function hold_chosen!(
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, inst::LLVM.Instruction, from::Int,
        held::Vector{Tuple{Int, StoragePath}}, dl::LLVM.DataLayout,
    )::Bool
    into, start, len = inst, 0, typemax(Int)
    if isa(inst, LLVM.StoreInst)
        into, start = constant_field_pointer(inst.operands[2])
        len = Int(LLVM.abi_size(dl, inst.operands[1].value_type))
    end
    changed = false
    for (at, path) in collect(held)
        here = offset_from(at, from)
        (at == ANY_OFFSET || 0 <= here < len) || continue
        changed |= hold!(slots, into, add_offsets(start, here), path)
    end
    return changed
end

# The byte of the result of `inst` where the value goes that it puts into a tuple or an object.
function inserted_offset(inst::LLVM.InsertValueInst)::Int
    n = Int(LLVM.API.LLVMGetNumIndices(inst))
    ptr = LLVM.API.LLVMGetIndices(inst)
    at, _ = read_plan_aggregate_offset(
        inst.parent.parent.parent.datalayout, inst.value_type, Int[Int(unsafe_load(ptr, j)) for j in 1:n],
    )
    return at
end

# Record in `slots` what `inst`, which puts a value into a tuple or an object that is no memory, holds of `path`:
# the value, or the tuple before, has it at byte `at`, seen from byte `from` of the memory that `slots` knows.
# Returns whether that is news.
function hold_inserted!(
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, inst::LLVM.InsertValueInst,
        from::Int, at::Int, path::StoragePath,
    )::Bool
    (at == ANY_OFFSET || from <= at) || return false
    here = offset_from(at, from)
    into = inserted_offset(inst)
    before, value = inst.operands
    changed = false
    if haskey(slots, before)
        # What is at the place that gets the value is gone.
        size = Int(LLVM.abi_size(inst.parent.parent.parent.datalayout, value.value_type))
        gone = here != ANY_OFFSET && into <= here < into + size
        for (known_at, known) in slots[before]
            known_at == at && same_path(known, path) && known.via == path.via && !gone &&
                (changed |= hold!(slots, inst, here, path))
        end
    end
    base, off = constant_field_pointer(value)
    if haskey(slots, base) && off == from
        if isa(value.value_type, LLVM.PointerType)
            # The address of that memory.
            changed |= hold!(slots, inst, into, with_via(path, pushfirst!(copy(path.via), here)))
        else
            changed |= hold!(slots, inst, add_offsets(into, here), path)
        end
    end
    return changed
end

# Follow what `inst` does with some memory that holds the pointers `held` lists, each at a byte
# offset, or with the pointer to its byte `from`: a load of a pointer to more such memory, a
# store of the pointer, a copy out of the memory, as Julia makes an object of a tuple, or a
# call that returns the pointer (`same_memory`).
# Returns whether a slot holds a pointer it did not.
function follow_memory!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        inst::LLVM.Instruction,
        from::Int,
        held::Vector{Tuple{Int, StoragePath}},
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        summary::Bool,
    )::Bool
    changed = false
    alias = isa(inst, LLVM.CallInst) && same_memory(inst) !== nothing
    if isa(inst, LLVM.CallInst) && !alias
        size = inst.arguments[3]
        to = isa(size, LLVM.ConstantInt) ? from + convert(Int, size) : typemax(Int)
    end
    for (at, path) in collect(held)
        if at == ANY_OFFSET && isa(inst, LLVM.LoadInst) && loads_element_address(inst)
            changed |= hold!(slots, inst, ANY_OFFSET, path)
        elseif isa(inst, LLVM.LoadInst) || isa(inst, LLVM.ExtractValueInst)
            (offsets_overlap(at, from) && !isempty(path.via)) || continue
            changed |= hold!(slots, inst, path.via[1], with_via(path, path.via[2:end]))
        elseif isa(inst, LLVM.InsertValueInst)
            changed |= hold_inserted!(slots, inst, from, at, path)
        elseif isa(inst, LLVM.PHIInst) || isa(inst, LLVM.SelectInst)
            (at == ANY_OFFSET || from <= at) || continue
            here = offset_from(at, from)
            changed |= hold!(slots, inst, here, with_copy(path, chosen_copy(summaries, slots, inst, here, path)))
        elseif isa(inst, LLVM.StoreInst) && !isa(inst.operands[1].value_type, LLVM.PointerType)
            # The struct itself, not its address.
            size = Int(LLVM.abi_size(fn.parent.datalayout, inst.operands[1].value_type))
            (at == ANY_OFFSET || from <= at < from + size) || continue
            changed |= put_pointer!(
                use, slots, paths, inst, inst.operands[2], offset_from(at, from), path, fn, gutils, summaries, summary,
            )
        elseif isa(inst, LLVM.StoreInst)
            (at == ANY_OFFSET || 0 <= from <= at) || continue
            inside = with_via(path, pushfirst!(copy(path.via), offset_from(at, from)))
            changed |= put_pointer!(use, slots, paths, inst, inst.operands[2], 0, inside, fn, gutils, summaries, summary)
        elseif alias
            (at == ANY_OFFSET || from <= at) && (changed |= hold!(slots, inst, offset_from(at, from), path))
        elseif at == ANY_OFFSET || from <= at < to
            changed |= put_pointer!(
                use, slots, paths, inst, inst.arguments[1], offset_from(at, from), path, fn, gutils, summaries, summary,
            )
        end
    end
    return changed
end

# The values that `inst`, a phi or a select, chooses from.
function choices(inst::LLVM.Instruction)::Vector{LLVM.Value}
    isa(inst, LLVM.SelectInst) && return LLVM.Value[inst.operands[2], inst.operands[3]]
    return LLVM.Value[val for (val, _) in (inst::LLVM.PHIInst).incoming]
end

# Whether `val`, a pointer into the object, is one of several pointers of which another one does
# not point into it. One that is loaded from memory in `slots` may only not be known yet.
function may_be_other(
        @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, seen::Set{LLVM.Value},
    )::Bool
    (isa(val, LLVM.Constant) || val in seen) && return false
    push!(seen, val)
    if !haskey(paths, val)
        base, _ = constant_field_pointer(val)
        isa(base, LLVM.LoadInst) || return true
        from, _ = constant_field_pointer(base.operands[1])
        return !(haskey(slots, from) || gets_object(from, paths))
    elseif isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        for chosen in choices(val)
            may_be_other(chosen, paths, slots, seen) && return true
        end
    elseif isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
            isa(val, LLVM.LoadInst)
        from = val.operands[1]
        return haskey(paths, from) && may_be_other(from, paths, slots, seen)
    end
    return false
end

# Whether a pointer in `paths` is stored in the memory `ptr`.
function gets_object(@nospecialize(ptr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath})::Bool
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.StoreInst)
            user.operands[1] != ptr && haskey(paths, user.operands[1]) && return true
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            gets_object(user, paths) && return true
        end
    end
    return false
end

# The choice that `val` is reached from, by casts, offsets and loads, or where these end.
function choice_behind(@nospecialize(val::LLVM.Value))::LLVM.Value
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.GetElementPtrInst) ||
            isa(val, LLVM.LoadInst)
        val = val.operands[1]
    end
    return val
end

# Whether two pointers, each of which may point into the object or not (`may_be_other`), always
# both do or both do not: they are reached from one choice, or from two made in one step.
function chosen_together(
        @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
    )::Bool
    a, b = choice_behind(a), choice_behind(b)
    a == b && return true
    if isa(a, LLVM.SelectInst) && isa(b, LLVM.SelectInst)
        a.operands[1] == b.operands[1] || return false
    elseif !(isa(a, LLVM.PHIInst) && isa(b, LLVM.PHIInst) && a.parent == b.parent)
        return false
    end
    if isa(a, LLVM.PHIInst)
        for (from_a, block) in a.incoming, (from_b, other) in b.incoming
            block == other && haskey(paths, from_a) != haskey(paths, from_b) && return false
        end
        return true
    end
    return haskey(paths, a.operands[2]) == haskey(paths, b.operands[2]) &&
        haskey(paths, a.operands[3]) == haskey(paths, b.operands[3])
end

# The number of the copy behind the byte `at` of the object that `inst` chooses, which is `path`
# in one of them. If the others hold no other one there, it is that one. Otherwise which one it
# is, is only known when the function runs, so the place gets a number of its own.
function chosen_copy(
        summaries::StorageSummaries, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        inst::LLVM.Instruction, at::Int, path::StoragePath,
    )::Int
    path.copy > 0 || return path.copy
    # In the order of the choices: two places of the object may hold the same copies, swapped.
    copies = Int[]
    for (i, val) in enumerate(choices(inst))
        base, off = constant_field_pointer(val)
        for (known_at, known) in get(slots, base, ())
            (known.via == path.via && known_at != ANY_OFFSET && known_at - off == at) || continue
            push!(copies, -1 - i, known.copy)
        end
    end
    several = false
    for copy in copies
        copy < ANY_COPY && continue
        (copy == ANY_COPY || copy == 0) && return ANY_COPY
        several |= copy != path.copy
    end
    several || return path.copy
    return copy_tag(summaries, inst, Int(hash(copies) >> 1))
end

# Whether nothing active can be reached through `slot`, an object or stack slot of the function,
# although libEnzyme takes it for active, as it does in a loop where the fields of an object
# change places: only constant data is stored there, and nothing that may be active is written
# through a pointer from there.
function brings_only_object(
        gutils::GradientUtils, @nospecialize(slot::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        dead::Set{LLVM.BasicBlock}, summaries::StorageSummaries,
    )::Bool
    is_fresh_object(slot) || is_stack_slot(slot) || return false
    # The pointers into `slot`, and those loaded or made from them.
    within = Set{LLVM.Value}((slot,))
    from = Set{LLVM.Value}()
    todo = LLVM.Value[slot]
    # Calls that return an array of their own, which may hold what another operand brings.
    makers = Set{LLVM.CallInst}()
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            (user.parent in dead || !holds_pointer(user.value_type) || user in within || user in from) && continue
            # Packed for the error of a bounds check, which is not differentiated.
            isa(user, LLVM.InsertValueInst) && aggregate_only_used_in(dead, user) && continue
            same = isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            # One of several pointers: what happens to it may happen to this one.
            chosen = ptr in from && (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst))
            (same || chosen || isa(user, LLVM.LoadInst) || isa(user, LLVM.CallInst)) || return false
            if isa(user, LLVM.CallInst) && ptr in from && only_reads(user, ptr) && !may_return(user, ptr)
                push!(makers, user)
                continue
            end
            push!(same && ptr in within ? within : from, user)
            push!(todo, user)
        end
        isempty(todo) || continue
        # Every other pointer is known: without another operand the array holds constant data,
        # and what is written into it counts.
        for call in makers
            (call in from || !gets_only_object(gutils, call, within, from, paths, summaries)) && continue
            push!(from, call)
            push!(todo, call)
        end
    end
    for ptr in union(within, from), u in ptr.uses
        user = u.user
        user.parent in dead && continue
        if isa(user, LLVM.StoreInst)
            stored = user.operands[1]
            # Its address elsewhere: what is written through that is not seen here.
            stored in within && return false
            if stored in from
                into, _ = constant_field_pointer(user.operands[2])
                (user.operands[2] in from || into in within) || return false
            else
                is_constant_data(gutils, stored, paths, summaries) || return false
            end
        elseif isa(user, LLVM.CallInst)
            is_storage_neutral_call(called_function_name(user)) && continue
            # What such a call returns may be the other operand if it may be this one.
            gets_only_object(gutils, user, within, from, paths, summaries) ||
                (ptr in from && !(user in from) && only_reads(user, ptr)) || return false
        elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
            for val in choices(user)
                val in from || is_constant_data(gutils, val, paths, summaries) || return false
            end
        elseif isa(user, LLVM.PtrToIntInst)
            # With bounds checks on, Julia 1.11 and later compares addresses.
            only_computed_with(user, Set{LLVM.Value}()) || return false
        elseif isa(user, LLVM.InsertValueInst)
            aggregate_only_used_in(dead, user) || return false
        elseif !(holds_pointer(user.value_type) || isa(user, LLVM.LoadInst) || isa(user, LLVM.ICmpInst))
            return false
        end
    end
    return true
end

# Whether every operand of `call` is one of the pointers `within` and `from` or constant.
function gets_only_object(
        gutils::GradientUtils, call::LLVM.CallInst, within::Set{LLVM.Value}, from::Set{LLVM.Value},
        paths::Dict{LLVM.Value, StoragePath}, summaries::StorageSummaries,
    )::Bool
    for op in call.arguments
        op in within || op in from || is_constant_data(gutils, op, paths, summaries) || return false
    end
    return true
end

# Whether `val` is a constant, or a pointer into the object that was not loaded from memory
# beside active data. There the object has a shadow, which may hold a derivative already.
function is_constant_data(
        gutils::GradientUtils, @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        summaries::StorageSummaries,
    )::Bool
    (isa(val, LLVM.Constant) || !may_be_active(gutils, val, summaries)) && return true
    path = get(paths, val, nothing)
    return path !== nothing && path.copy == 0
end

# Whether `call` does nothing but read what `ptr`, one of its operands, points to or leads to.
function only_reads(
        call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value),
        seen::Set{LLVM.Argument} = Set{LLVM.Argument}(), catches::Bool = false,
    )::Bool
    called = call.called_operand
    isa(called, LLVM.Function) || return false
    for (i, op) in enumerate(call.arguments)
        op == ptr || continue
        i <= length(called.parameters) || return false
        if isempty(called.blocks)
            (is_readonly_parameter(call, called, i) && !holds_pointer(call.value_type)) || return false
        elseif !(called.parameters[i] in seen)
            push!(seen, called.parameters[i])
            is_only_read(called.parameters[i], seen, catches) || return false
        end
    end
    return true
end

# Whether `call`, which only reads what `ptr` leads to (`only_reads`), may return `ptr` or a pointer
# loaded from there.
function may_return(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    holds_pointer(call.value_type) || return false
    called = call.called_operand::LLVM.Function
    pointers = Set{LLVM.Value}()
    for (param, op) in zip(called.parameters, call.arguments)
        op == ptr && push!(pointers, param)
    end
    todo = collect(LLVM.Value, pointers)
    while !isempty(todo)
        for u in pop!(todo).uses
            user = u.user
            isa(user, LLVM.RetInst) && return true
            (holds_pointer(user.value_type) && !(user in pointers)) || continue
            push!(pointers, user)
            push!(todo, user)
        end
    end
    return false
end

# With `catches`, what comes before a `throw` counts, too: the program may go on after the error.
function is_only_read(param::LLVM.Argument, seen::Set{LLVM.Argument}, catches::Bool)::Bool
    pointers = Set{LLVM.Value}((param,))
    todo = LLVM.Value[param]
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            (isa(user, LLVM.ICmpInst) || isa(user, LLVM.RetInst)) && continue
            if before_throw(user)
                catches || continue
                # The error may name the array, and its text may have what is in it.
                isa(user, LLVM.CallInst) && (throws_error(user) || is_inactive_call(user)) && continue
                isa(user, LLVM.InsertValueInst) && continue
                if isa(user, LLVM.StoreInst)
                    holder = thrown_object(user)
                    holder === nothing && return false
                    user.operands[1] == ptr && !(holder in pointers) || continue
                    push!(pointers, holder)
                    push!(todo, holder)
                    continue
                end
            end
            if isa(user, LLVM.CallInst)
                is_storage_neutral_call(called_function_name(user)) && continue
                pointer_into(user) !== nothing || only_reads(user, ptr, seen, catches) || return false
            elseif isa(user, LLVM.PtrToIntInst)
                only_computed_with(user, Set{LLVM.Value}()) || return false
            elseif isa(user, LLVM.InsertValueInst)
                aggregate_only_used_in(guaranteed_unreachable(user.parent.parent), user) || return false
                continue
            elseif !(
                    isa(user, LLVM.LoadInst) || isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                        isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
                )
                return false
            end
            (holds_pointer(user.value_type) && !(user in pointers)) || continue
            push!(pointers, user)
            push!(todo, user)
        end
    end
    return true
end

# The pointer that `call` returns as it got it, or `nothing` if it does something else.
function same_memory(call::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    nm = called_function_name(call)
    nm == "julia.pointer_from_objref" && return call.arguments[1]
    return nm == "julia.gc_loaded" ? call.arguments[2] : nothing
end

# The same, and also for a call that returns an address in the same memory at a distance that is only known when the function
# runs (`separate_data_distances!`), as a `GetElementPtrInst` does.
pointer_into(call::LLVM.CallInst)::Union{Nothing, LLVM.Value} =
    called_function_name(call) == DATA_AT_DISTANCE ? call.arguments[2] : same_memory(call)
is_at_distance(@nospecialize(val::LLVM.Value))::Bool = isa(val, LLVM.CallInst) && called_function_name(val) == DATA_AT_DISTANCE

"""
    memory_root(addr, paths)::Tuple{LLVM.Value, Vector{Int}}

The memory that `addr` is reached from, and the byte offsets on the way: the first in that
memory, and each other one behind the pointer loaded there. The elements of an array are
reached from the array this way, by a load of its data pointer. Pointers in `paths` are not
followed further.
"""
function memory_root(
        @nospecialize(addr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, depth::Int = 0,
    )::Tuple{LLVM.Value, Vector{Int}}
    base, off = constant_field_pointer(addr)
    same = isa(base, LLVM.CallInst) ? same_memory(base) : nothing
    if same === nothing && isa(base, LLVM.CallInst)
        stored = stored_in_dict(base)
        stored === nothing || (same = stored[1])
    end
    if same !== nothing
        root, offsets = memory_root(same, paths, depth)
        offsets[end] = add_offsets(offsets[end], off)
        return root, offsets
    end
    (haskey(paths, base) || depth >= MAX_MEMORY_DEPTH) && return base, Int[off]
    if depth > 0 && off == 0 && isa(base, LLVM.CallInst) && is_reshaped_list(base)
        # The elements are those of the array that it is made from.
        return memory_root(base.arguments[2], paths, depth)
    end
    if isa(base, LLVM.CallInst) && reads_reference(base)
        address = element_address(base)
        if address === nothing
            root, offsets = memory_root(base.arguments[1], paths, depth + 1)
            offsets[end] = add_offsets(offsets[end], ELEMENT_POINTER_OFFSET)
            push!(offsets, element_place(base))
        else
            root, offsets = memory_root(address, paths, depth + 1)
        end
        return root, push!(offsets, off)
    end
    if isa(base, LLVM.GetElementPtrInst) || is_at_distance(base)
        # An element at a position only known when the function runs.
        root, offsets = memory_root(base.operands[is_at_distance(base) ? 2 : 1], paths, depth + 1)
        offsets[end] = ANY_OFFSET
        return root, offsets
    elseif isa(base, LLVM.LoadInst)
        root, offsets = memory_root(base.operands[1], paths, depth + 1)
        return root, push!(offsets, off)
    elseif isa(base, LLVM.PHIInst)
        # Julia 1.10 loads the data pointer once for each way to find the owner of the elements.
        found = nothing
        for (incoming, _) in base.incoming
            reached = memory_root(incoming, paths, depth + 1)
            found === nothing || found == reached || return base, Int[off]
            found = reached
        end
        if found !== nothing
            root, offsets = found
            offsets[end] = add_offsets(offsets[end], off)
            return root, offsets
        end
    end
    return base, Int[off]
end

# Whether `addr` points into memory that a walk follows for an object with a shadow
# (`put_pointer!`), other than a stack slot itself.
function in_known_memory(@nospecialize(addr::LLVM.Value), paths::Dict{LLVM.Value, StoragePath})::Bool
    root, offsets = memory_root(addr, paths)
    haskey(paths, root) && return false
    return isa(root, LLVM.CallInst) || isa(root, LLVM.Argument) || is_choice(root) ||
        (length(offsets) > 1 && is_stack_slot(root))
end

# If `call` is `dict[key] = value` for a `Dict` with values of any type or an `IdDict`, or stores the value in the table
# of an `IdDict`: the dictionary or the table, the value, and the byte offsets from the first to the second. Julia does
# not compile these methods for the type of the value, so it calls them through its runtime. The call returns the
# dictionary or the table.
function stored_in_dict(call::LLVM.CallInst)::Union{Nothing, Tuple{LLVM.Value, LLVM.Value, Vector{Int}}}
    nm = public_runtime_name(called_function_name(call))
    args = call.arguments
    # The place of the value in the table depends on its key.
    nm == "jl_eqtable_put" && return args[1], args[3], Int[ELEMENT_POINTER_OFFSET, ANY_OFFSET]
    nm == "julia.call2" && length(args) == 6 && isa(args[1], LLVM.Function) || return nothing
    public_runtime_name(LLVM.name(args[1])) == "jl_invoke" || return nothing
    legal, mi = absint(args[2], enzyme_context())
    legal && isa(mi, Core.MethodInstance) && isa(mi.def, Method) || return nothing
    mi.def.module === Base && mi.def.name === :setindex! && isa(mi.specTypes, DataType) || return nothing
    T = mi.specTypes.parameters[2]
    isa(T, DataType) && isconcretetype(T) || return nothing
    list = T <: IdDict ? :ht : T <: Dict && valtype(T) === Any ? :vals : return nothing
    return args[4], args[5], Int[fieldoffset(T, Base.fieldindex(T, list)), ELEMENT_POINTER_OFFSET, ANY_OFFSET]
end

# Follow what `call` puts into a dictionary (`stored_in_dict`): the object, or memory that holds pointers into it.
# Returns whether a slot holds a pointer it did not.
function follow_dict_store!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, paths::Dict{LLVM.Value, StoragePath},
        call::LLVM.CallInst, @nospecialize(dict::LLVM.Value), @nospecialize(value::LLVM.Value), way::Vector{Int},
        fn::LLVM.Function, gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, summary::Bool,
    )::Bool
    changed = false
    put = StoragePath[]
    haskey(paths, value) && push!(put, paths[value])
    base, off = constant_field_pointer(value)
    for (at, path) in get(slots, base, ())
        at == ANY_OFFSET || at >= off || continue
        push!(put, with_via(path, pushfirst!(copy(path.via), offset_from(at, off))))
    end
    for path in put
        inside = with_via(path, vcat(way[2:end], path.via))
        changed |= put_pointer!(use, slots, paths, call, dict, way[1], inside, fn, gutils, summaries, summary)
        # What the call returns holds it in any case. The table may be one of two, as after `jl_idtable_rehash`.
        if path.copy != 0 || follows_holder(call, paths, gutils, summaries, summary, slots)
            changed |= hold!(slots, call, way[1], inside)
        elseif has_shadow_beside(gutils, summaries)
            changed |= hold!(slots, call, way[1], beside_active(summaries, call, inside))
        end
    end
    base, off = constant_field_pointer(dict)
    for (at, path) in collect(get(slots, base, ()))
        at == ANY_OFFSET || at >= off || continue
        changed |= hold!(slots, call, offset_from(at, off), path)
    end
    return changed
end

# Whether `addr` is where a `Memory` has the address of its elements. From Julia 1.11 on, small memory has its elements
# right behind that address. A pointer at an unknown byte of a `Memory` is in one of the elements, never there, so what is
# loaded from there leads to memory that holds the pointer and is not the pointer itself.
function is_element_address(@nospecialize(addr::LLVM.Value))::Bool
    @static if VERSION < v"1.11-"
        return false
    else
        base, off = constant_field_pointer(addr)
        while isa(base, LLVM.CallInst) && same_memory(base) !== nothing
            base, before = constant_field_pointer(same_memory(base)::LLVM.Value)
            off += before
        end
        return off == ELEMENT_POINTER_OFFSET && LLVM.addrspace(base.value_type) == Tracked && is_memory(base)
    end
end

# Whether `val` is a `Memory`, or one of several of them: a list that grows may keep its own or get a new one.
function is_memory(@nospecialize(val::LLVM.Value))::Bool
    found = false
    todo = LLVM.Value[val]
    seen = Set{LLVM.Value}()
    while !isempty(todo)
        cur = strip_pointer_casts(pop!(todo))
        # Nothing reads through a value that is not defined.
        (cur in seen || isa(cur, LLVM.UndefValue) || isa(cur, LLVM.PoisonValue)) && continue
        push!(seen, cur)
        if isa(cur, LLVM.PHIInst) || isa(cur, LLVM.SelectInst)
            append!(todo, choices(cur))
            continue
        end
        legal, T, _ = abs_typeof(cur, enzyme_context())
        (legal && isa(T, DataType) && is_memory_type(T)) || return false
        found = true
    end
    return found
end

is_memory_type(@nospecialize(T::DataType))::Bool = @static VERSION < v"1.11-" ? false : T <: GenericMemory

loads_element_address(load::LLVM.LoadInst)::Bool =
    isa(load.value_type, LLVM.PointerType) && is_element_address(load.operands[1])

# Whether `val` is an address that was loaded, such as that of the elements of an array.
is_loaded_address(@nospecialize(val::LLVM.Value))::Bool =
    isa(val, LLVM.LoadInst) || (isa(val, LLVM.CallInst) && same_memory(val) !== nothing)

# Whether `addr`, `slot` without its casts and offsets, points into memory that the function makes, or into memory
# behind a pointer in what a caller gives it, such as the elements of a list. The caller of a function that is
# summarized (`summary`) follows what that memory holds (`outputs`).
function in_followed_memory(
        @nospecialize(addr::LLVM.Value), @nospecialize(slot::LLVM.Value), paths::Dict{LLVM.Value, StoragePath},
        summaries::StorageSummaries, summary::Bool,
    )::Bool
    root, _ = memory_root(addr, paths)
    is_own_memory(root) && return true
    return summary && summaries.headers && isa(root, LLVM.Argument) && root != slot && !haskey(paths, root)
end

# Whether `val` chooses one of several values, once in each call of the function.
is_choice(@nospecialize(val::LLVM.Value))::Bool = (isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)) && !in_loop(val)

# `path`, reached through an array that `fn` puts into other memory. If a caller handed over that array
# itself, to `fn` or to a function that calls it, that is no view for that caller.
function in_other_memory(
        path::StoragePath, fn::LLVM.Function, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::StoragePath
    (in_reshaped(path) && !in_view(path)) || return path
    for param in fn.parameters, (_, given) in get(slots, param, ())
        in_reshaped(given) && !in_view(given) &&
            reshaped_header(given) == reshaped_header(path) && return path
    end
    return through_view(path)
end

# Record that `inst` puts a pointer with `path` `off` bytes past `addr` (`put_in_memory!`), and in all other memory of
# which that is a part (`other_places!`). Returns whether a slot holds a pointer it did not.
function put_pointer!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        inst::LLVM.Instruction,
        @nospecialize(addr::LLVM.Value),
        off::Int,
        path::StoragePath,
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        summary::Bool,
    )::Bool
    summaries.headers ||
        return put_in_memory!(use, slots, paths, inst, addr, off, path, fn, gutils, summaries, summary)
    root, offsets = memory_root(addr, paths)
    offsets[end] = add_offsets(offsets[end], off)
    places = Tuple{LLVM.Value, Vector{Int}}[(root, append!(offsets, path.via))]
    changed = false
    n = 0
    while n < length(places) && n < MAX_MEMORY_PLACES
        n += 1
        if n == 1
            changed |= put_in_memory!(use, slots, paths, inst, addr, off, path, fn, gutils, summaries, summary)
        else
            root, offsets = places[n]
            inside = with_via(path, offsets[2:end])
            changed |= put_in_memory!(use, slots, paths, inst, root, offsets[1], inside, fn, gutils, summaries, summary)
        end
        other_places!(places, places[n]..., paths)
    end
    return changed
end

# How many names `put_pointer!` follows for one place in memory.
const MAX_MEMORY_PLACES = 64

# Add to `places` where else the memory is that `offsets` lead to from `root` (`memory_root`), if the function puts a
# pointer in between: from the memory which that pointer leads to, the rest of the way. That may be another array with
# the same elements, as `reshape` makes it from Julia 1.11 on, the `Memory` that has the elements of an array, or a list
# in an object or in a list. The function makes `root` itself, or gets it from a call that makes it.
function other_places!(
        places::Vector{Tuple{LLVM.Value, Vector{Int}}}, @nospecialize(root::LLVM.Value), offsets::Vector{Int},
        paths::Dict{LLVM.Value, StoragePath},
    )::Nothing
    (length(offsets) > 1 && !haskey(paths, root)) || return nothing
    own = is_stack_slot(root) || is_made_memory(root)
    made = own ? root : isa(root, LLVM.CallInst) ? returned_object(root) : nothing
    made === nothing && return nothing
    for (pointer, n) in stored_pointers(made, offsets, own ? paths : Dict{LLVM.Value, StoragePath}())
        elements, behind = constant_field_pointer(pointer)
        if own
            other, before = memory_root(elements, paths)
            haskey(paths, other) && continue
            followed = isa(elements, LLVM.LoadInst) ? other != root : is_own_memory(other) || isa(other, LLVM.Argument)
            followed || continue
        else
            # From what the call gets.
            loaded = isa(elements, LLVM.LoadInst)
            param, at = loaded ? constant_field_pointer(elements.operands[1]) : (elements, 0)
            isa(param, LLVM.Argument) || continue
            i = findfirst(==(param), collect(param.parent.parameters))
            (i === nothing || i > length(root.arguments)) && continue
            other, before = memory_root(root.arguments[i], paths)
            haskey(paths, other) && continue
            before[end] = add_offsets(before[end], at)
            loaded && push!(before, 0)
        end
        before[end] = add_offsets(add_offsets(before[end], behind), offsets[n + 1])
        place = (other, append!(before, offsets[(n + 2):end]))
        place in places || push!(places, place)
    end
    return nothing
end

# Whether `val` is an object or an array that the function makes, or that a function which it calls makes for it.
is_own_memory(@nospecialize(val::LLVM.Value))::Bool =
    is_made_memory(val) || (isa(val, LLVM.CallInst) && returned_object(val) !== nothing)

# The object that the function which `call` calls makes and always returns, or `nothing`.
function returned_object(call::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    called = call.called_operand
    isa(called, LLVM.Function) || return nothing
    made = nothing
    for block in called.blocks
        ret = block.terminator
        isa(ret, LLVM.RetInst) || continue
        isempty(ret.operands) && return nothing
        base, off = constant_field_pointer(ret.operands[1])
        (off == 0 && is_fresh_object(base) && (made === nothing || made == base)) || return nothing
        made = base
    end
    return made
end

# The pointers that the function which makes `root` stores on the way that `offsets` lead from there (`memory_root`), each
# with how many of the offsets lead to its place.
function stored_pointers(
        root::LLVM.Value, offsets::Vector{Int}, paths::Dict{LLVM.Value, StoragePath},
    )::Vector{Tuple{LLVM.Value, Int}}
    found = Tuple{LLVM.Value, Int}[]
    todo = LLVM.Value[root]
    seen = Set{LLVM.Value}(todo)
    while !isempty(todo)
        ptr = pop!(todo)
        for u in ptr.uses
            user = u.user
            if isa(user, LLVM.StoreInst)
                pointer = user.operands[1]
                (user.operands[2] == ptr && isa(pointer.value_type, LLVM.PointerType)) || continue
                from, way = memory_root(ptr, paths)
                (from == root && length(way) < length(offsets) && all(splat(offsets_overlap), zip(way, offsets))) || continue
                offsets[length(way)] == ANY_OFFSET && is_element_address(ptr) && continue
                (pointer, length(way)) in found || push!(found, (pointer, length(way)))
            elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst) ||
                    (isa(user, LLVM.LoadInst) && isa(user.value_type, LLVM.PointerType)) ||
                    (isa(user, LLVM.CallInst) && pointer_into(user) == ptr)
                user in seen && continue
                push!(seen, user)
                first(memory_root(user, paths)) == root && push!(todo, user)
            end
        end
    end
    return found
end

# Record that `inst` puts a pointer with `path` `off` bytes past `addr`, in memory that is
# reached from elsewhere (`memory_root`). Where that may be active, the object has a shadow of
# its own there. Returns whether a slot holds a pointer it did not.
function put_in_memory!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        inst::LLVM.Instruction,
        @nospecialize(addr::LLVM.Value),
        off::Int,
        path::StoragePath,
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        summary::Bool,
    )::Bool
    summaries.headers || return hold_pointer!(use, slots, paths, inst, addr, off, path, fn, summaries, summary)
    root, offsets = memory_root(addr, paths)
    offsets[end] = add_offsets(offsets[end], off)
    via = vcat(offsets[2:end], path.via)
    # A view holds the address of the header. A summary, which has no `gutils`, cannot tell a view
    # of its data from another header around that, as `reshape` makes.
    if path.own == BESIDE_IN_ROUNDS && (!isempty(via) || (isa(inst, LLVM.StoreInst) && gutils !== nothing)) &&
            (gutils === nothing || !is_constant_value(gutils, root))
        path = leave_round(path)
    end
    # An object or an array that the function makes may hold something active, too (below).
    owned = is_made_memory(root) && !haskey(paths, root)
    summaries.direct && isempty(via) && !owned &&
        return hold_pointer!(use, slots, paths, inst, addr, off, path, fn, summaries, summary)
    if length(via) > MAX_MEMORY_DEPTH
        record_lost!(use, below(path), inst)
        return false
    end
    path = with_via(path, via)
    isempty(via) || (path = in_other_memory(path, fn, slots))
    if summaries.direct
        made = is_stack_slot(root) || is_own_memory(root)
        if path.copy == 0 && made && has_shadow_beside(gutils, summaries) && !is_constant_value(gutils, root)
            return hold!(slots, root, offsets[1], beside_active(summaries, inst, path))
        elseif path.copy == 0 && !haskey(slots, root) && !(summary && isa(root, LLVM.Argument))
            made && follows_holder(root, paths, gutils, summaries, summary, slots) &&
                return hold!(slots, root, offsets[1], path)
            # That memory may hold something active, too.
            record_lost!(use, below(path), inst)
            return false
        end
        return hold_pointer!(use, slots, paths, inst, root, offsets[1], path, fn, summaries, summary)
    end
    base, _ = constant_field_pointer(addr)
    if path.copy == 0 && !is_stack_slot(base) && !haskey(paths, root)
        gutils !== nothing && is_constant_value(gutils, base) && return hold!(slots, root, offsets[1], path)
        if isa(inst, LLVM.StoreInst)
            for (at, known) in get(slots, root, ())
                at == offsets[1] && known.via == path.via && share_store_tag!(summaries, inst, known)
            end
        end
        path = beside_active(summaries, inst, path)
    end
    changed = false
    if path.copy != 0 && is_choice(root)
        # Each of the objects may be the one that holds it now.
        chosen = Tuple{LLVM.Value, Int}[(root, offsets[1])]
        met = Dict{LLVM.Value, Int}(root => offsets[1])
        while !isempty(chosen)
            choice, at = pop!(chosen)
            for val in choices(choice)
                base, off = constant_field_pointer(val)
                (haskey(paths, base) || isa(base, LLVM.Constant)) && continue
                into = add_offsets(at, off)
                known = get(met, base, nothing)
                (known == into || known == ANY_OFFSET) && continue
                # A second place in the same object: with a loop there may be any number of them.
                known === nothing || (into = ANY_OFFSET)
                met[base] = into
                changed |= hold!(slots, base, into, path)
                is_choice(base) && push!(chosen, (base, into))
            end
        end
    end
    return hold_pointer!(use, slots, paths, inst, root, offsets[1], path, fn, summaries, summary) || changed
end

# Whether the struct `load` is only stored as a whole or taken apart.
function only_unpacked(load::LLVM.LoadInst)::Bool
    for u in load.uses
        user = u.user
        isa(user, LLVM.ExtractValueInst) || (isa(user, LLVM.StoreInst) && user.operands[1] == load) || return false
    end
    return true
end

"""
    slot_uses!(paths, todo, calls, moved, chosen, fn, ptr, offset, held, dl, dead, to_caller)::Union{Nothing, LLVM.Instruction}

Follow the uses of `ptr` in `fn`, which points `offset` bytes into memory that holds the
pointers into the object `held` lists, each at a byte offset. Memory with a constant address,
such as the empty one with which Julia makes a list, has uses in other functions of the
module, too, also in a derivative that is not finished. A load of one such
pointer gives it back (`reach!`). A load that reads one as a number that never
becomes an address again (`never_pointer_again`), a store into the memory, a
comparison, and a call that clears the memory or does not touch it read none of
them; `calls` receives the calls into a body that receive the memory. Unless `moved` is
`nothing`, it receives what loads a pointer to more such memory, stores the address of this
one or copies some of it, with the offset (`follow_memory!`). Unless `chosen` is `nothing`, it
receives what chooses between the memory and other memory, and the stores of a tuple or an object
passed by value to the stack (`hold_chosen!`). Returns the first use that may
read the pointers some other way, or `nothing`; the uses after it are followed all the same.
Uses in the blocks `dead` are ignored. With a `stride` that is not 0, `ptr` points to `offset`
plus any multiple of it, as a pointer into an element of an array does.
"""
function slot_uses!(
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        calls::Vector{LLVM.CallInst},
        moved::Union{Nothing, Vector{Tuple{LLVM.Instruction, Int}}},
        chosen::Union{Nothing, Vector{Tuple{LLVM.Instruction, Int}}},
        fn::LLVM.Function,
        @nospecialize(ptr::LLVM.Value),
        offset::Int,
        held::Vector{Tuple{Int, StoragePath}},
        dl::LLVM.DataLayout,
        dead::Set{LLVM.BasicBlock},
        to_caller::Bool,
        stride::Int = 0,
    )::Union{Nothing, LLVM.Instruction}
    unseen = nothing
    for u in ptr.uses
        user = u.user
        (isa(user, LLVM.Instruction) && user.parent.parent == fn) || continue
        user.parent in dead && continue
        found = nothing
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            found = slot_uses!(paths, todo, calls, moved, chosen, fn, user, offset, held, dl, dead, to_caller, stride)
        elseif isa(user, LLVM.GetElementPtrInst) || (is_at_distance(user) && user.arguments[2] == ptr)
            off, step = !is_at_distance(user) && user.operands[1] == ptr ? gep_position(user, dl) : (0, 1)
            if step != 0 && (moved === nothing || !(is_at_distance(user) || user.operands[1] == ptr))
                found = user
            else
                # An element at a position only known when the function runs may be any of them, but
                # the field in it is known.
                reached = isa(user, LLVM.GetElementPtrInst) && step != 0 && stride == 0 ? held_in_tuple(held, user, offset, dl) : held
                found = isempty(reached) ? nothing : slot_uses!(
                        paths, todo, calls, moved, chosen, fn, user, offset + off, reached, dl, dead, to_caller, gcd(stride, step),
                )
            end
        elseif stride != 0 && moved !== nothing && isa(user, LLVM.CallInst) && copies_elements(user)
            copied_elements(user) == ptr && push!(moved, (user, ANY_OFFSET))
        elseif stride != 0 && !isa(user, LLVM.LoadInst)
            # A store of a pointer to the place into it changes nothing here (`put_pointer!`).
            (isa(user, LLVM.StoreInst) && user.operands[1] != ptr) || isa(user, LLVM.ICmpInst) ||
                (isa(user, LLVM.CallInst) && is_storage_neutral_call(called_function_name(user))) || (found = user)
        elseif moved !== nothing && (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)) && !in_loop(user)
            push!(moved, (user, offset))
        elseif chosen !== nothing && (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)) &&
                (offset == 0 || !in_loop(user))
            # In a loop, a pointer with an offset could move on in each step, which counts as a read.
            push!(chosen, (user, offset))
        elseif moved !== nothing && stride == 0 && isa(user, LLVM.LoadInst) && read_plan_is_aggregate(user.value_type) &&
                only_unpacked(user)
            # A copy of a struct, field by field or at once.
            found = slot_uses!(paths, todo, calls, moved, chosen, fn, user, offset, held, dl, dead, false, stride)
        elseif isa(user, LLVM.LoadInst)
            ty = user.value_type
            len = Int(LLVM.storage_size(dl, ty))
            for (at, path) in held
                exact = at == ANY_OFFSET || (stride == 0 ? at == offset : mod(at - offset, stride) == 0)
                exact || reaches_pointer(at, offset, stride, len) || continue
                if at == ANY_OFFSET && stride == 0 && loads_element_address(user)
                    moved === nothing ? (found = user) : push!(moved, (user, offset))
                elseif exact && isa(ty, LLVM.PointerType)
                    if isempty(path.via)
                        reach!(paths, todo, user, path)
                    elseif moved !== nothing
                        push!(moved, (user, stride == 0 ? offset : ANY_OFFSET))
                    end
                elseif !(isa(ty, LLVM.IntegerType) && never_pointer_again(user, Set{LLVM.Value}()))
                    found = user
                end
            end
            if moved !== nothing && stride == 0 && known_by_address(held, offset) &&
                    !holds_only_references(first(constant_field_pointer(ptr))) && reads_elements(user, Set{LLVM.Value}())
                push!(moved, (user, offset))
            end
        elseif isa(user, LLVM.FreezeInst) && !isa(ptr.value_type, LLVM.PointerType)
            found = slot_uses!(paths, todo, calls, moved, chosen, fn, user, offset, held, dl, dead, to_caller, stride)
        elseif isa(user, LLVM.ExtractValueInst)
            # `ptr` is a tuple or an object passed by value.
            off, ty = read_plan_aggregate_offset(dl, ptr.value_type, read_plan_extract_indices(user))
            for (at, path) in held
                at == ANY_OFFSET || offset + off <= at < offset + off + Int(LLVM.abi_size(dl, ty)) || continue
                if at == offset + off && isa(ty, LLVM.PointerType) && isempty(path.via)
                    reach!(paths, todo, user, path)
                elseif at == offset + off && isa(ty, LLVM.PointerType) && moved !== nothing
                    push!(moved, (user, offset + off))
                elseif at != ANY_OFFSET && read_plan_is_aggregate(ty)
                    inner = slot_uses!(
                        paths, todo, calls, moved, chosen, fn, user, offset + off, held, dl, dead, to_caller, stride,
                    )
                    inner === nothing || (found = inner)
                else
                    found = user
                end
            end
        elseif isa(user, LLVM.InsertValueInst) && moved !== nothing && stride == 0
            # Put into a tuple or an object that is no memory, or one of which another field is set.
            aggregate_only_used_in(dead, user) || only_keeps_alive(dead, user) || push!(moved, (user, offset))
        elseif isa(user, LLVM.StoreInst)
            if user.operands[1] == ptr && chosen !== nothing && !isa(ptr.value_type, LLVM.PointerType) &&
                    is_stack_slot(first(constant_field_pointer(user.operands[2])))
                push!(chosen, (user, offset))
            elseif user.operands[1] == ptr
                # Otherwise this hands the address to code the walk does not see.
                moved === nothing ? (found = user) : push!(moved, (user, offset))
            end
        elseif isa(user, LLVM.RetInst)
            # With `to_caller`, the caller follows what the memory holds (`returned_held`).
            to_caller || (found = user)
        elseif isa(user, LLVM.ICmpInst)
            # Comparing the address reads nothing.
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}()) || only_copied_from(user) || (found = user)
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            args = user.arguments
            if moved === nothing
                slot_call!(calls, user, ptr) || (found = user)
            elseif same_memory(user) !== nothing
                same_memory(user) == ptr && push!(moved, (user, offset))
            elseif (startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")) &&
                    args[2] == ptr && args[1] != ptr
                push!(moved, (user, offset))
            elseif stride == 0 && args[1] == ptr && reads_reference(user)
                # What it reads is followed with all that is known of such memory (`follow_element!`).
                push!(moved, (user, offset))
            elseif copies_elements(user)
                # `follow_copied_elements!`. The memory of the source only keeps the elements alive.
                copied_elements(user) == ptr && push!(moved, (user, offset))
            else
                slot_call!(calls, user, ptr) || (found = user)
            end
        else
            found = user
        end
        unseen === nothing && (unseen = found)
    end
    return unseen
end

# Runtime functions that give the value of a key in the table of an `IdDict`.
const TABLE_READS = ("jl_eqtable_get", "jl_eqtable_pop")

# Whether `call` is one of `ELEMENT_CALLS` that gives an element of an array or a `Memory` as it is stored
# there: a reference, as in a `Vector{Any}`. Of an element that is stored inline it would make a copy. So does a call
# that gives a value of the table of an `IdDict`.
function reads_reference(call::LLVM.CallInst)::Bool
    nm = public_runtime_name(called_function_name(call))
    nm in TABLE_READS && return true
    nm in ELEMENT_CALLS || return false
    legal, T, _ = abs_typeof(call.arguments[1], enzyme_context())
    # The type of a list that comes out of another list is not known. Enzyme only makes such calls for references
    # (`boxed_memory_getindex`).
    (legal && isa(T, DataType) && is_array_type(T)) || return true
    return !Base.allocatedinline(eltype(T))
end

# The byte at which the element is, seen from the first one, that `call` reads (`reads_reference`).
function element_place(call::LLVM.CallInst)::Int
    index = call.arguments[2]
    return isa(index, LLVM.ConstantInt) ? convert(Int, index) * sizeof(Int) : ANY_OFFSET
end

# The address from which `call` reads the element, if the index is worked out from it. From Julia 1.11 on, the index
# in a `Memory` is that address less the one of the first element in there, over the size of a pointer.
function element_address(call::LLVM.CallInst)::Union{Nothing, LLVM.Value}
    index = call.arguments[2]
    isa(index, LLVM.LShrInst) || isa(index, LLVM.AShrInst) || return nothing
    difference, by = index.operands[1], index.operands[2]
    (isa(by, LLVM.ConstantInt) && 1 << convert(Int, by) == sizeof(Int) && isa(difference, LLVM.SubInst)) || return nothing
    address, first_address = difference.operands[1], difference.operands[2]
    (isa(address, LLVM.PtrToIntInst) && isa(first_address, LLVM.PtrToIntInst)) || return nothing
    data = first_address.operands[1]
    isa(data, LLVM.LoadInst) || return nothing
    memory, at = constant_field_pointer(data.operands[1])
    (at == ELEMENT_POINTER_OFFSET && memory == first(constant_field_pointer(call.arguments[1]))) || return nothing
    return address.operands[1]
end

# Whether the element at `address`, which a pointer in an array leads to, may be the pointer with `path` that the
# memory of the array holds. `nothing` if `slots` does not tell where it is, seen from that pointer.
function is_at_address(
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, @nospecialize(address::LLVM.Value), path::StoragePath,
    )::Union{Nothing, Bool}
    elements, place = constant_field_pointer(address)
    isa(elements, LLVM.LoadInst) || return nothing
    array, pointer_at = constant_field_pointer(elements.operands[1])
    found = nothing
    for (at, other) in get(slots, array, ())
        (at == pointer_at && length(other.via) == length(path.via)) || continue
        same_path(with_via(other, other.via[2:end]), with_via(path, path.via[2:end])) || continue
        offsets_overlap(other.via[1], place) && return true
        found = false
    end
    return found
end

# Follow the element that `call` reads from memory which holds the pointers `held` lists, and which `call` gets
# `offset` bytes into it (`reads_reference`). An element may be more such memory, as a list in a list. If only the
# address tells which element it is, and `slots` does not know that yet, `by_address` receives the call, or without
# `by_address` it may be any. Returns whether a slot holds a pointer it did not.
function follow_element!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value}, call::LLVM.CallInst, offset::Int, held::Vector{Tuple{Int, StoragePath}},
        by_address::Union{Nothing, Vector{LLVM.Instruction}},
    )::Bool
    place = element_place(call)
    address = place == ANY_OFFSET ? element_address(call) : nothing
    changed = false
    for (at, path) in collect(held)
        if at != add_offsets(offset, ELEMENT_POINTER_OFFSET) || isempty(path.via)
            record_lost!(use, below(path), call)
            continue
        end
        # Behind the pointer to the elements, only what is at the place of this one counts.
        offsets_overlap(path.via[1], place) || continue
        if address !== nothing
            reached = is_at_address(slots, address, path)
            reached === false && continue
            if reached === nothing && by_address !== nothing
                call in by_address || push!(by_address, call)
                continue
            end
        end
        if length(path.via) == 1
            reach!(paths, todo, call, with_via(path, Int[]))
        else
            changed |= hold!(slots, call, path.via[2], with_via(path, path.via[3:end]))
        end
    end
    return changed
end

# Whether `call` is a runtime function that copies elements of an array or a `Memory` as they are stored there, to a
# new one or to one that it gets, or that returns an array with the same elements (`ARRAY_RESHAPES`).
function copies_elements(call::LLVM.CallInst)::Bool
    nm = public_runtime_name(called_function_name(call))
    return nm in REFERENCE_COPIES || nm in ("jl_array_copy", "jl_reshape_array", "jl_genericmemory_copy_slice")
end

# The operand that tells which elements such a call copies: the array (Julia 1.10), or the address of the first one.
function copied_elements(call::LLVM.CallInst)::LLVM.Value
    nm = public_runtime_name(called_function_name(call))
    nm == "jl_array_copy" && return call.arguments[1]
    (nm == "jl_genericmemory_copy_slice" || nm == "jl_reshape_array") && return call.arguments[2]
    return call.arguments[VERSION < v"1.11-" ? 3 : 4]
end

# Whether `call` makes another array of the elements of an array of references, as `reshape` does on Julia 1.10.
function is_reshaped_list(call::LLVM.CallInst)::Bool
    called_function_name(call) in ARRAY_RESHAPES && length(call.arguments) == 3 || return false
    legal, T, _ = abs_typeof(call, enzyme_context())
    return legal && isa(T, DataType) && is_array_type(T) && !Base.allocatedinline(eltype(T))
end

# How far `address`, which may be an integer, is behind the first element of the array that it is loaded from.
function element_offset(@nospecialize(address::LLVM.Value))::Int
    isa(address, LLVM.PtrToIntInst) && (address = address.operands[1])
    isa(address.value_type, LLVM.PointerType) || return ANY_OFFSET
    base, off = constant_field_pointer(address)
    return isa(base, LLVM.LoadInst) ? off : ANY_OFFSET
end

# Follow the elements that `call` copies (`copies_elements`) from memory which holds the pointers `held` lists and
# which `call` gets `from` bytes into it (`copied_elements`). Returns whether a slot holds a pointer it did not.
function follow_copied_elements!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, paths::Dict{LLVM.Value, StoragePath},
        call::LLVM.CallInst, from::Int, held::Vector{Tuple{Int, StoragePath}}, fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, summary::Bool,
    )::Bool
    nm = public_runtime_name(called_function_name(call))
    args = call.arguments
    changed = false
    for (at, path) in collect(held)
        if nm == "jl_array_copy" || nm == "jl_reshape_array"
            # That array has a header like the one it is made from.
            changed |= hold!(slots, call, offset_from(at, from), path)
            continue
        end
        if VERSION < v"1.11-"
            if at != from || isempty(path.via)
                record_lost!(use, below(path), call)
                continue
            end
            start = element_offset(args[4])
            at, path = path.via[1], with_via(path, path.via[2:end])
        else
            start = from
        end
        here = start == ANY_OFFSET ? ANY_OFFSET : offset_from(at, start)
        n = args[end]
        len = isa(n, LLVM.ConstantInt) ? convert(Int, n) * sizeof(Int) : typemax(Int)
        here == ANY_OFFSET || 0 <= here < len || continue
        if nm == "jl_genericmemory_copy_slice"
            changed |= hold!(slots, call, ELEMENT_POINTER_OFFSET, with_via(path, pushfirst!(copy(path.via), here)))
        elseif VERSION < v"1.11-"
            inside = with_via(path, pushfirst!(copy(path.via), add_offsets(element_offset(args[2]), here)))
            changed |= put_pointer!(use, slots, paths, call, args[1], 0, inside, fn, gutils, summaries, summary)
        else
            changed |= put_pointer!(use, slots, paths, call, args[2], here, path, fn, gutils, summaries, summary)
        end
    end
    return changed
end

# From Julia 1.11 on, an array has the address of its first element and, right behind it, the memory that has the
# elements. Whether a pointer with `path`, `at` bytes into memory which holds the pointers `held` lists, was put
# into the elements of an array through that address, as `push!` does it, so that nothing in `held` tells that the
# memory of the array has it too. The address of that memory is at byte `memory_at`.
function only_by_address(held::Vector{Tuple{Int, StoragePath}}, at::Int, path::StoragePath, memory_at::Int)::Bool
    (ELEMENT_POINTER_OFFSET != 0 && at != ANY_OFFSET && memory_at != ANY_OFFSET) || return false
    (at + ELEMENT_POINTER_OFFSET == memory_at && !isempty(path.via)) || return false
    for (other_at, other) in held
        (other_at == memory_at && length(other.via) == length(path.via) + 1) || continue
        other.via[1] == ELEMENT_POINTER_OFFSET && same_path(with_via(other, other.via[2:end]), path) && return false
    end
    return true
end

# Whether `slot` has nothing but references to objects, as the memory on the stack for those of a closure. A `Memory`
# there does not have its elements in the one behind it (`only_by_address`).
function holds_only_references(@nospecialize(slot::LLVM.Value))::Bool
    if isa(slot, LLVM.AllocaInst)
        ty = slot.allocated_type
        while isa(ty, LLVM.ArrayType)
            ty = eltype(ty)
        end
        return isa(ty, LLVM.PointerType) && LLVM.addrspace(ty) == Tracked
    end
    isa(slot, LLVM.Argument) || return false
    fn = slot.parent
    i = findfirst(==(slot), collect(fn.parameters))
    i === nothing && return false
    return gets_roots(fn, i) || haskey(fn.parameter_attributes[i], "enzymejl_returnRoots")
end

# Whether that holds for one of the pointers in `held`.
function known_by_address(held::Vector{Tuple{Int, StoragePath}}, memory_at::Int)::Bool
    for (at, path) in held
        only_by_address(held, at, path, memory_at) && return true
    end
    return false
end

# For when all else is followed (`follow_slots!`): record in `slots` what the memory of an array holds that a load in
# `by_address` loads, if only the address of the elements tells it. The place of an element in the memory is not known
# then. Once that is done, follow the calls in there that read an element of which nothing tells the place. Returns
# whether there is more to follow.
function connect_memories!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value}, by_address::Vector{LLVM.Instruction},
    )::Bool
    changed = false
    for load in by_address
        isa(load, LLVM.LoadInst) || continue
        base, off = constant_field_pointer(load.operands[1])
        held = get(slots, base, nothing)
        held === nothing && continue
        for (at, path) in collect(held)
            only_by_address(held, at, path, off) || continue
            changed |= hold!(slots, load, ELEMENT_POINTER_OFFSET, with_via(path, [ANY_OFFSET; path.via[2:end]]))
        end
    end
    changed && return true
    for call in by_address
        isa(call, LLVM.CallInst) || continue
        base, off = constant_field_pointer(call.arguments[1])
        held = get(slots, base, nothing)
        held === nothing && continue
        changed |= follow_element!(use, slots, paths, todo, call, off, held, nothing)
    end
    return changed || !isempty(todo)
end

# Whether `memory`, or what a branch chooses between it and other memory, goes to a call that reads an element of it
# (`reads_reference`).
function reads_elements(@nospecialize(memory::LLVM.Value), seen::Set{LLVM.Value})::Bool
    memory in seen && return false
    push!(seen, memory)
    for u in memory.uses
        user = u.user
        if isa(user, LLVM.CallInst)
            reads_reference(user) && user.arguments[1] == memory && return true
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
            reads_elements(user, seen) && return true
        end
    end
    return false
end

# Whether a load of `len` bytes at `offset`, or at that plus any multiple of `stride`, gets some
# of the pointer at `at`.
function reaches_pointer(at::Int, offset::Int, stride::Int, len::Int)::Bool
    stride == 0 && return at < offset + len && offset < at + sizeof(Int)
    past = mod(at - offset, stride)
    return past < len || stride - past < sizeof(Int)
end

# Those of the pointers `held` that `gep` may point to, whose base is at `offset`. The index of an element of a tuple in a
# struct, as the size of a matrix has, stays in that tuple.
function held_in_tuple(
        held::Vector{Tuple{Int, StoragePath}}, gep::LLVM.GetElementPtrInst, offset::Int, dl::LLVM.DataLayout,
    )::Vector{Tuple{Int, StoragePath}}
    ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    for (i, idx) in enumerate(gep.operands[2:end])
        if i > 1 && isa(ty, LLVM.StructType)
            field = convert(Int, idx::LLVM.ConstantInt)
            offset += Int(LLVM.offsetof(dl, ty, field + 1))
            ty = ty.elements[field + 1]
            continue
        elseif !isa(idx, LLVM.ConstantInt)
            (i > 1 && isa(ty, LLVM.ArrayType)) || return held
            stop = offset + Int(LLVM.abi_size(dl, ty))
            reached = Tuple{Int, StoragePath}[]
            for (at, path) in held
                (at == ANY_OFFSET || (at < stop && offset < at + sizeof(Int))) && push!(reached, (at, path))
            end
            return reached
        end
        i > 1 && (ty = ty.element_type)
        offset += convert(Int, idx) * Int(LLVM.abi_size(dl, ty))
    end
    return held
end

# Where `gep` points, in bytes from its base: at the first number, or if the second one is not
# 0 at that plus a multiple of it, which is only known when the function runs.
function gep_position(gep::LLVM.GetElementPtrInst, dl::LLVM.DataLayout)::Tuple{Int, Int}
    off = constant_gep_offset(gep)
    off === nothing || return off, 0
    ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    offset = stride = 0
    for (i, idx) in enumerate(gep.operands[2:end])
        if i > 1 && isa(ty, LLVM.StructType)
            field = convert(Int, idx::LLVM.ConstantInt)
            offset += Int(LLVM.offsetof(dl, ty, field + 1))
            ty = ty.elements[field + 1]
            continue
        end
        i > 1 && (ty = ty.element_type)
        size = Int(LLVM.abi_size(dl, ty))
        first, step = index_position(idx)
        offset += size * first
        stride = gcd(stride, size * step)
    end
    return offset, stride
end

# The number `idx` as a known number and what the rest of it is a multiple of (0: there is none).
function index_position(@nospecialize(idx::LLVM.Value))::Tuple{Int, Int}
    isa(idx, LLVM.ConstantInt) && return convert(Int, idx), 0
    (isa(idx, LLVM.AddInst) || isa(idx, LLVM.MulInst) || isa(idx, LLVM.ShlInst)) || return 0, 1
    by = idx.operands[2]
    isa(by, LLVM.ConstantInt) || return 0, 1
    first, step = index_position(idx.operands[1])
    by = convert(Int, by)
    isa(idx, LLVM.AddInst) && return first + by, step
    isa(idx, LLVM.ShlInst) && (by = 1 << by)
    return first * by, step * by
end

# Whether `call`, which receives `ptr`, a pointer into memory holding pointers into
# the object, reads none of them, or is a call into a body that `calls` receives to
# be walked (`slot_uses!`). Writing into the memory reads nothing: libEnzyme zeroes
# a stack slot it moves to the heap with a call marked `enzyme_zerostack`.
function slot_call!(calls::Vector{LLVM.CallInst}, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    nm = called_function_name(call)
    (is_storage_neutral_call(nm) || haskey(call.metadata, "enzyme_zerostack")) && return true
    startswith(nm, "llvm.memset.") && return call.operands[2] != ptr
    # A copy into the elements (`runtime_copy_use!`).
    public_runtime_name(nm) in REFERENCE_COPIES && return ptr != call.arguments[3] && ptr != call.arguments[4]
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        # A copy out of the memory hands its pointers on.
        return call.operands[2] != ptr && call.operands[1] == ptr
    end
    called = call.called_operand
    if called != ptr && stored_in_dict(call) !== nothing
        push!(calls, call)
        return true
    end
    (called != ptr && isa(called, LLVM.Function) && !isempty(called.blocks)) || return false
    for (i, op) in enumerate(call.arguments)
        op == ptr && i > length(called.parameters) && return false
    end
    push!(calls, call)
    return true
end

# Whether the parameter `param` is an array of numbers. All that it leads to is one block, even if it comes from an error
# with more than that.
function gets_number_array(param::LLVM.Argument)::Bool
    T = abs_typeof(param, enzyme_context())[2]
    return T !== nothing && T <: Array && isconcretetype(T) && isbitstype(eltype(T))
end

"""
    body_call_use!(use, slots, paths, todo, call, fn, gutils, summaries, dead, summary, errors)::Bool

What `call`, a call into a body, does with the object, which it reaches through
operands that point into it and through operands that point to memory in `slots`.
Without such memory its callee is summarized from each of those operands alone, so
that every call of it shares the summary; with it, from all of them together
(`callee_storage_use`): Julia 1.11 and 1.12 grow a vector in a closure that gets the
vector and its data pointer in such memory, and only together do they show that the
closure moves the elements (`relocates_block!`). Stores in the callee count when an
operand that does not point into the object may be active, the memory included
unless nothing active is reached through it (`brings_only_object`). A copy that the call itself puts
into such memory is not there yet when it runs (`makes_copy`). An operand that leads to the object through a caught error
may bring a number, too (`in_error`), and so may an error that the callee reads itself (`fetches_number`). `summaries.rules` says
what counts of a function with a custom rule (`has_own_shadows`). Returns whether a slot
holds a pointer it did not.
"""
function body_call_use!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        call::LLVM.CallInst,
        fn::LLVM.Function,
        gutils::Union{Nothing, GradientUtils},
        summaries::StorageSummaries,
        dead::Set{LLVM.BasicBlock},
        summary::Bool,
        errors::Vector{RuleError},
    )::Bool
    stored = stored_in_dict(call)
    stored === nothing ||
        return follow_dict_store!(use, slots, paths, call, stored..., fn, gutils, summaries, summary)
    called = call.called_operand::LLVM.Function
    ruled = has_own_shadows(called)
    within = summaries
    if ruled
        summaries.rules == RULES_SKIPPED && return false
        (summaries.copies_only || summaries.rules != RULES_FOLLOWED) && (summaries.met_rule[] = true)
        ruled = !(summaries.rules in (RULES_FOLLOWED, IN_RULE))
        bodies = summaries.bodies
        bodies === nothing || (within = bodies)
    end
    direct = Tuple{Int, StoragePath}[]
    held = Tuple{Int, Int, StoragePath}[]
    for (i, op) in enumerate(call.arguments)
        i <= length(called.parameters) || continue
        path = get(paths, op, nothing)
        path === nothing || push!(direct, (i, path))
        base, off = constant_field_pointer(op)
        haskey(paths, base) && continue
        inside = get(slots, base, nothing)
        inside === nothing && continue
        for (at, held_path) in inside
            (at == ANY_OFFSET || at >= off) && !makes_copy(summaries, call, held_path.copy) || continue
            held_path = held_by_call(call, base, at, held_path, fn, paths, slots)
            held_path === nothing || push!(held, (i, offset_from(at, off), held_path))
        end
    end
    positions = Int[]
    mixed = Int[]
    for (i, path) in direct
        other = in_error(path) || may_be_other(call.arguments[i], paths, slots, Set{LLVM.Value}())
        push!(other ? mixed : positions, i)
    end
    fetched = fetches_number(errors, call, paths, gutils, summaries)
    active = fetched || has_other_active_operand(gutils, call, positions, summaries)
    handed = Int[]
    for (i, path) in (summaries.direct ? () : direct)
        path.copy != 0 && may_be_active(gutils, call.arguments[i], summaries) && push!(handed, path.copy)
    end
    forget_handed!(use, call)
    # In a summary, the caller knows whether what it hands over holds a derivative.
    summary && !isempty(handed) && (active = true)
    if active && gutils !== nothing && !isempty(held)
        for (i, _, _) in held
            base, _ = constant_field_pointer(call.arguments[i])
            i in positions && continue
            known, only = get(summaries.constant_slots, base, (-1, false))
            if known != length(paths)
                only = brings_only_object(gutils, base, paths, dead, summaries)
                summaries.constant_slots[base] = (length(paths), only)
            end
            only && push!(positions, i)
        end
        active = fetched || has_other_active_operand(gutils, call, positions, summaries)
    end
    if !summary
        (isempty(direct) && count_held(called, held) == 1) ? push!(summaries.one_slot, call) : delete!(summaries.one_slot, call)
    end
    changed = false
    if isempty(held)
        inners = CalleeUse[]
        for (i, path) in direct
            # A callee that gets what a copy refers to uses the shadow of that copy.
            # If it gets the header of a copied array (Julia 1.10), the element
            # block one load away still belongs to the copy.
            in_copy = path.copy > 0
            own = in_own_block(path) ? path.own - length(path.fields) : BESIDE_ACTIVE
            from = in_copy ? StoragePath(Int[], 0, false, path.copy, own) : in_error(path) ? error_path() : object_path()
            inner = callee_storage_use(called, Tuple{Int, StoragePath}[(i, from)], held, within)::StorageUse
            ruled && (inner = part_beside_rule(inner, summaries.rules))
            beside = followed_beside!(use, call, call.arguments[i], inner, paths, summaries, fn.parent.datalayout)
            stores = active
            if active && i in mixed
                # If this operand is not the object, what the call stores through it does not go there. Two parts of
                # an error are two objects, and the error itself leads to all that it holds.
                caught = in_error(path)
                same = copy(positions)
                for j in mixed
                    (i == j || !caught && chosen_together(call.arguments[i], call.arguments[j], paths)) && push!(same, j)
                end
                stores = fetched || (summary && !isempty(handed)) || has_other_active_operand(gutils, call, same, summaries) ||
                    (caught && !gets_number_array(called.parameters[i]))
            end
            changed |= apply_callee_use!(
                use, slots, paths, todo, call, fn, summary, stores, inner, path, asks_for_check(called.parameters[i]),
                summaries, in_copy ? Int[path.copy] : Int[], gutils, handed, positions, beside,
            )
            with = CalleeUse(inner, i, path, stores, beside)
            stores && !isempty(beside) && late_beside!(use, call, with, summaries)
            push!(inners, with)
        end
        summaries.direct && active && misused_together(inners, summaries) && push!(use.misused, (call, call))
        summaries.copies_only && active && late_together!(use, call, inners, summaries)
        return changed
    end
    inner = callee_storage_use(called, direct, held, within)
    if inner === nothing
        # The callee is being summarized with such memory already, further up.
        for (i, _) in direct
            lose_beside!(use, call, pointers_beside_object(call.arguments[i], paths, fn.parent.datalayout))
        end
        for (_, path) in direct
            record_lost!(use, below(path), call)
        end
        for (_, _, path) in held
            record_lost!(use, below(path), call)
        end
        return false
    end
    ruled && (inner = part_beside_rule(inner, summaries.rules))
    passed = Int[]
    for (_, path) in direct
        push!(passed, passed_number(path))
    end
    for (_, _, path) in held
        push!(passed, passed_number(path))
    end
    # The summary does not say which operand it reached a place through.
    for (i, _) in direct
        lose_beside!(use, call, pointers_beside_object(call.arguments[i], paths, fn.parent.datalayout))
    end
    # A callee may store through one of two pointers to an array, and a function with a custom rule read through
    # the other. No walk compares the two, so an array that the callee stores to counts as lost there.
    summaries.rules == RULES_SKIPPED && reaches_rule(called) && lose_twice_held!(use, call, held, inner)
    summaries.copies_only && active && late_with_held!(use, call, direct, held, inner)
    return apply_callee_use!(
        use, slots, paths, todo, call, fn, summary, active, inner, object_path(), false, summaries, passed, gutils, handed, positions,
        Tuple{Int, StoragePath}[],
    )
end

# One operand of `call` may hold two pointers to one array (`held` as in `body_call_use!`), such as the array and
# its `vec`, or an object and an array in it. If the callee, which does `inner` with them, stores there, count the
# array as lost. If not, it may still read there what was stored before the call.
function lose_twice_held!(
        use::StorageUse, call::LLVM.CallInst, held::Vector{Tuple{Int, Int, StoragePath}}, inner::StorageUse,
    )::Nothing
    for (k, (i, at, path)) in enumerate(held), l in 1:(k - 1)
        j, other_at, other = held[l]
        (i == j && at != other_at && path.copy == other.copy && same_place(below(path), below(other))) || continue
        place = below(length(path.fields) < length(other.fields) ? other : path)
        # Not certainly through the array that `vec` made (`kept_in_reshaped`).
        path.own == other.own || (place = with_own(place, 0))
        if stores_to(inner, place)
            record_lost!(use, place, call)
        else
            record_access!(use.reads, place, call)
        end
    end
    return nothing
end

# Whether a function that does `use` with the object stores at `place`.
function stores_to(use::StorageUse, place::StoragePath)::Bool
    for (at, _) in all_accesses(use.stores)
        same_place(at, place) && return true
    end
    return false
end

# Whether a custom rule decides which shadow `fn` returns for a constant argument, so that the
# numbers written there may be read back through it. Not `reshape`: Enzyme's own rule for it gives
# a new shadow in each call.
has_own_shadows(fn::LLVM.Function)::Bool = custom_rule_callee(fn) && !is_reshape(fn)

# Whether `inst` calls such a function.
calls_ruled(inst::LLVM.Instruction)::Bool =
    isa(inst, LLVM.CallInst) && isa(inst.called_operand, LLVM.Function) && has_own_shadows(inst.called_operand)

# Whether `fn`, a function with a custom rule, is a method of `reshape`.
function is_reshape(fn::LLVM.Function)::Bool
    mi, _ = enzyme_custom_extract_mi(fn, false)
    return mi !== nothing && Base.unwrap_unionall(mi.specTypes).parameters[1] === typeof(Base.reshape)
end

# Whether `call` calls Enzyme's own rule for `reshape`.
calls_reshape(call::LLVM.CallInst)::Bool =
    isa(call.called_operand, LLVM.Function) && custom_rule_callee(call.called_operand) && is_reshape(call.called_operand)

# Of what a callee with a custom rule does with the object (`use`), what a walk with `rules` counts.
part_beside_rule(use::StorageUse, rules::Int)::StorageUse = rules == RULE_BODIES ? without_results(use) : only_results(use)

# Of what a callee does with the object, all but where it leaves pointers into it, and what only
# counts for the derivative of its body.
without_results(use::StorageUse)::StorageUse = StorageUse(
    use.stores, beside_scratch(use.reads, use.stores), use.loads,
    nothing, Tuple{Int, Int, StoragePath, LLVM.Instruction}[], Tuple{Int, StoragePath}[],
    beside_scratch(use.lost, use.stores),
    Tuple{LLVM.Instruction, LLVM.Instruction}[], Tuple{LLVM.Instruction, Int, Bool}[],
    Dict{Tuple{LLVM.Instruction, Int}, Vector{StoragePath}}(),
    Dict{LLVM.Instruction, Tuple{Bool, Bool}}(), Dict{LLVM.Instruction, Vector{StoragePath}}(),
    Tuple{LLVM.CallInst, Int, LLVM.Instruction, StoragePath, Bool}[],
    Tuple{LLVM.CallInst, Vector{Int}, StoragePath, Vector{StoragePath}}[],
    Dict{LLVM.CallInst, Vector{StoragePath}}(), use.fed_back, use.reread, use.called_reread, use.moved,
    use.reread_moves, Tuple{StoragePath, LLVM.Instruction, Vector{Int}, Bool}[],
    Dict{LLVM.CallInst, Vector{Tuple{Int, StoragePath, StoragePath}}}(),
)

# The accesses in `accesses`, the reads of a function with a custom rule or where it hands pointers to unknown
# code, that may see what its caller stored. Such a function may use an array as scratch memory of its own, for
# which its rule accounts. A load that can only happen before a store sees the caller's
# value, even when the function reuses the very same location for its own result.
function beside_scratch(accesses::StorageAccesses, stores::StorageAccesses)::StorageAccesses
    found = StorageAccesses(accesses.per_block, accesses.latest)
    written = all_accesses(stores)
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (at, inst) in all_accesses(accesses)
        own = false
        for (to, write) in written
            to.copy == at.copy && to.fields == at.fields && (at.deep || to.deep || offsets_overlap(to.offset, at.offset)) || continue
            inst isa LLVM.LoadInst && write isa LLVM.StoreInst && inst.parent.parent == write.parent.parent &&
                !may_follow(inst, write, after) && continue
            own = true
            break
        end
        own || push!(found.found, (at, inst))
    end
    return found
end

# Of what a callee does with the object, only where it leaves pointers into it.
only_results(use::StorageUse)::StorageUse = StorageUse(
    StorageAccesses(false, false), StorageAccesses(false, true), StorageAccesses(false, true),
    use.returned, use.outputs, use.returned_held, StorageAccesses(false, false),
    Tuple{LLVM.Instruction, LLVM.Instruction}[], Tuple{LLVM.Instruction, Int, Bool}[],
    Dict{Tuple{LLVM.Instruction, Int}, Vector{StoragePath}}(),
    Dict{LLVM.Instruction, Tuple{Bool, Bool}}(), Dict{LLVM.Instruction, Vector{StoragePath}}(),
    Tuple{LLVM.CallInst, Int, LLVM.Instruction, StoragePath, Bool}[],
    Tuple{LLVM.CallInst, Vector{Int}, StoragePath, Vector{StoragePath}}[],
    Dict{LLVM.CallInst, Vector{StoragePath}}(), Tuple{StoragePath, StoragePath}[],
    StoragePath[], Tuple{LLVM.CallInst, StoragePath}[], Tuple{LLVM.CallInst, StoragePath, StoragePath, Bool}[],
    Tuple{StoragePath, StoragePath}[],
    Tuple{StoragePath, LLVM.Instruction, Vector{Int}, Bool}[],
    Dict{LLVM.CallInst, Vector{Tuple{Int, StoragePath, StoragePath}}}(),
)

# Whether parameter `i` of `fn` is the second array that Julia passes from 1.12 on, with the
# objects that the argument before it refers to.
gets_roots(fn::LLVM.Function, i::Int)::Bool = haskey(fn.parameter_attributes[i], "enzymejl_rooted_typ")

# Whether parameter `i` of `fn` is such an array and the one before it is the rest of the same argument, which has the
# pointers, too. LLVM can remove that from `fn`.
function repeats_pointers(fn::LLVM.Function, i::Int)::Bool
    i > 1 && gets_roots(fn, i) || return false
    T, _ = enzyme_extract_parm_type(fn, i - 1, false)
    return T !== nothing && custom_rule_rooted_type(fn, i) === T
end

# How often the object is in the memory that a call of `fn` gets, where `held` says at which parameter. A pointer that the
# call gets twice for one argument counts once. The caller may have left it out of the first of the two.
function count_held(fn::LLVM.Function, held::Vector{Tuple{Int, Int, StoragePath}})::Int
    at = zeros(Int, length(fn.parameters))
    for (i, _, _) in held
        at[i] += 1
    end
    count = 0
    for (i, n) in enumerate(at)
        count += n > 0 && repeats_pointers(fn, i) ? max(n - at[i - 1], 0) : n
    end
    return count
end

# Whether the stack slot `slot` is such an array. It has the pointers of a tuple or an object one
# after the other, not at their places in it.
function holds_roots(@nospecialize(slot::LLVM.Value))::Bool
    for u in slot.uses
        call = u.user
        (isa(call, LLVM.CallInst) && isa(call.called_operand, LLVM.Function)) || continue
        called = call.called_operand::LLVM.Function
        for (i, op) in enumerate(call.arguments)
            op == slot && i <= length(called.parameters) && gets_roots(called, i) && return true
        end
    end
    return false
end

# What a callee does with the pointer into the object that it receives as parameter `position`: `use`,
# relative to `base`, where that points, and whether what it stores may be active. `beside` are the
# pointers that lie beside the object there (`followed_beside!`).
struct CalleeUse
    use::StorageUse
    position::Int
    base::StoragePath
    stores::Bool
    beside::Vector{Tuple{Int, StoragePath}}
end

# Whether a callee stores through one of the pointers into the object it receives and reads
# through another: `inners` has what it does with each. The
# summaries of single pointers do not give the order of such accesses.
function misused_together(inners::Vector{CalleeUse}, summaries::StorageSummaries)::Bool
    for writer in inners, reader in inners
        (writer.position == reader.position || !writer.stores) && continue
        for (written, _) in writer.use.stores, (read_at, _) in reader.use.reads
            may_miss(summaries, extend_path(writer.base, written), extend_path(reader.base, read_at)) && return true
        end
    end
    return false
end

# The same for what goes through no copy, with `StorageSummaries.copies_only`: then `call` is late.
function late_together!(
        use::StorageUse, call::LLVM.CallInst, inners::Vector{CalleeUse}, summaries::StorageSummaries,
    )::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for writer in inners, reader in inners
        (writer.position == reader.position || !writer.stores) && continue
        for (rel_written, _) in writer.use.stores, (rel_read, _) in reader.use.reads
            written, read_at = extend_path(writer.base, rel_written), extend_path(reader.base, rel_read)
            may_overlap(written, read_at) && !kept_in_reshaped(written, read_at) &&
                add_late!(use, call, true, in_reshaped(written) && in_view(written), summaries.dispatched ? read_at : written)
        end
        isempty(writer.beside) && isempty(reader.beside) && continue
        for (rel_written, store) in all_accesses(writer.use.stores), (rel_read, read) in all_accesses(reader.use.reads)
            late_through_beside!(use, call, writer, rel_written, store, reader, rel_read, read, summaries, after)
        end
    end
    return nothing
end

# Whether the callee of `call` stores into the object and reads that where only the caller can tell, as it
# reaches one of the two places through a pointer that lies beside the object. Then the store is late.
function late_beside!(use::StorageUse, call::LLVM.CallInst, inner::CalleeUse, summaries::StorageSummaries)::Nothing
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (rel_written, store) in all_accesses(inner.use.stores), (rel_read, read) in all_accesses(inner.use.reads)
        late_through_beside!(use, call, inner, rel_written, store, inner, rel_read, read, summaries, after)
    end
    return nothing
end

# Hand on the stores that `inner` has as late, the summary of the callee of `call` with memory that holds
# pointers into the object: what that does through one of its parameters `direct` alone does not show that a
# read through such a pointer may see them.
function late_with_held!(
        use::StorageUse, call::LLVM.CallInst, direct::Vector{Tuple{Int, StoragePath}},
        held::Vector{Tuple{Int, Int, StoragePath}}, inner::StorageUse,
    )::Nothing
    for (store, (_, viewed)) in inner.late, written in with_sources(inner, inner.late_at[store])
        for (i, path) in direct
            add_late_within!(use, call, i, store, object_path(), path, written, viewed)
        end
        for (i, at, path) in held
            add_late_within!(use, call, i, store, StoragePath(pushfirst!(copy(path.via), at), 0, false), path, written, viewed)
        end
    end
    return nothing
end

# Note that what `store` leaves at `written` in the callee of `call` is lost, if it is reached through a pointer
# to `path` that the callee finds at `from`, relative to its parameter `i`.
function add_late_within!(
        use::StorageUse, call::LLVM.CallInst, i::Int, store::LLVM.Instruction, from::StoragePath, path::StoragePath,
        written::StoragePath, viewed::Bool,
    )::Nothing
    rel = path.copy == 0 ? place_from(path, written) : nothing
    rel === nothing && return nothing
    entry = (call, i, store, extend_path(from, rel), viewed)
    entry in use.late_within || push!(use.late_within, entry)
    return nothing
end

# Where `place` is relative to a pointer to `base`, or `nothing` if it is not reached through that.
function place_from(base::StoragePath, place::StoragePath)::Union{Nothing, StoragePath}
    n = length(base.fields)
    if base.deep || length(place.fields) < n || (place.deep && length(place.fields) == n)
        return same_place(below(base), place) ? below(object_path()) : nothing
    end
    starts_with(place.fields, base.fields) || return nothing
    length(place.fields) == n && return StoragePath(Int[], behind(place.offset, base), false)
    return StoragePath(pushfirst!(place.fields[(n + 2):end], behind(place.fields[n + 1], base)), place.offset, place.deep)
end

# How far the byte `at` of the block that a pointer to `base` points into is behind that pointer.
behind(at::Int, base::StoragePath)::Int = base.offset == ANY_OFFSET ? ANY_OFFSET : offset_from(at, base.offset)

# Make `store`, which the callee of `call` does at `rel_written`, late if `read` at `rel_read` may see it, but only
# through a pointer beside the object. If one of them goes through a copy, `call` misuses the object.
function late_through_beside!(
        use::StorageUse, call::LLVM.CallInst, writer::CalleeUse, rel_written::StoragePath, store::LLVM.Instruction,
        reader::CalleeUse, rel_read::StoragePath, read::LLVM.Instruction, summaries::StorageSummaries,
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Nothing
    direct, read_direct = extend_path(writer.base, rel_written), extend_path(reader.base, rel_read)
    may_overlap(direct, read_direct) && return nothing
    written, read_at = through_beside(direct, writer.beside), through_beside(read_direct, reader.beside)
    (may_overlap(written, read_at) && !kept_in_reshaped(written, read_at)) || return nothing
    # A function that the callee calls may do both, and nothing here gives the order. What it stores
    # through the object itself counts as read after that.
    both = store == read && isa(store, LLVM.CallInst) && differentiates_body(store.called_operand) && same_path(written, direct)
    (both || may_follow(read, store, after)) || return nothing
    if may_miss(summaries, written, read_at)
        isempty(use.misused) && push!(use.misused, (call, call))
        return nothing
    end
    viewed = in_reshaped(written) && in_view(written)
    add_late!(use, call, false, viewed, summaries.dispatched ? read_at : written)
    entry = (call, writer.position, store, rel_written, viewed)
    entry in use.late_within || push!(use.late_within, entry)
    return nothing
end

# How `CONSTANT_STORAGE_CHECK` checks its argument: for any use as temporary storage, for one
# that goes through a copy, or for the store that comes next (`late`). With `CHECK_STORE_BELOW` the
# argument is a tuple or an object passed by value, or points to one. `CHECK_CALL` is for a call that comes
# next, only for what no check in the callee sees (`UNCHECKED_BELOW`).
const CHECK_ALL = 0
const CHECK_COPIES = 1
const CHECK_STORE = 2
const CHECK_STORE_BELOW = 3
const CHECK_CALL = 4
# A custom rule may have returned either of two buffers. The marker before the read
# carries the number stored and the comparison of the two addresses.
const CHECK_SELECTED = 5
# The marker before a helper call carries the overlap of the selected array
# (or the parent of the selected view) with an array in the constant argument.
const CHECK_BUFFER = 6
const CHECK_VIEW_PARENT = 7
# For the store that comes next, through an error that the program caught (`mark_caught_error_stores!`), and for an
# operand of the dynamic call that comes next (`caught_operand_share`).
const CHECK_CAUGHT = 8
const CHECK_CAUGHT_OPERAND = 9
storage_check_kind(check::LLVM.CallInst)::Int = convert(Int, check.arguments[2]::LLVM.ConstantInt)

# Whether the function of `param` asks for a check of it (`mark_constant_storage!`).
function asks_for_check(@nospecialize(param::LLVM.Value))::Bool
    for u in param.uses
        user = u.user
        called_function_name(user) == CONSTANT_STORAGE_CHECK && storage_check_kind(user) < CHECK_STORE && return true
        isa(user, LLVM.ExtractValueInst) && asks_for_check(user) && return true
    end
    return false
end

# A pointer in `val`, an argument that holds one: `val` itself, or the first in a tuple or
# object passed by value.
function first_pointer!(B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value))::LLVM.Value
    while !isa(val.value_type, LLVM.PointerType)
        ty = val.value_type
        i = isa(ty, LLVM.StructType) ? findfirst(holds_pointer, collect(LLVM.elements(ty)))::Int - 1 : 0
        val = extract_value!(B, val, i)
    end
    return val
end

# Where `rel`, a place in the summary of what the callee of `call` does with the object, relative to `base`, is
# in the object.
place_in_caller(
    summaries::StorageSummaries, call::LLVM.CallInst, base::StoragePath, rel::StoragePath, passed::Vector{Int},
    beside::Vector{Tuple{Int, StoragePath}},
)::StoragePath = through_beside(extend_path(base, path_in_caller(summaries, call, rel, passed)), beside)

# Add what the callee of `call` does with the object (`inner`, relative to `base`) to
# `use`, as done by `call`: its stores only if `active`, or if it gets the shadows `handed` and
# one of them holds a derivative (`add_handed!`). A read of what the callee itself
# stores is left to the callee if that is `checked` with its own activity analysis. Returns
# whether a slot holds a pointer it did not.
function apply_callee_use!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        call::LLVM.CallInst,
        fn::LLVM.Function,
        summary::Bool,
        active::Bool,
        inner::StorageUse,
        base::StoragePath,
        checked::Bool,
        summaries::StorageSummaries,
        passed::Vector{Int},
        gutils::Union{Nothing, GradientUtils},
        handed::Vector{Int},
        own::Vector{Int},
        beside::Vector{Tuple{Int, StoragePath}},
    )::Bool
    for (rel, _, from, read) in inner.placed
        at = place_in_caller(summaries, call, base, rel, passed, beside)
        add_placed!(use, call, at, from, read && !checked, own, paths, fn, gutils, summaries, summary)
    end
    if !active && !isempty(handed)
        for (rel, _) in inner.stores
            push!(use.handed, (call, handed, place_in_caller(summaries, call, base, rel, passed, beside), StoragePath[]))
        end
        reads = get!(Vector{StoragePath}, use.handed_reads, call)
        for (rel, _) in inner.reads
            push!(reads, place_in_caller(summaries, call, base, rel, passed, beside))
        end
    end
    if summaries.copies_only
        for (from, to) in inner.fed_back
            read = false
            for (read_from, read_to) in inner.reread_moves
                read = read || same_place(read_from, from) && same_place(read_to, to)
            end
            from = place_in_caller(summaries, call, base, from, passed, beside)
            to = place_in_caller(summaries, call, base, to, passed, beside)
            record_move!(use.fed_back, from, to)
            push!(use.moved, (call, from, to, read))
        end
    elseif summaries.direct
        hand_on!(use, call, active, inner, base, summaries, passed, beside)
    end
    if active
        for (rel, _) in inner.stores
            record_access!(use.stores, place_in_caller(summaries, call, base, rel, passed, beside), call)
        end
        (checked || isempty(inner.misused)) || push!(use.misused, (call, call))
        in_reshaped(base) || add_callee_late!(use, call, inner, base, summaries, passed, beside)
    end
    for (rel, _) in inner.lost
        record_access!(use.lost, place_in_caller(summaries, call, base, rel, passed, beside), call)
    end
    for (rel, read) in inner.reads
        at = place_in_caller(summaries, call, base, rel, passed, beside)
        record_access!(use.reads, at, call)
        if active && summaries.copies_only && in_reshaped(rel) && in_view(rel) && in_reshaped(at)
            note_refilled_view!(summaries, call, inner, rel, read, reshaped_header(at))
        end
    end
    for (rel, _) in inner.loads
        record_access!(use.loads, place_in_caller(summaries, call, base, rel, passed, beside), call)
    end
    if inner.returned !== nothing && (isa(call.value_type, LLVM.PointerType) || isa(call.value_type, LLVM.IntegerType))
        reach!(paths, todo, call, place_in_caller(summaries, call, base, inner.returned, passed, beside))
    end
    changed = false
    for (at, rel) in inner.returned_held
        if isa(call.value_type, LLVM.PointerType) || (summaries.direct && read_plan_is_aggregate(call.value_type))
            to = place_in_caller(summaries, call, base, rel, passed, beside)
            if to.copy == 0 && has_shadow_beside(gutils, summaries) && !is_constant_value(gutils, call)
                # What the call returns, such as the header that `vec` makes, has one shadow, and
                # all that is reached through it shares that.
                to = beside_active(summaries, call, to)
            elseif to.copy == 0 && summaries.copies_only && calls_reshape(call)
                to = through_reshaped(to, copy_tag(summaries, call))
            elseif !isempty(to.via)
                to = in_other_memory(to, fn, slots)
            end
            changed |= hold!(slots, call, at, to)
        else
            record_lost!(use, below(place_in_caller(summaries, call, base, rel, passed, beside)), call)
        end
    end
    for (position, at, rel, _) in inner.outputs
        put = place_in_caller(summaries, call, base, rel, passed, beside)
        changed |= put_pointer!(use, slots, paths, call, call.arguments[position], at, put, fn, gutils, summaries, summary)
    end
    return changed
end

# Only a view of an array made here, with a write before the read in the
# same block. Any read that can see the previous call's numbers rules it out.
function note_refilled_view!(
        summaries::StorageSummaries, call::LLVM.CallInst, inner::StorageUse,
        rel::StoragePath, read::LLVM.Instruction, header::Int,
    )::Nothing
    local_header = reshaped_header(rel)
    (header > 0 && local_header > 0 && get(summaries.copies, (call, local_header), 0) == header) || return nothing
    get(summaries.refilled, header, local_header) == local_header || return nothing
    for (written, store) in inner.stores
        (written.own == rel.own && same_place(written, rel)) || continue
        (store.parent == read.parent && comes_before(store, read)) || continue
        for (path, earlier) in inner.reads.repeats
            if same_path(path, rel) && earlier.parent == store.parent && !comes_before(store, earlier)
                summaries.refilled[header] = 0
                return nothing
            end
        end
        summaries.refilled[header] = local_header
        return nothing
    end
    summaries.refilled[header] = 0
    return nothing
end

# Make `call` late for each store that its callee (`inner`) has as late.
function add_callee_late!(
        use::StorageUse, call::LLVM.CallInst, inner::StorageUse, base::StoragePath, summaries::StorageSummaries,
        passed::Vector{Int}, beside::Vector{Tuple{Int, StoragePath}},
    )::Nothing
    for (store, (_, viewed)) in inner.late, written in inner.late_at[store]
        add_late!(use, call, false, viewed, place_in_caller(summaries, call, base, written, passed, beside))
    end
    return nothing
end

# Record in `use.handed` what the callee of `call` stores into an object without a shadow
# though it gets nothing active: the numbers it moves may be what the caller stored there
# before (`add_handed!`). If the call is `active`, these are only the places it moves a number to,
# and the stores of a call in the callee that itself gets nothing active.
function hand_on!(
        use::StorageUse, call::LLVM.CallInst, active::Bool, inner::StorageUse, base::StoragePath,
        summaries::StorageSummaries, passed::Vector{Int}, beside::Vector{Tuple{Int, StoragePath}},
    )::Nothing
    reads = StoragePath[]
    for (rel, _) in inner.reads
        at = place_in_caller(summaries, call, base, rel, passed, beside)
        in_own_block(at) || push!(reads, at)
    end
    moves = Tuple{StoragePath, StoragePath}[]
    for (from, to) in inner.fed_back
        from = place_in_caller(summaries, call, base, from, passed, beside)
        to = place_in_caller(summaries, call, base, to, passed, beside)
        record_move!(moves, from, to)
        record_move!(use.fed_back, from, to)
    end
    append!(get!(Vector{StoragePath}, use.handed_reads, call), reads)
    for rel in inner.reread
        at = place_in_caller(summaries, call, base, rel, passed, beside)
        in_own_block(at) || push!(use.called_reread, (call, at))
    end
    for (rel, _) in inner.stores
        at = place_in_caller(summaries, call, base, rel, passed, beside)
        (active && isempty(moved_into(moves, at))) || hand_on!(use, call, at, moves)
    end
    for (_, _, rel, _) in inner.handed
        hand_on!(use, call, place_in_caller(summaries, call, base, rel, passed, beside), moves)
    end
    return nothing
end

function hand_on!(
        use::StorageUse, call::LLVM.CallInst, at::StoragePath, moves::Vector{Tuple{StoragePath, StoragePath}},
    )::Nothing
    in_own_block(at) && return nothing
    moved = moved_into(moves, at)
    for (known_call, _, known, known_moved) in use.handed
        if known_call == call && same_path(known, at)
            append!(known_moved, moved)
            return nothing
        end
    end
    push!(use.handed, (call, at.copy == 0 ? Int[0] : Int[0, at.copy], at, moved))
    return nothing
end

# Marks a summary that is being computed (`callee_storage_use`).
const SUMMARY_IN_PROGRESS = StorageUse()

"""
    callee_storage_use(fn, direct, held, summaries)::Union{Nothing, StorageUse}

What `fn` does with the object (`storage_use` without activity, as a summary): the
parameters `direct` point into it, at the places given, and the parameters `held`
point to memory that holds pointers into it, each at the byte offset and pointing to
the place given. Computed once for each such set of parameters. A recursive call met
while it is computed adds nothing the walk does not find, if `held` is empty. With
`held`, a call of `fn` met while `fn` is summarized with such memory gives `nothing`,
which keeps the places from growing without end.
"""
function callee_storage_use(
        fn::LLVM.Function,
        direct::Vector{Tuple{Int, StoragePath}},
        held::Vector{Tuple{Int, Int, StoragePath}},
        summaries::StorageSummaries,
    )::Union{Nothing, StorageUse}
    fn = walked_body(fn, summaries)
    key = (fn, direct, held)
    open = summaries.open
    found = get(summaries.known, key, nothing)
    if found !== nothing
        (found === SUMMARY_IN_PROGRESS && !isempty(held)) && return nothing
        found === SUMMARY_IN_PROGRESS && push!(summaries.recursive, fn)
        missing_at = found === SUMMARY_IN_PROGRESS ? get(open.place, key, 0) : get(open.provisional, key, 0)
        missing_at == 0 || isempty(open.rests_on) || (open.rests_on[end] = min(open.rests_on[end], missing_at))
        return found
    end
    if !isempty(held)
        for ((other, _, other_held), known) in summaries.known
            other == fn && !isempty(other_held) && known === SUMMARY_IN_PROGRESS && return nothing
        end
    end
    summaries.known[key] = SUMMARY_IN_PROGRESS
    push!(open.rests_on, length(open.rests_on) + 1)
    here = length(open.rests_on)
    open.place[key] = here
    # The answer is kept for every caller, so it must not rest on the object that this one walks.
    origins = summaries.origins
    # The default replacement for splice! is Any[]. Converting its elements to dictionaries
    # makes this code depend on a package's != method even though there are no elements.
    walked = nothing
    if origins !== nothing && !isempty(origins.walked)
        walked = copy(origins.walked)
        empty!(origins.walked)
    end
    roots = Tuple{LLVM.Value, StoragePath}[]
    for (i, path) in direct
        push!(roots, (fn.parameters[i], path))
    end
    held_roots = Tuple{LLVM.Value, Int, StoragePath}[]
    for (i, at, path) in held
        push!(held_roots, (fn.parameters[i], at, path))
    end
    use = storage_use(roots, held_roots, fn, nothing, summaries, Dict{LLVM.Value, StoragePath}(), true)
    add_stores_before_throws!(use, roots, held_roots, fn, summaries)
    walked === nothing || append!(origins.walked, walked)
    summaries.known[key] = use
    delete!(open.place, key)
    first_missing = pop!(open.rests_on)
    if first_missing < here
        open.provisional[key] = first_missing
        # What rests on this summary rests on the open one, too: another may take this place next.
        for (other, place) in open.provisional
            place >= here && (open.provisional[other] = first_missing)
        end
        open.rests_on[end] = min(open.rests_on[end], first_missing)
        return use
    end
    # With this summary, those that rest on it are made again.
    again = StorageUseKey[]
    for (other, place) in open.provisional
        place >= here && push!(again, other)
    end
    for other in again
        delete!(open.provisional, other)
        delete!(summaries.known, other)
    end
    for (other, other_direct, other_held) in again
        callee_storage_use(other, other_direct, other_held, summaries)
    end
    return use
end

# Add what `fn`, part of the code of a custom rule, stores into the object if this code catches an error that `fn` throws after
# that. A walk passes over the blocks that lead to a `throw`, as they are not differentiated. What they read and throw still
# does not count: that would take the error of a bounds check for a use of the array.
function add_stores_before_throws!(
        use::StorageUse, roots::Vector{Tuple{LLVM.Value, StoragePath}}, held_roots::Vector{Tuple{LLVM.Value, Int, StoragePath}},
        fn::LLVM.Function, summaries::StorageSummaries,
    )::Nothing
    dead = guaranteed_unreachable(fn)
    caught = blocks_before_caught_throws(fn, dead)
    isempty(caught) && return nothing
    full = storage_use(
        roots, held_roots, fn, nothing, summaries, Dict{LLVM.Value, StoragePath}(), true,
        Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(), false, setdiff(dead, caught),
    )
    # The `catch` may also write through a pointer that is put into memory there.
    for (path, store) in all_accesses(full.stores)
        record_access!(use.stores, path, store)
    end
    # The caller may go on with a pointer into the object that it finds in its own memory.
    for output in full.outputs
        output[4].parent in caught && push!(use.outputs, output)
    end
    return nothing
end

# Whether `store` puts a pointer that points to `at` back into the field it was
# loaded from. Loading that field again gives the pointer at the same place, so the
# walk does not lose it.
function stored_back(store::LLVM.Instruction, at::StoragePath, paths::Dict{LLVM.Value, StoragePath})::Bool
    (at.deep || at.offset != 0 || isempty(at.fields)) && return false
    into = get(paths, store.operands[2], nothing)
    into === nothing && return false
    return same_path(into, StoragePath(at, at.fields[1:(end - 1)], last(at.fields), false))
end

# Runtime functions that return an array with the elements of their second argument.
const ARRAY_RESHAPES = ("jl_reshape_array", "ijl_reshape_array")

# Runtime functions that return an array around the memory at the address in their second argument, as
# `unsafe_wrap` does.
const ARRAY_WRAPS = ("jl_ptr_to_array_1d", "jl_ptr_to_array")
is_wrapped_by(call::LLVM.CallInst, @nospecialize(address::LLVM.Value))::Bool =
    public_runtime_name(called_function_name(call)) in ARRAY_WRAPS && call.arguments[2] == address

# Whether `copy` is the number of such an array (`copy_tag`).
function is_wrapped_array(summaries::StorageSummaries, copy::Int)::Bool
    for ((from, _), number) in summaries.copies
        number == copy && isa(from, LLVM.CallInst) && public_runtime_name(called_function_name(from)) in ARRAY_WRAPS && return true
    end
    return false
end

# The array that `call` puts around the block at `path`. It has a header of its own, and its shadow has zeros of its
# own (`zero_array_for_constant_data`), like that of a copy. The numbers are those of the object.
function wrapping_array(summaries::StorageSummaries, call::LLVM.CallInst, path::StoragePath)::StoragePath
    copy = copy_tag(summaries, call)
    # A function that calls itself with its array makes another one of the same number.
    copy == path.copy && (copy = ANY_COPY)
    (path.deep || isempty(path.fields)) && return StoragePath(path.fields, path.offset, true, copy, 0)
    header = path.fields[1:(end - 1)]
    # The first element of the array may not be that of the block.
    path.offset == 0 || return StoragePath(header, ANY_OFFSET, true, copy, 0)
    return StoragePath(header, last(path.fields), false, copy, length(header))
end

# Whether the unchanged address goes only to calls that body_call_use! can follow, besides comparisons.
function only_passed_to_bodies(val::LLVM.PtrToIntInst)::Bool
    LLVM.width(val.value_type) == 8 * sizeof(Int) || return false
    passed = false
    for u in val.uses
        call = u.user
        isa(call, LLVM.ICmpInst) && continue
        isa(call, LLVM.CallInst) || return false
        called = call.called_operand
        isa(called, LLVM.Function) && !isempty(called.blocks) || return false
        for (i, op) in enumerate(call.arguments)
            op == val || continue
            i <= length(called.parameters) || return false
            passed = true
        end
    end
    return passed
end

# Whether the address `val` of data at `path` is only used to put arrays around it, besides comparisons.
# Julia 1.10 passes it as an integer. The arrays are added to `paths`.
function only_wrapped!(
        paths::Dict{LLVM.Value, StoragePath}, todo::Vector{LLVM.Value}, val::LLVM.PtrToIntInst, path::StoragePath,
        summaries::StorageSummaries,
    )::Bool
    wraps = LLVM.CallInst[]
    for u in val.uses
        user = u.user
        if isa(user, LLVM.CallInst) && is_wrapped_by(user, val)
            push!(wraps, user)
        elseif !isa(user, LLVM.ICmpInst)
            return false
        end
    end
    for call in wraps
        reach!(paths, todo, call, wrapping_array(summaries, call, path))
    end
    return !isempty(wraps)
end

# Julia 1.10's runtime calls that grow or shrink a vector at its end, or move it to
# memory of another size. They move the elements to the new memory at the same
# index and read them for nothing else.
const ARRAY_RELOCATIONS = (
    "jl_array_grow_end", "ijl_array_grow_end", "jl_array_del_end", "ijl_array_del_end",
    "jl_array_sizehint", "ijl_array_sizehint",
)

# Other calls of Julia 1.10's runtime that get an array and put nothing new into it: those that make
# room at its start or in its midst, or close it, and the one that asks for an element.
const ARRAY_MOVES = (
    "jl_array_grow_beg", "jl_array_del_beg", "jl_array_grow_at", "jl_array_del_at", "jl_array_isassigned",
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

# Whether the integer `val`, an address, is only compared, or subtracted from another one. A call
# may use it as a pointer: until Julia 1.12, a `Ptr` is passed as an integer.
function only_computed_with(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        if isa(user, LLVM.ICmpInst) || (isa(user, LLVM.SubInst) && all(address_integer, user.operands))
            continue
        elseif isa(user, LLVM.CallInst) || !isa(user, LLVM.Instruction) || !isa(user.value_type, LLVM.IntegerType)
            return false
        end
        only_computed_with(user, seen) || return false
    end
    return true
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
receives the vector and its data pointer in the stack copy of its captures, and on
1.12 the vector in a second array of them; the closure is summarized with both
(`body_call_use!`). The stores of the destination are added to `relocating`: the
pointer they store is the moved block, not one the walk loses.
"""
function relocates_block!(
        relocating::Set{LLVM.Instruction},
        move::LLVM.Instruction,
        at::StoragePath,
        paths::Dict{LLVM.Value, StoragePath},
        dead::Set{LLVM.BasicBlock},
    )::Bool
    (at.deep || at.offset != 0 || isempty(at.fields) || last(at.fields) == ANY_OFFSET) && return false
    field = StoragePath(at, at.fields[1:(end - 1)], last(at.fields), false)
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

# What `error_use` finds.
const ErrorUse = Tuple{Bool, Vector{Tuple{Int, Int, StoragePath, LLVM.Instruction}}}

# What `error_use` found in each function, now and when it looked `before`, and the functions that it is looking at, with whether
# one of these calls itself, perhaps through others.
struct ErrorUses
    known::Dict{LLVM.Function, ErrorUse}
    before::Dict{LLVM.Function, ErrorUse}
    open::Set{LLVM.Function}
    recursive::Base.RefValue{Bool}
end
ErrorUses(before::Dict{LLVM.Function, ErrorUse}) =
    ErrorUses(Dict{LLVM.Function, ErrorUse}(), before, Set{LLVM.Function}(), Ref(false))

# How often `error_use` looks at functions that call each other.
const MAX_ERROR_ROUNDS = 16

# What `fn`, which reads the error that its caller caught, does with what it finds there, which leads to `path`: whether it, or a
# function that it calls for this, stores a number through it, and which pointers it puts into memory of its caller
# (`StorageUse.outputs`).
function error_use(
        fn::LLVM.Function, path::StoragePath, summaries::StorageSummaries, readers::Set{LLVM.Function},
    )::ErrorUse
    uses = ErrorUses(Dict{LLVM.Function, ErrorUse}())
    use = error_use!(uses, fn, path, summaries, readers)
    for _ in 2:MAX_ERROR_ROUNDS
        # A call of a function within itself only adds what was known of it before.
        (!uses.recursive[] || count_outputs(uses.known) == count_outputs(uses.before)) && break
        uses = ErrorUses(uses.known)
        use = error_use!(uses, fn, path, summaries, readers)
    end
    return use
end

function count_outputs(uses::Dict{LLVM.Function, ErrorUse})::Int
    count = 0
    for (_, outputs) in values(uses)
        count += length(outputs)
    end
    return count
end

function error_use!(
        uses::ErrorUses, fn::LLVM.Function, path::StoragePath, summaries::StorageSummaries, readers::Set{LLVM.Function},
    )::ErrorUse
    outputs = Tuple{Int, Int, StoragePath, LLVM.Instruction}[]
    if fn in uses.open
        uses.recursive[] = true
        return get(uses.before, fn, (false, outputs))
    end
    haskey(uses.known, fn) && return uses.known[fn]
    push!(uses.open, fn)
    writes = false
    reads = error_reads(fn, readers, summaries.rule_dispatches !== nothing)
    roots = Tuple{LLVM.Value, StoragePath}[]
    held = Tuple{LLVM.Value, Int, StoragePath}[]
    for read in reads
        note_error_dispatch!(summaries, read, path) && continue
        holders = error_holders(read)
        for holder in holders
            push!(roots, (holder, path))
        end
        gets_number(read, path) || continue
        stores, puts = error_use!(uses, read.called_operand, path, summaries, readers)
        writes |= stores
        for (position, at, put, _) in puts
            base, off = constant_field_pointer(read.arguments[position])
            base in holders && continue
            push!(held, (base, add_offsets(off, at), put))
            i = isa(base, LLVM.Argument) ? findfirst(==(base), collect(fn.parameters)) : nothing
            i === nothing || add_output!(outputs, i, add_offsets(off, at), put, read)
        end
    end
    dead = guaranteed_unreachable(fn)
    setdiff!(dead, blocks_before_caught_throws(fn, dead))
    use = storage_use(
        roots, held, fn, nothing, summaries, Dict{LLVM.Value, StoragePath}(), true,
        Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}(), false, dead;
        errors = RuleError[RuleError(fn, nothing, dead, reads)],
    )
    for (i, at, put, inst) in use.outputs
        add_output!(outputs, i, at, put, inst)
    end
    delete!(uses.open, fn)
    return uses.known[fn] = (writes || !isempty(use.stores.found), outputs)
end

# Add that `inst` puts a pointer to `path` at offset `at` of argument `i`, unless that is known.
function add_output!(
        outputs::Vector{Tuple{Int, Int, StoragePath, LLVM.Instruction}}, i::Int, at::Int, path::StoragePath, inst::LLVM.Instruction,
    )::Nothing
    for (j, known_at, known, _) in outputs
        i == j && at == known_at && same_path(known, path) && return nothing
    end
    push!(outputs, (i, at, path, inst))
    return nothing
end

# Whether `read` is a call that Julia resolves at run time, whose method may read an error that leads to `path`. Record it in
# `summaries.rule_dispatches` if that may write to it.
function note_error_dispatch!(summaries::StorageSummaries, read::LLVM.CallInst, path::StoragePath)::Bool
    summaries.rule_dispatches !== nothing && may_read_error(read) || return false
    note_rule_dispatch!(summaries, read, Int[], in_error(path))
    return true
end

# Record the calls of `fn` that Julia resolves at run time and that get the object, if the number that the method writes may come
# from an error which it reads itself: one of `errors`, or one that a caller of `fn` caught.
function note_fetching_dispatches!(
        summaries::StorageSummaries, fn::LLVM.Function, errors::Vector{RuleError}, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Nothing
    for error in errors, read in error.reads
        may_read_error(read) && has_object_operand(read, paths, slots) && error_may_hold_number(error, paths) &&
            note_rule_dispatch!(summaries, read, Int[], true)
    end
    gets = LLVM.CallInst[]
    for bb in fn.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) && may_read_error(inst) && has_object_operand(inst, paths, slots) && push!(gets, inst)
    end
    (isempty(gets) || !runs_in_catch(fn, Set{LLVM.Function}())) && return nothing
    for call in gets
        note_rule_dispatch!(summaries, call, Int[], true)
    end
    return nothing
end

# Whether an argument of `call` points into the object, or to memory that holds such a pointer.
function has_object_operand(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath}, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
    )::Bool
    for arg in call.arguments
        (haskey(paths, arg) || haskey(slots, first(constant_field_pointer(arg)))) && return true
    end
    return false
end

# Whether the callee of `call` reads an error itself that may hold a number with a derivative: one of `errors`, or one that
# a caller of the function caught, which then looks at that.
function fetches_number(
        errors::Vector{RuleError}, call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries,
    )::Bool
    caught_here = false
    for error in errors
        call in error.reads || continue
        error_may_hold_number(error, paths) && return true
        caught_here = true
    end
    (gutils === nothing && summaries.pass != FIRST_PASS) || return false
    fn = call.parent.parent
    readers = caught_readers(summaries, fn.parent)
    (call.called_operand in readers && fn in readers && may_run_in_rule(fn)) || return false
    return !caught_here || runs_in_catch(fn, Set{LLVM.Function}())
end

# The functions of `mod` that read an error which their caller caught (`error_readers`), found once.
function caught_readers(summaries::StorageSummaries, mod::LLVM.Module)::Set{LLVM.Function}
    readers = get(summaries.readers, mod.ref, nothing)
    readers === nothing && (readers = summaries.readers[mod.ref] = error_readers(mod))
    return readers
end

# Whether `read` calls a function that reads the error itself, and gets a number with a derivative: it is given one, or the
# error, which leads to `path`, may hold one.
gets_number(read::LLVM.CallInst, path::StoragePath)::Bool = gives_number(read) ||
    in_error(path) && isa(read.called_operand, LLVM.Function) && !isempty(read.called_operand.blocks) &&
    !returns_exceptions(read.called_operand)

# Whether `error` may hold a number with a derivative, or lead to one, beside the object that the pointers in `paths` lead
# to: one that the function gets or computes goes into something that may throw.
function error_may_hold_number(error::RuleError, paths::Dict{LLVM.Value, StoragePath})::Bool
    # The object itself has no derivative.
    seen = Set{LLVM.Value}()
    for (val, path) in paths
        in_error(path) || push!(seen, val)
    end
    for param in error.fn.parameters
        brings_number(param, paths) && may_lead_to(error, param, seen) && return true
    end
    for bb in error.fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.StoreInst)
            # From Julia 1.12 on, LLVM copies a number as an integer.
            moves_number(inst) && !holds_float(inst.operands[1].value_type) && !from_object(inst.operands[1], paths) &&
                in_thrown_memory(error, inst.operands[2], seen) && return true
        elseif brings_number(inst, paths)
            may_lead_to(error, inst, seen) && return true
        end
    end
    return false
end

# Whether `val` is a number that may have a derivative, or a parameter that may lead to one.
function brings_number(@nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath})::Bool
    holds_float(val.value_type) && return !from_constants(val, Set{LLVM.Value}()) && !from_object(val, paths)
    return isa(val, LLVM.Argument) && holds_pointer(val.value_type) && may_bring_number(val)
end

# Whether `val` is loaded from the object that `paths` lead to, or computed only from such numbers and those written in the
# code (`from_constants`).
function from_object(
        @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    (isa(val, LLVM.Constant) || isa(val, LLVM.SIToFPInst) || isa(val, LLVM.UIToFPInst) || val in seen) && return true
    if isa(val, LLVM.LoadInst)
        path = source_path(val, paths)
        return path !== nothing && !in_error(path)
    end
    bits = holds_bits(val.value_type)
    (bits ? isa(val, BitStep) || isa(val, LLVM.BitCastInst) : isa(val, FloatStep)) || return false
    push!(seen, val)
    for op in (bits ? bit_operands(val) : val.operands)
        (bits || holds_float(op.value_type)) && (from_object(op, paths, seen) || return false)
    end
    return true
end

# Where the memory that `load` reads belongs, if `paths` has that or where the pointer comes from. The walk may not have
# reached the pointer itself yet.
function source_path(load::LLVM.LoadInst, paths::Dict{LLVM.Value, StoragePath})::Union{Nothing, StoragePath}
    from::LLVM.Value = load
    while isa(from, LLVM.LoadInst)
        ptr = from.operands[1]
        haskey(paths, ptr) && return paths[ptr]
        from, _ = constant_field_pointer(ptr)
        # An element at an index that is only known at run time.
        while isa(from, LLVM.GetElementPtrInst) && !haskey(paths, from)
            from, _ = constant_field_pointer(from.operands[1])
        end
        if isa(from, LLVM.CallInst) && called_function_name(from) == "julia.gc_loaded"
            from = from.arguments[2]
        end
        haskey(paths, from) && return paths[from]
    end
    return nothing
end

# Whether the integer `val` may be the bits of a number that is loaded from a caught error. From Julia 1.12 on, LLVM copies
# a number as an integer, and the compiler does not know the type of the error that it loads from.
function moves_from_error(
        @nospecialize(val::LLVM.Value), paths::Dict{LLVM.Value, StoragePath}, seen::Set{LLVM.Value} = Set{LLVM.Value}(),
    )::Bool
    (isa(val.value_type, LLVM.IntegerType) && !(val in seen)) || return false
    push!(seen, val)
    if isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        for chosen in merged_values(val)
            moves_from_error(chosen, paths, seen) && return true
        end
        return false
    end
    isa(val, LLVM.LoadInst) || return false
    path = source_path(val, paths)
    (path !== nothing && in_error(path) && isempty(listed_parts(val))) || return false
    base, at = constant_field_pointer(val.operands[1])
    T = rule_operand_type(base, enzyme_context())
    (at != ANY_OFFSET && isconcretetype(T) && isstructtype(T)) || return true
    return has_float_in(T, at, at + cld(Int(LLVM.width(val.value_type)), 8))
end

# Whether `store` puts an integer into an array of floating-point numbers, as `x[i] = err.a` does then. That is the same
# load and store of bits, and only the type of the array says what they are.
function fills_float_array(store::LLVM.StoreInst)::Bool
    isa(store.operands[1].value_type, LLVM.IntegerType) || return false
    ptr = store.operands[2]
    while isa(ptr, LLVM.GetElementPtrInst) || isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst)
        ptr = ptr.operands[1]
    end
    (isa(ptr, LLVM.CallInst) && called_function_name(ptr) == "julia.gc_loaded") || return false
    T = abs_typeof(ptr.arguments[1], enzyme_context())[2]
    return T !== nothing && T <: DenseArray && isconcretetype(T) && eltype(T) <: Union{AbstractFloat, Complex{<:AbstractFloat}}
end

# Whether an object of type `T` may have a floating-point number, or a part of one, in the bytes from `first` to before `stop`.
function has_float_in(@nospecialize(T::Type), first::Int, stop::Int)::Bool
    isa(T, Union) && return has_float_in(T.a, first, stop) || has_float_in(T.b, first, stop)
    T <: AbstractFloat && return true
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        at = Int(fieldoffset(T, i))
        (Base.allocatedinline(F) && at < stop && first < at + sizeof(F)) || continue
        has_float_in(F, first - at, stop - at) && return true
    end
    return false
end

# Record that what `fn` reads from one of `errors`, which it catches, leads to `path` if the error may hold `val`,
# a pointer to it or to memory that holds one. If the error may hold a number as well, `path` is marked (`in_error`).
function reach_caught_errors!(
        use::StorageUse, slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value}, errors::Vector{RuleError}, @nospecialize(val::LLVM.Value), path::StoragePath,
        fn::LLVM.Function, gutils::Union{Nothing, GradientUtils}, summaries::StorageSummaries, summary::Bool,
    )::Nothing
    for error in errors
        may_lead_to(error, val) || continue
        # In a function that reads the error of its caller, that has been done there (`error_use`).
        error.blocks === nothing || note_held_type!(summaries, val)
        within = below(path)
        if (path.copy == 0 || is_wrapped_array(summaries, path.copy)) && error_may_hold_number(error, paths)
            # The numbers of a wrapped array are those of the object.
            within = StoragePath(within.fields, within.offset, within.deep, 0, IN_ERROR, within.via)
        end
        for read in error.reads
            note_error_dispatch!(summaries, read, within) && continue
            holders = error_holders(read)
            (val in holders || haskey(paths, read) && same_path(paths[read], within)) && continue
            for holder in holders
                reach!(paths, todo, holder, within)
            end
            gets_number(read, within) || continue
            readers = error_readers(error.fn.parent, summaries.rule_dispatches !== nothing)
            stores, puts = error_use(read.called_operand, within, summaries, readers)
            stores && record_access!(use.stores, within, read)
            for (position, at, put, _) in puts
                into = read.arguments[position]
                first(constant_field_pointer(into)) in holders ||
                    put_pointer!(use, slots, paths, read, into, at, put, fn, gutils, summaries, summary)
            end
        end
    end
    return nothing
end

# Whether `copy`, a `memcpy` or `memmove`, moves nothing that has a derivative or leads to one, as the Julia type says
# (`memory_without_derivative`). Julia copies a struct of two words or more this way, such as a handle of a C library
# with a number. A copy by integer loads and stores uses `COPIED_ADDRESS` instead.
copies_no_derivative(copy::LLVM.Instruction)::Bool = haskey(copy.metadata, COPY_WITHOUT_DERIVATIVE)

# Whether `copy`, a `memcpy` or `memmove`, copies into a stack slot from which only numbers
# are read that stay integers (`only_integers_read`).
function copies_integers(copy::LLVM.CallInst, dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    slot, _ = constant_field_pointer(copy.operands[1])
    return is_stack_slot(slot) && only_integers_read(slot, dead, seen)
end

# Whether every read through `ptr` gives integers that are used as such (`stays_integer`), so
# that what it points to is no floating-point data and no pointer to any.
function only_integers_read(@nospecialize(ptr::LLVM.Value), dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    ptr in seen && return true
    push!(seen, ptr)
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.GetElementPtrInst)
            only_integers_read(user, dead, seen) || return false
        elseif isa(user, LLVM.LoadInst)
            stays_integer(user, dead, seen) || return false
        elseif isa(user, LLVM.StoreInst)
            user.operands[1] == ptr && return false
        elseif isa(user, LLVM.CallInst)
            nm = called_function_name(user)
            (startswith(nm, "llvm.memset.") || is_storage_neutral_call(nm)) && continue
            if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
                user.operands[2] != ptr || copies_integers(user, dead, seen) || return false
                continue
            end
            called = user.called_operand
            (isa(called, LLVM.Function) && !isempty(called.blocks)) || return false
            unreachable = guaranteed_unreachable(called)
            for (i, op) in enumerate(user.arguments)
                op == ptr || continue
                (i <= length(called.parameters) && only_integers_read(called.parameters[i], unreachable, seen)) || return false
            end
        elseif !isa(user, LLVM.ICmpInst)
            return false
        end
    end
    return true
end

# Whether `val` holds integers only and nothing takes them for the bits of floating-point
# data or for an address.
function stays_integer(@nospecialize(val::LLVM.Value), dead::Set{LLVM.BasicBlock}, seen::Set{LLVM.Value})::Bool
    (holds_pointer(val.value_type) || holds_float(val.value_type)) && return false
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        if isa(user, LLVM.StoreInst)
            slot, _ = constant_field_pointer(user.operands[2])
            (is_stack_slot(slot) && only_integers_read(slot, dead, seen)) || return false
        elseif !(
                isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.CallInst) || isa(user, LLVM.BrInst) ||
                    isa(user, LLVM.SwitchInst) || isa(user, LLVM.RetInst) || isa(user, LLVM.ICmpInst) ||
                    isa(user, LLVM.SIToFPInst) || isa(user, LLVM.UIToFPInst)
            )
            stays_integer(user, dead, seen) || return false
        end
    end
    return true
end

# Runtime functions that copy elements of an array or memory to memory they are given: the
# destination, the address of its first element to fill, the same two of the source, and the
# number of elements.
const REFERENCE_COPIES = ("jl_array_ptr_copy", "jl_genericmemory_copyto")

# On Julia 1.10 the element addresses are integers, so follow the arrays instead.
# On later versions the addresses themselves point into the elements.
const COPY_DESTINATION = VERSION < v"1.11-" ? 1 : 2
const COPY_SOURCE = COPY_DESTINATION + 2

function copy_elements(path::StoragePath)::StoragePath
    @static if VERSION < v"1.11-"
        return path.deep ? path : StoragePath(path, add_field(path.fields, path.offset), ANY_OFFSET, false)
    else
        return path
    end
end

# A read through a copied reference can lose a derivative just as for a single
# pointer store. Check ownership before following the references: replacing the
# slots in a fresh copy leaves the original array alone.
function reference_copy_store(path::StoragePath)::StoragePath
    return in_own_block(path) ? whole_block(path) : below(path)
end

# A byte copy through a Ptr{T} into the elements of an array with boxed T
# replaces references. A copy of inline data (e.g. a pair of numbers beside
# a reference in a struct) need not change any reference in the same block.
function byte_copy_store(path::StoragePath, @nospecialize(ptr::LLVM.Value))::StoragePath
    base, _ = get_base_and_offset(ptr)
    legal, T, byref = abs_typeof(base, enzyme_context())
    if legal && byref == GPUCompiler.BITS_VALUE && T <: Ptr && isconcretetype(T) && !allocatedinline(eltype(T))
        return reference_copy_store(path)
    end
    return whole_block(path)
end

function record_copy_at!(use::StorageUse, at::StoragePath, copy::LLVM.Instruction, from::Union{Nothing, Vector{Int}})::Nothing
    if from === nothing
        record_access!(use.stores, at, copy)
    else
        push!(use.placed, (at, copy, from, false))
    end
    return nothing
end

# A later copy can read the bytes themselves. A load through a copied pointer reads a different
# block. Include only the pointers in the copy, so other fields of the object stay independent.
function record_copy!(
        use::StorageUse, path::StoragePath, copy::LLVM.Instruction, written::StoragePath,
        from::Union{Nothing, Vector{Int}} = nothing,
    )::Nothing
    record_copy_at!(use, written, copy, from)
    (written.deep || in_own_block(path)) && return nothing
    if copy isa LLVM.StoreInst
        # A single word marked with COPIED_ADDRESS.
        record_copy_at!(use, through_pointer(path), copy, from)
    elseif copy isa LLVM.CallInst
        entries = copy_entries(copy)
        pointers = 0
        for i in 1:2:(length(entries) - 1)
            kind, offset = entries[i], entries[i + 1]
            (kind isa LLVM.MDString && offset isa LLVM.ConstantAsMetadata) || break
            convert(String, kind) == "Pointer" || continue
            # Bound the number of paths even for a copy of many inline elements.
            pointers += 1
            if pointers > MAX_STORAGE_PLACES
                record_copy_at!(use, through_pointer(path, ANY_OFFSET), copy, from)
                break
            end
            off = convert(Int, LLVM.Value(offset)::LLVM.ConstantInt)
            record_copy_at!(use, through_pointer(path, off), copy, from)
        end
    end
    return nothing
end

# Where an array (Julia 1.10) or a `Memory` keeps the pointer to its elements.
const ELEMENT_POINTER_OFFSET = VERSION < v"1.11-" ? 0 : sizeof(Int)

# Whether the address `val`, an integer, only goes to such a copy (`runtime_copy_use!`).
function only_copied_from(val::LLVM.Instruction)::Bool
    for u in val.uses
        public_runtime_name(called_function_name(u.user)) in REFERENCE_COPIES || return false
    end
    return true
end

"""
    runtime_copy_use!(use, slots, paths, todo, call, cur, path, nm, fn, summaries, summary)::Bool

Whether `call`, a call of the runtime function `nm`, copies elements of the object from its
operand `cur`, which points to `path`. That reads numbers stored in the copied block. Its
references lead from the copy to the same blocks as from the object, so the walk goes on
from the copy (`copied_block`): from the array the call returns, or from the element pointer
of the destination and the memory that holds it (`hold_pointer!`).
"""
function runtime_copy_use!(
        use::StorageUse,
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        call::LLVM.CallInst,
        @nospecialize(cur::LLVM.Value),
        path::StoragePath,
        nm::String,
        fn::LLVM.Function,
        summaries::StorageSummaries,
        summary::Bool,
    )::Bool
    args = call.arguments
    if nm == "jl_array_copy"
        # The copy of an array has a header like that of the array.
        elements = loaded_pointer(path)
        copied = copied_block(summaries, call, elements)
        record_access!(use.reads, whole_block(elements), call)
        record_access!(use.loads, whole_block(elements), call)
        reach!(paths, todo, call, StoragePath(copied, path.fields, path.offset, path.deep))
        return true
    elseif nm == "jl_genericmemory_copy_slice"
        cur == args[2] || return cur == args[1]
        record_access!(use.reads, whole_block(path), call)
        record_access!(use.loads, whole_block(path), call)
        hold!(slots, call, ELEMENT_POINTER_OFFSET, copied_block(summaries, call, path))
        return true
    end
    nm in REFERENCE_COPIES || return false
    @static if VERSION < v"1.11-"
        (cur == args[3] && cur != args[1]) || return false
    else
        # The memory of the source only keeps the elements alive.
        cur == args[4] || return cur == args[3] && cur != args[1]
    end
    path = copy_elements(path)
    record_access!(use.reads, whole_block(path), call)
    record_access!(use.loads, whole_block(path), call)
    copied = copied_block(summaries, call, path)
    if isa(args[2].value_type, LLVM.PointerType)
        for start in storage_roots(args[2])
            reach!(paths, todo, start, copied)
        end
    end
    hold_pointer!(use, slots, paths, call, args[1], ELEMENT_POINTER_OFFSET, whole_block(copied), fn, summaries, summary)
    return true
end

# Where the element points that a call of `ELEMENT_CALLS` returns for the array or memory at `path`. For
# elements stored inline it returns a copy in a box, and what is read from that counts as a read of the element.
element_path(path::StoragePath)::StoragePath = path.deep ? path :
    StoragePath(path, [path.fields; add_offsets(path.offset, ELEMENT_POINTER_OFFSET); ANY_OFFSET], 0, false)

# What the call `user` does with the object through its operand `cur`, which
# points to `path` (see `storage_use`). A call into a body goes to `calls`, to be
# summarized once the walk settles (`body_call_use!`).
function call_storage_use!(
        use::StorageUse,
        moves::Vector{Tuple{StoragePath, LLVM.Instruction}},
        calls::Vector{LLVM.CallInst},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}},
        paths::Dict{LLVM.Value, StoragePath},
        todo::Vector{LLVM.Value},
        user::LLVM.CallInst,
        @nospecialize(cur::LLVM.Value),
        path::StoragePath,
        gutils::Union{Nothing, GradientUtils},
        dead::Set{LLVM.BasicBlock},
        summaries::StorageSummaries,
        summary::Bool,
    )::Nothing
    direct = summaries.direct
    nm = called_function_name(user)
    if startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
        if user.operands[1] == cur && !copies_no_derivative(user) && !(gutils === nothing && asks_for_origins(summaries)) &&
                may_be_active(gutils, user.operands[2], summaries)
            record_copy!(use, path, user, byte_copy_store(path, cur))
        end
        if user.operands[2] == cur
            if direct && copies_integers(user, dead, Set{LLVM.Value}())
                # The size of an array, which Julia copies to the stack.
            elseif user.operands[1] != cur && !path.deep && path.offset == 0 && !isempty(path.fields)
                # Possibly the move of the block to new memory (`relocates_block!`).
                push!(moves, (path, user))
            elseif !copies_no_derivative(user)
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
    # Julia 1.10 builds the second array of `reshape` in the runtime: its header has the element
    # pointer and the sizes at the same places, so it stands for the array itself.
    if nm in ARRAY_RESHAPES && length(user.arguments) == 3 && user.arguments[2] == cur
        if summaries.headers
            reach!(paths, todo, user, path)
            return nothing
        end
        summaries.met_header[] = true
    end
    if public_runtime_name(nm) in REFERENCE_COPIES && (cur == user.arguments[1] || cur == user.arguments[2])
        args = user.arguments
        if cur == args[COPY_DESTINATION] && !(gutils === nothing && asks_for_origins(summaries)) &&
                may_be_active(gutils, args[COPY_SOURCE], summaries)
            record_access!(use.stores, reference_copy_store(copy_elements(path)), user)
        end
        if gutils !== nothing && asks_for_origins(summaries) && may_be_active(gutils, args[3], summaries)
            # References to arrays that may hold active data go into the object.
            record_access!(use.stores, whole_block(path), user)
        end
        # A second copy into the same destination does not read the previous references.
        (cur == args[3] || cur == args[4]) || return nothing
    end
    if is_wrapped_by(user, cur)
        reach!(paths, todo, user, wrapping_array(summaries, user, path))
        return nothing
    end
    runtime_copy_use!(
        use, slots, paths, todo, user, cur, path, public_runtime_name(nm), user.parent.parent, summaries, summary,
    ) && return nothing
    if nm == "julia.gc_loaded" || nm == "julia.pointer_from_objref"
        reach!(paths, todo, user, path)
        return nothing
    end
    if nm == DATA_AT_DISTANCE
        # An element of the memory that begins at the second argument, at a distance only known when the function runs.
        user.arguments[2] == cur && reach!(paths, todo, user, whole_block(path))
        return nothing
    end
    if summaries.choices && public_runtime_name(nm) in ELEMENT_CALLS
        first(user.arguments) == cur && reach!(paths, todo, user, element_path(path))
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
    if isa(called, LLVM.Function) && !isempty(called.blocks) && last(positions) <= length(called.parameters)
        push!(calls, user)
        return nothing
    end
    if direct && !summaries.dispatched && path.copy == 0
        stored = stored_in_dict(user)
        if stored !== nothing && stored[2] == cur
            # The function may read what it puts there. A second walk follows it (`follow_dict_store!`).
            record_access!(use.reads, below(path), user)
            summaries.headers ? push!(calls, user) : (summaries.met_header[] = true)
            return nothing
        end
    end
    if summaries.dispatched && is_dispatch(user)
        hand_to_dispatch!(use, user, positions, path, gutils, summaries)
        return nothing
    end
    note_rule_dispatch!(summaries, user, positions, in_error(path))
    note_held_types!(summaries, user, positions)
    blas = isa(called, LLVM.Function) ? blas_operands(user, called, positions) : nothing
    if blas === nothing
        # Code without a body may read what the pointer reaches. For where numbers come from, it
        # counts that such code, a dynamic call for example, may write there, too.
        if summaries.origins === nothing || direct || is_inactive_call(user) || is_nonwriting_runtime_call(user) ||
                public_runtime_name(nm) in REFERENCE_COPIES || public_runtime_name(nm) in ARRAY_MOVES
            record_access!(use.reads, below(path), user)
        else
            record_lost!(use, below(path), user)
        end
        return nothing
    end
    # A BLAS routine reads its inputs. It computes an output from its other
    # operands and reads the output only before writing it (`beta * y`), so that
    # read never sees what the call stores.
    if blas.reads
        record_access!(use.reads, whole_block(path), user)
        record_access!(use.loads, whole_block(path), user)
    end
    blas.writes && has_other_active_operand(gutils, user, positions, summaries) &&
        record_access!(use.stores, whole_block(path), user)
    return nothing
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

# Whether `v` is a literal Julia object without bytes, such as `nothing`.
function is_empty_object(@nospecialize(v::LLVM.Value))::Bool
    enzyme_ctx = enzyme_context()
    literal_julia_object(v, enzyme_ctx) || return false
    return isghostty(typeof(absint(v, enzyme_ctx)[2]))
end

"""
    storage_roots(cur::LLVM.Value)::Vector{LLVM.Value}

The values that may point to the object the tracked pointer `cur` points to: `cur`
without its casts, what a phi or select it is merges, and for a load every load of
the same place. An object without bytes, such as `nothing`, is none of them: no value is
ever stored into it, and each other phi of the function that merges it points to an object
of its own (repair `empty_object_storage`).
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
        elseif is_empty_object(v)
            continue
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

# Whether every block of `fn` ends. The derivative that libEnzyme is building of a caller
# holds a copy of its calls, and some of its blocks do not end yet; the caller itself is there
# too.
function is_finished(fn::LLVM.Function)::Bool
    for bb in fn.blocks
        bb.terminator === nothing && return false
    end
    return true
end

# Whether `path` goes through memory beside active data that `call` put the object into.
put_by(summaries::StorageSummaries, call::LLVM.CallInst, path::StoragePath)::Bool =
    makes_copy(summaries, call, path.copy) || (path.copy == ANY_COPY && in_loop(call))

# Whether `fn` puts the object that parameter number `position` points to into memory that its
# caller sees, beside active data: an object it returns, or one it gets.
function leaves_in_memory(fn::LLVM.Function, position::Int, summaries::StorageSummaries)::Bool
    summaries.headers || return false
    use = callee_storage_use(
        fn, Tuple{Int, StoragePath}[(position, object_path())], Tuple{Int, Int, StoragePath}[], summaries,
    )
    use === nothing && return false
    for (_, path) in use.returned_held
        path.copy != 0 && return true
    end
    for (_, _, path, _) in use.outputs
        path.copy != 0 && return true
    end
    return false
end

# The operands of `call` that point into the object, each with where, and those that point to
# memory that held pointers into it before the call, each with one such pointer
# (`callee_storage_use`).
function reaching_operands(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Tuple{Vector{Tuple{Int, StoragePath}}, Vector{Tuple{Int, Int, StoragePath}}}
    direct = Tuple{Int, StoragePath}[]
    held = Tuple{Int, Int, StoragePath}[]
    for (i, op) in enumerate(call.arguments)
        haskey(paths, op) && push!(direct, (i, paths[op]))
        base, off = constant_field_pointer(op)
        for (at, path) in (haskey(paths, base) ? () : get(slots, base, ()))
            (at == ANY_OFFSET || at >= off) && !makes_copy(summaries, call, path.copy) &&
                push!(held, (i, offset_from(at, off), path))
        end
    end
    return direct, held
end

# Whether `call` gets the object through more than one operand.
function gets_object_twice(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries,
    )::Bool
    direct, held = reaching_operands(call, paths, slots, summaries)
    positions = Set{Int}()
    for (i, _) in direct
        push!(positions, i)
    end
    for (i, _, _) in held
        push!(positions, i)
    end
    return length(positions) > 1
end

# Whether one run of `call`, which gets the object in more than one way, may read something it
# stored before through another shadow. A call in the function it calls that does both is asked
# the same, up to `MAX_CALLER_DEPTH` functions down.
function misses_inside(
        call::LLVM.CallInst, paths::Dict{LLVM.Value, StoragePath},
        slots::Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}, summaries::StorageSummaries, depth::Int,
    )::Bool
    called = call.called_operand
    (differentiates_body(called) && depth < MAX_CALLER_DEPTH) || return true
    direct, held = reaching_operands(call, paths, slots, summaries)
    roots = Tuple{LLVM.Value, StoragePath}[]
    for (i, path) in direct
        i <= length(called.parameters) || return true
        push!(roots, (called.parameters[i], path))
    end
    held_roots = Tuple{LLVM.Value, Int, StoragePath}[]
    for (i, at, path) in held
        i <= length(called.parameters) || return true
        push!(held_roots, (called.parameters[i], at, path))
    end
    inner = Dict{LLVM.Value, StoragePath}()
    inner_slots = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
    use = storage_use(roots, held_roots, called, nothing, summaries, inner, true, inner_slots)
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    asked = Set{LLVM.Instruction}()
    for (written, store) in use.stores, (read_at, read) in use.loads
        may_overlap(written, read_at) || continue
        if read != store
            may_follow(read, store, after) && return true
        elseif !(store in asked)
            push!(asked, store)
            (!isa(store, LLVM.CallInst) || in_loop(store) || misses_inside(store, inner, inner_slots, summaries, depth + 1)) &&
                return true
        end
    end
    return false
end

"""
    caller_read(fn, position, stores, summaries, seen, depth)

A load, in a function that calls `fn` or in what that function calls, of a place
that `stores` write: `stores` are relative to the object that parameter number
`position` of `fn` points to. Only reads that are certain count (`StorageUse`'s
`loads`): a caller that hands the object to code without a body need not read
what was stored. A caller that passes its own parameter on is followed to its
callers, `MAX_CALLER_DEPTH` functions up. Returns such a store and such a read,
or `nothing`. With `summaries.headers`, what the call of `fn` itself reads is left to `fn`
unless the call is in a loop, and so are reads that always come before it. The store may
then also be in a caller, if `fn` leaves the object in memory that the caller sees.
"""
function caller_read(
        fn::LLVM.Function,
        position::Int,
        stores::Vector{Tuple{StoragePath, LLVM.Instruction}},
        summaries::StorageSummaries,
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
        is_finished(caller) || continue
        # The object the caller passes, and where in it the parameter points.
        operand, offset = get_base_and_offset(operands[position]; inst = call)
        passed = stores
        if offset != 0
            inside = StoragePath(Int[], offset, false)
            passed = Tuple{StoragePath, LLVM.Instruction}[
                (extend_path(inside, written), store) for (written, store) in stores
            ]
        end
        paths = Dict{LLVM.Value, StoragePath}()
        slots = Dict{LLVM.Value, Vector{Tuple{Int, StoragePath}}}()
        use = storage_use(storage_roots(operand), caller, nothing, summaries, paths, slots)
        others = gets_object_twice(call, paths, slots, summaries)
        passed = stores_seen_by_caller(passed, call, position, offset, summaries)
        after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
        for (written, store) in passed, (read_at, read) in use.loads
            may_overlap(written, read_at) || continue
            (!summaries.headers || may_follow(read, call, after)) && return (store, read)
        end
        if summaries.headers
            inside = nothing
            # What this function does with memory that `call` put the object into.
            for (written, store) in use.stores, (read_at, read) in use.loads
                (put_by(summaries, call, written) || put_by(summaries, call, read_at)) || continue
                may_overlap(written, read_at) || continue
                # What one run of `call` does by itself is left to `fn`, which does not know that
                # it gets the object through two parameters (`others`).
                if read != store
                    past = may_follow(read, store, after)
                elseif store != call || in_loop(call) || !others
                    past = store != call || in_loop(call)
                else
                    inside === nothing && (inside = misses_inside(call, paths, slots, summaries, 0))
                    past = inside
                end
                past && return (store, read)
            end
        end
        (isa(operand, LLVM.Argument) && depth < MAX_CALLER_DEPTH && !(operand in seen)) || continue
        push!(seen, operand)
        at = findfirst(==(operand), collect(caller.parameters))
        (at === nothing || (isempty(passed) && !leaves_in_memory(caller, at, summaries))) && continue
        found = caller_read(caller, at, passed, summaries, seen, depth + 1)
        found === nothing || return found
    end
    return nothing
end

# `stores`, what the function that `call` calls stores into the object `offset` bytes before
# its parameter number `position`, with the copies as the caller sees them. The function may
# return the memory it stored through, and what the caller reads there is not lost. A
# preprocessed copy of the function numbers its copies anew, so those are looked up in the
# function that `call` names.
function stores_seen_by_caller(
        stores::Vector{Tuple{StoragePath, LLVM.Instruction}}, call::LLVM.CallInst,
        position::Int, offset::Int, summaries::StorageSummaries,
    )::Vector{Tuple{StoragePath, LLVM.Instruction}}
    seen = Tuple{StoragePath, LLVM.Instruction}[]
    through_copy = nothing
    for (written, store) in stores
        written.copy == 0 ? push!(seen, (written, store)) : (through_copy = store)
    end
    through_copy === nothing && return seen
    known = length(seen)
    called = call.called_operand
    if differentiates_body(called) && position <= length(called.parameters)
        inner = callee_storage_use(
            called, Tuple{Int, StoragePath}[(position, object_path())], Tuple{Int, Int, StoragePath}[], summaries,
        )
        for (rel, _) in (inner === nothing ? () : inner.stores)
            rel.copy == 0 && continue
            at = extend_path(StoragePath(Int[], offset, false), path_in_caller(summaries, call, rel, Int[]))
            push!(seen, (at, through_copy))
        end
    end
    length(seen) == known || return seen
    for (written, store) in stores
        written.copy == 0 || push!(seen, (StoragePath(written.fields, written.offset, written.deep, ANY_COPY, written.own), store))
    end
    return seen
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

A program that stores through another header of the array, as `vec` makes one, or through an
object that also holds active data loses the derivative only if the read does not go through
the same shadow, and has a right one otherwise. So these are followed in a second walk, which
counts a read only where it may miss the store (`reads_past`, `beside_active`). With `own_shadow` false the object is its own shadow, and
every read after the store misses it.
"""
function constant_storage_misuse(
        gutils::GradientUtils,
        @nospecialize(cur::LLVM.Value),
        fn::LLVM.Function,
        own_shadow::Bool = true,
    )::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}
    summaries = StorageSummaries(; pass = FIRST_PASS)
    found = constant_storage_misuse(gutils, cur, fn, own_shadow, summaries)
    # A rule may read its destination while computing it. The first walk keeps
    # only one read per place. Look again with ordering so that a later read
    # in this function, the next loop iteration or a caller still counts.
    if own_shadow && found !== nothing && found[1] == found[2] && rule_destination(found[1]) !== nothing
        found = constant_storage_misuse(
            gutils, cur, fn, own_shadow, StorageSummaries(; headers = true, pass = FIRST_PASS); internal_read = found[1],
        )
    elseif found === nothing && summaries.met_header[]
        found = constant_storage_misuse(gutils, cur, fn, own_shadow, StorageSummaries(; headers = true, pass = FIRST_PASS))
    end
    (found === nothing && has_second_pass(fn.parent)) || return found
    # With `headers`, a call that reads what it wrote through the one shadow that it gets loses nothing (`reads_past`).
    return constant_storage_misuse(gutils, cur, fn, own_shadow, StorageSummaries(; headers = true, pass = SECOND_PASS))
end

# Whether `read` may see what `store`, in the same function, wrote into the object, but not
# through the shadow the store went into. Each pointer to the object that the function puts
# into active memory gets a shadow of its own there, so one call that gets the object through
# one such pointer (`one_slot`) reads back what it wrote, unless it runs again.
function reads_past(
        read::LLVM.Instruction, store::LLVM.Instruction, one_slot::Set{LLVM.Instruction},
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    return may_follow(read, store, after) || (read == store && !(read in one_slot))
end

function constant_storage_misuse(
        gutils::GradientUtils,
        @nospecialize(cur::LLVM.Value),
        fn::LLVM.Function,
        own_shadow::Bool,
        summaries::StorageSummaries;
        internal_read::Union{Nothing, LLVM.CallInst} = nothing,
        only_rule::Bool = false,
    )::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}
    roots = storage_roots(cur)
    use = storage_use(roots, fn, gutils, summaries)
    written_here = use.stores.found
    if only_rule
        written_here = Tuple{StoragePath, LLVM.Instruction}[
            (place, store) for (place, store) in all_accesses(use.stores) if store == internal_read
        ]
        isempty(written_here) && return nothing
    end
    # Later walks in `fn` may start from more than this object.
    one_slot = own_shadow ? copy(summaries.one_slot) : Set{LLVM.Instruction}()
    internal_read === nothing || push!(one_slot, internal_read)
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (written, store) in written_here, (read_at, read) in use.reads
        may_overlap(written, read_at) || continue
        (!summaries.headers || reads_past(read, store, one_slot, after)) && return (store, read)
    end
    if summaries.headers
        # Code the walk does not see may read at any later time.
        for (written, store) in written_here, (read_at, read) in use.lost
            may_overlap(written, read_at) || continue
            (read != store || !(read in one_slot)) && return (store, read)
        end
    end
    isempty(use.stores) && !summaries.headers && return nothing
    # A rule may write through a select or phi and the caller may read one
    # of its inputs directly. Follow each distinct argument back to the caller.
    if only_rule && length(roots) > 1
        checked = Set{LLVM.Argument}()
        for root in roots
            arg = constant_data_argument(root)
            (arg === nothing || arg in checked) && continue
            push!(checked, arg)
            found = argument_storage_misuse(fn, arg, roots, written_here, summaries, one_slot, after)
            found === nothing || return found
        end
        return nothing
    end
    arg = constant_data_argument(cur)
    arg === nothing && return nothing
    return argument_storage_misuse(fn, arg, roots, written_here, summaries, one_slot, after)
end

function argument_storage_misuse(
        fn::LLVM.Function, arg::LLVM.Argument, roots::Vector{LLVM.Value},
        written_here::Vector{Tuple{StoragePath, LLVM.Instruction}}, summaries::StorageSummaries,
        one_slot::Set{LLVM.Instruction}, after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Union{Nothing, Tuple{LLVM.Instruction, LLVM.Instruction}}
    position = findfirst(==(arg), collect(fn.parameters))
    position === nothing && return nothing
    isempty(written_here) && !leaves_in_memory(fn, position, summaries) && return nothing
    # Another caller may read where this one does not, so the callers of `fn` cannot share its
    # derivative (`define_shared_callee!`).
    enzyme_ctx = enzyme_context()
    isempty(enzyme_ctx.shared_in_progress) || (enzyme_ctx.shared_caller_checks += 1)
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
        (extend_path(place, written), store) for (written, store) in written_here
    ]
    for (written, store) in stores, (read_at, read) in held.loads
        may_overlap(written, read_at) || continue
        (!summaries.headers || reads_past(read, store, one_slot, after)) && return (store, read)
    end
    seen = Set{LLVM.Argument}((arg,))
    return caller_read(fn, position, stores, summaries, seen, 1)
end

"""
    constant_store_misused(gutils, st, data)::Bool

Whether `st`, a store of the constant object `data` into a field that shares the primal
as its shadow (`CONSTANT_FIELD_STORE`), needs a check (`constant_store_checked`) that
finds the object used as temporary storage for differentiated values
(`constant_storage_misuse`).

Julia copies a tuple for every call it is passed to, so a function that hands `n` arrays
in a tuple to `n` callees stores each array `n` times, and following one array visits all
these copies. An array that nothing stores into, whatever is active, is never such storage.
That holds for every store of it in the function and for every derivative of the function,
so the other stores are marked as needing no check.
"""
function constant_store_misused(gutils::GradientUtils, st::LLVM.StoreInst, @nospecialize(data::LLVM.Value))::Bool
    constant_store_checked(st) || return false
    fn = st.parent.parent
    pass = has_second_pass(fn.parent) ? SECOND_PASS : FIRST_PASS
    isempty(storage_use(storage_roots(data), fn, nothing, StorageSummaries(; headers = true, pass)).stores) ||
        return constant_storage_misuse(gutils, data, fn, false) !== nothing
    for u in data.uses
        other = u.user
        isa(other, LLVM.StoreInst) && other.operands[1] == data && other.parent.parent == fn || continue
        haskey(other.metadata, CONSTANT_FIELD_STORE) || continue
        other.metadata[CONSTANT_FIELD_STORE] = MDNode(LLVM.Metadata[])
    end
    return false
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
        elseif isa(cur, LLVM.SelectInst) || called_function_name(cur) in ("julia.gc_loaded", DATA_AT_DISTANCE) ||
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
        return "a constant argument of type `" * string(typ)::String * "`"
    elseif name === Symbol("#self#")
        return "the function itself, of type `" * string(typ)::String * "`"
    end
    return "the constant argument `" * string(name)::String * "::" * string(typ)::String * "`"
end

# The first line of the error for constant data used as temporary storage, by which
# `showerror` tells it from a mixed activity that runtime activity could resolve.
const CONSTANT_STORAGE_HEADLINE =
    "Constant data is used as temporary storage for differentiated values."

"""
    constant_storage_message(cur, store, read, bt)::String

The message of the `EnzymeRuntimeActivityError` raised for the constant object
`cur`, into which `store` stores a value that depends on a differentiated input
and which `read` reads, or something later if that is `nothing`.
"""
function constant_storage_message(
        @nospecialize(cur::LLVM.Value),
        store::LLVM.Instruction,
        read::Union{Nothing, LLVM.Instruction},
        @nospecialize(bt),
    )::String
    io = IOBuffer()
    println(io, CONSTANT_STORAGE_HEADLINE)
    println(io)
    arg = constant_data_argument(cur)
    holder = arg === nothing ? "a global or literal object" : describe_constant_argument(arg)
    reader = read === nothing ? "a later read, here or in a caller" :
        read.parent.parent == store.parent.parent ? "a read in this function" : "a read in a caller"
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
    if called_function_name(store) == CONSTANT_STORAGE_CHECK
        println(io, " Value stored before the read:   " * string(store.arguments[3]))
        println(io, " Same address:                   " * string(store.arguments[4]))
    else
        println(io, " A store into it:                " * string(store))
    end
    read === nothing || println(io, " A read of it:                   " * string(read))
    if bt !== nothing
        show_frames(io, bt)
    end
    return String(take!(io))
end

# The last place in `bb` before it enters a `try`, for a check that may raise. On Julia 1.10 the handler is in place
# once the block has entered it, but the block only tests at its end whether it runs again for an error. An error
# raised in between was raised again and again, without end.
function outside_try(bb::LLVM.BasicBlock)::LLVM.Instruction
    for inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        name = called_function_name(inst)
        (name in EXCEPTION_HANDLER_PUSHES || name in EXCEPTION_HANDLER_ENTRIES) && return inst
    end
    return bb.terminator
end

"""
    mark_constant_storage!(mod, primalf, args_activity, read_later = Pair{Int, Tuple}[], only_read_later = false)

Ask for a check of every `Const` argument of `primalf`, the function to differentiate,
that it may use as temporary storage for differentiated values.

Such an argument needs no shadow of its own, so nothing that libEnzyme reports leads to a
check of it, which needs the activity analysis of `primalf`. A call of
`CONSTANT_STORAGE_CHECK` with the argument, or with a pointer in it if it is a tuple or an
object passed by value (`first_pointer!`), gives its handler (`check_constant_storage!`)
that analysis. Only an argument of which `primalf` may read what it stored gets one
(`find_misuse!`). A function that `primalf` hands the argument to and that may do the same
on its own gets one too: only its own analysis says which of its inputs are constant. One
with a rule is not differentiated, so its callers decide.

A tuple or an object passed by value may hold a buffer that the function replaces where it
does not fit, or only writes on some path, which shows when the derivative runs. So what goes
through no copy is checked right before each store that a read may see, in the function that
stores (`add_late_stores!`), and only if the store cannot go into another buffer. Where other
calls of that function store what nothing reads, it gets a copy of its own (`copy_late_callees!`).
`unmark_constant_storage!` removes what is left of the calls.

A method that a dynamic call reaches is differentiated on its own, when the program runs. A call that
gets such an argument which may be read afterwards says so (`read_later_operands`), and `read_later`
has the parameters of `primalf` for which such a call has said it, with the places that are read
(`ReadLaterArg`): every store that such a read may see is checked. With `only_read_later`, nothing else is.
"""
function mark_constant_storage!(
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE},
        read_later::Vector{Pair{Int, Tuple}} = Pair{Int, Tuple}[], only_read_later::Bool = false,
    )::Nothing
    # Each argument to check, and whether only for what goes through a copy.
    marked = Dict{LLVM.Argument, Bool}()
    late = LateStores()
    full_walks, copy_walks = StorageSummaries[], StorageSummaries[]
    for pass in (FIRST_PASS, SECOND_PASS)
        pass == SECOND_PASS && !has_second_pass(mod) && break
        summaries = StorageSummaries(true; pass)
        by_value = StorageSummaries(true; copies_only = true, pass)
        find_constant_storage!(marked, late, summaries, by_value, mod, primalf, args_activity, read_later, only_read_later)
        push!(full_walks, summaries)
        push!(copy_walks, by_value)
    end
    isempty(marked) && isempty(late.stores) && isempty(late.selected) && isempty(late.buffers) &&
        isempty(late.addresses) && isempty(late.dispatches) && return nothing
    # The full check decides for a function that both walks met.
    for walk in Iterators.flatten((copy_walks, full_walks)), ((fn, direct, held), use) in walk.known
        (only_read_later || !may_misuse(use) || !isempty(held) || length(direct) != 1) && continue
        (fn == primalf || haskey(fn.function_attributes, "enzyme_math")) && continue
        # An integer address has no pointer for first_pointer!. The caller checks
        # the object it came from, including any misuse inside the callee.
        p = fn.parameters[direct[1][1]]
        holds_pointer(p.value_type) && (marked[p] = walk.copies_only)
    end
    copy_late_callees!(late, marked, primalf)
    check, fty = constant_storage_check!(mod)
    builder = IRBuilder()
    checked = Set{LLVM.Function}()
    # In the order of the module, so that the derivative is the same every time.
    for fn in mod.functions, p in fn.parameters
        haskey(marked, p) || continue
        push!(checked, fn)
        position!(builder, LLVM.before(outside_try(fn.entry)))
        call!(
            builder, fty, check,
            LLVM.Value[first_pointer!(builder, p), ConstantInt(LLVM.Int32Type(), marked[p] ? CHECK_COPIES : CHECK_ALL)],
        )
    end
    # A helper writes through the selected array. Guard the check with the overlap
    # of its data and the field read directly, including distinct headers on one buffer.
    for (store, p, i, offset, written, read, view) in late.buffers
        position!(builder, LLVM.before(store))
        writer = ArgumentArray(FROM_CONST, i, view ? 0 : ARGUMENT_ITSELF, written, true, nothing)
        reader = ArgumentArray(FROM_CONST, 0, offset, read, true, nothing)
        field = argument_array!(builder, p, reader, mod.datalayout)
        selected = argument_array!(builder, store.arguments[i], writer, mod.datalayout)
        overlap = arrays_overlap!(builder, field, reader, selected, writer, LATE_READ)
        kind = view ? CHECK_VIEW_PARENT : CHECK_BUFFER
        call!(
            builder, fty, check,
            LLVM.Value[first_pointer!(builder, p), ConstantInt(LLVM.Int32Type(), kind), overlap],
        )
        push!(checked, store.parent.parent)
    end
    # The address may lead into the array that is read, or into another one.
    for (store, p, offset, T) in late.addresses
        position!(builder, LLVM.before(store))
        reader = ArgumentArray(FROM_CONST, 0, offset, T, true, nothing)
        array = argument_array!(builder, p, reader, mod.datalayout)
        inside = lies_in_array!(builder, store.operands[2], array, reader)
        call!(
            builder, fty, check,
            LLVM.Value[first_pointer!(builder, p), ConstantInt(LLVM.Int32Type(), CHECK_BUFFER), inside],
        )
        push!(checked, store.parent.parent)
    end
    # The derivative of the method that such a call reaches has the check.
    for (call, operands) in late.dispatches
        note_read_later!(call, Tuple{Int, Vector{Int}, Int, Bool}[(i, at.fields, at.offset, at.deep) for (i, at) in operands])
        push!(checked, call.parent.parent)
    end
    for (store, p, kind) in late.stores
        position!(builder, LLVM.before(store))
        call!(builder, fty, check, LLVM.Value[first_pointer!(builder, p), ConstantInt(LLVM.Int32Type(), kind)])
        push!(checked, store.parent.parent)
    end
    for (store, read, p) in late.selected
        position!(builder, LLVM.before(read))
        same = LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, store.operands[2], read.operands[1])
        call!(
            builder, fty, check,
            LLVM.Value[first_pointer!(builder, p), ConstantInt(LLVM.Int32Type(), CHECK_SELECTED), store.operands[1], same],
        )
        push!(checked, read.parent.parent)
    end
    dispose(builder)
    withdraw_checked_callees!(checked, primalf)
    return nothing
end

# The function to call for a check, and its type. It is variadic, so that it takes a pointer of any type. It may
# write memory no other code sees, which keeps the call until libEnzyme meets it.
constant_storage_check!(mod::LLVM.Module) = get_function!(
    mod, CONSTANT_STORAGE_CHECK, LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[]; vararg = true),
    LLVM.Attribute[EnumAttribute(:nounwind), EnumAttribute(:willreturn), EnumAttribute(:nofree), only_inaccessible_memory()],
)

# The places in parameter `n` that `read_later` has (`mark_constant_storage!`).
function read_places(read_later::Vector{Pair{Int, Tuple}}, n::Int)::Vector{StoragePath}
    found = StoragePath[]
    for (i, places) in read_later
        i == n || continue
        for (fields, offset, deep) in places
            push!(found, StoragePath(collect(Int, fields), offset, deep))
        end
    end
    return found
end

# Whether a function of `mod` calls a method that is only known when the program runs.
function calls_dispatch(mod::LLVM.Module)::Bool
    for name in ("julia.call", "julia.call2")
        haskey(mod.functions, name) || continue
        for u in mod.functions[name].uses
            is_dispatch(u.user) && return true
        end
    end
    return false
end

# Withdraw the functions `checked`, which hold a check of a constant argument, and all that
# call them from being shared: a shared derivative of one may come from a caller that did not
# ask for the check, or raise for what another caller did.
function withdraw_checked_callees!(checked::Set{LLVM.Function}, primalf::LLVM.Function)::Nothing
    todo = collect(checked)
    calls = LLVM.CallInst[]
    while !isempty(todo)
        fn = pop!(todo)
        fn == primalf ||
            withdraw_shared_callee!(fn, "a check of a constant argument needs the activity of its caller")
        direct_call_sites!(empty!(calls), fn, fn.parent)
        for call in calls
            caller = call.parent.parent
            caller in checked && continue
            push!(checked, caller)
            push!(todo, caller)
        end
    end
    return nothing
end

# Says of a function that it touches no memory that other code can see.
only_inaccessible_memory()::LLVM.Attribute = LLVM.version().major <= 15 ?
    EnumAttribute(:inaccessiblememonly) :
    EnumAttribute(LLVM.MemoryEffects(inaccessiblemem = :readwrite))

# The stores to check right before they happen, each with the parameter of its function that it
# goes through and whether that holds the object (`add_late_stores!`), and the calls that lead to
# such stores in another function.
struct LateStores
    stores::Vector{Tuple{LLVM.Instruction, LLVM.Argument, Int}}
    known::Set{Tuple{LLVM.Instruction, LLVM.Argument, Int}}
    calls::Set{LLVM.CallInst}
    selected::Vector{Tuple{LLVM.StoreInst, LLVM.LoadInst, LLVM.Argument}}
    # Call, constant argument, array operand number, byte offset of the field read,
    # the Julia types of the selected array and that field, and whether the
    # operand holds the parent of a view.
    buffers::Vector{Tuple{LLVM.CallInst, LLVM.Argument, Int, Int, DataType, DataType, Bool}}
    # Store, constant argument, byte offset of the field with the array that a read may see, and its Julia type.
    addresses::Vector{Tuple{LLVM.StoreInst, LLVM.Argument, Int, DataType}}
    # Dynamic call and its operands that lead to what a read may see after it (`StorageUse.dispatched`), each
    # with the place that is read, relative to the operand.
    dispatches::Vector{Tuple{LLVM.CallInst, Vector{Tuple{Int, StoragePath}}}}
end
LateStores() = LateStores(
    Tuple{LLVM.Instruction, LLVM.Argument, Int}[], Set{Tuple{LLVM.Instruction, LLVM.Argument, Int}}(),
    Set{LLVM.CallInst}(), Tuple{LLVM.StoreInst, LLVM.LoadInst, LLVM.Argument}[],
    Tuple{LLVM.CallInst, LLVM.Argument, Int, Int, DataType, DataType, Bool}[],
    Tuple{LLVM.StoreInst, LLVM.Argument, Int, DataType}[], Tuple{LLVM.CallInst, Vector{Tuple{Int, StoragePath}}}[],
)

# Check the stores of a function into `param` that a read of its caller at one of `places` may see.
function add_read_later!(
        late::LateStores, seen::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}, param::LLVM.Argument, use::StorageUse,
        places::Vector{StoragePath}, held::Bool, summaries::StorageSummaries,
    )::Nothing
    lost = Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}()
    for (written, store) in all_accesses(use.stores), place in places
        (!in_own_block(written) && same_place(written, place) && !kept_in_reshaped(written, place)) || continue
        viewed, found = get(lost, store, (false, StoragePath[]))
        left = summaries.dispatched ? place : written
        left in found || push!(found, left)
        lost[store] = (viewed || in_reshaped(written) && in_view(written), found)
    end
    return add_lost_stores!(late, seen, param, use, lost, held, summaries)
end

# Note where the operands of the dynamic call `call` lead to one of `places`, which are read after it, or to
# the object at all.
function add_late_dispatch!(
        late::LateStores, call::LLVM.CallInst, use::StorageUse, places::Union{Nothing, Vector{StoragePath}},
    )::Nothing
    found = Tuple{Int, StoragePath}[]
    for (i, from, path) in use.dispatched[call]
        if places === nothing
            push!(found, (i, extend_path(from, below(object_path()))))
            continue
        end
        for place in places
            there = place_in_operand(from, path, place)
            there === nothing || push!(found, (i, there))
        end
    end
    isempty(found) || push!(late.dispatches, (call, unique!(found)))
    return nothing
end

function add_late_store!(late::LateStores, store::LLVM.Instruction, param::LLVM.Argument, kind::Int)::Nothing
    (store, param, kind) in late.known && return nothing
    push!(late.known, (store, param, kind))
    push!(late.stores, (store, param, kind))
    return nothing
end

"""
    copy_late_callees!(late, marked, primalf)

Give the calls in `late.calls` a copy of the function they call where other calls reach it too: a
helper may store what a read sees in one call, and what nothing reads in another. The check of a
store in the helper would raise for both. The copy gets the checks (`late`, `marked`) and the
other calls keep the function as it is. A function that can call itself is not copied, nor any
once the copies would add too much code (`READONLY_COPY_FLOOR`): there the check raises for each
call.
"""
function copy_late_callees!(late::LateStores, marked::Dict{LLVM.Argument, Bool}, primalf::LLVM.Function)::Nothing
    isempty(late.calls) && return nothing
    mod = primalf.parent
    recursive = Dict{LLVM.Function, Bool}()
    calls = LLVM.CallInst[]
    budget = 0
    for fn in mod.functions
        budget += instruction_count(fn)
    end
    budget = max(budget, READONLY_COPY_FLOOR)
    for fn in callers_first(primalf)
        wanted = LLVM.CallInst[]
        for call in late.calls
            call.called_operand == fn && push!(wanted, call)
        end
        (fn == primalf || isempty(wanted)) && continue
        direct_call_sites!(empty!(calls), fn, mod) && all(in(late.calls), calls) && continue
        n = instruction_count(fn)
        (n > budget || calls_itself(fn, recursive)) && continue
        budget -= n
        copy_late_callee!(late, marked, fn, wanted)
    end
    return nothing
end

# Make the calls `wanted` of `fn` call a copy of it, which gets the checks in `fn`.
function copy_late_callee!(
        late::LateStores, marked::Dict{LLVM.Argument, Bool}, fn::LLVM.Function, wanted::Vector{LLVM.CallInst},
    )::Nothing
    # Both functions stay in the module, so its debug information is copied too.
    dup = LLVM.clone(fn; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
    dup.linkage = LLVM.Linkage.Internal
    withdraw_shared_callee!(dup, "a check of a constant argument needs the activity of its caller")
    for call in wanted
        call.called_function = dup
    end
    twins = Dict{LLVM.Value, LLVM.Value}()
    for (param, twin) in zip(fn.parameters, dup.parameters)
        twins[param] = twin
        haskey(marked, param) && (marked[twin] = marked[param])
    end
    for (bb, twin_bb) in zip(fn.blocks, dup.blocks), (inst, twin) in zip(bb.instructions, twin_bb.instructions)
        twins[inst] = twin
    end
    for (i, (store, param, kind)) in enumerate(late.stores)
        store.parent.parent == fn && (late.stores[i] = (twins[store], twins[param], kind))
    end
    for (i, (store, read, param)) in enumerate(late.selected)
        store.parent.parent == fn && (late.selected[i] = (twins[store], twins[read], twins[param]))
    end
    for (j, (store, param, i, offset, written, read, view)) in enumerate(late.buffers)
        store.parent.parent == fn && (late.buffers[j] = (twins[store], twins[param], i, offset, written, read, view))
    end
    for (j, (store, param, offset, T)) in enumerate(late.addresses)
        store.parent.parent == fn && (late.addresses[j] = (twins[store], twins[param], offset, T))
    end
    for (j, (call, operands)) in enumerate(late.dispatches)
        call.parent.parent == fn && (late.dispatches[j] = (twins[call], operands))
    end
    for call in collect(late.calls)
        call.parent.parent == fn || continue
        delete!(late.calls, call)
        push!(late.calls, twins[call])
    end
    return nothing
end

# The functions with a body that `primalf` reaches through direct calls, each after all that call
# it, unless they call each other.
function callers_first(primalf::LLVM.Function)::Vector{LLVM.Function}
    done = LLVM.Function[]
    seen = Set{LLVM.Function}()
    todo = Tuple{LLVM.Function, Bool}[(primalf, false)]
    while !isempty(todo)
        fn, visited = pop!(todo)
        if visited
            push!(done, fn)
            continue
        end
        fn in seen && continue
        push!(seen, fn)
        push!(todo, (fn, true))
        for bb in fn.blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            called = inst.called_operand
            differentiates_body(called) && !(called in seen) && push!(todo, (called, false))
        end
    end
    return reverse!(done)
end

# Whether the second of the two walks may see more than the first one (`FIRST_PASS`): the function of a custom rule has a
# call that is looked up (`resolve_rule_dispatches!`), or catches errors.
function has_second_pass(mod::LLVM.Module)::Bool
    enzyme_context().rule_bodies === nothing || return true
    for enter in handler_entries(mod)
        may_run_in_rule(enter.parent.parent) && return true
    end
    return false
end

# Find what `mark_constant_storage!` checks: the arguments go into `marked`, and the stores into `late`. `summaries` and
# `by_value` are for its walks with and without the stores that go through no copy.
function find_constant_storage!(
        marked::Dict{LLVM.Argument, Bool}, late::LateStores, summaries::StorageSummaries, by_value::StorageSummaries,
        mod::LLVM.Module, primalf::LLVM.Function, args_activity::Vector{API.CDIFFE_TYPE},
        read_later::Vector{Pair{Int, Tuple}}, only_read_later::Bool,
    )::Nothing
    pass = summaries.pass
    past_rules = StorageSummaries(true; copies_only = true, rules = RULES_SKIPPED, pass)
    # `add_rule_stores!` compares paths of these two walks, so both give an array the same number.
    with_results = StorageSummaries(true; copies_only = true, rules = RULE_RESULTS, copies = past_rules.copies, pass)
    in_rules = StorageSummaries(true; copies_only = true, rules = RULE_BODIES, pass)
    seen = Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}()
    seen_past = Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}()
    seen_results = Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}()
    seen_in_rules = Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}()
    compared = Set{Tuple{LLVM.Argument, Bool}}()
    dispatched = pass == FIRST_PASS && calls_dispatch(mod) ? StorageSummaries(true; copies_only = true, dispatched = true) : nothing
    seen_dispatched = Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}()
    for (n, (p, act)) in enumerate(zip(primalf.parameters, args_activity))
        (act == API.DFT_CONSTANT && holds_pointer(p.value_type)) || continue
        copies_only = !isa(p.value_type, LLVM.PointerType)
        # What the caller may read there afterwards.
        places = read_places(read_later, n)
        only_read_later && isempty(places) && continue
        if dispatched !== nothing
            handed = storage_use(LLVM.Value[p], primalf, nothing, dispatched)
            add_late_stores!(late, seen_dispatched, p, handed, false, false, copies_only, dispatched)
            add_read_later!(late, seen_dispatched, p, handed, places, copies_only, dispatched)
        end
        use = storage_use(LLVM.Value[p], primalf, nothing, copies_only ? by_value : summaries)
        isempty(use.misused) || only_read_later || (marked[p] = copies_only)
        copies_only || !isempty(places) || continue
        copies_only || (use = storage_use(LLVM.Value[p], primalf, nothing, by_value))
        if !by_value.met_rule[]
            copies_only && add_late_stores!(late, seen, p, use, false, false, true, by_value)
            add_read_later!(late, seen, p, use, places, copies_only, by_value)
            continue
        end
        past = storage_use(LLVM.Value[p], primalf, nothing, past_rules)
        through = storage_use(LLVM.Value[p], primalf, nothing, with_results)
        inside = storage_use(LLVM.Value[p], primalf, nothing, in_rules)
        if copies_only
            add_late_stores!(late, seen_past, p, past, false, false, true, past_rules)
            add_rule_stores!(late, seen_past, seen_results, compared, p, past, through, true, past_rules, with_results)
            add_late_stores!(late, seen_in_rules, p, inside, false, false, true, in_rules)
        end
        add_read_later!(late, seen_past, p, past, places, copies_only, past_rules)
        add_read_later!(late, seen_results, p, through, places, copies_only, with_results)
        add_read_later!(late, seen_in_rules, p, inside, places, copies_only, in_rules)
    end
    return nothing
end

# Add the stores of `use`, what a function does with its parameter `param`, that a read may
# see (`late`), or all of them if the read is in a caller (`all_stores`), but those through a view
# that the function makes only if that read may see them (`viewed`): each where it
# happens, with the parameter of that function it goes through. With `held`, `param` is a tuple
# or an object passed by value, or points to one. Such an object is immutable, and its memory
# is a stack slot of a caller, which can also hold differentiated numbers beside its fields. So
# a store into the slot itself is no store into the caller's data.
function add_late_stores!(
        late::LateStores, seen::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}},
        param::LLVM.Argument, use::StorageUse, all_stores::Bool, viewed::Bool, held::Bool, summaries::StorageSummaries,
    )::Nothing
    (param, all_stores, viewed, held) in seen && return nothing
    push!(seen, (param, all_stores, viewed, held))
    for (store, position, in_slot) in use.writers
        in_slot = in_slot && held
        in_slot && position <= 0 && continue
        (all_stores || haskey(use.late, store)) || continue
        if summaries.dispatched && is_dispatch(store)
            add_late_dispatch!(late, store, use, all_stores ? nothing : use.late_at[store])
            continue
        elseif isa(store, LLVM.StoreInst) && position == UNCHECKED
            check_address!(late, param, store, use, all_stores ? nothing : use.late_at[store])
            continue
        elseif position in (UNCHECKED, RETURNED_BUFFER)
            check_returned_buffer!(late, param, store, use, all_stores ? nothing : use.late_at[store], summaries)
            continue
        end
        outside, through_view = get(use.late, store, (false, false))
        outside |= all_stores
        through_view |= all_stores && viewed
        position == THROUGH_VIEW && !through_view && continue
        if position == UNCHECKED_BELOW
            (all_stores || loses_unchecked(use, store, lost_places(use, use.late_at[store]))) &&
                add_late_store!(late, store, param, CHECK_CALL)
            continue
        elseif position <= 0
            add_late_store!(late, store, param, held ? CHECK_STORE_BELOW : CHECK_STORE)
            continue
        end
        called = store.called_operand::LLVM.Function
        inner = callee_storage_use(
            called, Tuple{Int, StoragePath}[(position, object_path())], Tuple{Int, Int, StoragePath}[], summaries,
        )
        inner === nothing && continue
        push!(late.calls, store)
        if summaries.dispatched && outside && !all_stores
            # Only what is read counts, not all that such a call may store.
            before_read = read_within(use, store, position, inner, through_view, use.late_at[store])
            add_lost_stores!(late, seen, called.parameters[position], inner, before_read, in_slot, summaries)
            outside = false
        end
        add_late_stores!(late, seen, called.parameters[position], inner, outside, through_view, in_slot, summaries)
        within = Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}()
        for (call, i, lost, at, lost_view) in use.late_within
            (call == store && i == position) || continue
            known_view, places = get(within, lost, (false, StoragePath[]))
            within[lost] = (known_view || lost_view, push!(places, at))
        end
        isempty(within) || add_lost_stores!(late, seen, called.parameters[position], inner, within, in_slot, summaries)
    end
    return nothing
end

# Where `ptr` points in the object of `param`, or `nothing` if there is more on the way to it than
# known offsets and loads.
function path_from(param::LLVM.Argument, @nospecialize(ptr::LLVM.Value))::Union{Nothing, StoragePath}
    fields = Int[]
    base, last_offset = constant_field_pointer(ptr)
    while isa(base, LLVM.LoadInst)
        base, offset = constant_field_pointer(base.operands[1])
        pushfirst!(fields, offset)
    end
    return base == param ? StoragePath(fields, last_offset, false) : nothing
end

# Where `at`, a place relative to the operand `ptr` of a call, is in the object of `param`, or `nothing` if that is not
# known. `ptr` may be a stack slot that the pointers to parts of the object were stored in.
function places_behind(
        param::LLVM.Argument, @nospecialize(ptr::LLVM.Value), at::StoragePath, dl::LLVM.DataLayout,
    )::Union{Nothing, Vector{StoragePath}}
    given = path_from(param, ptr)
    given === nothing || return StoragePath[extend_path(given, at)]
    slot, off = constant_field_pointer(ptr)
    (is_stack_slot(slot) && off != ANY_OFFSET && !isempty(at.fields)) || return nothing
    stored = stored_values(slot, dl)
    isempty(stored) && return nothing
    found = StoragePath[]
    for (offset, _, val) in stored
        holds_pointer(val.value_type) || continue
        from = isa(val.value_type, LLVM.PointerType) ? path_from(param, val) : nothing
        from === nothing && return nothing
        (at.fields[1] == ANY_OFFSET || at.fields[1] + off == offset) || continue
        push!(found, extend_path(from, StoragePath(at, at.fields[2:end], at.offset, at.deep)))
    end
    return found
end

# The stores of `inner`, what a function does with the operand `ptr` that it gets, which leave a number at one of
# `places` in the object of `param`: as `lost` of `add_lost_stores!`, or `nothing` if that is not known.
function lost_within(
        param::LLVM.Argument, @nospecialize(ptr::LLVM.Value), inner::StorageUse, viewed::Bool,
        places::Vector{StoragePath}, dl::LLVM.DataLayout,
    )::Union{Nothing, Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}}
    within = Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}()
    for (at, store) in all_accesses(inner.stores)
        behind = places_behind(param, ptr, at, dl)
        behind === nothing && return nothing
        for here in behind, place in places
            same_place(here, place) || continue
            _, found = get!(within, store, (viewed, StoragePath[]))
            at in found || push!(found, at)
        end
    end
    return within
end

# Where `place` in the object is in what an operand of a call points to, if that leads to `path` in the object from
# `from` (`StorageUse.dispatched`), or `nothing` if it is not reached that way.
function place_in_operand(from::StoragePath, path::StoragePath, place::StoragePath)::Union{Nothing, StoragePath}
    rel = path.copy == 0 && place.copy == 0 ? place_from(path, place) : below(object_path())
    return rel === nothing ? nothing : extend_path(from, rel)
end

# The same as `lost_within` for `StorageSummaries.dispatched`: the stores of `inner`, what the callee of `call` does
# with operand `position`, before a read at one of `places`, each with these places, relative to that operand.
function read_within(
        use::StorageUse, call::LLVM.CallInst, position::Int, inner::StorageUse, viewed::Bool, places::Vector{StoragePath},
    )::Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}
    within = Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}()
    for (i, from, path) in use.dispatched[call], place in places
        there = i == position ? place_in_operand(from, path, place) : nothing
        there === nothing && continue
        for (at, store) in all_accesses(inner.stores)
            same_place(at, there) || continue
            _, found = get!(within, store, (viewed, StoragePath[]))
            there in found || push!(found, there)
        end
    end
    return within
end

# Add the stores in `lost`, which are some of those of `use`: each where it happens, as `add_late_stores!`
# does. `lost` has whether what is lost is written through a view (`in_view`), and at which places, or none if
# that is not known. The function is `depth` calls down.
function add_lost_stores!(
        late::LateStores, seen::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}},
        param::LLVM.Argument, use::StorageUse, lost::Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}, held::Bool,
        summaries::StorageSummaries, depth::Int = 0,
    )::Nothing
    for (store, position, in_slot) in use.writers
        haskey(lost, store) || continue
        viewed, places = lost[store]
        isempty(places) || (places = lost_places(use, places))
        if summaries.dispatched && is_dispatch(store)
            add_late_dispatch!(late, store, use, isempty(places) ? nothing : places)
            continue
        elseif isa(store, LLVM.StoreInst) && position == UNCHECKED
            check_address!(late, param, store, use, isempty(places) ? nothing : places)
            continue
        elseif position in (UNCHECKED, RETURNED_BUFFER)
            check_returned_buffer!(late, param, store, use, isempty(places) ? nothing : places, summaries)
            continue
        end
        position == THROUGH_VIEW && !viewed && continue
        in_slot = in_slot && held
        if position == UNCHECKED_BELOW
            (isempty(places) || loses_unchecked(use, store, places)) && add_late_store!(late, store, param, CHECK_CALL)
            continue
        elseif position <= 0
            in_slot || add_late_store!(late, store, param, held ? CHECK_STORE_BELOW : CHECK_STORE)
            continue
        end
        called = store.called_operand::LLVM.Function
        inner = callee_storage_use(
            called, Tuple{Int, StoragePath}[(position, object_path())], Tuple{Int, Int, StoragePath}[], summaries,
        )
        inner === nothing && continue
        push!(late.calls, store)
        within = if isempty(places) || depth >= MAX_CALLER_DEPTH
            nothing
        elseif summaries.dispatched
            read_within(use, store, position, inner, viewed, places)
        else
            lost_within(param, store.arguments[position], inner, viewed, places, store.parent.parent.parent.datalayout)
        end
        if within === nothing
            add_late_stores!(late, seen, called.parameters[position], inner, true, viewed, in_slot, summaries)
            continue
        end
        add_lost_stores!(late, seen, called.parameters[position], inner, within, in_slot, summaries, depth + 1)
    end
    return nothing
end

# The accesses in `accesses` that `others` does not have. One call may access several places, so a place
# counts with the instruction, whichever way the pointer to it took.
function only_in(accesses::StorageAccesses, others::StorageAccesses)::Vector{Tuple{StoragePath, LLVM.Instruction}}
    known = Set{Tuple{StoragePath, LLVM.Instruction}}()
    for (at, inst) in all_accesses(others)
        push!(known, (only_place(at), inst))
    end
    found = Tuple{StoragePath, LLVM.Instruction}[]
    for (at, inst) in all_accesses(accesses)
        (only_place(at), inst) in known || push!(found, (at, inst))
    end
    return found
end

# `path` without the memory that a pointer to it went through.
only_place(path::StoragePath)::StoragePath = with_via(path, NO_MEMORY)

# Whether an access at `direct` is in the block that `ruled`, a place reached through the result
# of a rule, is in. A rule that returns one of several arrays says nothing about a certain one, so
# the fields that lead to the array must be the same. From Julia 1.11 on, merging the pointers
# to an array's data and memory can leave the last field unknown. Allow that wildcard, but still
# require overlapping paths. For the first field, the object itself must be a possible array
# (`of_array`), to keep the two fields of a tuple of `Ref`s apart, for example. A copy of
# the numbers of an array is `deep`, and in the block that it copies. A function that Enzyme cannot
# look into may read anything below the array that it gets, so also its numbers, which are behind the
# first or the second field. Else, where `ruled` is anything below another place, it may be in some
# other block.
function in_ruled_block(ruled::StoragePath, direct::StoragePath, of_array::Bool)::Bool
    direct.deep && !ruled.deep && return starts_with(ruled.fields, direct.fields)
    n = length(ruled.fields)
    if ruled.deep && length(direct.fields) == n + 1 && (n > 0 || of_array)
        return direct.fields[end] in (VERSION >= v"1.11-" ? (0, sizeof(Int)) : (0,)) &&
            direct.fields[1:n] == ruled.fields
    end
    length(direct.fields) == n && starts_with(ruled.fields, direct.fields) || return false
    for i in 1:(VERSION >= v"1.11-" && (n > 1 || of_array) ? n - 1 : n)
        ruled.fields[i] == direct.fields[i] || return false
    end
    return true
end

# Whether `param` may be an array, by the type that its function declares.
function may_be_array(param::LLVM.Argument)::Bool
    isa(param.value_type, LLVM.PointerType) || return false
    fn = param.parent
    ty, _ = enzyme_extract_parm_type(fn, findfirst(==(param), collect(fn.parameters))::Int, false)
    return ty === nothing || typeintersect(ty, Array) !== Union{}
end

"""
    add_rule_stores!(late, seen_past, seen_results, compared, param, past, through, held, past_rules, with_results)

Add the stores into the object of `param` whose derivative is lost because only the store or only
the read goes through what a function with a custom rule returned: that has the shadow its rule
gives it, and the constant object has none. `past` is what the function does with `param` past
such calls, and `through` also what it does with their results, so an access that only `through`
has goes through a rule. If both do, the rule decides, and if neither does, `add_late_stores!`
has the store. The other arguments are as there, one set for each walk.
"""
function add_rule_stores!(
        late::LateStores,
        seen_past::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}}, seen_results::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}},
        compared::Set{Tuple{LLVM.Argument, Bool}}, param::LLVM.Argument, past::StorageUse, through::StorageUse,
        held::Bool, past_rules::StorageSummaries, with_results::StorageSummaries,
    )::Nothing
    (param, held) in compared && return nothing
    push!(compared, (param, held))
    # Each walk keeps only one read of a place in a block, so `through` may lack one of `past`.
    add_seen_stores!(late, seen_results, param, through, only_in(through.stores, past.stores), past.reads, true, held, with_results)
    add_seen_stores!(late, seen_past, param, past, all_accesses(past.stores), only_in(through.reads, past.reads), false, held, past_rules)
    for (store, position, in_slot) in through.writers
        position <= 0 && continue
        called = store.called_operand::LLVM.Function
        direct = Tuple{Int, StoragePath}[(position, object_path())]
        inner_past = callee_storage_use(called, direct, Tuple{Int, Int, StoragePath}[], past_rules)
        inner_through = callee_storage_use(called, direct, Tuple{Int, Int, StoragePath}[], with_results)
        (inner_past === nothing || inner_through === nothing) && continue
        add_rule_stores!(
            late, seen_past, seen_results, compared, called.parameters[position], inner_past, inner_through,
            in_slot && held, past_rules, with_results,
        )
    end
    return nothing
end

# A wildcard for a field can mean that the rule chose between two arrays or two Refs.
# The gradient is lost only when the rule and the direct access use the same one.
# Compare the addresses at the load if a dominating store outside a loop and a load access
# equally sized aligned numbers. Otherwise keep the check at the store. Bound the
# number of comparisons even in a function with many loads and stores.
function check_selected!(
        late::LateStores, param::LLVM.Argument, store::LLVM.Instruction, read::LLVM.Instruction,
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    (store isa LLVM.StoreInst && read isa LLVM.LoadInst) || return false
    pair = (store, read, param)
    pair in late.selected && return true
    length(late.selected) < MAX_ROUND_PAIRS || return false
    ty = read.value_type
    ty isa LLVM.FloatingPointType && ty == store.operands[1].value_type || return false
    store.operands[2].value_type == read.operands[1].value_type || return false
    min(store.alignment, read.alignment) >= LLVM.storage_size(param.parent.parent.datalayout, ty) || return false
    may_follow(store, store, after) && return false
    (store.parent == read.parent ? comes_before(store, read) : comes_after_block(read, store)) || return false
    push!(late.selected, pair)
    return true
end

# A callable can pass its immutable cache on by reference. Its fields then
# have the same offsets as in the by-value argument, unless the references
# have been split off into a separate argument. That argument has its own
# compact tuple type with the offsets of the references in it.
function buffer_field_type(param::LLVM.Argument, offset::Int)::Union{Nothing, DataType}
    fn = param.parent
    n = findfirst(==(param), collect(fn.parameters))::Int
    if isa(param.value_type, LLVM.PointerType)
        T, cc = enzyme_extract_parm_type(fn, n, false)
        (
            cc == GPUCompiler.BITS_REF && T isa DataType && isconcretetype(T) &&
                !ismutabletype(T) && inline_roots_type(T) == 0
        ) || return nothing
    end
    for field in argument_arrays(fn, n, FROM_CONST)
        field.at == offset && field.fixed && is_number_array(field.T) && return field.T
    end
    return nothing
end

# A helper can return a view of a constant matrix or of a new matrix.
# Julia passes the parent in the view itself or, with separate roots, in the
# helper's return roots. The writer gets those as they are, or a copy of them.
function returned_parent(store::LLVM.CallInst, i::Int)::Bool
    slot, off = constant_field_pointer(store.arguments[i])
    (is_stack_slot(slot) && off == 0) || return false
    filled_by_call(slot) && return true
    gets_roots(store.called_operand, i) || return false
    val = last_stored(store, slot, 0, store.parent.parent.parent.datalayout)
    (isa(val, LLVM.LoadInst) && is_tracked_object(val)) || return false
    slot, off = constant_field_pointer(val.operands[1])
    return is_stack_slot(slot) && off == 0 && filled_by_call(slot)
end

# Whether a call puts what it returns, or the references in it, into the stack slot `slot`.
function filled_by_call(@nospecialize(slot::LLVM.Value))::Bool
    for u in slot.uses
        call = u.user
        isa(call, LLVM.CallInst) && result_memory(call, slot) != 0 && return true
    end
    return false
end

# The type of the parent at offset zero of operand i if this call can write
# through it. With split roots, the view type belongs to the preceding operand.
function returned_parent_type(store::LLVM.CallInst, i::Int, summaries::StorageSummaries)::Union{Nothing, DataType}
    called = store.called_operand::LLVM.Function
    split = gets_roots(called, i)
    j = split ? i - 1 : i
    j > 0 || return nothing
    T, cc = enzyme_extract_parm_type(called, j, false)
    (cc == GPUCompiler.BITS_REF && T isa DataType && T <: SubArray && isconcretetype(T)) || return nothing
    (inline_roots_type(T) != 0) == split || return nothing
    parent = fieldtype(T, 1)
    (is_number_array(parent) && returned_parent(store, i)) || return nothing
    inner = callee_storage_use(called, Tuple{Int, StoragePath}[], [(i, 0, object_path())], summaries)
    return inner === nothing || isempty(inner.stores) ? nothing : parent
end

function view_buffer_field(param::LLVM.Argument, at::StoragePath)::Union{Nothing, DataType}
    (at.copy == 0 && !isempty(at.fields) && at.fields[1] != ANY_OFFSET) || return nothing
    return buffer_field_type(param, at.fields[1])
end

# The type of a parameter that is an array itself, not an object that has it in a field.
function itself_type(param::LLVM.Argument)::Union{Nothing, DataType}
    is_tracked_object(param) || return nothing
    n = findfirst(==(param), collect(param.parent.parameters))::Int
    T, _ = enzyme_extract_parm_type(param.parent, n, false)
    return is_number_array(T) ? T : nothing
end

# The type of operand i if it is an array that a helper returned and this call can write into it.
function returned_array_type(store::LLVM.CallInst, i::Int, summaries::StorageSummaries)::Union{Nothing, DataType}
    op = store.arguments[i]
    (is_tracked_object(op) && from_body(op)) || return nothing
    T, _ = enzyme_extract_parm_type(store.called_operand::LLVM.Function, i, false)
    return is_number_array(T) && may_store_through(store, i, summaries) ? T : nothing
end

# Only guard an array or a view that can be written through. Comparing the array or the
# actual parent with the original one lets the same derivative run on the fresh branch.
# A caller may see a write even if the writer never reads the buffer locally.
function check_returned_buffer!(
        late::LateStores, param::LLVM.Argument, store::LLVM.CallInst,
        use::StorageUse, places::Union{Nothing, Vector{StoragePath}}, summaries::StorageSummaries,
    )::Nothing
    called = store.called_operand::LLVM.Function
    itself = itself_type(param)
    for i in 1:length(called.parameters)
        written = returned_parent_type(store, i, summaries)
        view = written !== nothing
        view || (written = returned_array_type(store, i, summaries))
        written === nothing && continue
        if itself !== nothing
            check = (store, param, i, ARGUMENT_ITSELF, written, itself, view)
            check in late.buffers || push!(late.buffers, check)
            continue
        end
        places === nothing && (places = StoragePath[p for (p, inst) in all_accesses(use.stores) if inst == store])
        for at in places
            field = view_buffer_field(param, at)
            field === nothing && continue
            check = (store, param, i, at.fields[1], written, field, view)
            check in late.buffers || push!(late.buffers, check)
        end
    end
    return nothing
end

# The same for `store`, whose address may lead into an array of `param` or into another one, such as the result of
# a custom rule that returns its argument in some cases. The store is checked if the address lies in the array.
function check_address!(
        late::LateStores, param::LLVM.Argument, store::LLVM.StoreInst, use::StorageUse,
        places::Union{Nothing, Vector{StoragePath}},
    )::Nothing
    # `lies_in_array!` loads the data pointer of the array in the address space of the store.
    LLVM.addrspace(store.operands[2].value_type) in (0, ARRAY_DATA) || return nothing
    itself = itself_type(param)
    if itself !== nothing
        check = (store, param, ARGUMENT_ITSELF, itself)
        check in late.addresses || push!(late.addresses, check)
        return nothing
    end
    places === nothing && (places = StoragePath[p for (p, inst) in all_accesses(use.stores) if inst == store])
    for at in places
        field = view_buffer_field(param, at)
        field === nothing && continue
        check = (store, param, at.fields[1], field)
        check in late.addresses || push!(late.addresses, check)
    end
    return nothing
end

# The same choice when the writer is a helper. Only one of its arguments may
# be written through. Compare whole arrays, since the individual stores are in
# another function. An unknown field, changing size or another possible writer
# leaves the unconditional check in place.
function check_selected_buffer!(
        late::LateStores, param::LLVM.Argument, store::LLVM.CallInst, written::StoragePath,
        read_at::StoragePath, summaries::StorageSummaries,
    )::Bool
    length(written.fields) == length(read_at.fields) == 2 || return false
    offset = read_at.fields[1]
    written.fields[1] == ANY_OFFSET && offset != ANY_OFFSET || return false
    for (call, arg, _, at, _, _, view) in late.buffers
        (!view && call == store && arg == param && at == offset) && return true
    end
    length(late.buffers) < MAX_ROUND_PAIRS || return false
    called = store.called_operand
    differentiates_body(called) || return false
    pos = 0
    for (i, op) in enumerate(store.arguments)
        holds_pointer(op.value_type) && may_store_through(store, i, summaries) || continue
        (pos == 0 && is_tracked_object(op) && (from_rule(op) || from_body(op))) || return false
        pos = i
    end
    0 < pos <= length(called.parameters) || return false
    T, _ = enzyme_extract_parm_type(called, pos, false)
    is_number_array(T) || return false
    field = buffer_field_type(param, offset)
    (field === nothing || may_resize_arrays(param.parent)) && return false
    push!(late.buffers, (store, param, pos, offset, T, field, false))
    return true
end

# The calls in `fn` of itself or of a function that leads back to it.
function recursive_calls(fn::LLVM.Function)::Vector{LLVM.CallInst}
    found = LLVM.CallInst[]
    leads_back = Dict{LLVM.Function, Bool}(fn => true)
    for bb in fn.blocks, call in bb.instructions
        isa(call, LLVM.CallInst) && isa(call.called_operand, LLVM.Function) || continue
        called = call.called_operand::LLVM.Function
        haskey(leads_back, called) || (leads_back[called] = reaches_function(called, fn))
        leads_back[called] && push!(found, call)
    end
    return found
end

# Whether `fn` or a function that it calls calls `target`.
function reaches_function(fn::LLVM.Function, target::LLVM.Function)::Bool
    seen = Set{LLVM.Function}((fn,))
    todo = LLVM.Function[fn]
    while !isempty(todo)
        for bb in pop!(todo).blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            called = inst.called_operand
            called == target && return true
            (isa(called, LLVM.Function) && !(called in seen)) || continue
            push!(seen, called)
            push!(todo, called)
        end
    end
    return false
end

# Whether `read` may see what `store` leaves, both in a function that calls itself with the calls `again`: one
# of the two happens in such a call. Only if that call runs in between, so before a read or after a store of its caller.
function may_follow_in_recursion(
        read::LLVM.Instruction, store::LLVM.Instruction, again::Vector{LLVM.CallInst},
        after::Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}},
    )::Bool
    for call in again
        (may_follow(call, store, after) || may_follow(read, call, after)) && return true
    end
    return false
end

# Add the stores in `stores`, which are some of those of `use`, that one of `reads` may see: each
# where it happens, as `add_late_stores!` does. The stores go through a rule (`ruled_stores`), or
# the reads do.
function add_seen_stores!(
        late::LateStores, seen::Set{Tuple{LLVM.Argument, Bool, Bool, Bool}},
        param::LLVM.Argument, use::StorageUse, stores::AbstractVector{Tuple{StoragePath, LLVM.Instruction}},
        reads::AbstractVector{Tuple{StoragePath, LLVM.Instruction}}, ruled_stores::Bool, held::Bool,
        summaries::StorageSummaries,
    )::Nothing
    (isempty(stores) || isempty(reads)) && return nothing
    lost = Dict{LLVM.Instruction, Tuple{Bool, Vector{StoragePath}}}()
    # As in add_lost_stores!, only check a direct store known to be into this object.
    direct = Set{LLVM.Instruction}()
    # Such a store may also go into another array. The address of the read shows which.
    unsure = Set{LLVM.Instruction}()
    for (writer, position, in_slot) in use.writers
        position == 0 && !(in_slot && held) && push!(direct, writer)
        position == UNCHECKED && isa(writer, LLVM.StoreInst) && push!(unsure, writer)
    end
    after = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    of_array = may_be_array(param)
    again = param.parent in summaries.recursive ? recursive_calls(param.parent) : LLVM.CallInst[]
    for (written, store) in stores, (read_at, read) in reads
        # What goes through a copy, the other walk checks (`StorageSummaries.copies_only`).
        (written.copy == 0 && read_at.copy == 0 && may_overlap(written, read_at)) || continue
        kept_in_reshaped(written, read_at) && continue
        follows = may_follow(read, store, after)
        follows || may_follow_in_recursion(read, store, again, after) || continue
        follows && isempty(again) && store in unsure && check_selected!(late, param, store, read, after) && continue
        if !(ruled_stores ? in_ruled_block(written, read_at, of_array) : in_ruled_block(read_at, written, of_array))
            (written.deep || read_at.deep) && continue
            store in direct && check_selected!(late, param, store, read, after) && continue
            ruled_stores && store in direct && store isa LLVM.CallInst &&
                check_selected_buffer!(late, param, store, written, read_at, summaries) && continue
        end
        viewed = first(get(lost, store, (false, StoragePath[]))) || in_reshaped(written) && in_view(written)
        lost[store] = (viewed, StoragePath[])
    end
    return add_lost_stores!(late, seen, param, use, lost, held, summaries)
end

# Remove the calls of `mark_constant_storage!` and `mark_overwritten_reads!` from the derivative and from the primal, or
# replace them by what they stand for.
function unmark_constant_storage!(mod::LLVM.Module, mode::API.CDerivativeMode)::Nothing
    place_range_notes!(mod, mode)
    for name in (CONSTANT_STORAGE_CHECK, OVERWRITTEN_READ_CHECK)
        haskey(mod.functions, name) || continue
        fn = mod.functions[name]
        for u in collect(fn.uses)
            LLVM.erase!(u.user)
        end
        LLVM.erase!(fn)
    end
    return nothing
end

# Whether `use.writers` has `store` with `position`.
function has_writer(use::StorageUse, store::Union{Nothing, LLVM.Instruction}, position::Int)::Bool
    for (writer, at, _) in use.writers
        writer == store && at == position && return true
    end
    return false
end

# The store `checked` if it is one of `use.writers` that a check of `kind` raises for, else `nothing`.
function raising_store(
        use::StorageUse, checked::Union{Nothing, LLVM.Instruction}, kind::Int, gutils::GradientUtils,
    )::Union{Nothing, LLVM.Instruction}
    for (writer, position, in_slot) in use.writers
        writer == checked || continue
        position in (UNCHECKED, RETURNED_BUFFER) && kind in (CHECK_BUFFER, CHECK_VIEW_PARENT) && return writer
        position in (IN_SLOT, UNCHECKED, UNCHECKED_BELOW, RETURNED_BUFFER) && continue
        if position > 0
            # The check in the callee needs a constant parameter.
            in_slot && !is_constant_value(gutils, writer.arguments[position]) && return writer
        elseif !(in_slot && kind in (CHECK_STORE_BELOW, CHECK_BUFFER, CHECK_VIEW_PARENT))
            return writer
        end
    end
    return nothing
end

# The store that `mark_constant_storage!` put the call `check` before, or `nothing`.
function checked_store(check::LLVM.CallInst)::Union{Nothing, LLVM.Instruction}
    inst = LLVM.next(check)
    while inst !== nothing
        (isa(inst, LLVM.StoreInst) || isa(inst, LLVM.AtomicRMWInst) || isa(inst, LLVM.AtomicCmpXchgInst)) && return inst
        if isa(inst, LLVM.CallInst)
            # Another check of the same store, a note of what it stores, or a note for the debugger.
            name = called_function_name(inst)
            (name == CONSTANT_STORAGE_CHECK || name in RANGE_NOTE_CALLS || startswith(name, "llvm.dbg.")) || return inst
        end
        inst = LLVM.next(inst)
    end
    return nothing
end

# Marks the end of a block of the derivative that raises for a store.
const RAISES_FOR_STORE = "enzymejl_raises_for_store"

# Raise in the derivative if the argument of `orig`, a call of `CONSTANT_STORAGE_CHECK`,
# is temporary storage for differentiated values.
function check_constant_storage!(B::LLVM.IRBuilder, gutils::GradientUtils, orig::LLVM.CallInst)::Nothing
    data = orig.arguments[1]
    kind = storage_check_kind(orig)
    kind == CHECK_CAUGHT_OPERAND && return nothing
    kind == CHECK_CAUGHT && return check_caught_error_store!(B, gutils, orig)
    # A function that several calls share may get active data from another one.
    is_constant_value(gutils, data) || return nothing
    roots = storage_roots(data)
    # A pointer taken from an argument passed by value stands for all of it.
    held = data
    while isa(held, LLVM.ExtractValueInst)
        held = held.operands[1]
    end
    held != data && isa(held, LLVM.Argument) && (roots = LLVM.Value[held])
    if kind == CHECK_SELECTED
        may_be_active(gutils, orig.arguments[3], StorageSummaries(true; copies_only = true)) || return nothing
        same = new_from_original(gutils, orig.arguments[4])
        message = constant_storage_message(data, orig, nothing, instruction_backtrace(orig))
        raise_overwritten_read!(B, orig, message, same)
        return nothing
    end
    rules = kind >= CHECK_STORE ? RULE_RESULTS : RULES_FOLLOWED
    summaries = StorageSummaries(true; copies_only = kind != CHECK_ALL, rules, pass = FIRST_PASS)
    last = checked = nothing
    if kind >= CHECK_STORE
        # One error in a block is enough, as a block can have hundreds of such stores, and most that
        # store a constant take no walk of the object to see.
        checked = checked_store(orig)
        last = B.insert_block.terminator
        last !== nothing && haskey(last.metadata, RAISES_FOR_STORE) && return nothing
        isa(checked, LLVM.StoreInst) && !may_be_active(gutils, checked.operands[1], summaries) && return nothing
    end
    found = nothing
    for pass in (FIRST_PASS, SECOND_PASS)
        pass == SECOND_PASS && !has_second_pass(orig.parent.parent.parent) && break
        pass == SECOND_PASS && (summaries = StorageSummaries(true; copies_only = kind != CHECK_ALL, rules, pass))
        found = storage_to_report(gutils, orig, roots, kind, checked, summaries)
        found === nothing || break
    end
    if found === nothing && kind >= CHECK_STORE && isa(checked, LLVM.StoreInst) && get_runtime_activity(gutils)
        # The argument went through a stack slot, whose shadow has the argument itself with runtime activity.
        message = constant_storage_message(data, checked, nothing, instruction_backtrace(checked))
        raise_overwritten_read!(B, orig, message, lacks_shadow!(B, gutils, checked.operands[2]))
        return nothing
    end
    found === nothing && return nothing
    store, read = found
    message = constant_storage_message(data, store, read, instruction_backtrace(store))
    if kind in (CHECK_BUFFER, CHECK_VIEW_PARENT)
        raise_overwritten_read!(B, orig, message, new_from_original(gutils, orig.arguments[3]))
        return nothing
    end
    last === nothing || (last.metadata[RAISES_FOR_STORE] = LLVM.MDNode(LLVM.Metadata[]))
    raise_constant_storage!(B, orig, message)
    return nothing
end

# The store that the check `orig` of `kind` raises for, and the read that may see it if `kind` is for an argument, or
# `nothing`. `roots` are the pointers to the constant data, and `checked` is the store after the check, if it is for one.
function storage_to_report(
        gutils::GradientUtils, orig::LLVM.CallInst, roots::Vector{LLVM.Value}, kind::Int,
        checked::Union{Nothing, LLVM.Instruction}, summaries::StorageSummaries,
    )::Union{Nothing, Tuple{LLVM.Instruction, Union{Nothing, LLVM.Instruction}}}
    fn = orig.parent.parent
    use = storage_use(roots, fn, gutils, summaries)
    kind >= CHECK_STORE || return isempty(use.misused) ? nothing : first(use.misused)
    met_rule = summaries.met_rule[]
    pass = summaries.pass
    store = nothing
    if kind == CHECK_CALL
        # The walk that passes over the functions with a custom rule may have asked for this check, too.
        if !has_writer(use, checked, UNCHECKED_BELOW)
            summaries = StorageSummaries(true; copies_only = true, rules = RULES_SKIPPED, pass)
            use = storage_use(roots, fn, gutils, summaries)
        end
        has_writer(use, checked, UNCHECKED_BELOW) && (store = checked)
    else
        store = raising_store(use, checked, kind, gutils)
    end
    if store === nothing && met_rule
        # So may the walk of what the functions with a custom rule do themselves.
        summaries = StorageSummaries(true; copies_only = true, rules = RULE_BODIES, pass)
        use = storage_use(roots, fn, gutils, summaries)
        if kind == CHECK_CALL
            has_writer(use, checked, UNCHECKED_BELOW) && (store = checked)
        else
            store = raising_store(use, checked, kind, gutils)
        end
    end
    return store === nothing ? nothing : (store, nothing)
end

function raise_constant_storage!(B::LLVM.IRBuilder, orig::LLVM.CallInst, message::String)::Nothing
    mi, world = mixed_activity_method(orig)
    if mi === nothing
        emit_error(B, nothing, message, EnzymeRuntimeActivityError{Cstring, Nothing, Nothing})
    else
        emit_error(B, nothing, (message, mi, world), EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt})
    end
    return nothing
end
