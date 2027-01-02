# Pointer fields of stack slots and fresh objects that only ever hold constant data.
#
# An immutable struct that holds a `Const` array beside an active one, such as
# `Overlay(base, active)` or a `view` or `reshape` of it, is passed by reference to
# a function that is not inlined. The struct's stack slot is active memory, so
# Enzyme needs a shadow for each pointer stored into it, and the constant array
# has none. The mixed-activity handler then gives it a zero-filled copy of the
# whole array (`constant_argument_data`), on every call and at every such store,
# however few of its elements are read.
#
# The copy is needed only because the callee's loads of the field are active: they
# read from an active argument, and Enzyme accumulates the derivative of each
# element read through the loaded pointer into the field's shadow. This pass
# proves, before differentiation, that a field only ever holds constant data
# (`Const` arguments of the differentiated function, memory reached from them,
# and values loaded from other such fields), following the slot through the
# internal functions it is passed to by reference. It then tags every load of the
# field as inactive and every store into it with `enzymejl_constant_field`. No
# derivative flows through the loaded pointer, so the field's shadow is never read
# or written, and the mixed-activity handler stores the primal pointer into it,
# as it already does for data whose type cannot hold derivatives. A value written
# through a tagged load into constant memory is not differentiated, which is the
# documented behaviour for values stored into `Const` arguments.
#
# A read such as `iszero(s) ? base[j] : active[s]` meets the same problem without
# any struct: LLVM folds its two loads into one load through a select or phi of
# the two pointers, which merges a pointer into constant data with an active one.
# That pointer has no shadow either, so the handler raised
# `EnzymeRuntimeActivityError` for it, or copied the whole array on every
# execution. `split_constant_merges!` puts the load back on each side, so the
# constant side loads a value that has no derivative.
#
# The same read can take its constant side from data the function made itself, as
# in `iszero(s) ? c[i] : active[s]` with `c = base[rows]` or `copy(base)`. No proof
# before differentiation can say that such data is constant, since it can as well
# hold derivatives, but none is needed: putting the load back on each side is
# correct whatever activity analysis finds, so `merge_wanted` also takes a merge
# with such a side. The load can also sit behind a branch that follows the merge,
# such as the bounds check of `result[i] = …` that LLVM sinks it past. Moving it
# above that branch would read where the program does not, so
# `duplicate_merge_tails!` clones the blocks between the merge and the load for each
# predecessor, which brings the merge down to the load. The same goes for a merge of
# whole arrays that is read through, `v = iszero(s) ? c : active; v[i]`, whose only
# other use is the error of the bounds check of that read, on a path that never
# returns and so is never differentiated.
#
# Nested modes meet the struct again in the outer compilation. Reverse over
# Forward inlines the inner derivative into the outer function, which then builds
# the struct and passes it to the inner derivative of the non-inlined function, so
# the outer Reverse needs the same proof. The externally visible wrapper of the
# inner derivative stays in the module after it was inlined and builds the same
# struct from its own parameters, which are not `Const`. It never runs in the
# differentiated call, so the pass follows only code the differentiated function
# can reach (`reachable_functions`).
#
# One function can receive several places of a slot, as a vararg method that holds
# a `Const` struct in its argument tuple passes two inline views of it to the same
# `==`. A field is therefore a class of places `(root, offset)`: an access through
# a parameter reaches every place its call sites pass, so those places are proved
# constant together, and the struct's other fields keep their own proof.
#
# LLVM can also merge the addresses of fields: where it duplicates a branch, each side
# computes the address of the same field, and a phi joins the two, and `c ? s.a : s.b` can
# become one load through a select of two addresses. Such a phi or select is followed like a
# parameter that receives each of the merged places (`constant_field_merge_base!`).
#
# A recursive function passes a slot on to itself, as the pairwise `mapreduce_impl`
# does with the lazy broadcast that `sum` reduces. Passed on at the offset it was
# received at, the slot adds no place, so the proof holds through the recursion.
#
# A pointer can also be forwarded through several records without ever being
# observed. Such fields need no shadow regardless of their stored values: prove
# this by propagating observations backward along the field-copy graph. This
# avoids copying unused literal metadata, without treating the contents of a
# mutable literal object as constant when code actually reads or writes them.
#
# A custom rule (an `EnzymeRules` rule, Enzyme's own included) that takes an immutable
# holding pointers, such as a `SparseMatrixCSC`, receives it by reference: a pointer into
# the caller's slot, as when the matrix sits inline in a tuple of `Const` and active
# arguments. Julia passes it `nocapture` `readonly`, and the rule reads only that
# argument's bytes (`enzyme_pointee_size`), so the call is a read of those bytes, not an
# escape of the slot. When every byte it reads is constant data, the call is tagged
# `enzymejl_constant_rule_args` with that argument's position, and the rule receives the
# argument as `Const` (`enzyme_custom_setup_args`). It never reads the shadow of those
# fields, so they keep the primal as their shadow, as with a plain `Const` argument. A
# pointer loaded from a constant field and passed to a custom rule is constant to
# libEnzyme through the load's tag, so the rule receives it as `Const` too.
#
# Julia 1.12+ splits such an argument into two operands: its data, and an array of its
# inline roots (its pointers). A tag at the roots operand stands for the whole argument.
# When the argument's other fields can hold no derivative, as the integer sizes of a
# `SparseMatrixCSC` cannot, only the roots array has to be constant. A number beside the
# pointers can hold one, so then the bytes of the data operand have to be constant too
# (`custom_rule_partner`). Julia fills the data of such a record with literals and with
# numbers read or copied from a `Const` argument or from an immutable literal object
# (`reads_immutable_literal`, `copies_literal_numbers`), and the bytes of its pointers with
# ones (`filled`).
# Julia 1.13 passes a pointer into the caller's own roots array, which also holds the
# active arrays of the tuple, so libEnzyme finds that operand active. Without the tag, the
# rule received a `SparseMatrixCSC` as `Duplicated` with the primal arrays as its shadow
# and wrote its derivative into the `Const` matrix.
#
# The struct can also sit in an object on the heap, as `Ref((A, x))` does when it is passed
# to a function that is not inlined: LLVM cannot turn that object into a stack slot, and the
# copy of `A` came back. An object the function allocates is a slot like any other while
# this pass sees every use of it (`constant_field_root`), so one that is stored elsewhere,
# returned or passed to unknown code still escapes. Without this proof such an object gives
# the array one zero-filled copy, through which a value written into the array and read back
# keeps its derivative, and the handler refuses the uses where it does not
# (`constant_storage_misuse`). Neither may turn into a lost derivative, so a field of a heap
# object also needs that nothing is written through its pointer (`guarded`).
#
# A field that shares the primal as its shadow has no place for the derivative of a value
# written into its array and read back. The handler therefore makes the same check at every
# store of constant data into a field with this proof, in a stack slot as well as in a heap
# object (`constant_store_checked`): the use is refused, not differentiated wrongly.
#
# On Julia 1.12 `mul!` passes a matrix to a BLAS routine under the name of the call site,
# copies its size with a `memcpy`, and reads both factors of a small product through one
# function. A field whose pointer goes there is guarded in the same way, also in a stack
# slot (`constant_field_uses_safe`).
#
# A function can also get constant data from one call and active data from another, as a
# vararg method does that multiplies a `Const` matrix here and an active one there.
# libEnzyme differentiates it once for each, but both read the same code, and a tag on a
# load holds for every call. So a field that such a function fills from its parameter was
# given up for the constant call too, whose version then copied the array. The same goes
# for a slot passed by reference that holds the matrix.
# `copy_for_constant_callers!` gives the calls that pass constant data a copy of the
# function, and of those through which it calls itself, as the pairwise `mapreduce_impl`
# does, and the proof runs again. What a repeated proof adds had a copy or an error
# before, so it is held to the rules of a heap object: nothing is written through the
# pointer (`guarded`), also not by a custom rule (`custom_rule_only_reads`).
#
# A dotted expression reads an operand `src` that is an array through Base's
# `dest === src ? src : unalias(dest, src)`, which is `src` or, where the two may overlap, a
# copy of it. The proof rejected the merge of the two, since a copy is new memory that can
# hold derivatives, and the constant array got a zero-filled copy on every call. A copy of
# constant data holds only constant data while nothing is written through it, so it is proved
# together with the fields (`copies`). LLVM does not see what the program compares
# (`hide_object_comparisons!`), so `src` stays `src` where `dest === src` holds. A program can pick
# between the two itself. `restore_unaliased_operands!` and `restore_equal_pointers!` take such a
# merge from one array on every side, in the derivative for calls whose `Const` arguments share no
# memory with the others.
#
# In a kernel, a record holds the address of a device array's elements where it holds a Julia
# object on the host (`is_array_field_pointer`). There is no copy to fall back on there: without
# this proof, a `Const` array beside an active one ends in `EnzymeRuntimeActivityError`.
# `split_record_copies!` copies such a record field by field for it. A `memcpy` that is left
# copies other bytes and leaves the proof of the pointers as it is.
#
# The tags hold only for the activities of the current compilation;
# `strip_activity_inactive_md!` removes them after `enzyme!`.
const CONSTANT_FIELD_STORE = "enzymejl_constant_field"
const CONSTANT_RULE_ARGS = "enzymejl_constant_rule_args"
const RESHAPE_SOURCE = "enzymejl_reshape_source"
# The operand of `CONSTANT_FIELD_STORE` on a store that `mark_constant_fields!` tags.
const CONSTANT_CHECKED_STORE = "checked"

const ConstantField = Tuple{LLVM.Value, Int}

# A copy of the array `source`. From Julia 1.11 on the program allocates the `memory` of the
# copy and fills it and the copy's header itself (`writes`); before, one call does it all.
# Also another header around the elements of `source` (`reshaped_array`): the same has to hold
# for it, that `source` is constant data and that nothing is written through the new header.
struct ArrayCopy
    source::LLVM.Value
    memory::Union{Nothing, LLVM.Value}
    writes::Vector{LLVM.Instruction}
end

# A parameter by its position, and the class of a field of the slots that calls pass for it
# (`nothing` for the parameter's own data). Two calls can pass the constant data in different
# fields, so each field is noted by itself.
const MixedParameter = Tuple{Int, Union{Nothing, ConstantField}}

mutable struct ConstantFields
    primalf::LLVM.Function
    const_args::Set{LLVM.Value}
    # Slot bases: allocas, fresh objects, pointer parameters of internal functions, and the
    # phis and selects that merge addresses of these.
    # `param => [(base, delta), …]`: a call passes a pointer `delta` bytes into
    # `base` to `param`, so the field `q` bytes into `param` is the one `q + delta`
    # bytes into `base` at that call. A parameter can receive a struct nested inside
    # a slot, and several places of one slot or of several slots. A phi or select has an edge
    # to each place it merges.
    edges::Dict{LLVM.Value, Vector{ConstantField}}
    escaped::Set{LLVM.Value}
    loads::Dict{LLVM.Value, Vector{Tuple{LLVM.LoadInst, Int}}}
    stores::Dict{LLVM.Value, Vector{Tuple{LLVM.StoreInst, Int}}}
    # (offset, length) of each zero `memset`, a store of null to the fields it covers.
    zeroed::Dict{LLVM.Value, Vector{Tuple{Int, Int}}}
    # (offset, length) of each `memcpy` from or to part of the memory. The fields in these bytes
    # escape. `record_constant_fields!` moves them all to the roots.
    copied::Dict{LLVM.Value, Vector{Tuple{Int, Int}}}
    # (offset, length) of each `memset` with a constant byte that is not zero, and of each copy of
    # literal numbers (`copies_literal_numbers`): constant data, and no reference.
    # Julia 1.12+ fills the bytes of the pointers with ones in the data of a record whose pointers
    # are kept in an array of roots.
    filled::Dict{LLVM.Value, Vector{Tuple{Int, Int}}}
    reachable::Set{LLVM.Function}
    unreachable::Dict{LLVM.Function, Set{LLVM.BasicBlock}}
    callee::Dict{LLVM.Function, Bool}
    # `base => [(root, delta), …]`: every place in a root (an alloca, or a base no
    # call passes a slot to) that the memory of `base` can be (`constant_field_places`).
    places::Dict{LLVM.Value, Vector{ConstantField}}
    # Union-find over fields `(root, byte offset)`. An access through a base reaches
    # every place of that base, so those places form one class: a store writes any of
    # them and a load reads any of them.
    field_parent::Dict{ConstantField, ConstantField}
    # Classes with a place in a root whose memory escapes, or in bytes that a `memcpy` covers.
    escaped_fields::Set{ConstantField}
    # class => whether the field is still assumed constant or unobserved.
    constant::Dict{ConstantField, Bool}
    # class => its loads, for each field whose accesses are all known: it was assumed constant
    # at first, and no custom rule reads it by reference (`rule_store_only_read`).
    field_loads::Dict{ConstantField, Vector{LLVM.LoadInst}}
    # What each dynamic call returns whose method changes nothing, and `nothing` for any other
    # (`effect_free_dispatch`).
    dispatched::Dict{LLVM.CallInst, Union{Nothing, Type}}
    # `base => [(call, argument position, offset, length), …]`: a custom-rule call
    # reads `length` bytes `offset` bytes into `base` through that by-reference
    # argument (`custom_rule_reference_reads!`).
    rule_reads::Dict{LLVM.Value, Vector{Tuple{LLVM.CallInst, Int, Int, Int}}}
    # Classes with a place in a heap object (`constant_field_root`) or in a slot whose
    # addresses a phi or select merges, those that share a pointer with one, stored from
    # either into the other, and those with a use that needs it: constant only while nothing
    # is written through their pointers (`constant_field_uses_safe` with `reads_only`).
    guarded::Set{ConstantField}
    # Where the function of a custom rule leaves pointers it reads from the data a
    # parameter leads to (`hands_on_data`).
    handed_on::Dict{Tuple{LLVM.Function, Int}, Symbol}
    # Whether an earlier proof already tagged this module (`copy_for_constant_callers!`).
    repeated::Bool
    # `f => ((i, field) => calls)`: the calls that pass constant data for parameter `i` of `f`,
    # where another call does not (`note_mixed_callers!`), or a slot that holds such data in
    # the class `field` (`note_mixed_places!`).
    mixed::Dict{LLVM.Function, Dict{MixedParameter, Set{LLVM.CallInst}}}
    # The copies of arrays the module makes (`array_copy`).
    copies::Dict{LLVM.Value, ArrayCopy}
    # The ones still assumed to hold only constant data: the array is constant data and the
    # copy is only read.
    constant_copies::Set{LLVM.Value}
    # The memory of a copy and the instructions that fill the copy => the copy.
    copy_parts::Dict{LLVM.Value, LLVM.Value}
    # A reshape returned on every path of an internal helper, and all its callers.
    reshape_results::Dict{LLVM.CallInst, Vector{LLVM.CallInst}}
    # The errors that a function in the code of a custom rule catches and reads (`rule_errors`).
    rule_errors::Dict{LLVM.Function, Vector{RuleError}}
    enzyme_ctx::Union{EnzymeContext, Nothing}
end

function ConstantFields(primalf::LLVM.Function, const_args::Set{LLVM.Value}, enzyme_ctx::Union{EnzymeContext, Nothing} = nothing; repeated::Bool = false)
    return ConstantFields(
        primalf, const_args, Dict{LLVM.Value, Vector{ConstantField}}(), Set{LLVM.Value}(),
        Dict{LLVM.Value, Vector{Tuple{LLVM.LoadInst, Int}}}(),
        Dict{LLVM.Value, Vector{Tuple{LLVM.StoreInst, Int}}}(),
        Dict{LLVM.Value, Vector{Tuple{Int, Int}}}(),
        Dict{LLVM.Value, Vector{Tuple{Int, Int}}}(),
        Dict{LLVM.Value, Vector{Tuple{Int, Int}}}(), reachable_functions(primalf),
        Dict{LLVM.Function, Set{LLVM.BasicBlock}}(), Dict{LLVM.Function, Bool}(),
        Dict{LLVM.Value, Vector{ConstantField}}(), Dict{ConstantField, ConstantField}(),
        Set{ConstantField}(), Dict{ConstantField, Bool}(), Dict{ConstantField, Vector{LLVM.LoadInst}}(),
        Dict{LLVM.CallInst, Union{Nothing, Type}}(), Dict{LLVM.Value, Vector{Tuple{LLVM.CallInst, Int, Int, Int}}}(),
        Set{ConstantField}(), Dict{Tuple{LLVM.Function, Int}, Symbol}(), repeated,
        Dict{LLVM.Function, Dict{MixedParameter, Set{LLVM.CallInst}}}(), Dict{LLVM.Value, ArrayCopy}(),
        Set{LLVM.Value}(), Dict{LLVM.Value, LLVM.Value}(), Dict{LLVM.CallInst, Vector{LLVM.CallInst}}(),
        Dict{LLVM.Function, Vector{RuleError}}(), enzyme_ctx,
    )
end

# The functions that can run in a call of `primalf`: `primalf`, every function
# another constant or global refers to (it may be called through a pointer), and
# every function an instruction of one of these names, transitively.
function reachable_functions(primalf::LLVM.Function)::Set{LLVM.Function}
    reachable = Set{LLVM.Function}([primalf])
    for f in primalf.parent.functions
        for u in f.uses
            isa(u.user, LLVM.Instruction) && continue
            push!(reachable, f)
            break
        end
    end
    todo = collect(reachable)
    while !isempty(todo)
        f = pop!(todo)
        for bb in f.blocks, inst in bb.instructions, op in inst.operands
            if isa(op, LLVM.Function) && !(op in reachable)
                push!(reachable, op)
                push!(todo, op)
            end
        end
    end
    return reachable
end

is_tracked_pointer(@nospecialize(ty::LLVM.LLVMType)) =
    isa(ty, LLVM.PointerType) && ty.addrspace == Tracked

# Whether `ty` is the pointer through which a record holds an array: a Julia object, or in a
# kernel the address of the array's elements.
is_array_field_pointer(@nospecialize(ty::LLVM.LLVMType)) =
    is_tracked_pointer(ty) || isa(ty, LLVM.PointerType) && any_device_pointers(ty)

# Whether `val` is memory this pass can follow from where it is made: a stack slot, or
# an object the function allocates that is not an array. An `Array` or `Memory` header
# also holds a raw pointer to its elements, whose shadow has to belong to the same
# storage as the shadow of the `Memory` field beside it, so the two are not separable.
function constant_field_root(@nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    isa(val, LLVM.AllocaInst) && return true
    is_fresh_object(val) || return false
    legal, T, _ = abs_typeof(val, enzyme_ctx)
    return legal && T isa DataType && isconcretetype(T) && !is_array_type(T)
end

function is_constant_field_load(@nospecialize(inst::LLVM.Value))::Bool
    isa(inst, LLVM.LoadInst) || return false
    md = inst.metadata
    haskey(md, "enzyme_inactive") || return false
    return inactive_reason(md["enzyme_inactive"]) == INACTIVE_CONSTANT_FIELD
end

# Blocks from which every path ends in `unreachable`. Enzyme does not
# differentiate them (`getGuaranteedUnreachable`), so the throw paths that box a
# struct for an error message never see its shadow.
function guaranteed_unreachable(f::LLVM.Function)::Set{LLVM.BasicBlock}
    dead = Set{LLVM.BasicBlock}()
    changed = true
    while changed
        changed = false
        for bb in f.blocks
            bb in dead && continue
            term = bb.terminator
            term === nothing && continue
            isa(term, LLVM.RetInst) && continue
            if isa(term, LLVM.UnreachableInst)
                push!(dead, bb)
                changed = true
                continue
            end
            succs = term.successors
            isempty(succs) && continue
            if all(in(dead), succs)
                push!(dead, bb)
                changed = true
            end
        end
    end
    return dead
end

# Whether the struct `agg` is used only in the blocks `dead` (`guaranteed_unreachable`),
# there or as part of a larger one. With bounds checks on, Julia 1.11 and later packs the data
# pointer and the memory of an array for the error before it branches to it.
function aggregate_only_used_in(dead::Set{LLVM.BasicBlock}, agg::LLVM.InsertValueInst)::Bool
    for u in agg.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        user.parent in dead && continue
        (isa(user, LLVM.InsertValueInst) && aggregate_only_used_in(dead, user)) || return false
    end
    return true
end

# Whether `inst` never runs differentiated: it is in a function the differentiated
# function cannot reach, or in a block from which every path ends in `unreachable`. The code of a
# custom rule may catch that error, and then what such a block writes counts (`blocks_before_caught_throws`).
function in_unreachable(cf::ConstantFields, inst::LLVM.Instruction)::Bool
    bb = inst.parent
    f = bb.parent
    return !(f in cf.reachable) || bb in unreachable_blocks(cf, f)
end

function unreachable_blocks(cf::ConstantFields, f::LLVM.Function)::Set{LLVM.BasicBlock}
    dead = get(cf.unreachable, f, nothing)
    dead === nothing || return dead
    dead = guaranteed_unreachable(f)
    setdiff!(dead, blocks_before_caught_throws(f, dead))
    cf.unreachable[f] = dead
    return dead
end

# Whether all call sites of `f` are visible: a defined internal function, used only
# as the callee of direct calls, without a special Enzyme handler (custom rules and
# known functions carry `enzyme_math` and external linkage, see `handleCustom`).
function constant_field_callee(cf::ConstantFields, f::LLVM.Function)::Bool
    known = get(cf.callee, f, nothing)
    known === nothing || return known
    ok = !isempty(f.blocks) && f != cf.primalf &&
        f.linkage in (LLVM.API.LLVMInternalLinkage, LLVM.API.LLVMPrivateLinkage) &&
        !LLVM.isvararg(LLVM.function_type(f)) && enzyme_math_name(f) === nothing
    if ok
        for u in f.uses
            call = u.user
            if !isa(call, LLVM.CallInst) || call.called_operand != f || f in call.arguments
                ok = false
                break
            end
        end
    end
    cf.callee[f] = ok
    return ok
end

is_constant_field_base(cf::ConstantFields, @nospecialize(base::LLVM.Value)) =
    haskey(cf.edges, base)

# The places the memory of `base` can be: `(root, delta)` for every root it can
# point `delta` bytes into, following the edges of each parameter to the slots its
# call sites pass. A base that no call passes a slot to is its own root.
#
# A recursive call that passes a slot on at the offset it was received at, as the
# pairwise reduction `mapreduce_impl` does with the broadcast it reduces, passes
# memory the function already holds: that cycle adds no place. A cycle that moves
# the offset could reach unboundedly many places, so it gives that base up.
function constant_field_places(cf::ConstantFields, @nospecialize(base::LLVM.Value))::Vector{ConstantField}
    known = get(cf.places, base, nothing)
    known === nothing || return known
    out, _ = constant_field_places!(cf, base, 0, Dict{LLVM.Value, Tuple{Int, Int}}())
    return out
end

# The places of `base`, which lies `offset` bytes before the base the query started
# from, with the depth of the shallowest base on the current path that a cycle from
# here returned to (`typemax(Int)` if none). `active` holds each base on the path
# with its depth and offset. A result that returned to a base above it lacks that
# base's other places until it finishes, so it is not cached.
function constant_field_places!(cf::ConstantFields, @nospecialize(base::LLVM.Value), offset::Int, active::Dict{LLVM.Value, Tuple{Int, Int}})::Tuple{Vector{ConstantField}, Int}
    known = get(cf.places, base, nothing)
    known === nothing || return known, typemax(Int)
    edges = get(cf.edges, base, ConstantField[])
    if isempty(edges)
        out = ConstantField[(base, 0)]
        cf.places[base] = out
        return out, typemax(Int)
    end
    entry = get(active, base, nothing)
    if entry !== nothing
        depth, prev = entry
        offset == prev && return ConstantField[], depth
        push!(cf.escaped, base)
        return ConstantField[(base, 0)], typemax(Int)
    end
    depth = length(active) + 1
    active[base] = (depth, offset)
    out = ConstantField[]
    low = typemax(Int)
    for (a, delta) in edges
        places, l = constant_field_places!(cf, a, offset + delta, active)
        low = min(low, l)
        for (root, d) in places
            place = (root, d + delta)
            place in out || push!(out, place)
        end
    end
    delete!(active, base)
    low >= depth && (cf.places[base] = out)
    return out, low
end

function constant_field_find(cf::ConstantFields, field::ConstantField)::ConstantField
    parent = get(cf.field_parent, field, field)
    parent == field && return field
    root = constant_field_find(cf, parent)
    cf.field_parent[field] = root
    return root
end

function constant_field_union!(cf::ConstantFields, a::ConstantField, b::ConstantField)
    ra = constant_field_find(cf, a)
    rb = constant_field_find(cf, b)
    ra == rb || (cf.field_parent[rb] = ra)
    return
end

# The class of the field `offset` bytes into `base`, or `nothing` when no access
# this pass recorded reaches all of its places.
function constant_field_key(cf::ConstantFields, @nospecialize(base::LLVM.Value), offset::Int)::Union{Nothing, ConstantField}
    is_constant_field_base(cf, base) || return nothing
    key = nothing
    for (root, delta) in constant_field_places(cf, base)
        field = (root, delta + offset)
        haskey(cf.field_parent, field) || return nothing
        class = constant_field_find(cf, field)
        if key === nothing
            key = class
        elseif key != class
            return nothing
        end
    end
    return key
end

# Whether the field `offset` bytes into `base` is (still assumed) constant.
function constant_field_is_constant(cf::ConstantFields, @nospecialize(base::LLVM.Value), offset::Int)::Bool
    key = constant_field_key(cf, base, offset)
    return key !== nothing && get(cf.constant, key, false)
end

# Whether some place of `base` is in a root whose memory escapes.
function constant_field_base_escaped(cf::ConstantFields, @nospecialize(base::LLVM.Value))::Bool
    for (root, _) in constant_field_places(cf, base)
        root in cf.escaped && return true
    end
    return false
end

function add_constant_field_base!(cf::ConstantFields, @nospecialize(base::LLVM.Value))
    is_constant_field_base(cf, base) && return false
    cf.edges[base] = ConstantField[]
    cf.loads[base] = Tuple{LLVM.LoadInst, Int}[]
    cf.stores[base] = Tuple{LLVM.StoreInst, Int}[]
    cf.zeroed[base] = Tuple{Int, Int}[]
    cf.copied[base] = Tuple{Int, Int}[]
    cf.filled[base] = Tuple{Int, Int}[]
    return true
end

# Register `base` (an alloca, a fresh object, a pointer parameter, or a merge that
# `constant_field_merge_base!` gives its edges) and record its accesses. The memory behind a
# parameter whose call sites this pass cannot all see escapes.
function constant_field_base!(cf::ConstantFields, @nospecialize(base::LLVM.Value))
    add_constant_field_base!(cf, base) || return
    if isa(base, LLVM.Argument)
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(base))
        if f == cf.primalf || !constant_field_callee(cf, f)
            push!(cf.escaped, base)
            return
        end
    end
    walk_constant_field_base!(cf, base, base, 0)
    return
end

# Record that `b` can point `delta` bytes into `a`: a call passes a pointer that far
# into slot `a` to parameter `b`. One parameter can receive several places, of one
# slot (two inline fields of a struct passed to one function) or of several.
function add_constant_field_edge!(cf::ConstantFields, @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value), delta::Int)
    edges = cf.edges[b]
    (a, delta) in edges || push!(edges, (a, delta))
    return
end

# The byte offset of a GEP with only constant indices, or `nothing`.
function constant_gep_offset(gep::LLVM.GetElementPtrInst)::Union{Nothing, Int}
    for idx in gep.operands[2:end]
        isa(idx, LLVM.ConstantInt) || return nothing
    end
    b = LLVM.IRBuilder()
    position!(b, LLVM.before(gep))
    off = API.EnzymeComputeByteOffsetOfGEP(b, gep, LLVM.IntType(8 * sizeof(Int)))
    dispose(b)
    return isa(off, LLVM.ConstantInt) ? convert(Int, off) : nothing
end

# Strip casts and constant GEPs from a pointer: its base and byte offset.
function constant_field_pointer(@nospecialize(ptr::LLVM.Value))::Tuple{LLVM.Value, Int}
    offset = 0
    while true
        if isa(ptr, LLVM.BitCastInst) || isa(ptr, LLVM.AddrSpaceCastInst)
            ptr = ptr.operands[1]
        elseif isa(ptr, LLVM.GetElementPtrInst)
            off = constant_gep_offset(ptr)
            off === nothing && break
            offset += off
            ptr = ptr.operands[1]
        else
            break
        end
    end
    return ptr, offset
end

# Whether `store` clears a word with an integer zero, as Julia 1.12 clears the root of a
# by-reference argument that holds one reference. With more roots it is a `memset`.
function stores_zero_word(store::LLVM.StoreInst)::Bool
    val = store.operands[1]
    return isa(val, LLVM.ConstantInt) && LLVM.width(val.value_type) == 8 * sizeof(Int) && convert(Int, val) == 0
end

# Whether `ptr`, which points into a slot at an offset known only at run time, only serves to
# read numbers, as `t[c]` reads a tuple of numbers that a closure holds beside an array.
#
# A floating-point number is never a reference, so no such read takes a pointer out of the slot
# or changes one, whatever the index. An integer could be the address in a field, so it may only
# serve as an index (`only_an_index`). A write through `ptr`, a read of a pointer, or any other
# use makes the slot escape: it could reach any field.
function only_reads_numbers(cf::ConstantFields, @nospecialize(ptr::LLVM.Value), visited::Set{LLVM.Value})::Bool
    ptr in visited && return true
    push!(visited, ptr)
    for u in ptr.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        in_unreachable(cf, user) && continue
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            only_reads_numbers(cf, user, visited)
        elseif isa(user, LLVM.GetElementPtrInst)
            user.operands[1] == ptr && only_reads_numbers(cf, user, visited)
        elseif isa(user, LLVM.LoadInst)
            ty = user.value_type
            holds_only_floats(ty) ||
                (isa(ty, LLVM.IntegerType) && only_an_index(cf, user, Set{LLVM.Value}()))
        elseif isa(user, LLVM.CallInst)
            # A function that is not inlined can receive an element by reference.
            callee = user.called_operand
            isa(callee, LLVM.Function) && ptr in user.arguments && constant_field_callee(cf, callee) &&
                callee_only_reads_numbers(cf, user, callee, ptr, visited)
        else
            isa(user, LLVM.ICmpInst)
        end
        ok || return false
    end
    return true
end

function callee_only_reads_numbers(
        cf::ConstantFields, call::LLVM.CallInst, callee::LLVM.Function, @nospecialize(ptr::LLVM.Value), visited::Set{LLVM.Value},
    )::Bool
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        only_reads_numbers(cf, callee.parameters[i], visited) || return false
    end
    return true
end

# Whether the integer `val`, and everything computed from it, is only compared or used as an
# index. This is stricter than `never_pointer_again`, which lets a call that returns an integer
# take it: that function could use it as an address, or keep it.
function only_an_index(cf::ConstantFields, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value})::Bool
    val in visited && return true
    push!(visited, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        in_unreachable(cf, user) && continue
        ok = if isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.GetElementPtrInst)
            user.operands[1] != val
        elseif isa(user, LLVM.CallBase)
            isa(user, LLVM.CallInst) && integer_minmax(user) && only_an_index(cf, user, visited)
        else
            isa(user.value_type, LLVM.IntegerType) && !isa(user, LLVM.AtomicRMWInst) && only_an_index(cf, user, visited)
        end
        ok || return false
    end
    return true
end

# Whether a value of type `ty` consists of floating-point numbers only.
function holds_only_floats(@nospecialize(ty::LLVM.LLVMType))::Bool
    isa(ty, LLVM.FloatingPointType) && return true
    (isa(ty, LLVM.ArrayType) || isa(ty, LLVM.VectorType)) && return holds_only_floats(ty.element_type)
    isa(ty, LLVM.StructType) && return !isempty(ty.elements) && all(holds_only_floats, ty.elements)
    return false
end

# Record every access to the memory of `base` reached through `ptr`, which points
# `offset` bytes into it. Any use that could let other code read or write the
# memory without going through such an access makes the whole slot escape.
function walk_constant_field_base!(cf::ConstantFields, @nospecialize(base::LLVM.Value), @nospecialize(ptr::LLVM.Value), offset::Int)
    for u in ptr.uses
        user = u.user
        if !isa(user, LLVM.Instruction)
            push!(cf.escaped, base)
            continue
        end
        in_unreachable(cf, user) && continue
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            walk_constant_field_base!(cf, base, user, offset)
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            if off === nothing
                only_reads_numbers(cf, user, Set{LLVM.Value}()) || push!(cf.escaped, base)
            else
                walk_constant_field_base!(cf, base, user, offset + off)
            end
        elseif isa(user, LLVM.LoadInst)
            push!(cf.loads[base], (user, offset))
        elseif isa(user, LLVM.StoreInst) && user.operands[2] == ptr && user.operands[1] != ptr
            if stores_zero_word(user)
                push!(cf.zeroed[base], (offset, sizeof(Int)))
            else
                push!(cf.stores[base], (user, offset))
            end
        elseif isa(user, LLVM.ICmpInst)
            # Comparing the address neither reads nor writes the memory, as with
            # Julia's guard `icmp eq %field_ptr, null` before it loads a field of a
            # by-reference argument. LLVM folds that guard away only for a field at
            # offset 0, where the pointer is the `nonnull` argument itself.
            continue
        elseif isa(user, LLVM.CallInst)
            walk_constant_field_call!(cf, base, user, ptr, offset)
        elseif isa(user, PointerMerge)
            constant_field_merge_base!(cf, user) || push!(cf.escaped, base)
        else
            push!(cf.escaped, base)
        end
    end
    return
end

const PointerMerge = Union{LLVM.PHIInst, LLVM.SelectInst}

# The pointers a phi or select merges.
merged_values(phi::LLVM.PHIInst)::Vector{LLVM.Value} = LLVM.Value[v for (v, _) in phi.incoming]
merged_values(sel::LLVM.SelectInst)::Vector{LLVM.Value} = LLVM.Value[sel.operands[2], sel.operands[3]]

# How many merges `merged_constant_field_places` follows from one phi or select. A loop that
# moves an address reaches the same phi at ever new offsets.
const FIELD_MERGE_LIMIT = 64

# The places `(base, offset)` whose addresses `merge`, a phi or select, merges, directly or
# through other merges. `nothing` if it also merges a pointer to memory this pass does not
# follow, or if there are too many merges.
function merged_constant_field_places(cf::ConstantFields, merge::LLVM.Instruction)::Union{Nothing, Vector{ConstantField}}
    found = ConstantField[]
    seen = Set{ConstantField}(((merge, 0),))
    todo = ConstantField[(merge, 0)]
    while !isempty(todo)
        from, delta = pop!(todo)
        for val in merged_values(from)
            base, offset = constant_field_pointer(val)
            place = (base, offset + delta)
            if isa(base, PointerMerge)
                place in seen && continue
                length(seen) < FIELD_MERGE_LIMIT || return nothing
                push!(seen, place)
                push!(todo, place)
            elseif isa(base, LLVM.Argument) || constant_field_root(base, cf.enzyme_ctx)
                place in found || push!(found, place)
            else
                return nothing
            end
        end
    end
    return found
end

# Register `merge`, a phi or select of addresses of slots, as a base with an edge to each
# place it merges, and return true. If it can point to other memory, return false: every slot
# it merges an address of escapes.
function constant_field_merge_base!(cf::ConstantFields, merge::LLVM.Instruction)::Bool
    is_constant_field_base(cf, merge) && return true
    places = merged_constant_field_places(cf, merge)
    places === nothing && return false
    constant_field_base!(cf, merge)
    for (base, offset) in places
        constant_field_base!(cf, base)
        add_constant_field_edge!(cf, base, merge, offset)
    end
    return true
end

function walk_constant_field_call!(cf::ConstantFields, @nospecialize(base::LLVM.Value), call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), offset::Int)
    callee = call.called_operand
    if isa(callee, LLVM.Function)
        intr = LLVM.API.LLVMGetIntrinsicID(callee)
        if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
                intr == LLVM.Intrinsic("llvm.lifetime.end").id
            return
        end
        # Julia 1.12 zeroes the roots array of a by-reference argument first.
        if intr == LLVM.Intrinsic("llvm.memset").id
            ops = call.arguments
            if ops[1] == ptr && ops[2] != ptr && isa(ops[2], LLVM.ConstantInt) && isa(ops[3], LLVM.ConstantInt)
                set = convert(Int, ops[2]) == 0 ? cf.zeroed : cf.filled
                push!(set[base], (offset, convert(Int, ops[3])))
                return
            end
        end
        if copies_literal_numbers(cf, call, ptr)
            push!(cf.filled[base], (offset, copied_bytes(call)::Int))
            return
        end
        # A `memcpy` of some bytes of a record says nothing about the others. LLVM moves a tuple
        # of numbers so into the closure that holds it beside `Const` arrays.
        len = copied_bytes(call)
        if len !== nothing
            push!(cf.copied[base], (offset, len))
            return
        end
        # `objectid` only hashes the slot (`OBJECT_ID_FUNCTIONS`), and no shadow call
        # reads a field's shadow.
        callee.name in OBJECT_ID_FUNCTIONS && return
        # A heap object is also named where Julia keeps it alive or records a store into
        # it for the garbage collector. Neither reads or writes a field.
        callee.name in ("julia.write_barrier", "llvm.julia.gc_preserve_begin") && return
        if callee.name == "julia.pointer_from_objref"
            walk_constant_field_base!(cf, base, call, offset)
            return
        end
        custom_rule_reference_reads!(cf, base, call, ptr, offset) && return
    end
    rooted = rooted_call_operand(call, ptr)
    if rooted === nothing
        push!(cf.escaped, base)
        return
    end
    # A call that only roots the object does not receive it.
    rooted && callee != ptr && !(ptr in call.arguments) && return
    # A call libEnzyme never differentiates that only reads the slot, as Base's overlap check
    # `mightalias` reads one operand of a dotted expression, leaves every field as it is.
    inactive_call_arguments(call, ptr, true) && return
    if !isa(callee, LLVM.Function) || callee == ptr || !constant_field_callee(cf, callee)
        push!(cf.escaped, base)
        return
    end
    # `offset` is nonzero when the slot holds the struct the callee takes inline,
    # as a tuple of `Const` arguments holds a view.
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        constant_field_base!(cf, params[i])
        add_constant_field_edge!(cf, base, params[i], offset)
    end
    return
end

# Whether `mark_constant_fields!` proved that every byte the custom-rule `call` reads
# through its argument at position `i` (of `call.arguments`) is constant data, so the
# rule receives that argument as `Const` (`CONSTANT_RULE_ARGS`).
function constant_rule_argument(call::LLVM.CallInst, i::Int)::Bool
    md = call.metadata
    haskey(md, CONSTANT_RULE_ARGS) || return false
    for op in (md[CONSTANT_RULE_ARGS]::MDNode).operands
        isa(op, MDString) && tryparse(Int, convert(String, op)) == i && return true
    end
    return false
end

# Whether `st`, a store tagged `CONSTANT_FIELD_STORE`, puts constant data into a field that
# `mark_constant_fields!` proved constant, unlike a store of a closure's world or method
# (`mark_opaque_closure_fields!`). Before that field shares the primal as its shadow, the
# mixed-activity handler checks that the stored data is not temporary storage for
# differentiated values (`constant_storage_misuse`), as it does before it makes a
# zero-filled copy.
function constant_store_checked(st::LLVM.StoreInst)::Bool
    ops = (st.metadata[CONSTANT_FIELD_STORE]::MDNode).operands
    return !isempty(ops)
end

# The Julia argument at position `i` of the custom rule `f`, if it is passed in one
# operand: not split into data and a separate array of its inline roots (Julia 1.12+).
function custom_rule_single_operand(f::LLVM.Function, i::Int)::Bool
    i <= length(f.parameters) || return false
    ty, _ = enzyme_extract_parm_type(f, i, false)
    ty === nothing && return false
    return inline_roots_type(ty) == 0
end

# Whether a field of `T` outside its inline roots can hold a derivative, as a number can.
function data_holds_derivative(T::DataType)::Bool
    world = enzyme_world()
    for ty in non_rooted_types(T)
        active_reg(ty, world) == AnyState || return true
    end
    return false
end

# The type of the argument whose array of inline roots the parameter `i` of `f` is (Julia
# 1.12+), or `nothing` if it is another parameter.
function custom_rule_rooted_type(f::LLVM.Function, i::Int)
    for attr in collect(f.parameter_attributes[i])
        isa(attr, LLVM.StringAttribute) && attr.kind == "enzymejl_rooted_typ" || continue
        return Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, parse(UInt, (attr::LLVM.StringAttribute).value)))
    end
    return nothing
end

# The operands of the custom rule `f` that receive the Julia argument with an operand at
# position `i`: `:whole` if that is the only one, or if it is the array of inline roots of an
# argument whose data can hold no derivative; `:data` for such data; the position of the
# other operand if the argument is split in two and its data can hold a derivative;
# `:unknown` if the type of the argument is not known.
function custom_rule_partner(f::LLVM.Function, i::Int)::Union{Symbol, Int}
    i <= length(f.parameters) || return :unknown
    T = custom_rule_rooted_type(f, i)
    if T !== nothing
        (T isa DataType && inline_roots_type(T) != 0) || return :unknown
        return data_holds_derivative(T) ? i - 1 : :whole
    end
    T, _ = enzyme_extract_parm_type(f, i, false)
    T === nothing && return :unknown
    inline_roots_type(T) == 0 && return :whole
    # The roots follow the data.
    (T isa DataType && i < length(f.parameters) && custom_rule_rooted_type(f, i + 1) === T) || return :unknown
    return data_holds_derivative(T) ? i + 1 : :data
end

# Record each by-reference argument of the custom-rule `call` that receives `ptr`,
# `offset` bytes into `base`, as a read of the argument's bytes, and return true; or
# return false, and the slot escapes, unless every position receiving `ptr` is a
# `nocapture` `readonly` argument of known size. Of an argument split into its data and an
# array of its inline roots, both are such reads if the data can hold a derivative, and
# only the roots array is one otherwise (`custom_rule_partner`).
function custom_rule_reference_reads!(cf::ConstantFields, @nospecialize(base::LLVM.Value), call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value), offset::Int)::Bool
    callee = call.called_operand
    (custom_rule_callee(callee) && callee != ptr) || return false
    reads = Tuple{Int, Int}[]
    found = false
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        partner = custom_rule_partner(callee, i)
        partner === :unknown && return false
        attrs = call_argument_attributes(call, i)
        (any(is_nocapture_attr, attrs) && any(is_readonly, attrs)) || return false
        found = true
        partner === :data && continue
        len = nothing
        for attr in attrs
            if isa(attr, LLVM.StringAttribute) && attr.kind == "enzyme_pointee_size"
                len = tryparse(Int, attr.value)
            end
        end
        (len === nothing || len <= 0) && return false
        push!(reads, (i, len))
    end
    found || return false
    for (i, len) in reads
        push!(get!(cf.rule_reads, base, Tuple{LLVM.CallInst, Int, Int, Int}[]), (call, i, offset, len))
    end
    return true
end

# Whether the custom-rule `call` only borrows `val`: every argument position that receives it
# passes it in one operand, and the pointer does not outlive the call. `val` comes from a load
# of a constant field, which libEnzyme takes as constant, so the rule receives it as `Const`
# and reads no shadow of it. `nocapture` shows that the pointer is not kept. Without it, and
# with `reads_only`, the body of the function the rule stands for has to
# (`custom_rule_only_reads`): with bounds checks on, the function passes the array to the call
# that throws the error, and LLVM no longer marks the argument. With the attribute, what
# the function hands on of the data has to be only read (`custom_rule_result_safe`).
function custom_rule_pointer_arguments(cf::ConstantFields, call::LLVM.CallInst, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value}, reads_only::Bool)::Bool
    callee = call.called_operand
    (custom_rule_callee(callee) && callee != val) || return false
    found = false
    for (i, arg) in enumerate(call.arguments)
        arg == val || continue
        found = true
        custom_rule_single_operand(callee, i) || return false
        if reads_only
            custom_rule_only_reads(cf, callee, i, visited) || return false
        elseif !any(is_nocapture_attr, call_argument_attributes(call, i))
            custom_rule_only_reads(cf, callee, i, Set{LLVM.Value}()) || return false
        else
            custom_rule_result_safe(cf, call, callee, i) || return false
        end
    end
    return found
end

# Whether nothing is written through a pointer that `call` hands on from the data its
# argument `i` leads to. `callee`, the function of its custom rule, may leave such a pointer
# in its result (`hands_on_data`). The rule then gives the result a shadow of its own, or
# none, so what is written through it has no derivative where the data is read directly:
# such a result may only be read.
function custom_rule_result_safe(cf::ConstantFields, call::LLVM.CallInst, callee::LLVM.Function, i::Int)::Bool
    kept = get(cf.handed_on, (callee, i), nothing)
    if kept === nothing
        kept = hands_on_data(cf, callee, i, Set{Tuple{LLVM.Function, Int}}())
        cf.handed_on[(callee, i)] = kept
    end
    kept === :nowhere && return true
    return kept === :result && constant_field_uses_safe(cf, call, Set{LLVM.Value}(), true)
end

# The values the function `f` may return, and what the casts, phis and selects among them
# are computed from.
function returned_values(f::LLVM.Function)::Set{LLVM.Value}
    found = Set{LLVM.Value}()
    todo = LLVM.Value[]
    for bb in f.blocks
        term = bb.terminator
        isa(term, LLVM.RetInst) && append!(todo, term.operands)
    end
    while !isempty(todo)
        val = pop!(todo)
        val in found && continue
        push!(found, val)
        if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) || isa(val, LLVM.FreezeInst)
            push!(todo, val.operands[1])
        elseif isa(val, LLVM.PHIInst)
            for (v, _) in val.incoming
                push!(todo, v)
            end
        elseif isa(val, LLVM.SelectInst)
            push!(todo, val.operands[2], val.operands[3])
        end
    end
    return found
end

# Where the function `f` leaves a pointer it reads from the data its parameter `i` leads to:
# in its `:result`, as `reshape` does on Julia 1.11 and later when it builds a second array
# with the same elements, in a global or memory another parameter points to (`:elsewhere`), or
# `:nowhere`. The attributes of the parameter do not say so (`custom_rule_only_reads`). An error
# that `f` catches counts as `:elsewhere`, unless what `f` gets from it is only read.
# A function without a body, and a pointer stored in memory `f` reads from elsewhere, are not
# followed.
function hands_on_data(cf::ConstantFields, f::LLVM.Function, i::Int, seen::Set{Tuple{LLVM.Function, Int}})::Symbol
    (isempty(f.blocks) || (f, i) in seen) && return :nowhere
    push!(seen, (f, i))
    returned = returned_values(f)
    param = f.parameters[i]
    # Memory that holds the pointers themselves: what `param` points to, and every object or
    # stack slot such a pointer is stored in. A copy out of it copies them.
    holders = Set{LLVM.Value}((param,))
    found = Set{LLVM.Value}()
    todo = LLVM.Value[param]
    while !isempty(todo)
        val = pop!(todo)
        val in found && continue
        push!(found, val)
        val in returned && return :result
        caught_errors_only_read(cf, f, val, Set{LLVM.Value}()) || return :elsewhere
        for u in val.uses
            user = u.user
            (isa(user, LLVM.Instruction) && user.parent.parent == f) || continue
            in_unreachable(cf, user) && continue
            target = nothing
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) || isa(user, LLVM.FreezeInst) ||
                    isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) ||
                    isa(user, LLVM.InsertValueInst)
                push!(todo, user)
            elseif isa(user, LLVM.LoadInst) || isa(user, LLVM.ExtractValueInst)
                holds_pointer(user.value_type) && push!(todo, user)
            elseif isa(user, LLVM.StoreInst)
                user.operands[1] == val && (target = user.operands[2])
            elseif isa(user, LLVM.CallInst)
                nm = called_function_name(user)
                callee = user.called_operand
                if nm in DATA_ADDRESS_CALLS || nm == "julia.pointer_from_objref"
                    push!(todo, user)
                elseif startswith(nm, "llvm.memcpy.") || startswith(nm, "llvm.memmove.")
                    if user.operands[2] == val && first(constant_field_pointer(val)) in holders &&
                            !(cf.enzyme_ctx !== nothing && array_size_copy(user, cf.enzyme_ctx))
                        target = user.operands[1]
                    end
                elseif isa(callee, LLVM.Function) && callee != val
                    for (j, arg) in enumerate(user.arguments)
                        (arg == val && j <= length(callee.parameters)) || continue
                        kept = hands_on_data(cf, callee, j, seen)
                        kept === :elsewhere && return :elsewhere
                        kept === :result && push!(todo, user)
                    end
                end
            end
            target === nothing && continue
            holder, _ = constant_field_pointer(target)
            holder == param && continue
            isa(holder, LLVM.Instruction) || return :elsewhere
            push!(holders, holder)
            push!(todo, holder)
        end
    end
    return :nowhere
end

# Whether everything that the function `f`, part of the code of a custom rule, reads from the
# errors that it catches is only read, if such an error may lead to what `val` points to.
function caught_errors_only_read(cf::ConstantFields, f::LLVM.Function, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value})::Bool
    errors = get(cf.rule_errors, f, nothing)
    if errors === nothing
        errors = cf.rule_errors[f] = rule_errors(f, true)
    end
    for error in errors
        may_lead_to(error, val) || continue
        only_reads_error(cf, error.reads, visited, Set{LLVM.Function}()) || return false
    end
    return true
end

# The same for the calls `reads`, which read an error. A function that they call may write to the error itself.
function only_reads_error(
        cf::ConstantFields, reads::Vector{LLVM.CallInst}, visited::Set{LLVM.Value}, seen::Set{LLVM.Function},
    )::Bool
    for read in reads
        gives_number(read) && return false
        # No body says what it does.
        if may_read_error(read)
            may_change_in_rule(read, Int[], true) && return false
            continue
        end
        dead = unreachable_blocks(cf, read.parent.parent)
        for holder in error_holders(read)
            only_reported(holder, false, dead, Set{LLVM.Value}()) || constant_field_uses_safe(cf, holder, visited, true) || return false
        end
        callee = read.called_operand
        (isa(callee, LLVM.Function) && !isempty(callee.blocks) && !(callee in seen) && !returns_exceptions(callee)) || continue
        push!(seen, callee)
        inner = error_reads(callee, error_readers(callee.parent, true), true)
        only_reads_error(cf, inner, visited, seen) || return false
    end
    return true
end

# Whether the function `f`, which a custom rule stands for, only reads the data its
# parameter `i` leads to and hands no pointer to it on. The attributes of the parameter
# do not say so: `nocapture` and `readonly` are about the memory it points to, the header
# of an array, and `reshape` returns another array with the same elements under both.
# A rule that gets the array as `Const` keeps no derivative of what is written into its
# elements, there or through such a result.
function custom_rule_only_reads(cf::ConstantFields, f::LLVM.Function, i::Int, visited::Set{LLVM.Value})::Bool
    isempty(f.blocks) && return false
    return constant_field_uses_safe(cf, f.parameters[i], visited, true)
end

# Whether `f` only runs as part of a function with a custom rule. No derivative is made of
# its code then: the rule stands for all of it.
function runs_only_in_rules(cf::ConstantFields, f::LLVM.Function, seen::Set{LLVM.Function} = Set{LLVM.Function}())::Bool
    (custom_rule_callee(f) || f in seen) && return true
    constant_field_callee(cf, f) || return false
    push!(seen, f)
    for u in f.uses
        call = u.user::LLVM.CallInst
        in_unreachable(cf, call) && continue
        runs_only_in_rules(cf, call.parent.parent, seen) || return false
    end
    return true
end

# The type of the object `val`, an operand of a dynamic call, if it is known: that of an object
# the code names, what a dynamic call returns (`effect_free_dispatch`), or that of an argument.
function dispatched_type(cf::ConstantFields, @nospecialize(val::LLVM.Value))::Union{Nothing, Type}
    known, object = absint(val, cf.enzyme_ctx)
    known && return Core.Typeof(unbind(object))
    T = is_dispatch(val) ? effect_free_dispatch(cf, val) : abs_typeof(val, cf.enzyme_ctx)[2]
    return T !== nothing && isconcretetype(T) ? T : nothing
end

# The only method that a call with `signature` reaches in `world` and, until a method is defined, later. A type that is
# not concrete in `signature` stands for every type below it.
function reached_method(@nospecialize(signature::Type), world::UInt)::Union{Nothing, Core.MethodMatch}
    lo, hi = Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt))
    match = if Base.isdispatchtuple(signature)
        lookup_world(signature, world, nothing, lo, hi)
    else
        matches = Base._methods_by_ftype(signature, nothing, 1, world, false, lo, hi, Ptr{Int32}(C_NULL))
        isa(matches, Vector) && length(matches) == 1 ? matches[1] : nothing
    end
    # There may be another one by now.
    return isa(match, Core.MethodMatch) && match.fully_covers && hi[] == typemax(UInt) ? match : nothing
end

# The method that `call`, a dynamic call, reaches, and the signature it is found with, if the
# types of all that the call gets are known.
function dispatched_method(cf::ConstantFields, call::LLVM.CallInst)::Union{Nothing, Tuple{Core.MethodInstance, Type}}
    # `invokelatest` can reach a method that is newer than this code.
    runtime_callee_name(call) == "jl_apply_generic" || return nothing
    args = call.arguments
    known, F = absint(args[2], cf.enzyme_ctx)
    known || return nothing
    F = unbind(F)
    # Julia finds the code of these without a method.
    (isa(F, Core.Builtin) || isa(F, Core.OpaqueClosure)) && return nothing
    types = Any[Core.Typeof(F)]
    for i in 3:length(args)
        T = dispatched_type(cf, args[i])
        T === nothing && return nothing
        push!(types, T)
    end
    signature = Tuple{types...}
    # A type that is only known at run time can reach a method for that type, not the one for any.
    Base.isdispatchtuple(signature) || return nothing
    match = reached_method(signature, cf.enzyme_ctx.world)
    match === nothing && return nothing
    mi = ccall(
        :jl_specializations_get_linfo, Ref{Core.MethodInstance},
        (Any, Any, Any), match.method, match.spec_types, match.sparams
    )
    return mi, signature
end

# Whether a `T` is, or has in its fields, an address that Julia code can write through, such as
# those that `pointer` and `Base.dataids` return.
function holds_address(@nospecialize(T::Type))::Bool
    (T === UInt || T <: Ptr) && return true
    return isbitstype(T) && any(holds_address, fieldtypes(T))
end

# What the dynamic call `call` returns, if Julia inferred that the method it reaches changes
# nothing that existed before the call, and `nothing` otherwise. Such a method neither writes to
# what it gets nor keeps it, whatever else it gets or reads. It can still give it to the code
# around the call: in what it returns, which the caller follows, but not as an address, or in an
# error, such as a `BoundsError`, that this code catches. The derivative is compiled again once
# the call can reach another method, or once that method can change something.
function effect_free_dispatch(cf::ConstantFields, call::LLVM.CallInst)::Union{Nothing, Type}
    cf.enzyme_ctx === nothing && return nothing
    haskey(cf.dispatched, call) && return cf.dispatched[call]
    cf.dispatched[call] = nothing
    found = dispatched_method(cf, call)
    found === nothing && return nothing
    mi, signature = found
    world = cf.enzyme_ctx.world
    ci = inferred_code_instance(mi, world)
    if ci === nothing
        # Julia 1.12 would store an entry without effects for a method of a module that turned
        # inference off, and then take the method for one that changes nothing.
        ccall(:jl_get_module_infer, Cint, (Any,), (mi.def::Method).module) == 0 && return nothing
        Core.Compiler.return_type(signature, world)
        ci = inferred_code_instance(mi, world)
    end
    (ci !== nothing && code_instance_max_world(ci) == typemax(UInt) && !holds_address(ci.rettype)) || return nothing
    effects = Core.Compiler.decode_effects(ci.ipo_purity_bits)
    Core.Compiler.is_effect_free(effects) || return nothing
    f = call.parent.parent
    Core.Compiler.is_nothrow(effects) || !exception_may_be_caught(f, f.parent) || return nothing
    edges = cf.enzyme_ctx.edges
    add_method_set_edge!(edges, signature, world, Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt)))
    add_edge!(edges, mi)
    @static if VERSION >= v"1.12-"
        push!(edges, ci)
    end
    return cf.dispatched[call] = ci.rettype
end

# Whether `call`, a dynamic call in the function of a custom rule, leaves the constant data that
# it gets as it is (`effect_free_dispatch`). It can return the data, or an object that leads to
# it, so its result may only be read, too.
function rule_dispatch_only_reads(cf::ConstantFields, call::LLVM.CallInst, visited::Set{LLVM.Value})::Bool
    (is_dispatch(call) && runs_only_in_rules(cf, call.parent.parent)) || return false
    return effect_free_dispatch(cf, call) !== nothing && constant_field_uses_safe(cf, call, visited, true)
end

# Whether `st` stores the constant data `st.operands[1]` in the field `key` of a slot, from
# where it is only read, in the function of a custom rule. A broadcast passes its arrays to its
# loop in such a slot. As no derivative is made of that code, the slot can hold active data at
# other calls of the rule, or in other fields.
function rule_store_only_read(cf::ConstantFields, st::LLVM.StoreInst, key::ConstantField, visited::Set{LLVM.Value})::Bool
    loads = get(cf.field_loads, key, nothing)
    (loads !== nothing && runs_only_in_rules(cf, st.parent.parent)) || return false
    for ld in loads
        in_unreachable(cf, ld) || constant_field_uses_safe(cf, ld, visited, true) || return false
    end
    return true
end

# Whether `holds(cf, source, seen)` for everything the argument, phi or select `val` can be:
# what each call passes for the argument of an internal function (`constant_field_callee`), or
# each value merged. True for a `Const` argument, and `nothing` if `val` is none of these.
function all_sources(holds::F, cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Union{Nothing, Bool} where {F}
    if isa(val, LLVM.Argument)
        val in cf.const_args && return true
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(val))
        (f != cf.primalf && constant_field_callee(cf, f)) || return false
        push!(seen, val)
        idx = findfirst(==(val), collect(f.parameters))::Int
        for u in f.uses
            call = u.user::LLVM.CallInst
            in_unreachable(cf, call) && continue
            holds(cf, call.arguments[idx], seen) || return false
        end
        return true
    elseif isa(val, LLVM.PHIInst)
        push!(seen, val)
        for (v, _) in val.incoming
            holds(cf, v, seen) || return false
        end
        return true
    elseif isa(val, LLVM.SelectInst)
        push!(seen, val)
        return holds(cf, val.operands[2], seen) && holds(cf, val.operands[3], seen)
    end
    return nothing
end

# Whether `val` is constant data: a `Const` argument of the differentiated
# function, a value read from memory reached from one, a value loaded from a
# field still assumed constant, or a merge of such values. `seen` breaks cycles
# optimistically, as befits the greatest fixpoint `mark_constant_fields!` computes.
function constant_field_data(cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    # Freezing a defined value preserves it, including a by-value Const record.
    # Follow the record before extracting its constant pointer fields.
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) ||
            isa(val, LLVM.FreezeInst) || isa(val, LLVM.ExtractValueInst)
        val = val.operands[1]
    end
    if isa(val, LLVM.PointerNull) || isa(val, LLVM.UndefValue) || isa(val, LLVM.PoisonValue)
        return true
    end
    val in seen && return true
    sources = all_sources(constant_field_data, cf, val, seen)
    sources === nothing || return sources
    if isa(val, LLVM.CallInst)
        return val in cf.constant_copies || get(cf.copy_parts, val, nothing) in cf.constant_copies
    end
    isa(val, LLVM.LoadInst) || return false
    push!(seen, val)
    base, offset = constant_field_pointer(val.operands[1])
    if isa(base, LLVM.AllocaInst) && haskey(base.metadata, "enzyme_inactive")
        return true
    end
    if is_constant_field_base(cf, base)
        key = constant_field_key(cf, base, offset)
        if key === nothing
            constant_field_base_escaped(cf, base) || return false
        elseif !(key in cf.escaped_fields)
            return get(cf.constant, key, false)
        end
    end
    # Memory reached from constant data: a field of a `Const` struct argument, or an
    # element of a `Const` array, as `for row in rows` reads each row of a `Const`
    # `rows::Vector{Vector{Float64}}`.
    return constant_field_data(cf, constant_data_source(base), seen)
end

# Calls whose result is an address in the memory that their second operand points into. A derivative inside the
# differentiated function has the second one (`separate_data_distances!`).
const DATA_ADDRESS_CALLS = ("julia.gc_loaded", DATA_AT_DISTANCE)

# The pointer `val` is computed from, through casts, GEPs at any offset and
# `julia.gc_loaded`: an element of an array is read at an index known only at run
# time, and on Julia 1.11+ through `julia.gc_loaded` of the array's memory and data
# pointers. Data read through such a pointer comes from the memory it points into.
function constant_data_source(@nospecialize(val::LLVM.Value))::LLVM.Value
    while true
        if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) ||
                isa(val, LLVM.GetElementPtrInst) || isa(val, LLVM.FreezeInst)
            val = val.operands[1]
        elseif isa(val, LLVM.CallInst) && called_function_name(val) in DATA_ADDRESS_CALLS
            val = val.operands[2]
        else
            break
        end
    end
    return val
end

# The instructions of the block of `phi` that compute loads through it: casts,
# GEPs, loads of pointers and `julia.gc_loaded`, ending in loads of values that are
# not pointers, in block order. Load sinking turns `c ? base[j] : active[s]` into a
# load through a phi of the two data pointers, which `nodecayed_phis!` makes a phi
# of the two arrays: one active and one constant pointer, which has no shadow.
# Repeating the loads in each predecessor (no write may precede them) leaves a
# phi of loaded values instead, whose constant operand simply has no derivative.
# A predecessor that also branches elsewhere first gets a block of its own on the
# edge to this block (`split_constant_merges!`), so that the loads still run only
# on that edge. Under `--check-bounds=yes` the read of `base` can need no block of
# its own, and the block that picks it also branches to the bounds check of the
# read of `active`.
function constant_field_unsink_tree(cf::ConstantFields, phi::LLVM.PHIInst)
    merge_predecessors_branch(phi) || return nothing
    found = merge_load_tree(cf, phi)
    found === nothing && return nothing
    tree, leaves, dead = found
    isempty(dead) || return nothing
    bb = phi.parent
    for inst in tree
        inst.parent == bb || return nothing
    end
    ordered = unsink_order(bb, tree)
    ordered === nothing && return nothing
    return ordered, leaves
end

# Whether `inst` only computes an integer from integers, which cannot trap.
speculatable_offset(@nospecialize(inst::LLVM.Instruction))::Bool =
    isa(inst, LLVM.AddInst) || isa(inst, LLVM.SubInst) || isa(inst, LLVM.MulInst) ||
    isa(inst, LLVM.ShlInst) || isa(inst, LLVM.LShrInst) || isa(inst, LLVM.AShrInst) ||
    isa(inst, LLVM.AndInst) || isa(inst, LLVM.OrInst) || isa(inst, LLVM.XorInst) ||
    isa(inst, LLVM.SExtInst) || isa(inst, LLVM.ZExtInst) || isa(inst, LLVM.TruncInst)

# Whether each predecessor of the block of `phi` ends in a branch with one edge to it.
function merge_predecessors_branch(phi::LLVM.PHIInst)::Bool
    bb = phi.parent
    for (_, pred) in phi.incoming
        term = pred.terminator
        (isa(term, LLVM.BrInst) || isa(term, LLVM.SwitchInst)) || return false
        count(Base.Fix2(==, bb), term.successors) == 1 || return false
    end
    return true
end

# Everything computed from `merge`, wherever it sits, if that is casts, GEPs,
# `julia.gc_loaded` and loads, ending in at least one load of a value that is not a
# pointer: the instructions, those loads, and the blocks of those that a block that
# never returns, which is not differentiated, also uses, as the error of a bounds
# check uses the array.
function merge_load_tree(cf::ConstantFields, merge::LLVM.Instruction)
    tree = Set{LLVM.Instruction}()
    leaves = LLVM.LoadInst[]
    work = LLVM.Instruction[merge]
    dead = Set{LLVM.BasicBlock}()
    while !isempty(work)
        v = pop!(work)
        for u in v.uses
            user = u.user
            isa(user, LLVM.Instruction) || return nothing
            user in tree && continue
            if in_unreachable(cf, user)
                push!(dead, v.parent)
                continue
            end
            if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                    isa(user, LLVM.GetElementPtrInst) ||
                    (isa(user, LLVM.CallInst) && called_function_name(user) in DATA_ADDRESS_CALLS)
                push!(tree, user)
                push!(work, user)
            elseif isa(user, LLVM.LoadInst) && !Bool(LLVM.API.LLVMGetVolatile(user))
                push!(tree, user)
                if isa(user.value_type, LLVM.PointerType)
                    push!(work, user)
                else
                    push!(leaves, user)
                end
            else
                return nothing
            end
        end
    end
    isempty(leaves) && return nothing
    return tree, leaves, dead
end

# `tree`, instructions of `bb`, in block order, if they can run in the predecessors
# of `bb` instead: every other operand is available there, and nothing before them
# in `bb` may write. With `sel`, a select in `bb` that will become a branch, `bb` is
# what follows it.
function unsink_order(bb::LLVM.BasicBlock, loads, sel::Union{Nothing, LLVM.SelectInst} = nothing)
    insts = collect(bb.instructions)
    if sel !== nothing
        insts = insts[(findfirst(Base.Fix2(==, sel), insts)::Int + 1):end]
    end
    tree = Set{LLVM.Instruction}(loads)
    work = collect(tree)
    while !isempty(work)
        for op in (pop!(work)).operands
            op in tree && continue
            if isa(op, LLVM.Instruction) && !isa(op, LLVM.PHIInst) && op in insts
                # An offset computed in `bb` moves along.
                speculatable_offset(op) || return nothing
                push!(tree, op)
                push!(work, op)
            end
        end
    end
    ordered = LLVM.Instruction[]
    written = false
    for inst in insts
        isa(inst, LLVM.PHIInst) && continue
        if inst in tree
            written && return nothing
            push!(ordered, inst)
            length(ordered) == length(tree) && break
        elseif root_path_may_write(inst)
            written = true
        end
    end
    return ordered
end

function incoming_value(phi::LLVM.PHIInst, pred::LLVM.BasicBlock)
    for (v, b) in phi.incoming
        b == pred && return v
    end
    return nothing
end

function unsink_constant_field_phi!(cf::ConstantFields, phi::LLVM.PHIInst)::Bool
    found = constant_field_unsink_tree(cf, phi)
    found === nothing && return false
    ordered, leaves = found
    bb = phi.parent
    builder = LLVM.IRBuilder()
    position!(builder, LLVM.before(phi))
    merged = Dict{LLVM.LoadInst, LLVM.PHIInst}()
    for leaf in leaves
        merged[leaf] = phi!(builder, leaf.value_type, leaf.name)
    end
    for (_, pred) in phi.incoming
        position!(builder, LLVM.before(pred.terminator))
        copies = Dict{LLVM.Value, LLVM.Value}()
        for inst in ordered
            clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(inst))
            LLVM.API.LLVMInsertIntoBuilder(builder, clone)
            for (i, op) in enumerate(clone.operands)
                new = get(copies, op, nothing)
                if new === nothing && isa(op, LLVM.PHIInst) && op.parent == bb
                    new = incoming_value(op, pred)
                end
                new === nothing || LLVM.API.LLVMSetOperand(clone, i - 1, new)
            end
            copies[inst] = clone
        end
        for leaf in leaves
            push!((merged[leaf]).incoming, (copies[leaf], pred))
        end
    end
    for leaf in leaves
        # Memory metadata such as `!tbaa` is not allowed on a phi.
        haskey(leaf.metadata, "enzyme_type") &&
            ((merged[leaf]).metadata["enzyme_type"] = leaf.metadata["enzyme_type"])
        replace_uses!(leaf, merged[leaf])
    end
    for inst in reverse(ordered)
        isempty(inst.uses) && LLVM.erase!(inst)
    end
    isempty(phi.uses) && LLVM.erase!(phi)
    dispose(builder)
    return true
end

# Collect in `sources` the values of `visited` that `val`, a pointer, is read or computed
# from, going back through casts, GEPs, `julia.gc_loaded`, loads, phis and selects as far as
# possible. False if one of them leads elsewhere. `path` holds the phis being followed.
function merge_sources!(sources::Set{LLVM.Value}, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value}, path::Set{LLVM.Value})::Bool
    val = constant_data_source(val)
    if isa(val, LLVM.PointerNull) || isa(val, LLVM.UndefValue) || isa(val, LLVM.PoisonValue)
        return true
    end
    if isa(val, LLVM.PHIInst)
        val in path && return true
        push!(path, val)
        for (v, _) in val.incoming
            if !merge_sources!(sources, v, visited, path)
                delete!(path, val)
                return false
            end
        end
        return true
    elseif isa(val, LLVM.SelectInst)
        return merge_sources!(sources, val.operands[2], visited, path) &&
            merge_sources!(sources, val.operands[3], visited, path)
    end
    isa(val, LLVM.LoadInst) && merge_sources!(sources, val.operands[1], visited, path) && return true
    val in visited || return false
    push!(sources, val)
    return true
end

# Whether the phi or select `merge` only merges pointers read or computed from one value of
# `visited`, a set of pointers into constant data. All of them are then constant where that
# value is and active where it is active, as in a function that one call passes constant
# data and another active data: libEnzyme differentiates it once for each.
# `constant_field_merge` asks about every call at once.
function merges_one_source(merge::LLVM.Instruction, visited::Set{LLVM.Value})::Bool
    sources = Set{LLVM.Value}()
    return merge_sources!(sources, merge, visited, Set{LLVM.Value}()) && length(sources) == 1
end

# Collect the loads from and stores into the object `ptr` points into, and the calls that take
# a pointer into it, following casts and GEPs at constant offsets, each with the byte offset.
function collect_object_uses!(uses::Vector{Tuple{LLVM.Instruction, Int}}, @nospecialize(ptr::LLVM.Value), offset::Int)::Nothing
    for u in ptr.uses
        user = u.user
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            collect_object_uses!(uses, user, offset)
        elseif isa(user, LLVM.GetElementPtrInst)
            off = constant_gep_offset(user)
            off === nothing || collect_object_uses!(uses, user, offset + off)
        elseif isa(user, LLVM.LoadInst) || isa(user, LLVM.CallInst) ||
                (isa(user, LLVM.StoreInst) && user.operands[2] == ptr)
            push!(uses, (user, offset))
        end
    end
    return nothing
end

# The operands of `call` that point to what it copies elements or bytes from, if it is a
# `memcpy`, a `memmove` or a `jl_genericmemory_copyto`, which copies references.
function copy_source_operands(call::LLVM.CallInst)::UnitRange{Int}
    callee = call.called_operand
    isa(callee, LLVM.Function) || return 1:0
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        return 2:2
    end
    return public_runtime_name(callee.name) == "jl_genericmemory_copyto" ? (3:4) : (1:0)
end

# Whether `call` is a `memset` that fills memory with zeros from `ptr` on.
function clears_memory(call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    callee = call.called_operand
    isa(callee, LLVM.Function) || return false
    LLVM.API.LLVMGetIntrinsicID(callee) == LLVM.Intrinsic("llvm.memset").id || return false
    byte = call.arguments[2]
    return call.arguments[1] == ptr && isa(byte, LLVM.ConstantInt) && convert(Int, byte) == 0
end

# Whether `val` is loaded from `offset` bytes into the object `base`, or merges such loads.
function loaded_from(@nospecialize(val::LLVM.Value), @nospecialize(base::LLVM.Value), offset::Int)::Bool
    if isa(val, LLVM.PHIInst)
        for (v, _) in val.incoming
            (isa(v, LLVM.LoadInst) && loaded_from(v, base, offset)) || return false
        end
        return true
    end
    isa(val, LLVM.LoadInst) || return false
    from, off = constant_field_pointer(val.operands[1])
    return from == base && off == offset
end

# The copy that the `Array` header `new` becomes on Julia 1.11 and later: its memory is
# allocated here, and one call fills it from the start with elements of another array.
function open_coded_array_copy(new::LLVM.CallInst)::Union{Nothing, ArrayCopy}
    @static if VERSION < v"1.11-"
        return nothing
    else
        is_fresh_object(new) || return nothing
        refoff = Int(fieldoffset(Vector{Float64}, 1))
        memoff = refoff + Int(fieldoffset(MemoryRef{Float64}, 2))
        sizeoff = Int(fieldoffset(Vector{Float64}, 2))
        ptroff = Int(fieldoffset(Memory{Float64}, 2))
        header = Tuple{LLVM.Instruction, Int}[]
        collect_object_uses!(header, new, 0)
        memory = nothing
        for (inst, off) in header
            (isa(inst, LLVM.StoreInst) && off == memoff) || continue
            memory === nothing || return nothing
            memory = inst.operands[1]
        end
        (memory !== nothing && called_function_name(memory) in FRESH_STORAGE_ALLOCATORS) || return nothing
        writes = LLVM.Instruction[]
        filled = false
        for (inst, off) in header
            if isa(inst, LLVM.StoreInst)
                if off == refoff
                    loaded_from(inst.operands[1], memory, ptroff) || return nothing
                    filled = true
                elseif off != memoff && isa(inst.operands[1].value_type, LLVM.PointerType)
                    return nothing
                end
                push!(writes, inst)
            elseif isa(inst, LLVM.CallInst) && off >= sizeoff && copy_source_operands(inst) == 2:2 &&
                    constant_field_pointer(inst.arguments[1])[1] == new
                push!(writes, inst)
            end
        end
        filled || return nothing
        inner = Tuple{LLVM.Instruction, Int}[]
        collect_object_uses!(inner, memory, 0)
        source = nothing
        for (inst, off) in inner
            if isa(inst, LLVM.StoreInst)
                # Its length.
                off < ptroff && push!(writes, inst)
                continue
            end
            (isa(inst, LLVM.LoadInst) && off == ptroff) || continue
            for u in inst.uses
                call = u.user
                isa(call, LLVM.CallInst) || continue
                if clears_memory(call, inst)
                    # Memory for references starts out as null.
                    push!(writes, call)
                    continue
                end
                from = copy_source_operands(call)
                (!isempty(from) && call.arguments[first(from) - 1] == inst) || continue
                source === nothing || return nothing
                data = call.arguments[last(from)]
                isa(data, LLVM.LoadInst) || return nothing
                source, dataoff = constant_field_pointer(data.operands[1])
                dataoff == refoff || return nothing
                push!(writes, call)
            end
        end
        source === nothing && return nothing
        return ArrayCopy(source, memory, writes)
    end
end

# The copy of an array that `val` is, or `nothing`: a call of `jl_array_copy`, `copy` of an
# `Array` before Julia 1.11, or an `Array` made around a copy of the elements of another.
function array_copy(@nospecialize(val::LLVM.Value))::Union{Nothing, ArrayCopy}
    isa(val, LLVM.CallInst) || return nothing
    if public_runtime_name(called_function_name(val)) == "jl_array_copy"
        return ArrayCopy(val.arguments[1], nothing, LLVM.Instruction[])
    end
    return open_coded_array_copy(val)
end

# `reshape` of an `Array`, which `vec` calls too.
const ARRAY_RESHAPE_METHOD = which(reshape, Tuple{Matrix{Float64}, Tuple{Int}})

# The array whose elements `val` shares in another shape, or `nothing`. Before Julia 1.11 `vec`
# and `reshape` of an `Array` call `jl_reshape_array`; later the method, which Julia does not
# inline, makes the header itself. No copy of the elements, so `array_copy` leaves it out:
# `restore_unaliased_operands!` must not put `source` in its place.
function reshaped_array(@nospecialize(val::LLVM.Value))::Union{Nothing, ArrayCopy}
    isa(val, LLVM.CallInst) || return nothing
    if public_runtime_name(called_function_name(val)) == "jl_reshape_array"
        return ArrayCopy(val.arguments[2], nothing, LLVM.Instruction[])
    end
    @static if VERSION >= v"1.11-"
        callee = val.called_operand
        (isa(callee, LLVM.Function) && is_tracked_pointer(val.value_type)) || return nothing
        mi, _ = enzyme_custom_extract_mi(callee, false)
        (isa(mi, Core.MethodInstance) && mi.def === ARRAY_RESHAPE_METHOD) || return nothing
        # The array, and the shape by reference.
        (length(val.arguments) == 2 && is_tracked_pointer(val.arguments[1].value_type)) || return nothing
        return ArrayCopy(val.arguments[1], nothing, LLVM.Instruction[])
    end
    return nothing
end

# The array that `val` is a copy of (`array_copy`), or `nothing`.
function copied_array(@nospecialize(val::LLVM.Value))::Union{Nothing, LLVM.Value}
    copy = array_copy(val)
    return copy === nothing ? nothing : copy.source
end

# Whether `user` fills a copy that is still assumed to hold only constant data, through `val`.
function fills_constant_copy(cf::ConstantFields, user::LLVM.Instruction, @nospecialize(val::LLVM.Value))::Bool
    copy = get(cf.copy_parts, user, nothing)
    (copy !== nothing && copy in cf.constant_copies) || return false
    isa(user, LLVM.CallInst) || return true
    for i in copy_source_operands(user)
        user.arguments[i] == val && return false
    end
    return true
end

# Whether the copy `copy` holds only constant data: the array is constant data, and beside
# what fills the copy (`fills_constant_copy`) nothing writes to it or its memory.
function constant_copy_holds(cf::ConstantFields, @nospecialize(copy::LLVM.Value))::Bool
    made = cf.copies[copy]
    constant_field_derived(cf, made.source) || return false
    constant_field_uses_safe(cf, copy, Set{LLVM.Value}(), true) || return false
    memory = made.memory
    return memory === nothing || constant_field_uses_safe(cf, memory, Set{LLVM.Value}(), true)
end

# If an internal helper returns just the new header on every path, the reads of
# each call's result are reads of that header. Do not follow a choice between
# this array and another one, or the result of a function with a rule of its own.
function record_returned_reshape!(cf::ConstantFields, fn::LLVM.Function)::Nothing
    result = nothing
    for bb in fn.blocks
        ret = bb.terminator
        isa(ret, LLVM.RetInst) || continue
        length(ret.operands) == 1 || return nothing
        value = ret.operands[1]
        (isa(value, LLVM.CallInst) && (result === nothing || result == value)) || return nothing
        result = value
    end
    (result !== nothing && haskey(cf.copies, result) && reshaped_array(result) !== nothing) || return nothing
    constant_field_callee(cf, fn) || return nothing
    callers = LLVM.CallInst[]
    for u in fn.uses
        caller = u.user::LLVM.CallInst
        in_unreachable(cf, caller) || push!(callers, caller)
    end
    isempty(callers) || (cf.reshape_results[result] = callers)
    return nothing
end

function reshape_callers_only_read(cf::ConstantFields, call::LLVM.CallInst, visited::Set{LLVM.Value})::Bool
    call in cf.constant_copies || return false
    callers = get(cf.reshape_results, call, nothing)
    callers === nothing && return false
    for caller in callers
        constant_field_uses_safe(cf, caller, visited, true) || return false
    end
    return true
end

# Give CacheAnalysis::isConstantOrigin the path back from a read-only header
# to its data. It still has to check the actual argument at that call. Include
# the arity so a change of signature invalidates the argument number.
function tag_reshape_source!(call::LLVM.CallInst, index::Int, offset::Union{Nothing, Int} = nothing)::Nothing
    fields = LLVM.Metadata[MDString(string(index)), MDString(string(length(call.arguments)))]
    offset === nothing || push!(fields, MDString(string(offset)))
    call.metadata[RESHAPE_SOURCE] = MDNode(fields)
    return nothing
end

# A helper can take the array itself or load it from a tuple. For the latter
# the caller may pass a stack slot, so identify the exact pointer it reads.
function tag_returned_reshape_source!(callers::Vector{LLVM.CallInst}, @nospecialize(source::LLVM.Value))::Nothing
    arg = uncast_pointer(source)
    offset = nothing
    if isa(arg, LLVM.LoadInst)
        Bool(LLVM.API.LLVMGetVolatile(arg)) && return nothing
        LLVM.API.LLVMGetOrdering(arg) in (LLVM.API.LLVMAtomicOrderingNotAtomic, LLVM.API.LLVMAtomicOrderingUnordered) || return nothing
        arg, offset = constant_field_pointer(arg.operands[1])
        offset < 0 && return nothing
    end
    isa(arg, LLVM.Argument) || return nothing
    fn = LLVM.Function(LLVM.API.LLVMGetParamParent(arg))
    index = findfirst(==(arg), collect(fn.parameters))::Int
    for caller in callers
        tag_reshape_source!(caller, index, offset)
    end
    return nothing
end

# Whether the call `call` only reads `val` to copy it or give it another shape: the result is
# still assumed to hold only constant data, or it is a copy whose elements hold no references,
# so that no use of the copy reaches memory of `val`.
function copies_constant_array(cf::ConstantFields, call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    haskey(cf.copies, call) || return get(cf.copy_parts, call, nothing) in cf.constant_copies
    call in cf.constant_copies && return true
    return cf.enzyme_ctx !== nothing && is_pointerfree_runtime_copy(call, val, cf.enzyme_ctx)
end

# Whether the phi or select `merge` merges a copy of an array that is still assumed to hold
# only constant data.
function merges_constant_copy(cf::ConstantFields, merge::LLVM.Instruction)::Bool
    for v in merge.operands
        constant_data_source(v) in cf.constant_copies && return true
    end
    return false
end

# `val` without its casts.
function uncast_pointer(@nospecialize(val::LLVM.Value))::LLVM.Value
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    return val
end

# Whether the pointers `a` and `b` are equal wherever control passes from `pred` to `succ`: a
# comparison of the two decides that branch, or one that leads only there.
function equal_on_edge(@nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value), pred::LLVM.BasicBlock, succ::LLVM.BasicBlock)::Bool
    for _ in 1:MERGE_TAIL_MAX_DEPTH
        term = pred.terminator
        succs = term.successors
        if isa(term, LLVM.BrInst) && length(succs) == 2 && succs[1] != succs[2]
            cmp = term.condition
            if isa(cmp, LLVM.ICmpInst) && cmp.predicate in (LLVM.API.LLVMIntEQ, LLVM.API.LLVMIntNE)
                p, q = uncast_pointer(cmp.operands[1]), uncast_pointer(cmp.operands[2])
                taken = cmp.predicate == LLVM.API.LLVMIntEQ ? succs[1] : succs[2]
                taken == succ && ((p == a && q == b) || (p == b && q == a)) && return true
            end
        end
        preds = LLVM.predecessors(pred)
        length(preds) == 1 || return false
        pred, succ = only(preds), pred
    end
    return false
end

# How many values the search for the merges of one operand visits. Base's `unalias` makes a
# few per use of the operand, and a long chain of phis must not be walked from each of them.
const UNALIASED_MERGE_LIMIT = 64

# The array that the phis and copies `val` leads to make a copy of, or `nothing`.
function unaliased_source(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Union{Nothing, LLVM.Value}
    (val in seen || length(seen) >= UNALIASED_MERGE_LIMIT) && return nothing
    push!(seen, val)
    src = copied_array(val)
    src === nothing || return something(unaliased_source(src, seen), src)
    isa(val, LLVM.PHIInst) || return nothing
    for (v, _) in val.incoming
        src = unaliased_source(v, seen)
        src === nothing || return src
    end
    return nothing
end

# Whether `val` is the array `src`, a copy of it, or a phi that merges only these and pointers
# that are equal to `src` where they come from.
function reads_unaliased(@nospecialize(val::LLVM.Value), @nospecialize(src::LLVM.Value), seen::Set{LLVM.Value})::Bool
    (val == src || val in seen) && return true
    length(seen) >= UNALIASED_MERGE_LIMIT && return false
    push!(seen, val)
    from = copied_array(val)
    from === nothing || return reads_unaliased(from, src, seen)
    isa(val, LLVM.PHIInst) || return false
    for (v, pred) in val.incoming
        reads_unaliased(v, src, seen) || equal_on_edge(v, src, pred, val.parent) || return false
    end
    return true
end

# The array `src` that the phi `phi` reads as Base's `dest === src ? src : unalias(dest, src)`
# does (`reads_unaliased`), with the positions at which LLVM put `dest` in its place, or
# `nothing`. One merge can lead to another: an expression that reads `src` twice compares it
# with `dest` once.
function unaliased_operand(phi::LLVM.PHIInst)::Union{Nothing, Tuple{LLVM.Value, Vector{Int}}}
    src = unaliased_source(phi, Set{LLVM.Value}())
    (src === nothing || src.value_type != phi.value_type) && return nothing
    replaced = Int[]
    for (i, (v, pred)) in enumerate(phi.incoming)
        reads_unaliased(v, src, Set{LLVM.Value}((phi,))) && continue
        equal_on_edge(v, src, pred, phi.parent) || return nothing
        push!(replaced, i)
    end
    return src, replaced
end

# Whether the pointer `val` can come from constant data: a `Const` argument or a global, through
# merges, loads, the parameters and results of functions, and what is stored in a slot. Unlike
# `constant_field_derived`, one source or one caller that gives constant data is enough.
function can_be_constant(cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())::Bool
    val = constant_data_source(val)
    while isa(val, LLVM.ExtractValueInst) || called_function_name(val) == "julia.pointer_from_objref"
        val = constant_data_source(val.operands[1])
    end
    (val in seen || isa(val, LLVM.PointerNull) || isa(val, LLVM.UndefValue) || isa(val, LLVM.PoisonValue)) && return false
    isa(val, LLVM.Constant) && return holds_pointer(val.value_type)
    # Past the limit, assume that it can.
    (length(seen) >= UNALIASED_MERGE_LIMIT || constant_field_derived(cf, val)) && return true
    push!(seen, val)
    # The copy of an array that is not constant.
    copied_array(val) === nothing || return false
    if isa(val, LLVM.PHIInst)
        for (v, _) in val.incoming
            can_be_constant(cf, v, seen) && return true
        end
    elseif isa(val, LLVM.SelectInst)
        return can_be_constant(cf, val.operands[2], seen) || can_be_constant(cf, val.operands[3], seen)
    elseif isa(val, LLVM.InsertValueInst)
        return can_be_constant(cf, val.operands[1], seen) || can_be_constant(cf, val.operands[2], seen)
    elseif isa(val, LLVM.Argument)
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(val))
        f == cf.primalf && return false
        # Code this proof does not see can pass anything.
        constant_field_callee(cf, f) || return true
        idx = findfirst(==(val), collect(f.parameters))::Int
        for u in f.uses
            can_be_constant(cf, (u.user::LLVM.CallInst).arguments[idx], seen) && return true
        end
    elseif isa(val, LLVM.LoadInst)
        return loads_constant(cf, val, seen)
    elseif isa(val, LLVM.CallInst)
        nm = called_function_name(val)
        (nm in FRESH_STORAGE_ALLOCATORS || nm in GC_OBJECT_ALLOCATORS) && return false
        nm in ARRAY_RESHAPES && return can_be_constant(cf, val.operands[2], seen)
        return true
    end
    return false
end

# `can_be_constant` for what `ld` loads: from a slot whose stores the proof has recorded, any
# value stored there; from other memory, what that memory comes from.
function loads_constant(cf::ConstantFields, ld::LLVM.LoadInst, seen::Set{LLVM.Value})::Bool
    base, offset = constant_field_pointer(ld.operands[1])
    is_constant_field_base(cf, base) || return can_be_constant(cf, base, seen)
    constant_field_base_escaped(cf, base) && return true
    key = constant_field_key(cf, base, offset)
    (key === nothing || key in cf.escaped_fields) && return true
    for (other, stores) in cf.stores, (st, off) in stores
        constant_field_key(cf, other, off) == key || continue
        can_be_constant(cf, st.operands[1], seen) && return true
    end
    return false
end

# Make every phi that reads an array as Base's `unalias` does (`unaliased_operand`) merge only
# that array and its copy. The array replaces an equal pointer, so no value changes, only which
# argument it is taken from. `cf` is a new one for `mod`, which this fills where there is such a phi.
#
# `x === W ? x : copy(W)` compiles to the same code, and there the program means `x`. Where one array
# is passed as both `Const` and `Duplicated`, taking that side from the constant one loses its
# derivative. So where the array can be constant and the pointer in its place is not known to be,
# only a derivative that relies on the check `autodiff` makes before each call takes the array, as in
# `restore_equal_pointers!`, and not an array read from a global, which that check does not compare.
# In any other, the merge stays, and the constant array gets a zero-filled copy on every call.
function restore_unaliased_operands!(mod::LLVM.Module, cf::ConstantFields)::Nothing
    disjoint = haskey(LLVM.flags(mod), "enzyme_const_args_disjoint")
    found = Tuple{LLVM.PHIInst, LLVM.Value, Vector{Int}}[]
    for f in mod.functions, bb in f.blocks
        for phi in bb.instructions
            isa(phi, LLVM.PHIInst) || break
            isa(phi.value_type, LLVM.PointerType) || continue
            operand = unaliased_operand(phi)
            (operand === nothing || isempty(operand[2])) && continue
            push!(found, (phi, operand...))
        end
    end
    isempty(found) && return nothing
    record_constant_fields!(mod, cf, cf.enzyme_ctx)
    settle_stored_data!(cf, copy(cf.constant), copy(cf.constant_copies))
    for (phi, src, replaced) in found
        source = can_be_constant(cf, src)
        for i in replaced
            if source && !constant_field_derived(cf, phi.operands[i])
                # Whether it does depends on what the caller holds constant.
                withdraw_shared_callers!(LLVM.parent(phi.parent), "its code depends on which data of its caller is constant")
                (disjoint && !read_from_global(cf, src, Set{LLVM.Value}())) || continue
                record_const_origin_reliance!(mod)
            end
            LLVM.API.LLVMSetOperand(phi, i - 1, src)
        end
    end
    return nothing
end

# Whether `a` and `b` are one pointer: the same value, or two phis of a block that merge the same
# pointers, casts aside. Enzyme makes such a second phi where the first merges derived pointers.
function same_pointer(@nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value))::Bool
    a == b && return true
    (isa(a, LLVM.PHIInst) && isa(b, LLVM.PHIInst) && a.parent == b.parent && a.value_type == b.value_type) || return false
    others = collect(b.incoming)
    for (v, pred) in a.incoming
        same = false
        for (w, from) in others
            from == pred || continue
            same = uncast_pointer(v) == uncast_pointer(w)
            break
        end
        same || return false
    end
    return true
end

# Pairs of pointers, without their casts, that are equal.
const EqualPointers = Vector{Tuple{LLVM.Value, LLVM.Value}}

# Add to `equal` the pointers a comparison shows to be equal where the condition `cond` is
# `holds`. A constant is left out: it is not another way to reach an array.
function add_equal_pointers!(equal::EqualPointers, @nospecialize(cond::LLVM.Value), holds::Bool, depth::Int = 0)::Nothing
    depth < MERGE_TAIL_MAX_DEPTH || return nothing
    if isa(cond, LLVM.ICmpInst)
        cond.predicate == (holds ? LLVM.API.LLVMIntEQ : LLVM.API.LLVMIntNE) || return nothing
        a, b = uncast_pointer(cond.operands[1]), uncast_pointer(cond.operands[2])
        (isa(a, LLVM.Constant) || isa(b, LLVM.Constant)) && return nothing
        isa(a.value_type, LLVM.PointerType) && a.value_type == b.value_type && a != b && push!(equal, (a, b))
    elseif isa(cond, holds ? LLVM.AndInst : LLVM.OrInst)
        for c in cond.operands
            add_equal_pointers!(equal, c, holds, depth + 1)
        end
    elseif isa(cond, LLVM.SelectInst)
        # `c && d` as `select c, d, false` and `c || d` as `select c, true, d`.
        c, yes, no = cond.operands
        decided = holds ? no : yes
        (isa(decided, LLVM.ConstantInt) && convert(Bool, decided) != holds) || return nothing
        add_equal_pointers!(equal, c, holds, depth + 1)
        add_equal_pointers!(equal, holds ? yes : no, holds, depth + 1)
    end
    return nothing
end

# The pointers that are equal wherever control passes from `pred` to `succ`: a comparison of
# the two decides that branch, or one that leads only there.
function equal_pointers_on_edge(pred::LLVM.BasicBlock, succ::LLVM.BasicBlock)::EqualPointers
    equal = EqualPointers()
    for _ in 1:MERGE_TAIL_MAX_DEPTH
        term = pred.terminator
        succs = term.successors
        if isa(term, LLVM.BrInst) && length(succs) == 2 && succs[1] != succs[2]
            add_equal_pointers!(equal, term.condition, succs[1] == succ)
        end
        preds = LLVM.predecessors(pred)
        length(preds) == 1 || break
        pred, succ = only(preds), pred
    end
    return equal
end

# The pointers that are equal wherever `bb` runs.
function equal_in_block(bb::LLVM.BasicBlock)::EqualPointers
    preds = LLVM.predecessors(bb)
    return length(preds) == 1 ? equal_pointers_on_edge(only(preds), bb) : EqualPointers()
end

equal_pointers(equal::EqualPointers, @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value))::Bool =
    (a, b) in equal || (b, a) in equal

# How many values a search through the phis that lead to one merge visits. Base's `unalias`
# makes a few per use of an operand, and a long chain of phis must not be walked from each.
const EQUAL_MERGE_LIMIT = 64

# The operands of `inst` that are the pointers it computes its own from, as the address of an
# object, a field of it, or what is loaded there. None for any other instruction.
function address_operands(@nospecialize(inst::LLVM.Value))::UnitRange{Int}
    isa(inst, LLVM.GetElementPtrInst) && return 1:1
    if isa(inst, LLVM.LoadInst)
        # One that is volatile or atomic must not be repeated.
        plain = !Bool(LLVM.API.LLVMGetVolatile(inst)) && LLVM.API.LLVMGetOrdering(inst) == LLVM.API.LLVMAtomicOrderingNotAtomic
        return plain ? (1:1) : (1:0)
    end
    isa(inst, LLVM.CallInst) || return 1:0
    name = called_function_name(inst)
    name == "julia.pointer_from_objref" && return 1:1
    # The first operand is the distance, a number.
    name == DATA_AT_DISTANCE && return 2:2
    return name == "julia.gc_loaded" ? (1:2) : (1:0)
end

# Whether one pointer is computed from an array as another is from a second array: it is not, it is
# as far as can be told from phis the search is already at, or it is.
@enum PointerMatch NoMatch OpenMatch FullMatch

# A search through phis (`computed_alike`): the phis it has been to, each with the pointer it was
# compared with and the array, and those that also merge another pointer.
struct PointerSearch
    visited::Vector{Tuple{LLVM.Value, LLVM.Value, LLVM.Value}}
    failed::Set{Tuple{LLVM.Value, LLVM.Value, LLVM.Value}}
end
PointerSearch() = PointerSearch(Tuple{LLVM.Value, LLVM.Value, LLVM.Value}[], Set{Tuple{LLVM.Value, LLVM.Value, LLVM.Value}}())

# Whether the pointer `w` is computed from `b` as `v` is from `a`, casts aside. Where `v` is `a`
# itself, `w` can also be a copy of `b` (`array_copy`), and `w` or what it is computed from can be
# a phi that merges only such pointers and ones equal to them where they come from.
function computed_alike(
        @nospecialize(v::LLVM.Value), @nospecialize(a::LLVM.Value),
        @nospecialize(w::LLVM.Value), @nospecialize(b::LLVM.Value), search::PointerSearch
    )::PointerMatch
    v, w = uncast_pointer(v), uncast_pointer(w)
    if isa(w, LLVM.PHIInst) && !same_pointer(w, b)
        (v, w, b) in search.visited && return OpenMatch
        (v, w, b) in search.failed && return NoMatch
        before = length(search.visited)
        before + length(search.failed) < EQUAL_MERGE_LIMIT || return NoMatch
        push!(search.visited, (v, w, b))
        match = sides_computed_alike(v, a, w, b, search)
        if match == NoMatch
            # What was found on the way can rest on this phi.
            resize!(search.visited, before)
            push!(search.failed, (v, w, b))
        end
        return match
    end
    if same_pointer(v, a)
        same_pointer(w, b) && return FullMatch
        from = copied_array(w)
        return from === nothing ? NoMatch : computed_alike(v, a, from, b, search)
    end
    ops = address_operands(v)
    (!isempty(ops) && typeof(v) == typeof(w) && address_operands(w) == ops && v.value_type == w.value_type) || return NoMatch
    isa(v, LLVM.GetElementPtrInst) && v.source_element_type != w.source_element_type && return NoMatch
    x, y = v.operands, w.operands
    length(x) == length(y) || return NoMatch
    all_match = OpenMatch
    for i in eachindex(x)
        if i in ops
            match = computed_alike(x[i], a, y[i], b, search)
            match == NoMatch && return NoMatch
            all_match = max(all_match, match)
        elseif x[i] != y[i]
            return NoMatch
        end
    end
    return all_match
end

# Whether every pointer the phi `phi` merges is computed from `b` as `v` is from `a`, or from a
# pointer that is equal to `b` where it comes from. It is a `FullMatch` if one is from `b` itself:
# a phi that only leads back to itself says nothing about `b`. The sides that come from `skip` are
# left out, and so is `phi` itself.
function sides_computed_alike(
        @nospecialize(v::LLVM.Value), @nospecialize(a::LLVM.Value), phi::LLVM.PHIInst,
        @nospecialize(b::LLVM.Value), search::PointerSearch, skip::Union{Nothing, LLVM.BasicBlock} = nothing
    )::PointerMatch
    all_match = OpenMatch
    for (w, pred) in phi.incoming
        (pred == skip || w == phi) && continue
        match = computed_alike(v, a, w, b, search)
        if match == NoMatch
            same = false
            for (p, q) in equal_pointers_on_edge(pred, phi.parent)
                c = same_pointer(p, b) ? q : same_pointer(q, b) ? p : nothing
                c === nothing && continue
                same = computed_alike(v, a, w, c, search) != NoMatch
                same && break
            end
            same || return NoMatch
        else
            all_match = max(all_match, match)
        end
    end
    return all_match
end

# Whether `v` is computed from `a` in a way that `recompute_pointer!` can repeat: every load on
# the way runs only where `a` is known to equal `b`, so that it can as well load through `b`.
function recomputable(
        @nospecialize(v::LLVM.Value), @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value), depth::Int = 0
    )::Bool
    v = uncast_pointer(v)
    same_pointer(v, a) && return true
    depth < MERGE_TAIL_MAX_DEPTH || return false
    isa(v, LLVM.LoadInst) && !equal_pointers(equal_in_block(v.parent), a, b) && return false
    ops = address_operands(v)
    isempty(ops) && return false
    for i in ops
        recomputable(v.operands[i], a, b, depth + 1) || return false
    end
    return true
end

# Repeat the instructions that compute `v` from `a` with `b` in its place (`recomputable`): a load
# and what it needs right before that load, since memory can change after it, the rest before `at`.
# `made` gets the new instructions.
function recompute_pointer!(
        builder::LLVM.IRBuilder, made::Vector{LLVM.Instruction}, @nospecialize(v::LLVM.Value), @nospecialize(a::LLVM.Value),
        @nospecialize(b::LLVM.Value), at::LLVM.Instruction
    )::LLVM.Value
    same_pointer(v, a) && return b
    isa(v, LLVM.LoadInst) && (at = v)
    clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(v))
    for i in (isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst) ? (1:1) : address_operands(v))
        LLVM.API.LLVMSetOperand(clone, i - 1, recompute_pointer!(builder, made, v.operands[i], a, b, at))
    end
    position!(builder, LLVM.before(at))
    LLVM.API.LLVMInsertIntoBuilder(builder, clone)
    push!(made, clone)
    return clone
end

# A side of the phi or select `merge`, its operands at `positions`, that `restore_equal_pointers!`
# took from another pointer than `before`. `constant`: the constant pointer it took the place of
# active data with, if it did.
struct EqualSide
    merge::LLVM.Instruction
    positions::Vector{Int}
    before::LLVM.Value
    constant::Union{Nothing, LLVM.Value}
end

# The sides taken so far with the instructions made for them, operands before their users, and the
# sides that must not be taken from constant data.
struct EqualSides
    cf::ConstantFields
    taken::Vector{EqualSide}
    made::Vector{LLVM.Instruction}
    refused::Set{Tuple{LLVM.Value, Int}}
end

# Compute the operands of `merge` at `positions`, which it computes as `v` from `a`, from `b`
# instead, where the two are equal, with new instructions before `at`. Returns whether it did.
#
# Only where one of the two is constant data: if both are, the side is constant data either way. And
# not where the other one can be read from a global (`read_from_global`): that can be the constant
# array itself, and `autodiff` compares only its arguments.
function take_equal_pointer!(
        builder::LLVM.IRBuilder, sides::EqualSides, merge::LLVM.Instruction, positions::Vector{Int},
        @nospecialize(v::LLVM.Value), @nospecialize(a::LLVM.Value), @nospecialize(b::LLVM.Value),
        at::LLVM.Instruction
    )::Bool
    constant = constant_field_derived(sides.cf, b) ? b : nothing
    constant_field_derived(sides.cf, a) == (constant === nothing) || return false
    constant !== nothing && (merge, first(positions)) in sides.refused && return false
    read_from_global(sides.cf, constant === nothing ? b : a, Set{LLVM.Value}()) && return false
    push!(sides.taken, EqualSide(merge, positions, v, constant))
    set_operands!(merge, positions, recompute_pointer!(builder, sides.made, v, a, b, at))
    return true
end

# Whether the pointer `val` can come from a global or a literal object, or be read from one: through
# merges, the parameters and results of functions, and records. Not through memory it was stored in,
# where destinations often pass. A call without a body can return any object, unless it makes one.
# An array in another shape (`reshaped_array`) has the elements of its source, so it comes from
# where the source does. `cf.copies` lists it too, beside the copies that have elements of their own.
function read_from_global(cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    while true
        val = constant_data_source(val)
        reshaped = reshaped_array(val)
        if reshaped !== nothing
            val = reshaped.source
        elseif isa(val, LLVM.LoadInst) || isa(val, LLVM.ExtractValueInst) ||
                called_function_name(val) == "julia.pointer_from_objref"
            val = val.operands[1]
        else
            break
        end
    end
    (val in seen || isa(val, LLVM.PointerNull) || isa(val, LLVM.UndefValue) || isa(val, LLVM.PoisonValue)) && return false
    isa(val, LLVM.Constant) && return holds_pointer(val.value_type)
    push!(seen, val)
    if isa(val, LLVM.PHIInst)
        for (v, _) in val.incoming
            read_from_global(cf, v, seen) && return true
        end
    elseif isa(val, LLVM.SelectInst)
        return read_from_global(cf, val.operands[2], seen) || read_from_global(cf, val.operands[3], seen)
    elseif isa(val, LLVM.InsertValueInst)
        return read_from_global(cf, val.operands[1], seen) || read_from_global(cf, val.operands[2], seen)
    elseif isa(val, LLVM.Argument)
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(val))
        (f != cf.primalf && constant_field_callee(cf, f)) || return false
        idx = findfirst(==(val), collect(f.parameters))::Int
        for u in f.uses
            read_from_global(cf, (u.user::LLVM.CallInst).arguments[idx], seen) && return true
        end
    elseif isa(val, LLVM.CallInst)
        nm = called_function_name(val)
        (nm in FRESH_STORAGE_ALLOCATORS || nm in GC_OBJECT_ALLOCATORS || haskey(cf.copies, val)) && return false
        f = val.called_operand
        (isa(f, LLVM.Function) && !isempty(f.blocks)) || return true
        if !constant_field_callee(cf, f)
            # The function can return a parameter, which leads no further there.
            for arg in val.arguments
                holds_pointer(arg.value_type) && read_from_global(cf, arg, seen) && return true
            end
        end
        for bb in f.blocks
            ret = bb.terminator
            isa(ret, LLVM.RetInst) && !isempty(ret.operands) &&
                read_from_global(cf, ret.operands[1], seen) && return true
        end
    end
    return false
end

function set_operands!(inst::LLVM.Instruction, positions::Vector{Int}, @nospecialize(val::LLVM.Value))::Nothing
    for i in positions
        LLVM.API.LLVMSetOperand(inst, i - 1, val)
    end
    return nothing
end

# Take the side of `phi` that comes from `pred` from the pointer its other sides are computed
# from, if `pred` is only left for `phi` where the two are equal. Returns whether it did.
function restore_equal_side!(
        builder::LLVM.IRBuilder, sides::EqualSides, phi::LLVM.PHIInst,
        @nospecialize(v::LLVM.Value), pred::LLVM.BasicBlock
    )::Bool
    for pair in equal_pointers_on_edge(pred, phi.parent), (a, b) in (pair, reverse(pair))
        recomputable(v, a, b) || continue
        search = PointerSearch()
        push!(search.visited, (uncast_pointer(v), phi, b))
        sides_computed_alike(v, a, phi, b, search, pred) == FullMatch || continue
        # A switch can lead from `pred` to `phi` more than once.
        positions = Int[]
        for (i, (_, from)) in enumerate(phi.incoming)
            from == pred && push!(positions, i)
        end
        take_equal_pointer!(builder, sides, phi, positions, v, a, b, pred.terminator) && return true
    end
    return false
end

# The same for the side of the select `sel` that it picks where its condition is `holds`.
function restore_equal_side!(builder::LLVM.IRBuilder, sides::EqualSides, sel::LLVM.SelectInst, holds::Bool)::Bool
    i, j = holds ? (2, 3) : (3, 2)
    v, w = sel.operands[i], sel.operands[j]
    for pair in equal_where(sel, holds), (a, b) in (pair, reverse(pair))
        (recomputable(v, a, b) && computed_alike(v, a, w, b, PointerSearch()) == FullMatch) || continue
        take_equal_pointer!(builder, sides, sel, Int[i], v, a, b, sel) && return true
    end
    return false
end

# The pointers that are equal where the condition of the select `sel` is `holds`.
function equal_where(sel::LLVM.SelectInst, holds::Bool)::EqualPointers
    equal = EqualPointers()
    add_equal_pointers!(equal, sel.operands[1], holds)
    return equal
end

# Whether the instruction `merge` merges pointers, with a side it takes only where a comparison has
# shown two pointers to be equal.
function merges_equal_pointers(merge::LLVM.Instruction)::Bool
    if isa(merge, LLVM.PHIInst)
        isa(merge.value_type, LLVM.PointerType) || return false
        for (_, pred) in merge.incoming
            isempty(equal_pointers_on_edge(pred, merge.parent)) || return true
        end
        return false
    end
    (isa(merge, LLVM.SelectInst) && isa(merge.value_type, LLVM.PointerType)) || return false
    return !isempty(equal_where(merge, true)) || !isempty(equal_where(merge, false))
end

function restore_equal_sides!(sides::EqualSides, merge::LLVM.Instruction)::Bool
    # A builder of its own, as in `split_constant_merges!`.
    builder = LLVM.IRBuilder()
    changed = false
    if isa(merge, LLVM.PHIInst)
        for (v, pred) in collect(merge.incoming)
            changed |= restore_equal_side!(builder, sides, merge, v, pred)
        end
    else
        changed |= restore_equal_side!(builder, sides, merge, true)
        changed |= restore_equal_side!(builder, sides, merge, false)
    end
    dispose(builder)
    return changed
end

# Where a program has compared two pointers, LLVM may use either in place of the other. So a phi
# or select that merges, say, the address of one array on every side can compute it from another
# array on the side where the two are equal, which merges constant data with active data the
# program keeps apart. Compute it from the same array on every side again. The two are equal
# there, so no value changes, only which argument it is taken from. `cf` is a new one for `mod`,
# which this fills.
#
# Which argument it is matters to a call that passes one array as both `Const` and `Duplicated`:
# taken from the `Const` one, the derivative of that side is lost, and the error for a `Const`
# argument used as storage (`mark_constant_storage!`) needs the reads and writes through it. So
# this is only for a derivative that relies on the check `autodiff` makes before each call: such a
# call runs it only if the code no longer reads or writes memory of that array through `Const`.
# That check takes an array without elements to share no memory, also with itself. So the error is
# lost for a program that is given one as both arguments, makes it longer and stores active data.
function restore_equal_pointers!(mod::LLVM.Module, cf::ConstantFields)::Nothing
    haskey(LLVM.flags(mod), "enzyme_const_args_disjoint") || return nothing
    merges = LLVM.Instruction[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        merges_equal_pointers(inst) && push!(merges, inst)
    end
    isempty(merges) && return nothing
    record_constant_fields!(mod, cf, cf.enzyme_ctx)
    fields, copies = copy(cf.constant), copy(cf.constant_copies)
    sides = EqualSides(cf, EqualSide[], LLVM.Instruction[], Set{Tuple{LLVM.Value, Int}}())
    while true
        # One merge can lead to another, and through a field too.
        for _ in 1:MERGE_TAIL_MAX_DEPTH
            settle_stored_data!(cf, fields, copies)
            changed = false
            for merge in merges
                changed |= restore_equal_sides!(sides, merge)
            end
            changed || break
        end
        settle_stored_data!(cf, fields, copies)
        refuse_equal_sides!(sides) || break
    end
    isempty(sides.taken) && return nothing
    record_const_origin_reliance!(mod)
    fitted = Set{LLVM.Function}()
    for side in sides.taken
        f = LLVM.parent(side.merge.parent)
        f in fitted && continue
        push!(fitted, f)
        # Which side it takes depends on what the caller holds constant.
        withdraw_shared_callers!(f, "its code depends on which data of its caller is constant")
    end
    return nothing
end

# A merge with a side taken from constant data has to be one the proof accepts as such, whatever
# the program does with it. If one is not, refuse that side and put all of them back as they were,
# since others can rest on it. Returns whether it did.
function refuse_equal_sides!(sides::EqualSides)::Bool
    known = length(sides.refused)
    for side in sides.taken
        side.constant === nothing && continue
        constant_field_derived(sides.cf, side.constant) &&
            constant_field_uses_safe(sides.cf, side.merge, Set{LLVM.Value}(), true) && continue
        push!(sides.refused, (side.merge, first(side.positions)))
    end
    length(sides.refused) == known && return false
    while !isempty(sides.taken)
        side = pop!(sides.taken)
        set_operands!(side.merge, side.positions, side.before)
    end
    while !isempty(sides.made)
        inst = pop!(sides.made)
        isempty(inst.uses) && LLVM.erase!(inst)
    end
    return true
end

# Whether every use of `val`, a pointer read from a constant field (or derived
# from one), stays away from active data: a load or store through it, a store
# into a constant field, a comparison, an argument of an internal function whose
# parameter is used likewise, a `nocapture` argument of a call libEnzyme never
# differentiates (`inactive_call_arguments`), an operand of `GC.@preserve`, or a
# `nocapture` `readonly` argument of a BLAS routine (`blas_read_arguments`), a
# `nocapture` argument of a custom rule (`custom_rule_pointer_arguments`), the
# data pointer `pointer_from_objref` leads to, a struct only an error path uses
# (`aggregate_only_used_in`). A phi or select that also merges active data
# must be one `split_constant_merges!` splits. Anything else would merge the
# pointer with active data where it has no shadow, so the mixed-activity handler
# would copy the whole array there, possibly in a loop, while without the tag one
# copy is made where the struct is built.
#
# With `reads_only`, a write through `val` is unsafe too, and a field `val` is stored
# into becomes `guarded`, so its loads are held to the same. Without it, a store into a
# `guarded` field is unsafe, since `val` could be written through elsewhere.
#
# Three more uses are safe only with `reads_only`: a merge of pointers from one source
# (`merges_one_source`), a copy of bytes that hold no references out of the data, such as
# `copyto!` of its elements or a copy of the size of an array (`is_pointerfree_copy`), and a
# BLAS routine declared under the name of the call site, which is how Julia 1.12 declares it.
# Without them the array gets a zero-filled copy, and the handler refuses the use of the
# array as temporary storage for differentiated values. A field with this proof keeps that
# check (`constant_store_checked`).
#
# The same holds for a copy of the array (`copies_constant_array`) and for a merge with one that
# holds only constant data (`merges_constant_copy`), as Base's `unalias` makes them.
#
# No derivative is made of the function of a custom rule. With `reads_only`, a dynamic call
# there that changes nothing is safe too (`rule_dispatch_only_reads`), and so is a store into a
# field that holds other data as well, if what is loaded from it is only read
# (`rule_store_only_read`).
#
# A block that never returns can put `val` into an error. With `reads_only`, what a function in
# the code of a custom rule gets back from such an error counts too (`caught_errors_only_read`).
function constant_field_uses_safe(cf::ConstantFields, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value}, reads_only::Bool = false)::Bool
    val in visited && return true
    push!(visited, val)
    if reads_only && (isa(val, LLVM.Instruction) || isa(val, LLVM.Argument))
        f = isa(val, LLVM.Argument) ? LLVM.Function(LLVM.API.LLVMGetParamParent(val)) : val.parent.parent
        caught_errors_only_read(cf, f, val, visited) || return false
    end
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        (in_unreachable(cf, user) || fills_constant_copy(cf, user, val)) && continue
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                isa(user, LLVM.GetElementPtrInst)
            constant_field_uses_safe(cf, user, visited, reads_only)
        elseif isa(user, LLVM.LoadInst)
            # A pointer read from constant memory is constant data too. A write
            # may also go through a pointer loaded as part of a larger value.
            pointer = reads_only ? holds_pointer(user.value_type) : isa(user.value_type, LLVM.PointerType)
            !pointer || constant_field_uses_safe(cf, user, visited, reads_only)
        elseif reads_only && isa(user, LLVM.ExtractValueInst)
            !holds_pointer(user.value_type) || constant_field_uses_safe(cf, user, visited, true)
        elseif isa(user, LLVM.StoreInst)
            if user.operands[1] != val
                !reads_only
            else
                base, offset = constant_field_pointer(user.operands[2])
                key = constant_field_key(cf, base, offset)
                known = key !== nothing && get(cf.constant, key, false)
                known && reads_only && push!(cf.guarded, key)
                if known
                    reads_only || !(key in cf.guarded)
                else
                    reads_only && key !== nothing && rule_store_only_read(cf, user, key, visited)
                end
            end
        elseif isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)
            kind = constant_field_merge(cf, user)
            constant = kind === :constant && (reads_only || !merges_constant_copy(cf, user))
            if constant || (reads_only && merges_one_source(user, visited))
                constant_field_uses_safe(cf, user, visited, reads_only)
            else
                # `split_constant_merges!` splits it.
                splittable = kind === :mixed && constant_merge_splittable(cf, user)
                splittable || note_mixed_callers!(cf, user)
                splittable
            end
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.PtrToIntInst)
            # Julia 1.12 compares data addresses (`mightalias`); an integer has no
            # shadow unless it is turned back into a pointer.
            never_pointer_again(cf, user, Set{LLVM.Value}())
        elseif isa(user, LLVM.InsertValueInst)
            # `in_unreachable` found the dead blocks of this function above.
            aggregate_only_used_in(cf.unreachable[user.parent.parent], user)
        elseif isa(user, LLVM.CallInst)
            constant_field_call_safe(cf, user, val, visited, reads_only)
        elseif isa(user, LLVM.RetInst)
            reads_only && isa(val, LLVM.CallInst) && reshape_callers_only_read(cf, val, visited)
        else
            false
        end
        ok || return false
    end
    return true
end

# Whether the integer `v` is an address: a `ptrtoint`, an address plus or minus an
# integer that is not one, or a phi or select of addresses only. A phi met again on
# the way (`path`) counts as no address.
function address_integer(@nospecialize(v::LLVM.Value), path::Vector{LLVM.Value} = LLVM.Value[])::Bool
    isa(v, LLVM.PtrToIntInst) && return true
    (v in path || length(path) >= 16) && return false
    push!(path, v)
    result = if isa(v, LLVM.AddInst)
        a, b = v.operands
        address_integer(a, path) != address_integer(b, path)
    elseif isa(v, LLVM.SubInst)
        a, b = v.operands
        address_integer(a, path) && !address_integer(b, path)
    elseif isa(v, LLVM.PHIInst)
        every = true
        for (x, _) in v.incoming
            address_integer(x, path) || (every = false; break)
        end
        every
    elseif isa(v, LLVM.SelectInst)
        address_integer(v.operands[2], path) && address_integer(v.operands[3], path)
    else
        false
    end
    pop!(path)
    return result
end

# LLVM computes loop limits from array addresses. Only follow intrinsics
# known to take the minimum or maximum without retaining their arguments.
function integer_minmax(call::LLVM.CallInst)::Bool
    isa(call.called_operand, LLVM.Function) && isempty(call.operand_bundles) || return false
    return LLVM.API.LLVMGetIntrinsicID(call.called_operand) in (
        LLVM.Intrinsic("llvm.umin").id, LLVM.Intrinsic("llvm.umax").id,
        LLVM.Intrinsic("llvm.smin").id, LLVM.Intrinsic("llvm.smax").id,
    )
end

# The caller must also establish that no handler can recover the index.
function bounds_error_index(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    return public_runtime_name(called_function_name(call)) == "jl_bounds_error_int" &&
        length(call.arguments) == 2 && call.arguments[2] == val &&
        isempty(call.operand_bundles) && isa(call.parent.terminator, LLVM.UnreachableInst)
end

# Whether an integer, and everything computed from it, stays an integer. What a comparison
# finds holds no address, so it can go anywhere: a function that is not inlined returns it, as
# `pointer(a) != pointer(b)` does on Julia 1.10, where a `Ptr` is an integer. The
# difference of two addresses is a byte offset, which holds no address either: Julia 1.12
# computes a `MemoryRef`'s offset from its data pointer that way, and the reverse
# pass of an inner derivative caches it (`cache_memoryref_pointer_integers`), so a
# nested derivative stores it into a cache or inserts it into its tape. With bounds checks on,
# LLVM also computes from such addresses how often a loop runs, and passes that index to the
# call that throws the error. The constant-field pass skips blocks that are never differentiated.
# The storage check can also ignore the integer index sent to a bounds error that nobody catches.
never_pointer_again(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool = never_pointer_again(nothing, val, seen)
function never_pointer_again(
        context::Union{Nothing, ConstantFields, MixedSiteWalk}, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value},
    )::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        context isa ConstantFields && in_unreachable(context, user) && continue
        if isa(user, LLVM.ICmpInst) || (isa(user, LLVM.SubInst) && all(address_integer, user.operands))
            continue
        elseif isa(user.value_type, LLVM.IntegerType)
            # Returning an integer does not prevent a call from keeping the address, or
            # an atomic exchange from storing it. Loop bounds use integer min and max.
            if context isa MixedSiteWalk
                isa(user, LLVM.AtomicRMWInst) && return false
                if isa(user, LLVM.CallBase)
                    isa(user, LLVM.CallInst) && integer_minmax(user) || return false
                end
            end
            never_pointer_again(context, user, seen) || return false
        elseif context isa MixedSiteWalk && isa(user, LLVM.CallInst)
            # A catch block could use the index preserved in the exception.
            bounds_error_index(user, val) && uncaught_exception(user.parent.parent, context) || return false
        elseif isa(user, LLVM.GetElementPtrInst)
            # An index: the GEP's activity is its pointer operand's (the byte offsets
            # `nodecayed_phis!` computes on Julia 1.12).
            user.operands[1] == val && return false
        elseif !(isa(user, LLVM.BrInst) || isa(user, LLVM.SwitchInst))
            return false
        end
    end
    return true
end

# Whether `call` is one libEnzyme never differentiates, a function or call marked
# `enzyme_inactive` (the `enz_noop` of an `EnzymeRules.inactive` rule, such as an
# input check that only reads a length), and every argument position that receives
# `val` is `nocapture`. Such a call reads no shadow of its arguments and writes none,
# and the pointer does not outlive it, so passing a constant field's pointer to it
# needs no shadow of the field. Its body is not followed: being external, with a
# special handler, it is never a `constant_field_callee`.
#
# With `reads_only`, each of those positions must also be `readonly` (or `readnone`). `val`
# then points into a slot whose fields are being proved, and the call could otherwise put
# another pointer into one of them, which the proof would not see.
function inactive_call_arguments(call::LLVM.CallInst, @nospecialize(val::LLVM.Value), reads_only::Bool = false)::Bool
    callee = call.called_operand
    isa(callee, LLVM.Function) || return false
    (
        haskey(callee.function_attributes, "enzyme_inactive") ||
            haskey(call.function_attributes, "enzyme_inactive")
    ) || return false
    found = false
    for (i, arg) in enumerate(call.arguments)
        arg == val || continue
        found = true
        attrs = call_argument_attributes(call, i)
        any(is_nocapture_attr, attrs) || return false
        reads_only && !any(is_readonly, attrs) && return false
    end
    return found
end

# Whether `call` only roots `val` or every argument position receiving it is a `nocapture`
# and `readonly` (or `readnone`) parameter of a BLAS or LAPACK routine that
# libEnzyme differentiates itself (`known_blas_routine`), as the data
# pointers `dot` hands to `cblas_ddot64_` and `gemv!` to `dgemv_64_`, which Julia 1.12
# declares as `ejlstr$dgemv_64_$libblastrampoline.so.5`. A BLAS array
# argument points to numbers, never to Julia objects: the routine only reads them
# and keeps no copy of the pointer, and libEnzyme's rule gives a constant argument
# no derivative. So the pointer meets no active data there.
function blas_read_arguments(call::LLVM.CallInst, @nospecialize(val::LLVM.Value))::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && isempty(callee.blocks)) || return false
    known_blas_routine(callee) || return false
    # A matrix can reach gemm solely through jl_roots. Its data pointer
    # is a separate use. Still check every actual argument below, including
    # a value that the call both roots and passes to BLAS.
    found = rooted_call_operand(call, val)
    found === nothing && return false
    for (i, arg) in enumerate(call.arguments)
        arg == val || continue
        found = true
        attrs = call_argument_attributes(call, i)
        any(is_nocapture_attr, attrs) || return false
        any(is_readonly, attrs) || return false
    end
    return found
end

function constant_field_call_safe(cf::ConstantFields, call::LLVM.CallInst, @nospecialize(val::LLVM.Value), visited::Set{LLVM.Value}, reads_only::Bool)::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && callee != val) || return false
    copies_constant_array(cf, call, val) && return reads_only
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return true
    end
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        args = call.arguments
        return reads_only && args[2] == val && args[1] != val &&
            cf.enzyme_ctx !== nothing && is_pointerfree_copy(call, cf.enzyme_ctx)
    end
    nm = callee.name
    nm in DATA_ADDRESS_CALLS && return constant_field_uses_safe(cf, call, visited, reads_only)
    # The distance between two addresses holds no address, although it has the type of one.
    nm == DISTANCE_FROM_START && return true
    # The address of the same object, as `pointer(x)` takes it on Julia 1.10.
    nm == "julia.pointer_from_objref" && return constant_field_uses_safe(cf, call, visited, reads_only)
    nm == "julia.write_barrier" && return true
    # `GC.@preserve` only keeps its operands alive; libEnzyme roots the shadows of
    # the active ones beside them.
    nm == "llvm.julia.gc_preserve_begin" && return true
    nm in OBJECT_ID_FUNCTIONS && return true
    # Only reads the type of an object, as a type assertion on what a call returned does.
    nm == "julia.typeof" && return true
    inactive_call_arguments(call, val, reads_only) && return true
    blas_read_arguments(call, val) &&
        return reads_only || something(enzyme_math_name(callee), nm) == nm
    custom_rule_pointer_arguments(cf, call, val, visited, reads_only) && return true
    reads_only && rule_dispatch_only_reads(cf, call, visited) && return true
    constant_field_callee(cf, callee) || return false
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == val || continue
        constant_field_uses_safe(cf, params[i], visited, reads_only) || return false
    end
    return true
end

# Whether `val`, a pointer, points into constant data: casts, GEPs and
# `julia.gc_loaded` of a value `constant_field_data` accepts.
constant_field_derived(cf::ConstantFields, @nospecialize(val::LLVM.Value))::Bool =
    constant_field_data(cf, constant_data_source(val), Set{LLVM.Value}())

# `:constant` if every pointer a phi or select merges is constant data, `:mixed` if
# only some are, `:active` if none is.
function constant_field_merge(cf::ConstantFields, merge::LLVM.Instruction)::Symbol
    vals = merged_values(merge)
    nconst = 0
    for v in vals
        constant_field_derived(cf, v) && (nconst += 1)
    end
    nconst == length(vals) && return :constant
    return nconst == 0 ? :active : :mixed
end

# The one load through `sel`, a select of pointers: not volatile or atomic, and of a
# value that is not a pointer. It need not be in the select's block. LICM moves such a
# select out of a loop whose load must stay, as in the reverse of a loop that computes
# the pointers on entry, and the select dominates the load, so its condition and
# pointers can be used at the load.
function constant_select_load(sel::LLVM.SelectInst)::Union{Nothing, LLVM.LoadInst}
    isa(sel.value_type, LLVM.PointerType) || return nothing
    uses = collect(sel.uses)
    length(uses) == 1 || return nothing
    ld = (only(uses)).user
    isa(ld, LLVM.LoadInst) || return nothing
    (Bool(LLVM.API.LLVMGetVolatile(ld)) || LLVM.isatomic(ld)) && return nothing
    isa(ld.value_type, LLVM.PointerType) && return nothing
    return ld
end

constant_merge_splittable(cf::ConstantFields, phi::LLVM.PHIInst) =
    constant_field_unsink_tree(cf, phi) !== nothing || merge_behind_branches(cf, phi)
constant_merge_splittable(cf::ConstantFields, sel::LLVM.SelectInst) =
    constant_select_load(sel) !== nothing || merge_behind_branches(cf, sel)

# Whether `val`, a pointer, can only come from data the differentiated code made or
# was given as `Const`: what a call returned, a stack slot, a literal, memory reached
# from one of these, or a parameter of an internal function every call of which
# passes such a pointer. An argument that is not `Const` can hold derivatives
# whatever the code does with it, so a merge of only such pointers has a shadow on
# each side and stays as it is.
function merge_local_data(cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value})::Bool
    while true
        if isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst) ||
                isa(val, LLVM.GetElementPtrInst) || isa(val, LLVM.LoadInst) ||
                isa(val, LLVM.ExtractValueInst) || isa(val, LLVM.FreezeInst)
            val = val.operands[1]
        elseif isa(val, LLVM.CallInst) && called_function_name(val) in DATA_ADDRESS_CALLS
            val = val.operands[2]
        else
            break
        end
    end
    val in seen && return true
    sources = all_sources(merge_local_data, cf, val, seen)
    sources === nothing || return sources
    return isa(val, LLVM.CallInst) || isa(val, LLVM.AllocaInst) || isa(val, LLVM.Constant)
end

# Whether to put the loads through `merge` back on each side: it merges constant data
# with other pointers, or has a side the differentiated code made itself, which
# activity analysis can find constant while another side is active.
function merge_wanted(cf::ConstantFields, merge::LLVM.Instruction)::Bool
    kind = constant_field_merge(cf, merge)
    kind === :mixed && return true
    kind === :active || return false
    for v in merged_values(merge)
        merge_local_data(cf, v, Set{LLVM.Value}()) && return true
    end
    return false
end

# How far behind its merge a load may sit, and how long a block
# `duplicate_merge_tails!` may clone. Each clone costs code but no run time, as only
# one of them runs.
const MERGE_TAIL_MAX_DEPTH = 8
const MERGE_TAIL_MAX_INSTRUCTIONS = 128

# The successors of `bb` reached only from `bb`.
function own_successors(bb::LLVM.BasicBlock)::Vector{LLVM.BasicBlock}
    own = LLVM.BasicBlock[]
    for succ in bb.terminator.successors
        length(LLVM.predecessors(succ)) == 1 && push!(own, succ)
    end
    return own
end

# The one of `own` that dominates `block`, if any.
function tail_use_successor(domtree::LLVM.DomTree, own::Vector{LLVM.BasicBlock}, block::LLVM.BasicBlock)::Union{Nothing, LLVM.BasicBlock}
    term = block.terminator
    for succ in own
        # An instruction does not dominate itself, as in a block of one instruction.
        (succ == block || instruction_dominates(domtree, first(succ.instructions), term)) && return succ
    end
    return nothing
end

# Where `user` uses its operand at position `i`: a phi uses it at the end of the
# block it comes from.
function operand_use_block(user::LLVM.Instruction, i::Int)::LLVM.BasicBlock
    isa(user, LLVM.PHIInst) || return user.parent
    return collect(user.incoming)[i][2]
end

# A pointer into an object, which libEnzyme cannot cache and which a phi must not
# carry into differentiation (`nodecayed_phis!`).
function is_derived_pointer(@nospecialize(ty::LLVM.LLVMType))::Bool
    isa(ty, LLVM.PointerType) || return false
    # Julia's derived, callee-rooted and loaded address spaces.
    return Derived <= ty.addrspace <= 13
end

# Whether `duplicate_merge_tails!` can clone `bb`, given the load `tree` of the merge
# it brings down: `bb` is a small block that does not begin a cycle, and a phi in a
# successor can stand for each of its values that is used elsewhere. Those phis must
# not carry a pointer into an object unless a later step splits them, so such a value
# must be in `tree`. With `sel`, a select in `bb` that will become a branch, only what
# follows it is cloned.
function tail_duplicable(bb::LLVM.BasicBlock, tree::Set{LLVM.Instruction}, domtree::LLVM.DomTree, sel::Union{Nothing, LLVM.SelectInst})::Bool
    term = bb.terminator
    (isa(term, LLVM.BrInst) || isa(term, LLVM.SwitchInst)) || return false
    succs = term.successors
    length(unique(succs)) == length(succs) || return false
    if sel === nothing
        first_inst = first(bb.instructions)
        for pred in LLVM.predecessors(bb)
            instruction_dominates(domtree, first_inst, pred.terminator) && return false
        end
    end
    own = own_successors(bb)
    n = 0
    before = sel !== nothing
    for inst in bb.instructions
        if before
            before = inst != sel
            continue
        end
        isa(inst, LLVM.PHIInst) || (n += 1)
        n > MERGE_TAIL_MAX_INSTRUCTIONS && return false
        isa(inst, LLVM.AllocaInst) && return false
        for u in inst.uses
            user = u.user
            isa(user, LLVM.Instruction) || return false
            for (i, op) in enumerate(user.operands)
                op == inst || continue
                use_block = operand_use_block(user, i)
                use_block == bb && continue
                isa(inst.value_type, LLVM.TokenType) && return false
                is_derived_pointer(inst.value_type) && !(inst in tree) && return false
                tail_use_successor(domtree, own, use_block) === nothing && return false
            end
        end
    end
    return true
end

# The blocks to clone so that the loads in `tree`, which use a merge of `bb`, can leave their blocks for the
# predecessors of `bb`: empty if they can already, `nothing` if cloning does not help. A block in `dead` has a value
# that a block that never returns uses. The last block on each way is cloned too only if the loads cannot move out of it.
function merge_chain(
        bb::LLVM.BasicBlock, tree::Set{LLVM.Instruction}, dead::Set{LLVM.BasicBlock}, sel::Union{Nothing, LLVM.SelectInst},
    )::Union{Nothing, Set{LLVM.BasicBlock}}
    in_block = Dict{LLVM.BasicBlock, Set{LLVM.Instruction}}()
    for inst in tree
        push!(get!(Set{LLVM.Instruction}, in_block, inst.parent), inst)
    end
    # A block the merge has to leave, as it cannot stay behind for a use that remains.
    chain = copy(dead)
    if length(in_block) == 1 && haskey(in_block, bb) && isempty(dead)
        unsink_order(bb, tree, sel) === nothing || return chain
        push!(chain, bb)
    end
    for b in keys(in_block)
        depth = 0
        while b != bb
            depth += 1
            depth > MERGE_TAIL_MAX_DEPTH && return nothing
            preds = LLVM.predecessors(b)
            length(preds) == 1 || return nothing
            b = only(preds)
            push!(chain, b)
        end
    end
    for (b, insts) in in_block
        (b in chain || b == bb) && continue
        unsink_order(b, insts) === nothing && push!(chain, b)
    end
    return chain
end

# Whether cloning blocks for each predecessor of `merge` is what it takes to split it,
# and can be done: its loads sit behind branches, or cannot leave their block past a
# write, or a block that never returns uses it. Every block of the load tree must be
# reached from the block of `merge` through blocks with one predecessor.
function merge_behind_branches(cf::ConstantFields, merge::LLVM.Instruction)::Bool
    isa(merge, LLVM.PHIInst) && !merge_predecessors_branch(merge) && return false
    # One load through a select is split as it is, wherever the load sits.
    isa(merge, LLVM.SelectInst) && constant_select_load(merge) !== nothing && return false
    found = merge_load_tree(cf, merge)
    found === nothing && return false
    tree, _, dead = found
    bb = merge.parent
    sel = isa(merge, LLVM.SelectInst) ? merge : nothing
    chain = merge_chain(bb, tree, dead, sel)
    chain === nothing && return false
    # Several loads right after a select can be split once it is a phi.
    isempty(chain) && return sel !== nothing
    tree_set = Set{LLVM.Instruction}(tree)
    push!(tree_set, merge)
    sel === nothing && add_merges_beside!(tree_set, chain, cf, merge)
    domtree = LLVM.DomTree(bb.parent)
    ok = true
    for b in chain
        if !tail_duplicable(b, tree_set, domtree, b == bb ? sel : nothing)
            ok = false
            break
        end
    end
    dispose(domtree)
    return ok
end

# Where the block before was cloned, one merge of an object has become a merge of each pointer into it that is used
# here, such as those to the arrays in two of its fields. They are split together: add the loads of the others to
# `tree`, and the blocks to clone for them to `chain`.
function add_merges_beside!(tree::Set{LLVM.Instruction}, chain::Set{LLVM.BasicBlock}, cf::ConstantFields, merge::LLVM.PHIInst)::Nothing
    bb = merge.parent
    for other in bb.instructions
        isa(other, LLVM.PHIInst) || break
        (other == merge || !is_derived_pointer(other.value_type)) && continue
        (in_unreachable(cf, other) || !merge_wanted(cf, other)) && continue
        found = merge_load_tree(cf, other)
        found === nothing && continue
        more = merge_chain(bb, found[1], found[3], nothing)
        more === nothing && continue
        union!(tree, found[1])
        push!(tree, other)
        union!(chain, more)
    end
    return nothing
end

# Replace `bb`, which merges its predecessors, by one copy per predecessor. Each copy
# takes the values of the phis of `bb` for its predecessor, so a merge of `bb` is gone
# from the copy, and a phi in the successor stands for what it computes from it.
function tail_duplicate_block!(bb::LLVM.BasicBlock)
    f = bb.parent
    domtree = LLVM.DomTree(f)
    own = own_successors(bb)
    builder = LLVM.IRBuilder()
    preds = unique!(LLVM.BasicBlock[pred for pred in LLVM.predecessors(bb)])
    copies = Tuple{LLVM.BasicBlock, Dict{LLVM.Value, LLVM.Value}}[]
    for pred in preds
        tail = LLVM.BasicBlock(f, bb.name * ".tail")
        position!(builder, LLVM.at_end(tail))
        vmap = Dict{LLVM.Value, LLVM.Value}()
        for inst in bb.instructions
            if isa(inst, LLVM.PHIInst)
                vmap[inst] = incoming_value(inst, pred)
                continue
            end
            startswith(called_function_name(inst), "llvm.dbg.") && continue
            clone = LLVM.Instruction(LLVM.API.LLVMInstructionClone(inst))
            LLVM.API.LLVMInsertIntoBuilder(builder, clone)
            for (i, op) in enumerate(clone.operands)
                new = get(vmap, op, nothing)
                new === nothing || LLVM.API.LLVMSetOperand(clone, i - 1, new)
            end
            vmap[inst] = clone
        end
        term = pred.terminator
        for i in 0:(Int(LLVM.API.LLVMGetNumSuccessors(term)) - 1)
            if LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, i)) == bb
                LLVM.API.LLVMSetSuccessor(term, i, tail)
            end
        end
        push!(copies, (tail, vmap))
    end
    succs = collect(bb.terminator.successors)
    for succ in succs
        for phi in collect(succ.instructions)
            isa(phi, LLVM.PHIInst) || break
            position!(builder, LLVM.before(phi))
            new = phi!(builder, phi.value_type, phi.name)
            for (v, b) in phi.incoming
                if b == bb
                    for (tail, vmap) in copies
                        push!(new.incoming, (get(vmap, v, v), tail))
                    end
                else
                    push!(new.incoming, (v, b))
                end
            end
            for k in ("enzyme_type", "enzyme_inactive", "enzyme_active")
                haskey(phi.metadata, k) && (new.metadata[k] = phi.metadata[k])
            end
            replace_uses!(phi, new)
            # In a loop, `bb` can pass on what `phi` held in the round before.
            for (_, vmap) in copies, (inst, v) in vmap
                v == phi && (vmap[inst] = new)
            end
            LLVM.erase!(phi)
        end
    end
    merged = Dict{Tuple{LLVM.Value, LLVM.BasicBlock}, LLVM.PHIInst}()
    for inst in collect(bb.instructions)
        users = LLVM.Instruction[u.user for u in inst.uses]
        for user in unique(users)
            for (i, op) in enumerate(user.operands)
                op == inst || continue
                use_block = operand_use_block(user, i)
                use_block == bb && continue
                succ = tail_use_successor(domtree, own, use_block)::LLVM.BasicBlock
                new = get(merged, (inst, succ), nothing)
                if new === nothing
                    position!(builder, LLVM.before(first(succ.instructions)))
                    new = phi!(builder, inst.value_type, inst.name)
                    for (tail, vmap) in copies
                        push!(new.incoming, (vmap[inst], tail))
                    end
                    haskey(inst.metadata, "enzyme_type") &&
                        (new.metadata["enzyme_type"] = inst.metadata["enzyme_type"])
                    merged[(inst, succ)] = new
                end
                LLVM.API.LLVMSetOperand(user, i - 1, new)
            end
        end
    end
    LLVM.erase!(bb)
    dispose(builder)
    dispose(domtree)
    return succs
end

# A phi of `bb` that `split_constant_merges!` wants split and whose loads sit behind
# branches.
function block_merge_behind_branches(cf::ConstantFields, bb::LLVM.BasicBlock)::Bool
    for inst in bb.instructions
        isa(inst, LLVM.PHIInst) || break
        isa(inst.value_type, LLVM.PointerType) || continue
        in_unreachable(cf, inst) && continue
        merge_wanted(cf, inst) && merge_behind_branches(cf, inst) && return true
    end
    return false
end

# End the block of `inst` after it with a branch on the condition of `sel` to two new blocks,
# which both lead to a third that takes the instructions after `inst`: `(on true, on false,
# join)`. If the block leads back to the head of a loop, that head gets new phis, and an
# operand of `sel` can be one of the old ones: read the operands afterwards.
function branch_after!(builder::LLVM.IRBuilder, inst::LLVM.Instruction, sel::LLVM.SelectInst)
    bb = inst.parent
    f = bb.parent
    insts = collect(bb.instructions)
    tail = insts[(findfirst(Base.Fix2(==, inst), insts)::Int + 1):end]
    onp = LLVM.BasicBlock(f, "unselect.p")
    onq = LLVM.BasicBlock(f, "unselect.q")
    join = LLVM.BasicBlock(f, "unselect.join")
    position!(builder, LLVM.at_end(join))
    for moved in tail
        LLVM.API.LLVMInstructionRemoveFromParent(moved)
        LLVM.API.LLVMInsertIntoBuilder(builder, moved)
    end
    for succ in unique(collect(join.terminator.successors))
        retarget_phis!(builder, succ, bb, join)
    end
    position!(builder, LLVM.at_end(bb))
    br!(builder, sel.operands[1], onp, onq)
    for side in (onp, onq)
        position!(builder, LLVM.at_end(side))
        br!(builder, join)
    end
    return onp, onq, join
end

# Make a select a phi at the head of a block of its own, for `tail_duplicate_block!`.
# As in `unselect_constant_load!`, each side of the branch runs only when the select
# would pick it, though neither does anything yet.
function branch_on_select!(sel::LLVM.SelectInst)
    builder = LLVM.IRBuilder()
    onp, onq, join = branch_after!(builder, sel, sel)
    _, p, q = sel.operands
    position!(builder, LLVM.before(first(join.instructions)))
    merged = phi!(builder, sel.value_type, sel.name)
    push!(merged.incoming, (p, onp))
    push!(merged.incoming, (q, onq))
    haskey(sel.metadata, "enzyme_type") && (merged.metadata["enzyme_type"] = sel.metadata["enzyme_type"])
    replace_uses!(sel, merged)
    LLVM.erase!(sel)
    dispose(builder)
    return join
end

# Bring every merge `split_constant_merges!` wants split down to the block of its
# loads, by cloning the blocks between them for each predecessor.
function duplicate_merge_tails!(mod::LLVM.Module, cf::ConstantFields)
    work = LLVM.BasicBlock[]
    selects = LLVM.SelectInst[]
    for f in mod.functions, bb in f.blocks
        block_merge_behind_branches(cf, bb) && push!(work, bb)
        for inst in bb.instructions
            isa(inst, LLVM.SelectInst) && isa(inst.value_type, LLVM.PointerType) || continue
            in_unreachable(cf, inst) && continue
            merge_wanted(cf, inst) && merge_behind_branches(cf, inst) && push!(selects, inst)
        end
    end
    for sel in selects
        push!(work, branch_on_select!(sel))
    end
    while !isempty(work)
        bb = pop!(work)
        block_merge_behind_branches(cf, bb) || continue
        for succ in tail_duplicate_block!(bb)
            succ in work || push!(work, succ)
        end
    end
    return
end

# Rebuild the phis of `succ` with `to` as the predecessor that was `from` (the C
# API cannot set the block of an incoming value).
function retarget_phis!(builder::LLVM.IRBuilder, succ::LLVM.BasicBlock, from::LLVM.BasicBlock, to::LLVM.BasicBlock)
    for phi in collect(succ.instructions)
        isa(phi, LLVM.PHIInst) || break
        incs = collect(phi.incoming)
        any(Base.Fix2(==, from) ∘ last, incs) || continue
        position!(builder, LLVM.before(phi))
        new = phi!(builder, phi.value_type, phi.name)
        for (v, b) in incs
            push!(new.incoming, (v, b == from ? to : b))
        end
        for k in ("enzyme_type", "enzyme_inactive", "enzyme_active")
            haskey(phi.metadata, k) && (new.metadata[k] = phi.metadata[k])
        end
        replace_uses!(phi, new)
        LLVM.erase!(phi)
    end
    return
end

# `load(select(c, p, q))` becomes `c ? load(p) : load(q)`: a branch with one load
# on each edge and a phi of the two values, as before LLVM folded it into a select
# of pointers. Loading both would read `q` where the program does not, out of
# bounds for `iszero(s) ? base[j] : active[s]` when `s` is 0.
function unselect_constant_load!(sel::LLVM.SelectInst)::Bool
    ld = constant_select_load(sel)
    ld === nothing && return false
    builder = LLVM.IRBuilder()
    onp, onq, join = branch_after!(builder, ld, sel)
    _, p, q = sel.operands
    loaded = LLVM.Instruction[]
    for (blk, ptr) in ((onp, p), (onq, q))
        position!(builder, LLVM.before(blk.terminator))
        v = load!(builder, ld.value_type, ptr)
        v.alignment = ld.alignment
        copy_metadata!(v, ld)
        push!(loaded, v)
    end
    position!(builder, LLVM.before(first(join.instructions)))
    merged = phi!(builder, ld.value_type, ld.name)
    push!(merged.incoming, (loaded[1], onp))
    push!(merged.incoming, (loaded[2], onq))
    haskey(ld.metadata, "enzyme_type") && (merged.metadata["enzyme_type"] = ld.metadata["enzyme_type"])
    replace_uses!(ld, merged)
    LLVM.erase!(ld)
    LLVM.erase!(sel)
    dispose(builder)
    return true
end

split_constant_merge!(cf::ConstantFields, phi::LLVM.PHIInst) = unsink_constant_field_phi!(cf, phi)
split_constant_merge!(::ConstantFields, sel::LLVM.SelectInst) = unselect_constant_load!(sel)

# Every phi or select (`T`) `merge_wanted` takes that only feeds loads in its block,
# which `split_constant_merge!` can split.
function constant_merges(mod::LLVM.Module, cf::ConstantFields, ::Type{T})::Vector{T} where {T <: Union{LLVM.PHIInst, LLVM.SelectInst}}
    todo = T[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        isa(inst, T) || continue
        isa(inst.value_type, LLVM.PointerType) || continue
        in_unreachable(cf, inst) && continue
        merge_wanted(cf, inst) || continue
        split_ready(cf, inst) && push!(todo, inst)
    end
    return todo
end

split_ready(cf::ConstantFields, phi::LLVM.PHIInst) = constant_field_unsink_tree(cf, phi) !== nothing
split_ready(::ConstantFields, sel::LLVM.SelectInst) = constant_select_load(sel) !== nothing

# Put a block of its own on the edge from `pred`, which also branches elsewhere, to
# `succ`, and return that block.
function split_edge!(builder::LLVM.IRBuilder, pred::LLVM.BasicBlock, succ::LLVM.BasicBlock)
    edge = LLVM.BasicBlock(pred.parent, "unsink.edge")
    term = pred.terminator
    for i in 0:(Int(LLVM.API.LLVMGetNumSuccessors(term)) - 1)
        if LLVM.BasicBlock(LLVM.API.LLVMGetSuccessor(term, i)) == succ
            LLVM.API.LLVMSetSuccessor(term, i, edge)
        end
    end
    position!(builder, LLVM.at_end(edge))
    br!(builder, succ)
    retarget_phis!(builder, succ, pred, edge)
    return edge
end

# Split every phi or select that merges constant data with other pointers and only
# feeds loads, so that its constant operand needs no shadow: the mixed-activity
# handler would otherwise copy the whole constant array there on every execution,
# or raise `EnzymeRuntimeActivityError` for a pointer into it.
function split_constant_merges!(mod::LLVM.Module, cf::ConstantFields)
    duplicate_merge_tails!(mod, cf)
    # The selects go first. Splitting one moves the rest of its block to a new block
    # and rebuilds the phis of the blocks after it (`retarget_phis!`), erasing those
    # phis, so a phi collected before then would be split after it was freed. It
    # erases no other select, and it moves the selects after it without erasing them.
    split = 0
    for sel in constant_merges(mod, cf, LLVM.SelectInst)
        split += split_constant_merge!(cf, sel)
    end
    todo = constant_merges(mod, cf, LLVM.PHIInst)
    # Splitting an edge rebuilds the phis of the block it leads to, so the merges
    # are collected again afterwards. Splitting a phi erases no other phi.
    edges = Tuple{LLVM.BasicBlock, LLVM.BasicBlock}[]
    for merge in todo
        bb = merge.parent
        for (_, pred) in merge.incoming
            length(collect(pred.terminator.successors)) == 1 && continue
            (pred, bb) in edges || push!(edges, (pred, bb))
        end
    end
    if !isempty(edges)
        for (pred, succ) in edges
            # A builder of its own: it stamps the location it was last positioned at on
            # what it inserts, which must not come from another function.
            builder = LLVM.IRBuilder()
            split_edge!(builder, pred, succ)
            dispose(builder)
        end
        todo = constant_merges(mod, cf, LLVM.PHIInst)
    end
    for merge in todo
        split += split_constant_merge!(cf, merge)
    end
    return split
end

# Collect the fields a loaded pointer is only forwarded into. Reading through the
# pointer, returning it, or passing it to other code is an observation. Forwarding
# through another record is not: if that record never observes the field either,
# neither copy needs a shadow, regardless of the activity of the stored object.
function forwarded_field_targets!(cf::ConstantFields, @nospecialize(val::LLVM.Value), targets::Set{ConstantField}, seen::Set{LLVM.Value})::Bool
    val in seen && return true
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.Instruction) || return false
        in_unreachable(cf, user) && continue
        if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            forwarded_field_targets!(cf, user, targets, seen) || return false
        elseif isa(user, LLVM.StoreInst) && user.operands[1] == val && user.operands[2] != val
            base, off = constant_field_pointer(user.operands[2])
            key = constant_field_key(cf, base, off)
            (key !== nothing && get(cf.constant, key, false)) || return false
            push!(targets, key)
        else
            return false
        end
    end
    return true
end

# Backward liveness of pointer fields. Only candidate fields are followed, so an
# escaping slot or an overlapping access still blocks the proof. Propagate each
# observed field to the fields forwarded into it with a worklist, rather than
# rescanning the whole forwarding chain at every step. Follow ordinary observations
# first, then the fields only forwarded to a rule. A literal object reference can
# be constant for a rule without making ordinary accesses to its contents inactive.
function unobserved_fields(cf::ConstantFields, rule_observed::Set{ConstantField})
    observed = Set{ConstantField}()
    sources = Dict{ConstantField, Set{ConstantField}}()
    for (base, ls) in cf.loads
        for (ld, off) in ls
            key = constant_field_key(cf, base, off)
            (key !== nothing && get(cf.constant, key, false)) || continue
            targets = Set{ConstantField}()
            if !forwarded_field_targets!(cf, ld, targets, Set{LLVM.Value}())
                push!(observed, key)
            end
            for target in targets
                push!(get!(sources, target, Set{ConstantField}()), key)
            end
        end
    end
    propagate_field_observations!(observed, sources)
    rule_only = copy(rule_observed)
    if !isempty(rule_only)
        propagate_field_observations!(rule_only, sources)
        setdiff!(rule_only, observed)
    end
    unobserved = Set{ConstantField}()
    for (key, candidate) in cf.constant
        candidate && !(key in observed) && !(key in rule_only) && push!(unobserved, key)
    end
    return unobserved, rule_only
end

function propagate_field_observations!(observed::Set{ConstantField}, sources::Dict{ConstantField, Set{ConstantField}})
    todo = collect(observed)
    while !isempty(todo)
        target = pop!(todo)
        incoming = get(sources, target, nothing)
        incoming === nothing && continue
        for source in incoming
            source in observed && continue
            push!(observed, source)
            push!(todo, source)
        end
    end
    return
end

# A by-reference argument of a custom-rule call, `(call, position)`, and the regions
# `(root, first byte, end)` it can read.
const RuleArgument = Tuple{LLVM.CallInst, Int}
const RuleRegions = Dict{RuleArgument, Vector{Tuple{LLVM.Value, Int, Int}}}
const FieldAccesses = Dict{LLVM.Value, Vector{Tuple{LLVM.Instruction, Int}}}

# Index the actual locations, not their class representatives: a field can
# alias one in a different root or at a different offset.
function rule_field_offsets(cf::ConstantFields)
    offsets = Dict{LLVM.Value, Vector{Int}}()
    for (root, off) in keys(cf.field_parent)
        push!(get!(Vector{Int}, offsets, root), off)
    end
    for group in values(offsets)
        sort!(group)
    end
    return offsets
end

# The classes of the fields whose first byte lies in a region a rule reads.
function rule_region_classes(
        cf::ConstantFields, offsets::Dict{LLVM.Value, Vector{Int}},
        regions::Vector{Tuple{LLVM.Value, Int, Int}},
    )::Set{ConstantField}
    classes = Set{ConstantField}()
    for (root, lo, hi) in regions
        group = get(offsets, root, nothing)
        group === nothing && continue
        for i in searchsortedfirst(group, lo):length(group)
            off = group[i]
            off < hi || break
            push!(classes, constant_field_find(cf, (root, off)))
        end
    end
    return classes
end

# The type of the immutable object that the code names and in which the `len` bytes at `ptr`
# lie, and their offset in it, or `nothing`. A record that is a global constant is such an
# object. Nothing can write to these bytes. An object behind a reference in them can change,
# and so can a mutable object that the code names.
function immutable_literal_bytes(@nospecialize(ptr::LLVM.Value), len::Int, inst::LLVM.Instruction, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, Tuple{DataType, Int}}
    base, off = get_base_and_offset(ptr; inttoptr = true, inst)
    if isa(base, LLVM.ConstantInt)
        # Before Julia 1.12 the number can be the address of a field.
        address = convert(UInt, base)
        object = literal_object_at(enzyme_ctx, address)
        object === nothing && return nothing
        T = type_of_object_at(object)
        off += Int(address - object)
    elseif isa(base, LLVM.GlobalVariable) || (isa(base, LLVM.LoadInst) && isa(base.operands[1], LLVM.GlobalVariable))
        legal, object = absint(base, enzyme_ctx, false, true)
        legal || return nothing
        T = Core.Typeof(unbind(object))
    else
        return nothing
    end
    (isa(T, DataType) && isconcretetype(T) && !ismutabletype(T) && !(T <: Type)) || return nothing
    return 0 <= off && off + len <= Core.sizeof(T) ? (T, off) : nothing
end

# Whether `ld` reads a value stored inline in an immutable object that the code names, as a
# number of a record that is a global constant.
reads_immutable_literal(ld::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing}, dl::LLVM.DataLayout)::Bool =
    immutable_literal_bytes(ld.operands[1], Int(LLVM.storage_size(dl, ld.value_type)), ld, enzyme_ctx) !== nothing

# Whether `val` is a reference that the code names, or one read from such an object. Before
# Julia 1.12 the code reads the references of a record that is a global constant from it.
function literal_reference(@nospecialize(val::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    literal_julia_object(val, enzyme_ctx) && return true
    while isa(val, LLVM.BitCastInst) || isa(val, LLVM.AddrSpaceCastInst)
        val = val.operands[1]
    end
    (isa(val, LLVM.LoadInst) && is_array_field_pointer(val.value_type)) || return false
    return immutable_literal_bytes(val.operands[1], sizeof(Int), val, enzyme_ctx) !== nothing
end

# Whether `call` copies bytes that hold no reference to `ptr`, from such an object or from
# constant data of the module. Julia copies the numbers of a record so where they lie side by
# side: from a record that is a global constant, or for one built around literal numbers.
function copies_literal_numbers(cf::ConstantFields, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value))::Bool
    len = copied_bytes(call)
    (len === nothing || call.arguments[1] != ptr || call.arguments[2] == ptr) && return false
    source, _ = get_base_and_offset(call.arguments[2]; inttoptr = true, inst = call)
    if isa(source, LLVM.GlobalVariable) && source.initializer !== nothing
        return source.constant && !holds_pointer(source.global_value_type)
    end
    bytes = immutable_literal_bytes(call.arguments[2], len, call, cf.enzyme_ctx)
    bytes === nothing && return false
    T, off = bytes
    for at in (off - off % sizeof(Int)):sizeof(Int):(off + len - 1)
        has_reference_at(T, at) && return false
    end
    return true
end

# Julia can copy a record into a second slot when packing varargs. Only tracked
# pointers have field classes that can be marked constant. For a scalar reload,
# check every write to the source bytes instead, including overlapping stores.
# Do not infer inactivity from the LLVM integer type: it can carry float bits.
function constant_rule_value(cf::ConstantFields, @nospecialize(val::LLVM.Value), accesses::FieldAccesses, dl::LLVM.DataLayout, seen::Set{LLVM.LoadInst})::Bool
    (isa(val, LLVM.ConstantInt) || isa(val, LLVM.ConstantFP)) && return true
    constant_field_data(cf, val, Set{LLVM.Value}()) && return true
    isa(val.value_type, LLVM.PointerType) && return false
    # Before Julia 1.12 the code can load all numbers of a record at once. Every byte that is
    # loaded has to be constant then.
    while isa(val, LLVM.ExtractValueInst)
        val = val.operands[1]
    end
    isa(val, LLVM.LoadInst) || return false
    reads_immutable_literal(val, cf.enzyme_ctx, dl) && return true
    base, off = constant_field_pointer(val.operands[1])
    is_constant_field_base(cf, base) || return false
    places = constant_field_places(cf, base)
    isempty(places) && return false
    # All incoming writes must pass, so a cycle adds no further requirement.
    val in seen && return true
    push!(seen, val)
    len = Int(LLVM.storage_size(dl, val.value_type))
    for (root, delta) in places
        lo = off + delta
        constant_rule_region(cf, root, lo, lo + len, accesses, dl, seen) || return false
    end
    return true
end

# Whether the bytes `[lo, hi)` of `root` hold only constant data: `root` does not
# escape, every pointer stored into them goes to a field still assumed constant, and
# every other value stored into them is constant data. A zero `memset` stores null.
function constant_rule_region(cf::ConstantFields, @nospecialize(root::LLVM.Value), lo::Int, hi::Int, accesses::FieldAccesses, dl::LLVM.DataLayout, seen::Set{LLVM.LoadInst})::Bool
    root in cf.escaped && return false
    for (off, len) in get(cf.copied, root, Tuple{Int, Int}[])
        off < hi && lo < off + len && return false
    end
    acc = get(accesses, root, nothing)
    acc === nothing && return true
    for (inst, off) in acc
        isa(inst, LLVM.StoreInst) || continue
        val = inst.operands[1]
        ty = val.value_type
        (off < hi && lo < off + Int(LLVM.storage_size(dl, ty))) || continue
        if is_array_field_pointer(ty)
            get(cf.constant, constant_field_find(cf, (root, off)), false) || return false
        else
            constant_rule_value(cf, val, accesses, dl, seen) || return false
        end
    end
    return true
end

# Record in `cf.mixed` every parameter `val` can come from that gets constant data from
# some calls, as far as is known now, and other data from the rest. `val` just cost a field
# its proof, and in a copy of the function for those calls alone it is constant.
function note_mixed_callers!(cf::ConstantFields, @nospecialize(val::LLVM.Value), seen::Set{LLVM.Value} = Set{LLVM.Value}())
    val = constant_data_source(val)
    while isa(val, LLVM.ExtractValueInst)
        val = constant_data_source(val.operands[1])
    end
    val in seen && return
    push!(seen, val)
    if isa(val, LLVM.Argument)
        val in cf.const_args && return
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(val))
        (f != cf.primalf && constant_field_callee(cf, f)) || return
        idx = findfirst(==(val), collect(f.parameters))::Int
        constant = Set{LLVM.CallInst}()
        others = LLVM.Value[]
        for u in f.uses
            call = u.user::LLVM.CallInst
            in_unreachable(cf, call) && continue
            arg = call.arguments[idx]
            if constant_field_derived(cf, arg)
                push!(constant, call)
            else
                push!(others, arg)
            end
        end
        if !isempty(constant) && !isempty(others)
            params = get!(Dict{MixedParameter, Set{LLVM.CallInst}}, cf.mixed, f)
            union!(get!(Set{LLVM.CallInst}, params, (idx, nothing)), constant)
        end
        for arg in others
            note_mixed_callers!(cf, arg, seen)
        end
    elseif isa(val, LLVM.PHIInst)
        for (v, _) in val.incoming
            note_mixed_callers!(cf, v, seen)
        end
    elseif isa(val, LLVM.SelectInst)
        note_mixed_callers!(cf, val.operands[2], seen)
        note_mixed_callers!(cf, val.operands[3], seen)
    elseif isa(val, LLVM.LoadInst)
        base, _ = constant_field_pointer(val.operands[1])
        # A field this pass follows is noted where it loses its own proof. One read through
        # merged addresses may come from any of them, so each is noted here as well.
        (is_constant_field_base(cf, base) && !isa(base, PointerMerge)) || note_mixed_callers!(cf, base, seen)
    end
    return
end

# The members of every class with more than one, and the parameters that calls pass
# different places of slots, for `note_mixed_places!`.
struct SharedPlaces
    members::Dict{ConstantField, Vector{ConstantField}}
    parameters::Vector{LLVM.Argument}
end

function SharedPlaces(cf::ConstantFields)
    members = Dict{ConstantField, Vector{ConstantField}}()
    parameters = LLVM.Argument[]
    for (base, edges) in cf.edges
        (isa(base, LLVM.Argument) && length(edges) > 1) && push!(parameters, base)
    end
    isempty(parameters) && return SharedPlaces(members, parameters)
    for field in keys(cf.field_parent)
        push!(get!(Vector{ConstantField}, members, constant_field_find(cf, field)), field)
    end
    return SharedPlaces(members, parameters)
end

# Record in `cf.mixed` every parameter that joined places with only constant data in the
# class `key` to others: some calls pass a pointer to a slot whose field holds such data, as
# far as is known now, and the rest one whose field does not.
function note_mixed_places!(cf::ConstantFields, key::ConstantField, shared::SharedPlaces, accesses::FieldAccesses)
    members = get(shared.members, key, nothing)
    (members === nothing || length(members) < 2) && return
    constant = Dict{ConstantField, Bool}()
    for field in members
        only_constant = true
        for (inst, off) in get(accesses, field[1], Tuple{LLVM.Instruction, Int}[])
            (off == field[2] && isa(inst, LLVM.StoreInst)) || continue
            constant_field_data(cf, inst.operands[1], Set{LLVM.Value}()) && continue
            only_constant = false
            break
        end
        constant[field] = only_constant
    end
    (any(values(constant)) && !all(values(constant))) || return
    for p in shared.parameters
        f = LLVM.Function(LLVM.API.LLVMGetParamParent(p))
        constant_field_callee(cf, f) || continue
        idx = findfirst(==(p), collect(f.parameters))::Int
        passed = Set{LLVM.CallInst}()
        others = false
        for u in f.uses
            call = u.user::LLVM.CallInst
            in_unreachable(cf, call) && continue
            base, off = constant_field_pointer(call.arguments[idx])
            is_constant_field_base(cf, base) || continue
            reached = false
            holds = true
            for (root, delta) in constant_field_places(cf, base), field in members
                (field[1] == root && field[2] >= delta + off) || continue
                reached = true
                holds &= constant[field]
            end
            reached || continue
            holds ? push!(passed, call) : (others = true)
        end
        if others && !isempty(passed)
            params = get!(Dict{MixedParameter, Set{LLVM.CallInst}}, cf.mixed, f)
            union!(get!(Set{LLVM.CallInst}, params, (idx, key)), passed)
        end
    end
    return
end

# What the copies `copy_for_constant_callers!` makes in one compilation share: how many more
# instructions they may add (`-1` until the first), and which functions call themselves.
struct ConstantCallerCopies
    budget::Base.RefValue{Int}
    recursive::Dict{LLVM.Function, Bool}
end
ConstantCallerCopies() = ConstantCallerCopies(Ref(-1), Dict{LLVM.Function, Bool}())

# `f`, and if it calls itself, the functions it does that through: those it calls, at any
# distance, that call it again. Empty if one of them cannot be copied, because not every call of
# it is visible or Enzyme knows it by its name.
function recursion_group(cf::ConstantFields, f::LLVM.Function, recursive::Dict{LLVM.Function, Bool})::Vector{LLVM.Function}
    group = LLVM.Function[f]
    calls_itself(f, recursive) || return group
    for g in group
        constant_field_callee(cf, g) || return empty!(group)
        for call in recursive_calls(g)
            called = call.called_operand::LLVM.Function
            called in group || push!(group, called)
        end
    end
    return group
end

# Copies of the functions in `group` that call each other where the originals do.
function copy_together(group::Vector{LLVM.Function})::Vector{LLVM.Function}
    dups = LLVM.Function[]
    for f in group
        # Both functions stay in the module, so its debug information is copied too.
        dup = LLVM.clone(f; changes = LLVM.API.LLVMCloneFunctionChangeTypeGlobalChanges)
        dup.linkage = f.linkage
        push!(dups, dup)
    end
    for dup in dups, bb in dup.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        k = findfirst(==(inst.called_operand), group)
        k === nothing || (inst.called_function = dups[k])
    end
    return dups
end

# Give the calls that pass constant data to a function of `cf.mixed` a copy of it, one for each
# set of parameters and fields they pass it for. The other calls, or the first set if there are
# none, keep the function. libEnzyme differentiates a function once for each activity of its
# arguments anyway, so a copy for constant arguments adds no derivative. One for a slot passed
# by reference does, since the slot is active either way, in exchange for the copy of the array
# on every call. A function that calls itself is copied together with the functions it does that
# through (`recursion_group`), and the copies call each other. The copies are bounded as in
# `readonly_callee_copy!`. Returns whether one was made.
function copy_for_constant_callers!(mod::LLVM.Module, cf::ConstantFields, copies::ConstantCallerCopies)::Bool
    isempty(cf.mixed) && return false
    copied = false
    for f in collect(mod.functions)
        params = get(cf.mixed, f, nothing)
        params === nothing && continue
        together = recursion_group(cf, f, copies.recursive)
        isempty(together) && continue
        passed = collect(values(params))
        groups = Vector{Pair{BitVector, Vector{LLVM.CallInst}}}()
        for u in f.uses
            call = u.user::LLVM.CallInst
            # Where `f` calls itself, each copy calls itself too.
            call.parent.parent in together && continue
            pattern = BitVector(undef, length(passed))
            for (k, calls) in enumerate(passed)
                pattern[k] = call in calls
            end
            at = nothing
            for (g, group) in enumerate(groups)
                group.first == pattern && (at = g; break)
            end
            if at === nothing
                push!(groups, pattern => LLVM.CallInst[call])
            else
                push!(groups[at].second, call)
            end
        end
        kept = 1
        for (g, group) in enumerate(groups)
            any(group.first) || (kept = g; break)
        end
        for (g, group) in enumerate(groups)
            g == kept && continue
            if copies.budget[] < 0
                total = 0
                for h in mod.functions
                    total += instruction_count(h)
                end
                copies.budget[] = max(total, READONLY_COPY_FLOOR)
            end
            n = sum(instruction_count, together)
            n <= copies.budget[] || break
            copies.budget[] -= n
            dup = first(copy_together(together))
            for call in group.second
                call.called_function = dup
            end
            copied = true
        end
    end
    return copied
end

# Drop a field once one of its stores writes data that is not constant, or one of
# its loads is used unsafely, under the current assumptions. An unobserved field
# needs no shadow even when its stored object could otherwise hold derivatives.
# A custom rule that reads bytes holding data that is not constant receives its
# argument with a shadow, so the fields in those bytes are dropped too; the
# rule arguments refused so are returned. An argument split in two whose data can hold a
# derivative is refused when either operand is.
function settle_constant_fields!(
        cf::ConstantFields, rules::RuleRegions, accesses::FieldAccesses,
        dl::LLVM.DataLayout, enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Set{RuleArgument}
    rule_classes = Dict{RuleArgument, Set{ConstantField}}()
    # The other operand of an argument split in two whose data can hold a derivative.
    partners = Dict{RuleArgument, Int}()
    rule_observed = Set{ConstantField}()
    if !isempty(rules)
        offsets = rule_field_offsets(cf)
        for (key, regions) in rules
            classes = rule_region_classes(cf, offsets, regions)
            rule_classes[key] = classes
            union!(rule_observed, classes)
            call, i = key
            partner = custom_rule_partner(call.called_operand, i)
            partner isa Int && (partners[key] = partner)
        end
    end
    unobserved, rule_only = unobserved_fields(cf, rule_observed)
    refused = Set{RuleArgument}()
    shared = SharedPlaces(cf)
    changed = true
    while changed
        changed = false
        for (base, ss) in cf.stores
            for (st, off) in ss
                key = constant_field_key(cf, base, off)
                (key !== nothing && get(cf.constant, key, false)) || continue
                key in unobserved && continue
                val = st.operands[1]
                constant_field_data(cf, val, Set{LLVM.Value}()) && continue
                key in rule_only && literal_reference(val, enzyme_ctx) && continue
                note_mixed_callers!(cf, val)
                note_mixed_places!(cf, key, shared, accesses)
                cf.constant[key] = false
                changed = true
            end
        end
        changed && continue
        for (base, ls) in cf.loads
            for (ld, off) in ls
                key = constant_field_key(cf, base, off)
                (key !== nothing && get(cf.constant, key, false)) || continue
                key in unobserved && continue
                nguarded = length(cf.guarded)
                safe = constant_field_uses_safe(cf, ld, Set{LLVM.Value}(), key in cf.guarded)
                if !safe && !(key in cf.guarded)
                    # A pointer that is also stored into a guarded field may only be read.
                    push!(cf.guarded, key)
                    safe = constant_field_uses_safe(cf, ld, Set{LLVM.Value}(), true)
                end
                if !safe
                    cf.constant[key] = false
                    changed = true
                end
                # The loads of a field that became guarded have to be checked again.
                changed |= length(cf.guarded) != nguarded
            end
        end
        changed && continue
        for copy in keys(cf.copies)
            copy in cf.constant_copies || continue
            nguarded = length(cf.guarded)
            if !constant_copy_holds(cf, copy)
                delete!(cf.constant_copies, copy)
                changed = true
            end
            changed |= length(cf.guarded) != nguarded
        end
        changed && continue
        for (key, regions) in rules
            key in refused && continue
            # A `guarded` field may only be read, by the rule too.
            nguarded = length(cf.guarded)
            call, i = key
            ok = isdisjoint(rule_classes[key], cf.guarded) ?
                custom_rule_result_safe(cf, call, call.called_operand, i) :
                custom_rule_only_reads(cf, call.called_operand, i, Set{LLVM.Value}())
            changed |= length(cf.guarded) != nguarded
            seen = Set{LLVM.LoadInst}()
            for (root, lo, hi) in regions
                ok || break
                if !constant_rule_region(cf, root, lo, hi, accesses, dl, seen)
                    ok = false
                    break
                end
            end
            partner = get(partners, key, nothing)
            if ok && partner !== nothing
                # The rule receives both operands with one annotation.
                other = (call, partner)
                ok = haskey(rules, other) ? !(other in refused) :
                    constant_field_data(cf, constant_field_pointer(call.arguments[partner])[1], Set{LLVM.Value}())
            end
            ok && continue
            push!(refused, key)
            partner === nothing || (changed = true)
            for class in rule_classes[key]
                if get(cf.constant, class, false)
                    cf.constant[class] = false
                    changed = true
                end
            end
        end
    end
    return refused
end

function mark_constant_fields!(mod::LLVM.Module, primalf::LLVM.Function, @nospecialize(args_activity::Vector{API.CDIFFE_TYPE}), enzyme_ctx::Union{EnzymeContext, Nothing} = nothing)
    const_args = Set{LLVM.Value}()
    # A recursive call could pass active data where the outer call passes `Const`.
    if isempty(primalf.uses)
        for (p, act) in zip(primalf.parameters, args_activity)
            act == API.DFT_CONSTANT && push!(const_args, p)
        end
    end
    cf = ConstantFields(primalf, const_args, enzyme_ctx)
    if isempty(const_args)
        split_constant_merges!(mod, cf)
        return 0
    end
    restore_unaliased_operands!(mod, ConstantFields(primalf, const_args, enzyme_ctx))
    restore_equal_pointers!(mod, ConstantFields(primalf, const_args, enzyme_ctx))
    marked = tag_constant_fields!(mod, cf, enzyme_ctx)
    copies = ConstantCallerCopies()
    while copy_for_constant_callers!(mod, cf, copies)
        cf = ConstantFields(primalf, const_args, enzyme_ctx; repeated = true)
        marked += tag_constant_fields!(mod, cf, enzyme_ctx)
    end
    mark_constant_field_readers!(cf)
    # After the tags: this can clone and erase the accesses `cf` recorded, and a clone
    # keeps its tags.
    split_constant_merges!(mod, cf)
    return marked
end

# Record the fields of `mod` and their accesses in `cf`, with every field that could hold only
# constant data assumed to. Returns the accesses of each root, and the bytes custom rules read.
function record_constant_fields!(mod::LLVM.Module, cf::ConstantFields, enzyme_ctx::Union{EnzymeContext, Nothing})::Tuple{FieldAccesses, RuleRegions}
    for f in mod.functions
        isempty(f.blocks) && continue
        if f != cf.primalf && constant_field_callee(cf, f)
            for (i, p) in enumerate(f.parameters)
                isa(p.value_type, LLVM.PointerType) || continue
                constant_field_base!(cf, p)
                # Every call site must pass a pointer into a slot this pass follows.
                for u in f.uses
                    call = u.user::LLVM.CallInst
                    in_unreachable(cf, call) && continue
                    actual, off = constant_field_pointer(call.arguments[i])
                    if isa(actual, LLVM.Argument) || constant_field_root(actual, enzyme_ctx)
                        constant_field_base!(cf, actual)
                        add_constant_field_edge!(cf, actual, p, off)
                    elseif isa(actual, PointerMerge) && constant_field_merge_base!(cf, actual)
                        add_constant_field_edge!(cf, actual, p, off)
                    else
                        push!(cf.escaped, p)
                    end
                end
            end
        end
        has_reshape = false
        for bb in f.blocks, inst in bb.instructions
            constant_field_root(inst, enzyme_ctx) && constant_field_base!(cf, inst)
            reshape = reshaped_array(inst)
            has_reshape |= reshape !== nothing
            copy = something(array_copy(inst), reshape, Some(nothing))
            (copy === nothing || in_unreachable(cf, inst)) && continue
            cf.copies[inst] = copy
            push!(cf.constant_copies, inst)
            copy.memory === nothing || (cf.copy_parts[copy.memory] = inst)
            for write in copy.writes
                cf.copy_parts[write] = inst
            end
        end
        has_reshape && record_returned_reshape!(cf, f)
    end
    for base in collect(keys(cf.edges))
        constant_field_places(cf, base)
    end
    # Memory a base escapes to is reachable from every place of the base.
    for base in collect(cf.escaped)
        for (root, _) in constant_field_places(cf, base)
            push!(cf.escaped, root)
        end
    end

    # Map every access into the roots: one place per place of its base, all of them
    # in one class. Offsets are bytes into the root.
    accesses = FieldAccesses()
    zeroed = Dict{LLVM.Value, Vector{Tuple{Int, Int}}}()
    filled = Dict{LLVM.Value, Vector{Tuple{Int, Int}}}()
    for (base, ls) in cf.loads
        places = constant_field_places(cf, base)
        for (inst, off) in Iterators.flatten((ls, cf.stores[base]))
            first = nothing
            for (root, delta) in places
                field = (root, off + delta)
                get!(cf.field_parent, field, field)
                if first === nothing
                    first = field
                else
                    constant_field_union!(cf, first, field)
                end
                push!(get!(accesses, root, Tuple{LLVM.Instruction, Int}[]), (inst, off + delta))
            end
        end
        for (off, len) in cf.zeroed[base], (root, delta) in places
            push!(get!(zeroed, root, Tuple{Int, Int}[]), (off + delta, len))
        end
        for (off, len) in cf.filled[base], (root, delta) in places
            push!(get!(filled, root, Tuple{Int, Int}[]), (off + delta, len))
        end
    end
    copied = Dict{LLVM.Value, Vector{Tuple{Int, Int}}}()
    for (base, ranges) in cf.copied, (off, len) in ranges, (root, delta) in constant_field_places(cf, base)
        push!(get!(copied, root, Tuple{Int, Int}[]), (off + delta, len))
    end
    cf.copied = copied
    for field in collect(keys(cf.field_parent))
        field[1] in cf.escaped && push!(cf.escaped_fields, constant_field_find(cf, field))
    end
    dl = mod.datalayout
    # A `memcpy` can store anything into the bytes it covers, and can carry them anywhere.
    for (root, ranges) in copied, (inst, off) in get(accesses, root, Tuple{LLVM.Instruction, Int}[])
        ty = isa(inst, LLVM.LoadInst) ? inst.value_type : (inst.operands[1]).value_type
        for (start, len) in ranges
            start < off + Int(LLVM.storage_size(dl, ty)) && off < start + len || continue
            push!(cf.escaped_fields, constant_field_find(cf, (root, off)))
        end
    end

    # Candidate places: accesses of array pointers (`is_array_field_pointer`) at one offset of a root
    # that does not escape, with no other access overlapping it.
    candidates = Set{ConstantField}()
    for (root, acc) in accesses
        root in cf.escaped && continue
        fields = Dict{Int, Bool}()
        for (inst, off) in acc
            ty = isa(inst, LLVM.LoadInst) ? inst.value_type : (inst.operands[1]).value_type
            if is_array_field_pointer(ty)
                get!(fields, off, true)
            end
        end
        for (inst, off) in acc
            ty = isa(inst, LLVM.LoadInst) ? inst.value_type : (inst.operands[1]).value_type
            sz = Int(LLVM.storage_size(dl, ty))
            for (foff, ok) in fields
                ok || continue
                overlaps = off < foff + sizeof(Int) && foff < off + sz
                if overlaps && !(off == foff && is_array_field_pointer(ty))
                    fields[foff] = false
                end
            end
        end
        for (off, len) in get(zeroed, root, Tuple{Int, Int}[])
            for (foff, ok) in fields
                ok || continue
                overlaps = off < foff + sizeof(Int) && foff < off + len
                covers = off <= foff && foff + sizeof(Int) <= off + len
                if overlaps && !covers
                    fields[foff] = false
                end
            end
        end
        # What is not zero there is no reference.
        for (off, len) in get(filled, root, Tuple{Int, Int}[]), foff in keys(fields)
            off < foff + sizeof(Int) && foff < off + len && (fields[foff] = false)
        end
        for (foff, ok) in fields
            ok && push!(candidates, (root, foff))
        end
    end
    # A class is a candidate field when every place in it is.
    for field in collect(keys(cf.field_parent))
        class = constant_field_find(cf, field)
        if field in candidates && !(class in cf.escaped_fields)
            get!(cf.constant, class, true)
        else
            cf.constant[class] = false
        end
    end
    # What a slot whose addresses are merged holds had a copy before, or an error where it is
    # written, so it is held to the rules of a heap object as well.
    merged = Set{LLVM.Value}()
    for base in keys(cf.edges)
        isa(base, PointerMerge) || continue
        for (root, _) in constant_field_places(cf, base)
            push!(merged, root)
        end
    end
    for field in keys(cf.field_parent)
        (is_fresh_object(field[1]) || field[1] in merged) && push!(cf.guarded, constant_field_find(cf, field))
    end
    if cf.repeated
        # Only what no earlier proof tagged is new.
        proved = tagged_constant_fields(cf)
        for class in keys(cf.constant)
            class in proved || push!(cf.guarded, class)
        end
    end
    # The bytes each by-reference argument of a custom-rule call reads, in the roots.
    rules = RuleRegions()
    for (base, reads) in cf.rule_reads
        places = constant_field_places(cf, base)
        for (call, i, off, len) in reads
            regions = get!(rules, (call, i), Tuple{LLVM.Value, Int, Int}[])
            for (root, delta) in places
                push!(regions, (root, off + delta, off + delta + len))
            end
        end
    end
    record_field_loads!(cf, accesses, rules)
    return accesses, rules
end

# Record in `cf.field_loads` the loads of each field assumed constant so far, all of whose
# accesses are known, except where a custom rule reads the field by reference: the rule could
# write through the pointer it finds there.
function record_field_loads!(cf::ConstantFields, accesses::FieldAccesses, rules::RuleRegions)::Nothing
    for (class, constant) in cf.constant
        constant && (cf.field_loads[class] = LLVM.LoadInst[])
    end
    for regions in values(rules), (root, lo, hi) in regions
        for (_, off) in get(accesses, root, Tuple{LLVM.Instruction, Int}[])
            off < hi && lo < off + sizeof(Int) && delete!(cf.field_loads, constant_field_find(cf, (root, off)))
        end
    end
    for (base, loads) in cf.loads, (ld, off) in loads
        found = get(cf.field_loads, constant_field_key(cf, base, off), nothing)
        found === nothing || push!(found, ld)
    end
    return nothing
end

# Tell constant data from active data by where it comes from, whatever is done with it: of the
# fields and copies assumed constant (`fields`, `copies`), drop each field into which a store writes
# data that is not, and each copy of such data.
function settle_stored_data!(cf::ConstantFields, fields::Dict{ConstantField, Bool}, copies::Set{LLVM.Value})::Nothing
    copy!(cf.constant, fields)
    copy!(cf.constant_copies, copies)
    changed = true
    while changed
        changed = false
        for (base, ss) in cf.stores, (st, off) in ss
            key = constant_field_key(cf, base, off)
            (key !== nothing && get(cf.constant, key, false)) || continue
            constant_field_data(cf, st.operands[1], Set{LLVM.Value}()) && continue
            cf.constant[key] = false
            changed = true
        end
        for copy in copies
            (copy in cf.constant_copies && !constant_field_derived(cf, cf.copies[copy].source)) || continue
            delete!(cf.constant_copies, copy)
            changed = true
        end
    end
    return nothing
end

# Prove which fields only hold constant data and tag their accesses, adding to the tags of
# an earlier proof of the same module (`cf.repeated`). Returns how many loads it tagged.
function tag_constant_fields!(mod::LLVM.Module, cf::ConstantFields, enzyme_ctx::Union{EnzymeContext, Nothing})::Int
    accesses, rules = record_constant_fields!(mod, cf, enzyme_ctx)
    dl = mod.datalayout
    # A greatest fixpoint.
    refused = settle_constant_fields!(cf, rules, accesses, dl, enzyme_ctx)

    marked = 0
    for (base, ls) in cf.loads
        for (ld, off) in ls
            constant_field_is_constant(cf, base, off) || continue
            md = ld.metadata
            haskey(md, "enzyme_inactive") && continue
            md["enzyme_inactive"] = inactive_md(INACTIVE_CONSTANT_FIELD)
            marked += 1
        end
    end
    for (base, ss) in cf.stores
        for (st, off) in ss
            constant_field_is_constant(cf, base, off) || continue
            st.metadata[CONSTANT_FIELD_STORE] = MDNode(LLVM.Metadata[MDString(CONSTANT_CHECKED_STORE)])
        end
    end
    # libEnzyme takes new memory for active where the program fills it itself.
    for copy in cf.constant_copies
        for alloc in (copy, cf.copies[copy].memory)
            alloc === nothing && continue
            md = (alloc::LLVM.CallInst).metadata
            haskey(md, "enzyme_inactive") || (md["enzyme_inactive"] = inactive_md(INACTIVE_CONSTANT_FIELD))
        end
        if reshaped_array(copy) !== nothing
            tag_reshape_source!(copy, public_runtime_name(called_function_name(copy)) == "jl_reshape_array" ? 2 : 1)
        end
    end
    # Only the result is constant. The helper itself may also update active data.
    for (copy, callers) in cf.reshape_results
        copy in cf.constant_copies || continue
        tag_returned_reshape_source!(callers, cf.copies[copy].source)
        for caller in callers
            md = caller.metadata
            haskey(md, "enzyme_inactive_val") || (md["enzyme_inactive_val"] = inactive_md(INACTIVE_CONSTANT_FIELD))
        end
    end
    # The custom-rule arguments whose bytes hold only constant data: the rule receives
    # them as `Const` (`constant_rule_argument`). One split in two is tagged at its roots.
    rule_args = Dict{LLVM.CallInst, Vector{Int}}()
    for (call, i) in keys(rules)
        partner = custom_rule_partner(call.called_operand, i)
        tagged = partner isa Int ? max(i, partner) : i
        (call, i) in refused && !(cf.repeated && constant_rule_argument(call, tagged)) && continue
        push!(get!(rule_args, call, Int[]), tagged)
    end
    for (call, idxs) in rule_args
        unique!(sort!(idxs))
        call.metadata[CONSTANT_RULE_ARGS] = MDNode(LLVM.Metadata[MDString(string(i)) for i in idxs])
    end
    if cf.repeated
        # A tag of an earlier proof holds even where its field did not pass again beside
        # a new one, and `split_constant_merges!` has to split the merges it relied on.
        for class in tagged_constant_fields(cf)
            cf.constant[class] = true
        end
    end
    return marked
end

# The classes with a load tagged as constant.
function tagged_constant_fields(cf::ConstantFields)::Set{ConstantField}
    tagged = Set{ConstantField}()
    for (base, ls) in cf.loads, (ld, off) in ls
        is_constant_field_load(ld) || continue
        key = constant_field_key(cf, base, off)
        key === nothing || push!(tagged, key)
    end
    return tagged
end
