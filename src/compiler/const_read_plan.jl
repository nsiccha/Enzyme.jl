# The premise of `ConstArgsDisjoint` (see const_args_disjoint.jl), that a differentiable pointer
# cannot reach memory of constant origin, holds
# only where activity analysis decides alone. A mixed-activity site that the handler in
# `julia_error` resolves instead of raising, such as `flag ? h.b : z` merging a vector a `Const`
# argument holds with a `Duplicated` one (`constant_argument_data`), is an active value that may
# be the inactive operand at run time: active data written through it lands in the `Const`
# argument's memory, behind any read libEnzyme took the write not to overwrite. The check before
# the call cannot see that, since the arguments are disjoint. So the handler marks the module
# (`record_mixed_activity!`), and `_thunk` compiles the ordinary derivative in place of one
# whose caching relied on the premise in a marked module (`relied_beside_mixed_activity`).
#
# A site needs the mark only where the active value can be memory that existed when the function
# was called and something writes through it (`exposes_written_memory`). Most sites the handler
# resolves are not, as a non-allocating model's kernel shows, whose 103 sites all were not:
# - a store into a field whose every load is inactive (`CONSTANT_FIELD_STORE`), or of a tape
#   member nothing reads: the handler gives these the primal before it marks anything;
# - an inactive operand that holds no pointer, or is an array the function allocated whose
#   elements hold no references, such as `zeros(n)` merged with an active vector: that memory did
#   not exist at the call, and libEnzyme never takes it for memory of constant origin;
# - a merge whose result is only read, such as `cond ? computed : h.b` summed in a loop, or a store
#   of the inactive value into a stack slot whose every load is only read, as `copyto!(dest, src)`
#   builds the `SubArray` it passes to `copyto_unaliased!`: nothing at all is written through it.
#
# Enzyme's own rule for `reshape` on Julia 1.11+ breaks the premise as well: it gives the array it
# makes of a constant one a shadow of its own, so what is written through that array counts as
# differentiable and lands in the memory of the constant one (`record_reshaped_constant!`). So do what a
# function only known at run time returns (`record_unknown_result!`), the array that `unsafe_wrap` puts
# around constant data and an array fetched from a constant list (`record_active_from_constant!`).
function record_mixed_activity!(
        B::LLVM.IRBuilder, @nospecialize(val::LLVM.Value), @nospecialize(data2::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )
    mod = LLVM.parent(LLVM.parent(LLVM.insert_block(B)))
    needs_mixed_activity_mark(mod) || return nothing
    exposes_written_memory(val, data2, enzyme_ctx) && mark_mixed_activity!(mod)
    return nothing
end

needs_mixed_activity_mark(mod::LLVM.Module)::Bool =
    haskey(LLVM.flags(mod), "enzyme_const_args_disjoint") && !haskey(LLVM.flags(mod), "enzyme_mixed_activity")

function mark_mixed_activity!(mod::LLVM.Module)::Nothing
    LLVM.flags(mod)["enzyme_mixed_activity", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
end

# Mark the module (`record_mixed_activity!`) if `call`, a call of `reshape` that Enzyme's own rule
# differentiates, makes an active array of a constant one that existed when the function was called, and
# something writes through it.
function record_reshaped_constant!(call::LLVM.CallInst, gutils::GradientUtils)::Nothing
    needs_constant_result_mark(call, gutils) || return nothing
    enzyme_ctx = enzyme_context()
    for source in call.arguments
        ty = source.value_type
        # The other argument, the size, is no Julia object.
        (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked && is_constant_value(gutils, source)) || continue
        fresh_reference_free_array(source, enzyme_ctx, Set{LLVM.Value}()) && continue
        return mark_constant_result!(call, enzyme_ctx)
    end
    return nothing
end

# The same for `call`, a call of a function that is only known at run time: it may return one of its
# arguments, or an array that shares memory with one, as `h.f(a)` does where the field `f` holds `vec`.
function record_unknown_result!(call::LLVM.CallInst, gutils::GradientUtils)::Nothing
    needs_constant_result_mark(call, gutils) || return nothing
    enzyme_ctx = enzyme_context()
    for source in call.arguments
        (may_lead_to_numbers(source, enzyme_ctx) && is_constant_value(gutils, source)) || continue
        fresh_reference_free_array(source, enzyme_ctx, Set{LLVM.Value}()) && continue
        return mark_constant_result!(call, enzyme_ctx)
    end
    return nothing
end

# The same for `call`, which makes an active array of the constant `source`: `unsafe_wrap` puts one around
# constant data (`jl_ptr_to_array`), and the element of a constant list may be a constant array
# (`ELEMENT_CALLS`). The rules of both give it a shadow of zeros.
function record_active_from_constant!(
        call::LLVM.CallInst, @nospecialize(source::LLVM.Value), gutils::GradientUtils,
    )::Nothing
    needs_constant_result_mark(call, gutils) || return nothing
    is_constant_value(gutils, source) && mark_constant_result!(call, enzyme_context())
    return nothing
end

needs_constant_result_mark(call::LLVM.CallInst, gutils::GradientUtils)::Bool =
    needs_mixed_activity_mark(LLVM.parent(LLVM.parent(LLVM.parent(call)))) && !is_constant_value(gutils, call)

# Mark the module if something writes through the active array that `call` made of a constant one.
function mark_constant_result!(call::LLVM.CallInst, enzyme_ctx::EnzymeContext)::Nothing
    mod = LLVM.parent(LLVM.parent(LLVM.parent(call)))
    walk = MixedSiteWalk(mod, enzyme_ctx)
    if !only_read(call, Set{LLVM.Value}(), walk)
        mark_mixed_activity!(mod)
    elseif walk.returned || walk.filled
        # A caller in another module, which shares the derivative of this function, may write through it.
        mark_reshaped_constant_left!(mod)
    end
    return nothing
end

# Whether `v`, an argument of a call, is a Julia object from which one may reach an array of numbers.
function may_lead_to_numbers(@nospecialize(v::LLVM.Value), enzyme_ctx::EnzymeContext)::Bool
    ty = v.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || return false
    legal, T, byref = abs_typeof(v, enzyme_ctx, true)
    return !legal || leads_to_numbers(T)
end

# Note that a function in `mod` hands such an array to its callers, which only read it there.
function mark_reshaped_constant_left!(mod::LLVM.Module)::Nothing
    haskey(LLVM.flags(mod), "enzyme_reshaped_constant_left") && return nothing
    LLVM.flags(mod)["enzyme_reshaped_constant_left", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
end

# Whether something writes through an array that a call in `fn`, or in a function it calls, makes or fetches
# in one of the ways that the functions above mark (`may_return_constant`), of whatever array.
function writes_reshaped(fn::LLVM.Function, enzyme_ctx::EnzymeContext)::Bool
    mod = LLVM.parent(fn)
    seen = Set{LLVM.Function}((fn,))
    todo = LLVM.Function[fn]
    while !isempty(todo)
        for bb in pop!(todo).blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) || continue
            called = inst.called_operand
            isa(called, LLVM.Function) || continue
            if may_return_constant(inst)
                only_read(inst, Set{LLVM.Value}(), MixedSiteWalk(mod, enzyme_ctx)) || return true
            elseif !isempty(called.blocks) && !(called in seen)
                push!(seen, called)
                push!(todo, called)
            end
        end
    end
    return false
end

function may_return_constant(call::LLVM.CallInst)::Bool
    calls_reshape(call) && return true
    dynamic_call_operands(call) === nothing || return true
    name = public_runtime_name(called_function_name(call))
    return name in ARRAY_WRAPS || name in ELEMENT_CALLS
end

# How many uses `only_read` and `slot_loads!` follow for one site before they answer that the
# site may expose written memory.
const MIXED_SITE_USE_BUDGET = 4096

# The state of the walk from one mixed-activity site: how many more uses it may follow, the
# module and the context that gives Julia types (`abs_typeof`), and, for each function in
# which it meets a call that never returns, whether the module may catch what that call
# throws (`exception_may_be_caught`).
mutable struct MixedSiteWalk
    budget::Int
    const mod::LLVM.Module
    const enzyme_ctx::Union{EnzymeContext, Nothing}
    const caught::Dict{LLVM.Function, Bool}
    # Whether the walk went on in the callers of a function: with what it returns, or with memory for
    # that which it got from them.
    returned::Bool
    filled::Bool
end
MixedSiteWalk(budget::Int, mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing}, caught::Dict{LLVM.Function, Bool}) =
    MixedSiteWalk(budget, mod, enzyme_ctx, caught, false, false)
MixedSiteWalk(mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing} = nothing) =
    MixedSiteWalk(MIXED_SITE_USE_BUDGET, mod, enzyme_ctx, Dict{LLVM.Function, Bool}())

# Whether `call` ends the run of the function: it never returns, and nothing in the module
# catches what it throws and goes on. What it is passed, such as what a bounds check boxes
# into the error it throws, then reaches no code that runs later, and a derivative that
# completes never took that path.
function ends_primal(call::LLVM.CallInst, walk::MixedSiteWalk)::Bool
    never_returns(call) || return false
    return uncaught_exception(call.parent.parent, walk)
end

function uncaught_exception(fn::LLVM.Function, walk::MixedSiteWalk)::Bool
    caught = get(walk.caught, fn, nothing)
    if caught === nothing
        caught = exception_may_be_caught(fn, walk.mod)
        walk.caught[fn] = caught
    end
    return !caught
end

# Whether an exception raised in `fn` may be caught by a handler that then goes on
# (`resumes_after_exception`) in `fn` or in a function that calls it, directly or through
# others: only those are on the stack when it is raised. libEnzyme's copy of a function it
# differentiates, `preprocess_<name>`, stands for `<name>` and has its callers. A function
# whose address is taken may be called from anywhere, so then any handler of the module counts.
function exception_may_be_caught(fn::LLVM.Function, mod::LLVM.Module)::Bool
    seen = Set{LLVM.Function}()
    todo = LLVM.Function[fn]
    while !isempty(todo)
        f = pop!(todo)
        f in seen && continue
        push!(seen, f)
        resumes_after_exception(f) && return true
        push_callers!(todo, f) || return module_resumes_after_exception(mod)
        name = LLVM.name(f)
        if startswith(name, "preprocess_")
            original = chop(name; head = length("preprocess_"), tail = 0)
            fns = LLVM.functions(mod)
            haskey(fns, original) && push!(todo, fns[original])
        end
    end
    return false
end

# Whether `v` is one of `values`. `any` over an `AbstractVector` is a reduction, which a package
# that adds numbers (CommonWorldInvalidations) invalidates.
function is_among(@nospecialize(v::LLVM.Value), values)::Bool
    for value in values
        value == v && return true
    end
    return false
end

# Push onto `todo` the functions that call `f`, directly or through a cast of it; false if `f`
# is used otherwise.
function push_callers!(todo::Vector{LLVM.Function}, @nospecialize(f::LLVM.Value))::Bool
    for u in LLVM.uses(f)
        user = LLVM.user(u)
        if isa(user, LLVM.CallInst) && LLVM.called_operand(user) == f
            is_among(f, LLVM.arguments(user)) && return false
            push!(todo, LLVM.parent(LLVM.parent(user)))
        elseif isa(user, LLVM.ConstantExpr) &&
                LLVM.API.LLVMGetConstOpcode(user) in (LLVM.API.LLVMBitCast, LLVM.API.LLVMAddrSpaceCast)
            push_callers!(todo, user) || return false
        else
            return false
        end
    end
    return true
end

function module_resumes_after_exception(mod::LLVM.Module)::Bool
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        resumes_after_exception(fn) && return true
    end
    return false
end

const EXCEPTION_HANDLER_PUSHES = ("jl_enter_handler", "ijl_enter_handler")
const EXCEPTION_HANDLER_ENTRIES = (
    "julia.except_enter", "jl_setjmp", "ijl_setjmp", "__sigsetjmp", "sigsetjmp", "_setjmp", "setjmp",
)

# Whether `fn` enters an exception handler from which it may go on as if nothing had been
# thrown: the code that runs when the entry (`julia.except_enter`, a `setjmp`, or another
# `returns_twice` call) returns nonzero can reach a `ret`. A handler whose catch block only
# cleans up and rethrows, as Julia's `try ... finally` does, stops no exception. An entry
# whose catch block is not found counts as one that goes on, as does a handler pushed
# without an entry (`catches_exceptions` names the calls).
function resumes_after_exception(fn::LLVM.Function)::Bool
    entries = 0
    pushes = 0
    for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        isa(inst, LLVM.CallInst) || continue
        callee = LLVM.called_operand(inst)
        isa(callee, LLVM.Function) || continue
        nm = LLVM.name(callee)
        if nm in EXCEPTION_HANDLER_PUSHES
            pushes += 1
        elseif nm in EXCEPTION_HANDLER_ENTRIES || haskey(callee.function_attributes, :returns_twice)
            entries += 1
            catch_block_resumes(inst) && return true
        end
    end
    return pushes > 0 && entries == 0
end

# Whether the code that runs when the handler entry `entry` returns nonzero, which a
# comparison with zero sends to a block of its own, can reach a `ret`.
function catch_block_resumes(entry::LLVM.CallInst)::Bool
    found = false
    for u in LLVM.uses(entry)
        cmp = LLVM.user(u)
        isa(cmp, LLVM.ICmpInst) || return true
        pred = LLVM.predicate(cmp)
        (pred == LLVM.API.LLVMIntEQ || pred == LLVM.API.LLVMIntNE) || return true
        ops = LLVM.operands(cmp)
        zero = ops[1] == entry ? ops[2] : ops[1]
        (isa(zero, LLVM.ConstantInt) && convert(Int, zero) == 0) || return true
        for cu in LLVM.uses(cmp)
            br = LLVM.user(cu)
            (isa(br, LLVM.BrInst) && LLVM.isconditional(br)) || return true
            succs = LLVM.successors(br)
            # A nonzero entry makes `eq` false and `ne` true.
            reaches_return(pred == LLVM.API.LLVMIntEQ ? succs[2] : succs[1]) && return true
            found = true
        end
    end
    return !found
end

function reaches_return(bb::LLVM.BasicBlock)::Bool
    seen = Set{LLVM.BasicBlock}()
    todo = LLVM.BasicBlock[bb]
    while !isempty(todo)
        b = pop!(todo)
        b in seen && continue
        push!(seen, b)
        term = LLVM.terminator(b)
        # A derivative that libEnzyme is still building has blocks without an end: they can go anywhere.
        term === nothing && return true
        isa(term, LLVM.RetInst) && return true
        for succ in LLVM.successors(term)
            push!(todo, succ)
        end
    end
    return false
end

# Whether the mixed-activity site `val` (a phi, select or store of the original function) can
# make an active value point to memory that existed at the call and that something writes
# through, when its inactive operand `data2` is that value at run time.
function exposes_written_memory(
        @nospecialize(val::LLVM.Value), @nospecialize(data2::LLVM.Value),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Bool
    holds_pointer(data2.value_type) || return false
    fresh_reference_free_array(data2, enzyme_ctx, Set{LLVM.Value}()) && return false
    seen = Set{LLVM.Value}()
    walk = MixedSiteWalk(LLVM.parent(LLVM.parent(LLVM.parent(val))), enzyme_ctx)
    # What the function returns, a caller in another module may write through (`MixedSiteWalk.returned`).
    if isa(val, LLVM.PHIInst) || isa(val, LLVM.SelectInst)
        return !only_read(val, seen, walk) || walk.returned
    elseif isa(val, LLVM.StoreInst) && val.operands[1] == data2
        return !slot_only_read(val.operands[2], seen, walk) || walk.returned
    end
    return true
end

holds_pointer(@nospecialize(ty::LLVM.LLVMType))::Bool = false
holds_pointer(::LLVM.PointerType)::Bool = true
holds_pointer(ty::LLVM.ArrayType)::Bool = holds_pointer(read_plan_array_eltype(ty))
holds_pointer(ty::LLVM.VectorType)::Bool = holds_pointer(ty.element_type)
function holds_pointer(ty::LLVM.StructType)::Bool
    for el in LLVM.elements(ty)
        holds_pointer(el) && return true
    end
    return false
end

# Whether `v` is, through casts, phis and selects, an array the function allocated with its own
# element storage (`fresh_array_allocation`), whose elements hold no references: no memory it
# reaches existed when the function was called.
function fresh_reference_free_array(
        @nospecialize(v::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, seen::Set{LLVM.Value}
    )::Bool
    while isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst)
        v = v.operands[1]
    end
    v in seen && return true
    push!(seen, v)
    if isa(v, LLVM.PHIInst)
        for (x, _) in v.incoming
            fresh_reference_free_array(x, enzyme_ctx, seen) || return false
        end
        return true
    elseif isa(v, LLVM.SelectInst)
        return fresh_reference_free_array(v.operands[2], enzyme_ctx, seen) &&
            fresh_reference_free_array(v.operands[3], enzyme_ctx, seen)
    end
    legal, TT, _ = abs_typeof(v, enzyme_ctx, true)
    (legal && is_array_type(TT) && isbitstype(eltype(TT))) || return false
    return fresh_array_allocation(v, TT, enzyme_ctx) !== nothing
end

# Whether nothing writes through `v`, a value that holds a pointer, through a pointer derived
# from it, or through a pointer read from memory it reaches: every use reads, compares, or passes
# it to code that does only that. A use that cannot be followed answers no.
function only_read(@nospecialize(v::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    v in seen && return true
    push!(seen, v)
    for u in v.uses
        (walk.budget -= 1) < 0 && return false
        user = u.user
        isa(user, LLVM.Instruction) || return false
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                isa(user, LLVM.GetElementPtrInst) || isa(user, LLVM.PHIInst) ||
                isa(user, LLVM.SelectInst) || isa(user, LLVM.ExtractValueInst) ||
                isa(user, LLVM.InsertValueInst)
            only_read(user, seen, walk)
        elseif isa(user, LLVM.LoadInst)
            !holds_pointer(user.value_type) || only_read(user, seen, walk)
        elseif isa(user, LLVM.StoreInst)
            # A store through `v` writes; one of `v` must go to a stack slot that is only read.
            user.operands[2] != v && slot_only_read(user.operands[2], seen, walk)
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}())
        elseif isa(user, LLVM.CallInst)
            call_only_reads(user, v, seen, walk)
        elseif isa(user, LLVM.RetInst)
            result_only_read(LLVM.parent(LLVM.parent(user)), seen, walk)
        else
            false
        end
        ok || return false
    end
    return true
end

# Whether what `fn` returns is `only_read` by all that call it.
function result_only_read(fn::LLVM.Function, seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    walk.returned = true
    calls = LLVM.CallInst[]
    direct_call_sites!(calls, fn, walk.mod) || return false
    for call in calls
        only_read(call, seen, walk) || return false
    end
    return true
end

function call_only_reads(
        call::LLVM.CallInst, @nospecialize(v::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk
    )::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && callee != v) || return false
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return true
    end
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        args = call.arguments
        if args[2] == v && args[1] != v && args[3] != v &&
                walk.enzyme_ctx !== nothing && is_pointerfree_copy(call, walk.enzyme_ctx)
            return true
        end
        return false
    end
    nm = callee.name
    names_slot_mark(nm) && return true
    (nm == "julia.write_barrier" || nm == "llvm.julia.gc_preserve_begin" || nm == "llvm.julia.gc_preserve_end") && return true
    nm in OBJECT_ID_FUNCTIONS && return true
    # The same object, or the address of its data.
    (nm in DATA_ADDRESS_CALLS || nm == "julia.pointer_from_objref") && return only_read(call, seen, walk)
    nm == DISTANCE_FROM_START && return true
    # libEnzyme never takes a write in a call it does not differentiate to leave memory of
    # constant origin alone, and the pointer does not outlive the call.
    inactive_call_arguments(call, v) && return true
    blas_read_arguments(call, v) && return true
    ends_primal(call, walk) && return true
    # An array of the same data. What its rule reads of `v` it does not write.
    calls_reshape(call) && return only_read(call, seen, walk)
    # A runtime call that writes nothing its arguments refer to, such as `copy`'s
    # `jl_array_copy`. A copy of elements that hold no references shares no memory with
    # `v`; otherwise what it returns may point where `v` does, and is followed.
    if is_nonwriting_runtime_call(call)
        walk.enzyme_ctx !== nothing && is_pointerfree_runtime_copy(call, v, walk.enzyme_ctx) && return true
        return only_read(call, seen, walk)
    end
    (isempty(callee.blocks) || LLVM.isvararg(LLVM.function_type(callee))) && return false
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == v || continue
        only_read(params[i], seen, walk) || return false
    end
    return true
end

# Collect every direct call to `fn` (and, for libEnzyme's `preprocess_<name>` clone, to `<name>`),
# returning `false` if any use takes the function's address or passes it as an argument.
function direct_call_sites!(calls::Vector{LLVM.CallInst}, fn::LLVM.Function, mod::LLVM.Module)::Bool
    function collect_uses!(@nospecialize(v::LLVM.Value))::Bool
        for u in LLVM.uses(v)
            user = LLVM.user(u)
            if isa(user, LLVM.CallInst) && LLVM.called_operand(user) == v
                any(Base.Fix1(==, v), LLVM.arguments(user)) && return false
                push!(calls, user)
            elseif isa(user, LLVM.ConstantExpr) &&
                    LLVM.API.LLVMGetConstOpcode(user) in (LLVM.API.LLVMBitCast, LLVM.API.LLVMAddrSpaceCast)
                collect_uses!(user) || return false
            else
                return false
            end
        end
        return true
    end
    collect_uses!(fn) || return false
    name = LLVM.name(fn)
    if startswith(name, "preprocess_")
        original = chop(name; head = length("preprocess_"), tail = 0)
        fns = LLVM.functions(mod)
        if haskey(fns, original)
            orig = fns[original]
            length(orig.parameters) == length(fn.parameters) || return false
            collect_uses!(orig) || return false
        end
    end
    return !isempty(calls)
end

# Whether every load that can read the slot field `ptr` points to is `only_read`: a constant
# offset into an `alloca`, into an object the function allocates (Enzyme.jl moves a stack
# slot that holds references to the heap, `julia.gc_alloc_obj`), or into an `sret`/`return_roots`
# slot parameter passed by every direct caller, followed into internal callees.
function slot_only_read(@nospecialize(ptr::LLVM.Value), seen::Set{LLVM.Value}, walk::MixedSiteWalk)::Bool
    return slot_only_read_at(ptr, 0, seen, Set{Tuple{LLVM.Value, Int}}(), walk)
end

function slot_only_read_at(
        @nospecialize(ptr::LLVM.Value), extra_off::Int, seen::Set{LLVM.Value},
        slot_seen::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk,
    )::Bool
    base, off = constant_field_pointer(ptr)
    field = off + extra_off
    (base, field) in slot_seen && return true
    push!(slot_seen, (base, field))
    if isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS
        dl = LLVM.datalayout(LLVM.parent(LLVM.parent(LLVM.parent(base))))
        loads = Tuple{LLVM.LoadInst, Int}[]
        slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), walk, dl) || return false
        for (ld, _) in loads
            only_read(ld, seen, walk) || return false
        end
        return true
    elseif isa(base, LLVM.Argument)
        fn = LLVM.parent(base)
        dl = LLVM.datalayout(LLVM.parent(fn))
        loads = Tuple{LLVM.LoadInst, Int}[]
        slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), walk, dl) || return false
        for (ld, _) in loads
            only_read(ld, seen, walk) || return false
        end
        arg_idx = 0
        for (i, prm) in enumerate(fn.parameters)
            if prm == base
                arg_idx = i
                break
            end
        end
        arg_idx == 0 && return false
        walk.filled = true
        calls = LLVM.CallInst[]
        direct_call_sites!(calls, fn, walk.mod) || return false
        for call in calls
            arg_idx <= length(call.arguments) || return false
            slot_only_read_at(call.arguments[arg_idx], field, seen, slot_seen, walk) || return false
        end
        return true
    end
    return false
end

# Collect into `loads` every `(load, offset)` through `ptr`, which points `offset` bytes into a
# stack slot, that overlaps `[field, field + sz)`. False if the slot's memory can be read
# otherwise: its address stored, or passed where it cannot be followed.
function slot_loads!(
        loads::Vector{Tuple{LLVM.LoadInst, Int}}, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int,
        visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk, dl::LLVM.DataLayout;
        sz::Int = sizeof(Ptr{Cvoid}), stop_on_custom::Bool = false,
    )::Bool
    (ptr, offset) in visited && return true
    push!(visited, (ptr, offset))
    for u in ptr.uses
        (walk.budget -= 1) < 0 && return false
        user = u.user
        isa(user, LLVM.Instruction) || return false
        ok = if isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst)
            slot_loads!(loads, user, field, offset, visited, walk, dl; sz, stop_on_custom)
        elseif isa(user, LLVM.GetElementPtrInst) && user.operands[1] == ptr
            off = constant_gep_offset(user)
            off !== nothing && slot_loads!(loads, user, field, offset + off, visited, walk, dl; sz, stop_on_custom)
        elseif isa(user, LLVM.LoadInst)
            lsz = Int(LLVM.storage_size(dl, user.value_type))
            offset < field + sz && field < offset + lsz && push!(loads, (user, offset))
            true
        elseif isa(user, LLVM.StoreInst)
            # A write into the slot is fine; its address stored anywhere is not.
            user.operands[1] != ptr
        elseif isa(user, LLVM.ICmpInst)
            true
        elseif isa(user, LLVM.CallInst)
            slot_call_loads!(loads, user, ptr, field, offset, visited, walk, dl; sz, stop_on_custom)
        else
            false
        end
        ok || return false
    end
    return true
end

function slot_call_loads!(
        loads::Vector{Tuple{LLVM.LoadInst, Int}}, call::LLVM.CallInst, @nospecialize(ptr::LLVM.Value),
        field::Int, offset::Int, visited::Set{Tuple{LLVM.Value, Int}}, walk::MixedSiteWalk,
        dl::LLVM.DataLayout; sz::Int = sizeof(Ptr{Cvoid}), stop_on_custom::Bool = false,
    )::Bool
    callee = call.called_operand
    (isa(callee, LLVM.Function) && callee != ptr) || return false
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return true
    end
    # Julia 1.12 zeroes the roots array of a by-reference argument first.
    if intr == LLVM.Intrinsic("llvm.memset").id
        args = call.arguments
        return args[1] == ptr && args[2] != ptr && args[3] != ptr
    end
    # Julia's `throw_boundserror` copies the index tuple it is passed out of the slot.
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        return slot_transfer_skips_range(call.arguments, ptr, field, sz, offset)
    end
    nm = callee.name
    nm in OBJECT_ID_FUNCTIONS && return true
    # What libEnzyme makes of a slot before differentiating (as `constant_slot_load` reads
    # it): renamed lifetime markers, and for a slot it moves to the heap a write barrier per
    # pointer stored into it and a call that zeroes it (`enzyme_zerostack`), none of which
    # reads a field.
    names_slot_mark(nm) && return true
    if nm == "julia.write_barrier"
        # The slot as the parent of a store; as a stored child it escapes.
        args = call.arguments
        return args[1] == ptr && !any(Base.Fix1(==, ptr), @view args[2:end])
    end
    if haskey(call.metadata, "enzyme_zerostack")
        args = call.arguments
        return args[1] == ptr && args[2] != ptr && args[3] != ptr
    end
    ends_primal(call, walk) && return true
    # For a plan, what such a call moves counts where the function stores or reads it.
    stop_on_custom && only_moves(callee) && return true
    stop_on_custom && custom_rule_callee(callee) && return false
    (isempty(callee.blocks) || LLVM.isvararg(LLVM.function_type(callee))) && return false
    # The callee reads the slot through the parameter that receives it, `offset` bytes in.
    params = callee.parameters
    for (i, arg) in enumerate(call.arguments)
        arg == ptr || continue
        slot_loads!(loads, params[i], field, offset, visited, walk, dl; sz, stop_on_custom) || return false
    end
    return true
end

# Whether a memcpy or memmove with arguments `args` (destination, source, length) leaves the
# range `[field, field + sz)` unread, where `ptr` points `offset` bytes into the slot: a copy
# into the slot writes it, as a store does; a copy out of it must have a constant length and
# copy no byte of the range, so what the range holds goes nowhere else.
function slot_transfer_skips_range(
        args::LLVM.CallArgumentSet, @nospecialize(ptr::LLVM.Value), field::Int, sz::Int, offset::Int,
    )::Bool
    dst, src, len = args[1], args[2], args[3]
    len == ptr && return false
    src == ptr || return dst == ptr
    dst == ptr && return false
    isa(len, LLVM.ConstantInt) || return false
    n = convert(Int, len)
    return !(offset < field + sz && field < offset + n)
end

slot_transfer_skips_field(
    args::LLVM.CallArgumentSet, @nospecialize(ptr::LLVM.Value), field::Int, offset::Int,
)::Bool = slot_transfer_skips_range(args, ptr, field, sizeof(Ptr{Cvoid}), offset)

relied_beside_mixed_activity(mod::LLVM.Module) =
    haskey(LLVM.flags(mod), "enzyme_const_origin_relied") &&
    haskey(LLVM.flags(mod), "enzyme_mixed_activity")

# Marks `mod`'s derivative as right only for calls whose `Const` arguments share no memory
# with the other arguments (module flag `enzyme_const_origin_relied`), as libEnzyme does when
# a caching decision of its own relies on that: `_link` then keeps the check `autodiff` makes
# before each call.
function record_const_origin_reliance!(mod::LLVM.Module)
    haskey(LLVM.flags(mod), "enzyme_const_origin_relied") && return nothing
    LLVM.flags(mod)["enzyme_const_origin_relied", LLVM.API.LLVMModuleFlagBehaviorWarning] =
        LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
    return nothing
end

# `job` without `ConstArgsDisjoint`: the ordinary derivative.
function without_const_args_disjoint(@nospecialize(job::CompilerJob))
    p = job.config.params
    params = EnzymeCompilerParams(
        p.params, p.TT, p.mode, p.width, p.rt, p.run_enzyme, p.abiwrap, p.modifiedBetween,
        p.returnPrimal, p.shadowInit, p.expectedTapeType, p.ABI, p.err_if_func_written,
        p.runtimeActivity, p.strongZero, p.atomicAdd, false, p.byPointerArguments,
    )
    return CompilerJob(job.source, CompilerConfig(job.config; params), job.world)
end

# ---- Compile-time read planner ----

mutable struct BuildReadNode
    all::Bool
    used::Bool
    any_ptrint::Bool
    ptrints::Set{Int}
    children::Dict{Int, BuildReadNode}
    elements::Union{Nothing, BuildReadNode}
    written::Bool
end
BuildReadNode() = BuildReadNode(false, false, false, Set{Int}(), Dict{Int, BuildReadNode}(), nothing, false)

function read_plan_empty(n::BuildReadNode)::Bool
    return !n.all && !n.used && !n.written && !n.any_ptrint && isempty(n.ptrints) &&
        isempty(n.children) && n.elements === nothing
end

mutable struct ReadPlanner
    const dl::LLVM.DataLayout
    const walk::MixedSiteWalk
    const summaries::Dict{Tuple{LLVM.Function, Int}, BuildReadNode}
    const active::Set{Tuple{LLVM.Function, Int}}
    const seen::Set{Tuple{LLVM.Value, BuildReadNode, Int}}
    budget::Int
    nodes::Int
end

# A planner for one question.
ReadPlanner(
    mod::LLVM.Module, enzyme_ctx::Union{EnzymeContext, Nothing}, caught::Dict{LLVM.Function, Bool} = Dict{LLVM.Function, Bool}(),
) = ReadPlanner(
    mod.datalayout, MixedSiteWalk(READ_PLAN_MAX_STEPS, mod, enzyme_ctx, caught),
    Dict{Tuple{LLVM.Function, Int}, BuildReadNode}(), Set{Tuple{LLVM.Function, Int}}(),
    Set{Tuple{LLVM.Value, BuildReadNode, Int}}(), READ_PLAN_MAX_STEPS, 1,
)

@inline read_plan_shift(off::Int, k::Int) =
    off == READ_PLAN_UNKNOWN_OFFSET ? READ_PLAN_UNKNOWN_OFFSET : off + k

# Whether a store of `val` may store something with a derivative: a number or a reference to numbers. Any
# integer may be a number, too: a function can store its bits, also after it computed with them.
function may_store_derivative(@nospecialize(val::LLVM.Value))::Bool
    isa(val, LLVM.Constant) && return false
    ty = val.value_type
    return !(holds_float(ty) || holds_pointer(ty)) || may_be_active(nothing, val)
end

function read_plan_give_up!(n::BuildReadNode)
    n.all = true
    n.used = true
    return nothing
end

function read_plan_record_ptrint!(n::BuildReadNode, off::Int)
    n.used = true
    if off == READ_PLAN_UNKNOWN_OFFSET || off < 0
        n.any_ptrint = true
    else
        push!(n.ptrints, off)
    end
    return nothing
end

function read_plan_child!(p::ReadPlanner, n::BuildReadNode, off::Int)::Union{Nothing, BuildReadNode}
    c = get(n.children, off, nothing)
    c === nothing || return c
    if p.nodes >= READ_PLAN_MAX_NODES
        read_plan_give_up!(n)
        return nothing
    end
    p.nodes += 1
    c = BuildReadNode()
    n.children[off] = c
    return c
end

function read_plan_elements!(p::ReadPlanner, n::BuildReadNode)::Union{Nothing, BuildReadNode}
    n.elements === nothing || return n.elements
    if p.nodes >= READ_PLAN_MAX_NODES
        read_plan_give_up!(n)
        return nothing
    end
    p.nodes += 1
    c = BuildReadNode()
    n.elements = c
    return c
end

function read_plan_target!(p::ReadPlanner, n::BuildReadNode, off::Int)::Union{Nothing, BuildReadNode}
    if off == READ_PLAN_UNKNOWN_OFFSET
        return read_plan_elements!(p, n)
    elseif off < 0
        read_plan_give_up!(n)
        return nothing
    else
        return read_plan_child!(p, n, off)
    end
end

read_plan_array_eltype(ty::LLVM.ArrayType) = LLVM.LLVMType(LLVM.API.LLVMGetElementType(ty))
read_plan_is_aggregate(@nospecialize(ty)) = ty isa LLVM.StructType || ty isa LLVM.ArrayType

function read_plan_is_ptrint(@nospecialize(ty::LLVM.LLVMType))::Bool
    return ty isa LLVM.IntegerType && LLVM.width(ty) >= 8 * READ_PLAN_PTR_SIZE
end

function read_plan_holds_pointer_or_ptrint(@nospecialize(ty::LLVM.LLVMType))::Bool
    ty isa LLVM.PointerType && return true
    read_plan_is_ptrint(ty) && return true
    if ty isa LLVM.VectorType
        return read_plan_holds_pointer_or_ptrint(ty.element_type)
    elseif ty isa LLVM.ArrayType
        return read_plan_holds_pointer_or_ptrint(read_plan_array_eltype(ty))
    elseif ty isa LLVM.StructType
        for el in LLVM.elements(ty)
            read_plan_holds_pointer_or_ptrint(el) && return true
        end
    end
    return false
end

function read_plan_extract_indices(inst::LLVM.ExtractValueInst)::Vector{Int}
    n = LLVM.API.LLVMGetNumIndices(inst)
    ptr = LLVM.API.LLVMGetIndices(inst)
    return Int[Int(unsafe_load(ptr, j)) for j in 1:n]
end

function read_plan_aggregate_offset(dl::LLVM.DataLayout, @nospecialize(ty::LLVM.LLVMType), idx::Vector{Int})
    off = 0
    for i in idx
        if ty isa LLVM.StructType
            off += Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i))
            ty = LLVM.elements(ty)[i + 1]
        else
            ty = read_plan_array_eltype(ty)
            off += i * Int(LLVM.abi_size(dl, ty))
        end
    end
    return off, ty
end

function read_plan_merge_node!(p::ReadPlanner, a::BuildReadNode, b::BuildReadNode, depth::Int)
    a === b && return nothing
    a.used |= b.used
    a.written |= b.written
    if b.all || depth > READ_PLAN_MAX_DEPTH
        return read_plan_give_up!(a)
    end
    a.any_ptrint |= b.any_ptrint
    for k in b.ptrints
        push!(a.ptrints, k)
    end
    for (k, c) in b.children
        dst = read_plan_child!(p, a, k)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, c, depth + 1)
        a.all && return nothing
    end
    if b.elements !== nothing
        dst = read_plan_elements!(p, a)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, b.elements, depth + 1)
    end
    return nothing
end

function read_plan_merge_summary!(p::ReadPlanner, n::BuildReadNode, off::Int, s::BuildReadNode, depth::Int)
    n.used |= s.used
    n.written |= s.written
    s.all && return read_plan_give_up!(n)
    if s.any_ptrint
        n.any_ptrint = true
    end
    for k in s.ptrints
        read_plan_record_ptrint!(n, read_plan_shift(off, k))
    end
    for (k, c) in s.children
        dst = read_plan_target!(p, n, read_plan_shift(off, k))
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, c, depth + 1)
        n.all && return nothing
    end
    if s.elements !== nothing
        dst = read_plan_elements!(p, n)
        dst === nothing && return nothing
        read_plan_merge_node!(p, dst, s.elements, depth + 1)
    end
    return nothing
end

function read_plan_summary!(p::ReadPlanner, f::LLVM.Function, i::Int)::BuildReadNode
    key = (f, i)
    s = get(p.summaries, key, nothing)
    s === nothing || return s
    if key in p.active
        s = BuildReadNode()
        read_plan_give_up!(s)
        return s
    end
    push!(p.active, key)
    s = BuildReadNode()
    read_plan_follow!(p, LLVM.parameters(f)[i], s, 0, 0)
    delete!(p.active, key)
    p.summaries[key] = s
    return s
end

# Follow every use of `v`, which either points `off` bytes into the object of `n` (pointer) or
# holds that object's bytes starting at `off` (aggregate).
function read_plan_follow!(p::ReadPlanner, @nospecialize(v::LLVM.Value), n::BuildReadNode, off::Int, depth::Int)
    n.all && return nothing
    if (p.budget -= 1) < 0 || depth > READ_PLAN_MAX_DEPTH
        return read_plan_give_up!(n)
    end
    key = (v, n, off)
    key in p.seen && return nothing
    push!(p.seen, key)
    for u in LLVM.uses(v)
        n.all && return nothing
        user = LLVM.user(u)
        if !isa(user, LLVM.Instruction)
            read_plan_give_up!(n)
        elseif isa(user, LLVM.BitCastInst) || isa(user, LLVM.AddrSpaceCastInst) ||
                isa(user, LLVM.PHIInst) || isa(user, LLVM.FreezeInst)
            read_plan_follow!(p, user, n, off, depth)
        elseif isa(user, LLVM.SelectInst)
            ops = LLVM.operands(user)
            (ops[2] == v || ops[3] == v) && read_plan_follow!(p, user, n, off, depth)
        elseif isa(user, LLVM.GetElementPtrInst)
            if LLVM.operands(user)[1] == v
                k = constant_gep_offset(user)
                read_plan_follow!(p, user, n, k === nothing ? READ_PLAN_UNKNOWN_OFFSET : read_plan_shift(off, k), depth)
            else
                read_plan_give_up!(n)
            end
        elseif isa(user, LLVM.LoadInst)
            n.used = true
            ty = LLVM.value_type(user)
            if ty isa LLVM.PointerType
                c = read_plan_target!(p, n, off)
                c === nothing || read_plan_follow!(p, user, c, 0, depth + 1)
            elseif read_plan_is_aggregate(ty)
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_follow!(p, user, n, off, depth)
            elseif ty isa LLVM.VectorType
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_give_up!(n)
            elseif read_plan_is_ptrint(ty)
                read_plan_record_ptrint!(n, off)
            end
        elseif isa(user, LLVM.ExtractValueInst)
            n.used = true
            k, ty = read_plan_aggregate_offset(p.dl, LLVM.value_type(v), read_plan_extract_indices(user))
            o = read_plan_shift(off, k)
            if ty isa LLVM.PointerType
                c = read_plan_target!(p, n, o)
                c === nothing || read_plan_follow!(p, user, c, 0, depth + 1)
            elseif read_plan_is_aggregate(ty)
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_follow!(p, user, n, o, depth)
            elseif ty isa LLVM.VectorType
                read_plan_holds_pointer_or_ptrint(ty) && read_plan_give_up!(n)
            elseif read_plan_is_ptrint(ty)
                read_plan_record_ptrint!(n, o)
            end
        elseif isa(user, LLVM.InsertValueInst)
            if LLVM.operands(user)[2] == v
                read_plan_give_up!(n)
            else
                read_plan_follow!(p, user, n, off, depth)
            end
        elseif isa(user, LLVM.StoreInst)
            if LLVM.operands(user)[1] == v
                read_plan_stored!(p, user, n, off, depth)
            else
                n.used = true
                n.written |= may_store_derivative(LLVM.operands(user)[1])
            end
        elseif isa(user, LLVM.ICmpInst)
            nothing
        elseif isa(user, LLVM.PtrToIntInst)
            never_pointer_again(user, Set{LLVM.Value}()) || read_plan_give_up!(n)
        elseif isa(user, LLVM.CallInst)
            read_plan_call!(p, user, v, n, off, depth)
        else
            read_plan_give_up!(n)
        end
    end
    return nothing
end

# Follow every load of the byte range `[field, field + sz)` stored into stack/heap slot `base`.
function read_plan_follow_slot_range!(
        p::ReadPlanner, @nospecialize(base::LLVM.Value), field::Int, sz::Int,
        n::BuildReadNode, off::Int, depth::Int, is_agg::Bool,
    )
    loads = Tuple{LLVM.LoadInst, Int}[]
    p.walk.budget = min(p.walk.budget, p.budget)
    ok = slot_loads!(loads, base, field, 0, Set{Tuple{LLVM.Value, Int}}(), p.walk, p.dl; sz, stop_on_custom = true)
    p.budget = p.walk.budget
    ok || return read_plan_give_up!(n)
    for (ld, loff) in loads
        n.all && return nothing
        lty = LLVM.value_type(ld)
        if !is_agg
            if lty isa LLVM.PointerType && loff == field
                read_plan_follow!(p, ld, n, off, depth)
            else
                read_plan_give_up!(n)
            end
        else
            lsz = Int(LLVM.storage_size(p.dl, lty))
            inside = loff >= field && loff + lsz <= field + sz
            if lty isa LLVM.PointerType && inside
                c = read_plan_target!(p, n, read_plan_shift(off, loff - field))
                c === nothing || read_plan_follow!(p, ld, c, 0, depth + 1)
            elseif read_plan_is_aggregate(lty) && inside
                read_plan_holds_pointer_or_ptrint(lty) &&
                    read_plan_follow!(p, ld, n, read_plan_shift(off, loff - field), depth)
            elseif read_plan_is_ptrint(lty) && inside
                read_plan_record_ptrint!(n, read_plan_shift(off, loff - field))
            elseif !read_plan_holds_pointer_or_ptrint(lty)
                n.used = true
            else
                read_plan_give_up!(n)
            end
        end
    end
    return nothing
end

function read_plan_stored!(p::ReadPlanner, st::LLVM.StoreInst, n::BuildReadNode, off::Int, depth::Int)
    v = LLVM.operands(st)[1]
    base, field = constant_field_pointer(LLVM.operands(st)[2])
    if !(isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS)
        return read_plan_give_up!(n)
    end
    vty = LLVM.value_type(v)
    if read_plan_is_aggregate(vty)
        if field == 0
            return read_plan_follow!(p, base, n, off, depth)
        end
        sz = Int(LLVM.storage_size(p.dl, vty))
        return read_plan_follow_slot_range!(p, base, field, sz, n, off, depth, true)
    end
    return read_plan_follow_slot_range!(p, base, field, READ_PLAN_PTR_SIZE, n, off, depth, false)
end

# The runtime functions that return an element of an array, or of its memory from Julia 1.11 on, where Enzyme cannot
# tell how the elements are stored.
const ELEMENT_CALLS = VERSION < v"1.11-" ? ("jl_arrayref",) : ("jl_genericmemoryref",)

function read_plan_call!(p::ReadPlanner, call::LLVM.CallInst, @nospecialize(v::LLVM.Value), n::BuildReadNode, off::Int, depth::Int)
    callee = LLVM.called_operand(call)
    isa(callee, LLVM.Function) || return read_plan_give_up!(n)
    callee == v && return read_plan_give_up!(n)
    intr = LLVM.API.LLVMGetIntrinsicID(callee)
    if intr == LLVM.Intrinsic("llvm.lifetime.start").id ||
            intr == LLVM.Intrinsic("llvm.lifetime.end").id
        return nothing
    end
    if intr == LLVM.Intrinsic("llvm.memset").id
        args = LLVM.arguments(call)
        (args[1] == v && args[2] != v && args[3] != v) || return read_plan_give_up!(n)
        n.used = true
        return nothing
    end
    if intr == LLVM.Intrinsic("llvm.memcpy").id || intr == LLVM.Intrinsic("llvm.memmove").id
        args = LLVM.arguments(call)
        args[3] == v && return read_plan_give_up!(n)
        args[2] == v || (n.used = n.written = true; return nothing)
        n.used = true
        if p.walk.enzyme_ctx !== nothing && is_pointerfree_copy(call, p.walk.enzyme_ctx)
            return nothing
        end
        base, field = constant_field_pointer(args[1])
        (isa(base, LLVM.AllocaInst) || called_function_name(base) in GC_OBJECT_ALLOCATORS) ||
            return read_plan_give_up!(n)
        if field == 0
            return read_plan_follow!(p, base, n, off, depth)
        end
        isa(args[3], LLVM.ConstantInt) || return read_plan_give_up!(n)
        sz = convert(Int, args[3])
        return read_plan_follow_slot_range!(p, base, field, sz, n, off, depth, true)
    end
    nm = LLVM.name(callee)
    names_slot_mark(nm) && return nothing
    (nm in (CONSTANT_STORAGE_CHECK, OVERWRITTEN_READ_CHECK) || nm in RANGE_NOTE_CALLS) && return nothing
    (nm == "julia.write_barrier" || nm == "llvm.julia.gc_preserve_begin" || nm == "llvm.julia.gc_preserve_end") && return nothing
    nm in OBJECT_ID_FUNCTIONS && return nothing
    if nm == "julia.pointer_from_objref"
        return read_plan_follow!(p, call, n, off, depth)
    end
    nm == DISTANCE_FROM_START && return nothing
    nm == DATA_AT_DISTANCE && return read_plan_follow!(p, call, n, READ_PLAN_UNKNOWN_OFFSET, depth)
    if nm == "julia.gc_loaded"
        args = LLVM.arguments(call)
        if length(args) >= 2 && args[2] == v
            return read_plan_follow!(p, call, n, off, depth)
        end
        # `args[1]` is the GC owner (on Julia 1.11+, a `Memory` whose data pointer sits at
        # offset `READ_PLAN_PTR_SIZE`). Follow the derived data pointer there.
        @static if VERSION >= v"1.11"
            if p.walk.enzyme_ctx !== nothing
                legal, jTy, _ = abs_typeof(v, p.walk.enzyme_ctx)
                if legal && isa(jTy, DataType) && jTy <: GenericMemory
                    c = read_plan_target!(p, n, READ_PLAN_PTR_SIZE)
                    c === nothing || read_plan_follow!(p, call, c, READ_PLAN_UNKNOWN_OFFSET, depth + 1)
                    return nothing
                end
            end
        end
        return read_plan_follow!(p, call, n, READ_PLAN_UNKNOWN_OFFSET, depth)
    end
    if public_runtime_name(nm) in ELEMENT_CALLS && first(LLVM.arguments(call)) == v
        n.used = true
        data = read_plan_target!(p, n, read_plan_shift(off, ELEMENT_POINTER_OFFSET))
        element = data === nothing ? nothing : read_plan_elements!(p, data)
        element === nothing || read_plan_follow!(p, call, element, 0, depth + 2)
        return nothing
    end
    if blas_read_arguments(call, v)
        n.used = true
        return nothing
    end
    ends_primal(call, p.walk) && return nothing
    if only_moves(callee)
        n.used = true
        return nothing
    end
    if p.walk.enzyme_ctx !== nothing && is_pointerfree_runtime_copy(call, v, p.walk.enzyme_ctx)
        n.used = true
        return nothing
    end
    if nm == "jl_array_copy" || nm == "ijl_array_copy"
        n.used = true
        return read_plan_follow!(p, call, n, off, depth)
    end
    # A custom rule may read anything reachable from its `Const` argument, in its reverse pass
    # too, whatever the primal code of `callee` reads (`custom_rule_callee`).
    custom_rule_callee(callee) && return read_plan_give_up!(n)
    if isempty(LLVM.blocks(callee)) || LLVM.isvararg(LLVM.function_type(callee))
        return read_plan_give_up!(n)
    end
    for (i, arg) in enumerate(LLVM.arguments(call))
        arg == v || continue
        read_plan_merge_summary!(p, n, off, read_plan_summary!(p, callee, i), depth)
    end
    return nothing
end

function build_merged_node(n::BuildReadNode)::Union{Nothing, BuildReadNode}
    isempty(n.children) && n.elements === nothing && return nothing
    u = BuildReadNode()
    for c in values(n.children)
        u.used |= c.used
        u.written |= c.written
        if c.all
            u.all = true
            break
        end
        read_plan_merge_build!(u, c, 0)
    end
    if !u.all && n.elements !== nothing
        read_plan_merge_build!(u, n.elements, 0)
    end
    return u
end

function read_plan_merge_build!(a::BuildReadNode, b::BuildReadNode, depth::Int)
    a.used |= b.used
    a.written |= b.written
    if b.all || depth > READ_PLAN_MAX_DEPTH
        a.all = true
        return nothing
    end
    a.any_ptrint |= b.any_ptrint
    for k in b.ptrints
        push!(a.ptrints, k)
    end
    for (k, c) in b.children
        dst = get!(BuildReadNode, a.children, k)
        read_plan_merge_build!(dst, c, depth + 1)
        a.all && return nothing
    end
    if b.elements !== nothing
        a.elements === nothing && (a.elements = BuildReadNode())
        read_plan_merge_build!(a.elements::BuildReadNode, b.elements, depth + 1)
    end
    return nothing
end

function next_read_node_id!(counter::Base.RefValue{UInt32})::UInt32
    id = counter[] + UInt32(1)
    counter[] = id
    return id
end

function const_read_all(counter::Base.RefValue{UInt32})::ConstReadNode
    return ConstReadNode(
        next_read_node_id!(counter), true, false, false, false, false,
        Int[], Pair{Int, ConstReadNode}[], nothing, nothing, true,
    )
end

function compile_read_node(n::BuildReadNode, counter::Base.RefValue{UInt32})::ConstReadNode
    n.all && return const_read_all(counter)
    id = next_read_node_id!(counter)
    ch = Pair{Int, ConstReadNode}[k => compile_read_node(c, counter) for (k, c) in n.children]
    sort!(ch; by = first)
    has_non_zero = any(p -> p.first != 0, ch)
    has_non_ptr = any(p -> p.first != READ_PLAN_PTR_SIZE, ch)
    has_non_0_ptr = any(p -> p.first != 0 && p.first != READ_PLAN_PTR_SIZE, ch)
    el = n.elements === nothing ? nothing : compile_read_node(n.elements, counter)
    mbuild = build_merged_node(n)
    merged = mbuild === nothing ? nothing : compile_read_node(mbuild, counter)
    pts = sort!(collect(n.ptrints))
    return ConstReadNode(id, false, has_non_zero, has_non_ptr, has_non_0_ptr, n.any_ptrint, pts, ch, el, merged, n.written)
end

function param_layout_matches(
        dl::LLVM.DataLayout, primalf::LLVM.Function, param_idx::Int,
        @nospecialize(source_typ::Type), isboxed::Bool,
    )::Bool
    prm_ty = LLVM.value_type(LLVM.parameters(primalf)[param_idx])
    _, byref = enzyme_extract_parm_type(primalf, param_idx, false)
    if isboxed || byref == GPUCompiler.MUT_REF || byref == GPUCompiler.BITS_REF
        return prm_ty isa LLVM.PointerType
    end
    if read_plan_is_aggregate(prm_ty)
        return isconcretetype(source_typ) && !ismutabletype(source_typ) &&
            Int(LLVM.abi_size(dl, prm_ty)) == Core.sizeof(source_typ)
    end
    if prm_ty isa LLVM.PointerType
        return ismutabletype(source_typ) || !isconcretetype(source_typ)
    end
    return false
end

# Build the compile-time read plan for all `Const` annotations of `primalf` (before AD alters
# its IR). `TT.parameters` aligns with `(f, args...)` at run time; parameter mapping mirrors
# `enzyme!`'s `args_activity` loop.
function plan_const_args(
        primalf::LLVM.Function, @nospecialize(TT::Type), boxedArgs::Set{Int},
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::ConstReadPlan
    mod = LLVM.parent(primalf)
    dl = LLVM.datalayout(mod)
    params = collect(LLVM.parameters(primalf))
    param_idx = has_swiftself(primalf) ? 1 : 0
    seen_roots = 0
    nodes = Union{Nothing, ConstReadNode}[nothing for _ in 1:length(TT.parameters::Core.SimpleVector)]
    counter = Ref(UInt32(0))
    walk = MixedSiteWalk(READ_PLAN_MAX_STEPS, mod, enzyme_ctx, Dict{LLVM.Function, Bool}())
    summaries = Dict{Tuple{LLVM.Function, Int}, BuildReadNode}()
    for (i, A) in enumerate(TT.parameters::Core.SimpleVector)
        source_typ = eltype(A)
        if isghostty(source_typ) || Core.Compiler.isconstType(source_typ)
            continue
        end
        param_idx += 1
        isboxed = (i + seen_roots) in boxedArgs
        if inline_roots_type(source_typ) != 0
            seen_roots += 1
        end
        A <: Const || continue
        holds_memory(source_typ) || continue
        prm = params[param_idx]
        isempty(LLVM.uses(prm)) && continue
        if !param_layout_matches(dl, primalf, param_idx, source_typ, isboxed)
            nodes[i] = const_read_all(counter)
            continue
        end
        walk.budget = READ_PLAN_MAX_STEPS
        p = ReadPlanner(
            dl, walk, summaries, Set{Tuple{LLVM.Function, Int}}(),
            Set{Tuple{LLVM.Value, BuildReadNode, Int}}(), READ_PLAN_MAX_STEPS, 1,
        )
        root = BuildReadNode()
        read_plan_follow!(p, prm, root, 0, 0)
        read_plan_empty(root) && continue
        nodes[i] = compile_read_node(root, counter)
    end
    return ConstReadPlan(nodes, TT)
end
