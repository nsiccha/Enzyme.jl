# Abstractly interpret julia from LLVM

# Return (bool if could interpret, julia object interpreted to)


const JL_MAX_TAGS = 64 # see `enum jl_small_typeof_tags` in julia.h

function unbind(@nospecialize(val))
    if val isa Core.Binding
        return val.value
    else
        return val
    end
end

"""
    abs_ntuple_type(arg::LLVM.Value, enzyme_ctx::Union{EnzymeContext, Nothing}) -> Union{Nothing, Tuple{LLVM.Value, Any}}

If `arg` is a call `julia.enzyme.ntuple_type(T, count)` with `T` known
statically, return `(count, T)`; otherwise `nothing`.
"""
function abs_ntuple_type(@nospecialize(arg::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Nothing, Tuple{LLVM.Value, Any}}
    isa(arg, LLVM.CallInst) || return nothing
    fn = arg.called_operand
    isa(fn, LLVM.Function) || return nothing
    fn.name == "julia.enzyme.ntuple_type" || return nothing
    legal, T = absint(arg.operands[1], enzyme_ctx)
    legal || return nothing
    return (arg.operands[2], unbind(T))
end

# The value of the well-known Julia global called `gname`, if it is one.
function julia_global(gname::AbstractString)::Union{Some{Any}, Nothing}
    return haskey(JuliaGlobalNameMap, gname) ? Some{Any}(JuliaGlobalNameMap[gname]) : nothing
end

# The value of the global called `gname` that Enzyme inserted itself, if it is one: one of the
# well-known ones, or one of the values the compilation in flight inserted (`inserted_values`, see
# `insert_julia_value!`).
function enzyme_global(gname::AbstractString, inserted_values::Union{Dict{String, Any}, Nothing})::Union{Some{Any}, Nothing}
    haskey(JuliaEnzymeNameMap, gname) && return Some{Any}(JuliaEnzymeNameMap[gname])
    inserted_values === nothing && return nothing
    return haskey(inserted_values, gname) ? Some{Any}(inserted_values[gname]) : nothing
end

# Enzyme's own globals carry an `ejl_` prefix that the keys of the name maps lack.
function strip_ejl(gname::String)::Union{SubString{String}, Nothing}
    return startswith(gname, "ejl_") ? SubString(gname, 5) : nothing
end

# The object a tracked pointer to the global `gv` stands for: a well-known Julia global, or
# one Enzyme inserted (`inserted_values`).
function named_global(gv::LLVM.GlobalVariable, inserted_values::Union{Dict{String, Any}, Nothing})::Union{Some{Any}, Nothing}
    gname = gv.name
    found = julia_global(gname)
    found === nothing || return found
    stripped = strip_ejl(gname)
    if stripped !== nothing
        found = enzyme_global(stripped, inserted_values)
        found === nothing || return found
    end
    # The compilation that inserted the global, or that linked in a module with it, knows it.
    @assert !startswith(gname, "ejl_inserted") "Could not find ejl_inserted variable in map $gname"
    return nothing
end

"""
    julia_value_of_slot(gv, enzyme_ctx)

The Julia value a load of the global slot `gv` yields, as the compilation in flight knows it
(`slot_value`: what codegen reported, or a module compiled earlier brought along), or the value
of the box GPUCompiler 2.x materialized for it in device code (`materialized_box_value`);
`nothing` if neither.

This is the preferred source: it is what codegen itself said the slot refers to, and it does
not depend on the address of the value having been written into the IR, which Enzyme removes
until the module is linked (see `make_slots_symbolic!`). For a slot with no record the caller
falls back to decoding the initializer with `slot_initializer_address`.
"""
function julia_value_of_slot(gv::LLVM.GlobalVariable, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Some{Any}, Nothing}
    enzyme_ctx === nothing && return nothing
    found = slot_value(enzyme_ctx, gv.name)
    found === nothing || return found
    return materialized_box_value(enzyme_ctx, gv)
end

# The address the load `load` of the global `gv` yields, read out of the initializer, if
# nothing but loads touches the global; `load` itself otherwise.
function slot_initializer_address(gv::LLVM.GlobalVariable, load::LLVM.LoadInst)::LLVM.Value
    init = gv.initializer
    init === nothing && return load
    for u in gv.users
        isa(u, LLVM.LoadInst) || return load
    end
    return get_base_and_offset(init; offsetAllowed = false, inttoptr = true)[1]
end

# The table of the Julia values the compilation `enzyme_ctx` inserted, see `EnzymeContext`.
# Outside of a compilation (`nothing`) there is none: the IR then holds the addresses.
inserted_values(enzyme_ctx::EnzymeContext) = enzyme_ctx.inserted_values
inserted_values(::Nothing) = nothing

"""
    reads_changing_memory(load)::Bool

Whether the reference that `load` reads can be another one when the code runs, as that in a field of a
mutable object. What is there while the code is compiled says nothing about the reference then: a buffer
that the first call allocates is still `nothing`. Julia marks such loads as atomic.
"""
function reads_changing_memory(load::LLVM.LoadInst)::Bool
    LLVM.API.LLVMGetOrdering(load) == LLVM.API.LLVMAtomicOrderingNotAtomic && return false
    haskey(load.metadata, "tbaa") || return true
    operands = load.metadata["tbaa"].operands
    return !(length(operands) >= 2 && md_node_name(operands[2]) in ("jtbaa_immut", "jtbaa_const"))
end

# The Julia object stored in the `jl_value_t*` slot that `ptr` points to (e.g. a load's
# pointer operand or a `cfuncdata` type slot), if statically known.
function absint_slot(@nospecialize(ptr::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, inst::Union{LLVM.Instruction, Nothing} = nothing)::Tuple{Bool, Any}
    ce, offset = get_base_and_offset(ptr; offsetAllowed = true, inttoptr = true, inst = inst)
    if isa(ce, GlobalVariable)
        if ce.name == "jl_small_typeof" || ce.name == "ijl_small_typeof"
            if offset >= 0 && offset % sizeof(Ptr{Cvoid}) == 0
                found = small_typeof(UInt(offset))
                found === nothing || return (true, something(found))
            end
            return (false, nothing)
        end
        offset == 0 || return (false, nothing)
        found = julia_value_of_slot(ce, enzyme_ctx)
        found === nothing || return (true, something(found))
        found = julia_global(ce.name)
        found === nothing || return (true, something(found))
    elseif isa(ce, LLVM.ConstantInt) && offset == 0
        inst isa LLVM.LoadInst && reads_changing_memory(inst) && return (false, nothing)
        addr = convert(UInt, ce)
        addr == 0 && return (false, nothing)
        valptr = unsafe_load(reinterpret(Ptr{Ptr{Cvoid}}, addr))
        valptr == C_NULL && return (false, nothing)
        return (true, Base.unsafe_pointer_to_objref(valptr))
    end
    return (false, nothing)
end

# The object `arg` stands for. `enzyme_ctx` is the compilation `arg` belongs to, which knows the
# values it named (`nothing` outside of one); `phis` are the phis being resolved further up, see
# `absint_phi`.
function absint(@nospecialize(arg::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, partial::Bool = false, istracked::Bool = false, typetag::Bool = false, phis::Union{Nothing, Set{LLVM.PHIInst}} = nothing)::Tuple{Bool, Any}
    if (arg.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)) || (arg.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Derived)) || istracked
        ce, _ = get_base_and_offset(arg; offsetAllowed = false, inttoptr = true)
        if isa(ce, GlobalVariable)
            found = named_global(ce, inserted_values(enzyme_ctx))
            found === nothing || return (true, something(found))
        end
        if isa(ce, LLVM.LoadInst)
            legal, val = absint_slot(ce.operands[1], enzyme_ctx, ce)
            legal && return (true, val)
            gv = ce.operands[1]
            if isa(gv, LLVM.GlobalVariable)
                ce = slot_initializer_address(gv, ce)
            end
        end
        if isa(ce, LLVM.ConstantInt)
            ce = convert(UInt, ce)
            # "small" type tags are indices into a special array
            ptr = if typetag && ce < (JL_MAX_TAGS << 4)
                jl_small_typeof = Ptr{Ptr{Cvoid}}(cglobal(:jl_small_typeof))
                type_idx = ce ÷ Core.sizeof(Ptr{Cvoid})
                unsafe_load(jl_small_typeof, type_idx + 1)
            else
                reinterpret(Ptr{Cvoid}, ce)
            end
            val = Base.unsafe_pointer_to_objref(ptr)
            return (true, val)
        end
    end

    if isa(arg, ConstantExpr)
        if arg.opcode == LLVM.Opcode.AddrSpaceCast || arg.opcode == LLVM.Opcode.BitCast
            return absint(arg.operands[1], enzyme_ctx, partial, false, typetag, phis)
        end
    end
    if isa(arg, LLVM.BitCastInst) || isa(arg, LLVM.AddrSpaceCastInst) || isa(arg, LLVM.IntToPtrInst)
        return absint(arg.operands[1], enzyme_ctx, partial, false, typetag, phis)
    end
    if isa(arg, LLVM.CallInst)
        fn = arg.called_operand
        nm = ""
        if isa(fn, LLVM.Function)
            nm = fn.name
        end
        for (fname, ty) in (
                ("jl_box_int64", Int64),
                ("ijl_box_int64", Int64),
                ("jl_box_uint64", UInt64),
                ("ijl_box_uint64", UInt64),
                ("jl_box_int32", Int32),
                ("ijl_box_int32", Int32),
                ("jl_box_uint32", UInt32),
                ("ijl_box_uint32", UInt32),
                ("jl_box_char", Char),
                ("ijl_box_char", Char),
            )
            if nm == fname
                v = first(arg.operands)
                if isa(v, ConstantInt)
                    if ty == Char
                        return (true, Char(convert(Int, v)))
                    else
                        return (true, convert(ty, v))
                    end
                end
            end
        end
        if nm == "julia.pointer_from_objref"
            return absint(arg.operands[1], enzyme_ctx, partial, false, false, phis)
        end
        if nm == "julia.gc_loaded"
            return absint(arg.operands[2], enzyme_ctx, partial, false, false, phis)
        end
        if nm == "jl_typeof" || nm == "ijl_typeof"
            vals = abs_typeof(arg.operands[1], enzyme_ctx, partial)
            return (vals[1], vals[2])
        end
        if nm == "jl_get_nth_field_checked" || nm == "ijl_get_nth_field_checked"
            if length(arg.arguments) == 2 && isa(arg.operands[2], LLVM.ConstantInt)
                idx = convert(Int, arg.operands[2]) + 1
                legal, obj = absint(arg.operands[1], enzyme_ctx, partial, false, false, phis)
                if legal
                    obj = unbind(obj)
                    if !ismutable(obj) && 1 <= idx <= Base.nfields(obj) && isdefined(obj, idx)
                        return (true, getfield(obj, idx))
                    end
                end
            end
        end
        ntuple = abs_ntuple_type(arg, enzyme_ctx)
        if ntuple !== nothing
            count, T = ntuple
            if isa(count, LLVM.ConstantInt)
                return (true, NTuple{convert(Int, count), T})
            elseif partial
                N = TypeVar(Symbol("sarg" * string(count)))
                return (true, UnionAll(N, NTuple{N, T}))
            end
        end
        if arg.callconv == 37 || nm == "julia.call"
            index = 1
            if arg.callconv != 37
                fn = first(arg.operands)
                nm = fn.name
                index += 1
            end
            if nm == "jl_f_apply_type" || nm == "ijl_f_apply_type"
                index += 1
                found = Any[]
                legal, Ty = absint(arg.operands[index], enzyme_ctx, partial, false, false, phis)
                Ty = unbind(Ty)
                @static if isdefined(Core, :TypeEgal)
                    if legal && Ty === Core.TypeEgal
                        if length(arg.arguments) == index + 1
                            slegal, foundv = absint(arg.arguments[index + 1], enzyme_ctx, false, false, false, phis)
                            if slegal
                                foundv = unbind(foundv)
                                if foundv isa Type && !Base.has_free_typevars(foundv)
                                    return (true, Core.TypeEgal{foundv})
                                end
                            elseif partial
                                return (true, Type)
                            end
                        end
                        return (false, nothing)
                    end
                end
                unionalls = TypeVar[]
                for sarg in @view arg.arguments[(index + 1):end]
                    slegal, foundv = absint(sarg, enzyme_ctx, partial, false, false, phis)
                    if slegal
                        push!(found, foundv)
                    elseif partial
                        foundv = TypeVar(Symbol("sarg" * string(sarg)))
                        push!(found, foundv)
                        push!(unionalls, foundv)
                    else
                        legal = false
                        break
                    end
                end

                if legal
                    res = try
                        applied = Ty{found...}
                        # A `Vararg` must not be wrapped in a `UnionAll` directly (deprecated),
                        # so build the binding environment around a `Tuple` and rewrap `applied`
                        # into it. `rewrap_unionall` dispatches on `Core.TypeofVararg` and
                        # pushes the bindings into the element type, leaving the `Vararg`
                        # itself unwrapped; for every other `Ty` it is the plain loop.
                        env = Tuple{applied}
                        for u in unionalls
                            env = UnionAll(u, env)
                        end
                        Base.rewrap_unionall(applied, env)
                    catch
                        # The parameters do not apply (`Tuple{T, Union{}}`, too many of them, one
                        # outside its bound, a negative `Vararg` length), so the call throws when
                        # it runs. Julia emits such a call on paths that never run too, so it has
                        # no value rather than being an error, as in inference's `apply_type_tfunc`.
                        return (false, nothing)
                    end
                    return (true, res)
                end
            end
            if nm == "jl_f_tuple" || nm == "ijl_f_tuple"
                index += 1
                found = Any[]
                legal = true
                for sarg in @view arg.arguments[index:end]
                    slegal, foundv = absint(sarg, enzyme_ctx, partial, false, false, phis)
                    if slegal
                        push!(found, foundv)
                    else
                        legal = false
                        break
                    end
                end
                if legal
                    res = (found...,)
                    return (true, res)
                end
            end
        end
    end

    if isa(arg, GlobalVariable)
        gname = arg.name
        stripped = strip_ejl(gname)
        if stripped !== nothing
            found = julia_global(stripped)
            found === nothing || return (true, something(found))
        end
        found = enzyme_global(gname, inserted_values(enzyme_ctx))
        found === nothing || return (true, something(found))
        if stripped !== nothing
            found = enzyme_global(stripped, inserted_values(enzyme_ctx))
            found === nothing || return (true, something(found))
        end
    end

    if isa(arg, LLVM.PHIInst)
        return absint_phi(arg, enzyme_ctx, partial, istracked, typetag, phis)
    end

    return (false, nothing)
end

# The value `v` with the pointer casts around it removed.
function strip_pointer_casts(@nospecialize(v::LLVM.Value))::LLVM.Value
    while isa(v, LLVM.BitCastInst) || isa(v, LLVM.AddrSpaceCastInst)
        v = v.operands[1]
    end
    return v
end

# The object a phi yields if every value flowing into it is that same object: for instance two
# loads of one `julia.constgv` slot, which GVN merges across a branch. A value flowing in may lead
# back to a phi being resolved, directly or through casts (a loop), which says nothing new; the
# phis in progress (`phis`, shared with the `absint` calls this one makes) keep it from
# recursing forever.
function absint_phi(arg::LLVM.PHIInst, enzyme_ctx::Union{EnzymeContext, Nothing}, partial::Bool, istracked::Bool, typetag::Bool, phis::Union{Nothing, Set{LLVM.PHIInst}})::Tuple{Bool, Any}
    in_progress = phis === nothing ? Set{LLVM.PHIInst}() : phis
    arg in in_progress && return (false, nothing)
    todo = LLVM.PHIInst[arg]
    seen = Set{LLVM.PHIInst}()
    found = false
    res = nothing
    try
        while !isempty(todo)
            phi = pop!(todo)
            (phi in seen || phi in in_progress) && continue
            push!(seen, phi)
            push!(in_progress, phi)
            for (v, _) in phi.incoming
                # A cast of a pointer is the same object: look through it to the phi it may be.
                stripped = strip_pointer_casts(v)
                if isa(stripped, LLVM.PHIInst)
                    push!(todo, stripped)
                    continue
                end
                legal, val = absint(v, enzyme_ctx, partial, istracked, typetag, in_progress)
                legal || return (false, nothing)
                if !found
                    res = val
                    found = true
                elseif res !== val
                    return (false, nothing)
                end
            end
        end
    finally
        setdiff!(in_progress, seen)
    end
    return found ? (true, res) : (false, nothing)
end

function actual_size(@nospecialize(typ2))::Int
    @static if VERSION < v"1.11-"
        if typ2 <: Array
            return sizeof(Ptr{Cvoid}) + 2 + 2 + 4 + 2 * sizeof(Csize_t) + sizeof(Csize_t)
        end
    else
        if typ2 <: GenericMemory
            sz = 0
            for ft in fieldtypes(typ2)
                sz += Core.sizeof(ft)
            end
            return sz
        end
    end
    if typ2 <: String || typ2 <: Symbol || typ2 <: Core.SimpleVector || typ2 <: Core.Module
        return Core.sizeof(Int)
    elseif Base.isconcretetype(typ2)
        return Core.sizeof(typ2)
    else
        return Core.sizeof(Int)
    end
end

@inline function first_non_ghost(@nospecialize(typ2))::Tuple{Int, Int}
    @static if VERSION < v"1.11-"
        if typ2 <: Array
            return (1, 0)
        end
    end
    fc = fieldcount(typ2)
    for i in 1:fc
        if i == fc
            return (i, Core.sizeof(typ2))
        else
            fo = fieldoffset(typ2, i + 1)
            if fo != 0
                return (i, fo)
            end
        end
    end
    return (-1, 0)
end

function should_recurse(@nospecialize(typ2), @nospecialize(arg_t::LLVM.LLVMType), byref::GPUCompiler.ArgumentCC, dl::LLVM.DataLayout)::Bool
    sz = if arg_t == LLVM.IntType(1)
        1
    else
        LLVM.storage_size(dl, arg_t)
    end
    if byref !== GPUCompiler.BITS_VALUE
        if sz != sizeof(Int)
            throw(AssertionError(lazy"non bits type $byref of $typ2 has size $sz != sizeof(Int) from arg type $(string(arg_t))"))
        end
        return false
    else
        if actual_size(typ2) != sz
            return true
        else
            if Base.isconcretetype(typ2)
                idx, sz2 = first_non_ghost(typ2)
                if idx != -1
                    if sz2 == sz
                        return true
                    end
                end
            end
            return false
        end
    end
end

function get_base_and_offset(@nospecialize(larg::LLVM.Value); offsetAllowed::Bool = true, inttoptr::Bool = false, inst::Union{LLVM.Instruction, Nothing} = nothing, addrcast::Bool = true)::Tuple{LLVM.Value, Int}
    offset = 0
    pinst = isa(larg, LLVM.Instruction) ? larg::LLVM.Instruction : inst
    while true
        if isa(larg, LLVM.ConstantExpr)
            if larg.opcode == LLVM.Opcode.BitCast || larg.opcode == LLVM.Opcode.PtrToInt
                larg = larg.operands[1]
                continue
            end
            if addrcast && larg.opcode == LLVM.Opcode.AddrSpaceCast
                larg = larg.operands[1]
                continue
            end
            if inttoptr && larg.opcode == LLVM.Opcode.IntToPtr
                larg = larg.operands[1]
                continue
            end
            if larg.opcode == LLVM.Opcode.GetElementPtr && pinst isa LLVM.Instruction
                dl = pinst.parent.parent.parent.datalayout
                val = LLVM.constant_offset(Int, larg, dl)
                if val !== nothing && (offsetAllowed || val == 0)
                    offset += val
                    larg = larg.operands[1]
                    continue
                else
                    break
                end
            end
        end
        if isa(larg, LLVM.BitCastInst) || isa(larg, LLVM.IntToPtrInst)
            larg = larg.operands[1]
            continue
        end
        if addrcast && isa(larg, LLVM.AddrSpaceCastInst)
            larg = larg.operands[1]
            continue
        end
        if inttoptr && isa(larg, LLVM.PtrToIntInst)
            larg = larg.operands[1]
            continue
        end
        if larg isa LLVM.GlobalAlias
            larg = larg.aliasee
            continue
        end
        if isa(larg, LLVM.GetElementPtrInst) &&
                all(Base.Fix2(isa, LLVM.ConstantInt), @view larg.operands[2:end])
            dl = larg.parent.parent.parent.datalayout
            val = LLVM.constant_offset(Int, larg, dl)
            if val !== nothing && (offsetAllowed || val == 0)
                offset += val
                larg = larg.operands[1]
                continue
            else
                break
            end
        end
        if isa(larg, LLVM.Argument)
            break
        end
        break
    end
    return larg, offset
end
# Whether `val * stride` is always a multiple of `sz`. Every recursive case is a
# conjunction that fails as soon as one operand does, so a phi already in `seen`
# can be assumed a multiple: if all its incoming values are multiples given that
# it is, then by induction it is on every iteration. Keying `seen` on the stride
# modulo `sz` keeps it finite when a cycle multiplies the stride.
function is_multiple_of(
        @nospecialize(val::LLVM.Value), sz::Int, stride::Int,
        seen::Set{Tuple{LLVM.Value, Int}} = Set{Tuple{LLVM.Value, Int}}()
    )::Bool
    if val isa LLVM.ConstantInt
        return (convert(Int, val) * stride) % sz == 0
    elseif val isa LLVM.Instruction
        opc = val.opcode
        if opc == LLVM.Opcode.Select
            return is_multiple_of(val.operands[2], sz, stride, seen) &&
                is_multiple_of(val.operands[3], sz, stride, seen)
        elseif opc == LLVM.Opcode.Add || opc == LLVM.Opcode.Sub
            # e.g. the `-sizeof(T)` adjustment of a 1-based memoryref offset.
            return is_multiple_of(val.operands[1], sz, stride, seen) &&
                is_multiple_of(val.operands[2], sz, stride, seen)
        elseif opc == LLVM.Opcode.Or && ispow2(sz)
            # e.g. an unrolled loop's `or disjoint` offset. Multiples of a power of
            # two have no low bits set, so neither does their bitwise or.
            return is_multiple_of(val.operands[1], sz, stride, seen) &&
                is_multiple_of(val.operands[2], sz, stride, seen)
        elseif opc == LLVM.Opcode.PHI
            # e.g. a loop's byte offset, or an unrolled loop's remainder offset.
            key = (val, mod(stride, sz))
            key in seen && return true
            push!(seen, key)
            for (v, _) in (val::LLVM.PHIInst).incoming
                is_multiple_of(v, sz, stride, seen) || return false
            end
            return true
        elseif opc == LLVM.Opcode.Shl
            if val.operands[2] isa LLVM.ConstantInt
                shift_amt = convert(Int, val.operands[2])
                if shift_amt < 64
                    return ((1 << shift_amt) * stride) % sz == 0
                end
            end
        elseif opc == LLVM.Opcode.Mul
            if val.operands[1] isa LLVM.ConstantInt
                c = convert(Int, val.operands[1])
                if (c * stride) % sz == 0
                    return true
                end
                return is_multiple_of(val.operands[2], sz, c * stride, seen)
            elseif val.operands[2] isa LLVM.ConstantInt
                c = convert(Int, val.operands[2])
                if (c * stride) % sz == 0
                    return true
                end
                return is_multiple_of(val.operands[1], sz, c * stride, seen)
            end
        end
    end
    return false
end

"""
    abs_typeof_variable_gep(arg, enzyme_ctx, partial, seenphis)

For a GEP `arg` with a variable leading index (and possibly constant trailing
indices) off a pointer of known type `Ptr{T}`, whose variable index always moves
by whole elements of `T`, return `(true, Ptr{T}, BITS_VALUE, inner)`, where `inner`
is the constant byte offset into the element. Otherwise `(false, nothing, nothing, 0)`.
"""
function abs_typeof_variable_gep(arg::LLVM.GetElementPtrInst, enzyme_ctx::Union{EnzymeContext, Nothing}, partial::Bool, seenphis::Set{LLVM.Instruction})
    indices = @view arg.operands[2:end]
    (
        length(indices) >= 1 && indices[1].value_type isa LLVM.IntegerType &&
            all(Base.Fix2(isa, LLVM.ConstantInt), @view indices[2:end])
    ) || return (false, nothing, nothing, 0)
    # The pointer being indexed may itself be a constant-offset gep off of the
    # typed base (e.g. after licm hoists the `-sizeof(T)` memoryref adjustment
    # out of the loop), so look through any such constant offsets here.
    base, base_offset = get_base_and_offset(arg.operands[1])
    legal, typ, byref = abs_typeof(base, enzyme_ctx, partial, seenphis)
    (legal && byref === GPUCompiler.BITS_VALUE && typ <: Ptr && Base.isconcretetype(typ)) || return (false, nothing, nothing, 0)
    etyp = eltype(typ)
    Base.isconcretetype(etyp) || return (false, nothing, nothing, 0)
    sz = if !Base.allocatedinline(etyp)
        sizeof(Ptr{Cvoid})
    else
        try
            Core.sizeof(etyp)
        catch
            0
        end
    end
    sz > 0 || return (false, nothing, nothing, 0)
    idx = indices[1]
    rest = LLVM.Value[op for op in @view indices[2:end]]

    source_type = arg.source_element_type
    base_ptr = arg.operands[1]

    dl = arg.parent.parent.parent.datalayout

    offset_0, offset_1 = @dispose b = LLVM.IRBuilder() begin
        position!(b, LLVM.before(arg))

        tmp_indices_0 = LLVM.Value[LLVM.ConstantInt(idx.value_type, 0), rest...]
        tmp_gep_0 = LLVM.gep!(b, source_type, base_ptr, tmp_indices_0)

        tmp_indices_1 = LLVM.Value[LLVM.ConstantInt(idx.value_type, 1), rest...]
        tmp_gep_1 = LLVM.gep!(b, source_type, base_ptr, tmp_indices_1)

        offsets = (
            LLVM.constant_offset(tmp_gep_0, dl),
            LLVM.constant_offset(tmp_gep_1, dl),
        )

        erase!(tmp_gep_0)
        erase!(tmp_gep_1)
        offsets
    end

    (offset_0 !== nothing && offset_1 !== nothing) || return (false, nothing, nothing, 0)
    C = Int(offset_0)
    stride = Int(offset_1) - C

    # The trailing constant indices select a byte offset `inner` into the element.
    # Otherwise, C and base_offset must each individually be a multiple of the
    # element size, they cannot be combined to form one.
    inner = 0
    if !isempty(rest)
        inner = Base.mod(C, sz)
        C -= inner
    end
    (C % sz == 0 && base_offset % sz == 0) || return (false, nothing, nothing, 0)
    if stride % sz == 0 || is_multiple_of(idx, sz, stride)
        return (true, typ, byref, inner)
    end
    return (false, nothing, nothing, 0)
end

"""
    abs_typeof_memory_data(mem, enzyme_ctx, partial, seenphis)

If `mem` is a `GenericMemory` of known concrete type, return `(true, Ptr{T}, BITS_VALUE)`
for a pointer to the start of an element of `mem`, where `T` is the element type.
Otherwise `(false, nothing, nothing)`.

Only non-atomic memory is accepted. The elements of an `AtomicMemory` can carry a lock,
thus the size of `T` is not the distance between elements. A memory of an inline `Union`
is not accepted either, since its selector bytes follow the elements.
"""
function abs_typeof_memory_data(@nospecialize(mem::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing}, partial::Bool, seenphis::Set{LLVM.Instruction})
    @static if VERSION < v"1.11-"
        return (false, nothing, nothing)
    else
        legal, MT, _ = abs_typeof(mem, enzyme_ctx, partial, seenphis)
        (
            legal && MT isa DataType && MT <: GenericMemory && Base.isconcretetype(MT) &&
                MT.parameters[1] === :not_atomic
        ) || return (false, nothing, nothing)
        ET = eltype(MT)
        # The selector bytes of an inline `Union` follow all the elements.
        (Base.isconcretetype(ET) || !Base.allocatedinline(ET)) || return (false, nothing, nothing)
        return (true, Ptr{ET}, GPUCompiler.BITS_VALUE)
    end
end

const TypesNotToDisect = Set{Type}([BigFloat])

# The Julia type of the values a load returns, set by `type_slot_field_loads!`.
const SLOT_FIELD_TYPE = "enzymejl_slot_field_type"

# Named metadata of a module whose slot reloads `type_slot_field_loads!` has typed.
const SLOT_TYPED_MODULE = "enzymejl_slot_typed_module"

# The type of the Julia values that the global slots merged by the phi `phi`, or by
# phis feeding it, hold, if every incoming value is such a slot and they agree, as for
# a phi of `@jl_true` and `@jl_false`; otherwise `nothing`.
function merged_global_slots_type(phi::LLVM.PHIInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Union{Type, Nothing}
    typ = nothing
    todo = LLVM.PHIInst[phi]
    seen = Set{LLVM.PHIInst}()
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        for (v, _) in cur.incoming
            gv, _ = get_base_and_offset(v; offsetAllowed = false, inttoptr = true)
            if isa(gv, LLVM.PHIInst)
                push!(todo, gv)
                continue
            end
            isa(gv, GlobalVariable) || return nothing
            found = julia_value_of_slot(gv, enzyme_ctx)
            found === nothing && (found = julia_global(gv.name))
            found === nothing && return nothing
            vtyp = Core.Typeof(something(found))
            typ === nothing || typ == vtyp || return nothing
            typ = vtyp
        end
    end
    return typ
end

# Empty isbits alternatives have no object payload. A load from the data of a
# boxed union can only access one of its nonempty alternatives. Keep every
# other alternative, including abstract types, so a conflicting layout stays
# unknown. This does not narrow the boxed value itself or its type tag.
function union_load_payload_type(@nospecialize(T::Type))::Type
    if T isa Union
        return Union{union_load_payload_type(T.a), union_load_payload_type(T.b)}
    elseif isbitstype(T) && Core.sizeof(T) == 0
        return Union{}
    end
    return T
end

# The type of the number that `ld` reads from an array with elements of an inline union, such as
# `Union{Nothing, Float64}`, if `ld` only copies it and all members of the union that hold data
# have one concrete type; otherwise `nothing`.
#
# The bytes that select the member follow the elements in the same buffer. So a pointer into the
# buffer has no element type, and a number copied from one array into another was taken for an
# integer: its derivative was lost without an error. A number that is used in a computation gets its
# type from that. Functions that also read these bytes as integers, as `sort` does, are left alone:
# with a type for the copies, type analysis raises an error for them.
function union_element_load_type(ld::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing}, seenphis::Set{LLVM.Instruction})::Union{Type, Nothing}
    legal, T = union_element_type(ld, enzyme_ctx, seenphis)
    (legal && T !== nothing && only_stored(ld, Set{LLVM.Instruction}())) || return nothing
    for bb in ld.parent.parent.blocks, inst in bb.instructions
        (isa(inst, LLVM.LoadInst) && inst != ld && isa(inst.value_type, LLVM.IntegerType)) || continue
        is_element_load(inst) && read_as_integer(inst) || continue
        legal, T2 = union_element_type(inst, enzyme_ctx, seenphis)
        # Another array with a known type of its elements, such as one of indices, does not matter.
        legal && T2 === nothing || return nothing
    end
    return T
end

# Julia marks a load of an element (`jtbaa_arraybuf`) and one of a selector byte
# (`jtbaa_arrayselbyte`) by different TBAA.
function is_element_load(ld::LLVM.LoadInst)::Bool
    md = ld.metadata
    haskey(md, "tbaa") || return false
    ops = md["tbaa"].operands
    return length(ops) >= 2 && md_node_name(ops[2]) == "jtbaa_arraybuf"
end

# Whether the type of the array's elements is known, and the type of the numbers that `ld` reads if
# those elements are an inline union with one type that holds data.
function union_element_type(ld::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing}, seenphis::Set{LLVM.Instruction})::Tuple{Bool, Union{Type, Nothing}}
    is_element_load(ld) || return (false, nothing)
    base = ld.operands[1]
    while isa(base, LLVM.GetElementPtrInst) || isa(base, LLVM.BitCastInst) || isa(base, LLVM.AddrSpaceCastInst)
        base = base.operands[1]
    end
    legal, typ, byref = abs_typeof(base, enzyme_ctx, false, seenphis)
    (legal && byref == GPUCompiler.BITS_VALUE && typ <: Ptr && Base.isconcretetype(typ)) || return (false, nothing)
    U = eltype(typ)
    Base.isbitsunion(U) || return (true, nothing)
    T = union_load_payload_type(U)
    (Base.isconcretetype(T) && Core.sizeof(T) == LLVM.storage_size(ld.parent.parent.parent.datalayout, ld.value_type)) || return (true, nothing)
    return (true, T)
end

# Whether `val` is stored, and used for nothing else.
function only_stored(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Instruction})::Bool
    val in seen && return true
    push!(seen, val)
    stored = false
    for u in val.uses
        user = u.user
        if isa(user, LLVM.StoreInst) && user.operands[1] == val
            stored = true
        elseif isa(user, LLVM.PHIInst)
            only_stored(user, seen) || return false
            stored = true
        else
            return false
        end
    end
    return stored
end

# Whether an instruction other than a copy uses the integer that `ld` reads.
function read_as_integer(ld::LLVM.LoadInst)::Bool
    for u in ld.uses
        user = u.user
        isa(user, LLVM.StoreInst) || isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst) ||
            isa(user, LLVM.BitCastInst) || return true
    end
    return false
end

# Whether the integer `val` is an address that the function follows. Julia 1.10 loads every `Ptr` as an integer.
function followed_as_address(@nospecialize(val::LLVM.Value), seen::Set{LLVM.Instruction})::Bool
    val in seen && return false
    push!(seen, val)
    for u in val.uses
        user = u.user
        isa(user, LLVM.IntToPtrInst) && return true
        (isa(user, LLVM.PHIInst) || isa(user, LLVM.SelectInst)) && followed_as_address(user, seen) && return true
    end
    return false
end

# Whether `inst` loads a reference out of the storage of an array through a `Ptr{T}` (`true`) or a field of a `T`
# (`false`), `offset` bytes behind the pointer. `nothing`: it can be either.
function loads_reference(
        inst::LLVM.LoadInst, @nospecialize(T::Type), offset::Int, enzyme_ctx::Union{EnzymeContext, Nothing},
        seenphis::Set{LLVM.Instruction}
    )::Union{Bool, Nothing}
    loaded = inst.value_type
    # A reference is loaded as a pointer or as an integer of its size.
    loaded isa LLVM.PointerType || loaded == LLVM.IntType(8 * sizeof(Int)) || return false
    is_address_in_array(inst.operands[1], enzyme_ctx, seenphis) && return true
    if !(loaded isa LLVM.PointerType) && !followed_as_address(inst, Set{LLVM.Instruction}())
        # An address that is only counted with has no derivative, as an integer field. A copy can be of anything.
        return read_as_integer(inst) ? false : nothing
    end
    return may_hold_pointer_at(T, Base.mod(offset, max(1, actual_size(T)))) ? nothing : true
end

# Whether an object of the type `T` can have a pointer or a reference `offset` bytes from its start.
function may_hold_pointer_at(@nospecialize(T), offset::Int)::Bool
    while true
        T isa DataType && isconcretetype(T) || return true
        T <: Ptr && return true
        isprimitivetype(T) && return false
        hasfieldcount(T) || return true
        field = 0
        for i in 1:typed_fieldcount(T)
            typed_fieldoffset(T, i) <= offset && (field = i)
        end
        field == 0 && return false
        offset -= Int(typed_fieldoffset(T, field))
        T = typed_fieldtype(T, field)
        allocatedinline(T) || return true
    end
    return
end

function abs_typeof(
        @nospecialize(arg::LLVM.Value), enzyme_ctx::Union{EnzymeContext, Nothing},
        partial::Bool = false, seenphis::Set{LLVM.Instruction} = Set{LLVM.Instruction}()
    )::Union{Tuple{Bool, Type, GPUCompiler.ArgumentCC}, Tuple{Bool, Nothing, Nothing}}
    if (arg.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)) || (arg.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Derived))
        ce, _ = get_base_and_offset(arg; offsetAllowed = false, inttoptr = true)
        if isa(ce, GlobalVariable)
            gname = ce.name
            found = julia_global(gname)
            found === nothing || return (true, Core.Typeof(something(found)), GPUCompiler.BITS_REF)
            stripped = strip_ejl(gname)
            if stripped !== nothing
                found = enzyme_global(stripped, inserted_values(enzyme_ctx))
                found === nothing || return (true, Core.Typeof(unbind(something(found))), GPUCompiler.BITS_REF)
            end
        end
        if isa(ce, LLVM.LoadInst)
            gv = ce.operands[1]
            if isa(gv, LLVM.GlobalVariable)
                found = julia_value_of_slot(gv, enzyme_ctx)
                found === nothing || return (true, Core.Typeof(something(found)), GPUCompiler.BITS_REF)
                ce = slot_initializer_address(gv, ce)
            end
        end
        if isa(ce, LLVM.ConstantInt)
            ptr = reinterpret(Ptr{Cvoid}, convert(UInt, ce))
            val = Base.unsafe_pointer_to_objref(ptr)
            return (true, Core.Typeof(val), GPUCompiler.BITS_REF)
        end
    end

    if isa(arg, ConstantExpr)
        if arg.opcode == LLVM.Opcode.AddrSpaceCast || arg.opcode == LLVM.Opcode.BitCast
            return abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
        end
        # A Julia object's address written into the code as a plain `{}*`, as the
        # incoming values of a phi of `true` and `false` are before their merge is
        # cast to a tracked pointer. An opaque `ptr` can be any address, not only an
        # object's, and Julia 1.12 names these objects with globals anyway.
        ty = arg.value_type
        if arg.opcode == LLVM.Opcode.IntToPtr && isa(ty, LLVM.PointerType) && !LLVM.isopaque(ty) &&
                ty == LLVM.PointerType(LLVM.StructType(LLVMType[]))
            addr = arg.operands[1]
            if isa(addr, LLVM.ConstantInt)
                val = Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, convert(UInt, addr)))
                return (true, Core.Typeof(val), GPUCompiler.BITS_REF)
            end
        end
    end
    if isa(arg, LLVM.BitCastInst) || isa(arg, LLVM.AddrSpaceCastInst) || isa(arg, LLVM.IntToPtrInst)
        return abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
    end

    if isa(arg, LLVM.AllocaInst) || isa(arg, LLVM.CallInst)
        for mdname in ("enzymejl_gc_alloc_rt", "enzymejl_allocart")
            if haskey(arg.metadata, mdname)
                mds = arg.metadata[mdname].operands[1]::MDString
                mds = Base.convert(String, mds)
                ptr = reinterpret(Ptr{Cvoid}, parse(UInt, mds))
                RT = Base.unsafe_pointer_to_objref(ptr)
                return (true, RT, GPUCompiler.MUT_REF)
            end
        end
    end

    if isa(arg, LLVM.CallInst)
        fn = arg.called_operand
        nm = ""
        if isa(fn, LLVM.Function)
            nm = fn.name
        end

        if nm == "julia.pointer_from_objref"
            return abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
        end

        if nm == "julia.gc_loaded"
            legal, res, byref = abs_typeof(arg.operands[2], enzyme_ctx, partial, seenphis)
            if !legal
                # The data pointer of a memory reference points to the start of an
                # element of the memory (the first operand).
                legal, res, byref = abs_typeof_memory_data(arg.operands[1], enzyme_ctx, partial, seenphis)
            end
            return legal, res, byref
        end

        for (fname, ty) in (
                ("jl_box_int64", Int64),
                ("ijl_box_int64", Int64),
                ("jl_box_uint64", UInt64),
                ("ijl_box_uint64", UInt64),
                ("jl_box_int32", Int32),
                ("ijl_box_int32", Int32),
                ("jl_box_uint32", UInt32),
                ("ijl_box_uint32", UInt32),
                ("jl_box_float32", Float32),
                ("ijl_box_float32", Float32),
                ("jl_box_float64", Float64),
                ("ijl_box_float64", Float64),
                ("jl_box_char", Char),
                ("ijl_box_char", Char),
                ("jl_specializations_get_linfo", Core.MethodInstance),
                ("ijl_specializations_get_linfo", Core.MethodInstance),
            )
            if nm == fname
                return (true, ty, GPUCompiler.MUT_REF)
            end
        end

        # Type tag is arg 3
        if nm == "julia.gc_alloc_obj" ||
                nm == "jl_gc_alloc_typed" ||
                nm == "ijl_gc_alloc_typed"
            vals = absint(arg.operands[3], enzyme_ctx, partial, false, #=typetag=# true)
            @assert !(vals[2] isa Core.Binding)
            return (vals[1], vals[2], vals[1] ? GPUCompiler.BITS_REF : nothing)
        end
        # Type tag is arg 3
        if nm == "jl_alloc_genericmemory_unchecked" ||
                nm == "ijl_alloc_genericmemory_unchecked" ||
                nm == "julia.gc_alloc_memory"
            vals = absint(arg.operands[3], enzyme_ctx, partial, true, #=typetag=# true)
            @assert !(vals[2] isa Core.Binding)
            return (vals[1], vals[2], vals[1] ? GPUCompiler.MUT_REF : nothing)
        end
        # Type tag is arg 1
        if nm == "jl_alloc_array_1d" ||
                nm == "ijl_alloc_array_1d" ||
                nm == "jl_alloc_array_2d" ||
                nm == "ijl_alloc_array_2d" ||
                nm == "jl_alloc_array_3d" ||
                nm == "ijl_alloc_array_3d" ||
                nm == "jl_new_array" ||
                nm == "ijl_new_array" ||
                nm == "jl_alloc_genericmemory" ||
                nm == "ijl_alloc_genericmemory"
            vals = absint(arg.operands[1], enzyme_ctx, partial, false, #=typetag=# true)
            @assert !(vals[2] isa Core.Binding)
            return (vals[1], vals[2], vals[1] ? GPUCompiler.MUT_REF : nothing)
        end

        if nm == "jl_new_structt" || nm == "ijl_new_structt"
            vals = absint(arg.operands[1], enzyme_ctx, partial, false, #=typetag=# true)
            @assert !(vals[2] isa Core.Binding)
            return (vals[1], vals[2], vals[1] ? GPUCompiler.MUT_REF : nothing)
        end

        if arg.callconv == 37 || nm == "julia.call"
            index = 1
            if arg.callconv != 37
                fn = first(arg.operands)
                nm = fn.name
                index += 1
            end

            if nm == "jl_f_isdefined" || nm == "ijl_f_isdefined" ||
                    nm == "jl_f_has_free_typevars" || nm == "ijl_f_has_free_typevars"
                return (true, Bool, GPUCompiler.MUT_REF)
            end

            if nm == "jl_f_apply_type" || nm == "ijl_f_apply_type"
                legal, val = absint(arg, enzyme_ctx, false)
                if legal
                    return (true, Core.Typeof(unbind(val)), GPUCompiler.BITS_REF)
                end
                if partial
                    index += 1
                    if index <= length(arg.arguments)
                        legal_ty, Ty = absint(arg.arguments[index], enzyme_ctx, false)
                        if legal_ty
                            Ty = unbind(Ty)
                            if Ty isa Core.TypeofVararg
                                return (true, Core.TypeofVararg, GPUCompiler.BITS_REF)
                            elseif Ty === Union
                                return (true, Union{Type, TypeVar}, GPUCompiler.BITS_REF)
                            else
                                return (true, Type, GPUCompiler.BITS_REF)
                            end
                        end
                    end
                    return (true, Union{Type, Core.TypeofVararg, TypeVar}, GPUCompiler.BITS_REF)
                end
                return (false, nothing, nothing)
            end

            if nm == "jl_new_structv" || nm == "ijl_new_structv"
                @assert index == 2
                vals = absint(arg.operands[index], enzyme_ctx, partial, false, #=typetag=# true)
                @assert !(vals[2] isa Core.Binding)
                return (vals[1], vals[2], vals[1] ? GPUCompiler.MUT_REF : nothing)
            end

            if nm == "jl_f_tuple" || nm == "ijl_f_tuple"
                index += 1
                found = Union{Type, TypeVar}[]
                unionalls = TypeVar[]
                legal = true
                for sarg in @view arg.arguments[index:end]
                    slegal, foundv, _ = abs_typeof(sarg, enzyme_ctx, partial, seenphis)
                    if slegal
                        push!(found, foundv)
                    elseif partial
                        foundv = TypeVar(Symbol("sarg" * string(sarg)))
                        push!(found, foundv)
                        push!(unionalls, foundv)
                    else
                        legal = false
                        break
                    end
                end
                if legal
                    res = Tuple{found...}
                    for u in unionalls
                        res = UnionAll(u, res)
                    end
                    return (true, res, GPUCompiler.BITS_REF)
                end
            end

            if nm == "jl_f__apply_iterate" || nm == "ijl_f__apply_iterate"
                index += 1
                legal, iterfn = absint(arg.operands[index], enzyme_ctx)
                iterfn = unbind(iterfn)
                index += 1
                if legal && iterfn == Base.iterate
                    legal0, combfn = absint(arg.operands[index], enzyme_ctx)
                    combfn = unbind(combfn)
                    index += 1
                    if legal0 && combfn == Core.apply_type && partial
                        return (true, Type, GPUCompiler.BITS_REF)
                    end
                    resvals = Type[]
                    while index != length(arg.operands)
                        legal, pval, _ = abs_typeof(arg.operands[index], enzyme_ctx, partial, seenphis)
                        if !legal
                            break
                        end
                        push!(resvals, pval)
                        index += 1
                    end
                    if legal0 && legal && combfn == Base.tuple && partial && length(resvals) == 1
                        if resvals[1] <: Vector
                            return (true, Tuple{Vararg{eltype(resvals[1])}}, GPUCompiler.BITS_REF)
                        end
                    end
                end
            end

            # A dynamic call of `Core.Compiler.return_type` (which `Base._return_type`
            # is) returns a Julia type, whatever it is asked about. Only the kind of
            # type is unknown, so the answer is partial, as `Core.apply_type`'s above.
            if partial && haskey(generic_method_offsets, nm)
                offset, _ = generic_method_offsets[nm]
                legal, callee = absint(arg.operands[index + offset - 1], enzyme_ctx)
                if legal && unbind(callee) === Core.Compiler.return_type
                    return (true, Type, GPUCompiler.BITS_REF)
                end
            end
        end

        if nm == "julia.call"
            fn = arg.operands[1]
            nm = ""
            if isa(fn, LLVM.Function)
                nm = fn.name
            end

        end

        if nm == "jl_array_copy" || nm == "ijl_array_copy"
            legal, RT, _ = abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
            if legal
                if !(RT <: Array)
                    return (false, nothing, nothing)
                end
                return (legal, RT, GPUCompiler.MUT_REF)
            end
            return (legal, RT, nothing)
        end

        if nm == "jl_reshape_array" || nm == "ijl_reshape_array"
            vals = absint(arg.operands[1], enzyme_ctx, partial, false, #=typetag=# true)
            return (vals[1], vals[2], vals[1] ? GPUCompiler.MUT_REF : nothing)
        end
        @static if VERSION < v"1.11-"
        else
            if nm == "jl_genericmemory_copy_slice" || nm == "ijl_genericmemory_copy_slice"
                legal, RT, _ = abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
                if legal
                    @assert RT <: Memory
                    return (legal, RT, GPUCompiler.MUT_REF)
                end
                return (legal, RT, nothing)
            end
        end

        if nm == "jl_get_nth_field_checked" || nm == "ijl_get_nth_field_checked"
            if length(arg.arguments) == 2 && isa(arg.operands[2], LLVM.ConstantInt)
                idx = convert(Int, arg.operands[2]) + 1
                legal, obj = absint(arg.operands[1], enzyme_ctx, partial)
                if legal
                    obj = unbind(obj)
                    if !ismutable(obj) && 1 <= idx <= Base.nfields(obj) && isdefined(obj, idx)
                        ft = Core.Typeof(getfield(obj, idx))
                        return (true, ft, ismutabletype(ft) ? GPUCompiler.MUT_REF : GPUCompiler.BITS_REF)
                    end
                end
                legal, typ, _ = abs_typeof(arg.operands[1], enzyme_ctx, partial, seenphis)
                if legal && Base.isconcretetype(typ) && 1 <= idx <= fieldcount(typ)
                    ft = fieldtype(typ, idx)
                    if partial || Base.isconcretetype(ft)
                        return (true, ft, ismutabletype(ft) ? GPUCompiler.MUT_REF : GPUCompiler.BITS_REF)
                    end
                end
            end
        end

        # The value a Julia function returns directly, i.e. without an sret
        # buffer. A boxed return is a tracked pointer to the object. `japi1` and
        # `jlcapi` wrappers carry the same `enzymejl_rt` but box every return,
        # so the call's LLVM type must match the specsig return as well.
        _, RT = enzyme_custom_extract_mi(arg, false)
        if RT !== nothing && (partial || isconcretetype(RT))
            llrt, sret, returnRoots = get_return_info(RT)
            if sret === nothing
                ty = arg.value_type
                tracked = isa(ty, LLVM.PointerType) && ty.addrspace == Tracked
                if llrt == RT && !tracked && ty == convert(LLVMType, RT)
                    return (true, RT, GPUCompiler.BITS_VALUE)
                elseif llrt == Ptr{RT} && tracked
                    return (true, RT, GPUCompiler.MUT_REF)
                elseif llrt == Any && tracked
                    return (true, RT, GPUCompiler.BITS_REF)
                end
            end
        end
    end

    if isa(arg, LLVM.LoadInst)
        # A pointer reloaded from a stack slot whose writes all store values of
        # one Julia type (`type_slot_field_loads!`).
        md = arg.metadata
        if haskey(md, SLOT_FIELD_TYPE)
            ops = (md[SLOT_FIELD_TYPE]).operands
            T = Base.unsafe_pointer_to_objref(reinterpret(Ptr{Cvoid}, parse(UInt, convert(String, ops[1]::MDString))))
            return (true, T, GPUCompiler.ArgumentCC(parse(Int, convert(String, ops[2]::MDString))))
        end
        # Such a reload without the tag, in a module whose reloads were typed: libEnzyme
        # differentiates a copy of the function that it first simplifies, and the loads
        # it writes there carry none. The type is read off the slot's writes as the
        # function stands (`slot_reload_type`), ahead of the typing below as the tag is:
        # for a slot libEnzyme moved to the heap, that typing answers `Any`. `seenphis`
        # also holds the slots being typed.
        reload = slot_reload_type(arg, enzyme_ctx, seenphis)
        reload === nothing || return (true, reload[1], reload[2])
        ce, _ = get_base_and_offset(arg.operands[1]; offsetAllowed = false, inttoptr = true)
        if isa(ce, GlobalVariable)
            found = julia_value_of_slot(ce, enzyme_ctx)
            found === nothing || return (true, Core.Typeof(something(found)), GPUCompiler.BITS_REF)
            found = julia_global(ce.name)
            found === nothing || return (true, Core.Typeof(something(found)), GPUCompiler.BITS_REF)
        end
        if isa(ce, LLVM.PHIInst)
            typ = merged_global_slots_type(ce, enzyme_ctx)
            typ === nothing || return (true, typ, GPUCompiler.BITS_REF)
        end
        # The address can be a constant expression, as for a field of an object that a global
        # names. Its offset needs the data layout, which `inst` gives.
        larg, offset = get_base_and_offset(arg.operands[1]; inst = arg)
        legal, typ, byref = abs_typeof(larg, enzyme_ctx, false, seenphis)
        if !legal && isa(larg, LLVM.GetElementPtrInst)
            # e.g. `gep {ptr, i64}, %arrayptr, i64 %i, i32 1`: a field of an
            # array element, at an offset `inner` into the element.
            legal, typ, byref, inner = abs_typeof_variable_gep(larg, enzyme_ctx, false, seenphis)
            if legal
                offset += inner
            end
        end
        if !legal && larg.value_type == LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
            tested = tested_type(larg, arg, enzyme_ctx, seenphis)
            if tested !== nothing
                legal, typ, byref = true, tested, ismutabletype(tested) ? GPUCompiler.MUT_REF : GPUCompiler.BITS_REF
            end
        end

        if !legal
            element = union_element_load_type(arg, enzyme_ctx, seenphis)
            element === nothing || return (true, element, GPUCompiler.BITS_VALUE)
        end

        dl = arg.parent.parent.parent.datalayout

        shouldLoad = true

        if legal && typ <: Ptr && Base.isconcretetype(typ) && byref === GPUCompiler.BITS_VALUE
            ET = eltype(typ)
            byref = GPUCompiler.MUT_REF
            typ = ET
            # A `Ptr{T}` with a `T` that is not stored inline can point to the storage of an array, which holds
            # references, or to the fields of a `T`, as a pointer from C and as `unsafe_load` reads it. A structure of
            # CHOLMOD is never in such an array. x/ref https://github.com/EnzymeAD/Enzyme.jl/issues/2085
            reference = !Base.allocatedinline(typ) && !is_cholmod_struct(typ)
            if reference && is_ambiguous_pointee(typ)
                reads = loads_reference(arg, typ, offset, enzyme_ctx, seenphis)
                reads === nothing && return (false, nothing, nothing)
                reference = reads
            end
            if reference
                shouldLoad = false
                offset = Base.mod(offset, sizeof(Int))
            else
                sz = max(1, actual_size(ET))
                offset = Base.mod(offset, sz)
            end
        end

        if legal && shouldLoad && typ isa Union && offset >= 0 &&
                (byref === GPUCompiler.MUT_REF || byref === GPUCompiler.BITS_REF)
            typ = union_load_payload_type(typ)
        end

        if legal && (byref === GPUCompiler.MUT_REF || byref === GPUCompiler.BITS_REF) && Base.isconcretetype(typ)
            if shouldLoad
                byref = GPUCompiler.BITS_VALUE
            end

            legal = true
            sz = arg.value_type == LLVM.IntType(1) ? 1 : LLVM.storage_size(dl, arg.value_type)
            is_padded = false

            while offset != 0 && legal
                @assert Base.isconcretetype(typ)
                seen = false
                lasti = 1
                parent_typ = typ

                for i in 1:typed_fieldcount(parent_typ)
                    fo = typed_fieldoffset(parent_typ, i)
                    if fo == offset && (i == typed_fieldcount(parent_typ) || typed_fieldoffset(parent_typ, i + 1) != offset)
                        offset = 0
                        if in(parent_typ, TypesNotToDisect)
                            legal = false
                        end
                        next_offset = i == typed_fieldcount(parent_typ) ? actual_size(parent_typ) : typed_fieldoffset(parent_typ, i + 1)
                        typ = typed_fieldtype(parent_typ, i)
                        if sz > actual_size(typ) && fo + sz <= next_offset
                            is_padded = true
                        else
                            is_padded = false
                        end
                        if !Base.allocatedinline(typ)
                            if byref !== GPUCompiler.BITS_VALUE
                                legal = false
                            end
                            byref = GPUCompiler.MUT_REF
                        end
                        seen = true
                        break
                    elseif fo > offset
                        offset = offset - typed_fieldoffset(parent_typ, lasti)
                        if in(parent_typ, TypesNotToDisect)
                            legal = false
                        end
                        next_offset = fo
                        cur_fo = typed_fieldoffset(parent_typ, lasti)
                        typ = typed_fieldtype(parent_typ, lasti)
                        if offset == 0
                            if sz > actual_size(typ) && cur_fo + sz <= next_offset
                                is_padded = true
                            else
                                is_padded = false
                            end
                            if !Base.allocatedinline(typ)
                                if byref !== GPUCompiler.BITS_VALUE
                                    legal = false
                                end
                                byref = GPUCompiler.MUT_REF
                            end
                        else
                            is_padded = false
                            if !Base.isconcretetype(typ) || !Base.allocatedinline(typ)
                                legal = false
                            end
                        end
                        seen = true
                        break
                    end

                    if (i != typed_fieldcount(parent_typ) && fo != typed_fieldoffset(parent_typ, i + 1)) ||
                            (i == typed_fieldcount(parent_typ) && fo != actual_size(parent_typ))
                        lasti = i
                    end
                end
                if !seen && typed_fieldcount(parent_typ) > 0
                    offset = offset - typed_fieldoffset(parent_typ, lasti)
                    if in(parent_typ, TypesNotToDisect)
                        legal = false
                    end
                    next_offset = actual_size(parent_typ)
                    cur_fo = typed_fieldoffset(parent_typ, lasti)
                    typ = typed_fieldtype(parent_typ, lasti)
                    if offset == 0
                        if sz > actual_size(typ) && cur_fo + sz <= next_offset
                            is_padded = true
                        else
                            is_padded = false
                        end
                        if !Base.allocatedinline(typ)
                            if byref !== GPUCompiler.BITS_VALUE
                                legal = false
                            end
                            byref = GPUCompiler.MUT_REF
                        end
                    else
                        is_padded = false
                        if !Base.isconcretetype(typ) || !Base.allocatedinline(typ)
                            legal = false
                        end
                    end
                    seen = true
                end
                if !seen
                    legal = false
                end
            end

            typ2 = typ
            while legal
                # A reference to a non-inline field is pointer-sized. A wider load
                # (e.g. a memcpy of a closure that inlines such a field alongside
                # others) spans several fields and has no single Julia type.
                if byref !== GPUCompiler.BITS_VALUE && sz != sizeof(Int)
                    legal = false
                    break
                end
                should_recurse(typ2, arg.value_type, byref, dl) || break
                if is_padded
                    break
                end
                if !Base.isconcretetype(typ2)
                    legal = false
                    break
                end
                idx, _ = first_non_ghost(typ2)
                if idx != -1
                    if in(typ2, TypesNotToDisect)
                        legal = false
                    end
                    typ2 = typed_fieldtype(typ2, idx)
                    if Base.allocatedinline(typ2)
                        if byref === GPUCompiler.BITS_VALUE
                            continue
                        end
                        legal = false
                        break
                    else
                        if byref !== GPUCompiler.BITS_VALUE
                            legal = false
                            break
                        end
                        byref = GPUCompiler.MUT_REF
                        continue
                    end
                end
                legal = false
                break
            end
            if legal
                return (true, typ2, byref)
            end
        end
    end

    if isa(arg, LLVM.ExtractValueInst)
        larg = arg.operands[1]
        offset = collect(Cuint, arg.indices)
        found, typ, byref = abs_typeof(larg, enzyme_ctx, partial, seenphis)
        if !found
            return (false, nothing, nothing)
        end
        if byref === GPUCompiler.BITS_VALUE
            ltyp = typ
            for ind in offset
                if !Base.isconcretetype(typ)
                    throw(AssertionError("Illegal absint of $(string(arg)) ltyp=$ltyp, typ=$typ, offset=$offset, ind=$ind"))
                end
                cnt = 0
                desc = Base.DataTypeFieldDesc(typ)
                if in(typ, TypesNotToDisect)
                    return (false, nothing, nothing)
                end
                for i in 1:fieldcount(typ)
                    styp = typed_fieldtype(typ, i)
                    if isghostty(styp)
                        continue
                    end

                    # Extra i8 at the end of an inline union type
                    inline_union = !desc[i].isptr && styp isa Union
                    if cnt == ind
                        typ = styp
                        if inline_union
                            typ = remove_nothing_from_union_type(typ)
                        end
                        break
                    end
                    cnt += 1
                    if inline_union
                        if cnt == ind
                            typ = UInt8
                            break
                        end
                        cnt += 1
                    end
                end
            end
            if Base.allocatedinline(typ)
                return (true, typ, GPUCompiler.BITS_VALUE)
            else
                return (true, typ, GPUCompiler.MUT_REF)
            end
        end
    end

    if isa(arg, LLVM.GetElementPtrInst) && !all(Base.Fix2(isa, LLVM.ConstantInt), @view arg.operands[2:end])
        legal, typ, byref, inner = abs_typeof_variable_gep(arg, enzyme_ctx, partial, seenphis)
        if legal && inner == 0
            return (true, typ, byref)
        end
    end

    if isa(arg, LLVM.PHIInst)
        if arg in seenphis
            return (false, nothing, nothing)
        end
        todo = LLVM.PHIInst[arg]
        ops = LLVM.Value[]
        seen = Set{LLVM.PHIInst}()
        legal = true
        while length(todo) > 0
            cur = pop!(todo)
            if cur in seen
                continue
            end
            push!(seen, cur)
            for (v, _) in cur.incoming
                v2, off = get_base_and_offset(v, inttoptr = false, addrcast = false)
                if off != 0
                    if isa(v, LLVM.Instruction) && any(Base.Fix2(==, arg), v.operands)
                        legal = false
                        break
                    end
                    push!(ops, v)
                elseif v2 isa LLVM.PHIInst
                    push!(todo, v2)
                else
                    if isa(v2, LLVM.Instruction) && any(Base.Fix2(==, arg), v2.operands)
                        legal = false
                        break
                    end
                    push!(ops, v2)
                end
            end
        end
        if legal
            resvals = nothing
            seenphis2 = copy(seenphis)
            push!(seenphis2, arg)
            for op in ops
                tmp = abs_typeof(op, enzyme_ctx, partial, seenphis2)
                if resvals === nothing
                    resvals = tmp
                else
                    if tmp[1] == false || resvals[1] == false
                        resvals = (false, nothing, nothing)
                        break
                    elseif tmp[2] == resvals[2] && (tmp[3] == resvals[3] || (in(tmp[3], (GPUCompiler.BITS_REF, GPUCompiler.MUT_REF)) && in(resvals[3], (GPUCompiler.BITS_REF, GPUCompiler.MUT_REF))))

                        continue
                    elseif partial
                        resvals = (true, Union{resvals[2], tmp[2]}, GPUCompiler.BITS_REF)
                    else
                        resvals = (false, nothing, nothing)
                        break
                    end
                end
            end
            if resvals !== nothing
                return resvals
            end
        end
    end

    if isa(arg, LLVM.Argument)
        f = arg.parent
        idx = only([i for (i, v) in enumerate(f.parameters) if v == arg])
        typ, byref = enzyme_extract_parm_type(f, idx, false) #=error=#
        if typ !== nothing
            return (true, typ, byref)
        end
    end

    legal, val = absint(arg, enzyme_ctx, partial)
    if legal
        val = unbind(val)
        return (true, Core.Typeof(val), GPUCompiler.BITS_REF)
    end
    return (false, nothing, nothing)
end

@inline function is_zero(@nospecialize(x::LLVM.Value))::Bool
    if x isa LLVM.ConstantInt
        return LLVM.isnull(x)
    end
    return false
end

function abs_cstring(@nospecialize(arg::LLVM.Value))::Tuple{Bool, String}
    ce = arg
    while isa(ce, ConstantExpr)
        if ce.opcode == LLVM.Opcode.AddrSpaceCast || ce.opcode == LLVM.Opcode.BitCast || ce.opcode == LLVM.Opcode.IntToPtr
            ce = ce.operands[1]
        elseif ce.opcode == LLVM.Opcode.GetElementPtr
            if all(is_zero, @view ce.operands[2:end])
                ce = ce.operands[1]
            else
                break
            end
        else
            break
        end
    end

    larg = nothing
    if ce isa LLVM.GlobalAlias
        larg = ce.aliasee
    elseif isa(ce, LLVM.GlobalVariable)
        larg = ce.initializer
    end

    if larg !== nothing
        # drop the last character, the terminating NUL of a C string
        if isstring(larg)
            str = String(larg)
            return (true, String(codeunits(str)[1:(end - 1)]))
        elseif isa(larg, LLVM.ConstantArray) && larg.value_type.element_type == LLVM.IntType(8)
            return (true, String(map(Base.Fix1(convert, UInt8), collect(larg.elements)[1:(end - 1)])))
        end
    end
    return (false, "")
end
