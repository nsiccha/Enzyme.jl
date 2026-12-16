# libEnzyme creates the shadow of an allocation only in the reverse pass when nothing in
# the forward pass reads a reference back from it (`backwardsOnlyShadows` without
# `primalInitialize`). In the augmented forward pass it then replaces the shadow by its
# undefined value, which for a garbage-collected pointer is `jl_nothing`
# (`julia_undef_value_for_type`), and leaves out its own stores into the shadow.
#
# A handler that fills shadow memory itself cannot do the same when it emits its store:
# libEnzyme visits the instructions of a block last to first, so the handler of a call
# runs while the shadow of an allocation above it is still a placeholder. The store it
# emits becomes a store through `jl_nothing` once the placeholder is replaced, and writes
# past the `nothing` singleton in the system image.
#
# The rule handler does that for the shadow a custom rule returns through an `sret`
# buffer. From Julia 1.12 the buffer of a record of references and numbers, such as
# `Tuple{Matrix{Float64}, Float64}`, is such an allocation: the callee writes the
# references into a separate array of return roots, so only numbers are loaded from the
# buffer. Every such derivative stored a number eight bytes past `nothing`, where Julia
# 1.13 keeps the cached box of `Int32(-512)` and Julia 1.12 the empty `Symbol`.
#
# So once libEnzyme has returned, every store whose address is derived from `jl_nothing`
# is removed. Such memory does not exist in that pass, and `nothing` has no fields, so no
# other code stores through it. The reverse pass allocates the shadow and zeroes it.
#
# The undefined value of a batch of shadows is a constant array of `jl_nothing`, from
# which a handler extracts the shadow of each derivative, so addresses are followed
# through such constants too.
#
# Such a shadow is also passed on: when the allocation is the `sret` buffer of a call to
# a differentiated function, the augmented call receives it as the buffer of its shadow
# return. Nothing reads that buffer in that pass, and what the call writes there is
# dropped like the stores above. `fix_decayaddr!` must then not copy the buffer through
# `nothing` around the call (see there).

# Whether `user` computes an address from its first operand by a cast or an offset.
function is_address_computation(@nospecialize(user::LLVM.Value))::Bool
    if user isa LLVM.ConstantExpr
        op = user.opcode
        return op == LLVM.Opcode.BitCast || op == LLVM.Opcode.AddrSpaceCast || op == LLVM.Opcode.GetElementPtr
    end
    return user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst || user isa LLVM.GetElementPtrInst
end

# Whether `value` is a constant array or struct written out element by element.
is_constant_record(@nospecialize(value::LLVM.Value))::Bool =
    value isa LLVM.ConstantArray || value isa LLVM.ConstantStruct

# The element that the `extractvalue` instruction `inst` takes from the constant `record`,
# or `nothing` when its indices leave the written-out arrays and structs.
function extracted_element(@nospecialize(record::LLVM.Value), inst::LLVM.ExtractValueInst)
    element = record
    indices = LLVM.API.LLVMGetIndices(inst)
    for i in 1:Int(LLVM.API.LLVMGetNumIndices(inst))
        is_constant_record(element) || return nothing
        element = element.operands[unsafe_load(indices, i) + 1]
    end
    return element
end

"""
    undefined_shadow_addresses(mod)::Set{LLVM.Value}

`jl_nothing` and every address computed from it by a cast or an offset, also through
the constant arrays and structs that hold one (the undefined value of a batch of
shadows). Empty when the module does not use `jl_nothing`.
"""
function undefined_shadow_addresses(mod::LLVM.Module)::Set{LLVM.Value}
    addresses = Set{LLVM.Value}()
    haskey(mod.globals, "ejl_jl_nothing") || return addresses
    root = mod.globals["ejl_jl_nothing"]
    push!(addresses, root)
    pending = LLVM.Value[root]
    records = LLVM.Value[]
    seen_records = Set{LLVM.Value}()
    while !isempty(pending) || !isempty(records)
        # Follow addresses first so every constant address is known when we
        # check which element an extractvalue takes from a constant record.
        from_record = isempty(pending)
        value = from_record ? pop!(records) : pop!(pending)
        for use in value.uses
            user = use.user
            if is_constant_record(user)
                Base.in!(user, seen_records) || push!(records, user)
                continue
            elseif from_record
                user isa LLVM.ExtractValueInst || continue
                element = extracted_element(value, user)
                element !== nothing && element in addresses || continue
            else
                is_address_computation(user) && user.operands[1] == value || continue
            end
            Base.in!(user, addresses) || push!(pending, user)
        end
    end
    return addresses
end

function remove_undefined_shadow_stores!(mod::LLVM.Module)::Bool
    stores = Set{LLVM.StoreInst}()
    for address in undefined_shadow_addresses(mod), use in address.uses
        user = use.user
        # Storing `nothing` itself somewhere is an ordinary store.
        user isa LLVM.StoreInst && user.operands[2] == address && push!(stores, user)
    end
    for store in stores
        LLVM.erase!(store)
    end
    return !isempty(stores)
end
