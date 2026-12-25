# The first chunk of a tape arena in the frame of the derivative (repair `tape_frame_chunk`).
#
# libEnzyme cuts the small caches of a combined Reverse derivative out of chunks
# (`TAPE_ARENA_RESERVE`), which it frees before the derivative returns (`TAPE_ARENA_RELEASE`).
# The state of an arena is `{ chunk, bytes used, bytes }`, a local variable of the derivative
# that starts as zeros, and each chunk begins with `TAPE_CHUNK_HEADER` bytes that hold the
# address of the next chunk to free. The first reservation took a chunk of at least 256 bytes
# with `malloc`, which borrows the workspace of the task as well (`tape_workspace.jl`). For a
# loop of a few rounds that took longer than all other work of the gradient.
#
# Here the arena starts with a chunk of that size beside its state in the frame, so a derivative
# whose small caches fit calls neither `malloc` nor `free` and borrows no workspace. What does
# not fit goes to further chunks as before. The function that frees the chunks passes over the
# one in the frame, wherever later chunks were linked before or after it.
#
# State and chunk are one variable: libEnzyme declares that `TAPE_ARENA_RESERVE` accesses only
# the memory of its arguments and memory the caller cannot see, and it links a large chunk
# through the header of the current one.

const TAPE_ARENA_STATE_BYTES = 24
const TAPE_CHUNK_HEADER = 16
const TAPE_FRAME_CHUNK_BYTES = 256
const TAPE_FRAME_RELEASE = "__enzyme_caller_tape_frame_release"

# Whether the call `taker` of `TAPE_ARENA_RESERVE` may find room in a chunk that its arena
# started with. The first call for an arena that starts empty takes a chunk with `malloc`, which
# makes the derivative borrow a workspace (`scoped_tape_takers`). A variable that holds only the
# state of an arena has no room for a chunk.
function may_reserve_in_frame(taker::LLVM.CallInst, layout::LLVM.DataLayout)::Bool
    arena, _ = constant_field_pointer(first(LLVM.arguments(taker)))
    arena isa LLVM.AllocaInst || return true
    return Int(LLVM.storage_size(layout, LLVM.allocated_type(arena))) > TAPE_ARENA_STATE_BYTES
end

# How a function uses the state of an arena that may start with a chunk in its frame.
struct TapeArenaUses
    # The lifetime markers, then the casts and addresses that only they and the stores use.
    markers::Vector{LLVM.Instruction}
    addresses::Vector{LLVM.Instruction}
    # The stores of zeros the arena starts with, in one block, and the last of them.
    zeros::Vector{LLVM.StoreInst}
    last_zero::Base.RefValue{Union{Nothing, LLVM.StoreInst}}
    releases::Vector{LLVM.CallInst}
end

function is_lifetime_marker(@nospecialize(inst::LLVM.Value))::Bool
    inst isa LLVM.CallInst || return false
    callee = LLVM.called_operand(inst)
    return callee isa LLVM.Function && startswith(LLVM.name(callee), "llvm.lifetime.")
end

# Add `store` to the stores of zeros `uses` if it writes only zeros, `offset` bytes into the
# state of the arena. `zeroed` tells which bytes of the state they write.
function add_arena_zero!(uses::TapeArenaUses, zeroed::BitVector, store::LLVM.StoreInst, @nospecialize(address::LLVM.Value), offset::Int, layout::LLVM.DataLayout)::Bool
    value, pointer = LLVM.operands(store)
    pointer == address && value isa LLVM.Constant && LLVM.isnull(value) || return false
    bytes = (offset + 1):(offset + Int(LLVM.storage_size(layout, LLVM.value_type(value))))
    checkbounds(Bool, zeroed, bytes) && !any(view(zeroed, bytes)) || return false
    zeroed[bytes] .= true
    push!(uses.zeros, store)
    return true
end

# Find the last of the stores of zeros, or return `false` if they are not in one block or the
# arena is used between them.
function order_arena_zeros!(uses::TapeArenaUses, arena::LLVM.AllocaInst)::Bool
    left = length(uses.zeros)
    for inst in LLVM.instructions(LLVM.parent(first(uses.zeros)))
        if inst isa LLVM.StoreInst && inst in uses.zeros
            left -= 1
            if left == 0
                uses.last_zero[] = inst
                return true
            end
        elseif left < length(uses.zeros) && inst isa LLVM.CallInst && !is_lifetime_marker(inst)
            arena in LLVM.arguments(inst) && return false
        end
    end
    return false
end

# The uses of `arena`, or `nothing` if one is not known to leave its chunks to `release`.
function tape_arena_uses(arena::LLVM.AllocaInst, release::LLVM.Function, layout::LLVM.DataLayout)::Union{Nothing, TapeArenaUses}
    uses = TapeArenaUses(
        LLVM.Instruction[], LLVM.Instruction[], LLVM.StoreInst[],
        Ref{Union{Nothing, LLVM.StoreInst}}(nothing), LLVM.CallInst[],
    )
    zeroed = falses(Int(LLVM.storage_size(layout, LLVM.allocated_type(arena))))
    for use in LLVM.uses(arena)
        user = LLVM.user(use)
        if user isa LLVM.StoreInst
            add_arena_zero!(uses, zeroed, user, arena, 0, layout) || return nothing
        elseif user isa LLVM.GetElementPtrInst
            # The optimizer stores the zeros field by field.
            offset = constant_gep_offset(user)
            offset === nothing && return nothing
            for field_use in LLVM.uses(user)
                store = LLVM.user(field_use)
                store isa LLVM.StoreInst || return nothing
                add_arena_zero!(uses, zeroed, store, user, offset, layout) || return nothing
            end
            push!(uses.addresses, user)
        elseif user isa LLVM.BitCastInst
            for cast_use in LLVM.uses(user)
                marker = LLVM.user(cast_use)
                is_lifetime_marker(marker) || return nothing
                push!(uses.markers, marker)
            end
            push!(uses.addresses, user)
        elseif is_lifetime_marker(user)
            push!(uses.markers, user)
        elseif user isa LLVM.CallInst
            callee = LLVM.called_operand(user)
            # Another module may hold the code of a function without a body here.
            callee isa LLVM.Function && !isempty(LLVM.blocks(callee)) || return nothing
            count(==(arena), LLVM.arguments(user)) == 1 || return nothing
            callee == release && push!(uses.releases, user)
        else
            return nothing
        end
    end
    all(zeroed) && !isempty(uses.releases) && order_arena_zeros!(uses, arena) || return nothing
    return uses
end

# `TAPE_FRAME_RELEASE`, a new internal function of `mod` that frees the chunks of an arena as
# `release` does, except for the one in the frame, its second argument.
function tape_frame_release_function!(
        mod::LLVM.Module, builder::LLVM.IRBuilder, release::LLVM.Function, free::LLVM.Function, T_arena::LLVM.StructType,
    )
    haskey(mod.functions, TAPE_FRAME_RELEASE) && return mod.functions[TAPE_FRAME_RELEASE]
    T_chunk = LLVM.PointerType(LLVM.Int8Type())
    T_state = only(LLVM.parameters(LLVM.function_type(release)))
    fty = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_state, T_chunk])
    fn = LLVM.Function(mod, TAPE_FRAME_RELEASE, fty)
    fn.linkage = LLVM.Linkage.Internal
    push!(LLVM.function_attributes(fn), LLVM.EnumAttribute(:nounwind))
    state, frame_chunk = LLVM.parameters(fn)
    entry, check, visit, give, done =
        (LLVM.BasicBlock(fn, name) for name in ("entry", "check", "visit", "give", "done"))
    LLVM.position!(builder, LLVM.at_end(entry))
    first_chunk = LLVM.load!(builder, T_chunk, LLVM.struct_gep!(builder, T_arena, state, 0))
    LLVM.br!(builder, check)
    LLVM.position!(builder, LLVM.at_end(check))
    chunk = LLVM.phi!(builder, T_chunk)
    LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, chunk, LLVM.null(T_chunk)), done, visit)
    LLVM.position!(builder, LLVM.at_end(visit))
    next = LLVM.load!(builder, T_chunk, LLVM.bitcast!(builder, chunk, LLVM.PointerType(T_chunk)))
    LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, chunk, frame_chunk), check, give)
    LLVM.position!(builder, LLVM.at_end(give))
    LLVM.call!(builder, LLVM.function_type(free), free, LLVM.Value[chunk])
    LLVM.br!(builder, check)
    LLVM.position!(builder, LLVM.at_end(done))
    LLVM.ret!(builder)
    append!(LLVM.incoming(chunk), [(first_chunk, entry), (next, visit), (next, give)])
    return fn
end

"""
    use_tape_frame_chunks!(mod)::Bool

Let each tape arena of the derivative in `mod` start with a chunk of `TAPE_FRAME_CHUNK_BYTES`
in the frame of the function that holds its state (repair `tape_frame_chunk`). An arena that
`mod` uses in a way not known here stays as it is. Call it only on code that runs, after keeping
any copy an outer derivative imports, and before `post_optimize!`.
"""
function use_tape_frame_chunks!(mod::LLVM.Module)::Bool
    tape_pool_enabled(mod) || return false
    all(name -> haskey(mod.functions, name), (TAPE_ARENA_RESERVE, TAPE_ARENA_RELEASE, "free")) || return false
    release, free = mod.functions[TAPE_ARENA_RELEASE], mod.functions["free"]
    isempty(LLVM.blocks(release)) && return false
    T_byte = LLVM.Int8Type()
    T_chunk = LLVM.PointerType(T_byte)
    T_size = LLVM.Int64Type()
    T_arena = LLVM.StructType(LLVM.LLVMType[T_chunk, T_size, T_size])
    arenas = LLVM.AllocaInst[]
    for use in LLVM.uses(release)
        call = LLVM.user(use)
        call isa LLVM.CallInst && LLVM.called_operand(call) == release || return false
        # A function that releases an arena it was given would free the chunk in the frame.
        arena = first(LLVM.arguments(call))
        arena isa LLVM.AllocaInst || return false
        LLVM.allocated_type(arena) == T_arena || return false
        arena in arenas || push!(arenas, arena)
    end
    changed = false
    # The 24 bytes of the state, padded to the alignment of `malloc`, then the chunk.
    T_frame = LLVM.StructType(
        LLVM.LLVMType[T_arena, T_size, LLVM.ArrayType(T_byte, TAPE_CHUNK_HEADER + TAPE_FRAME_CHUNK_BYTES)],
    )
    layout = LLVM.datalayout(mod)
    @dispose builder = LLVM.IRBuilder() begin
        for arena in arenas
            uses = tape_arena_uses(arena, release, layout)
            uses === nothing && continue
            frame_release = tape_frame_release_function!(mod, builder, release, free, T_arena)
            LLVM.position!(builder, LLVM.before(arena))
            frame = LLVM.alloca!(builder, T_frame, "enzyme_tape_frame")
            LLVM.alignment!(frame, TAPE_CHUNK_HEADER)
            state = LLVM.struct_gep!(builder, T_frame, frame, 0)
            chunk = LLVM.bitcast!(builder, LLVM.struct_gep!(builder, T_frame, frame, 2), T_chunk)
            LLVM.position!(builder, LLVM.before(uses.last_zero[]::LLVM.StoreInst))
            LLVM.store!(builder, LLVM.null(T_chunk), LLVM.bitcast!(builder, chunk, LLVM.PointerType(T_chunk)))
            bytes = LLVM.ConstantInt(T_size, TAPE_FRAME_CHUNK_BYTES)
            for (i, value) in enumerate((chunk, LLVM.ConstantInt(T_size, 0), bytes))
                LLVM.store!(builder, value, LLVM.struct_gep!(builder, T_arena, state, i - 1))
            end
            foreach(LLVM.erase!, uses.zeros)
            foreach(LLVM.erase!, uses.markers)
            foreach(LLVM.erase!, uses.addresses)
            for call in uses.releases
                LLVM.position!(builder, LLVM.before(call))
                LLVM.call!(builder, LLVM.function_type(frame_release), frame_release, LLVM.Value[state, chunk])
                LLVM.erase!(call)
            end
            LLVM.replace_uses!(arena, state)
            LLVM.erase!(arena)
            changed = true
        end
    end
    changed && isempty(LLVM.uses(release)) && LLVM.erase!(release)
    return changed
end
