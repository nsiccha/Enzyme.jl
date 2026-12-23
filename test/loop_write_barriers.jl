using Enzyme, Test

const LLVM = Enzyme.Compiler.LLVM

# Julia's `JuliaLICMPass` moves the GC write barrier of a store in front of the loop when
# the loop changes neither the object nor the stored reference. The store stays in the
# loop. A collection that the loop then starts before its first store makes the object old
# with nothing in it, the store is never recorded, and the next quick collection frees what
# only that object refers to.

mutable struct Holder
    values::Any
end

@noinline collect_young() = (GC.gc(false); nothing)
@noinline collect_nothing() = nothing

# Arrays of the size of the stored one. The first ones keep its memory page in use, so that
# a quick collection sweeps the page. The later ones take the array's memory once it is
# freed, which is what makes the loss visible as a wrong value.
const SAME_SIZE = Any[]
@noinline neighbours() = (append!(SAME_SIZE, [fill(3.0, 12) for _ in 1:20]); nothing)
@noinline function reuse_freed_memory()
    for _ in 1:2
        GC.gc(false)
        append!(SAME_SIZE, [fill(7.0, 12) for _ in 1:20_000])
    end
    return nothing
end

for f in (collect_young, collect_nothing, neighbours, reuse_freed_memory)
    @eval EnzymeRules.inactive(::typeof($f)) = nothing
end

@noinline function store_in_loop(x, holder, work::F, n) where {F}
    neighbours()
    squares = x .* x
    neighbours()
    for _ in 1:n
        work()
        holder.values = squares
    end
    return nothing
end

@noinline function read_holder(holder)
    y = holder.values::Vector{Float64}
    return y[1] * y[2] + sum(y)
end

# `store_in_loop` has returned when the next collections run, so only `holder` refers to the
# array then. The array is handed to nothing else: when `store_in_loop` also passed it to a
# function that kept a weak reference to it, Reverse kept the array alive without the repair,
# and the test showed nothing.
function through_holder(x, holder, work::F, n) where {F}
    store_in_loop(x, holder, work, n)
    reuse_freed_memory()
    return read_holder(holder)
end

# `y` is overwritten after the call, so the derivative of `group_terms` is a forward and a
# reverse function. The stack slot that passes `group` to `group_term` must outlive the
# forward function, so it becomes a Julia object, allocated in front of the loop.
struct LoopGroup
    rows::Vector{Int}
    values::Vector{Float64}
end

@noinline function reversed_rows(n)
    rows = Vector{Int}(undef, n)
    for i in 1:n
        rows[i] = n + 1 - i
    end
    return rows
end

@noinline function group_term(group::LoopGroup, k)
    w = zeros(k)
    for i in 1:k
        w[i] = group.values[group.rows[i]]^2
    end
    return sum(w) * w[k]
end

@noinline function group_terms(x, n)
    group = LoopGroup(reversed_rows(n), x)
    s = 0.0
    for k in 1:n
        s += group_term(group, k)
    end
    return s
end

function overwritten_input(x, n)
    y = copy(x)
    s = group_terms(y, n)
    for i in eachindex(y)
        y[i] = s * y[i]
    end
    return s + y[1]
end

function heap_object(@nospecialize(v))
    while v isa Union{LLVM.BitCastInst, LLVM.GetElementPtrInst, LLVM.AddrSpaceCastInst}
        v = v.operands[1]
    end
    return v
end

function is_barrier(inst)
    inst isa LLVM.CallInst || return false
    callee = inst.called_operand
    return callee isa LLVM.Function && callee.name in Enzyme.Compiler.OBJECT_WRITE_BARRIERS
end

# The stores of a reference into an object that has a write barrier in `f`, but none between
# the store and the next call that may collect.
function unrecorded_stores(f)
    guarded = Set{LLVM.Value}()
    for bb in f.blocks, inst in bb.instructions
        is_barrier(inst) && push!(guarded, heap_object(inst.operands[1]))
    end
    found = LLVM.Instruction[]
    for bb in f.blocks
        insts = collect(bb.instructions)
        for (n, inst) in enumerate(insts)
            inst isa LLVM.StoreInst || continue
            value, slot = inst.operands
            value isa LLVM.Constant && continue
            value.value_type isa LLVM.PointerType && LLVM.addrspace(value.value_type) == 10 || continue
            object = heap_object(slot)
            object in guarded || continue
            recorded = false
            for later in insts[(n + 1):end]
                if is_barrier(later) && heap_object(later.operands[1]) == object
                    recorded = true
                    break
                end
                Enzyme.Compiler.may_collect(later) && break
            end
            recorded || push!(found, inst)
        end
    end
    return found
end

barrier_block(f) = only(inst.parent.name for bb in f.blocks for inst in bb.instructions if is_barrier(inst))

function loop_module(call)
    return """
    declare void @julia.write_barrier({} addrspace(10)*, ...) #0
    declare void @collecting()
    declare double @tanh(double) #1
    declare double @llvm.fabs.f64(double)
    define void @f({} addrspace(10)* %object, {} addrspace(10)* %child, i64 %n, i64 %m) {
    top:
      %slot = bitcast {} addrspace(10)* %object to {} addrspace(10)* addrspace(10)*
      br label %outer
    outer:
      %i = phi i64 [ 0, %top ], [ %i1, %latch ]
      br label %inner
    inner:
      %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
      store {} addrspace(10)* %child, {} addrspace(10)* addrspace(10)* %slot, align 8
      call void ({} addrspace(10)*, ...) @julia.write_barrier({} addrspace(10)* %object, {} addrspace(10)* %child)
      %j1 = add i64 %j, 1
      %inner_done = icmp eq i64 %j1, %m
      br i1 %inner_done, label %latch, label %inner
    latch:
      $call
      %i1 = add i64 %i, 1
      %done = icmp eq i64 %i1, %n
      br i1 %done, label %exit, label %outer
    exit:
      ret void
    }
    attributes #0 = { inaccessiblememonly norecurse nounwind }
    attributes #1 = { nounwind readnone }
    """
end

# Run only the passes around `JuliaLICMPass`, as Enzyme's pipelines do.
function licm_barrier_block(ir; hold)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        LLVM.@dispose pb = LLVM.PassBuilder() begin
            LLVM.register!(pb, Enzyme.Compiler.HoldWriteBarriersPass())
            LLVM.register!(pb, Enzyme.Compiler.ReleaseWriteBarriersPass())
            LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
                hold && LLVM.add!(fpm, Enzyme.Compiler.HoldWriteBarriersPass())
                LLVM.add!(fpm, LLVM.LoopPassManager(use_memory_ssa = true)) do lpm
                    LLVM.add!(lpm, LLVM.Interop.JuliaLICMPass())
                end
                hold && LLVM.add!(fpm, Enzyme.Compiler.ReleaseWriteBarriersPass())
            end
            LLVM.run!(pb, mod)
        end
        Enzyme.Compiler.erase_held_barriers!(mod)
        @test !any(f -> startswith(f.name, Enzyme.Compiler.HELD_BARRIER_PREFIX), collect(mod.functions))
        LLVM.verify(mod)
        return barrier_block(mod.functions["f"])
    end
end

# The text above has typed pointers.
if LLVM.version().major <= 15
    @testset "A write barrier stays in a loop that may collect" begin
        collecting = loop_module("call void @collecting()")
        # What `JuliaLICMPass` does by itself, or this test shows nothing.
        @test licm_barrier_block(collecting; hold = false) == "top"
        # The inner loop alone does not collect, the loop around it does.
        @test licm_barrier_block(collecting; hold = true) == "inner"
        # A math function marked `readnone` can have a safepoint.
        @test licm_barrier_block(loop_module("%t = call double @tanh(double 1.0)"); hold = true) == "inner"
        # Without a call that may collect, moving the barrier is right and saves time.
        @test licm_barrier_block(loop_module("%t = call double @llvm.fabs.f64(double 1.0)"); hold = true) == "top"
    end
end

@testset "Barriers follow their stores in a derivative" begin
    Enzyme.Compiler.JuliaContext() do ctx
        _, mod = Enzyme.Compiler.reflect(
            overwritten_input, Active, Tuple{Duplicated{Vector{Float64}}, Const{Int}};
            second_stage = false
        )
        # Everything up to, but not including, GC lowering.
        Enzyme.Compiler.post_optimize!(mod, Enzyme.Compiler.JIT.get_tm(), false)
        barriers = 0
        for f in mod.functions
            isempty(f.blocks) && continue
            barriers += count(is_barrier, (inst for bb in f.blocks for inst in bb.instructions))
            @test isempty(unrecorded_stores(f))
        end
        @test barriers > 0
    end
end

@testset "$name keeps a reference stored in a loop that collects" for name in ("Forward", "Reverse")
    x = [0.5 * i for i in 1:12]
    value = x[1]^2 * x[2]^2 + sum(abs2, x)
    expected = 2 .* x
    expected[1] += 2 * x[1] * x[2]^2
    expected[2] += 2 * x[2] * x[1]^2
    for work in (collect_nothing, collect_young), _ in 1:5
        empty!(SAME_SIZE)
        holder, dholder = Holder(nothing), Holder(nothing)
        # Older than the array by one collection
        collect_young()
        if name == "Forward"
            slope, primal = autodiff(
                ForwardWithPrimal, through_holder, Duplicated(x, ones(12)), Duplicated(holder, dholder),
                Const(work), Const(1)
            )
            @test slope ≈ sum(expected)
        else
            dx = zero(x)
            _, primal = autodiff(
                ReverseWithPrimal, through_holder, Active, Duplicated(x, dx), Duplicated(holder, dholder),
                Const(work), Const(1)
            )
            @test dx ≈ expected
        end
        @test primal ≈ value
        # Leave no reference to a freed array behind.
        holder.values = dholder.values = nothing
    end
    empty!(SAME_SIZE)
end
