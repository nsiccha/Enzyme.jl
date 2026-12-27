using Enzyme, Test

# Before it differentiates a function, libEnzyme moves to the heap each stack slot the
# reverse pass may need, and marks the allocation with the slot's type so that it can move
# the slot back (`enzyme_fromstack`). Those marks must not stay in the code Enzyme keeps of
# a derivative: Enzyme_jll's library records the type by its address, which means nothing
# once the code is read back. Enzyme 0.13.234 (Enzyme_jll 0.0.321) used such an address and
# ended Julia with a segmentation fault. The dogfood repair `kept_stack_slot_markers`
# removes the marks. This file reads the kept code of first derivatives of functions
# without threads; `nested_threads.jl` does the same for `Threads.@threads` loops.

# Each takes a tuple by reference and returns one through memory: stack slots of the caller.
@noinline function kept_slots_cubic(p::NTuple{3, Float64}, t)
    c = p[1] * p[3] * t + p[2]
    return c, 1.0 + c^2
end
@noinline function kept_slots_product(p::NTuple{2, Float64}, t)
    c = p[1] * p[2] * t
    return c, c * p[1]
end

function kept_slots_shared(e, ts)
    p = @inbounds (e[1], 2.0 * e[2], e[3])
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_cubic(p, ts[j])
        s += c * v
    end
    return s
end
function kept_slots_shared_gradient(e, ts)
    g = zeros(3)
    for t in ts
        c = e[1] * e[3] * t + 2.0 * e[2]
        g .+= (1.0 + 3.0 * c^2) .* [e[3] * t, 2.0, e[1] * t]
    end
    return g
end

function kept_slots_pair(e, ts)
    p = @inbounds (e[1], e[2])
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_product(p, ts[j])
        s += c + v
    end
    return s
end
function kept_slots_pair_gradient(e, ts)
    g = zeros(3)
    for t in ts
        g .+= t .* [e[2] + 2.0 * e[1] * e[2], e[1] + e[1]^2, 0.0]
    end
    return g
end

function kept_slots_each_step(e, ts)
    s = 0.0
    @inbounds for j in eachindex(ts)
        c, v = kept_slots_cubic((e[1] * ts[j], e[2], e[3]), ts[j])
        s += c * v
    end
    return s
end
function kept_slots_each_step_gradient(e, ts)
    g = zeros(3)
    for t in ts
        c = e[1] * e[3] * t^2 + e[2]
        g .+= (1.0 + 3.0 * c^2) .* [e[3] * t^2, 1.0, e[1] * t^2]
    end
    return g
end

function kept_slots_marks(bitcode)
    LLVM = Enzyme.Compiler.LLVM
    marks = String[]
    LLVM.Context() do _
        mod = parse(LLVM.Module, Vector{UInt8}(codeunits(bitcode)))
        for fn in mod.functions, bb in fn.blocks, inst in bb.instructions
            md = inst.metadata
            for marker in Enzyme.Compiler.STACK_SLOT_MARKERS
                haskey(md, marker) && push!(marks, marker)
            end
        end
        LLVM.dispose(mod)
    end
    return marks
end

@testset "The code kept of a derivative has no marks of moved stack slots" begin
    e = [0.4, 0.5, -0.6]
    ts = [0.5, 1.0, 1.5]
    mode = set_runtime_activity(ReverseSplitNoPrimal)
    @testset "$f" for (f, gradient) in (
            (kept_slots_shared, kept_slots_shared_gradient),
            (kept_slots_pair, kept_slots_pair_gradient),
            (kept_slots_each_step, kept_slots_each_step_gradient),
        )
        augmented, reverse = autodiff_thunk(
            mode, Const{typeof(f)}, Active, Duplicated{Vector{Float64}}, Const{Vector{Float64}},
        )
        kept = Enzyme.Compiler.cached_autodiff(augmented.primal)
        @test kept !== nothing
        @test isempty(kept_slots_marks(kept.bitcode))

        de = zero(e)
        tape, _, _ = augmented(Const(f), Duplicated(e, de), Const(ts))
        reverse(Const(f), Duplicated(e, de), Const(ts), 1.0, tape)
        @test de ≈ gradient(e, ts)
    end
end
