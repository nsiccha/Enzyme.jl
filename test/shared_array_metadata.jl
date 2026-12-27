using Enzyme, Test
using Enzyme: EnzymeRules

# Like a host copy to a newly allocated device array, the copy below calls a
# constructor with its own rule. Its pool and the source can share bookkeeping.
const SAM_POOL = Any[ones(3), nothing]
const SAM_SLOT = Ref(1)

function sam_allocate(n)
    prototype = SAM_POOL[SAM_SLOT[]]::Vector{Float64}
    return fill!(similar(prototype, n), prototype[1])
end
EnzymeRules.noalias(::typeof(sam_allocate), ::Int) = nothing
function EnzymeRules.augmented_primal(config, f::Const{typeof(sam_allocate)}, ::Type, n::Const)
    y = f.val(n.val)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? y : nothing,
        EnzymeRules.needs_shadow(config) ? zero(y) : nothing, nothing,
    )
end
EnzymeRules.reverse(config, ::Const{typeof(sam_allocate)}, ::Type, tape, ::Const) = (nothing,)
function EnzymeRules.forward(config, f::Const{typeof(sam_allocate)}, ::Type, n::Const)
    y = f.val(n.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    return EnzymeRules.needs_primal(config) ? Duplicated(y, zero(y)) : zero(y)
end

function sam_copy(x, buffers)
    a = buffers[SAM_SLOT[]]::Vector{Float64}
    copyto!(a, x)
    y = sam_allocate(length(x))
    copyto!(y, a)
    return sum(abs2, y)
end

@testset "Shared bookkeeping when copying into a fresh array" begin
    x = [1.0, 2.0, 3.0]
    for metadata in ([1], Ref(1), [Ref(1)])
        SAM_POOL[2] = metadata
        buffers = Any[zeros(3), metadata]
        arg = Duplicated(buffers, make_zero(buffers))
        @test !Enzyme.Compiler.const_args_disjoint(Const(sam_copy), Const(SAM_POOL), arg)
        dx = zero(x)
        autodiff(Reverse, sam_copy, Active, Duplicated(x, dx), arg)
        @test dx == 2 .* x
        @test only(autodiff(Forward, sam_copy, Duplicated(x, ones(3)), arg)) == 12
    end
    # The same compiled derivative must still catch an actual shared buffer.
    buffers = Any[SAM_POOL[1], nothing]
    arg = Duplicated(buffers, make_zero(buffers))
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Reverse, sam_copy, Active, Duplicated(x, zero(x)), arg)
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(Forward, sam_copy, Duplicated(x, ones(3)), arg)
end
