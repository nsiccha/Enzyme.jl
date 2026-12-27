using Enzyme, Test
using Enzyme: EnzymeRules
import LLVM

mutable struct SearchKey
    name::Symbol
end
struct SearchEntry
    weight::Int
    key::SearchKey
end

# Like LLVM.active_index, look for a particular object in a stack of records.
# The only use of the second argument is the identity test.
@noinline function last_match(stack, key)
    for i in lastindex(stack):-1:firstindex(stack)
        @inbounds(stack[i]).key === key && return i
    end
    return nothing
end
function scale_by_match(stack, key, x)
    i = last_match(stack, key)
    i === nothing && return x
    return stack[i].weight * x
end

@testset "Compare an argument with a reference from an array" begin
    key, other = SearchKey(:a), SearchKey(:a)
    stack = [SearchEntry(2, key), SearchEntry(7, key), SearchEntry(4, other)]
    for (needle, weight) in ((key, 7), (other, 4), (SearchKey(:a), 1))
        args = (Const(stack), Const(needle))
        grad, result = autodiff(ReverseWithPrimal, scale_by_match, Active, args..., Active(2.0))
        @test (grad[3], result) == (weight, 2 * weight)
        @test autodiff(ForwardWithPrimal, scale_by_match, args..., Duplicated(2.0, 1.0)) == (weight, 2 * weight)
    end
end

# A host rule for a kernel launch queries the tape type inside the derivative.
# On a cache miss the query pushes an LLVM context and must pop it again.
function square_element!(x)
    x[1] *= x[1]
    return nothing
end
@noinline launch_square!(x) = square_element!(x)
run_square!(x) = launch_square!(x)

function EnzymeRules.augmented_primal(config, f::Const{typeof(launch_square!)}, ::Type{Const{Nothing}}, x::Duplicated{T}) where {T}
    mode = ReverseSplitModified(ReverseSplitWithPrimal, Val((false, true)))
    Enzyme.tape_type(nothing, mode, Const{typeof(square_element!)}, Const{Nothing}, Duplicated{T})
    old = x.val[1]
    f.val(x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, old)
end
function EnzymeRules.reverse(config, ::Const{typeof(launch_square!)}, ::Type{Const{Nothing}}, old, x::Duplicated)
    x.dval[1] *= 2 * old
    return (nothing,)
end

@testset "A tape query in a rule restores the active contexts" begin
    ctx = LLVM.context(; throw_error = false)
    ts = LLVM.ts_context(; throw_error = false)
    for value in (2.0f0, 3.0f0)
        x, dx = [value], [1.0f0]
        autodiff(Reverse, run_square!, Duplicated(x, dx))
        @test only(x) == value^2
        @test only(dx) == 2 * value
        @test LLVM.context(; throw_error = false) === ctx
        @test LLVM.ts_context(; throw_error = false) === ts
    end
end
