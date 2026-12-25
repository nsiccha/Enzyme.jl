# Repair `doubled_loop_products`.
#
# The derivative of a square such as `abs2(r)` adds the same product to the adjoint of `r` twice,
# so a reverse loop computes `d * r + d * r`, with `d` the adjoint of the sum over the loop. With
# all fast-math flags LLVM turns that into `r * (d + d)`, with `d + d` before the loop. The
# dogfood flags leave out `reassoc`, which would let it do so, because it also lets tiny
# gradients underflow (`Enzyme.API.fast_math_flags!`).
#
# This one step needs no such permission. Doubling a floating-point number is exact, so
# `(d + d) * r` is `d * r + d * r` bit for bit, except where `d * r` is subnormal, which it then
# rounds once instead of twice, and where `d + d` overflows, which takes a `d` within a factor of
# two of the largest number of its type.

# The factor of the product `inst` that is computed outside `loop`, if there is one.
function invariant_factor(inst::LLVM.FMulInst, loop::LLVM.Loop)::Union{Nothing, LLVM.Value}
    for factor in LLVM.operands(inst)
        factor isa LLVM.Instruction && factor.parent in loop && continue
        return factor
    end
    return nothing
end

# The product that `inst` adds to itself, if it is arithmetic of a derivative and only `inst`
# uses it. libEnzyme gives its own arithmetic `nsz`. The code of the user has it only under
# `@fastmath`, which allows this as well.
function doubled_product(@nospecialize(inst::LLVM.Value))::Union{Nothing, LLVM.FMulInst}
    inst isa LLVM.FAddInst || return nothing
    LLVM.value_type(inst) in (LLVM.FloatType(), LLVM.DoubleType()) || return nothing
    product, other = LLVM.operands(inst)
    product isa LLVM.FMulInst && product == other || return nothing
    inst.fast_math.nsz && product.fast_math.nsz || return nothing
    for user in product.users
        user == inst || return nothing
    end
    return product
end

"""
    double_loop_factors!(fn::LLVM.Function, am)::Bool

Turn `d * r + d * r` in a loop that does not change `d` into `(d + d) * r`, with `d + d`
before the loop. Return whether the IR changed.
"""
function double_loop_factors!(fn::LLVM.Function, am)::Bool
    sums = LLVM.FAddInst[]
    for bb in fn.blocks, inst in bb.instructions
        doubled_product(inst) === nothing || push!(sums, inst)
    end
    isempty(sums) && return false
    loops = am[LLVM.LoopInfo]
    changed = false
    @dispose builder = IRBuilder() begin
        for sum in sums
            product = doubled_product(sum)
            product === nothing && continue
            loop = loops[sum.parent]
            (loop === nothing || loops[product.parent] != loop) && continue
            preheader = loop.preheader
            preheader === nothing && continue
            factor = invariant_factor(product, loop)
            factor === nothing && continue
            left, right = LLVM.operands(product)
            LLVM.position!(builder, LLVM.before(preheader.terminator))
            doubled = LLVM.fadd!(builder, factor, factor)
            doubled isa LLVM.Instruction && (doubled.fast_math = product.fast_math)
            LLVM.position!(builder, LLVM.before(sum))
            result = LLVM.fmul!(builder, doubled, factor == left ? right : left)
            result isa LLVM.Instruction && (result.fast_math = product.fast_math)
            LLVM.replace_uses!(sum, result)
            LLVM.erase!(sum)
            LLVM.erase!(product)
            changed = true
        end
    end
    return changed
end

DoubleLoopFactorsPass() =
    FunctionPass("enzyme_double_loop_factors", double_loop_factors!; analyses = true)
