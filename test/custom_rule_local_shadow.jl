module CustomRuleLocalShadow

using Enzyme, Test
using Enzyme.EnzymeRules

# A rule gets the shadow of an argument in both passes, and may keep it in its tape for the
# reverse pass. That is also so for an object that never leaves the function which makes it,
# whose shadow Enzyme otherwise makes only in the reverse pass or once in each pass.

mutable struct Slot
    x::Float64
end

read_slot(s::Slot) = s.x
read_slot(s::Vector{Float64}) = @inbounds s[1]
write_slot!(s::Slot, v) = (s.x = v; nothing)
write_slot!(s::Vector{Float64}, v) = (@inbounds s[1] = v; nothing)

@noinline triple!(out, s) = write_slot!(out, 3 * read_slot(s))

shadows(::Const) = ()
shadows(x::Duplicated) = (x.dval,)
shadows(x::BatchDuplicated) = x.dval

function EnzymeRules.augmented_primal(
        ::RevConfig, ::Const{typeof(triple!)}, ::Type{<:Const}, out::Annotation, s::Annotation
    )
    triple!(out.val, s.val)
    return AugmentedReturn(nothing, nothing, (shadows(out), shadows(s)))
end

# Uses only the shadows that the augmented primal kept.
function EnzymeRules.reverse(
        ::RevConfig, ::Const{typeof(triple!)}, ::Type{<:Const}, tape, out::Annotation, s::Annotation
    )
    for (dout, ds) in zip(tape[1], tape[2])
        write_slot!(ds, read_slot(ds) + 3 * read_slot(dout))
        write_slot!(dout, 0.0)
    end
    return (nothing, nothing)
end

make(::Val{:object}, v) = Slot(v)
make(::Val{:array}, v) = [v]

@noinline function direct(q, kind)
    s = make(kind, q[1] * q[2])
    r = make(kind, 0.0)
    triple!(r, s)
    return read_slot(r)
end

@noinline middle!(r, s) = triple!(r, s)

@noinline function through(q, kind)
    s = make(kind, q[1] * q[2])
    r = make(kind, 0.0)
    middle!(r, s)
    return read_slot(r)
end

# The rule call in a loop of a function that is differentiated in two passes.
@noinline function looped(q, kind)
    total = 0.0
    for i in 1:3
        s = make(kind, q[1] * q[2] * i)
        r = make(kind, 0.0)
        triple!(r, s)
        total += read_slot(r)
    end
    return total / 6
end

square(f::F, q, kind) where {F} = (v = f(q, kind); v * v)

@testset "Custom rules and the shadows of local objects" begin
    @testset "$f, $kind" for kind in (:object, :array), f in (direct, through, looped)
        q = [2.0, 5.0]
        dq = zero(q)
        autodiff(Reverse, square, Active, Const(f), Duplicated(q, dq), Const(Val(kind)))
        @test dq ≈ [900.0, 360.0]
        dq1, dq2 = zero(q), zero(q)
        autodiff(
            Reverse, square, Active, Const(f), BatchDuplicated(q, (dq1, dq2)), Const(Val(kind))
        )
        @test dq1 ≈ [900.0, 360.0]
        @test dq2 ≈ [900.0, 360.0]
        @test q == [2.0, 5.0]
    end
end

end
