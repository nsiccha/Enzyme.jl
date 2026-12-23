using Enzyme, Test

# Reverse adds derivatives into the shadow of a mutable struct, also into the fields that
# the struct declares `const`. These tests check that the derivative itself loses nothing to
# Julia's assumption that such a field never changes. Each one makes, uses and reads the
# shadow in separate functions, because the assumption still holds for the reader, see
# "`const` fields of a shadow" in the FAQ.

mutable struct CfsPlain
    const w::Float64
    y::Float64
end
mutable struct CfsTuple
    const t::NTuple{2, Float64}
    y::Float64
end
mutable struct CfsNested
    const p::CfsPlain
    y::Float64
end
mutable struct CfsArray
    const a::Vector{Float64}
    y::Float64
end
mutable struct CfsComplex
    const w::ComplexF64
    y::ComplexF64
end
mutable struct CfsAtomic
    const w::Float64
    @atomic y::Float64
end

@noinline cfs_read(d::CfsPlain) = [d.w, d.y]
@noinline cfs_read(d::CfsComplex) = [d.w, d.y]
@noinline cfs_read(d::CfsTuple) = [d.t..., d.y]
@noinline cfs_read(d::CfsNested) = [d.p.w, d.p.y, d.y]
@noinline cfs_read(d::CfsArray) = [d.a; d.y]
@noinline cfs_read(d::CfsAtomic) = [d.w, @atomic d.y]

cfs_product(s) = s.w * s.y
@noinline cfs_part(s) = s.w * s.y
cfs_several(s) = s.w * s.y + s.w^2 + sin(s.w)
cfs_calls(s) = cfs_part(s) + 3 * cfs_part(s) + s.w
function cfs_loop(s)
    r = 0.0
    for i in 1:3
        r += s.w * i * s.y
    end
    return r
end
cfs_tuple(s) = s.t[1] * s.y + s.t[2]^2 + s.t[1]
cfs_nested(s) = s.p.w * s.y + s.p.w * s.p.y
cfs_array(s) = s.a[1] * s.y + s.a[1] * s.a[2]
@noinline cfs_make(x) = CfsPlain(x[1], x[2])
cfs_built(x) = (s = CfsPlain(x[1], x[2]); cfs_several(s) + cfs_part(s))
cfs_built_apart(x) = (s = cfs_make(x); cfs_several(s) + cfs_part(s) + s.w)

@noinline cfs_reverse!(mode, f, s, d) = (autodiff(mode, f, Active, Duplicated(s, d)); nothing)
@noinline cfs_batch!(f, s, d, e) = (autodiff(Reverse, f, Active, BatchDuplicated(s, (d, e))); nothing)
@noinline function cfs_split!(f::F, s::S, d::S) where {F, S}
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{F}, Active, Duplicated{S})
    tape = forward(Const(f), Duplicated(s, d))[1]
    reverse(Const(f), Duplicated(s, d), 1.0, tape)
    return nothing
end

const CFS_W, CFS_Y = 2.0, 3.0
const CFS_SEVERAL = [CFS_Y + 2 * CFS_W + cos(CFS_W), CFS_W]

@testset "Derivatives accumulated into const fields" begin
    @testset "$f, $mode" for mode in (Reverse, set_runtime_activity(Reverse)), (f, s, expected) in (
                (cfs_several, CfsPlain(CFS_W, CFS_Y), CFS_SEVERAL),
                (cfs_loop, CfsPlain(CFS_W, CFS_Y), [6 * CFS_Y, 6 * CFS_W]),
                (cfs_calls, CfsPlain(CFS_W, CFS_Y), [4 * CFS_Y + 1, 4 * CFS_W]),
                (cfs_tuple, CfsTuple((CFS_W, 5.0), CFS_Y), [CFS_Y + 1, 10.0, CFS_W]),
                (cfs_nested, CfsNested(CfsPlain(CFS_W, 5.0), CFS_Y), [CFS_Y + 5, CFS_W, CFS_W]),
                (cfs_array, CfsArray([CFS_W, 5.0], CFS_Y), [CFS_Y + 5, CFS_W, CFS_W]),
            )
        d = make_zero(s)
        cfs_reverse!(mode, f, s, d)
        @test cfs_read(d) ≈ expected
        cfs_reverse!(mode, f, s, d)
        @test cfs_read(d) ≈ 2 * expected
    end
    s = CfsPlain(CFS_W, CFS_Y)
    d, e = make_zero(s), make_zero(s)
    cfs_batch!(cfs_several, s, d, e)
    @test cfs_read(d) ≈ CFS_SEVERAL
    @test cfs_read(e) ≈ CFS_SEVERAL
    d = make_zero(s)
    cfs_split!(cfs_several, s, d)
    @test cfs_read(d) ≈ CFS_SEVERAL
    @test cfs_read(s) == [CFS_W, CFS_Y]

    # The struct and its shadow are built inside the differentiated function.
    x = [CFS_W, CFS_Y]
    @testset "$mode" for mode in (Forward, Reverse)
        @test collect(gradient(mode, cfs_built, x)[1]) ≈ CFS_SEVERAL .+ [CFS_Y, CFS_W]
        @test collect(gradient(mode, cfs_built_apart, x)[1]) ≈ CFS_SEVERAL .+ [CFS_Y + 1, CFS_W]
    end
end

# The way the FAQ recommends: a shadow from `make_zero`, read by a `@noinline` function.
@noinline cfs_weight(d) = d.w
function cfs_steps!(s, d, n)
    weights = Float64[]
    for _ in 1:n
        push!(weights, cfs_weight(d))
        autodiff(Reverse, cfs_product, Active, Duplicated(s, d))
        push!(weights, cfs_weight(d))
        make_zero!(d)
        s.y += 1
    end
    return weights
end
cfs_steps(w, y, n) = (s = CfsPlain(w, y); cfs_steps!(s, make_zero(s), n))

@testset "Reading a const field as the FAQ recommends" begin
    s = CfsPlain(CFS_W, CFS_Y)
    @test cfs_steps!(s, make_zero(s), 3) == [0.0, 3.0, 0.0, 4.0, 0.0, 5.0]
    @test cfs_steps(CFS_W, CFS_Y, 3) == [0.0, 3.0, 0.0, 4.0, 0.0, 5.0]
end

@testset "const and @atomic fields in ReverseHolomorphic" begin
    s = CfsComplex(1.0 + 2.0im, 3.0 - 1.0im)
    d = make_zero(s)
    cfs_reverse!(ReverseHolomorphic, cfs_product, s, d)
    @test cfs_read(d) ≈ [3.0 - 1.0im, 1.0 + 2.0im]

    a = CfsAtomic(1.0, 2.0)
    Enzyme.Compiler.recursive_accumulate(a, CfsAtomic(3.0, 4.0))
    @test cfs_read(a) == [4.0, 6.0]
end
