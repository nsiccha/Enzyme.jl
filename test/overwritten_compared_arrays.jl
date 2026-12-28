using Enzyme, Test
using Enzyme.Compiler: LLVM

# One array of integers under two `Const` names that the function compares with `==`.
#
# `==` calls the C function `memcmp`, which only reads. Julia 1.10 gives it the addresses of the arrays as
# integers, and the check for overwritten arrays (src/compiler/overwritten_reads.jl) took each call that gets an
# address like that for a store. So the derivative raised for a function that stores nothing in either array.
# If the function does store something, it still raises.

const OCCError = Enzyme.Compiler.EnzymeRuntimeActivityError

function occ_picked(x, picked)
    s = 0.0
    @inbounds for i in eachindex(picked)
        s += x[picked[i]]^2
    end
    return s
end
struct OCCGroups
    shared::Vector{Int}
    own::Vector{Int}
end

occ_equal(a, b, x) = a == b ? occ_picked(x, b) : 0.0
occ_unequal(a, b, x) = a != b ? 0.0 : occ_picked(x, b)
occ_isequal(a, b, x) = isequal(a, b) ? occ_picked(x, b) : 0.0
occ_early(a, b, x) = (a == b || return 0.0; occ_picked(x, b))
@noinline occ_same(a, b) = a == b
occ_called(a, b, x) = occ_same(a, b) ? occ_picked(x, b) : 0.0
function occ_loop(a, b, x)
    s = 0.0
    for i in eachindex(b)
        a == b && (s += x[b[i]]^2)
    end
    return s
end
occ_after(a, b, x) = (s = occ_picked(x, b); a == b ? s : 0.0)
occ_field(a, b, x) = a.own == b ? occ_picked(x, b) : 0.0
# For bytes, `cmp` calls `memcmp`, too.
occ_order(a, b, x) = cmp(a, b) == 0 ? occ_picked(x, b) : 0.0
occ_bytes(v) = UInt8.(v)

# The function, and how it gets the first and the second name of the array.
const OCC_READS = (
    (occ_equal, identity), (occ_unequal, identity), (occ_isequal, identity), (occ_early, identity),
    (occ_called, identity), (occ_loop, identity), (occ_after, identity),
    (occ_equal, occ_bytes), (occ_order, occ_bytes),
)
const OCC_MODES = (:reverse, :thunk, :forward)

occ_x() = [0.5, -1.0, 2.0]
function occ_gradient(::Val{:reverse}, f, a, b)
    x = occ_x()
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Const(a), Const(b), Duplicated(x, dx))
    return dx
end
function occ_gradient(::Val{:thunk}, f, a, b)
    x = occ_x()
    dx = zero(x)
    given = (Const(a), Const(b), Duplicated(x, dx))
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, given)...)
    tape = forward(Const(f), given...)[1]
    reverse(Const(f), given..., 1.0, tape)
    return dx
end
function occ_gradient(::Val{:forward}, f, a, b)
    x = occ_x()
    return map(eachindex(x)) do k
        dx = zero(x)
        dx[k] = 1.0
        only(autodiff(Forward, Const(f), Const(a), Const(b), Duplicated(x, dx)))
    end
end

@testset "$f ($mode)" for (f, make) in OCC_READS, mode in OCC_MODES
    v = make([3, 1, 2])
    expected = 2 .* occ_x()
    @test occ_gradient(Val(mode), f, v, copy(v)) ≈ expected
    @test occ_gradient(Val(mode), f, v, v) ≈ expected
    @test v == [3, 1, 2]
end
@testset "Fields of a Const struct ($mode)" for mode in OCC_MODES
    v = [3, 1, 2]
    expected = 2 .* occ_x()
    @test occ_gradient(Val(mode), occ_field, OCCGroups([1], copy(v)), v) ≈ expected
    @test occ_gradient(Val(mode), occ_field, OCCGroups([1], v), v) ≈ expected
    @test occ_gradient(Val(mode), occ_field, OCCGroups(v, v), v) ≈ expected
end

# Functions that store something with a derivative in one of the arrays and read it through the other name.
occ_store(a, b, i, x) = (a[1] = 2 * x[1]; i == [3, 1, 2] ? b[1] * x[2] : x[3])
occ_same_bytes(a, b) = ccall(:memcmp, Cint, (Ptr{Float64}, Ptr{Float64}, Csize_t), a, b, sizeof(a)) == 0
occ_store_compared(a, b, _, x) = (a[1] = 2 * x[1]; occ_same_bytes(a, b) ? b[1] * x[2] : x[3])
function occ_store_gradient(::Val{mode}, f, a, b) where {mode}
    x = occ_x()
    dx = zero(x)
    dx[1] = mode == :forward
    autodiff(mode == :forward ? Forward : Reverse, Const(f), Const(a), Const(b), Const([3, 1, 2]), Duplicated(x, dx))
    return dx
end
@testset "A store still raises ($mode)" for mode in (:reverse, :forward)
    v = [0.0, 1.0]
    @test_throws OCCError occ_store_gradient(Val(mode), occ_store, v, v)
    @test_throws OCCError occ_store_gradient(Val(mode), occ_store_compared, v, v)
end
@testset "Two arrays, one with a store" begin
    @test occ_store_gradient(Val(:reverse), occ_store, [0.0, 1.0], [3.0, 1.0]) ≈ [0.0, 3.0, 0.0]
end

# While Julia compiles a package, Enzyme names the function after the library that has it, too.
@testset "Names of memcmp" begin
    LLVM.@dispose ctx = LLVM.Context() mod = LLVM.Module("names") begin
        word = LLVM.Int64Type()
        type = LLVM.FunctionType(LLVM.Int32Type(), [word, word, word])
        compares = Enzyme.Compiler.compares_memory
        @test compares(LLVM.Function(mod, "memcmp", type))
        @test !compares(LLVM.Function(mod, "memcpy", type))
        named = LLVM.Function(mod, "ejlstr\$memcmp\$libjulia-internal", type)
        @test !compares(named)
        push!(named.function_attributes, LLVM.StringAttribute("enzyme_math", "memcmp"))
        @test compares(named)
    end
end
