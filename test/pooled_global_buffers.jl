using Enzyme, LinearAlgebra, Test

# A function that stores something in a buffer which it picks out of a global container, and reads it back.
#
# As for a buffer that is itself in a global (test/overwritten_global_buffers.jl), what is stored there has no
# derivative, and the gradient lost that part without an error. The derivative now raises if the function may read
# an array of the container after it stored something with a derivative in one of them. Where Enzyme gives a
# reference that a call returns a derivative of its own, as for `TAB[:a]` on Julia 1.12, the gradient is right.

const PGBError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct PGBCache
    n::Int
    work::Vector{Float64}
end
struct PGBHolder
    pool::Vector{Vector{Float64}}
    n::Int
end
pgb_buffers(n) = [zeros(3) for _ in 1:n]
const PGB_SLOT = Ref(2)
const PGB_POOL = pgb_buffers(4)
const PGB_DICT = Dict(:a => zeros(3), :b => zeros(3))
const PGB_NUMBERED = Dict(1 => zeros(3), 2 => zeros(3))
const PGB_ID_DICT = IdDict{Any, Any}(:a => zeros(3))
const PGB_TUPLE = (zeros(3), zeros(3))
const PGB_GRID = [zeros(3) for _ in 1:2, _ in 1:2]
const PGB_MATRICES = [zeros(3, 3) for _ in 1:2]
const PGB_CACHES = [PGBCache(1, zeros(3)) for _ in 1:3]
const PGB_HOLDER = PGBHolder(pgb_buffers(3), 1)
const PGB_REF = Ref(pgb_buffers(3))
const PGB_NESTED = [pgb_buffers(2) for _ in 1:2]
const PGB_BUFFER = zeros(3)
const PGB_TABLES = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
const PGB_SQUARE = [2.0 0.0 1.0; 0.0 1.0 0.0; 1.0 0.0 3.0]

function pgb_fill!(y, x)
    for i in eachindex(x)
        y[i] = 2 * x[i]
    end
    return nothing
end
@noinline function pgb_squares(y)
    s = 0.0
    for i in eachindex(y)
        s += y[i]^2
    end
    return s
end
pgb_use(y, x) = (pgb_fill!(y, x); pgb_squares(y))
@noinline pgb_from_dict(key) = PGB_DICT[key]
@noinline pgb_pool() = PGB_POOL
@noinline pgb_buffer() = PGB_BUFFER

pgb_slot(x) = pgb_use(PGB_POOL[PGB_SLOT[]], x)
pgb_slot_twice(x) = (pgb_fill!(PGB_POOL[PGB_SLOT[]], x); pgb_squares(PGB_POOL[PGB_SLOT[]]))
pgb_first(x) = pgb_use(PGB_POOL[1], x)
pgb_thread(x) = pgb_use(PGB_POOL[mod1(Threads.threadid(), 4)], x)
pgb_dict_twice(x) = (pgb_fill!(PGB_DICT[:a], x); pgb_squares(PGB_DICT[:a]))
pgb_numbered(x) = pgb_use(PGB_NUMBERED[PGB_SLOT[]], x)
pgb_id_dict(x) = pgb_use(PGB_ID_DICT[:a]::Vector{Float64}, x)
pgb_tuple(x) = pgb_use(PGB_TUPLE[PGB_SLOT[]], x)
pgb_grid(x) = pgb_use(PGB_GRID[PGB_SLOT[], 1], x)
pgb_cache(x) = pgb_use(PGB_CACHES[PGB_SLOT[]].work, x)
pgb_holder(x) = pgb_use(PGB_HOLDER.pool[PGB_SLOT[]], x)
pgb_ref(x) = pgb_use(PGB_REF[][PGB_SLOT[]], x)
pgb_nested(x) = pgb_use(PGB_NESTED[PGB_SLOT[]][1], x)
pgb_mul(x) = (y = PGB_POOL[PGB_SLOT[]]; mul!(y, PGB_SQUARE, x); dot(y, y))
pgb_matrix(x) = (m = PGB_MATRICES[PGB_SLOT[]]; pgb_fill!(view(m, :, 2), x); pgb_squares(m))
pgb_broadcast(x) = (y = PGB_POOL[PGB_SLOT[]]; y .= 2 .* x; sum(abs2, y))
function pgb_each(x)
    s = 0.0
    for y in PGB_POOL
        pgb_fill!(y, x)
        s += pgb_squares(y) / 4
    end
    return s
end
pgb_getter_twice(x) = (pgb_fill!(pgb_from_dict(:b), x); pgb_squares(pgb_from_dict(:b)))
pgb_getter_and_global(x) = (y = pgb_buffer(); pgb_fill!(PGB_BUFFER, x); pgb_squares(y))
const PGB_LOST = (
    pgb_slot, pgb_slot_twice, pgb_first, pgb_thread, pgb_dict_twice, pgb_numbered, pgb_id_dict, pgb_tuple, pgb_grid,
    pgb_cache, pgb_holder, pgb_ref, pgb_nested, pgb_mul, pgb_matrix, pgb_broadcast, pgb_each, pgb_getter_twice,
    pgb_getter_and_global,
)

pgb_x() = [1.1, 0.7, 1.3]
function pgb_reset!()
    for buffers in (PGB_POOL, values(PGB_DICT), values(PGB_NUMBERED), values(PGB_ID_DICT), PGB_MATRICES, (PGB_BUFFER,)), y in buffers
        fill!(y, 0)
    end
    return nothing
end
const PGB_MODES = (:reverse, :thunk, :forward)

function pgb_gradient(::Val{:reverse}, f, args...)
    x = pgb_x()
    dx = zero(x)
    pgb_reset!()
    autodiff(Reverse, Const(f), Active, args..., Duplicated(x, dx))
    return dx
end
function pgb_gradient(::Val{:thunk}, f, args...)
    x = pgb_x()
    given = (args..., Duplicated(x, zero(x)))
    pgb_reset!()
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, given)...)
    tape = forward(Const(f), given...)[1]
    reverse(Const(f), given..., 1.0, tape)
    return last(given).dval
end
function pgb_gradient(::Val{:forward}, f, args...)
    x = pgb_x()
    dx = zero(x)
    for k in eachindex(x)
        pgb_reset!()
        dx[k] = only(autodiff(Forward, Const(f), args..., Duplicated(x, Float64.(eachindex(x) .== k))))
    end
    return dx
end

@testset "$f loses a derivative ($mode)" for f in PGB_LOST, mode in PGB_MODES
    @test_throws PGBError pgb_gradient(Val(mode), f)
end

# The function gets the buffer once, from a call. Whether that has a derivative of its own depends on the Julia
# version, so the gradient is right or the derivative raises.
pgb_dict(x) = pgb_use(PGB_DICT[:a], x)
pgb_getter(x) = pgb_use(pgb_from_dict(:b), x)
pgb_returned_pool(x) = pgb_use(pgb_pool()[PGB_SLOT[]], x)
pgb_returned_buffer(x) = pgb_use(pgb_buffer(), x)
@testset "$f is right or raises ($mode)" for f in (pgb_dict, pgb_getter, pgb_returned_pool, pgb_returned_buffer), mode in PGB_MODES
    gradient = try
        pgb_gradient(Val(mode), f)
    catch e
        e isa PGBError || rethrow()
        nothing
    end
    @test gradient === nothing || gradient ≈ 8 .* pgb_x()
end

# An argument is one of the buffers, or another array.
pgb_to_pool(a, x) = (pgb_fill!(PGB_POOL[PGB_SLOT[]], x); pgb_squares(a))
pgb_to_argument(a, x) = (pgb_fill!(a, x); pgb_squares(PGB_POOL[PGB_SLOT[]]))
pgb_to_dict(a, x) = (pgb_fill!(PGB_DICT[:a], x); pgb_squares(a.work))
pgb_shadowed(v) = Duplicated(v, Enzyme.make_zero(v))
const PGB_ARGUMENTS = (
    (pgb_to_pool, () -> PGB_POOL[2], () -> ones(3)), (pgb_to_argument, () -> PGB_POOL[2], () -> ones(3)),
    (pgb_to_dict, () -> PGBCache(1, PGB_DICT[:a]), () -> PGBCache(1, ones(3))),
)
@testset "$f with a $given argument ($mode)" for (f, same, other) in PGB_ARGUMENTS, given in (Const, pgb_shadowed), mode in PGB_MODES
    @test_throws PGBError pgb_gradient(Val(mode), f, given(same()))
    @test iszero(pgb_gradient(Val(mode), f, given(other())))
end

# Nothing is lost: the container is only read, or only gets numbers without a derivative, or is not a global.
pgb_only_read(x) = dot(PGB_TABLES[PGB_SLOT[]], x)
pgb_only_stored(x) = (pgb_fill!(PGB_POOL[PGB_SLOT[]], x); sum(x))
pgb_other_buffer(x) = (pgb_fill!(PGB_BUFFER, x); dot(PGB_TABLES[PGB_SLOT[]], x))
pgb_numbers(x) = (y = PGB_POOL[PGB_SLOT[]]; y .= 1:3; dot(y, x))
pgb_looked_up(x) = (PGB_ID_DICT[:a]::Vector{Float64})[1] * x[1] + x[2]
pgb_local(x) = (pool = [zero(x) for _ in 1:3]; pgb_use(pool[PGB_SLOT[]], x))
pgb_local_dict(x) = (table = Dict(:a => zero(x)); pgb_use(table[:a], x))
pgb_product(x) = sum(abs2, PGB_SQUARE * reshape(x, 3, 1))
const PGB_KEPT = (
    (pgb_only_read, [4.0, 5.0, 6.0]), (pgb_only_stored, ones(3)), (pgb_other_buffer, [4.0, 5.0, 6.0]),
    (pgb_numbers, [1.0, 2.0, 3.0]), (pgb_looked_up, [0.0, 1.0, 0.0]), (pgb_local, 8 .* pgb_x()),
    (pgb_local_dict, 8 .* pgb_x()), (pgb_product, 2 .* PGB_SQUARE' * PGB_SQUARE * pgb_x()),
)
@testset "$f loses nothing ($mode)" for (f, expected) in PGB_KEPT, mode in PGB_MODES
    @test pgb_gradient(Val(mode), f) ≈ expected
end
