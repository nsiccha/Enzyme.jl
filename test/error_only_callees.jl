using Enzyme, Test

# The code that builds and prints an error message (`string`, `show` of a type and what they
# call) stays out of the module of a derivative. The derivative calls it through Julia instead,
# and only when the error is raised. The error is the one the function itself raises.

struct PlainFields
    a::Float64
    n::Int
    flag::Bool
end

struct MixedFields
    a::Float64
    v::Vector{Float64}
    name::Symbol
    n::Int
end

struct WideFields
    v::NTuple{4, VecElement{Float64}}
    i::Int128
    j::Int8
end

mutable struct ErrorCount
    n::Int
end

struct Thrower
    y::Vector{Float64}
    k::Int
end
@noinline (t::Thrower)(x) = throw(ArgumentError("thrower $(t.y) $(t.k) $x"))

@noinline refuse(args::Vararg{Any, N}) where {N} = throw(ArgumentError("refused $args $(map(typeof, args))"))
@noinline refuse_any(args...) = throw(ArgumentError("refused any $args $(map(typeof, args))"))
@noinline refuse_unspecialized(@nospecialize(a), @nospecialize(b)) = throw(ArgumentError("refused $a and $b"))
@noinline refuse_type(::Type{T}, ::Val{N}, x) where {T, N} = throw(ArgumentError("refused $T $N $x"))
@noinline refuse_keywords(x; tol, name = "n") = throw(ArgumentError("refused $x $tol $name"))
@noinline function count_and_refuse(count, buffer, x)
    count.n += 1
    buffer[1] = 7.0
    throw(ArgumentError("refused $x after a write"))
end

const ERROR_COUNT = ErrorCount(0)
const ERROR_BUFFER = zeros(2)

# Each raises an error for three numbers. What it passes covers each way Julia passes an argument.
refuses_plain(x) = refuse(PlainFields(x[1], 3, x[1] > 0))
refuses_mixed(x) = refuse(MixedFields(x[1], x, :sym, 4))
refuses_wide(x) = refuse(WideFields(ntuple(i -> VecElement(x[1] + i), 4), Int128(5), Int8(-3)))
refuses_scalars(x) = refuse(x[1], length(x), x[1] > 0, 'c', Int8(-2), 0x03, 1.5f0, Float16(2), nothing, :s, "str", pi)
refuses_pointer(x) = refuse(Ptr{Int}(length(x)))
refuses_tuples(x) = refuse((x[1], length(x), x), ntuple(i -> x[1] + i, 40), (1, 2.5))
refuses_union(x) = refuse(length(x) > 100 ? 1 : x[1], x[1] > 100 ? nothing : x)
refuses_view(x) = refuse(view(x, 1:2), axes(x), 1:2:9)
refuses_any(x) = refuse_any(x, x[1], 3)
refuses_unspecialized(x) = refuse_unspecialized(x, x[1])
refuses_type(x) = refuse_type(Vector{Float64}, Val(3), x)
refuses_keywords(x) = refuse_keywords(x; tol = x[1])
refuses_callable(x) = Thrower(x, 3)(x[1])
refuses_with_writes(x) = count_and_refuse(ERROR_COUNT, ERROR_BUFFER, x)
refuses_here(x) = throw(ArgumentError("refused $(MixedFields(x[1], x, :sym, 4)) $(view(x, 1:2)) $(typeof(x))"))
function refuses_after_print(x)
    io = IOBuffer()
    print(io, x, " and ", (x[1], :a))
    throw(ArgumentError(String(take!(io))))
end
refuses_indices(x) = eachindex(x, ERROR_BUFFER)

struct Checked{F}
    refuses::F
end
(c::Checked)(x) = (length(x) == 3 && c.refuses(x); sum(abs2, x))

raised_error(f, args...) =
try
    f(args...)
    nothing
catch err
    err
end
reverse_of(f, x) = (dx = zero(x); autodiff(Reverse, f, Active, Duplicated(x, dx)); dx)
forward_of(f, x) = autodiff(Forward, f, Duplicated(x, ones(length(x))))[1]
message(err) = sprint(showerror, err)

# The functions that the derivative's module defines, before it is linked.
function defined_functions(f)
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(io, f, Active, Tuple{Duplicated{Vector{Float64}}}; dump_module = true)
    end
    return [String(m[1]) for m in eachmatch(r"^define [^@]*@\"?([^\"(]+)"m, ir)]
end
prints(name) = any(part -> occursin(part, name), ("print", "string", "show", "join", "refuse"))

@testset "A derivative raises the error of its function: $(nameof(refuses))" for refuses in (
        refuses_plain, refuses_mixed, refuses_wide, refuses_scalars, refuses_pointer, refuses_tuples, refuses_union,
        refuses_view, refuses_any, refuses_unspecialized, refuses_type, refuses_keywords, refuses_callable,
        refuses_with_writes, refuses_here, refuses_after_print, refuses_indices,
    )
    f = Checked(refuses)
    x = [1.5, 2.5, 3.5]
    expected = raised_error(f, x)
    @test expected isa Union{ArgumentError, DimensionMismatch}
    for derivative in (reverse_of, forward_of)
        err = raised_error(derivative, f, x)
        @test typeof(err) === typeof(expected)
        @test message(err) == message(expected)
    end
    # The derivative of a call that raises nothing.
    @test reverse_of(f, [1.0, 2.0]) == [2.0, 4.0]
    @test forward_of(f, [1.0, 2.0]) == 6.0
end

@testset "A callee writes to its arguments before it raises an error" begin
    ERROR_COUNT.n = 0
    ERROR_BUFFER[1] = 0.0
    raised_error(reverse_of, Checked(refuses_with_writes), [1.5, 2.5, 3.5])
    @test ERROR_COUNT.n == 1
    @test ERROR_BUFFER[1] == 7.0
end

@testset "The module of a derivative has no code that prints: $(nameof(refuses))" for refuses in (
        refuses_mixed, refuses_scalars, refuses_view, refuses_any, refuses_keywords, refuses_callable, refuses_here,
        refuses_indices,
    )
    defined = defined_functions(Checked(refuses))
    @test !isempty(defined)
    # What is left of a callee is the call through Julia.
    @test count(prints, defined) <= 2
    @test length(defined) <= 6
end

# What a callee wrote before its error is read after the `catch`, so Enzyme has to see its body.
@noinline function halve_and_refuse(x)
    x[1] /= 2
    throw(ArgumentError("refused $(typeof(x)) $(axes(x))"))
end
function catches_error(x)
    try
        x[2] > 0 && halve_and_refuse(x)
    catch
    end
    return x[1]^2
end
@testset "A callee that runs inside a try keeps its body" begin
    x = [4.0, 1.0]
    @test forward_of(catches_error, [4.0, -1.0]) == 8.0
    @test catches_error(x) == 4.0
    @test x == [2.0, 1.0]
    @test any(name -> occursin("halve_and_refuse", name), defined_functions(catches_error))
    @test count(prints, defined_functions(catches_error)) > 2
end

# `within_autodiff()` is `false` in the code that Julia compiles.
@noinline refuse_derivative(x) = Enzyme.within_autodiff() ? throw(ArgumentError("no derivative for $(typeof(x)) $(axes(x))")) : 1.0
only_primal(x) = (length(x) == 2 && refuse_derivative(x); sum(abs2, x))
@testset "A callee that raises an error only in a derivative" begin
    @test only_primal([1.0, 2.0]) == 5.0
    err = raised_error(reverse_of, only_primal, [1.0, 2.0])
    @test err isa ArgumentError
    @test occursin("no derivative for Vector{Float64}", err.msg)
    @test reverse_of(only_primal, [1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0]
end

cubic(x) = (length(x) == 3 || refuse(x, typeof(x)); x[1]^3 * x[2])
function cubic_gradient!(dx, x)
    autodiff_deferred(Reverse, Const(cubic), Active, Duplicated(x, dx))
    return nothing
end
function cubic_second(x, v)
    dx, ddx = zero(x), zero(x)
    autodiff(Forward, cubic_gradient!, Duplicated(dx, ddx), Duplicated(x, v))
    return dx, ddx
end
@testset "Nested, batched and split derivatives" begin
    @test cubic_second([2.0, 3.0, 1.0], [1.0, 0.0, 0.0]) == ([36.0, 8.0, 0.0], [36.0, 12.0, 0.0])
    expected = message(raised_error(cubic, [2.0, 3.0]))
    @test message(raised_error(cubic_second, [2.0, 3.0], [1.0, 0.0])) == expected
    batch(x) = autodiff(Forward, cubic, BatchDuplicated(x, (one.(x), 2 .* one.(x))))
    @test message(raised_error(batch, [2.0, 3.0])) == expected
    forward, _ = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(cubic)}, Active, Duplicated{Vector{Float64}})
    @test message(raised_error(forward, Const(cubic), Duplicated([2.0, 3.0], zeros(2)))) == expected
end

@testset "The garbage collector keeps what a message prints" begin
    f = Checked(refuses_mixed)
    x = [1.5, 2.5, 3.5]
    expected = message(raised_error(f, x))
    same = true
    for i in 1:200
        i % 20 == 0 && GC.gc(i % 100 == 0)
        same &= message(raised_error(reverse_of, f, x)) == expected
    end
    @test same
end
