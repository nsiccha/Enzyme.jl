using Enzyme, Test
using Enzyme: EnzymeRules
import LLVM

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

# A short path to the helper ends in an error. On the longer path the helper's
# write contributes to the result, so the derivative must keep its body.
@noinline double_value(x) = 2 * x
@noinline function double_first!(x)
    x[1] = double_value(x[1])
    return x
end
@noinline squared_first(x) = double_first!(x)[1]^2
@noinline read_result(x) = squared_first(x) + x[2]
function shared_error_argument(x)
    x[2] < 0 && throw(DomainError(double_first!(x)))
    return read_result(x)
end
@testset "A callee shared between an error and a returning path" begin
    @test reverse_of(shared_error_argument, [2.0, 1.0]) == [16.0, 1.0]
    @test forward_of(shared_error_argument, [2.0, 1.0]) == 17.0
    @test raised_error(reverse_of, shared_error_argument, [2.0, -1.0]) isa DomainError
end

@testset "Repeated switch destinations count once per edge" begin
    LLVM.Context() do ctx
        ir = """
        define void @check(i32 %x, i1 %ok) {
        entry:
            br i1 %ok, label %done, label %dispatch
        dispatch:
            switch i32 %x, label %miss [ i32 1, label %miss
                                         i32 2, label %other ]
        miss:
            unreachable
        other:
            unreachable
        done:
            ret void
        }
        """
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            blocks = collect(mod.functions["check"].blocks)
            @test Enzyme.Compiler.doomed_blocks(mod.functions["check"]) == Set(blocks[2:4])
        end
    end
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

# In an unrolled print_to_string loop the Float64 arm of the type test can
# still contain a load of a double from the tuple field that holds a type.
@noinline refuse_quietly(x) = throw(ArgumentError("refused $(x[1])"))
@noinline refuse_number_and_type(x) = throw(ArgumentError(string(x[1], typeof(x))))
@noinline refuse_interpolated(x) = throw(ArgumentError("wrote $(x[1]) $(typeof(x))"))

struct Recovers{F}
    refuses::F
end
function (f::Recovers)(x)
    try
        x[2] > 0 && f.refuses(x)
    catch
    end
    return x[1]^2
end
@testset "A derivative goes on after a caught error from $refuses" for refuses in (
        refuse_quietly, refuse_number_and_type, refuse_interpolated,
    )
    f = Recovers(refuses)
    for x in ([3.0, 1.0], [3.0, -1.0])
        @test reverse_of(f, x) == [6.0, 0.0]
        @test forward_of(f, x) == 6.0
    end
end

# Copies of one function, each with several callees that a call through Julia replaces.
@noinline refuse_first(x) = throw(ArgumentError("first $x"))
@noinline refuse_second(x, n) = throw(ArgumentError("second $x $n"))
@noinline refuse_third(n) = throw(DimensionMismatch("third $n"))
@noinline refuse_fourth(p) = throw(DomainError(p, "fourth $p"))
const COPIES = map(1:6) do k
    name = Symbol(:refusing_copy, k)
    @eval function $name(x)
        x[1] < 0 && refuse_first(x)
        x[1] > 9 && refuse_second(x, 2)
        x[2] < 0 && refuse_third(length(x))
        x[2] > 9 && refuse_fourth((x[1], 3))
        x[2] > 8 && throw(ArgumentError("in place $(x[1])"))
        return x[1] * x[2]
    end
end
# The derivative's module without what differs between any two compilations: the number of the
# copy, the numbers that Julia appends to names, addresses and comments.
function plain_module(f)
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(
            io, f, Active, Tuple{Duplicated{Vector{Float64}}};
            dump_module = true, second_stage = false, debuginfo = :none
        )
    end
    ir = replace(ir, r"refusing_copy\d+(?:_\d+)*" => "refusing_copy")
    ir = replace(ir, r"\b(j|julia|japi1|jfptr)_(\w+?)_\d+\b" => s"\1_\2_N")
    ir = replace(ir, r"\b(ccall|jlplt)_(\w+?)_\d+(_got)?\b" => s"\1_\2_N\3")
    ir = replace(ir, r"#\d+(?=[.\"])" => "#N")
    ir = replace(ir, r"[ \t]*;[^\n]*" => "")
    return replace(ir, r"\b\d{10,}\b" => "ADDRESS")
end
@testset "Identical functions get identical modules" begin
    modules = map(plain_module, COPIES)
    @test count("@ijl_invoke", first(modules)) >= 5
    @test allequal(modules)
end

# A thunk kept while a function that builds the message is redefined. Julia runs the new
# definition, and its result is not taken for the type the old one returned.
@noinline kept_label(x) = kept_text(x)
kept_text(x) = string("kept ", x[1])
@noinline kept_refuse(x) = kept_throw(x)
kept_throw(x) = throw(ArgumentError(string("kept ", x[1])))
kept_label_error(x) = (x[1] > 0 || throw(ArgumentError(kept_label(x))); x[1]^2)
kept_refuse_error(x) = (x[1] > 0 || kept_refuse(x); x[1]^2)
@testset "A thunk that outlives a function of its error message" begin
    thunk(f) = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{Vector{Float64}})[1]
    for (f, redefine) in ((kept_label_error, :(kept_text(x) = 3)), (kept_refuse_error, :(kept_throw(x) = 3)))
        forward = thunk(f)
        run(x) = forward(Const(f), Duplicated(x, zero(x)))
        @test run([2.0])[2] == 4.0
        @test message(raised_error(run, [-1.0])) == "ArgumentError: kept -1.0"
        @eval $redefine
        @test run([2.0])[2] == 4.0
        @test raised_error(run, [-1.0]) isa Union{ArgumentError, TypeError}
        @test Base.invokelatest(raised_error, run, [-1.0]) isa Union{ArgumentError, TypeError}
    end
end

# The code of a custom rule is differentiated code too, and raises its own errors.
ruled(x, limit) = x^2
function EnzymeRules.augmented_primal(config, ::Const{typeof(ruled)}, ::Type{<:Active}, x::Active, limit::Const)
    x.val < limit.val || refuse(x.val, limit.val, typeof(x))
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? x.val^2 : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(ruled)}, dret::Active, tape, x::Active, limit::Const) = (2 * x.val * dret.val, nothing)
@testset "A custom rule raises an error" begin
    calls_rule(x) = ruled(x[1], 3.0) * x[2]
    @test reverse_of(calls_rule, [2.0, 5.0]) == [20.0, 4.0]
    expected = message(raised_error(refuse, 4.0, 3.0, Active{Float64}))
    @test message(raised_error(reverse_of, calls_rule, [4.0, 5.0])) == expected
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
@testset "Batched and split derivatives" begin
    expected = message(raised_error(cubic, [2.0, 3.0]))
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
