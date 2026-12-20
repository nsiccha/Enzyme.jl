using Enzyme, Test

# A fresh cache is essential: inferring the inner reduction first hides the
# loss of keyword argument types during mutual recursion on Julia 1.10.
function recursion_fresh_interp()
    cache = @static if VERSION >= v"1.11.0-DEV.1552"
        gensym(:inference_recursion)
    else
        Enzyme.Compiler.GPUCompiler.CodeCache()
    end
    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(
        cache, nothing, Base.get_world_counter(), false, false, false,
    )
end

recursion_nested_sum(xs) = sum(sum, xs)
recursion_nested_prod(xs) = prod(prod, xs)
recursion_sum_init(x) = sum(x; init = 1.0)
recursion_nested_init(xs) = sum(recursion_sum_init, xs; init = 2.0)
recursion_sum_loss(xs, w) = sum(w .* recursion_nested_sum(xs))

@testset "Nested reductions retain concrete keyword arguments" begin
    xs = [[1.0, 2.0], [3.0, 4.0]]
    for f in (recursion_nested_sum, recursion_nested_prod, recursion_nested_init)
        interp = recursion_fresh_interp()
        @test only(Base.code_typed(f, (typeof(xs),); interp, optimize = false))[2] === Float64
    end

    # The scalar result also feeds broadcast shape/type inference in consumers.
    w = [2.0, 3.0]
    dxs = Enzyme.make_zero(xs)
    result = autodiff(ReverseWithPrimal, recursion_sum_loss, Active, Duplicated(xs, dxs), Const(w))
    @test result[2] == 50.0
    @test dxs == [[5.0, 5.0], [5.0, 5.0]]
    @test xs == [[1.0, 2.0], [3.0, 4.0]]
    @test w == [2.0, 3.0]
end

struct RecursionOuterCell
    scale::Float64
end
struct RecursionInnerCell
    scale::Float64
end

function recursion_cell(f, args...)
    T = Base.promote_op(f, map(typeof, args)...)
    return zero(T) + f(args...)
end

(f::RecursionInnerCell)(x, y, z) = f.scale * (x + y + z)
(f::RecursionOuterCell)(x, y) = x > 0 ? recursion_cell(RecursionInnerCell(f.scale), x, x, y) : 0.0
recursion_cell_loss(scale, x, y) = recursion_cell(RecursionOuterCell(scale), x, y)

@testset "Nested result-type queries for different callables" begin
    interp = recursion_fresh_interp()
    @test only(Base.code_typed(recursion_cell_loss, (Float64, Float64, Float64); interp, optimize = false))[2] === Float64

    report = Enzyme.derivative_report() do
        autodiff(ReverseWithPrimal, recursion_cell_loss, Active, Active(0.5), Const(2.0), Const(3.0))
    end
    @test report.value == ((7.0, nothing, nothing), 3.5)
    findings = only(report.derivatives).findings
    @test !any(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback), findings)
end

# Two different generated bodies share a method and a forwarding wrapper.
# Widening the inner call to Vararg{Any} loses the type of the weight.
struct RecursionKernel{ID} end
(k::RecursionKernel)(args::Vararg{Any, N}) where {N} = recursion_body(k, args...)
@generated function recursion_body(::RecursionKernel{ID}, args...) where {ID}
    if ID === :inner
        return :((args[1] + args[2], args[3].weight))
    end
    return :(recursion_child(RecursionKernel{:inner}(), args...))
end
recursion_child(k, x, y, z) = k(x, y, z)
function recursion_result(x)
    a, b = RecursionKernel{:outer}()(x, 1.0, (; weight = x))
    return a * b
end

@testset "Nested generated calls retain forwarded argument types" begin
    interp = recursion_fresh_interp()
    @test only(Base.code_typed(recursion_result, (Float64,); interp, optimize = false))[2] === Float64

    report = Enzyme.derivative_report() do
        autodiff(ReverseWithPrimal, recursion_result, Active, Active(2.0))
    end
    @test report.value == ((5.0,), 6.0)
    findings = only(report.derivatives).findings
    @test !any(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback), findings)
end

recursion_fixed(n) = n <= 0 ? 1 : recursion_fixed(n - 1) + 1
recursion_growing_type(x, n) = n <= 0 ? length(x) : recursion_type_step((x,), n - 1)
recursion_type_step(x, n) = recursion_growing_type(x, n)
recursion_growing_value(::Val{N}, n) where {N} = n <= 0 ? N : recursion_value_step(Val(N + 1), n - 1)
recursion_value_step(x, n) = recursion_growing_value(x, n)
recursion_other_cell(f::RecursionOuterCell) = RecursionInnerCell(f.scale)
recursion_other_cell(f::RecursionInnerCell) = RecursionOuterCell(f.scale)
function recursion_growing_arity(f, n, args...)
    return n <= 0 ? length(args) : recursion_growing_arity(recursion_other_cell(f), n - 1, args..., n)
end

@testset "Recursive inference still converges" begin
    interp = recursion_fresh_interp()
    @test only(Base.code_typed(recursion_fixed, (Int,); interp, optimize = false))[2] === Int
    # Growing signatures may be widened to Any. The important property here
    # is that inference terminates, rather than generating unbounded frames.
    for (f, types) in (
            (recursion_growing_type, (Tuple{Int}, Int)),
            (recursion_growing_value, (Val{1}, Int)),
            (recursion_growing_arity, (RecursionOuterCell, Int)),
        )
        interp = recursion_fresh_interp()
        @test only(Base.code_typed(f, types; interp, optimize = false))[2] in (Int, Any)
    end
    @test recursion_fixed(3) == 4
    @test recursion_growing_type((1,), 3) == 1
    @test recursion_growing_value(Val(1), 3) == 4
    @test recursion_growing_arity(RecursionOuterCell(1.0), 3) == 3
end

# An ODE adapter packs a right-hand side and its arguments into a parameter
# vector plus a nested layout, and unpacks them with a recursive `map` inside
# the right-hand side. Cold Julia 1.10 inference widened the unpacked tuple
# against `map`'s unspecialized signature, so the right-hand side was called
# dynamically and the `Vector{Int}` field met active data untyped
# (EnzymeRuntimeActivityError on registered Enzyme).
struct RecursionScalarLayout
    offset::Int
end
struct RecursionArrayLayout{N}
    offset::Int
    dims::NTuple{N, Int}
end
struct RecursionConstantLayout{T}
    value::T
end

function recursion_pack!(p, x::AbstractFloat)
    push!(p, x)
    return RecursionScalarLayout(length(p))
end
function recursion_pack!(p, x::AbstractArray{<:AbstractFloat})
    offset = length(p)
    for v in x
        push!(p, v)
    end
    return RecursionArrayLayout(offset, size(x))
end
recursion_pack!(p, x::AbstractArray{<:Integer}) = RecursionConstantLayout(copy(x))
recursion_pack!(p, x::Function) = RecursionConstantLayout(x)
recursion_pack!(p, x::Tuple) = map(v -> recursion_pack!(p, v), x)
recursion_pack!(p, x::NamedTuple) = map(v -> recursion_pack!(p, v), x)

recursion_unpack(s::RecursionScalarLayout, p) = p[s.offset]
function recursion_unpack(s::RecursionArrayLayout, p)
    return reshape(p[(s.offset + 1):(s.offset + prod(s.dims))], s.dims)
end
recursion_unpack(s::RecursionConstantLayout, p) = s.value
recursion_unpack(s::Tuple, p) = map(v -> recursion_unpack(v, p), s)
recursion_unpack(s::NamedTuple, p) = map(v -> recursion_unpack(v, p), s)

struct RecursionPackedRHS{S}
    layout::S
end
function (r::RecursionPackedRHS)(du, u, p, s)
    a, b = p[1], p[2]
    width = b - a
    f, args = recursion_unpack(r.layout, p)
    dy = f(a + s * width, u, args...)
    for j in eachindex(du)
        du[j] = width * dy[j]
    end
    return nothing
end

function recursion_decay(t, u, gain, cfg)
    dy = similar(u)
    for i in eachindex(u)
        dy[i] = -gain * cfg.rates[cfg.order[i]] * u[i]
    end
    return dy
end

@noinline function recursion_sample(u, rhs, p, s)
    d = similar(u)
    rhs(d, u, p, s)
    return d
end

function recursion_packed_loss(u, rates, gain)
    p = [0.0, 1.4]
    args = (gain, (rates = rates, order = [2, 1]))
    rhs = RecursionPackedRHS(recursion_pack!(p, (recursion_decay, args)))
    d0 = recursion_sample(u, rhs, p, 0.3)
    d1 = recursion_sample(u, rhs, p, 0.7)
    return d0[1] + 2 * d0[2] + 3 * d1[1] + 4 * d1[2]
end

@testset "Recursive map over a nested layout keeps the unpacked types" begin
    p = [0.0, 1.4]
    layout = recursion_pack!(p, (recursion_decay, (1.3, (rates = [0.5, 0.8], order = [2, 1]))))
    # The query Enzyme makes when it compiles: an unoptimized code_typed stays
    # concrete even without the repair.
    interp = recursion_fresh_interp()
    mi = Enzyme.Compiler.my_methodinstance(interp, typeof(recursion_unpack), Tuple{typeof(layout), Vector{Float64}})
    unpacked = Tuple{typeof(recursion_decay), Tuple{Float64, @NamedTuple{rates::Vector{Float64}, order::Vector{Int}}}}
    @test Enzyme.Compiler.return_type(interp, mi) === unpacked

    # loss = 1.4 * sum_i w[i] * (-gain * rates[order[i]] * u[i]), w = (4, 6), order = (2, 1)
    u, rates, gain = [1.0, 2.0], [0.5, 0.8], 1.3
    du, drates = zero(u), zero(rates)
    report = Enzyme.derivative_report() do
        autodiff(Reverse, recursion_packed_loss, Active, Duplicated(u, du), Duplicated(rates, drates), Active(gain))
    end
    @test report.value[1][3] ≈ -1.4 * (4 * 0.8 * 1.0 + 6 * 0.5 * 2.0)
    @test du ≈ [-1.4 * 4 * 1.3 * 0.8, -1.4 * 6 * 1.3 * 0.5]
    @test drates ≈ [-1.4 * 6 * 1.3 * 2.0, -1.4 * 4 * 1.3 * 1.0]
    @test u == [1.0, 2.0]
    @test rates == [0.5, 0.8]
    for d in report.derivatives
        @test !any(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback), d.findings)
    end
end
