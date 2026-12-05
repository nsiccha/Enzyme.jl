using Enzyme, Test

# `Core.Compiler.return_type` (which `Base._return_type` is) is inactive. When the
# types it is asked about are known only at run time, Julia calls it dynamically.
# The type it returns can meet, in one variable, the result of a dynamic call that
# Enzyme cannot prove inactive. When that variable is passed on to another dynamic
# call, its shadow needs one for the `return_type` result. Enzyme could not tell
# that this result is a type, which carries no derivative. Both modes raised
# `EnzymeRuntimeActivityError` while compiling the derivative.

@noinline join_type(T) = T

function joined_type_square(result_type::F, x, types) where {F}
    total = 0.0
    for T in types
        R = T isa DataType ? result_type(T) : Base.inferencebarrier(join_type)(T)
        if Base.inferencebarrier(join_type)(R) === Float64
            total += x * x
        end
    end
    return total
end

@inline base_return_type(T) = Base._return_type(+, Tuple{T, Float64})
@inline compiler_return_type(T) = Core.Compiler.return_type(+, Tuple{T, Float64}::DataType)
@inline world_return_type(T) =
    Core.Compiler.return_type(+, Tuple{T, Float64}::DataType, Base.get_world_counter())
@inline latest_return_type(T) = Base.invokelatest(Core.Compiler.return_type, +, Tuple{T, Float64})

@testset "A return_type result joined with a dynamic call's result" begin
    # `Float64` and `Int` select the squared term; the union reaches `join_type`.
    types = Any[Float64, Int, Union{Int, Float64}]
    x = 1.5
    for result_type in (base_return_type, compiler_return_type, world_return_type, latest_return_type)
        @test joined_type_square(result_type, x, types) == 2x^2
        @test autodiff(Reverse, joined_type_square, Active, Const(result_type), Active(x), Const(types))[1][2] ≈ 4x
        @test autodiff(Forward, joined_type_square, Const(result_type), Duplicated(x, 1.0), Const(types))[1] ≈ 4x
    end
end

# The same join in a loop over tuples of run-time length, whose element type is
# computed from their type, as generated code that checks types before an
# arithmetic arm does.
@inline function common_element(::Type{T}) where {T}
    if T <: Tuple && isconcretetype(T) && fieldcount(T) > 0
        first_type = fieldtype(T, 1)
        for i in 2:fieldcount(T)
            fieldtype(T, i) === first_type || return Any
        end
        return first_type
    end
    return Any
end

function checked_type_body(N)
    arguments = Any[:(getfield(types, $i)) for i in 1:N]
    bottom = foldr((argument, rest) -> :($argument === Union{} || $rest), arguments; init = false)
    return quote
        $bottom && return Union{}
        Base._return_type(f, Core.apply_type(Tuple, $(arguments...)))
    end
end
@inline @generated checked_type(f, types::Vararg{Type, N}) where {N} = checked_type_body(N)

function tuple_groups_loglik(mu, sigma, groups)
    total = 0.0
    for group in groups
        E = common_element(typeof(group))
        centered = checked_type(-, E, Float64)
        shifted = checked_type(y -> y + 0.25, centered)
        # Passes the joined type to another dynamic call.
        checked_type((y, mu, sigma) -> (y - mu) / sigma, shifted, Float64, Float64)
        if isconcretetype(shifted) && shifted <: Float64
            for y in group
                z = (y - mu) / sigma
                total += -log(sigma) - z^2 / 2
            end
        else
            for y in group
                v = y - mu
                v isa Float64 || throw(MethodError(tuple_groups_loglik, (v,)))
                z = v / sigma
                total += -log(sigma) - z^2 / 2
            end
        end
    end
    return total
end

function tuple_groups_reference(mu, sigma, groups)
    n = sum(length, groups; init = 0)
    residual = sum(g -> sum(y -> y - mu, g; init = 0.0), groups; init = 0.0)
    squares = sum(g -> sum(y -> (y - mu)^2, g; init = 0.0), groups; init = 0.0)
    value = -n * log(sigma) - squares / (2sigma^2)
    return value, (residual / sigma^2, -n / sigma + squares / sigma^3)
end

@testset "Type-checked arithmetic over tuples of run-time length" begin
    mu, sigma = 0.1, 1.3
    for groups in (
            Tuple{Vararg{Float64}}[(0.25, 0.9), (), (0.7,)],
            Tuple{Vararg{Float64}}[(), ()],
            [[0.25, 0.9], Float64[], [0.7]],
        )
        original = deepcopy(groups)
        value, gradient = tuple_groups_reference(mu, sigma, groups)
        @test tuple_groups_loglik(mu, sigma, groups) ≈ value
        result = autodiff(ReverseWithPrimal, tuple_groups_loglik, Active, Active(mu), Active(sigma), Const(groups))
        @test result[2] ≈ value
        @test result[1][1] ≈ gradient[1]
        @test result[1][2] ≈ gradient[2]
        @test groups == original
    end
end
