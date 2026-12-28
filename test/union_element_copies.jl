using Enzyme, Test

# An array with elements such as `Union{Nothing, Float64}` keeps the bytes that select the member
# behind its elements. Enzyme had no type for a number read from it, took it for an integer when it
# was copied into another array, and lost its derivative without an error.
copy_one!(u, v) = (u[1] = v[2]; nothing)
function copy_all!(u, v)
    for i in eachindex(u, v)
        u[i] = v[i]
    end
    return nothing
end
function copy_one(x, u, v)
    copy_one!(u, v)
    z = u[1]
    return z isa AbstractFloat ? z * x : x
end
function copy_all(x, u, v)
    copy_all!(u, v)
    z = u[2]
    return z isa AbstractFloat ? z * x : x
end
function copy_within(x, u, v)
    v[1] = v[2]
    z = v[1]
    return z isa AbstractFloat ? z * x : x
end
function sum_copied(x, u, v)
    s = zero(x)
    for i in eachindex(u, v)
        z = u[i] = v[i]
        z isa AbstractFloat && (s += (2i - 3) * z)
    end
    return s * x
end

@testset "copy between Vector{$U}, runtime activity $rta" for U in (Union{Nothing, Float64}, Union{Missing, Float32}, Union{Nothing, Missing, Float64}), rta in (false, true)
    mode = set_runtime_activity(Reverse, rta)
    F = U <: Union{Missing, Float32} ? Float32 : Float64
    for (f, want_v) in ((copy_one, [0.0, 0.5]), (copy_all, [0.0, 0.5]), (copy_within, [0.0, 0.5]), (sum_copied, [-0.5, 0.5]))
        u, v = U[F(0.3), F(0.75)], U[F(0.3), F(0.75)]
        du, dv = U[F(0), F(0)], U[F(0), F(0)]
        g = autodiff(mode, f, Active, Active(F(0.5)), Duplicated(u, du), Duplicated(v, dv))[1][1]
        @test g ≈ (f === sum_copied ? 0.45 : 0.75)
        @test dv == want_v
        @test du == [0.0, 0.0]
    end
end

kept(x, v) = (w = filter(!isnothing, v); z = w[2]; z === nothing ? x : z * x)
@testset "filter" begin
    U = Union{Nothing, Float64}
    dv = U[0.0, 0.0, 0.0]
    if VERSION < v"1.11-"
        # Not repaired: the type of the new array's elements is lost.
        @test_throws Enzyme.Compiler.EnzymeNoTypeError autodiff(Reverse, kept, Active, Active(0.5), Duplicated(U[0.3, nothing, 0.75], dv))
    else
        dv = U[0.0, nothing, 0.0]
        @test autodiff(Reverse, kept, Active, Active(0.5), Duplicated(U[0.3, nothing, 0.75], dv))[1][1] == 0.75
        @test dv[1] === 0.0 && dv[3] === 0.5
    end
end

@testset "elements without a number" for w in (nothing, missing)
    U = Union{typeof(w), Float64}
    u, v = U[0.3, 0.7], U[0.3, w]
    du, dv = U[0.0, 0.0], U[0.0, w]
    @test autodiff(Reverse, copy_all, Active, Active(0.5), Duplicated(u, du), Duplicated(v, dv))[1][1] == 1.0
    @test dv[1] === 0.0 && dv[2] === w
end

@testset "Forward copy between Vector{$U}" for U in (Union{Nothing, Float64}, Union{Missing, Float64}, Union{Int, Float64})
    u, v = U[0.3, 0.7], U[0.3, 0.7]
    du, dv = U[0.0, 0.0], U[0.0, 4.0]
    autodiff(Forward, copy_one!, Const, Duplicated(u, du), Duplicated(v, dv))
    @test du == [4.0, 0.0]
end

# These programs also use the bytes of a number in another way than to compute or to copy, for
# example to compare it while sorting. With a type for every number read, type analysis raised an
# error for them.
const MaybeNumber = Union{Missing, Float64}
no_numbers() = MaybeNumber[0.0, 0.0, 0.0, 0.0]
number(::Missing) = 0.0
number(z::Float64) = z
function weighted_squares(w)
    s = 0.0
    for k in eachindex(w)
        s += k * number(w[k])^2
    end
    return s
end
function copy_enumerated(u, v)
    for (k, z) in enumerate(v)
        u[k] = z
    end
    return weighted_squares(u)
end
squares_of_unique(v) = weighted_squares(unique(v))
function choose_elements(u, v, i)
    z = ifelse(i > 2, v[i], u[i])
    y = ifelse(i > 2, v[i - 1], u[i])
    u[1] = z
    u[2] = y
    return weighted_squares(u)
end
squares_of_sorted(v) = weighted_squares(sort!(copy(v)))
times_second(x, v) = x * number(sort!(copy(v))[2])

@testset "bytes of a number that are also read as an integer" begin
    v = MaybeNumber[0.75, 0.25, 2.0, 1.25]
    dv = no_numbers()
    autodiff(Reverse, copy_enumerated, Active, Duplicated(no_numbers(), no_numbers()), Duplicated(copy(v), dv))
    @test dv == [1.5, 1.0, 12.0, 10.0]
    @test autodiff(Forward, squares_of_sorted, Duplicated(copy(v), MaybeNumber[1.0, 1.0, 1.0, 1.0]))[1] == 27.0
    if VERSION < v"1.11-"
        dv = no_numbers()
        autodiff(Reverse, squares_of_unique, Active, Duplicated(copy(v), dv))
        @test dv == [1.5, 1.0, 12.0, 10.0]
        w, dw = MaybeNumber[0.75, 0.25, missing, 1.25], MaybeNumber[0.0, 0.0, missing, 0.0]
        autodiff(Reverse, choose_elements, Active, Duplicated(no_numbers(), no_numbers()), Duplicated(w, dw), Const(4))
        @test isequal(dw, MaybeNumber[0.0, 0.0, missing, 2.5])
        @test autodiff(Forward, times_second, Duplicated(0.5, 1.0), Const(v))[1] == 0.75
        @test autodiff(Reverse, times_second, Active, Active(0.5), Const(v))[1][1] == 0.75
    end
end
