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
