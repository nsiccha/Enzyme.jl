using Enzyme, Test

# Forward over Reverse of calls that Reverse resolves at run time. The reverse pass of
# such a call saves the caller's list of grown vectors, and the outer Forward pass must
# not look into that object: it can have one of several types with different layouts.

@noinline sixth_powers(x) = sum(abs2, x .^ 3)
@noinline cubes(x) = x .^ 3
@noinline sixth_powers(a, b, c) = a^6 + b^6 + c^6

@noinline function store_cubes!(y, x)
    for i in eachindex(x)
        y[i] = x[i]^3
    end
    return nothing
end

@noinline function append_cubes!(y, x)
    for xi in x
        push!(y, xi^3)
    end
    return nothing
end

# Each returns the sum of x[i]^6.
returned_number(x) = Base.inferencebarrier(sixth_powers)(x)::Float64
returned_vector(x) = sum(abs2, Base.inferencebarrier(cubes)(x)::Vector{Float64})
splatted_vector(x) = Base.inferencebarrier(sixth_powers)(x...)::Float64

function stored_vector(x)
    y = zero(x)
    Base.inferencebarrier(store_cubes!)(y, x)
    return sum(abs2, y)
end

function grown_vector(x)
    y = Float64[]
    Base.inferencebarrier(append_cubes!)(y, x)
    return sum(abs2, y)
end

function dynamic_gradient(f, x)
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(x, dx))
    return dx
end

@testset "Forward over Reverse of a call resolved at run time: $f" for f in
    (returned_number, returned_vector, splatted_vector, stored_vector, grown_vector)
    x = [0.5, -1.5, 2.0]
    v = [1.0, 0.5, -1.0]
    w = [0.0, -2.0, 0.25]
    @test dynamic_gradient(f, x) ≈ 6 .* x .^ 5
    for seed in (Duplicated(x, v), BatchDuplicated(x, (v, w)))
        result = try
            only(autodiff(Forward, dynamic_gradient, Const(f), seed))
        catch err
            # Before refilled_vector_seeds, runtime_iterate_augfwd already
            # rejected this splat. Never mask a type analysis error here.
            f === splatted_vector && v"1.12-" <= VERSION < v"1.14-" &&
                err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
            @test_broken false
            continue
        end
        if seed isa BatchDuplicated
            hv, hw = result
            @test hv ≈ 30 .* x .^ 4 .* v
            @test hw ≈ 30 .* x .^ 4 .* w
        else
            @test result ≈ 30 .* x .^ 4 .* v
        end
    end
end
