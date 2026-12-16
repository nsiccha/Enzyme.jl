using Enzyme, Test

# A method declared `@noinline` whose every path throws (its return type is `Union{}`)
# is not differentiated: its thunk runs the primal, so that the primal's own error
# reaches the caller. The entry of that thunk is the primal itself, which kept the
# `noinline` of the method while it was also marked `alwaysinline`. LLVM rejects that
# pair, so compiling the thunk raised "broken gc calling conv fix: Attributes 'noinline
# and alwaysinline' are incompatible!" (with a dump of the whole module) instead of the
# error the primal raises.

# The shape of an entry that throws while a package extension is not loaded: a tuple of
# GC-tracked and plain fields is passed to the throwing method by value.
@noinline function noinline_unavailable(entry, ext::Symbol, package::String, args::Tuple)
    Base.get_extension(@__MODULE__, ext) === nothing &&
        error(nameof(entry), " needs ", package, " loaded")
    throw(MethodError(entry, args))
end

function noinline_solve(f, y0, t0, ts, reltol, abstol, maxsteps, args...)
    return Base.inferencebarrier(noinline_unavailable)(
        noinline_solve, :NoSuchExtension, "SomeSolver",
        (f, y0, t0, ts, reltol, abstol, maxsteps, args...),
    )::Matrix{Float64}
end

noinline_rhs(du, u, p, t) = nothing

function noinline_tuple_loss(x)
    y0 = [x[1], x[2]]
    p = [x[3]]
    sol = noinline_solve(noinline_rhs, y0, 0.0, [1.0, 2.0], 1.0e-6, 1.0e-6, 1000, p)
    return sum(sol)
end

@noinline function noinline_scalar_unavailable(x::Float64, n::Int)
    n > 0 && error("noinline_scalar_unavailable needs SomeSolver loaded")
    throw(ArgumentError("n = $n"))
end

noinline_scalar_loss(x) = Base.inferencebarrier(noinline_scalar_unavailable)(x[1] * x[2], 3)::Float64

function primal_error(thunk)
    err = try
        thunk()
        nothing
    catch e
        e
    end
    return err
end

function reverse_error(loss)
    x = [1.0, 2.0, 3.0]
    dx = zero(x)
    return primal_error(() -> autodiff(Reverse, loss, Active, Duplicated(x, dx)))
end

function forward_error(loss)
    x = [1.0, 2.0, 3.0]
    dx = [1.0, 0.0, 0.0]
    return primal_error(() -> autodiff(Forward, loss, Duplicated(x, dx)))
end

function is_primal_error(err, text)
    ok = err isa ErrorException && occursin(text, err.msg)
    # The failure this guards against prints the whole module: show only its start.
    ok || println(stderr, "Unexpected result: ", first(sprint(showerror, err), 300))
    return ok
end

@testset "A @noinline method that never returns raises its own error" begin
    @testset "Reverse, dynamic call with a tuple argument" begin
        err = reverse_error(noinline_tuple_loss)
        @test is_primal_error(err, "noinline_solve needs SomeSolver loaded")
    end
    @testset "Reverse, dynamic call with scalar arguments" begin
        err = reverse_error(noinline_scalar_loss)
        @test is_primal_error(err, "noinline_scalar_unavailable needs SomeSolver loaded")
    end
    @testset "Forward, dynamic call with a tuple argument" begin
        err = forward_error(noinline_tuple_loss)
        @test is_primal_error(err, "noinline_solve needs SomeSolver loaded")
    end
    @testset "Reverse, the method itself" begin
        err = primal_error(() -> autodiff(Reverse, noinline_scalar_unavailable, Active, Active(2.0), Const(1)))
        @test is_primal_error(err, "noinline_scalar_unavailable needs SomeSolver loaded")
    end
end
