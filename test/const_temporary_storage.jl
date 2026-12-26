using Enzyme, LinearAlgebra, Test

# Decision 1bz5l37 requires EnzymeRuntimeActivityError when a mixed-activity
# site would give a Const buffer a separate zero shadow even though the
# function fills it with differentiated values and reads them back. Separate
# shadows for the write and read silently lost the stored derivative.

const StorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

# A callable that keeps a buffer between calls: it reuses the buffer when it fits and
# allocates one otherwise, so the buffer it fills is a merge of the two.
struct BufferedSum
    slot::Base.RefValue{Union{Nothing, Vector{Float64}}}
end
BufferedSum() = BufferedSum(Ref{Union{Nothing, Vector{Float64}}}(nothing))

@noinline function fill_exp!(z, u, x)
    z .= exp.(u .* x)
    return z
end

function scratch(b, x)
    z = b.slot[]
    if !(z isa Vector{Float64}) || length(z) != length(x)
        z = similar(x)
        b.slot[] = z
    end
    return z
end

function (b::BufferedSum)(u, x)
    z = scratch(b, x)
    fill_exp!(z, u, x)
    return sum(z) + sum(z .* x)
end

# Reads the buffer back through a second load of the field.
function reloaded(b::BufferedSum, u, x)
    z = scratch(b, x)
    fill_exp!(z, u, x)
    return sum(b.slot[]::Vector{Float64}) + sum(z .* x)
end

# The stores and the reads are in the differentiated function itself.
function inlined(b::BufferedSum, u, x)
    z = scratch(b, x)
    @inbounds for i in eachindex(x)
        z[i] = exp(u * x[i])
    end
    s = 0.0
    @inbounds for i in eachindex(x)
        s += z[i] * (1 + x[i])
    end
    return s
end

# Writes differentiated values into the buffer and never reads them.
function write_only(b::BufferedSum, u, x)
    z = scratch(b, x)
    fill_exp!(z, u, x)
    return u * sum(x)
end

# Remembers its last value in a `Const` field that it never reads.
struct Remember
    last::Base.RefValue{Float64}
end
function remembered(r::Remember, u, x)
    s = sum(exp.(u .* x))
    r.last[] = s
    return s
end

# Other ways to fill the buffer and to read it back. The first three shared one
# zero-filled copy between their stores and their reads and returned the right
# derivative before the check. The last two returned `0.0`.
broadcasted(b, u, x) = (z = scratch(b, x); z .= u .* x; sum(abs2, z))
copied(b, u, x) = (z = scratch(b, x); copyto!(z, u .* x); sum(abs2, z))

# A BLAS product into the buffer.
struct Workspace
    A::Matrix{Float64}
    slot::Base.RefValue{Union{Nothing, Vector{Float64}}}
end
function multiplied(w::Workspace, u, x)
    z = scratch(w, x)
    mul!(z, w.A, u .* x)
    return sum(abs2, z)
end

# A BLAS product into the buffer that nothing reads.
function product_only(w::Workspace, u, x)
    z = scratch(w, x)
    mul!(z, w.A, u .* x)
    return u * sum(x)
end

@noinline total(z) = sum(abs2, z)
read_by_call(b, u, x) = (z = scratch(b, x); z .= u .* x; total(z))
read_by_blas(b, u, x) = (z = scratch(b, x); z .= u .* x; dot(z, x))

# One helper fills the buffer and another reads it. Each fetches it from the `Const`
# object itself, so neither stores and reads; the function that calls both does.
@noinline fill_from!(b, u, x) = (z = scratch(b, x); z .= exp.(u .* x); nothing)
@noinline read_from(b, x) = (z = scratch(b, x); sum(z) + sum(z .* x))
split_calls(b, u, x) = (fill_from!(b, u, x); read_from(b, x))
function shared_slot(b, other, u, x)
    z = scratch(b, x)
    fill_exp!(z, u, x)
    return sum(z) + read_from(other, x)
end

# The same with a BLAS reader. Julia 1.12 declares the BLAS routine under a name of
# the call site, so only its `enzyme_math` attribute says that it is `ddot`.
@noinline read_dot(b, x) = dot(scratch(b, x), x)
split_dot(b, u, x) = (fill_from!(b, u, x); read_dot(b, x))

# Only the reader receives the holder. Julia can spill a copy of the holder
# for the call to read_from while taking the writer's argument directly from it.
@noinline fill_arg!(z, u, x) = (z .= exp.(u .* x); nothing)
split_arg(b, u, x) = (fill_arg!(scratch(b, x), u, x); read_from(b, x))

# A helper fills a buffer that nothing reads. Its caller reads a different field.
struct Logged
    data::Vector{Float64}
    slot::Base.RefValue{Union{Nothing, Vector{Float64}}}
end
@noinline log_values!(m::Logged, u) = (z = scratch(m, m.data); z .= exp.(u .* m.data); nothing)
function logged(m::Logged, u)
    log_values!(m, u)
    return u * sum(m.data)
end
logged_before(x) = (m = Logged(copy(x), Ref{Union{Nothing, Vector{Float64}}}(nothing)); logged(m, 0.3); m)

# Refreshes the buffer from `Const` data only and reads it beside active data.
@noinline fill_square!(z, x) = (z .= x .^ 2; z)
@noinline weighted(z, u) = u * sum(z)
function refreshed(b::BufferedSum, u, x)
    z = scratch(b, x)
    fill_square!(z, x)
    return weighted(z, u)
end

# Holds data that is read beside a value that is only written.
struct Tracked
    data::Vector{Float64}
    last::Base.RefValue{Float64}
end
@noinline function apply_all(f, n)
    s = 0.0
    for i in 1:n
        s += f(i)
    end
    return s
end
function tracked(m::Tracked, u)
    s = apply_all(i -> exp(u * m.data[i]), length(m.data))
    m.last[] = s
    return s
end

lower_solve(x, F, y) = sum(abs2, F.L \ (y .- x))

# A destination that a copy may grow, then solved in place. Julia 1.13's triangular
# `ldiv!(Y, A, B)` copies `B` into `Y` with `copy!`, which grows `Y` when it is shorter
# (snag ran-test-rules-i-583cd7ff). Growing moves the elements to new memory and reads
# none of them back, so a `Const` destination that nothing differentiated reads is only
# written.
solve_into!(Y, A, B) = (LinearAlgebra.LAPACK.trtrs!('U', 'N', 'N', A, copy!(Y, B)); nothing)
triangular_into!(Y, M, B) = (ldiv!(Y, UpperTriangular(M), B); nothing)
# A buffer of the holder that may grow to fit: filled and read back, or only filled.
# `reused` keeps the buffer the holder has, whatever its length, and allocates one
# otherwise. As with `scratch`, the buffer is a merge of the two; the check runs where
# such a merge would give the `Const` data a zero copy of its own.
function reused(b, x)
    z = b.slot[]
    if !(z isa Vector{Float64})
        z = similar(x)
        b.slot[] = z
    end
    return z
end
grown_copy(b, u, x) = (z = reused(b, x); copy!(z, u .* x); sum(abs2, z))
grown_fill(b, u, x) = (z = reused(b, x); resize!(z, length(x)); z .= u .* x; sum(abs2, z))
grown_written(b, u, x) = (z = reused(b, x); copy!(z, u .* x); u * sum(x))
holding(n) = BufferedSum(Ref{Union{Nothing, Vector{Float64}}}(zeros(n)))

filled(x) = (b = BufferedSum(); b(0.3, x); b)
filled(f, x) = (b = BufferedSum(); f(b, 0.3, x); b)
workspace(A, x) = (w = Workspace(A, Ref{Union{Nothing, Vector{Float64}}}(nothing)); multiplied(w, 0.3, x); w)

@testset "Const data as temporary storage" begin
    x = [0.0, 0.5, -0.25]
    u = 0.3
    expected = sum(x .* exp.(u .* x)) + sum(x .^ 2 .* exp.(u .* x))

    @testset "A buffer that is filled and read back raises" begin
        for f in (BufferedSum(), reloaded, inlined)
            call(mode, args...) = f isa BufferedSum ? autodiff(mode, Const(filled(x)), args...) :
                autodiff(mode, f, Const(filled(x)), args...)
            @test_throws StorageError call(Reverse, Active(u), Const(x))
            @test_throws StorageError call(Forward, Duplicated(u, 1.0), Const(x))
        end
    end

    @testset "Other ways to fill and read the buffer raise" begin
        for f in (broadcasted, copied, read_by_call, read_by_blas, split_dot)
            @test_throws StorageError autodiff(Reverse, f, Active, Const(filled(f, x)), Active(u), Const(x))
            @test_throws StorageError autodiff(Forward, f, Const(filled(f, x)), Duplicated(u, 1.0), Const(x))
        end
        A = [2.0 0.5 0.0; 0.1 1.0 0.3; 0.0 0.2 3.0]
        @test_throws StorageError autodiff(Reverse, multiplied, Active, Const(workspace(A, x)), Active(u), Const(x))
        @test_throws StorageError autodiff(Forward, multiplied, Const(workspace(A, x)), Duplicated(u, 1.0), Const(x))
    end

    @testset "Separate writer and reader in $f" for f in (split_calls, split_arg)
        err = try
            autodiff(Reverse, f, Active, Const(filled(x)), Active(u), Const(x))
            nothing
        catch e
            e
        end
        @test err isa StorageError
        msg = sprint(showerror, err)
        @test occursin("b::", msg)
        @test occursin("BufferedSum", msg)
        @test occursin("Duplicated(x, make_zero(x))", msg)
        @test !occursin("set_runtime_activity", msg)
        @test_throws StorageError autodiff(Forward, f, Const(filled(x)), Duplicated(u, 1.0), Const(x))
        b = filled(x)
        @test autodiff(Reverse, f, Active, Duplicated(b, make_zero(b)), Active(u), Const(x))[1][2] ≈ expected
        b = filled(x)
        @test autodiff(Forward, f, Duplicated(b, make_zero(b)), Duplicated(u, 1.0), Const(x))[1] ≈ expected
    end

    @testset "The message says to pass Duplicated" begin
        err = try
            autodiff(Reverse, Const(filled(x)), Active, Active(u), Const(x))
            nothing
        catch e
            e
        end
        @test err isa StorageError
        msg = sprint(showerror, err)
        @test occursin("temporary storage", msg)
        @test occursin("Duplicated(x, make_zero(x))", msg)
        @test occursin("BufferedSum", msg)
        @test !occursin("set_runtime_activity", msg)
    end

    @testset "A buffer the call allocates is no Const data" begin
        @test autodiff(Reverse, Const(BufferedSum()), Active, Active(u), Const(x))[1][1] ≈ expected
        @test autodiff(Forward, Const(BufferedSum()), Duplicated(u, 1.0), Const(x))[1] ≈ expected
        @test autodiff(Reverse, Const(filled([1.0])), Active, Active(u), Const(x))[1][1] ≈ expected
        @test autodiff(Forward, Const(filled([1.0])), Duplicated(u, 1.0), Const(x))[1] ≈ expected
        # A second helper fetches the new pointer from the constant slot itself.
        @test_throws StorageError autodiff(Reverse, split_arg, Active, Const(BufferedSum()), Active(u), Const(x))
        @test_throws StorageError autodiff(Forward, split_arg, Const(BufferedSum()), Duplicated(u, 1.0), Const(x))
        b = BufferedSum()
        @test_throws StorageError autodiff(Reverse, shared_slot, Active, Const(b), Const(BufferedSum(b.slot)), Active(u), Const(x))
        b = BufferedSum()
        @test_throws StorageError autodiff(Forward, shared_slot, Const(b), Const(BufferedSum(b.slot)), Duplicated(u, 1.0), Const(x))
    end

    @testset "Duplicated storage differentiates" begin
        for b in (filled(x), BufferedSum())
            @test autodiff(Reverse, Duplicated(b, make_zero(b)), Active, Active(u), Const(x))[1][1] ≈ expected
        end
        b = filled(x)
        @test autodiff(Forward, Duplicated(b, make_zero(b)), Duplicated(u, 1.0), Const(x))[1] ≈ expected
        for f in (reloaded, inlined)
            b = filled(x)
            @test autodiff(Reverse, f, Active, Duplicated(b, make_zero(b)), Active(u), Const(x))[1][2] ≈ expected
            b = filled(x)
            @test autodiff(Forward, f, Duplicated(b, make_zero(b)), Duplicated(u, 1.0), Const(x))[1] ≈ expected
        end
        for (f, value) in (
                (broadcasted, 2u * sum(abs2, x)), (copied, 2u * sum(abs2, x)), (read_by_call, 2u * sum(abs2, x)),
                (read_by_blas, sum(abs2, x)), (split_dot, sum(x .^ 2 .* exp.(u .* x))),
            )
            b = filled(f, x)
            @test autodiff(Reverse, f, Active, Duplicated(b, make_zero(b)), Active(u), Const(x))[1][2] ≈ value
            b = filled(f, x)
            @test autodiff(Forward, f, Duplicated(b, make_zero(b)), Duplicated(u, 1.0), Const(x))[1] ≈ value
        end
        A = [2.0 0.5 0.0; 0.1 1.0 0.3; 0.0 0.2 3.0]
        w = workspace(A, x)
        @test autodiff(Reverse, multiplied, Active, Duplicated(w, make_zero(w)), Active(u), Const(x))[1][2] ≈ 2u * sum(abs2, A * x)
        w = workspace(A, x)
        @test autodiff(Forward, multiplied, Duplicated(w, make_zero(w)), Duplicated(u, 1.0), Const(x))[1] ≈ 2u * sum(abs2, A * x)
    end

    @testset "Const data that is only written keeps differentiating" begin
        @test autodiff(Reverse, write_only, Active, Const(filled(x)), Active(u), Const(x))[1][2] ≈ sum(x)
        @test autodiff(Forward, write_only, Const(filled(x)), Duplicated(u, 1.0), Const(x))[1] ≈ sum(x)
        gradient = sum(x .* exp.(u .* x))
        @test autodiff(Reverse, remembered, Active, Const(Remember(Ref(0.0))), Active(u), Const(x))[1][2] ≈ gradient
        @test autodiff(Forward, remembered, Const(Remember(Ref(0.0))), Duplicated(u, 1.0), Const(x))[1] ≈ gradient
        A = [2.0 0.5 0.0; 0.1 1.0 0.3; 0.0 0.2 3.0]
        @test autodiff(Reverse, product_only, Active, Const(workspace(A, x)), Active(u), Const(x))[1][2] ≈ sum(x)
        @test autodiff(Forward, product_only, Const(workspace(A, x)), Duplicated(u, 1.0), Const(x))[1] ≈ sum(x)
    end

    @testset "A buffer only a helper writes keeps differentiating" begin
        @test autodiff(Reverse, logged, Active, Const(logged_before(x)), Active(u))[1][2] ≈ sum(x)
        @test autodiff(Forward, logged, Const(logged_before(x)), Duplicated(u, 1.0))[1] ≈ sum(x)
    end

    @testset "A buffer refreshed from Const data keeps differentiating" begin
        @test autodiff(Reverse, refreshed, Active, Const(filled(x)), Active(u), Const(x))[1][2] ≈ sum(abs2, x)
        @test autodiff(Forward, refreshed, Const(filled(x)), Duplicated(u, 1.0), Const(x))[1] ≈ sum(abs2, x)
    end

    @testset "A vector that a call grows is written, not read" begin
        A = [2.0 0.5 0.1; 0.0 1.0 0.3; 0.0 0.0 3.0]
        b = [0.1, 0.3, 0.7]
        solution = UpperTriangular(A) \ b
        reverse_db(f, n) = (db = zero(b); autodiff(Reverse, f, Const, Const(zeros(n)), Const(copy(A)), Duplicated(copy(b), db)); db)
        forward_y(f, n) = (y = zeros(n); autodiff(Forward, f, Const, Const(y), Const(copy(A)), Duplicated(copy(b), ones(3))); y)
        # The reported shape: Julia 1.13 grows `Y` here, earlier versions copy with `copyto!`.
        @test reverse_db(triangular_into!, 3) == zero(b)
        @test forward_y(triangular_into!, 3) ≈ solution
        # A destination of length 2 grows to 3 in the call. Julia 1.11 and 1.12 grow it
        # in a closure that gets the vector and its data pointer in its captures.
        for n in (3, 2)
            @test reverse_db(solve_into!, n) == zero(b)
            @test forward_y(solve_into!, n) ≈ solution
        end
        # Growing a buffer hides no read of it: filled and read back, it raises.
        for n in (3, 2), f in (grown_copy, grown_fill)
            @test_throws StorageError autodiff(Reverse, f, Active, Const(holding(n)), Active(u), Const(x))
            @test_throws StorageError autodiff(Forward, f, Const(holding(n)), Duplicated(u, 1.0), Const(x))
        end
        for n in (3, 2)
            @test autodiff(Reverse, grown_written, Active, Const(holding(n)), Active(u), Const(x))[1][2] ≈ sum(x)
            @test autodiff(Forward, grown_written, Const(holding(n)), Duplicated(u, 1.0), Const(x))[1] ≈ sum(x)
        end
    end

    @testset "A read-only factorization stays Const" begin
        A = [2.0 0.5 0.0; 0.5 1.0 0.3; 0.0 0.3 3.0]
        F = cholesky(A)
        y = [0.1, 0.3, 0.7]
        dx = zero(x)
        autodiff(Reverse, lower_solve, Active, Duplicated(copy(x), dx), Const(F), Const(y))
        @test dx ≈ -2 .* (A \ (y .- x))
    end

    @testset "A written field beside data that is read keeps differentiating" begin
        gradient = sum(x .* exp.(u .* x))
        @test autodiff(Reverse, tracked, Active, Const(Tracked(copy(x), Ref(0.0))), Active(u))[1][2] ≈ gradient
        @test autodiff(Forward, tracked, Const(Tracked(copy(x), Ref(0.0))), Duplicated(u, 1.0))[1] ≈ gradient
    end
end
