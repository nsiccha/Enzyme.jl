using Enzyme, Test

# With runtime activity the reverse of a function compares a pointer with its
# shadow before it uses what a store left at the shadow: equal pointers mean that
# the memory is inactive at run time, and the shadow is then the primal memory
# itself. For a pointer argument the reverse compares the two arguments it was
# called with.
#
# The caller did not pass the primal of an argument the callee only writes
# through and does not capture: without runtime activity the reverse of the
# callee reads nothing through it. The reverse call got an undefined value in
# its place, which then decided the comparison.
#
# - For a Julia object that value is the address of `nothing`, so the argument
#   always compared as active. Where the written object was inactive at run
#   time (a `Const` struct on one path, a new one on the other), the reverse
#   read the value the callee had stored into the `Const` struct as a
#   derivative and stored zero over it: a gradient made of a primal value and
#   a changed `Const` input, without an error.
# - For a buffer on the stack (the tuple a function returns through a pointer)
#   it is LLVM's `undef`. Julia's own optimization left that comparison alone,
#   so gradients were right, but C and C++ code compiled with the same library
#   lost the derivative once LLVM folded the comparison.
#
# With the repair `runtime_activity_writeonly_arguments` the reverse call gets
# the primal pointer wherever the callee may compare it.

const WRITTEN_ARGUMENTS_REPAIRED =
    Enzyme.has_dogfood_repair(:runtime_activity_writeonly_arguments)

# Decision 1bz5l37 (repair `const_storage_error`, `test/const_temporary_storage.jl`)
# requires `EnzymeRuntimeActivityError` where a function stores values that depend
# on a differentiated input into `Const` data behind a mixed-activity site and reads
# them back, also where one zero shadow happens to carry the whole derivative.
const CONST_STORAGE_CHECKED = Enzyme.has_dogfood_repair(:const_storage_error)

mutable struct WrittenCell
    value::Float64
end

# Only writes through its first argument.
@noinline function square_into!(cell::WrittenCell, x::Vector{Float64})
    cell.value = x[1] * x[1]
    return nothing
end

# The callers below compare the written value, so their reverse pass needs it.
# The call is then split into a forward call and a reverse call, not run in the
# reverse pass alone.
function through_new_cell(x::Vector{Float64})
    cell = WrittenCell(0.0)
    square_into!(cell, x)
    r = cell.value
    return r > 1.0 ? 3.0 * r : r
end

# The written struct is a `Const` argument on one path and new on the other.
function through_either_cell(x::Vector{Float64}, cell::WrittenCell, fresh::Bool)
    target = fresh ? WrittenCell(0.0) : cell
    square_into!(target, x)
    r = target.value
    return r > 1.0 ? 3.0 * r : r
end

# Julia returns the three numbers through a buffer its caller passes.
@noinline three_values(x::Float64) = (x * x, x + 1.0, 2.0 * x)

function through_buffer(x::Vector{Float64})
    r = three_values(x[1])
    return r[1] > 1.0 ? 3.0 * r[1] + r[2] : r[1]
end

through_new_cell_derivative(x) = x[1]^2 > 1.0 ? 6.0 * x[1] : 2.0 * x[1]
through_buffer_derivative(x) = x[1]^2 > 1.0 ? 6.0 * x[1] + 1.0 : 2.0 * x[1]

const WRITTEN_POINTS = ([3.0], [0.5], [-2.0])

function reverse_gradient(mode, f, x, rest...)
    dx = zero(x)
    autodiff(mode, f, Active, Duplicated(copy(x), dx), rest...)
    return dx
end

@testset "A callee that only writes through an argument" begin
    for (f, derivative) in (
            (through_new_cell, through_new_cell_derivative),
            (through_buffer, through_buffer_derivative),
        )
        for x in WRITTEN_POINTS
            expected = [derivative(x)]
            for mode in (
                    Reverse, ReverseWithPrimal,
                    set_runtime_activity(Reverse), set_runtime_activity(ReverseWithPrimal),
                )
                @test reverse_gradient(mode, f, x) ≈ expected rtol = 1.0e-12
            end
            dx = zero(x)
            _, primal = autodiff(set_runtime_activity(ReverseWithPrimal), f, Active, Duplicated(copy(x), dx))
            @test primal == f(x)
            @test autodiff(set_runtime_activity(Forward), f, Duplicated(copy(x), [1.0]))[1] ≈ expected[1] rtol = 1.0e-12

            # Split mode keeps what the reverse call needs on a tape.
            forward, reverse = autodiff_thunk(
                set_runtime_activity(ReverseSplitWithPrimal), Const{typeof(f)}, Active,
                Duplicated{Vector{Float64}},
            )
            dx = zero(x)
            argument = Duplicated(copy(x), dx)
            tape, primal, _ = forward(Const(f), argument)
            reverse(Const(f), argument, 1.0, tape)
            @test primal == f(x)
            @test dx ≈ expected rtol = 1.0e-12

            # Two derivatives at once.
            dx1, dx2 = zero(x), zero(x)
            autodiff(set_runtime_activity(Reverse), f, Active, BatchDuplicated(copy(x), (dx1, dx2)))
            @test dx1 ≈ expected rtol = 1.0e-12
            @test dx2 ≈ expected rtol = 1.0e-12
        end
    end
end

@testset "The written struct is Const on one path" begin
    for x in WRITTEN_POINTS
        # A new struct: the derivative flows through it, the Const one is untouched.
        cell = WrittenCell(-1.0)
        @test reverse_gradient(set_runtime_activity(Reverse), through_either_cell, x, Const(cell), Const(true)) ≈
            [through_new_cell_derivative(x)] rtol = 1.0e-12
        @test cell.value == -1.0

        # The Const struct under static activity: the function stores a value that
        # depends on `x` into it and reads it back, so `Const(cell)` does not hold.
        if CONST_STORAGE_CHECKED
            err = try
                reverse_gradient(Reverse, through_either_cell, x, Const(WrittenCell(-1.0)), Const(false))
                nothing
            catch e
                e
            end
            @test err isa Enzyme.Compiler.EnzymeRuntimeActivityError
            @test occursin("temporary storage", sprint(showerror, err))
        end

        # The same struct with a shadow of its own: the whole derivative comes back.
        cell = WrittenCell(-1.0)
        @test reverse_gradient(
            Reverse, through_either_cell, x, Duplicated(cell, make_zero(cell)), Const(false),
        ) ≈ [through_new_cell_derivative(x)] rtol = 1.0e-12
        @test cell.value == x[1]^2

        # The Const struct under runtime activity: its memory is inactive when the
        # derivative runs, so what the callee stores into it carries no derivative,
        # and the reverse pass leaves the stored value alone.
        for mode in (set_runtime_activity(Reverse), set_runtime_activity(ReverseWithPrimal))
            cell = WrittenCell(-1.0)
            dx = zero(x)
            result = autodiff(mode, through_either_cell, Active, Duplicated(copy(x), dx), Const(cell), Const(false))
            if WRITTEN_ARGUMENTS_REPAIRED
                @test cell.value == x[1]^2
                @test dx == [0.0]
            end
            if mode === set_runtime_activity(ReverseWithPrimal)
                @test result[2] == through_new_cell(x)
            end
        end

        if WRITTEN_ARGUMENTS_REPAIRED
            forward, reverse = autodiff_thunk(
                set_runtime_activity(ReverseSplitWithPrimal), Const{typeof(through_either_cell)}, Active,
                Duplicated{Vector{Float64}}, Const{WrittenCell}, Const{Bool},
            )
            cell = WrittenCell(-1.0)
            dx = zero(x)
            arguments = (Duplicated(copy(x), dx), Const(cell), Const(false))
            tape, primal, _ = forward(Const(through_either_cell), arguments...)
            reverse(Const(through_either_cell), arguments..., 1.0, tape)
            @test primal == through_new_cell(x)
            @test cell.value == x[1]^2
            @test dx == [0.0]
        end
    end
end

# The reverse calls of the derivative as libEnzyme leaves it, before LLVM
# optimizes it again.
function reverse_calls(f; runtime_activity)
    io = IOBuffer()
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active, Tuple{Duplicated{Vector{Float64}}};
        raw = true, dump_module = true, second_stage = false, debuginfo = :none,
        RuntimeActivity = runtime_activity,
    )
    return filter(contains(r"call .*@\"?diffe"), split(String(take!(io)), '\n'))
end

# An undefined pointer among the operands of a call: LLVM's `undef`, or the
# address of `nothing` that stands for it where Julia tracks the pointer.
undefined_pointer(call) = contains(call, r"(\*|\bptr)[^,()]* undef\b") || contains(call, "ejl_jl_nothing")

@testset "The reverse call gets the primal the callee compares" begin
    for f in (through_new_cell, through_buffer)
        calls = reverse_calls(f; runtime_activity = true)
        if WRITTEN_ARGUMENTS_REPAIRED
            @test !any(undefined_pointer, calls)
        end
    end
end
