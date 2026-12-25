using Enzyme, Test

# A `Const` array that the program compares with the active destination (`out === W`).
#
# Where a comparison shows two pointers to be equal, LLVM may use either in place of the other. So a
# merge that computes the address of `out` on every side, or picks `out` itself, can take it from
# `W` on the side where the two are equal. The constant-field proof (src/compiler/constant_fields.jl)
# rejects a merge of constant and active data. The constant array then got a zero-filled copy on
# every call, although it is only read, or the program was refused with an error.
# `restore_equal_pointers!` takes such a merge from one array again, in the derivative that `autodiff`
# runs where the `Const` arguments share no memory with the others.

const CEPStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

# A lazy matrix over an active vector, which has no fast path in Enzyme's own `copyto!`.
struct CEPGather{X, I} <: AbstractMatrix{Float64}
    x::X
    idx::I
end
Base.size(g::CEPGather) = size(g.idx)
Base.IndexStyle(::Type{<:CEPGather}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(g::CEPGather, i::Int) = g.x[g.idx[i]]

# Inlined: on Julia 1.10 a call that returns the lazy broadcast of three arrays costs Reverse 128
# bytes of its own, whatever the size of the arrays.
@inline cep_lazy(f::F, args...) where {F} = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(f, args...))
cep_sum(w, v, b) = w * b + v * b * b

function cep_loop!(out, W, a)
    for i in eachindex(out, W, a)
        out[i] = W[i] * a[i]
    end
    return nothing
end
# Base's `copyto!` compares the destination with every array of the expression.
cep_broadcast!(out, W, a) = (copyto!(out, cep_lazy(*, W, a)); nothing)
cep_repeated!(out, W, a) = (copyto!(out, cep_lazy(cep_sum, W, W, a)); nothing)
# An overlap check of the program's own, before Base's.
function cep_checked!(out, W, a)
    src = out === W || !Base.mightalias(out, W) ? W : copy(W)
    copyto!(out, cep_lazy(*, src, a))
    return nothing
end
# The program picks one of the two where they are equal, to write to or to read from.
function cep_written!(out, W, a)
    dest = out === W ? W : out
    for i in eachindex(out, W, a)
        dest[i] = W[i] * a[i]
    end
    return nothing
end
function cep_guarded!(out, W, a)
    dest = length(W) > 3 && out === W ? W : out
    for i in eachindex(out, W, a)
        dest[i] = W[i] * a[i]
    end
    return nothing
end
function cep_read!(out, W, a)
    src = out === W ? out : W
    for i in eachindex(out, W, a)
        out[i] = src[i] * a[i]
    end
    return nothing
end

cep_loss(f!::F, x, W, J, g, out) where {F} = cep_unpacked(f!, x, (W, J, g, out))
function cep_unpacked(f!::F, x, arrays::T) where {F, T <: Tuple}
    W, J, g, out = arrays
    for i in eachindex(x, g)
        g[i] = exp(x[i])
    end
    f!(out, W, CEPGather(g, J))
    return sum(abs2, out)
end

function cep_grad!(f!::F, dx, dg, dout, x, W, J, g, out) where {F}
    fill!(dx, 0)
    fill!(dg, 0)
    fill!(dout, 0)
    autodiff(
        Reverse, Const(cep_loss), Active, Const(f!), Duplicated(x, dx), Const(W), Const(J),
        Duplicated(g, dg), Duplicated(out, dout)
    )
    return nothing
end

# Bytes a warm call allocates.
function cep_bytes(args::Vararg{Any, N}) where {N}
    cep_grad!(args...)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(cep_grad!(args...)))
    end
    return best
end

cep_matrix(n) = reshape(cos.(1.0:n), n, 1)
cep_index(n) = reshape(mod1.(1:n, 5), n, 1)
cep_point() = collect(range(0.1, 0.9; length = 5))

function cep_differences(f!, x, W, J)
    h = 1.0e-6
    return map(eachindex(x)) do k
        up, down = copy(x), copy(x)
        up[k] += h
        down[k] -= h
        (cep_loss(f!, up, deepcopy(W), J, zero(x), zeros(size(J))) - cep_loss(f!, down, deepcopy(W), J, zero(x), zeros(size(J)))) / 2h
    end
end

@testset "Const matrix compared with the destination: $f!" for f! in (
        cep_loop!, cep_broadcast!, cep_repeated!, cep_checked!, cep_written!, cep_guarded!, cep_read!,
    )
    for n in (24, 1024)
        x, W, J = cep_point(), cep_matrix(n), cep_index(n)
        g, out = zero(x), zeros(n, 1)
        W0 = copy(W)
        dx, dg, dout = zero(x), zero(g), zero(out)
        @test cep_bytes(f!, dx, dg, dout, x, W, J, g, out) == 0
        @test W == W0
        n == 24 && @test dx ≈ cep_differences(f!, x, W, J) rtol = 1.0e-6
    end
end

# Two constant matrices, each compared with the destination, so that one merge leads to the next.
# Julia 1.10 allocates the tuple of the two itself for the call, as for the element loop.
cep_two!(out, (W, V), a) = (copyto!(out, cep_lazy(cep_sum, W, V, a)); nothing)
function cep_two_loop!(out, (W, V), a)
    for i in eachindex(out, W, V, a)
        out[i] = cep_sum(W[i], V[i], a[i])
    end
    return nothing
end

@testset "Two Const matrices compared with the destination" begin
    for n in (24, 1024)
        x, W, J = cep_point(), (cep_matrix(n), 2 .* cep_matrix(n)), cep_index(n)
        g, out = zero(x), zeros(n, 1)
        dx, dg, dout = zero(x), zero(g), zero(out)
        looped = cep_bytes(cep_two_loop!, dx, dg, dout, x, W, J, g, out)
        @test looped < 8 * 24
        @test cep_bytes(cep_two!, dx, dg, dout, x, W, J, g, out) == looped
        n == 24 && @test dx ≈ cep_differences(cep_two!, x, W, J) rtol = 1.0e-6
    end
end

# A merge of the two arrays where they are not equal is a real one. Written through, it stores
# differentiated values in the constant array: that is refused, not differentiated wrongly.
function cep_picked!(out, W, a)
    dest = a[1] > 9 ? W : out
    for i in eachindex(out, W, a)
        dest[i] = W[i] * a[i]
    end
    return nothing
end
function cep_unequal!(out, W, a)
    dest = out === W ? out : W
    for i in eachindex(out, W, a)
        dest[i] = 2 * a[i]
    end
    copyto!(out, W)
    return nothing
end

@testset "Const matrix used as temporary storage still raises: $f!" for f! in (cep_picked!, cep_unequal!)
    n = 24
    x, W, J = cep_point(), cep_matrix(n), cep_index(n)
    g, out = zero(x), zeros(n, 1)
    @test_throws CEPStorageError cep_grad!(f!, zero(x), zero(g), zero(out), x, W, J, g, out)
end

# Where the two are equal LLVM may also write to `out` through `W`, with no merge to take from one
# array again. Julia 1.12 does, and the program is refused: that must not turn into a wrong gradient.
function cep_where_equal!(out, W, a)
    W === out && (out[1] += 1)
    for i in eachindex(out, W, a)
        out[i] = W[i] * a[i]
    end
    return nothing
end

@testset "Destination written only where it equals the Const matrix" begin
    n = 24
    x, W, J = cep_point(), cep_matrix(n), cep_index(n)
    g, out, dx = zero(x), zeros(n, 1), zero(x)
    outcome = try
        cep_grad!(cep_where_equal!, dx, zero(g), zero(out), x, W, J, g, out)
        isapprox(dx, cep_differences(cep_where_equal!, x, W, J); rtol = 1.0e-6) ? :right : :wrong
    catch err
        err isa CEPStorageError || rethrow()
        :refused
    end
    @test outcome != :wrong
    outcome == :refused && @test_broken outcome == :right
end

# The second loop reads what the first has written.
function cep_twice!(out, W, a)
    dest = out === W ? W : out
    for _ in 1:2, i in eachindex(out, W, a)
        dest[i] = W[i] * a[i]
    end
    return nothing
end

# One array as both the `Const` argument and the destination: the derivative for separate arrays must
# not run, since the one for this call can depend on which of the two an address is taken from. Where
# the program writes through the merge, this call is refused.
@testset "The Const matrix is the destination: $f!" for f! in (
        cep_loop!, cep_broadcast!, cep_repeated!, cep_checked!, cep_written!, cep_guarded!, cep_read!, cep_twice!,
    )
    x, W, J = cep_point(), cep_matrix(24), cep_index(24)
    slope = cep_differences(f!, x, W, J)
    dx, out = zero(x), zero(W)
    cep_grad!(f!, dx, zero(x), zero(out), x, W, J, zero(x), out)
    @test dx ≈ slope rtol = 1.0e-6
    out = copy(W)
    if f! in (cep_written!, cep_guarded!, cep_twice!)
        @test_throws CEPStorageError cep_grad!(f!, dx, zero(x), zero(out), x, out, J, zero(x), out)
    else
        cep_grad!(f!, dx, zero(x), zero(out), x, out, J, zero(x), out)
        @test dx ≈ slope rtol = 1.0e-6
    end
end

# The program picks the differentiated array where it is given the same one twice.
function cep_square_sum(src)
    s = 0.0
    for i in eachindex(src)
        s += src[i]^2
    end
    return s
end
cep_pick(x, W, calls) = cep_square_sum(x === W ? x : W)
function cep_pick_counted(x, W, calls)
    if x === W
        calls[] += 1
        src = x
    else
        src = W
    end
    return cep_square_sum(src)
end
function cep_pick_apart(x, W, calls)
    if x !== W
        calls[] += 1
        src = W
    else
        src = x
    end
    return cep_square_sum(src)
end
cep_pick_copied(x, W, calls) = cep_square_sum(x === W && calls[] == 0 ? x : copy(W))
# Base's `unalias(x, W)` compares the two the same way, and means `W` where they are equal.
cep_pick_or_copy(x, W, calls) = cep_square_sum(x === W ? x : copy(W))
@noinline cep_pick_from((x, W)::Tuple) = cep_square_sum(x === W ? x : copy(W))
cep_pick_tuple(x, W, calls) = cep_pick_from((x, W))
# LLVM would read `W` for `x` where it sees this comparison.
cep_pick_reversed(x, W, calls) = cep_square_sum(W === x ? x : copy(W))
cep_pick_unequal(x, W, calls) = cep_square_sum(W !== x ? copy(W) : x)
const CEP_PICKS = (
    cep_pick, cep_pick_counted, cep_pick_apart, cep_pick_copied, cep_pick_or_copy, cep_pick_tuple,
    cep_pick_reversed, cep_pick_unequal,
)

@testset "One array as Const and Duplicated: $f" for f in CEP_PICKS
    x, W = cep_point(), cep_point() .+ 1
    # Separate arrays first: that derivative must not serve the call with the same array.
    for (other, slope) in ((W, 0), (x, 2), (W, 0))
        dx = zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx), Const(other), Const(Ref(0)))
        @test dx == slope .* x
    end
end

# No derivative but the one `autodiff` checks its arguments for knows that the two are separate.
function cep_split(f::F, x, dx, W) where {F}
    forward, reverse = autodiff_thunk(
        ReverseSplitNoPrimal, Const{F}, Active, Duplicated{typeof(x)}, Const{typeof(W)}, Const{Base.RefValue{Int}}
    )
    args = (Const(f), Duplicated(x, dx), Const(W), Const(Ref(0)))
    tape, _, _ = forward(args...)
    reverse(args..., 1.0, tape)
    return nothing
end
function cep_deferred(f::F, x, dx, W) where {F}
    autodiff_deferred(Reverse, Const(f), Active, Duplicated(x, dx), Const(W), Const(Ref(0)))
    return nothing
end

@testset "One array as Const and Duplicated in $grad!: $f" for grad! in (cep_split, cep_deferred), f in CEP_PICKS
    x = cep_point()
    for (other, slope) in ((x .+ 1, 0), (x, 2))
        dx = zero(x)
        grad!(f, x, dx, other)
        @test dx == slope .* x
    end
end

# The `Const` array is the first argument, and the program copies the other one: there the merge has
# to be taken from the differentiated array, in every derivative.
cep_copy_active(W, x) = cep_square_sum(x === W ? x : copy(x))

@testset "The differentiated array or its copy" begin
    x = cep_point()
    for other in (x .+ 1, x)
        dx = zero(x)
        autodiff(Reverse, Const(cep_copy_active), Active, Const(other), Duplicated(x, dx))
        @test dx == 2 .* x
        dx = zero(x)
        autodiff_deferred(Reverse, Const(cep_copy_active), Active, Const(other), Duplicated(x, dx))
        @test dx == 2 .* x
    end
end

# A global holds the differentiated array, which no check of the arguments sees.
const CEP_HELD = cep_point()
cep_held_copied(x) = cep_square_sum(x === CEP_HELD ? x : copy(CEP_HELD))
cep_held_reversed(x) = cep_square_sum(CEP_HELD === x ? x : copy(CEP_HELD))
cep_held_apart(x) = cep_square_sum(x === CEP_HELD ? x : copy(x))

@testset "Differentiated array that a global holds: $f" for f in (cep_held_copied, cep_held_reversed, cep_held_apart)
    dx = zero(CEP_HELD)
    autodiff(Reverse, Const(f), Active, Duplicated(CEP_HELD, dx))
    @test dx == 2 .* CEP_HELD
    fill!(dx, 0)
    autodiff_deferred(Reverse, Const(f), Active, Duplicated(CEP_HELD, dx))
    @test dx == 2 .* CEP_HELD
    fill!(dx, 0)
    forward, reverse = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Duplicated{typeof(dx)})
    tape, _, _ = forward(Const(f), Duplicated(CEP_HELD, dx))
    reverse(Const(f), Duplicated(CEP_HELD, dx), 1.0, tape)
    @test dx == 2 .* CEP_HELD
    @test only(autodiff(Forward, Const(f), Duplicated(CEP_HELD, one.(dx)))) ≈ sum(2 .* CEP_HELD)
end

@testset "One array as Const and Duplicated in Forward: $f" for f in CEP_PICKS
    x = cep_point()
    for (other, slope) in ((x .+ 1, 0), (x, 2))
        @test only(autodiff(Forward, Const(f), Duplicated(x, one.(x)), Const(other), Const(Ref(0)))) ≈ slope * sum(x)
    end
end

# The destination comes from a global, which can hold the `Const` array. `autodiff` does not compare
# that with the arguments, so what the program writes must stay visible as written to the array.
const CEP_GLOBAL = Ref{Vector{Float64}}()
cep_buffer() = CEP_GLOBAL[]
@noinline cep_buffer_called() = CEP_GLOBAL[]
function cep_global(buffer::F, W, a) where {F}
    out = buffer()
    dest = out === W ? W : out
    for i in eachindex(dest, a)
        dest[i] = 2 * a[i]
    end
    return cep_square_sum(W)
end

@testset "The Const array is also held by a global: $buffer" for buffer in (cep_buffer, cep_buffer_called)
    a, W = cep_point(), ones(5)
    for out in (zeros(5), W)
        CEP_GLOBAL[] = out
        @test_throws CEPStorageError autodiff(Reverse, Const(cep_global), Active, Const(buffer), Const(W), Duplicated(a, zero(a)))
    end
end

# The same with a reshaped array of what the global holds. It has a header of its own, so the program
# can only find the two equal by their memory.
@static if VERSION >= v"1.11"
    cep_buffer_reshaped() = reshape(CEP_GLOBAL[], (5,))
    cep_buffer_vec() = vec(reshape(CEP_GLOBAL[], (5, 1)))
    @noinline cep_buffer_reshaped_called() = reshape(CEP_GLOBAL[], (5,))
    function cep_global_memory(buffer::F, W, a) where {F}
        out, given = buffer().ref.mem, W.ref.mem
        dest = out === given ? given : out
        for i in eachindex(a)
            dest[i] = 2 * a[i]
        end
        return cep_square_sum(W)
    end

    @testset "The memory of the Const array is also held by a global: $buffer" for buffer in
        (cep_buffer, cep_buffer_called, cep_buffer_reshaped, cep_buffer_vec, cep_buffer_reshaped_called)
        a, W = cep_point(), ones(5)
        CEP_GLOBAL[] = W
        @test_throws CEPStorageError autodiff(Reverse, Const(cep_global_memory), Active, Const(buffer), Const(W), Duplicated(a, zero(a)))
    end
end

# A buffer that is the destination or a copy of the constant matrix, written to: never the matrix.
# With a branch, and the loop inlined, Julia 1.10 makes the code of Base's `unalias` of it. That is
# refused, as it was before.
function cep_buffer_sum!(buf, a)
    for i in eachindex(buf, a)
        buf[i] += a[i]
    end
    return sum(abs2, buf)
end
cep_buffer_branch(out, W, a) = cep_buffer_sum!(out === W ? out : copy(W), a)
function cep_buffer_select(out, W, a)
    c = copy(W)
    return cep_buffer_sum!(ifelse(out === W, out, c), a)
end

@testset "A written buffer that is the destination or a copy of the Const array: $f" for f in (cep_buffer_branch, cep_buffer_select)
    a, W, out = cep_point(), cos.(1.0:5), zeros(5)
    da = zero(a)
    outcome = try
        autodiff(Reverse, Const(f), Active, Duplicated(out, zero(out)), Const(W), Duplicated(a, da))
        isapprox(da, 2 .* (W .+ a)) ? :right : :wrong
    catch err
        err isa CEPStorageError || rethrow()
        :refused
    end
    if f == cep_buffer_branch && outcome == :refused
        @test_broken outcome == :right
    else
        @test outcome == :right
    end
    @test W == cos.(1.0:5)
end

# The rewrite itself, on code whose merges are known.
const CEP = Enzyme.Compiler
const LLVM = CEP.LLVM

# The function `f` of `ir` after the rewrite, where the parameters `constant` are `Const` arguments,
# with every type of pointer written as `ptr`. `disjoint`: the derivative is only for calls whose
# `Const` arguments share no memory with the others. Then whether the rewrite relied on that, and
# whether it fitted the code to what the caller holds constant, so that no other can share it.
# `of`: another function to give the code of.
function cep_rewrite(ir::String, constant, disjoint::Bool; of::String = "f")
    return LLVM.Context() do ctx
        LLVM.supports_typed_pointers(ctx) || (ir = replace(ir, r"double\*+" => "ptr"))
        mod = parse(LLVM.Module, ir)
        flag = LLVM.Metadata(LLVM.ConstantInt(Int32(1)))
        disjoint && (LLVM.flags(mod)["enzyme_const_args_disjoint", LLVM.API.LLVMModuleFlagBehaviorWarning] = flag)
        f = mod.functions["f"]
        push!(f.function_attributes, LLVM.StringAttribute(CEP.SHARED_CALLEE_ATTR, "internal"))
        args = Set{LLVM.Value}(f.parameters[i] for i in constant)
        CEP.restore_unaliased_operands!(mod, CEP.ConstantFields(f, args))
        CEP.restore_equal_pointers!(mod, CEP.ConstantFields(f, args))
        LLVM.verify(mod)
        relied = haskey(LLVM.flags(mod), "enzyme_const_origin_relied")
        fitted = !CEP.is_shared_callee(f)
        replace(string(mod.functions[of]), r"double\*+" => "ptr"), relied, fitted
    end
end
cep_rewritten(ir::String, constant::Int) = first(cep_rewrite(ir, constant, true))

@testset "Which side of a merge is taken from the other pointer" begin
    # A load runs only where the comparison has shown the two to be equal: it is repeated there.
    after = cep_rewritten(
        """
        define double* @f(double** %a, double** %b) {
        top:
          %same = icmp eq double** %a, %b
          br i1 %same, label %equal, label %other
        equal:
          %x = load double*, double** %b
          br label %done
        other:
          %y = load double*, double** %a
          br label %done
        done:
          %p = phi double* [ %x, %equal ], [ %y, %other ]
          ret double* %p
        }
        """, 2
    )
    @test !occursin("phi ptr [ %x, %equal ]", after)
    @test count("load ptr, ptr %a", after) == 2

    # A load before the comparison could read other memory by now, or run where the two differ.
    after = cep_rewritten(
        """
        define double* @f(double** %a, double** %b) {
        top:
          %x = load double*, double** %b
          %same = icmp eq double** %a, %b
          br i1 %same, label %done, label %other
        other:
          %y = load double*, double** %a
          br label %done
        done:
          %p = phi double* [ %x, %top ], [ %y, %other ]
          ret double* %p
        }
        """, 2
    )
    @test occursin("phi ptr [ %x, %top ], [ %y, %other ]", after)

    # Two pointers that differ on that side.
    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b) {
        top:
          %same = icmp eq double* %a, %b
          br i1 %same, label %equal, label %other
        equal:
          br label %done
        other:
          br label %done
        done:
          %p = phi double* [ %a, %equal ], [ %b, %other ]
          %q = phi double* [ %b, %other ], [ %a, %equal ]
          %r = select i1 %same, double* %a, double* %b
          %s = icmp eq double* %p, %q
          %t = select i1 %s, double* %r, double* %p
          ret double* %t
        }
        """, 1
    )
    @test occursin("phi ptr [ %b, %equal ], [ %b, %other ]", after)
    @test occursin("phi ptr [ %b, %other ], [ %b, %equal ]", after)
    @test occursin("select i1 %same, ptr %b, ptr %b", after)

    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b, double* %c) {
        top:
          %same = icmp eq double* %a, %b
          br i1 %same, label %equal, label %other
        equal:
          br label %done
        other:
          br label %done
        done:
          %p = phi double* [ %b, %equal ], [ %c, %other ]
          %q = select i1 %same, double* %c, double* %a
          %d = icmp ne double* %p, null
          %r = select i1 %d, double* %p, double* %q
          ret double* %r
        }
        """, 2
    )
    @test occursin("phi ptr [ %b, %equal ], [ %c, %other ]", after)
    @test occursin("select i1 %same, ptr %c, ptr %a", after)
    @test occursin("select i1 %d, ptr %p, ptr %q", after)

    # The same through a negated comparison and one of two conditions.
    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b, i1 %c) {
        top:
          %apart = icmp ne double* %a, %b
          %either = or i1 %apart, %c
          br i1 %either, label %other, label %equal
        equal:
          br label %done
        other:
          br label %done
        done:
          %p = phi double* [ %b, %equal ], [ %a, %other ]
          ret double* %p
        }
        """, 2
    )
    @test occursin("phi ptr [ %a, %equal ], [ %a, %other ]", after)

    # Two phis that merge the same pointers are one pointer: the comparison is of one, and the rest
    # of the merge uses the other.
    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b, double* %c, i1 %d) {
        top:
          br i1 %d, label %left, label %right
        left:
          br label %join
        right:
          br label %join
        join:
          %m = phi double* [ %b, %left ], [ %c, %right ]
          %n = phi double* [ %c, %right ], [ %b, %left ]
          %same = icmp eq double* %a, %m
          br i1 %same, label %equal, label %other
        equal:
          br label %done
        other:
          br label %done
        done:
          %p = phi double* [ %a, %equal ], [ %n, %other ]
          ret double* %p
        }
        """, 1
    )
    @test occursin("phi ptr [ %m, %equal ], [ %n, %other ]", after)

    # A walk over one array that only leads back to itself is not one over the other array.
    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b, i1 %c) {
        top:
          %same = icmp eq double* %a, %b
          br i1 %same, label %equal, label %done
        equal:
          %x = getelementptr double, double* %a, i64 1
          br label %loop
        loop:
          %p = phi double* [ %x, %equal ], [ %y, %loop ]
          %y = getelementptr double, double* %p, i64 1
          br i1 %c, label %loop, label %done
        done:
          ret double* %a
        }
        """, 1
    )
    @test occursin("phi ptr [ %x, %equal ], [ %y, %loop ]", after)
    @test !occursin("getelementptr double, ptr %b", after)

    # An atomic load must not be repeated.
    after = cep_rewritten(
        """
        define double* @f(double** %a, double** %b) {
        top:
          %same = icmp eq double** %a, %b
          br i1 %same, label %equal, label %other
        equal:
          %x = load atomic double*, double** %b unordered, align 8
          br label %done
        other:
          %y = load atomic double*, double** %a unordered, align 8
          br label %done
        done:
          %p = phi double* [ %x, %equal ], [ %y, %other ]
          ret double* %p
        }
        """, 2
    )
    @test occursin("phi ptr [ %x, %equal ], [ %y, %other ]", after)

    # The phi `%w` is computed from `%b` where `%b` equals `%c` (`%two`), but not on every side.
    after = cep_rewritten(
        """
        define double* @f(double* %a, double* %b, double* %c, i1 %d, i1 %e) {
        top:
          %same = icmp eq double* %a, %b
          br i1 %same, label %one, label %split
        split:
          br i1 %d, label %left, label %right
        left:
          br label %join
        right:
          br label %join
        join:
          %w = phi double* [ %c, %left ], [ %c, %right ]
          %also = icmp eq double* %b, %c
          br i1 %also, label %two, label %rest
        rest:
          br i1 %e, label %three, label %four
        one:
          br label %done
        two:
          br label %done
        three:
          br label %done
        four:
          br label %done
        done:
          %p = phi double* [ %a, %one ], [ %w, %two ], [ %w, %three ], [ %b, %four ]
          ret double* %p
        }
        """, 1
    )
    @test occursin("[ %a, %one ]", after)
end

@testset "When a merge is taken from the constant pointer" begin
    ir = """
    define double @f(double* %a, double* %b) {
    top:
      %same = icmp eq double* %a, %b
      br i1 %same, label %equal, label %other
    equal:
      br label %done
    other:
      br label %done
    done:
      %p = phi double* [ %b, %equal ], [ %a, %other ]
      %x = load double, double* %p
      ret double %x
    }
    """
    kept, taken = "phi ptr [ %b, %equal ], [ %a, %other ]", "phi ptr [ %a, %equal ], [ %a, %other ]"
    # Only in a derivative for calls where the constant array is no other argument, which must say so.
    for constant in (1, 2)
        after, relied, fitted = cep_rewrite(ir, constant, false)
        @test occursin(kept, after) && !relied && !fitted
        after, relied, fitted = cep_rewrite(ir, constant, true)
        @test occursin(taken, after) && relied && fitted
    end
    # Neither or both constant: there is nothing to keep apart.
    for constant in ((), (1, 2))
        after, relied, fitted = cep_rewrite(ir, constant, true)
        @test occursin(kept, after) && !relied && !fitted
    end
    # Written through, the merge must not be taken from the constant pointer.
    written = replace(ir, "ret double %x" => "store double 1.0, double* %p\n  ret double %x")
    after, relied, fitted = cep_rewrite(written, 1, true)
    @test occursin(kept, after) && !relied && !fitted
    after, relied, fitted = cep_rewrite(written, 2, true)
    @test occursin(taken, after) && relied && fitted

    # `%q` is written to, so it stays a merge of both. `%p` is only read, and taken from `%v`.
    after, relied, fitted = cep_rewrite(
        """
        define double @f(double* %x, double* %w, double* %v) {
        top:
          %same = icmp eq double* %x, %w
          br i1 %same, label %equal, label %other
        equal:
          br label %join
        other:
          br label %join
        join:
          %q = phi double* [ %x, %equal ], [ %w, %other ]
          %also = icmp eq double* %q, %v
          br i1 %also, label %left, label %right
        left:
          br label %done
        right:
          br label %done
        done:
          %p = phi double* [ %q, %left ], [ %v, %right ]
          store double 1.0, double* %q
          %y = load double, double* %p
          ret double %y
        }
        """, (2, 3), true
    )
    @test occursin("phi ptr [ %x, %equal ], [ %w, %other ]", after)
    @test occursin("phi ptr [ %v, %left ], [ %v, %right ]", after)
    @test relied && fitted
end

@testset "A merge that reads an array as Base's unalias does" begin
    copied = "declare double* @ijl_array_copy(double*)\n"
    # `x === w ? w : copy(w)`, where LLVM has put `%x` in the place of `%w`, or `x === w ? x : copy(w)`.
    ir = copied * """
        define double @f(double* %x, double* %w) {
        top:
          %same = icmp eq double* %x, %w
          br i1 %same, label %done, label %other
        other:
          %c = call double* @ijl_array_copy(double* %w)
          br label %done
        done:
          %p = phi double* [ %x, %top ], [ %c, %other ]
          %y = load double, double* %p
          ret double %y
        }
        """
    kept, taken = "phi ptr [ %x, %top ], [ %c, %other ]", "phi ptr [ %w, %top ], [ %c, %other ]"
    # If `%w` is constant, the derivative of `%x` would be lost where the two are one array.
    after, relied, fitted = cep_rewrite(ir, 2, false)
    @test occursin(kept, after) && !relied && fitted
    after, relied, fitted = cep_rewrite(ir, 2, true)
    @test occursin(taken, after) && relied && fitted
    # If `%x` is, none goes through that side, and one can be lost if it is left.
    for disjoint in (false, true)
        after, relied, _ = cep_rewrite(ir, 1, disjoint)
        @test occursin(taken, after) && !relied
    end

    # A function that one call gives a constant array and another does not, directly or in a slot.
    for (read, given) in (("%w", ("double* %w", "double* %v")), ("%s", ("double** %one", "double** %two")))
        slot = read == "%s"
        ir = copied * """
            define internal double @g(double* %x, $(slot ? "double** %slot" : "double* %w")) {
            top:
              $(slot ? "%s = load double*, double** %slot" : "")
              %same = icmp eq double* %x, $read
              br i1 %same, label %done, label %other
            other:
              %c = call double* @ijl_array_copy(double* $read)
              br label %done
            done:
              %p = phi double* [ %x, %top ], [ %c, %other ]
              %y = load double, double* %p
              ret double %y
            }
            define double @f(double* %x, double* %w, double* %v) {
            top:
              %one = alloca double*
              %two = alloca double*
              store double* %w, double** %one
              store double* %v, double** %two
              %a = call double @g(double* %x, $(given[1]))
              %b = call double @g(double* %x, $(given[2]))
              %y = fadd double %a, %b
              ret double %y
            }
            """
        for (constant, disjoint) in ((2, false), (2, true), ((), false))
            after, relied, _ = cep_rewrite(ir, constant, disjoint; of = "g")
            @test occursin(isempty(constant) || disjoint ? "phi ptr [ $read, %top ]" : "phi ptr [ %x, %top ]", after)
            @test relied == disjoint
        end
    end

    # The program means `%x` in the rest. Behind a second condition:
    ir = copied * """
        define double @f(double* %x, double* %w, i1 %d) {
        top:
          %same = icmp eq double* %x, %w
          %both = select i1 %same, i1 %d, i1 false
          br i1 %both, label %done, label %other
        other:
          %c = call double* @ijl_array_copy(double* %w)
          br label %done
        done:
          %p = phi double* [ %x, %top ], [ %c, %other ]
          %y = load double, double* %p
          ret double %y
        }
        """
    after, relied, _ = cep_rewrite(ir, 2, false)
    @test occursin("phi ptr [ %x, %top ], [ %c, %other ]", after) && !relied
    after, relied, _ = cep_rewrite(ir, 2, true)
    @test occursin("phi ptr [ %w, %top ], [ %c, %other ]", after) && relied

    # Compared with an array that can itself be a copy.
    after, relied, _ = cep_rewrite(
        copied * """
            define double @f(double* %x, double* %w, i1 %d) {
            top:
              br i1 %d, label %join, label %first
            first:
              %b = call double* @ijl_array_copy(double* %w)
              br label %join
            join:
              %m = phi double* [ %w, %top ], [ %b, %first ]
              %same = icmp eq double* %x, %m
              br i1 %same, label %done, label %other
            other:
              %c = call double* @ijl_array_copy(double* %m)
              br label %done
            done:
              %p = phi double* [ %x, %join ], [ %c, %other ]
              %y = load double, double* %p
              ret double %y
            }
            """, 2, false
    )
    @test occursin("phi ptr [ %x, %join ], [ %c, %other ]", after) && !relied

    # Another side can be taken from `%w`, since `%v` is constant too. That does not make it `unalias`.
    after, relied, _ = cep_rewrite(
        copied * """
            define double @f(double* %x, double* %v, double* %w, i1 %d) {
            top:
              %same = icmp eq double* %x, %w
              br i1 %same, label %done, label %next
            next:
              %also = icmp eq double* %v, %w
              %both = and i1 %also, %d
              br i1 %both, label %done, label %other
            other:
              %c = call double* @ijl_array_copy(double* %w)
              br label %done
            done:
              %p = phi double* [ %v, %next ], [ %x, %top ], [ %c, %other ]
              %y = load double, double* %p
              ret double %y
            }
            """, (2, 3), false
    )
    @test occursin("[ %x, %top ], [ %c, %other ]", after) && !relied

    # One side under the comparison alone, one under more than that.
    after, relied, _ = cep_rewrite(
        copied * """
            define double @f(double* %x, double* %w, i1 %d, i1 %e) {
            top:
              %same = icmp eq double* %x, %w
              br i1 %d, label %left, label %right
            left:
              br i1 %same, label %done, label %other
            right:
              %both = and i1 %same, %e
              br i1 %both, label %done, label %other
            other:
              %c = call double* @ijl_array_copy(double* %w)
              br label %done
            done:
              %p = phi double* [ %x, %left ], [ %x, %right ], [ %c, %other ]
              %y = load double, double* %p
              ret double %y
            }
            """, 2, false
    )
    @test occursin("phi ptr [ %x, %left ], [ %x, %right ], [ %c, %other ]", after) && !relied
end

@testset "A merge with a pointer that a call returns" begin
    ir = """
    @g = global double* null
    declare double* @unknown()
    declare double* @ijl_alloc_array_1d()
    declare double* @ijl_reshape_array(double*, double*, double*)
    define double* @visible(double* %p) {
      ret double* %p
    }
    define internal double* @from_global() {
      %p = load double*, double** @g
      ret double* %p
    }
    define internal double* @made() {
      %p = call double* @ijl_alloc_array_1d()
      ret double* %p
    }
    define internal double* @given(double* %p) {
      ret double* %p
    }
    define double @f(double* %x, double* %w) {
    top:
      %z = load double*, double** @g
      %a = call double* CALLEE
      %same = icmp eq double* %a, %w
      br i1 %same, label %equal, label %other
    equal:
      br label %done
    other:
      br label %done
    done:
      %p = phi double* [ %w, %equal ], [ %a, %other ]
      %y = load double, double* %p
      ret double %y
    }
    """
    # A global can hold the constant array, which `autodiff` does not see.
    reshaped(array) = "@ijl_reshape_array(double* null, double* $array, double* null)"
    for callee in ("@from_global()", "@unknown()", "@visible(double* %z)", reshaped("%z"))
        after, relied, _ = cep_rewrite(replace(ir, "CALLEE" => callee), 2, true)
        @test occursin("phi ptr [ %w, %equal ], [ %a, %other ]", after) && !relied
    end
    for callee in ("@made()", "@ijl_alloc_array_1d()", "@given(double* %x)", "@visible(double* %x)", reshaped("%x"))
        after, relied, _ = cep_rewrite(replace(ir, "CALLEE" => callee), 2, true)
        @test occursin("phi ptr [ %a, %equal ], [ %a, %other ]", after) && relied
    end
end
