using Enzyme, Test
using Enzyme: EnzymeRules

# The function of a custom rule can write into a `Const` array through a call that Julia only resolves when it runs.
# The rule got the array as `Const` then, and the derivative of what was written was lost without an error.

const RRWStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

@noinline rrw_hide(x) = Base.inferencebarrier(x)
struct RRWHeld
    b::Vector{Float64}
end
struct RRWFill
    a::Float64
end
(f::RRWFill)(y) = fill!(y, f.a)

# These leave `a` in each element of `x`.
@noinline rrw_hidden(x, a) = (fill!(rrw_hide(x), a); a)
@noinline rrw_ref(x, a) = (r = Ref{Any}(x); fill!(r[], a); a)
@noinline function rrw_elements(x, a)
    y = rrw_hide(x)
    for i in 1:3
        y[i] = a
    end
    return a
end
@noinline rrw_broadcast(x, a) = (y = rrw_hide(x); y .= a; a)
@noinline rrw_any!(@nospecialize(y), a) = (fill!(y::Vector{Float64}, a); nothing)
@noinline rrw_unspecialized(x, a) = (rrw_any!(rrw_hide(x), a); a)
rrw_chosen!(y, a) = nothing
rrw_chosen!(y::AbstractVector, a) = (fill!(y, a); nothing)
@noinline rrw_invoke(x, a) = (invoke(rrw_chosen!, Tuple{AbstractVector, Any}, rrw_hide(x), a); a)
@noinline rrw_latest(x, a) = (Base.invokelatest(fill!, x, a); a)
@noinline rrw_field(x, a) = (o = rrw_hide(RRWHeld(x)); fill!(o.b, a); a)
# The first method has such a call, too.
@noinline rrw_inner!(y, a) = (fill!(rrw_hide(y), a); nothing)
@noinline rrw_twice(x, a) = (rrw_inner!(rrw_hide(x), a); a)
rrw_unpack!(t) = fill!(t[1], t[2])
@noinline rrw_together(x, a) = (rrw_unpack!(rrw_hide((x, a))); a)
@noinline rrw_callable(x, a) = (rrw_hide(RRWFill(a))(x); a)
rrw_keyword!(y; a) = fill!(y, a)
@noinline rrw_keywords(x, a) = (rrw_keyword!(rrw_hide(x); a); a)
# The array comes back from a method that only hands it on.
@noinline rrw_handed(x, a) = (fill!(vec(rrw_hide(x))::Vector{Float64}, a); a)
@noinline rrw_scaled(x, a) = (copyto!(rrw_hide(x), [a, a, a]); a)
@noinline rrw_splat(x, a) = (fill!(rrw_hide((x, a))...); a)
# Nothing says which method this calls when the derivative is compiled.
const RRW_WRITERS = Any[fill!]
@noinline rrw_unknown(x, a) = (RRW_WRITERS[1](x, a); a)
const RRWWrites = Union{
    typeof(rrw_hidden), typeof(rrw_ref), typeof(rrw_elements), typeof(rrw_broadcast), typeof(rrw_unspecialized),
    typeof(rrw_invoke), typeof(rrw_latest), typeof(rrw_field), typeof(rrw_twice), typeof(rrw_together), typeof(rrw_callable),
    typeof(rrw_keywords), typeof(rrw_handed), typeof(rrw_scaled), typeof(rrw_splat), typeof(rrw_unknown),
}

# These write nothing with a derivative, so the program keeps working.
@noinline rrw_sums(x, a) = (sum(rrw_hide(x))::Float64 > 1.0e9 ? 2a : a)
@noinline rrw_larger(y, a) = sum(y) > a
@noinline rrw_compares(x, a) = (rrw_larger(rrw_hide(x), 1.0e9 + a)::Bool ? 2a : a)
@noinline rrw_warns(x, a) = (x[1] > 0 && @warn("large", x, a); a)
@noinline rrw_warns_hidden(x, a) = (@warn "large" values = rrw_hide(x) a; a)
@noinline rrw_shows(x, a) = (show(devnull, rrw_hide(x)); println(devnull, rrw_hide(x), a); a)
@noinline rrw_copies(x, a) = (y = copy(rrw_hide(x)); fill!(y, a); a)
@noinline rrw_same_values(x, a) = (y = rrw_hide(x); y[1] = 10.0; a)
const RRW_CALLBACKS = Any[rrw_larger]
@noinline rrw_callback(x, a) = (RRW_CALLBACKS[1](x, 1.0e9 + a)::Bool ? 2a : a)
const RRWReads = Union{
    typeof(rrw_sums), typeof(rrw_compares), typeof(rrw_warns), typeof(rrw_warns_hidden), typeof(rrw_shows), typeof(rrw_copies),
    typeof(rrw_same_values), typeof(rrw_callback),
}

@noinline rrw_total(x, a) = a * sum(x)

const RRW_SEEN = Type[]
function EnzymeRules.augmented_primal(
        config, f::Const{<:Union{RRWWrites, RRWReads, typeof(rrw_total)}}, ::Type{<:Active}, x::Annotation, a::Active,
    )
    push!(RRW_SEEN, typeof(x))
    s = sum(x.val)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, s)
end
function EnzymeRules.reverse(config, ::Const{typeof(rrw_total)}, dret::Active, s, x::Annotation, a::Active)
    x isa Duplicated && (x.dval .+= dret.val * a.val)
    return (nothing, dret.val * s)
end
function EnzymeRules.reverse(config, ::Const{<:RRWWrites}, dret::Active, s, x::Annotation, a::Active)
    da = dret.val
    if x isa Duplicated
        da += sum(x.dval)
        fill!(x.dval, 0.0)
    end
    return (nothing, da)
end
EnzymeRules.reverse(config, ::Const{<:RRWReads}, dret::Active, s, x::Annotation, a::Active) = (nothing, dret.val)

# How the array gets to the rule. Each gives `a + q[1] * sum(d)` with `a = q[2]`.
@noinline rrw_after_tuple(f, t) = (r = f(t[1], t[2][2]); r + rrw_total(t[1], t[2][1]))
rrw_tuple(f, q, d) = rrw_after_tuple(f, (d, q))
rrw_direct(f, q, d) = (r = f(d, q[2]); r + rrw_total(d, q[1]))
rrw_read_directly(f, q, d) = (r = f(d, q[2]); r + q[1] * sum(d))
# The rule gets the array from the tuple, and the program then reads it under its own name.
@noinline rrw_in_tuple(f, t, a) = f(t[1], a)
rrw_beside(f, q, d) = (r = rrw_in_tuple(f, (d, q), q[2]); r + rrw_total(d, q[1]))

# The gradient, or the type of the error, and what the rules got.
function rrw_run(how, f, d = [10.0, 20.0, 30.0])
    empty!(RRW_SEEN)
    dq = zeros(3)
    result = try
        autodiff(Reverse, Const(how), Active, Const(f), Duplicated([1.5, 0.5, -1.0], dq), Const(d))
        dq
    catch err
        err isa RRWStorageError || rethrow()
        RRWStorageError
    end
    return result, copy(RRW_SEEN)
end

const RRW_WAYS = (rrw_direct, rrw_read_directly, rrw_beside, rrw_tuple)
@testset "A rule whose function writes through a call resolved at run time ($how)" for how in RRW_WAYS
    @testset "$f" for f in (
            rrw_hidden, rrw_ref, rrw_elements, rrw_broadcast, rrw_unspecialized, rrw_invoke, rrw_latest, rrw_field, rrw_twice,
            rrw_together, rrw_callable, rrw_keywords, rrw_handed, rrw_scaled, rrw_splat,
        )
        result, _ = rrw_run(how, f)
        # The right gradient, or an error that says what to change.
        @test result === RRWStorageError || result == [1.5, 5.5, 0.0]
        # Without a place for a shadow, only the error is right.
        how === rrw_tuple || @test result === RRWStorageError
        # The same values as before are a write, too.
        @test rrw_run(how, f, fill(0.5, 3))[1] in (RRWStorageError, [1.5, 5.5, 0.0])
    end
    @testset "$f" for f in (
            rrw_sums, rrw_compares, rrw_warns, rrw_warns_hidden, rrw_shows, rrw_copies, rrw_same_values, rrw_callback,
        )
        result, _ = Base.CoreLogging.with_logger(() -> rrw_run(how, f), Base.CoreLogging.NullLogger())
        @test result == [60.0, 1.0, 0.0]
    end
    if how !== rrw_tuple
        # Such a write is not seen.
        @test rrw_run(how, rrw_unknown)[1] === RRWStorageError broken = true
    end
end

# With a shadow of its own, the array may be written.
@testset "Duplicated ($f)" for f in (rrw_hidden, rrw_elements, rrw_together)
    dq, dd = zeros(3), zeros(3)
    autodiff(Reverse, Const(rrw_direct), Active, Const(f), Duplicated([1.5, 0.5, -1.0], dq), Duplicated([10.0, 20.0, 30.0], dd))
    @test dq == [1.5, 5.5, 0.0]
end

# A mutable object, whose field is set by a call that does not know its type.
@noinline rrw_set_field(r, a) = (rrw_hide(r)[] = a; a)
function EnzymeRules.augmented_primal(config, f::Const{typeof(rrw_set_field)}, ::Type{<:Active}, r::Annotation, a::Active)
    y = f.val(r.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rrw_set_field)}, dret::Active, tape, r::Annotation, a::Active) = (nothing, dret.val)
rrw_field_program(q, r) = (y = rrw_set_field(r, q[2]); y + q[1] * r[])
@testset "A field of a mutable object" begin
    @test_throws RRWStorageError autodiff(
        Reverse, Const(rrw_field_program), Active, Duplicated([1.5, 0.5], zeros(2)), Const(Ref(10.0)),
    )
end

# The rule and the differentiated program call the same helper, which has a derivative of its own in the program.
@noinline rrw_shared!(y, a) = (fill!(rrw_hide(y), a); a)
@noinline rrw_uses_shared(x, a) = rrw_shared!(x, a)
function EnzymeRules.augmented_primal(config, f::Const{typeof(rrw_uses_shared)}, ::Type{<:Active}, x::Annotation, a::Active)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rrw_uses_shared)}, dret::Active, tape, x::Annotation, a::Active) = (nothing, dret.val)
function rrw_both(q, d)
    own = zeros(3)
    s = rrw_shared!(own, q[1] * q[3]) + sum(own)
    return s + rrw_uses_shared(d, q[2])
end
rrw_both_read(q, d) = rrw_both(q, d) + q[1] * sum(d)
@testset "A helper that the rule shares with the program" begin
    q, dq = [1.5, 0.5, -1.0], zeros(3)
    # Nothing reads what the rule leaves in `d`.
    autodiff(Reverse, Const(rrw_both), Active, Duplicated(q, dq), Const([10.0, 20.0, 30.0]))
    @test dq == [-4.0, 1.0, 6.0]
    @test_throws RRWStorageError autodiff(Reverse, Const(rrw_both_read), Active, Duplicated(q, zero(q)), Const([10.0, 20.0, 30.0]))
end

# The method that the call reaches is replaced after the first derivative.
rrw_later!(y, a) = nothing
@noinline rrw_redefined(x, a) = (rrw_later!(rrw_hide(x), a); a)
function EnzymeRules.augmented_primal(config, f::Const{typeof(rrw_redefined)}, ::Type{<:Active}, x::Annotation, a::Active)
    y = f.val(x.val, a.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, nothing, nothing)
end
EnzymeRules.reverse(config, ::Const{typeof(rrw_redefined)}, dret::Active, tape, x::Annotation, a::Active) = (nothing, dret.val)
rrw_redefined_program(q, d) = (r = rrw_redefined(d, q[2]); r + q[1] * sum(d))
rrw_gradient(q, d) = (dq = zero(q); autodiff(Reverse, Const(rrw_redefined_program), Active, Duplicated(q, dq), Const(d)); dq)
@testset "A method that is defined later" begin
    @test rrw_gradient([1.5, 0.5, -1.0], [10.0, 20.0, 30.0]) == [60.0, 1.0, 0.0]
    @eval rrw_later!(y::Vector{Float64}, a) = (fill!(y, a); nothing)
    @test_throws RRWStorageError Base.invokelatest(rrw_gradient, [1.5, 0.5, -1.0], [10.0, 20.0, 30.0])
end
