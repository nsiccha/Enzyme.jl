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
# Julia compiles this once for all types of `x`. Only its callers, here the program itself, say what it gets.
rrw_put!(y::Vector{Float64}, a) = (fill!(y, a); nothing)
rrw_put!(y::Vector{Int}, a) = nothing
rrw_put!(y::Base.RefValue, a) = nothing
rrw_put!(y::String, a) = nothing
rrw_put!(y::Symbol, a) = nothing
@noinline rrw_open(@nospecialize(x), a) = (rrw_put!(x, a); a)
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
# The method throws after the write, and the function goes on.
@noinline rrw_fill_throw!(x, a) = (fill!(x, a); throw(ArgumentError("no")))
@noinline function rrw_throws(x, a)
    try
        rrw_fill_throw!(rrw_hide(x), a)
    catch
    end
    return a
end
@noinline rrw_hidden_throw!(x, a) = (fill!(rrw_hide(x), a); throw(ArgumentError("no")))
@noinline function rrw_throws_inside(x, a)
    try
        rrw_hidden_throw!(x, a)
    catch
    end
    return a
end
# The method only gets an error, which holds the array and the number. The compiler knows neither type.
struct RRWBoth <: Exception
    b::Vector{Float64}
    a::Float64
end
@noinline rrw_put_own!(err) = (fill!(err.b, err.a); nothing)
@noinline function rrw_error(x, a)
    try
        throw(RRWBoth(x, a))
    catch err
        rrw_hide(rrw_put_own!)(rrw_hide(err))
    end
    return a
end
# Nothing says which method this calls when the derivative is compiled.
const RRW_WRITERS = Any[fill!]
@noinline rrw_unknown(x, a) = (RRW_WRITERS[1](x, a); a)
const RRWWrites = Union{
    typeof(rrw_hidden), typeof(rrw_ref), typeof(rrw_elements), typeof(rrw_broadcast), typeof(rrw_unspecialized),
    typeof(rrw_invoke), typeof(rrw_latest), typeof(rrw_field), typeof(rrw_twice), typeof(rrw_together), typeof(rrw_callable),
    typeof(rrw_keywords), typeof(rrw_handed), typeof(rrw_scaled), typeof(rrw_splat), typeof(rrw_unknown), typeof(rrw_open),
    typeof(rrw_throws), typeof(rrw_throws_inside), typeof(rrw_error),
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

# In a tuple or object with `q`, the array gets a shadow, and a rule gets it with that shadow. If the rule and the later
# read both take the array from the same one, no derivative is lost.
@noinline rrw_wraps(f, t) = rrw_after_tuple(f, (t[1], t[2]))
rrw_wrapped(f, q, d) = rrw_wraps(f, (d, q))
@noinline rrw_put_from(f, t) = f(t[1], t[2][2])
@noinline rrw_total_of(t) = rrw_total(t[1], t[2][1])
@noinline rrw_calls(f, t) = (r = rrw_put_from(f, t); r + rrw_total_of(t))
rrw_calls_inside(f, q, d) = rrw_calls(f, (d, q))
@noinline rrw_from_ref(f, h) = (r = f(h[][1], h[][2][2]); r + rrw_total(h[][1], h[][2][1]))
rrw_ref_to_tuple(f, q, d) = rrw_from_ref(f, Ref((d, q)))
# Here the later read takes the array from somewhere else.
rrw_two_calls(f, q, d) = (t = (d, q); r = rrw_put_from(f, t); r + rrw_total_of(t))
rrw_two_tuples(f, q, d) = (r = rrw_put_from(f, (d, q)); r + rrw_total_of((d, q)))
@noinline rrw_from_two(f, t, u) = (r = f(t[1], t[2][2]); r + rrw_total(u[2], u[1][1]))
rrw_two_in_one(f, q, d) = rrw_from_two(f, (d, q), (q, d))
@noinline rrw_helper(f, d, a) = f(d, a)
rrw_through_helper(f, q, d) = (r = rrw_helper(f, d, q[2]); r + rrw_total(d, q[1]))
rrw_tuple_then_sum(f, q, d) = (r = rrw_put_from(f, (d, q)); r + q[1] * sum(d))
# The array comes to the program in a constant tuple or object.
struct RRWFixed
    x::Vector{Float64}
    n::Int
end
mutable struct RRWChanging
    x::Vector{Float64}
    n::Int
end
# A number beside the array in the object: Julia 1.12 passes the pointers of such a tuple in an array of their own.
@noinline rrw_after_struct(f, t) = (r = f(t[1].x, t[2][2]); r + rrw_total(t[1].x, t[2][1]))
rrw_struct(f, q, d) = rrw_after_struct(f, (RRWFixed(d, 1), q))
@noinline rrw_from_structs(f, t, u) = (r = f(t[1].x, t[2][2]); r + rrw_total(u[1].x, u[2][1]))
rrw_two_structs(f, q, d) = rrw_from_structs(f, (RRWFixed(d, 1), q), (RRWFixed(d, 2), q))
@noinline rrw_from_struct_and_tuple(f, t, u) = (r = f(t[1].x, t[2][2]); r + rrw_total(u[1], u[2][1]))
rrw_struct_and_tuple(f, q, d) = rrw_from_struct_and_tuple(f, (RRWFixed(d, 1), q), (d, q))
# LLVM leaves only the pointers of `u`, so that they come right after `t`, which has the array, too.
@noinline rrw_from_tuple_and_struct(f, t, u) = (r = f(t[1], t[2][2]); r + rrw_total(u.x, t[2][1]))
rrw_tuple_and_struct(f, q, d) = rrw_from_tuple_and_struct(f, (d, q), RRWFixed(d, 1))
# The function uses the number in the object, too.
@noinline rrw_after_used_struct(f, t) = (r = f(t[1].x, t[2][2]); r + t[1].n * rrw_total(t[1].x, t[2][1]))
rrw_used_struct(f, q, d) = rrw_after_used_struct(f, (RRWFixed(d, 1), q))
# Nothing else in the tuple or object has a derivative.
@noinline rrw_after_constant(f, t, q) = (r = f(t[1], q[2]); r + rrw_total(t[1], q[1]))
rrw_with_number(f, q, d) = rrw_after_constant(f, (d, 1), q)
rrw_with_array(f, q, d) = rrw_after_constant(f, (d, [1.0]), q)
@noinline rrw_after_constant_ref(f, h, q) = (r = f(h[], q[2]); r + rrw_total(h[], q[1]))
rrw_in_constant_ref(f, q, d) = rrw_after_constant_ref(f, Ref(d), q)
@noinline rrw_after_constant_struct(f, t, q) = (r = f(t.x, q[2]); r + rrw_total(t.x, q[1]))
rrw_in_constant_struct(f, q, d) = rrw_after_constant_struct(f, RRWFixed(d, 1), q)
rrw_hidden_type(f, q, d) = (r = f(rrw_hide(d), q[2]); r + rrw_total(d, q[1]))
rrw_from_constant_tuple(f, q, d) = (r = f(d[1], q[2]); r + rrw_total(d[1], q[1]))
rrw_from_constant_object(f, q, d) = (r = f(d.x, q[2]); r + rrw_total(d.x, q[1]))

# In each round of a loop, the array gets another shadow in the same tuple. The second program reads in one round what
# the round before it wrote.
function rrw_rounds(f, q, d)
    s = 0.0
    for _ in 1:2
        s += rrw_after_tuple(f, (d, q))
    end
    return s
end
@noinline rrw_before_tuple(f, t) = (r = rrw_total(t[1], t[2][1]); r + f(t[1], t[2][2]))
function rrw_later_rounds(f, q, d)
    s = 0.0
    for _ in 1:length(d)
        s += rrw_before_tuple(f, (d, q))
    end
    return s
end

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
            rrw_together, rrw_callable, rrw_keywords, rrw_handed, rrw_scaled, rrw_splat, rrw_throws, rrw_throws_inside, rrw_error,
        )
        # In the tuple, the array has a shadow. Without one, only the error is right. `rrw_any!` is compiled for any
        # type, and the walk of that method finds the write without a lookup.
        expected = how === rrw_tuple && f !== rrw_unspecialized ? [1.5, 5.5, 0.0] : RRWStorageError
        @test rrw_run(how, f)[1] == expected
        # The same values as before are a write, too.
        @test rrw_run(how, f, fill(0.5, 3))[1] == expected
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

@testset "The rule and the later read share a shadow ($how)" for how in (
        rrw_wrapped, rrw_calls_inside, rrw_ref_to_tuple, rrw_struct, rrw_used_struct,
    )
    for f in (rrw_hidden, rrw_elements, rrw_together)
        @test rrw_run(how, f)[1] == [1.5, 5.5, 0.0]
    end
    @test rrw_run(how, rrw_sums)[1] == [60.0, 1.0, 0.0]
end
@testset "The later read takes the array from somewhere else ($how)" for how in (
        rrw_two_calls, rrw_two_tuples, rrw_two_in_one, rrw_through_helper, rrw_tuple_then_sum, rrw_two_structs,
        rrw_struct_and_tuple, rrw_tuple_and_struct,
    )
    for f in (rrw_hidden, rrw_elements, rrw_together)
        @test rrw_run(how, f)[1] === RRWStorageError
    end
    @test rrw_run(how, rrw_sums)[1] == [60.0, 1.0, 0.0]
end
@testset "The rule and the later read get the array without a shadow ($how)" for how in (
        rrw_with_number, rrw_in_constant_ref, rrw_in_constant_struct,
    )
    for f in (rrw_hidden, rrw_elements, rrw_together)
        @test rrw_run(how, f)[1] === RRWStorageError
    end
    @test rrw_run(how, rrw_sums)[1] == [60.0, 1.0, 0.0]
end
# On Julia 1.12, Enzyme does not know that the other array is constant. So the first one has a shadow in the tuple.
@testset "The array beside another one without a derivative" begin
    for f in (rrw_hidden, rrw_elements, rrw_together)
        result, got = rrw_run(rrw_with_array, f)
        @test result == (Duplicated{Vector{Float64}} in got ? [1.5, 5.5, 0.0] : RRWStorageError)
    end
    @test rrw_run(rrw_with_array, rrw_sums)[1] == [60.0, 1.0, 0.0]
end
@testset "The function of the rule is compiled for any type" begin
    @test rrw_run(rrw_hidden_type, rrw_open)[1] === RRWStorageError
end
@testset "The array in a constant $(nameof(typeof(make([0.0]))))" for (how, make) in (
        (rrw_from_constant_tuple, d -> (d, 1)), (rrw_from_constant_object, d -> RRWFixed(d, 1)),
        (rrw_from_constant_object, d -> RRWChanging(d, 1)),
    )
    for f in (rrw_hidden, rrw_elements, rrw_together, rrw_splat)
        @test rrw_run(how, f, make([10.0, 20.0, 30.0]))[1] === RRWStorageError
    end
    @test rrw_run(how, rrw_sums, make([10.0, 20.0, 30.0]))[1] == [60.0, 1.0, 0.0]
end
@testset "A tuple in each round of a loop" begin
    for f in (rrw_hidden, rrw_elements, rrw_together)
        @test rrw_run(rrw_rounds, f)[1] === RRWStorageError
        @test rrw_run(rrw_later_rounds, f)[1] === RRWStorageError
    end
    @test rrw_run(rrw_rounds, rrw_sums)[1] == [120.0, 2.0, 0.0]
    @test rrw_run(rrw_later_rounds, rrw_sums)[1] == [180.0, 3.0, 0.0]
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
