using Enzyme, Test
using Enzyme: EnzymeRules

# A list or a `Dict` that can hold any objects, such as `Any[a]`, holds a `Const` array. A function writes numbers that depend on
# the active input into the array through the list, and then reads the array itself. The derivative of these numbers
# was lost without an error. So it was if a function with a custom rule returned the array next to another one.

const ListWriteError = Enzyme.Compiler.EnzymeRuntimeActivityError

# Functions with a custom rule that return the array in a list, or next to another array.
cil_any(a) = isempty(a) ? Any[zero(a)] : Any[a]
cil_pair(a) = isempty(a) ? [zero(a), zero(a)] : [zeros(2), a]
cil_first(a) = isempty(a) ? [zero(a), zero(a)] : [a, zeros(2)]
cil_pair_any(a) = isempty(a) ? Any[zero(a), zero(a)] : Any[zeros(2), a]
cil_tuple(a) = isempty(a) ? (zero(a), zero(a)) : (zeros(2), a)
const CilHand = Union{typeof(cil_any), typeof(cil_pair), typeof(cil_first), typeof(cil_pair_any), typeof(cil_tuple)}
cil_shadow(f, a::Const) = f.val(zero(a.val))
cil_shadow(f, a) = f.val(a.dval)
function EnzymeRules.forward(config::EnzymeRules.FwdConfigWidth{1}, f::Const{<:CilHand}, ::Type, a::Annotation)
    primal = f.val(a.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? primal : nothing
    return EnzymeRules.needs_primal(config) ? Duplicated(primal, cil_shadow(f, a)) : cil_shadow(f, a)
end
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, f::Const{<:CilHand}, ::Type, a::Annotation)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? f.val(a.val) : nothing,
        EnzymeRules.needs_shadow(config) ? cil_shadow(f, a) : nothing, nothing,
    )
end
EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{<:CilHand}, ::Type, ::Nothing, ::Annotation) = (nothing,)

@inline cil_vector(h, i) = h[i]::Vector{Float64}
@inline cil_list(h, i) = h[i]::Vector{Any}
@inline cil_converted(h, i)::Vector{Float64} = h[i]
@noinline cil_pick(h, i) = h[i]::Vector{Float64}
@noinline cil_put!(h, i, v) = (h[i] = v; nothing)
@noinline cil_put_first!(h, v) = (h[1] = v; nothing)
@noinline cil_push!(h, v) = (push!(h, v); nothing)
@noinline cil_put_field!(h, i, v) = (h.list[i] = v; nothing)
@noinline cil_put_inner!(h, v) = ((h[1]::Vector{Any})[1] = v; nothing)
@noinline cil_swap!(h) = (t = h[1]; h[1] = h[2]; h[2] = t; nothing)
struct CilShelf
    list::Vector{Any}
end
mutable struct CilBox
    list::Vector{Any}
    n::Int
end

# These write into the array through the list and then read the array.
cil_lost_own(a, x) = (h = Any[a]; cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_second(a, x) = (h = Any[zeros(2), a]; cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_index(a, x) = (h = Any[zeros(2), a]; cil_vector(h, x[1] > 0 ? 2 : 1)[1] = 2 * x[1]; a[1] * x[2])
function cil_lost_loop(a, x)
    h = Any[a, a]
    for v in h
        (v::Vector{Float64})[1] = 2 * x[1]
    end
    return a[1] * x[2]
end
cil_lost_inner(a, x) = (h = Any[Any[a]]; cil_vector(cil_list(h, 1), 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_deep(a, x) = (h = Any[Any[Any[a]]]; cil_vector(cil_list(cil_list(h, 1), 1), 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_push(a, x) = (h = Any[]; push!(h, a); cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_push_more(a, x) = (h = Any[zeros(2)]; push!(h, a); cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_push_inner(a, x) = (h = Any[]; push!(h, Any[a]); cil_vector(cil_list(h, 1), 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_set(a, x) = (h = Vector{Any}(undef, 2); h[2] = a; cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_abstract(a, x) = (h = AbstractVector[a, 1:2]; cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_converted(a, x) = (h = Any[zeros(2), a]; cil_converted(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_picked(a, x) = (h = Any[zeros(2), a]; cil_pick(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_any(a, x) = (h = cil_any(a); cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_pair(a, x) = (h = cil_pair(a); h[2][1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_first(a, x) = (h = cil_first(a); h[1][1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_pair_any(a, x) = (h = cil_pair_any(a); cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_tuple(a, x) = (h = cil_tuple(a); h[2][1] = 2 * x[1]; a[1] * x[2])
cil_lost_rule_index(a, x) = (h = cil_pair(a); h[x[1] > 0 ? 2 : 1][1] = 2 * x[1]; a[1] * x[2])

# In these, the list is copied, or another array has the same elements.
cil_lost_copy(a, x) = (h = Any[zeros(2), a]; k = copy(h); cil_vector(k, 2)[1] = 2 * x[1]; a[1] * x[2])
function cil_lost_copyto(a, x)
    h = Any[zeros(2), a]
    k = Vector{Any}(undef, 2)
    copyto!(k, h)
    cil_vector(k, 2)[1] = 2 * x[1]
    return a[1] * x[2]
end
cil_lost_append(a, x) = (h = Any[zeros(2)]; append!(h, Any[a]); cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_vcat(a, x) = (h = Any[a]; k = vcat(h, Any[1.0]); cil_vector(k, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_pop(a, x) = (h = Any[zeros(2), a]; (pop!(h)::Vector{Float64})[1] = 2 * x[1]; a[1] * x[2])
function cil_lost_reshape(a, x)
    h = Any[zeros(2), zeros(2)]
    k = reshape(h, 1, 2)
    h[2] = a
    (k[1, 2]::Vector{Float64})[1] = 2 * x[1]
    return a[1] * x[2]
end
function cil_lost_reshape_back(a, x)
    h = Any[zeros(2), zeros(2)]
    k = reshape(h, 1, 2)
    k[1, 2] = a
    cil_vector(h, 2)[1] = 2 * x[1]
    return a[1] * x[2]
end
cil_lost_view(a, x) = (h = Any[zeros(2), zeros(2)]; v = view(h, 2:2); v[1] = a; cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_swap(a, x) = (h = Any[zeros(2), a]; t = h[1]; h[1] = h[2]; h[2] = t; cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_put(a, x) = (h = Any[zeros(2), zeros(2)]; cil_put!(h, 2, a); cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
cil_lost_dict(a, x) = (h = Dict{Symbol, Any}(:a => a); (h[:a]::Vector{Float64})[1] = 2 * x[1]; a[1] * x[2])
function cil_lost_dict_get(a, x)
    h = Dict{Symbol, Any}()
    h[:a] = a
    (get(h, :a, nothing)::Vector{Float64})[1] = 2 * x[1]
    return a[1] * x[2]
end
function cil_lost_dict_list(a, x)
    h = Dict{Symbol, Any}(:a => Any[a])
    cil_vector(h[:a]::Vector{Any}, 1)[1] = 2 * x[1]
    return a[1] * x[2]
end
cil_lost_iddict(a, x) = (h = IdDict{Any, Any}(); h[:a] = a; (h[:a]::Vector{Float64})[1] = 2 * x[1]; a[1] * x[2])
cil_lost_dict_arrays(a, x) = (h = Dict{Symbol, Vector{Float64}}(:a => a); h[:a][1] = 2 * x[1]; a[1] * x[2])

# In these, a function that is not inlined puts the array into the list.
cil_put_direct(a, x) = (h = Any[zeros(2), zeros(2)]; cil_put_first!(h, a); cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
cil_put_pushed(a, x) = (h = Any[zeros(2)]; cil_push!(h, a); cil_vector(h, 2)[1] = 2 * x[1]; a[1] * x[2])
function cil_put_shelf(a, x)
    h = Any[zeros(2), zeros(2)]
    cil_put_field!(CilShelf(h), 2, a)
    cil_vector(h, 2)[1] = 2 * x[1]
    return a[1] * x[2]
end
function cil_put_box(a, x)
    h = Any[zeros(2), zeros(2)]
    cil_put_field!(CilBox(h, 1), 2, a)
    cil_vector(h, 2)[1] = 2 * x[1]
    return a[1] * x[2]
end
function cil_put_inner(a, x)
    k = Any[zeros(2)]
    cil_put_inner!(Any[k], a)
    cil_vector(k, 1)[1] = 2 * x[1]
    return a[1] * x[2]
end
function cil_put_view(a, x)
    h = Any[zeros(2), zeros(2)]
    cil_put_first!(view(h, 2:2), a)
    cil_vector(h, 2)[1] = 2 * x[1]
    return a[1] * x[2]
end
cil_put_swapped(a, x) = (h = Any[zeros(2), a]; cil_swap!(h); cil_vector(h, 1)[1] = 2 * x[1]; a[1] * x[2])
function cil_put_same(a, x)
    h = Any[zeros(2), zeros(2)]
    cil_put_first!(h, a)
    cil_vector(h, 1)[1] = 2 * x[1]
    return cil_vector(h, 1)[1] * x[2]
end

# These lose nothing: they write into another array of the list, or only read.
cil_other(a, x) = (h = Any[zeros(2), a]; cil_vector(h, 1)[1] = 2 * x[1]; cil_vector(h, 1)[1] * x[2] + a[1] * x[1])
function cil_other_read(a, x)
    h = Any[zeros(2), a]
    cil_vector(h, 1)[1] = 2 * x[1]
    return cil_vector(h, 1)[1] * x[2] + cil_vector(h, 2)[1] * x[1]
end
function cil_other_inner(a, x)
    h = Any[Any[zeros(2), a]]
    v = cil_vector(cil_list(h, 1), 1)
    v[1] = 2 * x[1]
    return v[1] * x[2] + a[1] * x[1]
end
function cil_other_deep(a, x)
    h = Any[Any[Any[zeros(2), a]]]
    v = cil_vector(cil_list(cil_list(h, 1), 1), 1)
    v[1] = 2 * x[1]
    return v[1] * x[2] + a[1] * x[1]
end
function cil_other_copy(a, x)
    h = Any[zeros(2), a]
    k = copy(h)
    cil_vector(k, 1)[1] = 2 * x[1]
    return cil_vector(k, 1)[1] * x[2] + a[1] * x[1]
end
cil_pushed_unread(a, x) = (h = Any[]; push!(h, a); a[1] * x[1] + a[2] * x[2])
cil_dict_unwritten(a, x) = (h = Dict{Symbol, Any}(:a => a); (h[:a]::Vector{Float64})[1] * x[1] + a[2] * x[2])
function cil_same_iddict(a, x)
    h = IdDict{Any, Any}(:a => a)
    (h[:a]::Vector{Float64})[1] = 2 * x[1]
    return (h[:a]::Vector{Float64})[1] * x[2]
end
function cil_same_dict(a, x)
    h = Dict{Symbol, Any}(:a => a)
    (h[:a]::Vector{Float64})[1] = 2 * x[1]
    return (h[:a]::Vector{Float64})[1] * x[2]
end
cil_rule_read(a, x) = (h = cil_any(a); cil_vector(h, 1)[2] * x[1] + a[1] * x[2])
cil_rule_later(a, x) = (h = cil_any(a); s = a[1] * x[2]; cil_vector(h, 1)[1] = 3.0; s + a[1] * x[1])
cil_rule_other(a, x) = (h = cil_pair(a); h[1][1] = 2 * x[1]; h[1][1] * x[2] + a[1] * x[1])
cil_rule_other_second(a, x) = (h = cil_first(a); h[2][1] = 2 * x[1]; h[2][1] * x[2] + a[1] * x[1])
cil_rule_pair_read(a, x) = (h = cil_pair(a); h[2][1] * x[1] + a[2] * x[2])

# In these, the write and the read both go through the list, or through the result of the rule.
cil_same(a, x) = (h = Any[a]; cil_vector(h, 1)[1] = 2 * x[1]; cil_vector(h, 1)[1] * x[2])
cil_same_rule_any(a, x) = (h = cil_any(a); cil_vector(h, 1)[1] = 2 * x[1]; cil_vector(h, 1)[1] * x[2])
cil_same_rule_pair(a, x) = (h = cil_pair(a); h[2][1] = 2 * x[1]; h[2][1] * x[2])

# These are correct, but may raise. In the first, a function that is not inlined picks the element, and does not know which
# one it is. In the others, the place of the array in the list is not known, or it had another place before.
function cil_other_picked(a, x)
    h = Any[zeros(2), a]
    cil_pick(h, 1)[1] = 2 * x[1]
    return cil_pick(h, 1)[1] * x[2] + a[1] * x[1]
end
function cil_other_append(a, x)
    h = Any[zeros(2)]
    append!(h, Any[a])
    cil_vector(h, 1)[1] = 2 * x[1]
    return cil_vector(h, 1)[1] * x[2] + a[1] * x[1]
end
function cil_other_set(a, x)
    h = Any[a, a]
    h[1] = zeros(2)
    cil_vector(h, 1)[1] = 2 * x[1]
    return cil_vector(h, 1)[1] * x[2] + a[1] * x[1]
end
function cil_other_dict(a, x)
    h = Dict{Symbol, Any}(:a => a, :b => zeros(2))
    v = h[:b]::Vector{Float64}
    v[1] = 2 * x[1]
    return v[1] * x[2] + a[1] * x[1]
end

function cil_reverse(f, how, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, how, Duplicated(copy(x), dx))
    return dx
end
cil_forward(f, how, x) = only(autodiff(Forward, Const(f), how, Duplicated(copy(x), [1.0, 0.0])))
cil_array() = [5.0, 7.0]

# The derivative that `how` gives, or `nothing` if it raises.
function cil_derivative(how, f, x)
    return try
        how(f, Const(cil_array()), x)
    catch e
        e isa ListWriteError || rethrow()
        nothing
    end
end

@testset "A write through a list into a Const array: $f" for f in (
        cil_lost_own, cil_lost_second, cil_lost_index, cil_lost_loop, cil_lost_inner, cil_lost_deep, cil_lost_push,
        cil_lost_push_more, cil_lost_push_inner, cil_lost_set, cil_lost_abstract, cil_lost_converted, cil_lost_picked,
        cil_lost_rule_any, cil_lost_rule_pair, cil_lost_rule_first, cil_lost_rule_pair_any, cil_lost_rule_tuple,
        cil_lost_rule_index,
    )
    x = [0.5, 1.5]
    @test_throws ListWriteError cil_reverse(f, Const(cil_array()), x)
    # Forward may have the right derivative on Julia 1.10.
    forward = cil_derivative(cil_forward, f, x)
    @test forward === nothing || VERSION < v"1.11-" && forward ≈ 2 * x[2]
    @test cil_reverse(f, Duplicated(cil_array(), zeros(2)), x) ≈ [2 * x[2], 2 * x[1]]
end

@testset "A list with a Const array that loses nothing: $f" for (f, want) in (
        (cil_other, [3.0 + 5.0, 1.0]), (cil_other_read, [3.0 + 5.0, 1.0]), (cil_other_inner, [3.0 + 5.0, 1.0]),
        (cil_other_deep, [3.0 + 5.0, 1.0]), (cil_other_copy, [3.0 + 5.0, 1.0]), (cil_pushed_unread, [5.0, 7.0]),
        (cil_dict_unwritten, [5.0, 7.0]), (cil_rule_read, [7.0, 5.0]), (cil_rule_later, [3.0, 5.0]),
        (cil_rule_other, [3.0 + 5.0, 1.0]), (cil_rule_pair_read, [5.0, 7.0]), (cil_rule_other_second, [3.0 + 5.0, 1.0]),
        (cil_same, [3.0, 1.0]), (cil_same_dict, [3.0, 1.0]), (cil_same_rule_any, [3.0, 1.0]), (cil_same_rule_pair, [3.0, 1.0]),
    )
    x = [0.5, 1.5]
    @test cil_reverse(f, Const(cil_array()), x) ≈ want
    @test cil_forward(f, Const(cil_array()), x) ≈ want[1]
end

@testset "A write into a Const array through a list that changes or is copied: $f" for f in (
        cil_lost_copy, cil_lost_copyto, cil_lost_append, cil_lost_vcat, cil_lost_pop, cil_lost_reshape, cil_lost_reshape_back,
        cil_lost_view, cil_lost_swap, cil_lost_put, cil_lost_dict, cil_lost_dict_get, cil_lost_dict_list,
        cil_lost_dict_arrays,
    )
    x = [0.5, 1.5]
    @test_throws ListWriteError cil_reverse(f, Const(cil_array()), x)
    forward = cil_derivative(cil_forward, f, x)
    @test forward === nothing || VERSION < v"1.11-" && forward ≈ 2 * x[2]
    # Reverse cannot take an array out of a list with `pop!` yet: it raises an `UndefRefError`.
    @test cil_reverse(f, Duplicated(cil_array(), zeros(2)), x) ≈ [2 * x[2], 2 * x[1]] broken = f === cil_lost_pop
end

@testset "A function puts a Const array into a list: $f" for f in (
        cil_put_direct, cil_put_pushed, cil_put_shelf, cil_put_box, cil_put_inner, cil_put_view, cil_put_swapped,
    )
    x = [0.5, 1.5]
    @test_throws ListWriteError cil_reverse(f, Const(cil_array()), x)
    @test_throws ListWriteError cil_forward(f, Const(cil_array()), x)
    @test cil_reverse(f, Duplicated(cil_array(), zeros(2)), x) ≈ [2 * x[2], 2 * x[1]]
end

@testset "A function puts a Const array into a list that is read again" begin
    x = [0.5, 1.5]
    @test cil_reverse(cil_put_same, Const(cil_array()), x) ≈ [3.0, 1.0]
    @test cil_forward(cil_put_same, Const(cil_array()), x) ≈ 3.0
end

@testset "Another element of a list: $f" for f in (cil_other_picked, cil_other_append, cil_other_set, cil_other_dict)
    x = [0.5, 1.5]
    reverse, forward = cil_derivative(cil_reverse, f, x), cil_derivative(cil_forward, f, x)
    @test reverse === nothing || reverse ≈ [8.0, 1.0]
    @test forward === nothing || forward ≈ 8.0
    @test cil_reverse(f, Duplicated(cil_array(), zeros(2)), x) ≈ [8.0, 1.0]
end

@testset "An IdDict that holds a Const array" begin
    # Forward has no rule for the table of an `IdDict`.
    x = [0.5, 1.5]
    @test_throws ListWriteError cil_reverse(cil_lost_iddict, Const(cil_array()), x)
    @test cil_reverse(cil_lost_iddict, Duplicated(cil_array(), zeros(2)), x) ≈ [2 * x[2], 2 * x[1]]
    @test cil_reverse(cil_same_iddict, Const(cil_array()), x) ≈ [3.0, 1.0]
end
