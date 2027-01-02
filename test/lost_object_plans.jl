using Enzyme, LinearAlgebra, Test

# An object that the function puts where Enzyme does not follow it, such as in an array of such objects, and reads
# from there. The search for overwritten arrays then has to find the arrays that the function reaches through
# the object, but it must not visit all else that the object holds on every call: a compiled model may keep the
# expressions it was made from beside its buffers.

const LOPError = Enzyme.Compiler.EnzymeRuntimeActivityError

mutable struct LOPOwner{M}
    const meta::M
    a::Vector{Float64}
end
mutable struct LOPHolder{O}
    const own::O
    now::O
    list::Vector{O}
end
struct LOPPair{O}
    n::Int
    o::O
end

lop_expressions(n) = Any[Expr(:call, :f, Any[Symbol(:a, i), i, "s$i"], Expr(:block, i, :(x + $i))) for i in 1:n]
lop_owner(a, n = 3) = LOPOwner(lop_expressions(n), a)
lop_holder(a, n = 3) = (o = lop_owner(a, n); LOPHolder(o, lop_owner(zero(a), n), typeof(o)[]))

# How the function gets the array out of the holder.
function lop_new_array(h)
    v = Vector{typeof(h.own)}(undef, 2)
    v[1] = v[2] = h.own
    return v[2].a
end
function lop_sized_array(h)
    v = Vector{typeof(h.own)}(undef, length(h.own.a))
    fill!(v, h.own)
    return v[2].a
end
function lop_new_list(h)
    v = typeof(h.own)[]
    push!(v, h.own)
    return last(v).a
end
function lop_field(h)
    h.now = h.own
    return h.now.a
end
function lop_old_list(h)
    empty!(h.list)
    push!(h.list, h.own)
    return h.list[1].a
end
function lop_records(h)
    v = [LOPPair(i, h.own) for i in 1:2]
    return v[2].o.a
end
@noinline lop_choose(a, b, first) = first ? a : b
lop_returned(h) = lop_choose(h.own, h.now, length(h.own.a) == 3).a
lop_dict(h) = Dict(:a => h.own)[:a].a
function lop_untyped(h)
    v = Any[1, h.own]
    return (v[2]::typeof(h.own)).a
end
lop_address(h) = GC.@preserve h (unsafe_pointer_to_objref(pointer_from_objref(h.own))::typeof(h.own)).a
lop_array_of(o) = o.a
function lop_unknown_call(h)
    v = [h.own]
    return lop_array_of(Base.inferencebarrier(v)[1])::Vector{Float64}
end

# The code compares with the type `Symbol`, for which it has a number and no address.
function lop_type_test(h)
    v = [h.own]
    first(v[1].meta) isa Symbol && return h.now.a
    return v[1].a
end
function lop_field_name(h)
    v = [h.own]
    return getfield(v[1], Base.inferencebarrier(:a)::Symbol)::Vector{Float64}
end

const LOP_ROUTES = (
    lop_new_array, lop_sized_array, lop_new_list, lop_field, lop_old_list, lop_records, lop_returned, lop_dict, lop_untyped, lop_address,
    lop_unknown_call, lop_field_name, lop_type_test,
)

# Writes the array of the holder and reads the constant `y` after it.
function lop_writes(get::F, h, x, y) where {F}
    z = get(h)
    for i in eachindex(z, x, y)
        z[i] = x[i] * y[i]
    end
    s = 0.0
    for v in z
        s += v^2
    end
    return s
end
# Writes `x` and reads the array of the constant holder after it.
function lop_reads(get::F, h, x) where {F}
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    s = 0.0
    for v in get(h)
        s += x[1] * v^2
    end
    return s
end
# Both arrays are in a holder.
lop_both(get::F, w, r, x) where {F} = lop_writes(get, w, x, get(r))

# `lop_untyped` mixes an object of a constant argument with others. Enzyme refuses that unless it may decide at run time
# what has a derivative.
lop_mode(get) = get === lop_untyped ? set_runtime_activity(Reverse) : Reverse
function lop_writes_gradient(get, h, x, y)
    dx = zero(x)
    autodiff(lop_mode(get), lop_writes, Active, Const(get), Duplicated(h, make_zero(h)), Duplicated(x, dx), Const(y))
    return dx
end
function lop_reads_gradient(get, h, x)
    dx = zero(x)
    autodiff(lop_mode(get), lop_reads, Active, Const(get), Const(h), Duplicated(x, dx))
    return dx
end
function lop_both_gradient(get, w, r, x)
    dx = zero(x)
    autodiff(lop_mode(get), lop_both, Active, Const(get), Duplicated(w, make_zero(w)), Const(r), Duplicated(x, dx))
    return dx
end

# With a shared array, the derivative raises. If Enzyme keeps its own copy of what it reads, the gradient is right instead.
function lop_raises_or_gives(expected, gradient::F, args...) where {F}
    dx = try
        gradient(args...)
    catch err
        err isa LOPError || rethrow()
        return true
    end
    return dx ≈ expected
end

# `holder` makes the object from the array that `get` gets out of it.
function lop_test(get, holder)
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    expected = 2 .* x .* y .^ 2
    @testset "written" begin
        @test lop_writes_gradient(get, holder(zero(y)), copy(x), y) ≈ expected
        shared = copy(y)
        @test lop_raises_or_gives(expected, lop_writes_gradient, get, holder(shared), copy(x), shared)
    end
    @testset "read" begin
        @test lop_reads_gradient(get, holder(copy(y)), copy(x)) ≈ [2 * sum(abs2, y), 0.0, 0.0]
        shared = copy(x)
        @test_throws LOPError lop_reads_gradient(get, holder(shared), shared)
    end
    @testset "both" begin
        @test lop_both_gradient(get, holder(zero(y)), holder(copy(y)), copy(x)) ≈ expected
        shared = copy(y)
        @test lop_raises_or_gives(expected, lop_both_gradient, get, holder(shared), holder(shared), copy(x))
    end
    return nothing
end

@testset "An array behind a lost object" begin
    @testset "$get" for get in LOP_ROUTES
        lop_test(get, lop_holder)
    end
end

# A record that holds its number itself, beside an array. Both can be shared.
mutable struct LOPSum
    s::Float64
end
mutable struct LOPAccount
    const meta::Vector{Any}
    sum::LOPSum
    a::Vector{Float64}
end
struct LOPAccounts
    own::LOPAccount
end
lop_accounts(sum = LOPSum(0.5), a = [3.0]) = LOPAccounts(LOPAccount(lop_expressions(3), sum, a))
function lop_number(w, r, x)
    v, u = [r.own], [w.own]
    read, written = v[1], u[1]
    written.sum.s = x[1]^2
    return read.sum.s * read.a[1] * x[1]
end
# The array of accounts is the argument itself, and only their numbers are used.
function lop_number_in_list(w, r, x)
    v, u = [r[1]], [w[1]]
    u[1].sum.s = x[1]^2
    return v[1].sum.s * x[1]
end
function lop_number_gradient(f, w, r, x = [2.0])
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(w, make_zero(w)), Const(r), Duplicated(x, dx))
    return only(dx)
end

@testset "A number that a record holds itself" begin
    @test lop_number_gradient(lop_number, lop_accounts(), lop_accounts()) ≈ 0.5 * 3
    shared = LOPSum(0.5)
    @test_throws LOPError lop_number_gradient(lop_number, lop_accounts(shared), lop_accounts(shared))
    @test lop_number_gradient(lop_number_in_list, [lop_accounts().own], [lop_accounts().own]) ≈ 0.5
    @test_throws LOPError lop_number_gradient(lop_number_in_list, [lop_accounts(shared).own], [lop_accounts(shared).own])
end

# Code that Enzyme does not see reads the object from a list that the program keeps. The function puts it there through a
# constant, through a global that is not constant or through its argument, and reads another array of such an object.
const LOP_KEPT = LOPOwner{Vector{Any}}[]
global lop_kept_list::Vector{LOPOwner{Vector{Any}}} = LOP_KEPT
lop_last_kept() = last(LOP_KEPT).a
lop_keep_in_constant(h) = push!(empty!(LOP_KEPT), h.own)
lop_keep_in_global(h) = push!(empty!(lop_kept_list), h.own)
lop_keep_in_argument(h) = push!(empty!(h.list), h.own)
function lop_reads_kept(keep::F, h, x) where {F}
    keep(h)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    s = x[1] * h.now.a[1]
    for v in Base.inferencebarrier(lop_last_kept)()::Vector{Float64}
        s += x[1] * v^2
    end
    return s
end
function lop_kept_gradient(keep, a, x)
    h = LOPHolder(lop_owner(a), lop_owner([0.25]), LOP_KEPT)
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), lop_reads_kept, Active, Const(keep), Const(h), Duplicated(x, dx))
    return dx
end

@testset "Unseen code reads the object: $keep" for keep in (lop_keep_in_constant, lop_keep_in_global, lop_keep_in_argument)
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    @test lop_kept_gradient(keep, copy(y), copy(x)) ≈ [2 * sum(abs2, y) + 0.5, 0.0, 0.0]
    shared = copy(x)
    @test_throws LOPError lop_kept_gradient(keep, shared, shared)
end

# The function reads an array of the object only before an error, which it catches. It keeps the sum in a variable, or
# takes it from the error: that has no derivative, and Enzyme cannot see here that the sum is a constant.
struct LOPFound <: Exception
    sum::Float64
end
@noinline lop_throw_sum(o) = throw(LOPFound(sum(abs2, o.a)))
@noinline function lop_sum_from_error(o)
    try
        lop_throw_sum(o)
    catch err
        return (err::LOPFound).sum
    end
    return 0.0
end
@noinline lop_sum(o) = sum(abs2, o.a)
@noinline lop_stop() = throw(LOPFound(0.0))
@noinline function lop_caught_sum(o)
    s = 0.0
    try
        s = lop_sum(o)
        lop_stop()
    catch err
        err isa LOPFound || rethrow()
    end
    return s
end
function lop_caught(caught_sum, h, x)
    v = Vector{typeof(h.own)}(undef, 1)
    v[1] = h.own
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return x[1] * h.now.meta[1]::Float64 + x[1] * caught_sum(v[1])
end
function lop_caught_gradient(caught_sum, a, x)
    h = LOPHolder(LOPOwner(Any[0.25], a), LOPOwner(Any[0.25], zero(a)), LOPOwner{Vector{Any}}[])
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), lop_caught, Active, Const(caught_sum), Const(h), Duplicated(x, dx))
    return dx
end

@testset "The object is read before an error that is caught" begin
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    @test lop_caught_gradient(lop_caught_sum, copy(y), copy(x)) ≈ [2 * sum(abs2, y) + 0.5, 0.0, 0.0]
    shared = copy(x)
    @test_throws LOPError lop_caught_gradient(lop_caught_sum, shared, shared)
    @test_throws Enzyme.Compiler.EnzymeExceptionPayloadError lop_caught_gradient(lop_sum_from_error, copy(y), copy(x))
end

# Code that Enzyme treats apart reads the array: a function with a custom rule, a threaded loop, a task, and a function that
# is said to have no derivative. `scale` gives the search something to find without that array.
mutable struct LOPScaled
    scale::Float64
    const meta::Vector{Any}
    a::Vector{Float64}
end
struct LOPScaledHolder{T}
    own::T
end
@noinline lop_weigh(o, s) = s * sum(abs2, o.a)
function EnzymeRules.augmented_primal(config, func::Const{typeof(lop_weigh)}, ::Type{<:Active}, o, s::Active)
    primal = EnzymeRules.needs_primal(config) ? func.val(o.val, s.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, sum(abs2, o.val.a))
end
EnzymeRules.reverse(config, ::Const{typeof(lop_weigh)}, dret::Active, squares, o, s::Active) = (nothing, dret.val * squares)
lop_by_rule(o, x) = lop_weigh(o, x[1])
function lop_by_threads(o, x)
    out = zeros(length(o.a))
    Threads.@threads for i in eachindex(out)
        out[i] = x[1] * o.a[i]^2
    end
    return sum(out)
end
function lop_by_task(o, x)
    out = zeros(1)
    wait(Threads.@spawn out[1] = x[1] * sum(abs2, o.a))
    return out[1]
end
@noinline lop_data(o) = o.a
EnzymeRules.inactive(::typeof(lop_data), args...) = nothing
function lop_by_inactive(o, x)
    s = 0.0
    for v in lop_data(o)
        s += x[1] * v^2
    end
    return s
end
# C code calls Julia code that finds the object in a global, and puts its array into another one.
const LOP_CURRENT = Ref{LOPScaled}()
const LOP_FOUND = Ref{Vector{Float64}}()
lop_compare(::Ptr{Cint}, ::Ptr{Cint})::Cint = (LOP_FOUND[] = LOP_CURRENT[].a; Cint(0))
@noinline function lop_call_c(o)
    LOP_CURRENT[] = o
    compare = @cfunction(lop_compare, Cint, (Ptr{Cint}, Ptr{Cint}))
    @ccall qsort(Cint[1, 2]::Ptr{Cint}, 2::Csize_t, 4::Csize_t, compare::Ptr{Cvoid})::Cvoid
    return LOP_FOUND[]
end
# The function that C calls is the only pointer that it gets.
const LOP_ORDER = Cint[1, 2]
const LOP_ORDER_AT = Ref(UInt(pointer(LOP_ORDER)))
@noinline function lop_call_c_alone(o)
    LOP_CURRENT[] = o
    compare = @cfunction(lop_compare, Cint, (Ptr{Cint}, Ptr{Cint}))
    @ccall qsort(LOP_ORDER_AT[]::UInt, 2::Csize_t, 4::Csize_t, compare::Ptr{Cvoid})::Cvoid
    return LOP_FOUND[]
end
EnzymeRules.inactive(::typeof(lop_call_c), args...) = nothing
EnzymeRules.inactive(::typeof(lop_call_c_alone), args...) = nothing
function lop_by_callback(o, x)
    s = 0.0
    for v in lop_call_c(o)
        s += x[1] * v^2
    end
    return s
end
function lop_by_lone_callback(o, x)
    s = 0.0
    for v in lop_call_c_alone(o)
        s += x[1] * v^2
    end
    return s
end
function lop_reads_apart(read::F, h, x) where {F}
    v = [h.own]
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return x[1] * v[1].scale + read(v[1], x)
end
lop_scaled(a) = LOPScaled(0.25, lop_expressions(3), a)
function lop_apart_gradient(read, a, x, make = lop_scaled)
    dx = zero(x)
    h = LOPScaledHolder(make(a))
    GC.@preserve a autodiff(set_runtime_activity(Reverse), lop_reads_apart, Active, Const(read), Const(h), Duplicated(x, dx))
    return dx
end

@testset "Code that Enzyme treats apart reads the array: $read" for read in (
        lop_by_rule, lop_by_threads, lop_by_task, lop_by_inactive, lop_by_callback, lop_by_lone_callback,
    )
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    @test lop_apart_gradient(read, copy(y), copy(x)) ≈ [2 * sum(abs2, y) + 0.5, 0.0, 0.0]
    shared = copy(x)
    @test_throws LOPError lop_apart_gradient(read, shared, shared)
end

# The code reads the array through addresses that tell no type of an object: it loads the address of the object from a list,
# or it has a pointer to the numbers beside the array.
mutable struct LOPPointed{P}
    scale::Float64
    const meta::Vector{Any}
    const a::Vector{Float64}
    const at::P
end
lop_pointed(a) = LOPPointed(0.25, lop_expressions(3), a, pointer(a))
lop_pointed_inline(a) = LOPPointed(0.25, lop_expressions(3), a, (length(a), pointer(a)))
lop_first_pointer(p::Ptr) = p
lop_first_pointer(p) = last(p)
function lop_by_pointer(o, x)
    s = 0.0
    p = lop_first_pointer(o.at)
    for i in eachindex(x)
        s += x[1] * unsafe_load(p, i)^2
    end
    return s
end
function lop_by_address(o, x)
    v, s = [o], 0.0
    GC.@preserve v begin
        own = unsafe_load(Ptr{Ptr{Cvoid}}(pointer(v)))
        array = unsafe_load(Ptr{Ptr{Cvoid}}(own + fieldoffset(LOPScaled, 3)))
        data = unsafe_load(Ptr{Ptr{Float64}}(array))
        for i in eachindex(x)
            s += x[1] * unsafe_load(data, i)^2
        end
    end
    return s
end
function lop_by_object_address(o, x)
    v = [o]
    GC.@preserve v begin
        own = unsafe_pointer_to_objref(unsafe_load(Ptr{Ptr{Cvoid}}(pointer(v))))::LOPScaled
        return x[1] * sum(abs2, own.a)
    end
end
@noinline lop_addresses(v) = unsafe_load(Ptr{NTuple{3, Ptr{Cvoid}}}(pointer(v)))
function lop_by_returned_address(o, x)
    v = [o, o, o]
    return GC.@preserve v x[1] * sum(abs2, (unsafe_pointer_to_objref(lop_addresses(v)[1])::LOPScaled).a)
end
const LOP_RAW_READS = [(lop_by_pointer, lop_pointed), (lop_by_pointer, lop_pointed_inline), (lop_by_returned_address, lop_scaled)]
# Before, a `Ptr` is a number in the compiled code, and Enzyme does not take one for the address of an object.
if VERSION >= v"1.12-"
    push!(LOP_RAW_READS, (lop_by_address, lop_scaled), (lop_by_object_address, lop_scaled))
end

@testset "The code reads the array through a raw pointer: $read, $make" for (read, make) in LOP_RAW_READS
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    @test lop_apart_gradient(read, y, copy(x), make) ≈ [2 * sum(abs2, y) + 0.5, 0.0, 0.0]
    shared = copy(x)
    @test_throws LOPError lop_apart_gradient(read, shared, shared, make)
end

# Enzyme once took the type of an address, such as `UInt`, for that of the object there, and a correct program ended in a
# `TypeError`. It may refuse such a program itself, as it does not know that the number is an address.
mutable struct LOPAnyField
    a::Any
    s::Float64
end
lop_by_number(u, x) = (unsafe_pointer_to_objref(Ptr{Cvoid}(u))::Vector{Float64})[1] * x[1]
lop_by_typed_pointer(p, x) = ((unsafe_pointer_to_objref(p)::LOPAnyField).a::Vector{Float64})[1] * x[1]
function lop_address_gradient(f, address)
    dx = [0.0]
    try
        autodiff(Reverse, f, Active, Const(address), Duplicated([3.0], dx))
    catch err
        return err
    end
    return dx
end
@testset "The type of an address is not that of the object" begin
    a = [2.0]
    h = LOPAnyField(a, 1.0)
    GC.@preserve a h begin
        for (f, address) in (
                (lop_by_number, UInt(pointer_from_objref(a))),
                (lop_by_typed_pointer, Ptr{Float64}(pointer_from_objref(h))),
            )
            @test f(address, [3.0]) == 6.0
            found = lop_address_gradient(f, address)
            @test found == [2.0] || found isa Enzyme.Compiler.IllegalTypeAnalysisException
        end
    end
end

# The function gets the pointer beside the object, and reads another field of the object late.
@noinline lop_nth(v, i) = v[i]
function lop_reads_given(p, h, x)
    v = [h.own]
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return x[1] * lop_nth(v, 1).scale + x[1] * unsafe_load(p, 2)^2
end

# The pointer and the unused field can name different arrays. Keep both alive even
# when no argument to the differentiated function holds a reference to the target.
function lop_pointer_gradient(mode, in_list, start, shared, holds_x, shadow)
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    dx, dy = zero(x), zero(y)
    a, da = shared ? (x, dx) : (y, dy)
    held, dheld = holds_x ? (x, dx) : (y, dy)
    GC.@preserve x y dx dy begin
        p, dp = pointer(a, start), pointer(da, start)
        if in_list
            @assert start == 1 && length(a) == length(x)
            h = LOPScaledHolder(LOPPointed(0.25, shadow ? Any[] : lop_expressions(3), held, [p]))
            dh = LOPScaledHolder(LOPPointed(0.0, Any[], dheld, [dp]))
            arg = shadow ? Duplicated(h, dh) : Const(h)
            autodiff(mode, lop_reads_apart, Active, Const(lop_by_pointer), arg, Duplicated(x, dx))
        else
            @assert checkbounds(Bool, a, start + 1)
            h = LOPScaledHolder(lop_scaled(held))
            arg = shadow ? Duplicated(p, dp) : Const(p)
            autodiff(mode, lop_reads_given, Active, arg, Const(h), Duplicated(x, dx))
        end
    end
    return dx, dy
end

@testset "A pointer in a list or supplied directly" for mode in (Reverse, set_runtime_activity(Reverse)), holds_x in (false, true)
    # Each row gives the start of the pointer, dx when shared, and dx and dy when separate.
    for (in_list, start, shared, separate, dy) in (
            (true, 1, [74.5, 32, 24], [31.5, 0, 0], [2, 10, 12]),
            (false, 1, [32.5, 32, 0], [13.0, 0, 0], [0, 10, 0]),
            (false, 2, [18.5, 0, 24], [18.5, 0, 0], [0, 0, 12]),
        )
        @test lop_pointer_gradient(mode, in_list, start, false, holds_x, false) == (separate, zeros(3))
        @test_throws LOPError lop_pointer_gradient(mode, in_list, start, true, holds_x, false)
        @test lop_pointer_gradient(mode, in_list, start, false, holds_x, true) == (separate, dy)
        @test lop_pointer_gradient(mode, in_list, start, true, holds_x, true) == (shared, zeros(3))
    end
end

function lop_partial(p, x)
    x[1] = 2 * x[1]
    return x[1] * unsafe_load(p)^2
end
function lop_before(p, x)
    c = unsafe_load(p)
    x[1] = 2 * x[1]
    return x[1] * c^2
end
function lop_constant(p, x)
    x[1] = 2.0
    return x[2] * unsafe_load(p)^2
end
function lop_both(p, x, y)
    x[1] = 2 * x[1]
    return x[1] * unsafe_load(p)^2 + y[1]^2
end
function lop_single_load(mode, f, i)
    x = [1.0, 2.0, 1.5]
    dx = zero(x)
    GC.@preserve x autodiff(mode, f, Active, Const(pointer(x, i)), Duplicated(x, dx))
    return dx
end

@testset "Only a later read of the differentiated store loses a derivative" for mode in (Reverse, set_runtime_activity(Reverse))
    @test_throws LOPError lop_single_load(mode, lop_partial, 1)
    @test lop_single_load(mode, lop_partial, 2) == [8, 0, 0]
    @test lop_single_load(mode, lop_before, 1) == [2, 0, 0]
    @test lop_single_load(mode, lop_constant, 1) == [0, 4, 0]
end

@testset "A raw read and an ordinary array read in the same function" for mode in (Reverse, set_runtime_activity(Reverse))
    for (i, shared) in ((1, false), (2, true), (2, false))
        x = [1.0, 2.0, 1.5]
        dx = zero(x)
        y = shared ? x : copy(x)
        GC.@preserve x begin
            args = (Const(pointer(x, i)), Duplicated(x, dx), Const(y))
            if i == 1
                @test_throws "A raw pointer without a shadow" autodiff(mode, lop_both, Active, args...)
            elseif shared
                @test_throws LOPError autodiff(mode, lop_both, Active, args...)
            else
                autodiff(mode, lop_both, Active, args...)
                @test dx == [8, 0, 0]
            end
        end
    end
end

# The direct store in lop_called_store does not reach the element that is read.
# Its range alone cannot tell what the helper overwrote.
@noinline lop_write_second(x) = (x[2] = 2 * x[2]; nothing)
@noinline lop_read_second(p) = unsafe_load(p, 2)
function lop_called_store(p, x)
    x[1] = 2 * x[1]
    lop_write_second(x)
    return x[1] * unsafe_load(p, 2)^2
end
function lop_called_load(p, x)
    x[2] = 2 * x[2]
    return x[1] * lop_read_second(p)^2
end
# Nothing in the reverse pass needs what this helper returns. libEnzyme may then run all of its call there.
@noinline lop_weigh_second(p, v) = v * unsafe_load(p, 2)^2
function lop_called_last(p, x)
    x[2] = 2 * x[2]
    return lop_weigh_second(p, x[1])
end
function lop_choose_pointer(p, q, x, use_p)
    x[2] = 2 * x[2]
    return x[1] * unsafe_load(use_p ? p : q, 2)^2
end
function lop_called_gradient(mode, f, shared, shadow)
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    dx, dy = zero(x), zero(y)
    a, da = shared ? (x, dx) : (y, dy)
    GC.@preserve x y dx dy begin
        p = Const(pointer(a))
        q = Duplicated(pointer(a), pointer(da))
        if f == lop_choose_pointer
            autodiff(mode, f, Active, p, q, Duplicated(x, dx), Const(!shadow))
        else
            autodiff(mode, f, Active, shadow ? q : p, Duplicated(x, dx))
        end
    end
    return dx, dy
end

@testset "A helper writes or reads, or a branch picks the pointer" for mode in (Reverse, set_runtime_activity(Reverse))
    for f in (lop_called_store, lop_called_load, lop_called_last, lop_choose_pointer)
        # Without runtime activity Enzyme already rejects mixing active and constant pointers.
        mode == Reverse && f == lop_choose_pointer && continue
        k = f == lop_called_store ? 2 : 1
        @test_throws LOPError lop_called_gradient(mode, f, true, false)
        @test lop_called_gradient(mode, f, true, true) == (k * [16, 16, 0], zeros(3))
        @test lop_called_gradient(mode, f, false, false) == (k * [6.25, 0, 0], zeros(3))
        @test lop_called_gradient(mode, f, false, true) == (k * [6.25, 0, 0], k * [0, 5, 0])
    end
end

# The elements of the array hold a reference beside the number.
mutable struct LOPRows{E}
    scale::Float64
    const meta::Vector{Any}
    rows::Vector{E}
end
struct LOPRowsHolder{E}
    own::LOPRows{E}
end
struct LOPRow
    name::Symbol
    x::Float64
end
lop_value(row::Pair) = row.second
lop_value(row::LOPRow) = row.x
lop_like(::Pair, x) = :b => x
lop_like(::LOPRow, x) = LOPRow(:b, x)
function lop_rows(w, r, x)
    u, v = [w.own], [r.own]
    u[1].rows[1] = lop_like(u[1].rows[1], x[1]^2)
    return v[1].scale * lop_value(v[1].rows[1]) * x[1]
end
function lop_rows_gradient(written, read, x)
    dx = zero(x)
    w, r = (LOPRowsHolder(LOPRows(0.5, lop_expressions(3), rows)) for rows in (written, read))
    autodiff(set_runtime_activity(Reverse), lop_rows, Active, Duplicated(w, make_zero(w)), Const(r), Duplicated(x, dx))
    return dx
end

@testset "The elements hold a reference beside the number: $(typeof(row))" for row in (:a => 3.0, LOPRow(:a, 3.0))
    @test lop_rows_gradient([row], [row], [2.0]) ≈ [1.5]
    shared = [row]
    @test_throws LOPError lop_rows_gradient(shared, shared, [2.0])
end

# A record that holds an array and expressions in a part that Julia copies as a whole into a new record of the same type.
# The function reads the array from the copy.
struct LOPParts
    a::Vector{Float64}
    op::Any
    source::Any
    key::Any
    inputs::Tuple{Vararg{Any}}
    outputs::Tuple{Vararg{Any}}
    ast::Any
end
lop_parts(a, n) = (e = lop_expressions(n); LOPParts(a, e, e[1], (e, 1), Tuple(e), (e,), Expr(:block, e...)))
function lop_parts_holder(a, n = 3)
    own, now = LOPOwner(lop_parts(a, n), [0.25]), LOPOwner(lop_parts(zero(a), n), [0.25])
    return LOPHolder(own, now, typeof(own)[])
end
@noinline lop_copy(o) = LOPOwner(o.meta, copy(o.a))
function lop_from_copy(h)
    v = [h.own, lop_copy(h.own)]
    return v[2].meta.a
end
# The copy lies in an array of records that are stored inline, or on the stack. The code then loads the array from an address
# that does not tell the type of an object. It also reads the other array of the record, so the search has something to find
# without the first.
@noinline lop_parts_of(o) = [o.meta for _ in 1:(length(o.a) + 1)]
function lop_from_inline_copy(h)
    v = [h.own]
    return lop_parts_of(v[1])[2].a
end
@noinline lop_part_of(o) = length(o.a) == 1 ? o.meta : throw(ArgumentError("no part"))
function lop_from_stack_copy(h)
    v = [h.own]
    return lop_part_of(v[1]).a
end

# The copy lies in an object of another type.
@noinline lop_ref_of(o) = length(o.a) == 1 ? Ref(o.meta) : throw(ArgumentError("no part"))
function lop_from_ref(h)
    v = [h.own]
    return lop_ref_of(v[1])[].a
end
# The copy lies at another place of an object of the same type.
mutable struct LOPTwoParts
    const one::LOPParts
    const two::LOPParts
    a::Vector{Float64}
end
function lop_two_holder(a, n = 3)
    own = LOPTwoParts(lop_parts([0.5], n), lop_parts(a, n), [0.25])
    now = LOPTwoParts(lop_parts([0.5], n), lop_parts(zero(a), n), [0.25])
    return LOPHolder(own, now, LOPTwoParts[])
end
@noinline lop_swap(o) = LOPTwoParts(o.two, o.one, copy(o.a))
function lop_from_other_place(h)
    v = [h.own]
    return lop_swap(v[1]).one.a
end

@testset "The array is read from a copy" begin
    @testset "$get" for (get, holder) in (
            (lop_from_copy, lop_parts_holder), (lop_from_inline_copy, lop_parts_holder),
            (lop_from_stack_copy, lop_parts_holder), (lop_from_ref, lop_parts_holder),
            (lop_from_other_place, lop_two_holder),
        )
        lop_test(get, holder)
    end
end

# Beside code that leads to no array: what makes the message of an error, a routine of BLAS and a function of a mathematics
# library.
function lop_beside_error(h)
    n = length(h.now.a)
    n == 3 || throw(ArgumentError("$n numbers beside $(h.own.meta)"))
    return lop_new_array(h)
end
function lop_beside_blas(h)
    a = reshape(copy(h.now.a), 3, 1)
    c = zeros(3, 3)
    BLAS.gemm!('N', 'T', 1.0, a, a, 0.0, c)
    c[1, 1] < 0 && throw(ArgumentError("a negative square"))
    return lop_new_array(h)
end
# `erf` comes from a C library, `exp` from Julia.
lop_erf(x) = @ccall Base.Math.libm.erf(x::Float64)::Float64
function lop_beside_erf(h)
    lop_erf(h.now.a[1]) + exp(h.now.a[2]) < -2 && throw(ArgumentError("a number that is too small"))
    return lop_new_array(h)
end
function lop_beside_hypot(h)
    hypot(h.now.a[1], h.now.a[2]) < 0 && throw(ArgumentError("a negative length"))
    return lop_new_array(h)
end

# How many objects the last search for a shared array visited, on the side of the reads and on that of the writes. This starts
# the count again. The check before the call, which has a limit, does not count.
function lop_visits()
    walks = Enzyme.Compiler.disjoint_walks()
    visits = map(walk -> walk.budget == typemax(Int) ? walk.visits : 0, (walks.consts, walks.others))
    walks.consts.visits = walks.others.visits = 0
    return visits
end

# Beside a new list of anything, which from Julia 1.11 on starts with an empty memory that the code names.
@noinline lop_is_long(list) = length(list) > 3
function lop_beside_list(h)
    lop_is_long(Any[]) && throw(ArgumentError("a long list"))
    return lop_new_array(h)
end

@testset "The search visits no expression beside the array: $get" for (get, holder) in (
        (lop_new_array, lop_holder), (lop_sized_array, lop_holder), (lop_new_list, lop_holder), (lop_field, lop_holder), (lop_records, lop_holder),
        (lop_beside_error, lop_holder), (lop_beside_blas, lop_holder), (lop_beside_hypot, lop_holder),
        (lop_beside_erf, lop_holder), (lop_beside_list, lop_holder),
        (lop_from_copy, lop_parts_holder),
    )
    x, y = [1.0, 2.0, 1.5], [0.5, 2.5, 3.0]
    lop_visits()
    visits = map((2, 200)) do n
        lop_writes_gradient(get, holder(zero(y), n), copy(x), y)
        written = lop_visits()
        lop_reads_gradient(get, holder(copy(y), n), copy(x))
        (written, lop_visits())
    end
    @test visits[1] == visits[2]
    # From Julia 1.11 on, some of the gradients with writes need no such search.
    @test sum(visits[1][2]) > 0
    @test sum(visits[1][1]) > 0 || VERSION >= v"1.11-"
end
