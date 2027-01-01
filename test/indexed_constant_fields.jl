using Enzyme, LLVM, Test

# `Const` arrays in a struct or closure that also holds a tuple of numbers, read at an index
# known only at run time.
#
# Such a struct is passed by reference to a function that is not inlined, so its slot holds the
# constant arrays beside active numbers, and Enzyme needs a shadow for each array there. The
# constant-field proof (src/compiler/constant_fields.jl) gives a field that only holds constant
# data the array itself as its shadow. It gave the whole slot up where the function reads the
# tuple with `t[c]` in a loop that LLVM does not unroll, since that read can have any offset.
# Reverse then made a zero-filled copy of every constant array on every call, even of one that is
# never read. A number read from the slot says nothing about the arrays in it. The same goes for a
# copy of a tuple of numbers into the slot: it only writes the bytes of that tuple.
#
# A pointer read or written at such an index can be any of the arrays, so that still gives the
# slot up, and nothing here may hide a `Const` array that serves as temporary storage.

const ICFStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

# The reported program: a sum that keeps its rounding error, in an `ntuple` closure that holds
# the constant struct and a tuple of pairs. On Julia 1.12 LLVM also stores the arrays into the
# closure's data, where nothing reads them, if the struct is only a part of `f`. With an `order`,
# the pairs are put into another order first, and one `memcpy` moves them into the closure.
struct ICFFit{O}
    rss::Float64
    factor::Matrix{Float64}
    order::O
    center::Vector{Float64}
    unread::Vector{Float64}
end
struct ICFBeside{S}
    fit::S
    other::Vector{Float64}
end
@inline function icf_two_sum(a, b)
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)
end
@inline function icf_add(ah, al, bh, bl)
    s, e = icf_two_sum(ah, bh)
    return icf_two_sum(s, e + al + bl)
end
@inline function icf_row(s, t::NTuple{K}, r) where {K}
    h, l = 0.0, 0.0
    @inbounds for c in r:K
        a = s.factor[r, c]
        dh, dl = t[c]
        p = a * dh
        h, l = icf_add(h, l, p, fma(a, dh, -p) + a * dl)
    end
    return h + l
end
@inline icf_rows(s, t::NTuple{K}) where {K} = ntuple(j -> icf_row(s, t, j), Val(K))
@noinline icf_distances(s, q::NTuple{K}) where {K} = ntuple(j -> icf_two_sum(q[j], -s.center[j]), Val(K))
@inline icf_ordered(::Nothing, d) = d
@inline icf_ordered(order::Vector{Int}, d::NTuple{K}) where {K} = ntuple(c -> @inbounds(d[order[c]]), Val(K))
@inline function (f::ICFBeside)(q::NTuple)
    s = f.fit
    return -0.5 * (s.rss + sum(abs2, icf_rows(s, icf_ordered(s.order, icf_distances(s, q)))))
end

# The same situation in a struct, with a function that is never inlined and a loop whose length
# is known only at run time. The constant struct is again a part of a larger one: on Julia 1.12
# the arrays do not reach the slot otherwise.
struct ICFData
    values::Vector{Float64}
    unread::Vector{Float64}
    scale::Float64
end
struct ICFHeld{A, T, I}
    a::A
    t::T
    index::I
end
@noinline function icf_dot(h, n)
    u = 0.0
    for c in 1:n
        u += h.a.values[c] * h.t[c]
    end
    return u
end
icf_numbers(t, f, index, n) = icf_dot(ICFHeld(f.fit, t, nothing), n)

# A tuple of integers beside the arrays: each one is only an index.
@noinline function icf_gather(h, n)
    u = 0.0
    for c in 1:n
        u += h.a.values[h.index[c]] * h.t[c]
    end
    return u
end
icf_integers(t, f, index, n) = icf_gather(ICFHeld(f.fit, t, index), n)

# An element of the tuple passed on by reference.
struct ICFPoint
    x::Float64
    y::Float64
    z::Float64
end
@noinline icf_term(p::ICFPoint, w) = w * (p.x + 2 * p.y * p.z)
@noinline function icf_terms(h, n)
    u = 0.0
    for c in 1:n
        u += icf_term(h.t[c], h.a.values[c])
    end
    return u
end
function icf_elements(t, f, index, n)
    points = map(x -> ICFPoint(x, 3.0, x), t)
    return icf_terms(ICFHeld(f.fit, points, nothing), n)
end

function icf_gradient(g::G, t, f, index, n) where {G}
    return autodiff(Reverse, Const(g), Active, Active(t), Const(f), Const(index), Const(n))[1][1]
end
icf_gradient(f::ICFBeside, q) = autodiff(ReverseWithPrimal, Const(f), Active, Active(q))[1][1]

# Bytes a warm gradient allocates.
function icf_bytes(g::G, t, f, index, n) where {G}
    icf_gradient(g, t, f, index, n)
    icf_gradient(g, t, f, index, n)
    return @allocated icf_gradient(g, t, f, index, n)
end
function icf_bytes(f::ICFBeside, q)
    icf_gradient(f, q)
    icf_gradient(f, q)
    return @allocated icf_gradient(f, q)
end

@testset "Constant arrays beside a tuple read at a run-time index" begin
    t = (0.5, -0.2, 0.7, 1.5)
    index = (4, 2, 3, 1)
    for len in (4, 1000)
        a = [1.0 + i for i in 1:len]
        a0 = copy(a)
        f = ICFBeside(ICFData(a, zeros(len), 1.0), zeros(3))
        for n in (0, 2, 4)
            used = ntuple(<=(n), 4)
            @test collect(icf_gradient(icf_numbers, t, f, index, n)) ≈ [used[c] * a[c] for c in 1:4]
            @test collect(icf_gradient(icf_integers, t, f, index, n)) ≈ [used[c] * a[index[c]] for c in 1:4]
            @test collect(icf_gradient(icf_elements, t, f, index, n)) ≈ [used[c] * 7 * a[c] for c in 1:4]
        end
        for g in (icf_numbers, icf_integers, icf_elements)
            @test icf_bytes(g, t, f, index, 4) == 0
            forward = autodiff(Forward, Const(g), Duplicated(t, (1.0, 0.0, 0.0, 0.0)), Const(f), Const(index), Const(4))[1]
            @test forward ≈ icf_gradient(g, t, f, index, 4)[1]
        end
        @test a == a0 && iszero(f.fit.unread)
    end
end

@testset "A sum that keeps its rounding error in a closure" begin
    q = (0.5, -0.2, 0.7)
    R = [2.0 0.3 0.4; 0.0 1.5 0.2; 0.0 0.0 1.1]
    center = [0.1, 0.2, 0.3]
    for (n, unread) in ((3, 0), (30, 0), (3, 1000)), order in (nothing, [2, 3, 1])
        factor = zeros(n, n)
        factor[1:3, 1:3] = R
        f = ICFBeside(ICFFit(1.0, factor, order, center, zeros(unread)), zeros(3))
        places = order === nothing ? (1:3) : order
        want = zeros(3)
        want[places] = -(R' * (R * (collect(q) .- center)[places]))
        @test collect(icf_gradient(f, q)) ≈ want rtol = 1.0e-12
        @test icf_bytes(f, q) == 0
        @test factor[1:3, 1:3] == R && center == [0.1, 0.2, 0.3] && iszero(f.fit.unread)
    end
end

# What the proof must not cover.

# One of the arrays, read at a run-time index: the one in the middle is active.
@noinline function icf_pick(h, n)
    u = 0.0
    for c in 1:n
        u += h.a[c][1] * h.t[c]
    end
    return u
end
icf_arrays(x, a, b, t, n) = icf_pick(ICFHeld((a, x, b), t, nothing), n)

# The field holds the active array on one branch.
function icf_either(x, a, t, n, flag)
    return icf_dot(ICFHeld(ICFData(flag ? a : x, a, 1.0), t, nothing), n)
end

# The reported program with an active matrix beside the constant arrays.
function icf_active_factor(factor, order, center, unread, q)
    return ICFBeside(ICFFit(1.0, factor, order, center, unread), unread)(q)
end

# `a` filled with differentiated values and read back through the struct.
@noinline function icf_fill!(a, x)
    for i in eachindex(a, x)
        a[i] = 2 * x[i]
    end
    return nothing
end
function icf_scratch(x, a, t, n)
    icf_fill!(a, x)
    return icf_dot(ICFHeld(ICFData(a, x, 1.0), t, nothing), n)
end

@testset "Active data in the same struct" begin
    t = (0.5, -0.2, 0.7)
    a, b, x = [2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [1.0, 1.5, 2.0]
    for n in 1:3
        dx = zero(x)
        autodiff(Reverse, Const(icf_arrays), Active, Duplicated(x, dx), Const(a), Const(b), Const(t), Const(n))
        @test dx ≈ [n >= 2 ? t[2] : 0.0, 0.0, 0.0]
        for flag in (true, false)
            dx = zero(x)
            args = (Active(t), Const(n), Const(flag))
            dt = autodiff(Reverse, Const(icf_either), Active, Duplicated(x, dx), Const(a), args...)[1][3]
            @test dx ≈ [!flag && c <= n ? t[c] : 0.0 for c in 1:3]
            @test collect(dt) ≈ [c <= n ? (flag ? a : x)[c] : 0.0 for c in 1:3]
        end
    end
    @test a == [2.0, 3.0, 4.0] && b == [5.0, 6.0, 7.0]

    R = [2.0 0.3 0.4; 0.0 1.5 0.2; 0.0 0.0 1.1]
    center, unread = [0.1, 0.2, 0.3], zeros(3)
    for order in (nothing, [2, 3, 1])
        dR = zero(R)
        autodiff(
            Reverse, Const(icf_active_factor), Active, Duplicated(R, dR),
            Const(order), Const(center), Const(unread), Active(t),
        )
        d = (collect(t) .- center)[order === nothing ? (1:3) : order]
        @test dR ≈ [c >= r ? -(R * d)[r] * d[c] : 0.0 for r in 1:3, c in 1:3]
        @test center == [0.1, 0.2, 0.3] && iszero(unread)
    end
end

@testset "A Const array as temporary storage" begin
    x, a, t = [1.0, 1.5, 2.0], zeros(3), (0.5, -0.2, 0.7)
    @test_throws ICFStorageError autodiff(
        Reverse, Const(icf_scratch), Active, Duplicated(x, zero(x)), Const(a), Active(t), Const(3),
    )
end

# Which uses at a run-time index make the slot escape.
@testset "Uses of a pointer into a slot at a run-time index" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        ptr(ty) = typed ? "$ty*" : "ptr"
        gep(ty, base, i) = "getelementptr $ty, $(ptr(ty)) $base, i64 $i"
        cast(name, from, val, to) = "$name = bitcast $(ptr(from)) $val to $(ptr(to))"
        reads(ty, use) = """
              $(cast("%q", "double", "%p", ty))
              %v = load $ty, $(ptr(ty)) %q
              $use
        """
        for (escapes, body) in (
                (false, reads("double", "")),
                (false, reads("[2 x double]", "")),
                (false, reads("i64", "%c = icmp eq i64 %v, 3")),
                (false, reads("i64", "%e = $(gep("double", "%data", "%v"))")),
                (false, reads("i64", "%w = add i64 %v, 1\n%e = $(gep("double", "%data", "%w"))")),
                (false, reads("i64", "%w = call i64 @llvm.smin.i64(i64 %v, i64 %i)\n%c = icmp eq i64 %w, 3")),
                (true, reads("i64", "%e = inttoptr i64 %v to $(ptr("double"))")),
                (true, reads("i64", "%w = add i64 %v, 8\n%e = inttoptr i64 %w to $(ptr("double"))")),
                (true, reads("i64", "%w = call i64 @through(i64 %v)")),
                (true, reads("i64", "%w = atomicrmw xchg $(ptr("i64")) %kept, i64 %v monotonic")),
                (true, reads(ptr("double"), "")),
                (true, reads("{ double, $(ptr("double")) }", "")),
                (true, "store double 0.0, $(ptr("double")) %p"),
                (true, "call void @unknown($(ptr("double")) %p)"),
                (false, "call void @read($(ptr("double")) %p)"),
                (true, "call void @write($(ptr("double")) %p)"),
            )
            mod = parse(
                LLVM.Module, """
                declare void @unknown($(ptr("double")))
                declare i64 @llvm.smin.i64(i64, i64)
                define internal i64 @through(i64 %a) {
                  %p = inttoptr i64 %a to $(ptr("double"))
                  store double 1.0, $(ptr("double")) %p
                  ret i64 0
                }
                define internal void @read($(ptr("double")) %a) {
                  %v = load double, $(ptr("double")) %a
                  ret void
                }
                define internal void @write($(ptr("double")) %a) {
                  store double 1.0, $(ptr("double")) %a
                  ret void
                }
                define void @f(i64 %i, $(ptr("double")) %data, $(ptr("i64")) %kept) {
                  %slot = alloca double, i64 8
                  %p = $(gep("double", "%slot", "%i"))
                  $body
                  ret void
                }
                """
            )
            f = mod.functions["f"]
            slot = first(first(f.blocks).instructions)
            cf = Enzyme.Compiler.ConstantFields(f, Set{LLVM.Value}())
            Enzyme.Compiler.constant_field_base!(cf, slot)
            @test (slot in cf.escaped) == escapes
        end
    end
end

# A copy of some bytes of a slot costs only the arrays in these bytes their proof. The slot holds
# two constant arrays, at 0 and 8, and then two numbers.
@testset "Copies of a part of a slot" begin
    LLVM.Context() do ctx
        typed = LLVM.supports_typed_pointers(ctx)
        array = typed ? "{} addrspace(10)*" : "ptr addrspace(10)"
        bytes = typed ? "i8*" : "ptr"
        memcpy = typed ? "@llvm.memcpy.p0i8.p0i8.i64" : "@llvm.memcpy.p0.p0.i64"
        for (at, len, constant) in (
                    (16, 16, (true, true)), (24, 8, (true, true)),
                    (8, 24, (true, false)), (8, 8, (true, false)), (4, 8, (false, false)),
                    (0, 32, (false, false)), (16, "%n", (false, false)),
                ), into in (true, false)
            to, from = into ? ("%part", "%other") : ("%other", "%part")
            mod = parse(
                LLVM.Module, """
                declare void $memcpy($bytes, $bytes, i64, i1)
                define void @f($array %a, $array %b, $bytes %other, i64 %n) {
                  %slot = alloca i8, i64 32, align 8
                  %second = getelementptr i8, $bytes %slot, i64 8
                  %first.p = bitcast $bytes %slot to $(typed ? "$array*" : "ptr")
                  %second.p = bitcast $bytes %second to $(typed ? "$array*" : "ptr")
                  store $array %a, $(typed ? "$array*" : "ptr") %first.p
                  store $array %b, $(typed ? "$array*" : "ptr") %second.p
                  %part = getelementptr i8, $bytes %slot, i64 $at
                  call void $memcpy($bytes $to, $bytes $from, i64 $len, i1 false)
                  %x = load $array, $(typed ? "$array*" : "ptr") %first.p
                  %y = load $array, $(typed ? "$array*" : "ptr") %second.p
                  ret void
                }
                """
            )
            f = mod.functions["f"]
            slot = first(first(f.blocks).instructions)
            cf = Enzyme.Compiler.ConstantFields(f, Set{LLVM.Value}((f.parameters[1], f.parameters[2])))
            Enzyme.Compiler.record_constant_fields!(mod, cf, nothing)
            proved = map((0, 8)) do off
                get(cf.constant, Enzyme.Compiler.constant_field_find(cf, (slot, off)), false)
            end
            @test proved == constant
        end
    end
end
