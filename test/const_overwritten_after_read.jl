using Enzyme, Test
using Enzyme.Compiler: LLVM

# A function reads a `Const` array and then overwrites it with differentiated numbers, which nothing
# reads. The reverse pass needs what the array held before, so the forward pass keeps a copy. From
# Julia 1.11 on, Enzyme's own rule for `reshape` gives the array that `vec`, `reshape` and most views
# make of a constant one a shadow, and `autodiff` took what is written through that for a write into
# other memory. It kept no copy, and the gradient was wrong (repair `const_overwritten_after_read`).

@noinline function oar_total(a, x)
    s = 0.0
    for i in eachindex(x)
        s += a[i] * x[i]^2
    end
    return s
end
@noinline function oar_fill!(v, x)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return nothing
end

oar_direct(a, x) = (s = oar_total(a, x); oar_fill!(a, x); s)
oar_column(a, x) = (s = oar_total(a, x); oar_fill!(view(a, :, 1), x); s)
oar_range(a, x) = (s = oar_total(a, x); oar_fill!(view(a, 1:2), x); s)
oar_range_of_vec(a, x) = (s = oar_total(a, x); oar_fill!(view(vec(a), 1:2), x); s)
oar_vec(a, x) = (s = oar_total(a, x); oar_fill!(vec(a), x); s)
oar_reshaped(a, x) = (s = oar_total(a, x); oar_fill!(reshape(a, 4), x); s)
# The write is in this function, and the array is read in it.
function oar_inline(a, x)
    s = 0.0
    for i in eachindex(x)
        s += a[i] * x[i]^2
    end
    v = vec(a)
    for i in eachindex(v)
        v[i] = 2 * x[i]
    end
    return s
end
# A helper makes the array and writes. Its derivative is compiled once and shared.
@noinline oar_overwrite!(a, x) = (oar_fill!(vec(a), x); nothing)
oar_in_helper(a, x) = (s = oar_total(a, x); oar_overwrite!(a, x); s)
oar_only_written(a, x) = (oar_overwrite!(a, x); sum(abs2, x))

oar_tuple(f) = (t, x) -> f(t[1], x)
struct OARHolder
    a::Matrix{Float64}
    n::Int
end
oar_struct(f) = (o, x) -> f(o.a, x)

oar_matrix() = [1.0 3.0; 2.0 4.0]
const OAR_X = [0.3, 0.7, 1.1, 1.3]
const OAR_GRADIENT = [2 * a * x for (a, x) in zip(oar_matrix(), OAR_X)]

function oar_reverse(f, a)
    dx = zero(OAR_X)
    autodiff(Reverse, f, Active, Const(a), Duplicated(copy(OAR_X), dx))
    return dx
end
function oar_batched(f, a)
    dxs = (zero(OAR_X), zero(OAR_X))
    autodiff(Reverse, f, Active, Const(a), BatchDuplicated(copy(OAR_X), dxs))
    return dxs
end
function oar_split(f, a)
    dx = zero(OAR_X)
    forward, reverse = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active, Const{typeof(a)}, Duplicated{Vector{Float64}},
    )
    x = Duplicated(copy(OAR_X), dx)
    tape, _, _ = forward(Const(f), Const(a), x)
    reverse(Const(f), Const(a), x, 1.0, tape)
    return dx
end

@testset "A Const array overwritten after it is read: $f" for f in (
        oar_direct, oar_column, oar_range, oar_range_of_vec, oar_vec, oar_reshaped, oar_inline,
    )
    for (g, make) in (
            (f, oar_matrix), (oar_tuple(f), () -> (oar_matrix(), 1)), (oar_struct(f), () -> OARHolder(oar_matrix(), 1)),
        )
        @test oar_reverse(g, make()) ≈ OAR_GRADIENT rtol = 1.0e-12
        @test all(≈(OAR_GRADIENT; rtol = 1.0e-12), oar_batched(g, make()))
        @test oar_split(g, make()) ≈ OAR_GRADIENT rtol = 1.0e-12
        a = make()
        oar_reverse(g, a)
        written = a isa OARHolder ? a.a : a isa Tuple ? a[1] : a
        @test written[1:2] == 2 .* OAR_X[1:2]
    end
end

# The helper returns the array. The first gradient only reads it, the second one writes through it.
@noinline oar_as_vector(a, ::Val) = vec(a)
oar_vector_read(a, x) = oar_total(oar_as_vector(a, Val(1)), x)
oar_vector_written(a, x) = (v = oar_as_vector(a, Val(1)); s = oar_total(a, x); oar_fill!(v, x); s)
@testset "A Const array overwritten through what a helper with a shared derivative returns" begin
    @test oar_reverse(oar_vector_read, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
    @test oar_reverse(oar_vector_written, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
end

# The first gradient reads nothing before the write, and compiles the derivative of the helper. The
# second one uses that derivative and has to keep a copy all the same.
@testset "A Const array overwritten in a helper with a shared derivative" begin
    @test oar_reverse(oar_only_written, oar_matrix()) ≈ 2 .* OAR_X rtol = 1.0e-12
    @test oar_reverse(oar_in_helper, oar_matrix()) ≈ OAR_GRADIENT rtol = 1.0e-12
end

# With forced bounds checks the loop limit comes from the array's address and is passed as
# the index of a BoundsError. Only a handler or another use could recover the address.
@testset "An address used to compute the index of a bounds error" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i8*" : "ptr"
        slot = LLVM.supports_typed_pointers(ctx) ? "i64*" : "ptr"
        name = Enzyme.Compiler.NamedArray(
            Enzyme.Compiler.StorageUse(), Dict(), Dict(), Enzyme.Compiler.GlobalArray[], false,
        )
        for (handler, extra, safe) in (
                ("", "", true),
                ("call void @ijl_enter_handler()", "", false),
                ("", "call void @escape(i64 %index)", false),
                ("", "%status = call i64 @save_index(i64 %index)", false),
                ("", "store i64 %index, $slot %out", false),
                ("", "%pointer = inttoptr i64 %index to $ptr", false),
                ("", "call void @escape(i64 %addr)", false),
                ("", "%old = atomicrmw xchg $slot %out, i64 %index monotonic, align 8", false),
            )
            mod = parse(
                LLVM.Module, """
                declare void @ijl_bounds_error_int($ptr, i64)
                declare void @ijl_enter_handler()
                declare void @escape(i64)
                declare i64 @save_index(i64)
                declare i64 @llvm.umin.i64(i64, i64)
                declare i64 @llvm.umax.i64(i64, i64)
                define void @check($ptr %array, $ptr %data, $slot %out) {
                entry:
                    %addr = ptrtoint $ptr %data to i64
                    %inverted = xor i64 %addr, -1
                    %end = call i64 @llvm.umax.i64(i64 %addr, i64 64)
                    %bytes = add i64 %end, %inverted
                    %limit = lshr i64 %bytes, 3
                    %last = call i64 @llvm.umin.i64(i64 %limit, i64 123)
                    %fixed = freeze i64 %last
                    %first = icmp eq i64 %fixed, 0
                    br i1 %first, label %error, label %later
                later:
                    %next = add i64 %last, 1
                    br label %error
                error:
                    %index = phi i64 [ 1, %entry ], [ %next, %later ]
                    $extra
                    call void @ijl_bounds_error_int($ptr %array, i64 %index)
                    unreachable
                }
                define void @caller($ptr %array, $ptr %data, $slot %out) {
                    $handler
                    call void @check($ptr %array, $ptr %data, $slot %out)
                    ret void
                }
                """
            )
            @test LLVM.verify(mod) === nothing
            addr = first(LLVM.entry(mod.functions["check"]).instructions)
            walk = Enzyme.Compiler.MixedSiteWalk(mod)
            @test Enzyme.Compiler.never_pointer_again(walk, addr, Set{LLVM.Value}()) == safe
            accesses = Enzyme.Compiler.ArrayAccess[]
            known = Enzyme.Compiler.address_uses!(accesses, addr, name, Set{LLVM.BasicBlock}(), Set{LLVM.Value}())
            # The index in a caught error is a number and no way back to the array.
            @test (known && isempty(accesses)) == (safe || !isempty(handler))
        end

        # A minimum that selects an address can point to an element read
        # after a store, even though the minimum itself came before the store.
        mod = parse(
            LLVM.Module, """
            declare i64 @llvm.umin.i64(i64, i64)
            define i64 @read_later($slot %data, $slot %out, i64 %other) {
                %addr = ptrtoint $slot %data to i64
                %chosen = call i64 @llvm.umin.i64(i64 %addr, i64 %other)
                store i64 1, $slot %out
                %ptr = inttoptr i64 %chosen to $slot
                %value = load i64, $slot %ptr
                ret i64 %value
            }
            """,
        )
        @test LLVM.verify(mod) === nothing
        addr = first(LLVM.entry(mod.functions["read_later"]).instructions)
        accesses = Enzyme.Compiler.ArrayAccess[]
        # `array_accesses` then counts an access at any later time (also for stores, see `chosen_address_used`).
        @test !Enzyme.Compiler.address_uses!(accesses, addr, name, Set{LLVM.BasicBlock}(), Set{LLVM.Value}())
    end
end
