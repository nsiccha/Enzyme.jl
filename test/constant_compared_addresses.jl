using Enzyme, LLVM, Test

# A `Const` array whose address a function that is not inlined compares and returns the answer.
#
# On Julia 1.10 a `Ptr` is an integer, so `pointer(a) != pointer(b)`, which `Base.mightalias` of
# two arrays asks, compares two integers. The constant-field proof makes sure that an address
# turned into an integer never becomes a pointer again, and it followed the answer of the
# comparison too. An answer that is returned, not only branched on, counted as an address that
# gets away. So Reverse made a zero-filled copy of the last array compared on every call, where
# the constant arrays sit in one tuple with active data (snag const-array-comp-692ff5bf). See
# `never_pointer_again` in src/compiler/constant_fields.jl.

const CCAStorageError = Enzyme.Compiler.EnzymeRuntimeActivityError

cca_same(a, b) = pointer(a) == pointer(b)
@noinline cca_apart(c, data) = !cca_same(c, data[1]) && !cca_same(c, data[2])
@inline cca_apart_inlined(c, data) = !cca_same(c, data[1]) && !cca_same(c, data[2])
@noinline cca_apart_first(c, data) = !cca_same(c, data[1])
@noinline cca_mightalias(c, data) = !(Base.mightalias(c, data[1]) || Base.mightalias(c, data[2]))
# The answers are counted, or stored.
@noinline cca_counted(c, data) = cca_same(c, data[1]) + cca_same(c, data[2]) == 0
const CCA_SEEN = Ref(false)
@noinline function cca_stored(c, data)
    CCA_SEEN[] = cca_same(c, data[2])
    return !cca_same(c, data[1])
end
const CCA_CHECKS = (cca_apart, cca_apart_inlined, cca_apart_first, cca_mightalias, cca_counted, cca_stored)

@noinline cca_reuse(check::F, c, data) where {F} = check(c, data) ? c : zero(c)
function cca_score(check::F, x, data, c) where {F}
    y = cca_reuse(check, c, data)
    for i in eachindex(x)
        y[i] = data[1][i] + x[i]
    end
    return sum(abs2, y)
end
# The constant arrays and the buffer are in one tuple.
cca_loss(x, check::F, contexts::Vararg{Any, N}) where {F, N} = cca_score(check, x, contexts[1], contexts[2][1])

function cca_grad!(dx, loss::L, x, check::F, data, buffers, shadows) where {L, F}
    fill!(dx, 0)
    fill!(shadows[1], 0)
    autodiff(Reverse, Const(loss), Active, Duplicated(x, dx), Const(check), Const(data), Duplicated(buffers, shadows))
    return nothing
end

# Bytes a warm call allocates. No splat: that would box the tuples.
function cca_bytes(dx, x, check::F, data, buffers, shadows) where {F}
    cca_grad!(dx, cca_loss, x, check, data, buffers, shadows)
    best = typemax(Int)
    for _ in 1:3
        best = min(best, @allocated(cca_grad!(dx, cca_loss, x, check, data, buffers, shadows)))
    end
    return best
end

@testset "Const arrays whose addresses are compared: $check" for check in CCA_CHECKS
    for n in (10, 1000)
        x, w, other = 2.0 .+ sin.(1:12), cos.(1:12), ones(n)
        dx, data, buffers, shadows = zero(x), (w, other), (zeros(12),), (zeros(12),)
        w0 = copy(w)
        @test cca_bytes(dx, x, check, data, buffers, shadows) == 0
        @test dx ≈ 2 .* (w .+ x) rtol = 1.0e-12
        @test w == w0 && other == ones(n)
    end
end

# The buffer is one of the constant arrays: the check finds it and the function takes new memory.
@testset "The buffer is a Const array: $check" for check in (cca_apart, cca_apart_inlined, cca_mightalias)
    x, w = 2.0 .+ sin.(1:12), cos.(1:12)
    dx, c = zero(x), zeros(12)
    cca_grad!(dx, cca_loss, x, check, (w, c), (c,), (zeros(12),))
    @test dx ≈ 2 .* (w .+ x) rtol = 1.0e-12
end

# One array passed as both `Const` and `Duplicated` keeps the derivative through the `Duplicated`
# argument.
@testset "One array as Const and Duplicated: $check" for check in (cca_apart, cca_apart_inlined, cca_mightalias)
    x = 2.0 .+ sin.(1:12)
    dx = zero(x)
    cca_grad!(dx, cca_loss, x, check, (x, ones(10)), (zeros(12),), (zeros(12),))
    @test dx ≈ 4 .* x rtol = 1.0e-12
end

# A constant array used as temporary storage for differentiated values is refused, whether the
# comparison is inlined or not, and is not differentiated wrongly.
function cca_storage_score(check::F, x, data, c) where {F}
    y = cca_reuse(check, c, data)
    scratch = data[2]
    for i in eachindex(x)
        scratch[i] = data[1][i] + x[i]
    end
    for i in eachindex(x)
        y[i] = scratch[i]
    end
    return sum(abs2, y)
end
cca_storage(x, check::F, contexts::Vararg{Any, N}) where {F, N} =
    cca_storage_score(check, x, contexts[1], contexts[2][1])

@testset "A Const array used as temporary storage still raises: $check" for check in (cca_apart, cca_apart_inlined)
    x, w = 2.0 .+ sin.(1:12), cos.(1:12)
    @test_throws CCAStorageError cca_grad!(
        zero(x), cca_storage, x, check, (w, zeros(12)), (zeros(12),), (zeros(12),),
    )
end

# What a comparison finds is no address. The address itself still must not get away.
@testset "never_pointer_again and comparisons" begin
    LLVM.Context() do ctx
        ptr = LLVM.supports_typed_pointers(ctx) ? "i8*" : "ptr"
        flag = LLVM.supports_typed_pointers(ctx) ? "i8*" : "ptr"
        for (use, safe) in (
                ("ret i64 %wide", true),
                ("store i8 %byte, $flag %out\n ret i64 0", true),
                ("call void @escape(i64 %wide)\n ret i64 0", true),
                ("%sum = add i64 %wide, 1\n ret i64 %sum", true),
                ("ret i64 %addr", false),
                ("call void @escape(i64 %addr)\n ret i64 0", false),
                ("%pick = select i1 %same, i64 %addr, i64 0\n ret i64 %pick", false),
                ("%masked = and i64 %addr, %wide\n ret i64 %masked", false),
            )
            mod = parse(
                LLVM.Module, """
                declare void @escape(i64)
                define i64 @compare($ptr %data, i64 %other, $flag %out) {
                    %addr = ptrtoint $ptr %data to i64
                    %same = icmp eq i64 %addr, %other
                    %byte = zext i1 %same to i8
                    %wide = zext i1 %same to i64
                    $use
                }
                """
            )
            @test LLVM.verify(mod) === nothing
            addr = first(LLVM.entry(mod.functions["compare"]).instructions)
            @test Enzyme.Compiler.never_pointer_again(addr, Set{LLVM.Value}()) == safe
        end
    end
end
