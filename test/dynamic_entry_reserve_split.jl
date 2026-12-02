using Enzyme, Test
using Enzyme: EnzymeRules

# Where a loop without a trip count is entered, its caches reserve room for the
# iterations its exits bound (repair `dynamic_entry_reserve`). In a split
# derivative only the forward pass may do that. The reverse pass reads the tape
# and does not have the other values the bound is computed from. Asking for them
# stopped compilation with "Illegal replace ficticious phi" or read memory again
# that the program had already released. The repair is
# `dynamic_entry_reserve_split`.

# Native memory that holds the loop's length and is released, with another value
# written to it, before the function returns.
@noinline function acquire_length(n)
    p = Ptr{Int}(Libc.malloc(sizeof(Int)))
    unsafe_store!(p, n)
    return p
end
@noinline function release_length(p, last)
    unsafe_store!(p, -last)
    Libc.free(p)
    return nothing
end
EnzymeRules.inactive(::typeof(acquire_length), args...) = nothing
EnzymeRules.inactive(::typeof(release_length), args...) = nothing

# Squares each of the first n - 1 entries until it is at most `limit` and adds
# the squares. The count of squarings differs between entries, so the reverse
# pass caches it per entry, in a loop whose length it does not have. The tape
# holds the value the loop's test uses, `last`. Passing `last` on as well keeps
# LLVM from rewriting the test to compare with `n - 2`: the bound would then be
# the very value on the tape, and the reverse pass would not need to rebuild it.
function released_length(x, n, limit)
    p = acquire_length(n)
    last = unsafe_load(p) - 1
    total = zero(eltype(x))
    i = 0
    @inbounds while true
        while true
            sq = x[i + 1] * x[i + 1]
            x[i + 1] = sq
            total += sq
            sq > limit || break
        end
        if total > 1.0e30
            release_length(p, last)
            return total
        end
        i += 1
        i == last && break
    end
    release_length(p, last)
    return total
end

function split_gradient(f, x, consts...)
    args = (Duplicated(copy(x), zero(x)), map(Const, consts)...)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, map(typeof, args)...)
    tape, value, _ = fwd(Const(f), args...)
    rev(Const(f), args..., one(value), tape)
    return value, args[1].dval
end

function combined_gradient(f, x, consts...)
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), dx), map(Const, consts)...)
    return result[2], dx
end

# A caller of it in a loop: the callee is differentiated in two passes also in a
# combined derivative of the caller.
@noinline released_length_call(x, n, limit) = released_length(x, n, limit)
function released_lengths(x, lengths, limit)
    total = zero(eltype(x))
    for n in lengths
        total += released_length_call(x, n, limit)
    end
    return total
end

@testset "A split derivative's reverse pass does not reserve: released length" begin
    # 0.5 takes two squarings to reach 0.1 and has the derivative
    # 2 * 0.5 + 4 * 0.5^3 = 1.5. 0.25 takes one and has the derivative 0.5.
    # 4 iterations, then 40 and 3000, past the 32 that 256 bytes hold.
    for n in (2, 5, 41, 3001)
        x = [isodd(i) ? 0.5 : 0.25 for i in 1:n]
        expected = [i == n ? 0.0 : isodd(i) ? 1.5 : 0.5 for i in 1:n]
        for gradient in (combined_gradient, split_gradient)
            value, g = gradient(released_length, x, n, 0.1)
            @test value == released_length(copy(x), n, 0.1)
            @test g == expected
        end
    end
    # Two calls over the same entries: the second squares the first one's results.
    x = [isodd(i) ? 0.5 : 0.25 for i in 1:41]
    lengths = [41, 5]
    value, g = combined_gradient(released_lengths, x, lengths, 0.1)
    @test value == released_lengths(copy(x), lengths, 0.1)
    h = 1.0e-6
    for i in (1, 2, 4, 5, 40, 41)
        up = copy(x)
        up[i] += h
        down = copy(x)
        down[i] -= h
        @test g[i] ≈ (released_lengths(up, lengths, 0.1) - released_lengths(down, lengths, 0.1)) / 2h rtol = 1.0e-6 atol = 1.0e-9
    end
end
