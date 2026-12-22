using Enzyme, Test

# `Ptr{Cvoid}` and `Ptr{UInt8}` say nothing about the data behind them. A `@noinline` function that
# moved floating-point data through one counted as constant, and its derivative was zero without an
# error. Its caller now decides whether the data is active (repair `opaque_pointer_arguments`).

module OpaquePointerArguments

    memcpy!(d, s, n) = (ccall(:memcpy, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), d, s, n); nothing)
    address(::Type{T}, x) where {T} = Ptr{T}(pointer(x))

    @noinline copy_opaque!(d::Ptr{T}, s::Ptr{T}, n) where {T} = memcpy!(d, s, n)
    # copies of single words, whose type only the caller knows
    @noinline function copy_words!(d::Ptr{T}, s::Ptr{T}, n) where {T}
        for i in 0:8:(n - 1)
            memcpy!(d + i, s + i, 8)
        end
        return nothing
    end
    @noinline function double_opaque!(d::Ptr{T}, s::Ptr{T}, n) where {T}
        for i in 1:(n >> 3)
            unsafe_store!(Ptr{Float64}(d), 2 * unsafe_load(Ptr{Float64}(s), i), i)
        end
        return nothing
    end
    @noinline copy_either!(d::Ptr{Cvoid}, s::Ptr{Cvoid}, t::Ptr{Cvoid}, n, first) = memcpy!(d, first ? s : t, n)
    # one of its arguments is an active array
    @noinline function square_and_copy!(o, x, d::Ptr{Cvoid}, s::Ptr{Cvoid}, n)
        for i in eachindex(o, x)
            @inbounds o[i] = x[i]^2
        end
        memcpy!(d, s, n)
        return nothing
    end
    @noinline function sum_squares(p::Ptr{Cvoid}, n)
        s = 0.0
        for i in 1:n
            s += unsafe_load(Ptr{Float64}(p), i)^2
        end
        return s
    end

    copied(copy!::F, ::Type{T}, x, y) where {F, T} = (GC.@preserve x y copy!(address(T, y), address(T, x), sizeof(x)); 3 * sum(y))
    void(x, y) = copied(copy_opaque!, Cvoid, x, y)
    bytes(x, y) = copied(copy_opaque!, UInt8, x, y)
    void_words(x, y) = copied(copy_words!, Cvoid, x, y)
    byte_words(x, y) = copied(copy_words!, UInt8, x, y)
    void_doubled(x, y) = copied(double_opaque!, Cvoid, x, y)
    byte_doubled(x, y) = copied(double_opaque!, UInt8, x, y)
    const OTHER = [1.0, 2.0]
    function either(x, y)
        GC.@preserve x y OTHER copy_either!(address(Cvoid, y), address(Cvoid, x), address(Cvoid, OTHER), sizeof(x), y[1] == 0)
        return 3 * sum(y)
    end
    function beside_array(x, y)
        z = zeros(2)
        GC.@preserve x y square_and_copy!(z, x, address(Cvoid, y), address(Cvoid, x), sizeof(x))
        return sum(z) + 3 * sum(y)
    end
    reduced(x, y) = GC.@preserve x sum_squares(address(Cvoid, x), 2)

    # Handles and byte data, which hold no derivative.
    struct Handle
        p::Ptr{Cvoid}
        w::Float64
    end
    mutable struct MutableHandle
        p::Ptr{Cvoid}
        w::Float64
    end
    const SLOT = Ref{Ptr{Cvoid}}(C_NULL)
    @noinline scaled(x, h::Ptr{Cvoid}) = sum(abs2, x) * (h == C_NULL ? 1.0 : 2.0)
    @noinline through(x, p::Ptr{Cvoid}) = x[1] * unsafe_load(Ptr{Float64}(p), 2) + x[2]
    @noinline function byte_sum(p::Ptr{UInt8}, n)
        s = 0
        for i in 1:n
            s += Int(unsafe_load(p, i))
        end
        return s
    end
    null_handle(x, y) = scaled(x, C_NULL)
    global_handle(x, y) = scaled(x, SLOT[])
    constant_data(x, y) = GC.@preserve OTHER through(x, address(Cvoid, OTHER))
    string_bytes(x, y) = (s = string(length(x), "ab"); GC.@preserve s sum(abs2, x) * (byte_sum(pointer(s), 3) > 0 ? 1.0 : 2.0))
    float_bytes(x, y) = GC.@preserve x sum(abs2, x) * (byte_sum(address(UInt8, x), sizeof(x)) > 0 ? 1.0 : 2.0)
    field(x, h) = through(x, h.p) * h.w

    direct(p::Ptr{Cvoid}, n) = sum_squares(p, n)

end

const OPA = OpaquePointerArguments

function opaque_reverse(f::F, mode) where {F}
    x = [1.0, 2.0]
    dx = zero(x)
    autodiff(mode, f, Active, Duplicated(x, dx), Duplicated(zeros(2), zeros(2)))
    return dx
end
opaque_forward(f::F) where {F} = map((1, 2)) do i
    dx = zeros(2)
    dx[i] = 1
    return autodiff(Forward, f, Duplicated([1.0, 2.0], dx), Duplicated(zeros(2), zeros(2)))[1]
end

@testset "opaque pointer arguments" begin
    @testset "$f" for (f, expected) in (
            (OPA.void, [3.0, 3.0]), (OPA.bytes, [3.0, 3.0]),
            (OPA.void_words, [3.0, 3.0]), (OPA.byte_words, [3.0, 3.0]),
            (OPA.void_doubled, [6.0, 6.0]), (OPA.byte_doubled, [6.0, 6.0]),
            (OPA.either, [3.0, 3.0]), (OPA.beside_array, [5.0, 7.0]), (OPA.reduced, [2.0, 4.0]),
            (OPA.null_handle, [2.0, 4.0]), (OPA.global_handle, [2.0, 4.0]), (OPA.constant_data, [2.0, 1.0]),
            (OPA.string_bytes, [2.0, 4.0]), (OPA.float_bytes, [2.0, 4.0]),
        )
        @test opaque_reverse(f, Reverse) == expected
        @test collect(opaque_forward(f)) == expected
    end
    @testset "with runtime activity: $f" for f in (OPA.void, OPA.byte_words)
        @test opaque_reverse(f, set_runtime_activity(Reverse)) == [3.0, 3.0]
    end
    @testset "constant input: $f" for f in (OPA.void, OPA.byte_words, OPA.either)
        y = zeros(2)
        dy = zeros(2)
        autodiff(Reverse, f, Active, Const([1.0, 2.0]), Duplicated(y, dy))
        @test y == [1.0, 2.0]
        @test dy == [0.0, 0.0]
    end
    @testset "handle in a $H" for H in (OPA.Handle, OPA.MutableHandle)
        data = [5.0, 7.0]
        GC.@preserve data begin
            h = H(Ptr{Cvoid}(pointer(data)), 3.0)
            dx = zeros(2)
            autodiff(Reverse, OPA.field, Active, Duplicated([1.0, 2.0], dx), Const(h))
            @test dx == [21.0, 3.0]
            dx = zeros(2)
            dh = H === OPA.Handle ? Active(h) : Duplicated(h, H(h.p, 0.0))
            autodiff(Reverse, OPA.field, Active, Duplicated([1.0, 2.0], dx), dh)
            @test dx == [21.0, 3.0]
        end
        @test data == [5.0, 7.0]
    end
    @testset "pointer given to autodiff" begin
        x = [1.0, 2.0]
        dx = zeros(2)
        GC.@preserve x dx begin
            p, dp = Ptr{Cvoid}(pointer(x)), Ptr{Cvoid}(pointer(dx))
            autodiff(Reverse, OPA.direct, Active, Duplicated(p, dp), Const(2))
            @test dx == [2.0, 4.0]
            dx .= [1.0, 0.0]
            @test autodiff(Forward, OPA.direct, Duplicated(p, dp), Const(2))[1] == 2.0
            @test autodiff(Forward, OPA.direct, Const(p), Const(2)) == (0.0,)
        end
    end
end
