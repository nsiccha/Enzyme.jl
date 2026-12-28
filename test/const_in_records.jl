using Enzyme, Test

# Records that hold a number next to a `Const` array, in a list. From Julia 1.11 on, a short list has its elements right
# behind the address of the first one. A function that puts a record at an index only known when it runs made that address
# count as the array, so a program that only copies such records raised an error. So did one with a longer list of arrays.

const RecordWriteError = Enzyme.Compiler.EnzymeRuntimeActivityError

struct CirRecord{T, A}
    x::T
    a::A
end
struct CirTwoArrays{T, A}
    x::T
    a::A
    y::T
    b::A
end
const CirR = CirRecord{Float64, Matrix{Float64}}

@noinline function cir_copy!(w, v)
    for i in eachindex(v, w)
        @inbounds w[i] = v[i]
    end
    return w
end
@noinline function cir_fill!(w, t, D)
    for i in eachindex(w)
        w[i] = CirRecord(i * t, D)
    end
    return w
end
@noinline cir_put!(w, i, r) = (w[i] = r; nothing)
@noinline cir_write!(r, v) = (r.a[1] = v; nothing)
cir_two(t, D) = cir_copy!(Vector{CirR}(undef, 2), [CirRecord(t, D), CirRecord(2t, D)])
cir_many(t, D) = cir_copy!(Vector{CirR}(undef, 40), cir_fill!(Vector{CirR}(undef, 40), t, D))
cir_arrays(::Type{T}, D, a) where {T} = cir_copy!(Vector{T}(undef, 40), (v = fill!(Vector{T}(undef, 40), D); v[3] = a; v))

# These only read `D`.
cir_number(t, D) = cir_two(t, D)[2].x
cir_number_and_array(t, D) = (w = cir_two(t, D); w[2].x * w[1].a[2])
cir_number_of_many(t, D) = cir_many(t, D)[3].x
cir_filled(t, D) = cir_fill!(Vector{CirR}(undef, 2), t, D)[2].x
function cir_two_arrays(t, D)
    v = [CirTwoArrays(t, D, 3t, D), CirTwoArrays(2t, D, 5t, D)]
    w = cir_copy!(Vector{eltype(v)}(undef, 2), v)
    return w[2].y * w[1].b[2]
end
cir_tuple(t, D) = cir_copy!(Vector{Tuple{Float64, Matrix{Float64}}}(undef, 2), [(t, D), (2t, D)])[2][1]
cir_put(t, D) = (w = cir_fill!(Vector{CirR}(undef, 3), t, D); cir_put!(w, 2, CirRecord(9t, D)); w[2].x)
cir_copied(t, D) = copy(cir_two(t, D))[2].x
cir_pushed(t, D) = (w = [CirRecord(t, D)]; push!(w, CirRecord(4t, D)); w[2].x)
cir_pushed_first(t, D) = (w = [CirRecord(t, D)]; pushfirst!(w, CirRecord(4t, D)); w[1].x)
cir_inserted(t, D) = (w = [CirRecord(t, D), CirRecord(2t, D)]; insert!(w, 2, CirRecord(4t, D)); w[2].x)
cir_appended(t, D) = (w = [CirRecord(t, D)]; append!(w, [CirRecord(4t, D), CirRecord(5t, D)]); w[3].x)
cir_sum(t, D) = sum(r -> r.x * r.a[2], cir_two(t, D))
cir_other_array(t, D) = cir_arrays(Array{Float64}, D, [t, 2t])[3][2]
cir_other_any(t, D) = (cir_arrays(Any, D, [t, 2t])[3]::Vector{Float64})[2]

# These write a number that depends on `t` into `D` through the list, and then read `D`.
cir_lost(t, D) = (w = cir_two(t, D); w[2].a[1] = 2t; D[1] * 3)
cir_lost_call(t, D) = (w = cir_two(t, D); cir_write!(w[2], 2t); D[1] * 3)
cir_lost_many(t, D) = (w = cir_many(t, D); w[2].a[1] = 2t; D[1] * 3)
cir_lost_filled(t, D) = (w = cir_fill!(Vector{CirR}(undef, 2), t, D); w[2].a[1] = 2t; D[1] * 3)
cir_lost_put(t, D) = (w = [CirRecord(t, zeros(2, 2)), CirRecord(t, zeros(2, 2))]; cir_put!(w, 2, CirRecord(9t, D)); w[2].a[1] = 2t; D[1] * 3)
cir_lost_copied(t, D) = (w = copy(cir_two(t, D)); w[2].a[1] = 2t; D[1] * 3)
cir_lost_pushed(t, D) = (w = [CirRecord(t, zeros(2, 2))]; push!(w, CirRecord(4t, D)); w[2].a[1] = 2t; D[1] * 3)
cir_lost_kept(t, D) = (w = [CirRecord(t, D)]; push!(w, CirRecord(4t, zeros(2, 2))); w[1].a[1] = 2t; D[1] * 3)
cir_lost_array(t, D) = (w = cir_arrays(Matrix{Float64}, D, zeros(2, 2)); w[2][1] = 2t; D[1] * 3)
cir_lost_any(t, D) = (w = cir_arrays(Any, D, zeros(2, 2)); (w[2]::Matrix{Float64})[1] = 2t; D[1] * 3)

cir_matrix() = [0.0 0.0; 1.0 0.0]
cir_reverse(f, how) = autodiff(Reverse, Const(f), Active, Active(0.35), how)[1][1]
cir_forward(f, how) = only(autodiff(Forward, Const(f), Duplicated(0.35, 1.0), how))

# The derivative, or `nothing` where Enzyme raises.
function cir_derivative(mode, f)
    return try
        mode(f, Const(cir_matrix()))
    catch e
        e isa RecordWriteError || rethrow()
        nothing
    end
end

# Julia 1.10 loses these without an error, as it did before the repair that this file tests.
const CIR_LOST_ON_1_10 = VERSION < v"1.11-" ? (cir_lost, cir_lost_call, cir_lost_copied, cir_lost_array, cir_lost_any) : ()
# Enzyme has no derivative of the calls that these two make on Julia 1.10, `jl_array_grow_beg` and `jl_array_grow_at`.
const CIR_NO_RULE_ON_1_10 = VERSION < v"1.11-" ? (cir_pushed_first, cir_inserted) : ()

@testset "Records in a list with a Const array" begin
    @testset "only read: $f" for (f, want) in (
            (cir_number, 2.0), (cir_number_and_array, 2.0), (cir_number_of_many, 3.0), (cir_filled, 2.0),
            (cir_two_arrays, 5.0), (cir_tuple, 2.0), (cir_put, 9.0), (cir_copied, 2.0), (cir_pushed, 4.0),
            (cir_pushed_first, 4.0), (cir_inserted, 4.0), (cir_appended, 5.0), (cir_sum, 3.0), (cir_other_array, 2.0),
            (cir_other_any, 2.0),
        )
        @test cir_reverse(f, Const(cir_matrix())) ≈ want broken = f in CIR_NO_RULE_ON_1_10
        @test cir_forward(f, Const(cir_matrix())) ≈ want broken = f in CIR_NO_RULE_ON_1_10
    end

    @testset "written: $f" for f in (
            cir_lost, cir_lost_call, cir_lost_many, cir_lost_filled, cir_lost_put, cir_lost_copied, cir_lost_pushed,
            cir_lost_kept, cir_lost_array, cir_lost_any,
        )
        # An error, or the right derivative. It must not be lost.
        reverse, forward = cir_derivative(cir_reverse, f), cir_derivative(cir_forward, f)
        @test reverse === nothing || reverse ≈ 6.0 broken = f in CIR_LOST_ON_1_10
        @test forward === nothing || forward ≈ 6.0 broken = f in CIR_LOST_ON_1_10
        @test cir_reverse(f, Duplicated(cir_matrix(), zeros(2, 2))) ≈ 6.0
    end
end
