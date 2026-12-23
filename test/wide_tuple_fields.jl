using Enzyme, Test

# Many separately allocated buffers of three types, handed over as one tuple.
# libEnzyme asks for the shadow of the whole tuple at every field it reads, and
# it has to choose what to cache for every loop that overwrites what it reads.
wide_buffer(i) = i % 3 == 0 ? fill(0.1 * i, 3) : i % 3 == 1 ? Ref(0.1 * i) : fill(0.1 * i, 1, 3)

@generated function wide_kernel(bufs::T, x::Vector{Float64}) where {T <: Tuple}
    body = Expr(:block, :(acc = x[1]), :(total = 0.0))
    for i in 1:fieldcount(T)
        b = Symbol(:b, i)
        push!(body.args, :($b = bufs[$i]))
        if fieldtype(T, i) <: Base.RefValue
            push!(body.args, :($b[] = $b[] * acc * x[2] + $(0.01 * i)), :(acc = sin($b[]) * 0.5 + acc * 0.5))
        else
            push!(
                body.args, quote
                    s = 0.0
                    for j in eachindex($b)
                        s += sin($b[j])
                        $b[j] = $b[j] * acc + x[2] * $(0.01 * i)
                    end
                    acc = s * 0.25 + acc * 0.5
                end
            )
        end
        # Every buffer reaches the result directly, so no derivative is lost in rounding.
        push!(body.args, :(total += acc))
    end
    push!(body.args, :(return total))
    return body
end

first_entry(b::Base.RefValue) = b[]
first_entry(b::Array) = b[1]
add_to_first_entry!(b::Base.RefValue, delta) = b[] += delta
add_to_first_entry!(b::Array, delta) = b[1] += delta

# The value with `delta` added to the first entry of buffer `at`, on fresh buffers.
function wide_value(x, n, at, delta)
    bufs = ntuple(wide_buffer, n)
    add_to_first_entry!(bufs[at], delta)
    return wide_kernel(bufs, x)
end

@testset "Reverse over a wide tuple of buffers" begin
    n = 30
    h = 1.0e-6
    x = [0.3, 0.7]
    bufs = ntuple(wide_buffer, n)
    dbufs = map(Enzyme.make_zero, bufs)
    dx = zero(x)
    result = autodiff(ReverseWithPrimal, wide_kernel, Active, Duplicated(bufs, dbufs), Duplicated(x, dx))
    @test result[2] == wide_value(x, n, 1, 0.0)
    for k in eachindex(x)
        step = zero(x)
        step[k] = h
        @test dx[k] ≈ (wide_value(x + step, n, 1, 0.0) - wide_value(x - step, n, 1, 0.0)) / 2h rtol = 1.0e-6
    end
    # One buffer of each type, early and late in the tuple.
    for at in (1, 2, 3, n - 2, n - 1, n)
        expected = (wide_value(x, n, at, h) - wide_value(x, n, at, -h)) / 2h
        @test first_entry(dbufs[at]) ≈ expected rtol = 1.0e-6
    end
end
