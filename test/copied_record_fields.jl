using Enzyme, Test

struct CRFRecord{H, N}
    head::H
    values::NTuple{N, Float64}
end

crf_assign!(a, b) = (a[1] = b[1]; nothing)
crf_one!(a, b) = (unsafe_copyto!(a, 1, b, 1, 1); nothing)
crf_copy!(a, b) = (copyto!(a, b); nothing)

function crf_overwrite(op!, a::Vector{CRFRecord{H, N}}, b, x) where {H, N}
    a[1] = CRFRecord(a[1].head, ntuple(Returns(x[1]), Val(N)))
    before = sum(a[1].values)
    op!(a, b)
    return before + sum(a[1].values)
end

crf_head(::Type{Int}) = 1
crf_head(::Type{Base.RefValue{Float64}}) = Ref(1.0)
crf_records(::Type{CRFRecord{H, N}}, x) where {H, N} = [CRFRecord(crf_head(H), ntuple(Returns(x), Val(N))) for _ in 1:2]

# Only the first sum depends on x. A fixed-size assignment needs the offset
# past the head, and copyto! needs the same offset in every record.
@testset "Overwrite $T from constant memory" for T in (CRFRecord{Int, 3}, CRFRecord{Int, 9}, CRFRecord{Base.RefValue{Float64}, 3})
    n = fieldcount(fieldtype(T, :values))
    for op! in (crf_assign!, crf_one!, crf_copy!)
        b = Const(crf_records(T, 5.0))
        a = Duplicated(crf_records(T, 1.0), crf_records(T, 0.0))
        dx = [0.0]
        autodiff(Reverse, crf_overwrite, Active, Const(op!), a, b, Duplicated([2.0], dx))
        @test dx == [n]

        a = Duplicated(crf_records(T, 1.0), crf_records(T, 0.0))
        @test only(autodiff(Forward, crf_overwrite, Const(op!), a, b, Duplicated([2.0], [1.0]))) == n

        a = BatchDuplicated(crf_records(T, 1.0), (crf_records(T, 0.0), crf_records(T, 0.0)))
        pair = ([0.0], [0.0])
        autodiff(Reverse, crf_overwrite, Active, Const(op!), a, b, BatchDuplicated([2.0], pair))
        @test pair == ([n], [n])

        a = BatchDuplicated(crf_records(T, 1.0), (crf_records(T, 0.0), crf_records(T, 0.0)))
        x = BatchDuplicated([2.0], ([1.0], [3.0]))
        @test values(only(autodiff(Forward, crf_overwrite, Const(op!), a, b, x))) == (n, 3n)
    end
end

function crf_partial(a, b, n)
    before = sum(a[1].values) + sum(a[2].values)
    copyto!(a, 1, b, 1, n)
    return before + 2 * sum(a[1].values) + 3 * sum(a[2].values)
end

@testset "Copy a variable number of records from active memory" begin
    T = CRFRecord{Int, 3}
    for n in 0:2
        da, db = crf_records(T, 0.0), crf_records(T, 0.0)
        a = Duplicated(crf_records(T, 1.0), da)
        b = Duplicated(crf_records(T, 2.0), db)
        autodiff(Reverse, crf_partial, Active, a, b, Const(n))
        for i in 1:2
            @test da[i].values == ntuple(Returns(i <= n ? 1.0 : 2.0 + i), 3)
            @test db[i].values == ntuple(Returns(i <= n ? 1.0 + i : 0.0), 3)
            @test da[i].head == db[i].head == 1
        end
    end
end
