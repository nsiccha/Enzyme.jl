using Enzyme, Test

# Copies of constant data, and `fill!`, over a number that a derivative belongs to. libEnzyme set the start of a struct in the
# shadow to zero instead of its number. With runtime activity, an array without a derivative stands in for its own shadow.
# Reverse set such an array of the program to zero, and Forward did so for a copy inside of one array.

struct CDCRecord
    n::Int
    v::Float64
end
const CDC_RECORDS = [CDCRecord(1, 5.0), CDCRecord(2, 7.0)]
const CDC_NUMBERS = [5.0, 7.0]
@noinline cdc_copy!(y, t) = (copyto!(y, t); nothing)
@noinline cdc_clear!(y) = (fill!(y, zero(eltype(y))); nothing)

# The program's own array: `y` is inactive, so it stands in for its own shadow.
cdc_own_records(x, y) = (cdc_copy!(y, CDC_RECORDS); r = x[1] * y[2].v; y[1] = CDCRecord(1, 11.0); r + x[1]^2)
cdc_own_numbers(x, y) = (cdc_copy!(y, CDC_NUMBERS); r = x[1] * y[2]; y[1] = 11.0; r + x[1]^2)
cdc_own_cleared(x, y) = (cdc_clear!(y); r = x[1] * y[2]; y[1] = 11.0; r + x[1]^2)
@testset "an array that is its own shadow, $f, width $width" for (f, y, want, after) in (
            (cdc_own_records, [CDCRecord(0, 1.0), CDCRecord(0, 1.0)], 13.0, [CDCRecord(1, 11.0), CDCRecord(2, 7.0)]),
            (cdc_own_numbers, [1.0, 1.0], 13.0, [11.0, 7.0]),
            (cdc_own_cleared, [1.0, 1.0], 6.0, [11.0, 0.0]),
        ), width in (1, 2)
    x, ds = [3.0], ntuple(Returns([0.0]), width)
    ds = map(copy, ds)
    dx, dy = width == 1 ? (Duplicated(x, ds[1]), Duplicated(y, y)) : (BatchDuplicated(x, ds), BatchDuplicated(y, (y, y)))
    y0 = copy(y)
    autodiff(set_runtime_activity(Reverse), f, Active, dx, dy)
    @test all(==([want]), ds)
    @test y == after
    copyto!(y, y0)
end

# The derivative of a number ends where constant data takes its place.
cdc_number_after_integer(x, t) = (s = [CDCRecord(1, x[1]), CDCRecord(2, x[1])]; r = s[1].v; cdc_copy!(s, t); r + 3 * s[1].v)
cdc_number(x, t) = (s = [x[1], x[1]]; r = s[1]; cdc_copy!(s, t); r + 3 * s[1])
cdc_second_number(x, t) = (s = [CDCRecord(1, x[1]), CDCRecord(2, x[1])]; r = s[2].v^2; cdc_copy!(s, t); r + 3 * s[2].v * x[1])
@testset "constant data takes the place of a number, $f, width $width" for (f, t, want) in (
            (cdc_number_after_integer, CDC_RECORDS, 1.0), (cdc_number, CDC_NUMBERS, 1.0), (cdc_second_number, CDC_RECORDS, 27.0),
        ), width in (1, 2)
    x, ds = [3.0], map(copy, ntuple(Returns([0.0]), width))
    dx = width == 1 ? Duplicated(x, ds[1]) : BatchDuplicated(x, ds)
    autodiff(set_runtime_activity(Reverse), f, Active, dx, Const(t))
    @test all(==([want]), ds)
    @test CDC_RECORDS == [CDCRecord(1, 5.0), CDCRecord(2, 7.0)] && CDC_NUMBERS == [5.0, 7.0]
end

# Forward writes the shadow of a copy before the program copies the data, which are the same memory here.
@noinline cdc_shift!(y) = (copyto!(y, 2, y, 1, length(y) - 1); nothing)
cdc_shifted(x, y) = (cdc_shift!(y); x[1] * y[2])
cdc_shifted_records(x, y) = (cdc_shift!(y); x[1] * y[2].v)
cdc_onto_itself(x, y) = (cdc_copy!(y, y); x[1] * y[2])
@testset "a copy inside of one array, $f, width $width" for (f, y, want, after) in (
            (cdc_shifted, [2.0, 3.0, 4.0], 2.0, [2.0, 2.0, 3.0]), (cdc_onto_itself, [2.0, 3.0, 4.0], 3.0, [2.0, 3.0, 4.0]),
            (
                cdc_shifted_records, [CDCRecord(1, 2.0), CDCRecord(2, 3.0), CDCRecord(3, 4.0)], 2.0,
                [CDCRecord(1, 2.0), CDCRecord(1, 2.0), CDCRecord(2, 3.0)],
            ),
        ), width in (1, 2)
    x, y0 = [3.0], y
    y = copy(y0)
    dx, dy = width == 1 ? (Duplicated(x, [1.0]), Duplicated(y, y)) : (BatchDuplicated(x, ([1.0], [10.0])), BatchDuplicated(y, (y, y)))
    result = only(autodiff(set_runtime_activity(Forward), f, dx, dy))
    @test width == 1 ? result == want : Tuple(result) == (want, 10 * want)
    @test y == after
    copyto!(y, y0)
    ds = map(copy, ntuple(Returns([0.0]), width))
    dx = width == 1 ? Duplicated(x, ds[1]) : BatchDuplicated(x, ds)
    autodiff(set_runtime_activity(Reverse), f, Active, dx, dy)
    @test all(==([want]), ds)
    @test y == after
end
