using Enzyme, Test

# Keep both calls visible. Enzyme used to miss the write through the
# returned object and give LLVM incompatible readonly and writeonly attributes.
mutable struct ReturnedCell
    value::Float64
end

@noinline returned_cell(c::ReturnedCell) = c
@noinline function set_returned!(c, x)
    returned_cell(c).value = x[1] * x[1]
    return nothing
end

function returned_cube(x)
    c = ReturnedCell(0.0)
    set_returned!(c, x)
    return c.value^3
end

function returned_value(x)
    c = ReturnedCell(0.0)
    set_returned!(c, x)
    return c.value
end

@testset "Write through a returned object in $f" for (f, expected) in ((returned_cube, 192.0), (returned_value, 4.0))
    x = [2.0, 5.0]
    dx = zeros(2)
    autodiff(Reverse, f, Active, Duplicated(x, dx))
    @test dx == [expected, 0.0]

    fill!(dx, 0.0)
    @test autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx))[2] == f(x)
    @test dx == [expected, 0.0]
    @test autodiff(Forward, f, Duplicated(x, [1.0, 0.0]))[1] == expected
    @test x == [2.0, 5.0]
end
