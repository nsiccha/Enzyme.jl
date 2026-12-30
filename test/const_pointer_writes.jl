using Enzyme, Test

@noinline write_number(p, a) = (unsafe_store!(p, a); nothing)
@noinline write_numbers(p, q, n) = (unsafe_copyto!(p, q, n); nothing)
@noinline write_array(w, a) = (w[1] = a; nothing)
@noinline read_number(p) = unsafe_load(p)
@noinline write_and_read(p, a) = (write_number(p, a); read_number(p))
@noinline write_and_return(p, a) = (write_number(p, a); p)

# Each computes x[1]^2 * x[2]. Julia 1.10 passes a Ptr as an integer to the called
# function. Reverse used to miss the write and return [0, 4] or [0, 0] for Const(w).
store_called(w, x) = (GC.@preserve w write_number(pointer(w), x[1]^2); w[1] * x[2])
copy_called(w, x) = (GC.@preserve w x write_numbers(pointer(w), pointer(x), length(x)); w[1]^2 * w[2])
store_here(w, x) = (GC.@preserve w unsafe_store!(pointer(w), x[1]^2); w[1] * x[2])
copy_here(w, x) = (GC.@preserve w x unsafe_copyto!(pointer(w), pointer(x), length(x)); w[1]^2 * w[2])
store_array(w, x) = (write_array(w, x[1]^2); w[1] * x[2])
read_inside(w, x) = (GC.@preserve w write_and_read(pointer(w), x[1]^2)) * x[2]
read_returned(w, x) = (GC.@preserve w unsafe_load(write_and_return(pointer(w), x[1]^2))) * x[2]

function pointer_gradient(f, w)
    x, dx = [2.0, 5.0], zeros(2)
    autodiff(Reverse, Const(f), Active, w, Duplicated(x, dx))
    return dx
end

@testset "Read after a write to a work array by $f" for f in (
        store_called, copy_called, store_here, copy_here, store_array, read_inside, read_returned,
    )
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError pointer_gradient(f, Const(ones(2)))
    @test pointer_gradient(f, Duplicated(ones(2), zeros(2))) == [20.0, 4.0]
end

read_only(w, x) = (GC.@preserve w read_number(pointer(w))) * x[1] * x[2]
write_constant(w, x) = (GC.@preserve w write_number(pointer(w), 7.0); w[1] * x[2])
write_only(w, x) = (GC.@preserve w write_number(pointer(w), x[1]^2); x[1] * x[2])
copy_constant(w, v, x) = (GC.@preserve w v write_numbers(pointer(w), pointer(v), length(v)); w[1] * x[1] + w[2] * x[2])

@testset "A called function uses a pointer without passing a derivative through Const storage" begin
    @test pointer_gradient(read_only, Const([3.0])) == [15.0, 6.0]
    @test pointer_gradient(write_constant, Const([3.0])) == [0.0, 7.0]
    @test pointer_gradient(write_only, Const([3.0])) == [5.0, 2.0]
    dx = zeros(2)
    autodiff(Reverse, Const(copy_constant), Active, Const(zeros(2)), Const([3.0, 7.0]), Duplicated([2.0, 5.0], dx))
    @test dx == [3.0, 7.0]
end
